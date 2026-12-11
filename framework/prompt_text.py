# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Reads the prompt documents in `framework/prompts/` and composes their text.

A prompt document is the text the framework adds at one destination (agent
contracts, memory blocks, session start), split into blocks. Each block opens
with a label that says which units get it, and optionally a note:

    <!-- requires: shell, codex -->
    - text the model reads

A unit gets every block whose tags it has all of, in the order they are
written. `framework/prompts/README.md` is the reference for the format.

The runtime composes session-start text from an installed bundle, so this
module ships, and uses nothing beyond the standard library and `errors`.
"""

from __future__ import annotations

import dataclasses
import functools
import pathlib
import re
from collections.abc import Callable, Iterable, Mapping

from framework import errors

Path = pathlib.Path

# A tag: lowercase words joined by hyphens, like `reaches-compute`.
TAG_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

# A value name: lowercase words joined by underscores, like `unit_name`.
VALUE_NAME_RE = re.compile(r"[a-z][a-z0-9_]*")

# Anything between double braces. Names that don't match VALUE_NAME_RE are
# reported rather than left in place, so a package token like
# `{{agent:name}}` can't reach the model unrendered.
_TOKEN_RE = re.compile(r"\{\{(.*?)\}\}")

_COMMENT_OPEN = "<!--"
_COMMENT_CLOSE = "-->"

# Where a label's tags end and its note begins: at `|`, or, in a label that
# wraps, at a line that starts with `note:`.
_NOTE_SPLIT_RE = re.compile(r"\||\n\s*(?=note:)")


class PromptTextError(errors.TpuAgentSuiteError):
    """A prompt document is malformed, or can't be composed as asked."""


@dataclasses.dataclass(frozen=True)
class Block:
    """One labelled block of a prompt document.

    `tags` is empty for an `always` block. `line` is the 1-based line of the
    label, for messages and for `compiler.py explain`.
    """

    tags: frozenset[str]
    note: str
    text: str
    line: int


@dataclasses.dataclass(frozen=True)
class Document:
    """A parsed prompt document: its blocks, in the order they are written."""

    source: str
    blocks: tuple[Block, ...]


def load(path: Path) -> Document:
    """Read and parse the prompt document at `path`."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise PromptTextError(
            f"cannot read prompt document {path}: {exc}") from exc
    return parse(text, source=str(path))


def parse(text: str, source: str = "<prompt>") -> Document:
    """Split `text` into labelled blocks.

    Every problem in the document is reported at once, each as
    `<source>:<line>: <problem>`, so one run of the build lists them all.

    Raises:
        PromptTextError: the document breaks a rule of the format.
    """
    lines = text.splitlines(keepends=True)
    problems: list[str] = []
    blocks: list[Block] = []
    # The label being collected, and the body lines that follow it.
    tags: frozenset[str] | None = None
    note = ""
    label_line = 0
    body: list[str] = []

    def close_block() -> None:
        if tags is not None:
            blocks.append(Block(tags, note, "".join(body), label_line))

    index = 0
    while index < len(lines):
        line = lines[index]
        number = index + 1
        if not line.startswith(_COMMENT_OPEN):
            if _COMMENT_OPEN in line:
                problems.append(
                    f"{source}:{number}: HTML comment that is not a label;"
                    " a label starts at the beginning of a line, and prompt"
                    " documents allow no other comments")
            elif tags is None and line.strip():
                problems.append(
                    f"{source}:{number}: text before the first label; start"
                    " the block with `<!-- always -->` or `<!-- requires: ... -->`"
                )
            body.append(line)
            index += 1
            continue

        # A label, possibly spanning several lines.
        end = index
        while end < len(lines) and _COMMENT_CLOSE not in lines[end]:
            end += 1
        if end == len(lines):
            problems.append(f"{source}:{number}: label is never closed with"
                            f" `{_COMMENT_CLOSE}`")
            break
        raw = "".join(lines[index:end + 1])
        content, _, after = raw[len(_COMMENT_OPEN):].partition(_COMMENT_CLOSE)
        if after.strip():
            problems.append(
                f"{source}:{end + 1}: text after a label on the same line;"
                " put the block's text on the next line")
        close_block()
        parsed = _parse_label(content, f"{source}:{number}", problems)
        tags, note = parsed if parsed is not None else (frozenset(), "")
        label_line = number
        body = []
        index = end + 1

    close_block()
    if problems:
        raise PromptTextError("\n".join(problems))
    return Document(source, tuple(blocks))


def _parse_label(content: str, where: str,
                 problems: list[str]) -> tuple[frozenset[str], str] | None:
    """Read `always` or `requires: a, b`, and an optional `| note: ...`.

    In a label that wraps, `note:` may start a line instead of following `|`.
    Appends what is wrong to `problems` and returns None if the label can't
    be read.
    """
    split = _NOTE_SPLIT_RE.search(content)
    head = content[:split.start()] if split else content
    head = " ".join(head.split())
    note = ""
    if split:
        tail = " ".join(content[split.end():].split())
        if not tail.startswith("note:") or not tail[len("note:"):].strip():
            problems.append(f"{where}: after `|` a label takes `note: <text>`")
            return None
        note = tail[len("note:"):].strip()

    if head == "always":
        return frozenset(), note
    if not head.startswith("requires:"):
        problems.append(
            f"{where}: a label is `<!-- always -->` or"
            f" `<!-- requires: <tags> -->`, not `<!--{content}-->`")
        return None

    names = [name.strip() for name in head[len("requires:"):].split(",")]
    if not any(names):
        problems.append(f"{where}: `requires:` names no tags; use `always`"
                        " for a block every unit gets")
        return None
    bad = [name for name in names if not TAG_RE.fullmatch(name)]
    if bad:
        problems.append(
            f"{where}: not a tag: {', '.join(repr(name) for name in bad)};"
            " tags are lowercase words joined by hyphens")
        return None
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        problems.append(f"{where}: tag named twice: {', '.join(repeated)}")
        return None
    return frozenset(names), note


def select(document: Document, tags: Iterable[str]) -> list[Block]:
    """The blocks a unit with `tags` gets, in document order.

    A block is selected when the unit has every one of its tags; an `always`
    block has none, so it is always selected.
    """
    have = frozenset(tags)
    return [block for block in document.blocks if block.tags <= have]


def substitute(text: str,
               values: Mapping[str, str],
               where: str = "<prompt>") -> str:
    """Fill each `{{name}}` in `text` from `values`, in a single pass.

    Inserted values are not read again, so a value that itself contains
    `{{...}}` (a JSON example, say) reaches the output as written.

    Raises:
        PromptTextError: a token is not a value name, or has no value.
    """
    problems: list[str] = []

    def fill(match: re.Match[str]) -> str:
        name = match.group(1)
        if not VALUE_NAME_RE.fullmatch(name):
            problems.append(f"{where}: `{match.group(0)}` is not a value;"
                            " value names are lowercase words joined by"
                            " underscores")
        elif name not in values:
            problems.append(f"{where}: no value for `{match.group(0)}`")
        else:
            return values[name]
        return match.group(0)

    result = _TOKEN_RE.sub(fill, text)
    if problems:
        raise PromptTextError("\n".join(problems))
    return result


def compose(document: Document, tags: Iterable[str],
            values: Mapping[str, str]) -> str:
    """The text a unit with `tags` gets from `document`, values filled in.

    Selected blocks are joined exactly as written: label lines are dropped
    and nothing is added or trimmed, so blank lines in the file are blank
    lines in the result. Callers trim the ends if their destination needs it.

    Raises:
        PromptTextError: a selected block uses a value missing from `values`.
    """
    problems: list[str] = []
    parts: list[str] = []
    for block in select(document, tags):
        try:
            parts.append(
                substitute(block.text, values,
                           f"{document.source}:{block.line}"))
        except PromptTextError as exc:
            problems.append(str(exc))
    if problems:
        raise PromptTextError("\n".join(problems))
    return "".join(parts)


def value_names(document: Document) -> set[str]:
    """Every `{{name}}` used anywhere in `document`."""
    return {
        match.group(1)
        for block in document.blocks
        for match in _TOKEN_RE.finditer(block.text)
    }


def check(
        document: Document,
        allowed_tags: Iterable[str],
        allowed_values: Iterable[str],
        exclusive: Iterable[Iterable[str]] = (),
) -> None:
    """Check that `document` only uses tags and values its code provides.

    Args:
        document: the parsed prompt document.
        allowed_tags: the tags the code can set for this document.
        allowed_values: the `{{values}}` the code can fill in.
        exclusive: groups of tags a unit can only have one of, such as the
            harness names. A label that names two tags from the same group
            can never match, so it is reported.

    Raises:
        PromptTextError: listing every problem found.
    """
    allowed = frozenset(allowed_tags)
    names = frozenset(allowed_values)
    groups = [frozenset(group) for group in exclusive]
    problems: list[str] = []
    for block in document.blocks:
        where = f"{document.source}:{block.line}"
        unknown = sorted(block.tags - allowed)
        if unknown:
            problems.append(
                f"{where}: unknown tag {', '.join(unknown)}; this document's"
                f" tags are {', '.join(sorted(allowed)) or '(none)'}")
        for group in groups:
            clash = sorted(block.tags & group)
            if len(clash) > 1:
                problems.append(
                    f"{where}: no unit is {' and '.join(clash)} at once, so"
                    " this block can never be included")
        for match in _TOKEN_RE.finditer(block.text):
            name = match.group(1)
            if not VALUE_NAME_RE.fullmatch(name):
                problems.append(
                    f"{where}: `{match.group(0)}` is not a value; value names"
                    " are lowercase words joined by underscores")
            elif name not in names:
                problems.append(
                    f"{where}: unknown value `{match.group(0)}`; this"
                    " document's values are"
                    f" {', '.join(sorted(names)) or '(none)'}")
    if problems:
        raise PromptTextError("\n".join(problems))


@functools.cache
def _load_cached(path: Path) -> Document:
    return load(path)


@dataclasses.dataclass(frozen=True)
class PromptDocument:
    """A prompt document file and the tags and values its code can provide.

    `compose` builds a unit's text from it. `check` makes sure the file only
    uses those tags and values, and runs any extra `rules`.

    Attributes:
        path: the markdown file.
        tags: the tags the code can set.
        values: the `{{values}}` the code can fill in.
        exclusive: groups of tags a unit has at most one of, like the harness
            names.
        rules: extra checks. Each takes the parsed document and returns a
            list of problems.
    """

    path: Path
    tags: frozenset[str]
    values: frozenset[str]
    exclusive: tuple[frozenset[str], ...] = ()
    rules: tuple[Callable[[Document], list[str]], ...] = ()

    @property
    def name(self) -> str:
        """The file name, like `contract.md`."""
        return self.path.name

    def document(self) -> Document:
        """The parsed document, read once."""
        return _load_cached(self.path)

    def compose(self, tags: Iterable[str], values: Mapping[str, str]) -> str:
        """Compose the document for a unit with `tags`.

        Raises:
            PromptTextError: the code passed a tag or value this document
                doesn't declare.
        """
        tags = frozenset(tags)
        undeclared = sorted(tags -
                            self.tags) + sorted(set(values) - self.values)
        if undeclared:
            raise PromptTextError(
                f"{self.name}: not declared for this document:"
                f" {', '.join(undeclared)}")
        return compose(self.document(), tags, values)

    def check(self) -> None:
        """Check the document against its tags, values and rules.

        Raises:
            PromptTextError: listing every problem found.
        """
        document = self.document()
        problems: list[str] = []
        try:
            check(document, self.tags, self.values, self.exclusive)
        except PromptTextError as exc:
            problems.append(str(exc))
        for rule in self.rules:
            problems.extend(rule(document))
        if problems:
            raise PromptTextError("\n".join(problems))
