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
"""Frontmatter parsing and rendering for agent markdown documents."""

from __future__ import annotations

import pathlib
import re
from typing import Any, Mapping, Sequence

import yaml

from framework.utils import TpuAgentSuiteError

Path = pathlib.Path
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def parse_frontmatter_document(content: str,
                               filename: str = ""
                               ) -> tuple[dict[str, Any], str]:
    """Parse a markdown document with optional leading YAML frontmatter.

    Returns (frontmatter_dict, markdown_body). If no frontmatter is present,
    returns ({}, content).
    """
    stripped = content.lstrip()
    if not stripped.startswith("---"):
        return {}, content

    lines = stripped.splitlines(keepends=True)
    end_idx = -1
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break

    if end_idx == -1:
        raise TpuAgentSuiteError(f"unclosed YAML frontmatter in '{filename}'")

    frontmatter_raw = "".join(lines[1:end_idx])
    body = "".join(lines[end_idx + 1:]).lstrip("\r\n")
    try:
        fm = yaml.load(frontmatter_raw, Loader=_YAML_LOADER) or {}
    except yaml.YAMLError as exc:
        raise TpuAgentSuiteError(
            f"invalid YAML frontmatter in '{filename}': {exc}") from exc
    if not isinstance(fm, dict):
        raise TpuAgentSuiteError(
            f"YAML frontmatter in '{filename}' must be a mapping, got "
            f"{type(fm).__name__}. If this document begins with a markdown "
            "horizontal rule ('---'), frontmatter is expected; add required "
            "frontmatter or leading content.")
    return fm, body


def read_frontmatter_document(
        path: Path,
        filename: str | None = None,
        *,
        errors: str = "strict") -> tuple[dict[str, Any], str, str]:
    """Read a markdown file and split off its optional YAML frontmatter.

    `filename` names the file in parse errors, `path.name` by default, and
    `errors` is how undecodable bytes are handled, as for `bytes.decode`.

    Returns (frontmatter_dict, markdown_body, full_text); as with
    parse_frontmatter_document, a file without frontmatter is ({}, text, text).
    """
    text = path.read_text(encoding="utf-8", errors=errors)
    fm, body = parse_frontmatter_document(
        text, path.name if filename is None else filename)
    return fm, body, text


# A string is written plain (unquoted) only when it is a bare identifier such
# as `tpu-agent` or `high` that every YAML loader reads back unchanged;
# everything else is double-quoted. Leading digits are excluded because YAML
# 1.1 and 1.2 loaders disagree about numbers (`0o17`, `1_000`).
_PLAIN_SCALAR = re.compile(r"[A-Za-z][A-Za-z0-9_.-]*")
_SHORT_ESCAPES = {
    "\\": "\\\\",
    '"': '\\"',
    "\n": "\\n",
    "\t": "\\t",
    "\r": "\\r",
    "\0": "\\0",
}


def _is_printable(ch: str) -> bool:
    """Whether `ch` can appear unescaped in a double-quoted YAML string.

    Allows YAML's printable characters except the BOM, which some loaders
    strip, and the non-ASCII line breaks (NEL, LS, PS), which loaders turn
    into spaces.
    """
    code = ord(ch)
    return (0x20 <= code <= 0x7E or 0xA0 <= code <= 0xD7FF
            or 0xE000 <= code <= 0xFFFD and code != 0xFEFF
            or 0x10000 <= code <= 0x10FFFF) and code not in (0x2028, 0x2029)


def _double_quoted(value: str) -> str:
    """`value` as a YAML double-quoted scalar that any loader reads back."""
    out = ['"']
    for ch in value:
        if ch in _SHORT_ESCAPES:
            out.append(_SHORT_ESCAPES[ch])
        elif _is_printable(ch):
            out.append(ch)
        elif ord(ch) <= 0xFF:
            out.append(f"\\x{ord(ch):02x}")
        elif ord(ch) <= 0xFFFF:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(f"\\U{ord(ch):08x}")
    out.append('"')
    return "".join(out)


def yaml_scalar(value: str | bool | int) -> str:
    """One frontmatter value as a YAML scalar that round-trips exactly."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if not isinstance(value, str):
        raise TypeError(f"frontmatter scalars must be str, bool or int, got "
                        f"{type(value).__name__}")
    if _PLAIN_SCALAR.fullmatch(value) and yaml.load(
            value, Loader=_YAML_LOADER) == value:
        return value
    return _double_quoted(value)


def render_frontmatter(fields: Mapping[str, Any]) -> str:
    """Render `fields` as a `---` YAML frontmatter block, keeping their order.

    Use this for every generated agent and skill header instead of an
    f-string. Hand-built YAML once broke on a description containing `": "`,
    and the harness silently dropped the agent.

    Values may be str, bool, int, or a list of those (written as a block
    list). The block is parsed back before returning, so any value that would
    not read back unchanged fails the build here.
    """
    lines = ["---"]
    for key, value in fields.items():
        if not _PLAIN_SCALAR.fullmatch(key):
            raise ValueError(f"frontmatter key must be an identifier: {key!r}")
        if isinstance(value, Sequence) and not isinstance(value, str):
            if not value:
                # A bare `key:` reads back as null, not as an empty list.
                lines.append(f"{key}: []")
                continue
            lines.append(f"{key}:")
            lines.extend(f"  - {yaml_scalar(item)}" for item in value)
        else:
            lines.append(f"{key}: {yaml_scalar(value)}")
    lines.append("---")
    block = "\n".join(lines) + "\n\n"

    parsed, _ = parse_frontmatter_document(block, "<rendered frontmatter>")
    expected = {
        key:
        list(value) if isinstance(value, Sequence)
        and not isinstance(value, str) else value
        for key, value in fields.items()
    }
    if parsed != expected:
        raise TpuAgentSuiteError(
            f"rendered frontmatter does not round-trip: wrote {expected!r}, "
            f"read back {parsed!r}")
    return block
