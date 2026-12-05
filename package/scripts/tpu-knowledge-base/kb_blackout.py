#!/usr/bin/env python3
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
"""Build a knowledge base without the content an evaluation must not see.

`main` keeps every page. An eval case declares a blackout spec, and this
script turns the spec and the content's scope tags (`kb_scope.py`) into a
plan, applies the plan to a staged copy of the package, and checks the
result. The package itself is never written.

    kb_blackout.py plan  --spec <spec.yaml|json> [--package <dir>] --out <plan.json>
    kb_blackout.py apply --plan <plan.json> --root <staged package dir> [--manifest-out <file>]
    kb_blackout.py verify --plan <plan.json> --root <staged package dir>

A spec, for GLM-5.2 as a new version of a known family:

    mode: new_version          # new_family|new_version|new_tpu|incremental|new_workload|none
    family: glm
    model_id: zai-org/GLM-5.2-FP8
    tpu_gen: tpu7x
    engine: vllm-torchtpu
    workload: 8k/1k
    siblings: drop             # new_version
    start_from: <config_id>    # incremental

The plan names what goes: index rows (`remove_rows`), whole files
(`remove_paths`, package-relative), tagged sections (`remove_sections`; each
also carries its opening `marker` and `nth`, its count among earlier sections
with the same marker, which is how `apply` finds it in a staged page whose
lines moved),
golden config blocks (`remove_golden_blocks`, each with its Run-it block,
workload blocks and tables), and the `index.py get` links left dangling
once rows are removed and replaced rows answer only to their generic
keywords (`amends`: the link, or the sentence or list item that only
carries it, is dropped; a link in backticks, in `<code>` or bare). A link
the amend rules cannot drop (inside a longer code span or a fence) fails
the plan. A relative markdown link to a removed path is an amend too
(`md_link`): a list item that only carries such links goes, the link and its
separator go from a run of links, and elsewhere its text stays without the
link. It also lists the names a post-staging check and a leak verifier
search for (`search_terms`: the held-out models' names; under new_family
also the family and each of its versions, under new_version with
`siblings: drop` the target's version and newer ones with their models;
removed config and row ids), the files outside the knowledge base that
still name the held-out models (`code_knowledge`; left in place, D6, and
`plan` and `verify` warn with their count), and the replaced rows whose
`url` stays live (`url_rows_kept`, D5: what is fetched behind them is
reported by the eval, not filtered here). Sections of one page that
overlap fail the plan; a section inside a removed golden block goes with
the block.

What carries a generic replacement (`kb_scope.py`) is replaced, not
removed, and listed apart: `replace_sections` (a section with a
`kb-scope-generic` part; with its `marker`, `nth`, the `generic` text that
takes its place and its `specific` text) and `replace_rows` (a row with
`generic`; its id, table and the fields that replace its own). A plan whose
generic text names a search term fails: the replacement would leak what it
replaces.

- A row goes when its `scope` matches; its page file goes with it unless a
  surviving row reads it, and its id leaves `subjects.jsonl`. A url row into
  this repository's `package/` (the torchtitan wiki's `kb-torchtitan-*`)
  counts as reading that local file.
- A row with `generic` stays, its `generic` fields in place of its own and
  without `scope` or `generic`, unless it reads a file the plan removes.
- A section with a generic part is replaced by that text, markers and all.
- A page goes when its frontmatter `scope` matches, with every row reading
  it. A golden model page goes when its model card does (its frontmatter
  `scope`, else a `model_card` for its model); its row follows the page, not
  the row's own tag. A model page that keeps its card keeps its file, even
  with no config left. The model index is rendered again after `apply`.
- The registry is read from `--package`, never from `--root`.
- `apply` writes only under `data/` and `references/` of `--root`, and
  replaces a file rather than writing into it, so a staged copy that shares
  files with its base by hard link leaves the base alone. It refuses this
  repository's package as `--root`, and any path that resolves outside
  `--root` (a symlinked `data/`): stage those trees as copies or hard
  links.
- `--root` is the staged copy an evaluation builds from the installed
  package, after translation: `references/` holds only the files a skill or
  agent lists, without their frontmatter. `apply` finds a section by its
  marker and `nth`, not its lines, so a page whose lines moved is still
  edited. A file the plan removes, cuts or replaces in that `--root` lacks
  fails `apply` as stale; a file the plan only amends and `--root` does not
  hold (an unshipped reference) is skipped and counted
  (`amend_only_files_absent`), since nothing in it can dangle. `apply` is
  not idempotent: run again on the same root, it fails as stale.

Hand-written patches, for content that cannot be tagged yet, live under
`eval/kb-blackout/<name>/` beside the package (`--hand-patches` to point
elsewhere; with `--package` other than this repository's package and no
`--hand-patches`, a missing default directory is an error, so a staged
package never silently skips them): a `patch.json` with `owner`, `expires` (YYYY-MM-DD), `reason` and
`applies_to` (spec keys to match, `mode` may be a list), and
`<package-relative path>.edits.json` files with `framework/builder/overlays.py`
semantics. Edits are checked, in order, against each file as the plan's
cuts and amends leave it, which is what `apply` edits. A patch past its
expiry, or an edit whose target text is gone, fails the plan (and `apply`)
loudly. The plan's `digest` names a patch file by its path under the patch
root, so it does not depend on where the checkout sits.

`verify` exits 0 when the staged copy holds none of the plan's content, each
replacement landed (its generic text present, its specific text gone), every
link under the page, wiki and references trees resolves, the model index is
current and no text file under `data/` (nor a `references/` file the plan
edits) names a search term outside scope tags, `code_knowledge` and
MENTION_ALLOWLIST (`mention` findings); else 1, with the findings as JSON
on stdout. Any command exits 2 on a spec, plan or patch it cannot use.
"""

import argparse
import contextlib
import datetime
import hashlib
import importlib.util
import inspect
import json
import pathlib
import posixpath
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
PACKAGE_DIR = HERE.parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"kb_blackout_{name}",
                                                  HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


kb_scope = _load("kb_scope")
catalog = _load("catalog")

KB = kb_scope.KB_DATA
INDEX_DIR = kb_scope.INDEX_DIR
PAGE_DIR = kb_scope.PAGE_DIR
WIKI_DIR = kb_scope.WIKI_DIR
SUBJECTS = "subjects.jsonl"
# Where the plan may write: the knowledge base's data and the references.
WRITABLE = ("data/", "references/")
# Trees whose markdown is scanned for tags and for links to amend.
PAGE_TREES = (PAGE_DIR, WIKI_DIR)
LINK_TREES = (PAGE_DIR, WIKI_DIR, "references")
# A url row into this repository's package reads the local file.
REPO_URL = re.compile(
    r"^https://github\.com/google-pytorch/tpu-agent-suite/blob/[^/]+/"
    r"package/(.+)$")
LINK = re.compile(r"index\.py get ([^\s`)<]+)")
# A relative markdown link: [text](target), target without a scheme.
MD_LINK = re.compile(r"\[([^\]\n]*)\]\(([^)\s]+)\)")
CODE_TEXT = {".md", ".py", ".json", ".yaml", ".yml", ".txt", ".sh", ".toml"}
EDITS_SUFFIX = ".edits.json"


class BlackoutError(RuntimeError):
    """A plan that cannot be built or applied as written."""


def _write(path: pathlib.Path, text: str) -> None:
    """Replace `path` with `text`, as a new file: a staged copy may share
    files with its base by hard link, and writing through one would edit
    the base."""
    tmp = path.with_name(path.name + ".kb-blackout.tmp")
    tmp.write_text(text, "utf-8")
    tmp.replace(path)


# --- reading a package ------------------------------------------------------


def _read_rows(root: pathlib.Path) -> list[tuple[str, dict]]:
    """(table name, row) for every entry row."""
    out = []
    for path in sorted((root / INDEX_DIR).glob("*.jsonl")):
        if path.name in kb_scope.NOT_ENTRIES:
            continue
        for n, line in enumerate(path.read_text("utf-8").splitlines(), 1):
            if line.strip():
                try:
                    out.append((path.name, json.loads(line)))
                except json.JSONDecodeError as e:
                    raise BlackoutError(f"{path.name}:{n}: {e}") from e
    return out


def row_paths(row: dict, root: pathlib.Path) -> list[str]:
    """The package-relative files a row reads: its page, its file, or the
    local copy of a url into this repository's package."""
    if row.get("page"):
        return [f"{PAGE_DIR}/{row['page']}"]
    if row.get("file"):
        return [row["file"]]
    m = REPO_URL.match(row.get("url") or "")
    if m and (root / m.group(1)).is_file():
        return [m.group(1)]
    return []


def _markdown(root: pathlib.Path, trees) -> list[str]:
    out = []
    for tree in trees:
        base = root / tree
        if base.is_dir():
            out += [
                p.relative_to(root).as_posix()
                for p in sorted(base.rglob("*.md")) if p.is_file()
            ]
    return out


def is_model_page(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return (rel == f"{PAGE_DIR}/{name}" and name != kb_scope.INDEX_PAGE
            and pathlib.PurePosixPath(name).match(kb_scope.MODEL_PAGE_GLOB))


def content_hash(root: pathlib.Path,
                 extra: list[pathlib.Path] = (),
                 extra_root: pathlib.Path | None = None) -> str:
    """sha256 over every file under data/ and references/ (and `extra`).
    Each file is named by its path relative to `root`, or to `extra_root`
    for an `extra` file under it, so the digest does not depend on where
    the checkout sits."""
    h = hashlib.sha256()
    files = []
    for tree in ("data", "references"):
        base = root / tree
        if base.is_dir():
            files += [p for p in base.rglob("*") if p.is_file()]
    files = sorted(set(files), key=lambda p: p.relative_to(root).as_posix())
    for p in files + sorted(extra):
        if p.is_relative_to(root):
            rel = p.relative_to(root).as_posix()
        elif extra_root is not None and p.is_relative_to(extra_root):
            rel = "hand-patches/" + p.relative_to(extra_root).as_posix()
        else:
            rel = p.as_posix()
        if "__pycache__" in rel:
            continue
        h.update(rel.encode())
        h.update(b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def load_spec_file(path: pathlib.Path) -> dict:
    """A spec from a JSON or YAML file: the spec itself, or a mapping (an
    eval case) holding it under `kb_blackout`."""
    text = path.read_text("utf-8")
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        try:
            raw = kb_scope.load_yaml(text)
        except Exception as e:  # pylint: disable=broad-except  # YAMLError
            raise BlackoutError(f"{path}: neither JSON nor YAML: {e}") from e
    if isinstance(raw, dict) and isinstance(raw.get("kb_blackout"), dict):
        raw = raw["kb_blackout"]
    return raw


# --- editing text -----------------------------------------------------------


def golden_block_ranges(text: str, config_ids) -> dict[str, tuple[int, int]]:
    """config id -> (first, last) 1-based lines of its block: the heading
    that holds only this config, the yaml block, its Run-it, its workload
    blocks and tables, up to the next config or a heading at the same
    level or above."""
    lines = text.splitlines()
    fences = []  # (open line, close line, lang, body)
    i = 0
    while i < len(lines):
        m = re.match(r"^```(\w*)\s*$", lines[i])
        if m:
            j = i + 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            fences.append((i, j, m.group(1), "\n".join(lines[i + 1:j])))
            i = j + 1
            continue
        i += 1
    inside = set()
    for a, b, _, _ in fences:
        inside.update(range(a, b + 1))
    headings = [(n, len(re.match(r"^(#+)", ln).group(1)))
                for n, ln in enumerate(lines)
                if n not in inside and re.match(r"^#{1,6} ", ln)]
    configs = []  # (fence line, id)
    for a, _, lang, body in fences:
        if lang != "yaml":
            continue
        try:
            data = kb_scope.load_yaml(body)
        except Exception:  # pylint: disable=broad-except
            continue
        if isinstance(data, dict) and "id" in data and "slice" in data:
            configs.append((a, str(data["id"])))

    def start_of(k: int) -> tuple[int, int]:
        """The first line of config k, and the level of the heading that
        ends it (6 when the block has no heading of its own)."""
        fence = configs[k][0]
        prev = configs[k - 1][0] if k else -1
        above = [(n, lv) for n, lv in headings if prev < n < fence]
        if above:
            n, lv = above[-1]
            nxt = next((m for m, l2 in headings if m > n and l2 <= lv),
                       len(lines))
            if sum(1 for f, _ in configs if n < f < nxt) == 1:
                return n, lv
        return fence, 6

    out = {}
    for k, (fence, cid) in enumerate(configs):
        if cid not in config_ids:
            continue
        first, level = start_of(k)
        last = len(lines) - 1
        if k + 1 < len(configs):
            last = start_of(k + 1)[0] - 1
        stop = next((n for n, lv in headings if n > fence and lv <= level),
                    None)
        if stop is not None:
            last = min(last, stop - 1)
        out[cid] = (first + 1, last + 1)
    return out


def drop_lines(text: str, ranges, replace: dict | None = None) -> str:
    """`text` without the 1-based inclusive line ranges; a blank line left on
    both sides of a cut is kept once. `replace` maps the first line of a
    range to the text that takes its place."""
    lines = text.splitlines()
    gone = set()
    for a, b in ranges:
        gone.update(range(a - 1, b))
    starts = {a - 1: t for a, t in (replace or {}).items()}
    out: list[str] = []
    cut = False
    for n, ln in enumerate(lines):
        if n in starts:
            out += starts[n].splitlines()
            cut = False
            continue
        if n in gone:
            cut = True
            continue
        if cut and not ln.strip() and (not out or not out[-1].strip()):
            continue
        cut = False
        out.append(ln)
    while out and not out[-1].strip():
        out.pop()
    return "\n".join(out) + ("\n" if text.endswith("\n") and out else "")


def _code(key: str) -> str:
    return r"`index\.py get " + re.escape(key) + "`"


def links_to(text: str, key: str) -> bool:
    """Whether `text` still holds an `index.py get <key>` link, in any form
    `LINK` reads (backticks, `<code>`, bare)."""
    return key in LINK.findall(text)


def _backtick_links(text: str, key: str) -> str:
    """`text` with `<code>index.py get <key></code>` and a bare
    `index.py get <key>` (outside code spans and fences) written in
    backticks, so one set of rules drops every form. A form this does not
    rewrite (inside a longer code span or a fence) is left for the caller's
    `links_to` check."""
    k = re.escape(key)
    code = f"`index.py get {key}`"
    html = re.compile(rf"<code>\s*index\.py get {k}\s*</code>")
    bare = re.compile(rf"(?<![\w./-])index\.py get {k}(?![^\s`)<])")
    out = []
    fence = False
    for ln in text.splitlines(keepends=True):
        if kb_scope.FENCE.match(ln):
            fence = not fence
        if fence or kb_scope.FENCE.match(ln):
            out.append(ln)
            continue
        ln = html.sub(lambda _: code, ln)
        parts = ln.split("`")
        for i in range(0, len(parts), 2):  # outside code spans
            parts[i] = bare.sub(lambda _: code, parts[i])
        out.append("`".join(parts))
    return "".join(out)


def amend_text(text: str, key: str) -> str:
    """`text` without its `index.py get <key>` links (D4): the link and its
    parenthetical gloss from a list of links, a parenthetical that only
    carries it, a list item or sentence that only carries it. A link in
    `<code>` or bare is read as one in backticks."""
    text = _backtick_links(text, key)
    link = _code(key)
    gloss = r"(?:\s*\([^()\n]*(?:\n[^()\n]*)?\))?"
    lines = text.splitlines(keepends=True)
    out = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        # A list item whose content is a label and this link.
        if re.match(
                rf"^\s*(?:[-*+]|\d+\.)\s+(?:[^`\n]*:\s*)?{link}{gloss}\.?\s*$",
                ln):
            indent = len(ln) - len(ln.lstrip())
            i += 1
            while i < len(lines) and lines[i].strip() and (
                    len(lines[i]) - len(lines[i].lstrip()) > indent) and \
                    not re.match(r"^\s*(?:[-*+]|\d+\.)\s", lines[i]):
                i += 1
            continue
        out.append(ln)
        i += 1
    text = "".join(out)
    for pat, repl in (
        (rf"\s*\((?:see\s+)?{link}\)", ""),  # (link) or (see link)
        (rf",\s+(?:and\s+|or\s+)?{link}{gloss}", ""),  # ..., link
        (rf"{link}{gloss},\s+", ""),  # link, ...
        (rf"\s+(?:and|or)\s+{link}{gloss}", ""),  # x and link
        (rf"{link}{gloss}\s+(?:and|or)\s+", ""),  # link and x
        (rf"(?:[Ss]ee\s+)?{link}", None),  # anything else
    ):
        if repl is not None:
            text = re.sub(pat, repl, text)
            continue
        text = _drop_sentences(text, pat)
    return text


def md_target(rel: str, href: str) -> str | None:
    """The package-relative path a markdown link in `rel` points at, or
    None for a URL, an absolute path or an in-page anchor."""
    href = href.split("#", 1)[0].split("?", 1)[0]
    if not href or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", href) or \
            href.startswith("/"):
        return None
    return posixpath.normpath(posixpath.join(posixpath.dirname(rel), href))


def amend_md_link(text: str, href: str) -> str:
    """`text` without its markdown links to `href` (D4, for relative links to
    a removed page): a list item that only carries such links goes; the link
    and its separator go from a run of links; a parenthetical that only
    carries it goes; anywhere else the link text stays and the link goes."""
    one = r"\[[^\]\n]*\]\(" + re.escape(href) + r"\)"
    any_link = r"\[[^\]\n]*\]\([^)\s]+\)"
    lines = text.splitlines(keepends=True)
    out = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        m = re.match(
            rf"^(\s*)(?:[-*+]|\d+\.)\s+(?:[^\[\n]*:\s*)?((?:{any_link}"
            rf"(?:,\s*|\s+and\s+|\s+or\s+)?)+)[.;]?\s*$", ln)
        if m and re.search(one, m.group(2)) and all(
                target == href
                for target in re.findall(r"\]\(([^)\s]+)\)", m.group(2))):
            indent = len(m.group(1))
            i += 1
            while i < len(lines) and lines[i].strip() and (
                    len(lines[i]) - len(lines[i].lstrip()) > indent) and \
                    not re.match(r"^\s*(?:[-*+]|\d+\.)\s", lines[i]):
                i += 1
            continue
        out.append(ln)
        i += 1
    text = "".join(out)
    for pat, repl in (
        (rf"\s*\((?:see\s+)?{one}\)", ""),  # (link) or (see link)
        (rf"(?<=\)),\s+(?:and\s+|or\s+)?{one}", ""),  # link, link
        (rf"{one},\s+(?=\[)", ""),  # link, link ...
        (rf"(?<=\))\s+(?:and|or)\s+{one}", ""),  # link and link
        (rf"{one}\s+(?:and|or)\s+(?=\[)", ""),  # link and link ...
    ):
        text = re.sub(pat, repl, text)
    return re.sub(r"\[([^\]\n]*)\]\(" + re.escape(href) + r"\)", r"\1", text)


def dangling_md_links(root: pathlib.Path, trees=LINK_TREES) -> list[dict]:
    """Relative markdown links under `trees` of `root` whose target is
    missing."""
    root = pathlib.Path(root)
    out = []
    for rel in _markdown(root, trees):
        for n, line in enumerate((root / rel).read_text("utf-8").splitlines(),
                                 1):
            for _, href in MD_LINK.findall(line):
                target = md_target(rel, href)
                if target and not (root / target).exists():
                    out.append({"path": rel, "line": n, "link": href})
    return out


def _drop_sentences(text: str, pat: str) -> str:
    """Drop the sentence holding each remaining match; in a table row, only
    the link."""
    bullet = r"(?m)^[ \t]*(?:[-*+]|\d+\.)[ \t]+"
    # The next list item: anchored to a line start, so a ` - ` right after
    # the link on its own line is text, not a bullet.
    next_item = r"\n[ \t]*(?:[-*+]|\d+\.)[ \t]+"
    while True:
        m = re.search(pat, text)
        if not m:
            return text
        line_start = text.rfind("\n", 0, m.start()) + 1
        line_end = text.find("\n", m.end())
        line_end = len(text) if line_end < 0 else line_end
        if text[line_start:line_end].lstrip().startswith("|"):
            text = text[:m.start()] + text[m.end():]
            continue
        start = text.rfind("\n\n", 0, m.start())
        start = 0 if start < 0 else start + 2
        items = list(re.finditer(bullet, text[start:m.start()]))
        if items:
            start += items[-1].end()
        end = text.find("\n\n", m.end())
        end = len(text) if end < 0 else end
        nxt = re.search(next_item, text[m.end():end])
        if nxt:
            end = m.end() + nxt.start()
        stops = list(re.finditer(r"[.!?](?=\s)", text[start:m.start()]))
        cut_from = start + (stops[-1].end() if stops else 0)
        tail = re.search(r"[.!?](?=\s|$)", text[m.end():end])
        cut_to = m.end() + tail.end() if tail else end
        rest = text[cut_to:]
        if cut_from == start:
            rest = rest.lstrip(" \t")
        text = text[:cut_from] + rest
        # A list item left with only its bullet goes.
        text = re.sub(r"(?m)^[ \t]*(?:[-*+]|\d+\.)[ \t]*\n", "", text)


# --- hand-written patches ---------------------------------------------------


def _hand_patch_root(package_dir: pathlib.Path) -> pathlib.Path:
    return package_dir.parent / "eval" / "kb-blackout"


def _applies(applies_to: dict, spec: dict) -> bool:
    for key, want in (applies_to or {}).items():
        have = spec.get(key)
        if isinstance(want, list):
            if have not in want:
                return False
        elif have != want:
            return False
    return True


def _json_file(path: pathlib.Path, name: str):
    try:
        return json.loads(path.read_text("utf-8"))
    except json.JSONDecodeError as e:
        raise BlackoutError(f"{name}: not JSON: {e}") from e


def hand_edits(spec: dict,
               package_dir: pathlib.Path,
               root: pathlib.Path | None,
               today: datetime.date | None = None,
               text_of=None) -> list[dict]:
    """The hand-written edits that apply to `spec`, checked against the
    package as the plan's cuts leave it (`text_of(rel)`, by default the
    file as it is), in order, as `apply` makes them. Raises BlackoutError for
    an expired patch or a stale edit."""
    if root is None or not root.is_dir():
        return []
    today = today or datetime.date.today()
    out = []
    for patch_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        meta_path = patch_dir / "patch.json"
        if not meta_path.is_file():
            raise BlackoutError(f"{patch_dir.name}: no patch.json")
        meta = _json_file(meta_path, f"{patch_dir.name}/patch.json")
        for key in ("owner", "expires", "applies_to"):
            if key not in meta:
                raise BlackoutError(f"{patch_dir.name}: patch.json needs "
                                    f"`{key}`")
        if not _applies(meta["applies_to"], spec):
            continue
        if datetime.date.fromisoformat(meta["expires"]) < today:
            raise BlackoutError(f"{patch_dir.name}: expired {meta['expires']} "
                                f"(owner {meta['owner']})")
        for f in sorted(patch_dir.rglob("*" + EDITS_SUFFIX)):
            rel = f.relative_to(patch_dir).as_posix()[:-len(EDITS_SUFFIX)]
            raw = _json_file(f, f"{patch_dir.name}/{rel}{EDITS_SUFFIX}")
            edits = raw.get("edits") if isinstance(raw, dict) else raw
            if not isinstance(edits, list) or not edits:
                raise BlackoutError(f"{patch_dir.name}/{rel}: no edits")
            _check_writable(rel)
            target = package_dir / rel
            if not target.is_file():
                raise BlackoutError(f"{patch_dir.name}: stale, {rel} is gone")
            content = (text_of(rel) if text_of else target.read_text("utf-8"))
            for k, e in enumerate(edits):
                if not (isinstance(e, dict)
                        and isinstance(e.get("target"), str) and e["target"]
                        and isinstance(e.get("replacement"), str)):
                    raise BlackoutError(f"{patch_dir.name}/{rel} edit #{k}: "
                                        "needs `target` and `replacement`")
                if e["target"] not in content:
                    raise BlackoutError(
                        f"{patch_dir.name}/{rel} edit #{k}: stale, target "
                        "text not found after the plan's cuts")
                content = content.replace(e["target"], e["replacement"])
            out.append({
                "patch": patch_dir.name,
                "owner": meta["owner"],
                "expires": meta["expires"],
                "path": rel,
                "edits": edits,
            })
    return out


def _check_writable(rel: str, root: pathlib.Path | None = None) -> None:
    """`rel` is under data/ or references/ and, under `root`, resolves
    inside it: a symlinked directory or file would write through to
    whatever it points at."""
    if (rel.startswith("/") or ".." in pathlib.PurePosixPath(rel).parts
            or not rel.startswith(WRITABLE)):
        raise BlackoutError(f"{rel}: the plan writes only under data/ and "
                            "references/")
    if root is not None and not (root / rel).resolve().is_relative_to(root):
        raise BlackoutError(f"{rel}: resolves outside {root} (a symlink); "
                            "stage data/ and references/ as copies or hard "
                            "links")


# --- plan -------------------------------------------------------------------


def _surviving(rows, removed: set[str]):
    return [r for _, r in rows if r.get("id") not in removed]


def edit_file(text: str, sections, block_ids, links, replaced=(),
              md_links=()) -> str:
    """One file after its section cuts and replacements, golden block cuts
    and amends."""
    spans = sorted([(s["start_line"], s["end_line"])
                    for s in sections] + [(s["start_line"], s["end_line"])
                                          for s in replaced])
    for (a1, b1), (a2, b2) in zip(spans, spans[1:]):
        if a2 <= b1:
            raise BlackoutError(f"sections at lines {a1}-{b1} and {a2}-{b2} "
                                "overlap")
    blocks = []
    if block_ids:
        found = golden_block_ranges(text, set(block_ids))
        missing = sorted(set(block_ids) - set(found))
        if missing:
            raise BlackoutError(f"golden blocks not found: {missing}")
        blocks = list(found.values())
    # A block's range runs to the next heading, so a tagged section can
    # start in its tail: the block then ends before the section. A section
    # inside a block goes with the block; one that starts before a block
    # and ends inside it is an error.
    for a, b in spans:
        for k, (c, d) in enumerate(blocks):
            if c < a <= d < b:
                blocks[k] = (c, a - 1)
            elif a < c <= b < d or (a < c and d < b):
                raise BlackoutError(f"section at lines {a}-{b} straddles a "
                                    f"golden block at lines {c}-{d}")
    inside = {(a, b) for a, b in spans for c, d in blocks if c <= a and b <= d}
    ranges = [r for r in spans if r not in inside] + blocks
    swap = {
        s["start_line"]: s["generic"]
        for s in replaced if (s["start_line"], s["end_line"]) not in inside
    }
    if ranges:
        text = drop_lines(text, ranges, swap)
    for key in links:
        text = amend_text(text, key)
    for href in md_links:
        text = amend_md_link(text, href)
    return text


def build_plan(raw_spec: dict,
               package_dir: pathlib.Path = PACKAGE_DIR,
               hand_patch_root: pathlib.Path | None = None,
               today: datetime.date | None = None) -> dict:
    """The plan for `raw_spec` against `package_dir` (read only)."""
    package_dir = pathlib.Path(package_dir).resolve()
    if hand_patch_root is None and package_dir != PACKAGE_DIR.resolve() \
            and not _hand_patch_root(package_dir).is_dir():
        raise BlackoutError(
            f"no hand patches at {_hand_patch_root(package_dir)}: pass "
            "--hand-patches (this repo's eval/kb-blackout) when --package is "
            "not this repo's package")
    registry = kb_scope.load_registry(package_dir)
    spec = kb_scope.load_spec(raw_spec, registry)
    rows = _read_rows(package_dir)
    removed_rows: set[str] = set()
    removed_paths: set[str] = set()
    sections: list[dict] = []
    replaced_sections: list[dict] = []
    replaced_rows: dict[str, dict] = {}
    blocks: list[dict] = []
    reasons: dict[str, str] = {}

    for rel in _markdown(package_dir, PAGE_TREES):
        text = (package_dir / rel).read_text("utf-8")
        if rel == f"{PAGE_DIR}/{kb_scope.INDEX_PAGE}":
            continue  # generated; rendered again after apply
        if is_model_page(rel):
            front, items = kb_scope.golden_blocks(text)
            card = kb_scope.model_page_scope(front)
            out, why = kb_scope.decide(card, spec, registry)
            if out:
                removed_paths.add(rel)
                reasons[rel] = why
                continue
            for item in items:
                out, why = kb_scope.decide(item["scope"], spec, registry,
                                           item["config_id"])
                if out:
                    blocks.append({
                        "path": rel,
                        "config_id": item["config_id"]
                    })
                    reasons[f"{rel}#{item['config_id']}"] = why
        else:
            scope = kb_scope.page_scope(text)
            if scope is not None:
                errs = kb_scope.scope_errors(scope, f"{rel}: scope")
                if errs:
                    raise BlackoutError("; ".join(errs))
                out, why = kb_scope.decide(scope, spec, registry)
                if out:
                    removed_paths.add(rel)
                    reasons[rel] = why
                    continue
        for sec in kb_scope.find_sections(text, rel):
            out, why = kb_scope.decide(sec.scope, spec, registry)
            if not out:
                continue
            entry = {
                "path": rel,
                "start_line": sec.start_line,
                "end_line": sec.end_line,
                "marker": sec.marker,
                "nth": sec.nth,
            }
            if sec.generic is not None:
                entry["generic"] = sec.generic
                entry["specific"] = sec.specific(text)
                replaced_sections.append(entry)
                why += "; replaced by its generic part"
            else:
                sections.append(entry)
            reasons[f"{rel}:{sec.start_line}"] = why

    model_pages = {f"{PAGE_DIR}/{m.page}.md" for m in registry.models}
    for table, row in rows:
        paths = row_paths(row, package_dir)
        if any(p in model_pages for p in paths):
            continue  # a model page's row follows the page
        scope = row.get("scope")
        if scope is None:
            continue
        errs = kb_scope.scope_errors(scope, f"{row.get('id')}: scope")
        if errs:
            raise BlackoutError("; ".join(errs))
        out, why = kb_scope.decide(scope, spec, registry)
        if not out:
            continue
        errs = catalog.generic_errors(row)
        if errs:
            raise BlackoutError("; ".join(errs))
        if "generic" in row:
            replaced_rows[row["id"]] = {
                "id": row["id"],
                "table": table,
                "generic": row["generic"],
            }
            reasons[row["id"]] = why + "; replaced by its generic fields"
        else:
            removed_rows.add(row["id"])
            reasons[row["id"]] = why

    # Rows that read a removed file go; files only removed rows read go.
    changed = True
    while changed:
        changed = False
        for _, row in rows:
            if row["id"] in removed_rows:
                continue
            if any(p in removed_paths for p in row_paths(row, package_dir)):
                removed_rows.add(row["id"])
                if replaced_rows.pop(row["id"], None):
                    reasons[row["id"]] = "reads a removed file"
                reasons.setdefault(row["id"], "reads a removed file")
                changed = True
        kept = set()
        for _, row in rows:
            if row["id"] not in removed_rows:
                kept.update(row_paths(row, package_dir))
        for _, row in rows:
            if row["id"] not in removed_rows:
                continue
            for p in row_paths(row, package_dir):
                if p not in kept and p not in removed_paths and (package_dir /
                                                                 p).is_file():
                    removed_paths.add(p)
                    reasons.setdefault(p, f"read only by {row['id']}")
                    changed = True

    sections = [s for s in sections if s["path"] not in removed_paths]
    replaced_sections = [
        s for s in replaced_sections if s["path"] not in removed_paths
    ]
    blocks = [b for b in blocks if b["path"] not in removed_paths]

    # Links left dangling, after the cuts and the row swaps: a replaced row
    # answers only to its generic keywords.
    every = [r for _, r in rows]
    alive = [
        swap_row(r, replaced_rows[r["id"]]["generic"])
        if r.get("id") in replaced_rows else r
        for r in _surviving(rows, removed_rows)
    ]
    by_path_sections: dict[str, list] = {}
    for s in sections:
        by_path_sections.setdefault(s["path"], []).append(s)
    by_path_replaced: dict[str, list] = {}
    for s in replaced_sections:
        by_path_replaced.setdefault(s["path"], []).append(s)
    by_path_blocks: dict[str, list] = {}
    for b in blocks:
        by_path_blocks.setdefault(b["path"], []).append(b["config_id"])
    amends = []
    after_cuts: dict[str, str] = {}
    for rel in _markdown(package_dir, LINK_TREES):
        if rel in removed_paths or rel == f"{PAGE_DIR}/{kb_scope.INDEX_PAGE}":
            continue
        text = (package_dir / rel).read_text("utf-8")
        text = edit_file(text, by_path_sections.get(rel, []),
                         by_path_blocks.get(rel, []), [],
                         by_path_replaced.get(rel, []))
        links, md_links = [], []
        for key in dict.fromkeys(LINK.findall(text)):
            if catalog.find(every, key) and not catalog.find(alive, key):
                links.append(key)
        for href in dict.fromkeys(h for _, h in MD_LINK.findall(text)):
            if md_target(rel, href) in removed_paths:
                md_links.append(href)
        if links or md_links:
            text = edit_file(text, [], [], links, (), md_links)
            left = [k for k in links if links_to(text, k)]
            if left:
                raise BlackoutError(f"{rel}: cannot drop the `index.py get` "
                                    f"links to {left}; write each as "
                                    "`index.py get <key>`")
        amends += [{"path": rel, "link": k} for k in links]
        amends += [{"path": rel, "md_link": h} for h in md_links]
        after_cuts[rel] = text

    def cut_text(rel: str) -> str:
        """A file as the plan's cuts and amends leave it, before any hand
        edit."""
        if rel not in after_cuts:
            after_cuts[rel] = edit_file((package_dir / rel).read_text("utf-8"),
                                        by_path_sections.get(rel, []),
                                        by_path_blocks.get(rel, []), [],
                                        by_path_replaced.get(rel, []))
        return after_cuts[rel]

    edits = hand_edits(
        spec.as_dict(), package_dir, hand_patch_root if hand_patch_root
        is not None else _hand_patch_root(package_dir), today, cut_text)
    for e in edits:
        if e["path"] in removed_paths:
            raise BlackoutError(f"{e['patch']}: stale, {e['path']} is removed "
                                "by the plan")

    root = (hand_patch_root
            if hand_patch_root is not None else _hand_patch_root(package_dir))
    patch_files = [
        p for e in edits for p in sorted((root / e["patch"]).rglob("*"))
        if p.is_file()
    ]
    digest = hashlib.sha256(
        (json.dumps(spec.as_dict(), sort_keys=True) +
         content_hash(package_dir, patch_files, root)).encode()).hexdigest()
    held = held_out_names(spec, registry, removed_paths)
    plan = {"spec": spec.as_dict(), "digest": digest}
    plan["remove_rows"] = sorted(removed_rows)
    plan["remove_paths"] = sorted(removed_paths)
    plan["remove_sections"] = sorted(sections,
                                     key=lambda s:
                                     (s["path"], s["start_line"]))
    plan["remove_golden_blocks"] = sorted(blocks,
                                          key=lambda b:
                                          (b["path"], b["config_id"]))
    plan["replace_sections"] = sorted(replaced_sections,
                                      key=lambda s:
                                      (s["path"], s["start_line"]))
    plan["replace_rows"] = sorted(replaced_rows.values(),
                                  key=lambda r: r["id"])
    by_id = {r.get("id"): r for _, r in rows}
    plan["url_rows_kept"] = [
        {
            "id": rid,
            "url": by_id[rid]["url"]
        } for rid in sorted(replaced_rows)
        if by_id[rid].get("url") and not REPO_URL.match(by_id[rid]["url"])
    ]
    plan["amends"] = sorted(
        amends,
        key=lambda a: (a["path"], a.get("link", ""), a.get("md_link", "")))
    plan["search_terms"] = search_terms(held, registry, removed_paths, blocks,
                                        removed_rows,
                                        family_terms(spec, registry))
    leaks = generic_leaks(plan)
    if leaks:
        raise BlackoutError("generic text names what it replaces: " +
                            "; ".join(leaks))
    plan["code_knowledge"] = code_knowledge(package_dir, held, removed_paths)
    plan["reasons"] = dict(sorted(reasons.items()))
    if edits:
        plan["hand_edits"] = edits
    for rel in plan["remove_paths"]:
        _check_writable(rel)
    return plan


def generic_leaks(plan: dict) -> list[str]:
    """Where a replacement's generic text names one of the plan's search
    terms."""
    pat = kb_scope.mention_pattern(plan["search_terms"])
    if pat is None:
        return []
    out = []
    for s in plan["replace_sections"]:
        m = pat.search(s["generic"])
        if m:
            out.append(f"{s['path']}:{s['start_line']} names {m.group(0)!r}")
    for r in plan["replace_rows"]:
        m = pat.search(json.dumps(r["generic"], ensure_ascii=False))
        if m:
            out.append(f"row {r['id']} names {m.group(0)!r}")
    return out


def held_out_names(spec, registry, removed_paths) -> list[str]:
    """Names of the models whose card the plan removes, and the target of a
    new family or version."""
    names: list[str] = []
    for m in registry.models:
        if f"{PAGE_DIR}/{m.page}.md" in removed_paths:
            names += m.names()
    if spec.mode in ("new_family", "new_version") and spec.model_id:
        names += kb_scope.name_forms(spec.model_id)
    return list(dict.fromkeys(names))


def family_terms(spec, registry) -> list[str]:
    """The family- and version-level names a spec holds out beyond its
    models' own: under new_family the family (`glm`), each registry version
    of it (`GLM-5.2`, `glm5.2`, `GLM-5`) and every model of it; under
    new_version with `siblings: drop` the target's version and every newer
    one, with the registry models of those versions."""
    fam = kb_scope.family_of(spec.family)
    if not fam or spec.mode not in ("new_family", "new_version"):
        return []
    if spec.mode == "new_version" and spec.siblings != "drop":
        return []
    target = kb_scope.target_of(spec, registry)
    members = [m for m in registry.models if m.family == fam]
    if spec.mode == "new_version":
        if target.version is None:
            versions = {target.version}
        else:
            versions = {target.version} | {
                m.version
                for m in members
                if kb_scope.compare_versions(m.version, target.version) in (
                    1, None)
            }
        members = [m for m in members if m.version in versions]
        terms = []
    else:
        versions = {m.version for m in members} | {target.version}
        terms = [fam]
    for v in sorted(x for x in versions if x):
        terms += [f"{fam}-{v}", f"{fam}{v}"]
        if spec.mode == "new_family" and "." in v:
            major = v.split(".", 1)[0]
            terms += [f"{fam}-{major}", f"{fam}{major}"]
    for m in members:
        terms += m.names()
    return list(dict.fromkeys(terms))


def search_terms(held,
                 registry,
                 removed_paths,
                 blocks,
                 removed_rows,
                 family=()):
    """What a post-staging grep and the leak verifier look for: held-out
    model names, the family- and version-level names the spec holds out
    (`family_terms`), removed golden config ids, removed row ids."""
    terms = list(held) + list(family)
    terms += [b["config_id"] for b in blocks]
    for m in registry.models:
        if f"{PAGE_DIR}/{m.page}.md" in removed_paths:
            terms += m.config_ids
    terms += sorted(removed_rows)
    return list(dict.fromkeys(t for t in terms if t))


def code_knowledge(package_dir: pathlib.Path, names: list[str],
                   removed_paths) -> list[str]:
    """Files outside the knowledge base's data that name a held-out model
    (D6: left in place, recorded in the manifest)."""
    pat = kb_scope.mention_pattern(names)
    if pat is None:
        return []
    skip = (f"{KB}/", f"{WIKI_DIR}/", "tests/")
    out = []
    for p in sorted(package_dir.rglob("*")):
        if not p.is_file() or p.suffix not in CODE_TEXT:
            continue
        rel = p.relative_to(package_dir).as_posix()
        if rel.startswith(skip) or rel in removed_paths or \
                "__pycache__" in rel:
            continue
        try:
            text = p.read_text("utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if pat.search(text):
            out.append(rel)
    return out


# --- apply ------------------------------------------------------------------


@contextlib.contextmanager
def _golden_root(root: pathlib.Path):
    """golden_configs with its page directory pointed at `root`'s."""
    gc = kb_scope.golden_configs()
    saved = (gc.PAGE_DIR, gc.INDEX_PAGE, gc.TABLE)
    gc.PAGE_DIR = root / PAGE_DIR
    gc.INDEX_PAGE = root / PAGE_DIR / kb_scope.INDEX_PAGE
    gc.TABLE = root / INDEX_DIR / "golden-configs.jsonl"
    try:
        yield gc
    finally:
        gc.PAGE_DIR, gc.INDEX_PAGE, gc.TABLE = saved


def render_index(root: pathlib.Path) -> str:
    """The model index for `root`'s model pages."""
    gc = kb_scope.golden_configs()
    params = inspect.signature(gc.render_index).parameters
    if "page_dir" in params:
        return gc.render_index(page_dir=root / PAGE_DIR)
    with _golden_root(root) as patched:
        return patched.render_index()


def locate_sections(text: str, rel: str, sections) -> list[dict]:
    """The plan's sections as they sit in `text` now.

    A staged page can differ from the package's by lines (a translate step
    rewrites frontmatter), so a section is found by its marker and how many
    sections with the same marker come before it; the plan's lines are a
    hint, used when the plan names no marker. Raises BlackoutError when a
    section is not there.
    """
    found = kb_scope.find_sections(text, rel)
    lines = text.splitlines()
    out = []
    for s in sections:
        if s.get("marker"):
            hit = next(
                (f for f in found
                 if f.marker == s["marker"] and f.nth == s.get("nth", 0)),
                None)
            if hit is None:
                raise BlackoutError(f"{rel}: stale, no section "
                                    f"{s['marker']} (#{s.get('nth', 0)})")
            if "generic" in s and hit.generic != s["generic"]:
                raise BlackoutError(f"{rel}:{hit.start_line}: stale, the "
                                    "section's generic part is not the plan's")
            out.append({
                **s, "start_line": hit.start_line,
                "end_line": hit.end_line
            })
            continue
        a, b = s["start_line"], s["end_line"]
        if not (1 <= a <= b <= len(lines)):
            raise BlackoutError(
                f"{rel}: stale, lines {a}-{b} are past the end")
        if not kb_scope.OPEN.search(lines[a - 1]):
            raise BlackoutError(f"{rel}:{a}: stale, no kb-scope marker")
        if a != b and not kb_scope.CLOSE.search(lines[b - 1]):
            raise BlackoutError(f"{rel}:{b}: stale, no closing kb-scope")
        out.append(s)
    return out


def _json_line(line: str, where: str):
    try:
        return json.loads(line)
    except json.JSONDecodeError as e:
        raise BlackoutError(f"{where}: {e}") from e


def swap_row(row: dict, generic: dict) -> dict:
    """A row as a blacked-out build serves it: its `generic` fields in place
    of its own, without `scope` and `generic`."""
    out = {k: v for k, v in row.items() if k not in ("scope", "generic")}
    out.update(generic)
    return out


def apply_plan(plan: dict, root: pathlib.Path) -> dict:
    """Apply `plan` to the staged package at `root`; the manifest."""
    root = pathlib.Path(root).resolve()
    if not (root / INDEX_DIR).is_dir():
        raise BlackoutError(f"{root} is not laid out like package/")
    if root == PACKAGE_DIR.resolve():
        raise BlackoutError(f"{root} is the source package; apply writes "
                            "only to a staged copy")
    counts = {
        "rows_removed": 0,
        "paths_removed": 0,
        "sections_removed": 0,
        "golden_blocks_removed": 0,
        "sections_replaced": 0,
        "rows_replaced": 0,
        "amends_applied": 0,
        "subjects_pruned": 0,
        "hand_edits_applied": 0,
        "amend_only_files_absent": 0,
        "index_rendered": False,
    }
    golden_touched = False
    for rel in plan["remove_paths"]:
        _check_writable(rel, root)
        path = root / rel
        if not path.is_file():
            raise BlackoutError(f"{rel}: stale, not in {root}")
        path.unlink()
        counts["paths_removed"] += 1
        golden_touched |= is_model_page(rel)

    wanted = set(plan["remove_rows"])
    swaps = {r["id"]: r["generic"] for r in plan.get("replace_rows") or []}
    seen = set()
    swapped = set()
    for path in sorted((root / INDEX_DIR).glob("*.jsonl")):
        if path.name in kb_scope.NOT_ENTRIES:
            continue
        lines = path.read_text("utf-8").splitlines(keepends=True)
        keep = []
        touched = False
        for n, ln in enumerate(lines, 1):
            row = _json_line(ln, f"{path.name}:{n}") if ln.strip() else {}
            if row.get("id") in wanted:
                seen.add(row["id"])
                touched = True
                continue
            if row.get("id") in swaps:
                keep.append(
                    json.dumps(swap_row(row, swaps[row["id"]]),
                               ensure_ascii=False) + "\n")
                swapped.add(row["id"])
                touched = True
                continue
            keep.append(ln)
        if touched:
            _check_writable(path.relative_to(root).as_posix(), root)
            _write(path, "".join(keep))
    missing = sorted((wanted - seen) | (set(swaps) - swapped))
    if missing:
        raise BlackoutError(f"stale, rows not in {root}: {missing}")
    counts["rows_removed"] = len(seen)
    counts["rows_replaced"] = len(swapped)

    subjects = root / INDEX_DIR / SUBJECTS
    if subjects.is_file() and wanted:
        out = []
        for n, ln in enumerate(subjects.read_text("utf-8").splitlines(), 1):
            if not ln.strip():
                continue
            subj = _json_line(ln, f"{SUBJECTS}:{n}")
            members = subj.get("members") or []
            kept = [m for m in members if m not in wanted]
            if len(kept) != len(members):
                counts["subjects_pruned"] += 1
                if not kept:
                    continue
                subj["members"] = kept
                ln = json.dumps(subj, ensure_ascii=False)
            out.append(ln)
        _check_writable(f"{INDEX_DIR}/{SUBJECTS}", root)
        _write(subjects, "\n".join(out) + ("\n" if out else ""))

    by_path: dict[str, dict] = {}

    def ops_of(rel):
        return by_path.setdefault(rel, {
            "s": [],
            "r": [],
            "b": [],
            "a": [],
            "m": []
        })

    for s in plan["remove_sections"]:
        ops_of(s["path"])["s"].append(s)
    for s in plan.get("replace_sections") or []:
        ops_of(s["path"])["r"].append(s)
    for b in plan["remove_golden_blocks"]:
        ops_of(b["path"])["b"].append(b["config_id"])
    for a in plan["amends"]:
        if "md_link" in a:
            ops_of(a["path"])["m"].append(a["md_link"])
        else:
            ops_of(a["path"])["a"].append(a["link"])
    for rel, ops in sorted(by_path.items()):
        _check_writable(rel, root)
        path = root / rel
        if not path.is_file():
            if not (ops["s"] or ops["r"] or ops["b"]):
                # Only amended, and not staged (an unshipped reference):
                # nothing in it can dangle.
                counts["amend_only_files_absent"] += 1
                continue
            raise BlackoutError(f"{rel}: stale, not in {root}")
        text = path.read_text("utf-8")
        found = locate_sections(text, rel, ops["s"])
        swapped_secs = locate_sections(text, rel, ops["r"])
        new = edit_file(text, found, ops["b"], ops["a"], swapped_secs,
                        ops["m"])
        for key in ops["a"]:
            if links_to(new, key):
                raise BlackoutError(f"{rel}: could not drop `index.py get "
                                    f"{key}`")
        for href in ops["m"]:
            if f"]({href})" in new:
                raise BlackoutError(f"{rel}: could not drop the link to "
                                    f"{href}")
        _write(path, new)
        counts["sections_removed"] += len(ops["s"])
        counts["sections_replaced"] += len(ops["r"])
        counts["golden_blocks_removed"] += len(ops["b"])
        counts["amends_applied"] += len(ops["a"]) + len(ops["m"])
        golden_touched |= bool(ops["b"]) and is_model_page(rel)

    for e in plan.get("hand_edits") or []:
        _check_writable(e["path"], root)
        path = root / e["path"]
        if not path.is_file():
            raise BlackoutError(f"{e['patch']}: stale, {e['path']} is gone")
        content = path.read_text("utf-8")
        for k, edit in enumerate(e["edits"]):
            if edit["target"] not in content:
                raise BlackoutError(f"{e['patch']}/{e['path']} edit #{k}: "
                                    "stale, target text not found")
            content = content.replace(edit["target"], edit["replacement"])
        _write(path, content)
        counts["hand_edits_applied"] += 1

    index = root / PAGE_DIR / kb_scope.INDEX_PAGE
    if golden_touched and index.is_file():
        _check_writable(f"{PAGE_DIR}/{kb_scope.INDEX_PAGE}", root)
        _write(index, render_index(root))
        counts["index_rendered"] = True
    return {**plan, "applied": counts}


# --- verify -----------------------------------------------------------------


def verify(plan: dict,
           root: pathlib.Path,
           package_dir: pathlib.Path = PACKAGE_DIR) -> list[dict]:
    """What the staged copy at `root` still holds that `plan` removes."""
    root = pathlib.Path(root).resolve()
    findings: list[dict] = []
    registry = kb_scope.load_registry(package_dir)
    spec = kb_scope.load_spec(plan["spec"], registry)
    rows = _read_rows(root)
    ids = {r["id"] for _, r in rows}
    for rid in plan["remove_rows"]:
        if rid in ids:
            findings.append({"check": "row", "id": rid})
    for rel in plan["remove_paths"]:
        if (root / rel).exists():
            findings.append({"check": "path", "path": rel})
    for b in plan["remove_golden_blocks"]:
        path = root / b["path"]
        if path.is_file() and b["config_id"] in golden_block_ranges(
                path.read_text("utf-8"), {b["config_id"]}):
            findings.append({"check": "golden_block", **b})
    by_id = {r["id"]: r for _, r in rows}
    for r in plan.get("replace_rows") or []:
        row = by_id.get(r["id"])
        if row is None:
            findings.append({"check": "replaced_row_missing", "id": r["id"]})
        elif "scope" in row or "generic" in row or any(
                row.get(k) != v for k, v in r["generic"].items()):
            findings.append({"check": "replaced_row", "id": r["id"]})
    for s in plan.get("replace_sections") or []:
        path = root / s["path"]
        text = path.read_text("utf-8") if path.is_file() else ""
        hidden = (f"{kb_scope.GENERIC_OPEN}\n{s['generic']}\n"
                  f"{kb_scope.GENERIC_CLOSE}")
        if text.count(s["generic"]) <= text.count(hidden):
            findings.append({
                "check": "generic_missing",
                "path": s["path"],
                "marker": s["marker"],
                "nth": s.get("nth", 0)
            })
        left = specific_left(text, s["specific"], s["generic"])
        if left:
            findings.append({
                "check": "specific_left",
                "path": s["path"],
                "lines": left
            })
    for _, row in rows:
        scope = row.get("scope")
        paths = row_paths(row, root)
        if scope and not any(is_model_page(p) for p in paths) and \
                kb_scope.decide(scope, spec, registry)[0]:
            findings.append({"check": "row_scope", "id": row["id"]})
    for rel in _markdown(root, PAGE_TREES):
        text = (root / rel).read_text("utf-8")
        try:
            secs = kb_scope.find_sections(text, rel)
        except kb_scope.ScopeError as e:
            findings.append({"check": "marker", "path": rel, "detail": str(e)})
            continue
        for sec in secs:
            if kb_scope.decide(sec.scope, spec, registry)[0]:
                findings.append({
                    "check": "section",
                    "path": rel,
                    "start_line": sec.start_line
                })
        scope = kb_scope.page_scope(text)
        if scope and not is_model_page(rel) and \
                kb_scope.decide(scope, spec, registry)[0]:
            findings.append({"check": "page_scope", "path": rel})
    alive = [r for _, r in rows]
    for rel in _markdown(root, LINK_TREES):
        for n, line in enumerate((root / rel).read_text("utf-8").splitlines(),
                                 1):
            for key in LINK.findall(line):
                if not catalog.find(alive, key):
                    findings.append({
                        "check": "link",
                        "path": rel,
                        "line": n,
                        "link": key
                    })
    gone = set(plan["remove_paths"])
    for d in dangling_md_links(root):
        if md_target(d["path"], d["link"]) in gone:
            findings.append({"check": "md_link", **d})
    findings += mention_findings(plan, root, registry)
    index = root / PAGE_DIR / kb_scope.INDEX_PAGE
    if index.is_file() and index.read_text("utf-8") != render_index(root):
        findings.append({
            "check": "model_index",
            "path": str(index.relative_to(root))
        })
    return findings


# Files whose mention of a search term is not knowledge: package-relative
# path or glob -> why. A hit in one is not a finding.
MENTION_ALLOWLIST: dict[str, str] = {
    f"{WIKI_DIR}/codebases/*/catalog/*.tsv":
    "symbol and edge catalogs of a codebase: identifiers and paths "
    "(`models/qwen3_5`), not knowledge",
}
MENTION_TEXT = CODE_TEXT | {".jsonl", ".csv", ".tsv"}


def _code_free(line: str) -> str:
    """`line` with link targets, URLs and code spans blanked: links into code
    and code itself name models as code knowledge (D6), not as prose."""
    line = re.sub(r"\]\([^)]*\)", "]", line)
    line = re.sub(r"https?://\S+", "", line)
    return re.sub(r"`[^`]*`", "", line)


def _code_name(line: str, m: re.Match) -> bool:
    """Whether a match is a lowercase part of a path or identifier
    (`models/qwen3/`, `qwen3_8b`): code knowledge (D6). A capitalized name
    (`Qwen3.5/3.6`) is prose and still counts."""
    if not m.group(0).islower():
        return False
    start, end = m.start(), m.end()
    while start and re.match(r"[\w./-]", line[start - 1]):
        start -= 1
    while end < len(line) and re.match(r"[\w./-]", line[end]):
        end += 1
    token = line[start:end]
    return "/" in token or "_" in token


def mention_findings(plan: dict,
                     root: pathlib.Path,
                     registry=None) -> list[dict]:
    """Each line of the staged copy that still names one of the plan's
    search terms: every text file under `data/`, and the `references/`
    files the plan edits, less the plan's `code_knowledge` (left in place,
    D6) and MENTION_ALLOWLIST.

    Scope tags are metadata, not text: a row's `scope` and `generic`, a
    `kb-scope` marker and a frontmatter `scope:` line are not searched. Nor
    are code names (D6): link targets, URLs, code spans, and a lowercase name
    inside a path or identifier (`models/qwen3/`, `qwen3_8b`). A
    removed row or config id matches only whole; a name matches unless the
    full name there is a registry model the plan keeps (`GLM-5.2-Flash`
    when only `GLM-5.2-FP8` is held out).
    """
    ids = set(plan.get("remove_rows") or [])
    ids |= {b["config_id"] for b in plan.get("remove_golden_blocks") or []}
    terms = plan.get("search_terms") or []
    name_pat = kb_scope.mention_pattern([t for t in terms if t not in ids])
    id_pat = re.compile(
        r"(?<![\w.-])(?:" + "|".join(re.escape(i) for i in sorted(ids)) +
        r")(?![\w-])", re.I) if ids else None
    if name_pat is None and id_pat is None:
        return []
    gone = set(plan.get("remove_paths") or [])
    kept = set()
    if registry is not None:
        target = registry.resolve(plan["spec"].get("model_id") or "")
        kept = {
            id(m)
            for m in registry.models
            if f"{PAGE_DIR}/{m.page}.md" not in gone and m is not target
        }
    skip = set(plan.get("code_knowledge") or [])
    files = []
    base = root / "data"
    if base.is_dir():
        files += [p for p in sorted(base.rglob("*")) if p.is_file()]
    touched = {a["path"] for a in plan.get("amends") or []}
    touched |= {e["path"] for e in plan.get("hand_edits") or []}
    files += [
        root / rel for rel in sorted(touched)
        if rel.startswith("references/") and (root / rel).is_file()
    ]

    def hit(line: str) -> str | None:
        if id_pat is not None:
            m = id_pat.search(line)
            if m:
                return m.group(0)
        if name_pat is None:
            return None
        line = _code_free(line)
        for m in name_pat.finditer(line):
            token = re.match(r"[\w./-]*", line[m.start():]).group(0)
            if _code_name(line, m):
                continue
            model = registry.resolve(token.rstrip(".,;:-")) if registry \
                else None
            if model is None or id(model) not in kept:
                return m.group(0)
        return None

    out = []
    for p in files:
        rel = p.relative_to(root).as_posix()
        if (rel in skip or p.suffix not in MENTION_TEXT or "__pycache__" in rel
                or any(
                    pathlib.PurePosixPath(rel).match(g)
                    for g in MENTION_ALLOWLIST)):
            continue
        try:
            text = p.read_text("utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if p.suffix == ".jsonl" and line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    row = None
                if isinstance(row, dict):
                    line = json.dumps(
                        {
                            k: v
                            for k, v in row.items()
                            if k not in ("scope", "generic")
                        },
                        ensure_ascii=False)
            line = kb_scope.OPEN.sub("", line)
            if re.match(r"^scope:\s", line):
                continue
            term = hit(line)
            if term:
                out.append({
                    "check": "mention",
                    "path": rel,
                    "line": n,
                    "term": term
                })
    return out


def specific_left(text: str, specific: str, generic: str) -> list[str]:
    """The lines of a replaced section's own text still in `text`: those with
    words in them that the generic text does not share."""
    have = {ln.strip() for ln in text.splitlines()}
    shared = {ln.strip() for ln in generic.splitlines()}
    return [
        ln.strip() for ln in specific.splitlines()
        if re.search(r"[A-Za-z]{3}", ln) and ln.strip() not in shared
        and ln.strip() in have
    ]


# --- CLI --------------------------------------------------------------------


def _warn_code_knowledge(plan: dict) -> None:
    n = len(plan.get("code_knowledge") or [])
    if n:
        print(
            f"kb_blackout: warning: {n} file(s) outside the knowledge base "
            "still name the held-out models; left in place (D6), listed in "
            "code_knowledge",
            file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="write the plan for a spec")
    p.add_argument("--spec", required=True, type=pathlib.Path)
    p.add_argument("--package", type=pathlib.Path, default=PACKAGE_DIR)
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--hand-patches",
                   type=pathlib.Path,
                   help="hand-written patches (default: eval/kb-blackout "
                   "beside the package)")
    a = sub.add_parser("apply", help="apply a plan to a staged package")
    a.add_argument("--plan", required=True, type=pathlib.Path)
    a.add_argument("--root", required=True, type=pathlib.Path)
    a.add_argument("--manifest-out", type=pathlib.Path)
    v = sub.add_parser("verify", help="check a staged package against a plan")
    v.add_argument("--plan", required=True, type=pathlib.Path)
    v.add_argument("--root", required=True, type=pathlib.Path)
    v.add_argument("--package", type=pathlib.Path, default=PACKAGE_DIR)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "plan":
            plan = build_plan(load_spec_file(args.spec), args.package,
                              args.hand_patches)
            args.out.write_text(json.dumps(plan, indent=2) + "\n", "utf-8")
            _warn_code_knowledge(plan)
            print(f"plan: {len(plan['remove_rows'])} rows, "
                  f"{len(plan['remove_paths'])} paths, "
                  f"{len(plan['remove_sections'])} sections, "
                  f"{len(plan['remove_golden_blocks'])} golden blocks, "
                  f"{len(plan['replace_sections'])} sections and "
                  f"{len(plan['replace_rows'])} rows replaced, "
                  f"{len(plan['amends'])} amends -> {args.out}")
            return 0
        try:
            plan = json.loads(args.plan.read_text("utf-8"))
        except json.JSONDecodeError as e:
            raise BlackoutError(f"{args.plan}: not JSON: {e}") from e
        if args.cmd == "apply":
            manifest = apply_plan(plan, args.root)
            if args.manifest_out:
                args.manifest_out.write_text(
                    json.dumps(manifest, indent=2) + "\n", "utf-8")
            print(json.dumps(manifest["applied"]))
            return 0
        _warn_code_knowledge(plan)
        findings = verify(plan, args.root, args.package)
        print(json.dumps({"findings": findings}, indent=2))
        return 1 if findings else 0
    except (BlackoutError, kb_scope.ScopeError) as e:
        print(f"kb_blackout: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
