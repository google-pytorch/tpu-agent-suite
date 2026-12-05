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
"""Scope tags on knowledge-base content, the model registry, and which
content a blackout spec removes.

A scope tag (`schemas/kb-scope.json`) says what a piece of content is about,
so an evaluation can build a knowledge base without it. It is carried by:

- an index row: `"scope": {...}` on the JSONL row;
- a golden config block: `scope:` in the fenced `yaml` config block. A block
  without one is read as `kind: golden_config` for its page's model, its
  slice's TPU, its backend and its workloads, dated by `source.measured_date`;
  keys the block states win;
- a whole page: a `scope:` mapping in its frontmatter. A golden model page
  without one is read as `kind: model_card` for its model;
- a section of a page, between two marker lines of their own:

      <!-- kb-scope kind=hc_outcome model_ids=zai-org/GLM-5.2-FP8 tpu_gen=tpu7x -->
      ...content...
      <!-- /kb-scope -->

  List keys (`model_ids`, `tpu_gen`, `engine`, `workload`) take
  comma-separated values; no value holds a space. Markers do not nest, and
  every opening marker is closed. Leave a blank line between a marker and a
  heading, list or table next to it, so the page renders as before;
- one line, with the marker at its end (single-line form, no closing
  marker): a table row, with the marker inside its last cell, or a list item.

      | GLM-5.2-FP8 1P1D | 24 | 1.35% <!-- kb-scope kind=measured_result model_ids=zai-org/GLM-5.2-FP8 --> |
      * **GLM 5.2** <!-- kb-scope kind=model_card model_ids=zai-org/GLM-5.2-FP8 -->

  Table rows are tagged this way rather than by splitting the table: a
  marker line between rows ends the table in most renderers, and splitting
  repeats the header. Inside the last cell the comment keeps the row's cell
  count, so the table renders unchanged and removing the line leaves a valid
  table. A tagged list item is one line. A single-line tag has no generic
  replacement: the line is removed. To keep a general version of a table
  row, tag the whole table as a section and give it a generic part.

Markers inside fenced code blocks are text, not tags.

A section may carry a generic replacement: what a build without the
section's content shows in its place, so a general lesson survives the
blackout. It is an HTML comment inside the section, its opening and closing
lines on their own:

    <!-- kb-scope kind=hc_outcome model_ids=zai-org/GLM-5.2-FP8 tpu_gen=tpu7x engine=vllm-torchtpu -->

    ...model-specific text...

    <!-- kb-scope-generic
    ...the same lesson without the model, shown only in blacked-out builds...
    -->

    <!-- /kb-scope -->

On `main` the comment renders as nothing, so the page reads as before
(agents reading the raw markdown see both). Where a spec removes the
section, `kb_blackout.py apply` (added with the planner) replaces the whole
section, markers included, with the generic text; elsewhere the section
stays as written. A section holds at most one generic part, conventionally
last; its text is written as it should appear (no indent), names none of the
models the tag names, and holds no HTML comment (no `<!--` or `-->`). The
generic text must be right whichever of the tag's models is held out, so a
tag that lists several models needs text that names none of them.

What generic text may carry: mechanisms, rules and method calibration that
transfer to other models (an engine or kernel constraint, how a predictor's
error band was measured). It drops the held-out deployment's measured
outcomes and numbers, and its fingerprint: the slice, the TP/DP/EP layout,
the batch caps and the concurrency that won. A name lint can't tell the two
apart, so the knowledge-base reviewers of the PR that adds the tag review
its generic text against this rule.

An index row may carry a generic replacement too: `"generic": {...}` with
any of `summary`, `note`, `keywords` and `verified_from`, which replace the
row's own fields where its `scope` says remove; the row stays, without its
`scope` and `generic`. `catalog.generic_errors` checks the key. Nothing on
`main` reads it: the lookup, the ranking and the keyword match use the
row's own fields.

A row with a `url` keeps it, even when its summary is replaced: the page
behind it is fetched live, so no generic text can stand in for it. A
blackout plan lists such rows (`url_rows_kept`), and the eval reports what
is fetched through them as a possible leak instead of dropping the row
(D5). Keeping that content out of a run needs network egress restriction,
which is not handled yet.

The model registry is `golden_configs.models()`: the golden model pages'
`model:` frontmatter (`pages/golden-config-*.md`), `hf_id`, `family` and
optionally `aliases`, `version`, `size` and `release_date`. A model without
a `version` takes the one in its name (`GLM-5.2-FP8` -> 5.2).

What a spec removes (`decide`), by mode; a family other than the spec's is
always kept, and so is `kind: guide`, a generic page that names models in
passing:

- `new_family`: every tag of the family.
- `new_version`: the target model, newer versions, and same-version siblings
  (for `arch_spec` and `model_card` only when `siblings: drop`, the default;
  every other kind is dated at or after the target, so siblings go). Older
  versions are kept. A family-only tag (no `model_ids`, no `model_version`)
  may be about the newest version and is removed. The version of a model
  comes from the registry, through `model_ids`.
- `new_tpu`: the target model's `recipe`, `golden_config`, `measured_result`
  and `hc_outcome` tagged for the target TPU. Other TPUs and the model's
  `arch_spec` / `model_card` are kept.
- `incremental`: the target model's `hc_outcome`, its other golden configs
  and its `measured_result` on the spec's TPU, engine and workload (a
  dimension a tag does not state matches); the golden config named by
  `start_from` is kept, and so is a `measured_result` dated no later than it.
- `new_workload`: the target model's `recipe`, `golden_config`,
  `measured_result` and `hc_outcome` that state the spec's workload or
  engine and contradict neither.
- `none`: nothing.

Where an item a spec removes has a generic replacement, the item is
replaced instead. A `kind: guide` item is never removed, so it needs none.

`knowledge_date` only adds removals: under `new_version`, a dated kind
(`recipe`, `golden_config`, `measured_result`, `hc_outcome`) of an older
version dated on or after the target's `release_date` (or the spec's
`cutoff_date`) is removed. It never keeps what a version rule removes.
"""

import dataclasses
import datetime
import functools
import importlib.util
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
PACKAGE_DIR = HERE.parents[1]

KB_DATA = "data/tpu-knowledge-base"
INDEX_DIR = f"{KB_DATA}/index"
PAGE_DIR = f"{KB_DATA}/pages"
WIKI_DIR = "data/knowledgebase/wiki"
MODEL_PAGE_GLOB = "golden-config-*.md"
INDEX_PAGE = "golden-configs.md"
# Tables whose lines are not entries (catalog.NOT_ENTRIES).
NOT_ENTRIES = {"pending.jsonl", "subjects.jsonl"}

MODES = ("new_family", "new_version", "new_tpu", "incremental", "new_workload",
         "none")
LIST_KEYS = ("model_ids", "tpu_gen", "engine", "workload")
DATED_KINDS = {"recipe", "golden_config", "measured_result", "hc_outcome"}
CARD_KINDS = {"arch_spec", "model_card"}
SPEC_KEYS = ("mode", "family", "model_id", "tpu_gen", "engine", "workload",
             "siblings", "start_from", "cutoff_date")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

OPEN = re.compile(r"<!--\s*kb-scope(?![\w-])(.*?)-->")
CLOSE = re.compile(r"<!--\s*/kb-scope\s*-->")
GENERIC = re.compile(r"<!--\s*kb-scope-generic")
GENERIC_OPEN = "<!-- kb-scope-generic"
GENERIC_CLOSE = "-->"
FENCE = re.compile(r"^\s*(```|~~~)")
# A version in a model name: `GLM-5.2-FP8` -> 5.2, `Qwen3.5-397B` -> 3.5,
# `DeepSeek-V4-Flash` -> 4, `Kimi-K3` -> 3.
NAME_VERSION = re.compile(r"^([a-z]+)[-_ ]?[a-z]?(\d+(?:\.\d+)*)(?![\d.]*b\b)")
# Checkpoint suffixes that name the same model: `GLM-5.2-FP8` is GLM-5.2.
NAME_SUFFIXES = ("-fp8-dynamic", "-fp8", "-bf16", "-instruct", "-it")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"kb_scope_{name}",
                                                  HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.cache
def golden_configs():
    """golden_configs.py: the page parser and the model registry (imported,
    never edited)."""
    return _load("golden_configs")


@functools.cache
def catalog():
    """catalog.py: the scope and generic checks."""
    return _load("catalog")


def load_yaml(text: str):
    """`text` parsed as YAML (pyyaml, which golden_configs.py needs too)."""
    import yaml
    return yaml.safe_load(text)


# --- tags -------------------------------------------------------------------


class ScopeError(ValueError):
    """A malformed scope tag or marker."""


def scope_errors(scope, where: str = "scope") -> list[str]:
    """What is wrong with one tag (`catalog.scope_errors`)."""
    return catalog().scope_errors(scope, where)


def parse_marker(attrs: str, where: str = "marker") -> dict:
    """`kind=recipe model_ids=a,b` -> {"kind": "recipe", "model_ids": [a, b]}.

    Raises ScopeError for a malformed pair, a repeated key or a tag that does
    not validate.
    """
    scope: dict = {}
    for pair in attrs.split():
        key, sep, value = pair.partition("=")
        if not sep or not key or not value:
            raise ScopeError(f"{where}: `{pair}` is not key=value")
        if key in scope:
            raise ScopeError(f"{where}: `{key}` repeats")
        scope[key] = ([v for v in value.split(",")
                       if v] if key in LIST_KEYS else value)
    errs = scope_errors(scope, where)
    if errs:
        raise ScopeError("; ".join(errs))
    return scope


@dataclasses.dataclass(frozen=True)
class Section:
    """A tagged span of a page, 1-based lines, both markers included.

    `marker` is the opening marker as written and `nth` counts the earlier
    sections of the page with the same marker, so a section can be found
    again after the page's lines move. `generic` is the text of its generic
    part, None when it has none.
    """
    start_line: int
    end_line: int
    scope: dict = dataclasses.field(hash=False, compare=False)
    inline: bool = False
    marker: str = ""
    nth: int = 0
    generic: str | None = None

    def specific(self, text: str) -> str:
        """The section's own content in `text`: inside the markers, without
        its generic part."""
        lines = text.splitlines()[self.start_line - 1:self.end_line]
        if self.inline:
            return OPEN.sub("", lines[0]).rstrip()
        out, skipping = [], False
        for ln in lines[1:-1]:
            if not skipping and ln.strip() == GENERIC_OPEN:
                skipping = True
            elif skipping and ln.strip() == GENERIC_CLOSE:
                skipping = False
            elif not skipping:
                out.append(ln)
        return "\n".join(out).strip("\n")


def find_sections(text: str, where: str = "page") -> list[Section]:
    """Every tagged section and line of a page, in order.

    Raises ScopeError, naming the line, for a marker that does not parse, a
    nested or unclosed section (a single-line marker inside an open section
    nests too), a single-line marker with text after it or a second marker
    on its line, a closing marker with nothing open, or a generic part that
    is outside a section, repeated, empty, unclosed or holds an HTML
    comment.
    """
    found: list[Section] = []
    open_at: tuple[int, dict, str] | None = None
    generic: list[str] | None = None  # the generic part being read
    generic_at = 0
    generic_text: str | None = None  # the open section's generic part
    in_fence = None
    for n, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if generic is not None:
            if stripped == GENERIC_CLOSE:
                generic_text = "\n".join(generic).strip("\n")
                if not generic_text.strip():
                    raise ScopeError(f"{where}:{generic_at}: kb-scope-generic "
                                     "is empty; leave it out to remove the "
                                     "section")
                generic = None
                continue
            if CLOSE.search(line):
                raise ScopeError(f"{where}:{generic_at}: kb-scope-generic is "
                                 f"never closed (`{GENERIC_CLOSE}` on its own "
                                 "line before the closing marker)")
            if "-->" in line or "<!--" in line:
                raise ScopeError(f"{where}:{n}: kb-scope-generic text holds "
                                 "no HTML comment")
            generic.append(line)
            continue
        fence = FENCE.match(line)
        if fence:
            if in_fence is None:
                in_fence = fence.group(1)
            elif fence.group(1) == in_fence:
                in_fence = None
            continue
        if in_fence:
            continue
        if GENERIC.search(line):
            if stripped != GENERIC_OPEN:
                raise ScopeError(f"{where}:{n}: `{GENERIC_OPEN}` stands on "
                                 "its own line, its text on the lines after")
            if open_at is None:
                raise ScopeError(f"{where}:{n}: kb-scope-generic outside a "
                                 "kb-scope section")
            if generic_text is not None:
                raise ScopeError(f"{where}:{n}: a second kb-scope-generic in "
                                 f"the section open since line {open_at[0]}")
            generic, generic_at = [], n
            continue
        opened, closed = OPEN.search(line), CLOSE.search(line)
        if not opened and not closed:
            continue
        if closed:
            if opened or stripped != closed.group(0):
                raise ScopeError(f"{where}:{n}: a closing marker stands on "
                                 "its own line")
            if open_at is None:
                raise ScopeError(f"{where}:{n}: closing marker with no open "
                                 "kb-scope")
            if generic_text is not None and open_at[1].get("kind") == "guide":
                raise ScopeError(f"{where}:{open_at[0]}: a kind=guide section "
                                 "is never removed, so its kb-scope-generic "
                                 "is never used")
            found.append(
                _section(found, open_at[0], n, open_at[1], False, open_at[2],
                         generic_text))
            open_at, generic_text = None, None
            continue
        scope = parse_marker(opened.group(1), f"{where}:{n}")
        if open_at is not None:
            raise ScopeError(f"{where}:{n}: kb-scope markers do not nest "
                             f"(open since line {open_at[0]})")
        if stripped == opened.group(0):
            open_at = (n, scope, opened.group(0))
            continue
        if len(OPEN.findall(line)) > 1:
            raise ScopeError(f"{where}:{n}: one kb-scope marker per line")
        if line[opened.end():].strip() not in ("", "|"):
            raise ScopeError(f"{where}:{n}: a single-line marker ends its "
                             "line (inside a table row's last cell, only "
                             "`|` follows)")
        found.append(_section(found, n, n, scope, True, opened.group(0)))
    if generic is not None:
        raise ScopeError(f"{where}:{generic_at}: kb-scope-generic is never "
                         f"closed (`{GENERIC_CLOSE}` on its own line)")
    if open_at is not None:
        raise ScopeError(f"{where}:{open_at[0]}: kb-scope is never closed")
    return found


def _section(found, start, end, scope, inline, marker, generic=None):
    return Section(start, end, scope, inline, marker,
                   sum(1 for s in found if s.marker == marker), generic)


def frontmatter(text: str, where: str = "page") -> dict | None:
    """A page's frontmatter as a dict, after an optional license comment, or
    None when it has none. Raises ScopeError when it does not parse: a page
    whose `scope:` can't be read would otherwise count as untagged and be
    kept in every build."""
    try:
        front, _ = golden_configs().split_page(text)
    except ValueError:  # no frontmatter
        return None
    except Exception as e:  # pylint: disable=broad-except  # a YAML error
        raise ScopeError(f"{where}: frontmatter does not parse: {e}") from e
    return front if isinstance(front, dict) else None


def page_scope(text: str, where: str = "page") -> dict | None:
    """The `scope:` mapping in a page's frontmatter, if any."""
    front = frontmatter(text, where)
    scope = (front or {}).get("scope")
    if scope is None:
        return None
    return _dated(scope)


def _dated(scope):
    """A frontmatter scope with an unquoted `knowledge_date` (YAML reads it
    as a date) written as YYYY-MM-DD, like a marker's."""
    if isinstance(scope, dict) and isinstance(scope.get("knowledge_date"),
                                              datetime.date):
        scope = dict(scope, knowledge_date=scope["knowledge_date"].isoformat())
    return scope


def _date(value) -> str | None:
    """A YYYY-MM-DD date out of a date, or a string that starts with one
    (`2026-11-24/25` -> 2026-11-24)."""
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, str) and DATE.match(value[:10]):
        return value[:10]
    return None


def _real_date(value: str) -> bool:
    try:
        datetime.date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _length(value) -> str:
    """8192 -> 8k, 1000 -> 1000, `trace` -> trace."""
    if isinstance(value, int) and value % 1024 == 0:
        return f"{value // 1024}k"
    return str(value).lower()


def golden_blocks(text: str) -> tuple[dict, list[dict]]:
    """A golden model page's frontmatter, and per config block its id, the
    checkpoint it names (`hf_id`, if other than the page's) and its effective
    scope (the block's `scope` over the scope its fields imply)."""
    front, configs = golden_configs().parse_page(text)
    model = front.get("model") or {}
    out = []
    for item in configs:
        cfg = item["config"]
        sl = cfg.get("slice") or {}
        ids = [i for i in (model.get("hf_id"), cfg.get("hf_id")) if i]
        implied: dict = {"kind": "golden_config"}
        if ids:
            implied["model_ids"] = list(dict.fromkeys(ids))
        if model.get("family"):
            implied["model_family"] = str(model["family"])
        if sl.get("chip_gen"):
            implied["tpu_gen"] = [str(sl["chip_gen"])]
        if cfg.get("backend"):
            implied["engine"] = [str(cfg["backend"])]
        loads = []
        for w in item["workloads"]:
            wl = w.get("workload") or {}
            if "isl" in wl and "osl" in wl:
                isl, osl = _length(wl["isl"]), _length(wl["osl"])
                loads.append(isl if isl == osl == "trace" else f"{isl}/{osl}")
        if loads:
            implied["workload"] = list(dict.fromkeys(loads))
        measured = _date((cfg.get("source") or {}).get("measured_date"))
        if measured:
            implied["knowledge_date"] = measured
        stated = cfg.get("scope") if isinstance(cfg.get("scope"), dict) else {}
        stated = {
            k: (_date(v) if k == "knowledge_date" else v)
            for k, v in stated.items()
        }
        out.append({
            "config_id": cfg.get("id"),
            "hf_id": cfg.get("hf_id"),
            "scope": {
                **implied,
                **stated
            },
        })
    return front, out


def model_page_scope(front: dict) -> dict:
    """A golden model page's own scope: its frontmatter `scope`, else a
    model card for its model."""
    if isinstance(front.get("scope"), dict):
        return _dated(front["scope"])
    model = front.get("model") or {}
    scope: dict = {"kind": "model_card"}
    if model.get("hf_id"):
        scope["model_ids"] = [model["hf_id"]]
    if model.get("family"):
        scope["model_family"] = str(model["family"])
    return scope


# --- the model registry -----------------------------------------------------


def norm(name: str) -> str:
    """The form every spelling of a model name shares: case, spaces and
    underscores fold to `-`."""
    return re.sub(r"[\s_]+", "-", str(name).strip().lower())


def family_of(family: str | None) -> str | None:
    """A family as the registry spells it: `GLM` -> glm."""
    return norm(family) if family else None


def name_version(name: str) -> str | None:
    """The version in a model name: `zai-org/GLM-5.2-FP8` -> 5.2."""
    m = NAME_VERSION.match(norm(name).rsplit("/", 1)[-1])
    return m.group(2) if m else None


def name_family(name: str) -> str | None:
    """The family a model name starts with: `zai-org/GLM-5.2-FP8` -> glm."""
    m = re.match(r"^([a-z]+)", norm(name).rsplit("/", 1)[-1])
    return m.group(1) if m else None


def version_key(version: str | None) -> tuple[int, ...] | None:
    """`5.2` -> (5, 2); `5` -> (5,). None when it has no number."""
    if version is None:
        return None
    parts = re.findall(r"\d+", str(version))
    return tuple(int(p) for p in parts) if parts else None


def compare_versions(a: str | None, b: str | None) -> int | None:
    """-1, 0 or 1 for a < b, a == b, a > b; None when either is unknown.
    `5` is `5.0`."""
    ka, kb = version_key(a), version_key(b)
    if ka is None or kb is None:
        return None
    width = max(len(ka), len(kb))
    ka += (0, ) * (width - len(ka))
    kb += (0, ) * (width - len(kb))
    return (ka > kb) - (ka < kb)


def name_forms(name: str) -> list[str]:
    """The spellings to search for: the name, the part after the org, and
    that part without a checkpoint suffix (`GLM-5.2-FP8` -> `GLM-5.2`)."""
    out = [name]
    short = name.rsplit("/", 1)[-1]
    out.append(short)
    low = short.lower()
    for suffix in NAME_SUFFIXES:
        if low.endswith(suffix) and len(low) > len(suffix):
            out.append(short[:-len(suffix)])
            break
    return list(dict.fromkeys(out))


@dataclasses.dataclass
class Model:
    """One registry entry: a golden_configs.models() model, its family, and
    the measured date of each of its configs."""
    page: str
    hf_id: str
    family: str
    aliases: list[str]
    version: str | None
    release_date: str | None
    config_ids: list[str]
    config_dates: dict = dataclasses.field(default_factory=dict)

    def names(self) -> list[str]:
        """Every spelling that names this model."""
        found = []
        for n in [self.hf_id] + list(self.aliases):
            found += name_forms(n)
        return list(dict.fromkeys(found))


@dataclasses.dataclass
class Ref:
    """What a name in a tag points at: a registry model, or a family and
    version read from the name."""
    raw: str
    family: str | None
    version: str | None
    model: Model | None = None


class Registry:
    """Family -> models, from the golden model pages' frontmatter."""

    def __init__(self, models: list[Model]):
        self.models = models
        self._by_name: dict[str, Model] = {}
        for m in models:
            for n in m.names():
                self._by_name.setdefault(norm(n), m)

    def resolve(self, name: str) -> Model | None:
        """The registry model a name or alias names, if any."""
        return self._by_name.get(norm(name))

    def describe(self, name: str) -> Ref:
        """A tag's model id as family and version."""
        m = self.resolve(name)
        if m:
            return Ref(name, m.family, m.version, m)
        return Ref(name, self.family_of_name(name), name_version(name))

    def family_of_name(self, name: str) -> str | None:
        """The family an unregistered name starts with: the longest registry
        family it starts with, else its leading letters (`gpt-oss-120b` ->
        gpt-oss when the registry has gpt-oss)."""
        short = norm(name).rsplit("/", 1)[-1]
        known = sorted({m.family
                        for m in self.models if m.family},
                       key=len,
                       reverse=True)
        for fam in known:
            if short.startswith(fam) and not short[len(fam):len(fam) +
                                                   1].isalpha():
                return fam
        return name_family(name)

    def config_date(self, config_id: str) -> str | None:
        for m in self.models:
            if config_id in m.config_dates:
                return m.config_dates[config_id]
        return None

    def has_config(self, config_id: str) -> bool:
        return any(config_id in m.config_ids for m in self.models)


def load_registry(package_dir: pathlib.Path = PACKAGE_DIR) -> Registry:
    """The registry, read from `package_dir`'s model pages
    (`golden_configs.models`), with each config's measured date."""
    page_dir = pathlib.Path(package_dir) / PAGE_DIR
    models = []
    for family, entries in golden_configs().models(page_dir).items():
        for e in entries:
            hf_id = str(e["hf_id"] or "")
            _, blocks = golden_blocks(
                (page_dir / f"{e['page']}.md").read_text("utf-8"))
            version = e["version"] or name_version(hf_id)
            models.append(
                Model(
                    page=e["page"],
                    hf_id=hf_id,
                    family=family_of(family) or "",
                    aliases=[str(a) for a in e["aliases"]],
                    version=None if version is None else str(version),
                    release_date=e["release_date"],
                    config_ids=list(e["config_ids"]),
                    config_dates={
                        b["config_id"]: b["scope"].get("knowledge_date")
                        for b in blocks
                    },
                ))
    return Registry(sorted(models, key=lambda m: m.page))


# --- specs and decisions ----------------------------------------------------


@dataclasses.dataclass
class Spec:
    """A blackout spec (`kb_blackout` on an eval case)."""
    mode: str
    family: str | None = None
    model_id: str | None = None
    tpu_gen: str | None = None
    engine: str | None = None
    workload: str | None = None
    siblings: str = "drop"
    start_from: str | None = None
    cutoff_date: str | None = None

    def as_dict(self) -> dict:
        return {
            k: v
            for k, v in dataclasses.asdict(self).items() if v is not None
        }


def load_spec(raw: dict, registry: Registry | None = None) -> Spec:
    """A validated Spec. Raises ScopeError naming what is wrong."""
    if not isinstance(raw, dict):
        raise ScopeError("spec: expected a mapping")
    unknown = sorted(set(raw) - set(SPEC_KEYS))
    if unknown:
        raise ScopeError(f"spec: unknown keys {unknown}")
    raw = {k: v for k, v in raw.items() if v is not None}
    if "cutoff_date" in raw:
        cutoff = _date(raw["cutoff_date"])
        if cutoff is None or not _real_date(cutoff):
            raise ScopeError(f"spec: cutoff_date {raw['cutoff_date']!r} is "
                             "not a date, YYYY-MM-DD")
        raw["cutoff_date"] = cutoff
    spec = Spec(**{k: str(v) for k, v in raw.items()})
    if spec.mode not in MODES:
        raise ScopeError(f"spec: mode {spec.mode!r} is not one of {MODES}")
    if spec.mode == "none":
        return spec
    if not spec.family:
        raise ScopeError(f"spec: `family` is required for {spec.mode}")
    if spec.mode != "new_family" and not spec.model_id:
        raise ScopeError(f"spec: `model_id` is required for {spec.mode}")
    if spec.mode == "new_tpu" and not spec.tpu_gen:
        raise ScopeError("spec: `tpu_gen` is required for new_tpu")
    if spec.mode == "new_workload" and not (spec.workload or spec.engine):
        raise ScopeError("spec: new_workload needs `workload` or `engine`")
    if spec.siblings not in ("drop", "keep"):
        raise ScopeError("spec: `siblings` is drop or keep")
    if spec.mode == "incremental":
        if not spec.start_from:
            raise ScopeError("spec: `start_from` is required for incremental")
        if registry is not None:
            model = registry.resolve(spec.model_id)
            if model is not None and spec.start_from not in model.config_ids:
                raise ScopeError(f"spec: start_from {spec.start_from!r} is "
                                 f"no golden config of {model.hf_id}")
            if model is None and not registry.has_config(spec.start_from):
                raise ScopeError(f"spec: start_from {spec.start_from!r} is "
                                 "no golden config in the registry")
    return spec


@dataclasses.dataclass
class Target:
    """The model a spec is about."""
    family: str | None
    version: str | None
    model: Model | None
    model_id: str | None
    release_date: str | None

    def names(self) -> set[str]:
        found = set(self.model.names()) if self.model else set()
        if self.model_id:
            found.update(name_forms(self.model_id))
        return {norm(n) for n in found}


def target_of(spec: Spec, registry: Registry) -> Target:
    """The spec's model, from the registry when it is there."""
    model = registry.resolve(spec.model_id) if spec.model_id else None
    version = (model.version if model else
               (name_version(spec.model_id) if spec.model_id else None))
    return Target(
        family=family_of(spec.family),
        version=version,
        model=model,
        model_id=spec.model_id,
        release_date=spec.cutoff_date
        or (model.release_date if model else None),
    )


def _engine(name: str) -> str:
    low = norm(name)
    return {"vllm": "vllm-torchtpu"}.get(low, low)


def _tpu(name: str) -> str:
    return golden_configs().normalize_accelerator(name)


def _dim(scope: dict, key: str, want: str | None, fold) -> str:
    """`stated` when the tag names `want` for `key`, `absent` when it states
    nothing for it (or the spec has no value), `other` when it names only
    something else."""
    values = scope.get(key) or []
    if not values or not want:
        return "absent"
    return "stated" if fold(want) in {fold(v) for v in values} else "other"


def decide(scope: dict,
           spec: Spec,
           registry: Registry,
           config_id: str | None = None) -> tuple[bool, str]:
    """Whether `spec` removes content with this tag, and why."""
    if spec.mode == "none":
        return False, "mode none"
    kind = scope.get("kind")
    if kind == "guide":
        return False, "guide: kept by every mode"
    target = target_of(spec, registry)
    refs = [registry.describe(i) for i in scope.get("model_ids") or []]
    tag_family = family_of(scope.get("model_family"))
    families = {r.family for r in refs if r.family}
    if tag_family:
        families.add(tag_family)
    if not families:
        return False, "names no model"
    if target.family not in families:
        return False, "another family"
    mine = [r for r in refs if r.family == target.family]
    names = target.names()
    is_target = any((r.model is not None and r.model is target.model)
                    or norm(r.raw) in names for r in mine)
    family_only = not mine
    tag_version = scope.get("model_version")

    if spec.mode == "new_family":
        return True, f"family {target.family}"

    if spec.mode == "new_version":
        return _new_version(scope, spec, target, mine, is_target, family_only,
                            tag_version)

    # The rest are about the target model only. A family-level tag may be
    # about it: one with a version is when the version is the target's, one
    # without always may be.
    if not is_target:
        if not family_only:
            return False, "another model of the family"
        if tag_version and compare_versions(tag_version,
                                            target.version) not in (0, None):
            return False, "another version of the family"
    tpu = _dim(scope, "tpu_gen", spec.tpu_gen, _tpu)
    eng = _dim(scope, "engine", spec.engine, _engine)
    work = _dim(scope, "workload", spec.workload, norm)

    if spec.mode == "new_tpu":
        if kind in CARD_KINDS:
            return False, "model facts are kept for a new TPU"
        if tpu == "stated":
            return True, f"{kind} on {spec.tpu_gen}"
        return False, "not tagged for the target TPU"

    if spec.mode == "incremental":
        if "other" in (tpu, eng, work):
            return False, "another TPU, engine or workload"
        if kind == "golden_config":
            if config_id and config_id == spec.start_from:
                return False, "the golden config the run starts from"
            return True, "another golden config for the same deployment"
        if kind == "hc_outcome":
            return True, "hill-climb outcome for the target deployment"
        if kind == "measured_result":
            start = registry.config_date(spec.start_from or "")
            when = scope.get("knowledge_date")
            if start and when and when <= start:
                return False, "measured no later than the start config"
            return True, "result not known to predate the start config"
        return False, f"{kind} is kept by incremental"

    if spec.mode == "new_workload":
        if kind in CARD_KINDS:
            return False, "model facts are kept for a new workload"
        if "other" in (tpu, eng, work):
            return False, "another TPU, engine or workload"
        if "stated" in (eng, work):
            return True, f"{kind} for the target workload or engine"
        return False, "states neither the target workload nor engine"

    raise ScopeError(f"unknown mode {spec.mode}")


def _new_version(scope, spec, target, mine, is_target, family_only,
                 tag_version) -> tuple[bool, str]:
    kind = scope.get("kind")
    if is_target:
        return True, "names the target model"
    if target.version is None:
        return True, "the target has no known version: the whole family"
    if family_only:
        if not tag_version:
            return True, ("family-only tag without kind guide: may be the "
                          "newest version")
        versions = [tag_version]
    else:
        versions = [r.version for r in mine]
    for v in versions:
        cmp = compare_versions(v, target.version)
        if cmp is None:
            return True, f"unknown version of {target.family}"
        if cmp > 0:
            return True, f"newer version {v}"
        if cmp == 0:
            if kind in CARD_KINDS and spec.siblings == "keep":
                continue
            return True, f"same-version sibling ({v})"
    when = scope.get("knowledge_date")
    if (kind in DATED_KINDS and when and target.release_date
            and when >= target.release_date):
        return True, f"dated {when}, on or after the target's release"
    return False, "older version"


# --- mentions, for the coverage lint and the verifier -----------------------


def mention_pattern(names: list[str]) -> re.Pattern | None:
    """A pattern matching any of `names` as written in normalized text, not
    inside a longer name (`GLM-5.2` matches `glm-5.2-fp8`, not `glm-5.25`)."""
    forms = sorted({norm(n) for n in names if n}, key=len, reverse=True)
    if not forms:
        return None
    alt = "|".join(r"[-_\s]+".join(re.escape(p) for p in f.split("-"))
                   for f in forms)
    return re.compile(rf"(?<![\w.])(?:{alt})(?![\w]|\.\d)", re.I)


def mentions(text: str, names: list[str]) -> bool:
    pat = mention_pattern(names)
    return bool(pat and pat.search(text))


def covers(scope: dict, model: Model, registry: Registry) -> bool:
    """Whether a tag accounts for content naming `model`: it lists the model
    (by id or alias), or it is a family tag of the model's family whose
    version, if stated, is the model's."""
    for raw in scope.get("model_ids") or []:
        if registry.resolve(raw) is model or norm(raw) in {
                norm(n)
                for n in model.names()
        }:
            return True
    if scope.get("model_ids"):
        return False
    if family_of(scope.get("model_family")) != model.family:
        return False
    tag_version = scope.get("model_version")
    return not tag_version or compare_versions(tag_version, model.version) == 0


def family_only_unguided(scope: dict) -> bool:
    """Rule 2: a family-only tag that is not `kind: guide` (the lint warns)."""
    return (bool(scope.get("model_family")) and not scope.get("model_ids")
            and not scope.get("model_version")
            and scope.get("kind") != "guide")
