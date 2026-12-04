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
"""Shared utilities for tpu-agent lifecycle hooks (Stop, SessionEnd).

Centralizes stdin JSON parsing, hashed per-conversation counter state,
central-store root resolution (via `framework.paths.get_tpu_agent_suite_home`
when available), bounded directory traversal (skipping `.git` and build dirs),
and `ledger.md` parsing so Stop/SessionEnd hooks and gap-ledger tooling never
drift.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import hashlib
import json
import os
import pathlib
import re
import sys
import tempfile
from collections.abc import Iterable, Iterator
from typing import Any

# Directories skipped during bounded walks (e.g. full git checkouts under .work).
PRUNED_DIR_NAMES = frozenset({
    ".git",
    ".hg",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
    "build",
    "dist",
    "bazel-bin",
    "bazel-out",
})

_TERMINAL_STATUS_RE = re.compile(
    r"^(?:floor|ceiling|refuted|budget|blocked|parked|closed(?:-by:.*)?|win|done)$",
    re.IGNORECASE,
)

# Terminal classes in LEDGER-TEMPLATE.md's `class + artifact` column often carry
# trailing notes (e.g. `ceiling: compile SIGKILLed`, `refuted: pp_validation`).
_TERMINAL_CLASS_PREFIX_RE = re.compile(
    r"^(?:floor|ceiling|refuted|budget|blocked|parked|closed|win|done)\b",
    re.IGNORECASE,
)

_BLOCKED_STEP_RE = re.compile(
    r"^\-\s*\*\*Step:\*\*\s*`?blocked\b(.*)$",
    re.IGNORECASE,
)

_BLOCKED_REASON_RE = re.compile(
    r"^\-\s*\*\*Blocked:\*\*\s*(.+)$",
    re.IGNORECASE,
)

_EMPTY_BLOCKED_VALUES = frozenset({
    "none",
    "none yet",
    "nothing",
    "no blockers",
    "no blocker",
    "n/a",
    "-",
    "--",
    "—",
    "–",
    "no",
})

_UNATTACKED_LEDGER_STATUSES = frozenset({
    "",
    "open",
    "todo",
    "to do",
    "pending",
    "unstarted",
    "new",
    "queued",
})


@dataclasses.dataclass
class LedgerSummary:
    """Parsed state across one or more hill-climb `ledger.md` files."""

    found_any: bool = False
    is_blocked: bool = False
    terminal_keys: set[str] = dataclasses.field(default_factory=set)
    open_gaps: list[str] = dataclasses.field(default_factory=list)
    statuses: dict[str, tuple[str,
                              str]] = dataclasses.field(default_factory=dict)


def parse_hook_stdin(stream: Any = None) -> dict[str, Any]:
    """Reads hook JSON payload from stdin, returning `{}` on invalid input."""
    src = sys.stdin if stream is None else stream
    try:
        data = json.load(src)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, ValueError, OSError):
        return {}


def state_path(
    key: str,
    prefix: str,
    state_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Per-conversation hashed counter file path."""
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    base = state_dir if state_dir is not None else pathlib.Path(
        tempfile.gettempdir())
    return base / f"{prefix}-{digest}"


def read_count(path: pathlib.Path) -> int:
    """Reads an integer counter from `path`, defaulting to 0 on error."""
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return 0


def write_count(path: pathlib.Path, count: int) -> None:
    """Best-effort write of an integer counter to `path`."""
    try:
        path.write_text(str(count), encoding="utf-8")
    except OSError:
        pass


def norm_key(text: str) -> str:
    """Normalizes an op key or ledger slug into lowercase snake_case tokens."""
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")


def keys_match(gap_key: str, ledger_key: str) -> bool:
    """Strict token-aware match between a modeled op key and a ledger key.

    Matches exact normalized keys, or requires the shorter key to have at least
    two underscore-separated tokens that appear as a contiguous token span in
    the longer key — preventing a short token like `attn` from falsely matching
    `gdn_attn_prefill`.
    """
    nk = norm_key(gap_key)
    tk = norm_key(ledger_key)
    if not nk or not tk:
        return False
    if nk == tk:
        return True
    nk_tokens = nk.split("_")
    tk_tokens = tk.split("_")
    shorter, longer = ((nk_tokens,
                        tk_tokens) if len(nk_tokens) <= len(tk_tokens) else
                       (tk_tokens, nk_tokens))
    if len(shorter) < 2:
        return False
    span = len(shorter)
    return any(longer[i:i + span] == shorter
               for i in range(len(longer) - span + 1))


def get_suite_home(home_dir: pathlib.Path | None = None) -> pathlib.Path:
    """Returns the central `.tpu-agent-suite` store directory."""
    if home_dir is not None:
        return (home_dir / ".tpu-agent-suite").resolve()
    try:
        from framework import \
            paths as fw_paths  # pylint: disable=import-outside-toplevel
        return fw_paths.get_tpu_agent_suite_home()
    except ImportError:
        env_home = os.environ.get("TPU_AGENT_SUITE_HOME", "").strip()
        if env_home:
            return pathlib.Path(env_home).expanduser().resolve()
        return (pathlib.Path.home() / ".tpu-agent-suite").resolve()


def resolve_search_roots(
    ctx: dict[str, Any],
    *,
    home_dir: pathlib.Path | None = None,
) -> tuple[list[pathlib.Path], pathlib.Path | None, str]:
    """Resolves artifact search roots for a hook invocation."""
    run_id = str(ctx.get("run_id") or "").strip()
    ws_raw = str(ctx.get("workspace") or "").strip()
    workspace = pathlib.Path(ws_raw) if ws_raw else None
    suite_home = get_suite_home(home_dir)

    roots: list[pathlib.Path] = []
    if run_id:
        roots.append(suite_home / "runs" / run_id / "artifacts")
        if workspace:
            roots.append(workspace / ".tpu-agent-suite" / "runs" / run_id /
                         "artifacts")
    elif workspace:
        roots.append(workspace / "artifacts")
        # Also look at active run recorded in workspace if present.
        active_file = workspace / ".tpu-agent-suite" / "current_run_id"
        if active_file.is_file():
            try:
                active_id = active_file.read_text(encoding="utf-8").strip()
                if active_id:
                    roots.append(suite_home / "runs" / active_id / "artifacts")
                    run_id = active_id
            except OSError:
                pass

    dedup: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()
    for r in roots:
        try:
            key = r.resolve()
        except OSError:
            key = r
        if key not in seen:
            seen.add(key)
            dedup.append(r)
    return dedup, workspace, run_id


def iter_bounded_files(
    root: pathlib.Path,
    pattern: str,
    *,
    max_depth: int = 6,
) -> Iterator[pathlib.Path]:
    """Bounded `os.walk` matching `pattern`, pruning `.git` and build trees."""
    if not root.is_dir():
        return
    base_str = str(root)
    base_depth = base_str.rstrip(os.sep).count(os.sep)
    for dirpath, dirnames, filenames in os.walk(base_str):
        depth = dirpath.rstrip(os.sep).count(os.sep) - base_depth
        if depth >= max_depth:
            dirnames[:] = []
        else:
            dirnames[:] = [
                d for d in dirnames
                if d not in PRUNED_DIR_NAMES and not d.startswith(".snapshot")
            ]
        for fname in filenames:
            if fnmatch.fnmatch(fname, pattern):
                yield pathlib.Path(dirpath) / fname


def has_bounded_dir(
    root: pathlib.Path,
    names: Iterable[str],
    *,
    max_depth: int = 4,
) -> bool:
    """Returns True if any directory named in `names` exists under `root`."""
    if not root.is_dir():
        return False
    target = set(names)
    base_str = str(root)
    base_depth = base_str.rstrip(os.sep).count(os.sep)
    for dirpath, dirnames, _ in os.walk(base_str):
        depth = dirpath.rstrip(os.sep).count(os.sep) - base_depth
        if any(d in target for d in dirnames):
            return True
        if depth >= max_depth:
            dirnames[:] = []
        else:
            dirnames[:] = [
                d for d in dirnames
                if d not in PRUNED_DIR_NAMES and not d.startswith(".snapshot")
            ]
    return False


def find_ledgers(
    search_roots: list[pathlib.Path],
    workspace: pathlib.Path | None = None,
    *,
    max_depth: int = 5,
) -> list[pathlib.Path]:
    """Finds `ledger.md` files under search roots and bounded `<workspace>/.work`."""
    roots = list(search_roots)
    if workspace and (workspace / ".work").is_dir():
        roots.append(workspace / ".work")
    ledgers: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()
    for root in roots:
        for p in iter_bounded_files(root, "ledger.md", max_depth=max_depth):
            try:
                rp = p.resolve()
                if rp not in seen and rp.is_file():
                    seen.add(rp)
                    ledgers.append(rp)
            except OSError:
                continue
    return ledgers


def _is_nonempty_blocked_reason(raw: str) -> bool:
    cleaned = raw.strip().strip("`").strip(" :.-").strip()
    if not cleaned:
        return False
    low = cleaned.lower()
    if (low in _EMPTY_BLOCKED_VALUES or low.startswith("<none")
            or low.startswith("none (")):
        return False
    return True


_LEDGER_DETAIL_SECTIONS = (
    "the list",
    "sol_gaps",
    "sol gaps",
    "kept",
    "what moved",
    "rounds",
    "optimizations",
)

_DETAIL_COL_KEYWORDS = (
    "class",
    "how",
    "optimiz",
    "lever",
    "mechanism",
    "change",
    "commit",
    "artifact",
    "verdict",
    "closed",
    "improv",
    "gain",
    "note",
)


def match_ledger_status(
    op_key: str,
    statuses: dict[str, tuple[str, str]] | Any,
) -> tuple[str, str] | None:
    """Matches an op key against parsed ledger statuses using `keys_match`."""
    nk = norm_key(op_key)
    if not nk:
        return None
    if nk in statuses:
        return statuses[nk]
    for lk, val in statuses.items():
        if keys_match(nk, lk):
            return val
    return None


def parse_ledger_files(ledger_paths: Iterable[pathlib.Path]) -> LedgerSummary:
    """Parses `## Now`, `## The list`, and kept/round tables across ledgers."""
    summary = LedgerSummary()
    for lp in ledger_paths:
        try:
            lines = lp.read_text(encoding="utf-8",
                                 errors="ignore").splitlines()
        except OSError:
            continue
        section = ""
        in_table = False
        first_col_is_key = False
        gap_idx = -1
        op_idx = -1
        status_idx = -1
        class_idx = -1
        detail_idxs: list[int] = []

        def _reset_table() -> None:
            nonlocal in_table, first_col_is_key
            nonlocal gap_idx, op_idx, status_idx, class_idx, detail_idxs
            in_table = False
            first_col_is_key = False
            gap_idx = -1
            op_idx = -1
            status_idx = -1
            class_idx = -1
            detail_idxs = []

        for raw in lines:
            line = raw.strip()
            if line.startswith("## "):
                section = line[3:].strip().lower()
                _reset_table()
                continue
            if section.startswith("now"):
                m_step = _BLOCKED_STEP_RE.match(line)
                if m_step and _is_nonempty_blocked_reason(m_step.group(1)):
                    summary.is_blocked = True
                m_blk = _BLOCKED_REASON_RE.match(line)
                if m_blk and _is_nonempty_blocked_reason(m_blk.group(1)):
                    summary.is_blocked = True
                continue
            in_list = (section.startswith("the list")
                       or section.startswith("sol_gaps")
                       or section.startswith("sol gaps"))
            in_detail = any(
                section.startswith(p) for p in _LEDGER_DETAIL_SECTIONS)
            if not in_detail:
                continue
            if not line.startswith("|"):
                if line:
                    _reset_table()
                continue
            cols = [c.strip() for c in line.strip("|").split("|")]
            if len(cols) < 2:
                continue
            c0 = cols[0].lower()
            if c0 in ("rank", "round", "#", "gap", "op", "key"):
                _reset_table()
                in_table = True
                first_col_is_key = c0 in ("gap", "op", "key")
                for i, col in enumerate(cols):
                    cl = col.lower()
                    if cl in ("gap", "gap key", "row", "key"):
                        gap_idx = i
                    elif cl.startswith("op") or cl == "target":
                        op_idx = i
                    elif cl == "status":
                        status_idx = i
                    elif "class" in cl:
                        class_idx = i
                        detail_idxs.append(i)
                    elif any(k in cl for k in _DETAIL_COL_KEYWORDS):
                        detail_idxs.append(i)
                if not detail_idxs and len(cols) >= 3:
                    detail_idxs = [len(cols) - 1]
                continue
            if not in_table:
                continue
            if set(cols[0]) <= {"-", ":", " "}:
                continue
            is_rank_token = bool(
                re.match(
                    r"^(?:\d+(?:\.\d+)?|[a-z]\d*(?:\.\d+)?|r\d+(?:[.-]\d+)?)$",
                    c0,
                ))
            if not first_col_is_key and not is_rank_token:
                continue
            if first_col_is_key and not c0:
                continue
            gap_slug = cols[gap_idx] if 0 <= gap_idx < len(cols) else ""
            op_desc = cols[op_idx] if 0 <= op_idx < len(cols) else ""
            status = cols[status_idx] if 0 <= status_idx < len(cols) else ""
            class_col = cols[class_idx] if 0 <= class_idx < len(cols) else ""
            keys = {k for k in (norm_key(gap_slug), norm_key(op_desc)) if k}
            is_terminal = bool(
                _TERMINAL_STATUS_RE.match(status)
                or _TERMINAL_CLASS_PREFIX_RE.match(class_col))
            status_low = status.strip().lower()
            is_unattacked_list_row = (in_list and not is_terminal
                                      and status_low
                                      in _UNATTACKED_LEDGER_STATUSES)
            if not is_unattacked_list_row:
                details = [
                    cols[i] for i in detail_idxs
                    if 0 <= i < len(cols) and cols[i]
                    and cols[i].lower() not in ("-", "—", "n/a", "none")
                ]
                detail_str = " · ".join(details)
                summary_note = (f"{status}: {detail_str}".strip(": ")
                                if status and detail_str else
                                (detail_str
                                 or f"{gap_slug}: {status}".strip(": ")))
                for k in keys:
                    if status or summary_note:
                        prev = summary.statuses.get(k)
                        if prev and prev[1] and summary_note:
                            if summary_note not in prev[1]:
                                summary.statuses[k] = (
                                    status or prev[0],
                                    f"{prev[1]}; {summary_note}",
                                )
                        else:
                            summary.statuses[k] = (
                                status or "attacked",
                                summary_note,
                            )
            if in_list and (first_col_is_key or is_rank_token):
                summary.found_any = True
                if is_terminal:
                    summary.terminal_keys.update(keys)
                else:
                    summary.open_gaps.append(gap_slug or op_desc or cols[0])
    return summary
