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
"""Optimization-scope, path-glob, protected-store, and shell mutation fencing."""

from __future__ import annotations

import contextlib
import functools
import os
import pathlib
import re
import shlex
import tempfile
from collections.abc import Mapping
from typing import Any

from framework import paths, utils

Path = pathlib.Path
TpuAgentSuiteError = utils.TpuAgentSuiteError

SCOPE_VIOLATION = "SCOPE_VIOLATION"
VALID_SCOPES = ("config_only", "kernels_only", "model_and_config", "full")
DEFAULT_SCOPE = "full"

# Default package-level specialist lists for scope fencing.
SCOPE_BLOCKED_AGENTS: dict[str, frozenset[str]] = {
    "config_only":
    frozenset({
        "tpu-kernel-development", "tpu-pallas", "kernel-worker",
        "tpu-code-arm", "tpu-unwiring", "tpu-sharding", "tpu-sharding-executor"
    }),
    "kernels_only":
    frozenset({
        "tpu-code-arm", "tpu-unwiring", "tpu-sharding", "tpu-sharding-executor"
    }),
    "model_and_config":
    frozenset({"tpu-kernel-development", "tpu-pallas", "kernel-worker"}),
    "full":
    frozenset(),
}
CODE_EXTENSIONS = frozenset({
    ".py", ".pyx", ".pxd", ".cu", ".cuh", ".c", ".cc", ".cpp", ".cxx", ".h",
    ".hpp", ".rs", ".go", ".mlx", ".ttir"
})
LOW_LEVEL_KERNEL_EXTENSIONS = frozenset({".cu", ".cuh", ".ttir"})

_APPLY_PATCH_RE = re.compile(
    r"^\*\*\*\s+(?:Add File|Update File|Delete File|Move to):\s+(.+?)\s*$",
    re.MULTILINE)
_SHELL_PY_WRITE_RE = re.compile(
    r"""(?:open\s*\(\s*['"]([^'"]+)['"]\s*,\s*['"][wa+]|"""
    r"""Path\s*\(\s*['"]([^'"]+)['"]\s*\)\s*\.\s*write_(?:text|bytes))""")
_HEREDOC_START_RE = re.compile(
    r"<<(-?)\s*(?:['\"]([^'\"]+)['\"]|([A-Za-z0-9_.-]+))")
_SHELL_SEPS = frozenset({";", "|", "&&", "||", "&", "(", ")", "\n"})
_SHELL_WRAPPERS: dict[str, frozenset[str]] = {
    "sudo": frozenset({"-u", "-g", "-C", "-p", "-h", "-r", "-t", "-D", "-R"}),
    "env": frozenset({"-u", "-C", "-S"}),
    "nice": frozenset({"-n"}),
    "command": frozenset(),
    "nohup": frozenset(),
    "time": frozenset(),
}
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_UNPARSEABLE_SHELL = "\x00__UNPARSEABLE_SHELL__"
_PROTECTED_HINTS = (
    ".tpu-agent-suite",
    "tpu-agent-suite",
    paths.ENVIRONMENT_FILE,
    paths.OWNERSHIP_FILE,
    paths.ACTIVE_RUN_FILE,
    "guardrails.json",
    "run.json",
    "campaigns",
    "sessions",
)


def validate_glob_pattern(pattern: str, field: str = "path pattern") -> str:
    """Validate and normalize a workspace-relative glob pattern."""
    raw = pattern.strip().replace("\\", "/")
    if not raw or "\x00" in raw or raw.startswith("/"):
        raise TpuAgentSuiteError(
            f"{field} must be a non-empty workspace-relative glob: {pattern!r}"
        )
    while raw.startswith("./"):
        raw = raw[2:]
    if not (raw := raw.strip("/")):
        raise TpuAgentSuiteError(f"{field} must not be empty")
    return utils.safe_relative(raw, field).as_posix()


@functools.lru_cache(maxsize=256)
def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    rx = re.escape(validate_glob_pattern(pattern))
    for tok, rep in ((r"\*\*/", "(?:.+/)?"), (r"/\*\*", "(?:/.*)?"),
                     (r"\*\*", ".*"), (r"\*", "[^/]*"), (r"\?", "[^/]")):
        rx = rx.replace(tok, rep)
    return re.compile(f"^{rx}$")


def _glob_matches(rel_posix: str, pattern: str) -> bool:
    return bool(_glob_to_regex(pattern).match(rel_posix))


def _is_within(candidate: Path, root: Path) -> bool:
    try:
        return candidate.resolve().is_relative_to(root.resolve())
    except (OSError, ValueError):
        return False


def _resolve_candidate(raw_path: str, workspace: Path) -> Path:
    if "\x00" in raw_path:
        raise ValueError("NUL byte in path")
    expanded = Path(os.path.expanduser(raw_path))
    ws = Path(os.path.expanduser(str(workspace))).resolve()
    return (expanded if expanded.is_absolute() else (ws / expanded)).resolve()


def _is_run_artifact_path(target: Path, run_id: str) -> bool:
    with contextlib.suppress(TpuAgentSuiteError, OSError, ValueError):
        return bool(
            run_id and _is_within(target, paths.get_run_artifacts_dir(run_id)))
    return False


def _protected_mutation_reason(target: Path, workspace: Path) -> str | None:
    resolved = target.resolve()
    home = paths.get_tpu_agent_suite_home().resolve()
    runs_root = paths.get_runs_root().resolve()
    ws_cfg = paths.tpu_agent_suite_dir_for(workspace).resolve()
    if resolved in (home, runs_root, ws_cfg) or resolved.parent == runs_root:
        return f"{SCOPE_VIOLATION}: {target} is a protected framework store directory."
    for root, desc in ((paths.get_campaigns_root(),
                        "protected campaign/guardrail storage"),
                       (paths.get_sessions_root(), "protected session state"),
                       (home / paths.PACKAGES_DIRNAME,
                        "the installed package store")):
        if _is_within(resolved, root):
            return f"{SCOPE_VIOLATION}: {target} is inside {desc}."
    if resolved.parent.parent == runs_root and resolved.name == "run.json":
        return f"{SCOPE_VIOLATION}: {target} is a sealed run metadata record."
    for cfg_dir in (ws_cfg, home):
        for name in (paths.ENVIRONMENT_FILE, paths.OWNERSHIP_FILE,
                     paths.ACTIVE_RUN_FILE):
            if resolved == (cfg_dir / name).resolve():
                return (
                    f"{SCOPE_VIOLATION}: direct edits to {name} are "
                    "blocked; use `runtime.py config set --user-confirmed`.")
    return None


_PROTECTED_READ_TOOLS = frozenset({
    "read",
    "view_file",
    "read_file",
    "search",
    "grep",
    "glob",
    "grep_search",
    "find_by_name",
    "list_dir",
})
_READ_PATH_KEYS = (
    "file_path",
    "path",
    "target_file",
    "TargetFile",
    "Path",
    "AbsolutePath",
    "SearchPath",
    "SearchDirectory",
    "DirectoryPath",
)


def check_protected_campaigns_read(tool: str, args: dict[str, Any],
                                   workspace: Path) -> str | None:
    """Deny direct agent reads/searches of protected campaigns/ (writes are fenced by `_protected_mutation_reason`)."""
    if (t := tool.strip().lower()) not in _PROTECTED_READ_TOOLS:
        return None
    raw_path = next(
        (str(args[k]).strip() for k in _READ_PATH_KEYS
         if isinstance(args.get(k), str) and str(args[k]).strip()),
        "",
    )
    if not raw_path:
        return None
    try:
        resolved = _resolve_candidate(raw_path, workspace)
    except (OSError, ValueError, RuntimeError):
        return None
    if _is_within(resolved, paths.get_campaigns_root()):
        return (f"{SCOPE_VIOLATION}: direct {t} access to protected campaigns "
                f"store ({paths.CAMPAIGNS_HOME_SPELLING}/) is denied; use "
                "`framework/runtime.py hc` commands instead.")
    return None


def _shell_may_touch_protected(command: str) -> bool:
    home_str = str(paths.get_tpu_agent_suite_home())
    return home_str in command or any(h in command for h in _PROTECTED_HINTS)


def check_path_fence(raw_path: str,
                     config: Any,
                     workspace: Path,
                     run_id: str = "") -> str | None:
    """Return a denial reason if writing/editing `raw_path` violates scope or globs."""
    fenced = config.has_scope_or_path_fence()
    if raw_path == _UNPARSEABLE_SHELL:
        return (f"{SCOPE_VIOLATION}: unparseable shell command blocked while "
                "scope or path fencing is active." if fenced else None)
    if not raw_path or "\x00" in raw_path:
        return f"{SCOPE_VIOLATION}: invalid target file path."
    try:
        ws = Path(os.path.expanduser(str(workspace))).resolve()
        cand = _resolve_candidate(raw_path, ws)
        prot = _protected_mutation_reason(cand, ws)
    except (OSError, ValueError, RuntimeError):
        return f"{SCOPE_VIOLATION}: invalid target file path: {raw_path!r}."
    if prot or _is_run_artifact_path(cand, run_id) or not fenced:
        return prot
    if not _is_within(cand, ws):
        tmp_root = Path(tempfile.gettempdir()).resolve()
        in_scratch = (cand != tmp_root and _is_within(cand, tmp_root)
                      and (ws.parent == tmp_root
                           or not _is_within(cand, ws.parent)))
        if not in_scratch:
            return (
                f"{SCOPE_VIOLATION}: editing {raw_path!r} outside "
                f"workspace {ws} is blocked while scope fencing is active.")
        return None
    if (rel := cand.relative_to(ws).as_posix()) == ".":
        return f"{SCOPE_VIOLATION}: cannot write directly to workspace root."
    for denied in config.denied_paths:
        if _glob_matches(rel, denied):
            return (f"{SCOPE_VIOLATION}: modifying '{rel}' is blocked by "
                    f"denied_paths pattern {denied!r}.")
    if config.allowed_paths and not any(
            _glob_matches(rel, pat) for pat in config.allowed_paths):
        return (f"{SCOPE_VIOLATION}: modifying '{rel}' is outside "
                f"allowed_paths {list(config.allowed_paths)}.")
    # Scope file-type checks run conjunctively with `allowed_paths`. `kernels_only`
    # fences specialist delegates and pairs with `allowed_paths` for directories
    # because Python Pallas/Triton kernels share `.py` extensions with model code.
    ext, scope = cand.suffix.lower(), config.optimization_scope
    if scope == "config_only" and ext in CODE_EXTENSIONS:
        return (f"{SCOPE_VIOLATION}: optimization_scope='config_only' "
                f"forbids modifying source code file '{rel}'.")
    if scope == "model_and_config" and ext in LOW_LEVEL_KERNEL_EXTENSIONS:
        return (f"{SCOPE_VIOLATION}: optimization_scope='model_and_config' "
                f"forbids modifying low-level kernel file '{rel}'.")
    return None


def check_delegate_scope(subagent: str, config: Any) -> str | None:
    """Return a denial reason if delegating to `subagent` violates `config`."""
    bare = utils.strip_plugin_prefix(subagent)
    if bare in SCOPE_BLOCKED_AGENTS.get(config.optimization_scope,
                                        frozenset()):
        return (f"{SCOPE_VIOLATION}: delegating to '{bare}' is blocked by "
                f"optimization_scope={config.optimization_scope!r}.")
    return None


@functools.lru_cache(maxsize=1)
def _write_edit_spec() -> tuple[frozenset[str], tuple[str, ...]]:
    tools = {"write", "edit", "write_file", "edit_file", "apply_patch"}
    path_keys: dict[str, None] = {"path": None, "Path": None}
    tm = utils.get_tool_mappings()
    for canonical in ("write", "edit"):
        for h_def in ((tm.get(canonical) or {}).get("harnesses")
                      or {}).values():
            tools.update(h_def.get("tools") or ())
            raw_p = (h_def.get("args") or {}).get("path")
            for k in ([raw_p] if isinstance(raw_p, str) else (raw_p or [])):
                path_keys[str(k)] = None
    return frozenset(tools), tuple(path_keys)


def _extract_patch_paths(text: str) -> list[str]:
    return ([
        m.group(1).strip() for m in _APPLY_PATCH_RE.finditer(text)
        if m.group(1).strip()
    ] if "*** Begin Patch" in text else [])


def _clean_shell_target(tok: str) -> str:
    if not tok or tok in _SHELL_SEPS:
        return ""
    single = len(tok) >= 2 and tok[0] == "'" and tok[-1] == "'"
    u = (tok[1:-1] if
         (single or
          (len(tok) >= 2 and tok[0] == '"' and tok[-1] == '"')) else tok)
    if not single and "$" in u:
        u = os.path.expandvars(u)
        if "$" in u:
            return _UNPARSEABLE_SHELL
    return "" if (not u or u.startswith(("-", "/dev/")) or u.isdigit()) else u


def _strip_heredoc_bodies(command: str) -> str:
    if "<<" not in command or "\n" not in command:
        return command
    lines, out, i = command.splitlines(), [], 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        i += 1
        for m in _HEREDOC_START_RE.finditer(line):
            strip_tabs, delim = bool(m.group(1)), m.group(2) or m.group(3)
            for j in range(i, len(lines)):
                if (lines[j].lstrip("\t")
                        if strip_tabs else lines[j]).strip() == delim:
                    i = j + 1
                    break
    return "\n".join(out)


def _expand_copy_dest(srcs: list[str], dst: str,
                      workspace: Path | None) -> list[str]:
    is_dir = dst in (".", "./", "..", "../") or dst.endswith("/")
    if not is_dir and workspace is not None:
        with contextlib.suppress(OSError, ValueError, RuntimeError):
            is_dir = _resolve_candidate(dst, workspace).is_dir()
    if not is_dir:
        return [dst]
    pfx = dst.rstrip("/") or "."
    out: list[str] = []
    for s in srcs:
        if s == _UNPARSEABLE_SHELL:
            out.extend((_UNPARSEABLE_SHELL, dst))
        elif (b := os.path.basename(s.rstrip("/"))) and b not in (".", ".."):
            out.append(f"{pfx}/{b}")
    return out or [dst]


def _sed_inplace_targets(cmd_tokens: list[str],
                         redirects: tuple[str, ...]) -> list[str]:
    inplace = explicit = False
    pos, it = [], iter(cmd_tokens[1:])
    for tok in it:
        if tok in (*redirects, "<", "<<"):
            next(it, None)
        elif tok in ("-e", "-f", "--expression", "--file"):
            explicit = True
            next(it, None)
        elif tok.startswith(("--expression=", "--file=")):
            explicit = True
        elif tok == "-i" or tok.startswith(("-i", "--in-place")):
            inplace = True
        elif c := _clean_shell_target(tok):
            pos.append(c)
    return (pos if explicit else pos[1:]) if inplace else []


def _unwrap_cmd_index(tokens: list[str], start: int, end: int) -> int:
    i = start
    while i < end:
        tok = tokens[i]
        if _ENV_ASSIGN_RE.match(tok):
            i += 1
            continue
        base = os.path.basename(_clean_shell_target(tok) or tok)
        if (val_flags := _SHELL_WRAPPERS.get(base)) is not None:
            i += 1
            while i < end and tokens[i].startswith("-"):
                flag = tokens[i]
                i += 2 if flag in val_flags else 1
            continue
        break
    return i


def _strip_comment_tokens(raw_tokens: list[str]) -> list[str]:
    out, in_comment = [], False
    for tok in raw_tokens:
        if in_comment:
            if tok == "\n":
                in_comment = False
                out.append(tok)
        elif tok == "#":
            in_comment = True
        else:
            out.append(tok)
    return out


def _extract_shell_mutation_paths(command: str,
                                  workspace: Path | None = None) -> list[str]:
    if not command:
        return []
    found = _extract_patch_paths(command) + [
        c for m in _SHELL_PY_WRITE_RE.finditer(command)
        if (c := _clean_shell_target((m.group(1) or m.group(2) or "").strip()))
    ]
    stripped = re.sub(r"\\\r?\n", " ", _strip_heredoc_bodies(command))
    lexer = shlex.shlex(stripped, posix=False, punctuation_chars=True)
    lexer.commenters = ""
    lexer.whitespace = " \t\r"
    lexer.wordchars += "./-~+@:%=,*?$"
    try:
        tokens = _strip_comment_tokens(list(lexer))
    except ValueError:
        return [*found, _UNPARSEABLE_SHELL]
    redirects = (">", ">>", ">|", "&>", "&>>")
    ws_resolved = (Path(os.path.expanduser(str(workspace))).resolve()
                   if workspace is not None else None)
    cwd = ws_resolved

    def qualify(target: str) -> str:
        if (not target or target == _UNPARSEABLE_SHELL or cwd is None
                or os.path.isabs(os.path.expanduser(target))):
            return target
        return str(cwd / target) if cwd != ws_resolved else target

    idx = 0
    while idx < len(tokens):
        if tokens[idx] in _SHELL_SEPS:
            idx += 1
            continue
        end = next(
            (j
             for j in range(idx + 1, len(tokens)) if tokens[j] in _SHELL_SEPS),
            len(tokens))
        for j in range(idx, end):
            if (tokens[j] in redirects and j + 1 < end
                    and (target := _clean_shell_target(tokens[j + 1]))):
                found.append(qualify(target))
        cmd_idx = _unwrap_cmd_index(tokens, idx, end)
        if cmd_idx < end:
            cmd = os.path.basename(
                _clean_shell_target(tokens[cmd_idx]) or tokens[cmd_idx])
            pos = [
                c for j in range(cmd_idx + 1, end)
                if (j == cmd_idx +
                    1 or tokens[j - 1] not in (*redirects, "<", "<<")) and (
                        c := _clean_shell_target(tokens[j]))
            ]
            if cmd == "cd":
                if not pos:
                    cwd = Path.home()
                elif pos[0] == _UNPARSEABLE_SHELL:
                    found.append(_UNPARSEABLE_SHELL)
                else:
                    with contextlib.suppress(OSError, ValueError,
                                             RuntimeError):
                        cwd = _resolve_candidate(pos[0], cwd or Path.cwd())
            elif cmd in ("pushd", "popd"):
                found.append(_UNPARSEABLE_SHELL)
            elif cmd in ("tee", "rm", "touch", "truncate"):
                found.extend(qualify(p) for p in pos)
            elif cmd in ("cp", "mv") and len(pos) >= 2:
                if cmd == "mv":
                    found.extend(qualify(p) for p in pos[:-1])
                found.extend(
                    qualify(p)
                    for p in _expand_copy_dest(pos[:-1], pos[-1], cwd))
            elif cmd == "sed":
                found.extend(
                    qualify(p) for p in _sed_inplace_targets(
                        tokens[cmd_idx:end], redirects))
        idx = end
    return found


def extract_mutation_paths(tool: str,
                           args: Mapping[str, Any],
                           workspace: Path | None = None,
                           *,
                           protected_only: bool = False) -> list[str]:
    """Extract target file path(s) from `write`, `edit`, `apply_patch`, or `shell` args."""
    if tool == "shell":
        cmd = str(args.get("command") or "")
        if protected_only and not _shell_may_touch_protected(cmd):
            return []
        return _extract_shell_mutation_paths(cmd, workspace=workspace)
    tools, path_keys = _write_edit_spec()
    if tool not in tools:
        return []
    for key in path_keys:
        if isinstance(val := args.get(key), str) and val.strip():
            return [val.strip()]
    for key in ("content", "input", "patch", "command"):
        if isinstance(val := args.get(key),
                      str) and (paths_out := _extract_patch_paths(val)):
            return paths_out
    return []
