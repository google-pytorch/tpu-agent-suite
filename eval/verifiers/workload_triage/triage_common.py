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
"""Shared trajectory helpers for workload-triage evaluation verifiers.

Contains pure helper functions (no ``@criterion`` decorators) so it can be
staged alongside individual RewardKit verifier scripts via ``deps`` without
registering duplicate criteria. Matches tool calls emitted by Claude Code,
Antigravity, Cursor, and Codex (including ``exec_command`` shell reads).
"""

from __future__ import annotations

import json
import os
import posixpath
import re
from pathlib import Path
from typing import Any

WORKLOAD_TRIAGE_REF = "tpu-agent/workload-triage.md"
QUERY_UNDERSTANDING_REF = "tpu-agent/query-understanding.md"
ALLOWED_PRE_PLAN_DELEGATES = frozenset({"tpu-knowledge-base"})

_SUBAGENT_TOOLS = frozenset({
    "agent",
    "task",
    "invoke_subagent",
    "subagent",
    "delegate",
    "spawn_agent",
})
_TARGET_KEYS = frozenset({
    "subagent_type",
    "subagent",
    "agent_name",
    "agent_type",
    "type_name",
    "typename",
})
# Antigravity's ``invoke_subagent`` sends a free-text ``Role`` (a job title such
# as "TPU Knowledge Researcher") beside ``TypeName``. It names the agent only
# when no type key is present.
_FALLBACK_TARGET_KEYS = frozenset({"role"})
_READ_TOOLS = frozenset({
    "read",
    "view_file",
    "read_file",
    "read_many_files",
    "view",
    "open",
})
_PATH_KEYS = frozenset({
    "file_path",
    "path",
    "absolutepath",
    "targetfile",
    "target_file",
    "filename",
    "file",
})
_PATH_LIST_KEYS = frozenset({"paths", "files"})
_SHELL_TOOLS = frozenset({
    "exec_command",
    "bash",
    "shell",
    "run_command",
    "run_terminal_cmd",
    "run_shell_command",
    "command_execution",
})
_CMD_KEYS = frozenset({
    "cmd",
    "command",
    "commandline",
    "command_line",
    "script",
})
_CWD_KEYS = frozenset({"workdir", "cwd", "working_directory"})

_SEGMENT_SPLIT_RE = re.compile(r"(?:&&|\|\||[;\n|])")
_CD_RE = re.compile(
    r"^\s*cd\s+(?:--\s+)?(?:'([^']+)'|\"([^\"]+)\"|([^\s;&|]+))\s*$")
_SHELL_READ_RE = re.compile(
    r"(?:^|[\s(`])"
    r"(?:cat|sed|head|tail|less|more|nl|bat|batcat|awk|gawk|"
    r"grep|egrep|fgrep|rg|python3?(?:\.\d+)?)\b")
_INPUT_REDIRECT_RE = re.compile(r"(?:^|[^<])<\s*(?![<&])")


def load_trajectory(workspace: Path | None = None) -> dict[str, Any]:
    """Loads the ATIF trajectory dict, returning ``{}`` when unavailable."""
    logs_dir = Path(os.environ.get("LOGS_DIR", "/logs"))
    candidates = [
        os.environ.get("HARBOR_TRAJECTORY_PATH", ""),
        str(logs_dir / "agent" / "trajectory.json"),
        str(logs_dir / "trajectory.json"),
    ]
    if workspace is not None:
        candidates.extend([
            str(workspace / "agent" / "trajectory.json"),
            str(workspace / "trajectory.json"),
        ])
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            try:
                data = json.loads(Path(candidate).read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
            except (json.JSONDecodeError, OSError):
                return {}
    return {}


def load_verifier_params(verifier_name: str) -> dict[str, Any]:
    """Reads parameters for ``verifier_name`` from ``verifier_params.json``."""
    params_path = Path(os.environ.get("TESTS_DIR",
                                      "/tests")) / "verifier_params.json"
    if not params_path.is_file():
        return {}
    try:
        raw = json.loads(params_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(raw, dict):
        return {}
    scoped = raw.get(verifier_name)
    return scoped if isinstance(scoped, dict) else {}


def tool_calls(trajectory: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Returns ``(lowercased_tool_name, arguments)`` for every call in order."""
    raw: list[dict[str, Any]] = []
    for step in trajectory.get("steps") or []:
        if isinstance(step, dict):
            raw.extend(tc for tc in step.get("tool_calls") or []
                       if isinstance(tc, dict))
    raw.extend(tc for tc in trajectory.get("tool_calls") or []
               if isinstance(tc, dict))
    calls: list[tuple[str, dict[str, Any]]] = []
    for tc in raw:
        name = str(
            tc.get("function_name") or tc.get("name") or tc.get("tool_name")
            or "").lower()
        args = tc.get("arguments") or tc.get("args") or tc.get("input") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"cmd": args}
        calls.append((name, args if isinstance(args, dict) else {}))
    return calls


def _normalize_agent_name(raw: str) -> str:
    """Strips optional plugin namespace prefix and normalizes separators."""
    return raw.strip().split(":", 1)[-1].lower().replace("_", "-")


def _named_targets(args: dict[str, Any]) -> list[str]:
    """Agent names in one call's arguments, preferring type keys over a role."""
    for keys in (_TARGET_KEYS, _FALLBACK_TARGET_KEYS):
        named = [
            str(v) for k, v in args.items()
            if k.lower() in keys and isinstance(v, str) and v.strip()
        ]
        if named:
            return named
    return []


def delegation_targets(trajectory: dict[str, Any]) -> list[str]:
    """Returns normalized subagent targets invoked in order (``""`` if unnamed)."""
    targets: list[str] = []
    for name, args in tool_calls(trajectory):
        if name not in _SUBAGENT_TOOLS:
            continue
        named = _named_targets(args)
        for sub in args.get("Subagents") or args.get("subagents") or []:
            if isinstance(sub, dict):
                named.extend(_named_targets(sub))
        targets.extend(
            dict.fromkeys(_normalize_agent_name(n) for n in named) or [""])
    return targets


def delegated_to_any_specialist(trajectory: dict[str, Any]) -> bool:
    """Returns True when any subagent delegation call was emitted."""
    return bool(delegation_targets(trajectory))


def _path_matches(candidate: str, target: str, base_dir: str = "") -> bool:
    """Checks whether ``candidate`` resolves to or ends with ``target``."""
    cand_norm = posixpath.normpath(candidate.strip().replace("\\", "/"))
    targ_norm = posixpath.normpath(target.strip().replace("\\", "/"))
    if targ_norm.startswith("/"):
        if base_dir and not cand_norm.startswith("/"):
            cand_abs = posixpath.normpath(posixpath.join(base_dir, cand_norm))
        else:
            cand_abs = cand_norm
        if cand_abs == targ_norm:
            return True
        if base_dir == "/workspace" or not cand_norm.startswith("/"):
            ws_rel = targ_norm.removeprefix("/workspace/")
            if ws_rel != targ_norm and cand_norm == ws_rel:
                return True
        return False
    return cand_norm == targ_norm or cand_norm.endswith(f"/{targ_norm}")


def _extract_shell_command(args: dict[str, Any]) -> str:
    """Extracts the shell command string from str or argv-list arguments."""
    for key, val in args.items():
        if key.lower() not in _CMD_KEYS:
            continue
        if isinstance(val, str):
            return val
        if isinstance(val, list) and val:
            strs = [str(x) for x in val]
            if len(strs) >= 3 and strs[1] in ("-c", "-lc"):
                return strs[2]
            return " ".join(strs)
    return ""


def _extract_cwd(args: dict[str, Any], default_cwd: str = "/workspace") -> str:
    for key, val in args.items():
        if key.lower() in _CWD_KEYS and isinstance(val, str) and val.strip():
            return posixpath.normpath(val.strip())
    return default_cwd


def _segment_mentions_target(segment: str, target: str, cwd: str) -> bool:
    """Checks whether a shell command segment names ``target``."""
    targ_norm = posixpath.normpath(target.strip().replace("\\", "/"))
    if not targ_norm.startswith("/"):
        return targ_norm in segment.replace("\\", "/")
    if targ_norm in segment.replace("\\", "/"):
        return True
    # Match relative paths resolved against the shell's current directory.
    tokens = re.findall(r"[^\s'\"<>()=;,]+", segment)
    return any(
        _path_matches(tok, targ_norm, base_dir=cwd) for tok in tokens
        if not tok.startswith("-"))


def _shell_reads_target(cmd: str, target: str, initial_cwd: str) -> bool:
    """Checks whether a shell command invokes a file-reading command on ``target``."""
    cwd = initial_cwd
    for seg in _SEGMENT_SPLIT_RE.split(cmd):
        cd_match = _CD_RE.match(seg)
        if cd_match:
            dest = cd_match.group(1) or cd_match.group(2) or cd_match.group(3)
            if dest.startswith("/"):
                cwd = posixpath.normpath(dest)
            elif cwd:
                cwd = posixpath.normpath(posixpath.join(cwd, dest))
            continue
        if not (_SHELL_READ_RE.search(seg) or _INPUT_REDIRECT_RE.search(seg)):
            continue
        if _segment_mentions_target(seg, target, cwd):
            return True
    return False


def read_path(
    trajectory: dict[str, Any],
    target: str,
    default_cwd: str = "/workspace",
) -> bool:
    """Returns True if ``target`` was read via a read tool or shell read command."""
    for name, args in tool_calls(trajectory):
        if name in _READ_TOOLS:
            cwd = _extract_cwd(args, default_cwd=default_cwd)
            for key, val in args.items():
                k = key.lower()
                if k in _PATH_KEYS and isinstance(val, str):
                    if _path_matches(val, target, base_dir=cwd):
                        return True
                elif k in _PATH_LIST_KEYS and isinstance(val, list):
                    if any(
                            isinstance(item, str)
                            and _path_matches(item, target, base_dir=cwd)
                            for item in val):
                        return True
        elif name in _SHELL_TOOLS:
            cmd = _extract_shell_command(args)
            if cmd and _shell_reads_target(
                    cmd,
                    target,
                    initial_cwd=_extract_cwd(args, default_cwd=default_cwd),
            ):
                return True
    return False
