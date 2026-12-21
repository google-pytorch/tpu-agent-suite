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
"""Counts per-subagent invocations, turns, tool calls, and times from trial logs.

Reads each harness's native persisted log directly (capturing all delegation
depths without depending on lossy trajectory conversions):

- Claude Code: `$LOGS_DIR/agent/sessions/.../subagents/agent-*.{jsonl,meta.json}`
  plus `$LOGS_DIR/agent/trajectory.json` for errored/unstarted dispatches.
- Codex: `$LOGS_DIR/agent/sessions/**/*.jsonl` child rollouts (all depths) plus
  `$LOGS_DIR/agent/trajectory.json` for errored/unstarted dispatches.
- Antigravity: `$LOGS_DIR/agent/antigravity-cli.trajectory.jsonl` directly
  (`PLANNER_RESPONSE` -> same-depth tool response -> latest same-depth
  `[Message] sender=<id>` reply, plus depth >= 1 planner steps for turns and
  tool calls).

Writes `$LOGS_DIR/verifier/subagent_stats.json` and returns `1.0`.
"""

from __future__ import annotations

import datetime as dt
import itertools
import json
import os
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from rewardkit import criterion

Span = tuple[float, float]
JsonObj = Mapping[str, Any]

_TRAJECTORY_PATH = Path("agent") / "trajectory.json"
_ANTIGRAVITY_RAW_PATH = Path("agent") / "antigravity-cli.trajectory.jsonl"
_SESSIONS_PATH = Path("agent") / "sessions"
_SUMMARY_PATH = Path("verifier") / "subagent_stats.json"

_STATUS_COMPLETED = "completed"
_STATUS_ERRORED = "errored"
_STATUS_INCOMPLETE = "incomplete"

_HARNESS_CLAUDE = "claude_code"
_HARNESS_CODEX = "codex"
_HARNESS_ANTIGRAVITY = "antigravity"
_HARNESS_UNKNOWN = "unknown"

_SOURCE_TRAJECTORY = "trajectory"
_SOURCE_SESSIONS = "trajectory_and_sessions"
_SOURCE_UNAVAILABLE = "unavailable"

_TIMING_CLAUDE = "claude_subagent_session"
_TIMING_CODEX = "codex_subagent_rollout"
_TIMING_ANTIGRAVITY = "antigravity_message_span"
_HARNESS_TIMING_SOURCE = {
    _HARNESS_CLAUDE: _TIMING_CLAUDE,
    _HARNESS_CODEX: _TIMING_CODEX,
    _HARNESS_ANTIGRAVITY: _TIMING_ANTIGRAVITY,
}

_CLAUDE_TOOLS = frozenset({"Agent", "Task"})
_ANTIGRAVITY_TOOL = "invoke_subagent"
_CODEX_TOOL_SUFFIX = "spawn_agent"
_CODEX_SESSION_META = "session_meta"
_CODEX_TOOL_CALL_TYPES = frozenset({
    "function_call",
    "custom_tool_call",
    "local_shell_call",
    "web_search_call",
})
_CODEX_OBSERVATION_ID_KEYS = (
    "agent_id",
    "thread_id",
    "task_name",
    "agent_path",
)
_ANTIGRAVITY_PLANNER_RESPONSE = "PLANNER_RESPONSE"
_ANTIGRAVITY_MESSAGE_TYPES = frozenset({"SYSTEM_MESSAGE", "USER_INPUT"})
_ANTIGRAVITY_NON_RESULT_TYPES = _ANTIGRAVITY_MESSAGE_TYPES | frozenset({
    "CHECKPOINT",
    "CONVERSATION_HISTORY",
    "EPHEMERAL_MESSAGE",
    "ERROR_MESSAGE",
    "SYSTEM_ERROR",
})
_FAILED_STATUSES = frozenset({
    "ERROR",
    "ERRORED",
    "FAILED",
    "ABORTED",
    "CANCELED",
    "CANCELLED",
    "TIMEOUT",
    "CORTEX_STEP_STATUS_ERROR",
})

_ANTIGRAVITY_MESSAGE_RE = re.compile(
    r"\[Message\]\s+(?:timestamp=(?P<timestamp>\S+)\s+)?"
    r"sender=(?P<sender>\S+)")
_ANTIGRAVITY_CONVERSATION_ID_RE = re.compile(
    r'"conversationId"\s*:\s*"(?P<conversation_id>[^"]+)"')
_CLAUDE_AGENT_ID_RE = re.compile(
    r'"?agentId"?\s*:\s*"?(?P<agent_id>[A-Za-z0-9_-]+)')


class _SubagentCall(NamedTuple):
    """One normalized subagent invocation with optional wall-clock span and activity."""

    agent: str
    status: str  # _STATUS_COMPLETED | _STATUS_ERRORED | _STATUS_INCOMPLETE
    start_s: float | None = None
    end_s: float | None = None
    turns: int = 0
    tool_calls: int = 0


def _parse_iso_timestamp(value: Any) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = dt.datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.timestamp()


def _merge_spans(spans: Iterable[Span]) -> list[Span]:
    valid = sorted((start, end) for start, end in spans if end > start)
    if not valid:
        return []
    merged = [valid[0]]
    for start, end in valid[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _nested_dict(value: Any, *keys: str) -> JsonObj:
    cur = value
    for key in keys:
        cur = cur.get(key) if isinstance(cur, Mapping) else None
    return cur if isinstance(cur, Mapping) else {}


def _str_field(obj: JsonObj, key: str) -> str:
    value = obj.get(key)
    return value.strip() if isinstance(value, str) else ""


def _int_field(obj: JsonObj, key: str) -> int | None:
    value = obj.get(key)
    return value if type(value) is int else None


def _has_error_payload(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    return isinstance(value, Mapping) and bool(value)


def _strip_agent_prefix(raw: Any) -> str:
    return raw.split(":", 1)[-1].strip() if isinstance(raw, str) else ""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        if path.is_symlink() or not path.is_file():
            return {}
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _parse_json_dict(raw: str) -> dict[str, Any] | None:
    if not (line := raw.strip()):
        return None
    try:
        parsed = json.loads(line)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _iter_jsonl_records(path: Path) -> Iterator[dict[str, Any]]:
    try:
        if path.is_symlink() or not path.is_file():
            return
        with path.open(encoding="utf-8", errors="ignore") as handle:
            for raw in handle:
                if (parsed := _parse_json_dict(raw)) is not None:
                    yield parsed
    except OSError:
        return


def _first_jsonl_record(path: Path) -> dict[str, Any] | None:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        with path.open(encoding="utf-8", errors="ignore") as handle:
            for raw in handle:
                if (parsed := _parse_json_dict(raw)) is not None:
                    return parsed
    except OSError:
        return None
    return None


def _iter_jsonl(root: Path, pattern: str) -> list[Path]:
    try:
        candidates = (sorted(root.rglob(pattern))
                      if not root.is_symlink() and root.is_dir() else [])
    except OSError:
        return []
    found: list[Path] = []
    for path in candidates:
        try:
            if not path.is_symlink() and path.is_file():
                found.append(path)
        except OSError:
            continue
    return found


def _iter_claude_subagent_logs(logs_dir: Path) -> list[Path]:
    return [
        path
        for path in _iter_jsonl(logs_dir / _SESSIONS_PATH, "agent-*.jsonl")
        if path.parent.name == "subagents"
    ]


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n".join(text for item in content if isinstance(item, Mapping)
                     and isinstance(text := item.get("text"), str))


def _extract_json_field_values(text: str, keys: Iterable[str]) -> set[str]:
    """Extracts exact string values for `keys` from JSON objects in `text`."""
    if "{" not in text:
        return set()
    key_tuple = tuple(keys)
    decoder, found, pos = json.JSONDecoder(), set(), 0
    while (start := text.find("{", pos)) != -1:
        try:
            obj, end = decoder.raw_decode(text, start)
        except ValueError:
            pos = start + 1
            continue
        for key in key_tuple:
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                found.add(val.strip())
        pos = end
    return found


def _first_jsonl_type(path: Path) -> str:
    first = _first_jsonl_record(path)
    return _str_field(first, "type") if first is not None else ""


def _detect_harness(logs_dir: Path, trajectory: JsonObj) -> str:
    name = _str_field(_nested_dict(trajectory, "agent"), "name").lower()
    for token, harness in (
        ("claude", _HARNESS_CLAUDE),
        ("codex", _HARNESS_CODEX),
        ("antigravity", _HARNESS_ANTIGRAVITY),
    ):
        if token in name:
            return harness
    if _iter_claude_subagent_logs(logs_dir):
        return _HARNESS_CLAUDE
    if any(
            _first_jsonl_type(path) == _CODEX_SESSION_META
            for path in _iter_jsonl(logs_dir / _SESSIONS_PATH, "*.jsonl")):
        return _HARNESS_CODEX
    return _HARNESS_UNKNOWN


def _resolve_trial_bounds(
        steps: Sequence[JsonObj],
        calls: Sequence[_SubagentCall],
        extra_endpoints: Iterable[float] = (),
) -> Span | None:
    endpoints = [
        ts for step in steps
        if (ts := _parse_iso_timestamp(step.get("timestamp"))) is not None
    ]
    endpoints.extend(extra_endpoints)
    endpoints.extend(ts for call in calls for ts in (call.start_s, call.end_s)
                     if ts is not None)
    if (len(endpoints) >= 2
            and (high := max(endpoints)) > (low := min(endpoints))):
        return (low, high)
    return None


def _unmatched_trajectory_calls(
    steps: Sequence[JsonObj],
    match_tool: Callable[[str], bool],
    arg_key: str,
    already_seen: Callable[[str, JsonObj, bool], bool],
    is_rejected: Callable[[JsonObj], bool] | None = None,
) -> list[_SubagentCall]:
    """Collects errored or unstarted trajectory tool calls with no session file."""
    observations_by_call_id: dict[str, JsonObj] = {}
    for step in steps:
        observation_results = _nested_dict(step, "observation").get("results")
        if not isinstance(observation_results, list):
            continue
        for entry in observation_results:
            if (isinstance(entry, Mapping)
                    and (source_id := _str_field(entry, "source_call_id"))):
                observations_by_call_id[source_id] = entry

    calls: list[_SubagentCall] = []
    for step in steps:
        raw_calls = step.get("tool_calls")
        if not isinstance(raw_calls, list) or not raw_calls:
            continue
        details = _nested_dict(step, "extra", "tool_call_details")

        for tool_call in raw_calls:
            if not isinstance(tool_call, Mapping) or not match_tool(
                    _str_field(tool_call, "function_name")):
                continue
            if not (agent := _strip_agent_prefix(
                    _nested_dict(tool_call, "arguments").get(arg_key))):
                continue
            call_id = _str_field(tool_call, "tool_call_id")
            observation = observations_by_call_id.get(call_id) or {}
            observation_extra = _nested_dict(observation, "extra")
            detail = _nested_dict(details, call_id)
            errored = (
                observation_extra.get("tool_result_is_error") is True or any(
                    _str_field(node, "status").upper() in _FAILED_STATUSES
                    for node in (observation_extra, detail))
                or (is_rejected is not None and is_rejected(observation)))
            if already_seen(call_id, observation, errored):
                continue
            calls.append(
                _SubagentCall(
                    agent=agent,
                    status=_STATUS_ERRORED if errored else _STATUS_INCOMPLETE,
                ))
    return calls


# --- Per-harness direct log readers ----------------------------------------


def _collect_claude_calls(
        logs_dir: Path,
        steps: Sequence[JsonObj]) -> tuple[list[_SubagentCall], bool]:
    calls: list[_SubagentCall] = []
    seen_tool_ids: set[str] = set()
    seen_agent_ids: set[str] = set()

    for path in _iter_claude_subagent_logs(logs_dir):
        meta = _read_json(path.with_name(f"{path.stem}.meta.json"))
        if not (agent := _strip_agent_prefix(meta.get("agentType"))):
            continue
        if tool_use_id := _str_field(meta, "toolUseId"):
            seen_tool_ids.add(tool_use_id)
        if stem_id := path.stem.removeprefix("agent-").strip():
            seen_agent_ids.add(stem_id)

        timestamps: list[float] = []
        message_has_tool_use: dict[str, bool] = {}
        message_has_output: dict[str, bool] = {}
        counted_tool_call_ids: set[str] = set()
        inferred_finished = False
        for idx, record in enumerate(_iter_jsonl_records(path), start=1):
            if record_agent_id := _str_field(record, "agentId"):
                seen_agent_ids.add(record_agent_id)
            if (ts :=
                    _parse_iso_timestamp(record.get("timestamp"))) is not None:
                timestamps.append(ts)
            rec_type = record.get("type")
            if rec_type == "user":
                inferred_finished = False
                continue
            if rec_type != "assistant":
                continue
            message = record.get("message")
            if not isinstance(message, Mapping):
                continue
            # Merge streamed chunks by message id; thinking-only or trailing tool_use is unfinished.
            key = _str_field(message, "id") or f"__line_{idx}"
            content = message.get("content")
            has_tool_use = False
            has_output = False
            for block_idx, block in enumerate(
                    content if isinstance(content, list) else ()):
                if not isinstance(block, Mapping):
                    continue
                block_type = _str_field(block, "type")
                if block_type == "tool_use":
                    has_tool_use = True
                    counted_tool_call_ids.add(
                        _str_field(block, "id") or f"__line_{idx}_{block_idx}")
                elif block_type and block_type not in ("thinking",
                                                       "redacted_thinking"):
                    has_output = True
            message_has_tool_use[key] = (message_has_tool_use.get(key, False)
                                         or has_tool_use)
            message_has_output[key] = (message_has_output.get(key, False)
                                       or has_output)
            inferred_finished = (message_has_output[key]
                                 and not message_has_tool_use[key])

        finished = (meta.get("finished") is True
                    or (meta.get("finished") is None and inferred_finished))
        has_span = len(timestamps) >= 2
        calls.append(
            _SubagentCall(
                agent=agent,
                status=_STATUS_COMPLETED if finished else _STATUS_INCOMPLETE,
                start_s=min(timestamps) if has_span else None,
                end_s=max(timestamps) if has_span else None,
                # One turn per unique assistant message id.
                turns=len(message_has_tool_use),
                tool_calls=len(counted_tool_call_ids),
            ))

    def _claude_seen(call_id: str, observation: JsonObj,
                     _errored: bool) -> bool:
        if call_id and call_id in seen_tool_ids:
            return True
        return any(
            match.group("agent_id") in seen_agent_ids
            for match in _CLAUDE_AGENT_ID_RE.finditer(
                _extract_text(observation.get("content"))))

    used_sessions = bool(calls)
    calls.extend(
        _unmatched_trajectory_calls(
            steps, lambda tool_name: tool_name in _CLAUDE_TOOLS,
            "subagent_type", _claude_seen))
    return calls, used_sessions


def _collect_codex_calls(
        logs_dir: Path,
        steps: Sequence[JsonObj]) -> tuple[list[_SubagentCall], bool]:
    calls: list[_SubagentCall] = []
    seen_ids: set[str] = set()
    seen_path_counts: Counter[str] = Counter()

    for path in _iter_jsonl(logs_dir / _SESSIONS_PATH, "*.jsonl"):
        # Peek line 1 so root rollouts are skipped without reading the file.
        header = _first_jsonl_record(path)
        if header is None or header.get("type") != _CODEX_SESSION_META:
            continue
        meta = _nested_dict(header, "payload")
        spawn_meta = _nested_dict(meta, "source", "subagent", "thread_spawn")
        agent_id = _str_field(meta, "id")
        parent_id = (_str_field(meta, "parent_thread_id")
                     or _str_field(spawn_meta, "parent_thread_id"))
        agent = _strip_agent_prefix(
            meta.get("agent_role") or spawn_meta.get("agent_role"))
        # Skip root rollouts (no parent_thread_id) and anonymous helper threads.
        if not agent_id or not parent_id or not agent:
            continue
        seen_ids.add(agent_id)
        agent_path = (_str_field(meta, "agent_path")
                      or _str_field(spawn_meta, "agent_path"))
        if agent_path:
            seen_path_counts[agent_path] += 1

        created_s = _parse_iso_timestamp(
            meta.get("timestamp") or header.get("timestamp"))
        timestamps = [created_s] if created_s is not None else []
        turns = 0
        tool_calls = 0
        in_turn = False
        completed = False
        # Skip the session_meta header already parsed above.
        for record in itertools.islice(_iter_jsonl_records(path), 1, None):
            if (ts :=
                    _parse_iso_timestamp(record.get("timestamp"))) is not None:
                timestamps.append(ts)
            payload = _nested_dict(record, "payload")
            payload_type = _str_field(payload, "type")
            if record.get("type") == "response_item":
                role = payload.get("role") if payload_type == "message" else ""
                # A turn runs from reasoning/tool/assistant items until tool output or user input.
                if role == "assistant":
                    completed = True
                elif payload_type in _CODEX_TOOL_CALL_TYPES:
                    tool_calls += 1
                    completed = False
                elif role == "user":
                    in_turn, completed = False, False
                    continue
                elif payload_type.endswith("_output"):
                    in_turn = False
                    continue
                elif payload_type == "reasoning":
                    completed = False
                else:
                    continue
                if not in_turn:
                    turns += 1
                    in_turn = True
            elif payload_type == "task_complete":
                completed = True

        has_span = len(timestamps) >= 2
        calls.append(
            _SubagentCall(
                agent=agent,
                status=_STATUS_COMPLETED if completed else _STATUS_INCOMPLETE,
                start_s=min(timestamps) if has_span else None,
                end_s=max(timestamps) if has_span else None,
                turns=turns,
                tool_calls=tool_calls,
            ))

    def _codex_seen(_call_id: str, observation: JsonObj,
                    errored: bool) -> bool:
        tokens = _extract_json_field_values(
            _extract_text(observation.get("content")),
            _CODEX_OBSERVATION_ID_KEYS,
        )
        if tokens & seen_ids:
            return True
        if errored:
            return False
        for token in tokens:
            if seen_path_counts[token] > 0:
                seen_path_counts[token] -= 1
                return True
        return False

    def _codex_rejected(observation: JsonObj) -> bool:
        # Codex observations omit tool_result_is_error; a non-empty reply with
        # no spawn-id JSON (e.g. PreToolUse block) is a synchronous rejection.
        body = _extract_text(observation.get("content")).strip()
        return (not _extract_json_field_values(
            body, _CODEX_OBSERVATION_ID_KEYS) if body else False)

    used_sessions = bool(calls)
    calls.extend(
        _unmatched_trajectory_calls(
            steps,
            lambda tool_name: tool_name.endswith(_CODEX_TOOL_SUFFIX),
            "agent_type",
            _codex_seen,
            is_rejected=_codex_rejected,
        ))
    return calls, used_sessions


@dataclass
class _PendingAntigravityTurn:
    """In-flight Antigravity planner turn awaiting positional tool responses."""

    depth: int | None
    caller_agent: str
    start_ts: float | None
    limit: int
    subagent_calls: list[tuple[int, list[tuple[int, str]]]]
    responses: list[tuple[str, bool, list[str]]] = field(default_factory=list)


class _DispatchedAntigravityCall(NamedTuple):
    agent: str
    depth: int | None
    start_ts: float | None
    conversation_id: str
    errored: bool


def _extract_antigravity_dispatches(
        record: JsonObj
) -> tuple[int, list[tuple[int, list[tuple[int, str]]]]]:
    raw_tool_calls = record.get("tool_calls")
    if not isinstance(raw_tool_calls, list):
        return 0, []
    subagent_calls: list[tuple[int, list[tuple[int, str]]]] = []
    for call_index, tool_call in enumerate(raw_tool_calls):
        if (not isinstance(tool_call, Mapping)
                or tool_call.get("name") != _ANTIGRAVITY_TOOL):
            continue
        args = _nested_dict(tool_call, "args")
        subagents = args.get("Subagents")
        # Keep batch indices so conversationIds stay aligned when skipping blanks.
        raw_slots = ([(slot_idx, sub.get("TypeName"))
                      for slot_idx, sub in enumerate(subagents)
                      if isinstance(sub, Mapping)]
                     if isinstance(subagents, list) and subagents else
                     [(0, args.get("TypeName"))])
        entries = [(slot_idx, name) for slot_idx, raw in raw_slots
                   if (name := _strip_agent_prefix(raw))]
        if entries:
            subagent_calls.append((call_index, entries))
    return len(raw_tool_calls), subagent_calls


def _flush_antigravity_turn(
    turn: _PendingAntigravityTurn,
    dispatched: list[_DispatchedAntigravityCall],
) -> None:
    for call_index, entries in turn.subagent_calls:
        status, has_error, conversation_ids = (
            turn.responses[call_index] if call_index < len(turn.responses) else
            ("", False, []))
        if not conversation_ids and (status in _FAILED_STATUSES or has_error):
            dispatched.extend(
                _DispatchedAntigravityCall(agent=agent,
                                           depth=turn.depth,
                                           start_ts=turn.start_ts,
                                           conversation_id="",
                                           errored=True)
                for _, agent in entries)
            continue
        for slot_idx, agent in entries:
            conversation_id = (conversation_ids[slot_idx]
                               if slot_idx < len(conversation_ids) else "")
            dispatched.append(
                _DispatchedAntigravityCall(agent=agent,
                                           depth=turn.depth,
                                           start_ts=turn.start_ts,
                                           conversation_id=conversation_id,
                                           errored=False))


def _collect_antigravity_streaming(
    ag_path: Path,
) -> tuple[list[_SubagentCall], dict[str, tuple[int, int]], list[float]]:
    """Streams antigravity-cli.trajectory.jsonl in 2 lightweight passes."""
    # Pass 1: index replies, depth >= 1 turn/tool counts, child timestamps, and trial bounds.
    reply_times_by_sender: dict[tuple[str, int | None], list[float]] = {}
    child_timestamps: dict[tuple[str, int], list[float]] = {}
    turns: Counter[str] = Counter()
    tool_calls: Counter[str] = Counter()
    min_ts: float | None = None
    max_ts: float | None = None
    ts_count = 0

    for record in _iter_jsonl_records(ag_path):
        rec_type = _str_field(record, "type").upper()
        depth = _int_field(record, "depth")
        created_ts = _parse_iso_timestamp(record.get("created_at"))
        if created_ts is not None:
            ts_count += 1
            min_ts = created_ts if min_ts is None else min(min_ts, created_ts)
            max_ts = created_ts if max_ts is None else max(max_ts, created_ts)

        if rec_type in _ANTIGRAVITY_MESSAGE_TYPES:
            # Index [Message] replies only from SYSTEM_MESSAGE / USER_INPUT so
            # tool outputs cannot spoof subagent completions.
            for match in _ANTIGRAVITY_MESSAGE_RE.finditer(
                    _extract_text(record.get("content"))):
                sender = match.group("sender").strip()
                resolved = (_parse_iso_timestamp(match.group("timestamp"))
                            or created_ts)
                if sender and resolved is not None:
                    reply_times_by_sender.setdefault((sender, depth),
                                                     []).append(resolved)

        if depth is not None and depth >= 1 and (agent := _strip_agent_prefix(
                record.get("agent"))):
            if created_ts is not None:
                child_timestamps.setdefault((agent, depth),
                                            []).append(created_ts)
            if rec_type == _ANTIGRAVITY_PLANNER_RESPONSE:
                turns[agent] += 1
                raw_calls = record.get("tool_calls")
                if isinstance(raw_calls, list):
                    tool_calls[agent] += sum(1 for tc in raw_calls
                                             if isinstance(tc, Mapping))

    # Pass 2: match invoke_subagent turns to their positional same-depth responses.
    active_turns: list[_PendingAntigravityTurn] = []
    dispatched: list[_DispatchedAntigravityCall] = []
    for record in _iter_jsonl_records(ag_path):
        rec_type = _str_field(record, "type").upper()
        depth = _int_field(record, "depth")
        rec_agent = _str_field(record, "agent")

        still_active: list[_PendingAntigravityTurn] = []
        for turn in active_turns:
            same_caller = (turn.depth == depth
                           and (not turn.caller_agent or not rec_agent
                                or turn.caller_agent == rec_agent))
            if not same_caller:
                still_active.append(turn)
                continue
            if rec_type == _ANTIGRAVITY_PLANNER_RESPONSE:
                _flush_antigravity_turn(turn, dispatched)
                continue
            if rec_type not in _ANTIGRAVITY_NON_RESULT_TYPES:
                body = _extract_text(record.get("content"))
                cids = [
                    match.group("conversation_id").strip()
                    for match in _ANTIGRAVITY_CONVERSATION_ID_RE.finditer(body)
                    if match.group("conversation_id").strip()
                ]
                turn.responses.append((
                    _str_field(record, "status").upper(),
                    _has_error_payload(record.get("error")),
                    cids,
                ))
                if len(turn.responses) >= turn.limit:
                    _flush_antigravity_turn(turn, dispatched)
                    continue
            still_active.append(turn)
        active_turns = still_active

        if rec_type == _ANTIGRAVITY_PLANNER_RESPONSE:
            limit, subagent_calls = _extract_antigravity_dispatches(record)
            if subagent_calls:
                active_turns.append(
                    _PendingAntigravityTurn(
                        depth=depth,
                        caller_agent=rec_agent,
                        start_ts=_parse_iso_timestamp(
                            record.get("created_at")),
                        limit=limit,
                        subagent_calls=subagent_calls,
                    ))

    for turn in active_turns:
        _flush_antigravity_turn(turn, dispatched)

    # Sort dispatch start times per (agent, depth) to bound incomplete child-step fallback.
    starts_by_agent: dict[tuple[str, int | None], list[float]] = {}
    for call in dispatched:
        if not call.errored and call.start_ts is not None:
            starts_by_agent.setdefault((call.agent, call.depth),
                                       []).append(call.start_ts)
    for starts in starts_by_agent.values():
        starts.sort()

    calls: list[_SubagentCall] = []
    for call in dispatched:
        if call.errored:
            calls.append(
                _SubagentCall(agent=call.agent, status=_STATUS_ERRORED))
            continue
        # Allow 1s slack for whole-second reply timestamps vs sub-second starts.
        reply_times = [
            ts for ts in reply_times_by_sender.get((call.conversation_id,
                                                    call.depth), ())
            if call.start_ts is None or ts >= call.start_ts - 1.0
        ] if call.conversation_id else []
        if reply_times:
            start_s, end_s = ((call.start_ts,
                               max(call.start_ts, max(reply_times)))
                              if call.start_ts is not None else (None, None))
            calls.append(
                _SubagentCall(agent=call.agent,
                              status=_STATUS_COMPLETED,
                              start_s=start_s,
                              end_s=end_s))
            continue

        # Recover incomplete span from bounded depth+1 records matching this agent.
        start_s, end_s = None, None
        if call.start_ts is not None and call.depth is not None:
            next_start = next(
                (ts for ts in starts_by_agent.get((call.agent, call.depth), ())
                 if ts > call.start_ts), None)
            child_end = max(
                (ts for ts in child_timestamps.get((call.agent,
                                                    call.depth + 1), ())
                 if ts >= call.start_ts and (
                     next_start is None or ts < next_start)),
                default=None,
            )
            if child_end is not None:
                start_s, end_s = call.start_ts, child_end
        calls.append(
            _SubagentCall(agent=call.agent,
                          status=_STATUS_INCOMPLETE,
                          start_s=start_s,
                          end_s=end_s))

    turn_counts = {agent: (turns[agent], tool_calls[agent]) for agent in turns}
    endpoints = ([min_ts, max_ts] if ts_count >= 2 and min_ts is not None
                 and max_ts is not None else [])
    return calls, turn_counts, endpoints


# --- Aggregation & entrypoint ----------------------------------------------


def _status_counts(calls: Sequence[_SubagentCall]) -> dict[str, int]:
    return {
        "invocation_count":
        len(calls),
        "completed_count":
        sum(1 for call in calls if call.status == _STATUS_COMPLETED),
        "error_count":
        sum(1 for call in calls if call.status == _STATUS_ERRORED),
        "incomplete_count":
        sum(1 for call in calls if call.status == _STATUS_INCOMPLETE),
    }


def _merged_wall_time(spans: Sequence[Span]) -> float:
    return round(sum((end - start for start, end in _merge_spans(spans)), 0.0),
                 3)


def _build_summary(
    source: str = _SOURCE_UNAVAILABLE,
    harness: str = _HARNESS_UNKNOWN,
    trial_wall_clock_s: float = 0.0,
    calls: Sequence[_SubagentCall] = (),
    total_exec_s: float = 0.0,
    total_wall_s: float = 0.0,
    by_agent: dict[str, Any] | None = None,
) -> dict[str, Any]:
    agents = by_agent or {}
    return {
        "source": source,
        "harness": harness,
        "trial_wall_clock_s": round(trial_wall_clock_s, 3),
        "totals": {
            **_status_counts(calls),
            "total_turns":
            sum(entry["turns"] for entry in agents.values()),
            "total_tool_calls":
            sum(entry["tool_calls"] for entry in agents.values()),
            "total_execution_time_s":
            round(total_exec_s, 3),
            "total_subagent_wall_time_s":
            round(total_wall_s, 3),
            "delegation_time_share":
            (round(total_wall_s / trial_wall_clock_s, 4)
             if trial_wall_clock_s > 0.0 else 0.0),
        },
        "by_agent": agents,
    }


def summarize_logs_dir(logs_dir: Path) -> dict[str, Any]:
    """Collects per-subagent counts, turns, tool calls, and timings."""
    ag_path = logs_dir / _ANTIGRAVITY_RAW_PATH
    used_sessions = False
    antigravity_turns: dict[str, tuple[int, int]] = {}
    extra_endpoints: list[float] = []
    steps: list[dict[str, Any]] = []

    # Check Antigravity's raw log first to avoid loading trajectory.json into RAM.
    if _first_jsonl_record(ag_path) is not None:
        harness = _HARNESS_ANTIGRAVITY
        calls, antigravity_turns, extra_endpoints = (
            _collect_antigravity_streaming(ag_path))
    else:
        trajectory = _read_json(logs_dir / _TRAJECTORY_PATH)
        raw_steps = trajectory.get("steps")
        steps = ([step for step in raw_steps if isinstance(step, dict)]
                 if isinstance(raw_steps, list) else [])
        harness = _detect_harness(logs_dir, trajectory)
        if harness in (_HARNESS_UNKNOWN, _HARNESS_ANTIGRAVITY):
            wall_bounds = _resolve_trial_bounds(steps, ())
            trial_wall_s = (round(wall_bounds[1] - wall_bounds[0], 3)
                            if wall_bounds is not None else 0.0)
            return _build_summary(source=_SOURCE_UNAVAILABLE,
                                  harness=harness,
                                  trial_wall_clock_s=trial_wall_s)
        if harness == _HARNESS_CLAUDE:
            calls, used_sessions = _collect_claude_calls(logs_dir, steps)
        else:
            calls, used_sessions = _collect_codex_calls(logs_dir, steps)

    wall_bounds = _resolve_trial_bounds(steps, calls, extra_endpoints)
    if wall_bounds is not None:
        trial_start_s, trial_end_s = wall_bounds
        trial_wall_s = round(trial_end_s - trial_start_s, 3)
    else:
        trial_wall_s = 0.0

    calls_by_agent: dict[str, list[_SubagentCall]] = {}
    for call in calls:
        calls_by_agent.setdefault(call.agent, []).append(call)

    by_agent: dict[str, Any] = {}
    all_spans: list[Span] = []
    harness_timing = _HARNESS_TIMING_SOURCE[harness]
    for agent in sorted(calls_by_agent):
        agent_calls = calls_by_agent[agent]
        spans = [(call.start_s, call.end_s) for call in agent_calls
                 if (call.start_s is not None and call.end_s is not None
                     and call.end_s >= call.start_s)]
        all_spans.extend(spans)
        durations = [end - start for start, end in spans]
        exec_s = round(sum(durations, 0.0), 3)
        wall_s = _merged_wall_time(spans)
        extra_turns, extra_tool_calls = antigravity_turns.get(agent, (0, 0))
        by_agent[agent] = {
            **_status_counts(agent_calls),
            "turns":
            sum(call.turns for call in agent_calls) + extra_turns,
            "tool_calls":
            sum(call.tool_calls for call in agent_calls) + extra_tool_calls,
            "execution_time_s":
            exec_s,
            "wall_time_s":
            wall_s,
            "avg_duration_s":
            (round(exec_s / len(durations), 3) if durations else 0.0),
            "max_duration_s":
            round(max(durations), 3) if durations else 0.0,
            "time_share":
            (round(wall_s / trial_wall_s, 4) if trial_wall_s > 0.0 else 0.0),
            "timing_source":
            harness_timing if spans else _SOURCE_UNAVAILABLE,
        }

    total_exec_s = sum(
        (entry["execution_time_s"] for entry in by_agent.values()), 0.0)
    total_wall_s = _merged_wall_time(all_spans)
    return _build_summary(
        source=_SOURCE_SESSIONS if used_sessions else _SOURCE_TRAJECTORY,
        harness=harness,
        trial_wall_clock_s=trial_wall_s,
        calls=calls,
        total_exec_s=total_exec_s,
        total_wall_s=total_wall_s,
        by_agent=by_agent,
    )


@criterion(description=(
    "Diagnostic per-subagent invocation count and execution time metrics "
    "extracted from trial logs"))
def subagent_stats(workspace: Path) -> float:
    """Writes verifier/subagent_stats.json and returns 1.0 (diagnostic only)."""
    del workspace
    logs_dir = Path(os.environ.get("LOGS_DIR") or "/logs")
    try:
        summary = summarize_logs_dir(logs_dir)
    except Exception as exc:  # pylint: disable=broad-except
        print(f"subagent_stats: unexpected error: {exc}", file=sys.stderr)
        summary = _build_summary()

    output_path = logs_dir / _SUMMARY_PATH
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2) + "\n",
                               encoding="utf-8")
    except OSError as exc:
        print(f"subagent_stats: could not write {output_path}: {exc}",
              file=sys.stderr)

    totals = summary["totals"]
    print(f"subagent_stats: source={summary['source']} "
          f"harness={summary['harness']} "
          f"invocations={totals['invocation_count']} "
          f"(completed={totals['completed_count']}, "
          f"errored={totals['error_count']}, "
          f"incomplete={totals['incomplete_count']}) "
          f"exec={totals['total_execution_time_s']:.1f}s "
          f"wall={totals['total_subagent_wall_time_s']:.1f}s "
          f"({totals['delegation_time_share'] * 100:.1f}%)")
    return 1.0
