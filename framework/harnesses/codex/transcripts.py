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
"""Codex: how a session's transcripts are exported.

The root rollout is found by session id under `$CODEX_HOME/sessions`, and
subagent rollouts by the parent thread in their `session_meta` header. The cut
is the first expanded `<skill>` block or read of the entrypoint's skill
document; the session and turn headers before it are kept. Ships with the
runtime.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
from typing import Any, Iterable

from framework import utils
from framework.harnesses import base
from framework.trajectory import resolvers

Path = pathlib.Path


def _sessions_dir() -> Path:
    """Sessions directory under $CODEX_HOME, defaulting to ~/.codex/sessions."""
    config = os.environ.get("CODEX_HOME")
    return Path(config or Path.home() / ".codex") / "sessions"


def _root_transcript(session_id: str) -> Path | None:
    """Locate the rollout for `session_id` under the sessions tree."""
    sessions = _sessions_dir()
    if not sessions.is_dir():
        return None
    matches = sorted(p for p in sessions.rglob(f"*{session_id}.jsonl")
                     if p.name == f"{session_id}.jsonl"
                     or p.name.endswith(f"-{session_id}.jsonl"))
    return matches[-1] if matches else None


_SKILL_NAME = re.compile(r"<skill>\s*<name>\s*([^<\s]+)\s*</name>")


def _slash_command(payload: dict[str, Any], entrypoint: str) -> bool:
    """Whether a user message carries an expanded `<skill>` for `entrypoint`."""
    text = resolvers.content_text(payload.get("content"),
                                  ("input_text", "text"))
    return entrypoint in _SKILL_NAME.findall(text)


def _cut(records: list[dict[str, Any]], entrypoint: str) -> resolvers.Cut:
    """Find the first activation of `entrypoint` in a Codex rollout.

    The first activation wins: agents re-read the skill mid-session, and
    cutting there would drop the work before it.
    """
    needle = f"skills/{entrypoint}/SKILL.md"
    cut_index = -1
    basis = "none"
    for index, record in enumerate(records):
        if record.get("type") != "response_item":
            continue
        payload = record.get("payload") or {}
        if not isinstance(payload, dict):
            continue
        ptype = payload.get("type")
        if ptype == "message" and payload.get("role") == "user":
            if _slash_command(payload, entrypoint):
                cut_index, basis = index, "slash-command"
        elif ptype in ("function_call", "custom_tool_call"):
            call_text = str(
                payload.get("arguments") or payload.get("input") or "")
            if needle in call_text:
                cut_index, basis = index, "skill-file-read"
        if cut_index >= 0:
            break
    if cut_index < 0:
        return resolvers.Cut(detected=False, basis="none")
    meta_idx = next((i for i in range(cut_index)
                     if records[i].get("type") == "session_meta"), None)
    turn_idx = next((i for i in range(cut_index - 1, -1, -1)
                     if records[i].get("type") == "turn_context"), None)
    headers = tuple(sorted(i for i in (meta_idx, turn_idx) if i is not None))
    return resolvers.Cut(detected=True,
                         basis=basis,
                         key=cut_index,
                         header_indices=headers)


def _date_parts(sessions_dir: Path, directory: Path) -> tuple[int, ...] | None:
    """Leading numeric `(YYYY[, MM[, DD]])` parts under `sessions_dir`.

    None when `directory` is not a date directory under `sessions_dir`.
    """
    try:
        parts = directory.relative_to(sessions_dir).parts
    except ValueError:
        return None
    if not (1 <= len(parts) <= 3 and all(p.isdigit() for p in parts)):
        return None
    return tuple(int(p) for p in parts)


def _rollout_paths(sessions_dir: Path,
                   root_path: Path | None = None) -> Iterable[Path]:
    """Yield `.jsonl` rollouts under `sessions_dir`.

    Date directories before `root_path`'s are skipped.
    """
    min_date = (_date_parts(sessions_dir, root_path.parent)
                if root_path is not None else None)
    if min_date is not None and len(min_date) != 3:
        min_date = None
    for dirpath, dirs, files in os.walk(sessions_dir):
        current = Path(dirpath)
        if min_date is not None:
            dirs[:] = sorted(
                d for d in dirs
                if (dp := _date_parts(sessions_dir, current /
                                      d)) is None or dp >= min_date[:len(dp)])
        else:
            dirs.sort()
        for name in sorted(files):
            if name.endswith(".jsonl"):
                yield current / name


def _collect_agents(
    sessions_dir: Path,
    root_id: str,
    root_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Scan rollout headers for subagent threads belonging to `root_id`."""
    agents: dict[str, dict[str, Any]] = {}
    if not sessions_dir.is_dir():
        return agents
    for path in _rollout_paths(sessions_dir, root_path):
        if path == root_path:
            continue
        try:
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                first_line = f.readline().strip()
        except OSError:
            continue
        if not first_line:
            continue
        try:
            first = json.loads(first_line)
        except ValueError:
            continue
        if not isinstance(first, dict) or first.get("type") != "session_meta":
            continue
        meta = first.get("payload")
        if not isinstance(meta, dict):
            continue
        agent_id = str(meta.get("id") or "")
        parent_id = str(meta.get("parent_thread_id") or "")
        if not agent_id or not parent_id or agent_id == root_id:
            continue
        meta_session = str(meta.get("session_id") or "")
        if meta_session and meta_session != root_id:
            continue
        agents[agent_id] = {"meta": meta, "path": path}
    return agents


def _is_spawn_call(payload: dict[str, Any]) -> bool:
    """Whether a Codex tool-call payload invokes a subagent spawn tool.

    MultiAgentV1 uses `spawn_agent` / `multi_agent_v1__spawn_agent`;
    MultiAgentV2 flattens the `collaboration` namespace into
    `collaborationspawn_agent`. Code Mode / JS REPL invokes them via `exec` or
    `js_repl` custom tool calls.
    """
    name = str(payload.get("name") or "")
    if name.endswith("spawn_agent"):
        return True
    # Gate on exec/js_repl so custom_tool_calls like apply_patch are ignored.
    if payload.get("type") == "custom_tool_call" and name in ("exec",
                                                              "js_repl"):
        call_text = str(payload.get("input") or payload.get("arguments") or "")
        return "spawn_agent" in call_text
    return False


def _parent_outputs(
        records: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    """`(call_index, output_obj)` for each spawn tool output in `records`."""
    call_by_id: dict[str, int] = {}
    outputs: list[tuple[int, dict[str, Any]]] = []
    for index, record in enumerate(records):
        if record.get("type") != "response_item":
            continue
        payload = record.get("payload") or {}
        if not isinstance(payload, dict):
            continue
        ptype = payload.get("type")
        call_id = str(payload.get("call_id") or "")
        # Track only spawn calls so shell/read outputs cannot spoof a spawn.
        if (ptype in ("function_call", "custom_tool_call") and call_id
                and _is_spawn_call(payload)):
            call_by_id[call_id] = index
        elif (ptype in ("function_call_output", "custom_tool_call_output")
              and call_id in call_by_id):
            # Code Mode exec outputs arrive as [{"type": "input_text", ...}].
            text = resolvers.content_text(payload.get("output"),
                                          ("input_text", "text"))
            for obj in utils.extract_all_json_objects(text):
                outputs.append((call_by_id[call_id], obj))
    return outputs


def _creation_key(
        item: tuple[str, dict[str, Any]]) -> tuple[bool, float, str, str]:
    """Creation-order sort key for pairing repeated V2 `agent_path` spawns."""
    agent_id, entry = item
    # Parse ISO timestamps so "15:00:00Z" sorts before "15:00:00.500Z".
    parsed = utils.parse_iso_utc(entry["meta"].get("timestamp"))
    return (
        parsed is None,
        parsed.timestamp() if parsed is not None else 0.0,
        entry["path"].name,
        agent_id,
    )


def _child_orders(
    records: list[dict[str, Any]],
    children: list[tuple[str, dict[str, Any]]],
) -> dict[str, int]:
    """Map `child_agent_id -> spawn_call_index` for one parent thread."""
    orders: dict[str, int] = {}
    path_spawns: dict[str, list[int]] = {}
    for order, obj in _parent_outputs(records):
        # MultiAgentV1: output carries the child's unique UUID directly.
        obj_id = str(obj.get("agent_id") or "").strip()
        if obj_id:
            orders.setdefault(obj_id, order)
            continue
        # MultiAgentV2: output carries only task_name (e.g. "/root/diag"), not
        # the UUID.
        task_path = str(obj.get("task_name") or obj.get("agent_path")
                        or "").strip()
        if task_path:
            path_spawns.setdefault(task_path, []).append(order)

    if not path_spawns:
        return orders

    by_path: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for agent_id, entry in children:
        if agent_id in orders:
            continue
        agent_path = str(entry["meta"].get("agent_path") or "").strip()
        if agent_path in path_spawns:
            by_path.setdefault(agent_path, []).append((agent_id, entry))

    # Pair rollouts sharing an agent_path 1-to-1 with its spawns in time order;
    # resolvers.included_agents then drops pre-cut pairs via
    # `order >= cut_index`.
    for agent_path, group in by_path.items():
        for (agent_id, _), order in zip(sorted(group, key=_creation_key),
                                        path_spawns[agent_path]):
            orders[agent_id] = order
    return orders


def _included_agents(
    agents: dict[str, dict[str, Any]],
    root_records: list[dict[str, Any]],
    cut_index: int,
    root_id: str,
) -> dict[str, tuple[str, int, int]]:
    """Select Codex subagents launched at or after the cut."""
    children_by_parent: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for agent_id, entry in agents.items():
        parent_id = str(entry["meta"].get("parent_thread_id") or "")
        if parent_id:
            children_by_parent.setdefault(parent_id, []).append(
                (agent_id, entry))

    orders_by_parent: dict[str, dict[str, int]] = {
        root_id: _child_orders(root_records,
                               children_by_parent.get(root_id, []))
    }

    def _order(entry: dict[str, Any], parent_id: str,
               parent_order: int | None) -> int | None:
        if str(entry["meta"].get("parent_thread_id") or "") != parent_id:
            return None
        if parent_id not in orders_by_parent:
            orders_by_parent[parent_id] = _child_orders(
                resolvers.read_transcript(agents[parent_id]["path"]),
                children_by_parent.get(parent_id, []),
            )
        agent_id = str(entry["meta"].get("id") or "")
        order = orders_by_parent[parent_id].get(agent_id)
        # Nested subagents inherit parent_order if the parent's output wasn't
        # flushed.
        return parent_order if order is None else order

    return resolvers.included_agents(agents, root_id, cut_index, _order)


class CodexTranscripts(base.HarnessTranscripts):
    """How a Codex session's transcripts are exported."""

    def resolve(self, session_id: str,
                entrypoint: str) -> resolvers.SessionBundle:
        """Resolve root and subagent transcripts for a Codex session."""
        root_path = _root_transcript(session_id)
        if root_path is None:
            raise utils.TpuAgentSuiteError(
                f"no Codex transcript found for session {session_id}")

        records = resolvers.read_transcript(root_path)
        cut = _cut(records, entrypoint)
        cut_index = int(cut.key) if cut.detected else 0

        harness_version = ""
        models: dict[str, Any] = {
            "observed": [],
            "usage": {},
            "source": "none"
        }
        current_model = ""
        for record in records:
            rtype = record.get("type")
            payload = record.get("payload") or {}
            if not isinstance(payload, dict):
                continue
            if rtype == "session_meta" and not harness_version:
                harness_version = str(payload.get("cli_version") or "")
            elif rtype == "turn_context":
                model = str(payload.get("model") or "")
                if model:
                    current_model = model
                    if model not in models["observed"]:
                        models["observed"].append(model)
                        models["source"] = "transcript"
            elif rtype == "event_msg" and payload.get("type") == "token_count":
                total_usage = (payload.get("info")
                               or {}).get("total_token_usage")
                if isinstance(total_usage, dict):
                    key = current_model or "codex"
                    models["usage"][key] = total_usage

        transcripts = [
            resolvers.TranscriptRef(kind="root",
                                    label="root",
                                    agent_id=session_id,
                                    parent_id="",
                                    depth=0,
                                    path=root_path,
                                    order=-1,
                                    bytes=resolvers.file_size(root_path))
        ]

        agents = _collect_agents(_sessions_dir(), session_id, root_path)
        included = _included_agents(agents, records, cut_index, session_id)
        by_launch = sorted(included.items(), key=lambda kv: (kv[1][1], kv[0]))
        for agent_id, (parent_id, order, depth) in by_launch:
            meta = agents[agent_id]["meta"]
            path = agents[agent_id]["path"]
            transcripts.append(
                resolvers.TranscriptRef(kind="subagent",
                                        label=str(
                                            meta.get("agent_role")
                                            or "subagent"),
                                        agent_id=agent_id,
                                        parent_id=parent_id,
                                        depth=depth,
                                        path=path,
                                        order=order,
                                        bytes=resolvers.file_size(path)))

        return resolvers.SessionBundle(harness=self.harness.name,
                                       session_id=session_id,
                                       cut=cut,
                                       transcripts=transcripts,
                                       harness_version=harness_version,
                                       models=models,
                                       missing=[])

    def convert_to_atif(self, session_dir: Path, logs_dir: Path) -> Any:
        """Convert the directory with harbor's Codex converter."""
        from harbor.agents.installed.codex import Codex
        agent = Codex(logs_dir=logs_dir)
        return agent._convert_events_to_trajectory(session_dir)  # noqa: SLF001
