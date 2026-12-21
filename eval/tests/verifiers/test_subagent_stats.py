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
"""Unit tests for eval/verifiers/common/subagent_stats.py."""

from __future__ import annotations

import contextlib
import io
import json
import unittest
from pathlib import Path
from typing import Any

from eval.tests.verifiers import helpers
from eval.verifiers.common import subagent_stats


def _ts(seconds: float) -> str:
    whole = int(seconds)
    ms = round((seconds - whole) * 1000)
    h, rem = divmod(whole, 3600)
    m, s = divmod(rem, 60)
    frac = f".{ms:03d}" if ms else ""
    return f"2026-01-01T{h:02d}:{m:02d}:{s:02d}{frac}Z"


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )


def _call(call_id: str, fn: str, arg_key: str, agent: str) -> dict[str, Any]:
    return {
        "tool_call_id": call_id,
        "function_name": fn,
        "arguments": {
            arg_key: agent
        },
    }


def _obs(call_id: str, content: str = "", **extra: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {"source_call_id": call_id, "content": content}
    if extra:
        entry["extra"] = extra
    return entry


def _step(
    ts_s: float,
    calls: list[dict[str, Any]] | None = None,
    results: list[dict[str, Any]] | None = None,
    *,
    source: str = "agent",
    message: str | None = None,
) -> dict[str, Any]:
    step: dict[str, Any] = {"timestamp": _ts(ts_s), "source": source}
    if calls:
        step["tool_calls"] = calls
    if results:
        step["observation"] = {"results": results}
    if message is not None:
        step["message"] = message
    return step


def _claude_span(start_s: float, end_s: float) -> list[dict[str, Any]]:
    return [
        {
            "timestamp": _ts(start_s),
            "type": "user"
        },
        {
            "timestamp": _ts(end_s),
            "type": "assistant"
        },
    ]


def _claude_msg(ts_s: float,
                msg_id: str,
                block_type: str,
                *,
                block_id: str | None = None) -> dict[str, Any]:
    block: dict[str, Any] = {"type": block_type}
    if block_type == "text":
        block["text"] = "ok"
    if block_id is not None:
        block["id"] = block_id
    return {
        "timestamp": _ts(ts_s),
        "type": "assistant",
        "message": {
            "id": msg_id,
            "content": [block]
        },
    }


def _write_claude_subagent(
    logs: Path,
    agent_id: str,
    agent_type: str | None,
    records: list[dict[str, Any]],
    *,
    tool_use_id: str | None = None,
    finished: bool | None = None,
) -> Path:
    sub_dir = logs / "agent" / "sessions" / "proj" / "s1" / "subagents"
    if agent_type is not None:
        meta: dict[str, Any] = {"agentType": agent_type}
        if tool_use_id is not None:
            meta["toolUseId"] = tool_use_id
        if finished is not None:
            meta["finished"] = finished
        _write_json(sub_dir / f"agent-{agent_id}.meta.json", meta)
    jsonl_path = sub_dir / f"agent-{agent_id}.jsonl"
    _write_jsonl(jsonl_path, records)
    return jsonl_path


def _codex_event(ts_s: float, kind: str) -> dict[str, Any]:
    if kind == "task_complete":
        return {
            "timestamp": _ts(ts_s),
            "type": "event_msg",
            "payload": {
                "type": "task_complete"
            },
        }
    if kind in ("assistant", "user"):
        return {
            "timestamp": _ts(ts_s),
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": kind
            },
        }
    return {
        "timestamp": _ts(ts_s),
        "type": "response_item",
        "payload": {
            "type": kind
        },
    }


def _write_codex_rollout(
    logs: Path,
    filename: str,
    *,
    thread_id: str,
    start_s: float,
    role: str | None = None,
    parent_id: str | None = None,
    nested: bool = False,
    agent_path: str | None = None,
    source: str | None = None,
    events: list[dict[str, Any]] | None = None,
) -> None:
    payload: dict[str, Any] = {"timestamp": _ts(start_s), "id": thread_id}
    if nested:
        spawn = {
            k: v
            for k, v in (
                ("parent_thread_id", parent_id),
                ("agent_role", role),
                ("agent_path", agent_path),
            ) if v
        }
        payload["source"] = {"subagent": {"thread_spawn": spawn}}
    else:
        for k, v in (("parent_thread_id", parent_id), ("agent_role", role),
                     ("source", source)):
            if v:
                payload[k] = v
    header = {
        "timestamp": _ts(start_s),
        "type": "session_meta",
        "payload": payload,
    }
    sess = logs / "agent" / "sessions" / "2026" / "01" / "01"
    _write_jsonl(sess / filename, [header, *(events or [])])


def _agy_invoke(*names: str) -> dict[str, Any]:
    if len(names) == 1:
        return {"name": "invoke_subagent", "args": {"TypeName": names[0]}}
    return {
        "name": "invoke_subagent",
        "args": {
            "Subagents": [{
                "TypeName": n
            } for n in names]
        },
    }


def _agy_turn(
    ts_s: float,
    tool_calls: list[dict[str, Any]],
    *,
    depth: int = 0,
    agent: str = "root",
) -> dict[str, Any]:
    return {
        "type": "PLANNER_RESPONSE",
        "depth": depth,
        "agent": agent,
        "created_at": _ts(ts_s),
        "tool_calls": tool_calls,
    }


def _agy_event(
    ts_s: float,
    rec_type: str,
    content: str | None = None,
    *,
    depth: int = 0,
    agent: str = "root",
    status: str | None = None,
    error: Any = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "type": rec_type,
        "depth": depth,
        "agent": agent,
        "created_at": _ts(ts_s),
    }
    if content is not None:
        rec["content"] = content
    if status is not None:
        rec["status"] = status
    if error is not None:
        rec["error"] = error
    return rec


def _agy_reply(
    ts_s: float,
    sender: str,
    *,
    rec_type: str = "SYSTEM_MESSAGE",
    depth: int = 0,
    msg_ts_s: float | None = None,
    omit_ts: bool = False,
) -> dict[str, Any]:
    if omit_ts:
        body = f"[Message] sender={sender}"
    else:
        ts = _ts(ts_s if msg_ts_s is None else msg_ts_s)
        body = f"[Message] timestamp={ts} sender={sender}"
    return _agy_event(ts_s, rec_type, body, depth=depth)


class SubagentStatsTest(unittest.TestCase):

    def setUp(self) -> None:
        self.harness = self.enterContext(helpers.harness())
        self.logs = self.harness.logs

    def _write_trajectory(self,
                          agent_name: str,
                          steps: list[dict[str, Any]],
                          logs: Path | None = None) -> None:
        target = logs or self.logs
        _write_json(target / "agent" / "trajectory.json", {
            "agent": {
                "name": agent_name
            },
            "steps": steps
        })

    # --- Claude Code -------------------------------------------------------

    def test_claude_sessions_merge_overlap_and_ignore_internal_helpers(
            self) -> None:
        self._write_trajectory("claude-code", [_step(0), _step(120)])
        _write_claude_subagent(self.logs,
                               "a1",
                               "pkg:alpha-agent",
                               _claude_span(10, 50),
                               finished=True)
        _write_claude_subagent(self.logs,
                               "b1",
                               "beta-agent",
                               _claude_span(30, 70),
                               finished=True)
        # Internal helper without agentType must be ignored.
        _write_claude_subagent(self.logs, "acompact-1", None,
                               _claude_span(5, 9))

        summary = subagent_stats.summarize_logs_dir(self.logs)
        self.assertEqual(summary["source"], "trajectory_and_sessions")
        self.assertEqual(summary["harness"], "claude_code")
        self.assertEqual(summary["trial_wall_clock_s"], 120.0)
        totals = summary["totals"]
        self.assertEqual(totals["invocation_count"], 2)
        self.assertEqual(totals["completed_count"], 2)
        self.assertEqual(totals["total_execution_time_s"], 80.0)
        self.assertEqual(totals["total_subagent_wall_time_s"], 60.0)
        self.assertAlmostEqual(totals["delegation_time_share"], 0.5, places=4)
        self.assertEqual(summary["by_agent"]["alpha-agent"]["avg_duration_s"],
                         40.0)

    def test_claude_dedup_and_unmatched_trajectory_dispatches(self) -> None:
        step = _step(
            0,
            calls=[
                _call("c-a", "Agent", "subagent_type", "pkg:alpha-agent"),
                _call("c-b", "Agent", "subagent_type", "beta-agent"),
                _call("c-err", "Agent", "subagent_type", "alpha-agent"),
                _call("c-inc", "Task", "subagent_type", "gamma-agent"),
            ],
            results=[
                _obs("c-a", "ok"),
                _obs("c-b", '[metadata] {"agentId": "b1"}'),
                _obs("c-err", "hook error", tool_result_is_error=True),
            ],
        )
        self._write_trajectory("claude-code", [step, _step(100)])
        _write_claude_subagent(self.logs,
                               "a1",
                               "pkg:alpha-agent",
                               _claude_span(10, 40),
                               tool_use_id="c-a",
                               finished=True)
        # Omits toolUseId -> dedup must match JSON-quoted agentId `b1`.
        _write_claude_subagent(self.logs,
                               "b1",
                               "beta-agent",
                               _claude_span(50, 70),
                               finished=True)

        summary = subagent_stats.summarize_logs_dir(self.logs)
        totals = summary["totals"]
        self.assertEqual(totals["invocation_count"], 4)
        self.assertEqual(totals["completed_count"], 2)
        self.assertEqual(totals["error_count"], 1)
        self.assertEqual(totals["incomplete_count"], 1)
        self.assertEqual(totals["total_subagent_wall_time_s"], 50.0)
        self.assertEqual(summary["by_agent"]["alpha-agent"]["error_count"], 1)
        self.assertEqual(summary["by_agent"]["alpha-agent"]["avg_duration_s"],
                         30.0)
        self.assertEqual(summary["by_agent"]["beta-agent"]["invocation_count"],
                         1)
        self.assertEqual(
            summary["by_agent"]["gamma-agent"]["incomplete_count"], 1)

    def test_claude_completion_inferred_from_streamed_messages(self) -> None:
        self._write_trajectory("claude-code", [_step(0), _step(100)])
        _write_claude_subagent(
            self.logs,
            "done",
            "alpha-agent",
            [
                _claude_msg(10, "m1", "tool_use", block_id="t1"),
                # Duplicate block id under same message must not double-count;
                # a second distinct block id under m1 must count separately.
                _claude_msg(11, "m1", "tool_use", block_id="t1"),
                _claude_msg(12, "m1", "tool_use", block_id="t2"),
                _claude_msg(20, "m2", "text"),
            ],
        )
        _write_claude_subagent(
            self.logs,
            "hung",
            "beta-agent",
            [
                _claude_msg(30, "m1", "text"),
                _claude_msg(40, "m2", "tool_use"),
                # Trailing text chunk on same message id must stay incomplete.
                _claude_msg(45, "m2", "text"),
            ])
        _write_claude_subagent(
            self.logs,
            "explicit-false",
            "gamma-agent",
            [_claude_msg(50, "m1", "text")],
            finished=False,
        )
        _write_claude_subagent(
            self.logs,
            "user-only",
            "delta-agent",
            [{
                "timestamp": _ts(60),
                "type": "user"
            }],
        )
        _write_claude_subagent(
            self.logs,
            "thinking-only",
            "epsilon-agent",
            [_claude_msg(65, "m1", "thinking")],
        )
        _write_claude_subagent(
            self.logs,
            "trailing-user",
            "zeta-agent",
            [
                _claude_msg(70, "m1", "text"),
                {
                    "timestamp": _ts(71),
                    "type": "user"
                },
            ],
        )

        summary = subagent_stats.summarize_logs_dir(self.logs)
        alpha = summary["by_agent"]["alpha-agent"]
        beta = summary["by_agent"]["beta-agent"]
        self.assertEqual(
            (summary["totals"]["total_turns"],
             summary["totals"]["total_tool_calls"]),
            (7, 3),
        )
        self.assertEqual(alpha["completed_count"], 1)
        self.assertEqual((alpha["turns"], alpha["tool_calls"]), (2, 2))
        self.assertEqual(beta["incomplete_count"], 1)
        self.assertEqual(
            summary["by_agent"]["gamma-agent"]["incomplete_count"], 1)
        self.assertEqual(
            summary["by_agent"]["delta-agent"]["incomplete_count"], 1)
        self.assertEqual(
            summary["by_agent"]["epsilon-agent"]["incomplete_count"], 1)
        self.assertEqual(summary["by_agent"]["zeta-agent"]["incomplete_count"],
                         1)

    # --- Codex -------------------------------------------------------------

    def test_codex_nested_rollouts_merge_overlap_and_ignore_root(self) -> None:
        step = _step(
            0,
            calls=[_call("s1", "spawn_agent", "agent_type", "alpha-agent")],
            results=[_obs("s1", '{"agent_id": "thread-d1"}')],
        )
        self._write_trajectory("codex", [step, _step(120)])
        # Root rollout has agent_role set but no parent_thread_id -> ignored.
        _write_codex_rollout(self.logs,
                             "root.jsonl",
                             thread_id="thread-root",
                             start_s=0,
                             role="root-agent",
                             source="exec")
        _write_codex_rollout(
            self.logs,
            "d1.jsonl",
            thread_id="thread-d1",
            start_s=10,
            role="alpha-agent",
            parent_id="thread-root",
            nested=True,
            events=[
                _codex_event(15, "reasoning"),
                _codex_event(16, "function_call"),
                _codex_event(17, "custom_tool_call"),
                _codex_event(25, "custom_tool_call_output"),
                _codex_event(30, "web_search_call"),
                _codex_event(40, "function_call_output"),
                _codex_event(50, "reasoning"),
                _codex_event(55, "function_call_output"),
                _codex_event(69, "assistant"),
                _codex_event(70, "task_complete"),
            ],
        )
        # Depth-2 nested child absent from root trajectory.json.
        _write_codex_rollout(self.logs,
                             "d2.jsonl",
                             thread_id="thread-d2",
                             start_s=20,
                             role="gamma-agent",
                             parent_id="thread-d1",
                             events=[_codex_event(40, "assistant")])

        summary = subagent_stats.summarize_logs_dir(self.logs)
        self.assertEqual(summary["source"], "trajectory_and_sessions")
        self.assertEqual(summary["harness"], "codex")
        totals = summary["totals"]
        alpha = summary["by_agent"]["alpha-agent"]
        self.assertEqual(totals["invocation_count"], 2)
        self.assertEqual(totals["completed_count"], 2)
        self.assertEqual((totals["total_turns"], totals["total_tool_calls"]),
                         (5, 3))
        self.assertEqual(totals["total_execution_time_s"], 80.0)
        self.assertEqual(totals["total_subagent_wall_time_s"], 60.0)
        self.assertNotIn("root-agent", summary["by_agent"])
        self.assertEqual((alpha["turns"], alpha["tool_calls"]), (4, 3))
        self.assertEqual(
            summary["by_agent"]["gamma-agent"]["execution_time_s"], 20.0)

    def test_codex_v2_agent_path_exact_dedup_and_reused_path_errors(
            self) -> None:
        step = _step(
            0,
            calls=[
                # Listed before s-ok so s-err (errored) and s-pre (prefix path)
                # would steal /root/worker_1's count if guards regressed.
                _call("s-err", "multi_agent_v1__spawn_agent", "agent_type",
                      "alpha-agent"),
                _call("s-pre", "collaborationspawn_agent", "agent_type",
                      "beta-agent"),
                _call("s-ok", "collaborationspawn_agent", "agent_type",
                      "alpha-agent"),
                _call("s-inc", "collaborationspawn_agent", "agent_type",
                      "alpha-agent"),
                _call("s-hook", "spawn_agent", "agent_type", "alpha-agent"),
            ],
            results=[
                _obs("s-err",
                     '{"task_name": "/root/worker_1"}',
                     status="FAILED"),
                _obs("s-pre", '{"task_name": "/root/worker_10"}'),
                _obs("s-inc", '{"task_name": "/root/worker_1"}'),
                _obs("s-hook",
                     "Tool call blocked by PreToolUse hook: invalid payload"),
            ],
        )
        # Cross-step observation with padded source_call_id still matches s-ok.
        late_obs = _step(
            5, results=[_obs(" s-ok ", '{"task_name": "/root/worker_1"}')])
        self._write_trajectory("codex", [step, late_obs, _step(60)])
        _write_codex_rollout(self.logs,
                             "v2.jsonl",
                             thread_id="thread-v2",
                             start_s=10,
                             role="alpha-agent",
                             parent_id="thread-root",
                             nested=True,
                             agent_path="/root/worker_1",
                             events=[_codex_event(20, "task_complete")])

        by_agent = subagent_stats.summarize_logs_dir(self.logs)["by_agent"]
        alpha = by_agent["alpha-agent"]
        self.assertEqual(alpha["invocation_count"], 4)
        self.assertEqual(alpha["completed_count"], 1)
        self.assertEqual(alpha["incomplete_count"], 1)
        self.assertEqual(alpha["error_count"], 2)
        self.assertEqual(by_agent["beta-agent"]["incomplete_count"], 1)

    def test_codex_resumed_rollout_hanging_on_tool_call_is_incomplete(
            self) -> None:
        self._write_trajectory("codex", [_step(0), _step(60)])
        _write_codex_rollout(
            self.logs,
            "inc.jsonl",
            thread_id="thread-inc",
            start_s=10,
            role="delta-agent",
            parent_id="thread-root",
            events=[
                _codex_event(14, "assistant"),
                _codex_event(15, "task_complete"),
                _codex_event(20, "function_call"),
            ],
        )

        _write_codex_rollout(
            self.logs,
            "inc-reasoning.jsonl",
            thread_id="thread-inc-r",
            start_s=10,
            role="epsilon-agent",
            parent_id="thread-root",
            events=[
                _codex_event(14, "assistant"),
                _codex_event(20, "reasoning"),
            ],
        )
        _write_codex_rollout(
            self.logs,
            "inc-user.jsonl",
            thread_id="thread-inc-u",
            start_s=10,
            role="zeta-agent",
            parent_id="thread-root",
            events=[
                _codex_event(14, "assistant"),
                _codex_event(20, "user"),
            ],
        )

        by_agent = subagent_stats.summarize_logs_dir(self.logs)["by_agent"]
        delta = by_agent["delta-agent"]
        self.assertEqual(delta["completed_count"], 0)
        self.assertEqual(delta["incomplete_count"], 1)
        self.assertEqual(delta["execution_time_s"], 10.0)
        self.assertEqual(by_agent["epsilon-agent"]["incomplete_count"], 1)
        self.assertEqual(by_agent["zeta-agent"]["incomplete_count"], 1)

    # --- Antigravity -------------------------------------------------------

    def test_antigravity_alignment_batch_slots_and_error_field(self) -> None:
        _write_jsonl(
            self.logs / "agent" / "antigravity-cli.trajectory.jsonl",
            [
                _agy_turn(0, [
                    {
                        "name": "run_command",
                        "args": {}
                    },
                    _agy_invoke("pkg:alpha-agent"),
                    _agy_invoke("beta-agent"),
                    _agy_invoke("beta-agent"),
                    _agy_invoke("beta-agent"),
                    _agy_invoke("", "gamma-agent"),
                ]),
                _agy_event(1, "GENERIC", "x", depth=1, agent="root"),
                _agy_event(1.5, "GENERIC", "y", depth=0, agent="sibling"),
                _agy_event(2, "RUN_COMMAND", "exit 0"),
                _agy_event(3, "GENERIC", '{"conversationId": "c-a"}'),
                _agy_event(4,
                           "GENERIC",
                           error={"message": "denied by pre-tool hook"}),
                _agy_event(4.2, "GENERIC", error="denied by pre-tool hook"),
                _agy_event(4.4, "GENERIC", status="CORTEX_STEP_STATUS_ERROR"),
                _agy_event(
                    5, "GENERIC",
                    '{"conversationId": "c-skip"}\n{"conversationId": "c-g"}'),
                # Depth-1 subagent turns & tool calls.
                _agy_turn(10, [{
                    "name": "a"
                }, {
                    "name": "b"
                }],
                          depth=1,
                          agent="pkg:alpha-agent"),
                _agy_turn(20, [], depth=1, agent="alpha-agent"),
                _agy_turn(25, [{
                    "name": "c"
                }], depth=1, agent="gamma-agent"),
                _agy_reply(30, "c-a"),
                _agy_reply(50, "c-g"),
            ],
        )

        summary = subagent_stats.summarize_logs_dir(self.logs)
        by_agent = summary["by_agent"]
        self.assertEqual(summary["source"], "trajectory")
        self.assertEqual(summary["harness"], "antigravity")
        self.assertEqual(summary["totals"]["invocation_count"], 5)
        self.assertEqual((summary["totals"]["total_turns"],
                          summary["totals"]["total_tool_calls"]), (3, 3))
        self.assertEqual(by_agent["alpha-agent"]["completed_count"], 1)
        self.assertEqual((by_agent["alpha-agent"]["turns"],
                          by_agent["alpha-agent"]["tool_calls"]), (2, 2))
        self.assertEqual(by_agent["beta-agent"]["error_count"], 3)
        self.assertEqual(by_agent["beta-agent"]["turns"], 0)
        self.assertEqual(by_agent["gamma-agent"]["execution_time_s"], 50.0)

    def test_antigravity_reply_depth_max_reply_and_incomplete_span_rules(
            self) -> None:
        _write_jsonl(
            self.logs / "agent" / "antigravity-cli.trajectory.jsonl",
            [
                _agy_turn(10.8, [
                    _agy_invoke("alpha-agent"),
                    _agy_invoke("gamma-agent"),
                    _agy_invoke("delta-agent"),
                ]),
                _agy_event(11, "GENERIC", '{"conversationId": "c-a"}'),
                _agy_event(12, "GENERIC", '{"conversationId": "c-g"}'),
                _agy_event(13, "GENERIC", '{"conversationId": "c-d1"}'),
                # Deeper-depth and pre-dispatch replies ignored -> first delta stays incomplete.
                _agy_reply(25, "c-d1", depth=1),
                _agy_reply(14, "c-d1", msg_ts_s=5),
                # Depth-1 work for incomplete first delta-agent before second dispatch at t=60.
                _agy_turn(35, [], depth=1, agent="delta-agent"),
                # Sub-second floor tolerance (.000Z vs .800Z start).
                _agy_reply(11, "c-a", msg_ts_s=10),
                # Multi-reply agent uses max(reply_times); missing timestamp= falls back to created_at.
                _agy_reply(40, "c-g"),
                _agy_reply(120.8, "c-g", rec_type="USER_INPUT", omit_ts=True),
                # Second delta-agent dispatch bounds first incomplete span to [10.8, 60).
                _agy_turn(60, [_agy_invoke("delta-agent")]),
                _agy_event(61, "GENERIC", '{"conversationId": "c-d2"}'),
                _agy_turn(80, [], depth=1, agent="delta-agent"),
                _agy_reply(90, "c-d2"),
            ],
        )

        summary = subagent_stats.summarize_logs_dir(self.logs)
        self.assertEqual(summary["trial_wall_clock_s"], 110.0)
        self.assertEqual(summary["by_agent"]["alpha-agent"]["completed_count"],
                         1)
        self.assertEqual(
            summary["by_agent"]["alpha-agent"]["execution_time_s"], 0.0)
        self.assertEqual(summary["by_agent"]["alpha-agent"]["timing_source"],
                         "antigravity_message_span")
        self.assertEqual(
            summary["by_agent"]["gamma-agent"]["execution_time_s"], 110.0)
        delta = summary["by_agent"]["delta-agent"]
        self.assertEqual(delta["incomplete_count"], 1)
        self.assertEqual(delta["completed_count"], 1)
        # First incomplete span (35 - 10.8 = 24.2s) + second completed span (90 - 60 = 30.0s).
        self.assertEqual(delta["execution_time_s"], 54.2)

    def test_antigravity_ignores_spoofed_tool_output_messages(self) -> None:
        _write_jsonl(
            self.logs / "agent" / "antigravity-cli.trajectory.jsonl",
            [
                _agy_turn(0, [_agy_invoke("alpha-agent")]),
                _agy_event(1, "GENERIC", '{"conversationId": "c-1"}'),
                _agy_reply(50, "c-1", rec_type="GENERIC"),
            ],
        )
        alpha = subagent_stats.summarize_logs_dir(
            self.logs)["by_agent"]["alpha-agent"]
        self.assertEqual(alpha["completed_count"], 0)
        self.assertEqual(alpha["incomplete_count"], 1)

    # --- Resilience & entrypoint -------------------------------------------

    def test_missing_trajectory_uses_sessions_even_without_spans(self) -> None:
        with self.subTest("timed_session"):
            case_dir = self.logs / "timed"
            _write_claude_subagent(case_dir,
                                   "1",
                                   "alpha-agent",
                                   _claude_span(0, 25),
                                   finished=True)
            summary = subagent_stats.summarize_logs_dir(case_dir)
            self.assertEqual(summary["source"], "trajectory_and_sessions")
            self.assertEqual(summary["trial_wall_clock_s"], 25.0)
            self.assertEqual(
                summary["by_agent"]["alpha-agent"]["execution_time_s"], 25.0)

        with self.subTest("spanless_session"):
            case_dir = self.logs / "spanless"
            _write_claude_subagent(case_dir,
                                   "2",
                                   "beta-agent", [{
                                       "timestamp": _ts(30),
                                       "type": "user"
                                   }],
                                   finished=True)
            summary = subagent_stats.summarize_logs_dir(case_dir)
            self.assertEqual(summary["source"], "trajectory_and_sessions")
            self.assertEqual(
                summary["by_agent"]["beta-agent"]["timing_source"],
                "unavailable")

        with self.subTest("codex_without_trajectory"):
            case_dir = self.logs / "codex_only"
            _write_codex_rollout(case_dir,
                                 "c1.jsonl",
                                 thread_id="thread-1",
                                 start_s=0,
                                 role="alpha-agent",
                                 parent_id="thread-root",
                                 events=[_codex_event(15, "task_complete")])
            summary = subagent_stats.summarize_logs_dir(case_dir)
            self.assertEqual(summary["harness"], "codex")
            self.assertEqual(summary["source"], "trajectory_and_sessions")
            self.assertEqual(
                summary["by_agent"]["alpha-agent"]["execution_time_s"], 15.0)

    def test_live_timeout_preserves_subagent_wall_time(self) -> None:
        step = _step(
            10,
            calls=[_call("s1", "spawn_agent", "agent_type", "alpha-agent")],
            results=[_obs("s1", '{"agent_id": "thread-1"}')],
        )
        self._write_trajectory("codex", [_step(0, source="user"), step])
        _write_codex_rollout(self.logs,
                             "r1.jsonl",
                             thread_id="thread-1",
                             start_s=10,
                             role="alpha-agent",
                             parent_id="thread-root",
                             events=[_codex_event(70, "function_call")])

        summary = subagent_stats.summarize_logs_dir(self.logs)
        self.assertEqual(summary["trial_wall_clock_s"], 70.0)
        self.assertEqual(summary["totals"]["total_subagent_wall_time_s"], 60.0)

    def test_symlinked_claude_session_ignored(self) -> None:
        outside = self.harness.workspace / "outside.jsonl"
        _write_jsonl(outside, _claude_span(0, 60))
        sub_dir = self.logs / "agent" / "sessions" / "p" / "s" / "subagents"
        sub_dir.mkdir(parents=True, exist_ok=True)
        (sub_dir / "agent-sym.jsonl").symlink_to(outside)
        _write_json(sub_dir / "agent-sym.meta.json", {
            "agentType": "alpha-agent",
            "finished": True
        })
        self._write_trajectory("claude-code", [_step(0)])

        self.assertEqual(
            subagent_stats.summarize_logs_dir(
                self.logs)["totals"]["invocation_count"], 0)

    def test_unavailable_and_zero_delegation_sources(self) -> None:
        with self.subTest("empty"):
            summary = subagent_stats.summarize_logs_dir(self.logs / "empty")
            self.assertEqual(summary["source"], "unavailable")
            self.assertEqual(summary["totals"]["invocation_count"], 0)

        with self.subTest("non_codex_session_without_trajectory"):
            case_dir = self.logs / "non_codex"
            _write_jsonl(case_dir / "agent" / "sessions" / "proj" / "r.jsonl",
                         [{
                             "type": "user",
                             "timestamp": _ts(0)
                         }])
            summary = subagent_stats.summarize_logs_dir(case_dir)
            self.assertEqual(summary["harness"], "unknown")
            self.assertEqual(summary["source"], "unavailable")

        with self.subTest("claude_zero_delegations"):
            case_dir = self.logs / "claude_zero"
            self._write_trajectory("claude-code", [_step(0, message="none")],
                                   case_dir)
            summary = subagent_stats.summarize_logs_dir(case_dir)
            self.assertEqual(summary["source"], "trajectory")
            self.assertEqual(summary["by_agent"], {})

        with self.subTest("antigravity_missing_raw_log"):
            case_dir = self.logs / "agy_missing"
            self._write_trajectory("antigravity-cli", [_step(0)], case_dir)
            summary = subagent_stats.summarize_logs_dir(case_dir)
            self.assertEqual(summary["harness"], "antigravity")
            self.assertEqual(summary["source"], "unavailable")

        with self.subTest("unsupported_harness"):
            case_dir = self.logs / "unsupported"
            self._write_trajectory(
                "unsupported-harness",
                [_step(0, source="user"), _step(10)], case_dir)
            summary = subagent_stats.summarize_logs_dir(case_dir)
            self.assertEqual(summary["harness"], "unknown")
            self.assertEqual(summary["source"], "unavailable")
            self.assertEqual(summary["trial_wall_clock_s"], 10.0)

    def test_criterion_entrypoint_writes_stats_file_and_returns_one(
            self) -> None:
        _write_claude_subagent(self.logs,
                               "1",
                               "alpha-agent",
                               _claude_span(0, 15),
                               finished=True)
        with contextlib.redirect_stdout(io.StringIO()):
            score = subagent_stats.subagent_stats(self.harness.workspace)
        self.assertEqual(score, 1.0)
        written = json.loads((self.logs / "verifier" /
                              "subagent_stats.json").read_text("utf-8"))
        self.assertEqual(
            written["by_agent"]["alpha-agent"]["execution_time_s"], 15.0)


if __name__ == "__main__":
    unittest.main()
