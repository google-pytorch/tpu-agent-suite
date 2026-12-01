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
"""Unit tests for transcript-based token counting and USD cost estimation."""

from __future__ import annotations

import json
import os
import unittest
from typing import Any
from unittest import mock

from framework import guardrails, jsonio, run_state, token_usage
from framework.hooks import events as hook_events
from framework.tests.test_guardrails import _GuardrailsTestBase, _jsonl


def _cx(typ: str, **payload: Any) -> dict[str, Any]:
    return {"type": typ, "payload": payload}


def _codex_tok(inp: int,
               cached: int,
               out: int,
               model: str = "") -> dict[str, Any]:
    p: dict[str, Any] = {
        "type": "token_count",
        "info": {
            "total_token_usage": {
                "input_tokens": inp,
                "cached_input_tokens": cached,
                "output_tokens": out,
            }
        },
    }
    if model:
        p["model"] = model
    return _cx("event_msg", **p)


def _cmsg(mid: str,
          m: str,
          u: dict[str, int],
          tu: tuple[str, str, dict[str, Any]] | None = None) -> dict[str, Any]:
    c = [{
        "type": "tool_use",
        "id": tu[0],
        "name": tu[1],
        "input": tu[2]
    }] if tu else []
    return {
        "type": "assistant",
        "message": {
            "id": mid,
            "model": m,
            "usage": u,
            "content": c
        }
    }


class TestTokenUsage(_GuardrailsTestBase):

    def test_pricing_num_and_unknown_model_gate(self) -> None:
        self.assertEqual(
            token_usage.model_rates_per_1m("claude-opus-4.6")[0], 5.0)
        self.assertIsNone(token_usage.model_rates_per_1m("mystery-model-9"))
        self.assertEqual(
            token_usage._num({
                "a": "unknown",
                "b": True,
                "c": "50"
            }, "a", "b", "c"), 50)

        unk_log = self.root / "unk.jsonl"
        _jsonl(
            unk_log, {
                "model": "mystery-model-9",
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 50
                }
            })
        tok_run = self._start(max_tokens="5000")
        usd_run = self._start(max_cost_usd="5.0")
        for r in (tok_run, usd_run):
            guardrails.record_session_transcript(r, "u", str(unk_log))
        self.assertEqual(self._pre(tok_run, "shell", {"command": "ls"}),
                         "allow")
        res = self._hook(usd_run, "PreToolUse", "shell", {"command": "ls"})
        self.assertEqual(res["decision"], "deny")
        self.assertIn("unknown pricing", res["reason"])

    def test_claude_code_metering_and_caching(self) -> None:
        rid, sid = self._start(max_tokens="5000"), "s-cc"
        run_state.record_session_run(sid, rid, self.PKG, harness="claude-code")
        proj = self.home / ".claude/projects/-ws"
        u = {
            "input_tokens": 2000,
            "cache_read_input_tokens": 500,
            "output_tokens": 50
        }
        root_tf = proj / f"{sid}.jsonl"
        _jsonl(
            root_tf, _cmsg("pre", "claude-opus-5", {"input_tokens": 90000}),
            _cmsg("m1", "claude-sonnet-4-6", u, ("t0", "Skill", {
                "skill": "tpu-agent"
            })),
            _cmsg("m1", "claude-sonnet-4-6", {
                **u, "output_tokens": 300
            }, ("t1", "Agent", {
                "subagent_type": "tpu-diagnostics"
            })))
        guardrails.record_session_transcript(rid, sid, str(root_tf))
        with mock.patch.object(jsonio, "write_json") as mw:
            guardrails.record_session_transcript(rid, "other-actor",
                                                 str(root_tf))
            mw.assert_not_called()
        sub_dir = proj / sid / "subagents"
        sub_dir.mkdir(parents=True)
        jsonio.write_json(sub_dir / "agent-a1.meta.json", {
            "agentType": "tpu-diagnostics",
            "toolUseId": "t1"
        })
        _jsonl(
            sub_dir / "agent-a1.jsonl",
            _cmsg("s1", "claude-sonnet-4-6", {
                "input_tokens": 2000,
                "output_tokens": 500
            }))
        self.assertEqual(
            token_usage.measure_run_tokens(rid)["total_tokens"], 5300)
        with mock.patch.object(run_state, "session_records_for_run") as m_sr, \
             mock.patch.object(token_usage, "_accumulate_records") as m_acc:
            self.assertEqual(
                token_usage.measure_run_tokens(rid)["total_tokens"], 5300)
            m_sr.assert_not_called()
            m_acc.assert_not_called()
        # Boundary matching: newer/tier variants not in _MODEL_RATES must not mis-match.
        self.assertIsNone(token_usage.model_rates_per_1m("claude-opus-5-5"))
        self.assertIsNone(token_usage.model_rates_per_1m("gpt-5-pro"))
        self.assertIsNotNone(
            token_usage.model_rates_per_1m("anthropic/claude-opus-4-6[1m]"))
        # Default (unconfigured) runs skip token measurement on PreToolUse.
        default_run = self._start()
        with mock.patch.object(guardrails, "measure_run_tokens") as m_tok:
            self.assertEqual(
                self._pre(default_run, "shell", {"command": "ls"}), "allow")
            m_tok.assert_not_called()

    def test_antigravity_and_codex_metering_with_subagents(self) -> None:
        agy_run = self._start(max_cost_usd="0.05")
        logs_dir = (self.home /
                    ".gemini/antigravity/brain/c1/.system_generated/logs")
        rec = {
            "step_index": 1,
            "model": "gemini-4-pro",
            "input_tokens": 10000,
            "cache_read_tokens": 20000,
            "output_tokens": 4000,
        }
        for fn in ("transcript.jsonl", "transcript_full.jsonl"):
            _jsonl(logs_dir / fn, rec)
        run_state.record_session_run("c1",
                                     agy_run,
                                     self.PKG,
                                     harness="antigravity",
                                     transcript_path=str(logs_dir /
                                                         "transcript.jsonl"))
        self.assertEqual(
            token_usage.measure_run_tokens(agy_run)["total_tokens"], 0)
        self.assertEqual(
            self._pre(agy_run,
                      "delegate", {"subagent": "tpu-pallas"},
                      sub="tpu-pallas"), "allow")
        rec_act = {
            **rec,
            "tool_calls": [{
                "name": "view_file",
                "args": {
                    "AbsolutePath": "/p/skills/tpu-agent/SKILL.md"
                }
            }],
        }
        for fn in ("transcript.jsonl", "transcript_full.jsonl"):
            _jsonl(logs_dir / fn, rec_act)
        self.assertEqual(
            token_usage.measure_run_tokens(agy_run)["total_tokens"], 34000)
        self.assertEqual(
            self._pre(agy_run,
                      "delegate", {"subagent": "tpu-pallas"},
                      sub="tpu-pallas"), "deny")

        cx_home = self.home / ".codex"
        sub1, leak, fb = (self.root / n
                          for n in ("s1.jsonl", "p.jsonl", "fb.jsonl"))
        skill_rec = _cx("response_item",
                        type="message",
                        role="user",
                        content=[{
                            "type":
                            "input_text",
                            "text":
                            "<skill><name>tpu-agent</name></skill>"
                        }])
        with mock.patch.dict(
                os.environ, {
                    "CODEX_HOME":
                    str(cx_home),
                    token_usage.ENV_MODEL_PRICING_JSON:
                    '{"custom-llm":{"input":10.0,"output":40.0}}'
                }):
            codex_run = self._start()
            run_state.record_session_run("cx2",
                                         codex_run,
                                         self.PKG,
                                         harness="codex")
            cx2_path = cx_home / "sessions/2026/11/24/rollout-cx2.jsonl"
            _jsonl(
                cx2_path, _cx("session_meta", id="cx2"),
                _cx("turn_context", model="gpt-5-codex"),
                _codex_tok(5000, 1000, 500), skill_rec,
                _cx("response_item",
                    type="function_call",
                    name="spawn_agent",
                    call_id="c1",
                    arguments="{}"),
                _cx("response_item",
                    type="function_call_output",
                    call_id="c1",
                    output='{"agent_id":"sub-c1"}'),
                _codex_tok(12000, 3000, 900))
            _jsonl(
                cx_home / "sessions/2026/11/24/rollout-sub-c1.jsonl",
                _cx("session_meta",
                    id="sub-c1",
                    parent_thread_id="cx2",
                    session_id="cx2",
                    agent_role="tpu-diagnostics"),
                _codex_tok(2000, 500, 300, model="gpt-5-codex"))
            self.assertEqual(
                token_usage.measure_run_tokens(codex_run)["total_tokens"],
                9700)
            with cx2_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(skill_rec) + "\n")
            self.assertEqual(
                token_usage.measure_run_tokens(codex_run)["total_tokens"],
                9700)

            _jsonl(
                sub1, {
                    "model": "custom-llm",
                    "usage": {
                        "prompt_tokens": 1000,
                        "cached_tokens": 500,
                        "completion_tokens": 200
                    }
                })
            _jsonl(leak, {
                "model": "custom-llm",
                "usage": {
                    "prompt_tokens": 99999
                }
            })
            _jsonl(
                fb, {
                    "modelUsage": {
                        "claude-haiku-4": {
                            "inputTokens": 2000,
                            "outputTokens": 400
                        }
                    }
                })
            ev = hook_events.normalize_inbound_event(
                {
                    "conversation_id": "cx2",
                    "subagent_type": "tpu-diagnostics",
                    "transcript_path": str(leak),
                    "agent_transcript_path": str(sub1),
                    "summary": "ok",
                    "status": "completed",
                },
                harness="cursor",
                event="subagentStop",
                package=self.PKG,
                workspace=self.ws,
            )
            ev["context"]["run_id"] = codex_run
            guardrails.builtin_enforce_guardrails(self.PKG, self.ws, ev)
            guardrails.record_session_transcript(codex_run, "fb", str(fb))
            self.assertEqual(
                token_usage.measure_run_tokens(codex_run)["total_tokens"],
                13300)


if __name__ == "__main__":
    unittest.main()
