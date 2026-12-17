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
"""Unit tests for the builtin validate-schema and skill-tools hooks."""

import contextlib
import functools
import io
import json
import os
import pathlib
import sys
import unittest
from typing import Any
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from framework import agent_contracts, paths, runtime  # noqa: E402
from framework.hooks import actions, dispatch, events  # noqa: E402
from framework.tests.hooks import helpers  # noqa: E402


def setUpModule():
    helpers.set_up_module()


def tearDownModule():
    helpers.tear_down_module()


class TestBuiltinValidateSchema(unittest.TestCase):
    """Unit tests for builtin:validate-schema hook execution."""

    def setUp(self):
        super().setUp()
        self.temp_dir, self.workspace_dir = helpers.isolated_workspace(
            self, "central_tpu_agent_suite")
        self.central_home = self.temp_dir / "central_tpu_agent_suite"
        self.central_home.mkdir()

        self.pkg_root = self.central_home / paths.PACKAGES_DIRNAME / "test-pkg@1.0.0"
        (self.pkg_root / "schemas").mkdir(parents=True)
        string = {"type": "string"}

        def schema(name, required, properties, example=None):
            doc = {
                "type": "object",
                "additionalProperties": False,
                "required": required,
                "properties": properties,
            }
            if example:
                doc["examples"] = [example]
            (self.pkg_root / "schemas" / name).write_text(json.dumps(doc),
                                                          encoding="utf-8")

        schema("helper-request.json", ["prompt"], {
            "prompt": string,
            "run_id": string
        })
        schema(
            "helper-result.json", ["status"], {
                "status": string,
                "summary": string,
                "run_id": string,
                "artifacts": {
                    "type": "array"
                },
            }, {
                "status": "completed",
                "artifacts": [{
                    "file": "summary.json"
                }]
            })
        # Like the shipped request schemas that make run_id mandatory; its
        # placeholder example is what the denial must not let win.
        schema("strict-request.json", ["prompt", "run_id"], {
            "prompt": string,
            "run_id": string
        }, {
            "prompt": "Optimize TPU kernel",
            "run_id": "20260914T120000Z-000000000000"
        })
        (self.pkg_root / "tpu-agent-suite-build.json").write_text(
            json.dumps({
                "contracts": {
                    "helper": {
                        "accepts": "schemas/helper-request.json",
                        "produces": "schemas/helper-result.json",
                    },
                    "strict-worker": {
                        "accepts": "schemas/strict-request.json",
                        "produces": "",
                    },
                    "uncontracted": {
                        "accepts": "",
                        "produces": "",
                    },
                },
            }),
            encoding="utf-8",
        )

    def _add_contract(self, agent: str, accepts=None, produces=None) -> None:
        """Give `agent` the given request and result schemas in the build."""
        build_file = self.pkg_root / "tpu-agent-suite-build.json"
        build = json.loads(build_file.read_text(encoding="utf-8"))
        contract = {"accepts": "", "produces": ""}
        for kind, schema in (("accepts", accepts), ("produces", produces)):
            if schema is not None:
                name = f"{agent}-{kind}.json"
                (self.pkg_root / "schemas" / name).write_text(
                    json.dumps(schema), encoding="utf-8")
                contract[kind] = f"schemas/{name}"
        build["contracts"][agent] = contract
        build_file.write_text(json.dumps(build), encoding="utf-8")

    def _validate(self, event_payload: dict) -> dict:
        """`builtin_validate_schema` on the test package and workspace."""
        return agent_contracts.builtin_validate_schema(
            package="test-pkg@1.0.0",
            workspace=self.workspace_dir,
            event_payload=event_payload,
        )

    def _delegate_event(self, tool_input):
        """Build a delegate event the way a harness actually produces one."""
        return events._normalize_tool_event(
            {
                "hook_event_name": "PreToolUse",
                "tool_name": "Agent",
                "tool_input": tool_input,
                "session_id": "sess-1",
            },
            "claude-code",
            "PreToolUse",
            "test-pkg@1.0.0",
            self.workspace_dir,
        )

    def test_delegate_validation_ignores_harness_routing_keys(self):
        """A plain-text delegation validates as its prompt, not as the harness's argument bag.

        Normalization seeds the canonical args with the harness's own tool_input,
        so `subagent_type` and `description` ride along into the validator. A
        closed accepts schema rejected both, which made every plain-text
        delegation impossible and left a hand-wrapped JSON prompt as the only
        way through. This goes through `_normalize_tool_event` rather than
        around it on purpose: a hand-built args dict is already clean, so it
        cannot reproduce the leak.
        """
        event = self._delegate_event({
            "subagent_type": "helper",
            "description": "Optimize a kernel",
            "prompt": "Optimize TPU kernel",
        })
        self.assertIn("subagent_type", event["args"])
        self.assertEqual(self._validate(event)["decision"], "allow")

        # Antigravity maps both dotted (`Subagents.TypeName`) and flat
        # (`TypeName`, agy 1.4.x single delegation) forms; the array form still
        # wins when both are present, and outer bag keys are ignored when
        # validating plain-text prompts.
        flat = {"TypeName": "flat-agent", "Prompt": "flat"}
        nested = {"Subagents": [{"TypeName": "helper", "Prompt": "nested"}]}
        for args, subagent, prompt in ((flat, "flat-agent", "flat"), ({
                **flat,
                **nested
        }, "helper", "nested")):
            with self.subTest(subagent=subagent):
                event = events.normalize_inbound_event(
                    raw_payload={
                        "toolCall": {
                            "name": "invoke_subagent",
                            "args": args
                        }
                    },
                    harness="antigravity",
                    event="PreToolUse",
                    package="test-pkg@1.0.0",
                    workspace=self.workspace_dir,
                )
                self.assertEqual(event["tool"], "delegate")
                self.assertEqual(event["args"]["subagent"], subagent)
                self.assertEqual(event["args"]["prompt"], prompt)
        self.assertIn("Subagents", event["args"])
        self.assertEqual(self._validate(event)["decision"], "allow")

    def test_session_run_id_is_written_into_the_request(self):
        """The hook writes the session's run into the request the callee gets.

        A missing or wrong `run_id` is replaced, and only with no session run
        is a request without one denied. How a fenced request's surrounding
        prose is kept is tested in `test_utils`.
        """
        run_id = "20260913T120000Z-abcdef123456"

        def delegate(prompt, ctx_run_id=run_id):
            return self._validate({
                "event": "PreToolUse",
                "tool": "delegate",
                "subagent": "strict-worker",
                "args": {
                    "subagent": "strict-worker",
                    "prompt": prompt
                },
                "context": {
                    "run_id": ctx_run_id
                } if ctx_run_id else {},
            })

        stamped = {"prompt": "Optimize TPU kernel", "run_id": run_id}
        for label, sent in (
            ("missing", {
                "prompt": "Optimize TPU kernel"
            }),
            ("example placeholder", {
                "prompt": "Optimize TPU kernel",
                "run_id": "20260914T120000Z-000000000000"
            }),
        ):
            with self.subTest(run_id=label):
                res = delegate(json.dumps(sent))
                self.assertEqual(res["decision"], "allow")
                self.assertEqual(json.loads(res["updated_args"]["prompt"]),
                                 stamped)

        with self.subTest(run_id="already the session's"):
            self.assertEqual(delegate(json.dumps(stamped)),
                             {"decision": "allow"})

        with self.subTest(run_id="no session run"):
            res = delegate(json.dumps({"prompt": "Optimize TPU kernel"}),
                           ctx_run_id=None)
            self.assertEqual(res["decision"], "deny")
            self.assertIn("run_id", res["reason"])

        with self.subTest(run_id="request passed as a dict"):
            res = delegate({"prompt": "Optimize TPU kernel"})
            self.assertEqual(json.loads(res["updated_args"]["prompt"]),
                             stamped)

    def test_schema_ledger_records_the_final_outcome(self):
        """The ledger gets each request's real outcome, once.

        A rewritten request isn't recorded by the hook: dispatch records it
        once it knows whether the new prompt reached the harness's arguments.
        An encrypted Codex prompt isn't recorded, since it wasn't checked.
        """
        run_id = "20260913T120000Z-abcdef123456"
        ledger = (paths.get_runs_root() / run_id / "artifacts" /
                  agent_contracts.SCHEMA_CHECKS_FILENAME)

        def delegate(prompt, harness="claude-code"):
            return self._validate({
                "event": "PreToolUse",
                "tool": "delegate",
                "subagent": "strict-worker",
                "args": {
                    "prompt": prompt
                },
                "context": {
                    "run_id": run_id,
                    "harness": harness
                },
            })

        self.assertIn("updated_args", delegate(json.dumps({"prompt": "work"})))
        self.assertFalse(ledger.exists())

        fernet = "gAAAAAB" + ("A" * 91) + "=="
        self.assertEqual(delegate(fernet, harness="codex"),
                         {"decision": "allow"})
        self.assertFalse(ledger.exists())

    def test_dispatch_writes_the_run_id_into_the_harness_arguments(self):
        """End to end through `dispatch_hook`, as the harness calls it.

        Claude Code's `updatedInput` replaces the whole tool input, so it must
        keep `subagent_type` and only change the prompt. An Antigravity call
        with two subagents takes the batch path, and each entry gets its own
        rewritten prompt.

        Dispatch, not the hook, writes the `accepts` entry for a rewritten
        request, one per prompt it placed.
        """
        from framework import run_state
        run_id = "20260913T120000Z-abcdef123456"
        run_state.record_session_run("sess-stamp", run_id, "test-pkg@1.0.0")
        stamped = {"prompt": "work", "run_id": run_id}
        ledger = (paths.get_runs_root() / run_id / "artifacts" /
                  agent_contracts.SCHEMA_CHECKS_FILENAME)

        def ledger_records():
            return [
                (r["direction"], r["subagent"], r["compliant"])
                for r in map(json.loads,
                             ledger.read_text(encoding="utf-8").splitlines())
            ]

        def dispatch_raw(harness, raw):
            response, code = dispatch.dispatch_hook(
                harness=harness,
                package="test-pkg@1.0.0",
                hook_name="validate-delegate-request",
                event="PreToolUse",
                workspace=self.workspace_dir,
                raw_input_text=json.dumps(raw),
                builtin="validate-schema",
            )
            self.assertEqual(code, 0)
            return response

        with self.subTest(harness="claude-code"):
            response = dispatch_raw(
                "claude-code", {
                    "hook_event_name": "PreToolUse",
                    "session_id": "sess-stamp",
                    "tool_name": "Agent",
                    "tool_input": {
                        "subagent_type": "strict-worker",
                        "description": "label",
                        "prompt": json.dumps({"prompt": "work"}),
                    },
                })
            updated = response["hookSpecificOutput"]["updatedInput"]
            self.assertEqual(updated["subagent_type"], "strict-worker")
            self.assertEqual(updated["description"], "label")
            self.assertEqual(json.loads(updated["prompt"]), stamped)
            self.assertEqual(ledger_records(),
                             [("accepts", "strict-worker", True)])

        with self.subTest(harness="antigravity, two subagents"):
            response = dispatch_raw(
                "antigravity", {
                    "conversationId": "sess-stamp",
                    "toolCall": {
                        "name": "invoke_subagent",
                        "args": {
                            "Subagents":
                            [{
                                "TypeName": "strict-worker",
                                "Prompt": json.dumps({"prompt": "work"}),
                            }] * 2
                        },
                    },
                })
            entries = response["overwrite"]["Subagents"]
            self.assertEqual([json.loads(e["Prompt"]) for e in entries],
                             [stamped, stamped])
            self.assertEqual(ledger_records(),
                             [("accepts", "strict-worker", True)] * 3)

    def test_quoted_example_cannot_satisfy_the_contract(self):
        """The hook refuses a message with two objects, request and result.

        The parsing cases are in `test_utils`; this checks the wiring.
        """
        two = '```json\n{"a": 1}\n```\n```json\n{"b": 2}\n```'
        for event in ({
                "event": "PreToolUse",
                "tool": "delegate",
                "subagent": "strict-worker",
                "args": {
                    "prompt": two
                },
        }, {
                "event": "SubagentStop",
                "subagent": "helper",
                "output": two,
        }):
            with self.subTest(event=event["event"]):
                res = self._validate(event)
                self.assertEqual(res["decision"], "deny")
                self.assertIn("2 JSON objects", res["reason"])

    def test_plain_text_request_without_prompt_property_is_denied(self):
        """Prose used to validate as `{}` and pass schemas requiring nothing."""
        self._add_contract("open-worker",
                           accepts={
                               "type": "object",
                               "properties": {
                                   "query": {
                                       "type": "string"
                                   }
                               },
                           })
        res = self._validate({
            "event": "PreToolUse",
            "tool": "delegate",
            "subagent": "open-worker",
            "args": {
                "prompt": "Optimize TPU kernel"
            },
        })
        self.assertEqual(res["decision"], "deny")
        self.assertIn("no JSON object", res["reason"])

    def test_skipped_subagent_stop_says_why_on_stderr(self):
        """A stop the gate filters must not vanish silently.

        Claude Code sends an empty `agent_type` for its own internal agents.
        The hooks skip that stop, and stderr says so and why, so a skipped
        stop can be told apart from a hook that never ran.
        """
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            res, code = dispatch.dispatch_hook(
                harness="claude-code",
                package="test-pkg@1.0.0",
                workspace=self.workspace_dir,
                hook_name="validate-subagent-result",
                event="SubagentStop",
                raw_input_text=json.dumps({
                    "hook_event_name": "SubagentStop",
                    "session_id": "sess-internal",
                    "agent_id": "agent-suggest-1",
                    "agent_type": "",
                    "last_assistant_message": "not JSON",
                }),
                builtin="validate-schema",
            )
        self.assertEqual(code, 0)
        self.assertNotEqual(res.get("decision"), "block")
        self.assertIn("[validate-subagent-result] SubagentStop skipped",
                      stderr.getvalue())
        self.assertIn("no subagent name", stderr.getvalue())

    def test_subagent_stop_still_requires_artifacts_when_schema_declares_them(
            self):
        """Narrowing the artifact rule must not switch it off where it applies.

        `helper-result.json` declares an `artifacts` array, so a completed result
        that omits one is still prose pretending to be a deliverable.
        """
        res = self._validate({
            "event":
            "SubagentStop",
            "subagent":
            "helper",
            "output":
            json.dumps({
                "status": "completed",
                "summary": "done",
            }),
        })
        self.assertEqual(res["decision"], "deny")

    def test_subagent_without_contract_allowed(self):
        """Subagents without declared contracts pass through unconditionally."""
        res_pre = self._validate({
            "event": "PreToolUse",
            "tool": "delegate",
            "subagent": "uncontracted",
            "args": {
                "any_arg": "value"
            },
        })
        self.assertEqual(res_pre["decision"], "allow")

        res_stop = self._validate({
            "event": "SubagentStop",
            "subagent": "uncontracted",
            "output": "Raw prose output is fine",
        })
        self.assertEqual(res_stop["decision"], "allow")

    def test_codex_spawn_agent_items_normalized_into_prompt(self):
        """MultiAgentV1 `spawn_agent` `items` text blocks normalize into `prompt` when `message` is absent."""
        valid = json.dumps({"prompt": "x", "run_id": "r1"})
        mention = {"type": "mention", "path": "app://doc"}
        bad = {"type": "text", "text": "{\"prompt\": \"x\"}"}
        ok = {"type": "text", "text": valid}
        for extra, expected in (
            ({
                "items": [mention, ok]
            }, "allow"),
            ({
                "items": [bad]
            }, "deny"),
            ({
                "items": [{
                    "type": "local_image",
                    "path": "a.png"
                }]
            }, "deny"),
            ({
                "message": valid,
                "items": [bad]
            }, "allow"),
        ):
            ev = events.normalize_inbound_event(
                {
                    "tool_name": "spawn_agent",
                    "tool_input": {
                        "agent_type": "strict-worker",
                        **extra
                    }
                }, "codex", "PreToolUse", "test-pkg@1.0.0", self.workspace_dir)
            with self.subTest(extra=extra):
                self.assertEqual(self._validate(ev)["decision"], expected)

    def test_codex_encrypted_delegation_is_allowed_unchecked(self):
        """A Codex V2 encrypted prompt can't be read, so it is let through.

        Only a whole-prompt Fernet token on Codex counts as encrypted; the
        request is not rewritten.
        """
        fernet = "gAAAAAB" + ("A" * 91) + "=="
        for harness, tool, field, msg, expected in (
            ("codex", "collaborationspawn_agent", "message", fernet, "allow"),
            ("codex", "spawn_agent", "message", "gAAAAAB {\"prompt\": \"x\"}",
             "deny"),
            ("claude-code", "Agent", "prompt", fernet, "deny"),
        ):
            ev = events.normalize_inbound_event(
                {
                    "tool_name": tool,
                    "tool_input": {
                        "agent_type": "strict-worker",
                        "subagent_type": "strict-worker",
                        field: msg,
                    },
                }, harness, "PreToolUse", "test-pkg@1.0.0", self.workspace_dir)
            with self.subTest(harness=harness, msg=msg[:12]):
                res = self._validate(ev)
                self.assertEqual(res["decision"], expected)
                self.assertNotIn("updated_args", res)

    def test_codex_encrypted_delegation_still_follows_the_graph(self):
        """The callee is readable even when the prompt isn't."""
        self._publish_graph()
        fernet = "gAAAAAB" + ("A" * 91) + "=="
        for caller, callee, want in (("helper", "strict-worker", "allow"),
                                     ("strict-worker", "helper", "deny")):
            with self.subTest(caller=caller, callee=callee):
                res = self._validate({
                    "event": "PreToolUse",
                    "tool": "delegate",
                    "subagent": callee,
                    "caller": caller,
                    "args": {
                        "prompt": fernet
                    },
                    "context": {
                        "harness": "codex"
                    },
                })
                self.assertEqual(res["decision"], want)

    def test_rejects_mismatched_session_run_id_on_result(self):
        """A result must carry the session's run; `contract_problems` agrees.

        Requests are not refused for this: the hook overwrites their
        `run_id` (see `test_session_run_id_is_written_into_the_request`).
        """
        real_run_id = "20261203T180000Z-abcdef012345"
        bad_run_ids = (
            "20260914T120000Z-000000000000",  # schema-example placeholder
            "20261101T090000Z-112233445566",  # stale non-placeholder run_id
            "",  # explicit empty string
        )
        for run_id, want in (*((bad, "deny") for bad in bad_run_ids),
                             (real_run_id, "allow")):
            body = {"status": "in_progress", "run_id": run_id}
            with self.subTest(run_id=run_id):
                res = self._validate({
                    "event": "SubagentStop",
                    "subagent": "helper",
                    "output": json.dumps(body),
                    "context": {
                        "run_id": real_run_id
                    },
                })
                self.assertEqual(res["decision"], want)
                if want == "deny":
                    self.assertIn(real_run_id, res["reason"])
                problems = agent_contracts.contract_problems(
                    "test-pkg@1.0.0",
                    "helper",
                    body,
                    result=True,
                    run_id=real_run_id,
                )
                self.assertEqual(bool(problems), want == "deny")

    def _publish_graph(self):
        """Add a delegation graph to the test package's build."""
        build_file = self.pkg_root / "tpu-agent-suite-build.json"
        build = json.loads(build_file.read_text(encoding="utf-8"))
        build["delegation"] = {
            "graph": {
                "entry": ["strict-worker"],
                "helper": ["strict-worker"],
                "strict-worker": [],
            },
            "roots": ["helper"],
            "max_depth": 3,
        }
        build["skill_allowed_tools"] = {"entry": None}
        build_file.write_text(json.dumps(build), encoding="utf-8")

    def _delegate_from(self,
                       caller,
                       callee,
                       harness="claude-code",
                       raw_input=None):
        """Validate a delegation from `caller` to `callee` on `harness`."""
        return self._validate({
            "raw_input": raw_input or {},
            "event": "PreToolUse",
            "tool": "delegate",
            "subagent": callee,
            "caller": caller,
            "args": {
                "prompt":
                json.dumps({
                    "prompt": "work",
                    "run_id": "20260913T120000Z-abcdef123456"
                })
            },
            "context": {
                "harness": harness,
                "session_id": "sess-graph"
            },
        })

    def test_delegation_graph(self):
        """Each caller may call only its published delegates.

        An empty caller is the main session only on Claude Code without an
        `agent_id`: it may call its active skill's delegates, or the graph's
        roots. Callers the check can't place are allowed. A package agent may
        not call a harness agent such as `general-purpose`, or it could reach
        any package agent through it.
        """
        self._publish_graph()
        cc = "claude-code"
        cases = (
            # Named callers, enforced on every harness.
            ("helper", "strict-worker", cc, None, "allow"),
            ("strict-worker", "helper", cc, None, "deny"),
            ("strict-worker", "helper", "codex", None, "deny"),
            # The main session, with no active skill: the graph's roots.
            ("", "helper", cc, None, "allow"),
            ("", "strict-worker", cc, None, "deny"),
            # Callers the check can't place.
            ("general-purpose", "strict-worker", cc, None, "allow"),
            ("", "strict-worker", "codex", None, "allow"),
            ("", "strict-worker", "antigravity", None, "allow"),
            ("", "strict-worker", cc, {
                "agent_id": "a1"
            }, "allow"),
            # Harness agents: only skills and the main session.
            ("strict-worker", "general-purpose", cc, None, "deny"),
            ("helper", "general-purpose", cc, None, "deny"),
            ("entry", "general-purpose", cc, None, "allow"),
            ("", "general-purpose", cc, None, "allow"),
        )
        for caller, callee, harness, raw, want in cases:
            with self.subTest(caller=caller or "main session",
                              callee=callee,
                              harness=harness,
                              raw=raw):
                res = self._delegate_from(caller, callee, harness, raw)
                self.assertEqual(res["decision"], want)
                if want == "deny":
                    self.assertIn("Allowed targets", res["reason"])

        # The entry skill's delegates differ from the roots, so these only
        # pass if the active skill is read.
        with self.subTest(caller="main session in the entry skill"):
            from framework import run_state
            paths.get_sessions_root().mkdir(parents=True, exist_ok=True)
            run_state.get_active_skill_file("sess-graph").write_text(
                json.dumps({"skill": "entry"}), encoding="utf-8")
            self.assertEqual(
                self._delegate_from("", "strict-worker")["decision"], "allow")
            self.assertEqual(
                self._delegate_from("", "helper")["decision"], "deny")

    def test_caller_comes_from_each_harness_field(self):
        """`agent_type` on Claude Code and Codex, `agentName` on Antigravity."""
        cases = (
            ("claude-code", {
                "tool_name": "Agent",
                "agent_type": "test-pkg:helper",
                "tool_input": {
                    "subagent_type": "strict-worker",
                    "prompt": "x"
                }
            }),
            ("codex", {
                "tool_name": "spawn_agent",
                "agent_type": "helper",
                "tool_input": {
                    "agent_type": "strict-worker",
                    "message": "x"
                }
            }),
            ("antigravity", {
                "agentName": "helper",
                "toolCall": {
                    "name": "invoke_subagent",
                    "args": {
                        "TypeName": "strict-worker",
                        "Prompt": "x"
                    }
                }
            }),
        )
        for harness, raw in cases:
            with self.subTest(harness=harness):
                event = events.normalize_inbound_event(raw, harness,
                                                       "PreToolUse",
                                                       "test-pkg@1.0.0",
                                                       self.workspace_dir)
                self.assertEqual(event["caller"], "helper")

        # With no `agentName`, Antigravity's subagent records name the caller.
        from framework import harnesses
        adaptor = harnesses.require("antigravity")
        with mock.patch.object(type(adaptor),
                               "resolve_subagent",
                               return_value="helper"):
            event = events.normalize_inbound_event(
                {
                    "conversationId": "c1",
                    "toolCall": {
                        "name": "invoke_subagent",
                        "args": {
                            "TypeName": "strict-worker",
                            "Prompt": "x"
                        }
                    }
                }, "antigravity", "PreToolUse", "test-pkg@1.0.0",
                self.workspace_dir)
        self.assertEqual(event["caller"], "helper")

    def test_result_evidence_is_checked_against_the_run(self):
        """Marked artifacts must exist in the run, marked jobs belong to it.

        The cases call `evidence_problems` directly; one check at the end
        confirms the hook refuses a result for it.
        """
        from framework.compute.drivers import jobs

        artifact = {"type": "string", "x-evidence": "artifact"}
        job = {"type": "string", "x-evidence": "job_id"}

        def branch(kind, path_schema):
            return {
                "type": "object",
                "required": ["kind", "path"],
                "properties": {
                    "kind": {
                        "const": kind
                    },
                    "path": path_schema
                },
            }

        schema = {
            "type": "object",
            "properties": {
                "artifacts": {
                    "type": "array",
                    "items": artifact
                },
                "job_id": job,
                "outputs": {
                    "type": "object",
                    "additionalProperties": artifact
                },
                "server": {
                    "oneOf": [job, {
                        "type": "integer"
                    }]
                },
                # Only the branch the value matches is checked.
                "source": {
                    "oneOf": [
                        branch("file", artifact),
                        branch("note", {"type": "string"})
                    ]
                },
            },
        }
        run_id = "20260913T120000Z-abcdef123456"
        artifacts = paths.get_runs_root() / run_id / "artifacts"
        artifacts.mkdir(parents=True)
        (artifacts / "out.txt").write_text("x", encoding="utf-8")
        outside = self.temp_dir / "outside.txt"
        outside.write_text("x", encoding="utf-8")
        (artifacts / "escape.txt").symlink_to(outside)
        ours = jobs.JobRecord.create(run_id=run_id).job_id
        theirs = jobs.JobRecord.create(
            run_id="20260913T120000Z-000000000001").job_id

        def problems(**result):
            return agent_contracts.evidence_problems(schema, result, run_id)

        self.assertEqual(
            problems(artifacts=[
                str(artifacts / "out.txt"), "out.txt", "artifacts/out.txt"
            ],
                     job_id=ours,
                     outputs={"report": "out.txt"},
                     server=ours,
                     source={
                         "kind": "note",
                         "path": "free text"
                     }), [])
        # An empty optional field is absent, not a claim to check.
        self.assertEqual(problems(job_id=""), [])
        cases = (
            ("empty entry in a list", {
                "artifacts": [""]
            }, "empty"),
            ("the artifacts directory", {
                "artifacts": ["."]
            }, "not inside"),
            ("the artifacts directory by name", {
                "artifacts": ["artifacts"]
            }, "not inside"),
            ("missing artifact in a map", {
                "outputs": {
                    "report": "missing.txt"
                }
            }, "$.outputs.report"),
            ("artifact outside the run", {
                "artifacts": [str(outside)]
            }, "not inside"),
            ("symlink out of the run", {
                "artifacts": ["escape.txt"]
            }, "not inside"),
            ("unknown job in a oneOf", {
                "server": "j-nope"
            }, "$.server"),
            ("another run's job", {
                "job_id": theirs
            }, "not this run"),
            ("artifact in the matching oneOf branch", {
                "source": {
                    "kind": "file",
                    "path": "missing.txt"
                }
            }, "$.source.path"),
        )
        for label, result, why in cases:
            with self.subTest(case=label):
                found = problems(**result)
                self.assertEqual(len(found), 1, found)
                self.assertIn(why, found[0])

        # Wiring: the hook refuses a result with a bad artifact, and checks
        # nothing without a session run.
        self._add_contract("evidence-worker", produces=schema)

        def stop(ctx):
            return self._validate({
                "event":
                "SubagentStop",
                "subagent":
                "evidence-worker",
                "output":
                json.dumps({"artifacts": ["missing.txt"]}),
                "context":
                ctx,
            })["decision"]

        self.assertEqual(stop({"run_id": run_id}), "deny")
        self.assertEqual(stop({}), "allow")


class TestBuiltinSkillTools(unittest.TestCase):
    """Tests for builtin:skill-tools, which keeps a skill's tool limit for the session."""

    def setUp(self):
        super().setUp()
        self.temp_dir, self.workspace_dir = helpers.isolated_workspace(
            self, "central_tpu_agent_suite")
        self.central_home = self.temp_dir / "central_tpu_agent_suite"
        self.pkg_root = self.central_home / paths.PACKAGES_DIRNAME / "test-pkg@1.0.0"
        self.pkg_root.mkdir(parents=True)
        self._write_build_info({
            "router": ["ask", "delegate", "read", "Skill", "ToolSearch"],
            "exporter":
            None,
        })

    def _write_build_info(self, skill_allowed_tools):
        build_info = {"version": "1.0.0", "source": "test-pkg"}
        if skill_allowed_tools is not None:
            build_info["skill_allowed_tools"] = skill_allowed_tools
        (self.pkg_root / "tpu-agent-suite-build.json").write_text(
            json.dumps(build_info), encoding="utf-8")

    def _run(self, event, tool, args=None, session="s1", raw_input=None):
        payload: dict[str, Any] = {
            "event": event,
            "tool": tool,
            "args": args or {},
            "context": {
                "session_id": session
            },
            "raw_input": raw_input or {},
        }
        if event == "PostToolUse":
            payload["success"] = True
        return actions._builtin_skill_tools(package="test-pkg@1.0.0",
                                            workspace=self.workspace_dir,
                                            event_payload=payload)

    def _invoke_skill(self, name, **kwargs):
        return self._run("PostToolUse", "Skill", {"skill": name}, **kwargs)

    def _shell(self, **kwargs):
        return self._run("PreToolUse", "shell", {"command": "ls"}, **kwargs)

    def test_limited_skill_still_allows_this_packages_setup_commands(self):
        """The main thread can set compute up; nothing else gets the shell."""
        self._invoke_skill("router")
        cmd = functools.partial(runtime.compute.config.runtime_command,
                                "test-pkg@1.0.0")
        runtime_py = runtime.compute.config.RUNTIME
        # The rendered guide names the runtime as `~/...`.
        home = mock.patch.dict(os.environ, {"HOME": str(runtime_py.parent)})
        for command, decision in (
            (cmd("compute",
                 "setup apply --profile p --answers '{\"a\": 1}'"), "allow"),
            (cmd("config", "show").replace(str(runtime_py),
                                           "~/" + runtime_py.name), "allow"),
            (cmd("compute", "run --script x.py"), "deny"),
            (cmd("compute", "setup verify; rm -rf ~"), "deny"),
            (cmd("compute", "setup verify\nrm -rf ~"), "deny"),
            (cmd("compute", "setup plan --profile $(whoami)"), "deny"),
            (cmd("config", "show").replace("test-pkg@1.0.0",
                                           "other@1"), "deny"),
        ):
            with self.subTest(command=command), home:
                self.assertEqual(
                    self._run("PreToolUse", "shell",
                              {"command": command})["decision"], decision)

    def test_subagents_are_not_limited(self):
        """Events from a subagent are allowed and don't change the main thread's limit."""
        sub = {"agent_id": "a1"}
        self._invoke_skill("router")
        self.assertEqual(self._shell(raw_input=sub)["decision"], "allow")
        self._invoke_skill("exporter", raw_input=sub)
        self.assertEqual(self._shell()["decision"], "deny")

    def test_unlimited_package_skill_lifts_the_limit(self):
        """Loading a package skill with no tool limit lifts it.

        A skill this package doesn't ship leaves the limit in place.
        """
        self._invoke_skill("router")
        self._invoke_skill("other-plugin:helper")
        self.assertEqual(self._shell()["decision"], "deny")
        self._invoke_skill("/exporter")
        self.assertEqual(self._shell()["decision"], "allow")
        # Still recorded, so the delegation graph check knows the skill.
        from framework import run_state
        self.assertEqual(
            json.loads(
                run_state.get_active_skill_file("s1").read_text(
                    encoding="utf-8"))["allowed"], None)


if __name__ == "__main__":
    unittest.main()
