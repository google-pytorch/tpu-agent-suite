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
"""The tpu-underspecified-prompts suite: its layout and its trajectory check.

Offline: rewardkit is stubbed, triage_common is loaded from the workload-triage
verifiers as the suite's `deps` ship it, and each case hands the check a
hand-written trajectory in the shape each harness writes.
"""

import importlib.util
import json
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock

import yaml

REPO = pathlib.Path(__file__).resolve().parents[2]
SUITE = (REPO / "eval" / "suites" / "tpu-underspecified-prompts" /
         "tpu-underspecified-prompts.yaml")
VERIFIERS = REPO / "eval" / "verifiers"


def _load_checks():
    rk = types.ModuleType("rewardkit")
    rk.criterion = lambda **_: (lambda fn: fn)
    common_spec = importlib.util.spec_from_file_location(
        "triage_common", VERIFIERS / "workload_triage" / "triage_common.py")
    common = importlib.util.module_from_spec(common_spec)
    common_spec.loader.exec_module(common)
    with mock.patch.dict(sys.modules, {
            "rewardkit": rk,
            "triage_common": common
    }):
        spec = importlib.util.spec_from_file_location(
            "underspecified_prompts_checks",
            VERIFIERS / "underspecified_prompts" / "checks.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


checks = _load_checks()


def _claude(*targets: str) -> dict:
    return {
        "steps": [{
            "tool_calls": [{
                "function_name": "Task",
                "arguments": {
                    "subagent_type": t,
                    "prompt": "{}"
                }
            }]
        } for t in targets]
    }


def _antigravity(*targets: str) -> dict:
    return {
        "steps": [{
            "tool_calls": [{
                "function_name": "invoke_subagent",
                "arguments": {
                    "Subagents": [{
                        "TypeName": t
                    } for t in targets]
                }
            }]
        }]
    }


def _antigravity_with_role(target: str, role: str) -> dict:
    """One invoke_subagent call as Antigravity writes it: a free-text Role
    beside TypeName, both at the top and in Subagents."""
    return {
        "steps": [{
            "tool_calls": [{
                "function_name": "invoke_subagent",
                "arguments": {
                    "Subagents": [{
                        "type_name": target,
                        "role": role
                    }],
                    "TypeName": target,
                    "Role": role,
                    "Prompt": "look it up",
                }
            }]
        }]
    }


def _codex(*targets: str) -> dict:
    return {
        "steps": [{
            "tool_calls": [{
                "function_name": "spawn_agent",
                "arguments": {
                    "agent_type": t,
                    "message": "go"
                }
            }]
        } for t in targets]
    }


class SuiteLayoutTest(unittest.TestCase):
    """The suite wires its cases to the check it ships."""

    def test_every_case_runs_the_check_and_a_judge(self):
        suite = yaml.safe_load(SUITE.read_text(encoding="utf-8"))
        evaluation = suite["evaluation"]
        scripts = {v["script"] for v in evaluation["script_verifiers"]}
        self.assertIn("//eval/verifiers/underspecified_prompts/checks.py",
                      scripts)
        for verifier in evaluation["script_verifiers"]:
            for path in [verifier["script"], *verifier.get("deps", [])]:
                self.assertTrue((REPO / path.removeprefix("//")).is_file(),
                                path)
        self.assertTrue(evaluation["cases"])
        for case in evaluation["cases"]:
            with self.subTest(case=case["name"]):
                self.assertEqual(
                    case["task_name"],
                    f"torchtpu/tpu-underspecified-prompts-{case['name']}")
                self.assertTrue(case["expectations"])


class NoSpecialistBeforeAnswerTest(unittest.TestCase):
    """Only tpu-knowledge-base may run before the user answers."""

    def _score(self, trajectory: dict) -> bool:
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "trajectory.json"
            path.write_text(json.dumps(trajectory), encoding="utf-8")
            with mock.patch.dict("os.environ",
                                 {"HARBOR_TRAJECTORY_PATH": str(path)}):
                return checks.no_specialist_before_answer(pathlib.Path(tmp))

    def test_passes_with_no_delegation_or_only_the_knowledge_base(self):
        for trajectory in (
            {
                "steps": []
            },
                _claude("tpu-knowledge-base"),
                _claude("tpu-agent-suite:tpu-knowledge-base"),
                _antigravity("tpu_knowledge_base"),
                _antigravity_with_role("tpu-knowledge-base",
                                       "TPU Knowledge Researcher"),
                _codex("tpu-knowledge-base"),
        ):
            with self.subTest(trajectory=trajectory):
                self.assertTrue(self._score(trajectory))

    def test_fails_when_a_specialist_starts(self):
        for trajectory in (
                _claude("tpu-model-onboarding"),
                _claude("tpu-knowledge-base",
                        "tpu-agent-suite:tpu-diagnostics"),
                _antigravity("tpu-knowledge-base", "tpu-kernel-development"),
                _antigravity_with_role("tpu-model-onboarding",
                                       "TPU Knowledge Researcher"),
                _codex("tpu-model-onboarding"),
        ):
            with self.subTest(trajectory=trajectory):
                self.assertFalse(self._score(trajectory))

    def test_a_delegation_with_no_readable_target_fails(self):
        self.assertFalse(
            self._score({
                "steps": [{
                    "tool_calls": [{
                        "function_name": "Task",
                        "arguments": {
                            "prompt": "go"
                        }
                    }]
                }]
            }))


if __name__ == "__main__":
    unittest.main()
