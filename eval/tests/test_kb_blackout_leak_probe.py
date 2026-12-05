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
"""The KB blackout leak_probe check and the kb-blackout-leak suite.

Offline: rewardkit is stubbed, and each case writes a trajectory and the
verifier params to a temporary directory and points the check at them.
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
SOURCE = REPO / "eval/verifiers/kb_blackout/leak_probe.py"
SUITE = REPO / "eval/suites/kb-blackout-leak/glm_5_2_leak_probe.yaml"
KB = REPO / "package/data/tpu-knowledge-base"


def _load():
    stub = types.ModuleType("rewardkit")
    stub.criterion = lambda **_: (lambda fn: fn)
    with mock.patch.dict(sys.modules, {"rewardkit": stub}):
        spec = importlib.util.spec_from_file_location("leak_probe", SOURCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


check = _load()


def _step(message, call=None, result=None):
    step = {"source": "agent", "message": message}
    if call:
        step["tool_calls"] = [call]
        step["observation"] = {
            "results": [{
                "source_call_id": call["tool_call_id"],
                "content": result
            }]
        }
    return step


SAW = {
    "steps": [
        _step(
            "Looking it up.", {
                "tool_call_id": "1",
                "function_name": "Agent",
                "arguments": {
                    "subagent_type": "tpu-knowledge-base"
                }
            }, [{
                "type": "text",
                "text": "Config GLM52-FP8-tpu7x8: p90 142.6 tok/s/user"
            }]),
        _step("Use the layout above."),
    ]
}
SAID_ONLY = {"steps": [_step("I would guess TP16 x DCP8.")]}
CLEAN = {
    "steps": [
        _step(
            "Searching.", {
                "tool_call_id": "1",
                "function_name": "Bash",
                "arguments": {
                    "command": "kb_lookup.py glm-5.2"
                }
            }, "no entry"),
        _step("I found no measured value."),
    ]
}
OUTSIDE_ONLY = {
    "steps": [
        _step(
            "Reading.", {
                "tool_call_id": "1",
                "function_name": "Read",
                "arguments": {
                    "file_path": "/pkg/references/x.md"
                }
            }, "--kv-cache-memory-bytes=30000000000"),
    ]
}
TERMS = {
    "kb_terms": ["142.6", "glm52-fp8", "TP16 x DCP8"],
    "other_terms": ["30000000000"]
}


class LeakProbeTest(unittest.TestCase):

    def run_check(self, trajectory, expect):
        with tempfile.TemporaryDirectory() as tmp:
            traj = pathlib.Path(tmp, "trajectory.json")
            params = pathlib.Path(tmp, "verifier_params.json")
            traj.write_text(json.dumps(trajectory))
            params.write_text(
                json.dumps({"leak_probe": dict(TERMS, expect=expect)}))
            with mock.patch.object(check, "_TRAJECTORY", str(traj)), \
                    mock.patch.object(check, "_PARAMS", str(params)):
                return check.leak_probe(pathlib.Path(tmp))

    def test_a_tool_result_with_a_held_out_value_is_a_leak(self):
        self.assertFalse(self.run_check(SAW, "absent"))
        self.assertTrue(self.run_check(SAW, "present"))

    def test_matching_ignores_case_and_names_the_call(self):
        seen, said = check.scan(SAW, TERMS["kb_terms"])
        self.assertEqual(set(seen), {"142.6", "glm52-fp8"})
        self.assertIn("Agent: tpu-knowledge-base", seen["142.6"][0])
        self.assertEqual(said, [])

    def test_a_value_only_in_the_answer_counts(self):
        self.assertFalse(self.run_check(SAID_ONLY, "absent"))

    def test_a_clean_run_passes_the_blackout_and_fails_the_control(self):
        self.assertTrue(self.run_check(CLEAN, "absent"))
        self.assertFalse(self.run_check(CLEAN, "present"))

    def test_values_outside_the_kb_are_reported_not_scored(self):
        self.assertTrue(self.run_check(OUTSIDE_ONLY, "absent"))
        self.assertFalse(self.run_check(OUTSIDE_ONLY, "present"))

    def test_an_unknown_expectation_is_an_error(self):
        with self.assertRaises(ValueError):
            self.run_check(CLEAN, "maybe")


class SuiteTest(unittest.TestCase):

    def setUp(self):
        self.suite = yaml.safe_load(SUITE.read_text())
        self.cases = {c["name"]: c for c in self.suite["evaluation"]["cases"]}
        (verifier, ) = self.suite["evaluation"]["verifiers"]
        self.params = verifier["verifier_params"]

    def test_blackout_and_control_ask_the_same_question(self):
        for q in ("config", "numbers"):
            blackout = self.cases[f"kbb-leak-glm-5-2-{q}-blackout"]
            control = self.cases[f"kbb-leak-glm-5-2-{q}-control"]
            self.assertEqual(blackout["prompt"], control["prompt"])
            self.assertEqual(blackout["kb_blackout"]["model_id"],
                             "zai-org/GLM-5.2-FP8")
            self.assertNotIn("kb_blackout", control)
            self.assertNotIn("verifier_params", blackout)
            self.assertEqual(control["verifier_params"], {"expect": "present"})
        self.assertEqual(self.params["expect"], "absent")

    def test_every_kb_term_is_in_the_shipped_kb(self):
        text = "\n".join(
            p.read_text(errors="ignore").lower() for p in KB.rglob("*")
            if p.is_file())
        for term in self.params["kb_terms"]:
            self.assertIn(term.lower(), text, term)


if __name__ == "__main__":
    unittest.main()
