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
"""Tests for the tpu-optimization-proposer request and result contract."""

from __future__ import annotations

import pathlib
import sys
import unittest

_PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
_REPO_ROOT = _PACKAGE_ROOT.parent

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from framework import agent_contracts, compiler, jsonio, utils  # noqa: E402

REQUEST = "schemas/proposer-request.json"
RESULT = "schemas/proposer-result.json"


class TestProposerSchemas(unittest.TestCase):
    """The proposer-request / proposer-result pair: propose, plan and training."""

    @classmethod
    def setUpClass(cls):
        cls.request = jsonio.load_json(_PACKAGE_ROOT / REQUEST)
        cls.result = jsonio.load_json(_PACKAGE_ROOT / RESULT)

    def _result_errors(self, payload: dict) -> list[str]:
        """Both halves the SubagentStop hook applies: shape, then status."""
        return (utils.validate_instance(payload, self.result) +
                agent_contracts.check_status_payload(self.result, payload))

    def test_schemas_are_registered(self):
        registered = set(compiler.load_package(_PACKAGE_ROOT)["schemas"])
        for rel in (REQUEST, RESULT):
            with self.subTest(schema=rel):
                self.assertIn(rel, registered)

    def test_schema_definitions_are_structurally_valid(self):
        for rel, schema in ((REQUEST, self.request), (RESULT, self.result)):
            with self.subTest(schema=rel):
                self.assertEqual(utils.validate_schema_definition(schema), [])

    def test_examples_validate(self):
        for rel, schema in ((REQUEST, self.request), (RESULT, self.result)):
            examples = schema.get("examples", [])
            self.assertTrue(examples, f"{rel} has no examples")
            for i, example in enumerate(examples):
                with self.subTest(schema=rel, example=i):
                    self.assertEqual(utils.validate_instance(example, schema),
                                     [])
                    self.assertEqual(
                        agent_contracts.check_status_payload(schema, example),
                        [])

    def test_every_status_has_an_example(self):
        statuses = {e["status"] for e in self.result["examples"]}
        self.assertEqual(statuses,
                         set(self.result["properties"]["status"]["enum"]))

    def test_proposed_without_its_fields_fails(self):
        proposed = next(e for e in self.result["examples"]
                        if e["status"] == "proposed")
        for field in self.result["status_requires"]["proposed"]:
            with self.subTest(field=field):
                payload = {k: v for k, v in proposed.items() if k != field}
                self.assertTrue(self._result_errors(payload))

    def test_planned_owes_the_plan(self):
        planned = next(e for e in self.result["examples"]
                       if e["status"] == "planned")
        self.assertEqual(self._result_errors(planned), [])
        self.assertTrue(
            self._result_errors({
                k: v
                for k, v in planned.items() if k != "plan"
            }))

    def test_training_owes_its_training_block(self):
        trained = next(e for e in self.result["examples"]
                       if e["status"] == "training_proposed")
        self.assertEqual(self._result_errors(trained), [])
        self.assertTrue(
            self._result_errors({
                k: v
                for k, v in trained.items() if k != "training"
            }))

    def test_invalid_input_names_what_is_missing(self):
        bad = next(e for e in self.result["examples"]
                   if e["status"] == "invalid_input")
        self.assertEqual(self._result_errors(bad), [])
        self.assertTrue(
            self._result_errors({
                k: v
                for k, v in bad.items() if k != "missing"
            }))
        self.assertNotIn("needs_input",
                         self.result["properties"]["status"]["enum"])

    def test_failed_owes_nothing_beyond_the_base_fields(self):
        self.assertNotIn("failed", self.result["status_requires"])

    def test_run_id_has_the_run_namespace_shape(self):
        ok = next(e for e in self.result["examples"])
        self.assertEqual(self._result_errors(ok), [])
        self.assertTrue(self._result_errors(dict(ok, run_id="run-1")))

    def test_candidates_are_closed(self):
        proposed = next(e for e in self.result["examples"]
                        if e["status"] == "proposed")
        cand = dict(proposed["candidates"][0], unexpected=1)
        self.assertTrue(self._result_errors(dict(proposed, candidates=[cand])))

    def test_candidates_carry_the_keys_propose_writes(self):
        # propose.py adds scope on every candidate, expected_gain_pct on a
        # hypothesis candidate and gate_warnings when a gate warns; the agent
        # copies candidates verbatim, so the closed schema must allow them.
        proposed = next(e for e in self.result["examples"]
                        if e["status"] == "proposed")
        cand = dict(proposed["candidates"][0],
                    scope="mesh",
                    expected_gain_pct=4.0,
                    gate_warnings=["w4a8_requires_fused_ep: warning"])
        self.assertEqual(
            self._result_errors(dict(proposed, candidates=[cand])), [])

    def test_request_accepts_optional_sol_sweep(self):
        req = dict(self.request["examples"][0],
                   sol_sweep="/runs/x/artifacts/roofline/sol_e2e_sweep.json")
        self.assertEqual(utils.validate_instance(req, self.request), [])


if __name__ == "__main__":
    unittest.main()
