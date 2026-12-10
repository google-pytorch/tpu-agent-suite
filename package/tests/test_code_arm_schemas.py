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
"""Tests for the tpu-code-arm request and result contracts."""

from __future__ import annotations

import copy
import pathlib
import sys
import unittest

_PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
_REPO_ROOT = _PACKAGE_ROOT.parent

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from framework import agent_contracts, jsonio, utils  # noqa: E402

REQUEST = "schemas/code-arm-request.json"
RESULT = "schemas/code-arm-result.json"


def _load(rel: str) -> dict:
    return jsonio.load_json(_PACKAGE_ROOT / rel)


def _errors(payload: dict, schema: dict) -> list[str]:
    """Both halves the SubagentStop hook applies: shape, then status."""
    return (utils.validate_instance(payload, schema) +
            agent_contracts.check_status_payload(schema, payload))


def _example(schema: dict, status: str) -> dict:
    return next(e for e in schema["examples"] if e["status"] == status)


class TestCodeArmSchemas(unittest.TestCase):
    """The code-arm pair."""

    def test_examples_validate(self):
        for rel in (REQUEST, RESULT):
            schema = _load(rel)
            for i, example in enumerate(schema["examples"]):
                with self.subTest(schema=rel, example=i):
                    self.assertEqual(_errors(example, schema), [])

    def test_request_requires_exactly_one_mode(self):
        """A request must pass either legacy {checkout, repo} or hc, never neither or mixed."""
        schema = _load(REQUEST)
        legacy = copy.deepcopy(schema["examples"][0])
        hc = copy.deepcopy(schema["examples"][1])

        # Legacy mode still permits omitting stack_head.plugin (stack at base).
        legacy_at_base = copy.deepcopy(legacy)
        del legacy_at_base["stack_head"]["plugin"]
        self.assertEqual(utils.validate_instance(legacy_at_base, schema), [])

        no_checkout = copy.deepcopy(legacy)
        del no_checkout["checkout"]
        self.assertNotEqual(utils.validate_instance(no_checkout, schema), [])

        mixed = copy.deepcopy(legacy)
        mixed["hc"] = hc["hc"]
        self.assertNotEqual(utils.validate_instance(mixed, schema), [])

        hc_plus_plugin = copy.deepcopy(hc)
        hc_plus_plugin["stack_head"]["plugin"] = legacy["stack_head"]["plugin"]
        self.assertNotEqual(utils.validate_instance(hc_plus_plugin, schema),
                            [])

        hc_plus_checkout = copy.deepcopy(hc)
        hc_plus_checkout["checkout"] = legacy["checkout"]
        self.assertNotEqual(utils.validate_instance(hc_plus_checkout, schema),
                            [])

        bad_wt = copy.deepcopy(hc)
        bad_wt["hc"]["worktree"]["id"] = "bad-id"
        self.assertNotEqual(utils.validate_instance(bad_wt, schema), [])

    def test_changed_owes_matching_outputs_review_and_one_commit_ref(self):
        """Only the oneOf branches enforce these; status_requires cannot."""
        schema = _load(RESULT)
        legacy = copy.deepcopy(_example(schema, "changed"))
        hc_changed = copy.deepcopy(
            next(e for e in schema["examples"]
                 if e["status"] == "changed" and "candidate_id" in e))

        for base in (legacy, hc_changed):
            mismatched = copy.deepcopy(base)
            mismatched["evidence"]["outputs_match"] = False
            self.assertNotEqual(_errors(mismatched, schema), [])
            unreviewed = copy.deepcopy(base)
            del unreviewed["evidence"]["review"]
            self.assertNotEqual(_errors(unreviewed, schema), [])

        neither = copy.deepcopy(hc_changed)
        del neither["candidate_id"]
        self.assertNotEqual(_errors(neither, schema), [])

        both = copy.deepcopy(legacy)
        both["candidate_id"] = 2
        self.assertNotEqual(_errors(both, schema), [])

        both_no_commits = copy.deepcopy(both)
        del both_no_commits["evidence"]["commits"]
        self.assertNotEqual(_errors(both_no_commits, schema), [])

        hc_with_commits = copy.deepcopy(hc_changed)
        hc_with_commits["evidence"]["commits"] = legacy["evidence"]["commits"]
        self.assertNotEqual(_errors(hc_with_commits, schema), [])


if __name__ == "__main__":
    unittest.main()
