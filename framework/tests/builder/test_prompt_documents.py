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
"""Tests for checking and explaining the prompt documents."""

from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import unittest
from unittest import mock

from framework import prompt_text
from framework.builder import dist_assets, prompt_contracts, prompt_documents

MANIFEST = {
    "name": "pkg",
    "version": "1.0.0",
    "skills": [{
        "name": "entry",
        "tools": [],
        "delegates": ["worker"]
    }],
    "agents": [{
        "name": "worker",
        "tools": ["read"],
        "delegates": []
    }],
}


class CheckTest(unittest.TestCase):

    def write(self, text: str) -> pathlib.Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = pathlib.Path(tmp.name) / "contract.md"
        path.write_text(text, encoding="utf-8")
        return path

    def test_shipped_documents_pass(self):
        prompt_documents.check_documents()
        self.assertEqual(prompt_documents.unused_tags_and_values(), [])

    def test_each_harness_with_subagents_needs_a_delegation_block(self):
        path = self.write("<!-- requires: delegates, codex -->\n- Wait.\n")
        contract = dataclasses.replace(prompt_contracts.CONTRACT, path=path)
        with mock.patch.object(prompt_documents, "DOCUMENTS", (contract, )):
            with self.assertRaisesRegex(
                    prompt_text.PromptTextError,
                    "no `requires: delegates, <harness>` block for antigravity,"
                    " claude-code;"):
                prompt_documents.check_documents()

    def test_reports_unused_tags_and_values(self):
        memory = dist_assets.MEMORY
        extra = dataclasses.replace(memory,
                                    tags=memory.tags | {"spare"},
                                    values=memory.values | {"spare_value"})
        with mock.patch.object(prompt_documents, "DOCUMENTS", (extra, )):
            self.assertEqual(prompt_documents.unused_tags_and_values(), [
                "memory.md: tag `spare` is never used",
                "memory.md: value `spare_value` is never used",
            ])


class HeartbeatTest(unittest.TestCase):

    def test_needs_an_idle_limit(self):
        read = prompt_contracts._read_unit(MANIFEST, MANIFEST["skills"][0],
                                           "skill", "antigravity")
        heartbeat = prompt_contracts._TAGS["heartbeat"]
        self.assertTrue(heartbeat(read))
        self.assertFalse(
            heartbeat(dataclasses.replace(read, idle_limit_s=None)))


class SequentialDelegationTest(unittest.TestCase):
    """Nested agents always delegate one at a time; only a root may not."""

    NESTED_RULE = "Run one delegation at a time: wait for each subagent's result"
    ROOT_RULE = "unless a reference you follow says to run some in parallel"
    MANIFEST = {
        "name":
        "pkg",
        "version":
        "1.0.0",
        "skills": [{
            "name": "entry",
            "tools": [],
            "delegates": ["worker"]
        }],
        "agents": [
            # The skill's agent twin, which a run can start from: a root.
            {
                "name": "entry",
                "tools": [],
                "delegates": ["worker"]
            },
            {
                "name": "worker",
                "tools": ["read"],
                "delegates": ["helper"]
            },
            {
                "name": "helper",
                "tools": ["read"],
                "delegates": []
            },
        ],
    }

    def contract(self, name: str, kind: str = "agent") -> str:
        units = self.MANIFEST["skills" if kind == "skill" else "agents"]
        unit = next(u for u in units if u["name"] == name)
        build = (prompt_contracts.skill_package_contract if kind == "skill"
                 else prompt_contracts.agent_execution_contract)
        return build(self.MANIFEST, unit, "claude-code")

    def test_a_nested_agent_that_delegates_gets_the_strict_rule(self):
        text = self.contract("worker")
        self.assertIn(self.NESTED_RULE, text)
        self.assertNotIn(self.ROOT_RULE, text)

    def test_a_root_gets_the_rule_with_the_reference_exception(self):
        for name, kind in (("entry", "skill"), ("entry", "agent")):
            with self.subTest(kind=kind):
                text = self.contract(name, kind)
                self.assertIn(self.ROOT_RULE, text)
                self.assertNotIn(self.NESTED_RULE, text)

    def test_an_agent_that_does_not_delegate_gets_neither(self):
        text = self.contract("helper")
        self.assertNotIn(self.NESTED_RULE, text)
        self.assertNotIn(self.ROOT_RULE, text)


class ExplainTest(unittest.TestCase):

    def test_lists_blocks_then_rendered_text(self):
        text = prompt_documents.explain(None, MANIFEST, "worker", "codex")
        self.assertIn(
            "== contract.md: agent worker on codex\n"
            "contract.md:L1  requires: agent\n", text)
        self.assertIn("## Generated execution contract", text)
        self.assertIn("== memory.md: workspace memory blocks on codex", text)
        self.assertNotIn("rules file", text)
        self.assertIn("session-start.md:L1  always", text)

    def test_shows_the_rules_file_where_the_harness_has_one(self):
        text = prompt_documents.explain(None, MANIFEST, "entry", "antigravity")
        self.assertIn("== contract.md: skill entry on antigravity", text)
        self.assertIn("== memory.md: rules file on antigravity", text)

    def test_unknown_unit(self):
        with self.assertRaisesRegex(prompt_text.PromptTextError,
                                    "no skill or agent named 'nope'"):
            prompt_documents.explain(None, MANIFEST, "nope", "codex")


if __name__ == "__main__":
    unittest.main()
