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
"""Tests for shared-service opt-in (`framework.builder.services`)."""

import unittest

from framework import lint, utils
from framework.builder import (package_loader, prompt_contracts, services,
                               verify)
from framework.tests.builder import helpers


class TestResolve(unittest.TestCase):

    def test_services_follow_tools_unless_declared(self):
        # (unit, kind, harness, services)
        cases = {
            "agent_with_shell": ({
                "tools": ["read", "shell"]
            }, "agent", None, {"compute"}),
            "agent_without_shell": ({
                "tools": ["read"]
            }, "agent", None, set()),
            # A skill that omits `tools` may use every tool.
            "skill_without_tools": ({
                "tools": []
            }, "skill", None, {"compute"}),
            # Claude Code limits a skill's tools; Codex cannot.
            "skill_limited": ({
                "tools": ["read"]
            }, "skill", "claude-code", set()),
            "skill_unlimited_harness": ({
                "tools": ["read"]
            }, "skill", "codex", {"compute"}),
            "declared_opt_out": ({
                "tools": ["shell"],
                "services": []
            }, "agent", None, set()),
        }
        for name, (unit, kind, harness, want) in cases.items():
            with self.subTest(name):
                self.assertEqual(
                    services.resolve({
                        "name": "u",
                        **unit
                    }, kind, harness), want)


class TestCheckDeclared(unittest.TestCase):

    def test_a_bad_declaration_fails(self):
        for declared, tools, error in (
            (["compute"], ["read"], "needs the shell tool"),
            (["gpu"], ["shell"], "unknown services"),
            (["compute", "compute"], ["shell"], "more than once"),
        ):
            with self.subTest(declared=declared):
                with self.assertRaisesRegex(utils.TpuAgentSuiteError, error):
                    services.check_declared(
                        {
                            "name": "a",
                            "tools": tools,
                            "services": declared
                        }, "agent")
        # A skill that delegates to nothing gets no contract to add them to.
        with self.assertRaisesRegex(utils.TpuAgentSuiteError,
                                    "delegates to nothing"):
            services.check_declared(
                {
                    "name": "s",
                    "tools": [],
                    "delegates": [],
                    "services": ["compute"]
                }, "skill")


class TestContracts(unittest.TestCase):
    """Only units that use compute get its guidance."""

    COMPUTE_HEADING = "## Accelerator Compute Access"
    ENVIRONMENT_LINE = "- Read `.tpu-agent-suite/environment.json`"

    def setUp(self):
        self.worker = {"name": "worker", "tools": ["read"], "delegates": []}
        self.skill = {
            "name": "entry",
            "tools": ["read"],
            "delegates": ["worker"]
        }
        self.manifest = {
            "name": "pkg",
            "version": "1.0.0",
            "skills": [self.skill],
            "agents": [self.worker],
        }

    def test_an_agent_gets_shell_guidance_only_with_a_shell(self):
        contract = prompt_contracts.agent_execution_contract
        for has_shell in (False, True):
            if has_shell:
                self.worker["tools"].append("shell")
            text = contract(self.manifest, self.worker, "claude-code")
            for guidance in (self.COMPUTE_HEADING, "outlast your shell call"):
                with self.subTest(has_shell=has_shell, guidance=guidance):
                    self.assertEqual(guidance in text, has_shell)

    def test_the_environment_pointer_follows_the_delegation_tree(self):
        contract = prompt_contracts.skill_package_contract
        self.assertNotIn(self.ENVIRONMENT_LINE,
                         contract(self.manifest, self.skill, "claude-code"))
        self.worker["tools"].append("shell")
        text = contract(self.manifest, self.skill, "claude-code")
        self.assertIn(self.ENVIRONMENT_LINE, text)
        # The skill itself still has no shell, so no compute section.
        self.assertNotIn(self.COMPUTE_HEADING, text)


class TestPackageChecks(helpers.CompilerTestCase):

    def test_verify_rejects_a_service_the_agent_cannot_use(self):
        pkg_dir = self._create_valid_package()
        self._edit_worker(pkg_dir, "delegates: []\n",
                          "delegates: []\nservices:\n  - compute\n")
        with self.assertRaisesRegex(utils.TpuAgentSuiteError,
                                    "agent worker declares service"):
            verify.verify_package(pkg_dir)

    def test_lint_flags_only_a_code_block_running_compute(self):
        pkg_dir = self._create_valid_package()
        self._edit_worker(
            pkg_dir, "Work.", "Work.\n\nThe delegate runs"
            " `{{runtime}} compute inspect`.\n\n```bash\n"
            "{{runtime}} compute job list\n```\n")
        manifest = package_loader.load_package(pkg_dir)
        findings = lint.check_compute_opt_in(pkg_dir, manifest)
        lines = (pkg_dir / "agents" / "worker.md").read_text().splitlines()
        block_line = lines.index("{{runtime}} compute job list") + 1
        self.assertEqual([(f.agent, f.line) for f in findings],
                         [("worker", block_line)])


if __name__ == "__main__":
    unittest.main()
