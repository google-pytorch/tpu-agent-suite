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

    def test_skills_follow_tools_and_agents_declare(self):
        # (unit, kind, services)
        cases = {
            # A shell alone doesn't mean an agent runs compute.
            "agent_with_shell": ({
                "tools": ["read", "shell"]
            }, "agent", set()),
            "agent_declares_compute": ({
                "tools": ["read", "shell"],
                "services": ["compute"]
            }, "agent", {"compute"}),
            "agent_declares_journal": ({
                "tools": ["read", "shell"],
                "services": ["journal"]
            }, "agent", {"journal"}),
            "agent_without_shell": ({
                "tools": ["read"]
            }, "agent", set()),
            # A skill that omits `tools` may use every tool.
            "skill_without_tools": ({
                "tools": []
            }, "skill", {"compute", "journal"}),
            # tpu-agent's frontmatter.
            "skill_with_shell": ({
                "tools": ["read", "shell"]
            }, "skill", {"compute", "journal"}),
            # tpu-troubleshoot's frontmatter: it leaves the shell out.
            "skill_without_shell": ({
                "tools": ["ask"]
            }, "skill", set()),
            "declared_opt_out": ({
                "tools": ["shell"],
                "services": []
            }, "skill", set()),
        }
        for name, (unit, kind, want) in cases.items():
            with self.subTest(name):
                self.assertEqual(services.resolve({
                    "name": "u",
                    **unit
                }, kind), want)

    def test_a_skill_that_lists_no_tools_has_a_shell(self):
        cases = [
            ([], "skill", True),
            (["read"], "skill", False),
            (["shell"], "skill", True),
            ([], "agent", False),
            (["shell"], "agent", True),
        ]
        for tools, kind, want in cases:
            with self.subTest(tools=tools, kind=kind):
                unit = {"name": "u", "tools": tools}
                self.assertEqual(services.has_shell(unit, kind), want)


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
    """Only units that use compute or the journal get its guidance."""

    COMPUTE_HEADING = "## Accelerator Compute Access"
    JOURNAL_HEADING = "## Session journal"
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
            with self.subTest(has_shell=has_shell):
                self.assertEqual("outlast your shell call" in text, has_shell)
                # Compute guidance waits for the agent to declare it.
                self.assertNotIn(self.COMPUTE_HEADING, text)
        self.worker["services"] = ["compute"]
        self.assertIn(self.COMPUTE_HEADING,
                      contract(self.manifest, self.worker, "claude-code"))

    def test_a_skill_twin_opts_in_the_way_its_skill_does(self):
        # The twin is the skill's frontmatter with its tools filled in.
        twin = {**self.skill, "tools": ["read", "shell"]}
        self.manifest["agents"].append(twin)
        text = prompt_contracts.agent_execution_contract(
            self.manifest, twin, "claude-code")
        self.assertIn(self.COMPUTE_HEADING, text)
        self.assertIn(self.JOURNAL_HEADING, text)

    def test_an_agent_gets_the_journal_only_when_it_declares_it(self):
        for declared, expected in ((None, False), (["journal"], True),
                                   (["compute"], False)):
            with self.subTest(services=declared):
                agent = {"name": "worker", "tools": ["shell"], "delegates": []}
                if declared is not None:
                    agent["services"] = declared
                text = prompt_contracts.agent_execution_contract(
                    self.manifest, agent, "claude-code")
                self.assertEqual(self.JOURNAL_HEADING in text, expected)

    def test_a_skill_gets_what_its_tools_allow_on_every_harness(self):
        # Codex and Antigravity can't enforce a skill's `tools`, but a skill
        # that leaves the shell out still gets neither section there.
        for extra, expected in (
            ({
                "tools": []
            }, True),
            ({
                "tools": ["read", "shell"]
            }, True),
            ({
                "tools": ["read"]
            }, False),
            ({
                "tools": [],
                "services": []
            }, False),
        ):
            for harness in ("claude-code", "codex", "antigravity"):
                with self.subTest(skill=extra, harness=harness):
                    skill = {"name": "entry", "delegates": [], **extra}
                    text = prompt_contracts.skill_package_contract(
                        self.manifest, skill, harness)
                    self.assertEqual(self.COMPUTE_HEADING in text, expected)
                    self.assertEqual(self.JOURNAL_HEADING in text, expected)

    def test_the_environment_pointer_follows_the_delegation_tree(self):
        contract = prompt_contracts.skill_package_contract
        self.assertNotIn(self.ENVIRONMENT_LINE,
                         contract(self.manifest, self.skill, "claude-code"))
        self.worker["tools"].append("shell")
        self.worker["services"] = ["compute"]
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
        # The worker has no shell, and compute without shell fails verify,
        # so the advice includes the shell.
        self.assertIn(
            "give it the `shell` tool and add `compute` to its `services`",
            findings[0].detail)

    def test_lint_counts_a_skill_without_tools_as_having_a_shell(self):
        pkg_dir = self._create_valid_package()
        # The command sits in a reference, which lint reads only for a unit
        # that has a shell.
        ref = pkg_dir / "references" / "probe.md"
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text("```bash\n{{runtime}} compute inspect\n```\n",
                       encoding="utf-8")
        skill = pkg_dir / "skills" / "entry" / "SKILL.md"
        skill.write_text(skill.read_text(encoding="utf-8").replace(
            "delegates:\n", "services: []\nreferences:\n"
            "  - references/probe.md\ndelegates:\n", 1),
                         encoding="utf-8")
        findings = lint.check_compute_opt_in(
            pkg_dir, package_loader.load_package(pkg_dir))
        self.assertEqual([(f.agent, f.file) for f in findings],
                         [("entry", "references/probe.md")])
        self.assertIn("Either add `compute` to its `services`",
                      findings[0].detail)
        self.assertNotIn("shell", findings[0].detail)

    def test_lint_asks_a_shell_agent_to_declare_compute_its_reference_runs(
            self):
        pkg_dir = self._create_valid_package()
        # The default native tools catalog includes the shell.
        manifest = self._read_manifest(pkg_dir)
        del manifest["native_tools"]
        self._write_manifest(pkg_dir, manifest)
        ref = pkg_dir / "references" / "probe.md"
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text("```bash\n{{runtime}} compute run --code job.py\n```\n",
                       encoding="utf-8")
        self._edit_worker(
            pkg_dir, "delegates: []\n",
            "delegates: []\nreferences:\n  - references/probe.md\n")
        # Without a shell the worker shares the reference with a delegate
        # that runs the command, so the reference isn't its own.
        self.assertEqual(
            lint.check_compute_opt_in(pkg_dir,
                                      package_loader.load_package(pkg_dir)),
            [])
        self._edit_worker(pkg_dir, "  - write\n", "  - write\n  - shell\n")
        findings = lint.check_compute_opt_in(
            pkg_dir, package_loader.load_package(pkg_dir))
        self.assertEqual([(f.agent, f.file, f.line) for f in findings],
                         [("worker", "references/probe.md", 2)])
        self.assertIn("Either add `compute` to its `services`",
                      findings[0].detail)
        self.assertNotIn("shell", findings[0].detail)


if __name__ == "__main__":
    unittest.main()
