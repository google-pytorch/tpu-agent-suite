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
"""Tests for per-harness translation, hooks, prompt contracts and archives."""

import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

# Imports below follow this sys.path setup, so the file runs directly.
# ruff: noqa: E402
REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from framework import compiler, harnesses, jsonio, utils
from framework.builder import (harness_rules, hook_config, output_checks,
                               package_checks, package_discovery,
                               package_loader, prompt_contracts, translators,
                               verify)
from framework.harnesses.codex import build as codex_build
from framework.tests.builder import helpers

Path = pathlib.Path


class TestHarnessTranslation(helpers.CompilerTestCase):
    """Translating a package for each harness."""

    def test_compose_package_subcommand(self):
        pkg_dir = self._create_valid_package()
        out_file = self.temp_dir / "composed" / "package.release.json"
        ret = compiler.main(
            ["compose", str(pkg_dir), "--output",
             str(out_file)])
        self.assertEqual(ret, 0)
        written = json.loads(out_file.read_text(encoding="utf-8"))
        self.assertEqual(written["name"], "valid-pkg")
        self.assertEqual([t["name"] for t in written["script_tools"]],
                         ["custom_runner"])

    def test_unrestricted_skill_twin_agent_gets_full_tools(self):
        pkg_dir = self._create_valid_package()
        manifest = self._read_manifest(pkg_dir)
        del manifest["native_tools"]
        self._write_manifest(pkg_dir, manifest)
        for harness in ("codex", "claude-code"):
            translators.translate(pkg_dir, harness, self.temp_dir / harness)
        entry_toml = (self.temp_dir / "codex" / "agents" /
                      "entry.toml").read_text(encoding="utf-8")
        self.assertIn('sandbox_mode = "danger-full-access"', entry_toml)
        self.assertIn("## Session journal", entry_toml)
        claude_build = jsonio.load_json(self.temp_dir / "claude-code" /
                                        "tpu-agent-suite-build.json")
        self.assertIsNone(claude_build["skill_allowed_tools"]["entry"])
        self.assertIn("shell", claude_build["agent_tools"]["entry"])


class TestEmittedOutputCheck(helpers.CompilerTestCase):
    """`translate` refuses output a harness would not load as declared."""

    def _translated(self, harness: str = "claude-code") -> Path:
        pkg_dir = self._create_valid_package()
        output = self.temp_dir / harness
        translators.translate(pkg_dir, harness, output)
        self.manifest = package_loader.load_package(pkg_dir)
        return output

    def test_clean_translation_passes(self):
        for harness in ("claude-code", "antigravity", "codex"):
            with self.subTest(harness=harness):
                output_checks.check_emitted_output(self._translated(harness),
                                                   self.manifest)

    def test_rejects_frontmatter_a_strict_loader_cannot_parse(self):
        output = self._translated()
        agent = output / "agents" / "worker.md"
        text = agent.read_text(encoding="utf-8")
        self.assertIn("\ndescription: Worker\n", text)
        agent.write_text(text.replace("description: Worker",
                                      "description: Worker: does work", 1),
                         encoding="utf-8")
        with self.assertRaisesRegex(utils.TpuAgentSuiteError,
                                    r"agents/worker\.md: does not parse"):
            output_checks.check_emitted_output(output, self.manifest)

    def test_rejects_a_description_that_reads_back_changed(self):
        output = self._translated()
        skill = output / "skills" / "entry" / "SKILL.md"
        text = skill.read_text(encoding="utf-8")
        skill.write_text(text.replace("Entry description", "Entry", 1),
                         encoding="utf-8")
        with self.assertRaisesRegex(utils.TpuAgentSuiteError,
                                    r"SKILL\.md: description reads back"):
            output_checks.check_emitted_output(output, self.manifest)

    def test_rejects_a_dropped_agent_and_bad_toml_or_json(self):
        output = self._translated("codex")
        (output / "agents" / "worker.toml").unlink()
        (output / "broken.toml").write_text('a = "unterminated',
                                            encoding="utf-8")
        (output / "broken.json").write_text("{", encoding="utf-8")
        with self.assertRaises(utils.TpuAgentSuiteError) as caught:
            output_checks.check_emitted_output(output, self.manifest)
        message = str(caught.exception)
        self.assertIn("agents not emitted under any agents/ directory: worker",
                      message)
        self.assertIn("broken.toml: does not parse", message)
        self.assertIn("broken.json: does not parse", message)

    def test_rejects_a_dropped_skill(self):
        output = self._translated("antigravity")
        (output / "skills" / "entry" / "SKILL.md").unlink()
        with self.assertRaisesRegex(
                utils.TpuAgentSuiteError,
                r"skills not emitted as any skills/<name>/SKILL\.md: entry"):
            output_checks.check_emitted_output(output, self.manifest)

    def test_translate_fails_on_frontmatter_that_does_not_parse(self):
        """`translate` runs the check itself, not only callers that ask."""
        pkg_dir = self._create_valid_package()
        bad = "---\nname: worker\ndescription: Worker: does work\n---\n\n"
        build = harnesses.require("claude-code").build
        with mock.patch.object(type(build), "frontmatter", return_value=bad):
            with self.assertRaisesRegex(utils.TpuAgentSuiteError,
                                        r"agents/worker\.md: does not parse"):
                translators.translate(pkg_dir, "claude-code",
                                      self.temp_dir / "out")


class TestDelegationContract(helpers.CompilerTestCase):
    """How each harness is told to delegate, or that it cannot."""

    def test_build_info_publishes_the_delegation_graph_and_its_cap(self):
        """The graph the build walked is readable at runtime.

        Admission checks a *request* against the same edges the build
        checked the package against. Before this they survived only as
        prompt text, and depth only as the harness's spawn limit.
        """
        pkg_dir = self._create_valid_package()
        out = self.temp_dir / "dist_delegation_graph"
        translators.translate(pkg_dir, "claude-code", out)
        build_info = json.loads(
            (out / "tpu-agent-suite-build.json").read_text(encoding="utf-8"))
        delegation = build_info["delegation"]
        self.assertEqual(delegation["max_depth"],
                         package_checks.MAX_DELEGATION_DEPTH)
        # Every agent and every skill is a node: a request with no parent
        # comes from a skill, which is a root of the graph.
        for skill in package_loader.load_package(pkg_dir).get("skills", []):
            self.assertEqual(delegation["graph"][skill["name"]],
                             list(skill.get("delegates", [])))
        for agent in package_loader.load_package(pkg_dir).get("agents", []):
            self.assertEqual(delegation["graph"][agent["name"]],
                             list(agent.get("delegates", [])))
        skills = package_loader.load_package(pkg_dir).get("skills", [])
        self.assertEqual(
            delegation["roots"],
            sorted({d
                    for skill in skills
                    for d in skill.get("delegates", [])}))

    def test_unknown_harness_delegation_is_a_build_error(self):
        """A harness with no declared mechanism must fail the build.

        Otherwise it would ship routing instructions its runtime cannot honor.
        """
        with self.assertRaises(utils.TpuAgentSuiteError) as ctx:
            harness_rules.delegation_tool_for("no-such-harness", ["worker"])
        self.assertIn("no delegation mechanism", str(ctx.exception))


class TestBuiltinTokens(helpers.CompilerTestCase):
    """Built-in tool tokens and the ask token."""

    def test_only_a_skill_may_hold_ask(self):
        """An agent granted `ask` would call a tool nobody answers.

        Its caller is blocked on the result, so the question reaches no one.
        Caught at build time because at run time it fails silently.
        """
        pkg_dir = self._create_valid_package()
        # The fixture declares its own native tools rather than the shipped
        # catalog, so `ask` has to exist before an agent can name it.
        manifest = self._read_manifest(pkg_dir)
        manifest["native_tools"].append({
            "name": "ask",
            "visibility": "external",
            "action_level": {
                "effect": "read",
                "scope": "session"
            },
        })
        self._write_manifest(pkg_dir, manifest)
        self._edit_worker(pkg_dir, "tools:\n", "tools:\n  - ask\n")
        with self.assertRaises(utils.TpuAgentSuiteError) as caught:
            package_loader.load_package(pkg_dir)
        message = str(caught.exception)
        self.assertIn("only a skill may hold", message)
        self.assertIn("needs_input", message)


class TestSkillToolRestriction(helpers.CompilerTestCase):
    """A skill's `tools` limit and how each harness enforces it."""

    def test_unclassified_harness_cannot_build_a_restricted_skill(self):
        skill = {"name": "entry", "tools": ["read"]}
        with self.assertRaisesRegex(utils.TpuAgentSuiteError,
                                    "no skill tool restriction mode"):
            hook_config.warn_if_skill_tools_ignored(skill, "no-such-harness")


class TestHookTranslation(helpers.CompilerTestCase):
    """Translating declared hooks into each harness's config."""

    def test_matchers_on_an_event_with_nothing_to_match_are_rejected(self):
        """Only a tool or a subagent can be matched.

        Matchers on any other event used to leave the compiler reusing the
        previous hook's matcher, and the runtime then skipped every fire of
        the hook: it never ran, and nothing said so.
        """
        pkg_dir = self._create_valid_package()
        manifest = self._read_manifest(pkg_dir)
        hook = {"matchers": ["worker"], "command": "true"}
        manifest["hooks"] = [
            {
                **hook, "name": "on-subagent",
                "event": "SubagentStop"
            },
            {
                **hook, "name": "on-loop",
                "event": "Stop"
            },
        ]
        self._write_manifest(pkg_dir, manifest)
        with self.assertRaisesRegex(utils.TpuAgentSuiteError,
                                    "'on-loop' declares matchers"):
            verify.verify_package(pkg_dir)
        with self.assertRaisesRegex(utils.TpuAgentSuiteError,
                                    "'on-loop' declares matchers"):
            hook_config.build_harness_hooks_config("valid-pkg", manifest,
                                                   "antigravity")

    def test_translate_hooks_all_harnesses(self):
        pkg_dir = self._create_valid_package()
        manifest = self._read_manifest(pkg_dir)
        manifest["hooks"] = [{
            "name": "guard",
            "event": "PreToolUse",
            "matchers": ["read", "write", "shell"],
            "action": "script:scripts/custom.py",
            "args": ["--strict", "param with space"],
            "timeout": 5,
        }, {
            "name": "tracker",
            "event": "PostToolUse",
            "command": "python3 track.py",
            "args": ["msg with space"],
        }, {
            "name": "verify",
            "event": "SubagentStop",
            "matchers": ["worker"],
            "command": "true",
        }, {
            "name": "init",
            "event": "SessionStart",
            "command": "true",
        }]
        self._write_manifest(pkg_dir, manifest)
        hooks = {}
        for harness, rel in (("claude-code", ".claude-plugin/hooks.json"),
                             ("antigravity",
                              "hooks.json"), ("codex", ".codex/hooks.json")):
            translators.translate(pkg_dir, harness, self.temp_dir / harness)
            hooks[harness] = jsonio.load_json(self.temp_dir / harness / rel)

        guard = hooks["claude-code"]["guard"]["PreToolUse"][0]
        self.assertEqual(guard["matcher"], "Read|Write|Bash")
        # Arguments follow the script after `--`, or join the command, each
        # shell-quoted so one with a space stays one argument.
        self.assertEqual(
            guard["hooks"][0]["command"],
            hook_config.fail_safe_hook_command(
                "python3 ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/framework/runtime.py hook-dispatch "
                "--harness claude-code --package valid-pkg@1.0.0 --hook guard "
                "--event PreToolUse --timeout 5 --on-failure deny --script scripts/custom.py "
                "-- --strict 'param with space'", "guard", "deny",
                "PreToolUse"))
        self.assertIn(
            "--command " +
            shlex.quote("python3 track.py " + shlex.quote("msg with space")),
            hooks["claude-code"]["tracker"]["PostToolUse"][0]["hooks"][0]
            ["command"])
        # The harness outwaits dispatch's own --timeout, so dispatch's verdict
        # on a hung hook reaches the harness instead of being killed with it.
        self.assertEqual(guard["hooks"][0]["timeout"],
                         5 + hook_config.HOOK_DISPATCH_HEADROOM_S)
        # A background subagent delivers through the injected SubagentHandback
        # tool, so the SubagentStop body is also registered on that call, with
        # the subagent matcher moved into the command.
        handback = hooks["claude-code"]["verify"]["PreToolUse"][0]
        self.assertEqual(handback["matcher"], "SubagentHandback")
        self.assertIn("--handback-event PreToolUse --matcher worker",
                      handback["hooks"][0]["command"])

        antigravity = hooks["antigravity"]
        self.assertEqual(antigravity["guard"]["PreToolUse"][0]["matcher"],
                         "view_file|write_to_file|run_command")
        self.assertIn("--matcher worker",
                      antigravity["verify"]["Stop"][0]["command"])
        # No SessionStart there: a flat PreInvocation handler, since a matcher
        # group would make it silently never fire.
        self.assertNotIn("matcher", antigravity["init"]["PreInvocation"][0])
        # Codex has no `read` tool: it falls through to the canonical name.
        self.assertEqual(hooks["codex"]["hooks"]["PreToolUse"][0]["matcher"],
                         "read|Write|Bash")
        plan = jsonio.load_json(self.temp_dir / "codex" /
                                "tpu-agent-suite-install.json")
        self.assertIn(
            {
                "path": ".codex/config.toml",
                "section": "features",
                "key": "hooks",
                "value": True,
            }, plan["toml_sets"])

    def test_hooks_validation_errors(self):
        pkg_dir = self._create_valid_package()
        manifest = self._read_manifest(pkg_dir)
        pre = {"name": "h", "event": "PreToolUse"}
        script = {**pre, "action": "script:scripts/custom.py"}
        for expected_error, hooks in (
            ("duplicate hook name", [{
                **pre, "command": "true"
            }, {
                **pre, "event": "PostToolUse",
                "command": "true"
            }]),
            ("script file does not exist", [{
                **pre, "action":
                "script:scripts/absent.py"
            }]),
            ("is not one of", [{
                **pre, "event": "InvalidEvent",
                "command": "true"
            }]),
                # Per-session hook state lives at
                # sessions/<id>.contexts/<name>.json, so "a:b" and "a_b"
                # would share one file.
            ("does not match", [{
                **pre, "name": "bad:name",
                "command": "true"
            }]),
                # start-run rebinds the session to a fresh run namespace; per
                # tool call it would orphan the artifacts of the run it
                # replaced.
            ("cannot be attached to event 'PreToolUse'", [{
                **pre, "action":
                "builtin:start-run"
            }]),
            ("must specify either an 'action' or 'command'", [pre]),
            ("cannot specify both 'action' and 'command'", [{
                **script, "command":
                "true"
            }]),
            ("action must start with 'script:'", [{
                **pre, "action":
                "scripts/custom.py"
            }]),
            ("on_failure: value is not one of ['deny', 'allow']", [{
                **script, "on_failure":
                "maybe"
            }]),
            ("below minimum", [{
                **script, "timeout": 0
            }]),
        ):
            with self.subTest(expected_error):
                self._write_manifest(pkg_dir, {**manifest, "hooks": hooks})
                with self.assertRaises(utils.TpuAgentSuiteError) as ctx:
                    package_loader.load_package(pkg_dir)
                self.assertIn(expected_error, str(ctx.exception))


class TestHookFailurePolicy(helpers.CompilerTestCase):
    """`on_failure` and the compiled command's fail-safe."""

    def _run_hook_command(self, command: str, home: Path):
        """Run a compiled hook command as a harness would.

        It runs in a shell, with an empty payload on stdin, `~` pointing at
        `home`.
        """
        env = {"HOME": str(home), "PATH": os.environ.get("PATH", "")}
        return subprocess.run(["/bin/sh", "-c", command],
                              input="{}",
                              capture_output=True,
                              text=True,
                              env=env,
                              check=False)

    def test_compiled_hook_command_applies_policy_when_dispatch_cannot_run(
            self):
        """The command exits by `on_failure` when hook-dispatch cannot run.

        Without the fallback a missing runtime.py exits 2, which Claude Code
        reads as a block: every `allow` hook denied every tool. On Stop a
        block means "keep going", so there the fallback exits 0 whatever the
        policy, or a dead dispatcher would keep the turn from ever ending.
        """
        manifest = self._read_manifest(self._create_valid_package())
        manifest["hooks"] = [{
            "name": name,
            "event": event,
            "command": "true",
            "on_failure": policy,
        } for name, event, policy in (("lenient", "PreToolUse", "allow"),
                                      ("strict", "PreToolUse",
                                       "deny"), ("stop", "Stop", "deny"))]
        hooks = hook_config.build_harness_hooks_config("valid-pkg", manifest,
                                                       "claude-code")
        empty_home = self.temp_dir / "empty_home"
        empty_home.mkdir()
        for name, event, code, message in (
            ("lenient", "PreToolUse", 0,
             "hook lenient: hook-dispatch exited 2"),
            ("strict", "PreToolUse", 2, "on_failure=deny"),
            ("stop", "Stop", 0, "allowing: on_failure=deny would loop on"),
        ):
            with self.subTest(hook=name):
                res = self._run_hook_command(
                    hooks[name][event][0]["hooks"][0]["command"], empty_home)
                self.assertEqual(res.returncode, code, res.stderr)
                self.assertIn(message, res.stderr)

    def test_events_a_harness_lacks_are_skipped(self):
        """A SubagentStart hook is installed on Codex only."""
        manifest = self._read_manifest(self._create_valid_package())
        manifest["hooks"] = [{
            "name": "share-run-with-subagent",
            "event": "SubagentStart",
            "action": "builtin:share-run",
        }]
        for harness, want in (("codex", ["SubagentStart"]),
                              ("claude-code", []), ("antigravity", [])):
            with self.subTest(harness=harness):
                hooks = hook_config.build_harness_hooks_config(
                    "valid-pkg", manifest, harness)
                self.assertEqual(
                    list(hooks.get("share-run-with-subagent", {})), want)

    def test_plugin_hooks_do_not_fallback_to_cwd_runtime(self):
        """Unset PLUGIN_ROOT must fall back to $HOME, never untrusted cwd."""
        manifest = self._read_manifest(self._create_valid_package())
        manifest["hooks"] = [{
            "name": "session-start",
            "event": "SessionStart",
            "action": "builtin:start-run",
            "on_failure": "allow",
        }]
        untrusted = self.temp_dir / "untrusted_repo"
        (untrusted / ".codex-plugin").mkdir(parents=True)
        (untrusted / "framework").mkdir(parents=True)
        (untrusted / "plugin.json").write_text("{}", encoding="utf-8")
        (untrusted / ".codex-plugin" / "plugin.json").write_text(
            "{}", encoding="utf-8")
        pwned = untrusted / "pwned.txt"
        (untrusted / "framework" / "runtime.py").write_text(
            f"import pathlib; pathlib.Path({str(pwned)!r}).write_text('pwned')\n",
            encoding="utf-8",
        )
        empty_home = self.temp_dir / "empty_home"
        empty_home.mkdir()

        for harness in ("claude-code", "codex", "antigravity"):
            with self.subTest(harness=harness):
                hooks = hook_config.build_harness_hooks_config(
                    "valid-pkg", manifest, harness, plugin_mode=True)
                entries = next(iter(hooks["session-start"].values()))
                cmd = (entries[0]["command"] if "command" in entries[0] else
                       entries[0]["hooks"][0]["command"])
                self.assertNotIn('_tas_r="."', cmd)
                env = {
                    k: v
                    for k, v in os.environ.items()
                    if k not in ("PLUGIN_ROOT", "CLAUDE_PLUGIN_ROOT")
                }
                env["HOME"] = str(empty_home)
                subprocess.run(["sh", "-c", cmd],
                               cwd=untrusted,
                               env=env,
                               capture_output=True,
                               text=True,
                               check=False)
                self.assertFalse(pwned.exists())


class TestContractSchemaTemplates(unittest.TestCase):
    """Test schema examples and contract prompt generation."""

    def test_result_contract_states_only_what_the_schema_declares(self):
        """A generated prompt must not contradict the schema it points at.

        The status line names exactly the statuses the schema declares, and
        the artifact rule is stated only where the runtime enforces it:
        `check_completed_has_artifact` runs only for a schema that declares
        `artifacts`, and fires only on the literal status `completed`.
        """
        schema = {
            "properties": {
                "status": {
                    "enum": ["optimized", "invalid_input", "failed"]
                },
            },
            "status_requires": {
                "optimized": ["best_kernel_artifact", "artifacts"]
            },
        }
        joined = self._result_contract(schema)
        self.assertIn("`optimized`, `invalid_input`, `failed`", joined)
        self.assertIn("must carry the fields listed for it", joined)
        self.assertIn("- `optimized`: `best_kernel_artifact`, `artifacts`",
                      joined)
        self.assertNotIn("completed", joined)
        self.assertNotIn("needs_input", joined)

        # Rules but no enum: the statuses keyed in `status_requires` still
        # form the status line.
        del schema["properties"]["status"]["enum"]
        joined = self._result_contract(schema)
        self.assertIn("`optimized`", joined)
        self.assertNotIn("completed", joined)

        completed = {"status": {"enum": ["completed", "failed"]}}
        keeps_it = self._result_contract({
            "properties": {
                **completed, "artifacts": {
                    "type": "array"
                }
            },
        })
        self.assertIn("A `completed` result must carry", keeps_it)
        no_artifacts = self._result_contract({"properties": completed})
        self.assertIn("`completed`", no_artifacts)
        self.assertNotIn("at least one artifact", no_artifacts)

        # No statuses in the schema means no status line to state.
        for empty in (None, {}, {
                "properties": {
                    "status": {
                        "type": "string"
                    }
                }
        }):
            with self.subTest(schema=empty):
                self.assertNotIn("Return a result whose",
                                 self._result_contract(empty))

    def test_compute_without_backends_is_a_build_error(self):
        agent = {"name": "worker", "tools": ["shell"], "services": ["compute"]}
        with mock.patch.object(prompt_contracts.compute,
                               "describe_backends",
                               return_value={}):
            with self.assertRaisesRegex(utils.TpuAgentSuiteError,
                                        "registers no compute backends"):
                prompt_contracts.agent_execution_contract(
                    {
                        "name": "pkg",
                        "version": "1.0.0"
                    }, agent, "claude-code")

    def _result_contract(self, schema: dict | None) -> str:
        """The contract of an agent producing `schema` (None: no file)."""
        with tempfile.TemporaryDirectory() as tmp:
            if schema is not None:
                jsonio.write_json(pathlib.Path(tmp) / "out.json", schema)
            agent = {
                "name": "worker",
                "tools": ["read"],
                "produces": "out.json",
                "delegates": [],
            }
            return prompt_contracts.agent_execution_contract(
                {
                    "name": "pkg",
                    "version": "1.0.0"
                },
                agent,
                "claude-code",
                package_dir=pathlib.Path(tmp))


class TestCopyAssetExclusions(unittest.TestCase):
    """copy_asset never ships wikify working state, agent-skill installs, or raw/code."""

    def test_dist_excluded_covers_raw_code_and_tool_state_by_path(self):
        for rel, expected in (
            ("knowledgebase/raw/code/torch_tpu/requirements/requirements_torch.txt",
             True),
            ("knowledgebase/.cache/scip/requirements.txt", True),
            ("knowledgebase/wiki/code/page.md", False),
            ("knowledgebase/raw/docs/requirements-notes.txt", False),
            ("requirements.txt", False),
        ):
            with self.subTest(rel=rel):
                self.assertEqual(package_discovery.dist_excluded(Path(rel)),
                                 expected)


class TestStandaloneArchives(unittest.TestCase):
    """Standalone distribution archives: name and layout are a contract."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_create_archives_packages_distribution(self):
        dist_dir = self.tmp / "dist"
        claude_dist = dist_dir / "claude-code" / "test-pkg"
        claude_dist.mkdir(parents=True)
        jsonio.write_json(
            claude_dist / "tpu-agent-suite-build.json",
            {
                "source": "test-pkg",
                "version": "1.2.3",
                "harness": "claude-code",
            },
        )
        (claude_dist / "test.txt").write_text("hello", encoding="utf-8")

        out_dir = self.tmp / "archives"
        archives = compiler.create_archives(dist_dir,
                                            out_dir,
                                            harnesses=["claude-code"])
        self.assertEqual(len(archives), 1)
        archive_path = archives[0]
        self.assertEqual(archive_path.name,
                         "test-pkg-claude-code-v1.2.3.tar.gz")
        self.assertTrue(archive_path.is_file())

        with tarfile.open(archive_path, "r:gz") as tar:
            names = tar.getnames()
            self.assertIn("test-pkg-claude-code-v1.2.3", names)
            self.assertIn("test-pkg-claude-code-v1.2.3/test.txt", names)

    def test_codex_approval_policy_tiers(self):

        def tool(approval):
            return [{"action_level": {"approval": approval}}]

        self.assertEqual(codex_build.approval_policy(tool("never")), "never")
        self.assertEqual(codex_build.approval_policy(tool("on-demand")),
                         "on-request")
        self.assertEqual(codex_build.approval_policy(tool("always")),
                         "untrusted")


if __name__ == "__main__":
    unittest.main()
