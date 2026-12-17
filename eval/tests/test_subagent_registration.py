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
"""Unit tests for the full-roster subagent registration smoke check."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import shutil
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[2]
CHECK_PATH = (REPO / "eval" / "datasets" / "smoke-check" /
              "knowledge-qa-csat006" / "tests" / "subagent_registration" /
              "check.py")


def _load_check():
    spec = importlib.util.spec_from_file_location(
        "subagent_registration_check", CHECK_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


check = _load_check()


class TestSubagentRegistration(unittest.TestCase):

    def setUp(self) -> None:
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="subagent_reg_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.agents = [
            "tpu-agent", "tpu-knowledge-base", "tpu-model-onboarding"
        ]
        self.manifest = self.tmp / "tpu-agent-suite-build.json"
        self.manifest.write_text(
            json.dumps({"contracts": {
                name: {}
                for name in self.agents
            }}),
            encoding="utf-8",
        )

    def _write_agents(self, directory: pathlib.Path, names: list[str]) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for name in names:
            (directory / f"{name}.md").write_text(
                f'---\nname: "{name}"\ndescription: "Agent {name}"\n---\nBody\n',
                encoding="utf-8",
            )

    def _write_codex_agents(self, directory: pathlib.Path,
                            names: list[str]) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for name in names:
            (directory / f"{name}.toml").write_text(
                f'name = "{name}"\ndescription = "Agent {name}"\n',
                encoding="utf-8",
            )

    def _write_codex_log(self, path: pathlib.Path, extra: str = "") -> None:
        event = json.dumps({"type": "thread.started", "thread_id": "t1"})
        path.write_text(f"{event}\n{extra}", encoding="utf-8")

    def _run_check(self, **overrides) -> tuple[bool, list[str]]:
        missing = self.tmp / "missing"
        missing_dir = self.tmp / "missing_dir"
        patches = {
            "_BUILD_MANIFESTS": str(self.manifest),
            "_AGENT_LOG_DIR": missing_dir,
            "_CLAUDE_LOG": missing,
            "_CLAUDE_AGENT_DIRS": (missing_dir, ),
            "_CODEX_LOG": missing,
            "_CODEX_AGENT_DIRS": (missing_dir, ),
            "_AGY_STREAM": missing,
            "_AGY_ERR": missing,
            "_AGY_AGENT_DIRS": (missing_dir, ),
            "_SUPERVISOR_LOG": missing,
        }
        patches.update(overrides)
        with mock.patch.multiple(check, **patches):
            return check.check_registration()

    def test_claude_code_full_roster_passes(self) -> None:
        agents_dir = self.tmp / "cc_agents"
        self._write_agents(agents_dir, self.agents)
        cc_log = self.tmp / "claude-code.txt"
        cc_log.write_text(
            json.dumps({
                "type": "system",
                "subtype": "init",
                "agents": [*self.agents, "Explore"],
            }) + "\n",
            encoding="utf-8",
        )
        ok, issues = self._run_check(_CLAUDE_LOG=cc_log,
                                     _CLAUDE_AGENT_DIRS=(agents_dir, ))
        self.assertTrue(ok, issues)

    def test_claude_code_silent_agent_drop_fails(self) -> None:
        agents_dir = self.tmp / "cc_agents"
        self._write_agents(agents_dir, self.agents)
        cc_log = self.tmp / "claude-code.txt"
        cc_log.write_text(
            json.dumps({
                "type": "system",
                "subtype": "init",
                "agents": ["tpu-agent", "tpu-knowledge-base"],
            }) + "\n",
            encoding="utf-8",
        )
        ok, issues = self._run_check(_CLAUDE_LOG=cc_log,
                                     _CLAUDE_AGENT_DIRS=(agents_dir, ))
        self.assertFalse(ok)
        self.assertTrue(any("tpu-model-onboarding" in i for i in issues),
                        issues)

    def test_antigravity_full_roster_passes(self) -> None:
        agents_dir = self.tmp / "agy_agents"
        self._write_agents(agents_dir, self.agents)
        stream = self.tmp / "antigravity-stream.jsonl"
        stream.write_text(
            json.dumps({
                "event": "init",
                "init": {
                    "agent": "tpu-agent",
                    "tools": ["invoke_subagent", "view_file"],
                },
            }) + "\n",
            encoding="utf-8",
        )
        err = self.tmp / "antigravity-cli.err"
        err.write_text("[AgySupervisor] Launching native Antigravity CLI\n",
                       encoding="utf-8")
        ok, issues = self._run_check(
            _AGY_STREAM=stream,
            _AGY_ERR=err,
            _AGY_AGENT_DIRS=(agents_dir, ),
        )
        self.assertTrue(ok, issues)

    def test_antigravity_bad_yaml_frontmatter_fails(self) -> None:
        agents_dir = self.tmp / "agy_agents"
        self._write_agents(agents_dir, self.agents)
        (agents_dir / "tpu-model-onboarding.md").write_text(
            "---\nname: tpu-model-onboarding\ndescription: broken: unquoted: yaml\n---\n",
            encoding="utf-8",
        )
        stream = self.tmp / "antigravity-stream.jsonl"
        stream.write_text(
            json.dumps({
                "event": "init",
                "init": {
                    "agent": "tpu-agent",
                    "tools": ["invoke_subagent"],
                },
            }) + "\n",
            encoding="utf-8",
        )
        ok, issues = self._run_check(_AGY_STREAM=stream,
                                     _AGY_AGENT_DIRS=(agents_dir, ))
        self.assertFalse(ok)
        self.assertTrue(
            any("tpu-model-onboarding.md" in i and "invalid YAML" in i
                for i in issues),
            issues,
        )

    def test_not_found_error_in_log_fails(self) -> None:
        agents_dir = self.tmp / "agy_agents"
        self._write_agents(agents_dir, self.agents)
        stream = self.tmp / "antigravity-stream.jsonl"
        stream.write_text(
            json.dumps({
                "event": "init",
                "init": {
                    "agent": "tpu-agent",
                    "tools": ["invoke_subagent"],
                },
            }) + "\n",
            encoding="utf-8",
        )
        err = self.tmp / "antigravity-cli.err"
        err.write_text(
            "Error: subagent tpu-model-onboarding not found or not allowed to be invoked\n",
            encoding="utf-8",
        )
        ok, issues = self._run_check(
            _AGY_STREAM=stream,
            _AGY_ERR=err,
            _AGY_AGENT_DIRS=(agents_dir, ),
        )
        self.assertFalse(ok)
        self.assertTrue(any("unreachable" in i for i in issues), issues)

    def test_codex_full_roster_passes(self) -> None:
        agents_dir = self.tmp / "codex_agents"
        self._write_codex_agents(agents_dir, self.agents)
        codex_log = self.tmp / "codex.txt"
        self._write_codex_log(codex_log)
        ok, issues = self._run_check(
            _CODEX_LOG=codex_log,
            _CODEX_AGENT_DIRS=(agents_dir, ),
        )
        self.assertTrue(ok, issues)

    def test_codex_missing_runtime_log_fails(self) -> None:
        agents_dir = self.tmp / "codex_agents"
        self._write_codex_agents(agents_dir, self.agents)
        ok, issues = self._run_check(_CODEX_AGENT_DIRS=(agents_dir, ))
        self.assertFalse(ok)
        self.assertTrue(
            any("no Codex JSON runtime event" in i for i in issues),
            issues,
        )

    def test_codex_runtime_log_without_valid_json_event_fails(self) -> None:
        agents_dir = self.tmp / "codex_agents"
        self._write_codex_agents(agents_dir, self.agents)
        codex_log = self.tmp / "codex.txt"
        codex_log.write_text(
            'plain text error\n{"status": "missing-type"}\n{"type": ""}\n',
            encoding="utf-8",
        )
        ok, issues = self._run_check(
            _CODEX_LOG=codex_log,
            _CODEX_AGENT_DIRS=(agents_dir, ),
        )
        self.assertFalse(ok)
        self.assertTrue(
            any("no Codex JSON runtime event" in i for i in issues),
            issues,
        )

    def test_codex_missing_agent_dir_fails(self) -> None:
        codex_log = self.tmp / "codex.txt"
        self._write_codex_log(codex_log)
        ok, issues = self._run_check(_CODEX_LOG=codex_log)
        self.assertFalse(ok)
        self.assertTrue(
            any("Codex agent directory not found" in i for i in issues),
            issues,
        )

    def test_codex_missing_agent_toml_fails(self) -> None:
        agents_dir = self.tmp / "codex_agents"
        self._write_codex_agents(agents_dir, self.agents[:-1])
        codex_log = self.tmp / "codex.txt"
        self._write_codex_log(codex_log)
        ok, issues = self._run_check(
            _CODEX_LOG=codex_log,
            _CODEX_AGENT_DIRS=(agents_dir, ),
        )
        self.assertFalse(ok)
        self.assertTrue(
            any("missing" in i and "tpu-model-onboarding.toml" in i
                for i in issues),
            issues,
        )

    def test_codex_mismatched_name_and_empty_description_fail(self) -> None:
        agents_dir = self.tmp / "codex_agents"
        self._write_codex_agents(agents_dir, self.agents)
        (agents_dir / "tpu-model-onboarding.toml").write_text(
            'name = "wrong-name"\ndescription = "   "\n',
            encoding="utf-8",
        )
        codex_log = self.tmp / "codex.txt"
        self._write_codex_log(codex_log)
        ok, issues = self._run_check(
            _CODEX_LOG=codex_log,
            _CODEX_AGENT_DIRS=(agents_dir, ),
        )
        self.assertFalse(ok)
        self.assertTrue(any("wrong-name" in i for i in issues), issues)
        self.assertTrue(any("empty description" in i for i in issues), issues)

    def test_codex_bad_toml_fails(self) -> None:
        agents_dir = self.tmp / "codex_agents"
        self._write_codex_agents(agents_dir, self.agents)
        (agents_dir / "tpu-model-onboarding.toml").write_text(
            'name = "tpu-model-onboarding\ndescription = broken\n',
            encoding="utf-8",
        )
        codex_log = self.tmp / "codex.txt"
        self._write_codex_log(codex_log)
        ok, issues = self._run_check(
            _CODEX_LOG=codex_log,
            _CODEX_AGENT_DIRS=(agents_dir, ),
        )
        self.assertFalse(ok)
        self.assertTrue(
            any("tpu-model-onboarding.toml" in i and "invalid TOML" in i
                for i in issues),
            issues,
        )

    def test_codex_unreachable_error_in_log_fails(self) -> None:
        agents_dir = self.tmp / "codex_agents"
        self._write_codex_agents(agents_dir, self.agents)
        codex_log = self.tmp / "codex.txt"
        self._write_codex_log(
            codex_log,
            "Error: agent type 'tpu-model-onboarding' not found\n",
        )
        ok, issues = self._run_check(
            _CODEX_LOG=codex_log,
            _CODEX_AGENT_DIRS=(agents_dir, ),
        )
        self.assertFalse(ok)
        self.assertTrue(any("unreachable" in i for i in issues), issues)

    def test_codex_command_log_parse_error_fails(self) -> None:
        agents_dir = self.tmp / "codex_agents"
        self._write_codex_agents(agents_dir, self.agents)
        for fname in ("stderr.txt", "stdout.txt"):
            log_dir = self.tmp / f"agent_logs_{fname}"
            cmd_dir = log_dir / "command-0"
            cmd_dir.mkdir(parents=True, exist_ok=True)
            (cmd_dir / fname).write_text(
                "failed to load agent tpu-model-onboarding\n",
                encoding="utf-8",
            )
            codex_log = log_dir / "codex.txt"
            self._write_codex_log(codex_log)
            ok, issues = self._run_check(
                _AGENT_LOG_DIR=log_dir,
                _CODEX_LOG=codex_log,
                _CODEX_AGENT_DIRS=(agents_dir, ),
            )
            self.assertFalse(ok, fname)
            self.assertTrue(
                any(fname in i and "parse-error" in i for i in issues),
                issues,
            )

    def test_codex_supervisor_log_error_fails(self) -> None:
        agents_dir = self.tmp / "codex_agents"
        self._write_codex_agents(agents_dir, self.agents)
        codex_log = self.tmp / "codex.txt"
        self._write_codex_log(codex_log)
        sup_log = self.tmp / "session_supervisor.log"
        sup_log.write_text(
            "agent type 'tpu-model-onboarding' not found\n",
            encoding="utf-8",
        )
        ok, issues = self._run_check(
            _CODEX_LOG=codex_log,
            _CODEX_AGENT_DIRS=(agents_dir, ),
            _SUPERVISOR_LOG=sup_log,
        )
        self.assertFalse(ok)
        self.assertTrue(
            any("session_supervisor.log" in i and "unreachable" in i
                for i in issues),
            issues,
        )


if __name__ == "__main__":
    unittest.main()
