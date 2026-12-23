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
"""Unit tests for eval/run.py utility functions."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import ANY, MagicMock, patch

import yaml

from eval.mount_advisor import MountUpdates
from eval.staging import StagingResult
from eval.suite_to_harbor import suite_index

# Dynamically import eval/run.py
_RUN_PY_PATH = Path(__file__).resolve().parent.parent / "run.py"
_SPEC = importlib.util.spec_from_file_location("eval_run", _RUN_PY_PATH)
assert _SPEC and _SPEC.loader
_RUN_MOD = importlib.util.module_from_spec(_SPEC)

sys.modules["eval_run"] = _RUN_MOD
_SPEC.loader.exec_module(_RUN_MOD)

# These tests run run.py as the public export does: without the internal
# hook for earlier HC results, so an EVAL_HC_RESULTS left set in the shell
# changes no job name or mount here.
_NO_HC_HOOK = patch.object(_RUN_MOD, "hc_results_hook", return_value=None)


def setUpModule():
    _NO_HC_HOOK.start()


def tearDownModule():
    _NO_HC_HOOK.stop()


resolve_template = _RUN_MOD.resolve_template
resolve_config_files = _RUN_MOD.resolve_config_files
get_harbor_hub_url = _RUN_MOD.get_harbor_hub_url
load_config = _RUN_MOD.load_config
check_gemini_api_key = _RUN_MOD.check_gemini_api_key
check_task_requirements = _RUN_MOD.check_task_requirements
stage_package_if_needed = _RUN_MOD.stage_package_if_needed
apply_mount_updates = _RUN_MOD.apply_mount_updates
setup_vertex_if_needed = _RUN_MOD.setup_vertex_if_needed
export_git_ref = _RUN_MOD.export_git_ref
setup_gke_credentials_if_needed = _RUN_MOD.setup_gke_credentials_if_needed
build_parser = _RUN_MOD.build_parser
GkeCredentials = _RUN_MOD.GkeCredentials
check_job_scores = _RUN_MOD.check_job_scores
failed_criteria = _RUN_MOD.failed_criteria
CONFIGS_DIR = _RUN_MOD.CONFIGS_DIR
DATASETS_DIR = _RUN_MOD.DATASETS_DIR
require_dataset = _RUN_MOD.require_dataset
apply_dataset = _RUN_MOD.apply_dataset
available_datasets = _RUN_MOD.available_datasets
resolve_dataset_arg = _RUN_MOD.resolve_dataset_arg
resolve_task_arg = _RUN_MOD.resolve_task_arg
apply_tasks = _RUN_MOD.apply_tasks
task_specs = _RUN_MOD.task_specs
render_config = _RUN_MOD.render_config
run_dataset_setup_if_present = _RUN_MOD.run_dataset_setup_if_present
check_dependencies = _RUN_MOD.check_dependencies
setup_host_auth = _RUN_MOD.setup_host_auth
publish_github_step_summary = _RUN_MOD.publish_github_step_summary
HarborJobMonitor = _RUN_MOD.HarborJobMonitor
resolve_target_slug = _RUN_MOD.resolve_target_slug
resolve_sut_slug = _RUN_MOD.resolve_sut_slug
resolve_accelerator_slug = _RUN_MOD.resolve_accelerator_slug
resolve_env_slug = _RUN_MOD.resolve_env_slug
generate_job_name = _RUN_MOD.generate_job_name
SUITES_DIR = _RUN_MOD.SUITES_DIR
DOT_DATASETS_DIR = _RUN_MOD.DOT_DATASETS_DIR
available_suites = _RUN_MOD.available_suites
compile_suite_if_needed = _RUN_MOD.compile_suite_if_needed


class TestResolveTemplate(unittest.TestCase):
    """Unit tests for template resolution (${VAR} and ${VAR:-default})."""

    def test_none_input(self) -> None:
        self.assertIsNone(resolve_template(None))

    def test_literal_string_unchanged(self) -> None:
        self.assertEqual(resolve_template("literal_value"), "literal_value")
        self.assertEqual(resolve_template("https://aiplatform.googleapis.com"),
                         "https://aiplatform.googleapis.com")

    def test_primitive_types_converted(self) -> None:
        self.assertEqual(resolve_template(123), "123")
        self.assertEqual(resolve_template(True), "True")

    def test_env_var_substitution(self) -> None:
        with patch.dict(os.environ, {"TEST_ENV_VAR": "my_val"}):
            self.assertEqual(resolve_template("${TEST_ENV_VAR}"), "my_val")

    def test_env_var_missing_returns_none(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(resolve_template("${NONEXISTENT_VAR}"))

    def test_env_var_with_default_used(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                resolve_template("${NONEXISTENT_VAR:-default_val}"),
                "default_val")

    def test_env_var_with_default_overridden(self) -> None:
        with patch.dict(os.environ, {"TEST_VAR": "custom_val"}):
            self.assertEqual(resolve_template("${TEST_VAR:-default_val}"),
                             "custom_val")

    def test_env_var_with_empty_default(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_template("${NONEXISTENT_VAR:-}"), "")


class TestExportHarnessPins(unittest.TestCase):
    """run.py exports .ci/pins.conf so the configs can install the pinned CLI."""

    def test_exports_the_claude_code_pin_without_overriding(self) -> None:
        pins = _RUN_MOD.read_harness_pins(_RUN_MOD.HARNESS_PINS_FILE)
        pinned = pins["CLAUDE_CODE_VERSION"]
        codex_pinned = pins["CODEX_VERSION"]
        with patch.dict(os.environ, {}, clear=True):
            _RUN_MOD.export_harness_pins()
            self.assertEqual(os.environ["CLAUDE_CODE_VERSION"], pinned)
            self.assertEqual(os.environ["CODEX_VERSION"], codex_pinned)
        with patch.dict(os.environ, {
                "CLAUDE_CODE_VERSION": "0.0.1",
                "CODEX_VERSION": "0.0.2",
        }):
            _RUN_MOD.export_harness_pins()
            self.assertEqual(os.environ["CLAUDE_CODE_VERSION"], "0.0.1")
            self.assertEqual(os.environ["CODEX_VERSION"], "0.0.2")


class TestResolveConfigFile(unittest.TestCase):
    """Unit tests for resolving configuration paths from CLI args."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_explicit_config_file_exists(self) -> None:
        cfg = self.temp_dir / "custom.yaml"
        cfg.write_text("job_name: test", encoding="utf-8")
        args = argparse.Namespace(config_file=cfg, package=None, config=None)
        self.assertEqual(resolve_config_files(args), [cfg.resolve()])

    def test_explicit_config_file_missing_raises(self) -> None:
        args = argparse.Namespace(config_file=self.temp_dir / "missing.yaml",
                                  package=None,
                                  config=None)
        with self.assertRaises(RuntimeError) as ctx:
            resolve_config_files(args)
        self.assertIn("Config file not found", str(ctx.exception))

    def test_config_name_resolves_from_configs_dir(self) -> None:
        args = argparse.Namespace(config_file=None,
                                  config="claude-code/agent-suite")
        resolved = resolve_config_files(args)
        self.assertEqual(len(resolved), 1)
        self.assertTrue(resolved[0].is_file())
        self.assertEqual(str(resolved[0].relative_to(CONFIGS_DIR)),
                         "claude-code/agent-suite.yaml")
        self.assertEqual(resolved[0].parent, CONFIGS_DIR / "claude-code")

    def test_config_missing_raises_and_lists_available(self) -> None:
        args = argparse.Namespace(config_file=None,
                                  config="nonexistent_config")
        with self.assertRaises(RuntimeError) as ctx:
            resolve_config_files(args)
        self.assertIn("Config 'nonexistent_config' not found",
                      str(ctx.exception))
        self.assertIn("Available configs:", str(ctx.exception))

    def test_no_args_raises_usage(self) -> None:
        args = argparse.Namespace(config_file=None,
                                  config=None,
                                  positional_args=[])
        with self.assertRaises(RuntimeError) as ctx:
            resolve_config_files(args)
        self.assertIn("Missing configuration", str(ctx.exception))

    def test_positional_config_file_exists(self) -> None:
        cfg = self.temp_dir / "positional.yaml"
        cfg.write_text("job_name: test", encoding="utf-8")
        args = argparse.Namespace(config_file=None,
                                  config=None,
                                  positional_args=[str(cfg)])
        self.assertEqual(resolve_config_files(args), [cfg.resolve()])

    def test_positional_config_name(self) -> None:
        args = argparse.Namespace(config_file=None,
                                  config=None,
                                  positional_args=["claude-code/agent-suite"])
        resolved = resolve_config_files(args)
        self.assertEqual([str(p.relative_to(CONFIGS_DIR)) for p in resolved],
                         ["claude-code/agent-suite.yaml"])

    def test_positional_unknown_config_raises(self) -> None:
        args = argparse.Namespace(config_file=None,
                                  config=None,
                                  positional_args=["tpu-hello-world"])
        with self.assertRaises(RuntimeError) as ctx:
            resolve_config_files(args)
        self.assertIn("Config 'tpu-hello-world' not found", str(ctx.exception))


class TestConfigsNameNoDataset(unittest.TestCase):
    """A config names the system under test and nothing else.

    Harbor runs a config with neither tasks nor datasets and reports success
    over an empty set, so a dataset key silently reintroduced into a config
    would make `--dataset` optional again without anything failing.
    """

    def test_no_shipped_config_selects_a_dataset(self) -> None:
        offenders = []
        for cfg in sorted(CONFIGS_DIR.glob("*.yaml")):
            data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
            for key in ("tasks", "datasets"):
                if data.get(key):
                    offenders.append(f"{cfg.name}:{key}")
        self.assertEqual(offenders, [],
                         f"configs must not select a dataset: {offenders}")

    def test_every_shipped_config_requires_a_dataset(self) -> None:
        for cfg in sorted(CONFIGS_DIR.glob("*.yaml")):
            with self.subTest(config=cfg.name):
                data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
                with self.assertRaises(RuntimeError) as ctx:
                    require_dataset(data, cfg)
                self.assertIn("No dataset selected", str(ctx.exception))


class TestCheckTaskRequirements(unittest.TestCase):
    """Preflight on task.toml [metadata].required_env."""

    GATED = '[metadata]\nrequired_env = ["HF_TOKEN"]\n'

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _task(self, name: str, metadata: str = "") -> Path:
        task_dir = self.root / name
        task_dir.mkdir(parents=True)
        (task_dir / "task.toml").write_text(
            f'schema_version = "1.4"\n[task]\nname = "t/{name}"\n'
            f"[agent]\ntimeout_sec = 28800.0\n[verifier]\ntimeout_sec = 60.0\n"
            f"{metadata}",
            encoding="utf-8")
        return task_dir

    def test_dataset_skips_gated_task_and_keeps_the_rest(self) -> None:
        # GitHub exports a missing secret as "", and ${HF_TOKEN:-} forwards
        # "" rather than failing: the empty case is the one that matters.
        self._task("ds/gated", metadata=self.GATED)
        self._task("ds/plain")
        self._task("ds/old-llama", metadata=self.GATED)  # already excluded
        entry = {
            "path": str(self.root / "ds"),
            "exclude_task_names": ["*llama*"]
        }
        with patch.dict(os.environ, {"HF_TOKEN": ""}, clear=True), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            skipped = check_task_requirements({"datasets": [entry]})
        self.assertEqual(entry["exclude_task_names"], ["*llama*", "gated"])
        self.assertEqual(len(skipped), 1)
        self.assertIn("gated skipped: HF_TOKEN unset or empty", skipped[0])
        self.assertIn("WARNING", err.getvalue())

    def test_dataset_with_nothing_left_refuses(self) -> None:
        self._task("ds/gated", metadata=self.GATED)
        with patch.dict(os.environ, {}, clear=True), \
                contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(RuntimeError) as ctx:
            check_task_requirements(
                {"datasets": [{
                    "path": str(self.root / "ds")
                }]})
        self.assertIn("Nothing left to run", str(ctx.exception))

    def test_explicit_task_refuses(self) -> None:
        gated = self._task("gated", metadata=self.GATED)
        plain = self._task("plain")
        tasks = [{"path": str(gated)}, {"path": str(plain)}]
        with patch.dict(os.environ, {}, clear=True), \
                self.assertRaises(RuntimeError) as ctx:
            check_task_requirements({"tasks": tasks})
        self.assertIn("gated requires HF_TOKEN", str(ctx.exception))

    def test_satisfied_is_a_no_op(self) -> None:
        self._task("ds/gated", metadata=self.GATED)
        self._task("ds/plain")
        entry = {"path": str(self.root / "ds")}
        with patch.dict(os.environ, {"HF_TOKEN": "hf_x"}, clear=True):
            self.assertEqual(check_task_requirements({"datasets": [entry]}),
                             [])
        self.assertNotIn("exclude_task_names", entry)

    def test_shipped_gated_onboarding_tasks_require_token(self) -> None:
        gated = {
            "gemma-3-27b-it",
            "llama-3-3-70b",
        }
        import tomllib
        for task_toml in sorted(DATASETS_DIR.glob("**/task.toml")):
            if task_toml.parent.name not in gated:
                continue
            data = tomllib.loads(task_toml.read_text(encoding="utf-8"))
            meta = data.get("metadata") or {}
            self.assertIn("HF_TOKEN", meta.get("required_env", []), task_toml)


class TestCheckStubSpecialists(unittest.TestCase):
    """Tasks that set [metadata].requires_stub_specialists need the flag."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        for name, metadata in (("routing",
                                "requires_stub_specialists = true\n"),
                               ("other", "")):
            (self.root / name).mkdir()
            (self.root / name / "task.toml").write_text(
                f'[task]\nname = "t/{name}"\n[metadata]\n{metadata}',
                encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_refuses_without_the_flag_and_runs_with_it(self) -> None:
        check = _RUN_MOD.check_stub_specialists
        dataset = {"datasets": [{"path": str(self.root)}]}
        with self.assertRaisesRegex(RuntimeError, "--stub-specialists"):
            check(dataset, stub_specialists=False)
        with self.assertRaisesRegex(RuntimeError, "--stub-specialists"):
            check({"tasks": [{
                "path": str(self.root / "routing")
            }]},
                  stub_specialists=False)
        check(dataset, stub_specialists=True)
        check({"tasks": [{
            "path": str(self.root / "other")
        }]},
              stub_specialists=False)
        check(
            {
                "datasets": [{
                    "path": str(self.root),
                    "exclude_task_names": ["routing"]
                }]
            },
            stub_specialists=False)


class TestStageBaseDigests(unittest.TestCase):
    """A task FROM nexus-tpu:latest gets a new image tag when :latest moves."""

    def test_digest_moves_the_tag_only_for_latest_based_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, base in (
                ("overlay", "--platform=linux/amd64 us-docker.pkg.dev/p/"
                 "nexus-dev/nexus-tpu:latest"),
                ("pinned",
                 "us-docker.pkg.dev/p/nexus-dev/nexus-tpu@sha256:" + "0" * 64),
            ):
                (root / name / "environment").mkdir(parents=True)
                (root / name / "task.toml").write_text(
                    f'[task]\nname = "ds/{name}"\n', encoding="utf-8")
                (root / name / "environment" / "Dockerfile").write_text(
                    f"FROM {base}\n", encoding="utf-8")
            kwargs = {
                "registry_name": "r",
                "registry_location": "us",
                "project_id": "p"
            }
            config = {"environment": {"kwargs": kwargs}, "datasets": [tmp]}

            def tag() -> str | None:
                return _RUN_MOD.harbor_image_tag(root / "overlay",
                                                 "environment", kwargs)

            before = tag()
            describe = MagicMock(stdout="sha256:aaa\n")
            with patch.object(_RUN_MOD.subprocess, "run",
                              return_value=describe) as run_cmd, \
                    patch.object(_RUN_MOD, "get_adc_path",
                                 return_value=root / "no-adc.json"):
                _RUN_MOD.stage_base_digests(config)
                first = tag()
                describe.stdout = "sha256:bbb\n"
                _RUN_MOD.stage_base_digests(config)
            self.assertNotEqual(before, first)
            self.assertNotEqual(first, tag())
            self.assertFalse((root / "pinned" / "environment" /
                              _RUN_MOD.BASE_DIGEST_FILE).exists())
            # A GKE config builds with --pull; only a local config pulls here.
            self.assertNotIn("pull",
                             [c.args[0][1] for c in run_cmd.call_args_list])


class TestLoadConfig(unittest.TestCase):
    """Unit tests for YAML config loading."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_load_valid_yaml(self) -> None:
        cfg = self.temp_dir / "test.yaml"
        cfg.write_text("job_name: sample_job\nagents:\n  - name: test_agent\n",
                       encoding="utf-8")
        data = load_config(cfg)
        self.assertEqual(data["job_name"], "sample_job")
        self.assertEqual(len(data["agents"]), 1)

    def test_load_empty_yaml_returns_dict(self) -> None:
        cfg = self.temp_dir / "empty.yaml"
        cfg.write_text("", encoding="utf-8")
        self.assertEqual(load_config(cfg), {})


class TestCheckGeminiApiKey(unittest.TestCase):
    """Unit tests for GEMINI_API_KEY preflight validation."""

    def test_gemini_not_needed_passes(self) -> None:
        config = {
            "agents": [{
                "name": "anthropic/claude-opus-5",
                "model_name": "claude"
            }],
            "verifier": {},
        }
        with patch.dict(os.environ, {}, clear=True):
            # Should not raise
            check_gemini_api_key(config)

    def test_agy_ci_on_metadata_auth_needs_no_key(self) -> None:
        # CI runs agy/agent-suite-remote.yaml under GKE_AUTH_ACCOUNT=metadata:
        # ADC from the metadata server, with no ADC file and no API key.
        config = load_config(CONFIGS_DIR / "agy" / "agent-suite-remote.yaml")
        self.assertEqual(config["environment"]["env"]["AGY_ADC_AUTH"], "true")
        with patch.dict(os.environ, {"GKE_AUTH_ACCOUNT": "metadata"},
                        clear=True), \
                patch.object(_RUN_MOD, "get_adc_path",
                             return_value=Path("/nonexistent/adc.json")):
            check_gemini_api_key(config)

    def test_gemini_in_model_name_missing_key_raises(self) -> None:
        config = {
            "agents": [{
                "model_name": "gemini/gemini-2.0-flash"
            }],
        }
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                check_gemini_api_key(config)
            self.assertIn("GEMINI_API_KEY environment variable is not set",
                          str(ctx.exception))

    def test_gemini_in_agent_env_missing_key_raises(self) -> None:
        config = {
            "agents": [{
                "model_name": "other",
                "env": {
                    "GEMINI_API_KEY": "${GEMINI_API_KEY}"
                }
            }],
        }
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                check_gemini_api_key(config)
            self.assertIn("GEMINI_API_KEY environment variable is not set",
                          str(ctx.exception))

    def test_gemini_in_verifier_env_missing_key_raises(self) -> None:
        config = {
            "verifier": {
                "env": {
                    "GEMINI_API_KEY": "${GEMINI_API_KEY}"
                }
            },
        }
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                check_gemini_api_key(config)
            self.assertIn("GEMINI_API_KEY environment variable is not set",
                          str(ctx.exception))

    def test_gemini_present_passes(self) -> None:
        config = {
            "agents": [{
                "model_name": "gemini/gemini-2.0-flash"
            }],
            "verifier": {
                "env": {
                    "GEMINI_API_KEY": "${GEMINI_API_KEY}"
                }
            },
        }
        with patch.dict(os.environ, {"GEMINI_API_KEY": "valid-api-key"}):
            check_gemini_api_key(config)


class TestSetupVertexIfNeeded(unittest.TestCase):
    """Unit tests for Vertex AI endpoint setup and environment sanitization."""

    def test_vertex_not_needed_no_op(self) -> None:
        config = {"agents": [{"env": {"FOO": "BAR"}}]}
        with patch.dict(os.environ, {}, clear=True):
            setup_vertex_if_needed(config)

    def test_missing_project_raises(self) -> None:
        config = {"agents": [{"env": {"CLAUDE_CODE_USE_VERTEX": "1"}}]}
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                setup_vertex_if_needed(config)
            self.assertIn("VERTEXAI_PROJECT", str(ctx.exception))

    def test_strips_anthropic_direct_api_keys(self) -> None:
        config = {
            "agents": [{
                "env": {
                    "CLAUDE_CODE_USE_VERTEX": "1",
                    "VERTEXAI_PROJECT": "my-project",
                }
            }]
        }
        env_setup = {
            "ANTHROPIC_API_KEY": "sk-ant-test",
            "ANTHROPIC_AUTH_TOKEN": "token-test",
            "CLAUDE_CODE_OAUTH_TOKEN": "oauth-test",
        }
        with patch.dict(os.environ, env_setup):
            with patch.object(_RUN_MOD,
                              "get_adc_path",
                              return_value=Path(__file__)):
                setup_vertex_if_needed(config)
                self.assertNotIn("ANTHROPIC_API_KEY", os.environ)
                self.assertNotIn("ANTHROPIC_AUTH_TOKEN", os.environ)
                self.assertNotIn("CLAUDE_CODE_OAUTH_TOKEN", os.environ)


class TestExportGitRef(unittest.TestCase):
    """The repo commit a trial lock records."""

    def _run(self, stdouts: dict[str, str], **env: str) -> str:

        def fake_run(cmd, **_kwargs):  # type: ignore[no-untyped-def]
            key = " ".join(cmd[3:])
            return subprocess.CompletedProcess(cmd,
                                               0,
                                               stdout=stdouts.get(key, ""))

        with patch.dict(os.environ, env, clear=False):
            if "EVAL_GIT_COMMIT" not in env:
                os.environ.pop("EVAL_GIT_COMMIT", None)
            with patch.object(_RUN_MOD.subprocess, "run",
                              side_effect=fake_run) as run:
                export_git_ref()
            self.calls = run.call_count
            return os.environ["EVAL_GIT_COMMIT"]

    def test_clean_tree(self) -> None:
        self.assertEqual(
            self._run({
                "rev-parse HEAD": "abc123\n",
                "status --porcelain --untracked-files=no": "",
            }), "abc123")

    def test_dirty_tree_is_marked(self) -> None:
        self.assertEqual(
            self._run({
                "rev-parse HEAD":
                "abc123",
                "status --porcelain --untracked-files=no":
                " M eval/run.py",
            }), "abc123-dirty")

    def test_no_branch_reaches_the_agent(self) -> None:
        """A branch name can name the product to the baseline agent."""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("EVAL_GIT_BRANCH", None)
            self._run({"rev-parse HEAD": "abc123"})
            self.assertNotIn("EVAL_GIT_BRANCH", os.environ)
        for config in (_RUN_MOD.REPO_ROOT / "eval" /
                       "configs").rglob("*.yaml"):
            self.assertNotIn("EVAL_GIT_BRANCH",
                             config.read_text(encoding="utf-8"), config)

    def test_untracked_files_do_not_mark_tree_dirty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run([
                "git", "-C",
                str(repo), "-c", "user.name=Test", "-c",
                "user.email=test@example.com", "commit", "--allow-empty",
                "-qm", "initial"
            ],
                           check=True)
            (repo / "scratch.txt").write_text("scratch")
            with patch.object(_RUN_MOD, "REPO_ROOT",
                              repo), patch.dict(os.environ, {}, clear=False):
                os.environ.pop("EVAL_GIT_COMMIT", None)
                export_git_ref()
                self.assertFalse(
                    os.environ["EVAL_GIT_COMMIT"].endswith("-dirty"))

    def test_a_commit_already_set_wins_without_asking_git(self) -> None:
        """CI sets the PR head; the checkout is a synthetic merge commit."""
        self.assertEqual(
            self._run({"rev-parse HEAD": "synthetic-merge"},
                      EVAL_GIT_COMMIT="pr-head-sha"), "pr-head-sha")
        self.assertEqual(self.calls, 0)

    def test_missing_git_is_not_fatal(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("EVAL_GIT_COMMIT", None)
            with patch.object(_RUN_MOD.subprocess,
                              "run",
                              side_effect=FileNotFoundError):
                export_git_ref()
            self.assertEqual(os.environ["EVAL_GIT_COMMIT"], "")


class TestSetupGkeCredentialsIfNeeded(unittest.TestCase):
    """Unit tests for GKE kubeconfig minting and PyYAML token embedding."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.adc_file = self.temp_dir / "adc.json"
        self.adc_file.write_text("{}", encoding="utf-8")

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_no_kubeconfig_returns_none(self) -> None:
        config = {"agents": [{"env": {"SOME_VAR": "val"}}]}
        res = setup_gke_credentials_if_needed(config, self.temp_dir)
        self.assertIsNone(res)

    def test_local_backend_skips_gke_credentials(self) -> None:
        config = {
            "agents": [{
                "env": {
                    "COMPUTE_BACKEND": "local",
                    "KUBECONFIG": "/root/.kube/config",
                }
            }]
        }
        res = setup_gke_credentials_if_needed(config, self.temp_dir)
        self.assertIsNone(res)

    def test_gce_tpu_vm_backend_skips_gke_credentials(self) -> None:
        config = {
            "agents": [{
                "env": {
                    "COMPUTE_BACKEND": "gce_tpu_vm",
                    "KUBECONFIG": "/root/.kube/config",
                }
            }]
        }
        res = setup_gke_credentials_if_needed(config, self.temp_dir)
        self.assertIsNone(res)

    def test_kubeconfig_missing_cluster_raises(self) -> None:
        config = {"agents": [{"env": {"KUBECONFIG": "/root/.kube/config"}}]}
        with self.assertRaises(RuntimeError) as ctx:
            setup_gke_credentials_if_needed(config, self.temp_dir)
        self.assertIn("GKE_CLUSTER is not set", str(ctx.exception))

    def test_kubeconfig_missing_project_or_location_raises(self) -> None:
        config = {
            "agents": [{
                "env": {
                    "KUBECONFIG": "/root/.kube/config",
                    "GKE_CLUSTER": "my-cluster",
                }
            }]
        }
        with self.assertRaises(RuntimeError) as ctx:
            setup_gke_credentials_if_needed(config, self.temp_dir)
        self.assertIn("requires GKE_PROJECT and GKE_LOCATION",
                      str(ctx.exception))

    @patch("builtins.print")
    @patch("subprocess.run")
    def test_successful_kubeconfig_adc_exec_plugin(
            self, mock_run: MagicMock, mock_print: MagicMock) -> None:
        config = {
            "agents": [{
                "env": {
                    "KUBECONFIG": "/root/.kube/config",
                    "GKE_CLUSTER": "my-cluster",
                    "GKE_PROJECT": "my-project",
                    "GKE_LOCATION": "us-central1",
                    # Every config defaults to ADC.
                    "GKE_AUTH_ACCOUNT": "adc",
                }
            }]
        }

        kubeconfig_file = self.temp_dir / "kubeconfig"
        raw_kube_content = {
            "apiVersion":
            "v1",
            "users": [{
                "name": "gke_user",
                "user": {
                    "exec": {
                        "command": "gke-gcloud-auth-plugin",
                        "args": ["--use_application_default_credentials"],
                    }
                },
            }],
        }

        def fake_run(cmd, *args, **kwargs):
            self.assertNotIn("print-access-token", cmd)
            if "get-credentials" in cmd:
                env = kwargs["env"]
                self.assertEqual(
                    env["CLOUDSDK_CONTAINER_USE_APPLICATION_DEFAULT_CREDENTIALS"],
                    "true",
                )
                self.assertEqual(
                    env["CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE"],
                    str(self.adc_file),
                )
                kubeconfig_file.write_text(yaml.safe_dump(raw_kube_content),
                                           encoding="utf-8")
                return MagicMock(returncode=0)
            return MagicMock(returncode=0)

        mock_run.side_effect = fake_run

        with patch.object(_RUN_MOD, "get_adc_path",
                          return_value=self.adc_file):
            creds = setup_gke_credentials_if_needed(config, self.temp_dir)
        self.assertIsNotNone(creds)
        self.assertEqual(creds.kubeconfig_path, kubeconfig_file)

        # Verify that the gke-gcloud-auth-plugin exec block is preserved intact
        updated_data = yaml.safe_load(
            kubeconfig_file.read_text(encoding="utf-8"))
        user_obj = updated_data["users"][0]["user"]
        self.assertIn("exec", user_obj)
        self.assertEqual(user_obj["exec"]["command"], "gke-gcloud-auth-plugin")
        self.assertEqual(user_obj["exec"]["args"],
                         ["--use_application_default_credentials"])
        self.assertNotIn("token", user_obj)

    @patch("builtins.print")
    @patch("subprocess.run")
    def test_metadata_auth_uses_ambient_metadata_server(
            self, mock_run: MagicMock, mock_print: MagicMock) -> None:
        config = {
            "agents": [{
                "env": {
                    "KUBECONFIG": "/root/.kube/config",
                    "GKE_CLUSTER": "my-cluster",
                    "GKE_PROJECT": "my-project",
                    "GKE_LOCATION": "us-central1",
                    "GKE_AUTH_ACCOUNT": "metadata",
                }
            }]
        }
        kubeconfig_file = self.temp_dir / "kubeconfig"

        def fake_run(cmd, *args, **kwargs):
            self.assertNotIn("print-access-token", cmd)
            if "get-credentials" in cmd:
                env = kwargs["env"]
                self.assertEqual(
                    env["CLOUDSDK_CONTAINER_USE_APPLICATION_DEFAULT_CREDENTIALS"],
                    "true",
                )
                self.assertNotIn("CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE", env)
                self.assertNotIn("CLOUDSDK_AUTH_ACCESS_TOKEN", env)
                kubeconfig_file.write_text(yaml.safe_dump(
                    {"users": [{
                        "name": "u",
                        "user": {}
                    }]}),
                                           encoding="utf-8")
            return MagicMock(returncode=0)

        mock_run.side_effect = fake_run
        with patch.dict(os.environ, {}, clear=False), \
             patch.object(_RUN_MOD, "metadata_access_token") as mock_token, \
             patch.object(_RUN_MOD, "metadata_server_get",
                          return_value="sa@proj.iam.gserviceaccount.com"):
            os.environ.pop("GKE_AUTH_KEY_FILE", None)
            os.environ.pop("GKE_IMPERSONATE_SA", None)
            creds = setup_gke_credentials_if_needed(config, self.temp_dir)
        mock_token.assert_not_called()
        assert creds is not None
        self.assertEqual(creds.kubeconfig_path, kubeconfig_file)

    @patch("builtins.print")
    @patch("subprocess.run")
    def test_metadata_auth_uses_key_file_when_set(
            self, mock_run: MagicMock, mock_print: MagicMock) -> None:
        config = {
            "agents": [{
                "env": {
                    "KUBECONFIG": "/root/.kube/config",
                    "GKE_CLUSTER": "my-cluster",
                    "GKE_PROJECT": "my-project",
                    "GKE_LOCATION": "us-central1",
                    "GKE_AUTH_ACCOUNT": "metadata",
                }
            }]
        }
        key_file = self.temp_dir / "key.json"
        key_file.write_text(json.dumps({"client_email": "key@p.iam"}),
                            encoding="utf-8")
        kubeconfig_file = self.temp_dir / "kubeconfig"

        def fake_run(cmd, *args, **kwargs):
            self.assertNotIn("print-access-token", cmd)
            if "get-credentials" in cmd:
                self.assertEqual(
                    kwargs["env"]["CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE"],
                    str(key_file))
                kubeconfig_file.write_text(yaml.safe_dump(
                    {"users": [{
                        "name": "u",
                        "user": {}
                    }]}),
                                           encoding="utf-8")
            return MagicMock(returncode=0)

        mock_run.side_effect = fake_run
        with patch.dict(os.environ, {"GKE_AUTH_KEY_FILE": str(key_file)}), \
             patch.object(_RUN_MOD, "metadata_access_token") as mock_token:
            creds = setup_gke_credentials_if_needed(config, self.temp_dir)
        mock_token.assert_not_called()
        assert creds is not None
        self.assertEqual(creds.kubeconfig_path, kubeconfig_file)

    @patch("builtins.print")
    @patch("subprocess.run")
    def test_metadata_auth_impersonates_when_gke_impersonate_sa_set(
            self, mock_run: MagicMock, mock_print: MagicMock) -> None:
        config = {
            "agents": [{
                "env": {
                    "KUBECONFIG": "/root/.kube/config",
                    "GKE_CLUSTER": "tpu7x-shared-cluster",
                    "GKE_PROJECT": "my-tpu-project",
                    "GKE_LOCATION": "us-central1",
                    "GKE_AUTH_ACCOUNT": "metadata",
                }
            }]
        }
        sa = "harbor-ci-runner@tpu-nexus-767207.iam.gserviceaccount.com"
        kubeconfig_file = self.temp_dir / "kubeconfig"

        def fake_run(cmd, *args, **kwargs):
            self.assertNotIn("print-access-token", cmd)
            if "get-credentials" in cmd:
                env = kwargs["env"]
                self.assertEqual(
                    env["CLOUDSDK_AUTH_IMPERSONATE_SERVICE_ACCOUNT"], sa)
                self.assertNotIn("CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE", env)
                kubeconfig_file.write_text(
                    yaml.safe_dump({"users": [{
                        "name": "u",
                        "user": {}
                    }]}),
                    encoding="utf-8",
                )
            return MagicMock(returncode=0)

        mock_run.side_effect = fake_run
        with patch.dict(os.environ, {"GKE_IMPERSONATE_SA": sa}, clear=False), \
             patch.object(_RUN_MOD, "metadata_access_token") as mock_token:
            os.environ.pop("GKE_AUTH_KEY_FILE", None)
            creds = setup_gke_credentials_if_needed(config, self.temp_dir)
        mock_token.assert_not_called()
        assert creds is not None
        self.assertEqual(creds.kubeconfig_path, kubeconfig_file)

    def _gke_config(self, **extra: str) -> dict:
        return {
            "agents": [{
                "env": {
                    "KUBECONFIG": "/root/.kube/config",
                    "GKE_CLUSTER": "my-cluster",
                    "GKE_PROJECT": "my-project",
                    "GKE_LOCATION": "us-central1",
                    **extra,
                }
            }]
        }

    def _record_gcloud(self, mock_run: MagicMock) -> list:
        calls = []
        kubeconfig_file = self.temp_dir / "kubeconfig"

        def fake_run(cmd, *args, **kwargs):
            calls.append((list(cmd), kwargs.get("env") or {}))
            if "get-credentials" in cmd:
                kubeconfig_file.write_text(yaml.safe_dump({"users": []}),
                                           encoding="utf-8")
            return MagicMock(returncode=0)

        mock_run.side_effect = fake_run
        return calls

    @patch("builtins.print")
    @patch("subprocess.run")
    def test_dns_endpoint_is_opt_in(self, mock_run: MagicMock,
                                    mock_print: MagicMock) -> None:
        for value, expected in (("1", True), ("", False)):
            with self.subTest(GKE_DNS_ENDPOINT=value), patch.dict(
                    os.environ, {"GKE_DNS_ENDPOINT": value}):
                calls = self._record_gcloud(mock_run)
                setup_gke_credentials_if_needed(self._gke_config(),
                                                self.temp_dir)
                get_creds = [c for c, _ in calls if "get-credentials" in c]
                self.assertEqual(len(get_creds), 1)
                self.assertEqual("--dns-endpoint" in get_creds[0], expected)

    @patch("builtins.print")
    @patch("subprocess.run")
    def test_adc_ignores_a_container_credentials_path(
            self, mock_run: MagicMock, mock_print: MagicMock) -> None:
        # env.txt sets GOOGLE_APPLICATION_CREDENTIALS to the container's path
        # for sandbox.sh; the host has no such file, and gcloud honours the
        # variable over the ADC run.py found.
        adc = self.temp_dir / "adc.json"
        adc.write_text("{}", encoding="utf-8")
        calls = self._record_gcloud(mock_run)
        with patch.dict(
                os.environ, {
                    "EVAL_VERTEX_ADC": str(adc),
                    "GOOGLE_APPLICATION_CREDENTIALS":
                    "/root/.config/gcloud/adc.json",
                }):
            setup_gke_credentials_if_needed(
                self._gke_config(GKE_AUTH_ACCOUNT="adc"), self.temp_dir)
        creds_envs = [env for c, env in calls if "get-credentials" in c]
        self.assertEqual(len(creds_envs), 1)
        self.assertEqual(
            creds_envs[0]["CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE"], str(adc))

    @patch("builtins.print")
    @patch("subprocess.run")
    def test_adc_keeps_a_credentials_file_that_exists(
            self, mock_run: MagicMock, mock_print: MagicMock) -> None:
        # CI points GOOGLE_APPLICATION_CREDENTIALS at a service account key
        # that can reach the cluster; the ADC there is for Vertex and gets a
        # 403 on container.clusters.get.
        adc = self.temp_dir / "adc.json"
        adc.write_text("{}", encoding="utf-8")
        key = self.temp_dir / "sa-key.json"
        key.write_text("{}", encoding="utf-8")
        calls = self._record_gcloud(mock_run)
        with patch.dict(
                os.environ, {
                    "EVAL_VERTEX_ADC": str(adc),
                    "GOOGLE_APPLICATION_CREDENTIALS": str(key),
                }):
            setup_gke_credentials_if_needed(
                self._gke_config(GKE_AUTH_ACCOUNT="adc"), self.temp_dir)
        creds_envs = [env for c, env in calls if "get-credentials" in c]
        self.assertEqual(len(creds_envs), 1)
        self.assertEqual(
            creds_envs[0]["CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE"], str(key))


class TestSetupHarborGkeKubeconfigIfNeeded(unittest.TestCase):
    """Unit tests for the kubeconfig Harbor runs trial pods with."""

    CONFIG = {
        "environment": {
            "type": "gke",
            "kwargs": {
                "cluster_name": "harbor-nexus-cluster",
                "region": "us-central1",
                "project_id": "tpu-nexus-767207",
            },
        }
    }

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _fake_get_credentials(self, expect_adc_override: bool):

        def fake_run(cmd, *args, **kwargs):
            self.assertNotIn("print-access-token", cmd)
            if "get-credentials" in cmd:
                env = kwargs["env"]
                self.assertNotIn("CLOUDSDK_AUTH_ACCESS_TOKEN", env)
                if expect_adc_override:
                    self.assertIn("CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE",
                                  env)
                else:
                    self.assertNotIn("CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE",
                                     env)
                Path(env["KUBECONFIG"]).write_text(yaml.safe_dump({
                    "users": [{
                        "name": "gke",
                        "user": {
                            "exec": {
                                "command": "gke-gcloud-auth-plugin"
                            }
                        },
                    }]
                }),
                                                   encoding="utf-8")
            return MagicMock(returncode=0)

        return fake_run

    def test_not_gke_returns_none(self) -> None:
        self.assertIsNone(
            _RUN_MOD.setup_harbor_gke_kubeconfig_if_needed(
                {"environment": {
                    "type": "docker"
                }}, self.temp_dir))

    @patch("builtins.print")
    def test_adc_writes_refreshing_gcp_auth_provider(
            self, mock_print: MagicMock) -> None:
        with patch.dict(os.environ, {"GKE_AUTH_ACCOUNT": "adc"}, clear=False), \
             patch("subprocess.run",
                   side_effect=self._fake_get_credentials(True)):
            os.environ.pop("HARBOR_IMPERSONATE_SA", None)
            path = _RUN_MOD.setup_harbor_gke_kubeconfig_if_needed(
                self.CONFIG, self.temp_dir)
        self.assertEqual(path, self.temp_dir / "harbor_kubeconfig")
        assert path is not None
        users = yaml.safe_load(path.read_text(encoding="utf-8"))["users"]
        # No baked-in token to expire: the client refreshes it itself.
        self.assertEqual(users[0]["user"], {"auth-provider": {"name": "gcp"}})

    @patch("builtins.print")
    def test_metadata_writes_refreshing_gcp_auth_provider(
            self, mock_print: MagicMock) -> None:
        with patch.dict(os.environ, {"GKE_AUTH_ACCOUNT": "metadata"}, clear=False), \
             patch("subprocess.run",
                   side_effect=self._fake_get_credentials(False)):
            os.environ.pop("HARBOR_IMPERSONATE_SA", None)
            path = _RUN_MOD.setup_harbor_gke_kubeconfig_if_needed(
                self.CONFIG, self.temp_dir)
        assert path is not None
        users = yaml.safe_load(path.read_text(encoding="utf-8"))["users"]
        self.assertEqual(users[0]["user"], {"auth-provider": {"name": "gcp"}})

    @patch("builtins.print")
    def test_harbor_impersonate_sa_writes_refreshing_gcp_auth_provider(
            self, mock_print: MagicMock) -> None:
        sa = "141197224043-compute@developer.gserviceaccount.com"

        def fake_run(cmd, *args, **kwargs):
            self.assertNotIn("print-access-token", cmd)
            if "get-credentials" in cmd:
                env = kwargs["env"]
                self.assertEqual(
                    env["CLOUDSDK_AUTH_IMPERSONATE_SERVICE_ACCOUNT"], sa)
                self.assertNotIn("CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE", env)
                self.assertNotIn("CLOUDSDK_AUTH_ACCESS_TOKEN", env)
                Path(env["KUBECONFIG"]).write_text(
                    yaml.safe_dump({
                        "users": [{
                            "name": "gke",
                            "user": {
                                "exec": {
                                    "command": "gke-gcloud-auth-plugin"
                                }
                            },
                        }]
                    }),
                    encoding="utf-8",
                )
            return MagicMock(returncode=0)

        with patch.dict(
                os.environ,
            {
                "GKE_AUTH_ACCOUNT": "metadata",
                "HARBOR_IMPERSONATE_SA": sa,
            },
                clear=False,
        ), patch("subprocess.run", side_effect=fake_run):
            path = _RUN_MOD.setup_harbor_gke_kubeconfig_if_needed(
                self.CONFIG, self.temp_dir)
        assert path is not None
        users = yaml.safe_load(path.read_text(encoding="utf-8"))["users"]
        self.assertEqual(
            users[0]["user"],
            {
                "auth-provider": {
                    "name": "gcp",
                    "config": {
                        "cmd-path":
                        "gcloud",
                        "cmd-args": ("config config-helper --format=json"
                                     f" --impersonate-service-account={sa}"),
                        "token-key":
                        "{.credential.access_token}",
                        "expiry-key":
                        "{.credential.token_expiry}",
                    },
                }
            },
        )


class TestDropHostAdc(unittest.TestCase):
    """Unit tests for removing the host ADC from metadata-auth runs."""

    def test_drops_adc_mount_and_env(self) -> None:
        adc_target = "/root/.config/gcloud/application_default_credentials.json"
        config = {
            "environment": {
                "mounts": [
                    {
                        "type": "bind",
                        "source": "${HOST_ADC}",
                        "target": adc_target
                    },
                    {
                        "type": "bind",
                        "source": "${EVAL_KUBECONFIG}",
                        "target": "/root/.kube/config"
                    },
                ],
            },
            "agents": [{
                "env": {
                    "GOOGLE_APPLICATION_CREDENTIALS": adc_target,
                    "CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE": adc_target,
                    "KUBECONFIG": "/root/.kube/config",
                }
            }],
        }
        with patch("builtins.print"):
            _RUN_MOD.drop_host_adc(config)
        self.assertEqual(
            [m["source"] for m in config["environment"]["mounts"]],
            ["${EVAL_KUBECONFIG}"])
        self.assertEqual(config["agents"][0]["env"],
                         {"KUBECONFIG": "/root/.kube/config"})


class TestBuildParser(unittest.TestCase):
    """Unit tests for command-line parser defaults and upload flags."""

    def test_default_upload_is_true(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["-c", "cfg"])
        self.assertTrue(args.upload)

    def test_no_upload_flag_disables_upload(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["-c", "cfg", "--no-upload"])
        self.assertFalse(args.upload)

    def test_explicit_upload_flag_enables_upload(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["-c", "cfg", "--upload"])
        self.assertTrue(args.upload)

    def test_default_share_org_is_google_pytorch(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["-c", "cfg"])
        self.assertEqual(args.share_org, "google-pytorch")

    def test_custom_share_org(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["-c", "cfg", "--share-org", "custom-org"])
        self.assertEqual(args.share_org, "custom-org")

    def test_default_min_score_is_none(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["-c", "cfg"])
        self.assertIsNone(args.min_score)

    def test_custom_min_score(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["-c", "cfg", "--min-score", "0.8"])
        self.assertEqual(args.min_score, 0.8)


class TestCheckJobScores(unittest.TestCase):
    """Unit tests for check_job_scores."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.job_dir = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_missing_result_json_returns_false(self) -> None:
        passed, summaries = check_job_scores(self.job_dir)
        self.assertFalse(passed)
        self.assertEqual(summaries, [])

    def test_all_trials_passing(self) -> None:
        job_result = {
            "trial_results": [
                {
                    "trial_name": "trial_1",
                    "verifier_result": {
                        "rewards": {
                            "reward": 1.0
                        }
                    },
                },
                {
                    "trial_name": "trial_2",
                    "verifier_result": {
                        "rewards": {
                            "reward": 1.0
                        }
                    },
                },
            ]
        }
        (self.job_dir / "result.json").write_text(json.dumps(job_result))
        passed, summaries = check_job_scores(self.job_dir, min_score=1.0)
        self.assertTrue(passed)
        self.assertEqual(len(summaries), 2)
        self.assertTrue(all(s["passed"] for s in summaries))

    def test_trial_less_than_one_fails(self) -> None:
        job_result = {
            "trial_results": [
                {
                    "trial_name": "trial_1",
                    "verifier_result": {
                        "rewards": {
                            "reward": 1.0
                        }
                    },
                },
                {
                    "trial_name": "trial_2",
                    "verifier_result": {
                        "rewards": {
                            "reward": 0.8
                        }
                    },
                },
            ]
        }
        (self.job_dir / "result.json").write_text(json.dumps(job_result))
        passed, summaries = check_job_scores(self.job_dir, min_score=1.0)
        self.assertFalse(passed)
        self.assertEqual(len(summaries), 2)
        self.assertTrue(summaries[0]["passed"])
        self.assertFalse(summaries[1]["passed"])

    def test_per_trial_subdirectories_fallback(self) -> None:
        (self.job_dir / "result.json").write_text(json.dumps({}))
        t1_dir = self.job_dir / "t1"
        t1_dir.mkdir()
        (t1_dir / "result.json").write_text(
            json.dumps({
                "trial_name": "t1",
                "verifier_result": {
                    "rewards": {
                        "reward": 1.0
                    }
                }
            }))
        passed, summaries = check_job_scores(self.job_dir, min_score=1.0)
        self.assertTrue(passed)
        self.assertEqual(len(summaries), 1)

    def test_per_task_min_scores_and_cli_override(self) -> None:
        flagopt_dir = self.job_dir / "flagopt-task"
        strict_dir = self.job_dir / "strict-task"
        flagopt_dir.mkdir()
        strict_dir.mkdir()
        (flagopt_dir / "task.toml").write_text(
            '[task]\nname = "flag_optimization/flagopt-task"\n\n'
            "[metadata]\nmin_score = 0.01\n",
            encoding="utf-8",
        )
        (strict_dir / "task.toml").write_text(
            '[task]\nname = "other/strict-task"\n',
            encoding="utf-8",
        )
        job_result = {
            "trial_results": [
                {
                    "trial_name": "flagopt-task__aaa",
                    "task_name": "flagopt-task",
                    "task_id": {
                        "path": str(flagopt_dir)
                    },
                    "verifier_result": {
                        "rewards": {
                            "reward": 0.05
                        }
                    },
                },
                {
                    "trial_name": "strict-task__bbb",
                    "task_name": "strict-task",
                    "task_id": {
                        "path": str(strict_dir)
                    },
                    "verifier_result": {
                        "rewards": {
                            "reward": 1.0
                        }
                    },
                },
            ]
        }
        (self.job_dir / "result.json").write_text(json.dumps(job_result),
                                                  encoding="utf-8")
        # When min_score=None, per-task threshold (0.01) applies to flagopt-task,
        # while strict-task defaults to 1.0.
        passed, summaries = check_job_scores(self.job_dir, min_score=None)
        self.assertTrue(passed)
        self.assertEqual(summaries[0]["min_score"], 0.01)
        self.assertEqual(summaries[1]["min_score"], 1.0)

        # Explicit min_score overrides per-task metadata.
        passed_strict, summaries_strict = check_job_scores(self.job_dir,
                                                           min_score=1.0)
        self.assertFalse(passed_strict)
        self.assertFalse(summaries_strict[0]["passed"])
        self.assertEqual(summaries_strict[0]["min_score"], 1.0)

    def test_per_task_min_score_reads_trial_config_json_fallback(self) -> None:
        task_dir = self.job_dir / "src-task"
        task_dir.mkdir()
        (task_dir / "task.toml").write_text(
            '[task]\nname = "suite/src-task"\n\n[metadata]\nmin_score = 0.01\n',
            encoding="utf-8",
        )
        t_dir = self.job_dir / "src-task__xyz"
        t_dir.mkdir()
        (t_dir / "config.json").write_text(
            json.dumps({"task": {
                "path": str(task_dir)
            }}),
            encoding="utf-8",
        )
        (self.job_dir / "result.json").write_text(
            json.dumps({
                "trial_results": [{
                    "trial_name": "src-task__xyz",
                    "verifier_result": {
                        "rewards": {
                            "reward": 0.02
                        }
                    },
                }]
            }),
            encoding="utf-8",
        )
        passed, summaries = check_job_scores(self.job_dir, min_score=None)
        self.assertTrue(passed)
        self.assertEqual(summaries[0]["min_score"], 0.01)

    def test_check_job_scores_rejects_invalid_task_min_score(self) -> None:
        t2 = self.job_dir / "t2"
        t2.mkdir()
        (self.job_dir / "result.json").write_text(
            json.dumps({
                "trial_results": [{
                    "trial_name": "t2__aaa",
                    "task_id": {
                        "path": str(t2)
                    },
                    "verifier_result": {
                        "rewards": {
                            "reward": 0.5
                        }
                    },
                }]
            }),
            encoding="utf-8",
        )
        for bad_val in ('"not-a-number"', "-0.5", "true", "nan"):
            (t2 / "task.toml").write_text(
                f'[task]\nname = "demo/t2"\n\n[metadata]\nmin_score = {bad_val}\n',
                encoding="utf-8",
            )
            with self.subTest(bad_val=bad_val):
                with self.assertRaisesRegex(RuntimeError, "min_score"):
                    check_job_scores(self.job_dir, min_score=None)


class TestFailedCriteria(unittest.TestCase):
    """Unit tests for failed_criteria."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.trial_dir = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_details(self, details: Any) -> None:
        verifier = self.trial_dir / "verifier"
        verifier.mkdir()
        (verifier / "reward-details.json").write_text(json.dumps(details),
                                                      encoding="utf-8")

    def test_lists_only_criteria_below_full_marks(self) -> None:
        # The shape RewardKit writes: a programmatic dimension and a judge.
        self._write_details({
            "checks": {
                "score":
                0.5,
                "kind":
                "programmatic",
                "criteria": [
                    {
                        "name": "resolved_first",
                        "value": 1.0,
                        "description": "resolved first"
                    },
                    {
                        "name": "image_probed",
                        "value": 0.0,
                        "description": "probe ran on the TPU"
                    },
                ],
            },
            "expectations": {
                "score":
                0.5,
                "kind":
                "llm",
                "criteria": [{
                    "name": "criterion_1",
                    "value": 0.0,
                    "description": "asks which repository",
                    "reasoning": "No   link\nwas given. " + "x" * 400,
                }],
            },
        })
        lines = failed_criteria(self.trial_dir)
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0],
                         "checks/image_probed = 0.00: probe ran on the TPU")
        self.assertTrue(lines[1].startswith(
            "expectations/criterion_1 = 0.00: asks which repository"
            " -- judge: No link was given. x"))
        self.assertTrue(lines[1].endswith("..."))

    def test_walks_nested_groups(self) -> None:
        self._write_details({
            "reward": {
                "kind":
                "group",
                "components": [{
                    "name": "checks",
                    "detail": {
                        "criteria": [{
                            "name": "c",
                            "value": 0.5,
                            "description": "d"
                        }]
                    },
                }],
            }
        })
        self.assertEqual(failed_criteria(self.trial_dir),
                         ["reward/checks/c = 0.50: d"])

    def test_missing_or_unreadable_details_list_nothing(self) -> None:
        self.assertEqual(failed_criteria(self.trial_dir), [])
        (self.trial_dir / "verifier").mkdir()
        (self.trial_dir / "verifier" / "reward-details.json").write_text(
            "not json", encoding="utf-8")
        self.assertEqual(failed_criteria(self.trial_dir), [])


class TestHarborPassthrough(unittest.TestCase):
    """Unit tests ensuring arbitrary Harbor flags pass through with or without '--'."""

    def test_harbor_flags_passthrough_without_double_dash(self) -> None:
        parser = build_parser()
        args, harbor_args = parser.parse_known_args(
            ["-c", "antigravity-cli-no-kb", "--n-concurrent", "1", "--debug"])
        self.assertEqual(args.config, ["antigravity-cli-no-kb"])
        self.assertEqual(harbor_args, ["--n-concurrent", "1", "--debug"])

    def test_harbor_flags_passthrough_with_double_dash(self) -> None:
        parser = build_parser()
        args, harbor_args = parser.parse_known_args(
            ["-c", "antigravity-cli-no-kb", "--", "--n-concurrent", "1"])
        self.assertEqual(args.config, ["antigravity-cli-no-kb"])
        filtered_harbor = [a for a in harbor_args if a != "--"]
        self.assertEqual(filtered_harbor, ["--n-concurrent", "1"])

    def test_positional_config_with_harbor_flags(self) -> None:
        parser = build_parser()
        args, harbor_args = parser.parse_known_args(
            ["claude-code/agent-suite", "--n-concurrent", "1"])
        harbor_args = list(harbor_args)
        cfg_paths = resolve_config_files(args, harbor_args)
        self.assertEqual(len(cfg_paths), 1)
        self.assertTrue(cfg_paths[0].is_file())
        self.assertEqual(str(cfg_paths[0].relative_to(CONFIGS_DIR)),
                         "claude-code/agent-suite.yaml")
        self.assertEqual(harbor_args, ["--n-concurrent", "1"])


class TestMultipleConfigs(unittest.TestCase):
    """Unit tests for multiple configs resolution and Harbor Hub URL extraction."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_resolve_multiple_configs_named_space_separated(self) -> None:
        parser = build_parser()
        args, harbor_args = parser.parse_known_args([
            "-c", "agy/agent-suite", "claude-code/agent-suite",
            "--n-concurrent", "1"
        ])
        cfgs = resolve_config_files(args, list(harbor_args))
        self.assertEqual(len(cfgs), 2)
        self.assertEqual(str(cfgs[0].relative_to(CONFIGS_DIR)),
                         "agy/agent-suite.yaml")
        self.assertEqual(str(cfgs[1].relative_to(CONFIGS_DIR)),
                         "claude-code/agent-suite.yaml")

    def test_resolve_multiple_configs_named_repeated_flag(self) -> None:
        parser = build_parser()
        args, harbor_args = parser.parse_known_args(
            ["-c", "agy/agent-suite", "-c", "claude-code/agent-suite"])
        cfgs = resolve_config_files(args, list(harbor_args))
        self.assertEqual(len(cfgs), 2)
        self.assertEqual(str(cfgs[0].relative_to(CONFIGS_DIR)),
                         "agy/agent-suite.yaml")
        self.assertEqual(str(cfgs[1].relative_to(CONFIGS_DIR)),
                         "claude-code/agent-suite.yaml")

    def test_resolve_multiple_configs_comma_separated(self) -> None:
        parser = build_parser()
        args, harbor_args = parser.parse_known_args(
            ["-c", "agy/agent-suite,claude-code/agent-suite"])
        cfgs = resolve_config_files(args, list(harbor_args))
        self.assertEqual(len(cfgs), 2)
        self.assertEqual(str(cfgs[0].relative_to(CONFIGS_DIR)),
                         "agy/agent-suite.yaml")
        self.assertEqual(str(cfgs[1].relative_to(CONFIGS_DIR)),
                         "claude-code/agent-suite.yaml")

    def test_resolve_multiple_config_files(self) -> None:
        cfg1 = self.temp_dir / "c1.yaml"
        cfg2 = self.temp_dir / "c2.yaml"
        cfg1.write_text("job_name: 1\n", encoding="utf-8")
        cfg2.write_text("job_name: 2\n", encoding="utf-8")

        parser = build_parser()
        args, harbor_args = parser.parse_known_args(
            ["-f", str(cfg1), str(cfg2)])
        cfgs = resolve_config_files(args, list(harbor_args))
        self.assertEqual(cfgs, [cfg1.resolve(), cfg2.resolve()])

    def test_resolve_multiple_positional_configs(self) -> None:
        parser = build_parser()
        args, harbor_args = parser.parse_known_args([
            "agy/agent-suite", "claude-code/agent-suite", "--n-concurrent", "1"
        ])
        harbor_args = list(harbor_args)
        cfgs = resolve_config_files(args, harbor_args)
        self.assertEqual(len(cfgs), 2)
        self.assertEqual(str(cfgs[0].relative_to(CONFIGS_DIR)),
                         "agy/agent-suite.yaml")
        self.assertEqual(str(cfgs[1].relative_to(CONFIGS_DIR)),
                         "claude-code/agent-suite.yaml")
        self.assertEqual(harbor_args, ["--n-concurrent", "1"])

    def test_resolve_multiple_positional_yaml_files(self) -> None:
        cfg1 = self.temp_dir / "pos1.yaml"
        cfg2 = self.temp_dir / "pos2.yaml"
        cfg1.write_text("job_name: 1\n", encoding="utf-8")
        cfg2.write_text("job_name: 2\n", encoding="utf-8")

        parser = build_parser()
        args, harbor_args = parser.parse_known_args(
            [str(cfg1), str(cfg2), "--n-concurrent", "1"])
        harbor_args = list(harbor_args)
        cfgs = resolve_config_files(args, harbor_args)
        self.assertEqual(cfgs, [cfg1.resolve(), cfg2.resolve()])
        self.assertEqual(harbor_args, ["--n-concurrent", "1"])

    def test_get_harbor_hub_url_present(self) -> None:
        job_dir = self.temp_dir / "my_job"
        job_dir.mkdir()
        (job_dir / "result.json").write_text('{"id": "abc-123-xyz"}',
                                             encoding="utf-8")
        url = get_harbor_hub_url(job_dir)
        self.assertEqual(url,
                         "https://hub.harborframework.com/jobs/abc-123-xyz")

    def test_get_harbor_hub_url_missing(self) -> None:
        job_dir = self.temp_dir / "empty_job"
        job_dir.mkdir()
        self.assertIsNone(get_harbor_hub_url(job_dir))

    def test_get_harbor_hub_url_custom_env(self) -> None:
        job_dir = self.temp_dir / "custom_job"
        job_dir.mkdir()
        (job_dir / "result.json").write_text('{"id": "job-789"}',
                                             encoding="utf-8")
        custom_base = "https://harbor-eval-viewer-internal.a.run.app/jobs"
        with patch.dict(os.environ, {"HARBOR_VIEWER_JOBS_URL": custom_base}):
            url = get_harbor_hub_url(job_dir)
            self.assertEqual(url, f"{custom_base}/job-789")

    def test_get_harbor_hub_url_custom_viewer_url_env(self) -> None:
        job_dir = self.temp_dir / "custom_job_2"
        job_dir.mkdir()
        (job_dir / "result.json").write_text('{"id": "job-456"}',
                                             encoding="utf-8")
        custom_base = "https://harboreval-viewer-g3-6zn3wa2dfa-uc.a.run.app/jobs/"
        with patch.dict(os.environ, {"HARBOR_VIEWER_URL": custom_base}):
            url = get_harbor_hub_url(job_dir)
            self.assertEqual(
                url,
                "https://harboreval-viewer-g3-6zn3wa2dfa-uc.a.run.app/jobs/job-456",
            )


class TestRenderConfigCarriesDataset(unittest.TestCase):
    """The dataset must survive into the file Harbor actually reads.

    Harbor is handed a path, not our in-memory config, so a --dataset applied
    only to the dict reaches nothing. That failed at Harbor with "Either
    datasets or tasks must be provided" long after run.py had printed the
    dataset it thought it had selected.
    """

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_applied_dataset_is_written_out(self) -> None:
        cfg_path = CONFIGS_DIR / "claude-code" / "agent-suite.yaml"
        config = load_config(cfg_path)
        apply_dataset(config, "smoke-check")

        # The config mounts variables exported by the credential setup and staging.
        mock_env = {v: f"/tmp/{v}" for v in _RUN_MOD._MOUNT_VARS}
        with patch.dict(os.environ, mock_env):
            rendered = render_config(config, cfg_path, self.temp_dir)
        self.assertNotEqual(rendered, cfg_path,
                            "must not hand Harbor the on-disk config")

        written = yaml.safe_load(rendered.read_text(encoding="utf-8"))
        self.assertTrue(
            written.get("tasks") or written.get("datasets"),
            "rendered config reached Harbor without a dataset")
        self.assertEqual(written["datasets"],
                         [{
                             "path": "eval/datasets/smoke-check"
                         }])

    def test_rendered_even_without_mount_tokens(self) -> None:
        cfg_path = self.temp_dir / "plain.yaml"
        cfg_path.write_text("job_name: plain\n", encoding="utf-8")
        config = {"job_name": "plain", "datasets": [{"path": "x"}]}
        out_dir = self.temp_dir / "out"
        out_dir.mkdir()

        rendered = render_config(config, cfg_path, out_dir)
        self.assertEqual(rendered.parent, out_dir)
        self.assertEqual(
            yaml.safe_load(rendered.read_text(encoding="utf-8"))["datasets"],
            [{
                "path": "x"
            }])

    def test_empty_default_renders_as_empty_string(self) -> None:
        """`${VAR:-}` with VAR unset must stay "", not become YAML null.

        Substituting into the raw text turned `GKE_QUEUE: ${GKE_QUEUE:-}` into
        `GKE_QUEUE:`, and Harbor's JobConfig rejected the resulting None.
        """
        cfg_path = self.temp_dir / "empty.yaml"
        cfg_path.write_text("job_name: empty\n", encoding="utf-8")
        config = {
            "job_name":
            "empty",
            "agents": [{
                "env": {
                    "GKE_QUEUE": "${GKE_QUEUE:-}",
                    "GKE_PRIORITY": "${GKE_PRIORITY:-}",
                    "SET_VAR": "${SET_VAR:-fallback}",
                    "NO_DEFAULT": "${NO_DEFAULT_VAR}",
                    "PORT": 8080,
                }
            }],
        }
        env = {"SET_VAR": "chosen"}
        with patch.dict(os.environ, env, clear=False):
            for k in ("GKE_QUEUE", "GKE_PRIORITY", "NO_DEFAULT_VAR"):
                os.environ.pop(k, None)
            rendered = render_config(config, cfg_path, self.temp_dir)

        written = yaml.safe_load(rendered.read_text(encoding="utf-8"))
        agent_env = written["agents"][0]["env"]
        self.assertEqual(agent_env["GKE_QUEUE"], "")
        self.assertEqual(agent_env["GKE_PRIORITY"], "")
        self.assertEqual(agent_env["SET_VAR"], "chosen")
        self.assertEqual(agent_env["NO_DEFAULT"], "${NO_DEFAULT_VAR}")
        self.assertEqual(agent_env["PORT"], 8080)


class TestResolveDatasetArg(unittest.TestCase):
    """Dataset discovery and --dataset resolution ignore taskless directories."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.datasets_root = root / "datasets"
        self.suites_root = root / "suites"
        self.datasets_root.mkdir()
        self.suites_root.mkdir()
        for attr, target in (("DATASETS_DIR", self.datasets_root),
                             ("SUITES_DIR", self.suites_root)):
            patcher = patch.object(_RUN_MOD, attr, target)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _make_active_task(self,
                          dataset: str = "active-ds",
                          case: str = "case_a") -> Path:
        task_dir = self.datasets_root / dataset / case
        task_dir.mkdir(parents=True)
        (task_dir / "task.toml").write_text("", encoding="utf-8")
        return task_dir

    def _make_retired_dataset(self, name: str = "retired-ds") -> Path:
        retired = self.datasets_root / name
        retired.mkdir(parents=True)
        (retired / "README.md").write_text("# migrated\n", encoding="utf-8")
        return retired

    def test_available_datasets_excludes_directories_without_tasks(
            self) -> None:
        self._make_active_task()
        self._make_retired_dataset()
        self.assertEqual(available_datasets(), "active-ds")

    def test_available_datasets_returns_none_when_only_taskless_dirs_exist(
            self) -> None:
        self._make_retired_dataset()
        self.assertEqual(available_datasets(), "(none)")

    def test_resolve_dataset_arg_accepts_multi_task_dataset(self) -> None:
        self._make_active_task()
        key, entry = resolve_dataset_arg("active-ds")
        self.assertEqual(key, "datasets")
        self.assertEqual(entry["path"],
                         str((self.datasets_root / "active-ds").resolve()))

    def test_resolve_dataset_arg_accepts_leaf_task_directory(self) -> None:
        task_dir = self._make_active_task()
        key, entry = resolve_dataset_arg(str(task_dir))
        self.assertEqual(key, "tasks")
        self.assertEqual(entry["path"], str(task_dir.resolve()))

    def test_resolve_dataset_arg_rejects_missing_dataset(self) -> None:
        self._make_active_task()
        with self.assertRaises(RuntimeError) as ctx:
            resolve_dataset_arg("missing-ds")
        msg = str(ctx.exception)
        self.assertIn("Dataset 'missing-ds' not found", msg)
        self.assertNotIn("contains no Harbor tasks", msg)

    def test_resolve_dataset_arg_rejects_taskless_directory_with_suite_hint(
            self) -> None:
        self._make_retired_dataset()
        with self.assertRaises(RuntimeError) as ctx:
            resolve_dataset_arg("retired-ds")
        msg = str(ctx.exception)
        self.assertIn("contains no Harbor tasks", msg)
        self.assertIn("--suite retired-ds", msg)

    def test_resolve_dataset_arg_path_spec_uses_dir_name_in_suite_hint(
            self) -> None:
        retired = self._make_retired_dataset()
        with self.assertRaises(RuntimeError) as ctx:
            resolve_dataset_arg(str(retired))
        msg = str(ctx.exception)
        self.assertIn("contains no Harbor tasks", msg)
        self.assertIn("--suite retired-ds", msg)
        self.assertNotIn(f"--suite {retired}", msg)


class TestResolveTaskArg(unittest.TestCase):
    """--task selects one task; a bare name must be unambiguous."""

    def test_unique_bare_name(self) -> None:
        key, entry = resolve_task_arg("xprof-summary")
        self.assertEqual(key, "tasks")
        self.assertEqual(entry["path"],
                         "eval/datasets/tpu-hello-world-xprof/xprof-summary")

    def test_dataset_qualified_name(self) -> None:
        _, entry = resolve_task_arg("smoke-check/preflight-check")
        self.assertEqual(entry["path"],
                         "eval/datasets/smoke-check/preflight-check")

    def test_path(self) -> None:
        _, entry = resolve_task_arg(
            "eval/datasets/smoke-check/preflight-check")
        self.assertEqual(entry["path"],
                         "eval/datasets/smoke-check/preflight-check")

    def test_ambiguous_bare_name_raises(self) -> None:
        # `baseline` exists under both tpu-hello-world and hf-onboarding-torchtpu.
        with self.assertRaises(RuntimeError) as ctx:
            resolve_task_arg("baseline")
        msg = str(ctx.exception)
        self.assertIn("ambiguous", msg)
        self.assertIn("tpu-hello-world/baseline", msg)
        self.assertIn("hf-onboarding-torchtpu/baseline", msg)

    def test_dataset_scopes_an_ambiguous_name(self) -> None:
        for ds in ("tpu-hello-world", "hf-onboarding-torchtpu"):
            with self.subTest(dataset=ds):
                _, entry = resolve_task_arg("baseline", ds)
                self.assertEqual(entry["path"], f"eval/datasets/{ds}/baseline")

    def test_unknown_task_raises(self) -> None:
        with self.assertRaises(RuntimeError) as ctx:
            resolve_task_arg("nope")
        self.assertIn("Available tasks:", str(ctx.exception))

    def test_task_not_in_named_dataset_raises(self) -> None:
        with self.assertRaises(RuntimeError) as ctx:
            resolve_task_arg("xprof-summary", "smoke-check")
        self.assertIn("not found in dataset 'smoke-check'", str(ctx.exception))

    def test_unknown_dataset_raises(self) -> None:
        with self.assertRaises(RuntimeError) as ctx:
            resolve_task_arg("preflight-check", "nope-dataset")
        self.assertIn("Dataset 'nope-dataset' not found", str(ctx.exception))

    def test_apply_tasks_sets_tasks_key(self) -> None:
        config = {"job_name": "x"}
        apply_tasks(config, ["preflight-check"])
        self.assertEqual(
            config["tasks"],
            [{
                "path": "eval/datasets/smoke-check/preflight-check"
            }])
        self.assertNotIn("datasets", config)

    def test_apply_tasks_selects_all_as_one_job(self) -> None:
        config = {"job_name": "x", "datasets": [{"path": "old"}]}
        apply_tasks(config, [
            "smoke-check/preflight-check",
            "smoke-check/knowledge-qa-csat006",
        ])
        self.assertEqual(config["tasks"], [
            {
                "path": "eval/datasets/smoke-check/preflight-check"
            },
            {
                "path": "eval/datasets/smoke-check/knowledge-qa-csat006"
            },
        ])
        self.assertNotIn("datasets", config)

    def test_apply_tasks_collapses_duplicates(self) -> None:
        config = {"job_name": "x"}
        apply_tasks(config, [
            "smoke-check/preflight-check",
            "eval/datasets/smoke-check/preflight-check",
        ])
        self.assertEqual(
            config["tasks"],
            [{
                "path": "eval/datasets/smoke-check/preflight-check"
            }])

    def test_apply_tasks_unknown_task_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            apply_tasks({}, [
                "smoke-check/preflight-check",
                "smoke-check/nope",
            ])

    def test_parser_accepts_several_tasks(self) -> None:
        parser = build_parser()
        for argv in (["-c", "claude-code/agent-suite", "--task", "a", "b"],
                     ["-c", "claude-code/agent-suite", "-t", "a", "-t", "b"]):
            with self.subTest(argv=argv):
                args, _ = parser.parse_known_args(argv)
                self.assertEqual(args.task, ["a", "b"])

    def test_task_specs_normalizes(self) -> None:
        self.assertEqual(task_specs(None), [])
        self.assertEqual(task_specs("a"), ["a"])
        self.assertEqual(task_specs(["a", "b"]), ["a", "b"])

    def test_target_slug_for_several_tasks(self) -> None:
        args = argparse.Namespace(task=["nightly/a", "nightly/b"],
                                  suite=None,
                                  dataset=None)
        self.assertEqual(resolve_target_slug({}, args), "2-tasks")
        args.task = ["nightly/smart-hf-search"]
        self.assertEqual(resolve_target_slug({}, args), "smart-hf-search")


class TestMountVarsExpand(unittest.TestCase):
    """Every ${VAR} a config mounts must be one run.py substitutes.

    Harbor expands ${VAR} under agents[].env but not under environment.mounts,
    so a name run.py does not know reaches Harbor as a literal bind path. The
    agy configs used to depend on the eval_run.sh chain exporting nine such
    names; run.py produces them itself now, so the assertion is against
    _MOUNT_VARS alone and that chain is gone.
    """

    def test_every_mounted_var_is_substitutable(self) -> None:
        known = set(_RUN_MOD._MOUNT_VARS)
        pattern = re.compile(r"\$\{([A-Z_][A-Z0-9_]*)\}")
        for cfg in sorted(CONFIGS_DIR.glob("**/*.yaml")):
            data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
            for mount in (data.get("environment") or {}).get("mounts") or []:
                fields = f'{mount.get("source", "")} {mount.get("target", "")}'
                for var in pattern.findall(fields):
                    with self.subTest(config=cfg.name, var=var):
                        self.assertIn(
                            var, known,
                            f"{cfg.name} mounts ${{{var}}}, which _MOUNT_VARS "
                            "does not substitute; Harbor would receive it "
                            "literally")

    def test_host_auth_exports_what_configs_mount(self) -> None:
        """setup_host_auth must actually produce the names it promises."""
        with patch.dict(os.environ, {}, clear=False):
            _RUN_MOD.setup_host_auth()
            for var in ("HOST_ADC", "HOST_KUBECONFIG", "EVAL_VERTEX_ADC",
                        "HOST_AGY_SESSION_SUPERVISOR_HOOK",
                        "HOST_AGY_SESSION_SUPERVISOR",
                        "HOST_CLAUDE_SESSION_SUPERVISOR_HOOK",
                        "HOST_CLAUDE_SESSION_SUPERVISOR"):
                with self.subTest(var=var):
                    self.assertTrue(os.environ.get(var),
                                    f"{var} not exported by setup_host_auth")


class TestStagingAnswers(unittest.TestCase):
    """The installer is answered with the config's agent compute environment."""

    def test_agent_env_becomes_the_answers(self) -> None:
        cfg = {
            "agents": [{
                "name": "claude-code",
                "env": {
                    "COMPUTE_BACKEND": "gke_pod",
                    "GKE_POD": "my-test-pod",
                    "GKE_NAMESPACE": "test-ns",
                },
            }],
        }
        with patch.object(_RUN_MOD.subprocess, "run"), \
             patch.dict(os.environ, {}, clear=False):
            stage_package_if_needed(cfg, Path("/tmp/cfg.yaml"))
            written = Path(os.environ["STAGED_WORKSPACE"]).parent
        answers = yaml.safe_load((written / "answers.json").read_text())
        self.assertEqual(answers["backend"], "gke_pod")
        self.assertEqual(answers["pod"], "my-test-pod")
        self.assertEqual(answers["namespace"], "test-ns")

    def test_local_backend_env_becomes_answers(self) -> None:
        cfg = {
            "agents": [{
                "name": "claude-code",
                "env": {
                    "COMPUTE_BACKEND": "local",
                },
            }],
        }
        with patch.object(_RUN_MOD.subprocess, "run"), \
             patch.dict(os.environ, {}, clear=False):
            stage_package_if_needed(cfg, Path("/tmp/cfg2.yaml"))
            written = Path(os.environ["STAGED_WORKSPACE"]).parent
        answers = yaml.safe_load((written / "answers.json").read_text())
        self.assertEqual(answers, {"backend": "local"})


class TestDatasetSetupHook(unittest.TestCase):
    """A dataset shipping setup.sh gets it run before Harbor reads its tasks.

    Only jaxbench needs this: its task directories ship task.toml and base.py,
    while the Dockerfile and instruction.md are staged from common/ and
    gitignored. See the TODO on run_dataset_setup_if_present.
    """

    def _ran(self, config, has_setup_sh: bool = True):
        with (
                patch.object(_RUN_MOD.subprocess, "run") as mock_run,
                patch.object(Path, "is_file", return_value=has_setup_sh),
        ):
            run_dataset_setup_if_present(config)
            return [c[0][0] for c in mock_run.call_args_list]

    def test_dataset_with_setup_sh_is_staged(self) -> None:
        calls = self._ran(
            {"datasets": [{
                "path": "eval/datasets/jaxbench-level1"
            }]})
        self.assertEqual(len(calls), 1)
        self.assertTrue(
            str(calls[0][1]).endswith("datasets/jaxbench-level1/setup.sh"))

    def test_single_task_stages_its_dataset(self) -> None:
        """--task selects a leaf, but setup.sh lives at the dataset root."""
        calls = self._ran(
            {"tasks": [{
                "path": "eval/datasets/jaxbench-level1/8p-gemm"
            }]})
        self.assertEqual(len(calls), 1)
        self.assertTrue(
            str(calls[0][1]).endswith("datasets/jaxbench-level1/setup.sh"))

    def test_dataset_without_setup_sh_is_a_no_op(self) -> None:
        self.assertEqual(
            self._ran({"datasets": [{
                "path": "eval/datasets/smoke-check"
            }]},
                      has_setup_sh=False), [])

    def test_path_outside_datasets_is_ignored(self) -> None:
        self.assertEqual(
            self._ran({"tasks": [{
                "path": "/tmp/elsewhere"
            }]},
                      has_setup_sh=False), [])


class TestPinnedImageHasDockerfile(unittest.TestCase):
    """A task pinning docker_image must agree with a build-free Dockerfile.

    Harbor's GKE environment builds from environment/ and never reads
    docker_image (gke.py resolves the pod image from the Cloud Build output),
    so a pin with no Dockerfile fails at run time with FileNotFoundError --
    which is how six tpu-hello-world tasks were found to be unrunnable on GKE.

    Conversely, local Docker Harbor skips building environment/Dockerfile
    whenever docker_image is pinned (should_use_prebuilt_docker_image returns
    True), so any RUN/COPY/ADD build layer in that Dockerfile would be silently
    dropped locally.
    """

    @staticmethod
    def _build_layers(dockerfile_text: str) -> list[str]:
        """Returns RUN/COPY/ADD instruction lines from a Dockerfile."""
        layers: list[str] = []
        in_continuation = False
        for raw_line in dockerfile_text.splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if not in_continuation:
                opcode = stripped.split(None, 1)[0].upper()
                if opcode in ("RUN", "COPY", "ADD"):
                    layers.append(stripped)
            in_continuation = stripped.endswith("\\")
        return layers

    def test_pin_and_dockerfile_agree(self) -> None:
        import tomllib
        for task_toml in sorted(DATASETS_DIR.glob("**/task.toml")):
            data = tomllib.loads(task_toml.read_text(encoding="utf-8"))
            pinned = (data.get("environment") or {}).get("docker_image")
            if not pinned:
                continue
            dockerfile = task_toml.parent / "environment" / "Dockerfile"
            rel = task_toml.parent.relative_to(DATASETS_DIR)
            with self.subTest(task=str(rel)):
                self.assertTrue(
                    dockerfile.is_file(),
                    f"{rel} pins docker_image but has no environment/Dockerfile;"
                    " Harbor's GKE path builds from environment/ and will fail"
                )
                dockerfile_text = dockerfile.read_text(encoding="utf-8")
                froms = [
                    ln.split(None, 1)[1].strip()
                    for ln in dockerfile_text.splitlines()
                    if ln.startswith("FROM ")
                ]
                self.assertIn(
                    pinned, froms,
                    f"{rel} Dockerfile FROM does not match its docker_image pin"
                )
                layers = self._build_layers(dockerfile_text)
                if layers:
                    self.fail(
                        f"{rel} pins docker_image but its environment/Dockerfile "
                        f"defines build layers ({layers[0]!r}...) that local "
                        "Docker Harbor silently skips; drop docker_image so "
                        "Harbor builds the Dockerfile")

    def test_build_layer_detection(self) -> None:
        clean = ("# RUN should be ignored in comments\n"
                 "FROM example.com/base@sha256:abc\n"
                 "WORKDIR /workspace\n"
                 "ENV FOO=bar\n"
                 "LABEL maintainer=test\n")
        self.assertEqual(self._build_layers(clean), [])

        with_layers = ("FROM example.com/base@sha256:abc\n"
                       "RUN mkdir -p /workspace/workload && \\\n"
                       "    echo hello > /workspace/workload/job.yaml\n"
                       "COPY --from=builder /src /workspace/\n"
                       "add data.tar.gz /workspace/\n")
        layers = self._build_layers(with_layers)
        self.assertEqual(len(layers), 3)
        self.assertTrue(layers[0].startswith("RUN "))
        self.assertTrue(layers[1].startswith("COPY "))
        self.assertTrue(layers[2].startswith("add "))


class TestCheckDependencies(unittest.TestCase):
    """Unit tests for runtime dependency verification."""

    def test_harbor_present(self) -> None:
        with patch("shutil.which", return_value="/usr/local/bin/harbor"):
            check_dependencies()

    def test_harbor_missing_raises_runtime_error(self) -> None:
        with patch("shutil.which", return_value=None):
            with self.assertRaises(RuntimeError) as ctx:
                check_dependencies()
            self.assertIn("harbor", str(ctx.exception))
            self.assertIn("./eval/setup.sh", str(ctx.exception))


class TestSetupHostAuthSupervisorVariables(unittest.TestCase):
    """Unit tests for supervisor hook variables and quota project export."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.adc_file = self.temp_dir / "adc.json"
        self.adc_file.write_text(
            '{"client_id": "test", "quota_project_id": "test-p"}',
            encoding="utf-8")
        self.kube_file = self.temp_dir / "kubeconfig"
        self.kube_file.write_text("apiVersion: v1", encoding="utf-8")

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_supervisor_hooks_exported(self) -> None:
        with patch.dict(os.environ, {
                "GOOGLE_APPLICATION_CREDENTIALS": str(self.adc_file),
                "KUBECONFIG": str(self.kube_file),
                "VERTEXAI_PROJECT": "my-project",
        },
                        clear=False):
            setup_host_auth()
            self.assertEqual(os.environ.get("QUOTA_PROJECT"), "my-project")
            self.assertIn("HOST_AGY_SESSION_SUPERVISOR_HOOK", os.environ)
            self.assertIn("HOST_AGY_SESSION_SUPERVISOR", os.environ)
            self.assertIn("HOST_CLAUDE_SESSION_SUPERVISOR_HOOK", os.environ)
            self.assertIn("HOST_CLAUDE_SESSION_SUPERVISOR", os.environ)


class TestRenderConfigPathNormalization(unittest.TestCase):
    """Unit tests for path normalization in render_config."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.cfg_path = self.temp_dir / "cfg.yaml"
        self.cfg_path.touch()

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_dataset_relative_path_normalized(self) -> None:
        raw_config = {
            "job_name": "test",
            "datasets": [{
                "path": "datasets/smoke-check"
            }],
        }
        rendered_path = render_config(raw_config, self.cfg_path, self.temp_dir)
        rendered = yaml.safe_load(rendered_path.read_text(encoding="utf-8"))
        self.assertEqual(rendered["datasets"][0]["path"],
                         "eval/datasets/smoke-check")

    def test_task_relative_path_normalized(self) -> None:
        raw_config = {
            "job_name": "test",
            "tasks": [{
                "path": "datasets/smoke-check/preflight-check"
            }],
        }
        rendered_path = render_config(raw_config, self.cfg_path, self.temp_dir)
        rendered = yaml.safe_load(rendered_path.read_text(encoding="utf-8"))
        self.assertEqual(rendered["tasks"][0]["path"],
                         "eval/datasets/smoke-check/preflight-check")

    def test_already_normalized_path_preserved(self) -> None:
        raw_config = {
            "job_name": "test",
            "datasets": [{
                "path": "eval/datasets/smoke-check"
            }],
        }
        rendered_path = render_config(raw_config, self.cfg_path, self.temp_dir)
        rendered = yaml.safe_load(rendered_path.read_text(encoding="utf-8"))
        self.assertEqual(rendered["datasets"][0]["path"],
                         "eval/datasets/smoke-check")


class TestPublishGithubStepSummary(unittest.TestCase):
    """Unit tests for publishing Harbor Hub links to GITHUB_STEP_SUMMARY."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.summary_file = self.temp_dir / "step_summary.md"

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_noop_when_no_path_and_no_env(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            publish_github_step_summary([{
                "job_name": "test"
            }],
                                        upload_enabled=True)
            self.assertFalse(self.summary_file.exists())

    def test_noop_when_empty_results(self) -> None:
        publish_github_step_summary([],
                                    upload_enabled=True,
                                    summary_path=self.summary_file)
        self.assertFalse(self.summary_file.exists())

    def test_writes_summary_with_hub_link_and_trials(self) -> None:
        results = [{
            "config_path":
            Path("eval/configs/agy/agent-suite.yaml"),
            "job_name":
            "test_job_123",
            "job_dir":
            self.temp_dir / "test_job_123",
            "hub_url":
            "https://harbor.example.com/jobs/123",
            "upload_succeeded":
            True,
            "eval_passed":
            True,
            "trial_summaries": [
                {
                    "trial_name": "trial_1",
                    "score": 1.0,
                    "passed": True
                },
                {
                    "trial_name": "trial_2",
                    "score": 0.0,
                    "passed": False
                },
            ],
        }]

        publish_github_step_summary(results,
                                    upload_enabled=True,
                                    summary_path=self.summary_file)

        self.assertTrue(self.summary_file.exists())
        content = self.summary_file.read_text(encoding="utf-8")
        self.assertIn("Harbor Evaluation: `test_job_123`", content)
        self.assertIn("✅ Passed", content)
        self.assertIn(
            "[https://harbor.example.com/jobs/123](https://harbor.example.com/jobs/123)",
            content)
        self.assertIn("| `trial_1` | 1.00 | ✅ PASS |", content)
        self.assertIn("| `trial_2` | 0.00 | ❌ FAIL |", content)

    def test_writes_summary_upload_disabled(self) -> None:
        results = [{
            "config_path":
            Path("eval/configs/claude-code/agent-suite.yaml"),
            "job_name":
            "test_job_456",
            "job_dir":
            self.temp_dir / "test_job_456",
            "hub_url":
            None,
            "upload_succeeded":
            False,
            "eval_passed":
            False,
            "trial_summaries": [],
        }]

        publish_github_step_summary(results,
                                    upload_enabled=False,
                                    summary_path=self.summary_file)

        content = self.summary_file.read_text(encoding="utf-8")
        self.assertIn("Harbor Evaluation: `test_job_456`", content)
        self.assertIn("❌ Failed", content)
        self.assertIn("upload disabled; job: `test_job_456`", content)

    def test_writes_summary_upload_failed(self) -> None:
        results = [{
            "config_path": Path("eval/configs/agy/agent-suite.yaml"),
            "job_name": "test_job_789",
            "job_dir": self.temp_dir / "test_job_789",
            "hub_url": "https://harbor.example.com/jobs/789",
            "upload_succeeded": False,
            "eval_passed": True,
            "trial_summaries": [],
        }]

        publish_github_step_summary(results,
                                    upload_enabled=True,
                                    summary_path=self.summary_file)

        content = self.summary_file.read_text(encoding="utf-8")
        self.assertIn("upload failed", content)
        self.assertIn(
            "[https://harbor.example.com/jobs/789](https://harbor.example.com/jobs/789)",
            content)

    def _summary_with(self, trials: list[dict]) -> str:
        publish_github_step_summary(
            [{
                "config_path": Path("eval/configs/agy/agent-suite.yaml"),
                "job_name": "test_job_fr",
                "hub_url": None,
                "upload_succeeded": False,
                "eval_passed": False,
                "trial_summaries": trials,
            }],
            upload_enabled=False,
            summary_path=self.summary_file)
        return self.summary_file.read_text(encoding="utf-8")

    def test_writes_failure_report_only_for_failed_trials(self) -> None:
        content = self._summary_with([
            {
                "trial_name": "ok_trial",
                "score": 1.0,
                "passed": True,
                "failure_report": "PASSING REPORT",
            },
            {
                "trial_name": "bad_trial",
                "score": 0.5,
                "passed": False,
                "failure_report": "**Verdict:** broke at Step 7.",
            },
        ])
        self.assertIn("<details open>", content)
        self.assertIn("Explanation of failures</b>: <code>bad_trial</code>",
                      content)
        self.assertIn("**Verdict:** broke at Step 7.", content)
        self.assertNotIn("PASSING REPORT", content)
        self.assertLess(content.index("| `bad_trial` |"),
                        content.index("broke at Step 7"))
        self.assertLess(content.index("broke at Step 7"),
                        content.rindex("---"))

    def test_failed_trial_without_report_adds_nothing(self) -> None:
        content = self._summary_with([{
            "trial_name": "bad_trial",
            "score": 0.0,
            "passed": False,
        }])
        self.assertIn("| `bad_trial` | 0.00 | ❌ FAIL |", content)
        self.assertNotIn("<details", content)

    def test_failure_report_is_truncated_for_summary(self) -> None:
        content = self._summary_with([{
            "trial_name": "bad_trial",
            "score": 0.0,
            "passed": False,
            "failure_report": "y" * 200_000,
        }])
        self.assertIn(
            "truncated; see the trial's verifier/reward-details.json", content)
        self.assertLess(len(content), 100_000)


class TestReadFailureReport(unittest.TestCase):
    """Unit tests for extracting the failure_report judge's output."""

    def setUp(self) -> None:
        self.job_dir = Path(tempfile.mkdtemp(prefix="test_failure_report_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.job_dir, ignore_errors=True)

    def _trial(self, name: str, reward: float, details: object | None) -> Path:
        trial_dir = self.job_dir / name
        (trial_dir / "verifier").mkdir(parents=True)
        (trial_dir / "result.json").write_text(json.dumps({
            "trial_name": name,
            "verifier_result": {
                "rewards": {
                    "reward": reward
                }
            },
        }),
                                               encoding="utf-8")
        if details is not None:
            text = details if isinstance(details, str) else json.dumps(details)
            (trial_dir / "verifier" / "reward-details.json").write_text(
                text, encoding="utf-8")
        return trial_dir

    @staticmethod
    def _details(reasoning: str) -> dict:
        # The shape rewardkit writes for a tests/failure_report/judge.toml.
        return {
            "expectations": {
                "score": 1.0,
                "criteria": [{
                    "name": "x",
                    "reasoning": "ok"
                }]
            },
            "failure_report": {
                "score":
                0.0,
                "kind":
                "llm",
                "criteria": [{
                    "name": "failure_report",
                    "value": 0.0,
                    "reasoning": reasoning,
                }],
            },
        }

    def test_reads_reasoning(self) -> None:
        trial = self._trial("t", 0.0, self._details("**Verdict:** Step 3."))
        self.assertEqual(_RUN_MOD.read_failure_report(trial),
                         "**Verdict:** Step 3.")

    def test_none_when_task_has_no_failure_report_judge(self) -> None:
        details = self._details("x")
        del details["failure_report"]
        trial = self._trial("t", 0.0, details)
        self.assertIsNone(_RUN_MOD.read_failure_report(trial))

    def test_none_when_details_missing_or_malformed(self) -> None:
        self.assertIsNone(
            _RUN_MOD.read_failure_report(self._trial("a", 0.0, None)))
        self.assertIsNone(
            _RUN_MOD.read_failure_report(self._trial("b", 0.0, "{not json")))
        self.assertIsNone(
            _RUN_MOD.read_failure_report(self._trial("c", 0.0, [1, 2])))
        self.assertIsNone(
            _RUN_MOD.read_failure_report(
                self._trial("d", 0.0, {"failure_report": {
                    "criteria": "?"
                }})))
        self.assertIsNone(
            _RUN_MOD.read_failure_report(
                self._trial("e", 0.0, self._details("  "))))
        self.assertIsNone(_RUN_MOD.read_failure_report(self.job_dir / "nope"))

    def test_check_job_scores_attaches_report_when_present(self) -> None:
        self._trial("with_report", 0.5, self._details("REPORT"))
        self._trial("without_report", 0.0, {"expectations": {}})
        self._trial("no_details", 1.0, None)
        (self.job_dir / "result.json").write_text("{}", encoding="utf-8")

        _, summaries = check_job_scores(self.job_dir)
        by_name = {s["trial_name"]: s for s in summaries}
        self.assertEqual(by_name["with_report"]["failure_report"], "REPORT")
        self.assertNotIn("failure_report", by_name["without_report"])
        self.assertNotIn("failure_report", by_name["no_details"])


class TestFailureReportJudges(unittest.TestCase):
    """Every failure_report judge must be excluded from its task's score."""

    def test_judge_and_zero_weight_come_together(self) -> None:
        import tomllib

        for reward_toml in sorted(DATASETS_DIR.glob("*/*/tests/reward.toml")):
            tests_dir = reward_toml.parent
            has_judge = (tests_dir / "failure_report" / "judge.toml").is_file()
            specs = tomllib.loads(reward_toml.read_text(encoding="utf-8")).get(
                "reward", [])
            weights = [(s.get("weights") or {}).get("failure_report")
                       for s in specs]
            with self.subTest(
                    task=str(tests_dir.parent.relative_to(DATASETS_DIR))):
                if has_judge:
                    # A child directory counts with weight 1.0 unless the
                    # parent overrides it; [judge].weight does not apply.
                    self.assertTrue(specs, "reward.toml has no [[reward]]")
                    self.assertTrue(all(w == 0.0 for w in weights), weights)
                else:
                    # rewardkit rejects weights naming a missing input.
                    self.assertTrue(all(w is None for w in weights), weights)


class TestHarborJobMonitor(unittest.TestCase):
    """Unit tests for HarborJobMonitor live log streaming and heartbeats."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_job_monitor_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_parser_options(self) -> None:
        parser = build_parser()
        args = parser.parse_args([
            "--config", "claude-code/agent-suite", "--dataset", "smoke-check"
        ])
        self.assertFalse(args.stream_logs)
        self.assertEqual(args.heartbeat_interval, 30.0)

        args_stream = parser.parse_args([
            "--config", "claude-code/agent-suite", "--dataset", "smoke-check",
            "--stream-logs", "--heartbeat-interval", "10.0"
        ])
        self.assertTrue(args_stream.stream_logs)
        self.assertEqual(args_stream.heartbeat_interval, 10.0)

    def test_monitor_stages(self) -> None:
        monitor = HarborJobMonitor(self.temp_dir, "test_job")
        trial_dir = self.temp_dir / "my_trial__abc123"
        trial_dir.mkdir(parents=True)

        # 1. Config present -> env stage
        (trial_dir / "config.json").write_text("{}", encoding="utf-8")
        monitor._poll()
        self.assertEqual(monitor._stages.get("my_trial__abc123"), "env")

        # 2. Agent output present -> agent stage
        agent_dir = trial_dir / "agent"
        agent_dir.mkdir()
        (agent_dir / "claude-code.txt").write_text("output", encoding="utf-8")
        monitor._poll()
        self.assertEqual(monitor._stages.get("my_trial__abc123"), "agent")

        # 3. Verifier output present -> verifier stage
        verifier_dir = trial_dir / "verifier"
        verifier_dir.mkdir()
        (verifier_dir / "test-stdout.txt").write_text("test", encoding="utf-8")
        monitor._poll()
        self.assertEqual(monitor._stages.get("my_trial__abc123"), "verifier")

        # 4. Result present -> finished stage
        res_file = trial_dir / "result.json"
        res_file.write_text(
            json.dumps({
                "trial_name": "my_trial__abc123",
                "verifier_result": {
                    "rewards": {
                        "reward": 1.0
                    }
                }
            }),
            encoding="utf-8",
        )
        monitor._poll()
        self.assertEqual(monitor._stages.get("my_trial__abc123"), "finished")

    def test_monitor_failed_trial(self) -> None:
        monitor = HarborJobMonitor(self.temp_dir, "test_job")
        trial_dir = self.temp_dir / "failed_trial__xyz"
        trial_dir.mkdir(parents=True)
        res_file = trial_dir / "result.json"
        res_file.write_text(
            json.dumps({
                "trial_name": "failed_trial__xyz",
                "exception_info": {
                    "type": "TimeoutError"
                }
            }),
            encoding="utf-8",
        )

        monitor._poll()
        self.assertEqual(monitor._stages.get("failed_trial__xyz"), "finished")

    def test_monitor_lifecycle(self) -> None:
        monitor = HarborJobMonitor(self.temp_dir,
                                   "test_job",
                                   heartbeat_interval_sec=0.1)
        trial_dir = self.temp_dir / "test_trial"
        trial_dir.mkdir(parents=True)
        (trial_dir / "config.json").write_text("{}", encoding="utf-8")

        monitor.start()
        (trial_dir / "result.json").write_text("{}", encoding="utf-8")
        monitor.stop()
        self.assertEqual(monitor._stages.get("test_trial"), "finished")


class TestWholePackage(unittest.TestCase):
    """Every config installs the whole package; a control arm, nothing."""

    def test_skills_picks_a_debugging_subset(self) -> None:
        args = build_parser().parse_args(
            ["-c", "claude-code/agent-suite", "--skills", "tpu-agent"])
        self.assertEqual(["tpu-agent"], args.skills)

    def test_a_subset_is_named_in_the_job(self) -> None:
        path = CONFIGS_DIR / "claude-code" / "agent-suite.yaml"
        name = generate_job_name(load_config(path),
                                 path,
                                 build_parser().parse_args(
                                     ["-c", "claude-code/agent-suite"]),
                                 timestamp="t",
                                 skills=["tpu-agent"])
        self.assertIn("_cc-agent-suite-subset-agent-v6e_", name)

    def test_stub_specialists_are_named_in_the_job(self) -> None:
        path = CONFIGS_DIR / "claude-code" / "agent-suite.yaml"
        name = generate_job_name(load_config(path),
                                 path,
                                 build_parser().parse_args(
                                     ["-c", "claude-code/agent-suite"]),
                                 timestamp="t",
                                 stub_specialists=True)
        self.assertIn("_cc-agent-suite-stubs-v6e_", name)

    def test_another_package_is_named_in_the_job(self) -> None:
        # PACKAGE_MANIFEST=package.experimental.json is another system under
        # test, so its runs must not join the release runs on a dashboard.
        path = CONFIGS_DIR / "claude-code" / "agent-suite.yaml"
        args = build_parser().parse_args(["-c", "claude-code/agent-suite"])
        with patch.dict(os.environ,
                        {"PACKAGE_MANIFEST": "package.experimental.json"}):
            name = generate_job_name(load_config(path),
                                     path,
                                     args,
                                     timestamp="t")
        self.assertIn("_cc-agent-suite-experimental-v6e_", name)
        with patch.dict(os.environ, {"PACKAGE_MANIFEST": ""}):
            self.assertIn(
                "_cc-agent-suite-v6e_",
                generate_job_name(load_config(path), path, args,
                                  timestamp="t"))

    def test_a_control_arm_is_not_named_for_a_package(self) -> None:
        # It installs nothing, whatever PACKAGE_MANIFEST says.
        path = CONFIGS_DIR / "claude-code" / "baseline.yaml"
        args = build_parser().parse_args(["-c", "claude-code/baseline"])
        with patch.dict(os.environ,
                        {"PACKAGE_MANIFEST": "package.experimental.json"}):
            name = generate_job_name(load_config(path),
                                     path,
                                     args,
                                     timestamp="t")
        self.assertNotIn("experimental", name)

    def _main(self, *argv: str, **env: str) -> str:
        task = Path(tempfile.mkdtemp()) / "task1"
        task.mkdir()
        (task / "task.toml").write_text("", encoding="utf-8")
        err = io.StringIO()
        with patch("sys.argv", ["run.py", *argv, "-t", str(task)]), \
             patch.dict(os.environ, env), \
             patch.object(_RUN_MOD, "check_dependencies"), \
             patch.object(_RUN_MOD, "setup_host_auth"), \
             patch.object(_RUN_MOD, "stage_package_if_needed") as stage, \
             contextlib.redirect_stderr(err), \
             self.assertRaises(SystemExit) as exited:
            _RUN_MOD.main()
        self.assertEqual(1, exited.exception.code)
        stage.assert_not_called()
        return err.getvalue()

    def test_a_subset_of_a_baseline_is_refused(self) -> None:
        self.assertIn(
            "control arm",
            self._main("-c", "claude-code/baseline", "--skills", "tpu-agent"))

    def test_a_subset_in_ci_is_refused(self) -> None:
        self.assertIn(
            "CI runs the whole package",
            self._main("-c",
                       "claude-code/agent-suite",
                       "--skills",
                       "tpu-agent",
                       GITHUB_RUN_ID="1"))

    def test_an_unknown_skill_is_refused(self) -> None:
        self.assertIn(
            "tpu-nope",
            self._main("-c", "claude-code/agent-suite", "--skills",
                       "tpu-nope"))

    def test_an_experimental_skill_needs_the_experimental_package(
            self) -> None:
        # close-gaps ships in package.experimental.json only, so the release
        # package refuses it; PACKAGE_MANIFEST=package.experimental.json's
        # check is the same call against its own manifest (TestPackageManifest
        # in test_utils.py).
        self.assertIn(
            "close-gaps",
            self._main("-c", "claude-code/agent-suite", "--skills",
                       "close-gaps"))

    def test_render_config_filters_custom_eval_keys(self) -> None:
        cfg = {
            "agents": [{
                "name": "claude-code"
            }],
            "compute": {
                "backend": "local"
            },
            "version": "v2",
            "datasets": [],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            rendered_path = render_config(cfg, Path("/tmp/dummy.yaml"),
                                          Path(tmpdir))
            written = yaml.safe_load(rendered_path.read_text())
            self.assertNotIn("compute", written)
            self.assertNotIn("version", written)
            self.assertIn("agents", written)

    def test_a_key_that_once_chose_skills_is_refused(self) -> None:
        for cfg in ({
                "stage_skills": ["tpu-agent"]
        }, {
                "agents": [{
                    "kwargs": {
                        "package_dir": []
                    }
                }]
        }):
            with self.subTest(cfg=cfg):
                with self.assertRaisesRegex(RuntimeError, "no longer exist"):
                    _RUN_MOD.reject_removed_keys(cfg, Path("x.yaml"))

    def test_an_agent_suite_config_stages_the_whole_package(self) -> None:
        cfg = {
            "agents": [{
                "name": "claude-code"
            }],
            "environment": {
                "mounts": []
            },
            "compute": {
                "backend": "local"
            },
        }
        with patch.object(_RUN_MOD, "stage_composite_package") as mock_stage:
            mock_stage.return_value = StagingResult(
                staged_root=Path("/tmp/staged_root"),
                staged_workspace=Path("/tmp/staged_root/workspace"),
                staged_dist=Path("/tmp/staged_root/claude-code/pkg"),
                central_pkg_dir=Path("/tmp/central"),
                is_empty=False,
            )
            updates = stage_package_if_needed(cfg,
                                              Path("/tmp/agent-suite.yaml"))
            apply_mount_updates(cfg, updates)
            mock_stage.assert_called_once_with(
                "claude-code",
                control_arm=False,
                skills=None,
                compute_answers=ANY,
                repo_root=ANY,
                manifest="package.release.json",
            )
            self.assertTrue(len(cfg["environment"]["mounts"]) > 0)

    def test_stage_package_if_needed_experimental_stages_its_manifest(
            self) -> None:
        cfg = {
            "agents": [{
                "name": "claude-code",
                "env": {
                    "PACKAGE_MANIFEST":
                    "${PACKAGE_MANIFEST:-package.release.json}"
                },
            }],
            "environment": {
                "mounts": []
            }
        }
        with patch.object(_RUN_MOD, "stage_composite_package") as mock_stage:
            mock_stage.return_value = StagingResult(
                staged_root=Path("/tmp/staged_root"),
                staged_workspace=Path("/tmp/staged_root/workspace"),
                staged_dist=Path("/tmp/staged_root/claude-code/pkg"),
                central_pkg_dir=Path("/tmp/central"),
                is_empty=False,
            )
            with patch.dict(os.environ,
                            {"PACKAGE_MANIFEST": "package.experimental.json"}):
                stage_package_if_needed(cfg, Path("/tmp/agent-suite.yaml"))
            mock_stage.assert_called_once_with(
                "claude-code",
                control_arm=False,
                skills=None,
                compute_answers=ANY,
                repo_root=ANY,
                manifest="package.experimental.json",
            )

    def test_stage_package_if_needed_refuses_an_unknown_manifest(self) -> None:
        # A typo must not quietly run the release package.
        cfg = {
            "agents": [{
                "name": "claude-code",
                "env": {
                    "PACKAGE_MANIFEST": "experimentl"
                },
            }],
        }
        with patch.object(_RUN_MOD, "stage_composite_package") as mock_stage:
            with self.assertRaisesRegex(RuntimeError, "experimentl"):
                stage_package_if_needed(cfg, Path("/tmp/agent-suite.yaml"))
            mock_stage.assert_not_called()

    def test_stage_package_if_needed_refuses_stubs_at_user_scope(self) -> None:
        # A user-scope arm installs the real specialists inside the trial, so
        # --stub-specialists must refuse it before staging anything.
        cfg = {
            "agents": [{
                "import_path":
                "eval.agents.user_scope:UserScopeClaudeCode",
            }],
        }
        with patch.object(_RUN_MOD, "stage_composite_package") as mock_stage:
            with self.assertRaisesRegex(RuntimeError, "user scope"):
                stage_package_if_needed(cfg,
                                        Path("/tmp/user-scope.yaml"),
                                        stub_specialists=True)
            mock_stage.assert_not_called()

    def test_stage_package_if_needed_refuses_missing_agent_persona(
            self) -> None:
        # Forgetting AGENT_PERSONA with package.train.json fails fast before
        # staging or launching containers, naming the available agents.
        cfg = {
            "agents": [{
                "name": "claude-code",
                "env": {
                    "PACKAGE_MANIFEST":
                    "${PACKAGE_MANIFEST:-package.release.json}"
                },
            }],
        }
        with patch.object(_RUN_MOD, "stage_composite_package") as mock_stage:
            with patch.dict(os.environ,
                            {"PACKAGE_MANIFEST": "package.train.json"}):
                with self.assertRaisesRegex(
                        RuntimeError,
                        "AGENT_PERSONA='tpu-agent'.*tpu-train-hillclimb"):
                    stage_package_if_needed(cfg, Path("/tmp/agent-suite.yaml"))
            mock_stage.assert_not_called()

            mock_stage.return_value = StagingResult(
                staged_root=Path("/tmp/staged_root"),
                staged_workspace=Path("/tmp/staged_root/workspace"),
                staged_dist=Path("/tmp/staged_root/claude-code/pkg"),
                central_pkg_dir=Path("/tmp/central"),
                is_empty=False,
            )
            with patch.dict(
                    os.environ, {
                        "PACKAGE_MANIFEST": "package.train.json",
                        "AGENT_PERSONA": "tpu-train-hillclimb",
                    }):
                updates = stage_package_if_needed(
                    cfg, Path("/tmp/agent-suite.yaml"))
            self.assertEqual(updates.env.get("AGENT_PERSONA"),
                             "tpu-train-hillclimb")

            with patch.dict(os.environ, {
                    "PACKAGE_MANIFEST": "package.train.json",
                    "AGENT_PERSONA": "",
            }):
                updates_empty = stage_package_if_needed(
                    cfg, Path("/tmp/agent-suite.yaml"))
            self.assertNotIn("AGENT_PERSONA", updates_empty.env)

    def test_stage_package_if_needed_control_arm_ignores_the_manifest(
            self) -> None:
        # A control arm installs nothing, so a bad value must not stop it.
        cfg = {
            "agents": [{
                "name": "claude-code",
                "env": {
                    "PACKAGE_MANIFEST": "experimentl"
                },
            }],
        }
        with patch.object(_RUN_MOD, "stage_composite_package") as mock_stage:
            mock_stage.return_value = StagingResult(
                staged_root=Path("/tmp/staged_root"),
                staged_workspace=Path("/tmp/staged_root/workspace"),
                staged_dist=Path("/tmp/staged_root/claude-code/pkg"),
                central_pkg_dir=Path("/tmp/central"),
                is_empty=True,
            )
            stage_package_if_needed(cfg, Path("/tmp/baseline.yaml"))
            self.assertTrue(mock_stage.call_args.kwargs["control_arm"])

    def test_stage_package_if_needed_baseline_mounts_supervisor_by_default(
            self) -> None:
        cfg = {
            "agents": [{
                "name": "claude-code"
            }],
            "environment": {
                "mounts": []
            },
        }
        with patch.object(_RUN_MOD, "stage_composite_package") as mock_stage:
            mock_stage.return_value = StagingResult(
                staged_root=Path("/tmp/staged_root"),
                staged_workspace=Path("/tmp/staged_root/workspace"),
                staged_dist=Path("/tmp/staged_root/claude-code/pkg"),
                central_pkg_dir=Path("/tmp/central"),
                is_empty=True,
            )
            updates = stage_package_if_needed(
                cfg, Path("/tmp/baseline_claude_v7.yaml"))
            apply_mount_updates(cfg, updates)
            mock_stage.assert_called_once_with(
                "claude-code",
                control_arm=True,
                skills=None,
                compute_answers=ANY,
                repo_root=ANY,
                manifest="package.release.json",
            )
            targets = {m["target"] for m in cfg["environment"]["mounts"]}
            self.assertIn("/usr/local/bin/claude_session_supervisor_hook.sh",
                          targets)
            self.assertIn("/usr/local/bin/claude_session_supervisor.sh",
                          targets)
            self.assertEqual(
                cfg["environment"]["env"]["BASH_ENV"],
                "/usr/local/bin/claude_session_supervisor_hook.sh",
            )


class TestJobNameGeneration(unittest.TestCase):
    """Unit tests for descriptive Harbor job name generation."""

    def test_target_always_first_with_task(self) -> None:
        args = argparse.Namespace(task="smoke-check/preflight-check",
                                  suite=None,
                                  dataset=None,
                                  job_name=None)
        cfg = {"agents": [{"name": "claude-code"}]}
        cfg_path = Path("eval/configs/claude-code/agent-suite.yaml")
        name = generate_job_name(cfg,
                                 cfg_path,
                                 args,
                                 timestamp="20260930-050000")
        self.assertTrue(name.startswith("preflight-check_cc-agent-suite_"))
        self.assertEqual(
            name, "preflight-check_cc-agent-suite_local_20260930-050000")

    def test_target_always_first_with_dataset(self) -> None:
        args = argparse.Namespace(task=None,
                                  suite=None,
                                  dataset="nightly",
                                  job_name=None)
        cfg = {"agents": [{"name": "claude-code"}]}
        cfg_path = Path("eval/configs/claude-code/agent-suite.yaml")
        name = generate_job_name(cfg,
                                 cfg_path,
                                 args,
                                 timestamp="20260930-050000")
        self.assertEqual(name, "nightly_cc-agent-suite_local_20260930-050000")

    def test_underscore_strictly_separates_four_segments(self) -> None:
        args = argparse.Namespace(task="gemma-onboarding",
                                  suite=None,
                                  dataset=None,
                                  job_name=None)
        cfg = {"agents": [{"name": "antigravity"}]}
        cfg_path = Path("eval/configs/agy/baseline.yaml")
        name = generate_job_name(cfg,
                                 cfg_path,
                                 args,
                                 timestamp="20260930-050000")
        segments = name.split("_")
        self.assertEqual(len(segments), 4)
        self.assertEqual(segments[0], "gemma-onboarding")
        self.assertEqual(segments[1], "agy-baseline")
        self.assertEqual(segments[2], "local")
        self.assertEqual(segments[3], "20260930-050000")

    def test_the_shipped_configs_name_their_arm(self) -> None:
        for name, sut in (("claude-code/agent-suite", "cc-agent-suite"),
                          ("claude-code/baseline", "cc-baseline"),
                          ("agy/agent-suite", "agy-agent-suite"),
                          ("agy/baseline", "agy-baseline")):
            path = CONFIGS_DIR / f"{name}.yaml"
            with self.subTest(config=name):
                self.assertEqual(resolve_sut_slug(load_config(path), path),
                                 sut)

    def test_env_slug_github_runner(self) -> None:
        with patch.dict(os.environ, {"GITHUB_RUN_ID": "12345678"}):
            self.assertEqual(resolve_env_slug(), "gh-12345678")

    def test_env_slug_local(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_env_slug(), "local")

    def test_github_nightly_job_name(self) -> None:
        args = argparse.Namespace(task=None,
                                  suite=None,
                                  dataset="nightly",
                                  job_name=None)
        cfg = {"agents": [{"name": "claude-code"}]}
        cfg_path = Path("eval/configs/claude-code/agent-suite.yaml")
        with patch.dict(os.environ, {"GITHUB_RUN_ID": "98765432"}):
            name = generate_job_name(cfg,
                                     cfg_path,
                                     args,
                                     timestamp="20260930-050000")
            self.assertEqual(
                name, "nightly_cc-agent-suite_gh-98765432_20260930-050000")

    def test_explicit_job_name_override(self) -> None:
        args = argparse.Namespace(task=None,
                                  suite=None,
                                  dataset="nightly",
                                  job_name="custom_eval_job")
        cfg = {"agents": [{"name": "claude-code"}]}
        cfg_path = Path("eval/configs/claude-code/agent-suite.yaml")
        name = generate_job_name(cfg,
                                 cfg_path,
                                 args,
                                 timestamp="20260930-050000")
        self.assertEqual(name, "custom_eval_job_20260930-050000")

    def test_max_length_safeguard(self) -> None:
        long_task = "a" * 150
        args = argparse.Namespace(task=long_task,
                                  suite=None,
                                  dataset=None,
                                  job_name=None)
        cfg = {"agents": [{"name": "claude-code"}]}
        cfg_path = Path("eval/configs/claude-code/agent-suite.yaml")
        name = generate_job_name(cfg,
                                 cfg_path,
                                 args,
                                 timestamp="20260930-050000",
                                 max_length=128)
        self.assertLessEqual(len(name), 128)
        self.assertTrue(name.endswith("_cc-agent-suite_local_20260930-050000"))

    def test_the_agy_config_generates_agy_agent_suite(self) -> None:
        args = argparse.Namespace(task=None,
                                  suite=None,
                                  dataset="smoke-check",
                                  job_name=None)
        cfg_path = CONFIGS_DIR / "agy" / "agent-suite.yaml"
        cfg = load_config(cfg_path)
        name = generate_job_name(cfg,
                                 cfg_path,
                                 args,
                                 timestamp="20260930-050000")
        self.assertEqual(
            name, "smoke-check_agy-agent-suite-v6e_local_20260930-050000")

    def test_generate_job_name_unique_within_same_second(self) -> None:
        cfg = {"agents": [{"name": "claude-code"}]}
        cfg_path = Path("eval/configs/claude-code/agent-suite.yaml")
        fixed_now = datetime(2026, 12, 15, 17, 45, 0)
        with patch.object(_RUN_MOD, "datetime") as mock_dt:
            mock_dt.now.return_value = fixed_now
            for job_name in (None, "manual-hc"):
                args = argparse.Namespace(task=None,
                                          suite=None,
                                          dataset="smoke-check",
                                          job_name=job_name)
                n1 = generate_job_name(cfg, cfg_path, args)
                n2 = generate_job_name(cfg, cfg_path, args)
                self.assertNotEqual(n1, n2)
                self.assertRegex(n1, r"_20261215-174500-[0-9a-f]{6}$")
                self.assertRegex(n2, r"_20261215-174500-[0-9a-f]{6}$")

    def test_accelerator_slug_resolution(self) -> None:
        self.assertEqual(resolve_accelerator_slug({}), "")
        self.assertEqual(
            resolve_accelerator_slug({
                "agents": [{
                    "env": {
                        "GKE_TPU_ACCELERATOR": "tpu-v6e-slice"
                    }
                }]
            }),
            "v6e",
        )
        self.assertEqual(
            resolve_accelerator_slug(
                {"agents": [{
                    "env": {
                        "GKE_TPU_ACCELERATOR": "tpu7x"
                    }
                }]}),
            "v7",
        )
        self.assertEqual(
            resolve_accelerator_slug({
                "agents": [{
                    "env": {
                        "GKE_TPU_ACCELERATOR": "tpu-v5-lite-podslice"
                    }
                }]
            }),
            "v5e",
        )
        with patch.dict(os.environ, {"ACCELERATOR": "v7"}):
            self.assertEqual(resolve_accelerator_slug({}), "v7")
        with patch.dict(os.environ, {"EVAL_ACCELERATOR": "tpu7x-8"}):
            self.assertEqual(
                resolve_accelerator_slug({
                    "agents": [{
                        "env": {
                            "GKE_TPU_ACCELERATOR":
                            "${GKE_TPU_ACCELERATOR:-tpu-v6e-slice}"
                        }
                    }]
                }),
                "v7",
            )
        # gce_tpu_vm on v7x must NOT inherit GKE_TPU_ACCELERATOR:-tpu-v6e-slice
        with patch.dict(os.environ, {
                "COMPUTE_BACKEND": "gce_tpu_vm",
                "GCE_TPU_NAME": "my-tpu7x-vm",
        }):
            self.assertEqual(
                resolve_accelerator_slug({
                    "agents": [{
                        "env": {
                            "COMPUTE_BACKEND":
                            "${COMPUTE_BACKEND:-gke_job}",
                            "GKE_TPU_ACCELERATOR":
                            "${GKE_TPU_ACCELERATOR:-tpu-v6e-slice}",
                        }
                    }]
                }),
                "v7",
            )
        # local CPU backend must NOT inherit GKE_TPU_ACCELERATOR:-tpu-v6e-slice
        with patch.dict(os.environ, {"COMPUTE_BACKEND": "local"}, clear=False):
            os.environ.pop("TPU_ACCELERATOR_TYPE", None)
            self.assertEqual(
                resolve_accelerator_slug({
                    "agents": [{
                        "env": {
                            "COMPUTE_BACKEND":
                            "${COMPUTE_BACKEND:-gke_job}",
                            "GKE_TPU_ACCELERATOR":
                            "${GKE_TPU_ACCELERATOR:-tpu-v6e-slice}",
                        }
                    }]
                }),
                "",
            )
        self.assertEqual(
            resolve_accelerator_slug({
                "agents": [{
                    "env": {
                        "GKE_TPU_ACCELERATOR":
                        "${GKE_TPU_ACCELERATOR:-tpu-v6e-slice}"
                    }
                }]
            }),
            "v6e",
        )

    def test_shared_capacity_config_generates_v7_job_name(self) -> None:
        args = argparse.Namespace(task=None,
                                  suite=None,
                                  dataset="smoke-check",
                                  job_name=None)
        cfg_path = CONFIGS_DIR / "agy" / "agent-suite-shared-capacity.yaml"
        cfg = {
            "agents": [{
                "name": "agy",
                "env": {
                    "COMPUTE_BACKEND": "gke_job",
                    "GKE_TPU_ACCELERATOR": "tpu7x",
                    "GKE_CLUSTER": "tpu7x-shared-cluster",
                },
            }]
        }
        name = generate_job_name(cfg,
                                 cfg_path,
                                 args,
                                 timestamp="20260930-050000")
        self.assertEqual(
            name, "smoke-check_agy-agent-suite-v7_local_20260930-050000")


class TestRunSuiteOption(unittest.TestCase):
    """Unit tests for -s / --suite evaluation suite option in run.py."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_suite_"))
        # main() asks git for the commit; these tests stub subprocess.run for
        # harbor, and TestExportGitRef covers the git side.
        git_ref = patch.object(_RUN_MOD, "export_git_ref")
        git_ref.start()
        self.addCleanup(git_ref.stop)
        conf = patch.object(_RUN_MOD, "EVAL_STORAGE_CONF_PATH",
                            self.temp_dir / "no_eval_storage.conf")
        conf.start()
        self.addCleanup(conf.stop)
        stage_env = patch.dict(os.environ, {
            "HARBOR_EVAL_BUCKET": "",
            "HARBOR_STAGE_GCS": "",
        })
        stage_env.start()
        self.addCleanup(stage_env.stop)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_parser_suite_flags(self) -> None:
        parser = build_parser()
        args, _ = parser.parse_known_args(
            ["-s", "knowledgebase/tpu_knowledge_qa"])
        self.assertEqual(args.suite, "knowledgebase/tpu_knowledge_qa")

        args, _ = parser.parse_known_args(["--suite", "my_suite.yaml"])
        self.assertEqual(args.suite, "my_suite.yaml")

    def test_available_suites(self) -> None:
        suites = available_suites().split(", ")
        self.assertIn("knowledgebase/tpu_knowledge_qa", suites)
        self.assertIn("nightly-functional", suites)

        # A directory of single-case task files is listed once, not per task.
        mock_suites_root = self.temp_dir / "suites"
        task_dir = mock_suites_root / "group" / "qa"
        task_dir.mkdir(parents=True)
        for name in ("task_a", "task_b"):
            (task_dir / f"{name}.yaml").write_text(
                "suite_name: group\n"
                "evaluation:\n"
                "  cases:\n"
                f"    - name: {name}\n",
                encoding="utf-8",
            )
        with patch.object(_RUN_MOD, "SUITES_DIR", mock_suites_root):
            mock_suites = available_suites().split(", ")
        self.assertIn("group/qa", mock_suites)
        self.assertNotIn("group/qa/task_a", mock_suites)

    def test_resolve_suite_directory(self) -> None:
        resolved = suite_index.resolve_suite("nightly-functional", SUITES_DIR,
                                             _RUN_MOD.REPO_ROOT)
        self.assertTrue(resolved.is_dir())
        self.assertEqual(resolved,
                         (SUITES_DIR / "nightly-functional").resolve())

    def test_resolve_suite_bare_name(self) -> None:
        resolved = suite_index.resolve_suite("knowledgebase/tpu_knowledge_qa",
                                             SUITES_DIR, _RUN_MOD.REPO_ROOT)
        self.assertTrue(resolved.is_file())
        self.assertEqual(resolved.stem, "tpu_knowledge_qa")
        self.assertEqual(resolved.suffix, ".yaml")

    def test_resolve_suite_with_extension(self) -> None:
        resolved = suite_index.resolve_suite(
            "knowledgebase/tpu_knowledge_qa.yaml", SUITES_DIR,
            _RUN_MOD.REPO_ROOT)
        self.assertTrue(resolved.is_file())
        self.assertEqual(resolved.name, "tpu_knowledge_qa.yaml")

    def test_resolve_suite_direct_path(self) -> None:
        suite_path = SUITES_DIR / "knowledgebase" / "tpu_knowledge_qa.yaml"
        resolved = suite_index.resolve_suite(str(suite_path), SUITES_DIR,
                                             _RUN_MOD.REPO_ROOT)
        self.assertEqual(resolved, suite_path.resolve())

    def test_resolve_suite_unknown_raises(self) -> None:
        with self.assertRaises(suite_index.SuiteLookupError) as ctx:
            suite_index.resolve_suite("nonexistent_suite_name", SUITES_DIR,
                                      _RUN_MOD.REPO_ROOT)
        self.assertIn("Suite 'nonexistent_suite_name' not found",
                      str(ctx.exception))
        self.assertIn("Available suites:", str(ctx.exception))

    def test_compile_suite_if_needed_compiles_on_every_call(self) -> None:
        mock_suites_root = self.temp_dir / "suites"
        mock_sub_dir = mock_suites_root / "test_cat"
        mock_sub_dir.mkdir(parents=True)
        suite_yaml = mock_sub_dir / "test_suite.yaml"
        suite_yaml.write_text("name: test_suite\n", encoding="utf-8")

        mock_dot_datasets = self.temp_dir / ".datasets"

        with patch.object(_RUN_MOD, "SUITES_DIR", mock_suites_root), \
             patch.object(_RUN_MOD, "DOT_DATASETS_DIR", mock_dot_datasets), \
             patch("eval.suite_to_harbor.suite_to_harbor.compile_suite"
                   ) as mock_compile:

            def fake_compile(src, dst, task_name_filter=None):
                t_dir = dst / "test_task"
                t_dir.mkdir(parents=True, exist_ok=True)
                (t_dir / "task.toml").write_text("", encoding="utf-8")

            mock_compile.side_effect = fake_compile

            # 1. First compilation
            target_dir = compile_suite_if_needed(suite_yaml)
            self.assertEqual(target_dir,
                             mock_dot_datasets / "test_cat" / "test_suite")
            self.assertEqual(mock_compile.call_count, 1)

            # 2. Second call clears stale tasks and compiles again
            stale = target_dir / "old_task"
            stale.mkdir()
            target_dir2 = compile_suite_if_needed(suite_yaml)
            self.assertEqual(target_dir2, target_dir)
            self.assertEqual(mock_compile.call_count, 2)
            self.assertFalse(stale.exists())

    def test_compile_suite_if_needed_sibling_suites_are_independent(
            self) -> None:
        mock_suites_root = self.temp_dir / "suites"
        mock_sub_dir = mock_suites_root / "cset"
        mock_sub_dir.mkdir(parents=True)
        suite_a = mock_sub_dir / "suite_a.yaml"
        suite_b = mock_sub_dir / "suite_b.yaml"
        top_level = mock_suites_root / "top-level.yaml"
        for suite in (suite_a, suite_b, top_level):
            suite.write_text("suite_name: shared\n", encoding="utf-8")

        mock_dot_datasets = self.temp_dir / ".datasets"

        with patch.object(_RUN_MOD, "SUITES_DIR", mock_suites_root), \
             patch.object(_RUN_MOD, "DOT_DATASETS_DIR", mock_dot_datasets), \
             patch("eval.suite_to_harbor.suite_to_harbor.compile_suite"
                   ) as mock_compile:

            def fake_compile(src, dst, task_name_filter=None):
                t_dir = dst / src.stem
                t_dir.mkdir(parents=True, exist_ok=True)
                (t_dir / "task.toml").write_text("", encoding="utf-8")

            mock_compile.side_effect = fake_compile

            target_a = compile_suite_if_needed(suite_a)
            # suite_a's freshly compiled tasks must not satisfy suite_b.
            target_b = compile_suite_if_needed(suite_b)
            target_top = compile_suite_if_needed(top_level)

            self.assertEqual(target_a, mock_dot_datasets / "cset" / "suite_a")
            self.assertEqual(target_b, mock_dot_datasets / "cset" / "suite_b")
            self.assertEqual(target_top, mock_dot_datasets / "top-level")
            self.assertEqual(mock_compile.call_count, 3)

    def test_compile_suite_if_needed_directory_is_one_dataset(self) -> None:
        mock_suites_root = self.temp_dir / "suites"
        suite_dir = mock_suites_root / "cset" / "qa"
        suite_dir.mkdir(parents=True)
        task_a = suite_dir / "task_a.yaml"
        task_b = suite_dir / "task_b.yaml"
        for task in (task_a, task_b):
            task.write_text("suite_name: cset\n", encoding="utf-8")

        mock_dot_datasets = self.temp_dir / ".datasets"

        with patch.object(_RUN_MOD, "SUITES_DIR", mock_suites_root), \
             patch.object(_RUN_MOD, "DOT_DATASETS_DIR", mock_dot_datasets), \
             patch("eval.suite_to_harbor.suite_to_harbor.compile_suite"
                   ) as mock_compile:

            def fake_compile(src, dst, task_name_filter=None):
                t_dir = dst / src.stem
                t_dir.mkdir(parents=True, exist_ok=True)
                (t_dir / "task.toml").write_text("", encoding="utf-8")
                return [t_dir]

            mock_compile.side_effect = fake_compile

            target = compile_suite_if_needed(suite_dir)
            self.assertEqual(target, mock_dot_datasets / "cset" / "qa")
            self.assertEqual(mock_compile.call_count, 2)
            self.assertEqual(sorted(p.name for p in target.iterdir()),
                             ["task_a", "task_b"])

            # Removing a task file drops its compiled task.
            task_b.unlink()
            compile_suite_if_needed(suite_dir)
            self.assertEqual(mock_compile.call_count, 3)
            self.assertEqual([p.name for p in target.iterdir()], ["task_a"])

    def test_compile_suite_if_needed_directory_rejects_duplicate_tasks(
            self) -> None:
        mock_suites_root = self.temp_dir / "suites"
        suite_dir = mock_suites_root / "dup"
        suite_dir.mkdir(parents=True)
        for name in ("one.yaml", "two.yaml"):
            (suite_dir / name).write_text("suite_name: dup\n",
                                          encoding="utf-8")

        with patch.object(_RUN_MOD, "SUITES_DIR", mock_suites_root), \
             patch.object(_RUN_MOD, "DOT_DATASETS_DIR",
                          self.temp_dir / ".datasets"), \
             patch("eval.suite_to_harbor.suite_to_harbor.compile_suite"
                   ) as mock_compile:
            mock_compile.side_effect = lambda src, dst: [dst / "same"]
            with self.assertRaises(ValueError) as ctx:
                compile_suite_if_needed(suite_dir)
            self.assertIn("both compile to task same", str(ctx.exception))

    def test_compile_suite_if_needed_out_of_tree_prefers_suite_name(
            self) -> None:
        suite_yaml = self.temp_dir / "external" / "custom.yaml"
        suite_yaml.parent.mkdir(parents=True)
        suite_yaml.write_text(
            "name: secondary-name\nsuite_name: Primary-Suite\n",
            encoding="utf-8",
        )
        mock_dot_datasets = self.temp_dir / ".datasets"
        with patch.object(_RUN_MOD, "SUITES_DIR", self.temp_dir / "suites"), \
             patch.object(_RUN_MOD, "DOT_DATASETS_DIR", mock_dot_datasets), \
             patch("eval.suite_to_harbor.suite_to_harbor.compile_suite"):
            target_dir = compile_suite_if_needed(suite_yaml)
        self.assertEqual(target_dir, mock_dot_datasets / "Primary-Suite")

    def test_task_file_directory_compiles_to_harbor_dataset(self) -> None:
        mock_suites_root = self.temp_dir / "suites"
        task_dir = mock_suites_root / "group" / "qa"
        task_dir.mkdir(parents=True)
        for name in ("task_a", "task_b"):
            (task_dir / f"{name}.yaml").write_text(
                "version: '1.0'\n"
                "suite_name: group\n"
                "environment:\n"
                "  base_image: python:3.12-slim\n"
                "evaluation:\n"
                "  judge_model: vertex_ai/gemini-4-neon\n"
                "  cases:\n"
                f"    - name: {name}\n"
                f"      prompt: Answer {name}.\n"
                "      expectations:\n"
                f"        - Mentions {name}.\n",
                encoding="utf-8",
            )
        mock_dot_datasets = self.temp_dir / ".datasets"
        with patch.object(_RUN_MOD, "SUITES_DIR", mock_suites_root), \
             patch.object(_RUN_MOD, "DOT_DATASETS_DIR", mock_dot_datasets):
            target = compile_suite_if_needed(
                suite_index.resolve_suite("group/qa", mock_suites_root,
                                          self.temp_dir))
        self.assertEqual(target, mock_dot_datasets / "group" / "qa")
        tasks = sorted(p.parent.name for p in target.glob("*/task.toml"))
        self.assertEqual(tasks, ["task_a", "task_b"])

    def test_require_dataset_error_message_mentions_suite(self) -> None:
        config = {"job_name": "test"}
        with self.assertRaises(RuntimeError) as ctx:
            require_dataset(config, Path("dummy.yaml"))
        msg = str(ctx.exception)
        self.assertIn("--suite <name>", msg)
        self.assertIn("Available suites:", msg)

    def test_resolve_task_arg_with_suite_target_dir(self) -> None:
        target_dir = self.temp_dir / "knowledgebase"
        t_dir = target_dir / "my_task"
        t_dir.mkdir(parents=True)
        (t_dir / "task.toml").write_text("", encoding="utf-8")

        key, entry = resolve_task_arg("my_task", str(target_dir))
        self.assertEqual(key, "tasks")
        self.assertEqual(entry["path"], str(t_dir.resolve()))

    def _run_main_with_suite(self, argv: list[str],
                             target_dir: Path) -> MagicMock:
        dummy_kube = self.temp_dir / "kubeconfig"
        dummy_kube.write_text("apiVersion: v1\nclusters: []", encoding="utf-8")
        creds = _RUN_MOD.GkeCredentials(kubeconfig_path=dummy_kube,
                                        token="dummy-token")
        with patch("sys.argv", argv), \
             patch.dict(os.environ, {
                 "HOST_ADC": str(self.temp_dir / "adc.json"),
                 "VERTEXAI_PROJECT": "test-project",
             }), \
             patch.object(_RUN_MOD,
                          "compile_suite_if_needed",
                          return_value=target_dir) as mock_compile, \
             patch.object(_RUN_MOD, "check_dependencies"), \
             patch.object(_RUN_MOD, "setup_host_auth"), \
             patch.object(_RUN_MOD, "setup_gke_credentials_if_needed", return_value=creds), \
             patch.object(_RUN_MOD, "setup_harbor_gke_kubeconfig_if_needed", return_value=dummy_kube), \
             patch("subprocess.run") as mock_run:
            mock_run.return_value.returncode = 0
            try:
                _RUN_MOD.main()
            except SystemExit as e:
                self.assertEqual(e.code, 0)
            return mock_compile

    def test_main_with_suite_compiles_and_sets_dataset(self) -> None:
        fake_target_dir = self.temp_dir / "fake_dataset"
        t_dir = fake_target_dir / "task1"
        t_dir.mkdir(parents=True)
        (t_dir / "task.toml").write_text("", encoding="utf-8")

        mock_compile = self._run_main_with_suite([
            "run.py", "-c", "claude-code/agent-suite", "-s",
            "knowledgebase/tpu_knowledge_qa", "--no-upload", "--no-report"
        ], fake_target_dir)
        mock_compile.assert_called_once()

    def test_main_with_suite_file_takes_several_tasks(self) -> None:
        suite_file = self.temp_dir / "sample.yaml"
        suite_file.write_text("suite_name: sample-suite\n", encoding="utf-8")
        fake_target_dir = self.temp_dir / "fake_dataset"
        for name in ("task1", "task2"):
            (fake_target_dir / name).mkdir(parents=True)
            (fake_target_dir / name / "task.toml").write_text("",
                                                              encoding="utf-8")

        with patch.object(_RUN_MOD, "apply_tasks",
                          wraps=_RUN_MOD.apply_tasks) as mock_apply:
            self._run_main_with_suite([
                "run.py", "-c", "claude-code/agent-suite", "-s",
                str(suite_file), "-t", "task1", "task2", "--no-upload",
                "--no-report"
            ], fake_target_dir)
        mock_apply.assert_called_once_with(ANY, ["task1", "task2"],
                                           dataset=str(fake_target_dir))

    def test_main_exits_cleanly_on_unknown_suite(self) -> None:
        cfg_file = self.temp_dir / "sample_cfg.yaml"
        cfg_file.write_text("agents:\n  - name: claude-code\n",
                            encoding="utf-8")
        suites_dir = self.temp_dir / "suites"
        suites_dir.mkdir()
        stderr = io.StringIO()
        with patch("sys.argv", [
            "run.py", "-c", str(cfg_file), "-s", "nonexistent_suite_name",
            "--no-upload", "--no-report"
        ]), patch.object(_RUN_MOD, "SUITES_DIR", suites_dir), \
           patch.object(_RUN_MOD, "check_dependencies"), \
           patch.object(_RUN_MOD, "setup_host_auth"), \
           contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as ctx:
                _RUN_MOD.main()
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("Error: Suite 'nonexistent_suite_name' not found",
                      stderr.getvalue())

    def test_main_propagates_suite_compile_error_with_note(self) -> None:
        cfg_file = self.temp_dir / "sample_cfg.yaml"
        cfg_file.write_text("agents:\n  - name: claude-code\n",
                            encoding="utf-8")
        broken_suite = self.temp_dir / "broken.yaml"
        broken_suite.write_text("evaluation: [unclosed\n", encoding="utf-8")
        with patch("sys.argv", [
            "run.py", "-c", str(cfg_file), "-s", str(broken_suite),
            "--no-upload", "--no-report"
        ]), patch.object(_RUN_MOD, "DOT_DATASETS_DIR",
                         self.temp_dir / ".datasets"), \
           patch.object(_RUN_MOD, "check_dependencies"), \
           patch.object(_RUN_MOD, "setup_host_auth"):
            with self.assertRaises(yaml.YAMLError) as ctx:
                _RUN_MOD.main()
        self.assertIn(f"Suite file: {broken_suite.resolve()}",
                      ctx.exception.__notes__)

    def test_main_exports_agy_adc_auth_when_configured(self):
        """When AGY_ADC_AUTH is declared in config environment.env, export it to harbor_env."""
        cfg_file = self.temp_dir / "agy_adc.yaml"
        cfg_file.write_text(
            "agents:\n"
            "  - name: antigravity\n"
            "environment:\n"
            "  env:\n"
            "    AGY_ADC_AUTH: 'true'\n",
            encoding="utf-8",
        )
        task_dir = self.temp_dir / "task1"
        task_dir.mkdir()
        (task_dir / "task.toml").write_text("", encoding="utf-8")

        with patch("sys.argv", [
            "run.py", "-c", str(cfg_file), "-t", str(task_dir),
            "--no-upload", "--no-report"
        ]), patch.object(_RUN_MOD, "check_dependencies"), \
           patch.object(_RUN_MOD, "setup_host_auth"), \
           patch("subprocess.run") as mock_run:
            mock_run.return_value.returncode = 0
            try:
                _RUN_MOD.main()
            except SystemExit as e:
                self.assertEqual(e.code, 0)

            harbor_calls = [
                c for c in mock_run.call_args_list
                if c.args and isinstance(c.args[0], list)
                and len(c.args[0]) >= 2 and Path(c.args[0][0]).name == "harbor"
                and c.args[0][1] == "run"
            ]
            self.assertEqual(len(harbor_calls), 1)
            called_env = harbor_calls[0].kwargs.get("env", {})
            self.assertEqual(called_env.get("AGY_ADC_AUTH"), "true")

    def test_main_stages_each_config_with_its_own_subset(self) -> None:
        # Each config's --skills is checked against its own package; the
        # second staging pass must use that config's subset, not the one
        # the last config left behind.
        configs = []
        for name in ("arm_a", "arm_b"):
            cfg_file = self.temp_dir / f"{name}.yaml"
            cfg_file.write_text("agents:\n  - name: claude-code\n",
                                encoding="utf-8")
            configs.append(str(cfg_file))
        task_dir = self.temp_dir / "task1"
        task_dir.mkdir()
        (task_dir / "task.toml").write_text("", encoding="utf-8")

        env = {k: v for k, v in os.environ.items() if k != "GITHUB_RUN_ID"}
        with patch("sys.argv", [
            "run.py", "-c", *configs, "-t", str(task_dir), "--skills",
            "tpu-agent", "--no-upload", "--no-report"
        ]), patch.dict(os.environ, env, clear=True), \
           patch.object(_RUN_MOD, "check_dependencies"), \
           patch.object(_RUN_MOD, "setup_host_auth"), \
           patch.object(_RUN_MOD, "skill_subset",
                        side_effect=[["skill-a"], ["skill-b"]]), \
           patch.object(_RUN_MOD, "stage_package_if_needed",
                        return_value=MountUpdates(mounts=[], env={})) as stage, \
           patch("subprocess.run") as mock_run:
            mock_run.return_value.returncode = 0
            try:
                _RUN_MOD.main()
            except SystemExit as e:
                self.assertEqual(e.code, 0)

        staged = [(Path(c.args[1]).stem, c.args[2])
                  for c in stage.call_args_list]
        self.assertEqual([("arm_a", ["skill-a"]), ("arm_b", ["skill-b"]),
                          ("arm_a", ["skill-a"]), ("arm_b", ["skill-b"])],
                         staged)

    def test_main_passes_streaming_upload_flags_to_harbor_run(self) -> None:
        cfg_file = self.temp_dir / "upload_cfg.yaml"
        cfg_file.write_text(
            "agents:\n  - name: antigravity\n",
            encoding="utf-8",
        )
        task_dir = self.temp_dir / "task1"
        task_dir.mkdir()
        (task_dir / "task.toml").write_text("", encoding="utf-8")

        with patch(
                "sys.argv",
            [
                "run.py",
                "-c",
                str(cfg_file),
                "-t",
                str(task_dir),
                "--upload",
                "--share-org",
                "my-org",
                "--no-report",
            ],
        ), patch.object(_RUN_MOD, "check_dependencies"), \
             patch.object(_RUN_MOD, "setup_host_auth"), \
             patch("subprocess.run") as mock_run:
            mock_run.return_value.returncode = 0
            try:
                _RUN_MOD.main()
            except SystemExit:
                pass

            harbor_run_calls = [
                c.args[0] for c in mock_run.call_args_list
                if c.args and isinstance(c.args[0], list)
                and len(c.args[0]) > 1 and Path(c.args[0][0]).name == "harbor"
                and c.args[0][1] == "run"
            ]
            self.assertEqual(len(harbor_run_calls), 1)
            run_cmd = harbor_run_calls[0]
            self.assertIn("--upload", run_cmd)
            self.assertIn("--private", run_cmd)
            self.assertIn("--yes", run_cmd)
            self.assertIn("--share-org", run_cmd)
            self.assertIn("my-org", run_cmd)

        with patch(
                "sys.argv",
            [
                "run.py",
                "-c",
                str(cfg_file),
                "-t",
                str(task_dir),
                "--upload",
                "--no-report",
                "--dry-run",
            ],
        ), patch.object(_RUN_MOD, "check_dependencies"), \
             patch.object(_RUN_MOD, "setup_host_auth"), \
             patch("subprocess.run") as mock_run:
            mock_run.return_value.returncode = 0
            try:
                _RUN_MOD.main()
            except SystemExit:
                pass

            harbor_run_calls = [
                c.args[0] for c in mock_run.call_args_list
                if c.args and isinstance(c.args[0], list)
                and len(c.args[0]) > 1 and Path(c.args[0][0]).name == "harbor"
                and c.args[0][1] == "run"
            ]
            self.assertEqual(len(harbor_run_calls), 1)
            self.assertNotIn("--upload", harbor_run_calls[0])

    def test_main_salvages_completed_trials_on_interrupt(self) -> None:
        cfg_file = self.temp_dir / "salvage_cfg.yaml"
        cfg_file.write_text(
            "agents:\n  - name: antigravity\n",
            encoding="utf-8",
        )
        task_dir = self.temp_dir / "task1"
        task_dir.mkdir()
        (task_dir / "task.toml").write_text("", encoding="utf-8")
        summary_file = self.temp_dir / "step_summary.md"

        def fake_subprocess_run(cmd, *args, **kwargs):
            if (isinstance(cmd, list) and len(cmd) > 1
                    and Path(cmd[0]).name == "harbor" and cmd[1] == "run"):
                job_idx = cmd.index("--job-name")
                job_name = cmd[job_idx + 1]
                job_dir = _RUN_MOD.REPO_ROOT / "jobs" / job_name
                job_dir.mkdir(parents=True, exist_ok=True)
                (job_dir / "result.json").write_text(
                    json.dumps({"id": "job-uuid-salvage-999"}),
                    encoding="utf-8",
                )
                trial_dir = job_dir / "trial_1__abc"
                trial_dir.mkdir(parents=True, exist_ok=True)
                (trial_dir / "result.json").write_text(
                    json.dumps({
                        "trial_name": "trial_1__abc",
                        "verifier_result": {
                            "rewards": {
                                "reward": 1.0
                            }
                        },
                    }),
                    encoding="utf-8",
                )
                raise KeyboardInterrupt("Simulated SIGTERM")
            res = MagicMock()
            res.returncode = 0
            return res

        job_name_fixed = "test_salvage_job_20261004-000000"
        job_dir_path = _RUN_MOD.REPO_ROOT / "jobs" / job_name_fixed
        try:
            with patch(
                    "sys.argv",
                [
                    "run.py",
                    "-c",
                    str(cfg_file),
                    "-t",
                    str(task_dir),
                    "--upload",
                    "--no-report",
                ],
            ), patch.dict(
                    os.environ,
                {
                    "GITHUB_STEP_SUMMARY": str(summary_file),
                    "HARBOR_STAGE_GCS": "",
                },
                    clear=False,
            ), patch.object(_RUN_MOD, "check_dependencies"), \
                 patch.object(_RUN_MOD, "setup_host_auth"), \
                 patch.object(_RUN_MOD, "generate_job_name", return_value=job_name_fixed), \
                 patch("subprocess.run", side_effect=fake_subprocess_run) as mock_run:
                with self.assertRaises(SystemExit) as ctx:
                    _RUN_MOD.main()
                self.assertEqual(ctx.exception.code, 1)

                upload_calls = [
                    c.args[0] for c in mock_run.call_args_list
                    if c.args and isinstance(c.args[0], list) and len(
                        c.args[0]) > 1 and Path(c.args[0][0]).name == "harbor"
                    and c.args[0][1] == "upload"
                ]
                self.assertEqual(len(upload_calls), 1)
                self.assertTrue(summary_file.is_file())
                summary_text = summary_file.read_text(encoding="utf-8")
                self.assertIn("job-uuid-salvage-999", summary_text)
                self.assertIn("trial_1__abc", summary_text)
        finally:
            shutil.rmtree(job_dir_path, ignore_errors=True)

    def test_monitor_prints_harbor_hub_url_once(self) -> None:
        job_dir = self.temp_dir / "monitor_hub_job"
        job_dir.mkdir(parents=True)
        (job_dir / "result.json").write_text(
            json.dumps({"id": "hub-job-12345"}),
            encoding="utf-8",
        )
        monitor = _RUN_MOD.HarborJobMonitor(
            job_dir=job_dir,
            job_name="monitor_hub_job",
            heartbeat_interval_sec=600,
        )
        import io
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            monitor._poll()
            monitor._poll()
        out = buf.getvalue()
        self.assertEqual(out.count("==> Harbor Hub URL:"), 1)
        self.assertIn("hub-job-12345", out)

    def test_sitecustomize_scrubs_trial_before_trial_end_event(self) -> None:
        import asyncio

        from harbor.trial.hooks import TrialEvent
        from harbor.trial.trial import Trial as _HarborTrial

        from eval.adapter import sitecustomize

        self.assertTrue(
            getattr(_HarborTrial, "_eval_pre_emit_scrub_patched", False))

        order = []

        class DummyTrial:

            def _scrub_jobs_dir(self):
                order.append("scrub")

            async def _emit(self, event):
                order.append(f"emit:{event.value}")

        sitecustomize._patch_trial_pre_emit_scrub(DummyTrial, TrialEvent)
        dummy = DummyTrial()
        asyncio.run(DummyTrial._emit(dummy, TrialEvent.START))
        asyncio.run(DummyTrial._emit(dummy, TrialEvent.END))

        self.assertEqual(order, ["emit:start", "scrub", "emit:end"])

    def test_sitecustomize_fails_closed_when_scrub_throws_or_methods_missing(
            self) -> None:
        import asyncio

        from harbor.trial.hooks import TrialEvent

        from eval.adapter import sitecustomize

        order = []
        warnings = []

        class FakeLogger:

            def warning(self, msg: str) -> None:
                warnings.append(msg)

        class FailingScrubTrial:
            logger = FakeLogger()

            def _scrub_jobs_dir(self):
                order.append("scrub_failed")
                raise RuntimeError("disk error during scrub")

            async def _emit(self, event):
                order.append(f"emit:{event.value}")

        sitecustomize._patch_trial_pre_emit_scrub(FailingScrubTrial,
                                                  TrialEvent)
        asyncio.run(
            FailingScrubTrial._emit(FailingScrubTrial(), TrialEvent.END))

        # TrialEvent.END must NOT be emitted when _scrub_jobs_dir raises
        self.assertEqual(order, ["scrub_failed"])
        self.assertEqual(len(warnings), 1)
        self.assertIn("skipping TrialEvent.END", warnings[0])

        # If Harbor renames _emit or _scrub_jobs_dir, patching raises RuntimeError
        class RenamedEmitTrial:

            def _scrub_jobs_dir(self):
                pass

        class RenamedScrubTrial:

            async def _emit(self, event):
                pass

        with self.assertRaises(RuntimeError):
            sitecustomize._patch_trial_pre_emit_scrub(RenamedEmitTrial,
                                                      TrialEvent)
        with self.assertRaises(RuntimeError):
            sitecustomize._patch_trial_pre_emit_scrub(RenamedScrubTrial,
                                                      TrialEvent)

    def test_sitecustomize_stages_suite_artifacts_before_collection(
            self) -> None:
        import asyncio
        from types import SimpleNamespace

        from eval.adapter import sitecustomize

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_art = root / "runs" / "r1" / "artifacts" / "sub"
            run_art.mkdir(parents=True)
            (run_art / "trace.xplane.pb").write_bytes(b"xplane")
            env_art = root / "logs" / "artifacts"

            async def _exec(cmd: str, **_kw):
                subprocess.run(["sh", "-c", cmd], check=True)
                return SimpleNamespace(return_code=0)

            class DummyTrial:
                agent_environment = SimpleNamespace(exec=_exec)
                agent_env_paths = SimpleNamespace(artifacts_dir=env_art)

                async def _collect_artifacts_phased(self, **_kw) -> None:
                    pass

            with patch.object(sitecustomize, "SUITE_RUNS_DIR",
                              str(root / "runs")):
                sitecustomize._patch_trial_stage_suite_artifacts(DummyTrial)
                asyncio.run(
                    DummyTrial._collect_artifacts_phased(DummyTrial(),
                                                         artifacts_dir=root /
                                                         "out"))
            self.assertEqual(
                (env_art / "sub" / "trace.xplane.pb").read_bytes(), b"xplane")

    def test_sitecustomize_omits_oversized_traces_and_xprof_spills(
            self) -> None:
        import asyncio
        from types import SimpleNamespace

        from eval.adapter import sitecustomize

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_art = root / "runs" / "r1" / "artifacts" / "diag"
            run_art.mkdir(parents=True)
            (run_art / "small.xplane.pb").write_bytes(b"small")
            (run_art / "huge.xplane.pb").write_bytes(b"x" * 2048)
            (run_art / "report.json").write_text('{"ok": true}\n',
                                                 encoding="utf-8")
            spill_dir = run_art / "xprof_spill_123"
            spill_dir.mkdir()
            (spill_dir / "chunk.bin").write_bytes(b"y" * 2048)

            env_art = root / "logs" / "artifacts"
            direct_diag = env_art / "direct"
            direct_diag.mkdir(parents=True)
            (direct_diag / "direct_huge.xplane.pb").write_bytes(b"z" * 4096)
            (direct_diag / "keep.md").write_text("# Summary\n",
                                                 encoding="utf-8")

            async def _exec(cmd: str, **_kw):
                subprocess.run(["sh", "-c", cmd], check=True)
                return SimpleNamespace(return_code=0)

            class DummyTrial:
                agent_environment = SimpleNamespace(exec=_exec)
                agent_env_paths = SimpleNamespace(artifacts_dir=env_art)

                async def _collect_artifacts_phased(self, **_kw) -> None:
                    pass

            with patch.object(sitecustomize, "SUITE_RUNS_DIR",
                              str(root / "runs")), \
                    patch.object(sitecustomize, "MAX_STAGED_TRACE_BYTES", 1024), \
                    patch.object(sitecustomize,
                                 "MAX_STAGED_RANK0_XPLANE_BYTES", 1024):
                sitecustomize._patch_trial_stage_suite_artifacts(DummyTrial)
                asyncio.run(
                    DummyTrial._collect_artifacts_phased(DummyTrial(),
                                                         artifacts_dir=root /
                                                         "out"))

            # Small xplane trace and JSON/MD summaries stay intact.
            self.assertEqual(
                (env_art / "diag" / "small.xplane.pb").read_bytes(), b"small")
            self.assertEqual(
                (env_art / "diag" / "report.json").read_text(encoding="utf-8"),
                '{"ok": true}\n')
            self.assertEqual(
                (direct_diag / "keep.md").read_text(encoding="utf-8"),
                "# Summary\n")

            # Oversized traces (in runs/ and directly under /logs/artifacts) are
            # replaced with lightweight .omitted.json metadata; spills are skipped.
            self.assertFalse((env_art / "diag" / "huge.xplane.pb").exists())
            omitted_staged = json.loads(
                (env_art / "diag" /
                 "huge.xplane.pb.omitted.json").read_text(encoding="utf-8"))
            self.assertEqual(omitted_staged["size_bytes"], 2048)
            # Original trace inside runs/ remains untouched on the pod.
            self.assertTrue((run_art / "huge.xplane.pb").is_file())
            self.assertFalse((env_art / "diag" / "xprof_spill_123").exists())

            self.assertFalse((direct_diag / "direct_huge.xplane.pb").exists())
            omitted_direct = json.loads(
                (direct_diag / "direct_huge.xplane.pb.omitted.json").read_text(
                    encoding="utf-8"))
            self.assertEqual(omitted_direct["size_bytes"], 4096)

    def test_sitecustomize_keeps_rank0_xplane_traces_up_to_their_own_cap(
            self) -> None:
        import asyncio
        from types import SimpleNamespace

        from eval.adapter import sitecustomize

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prof = root / "runs" / "r1" / "artifacts" / "prof"
            prof.mkdir(parents=True)
            sizes = {
                "rank0_host-a.xplane.pb": 2048,  # rank 0, under its cap: kept
                "host-a.xplane.pb": 2048,  # no rank: treated as rank 0, kept
                "rank1_host-a.xplane.pb": 2048,  # other rank: small cap
                "rank0_host-b.xplane.pb": 8192,  # rank 0 over its own cap
                "host-a.op_stats.pb": 2048,  # not an xplane: small cap
            }
            for name, size in sizes.items():
                (prof / name).write_bytes(b"x" * size)
            env_art = root / "logs" / "artifacts"
            direct = env_art / "direct"
            direct.mkdir(parents=True)
            (direct / "rank0_host-c.xplane.pb").write_bytes(b"y" * 2048)
            (direct / "rank3_host-c.xplane.pb").write_bytes(b"y" * 2048)

            async def _exec(cmd: str, **_kw):
                subprocess.run(["sh", "-c", cmd], check=True)
                return SimpleNamespace(return_code=0)

            class DummyTrial:
                agent_environment = SimpleNamespace(exec=_exec)
                agent_env_paths = SimpleNamespace(artifacts_dir=env_art)

                async def _collect_artifacts_phased(self, **_kw) -> None:
                    pass

            with patch.object(sitecustomize, "SUITE_RUNS_DIR",
                              str(root / "runs")), \
                    patch.object(sitecustomize, "MAX_STAGED_TRACE_BYTES", 1024), \
                    patch.object(sitecustomize,
                                 "MAX_STAGED_RANK0_XPLANE_BYTES", 4096):
                sitecustomize._patch_trial_stage_suite_artifacts(DummyTrial)
                asyncio.run(
                    DummyTrial._collect_artifacts_phased(DummyTrial(),
                                                         artifacts_dir=root /
                                                         "out"))

            staged = env_art / "prof"
            for kept in ("rank0_host-a.xplane.pb", "host-a.xplane.pb"):
                self.assertEqual((staged / kept).stat().st_size, 2048, kept)
            omitted = {
                "rank1_host-a.xplane.pb": 1024,
                "rank0_host-b.xplane.pb": 4096,
                "host-a.op_stats.pb": 1024,
            }
            for name, cap in omitted.items():
                self.assertFalse((staged / name).exists(), name)
                sidecar = staged / (name + ".omitted.json")
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
                self.assertEqual(meta["size_bytes"], sizes[name])
                self.assertEqual(meta["max_staged_trace_bytes"], cap)
            self.assertTrue((direct / "rank0_host-c.xplane.pb").is_file())
            self.assertFalse((direct / "rank3_host-c.xplane.pb").exists())
            self.assertTrue(
                (direct / "rank3_host-c.xplane.pb.omitted.json").is_file())

    def test_sitecustomize_staging_preserves_dir_symlinks_and_skips_fifos(
            self) -> None:
        import asyncio
        from types import SimpleNamespace

        from eval.adapter import sitecustomize

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_art = root / "runs" / "r1" / "artifacts"
            real_dir = run_art / "real_dir"
            real_dir.mkdir(parents=True)
            (real_dir / "keep.txt").write_text("ok\n", encoding="utf-8")
            os.symlink("real_dir", run_art / "link_dir")
            os.mkfifo(run_art / "named.pipe")
            (run_art / "huge.pt.trace.json.zst").write_bytes(b"z" * 2048)
            env_art = root / "logs" / "artifacts"

            async def _exec(cmd: str, **_kw):
                subprocess.run(["sh", "-c", cmd], check=True)
                return SimpleNamespace(return_code=0)

            class DummyTrial:
                agent_environment = SimpleNamespace(exec=_exec)
                agent_env_paths = SimpleNamespace(artifacts_dir=env_art)

                async def _collect_artifacts_phased(self, **_kw) -> None:
                    pass

            with patch.object(sitecustomize, "SUITE_RUNS_DIR",
                              str(root / "runs")), \
                    patch.object(sitecustomize, "MAX_STAGED_TRACE_BYTES", 1024), \
                    patch.object(sitecustomize,
                                 "MAX_STAGED_RANK0_XPLANE_BYTES", 1024):
                sitecustomize._patch_trial_stage_suite_artifacts(DummyTrial)
                asyncio.run(
                    DummyTrial._collect_artifacts_phased(DummyTrial(),
                                                         artifacts_dir=root /
                                                         "out"))

            self.assertEqual((env_art / "real_dir" /
                              "keep.txt").read_text(encoding="utf-8"), "ok\n")
            self.assertTrue((env_art / "link_dir").is_symlink())
            self.assertEqual(os.readlink(env_art / "link_dir"), "real_dir")
            self.assertFalse((env_art / "named.pipe").exists())
            self.assertFalse((env_art / "huge.pt.trace.json.zst").exists())
            self.assertTrue(
                (env_art / "huge.pt.trace.json.zst.omitted.json").is_file())


class TestSitecustomizeStageJobJson(unittest.TestCase):
    """Tests for staging compute job.json records in sitecustomize."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env_art = self.root / "logs" / "artifacts"

    def _write_job(self, store: str, job_id: str,
                   payload: dict[str, Any] | bytes) -> Path:
        job_dir = self.root / store / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        path = job_dir / "job.json"
        if isinstance(payload, bytes):
            path.write_bytes(payload)
        else:
            path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        return path

    def _read_staged_job(self, job_id: str) -> dict[str, Any]:
        return json.loads((self.env_art / "jobs" / job_id /
                           "job.json").read_text(encoding="utf-8"))

    def _run_stage(self,
                   env_art: Path | None = None,
                   runs_dir: Path | None = None) -> None:
        from eval.adapter import sitecustomize

        target = env_art or self.env_art
        suite_runs = runs_dir or (self.root / "runs")

        async def _exec(cmd: str, **_kw):
            subprocess.run(["sh", "-c", cmd], check=True)
            return SimpleNamespace(return_code=0)

        class DummyTrial:
            agent_environment = SimpleNamespace(exec=_exec)

            def __init__(self, artifacts_dir: Path) -> None:
                self.agent_env_paths = SimpleNamespace(
                    artifacts_dir=artifacts_dir)

            async def _collect_artifacts_phased(self, **_kw) -> None:
                pass

        with patch.object(sitecustomize, "SUITE_RUNS_DIR", str(suite_runs)):
            sitecustomize._patch_trial_stage_suite_artifacts(DummyTrial)
            asyncio.run(
                DummyTrial(target)._collect_artifacts_phased(
                    artifacts_dir=self.root / "out"))

    def test_stages_regular_job_skips_siblings_and_prefers_sealed(
            self) -> None:
        j1_file = self._write_job("runs/jobs", "job-1", {"job_id": "job-1"})
        (j1_file.parent / "output.log").write_text("huge log\n",
                                                   encoding="utf-8")
        j2_unsealed = self._write_job("runs/jobs", "job-2", {
            "job_id": "job-2",
            "source": "forged",
        })
        os.chmod(j2_unsealed, 0o444)
        self._write_job("campaigns/sealed_jobs", "job-2", {
            "job_id": "job-2",
            "source": "sealed",
        })

        self._run_stage()

        self.assertEqual(self._read_staged_job("job-1"), {"job_id": "job-1"})
        self.assertFalse(
            (self.env_art / "jobs" / "job-1" / "output.log").exists())
        self.assertEqual(
            self._read_staged_job("job-2"),
            {
                "job_id": "job-2",
                "source": "sealed",
            },
        )

    def test_skips_hidden_oversized_fifo_and_symlinked_sources(self) -> None:
        secret = self.root / "secret.txt"
        secret.write_text("do-not-leak\n", encoding="utf-8")
        valid_dir = self._write_job("runs/jobs", "job-ok", {
            "job_id": "job-ok"
        }).parent

        self._write_job("runs/jobs", ".hidden", {"job_id": ".hidden"})
        self._write_job("runs/jobs", "job-big", b"x" * (1024 * 1024 + 1))

        link_file_dir = self.root / "runs" / "jobs" / "job-link-file"
        link_file_dir.mkdir(parents=True)
        os.symlink(secret, link_file_dir / "job.json")
        os.symlink(valid_dir, self.root / "runs" / "jobs" / "job-link-dir")

        fifo_dir = self.root / "runs" / "jobs" / "job-src-fifo"
        fifo_dir.mkdir(parents=True)
        os.mkfifo(fifo_dir / "job.json")

        self._run_stage()

        self.assertEqual(self._read_staged_job("job-ok"), {"job_id": "job-ok"})
        for skipped in (".hidden", "job-big", "job-link-file", "job-link-dir",
                        "job-src-fifo"):
            with self.subTest(skipped=skipped):
                self.assertFalse((self.env_art / "jobs" / skipped).exists())

    def test_skips_symlinked_roots_and_target(self) -> None:
        self._write_job("real_jobs", "job-r", {"job_id": "job-r"})
        (self.root / "runs").mkdir()
        os.symlink(self.root / "real_jobs", self.root / "runs" / "jobs")

        self._write_job("real_campaigns/sealed_jobs", "job-s",
                        {"job_id": "job-s"})
        os.symlink(self.root / "real_campaigns", self.root / "campaigns")

        self._run_stage()
        self.assertFalse((self.env_art / "jobs").exists())

        # Replace symlinked runs/jobs with a real source and verify both a
        # symlinked runs_dir.parent and a symlinked target_dir are skipped.
        (self.root / "runs" / "jobs").unlink()
        self._write_job("runs/jobs", "job-real", {"job_id": "job-real"})
        sym_parent = self.root / "suite_link"
        os.symlink(self.root, sym_parent)
        self._run_stage(runs_dir=sym_parent / "runs")
        self.assertFalse((self.env_art / "jobs").exists())

        real_target = self.root / "real_target"
        real_target.mkdir()
        sym_target = self.root / "logs" / "artifacts_link"
        sym_target.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(real_target, sym_target)

        self._run_stage(env_art=sym_target)
        self.assertFalse((real_target / "jobs").exists())

    def test_invalid_sealed_job_preserves_staged_unsealed_copy(self) -> None:
        self._write_job("runs/jobs", "job-big", {
            "job_id": "job-big",
            "source": "unsealed",
        })
        self._write_job("campaigns/sealed_jobs", "job-big",
                        b"x" * (1024 * 1024 + 1))

        self._write_job("runs/jobs", "job-sym", {
            "job_id": "job-sym",
            "source": "unsealed",
        })
        secret = self.root / "secret.txt"
        secret.write_text('{"source": "secret"}\n', encoding="utf-8")
        sym_dir = self.root / "campaigns" / "sealed_jobs" / "job-sym"
        sym_dir.mkdir(parents=True)
        os.symlink(secret, sym_dir / "job.json")

        self._write_job("campaigns/sealed_jobs", "job-only-bad",
                        b"x" * (1024 * 1024 + 1))

        self._run_stage()

        for job_id in ("job-big", "job-sym"):
            with self.subTest(job_id=job_id):
                self.assertEqual(
                    self._read_staged_job(job_id),
                    {
                        "job_id": job_id,
                        "source": "unsealed",
                    },
                )
        self.assertFalse((self.env_art / "jobs" / "job-only-bad").exists())

    def test_replaces_planted_destination_hazards_safely(self) -> None:
        secret = self.root / "secret.txt"
        secret.write_text("do-not-leak\n", encoding="utf-8")
        forged_dir = self.root / "forged_dir"
        forged_dir.mkdir()
        (forged_dir / "job.json").write_text('{"forged": true}\n',
                                             encoding="utf-8")

        for job_id in ("job-1", "job-2", "job-dir", "job-fifo"):
            self._write_job("runs/jobs", job_id, {"job_id": job_id})

        # Planted symlink at dst_file, symlink at jobs/<id>, directory holding a
        # symlink at dst_file, and FIFO at dst_file.
        (self.env_art / "jobs" / "job-1").mkdir(parents=True)
        os.symlink(secret, self.env_art / "jobs" / "job-1" / "job.json")
        os.symlink(forged_dir, self.env_art / "jobs" / "job-2")

        dst_dir_attack = self.env_art / "jobs" / "job-dir" / "job.json"
        dst_dir_attack.mkdir(parents=True)
        os.symlink(secret, dst_dir_attack / "job.json")

        (self.env_art / "jobs" / "job-fifo").mkdir(parents=True)
        os.mkfifo(self.env_art / "jobs" / "job-fifo" / "job.json")

        self._run_stage()

        for job_id in ("job-1", "job-2", "job-dir", "job-fifo"):
            with self.subTest(job_id=job_id):
                self.assertEqual(self._read_staged_job(job_id),
                                 {"job_id": job_id})
        self.assertFalse((self.env_art / "jobs" / "job-2").is_symlink())
        self.assertEqual(secret.read_text(encoding="utf-8"), "do-not-leak\n")
        self.assertEqual(
            json.loads((forged_dir / "job.json").read_text(encoding="utf-8")),
            {"forged": True},
        )

    def test_replaces_symlinked_jobs_destination_root(self) -> None:
        forged_dir = self.root / "forged_dir"
        forged_dir.mkdir()
        (forged_dir / "job.json").write_text('{"forged": true}\n',
                                             encoding="utf-8")
        self._write_job("campaigns/sealed_jobs", "job-2", {
            "job_id": "job-2",
            "source": "sealed",
        })
        self.env_art.mkdir(parents=True)
        os.symlink(forged_dir, self.env_art / "jobs")

        self._run_stage()

        self.assertFalse((self.env_art / "jobs").is_symlink())
        self.assertEqual(
            self._read_staged_job("job-2"),
            {
                "job_id": "job-2",
                "source": "sealed",
            },
        )
        self.assertEqual(
            json.loads((forged_dir / "job.json").read_text(encoding="utf-8")),
            {"forged": True},
        )

    def test_copy_symlink_replaces_existing_fifo_and_dir(self) -> None:
        run_art = self.root / "runs" / "run1" / "artifacts"
        run_art.mkdir(parents=True)
        os.symlink("target", run_art / "link_over_fifo")
        os.symlink("target", run_art / "link_over_dir")

        self.env_art.mkdir(parents=True)
        os.mkfifo(self.env_art / "link_over_fifo")
        existing_dir = self.env_art / "link_over_dir"
        existing_dir.mkdir()
        (existing_dir / "nested.txt").write_text("old\n", encoding="utf-8")

        self._run_stage()

        for name in ("link_over_fifo", "link_over_dir"):
            with self.subTest(name=name):
                dst = self.env_art / name
                self.assertTrue(dst.is_symlink())
                self.assertEqual(os.readlink(dst), "target")


class TestSitecustomizeExcludeDuplicateRunArtifacts(unittest.TestCase):
    """Tests for excluding duplicate `*/artifacts` from suite runs collection."""

    def test_with_runs_artifacts_excluded_handles_harbor_entries(self) -> None:
        from harbor.models.task.config import ArtifactConfig

        from eval.adapter import sitecustomize

        runs_src = "/root/.tpu-agent-suite/runs"
        cases = (
            (ArtifactConfig(source="/workspace", destination="workspace"), []),
            (ArtifactConfig(source=runs_src,
                            destination="tpu_agent_suite_runs"),
             ["*/artifacts"]),
            (ArtifactConfig(source=runs_src + "/",
                            exclude=["*.tmp"]), ["*.tmp", "*/artifacts"]),
            (ArtifactConfig(source=runs_src,
                            exclude=["*/artifacts"]), ["*/artifacts"]),
            (runs_src, ["*/artifacts"]),
            (ArtifactConfig(source=runs_src, service="sidecar"), []),
        )
        updated = sitecustomize._with_runs_artifacts_excluded(
            [c[0] for c in cases], runs_src)
        for (orig, expected), got in zip(cases, updated):
            self.assertEqual(got.exclude, expected)
        # Original ArtifactConfig inputs are never mutated.
        self.assertEqual(cases[1][0].exclude, [])
        self.assertEqual(cases[2][0].exclude, ["*.tmp"])

    def test_collect_artifacts_excludes_and_restores_across_steps(
            self) -> None:
        from harbor.models.task.config import ArtifactConfig

        from eval.adapter import sitecustomize

        runs_src = "/root/.tpu-agent-suite/runs"
        rcs = iter((0, 1, 0))
        captured: list[tuple[list[str], list[str]]] = []
        fail_collect = False

        async def _exec(_cmd: str, **_kw):
            return SimpleNamespace(return_code=next(rcs), stderr="", stdout="")

        class DummyTrial:
            agent_environment = SimpleNamespace(exec=_exec)
            agent_env_paths = SimpleNamespace(
                artifacts_dir=Path("/logs/artifacts"))

            def __init__(self) -> None:
                self._artifact_handler = SimpleNamespace(artifacts=(
                    ArtifactConfig(source=runs_src,
                                   destination="tpu_agent_suite_runs"), ))

            async def _collect_artifacts_phased(self, **kw) -> None:
                captured.append((
                    list(self._artifact_handler.artifacts[0].exclude),
                    list(kw["step_artifacts"][0].exclude),
                ))
                if fail_collect:
                    raise RuntimeError("collect boom")

        sitecustomize._patch_trial_stage_suite_artifacts(DummyTrial)
        trial = DummyTrial()
        step_art = [
            ArtifactConfig(source=runs_src, destination="tpu_agent_suite_runs")
        ]

        # rc=0 excludes & restores tuple; rc=1 does not leak; exception restores.
        for expected in ((["*/artifacts"], ["*/artifacts"]), ([], [])):
            asyncio.run(
                trial._collect_artifacts_phased(artifacts_dir=Path("/tmp/out"),
                                                step_artifacts=step_art))
            self.assertEqual(captured[-1], expected)
            self.assertIsInstance(trial._artifact_handler.artifacts, tuple)
            self.assertEqual(trial._artifact_handler.artifacts[0].exclude, [])

        fail_collect = True
        with self.assertRaisesRegex(RuntimeError, "collect boom"):
            asyncio.run(
                trial._collect_artifacts_phased(artifacts_dir=Path("/tmp/out"),
                                                step_artifacts=step_art))
        self.assertEqual(trial._artifact_handler.artifacts[0].exclude, [])


def _patch_synthetic_versions_yaml(
        test_case: unittest.TestCase,
        families: tuple[str, ...] = ("default", ),
) -> Path:
    tmp = test_case.enterContext(tempfile.TemporaryDirectory())
    vpath = Path(tmp) / "versions.yaml"
    lines = ["version: 1", "families:"]
    for fam in families:
        lines.append(f"  {fam}: {{current: v2, history: {{v2: abc1234}}}}")
    vpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    test_case.enterContext(
        patch.object(_RUN_MOD, "DEFAULT_VERSIONS_PATH", vpath))
    return vpath


class TestRunSuiteAndSitecustomizeProvenance(unittest.TestCase):
    """Tests for suite verifier routing, env clearing, and upload-time provenance."""

    def test_suite_resolution_reads_verifier_family_across_forms(self) -> None:
        from types import SimpleNamespace

        _patch_synthetic_versions_yaml(
            self,
            ("default", "knowledgebase", "jaxbench", "onboarding_routing"),
        )

        # Suffixless built-in suite path
        kb_path = _RUN_MOD._resolve_suite_spec_path(
            "knowledgebase/tpu_knowledge_qa")
        self.assertIsNotNone(kb_path)
        self.assertEqual(kb_path.name, "tpu_knowledge_qa.yaml")
        info_kb = _RUN_MOD._resolve_and_check_run_verifier(
            args=SimpleNamespace(
                suite="knowledgebase/tpu_knowledge_qa",
                dataset=None,
                verifier_family=None,
                verifier_version=None,
            ),
            config={},
            harbor_args=[],
            tasks=[],
        )
        self.assertIsNotNone(info_kb)
        self.assertEqual(info_kb["verifier_family"], "knowledgebase")
        self.assertEqual(info_kb["verifier_version"], "v2")

        # Recursive suite directory
        jaxbench_dir = _RUN_MOD._resolve_suite_spec_path("kernel/jaxbench")
        self.assertIsNotNone(jaxbench_dir)
        self.assertTrue(jaxbench_dir.is_dir())
        info_jaxbench = _RUN_MOD._resolve_and_check_run_verifier(
            args=SimpleNamespace(
                suite="kernel/jaxbench",
                dataset=None,
                verifier_family=None,
                verifier_version=None,
            ),
            config={},
            harbor_args=[],
            tasks=[],
        )
        self.assertIsNotNone(info_jaxbench)
        self.assertEqual(info_jaxbench["verifier_family"], "jaxbench")

        # Explicit YAML verifier_family overrides filename heuristics
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            neutral_yaml = root / "custom_neutral_name.yaml"
            neutral_yaml.write_text(
                'version: "1.0"\n'
                "name: neutral-name\n"
                "verifier_family: onboarding_routing\n",
                encoding="utf-8",
            )
            self.assertEqual(
                _RUN_MOD._read_suite_verifier_family(str(neutral_yaml)),
                "onboarding_routing",
            )
            info_yaml = _RUN_MOD._resolve_and_check_run_verifier(
                args=SimpleNamespace(
                    suite=str(neutral_yaml),
                    dataset=None,
                    verifier_family=None,
                    verifier_version=None,
                ),
                config={},
                harbor_args=[],
                tasks=[],
            )
            self.assertIsNotNone(info_yaml)
            self.assertEqual(info_yaml["verifier_family"],
                             "onboarding_routing")

            suite_dir = root / "custom_suite_dir" / "sub"
            suite_dir.mkdir(parents=True)
            (suite_dir / "nested.yaml").write_text(
                "verifier_family: jaxbench\n",
                encoding="utf-8",
            )
            self.assertEqual(
                _RUN_MOD._read_suite_verifier_family(
                    str(root / "custom_suite_dir")),
                "jaxbench",
            )

            meta_yaml = root / "meta_family.yaml"
            meta_yaml.write_text(
                'version: "1.0"\n'
                "name: meta-family\n"
                "evaluation:\n"
                "  verifier_family: onboard\n"
                "  metadata:\n"
                "    verifier_family: onboarding_routing\n"
                "  cases:\n"
                "    - name: c1\n"
                '      prompt: "Run check"\n',
                encoding="utf-8",
            )
            self.assertEqual(
                _RUN_MOD._read_suite_verifier_family(str(meta_yaml)),
                "onboarding_routing",
            )

            unrelated_meta_yaml = root / "unrelated_meta.yaml"
            unrelated_meta_yaml.write_text(
                "evaluation:\n"
                "  metadata:\n"
                "    owner: team-a\n",
                encoding="utf-8",
            )
            self.assertIsNone(
                _RUN_MOD._read_suite_verifier_family(str(unrelated_meta_yaml)))

    def test_collect_task_search_roots_extracts_datasets_and_tasks(
        self, ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ds_root = root / "custom_dataset"
            cfg_task = root / "standalone_tasks" / "t1"
            suite_root = root / "compiled_suite"
            for d in (ds_root, cfg_task, suite_root):
                d.mkdir(parents=True)

            roots = _RUN_MOD._collect_task_search_roots(
                config={
                    "datasets": [{
                        "path": str(ds_root)
                    }],
                    "tasks": [{
                        "path": str(cfg_task)
                    }],
                },
                target_suite_dir=suite_root,
            )
            resolved_roots = [p.resolve() for p in roots]
            self.assertIn(ds_root, resolved_roots)
            self.assertIn(cfg_task.parent, resolved_roots)
            self.assertIn(suite_root, resolved_roots)

    def test_harbor_env_exports_and_clears_verifier_provenance_vars(
        self, ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_file = tmp_path / "cfg.yaml"
            cfg_file.write_text("agents:\n  - name: antigravity\n",
                                encoding="utf-8")
            task_dir = tmp_path / "xprof-attention"
            task_dir.mkdir()
            (task_dir / "task.toml").write_text("", encoding="utf-8")

            captured_envs: list[dict[str, str]] = []

            def fake_subproc_run(cmd, *args, **kwargs):
                if (isinstance(cmd, list) and len(cmd) > 1
                        and Path(cmd[0]).name == "harbor" and cmd[1] == "run"):
                    captured_envs.append(dict(kwargs.get("env") or {}))
                res = MagicMock()
                res.returncode = 0
                res.stdout = "deadbeef\n"
                res.stderr = ""
                return res

            for scenario_idx, resolved_vinfo in enumerate((
                {
                    "verifier_family": "xprof",
                    "verifier_version": "v2",
                    "verifier_commit": "deadbeef",
                    "verifier_digest": "sha256:1234",
                    "registry_inputs_sha256": "abcd",
                },
                    None,
            )):
                job_name_fixed = f"test_env_prov_{scenario_idx}_20261115"
                job_dir_path = _RUN_MOD.REPO_ROOT / "jobs" / job_name_fixed
                try:
                    with (
                            patch(
                                "sys.argv",
                                [
                                    "run.py",
                                    "-c",
                                    str(cfg_file),
                                    "-t",
                                    str(task_dir),
                                    "--no-upload",
                                    "--no-report",
                                ],
                            ),
                            patch.dict(
                                os.environ,
                                {
                                    "EVAL_VERIFIER_FAMILY": "stale_family",
                                    "EVAL_VERIFIER_VERSION": "v999",
                                    "EVAL_VERIFIER_COMMIT": "stale_commit",
                                    "EVAL_TASK_SEARCH_ROOTS": "/stale/root",
                                },
                                clear=False,
                            ),
                            patch.object(_RUN_MOD, "check_dependencies"),
                            patch.object(_RUN_MOD, "setup_host_auth"),
                            patch.object(_RUN_MOD,
                                         "generate_job_name",
                                         return_value=job_name_fixed),
                            patch.object(
                                _RUN_MOD,
                                "_resolve_and_check_run_verifier",
                                return_value=resolved_vinfo,
                            ),
                            patch("subprocess.run",
                                  side_effect=fake_subproc_run),
                    ):
                        with self.assertRaises(SystemExit) as ctx:
                            _RUN_MOD.main()
                        self.assertEqual(ctx.exception.code, 0)
                finally:
                    shutil.rmtree(job_dir_path, ignore_errors=True)

            self.assertEqual(len(captured_envs), 2)
            env_set, env_cleared = captured_envs
            self.assertEqual(env_set.get("EVAL_VERIFIER_FAMILY"), "xprof")
            self.assertEqual(env_set.get("EVAL_VERIFIER_VERSION"), "v2")
            self.assertEqual(env_set.get("EVAL_VERIFIER_COMMIT"), "deadbeef")
            self.assertIn(str(task_dir.parent),
                          env_set.get("EVAL_TASK_SEARCH_ROOTS", ""))

            for cleared_key in (
                    "EVAL_VERIFIER_FAMILY",
                    "EVAL_VERIFIER_VERSION",
                    "EVAL_VERIFIER_COMMIT",
                    "EVAL_TASK_SEARCH_ROOTS",
            ):
                self.assertNotIn(cleared_key, env_cleared)

    def test_sitecustomize_trial_provenance_runs_before_scrub_and_trial_end_event(
        self, ) -> None:
        import asyncio
        from types import SimpleNamespace

        from eval.adapter import sitecustomize

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job_dir = root / "my-job"
            trial_dir = job_dir / "xprof-attention__t1"
            tests_dir = root / "tasks" / "xprof-attention" / "tests"
            (trial_dir / "jobs").mkdir(parents=True)
            tests_dir.mkdir(parents=True)
            (tests_dir / "test.sh").write_text("#!/bin/sh\necho ok\n",
                                               encoding="utf-8")
            (trial_dir / "jobs" / "huge.bin").write_bytes(b"0")
            (trial_dir / "result.json").write_text(
                json.dumps({
                    "id": "t1",
                    "task_name": "xprof-attention",
                    "trial_name": "xprof-attention__t1",
                }),
                encoding="utf-8",
            )

            class TrialEvent:
                START = "start"
                END = "end"

            observed: list[tuple[str, bool, str | None, bool, str | None,
                                 bool]] = []

            class DummyTrial:
                paths = SimpleNamespace(trial_dir=trial_dir)
                config = SimpleNamespace(
                    trials_dir=job_dir,
                    trial_name="xprof-attention__t1",
                )
                task = SimpleNamespace(paths=SimpleNamespace(
                    tests_dir=tests_dir))

                def _scrub_jobs_dir(self) -> None:
                    res_doc = json.loads(
                        (trial_dir /
                         "result.json").read_text(encoding="utf-8"))
                    meta_exists = (trial_dir / "verifier" /
                                   "verifier_metadata.json").is_file()
                    observed.append((
                        "scrub",
                        not (trial_dir / "jobs").exists(),
                        res_doc.get("verifier_version"),
                        meta_exists,
                        res_doc.get("verifier_family"),
                        False,
                    ))
                    shutil.rmtree(trial_dir / "jobs", ignore_errors=True)

                async def _emit(self, event, *args, **kwargs) -> None:
                    res_doc = json.loads(
                        (trial_dir /
                         "result.json").read_text(encoding="utf-8"))
                    meta_exists = (trial_dir / "verifier" /
                                   "verifier_metadata.json").is_file()
                    observed.append((
                        f"emit:{event}",
                        not (trial_dir / "jobs").exists(),
                        res_doc.get("verifier_version"),
                        meta_exists,
                        res_doc.get("verifier_family"),
                        (trial_dir / "jobs").exists(),
                    ))

            sitecustomize._patch_trial_pre_emit_scrub(DummyTrial, TrialEvent)
            sitecustomize._patch_trial_verifier_provenance(
                DummyTrial, TrialEvent)

            with patch.dict(
                    os.environ,
                {
                    "EVAL_VERIFIER_FAMILY": "xprof",
                    "EVAL_VERIFIER_VERSION": "v2",
                    "EVAL_VERIFIER_COMMIT": "abc1234",
                },
                    clear=False,
            ):
                t = DummyTrial()
                asyncio.run(t._emit(TrialEvent.START))
                asyncio.run(t._emit(TrialEvent.END))

            # Start event must NOT stamp or scrub
            self.assertEqual(observed[0][0], "emit:start")
            self.assertIsNone(observed[0][2])
            self.assertFalse(observed[0][3])

            # Scrub must run AFTER provenance stamp, BEFORE emit:end
            self.assertEqual(observed[1][0], "scrub")
            self.assertEqual(observed[1][2], "v2")
            self.assertTrue(observed[1][3])
            self.assertEqual(observed[1][4], "xprof")

            # emit:end must see both provenance stamped and jobs scrubbed
            self.assertEqual(observed[2][0], "emit:end")
            self.assertTrue(observed[2][1])
            self.assertEqual(observed[2][2], "v2")
            self.assertTrue(observed[2][3])

            # Provenance helper failure must remain fail-soft so END still fires
            (trial_dir / "jobs").mkdir(exist_ok=True)
            with (
                    patch.dict(os.environ, {"EVAL_VERIFIER_FAMILY": "xprof"}),
                    patch.object(
                        sitecustomize,
                        "_import_job_naming",
                        side_effect=RuntimeError("boom"),
                    ),
            ):
                asyncio.run(DummyTrial()._emit(TrialEvent.END))
            self.assertEqual(observed[-1][0], "emit:end")

    def test_sitecustomize_hub_upload_plugin_stamps_job_before_upload_job(
        self, ) -> None:
        import asyncio
        from types import SimpleNamespace

        from eval.adapter import sitecustomize

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            job_dir = tmp_path / "hub-job"
            trial_dir = job_dir / "tpu-hello-world-xprof__1"
            trial_dir.mkdir(parents=True)
            tasks_root = tmp_path / "tasks"
            task_tests = tasks_root / "tpu-hello-world-xprof" / "tests"
            task_tests.mkdir(parents=True)
            (task_tests / "test.sh").write_text("#!/bin/sh\necho ok\n",
                                                encoding="utf-8")
            (job_dir / "config.json").write_text(
                json.dumps({"job_name": "hub-job"}),
                encoding="utf-8",
            )
            (job_dir / "result.json").write_text(
                json.dumps({"id": "hub-uuid-1"}),
                encoding="utf-8",
            )
            (trial_dir / "result.json").write_text(
                json.dumps({
                    "id": "t-uuid-1",
                    "trial_name": trial_dir.name,
                    "task_name": "tpu-hello-world-xprof",
                    "verifier_result": {
                        "rewards": {
                            "reward": 1.0
                        }
                    },
                }),
                encoding="utf-8",
            )

            uploaded_snapshots: list[dict[str, Any]] = []

            class DummyHubUploadPlugin:

                def __init__(self, jdir: Path) -> None:
                    self._job_dir = jdir

                async def on_job_end(self, job_result, *args,
                                     **kwargs) -> None:
                    res_doc = json.loads(
                        (self._job_dir /
                         "result.json").read_text(encoding="utf-8"))
                    meta_path = self._job_dir / "verifier_metadata.json"
                    meta_doc = (json.loads(
                        meta_path.read_text(
                            encoding="utf-8")) if meta_path.is_file() else {})
                    uploaded_snapshots.append({
                        "job_result":
                        res_doc,
                        "job_meta":
                        meta_doc,
                        "trial_meta_exists":
                        (trial_dir / "verifier" /
                         "verifier_metadata.json").is_file(),
                    })

            sitecustomize._patch_hub_upload_plugin_provenance(
                DummyHubUploadPlugin)

            with patch.dict(
                    os.environ,
                {
                    "EVAL_VERIFIER_FAMILY": "xprof",
                    "EVAL_VERIFIER_VERSION": "v2",
                    "EVAL_VERIFIER_COMMIT": "feedbeef",
                    "EVAL_TASK_SEARCH_ROOTS": str(tasks_root),
                },
                    clear=False,
            ):
                asyncio.run(
                    DummyHubUploadPlugin(job_dir).on_job_end(
                        SimpleNamespace(stats={})))

            self.assertEqual(len(uploaded_snapshots), 1)
            snap = uploaded_snapshots[0]
            self.assertEqual(snap["job_result"].get("verifier_family"),
                             "xprof")
            self.assertEqual(snap["job_result"].get("verifier_version"), "v2")
            self.assertEqual(snap["job_result"].get("verifier_commit"),
                             "feedbeef")
            self.assertTrue(
                str(snap["job_result"].get("verifier_digest",
                                           "")).startswith("sha256:"))
            self.assertTrue(snap["trial_meta_exists"])
            self.assertEqual(snap["job_meta"].get("verifier_family"), "xprof")
            self.assertEqual(snap["job_meta"].get("verifier_version"), "v2")
            self.assertEqual(snap["job_meta"].get("verifier_commit"),
                             "feedbeef")
            self.assertTrue(
                str(snap["job_meta"].get("verifier_digest",
                                         "")).startswith("sha256:"))
            scoring_inputs = snap["job_meta"].get("scoring_inputs") or {}
            self.assertTrue(
                str(scoring_inputs.get("tests_sha256",
                                       "")).startswith("sha256:"))
            self.assertIn("tests/test.sh",
                          scoring_inputs.get("file_hashes") or {})


if __name__ == "__main__":
    unittest.main()


class TestNoSharedKnowledgeBaseCache(unittest.TestCase):
    """No config binds a host directory over the provenance cache.

    One host directory bound into every trial was one cache for all of them:
    with `n_concurrent_trials: 6` the first trial to build a page handed it
    to the rest, so a suite of overlapping questions scored most of them
    against pages a sibling had fetched. It was there to spare a
    rate-limited source, back when the lookup fetched pages itself over
    HTTP. It no longer does -- a url is summarised by the harness CLI, from
    the CLI's own backend -- so the mount only blurred what was measured.
    """

    def test_no_config_mounts_the_cache(self) -> None:
        for path in sorted(CONFIGS_DIR.rglob("*.yaml")):
            with self.subTest(config=path.name):
                config = yaml.safe_load(path.read_text())
                mounts = ((config.get("environment") or {}).get("mounts")
                          or [])
                targets = [
                    str(m.get("target")) for m in mounts
                    if isinstance(m, dict)
                ]
                self.assertFalse([
                    t for t in targets
                    if "tpu-agent-suite" in t or "provenance" in t
                ], "a shared cache mount is back")

    def test_the_tpu_agent_suite_home_matches_what_tasks_collect(self) -> None:
        """Every task.toml collects /root/.tpu-agent-suite/runs and nothing
        sets HOME, so the home has to resolve there or the harness
        collects an empty directory without saying so. Pinned, not
        relocated: compiled hook commands hardcode the ~/.tpu-agent-suite
        spelling and do not honour this variable, so a value disagreeing
        with ~ breaks them."""
        for path in sorted(CONFIGS_DIR.rglob("*.yaml")):
            config = yaml.safe_load(path.read_text())
            homes = [(block.get("env") or {}).get("TPU_AGENT_SUITE_HOME")
                     for block in (config.get("agents") or [])]
            with self.subTest(config=path.name):
                self.assertTrue(homes, "no agent in this config")
                for home in homes:
                    self.assertEqual(home, "/root/.tpu-agent-suite")


class TestRunVerifierFailSoftSafeguards(unittest.TestCase):

    def test_implicit_verifier_resolution_skips_when_versions_yaml_absent(
            self) -> None:
        args = _RUN_MOD.build_parser().parse_args(["-c", "dummy.yaml"])
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(
            patch.object(_RUN_MOD, "DEFAULT_VERSIONS_PATH",
                         Path(tmp) / "versions.yaml"))
        res = _RUN_MOD._resolve_and_check_run_verifier(
            config={},
            args=args,
            harbor_args=[],
            tasks=["some-task"],
        )
        self.assertIsNone(res)

    def test_implicit_verifier_resolution_fails_soft_when_registry_errors(
            self) -> None:
        _patch_synthetic_versions_yaml(self)
        args = _RUN_MOD.build_parser().parse_args(["-c", "dummy.yaml"])
        with patch.object(
                _RUN_MOD,
                "resolve_verifier_info",
                side_effect=FileNotFoundError("versions.yaml missing"),
        ):
            res = _RUN_MOD._resolve_and_check_run_verifier(
                config={},
                args=args,
                harbor_args=[],
                tasks=["some-task"],
            )
        self.assertIsNone(res)

    def test_explicit_verifier_version_fails_fast_when_registry_errors(
            self) -> None:
        args = _RUN_MOD.build_parser().parse_args([
            "-c",
            "dummy.yaml",
            "--verifier-version",
            "v999",
        ])
        with patch.object(
                _RUN_MOD,
                "resolve_verifier_info",
                side_effect=ValueError("invalid explicit version"),
        ):
            with self.assertRaises(ValueError):
                _RUN_MOD._resolve_and_check_run_verifier(
                    config={},
                    args=args,
                    harbor_args=[],
                    tasks=["some-task"],
                )

    def test_explicit_unknown_family_fails_fast_and_version_warns(
            self) -> None:
        _patch_synthetic_versions_yaml(self, ("default", "onboarding_routing"))
        args_bad_fam = _RUN_MOD.build_parser().parse_args([
            "-c",
            "dummy.yaml",
            "--verifier-family",
            "nonexistent_family_xyz",
        ])
        with self.assertRaises(ValueError):
            _RUN_MOD._resolve_and_check_run_verifier(
                config={},
                args=args_bad_fam,
                harbor_args=[],
                tasks=["eval/datasets/onboarding-routing/plain-tp-plan"],
            )

        args_ver_override = _RUN_MOD.build_parser().parse_args([
            "-c",
            "dummy.yaml",
            "--verifier-version",
            "v999",
        ])
        import contextlib
        import io
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            info = _RUN_MOD._resolve_and_check_run_verifier(
                config={},
                args=args_ver_override,
                harbor_args=[],
                tasks=["eval/datasets/onboarding-routing/plain-tp-plan"],
            )
        self.assertIsNotNone(info)
        self.assertEqual(info["verifier_version"], "v999")
        self.assertIn("differs from versions.yaml", err.getvalue())

    def test_resolves_family_from_config_datasets_without_cli_tasks(
            self) -> None:
        _patch_synthetic_versions_yaml(self, ("default", "cset"))
        args = _RUN_MOD.build_parser().parse_args(["-c", "dummy.yaml"])
        info = _RUN_MOD._resolve_and_check_run_verifier(
            config={
                "datasets": [{
                    "path": "eval/suites/cset/tpu_knowledge_qa"
                }]
            },
            args=args,
            harbor_args=[],
            tasks=[],
        )
        self.assertIsNotNone(info)
        self.assertEqual(info["verifier_family"], "cset")


class TestGcsDataset(unittest.TestCase):
    """--dataset gs://... downloads a dataset, then runs it as a local one.

    Also covers the release-gating flags that go with it: --run-label,
    --summary-json and --stage-gcs.
    """

    URI = "gs://csat-datasets/datasets/v1/csat"

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_gcs_ds_"))
        git_ref = patch.object(_RUN_MOD, "export_git_ref")
        git_ref.start()
        self.addCleanup(git_ref.stop)
        conf = patch.object(_RUN_MOD, "EVAL_STORAGE_CONF_PATH",
                            self.temp_dir / "no_eval_storage.conf")
        conf.start()
        self.addCleanup(conf.stop)
        stage_env = patch.dict(os.environ, {
            "HARBOR_EVAL_BUCKET": "",
            "HARBOR_STAGE_GCS": "",
        })
        stage_env.start()
        self.addCleanup(stage_env.stop)
        self.cache = self.temp_dir / "gcs-cache"
        cache = patch.object(_RUN_MOD, "GCS_DATASETS_DIR", self.cache)
        cache.start()
        self.addCleanup(cache.stop)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @staticmethod
    def _write_dataset(root: Path, tasks: tuple[str, ...] = ("t1", "t2")):
        for task in tasks:
            (root / task).mkdir(parents=True)
            (root / task / "task.toml").write_text(
                f'[task]\nname = "csat-eval/{task}"\n', encoding="utf-8")
            (root / task / "instruction.md").write_text(f"do {task}\n",
                                                        encoding="utf-8")

    @staticmethod
    def _which(name: str) -> str:
        return f"/usr/bin/{name}"

    def _fake_subprocess(self,
                         jobs_dir: Path | None = None,
                         gcloud_rc: int = 0,
                         tasks: tuple[str, ...] = ("t1", "t2"),
                         upload_rc: int = 0):
        """subprocess.run stand-in for gcloud and harbor.

        Every gcloud call returns gcloud_rc; a successful `gcloud storage cp`
        from gs:// also writes `tasks` as the dataset. `harbor run` records
        its config and writes a finished job under jobs_dir; `harbor upload`
        returns upload_rc. Returns (fake_run, calls, rendered configs, and
        whether each harbor run could see its dataset on disk).
        """
        calls: list[list[str]] = []
        rendered: list[dict[str, Any]] = []
        seen_dataset: list[bool] = []

        def fake_run(cmd, *args, **kwargs):
            res = MagicMock()
            res.returncode = 0
            if not isinstance(cmd, list):
                return res
            calls.append([str(c) for c in cmd])
            tool = Path(cmd[0]).name
            if tool == "gcloud":
                res.returncode = gcloud_rc
                src = str(cmd[-2])
                if gcloud_rc == 0 and tasks and src.startswith("gs://"):
                    self._write_dataset(
                        Path(cmd[-1]) / src.rstrip("/").rsplit("/", 1)[-1],
                        tasks)
            elif tool == "harbor" and cmd[1] == "run":
                cfg = yaml.safe_load(
                    Path(cmd[cmd.index("-c") + 1]).read_text(encoding="utf-8"))
                rendered.append(cfg)
                seen_dataset.append(
                    all((_RUN_MOD.REPO_ROOT / e["path"]).is_dir()
                        for e in cfg.get("tasks", []) +
                        cfg.get("datasets", [])))
                job_dir = jobs_dir / cmd[cmd.index("--job-name") + 1]
                trial = job_dir / "t1"
                trial.mkdir(parents=True)
                (job_dir / "result.json").write_text('{"id": "job-uuid-123"}',
                                                     encoding="utf-8")
                trial_result = ('{"trial_name": "t1", "verifier_result":'
                                ' {"rewards": {"reward": 1.0}}}')
                (trial / "result.json").write_text(trial_result,
                                                   encoding="utf-8")
            elif tool == "harbor" and cmd[1] == "upload":
                res.returncode = upload_rc
            return res

        return fake_run, calls, rendered, seen_dataset

    def test_gcs_uri_detection_and_validation(self) -> None:
        for spec in (self.URI, " gs://b/x "):
            with self.subTest(is_gcs=spec):
                self.assertTrue(_RUN_MOD.is_gcs_uri(spec))
        for spec in (None, "", "smoke-check", "eval/datasets/gs:/x",
                     "/abs/path"):
            with self.subTest(is_gcs=spec):
                self.assertFalse(_RUN_MOD.is_gcs_uri(spec))
        for spec, want in (("gs://csat-datasets", "gs://csat-datasets"),
                           (" gs://csat-datasets/releases/v1/ ",
                            "gs://csat-datasets/releases/v1")):
            with self.subTest(valid=spec):
                self.assertEqual(_RUN_MOD.parse_gcs_prefix(spec), want)
        for spec in ("csat-datasets/x", "gs://", "gs:///x", "s3://b/x",
                     "gs://UPPER/x", "", "gs://b/my dataset", "gs://b/x\ty"):
            with self.subTest(invalid=spec):
                with self.assertRaises(RuntimeError) as ctx:
                    _RUN_MOD.parse_gcs_prefix(spec)
                self.assertIn("not a GCS location", str(ctx.exception))

    def test_fetch_downloads_into_a_fresh_dir_named_for_the_dataset(
            self) -> None:
        fake_run, calls, _, _ = self._fake_subprocess()
        with patch.object(_RUN_MOD.shutil, "which", side_effect=self._which), \
             patch("subprocess.run", side_effect=fake_run):
            uri, first = _RUN_MOD.fetch_gcs_dataset(self.URI + "/")
            _, second = _RUN_MOD.fetch_gcs_dataset(self.URI)
        self.assertEqual(uri, self.URI)
        self.assertEqual(first.name, "csat")
        self.assertEqual(first.parent.parent, self.cache)
        # Concurrent runs of one URI must not share a copy.
        self.assertNotEqual(first, second)
        self.assertTrue((first / "t1" / "task.toml").is_file())
        self.assertEqual(
            calls[0],
            ["gcloud", "storage", "cp", "-r", self.URI,
             str(first.parent)])

    def test_fetch_errors_leave_no_download(self) -> None:
        cases = (
            # (spec, gcloud on PATH, gcloud rc, downloaded tasks, error)
            (self.URI, True, 1, ("t1", ), "Failed to download dataset"),
            (self.URI, True, 0, (), "is not a Harbor dataset"),
            (self.URI, False, 0, ("t1", ), "needs the gcloud CLI"),
            ("gs://", True, 0, ("t1", ), "--dataset 'gs://' is not a GCS"),
            ("gs://csat-datasets", True, 0, ("t1", ), "is a bare bucket"),
            ("gs://csat-datasets/", True, 0, ("t1", ), "is a bare bucket"),
        )
        for spec, has_gcloud, rc, tasks, error in cases:
            with self.subTest(error=error, spec=spec):
                fake_run, *_ = self._fake_subprocess(gcloud_rc=rc, tasks=tasks)
                which = self._which if has_gcloud else lambda _: None
                with patch.object(_RUN_MOD.shutil, "which",
                                  side_effect=which), \
                     patch("subprocess.run", side_effect=fake_run):
                    with self.assertRaises(RuntimeError) as ctx:
                        _RUN_MOD.fetch_gcs_dataset(spec)
                self.assertIn(error, str(ctx.exception))
                self.assertEqual(list(self.cache.glob("*")), [])

    def test_dataset_digest_tracks_paths_and_contents(self) -> None:
        a, b = self.temp_dir / "a", self.temp_dir / "b"
        self._write_dataset(a)
        self._write_dataset(b)
        digest = _RUN_MOD.dataset_digest(a)
        self.assertRegex(digest, r"^sha256:[0-9a-f]{64}$")
        self.assertEqual(digest, _RUN_MOD.dataset_digest(b))
        (b / "t1" / "instruction.md").write_text("changed\n", encoding="utf-8")
        self.assertNotEqual(digest, _RUN_MOD.dataset_digest(b))
        (b / "t1" / "instruction.md").rename(b / "t1" / "renamed.md")
        self.assertNotEqual(digest, _RUN_MOD.dataset_digest(b))

    def test_env_slug_precedence_and_sanitizing(self) -> None:
        both = {"GITHUB_RUN_ID": "42", "BUILD_ID": "0123456789abcdef"}
        with patch.dict(os.environ, both, clear=True):
            self.assertEqual(resolve_env_slug(" v1.0.0 "), "v1.0.0")
            self.assertEqual(resolve_env_slug("  "), "gh-42")
            self.assertEqual(resolve_env_slug(), "gh-42")
        with patch.dict(os.environ, {"BUILD_ID": "0123456789abcdef"},
                        clear=True):
            self.assertEqual(resolve_env_slug(), "cb-01234567")
        with patch.dict(os.environ, {"BUILD_ID": "$BUILD_ID"}, clear=True):
            self.assertEqual(resolve_env_slug(), "local")
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_env_slug(), "local")
        # A run label stays one `_`-separated segment of the job name.
        args = argparse.Namespace(task=None,
                                  suite=None,
                                  dataset="nightly",
                                  run_label="release/2026_11",
                                  job_name=None)
        name = generate_job_name(
            {"agents": [{
                "name": "claude-code"
            }]},
            Path("eval/configs/claude-code/agent-suite.yaml"),
            args,
            timestamp="ts")
        self.assertEqual(name, "nightly_cc-agent-suite_release-2026-11_ts")

    def test_write_run_summary_hub_url_and_unwritable_path(self) -> None:
        out = self.temp_dir / "summary.json"
        item = {
            "config_path":
            CONFIGS_DIR / "claude-code" / "agent-suite-remote.yaml",
            "job_name": "j1",
            "job_dir": self.temp_dir / "j1",
            "hub_url": "https://hub.example/jobs/abc",
            "trial_summaries": [],
        }
        # A Hub URL is only recorded once the upload succeeded.
        for uploaded, want in ((False, ""), (True, item["hub_url"])):
            _RUN_MOD.write_run_summary(out,
                                       [{
                                           **item, "upload_succeeded": uploaded
                                       }], None)
            job = json.loads(out.read_text(encoding="utf-8"))["jobs"][0]
            self.assertEqual(job["hub_url"], want)
        self.assertEqual(job["config"], "claude-code/agent-suite-remote")
        blocker = self.temp_dir / "file"
        blocker.write_text("", encoding="utf-8")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            _RUN_MOD.write_run_summary(blocker / "summary.json", [], "x")
        self.assertIn("Failed to write run summary", err.getvalue())

    def _run_main(self,
                  argv: list[str],
                  fake_run: Any,
                  env: dict[str, str] | None = None) -> int | None:
        cfg_file = self.temp_dir / "cfg.yaml"
        cfg_file.write_text("agents:\n  - name: claude-code\n",
                            encoding="utf-8")
        patched_env = {
            "GITHUB_STEP_SUMMARY": "",
            "HARBOR_STAGE_GCS": "",
            "HARBOR_EVAL_BUCKET": "",
        }
        if env:
            patched_env.update(env)
        with patch("sys.argv", ["run.py", "-c", str(cfg_file), *argv]), \
             patch.dict(os.environ, patched_env), \
             patch.object(_RUN_MOD, "check_dependencies"), \
             patch.object(_RUN_MOD, "setup_host_auth"), \
             patch("subprocess.run", side_effect=fake_run):
            with self.assertRaises(SystemExit) as ctx:
                _RUN_MOD.main()
        return ctx.exception.code

    def _main_gcs_dataset(self, *argv: str):
        """main() on self.URI; returns (exit code, rendered configs, calls)."""
        jobs_dir = self.temp_dir / "jobs"
        fake_run, calls, rendered, seen_dataset = self._fake_subprocess(
            jobs_dir)
        # Under the repo: rendered configs hold repo-relative dataset paths.
        cache = _RUN_MOD.DOT_DATASETS_DIR / "gcs-test"
        self.addCleanup(shutil.rmtree, cache, True)
        with patch.object(_RUN_MOD, "GCS_DATASETS_DIR", cache), \
             patch.object(_RUN_MOD.shutil, "which", side_effect=self._which):
            code = self._run_main([
                "--dataset", self.URI, *argv, "--no-upload", "--no-report",
                "-o",
                str(jobs_dir)
            ], fake_run)
        self.assertEqual(seen_dataset, [True])
        # The per-run download is removed once the run is over.
        self.assertEqual(list(cache.iterdir()), [])
        return code, rendered, calls

    def test_main_runs_gcs_dataset_and_writes_summary(self) -> None:
        summary = self.temp_dir / "summary.json"
        code, rendered, calls = self._main_gcs_dataset("--run-label",
                                                       "v0.8.0-rc1",
                                                       "--summary-json",
                                                       str(summary))
        self.assertEqual(code, 0)
        self.assertRegex(rendered[0]["datasets"][0]["path"],
                         r"^eval/\.datasets/gcs-test/run-[^/]+/csat$")
        # Without --stage-gcs the only gcloud call is the download.
        self.assertEqual([c[-2] for c in calls if Path(c[0]).name == "gcloud"],
                         [self.URI])
        data = json.loads(summary.read_text(encoding="utf-8"))
        self.assertIsNone(data["error"])
        self.assertEqual(data["dataset"]["uri"], self.URI)
        self.assertRegex(data["dataset"]["digest"], r"^sha256:[0-9a-f]{64}$")
        job = data["jobs"][0]
        self.assertRegex(
            job.pop("job_name"),
            r"^csat_cc-agent-suite_v0\.8\.0-rc1_\d{8}-\d{6}-[0-9a-f]{6}$")
        self.assertEqual(
            job, {
                "config": str(self.temp_dir / "cfg.yaml"),
                "hub_url": "",
                "upload_succeeded": False,
                "eval_passed": True,
                "finished": True,
                "trials": 1,
                "gcs_uri": "",
                "stage_succeeded": False,
            })

    def test_main_scopes_tasks_to_the_gcs_dataset(self) -> None:
        code, rendered, _ = self._main_gcs_dataset("--task", "t2")
        self.assertEqual(code, 0)
        self.assertNotIn("datasets", rendered[0])
        self.assertEqual(len(rendered[0]["tasks"]), 1)
        self.assertRegex(rendered[0]["tasks"][0]["path"], r"/csat/t2$")

    def test_main_stages_job_dir_and_only_warns_on_failure(self) -> None:
        prefix = "gs://csat-datasets/releases/v1/"
        for rc in (0, 1):
            with self.subTest(gcloud_rc=rc):
                jobs_dir = self.temp_dir / f"jobs-{rc}"
                summary = self.temp_dir / f"summary-{rc}.json"
                fake_run, calls, _, _ = self._fake_subprocess(jobs_dir,
                                                              gcloud_rc=rc)
                err = io.StringIO()
                with patch.object(_RUN_MOD.shutil, "which",
                                  side_effect=self._which), \
                     contextlib.redirect_stderr(err):
                    code = self._run_main([
                        "--dataset", "smoke-check", "--min-score", "0",
                        "--summary-json",
                        str(summary), "--no-upload", "--no-report", "-o",
                        str(jobs_dir), "--stage-gcs", prefix
                    ], fake_run)
                self.assertEqual(code, 0)
                job = json.loads(
                    summary.read_text(encoding="utf-8"))["jobs"][0]
                resolved_job = (jobs_dir / job["job_name"]).resolve()
                dest = f"{prefix}{job['job_name']}"
                expected_calls = [[
                    "gcloud", "storage", "rsync", "--recursive",
                    "--ignore-symlinks",
                    f"--exclude={_RUN_MOD._GCS_MANIFEST_EXCLUDE_REGEX}",
                    str(resolved_job), dest
                ]]
                if rc == 0:
                    expected_calls.extend([
                        [
                            "gcloud", "storage", "rsync", "--recursive",
                            "--ignore-symlinks",
                            f"--exclude={_RUN_MOD._GCS_ROOT_RESULT_EXCLUDE_REGEX}",
                            str(resolved_job), dest
                        ],
                        [
                            "gcloud", "storage", "cp", "--ignore-symlinks",
                            str(resolved_job / "result.json"),
                            f"{dest}/result.json"
                        ],
                    ])
                self.assertEqual(
                    [c for c in calls if Path(c[0]).name == "gcloud"],
                    expected_calls)
                self.assertEqual(job["stage_succeeded"], rc == 0)
                self.assertEqual(job["gcs_uri"], dest if rc == 0 else "")
                self.assertEqual("Failed to stage" in err.getvalue(), rc != 0)

    def test_stage_job_to_gcs_manifest_last_ordering(self) -> None:
        job_dir = self.temp_dir / "smoke_cc_20261201-120000"
        (job_dir / "t1").mkdir(parents=True)
        (job_dir / "t1" / "result.json").write_text("{}", encoding="utf-8")
        (job_dir / "result.json").write_text("{}", encoding="utf-8")

        recorded: list[list[str]] = []
        with patch(
                "subprocess.run",
                side_effect=lambda cmd, *a, **k:
            (recorded.append([str(c)
                              for c in cmd]) or MagicMock(returncode=0))):
            uri = _RUN_MOD.stage_job_to_gcs(job_dir, "gs://my-bucket/jobs/")

        dest = "gs://my-bucket/jobs/smoke_cc_20261201-120000"
        rsync = [
            "gcloud", "storage", "rsync", "--recursive", "--ignore-symlinks"
        ]
        self.assertEqual(uri, dest)
        self.assertEqual(recorded, [
            [
                *rsync, f"--exclude={_RUN_MOD._GCS_MANIFEST_EXCLUDE_REGEX}",
                str(job_dir), dest
            ],
            [
                *rsync, f"--exclude={_RUN_MOD._GCS_ROOT_RESULT_EXCLUDE_REGEX}",
                str(job_dir), dest
            ],
            [
                "gcloud", "storage", "cp", "--ignore-symlinks",
                str(job_dir / "result.json"), f"{dest}/result.json"
            ],
        ])
        for rx, excluded, included in (
            (_RUN_MOD._GCS_MANIFEST_EXCLUDE_REGEX,
             ("result.json", "t1/result.json", ".harbor-upload/job.tar.gz",
              "t1/.harbor-upload/result.json"),
             ("config.json", "t1/sub/result.json", "t1/result.json.bak",
              "result.json\n")),
            (_RUN_MOD._GCS_ROOT_RESULT_EXCLUDE_REGEX,
             ("result.json", ".harbor-upload/job.tar.gz",
              "t1/.harbor-upload/result.json"),
             ("t1/result.json", "config.json", "result.json.bak")),
        ):
            self.assertFalse(rx.startswith("^"))
            self.assertNotIn(",", rx)
            pat = re.compile(rx)
            for rel in excluded:
                self.assertIsNotNone(pat.match(rel), f"should match {rel!r}")
            for rel in included:
                self.assertIsNone(pat.match(rel), f"should not match {rel!r}")

    def test_stage_job_to_gcs_stops_before_manifests_on_failure_and_interrupt(
            self) -> None:
        job_dir = self.temp_dir / "job-abort"
        job_dir.mkdir()
        (job_dir / "result.json").write_text("{}", encoding="utf-8")

        # Phase 1 rsync failure aborts before Phase 2/3 and quotes retry cmd.
        recorded: list[list[str]] = []
        err = io.StringIO()
        with patch("subprocess.run",
                   side_effect=lambda cmd, *a, **k: (recorded.append(
                       [str(c) for c in cmd]) or MagicMock(returncode=1))), \
             contextlib.redirect_stderr(err):
            self.assertIsNone(
                _RUN_MOD.stage_job_to_gcs(job_dir, "gs://my-bucket/jobs"))
        self.assertEqual(len(recorded), 1)
        self.assertIn("Skipped 2 remaining manifest upload(s)", err.getvalue())
        self.assertIn("'--exclude=", err.getvalue())

        # KeyboardInterrupt on Phase 2 aborts before root result.json cp.
        recorded.clear()
        err = io.StringIO()

        def interrupt_phase2(cmd, *args, **kwargs):
            recorded.append([str(c) for c in cmd])
            if len(recorded) == 2:
                raise KeyboardInterrupt
            return MagicMock(returncode=0)

        with patch("subprocess.run", side_effect=interrupt_phase2), \
             contextlib.redirect_stderr(err):
            self.assertIsNone(
                _RUN_MOD.stage_job_to_gcs(job_dir, "gs://my-bucket/jobs"))
        self.assertEqual(len(recorded), 2)
        self.assertIn("Skipped 1 remaining manifest upload(s)", err.getvalue())
        self.assertIn(str(job_dir), err.getvalue())

    def test_stage_job_to_gcs_rejects_symlinks_unsafe_names_and_empty_dirs(
            self) -> None:
        outside = self.temp_dir / "outside"
        outside.mkdir()
        (outside / "result.json").write_text("{}", encoding="utf-8")
        symlink_job = self.temp_dir / "symlink-job"
        symlink_job.symlink_to(outside, target_is_directory=True)
        dash_job = self.temp_dir / "-dash-job"
        dash_job.mkdir()
        empty_job = self.temp_dir / "empty-job"
        empty_job.mkdir()
        missing_job = self.temp_dir / "does-not-exist"

        for bad_dir in (symlink_job, dash_job, empty_job, missing_job):
            with self.subTest(bad_dir=bad_dir.name):
                recorded: list[list[str]] = []
                err = io.StringIO()
                with patch("subprocess.run",
                           side_effect=lambda cmd, *a, **k: recorded.append(
                               cmd)), \
                     contextlib.redirect_stderr(err):
                    self.assertIsNone(
                        _RUN_MOD.stage_job_to_gcs(bad_dir, "gs://b/jobs"))
                self.assertEqual(recorded, [])
                self.assertIn("Warning:", err.getvalue())

        # Symlinked root result.json skips Phase 3 cp; rsync passes ignore flag.
        mixed_job = self.temp_dir / "mixed-job"
        mixed_job.mkdir()
        (mixed_job / "result.json").symlink_to(outside / "result.json")
        recorded = []
        with patch(
                "subprocess.run",
                side_effect=lambda cmd, *a, **k:
            (recorded.append([str(c)
                              for c in cmd]) or MagicMock(returncode=0))):
            self.assertEqual(
                _RUN_MOD.stage_job_to_gcs(mixed_job, "gs://b/jobs"),
                "gs://b/jobs/mixed-job")
        self.assertEqual([c[2] for c in recorded], ["rsync", "rsync"])

    def test_stage_job_to_gcs_exact_stages_directly_and_prunes(self) -> None:
        job_dir = self.temp_dir / "smoke_cc_20261201-120000"
        (job_dir / "t1").mkdir(parents=True)
        (job_dir / "t1" / "result.json").write_text("{}", encoding="utf-8")
        (job_dir / "result.json").write_text("{}", encoding="utf-8")

        recorded: list[list[str]] = []
        with patch(
                "subprocess.run",
                side_effect=lambda cmd, *a, **k:
            (recorded.append([str(c)
                              for c in cmd]) or MagicMock(returncode=0))):
            uri = _RUN_MOD.stage_job_to_gcs(
                job_dir,
                "gs://my-bucket/v0.8.0/ts/csat/cc-baseline/",
                exact=True)

        dest = "gs://my-bucket/v0.8.0/ts/csat/cc-baseline"
        rsync = [
            "gcloud", "storage", "rsync", "--recursive", "--ignore-symlinks"
        ]
        prune = [*rsync, "--delete-unmatched-destination-objects"]
        self.assertEqual(uri, dest)
        self.assertEqual(recorded, [
            [
                *rsync, f"--exclude={_RUN_MOD._GCS_MANIFEST_EXCLUDE_REGEX}",
                str(job_dir), dest
            ],
            [
                *rsync, f"--exclude={_RUN_MOD._GCS_ROOT_RESULT_EXCLUDE_REGEX}",
                str(job_dir), dest
            ],
            [
                "gcloud", "storage", "cp", "--ignore-symlinks",
                str(job_dir / "result.json"), f"{dest}/result.json"
            ],
            [
                *prune, f"--exclude={_RUN_MOD._GCS_SCRATCH_EXCLUDE_REGEX}",
                str(job_dir), dest
            ],
        ])

        # Without root result.json, exact mode still prunes any stale objects
        # (including stale root result.json) in the final cleanup pass.
        (job_dir / "result.json").unlink()
        recorded.clear()
        with patch(
                "subprocess.run",
                side_effect=lambda cmd, *a, **k:
            (recorded.append([str(c)
                              for c in cmd]) or MagicMock(returncode=0))):
            uri = _RUN_MOD.stage_job_to_gcs(job_dir, dest, exact=True)
        self.assertEqual(uri, dest)
        self.assertEqual(recorded, [
            [
                *rsync, f"--exclude={_RUN_MOD._GCS_MANIFEST_EXCLUDE_REGEX}",
                str(job_dir), dest
            ],
            [
                *rsync, f"--exclude={_RUN_MOD._GCS_ROOT_RESULT_EXCLUDE_REGEX}",
                str(job_dir), dest
            ],
            [
                *prune, f"--exclude={_RUN_MOD._GCS_SCRATCH_EXCLUDE_REGEX}",
                str(job_dir), dest
            ],
        ])
        scratch_pat = re.compile(_RUN_MOD._GCS_SCRATCH_EXCLUDE_REGEX)
        self.assertIsNotNone(scratch_pat.match(".harbor-upload/job.tar.gz"))
        self.assertIsNone(scratch_pat.match("t1/.harbor-uploads.log"))

        # Bare bucket (with or without trailing slash) is refused in exact mode.
        for bare in ("gs://my-bucket", "gs://my-bucket/"):
            with self.subTest(bare=bare):
                recorded.clear()
                err = io.StringIO()
                with patch("subprocess.run",
                           side_effect=lambda cmd, *a, **k: recorded.append(
                               cmd)), contextlib.redirect_stderr(err):
                    self.assertIsNone(
                        _RUN_MOD.stage_job_to_gcs(job_dir, bare, exact=True))
                self.assertEqual(recorded, [])
                self.assertIn("bare bucket", err.getvalue())

    def test_main_stage_gcs_exact_stages_to_exact_uri(self) -> None:
        jobs_dir = self.temp_dir / "jobs-exact"
        summary = self.temp_dir / "summary-exact.json"
        fake_run, calls, _, _ = self._fake_subprocess(jobs_dir)
        dest = "gs://my-bucket/v0.8.0/20261214T215024189Z/csat/cc-baseline"
        with patch.object(_RUN_MOD.shutil, "which", side_effect=self._which):
            code = self._run_main(
                [
                    "--dataset", "smoke-check", "--min-score", "0",
                    "--summary-json",
                    str(summary), "--no-upload", "--no-report", "-o",
                    str(jobs_dir), "--stage-gcs", f"{dest}/",
                    "--stage-gcs-exact"
                ],
                fake_run,
            )
        self.assertEqual(code, 0)
        job = json.loads(summary.read_text(encoding="utf-8"))["jobs"][0]
        self.assertTrue(job["stage_succeeded"])
        self.assertEqual(job["gcs_uri"], dest)
        gcloud_calls = [c for c in calls if Path(c[0]).name == "gcloud"]
        self.assertEqual(len(gcloud_calls), 4)
        self.assertEqual(gcloud_calls[-2][-1], f"{dest}/result.json")
        self.assertIn("--delete-unmatched-destination-objects",
                      gcloud_calls[-1])
        self.assertFalse(
            any("--delete-unmatched-destination-objects" in c
                for c in gcloud_calls[:-1]))

        # A single config split into multiple KB-blackout jobs is also refused
        # before any harbor run starts.
        summary_split = self.temp_dir / "summary-exact-split.json"
        fake_split, calls_split, _, _ = self._fake_subprocess(jobs_dir)
        with patch.object(_RUN_MOD.shutil, "which", side_effect=self._which), \
             patch.object(
                 _RUN_MOD,
                 "split_by_kb_blackout",
                 side_effect=lambda cfg: [(None, dict(cfg)),
                                          (None, dict(cfg))]):
            code = self._run_main(
                [
                    "--dataset", "smoke-check", "--summary-json",
                    str(summary_split), "--no-upload", "--no-report",
                    "--stage-gcs", dest, "--stage-gcs-exact"
                ],
                fake_split,
            )
        self.assertEqual(code, 1)
        self.assertFalse(any(Path(c[0]).name == "harbor" for c in calls_split))
        split_data = json.loads(summary_split.read_text(encoding="utf-8"))
        self.assertIn("--stage-gcs-exact requires a single job",
                      split_data["error"])

    def test_main_stage_gcs_env_fallback_and_disable_override(self) -> None:
        jobs_dir = self.temp_dir / "jobs-env"
        summary = self.temp_dir / "summary-env.json"
        fake_run, calls, _, _ = self._fake_subprocess(jobs_dir)
        out = io.StringIO()
        with patch.object(_RUN_MOD.shutil, "which", side_effect=self._which), \
             contextlib.redirect_stdout(out):
            code = self._run_main(
                [
                    "--dataset", "smoke-check", "--min-score", "0",
                    "--summary-json",
                    str(summary), "--no-upload", "--no-report", "-o",
                    str(jobs_dir)
                ],
                fake_run,
                env={
                    "HARBOR_STAGE_GCS": "gs://csat-datasets/jobs/",
                },
            )
        self.assertEqual(code, 0)
        job = json.loads(summary.read_text(encoding="utf-8"))["jobs"][0]
        dest = f"gs://csat-datasets/jobs/{job['job_name']}"
        self.assertTrue(job["stage_succeeded"])
        self.assertEqual(job["gcs_uri"], dest)
        self.assertIn(f"GCS: {dest}", out.getvalue())
        self.assertTrue(any(Path(c[0]).name == "gcloud" for c in calls))

        # Passing --stage-gcs "" disables staging even if env var is set.
        jobs_dir_off = self.temp_dir / "jobs-off"
        summary_off = self.temp_dir / "summary-off.json"
        fake_run_off, calls_off, _, _ = self._fake_subprocess(jobs_dir_off)
        with patch.object(_RUN_MOD.shutil, "which", side_effect=self._which):
            code = self._run_main(
                [
                    "--dataset", "smoke-check", "--min-score", "0",
                    "--summary-json",
                    str(summary_off), "--no-upload", "--no-report", "-o",
                    str(jobs_dir_off), "--stage-gcs", ""
                ],
                fake_run_off,
                env={
                    "HARBOR_STAGE_GCS": "gs://csat-datasets/jobs/",
                },
            )
        self.assertEqual(code, 0)
        self.assertFalse(any(Path(c[0]).name == "gcloud" for c in calls_off))
        job_off = json.loads(
            summary_off.read_text(encoding="utf-8"))["jobs"][0]
        self.assertFalse(job_off["stage_succeeded"])
        self.assertEqual(job_off["gcs_uri"], "")

    def test_main_dual_write_hub_and_gcs_are_independent(self) -> None:
        for hub_rc, gcs_rc in ((0, 0), (1, 0), (0, 1)):
            with self.subTest(hub_rc=hub_rc, gcs_rc=gcs_rc):
                jobs_dir = self.temp_dir / f"dual-{hub_rc}-{gcs_rc}"
                summary = self.temp_dir / f"dual-{hub_rc}-{gcs_rc}.json"
                fake_run, calls, _, _ = self._fake_subprocess(jobs_dir,
                                                              gcloud_rc=gcs_rc,
                                                              upload_rc=hub_rc)
                out = io.StringIO()
                err = io.StringIO()
                with patch.object(_RUN_MOD.shutil, "which",
                                  side_effect=self._which), \
                     contextlib.redirect_stdout(out), \
                     contextlib.redirect_stderr(err):
                    code = self._run_main(
                        [
                            "--dataset", "smoke-check", "--min-score", "0",
                            "--summary-json",
                            str(summary), "--upload", "--no-report", "-o",
                            str(jobs_dir), "--stage-gcs",
                            "gs://csat-datasets/jobs"
                        ],
                        fake_run,
                        env={
                            "HARBOR_VIEWER_JOBS_URL":
                            "https://hub.example.com/jobs"
                        },
                    )
                self.assertEqual(code, 0)
                if (hub_rc, gcs_rc) == (0, 0):
                    gcloud_idxs = [
                        i for i, c in enumerate(calls)
                        if Path(c[0]).name == "gcloud"
                    ]
                    upload_idxs = [
                        i for i, c in enumerate(calls)
                        if len(c) >= 2 and c[1] == "upload"
                    ]
                    self.assertTrue(gcloud_idxs)
                    self.assertTrue(upload_idxs)
                    self.assertLess(max(gcloud_idxs), min(upload_idxs))
                job = json.loads(
                    summary.read_text(encoding="utf-8"))["jobs"][0]
                self.assertEqual(job["upload_succeeded"], hub_rc == 0)
                self.assertEqual(
                    job["hub_url"], "https://hub.example.com/jobs/job-uuid-123"
                    if hub_rc == 0 else "")
                self.assertEqual(job["stage_succeeded"], gcs_rc == 0)
                want_gcs = f"gs://csat-datasets/jobs/{job['job_name']}"
                self.assertEqual(job["gcs_uri"],
                                 want_gcs if gcs_rc == 0 else "")
                if gcs_rc == 0:
                    self.assertIn(f"GCS: {want_gcs}", out.getvalue())
                else:
                    self.assertIn(
                        "(GCS stage failed: gs://csat-datasets/jobs)",
                        out.getvalue())

    def test_resolve_stage_gcs_prefixes_additive_and_local_conf(self) -> None:
        conf = self.temp_dir / "eval_storage.conf"
        conf.write_text(
            "# comment\nHARBOR_EVAL_BUCKET=first\n"
            "export HARBOR_EVAL_BUCKET='my-eval-bucket' # prod\n",
            encoding="utf-8",
        )
        missing = self.temp_dir / "absent.conf"
        cases = [
            # (args_stage_gcs, upload, is_preview, env, conf_path, want)
            ("gs://cli/p/", False, False, {}, conf, ["gs://cli/p"]),
            ("gs://cli/p/", True, False, {}, conf,
             ["gs://cli/p", "gs://my-eval-bucket"]),
            ("gs://my-eval-bucket/", True, False, {}, conf,
             ["gs://my-eval-bucket"]),
            ("", True, False, {
                "HARBOR_STAGE_GCS": "gs://env/p"
            }, conf, ["gs://my-eval-bucket"]),
            ("", False, False, {
                "HARBOR_STAGE_GCS": "gs://env/p"
            }, conf, []),
            (None, False, False, {
                "HARBOR_STAGE_GCS": "gs://env/p/"
            }, conf, ["gs://env/p"]),
            (None, True, False, {
                "HARBOR_STAGE_GCS": "gs://env/p/"
            }, conf, ["gs://env/p", "gs://my-eval-bucket"]),
            (None, True, False, {
                "HARBOR_STAGE_GCS": ""
            }, conf, ["gs://my-eval-bucket"]),
            (None, True, False, {}, conf, ["gs://my-eval-bucket"]),
            # HARBOR_EVAL_BUCKET env var overrides eval_storage.conf and dedups cleanly.
            ("gs://test-bucket", True, False, {
                "HARBOR_EVAL_BUCKET": "test-bucket"
            }, conf, ["gs://test-bucket"]),
            (None, True, False, {
                "HARBOR_EVAL_BUCKET": "gs://test-bucket/sub/"
            }, conf, ["gs://test-bucket/sub"]),
            (None, True, False, {
                "HARBOR_EVAL_BUCKET": "test-bucket"
            }, missing, ["gs://test-bucket"]),
            (None, False, False, {}, conf, []),
            (None, True, True, {}, conf, []),
            (None, True, False, {}, missing, []),
        ]
        with patch.object(_RUN_MOD.shutil, "which", side_effect=self._which):
            for flag, upload, preview, env, path, want in cases:
                with self.subTest(flag=flag,
                                  upload=upload,
                                  preview=preview,
                                  env=env,
                                  conf=path.name):
                    got = _RUN_MOD.resolve_stage_gcs_prefixes(
                        flag,
                        upload=upload,
                        is_preview=preview,
                        environ=env,
                        conf_path=path,
                    )
                    self.assertEqual(got, want)

        # Empty or invalid eval_storage.conf / HARBOR_EVAL_BUCKET entries.
        empty_conf = self.temp_dir / "empty.conf"
        empty_conf.write_text("HARBOR_EVAL_BUCKET=\n", encoding="utf-8")
        bad_conf = self.temp_dir / "bad.conf"
        bad_conf.write_text("HARBOR_EVAL_BUCKET=${UNEXPANDED}\n",
                            encoding="utf-8")
        with patch.object(_RUN_MOD.shutil, "which", side_effect=self._which):
            self.assertEqual(
                _RUN_MOD.resolve_stage_gcs_prefixes(None,
                                                    upload=True,
                                                    is_preview=False,
                                                    environ={},
                                                    conf_path=empty_conf), [])
            with self.assertRaisesRegex(RuntimeError, "bad.conf"):
                _RUN_MOD.resolve_stage_gcs_prefixes(None,
                                                    upload=True,
                                                    is_preview=False,
                                                    environ={},
                                                    conf_path=bad_conf)
            with self.assertRaisesRegex(RuntimeError, "HARBOR_EVAL_BUCKET"):
                _RUN_MOD.resolve_stage_gcs_prefixes(
                    None,
                    upload=True,
                    is_preview=False,
                    environ={"HARBOR_EVAL_BUCKET": "${UNEXPANDED}"},
                    conf_path=conf)

        # Missing gcloud warns on conf auto-default but fails on explicit flag.
        err = io.StringIO()
        with patch.object(_RUN_MOD.shutil, "which", return_value=None), \
             contextlib.redirect_stderr(err):
            self.assertEqual(
                _RUN_MOD.resolve_stage_gcs_prefixes(None,
                                                    upload=True,
                                                    is_preview=False,
                                                    environ={},
                                                    conf_path=conf), [])
            self.assertIn("Skipping default GCS staging", err.getvalue())
            with self.assertRaisesRegex(RuntimeError, "gcloud CLI"):
                _RUN_MOD.resolve_stage_gcs_prefixes("gs://cli/p",
                                                    upload=False,
                                                    is_preview=False,
                                                    environ={},
                                                    conf_path=conf)

    def test_main_additive_and_partial_failure_gcs_staging(self) -> None:
        conf = self.temp_dir / "eval_storage.conf"
        conf.write_text("HARBOR_EVAL_BUCKET=my-eval-bucket\n",
                        encoding="utf-8")
        cases = (
            # (name, with_explicit, fail_prefix, want_primary_ok, want_printed_prefixes, want_fail_msg)
            ("both_succeed", True, None, True, ("gs://extra/custom",
                                                "gs://my-eval-bucket"), False),
            ("upload_only_default", False, None, True,
             ("gs://my-eval-bucket", ), False),
            ("explicit_ok_default_fail", True, "gs://my-eval-bucket/", True,
             ("gs://extra/custom", ), True),
            ("explicit_fail_default_ok", True, "gs://extra/custom/", False,
             ("gs://my-eval-bucket", ), True),
        )
        for name, with_explicit, fail_prefix, want_ok, want_printed, want_fail in cases:
            with self.subTest(name):
                jobs_dir = self.temp_dir / f"jobs-{name}"
                summary = self.temp_dir / f"summary-{name}.json"
                base_run, calls, _, _ = self._fake_subprocess(jobs_dir)

                def _run(cmd, **kwargs):
                    if (fail_prefix and Path(cmd[0]).name == "gcloud" and any(
                            str(a).startswith(fail_prefix) for a in cmd)):
                        calls.append(list(cmd))
                        return subprocess.CompletedProcess(
                            cmd, 1, "", "denied")
                    return base_run(cmd, **kwargs)

                out = io.StringIO()
                err = io.StringIO()
                with patch.object(_RUN_MOD, "EVAL_STORAGE_CONF_PATH", conf), \
                     patch.object(_RUN_MOD.shutil, "which", side_effect=self._which), \
                     contextlib.redirect_stdout(out), \
                     contextlib.redirect_stderr(err):
                    argv = [
                        "--dataset", "smoke-check", "--min-score", "0",
                        "--summary-json",
                        str(summary), "--upload", "--no-report", "-o",
                        str(jobs_dir)
                    ]
                    if with_explicit:
                        argv.extend(["--stage-gcs", "gs://extra/custom"])
                    code = self._run_main(argv, _run)
                self.assertEqual(code, 0)
                job = json.loads(
                    summary.read_text(encoding="utf-8"))["jobs"][0]
                primary_prefix = ("gs://extra/custom"
                                  if with_explicit else "gs://my-eval-bucket")
                primary_uri = f"{primary_prefix}/{job['job_name']}"
                self.assertEqual(job["stage_succeeded"], want_ok)
                self.assertEqual(job["gcs_uri"],
                                 primary_uri if want_ok else "")
                stdout = out.getvalue()
                for prefix in want_printed:
                    self.assertIn(f"GCS: {prefix}/{job['job_name']}", stdout)
                if want_fail:
                    self.assertIn(
                        f"(GCS stage failed: {fail_prefix.rstrip('/')})",
                        stdout)
                else:
                    self.assertNotIn("(GCS stage failed", stdout)

        # --stage-gcs-exact applies only to the explicit destination, never to
        # the additive default bucket (and refuses running without explicit --stage-gcs).
        jobs_exact = self.temp_dir / "jobs-exact-upload"
        summary_exact = self.temp_dir / "summary-exact-upload.json"
        fake_exact, exact_calls, _, _ = self._fake_subprocess(jobs_exact)
        with patch.object(_RUN_MOD, "EVAL_STORAGE_CONF_PATH", conf), \
             patch.object(_RUN_MOD.shutil, "which", side_effect=self._which):
            code = self._run_main(
                [
                    "--dataset", "smoke-check", "--min-score", "0",
                    "--summary-json",
                    str(summary_exact), "--upload", "--stage-gcs",
                    "gs://extra/custom", "--stage-gcs-exact", "--no-report",
                    "-o",
                    str(jobs_exact)
                ],
                fake_exact,
            )
            self.assertEqual(code, 0)
            fake_missing, missing_calls, _, _ = self._fake_subprocess(
                self.temp_dir / "jobs-exact-missing")
            err_missing = io.StringIO()
            with contextlib.redirect_stderr(err_missing):
                code_missing = self._run_main(
                    [
                        "--dataset", "smoke-check", "--upload",
                        "--stage-gcs-exact", "--no-report"
                    ],
                    fake_missing,
                )
            self.assertEqual(code_missing, 1)
            self.assertIn("--stage-gcs-exact requires --stage-gcs",
                          err_missing.getvalue())
            self.assertEqual(missing_calls, [])
        exact_job = json.loads(
            summary_exact.read_text(encoding="utf-8"))["jobs"][0]
        self.assertEqual(exact_job["gcs_uri"], "gs://extra/custom")
        gcloud_cmds = [c for c in exact_calls if Path(c[0]).name == "gcloud"]
        self.assertTrue(
            any("--delete-unmatched-destination-objects" in c
                and "gs://extra/custom" in c for c in gcloud_cmds))
        default_dest = f"gs://my-eval-bucket/{exact_job['job_name']}"
        self.assertTrue(
            any(any(default_dest in a for a in c) for c in gcloud_cmds))
        self.assertFalse(
            any("--delete-unmatched-destination-objects" in c and any(
                "gs://my-eval-bucket" in a for a in c) for c in gcloud_cmds))

    def test_publish_github_step_summary_includes_gcs_uri(self) -> None:
        summary_md = self.temp_dir / "step_summary.md"
        cfg_p = self.temp_dir / "cfg.yaml"
        publish_github_step_summary(
            [
                {
                    "config_path": cfg_p,
                    "job_name": "job-ok",
                    "hub_url": "https://hub.example.com/jobs/uuid-1",
                    "upload_succeeded": True,
                    "eval_passed": True,
                    "gcs_uri": "gs://b/jobs/job-ok",
                    "stage_requested": True,
                    "trial_summaries": [],
                },
                {
                    "config_path": cfg_p,
                    "job_name": "job-fail-stage",
                    "hub_url": None,
                    "upload_succeeded": False,
                    "eval_passed": True,
                    "gcs_uri": None,
                    "stage_requested": True,
                    "trial_summaries": [],
                },
                {
                    "config_path": cfg_p,
                    "job_name": "job-no-stage",
                    "hub_url": None,
                    "upload_succeeded": False,
                    "eval_passed": True,
                    "trial_summaries": [],
                },
                {
                    "config_path":
                    cfg_p,
                    "job_name":
                    "job-multi-partial",
                    "hub_url":
                    None,
                    "upload_succeeded":
                    False,
                    "eval_passed":
                    True,
                    "gcs_uris": [
                        "gs://b/jobs/job-multi-partial",
                        "gs://b2/jobs/job-multi-partial",
                    ],
                    "stage_failed":
                    True,
                    "stage_failed_prefixes": ["gs://default-b"],
                    "trial_summaries": [],
                },
            ],
            upload_enabled=True,
            summary_path=summary_md,
        )
        text = summary_md.read_text(encoding="utf-8")
        self.assertIn("- **GCS URI**: `gs://b/jobs/job-ok`\n", text)
        self.assertIn("- **GCS URI**: `gs://b/jobs/job-multi-partial`\n", text)
        self.assertIn("- **GCS URI**: `gs://b2/jobs/job-multi-partial`\n",
                      text)
        self.assertIn("- **GCS URI**: *(⚠️ staging failed)*\n", text)
        self.assertIn("- **GCS URI**: *(⚠️ staging failed: gs://default-b)*\n",
                      text)
        self.assertEqual(text.count("- **GCS URI**:"), 5)

    def test_main_early_failure_writes_summary_and_runs_nothing(self) -> None:
        cfg2 = self.temp_dir / "cfg2.yaml"
        cfg2.write_text("agents:\n  - name: claude-code\n", encoding="utf-8")
        cases = (
            (["--dataset", "gs://"], True, None, "not a GCS location"),
            (["--stage-gcs",
              "csat-datasets/x"], True, None, "not a GCS location"),
            (["--stage-gcs", "gs://csat-datasets/x"], False, None,
             "--stage-gcs needs the gcloud CLI"),
            ([], True, {
                "HARBOR_STAGE_GCS": "not-a-bucket"
            }, "HARBOR_STAGE_GCS"),
            (["--stage-gcs-exact"], True, None,
             "--stage-gcs-exact requires --stage-gcs"),
            (["--stage-gcs", "gs://my-bucket",
              "--stage-gcs-exact"], True, None, "bare bucket"),
            ([
                "-c",
                str(cfg2), "--stage-gcs", "gs://my-bucket/x",
                "--stage-gcs-exact"
            ], True, None, "--stage-gcs-exact requires a single job"),
        )
        for argv, has_gcloud, env, error in cases:
            with self.subTest(argv=argv, env=env):
                summary = self.temp_dir / "summary.json"
                fake_run, calls, _, _ = self._fake_subprocess()
                with patch.object(_RUN_MOD.shutil,
                                  "which",
                                  side_effect=lambda n: None if n == "gcloud"
                                  and not has_gcloud else self._which(n)):
                    code = self._run_main(
                        [
                            "--dataset", "smoke-check", *argv,
                            "--summary-json",
                            str(summary)
                        ],
                        fake_run,
                        env=env,
                    )
                self.assertEqual(code, 1)
                self.assertEqual(calls, [])
                data = json.loads(summary.read_text(encoding="utf-8"))
                self.assertEqual(data["jobs"], [])
                self.assertIsNone(data["dataset"])
                self.assertIn(error, data["error"])

    def test_main_skips_summary_on_dry_run(self) -> None:
        summary = self.temp_dir / "summary.json"
        self._run_main([
            "--dataset", "smoke-check", "--summary-json",
            str(summary), "--no-upload", "--no-report", "--dry-run"
        ], lambda *a, **k: MagicMock(returncode=0))
        self.assertFalse(summary.exists())

    def test_main_uses_task_metadata_min_score_and_cli_override(self) -> None:
        ds_dir = self.temp_dir / "local-min-score-ds"
        task_dir = ds_dir / "low-thresh-task"
        task_dir.mkdir(parents=True)
        (task_dir / "task.toml").write_text(
            '[task]\nname = "demo/low-thresh-task"\n\n'
            "[metadata]\nmin_score = 0.01\n",
            encoding="utf-8",
        )
        (task_dir / "instruction.md").write_text("do work\n", encoding="utf-8")

        strict_dir = ds_dir / "strict-task"
        strict_dir.mkdir(parents=True)
        (strict_dir / "task.toml").write_text(
            '[task]\nname = "demo/strict-task"\n',
            encoding="utf-8",
        )
        (strict_dir / "instruction.md").write_text("do work\n",
                                                   encoding="utf-8")

        def make_fake_run(target_jobs_dir: Path,
                          trial_rewards: list[tuple[Path, str, float]]):

            def fake_run(cmd, *args, **kwargs):
                res = MagicMock()
                res.returncode = 0
                if isinstance(cmd, list) and Path(cmd[0]).name == "harbor":
                    if cmd[1] == "run":
                        job_dir = target_jobs_dir / cmd[cmd.index("--job-name")
                                                        + 1]
                        job_dir.mkdir(parents=True, exist_ok=True)
                        (job_dir / "result.json").write_text(
                            '{"id": "job-uuid-min"}', encoding="utf-8")
                        for t_path, t_name, reward_val in trial_rewards:
                            trial = job_dir / f"{t_name}__t1"
                            trial.mkdir(parents=True)
                            (trial / "result.json").write_text(
                                json.dumps({
                                    "trial_name": f"{t_name}__t1",
                                    "task_name": t_name,
                                    "task_id": {
                                        "path": str(t_path)
                                    },
                                    "verifier_result": {
                                        "rewards": {
                                            "reward": reward_val
                                        }
                                    },
                                }),
                                encoding="utf-8",
                            )
                return res

            return fake_run

        pass_jobs = self.temp_dir / "jobs-min-score-pass"
        meta_fail_jobs = self.temp_dir / "jobs-min-score-meta-fail"
        cli_fail_jobs = self.temp_dir / "jobs-min-score-cli-fail"
        mixed_fail_jobs = self.temp_dir / "jobs-min-score-mixed-fail"

        with patch.object(_RUN_MOD.shutil, "which", side_effect=self._which):
            code_pass = self._run_main(
                [
                    "--dataset",
                    str(ds_dir),
                    "--no-upload",
                    "--no-report",
                    "-o",
                    str(pass_jobs),
                ],
                make_fake_run(
                    pass_jobs,
                    [(task_dir, "low-thresh-task", 0.05),
                     (strict_dir, "strict-task", 1.0)],
                ),
            )
            single_err = io.StringIO()
            with contextlib.redirect_stderr(single_err):
                code_single_fail = self._run_main(
                    [
                        "--dataset",
                        str(ds_dir),
                        "-t",
                        "low-thresh-task",
                        "--no-upload",
                        "--no-report",
                        "-o",
                        str(meta_fail_jobs),
                    ],
                    make_fake_run(
                        meta_fail_jobs,
                        [(task_dir, "low-thresh-task", 0.005)],
                    ),
                )
            mixed_err = io.StringIO()
            with contextlib.redirect_stderr(mixed_err):
                code_mixed_fail = self._run_main(
                    [
                        "--dataset",
                        str(ds_dir),
                        "--no-upload",
                        "--no-report",
                        "-o",
                        str(mixed_fail_jobs),
                    ],
                    make_fake_run(
                        mixed_fail_jobs,
                        [(task_dir, "low-thresh-task", 0.005),
                         (strict_dir, "strict-task", 1.0)],
                    ),
                )
            code_cli_fail = self._run_main(
                [
                    "--dataset",
                    str(ds_dir),
                    "--min-score",
                    "1.0",
                    "--no-upload",
                    "--no-report",
                    "-o",
                    str(cli_fail_jobs),
                ],
                make_fake_run(
                    cli_fail_jobs,
                    [(task_dir, "low-thresh-task", 0.05),
                     (strict_dir, "strict-task", 1.0)],
                ),
            )
        self.assertEqual(code_pass, 0)
        self.assertEqual(code_single_fail, 1)
        self.assertIn("0.01", single_err.getvalue())
        self.assertEqual(code_mixed_fail, 1)
        self.assertIn("configured threshold", mixed_err.getvalue())
        self.assertEqual(code_cli_fail, 1)


class TestLocalSmokeCompute(unittest.TestCase):
    """Tests for check_local_smoke_compute and drop_unused_compute_kubeconfig."""

    def test_smoke_check_tasks_declare_requires_tpu_false(self) -> None:
        config = {
            "agents": [{
                "env": {
                    "COMPUTE_BACKEND": "${COMPUTE_BACKEND:-gke_job}"
                }
            }],
            "datasets": [{
                "path": str(DATASETS_DIR / "smoke-check")
            }],
        }
        # Real shipped configs use ${COMPUTE_BACKEND:-gke_job} overridden via env.
        with patch.dict(os.environ, {"COMPUTE_BACKEND": "local"}, clear=False):
            _RUN_MOD.check_local_smoke_compute(config)

    def test_local_smoke_compute_template_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_datasets = Path(tmp)
            smoke_task = fake_datasets / "smoke-check" / "needs-tpu"
            other_task = fake_datasets / "nightly-functional" / "uses-tpu"
            for task_dir, name, category in (
                (smoke_task, "needs-tpu", "smoke-check"),
                (other_task, "uses-tpu", "nightly"),
            ):
                task_dir.mkdir(parents=True)
                (task_dir / "task.toml").write_text(
                    f'[task]\nname = "{name}"\n[metadata]\ncategory = "{category}"\n',
                    encoding="utf-8",
                )
            template_agent = [{
                "env": {
                    "COMPUTE_BACKEND": "${COMPUTE_BACKEND:-gke_job}"
                }
            }]
            cases = [
                ("gke_allows_tpu_smoke", "gke_job", {
                    "datasets": [{
                        "path": str(fake_datasets / "smoke-check")
                    }]
                }, None),
                ("local_blocks_smoke_dataset", "local", {
                    "datasets": [{
                        "path": str(fake_datasets / "smoke-check")
                    }]
                }, "requires_tpu = false"),
                ("local_blocks_smoke_task", "local", {
                    "tasks": [{
                        "path": str(smoke_task)
                    }]
                }, "requires_tpu = false"),
                ("local_allows_non_smoke_task", "local", {
                    "tasks": [{
                        "path": str(other_task)
                    }]
                }, None),
                ("env_overrides_agent_backend", "gke_job", {
                    "environment": {
                        "env": {
                            "COMPUTE_BACKEND": "local"
                        }
                    },
                    "tasks": [{
                        "path": str(smoke_task)
                    }],
                }, "requires_tpu = false"),
            ]
            with patch.object(_RUN_MOD, "DATASETS_DIR", fake_datasets):
                for label, env_backend, extra_cfg, expected_err in cases:
                    config = {"agents": template_agent, **extra_cfg}
                    with self.subTest(case=label), patch.dict(
                            os.environ, {"COMPUTE_BACKEND": env_backend},
                            clear=False):
                        if expected_err:
                            with self.assertRaises(RuntimeError) as ctx:
                                _RUN_MOD.check_local_smoke_compute(config)
                            self.assertIn(expected_err, str(ctx.exception))
                        else:
                            _RUN_MOD.check_local_smoke_compute(config)

    def test_drop_unused_compute_kubeconfig_strips_mount_and_unset_gke_vars(
            self) -> None:
        config = {
            "environment": {
                "mounts": [
                    {
                        "source":
                        "${HOST_ADC}",
                        "target":
                        "/root/.config/gcloud/application_default_credentials.json",
                    },
                    {
                        "source": "${EVAL_KUBECONFIG}",
                        "target": "/root/.kube/config",
                    },
                ]
            },
            "agents": [{
                "env": {
                    "COMPUTE_BACKEND": "local",
                    "KUBECONFIG": "/root/.kube/config",
                    "GKE_CLUSTER": "${GKE_CLUSTER}",
                    "GKE_LOCATION": "${GKE_LOCATION}",
                    "GKE_PROJECT": "${GKE_PROJECT}",
                }
            }],
        }
        with patch.dict(os.environ, {}, clear=True):
            _RUN_MOD.drop_unused_compute_kubeconfig(config)
        self.assertEqual(len(config["environment"]["mounts"]), 1)
        self.assertEqual(config["environment"]["mounts"][0]["source"],
                         "${HOST_ADC}")
        agent_env = config["agents"][0]["env"]
        for key in ("KUBECONFIG", "GKE_CLUSTER", "GKE_LOCATION",
                    "GKE_PROJECT"):
            self.assertNotIn(key, agent_env)
        self.assertEqual(agent_env["COMPUTE_BACKEND"], "local")

    def test_drop_unused_compute_kubeconfig_preserves_other_kubeconfig_and_set_gke_vars(
            self) -> None:
        config = {
            "environment": {
                "mounts": [{
                    "source": "${CUSTOM_KUBECONFIG}",
                    "target": "/etc/custom/kubeconfig",
                }]
            },
            "agents": [{
                "env": {
                    "COMPUTE_BACKEND": "custom",
                    "KUBECONFIG": "/etc/custom/kubeconfig",
                    "GKE_CLUSTER": "${GKE_CLUSTER}",
                    "GKE_LOCATION": "us-central1",
                    "GKE_PROJECT": "${GKE_PROJECT}",
                }
            }],
        }
        with patch.dict(os.environ, {"GKE_CLUSTER": "explicit-cluster"},
                        clear=True):
            _RUN_MOD.drop_unused_compute_kubeconfig(config)
        self.assertEqual(len(config["environment"]["mounts"]), 1)
        agent_env = config["agents"][0]["env"]
        self.assertEqual(agent_env["KUBECONFIG"], "/etc/custom/kubeconfig")
        self.assertEqual(agent_env["GKE_CLUSTER"], "${GKE_CLUSTER}")
        self.assertEqual(agent_env["GKE_LOCATION"], "us-central1")
        self.assertNotIn("GKE_PROJECT", agent_env)


class TestEvalPolicyIntegration(unittest.TestCase):
    """Verify eval/run.py enforces the optional policy hook before host auth."""

    def test_main_enforces_eval_policy_before_host_auth(self) -> None:
        """main() calls check_eval_run_allowed before setup_host_auth()."""
        cfg = CONFIGS_DIR / "claude-code" / "agent-suite.yaml"
        with patch.object(_RUN_MOD, "check_dependencies"), \
                patch.object(sys, "argv", [
                    "eval/run.py", "--config", "claude-code/agent-suite",
                    "--dataset", "smoke-check"
                ]), \
                patch.object(
                    _RUN_MOD,
                    "check_eval_run_allowed",
                    side_effect=RuntimeError("blocked by policy"),
                ) as check_policy, \
                patch.object(_RUN_MOD, "setup_host_auth") as host_auth, \
                contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit) as cm:
                _RUN_MOD.main()
        self.assertNotEqual(cm.exception.code, 0)
        self.assertIn("blocked by policy", err.getvalue())
        check_policy.assert_called_once()
        self.assertEqual(check_policy.call_args.args[1], cfg)
        host_auth.assert_not_called()
