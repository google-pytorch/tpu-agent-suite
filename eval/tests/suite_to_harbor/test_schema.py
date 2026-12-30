# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for evaluation suite schema definitions."""

from __future__ import annotations

import pathlib
import tempfile
import unittest
from typing import Any
from unittest import mock

import pydantic

from eval.suite_to_harbor import schema

Path = pathlib.Path


class SchemaTest(unittest.TestCase):

    def test_default_evaluation_and_environment_configs(self) -> None:
        env_cfg = schema.EnvironmentConfig()
        self.assertEqual(env_cfg.base_image, schema.DEFAULT_BASE_IMAGE)

        eval_cfg = schema.EvaluationConfig(
            cases=[schema.TestCase(name="c1", prompt="p1")])
        self.assertEqual(eval_cfg.judge_model, "gemini/gemini-4-neon")
        self.assertEqual(eval_cfg.timeout_sec, 300.0)
        self.assertEqual(eval_cfg.verifier_timeout_sec, 300.0)
        self.assertEqual(eval_cfg.pre_verify, [])
        self.assertEqual(eval_cfg.post_verify, [])
        self.assertEqual(eval_cfg.reward_aggregation, "weighted_mean")
        self.assertEqual(eval_cfg.script_verifiers, [])
        self.assertIsNone(eval_cfg.cases[0].timeout_sec)
        self.assertIsNone(eval_cfg.cases[0].verifier_timeout_sec)

    def test_extra_forbidden_on_models(self) -> None:
        cases: list[tuple[str, type[pydantic.BaseModel], dict[str, Any]]] = [
            (
                "eval_suite_extra_field",
                schema.EvalSuite,
                {
                    "evaluation": {
                        "cases": [{
                            "name": "c1",
                            "prompt": "p1"
                        }]
                    },
                    "unknown_pillar": {},
                },
            ),
            (
                "test_case_extra_field",
                schema.TestCase,
                {
                    "name": "c1",
                    "prompt": "p1",
                    "forbidden_field": 123,
                },
            ),
            (
                "case_env_override_extra_field",
                schema.CaseEnvironmentOverride,
                {
                    "memory_mb": 8192,
                    "unknown_key": True,
                },
            ),
        ]
        for label, model_cls, data in cases:
            with self.subTest(case=label):
                with self.assertRaises(pydantic.ValidationError):
                    model_cls.model_validate(data)

    def test_expectation_criterion_alias_choices(self) -> None:
        crit1 = schema.ExpectationCriterion.model_validate({
            "criterion": "Criterion 1",
            "weight": 2.0,
            "type": "binary",
        })
        self.assertEqual(crit1.criterion, "Criterion 1")
        self.assertEqual(crit1.weight, 2.0)
        crit2 = schema.ExpectationCriterion.model_validate({
            "description": "Description alias",
            "weight": 1.5,
            "type": "numeric",
        })
        self.assertEqual(crit2.criterion, "Description alias")
        self.assertEqual(crit2.weight, 1.5)
        self.assertEqual(crit2.type, "numeric")
        crit3 = schema.ExpectationCriterion.model_validate({
            "criterion": "Likert criterion",
            "type": "likert",
        })
        self.assertEqual(crit3.type, "likert")

    def test_missing_required_fields_raise_error(self) -> None:
        cases: list[tuple[str, type[pydantic.BaseModel], dict[str, Any]]] = [
            ("empty_suite", schema.EvalSuite, {}),
            ("empty_evaluation", schema.EvaluationConfig, {}),
            ("missing_prompt_case", schema.TestCase, {
                "name": "c1"
            }),
            ("whitespace_prompt_case", schema.TestCase, {
                "name": "c1",
                "prompt": "   ",
            }),
        ]
        for label, model_cls, data in cases:
            with self.subTest(case=label):
                with self.assertRaises(pydantic.ValidationError):
                    model_cls.model_validate(data)

    def test_negative_boundary_values_raise_error(self) -> None:
        cases: list[tuple[str, type[pydantic.BaseModel], dict[str, Any]]] = [
            (
                "negative_weight_expectation",
                schema.ExpectationCriterion,
                {
                    "criterion": "c",
                    "weight": -1.0,
                },
            ),
            (
                "nan_weight_script",
                schema.ScriptCheck,
                {
                    "script": "s.py",
                    "weight": float("nan"),
                },
            ),
            (
                "inf_weight_expectation",
                schema.ExpectationCriterion,
                {
                    "criterion": "c",
                    "weight": float("inf"),
                },
            ),
            (
                "negative_timeout_case",
                schema.TestCase,
                {
                    "name": "c",
                    "prompt": "p",
                    "timeout_sec": -10.0
                },
            ),
            (
                "negative_verifier_timeout_case",
                schema.TestCase,
                {
                    "name": "c",
                    "prompt": "p",
                    "verifier_timeout_sec": -5.0,
                },
            ),
            (
                "negative_eval_timeout",
                schema.EvaluationConfig,
                {
                    "timeout_sec": 0.0,
                    "cases": [{
                        "name": "c",
                        "prompt": "p"
                    }],
                },
            ),
            ("zero_cpus", schema.EnvironmentConfig, {
                "cpus": 0
            }),
            ("none_cpus", schema.EnvironmentConfig, {
                "cpus": None
            }),
            ("zero_override_memory", schema.CaseEnvironmentOverride, {
                "memory_mb": 0
            }),
        ]
        for label, model_cls, data in cases:
            with self.subTest(case=label):
                with self.assertRaises(pydantic.ValidationError):
                    model_cls.model_validate(data)

    def test_from_yaml_string(self) -> None:
        yaml_content = """
name: test_suite
environment:
  base_image: python:3.12-slim
  pip_packages:
    - pytest
  workspace_files:
    - "shared/setup.sh:setup.sh"
evaluation:
  judge_model: gemini/gemini-2.0-flash
  timeout_sec: 1200.0
  verifier_timeout_sec: 600.0
  post_verify:
    - "hooks/post_verify.py"
  cases:
    - name: test_case_1
      prompt: |-
        Solve problem line 1.
        Solve problem line 2.
      expectations:
        - "Valid JSON output"
        - criterion: "Passes logic"
          weight: 2.0
      script_verifiers:
        - "tests/check.py"
        - script: "tests/check2.py"
          args: ["--arg1"]
          weight: 1.5
    - name: test_case_2
      prompt_file: "tasks/a1/TASK.md"
      verifier_timeout_sec: 900.0
      workspace_files:
        - "tasks/a1/TASK.md:TASK.md"
        - "traces/j3:inputs/trace_a"
"""
        expected = schema.EvalSuite(
            name="test_suite",
            environment=schema.EnvironmentConfig(
                base_image="python:3.12-slim",
                pip_packages=["pytest"],
                workspace_files=["shared/setup.sh:setup.sh"],
            ),
            evaluation=schema.EvaluationConfig(
                judge_model="gemini/gemini-2.0-flash",
                timeout_sec=1200.0,
                verifier_timeout_sec=600.0,
                post_verify=["hooks/post_verify.py"],
                cases=[
                    schema.TestCase(
                        name="test_case_1",
                        prompt="Solve problem line 1.\nSolve problem line 2.",
                        expectations=[
                            "Valid JSON output",
                            schema.ExpectationCriterion(
                                criterion="Passes logic", weight=2.0),
                        ],
                        script_verifiers=[
                            "tests/check.py",
                            schema.ScriptCheck(
                                script="tests/check2.py",
                                args=["--arg1"],
                                weight=1.5,
                            ),
                        ],
                    ),
                    schema.TestCase(
                        name="test_case_2",
                        prompt_file="tasks/a1/TASK.md",
                        verifier_timeout_sec=900.0,
                        workspace_files=[
                            "tasks/a1/TASK.md:TASK.md",
                            "traces/j3:inputs/trace_a",
                        ],
                    ),
                ],
            ),
        )
        suite = schema.EvalSuite.from_yaml(yaml_content)
        self.assertEqual(suite, expected)

    def test_from_yaml_file_path_and_legacy_version(self) -> None:
        yaml_content = """
version: "1.0"
suite_name: legacy_suite
evaluation:
  cases:
    - name: case
      prompt: "prompt"
"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_path = pathlib.Path(tmp_dir)
            yaml_file = temp_path / "suite.yaml"
            yaml_file.write_text(yaml_content, encoding="utf-8")

            suite_from_path = schema.EvalSuite.from_yaml(yaml_file)
            self.assertEqual(suite_from_path.name, "legacy_suite")
            self.assertEqual(suite_from_path.version, "1.0")
            self.assertEqual(suite_from_path.evaluation.cases[0].name, "case")

    def test_file_staging_coercion(self) -> None:
        # Docker style colon shorthand
        fs1 = schema.FileStaging.coerce("artifacts/traces/j3:inputs/trace_a")
        self.assertEqual(fs1.src, "artifacts/traces/j3")
        self.assertEqual(fs1.dest, "inputs/trace_a")

        # Single string shorthand
        fs2 = schema.FileStaging.coerce("TASK.md")
        self.assertEqual(fs2.src, "TASK.md")
        self.assertEqual(fs2.dest, "TASK.md")

        # Explicit dict
        fs3 = schema.FileStaging.coerce({
            "src": "path/to/src",
            "dest": "path/to/dest"
        })
        self.assertEqual(fs3.src, "path/to/src")
        self.assertEqual(fs3.dest, "path/to/dest")

        # FileStaging instance
        fs4 = schema.FileStaging(src="a", dest="b")
        self.assertIs(schema.FileStaging.coerce(fs4), fs4)

        # Default dest
        fs5 = schema.FileStaging(src="only_src.txt")
        self.assertEqual(fs5.src, "only_src.txt")
        self.assertEqual(fs5.dest, ".")

        # GCS URI with colon destination
        fs_gcs1 = schema.FileStaging.coerce(
            "gs://xprof_oss_skills/traces/v1/j1_baseline:inputs/trace")
        self.assertEqual(fs_gcs1.src,
                         "gs://xprof_oss_skills/traces/v1/j1_baseline")
        self.assertEqual(fs_gcs1.dest, "inputs/trace")

        # GCS URI without destination
        fs_gcs2 = schema.FileStaging.coerce(
            "gs://xprof_oss_skills/traces/v1/trace.pb")
        self.assertEqual(fs_gcs2.src,
                         "gs://xprof_oss_skills/traces/v1/trace.pb")
        self.assertEqual(fs_gcs2.dest, "trace.pb")

        # Invalid type
        with self.assertRaises(TypeError):
            schema.FileStaging.coerce(123)

    def test_environment_workspace_files_and_overrides(self) -> None:
        env = schema.EnvironmentConfig(
            apt_packages=["openssh-client"],
            pip_packages=["transformers", "pytest"],
            memory_mb=8192,
            env_vars={
                "SUITE_VAR": "1",
                "SHARED": "suite"
            },
            workspace_files=[
                "common/data:data",
                "TASK.md",
                {
                    "src": "extra",
                    "dest": "extra_dest"
                },
            ],
        )
        norm = env.normalized_workspace_files()
        self.assertEqual(len(norm), 3)
        self.assertEqual(norm[0].src, "common/data")
        self.assertEqual(norm[0].dest, "data")

        # Explicit list override replaces suite packages
        override = schema.CaseEnvironmentOverride(
            pip_packages=["pytest"],
            setup_scripts=["assets/setup/init_env.py"],
            memory_mb=65536,
            env_vars={
                "SHARED": "case",
                "CASE_VAR": "2"
            },
        )
        merged = env.merged_with(override)
        self.assertEqual(merged.apt_packages, ["openssh-client"])
        self.assertEqual(merged.pip_packages, ["pytest"])
        self.assertEqual(
            merged.setup_scripts,
            ["assets/setup/init_env.py"],
        )
        self.assertEqual(merged.memory_mb, 65536)
        self.assertEqual(
            merged.env_vars,
            {
                "SUITE_VAR": "1",
                "SHARED": "case",
                "CASE_VAR": "2"
            },
        )
        self.assertIs(env.merged_with(None), env)

        # Test None coercion
        env_none = schema.EnvironmentConfig.model_validate(
            {"workspace_files": None})
        self.assertEqual(env_none.workspace_files, [])

        # Blank items in package/script lists are stripped and dropped
        env_blanks = schema.EnvironmentConfig(
            apt_packages=[" curl ", "", "   "],
            pip_packages=["pytest", " "],
            setup_scripts=[" ", "setup.sh"],
        )
        self.assertEqual(env_blanks.apt_packages, ["curl"])
        self.assertEqual(env_blanks.pip_packages, ["pytest"])
        self.assertEqual(env_blanks.setup_scripts, ["setup.sh"])

        override_blanks = schema.CaseEnvironmentOverride(
            apt_packages=["", "  "],
            pip_packages=["numpy", " "],
        )
        self.assertEqual(override_blanks.apt_packages, [])
        self.assertEqual(override_blanks.pip_packages, ["numpy"])

        for bad_kwargs in (
            {
                "base_image": "  "
            },
            {
                "workdir": ""
            },
        ):
            with self.assertRaises(pydantic.ValidationError):
                schema.EnvironmentConfig(**bad_kwargs)
            with self.assertRaises(pydantic.ValidationError):
                schema.CaseEnvironmentOverride(**bad_kwargs)

    def test_case_resolve_prompt_and_prompt_vars(self) -> None:
        # Resolve prompt from prompt string
        tc = schema.TestCase(name="tc", prompt="hello-world")
        self.assertEqual(tc.resolve_prompt(), "hello-world")

        # Prompt vars with embedded JSON, shell ${VAR}, single-brace {token}, and unmatched {{token}}
        tc_vars = schema.TestCase(
            name="tc_vars",
            prompt=
            ("Deploy {{service_name}} ({{ endpoint_url }}) with prefix {{job_prefix}}.\n"
             "Shell: ${HOSTNAME}\n"
             'JSON: {"config": "Baseline", "tps": 100}\n'
             "Single: {run_id}\n"
             "Unmatched: {{literal_token}}"),
            prompt_vars={
                "service_name": "demo-service",
                "endpoint_url": "https://example.com/demo",
                "job_prefix": "test-job-",
            },
        )
        rendered = tc_vars.resolve_prompt()
        self.assertIn(
            "Deploy demo-service (https://example.com/demo) with prefix test-job-.",
            rendered,
        )
        self.assertIn("Shell: ${HOSTNAME}", rendered)
        self.assertIn('JSON: {"config": "Baseline", "tps": 100}', rendered)
        self.assertIn("Single: {run_id}", rendered)
        self.assertIn("Unmatched: {{literal_token}}", rendered)

        with tempfile.TemporaryDirectory() as tmp_dir:
            suite_dir = Path(tmp_dir)
            task_md = suite_dir / "tasks" / "TASK.md"
            task_md.parent.mkdir(parents=True, exist_ok=True)
            task_md.write_text("# Task: {{target}}\nDo this step.",
                               encoding="utf-8")

            # Resolve relative to source_root
            tc_file = schema.TestCase(
                name="tc_file",
                prompt_file="tasks/TASK.md",
                prompt_vars={"target": "example-target"},
            )
            self.assertEqual(
                tc_file.resolve_prompt(source_root=suite_dir),
                "# Task: example-target\nDo this step.",
            )

            tc_repo_root = schema.TestCase(
                name="tc_repo_root",
                prompt_file="//tasks/TASK.md",
                prompt_vars={"target": "example-target"},
            )
            with mock.patch.object(schema,
                                   "find_repo_root",
                                   return_value=suite_dir):
                self.assertEqual(tc_repo_root.resolve_prompt(),
                                 "# Task: example-target\nDo this step.")

            # Nonexistent prompt_file raises FileNotFoundError
            tc_nonexistent = schema.TestCase(name="tc_bad",
                                             prompt_file="missing/TASK.md")
            with self.assertRaises(FileNotFoundError):
                tc_nonexistent.resolve_prompt(source_root=suite_dir)

    def test_prompt_vars_key_unused_by_prompt_raises(self) -> None:
        tc = schema.TestCase(
            name="tc",
            prompt="Deploy {{service_name}}.",
            prompt_vars={
                "service_name": "demo-service",
                "endpoint_url": "https://example.com/demo",
            },
        )
        with self.assertRaisesRegex(ValueError, "endpoint_url"):
            tc.resolve_prompt()

    def test_prompt_vars_default_fallback(self) -> None:
        template = ("Benchmark {{model_name}} on {{ regime :-8k/1k }} "
                    "(ISL={{isl:-8192}}, OSL={{osl:-1024}}){{suffix:-}} "
                    "and keep {{literal_token}}.")

        tc_defaults = schema.TestCase(
            name="tc_defaults",
            prompt=template,
            prompt_vars={"model_name": "Demo/Model"},
        )
        self.assertEqual(
            tc_defaults.resolve_prompt(),
            "Benchmark Demo/Model on 8k/1k (ISL=8192, OSL=1024) "
            "and keep {{literal_token}}.",
        )

        tc_override = schema.TestCase(
            name="tc_override",
            prompt=template,
            prompt_vars={
                "model_name": "Demo/Model",
                "regime": "33k/2.5k",
                "isl": "33200",
                "osl": "2500",
                "suffix": "!",
            },
        )
        self.assertEqual(
            tc_override.resolve_prompt(),
            "Benchmark Demo/Model on 33k/2.5k (ISL=33200, OSL=2500)! "
            "and keep {{literal_token}}.",
        )

        tc_empty_vars = schema.TestCase(
            name="tc_empty_vars",
            prompt="Run {{regime:-8k/1k}} with {{literal_token}}.",
        )
        self.assertEqual(
            tc_empty_vars.resolve_prompt(),
            "Run 8k/1k with {{literal_token}}.",
        )

        tc_unused = schema.TestCase(
            name="tc_unused",
            prompt="Run {{regime:-8k/1k}}.",
            prompt_vars={"extra_key": "value"},
        )
        with self.assertRaisesRegex(ValueError, "extra_key"):
            tc_unused.resolve_prompt()

    def test_case_workspace_and_test_files(self) -> None:
        tc = schema.TestCase(
            name="tc",
            prompt="do task",
            workspace_files=["tasks/a1/TASK.md:TASK.md"],
            test_files=[
                "configs/schema.json:schema.json",
                "configs/key.json:key.json",
            ],
        )
        self.assertEqual(len(tc.normalized_workspace_files()), 1)
        self.assertEqual(len(tc.normalized_verifier_files()), 2)

        # Test None coercion
        tc_none = schema.TestCase.model_validate({
            "name": "tc",
            "prompt": "p",
            "workspace_files": None,
            "test_files": None,
        })
        self.assertEqual(tc_none.workspace_files, [])
        self.assertEqual(tc_none.verifier_files, [])

    def test_script_check_verifier_params(self) -> None:
        sc_default = schema.ScriptCheck(script="tests/check.py")
        self.assertEqual(sc_default.verifier_params, {})

        sc_custom = schema.ScriptCheck(
            script="tests/check.py",
            verifier_params={
                "target_agent": "test",
                "retries": 3
            },
        )
        self.assertEqual(
            sc_custom.verifier_params,
            {
                "target_agent": "test",
                "retries": 3
            },
        )

        sc_coerced = schema.ScriptCheck.coerce({
            "script": "tests/check.py",
            "verifier_params": None,
        })
        self.assertEqual(sc_coerced.verifier_params, {})

    def test_verifiers_alias_and_script_key(self) -> None:
        suite = schema.EvalSuite.from_yaml("""
name: unified_verifiers
evaluation:
  verifiers:
    - script: verifiers/shared.py
      name: shared_check
  cases:
    - name: c1
      prompt: Run preflight
      verifiers:
        - "assets/checks/preflight.py"
        - name: expectations
          script: assets/expectations/rubric.toml
""")
        self.assertEqual(len(suite.evaluation.script_verifiers), 1)
        eval_v = suite.evaluation.normalized_script_verifiers()[0]
        self.assertEqual(eval_v.script, "verifiers/shared.py")
        self.assertEqual(eval_v.name, "shared_check")

        case_vs = suite.evaluation.cases[0].normalized_script_verifiers()
        self.assertEqual(len(case_vs), 2)
        self.assertEqual(case_vs[0].script, "assets/checks/preflight.py")
        self.assertIsNone(case_vs[0].name)
        self.assertEqual(case_vs[1].script, "assets/expectations/rubric.toml")
        self.assertEqual(case_vs[1].name, "expectations")

    def test_files_deps_and_verifier_files_aliases(self) -> None:
        suite = schema.EvalSuite.from_yaml("""
name: modern_suite
evaluation:
  verifier_files:
    - "assets/shared_schema.json:schema.json"
  verifiers:
    - name: checks
      files:
        - "verifiers/check_a.py"
        - "verifiers/check_b.py"
      deps:
        - "verifiers/common.py"
  cases:
    - name: c1
      prompt: Run check
      verifier_files:
        - "assets/answer.json:answer.json"
""")
        self.assertEqual(
            [vf.src for vf in suite.evaluation.normalized_verifier_files()],
            ["assets/shared_schema.json"],
        )
        eval_v = suite.evaluation.normalized_script_verifiers()[0]
        self.assertEqual(
            eval_v.scripts,
            ["verifiers/check_a.py", "verifiers/check_b.py"],
        )
        self.assertEqual(eval_v.deps, ["verifiers/common.py"])
        case = suite.evaluation.cases[0]
        self.assertEqual(
            [vf.src for vf in case.normalized_verifier_files()],
            ["assets/answer.json"],
        )

    def test_reward_aggregation_enforces_known_values(self) -> None:
        for valid in (
                "weighted_mean",
                "weighted-mean",
                "weighted_sum",
                "weighted-sum",
                "all_pass",
                "all-pass",
                "any_pass",
                "any-pass",
        ):
            tc = schema.TestCase(
                name="c",
                prompt="p",
                reward_aggregation=valid,
            )
            self.assertEqual(tc.reward_aggregation, valid)

        with self.assertRaises(pydantic.ValidationError):
            schema.TestCase(
                name="c",
                prompt="p",
                reward_aggregation="unknown_strategy",  # type: ignore[arg-type]
            )

        with self.assertRaises(pydantic.ValidationError):
            schema.EvaluationConfig(
                reward_aggregation="unknown_strategy",  # type: ignore[arg-type]
                cases=[schema.TestCase(name="c", prompt="p")],
            )

    def test_environment_dockerfile_rejects_conflicting_fields(self) -> None:
        for bad_kwargs in (
            {
                "dockerfile": "   "
            },
            {
                "dockerfile": "assets/Dockerfile.custom",
                "base_image": "example.invalid/org/img:v1",
            },
            {
                "dockerfile": "assets/Dockerfile.custom",
                "pip_packages": ["sample-pkg"],
            },
            {
                "dockerfile": "assets/Dockerfile.custom",
                "setup_scripts": ["assets/setup.sh"],
            },
        ):
            with self.subTest(model="EnvironmentConfig", kwargs=bad_kwargs):
                with self.assertRaises(pydantic.ValidationError):
                    schema.EnvironmentConfig(**bad_kwargs)
            with self.subTest(model="CaseEnvironmentOverride",
                              kwargs=bad_kwargs):
                with self.assertRaises(pydantic.ValidationError):
                    schema.CaseEnvironmentOverride(**bad_kwargs)

    def test_environment_dockerfile_allows_workdir_and_preserves_dockerfile_on_override(
            self) -> None:
        suite_env = schema.EnvironmentConfig(
            dockerfile="assets/Dockerfile.suite",
            workdir="/app",
        )
        self.assertEqual(suite_env.dockerfile, "assets/Dockerfile.suite")
        self.assertEqual(suite_env.workdir, "/app")

        case_override = schema.CaseEnvironmentOverride(
            dockerfile="assets/Dockerfile.case",
            workdir="/opt/work",
        )
        self.assertEqual(case_override.dockerfile, "assets/Dockerfile.case")
        self.assertEqual(case_override.workdir, "/opt/work")

        overridden = suite_env.merged_with(
            schema.CaseEnvironmentOverride(workdir="/custom"))
        self.assertEqual(overridden.dockerfile, "assets/Dockerfile.suite")
        self.assertEqual(overridden.workdir, "/custom")

        inherited = suite_env.merged_with(
            schema.CaseEnvironmentOverride(memory_mb=8192))
        self.assertEqual(inherited.dockerfile, "assets/Dockerfile.suite")
        self.assertEqual(inherited.workdir, "/app")

    def test_environment_merged_with_case_dockerfile_overrides_suite_builder(
            self) -> None:
        suite_env = schema.EnvironmentConfig(
            base_image="example.invalid/org/img:v1",
            pip_packages=["sample-pkg"],
            setup_scripts=["assets/setup.sh"],
            memory_mb=16384,
            env_vars={"SUITE_VAR": "1"},
        )
        merged = suite_env.merged_with(
            schema.CaseEnvironmentOverride(
                dockerfile="assets/Dockerfile.custom",
                env_vars={"CASE_VAR": "2"},
            ))
        self.assertEqual(merged.dockerfile, "assets/Dockerfile.custom")
        self.assertEqual(merged.pip_packages, [])
        self.assertEqual(merged.setup_scripts, [])
        self.assertEqual(merged.memory_mb, 16384)
        self.assertEqual(merged.env_vars, {"SUITE_VAR": "1", "CASE_VAR": "2"})

    def test_environment_merged_with_suite_dockerfile_preserved_or_replaced(
            self) -> None:
        suite_env = schema.EnvironmentConfig(
            dockerfile="assets/Dockerfile.suite",
            memory_mb=8192,
        )
        kept = suite_env.merged_with(
            schema.CaseEnvironmentOverride(env_vars={"CASE_VAR": "1"}))
        self.assertEqual(kept.dockerfile, "assets/Dockerfile.suite")
        self.assertEqual(kept.memory_mb, 8192)

        replaced = suite_env.merged_with(
            schema.CaseEnvironmentOverride(
                base_image="example.invalid/org/img:v2"))
        self.assertIsNone(replaced.dockerfile)
        self.assertEqual(replaced.base_image, "example.invalid/org/img:v2")

    def test_environment_merged_with_empty_lists_clears_suite_lists(
            self) -> None:
        suite_env = schema.EnvironmentConfig(
            base_image="example.invalid/org/img:v1",
            apt_packages=["sample-apt"],
            pip_packages=["sample-pkg"],
            setup_scripts=["assets/setup.sh"],
            cpus=4,
            memory_mb=8192,
            workdir="/app",
        )
        merged = suite_env.merged_with(
            schema.CaseEnvironmentOverride(
                apt_packages=[],
                pip_packages=[],
                setup_scripts=[],
            ))
        self.assertEqual(merged.apt_packages, [])
        self.assertEqual(merged.pip_packages, [])
        self.assertEqual(merged.setup_scripts, [])
        self.assertEqual(merged.base_image, "example.invalid/org/img:v1")
        self.assertEqual(merged.cpus, 4)
        self.assertEqual(merged.memory_mb, 8192)
        self.assertEqual(merged.workdir, "/app")

    def test_metadata_accepted_on_eval_and_case(self) -> None:
        suite = schema.EvalSuite.from_yaml("""
name: meta_suite
evaluation:
  metadata:
    verifier_family: onboard
    offline_gradable: false
  cases:
    - name: override_case
      prompt: "Run checks"
      metadata:
        verifier_family: xprof
        offline_gradable: true
    - name: inherit_case
      prompt: "Run inherited checks"
""")
        self.assertEqual(suite.evaluation.metadata, {
            "verifier_family": "onboard",
            "offline_gradable": False,
        })
        c0, c1 = suite.evaluation.cases
        self.assertEqual(c0.metadata, {
            "verifier_family": "xprof",
            "offline_gradable": True,
        })
        self.assertIsNone(c1.metadata)
        self.assertEqual(
            schema.merge_metadata(
                {"category": "meta_suite"},
                suite.evaluation.metadata,
                c0.metadata,
            ),
            {
                "category": "meta_suite",
                "verifier_family": "xprof",
                "offline_gradable": True,
            },
        )
        self.assertEqual(
            schema.merge_metadata(
                {"category": "meta_suite"},
                suite.evaluation.metadata,
                c1.metadata,
            ),
            {
                "category": "meta_suite",
                "verifier_family": "onboard",
                "offline_gradable": False,
            },
        )

    def test_top_level_regrade_and_root_metadata_rejected_by_strict_schema(
            self) -> None:
        with self.assertRaises(pydantic.ValidationError):
            schema.EvalSuite.from_yaml("""
name: s
metadata:
  verifier_family: default
evaluation:
  cases:
    - name: c
      prompt: "p"
""")

        for field_line in (
                "verifier_family: onboard",
                "offline_gradable: true",
                "verifier_version: v1",
        ):
            for yaml_text in (
                    f"""
name: s
{field_line}
evaluation:
  cases:
    - name: c
      prompt: "p"
""",
                    f"""
name: s
evaluation:
  {field_line}
  cases:
    - name: c
      prompt: "p"
""",
                    f"""
name: s
evaluation:
  cases:
    - name: c
      prompt: "p"
      {field_line}
""",
            ):
                with self.subTest(field_line=field_line), self.assertRaises(
                        pydantic.ValidationError):
                    schema.EvalSuite.from_yaml(yaml_text)


# GLM-5.2, the first worked example of a KB blackout.
_GLM_SPEC = {
    "mode": "new_version",
    "family": "glm",
    "model_id": "zai-org/GLM-5.2-FP8",
    "tpu_gen": "tpu7x",
    "engine": "vllm-torchtpu",
}


class KbBlackoutSpecTest(unittest.TestCase):

    def test_glm_example_round_trips_on_a_case(self) -> None:
        case = schema.TestCase(name="c", prompt="p", kb_blackout=_GLM_SPEC)
        assert case.kb_blackout is not None
        self.assertEqual(case.kb_blackout.canonical(), {
            **_GLM_SPEC, "siblings": "drop"
        })

    def test_siblings_default_is_canonical(self) -> None:
        # Spelled out or not, the default is one spec: one job, one copy.
        self.assertEqual(
            schema.KbBlackoutSpec.model_validate(_GLM_SPEC).canonical(),
            schema.KbBlackoutSpec.model_validate({
                **_GLM_SPEC, "siblings":
                "drop"
            }).canonical())
        self.assertEqual(
            "drop",
            schema.KbBlackoutSpec.model_validate({
                **_GLM_SPEC, "siblings": None
            }).siblings)

    def test_a_case_without_a_spec_has_none(self) -> None:
        self.assertIsNone(schema.TestCase(name="c", prompt="p").kb_blackout)

    def test_mode_none_needs_no_family(self) -> None:
        spec = schema.KbBlackoutSpec(mode="none")
        self.assertEqual(spec.canonical(), {
            "mode": "none",
            "siblings": "drop"
        })

    def test_invalid_specs_are_refused(self) -> None:
        for bad in (
            {
                "family": "glm"
            },  # no mode
            {
                "mode": "new_version"
            },  # no family
            {
                "mode": "new_family",
                "family": "  "
            },
            {
                "mode": "sideways",
                "family": "glm"
            },
            {
                **_GLM_SPEC, "siblings": "maybe"
            },
            {
                **_GLM_SPEC, "unknown": 1
            },
                # The planner's (kb_scope.load_spec) per-mode requirements.
            {
                "mode": "new_version",
                "family": "glm"
            },  # no model_id
            {
                **_GLM_SPEC, "mode": "new_tpu",
                "tpu_gen": None
            },
            {
                "mode": "new_workload",
                "family": "glm",
                "model_id": "zai-org/GLM-5.2-FP8"
            },  # neither workload nor engine
            {
                **_GLM_SPEC, "mode": "incremental"
            },  # no start_from
            {
                **_GLM_SPEC, "cutoff_date": "Sept 2026"
            },
            {
                **_GLM_SPEC, "cutoff_date": "2026-02-30"
            },
        ):
            with self.subTest(spec=bad), self.assertRaises(
                    pydantic.ValidationError):
                schema.KbBlackoutSpec.model_validate(bad)

    def test_mode_specific_fields(self) -> None:
        schema.KbBlackoutSpec.model_validate({**_GLM_SPEC, "siblings": "keep"})
        schema.KbBlackoutSpec.model_validate({
            **_GLM_SPEC, "mode": "incremental",
            "start_from": "glm-5-2-tpu7x"
        })
        schema.KbBlackoutSpec.model_validate({
            "mode": "new_family",
            "family": "glm"
        })
        schema.KbBlackoutSpec.model_validate({
            "mode": "new_workload",
            "family": "glm",
            "model_id": "zai-org/GLM-5.2-FP8",
            "workload": "8k/1k"
        })
        # As load_spec, keys another mode uses are accepted, not refused.
        schema.KbBlackoutSpec.model_validate({
            **_GLM_SPEC, "mode": "new_tpu",
            "start_from": "glm-5-2-tpu7x"
        })

    def test_cutoff_date(self) -> None:
        import datetime

        for raw, want in (("2026-09-01", "2026-09-01"), ("2026-11-24/25",
                                                         "2026-11-24"),
                          (datetime.date(2026, 9, 1), "2026-09-01")):
            with self.subTest(raw=raw):
                spec = schema.KbBlackoutSpec.model_validate({
                    **_GLM_SPEC, "cutoff_date":
                    raw
                })
                self.assertEqual(want, spec.cutoff_date)

    def test_no_suite_level_default(self) -> None:
        with self.assertRaises(pydantic.ValidationError):
            schema.EvalSuite.from_yaml("""
name: s
evaluation:
  kb_blackout: {mode: new_family, family: glm}
  cases:
    - name: c
      prompt: "p"
""")

    def test_metadata_cannot_carry_the_spec(self) -> None:
        with self.assertRaisesRegex(pydantic.ValidationError, "kb_blackout"):
            schema.TestCase(name="c",
                            prompt="p",
                            metadata={"kb_blackout": _GLM_SPEC})

    def test_evaluation_metadata_cannot_carry_the_spec(self) -> None:
        with self.assertRaisesRegex(pydantic.ValidationError, "kb_blackout"):
            schema.EvalSuite.from_yaml("""
name: s
evaluation:
  metadata:
    kb_blackout: {mode: new_family, family: glm}
  cases:
    - name: c
      prompt: "p"
""")

    def test_spec_reaches_task_toml_metadata(self) -> None:
        import tomllib

        from eval.suite_to_harbor import template_generators

        for spec, expected in ((_GLM_SPEC, {
                **_GLM_SPEC, "siblings": "drop"
        }), (None, None)):
            case = schema.TestCase(name="c", prompt="p", kb_blackout=spec)
            doc = tomllib.loads(
                template_generators.generate_task_toml(
                    case, "s", schema.EnvironmentConfig()))
            with self.subTest(spec=spec):
                self.assertEqual(doc["metadata"].get("kb_blackout"), expected)


class MinScoreSchemaTest(unittest.TestCase):

    def test_min_score_defaults_to_none_and_accepts_non_negative_float(
            self) -> None:
        eval_cfg = schema.EvaluationConfig(
            cases=[schema.TestCase(name="c", prompt="p")])
        self.assertIsNone(eval_cfg.min_score)
        self.assertIsNone(eval_cfg.cases[0].min_score)

        suite = schema.EvalSuite.from_yaml("""
name: s
evaluation:
  min_score: 0.01
  cases:
    - name: c1
      prompt: "p1"
    - name: c2
      prompt: "p2"
      min_score: 0.0
""")
        self.assertEqual(suite.evaluation.min_score, 0.01)
        self.assertIsNone(suite.evaluation.cases[0].min_score)
        self.assertEqual(suite.evaluation.cases[1].min_score, 0.0)

    def test_min_score_rejects_negative_bool_or_metadata_key(self) -> None:
        with self.assertRaises(pydantic.ValidationError):
            schema.EvaluationConfig(
                min_score=-0.1,
                cases=[schema.TestCase(name="c", prompt="p")],
            )
        with self.assertRaises(pydantic.ValidationError):
            schema.TestCase(name="c", prompt="p", min_score=-1.0)
        for bad_bool in (True, False):
            with self.subTest(bad_bool=bad_bool):
                with self.assertRaises(pydantic.ValidationError):
                    schema.TestCase(name="c", prompt="p", min_score=bad_bool)
                with self.assertRaises(pydantic.ValidationError):
                    schema.EvaluationConfig(
                        min_score=bad_bool,
                        cases=[schema.TestCase(name="c", prompt="p")],
                    )
        with self.assertRaises(pydantic.ValidationError):
            schema.EvalSuite.from_yaml("""
name: s
evaluation:
  min_score: true
  cases:
    - name: c
      prompt: "p"
      min_score: false
""")
        with self.assertRaisesRegex(pydantic.ValidationError, "min_score"):
            schema.TestCase(name="c", prompt="p", metadata={"min_score": 0.5})
        with self.assertRaisesRegex(pydantic.ValidationError, "min_score"):
            schema.EvalSuite.from_yaml("""
name: s
evaluation:
  metadata:
    min_score: 0.5
  cases:
    - name: c
      prompt: "p"
""")

    def test_min_score_reaches_task_toml_metadata(self) -> None:
        import tomllib

        from eval.suite_to_harbor import template_generators

        eval_cfg = schema.EvaluationConfig(
            min_score=0.01,
            cases=[
                schema.TestCase(name="c1", prompt="p1"),
                schema.TestCase(name="c2", prompt="p2", min_score=0.25),
            ],
        )
        doc1 = tomllib.loads(
            template_generators.generate_task_toml(eval_cfg.cases[0], "s",
                                                   schema.EnvironmentConfig(),
                                                   eval_cfg))
        self.assertEqual(doc1["metadata"].get("min_score"), 0.01)

        doc2 = tomllib.loads(
            template_generators.generate_task_toml(eval_cfg.cases[1], "s",
                                                   schema.EnvironmentConfig(),
                                                   eval_cfg))
        self.assertEqual(doc2["metadata"].get("min_score"), 0.25)

        doc_default = tomllib.loads(
            template_generators.generate_task_toml(
                schema.TestCase(name="c3", prompt="p3"),
                "s",
                schema.EnvironmentConfig(),
            ))
        self.assertNotIn("min_score", doc_default["metadata"])


class AgentNetworkModeSchemaTest(unittest.TestCase):

    def test_agent_network_mode_defaults_to_none_and_accepts_valid_values(
            self) -> None:
        eval_cfg = schema.EvaluationConfig(
            cases=[schema.TestCase(name="c", prompt="p")])
        self.assertIsNone(eval_cfg.agent_network_mode)
        self.assertIsNone(eval_cfg.cases[0].agent_network_mode)

        suite = schema.EvalSuite.from_yaml("""
name: sample_suite
evaluation:
  agent_network_mode: no-network
  cases:
    - name: case_inherit
      prompt: "Run task."
    - name: case_override
      prompt: "Run online task."
      agent_network_mode: public
""")
        self.assertEqual(suite.evaluation.agent_network_mode, "no-network")
        self.assertIsNone(suite.evaluation.cases[0].agent_network_mode)
        self.assertEqual(suite.evaluation.cases[1].agent_network_mode,
                         "public")

    def test_agent_network_mode_rejects_invalid_values(self) -> None:
        with self.assertRaises(pydantic.ValidationError):
            schema.EvaluationConfig(
                agent_network_mode="offline",
                cases=[schema.TestCase(name="c", prompt="p")],
            )
        with self.assertRaises(pydantic.ValidationError):
            schema.TestCase(name="c", prompt="p", agent_network_mode="offline")


if __name__ == "__main__":
    unittest.main()
