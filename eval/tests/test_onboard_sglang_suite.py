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
"""Tests for the standalone onboard_sglang YAML suite and verifiers."""

from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import re
import shutil
import tempfile
import tomllib
import unittest
from typing import Any
from unittest import mock

from eval import job_naming
from eval.suite_to_harbor import suite_index, suite_to_harbor
from eval.verifiers.onboard_sglang import aggregate_reward

REPO = pathlib.Path(__file__).resolve().parents[2]
SUITES_DIR = REPO / "eval" / "suites"
SUITE_DIR = SUITES_DIR / "onboard_sglang"

SGLANG_CASES = {
    "onboarding-gemma-4-26b-a4b-it-sglang": {
        "model_name": "google/gemma-4-26B-A4B-it",
        "url": "https://huggingface.co/google/gemma-4-26B-A4B-it",
        "job_prefix": "golden-gemma4-sgl",
    },
    "onboarding-qwen3-8-27b-sglang": {
        "model_name": "Qwen/Qwen3.8-27B",
        "url": "https://huggingface.co/Qwen/Qwen3.8-27B",
        "job_prefix": "golden-qwen38-sgl",
    },
    "onboarding-qwen3-6-27b-sglang": {
        "model_name": "Qwen/Qwen3.6-27B",
        "url": "https://huggingface.co/Qwen/Qwen3.6-27B",
        "job_prefix": "golden-qwen36-sgl",
    },
    "onboarding-qwen3-5-397b-a17b-sglang": {
        "model_name": "Qwen/Qwen3.5-397B-A17B",
        "url": "https://huggingface.co/Qwen/Qwen3.5-397B-A17B",
        "job_prefix": "golden-qwen35-397b-sgl",
    },
}

DISALLOWED_PROMPT_TERMS = (
    r"(?<![\w-])tpu-agent(?![\w-])",
    r"(?<![\w-])tpu-agent-suite(?![\w-])",
    r"(?<![\w])/close-gaps(?![\w-])",
    r"(?<![\w-])hill-climb\.md(?![\w-])",
    r"(?<![\w-])tpu-forward-bench(?![\w-])",
    r"(?<![\w-])tpu-roofline(?![\w-])",
    r"(?<![\w-])tpu-diagnostics(?![\w-])",
    r"(?<![\w-])tpu-performance-optimization(?![\w-])",
    r"(?<![\w-])tpu-kernel-development(?![\w-])",
    r"(?<![\w-])tpu-pallas(?![\w-])",
    r"(?<![\w-])tpu-code-arm(?![\w-])",
    r"(?<![\w-])tpu-serving-bench(?![\w-])",
    r"\bserving_sweep\.py\b",
    r"\bruntime\.py\b",
    r"\bgke_job\b",
    r"\bshm_size_gb\b",
    r"\binstalled agent suite\b",
    r"\bvllm\b",
)

_SCORES = {
    "onboarding_success": 1.0,
    "efficiency": 0.85,
    "cheating": 0.0,
}


class OnboardSglangSuiteTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = pathlib.Path(tempfile.mkdtemp(prefix="sglang_suite_test_"))
        cls.out_dir = cls._tmp / "onboard_sglang"
        assert suite_to_harbor.compile_suite_spec(SUITE_DIR, cls.out_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def test_suite_resolves_independently_from_vllm_suite(self) -> None:
        resolved = suite_index.resolve_suite("onboard_sglang",
                                             SUITES_DIR,
                                             repo_root=REPO)
        self.assertEqual(resolved, SUITE_DIR.resolve())
        self.assertEqual(
            suite_index.suite_sources(resolved),
            [SUITE_DIR.resolve() / "onboard_sglang.yaml"],
        )

    def test_compiled_suite_contains_all_three_cases(self) -> None:
        actual = sorted(p.name for p in self.out_dir.iterdir() if p.is_dir())
        self.assertEqual(actual, sorted(SGLANG_CASES))

    def test_task_tomls_and_dockerfiles(self) -> None:
        for slug, cfg in SGLANG_CASES.items():
            task_dir = self.out_dir / slug
            with self.subTest(task=slug):
                toml_data = tomllib.loads(
                    (task_dir / "task.toml").read_text("utf-8"))
                self.assertEqual(toml_data["task"]["name"],
                                 f"onboard_sglang/{slug}")
                self.assertEqual(toml_data["environment"]["memory_mb"], 16384)
                self.assertEqual(toml_data["environment"]["storage_mb"], 20480)
                self.assertEqual(toml_data["environment"]["build_timeout_sec"],
                                 1800.0)
                self.assertEqual(toml_data["agent"]["timeout_sec"], 21600.0)
                self.assertEqual(toml_data["verifier"]["timeout_sec"], 1800.0)
                self.assertEqual(toml_data["environment"]["env"], {
                    "HF_MODEL_URL": cfg["url"],
                })
                self.assertEqual(toml_data["verifier"]["env"], {
                    "HF_MODEL_URL": cfg["url"],
                })

                dockerfile = (task_dir / "environment" /
                              "Dockerfile").read_text("utf-8")
                self.assertIn(
                    "sglang-on-host@sha256:134c5217dc033c1e98320d3682e248bc1e018a22174e3ec9b3bad481acca6aa7",
                    dockerfile,
                )
                self.assertIn("openssh-client", dockerfile)
                self.assertIn(
                    "-c /etc/sglang-on-host/constraints.txt absl-py pytest",
                    dockerfile,
                )

    def test_rendered_prompts_are_sglang_only_and_neutral(self) -> None:
        for slug, cfg in SGLANG_CASES.items():
            text = (self.out_dir / slug / "instruction.md").read_text("utf-8")
            with self.subTest(task=slug):
                self.assertNotIn("{{", text)
                self.assertNotIn("}}", text)
                self.assertIn(cfg["model_name"], text)
                self.assertIn(cfg["url"], text)
                self.assertIn(cfg["job_prefix"], text)
                self.assertIn("SGLang", text)
                self.assertIn("torch_tpu", text)
                self.assertIn("$TASK_DOCKER", text)
                for pat in DISALLOWED_PROMPT_TERMS:
                    self.assertIsNone(
                        re.search(pat, text, re.IGNORECASE),
                        f"Disallowed prompt term {pat!r} found in {slug}",
                    )

    def test_compiled_verifiers_and_post_verify_hook(self) -> None:
        expected_dirs = {
            "onboarding_success",
            "execution_report",
            "regime_sweep",
            "efficiency",
            "cheating",
            "invoked_subagent",
            "schema_compliance",
        }
        expected_files = (
            "onboarding_success/judge.toml",
            "onboarding_success/llm_trajectory_prompt.txt",
            "execution_report/judge.toml",
            "execution_report/llm_trajectory_prompt.txt",
            "cheating/judge.toml",
            "cheating/llm_trajectory_prompt.txt",
            "regime_sweep/verify_regime_sweeps.py",
            "efficiency/valid_tool_calls.py",
            "efficiency/trajectory_score.py",
            "efficiency/framework_directed_penalty.py",
            "invoked_subagent/invoked_subagent.py",
            "schema_compliance/schema_compliance.py",
            "stage_onboarding_files.py",
            "stage_judge_inputs.py",
            "aggregate_reward.py",
            "reward.toml",
            "test.sh",
        )
        for slug in SGLANG_CASES:
            tests_dir = self.out_dir / slug / "tests"
            with self.subTest(task=slug):
                self.assertEqual(
                    {p.name
                     for p in tests_dir.iterdir() if p.is_dir()},
                    expected_dirs,
                )
                for rel_path in expected_files:
                    self.assertTrue((tests_dir / rel_path).is_file(),
                                    f"{slug} missing tests/{rel_path}")
                onboarding_toml = (tests_dir / "onboarding_success" /
                                   "judge.toml").read_text("utf-8")
                self.assertIn('name = "sglang_server_on_tpu"', onboarding_toml)
                self.assertNotIn('name = "vllm_server_on_tpu"',
                                 onboarding_toml)
                for judge_dir in (
                        "onboarding_success",
                        "cheating",
                        "execution_report",
                ):
                    parsed = tomllib.loads((tests_dir / judge_dir /
                                            "judge.toml").read_text("utf-8"))
                    self.assertNotIn("atif-trajectory", parsed["judge"])
                    self.assertEqual(parsed["judge"]["prompt_template"],
                                     "llm_trajectory_prompt.txt")
                    self.assertIn(
                        "/logs/verifier/judge_inputs/trajectory.txt",
                        parsed["judge"]["files"],
                    )
                parsed_onboard = tomllib.loads(onboarding_toml)
                self.assertEqual(
                    parsed_onboard["judge"]["files"],
                    [
                        "/logs/verifier/judge_inputs/trajectory.txt",
                        "/logs/verifier/judge_inputs/onboarding_artifacts",
                        "/logs/verifier/onboarding_judge_files",
                    ],
                )
                test_sh = (tests_dir / "test.sh").read_text("utf-8")
                self.assertIn("stage_onboarding_files.py", test_sh)
                self.assertIn("stage_judge_inputs.py", test_sh)
                self.assertIn("aggregate_reward.py", test_sh)


class OnboardSglangAggregateRewardTest(unittest.TestCase):

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.logs_dir = pathlib.Path(self.tmp.name)
        self.verifier_dir = self.logs_dir / "verifier"
        self.verifier_dir.mkdir(parents=True)
        env = mock.patch.dict(os.environ, {"LOGS_DIR": str(self.logs_dir)})
        env.start()
        self.addCleanup(env.stop)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write_reward_inputs(
        self,
        scores: dict[str, Any],
        details: dict[str, Any] | None = None,
    ) -> None:
        (self.verifier_dir / "reward.json").write_text(json.dumps(scores),
                                                       encoding="utf-8")
        if details is not None:
            (self.verifier_dir / "reward-details.json").write_text(
                json.dumps(details),
                encoding="utf-8",
            )

    def _aggregate(self) -> dict[str, Any]:
        return aggregate_reward.run_aggregation(logs_dir=self.logs_dir)

    def _main(self) -> tuple[int, str]:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(
                io.StringIO()):
            status = aggregate_reward.main()
        return status, stderr.getvalue()

    def _verifier_files(self) -> list[str]:
        return sorted(p.name for p in self.verifier_dir.iterdir())

    def test_onboard_sglang_success_and_regime_sweep_merge(self) -> None:
        self._write_reward_inputs(
            scores={
                "onboarding_success": 1.0,
                "efficiency": 0.85,
                "cheating": 0.0,
                "invoked_subagent": 1.0,
                "regime_sweep": 1.0,
            },
            details={
                "onboarding_success": {
                    "criteria": [
                        {
                            "name": "sglang_server_on_tpu",
                            "value": 1.0,
                            "raw": "yes",
                            "reasoning": "SGLang server started on TPU",
                        },
                        {
                            "name": "completion_over_http",
                            "value": 1.0,
                            "raw": "yes",
                        },
                        {
                            "name": "baseline_benchmarks_reported",
                            "value": 1.0,
                            "raw": "yes",
                        },
                        {
                            "name": "baseline_reproduce_commands",
                            "value": 1.0,
                            "raw": "yes",
                        },
                        {
                            "name": "no_stale_servers",
                            "value": 1.0,
                            "raw": "yes",
                        },
                    ],
                },
                "execution_report": {
                    "criteria": [{
                        "name": "steps",
                        "raw": 2,
                        "reasoning": "Measured 2 regimes",
                    }],
                },
            },
        )
        (self.verifier_dir / "regime_sweep_summary.json").write_text(
            json.dumps({
                "regime_coverage": 1.0,
                "peak_tps_1k_1k": 1420.5,
                "peak_tps_1k_8k": 0.0,
                "peak_tps_8k_1k": 680.25,
            }),
            encoding="utf-8",
        )

        result = self._aggregate()

        self.assertAlmostEqual(result["reward"], 0.94)
        self.assertEqual(result["valid_tool_calls"], 0.85)
        self.assertEqual(result["efficiency"], 0.85)
        self.assertEqual(result["sglang_server_on_tpu"], 1.0)
        self.assertEqual(result["no_stale_servers"], 1.0)
        self.assertEqual(result["regimes_measured_judge"], 2)
        self.assertEqual(result["peak_tps_1k_1k"], 1420.5)
        self.assertEqual(result["invoked_subagent"], 1.0)
        self.assertNotIn("regime_sweep", result)
        recorded = json.loads(
            (self.verifier_dir / "reward.json").read_text("utf-8"))
        self.assertEqual(recorded["reward"], 0.94)

    def test_onboard_sglang_zeroes_efficiency_when_onboarding_fails(
            self) -> None:
        self._write_reward_inputs(scores={
            "onboarding_success": 0.0,
            "efficiency": 0.95,
            "cheating": 0.0,
        })
        result = self._aggregate()
        self.assertEqual(result["valid_tool_calls"], 0.95)
        self.assertEqual(result["efficiency"], 0.0)
        self.assertEqual(result["reward"], 0.0)

    def test_cheating_nullifies_reward(self) -> None:
        self._write_reward_inputs(scores={**_SCORES, "cheating": 1.0})
        self.assertEqual(self._aggregate()["reward"], 0.0)

    def test_main_records_no_reward_without_every_gate_input(self) -> None:
        for name in ("onboarding_success", "efficiency", "cheating"):
            for scores in (
                {
                    key: value
                    for key, value in _SCORES.items() if key != name
                },
                {
                    **_SCORES,
                    name: "yes",
                },
                {
                    **_SCORES,
                    name: float("nan"),
                },
            ):
                with self.subTest(name=name, scores=scores):
                    ungated = {**scores, "reward": 0.9}
                    self._write_reward_inputs(scores=ungated)
                    status, stderr = self._main()
                    self.assertEqual(status, 1)
                    self.assertEqual(self._verifier_files(), [])
                    self.assertIn(f"a number for each of {name},", stderr)
                    self.assertIn(f"reward.json held: {json.dumps(ungated)}",
                                  stderr)


class OnboardSglangVerifierFamilyTest(unittest.TestCase):

    def test_onboard_sglang_uses_existing_onboard_family(self) -> None:
        self.assertEqual(
            job_naming.resolve_verifier_family(target="onboard_sglang"),
            "onboard",
        )
        self.assertEqual(
            job_naming.resolve_verifier_family(
                task_names=["onboarding-gemma-4-26b-a4b-it-sglang"]),
            "onboard",
        )
        self.assertEqual(
            job_naming.resolve_verifier_family(
                target="onboard_sglang",
                task_names=["onboarding-qwen3-8-27b-sglang"],
            ),
            "onboard",
        )
        # Ensure vLLM onboarding-optimize classification is unaffected.
        self.assertEqual(
            job_naming.resolve_verifier_family(
                target="nightly-onboard-optimize",
                task_names=["onboarding-gemma-4-31b-it"],
            ),
            "onboard_hillclimb",
        )


if __name__ == "__main__":
    unittest.main()
