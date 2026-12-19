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
"""Unit tests for nested Phase 1 onboarding judge file staging."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from eval.verifiers.common import stage_onboarding_files as stager


def _write(path: Path, content: str = "{}") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


class StageOnboardingFilesTest(unittest.TestCase):

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.artifacts = self.root / "artifacts"
        self.out = self.root / "verifier" / "onboarding_judge_files"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_flattens_nested_phase1_files_and_excludes_noise(self) -> None:
        # Included nested Phase 1 files across all 3 source roots.
        _write(self.artifacts / "onboarding" / "config" / "launch_vllm_v3.sh",
               "#!/bin/bash\n")
        _write(self.artifacts / "onboarding" / "config" / "serve-vllm.sh",
               "#!/bin/bash\n")
        _write(self.artifacts / "onboarding" / "config" / "serve.sh",
               "#!/bin/bash\n")
        _write(self.artifacts / "onboarding" / "serving_config" /
               "deployments_v5.json")
        _write(self.artifacts / "onboarding" / "raw_benchmarks" /
               "summary.json")
        _write(self.artifacts / "tpu-model-onboarding" / "inference" /
               "bench_request.json")
        _write(self.artifacts / "tpu-model-onboarding" / "inference" /
               "verification.json")
        _write(
            self.artifacts / "tpu-serving-bench" / "onboard-bench-1" /
            "baseline" / "launch-vllm.sh", "#!/bin/bash\n")
        _write(self.artifacts / "tpu-serving-bench" / "agent-onboard-bench-3" /
               "serving_bench_request.json")
        _write(self.artifacts / "tpu-serving-bench" / "onboard-bench-r1" /
               "serving_bench_request.json")
        _write(self.artifacts / "tpu-serving-bench" /
               "onboard-deepseek-r1-bench" / "serving_bench_request.json")
        _write(self.artifacts / "tpu-serving-bench" /
               "golden-gemma4-26b-436165d-bench-1k1k" /
               "serving_bench_request.json")
        _write(self.artifacts / "tpu-serving-bench" / "onboarding-1k1k" /
               "serving_bench_request.json")
        _write(self.artifacts / "tpu-serving-bench" / "phase-1-bench" /
               "serving_bench_request.json")
        _write(self.artifacts / "tpu-serving-bench" / "baseline" /
               "serving_bench_request.json")
        _write(self.artifacts / "tpu-serving-bench" / "baseline-bench-1" /
               "serving_bench_request.json")

        # Excluded: depth-1, depth > 2 nested dirs, non-Phase-1 bench labels,
        # hillclimb root, noisy subdirs, disallowed types, empty, oversized, symlinks.
        _write(self.artifacts / "onboarding" / "REPORT.md", "# flat\n")
        _write(self.artifacts / "onboarding" / "config" / "server.sh",
               "#!/bin/bash\n")
        _write(self.artifacts / "hillclimb" / "sub" / "REPORT.md", "# hc\n")
        _write(self.artifacts / "tpu-serving-bench" / "onboard-bench-1" /
               "baseline" / "sweep" / "summary.json")
        for label in ("hillclimb-round-2", "hc-baseline", "agent-hc-r1-s1-fp8",
                      "base-capture-r1", "exp1-fp8kv-c1024", "final-win-serve",
                      "serving-r1-baseline-accuracy", "accuracy-bf16-baseline",
                      "agent-eval-baseline", "e2e", "golden-r1-accuracy",
                      "golden-r1-s1", "golden-serving-r1", "baseline-r1",
                      "golden-opt-1", "golden-profile", "onboard-hc-1"):
            _write(self.artifacts / "tpu-serving-bench" / label /
                   "serving_bench_request.json")
        _write(self.artifacts / "onboarding" / "logs" / "summary.json")
        _write(self.artifacts / "onboarding" / "config" / "trace.xplane.pb",
               "bin")
        _write(self.artifacts / "onboarding" / "config" / "summary.json", "")
        _write(self.artifacts / "onboarding" / "config" / "REPORT.md",
               "x" * (stager.MAX_FILE_BYTES + 1))
        outside = _write(self.root / "secret.json", '{"secret": true}')
        (self.artifacts / "onboarding" / "config" /
         "serving_bench_request.json").symlink_to(outside)
        outside_dir = self.root / "outside_dir"
        _write(outside_dir / "summary.json", '{"secret": true}')
        (self.artifacts / "onboarding" / "linked_dir").symlink_to(outside_dir)

        staged = stager.stage_onboarding_files(self.artifacts, self.out)
        self.assertEqual(
            {p.name
             for p in staged},
            {
                "onboarding__config__launch_vllm_v3.sh",
                "onboarding__config__serve-vllm.sh",
                "onboarding__config__serve.sh",
                "onboarding__serving_config__deployments_v5.json",
                "onboarding__raw_benchmarks__summary.json",
                "tpu-model-onboarding__inference__bench_request.json",
                "tpu-model-onboarding__inference__verification.json",
                "tpu-serving-bench__onboard-bench-1__baseline__launch-vllm.sh",
                "tpu-serving-bench__agent-onboard-bench-3__serving_bench_request.json",
                "tpu-serving-bench__onboard-bench-r1__serving_bench_request.json",
                "tpu-serving-bench__onboard-deepseek-r1-bench__serving_bench_request.json",
                "tpu-serving-bench__golden-gemma4-26b-436165d-bench-1k1k__serving_bench_request.json",
                "tpu-serving-bench__onboarding-1k1k__serving_bench_request.json",
                "tpu-serving-bench__phase-1-bench__serving_bench_request.json",
                "tpu-serving-bench__baseline__serving_bench_request.json",
                "tpu-serving-bench__baseline-bench-1__serving_bench_request.json",
            },
        )
        omitted = (self.out /
                   stager.OMITTED_MANIFEST_NAME).read_text(encoding="utf-8")
        self.assertEqual(len(omitted.splitlines()), 5)
        for needle in (
                "onboarding/config/summary.json: skipped (empty file)",
            (f"onboarding/config/REPORT.md: skipped "
             f"({stager.MAX_FILE_BYTES + 1} bytes > "
             f"{stager.MAX_FILE_BYTES} byte per-file limit)"),
                "onboarding/config/serving_bench_request.json: skipped (symlink)",
                "onboarding/linked_dir: skipped (symlink directory)",
        ):
            self.assertIn(needle, omitted)

    def test_collisions_budget_priority_stale_cleanup_and_cli(self) -> None:
        _write(self.out / "stale.json", "{}")
        _write(self.artifacts / "onboarding" / "a__b" / "summary.json", "1234")
        _write(self.artifacts / "onboarding" / "a" / "b" / "summary.json",
               "5678")
        _write(self.artifacts / "onboarding" / "m" / "summary.json", "9999")
        # Replay/launch/report files take priority over earlier-by-path summary.json under budget.
        _write(self.artifacts / "onboarding" / "zz" / "REPORT.md", "abcd")

        staged = stager.stage_onboarding_files(self.artifacts,
                                               self.out,
                                               max_file_bytes=20,
                                               max_total_bytes=12)
        self.assertFalse((self.out / "stale.json").exists())
        self.assertEqual({p.read_text(encoding="utf-8")
                          for p in staged}, {"abcd", "1234", "5678"})
        omitted = (self.out /
                   stager.OMITTED_MANIFEST_NAME).read_text(encoding="utf-8")
        self.assertIn(
            "onboarding/m/summary.json: skipped (4 bytes; would exceed 12 byte total budget)",
            omitted)

        logs_dir = self.root / "cli_logs"
        _write(logs_dir / "artifacts" / "tpu-serving-bench" /
               "onboard-bench-1" / "serving_bench_request.json")
        cli_out = logs_dir / "verifier" / "onboarding_judge_files"
        cli_out.parent.mkdir(parents=True, exist_ok=True)
        cli_out.symlink_to(self.root / "dangling_target")
        with mock.patch.dict(os.environ, {"LOGS_DIR": str(logs_dir)}):
            self.assertEqual(stager.main(), 0)
        self.assertFalse(cli_out.is_symlink())
        self.assertFalse((self.root / "dangling_target").exists())
        self.assertTrue(
            (cli_out /
             "tpu-serving-bench__onboard-bench-1__serving_bench_request.json"
             ).is_file())
        self.assertFalse((cli_out / stager.OMITTED_MANIFEST_NAME).exists())


if __name__ == "__main__":
    unittest.main()
