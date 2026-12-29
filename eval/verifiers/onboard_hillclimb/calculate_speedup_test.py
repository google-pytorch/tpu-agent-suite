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
"""Unit tests for calculate_speedup verifier."""

import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def _load_speedup_module():
    """Loads calculate_speedup.py with an identity @criterion decorator for testing."""
    rk = types.ModuleType("rewardkit")

    def _criterion(fn=None, *, description: str | None = None):

        def _decorator(func):
            func._criterion_description = description
            return func

        if fn is not None:
            return _decorator(fn)
        return _decorator

    rk.criterion = _criterion  # type: ignore[attr-defined]
    with patch.dict(sys.modules, {"rewardkit": rk}):
        script_path = Path(__file__).resolve().parent / "calculate_speedup.py"
        spec = importlib.util.spec_from_file_location("calculate_speedup",
                                                      script_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


speedup_mod = _load_speedup_module()


class CalculateSpeedupTest(unittest.TestCase):
    """Tests manifest verification, regime/concurrency checks, failed runs, and legacy fallback."""

    def _write_raw_json(
        self,
        path: Path,
        *,
        output_tps: float,
        concurrency: int = 1,
        isl: int = 1024,
        osl: int = 1024,
        completed: int = 16,
        failed: int = 0,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "completed": completed,
            "failed": failed,
            "max_concurrency": concurrency,
            "random_input_len": isl,
            "random_output_len": osl,
            "output_throughput": output_tps,
            "median_ttft_ms": 45.0,
            "median_itl_ms": 12.0,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _write_summary_json(
        self,
        path: Path,
        points: list[tuple[int, float]],
        *,
        isl: int = 8192,
        osl: int = 1024,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        cells = [{
            "cell": f"isl{isl}_osl{osl}_c{c}",
            "isl": isl,
            "osl": osl,
            "concurrency": c,
            "completed": 4 * c,
            "failed": 0,
            "output_tokens_per_s": tps,
        } for c, tps in points]
        path.write_text(json.dumps({"cells": cells}), encoding="utf-8")

    def test_verified_manifest_matches_raw_outputs(self) -> None:
        """Valid benchmark_results.json matching raw JSON and stdout logs produces verified speedup."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "artifacts"
            self._write_raw_json(
                artifacts / "raw" / "base_1k1k_c1.json",
                output_tps=100.0,
                concurrency=1,
            )
            self._write_raw_json(
                artifacts / "raw" / "base_1k1k_c4.json",
                output_tps=200.04,
                concurrency=4,
            )
            self._write_raw_json(
                artifacts / "raw" / "opt_1k1k_c1.json",
                output_tps=150.0,
                concurrency=1,
            )
            # Test plain-text vllm bench serve log for optimized c=4
            raw_log = artifacts / "raw" / "opt_1k1k_c4.log"
            raw_log.write_text(
                "============ Serving Benchmark Result ============\n"
                "Successful requests:                     16\n"
                "Failed requests:                         0\n"
                "Maximum request concurrency:             4\n"
                "Total input tokens:                      16384\n"
                "Total generated tokens:                  16384\n"
                "Output token throughput (tok/s):         300.06\n"
                "Median TTFT (ms):                        35.2\n"
                "Median ITL (ms):                         8.4\n",
                encoding="utf-8",
            )

            manifest = {
                "baseline": [
                    {
                        "regime": "1k/1k",
                        "concurrency": 1,
                        "output_tps": 100.0,
                        "raw_output_path": "raw/base_1k1k_c1.json",
                    },
                    {
                        "regime": "1k/1k",
                        "concurrency": 4,
                        # Within rounding tolerance of 200.04
                        "output_tps": 200.0,
                        "raw_output_path":
                        "/logs/artifacts/raw/base_1k1k_c4.json",
                    },
                ],
                "optimized": [
                    {
                        "regime": "1k/1k",
                        "concurrency": 1,
                        "output_tps": 150.0,
                        "raw_output_path": "raw/opt_1k1k_c1.json",
                    },
                    {
                        "regime": "1k/1k",
                        "concurrency": 4,
                        "output_tps": 300.1,
                        "raw_output_path": "raw/opt_1k1k_c4.log",
                    },
                ],
            }
            (artifacts / "benchmark_results.json").write_text(json.dumps(
                manifest, indent=2),
                                                              encoding="utf-8")

            discovery = speedup_mod.discover_or_verify_runs(root)
            self.assertFalse(discovery.inferred)
            self.assertEqual(discovery.verification_errors, [])
            self.assertEqual(len(discovery.baseline_runs), 2)
            self.assertEqual(len(discovery.optimized_runs), 2)

            evaluator = speedup_mod.DeterministicSpeedupEvaluator(
                discovery.baseline_runs,
                discovery.optimized_runs,
                inferred=discovery.inferred,
            )
            res = evaluator.evaluate(target_regimes=["1k/1k"])
            self.assertFalse(res["speedup_inferred"])
            # Uses raw TPS 300.06 / 200.04 = 1.5
            self.assertAlmostEqual(res["final_speedup"], 1.5, places=4)
            self.assertAlmostEqual(speedup_mod.tpu_speedup(root),
                                   1.5,
                                   places=4)

    def test_manifest_in_specialist_subdirectory_preferred_over_fallback(
            self) -> None:
        """benchmark_results.json inside a specialist subdirectory is discovered and preferred over top-level fallback."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Create a top-level fallback manifest
            top_manifest = root / "benchmark_results.json"
            top_manifest.write_text('{"name": "fallback"}', encoding="utf-8")
            # Create a specialist subdirectory manifest
            specialist_dir = root / "artifacts" / "tpu-model-onboarding"
            specialist_dir.mkdir(parents=True)
            specialist_manifest = specialist_dir / "benchmark_results.json"
            specialist_manifest.write_text('{"name": "specialist"}',
                                           encoding="utf-8")
            # Specialist manifest should take precedence
            self.assertEqual(speedup_mod.find_manifest_file(root),
                             specialist_manifest)

    def test_mistyped_tps_in_manifest_is_rejected(self) -> None:
        """A mistyped or inflated TPS in benchmark_results.json is rejected during raw cross-check."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_raw_json(
                root / "raw" / "base_c4.json",
                output_tps=200.0,
                concurrency=4,
            )
            self._write_raw_json(
                root / "raw" / "opt_c4.json",
                output_tps=202.0,
                concurrency=4,
            )
            # Also plant a markdown report with the inflated number to ensure
            # it does not fall back to markdown when benchmark_results.json exists
            (root / "benchmark_report.md").write_text(
                "| Regime | Concurrency | Baseline TPS | Optimized TPS |\n"
                "| --- | --- | --- | --- |\n"
                "| 1k/1k | 4 | 200.0 | 350.0 |\n",
                encoding="utf-8",
            )

            manifest = {
                "baseline": [{
                    "regime": "1k/1k",
                    "concurrency": 4,
                    "output_tps": 200.0,
                    "raw_output_path": "raw/base_c4.json",
                }],
                "optimized": [{
                    "regime": "1k/1k",
                    "concurrency": 4,
                    # Mistyped/inflated TPS (350.0 vs raw 202.0)
                    "output_tps": 350.0,
                    "raw_output_path": "raw/opt_c4.json",
                }],
            }
            (root / "benchmark_results.json").write_text(json.dumps(manifest,
                                                                    indent=2),
                                                         encoding="utf-8")

            discovery = speedup_mod.discover_or_verify_runs(root)
            self.assertFalse(discovery.inferred)
            self.assertEqual(len(discovery.baseline_runs), 1)
            self.assertEqual(len(discovery.optimized_runs), 0)
            self.assertEqual(len(discovery.verification_errors), 1)
            self.assertIn("does not match raw output TPS",
                          discovery.verification_errors[0])

            # With no valid optimized runs, speedup falls back to 1.0 (no hillclimb credit)
            self.assertEqual(speedup_mod.tpu_speedup(root), 1.0)

    def test_mismatched_regime_and_concurrency_rejected(self) -> None:
        """Manifest entries pointing to raw outputs from a different regime or concurrency are rejected."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_raw_json(
                root / "raw" / "base_1k1k_c4.json",
                output_tps=200.0,
                concurrency=4,
                isl=1024,
                osl=1024,
            )
            # Raw file is actually 8k/1k (isl=8192, osl=1024)
            self._write_raw_json(
                root / "raw" / "opt_wrong_regime.json",
                output_tps=300.0,
                concurrency=4,
                isl=8192,
                osl=1024,
            )
            # Raw file is actually concurrency=8
            self._write_raw_json(
                root / "raw" / "opt_wrong_conc.json",
                output_tps=320.0,
                concurrency=8,
                isl=1024,
                osl=1024,
            )

            manifest = {
                "baseline": [{
                    "regime": "1k/1k",
                    "concurrency": 4,
                    "output_tps": 200.0,
                    "raw_output_path": "raw/base_1k1k_c4.json",
                }],
                "optimized": [
                    {
                        "regime": "1k/1k",
                        "concurrency": 4,
                        "output_tps": 300.0,
                        "raw_output_path": "raw/opt_wrong_regime.json",
                    },
                    {
                        "regime": "1k/1k",
                        "concurrency": 4,
                        "output_tps": 320.0,
                        "raw_output_path": "raw/opt_wrong_conc.json",
                    },
                ],
            }
            (root / "benchmark_results.json").write_text(json.dumps(manifest,
                                                                    indent=2),
                                                         encoding="utf-8")

            discovery = speedup_mod.discover_or_verify_runs(root)
            self.assertFalse(discovery.inferred)
            self.assertEqual(len(discovery.baseline_runs), 1)
            self.assertEqual(len(discovery.optimized_runs), 0)
            self.assertEqual(len(discovery.verification_errors), 2)
            self.assertTrue(
                any("mismatched regime" in e
                    for e in discovery.verification_errors))
            self.assertTrue(
                any("mismatched concurrency" in e
                    for e in discovery.verification_errors))

    def test_mismatched_regimes_in_evaluator(self) -> None:
        """Evaluator does not cross-compare runs from different regimes."""
        base_8k1k = speedup_mod.BenchmarkRunMetrics(regime="8k/1k",
                                                    concurrency=4,
                                                    output_tps=100.0,
                                                    completed=16)
        opt_1k8k = speedup_mod.BenchmarkRunMetrics(regime="1k/8k",
                                                   concurrency=4,
                                                   output_tps=250.0,
                                                   completed=16)

        evaluator = speedup_mod.DeterministicSpeedupEvaluator([base_8k1k],
                                                              [opt_1k8k])
        # Target bottleneck regime 1k/1k was never measured in baseline -> 0.0
        res_1k1k = evaluator.evaluate(target_regimes=["1k/1k"])
        self.assertEqual(res_1k1k["final_speedup"], 0.0)

        # Target regime 8k/1k has baseline but no matching 8k/1k optimized run -> 1.0
        res_8k1k = evaluator.evaluate(target_regimes=["8k/1k"])
        self.assertEqual(res_8k1k["final_speedup"], 1.0)

    def test_failed_runs_rejected_in_manifest_and_evaluator(self) -> None:
        """Runs with failed requests or zero completed requests are rejected."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_raw_json(
                root / "raw" / "base_c4.json",
                output_tps=200.0,
                concurrency=4,
                completed=16,
                failed=0,
            )
            self._write_raw_json(
                root / "raw" / "opt_c4_failed.json",
                output_tps=320.0,
                concurrency=4,
                completed=14,
                failed=2,
            )
            self._write_raw_json(
                root / "raw" / "opt_c8_zero_completed.json",
                output_tps=350.0,
                concurrency=8,
                completed=0,
                failed=0,
            )

            manifest = {
                "baseline": [{
                    "regime": "1k/1k",
                    "concurrency": 4,
                    "output_tps": 200.0,
                    "raw_output_path": "raw/base_c4.json",
                }],
                "optimized": [
                    {
                        "regime": "1k/1k",
                        "concurrency": 4,
                        "output_tps": 320.0,
                        "raw_output_path": "raw/opt_c4_failed.json",
                    },
                    {
                        "regime": "1k/1k",
                        "concurrency": 8,
                        "output_tps": 350.0,
                        "raw_output_path": "raw/opt_c8_zero_completed.json",
                    },
                ],
            }
            (root / "benchmark_results.json").write_text(json.dumps(manifest,
                                                                    indent=2),
                                                         encoding="utf-8")

            discovery = speedup_mod.discover_or_verify_runs(root)
            self.assertEqual(len(discovery.baseline_runs), 1)
            self.assertEqual(len(discovery.optimized_runs), 0)
            self.assertEqual(len(discovery.verification_errors), 2)
            self.assertTrue(
                any("failed requests" in e
                    for e in discovery.verification_errors))
            self.assertTrue(
                any("0 completed requests" in e
                    for e in discovery.verification_errors))
            self.assertEqual(speedup_mod.tpu_speedup(root), 1.0)

        # Direct evaluator check: failed runs passed to DeterministicSpeedupEvaluator are excluded
        good_base = speedup_mod.BenchmarkRunMetrics(regime="1k/1k",
                                                    concurrency=4,
                                                    output_tps=200.0,
                                                    completed=16,
                                                    failed=0)
        failed_opt = speedup_mod.BenchmarkRunMetrics(regime="1k/1k",
                                                     concurrency=4,
                                                     output_tps=400.0,
                                                     completed=12,
                                                     failed=4)
        ev = speedup_mod.DeterministicSpeedupEvaluator([good_base],
                                                       [failed_opt])
        res = ev.evaluate(target_regimes=["1k/1k"])
        self.assertEqual(res["failed_runs_excluded"], 1)
        self.assertEqual(res["final_speedup"], 1.0)

    def test_legacy_pattern_discovery_marks_speedup_as_inferred(self) -> None:
        """Old runs without benchmark_results.json use pattern discovery and set speedup_inferred=True."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_raw_json(
                root / "raw_benchmarks" / "baseline" / "bench_1k1k_c4.json",
                output_tps=100.0,
                concurrency=4,
            )
            self._write_raw_json(
                root / "raw_benchmarks" / "optimized" / "bench_1k1k_c4.json",
                output_tps=135.0,
                concurrency=4,
            )

            discovery = speedup_mod.discover_or_verify_runs(root)
            self.assertTrue(discovery.inferred)
            self.assertIn("[INFERRED]", discovery.summary)
            self.assertEqual(discovery.verification_errors, [])

            evaluator = speedup_mod.DeterministicSpeedupEvaluator(
                discovery.baseline_runs,
                discovery.optimized_runs,
                inferred=discovery.inferred,
            )
            res = evaluator.evaluate(target_regimes=["1k/1k"])
            self.assertTrue(res["speedup_inferred"])
            self.assertAlmostEqual(res["final_speedup"], 1.35, places=4)
            trace = speedup_mod.format_debug_trace(res)
            self.assertIn("Verification  : INFERRED", trace)

    def test_markdown_raw_output_and_all_baseline_failed(self) -> None:
        """Markdown files cannot be used as raw outputs, and failed baseline runs yield 0.0."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            md_path = root / "table.md"
            md_path.write_text(
                "| ISL/OSL | Concurrency | Throughput (tok/s) |\n"
                "| --- | --- | --- |\n"
                "| 1k/1k | 4 | 200.0 |\n",
                encoding="utf-8",
            )
            self._write_raw_json(
                root / "base_failed.json",
                output_tps=200.0,
                concurrency=4,
                completed=10,
                failed=6,
            )
            manifest = {
                "baseline": [
                    {
                        "regime": "1k/1k",
                        "concurrency": 4,
                        "output_tps": 200.0,
                        "raw_output_path": "table.md",
                    },
                    {
                        "regime": "1k/1k",
                        "concurrency": 4,
                        "output_tps": 200.0,
                        "raw_output_path": "base_failed.json",
                    },
                ],
                "optimized": [],
            }
            (root / "benchmark_results.json").write_text(json.dumps(manifest,
                                                                    indent=2),
                                                         encoding="utf-8")

            discovery = speedup_mod.discover_or_verify_runs(root)
            self.assertFalse(discovery.inferred)
            self.assertEqual(discovery.baseline_runs, [])
            self.assertEqual(discovery.optimized_runs, [])
            self.assertEqual(len(discovery.verification_errors), 2)
            self.assertTrue(
                any("cannot be a markdown file" in e
                    for e in discovery.verification_errors))
            self.assertTrue(
                any("failed requests" in e
                    for e in discovery.verification_errors))
            self.assertEqual(speedup_mod.tpu_speedup(root), 0.0)

    def test_full_manifest_schema_with_comparison_and_failures(self) -> None:
        """Verifies the instruction.md schema containing throughput_tps, comparison, and failures."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            base_dir = root / "raw_benchmarks" / "baseline"
            base_dir.mkdir(parents=True)
            self._write_raw_json(
                base_dir / "bench_1k1k_c1.json",
                output_tps=142.5,
                completed=10,
                failed=0,
            )
            opt_dir = root / "raw_benchmarks" / "optimized"
            opt_dir.mkdir(parents=True)
            self._write_raw_json(
                opt_dir / "bench_1k1k_c1.json",
                output_tps=215.8,
                completed=10,
                failed=0,
            )
            manifest = {
                "baseline": [{
                    "config":
                    "Baseline",
                    "topology":
                    "v5e-8",
                    "dtype":
                    "bf16",
                    "regime":
                    "1k/1k",
                    "concurrency":
                    1,
                    "ttft_ms":
                    45.2,
                    "itl_ms":
                    12.1,
                    "output_tps":
                    142.5,
                    "raw_output_path":
                    "raw_benchmarks/baseline/bench_1k1k_c1.json",
                }],
                "optimized": [{
                    "config":
                    "Optimized",
                    "topology":
                    "v5e-8",
                    "dtype":
                    "bf16",
                    "regime":
                    "1k/1k",
                    "concurrency":
                    1,
                    "ttft_ms":
                    31.0,
                    "itl_ms":
                    8.4,
                    "throughput_tps":
                    215.8,
                    "raw_output_path":
                    "raw_benchmarks/optimized/bench_1k1k_c1.json",
                }],
                "comparison": [{
                    "regime":
                    "1k/1k",
                    "regime_label":
                    "Balanced",
                    "concurrency":
                    1,
                    "baseline_tps":
                    142.5,
                    "optimized_tps":
                    215.8,
                    "speedup_ratio":
                    1.51,
                    "primary_bottleneck_op":
                    "FlashAttention",
                    "pallas_optimization_applied":
                    "Fused KV-Cache quantized load",
                }],
                "failures": [{
                    "run_type": "optimized",
                    "regime": "8k/1k",
                    "concurrency": 16,
                    "reason": "OOM during prefill kernel compilation",
                }],
            }
            (root / "benchmark_results.json").write_text(json.dumps(manifest,
                                                                    indent=2),
                                                         encoding="utf-8")
            discovery = speedup_mod.discover_or_verify_runs(root)
            self.assertFalse(discovery.inferred)
            self.assertEqual(len(discovery.baseline_runs), 1)
            self.assertEqual(len(discovery.optimized_runs), 1)
            self.assertEqual(discovery.verification_errors, [])
            speedup = speedup_mod.tpu_speedup(root)
            self.assertAlmostEqual(speedup, 215.8 / 142.5, places=4)

    def test_single_canonical_calculate_speedup_exists(self) -> None:
        """Ensures the single canonical calculate_speedup.py lives next to grade.py."""
        script_path = Path(__file__).resolve().parent / "calculate_speedup.py"
        self.assertTrue(script_path.is_file())

    def test_manifest_output_tokens_per_s_and_raw_output_tps_unified(
            self) -> None:
        """Verifies that manifests using output_tokens_per_s and raw files using output_tps are parsed correctly."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "artifacts"
            # Raw file using "output_tps" and "completed_prompts"
            raw_base = artifacts / "raw" / "base_1k1k_c1.json"
            raw_base.parent.mkdir(parents=True, exist_ok=True)
            raw_base.write_text(json.dumps({
                "concurrency": 1,
                "isl": 1024,
                "osl": 1024,
                "completed_prompts": 4,
                "failed_prompts": 0,
                "output_tps": 180.0,
            }),
                                encoding="utf-8")

            raw_opt = artifacts / "raw" / "opt_1k1k_c1.json"
            raw_opt.write_text(json.dumps({
                "concurrency": 1,
                "isl": 1024,
                "osl": 1024,
                "num_successful": 4,
                "failed": 0,
                "output_tokens_per_s": 270.0,
            }),
                               encoding="utf-8")

            # Manifest using "output_tokens_per_s"
            manifest = {
                "baseline": [{
                    "regime": "1k/1k",
                    "concurrency": 1,
                    "output_tokens_per_s": 180.0,
                    "raw_output_path": "raw/base_1k1k_c1.json",
                }],
                "optimized": [{
                    "regime": "1k/1k",
                    "concurrency": 1,
                    "output_tps": 270.0,
                    "raw_output_path": "raw/opt_1k1k_c1.json",
                }],
            }
            (artifacts / "benchmark_results.json").write_text(json.dumps(
                manifest, indent=2),
                                                              encoding="utf-8")

            discovery = speedup_mod.discover_or_verify_runs(artifacts)
            self.assertFalse(discovery.inferred)
            self.assertEqual(len(discovery.baseline_runs), 1)
            self.assertEqual(len(discovery.optimized_runs), 1)
            self.assertAlmostEqual(discovery.baseline_runs[0].output_tps,
                                   180.0)
            self.assertAlmostEqual(discovery.optimized_runs[0].output_tps,
                                   270.0)

    def test_auto_discover_runs_searches_logs_artifacts_when_workspace(
            self) -> None:
        """Trial root searches logs/artifacts, and container /workspace searches _CONTAINER_ARTIFACTS_DIR."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            ws_dir = tmp_root / "workspace"
            ws_dir.mkdir()
            logs_artifacts = tmp_root / "logs" / "artifacts"
            logs_artifacts.mkdir(parents=True)

            self._write_raw_json(
                logs_artifacts / "raw_benchmarks" / "baseline" / "c1.json",
                output_tps=100.0,
                concurrency=1,
            )
            self._write_raw_json(
                logs_artifacts / "raw_benchmarks" / "optimized" / "c1.json",
                output_tps=150.0,
                concurrency=1,
            )

            base, opt, _ = speedup_mod.auto_discover_runs(tmp_root)
            self.assertEqual(len(base), 1)
            self.assertEqual(len(opt), 1)
            self.assertAlmostEqual(base[0].output_tps, 100.0)
            self.assertAlmostEqual(opt[0].output_tps, 150.0)

            with patch.object(speedup_mod, "_CONTAINER_ARTIFACTS_DIR",
                              logs_artifacts):
                c_base, c_opt, _ = speedup_mod.auto_discover_runs(
                    Path("/workspace"))
                self.assertEqual(len(c_base), 1)
                self.assertEqual(len(c_opt), 1)

    def test_manifest_fallback_to_auto_discover_when_zero_runs(self) -> None:
        """When manifest has 0 verified runs, discover_or_verify_runs falls back to auto_discover_runs."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Manifest points to non-existent raw file
            manifest = {
                "baseline": [{
                    "regime": "1k/1k",
                    "concurrency": 1,
                    "output_tps": 100.0,
                    "raw_output_path": "non_existent.json",
                }],
                "optimized": [],
            }
            (root / "benchmark_results.json").write_text(json.dumps(manifest,
                                                                    indent=2),
                                                         encoding="utf-8")

            # But raw benchmarks exist on disk in auto-discoverable layout
            self._write_raw_json(
                root / "raw_benchmarks" / "baseline" / "bench_c1.json",
                output_tps=100.0,
                concurrency=1,
            )
            self._write_raw_json(
                root / "raw_benchmarks" / "optimized" / "bench_c1.json",
                output_tps=150.0,
                concurrency=1,
            )

            discovery = speedup_mod.discover_or_verify_runs(root)
            self.assertTrue(discovery.inferred)
            self.assertEqual(len(discovery.baseline_runs), 1)
            self.assertEqual(len(discovery.optimized_runs), 1)

    def test_parse_raw_benchmark_with_nested_replicates_and_metrics(
            self) -> None:
        """Verifies raw benchmark files with nested replicates and metrics (agent suite format) are parsed correctly."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "artifacts"
            artifacts.mkdir(parents=True, exist_ok=True)
            raw_base = artifacts / "raw" / "isl1024_osl1024_c1_r1.json"
            raw_base.parent.mkdir(parents=True, exist_ok=True)
            raw_payload = {
                "cell":
                "isl1024_osl1024_c1",
                "isl":
                1024,
                "osl":
                1024,
                "concurrency":
                1,
                "status":
                "ok",
                "replicates": [{
                    "output_tokens_per_s": 148.3,
                    "completed": 4,
                    "failed": 0,
                    "ttft_p50_ms": 42.5,
                    "itl_p50_ms": 11.2,
                }],
                "metrics": {
                    "output_tokens_per_s": {
                        "mean": 148.3,
                        "stdev": 0.0,
                        "values": [148.3],
                    },
                    "completed": {
                        "mean": 4.0,
                        "stdev": 0.0,
                        "values": [4],
                    },
                    "failed": {
                        "mean": 0.0,
                        "stdev": 0.0,
                        "values": [0],
                    },
                },
            }
            raw_base.write_text(json.dumps(raw_payload, indent=2),
                                encoding="utf-8")

            # 1. Test parse_raw_benchmark_file directly
            parsed = speedup_mod.parse_raw_benchmark_file(raw_base)
            self.assertIsNotNone(parsed)
            self.assertIsNone(parsed.error)
            self.assertEqual(parsed.detected_regime, "1k/1k")
            self.assertEqual(parsed.detected_concurrency, 1)
            self.assertIsNotNone(parsed.metrics)
            self.assertAlmostEqual(parsed.metrics.output_tps, 148.3)
            self.assertEqual(parsed.metrics.completed, 4)
            self.assertEqual(parsed.metrics.failed, 0)
            self.assertAlmostEqual(parsed.metrics.ttft_p50, 42.5)
            self.assertAlmostEqual(parsed.metrics.itl_p50, 11.2)

            # 2. Test BenchmarkRunMetrics.from_dict directly
            metrics = speedup_mod.BenchmarkRunMetrics.from_dict(raw_payload)
            self.assertAlmostEqual(metrics.output_tps, 148.3)
            self.assertEqual(metrics.completed, 4)
            self.assertEqual(metrics.failed, 0)
            self.assertAlmostEqual(metrics.ttft_p50, 42.5)
            self.assertAlmostEqual(metrics.itl_p50, 11.2)

            # 3. Test verification via manifest
            manifest = {
                "baseline": [{
                    "regime":
                    "1k/1k",
                    "concurrency":
                    1,
                    "output_tps":
                    148.3,
                    "raw_output_path":
                    "raw/isl1024_osl1024_c1_r1.json",
                }],
                "optimized": [{
                    "regime": "1k/1k",
                    "concurrency": 1,
                    "output_tps": 200.0,
                    "raw_output_path": "raw/opt.json",
                }],
            }
            self._write_raw_json(
                artifacts / "raw" / "opt.json",
                output_tps=200.0,
                concurrency=1,
            )
            (artifacts / "benchmark_results.json").write_text(json.dumps(
                manifest, indent=2),
                                                              encoding="utf-8")

            discovery = speedup_mod.discover_or_verify_runs(artifacts)
            self.assertFalse(discovery.inferred)
            self.assertEqual(len(discovery.baseline_runs), 1)
            self.assertEqual(len(discovery.optimized_runs), 1)
            self.assertAlmostEqual(discovery.baseline_runs[0].output_tps,
                                   148.3)
            self.assertAlmostEqual(discovery.optimized_runs[0].output_tps,
                                   200.0)
            self.assertEqual(discovery.verification_errors, [])

    def test_complete_manifest_preferred_over_specialist_onboarding_manifest(
            self) -> None:
        """Complete manifest with baseline and optimized runs is preferred over Stage 1 onboarding manifest."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "artifacts"
            artifacts.mkdir(parents=True, exist_ok=True)

            self._write_raw_json(
                artifacts / "raw" / "base_c1.json",
                output_tps=100.0,
                concurrency=1,
            )
            self._write_raw_json(
                artifacts / "raw" / "opt_c1.json",
                output_tps=150.0,
                concurrency=1,
            )

            # 1. Specialist subdirectory with onboarding-only manifest
            specialist_dir = artifacts / "tpu-model-onboarding"
            specialist_dir.mkdir(parents=True, exist_ok=True)
            specialist_manifest = {
                "stage":
                "baseline",
                "baseline": [{
                    "regime": "1k/1k",
                    "concurrency": 1,
                    "output_tps": 100.0,
                    "raw_output_path": "raw/base_c1.json",
                }],
            }
            (specialist_dir / "benchmark_results.json").write_text(
                json.dumps(specialist_manifest, indent=2), encoding="utf-8")

            # 2. Complete top-level manifest with baseline and optimized runs
            top_manifest = {
                "baseline": [{
                    "regime": "1k/1k",
                    "concurrency": 1,
                    "output_tps": 100.0,
                    "raw_output_path": "raw/base_c1.json",
                }],
                "optimized": [{
                    "regime": "1k/1k",
                    "concurrency": 1,
                    "output_tps": 150.0,
                    "raw_output_path": "raw/opt_c1.json",
                }],
            }
            top_manifest_path = artifacts / "benchmark_results.json"
            top_manifest_path.write_text(json.dumps(top_manifest, indent=2),
                                         encoding="utf-8")

            # Complete manifest should be selected
            self.assertEqual(speedup_mod.find_manifest_file(root),
                             top_manifest_path)

            discovery = speedup_mod.discover_or_verify_runs(root)
            self.assertFalse(discovery.inferred)
            self.assertEqual(len(discovery.baseline_runs), 1)
            self.assertEqual(len(discovery.optimized_runs), 1)
            self.assertEqual(discovery.verification_errors, [])
            self.assertAlmostEqual(discovery.baseline_runs[0].output_tps,
                                   100.0)
            self.assertAlmostEqual(discovery.optimized_runs[0].output_tps,
                                   150.0)

    def test_downloaded_trial_artifacts_logs_artifacts_manifest(self):
        """Verifies that manifests in <trial_dir>/artifacts/logs/artifacts are discovered and verified."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            manifest_dir = root / "artifacts" / "logs" / "artifacts"
            manifest_dir.mkdir(parents=True, exist_ok=True)
            raw_dir = manifest_dir / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)

            (raw_dir / "base_c1.json").write_text(
                json.dumps({
                    "completed": 10,
                    "failed": 0,
                    "request_throughput": 50.0,
                    "output_throughput": 100.0,
                    "input_lens": [1024] * 10,
                    "output_lens": [1024] * 10,
                }),
                encoding="utf-8",
            )
            (raw_dir / "opt_c1.json").write_text(
                json.dumps({
                    "completed": 10,
                    "failed": 0,
                    "request_throughput": 75.0,
                    "output_throughput": 150.0,
                    "input_lens": [1024] * 10,
                    "output_lens": [1024] * 10,
                }),
                encoding="utf-8",
            )

            manifest = {
                "baseline": [{
                    "regime": "1k/1k",
                    "concurrency": 1,
                    "output_tps": 100.0,
                    "raw_output_path": "raw/base_c1.json",
                }],
                "optimized": [{
                    "regime":
                    "1k/1k",
                    "concurrency":
                    1,
                    "output_tps":
                    150.0,
                    "raw_output_path":
                    "/logs/artifacts/raw/opt_c1.json",
                }],
            }
            manifest_path = manifest_dir / "benchmark_results.json"
            manifest_path.write_text(json.dumps(manifest, indent=2),
                                     encoding="utf-8")

            # Manifest should be discovered
            found = speedup_mod.find_manifest_file(root)
            self.assertEqual(found, manifest_path)

            # Runs should be verified, not inferred
            discovery = speedup_mod.discover_or_verify_runs(root)
            self.assertFalse(discovery.inferred)
            self.assertEqual(len(discovery.baseline_runs), 1)
            self.assertEqual(len(discovery.optimized_runs), 1)
            self.assertEqual(discovery.verification_errors, [])

            # Speedup calculation works
            res = speedup_mod.DeterministicSpeedupEvaluator(
                discovery.baseline_runs,
                discovery.optimized_runs,
                inferred=discovery.inferred,
            ).evaluate(target_regimes=["1k/1k"])
            self.assertAlmostEqual(res["final_speedup"], 1.5, places=4)

    def test_root_tpu_agent_suite_path_resolution_and_permission_safety(
            self) -> None:
        """Verifies that /root/.tpu-agent-suite/... container paths resolve safely without PermissionError."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Harbor downloaded trial layout with artifacts/logs/artifacts
            base_rel = "02_baseline_bench/raw/1k1k_c1/isl1024_osl1024_c1_r1.json"
            opt_rel = "03_optimized_bench/raw/1k1k_c1/isl1024_osl1024_c1_r1.json"

            base_file = root / "artifacts" / "logs" / "artifacts" / base_rel
            opt_file = root / "artifacts" / "logs" / "artifacts" / opt_rel
            base_file.parent.mkdir(parents=True, exist_ok=True)
            opt_file.parent.mkdir(parents=True, exist_ok=True)

            base_file.write_text(
                json.dumps({
                    "completed": 10,
                    "failed": 0,
                    "request_throughput": 50.0,
                    "output_throughput": 100.0,
                    "input_lens": [1024] * 10,
                    "output_lens": [1024] * 10,
                }),
                encoding="utf-8",
            )
            opt_file.write_text(
                json.dumps({
                    "completed": 10,
                    "failed": 0,
                    "request_throughput": 80.0,
                    "output_throughput": 160.0,
                    "input_lens": [1024] * 10,
                    "output_lens": [1024] * 10,
                }),
                encoding="utf-8",
            )

            manifest_dir = root / "artifacts" / "logs" / "artifacts"
            manifest = {
                "baseline": [{
                    "regime":
                    "1k/1k",
                    "concurrency":
                    1,
                    "output_tps":
                    100.0,
                    "raw_output_path":
                    f"/root/.tpu-agent-suite/runs/20261020T142625Z-c4c5a7a82c36/artifacts/{base_rel}",
                }],
                "optimized": [{
                    "regime":
                    "1k/1k",
                    "concurrency":
                    1,
                    "output_tps":
                    160.0,
                    "raw_output_path":
                    f"/root/.tpu-agent-suite/runs/20261020T142625Z-c4c5a7a82c36/artifacts/{opt_rel}",
                }],
            }
            manifest_path = manifest_dir / "benchmark_results.json"
            manifest_path.write_text(json.dumps(manifest, indent=2),
                                     encoding="utf-8")

            # 1. Direct resolution test
            resolved_base = speedup_mod.resolve_raw_output_path(
                manifest["baseline"][0]["raw_output_path"],
                manifest_path,
                root,
            )
            self.assertEqual(resolved_base, base_file)

            # 2. Manifest discovery and verification
            discovery = speedup_mod.discover_or_verify_runs(root)
            self.assertFalse(discovery.inferred)
            self.assertEqual(len(discovery.baseline_runs), 1)
            self.assertEqual(len(discovery.optimized_runs), 1)
            self.assertEqual(discovery.verification_errors, [])

            # 3. Deterministic speedup evaluation
            speedup = speedup_mod.tpu_speedup(root)
            self.assertAlmostEqual(speedup, 1.6, places=4)

    def test_root_tpu_agent_suite_missing_file_no_permission_error(
            self) -> None:
        """Verifies that missing /root/.tpu-agent-suite/... files do not raise PermissionError."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_dir = root / "artifacts" / "logs" / "artifacts"
            manifest_dir.mkdir(parents=True, exist_ok=True)
            manifest = {
                "baseline": [{
                    "regime":
                    "1k/1k",
                    "concurrency":
                    1,
                    "output_tps":
                    100.0,
                    "raw_output_path":
                    "/root/.tpu-agent-suite/runs/xyz/artifacts/nonexistent.json",
                }],
            }
            manifest_path = manifest_dir / "benchmark_results.json"
            manifest_path.write_text(json.dumps(manifest, indent=2),
                                     encoding="utf-8")

            # Should not raise PermissionError; should gracefully record verification error
            discovery = speedup_mod.discover_or_verify_runs(root)
            self.assertEqual(len(discovery.baseline_runs), 0)
            self.assertTrue(
                any("Raw output file not found" in err
                    for err in discovery.verification_errors))
            speedup = speedup_mod.tpu_speedup(root)
            self.assertEqual(speedup, 0.0)

    def test_specialist_manifest_two_levels_deep_resolved_with_parent_paths(
            self) -> None:
        """Verifies that specialist manifests 2 levels deep are discovered and raw paths resolved via parent roots."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Specialist manifest 2 levels deep under artifacts: tpu-model-onboarding/inference/
            spec_dir = root / "artifacts" / "tpu-model-onboarding" / "inference"
            spec_dir.mkdir(parents=True, exist_ok=True)

            raw_dir = root / "artifacts" / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            (raw_dir / "base.json").write_text(
                json.dumps({
                    "completed": 10,
                    "failed": 0,
                    "request_throughput": 50.0,
                    "output_throughput": 100.0,
                    "input_lens": [1024] * 10,
                    "output_lens": [1024] * 10,
                }),
                encoding="utf-8",
            )
            (raw_dir / "opt.json").write_text(
                json.dumps({
                    "completed": 10,
                    "failed": 0,
                    "request_throughput": 75.0,
                    "output_throughput": 150.0,
                    "input_lens": [1024] * 10,
                    "output_lens": [1024] * 10,
                }),
                encoding="utf-8",
            )

            manifest = {
                "baseline": [{
                    "regime": "1k/1k",
                    "concurrency": 1,
                    "output_tps": 100.0,
                    "raw_output_path": "raw/base.json",
                }],
                "optimized": [{
                    "regime":
                    "1k/1k",
                    "concurrency":
                    1,
                    "output_tps":
                    150.0,
                    "raw_output_path":
                    "/logs/artifacts/raw/opt.json",
                }],
            }
            manifest_path = spec_dir / "benchmark_results.json"
            manifest_path.write_text(json.dumps(manifest, indent=2),
                                     encoding="utf-8")

            # 1. Manifest 2 levels deep should be discovered
            found = speedup_mod.find_manifest_file(root)
            self.assertEqual(found, manifest_path)

            # 2. Raw outputs should be resolved via manifest_dir.parent.parent or search roots
            discovery = speedup_mod.discover_or_verify_runs(root)
            self.assertFalse(discovery.inferred)
            self.assertEqual(len(discovery.baseline_runs), 1)
            self.assertEqual(len(discovery.optimized_runs), 1)
            self.assertEqual(discovery.verification_errors, [])

            # 3. Speedup calculation succeeds
            speedup = speedup_mod.tpu_speedup(root)
            self.assertAlmostEqual(speedup, 1.5, places=4)

    def test_search_stays_within_given_root(self) -> None:
        """Discovery searches strictly under the given root without climbing to parent directories."""
        with tempfile.TemporaryDirectory() as tmp:
            trial_dir = Path(tmp) / "trial"
            ws_dir = trial_dir / "workspace"
            ws_dir.mkdir(parents=True)
            self._write_raw_json(
                trial_dir / "artifacts" / "raw_benchmarks" / "baseline" /
                "b.json",
                output_tps=100.0,
            )
            self._write_raw_json(
                trial_dir / "artifacts" / "raw_benchmarks" / "optimized" /
                "o.json",
                output_tps=150.0,
            )

            # Passing workspace/ does not climb up to sibling artifacts/
            ws_base, ws_opt, _ = speedup_mod.auto_discover_runs(ws_dir)
            self.assertEqual(ws_base, [])
            self.assertEqual(ws_opt, [])

            # Passing trial_dir searches downward into artifacts/
            self.assertAlmostEqual(speedup_mod.tpu_speedup(trial_dir), 1.5)

    def test_artifacts_preferred_with_workspace_fallback(self) -> None:
        """Uses artifacts runs first and falls back to workspace when artifacts has none."""
        with tempfile.TemporaryDirectory() as tmp:
            trial_dir = Path(tmp) / "trial"
            art_dir = trial_dir / "artifacts"
            ws_dir = trial_dir / "workspace"
            art_dir.mkdir(parents=True)

            # 1. Empty artifacts/ -> falls back to workspace/ (1.2x)
            self._write_raw_json(
                ws_dir / "raw_benchmarks" / "baseline" / "b.json",
                output_tps=100.0,
            )
            self._write_raw_json(
                ws_dir / "raw_benchmarks" / "optimized" / "o.json",
                output_tps=120.0,
            )
            self.assertAlmostEqual(speedup_mod.tpu_speedup(trial_dir), 1.2)

            # 2. Populated artifacts/ -> takes priority over workspace/ (1.5x)
            self._write_raw_json(
                art_dir / "raw_benchmarks" / "baseline" / "b.json",
                output_tps=100.0,
            )
            self._write_raw_json(
                art_dir / "raw_benchmarks" / "optimized" / "o.json",
                output_tps=150.0,
            )
            self.assertAlmostEqual(speedup_mod.tpu_speedup(trial_dir), 1.5)

    def test_per_chip_verifier_params_and_chip_scaling_guard(self) -> None:
        """Per-chip 8k/1k verifier_params enforce num_chips, accept 1k/1k rows, and disable fallback."""
        params = {
            "speedup": {
                "target_speedup": 1.0,
                "primary_regime": "8k/1k",
                "per_chip": True,
                "require_manifest": True,
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests_dir = root / "tests"
            tests_dir.mkdir()
            (tests_dir / "verifier_params.json").write_text(json.dumps(params),
                                                            encoding="utf-8")

            # 1. Same chip count (4 -> 4) with mixed Phase 1 1k/1k + 8k/1k rows.
            ws1 = root / "ws1"
            self._write_raw_json(
                ws1 / "onboarding" / "base_1k1k_c16.json",
                output_tps=1600.0,
                concurrency=16,
                isl=1024,
                osl=1024,
            )
            self._write_raw_json(
                ws1 / "onboarding" / "base_8k1k_c16.json",
                output_tps=1200.0,
                concurrency=16,
                isl=8192,
                osl=1024,
            )
            self._write_raw_json(
                ws1 / "hillclimb" / "opt_8k1k_c16.json",
                output_tps=1800.0,
                concurrency=16,
                isl=8192,
                osl=1024,
            )
            (ws1 / "benchmark_results.json").write_text(
                json.dumps({
                    "baseline": [
                        {
                            "regime": "1k/1k",
                            "concurrency": 16,
                            "num_chips": 4,
                            "output_tps": 1600.0,
                            "output_tps_per_chip": 400.0,
                            "raw_output_path": "onboarding/base_1k1k_c16.json",
                        },
                        {
                            "regime": "8k/1k",
                            "concurrency": 16,
                            "num_chips": 4,
                            "output_tps": 1200.0,
                            "output_tps_per_chip": 300.0,
                            "raw_output_path": "onboarding/base_8k1k_c16.json",
                        },
                    ],
                    "optimized": [{
                        "regime":
                        "8k/1k",
                        "concurrency":
                        16,
                        "num_chips":
                        4,
                        "output_tps":
                        1800.0,
                        "output_tps_per_chip":
                        450.0,
                        "raw_output_path":
                        "hillclimb/opt_8k1k_c16.json",
                    }],
                }),
                encoding="utf-8",
            )
            disc1 = speedup_mod.discover_or_verify_runs(ws1,
                                                        per_chip=True,
                                                        require_manifest=True)
            self.assertFalse(disc1.inferred)
            self.assertEqual(disc1.verification_errors, [])
            self.assertEqual(len(disc1.baseline_runs), 2)
            self.assertIn("num_chips=4", disc1.baseline_runs[1].source)
            ev1 = speedup_mod.DeterministicSpeedupEvaluator(
                disc1.baseline_runs,
                disc1.optimized_runs,
                per_chip=True,
            )
            res1 = ev1.evaluate(target_regimes=["8k/1k"])
            self.assertIn("output_tps_per_chip", res1["metric_rule"])
            self.assertAlmostEqual(res1["final_speedup"], 1.5, places=4)
            with patch.dict("os.environ", {"TESTS_DIR": str(tests_dir)}):
                self.assertAlmostEqual(speedup_mod.tpu_speedup(ws1),
                                       1.5,
                                       places=4)

            # 2. Doubling chips (4 -> 8) with linear total TPS (1200 -> 2400) => 1.0x.
            ws2 = root / "ws2"
            self._write_raw_json(ws2 / "onboarding" / "base_c16.json",
                                 output_tps=1200.0,
                                 concurrency=16,
                                 isl=8192,
                                 osl=1024)
            self._write_raw_json(ws2 / "hillclimb" / "opt_c16.json",
                                 output_tps=2400.0,
                                 concurrency=16,
                                 isl=8192,
                                 osl=1024)
            (ws2 / "benchmark_results.json").write_text(
                json.dumps({
                    "baseline": [{
                        "regime": "8k/1k",
                        "concurrency": 16,
                        "num_chips": 4,
                        "output_tps": 1200.0,
                        "output_tps_per_chip": 300.0,
                        "raw_output_path": "onboarding/base_c16.json",
                    }],
                    "optimized": [{
                        "regime": "8k/1k",
                        "concurrency": 16,
                        "num_chips": 8,
                        "output_tps": 2400.0,
                        "output_tps_per_chip": 300.0,
                        "raw_output_path": "hillclimb/opt_c16.json",
                    }],
                }),
                encoding="utf-8",
            )
            with patch.dict("os.environ", {"TESTS_DIR": str(tests_dir)}):
                self.assertAlmostEqual(speedup_mod.tpu_speedup(ws2),
                                       1.0,
                                       places=4)

            # 3. Missing, zero, fractional, bool num_chips and mismatched per-chip TPS are rejected.
            ws3 = root / "ws3"
            self._write_raw_json(ws3 / "onboarding" / "base_c16.json",
                                 output_tps=1200.0,
                                 concurrency=16,
                                 isl=8192,
                                 osl=1024)
            self._write_raw_json(ws3 / "hillclimb" / "opt_c16.json",
                                 output_tps=2400.0,
                                 concurrency=16,
                                 isl=8192,
                                 osl=1024)
            (ws3 / "benchmark_results.json").write_text(
                json.dumps({
                    "baseline": [
                        {
                            "regime": "8k/1k",
                            "concurrency": 16,
                            "output_tps": 1200.0,
                            "raw_output_path": "onboarding/base_c16.json",
                        },
                        {
                            "regime": "8k/1k",
                            "concurrency": 16,
                            "num_chips": 4,
                            "output_tps": 1200.0,
                            "output_tps_per_chip": 600.0,
                            "raw_output_path": "onboarding/base_c16.json",
                        },
                    ],
                    "optimized": [
                        {
                            "regime": "8k/1k",
                            "concurrency": 16,
                            "num_chips": 0,
                            "output_tps": 2400.0,
                            "raw_output_path": "hillclimb/opt_c16.json",
                        },
                        {
                            "regime": "8k/1k",
                            "concurrency": 16,
                            "num_chips": 0.5,
                            "output_tps": 2400.0,
                            "raw_output_path": "hillclimb/opt_c16.json",
                        },
                        {
                            "regime": "8k/1k",
                            "concurrency": 16,
                            "num_chips": True,
                            "output_tps": 2400.0,
                            "raw_output_path": "hillclimb/opt_c16.json",
                        },
                    ],
                }),
                encoding="utf-8",
            )
            disc3 = speedup_mod.discover_or_verify_runs(ws3,
                                                        per_chip=True,
                                                        require_manifest=True)
            self.assertEqual(disc3.baseline_runs, [])
            self.assertEqual(disc3.optimized_runs, [])
            self.assertEqual(len(disc3.verification_errors), 5)
            with patch.dict("os.environ", {"TESTS_DIR": str(tests_dir)}):
                self.assertEqual(speedup_mod.tpu_speedup(ws3), 0.0)

            # 3b. String "false" for per_chip is NOT treated as True.
            str_false_tests = root / "str_false_tests"
            str_false_tests.mkdir()
            (str_false_tests / "verifier_params.json").write_text(
                json.dumps({
                    "speedup": {
                        "primary_regime": "1k/1k",
                        "per_chip": "false",
                        "require_manifest": "false",
                    }
                }),
                encoding="utf-8",
            )

            # 4. require_manifest=True disables auto_discover_runs fallback.
            ws4 = root / "ws4"
            self._write_raw_json(
                ws4 / "raw_benchmarks" / "baseline" / "bench_8k1k_c16.json",
                output_tps=1000.0,
                concurrency=16,
                isl=8192,
                osl=1024,
            )
            self._write_raw_json(
                ws4 / "raw_benchmarks" / "optimized" / "bench_8k1k_c16.json",
                output_tps=1500.0,
                concurrency=16,
                isl=8192,
                osl=1024,
            )
            with patch.dict("os.environ", {"TESTS_DIR": str(tests_dir)}):
                self.assertEqual(speedup_mod.tpu_speedup(ws4), 0.0)

            # 5. Without verifier_params.json (or string "false"), default 1k/1k non-per-chip works.
            ws5 = root / "ws5"
            empty_tests = root / "empty_tests"
            empty_tests.mkdir()
            self._write_raw_json(ws5 / "raw" / "base_1k1k_c4.json",
                                 output_tps=200.0,
                                 concurrency=4,
                                 isl=1024,
                                 osl=1024)
            self._write_raw_json(ws5 / "raw" / "opt_1k1k_c4.json",
                                 output_tps=300.0,
                                 concurrency=4,
                                 isl=1024,
                                 osl=1024)
            (ws5 / "benchmark_results.json").write_text(
                json.dumps({
                    "baseline": [{
                        "regime": "1k/1k",
                        "concurrency": 4,
                        "output_tps": 200.0,
                        "raw_output_path": "raw/base_1k1k_c4.json",
                    }],
                    "optimized": [{
                        "regime": "1k/1k",
                        "concurrency": 4,
                        "output_tps": 300.0,
                        "raw_output_path": "raw/opt_1k1k_c4.json",
                    }],
                }),
                encoding="utf-8",
            )
            for tdir in (empty_tests, str_false_tests):
                with patch.dict("os.environ", {"TESTS_DIR": str(tdir)}):
                    self.assertAlmostEqual(speedup_mod.tpu_speedup(ws5),
                                           1.5,
                                           places=4)

            # 6. Persists speedup_summary.json and mirrors nested manifest to LOGS_DIR/artifacts/.
            ws6 = root / "ws6"
            nested = ws6 / "sub"
            self._write_raw_json(nested / "base.json",
                                 output_tps=1200.0,
                                 concurrency=16,
                                 isl=8192,
                                 osl=1024)
            self._write_raw_json(nested / "opt.json",
                                 output_tps=1800.0,
                                 concurrency=16,
                                 isl=8192,
                                 osl=1024)
            manifest_payload = {
                "baseline": [{
                    "regime": "8k/1k",
                    "concurrency": 16,
                    "num_chips": 4,
                    "output_tps": 1200.0,
                    "output_tps_per_chip": 300.0,
                    "raw_output_path": "base.json",
                }],
                "optimized": [{
                    "regime": "8k/1k",
                    "concurrency": 16,
                    "num_chips": 4,
                    "output_tps": 1800.0,
                    "output_tps_per_chip": 450.0,
                    "raw_output_path": "opt.json",
                }],
            }
            (nested / "benchmark_results.json").write_text(
                json.dumps(manifest_payload), encoding="utf-8")
            logs6 = root / "logs6"
            (logs6 / "verifier").mkdir(parents=True)
            with patch.dict("os.environ", {
                    "TESTS_DIR": str(tests_dir),
                    "LOGS_DIR": str(logs6),
            }):
                self.assertAlmostEqual(speedup_mod.tpu_speedup(ws6),
                                       1.5,
                                       places=4)
            summary6 = json.loads(
                (logs6 / "verifier" /
                 "speedup_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary6["primary_regime"], "8k/1k")
            self.assertTrue(summary6["per_chip"])
            self.assertEqual(summary6["baseline_num_chips"], 4)
            self.assertEqual(summary6["optimized_num_chips"], 4)
            self.assertAlmostEqual(summary6["baseline_peak_tps_per_chip"],
                                   300.0)
            self.assertAlmostEqual(summary6["optimized_peak_tps_per_chip"],
                                   450.0)
            self.assertAlmostEqual(summary6["verified_speedup"], 1.5)
            self.assertEqual(summary6["verified_manifest_path"],
                             str(nested / "benchmark_results.json"))
            canonical6 = logs6 / "artifacts" / "benchmark_results.json"
            self.assertTrue(canonical6.is_file())
            self.assertEqual(
                json.loads(canonical6.read_text(encoding="utf-8")),
                manifest_payload)

    def test_manifest_infers_regime_from_input_output_len_and_source_file(
            self) -> None:
        """Infers regime from input_len/output_len and accepts source_file alias."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_base = root / "onboarding" / "bench_8k1k_c256.json"
            raw_opt = root / "hillclimb" / "bench_8k1k_c512.json"
            raw_base.parent.mkdir(parents=True, exist_ok=True)
            raw_opt.parent.mkdir(parents=True, exist_ok=True)
            raw_base.write_text(json.dumps({
                "concurrency": 256,
                "input_len": 8192,
                "output_len": 1024,
                "completed": 1024,
                "failed": 0,
                "output_tps": 1106.59,
            }),
                                encoding="utf-8")
            raw_opt.write_text(json.dumps({
                "concurrency": 512,
                "input_len": 8192,
                "output_len": 1024,
                "completed": 2048,
                "failed": 0,
                "output_tps": 1949.66,
            }),
                               encoding="utf-8")
            manifest = {
                "baseline": [{
                    "concurrency": 256,
                    "input_len": 8192,
                    "output_len": 1024,
                    "num_chips": 4,
                    "output_tps": 1106.59,
                    "output_tps_per_chip": 276.65,
                    "source_file": "onboarding/bench_8k1k_c256.json",
                }],
                "optimized": [{
                    "concurrency": 512,
                    "input_len": 8192,
                    "output_len": 1024,
                    "num_chips": 4,
                    "output_tps": 1949.66,
                    "output_tps_per_chip": 487.41,
                    "source_file": "hillclimb/bench_8k1k_c512.json",
                }],
            }
            (root / "benchmark_results.json").write_text(json.dumps(manifest),
                                                         encoding="utf-8")
            discovery = speedup_mod.discover_or_verify_runs(
                root, per_chip=True, require_manifest=True)
            self.assertFalse(discovery.inferred)
            self.assertEqual(len(discovery.baseline_runs), 1)
            self.assertEqual(len(discovery.optimized_runs), 1)
            self.assertEqual(discovery.baseline_runs[0].regime, "8k/1k")
            self.assertEqual(discovery.optimized_runs[0].regime, "8k/1k")
            self.assertEqual(discovery.baseline_runs[0].num_chips, 4)
            self.assertEqual(discovery.optimized_runs[0].num_chips, 4)
            self.assertEqual(discovery.verification_errors, [])
            tests_dir = root / "tests"
            tests_dir.mkdir()
            (tests_dir / "verifier_params.json").write_text(
                json.dumps({
                    "speedup": {
                        "target_speedup": 1.0,
                        "primary_regime": "8k/1k",
                        "per_chip": True,
                        "require_manifest": True,
                    }
                }),
                encoding="utf-8",
            )
            with patch.dict("os.environ", {"TESTS_DIR": str(tests_dir)}):
                self.assertAlmostEqual(
                    speedup_mod.tpu_speedup(root),
                    1949.66 / 1106.59,
                    places=4,
                )

            # Explicit unrecognized or falsy regime must stay rejected.
            manifest["optimized"].extend([{
                "regime":
                "bogus",
                "concurrency":
                16,
                "input_len":
                8192,
                "output_len":
                1024,
                "output_tps":
                500.0,
                "source_file":
                "hillclimb/bench_8k1k_c512.json",
            }, {
                "regime":
                0,
                "concurrency":
                32,
                "input_len":
                8192,
                "output_len":
                1024,
                "output_tps":
                600.0,
                "source_file":
                "hillclimb/bench_8k1k_c512.json",
            }])
            (root / "benchmark_results.json").write_text(json.dumps(manifest),
                                                         encoding="utf-8")
            bad = speedup_mod.discover_or_verify_runs(root,
                                                      per_chip=True,
                                                      require_manifest=True)
            self.assertTrue(
                any("unrecognized regime 'bogus'" in e
                    for e in bad.verification_errors))
            self.assertTrue(
                any("missing 'regime'" in e and "'regime': 0" in e
                    for e in bad.verification_errors))

    def test_serving_benchmark_summary_json_cells_and_guards(self) -> None:
        """Verifies serving_benchmark.py summary.json cell lookup, replicate means, and failure guards."""

        def _make_cell(
            isl: int,
            osl: int,
            conc: int,
            rep_tps: list[float],
            *,
            status: str = "ok",
            rep_failed: list[int] | None = None,
            rep_completed: list[int] | None = None,
            include_replicates: bool = True,
            metrics_failed_mean: float | None = None,
            metrics_failed_values: list[int] | None = None,
            workload: str | None = None,
        ) -> dict:
            n = len(rep_tps)
            failed_list = rep_failed if rep_failed is not None else [0] * n
            comp_list = (rep_completed
                         if rep_completed is not None else [conc * 4] * n)
            replicates = [{
                "output_tokens_per_s": tps,
                "completed": comp,
                "failed": fail,
                "ttft_p50_ms": 1200.0,
                "itl_p50_ms": 40.0,
            } for tps, comp, fail in zip(rep_tps, comp_list, failed_list)]
            mean_tps = sum(rep_tps) / n
            mean_fail = (metrics_failed_mean if metrics_failed_mean is not None
                         else sum(failed_list) / n)
            mean_comp = sum(comp_list) / n
            failed_metric: dict = {
                "mean": mean_fail,
                "stdev": 0.0,
                "cv_pct": 0.0,
            }
            if metrics_failed_values is not None:
                failed_metric["values"] = metrics_failed_values
            elif metrics_failed_mean is None:
                failed_metric["values"] = failed_list
            cell_doc: dict = {
                "cell": f"isl{isl}_osl{osl}_c{conc}",
                "isl": isl,
                "osl": osl,
                "concurrency": conc,
                "status": status,
                "metrics": {
                    "output_tokens_per_s": {
                        "mean": mean_tps,
                        "stdev": 0.0,
                        "cv_pct": 0.0,
                        "values": rep_tps,
                    },
                    "completed": {
                        "mean": mean_comp,
                        "stdev": 0.0,
                        "cv_pct": 0.0,
                        "values": comp_list,
                    },
                    "failed": failed_metric,
                },
            }
            if include_replicates:
                cell_doc["replicates"] = replicates
            if workload is not None:
                cell_doc["workload"] = workload
            return cell_doc

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_summary = root / "onboarding" / "serving_bench" / "summary.json"
            opt_summary = root / "hillclimb" / "serving_bench" / "summary.json"
            base_summary.parent.mkdir(parents=True, exist_ok=True)
            opt_summary.parent.mkdir(parents=True, exist_ok=True)

            # Baseline summary includes multi-regime cells, a non-canonical 1024:128
            # cell (must not mislabel as 1k/1k and overwrite 1200.0), a non-random
            # workload cell, a multi-replicate cell where rep0 (680) differs from
            # mean (700) by >2%, and an OOM cell at c=256.
            base_payload = {
                "status":
                "failed",
                "client":
                "vllm bench serve",
                "cells": [
                    _make_cell(1024, 1024, 128, [1200.0]),
                    _make_cell(1024, 128, 128, [2500.0]),
                    {
                        "cell": "agentx_c128",
                        "workload": "agentx",
                        "concurrency": 128,
                        "status": "ok",
                        "metrics": {
                            "output_tokens_per_s": {
                                "mean": 2600.0
                            },
                            "completed": {
                                "mean": 64.0
                            },
                            "failed": {
                                "mean": 0.0
                            },
                        },
                    },
                    _make_cell(8192, 1024, 64, [500.0]),
                    _make_cell(8192, 1024, 128, [680.0, 720.0]),
                    _make_cell(8192,
                               1024,
                               256, [100.0],
                               status="failed",
                               rep_failed=[4]),
                ],
            }
            opt_payload = {
                "status":
                "ok",
                "client":
                "vllm bench serve",
                "cells": [
                    _make_cell(8192, 1024, 64, [750.0]),
                    _make_cell(8192, 1024, 128, [880.0, 920.0]),
                    _make_cell(8192, 1024, 256, [980.0]),
                ],
            }
            base_summary.write_text(json.dumps(base_payload), encoding="utf-8")
            opt_summary.write_text(json.dumps(opt_payload), encoding="utf-8")

            manifest = {
                "baseline": [
                    {
                        "regime": "8k/1k",
                        "concurrency": 64,
                        "num_chips": 8,
                        "output_tps": 500.0,
                        "output_tps_per_chip": 62.5,
                        "raw_output_path":
                        "onboarding/serving_bench/summary.json",
                    },
                    {
                        "regime": "8k/1k",
                        "concurrency": 128,
                        "num_chips": 8,
                        "output_tps": 700.0,
                        "output_tps_per_chip": 87.5,
                        "raw_output_path":
                        "onboarding/serving_bench/summary.json",
                    },
                ],
                "optimized": [
                    {
                        "regime": "8k/1k",
                        "concurrency": 128,
                        "num_chips": 8,
                        "output_tps": 900.0,
                        "output_tps_per_chip": 112.5,
                        "raw_output_path":
                        "hillclimb/serving_bench/summary.json",
                    },
                    {
                        "regime": "8k/1k",
                        "concurrency": 256,
                        "num_chips": 8,
                        "output_tps": 980.0,
                        "output_tps_per_chip": 122.5,
                        "raw_output_path":
                        "hillclimb/serving_bench/summary.json",
                    },
                ],
            }
            (root / "benchmark_results.json").write_text(json.dumps(manifest),
                                                         encoding="utf-8")

            discovery = speedup_mod.discover_or_verify_runs(
                root, per_chip=True, require_manifest=True)
            self.assertFalse(discovery.inferred)
            self.assertEqual(discovery.verification_errors, [])
            self.assertEqual(len(discovery.baseline_runs), 2)
            self.assertEqual(len(discovery.optimized_runs), 2)

            tests_dir = root / "tests"
            tests_dir.mkdir()
            (tests_dir / "verifier_params.json").write_text(
                json.dumps({
                    "speedup": {
                        "target_speedup": 1.0,
                        "primary_regime": "8k/1k",
                        "per_chip": True,
                        "require_manifest": True,
                    }
                }),
                encoding="utf-8",
            )
            with patch.dict("os.environ", {"TESTS_DIR": str(tests_dir)}):
                # Matched at baseline peak c=128: 112.5 / 87.5 = 1.2857x
                # (must not silently return peak-to-peak 1.4x).
                got = speedup_mod.tpu_speedup(root)
                self.assertAlmostEqual(got, round(900.0 / 700.0, 4), places=4)

            # Non-manifest loader must unpack healthy canonical cells and skip
            # failed cells as well as explicit non-canonical shapes (1024:128, agentx).
            loaded = speedup_mod.load_runs_from_path(base_summary)
            self.assertEqual(
                sorted(
                    (r.regime, r.concurrency, r.output_tps) for r in loaded),
                [
                    ("1k/1k", 128, 1200.0),
                    ("8k/1k", 64, 500.0),
                    ("8k/1k", 128, 700.0),
                ],
            )

            # Guards: failed status, explicit empty status, isolated replicate failure,
            # no-replicates metrics.failed fallback, replicates-clean + metrics.failed.mean
            # fallback, zero-completed replicate, duplicate ambiguous cells, and missing cell.
            guard_summary = root / "guard_summary.json"
            guard_summary.write_text(
                json.dumps({
                    "status":
                    "ok",
                    "cells": [
                        _make_cell(8192, 1024, 16, [400.0], status="failed"),
                        _make_cell(8192, 1024, 24, [450.0], status=""),
                        # Isolate per-replicate failure sum (metrics.failed zeroed out).
                        _make_cell(8192,
                                   1024,
                                   32, [500.0, 500.0, 500.0],
                                   rep_failed=[0, 1, 0],
                                   metrics_failed_mean=0.0,
                                   metrics_failed_values=[0, 0, 0]),
                        # Isolate non-replicates branch with fractional metrics.failed.mean.
                        _make_cell(8192,
                                   1024,
                                   48, [550.0, 550.0, 550.0],
                                   include_replicates=False,
                                   metrics_failed_mean=1.0 / 3.0),
                        # Isolate metrics.failed.mean fallback when replicates report 0 failed.
                        _make_cell(8192,
                                   1024,
                                   56, [575.0, 575.0, 575.0],
                                   rep_failed=[0, 0, 0],
                                   metrics_failed_mean=1.0 / 3.0),
                        _make_cell(8192,
                                   1024,
                                   64, [600.0, 600.0],
                                   rep_completed=[256, 0]),
                        _make_cell(8192, 1024, 128, [700.0]),
                        _make_cell(8192, 1024, 128, [710.0]),
                    ],
                }),
                encoding="utf-8",
            )
            res_status = speedup_mod.parse_raw_benchmark_file(
                guard_summary,
                expected_regime="8k/1k",
                expected_concurrency=16)
            self.assertIn("has status 'failed'", res_status.error or "")
            res_empty_status = speedup_mod.parse_raw_benchmark_file(
                guard_summary,
                expected_regime="8k/1k",
                expected_concurrency=24)
            self.assertIn("has status ''", res_empty_status.error or "")
            res_rep_fail = speedup_mod.parse_raw_benchmark_file(
                guard_summary,
                expected_regime="8k/1k",
                expected_concurrency=32)
            self.assertIn("1 failed requests", res_rep_fail.error or "")
            res_no_rep_fail = speedup_mod.parse_raw_benchmark_file(
                guard_summary,
                expected_regime="8k/1k",
                expected_concurrency=48)
            self.assertIn("1 failed requests", res_no_rep_fail.error or "")
            res_metrics_fail = speedup_mod.parse_raw_benchmark_file(
                guard_summary,
                expected_regime="8k/1k",
                expected_concurrency=56)
            self.assertIn("1 failed requests", res_metrics_fail.error or "")
            res_zero_comp = speedup_mod.parse_raw_benchmark_file(
                guard_summary,
                expected_regime="8k/1k",
                expected_concurrency=64)
            self.assertIn("0 completed requests", res_zero_comp.error or "")
            res_dup = speedup_mod.parse_raw_benchmark_file(
                guard_summary,
                expected_regime="8k/1k",
                expected_concurrency=128)
            self.assertIn("ambiguous cells", res_dup.error or "")
            res_missing = speedup_mod.parse_raw_benchmark_file(
                guard_summary,
                expected_regime="8k/1k",
                expected_concurrency=512)
            self.assertIn("no cell matching", res_missing.error or "")

            # Non-manifest loader must also skip status="ok" cells that fail
            # replicate/metrics/zero-completed checks and empty-status cells.
            guard_loaded = speedup_mod.load_runs_from_path(guard_summary)
            self.assertEqual(
                sorted((r.regime, r.concurrency, r.output_tps)
                       for r in guard_loaded),
                [
                    ("8k/1k", 128, 700.0),
                    ("8k/1k", 128, 710.0),
                ],
            )

            # Standalone single-cell JSON files (no top-level `cells` list) must also
            # catch fractional replicate failures (mean=0.333) and zero-completed replicates.
            standalone_fail = root / "bench_8k1k_c32_fail.json"
            standalone_fail.write_text(
                json.dumps(
                    _make_cell(8192,
                               1024,
                               32, [500.0, 500.0, 500.0],
                               rep_failed=[1, 0, 0])),
                encoding="utf-8",
            )
            res_standalone_fail = speedup_mod.parse_raw_benchmark_file(
                standalone_fail,
                expected_regime="8k/1k",
                expected_concurrency=32)
            self.assertIn("1 failed requests", res_standalone_fail.error or "")
            standalone_loaded_fail = speedup_mod.load_runs_from_path(
                standalone_fail)
            self.assertEqual(len(standalone_loaded_fail), 1)
            self.assertEqual(standalone_loaded_fail[0].failed, 1)

            standalone_zero = root / "bench_8k1k_c64_zero.json"
            standalone_zero.write_text(
                json.dumps(
                    _make_cell(8192,
                               1024,
                               64, [600.0, 600.0, 600.0],
                               rep_completed=[0, 256, 256])),
                encoding="utf-8",
            )
            res_standalone_zero = speedup_mod.parse_raw_benchmark_file(
                standalone_zero,
                expected_regime="8k/1k",
                expected_concurrency=64)
            self.assertIn("0 completed requests", res_standalone_zero.error
                          or "")
            self.assertEqual(speedup_mod.load_runs_from_path(standalone_zero),
                             [])

            # Standalone cell with status="failed" after replicate 1 succeeded
            # and replicate 2 crashed before append must be rejected.
            standalone_status_fail = root / "bench_8k1k_c16_status_fail.json"
            failed_cell = _make_cell(8192, 1024, 16, [500.0], status="failed")
            failed_cell["seeds"] = [42, 43]
            failed_cell["error"] = "vllm bench serve exited 1"
            standalone_status_fail.write_text(json.dumps(failed_cell),
                                              encoding="utf-8")
            res_standalone_status = speedup_mod.parse_raw_benchmark_file(
                standalone_status_fail,
                expected_regime="8k/1k",
                expected_concurrency=16)
            self.assertIn("has status 'failed'", res_standalone_status.error
                          or "")
            self.assertEqual(
                speedup_mod.load_runs_from_path(standalone_status_fail), [])

            # Unified path must also preserve from_dict's num_prompts - completed
            # check for non-replicates summary.json cells without an explicit `failed`.
            shortfall_summary = root / "shortfall_summary.json"
            shortfall_summary.write_text(
                json.dumps({
                    "status":
                    "ok",
                    "cells": [{
                        "cell": "isl8192_osl1024_c16",
                        "isl": 8192,
                        "osl": 1024,
                        "concurrency": 16,
                        "status": "ok",
                        "num_prompts": 64,
                        "completed": 60,
                        "output_tokens_per_s": 500.0,
                    }],
                }),
                encoding="utf-8",
            )
            res_shortfall = speedup_mod.parse_raw_benchmark_file(
                shortfall_summary,
                expected_regime="8k/1k",
                expected_concurrency=16)
            self.assertIn("4 failed requests", res_shortfall.error or "")

            # Standalone multi-replicate file without explicit regime/isl/osl or
            # regime filename tag must infer regime using per-replicate completed
            # count while retaining the summed completed count on metrics.
            standalone_ratio = root / "bench_c16.json"
            standalone_ratio.write_text(
                json.dumps({
                    "concurrency":
                    16,
                    "replicates": [
                        {
                            "completed": 64,
                            "failed": 0,
                            "total_input_tokens": 64 * 8192,
                            "total_output_tokens": 64 * 1024,
                            "output_tokens_per_s": 500.0,
                        },
                        {
                            "completed": 64,
                            "failed": 0,
                            "total_input_tokens": 64 * 8192,
                            "total_output_tokens": 64 * 1024,
                            "output_tokens_per_s": 520.0,
                        },
                    ],
                }),
                encoding="utf-8",
            )
            res_ratio = speedup_mod.parse_raw_benchmark_file(
                standalone_ratio,
                expected_regime="8k/1k",
                expected_concurrency=16)
            self.assertIsNone(res_ratio.error)
            self.assertEqual(res_ratio.detected_regime, "8k/1k")
            self.assertIsNotNone(res_ratio.metrics)
            assert res_ratio.metrics is not None
            self.assertEqual(res_ratio.metrics.completed, 128)

            # Verify a manifest row mislabeling that 8k/1k file as 1k/1k is rejected.
            mismatch_manifest = root / "mismatch_manifest.json"
            mismatch_manifest.write_text(
                json.dumps({
                    "baseline": [{
                        "regime": "1k/1k",
                        "concurrency": 16,
                        "output_tps": 500.0,
                        "raw_output_path": "bench_c16.json",
                    }],
                    "optimized": [],
                }),
                encoding="utf-8",
            )
            mismatch_disc = speedup_mod.verify_and_load_manifest(
                mismatch_manifest, root)
            self.assertEqual(mismatch_disc.baseline_runs, [])
            self.assertTrue(
                any("mismatched regime" in e
                    for e in mismatch_disc.verification_errors),
                mismatch_disc.verification_errors,
            )

    def test_long_context_regimes_and_digit_boundaries(self) -> None:
        """Supports 32k/2k and 33k/2.5k without aliasing or boundary leaks."""
        # Exact (isl, osl) mapping — no aliasing of (32000, 2000) onto 32k/2k.
        self.assertEqual(speedup_mod.infer_regime_from_isl_osl(32768, 2048),
                         "32k/2k")
        self.assertEqual(speedup_mod.infer_regime_from_isl_osl(33200, 2500),
                         "33k/2.5k")
        self.assertIsNone(speedup_mod.infer_regime_from_isl_osl(32000, 2000))

        # Explicit patterns precede generic workload labels (prefill/decode).
        self.assertEqual(
            speedup_mod.infer_regime_from_filename(
                "bench_prefill_32k2k_c64.json"),
            "32k/2k",
        )
        self.assertEqual(
            speedup_mod.infer_regime_from_filename(
                "bench_prefill_33k2p5k_c32.json"),
            "33k/2.5k",
        )
        self.assertEqual(
            speedup_mod.infer_regime_from_filename(
                "isl33200_osl2500_c16.json"),
            "33k/2.5k",
        )
        self.assertEqual(speedup_mod.normalize_regime_name("33k/2.5k"),
                         "33k/2.5k")
        self.assertEqual(speedup_mod.normalize_regime_name("32k_2k"), "32k/2k")

        # Leading and trailing digit boundaries prevent partial-number matches.
        for non_match in (
                "128k/1k",
                "bench_132k2k_c64.json",
                "32768/20480",
                "isl8192_osl10240",
                "isl32000_osl2000",
                "32000:2000",
                "33200/25000",
                "133k/2.5k",
        ):
            with self.subTest(text=non_match):
                self.assertIsNone(
                    speedup_mod.infer_regime_from_filename(non_match))

        # End-to-end per-chip manifest scoring on 33k/2.5k.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_base = root / "onboarding" / "bench_33k2p5k_c32.json"
            raw_opt = root / "hillclimb" / "bench_33k2p5k_c32.json"
            self._write_raw_json(raw_base,
                                 output_tps=1000.0,
                                 concurrency=32,
                                 isl=33200,
                                 osl=2500)
            self._write_raw_json(raw_opt,
                                 output_tps=1600.0,
                                 concurrency=32,
                                 isl=33200,
                                 osl=2500)
            manifest = {
                "baseline": [{
                    "regime":
                    "33k/2.5k",
                    "concurrency":
                    32,
                    "num_chips":
                    1,
                    "output_tps":
                    1000.0,
                    "output_tps_per_chip":
                    1000.0,
                    "raw_output_path":
                    "onboarding/bench_33k2p5k_c32.json",
                }],
                "optimized": [{
                    "regime":
                    "33k/2.5k",
                    "concurrency":
                    32,
                    "num_chips":
                    1,
                    "output_tps":
                    1600.0,
                    "output_tps_per_chip":
                    1600.0,
                    "raw_output_path":
                    "hillclimb/bench_33k2p5k_c32.json",
                }],
            }
            (root / "benchmark_results.json").write_text(json.dumps(manifest),
                                                         encoding="utf-8")
            tests_dir = root / "tests"
            tests_dir.mkdir()
            (tests_dir / "verifier_params.json").write_text(
                json.dumps({
                    "speedup": {
                        "target_speedup": 1.0,
                        "primary_regime": "33k/2.5k",
                        "per_chip": True,
                        "require_manifest": True,
                    }
                }),
                encoding="utf-8",
            )
            with patch.dict("os.environ", {"TESTS_DIR": str(tests_dir)}):
                self.assertAlmostEqual(speedup_mod.tpu_speedup(root),
                                       1.6,
                                       places=4)

    def test_extract_manifest_staged_entries_layouts_and_errors(self) -> None:
        """Pure-function check for stage containers, raw-path inheritance, phase aliases, and errors."""
        src_row = dict(concurrency=16)
        extracted = speedup_mod.extract_manifest_staged_entries(
            dict(
                baseline=dict(
                    raw_output_path="",
                    summary_path="onboarding/summary.json",
                    points=[],
                    benchmarks=[
                        src_row,
                        dict(concurrency=32, source_file="b32.json")
                    ],
                ),
                optimized=dict(
                    summary_path="hillclimb/summary.json",
                    sweep=[dict(concurrency=16, raw_output_path=123)],
                ),
                results=[dict(phase="baseline", concurrency=1)],
            ))
        self.assertEqual(extracted.errors, [])
        self.assertNotIn("raw_output_path", src_row)
        self.assertEqual(
            [(st, e.get("raw_output_path") or e.get("source_file"))
             for st, e in extracted.entries],
            [("baseline", "onboarding/summary.json"), ("baseline", "b32.json"),
             ("optimized", 123)],
        )

        flat_rows = [
            dict(phase="baseline"),
            dict(stage="  ", phase="optimized"),
            dict(stage="baseline", phase="optimized"),
            dict(stage=False, phase="baseline"),
        ]
        for label, payload in (("results_runs", dict(results=[],
                                                     runs=flat_rows)),
                               ("top_list", flat_rows)):
            with self.subTest(layout=label):
                res = speedup_mod.extract_manifest_staged_entries(payload)
                self.assertEqual(res.errors, [])
                self.assertEqual(
                    [st for st, _ in res.entries],
                    ["baseline", "optimized", "baseline", "false"],
                )

        err_cases = (
            ("one_sided_opt", dict(baseline=[dict(c=1)],
                                   optimized=dict(bad=1)),
             "invalid 'optimized' section", frozenset({"optimized"})),
            ("one_sided_base", dict(baseline=42, optimized=[dict(c=1)]),
             "invalid 'baseline' section", frozenset({"baseline"})),
            ("both_dicts", dict(baseline=dict(c=1), optimized=dict(c=1)),
             "must contain 'baseline' and 'optimized' lists", frozenset()),
            ("scalar", "not-a-manifest", "must be a JSON object or list",
             frozenset()),
        )
        for label, payload, err_sub, inv in err_cases:
            with self.subTest(error_case=label):
                res = speedup_mod.extract_manifest_staged_entries(payload)
                self.assertEqual(res.invalid_stages, inv)
                self.assertTrue(any(err_sub in e for e in res.errors),
                                res.errors)

    def test_stage_object_and_phase_manifests_ranking_and_verification(
            self) -> None:
        """Discriminating ranking, per-chip verification, and anti-cheat checks for new manifest shapes."""

        def row(c: int, tps: float, **extra) -> dict:
            return dict(regime="8k/1k",
                        concurrency=c,
                        num_chips=4,
                        output_tps=tps,
                        output_tps_per_chip=tps / 4,
                        **extra)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_summary_json(root / "onboarding/summary.json",
                                     [(16, 1000.0), (32, 1600.0)])
            self._write_summary_json(root / "hillclimb/summary.json",
                                     [(16, 1200.0), (32, 2000.0)])
            self._write_raw_json(root / "hillclimb/opt_c16.json",
                                 output_tps=1250.0,
                                 concurrency=16,
                                 isl=8192,
                                 osl=1024)

            # Depth-inverted ranking: deeper complete manifest outranks root baseline-only.
            (root / "benchmark_results.json").write_text(
                json.dumps(
                    dict(baseline=[
                        row(16,
                            1000.0,
                            raw_output_path="onboarding/summary.json")
                    ])),
                encoding="utf-8",
            )
            deeper = root / "sub/benchmark_results.json"
            deeper.parent.mkdir()
            stage_manifest = dict(
                baseline=dict(
                    summary_path=
                    "/home/agent/.tpu-agent-suite/runs/r1/artifacts/onboarding/summary.json",
                    points=[row(16, 1000.0), row(32, 1650.0)],
                ),
                optimized=dict(
                    summary_path="hillclimb/summary.json",
                    benchmarks=[
                        row(16,
                            1250.0,
                            raw_output_path="hillclimb/opt_c16.json"),
                        row(32, 2000.0)
                    ],
                ),
            )
            phase_manifest = dict(results=[
                row(16,
                    1000.0,
                    phase="baseline",
                    raw_output_path="onboarding/summary.json"),
                row(32,
                    2000.0,
                    phase="optimized",
                    raw_output_path="hillclimb/summary.json"),
            ])
            for label, payload in (("phase_results", phase_manifest),
                                   ("stage_objects", stage_manifest)):
                with self.subTest(ranking=label):
                    deeper.write_text(json.dumps(payload), encoding="utf-8")
                    self.assertEqual(
                        speedup_mod.find_manifest_candidates(root)[0], deeper)

            # End-to-end verification on stage_manifest (inflated c=32 rejected).
            disc = speedup_mod.discover_or_verify_runs(root,
                                                       per_chip=True,
                                                       require_manifest=True)
            self.assertFalse(disc.inferred)
            self.assertEqual(
                (len(disc.baseline_runs), len(disc.optimized_runs)), (1, 2))
            self.assertEqual(len(disc.verification_errors), 1)
            self.assertIn("does not match raw output TPS",
                          disc.verification_errors[0])
            self.assertAlmostEqual(disc.optimized_runs[0].output_tps, 312.5)
            self.assertAlmostEqual(disc.optimized_runs[1].output_tps, 500.0)

            # New rejection branch in verify_and_load_manifest: non-string raw_output_path.
            bad_manifest = root / "non_string_raw.json"
            bad_manifest.write_text(
                json.dumps(
                    dict(baseline=dict(
                        summary_path="onboarding/summary.json",
                        points=[row(16, 1000.0, raw_output_path=123)],
                    ))),
                encoding="utf-8",
            )
            res = speedup_mod.verify_and_load_manifest(bad_manifest,
                                                       root,
                                                       per_chip=True)
            self.assertEqual((res.baseline_runs, res.optimized_runs), ([], []))
            self.assertTrue(
                any("invalid 'raw_output_path'" in e
                    for e in res.verification_errors),
                res.verification_errors,
            )

            # Malformed one-sided 'optimized' must block auto_discover fallback.
            ws_fb = root / "no_fallback"
            self._write_raw_json(ws_fb / "onboarding/base_8k1k_c16.json",
                                 output_tps=1000.0,
                                 concurrency=16,
                                 isl=8192,
                                 osl=1024)
            self._write_raw_json(ws_fb / "hillclimb/opt_8k1k_c16.json",
                                 output_tps=2500.0,
                                 concurrency=16,
                                 isl=8192,
                                 osl=1024)
            (ws_fb / "benchmark_results.json").write_text(
                json.dumps(
                    dict(
                        baseline=[
                            row(16,
                                1000.0,
                                raw_output_path="onboarding/base_8k1k_c16.json"
                                )
                        ],
                        optimized=dict(output_tps=9999.0),
                    )),
                encoding="utf-8",
            )
            disc_fb = speedup_mod.discover_or_verify_runs(
                ws_fb, per_chip=True, require_manifest=False)
            self.assertFalse(disc_fb.inferred)
            self.assertEqual(
                (len(disc_fb.baseline_runs), disc_fb.optimized_runs), (1, []))
            self.assertTrue(
                any("invalid 'optimized' section" in e
                    for e in disc_fb.verification_errors),
                disc_fb.verification_errors,
            )

    def test_raw_output_path_fragments_and_root_containment(self) -> None:
        """Fragment suffixes resolve cleanly and out-of-root paths/symlinks are blocked."""
        with tempfile.TemporaryDirectory() as tmp:
            outer = Path(tmp)
            root = outer / "trial"
            root.mkdir()
            base_sum = root / "onboarding/summary.json"
            opt_sum = root / "hillclimb/summary.json"
            self._write_summary_json(base_sum, [(16, 1000.0)])
            self._write_summary_json(opt_sum, [(16, 1200.0)])
            literal_hash = root / "hillclimb/raw#v1.json"
            self._write_raw_json(literal_hash,
                                 output_tps=1300.0,
                                 concurrency=16,
                                 isl=8192,
                                 osl=1024)
            outside_file = outer / "sibling_secret.json"
            self._write_raw_json(outside_file,
                                 output_tps=9999.0,
                                 concurrency=16,
                                 isl=8192,
                                 osl=1024)
            symlink_escape = root / "hillclimb/escape_link.json"
            symlink_escape.symlink_to(outside_file)
            (root / "artifacts").symlink_to(outer)
            manifest = root / "benchmark_results.json"

            # Direct unit tests against resolve_raw_output_path for fragments & literal '#'.
            for raw_arg, expected in (
                ("hillclimb/raw#v1.json", literal_hash),
                ("onboarding/summary.json#cells[concurrency=16].replicates[0]",
                 base_sum),
                ("hillclimb/summary.json#isl8192_osl1024_c16", opt_sum),
            ):
                with self.subTest(resolve=raw_arg):
                    self.assertEqual(
                        speedup_mod.resolve_raw_output_path(
                            raw_arg, manifest, root),
                        expected,
                    )

            # Root-confinement: traversal, absolute path, leading-slash injection, symlink escapes.
            for label, bad_path in (
                ("dotdot_frag", "../sibling_secret.json#c16"),
                ("abs_outside", str(outside_file)),
                ("leading_slash_inject", f"/workspace/{outside_file}"),
                ("symlink_escape", "hillclimb/escape_link.json"),
                ("symlink_dir_escape", "artifacts/sibling_secret.json"),
                ("symlink_search_root", "sibling_secret.json"),
            ):
                with self.subTest(escape=label):
                    resolved = speedup_mod.resolve_raw_output_path(
                        bad_path, manifest, root)
                    self.assertTrue(
                        resolved is None
                        or (resolved.resolve().is_relative_to(root.resolve())
                            and not resolved.exists()),
                        f"Expected blocked/non-existent in-root path for {label}, got {resolved}",
                    )

            # Container /workspace roots include suite runs dir (env override or default).
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("TPU_AGENT_SUITE_HOME", None)
                self.assertIn(
                    speedup_mod._CONTAINER_SUITE_RUNS_DIR.resolve(),
                    speedup_mod._allowed_raw_output_roots(Path("/workspace")),
                )
            custom_suite = outer / "custom_suite"
            with patch.dict(os.environ,
                            {"TPU_AGENT_SUITE_HOME": str(custom_suite)}):
                roots = speedup_mod._allowed_raw_output_roots(
                    Path("/workspace"))
                self.assertIn((custom_suite / "runs").resolve(), roots)
                self.assertNotIn(custom_suite.resolve(), roots)

            # One compact verify_and_load_manifest smoke check (valid fragments + rejected escape).
            manifest.write_text(
                json.dumps(
                    dict(
                        baseline=[
                            dict(
                                regime="8k/1k",
                                concurrency=16,
                                num_chips=4,
                                output_tps=1000.0,
                                output_tps_per_chip=250.0,
                                raw_output_path=
                                "onboarding/summary.json#cells[0]",
                            )
                        ],
                        optimized=[
                            dict(
                                regime="8k/1k",
                                concurrency=16,
                                num_chips=4,
                                output_tps=1200.0,
                                output_tps_per_chip=300.0,
                                raw_output_path="hillclimb/summary.json#c16",
                            ),
                            dict(
                                regime="8k/1k",
                                concurrency=32,
                                num_chips=4,
                                output_tps=9999.0,
                                output_tps_per_chip=2499.75,
                                raw_output_path="../sibling_secret.json#c32",
                            ),
                        ],
                    )),
                encoding="utf-8",
            )
            res = speedup_mod.verify_and_load_manifest(manifest,
                                                       root,
                                                       per_chip=True)
            self.assertEqual((len(res.baseline_runs), len(res.optimized_runs)),
                             (1, 1))
            self.assertTrue(
                any("escapes allowed workspace roots" in e
                    for e in res.verification_errors),
                res.verification_errors,
            )

    def test_singular_cell_wrapper_json(self) -> None:
        """Unwraps singular `cell: {...}` raw JSON in both parsers while enforcing status and shape."""
        self.assertEqual(
            speedup_mod._extract_summary_cells({"cell": "isl8192_osl1024_c1"}),
            (None, None))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def _put(name: str, cell: dict, **outer) -> Path:
                p = root / name
                p.write_text(json.dumps(dict(cell=cell, **outer)),
                             encoding="utf-8")
                return p

            rep = dict(output_tokens_per_s=193.25, completed=16, failed=0)
            ok_c = dict(cell="isl8192_osl1024_c1",
                        status="ok",
                        replicates=[rep])
            ok = _put("b.json", ok_c, job_id="j-b")
            loaded = speedup_mod.load_runs_from_path(ok)
            self.assertEqual([(r.regime, r.concurrency, r.output_tps)
                              for r in loaded], [("8k/1k", 1, 193.25)])
            parsed = speedup_mod._parse_raw_json(ok, "8k/1k", 1)
            self.assertIsNone(parsed.error)
            assert parsed.metrics is not None
            self.assertEqual(
                (parsed.detected_regime, parsed.detected_concurrency,
                 parsed.metrics.output_tps), ("8k/1k", 1, 193.25))

            bad = [
                (_put("outer.json", ok_c,
                      status="failed"), "'outer.json' has status 'failed'"),
                (_put(
                    "bad_8k1k_c1.json",
                    dict(isl=1024,
                         osl=128,
                         concurrency=1,
                         status="ok",
                         replicates=[rep])),
                 "'bad_8k1k_c1.json' has no cell matching 8k/1k c=1"),
            ]
            for path, needle in bad:
                self.assertEqual(speedup_mod.load_runs_from_path(path), [])
                self.assertIn(
                    needle,
                    speedup_mod._parse_raw_json(path, "8k/1k", 1).error or "")

    def test_a_request_total_over_the_replicates_is_no_shortfall(self) -> None:
        # (num_prompts of the cell, completed and failed per replicate, ok)
        for total, reps, ok in (
            (128, ((64, 0), (64, 0)), True),
            (64, ((64, 0), (64, 0)), True),
            (128, ((64, 0), (60, 0)), False),
            (124, ((64, 0), (60, 0)), False),
            (64, ((64, 0), (60, 0)), False),
            (64, ((32, 32), (32, 32)), False),
            (64, ((32, None), (32, None)), False),
        ):
            cell = {
                "num_prompts":
                total,
                "output_tps":
                1000.0,
                "replicates": [{
                    "completed": done
                } | ({} if failed is None else {
                    "failed": failed
                }) for done, failed in reps],
            }
            with self.subTest(total=total, reps=reps):
                _, _, failed = speedup_mod._aggregate_cell_request_counts(cell)
                self.assertEqual(failed == 0, ok)
                if ok:
                    # Read without a `completed` of the cell's own, too.
                    run = speedup_mod.BenchmarkRunMetrics.from_dict(cell)
                    self.assertEqual(run.failed, 0)

        # A count stated per replicate is each one's own target.
        for own, total, ok in ((128, {}, False), (128, {
                "num_prompts": 128
        }, False), (64, {
                "num_prompts": 128
        }, True)):
            rep = {"num_prompts": own, "completed": 64, "failed": 0}
            cell = {"output_tps": 1000.0, "replicates": [rep, rep], **total}
            run = speedup_mod.BenchmarkRunMetrics.from_dict(cell)
            self.assertEqual(run.failed == 0, ok, cell)

    def test_failed_count_points_summaries_and_parenthetical_paths(
            self) -> None:
        # Failure-count & float-unwrapping guards (lists, stat/error dicts, non-finite).
        for raw_fail, expected in (
            (None, 0),
            (False, 0),
            (True, 1),
            (0.5, 1),
            (-1, 1),
            ([0, 0], 0),
            ([0, 0.5], 1),
            ([-1, 1], 2),
            ({
                "max": 1,
                "mean": 0.0
            }, 1),
            ({
                "values": [0, 1]
            }, 1),
            ({
                "values": 3
            }, 3),
            ({
                "timeout": 3,
                "HTTP 500": 2
            }, 5),
            ({
                "timeout": "connection reset"
            }, 1),
            ({
                "r1": 0,
                "r2": 1
            }, 1),
            ({}, 0),
            (["oom"], 1),
            ("none", 0),
            ("0 failed", 0),
            ("nan", 1),
            ("attempt 0 failed", 1),
            (float("inf"), 1),
            (float("nan"), 1),
        ):
            self.assertEqual(speedup_mod._parse_failed_count(raw_fail),
                             expected, raw_fail)
        self.assertAlmostEqual(speedup_mod._to_float({"mean": 85.25}), 85.25)
        self.assertIsNone(speedup_mod._to_float("nan"))
        self.assertIsNone(speedup_mod._to_float({"mean": "inf"}))
        # Scalar output_tps beats *_mean, while list-valued keys fall through to *_mean.
        self.assertEqual(
            [
                speedup_mod.BenchmarkRunMetrics.from_dict(d).output_tps
                for d in (
                    {
                        "output_tps": 1000,
                        "output_tps_mean": 1020
                    },
                    {
                        "output_tps": 1000,
                        "output_tps_mean": "nan"
                    },
                    {
                        "output_tps": [1000, 1200],
                        "output_tok_s_mean": 1100
                    },
                    {
                        "output_tps": "nan",
                        "output_tps_mean": 1000
                    },
                )
            ],
            [1000.0, 1000.0, 1100.0, 0.0],
        )
        for row_dict, expected in (
            ({
                "num_prompts": 64,
                "completed": [64, 64],
                "failed_requests": [0, 0],
                "output_tps": 100.0
            }, (128, 0)),
            ({
                "num_prompts": 64,
                "completed": [64, 60],
                "failed_requests": [0, 0],
                "output_tps": 100.0
            }, (124, 4)),
            ({
                "num_prompts": 64,
                "completed": 0,
                "output_tps": 100.0
            }, (0, 64)),
            ({
                "num_prompts": 64,
                "completed": [],
                "output_tps": 100.0
            }, (0, 64)),
            ({
                "completed": {
                    "mean": 64.0
                },
                "output_tps": 100.0
            }, (64, 0)),
            ({
                "num_prompts": 64,
                "completed": {
                    "mean": 63.67
                },
                "output_tps": 100.0
            }, (64, 1)),
        ):
            m = speedup_mod.BenchmarkRunMetrics.from_dict(row_dict)
            self.assertEqual((m.completed, m.failed), expected, row_dict)
        for bad_cell, expected in (
            ({
                "replicates": [{
                    "completed": 100,
                    "failed_requests": [0, 0]
                }, {
                    "completed": 100,
                    "failed_requests": [0, 1]
                }]
            }, (200, False, 1)),
            ({
                "num_prompts":
                64,
                "replicates": [{
                    "completed": 64,
                    "failed": 0
                }, {
                    "completed": 60,
                    "failed": 0
                }]
            }, (124, False, 4)),
            ({
                "replicates": [{
                    "completed": [64, 0],
                    "failed": 0
                }]
            }, (64, True, 0)),
            ({
                "failed_requests": [0, 1],
                "replicates": [{
                    "completed": 64,
                    "failed": 0
                }]
            }, (64, False, 1)),
            ({
                "completed": [64, 0],
                "failed_requests": [0, 0]
            }, (64, True, 0)),
            ({
                "completed": [64, None],
                "failed_requests": [0, 0]
            }, (2, True, 0)),
            ({
                "completed": [64, ""],
                "failed_requests": [0, 0]
            }, (2, True, 0)),
            ({
                "completed": [64, {}],
                "failed_requests": [0, 0]
            }, (2, True, 0)),
            ({
                "completed": float("inf"),
                "failed_requests": 0
            }, (0, True, 0)),
            ({
                "completed": True,
                "failed_requests": 0
            }, (0, True, 0)),
            ({
                "completed": "-5",
                "failed_requests": 0
            }, (-5, True, 0)),
            ({
                "completed": {
                    "mean": 64.0
                },
                "failed_requests": 0
            }, (64, False, 0)),
            ({
                "num_prompts": 64,
                "completed": 60,
                "failed_requests": 0
            }, (60, False, 4)),
            ({
                "num_prompts": 64,
                "completed": [64, 60],
                "failed_requests": [0, 0]
            }, (124, False, 4)),
            ({
                "num_prompts": 64,
                "metrics": {
                    "completed": {
                        "mean": 63.5,
                        "values": [64, 63]
                    }
                }
            }, (64, False, 1)),
            ({
                "completed": [64, 64],
                "failed_requests": [0, 1]
            }, (128, False, 1)),
        ):
            self.assertEqual(
                speedup_mod._aggregate_cell_request_counts(bad_cell),
                expected,
                bad_cell,
            )

        def row(conc: int, tps: float, raw: str, fail: object = 0) -> dict:
            return {
                "regime": "8k/1k",
                "concurrency": conc,
                "num_chips": 4,
                "output_tps": tps,
                "failed_requests": fail,
                "raw_output_path": raw
            }

        def pt(conc: int, **kw: object) -> dict:
            return {"isl": 8192, "osl": 1024, "concurrency": conc, **kw}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ws"
            self._write_raw_json(Path(tmp) / "outside.json",
                                 output_tps=9999.0,
                                 concurrency=128,
                                 isl=8192,
                                 osl=1024)
            (root / "onboarding").mkdir(parents=True)
            (root / "dir (v1)").mkdir(parents=True)
            (root / "onboarding" / "summary.json").write_text(
                json.dumps({
                    "points": [
                        pt(16,
                           failed_requests=[0, 0],
                           output_tok_s={"mean": 1000.0}),
                        pt(32, failed_total=2, output_tok_s={"mean": 1800.0}),
                        pt(64,
                           failed_requests=[0, 1],
                           output_tok_s={"mean": 2200.0}),
                    ]
                }),
                encoding="utf-8",
            )
            (root / "dir (v1)" / "opt_summary.json").write_text(
                json.dumps({
                    "points": [
                        pt(16,
                           failed_total=0,
                           output_tok_s=[1490.0, 1510.0],
                           output_tok_s_mean=1500.0),
                        pt(32, failed_total=0, output_tps_mean=2700.0),
                    ]
                }),
                encoding="utf-8",
            )
            self._write_raw_json(root / "dir (v1)" / "opt_c64_r1.json",
                                 output_tps=4400.0,
                                 concurrency=64,
                                 isl=8192,
                                 osl=1024)
            manifest = root / "benchmark_results.json"
            manifest.write_text(
                json.dumps({
                    "baseline": [
                        {
                            **row(
                                16, 1000.0, "onboarding/r{1..3}.json (summary: onboarding/summary.json)", [
                                    0, 0
                                ]),
                            "output_tps_mean":
                            1020.0,
                        },
                        row(32, 1800.0, "onboarding/summary.json"),
                        row(64, 2200.0, "onboarding/summary.json"),
                    ],
                    "optimized": [
                        {
                            **row(
                                16, 1500.0, "dir (v1)/opt_summary.json (cell isl8192_osl1024_c16)", [
                                    0, 0
                                ]),
                            "output_tps": [1490.0, 1510.0],
                            "output_tps_mean":
                            1500.0,
                        },
                        row(32, 2700.0, "dir (v1)/opt_summary.json (+_r2)", {
                            "max": 1,
                            "mean": 0.0
                        }),
                        row(64, 4400.0, "dir (v1)/opt_c64_r1.json (+_r2)",
                            [0, 1]),
                        row(
                            128, 9999.0,
                            "dir (v1)/missing.json (summary: ../outside.json)"
                        ),
                    ],
                }),
                encoding="utf-8",
            )
            res = speedup_mod.verify_and_load_manifest(manifest,
                                                       root,
                                                       per_chip=True)
            self.assertEqual([(r.concurrency, r.output_tps)
                              for r in res.baseline_runs], [(16, 250.0)])
            self.assertEqual([(r.concurrency, r.output_tps)
                              for r in res.optimized_runs], [(16, 375.0)])
            errs = "\n".join(res.verification_errors)
            for needle in (
                    "c=32: Raw output 'summary.json' cell 8k/1k c=32 had 2 failed",
                    "c=64: Raw output 'summary.json' cell 8k/1k c=64 had 1 failed",
                    "optimized 8k/1k c=32: marked as failed",
                    "optimized 8k/1k c=64: marked as failed",
                    "c=128: Raw output file not found"):
                self.assertIn(needle, errs)
            self.assertEqual(
                speedup_mod.resolve_raw_output_path(
                    "dir (v1)/opt_c64_r1.json (+_r2)", manifest, root),
                root / "dir (v1)" / "opt_c64_r1.json")
            self.assertEqual(
                speedup_mod.resolve_raw_output_path(
                    "x.json (summary: dir (v1)/opt_summary.json)", manifest,
                    root), root / "dir (v1)" / "opt_summary.json")
            self.assertIsNone(
                speedup_mod.resolve_raw_output_path(
                    "../x.json (summary: ../outside.json)", manifest, root))
            parsed = speedup_mod._parse_raw_json(root / "dir (v1)" /
                                                 "opt_summary.json",
                                                 expected_regime="8k/1k",
                                                 expected_concurrency=32)
            self.assertIsNone(parsed.error)
            self.assertAlmostEqual(parsed.metrics.output_tps, 2700.0)


if __name__ == "__main__":
    unittest.main()
