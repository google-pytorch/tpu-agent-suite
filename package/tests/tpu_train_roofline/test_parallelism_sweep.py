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
"""Mutation-resistant tests for deterministic --sweep-parallelism mode."""

from __future__ import annotations

import itertools
import json
import os
import pathlib
import sys
import unittest
from typing import Any
from unittest import mock

import jsonschema

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_TESTS_DIR, "..", "..", ".."))
_ROOFLINE_DIR = os.path.join(_REPO_ROOT, "package", "scripts",
                             "tpu-train-roofline")
for _p in (_ROOFLINE_DIR, _TESTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import formatter  # noqa: E402

import api  # noqa: E402
import call_spec  # noqa: E402
import cli  # noqa: E402
import fixtures  # noqa: E402
import parallelism_sweep  # noqa: E402
import presets  # noqa: E402


def _make_training_spec(
    arch_name: str = "llama3_8b",
    hardware: str = "v6e-8",
    *,
    parallelism: dict[str, Any] | None = None,
    global_batch_size: int = 32,
    seq_len: int = 4096,
    remat_policy: str = "full",
) -> dict[str, Any]:
    params, comps = fixtures.get_arch_fixture(arch_name)
    return {
        "model": "custom",
        "hardware": hardware,
        "regime": "training",
        "model_overrides": params,
        "components": comps,
        "parallelism": parallelism or {
            "dp": 1,
            "fsdp": 8,
            "tp": 1,
            "pp": 1,
            "cp": 1,
        },
        "training_config": {
            "global_batch_size": global_batch_size,
            "seq_len": seq_len,
            "remat_policy": remat_policy,
        },
    }


class ParallelismSweepTest(unittest.TestCase):
    """Tests explicit candidate ranking, auto-enumeration, HBM gate, errors, and CLI."""

    def test_explicit_candidates_ranking_and_hbm_tie_breaking(self) -> None:
        """Ranks feasible candidates by lowest step_time_ms and breaks ties by HBM headroom."""
        spec = _make_training_spec(
            "llama3_8b",
            "v6e-8",
            global_batch_size=8,
            seq_len=2048,
            remat_policy="full",
        )
        candidates = [
            {
                "label": "fsdp8_full",
                "fsdp": 8,
                "tp": 1,
                "dp": 1,
                "remat_mode": "full",
            },
            {
                "label": "fsdp8_selective",
                "fsdp": 8,
                "tp": 1,
                "dp": 1,
                "remat_mode": "selective",
            },
            {
                "label": "fsdp8_none",
                "fsdp": 8,
                "tp": 1,
                "dp": 1,
                "remat_mode": "none",
            },
            {
                "label": "fsdp1_tp8_full",
                "fsdp": 1,
                "tp": 8,
                "dp": 1,
                "remat_mode": "full",
            },
        ]
        res = parallelism_sweep.sweep_parallelism(
            spec,
            candidates=candidates,
            hbm_margin=0.90,
            top_k=10,
        )
        self.assertEqual(res["num_evaluated"], 4)
        self.assertGreaterEqual(res["num_feasible"], 2)
        ranked = res["ranked_candidates"]
        self.assertIsNotNone(res["best"])
        self.assertEqual(res["best"], ranked[0])
        # Strictly ordered by step_time_ms ascending (and tokens_per_s_per_chip descending).
        for prev, curr in itertools.pairwise(ranked):
            self.assertLessEqual(prev["step_time_ms"], curr["step_time_ms"])
            self.assertGreaterEqual(prev["tokens_per_s_per_chip"],
                                    curr["tokens_per_s_per_chip"])
        self.assertLess(ranked[0]["step_time_ms"], ranked[-1]["step_time_ms"])
        self.assertGreater(ranked[0]["tokens_per_s_per_chip"],
                           ranked[-1]["tokens_per_s_per_chip"])

        # Tie-breaking by largest hbm_headroom_gib when step_time_ms is identical.
        def _fake_eval(cand_spec: dict[str, Any]) -> api.RooflineRunResult:
            remat = cand_spec["training_config"]["remat_policy"]
            hbm_req = 10.0 if remat == "full" else 20.0
            return api.RooflineRunResult(
                regime="training",
                native_result={
                    "summary": {
                        "total_step_time_ms": 100.0,
                        "total_comm_time_ms": 10.0,
                        "overall_bottleneck": "Compute",
                    },
                    "hbm_budget": {
                        "total_required_gb": hbm_req,
                        "hardware_capacity_gb": 32.0,
                    },
                },
                engine_spec={"_meta": {
                    "core_divisor": 1.0
                }},
            )

        tie_cands = [
            {
                "label": "higher_hbm",
                "fsdp": 8,
                "tp": 1,
                "dp": 1,
                "remat_mode": "none",
            },
            {
                "label": "lower_hbm",
                "fsdp": 8,
                "tp": 1,
                "dp": 1,
                "remat_mode": "full",
            },
        ]
        with mock.patch.object(api,
                               "evaluate_roofline_spec",
                               side_effect=_fake_eval):
            tie_res = parallelism_sweep.sweep_parallelism(
                spec,
                candidates=tie_cands,
                hbm_margin=0.90,
                baseline_step_time_ms=100.0,
            )
        self.assertEqual(tie_res["best"]["label"], "lower_hbm")
        self.assertGreater(
            tie_res["ranked_candidates"][0]["hbm_headroom_gib"],
            tie_res["ranked_candidates"][1]["hbm_headroom_gib"],
        )

    def test_auto_enumeration_divisibility_and_constraints(self) -> None:
        """Auto-enumeration satisfies product==N_devices and architectural divisibility."""
        # 1. Dense Llama3-8B on v6e-8 (N_devices=8, H_q=32, H_kv=8, L=32)
        spec_v6e = _make_training_spec("llama3_8b", "v6e-8")
        cands_8, n_dev_8 = parallelism_sweep.enumerate_parallelism_candidates(
            spec_v6e,
            remat_modes="selective,full",
        )
        self.assertEqual(n_dev_8, 8)
        self.assertGreater(len(cands_8), 0)
        for c in cands_8:
            prod = c["dp"] * c["fsdp"] * c["tp"] * c["pp"] * c["cp"] * c["ep"]
            self.assertEqual(prod, 8)
            self.assertEqual(32 % c["tp"], 0)
            self.assertEqual(8 % c["tp"], 0)
            self.assertEqual(c["pp"], 1)
            self.assertEqual(c["ep"], 1)

        # 2. Dense Llama3-70B on tpu7x-64 (N_devices=64, H_q=64, H_kv=8, L=80) with PP & max_tp=4
        spec_7x = _make_training_spec(
            "llama3_70b",
            "tpu7x-64",
            parallelism={
                "dp": 1,
                "fsdp": 64,
                "tp": 1,
                "pp": 1,
                "cp": 1
            },
            global_batch_size=128,
        )
        cands_64, n_dev_64 = parallelism_sweep.enumerate_parallelism_candidates(
            spec_7x,
            max_tp=4,
            allow_pp=True,
            remat_modes="full",
        )
        self.assertEqual(n_dev_64, 64)
        self.assertTrue(any(c["pp"] > 1 for c in cands_64))
        for c in cands_64:
            prod = c["dp"] * c["fsdp"] * c["tp"] * c["pp"] * c["cp"] * c["ep"]
            self.assertEqual(prod, 64)
            self.assertLessEqual(c["tp"], 4)
            self.assertEqual(64 % c["tp"], 0)
            self.assertEqual(8 % c["tp"], 0)
            self.assertEqual(80 % c["pp"], 0)

        # 3. MoE Mixtral-8x7B on v6e-8 with allow_ep=True (E=8)
        spec_moe = _make_training_spec("mixtral_8x7b", "v6e-8")
        cands_moe, n_dev_moe = (
            parallelism_sweep.enumerate_parallelism_candidates(
                spec_moe,
                allow_ep=True,
                remat_modes="full",
            ))
        self.assertEqual(n_dev_moe, 8)
        self.assertTrue(any(c["ep"] > 1 for c in cands_moe))
        for c in cands_moe:
            prod = c["dp"] * c["fsdp"] * c["tp"] * c["pp"] * c["cp"] * c["ep"]
            self.assertEqual(prod, 8)
            self.assertEqual(8 % c["ep"], 0)

    def test_hbm_feasibility_gate_partial_and_all_oom(self) -> None:
        """Rejects OOM candidates with positive deficit and returns best=None when all OOM."""
        # Llama3-8B on v6e-8 (32 GiB HBM, budget=28.8 GiB) at GBS=32, S=4096:
        # none (~90.8 GiB) and selective (~48.8 GiB) OOM; full (~26.8 GiB) fits!
        spec = _make_training_spec(
            "llama3_8b",
            "v6e-8",
            global_batch_size=32,
            seq_len=4096,
            remat_policy="full",
        )
        cands = [
            {
                "label": "oom_none",
                "fsdp": 8,
                "tp": 1,
                "dp": 1,
                "remat_mode": "none",
            },
            {
                "label": "oom_selective",
                "fsdp": 8,
                "tp": 1,
                "dp": 1,
                "remat_mode": "selective",
            },
            {
                "label": "fits_full",
                "fsdp": 8,
                "tp": 1,
                "dp": 1,
                "remat_mode": "full",
            },
            {
                "label": "fits_ga4_none",
                "fsdp": 8,
                "tp": 1,
                "dp": 1,
                "remat_mode": "none",
                "gradient_accumulation_steps": 4,
            },
        ]
        res = parallelism_sweep.sweep_parallelism(
            spec,
            candidates=cands,
            hbm_margin=0.90,
        )
        self.assertEqual(res["num_evaluated"], 4)
        self.assertEqual(res["num_feasible"], 1)
        self.assertEqual(res["num_infeasible"], 3)
        self.assertIsNotNone(res["best"])
        self.assertEqual(res["best"]["label"], "fits_full")
        self.assertTrue(res["best"]["feasible"])
        self.assertGreaterEqual(res["best"]["hbm_headroom_gib"], 0.0)

        rejected = res["rejected_infeasible"]
        self.assertEqual(len(rejected), 3)
        for r in rejected:
            self.assertFalse(r["feasible"])
            self.assertEqual(r["rejection_reason"], "HBM_OOM")
            self.assertGreater(r["hbm_deficit_gib"], 0.0)
            self.assertAlmostEqual(
                r["hbm_deficit_gib"],
                round(r["hbm_total_gib"] - res["hbm_budget_gib"], 4),
                places=3,
            )
        # Rejected candidates sorted by smallest deficit first; GA=4 lowers HBM vs GA=1.
        deficits = [r["hbm_deficit_gib"] for r in rejected]
        self.assertEqual(deficits, sorted(deficits))
        by_label = {r["label"]: r for r in rejected}
        self.assertLess(
            by_label["fits_ga4_none"]["hbm_total_gib"],
            by_label["oom_none"]["hbm_total_gib"],
        )

        # All-OOM case: Llama3-70B on v6e-8 (32 GiB HBM) -> weights+opt alone exceed 32 GiB.
        spec_oom = _make_training_spec(
            "llama3_70b",
            "v6e-8",
            global_batch_size=32,
            seq_len=4096,
            remat_policy="full",
        )
        res_oom = parallelism_sweep.sweep_parallelism(
            spec_oom,
            candidates=[
                {
                    "fsdp": 8,
                    "tp": 1,
                    "dp": 1,
                    "remat_mode": "full"
                },
                {
                    "fsdp": 4,
                    "tp": 2,
                    "dp": 1,
                    "remat_mode": "full"
                },
            ],
            hbm_margin=0.90,
        )
        self.assertIsNone(res_oom["best"])
        self.assertEqual(res_oom["num_feasible"], 0)
        self.assertEqual(res_oom["num_infeasible"], 2)
        self.assertEqual(res_oom["ranked_candidates"], [])
        self.assertEqual(len(res_oom["rejected_infeasible"]), 2)

    def test_invalid_candidate_keys_and_malformed_inputs_raise_value_error(
            self) -> None:
        """Rejects unknown candidate keys, bad types, malformed JSON, and invalid bounds."""
        spec = _make_training_spec("llama3_8b", "v6e-8")
        with self.assertRaisesRegex(ValueError,
                                    "Unknown parallelism candidate"):
            parallelism_sweep.sweep_parallelism(
                spec,
                candidates=[{
                    "fsdp": 8,
                    "tp": 1,
                    "bogus_knob": 42
                }],
            )
        with self.assertRaisesRegex(ValueError, "positive integer"):
            parallelism_sweep.sweep_parallelism(
                spec,
                candidates=[{
                    "fsdp": True,
                    "tp": 1
                }],
            )
        with self.assertRaisesRegex(ValueError, "Unsupported remat_mode"):
            parallelism_sweep.sweep_parallelism(
                spec,
                candidates=[{
                    "fsdp": 8,
                    "remat_mode": "invalid_mode"
                }],
            )
        with self.assertRaisesRegex(ValueError, "Malformed inline candidates"):
            parallelism_sweep.load_candidates_arg("[{bad json")
        with self.assertRaisesRegex(ValueError, "hbm_margin"):
            parallelism_sweep.sweep_parallelism(spec,
                                                candidates="auto",
                                                hbm_margin=1.5)
        with self.assertRaisesRegex(ValueError, "top_k"):
            parallelism_sweep.sweep_parallelism(spec,
                                                candidates="auto",
                                                top_k=0)

    def test_cli_sweep_auto_and_explicit_schema_sync_and_markdown(
            self) -> None:
        """End-to-end CLI --sweep-parallelism validates against both synced schemas & renders MD."""
        import tempfile

        pkg_schema_path = os.path.join(_ROOFLINE_DIR, "schemas",
                                       "roofline-output.json")
        pkg_schema_text = pathlib.Path(pkg_schema_path).read_text(
            encoding="utf-8")
        schema = json.loads(pkg_schema_text)

        spec = _make_training_spec(
            "llama3_8b",
            "v6e-8",
            global_batch_size=32,
            seq_len=4096,
            remat_policy="full",
        )
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = os.path.join(tmp, "spec.json")
            out_json = os.path.join(tmp, "roofline_data.json")
            out_md = os.path.join(tmp, "roofline_report.md")
            with open(spec_path, "w", encoding="utf-8") as f:
                json.dump(spec, f)

            # 1. CLI --sweep-parallelism auto --render-md
            cli.main([
                "--spec",
                spec_path,
                "--output",
                out_json,
                "--render-md",
                out_md,
                "--sweep-parallelism",
                "auto",
                "--sweep-remat-modes",
                "none,selective,full",
                "--sweep-hbm-margin",
                "0.90",
                "--sweep-top-k",
                "5",
            ])
            with open(out_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            jsonschema.validate(instance=data, schema=schema)
            sweep = data["parallelism_sweep"]
            self.assertEqual(sweep["num_evaluated"], 30)
            self.assertGreater(sweep["num_feasible"], 0)
            self.assertGreater(sweep["num_infeasible"], 0)
            self.assertLessEqual(len(sweep["ranked_candidates"]), 5)
            self.assertIsNotNone(sweep["best"])

            md_text = pathlib.Path(out_md).read_text(encoding="utf-8")
            self.assertIn("## Parallelism Scheme Sweep", md_text)
            self.assertIn("| Mesh | Remat | Step Time (ms) |", md_text)
            self.assertIn("Modeled tok/s/chip", md_text)
            self.assertIn("HBM_OOM", md_text)
            self.assertIn("**Yes (best)**", md_text)

            # 2. Explicit @candidates.json via CLI + embedded parallelism_candidates in call spec
            cands_file = os.path.join(tmp, "cands.json")
            cands_payload = [
                {
                    "label": "c_fsdp8_full",
                    "fsdp": 8,
                    "tp": 1,
                    "dp": 1,
                    "remat_mode": "full",
                },
                {
                    "label": "c_fsdp4_tp2_full",
                    "fsdp": 4,
                    "tp": 2,
                    "dp": 1,
                    "remat_mode": "full",
                },
            ]
            with open(cands_file, "w", encoding="utf-8") as f:
                json.dump(cands_payload, f)
            out_json2 = os.path.join(tmp, "out2.json")
            cli.main([
                "--spec",
                spec_path,
                "--output",
                out_json2,
                "--sweep-parallelism",
                f"@{cands_file}",
            ])
            with open(out_json2, "r", encoding="utf-8") as f:
                data2 = json.load(f)
            jsonschema.validate(instance=data2, schema=schema)
            self.assertEqual(data2["parallelism_sweep"]["num_evaluated"], 2)

            # 3. Embedded parallelism_candidates inside call spec validates against call-spec schema
            spec_with_cands = dict(spec)
            spec_with_cands["parallelism_candidates"] = cands_payload
            validated = call_spec.load_and_validate_call_spec(spec_with_cands)
            self.assertEqual(len(validated.parallelism_candidates), 2)
            ir3 = cli.run_cli(spec_path=spec_with_cands, output_path=None)
            jsonschema.validate(instance=ir3, schema=schema)
            self.assertEqual(ir3["parallelism_sweep"]["num_evaluated"], 2)

            # 4. Bare --sweep-parallelism uses sentinel preferring embedded candidates
            parsed = cli.parse_args(
                ["--spec", spec_path, "--sweep-parallelism"])
            self.assertEqual(parsed.sweep_parallelism,
                             cli._SWEEP_AUTO_OR_EMBEDDED)

    def test_serving_regime_rejected(self) -> None:
        """Rejects serving regimes (decode/prefill) with a clear ValueError."""
        params, comps = fixtures.get_arch_fixture("llama3_8b")
        for regime in ("decode", "prefill"):
            serving_spec = {
                "model": "custom",
                "hardware": "v6e-8",
                "regime": regime,
                "model_overrides": params,
                "components": comps,
                "parallelism": {
                    "tp": 8,
                    "dp": 1
                },
                "serving_config": {
                    "batch_size": 16,
                    "context_len": 2048
                },
            }
            with self.assertRaisesRegex(ValueError,
                                        "only supported for training"):
                parallelism_sweep.sweep_parallelism(serving_spec,
                                                    candidates="auto")
            with self.assertRaisesRegex(ValueError,
                                        "only supported for training"):
                parallelism_sweep.enumerate_parallelism_candidates(
                    serving_spec)

    def test_microbatch_and_gradient_accumulation_math_and_validation(
            self) -> None:
        """Validates mbs * dp * fsdp * ga == gbs, exact eff_tokens, and MD formatting."""
        spec = _make_training_spec(
            "llama3_8b",
            "v6e-8",
            global_batch_size=32,
            seq_len=2048,
            remat_policy="full",
        )
        # Valid: mbs=1 on fsdp=8, dp=1 => micro_global=8, ga=4 (8*4 == 32).
        # Note: mbs=1 and ga=4 evaluate the exact same config and deduplicate when
        # passed together; evaluate ga_only separately to verify identical results.
        res_mbs = parallelism_sweep.sweep_parallelism(
            spec,
            candidates=[
                {
                    "label": "mbs_only",
                    "fsdp": 8,
                    "tp": 1,
                    "dp": 1,
                    "remat_mode": "full",
                    "microbatch_size": 1,
                },
                {
                    "label": "both_matching",
                    "fsdp": 8,
                    "tp": 1,
                    "dp": 1,
                    "remat_mode": "full",
                    "microbatch_size": 2,
                    "gradient_accumulation_steps": 2,
                },
            ],
            hbm_margin=0.90,
        )
        res_ga = parallelism_sweep.sweep_parallelism(
            spec,
            candidates=[{
                "label": "ga_only",
                "fsdp": 8,
                "tp": 1,
                "dp": 1,
                "remat_mode": "full",
                "gradient_accumulation_steps": 4,
            }],
            hbm_margin=0.90,
        )
        self.assertEqual(res_mbs["num_evaluated"], 2)
        self.assertEqual(res_ga["num_evaluated"], 1)
        by_label = {r["label"]: r for r in res_mbs["ranked_candidates"]}
        by_label["ga_only"] = res_ga["ranked_candidates"][0]
        self.assertEqual(by_label["mbs_only"]["gradient_accumulation_steps"],
                         4)
        self.assertEqual(by_label["mbs_only"]["microbatch_size"], 1)
        self.assertEqual(by_label["ga_only"]["gradient_accumulation_steps"], 4)
        self.assertEqual(by_label["both_matching"]["microbatch_size"], 2)
        self.assertEqual(
            by_label["both_matching"]["gradient_accumulation_steps"], 2)
        # mbs_only and ga_only evaluate identical micro_global=8, ga=4 -> same step_time & tok/s/chip.
        self.assertAlmostEqual(
            by_label["mbs_only"]["step_time_ms"],
            by_label["ga_only"]["step_time_ms"],
            places=5,
        )
        self.assertAlmostEqual(
            by_label["mbs_only"]["tokens_per_s_per_chip"],
            by_label["ga_only"]["tokens_per_s_per_chip"],
            places=2,
        )
        # Exact eff_tokens check: 32 * 2048 tokens / (step_time_ms / 1000) / 8 chips.
        expected_tps = round(
            (32 * 2048) / (by_label["mbs_only"]["step_time_ms"] / 1000.0) /
            8.0,
            2,
        )
        self.assertAlmostEqual(by_label["mbs_only"]["tokens_per_s_per_chip"],
                               expected_tps,
                               places=1)

        # Markdown rendering includes mbs=, ga=, and custom label.
        md_lines = formatter._render_parallelism_sweep_section(
            {"parallelism_sweep": res_mbs})
        md_text = "\n".join(md_lines)
        self.assertIn("`mbs_only`", md_text)
        self.assertIn("mbs=1, ga=4", md_text)
        self.assertIn("`both_matching`", md_text)
        self.assertIn("mbs=2, ga=2", md_text)
        md_ga_text = "\n".join(
            formatter._render_parallelism_sweep_section(
                {"parallelism_sweep": res_ga}))
        self.assertIn("`ga_only`", md_ga_text)
        self.assertIn("ga=4", md_ga_text)

        # Conflicting mbs + ga -> ValueError.
        with self.assertRaisesRegex(ValueError, "Conflicting microbatch_size"):
            parallelism_sweep.sweep_parallelism(
                spec,
                candidates=[{
                    "fsdp": 8,
                    "tp": 1,
                    "dp": 1,
                    "remat_mode": "full",
                    "microbatch_size": 2,
                    "gradient_accumulation_steps": 4,
                }],
            )
        # Overshoot mbs (8 * 8 = 64 > 32) -> ValueError.
        with self.assertRaisesRegex(ValueError, "must evenly divide"):
            parallelism_sweep.sweep_parallelism(
                spec,
                candidates=[{
                    "fsdp": 8,
                    "tp": 1,
                    "dp": 1,
                    "remat_mode": "full",
                    "microbatch_size": 8,
                }],
            )
        # Non-divisible mbs (3 * 8 = 24, 32 % 24 != 0) -> ValueError.
        with self.assertRaisesRegex(ValueError, "must evenly divide"):
            parallelism_sweep.sweep_parallelism(
                spec,
                candidates=[{
                    "fsdp": 8,
                    "tp": 1,
                    "dp": 1,
                    "remat_mode": "full",
                    "microbatch_size": 3,
                }],
            )
        # Non-divisible ga (32 % 3 != 0) -> ValueError.
        with self.assertRaisesRegex(ValueError, "must evenly divide"):
            parallelism_sweep.sweep_parallelism(
                spec,
                candidates=[{
                    "fsdp": 8,
                    "tp": 1,
                    "dp": 1,
                    "remat_mode": "full",
                    "gradient_accumulation_steps": 3,
                }],
            )

    def test_stale_base_par_fields_stripped_on_dual_core_v7x(self) -> None:
        """Strips fsdp_cross_cores and stale submesh keys so v7x-8 never double-counts FSDP=16."""
        spec = _make_training_spec(
            "llama3_8b",
            "tpu7x-8",
            parallelism={
                "dp": 1,
                "fsdp": 4,
                "tp": 1,
                "pp": 1,
                "cp": 1,
                "fsdp_cross_cores": True,
                "fsdp_uses_cores": True,
                "expert_tp": 4,
                "attn_dp": 4,
                "pp_layers": [16, 16],
                "fsdp_transpose_mesh": [2, 2],
                "attn_dp_mesh": [2, 2],
                "edp_mesh": [2, 2],
            },
            global_batch_size=32,
            seq_len=2048,
            remat_policy="full",
        )
        cands, n_dev = parallelism_sweep.enumerate_parallelism_candidates(
            spec, remat_modes="full")
        self.assertEqual(n_dev, 8)
        fsdp8_cand = next(c for c in cands if c["fsdp"] == 8 and c["tp"] == 1)
        cand_spec, par_vals, _, _, _ = parallelism_sweep._build_candidate_spec(
            spec, fsdp8_cand, "full")
        for stale_key in (
                "fsdp_uses_cores",
                "expert_tp",
                "attn_dp",
                "pp_layers",
                "fsdp_transpose_mesh",
                "attn_dp_mesh",
                "edp_mesh",
        ):
            self.assertNotIn(stale_key, cand_spec["parallelism"])
        # For tp=1 with base fsdp_cross_cores=True, cross-core mode is preserved
        # cleanly with fsdp halved to chip count so FSDP never double-counts to 16.
        self.assertTrue(cand_spec["parallelism"].get("fsdp_cross_cores"))
        self.assertEqual(cand_spec["parallelism"]["fsdp"], 4)
        norm = presets.normalize_to_engine_spec(cand_spec)
        self.assertEqual(norm["parameters"]["FSDP"], 8)
        self.assertEqual(par_vals["fsdp"], 8)

        # For tp > 1, fsdp_cross_cores is stripped cleanly.
        tp2_cand = next(c for c in cands if c["fsdp"] == 4 and c["tp"] == 2)
        tp2_spec, _, _, _, _ = parallelism_sweep._build_candidate_spec(
            spec, tp2_cand, "full")
        self.assertNotIn("fsdp_cross_cores", tp2_spec["parallelism"])

        res = parallelism_sweep.sweep_parallelism(
            spec,
            candidates=[fsdp8_cand],
            hbm_margin=0.90,
        )
        self.assertEqual(res["num_evaluated"], 1)
        self.assertEqual(res["num_feasible"], 1)
        self.assertEqual(res["best"]["parallelism"]["fsdp"], 8)

    def test_cells_combined_with_sweep_raises_value_error(self) -> None:
        """Combining --cells with --sweep-parallelism or embedded candidates raises ValueError."""
        spec = _make_training_spec("llama3_8b", "v6e-8")
        cells = [{"name": "c1", "tokens": 1024, "kv_len": 1024, "batch": 1}]
        with self.assertRaisesRegex(ValueError,
                                    "cannot be combined with --cells"):
            cli.run_cli(
                spec_path=spec,
                output_path=None,
                cells=cells,
                sweep_parallelism="auto",
            )
        spec_embedded = dict(spec)
        spec_embedded["parallelism_candidates"] = [{
            "fsdp": 8,
            "tp": 1,
            "dp": 1,
            "remat_mode": "full",
        }]
        with self.assertRaisesRegex(ValueError,
                                    "cannot be combined with --cells"):
            cli.run_cli(
                spec_path=spec_embedded,
                output_path=None,
                cells=cells,
            )

    def test_bare_sweep_flag_prefers_embedded_candidates_vs_explicit_auto(
            self) -> None:
        """Bare --sweep-parallelism prefers embedded parallelism_candidates; explicit auto overrides."""
        import tempfile

        spec = _make_training_spec(
            "llama3_8b",
            "v6e-8",
            global_batch_size=16,
            seq_len=2048,
            remat_policy="full",
        )
        embedded_cands = [
            {
                "label": "emb_fsdp8",
                "fsdp": 8,
                "tp": 1,
                "dp": 1,
                "remat_mode": "full",
            },
            {
                "label": "emb_fsdp4_tp2",
                "fsdp": 4,
                "tp": 2,
                "dp": 1,
                "remat_mode": "full",
            },
        ]
        spec_embedded = dict(spec)
        spec_embedded["parallelism_candidates"] = embedded_cands

        with tempfile.TemporaryDirectory() as tmp:
            spec_emb_path = os.path.join(tmp, "spec_emb.json")
            spec_plain_path = os.path.join(tmp, "spec_plain.json")
            with open(spec_emb_path, "w", encoding="utf-8") as f:
                json.dump(spec_embedded, f)
            with open(spec_plain_path, "w", encoding="utf-8") as f:
                json.dump(spec, f)

            # 1. Bare --sweep-parallelism + embedded candidates -> uses embedded (2).
            out_bare_emb = os.path.join(tmp, "bare_emb.json")
            cli.main([
                "--spec",
                spec_emb_path,
                "--output",
                out_bare_emb,
                "--sweep-parallelism",
            ])
            with open(out_bare_emb, "r", encoding="utf-8") as f:
                d1 = json.load(f)
            self.assertEqual(d1["parallelism_sweep"]["num_evaluated"], 2)
            labels = {
                r["label"]
                for r in (d1["parallelism_sweep"]["ranked_candidates"] +
                          d1["parallelism_sweep"]["rejected_infeasible"])
            }
            self.assertEqual(labels, {"emb_fsdp8", "emb_fsdp4_tp2"})

            # 2. Explicit --sweep-parallelism auto + embedded -> forces auto-enumeration (10 with remat=full).
            out_auto_emb = os.path.join(tmp, "auto_emb.json")
            cli.main([
                "--spec",
                spec_emb_path,
                "--output",
                out_auto_emb,
                "--sweep-parallelism",
                "auto",
                "--sweep-remat-modes",
                "full",
            ])
            with open(out_auto_emb, "r", encoding="utf-8") as f:
                d2 = json.load(f)
            self.assertEqual(d2["parallelism_sweep"]["num_evaluated"], 10)

            # 3. Bare --sweep-parallelism without embedded -> falls back to auto-enumeration (10 with remat=full).
            out_bare_plain = os.path.join(tmp, "bare_plain.json")
            cli.main([
                "--spec",
                spec_plain_path,
                "--output",
                out_bare_plain,
                "--sweep-parallelism",
                "--sweep-remat-modes",
                "full",
            ])
            with open(out_bare_plain, "r", encoding="utf-8") as f:
                d3 = json.load(f)
            self.assertEqual(d3["parallelism_sweep"]["num_evaluated"], 10)

    def test_edge_cases_single_device_b1_bounds_and_half_chip(self) -> None:
        """Handles N_devices=1/B=1, half-chip v7x-1 num_chips=0.5, hbm_margin<=0, max_tp<=0/bool."""
        spec_1 = _make_training_spec(
            "llama3_8b",
            "v6e-1",
            parallelism={
                "dp": 1,
                "fsdp": 1,
                "tp": 1,
                "pp": 1,
                "cp": 1
            },
            global_batch_size=1,
            seq_len=1024,
            remat_policy="full",
        )
        cands_1, n_dev_1 = parallelism_sweep.enumerate_parallelism_candidates(
            spec_1, remat_modes="full")
        self.assertEqual(n_dev_1, 1)
        self.assertEqual(len(cands_1), 1)
        res_1 = parallelism_sweep.sweep_parallelism(spec_1,
                                                    candidates=cands_1,
                                                    hbm_margin=0.90)
        self.assertEqual(res_1["num_evaluated"], 1)

        # Single-TensorCore v7x (core_divisor=2.0, total_ranks=1 -> num_chips=0.5, not clamped to 1.0).
        def _fake_half_chip(
                _cand_spec: dict[str, Any]) -> api.RooflineRunResult:
            return api.RooflineRunResult(
                regime="training",
                native_result={
                    "summary": {
                        "total_step_time_ms": 100.0,
                        "total_comm_time_ms": 0.0,
                        "overall_bottleneck": "Compute",
                    },
                    "hbm_budget": {
                        "total_required_gb": 10.0,
                        "hardware_capacity_gb": 96.0,
                    },
                },
                engine_spec={"_meta": {
                    "core_divisor": 2.0
                }},
            )

        with mock.patch.object(api,
                               "evaluate_roofline_spec",
                               side_effect=_fake_half_chip):
            res_half = parallelism_sweep.sweep_parallelism(
                spec_1,
                candidates=[{
                    "dp": 1,
                    "fsdp": 1,
                    "tp": 1,
                    "remat_mode": "full"
                }],
                hbm_margin=0.90,
                baseline_step_time_ms=100.0,
            )
        # eff_tokens = 1 * 1024 = 1024; step = 0.1s; num_chips = 0.5 => 20480.0 tok/s/chip.
        self.assertAlmostEqual(res_half["best"]["tokens_per_s_per_chip"],
                               20480.0,
                               places=2)

        # hbm_margin <= 0 raises ValueError.
        for bad_margin in (0.0, -0.1):
            with self.assertRaisesRegex(ValueError, "hbm_margin"):
                parallelism_sweep.sweep_parallelism(spec_1,
                                                    candidates="auto",
                                                    hbm_margin=bad_margin)

        # max_tp <= 0 or bool raises ValueError.
        for bad_tp in (0, -2, True):
            with self.assertRaisesRegex(ValueError, "max_tp"):
                parallelism_sweep.enumerate_parallelism_candidates(
                    spec_1, max_tp=bad_tp)

    def test_allow_cp_enumeration_and_cli(self) -> None:
        """--sweep-allow-cp enumerates cp > 1 dividing S and works end-to-end via CLI."""
        spec = _make_training_spec(
            "llama3_8b",
            "v6e-8",
            global_batch_size=16,
            seq_len=2048,
            remat_policy="full",
        )
        cands, n_dev = parallelism_sweep.enumerate_parallelism_candidates(
            spec, allow_cp=True, remat_modes="full")
        self.assertEqual(n_dev, 8)
        self.assertTrue(any(c["cp"] > 1 for c in cands))
        for c in cands:
            self.assertEqual(2048 % c["cp"], 0)
            self.assertEqual(
                c["dp"] * c["fsdp"] * c["tp"] * c["pp"] * c["cp"] * c["ep"], 8)

        ir = cli.run_cli(
            spec_path=spec,
            output_path=None,
            sweep_parallelism="auto",
            sweep_allow_cp=True,
            sweep_remat_modes="full",
            sweep_top_k=5,
        )
        all_rows = (ir["parallelism_sweep"]["ranked_candidates"] +
                    ir["parallelism_sweep"]["rejected_infeasible"])
        self.assertTrue(any(r["parallelism"]["cp"] > 1 for r in all_rows))

    def test_conflicting_remat_aliases_and_duplicate_candidates(self) -> None:
        """Rejects conflicting remat aliases and deduplicates identical candidate configs."""
        spec = _make_training_spec(
            "llama3_8b",
            "v6e-8",
            global_batch_size=16,
            seq_len=2048,
            remat_policy="full",
        )
        with self.assertRaisesRegex(ValueError, "Conflicting remat alias"):
            parallelism_sweep.sweep_parallelism(
                spec,
                candidates=[{
                    "fsdp": 8,
                    "tp": 1,
                    "dp": 1,
                    "remat_mode": "full",
                    "remat_policy": "none",
                }],
            )
        with self.assertRaisesRegex(ValueError, "Conflicting remat alias"):
            parallelism_sweep.sweep_parallelism(
                spec,
                candidates=[{
                    "fsdp": 8,
                    "tp": 1,
                    "dp": 1,
                    "remat_mode": "full",
                    "activation_checkpointing": "selective",
                }],
            )
        # Agreeing aliases + duplicate candidate dicts deduplicate cleanly preserving first label.
        res = parallelism_sweep.sweep_parallelism(
            spec,
            candidates=[
                {
                    "label": "first_selective",
                    "fsdp": 8,
                    "tp": 1,
                    "dp": 1,
                    "remat_mode": "selective",
                    "remat_policy": "save_dot_except_mlpwi",
                },
                {
                    "label": "dup_selective",
                    "fsdp": 8,
                    "tp": 1,
                    "dp": 1,
                    "activation_checkpointing": "selective",
                },
                {
                    "label": "distinct_full",
                    "fsdp": 8,
                    "tp": 1,
                    "dp": 1,
                    "remat_mode": "full",
                },
            ],
            hbm_margin=0.90,
        )
        self.assertEqual(res["num_evaluated"], 2)
        all_labels = {
            r["label"]
            for r in (res["ranked_candidates"] + res["rejected_infeasible"])
        }
        self.assertEqual(all_labels, {"first_selective", "distinct_full"})

    def test_emit_result_json_with_sweep_parallelism(self) -> None:
        """--emit-result-json with --sweep-parallelism validates against roofline-result.json."""
        import tempfile

        spec = _make_training_spec(
            "llama3_8b",
            "v6e-8",
            global_batch_size=16,
            seq_len=2048,
            remat_policy="full",
        )
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = os.path.join(tmp, "spec.json")
            out_json = os.path.join(tmp, "roofline_data.json")
            res_json = os.path.join(tmp, "roofline_result.json")
            with open(spec_path, "w", encoding="utf-8") as f:
                json.dump(spec, f)
            cli.main([
                "--spec",
                spec_path,
                "--output",
                out_json,
                "--emit-result-json",
                res_json,
                "--sweep-parallelism",
                "auto",
                "--sweep-remat-modes",
                "full",
            ])
            with open(res_json, "r", encoding="utf-8") as f:
                res_payload = json.load(f)
            cli.validate_result_payload(res_payload)
            self.assertEqual(res_payload["status"], "modeled")
            self.assertIn("parallelism_sweep", res_payload["results"])
            with open(out_json, "r", encoding="utf-8") as f:
                disk_data = json.load(f)
            sweep_summary = res_payload["results"]["parallelism_sweep"]
            self.assertEqual(sweep_summary["num_evaluated"], 10)
            self.assertIn("best", sweep_summary)
            self.assertEqual(
                sweep_summary["best"]["label"],
                disk_data["parallelism_sweep"]["best"]["label"],
            )
            self.assertIn("hbm_budget_gib", sweep_summary)
            self.assertIn("hbm_margin", sweep_summary)
            self.assertIn("num_feasible", sweep_summary)
            self.assertIn("num_infeasible", sweep_summary)
            # Full sweep arrays stay on disk in roofline_data.json, not in agent result payload.
            self.assertNotIn("ranked_candidates", sweep_summary)
            self.assertNotIn("rejected_infeasible", sweep_summary)

    def test_explicit_candidate_mesh_mismatch_rejected(self) -> None:
        """Explicit/embedded candidates whose mesh product != N_devices are rejected as MESH_MISMATCH."""
        spec = _make_training_spec(
            "llama3_8b",
            "v6e-8",
            parallelism={
                "dp": 1,
                "fsdp": 8,
                "tp": 1,
                "pp": 1,
                "cp": 1
            },
            global_batch_size=16,
            seq_len=2048,
            remat_policy="full",
        )
        res = parallelism_sweep.sweep_parallelism(
            spec,
            candidates=[
                {
                    "label": "valid_fsdp8",
                    "fsdp": 8,
                    "tp": 1,
                    "dp": 1,
                    "remat_mode": "full",
                },
                {
                    # Inherits fsdp=8 from base_par -> 16 ranks on an 8-chip slice.
                    "label": "oversized_tp2",
                    "tp": 2,
                    "remat_mode": "full",
                },
                {
                    "label": "undersized_fsdp4",
                    "fsdp": 4,
                    "tp": 1,
                    "dp": 1,
                    "remat_mode": "full",
                },
            ],
            hbm_margin=0.90,
        )
        self.assertEqual(res["num_evaluated"], 3)
        self.assertEqual(res["num_feasible"], 1)
        self.assertEqual(res["num_infeasible"], 2)
        self.assertEqual(res["best"]["label"], "valid_fsdp8")
        rej_by_label = {r["label"]: r for r in res["rejected_infeasible"]}
        self.assertIn("MESH_MISMATCH",
                      rej_by_label["oversized_tp2"]["rejection_reason"])
        self.assertIn("MESH_MISMATCH",
                      rej_by_label["undersized_fsdp4"]["rejection_reason"])

    def test_multislice_auto_sweep_raises_value_error(self) -> None:
        """Auto-enumeration rejects multi-slice base specs whose ranks exceed single-slice capacity."""
        spec = _make_training_spec(
            "llama3_8b",
            "v6e-8",
            parallelism={
                "dp": 2,
                "fsdp": 8,
                "tp": 1,
                "pp": 1,
                "cp": 1
            },
            global_batch_size=32,
            seq_len=2048,
            remat_policy="full",
        )
        with self.assertRaisesRegex(ValueError, "single-slice"):
            parallelism_sweep.enumerate_parallelism_candidates(spec)

    def test_compare_specs_combined_with_sweep_raises_value_error(
            self) -> None:
        """--compare-specs combined with --sweep-parallelism raises ValueError."""
        import tempfile

        spec = _make_training_spec("llama3_8b", "v6e-8")
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "s1.json")
            p2 = os.path.join(tmp, "s2.json")
            for p in (p1, p2):
                with open(p, "w", encoding="utf-8") as f:
                    json.dump(spec, f)
            with self.assertRaisesRegex(
                    ValueError, "cannot be combined with --compare-specs"):
                cli.main([
                    "--compare-specs",
                    f"{p1},{p2}",
                    "--sweep-parallelism",
                    "auto",
                ])

    def test_null_candidate_fields_and_empty_label_schema_agreement(
            self) -> None:
        """Explicit null candidate fields and empty labels are rejected by both validator and schema."""
        for bad_cand in (
            {
                "tp": None
            },
            {
                "label": None
            },
            {
                "remat_mode": None
            },
            {
                "microbatch_size": None
            },
        ):
            with self.assertRaises(ValueError):
                parallelism_sweep.validate_candidate_dict(bad_cand)

        call_spec_schema_path = os.path.join(_ROOFLINE_DIR, "schemas",
                                             "roofline-call-spec.json")
        call_spec_schema = json.loads(
            pathlib.Path(call_spec_schema_path).read_text(encoding="utf-8"))
        spec_empty_label = _make_training_spec("llama3_8b", "v6e-8")
        spec_empty_label["parallelism_candidates"] = [{
            "label": "",
            "fsdp": 8,
            "tp": 1,
        }]
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(instance=spec_empty_label,
                                schema=call_spec_schema)

    def test_formatter_escapes_pipe_and_newlines_in_rejection_reason(
            self) -> None:
        """Markdown sweep table and best summary escape pipes and newlines."""
        md = "\n".join(
            formatter._render_parallelism_sweep_section({
                "parallelism_sweep": {
                    "hbm_margin":
                    0.9,
                    "hbm_budget_gib":
                    28.8,
                    "num_evaluated":
                    2,
                    "num_feasible":
                    1,
                    "num_infeasible":
                    1,
                    "best": {
                        "label": "best|cand\n0",
                        "parallelism": {
                            "dp": 1,
                            "fsdp": 8,
                            "tp": 1,
                            "pp": 1,
                            "ep": 1,
                            "cp": 1,
                        },
                        "remat_mode": "full",
                        "step_time_ms": 100.0,
                        "tokens_per_s_per_chip": 5000.0,
                        "hbm_total_gib": 20.0,
                        "hbm_headroom_gib": 8.8,
                        "bound_by": "Compute",
                        "comm_overhead_pct": 10.0,
                        "speedup_vs_baseline": 1.0,
                        "feasible": True,
                    },
                    "ranked_candidates": [{
                        "label": "best|cand\n0",
                        "parallelism": {
                            "dp": 1,
                            "fsdp": 8,
                            "tp": 1,
                            "pp": 1,
                            "ep": 1,
                            "cp": 1,
                        },
                        "remat_mode": "full",
                        "step_time_ms": 100.0,
                        "tokens_per_s_per_chip": 5000.0,
                        "hbm_total_gib": 20.0,
                        "hbm_headroom_gib": 8.8,
                        "bound_by": "Compute",
                        "comm_overhead_pct": 10.0,
                        "speedup_vs_baseline": 1.0,
                        "feasible": True,
                    }],
                    "rejected_infeasible": [{
                        "label":
                        "bad|cand\n1",
                        "parallelism": {
                            "dp": 1,
                            "fsdp": 8,
                            "tp": 1,
                            "pp": 1,
                            "ep": 1,
                            "cp": 1,
                        },
                        "remat_mode":
                        "full",
                        "step_time_ms":
                        0.0,
                        "tokens_per_s_per_chip":
                        0.0,
                        "hbm_total_gib":
                        0.0,
                        "hbm_headroom_gib":
                        0.0,
                        "hbm_deficit_gib":
                        None,
                        "bound_by":
                        "Error",
                        "comm_overhead_pct":
                        0.0,
                        "speedup_vs_baseline":
                        None,
                        "feasible":
                        False,
                        "rejection_reason":
                        "EVAL_ERROR: bad|pipe\nnext line",
                    }],
                }
            }))
        best_lines = [
            line for line in md.splitlines()
            if line.startswith("- **Best HBM-Feasible**:")
        ]
        self.assertEqual(len(best_lines), 1)
        self.assertIn("`best\\|cand 0`", best_lines[0])
        table_rows = [
            line for line in md.splitlines()
            if line.startswith("| ") and "EVAL_ERROR" in line
        ]
        self.assertEqual(len(table_rows), 1)
        self.assertIn("EVAL_ERROR: bad\\|pipe next line", table_rows[0])
        self.assertNotIn("\n", table_rows[0])

    def test_repro1_microbatch_includes_ep_excludes_cp(self) -> None:
        """microbatch_size / GA uses dp*fsdp*ep (excluding cp, which shards S)."""
        spec = _make_training_spec(
            "deepseek_v3",
            "v7x_64",
            parallelism={
                "dp": 1,
                "fsdp": 8,
                "ep": 8,
                "tp": 1,
                "pp": 1,
                "cp": 1,
            },
            global_batch_size=64,
            seq_len=4096,
            remat_policy="full",
        )
        res = parallelism_sweep.sweep_parallelism(
            spec,
            candidates=[{
                "fsdp": 8,
                "ep": 8,
                "microbatch_size": 1,
            }],
        )
        all_rows = res["ranked_candidates"] + res["rejected_infeasible"]
        self.assertEqual(len(all_rows), 1)
        self.assertEqual(all_rows[0]["speedup_vs_baseline"], 1.0)

    def test_repro2_dual_core_multi_slice_chip_granularity(self) -> None:
        """v7x_64 with dp=2, fsdp=64, device_granularity='chip' is multi-slice (128 > 64)."""
        spec = _make_training_spec(
            "llama3_8b",
            "v7x_64",
            parallelism={
                "dp": 2,
                "fsdp": 64,
                "device_granularity": "chip",
            },
            global_batch_size=128,
            seq_len=4096,
            remat_policy="full",
        )
        with self.assertRaisesRegex(ValueError, "single-slice"):
            parallelism_sweep.enumerate_parallelism_candidates(spec)
        res = parallelism_sweep.sweep_parallelism(
            spec,
            candidates=[{
                "dp": 2,
                "fsdp": 64,
            }],
        )
        self.assertEqual(res["num_feasible"], 1)
        self.assertEqual(res["num_infeasible"], 0)
        self.assertEqual(res["best"]["speedup_vs_baseline"], 1.0)

    def test_repro3_partial_remat_only_candidates_mesh_and_cross_cores(
            self) -> None:
        """Remat-only candidates inherit resolved *_mesh axes and preserve fsdp_cross_cores."""
        spec_mesh = _make_training_spec(
            "llama3_8b",
            "v6e_8",
            parallelism={"fsdp_mesh": [2, 4]},
            global_batch_size=16,
            seq_len=2048,
            remat_policy="full",
        )
        res_mesh = parallelism_sweep.sweep_parallelism(
            spec_mesh,
            candidates=[{
                "remat_mode": "selective",
            }],
        )
        self.assertEqual(res_mesh["num_evaluated"], 1)
        self.assertIsNotNone(res_mesh["best"])
        self.assertEqual(res_mesh["best"]["parallelism"]["fsdp"], 8)

        spec_cross = _make_training_spec(
            "llama3_8b",
            "v7x_64",
            parallelism={
                "fsdp": 64,
                "fsdp_cross_cores": True,
            },
            global_batch_size=256,
            seq_len=4096,
            remat_policy="full",
        )
        res_cross = parallelism_sweep.sweep_parallelism(
            spec_cross,
            candidates=[
                {
                    "remat_mode": "full",
                },
                {
                    "remat_mode": "selective",
                },
            ],
        )
        self.assertEqual(res_cross["num_evaluated"], 2)
        self.assertEqual(res_cross["num_feasible"], 2)
        full_row = next(r for r in res_cross["ranked_candidates"]
                        if r["remat_mode"] == "full")
        self.assertEqual(full_row["speedup_vs_baseline"], 1.0)

    def test_repro4_no_fractional_per_rank_microbatches(self) -> None:
        """Auto-enumeration skips fractional per-rank microbatches and GA rejects them."""
        spec = _make_training_spec(
            "llama3_8b",
            "v7x_64",
            parallelism={"fsdp": 64},
            global_batch_size=16,
            seq_len=2048,
            remat_policy="full",
        )
        cands, _ = parallelism_sweep.enumerate_parallelism_candidates(
            spec, remat_modes="full")
        self.assertGreater(len(cands), 0)
        for c in cands:
            dp_ways = c["dp"] * c["fsdp"] * c["ep"]
            self.assertLessEqual(dp_ways, 16)
            self.assertEqual(16 % dp_ways, 0)

        with self.assertRaisesRegex(ValueError, "evenly divisible"):
            parallelism_sweep.sweep_parallelism(
                spec,
                candidates=[{
                    "fsdp": 16,
                    "tp": 4,
                    "gradient_accumulation_steps": 2,
                }],
            )

    def test_repro5_auto_enumeration_safety_cap(self) -> None:
        """Combinatorial auto-enumeration on large slices is deterministically capped."""
        spec = _make_training_spec(
            "deepseek_v3",
            "v7x_4x8x8",
            parallelism={"fsdp": 256},
            global_batch_size=1024,
            seq_len=4096,
            remat_policy="full",
        )
        cands, _, total = (
            parallelism_sweep._enumerate_parallelism_candidates_with_total(
                spec,
                allow_pp=True,
                allow_ep=True,
                allow_cp=True,
            ))
        # Whole-mesh truncation keeps complete remat triples (floor(256/3)*3 = 255).
        self.assertLessEqual(len(cands),
                             parallelism_sweep.DEFAULT_MAX_AUTO_CANDIDATES)
        self.assertEqual(len(cands) % 3, 0)
        self.assertGreater(total, len(cands))

        res = parallelism_sweep.sweep_parallelism(
            spec,
            candidates="auto",
            allow_pp=True,
            allow_ep=True,
            allow_cp=True,
            max_candidates=12,
        )
        self.assertEqual(res["num_evaluated"], 12)
        self.assertEqual(res.get("truncated_from"), total)

    def test_multi_slice_explicit_candidates_v6e8(self) -> None:
        """Multi-slice v6e-8 (dp=2, fsdp=8) evaluates 16-rank candidates and rejects 8-rank."""
        spec = _make_training_spec(
            "llama3_8b",
            "v6e-8",
            parallelism={
                "dp": 2,
                "fsdp": 8,
            },
            global_batch_size=32,
            seq_len=2048,
            remat_policy="full",
        )
        res = parallelism_sweep.sweep_parallelism(
            spec,
            candidates=[
                {
                    "dp": 2,
                    "fsdp": 8,
                },
                {
                    "dp": 1,
                    "fsdp": 8,
                },
            ],
        )
        self.assertEqual(res["num_evaluated"], 2)
        self.assertEqual(res["num_feasible"], 1)
        self.assertEqual(res["num_infeasible"], 1)
        self.assertIn(
            "MESH_MISMATCH",
            res["rejected_infeasible"][0]["rejection_reason"],
        )

    def test_compare_specs_rejects_embedded_candidates_and_sweep_tuning_flags(
            self) -> None:
        """--compare-specs rejects embedded parallelism_candidates and --sweep-hbm-margin/--sweep-top-k."""
        import tempfile

        spec = _make_training_spec(
            "llama3_8b",
            "v6e-8",
            global_batch_size=32,
            seq_len=2048,
            remat_policy="full",
        )
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "s1.json")
            p2 = os.path.join(tmp, "s2.json")
            with open(p1, "w", encoding="utf-8") as f:
                json.dump(spec, f)
            spec_with_cands = dict(spec)
            spec_with_cands["parallelism_candidates"] = [{"fsdp": 8}]
            with open(p2, "w", encoding="utf-8") as f:
                json.dump(spec_with_cands, f)

            with self.assertRaisesRegex(ValueError, "parallelism_candidates"):
                cli.run_compare_specs(
                    compare_specs=[p1, p2],
                    comparison_output_path=os.path.join(tmp, "cmp.json"),
                    output_path=os.path.join(tmp, "out.json"),
                )
            with self.assertRaisesRegex(ValueError, "--compare-specs"):
                cli.main([
                    "--compare-specs",
                    f"{p1},{p1}",
                    "--sweep-hbm-margin",
                    "0.85",
                    "--output-dir",
                    tmp,
                ])
            with self.assertRaisesRegex(ValueError, "--compare-specs"):
                cli.main([
                    "--compare-specs",
                    f"{p1},{p1}",
                    "--sweep-top-k",
                    "5",
                    "--output-dir",
                    tmp,
                ])

    def test_cp_shards_seq_len_not_batch_enumeration_and_microbatch(
            self) -> None:
        """CP shards sequence length S, not batch B (data_parallel_ways = dp*fsdp*ep)."""
        # 1. Auto-enumeration on v7x_16 (n_devices=32) with GBS=16, S=4096,
        #    allow_ep=True, allow_cp=True must include (dp=1, fsdp=4, ep=4, cp=2)
        #    since dp*fsdp*ep = 16 divides GBS=16 and cp=2 divides S=4096.
        spec_enum = _make_training_spec(
            "deepseek_v3",
            "v7x_16",
            parallelism={
                "dp": 1,
                "fsdp": 4,
                "ep": 4,
                "cp": 2,
                "tp": 1,
                "pp": 1,
            },
            global_batch_size=16,
            seq_len=4096,
            remat_policy="full",
        )
        cands, n_devices = parallelism_sweep.enumerate_parallelism_candidates(
            spec_enum,
            allow_ep=True,
            allow_cp=True,
            remat_modes="full",
            max_candidates=None,
        )
        self.assertEqual(n_devices, 32)
        self.assertTrue(
            any(c["dp"] == 1 and c["fsdp"] == 4 and c["ep"] == 4
                and c["cp"] == 2 and c["tp"] == 1 and c["pp"] == 1
                for c in cands),
            "Expected (dp=1, fsdp=4, ep=4, cp=2) to be auto-enumerated.",
        )

        # 2. Explicit microbatch_size=1 on GBS=32, fsdp=4, ep=4, cp=2 gives
        #    micro_global=16 and ga_steps=2.
        spec_cp = _make_training_spec(
            "deepseek_v3",
            "v7x_16",
            parallelism={
                "dp": 1,
                "fsdp": 4,
                "ep": 4,
                "cp": 2,
                "tp": 1,
                "pp": 1,
            },
            global_batch_size=32,
            seq_len=4096,
            remat_policy="full",
        )
        cand_spec, _, _, ga_steps, mbs_out = (
            parallelism_sweep._build_candidate_spec(
                spec_cp,
                {
                    "dp": 1,
                    "fsdp": 4,
                    "ep": 4,
                    "cp": 2,
                    "microbatch_size": 1,
                },
                "full",
            ))
        self.assertEqual(mbs_out, 1)
        self.assertEqual(ga_steps, 2)
        self.assertEqual(cand_spec["training_config"]["global_batch_size"], 16)

        # 3. Explicit gradient_accumulation_steps=2 on the same spec evaluates
        #    cleanly without a false ValueError.
        res_ga = parallelism_sweep.sweep_parallelism(
            spec_cp,
            candidates=[{
                "dp": 1,
                "fsdp": 4,
                "ep": 4,
                "cp": 2,
                "gradient_accumulation_steps": 2,
            }],
        )
        all_rows = res_ga["ranked_candidates"] + res_ga["rejected_infeasible"]
        self.assertEqual(len(all_rows), 1)
        self.assertEqual(all_rows[0].get("gradient_accumulation_steps"), 2)
        self.assertNotIn("EVAL_ERROR",
                         str(all_rows[0].get("rejection_reason") or ""))

    def test_hbm_budget_resolved_when_baseline_presupplied_and_all_fail(
            self) -> None:
        """hbm_budget_gib is resolved from norm_base even if all candidates fail."""
        spec = _make_training_spec(
            "llama3_8b",
            "v6e-8",
            parallelism={"fsdp": 8},
            global_batch_size=32,
            seq_len=2048,
            remat_policy="full",
        )
        res = parallelism_sweep.sweep_parallelism(
            spec,
            candidates=[{
                "fsdp": 4,
                "tp": 1,
            }],
            hbm_margin=0.90,
            baseline_step_time_ms=100.0,
        )
        self.assertEqual(res["num_evaluated"], 1)
        self.assertEqual(res["num_feasible"], 0)
        self.assertEqual(res["num_infeasible"], 1)
        self.assertIn("MESH_MISMATCH",
                      res["rejected_infeasible"][0]["rejection_reason"])
        self.assertAlmostEqual(res["hbm_budget_gib"], 28.8, places=4)


if __name__ == "__main__":
    unittest.main()
