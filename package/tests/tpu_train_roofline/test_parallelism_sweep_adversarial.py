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
"""Adversarial regression tests for parallelism_sweep, aggregator PP/DP, and CLI."""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import unittest
from typing import Any
from unittest import mock

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_TESTS_DIR, "..", "..", ".."))
_ROOFLINE_DIR = os.path.join(_REPO_ROOT, "package", "scripts",
                             "tpu-train-roofline")
for _p in (_ROOFLINE_DIR, _TESTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import formatter  # noqa: E402

import api  # noqa: E402
import cli  # noqa: E402
import core.registry as registry  # noqa: E402
import fixtures  # noqa: E402
import parallelism_sweep as ps  # noqa: E402


def _make_spec(
    arch: str = "llama3_8b",
    hw: str = "v6e-8",
    par: dict[str, Any] | None = None,
    gbs: int = 32,
    seq: int = 2048,
    remat: str = "full",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    params, comps = fixtures.get_arch_fixture(arch)
    spec: dict[str, Any] = {
        "model":
        "custom",
        "hardware":
        hw,
        "regime":
        "training",
        "model_overrides":
        dict(params),
        "components":
        list(comps),
        "parallelism": (par if par is not None else {
            "dp": 1,
            "fsdp": 8,
            "tp": 1,
            "pp": 1,
            "cp": 1
        }),
        "training_config": {
            "global_batch_size": gbs,
            "seq_len": seq,
            "remat_policy": remat,
        },
    }
    if extra:
        spec.update(extra)
    return spec


def _all_rows(res: dict[str, Any]) -> list[dict[str, Any]]:
    return list(res["ranked_candidates"]) + list(res["rejected_infeasible"])


class ParallelismSweepAdversarialTest(unittest.TestCase):
    """Covers stratified truncation, divisibility, PP bubble, DP GA, and edge cases."""

    def test_stratified_truncation_preserves_tp_diversity_and_whole_meshes(
            self) -> None:
        spec = _make_spec("llama3_70b",
                          "v6e-256",
                          par={
                              "fsdp": 256,
                              "tp": 1
                          },
                          gbs=1024)
        full, _ = ps.enumerate_parallelism_candidates(spec,
                                                      allow_pp=True,
                                                      allow_cp=True,
                                                      max_candidates=None)
        capped, _ = ps.enumerate_parallelism_candidates(spec,
                                                        allow_pp=True,
                                                        allow_cp=True)
        self.assertGreater(len(full), len(capped))
        self.assertEqual({c["tp"] for c in capped}, {c["tp"] for c in full})
        last = capped[-1]
        modes = {
            c["remat_mode"]
            for c in capped
            if all(c[a] == last[a]
                   for a in ("dp", "fsdp", "tp", "pp", "ep", "cp"))
        }
        self.assertEqual(modes, {"none", "selective", "full"})

    def test_emit_result_json_includes_truncated_from(self) -> None:
        spec = _make_spec("llama3_70b",
                          "v6e-256",
                          par={
                              "fsdp": 256,
                              "tp": 1
                          },
                          gbs=1024)
        with tempfile.TemporaryDirectory() as tmp:
            out_json = os.path.join(tmp, "out.json")
            out_md = os.path.join(tmp, "out.md")
            res_json = os.path.join(tmp, "result.json")
            cli.run_cli(
                spec_path=spec,
                output_path=out_json,
                render_md_path=out_md,
                emit_result_json=res_json,
                sweep_parallelism="auto",
                sweep_allow_pp=True,
                sweep_allow_cp=True,
                sweep_max_candidates=12,
            )
            with open(res_json, encoding="utf-8") as f:
                result = json.load(f)
            self.assertIn("truncated_from",
                          result["results"]["parallelism_sweep"])
            self.assertGreater(
                result["results"]["parallelism_sweep"]["truncated_from"], 12)

    def test_explicit_candidates_enforce_architecture_divisibility_and_batch(
            self) -> None:
        spec = _make_spec(par={"dp": 3, "fsdp": 8, "tp": 1}, gbs=48)
        res = ps.sweep_parallelism(
            spec,
            candidates=[
                {
                    "label": "tp3",
                    "tp": 3,
                    "fsdp": 8,
                    "dp": 1
                },
                {
                    "label": "pp3",
                    "pp": 3,
                    "fsdp": 8,
                    "dp": 1
                },
                {
                    "label": "cp3",
                    "cp": 3,
                    "fsdp": 8,
                    "dp": 1
                },
                {
                    "label": "ep3_dense",
                    "ep": 3,
                    "fsdp": 8,
                    "dp": 1
                },
                {
                    "label": "baseline",
                    "dp": 3,
                    "fsdp": 8
                },
            ],
        )
        by_label = {r["label"]: r for r in _all_rows(res)}
        for lbl in ("tp3", "pp3", "cp3", "ep3_dense"):
            self.assertFalse(by_label[lbl]["feasible"])
            self.assertIn("INVALID_MESH", by_label[lbl]["rejection_reason"])
        self.assertEqual(res["best"]["label"], "baseline")

        # Fractional per-rank batch (B=4 over fsdp=8) rejected as INVALID_MESH.
        spec_b4 = _make_spec(gbs=4)
        res_b4 = ps.sweep_parallelism(
            spec_b4,
            candidates=[
                {
                    "label": "frac",
                    "fsdp": 8
                },
                {
                    "label": "ok",
                    "fsdp": 4,
                    "tp": 2
                },
            ],
        )
        by_b4 = {r["label"]: r for r in _all_rows(res_b4)}
        self.assertFalse(by_b4["frac"]["feasible"])
        self.assertIn("INVALID_MESH", by_b4["frac"]["rejection_reason"])

        # pp > L rejected as INVALID_MESH, not HBM_OOM.
        spec_64 = _make_spec(par={"dp": 8, "fsdp": 8, "tp": 1}, gbs=64)
        res_pp = ps.sweep_parallelism(spec_64,
                                      candidates=[{
                                          "label": "pp64",
                                          "pp": 64,
                                          "fsdp": 1,
                                          "dp": 1
                                      }])
        r_pp = _all_rows(res_pp)[0]
        self.assertFalse(r_pp["feasible"])
        self.assertIn("INVALID_MESH", r_pp["rejection_reason"])

    def test_hybrid_h_kv_global_and_stale_num_experts_gated(self) -> None:
        spec = _make_spec(gbs=64)
        spec["model_overrides"]["global_num_kv_heads"] = 2
        spec["model_overrides"]["num_experts"] = 8
        spec["model_overrides"]["num_moe_layers"] = 0
        cands, _ = ps.enumerate_parallelism_candidates(spec,
                                                       allow_ep=True,
                                                       remat_modes="full")
        self.assertEqual({c["tp"] for c in cands}, {1, 2})
        self.assertEqual({c["ep"] for c in cands}, {1})

        # Non-multiple global_num_kv_heads (e.g. 3 with power-of-2 TP) still rejects tp > 1.
        spec_nonmult = _make_spec(gbs=64)
        spec_nonmult["model_overrides"]["global_num_kv_heads"] = 3
        cands_nm, _ = ps.enumerate_parallelism_candidates(spec_nonmult,
                                                          remat_modes="full")
        self.assertEqual({c["tp"] for c in cands_nm}, {1})

    def test_training_pp_bubble_and_once_per_step_dp_allreduce(self) -> None:
        spec = _make_spec(gbs=64, remat="full")
        res_pp = ps.sweep_parallelism(
            spec,
            candidates=[
                {
                    "label": "fsdp8",
                    "fsdp": 8,
                    "tp": 1,
                    "pp": 1
                },
                {
                    "label": "fsdp2_pp4",
                    "fsdp": 2,
                    "tp": 1,
                    "pp": 4
                },
            ],
            hbm_margin=1.0,
        )
        rows_pp = {r["label"]: r for r in _all_rows(res_pp)}
        self.assertGreater(
            rows_pp["fsdp2_pp4"]["step_time_ms"] /
            rows_pp["fsdp8"]["step_time_ms"],
            2.0,
        )

        # Pure DP with ga=8 must not scale once-per-step DP AllReduce by 8x.
        spec_dp = _make_spec(par={
            "dp": 8,
            "fsdp": 1,
            "tp": 1
        },
                             gbs=64,
                             remat="full")
        res_dp = ps.sweep_parallelism(
            spec_dp,
            candidates=[
                {
                    "label": "ga1",
                    "dp": 8,
                    "fsdp": 1,
                    "tp": 1
                },
                {
                    "label": "ga8",
                    "dp": 8,
                    "fsdp": 1,
                    "tp": 1,
                    "gradient_accumulation_steps": 8,
                },
            ],
            hbm_margin=1.0,
        )
        rows_dp = {r["label"]: r for r in _all_rows(res_dp)}
        ga1_comm = (rows_dp["ga1"]["step_time_ms"] *
                    rows_dp["ga1"]["comm_overhead_pct"] / 100.0)
        ga8_comm = (rows_dp["ga8"]["step_time_ms"] *
                    rows_dp["ga8"]["comm_overhead_pct"] / 100.0)
        self.assertLess(ga8_comm / max(ga1_comm, 1e-9), 1.5)

    def test_backend_options_parameters_and_conventions_do_not_break_sweep(
            self) -> None:
        spec = _make_spec(
            gbs=64,
            seq=4096,
            remat="full",
            extra={
                "backend_options": {
                    "analytic_roofline": {
                        "parameters": {
                            "B": 128,
                            "S": 2048
                        },
                        "modeling_conventions": {
                            "recompute_policy": "full"
                        },
                    }
                }
            },
        )
        res = ps.sweep_parallelism(
            spec,
            candidates=[
                {
                    "label": "ga1_full",
                    "fsdp": 8,
                    "remat_mode": "full"
                },
                {
                    "label": "ga2_full",
                    "fsdp": 8,
                    "remat_mode": "full",
                    "gradient_accumulation_steps": 2,
                },
                {
                    "label": "ga1_none",
                    "fsdp": 8,
                    "remat_mode": "none"
                },
            ],
            hbm_margin=1.0,
        )
        rows = {r["label"]: r for r in _all_rows(res)}
        self.assertLess(
            rows["ga2_full"]["step_time_ms"] /
            rows["ga1_full"]["step_time_ms"],
            1.8,
        )
        self.assertNotAlmostEqual(
            rows["ga1_none"]["hbm_total_gib"],
            rows["ga1_full"]["hbm_total_gib"],
            places=2,
        )

    def test_dual_core_fsdp_cross_cores_and_auto_granularity(self) -> None:
        spec_cc = _make_spec(
            hw="tpu7x-8",
            par={
                "dp": 1,
                "fsdp": 4,
                "tp": 1,
                "fsdp_cross_cores": True
            },
        )
        imp = ps.sweep_parallelism(spec_cc, candidates=[{}])["best"]
        exp = ps.sweep_parallelism(spec_cc, candidates=[{"fsdp": 8}])["best"]
        self.assertEqual(imp["label"], exp["label"])
        self.assertAlmostEqual(imp["step_time_ms"],
                               exp["step_time_ms"],
                               places=3)
        res_auto = ps.sweep_parallelism(spec_cc,
                                        candidates="auto",
                                        remat_modes="full")
        same = [
            r for r in _all_rows(res_auto)
            if r["parallelism"]["fsdp"] == 8 and r["parallelism"]["tp"] == 1
        ]
        self.assertEqual(len(same), 1)
        self.assertAlmostEqual(same[0]["speedup_vs_baseline"], 1.0, places=3)

        # device_granularity="auto" on dual-core accepts both chip & core explicit meshes.
        spec_auto = _make_spec(
            hw="tpu7x-8",
            par={
                "fsdp": 4,
                "tp": 1
            },
            gbs=64,
        )
        res_gran = ps.sweep_parallelism(
            spec_auto,
            candidates=[
                {
                    "label": "chip_4",
                    "fsdp": 4,
                    "tp": 1
                },
                {
                    "label": "core_8",
                    "fsdp": 8,
                    "tp": 1
                },
            ],
            hbm_margin=1.0,
        )
        rows_gran = {r["label"]: r for r in _all_rows(res_gran)}
        self.assertTrue(rows_gran["core_8"]["feasible"])

    def test_subslice_base_sweeps_like_for_like_and_empty_par_speedup_none(
            self) -> None:
        # Explicit sub-slice base_spec (4 of 8 chips) auto-sweeps 4-chip meshes
        # like-for-like so speedup_vs_baseline is computed rather than dropped.
        spec_under = _make_spec(par={"dp": 1, "fsdp": 4, "tp": 1})
        res_auto = ps.sweep_parallelism(spec_under,
                                        candidates="auto",
                                        remat_modes="full",
                                        hbm_margin=1.0)
        rows_under = _all_rows(res_auto)
        self.assertGreater(len(rows_under), 0)
        for row in rows_under:
            self.assertEqual(ps._rank_product(row["parallelism"]), 4)
            self.assertIsNotNone(row["speedup_vs_baseline"])

        res_own = ps.sweep_parallelism(spec_under, candidates=[{}])
        self.assertNotIn("MESH_MISMATCH",
                         str(_all_rows(res_own)[0].get("rejection_reason")))

        # Omitted parallelism ({}) auto-sweeps the full 8-chip slice (no
        # like-for-like 1-chip vs 8-chip speedup).
        spec_empty_par = _make_spec(par={})
        res_empty = ps.sweep_parallelism(spec_empty_par,
                                         candidates="auto",
                                         remat_modes="full")
        self.assertIsNone(res_empty["best"]["speedup_vs_baseline"])

    def test_stray_sweep_flags_missing_regime_and_empty_embedded(self) -> None:
        spec = _make_spec()
        with self.assertRaisesRegex(ValueError, "--sweep-\\* tuning flags"):
            cli.run_cli(spec_path=spec,
                        output_path=None,
                        sweep_allow_pp=True,
                        sweep_max_tp=4)

        spec_no_regime = _make_spec()
        del spec_no_regime["regime"]
        with self.assertRaisesRegex(ValueError, "training"):
            ps.sweep_parallelism(spec_no_regime, candidates=[{"fsdp": 8}])

        spec_empty_cands = _make_spec(extra={"parallelism_candidates": []})
        with self.assertRaises(ValueError):
            ps.sweep_parallelism(spec_empty_cands, candidates=None)

    def test_mesh_mismatch_before_mbs_and_dedup_and_edge_cases(self) -> None:
        spec = _make_spec(gbs=32, remat="full")
        # MESH_MISMATCH with mbs=16 must not crash the sweep.
        res_mm = ps.sweep_parallelism(
            spec,
            candidates=[
                {
                    "label": "good",
                    "fsdp": 8
                },
                {
                    "label": "bad_mesh_mbs",
                    "fsdp": 16,
                    "microbatch_size": 16,
                },
            ],
        )
        self.assertEqual(res_mm["num_feasible"], 1)
        self.assertEqual(res_mm["num_infeasible"], 1)
        self.assertIn("MESH_MISMATCH",
                      res_mm["rejected_infeasible"][0]["rejection_reason"])

        # Equivalent mbs vs ga deduplicate.
        res_mbs_ga = ps.sweep_parallelism(
            spec,
            candidates=[
                {
                    "fsdp": 8,
                    "microbatch_size": 1
                },
                {
                    "fsdp": 8,
                    "gradient_accumulation_steps": 4
                },
            ],
        )
        self.assertEqual(res_mbs_ga["num_evaluated"], 1)

        # Equivalent remat modes none/minimal deduplicate.
        res_remat = ps.sweep_parallelism(
            spec,
            candidates=[
                {
                    "fsdp": 8,
                    "remat_mode": "none"
                },
                {
                    "fsdp": 8,
                    "remat_mode": "minimal"
                },
            ],
        )
        self.assertEqual(res_remat["num_evaluated"], 1)

        # Label dedup avoids #idx collision.
        res_lbl = ps.sweep_parallelism(
            spec,
            candidates=[
                {
                    "label": "a",
                    "fsdp": 8,
                    "remat_mode": "full"
                },
                {
                    "label": "a#2",
                    "fsdp": 4,
                    "tp": 2,
                    "remat_mode": "full"
                },
                {
                    "label": "a",
                    "fsdp": 2,
                    "tp": 4,
                    "remat_mode": "full"
                },
            ],
        )
        labels = [r["label"] for r in _all_rows(res_lbl)]
        self.assertEqual(len(labels), len(set(labels)))

        # Bool hbm_margin rejected; AUTO case-insensitive; inf baseline valid JSON.
        with self.assertRaises(ValueError):
            ps.sweep_parallelism(spec,
                                 candidates=[{
                                     "fsdp": 8
                                 }],
                                 hbm_margin=True)  # type: ignore[arg-type]
        res_auto_upper = ps.sweep_parallelism(spec,
                                              candidates="AUTO",
                                              remat_modes="full")
        self.assertGreater(res_auto_upper["num_evaluated"], 1)
        res_inf = ps.sweep_parallelism(spec,
                                       candidates=[{
                                           "fsdp": 8
                                       }],
                                       baseline_step_time_ms=float("inf"))
        json.dumps(res_inf, allow_nan=False)

        # Backticks in label escaped in Markdown.
        res_bt = ps.sweep_parallelism(spec,
                                      candidates=[{
                                          "fsdp": 8,
                                          "label": "x`y"
                                      }])
        md = "\n".join(
            formatter._render_parallelism_sweep_section(
                {"parallelism_sweep": res_bt}))
        row_line = next(ln for ln in md.splitlines()
                        if ln.startswith("| **`x"))
        first_cell = row_line.split(" | ")[0]
        self.assertEqual(first_cell.count("`") % 2, 0)
        self.assertNotIn("`x`y`", first_cell)

    def test_fail_closed_engine_errors_and_invalid_outputs(self) -> None:
        spec = _make_spec()
        cands = [{"fsdp": 8, "tp": 1}, {"fsdp": 4, "tp": 2}]
        real = api.evaluate_roofline_spec

        def _patch(mutate):

            def fake(spec_dict):
                res = real(spec_dict)
                if (spec_dict.get("parallelism") or {}).get("tp") == 2:
                    mutate(res)
                return res

            return mock.patch.object(api, "evaluate_roofline_spec", fake)

        with _patch(lambda r: r.native_result["summary"].update(
            {"total_step_time_ms": 0.0})):
            res = ps.sweep_parallelism(spec,
                                       candidates=cands,
                                       baseline_step_time_ms=500.0)
            self.assertGreater(res["best"]["step_time_ms"], 0.0)
            self.assertEqual(res["num_infeasible"], 1)

        with _patch(lambda r: r.native_result["summary"].update(
            {"total_step_time_ms": float("nan")})):
            res = ps.sweep_parallelism(spec,
                                       candidates=cands,
                                       baseline_step_time_ms=500.0)
            self.assertEqual(res["num_infeasible"], 1)

        with _patch(lambda r: r.native_result.pop("hbm_budget", None)):
            res = ps.sweep_parallelism(spec,
                                       candidates=cands,
                                       baseline_step_time_ms=500.0)
            self.assertEqual(res["num_infeasible"], 1)

        def _boom(_res):
            raise registry.ComponentNotFoundError("boom")

        with _patch(_boom):
            res = ps.sweep_parallelism(spec,
                                       candidates=cands,
                                       baseline_step_time_ms=500.0)
            self.assertEqual(res["num_evaluated"], 2)
            self.assertEqual(res["num_feasible"], 1)

    def test_exposed_dp_allreduce_once_per_step_default_overlap_dcn_and_ici(
            self) -> None:
        # Multi-slice DCN DP under default per_pass_module overlap reports
        # non-zero dp_serialized_comm_time_ms for both pp=1 and pp=4.
        spec_dcn = _make_spec(par={
            "dp": 2,
            "fsdp": 8,
            "tp": 1,
            "pp": 1
        },
                              gbs=64,
                              seq=512,
                              remat="full")
        s_pp1 = api.evaluate_roofline_spec(spec_dcn).native_result["summary"]
        self.assertGreater(s_pp1["dp_serialized_comm_time_ms"], 0.0)
        self.assertAlmostEqual(s_pp1["dp_serialized_comm_time_ms"],
                               s_pp1["total_dp_comm_time_ms"],
                               places=3)

        spec_dcn_pp4 = _make_spec(par={
            "dp": 2,
            "fsdp": 2,
            "tp": 1,
            "pp": 4
        },
                                  gbs=64,
                                  seq=512,
                                  remat="full")
        s_pp4 = api.evaluate_roofline_spec(
            spec_dcn_pp4).native_result["summary"]
        self.assertGreater(s_pp4["dp_serialized_comm_time_ms"], 0.0)

        # Single-slice ICI DP with ga=8 under default per_pass_module overlap
        # must count exposed DP AllReduce once (matching layer-overlap speedup).
        cands_dp = [
            {
                "label": "ga1",
                "dp": 8,
                "fsdp": 1,
                "tp": 1
            },
            {
                "label": "ga8",
                "dp": 8,
                "fsdp": 1,
                "tp": 1,
                "gradient_accumulation_steps": 8,
            },
        ]
        res_def = ps.sweep_parallelism(_make_spec(par={
            "dp": 8,
            "fsdp": 1,
            "tp": 1
        },
                                                  gbs=64,
                                                  remat="full"),
                                       candidates=cands_dp,
                                       hbm_margin=1.0)
        spec_layer = _make_spec(par={
            "dp": 8,
            "fsdp": 1,
            "tp": 1
        },
                                gbs=64,
                                remat="full")
        spec_layer["training_config"]["fsdp_comm_overlap_window"] = "layer"
        res_layer = ps.sweep_parallelism(spec_layer,
                                         candidates=cands_dp,
                                         hbm_margin=1.0)
        sp_def = {
            r["label"]: r
            for r in _all_rows(res_def)
        }["ga8"]["speedup_vs_baseline"]
        sp_lay = {
            r["label"]: r
            for r in _all_rows(res_layer)
        }["ga8"]["speedup_vs_baseline"]
        self.assertAlmostEqual(sp_def, sp_lay, delta=0.05)

        # Once-per-step head/optimizer_step is excluded from GA scaling.
        spec_opt = _make_spec(gbs=64, remat="full")
        real_eval = api.evaluate_roofline_spec

        def _with_opt_step(sp):
            r = real_eval(sp)
            r.native_result["summary"]["optimizer_step_time_ms"] = 100.0
            r.native_result["summary"]["total_step_time_ms"] += 100.0
            return r

        with mock.patch.object(api, "evaluate_roofline_spec", _with_opt_step):
            res_opt = ps.sweep_parallelism(
                spec_opt,
                candidates=[
                    {
                        "label": "ga1",
                        "fsdp": 8,
                        "tp": 1
                    },
                    {
                        "label": "ga4",
                        "fsdp": 8,
                        "tp": 1,
                        "gradient_accumulation_steps": 4,
                    },
                ],
                hbm_margin=1.0,
            )
        rows_opt = {r["label"]: r for r in _all_rows(res_opt)}
        # Without optimizer_step exclusion, 100ms would become 400ms (+300ms).
        # Verify ga4 step time matches 4 * micro_non_opt + 100ms (once).
        micro_ga4 = real_eval(
            ps._build_candidate_spec(spec_opt, {
                "fsdp": 8,
                "tp": 1,
                "gradient_accumulation_steps": 4
            }, "full")[0]).native_result["summary"]["total_step_time_ms"]
        self.assertAlmostEqual(rows_opt["ga4"]["step_time_ms"],
                               4.0 * micro_ga4 + 100.0,
                               places=3)

    def test_pp_1f1b_in_flight_activation_hbm_and_stage_index_invariance(
            self) -> None:
        # 1F1B with pp=4, ga=8 holds min(4, 8)=4 in-flight microbatches on stage 0.
        spec = _make_spec(gbs=64, seq=2048, remat="none")
        run_ga1 = api.evaluate_roofline_spec(
            ps._build_candidate_spec(spec, {
                "dp": 1,
                "fsdp": 2,
                "tp": 1,
                "pp": 4
            }, "none")[0])
        run_ga8 = api.evaluate_roofline_spec(
            ps._build_candidate_spec(
                spec,
                {
                    "dp": 1,
                    "fsdp": 2,
                    "tp": 1,
                    "pp": 4,
                    "gradient_accumulation_steps": 8,
                },
                "none",
            )[0])
        act_ga1 = run_ga1.native_result["hbm_budget"]["activations_peak_gb"]
        act_ga8 = run_ga8.native_result["hbm_budget"]["activations_peak_gb"]
        ratio_pp4 = act_ga8 / act_ga1
        self.assertGreater(ratio_pp4, 0.35)
        self.assertLess(ratio_pp4, 0.65)

        # With pp=1, ga=8 does not hold multiple in-flight microbatches, so
        # activation HBM drops to ~1/8 (proving the pp_deg > 1 guard).
        run_pp1_ga1 = api.evaluate_roofline_spec(
            ps._build_candidate_spec(spec, {
                "dp": 1,
                "fsdp": 8,
                "tp": 1,
                "pp": 1
            }, "none")[0])
        run_pp1_ga8 = api.evaluate_roofline_spec(
            ps._build_candidate_spec(
                spec,
                {
                    "dp": 1,
                    "fsdp": 8,
                    "tp": 1,
                    "pp": 1,
                    "gradient_accumulation_steps": 8,
                },
                "none",
            )[0])
        act_pp1_ga1 = run_pp1_ga1.native_result["hbm_budget"][
            "activations_peak_gb"]
        act_pp1_ga8 = run_pp1_ga8.native_result["hbm_budget"][
            "activations_peak_gb"]
        self.assertLess(act_pp1_ga8 / act_pp1_ga1, 0.25)

        # PP step time is independent of pp_stage_index, emits a bubble row,
        # and does not inflate MegaKernel speedup by PPx.
        steps = []
        for s_idx in (0, 3):
            sp = _make_spec(par={
                "fsdp": 2,
                "tp": 1,
                "pp": 4,
                "pp_stage_index": s_idx
            },
                            gbs=64)
            res_s = api.evaluate_roofline_spec(sp).native_result
            steps.append(res_s["summary"]["total_step_time_ms"])
            mod_ids = {m["id"] for m in res_s["modules"]}
            self.assertIn("pp_pipeline_bubble", mod_ids)
            mk_speedup = res_s["summary"]["megakernel"]["unavoidable_memory"][
                "speedup_vs_per_kernel"]
            self.assertLess(mk_speedup, 2.5)
        self.assertAlmostEqual(steps[0], steps[1], places=4)

        # pp_layers and pp_stage_index are preserved when candidate keeps base
        # pp, and stripped when candidate changes pp.
        sp_pp = _make_spec(
            par={
                "fsdp": 2,
                "tp": 1,
                "pp": 4,
                "pp_layers": [6, 8, 8, 10],
                "pp_stage_index": 2,
            },
            gbs=64,
        )
        same_pp_spec = ps._build_candidate_spec(sp_pp, {
            "fsdp": 2,
            "tp": 1,
            "pp": 4,
        }, "default")[0]
        self.assertEqual(same_pp_spec["parallelism"].get("pp_layers"),
                         [6, 8, 8, 10])
        self.assertEqual(same_pp_spec["parallelism"].get("pp_stage_index"), 2)
        diff_pp_spec = ps._build_candidate_spec(sp_pp, {
            "fsdp": 4,
            "tp": 1,
            "pp": 2,
        }, "default")[0]
        self.assertNotIn("pp_layers", diff_pp_spec["parallelism"])
        self.assertNotIn("pp_stage_index", diff_pp_spec["parallelism"])

    def test_backend_options_parallelism_stripped_and_remat_seeded(
            self) -> None:
        # Parallelism keys in backend_options.*.parameters must not clobber candidates.
        spec_pin = _make_spec(
            gbs=64,
            extra={
                "backend_options": {
                    "analytic_roofline": {
                        "parameters": {
                            "FSDP": 8,
                            "TP": 1
                        }
                    }
                }
            },
        )
        res_pin = ps.sweep_parallelism(
            spec_pin,
            candidates=[
                {
                    "label": "fsdp8",
                    "fsdp": 8,
                    "tp": 1
                },
                {
                    "label": "tp4",
                    "fsdp": 2,
                    "tp": 4
                },
            ],
            hbm_margin=1.0,
        )
        rows_pin = {r["label"]: r for r in _all_rows(res_pin)}
        self.assertNotAlmostEqual(rows_pin["fsdp8"]["step_time_ms"],
                                  rows_pin["tp4"]["step_time_ms"],
                                  places=3)

        # Base remat from backend_options modeling_conventions is preserved.
        spec_conv = _make_spec(
            gbs=64,
            extra={
                "backend_options": {
                    "analytic_roofline": {
                        "modeling_conventions": {
                            "recompute_policy": "full"
                        }
                    }
                }
            },
        )
        del spec_conv["training_config"]["remat_policy"]
        res_conv = ps.sweep_parallelism(spec_conv,
                                        candidates=[{
                                            "label": "same",
                                            "fsdp": 8,
                                            "tp": 1
                                        }],
                                        hbm_margin=1.0)
        row_same = _all_rows(res_conv)[0]
        self.assertEqual(row_same["remat_mode"], "full")
        self.assertEqual(row_same["speedup_vs_baseline"], 1.0)

    def test_cli_vs_api_hbm_budget_and_dual_core_granularity_guards(
            self) -> None:
        spec = _make_spec(hw="tpu7x-8",
                          par={
                              "dp": 1,
                              "fsdp": 4,
                              "tp": 1
                          },
                          gbs=64)
        cands = [
            {
                "label": "core8",
                "fsdp": 8,
                "tp": 1
            },
            {
                "label": "chip4",
                "fsdp": 4,
                "tp": 1
            },
        ]
        api_res = ps.sweep_parallelism(spec, candidates=cands, hbm_margin=0.90)
        rev_res = ps.sweep_parallelism(spec,
                                       candidates=list(reversed(cands)),
                                       hbm_margin=0.90,
                                       baseline_step_time_ms=500.0)
        self.assertEqual(api_res["hbm_budget_gib"], rev_res["hbm_budget_gib"])
        with tempfile.TemporaryDirectory() as tmp:
            cli_out = cli.run_cli(
                spec_path=spec,
                output_path=os.path.join(tmp, "out.json"),
                render_md_path=os.path.join(tmp, "out.md"),
                sweep_parallelism=cands,
                sweep_hbm_margin=0.90,
            )
            self.assertEqual(api_res["hbm_budget_gib"],
                             cli_out["parallelism_sweep"]["hbm_budget_gib"])

        # hardware_overrides.device_granularity="chip" rejects 8-rank core mesh.
        spec_chip = _make_spec(
            hw="tpu7x-8",
            par={
                "dp": 1,
                "fsdp": 4,
                "tp": 1
            },
            gbs=64,
            extra={"hardware_overrides": {
                "device_granularity": "chip"
            }},
        )
        res_chip = ps.sweep_parallelism(spec_chip,
                                        candidates=cands,
                                        hbm_margin=1.0)
        rows_chip = {r["label"]: r for r in _all_rows(res_chip)}
        self.assertIn("MESH_MISMATCH",
                      str(rows_chip["core8"].get("rejection_reason")))

        # preserve_cross_cores only triggers at core granularity, not 4-chip mesh.
        spec_cc = _make_spec(
            hw="tpu7x-8",
            par={
                "dp": 1,
                "fsdp": 4,
                "tp": 1,
                "fsdp_cross_cores": True
            },
            gbs=64,
        )
        res_cc = ps.sweep_parallelism(spec_cc,
                                      candidates=cands,
                                      hbm_margin=1.0)
        rows_cc = {r["label"]: r for r in _all_rows(res_cc)}
        self.assertIsNotNone(rows_cc["chip4"]["speedup_vs_baseline"])

    def test_underfilled_base_and_multislice_in_slice_capacity_rejected(
            self) -> None:
        # Underfilled base (4 chips on v6e-8) rejects 8-chip candidate as MESH_MISMATCH.
        spec_u = _make_spec(par={"dp": 1, "fsdp": 4, "tp": 1}, gbs=16, seq=512)
        res_u = ps.sweep_parallelism(
            spec_u,
            candidates=[
                {
                    "label": "c4",
                    "fsdp": 4,
                    "tp": 1
                },
                {
                    "label": "c8",
                    "fsdp": 8,
                    "tp": 1
                },
            ],
            hbm_margin=1.0,
        )
        self.assertEqual(len(res_u["ranked_candidates"]), 1)
        self.assertEqual(res_u["ranked_candidates"][0]["label"], "c4")
        self.assertIn("MESH_MISMATCH",
                      res_u["rejected_infeasible"][0]["rejection_reason"])

        # Multi-slice base (dp=2, fsdp=8 on v6e-8) rejects in-slice > 8.
        spec_ms = _make_spec(par={"dp": 2, "fsdp": 8, "tp": 1}, gbs=64)
        res_ms = ps.sweep_parallelism(
            spec_ms,
            candidates=[
                {
                    "label": "valid",
                    "dp": 2,
                    "fsdp": 8,
                    "tp": 1
                },
                {
                    "label": "bad_fsdp16",
                    "dp": 1,
                    "fsdp": 16,
                    "tp": 1
                },
            ],
            hbm_margin=1.0,
        )
        self.assertEqual(res_ms["best"]["label"], "valid")
        self.assertIn("INVALID_MESH",
                      res_ms["rejected_infeasible"][0]["rejection_reason"])

    def test_remat_dedup_before_cap_tp_gt_h_kv_rejected_and_hygiene(
            self) -> None:
        # Canonical remat aliases deduplicated before max_candidates cap.
        spec_70b = _make_spec("llama3_70b",
                              "v6e-256",
                              par={
                                  "fsdp": 256,
                                  "tp": 1
                              },
                              gbs=1024)
        res_cap = ps.sweep_parallelism(spec_70b,
                                       candidates="auto",
                                       allow_pp=True,
                                       allow_cp=True,
                                       remat_modes="none,minimal",
                                       max_candidates=6,
                                       hbm_margin=1.0)
        self.assertEqual(res_cap["num_evaluated"], 6)

        # Training GQA divides KV heads by TP without replication, so tp > H_kv
        # must be rejected as INVALID_MESH (and omitted from auto sweeps).
        spec_mqa = _make_spec(gbs=16, seq=512, remat="full")
        spec_mqa["model_overrides"]["num_kv_heads"] = 1
        res_mqa = ps.sweep_parallelism(spec_mqa,
                                       candidates=[{
                                           "label": "tp4",
                                           "fsdp": 2,
                                           "tp": 4
                                       }],
                                       hbm_margin=1.0)
        row_mqa = _all_rows(res_mqa)[0]
        self.assertFalse(row_mqa["feasible"])
        self.assertIn("INVALID_MESH", str(row_mqa.get("rejection_reason")))
        auto_cands, _ = ps.enumerate_parallelism_candidates(spec_mqa,
                                                            max_tp=8,
                                                            remat_modes="full")
        self.assertTrue(all(c["tp"] == 1 for c in auto_cands))

        # Whitespace in base remat_policy stripped cleanly.
        spec_ws = _make_spec(gbs=64, remat="  full  ")
        res_ws = ps.sweep_parallelism(spec_ws,
                                      candidates=[{
                                          "fsdp": 8
                                      }],
                                      hbm_margin=1.0)
        self.assertEqual(_all_rows(res_ws)[0]["remat_mode"], "full")

        # --compare-specs rejects empty parallelism_candidates: [].
        spec_e1 = _make_spec(extra={
            "candidate_id": "a",
            "parallelism_candidates": []
        })
        spec_e2 = _make_spec(extra={"candidate_id": "b"})
        with self.assertRaisesRegex(ValueError, "parallelism_candidates"):
            cli.run_compare_specs([spec_e1, spec_e2], output_path=None)

        # Empty auto sweep renders accurate caption (not "exceeded the HBM budget").
        res_empty = ps.sweep_parallelism(_make_spec(gbs=3),
                                         candidates="auto",
                                         max_tp=1)
        md_empty = "\n".join(
            formatter._render_parallelism_sweep_section(
                {"parallelism_sweep": res_empty}))
        self.assertIn("no valid candidates were evaluated", md_empty)

        # Invalid auto-only tuning flags fail even with explicit candidates.
        with self.assertRaises(ValueError):
            ps.sweep_parallelism(_make_spec(),
                                 candidates=[{
                                     "fsdp": 8
                                 }],
                                 remat_modes="bogus")
        with self.assertRaises(ValueError):
            ps.sweep_parallelism(_make_spec(),
                                 candidates=[{
                                     "fsdp": 8
                                 }],
                                 max_tp=0)

    def test_pp_overlap_none_and_comm_overhead_pct_bounded(self) -> None:
        # PP > 1 with comm_compute_overlap="none" must be >= "default".
        spec_def = _make_spec(
            hw="v7x-64",
            par={
                "dp": 2,
                "fsdp": 16,
                "tp": 1,
                "pp": 2
            },
            gbs=1024,
            seq=4096,
            extra={
                "hardware_overrides": {
                    "device_granularity": "chip"
                },
                "backend_options": {
                    "analytic_roofline": {
                        "modeling_conventions": {
                            "comm_compute_overlap": "default"
                        }
                    }
                },
            },
        )
        spec_none = copy.deepcopy(spec_def)
        spec_none["backend_options"]["analytic_roofline"][
            "modeling_conventions"]["comm_compute_overlap"] = "none"
        t_def = api.evaluate_roofline_spec(
            spec_def).native_result["summary"]["total_step_time_ms"]
        t_none = api.evaluate_roofline_spec(
            spec_none).native_result["summary"]["total_step_time_ms"]
        self.assertGreaterEqual(t_none, t_def)

        # fsdp_overlap_mode="serialize" with PP/CP keeps comm_overhead_pct in [0, 100].
        spec_ser = _make_spec(
            arch="gemma4_26b",
            hw="v7x-16",
            par={
                "dp": 1,
                "fsdp": 1,
                "tp": 1
            },
            gbs=16,
            seq=512,
        )
        spec_ser["training_config"]["fsdp_overlap_mode"] = "serialize"
        res_ser = ps.sweep_parallelism(spec_ser,
                                       allow_pp=True,
                                       allow_cp=True,
                                       max_candidates=None,
                                       hbm_margin=1.0)
        for row in _all_rows(res_ser):
            self.assertGreaterEqual(row["comm_overhead_pct"], 0.0)
            self.assertLessEqual(row["comm_overhead_pct"], 100.0)

    def test_subslice_fsdp_cross_cores_explicit_tp_and_v7x_granularity(
            self) -> None:
        # Sub-slice fsdp_cross_cores=True (16 chips = 32 cores on v7x-64) must
        # keep per-core granularity for tp=2 rather than flipping to 32 chips.
        spec = _make_spec(
            hw="v7x-64",
            par={
                "dp": 1,
                "fsdp": 16,
                "tp": 1,
                "fsdp_cross_cores": True
            },
            gbs=1024,
            seq=4096,
        )
        sw = ps.sweep_parallelism(
            spec,
            candidates=[
                {
                    "label": "base_eq",
                    "fsdp": 32,
                    "tp": 1,
                    "remat_mode": "full"
                },
                {
                    "label": "with_tp2",
                    "fsdp": 16,
                    "tp": 2,
                    "remat_mode": "full"
                },
            ],
            hbm_margin=1.0,
        )
        rows = {r["label"]: r for r in _all_rows(sw)}
        self.assertIsNotNone(rows["with_tp2"]["speedup_vs_baseline"])
        self.assertNotIn("hbm_budget_gib", rows["with_tp2"])

        # Dual-core v7x-64 with fsdp=1 must resolve 32 chip-ranks (matching
        # omitted parallelism / fsdp=32), not 64 core-ranks.
        _, n_fsdp1 = ps.enumerate_parallelism_candidates(
            _make_spec(hw="v7x-64", par={
                "dp": 1,
                "fsdp": 1,
                "tp": 1
            }),
            remat_modes="full",
        )
        _, n_fsdp32 = ps.enumerate_parallelism_candidates(
            _make_spec(hw="v7x-64", par={
                "dp": 1,
                "fsdp": 32,
                "tp": 1
            }),
            remat_modes="full",
        )
        self.assertEqual(n_fsdp1, 32)
        self.assertEqual(n_fsdp1, n_fsdp32)

    def test_base_spec_existing_ga_preserved_and_bound_by_recomputed(
            self) -> None:
        # Base spec with gradient_accumulation_steps=8 preserves HBM and yields
        # speedup_vs_baseline == 1.0 for both identity and restated GA=8.
        for par in ({
                "dp": 1,
                "fsdp": 2,
                "tp": 1,
                "pp": 4
        }, {
                "dp": 1,
                "fsdp": 8,
                "tp": 1
        }):
            spec = _make_spec(par=par, gbs=64, seq=2048, remat="full")
            spec["training_config"]["gradient_accumulation_steps"] = 8
            base_hbm = api.evaluate_roofline_spec(
                spec).native_result["hbm_budget"]["total_required_gb"]
            res_id = ps.sweep_parallelism(spec,
                                          candidates=[dict(par)],
                                          hbm_margin=1.0)
            row_id = _all_rows(res_id)[0]
            self.assertAlmostEqual(row_id["hbm_total_gib"], base_hbm, places=2)
            self.assertEqual(row_id["speedup_vs_baseline"], 1.0)

            res_ga = ps.sweep_parallelism(
                spec,
                candidates=[dict(par, gradient_accumulation_steps=8)],
                hbm_margin=1.0,
            )
            self.assertEqual(_all_rows(res_ga)[0]["speedup_vs_baseline"], 1.0)

        # CLI with pp_mesh: [2] and gradient_accumulation_steps=4 must resolve
        # PP=2 from run_res.symbols so the identity candidate gets speedup 1.0.
        spec_pp_mesh = _make_spec(
            par={
                "fsdp": 4,
                "pp_mesh": [2]
            },
            gbs=64,
            seq=2048,
            remat="full",
        )
        spec_pp_mesh["training_config"]["gradient_accumulation_steps"] = 4
        cli_out = cli.run_cli(
            spec_path=spec_pp_mesh,
            output_path=None,
            no_what_if=True,
            sweep_parallelism=[{
                "dp": 1,
                "fsdp": 4,
                "tp": 1,
                "pp": 2
            }],
            sweep_hbm_margin=1.0,
        )
        cli_rows = _all_rows(cli_out["parallelism_sweep"])
        self.assertEqual(len(cli_rows), 1)
        self.assertEqual(cli_rows[0]["speedup_vs_baseline"], 1.0)

        # Pure DP + GA=32 amortizes DP comm so bound_by is recomputed.
        spec_dp = _make_spec(
            hw="v6e-8",
            par={
                "dp": 16,
                "fsdp": 1,
                "tp": 1
            },
            gbs=512,
            seq=2048,
            remat="full",
        )
        res_dp = ps.sweep_parallelism(
            spec_dp,
            candidates=[{
                "dp": 16,
                "fsdp": 1,
                "tp": 1,
                "gradient_accumulation_steps": 32,
                "remat_mode": "full",
            }],
            hbm_margin=1.0,
        )
        row_dp = _all_rows(res_dp)[0]
        self.assertLess(row_dp["comm_overhead_pct"], 50.0)
        self.assertNotEqual(row_dp["bound_by"], "Communication")

    def test_remat_dedup_distinct_modes_and_backend_options_stripped(
            self) -> None:
        # custom vs full (llama3_8b) and none vs default (deepseek_v3_mla) stay distinct.
        res_cf = ps.sweep_parallelism(
            _make_spec(par={
                "dp": 4,
                "fsdp": 2,
                "tp": 1
            }, gbs=8),
            candidates=[
                {
                    "dp": 4,
                    "fsdp": 2,
                    "tp": 1,
                    "remat_mode": "custom",
                    "label": "A"
                },
                {
                    "dp": 4,
                    "fsdp": 2,
                    "tp": 1,
                    "remat_mode": "full",
                    "label": "B"
                },
            ],
            hbm_margin=1.0,
        )
        self.assertEqual(sorted(r["label"] for r in _all_rows(res_cf)),
                         ["A", "B"])

        res_nd = ps.sweep_parallelism(
            _make_spec(
                arch="deepseek_v3_mla",
                hw="v6e-64",
                par={
                    "dp": 1,
                    "fsdp": 64,
                    "tp": 1
                },
                gbs=64,
            ),
            candidates=[
                {
                    "dp": 1,
                    "fsdp": 64,
                    "tp": 1,
                    "remat_mode": "none",
                    "label": "A"
                },
                {
                    "dp": 1,
                    "fsdp": 64,
                    "tp": 1,
                    "remat_mode": "default",
                    "label": "B"
                },
            ],
            hbm_margin=1.0,
        )
        self.assertEqual(sorted(r["label"] for r in _all_rows(res_nd)),
                         ["A", "B"])

        # Nested backend_options.modeling_conventions.recompute dict is stripped.
        spec_rec = _make_spec(
            gbs=8,
            extra={
                "backend_options": {
                    "analytic_roofline": {
                        "modeling_conventions": {
                            "recompute": {
                                "policy": "full"
                            }
                        }
                    }
                }
            },
        )
        res_rec = ps.sweep_parallelism(
            spec_rec,
            candidates=[
                {
                    "fsdp": 8,
                    "tp": 1,
                    "remat_mode": "none"
                },
                {
                    "fsdp": 8,
                    "tp": 1,
                    "remat_mode": "full"
                },
            ],
            hbm_margin=1.0,
        )
        hbm_by_remat = {
            r["remat_mode"]: r["hbm_total_gib"]
            for r in _all_rows(res_rec)
        }
        self.assertGreater(hbm_by_remat["none"], hbm_by_remat["full"])

        # Stale backend_options.parameters.num_microbatches does not leak.
        par_pp = {"dp": 1, "fsdp": 2, "tp": 1, "pp": 4}
        cand_pp = [dict(par_pp, gradient_accumulation_steps=2)]
        clean_pp = _make_spec(par=par_pp, gbs=64)
        dirty_pp = _make_spec(
            par=par_pp,
            gbs=64,
            extra={
                "backend_options": {
                    "analytic_roofline": {
                        "parameters": {
                            "num_microbatches": 8
                        }
                    }
                }
            },
        )
        row_clean = _all_rows(
            ps.sweep_parallelism(clean_pp, candidates=cand_pp,
                                 hbm_margin=1.0))[0]
        row_dirty = _all_rows(
            ps.sweep_parallelism(dirty_pp, candidates=cand_pp,
                                 hbm_margin=1.0))[0]
        self.assertEqual(row_clean["hbm_total_gib"],
                         row_dirty["hbm_total_gib"])

    def test_low_edge_cases_schema_baseline_type_unknown_remat_and_embedded_auto(
            self) -> None:
        # bool and str baseline_step_time_ms raise ValueError.
        spec = _make_spec(gbs=8)
        for bad in (True, "100"):
            with self.assertRaisesRegex(ValueError, "baseline_step_time_ms"):
                ps.sweep_parallelism(
                    spec,
                    candidates=[{
                        "fsdp": 8,
                        "tp": 1
                    }],
                    baseline_step_time_ms=bad,  # type: ignore[arg-type]
                )

        # Schema-allowed base remat_policy strings (e.g. "attn_only") fall back
        # to "default" (matching presets.py), while invalid explicit candidate
        # remat_mode still raises ValueError.
        res_attn = ps.sweep_parallelism(
            _make_spec(gbs=8, remat="attn_only"),
            candidates=[{
                "fsdp": 8,
                "tp": 1
            }],
            hbm_margin=1.0,
        )
        self.assertEqual(_all_rows(res_attn)[0]["remat_mode"], "default")
        with self.assertRaises(ValueError):
            ps.sweep_parallelism(
                spec,
                candidates=[{
                    "fsdp": 8,
                    "tp": 1,
                    "remat_mode": "save_everything"
                }],
            )

        # Embedded parallelism_candidates: "auto" works cleanly and validates
        # against roofline-call-spec.json (along with gradient_accumulation_steps).
        import call_spec

        spec_auto = _make_spec(gbs=8, extra={"parallelism_candidates": "auto"})
        spec_auto["training_config"]["gradient_accumulation_steps"] = 2
        call_spec.validate_call_spec(spec_auto)
        res_auto = ps.sweep_parallelism(
            spec_auto,
            remat_modes="full",
            hbm_margin=1.0,
        )
        self.assertGreater(res_auto["num_evaluated"], 0)

        # ParallelismSweepCandidate schema documents hbm_budget_gib.
        schema_path = os.path.join(_ROOFLINE_DIR, "schemas",
                                   "roofline-output.json")
        with open(schema_path, "r", encoding="utf-8") as f:
            schema = json.load(f)
        cand_props = schema["definitions"]["ParallelismSweepCandidate"][
            "properties"]
        self.assertIn("hbm_budget_gib", cand_props)

    def test_hw_overrides_device_granularity_all_ones_par_and_backend_pp(
            self) -> None:
        # Bug 1a: hw_overrides.device_granularity="core" matches top-level on v7x-8.
        spec_hw_core = _make_spec(
            hw="v7x-8",
            par={},
            gbs=64,
            extra={"hw_overrides": {
                "device_granularity": "core"
            }},
        )
        del spec_hw_core["parallelism"]
        spec_top_core = _make_spec(
            hw="v7x-8",
            par={},
            gbs=64,
            extra={"device_granularity": "core"},
        )
        del spec_top_core["parallelism"]
        _, n_hw = ps.enumerate_parallelism_candidates(spec_hw_core,
                                                      remat_modes="full")
        _, n_top = ps.enumerate_parallelism_candidates(spec_top_core,
                                                       remat_modes="full")
        self.assertEqual(n_hw, 8)
        self.assertEqual(n_hw, n_top)

        # Bug 1b: hw_overrides.device_granularity="chip" rejects 8-rank core mesh
        # with MESH_MISMATCH, and hardware_overrides takes precedence over hw_overrides.
        spec_hw_chip = _make_spec(
            hw="v7x-8",
            par={
                "dp": 1,
                "fsdp": 4,
                "tp": 1
            },
            gbs=64,
            extra={"hw_overrides": {
                "device_granularity": "chip"
            }},
        )
        res_hw_chip = ps.sweep_parallelism(
            spec_hw_chip,
            candidates=[
                {
                    "label": "ok4",
                    "fsdp": 4,
                    "tp": 1
                },
                {
                    "label": "bad8",
                    "fsdp": 8,
                    "tp": 1
                },
            ],
            hbm_margin=1.0,
        )
        self.assertEqual(len(res_hw_chip["rejected_infeasible"]), 1)
        self.assertIn(
            "MESH_MISMATCH",
            res_hw_chip["rejected_infeasible"][0]["rejection_reason"],
        )
        spec_both_ov = _make_spec(
            hw="v7x-8",
            par={},
            gbs=64,
            extra={
                "hw_overrides": {
                    "device_granularity": "chip"
                },
                "hardware_overrides": {
                    "device_granularity": "core"
                },
            },
        )
        del spec_both_ov["parallelism"]
        _, n_both = ps.enumerate_parallelism_candidates(spec_both_ov,
                                                        remat_modes="full")
        self.assertEqual(n_both, 8)

        # Bug 2: explicit all-1s parallelism allows full-slice candidates in explicit sweep.
        spec_ones = _make_spec(
            hw="v6e-8",
            par={
                "dp": 1,
                "fsdp": 1,
                "tp": 1
            },
            gbs=32,
        )
        cands_ones, n_ones = ps.enumerate_parallelism_candidates(
            spec_ones, remat_modes="full")
        self.assertEqual(n_ones, 8)
        self.assertGreater(len(cands_ones), 0)
        res_ones = ps.sweep_parallelism(spec_ones,
                                        candidates=cands_ones,
                                        hbm_margin=1.0)
        mesh_mismatches = [
            r for r in res_ones["rejected_infeasible"]
            if "MESH_MISMATCH" in str(r.get("rejection_reason") or "")
        ]
        self.assertEqual(mesh_mismatches, [])

        # Bug 3: PP set in backend_options.analytic_roofline.parameters with GA
        # produces identical speedup_vs_baseline across Python API and CLI.
        spec_bopt_pp = _make_spec(
            hw="v6e-8",
            par={
                "dp": 1,
                "fsdp": 2,
                "tp": 1
            },
            gbs=16,
            extra={
                "backend_options": {
                    "analytic_roofline": {
                        "parameters": {
                            "PP": 4
                        }
                    }
                }
            },
        )
        spec_bopt_pp["training_config"]["gradient_accumulation_steps"] = 4
        cands_pp = [{"label": "pp4", "dp": 1, "fsdp": 2, "tp": 1, "pp": 4}]
        res_api = ps.sweep_parallelism(spec_bopt_pp,
                                       candidates=cands_pp,
                                       hbm_margin=1.0)
        res_cli = cli.run_cli(
            spec_path=spec_bopt_pp,
            output_path=None,
            sweep_parallelism=cands_pp,
            sweep_hbm_margin=1.0,
            no_what_if=True,
        )["parallelism_sweep"]
        self.assertIsNotNone(res_api["best"]["speedup_vs_baseline"])
        self.assertIsNotNone(res_cli["best"]["speedup_vs_baseline"])
        self.assertAlmostEqual(
            res_api["best"]["speedup_vs_baseline"],
            res_cli["best"]["speedup_vs_baseline"],
            places=3,
        )

    def test_dual_core_hbm_budget_all_ones_granularity_and_backend_par_ranks(
            self) -> None:
        # Bug A: dual-core empty or all-1s parallelism resolves full-chip HBM budget.
        for hw, expected_budget in (("v7x-8", 172.8), ("v5p-8", 85.5)):
            for par in ({}, {"fsdp": 1, "tp": 1}):
                spec_dc = _make_spec(hw=hw, par=par, gbs=64)
                res_dc = ps.sweep_parallelism(
                    spec_dc,
                    candidates="auto",
                    remat_modes="none,full",
                    hbm_margin=0.90,
                )
                self.assertGreater(res_dc["num_evaluated"], 0)
                self.assertAlmostEqual(res_dc["hbm_budget_gib"],
                                       expected_budget,
                                       places=1)
                for row in _all_rows(res_dc):
                    implied = row["hbm_total_gib"] + row["hbm_headroom_gib"]
                    self.assertAlmostEqual(res_dc["hbm_budget_gib"],
                                           implied,
                                           delta=0.05)

        # Bug B: v7x-8 all-1s parallelism allows both chip (4) and core (8) ranks.
        cands_dc = [
            {
                "fsdp": 4,
                "tp": 1,
                "remat_mode": "full"
            },
            {
                "fsdp": 8,
                "tp": 1,
                "remat_mode": "full"
            },
        ]
        res_empty = ps.sweep_parallelism(_make_spec(hw="v7x-8", par={},
                                                    gbs=64),
                                         candidates=cands_dc)
        res_ones = ps.sweep_parallelism(
            _make_spec(hw="v7x-8", par={
                "fsdp": 1,
                "tp": 1
            }, gbs=64),
            candidates=cands_dc,
        )
        for label_name, res_obj in (("empty", res_empty), ("ones", res_ones)):
            mismatches = [
                r.get("rejection_reason")
                for r in res_obj["rejected_infeasible"]
                if str(r.get("rejection_reason") or "").startswith(
                    "MESH_MISMATCH")
            ]
            self.assertEqual(
                mismatches, [],
                f"{label_name} spec had MESH_MISMATCH: {mismatches}")

        # Bug C: backend_options PP=2 updates effective base_ranks/base_num_chips.
        spec_bopt = _make_spec(
            hw="v5e-8",
            par={
                "fsdp": 4,
                "tp": 1
            },
            gbs=64,
            extra={
                "backend_options": {
                    "analytic_roofline": {
                        "parameters": {
                            "PP": 2
                        }
                    }
                }
            },
        )
        res_bopt = ps.sweep_parallelism(
            spec_bopt,
            candidates=[
                {
                    "label": "4chip_fsdp4",
                    "fsdp": 4,
                    "tp": 1,
                    "pp": 1,
                },
                {
                    "label": "8chip_fsdp4_pp2",
                    "fsdp": 4,
                    "tp": 1,
                    "pp": 2,
                },
            ],
        )
        by_lbl = {r["label"]: r for r in _all_rows(res_bopt)}
        self.assertIsNone(by_lbl["4chip_fsdp4"]["speedup_vs_baseline"])
        self.assertIn("MESH_MISMATCH",
                      str(by_lbl["4chip_fsdp4"].get("rejection_reason")))
        self.assertIsNotNone(by_lbl["8chip_fsdp4_pp2"]["speedup_vs_baseline"])
        self.assertAlmostEqual(
            by_lbl["8chip_fsdp4_pp2"]["speedup_vs_baseline"], 1.0, places=3)

    def test_hw_overrides_device_granularity_auto_does_not_shadow_core_pinning(
            self) -> None:
        cands = [
            {
                "label": "base_cross",
                "fsdp": 8,
                "tp": 1,
                "remat_mode": "full"
            },
            {
                "label": "cand_tp2",
                "fsdp": 4,
                "tp": 2,
                "remat_mode": "full"
            },
        ]
        spec_ref = _make_spec(
            hw="tpu_v7x_2x2x2",
            par={
                "fsdp": 4,
                "fsdp_cross_cores": True
            },
            gbs=32,
        )
        res_ref = ps.sweep_parallelism(spec_ref,
                                       candidates=cands,
                                       hbm_margin=0.90)
        rows_ref = {r["label"]: r for r in _all_rows(res_ref)}

        for ov_key in ("hw_overrides", "hardware_overrides"):
            spec_ov = _make_spec(
                hw="tpu_v7x_2x2x2",
                par={
                    "fsdp": 4,
                    "fsdp_cross_cores": True
                },
                gbs=32,
                extra={ov_key: {
                    "device_granularity": "auto"
                }},
            )
            res_ov = ps.sweep_parallelism(spec_ov,
                                          candidates=cands,
                                          hbm_margin=0.90)
            rows_ov = {r["label"]: r for r in _all_rows(res_ov)}
            self.assertAlmostEqual(
                rows_ov["cand_tp2"]["step_time_ms"],
                rows_ref["cand_tp2"]["step_time_ms"],
                places=5,
            )
            self.assertAlmostEqual(
                rows_ov["cand_tp2"]["hbm_total_gib"],
                rows_ref["cand_tp2"]["hbm_total_gib"],
                places=4,
            )

    def test_single_chip_dual_core_hbm_budget_not_doubled(self) -> None:
        spec = _make_spec(
            hw="tpu_v7x_1x1x1",
            par={
                "fsdp": 1,
                "tp": 1
            },
            gbs=4,
            seq=1024,
        )
        res = ps.sweep_parallelism(
            spec,
            candidates="auto",
            remat_modes=["full"],
            hbm_margin=0.90,
        )
        self.assertAlmostEqual(res["hbm_budget_gib"], 96.0 * 0.90, places=2)
        for row in _all_rows(res):
            implied = row["hbm_total_gib"] + row["hbm_headroom_gib"]
            self.assertAlmostEqual(implied, res["hbm_budget_gib"], delta=0.05)

    def test_backend_options_custom_remat_preserved_and_cleared_on_override(
            self) -> None:
        spec = _make_spec(
            hw="tpu_v5e_2x4",
            par={
                "fsdp": 8,
                "tp": 1
            },
            gbs=32,
            extra={
                "backend_options": {
                    "analytic_roofline": {
                        "modeling_conventions": {
                            "recompute_policy":
                            "custom",
                            "recompute_saved_on_device": [
                                "qkv_proj",
                                "context",
                                "out_proj",
                                "mlpwo",
                                "lm_head",
                            ],
                        }
                    }
                }
            },
        )
        spec["training_config"].pop("remat_policy", None)
        base_res = api.evaluate_roofline_spec(spec)
        base_hbm = base_res.native_result["hbm_budget"]["total_required_gb"]

        res = ps.sweep_parallelism(
            spec,
            candidates=[
                {
                    "label": "same_custom",
                    "fsdp": 8,
                    "tp": 1
                },
                {
                    "label": "override_full",
                    "fsdp": 8,
                    "tp": 1,
                    "remat_mode": "full"
                },
            ],
            hbm_margin=0.90,
        )
        rows = {r["label"]: r for r in _all_rows(res)}
        self.assertAlmostEqual(rows["same_custom"]["hbm_total_gib"],
                               base_hbm,
                               places=3)
        self.assertAlmostEqual(rows["same_custom"]["speedup_vs_baseline"],
                               1.0,
                               places=3)
        self.assertLess(rows["override_full"]["hbm_total_gib"],
                        rows["same_custom"]["hbm_total_gib"])

    def test_backend_options_subslice_par_ranks_honored(self) -> None:
        spec = _make_spec(
            hw="tpu_v5e_2x4",
            par={},
            gbs=32,
            extra={
                "backend_options": {
                    "analytic_roofline": {
                        "parameters": {
                            "FSDP": 4,
                            "TP": 1
                        }
                    }
                }
            },
        )
        cands, n_dev = ps.enumerate_parallelism_candidates(
            spec, remat_modes=["full"])
        self.assertEqual(n_dev, 4)
        self.assertGreater(len(cands), 0)
        res = ps.sweep_parallelism(
            spec,
            candidates=[{
                "label": "fsdp4",
                "fsdp": 4,
                "tp": 1,
                "remat_mode": "full"
            }],
        )
        row = _all_rows(res)[0]
        self.assertNotIn("MESH_MISMATCH", str(row.get("rejection_reason")))
        self.assertAlmostEqual(row["speedup_vs_baseline"], 1.0, places=3)

    def test_backend_options_hbm_override_not_scaled_for_base_ranks_one(
            self) -> None:
        spec = _make_spec(
            hw="tpu_v7x_2x2x2",
            par={"fsdp": 1},
            gbs=32,
            extra={
                "backend_options": {
                    "analytic_roofline": {
                        "hardware_overrides": {
                            "HBM_CAPACITY_GB": 128.0
                        }
                    }
                }
            },
        )
        res = ps.sweep_parallelism(
            spec,
            candidates=[{
                "label": "fsdp8",
                "fsdp": 8,
                "tp": 1,
                "remat_mode": "full"
            }],
            hbm_margin=0.90,
        )
        self.assertAlmostEqual(res["hbm_budget_gib"], 128.0 * 0.90, places=2)

    def test_parse_remat_modes_rejects_non_string_items(self) -> None:
        for bad_modes in ([None], ["full", None], [123], [True]):
            with self.assertRaises(ValueError):
                ps.parse_remat_modes(bad_modes)

    def test_backend_options_nested_recompute_custom_preserved_and_overridden(
            self) -> None:
        saved = ["qkv_proj", "context", "out_proj", "mlpwo", "lm_head"]
        for recompute_cfg in (
            {
                "policy": "custom",
                "saved_on_device": saved
            },
            {
                "saved_on_device": saved
            },
        ):
            spec = _make_spec(
                hw="tpu_v5e_2x4",
                par={
                    "fsdp": 8,
                    "tp": 1
                },
                gbs=32,
                extra={
                    "backend_options": {
                        "analytic_roofline": {
                            "modeling_conventions": {
                                "recompute": recompute_cfg
                            }
                        }
                    }
                },
            )
            spec["training_config"].pop("remat_policy", None)
            base_res = api.evaluate_roofline_spec(spec)
            base_hbm = base_res.native_result["hbm_budget"][
                "total_required_gb"]
            base_step = base_res.native_result["summary"]["total_step_time_ms"]

            res = ps.sweep_parallelism(
                spec,
                candidates=[
                    {
                        "label": "same_nested_custom",
                        "fsdp": 8,
                        "tp": 1
                    },
                    {
                        "label": "override_full",
                        "fsdp": 8,
                        "tp": 1,
                        "remat_mode": "full",
                    },
                ],
                hbm_margin=1.0,
            )
            rows = {r["label"]: r for r in _all_rows(res)}
            self.assertEqual(rows["same_nested_custom"]["remat_mode"],
                             "custom")
            self.assertAlmostEqual(rows["same_nested_custom"]["hbm_total_gib"],
                                   base_hbm,
                                   places=2)
            self.assertAlmostEqual(rows["same_nested_custom"]["step_time_ms"],
                                   base_step,
                                   places=3)
            self.assertEqual(rows["same_nested_custom"]["speedup_vs_baseline"],
                             1.0)
            self.assertLess(rows["override_full"]["hbm_total_gib"],
                            rows["same_nested_custom"]["hbm_total_gib"])

    def test_training_config_remat_policy_selective_matches_baseline(
            self) -> None:
        spec = _make_spec(
            hw="tpu_v5e_2x4",
            par={
                "fsdp": 8,
                "tp": 1
            },
            gbs=32,
            remat="selective",
        )
        base_res = api.evaluate_roofline_spec(spec)
        base_hbm = base_res.native_result["hbm_budget"]["total_required_gb"]
        base_step = base_res.native_result["summary"]["total_step_time_ms"]

        res = ps.sweep_parallelism(
            spec,
            candidates=[{
                "label": "id",
                "fsdp": 8,
                "tp": 1
            }],
            hbm_margin=1.0,
        )
        row = _all_rows(res)[0]
        self.assertEqual(row["remat_mode"], "selective")
        self.assertAlmostEqual(row["hbm_total_gib"], base_hbm, places=2)
        self.assertAlmostEqual(row["step_time_ms"], base_step, places=3)
        self.assertEqual(row["speedup_vs_baseline"], 1.0)

    def test_backend_options_recompute_overrides_training_config_remat(
            self) -> None:
        spec = _make_spec(
            hw="tpu_v5e_2x4",
            par={
                "fsdp": 8,
                "tp": 1
            },
            gbs=32,
            remat="none",
            extra={
                "backend_options": {
                    "analytic_roofline": {
                        "modeling_conventions": {
                            "recompute_policy": "full"
                        }
                    }
                }
            },
        )
        base_res = api.evaluate_roofline_spec(spec)
        base_hbm = base_res.native_result["hbm_budget"]["total_required_gb"]

        res = ps.sweep_parallelism(
            spec,
            candidates=[{
                "label": "id",
                "fsdp": 8,
                "tp": 1
            }],
            hbm_margin=1.0,
        )
        row = _all_rows(res)[0]
        self.assertEqual(row["remat_mode"], "full")
        self.assertAlmostEqual(row["hbm_total_gib"], base_hbm, places=2)
        self.assertEqual(row["speedup_vs_baseline"], 1.0)

    def test_wrapped_convention_entries_for_recompute_policy_and_nested_recompute(
            self) -> None:
        # Bug 1a: wrapped {'value': 'full', 'rationale': ...} recompute_policy.
        spec_policy = _make_spec(
            hw="tpu_v5e_2x4",
            par={
                "fsdp": 8,
                "tp": 1
            },
            gbs=32,
            remat="none",
            extra={
                "backend_options": {
                    "analytic_roofline": {
                        "conventions": {
                            "recompute_policy": {
                                "value": "full",
                                "rationale": "Fit in HBM",
                            }
                        }
                    }
                }
            },
        )
        base_policy = api.evaluate_roofline_spec(spec_policy)
        res_policy = ps.sweep_parallelism(
            spec_policy,
            candidates=[{
                "label": "id",
                "fsdp": 8,
                "tp": 1
            }],
            hbm_margin=1.0,
        )
        row_policy = _all_rows(res_policy)[0]
        self.assertEqual(row_policy["remat_mode"], "full")
        self.assertAlmostEqual(
            row_policy["hbm_total_gib"],
            base_policy.native_result["hbm_budget"]["total_required_gb"],
            places=2,
        )
        self.assertEqual(row_policy["speedup_vs_baseline"], 1.0)

        # Bug 1b: wrapped nested {'value': {'policy': 'full'}, 'rationale': ...}.
        spec_nested_full = _make_spec(
            hw="tpu_v5e_2x4",
            par={
                "fsdp": 8,
                "tp": 1
            },
            gbs=32,
            remat="none",
            extra={
                "backend_options": {
                    "analytic_roofline": {
                        "conventions": {
                            "recompute": {
                                "value": {
                                    "policy": "full"
                                },
                                "rationale": "Full remat",
                            }
                        }
                    }
                }
            },
        )
        res_nested_full = ps.sweep_parallelism(
            spec_nested_full,
            candidates=[{
                "label": "id",
                "fsdp": 8,
                "tp": 1
            }],
            hbm_margin=1.0,
        )
        row_nested_full = _all_rows(res_nested_full)[0]
        self.assertEqual(row_nested_full["remat_mode"], "full")
        self.assertEqual(row_nested_full["speedup_vs_baseline"], 1.0)

        # Wrapped nested custom recompute preserves saved_on_device when remat_mode=='custom'.
        spec_nested_custom = _make_spec(
            hw="tpu_v5e_2x4",
            par={
                "fsdp": 8,
                "tp": 1
            },
            gbs=32,
            extra={
                "backend_options": {
                    "analytic_roofline": {
                        "conventions": {
                            "recompute": {
                                "value": {
                                    "policy": "custom",
                                    "saved_on_device": ["qkv_proj", "mlpwo"],
                                },
                                "rationale": "Custom remat",
                            }
                        }
                    }
                }
            },
        )
        spec_nested_custom["training_config"].pop("remat_policy", None)
        base_custom = api.evaluate_roofline_spec(spec_nested_custom)
        res_custom = ps.sweep_parallelism(
            spec_nested_custom,
            candidates=[{
                "label": "id",
                "fsdp": 8,
                "tp": 1
            }],
            hbm_margin=1.0,
        )
        row_custom = _all_rows(res_custom)[0]
        self.assertEqual(row_custom["remat_mode"], "custom")
        self.assertAlmostEqual(
            row_custom["hbm_total_gib"],
            base_custom.native_result["hbm_budget"]["total_required_gb"],
            places=2,
        )
        self.assertEqual(row_custom["speedup_vs_baseline"], 1.0)

    def test_non_analytic_roofline_sibling_in_backend_options_ignored(
            self) -> None:
        # Bug 2a: sibling namespaces like 'other_engine' must be completely ignored.
        spec = _make_spec(
            hw="tpu7x-8",
            par={},
            gbs=64,
            remat="full",
            extra={
                "backend_options": {
                    "other_engine": {
                        "parameters": {
                            "FSDP": 4
                        },
                        "hardware_overrides": {
                            "HBM_CAPACITY_GB": 50.0
                        },
                        "conventions": {
                            "recompute_policy": "bogus_other_policy"
                        },
                    }
                }
            },
        )
        res = ps.sweep_parallelism(
            spec,
            candidates="auto",
            max_tp=2,
            hbm_margin=0.90,
        )
        self.assertGreater(res["num_evaluated"], 0)
        self.assertAlmostEqual(res["hbm_budget_gib"], 192.0 * 0.90, places=1)
        # Verify sibling namespace is not mutated when building a candidate spec.
        cand_spec, _, _, _, _ = ps._build_candidate_spec(
            spec, {
                "fsdp": 8,
                "tp": 1
            }, "full")
        self.assertEqual(
            cand_spec["backend_options"]["other_engine"]["parameters"]["FSDP"],
            4,
        )
        self.assertEqual(
            cand_spec["backend_options"]["other_engine"]["conventions"]
            ["recompute_policy"],
            "bogus_other_policy",
        )

    def test_conventions_recompute_policy_overrides_modeling_recompute(
            self) -> None:
        spec = _make_spec(
            hw="tpu_v5e_2x4",
            par={
                "fsdp": 8,
                "tp": 1
            },
            gbs=32,
            remat="full",
            extra={
                "backend_options": {
                    "analytic_roofline": {
                        "modeling_conventions": {
                            "recompute": {
                                "policy": "custom",
                                "saved_on_device": ["qkv_proj", "out_proj"],
                            }
                        },
                        "conventions": {
                            "recompute_policy": "none",
                        },
                    }
                }
            },
        )
        base_res = api.evaluate_roofline_spec(spec)
        base_hbm = base_res.native_result["hbm_budget"]["total_required_gb"]

        res = ps.sweep_parallelism(
            spec,
            candidates=[
                {
                    "label": "inherit",
                    "fsdp": 8,
                    "tp": 1
                },
                {
                    "label": "full",
                    "fsdp": 8,
                    "tp": 1,
                    "remat_mode": "full"
                },
            ],
            hbm_margin=1.0,
        )
        rows = {r["label"]: r for r in _all_rows(res)}
        self.assertEqual(rows["inherit"]["remat_mode"], "none")
        self.assertAlmostEqual(rows["inherit"]["hbm_total_gib"],
                               base_hbm,
                               places=2)
        self.assertAlmostEqual(rows["inherit"]["speedup_vs_baseline"],
                               1.0,
                               places=3)
        self.assertGreater(rows["inherit"]["hbm_total_gib"],
                           rows["full"]["hbm_total_gib"])

    def test_single_overlay_both_recompute_and_recompute_policy_insertion_order(
            self) -> None:
        cases = [
            (
                {
                    "recompute": {
                        "policy": "full"
                    },
                    "recompute_policy": "none"
                },
                "none",
            ),
            (
                {
                    "recompute_policy": "none",
                    "recompute": {
                        "policy": "full"
                    }
                },
                "full",
            ),
        ]
        for conv_overlay, expected_remat in cases:
            spec = _make_spec(
                hw="tpu_v5e_2x4",
                par={
                    "fsdp": 8,
                    "tp": 1
                },
                gbs=32,
                remat="selective",
                extra={
                    "backend_options": {
                        "analytic_roofline": {
                            "modeling_conventions": conv_overlay
                        }
                    }
                },
            )
            base_res = api.evaluate_roofline_spec(spec)
            base_hbm = base_res.native_result["hbm_budget"][
                "total_required_gb"]
            base_step = base_res.native_result["summary"]["total_step_time_ms"]

            res = ps.sweep_parallelism(
                spec,
                candidates=[{
                    "label": "inherit",
                    "fsdp": 8,
                    "tp": 1
                }],
                hbm_margin=1.0,
            )
            row = _all_rows(res)[0]
            self.assertEqual(row["remat_mode"], expected_remat)
            self.assertAlmostEqual(row["hbm_total_gib"], base_hbm, places=2)
            self.assertAlmostEqual(row["step_time_ms"], base_step, places=2)
            self.assertAlmostEqual(row["speedup_vs_baseline"], 1.0, places=3)

    def test_call_spec_auto_roundtrip_moe_additional_dead_recompute_and_tiny_oom(
            self) -> None:
        import call_spec

        # 1. RooflineCallSpec preserves parallelism_candidates="auto" without
        # splitting into characters ['a', 'u', 't', 'o'].
        raw = _make_spec(gbs=8, extra={"parallelism_candidates": "auto"})
        parsed = call_spec.RooflineCallSpec.from_dict(raw)
        self.assertEqual(parsed.parallelism_candidates, "auto")
        self.assertEqual(parsed.to_dict()["parallelism_candidates"], "auto")

        # 2. _is_moe_model checks both components and additional_components.
        self.assertTrue(
            ps._is_moe_model({
                "parameters": {
                    "E": 8,
                    "L_moe": 4
                },
                "components": [],
                "additional_components": [{
                    "component": "ffn/moe"
                }],
            }))

        # 3. Dead modeling_conventions.recompute overridden by
        # conventions.recompute_policy must not resurrect on remat_mode="custom".
        spec_dead = _make_spec(
            gbs=8,
            extra={
                "backend_options": {
                    "analytic_roofline": {
                        "modeling_conventions": {
                            "recompute": {
                                "policy": "custom",
                                "saved_on_device": ["qkv_proj"],
                            },
                        },
                        "conventions": {
                            "recompute_policy": "full",
                        },
                    }
                }
            },
        )
        built_custom = ps._build_candidate_spec(spec_dead, {
            "fsdp": 8,
            "tp": 1,
            "remat_mode": "custom"
        }, "full")[0]
        mc = built_custom["backend_options"]["analytic_roofline"][
            "modeling_conventions"]
        self.assertNotIn("recompute", mc)

        # 4. Tiny HBM_OOM (< 5e-5 GiB) never rounds down to hbm_deficit_gib=0.0.
        spec_oom = _make_spec(gbs=8, remat="full")
        base_hbm_gb = api.evaluate_roofline_spec(
            spec_oom).native_result["hbm_budget"]["total_required_gb"]
        base_cap_gb = api.evaluate_roofline_spec(
            spec_oom).native_result["hbm_budget"]["hardware_capacity_gb"]
        tiny_margin = (base_hbm_gb - 1e-6) / base_cap_gb
        res_oom = ps.sweep_parallelism(spec_oom,
                                       candidates=[{
                                           "fsdp": 8,
                                           "tp": 1
                                       }],
                                       hbm_margin=tiny_margin)
        row_oom = _all_rows(res_oom)[0]
        self.assertFalse(row_oom["feasible"])
        self.assertEqual(row_oom["rejection_reason"], "HBM_OOM")
        self.assertGreaterEqual(row_oom["hbm_deficit_gib"], 1e-4)

    def test_uneven_pp_layers_preserved_in_explicit_remat_sweep(self) -> None:
        # L=78 with pp=4, pp_layers=[19, 20, 20, 19] must not be rejected by
        # L % pp != 0 when candidates preserve the base pp degree.
        pp_layers = [19, 20, 20, 19]
        spec = _make_spec(
            hw="v7x-16",
            par={
                "dp": 1,
                "fsdp": 2,
                "tp": 1,
                "pp": 4,
                "pp_layers": pp_layers,
                "pp_stage_index": 1,
            },
            gbs=16,
            seq=512,
            remat="full",
        )
        spec["model_overrides"]["L"] = 78
        cands = [
            {
                "remat_mode": "full"
            },
            {
                "remat_mode": "selective"
            },
        ]
        res = ps.sweep_parallelism(spec, candidates=cands, hbm_margin=1.0)
        self.assertEqual(res["num_evaluated"], 2)
        self.assertEqual(res["num_feasible"], 2)
        self.assertEqual(res["num_infeasible"], 0)
        for cand in cands:
            built_spec, _, _, _, _ = ps._build_candidate_spec(
                spec, cand, "full")
            self.assertEqual(built_spec["parallelism"].get("pp_layers"),
                             pp_layers)
            self.assertEqual(built_spec["parallelism"].get("pp_stage_index"),
                             1)

    def test_pp_megakernel_per_kernel_step_time_matches_single_stage(
            self) -> None:
        # With pp=4, translated summary.megakernel.per_kernel_step_time_ms must
        # match the single-stage denominator used to compute speedup_vs_per_kernel.
        spec = _make_spec(
            par={
                "dp": 1,
                "fsdp": 2,
                "tp": 1,
                "pp": 4,
            },
            gbs=64,
            remat="full",
        )
        translated = cli.run_cli(
            spec_path=spec,
            output_path=None,
            no_what_if=True,
        )
        summary = translated["summary"]
        mk = summary["megakernel"]
        per_kernel_ms = mk["per_kernel_step_time_ms"]
        self.assertLess(per_kernel_ms, summary["total_step_time_ms"])
        for variant_key in ("naive", "unavoidable_memory"):
            variant = mk[variant_key]
            expected_speedup = per_kernel_ms / variant["step_time_ms"]
            self.assertAlmostEqual(
                variant["speedup_vs_per_kernel"],
                expected_speedup,
                places=4,
            )
        md = "\n".join(formatter._render_megakernel_section(translated))
        self.assertIn(formatter._fmt_ms(per_kernel_ms), md)


if __name__ == "__main__":
    unittest.main()
