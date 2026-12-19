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
"""Tests for serving_scheduler.py (admission gates, Model 1 & Model 2, Little's Law)."""

from __future__ import annotations

import copy
import unittest
from typing import Any

from package.tests.tpu_train_roofline import RooflineImportGuard
from package.tests.tpu_train_roofline.fixtures import glm52_spec

_IMPORT_GUARD = RooflineImportGuard()
api_mod: Any = None
presets_mod: Any = None
sched_mod: Any = None


def setUpModule() -> None:
    global api_mod, presets_mod, sched_mod
    api_mod, presets_mod, sched_mod = _IMPORT_GUARD.enter(
        "api", "presets", "serving_scheduler")


def tearDownModule() -> None:
    _IMPORT_GUARD.exit()


class ServingSchedulerTest(unittest.TestCase):
    """Tests 3 admission gates, Model 1 vs Model 2 continuous batching, and Little's Law."""

    def test_three_admission_gates_and_infeasible_diagnostics(self) -> None:
        """Checks offered, slots, and kv gates plus concurrency < dp and OOM reasons."""
        spec = glm52_spec(use_tpu_object=False)
        wl = sched_mod.ServingWorkload(
            isl=8192,
            osl=1024,
            max_num_batched_tokens=1024,
            max_num_seqs=32,
        )

        # concurrency < dp (8 < 16) -> infeasible ("engines would idle")
        pt_idle = sched_mod.evaluate_operating_point(spec,
                                                     wl,
                                                     concurrency=8,
                                                     model=1)
        self.assertFalse(pt_idle.feasible)
        self.assertIn("engines would idle", pt_idle.reason)

        # Low concurrency (16 == 1 per engine) -> offered gate binds, zero queueing
        pt_off = sched_mod.evaluate_operating_point(spec,
                                                    wl,
                                                    concurrency=16,
                                                    model=1)
        self.assertTrue(pt_off.feasible)
        self.assertEqual(pt_off.gate, "offered")
        self.assertAlmostEqual(pt_off.queue_ms, 0.0, places=9)

        # High concurrency with max_num_seqs=32 -> slots gate binds, queue_ms > 0
        pt_slots = sched_mod.evaluate_operating_point(spec,
                                                      wl,
                                                      concurrency=1024,
                                                      model=1)
        self.assertTrue(pt_slots.feasible)
        self.assertEqual(pt_slots.gate, "slots")
        self.assertAlmostEqual(pt_slots.running, 32.0, places=6)
        self.assertGreater(pt_slots.queue_ms, 0.0)

        # Long 256k context with large max_num_seqs -> kv gate binds
        wl_256k = sched_mod.ServingWorkload(
            isl=262144,
            osl=1024,
            max_num_batched_tokens=1024,
            max_num_seqs=512,
        )
        pt_kv = sched_mod.evaluate_operating_point(spec,
                                                   wl_256k,
                                                   concurrency=256,
                                                   model=1)
        self.assertTrue(pt_kv.feasible)
        self.assertEqual(pt_kv.gate, "kv")

        # Unsharded BF16 weights on 1 core -> weights exceed HBM budget
        oom_spec = copy.deepcopy(spec)
        oom_spec["hardware"] = "v7x_1"
        oom_spec["parallelism"] = {"tp": 1, "dp": 1, "ep": False}
        oom_spec["serving_config"]["weight_dtype"] = "bf16"
        pt_oom = sched_mod.evaluate_operating_point(oom_spec,
                                                    wl,
                                                    concurrency=1,
                                                    model=1)
        self.assertFalse(pt_oom.feasible)
        self.assertIn("no KV pool", pt_oom.reason)

    def test_model1_and_model2_both_mode_and_littles_law(self) -> None:
        """Model 2 shares weight reads across (d, p) and satisfies Little's Law closely."""
        spec = glm52_spec(use_tpu_object=False)
        res = sched_mod.evaluate_serving_schedule(
            spec,
            {
                "isl": 8192,
                "osl": 1024,
                "max_num_batched_tokens": 2048,
                "max_num_seqs": 256,
                "concurrencies": [16, 128, 512],
            },
            roofline_model="both",
        )
        self.assertIn("model1", res["models"])
        self.assertIn("model2", res["models"])

        m1_pts = res["models"]["model1"]["points"]
        m2_pts = res["models"]["model2"]["points"]
        self.assertEqual(len(m1_pts), 3)
        self.assertEqual(len(m2_pts), 3)

        # Model 2 has non-zero prefill_tokens mixed into the steady-state step
        m2_mid = m2_pts[1]
        self.assertTrue(m2_mid["feasible"])
        self.assertGreater(m2_mid["prefill_tokens"], 0.0)
        self.assertGreater(m2_mid["decode_tokens"], 0.0)
        # Little's Law identity: Model 2 forward E2E matches C / QPS within ~1-2 steps
        self.assertLess(abs(m2_mid["littles_residual"]), 5.0)
        # Model 2 avoids double-charging weight reads across separate prefill + decode passes
        self.assertGreaterEqual(m2_mid["output_tok_s"],
                                m1_pts[1]["output_tok_s"] * 0.95)

    def test_swa_and_gdn_kv_admission_exact_context_length(self) -> None:
        """KV admission probes at isl+osl so SWA caps at W_swa and GDN is O(1)."""
        gdn_spec = {
            "model":
            "custom",
            "hardware":
            "v7x_2x2x1",
            "regime":
            "decode",
            "components": [
                {
                    "id": "gdn",
                    "component": "attention/gdn",
                    "layer_count": "L"
                },
                {
                    "id": "ffn",
                    "component": "ffn/dense_ffn",
                    "layer_count": "L"
                },
            ],
            "model_overrides": {
                "L": 32,
                "D": 4096,
                "F": 14336,
                "H_k_lin": 16,
                "H_v_lin": 32,
                "D_k_lin": 128,
                "D_v_lin": 128,
                "K_conv": 4,
            },
            "parallelism": {
                "tp": 4,
                "dp": 1
            },
            "serving_config": {
                "batch_size": 1,
                "context_len": 131072,
                "weight_dtype": "bf16",
                "kv_dtype": "bf16",
            },
        }
        wl_short = sched_mod.ServingWorkload(isl=1024, osl=1024)
        wl_long = sched_mod.ServingWorkload(isl=131072, osl=1024)
        adm_short = sched_mod._admission_metrics(gdn_spec, wl_short)
        adm_long = sched_mod._admission_metrics(gdn_spec, wl_long)
        # GDN recurrent state is O(1) in context length -> no OOM false positive at 128k
        self.assertAlmostEqual(adm_short["req_kv_bytes"],
                               adm_long["req_kv_bytes"],
                               places=3)
        self.assertGreater(adm_long["kv_cap_reqs"], 10.0)

        # SWA caps per-request KV at W_swa=1024 across 4k vs 128k context
        swa_spec = {
            "model":
            "custom",
            "hardware":
            "v7x_2x2x1",
            "regime":
            "decode",
            "components": [
                {
                    "id": "swa",
                    "component": "attention/swa",
                    "layer_count": "L"
                },
                {
                    "id": "ffn",
                    "component": "ffn/dense_ffn",
                    "layer_count": "L"
                },
            ],
            "model_overrides": {
                "L": 32,
                "D": 4096,
                "F": 14336,
                "H_q": 32,
                "H_kv": 8,
                "D_h": 128,
                "W_swa": 1024,
            },
            "parallelism": {
                "tp": 4,
                "dp": 1
            },
            "serving_config": {
                "batch_size": 1,
                "context_len": 4096,
                "weight_dtype": "bf16",
                "kv_dtype": "bf16",
            },
        }
        adm_swa_4k = sched_mod._admission_metrics(
            swa_spec, sched_mod.ServingWorkload(isl=3072, osl=1024))
        adm_swa_128k = sched_mod._admission_metrics(swa_spec, wl_long)
        self.assertAlmostEqual(adm_swa_4k["req_kv_bytes"],
                               adm_swa_128k["req_kv_bytes"],
                               places=3)

    def test_model2_preserves_prefill_only_ops_and_duplicate_instances(
            self) -> None:
        """Model 2 retains MLA: KV Up Proj in absorbed mode and handles duplicate component_id."""
        spec = glm52_spec(use_tpu_object=False)
        wl = sched_mod.ServingWorkload(
            isl=8192,
            osl=1024,
            max_num_batched_tokens=2048,
            max_num_seqs=64,
        )
        # Absorbed decode has MLA: Q Absorb W_UK while prefill has MLA: KV Up Proj;
        # verify Model 2 step_ms is strictly higher when prefill tokens > 0 than pure decode
        # and that prefill-only ops such as MLA: KV Up Proj are retained in the merged step.
        sol_m2 = sched_mod._solve_model2(spec, wl, running=32.0, pp_deg=1)
        sol_m1 = sched_mod._solve_model1(spec, wl, running=32.0, pp_deg=1)
        self.assertGreater(sol_m2["prefill_tokens"], 0.0)
        self.assertGreater(sol_m2["step_ms"], 0.0)
        self.assertGreater(sol_m2["step_ms"], sol_m1["step_ms"])
        # Verify the prefill pass emits MLA: KV Up Proj (which absorbed decode omits)
        # so the prefill-only merge loop in _solve_model2 is exercised.
        pre_spec = sched_mod.op_table._prepare_cell_pass_spec(
            spec,
            "prefill",
            {
                "tokens": int(round(sol_m2["prefill_tokens"])),
                "kv_prefix": wl.isl // 2,
                "context_len": wl.isl + wl.osl,
                "batch": 1,
            },
            "unfused",
            cell_batch_is_per_engine=True,
        )
        _, pre_outs, _ = sched_mod.op_table.evaluate_pass_components(pre_spec)
        pre_ops = [
            op.operator for co, _ in pre_outs for op in co.op_descriptors
        ]
        self.assertIn("MLA: KV Up Proj", pre_ops)

        # Duplicate component_id (two distinct attention/gqa instances) do not collide
        dup_spec = {
            "model":
            "custom",
            "hardware":
            "v7x_2x2x1",
            "regime":
            "decode",
            "components": [
                {
                    "id": "gqa_a",
                    "component": "attention/gqa",
                    "layer_count": 4
                },
                {
                    "id": "gqa_b",
                    "component": "attention/gqa",
                    "layer_count": 4
                },
                {
                    "id": "ffn",
                    "component": "ffn/dense_ffn",
                    "layer_count": 4
                },
            ],
            "model_overrides": {
                "L": 4,
                "D": 2048,
                "F": 4096,
                "H_q": 16,
                "H_kv": 4,
                "D_h": 128,
            },
            "parallelism": {
                "tp": 4,
                "dp": 1
            },
            "serving_config": {
                "batch_size": 8,
                "context_len": 2048,
                "weight_dtype": "bf16",
                "kv_dtype": "bf16",
            },
        }
        single_spec = copy.deepcopy(dup_spec)
        single_spec["components"] = [
            c for c in single_spec["components"] if c["id"] != "gqa_b"
        ]
        wl_dup = sched_mod.ServingWorkload(isl=1024, osl=512)
        sol_single = sched_mod._solve_model2(single_spec,
                                             wl_dup,
                                             running=8.0,
                                             pp_deg=1)
        sol_dup = sched_mod._solve_model2(dup_spec,
                                          wl_dup,
                                          running=8.0,
                                          pp_deg=1)
        self.assertGreater(sol_dup["step_ms"], sol_single["step_ms"])

    def test_pp_gt_1_with_partial_dsa_layers(self) -> None:
        """PP=4 on GLM-5.2 with L_dsa=21 < L=78 runs both Model 1 and Model 2 cleanly."""
        spec = glm52_spec(
            use_tpu_object=False,
            hardware="v7x_4x4x4",
            parallelism={
                "tp": 1,
                "dp": 16,
                "pp": 4,
                "ep": True,
                "ep_comm": "hierarchical_ag",
            },
        )
        res = sched_mod.evaluate_serving_schedule(
            spec,
            {
                "isl": 8192,
                "osl": 1024,
                "max_num_batched_tokens": 2048,
                "max_num_seqs": 256,
                "concurrencies": [128],
            },
            roofline_model="both",
        )
        m1 = res["models"]["model1"]["points"][0]
        m2 = res["models"]["model2"]["points"][0]
        self.assertTrue(m1["feasible"])
        self.assertTrue(m2["feasible"])
        self.assertEqual(m1["pp_stages"], 4)
        self.assertEqual(m2["pp_stages"], 4)
        self.assertGreater(m1["output_tok_s"], 0.0)
        self.assertGreater(m2["output_tok_s"], 0.0)

    def test_boolean_ep_true_with_tp_gt_1(self) -> None:
        """Boolean ep: True spans EP = TP * PCP * DP with Expert_TP = 1 (no MoE TP AllReduce)."""
        for tp_val, dp_val in ((16, 1), (4, 4)):
            with self.subTest(tp=tp_val, dp=dp_val):
                spec = glm52_spec(
                    use_tpu_object=False,
                    parallelism={
                        "tp": tp_val,
                        "dp": dp_val,
                        "ep": True,
                        "ep_comm": "hierarchical_ag",
                    },
                )
                norm = presets_mod.normalize_to_engine_spec(spec)
                self.assertEqual(norm["parameters"]["EP"], tp_val * dp_val)
                self.assertEqual(norm["parameters"]["Expert_TP"], 1)
                self.assertEqual(norm["parameters"]["TP"], tp_val)
                self.assertEqual(norm["parameters"]["Attn_DP"], dp_val)

                run_res = api_mod.evaluate_roofline_spec(spec)
                moe_mod = next(m for m in run_res.native_result["modules"]
                               if m["component_id"] == "ffn/moe")
                ep_terms = [
                    ct for ct in moe_mod["comm_terms"] if ct["axis"] == "EP"
                ]
                tp_terms = [
                    ct for ct in moe_mod["comm_terms"]
                    if ct["axis"] in ("TP", "Expert_TP")
                ]
                self.assertTrue(any(ct["time_ns"] > 0.0 for ct in ep_terms))
                self.assertTrue(all(ct["time_ns"] == 0.0 for ct in tp_terms))

    def test_model2_merged_op_unit_and_bound_follow_dominant_regime(
            self) -> None:
        """Model 2 _merge_component_ops re-derives unit/bound_by across decode+prefill."""
        mla_spec = {
            "backend":
            "analytic_roofline",
            "model":
            "custom",
            "model_overrides": {
                "name": "mla_probe",
                "hidden_dim": 7168,
                "num_layers": 1,
                "num_q_heads": 128,
                "kv_compressed_dim": 512,
                "q_lora_rank": 1536,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "vocab_size": 129280,
            },
            "components": [{
                "id": "attn",
                "component": "attention/mla",
                "layer_count": "1",
            }],
            "hardware":
            "v7x_2x2x1",
            "regime":
            "decode",
            "parallelism": {
                "tp": 1,
                "dp": 8,
                "ep": 1,
            },
            "serving_config": {
                "batch_size": 64,
                "prompt_len": 8192,
                "context_len": 8192,
                "weight_dtype": "fp8",
                "kv_dtype": "fp8",
                "use_fp8_gemm": True,
            },
            "backend_options": {
                "analytic_roofline": {
                    "conventions": {
                        "attention_matmul_dtype": "fp8",
                        "include_lm_head": False,
                        "count_norm_ops": False,
                    }
                }
            },
        }
        res_pre = sched_mod.evaluate_serving_schedule(
            mla_spec,
            {
                "isl": 8192,
                "osl": 16,
                "mnbt": 8192,
                "concurrency": 64
            },
            concurrencies=[64],
            roofline_model="2",
        )
        pt_pre = res_pre["models"]["model2"]["points"][0]
        self.assertTrue(pt_pre["feasible"])
        self.assertEqual(pt_pre["step_bound"], "VPU")

        res_dec = sched_mod.evaluate_serving_schedule(
            mla_spec,
            {
                "isl": 256,
                "osl": 8192,
                "mnbt": 8192,
                "concurrency": 512
            },
            concurrencies=[512],
            roofline_model="2",
        )
        pt_dec = res_dec["models"]["model2"]["points"][0]
        self.assertTrue(pt_dec["feasible"])
        self.assertEqual(pt_dec["step_bound"], "MXU")

        # Also verify GDN Model 2 merged dominant unit: MXU under default chunked
        # prefill vs VPU under opt-in gdn_non_chunked_prefill=True (and VPU in
        # decode-heavy regime where decode GDN recurrence dominates).
        gdn_spec = {
            "backend":
            "analytic_roofline",
            "model":
            "custom",
            "model_overrides": {
                "name": "gdn_probe",
                "hidden_dim": 4096,
                "num_layers": 1,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 64,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "vocab_size": 248320,
            },
            "components": [{
                "id": "gdn",
                "component": "attention/gdn",
                "layer_count": "1",
            }],
            "hardware":
            "v7x_2x2x1",
            "regime":
            "decode",
            "parallelism": {
                "tp": 1,
                "dp": 8,
                "ep": 1,
            },
            "serving_config": {
                "batch_size": 64,
                "prompt_len": 8192,
                "context_len": 8192,
                "weight_dtype": "fp8",
                "kv_dtype": "fp8",
                "use_fp8_gemm": True,
            },
            "backend_options": {
                "analytic_roofline": {
                    "conventions": {
                        "linear_attention_state_dtype": "bf16",
                        "include_lm_head": False,
                        "count_norm_ops": False,
                    }
                }
            },
        }
        gdn_chunked = sched_mod.evaluate_serving_schedule(
            gdn_spec,
            {
                "isl": 8192,
                "osl": 16,
                "mnbt": 8192,
                "concurrency": 64
            },
            concurrencies=[64],
            roofline_model="2",
        )["models"]["model2"]["points"][0]
        self.assertTrue(gdn_chunked["feasible"])
        self.assertEqual(gdn_chunked["step_bound"], "MXU")

        gdn_spec["serving_config"]["gdn_non_chunked_prefill"] = True
        gdn_non_chunked = sched_mod.evaluate_serving_schedule(
            gdn_spec,
            {
                "isl": 8192,
                "osl": 16,
                "mnbt": 8192,
                "concurrency": 64
            },
            concurrencies=[64],
            roofline_model="2",
        )["models"]["model2"]["points"][0]
        self.assertTrue(gdn_non_chunked["feasible"])
        self.assertEqual(gdn_non_chunked["step_bound"], "VPU")


if __name__ == "__main__":
    unittest.main()
