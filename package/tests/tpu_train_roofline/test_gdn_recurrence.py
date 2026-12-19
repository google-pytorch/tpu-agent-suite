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
"""Mutation-resistant unit tests for Gated DeltaNet (GDN) VPU/MXU recurrence pricing."""

from __future__ import annotations

import math
import unittest
from typing import Any

from package.tests.tpu_train_roofline import RooflineImportGuard

_IMPORT_GUARD = RooflineImportGuard()
api_mod: Any = None
conventions_mod: Any = None
fusion_mod: Any = None
op_table_mod: Any = None
serving_scheduler_mod: Any = None
types_mod: Any = None


def setUpModule() -> None:
    global api_mod, conventions_mod, fusion_mod, op_table_mod, serving_scheduler_mod, types_mod
    (
        api_mod,
        conventions_mod,
        fusion_mod,
        op_table_mod,
        serving_scheduler_mod,
        types_mod,
    ) = _IMPORT_GUARD.enter("api", "core.conventions", "core.fusion",
                            "op_table", "serving_scheduler", "core.types")


def tearDownModule() -> None:
    _IMPORT_GUARD.exit()


def _gdn_spec(
    *,
    regime: str = "decode",
    batch_size: int = 512,
    prompt_len: int = 1024,
    context_len: int = 1024,
    tp: int = 1,
    attn_dp: int = 8,
    pcp: int = 1,
    d_k: int = 128,
    d_v: int = 128,
    state_dtype: str = "bf16",
    act_dtype: str = "bf16",
    use_fp8_gemm: bool = True,
    mxu_contraction_padding: bool = False,
    attention_low_contraction_half_rate: bool = False,
    gdn_non_chunked_prefill: bool | None = None,
) -> dict[str, Any]:
    """Builds a minimal single-component GDN call spec (Qwen3.5-397B dimensions)."""
    par: dict[str, Any] = {
        "tp": tp,
        "dp": 1,
        "ep": 8 // max(tp, 1),
        "attn_dp": attn_dp,
    }
    if pcp > 1:
        par["pcp"] = pcp
    srv: dict[str, Any] = {
        "batch_size": batch_size,
        "weight_dtype": "fp8" if use_fp8_gemm else "bf16",
        "kv_dtype": "fp8",
        "use_fp8_gemm": use_fp8_gemm,
        "context_len": context_len,
    }
    if regime == "prefill":
        srv["prompt_len"] = prompt_len
    conv: dict[str, Any] = {
        "ici_bandwidth_model": "per_link",
        "pricing_model": "first_principles_roofline",
        "linear_attention_output_gate": True,
        "linear_attention_state_dtype": state_dtype,
        "attention_matmul_dtype": "fp8",
        "mxu_contraction_padding": mxu_contraction_padding,
        "attention_low_contraction_half_rate":
        attention_low_contraction_half_rate,
        "include_lm_head": False,
        "count_norm_ops": False,
    }
    if act_dtype != "bf16":
        conv["model_dtypes"] = {"act_dtype": act_dtype}
    if gdn_non_chunked_prefill is not None:
        conv["gdn_non_chunked_prefill"] = gdn_non_chunked_prefill
    return {
        "backend":
        "analytic_roofline",
        "model":
        "custom",
        "model_overrides": {
            "name": "gdn_test",
            "hidden_dim": 4096,
            "num_layers": 1,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 64,
            "linear_key_head_dim": d_k,
            "linear_value_head_dim": d_v,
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
        regime,
        "parallelism":
        par,
        "serving_config":
        srv,
        "backend_options": {
            "analytic_roofline": {
                "conventions": conv,
            }
        },
    }


def _get_gdn_output(spec: dict[str, Any]) -> Any:
    res = api_mod.evaluate_roofline_spec(spec)
    return [
        c for c, _ in res.raw_outputs if c.component_id == "attention/gdn"
    ][0]


class GdnRecurrencePricingTest(unittest.TestCase):
    """Verifies GDN recurrence VPU/MXU op split, pipe selection, and op-descriptor parity."""

    def test_decode_recurrence_vpu_and_mxu_exact_flops_and_time(self) -> None:
        """Decode GDN matches first-principles VPU + BF16 MXU recurrence FLOPs and compute time."""
        comp = _get_gdn_output(_gdn_spec(regime="decode"))

        # Exact total FLOPs for B_local=64, T=1, D=4096, H_k=16, H_v=64, d_k=128, d_v=128, K_conv=4:
        # Projections: 2 * 64 * 4096 * (4096 + 3*8192 + 128) = 15,099,494,400
        # Short Conv1D: 2 * 64 * 12288 * 4 = 6,291,456
        # Recurrence MXU (MM1+MM2+MM3): 6 * 64 * 64 * 128 * 128 = 402,653,184
        # Recurrence VPU (decay+add+delta+beta+L2norm): 64 * (2*64*128*128 + 2*64*128 + 6*16*128 + 64) = 136,056,832
        expected_flops = 15_644_495_872.0
        self.assertAlmostEqual(comp.total_flops, expected_flops, places=0)

        # On TPU7x (Peak_MXU_FP8=2307, Peak_MXU_BF16=1153.5, Peak_VPU=18.0 TFLOPS/core):
        # Proj: 15099494400 / 2307e9 = 0.0065450778 ms
        # Conv: 6291456 / 18e9 = 0.0003495253 ms
        # Rec MXU: 402653184 / 1153.5e9 = 0.0003490708 ms
        # Rec VPU: 136056832 / 18e9 = 0.0075587129 ms
        # Total = 0.0148023868 ms
        expected_ms = (15_099_494_400.0 / 2307e9 + 6_291_456.0 / 18e9 +
                       402_653_184.0 / 1153.5e9 + 136_056_832.0 / 18e9)
        self.assertTrue(
            math.isclose(comp.compute_time_ns / 1e6, expected_ms,
                         rel_tol=1e-9),
            f"got {comp.compute_time_ns / 1e6:.9f} ms vs expected {expected_ms:.9f} ms",
        )

        # Verify pipes explicitly: VPU recurrence must use Peak_VPU and dominate MXU recurrence (>20x).
        terms_by_name = {t.name: t for t in comp.compute_terms}
        vpu_term = [
            t for n, t in terms_by_name.items() if "Recurrent Kernel VPU" in n
        ][0]
        mxu_term = [
            t for n, t in terms_by_name.items() if "Recurrent Kernel MXU" in n
        ][0]
        conv_term = [t for n, t in terms_by_name.items() if "Conv1D" in n][0]
        self.assertEqual(vpu_term.pipe, "Peak_VPU")
        self.assertEqual(mxu_term.pipe, "Peak_MXU_BF16")
        self.assertEqual(conv_term.pipe, "Peak_VPU")
        self.assertGreater(vpu_term.time_ns, 20.0 * mxu_term.time_ns)

    def test_prefill_recurrence_vpu_scales_with_tokens_tp_and_pcp(
            self) -> None:
        """Default chunked prefill uses 4x MXU scan; opt-in gdn_non_chunked_prefill=True uses VPU recurrence."""
        # Default (gdn_non_chunked_prefill=False): chunked 4x MXU scan, no VPU recurrence.
        chunked_base = _get_gdn_output(
            _gdn_spec(regime="prefill",
                      batch_size=8,
                      prompt_len=8192,
                      context_len=8192,
                      tp=1,
                      attn_dp=8,
                      pcp=1))
        chunked_tp2 = _get_gdn_output(
            _gdn_spec(regime="prefill",
                      batch_size=8,
                      prompt_len=8192,
                      context_len=8192,
                      tp=2,
                      attn_dp=4,
                      pcp=1))
        chunked_pcp4 = _get_gdn_output(
            _gdn_spec(regime="prefill",
                      batch_size=8,
                      prompt_len=8192,
                      context_len=8192,
                      tp=1,
                      attn_dp=8,
                      pcp=4))
        self.assertTrue(
            math.isclose(chunked_base.compute_time_ns,
                         chunked_tp2.compute_time_ns,
                         rel_tol=1e-9))
        self.assertTrue(
            math.isclose(chunked_pcp4.compute_time_ns * 4.0,
                         chunked_base.compute_time_ns,
                         rel_tol=1e-9))
        chunked_terms = [
            t for t in chunked_base.compute_terms
            if "Chunked Recurrent" in t.name
        ]
        self.assertEqual(len(chunked_terms), 1)
        self.assertEqual(chunked_terms[0].pipe, "Peak_MXU_BF16")
        self.assertFalse(
            any("Recurrent Kernel VPU" in t.name
                for t in chunked_base.compute_terms))

        # Opt-in gdn_non_chunked_prefill=True: non-chunked per-token VPU+MXU recurrence.
        base = _get_gdn_output(
            _gdn_spec(regime="prefill",
                      batch_size=8,
                      prompt_len=8192,
                      context_len=8192,
                      tp=1,
                      attn_dp=8,
                      pcp=1,
                      gdn_non_chunked_prefill=True))
        tp2 = _get_gdn_output(
            _gdn_spec(regime="prefill",
                      batch_size=8,
                      prompt_len=8192,
                      context_len=8192,
                      tp=2,
                      attn_dp=4,
                      pcp=1,
                      gdn_non_chunked_prefill=True))
        pcp4 = _get_gdn_output(
            _gdn_spec(regime="prefill",
                      batch_size=8,
                      prompt_len=8192,
                      context_len=8192,
                      tp=1,
                      attn_dp=8,
                      pcp=4,
                      gdn_non_chunked_prefill=True))

        # Base has B_local=1, tok=8192, TP=1.
        # tp2 has B_local=2, tok=8192, TP=2 -> same per-rank compute!
        self.assertTrue(
            math.isclose(base.compute_time_ns,
                         tp2.compute_time_ns,
                         rel_tol=1e-9))
        # pcp4 divides local tokens by 4 -> exact 1/4 compute time and FLOPs.
        self.assertTrue(
            math.isclose(pcp4.compute_time_ns * 4.0,
                         base.compute_time_ns,
                         rel_tol=1e-9))
        self.assertTrue(
            math.isclose(pcp4.total_flops * 4.0,
                         base.total_flops,
                         rel_tol=1e-9))

        # VPU recurrence alone is ~0.97 ms (> 0.96 ms, vs ~0.045 ms MXU recurrence) for B_local=1, S=8192.
        vpu_term = [
            t for t in base.compute_terms if "Recurrent Kernel VPU" in t.name
        ][0]
        mxu_term = [
            t for t in base.compute_terms if "Recurrent Kernel MXU" in t.name
        ][0]
        self.assertEqual(vpu_term.pipe, "Peak_VPU")
        self.assertEqual(mxu_term.pipe, "Peak_MXU_BF16")
        self.assertGreater(vpu_term.time_ns / 1e6, 0.96)
        self.assertGreater(vpu_term.time_ns, 20.0 * mxu_term.time_ns)
        self.assertGreater(base.compute_time_ns, chunked_base.compute_time_ns)

        # Decode clamps PCP to 1: pcp=4 must match pcp=1 in both rollup and op_descriptors.
        dec_pcp1 = _get_gdn_output(_gdn_spec(regime="decode", pcp=1))
        dec_pcp4 = _get_gdn_output(_gdn_spec(regime="decode", pcp=4))
        self.assertTrue(
            math.isclose(dec_pcp4.compute_time_ns,
                         dec_pcp1.compute_time_ns,
                         rel_tol=1e-9))
        top_pcp4 = [
            op for op in dec_pcp4.op_descriptors if op.role in ("op", "fused")
        ]
        self.assertTrue(
            math.isclose(
                sum(op.compute_time_ns for op in top_pcp4),
                dec_pcp4.compute_time_ns,
                rel_tol=1e-9,
            ))

    def test_state_dtype_and_act_dtype_select_vpu_and_mxu_pipes(self) -> None:
        """linear_attention_state_dtype and act_dtype route recurrence and conv1d to exact pipes."""
        c_bf16 = _get_gdn_output(_gdn_spec(regime="decode",
                                           state_dtype="bf16"))
        c_fp32 = _get_gdn_output(_gdn_spec(regime="decode",
                                           state_dtype="fp32"))
        c_fp8 = _get_gdn_output(_gdn_spec(regime="decode", state_dtype="fp8"))

        def _term(comp: Any, substr: str) -> Any:
            return [t for t in comp.compute_terms if substr in t.name][0]

        # fp32 state -> Peak_VPU_FP32 (half of Peak_VPU on v7x -> 2x VPU time), MXU stays BF16.
        self.assertEqual(
            _term(c_fp32, "Recurrent Kernel VPU").pipe, "Peak_VPU_FP32")
        self.assertEqual(
            _term(c_fp32, "Recurrent Kernel MXU").pipe, "Peak_MXU_BF16")
        self.assertTrue(
            math.isclose(
                _term(c_fp32, "Recurrent Kernel VPU").time_ns,
                2.0 * _term(c_bf16, "Recurrent Kernel VPU").time_ns,
                rel_tol=1e-9,
            ))
        self.assertTrue(
            math.isclose(
                _term(c_fp32, "Recurrent Kernel MXU").time_ns,
                _term(c_bf16, "Recurrent Kernel MXU").time_ns,
                rel_tol=1e-9,
            ))

        # fp8 state -> MXU uses Peak_MXU_FP8 (2x faster on v7x -> 0.5x MXU time), VPU stays Peak_VPU.
        self.assertEqual(
            _term(c_fp8, "Recurrent Kernel MXU").pipe, "Peak_MXU_FP8")
        self.assertEqual(_term(c_fp8, "Recurrent Kernel VPU").pipe, "Peak_VPU")
        self.assertTrue(
            math.isclose(
                _term(c_fp8, "Recurrent Kernel MXU").time_ns,
                0.5 * _term(c_bf16, "Recurrent Kernel MXU").time_ns,
                rel_tol=1e-9,
            ))

        # fp32 act_dtype -> Conv1D routes to Peak_VPU_FP32 (2x Conv1D time on v7x)
        # in both decode AND prefill, across both rollup compute_terms and short_conv1d op_descriptor.
        for regime in ("decode", "prefill"):
            with self.subTest(conv_act_fp32_regime=regime):
                r_bf16 = _get_gdn_output(
                    _gdn_spec(regime=regime,
                              state_dtype="bf16",
                              act_dtype="bf16"))
                r_fp32 = _get_gdn_output(
                    _gdn_spec(regime=regime,
                              state_dtype="bf16",
                              act_dtype="fp32"))
                conv_term_bf16 = _term(r_bf16, "Conv1D")
                conv_term_fp32 = _term(r_fp32, "Conv1D")
                self.assertEqual(conv_term_fp32.pipe, "Peak_VPU_FP32")
                self.assertTrue(
                    math.isclose(
                        conv_term_fp32.time_ns,
                        2.0 * conv_term_bf16.time_ns,
                        rel_tol=1e-9,
                    ))
                conv_op_bf16 = [
                    op for op in r_bf16.op_descriptors
                    if op.op_id == "attention/gdn::short_conv1d"
                ][0]
                conv_op_fp32 = [
                    op for op in r_fp32.op_descriptors
                    if op.op_id == "attention/gdn::short_conv1d"
                ][0]
                self.assertEqual(conv_op_fp32.compute_pipe, "Peak_VPU_FP32")
                self.assertTrue(
                    math.isclose(
                        conv_op_fp32.compute_time_ns,
                        conv_term_fp32.time_ns,
                        rel_tol=1e-9,
                    ))
                self.assertTrue(
                    math.isclose(
                        conv_op_fp32.compute_time_ns,
                        2.0 * conv_op_bf16.compute_time_ns,
                        rel_tol=1e-9,
                    ))

    def test_op_descriptors_match_rollup_and_contraction_padding(self) -> None:
        """OpDescriptors match rollup FLOPs/compute across regimes, chunked/non-chunked prefill, state dtypes, and MXU padding."""
        for regime, non_chunked in (("decode", None), ("prefill", False),
                                    ("prefill", True)):
            for state_dtype in ("bf16", "fp32", "fp8"):
                with self.subTest(regime=regime,
                                  non_chunked=non_chunked,
                                  state_dtype=state_dtype):
                    comp = _get_gdn_output(
                        _gdn_spec(regime=regime,
                                  state_dtype=state_dtype,
                                  gdn_non_chunked_prefill=non_chunked))
                    top_ops = [
                        op for op in comp.op_descriptors
                        if op.role in ("op", "fused")
                    ]
                    op_ids = [op.op_id for op in top_ops]
                    self.assertIn("attention/gdn::short_conv1d", op_ids)
                    self.assertIn("attention/gdn::state_recurrence", op_ids)

                    rec_op = [
                        op for op in top_ops
                        if op.op_id == "attention/gdn::state_recurrence"
                    ][0]
                    if regime == "prefill" and not non_chunked:
                        self.assertEqual(rec_op.role, "op")
                        self.assertEqual(rec_op.unit, "mxu")
                        self.assertEqual(rec_op.shape["n_mat"], 2)
                    else:
                        self.assertEqual(rec_op.role, "fused")
                        sub_ops = [
                            op for op in comp.op_descriptors if
                            op.role == "sub" and op.parent == rec_op.operator
                        ]
                        self.assertEqual(len(sub_ops), 2)
                        self.assertEqual({s.unit
                                          for s in sub_ops}, {"mxu", "vpu"})

                    self.assertTrue(
                        math.isclose(
                            sum(op.compute_time_ns for op in top_ops),
                            comp.compute_time_ns,
                            rel_tol=1e-9,
                        ))
                    self.assertTrue(
                        math.isclose(
                            sum(op.flops for op in top_ops),
                            comp.total_flops,
                            rel_tol=1e-9,
                        ))
                    # Weight-read parity (including decode + prefill short_conv1d weight reads)
                    # and KV/state-read parity between rollup memory_terms and op_descriptors.
                    conv_op = [
                        op for op in top_ops
                        if op.op_id == "attention/gdn::short_conv1d"
                    ][0]
                    # conv_dim = 2*16*128 + 64*128 = 12288, K_conv = 4, bytes_weight_read = 1 (fp8), TP = 1
                    self.assertAlmostEqual(conv_op.weight_read_bytes,
                                           12288.0 * 4.0 * 1.0,
                                           places=3)
                    rollup_weight_bytes = sum(m.bytes_transferred
                                              for m in comp.memory_terms
                                              if m.tensor_class == "weight")
                    self.assertTrue(
                        math.isclose(
                            sum(op.weight_read_bytes for op in top_ops),
                            rollup_weight_bytes,
                            rel_tol=1e-9,
                        ))
                    rollup_kv_bytes = sum(m.bytes_transferred
                                          for m in comp.memory_terms
                                          if m.tensor_class == "kv_cache")
                    self.assertTrue(
                        math.isclose(
                            sum(op.kv_read_bytes for op in top_ops),
                            rollup_kv_bytes,
                            rel_tol=1e-9,
                        ))

        # Contraction padding and attention_low_contraction_half_rate with D_k_lin = 64 < MXU_DIM = 256
        # must match between rollup and op_descriptors in decode, default prefill, and opt-in prefill.
        for regime, non_chunked in (("decode", None), ("prefill", False),
                                    ("prefill", True)):
            with self.subTest(padding_regime=regime, non_chunked=non_chunked):
                unpadded = _get_gdn_output(
                    _gdn_spec(regime=regime,
                              d_k=64,
                              mxu_contraction_padding=False,
                              gdn_non_chunked_prefill=non_chunked))
                padded = _get_gdn_output(
                    _gdn_spec(regime=regime,
                              d_k=64,
                              mxu_contraction_padding=True,
                              gdn_non_chunked_prefill=non_chunked))
                top_padded = [
                    op for op in padded.op_descriptors
                    if op.role in ("op", "fused")
                ]
                self.assertTrue(
                    math.isclose(
                        sum(op.compute_time_ns for op in top_padded),
                        padded.compute_time_ns,
                        rel_tol=1e-9,
                    ))
                # MXU recurrence FLOPs scale 4x (64 -> 256 on v7x), so padded compute time strictly exceeds unpadded.
                self.assertGreater(padded.compute_time_ns,
                                   unpadded.compute_time_ns)
                term_substr = ("Chunked Recurrent" if
                               (regime == "prefill" and not non_chunked) else
                               "Recurrent Kernel MXU")
                rec_mxu_unpad = [
                    t for t in unpadded.compute_terms if term_substr in t.name
                ][0]
                rec_mxu_pad = [
                    t for t in padded.compute_terms if term_substr in t.name
                ][0]
                self.assertTrue(
                    math.isclose(rec_mxu_pad.flops,
                                 4.0 * rec_mxu_unpad.flops,
                                 rel_tol=1e-9))

                # attention_low_contraction_half_rate=True with D_k_lin = 64 <= MXU_DIM / 2 (128 on v7x)
                # halves MXU recurrence peak rate (2x MXU time) and matches op_descriptors exactly.
                half_rate = _get_gdn_output(
                    _gdn_spec(
                        regime=regime,
                        d_k=64,
                        mxu_contraction_padding=False,
                        attention_low_contraction_half_rate=True,
                        gdn_non_chunked_prefill=non_chunked,
                    ))
                top_half = [
                    op for op in half_rate.op_descriptors
                    if op.role in ("op", "fused")
                ]
                self.assertTrue(
                    math.isclose(
                        sum(op.compute_time_ns for op in top_half),
                        half_rate.compute_time_ns,
                        rel_tol=1e-9,
                    ))
                rec_mxu_half = [
                    t for t in half_rate.compute_terms if term_substr in t.name
                ][0]
                self.assertTrue(
                    math.isclose(rec_mxu_half.time_ns,
                                 2.0 * rec_mxu_unpad.time_ns,
                                 rel_tol=1e-9))

    def test_op_table_fusion_groups_and_serving_scheduler_classify_vpu_bound(
            self) -> None:
        """Default prefill is MXU-bound; opt-in gdn_non_chunked_prefill=True is VPU-bound across op_table, fusion, and scheduler."""
        default_prefill_spec = _gdn_spec(
            regime="prefill",
            batch_size=8,
            prompt_len=1024,
            context_len=1024,
            tp=1,
            attn_dp=8,
        )
        tbl_def = op_table_mod.build_op_table(default_prefill_spec)
        rec_tbl_def = [
            r for r in tbl_def["rows"]
            if r.get("op_id") == "attention/gdn::state_recurrence"
        ][0]
        fg_def = fusion_mod.evaluate_fusion_groups(
            fusion_mod.build_op_graph(default_prefill_spec), [])
        rec_fg_def = [
            r for r in fg_def.rows
            if r.get("op_id") == "attention/gdn::state_recurrence"
        ][0]
        self.assertEqual(rec_tbl_def["unit"], "mxu")
        self.assertEqual(rec_tbl_def["bound_by"], "HBM")
        self.assertEqual(rec_fg_def["bound_by"], "HBM")

        # Opt in via serving_config.gdn_non_chunked_prefill to verify call-spec wiring too.
        prefill_spec = _gdn_spec(
            regime="prefill",
            batch_size=8,
            prompt_len=1024,
            context_len=1024,
            tp=1,
            attn_dp=8,
        )
        prefill_spec["serving_config"]["gdn_non_chunked_prefill"] = True
        tbl = op_table_mod.build_op_table(prefill_spec)
        rec_tbl = [
            r for r in tbl["rows"]
            if r.get("op_id") == "attention/gdn::state_recurrence"
        ][0]
        fg = fusion_mod.evaluate_fusion_groups(
            fusion_mod.build_op_graph(prefill_spec), [])
        rec_fg = [
            r for r in fg.rows
            if r.get("op_id") == "attention/gdn::state_recurrence"
        ][0]

        self.assertEqual(rec_tbl["unit"], "vpu")
        self.assertEqual(rec_tbl["bound_by"], "VPU")
        self.assertEqual(rec_fg["bound_by"], "VPU")

        # Prefill-heavy Model 2 workload: MXU under default chunked prefill, VPU with opt-in non-chunked prefill.
        sched_spec = _gdn_spec(
            regime="decode",
            batch_size=64,
            context_len=8192,
            tp=1,
            attn_dp=8,
        )
        res_def = serving_scheduler_mod.evaluate_serving_schedule(
            sched_spec,
            {
                "isl": 8192,
                "osl": 16,
                "mnbt": 8192,
                "concurrency": 64
            },
            concurrencies=[64],
            roofline_model="2",
        )
        self.assertEqual(
            res_def["models"]["model2"]["points"][0]["step_bound"], "MXU")

        sched_spec["serving_config"]["gdn_non_chunked_prefill"] = True
        res_sched = serving_scheduler_mod.evaluate_serving_schedule(
            sched_spec,
            {
                "isl": 8192,
                "osl": 16,
                "mnbt": 8192,
                "concurrency": 64
            },
            concurrencies=[64],
            roofline_model="both",
        )
        self.assertEqual(
            res_sched["models"]["model2"]["points"][0]["step_bound"], "VPU")

    def test_make_fused_op_dominant_unit_and_pipe_consistency(self) -> None:
        """make_fused_op chooses compute_pipe from the winning unit (multi-child sum & ties)."""
        OpDescriptor = types_mod.OpDescriptor
        make_fused_op = types_mod.make_fused_op

        # Synthetic timings: multi-child MXU sum > single VPU child (GQA/SWA FlashAttention pattern).
        c_qk = OpDescriptor(operator="qk",
                            unit="mxu",
                            compute_pipe="Peak_MXU_FP8",
                            compute_time_ns=15.0)
        c_sm = OpDescriptor(operator="sm",
                            unit="vpu",
                            compute_pipe="Peak_VPU_FP32",
                            compute_time_ns=22.0)
        c_av = OpDescriptor(operator="av",
                            unit="mxu",
                            compute_pipe="Peak_MXU_BF16",
                            compute_time_ns=18.0)
        parent = make_fused_op("Attn: Flash Attention QK+AV",
                               [c_qk, c_sm, c_av])[0]
        self.assertEqual(parent.unit, "mxu")
        # Picks the slower child within the winning MXU unit (c_av > c_qk).
        self.assertEqual(parent.compute_pipe, "Peak_MXU_BF16")

        # Equal vpu_ns == mxu_ns with VPU child first resolves both unit and pipe to MXU.
        c_vpu = OpDescriptor(operator="v",
                             unit="vpu",
                             compute_pipe="Peak_VPU",
                             compute_time_ns=5.0)
        c_mxu = OpDescriptor(operator="m",
                             unit="mxu",
                             compute_pipe="Peak_MXU_BF16",
                             compute_time_ns=5.0)
        parent_eq = make_fused_op("Equal", [c_vpu, c_mxu])[0]
        self.assertEqual(parent_eq.unit, "mxu")
        self.assertEqual(parent_eq.compute_pipe, "Peak_MXU_BF16")

        # VPU strictly larger resolves both unit and pipe to VPU.
        c_vpu_big = OpDescriptor(operator="v",
                                 unit="vpu",
                                 compute_pipe="Peak_VPU_FP32",
                                 compute_time_ns=20.0)
        parent_vpu = make_fused_op("GDN: State Recurrence",
                                   [c_mxu, c_vpu_big])[0]
        self.assertEqual(parent_vpu.unit, "vpu")
        self.assertEqual(parent_vpu.compute_pipe, "Peak_VPU_FP32")

        # Zero-time VPU-only children keep unit="vpu" consistent with compute_pipe.
        c_vpu_zero = OpDescriptor(operator="vz",
                                  unit="vpu",
                                  compute_pipe="Peak_VPU",
                                  compute_time_ns=0.0)
        parent_zero = make_fused_op("ZeroVPU", [c_vpu_zero])[0]
        self.assertEqual(parent_zero.unit, "vpu")
        self.assertEqual(parent_zero.compute_pipe, "Peak_VPU")

    def test_training_regime_preserved(self) -> None:
        """Training regime still evaluates GDN chunked scan cleanly."""
        spec = _gdn_spec(regime="prefill")
        spec["regime"] = "training"
        spec["training_config"] = {
            "global_batch_size": 64,
            "seq_len": 4096,
            "weight_dtype": "bf16",
            "act_dtype": "bf16",
            "grad_dtype": "bf16",
        }
        spec.pop("serving_config", None)
        spec["parallelism"] = {"tp": 1, "dp": 8, "fsdp": 1}
        comp = _get_gdn_output(spec)
        self.assertGreater(comp.total_flops, 0.0)
        self.assertGreater(comp.compute_time_ns, 0.0)

    def test_conv_kernel_zero_clamps_state_bytes_and_recurrence_label(
            self) -> None:
        """K_conv=0 clamps conv state bytes to 0 across rollup and OpDescriptors."""
        for regime, non_chunked in (("decode", False), ("prefill", False),
                                    ("prefill", True)):
            with self.subTest(regime=regime, non_chunked=non_chunked):
                gdn_k0 = {
                    "backend":
                    "analytic_roofline",
                    "model":
                    "custom",
                    "model_overrides": {
                        "name": "gdn_k0",
                        "hidden_dim": 4096,
                        "num_layers": 1,
                        "linear_num_key_heads": 16,
                        "linear_num_value_heads": 64,
                        "linear_key_head_dim": 128,
                        "linear_value_head_dim": 128,
                        "linear_conv_kernel_dim": 0,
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
                    regime,
                    "parallelism": {
                        "tp": 1,
                        "dp": 1,
                        "ep": 1,
                    },
                    "serving_config": {
                        "batch_size": 1,
                        "prompt_len": 64,
                        "context_len": 128,
                        "weight_dtype": "bf16",
                        "kv_dtype": "bf16",
                    },
                    "backend_options": {
                        "analytic_roofline": {
                            "conventions": {
                                "include_lm_head": False,
                                "count_norm_ops": False,
                                "gdn_non_chunked_prefill": non_chunked,
                            }
                        }
                    },
                }
                comp = api_mod.evaluate_roofline_spec(gdn_k0).raw_outputs[0][0]
                rollup_kv = sum(m.bytes_transferred for m in comp.memory_terms
                                if m.tensor_class == "kv_cache")
                op_kv = sum(o.kv_read_bytes for o in comp.op_descriptors
                            if o.role in ("op", "fused"))
                self.assertEqual(rollup_kv, op_kv)
                expected_state_res = 64 * 128 * 128 * 2.0
                self.assertEqual(comp.kv_cache_bytes, expected_state_res)
                if regime == "decode" or non_chunked:
                    sub_vpu = [
                        o for o in comp.op_descriptors
                        if o.role == "sub" and o.unit == "vpu"
                    ][0]
                    self.assertEqual(
                        sub_vpu.operator,
                        "GDN: Recurrence VPU (Decay+Add+Delta+Beta+Norm)",
                    )

    def test_gdn_non_chunked_prefill_rejects_non_boolean_string(self) -> None:
        """String 'false' must be rejected rather than silently coerced via bool()."""
        with self.assertRaises(ValueError):
            conventions_mod.parse_modeling_conventions(
                {"gdn_non_chunked_prefill": "false"})
        bad_spec = {
            "model":
            "custom",
            "model_overrides": {
                "name": "gdn_str_bool",
                "hidden_dim": 4096,
                "num_layers": 1,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 64,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "vocab_size": 32000,
            },
            "components": [{
                "id": "gdn",
                "component": "attention/gdn",
                "layer_count": "1",
            }],
            "hardware":
            "v7x_2x2x1",
            "regime":
            "prefill",
            "parallelism": {
                "tp": 1,
                "dp": 1,
            },
            "serving_config": {
                "batch_size": 1,
                "prompt_len": 64,
                "context_len": 128,
                "weight_dtype": "bf16",
                "kv_dtype": "bf16",
            },
            "backend_options": {
                "analytic_roofline": {
                    "conventions": {
                        "include_lm_head": False,
                        "count_norm_ops": False,
                        "gdn_non_chunked_prefill": "false",
                    }
                }
            },
        }
        with self.assertRaises(ValueError):
            api_mod.evaluate_roofline_spec(bad_spec)


if __name__ == "__main__":
    unittest.main()
