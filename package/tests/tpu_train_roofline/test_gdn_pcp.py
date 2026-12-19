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
"""Mutation-resistant unit tests for GDN prefill context-parallelism (PCP) collectives."""

from __future__ import annotations

import unittest
from typing import Any

from package.tests.tpu_train_roofline import RooflineImportGuard

_IMPORT_GUARD = RooflineImportGuard()
api_mod: Any = None
conventions_mod: Any = None
gdn_mod: Any = None
op_table_mod: Any = None
types_mod: Any = None


def setUpModule() -> None:
    global api_mod, conventions_mod, gdn_mod, op_table_mod, types_mod
    api_mod, conventions_mod, gdn_mod, op_table_mod, types_mod = _IMPORT_GUARD.enter(
        "api",
        "core.conventions",
        "components.attention.gdn",
        "op_table",
        "core.types",
    )


def tearDownModule() -> None:
    _IMPORT_GUARD.exit()


def _gdn_prefill_spec(
    *,
    pcp: int = 1,
    tp: int = 1,
    dp: int = 1,
    attn_dp: int = 1,
    batch_size: int = 1,
    prompt_len: int = 8192,
    context_len: int | None = None,
    chunk_tokens: int | None = None,
    use_fp8_gemm: bool = True,
    hardware: str = "v7x_4",
    include_rmsnorm: bool = False,
) -> dict[str, Any]:
    srv: dict[str, Any] = {
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "context_len": context_len if context_len is not None else prompt_len,
        "weight_dtype": "fp8" if use_fp8_gemm else "bf16",
        "kv_dtype": "fp8" if use_fp8_gemm else "bf16",
        "use_fp8_gemm": use_fp8_gemm,
    }
    if chunk_tokens is not None:
        srv["chunk_tokens"] = chunk_tokens
    components: list[dict[str, Any]] = []
    if include_rmsnorm:
        components.append({
            "id": "pre_attn_norm",
            "component": "norm/rmsnorm",
            "layer_count": "L",
        })
    components.extend([
        {
            "id": "gdn_attn",
            "component": "attention/gdn",
            "layer_count": "L",
        },
        {
            "id": "ffn",
            "component": "ffn/dense_ffn",
            "layer_count": "L",
        },
    ])
    return {
        "backend": "analytic_roofline",
        "model": "custom",
        "model_overrides": {
            "name": "gdn_pcp_test_model",
            "L": 4,
            "D": 4096,
            "H_q": 32,
            "H_kv": 2,
            "D_h": 256,
            "H_k_lin": 16,
            "H_v_lin": 64,
            "D_k_lin": 128,
            "D_v_lin": 128,
            "K_conv": 4,
            "F": 1024,
            "V": 32000,
        },
        "components": components,
        "hardware": hardware,
        "regime": "prefill",
        "parallelism": {
            "tp": tp,
            "pcp": pcp,
            "dp": dp,
            "attn_dp": attn_dp,
        },
        "serving_config": srv,
        "backend_options": {
            "analytic_roofline": {
                "conventions": {
                    "ici_bandwidth_model": "per_link",
                    "pricing_model": "first_principles_roofline",
                    "include_lm_head": False,
                    "count_norm_ops": include_rmsnorm,
                    "comm_compute_overlap": "none",
                }
            }
        },
    }


def _find_gdn_output(run_res: Any) -> Any:
    for out, _ in run_res.raw_outputs:
        if out.component_id == "attention/gdn":
            return out
    raise AssertionError("attention/gdn component output not found")


class GdnPrefillPcpTest(unittest.TestCase):
    """Verifies GDN PCP collectives, compute/HBM scaling, dtypes, and OpGraph wiring."""

    def _assert_non_comm_op_parity(self, gdn_out: Any) -> None:
        """Asserts non-collective OpDescriptors sum to ComponentOutput compute/HBM totals."""
        mem_by_name = {
            m.name: m.bytes_transferred
            for m in gdn_out.memory_terms
        }
        non_comm_ops = [
            op for op in gdn_out.op_descriptors
            if op.unit != "collective" and op.role != "sub"
        ]
        self.assertGreater(gdn_out.total_flops, 0.0)
        self.assertGreater(gdn_out.kv_cache_bytes, 0.0)
        self.assertAlmostEqual(sum(op.flops for op in non_comm_ops),
                               gdn_out.total_flops,
                               places=3)
        self.assertAlmostEqual(
            sum(op.weight_read_bytes for op in non_comm_ops),
            mem_by_name["GDN Projection & Conv Weights Read"],
            places=3,
        )
        self.assertAlmostEqual(
            sum(op.weight_resident_bytes for op in non_comm_ops),
            gdn_out.weight_bytes,
            places=3,
        )
        self.assertAlmostEqual(
            sum(op.kv_read_bytes for op in non_comm_ops),
            mem_by_name["GDN Recurrent State & Conv State Write to HBM"],
            places=3,
        )
        self.assertAlmostEqual(
            sum(op.kv_resident_bytes for op in non_comm_ops),
            gdn_out.kv_cache_bytes,
            places=3,
        )

    def test_pcp_1_vs_pcp_8_fp8_exact_volumes_and_scaling(self) -> None:
        """PCP=1 emits zero PCP collectives; PCP=8 converts PCP into head sharding with exact volumes."""
        res_pcp1 = api_mod.evaluate_roofline_spec(
            _gdn_prefill_spec(pcp=1,
                              tp=1,
                              batch_size=1,
                              prompt_len=65536,
                              use_fp8_gemm=True))
        gdn_pcp1 = _find_gdn_output(res_pcp1)
        self.assertEqual(
            [ct for ct in gdn_pcp1.comm_terms if ct.axis == "PCP"],
            [],
        )
        self.assertEqual(gdn_pcp1.communication_time_ns, 0.0)

        res_pcp8 = api_mod.evaluate_roofline_spec(
            _gdn_prefill_spec(pcp=8,
                              tp=1,
                              batch_size=1,
                              prompt_len=65536,
                              use_fp8_gemm=True))
        gdn_pcp8 = _find_gdn_output(res_pcp8)
        pcp_terms = [ct for ct in gdn_pcp8.comm_terms if ct.axis == "PCP"]
        self.assertEqual(len(pcp_terms), 2)

        ag_term, rs_term = pcp_terms
        self.assertEqual(ag_term.name, "GDN PCP Activation AllGather")
        self.assertEqual(ag_term.collective_type, "AllGather")
        self.assertEqual(ag_term.comm_group, "cp")
        self.assertEqual(ag_term.dtype, "fp8")

        self.assertEqual(rs_term.name, "GDN PCP Output ReduceScatter")
        self.assertEqual(rs_term.collective_type, "ReduceScatter")
        self.assertEqual(rs_term.comm_group, "cp")
        self.assertEqual(rs_term.dtype, "bf16")

        expected_ag_raw = 1.0 * 65536.0 * 4096.0 * 1.0
        expected_rs_raw = 1.0 * 65536.0 * 4096.0 * 2.0
        ring_factor = 7.0 / 8.0
        self.assertAlmostEqual(ag_term.raw_volume_bytes,
                               expected_ag_raw,
                               places=3)
        self.assertAlmostEqual(rs_term.raw_volume_bytes,
                               expected_rs_raw,
                               places=3)
        self.assertAlmostEqual(ag_term.effective_comm_bytes,
                               expected_ag_raw * ring_factor,
                               places=3)
        self.assertAlmostEqual(rs_term.effective_comm_bytes,
                               expected_rs_raw * ring_factor,
                               places=3)
        # ReduceScatter in bf16 (2B) is exactly 2x the fp8 (1B) Activation AllGather.
        self.assertAlmostEqual(rs_term.time_ns,
                               2.0 * ag_term.time_ns,
                               places=6)
        self.assertGreater(gdn_pcp8.communication_time_ns, 0.0)
        self.assertAlmostEqual(
            gdn_pcp8.communication_time_ns,
            ag_term.time_ns + rs_term.time_ns,
            places=6,
        )

        # Compute/HBM scaling consistency under head-sharded PCP=8:
        # Per-rank FLOPs, weight read, resident weights, and recurrent state all scale by 1/PCP.
        self.assertAlmostEqual(gdn_pcp8.total_flops,
                               gdn_pcp1.total_flops / 8.0,
                               places=3)
        self.assertAlmostEqual(gdn_pcp8.weight_bytes,
                               gdn_pcp1.weight_bytes / 8.0,
                               places=3)
        self.assertAlmostEqual(gdn_pcp8.kv_cache_bytes,
                               gdn_pcp1.kv_cache_bytes / 8.0,
                               places=3)

        mem_pcp1 = {m.name: m.bytes_transferred for m in gdn_pcp1.memory_terms}
        mem_pcp8 = {m.name: m.bytes_transferred for m in gdn_pcp8.memory_terms}
        self.assertAlmostEqual(
            mem_pcp8["GDN Projection & Conv Weights Read"],
            mem_pcp1["GDN Projection & Conv Weights Read"] / 8.0,
            places=3,
        )
        self.assertAlmostEqual(
            mem_pcp8["GDN Recurrent State & Conv State Write to HBM"],
            mem_pcp1["GDN Recurrent State & Conv State Write to HBM"] / 8.0,
            places=3,
        )
        # Intermediate activations count full gathered [S, D] input read + partial [S, D] output
        # write plus head-sharded projections (proj_dim / (TP * PCP)) over full S.
        proj_dim = 2 * 16 * 128 + 3 * 64 * 128 + 2 * 64
        expected_act_pcp8 = 2.0 * 65536.0 * (4096.0 + proj_dim / 8.0) * 1.0
        self.assertAlmostEqual(
            mem_pcp8["GDN Per-Kernel Intermediate Activations Read/Write"],
            expected_act_pcp8,
            places=3,
        )

        # OpDescriptor rollup parity under PCP=8.
        self._assert_non_comm_op_parity(gdn_pcp8)

    def test_pcp_scales_with_batch_over_attn_dp(self) -> None:
        """PCP collective volumes and GDN activations scale linearly with (B / Attn_DP)."""
        res_dp = api_mod.evaluate_roofline_spec(
            _gdn_prefill_spec(
                pcp=4,
                tp=1,
                dp=1,
                attn_dp=2,
                batch_size=8,
                prompt_len=4096,
                use_fp8_gemm=True,
                hardware="v7x_8",
            ))
        gdn_dp = _find_gdn_output(res_dp)
        ag_term, rs_term = [ct for ct in gdn_dp.comm_terms if ct.axis == "PCP"]
        b_loc = 8.0 / 2.0  # B / Attn_DP = 4
        expected_ag_raw = b_loc * 4096.0 * 4096.0 * 1.0
        expected_rs_raw = b_loc * 4096.0 * 4096.0 * 2.0
        self.assertAlmostEqual(ag_term.raw_volume_bytes,
                               expected_ag_raw,
                               places=3)
        self.assertAlmostEqual(rs_term.raw_volume_bytes,
                               expected_rs_raw,
                               places=3)

        by_id = {op.op_id: op for op in gdn_dp.op_descriptors}
        self.assertEqual(by_id["attention/gdn::in_proj"].shape["m"],
                         int(b_loc * 4096))

    def test_pcp_bf16_and_fp32_never_narrow_reduce_scatter_dtype(self) -> None:
        """bf16 and fp32 activations keep symmetric AG/RS widths without narrowing."""
        res_bf16 = api_mod.evaluate_roofline_spec(
            _gdn_prefill_spec(pcp=4, tp=1, prompt_len=4096,
                              use_fp8_gemm=False))
        gdn_bf16 = _find_gdn_output(res_bf16)
        ag_bf16, rs_bf16 = [
            ct for ct in gdn_bf16.comm_terms if ct.axis == "PCP"
        ]
        self.assertEqual(ag_bf16.dtype, "bf16")
        self.assertEqual(rs_bf16.dtype, "bf16")
        self.assertAlmostEqual(ag_bf16.raw_volume_bytes,
                               rs_bf16.raw_volume_bytes,
                               places=3)

        # Direct fp32 context check: RS must preserve fp32 (4 bytes), never narrow to bf16.
        ctx_fp32 = types_mod.ComponentContext(
            regime="prefill",
            symbols={
                "B": 2,
                "Attn_DP": 1,
                "S": 2048,
                "S_q": 2048,
                "D": 4096,
                "TP": 1,
                "PCP": 4,
                "FSDP": 1,
                "H_k_lin": 16,
                "H_v_lin": 32,
                "D_k_lin": 128,
                "D_v_lin": 128,
                "K_conv": 4,
                "bytes_act": 4.0,
                "bytes_weight": 4.0,
                "bytes_weight_read": 4.0,
                "bytes_linear_state": 4.0,
                "Peak_MXU_BF16": 500.0,
                "Peak_VPU": 15.0,
                "Peak_VPU_FP32": 15.0,
                "BW_HBM": 3000.0,
                "BW_ICI": 100.0,
                "BW_D2D": 600.0,
                "ICI_AXES": 2.0,
                "ICI_DIRECTIONS_PER_AXIS": 2.0,
                "MXU_DIM": 128.0,
            },
            params={"pcp_comm_pipe": "BW_D2D"},
            conventions=conventions_mod.ModelingConventions(),
            act_dtype="fp32",
            weight_dtype="fp32",
            weight_read_dtype="fp32",
        )
        out_fp32 = gdn_mod.compute_prefill(ctx_fp32)
        ag_fp32, rs_fp32 = [
            ct for ct in out_fp32.comm_terms if ct.axis == "PCP"
        ]
        self.assertEqual(ag_fp32.dtype, "fp32")
        self.assertEqual(rs_fp32.dtype, "fp32")
        self.assertEqual(ag_fp32.pipe, "BW_D2D")
        self.assertEqual(rs_fp32.pipe, "BW_D2D")
        expected_fp32_raw = 2.0 * 2048.0 * 4096.0 * 4.0
        self.assertAlmostEqual(ag_fp32.raw_volume_bytes,
                               expected_fp32_raw,
                               places=3)
        self.assertAlmostEqual(rs_fp32.raw_volume_bytes,
                               expected_fp32_raw,
                               places=3)

    def test_chunked_prefill_scales_pcp_volume_with_s_q(self) -> None:
        """Under chunked prefill (S_q < S), PCP volume & FLOPs scale with S_q and state RW doubles."""
        res_chunk = api_mod.evaluate_roofline_spec(
            _gdn_prefill_spec(
                pcp=4,
                tp=1,
                prompt_len=32768,
                context_len=32768,
                chunk_tokens=4096,
                use_fp8_gemm=True,
            ))
        res_unchunked = api_mod.evaluate_roofline_spec(
            _gdn_prefill_spec(
                pcp=4,
                tp=1,
                prompt_len=4096,
                context_len=4096,
                use_fp8_gemm=True,
            ))
        gdn_chunk = _find_gdn_output(res_chunk)
        gdn_unchunked = _find_gdn_output(res_unchunked)
        ag_term, rs_term = [
            ct for ct in gdn_chunk.comm_terms if ct.axis == "PCP"
        ]
        self.assertAlmostEqual(ag_term.raw_volume_bytes,
                               4096.0 * 4096.0 * 1.0,
                               places=3)
        self.assertAlmostEqual(rs_term.raw_volume_bytes,
                               4096.0 * 4096.0 * 2.0,
                               places=3)

        # Compute FLOPs depend on active chunk size S_q (=4096), not total context S (=32768).
        self.assertAlmostEqual(gdn_chunk.total_flops,
                               gdn_unchunked.total_flops,
                               places=3)

        # Chunked prefill has kv_prefix > 0, triggering the 2x state read+write multiplier.
        mem_chunk = {
            m.name: m.bytes_transferred
            for m in gdn_chunk.memory_terms
        }
        mem_unchunked = {
            m.name: m.bytes_transferred
            for m in gdn_unchunked.memory_terms
        }
        self.assertAlmostEqual(
            mem_chunk["GDN Recurrent State & Conv State Write to HBM"],
            2.0 *
            mem_unchunked["GDN Recurrent State & Conv State Write to HBM"],
            places=3,
        )
        self.assertAlmostEqual(
            mem_chunk["GDN Recurrent State & Conv State Write to HBM"],
            2.0 * gdn_chunk.kv_cache_bytes,
            places=3,
        )

        # OpDescriptor rollup parity for chunked and unchunked prefill.
        self._assert_non_comm_op_parity(gdn_chunk)
        self._assert_non_comm_op_parity(gdn_unchunked)

    def test_decode_does_not_emit_pcp_collectives(self) -> None:
        """Both _gdn_cp_collectives and compute_decode ignore PCP > 1 in decode regime."""
        ctx_dec = types_mod.ComponentContext(
            regime="decode",
            symbols={
                "B": 8,
                "Attn_DP": 1,
                "S": 8192,
                "S_q": 1,
                "D": 4096,
                "TP": 1,
                "PCP": 8,
                "FSDP": 1,
                "H_k_lin": 16,
                "H_v_lin": 32,
                "D_k_lin": 128,
                "D_v_lin": 128,
                "K_conv": 4,
                "bytes_act": 2.0,
                "bytes_weight": 2.0,
                "bytes_weight_read": 2.0,
                "bytes_linear_state": 2.0,
                "Peak_MXU_BF16": 500.0,
                "Peak_VPU": 15.0,
                "Peak_VPU_FP32": 15.0,
                "BW_HBM": 3000.0,
                "BW_ICI": 100.0,
                "ICI_AXES": 2.0,
                "ICI_DIRECTIONS_PER_AXIS": 2.0,
                "MXU_DIM": 128.0,
            },
            params={},
            conventions=conventions_mod.ModelingConventions(),
        )
        # Direct guard check on _gdn_cp_collectives
        self.assertEqual(gdn_mod._gdn_cp_collectives(ctx_dec), [])

        out_dec = gdn_mod.compute_decode(ctx_dec)
        self.assertEqual([ct for ct in out_dec.comm_terms if ct.axis == "PCP"],
                         [])
        self.assertEqual(out_dec.communication_time_ns, 0.0)
        # OpDescriptors in decode must also clamp PCP=1 and match rollup FLOPs.
        self.assertAlmostEqual(
            sum(op.flops for op in out_dec.op_descriptors
                if op.unit != "collective" and op.role != "sub"),
            out_dec.total_flops,
            places=3,
        )

    def test_op_descriptors_and_fusion_graph_wiring_with_pcp_only_and_pcp_tp(
            self) -> None:
        """PCP-only and PCP+TP wire exact TensorRef sizes, scale by 1/(TP*PCP), and preserve F1 parity."""
        pcp = 4
        s_q = 8192
        d_dim = 4096
        b_act = 1.0  # fp8
        baseline_res = api_mod.evaluate_roofline_spec(
            _gdn_prefill_spec(
                pcp=1,
                tp=1,
                prompt_len=s_q,
                use_fp8_gemm=True,
                include_rmsnorm=True,
            ))
        gdn_base = _find_gdn_output(baseline_res)
        mem_base = {m.name: m.bytes_transferred for m in gdn_base.memory_terms}

        for tp in (1, 2):
            with self.subTest(tp=tp):
                local_bytes = (s_q / pcp) * d_dim * b_act
                gathered_bytes = s_q * d_dim * b_act

                spec = _gdn_prefill_spec(
                    pcp=pcp,
                    tp=tp,
                    prompt_len=s_q,
                    use_fp8_gemm=True,
                    include_rmsnorm=True,
                )
                run_res = api_mod.evaluate_roofline_spec(spec)
                gdn_out = _find_gdn_output(run_res)

                # Compute/HBM rollup scaling by 1 / (TP * PCP) and full OpDescriptor parity.
                scale = float(tp * pcp)
                mem_out = {
                    m.name: m.bytes_transferred
                    for m in gdn_out.memory_terms
                }
                self.assertAlmostEqual(gdn_out.total_flops,
                                       gdn_base.total_flops / scale,
                                       places=3)
                self.assertAlmostEqual(gdn_out.weight_bytes,
                                       gdn_base.weight_bytes / scale,
                                       places=3)
                self.assertAlmostEqual(gdn_out.kv_cache_bytes,
                                       gdn_base.kv_cache_bytes / scale,
                                       places=3)
                self.assertAlmostEqual(
                    mem_out["GDN Projection & Conv Weights Read"],
                    mem_base["GDN Projection & Conv Weights Read"] / scale,
                    places=3,
                )
                self.assertAlmostEqual(
                    mem_out["GDN Recurrent State & Conv State Write to HBM"],
                    mem_base["GDN Recurrent State & Conv State Write to HBM"] /
                    scale,
                    places=3,
                )
                self._assert_non_comm_op_parity(gdn_out)

                comm_ops = [
                    op for op in gdn_out.op_descriptors
                    if op.unit == "collective"
                ]
                self.assertEqual(len(comm_ops), 2 if tp == 1 else 3)
                for cop in comm_ops:
                    self.assertTrue(
                        cop.inputs,
                        f"Dangling collective op without inputs: {cop.operator}"
                    )
                    self.assertTrue(
                        cop.outputs,
                        f"Dangling collective op without outputs: {cop.operator}"
                    )

                by_id = {op.op_id: op for op in gdn_out.op_descriptors}
                in_proj = by_id["attention/gdn::in_proj"]
                state_rec = by_id["attention/gdn::state_recurrence"]
                out_proj = by_id["attention/gdn::out_proj"]
                pcp_ag = by_id["attention/gdn::gdn_pcp_activation_allgather"]
                pcp_rs = by_id["attention/gdn::gdn_pcp_output_reducescatter"]

                # Verify exact TensorRef names AND byte sizes across the AllGather boundary.
                self.assertEqual(pcp_ag.inputs[0].name, "attn_in_norm")
                self.assertAlmostEqual(pcp_ag.inputs[0].size_bytes,
                                       local_bytes,
                                       places=3)
                self.assertAlmostEqual(pcp_ag.outputs[0].size_bytes,
                                       gathered_bytes,
                                       places=3)
                self.assertEqual(in_proj.inputs[0].name,
                                 pcp_ag.outputs[0].name)
                self.assertAlmostEqual(in_proj.inputs[0].size_bytes,
                                       gathered_bytes,
                                       places=3)

                # Verify GDN MXU shapes reflect full gathered sequence & TP*PCP head sharding.
                self.assertEqual(in_proj.shape["m"], s_q)
                self.assertEqual(out_proj.shape["m"], s_q)
                self.assertEqual(state_rec.shape["m"], s_q)
                self.assertEqual(state_rec.shape["batch"], 64 // (tp * pcp))

                # Verify exact TensorRef names AND byte sizes across the ReduceScatter boundary.
                self.assertEqual(out_proj.outputs[0].name, "attn_out_partial")
                self.assertAlmostEqual(out_proj.outputs[0].size_bytes,
                                       gathered_bytes,
                                       places=3)
                self.assertFalse(out_proj.outputs[0].is_residual)
                self.assertEqual(pcp_rs.inputs[0].name, "attn_out_partial")
                self.assertAlmostEqual(pcp_rs.inputs[0].size_bytes,
                                       gathered_bytes,
                                       places=3)
                self.assertAlmostEqual(pcp_rs.outputs[0].size_bytes,
                                       local_bytes,
                                       places=3)

                if tp == 1:
                    self.assertEqual(pcp_rs.outputs[0].name, "attn_out")
                    self.assertTrue(pcp_rs.outputs[0].is_residual)
                else:
                    tp_ar = by_id["attention/gdn::gdn_output_tp_allreduce"]
                    self.assertEqual(tp_ar.inputs[0].name,
                                     pcp_rs.outputs[0].name)
                    self.assertAlmostEqual(tp_ar.inputs[0].size_bytes,
                                           local_bytes,
                                           places=3)
                    self.assertEqual(tp_ar.outputs[0].name, "attn_out")
                    self.assertAlmostEqual(tp_ar.outputs[0].size_bytes,
                                           local_bytes,
                                           places=3)
                    self.assertTrue(tp_ar.outputs[0].is_residual)

                    tp_terms = [
                        ct for ct in gdn_out.comm_terms
                        if ct.name == "GDN Output TP AllReduce"
                    ]
                    self.assertEqual(len(tp_terms), 1)
                    self.assertAlmostEqual(tp_terms[0].raw_volume_bytes,
                                           local_bytes,
                                           places=3)

                # End-to-end OpGraph (with rmsnorm) + fusion evaluation: singletons == unfused F1.
                og = api_mod.build_op_graph(spec)
                max_groups = api_mod.maximal_non_barrier_groups(og)
                fres = api_mod.evaluate_fusion_groups(og, max_groups)
                self.assertLessEqual(
                    fres.by_cell["prefill"]["custom_fused_total_ms"],
                    fres.by_cell["prefill"]["unfused_f1_total_ms"] + 1e-12,
                )
                singleton_res = api_mod.evaluate_fusion_groups(og, [])
                self.assertAlmostEqual(
                    singleton_res.by_cell["prefill"]["custom_fused_total_ms"],
                    singleton_res.by_cell["prefill"]["unfused_f1_total_ms"],
                    places=9,
                )

    def test_pcp_op_order_and_megakernel_boundary_bytes(self) -> None:
        """PCP AllGather precedes in_proj so megakernel preserves in_proj HBM boundary."""
        for tp in (1, 2):
            with self.subTest(tp=tp):
                spec = _gdn_prefill_spec(
                    pcp=4,
                    tp=tp,
                    batch_size=1,
                    prompt_len=2048,
                    use_fp8_gemm=True,
                    hardware="v7x_4",
                    include_rmsnorm=True,
                )
                tbl = op_table_mod.build_op_table(spec, fusion_mode="both")
                expected_order = [
                    "attention/gdn::gdn_pcp_activation_allgather",
                    "attention/gdn::in_proj",
                    "attention/gdn::short_conv1d",
                    "attention/gdn::state_recurrence",
                    "attention/gdn::out_proj",
                    "attention/gdn::gdn_pcp_output_reducescatter",
                ]
                if tp > 1:
                    expected_order.append(
                        "attention/gdn::gdn_output_tp_allreduce")

                unfused_order = [
                    r["op_id"] for r in tbl["rows"]
                    if r["op_id"].startswith("attention/gdn::")
                ]
                self.assertEqual(unfused_order, expected_order)

                mk_rows = {
                    r["op_id"]: r
                    for r in tbl["fusion_comparison"]["megakernel_rows"]
                    if r["op_id"].startswith("attention/gdn::")
                }
                self.assertEqual(list(mk_rows.keys()), expected_order)
                # 2048 tokens * 4096 dim * 1 byte (fp8) = 8.0 MiB boundary read/write.
                self.assertAlmostEqual(
                    mk_rows["attention/gdn::in_proj"]["act_mib"],
                    8.0,
                    places=6)
                self.assertAlmostEqual(
                    mk_rows["attention/gdn::state_recurrence"]["act_mib"],
                    0.0,
                    places=6)
                self.assertAlmostEqual(
                    mk_rows["attention/gdn::out_proj"]["act_mib"],
                    8.0,
                    places=6)

    def test_head_replication_clamp_when_tp_times_pcp_exceeds_heads(
            self) -> None:
        """Replicates K/Q or V heads to >=1 per rank when TP*PCP exceeds head count."""
        # Qwen3.5-397B head counts: H_k_lin=16, H_v_lin=64, D_k_lin=D_v_lin=128.
        # At TP=4, PCP=8 (TP*PCP=32), K/Q heads clamp to max(16/32, 1) = 1
        # while V heads remain 64/32 = 2; at TP=8, PCP=16 (TP*PCP=128), both clamp to 1.
        cases = [
            # (tp, pcp, hardware, expected_hk_loc, expected_hv_loc)
            (4, 4, "v7x_16", 1.0, 4.0),
            (4, 8, "v7x_32", 1.0, 2.0),
            (8, 16, "v7x_128", 1.0, 1.0),
        ]
        s_q = 4096
        d_dim = 4096
        dk = 128
        dv = 128
        k_conv = 4
        for tp, pcp, hw, exp_hk_loc, exp_hv_loc in cases:
            with self.subTest(tp=tp, pcp=pcp):
                spec = _gdn_prefill_spec(
                    pcp=pcp,
                    tp=tp,
                    batch_size=1,
                    prompt_len=s_q,
                    use_fp8_gemm=True,
                    hardware=hw,
                )
                run_res = api_mod.evaluate_roofline_spec(spec)
                gdn_out = _find_gdn_output(run_res)

                exp_in_cols = (2.0 * exp_hk_loc * dk + 2.0 * exp_hv_loc * dv +
                               2.0 * exp_hv_loc)
                exp_out_cols = exp_hv_loc * dv
                exp_proj_dim = exp_in_cols + exp_out_cols
                exp_conv_dim = 2.0 * exp_hk_loc * dk + exp_hv_loc * dv

                by_id = {op.op_id: op for op in gdn_out.op_descriptors}
                in_proj = by_id["attention/gdn::in_proj"]
                short_conv = by_id["attention/gdn::short_conv1d"]
                state_rec = by_id["attention/gdn::state_recurrence"]
                out_proj = by_id["attention/gdn::out_proj"]

                self.assertGreaterEqual(state_rec.shape["batch"], 1)
                self.assertEqual(state_rec.shape["batch"], int(exp_hv_loc))
                self.assertEqual(in_proj.shape["n"], int(exp_in_cols))
                self.assertEqual(out_proj.shape["k"], int(exp_out_cols))

                comp_by_name = {c.name: c.flops for c in gdn_out.compute_terms}
                mem_by_name = {
                    m.name: m.bytes_transferred
                    for m in gdn_out.memory_terms
                }

                exp_proj_flops = 2.0 * s_q * d_dim * exp_proj_dim
                exp_conv_flops = 2.0 * s_q * exp_conv_dim * k_conv
                exp_rec_flops = 4.0 * s_q * exp_hv_loc * dk * dv
                self.assertAlmostEqual(
                    comp_by_name[
                        "GDN Linear Projections (Q, K, V, Gate, Output)"],
                    exp_proj_flops,
                    places=3,
                )
                self.assertAlmostEqual(
                    comp_by_name["GDN Causal Depthwise Short Conv1D"],
                    exp_conv_flops,
                    places=3,
                )
                self.assertAlmostEqual(
                    comp_by_name[
                        "GDN Chunked Recurrent State Scan (Chunk Matmuls)"],
                    exp_rec_flops,
                    places=3,
                )
                self.assertAlmostEqual(
                    in_proj.flops + out_proj.flops,
                    exp_proj_flops,
                    places=3,
                )
                self.assertAlmostEqual(short_conv.flops,
                                       exp_conv_flops,
                                       places=3)
                self.assertAlmostEqual(state_rec.flops,
                                       exp_rec_flops,
                                       places=3)

                # Weight read, resident weights, state write, KV residency, and act RW.
                # fp8 preset uses bytes_weight=1, bytes_weight_read=1, bytes_act=1, bytes_linear_state=2.
                exp_w_bytes = d_dim * exp_proj_dim * 1.0
                exp_w_read = (d_dim * exp_proj_dim +
                              exp_conv_dim * k_conv) * 1.0
                exp_state_bytes = (exp_hv_loc * dk * dv + exp_conv_dim *
                                   (k_conv - 1)) * 2.0
                exp_act_bytes = 2.0 * s_q * (d_dim + exp_proj_dim) * 1.0

                self.assertAlmostEqual(gdn_out.weight_bytes,
                                       exp_w_bytes,
                                       places=3)
                self.assertAlmostEqual(
                    mem_by_name["GDN Projection & Conv Weights Read"],
                    exp_w_read,
                    places=3,
                )
                self.assertAlmostEqual(gdn_out.kv_cache_bytes,
                                       exp_state_bytes,
                                       places=3)
                self.assertAlmostEqual(
                    mem_by_name[
                        "GDN Recurrent State & Conv State Write to HBM"],
                    exp_state_bytes,
                    places=3,
                )
                self.assertAlmostEqual(
                    mem_by_name[
                        "GDN Per-Kernel Intermediate Activations Read/Write"],
                    exp_act_bytes,
                    places=3,
                )

                # Exact 0.000 parity between compute_prefill terms and OpDescriptors.
                self._assert_non_comm_op_parity(gdn_out)

    def test_non_chunked_prefill_with_pcp_replication_and_kconv_zero(
            self) -> None:
        """Non-chunked prefill under PCP>1, head replication (TP*PCP>H_k), and K_conv=0 preserves exact parity."""
        # Case 1: PCP=4, TP=1, H_k_lin=16, H_v_lin=64, K_conv=4, gdn_non_chunked_prefill=True
        spec_nc = _gdn_prefill_spec(pcp=4,
                                    tp=1,
                                    batch_size=2,
                                    prompt_len=4096,
                                    use_fp8_gemm=False)
        spec_nc["backend_options"]["analytic_roofline"]["conventions"][
            "gdn_non_chunked_prefill"] = True
        gdn_nc = _find_gdn_output(api_mod.evaluate_roofline_spec(spec_nc))

        b_loc = 2.0
        s_q = 4096.0
        t_gdn = b_loc * s_q  # 8192 tokens gathered over PCP
        hk_loc = 16.0 / 4.0  # 4.0
        hv_loc = 64.0 / 4.0  # 16.0
        dk, dv = 128.0, 128.0
        exp_rec_mxu_flops = 6.0 * t_gdn * hv_loc * dk * dv
        exp_rec_vpu_flops = t_gdn * (2.0 * hv_loc * dk * dv + 2.0 * hv_loc * dv
                                     + 6.0 * hk_loc * dk + hv_loc)

        comp_by_name = {c.name: c.flops for c in gdn_nc.compute_terms}
        mxu_term_name = (
            "GDN Core Recurrent Kernel MXU (MM1: k@S, MM2: k@delta^T, MM3: q@S)"
        )
        vpu_term_name = (
            "GDN Core Recurrent Kernel VPU (Decay, Add, Delta, Beta, L2 Norm)")
        self.assertAlmostEqual(comp_by_name[mxu_term_name],
                               exp_rec_mxu_flops,
                               places=3)
        self.assertAlmostEqual(comp_by_name[vpu_term_name],
                               exp_rec_vpu_flops,
                               places=3)

        sub_ops = [op for op in gdn_nc.op_descriptors if op.role == "sub"]
        self.assertEqual(len(sub_ops), 2)
        self.assertAlmostEqual(sub_ops[0].flops, exp_rec_mxu_flops, places=3)
        self.assertAlmostEqual(sub_ops[1].flops, exp_rec_vpu_flops, places=3)
        self._assert_non_comm_op_parity(gdn_nc)

        # Case 2: TP=4, PCP=8 (head_sharding=32 > H_k_lin=16 -> hk_loc=1, hv_loc=2) + K_conv=0 clamp
        spec_rep = _gdn_prefill_spec(pcp=8,
                                     tp=4,
                                     batch_size=1,
                                     prompt_len=2048,
                                     use_fp8_gemm=False)
        spec_rep["model_overrides"]["K_conv"] = 0
        spec_rep["backend_options"]["analytic_roofline"]["conventions"][
            "gdn_non_chunked_prefill"] = True
        gdn_rep = _find_gdn_output(api_mod.evaluate_roofline_spec(spec_rep))

        t_rep = 2048.0
        exp_rep_mxu = 6.0 * t_rep * 2.0 * dk * dv
        exp_rep_vpu = t_rep * (2.0 * 2.0 * dk * dv + 2.0 * 2.0 * dv +
                               6.0 * 1.0 * dk + 2.0)
        comp_rep = {c.name: c.flops for c in gdn_rep.compute_terms}
        self.assertAlmostEqual(comp_rep[mxu_term_name], exp_rep_mxu, places=3)
        self.assertAlmostEqual(comp_rep[vpu_term_name], exp_rep_vpu, places=3)
        # K_conv=0 must clamp max(0, K_conv - 1) == 0 so kv_cache_bytes stays positive (no conv subtraction)
        self.assertAlmostEqual(gdn_rep.kv_cache_bytes,
                               2.0 * dk * dv * 2.0,
                               places=3)
        self._assert_non_comm_op_parity(gdn_rep)

    def test_decode_head_replication_clamp_and_op_parity(self) -> None:
        """Decode clamps per-rank heads to max(H / TP, 1) when TP > H_k_lin and preserves op parity."""
        ctx_dec = types_mod.ComponentContext(
            regime="decode",
            symbols={
                "B": 4,
                "Attn_DP": 1,
                "S": 1024,
                "S_q": 1,
                "D": 4096,
                "TP": 32,
                "PCP": 4,
                "FSDP": 1,
                "H_k_lin": 16,
                "H_v_lin": 64,
                "D_k_lin": 128,
                "D_v_lin": 128,
                "K_conv": 4,
                "bytes_act": 2.0,
                "bytes_weight": 2.0,
                "bytes_weight_read": 2.0,
                "bytes_linear_state": 2.0,
                "Peak_MXU_BF16": 500.0,
                "Peak_VPU_BF16": 30.0,
                "Peak_VPU": 15.0,
                "BW_HBM": 3000.0,
                "BW_ICI": 100.0,
                "ICI_AXES": 2.0,
                "ICI_DIRECTIONS_PER_AXIS": 2.0,
                "MXU_DIM": 128.0,
            },
            params={},
            conventions=conventions_mod.ModelingConventions(),
        )
        out_dec = gdn_mod.compute_decode(ctx_dec)
        # hk_loc = max(16 / 32, 1) = 1.0, hv_loc = max(64 / 32, 1) = 2.0
        hk_loc, hv_loc = 1.0, 2.0
        dk, dv, d_dim, k_conv = 128.0, 128.0, 4096.0, 4.0
        local_proj_dim = 2.0 * hk_loc * dk + 3.0 * hv_loc * dv + 2.0 * hv_loc
        local_conv_dim = 2.0 * hk_loc * dk + hv_loc * dv
        exp_proj_flops = 2.0 * 4.0 * 1.0 * d_dim * local_proj_dim
        exp_weight_bytes = d_dim * local_proj_dim * 2.0
        exp_kv_bytes = 4.0 * (hv_loc * dk * dv + local_conv_dim *
                              (k_conv - 1.0)) * 2.0

        comp_by_name = {c.name: c.flops for c in out_dec.compute_terms}
        self.assertAlmostEqual(
            comp_by_name["GDN Linear Projections (S_q = 1)"],
            exp_proj_flops,
            places=3,
        )
        self.assertAlmostEqual(out_dec.weight_bytes,
                               exp_weight_bytes,
                               places=3)
        self.assertAlmostEqual(out_dec.kv_cache_bytes, exp_kv_bytes, places=3)

        sub_mxu = [
            op for op in out_dec.op_descriptors
            if op.role == "sub" and op.unit == "mxu"
        ][0]
        self.assertEqual(sub_mxu.shape["batch"], 2)
        non_comm_top = [
            op for op in out_dec.op_descriptors
            if op.unit != "collective" and op.role != "sub"
        ]
        self.assertAlmostEqual(
            sum(op.flops for op in non_comm_top),
            out_dec.total_flops,
            places=3,
        )
        self.assertAlmostEqual(
            sum(op.weight_resident_bytes for op in non_comm_top),
            out_dec.weight_bytes,
            places=3,
        )
        self.assertAlmostEqual(
            sum(op.kv_resident_bytes for op in non_comm_top),
            out_dec.kv_cache_bytes,
            places=3,
        )


if __name__ == "__main__":
    unittest.main()
