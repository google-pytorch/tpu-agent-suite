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
"""Tests verifying that analytic_roofline recognizes and responds to all modeling_conventions."""

from __future__ import annotations

import copy
import math
import unittest
from typing import Any

from package.tests.tpu_train_roofline import RooflineImportGuard, fixtures

_IMPORT_GUARD = RooflineImportGuard()
evaluate_roofline: Any = None
resolve_input_spec: Any = None
invoke_component: Any = None


def setUpModule() -> None:
    global evaluate_roofline, resolve_input_spec, invoke_component
    (api_mod, resolver_mod,
     registry_mod) = _IMPORT_GUARD.enter("api", "core.resolver",
                                         "core.registry")
    evaluate_roofline = api_mod.evaluate_roofline
    resolve_input_spec = resolver_mod.resolve_input_spec
    invoke_component = registry_mod.invoke_component


def tearDownModule() -> None:
    _IMPORT_GUARD.exit()


def _make_spec(
    arch: str,
    *,
    regime: str,
    hardware_preset: str = "tpu_v7x",
    parameters: dict[str, Any] | None = None,
    hardware_overrides: dict[str, Any] | None = None,
    modeling_conventions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base_params, base_comps = fixtures.get_arch_fixture(arch)
    merged_params = dict(base_params)
    if parameters:
        merged_params.update(parameters)
    spec: dict[str, Any] = {
        "regime": regime,
        "hardware_preset": hardware_preset,
        "parameters": merged_params,
        "components": copy.deepcopy(base_comps),
    }
    if hardware_overrides is not None:
        spec["hardware_overrides"] = dict(hardware_overrides)
    if modeling_conventions is not None:
        spec["modeling_conventions"] = copy.deepcopy(modeling_conventions)
    return spec


class ConventionsTest(unittest.TestCase):
    """Verifies analytic_roofline engine modeling conventions across regimes."""

    def _assert_close(
        self,
        actual: float,
        expected: float,
        *,
        rel_tol: float = 1e-6,
        abs_tol: float = 1e-12,
    ) -> None:
        self.assertTrue(
            math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol),
            f"Expected {actual} to be close to {expected} (rel_tol={rel_tol})",
        )

    def test_step_scope_and_include_lm_head(self) -> None:
        """Verifies step_scope, include_lm_head, and count_norm_ops filtering."""
        full = evaluate_roofline(
            _make_spec(
                "dense_70b",
                regime="prefill",
                parameters={
                    "B": 1,
                    "S": 1024,
                    "TP": 8
                },
                modeling_conventions={
                    "step_scope": {
                        "value": "full",
                        "rationale": "Full step"
                    },
                    "include_lm_head": True,
                    "count_norm_ops": True,
                },
            ))
        body_only = evaluate_roofline(
            _make_spec(
                "dense_70b",
                regime="prefill",
                parameters={
                    "B": 1,
                    "S": 1024,
                    "TP": 8
                },
                modeling_conventions={
                    "step_scope": "matmul_attention_collectives",
                    "include_lm_head": False,
                    "count_norm_ops": False,
                },
            ))
        self.assertGreater(full["summary"]["total_flops"],
                           body_only["summary"]["total_flops"])

    def test_vmem_fusion_and_comm_overlap_conventions(self) -> None:
        """Verifies SwiGLU/MoE VMEM fusion and MLA weight absorption conventions."""
        unfused = evaluate_roofline(
            _make_spec(
                "deepseek_v3",
                regime="decode",
                parameters={
                    "B": 64,
                    "S_q": 1,
                    "S": 4096,
                    "TP": 8,
                    "EP": 8
                },
                modeling_conventions={
                    "swiglu_fused_in_vmem": False,
                    "moe_permute_fused_in_vmem": False,
                    "shared_experts_in_step": True,
                    "mla_weight_absorption": False,
                },
            ))
        fused = evaluate_roofline(
            _make_spec(
                "deepseek_v3",
                regime="decode",
                parameters={
                    "B": 64,
                    "S_q": 1,
                    "S": 4096,
                    "TP": 8,
                    "EP": 8
                },
                modeling_conventions={
                    "swiglu_fused_in_vmem": True,
                    "moe_permute_fused_in_vmem": True,
                    "shared_experts_in_step": False,
                    "mla_weight_absorption": True,
                },
            ))
        self.assertGreater(
            unfused["summary"]["total_hbm_bytes"],
            fused["summary"]["total_hbm_bytes"],
        )
        self.assertNotEqual(unfused["summary"]["total_flops"],
                            fused["summary"]["total_flops"])

    def test_training_fsdp_and_flash_bwd_conventions(self) -> None:
        """Verifies training FSDP weight gather, FlashAttention bwd, and remat."""
        train_min = evaluate_roofline(
            _make_spec(
                "dense_70b",
                regime="training",
                parameters={
                    "B": 16,
                    "S": 4096,
                    "TP": 8,
                    "FSDP": 16
                },
                modeling_conventions={
                    "fsdp_weight_gather": "forward_gather_only",
                    "flash_attention_bwd_matmuls": 4,
                    "recompute": {
                        "policy": "none"
                    },
                    "comm_compute_overlap": "per_module",
                },
            ))
        train_full = evaluate_roofline(
            _make_spec(
                "dense_70b",
                regime="training",
                parameters={
                    "B": 16,
                    "S": 4096,
                    "TP": 8,
                    "FSDP": 16
                },
                modeling_conventions={
                    "fsdp_weight_gather": "regather_for_recompute",
                    "flash_attention_bwd_matmuls": 5,
                    "recompute": {
                        "policy": "full"
                    },
                    "recompute_ffn_down_projection": True,
                    "recompute_lm_head": True,
                    "comm_compute_overlap": "none",
                },
            ))
        self.assertGreater(
            train_full["summary"]["total_flops"],
            train_min["summary"]["total_flops"],
        )
        self.assertGreater(
            train_full["summary"]["total_comm_bytes"],
            train_min["summary"]["total_comm_bytes"],
        )
        self.assertTrue(
            any(m["id"] == "serialized_fsdp_comm"
                for m in train_full["modules"]))
        budget = train_full["hbm_budget"]
        self.assertGreater(budget["weights_only_gb"], 0.0)
        self.assertGreater(budget["gradients_gb"], 0.0)
        self.assertGreater(budget["optimizer_states_gb"],
                           budget["weights_only_gb"])

    def test_hierarchical_ep_d2d_and_dcn_dp_collectives(self) -> None:
        """Verifies hierarchical 2-stage EP D2D+ICI and cross-slice DCN DP comms."""
        ep_hier = evaluate_roofline(
            _make_spec(
                "qwen3_5_397b",
                regime="decode",
                hardware_overrides={
                    "ICI_AXES": 2.0,
                    "ICI_DIRECTIONS_PER_AXIS": 1.0,
                    "ICI_LINK_SHARING": 2.0,
                },
                parameters={
                    "B": 512,
                    "S_q": 1,
                    "S": 1024,
                    "TP": 1,
                    "EP": 8,
                    "Attn_DP": 8,
                    "weight_dtype": "fp8",
                    "kv_dtype": "fp8",
                    "use_fp8_gemm": True,
                    "ep_dispatch_dtype": "fp8",
                    "ep_combine_dtype": "bf16",
                },
                modeling_conventions={
                    "efficiency_derates": "none",
                    "pricing_model": "first_principles_roofline",
                    "ep_dispatch_collective": "all_gather",
                    "linear_attention_state_dtype": "bf16",
                },
            ))
        self._assert_close(ep_hier["summary"]["total_comm_time_ms"],
                           1.7301504,
                           rel_tol=1e-4)
        self._assert_close(ep_hier["hbm_budget"]["kv_cache_gb"],
                           6.7602539,
                           rel_tol=1e-5)

        dp_dcn = evaluate_roofline(
            _make_spec(
                "dense_70b",
                regime="training",
                parameters={
                    "B": 2048,
                    "S": 4096,
                    "TP": 1,
                    "FSDP": 64,
                    "DP": 128,
                    "dp_comm_pipe": "BW_DCN",
                },
                modeling_conventions={
                    "efficiency_derates": "none",
                    "pricing_model": "first_principles_roofline",
                    "comm_compute_overlap": "none",
                },
            ))
        ser_mods = [
            m for m in dp_dcn["modules"] if m["id"] == "serialized_fsdp_comm"
        ]
        self.assertEqual(len(ser_mods), 1)
        self.assertGreater(ser_mods[0]["communication_time_ns"] / 1e6, 200.0)

    def test_mxu_padding_and_kv_head_dim_sharding(self) -> None:
        """Verifies MXU contraction padding and KV head-dimension sharding."""
        decode_params = {
            "B": 64,
            "S_q": 1,
            "S": 4096,
            "TP": 1,
            "EP": 8,
            "Attn_DP": 8,
        }
        unpadded = evaluate_roofline(
            _make_spec(
                "deepseek_v3",
                regime="decode",
                parameters=decode_params,
                modeling_conventions={
                    "efficiency_derates": "none",
                    "mxu_contraction_padding": False,
                },
            ))
        padded = evaluate_roofline(
            _make_spec(
                "deepseek_v3",
                regime="decode",
                parameters=decode_params,
                modeling_conventions={
                    "efficiency_derates": "none",
                    "mxu_contraction_padding": True,
                },
            ))
        self.assertGreater(padded["summary"]["total_flops"],
                           unpadded["summary"]["total_flops"])

        kv_sharded = evaluate_roofline(
            _make_spec(
                "gemma4_26b",
                regime="decode",
                hardware_preset="tpu_v6e",
                parameters={
                    "B": 64,
                    "S_q": 1,
                    "S": 1152,
                    "TP": 8
                },
                modeling_conventions={
                    "efficiency_derates": "none",
                    "pricing_model": "roofline_with_link_latency",
                    "kv_head_dim_sharded_over_tp": True,
                    "tp_logits_all_gather": True,
                },
            ))
        global_attn = next(m for m in kv_sharded["modules"]
                           if m["id"] == "global_gqa_attn")
        self.assertTrue(
            any("KV Head-Dim TP AllGather" in t["name"]
                for t in global_attn["comm_terms"]))

    def test_ep_comm_compute_overlap_decode(self) -> None:
        """Verifies EP communication overlap modes in decode."""
        decode_params = {
            "B": 64,
            "S_q": 1,
            "S": 4096,
            "TP": 1,
            "EP": 8,
            "Attn_DP": 8,
        }
        res_serial = evaluate_roofline(
            _make_spec(
                "deepseek_v3",
                regime="decode",
                parameters=decode_params,
                modeling_conventions={
                    "efficiency_derates": "none",
                    "ep_comm_compute_overlap": "serial",
                },
            ))
        res_overlapped = evaluate_roofline(
            _make_spec(
                "deepseek_v3",
                regime="decode",
                parameters=decode_params,
                modeling_conventions={
                    "efficiency_derates": "none",
                    "ep_comm_compute_overlap": "overlapped",
                },
            ))
        res_auto_1 = evaluate_roofline(
            _make_spec(
                "deepseek_v3",
                regime="decode",
                parameters=decode_params,
                modeling_conventions={
                    "efficiency_derates": "none",
                    "ep_comm_compute_overlap": "auto",
                    "ping_pong_microbatches": 1,
                },
            ))
        res_auto_2 = evaluate_roofline(
            _make_spec(
                "deepseek_v3",
                regime="decode",
                parameters=decode_params,
                modeling_conventions={
                    "efficiency_derates": "none",
                    "ep_comm_compute_overlap": "auto",
                    "ping_pong_microbatches": 2,
                },
            ))
        self.assertGreater(
            res_serial["summary"]["total_step_time_ms"],
            res_overlapped["summary"]["total_step_time_ms"],
        )
        self._assert_close(
            res_auto_1["summary"]["total_step_time_ms"],
            res_serial["summary"]["total_step_time_ms"],
        )
        self._assert_close(
            res_auto_2["summary"]["total_step_time_ms"],
            res_overlapped["summary"]["total_step_time_ms"],
        )

    def test_per_pass_module_comm_overlap_training(self) -> None:
        """Verifies per_pass_module overlap mode in MoE FSDP training."""
        train_params = {
            "B": 16,
            "S": 4096,
            "TP": 1,
            "EP": 8,
            "FSDP": 8,
            "DP": 8,
        }
        res_per_pass = evaluate_roofline(
            _make_spec(
                "deepseek_v3",
                regime="training",
                parameters=train_params,
                modeling_conventions={
                    "efficiency_derates": "none",
                    "fsdp_weight_gather": "forward_gather_only",
                    "comm_compute_overlap": "per_pass_module",
                },
            ))
        res_default = evaluate_roofline(
            _make_spec(
                "deepseek_v3",
                regime="training",
                parameters=train_params,
                modeling_conventions={
                    "efficiency_derates": "none",
                    "fsdp_weight_gather": "forward_gather_only",
                    "comm_compute_overlap": "default",
                },
            ))
        self.assertGreater(
            res_per_pass["summary"]["total_step_time_ms"],
            res_default["summary"]["total_step_time_ms"],
        )

    def test_moe_gmm_tile_m(self) -> None:
        """Verifies MoE grouped-GEMM M-dimension tiling convention."""
        params_mult = {
            "B": 512,
            "S_q": 1,
            "S": 1024,
            "TP": 1,
            "EP": 8,
            "Attn_DP": 8,
            "K": 10,
        }
        flops_none_mult = evaluate_roofline(
            _make_spec(
                "deepseek_v3",
                regime="decode",
                parameters=params_mult,
                modeling_conventions={"moe_gmm_tile_m": None},
            ))["summary"]["total_flops"]

        flops_tiled_mult = evaluate_roofline(
            _make_spec(
                "deepseek_v3",
                regime="decode",
                parameters=params_mult,
                modeling_conventions={"moe_gmm_tile_m": 128},
            ))["summary"]["total_flops"]

        self._assert_close(flops_tiled_mult, flops_none_mult)

        params_pad = {
            "B": 32,
            "S_q": 1,
            "S": 1024,
            "TP": 1,
            "EP": 8,
            "Attn_DP": 8,
            "K": 8,
        }
        flops_none_pad = evaluate_roofline(
            _make_spec(
                "deepseek_v3",
                regime="decode",
                parameters=params_pad,
                modeling_conventions={"moe_gmm_tile_m": None},
            ))["summary"]["total_flops"]

        flops_tiled_pad = evaluate_roofline(
            _make_spec(
                "deepseek_v3",
                regime="decode",
                parameters=params_pad,
                modeling_conventions={"moe_gmm_tile_m": 128},
            ))["summary"]["total_flops"]

        self.assertGreater(flops_tiled_pad, flops_none_pad)

    def test_activation_hbm_granularity(self) -> None:
        """Verifies per_gemm_launch unfused activation round-trips."""
        fused = evaluate_roofline(
            _make_spec(
                "dense_70b",
                regime="prefill",
                parameters={
                    "B": 1,
                    "S": 1024,
                    "TP": 8
                },
                modeling_conventions={
                    "activation_hbm_granularity": "component_fused",
                },
            ))
        unfused = evaluate_roofline(
            _make_spec(
                "dense_70b",
                regime="prefill",
                parameters={
                    "B": 1,
                    "S": 1024,
                    "TP": 8
                },
                modeling_conventions={
                    "activation_hbm_granularity": "per_gemm_launch",
                },
            ))
        self.assertGreater(
            unfused["summary"]["total_hbm_bytes"],
            fused["summary"]["total_hbm_bytes"],
        )
        self._assert_close(
            unfused["summary"]["megakernel"]["unavoidable_memory"]
            ["step_time_ms"],
            fused["summary"]["megakernel"]["unavoidable_memory"]
            ["step_time_ms"],
        )

    def test_hbm_budget_transients_and_kv_page_block_tokens(self) -> None:
        """Verifies decode/training transient buffers and paged KV block metadata."""
        dec = evaluate_roofline(
            _make_spec(
                "deepseek_v3",
                regime="decode",
                parameters={
                    "B": 64,
                    "S_q": 1,
                    "S": 4096,
                    "TP": 1,
                    "EP": 8,
                    "Attn_DP": 8,
                },
            ))
        self.assertGreater(dec["hbm_budget"]["activations_peak_gb"], 0.0)
        self.assertGreater(dec["hbm_budget"]["transient_buffers_gb"], 0.0)

        train_buf0 = evaluate_roofline(
            _make_spec(
                "dense_70b",
                regime="training",
                parameters={
                    "B": 16,
                    "S": 4096,
                    "TP": 8,
                    "FSDP": 16
                },
                modeling_conventions={"fsdp_prefetch_buffers": 0},
            ))
        train_buf1 = evaluate_roofline(
            _make_spec(
                "dense_70b",
                regime="training",
                parameters={
                    "B": 16,
                    "S": 4096,
                    "TP": 8,
                    "FSDP": 16
                },
                modeling_conventions={"fsdp_prefetch_buffers": 1},
            ))
        self.assertGreater(
            train_buf1["hbm_budget"]["weights_only_gb"],
            train_buf0["hbm_budget"]["weights_only_gb"],
        )
        self.assertGreater(
            train_buf1["hbm_budget"]["model_weights_gb"],
            train_buf0["hbm_budget"]["model_weights_gb"],
        )
        self._assert_close(
            train_buf1["hbm_budget"]["gradients_gb"],
            train_buf0["hbm_budget"]["gradients_gb"],
        )
        self._assert_close(
            train_buf1["hbm_budget"]["optimizer_states_gb"],
            train_buf0["hbm_budget"]["optimizer_states_gb"],
        )
        self.assertGreater(train_buf1["hbm_budget"]["transient_buffers_gb"],
                           0.0)

        res_paged = evaluate_roofline(
            _make_spec(
                "dense_70b",
                regime="decode",
                parameters={
                    "B": 64,
                    "S_q": 1,
                    "S": 4096,
                    "TP": 8
                },
                modeling_conventions={"kv_page_block_tokens": 256},
            ))
        res_unpaged = evaluate_roofline(
            _make_spec(
                "dense_70b",
                regime="decode",
                parameters={
                    "B": 64,
                    "S_q": 1,
                    "S": 4096,
                    "TP": 8
                },
                modeling_conventions={"kv_page_block_tokens": None},
            ))
        self.assertGreater(
            res_paged["summary"]["total_hbm_bytes"],
            res_unpaged["summary"]["total_hbm_bytes"],
        )
        attn_mod = next(m for m in res_paged["modules"]
                        if "attention" in m["component_id"])
        self.assertTrue(
            any(t["name"] == "Paged KV Block-Table Metadata Read"
                for t in attn_mod["memory_terms"]))

    def test_validation_d2d_guard_mla_no_q_lora_rmsnorm_tp_and_gqa_noncausal(
            self) -> None:
        """Regression tests for convention validation, single-core D2D, MLA D_cq=0, RMSNorm TP, and GQA non-causal KV."""
        # Unknown convention key and invalid enum value must raise ValueError
        for bad_conv in (
            {
                "step_scop": "full"
            },
            {
                "comm_compute_overlap": "serial"
            },
        ):
            with self.subTest(bad_conv=bad_conv):
                with self.assertRaises(ValueError):
                    evaluate_roofline(
                        _make_spec(
                            "dense_70b",
                            regime="decode",
                            parameters={
                                "B": 4,
                                "S_q": 1,
                                "S": 1024,
                                "TP": 8
                            },
                            modeling_conventions=bad_conv,
                        ))

        # fsdp_core_to_core_phase=True on single-core preset (v6e, no BW_D2D) must not KeyError
        res_v6e_d2d = evaluate_roofline(
            _make_spec(
                "dense_70b",
                regime="training",
                hardware_preset="tpu_v6e",
                parameters={
                    "B": 16,
                    "S": 2048,
                    "TP": 1,
                    "FSDP": 8
                },
                modeling_conventions={"fsdp_core_to_core_phase": True},
            ))
        self.assertGreater(res_v6e_d2d["summary"]["total_step_time_ms"], 0.0)

        # MLA with D_cq=0 (no Q LoRA) must still price Q projection FLOPs & weights
        for regime in ("prefill", "decode", "training"):
            with self.subTest(mla_no_q_lora_regime=regime):
                res_mla = evaluate_roofline({
                    "regime":
                    regime,
                    "hardware_preset":
                    "tpu_v7x",
                    "parameters": {
                        "B": 4,
                        "S": 1024,
                        "S_q": 1 if regime == "decode" else 1024,
                        "L": 1,
                        "D": 4096,
                        "H_q": 32,
                        "D_cq": 0,
                        "D_c": 512,
                        "D_nope": 128,
                        "D_rope": 64,
                        "D_v": 128,
                        "TP": 4,
                        "FSDP": 1,
                        "DP": 1,
                    },
                    "components": [{
                        "id": "mla",
                        "component": "attention/mla",
                        "layer_count": "1",
                    }],
                })
                mla_mod = res_mla["modules"][0]
                self.assertTrue(
                    any("Query" in t["name"] or "Q Projections" in t["name"]
                        for t in mla_mod["compute_terms"]))
                q_term = next(
                    t for t in mla_mod["compute_terms"]
                    if "Query" in t["name"] or "Q Projections" in t["name"])
                self.assertGreater(q_term["value"], 0.0)

        # RMSNorm must not divide by TP when tp_activation_sharding == "replicated",
        # and op descriptors must use Peak_VPU_FP32.
        norm_rep = evaluate_roofline({
            "regime":
            "prefill",
            "hardware_preset":
            "tpu_v7x",
            "parameters": {
                "B": 2,
                "S": 512,
                "S_q": 512,
                "L": 1,
                "D": 4096,
                "TP": 8,
            },
            "components": [{
                "id": "norm",
                "component": "norm/rmsnorm",
                "layer_count": "1",
            }],
            "modeling_conventions": {
                "tp_activation_sharding": "replicated"
            },
        })
        norm_sp = evaluate_roofline({
            "regime":
            "prefill",
            "hardware_preset":
            "tpu_v7x",
            "parameters": {
                "B": 2,
                "S": 512,
                "S_q": 512,
                "L": 1,
                "D": 4096,
                "TP": 8,
            },
            "components": [{
                "id": "norm",
                "component": "norm/rmsnorm",
                "layer_count": "1",
            }],
            "modeling_conventions": {
                "tp_activation_sharding": "sequence_parallel"
            },
        })
        self._assert_close(
            norm_rep["summary"]["total_flops"] /
            norm_sp["summary"]["total_flops"],
            8.0,
        )
        norm_wl = resolve_input_spec({
            "regime":
            "prefill",
            "hardware_preset":
            "tpu_v7x",
            "parameters": {
                "B": 2,
                "S": 512,
                "S_q": 512,
                "L": 1,
                "D": 4096,
                "TP": 8,
            },
            "components": [{
                "id": "norm",
                "component": "norm/rmsnorm",
                "layer_count": "1",
            }],
            "modeling_conventions": {
                "tp_activation_sharding": "replicated"
            },
        })
        norm_comp_cfg, norm_ctx = norm_wl.component_contexts[0]
        norm_out = invoke_component(norm_comp_cfg["component"], norm_ctx)
        self.assertTrue(norm_out.op_descriptors)
        self.assertTrue(
            all(op.compute_pipe == "Peak_VPU_FP32"
                for op in norm_out.op_descriptors))

        # GQA non-causal prefill with S_q < S and kv_prefix=0 must include KV read in op_descriptors
        gqa_wl = resolve_input_spec({
            "regime":
            "prefill",
            "hardware_preset":
            "tpu_v7x",
            "parameters": {
                "B": 1,
                "S": 2048,
                "S_q": 512,
                "kv_prefix": 0,
                "L": 1,
                "D": 4096,
                "H_q": 32,
                "H_kv": 8,
                "D_h": 128,
                "TP": 1,
            },
            "components": [{
                "id": "gqa",
                "component": "attention/gqa",
                "layer_count": "1",
            }],
            "modeling_conventions": {
                "causal_attention": False
            },
        })
        gqa_comp_cfg, gqa_ctx = gqa_wl.component_contexts[0]
        gqa_out = invoke_component(gqa_comp_cfg["component"], gqa_ctx)
        kv_read_total = sum(op.kv_read_bytes for op in gqa_out.op_descriptors)
        self.assertGreater(kv_read_total, 0.0)


if __name__ == "__main__":
    unittest.main()
