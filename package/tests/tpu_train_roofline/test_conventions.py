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
import dataclasses
import math
import unittest
from typing import Any

from package.tests.tpu_train_roofline import RooflineImportGuard, fixtures

_IMPORT_GUARD = RooflineImportGuard()
api_mod: Any = None
cli_mod: Any = None
conventions_mod: Any = None
efficiency_mod: Any = None
sched_mod: Any = None
evaluate_roofline: Any = None
evaluate_to_roofline_ir: Any = None
resolve_input_spec: Any = None
invoke_component: Any = None
evaluate_comm_term: Any = None
parse_modeling_conventions: Any = None
CommTerm: Any = None


def setUpModule() -> None:
    global api_mod, cli_mod, conventions_mod, efficiency_mod, sched_mod
    global evaluate_roofline, evaluate_to_roofline_ir
    global resolve_input_spec, invoke_component
    global evaluate_comm_term, parse_modeling_conventions, CommTerm
    (api_mod, cli_mod, conventions_mod, efficiency_mod, resolver_mod,
     registry_mod, collective_mod, types_mod, sched_mod) = _IMPORT_GUARD.enter(
         "api", "cli", "core.conventions", "core.efficiency", "core.resolver",
         "core.registry", "core.collective", "core.types", "serving_scheduler")
    evaluate_roofline = api_mod.evaluate_roofline
    evaluate_to_roofline_ir = api_mod.evaluate_to_roofline_ir
    resolve_input_spec = resolver_mod.resolve_input_spec
    invoke_component = registry_mod.invoke_component
    evaluate_comm_term = collective_mod.evaluate_comm_term
    parse_modeling_conventions = conventions_mod.parse_modeling_conventions
    CommTerm = types_mod.CommTerm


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
        ep_spec_kwargs: dict[str, Any] = {
            "regime": "decode",
            "hardware_overrides": {
                "ICI_AXES": 2.0,
                "ICI_DIRECTIONS_PER_AXIS": 1.0,
                "ICI_LINK_SHARING": 2.0,
            },
            "parameters": {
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
        }
        base_conv = {
            "pricing_model": "first_principles_roofline",
            "ep_dispatch_collective": "all_gather",
            "linear_attention_state_dtype": "bf16",
        }
        # Default ICI-first hierarchical order (consistent with separate per-core HBM stacks):
        # 60 layers * 6 MiB * ((3/8)/100 + (1/2)/600) = 1.7301504 ms.
        ep_hier = evaluate_roofline(
            _make_spec(
                "qwen3_5_397b",
                **ep_spec_kwargs,
                modeling_conventions=base_conv,
            ))
        self._assert_close(ep_hier["summary"]["total_comm_time_ms"],
                           1.7301504,
                           rel_tol=1e-4)
        self._assert_close(ep_hier["hbm_budget"]["kv_cache_gb"],
                           6.7602539,
                           rel_tol=1e-5)

        # Opt-in D2D-first hierarchical order (idealized zero post-ICI D2D broadcast):
        # 60 layers * 6 MiB * ((3/4)/200 + (1/8)/600) = 1.4942208 ms.
        ep_d2d_first = evaluate_roofline(
            _make_spec(
                "qwen3_5_397b",
                **ep_spec_kwargs,
                modeling_conventions={
                    **base_conv,
                    "ep_hierarchical_order": "d2d_first",
                },
            ))
        self._assert_close(ep_d2d_first["summary"]["total_comm_time_ms"],
                           1.4942208,
                           rel_tol=1e-4)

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
                    "mxu_contraction_padding": False,
                },
            ))
        padded = evaluate_roofline(
            _make_spec(
                "deepseek_v3",
                regime="decode",
                parameters=decode_params,
                modeling_conventions={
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
                    "ep_comm_compute_overlap": "serial",
                },
            ))
        res_overlapped = evaluate_roofline(
            _make_spec(
                "deepseek_v3",
                regime="decode",
                parameters=decode_params,
                modeling_conventions={
                    "ep_comm_compute_overlap": "overlapped",
                },
            ))
        res_auto_1 = evaluate_roofline(
            _make_spec(
                "deepseek_v3",
                regime="decode",
                parameters=decode_params,
                modeling_conventions={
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

    def test_hbm_budget_transients_and_no_kv_page_metadata(self) -> None:
        """Verifies decode/training transient buffers and absence of KV page metadata."""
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

        res_decode = evaluate_roofline(
            _make_spec(
                "dense_70b",
                regime="decode",
                parameters={
                    "B": 64,
                    "S_q": 1,
                    "S": 4096,
                    "TP": 8
                },
            ))
        attn_mod = next(m for m in res_decode["modules"]
                        if "attention" in m["component_id"])
        self.assertFalse(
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

    def test_moe_read_all_experts_in_decode_end_to_end(self) -> None:
        """Verifies moe_read_all_experts_in_decode across prose, schema, CLI, rollup, op-table, and provenance."""
        import json
        import pathlib
        import tempfile

        import api as roofline_api
        import call_spec as call_spec_mod
        import cli as cli_mod
        import jsonschema
        import op_table as op_table_mod
        from core.conventions import parse_modeling_conventions

        # 1. Prose / reference doc check
        ref_path = (pathlib.Path(__file__).resolve().parents[2] /
                    "references" / "tpu-train-roofline" /
                    "workflow-and-conventions.md")
        self.assertIn(
            "moe_read_all_experts_in_decode",
            ref_path.read_text(encoding="utf-8"),
        )

        def _make_moe_decode_spec(
            read_all: bool | None = None,
            *,
            via_conventions: bool = False,
            regime: str = "decode",
        ) -> dict:
            srv: dict = {
                "batch_size": 1,
                "context_len": 1024,
                "weight_dtype": "bf16",
                "kv_dtype": "bf16",
            }
            if regime == "prefill":
                srv["prompt_len"] = 128
            conv: dict = {
                "include_lm_head": False,
                "count_norm_ops": False,
            }
            if read_all is not None:
                if via_conventions:
                    conv["moe_read_all_experts_in_decode"] = read_all
                else:
                    srv["moe_read_all_experts_in_decode"] = read_all
            return {
                "model":
                "custom",
                "hardware":
                "v7x_8",
                "regime":
                regime,
                "model_overrides": {
                    "name": "tiny_moe",
                    "L": 1,
                    "L_moe": 1,
                    "D": 1024,
                    "E": 64,
                    "K": 2,
                    "F_expert": 512,
                    "E_shared": 0,
                    "F_shared": 0,
                },
                "components": [{
                    "id": "moe",
                    "component": "ffn/moe",
                    "layer_count": "1",
                }],
                "parallelism": {
                    "tp": 1,
                    "ep": 4,
                    "dp": 1,
                    "attn_dp": 1,
                },
                "serving_config":
                srv,
                "backend_options": {
                    "analytic_roofline": {
                        "conventions": conv,
                    }
                },
            }

        # 2. Schema validation (positive + rejection)
        spec_default = _make_moe_decode_spec(None)
        spec_all_srv = _make_moe_decode_spec(True, via_conventions=False)
        spec_all_conv = _make_moe_decode_spec(True, via_conventions=True)
        call_spec_mod.validate_call_spec(spec_default)
        call_spec_mod.validate_call_spec(spec_all_srv)
        call_spec_mod.validate_call_spec(spec_all_conv)

        bad_schema_spec = _make_moe_decode_spec(None)
        bad_schema_spec["serving_config"][
            "moe_read_all_experts_in_decode"] = "false"
        with self.assertRaises(jsonschema.ValidationError):
            call_spec_mod.validate_call_spec(bad_schema_spec)

        with self.assertRaises(ValueError):
            parse_modeling_conventions(
                {"moe_read_all_experts_in_decode": "false"})
        with self.assertRaises(ValueError):
            parse_modeling_conventions({"moe_read_all_experts_in_decode": 1})

        # 3. Exact weight-read math in rollup AND op-table (E=64, K=2, EP=4, B=1 -> 32x routed weights)
        spec_false_srv = _make_moe_decode_spec(False, via_conventions=False)
        call_spec_mod.validate_call_spec(spec_false_srv)
        ir_default = roofline_api.evaluate_to_roofline_ir(spec_default)
        ir_false_srv = roofline_api.evaluate_to_roofline_ir(spec_false_srv)
        ir_all_srv = roofline_api.evaluate_to_roofline_ir(spec_all_srv)
        ir_all_conv = roofline_api.evaluate_to_roofline_ir(spec_all_conv)

        # Explicit False matches default (verifies boolean value is checked, not key presence)
        self._assert_close(
            ir_false_srv["modules"][0]["metrics"]["total_bytes"],
            ir_default["modules"][0]["metrics"]["total_bytes"],
        )
        self.assertFalse(ir_false_srv["metadata"]["applied_conventions"]
                         ["moe_read_all_experts_in_decode"])

        # Both plumbing paths produce identical results and report provenance in metadata
        self._assert_close(
            ir_all_srv["summary"]["total_memory_time_ms"],
            ir_all_conv["summary"]["total_memory_time_ms"],
        )
        self.assertTrue(ir_all_srv["metadata"]["applied_conventions"]
                        ["moe_read_all_experts_in_decode"])
        self.assertTrue(ir_all_conv["metadata"]["applied_conventions"]
                        ["moe_read_all_experts_in_decode"])

        # Exact routed weight bytes: 3 * active_e * D * F_expert / EP * bytes_weight_read (2)
        # Default: active_e = min(64, max(2, 1*1*2)) = 2 -> 3 * 2 * 1024 * 512 / 4 * 2 = 1,572,864 B
        # All-experts: active_e = 64 -> 3 * 64 * 1024 * 512 / 4 * 2 = 50,331,648 B (32x)
        # Router weights and activations cancel out of the delta.
        expected_delta_bytes = 3 * (64 - 2) * 1024 * 512 / 4 * 2
        actual_delta_bytes = (
            ir_all_srv["modules"][0]["metrics"]["total_bytes"] -
            ir_default["modules"][0]["metrics"]["total_bytes"])
        self._assert_close(actual_delta_bytes, expected_delta_bytes)

        # Rollup vs op-table consistency (op_table memory_ms delta matches exact routed weight delta)
        bw_hbm_gbs = next(p["value"]
                          for p in ir_default["parameters"]["hardware"]
                          if p["symbol"] == "BW_HBM")
        expected_delta_ms = expected_delta_bytes / (bw_hbm_gbs * 1e6)
        self._assert_close(
            ir_all_srv["summary"]["total_memory_time_ms"] -
            ir_default["summary"]["total_memory_time_ms"],
            expected_delta_ms,
        )
        tbl_default = op_table_mod.build_op_table(spec_default)
        tbl_all = op_table_mod.build_op_table(spec_all_srv)
        routed_hbm_ms_default = sum(
            r["memory_ms"] for r in tbl_default["rows"]
            if r["role"] == "op" and "Routed" in r["operator"])
        routed_hbm_ms_all = sum(
            r["memory_ms"] for r in tbl_all["rows"]
            if r["role"] == "op" and "Routed" in r["operator"])
        self._assert_close(
            routed_hbm_ms_all - routed_hbm_ms_default,
            expected_delta_ms,
            rel_tol=1e-3,
        )

        # 4. Prefill is unaffected (already reads all E experts)
        ir_prefill_default = roofline_api.evaluate_to_roofline_ir(
            _make_moe_decode_spec(False, regime="prefill"))
        ir_prefill_all = roofline_api.evaluate_to_roofline_ir(
            _make_moe_decode_spec(True, regime="prefill"))
        self._assert_close(
            ir_prefill_default["modules"][0]["metrics"]["total_bytes"],
            ir_prefill_all["modules"][0]["metrics"]["total_bytes"],
        )

        # 5. CLI end-to-end provenance output check
        with tempfile.TemporaryDirectory() as td:
            spec_path = pathlib.Path(td) / "spec.json"
            out_path = pathlib.Path(td) / "roofline_data.json"
            spec_path.write_text(json.dumps(spec_all_srv), encoding="utf-8")
            cli_mod.main([
                "--spec",
                str(spec_path),
                "--output",
                str(out_path),
            ])
            self.assertTrue(out_path.exists())
            emitted = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(emitted["metadata"]["applied_conventions"]
                            ["moe_read_all_experts_in_decode"])
            self._assert_close(
                emitted["modules"][0]["metrics"]["total_bytes"],
                ir_all_srv["modules"][0]["metrics"]["total_bytes"],
            )

    def test_mla_prefill_weight_absorption_true_vs_false(self) -> None:
        """Verifies MLA prefill honors opt-in mla_prefill_weight_absorption while defaulting to unabsorbed."""
        base_params = {
            "B": 8,
            "Attn_DP": 8,
            "S": 1024,
            "S_q": 1024,
            "L": 1,
            "D": 7168,
            "D_cq": 1536,
            "D_c": 512,
            "D_nope": 128,
            "D_rope": 64,
            "D_v": 128,
            "H_q": 128,
            "TP": 1,
            "bytes_act": 1,
            "bytes_weight": 1,
            "bytes_weight_read": 1,
            "bytes_kv": 1,
            "use_fp8_gemm": True,
        }

        def _eval_mla_serving(
            absorbed: bool | None,
            extra_params: dict[str, Any] | None = None,
            extra_conv: dict[str, Any] | None = None,
            *,
            regime: str = "prefill",
        ):
            params = {**base_params, **(extra_params or {})}
            conv: dict[str, Any] = {
                "mxu_contraction_padding": False,
                "attention_matmul_dtype": "fp8",
                "attention_av_dtype": "fp8",
                **(extra_conv or {}),
            }
            if absorbed is not None:
                conv_key = ("mla_prefill_weight_absorption" if regime
                            == "prefill" else "mla_weight_absorption")
                conv[conv_key] = absorbed
            wl = resolve_input_spec({
                "regime":
                regime,
                "hardware_preset":
                "tpu_v7x",
                "parameters":
                params,
                "components": [{
                    "id": "mla",
                    "component": "attention/mla",
                    "layer_count": "1",
                }],
                "modeling_conventions":
                conv,
            })
            comp_cfg, ctx = wl.component_contexts[0]
            return invoke_component(comp_cfg["component"], ctx)

        # 0. Default conventions keep prefill unabsorbed (even with mla_weight_absorption=True)
        # while decode defaults to absorbed.
        default_prefill = _eval_mla_serving(
            None, extra_conv={"mla_weight_absorption": True})
        abs_out = _eval_mla_serving(True)
        unabs_out = _eval_mla_serving(False)
        self.assertEqual(default_prefill.total_flops, unabs_out.total_flops)
        self.assertEqual(default_prefill.total_hbm_bytes,
                         unabs_out.total_hbm_bytes)
        default_prefill_ops = {
            op.operator
            for op in default_prefill.op_descriptors
        }
        self.assertIn("MLA: KV Up Proj", default_prefill_ops)
        self.assertNotIn("MLA: Q Absorb W_UK", default_prefill_ops)

        default_decode = _eval_mla_serving(None,
                                           extra_params={"S_q": 1},
                                           regime="decode")
        default_decode_ops = {
            op.operator
            for op in default_decode.op_descriptors
        }
        self.assertIn("MLA: Q Absorb W_UK", default_decode_ops)
        self.assertNotIn("MLA: KV Up Proj", default_decode_ops)

        # 1. Exact FLOPs & HBM activation deltas for absorbed vs unabsorbed prefill

        expected_attn_delta = (0.5 * 2 * 1 * 1024 * 1024 * 128 *
                               (2 * 512 - 128 - 128))
        self.assertAlmostEqual(
            abs_out.total_flops - unabs_out.total_flops,
            expected_attn_delta,
            delta=1.0,
        )
        # Absorbed vs unabsorbed activation HBM delta: 2 * S * H_q * (D_c - D_nope) * bytes_act
        expected_mem_delta = 2 * 1 * 1024 * 128 * (512 - 128) * 1
        self.assertAlmostEqual(
            abs_out.total_hbm_bytes - unabs_out.total_hbm_bytes,
            expected_mem_delta,
            delta=1.0,
        )

        # Verify expected ComputeTerm names in each mode
        abs_names = {t.name for t in abs_out.compute_terms}
        unabs_names = {t.name for t in unabs_out.compute_terms}
        self.assertIn("MLA Weight Absorption (Q_nope @ W_UK^T)", abs_names)
        self.assertIn("MLA Weight Absorption (Context_c @ W_UV)", abs_names)
        self.assertIn("MLA Absorbed Latent Score Matmul (Q_absorbed @ C_KV^T)",
                      abs_names)
        self.assertIn("MLA Decoupled RoPE Score Matmul (Q_rope @ K_rope^T)",
                      abs_names)
        self.assertIn("MLA Absorbed Latent Value Matmul (A @ C_KV)", abs_names)
        self.assertNotIn("MLA Weight Absorption (Q_nope @ W_UK^T)",
                         unabs_names)
        self.assertIn("MLA KV Up-Projections (W_UK, W_UV)", unabs_names)
        self.assertIn(
            "MLA FlashAttention Nope Score Matmul (Q_nope @ K_nope^T)",
            unabs_names,
        )
        self.assertIn("MLA Decoupled RoPE Score Matmul (Q_rope @ K_rope^T)",
                      unabs_names)
        self.assertIn("MLA FlashAttention Value Matmul (A @ V)", unabs_names)

        # 2. MXU contraction padding (D_nope=128 -> 2x, D_rope=64 -> 4x) and attention_av_dtype routing
        abs_padded_fp8_av = _eval_mla_serving(
            True,
            extra_conv={
                "mxu_contraction_padding": True,
                "attention_av_dtype": "fp8",
            },
        )
        abs_padded_bf16_av = _eval_mla_serving(
            True,
            extra_conv={
                "mxu_contraction_padding": True,
                "attention_av_dtype": "bf16",
            },
        )
        terms_by_name = {t.name: t for t in abs_padded_bf16_av.compute_terms}
        self.assertEqual(
            terms_by_name["MLA Absorbed Latent Value Matmul (A @ C_KV)"].pipe,
            "Peak_MXU_BF16",
        )
        self.assertEqual(
            terms_by_name[
                "MLA Absorbed Latent Score Matmul (Q_absorbed @ C_KV^T)"].pipe,
            "Peak_MXU_FP8",
        )
        # Padding adds 1x Q_nope@W_UK^T + 3x Q_rope@K_rope^T effective compute time,
        # and switching AV matmul to BF16 further increases compute_time_ns.
        self.assertGreater(abs_padded_fp8_av.compute_time_ns,
                           abs_out.compute_time_ns)
        self.assertGreater(abs_padded_bf16_av.compute_time_ns,
                           abs_padded_fp8_av.compute_time_ns)

        # 3. Op-descriptor parity with component rollup in both modes
        for absorbed_flag, out in ((True, abs_out), (False, unabs_out)):
            op_names = {op.operator for op in out.op_descriptors}
            if absorbed_flag:
                self.assertIn("MLA: Q Absorb W_UK", op_names)
                self.assertIn("MLA: Absorbed V Up Proj", op_names)
                self.assertNotIn("MLA: KV Up Proj", op_names)
            else:
                self.assertIn("MLA: KV Up Proj", op_names)
                self.assertNotIn("MLA: Q Absorb W_UK", op_names)
                self.assertNotIn("MLA: Absorbed V Up Proj", op_names)
            leaf_mxu_flops = sum(op.flops for op in out.op_descriptors
                                 if op.role != "fused" and op.unit == "mxu")
            self.assertAlmostEqual(
                leaf_mxu_flops,
                out.mxu_flops,
                delta=max(1.0, out.mxu_flops * 1e-6),
            )

        # 4. D_cq=0 (no Q-LoRA) in both absorbed and unabsorbed prefill
        abs_no_qlora = _eval_mla_serving(True, extra_params={"D_cq": 0})
        unabs_no_qlora = _eval_mla_serving(False, extra_params={"D_cq": 0})
        self.assertAlmostEqual(
            abs_no_qlora.total_flops - unabs_no_qlora.total_flops,
            expected_attn_delta,
            delta=1.0,
        )
        for out in (abs_no_qlora, unabs_no_qlora):
            leaf_mxu_flops = sum(op.flops for op in out.op_descriptors
                                 if op.role != "fused" and op.unit == "mxu")
            self.assertAlmostEqual(
                leaf_mxu_flops,
                out.mxu_flops,
                delta=max(1.0, out.mxu_flops * 1e-6),
            )

        # 5. Non-causal doubles absorbed attention FLOPs; chunked prefill conserves FLOPs in both modes
        abs_noncausal = _eval_mla_serving(
            True, extra_conv={"causal_attention": False})
        expected_causal_attn = (0.5 * 2 * 1 * 1024 * 1024 * 128 *
                                (2 * 512 + 64))
        self.assertAlmostEqual(
            abs_noncausal.total_flops - abs_out.total_flops,
            expected_causal_attn,
            delta=1.0,
        )
        for absorbed_flag in (True, False):
            full_out = _eval_mla_serving(absorbed_flag)
            chunks = [
                _eval_mla_serving(
                    absorbed_flag,
                    extra_params={
                        "S_q": 256,
                        "kv_prefix": i * 256,
                        "S": (i + 1) * 256,
                    },
                ) for i in range(4)
            ]
            self.assertAlmostEqual(
                sum(c.total_flops for c in chunks) / full_out.total_flops,
                1.0,
                places=9,
            )

        # 6. Rollup vs op-descriptor MXU parity across absorbed/unabsorbed prefill (padding, DCP > 1, sub-1 s_scan, S=0) and decode (S=1 DCP=4, padding, bf16 AV, half-rate)
        parity_cases = [
            ("prefill", True, True, "default", {}, {}),
            ("prefill", False, True, "default", {}, {}),
            ("prefill", True, True, "dcp4", {
                "DCP": 4
            }, {}),
            ("prefill", False, True, "dcp4", {
                "DCP": 4
            }, {}),
            ("prefill", True, True, "small_S", {
                "S": 64,
                "S_q": 64
            }, {}),
            ("prefill", False, True, "small_S", {
                "S": 64,
                "S_q": 64
            }, {}),
            ("prefill", True, True, "d_cq_64", {
                "D_cq": 64
            }, {}),
            ("prefill", False, True, "d_cq_64", {
                "D_cq": 64
            }, {}),
            ("prefill", True, False, "S1", {
                "S": 1,
                "S_q": 1
            }, {}),
            ("prefill", True, True, "S1", {
                "S": 1,
                "S_q": 1
            }, {}),
            ("prefill", False, False, "S1", {
                "S": 1,
                "S_q": 1
            }, {}),
            ("prefill", False, True, "S1", {
                "S": 1,
                "S_q": 1
            }, {}),
            ("prefill", True, False, "chunk1_Sq1", {
                "S_q": 1,
                "kv_prefix": 0
            }, {}),
            ("prefill", True, True, "chunk1_Sq1", {
                "S_q": 1,
                "kv_prefix": 0
            }, {}),
            ("prefill", True, True, "S4_DCP4", {
                "S": 4,
                "S_q": 4,
                "DCP": 4
            }, {}),
            ("prefill", True, True, "S0", {
                "S": 0,
                "S_q": 0
            }, {}),
            ("decode", True, False, "S1_DCP4", {
                "S": 1,
                "S_q": 1,
                "DCP": 4
            }, {}),
            ("decode", True, True, "S1_DCP4", {
                "S": 1,
                "S_q": 1,
                "DCP": 4
            }, {}),
            ("decode", False, False, "S1_DCP4", {
                "S": 1,
                "S_q": 1,
                "DCP": 4
            }, {}),
            ("decode", False, True, "S1_DCP4", {
                "S": 1,
                "S_q": 1,
                "DCP": 4
            }, {}),
            ("decode", False, True, "S1024_bf16_av", {
                "S": 1024,
                "S_q": 1,
                "Attn_DP": 1
            }, {
                "attention_av_dtype": "bf16"
            }),
            ("decode", False, False, "S1024_half_rate", {
                "S": 1024,
                "S_q": 1,
                "Attn_DP": 1
            }, {
                "attention_low_contraction_half_rate": True
            }),
            ("decode", False, True, "S1024_bf16_av_half_rate", {
                "S": 1024,
                "S_q": 1,
                "Attn_DP": 1
            }, {
                "attention_av_dtype": "bf16",
                "attention_low_contraction_half_rate": True,
            }),
        ]
        for (regime, absorbed_flag, padded, label, extra_p,
             extra_c) in parity_cases:
            with self.subTest(regime=regime,
                              case=label,
                              absorbed=absorbed_flag,
                              padded=padded):
                out = _eval_mla_serving(
                    absorbed_flag,
                    extra_params=extra_p,
                    extra_conv={
                        "mxu_contraction_padding": padded,
                        **extra_c,
                    },
                    regime=regime,
                )
                leaf_mxu = [
                    op for op in out.op_descriptors
                    if op.role != "fused" and op.unit == "mxu"
                ]
                op_flops = sum(op.flops for op in leaf_mxu)
                op_ns = sum(op.compute_time_ns for op in leaf_mxu)
                if label == "S0":
                    self.assertEqual(op_flops, 0.0)
                    self.assertEqual(out.mxu_flops, 0.0)
                    self.assertEqual(op_ns, 0.0)
                    self.assertEqual(out.compute_time_ns, 0.0)
                else:
                    self.assertAlmostEqual(
                        op_flops,
                        out.mxu_flops,
                        delta=max(1.0, out.mxu_flops * 1e-6),
                    )
                    self.assertAlmostEqual(
                        op_ns,
                        out.compute_time_ns,
                        delta=max(1.0, out.compute_time_ns * 1e-6),
                    )
                if extra_c.get("attention_av_dtype") == "bf16":
                    terms_by_name = {t.name: t for t in out.compute_terms}
                    self.assertEqual(
                        terms_by_name[
                            "MLA FlashAttention Value Matmul (A @ V)"].pipe,
                        "Peak_MXU_BF16",
                    )
                mem_names = {m.name for m in out.memory_terms}
                if absorbed_flag:
                    self.assertIn("MLA Projection & Absorption Weights Read",
                                  mem_names)
                else:
                    self.assertIn("MLA Projection Weights Read", mem_names)

        # 7. End-to-end serving_config.mla_absorb_prefill & modeling_conventions plumbing
        #    (default unabsorbed prefill + absorbed decode, opt-in absorbed prefill, and Model 2 mixed step)
        e2e_base = {
            "model":
            "custom",
            "hardware":
            "v7x_2x2x1",
            "regime":
            "prefill",
            "components": [{
                "id": "mla",
                "component": "attention/mla",
                "layer_count": 1,
            }],
            "model_overrides": {
                "L": 1,
                "D": 4096,
                "D_cq": 1536,
                "D_c": 512,
                "D_nope": 128,
                "D_rope": 64,
                "D_v": 128,
                "H_q": 64,
            },
            "parallelism": {
                "tp": 1,
                "dp": 1
            },
            "serving_config": {
                "batch_size": 1,
                "prompt_len": 1024,
                "context_len": 1024,
                "weight_dtype": "fp8",
                "kv_dtype": "fp8",
                "use_fp8_gemm": True,
                "mla_absorb_decode": True,
            },
        }
        e2e_default = api_mod.evaluate_roofline_spec(e2e_base)
        e2e_unabs_spec = copy.deepcopy(e2e_base)
        e2e_unabs_spec["serving_config"]["mla_absorb_prefill"] = False
        e2e_unabs = api_mod.evaluate_roofline_spec(e2e_unabs_spec)
        self.assertEqual(
            e2e_default.native_result["summary"]["total_flops"],
            e2e_unabs.native_result["summary"]["total_flops"],
        )
        self.assertIn(
            "MLA: KV Up Proj",
            {
                op.operator
                for op in e2e_default.raw_outputs[0][0].op_descriptors
            },
        )

        e2e_abs_spec = copy.deepcopy(e2e_base)
        e2e_abs_spec["serving_config"]["mla_absorb_prefill"] = True
        e2e_abs = api_mod.evaluate_roofline_spec(e2e_abs_spec)
        self.assertIn(
            "MLA: Q Absorb W_UK",
            {op.operator
             for op in e2e_abs.raw_outputs[0][0].op_descriptors},
        )
        self.assertGreater(
            e2e_abs.native_result["summary"]["total_flops"],
            e2e_unabs.native_result["summary"]["total_flops"],
        )
        self.assertGreater(
            e2e_abs.native_result["summary"]["total_hbm_bytes"],
            e2e_unabs.native_result["summary"]["total_hbm_bytes"],
        )

        e2e_mc_spec = copy.deepcopy(e2e_base)
        e2e_mc_spec["backend_options"] = {
            "analytic_roofline": {
                "modeling_conventions": {
                    "mla_prefill_weight_absorption": True,
                }
            }
        }
        e2e_mc = api_mod.evaluate_roofline_spec(e2e_mc_spec)
        self.assertEqual(
            e2e_mc.native_result["summary"]["total_flops"],
            e2e_abs.native_result["summary"]["total_flops"],
        )

        # Model 2 mixed prefill+decode: default keeps absorbed decode + unabsorbed prefill,
        # while mla_absorb_prefill=True switches prefill to absorbed too.
        m2_default_spec = fixtures.glm52_spec(use_tpu_object=False)
        m2_default_spec["serving_config"]["mla_absorb_decode"] = True
        m2_wl = sched_mod.ServingWorkload(
            isl=8192,
            osl=1024,
            max_num_batched_tokens=2048,
            max_num_seqs=64,
        )
        sol_m2_default = sched_mod._solve_model2(m2_default_spec,
                                                 m2_wl,
                                                 running=32.0,
                                                 pp_deg=1)
        m2_abs_pre_spec = copy.deepcopy(m2_default_spec)
        m2_abs_pre_spec["serving_config"]["mla_absorb_prefill"] = True
        sol_m2_abs_pre = sched_mod._solve_model2(m2_abs_pre_spec,
                                                 m2_wl,
                                                 running=32.0,
                                                 pp_deg=1)
        self.assertGreater(sol_m2_abs_pre["step_ms"],
                           sol_m2_default["step_ms"])
        pre_pass_cfg = {
            "tokens": int(round(sol_m2_default["prefill_tokens"])),
            "kv_prefix": m2_wl.isl // 2,
            "context_len": m2_wl.isl + m2_wl.osl,
            "batch": 1,
        }
        dec_pass_cfg = {
            "tokens": 32,
            "kv_prefix": m2_wl.isl,
            "context_len": m2_wl.isl + m2_wl.osl,
            "batch": 32,
        }
        _, pre_default_outs, _ = sched_mod.op_table.evaluate_pass_components(
            sched_mod.op_table._prepare_cell_pass_spec(
                m2_default_spec,
                "prefill",
                pre_pass_cfg,
                "unfused",
                cell_batch_is_per_engine=True,
            ))
        _, dec_default_outs, _ = sched_mod.op_table.evaluate_pass_components(
            sched_mod.op_table._prepare_cell_pass_spec(
                m2_default_spec,
                "decode",
                dec_pass_cfg,
                "unfused",
                cell_batch_is_per_engine=True,
            ))
        _, pre_abs_outs, _ = sched_mod.op_table.evaluate_pass_components(
            sched_mod.op_table._prepare_cell_pass_spec(
                m2_abs_pre_spec,
                "prefill",
                pre_pass_cfg,
                "unfused",
                cell_batch_is_per_engine=True,
            ))
        pre_default_ops = {
            op.operator
            for co, _ in pre_default_outs
            for op in co.op_descriptors
        }
        dec_default_ops = {
            op.operator
            for co, _ in dec_default_outs
            for op in co.op_descriptors
        }
        pre_abs_ops = {
            op.operator
            for co, _ in pre_abs_outs
            for op in co.op_descriptors
        }
        self.assertIn("MLA: KV Up Proj", pre_default_ops)
        self.assertNotIn("MLA: Q Absorb W_UK", pre_default_ops)
        self.assertIn("MLA: Q Absorb W_UK", dec_default_ops)
        self.assertIn("MLA: Q Absorb W_UK", pre_abs_ops)
        self.assertNotIn("MLA: KV Up Proj", pre_abs_ops)

    def test_mla_decode_weight_absorption_activation_hbm_delta(self) -> None:
        """Verifies MLA decode activation HBM scales with mla_weight_absorption=True vs False."""
        base_params = {
            "B": 128,
            "Attn_DP": 1,
            "S": 1024,
            "S_q": 1,
            "L": 1,
            "D": 7168,
            "D_cq": 1536,
            "D_c": 512,
            "D_nope": 128,
            "D_rope": 64,
            "D_v": 96,
            "H_q": 128,
            "TP": 1,
            "bytes_act": 2,
            "bytes_weight": 1,
            "bytes_weight_read": 1,
            "bytes_kv": 1,
            "use_fp8_gemm": True,
        }
        for label, extra_params in (
            ("tp1_dp1", {}),
            ("tp4_dp2_sq2", {
                "TP": 4,
                "Attn_DP": 2,
                "S_q": 2
            }),
        ):
            params = {**base_params, **extra_params}
            outs = {}
            for absorbed in (True, False):
                wl = resolve_input_spec({
                    "regime":
                    "decode",
                    "hardware_preset":
                    "tpu_v7x",
                    "parameters":
                    params,
                    "components": [{
                        "id": "mla",
                        "component": "attention/mla",
                        "layer_count": "1",
                    }],
                    "modeling_conventions": {
                        "mla_weight_absorption": absorbed,
                    },
                })
                comp_cfg, ctx = wl.component_contexts[0]
                outs[absorbed] = invoke_component(comp_cfg["component"], ctx)

            abs_act = [
                m for m in outs[True].memory_terms
                if m.tensor_class == "activation"
            ][0].bytes_transferred
            unabs_act = [
                m for m in outs[False].memory_terms
                if m.tensor_class == "activation"
            ][0].bytes_transferred
            expected_delta = (
                2 * (params["B"] / params["Attn_DP"]) * params["S_q"] *
                (params["H_q"] *
                 (params["D_c"] - params["D_nope"] - params["D_rope"]) /
                 params["TP"] - params["D_c"]) * params["bytes_act"])
            with self.subTest(case=label):
                self.assertLess(unabs_act, abs_act)
                self.assertAlmostEqual(
                    abs_act - unabs_act,
                    expected_delta,
                    delta=1.0,
                )
                self.assertLess(
                    outs[False].total_hbm_bytes,
                    outs[True].total_hbm_bytes,
                )
                self.assertAlmostEqual(
                    outs[True].total_hbm_bytes - outs[False].total_hbm_bytes,
                    expected_delta,
                    delta=1.0,
                )

        with self.assertRaises(ValueError):
            parse_modeling_conventions(
                {"mla_prefill_weight_absorption": "false"})

    def test_retired_and_moved_conventions_rejected_and_count_56(self) -> None:
        """Rejects retired/moved convention keys and verifies 56 keys remain."""
        mc = conventions_mod.ModelingConventions
        logical_keys = {
            f.name
            for f in dataclasses.fields(mc) if f.name not in (
                "explicit_keys",
                "rationales",
                "recompute_policy",
                "recompute_saved_on_device",
                "recompute_offloaded_to_host",
            )
        } | {"recompute"}
        self.assertEqual(len(logical_keys), 56)

        moved_expectations = {
            "peak_bf16_tflops_per_chip": (
                1000.0,
                "hw_overrides.bf16_tflops_per_chip",
            ),
            "peak_fp8_tflops_per_chip": (
                2000.0,
                "hw_overrides.fp8_tflops_per_chip",
            ),
            "peak_vpu_bf16_tflops_per_chip": (
                42.0,
                "hw_overrides.vpu_bf16_tflops_per_chip",
            ),
            "peak_vpu_fp32_tflops_per_chip": (
                21.0,
                "hw_overrides.vpu_fp32_tflops_per_chip",
            ),
            "hbm_bw_gbs_per_chip": (
                3000.0,
                "hw_overrides.hbm_bw_gbs_per_chip",
            ),
            "ici_link_bw_gbs_per_direction": (
                120.0,
                "hw_overrides.ici_bw_gbs_per_link",
            ),
            "core_to_core_bw_gbs": (700.0, "hw_overrides.d2d_bw_gbs"),
            "prompt_len": (1024, "serving_config.prompt_len"),
        }
        for key, (val, hint) in moved_expectations.items():
            with self.subTest(moved_key=key):
                with self.assertRaises(ValueError) as ctx:
                    conventions_mod.parse_modeling_conventions({key: val})
                self.assertIn(hint, str(ctx.exception))

        for retired_key, val in (
            ("efficiency_derates", "none"),
            ("kv_page_block_tokens", 256),
        ):
            with self.subTest(retired_key=retired_key):
                with self.assertRaises(ValueError):
                    conventions_mod.parse_modeling_conventions(
                        {retired_key: val})

    def test_consolidated_hw_rate_overrides_and_prompt_len(self) -> None:
        """Verifies all 7 hw_overrides rate keys and serving_config.prompt_len."""
        base_params, base_comps = fixtures.get_arch_fixture("llama3_8b")
        base_spec: dict[str, Any] = {
            "model": "custom",
            "model_overrides": {
                "name": "llama3_8b",
                **base_params,
            },
            "components": copy.deepcopy(base_comps),
            "hardware": "v7x_2x2x1",
            "regime": "decode",
            "parallelism": {
                "tp": 2,
                "ep": 1,
                "dp": 4
            },
            "serving_config": {
                "batch_size": 16,
                "context_len": 2048,
                "prompt_len": 768,
            },
        }
        base_res = api_mod.evaluate_roofline_spec(base_spec)
        self.assertEqual(int(base_res.symbols["ISL"]), 768)

        # Canonical short names on dual-core v7x divide per-chip rates by 2.
        canonical_spec = copy.deepcopy(base_spec)
        canonical_spec["hw_overrides"] = {
            "bf16_tflops_per_chip": 1200.0,
            "fp8_tflops_per_chip": 2600.0,
            "vpu_bf16_tflops_per_chip": 60.0,
            "vpu_fp32_tflops_per_chip": 30.0,
            "hbm_bw_gbs_per_chip": 4000.0,
            "ici_bw_gbs_per_link": 150.0,
            "d2d_bw_gbs": 900.0,
        }
        can_res = api_mod.evaluate_roofline_spec(canonical_spec)
        self._assert_close(can_res.symbols["Peak_MXU_BF16"], 600.0)
        self._assert_close(can_res.symbols["Peak_MXU_FP8"], 1300.0)
        self._assert_close(can_res.symbols["Peak_VPU_BF16"], 30.0)
        self._assert_close(can_res.symbols["Peak_VPU"], 30.0)
        self._assert_close(can_res.symbols["Peak_VPU_FP32"], 15.0)
        self._assert_close(can_res.symbols["BW_HBM"], 2000.0)
        self._assert_close(can_res.symbols["BW_ICI"], 150.0)
        self._assert_close(can_res.symbols["BW_D2D"], 900.0)

        # Dual-core chip granularity uses full per-chip rates without division.
        chip_spec = copy.deepcopy(canonical_spec)
        chip_spec["device_granularity"] = "chip"
        chip_spec["parallelism"] = {"tp": 2, "ep": 1, "dp": 2}
        chip_res = api_mod.evaluate_roofline_spec(chip_spec)
        self._assert_close(chip_res.symbols["Peak_MXU_BF16"], 1200.0)
        self._assert_close(chip_res.symbols["Peak_VPU_BF16"], 60.0)
        self._assert_close(chip_res.symbols["BW_HBM"], 4000.0)
        self._assert_close(chip_res.symbols["BW_D2D"], 900.0)

        # Single-core v6e legacy alias names apply and suppress hardware.assumed.
        v6e_spec = copy.deepcopy(base_spec)
        v6e_spec["hardware"] = "v6e_8"
        v6e_spec["hw_overrides"] = {
            "peak_bf16_tflops_per_chip": 800.0,
            "peak_vpu_bf16_tflops_per_chip": 44.0,
            "peak_vpu_fp32_tflops_per_chip": 22.0,
            "hbm_bw_gbs_per_chip": 1200.0,
            "ici_link_bw_gbs_per_direction": 180.0,
        }
        v6e_res = api_mod.evaluate_roofline_spec(v6e_spec)
        self._assert_close(v6e_res.symbols["Peak_MXU_BF16"], 800.0)
        self._assert_close(v6e_res.symbols["Peak_VPU_BF16"], 44.0)
        self._assert_close(v6e_res.symbols["Peak_VPU_FP32"], 22.0)
        self._assert_close(v6e_res.symbols["BW_HBM"], 1200.0)
        self._assert_close(v6e_res.symbols["BW_ICI"], 180.0)

        cli_payload = cli_mod.build_agent_result_payload(
            spec_dict=v6e_spec,
            roofline_payload={
                "summary": {
                    "total_step_time_ms": 1.0,
                    "overall_bound": "Memory"
                }
            },
            artifacts=["/tmp/roofline_data.json"],
        )
        assumed_keys = {
            item.split("=", 1)[0]
            for item in cli_payload["hardware"].get("assumed", [])
        }
        self.assertNotIn("Peak_VPU_BF16", assumed_keys)
        self.assertNotIn("Peak_VPU_FP32", assumed_keys)
        sources_text = "\n".join(cli_payload["hardware"]["sources"])
        self.assertIn("Peak_VPU_BF16: caller/KB override", sources_text)

        # Direct evaluate_roofline / resolve_input_spec(..., hardware_overrides=...).
        direct_spec = _make_spec(
            "dense_70b",
            regime="decode",
            hardware_preset="tpu_v6e",
            parameters={
                "B": 16,
                "S_q": 1,
                "S": 1024,
                "TP": 8
            },
            hardware_overrides={
                "bf16_tflops_per_chip": 459.0,
                "vpu_bf16_tflops_per_chip": 28.6,
                "hbm_bw_gbs_per_chip": 1000.0,
            },
        )
        direct_wl = resolve_input_spec(direct_spec)
        self._assert_close(direct_wl.symbols["Peak_MXU_BF16"], 459.0)
        self._assert_close(direct_wl.symbols["Peak_VPU_BF16"], 28.6)
        self._assert_close(direct_wl.symbols["BW_HBM"], 1000.0)
        direct_baseline = evaluate_roofline(
            _make_spec(
                "dense_70b",
                regime="decode",
                hardware_preset="tpu_v6e",
                parameters={
                    "B": 16,
                    "S_q": 1,
                    "S": 1024,
                    "TP": 8
                },
            ))
        direct_out = evaluate_roofline(direct_spec)
        self.assertGreater(
            direct_out["summary"]["total_memory_time_ms"],
            direct_baseline["summary"]["total_memory_time_ms"],
        )
        direct_assumed = {
            a["symbol"]
            for a in direct_out.get("hardware_assumptions", [])
        }
        self.assertNotIn("Peak_VPU_BF16", direct_assumed)

        # Prefill uses serving_config.prompt_len cleanly for both S and ISL.
        prefill_spec = copy.deepcopy(base_spec)
        prefill_spec["regime"] = "prefill"
        prefill_spec["parallelism"] = {"tp": 2, "dp": 4}
        prefill_spec["serving_config"] = {
            "batch_size": 1,
            "prompt_len": 1536,
        }
        prefill_res = api_mod.evaluate_roofline_spec(prefill_spec)
        self.assertEqual(int(prefill_res.symbols["S"]), 1536)
        self.assertEqual(int(prefill_res.symbols["S_q"]), 1536)
        self.assertEqual(int(prefill_res.symbols["ISL"]), 1536)

        # backend_options.analytic_roofline.hardware_overrides overrides
        # preset-scaled keys under device_granularity='chip' on v7x.
        bo_chip_spec = copy.deepcopy(base_spec)
        bo_chip_spec["device_granularity"] = "chip"
        bo_chip_spec["parallelism"] = {"tp": 2, "ep": 1, "dp": 2}
        bo_chip_spec["backend_options"] = {
            "analytic_roofline": {
                "hardware_overrides": {
                    "vpu_bf16_tflops_per_chip": 88.0,
                }
            }
        }
        bo_chip_res = api_mod.evaluate_roofline_spec(bo_chip_spec)
        self._assert_close(bo_chip_res.symbols["Peak_VPU_BF16"], 88.0)

        # Simultaneous bf16_tflops_per_chip + fp8_tflops_per_chip attributes
        # Peak_MXU_FP8 specifically to fp8_tflops_per_chip.
        both_spec = copy.deepcopy(base_spec)
        both_spec["hardware"] = "v6e_8"
        both_spec["hw_overrides"] = {
            "bf16_tflops_per_chip": 800.0,
            "fp8_tflops_per_chip": 1900.0,
        }
        both_payload = cli_mod.build_agent_result_payload(
            spec_dict=both_spec,
            roofline_payload={
                "summary": {
                    "total_step_time_ms": 1.0,
                    "overall_bound": "Memory"
                }
            },
            artifacts=["/tmp/roofline_data.json"],
        )
        both_sources = "\n".join(both_payload["hardware"]["sources"])
        self.assertIn(
            "Peak_MXU_BF16: caller/KB override (bf16_tflops_per_chip=800.0)",
            both_sources)
        self.assertIn(
            "Peak_MXU_FP8: caller/KB override (fp8_tflops_per_chip=1900.0)",
            both_sources)

        # Invalid hardware rate override values (bool / <=0 / string) fail fast.
        for bad_val in (True, 0, -5.0, "fast"):
            bad_spec = copy.deepcopy(base_spec)
            bad_spec["hw_overrides"] = {"bf16_tflops_per_chip": bad_val}
            with self.subTest(bad_val=bad_val):
                with self.assertRaises(ValueError):
                    api_mod.evaluate_roofline_spec(bad_spec)

        # None values in hardware_overrides must not strip preset assumptions.
        none_out = evaluate_roofline(
            _make_spec(
                "dense_70b",
                regime="decode",
                hardware_preset="tpu_v6e",
                parameters={
                    "B": 16,
                    "S_q": 1,
                    "S": 1024,
                    "TP": 8
                },
                hardware_overrides={
                    "bf16_tflops_per_chip": None,
                    "vpu_bf16_tflops_per_chip": None,
                },
            ))
        none_assumed = {
            a["symbol"]
            for a in none_out.get("hardware_assumptions", [])
        }
        self.assertIn("Peak_VPU_BF16", none_assumed)

        # backend_options bf16 override must not clobber explicit hw_overrides fp8.
        layered_spec = copy.deepcopy(base_spec)
        layered_spec["hw_overrides"] = {
            "bf16_tflops_per_chip": 1200.0,
            "fp8_tflops_per_chip": 3000.0,
        }
        layered_spec["backend_options"] = {
            "analytic_roofline": {
                "hardware_overrides": {
                    "bf16_tflops_per_chip": 1400.0,
                }
            }
        }
        layered_res = api_mod.evaluate_roofline_spec(layered_spec)
        self._assert_close(layered_res.symbols["Peak_MXU_BF16"], 700.0)
        self._assert_close(layered_res.symbols["Peak_MXU_FP8"], 1500.0)

        # Canonical keys take precedence over legacy aliases regardless of order.
        order_spec = copy.deepcopy(base_spec)
        order_spec["hardware"] = "v6e_8"
        order_spec["hw_overrides"] = {
            "bf16_tflops_per_chip": 800.0,
            "peak_bf16_tflops_per_chip": 500.0,
        }
        order_payload = cli_mod.build_agent_result_payload(
            spec_dict=order_spec,
            roofline_payload={
                "summary": {
                    "total_step_time_ms": 1.0,
                    "overall_bound": "Memory"
                }
            },
            artifacts=["/tmp/roofline_data.json"],
        )
        self.assertIn(
            "Peak_MXU_BF16: caller/KB override (bf16_tflops_per_chip=800.0)",
            "\n".join(order_payload["hardware"]["sources"]),
        )

    def test_hw_override_layer_precedence_latency_capacity_and_prompt_len_validation(
            self) -> None:
        """Regression tests for None/bool/numeric hw_overrides, cross-layer precedence, Path B, and prompt_len."""
        base_params, base_comps = fixtures.get_arch_fixture("llama3_8b")
        base_spec: dict[str, Any] = {
            "model": "custom",
            "model_overrides": {
                "name": "llama3_8b",
                **base_params,
            },
            "components": copy.deepcopy(base_comps),
            "hardware": "v7x_2x2x1",
            "regime": "decode",
            "parallelism": {
                "tp": 2,
                "ep": 1,
                "dp": 4
            },
            "serving_config": {
                "batch_size": 16,
                "context_len": 2048,
            },
        }

        # 1. None for ici_latency_us / ici_flat_bw_gbs_per_device preserves preset defaults without TypeError.
        for none_key in ("ici_latency_us", "ici_flat_bw_gbs_per_device"):
            with self.subTest(none_key=none_key):
                none_spec = copy.deepcopy(base_spec)
                none_spec["hw_overrides"] = {none_key: None}
                none_res = api_mod.evaluate_roofline_spec(none_spec)
                self._assert_close(none_res.symbols["ICI_LATENCY_US"], 1.0)
                self.assertNotIn("BW_ICI_FLAT", none_res.symbols)
                self.assertEqual(
                    none_res.engine_spec["modeling_conventions"]
                    ["pricing_model"],
                    "first_principles_roofline",
                )

        # Zero ici_latency_us sets ICI_LATENCY_US=0.0 and keeps first_principles_roofline.
        zero_lat_spec = copy.deepcopy(base_spec)
        zero_lat_spec["hw_overrides"] = {"ici_latency_us": 0.0}
        zero_lat_res = api_mod.evaluate_roofline_spec(zero_lat_spec)
        self._assert_close(zero_lat_res.symbols["ICI_LATENCY_US"], 0.0)
        self.assertEqual(
            zero_lat_res.engine_spec["modeling_conventions"]["pricing_model"],
            "first_principles_roofline",
        )

        # Invalid ici_latency_us / ici_flat_bw_gbs_per_device values raise ValueError.
        for key, bad_vals in (
            ("ici_latency_us", (True, -1.0, float("nan"), float("inf"))),
            ("ici_flat_bw_gbs_per_device", (True, 0.0, -5.0, float("nan"),
                                            float("inf"))),
        ):
            for bad_val in bad_vals:
                with self.subTest(key=key, bad_val=bad_val):
                    bad_spec = copy.deepcopy(base_spec)
                    bad_spec["hw_overrides"] = {key: bad_val}
                    with self.assertRaises(ValueError):
                        api_mod.evaluate_roofline_spec(bad_spec)

        # 2. Alias ici_latency_us_per_hop in hw_overrides & backend_options applies cleanly in engine and cli.py.
        alias_lat_spec = copy.deepcopy(base_spec)
        alias_lat_spec["hw_overrides"] = {"ici_latency_us_per_hop": 2.5}
        alias_lat_res = api_mod.evaluate_roofline_spec(alias_lat_spec)
        self._assert_close(alias_lat_res.symbols["ICI_LATENCY_US"], 2.5)
        self.assertEqual(
            alias_lat_res.engine_spec["modeling_conventions"]["pricing_model"],
            "roofline_with_link_latency",
        )
        alias_lat_payload = cli_mod.build_agent_result_payload(
            spec_dict=alias_lat_spec,
            roofline_payload=alias_lat_res.native_result,
            artifacts=["/tmp/roofline_data.json"],
        )
        self.assertIn(
            "ICI_LATENCY_US: caller/KB override (ici_latency_us_per_hop=2.5)",
            "\n".join(alias_lat_payload["hardware"]["sources"]),
        )

        bo_lat_spec = copy.deepcopy(base_spec)
        bo_lat_spec["backend_options"] = {
            "analytic_roofline": {
                "hardware_overrides": {
                    "ici_latency_us": 2.5,
                    "ici_flat_bw_gbs_per_device": 150.0,
                }
            }
        }
        bo_lat_res = api_mod.evaluate_roofline_spec(bo_lat_spec)
        self._assert_close(bo_lat_res.symbols["ICI_LATENCY_US"], 2.5)
        self._assert_close(bo_lat_res.symbols["BW_ICI_FLAT"], 150.0)
        bo_lat_payload = cli_mod.build_agent_result_payload(
            spec_dict=bo_lat_spec,
            roofline_payload=bo_lat_res.native_result,
            artifacts=["/tmp/roofline_data.json"],
        )
        self.assertIn(
            "ICI_LATENCY_US: caller/KB override (ici_latency_us=2.5)",
            "\n".join(bo_lat_payload["hardware"]["sources"]),
        )

        # Path B evaluate_roofline handles hbm_capacity_gib_per_chip and ici_latency_us and strips assumptions.
        path_b_spec = _make_spec(
            "dense_70b",
            regime="decode",
            hardware_preset="tpu_v6e",
            parameters={
                "B": 16,
                "S_q": 1,
                "S": 1024,
                "TP": 8
            },
            hardware_overrides={
                "hbm_capacity_gib_per_chip": 256.0,
                "ici_latency_us": 2.5,
            },
        )
        path_b_wl = resolve_input_spec(path_b_spec)
        self._assert_close(path_b_wl.symbols["HBM_CAPACITY_GB"], 256.0)
        self._assert_close(path_b_wl.symbols["ICI_LATENCY_US"], 2.5)
        path_b_out = evaluate_roofline(path_b_spec)
        path_b_assumed = {
            a["symbol"]
            for a in path_b_out.get("hardware_assumptions", [])
        }
        self.assertNotIn("HBM_CAPACITY_GB", path_b_assumed)
        self.assertNotIn("ICI_LATENCY_US", path_b_assumed)

        # 3. Cross-layer precedence (including wrapped convention value dict).
        for conv_lat_val in (5.0, {"value": 5.0, "rationale": "x"}):
            with self.subTest(conv_lat_val=conv_lat_val):
                prec_spec = copy.deepcopy(base_spec)
                prec_spec["hw_overrides"] = {
                    "bf16_tflops_per_chip": 1200.0,
                    "ici_latency_us": 2.5,
                }
                prec_spec["backend_options"] = {
                    "analytic_roofline": {
                        "hardware_overrides": {
                            "peak_bf16_tflops_per_chip": 1400.0,
                        },
                        "conventions": {
                            "ici_latency_us_per_hop": conv_lat_val,
                        },
                    }
                }
                prec_res = api_mod.evaluate_roofline_spec(prec_spec)
                self._assert_close(prec_res.symbols["Peak_MXU_BF16"], 700.0)
                self._assert_close(prec_res.symbols["ICI_LATENCY_US"], 5.0)
                prec_payload = cli_mod.build_agent_result_payload(
                    spec_dict=prec_spec,
                    roofline_payload=prec_res.native_result,
                    artifacts=["/tmp/roofline_data.json"],
                )
                prec_sources = "\n".join(prec_payload["hardware"]["sources"])
                self.assertIn(
                    "Peak_MXU_BF16: caller/KB override (peak_bf16_tflops_per_chip=1400.0)",
                    prec_sources,
                )
                self.assertIn(
                    "ICI_LATENCY_US: caller/KB override (ici_latency_us_per_hop=5.0)",
                    prec_sources,
                )

        # 4. hbm_capacity_gib_per_chip rejects bool, <=0, nan, inf.
        for bad_cap in (True, 0.0, -5.0, float("nan"), float("inf")):
            with self.subTest(bad_cap=bad_cap):
                bad_cap_spec = copy.deepcopy(base_spec)
                bad_cap_spec["hw_overrides"] = {
                    "hbm_capacity_gib_per_chip": bad_cap
                }
                with self.assertRaises(ValueError):
                    api_mod.evaluate_roofline_spec(bad_cap_spec)

        # 5. serving_config.prompt_len rejects invalid values in decode and prefill, accepts positive ints.
        for regime in ("decode", "prefill"):
            ok_spec = copy.deepcopy(base_spec)
            ok_spec["regime"] = regime
            ok_spec["serving_config"] = {
                "batch_size": 16,
                "context_len": 2048,
                "prompt_len": 512,
            }
            ok_res = api_mod.evaluate_roofline_spec(ok_spec)
            self.assertEqual(int(ok_res.symbols["ISL"]), 512)

            for bad_pl in (-10, 0, True, False, 1.5, "abc"):
                with self.subTest(regime=regime, bad_prompt_len=bad_pl):
                    bad_pl_spec = copy.deepcopy(base_spec)
                    bad_pl_spec["regime"] = regime
                    bad_pl_spec["serving_config"] = {
                        "batch_size": 16,
                        "context_len": 2048,
                        "prompt_len": bad_pl,
                    }
                    with self.assertRaises(ValueError):
                        api_mod.evaluate_roofline_spec(bad_pl_spec)

    def test_direct_symbol_and_none_hw_override_precedence(self) -> None:
        """Regression tests for direct symbol vs rate overrides and Path B None filtering."""
        base_params, base_comps = fixtures.get_arch_fixture("llama3_8b")
        base_spec: dict[str, Any] = {
            "model": "custom",
            "model_overrides": {
                "name": "llama3_8b",
                **base_params,
            },
            "components": copy.deepcopy(base_comps),
            "hardware": "v7x_2x2x1",
            "regime": "decode",
            "parallelism": {
                "tp": 2,
                "ep": 1,
                "dp": 4
            },
            "serving_config": {
                "batch_size": 16,
                "context_len": 2048,
            },
        }

        # 1a. bf16_tflops_per_chip + explicit Peak_MXU_FP8 keeps Peak_MXU_FP8=2000.0.
        fp8_sym_spec = copy.deepcopy(base_spec)
        fp8_sym_spec["hw_overrides"] = {
            "bf16_tflops_per_chip": 1200.0,
            "Peak_MXU_FP8": 2000.0,
        }
        fp8_sym_res = api_mod.evaluate_roofline_spec(fp8_sym_spec)
        self._assert_close(fp8_sym_res.symbols["Peak_MXU_BF16"], 600.0)
        self._assert_close(fp8_sym_res.symbols["Peak_MXU_FP8"], 2000.0)
        fp8_sym_payload = cli_mod.build_agent_result_payload(
            spec_dict=fp8_sym_spec,
            roofline_payload=fp8_sym_res.native_result,
            artifacts=["/tmp/roofline_data.json"],
        )
        fp8_sym_sources = "\n".join(fp8_sym_payload["hardware"]["sources"])
        self.assertIn(
            "Peak_MXU_BF16: caller/KB override (bf16_tflops_per_chip=1200.0)",
            fp8_sym_sources,
        )
        self.assertIn(
            "Peak_MXU_FP8: caller/KB override (Peak_MXU_FP8=2000.0)",
            fp8_sym_sources,
        )

        # 1b. Cross-layer: higher layer bf16_tflops_per_chip overrides lower layer Peak_MXU_BF16.
        cross_spec = copy.deepcopy(base_spec)
        cross_spec["hw_overrides"] = {"Peak_MXU_BF16": 500.0}
        cross_spec["backend_options"] = {
            "analytic_roofline": {
                "hardware_overrides": {
                    "bf16_tflops_per_chip": 1200.0,
                }
            }
        }
        cross_res = api_mod.evaluate_roofline_spec(cross_spec)
        self._assert_close(cross_res.symbols["Peak_MXU_BF16"], 600.0)
        cross_payload = cli_mod.build_agent_result_payload(
            spec_dict=cross_spec,
            roofline_payload=cross_res.native_result,
            artifacts=["/tmp/roofline_data.json"],
        )
        self.assertIn(
            "Peak_MXU_BF16: caller/KB override (bf16_tflops_per_chip=1200.0)",
            "\n".join(cross_payload["hardware"]["sources"]),
        )

        # 2. Same-layer direct symbol beats rate key regardless of dict insertion order.
        for same_layer_ov in (
            {
                "Peak_MXU_BF16": 500.0,
                "bf16_tflops_per_chip": 1200.0
            },
            {
                "bf16_tflops_per_chip": 1200.0,
                "Peak_MXU_BF16": 500.0
            },
        ):
            with self.subTest(same_layer_ov=same_layer_ov):
                attr = efficiency_mod.resolve_hw_override_attribution(
                    same_layer_ov)
                self.assertEqual(attr.get("Peak_MXU_BF16"),
                                 ("Peak_MXU_BF16", 500.0))
                same_spec = copy.deepcopy(base_spec)
                same_spec["hw_overrides"] = same_layer_ov
                same_res = api_mod.evaluate_roofline_spec(same_spec)
                self._assert_close(same_res.symbols["Peak_MXU_BF16"], 500.0)
                same_payload = cli_mod.build_agent_result_payload(
                    spec_dict=same_spec,
                    roofline_payload=same_res.native_result,
                    artifacts=["/tmp/roofline_data.json"],
                )
                self.assertIn(
                    "Peak_MXU_BF16: caller/KB override (Peak_MXU_BF16=500.0)",
                    "\n".join(same_payload["hardware"]["sources"]),
                )

        # 3. Path B: None direct symbol with rate override does not drop required parameter.
        path_b_wl = resolve_input_spec(
            _make_spec(
                "dense_70b",
                regime="decode",
                hardware_preset="tpu_v6e",
                parameters={
                    "B": 16,
                    "S_q": 1,
                    "S": 1024,
                    "TP": 8
                },
                hardware_overrides={
                    "Peak_MXU_FP8": None,
                    "fp8_tflops_per_chip": 3000.0,
                },
            ))
        self._assert_close(path_b_wl.symbols["Peak_MXU_FP8"], 3000.0)

        # 4. Direct ICI_LATENCY_US and BW_ICI_FLAT respect tier & layer precedence.
        lat_cross_spec = copy.deepcopy(base_spec)
        lat_cross_spec["hw_overrides"] = {"ici_latency_us": 2.5}
        lat_cross_spec["backend_options"] = {
            "analytic_roofline": {
                "hardware_overrides": {
                    "ICI_LATENCY_US": 5.0
                }
            }
        }
        lat_cross_res = api_mod.evaluate_roofline_spec(lat_cross_spec)
        self._assert_close(lat_cross_res.symbols["ICI_LATENCY_US"], 5.0)
        self.assertEqual(
            lat_cross_res.engine_spec["modeling_conventions"]["pricing_model"],
            "roofline_with_link_latency",
        )
        lat_cross_payload = cli_mod.build_agent_result_payload(
            spec_dict=lat_cross_spec,
            roofline_payload=lat_cross_res.native_result,
            artifacts=["/tmp/roofline_data.json"],
        )
        self.assertIn(
            "ICI_LATENCY_US: caller/KB override (ICI_LATENCY_US=5.0)",
            "\n".join(lat_cross_payload["hardware"]["sources"]),
        )

        lat_same_spec = copy.deepcopy(base_spec)
        lat_same_spec["hw_overrides"] = {
            "ici_latency_us": 0.0,
            "ICI_LATENCY_US": 5.0,
        }
        lat_same_res = api_mod.evaluate_roofline_spec(lat_same_spec)
        self._assert_close(lat_same_res.symbols["ICI_LATENCY_US"], 5.0)
        self.assertEqual(
            lat_same_res.engine_spec["modeling_conventions"]["pricing_model"],
            "roofline_with_link_latency",
        )

        flat_same_spec = copy.deepcopy(base_spec)
        flat_same_spec["hw_overrides"] = {
            "ici_flat_bw_gbs_per_device": 150.0,
            "BW_ICI_FLAT": 200.0,
        }
        flat_same_res = api_mod.evaluate_roofline_spec(flat_same_spec)
        self._assert_close(flat_same_res.symbols["BW_ICI_FLAT"], 200.0)
        self.assertEqual(
            flat_same_res.engine_spec["modeling_conventions"]
            ["ici_bandwidth_model"],
            "flat_per_device",
        )

        lat_rev_spec = copy.deepcopy(base_spec)
        lat_rev_spec["hw_overrides"] = {"ICI_LATENCY_US": 5.0}
        lat_rev_spec["backend_options"] = {
            "analytic_roofline": {
                "hardware_overrides": {
                    "ici_latency_us": 2.5
                }
            }
        }
        lat_rev_res = api_mod.evaluate_roofline_spec(lat_rev_spec)
        self._assert_close(lat_rev_res.symbols["ICI_LATENCY_US"], 2.5)

        # 5. ici_flat_bw_gbs_per_device maps to BW_ICI_FLAT in attribution across layers.
        self.assertEqual(
            efficiency_mod.resolve_hw_override_attribution({
                "ici_flat_bw_gbs_per_device":
                300.0
            }).get("BW_ICI_FLAT"),
            ("ici_flat_bw_gbs_per_device", 300.0),
        )
        l1_flat = {"BW_ICI_FLAT": 200.0}
        l2_flat = {"ici_flat_bw_gbs_per_device": 300.0}
        self._assert_close(
            efficiency_mod.apply_hw_override_layers((l1_flat, l2_flat),
                                                    {})["BW_ICI_FLAT"],
            300.0,
        )
        self.assertEqual(
            efficiency_mod.resolve_hw_override_attribution(
                l1_flat, l2_flat).get("BW_ICI_FLAT"),
            ("ici_flat_bw_gbs_per_device", 300.0),
        )

        # 6. Direct hardware symbol overrides reject non-numeric/bool/non-finite/non-positive
        # values in both Path A and Path B, while Peak_MXU_FP8 and ICI_LATENCY_US allow 0.0.
        for bad_sym in ("Peak_MXU_BF16", "BW_HBM", "HBM_CAPACITY_GB"):
            for bad_val in (
                    0.0,
                    -5.0,
                    float("nan"),
                    float("inf"),
                    True,
                    "not_a_number",
                {
                    "value": 500.0
                },
            ):
                with self.subTest(bad_sym=bad_sym, bad_val=bad_val):
                    bad_a = copy.deepcopy(base_spec)
                    bad_a["hw_overrides"] = {bad_sym: bad_val}
                    with self.assertRaises(ValueError):
                        api_mod.evaluate_roofline_spec(bad_a)

                    with self.assertRaises(ValueError):
                        resolve_input_spec(
                            _make_spec(
                                "dense_70b",
                                regime="decode",
                                hardware_preset="tpu_v6e",
                                parameters={
                                    "B": 16,
                                    "S_q": 1,
                                    "S": 1024,
                                    "TP": 8
                                },
                                hardware_overrides={bad_sym: bad_val},
                            ))

        zero_ok_a = copy.deepcopy(base_spec)
        zero_ok_a["hw_overrides"] = {
            "Peak_MXU_FP8": 0.0,
            "ICI_LATENCY_US": 0.0,
        }
        zero_res_a = api_mod.evaluate_roofline_spec(zero_ok_a)
        self._assert_close(zero_res_a.symbols["Peak_MXU_FP8"], 0.0)
        self._assert_close(zero_res_a.symbols["ICI_LATENCY_US"], 0.0)
        zero_res_b = resolve_input_spec(
            _make_spec(
                "dense_70b",
                regime="decode",
                hardware_preset="tpu_v6e",
                parameters={
                    "B": 16,
                    "S_q": 1,
                    "S": 1024,
                    "TP": 8
                },
                hardware_overrides={
                    "Peak_MXU_FP8": 0.0,
                    "ICI_LATENCY_US": 0.0,
                },
            ))
        self._assert_close(zero_res_b.symbols["Peak_MXU_FP8"], 0.0)
        self._assert_close(zero_res_b.symbols["ICI_LATENCY_US"], 0.0)

        # 7. Attribution ignores invalid non-numeric / bool / wrapped direct symbol values,
        # and cli.py unwraps convention dict entries only from backend_options.analytic_roofline.
        bad_attr = efficiency_mod.resolve_hw_override_attribution({
            "bf16_tflops_per_chip":
            1200.0,
            "Peak_MXU_BF16":
            "not_a_number",
            "ICI_LATENCY_US":
            True,
            "BW_HBM": {
                "value": 500.0
            },
            "BW_ICI":
            float("nan"),
        })
        self.assertEqual(
            bad_attr.get("Peak_MXU_BF16"),
            ("bf16_tflops_per_chip", 1200.0),
        )
        self.assertNotIn("ICI_LATENCY_US", bad_attr)
        self.assertNotIn("BW_HBM", bad_attr)
        self.assertNotIn("BW_ICI", bad_attr)

        conv_wrap_spec = copy.deepcopy(base_spec)
        conv_wrap_spec["backend_options"] = {
            "other_backend": {
                "hardware_overrides": {
                    "bf16_tflops_per_chip": 9999.0
                }
            },
            "analytic_roofline": {
                "modeling_conventions": {
                    "pricing_model": "roofline_with_link_latency",
                    "ici_latency_us_per_hop": {
                        "value": 3.5,
                        "rationale": "measured"
                    },
                }
            },
        }
        conv_wrap_res = api_mod.evaluate_roofline_spec(conv_wrap_spec)
        self._assert_close(conv_wrap_res.symbols["ICI_LATENCY_US"], 3.5)
        conv_wrap_payload = cli_mod.build_agent_result_payload(
            spec_dict=conv_wrap_spec,
            roofline_payload=conv_wrap_res.native_result,
            artifacts=["/tmp/roofline_data.json"],
        )
        conv_wrap_sources = "\n".join(conv_wrap_payload["hardware"]["sources"])
        self.assertIn(
            "ICI_LATENCY_US: caller/KB override (ici_latency_us_per_hop=3.5)",
            conv_wrap_sources,
        )
        self.assertNotIn("9999.0", conv_wrap_sources)

    def test_direct_ici_symbol_override_isolation_and_convention_validation(
        self, ) -> None:
        """Verifies direct ICI_LATENCY_US/BW_ICI_FLAT isolation and numeric validation."""
        base_params, base_comps = fixtures.get_arch_fixture("llama3_8b")
        base_spec: dict[str, Any] = {
            "model": "custom",
            "model_overrides": {
                "name": "llama3_8b",
                **base_params,
            },
            "components": copy.deepcopy(base_comps),
            "hardware": "v7x_2x2x1",
            "regime": "decode",
            "parallelism": {
                "tp": 2,
                "ep": 1,
                "dp": 2,
                "pp": 2,
            },
            "serving_config": {
                "batch_size": 16,
                "context_len": 2048,
            },
        }

        # 1. Direct ICI_LATENCY_US without ici_latency_us does not leak
        # ici_latency_us_per_hop or enable latency on pp=2.
        base_res = api_mod.evaluate_roofline_spec(copy.deepcopy(base_spec))
        lat_only_spec = copy.deepcopy(base_spec)
        lat_only_spec["hw_overrides"] = {"ICI_LATENCY_US": 5.0}
        lat_only_res = api_mod.evaluate_roofline_spec(lat_only_spec)
        lat_only_conv = lat_only_res.engine_spec["modeling_conventions"]
        self.assertEqual(lat_only_conv["pricing_model"],
                         "first_principles_roofline")
        self.assertNotIn("ici_latency_us_per_hop", lat_only_conv)
        self._assert_close(
            lat_only_res.native_result["summary"]["total_comm_time_ms"],
            base_res.native_result["summary"]["total_comm_time_ms"],
        )

        # Pairing ICI_LATENCY_US=5.0 with pricing_model="roofline_with_link_latency"
        # applies 5.0 us consistently across collective and PP handoff latency.
        lat_paired_spec = copy.deepcopy(lat_only_spec)
        lat_paired_spec["backend_options"] = {
            "analytic_roofline": {
                "conventions": {
                    "pricing_model": "roofline_with_link_latency",
                }
            }
        }
        lat_paired_res = api_mod.evaluate_roofline_spec(lat_paired_spec)
        lat_explicit_spec = copy.deepcopy(base_spec)
        lat_explicit_spec["backend_options"] = {
            "analytic_roofline": {
                "conventions": {
                    "pricing_model": "roofline_with_link_latency",
                    "ici_latency_us_per_hop": 5.0,
                }
            }
        }
        lat_explicit_res = api_mod.evaluate_roofline_spec(lat_explicit_spec)
        self.assertGreater(
            lat_paired_res.native_result["summary"]["total_comm_time_ms"],
            base_res.native_result["summary"]["total_comm_time_ms"],
        )
        self._assert_close(
            lat_paired_res.native_result["summary"]["total_comm_time_ms"],
            lat_explicit_res.native_result["summary"]["total_comm_time_ms"],
        )

        # 2. Direct BW_ICI_FLAT without ici_flat_bw_gbs_per_device leaves
        # ici_bandwidth_model unset ("per_link") and omits ici_flat_bw_gbs_per_device.
        flat_only_spec = copy.deepcopy(base_spec)
        flat_only_spec["hw_overrides"] = {"BW_ICI_FLAT": 50.0}
        flat_only_res = api_mod.evaluate_roofline_spec(flat_only_spec)
        flat_only_conv = flat_only_res.engine_spec["modeling_conventions"]
        self.assertNotIn("ici_bandwidth_model", flat_only_conv)
        self.assertNotIn("ici_flat_bw_gbs_per_device", flat_only_conv)
        self._assert_close(
            flat_only_res.native_result["summary"]["total_comm_time_ms"],
            base_res.native_result["summary"]["total_comm_time_ms"],
        )

        # Pairing BW_ICI_FLAT=50.0 with ici_bandwidth_model="flat_per_device" applies 50.0.
        flat_paired_spec = copy.deepcopy(flat_only_spec)
        flat_paired_spec["backend_options"] = {
            "analytic_roofline": {
                "conventions": {
                    "ici_bandwidth_model": "flat_per_device",
                }
            }
        }
        flat_paired_res = api_mod.evaluate_roofline_spec(flat_paired_spec)
        flat_explicit_spec = copy.deepcopy(base_spec)
        flat_explicit_spec["backend_options"] = {
            "analytic_roofline": {
                "conventions": {
                    "ici_bandwidth_model": "flat_per_device",
                    "ici_flat_bw_gbs_per_device": 50.0,
                }
            }
        }
        flat_explicit_res = api_mod.evaluate_roofline_spec(flat_explicit_spec)
        self.assertNotAlmostEqual(
            flat_paired_res.native_result["summary"]["total_comm_time_ms"],
            base_res.native_result["summary"]["total_comm_time_ms"],
        )
        self._assert_close(
            flat_paired_res.native_result["summary"]["total_comm_time_ms"],
            flat_explicit_res.native_result["summary"]["total_comm_time_ms"],
        )

        # 3. parse_modeling_conventions and Path A conventions validate numeric bounds/types.
        zero_lat = conventions_mod.parse_modeling_conventions(
            {"ici_latency_us_per_hop": 0.0})
        self.assertIsInstance(zero_lat.ici_latency_us_per_hop, float)
        self._assert_close(zero_lat.ici_latency_us_per_hop, 0.0)
        int_lat = conventions_mod.parse_modeling_conventions(
            {"ici_latency_us_per_hop": 2})
        self.assertIsInstance(int_lat.ici_latency_us_per_hop, float)
        self._assert_close(int_lat.ici_latency_us_per_hop, 2.0)
        int_flat = conventions_mod.parse_modeling_conventions(
            {"ici_flat_bw_gbs_per_device": 50})
        self.assertIsInstance(int_flat.ici_flat_bw_gbs_per_device, float)
        self._assert_close(int_flat.ici_flat_bw_gbs_per_device, 50.0)

        for bad_lat in (-5.0, float("nan"), float("inf"), True,
                        "not_a_number"):
            with self.subTest(field="ici_latency_us_per_hop", bad_val=bad_lat):
                with self.assertRaises(ValueError):
                    conventions_mod.parse_modeling_conventions(
                        {"ici_latency_us_per_hop": bad_lat})
                bad_spec = copy.deepcopy(base_spec)
                bad_spec["backend_options"] = {
                    "analytic_roofline": {
                        "conventions": {
                            "ici_latency_us_per_hop": bad_lat,
                        }
                    }
                }
                with self.assertRaises(ValueError):
                    api_mod.evaluate_roofline_spec(bad_spec)

        for bad_flat in (0.0, -5.0, float("nan"), float("inf"), True,
                         "not_a_number"):
            with self.subTest(field="ici_flat_bw_gbs_per_device",
                              bad_val=bad_flat):
                with self.assertRaises(ValueError):
                    conventions_mod.parse_modeling_conventions(
                        {"ici_flat_bw_gbs_per_device": bad_flat})
                bad_spec = copy.deepcopy(base_spec)
                bad_spec["backend_options"] = {
                    "analytic_roofline": {
                        "conventions": {
                            "ici_flat_bw_gbs_per_device": bad_flat,
                        }
                    }
                }
                with self.assertRaises(ValueError):
                    api_mod.evaluate_roofline_spec(bad_spec)

    def test_hierarchical_ep_d2d_and_ici_factors_across_ep_degrees(
            self) -> None:
        """Verifies ICI-first (default) vs D2D-first (opt-in) EP factors across EP=2..32."""
        raw_vol = 24.0 * 1e9  # 24 GB per layer
        c_share = 2.0
        bw_link = 100.0
        num_axes = 2.0
        bidir = 1.0
        chip_ici_bw = bw_link * bidir * num_axes  # 200 GB/s unshared per chip
        bw_d2d = 600.0

        conv_ici = parse_modeling_conventions({
            "pricing_model":
            "first_principles_roofline",
        })
        conv_ici_explicit = parse_modeling_conventions({
            "pricing_model":
            "first_principles_roofline",
            "ep_hierarchical_order":
            "ici_first",
        })
        conv_d2d = parse_modeling_conventions({
            "pricing_model":
            "first_principles_roofline",
            "ep_hierarchical_order":
            "d2d_first",
        })
        self.assertEqual(conv_ici.ep_hierarchical_order, "ici_first")
        self.assertEqual(conv_ici_explicit.ep_hierarchical_order, "ici_first")
        self.assertEqual(conv_d2d.ep_hierarchical_order, "d2d_first")
        self.assertEqual(
            conv_ici_explicit.to_summary_dict()["ep_hierarchical_order"],
            "ici_first")
        self.assertEqual(conv_d2d.to_summary_dict()["ep_hierarchical_order"],
                         "d2d_first")

        for ep in (2, 4, 8, 16, 32):
            n_chips = ep / c_share
            symbols: dict[str, float | int] = {
                "EP": ep,
                "VOL": raw_vol,
                "BW_ICI": bw_link,
                "BW_D2D": bw_d2d,
                "ICI_AXES": num_axes,
                "ICI_DIRECTIONS_PER_AXIS": bidir,
                "ICI_LINK_SHARING": c_share,
            }
            for ctype in ("AllGather", "ReduceScatter"):
                with self.subTest(ep=ep, collective=ctype):
                    term_d2d = evaluate_comm_term(
                        CommTerm(
                            name=f"EP {ctype}",
                            collective_type=ctype,
                            axis="EP",
                            volume_formula="VOL",
                        ),
                        symbols,
                        conv_d2d,
                    )
                    expected_eff_bytes = raw_vol * (ep - 1.0) / ep
                    expected_d2d_first_ns = raw_vol * (
                        ((n_chips - 1.0) / n_chips) / chip_ici_bw +
                        ((c_share - 1.0) / ep) / bw_d2d)
                    self._assert_close(term_d2d.effective_comm_bytes,
                                       expected_eff_bytes,
                                       rel_tol=1e-12)
                    self._assert_close(term_d2d.bandwidth_time_ns,
                                       expected_d2d_first_ns,
                                       rel_tol=1e-12)

                    term_ici = evaluate_comm_term(
                        CommTerm(
                            name=f"EP {ctype}",
                            collective_type=ctype,
                            axis="EP",
                            volume_formula="VOL",
                        ),
                        symbols,
                        conv_ici,
                    )
                    expected_ici_first_ns = raw_vol * (
                        ((n_chips - 1.0) / ep) / (chip_ici_bw / c_share) +
                        ((c_share - 1.0) / c_share) / bw_d2d)
                    self._assert_close(term_ici.effective_comm_bytes,
                                       expected_eff_bytes,
                                       rel_tol=1e-12)
                    self._assert_close(term_ici.bandwidth_time_ns,
                                       expected_ici_first_ns,
                                       rel_tol=1e-12)
                    if ep == 2:
                        # Single chip (n_chips=1): zero ICI traffic, 0.5 D2D factor in both orders.
                        self._assert_close(term_d2d.bandwidth_time_ns,
                                           raw_vol * 0.5 / bw_d2d,
                                           rel_tol=1e-12)
                        self._assert_close(term_d2d.bandwidth_time_ns,
                                           term_ici.bandwidth_time_ns,
                                           rel_tol=1e-12)
                    else:
                        # Multi-chip: D2D-first avoids moving half the full tensor over D2D.
                        self.assertLess(term_d2d.bandwidth_time_ns,
                                        term_ici.bandwidth_time_ns)

        # Exact Qwen3.5 prefill_8k_dp_8ep_8 analytical identity under opt-in d2d_first
        # (24 GB * 60 layers = 5700.0 ms) vs default ici_first (6600.0 ms).
        qwen_sym: dict[str, float | int] = {
            "EP": 8,
            "VOL": 24.0 * 1e9,
            "BW_ICI": 100.0,
            "BW_D2D": 600.0,
            "ICI_AXES": 2.0,
            "ICI_DIRECTIONS_PER_AXIS": 1.0,
            "ICI_LINK_SHARING": 2.0,
        }
        qwen_term_d2d = evaluate_comm_term(
            CommTerm(
                name="Qwen3.5 EP AllGather (d2d_first)",
                collective_type="AllGather",
                axis="EP",
                volume_formula="VOL",
                num_calls=60.0,
            ),
            qwen_sym,
            conv_d2d,
        )
        self._assert_close(qwen_term_d2d.bandwidth_time_ns / 1e6,
                           5700.0,
                           rel_tol=1e-12)
        qwen_term_ici = evaluate_comm_term(
            CommTerm(
                name="Qwen3.5 EP AllGather (ici_first default)",
                collective_type="AllGather",
                axis="EP",
                volume_formula="VOL",
                num_calls=60.0,
            ),
            qwen_sym,
            conv_ici,
        )
        self._assert_close(qwen_term_ici.bandwidth_time_ns / 1e6,
                           6600.0,
                           rel_tol=1e-12)

        # AllReduce doubles both stages (2 * (EP - 1) / EP total volume) under both orders
        for order_label, order_conv in (("ici_first", conv_ici), ("d2d_first",
                                                                  conv_d2d)):
            with self.subTest(allreduce_order=order_label):
                ar_term = evaluate_comm_term(
                    CommTerm(
                        name=f"EP AllReduce ({order_label})",
                        collective_type="AllReduce",
                        axis="EP",
                        volume_formula="VOL",
                    ),
                    qwen_sym,
                    order_conv,
                )
                ag_single = evaluate_comm_term(
                    CommTerm(
                        name=f"EP AllGather ({order_label})",
                        collective_type="AllGather",
                        axis="EP",
                        volume_formula="VOL",
                    ),
                    qwen_sym,
                    order_conv,
                )
                self._assert_close(ar_term.effective_comm_bytes,
                                   2.0 * ag_single.effective_comm_bytes,
                                   rel_tol=1e-12)
                self._assert_close(ar_term.bandwidth_time_ns,
                                   2.0 * ag_single.bandwidth_time_ns,
                                   rel_tol=1e-12)

        # AllToAll is invariant to ep_hierarchical_order and preserves shared per-core ICI BW
        a2a_d2d = evaluate_comm_term(
            CommTerm(
                name="EP AllToAll",
                collective_type="AllToAll",
                axis="EP",
                volume_formula="VOL",
            ),
            qwen_sym,
            conv_d2d,
        )
        a2a_ici = evaluate_comm_term(
            CommTerm(
                name="EP AllToAll",
                collective_type="AllToAll",
                axis="EP",
                volume_formula="VOL",
            ),
            qwen_sym,
            conv_ici,
        )
        # Bisection AllToAll over 4 chips (side=2 open mesh => bisect=0.5, ici_share=2 => 1/100) + D2D (1/8)/600
        expected_a2a_ns = (24.0 * 1e9) * (1.0 / 100.0 + (1.0 / 8.0) / 600.0)
        self._assert_close(a2a_d2d.bandwidth_time_ns,
                           expected_a2a_ns,
                           rel_tol=1e-12)
        self._assert_close(a2a_d2d.bandwidth_time_ns,
                           a2a_ici.bandwidth_time_ns,
                           rel_tol=1e-12)

        # Non-2 core sharing (c_share=4, EP=16, n_chips=4) preserves (EP-1)/EP volume
        c4_sym: dict[str, float | int] = {
            "EP": 16,
            "VOL": raw_vol,
            "BW_ICI": 100.0,
            "BW_D2D": 600.0,
            "ICI_AXES": 2.0,
            "ICI_DIRECTIONS_PER_AXIS": 1.0,
            "ICI_LINK_SHARING": 4.0,
        }
        c4_term = evaluate_comm_term(
            CommTerm(
                name="EP AllGather c4",
                collective_type="AllGather",
                axis="EP",
                volume_formula="VOL",
            ),
            c4_sym,
            conv_d2d,
        )
        self._assert_close(c4_term.effective_comm_bytes,
                           raw_vol * 15.0 / 16.0,
                           rel_tol=1e-12)
        self._assert_close(c4_term.bandwidth_time_ns,
                           raw_vol * ((3.0 / 4.0) / 200.0 +
                                      (3.0 / 16.0) / 600.0),
                           rel_tol=1e-12)

        # Single-core preset without BW_D2D or ICI_LINK_SHARING falls back cleanly
        single_core_sym: dict[str, float | int] = {
            "EP": 8,
            "VOL": raw_vol,
            "BW_ICI": 100.0,
            "ICI_AXES": 2.0,
            "ICI_DIRECTIONS_PER_AXIS": 1.0,
        }
        sc_term = evaluate_comm_term(
            CommTerm(
                name="EP AllGather single-core",
                collective_type="AllGather",
                axis="EP",
                volume_formula="VOL",
            ),
            single_core_sym,
            conv_d2d,
        )
        self._assert_close(sc_term.effective_comm_bytes,
                           raw_vol * 7.0 / 8.0,
                           rel_tol=1e-12)
        self._assert_close(sc_term.bandwidth_time_ns,
                           raw_vol * (7.0 / 8.0) / 200.0,
                           rel_tol=1e-12)

        # Invalid ep_hierarchical_order raises ValueError
        for bad_order in ("bad_order", "", None, 123, True):
            with self.subTest(bad_ep_hierarchical_order=bad_order):
                with self.assertRaises(ValueError):
                    parse_modeling_conventions(
                        {"ep_hierarchical_order": bad_order})

        # End-to-end RooflineCallSpec plumbing via backend_options.analytic_roofline.conventions
        base_params, base_comps = fixtures.get_arch_fixture("qwen3_5_397b")
        call_spec_base: dict[str, Any] = {
            "backend": "analytic_roofline",
            "model": "custom",
            "model_overrides": {
                "name": "qwen3_5_397b",
                **base_params,
            },
            "components": base_comps,
            "hardware": "v7x_2x2x1",
            "hw_overrides": {
                "ici_bw_gbs_per_link": 100.0,
                "d2d_bw_gbs": 600.0,
            },
            "regime": "decode",
            "parallelism": {
                "tp": 1,
                "ep": 8,
                "dp": 1,
                "attn_dp": 8,
                "ep_comm": "ag",
            },
            "serving_config": {
                "batch_size": 512,
                "context_len": 1024,
                "weight_dtype": "fp8",
                "kv_dtype": "fp8",
                "use_fp8_gemm": True,
                "ep_dispatch_dtype": "fp8",
                "ep_combine_dtype": "bf16",
            },
            "backend_options": {
                "analytic_roofline": {
                    "conventions": {
                        "pricing_model": "first_principles_roofline",
                        "ep_dispatch_collective": "all_gather",
                        "comm_compute_overlap": "none",
                    }
                }
            },
        }
        ir_ici = evaluate_to_roofline_ir(call_spec_base)
        call_spec_d2d = copy.deepcopy(call_spec_base)
        call_spec_d2d["backend_options"]["analytic_roofline"]["conventions"][
            "ep_hierarchical_order"] = "d2d_first"
        ir_d2d = evaluate_to_roofline_ir(call_spec_d2d)
        self._assert_close(ir_ici["summary"]["total_comm_time_ms"],
                           1.7301504,
                           rel_tol=1e-4)
        self._assert_close(ir_d2d["summary"]["total_comm_time_ms"],
                           1.4942208,
                           rel_tol=1e-4)
        self.assertLess(ir_d2d["summary"]["total_comm_time_ms"],
                        ir_ici["summary"]["total_comm_time_ms"])


if __name__ == "__main__":
    unittest.main()
