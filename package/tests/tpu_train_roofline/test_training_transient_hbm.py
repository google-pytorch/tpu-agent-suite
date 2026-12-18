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
"""Mutation-resistant tests for training per-GEMM transient activation HBM traffic."""

from __future__ import annotations

import math
import unittest
from typing import Any

from package.tests.tpu_train_roofline import RooflineImportGuard

_IMPORT_GUARD = RooflineImportGuard()
evaluate_roofline: Any = None


def setUpModule() -> None:
    global evaluate_roofline
    (api_mod, ) = _IMPORT_GUARD.enter("api")
    evaluate_roofline = api_mod.evaluate_roofline


def tearDownModule() -> None:
    _IMPORT_GUARD.exit()


def _single_component_spec(
    component_id: str,
    parameters: dict[str, Any],
    *,
    component_params: dict[str, Any] | None = None,
    conventions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    comp: dict[str, Any] = {
        "id": component_id.replace("/", "_"),
        "component": component_id,
        "layer_count": "1",
    }
    if component_params:
        comp["params"] = dict(component_params)
    spec: dict[str, Any] = {
        "regime": "training",
        "hardware_preset": "tpu_v7x",
        "parameters": dict(parameters),
        "components": [comp],
    }
    if conventions is not None:
        spec["modeling_conventions"] = dict(conventions)
    return spec


def _memory_bytes_by_class(res: dict[str, Any]) -> dict[str, float]:
    by_class: dict[str, float] = {}
    for mod in res["modules"]:
        for mt in mod["memory_terms"]:
            tc = mt["tensor_class"]
            by_class[tc] = by_class.get(tc, 0.0) + float(mt["value"])
    return by_class


class TrainingTransientHbmTest(unittest.TestCase):
    """Verifies per-GEMM transient activation HBM traffic across remat policies."""

    def _assert_close(self, actual: float, expected: float) -> None:
        self.assertTrue(
            math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-6),
            f"Expected {actual} to match {expected}",
        )

    def test_dense_ffn_full_custom_none_exact_and_no_double_count(
            self) -> None:
        params = {
            "B": 16,
            "S": 1024,
            "D": 4096,
            "F": 11008,
            "TP": 2,
            "DP": 1,
            "EP": 1,
            "FSDP": 4,
            "CP": 1,
            "PP": 1,
            "bytes_act": 2,
            "bytes_weight": 2,
            "bytes_grad": 2,
        }
        b_loc = 16 / 4  # B / (DP * EP * FSDP * CP)
        tok = b_loc * 1024
        ba = 2

        base_conv = {
            "swiglu_fused_in_vmem": True,
            "step_scope": "matmul_attention_collectives",
        }
        res_full = evaluate_roofline(
            _single_component_spec(
                "ffn/dense_ffn",
                params,
                conventions={
                    **base_conv,
                    "recompute": {
                        "policy": "full"
                    },
                    "recompute_ffn_down_projection": True,
                },
            ))
        res_mlpwi = evaluate_roofline(
            _single_component_spec(
                "ffn/dense_ffn",
                params,
                conventions={
                    **base_conv,
                    "recompute": {
                        "policy": "custom",
                        "saved_on_device": ["mlpwo"],
                        "offloaded_to_host": [],
                    },
                },
            ))
        res_none = evaluate_roofline(
            _single_component_spec(
                "ffn/dense_ffn",
                params,
                conventions={
                    **base_conv,
                    "recompute": {
                        "policy": "none"
                    },
                },
            ))

        bc_full = _memory_bytes_by_class(res_full)
        bc_mlpwi = _memory_bytes_by_class(res_mlpwi)
        bc_none = _memory_bytes_by_class(res_none)

        # Full remat: zero stash, all (8*D + 12*F/TP) bytes in transient activation
        self._assert_close(bc_full.get("activation_stash", 0.0), 0.0)
        exp_full = tok * (8 * 4096 + 12 * 11008 / 2) * ba
        self._assert_close(bc_full["activation"], exp_full)

        # Custom (mlpwi remat, mlpwo stashed): stash + transient = 7*D + 11*F/TP
        exp_mlpwi = tok * (7 * 4096 + 11 * 11008 / 2) * ba
        self._assert_close(
            bc_mlpwi["activation_stash"] + bc_mlpwi["activation"],
            exp_mlpwi,
        )
        self.assertGreater(bc_mlpwi["activation_stash"], 0.0)
        self.assertGreater(bc_mlpwi["activation"], 0.0)

        # None remat (both stashed): stash + transient = 6*D + 9*F/TP (zero double-count)
        exp_none = tok * (6 * 4096 + 9 * 11008 / 2) * ba
        self._assert_close(
            bc_none["activation_stash"] + bc_none["activation"],
            exp_none,
        )
        self.assertGreater(bc_none["activation_stash"], 0.0)
        self.assertGreater(bc_none["activation"], 0.0)

        # Strict monotonicity across remat policies on measured totals
        tot_full = bc_full.get("activation_stash", 0.0) + bc_full["activation"]
        tot_mlpwi = bc_mlpwi["activation_stash"] + bc_mlpwi["activation"]
        tot_none = bc_none["activation_stash"] + bc_none["activation"]
        self.assertGreater(tot_full, tot_mlpwi)
        self.assertGreater(tot_mlpwi, tot_none)

        # Megakernel unavoidable memory excludes transient activation class
        mk_full = res_full["summary"]["megakernel"]["unavoidable_memory"]
        self._assert_close(
            mk_full["memory_bytes"],
            bc_full["weight"] + bc_full["gradient"] +
            bc_full.get("activation_stash", 0.0),
        )
        self.assertLess(mk_full["memory_bytes"],
                        res_full["summary"]["total_hbm_bytes"])

    def test_dense_ffn_nongated_and_sequence_parallel(self) -> None:
        params = {
            "B": 8,
            "S": 512,
            "D": 2048,
            "F": 8192,
            "TP": 4,
            "DP": 1,
            "EP": 1,
            "FSDP": 2,
            "CP": 1,
            "PP": 1,
            "bytes_act": 2,
            "bytes_weight": 2,
            "bytes_grad": 2,
        }
        res = evaluate_roofline(
            _single_component_spec(
                "ffn/dense_ffn",
                params,
                component_params={"gated": False},
                conventions={
                    "recompute": {
                        "policy": "full"
                    },
                    "recompute_ffn_down_projection": True,
                    "tp_activation_sharding": "sequence_parallel",
                    "swiglu_fused_in_vmem": True,
                },
            ))
        bc = _memory_bytes_by_class(res)
        tok_dp = (8 / 2) * 512
        tok_sp = tok_dp / 4
        # Non-gated full remat: 8*D (SP-sharded) + (4*F + 4*F)/TP
        exp = (8 * tok_sp * 2048 + 8 * tok_dp * 8192 / 4) * 2
        self._assert_close(bc["activation"], exp)

    def test_moe_full_vs_none_monotonic_and_swiglu_toggle_effective(
            self) -> None:
        params = {
            "B": 16,
            "S": 512,
            "D": 2048,
            "E": 8,
            "K": 2,
            "F_expert": 1024,
            "E_shared": 1,
            "F_shared": 2048,
            "TP": 2,
            "DP": 1,
            "EP": 2,
            "FSDP": 2,
            "CP": 1,
            "PP": 1,
            "bytes_act": 2,
            "bytes_weight": 2,
            "bytes_grad": 2,
        }
        base_conv = {
            "swiglu_fused_in_vmem": True,
            "moe_permute_fused_in_vmem": True,
            "step_scope": "matmul_attention_collectives",
        }
        res_full = evaluate_roofline(
            _single_component_spec(
                "ffn/moe",
                params,
                conventions={
                    **base_conv,
                    "recompute": {
                        "policy": "full"
                    },
                    "recompute_ffn_down_projection": True,
                },
            ))
        res_none = evaluate_roofline(
            _single_component_spec(
                "ffn/moe",
                params,
                conventions={
                    **base_conv,
                    "recompute": {
                        "policy": "none"
                    },
                },
            ))
        bc_full = _memory_bytes_by_class(res_full)
        bc_none = _memory_bytes_by_class(res_none)

        self._assert_close(bc_full.get("activation_stash", 0.0), 0.0)
        tot_full = bc_full["activation"]
        tot_none = bc_none["activation_stash"] + bc_none["activation"]
        self.assertGreater(tot_full, tot_none)

        # Verify exact full-remat MoE formula
        dp_tok = (16 / (1 * 2 * 2 * 1)) * 512
        routed_tok = (16 / (1 * 2 * 1)) * 512
        exp_full = (8 * dp_tok * 2048 + 4 * dp_tok * 8 / 2 +
                    4 * routed_tok * 2 * 2048 /
                    (2 * 2) + 8 * dp_tok * 1 * 2048 + 12 *
                    (routed_tok * 2 * 1024 /
                     (2 * 2) + dp_tok * 1 * 2048 / 2)) * 2
        self._assert_close(tot_full, exp_full)

        # Verify swiglu_fused_in_vmem=False strictly increases HBM bytes
        res_unfused = evaluate_roofline(
            _single_component_spec(
                "ffn/moe",
                params,
                conventions={
                    "swiglu_fused_in_vmem": False,
                    "moe_permute_fused_in_vmem": True,
                    "step_scope": "full",
                    "recompute": {
                        "policy": "full"
                    },
                    "recompute_ffn_down_projection": True,
                },
            ))
        res_fused_full_scope = evaluate_roofline(
            _single_component_spec(
                "ffn/moe",
                params,
                conventions={
                    "swiglu_fused_in_vmem": True,
                    "moe_permute_fused_in_vmem": True,
                    "step_scope": "full",
                    "recompute": {
                        "policy": "full"
                    },
                    "recompute_ffn_down_projection": True,
                },
            ))
        self.assertGreater(
            res_unfused["summary"]["total_hbm_bytes"],
            res_fused_full_scope["summary"]["total_hbm_bytes"],
        )

        # Exact none-remat and custom saved_on_device subset checks (verifies
        # stash_mlpwo and stash_mlpwi subtraction without double-counting)
        exp_none = (6 * dp_tok * 2048 + 3 * dp_tok * 8 / 2 +
                    3 * routed_tok * 2 * 2048 /
                    (2 * 2) + 6 * dp_tok * 1 * 2048 + 9 *
                    (routed_tok * 2 * 1024 /
                     (2 * 2) + dp_tok * 1 * 2048 / 2)) * 2
        self._assert_close(tot_none, exp_none)

        res_save_wo = evaluate_roofline(
            _single_component_spec(
                "ffn/moe",
                params,
                conventions={
                    **base_conv,
                    "recompute": {
                        "policy": "custom",
                        "saved_on_device": ["moe_mlpwo"],
                    },
                },
            ))
        res_save_wi = evaluate_roofline(
            _single_component_spec(
                "ffn/moe",
                params,
                conventions={
                    **base_conv,
                    "recompute": {
                        "policy": "custom",
                        "saved_on_device": ["moe_mlpwi"],
                    },
                },
            ))
        bc_wo = _memory_bytes_by_class(res_save_wo)
        bc_wi = _memory_bytes_by_class(res_save_wi)
        tot_wo = bc_wo["activation_stash"] + bc_wo["activation"]
        tot_wi = bc_wi["activation_stash"] + bc_wi["activation"]
        exp_wo = (6 * dp_tok * 2048 + 3 * dp_tok * 8 / 2 +
                  4 * routed_tok * 2 * 2048 /
                  (2 * 2) + 7 * dp_tok * 1 * 2048 + 11 *
                  (routed_tok * 2 * 1024 /
                   (2 * 2) + dp_tok * 1 * 2048 / 2)) * 2
        exp_wi = (8 * dp_tok * 2048 + 4 * dp_tok * 8 / 2 +
                  3 * routed_tok * 2 * 2048 /
                  (2 * 2) + 7 * dp_tok * 1 * 2048 + 10 *
                  (routed_tok * 2 * 1024 /
                   (2 * 2) + dp_tok * 1 * 2048 / 2)) * 2
        self._assert_close(tot_wo, exp_wo)
        self._assert_close(tot_wi, exp_wi)
        self.assertGreater(tot_full, tot_wo)
        self.assertGreater(tot_full, tot_wi)
        self.assertGreater(tot_wo, tot_none)
        self.assertGreater(tot_wi, tot_none)

        no_shared = dict(params, E_shared=0, F_shared=0)
        res_no_shared = evaluate_roofline(
            _single_component_spec(
                "ffn/moe",
                no_shared,
                conventions={
                    **base_conv,
                    "recompute": {
                        "policy": "full"
                    },
                    "recompute_ffn_down_projection": True,
                },
            ))
        bc_ns = _memory_bytes_by_class(res_no_shared)
        exp_ns = (8 * dp_tok * 2048 + 4 * dp_tok * 8 / 2 +
                  4 * routed_tok * 2 * 2048 / (2 * 2) + 12 *
                  (routed_tok * 2 * 1024 / (2 * 2))) * 2
        self._assert_close(bc_ns["activation"], exp_ns)

    def test_attention_components_gqa_swa_mla_gdn_monotonic_and_exact(
            self) -> None:
        # GQA (standard, shared KV, and gated Q variants) + SWA
        attn_params = {
            "B": 8,
            "S": 1024,
            "W_swa": 256,
            "D": 4096,
            "H_q": 32,
            "H_kv": 8,
            "D_h": 128,
            "TP": 2,
            "DP": 1,
            "EP": 1,
            "FSDP": 2,
            "CP": 1,
            "PP": 1,
            "bytes_act": 2,
            "bytes_weight": 2,
            "bytes_grad": 2,
        }
        tok = (8 / 2) * 1024
        for comp_id in ("attention/gqa", "attention/swa"):
            with self.subTest(comp_id=comp_id):
                res_full = evaluate_roofline(
                    _single_component_spec(
                        comp_id,
                        attn_params,
                        conventions={"recompute": {
                            "policy": "full"
                        }},
                    ))
                res_qkv = evaluate_roofline(
                    _single_component_spec(
                        comp_id,
                        attn_params,
                        conventions={
                            "recompute": {
                                "policy": "custom",
                                "saved_on_device": ["qkv_proj"],
                            }
                        },
                    ))
                res_ctx = evaluate_roofline(
                    _single_component_spec(
                        comp_id,
                        attn_params,
                        conventions={
                            "recompute": {
                                "policy": "custom",
                                "saved_on_device": ["context"],
                            }
                        },
                    ))
                res_offload_inputs = evaluate_roofline(
                    _single_component_spec(
                        comp_id,
                        attn_params,
                        conventions={
                            "recompute": {
                                "policy": "custom",
                                "saved_on_device": [],
                                "offloaded_to_host": ["layer_inputs"],
                            }
                        },
                    ))
                res_none = evaluate_roofline(
                    _single_component_spec(
                        comp_id,
                        attn_params,
                        conventions={"recompute": {
                            "policy": "none"
                        }},
                    ))
                bc_full = _memory_bytes_by_class(res_full)
                bc_qkv = _memory_bytes_by_class(res_qkv)
                bc_ctx = _memory_bytes_by_class(res_ctx)
                bc_offload = _memory_bytes_by_class(res_offload_inputs)
                bc_none = _memory_bytes_by_class(res_none)
                exp_full = tok * (8 * 4096 + (16 * 32 + 16 * 8) * 128 / 2) * 2
                self._assert_close(bc_full["activation_stash"],
                                   tok * (2 * 4096) * 2)
                self._assert_close(
                    bc_full["activation"],
                    tok * (6 * 4096 + (16 * 32 + 16 * 8) * 128 / 2) * 2,
                )
                self._assert_close(
                    bc_qkv["activation_stash"],
                    tok * (2 * 4096 + (2 * 32 + 4 * 8) * 128 / 2) * 2,
                )
                self._assert_close(
                    bc_qkv["activation"],
                    tok * (5 * 4096 + (11 * 32 + 8 * 8) * 128 / 2) * 2,
                )
                self._assert_close(
                    bc_ctx["activation_stash"],
                    tok * (2 * 4096 + (2 * 32) * 128 / 2) * 2,
                )
                self._assert_close(
                    bc_ctx["activation"],
                    tok * (6 * 4096 + (14 * 32 + 16 * 8) * 128 / 2) * 2,
                )
                self._assert_close(bc_offload.get("activation_stash", 0.0),
                                   0.0)
                self._assert_close(bc_offload["activation"], exp_full)
                self._assert_close(
                    bc_none["activation_stash"],
                    tok * (4 * 4096 + (4 * 32 + 4 * 8) * 128 / 2) * 2,
                )
                self._assert_close(
                    bc_none["activation"],
                    tok * (2 * 4096 + (8 * 32 + 8 * 8) * 128 / 2) * 2,
                )
                tot_full = bc_full["activation_stash"] + bc_full["activation"]
                tot_qkv = bc_qkv["activation_stash"] + bc_qkv["activation"]
                tot_none = bc_none["activation_stash"] + bc_none["activation"]
                self.assertGreater(tot_full, tot_qkv)
                self.assertGreater(tot_qkv, tot_none)

        # GQA and SWA shared KV (attention_k_eq_v=True): test policy="full",
        # policy="none", and custom saved_on_device=["qkv_proj"] so
        # (2 * qkv_mult - stash_qkv) * kv_mult_int is exercised with stash_qkv=2
        for comp_id in ("attention/gqa", "attention/swa"):
            with self.subTest(comp_id=comp_id, attention_k_eq_v=True):
                res_k_eq_v = evaluate_roofline(
                    _single_component_spec(
                        comp_id,
                        attn_params,
                        component_params={"attention_k_eq_v": True},
                        conventions={"recompute": {
                            "policy": "full"
                        }},
                    ))
                res_k_eq_v_none = evaluate_roofline(
                    _single_component_spec(
                        comp_id,
                        attn_params,
                        component_params={"attention_k_eq_v": True},
                        conventions={"recompute": {
                            "policy": "none"
                        }},
                    ))
                res_k_eq_v_qkv = evaluate_roofline(
                    _single_component_spec(
                        comp_id,
                        attn_params,
                        component_params={"attention_k_eq_v": True},
                        conventions={
                            "recompute": {
                                "policy": "custom",
                                "saved_on_device": ["qkv_proj"],
                            }
                        },
                    ))
                bc_kev = _memory_bytes_by_class(res_k_eq_v)
                bc_kev_n = _memory_bytes_by_class(res_k_eq_v_none)
                bc_kev_q = _memory_bytes_by_class(res_k_eq_v_qkv)
                self._assert_close(bc_kev["activation_stash"],
                                   tok * (2 * 4096) * 2)
                self._assert_close(
                    bc_kev["activation"],
                    tok * (6 * 4096 + (16 * 32 + 8 * 8) * 128 / 2) * 2,
                )
                self._assert_close(
                    bc_kev_n["activation_stash"],
                    tok * (4 * 4096 + (4 * 32 + 2 * 8) * 128 / 2) * 2,
                )
                self._assert_close(
                    bc_kev_n["activation"],
                    tok * (2 * 4096 + (8 * 32 + 4 * 8) * 128 / 2) * 2,
                )
                self._assert_close(
                    bc_kev_q["activation_stash"],
                    tok * (2 * 4096 + (2 * 32 + 2 * 8) * 128 / 2) * 2,
                )
                self._assert_close(
                    bc_kev_q["activation"],
                    tok * (5 * 4096 + (11 * 32 + 4 * 8) * 128 / 2) * 2,
                )

        res_gated_q = evaluate_roofline(
            _single_component_spec(
                "attention/gqa",
                attn_params,
                component_params={"attn_output_gate": True},
                conventions={"recompute": {
                    "policy": "full"
                }},
            ))
        bc_gq = _memory_bytes_by_class(res_gated_q)
        self._assert_close(bc_gq["activation_stash"], tok * (2 * 4096) * 2)
        self._assert_close(
            bc_gq["activation"],
            tok * (6 * 4096 + (20 * 32 + 16 * 8) * 128 / 2) * 2,
        )

        # Gated-Q under policy="none" and custom saved_on_device=["qkv_proj"]
        # exercise stash_qkv * q_mult_int subtraction independently of stash_ctx
        res_gated_q_none = evaluate_roofline(
            _single_component_spec(
                "attention/gqa",
                attn_params,
                component_params={"attn_output_gate": True},
                conventions={"recompute": {
                    "policy": "none"
                }},
            ))
        bc_gqn = _memory_bytes_by_class(res_gated_q_none)
        self._assert_close(
            bc_gqn["activation_stash"],
            tok * (4 * 4096 + (6 * 32 + 4 * 8) * 128 / 2) * 2,
        )
        self._assert_close(
            bc_gqn["activation"],
            tok * (2 * 4096 + (9 * 32 + 8 * 8) * 128 / 2) * 2,
        )

        res_gated_q_qkv = evaluate_roofline(
            _single_component_spec(
                "attention/gqa",
                attn_params,
                component_params={"attn_output_gate": True},
                conventions={
                    "recompute": {
                        "policy": "custom",
                        "saved_on_device": ["qkv_proj"],
                    }
                },
            ))
        bc_gqq = _memory_bytes_by_class(res_gated_q_qkv)
        self._assert_close(
            bc_gqq["activation_stash"],
            tok * (2 * 4096 + (4 * 32 + 4 * 8) * 128 / 2) * 2,
        )
        self._assert_close(
            bc_gqq["activation"],
            tok * (5 * 4096 + (12 * 32 + 8 * 8) * 128 / 2) * 2,
        )

        # MLA (with Q-LoRA D_cq > 0, without Q-LoRA D_cq == 0, custom subset
        # monotonicity, and high-TP replicated full > none regression)
        mla_params = {
            "B": 8,
            "S": 1024,
            "D": 4096,
            "H_q": 32,
            "D_cq": 1536,
            "D_c": 512,
            "D_nope": 128,
            "D_rope": 64,
            "D_v": 128,
            "TP": 2,
            "DP": 1,
            "EP": 1,
            "FSDP": 2,
            "CP": 1,
            "PP": 1,
            "bytes_act": 2,
            "bytes_weight": 2,
            "bytes_grad": 2,
        }
        mla_full = evaluate_roofline(
            _single_component_spec(
                "attention/mla",
                mla_params,
                conventions={"recompute": {
                    "policy": "full"
                }},
            ))
        mla_none = evaluate_roofline(
            _single_component_spec(
                "attention/mla",
                mla_params,
                conventions={"recompute": {
                    "policy": "none"
                }},
            ))
        mla_save_kv = evaluate_roofline(
            _single_component_spec(
                "attention/mla",
                mla_params,
                conventions={
                    "recompute": {
                        "policy": "custom",
                        "saved_on_device": ["mla_kv"],
                    }
                },
            ))
        mla_save_kv_wa_offload_ctx = evaluate_roofline(
            _single_component_spec(
                "attention/mla",
                mla_params,
                conventions={
                    "recompute": {
                        "policy": "custom",
                        "saved_on_device": ["kv_wa_proj", "mla_kv"],
                        "offloaded_to_host": ["context"],
                    }
                },
            ))
        mla_save_q = evaluate_roofline(
            _single_component_spec(
                "attention/mla",
                mla_params,
                conventions={
                    "recompute": {
                        "policy": "custom",
                        "saved_on_device": ["q_proj"],
                    }
                },
            ))
        mla_save_ctx = evaluate_roofline(
            _single_component_spec(
                "attention/mla",
                mla_params,
                conventions={
                    "recompute": {
                        "policy": "custom",
                        "saved_on_device": ["context"],
                    }
                },
            ))
        mla_offload_inputs = evaluate_roofline(
            _single_component_spec(
                "attention/mla",
                mla_params,
                conventions={
                    "recompute": {
                        "policy": "custom",
                        "saved_on_device": [],
                        "offloaded_to_host": ["layer_inputs"],
                    }
                },
            ))
        bc_mf = _memory_bytes_by_class(mla_full)
        bc_mn = _memory_bytes_by_class(mla_none)
        bc_mc = _memory_bytes_by_class(mla_save_ctx)
        bc_mkv = _memory_bytes_by_class(mla_save_kv)
        bc_mkw = _memory_bytes_by_class(mla_save_kv_wa_offload_ctx)
        bc_mq = _memory_bytes_by_class(mla_save_q)
        bc_mo = _memory_bytes_by_class(mla_offload_inputs)
        tot_mf = bc_mf["activation_stash"] + bc_mf["activation"]
        tot_mn = bc_mn["activation_stash"] + bc_mn["activation"]
        tot_mkv = bc_mkv["activation_stash"] + bc_mkv["activation"]
        tot_mkw = bc_mkw["activation_stash"] + bc_mkw["activation"]
        tot_mq = bc_mq["activation_stash"] + bc_mq["activation"]
        exp_mf = tok * (8 * 4096 + 8 * (512 + 64) + 8 * 1536 + 32 *
                        (16 * 128 + 16 * 64 + 16 * 128) / 2) * 2
        exp_mkv = tok * (8 * 4096 + 6 * (512 + 64) + 8 * 1536 + 32 *
                         (16 * 128 + 16 * 64 + 16 * 128) / 2) * 2
        exp_mkw = tok * (8 * 4096 + 6 * (512 + 64) + 8 * 1536 + 32 *
                         (14 * 128 + 14 * 64 + 13 * 128) / 2) * 2
        exp_mq = tok * (7 * 4096 + 8 * (512 + 64) + 6 * 1536 + 32 *
                        (14 * 128 + 14 * 64 + 16 * 128) / 2) * 2
        self._assert_close(bc_mf["activation_stash"], tok * (2 * 4096) * 2)
        self._assert_close(
            bc_mf["activation"],
            tok * (6 * 4096 + 8 * (512 + 64) + 8 * 1536 + 32 *
                   (16 * 128 + 16 * 64 + 16 * 128) / 2) * 2,
        )
        self._assert_close(
            bc_mn["activation_stash"],
            tok * (2 * 4096 + 2 * (512 + 64) + 2 * 1536 + 32 *
                   (4 * 128 + 2 * 64 + 4 * 128) / 2) * 2,
        )
        self._assert_close(
            bc_mn["activation"],
            tok * (4 * 4096 + 4 * (512 + 64) + 4 * 1536 + 32 *
                   (8 * 128 + 10 * 64 + 8 * 128) / 2) * 2,
        )
        self._assert_close(
            bc_mc["activation_stash"],
            tok * (2 * 4096 + 32 * (2 * 128) / 2) * 2,
        )
        self._assert_close(
            bc_mc["activation"],
            tok * (6 * 4096 + 8 * (512 + 64) + 8 * 1536 + 32 *
                   (16 * 128 + 16 * 64 + 14 * 128) / 2) * 2,
        )
        self._assert_close(
            bc_mkv["activation_stash"],
            tok * (2 * 4096 + 2 * (512 + 64)) * 2,
        )
        self._assert_close(tot_mkv, exp_mkv)
        self._assert_close(
            bc_mkw["activation_stash"],
            tok * (2 * 4096 + 2 * (512 + 64) + 32 * (2 * 128 + 2 * 128) / 2) *
            2,
        )
        self._assert_close(tot_mkw, exp_mkw)
        self._assert_close(
            bc_mq["activation_stash"],
            tok * (2 * 4096 + 2 * 1536 + 32 * (2 * 128 + 2 * 64) / 2) * 2,
        )
        self._assert_close(tot_mq, exp_mq)
        self._assert_close(bc_mo.get("activation_stash", 0.0), 0.0)
        self._assert_close(bc_mo["activation"], exp_mf)
        self.assertLess(tot_mkv, tot_mf)
        self.assertGreater(tot_mkv, tot_mn)

        # MLA without Q-LoRA (D_cq=0) exact check
        mla_no_qlora = evaluate_roofline(
            _single_component_spec(
                "attention/mla",
                dict(mla_params, D_cq=0),
                conventions={"recompute": {
                    "policy": "full"
                }},
            ))
        bc_mnq = _memory_bytes_by_class(mla_no_qlora)
        self._assert_close(bc_mnq["activation_stash"], tok * (2 * 4096) * 2)
        self._assert_close(
            bc_mnq["activation"],
            tok * (6 * 4096 + 8 * (512 + 64) + 32 *
                   (16 * 128 + 16 * 64 + 16 * 128) / 2) * 2,
        )

        # MLA high-TP replicated regression: full must exceed none
        mla_hi_tp = dict(mla_params,
                         TP=16,
                         H_q=16,
                         D=2048,
                         D_cq=2048,
                         D_c=1024)
        bc_htf = _memory_bytes_by_class(
            evaluate_roofline(
                _single_component_spec(
                    "attention/mla",
                    mla_hi_tp,
                    conventions={"recompute": {
                        "policy": "full"
                    }},
                )))
        bc_htn = _memory_bytes_by_class(
            evaluate_roofline(
                _single_component_spec(
                    "attention/mla",
                    mla_hi_tp,
                    conventions={"recompute": {
                        "policy": "none"
                    }},
                )))
        self.assertGreater(
            bc_htf["activation_stash"] + bc_htf["activation"],
            bc_htn["activation_stash"] + bc_htn["activation"],
        )

        # GDN (with and without linear_attention_output_gate)
        gdn_params = {
            "B": 8,
            "S": 1024,
            "D": 4096,
            "H_k_lin": 16,
            "H_v_lin": 32,
            "D_k_lin": 128,
            "D_v_lin": 128,
            "TP": 2,
            "DP": 1,
            "EP": 1,
            "FSDP": 2,
            "CP": 1,
            "PP": 1,
            "bytes_act": 2,
            "bytes_weight": 2,
            "bytes_grad": 2,
        }
        gdn_full = evaluate_roofline(
            _single_component_spec(
                "attention/gdn",
                gdn_params,
                conventions={
                    "recompute": {
                        "policy": "full"
                    },
                    "linear_attention_output_gate": True,
                },
            ))
        gdn_none = evaluate_roofline(
            _single_component_spec(
                "attention/gdn",
                gdn_params,
                conventions={
                    "recompute": {
                        "policy": "none"
                    },
                    "linear_attention_output_gate": True,
                },
            ))
        gdn_nogate = evaluate_roofline(
            _single_component_spec(
                "attention/gdn",
                gdn_params,
                conventions={
                    "recompute": {
                        "policy": "full"
                    },
                    "linear_attention_output_gate": False,
                },
            ))
        gdn_custom_offload_inputs = evaluate_roofline(
            _single_component_spec(
                "attention/gdn",
                gdn_params,
                conventions={
                    "recompute": {
                        "policy": "custom",
                        "saved_on_device": [],
                        "offloaded_to_host": ["layer_inputs"],
                    },
                    "linear_attention_output_gate": True,
                },
            ))
        gdn_custom_save_proj_offload_inputs = evaluate_roofline(
            _single_component_spec(
                "attention/gdn",
                gdn_params,
                conventions={
                    "recompute": {
                        "policy": "custom",
                        "saved_on_device": ["gdn_proj"],
                        "offloaded_to_host": ["layer_inputs"],
                    },
                    "linear_attention_output_gate": True,
                },
            ))
        gdn_custom_offload_proj = evaluate_roofline(
            _single_component_spec(
                "attention/gdn",
                gdn_params,
                conventions={
                    "recompute": {
                        "policy": "custom",
                        "saved_on_device": [],
                        "offloaded_to_host": ["gdn_proj"],
                    },
                    "linear_attention_output_gate": True,
                },
            ))
        bc_gf = _memory_bytes_by_class(gdn_full)
        bc_gn = _memory_bytes_by_class(gdn_none)
        bc_gng = _memory_bytes_by_class(gdn_nogate)
        bc_goi = _memory_bytes_by_class(gdn_custom_offload_inputs)
        bc_gsp = _memory_bytes_by_class(gdn_custom_save_proj_offload_inputs)
        bc_gop = _memory_bytes_by_class(gdn_custom_offload_proj)
        proj_gated = 2 * 16 * 128 + 3 * 32 * 128 + 2 * 32
        proj_nogate = 2 * 16 * 128 + 2 * 32 * 128 + 2 * 32
        self._assert_close(bc_gf["activation_stash"], tok * (2 * 4096) * 2)
        self._assert_close(
            bc_gf["activation"],
            tok * (6 * 4096 + 4 * proj_gated / 2) * 2,
        )
        self._assert_close(
            bc_gn["activation_stash"],
            tok * (2 * 4096 + 2 * proj_gated / 2) * 2,
        )
        self._assert_close(
            bc_gn["activation"],
            tok * (4 * 4096 + 1 * proj_gated / 2) * 2,
        )
        self._assert_close(bc_gng["activation_stash"], tok * (2 * 4096) * 2)
        self._assert_close(
            bc_gng["activation"],
            tok * (6 * 4096 + 4 * proj_nogate / 2) * 2,
        )
        # Custom policy & offload combinations for stash_d and stash_proj
        self._assert_close(bc_goi.get("activation_stash", 0.0), 0.0)
        self._assert_close(
            bc_goi["activation"],
            tok * (8 * 4096 + 4 * proj_gated / 2) * 2,
        )
        self._assert_close(
            bc_gsp["activation_stash"],
            tok * (2 * proj_gated / 2) * 2,
        )
        self._assert_close(
            bc_gsp["activation"],
            tok * (6 * 4096 + 1 * proj_gated / 2) * 2,
        )
        self._assert_close(bc_gop["activation_stash"], tok * (2 * 4096) * 2)
        self._assert_close(
            bc_gop["activation"],
            tok * (4 * 4096 + 3 * proj_gated / 2) * 2,
        )

    def test_lm_head_scales_with_remat_multiplier(self) -> None:
        params = {
            "B": 8,
            "S": 1024,
            "D": 4096,
            "V": 32768,
            "TP": 2,
            "DP": 1,
            "EP": 1,
            "FSDP": 2,
            "CP": 1,
            "PP": 1,
            "bytes_act": 2,
            "bytes_weight": 2,
            "bytes_grad": 2,
        }
        tok = (8 / 2) * 1024
        res_no_remat = evaluate_roofline(
            _single_component_spec(
                "head/lm_head",
                params,
                conventions={"recompute_lm_head": False},
            ))
        res_remat = evaluate_roofline(
            _single_component_spec(
                "head/lm_head",
                params,
                conventions={"recompute_lm_head": True},
            ))
        bc_no = _memory_bytes_by_class(res_no_remat)
        bc_yes = _memory_bytes_by_class(res_remat)
        base_io = tok * (4096 + 32768 / 2) * 2
        # Unavoidable I/O stays fixed at 2x regardless of recompute_lm_head
        self._assert_close(bc_no["io"], 2 * base_io)
        self._assert_close(bc_yes["io"], 2 * base_io)
        # Extra backward/remat passes are transient activation traffic
        self._assert_close(bc_no["activation"], 1 * base_io)
        self._assert_close(bc_yes["activation"], 2 * base_io)
        self._assert_close(bc_no["io"] + bc_no["activation"], 3 * base_io)
        self._assert_close(bc_yes["io"] + bc_yes["activation"], 4 * base_io)
        # Megakernel unavoidable memory excludes transient activation class
        mk_no = res_no_remat["summary"]["megakernel"]["unavoidable_memory"]
        mk_yes = res_remat["summary"]["megakernel"]["unavoidable_memory"]
        self._assert_close(
            mk_no["memory_bytes"],
            bc_no["weight"] + bc_no["gradient"] + bc_no["io"],
        )
        self._assert_close(
            mk_yes["memory_bytes"],
            bc_yes["weight"] + bc_yes["gradient"] + bc_yes["io"],
        )


if __name__ == "__main__":
    unittest.main()
