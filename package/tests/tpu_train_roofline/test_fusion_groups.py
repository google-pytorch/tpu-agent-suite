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
"""Tests for declarative fusion_groups, exact op-DAG accounting, and MIP API."""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
import unittest
from typing import Any

from package.tests.tpu_train_roofline import RooflineImportGuard, fixtures

_IMPORT_GUARD = RooflineImportGuard()
api_mod: Any = None
call_spec_mod: Any = None
cli_mod: Any = None
op_table_mod: Any = None
FusionPolicy: Any = None
FusionValidationError: Any = None


def setUpModule() -> None:
    global api_mod, call_spec_mod, cli_mod, op_table_mod
    global FusionPolicy, FusionValidationError
    api_mod, call_spec_mod, cli_mod, op_table_mod = _IMPORT_GUARD.enter(
        "api",
        "call_spec",
        "cli",
        "op_table",
    )
    FusionPolicy = api_mod.FusionPolicy
    FusionValidationError = api_mod.FusionValidationError


def tearDownModule() -> None:
    _IMPORT_GUARD.exit()


def _gqa_dense_spec(
    *,
    regime: str = "decode",
    tp: int = 1,
    batch_size: int = 32,
    context_len: int = 4096,
    prompt_len: int = 512,
) -> dict[str, Any]:
    srv: dict[str, Any] = {
        "batch_size": batch_size,
        "context_len": context_len,
        "weight_dtype": "bf16",
        "kv_dtype": "bf16",
    }
    if regime == "prefill":
        srv["prompt_len"] = prompt_len
        srv["active_tokens"] = prompt_len
    return {
        "model":
        "custom",
        "tpu": {
            "accelerator_type": "tpu7x-8",
            "topology": "2x2x2"
        },
        "regime":
        regime,
        "components": [
            {
                "id": "attn",
                "component": "attention/gqa",
                "layer_count": "L"
            },
            {
                "id": "ffn",
                "component": "ffn/dense_ffn",
                "layer_count": "L"
            },
            {
                "id": "norm",
                "component": "norm/rmsnorm",
                "layer_count": "L"
            },
        ],
        "model_overrides": {
            "name": "test-gqa-dense",
            "num_layers": 16,
            "hidden_dim": 4096,
            "dense_ffn_hidden_dim": 14336,
            "vocab_size": 32000,
            "num_q_heads": 32,
            "num_kv_heads": 8,
            "head_dim": 128,
        },
        "parallelism": {
            "tp": tp,
            "dp": max(1, 8 // tp),
        },
        "serving_config":
        srv,
    }


def _mla_moe_spec(*, ep: bool = True, tp: int = 1) -> dict[str, Any]:
    return {
        "model":
        "custom",
        "tpu": {
            "accelerator_type": "tpu7x-8",
            "topology": "2x2x2"
        },
        "regime":
        "decode",
        "components": [
            {
                "id": "idx",
                "component": "attention/dsa_indexer",
                "layer_count": "L_dsa"
            },
            {
                "id": "attn",
                "component": "attention/mla",
                "layer_count": "L"
            },
            {
                "id": "dense",
                "component": "ffn/dense_ffn",
                "layer_count": "L_dense"
            },
            {
                "id": "moe",
                "component": "ffn/moe",
                "layer_count": "L_moe"
            },
            {
                "id": "norm",
                "component": "norm/rmsnorm",
                "layer_count": "L"
            },
        ],
        "model_overrides": {
            "name": "test-mla-moe",
            "num_layers": 12,
            "first_k_dense_replace": 2,
            "hidden_dim": 6144,
            "dense_ffn_hidden_dim": 12288,
            "vocab_size": 154880,
            "num_q_heads": 64,
            "q_lora_rank": 2048,
            "kv_compressed_dim": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "num_experts": 64,
            "top_k": 4,
            "expert_hidden_dim": 2048,
            "num_shared_experts": 1,
            "shared_expert_hidden_dim": 2048,
            "indexer_layers": 4,
            "indexer_freq": 3,
            "indexer_offset": 2,
            "indexer_heads": 32,
            "indexer_head_dim": 128,
            "indexer_topk": 2048,
        },
        "parallelism": {
            "tp": tp,
            "dp": 8,
            "ep": ep,
            "ep_comm": "hierarchical_ag",
        },
        "serving_config": {
            "batch_size": 256,
            "context_len": 4096,
            "weight_dtype": "fp8",
            "kv_dtype": "fp8",
            "mla_absorb_decode": True,
        },
    }


class FusionGroupsTest(unittest.TestCase):
    """Verifies exact hyperedge accounting, invariants, validation, and MIP API."""

    def test_singleton_partition_equals_f1_unfused(self) -> None:
        """Singleton partition produces 0.0% delta vs F1 unfused across GQA/MLA/Dense/MoE."""
        for label, spec in (
            ("gqa_decode_tp1", _gqa_dense_spec(regime="decode", tp=1)),
            ("gqa_decode_tp4", _gqa_dense_spec(regime="decode", tp=4)),
            ("gqa_prefill_tp2", _gqa_dense_spec(regime="prefill", tp=2)),
            ("mla_moe_decode", _mla_moe_spec(ep=True, tp=1)),
        ):
            with self.subTest(case=label):
                f1_tbl = op_table_mod.build_op_table(spec,
                                                     fusion_mode="unfused")
                og = api_mod.build_op_graph(spec)
                # Build explicit singleton groups for every op in every layer_kind
                first_cell = next(iter(og.cells.values()))
                singleton_groups = []
                for lk, lg in first_cell.layer_kinds.items():
                    for n in lg.nodes:
                        singleton_groups.append({
                            "id": f"s_{lk}_{n.idx}",
                            "ops": [n.op_id],
                            "layer_kinds": [lk],
                        })
                eval_res = api_mod.evaluate_fusion_groups(og, singleton_groups)
                f1_top = [
                    r for r in f1_tbl["rows"] if r["role"] in ("op", "fused")
                ]
                fg_top = [
                    r for r in eval_res.rows if r["role"] in ("op", "fused")
                ]
                self.assertEqual(len(f1_top), len(fg_top))

                f1_by_key = {
                    (r["layer_kind"], r["operator"]): r
                    for r in f1_top
                }
                for r in fg_top:
                    ref = f1_by_key[(r["layer_kind"], r["operator"])]
                    for field in ("memory_ms", "compute_ms", "floor_ms",
                                  "layer_total_ms"):
                        self.assertTrue(
                            math.isclose(r[field],
                                         ref[field],
                                         rel_tol=1e-12,
                                         abs_tol=1e-12),
                            msg=(f"{label} {r['operator']} {field}:"
                                 f" {r[field]} != {ref[field]}"),
                        )

    def test_residual_and_fanout_external_write_preservation(self) -> None:
        """RMSNorm+QKV drops attn_in_norm (4x) & preserves layer_in; partial fan-out preserves external write."""
        spec = _gqa_dense_spec(regime="decode", tp=1, batch_size=32)
        og = api_mod.build_op_graph(spec)
        lg = next(iter(og.cells.values())).layer_kinds["dense"]

        # Find attn_in_norm byte volume (t_loc * D * 2 = 4 * 4096 * 2 = 32768 B)
        t_attn_in = [t for t in lg.tensors if t.name == "attn_in_norm"][0]
        b_norm = t_attn_in.max_bytes
        self.assertGreater(b_norm, 0.0)

        # Case A: Fuse Pre-Attn RMSNorm + Q + K + V -> drops 1 write + 3 reads = 4 * b_norm
        res_full = api_mod.evaluate_fusion_groups(
            og,
            [{
                "id":
                "norm_qkv",
                "ops": [
                    "norm/rmsnorm::pre_attn_norm",
                    "attention/gqa::q_proj",
                    "attention/gqa::k_proj",
                    "attention/gqa::v_proj",
                ],
            }],
        )
        g_full = res_full.groups[0]
        self.assertTrue(
            math.isclose(
                g_full["act_bytes_saved_mib"] * (2**20),
                4.0 * b_norm,
                rel_tol=1e-12,
            ))

        # Case B: Fan-out! Fuse Pre-Attn RMSNorm + Q Proj only (K and V remain outside).
        # Must preserve external write of attn_in_norm for K/V and drop only Q's read (1 * b_norm).
        res_fanout = api_mod.evaluate_fusion_groups(
            og,
            [{
                "id": "norm_q_only",
                "ops": [
                    "norm/rmsnorm::pre_attn_norm",
                    "attention/gqa::q_proj",
                ],
            }],
        )
        g_fanout = res_fanout.groups[0]
        self.assertTrue(
            math.isclose(
                g_fanout["act_bytes_saved_mib"] * (2**20),
                1.0 * b_norm,
                rel_tol=1e-12,
            ))

    def test_horizontal_shared_input_deduplication_toggle(self) -> None:
        """deduplicate_shared_inputs=True saves 2x attn_in_norm on fused QKV; False saves 0."""
        spec = _gqa_dense_spec(regime="decode", tp=1, batch_size=32)
        og = api_mod.build_op_graph(spec)
        lg = next(iter(og.cells.values())).layer_kinds["dense"]
        b_norm = [t for t in lg.tensors
                  if t.name == "attn_in_norm"][0].max_bytes

        qkv_group = [{
            "id":
            "fused_qkv",
            "ops": [
                "attention/gqa::q_proj",
                "attention/gqa::k_proj",
                "attention/gqa::v_proj",
            ],
        }]
        res_dedup = api_mod.evaluate_fusion_groups(
            og,
            qkv_group,
            policy=FusionPolicy(deduplicate_shared_inputs=True),
        )
        res_nodedup = api_mod.evaluate_fusion_groups(
            og,
            qkv_group,
            policy=FusionPolicy(deduplicate_shared_inputs=False),
        )
        self.assertTrue(
            math.isclose(
                res_dedup.groups[0]["act_bytes_saved_mib"] * (2**20),
                2.0 * b_norm,
                rel_tol=1e-12,
            ))
        self.assertTrue(
            math.isclose(
                res_nodedup.groups[0]["act_bytes_saved_mib"],
                0.0,
                abs_tol=1e-12,
            ))
        self.assertLess(
            res_dedup.total_step_ms,
            res_nodedup.total_step_ms + 1e-12,
        )

    def test_conservation_and_monotonic_hbm_on_valid_merges(self) -> None:
        """FLOPs/weight/KV are conserved; HBM activation bytes decrease monotonically on merges."""
        spec = _gqa_dense_spec(regime="prefill", tp=1, prompt_len=256)
        og = api_mod.build_op_graph(spec)
        lg = next(iter(og.cells.values())).layer_kinds["dense"]

        # Unfused vs partial merge vs full FFN merge
        res_unfused = api_mod.evaluate_fusion_groups(og, [])
        res_part = api_mod.evaluate_fusion_groups(
            og,
            [{
                "id": "ffn_up_act",
                "ops": ["ffn/dense_ffn::gate_up", "ffn/dense_ffn::swiglu"],
            }],
        )
        res_full = api_mod.evaluate_fusion_groups(
            og,
            [{
                "id":
                "ffn_all",
                "ops": [
                    "ffn/dense_ffn::gate_up",
                    "ffn/dense_ffn::swiglu",
                    "ffn/dense_ffn::down",
                ],
            }],
        )
        saved_0 = res_unfused.by_cell["prefill"]["hbm_act_bytes_saved_mib"]
        saved_1 = res_part.by_cell["prefill"]["hbm_act_bytes_saved_mib"]
        saved_2 = res_full.by_cell["prefill"]["hbm_act_bytes_saved_mib"]
        self.assertEqual(saved_0, 0.0)
        self.assertGreater(saved_1, saved_0)
        self.assertGreater(saved_2, saved_1)
        self.assertLessEqual(res_full.total_step_ms,
                             res_part.total_step_ms + 1e-12)
        self.assertLessEqual(res_part.total_step_ms,
                             res_unfused.total_step_ms + 1e-12)

        # Verify weight_mib and kv_mib conservation across top-level rows
        for res in (res_unfused, res_part, res_full):
            top = [r for r in res.rows if r["role"] in ("op", "fused")]
            w_sum = sum(r["weight_mib"] for r in top)
            kv_sum = sum(r["kv_mib"] for r in top)
            expected_w = sum(n.weight_resident_bytes
                             for n in lg.nodes) / (2**20)
            expected_kv = sum(n.kv_resident_bytes for n in lg.nodes) / (2**20)
            self.assertTrue(math.isclose(w_sum, expected_w, rel_tol=1e-12))
            self.assertTrue(math.isclose(kv_sum, expected_kv, rel_tol=1e-12))

    def test_validation_errors(self) -> None:
        """Duplicate op, unknown op, role='sub', barrier crossing, cycle, and training all raise FusionValidationError."""
        spec_tp = _gqa_dense_spec(regime="decode", tp=4)
        og_tp = api_mod.build_op_graph(spec_tp)

        # 1. Duplicate op across groups
        with self.assertRaisesRegex(FusionValidationError, "multiple fusion"):
            api_mod.evaluate_fusion_groups(
                og_tp,
                [
                    {
                        "id": "g1",
                        "ops": ["attention/gqa::q_proj"]
                    },
                    {
                        "id": "g2",
                        "ops": ["attention/gqa::q_proj"]
                    },
                ],
            )

        # 2. Unknown op
        with self.assertRaisesRegex(FusionValidationError,
                                    "Unknown op|matched zero"):
            api_mod.evaluate_fusion_groups(
                og_tp,
                [{
                    "id": "g_bad",
                    "ops": ["attention/gqa::does_not_exist"],
                    "layer_kinds": ["dense"],
                }],
            )

        # 3. role="sub" addressing
        with self.assertRaisesRegex(FusionValidationError, "role='sub'"):
            api_mod.evaluate_fusion_groups(
                og_tp,
                [{
                    "id": "g_sub",
                    "ops": ["Attn: QK"],
                    "layer_kinds": ["dense"],
                }],
            )

        # 4. Barrier-crossing (TP AllReduce sits between Attn Out Proj and Pre-FFN RMSNorm)
        with self.assertRaisesRegex(FusionValidationError,
                                    "barrier|Non-convex|cycle"):
            api_mod.evaluate_fusion_groups(
                og_tp,
                [{
                    "id":
                    "cross_tp",
                    "ops": [
                        "attention/gqa::out_proj",
                        "norm/rmsnorm::pre_ffn_norm",
                    ],
                }],
            )

        # 4b. Explicitly naming the TP collective barrier under default barrier_policy="reject"
        lg_tp = og_tp.cells["decode"].layer_kinds["dense"]
        tp_barrier_id = [n.op_id for n in lg_tp.nodes if n.is_barrier][0]
        with self.assertRaisesRegex(FusionValidationError,
                                    "contains collective barrier"):
            api_mod.evaluate_fusion_groups(
                og_tp,
                [{
                    "id":
                    "include_tp_barrier",
                    "ops": [
                        "attention/gqa::out_proj",
                        tp_barrier_id,
                        "norm/rmsnorm::pre_ffn_norm",
                    ],
                }],
            )

        # 4c. Explicitly naming the TP collective barrier with allow_comm_fusion=True is accepted
        res_comm_ok = api_mod.evaluate_fusion_groups(
            og_tp,
            [{
                "id":
                "fuse_with_tp_barrier",
                "ops": [
                    "attention/gqa::out_proj",
                    tp_barrier_id,
                    "norm/rmsnorm::pre_ffn_norm",
                ],
                "allow_comm_fusion":
                True,
            }],
        )
        self.assertEqual(len(res_comm_ok.groups), 1)
        self.assertEqual(res_comm_ok.groups[0]["id"], "fuse_with_tp_barrier")
        self.assertGreater(res_comm_ok.total_step_ms, 0.0)

        # 5. Non-convex cycle (Pre-Attn RMSNorm + Out Proj without Q/FlashAttn)
        with self.assertRaisesRegex(FusionValidationError, "Non-convex|cycle"):
            api_mod.evaluate_fusion_groups(
                og_tp,
                [{
                    "id":
                    "non_convex",
                    "ops": [
                        "norm/rmsnorm::pre_attn_norm",
                        "attention/gqa::out_proj",
                    ],
                }],
            )

        # 6. Training regime rejected
        train_spec = _gqa_dense_spec(regime="decode", tp=4)
        train_spec["regime"] = "training"
        with self.assertRaisesRegex(FusionValidationError, "training"):
            api_mod.build_op_graph(train_spec)

    def test_vmem_feasibility_and_tiling_reporting(self) -> None:
        """Large prefill reports vmem_requires_tiling=True while tiled working set stays vmem_feasible=True."""
        spec = _gqa_dense_spec(
            regime="prefill",
            tp=1,
            batch_size=8,
            prompt_len=8192,
            context_len=8192,
        )
        og = api_mod.build_op_graph(spec)
        res = api_mod.evaluate_fusion_groups(
            og,
            [{
                "id":
                "ffn_fused",
                "ops": [
                    "ffn/dense_ffn::gate_up",
                    "ffn/dense_ffn::swiglu",
                    "ffn/dense_ffn::down",
                ],
            }],
        )
        g = res.groups[0]
        self.assertGreater(g["vmem_untiled_mib"], g["vmem_tiled_mib"])
        self.assertTrue(g["vmem_feasible"])
        self.assertTrue(g["vmem_requires_tiling"])

    def test_mip_export_schema_and_preindexed_pricing(self) -> None:
        """to_mip_json() emits tensors+edges and pre-indexed evaluate_fusion_groups prices cleanly."""
        spec = _gqa_dense_spec(regime="decode", tp=1, batch_size=32)
        og = api_mod.build_op_graph(spec)
        mip = og.to_mip_json()
        self.assertEqual(mip["schema_version"], "1.0")
        self.assertIn("hardware", mip)
        lk = mip["cells"]["decode"]["layer_kinds"]["dense"]
        self.assertGreater(len(lk["nodes"]), 0)
        self.assertGreater(len(lk["tensors"]), 0)
        self.assertGreater(len(lk["edges"]), 0)

        # Pre-indexed partition evaluation (MIP / search inner loop)
        lg = og.cells["decode"].layer_kinds["dense"]
        qkv_idxs = frozenset(lg.op_id_to_idx[k] for k in (
            "norm/rmsnorm::pre_attn_norm",
            "attention/gqa::q_proj",
            "attention/gqa::k_proj",
            "attention/gqa::v_proj",
        ))
        ffn_idxs = frozenset(lg.op_id_to_idx[k] for k in (
            "ffn/dense_ffn::gate_up",
            "ffn/dense_ffn::swiglu",
            "ffn/dense_ffn::down",
        ))
        partition = {"dense": [qkv_idxs, ffn_idxs]}
        res = api_mod.evaluate_fusion_groups(og, partition, build_rows=False)
        self.assertGreater(res.total_step_ms, 0.0)
        self.assertLessEqual(
            res.by_cell["decode"]["custom_fused_total_ms"],
            res.by_cell["decode"]["unfused_f1_total_ms"] + 1e-12,
        )

    @unittest.skipUnless(
        os.environ.get("RUN_PERF_BENCHMARKS") == "1",
        "Set RUN_PERF_BENCHMARKS=1 to run wall-clock <100us perf benchmark",
    )
    def test_evaluate_fusion_groups_sub_100us_latency(self) -> None:
        """Opt-in perf benchmark: pre-indexed evaluate_fusion_groups runs in < 100 us."""
        spec = _gqa_dense_spec(regime="decode", tp=1, batch_size=32)
        og = api_mod.build_op_graph(spec)
        lg = og.cells["decode"].layer_kinds["dense"]
        qkv_idxs = frozenset(lg.op_id_to_idx[k] for k in (
            "norm/rmsnorm::pre_attn_norm",
            "attention/gqa::q_proj",
            "attention/gqa::k_proj",
            "attention/gqa::v_proj",
        ))
        ffn_idxs = frozenset(lg.op_id_to_idx[k] for k in (
            "ffn/dense_ffn::gate_up",
            "ffn/dense_ffn::swiglu",
            "ffn/dense_ffn::down",
        ))
        partition = {"dense": [qkv_idxs, ffn_idxs]}

        # Warmup
        for _ in range(20):
            api_mod.evaluate_fusion_groups(og, partition, build_rows=False)

        iters = 500
        t0 = time.perf_counter()
        for _ in range(iters):
            api_mod.evaluate_fusion_groups(og, partition, build_rows=False)
        avg_us = ((time.perf_counter() - t0) / iters) * 1e6
        self.assertLess(
            avg_us,
            100.0,
            msg=f"evaluate_fusion_groups took {avg_us:.2f} us (limit 100 us)",
        )

    def test_cli_flags_and_call_spec_schema_validation(self) -> None:
        """CLI --fusion-groups, --fusion-policy, --export-op-graph and validate_call_spec work end-to-end."""
        spec = _gqa_dense_spec(regime="decode", tp=1, batch_size=32)
        fg = [
            {
                "id":
                "norm_qkv",
                "ops": [
                    "norm/rmsnorm::pre_attn_norm",
                    "attention/gqa::q_proj",
                    "attention/gqa::k_proj",
                    "attention/gqa::v_proj",
                ],
            },
            {
                "id":
                "dense_ffn",
                "ops": [
                    "ffn/dense_ffn::gate_up",
                    "ffn/dense_ffn::swiglu",
                    "ffn/dense_ffn::down",
                ],
            },
        ]
        fp = {
            "mxu_vpu_overlap": "parallel",
            "deduplicate_shared_inputs": True,
            "allow_comm_fusion": False,
        }
        spec_with_fg = {**spec, "fusion_groups": fg, "fusion_policy": fp}
        call_spec_mod.validate_call_spec(spec_with_fg)
        parsed = call_spec_mod.RooflineCallSpec.from_dict(spec_with_fg)
        self.assertEqual(len(parsed.fusion_groups or []), 2)
        self.assertEqual((parsed.fusion_policy or {})["mxu_vpu_overlap"],
                         "parallel")

        with tempfile.TemporaryDirectory() as tmp:
            out_json = os.path.join(tmp, "roofline_data.json")
            mip_json = os.path.join(tmp, "op_graph.json")
            data = cli_mod.run_cli(
                spec_path=spec,
                output_path=out_json,
                fusion_mode="custom",
                fusion_groups=json.dumps(fg),
                fusion_policy=json.dumps(fp),
                export_op_graph=mip_json,
            )
            self.assertIn("fusion_groups_summary", data)
            fgs = data["fusion_groups_summary"]
            self.assertIn("decode", fgs["by_cell"])
            self.assertIn("megakernel_f2_total_ms", fgs["by_cell"]["decode"])
            self.assertTrue(os.path.isfile(mip_json))
            with open(mip_json, "r", encoding="utf-8") as f:
                mip_doc = json.load(f)
            self.assertEqual(mip_doc["schema_version"], "1.0")
            fused_rows = [
                r for r in data["rows"]
                if r.get("fusion_group_id") in ("norm_qkv", "dense_ffn")
            ]
            self.assertEqual(len(fused_rows), 2)

    def test_explicit_megakernel_and_both_modes_with_fusion_groups_in_spec(
            self) -> None:
        """Explicit fusion_mode='megakernel' and 'both' are not overridden by spec['fusion_groups']."""
        spec = _gqa_dense_spec(regime="decode", tp=1, batch_size=32)
        spec_with_fg = {
            **spec,
            "fusion_groups": [{
                "id":
                "dense_ffn",
                "ops": [
                    "ffn/dense_ffn::gate_up",
                    "ffn/dense_ffn::swiglu",
                    "ffn/dense_ffn::down",
                ],
            }],
        }
        mk_res = op_table_mod.build_op_table(spec_with_fg,
                                             fusion_mode="megakernel")
        self.assertNotIn("fusion_groups_summary", mk_res)
        self.assertFalse(any(r.get("fusion_group_id") for r in mk_res["rows"]))

        both_res = op_table_mod.build_op_table(spec_with_fg,
                                               fusion_mode="both")
        self.assertNotIn("fusion_groups_summary", both_res)
        self.assertIn("fusion_comparison", both_res)
        fc = both_res["fusion_comparison"]
        self.assertGreaterEqual(fc["unfused_total_ms"],
                                fc["megakernel_total_ms"] - 1e-12)

    def test_mla_dcp_post_flash_barrier_and_absorbed_q_split(self) -> None:
        """MLA DCP=4 rejects crossing post-flash barriers and never deduplicates disjoint q_nope/q_rope."""
        spec = _mla_moe_spec(ep=True, tp=1)
        spec["parallelism"]["dcp"] = 4
        spec["parallelism"]["dp"] = 2
        og = api_mod.build_op_graph(spec)

        # 1. Post-flash DCP barrier sits between flash_attn and absorbed_v_up_proj
        with self.assertRaisesRegex(FusionValidationError,
                                    "barrier|Non-convex|cycle"):
            api_mod.evaluate_fusion_groups(
                og,
                [{
                    "id":
                    "cross_dcp_post_flash",
                    "ops": [
                        "attention/mla::flash_attn",
                        "attention/mla::absorbed_v_up_proj",
                    ],
                    "layer_kinds": ["moe_idx"],
                }],
            )

        # 2. Absorbed mode splits q_up_proj outputs into mla_q_nope and mla_q_rope
        spec_nodcp = _mla_moe_spec(ep=False, tp=1)
        og_nodcp = api_mod.build_op_graph(spec_nodcp)
        lg = og_nodcp.cells["decode"].layer_kinds["moe"]
        t_names = {t.name for t in lg.tensors}
        self.assertIn("mla_q_nope", t_names)
        self.assertIn("mla_q_rope", t_names)
        t_q_abs = [t for t in lg.tensors if t.name == "mla_q_abs"][0]

        # Fusing q_absorb_w_uk + flash_attn drops ONLY mla_q_abs (2x), NOT mla_q_rope!
        res = api_mod.evaluate_fusion_groups(
            og_nodcp,
            [{
                "id":
                "abs_flash",
                "ops": [
                    "attention/mla::q_absorb_w_uk",
                    "attention/mla::flash_attn",
                ],
                "layer_kinds": ["moe"],
            }],
        )
        g = res.groups[0]
        self.assertTrue(
            math.isclose(
                g["act_bytes_saved_mib"] * (2**20),
                2.0 * t_q_abs.max_bytes,
                rel_tol=1e-12,
            ))

    def test_dsa_indexer_dcp_barrier_rejection(self) -> None:
        """DSA Indexer with DCP=4 rejects fusing weighted_sum + topk across DCP candidate gather."""
        spec = _mla_moe_spec(ep=True, tp=1)
        spec["parallelism"]["dcp"] = 4
        spec["parallelism"]["dp"] = 2
        og = api_mod.build_op_graph(spec)

        with self.assertRaisesRegex(FusionValidationError,
                                    "barrier|Non-convex|cycle"):
            api_mod.evaluate_fusion_groups(
                og,
                [{
                    "id":
                    "cross_dsa_dcp",
                    "ops": [
                        "attention/dsa_indexer::weighted_sum",
                        "attention/dsa_indexer::topk",
                    ],
                    "layer_kinds": ["moe_idx"],
                }],
            )

    def test_barrier_policy_split_with_and_without_naming_barrier(
            self) -> None:
        """barrier_policy='split' splits groups crossing a TP barrier whether or not the barrier is named."""
        spec = _gqa_dense_spec(regime="decode", tp=4)
        og = api_mod.build_op_graph(spec)
        lg = og.cells["decode"].layer_kinds["dense"]
        tp_barrier_id = [n.op_id for n in lg.nodes if n.is_barrier][0]

        # Case A: Barrier NOT named in ops
        res_implicit = api_mod.evaluate_fusion_groups(
            og,
            [{
                "id":
                "span_tp_implicit",
                "ops": [
                    "attention/gqa::out_proj",
                    "norm/rmsnorm::pre_ffn_norm",
                ],
            }],
            policy=FusionPolicy(barrier_policy="split"),
        )
        self.assertTrue(res_implicit.warnings)
        self.assertEqual(len(res_implicit.groups), 2)

        # Case B: Barrier explicitly named in ops
        res_explicit = api_mod.evaluate_fusion_groups(
            og,
            [{
                "id":
                "span_tp_explicit",
                "ops": [
                    "attention/gqa::out_proj",
                    tp_barrier_id,
                    "norm/rmsnorm::pre_ffn_norm",
                ],
            }],
            policy=FusionPolicy(barrier_policy="split"),
        )
        self.assertTrue(res_explicit.warnings)
        self.assertEqual(len(res_explicit.groups), 2)

        # Empty string mxu_vpu_overlap raises FusionValidationError
        with self.assertRaisesRegex(FusionValidationError,
                                    "Invalid mxu_vpu_overlap"):
            api_mod.evaluate_fusion_groups(
                og,
                [{
                    "id": "bad_overlap",
                    "ops": ["attention/gqa::q_proj"],
                    "mxu_vpu_overlap": "",
                }],
            )

    def test_standalone_mip_pricer_exact_parity_from_to_mip_json(self) -> None:
        """A standalone pricer reading ONLY to_mip_json() matches evaluate_fusion_groups() to 1e-12."""
        spec = _gqa_dense_spec(regime="decode", tp=4, batch_size=32)
        og = api_mod.build_op_graph(spec)
        mip = og.to_mip_json()
        bw_hbm = float(mip["hardware"]["bw_hbm_gbs"])
        lk = mip["cells"]["decode"]["layer_kinds"]["dense"]
        nodes = lk["nodes"]
        tensors = lk["tensors"]
        mult = float(lk["count_per_step"]) * float(lk["stage_factor"])

        def _price_mip_partition(groups_idx: list[set[int]]) -> float:
            assigned = set().union(*groups_idx) if groups_idx else set()
            all_g = list(groups_idx) + [{i} for i in range(len(nodes))
                                        if i not in assigned]
            total_ms = 0.0
            for g in all_g:
                if len(g) == 1:
                    n = nodes[next(iter(g))]
                    floor_ns = max(n["unfused_memory_ns"],
                                   n["unfused_compute_ns"]) + n["comm_ns"]
                    total_ms += (floor_ns / 1e6) * mult
                    continue
                act_b = sum(nodes[i]["local_act_bytes"] for i in g)
                for t in tensors:
                    if t["tensor_class"] != "activation":
                        continue
                    p = t["producer"]
                    cons = t["consumers"]
                    p_in = p >= 0 and p in g
                    if p_in:
                        if t["has_external_consumer"] or any(c not in g
                                                             for c in cons):
                            act_b += t["prod_bytes"]
                    else:
                        in_cons = [c for c in cons if c in g]
                        if in_cons:
                            act_b += max(t["cons_bytes"][str(c)]
                                         for c in in_cons)
                w_b = sum(nodes[i]["weight_bytes"] for i in g)
                kv_b = sum(nodes[i]["kv_bytes"] for i in g)
                mem_ns = (act_b + w_b + kv_b) / bw_hbm
                comp_ns = max(
                    sum(nodes[i]["mxu_ns"] for i in g),
                    sum(nodes[i]["vpu_ns"] for i in g),
                )
                comm_ns = sum(nodes[i]["comm_ns"] for i in g)
                total_ms += ((max(mem_ns, comp_ns) + comm_ns) / 1e6) * mult
            return total_ms

        oid_to_idx = {n["op_id"]: n["idx"] for n in nodes}
        # Test 1: all singletons
        res_s = api_mod.evaluate_fusion_groups(og, [], build_rows=False)
        self.assertTrue(
            math.isclose(_price_mip_partition([]),
                         res_s.total_step_ms,
                         rel_tol=1e-12))

        # Test 2: fused RMSNorm + QKV + fused Dense FFN (with TP=4 where prod_bytes != cons_bytes!)
        g_qkv = {
            oid_to_idx[k]
            for k in (
                "norm/rmsnorm::pre_attn_norm",
                "attention/gqa::q_proj",
                "attention/gqa::k_proj",
                "attention/gqa::v_proj",
            )
        }
        g_ffn = {
            oid_to_idx[k]
            for k in (
                "ffn/dense_ffn::gate_up",
                "ffn/dense_ffn::swiglu",
                "ffn/dense_ffn::down",
            )
        }
        res_f = api_mod.evaluate_fusion_groups(
            og,
            {"dense": [frozenset(g_qkv), frozenset(g_ffn)]},
            build_rows=False,
        )
        self.assertTrue(
            math.isclose(
                _price_mip_partition([g_qkv, g_ffn]),
                res_f.total_step_ms,
                rel_tol=1e-12,
            ))

    def test_swa_gdn_and_chunked_prefill_multipass_fusion(self) -> None:
        """SWA, GDN, and chunked prefill (mnbt > 0) satisfy singleton==F1 and multi-pass fusion."""
        for label, attn_comp, extra_mo in (
            ("swa", "attention/swa", {
                "sliding_window": 1024
            }),
            (
                "gdn",
                "attention/gdn",
                {
                    "linear_num_key_heads": 16,
                    "linear_num_value_heads": 32,
                    "linear_key_head_dim": 128,
                    "linear_value_head_dim": 128,
                },
            ),
        ):
            with self.subTest(attn=label):
                spec = _gqa_dense_spec(regime="prefill",
                                       tp=1,
                                       batch_size=1,
                                       prompt_len=2048,
                                       context_len=2048)
                spec["components"][0]["component"] = attn_comp
                spec["model_overrides"].update(extra_mo)
                cells = [{
                    "name": "prefill_chunked",
                    "tokens": 2048,
                    "kv_len": 2048,
                    "batch": 1,
                    "mnbt": 512,
                }]
                f1 = op_table_mod.build_op_table(spec,
                                                 cells=cells,
                                                 fusion_mode="unfused")
                og = api_mod.build_op_graph(spec, cells=cells)
                self.assertEqual(og.cells["prefill_chunked"].passes, 4)

                res_unfused = api_mod.evaluate_fusion_groups(og, [])
                f1_total = sum(r["layer_total_ms"] for r in f1["rows"]
                               if r["role"] in ("op", "fused"))
                self.assertTrue(
                    math.isclose(res_unfused.total_step_ms,
                                 f1_total,
                                 rel_tol=1e-12))

                res_fused = api_mod.evaluate_fusion_groups(
                    og,
                    [{
                        "id":
                        "ffn_chunked",
                        "ops": [
                            "ffn/dense_ffn::gate_up",
                            "ffn/dense_ffn::swiglu",
                            "ffn/dense_ffn::down",
                        ],
                    }],
                )
                self.assertLessEqual(res_fused.total_step_ms,
                                     res_unfused.total_step_ms + 1e-12)
                self.assertGreater(
                    res_fused.by_cell["prefill_chunked"]
                    ["hbm_act_bytes_saved_mib"],
                    0.0,
                )

    def test_multicell_maximal_non_barrier_groups_mla_and_gdn(self) -> None:
        """Multi-cell prefill+decode evaluate_fusion_groups(og, maximal_non_barrier_groups(og)) succeeds on MLA & GDN."""
        cells = [
            {
                "name": "prefill",
                "tokens": 2048,
                "kv_len": 2048,
                "batch": 1,
                "mnbt": 1024,
            },
            {
                "name": "decode",
                "tokens": 64,
                "kv_len": 4096,
                "batch": 64,
            },
        ]

        # 1. GLM-5.2-style MLA + MoE + DSA Indexer
        mla_spec = _mla_moe_spec(ep=True, tp=1)
        og_mla = api_mod.build_op_graph(mla_spec, cells=cells)
        max_mla = api_mod.maximal_non_barrier_groups(og_mla)
        self.assertIn("prefill", max_mla)
        self.assertIn("decode", max_mla)
        res_mla = api_mod.evaluate_fusion_groups(og_mla, max_mla)
        for cname in ("prefill", "decode"):
            self.assertLessEqual(
                res_mla.by_cell[cname]["custom_fused_total_ms"],
                res_mla.by_cell[cname]["unfused_f1_total_ms"] + 1e-12,
            )

        # 2. Qwen3.5-style GDN + Dense FFN
        gdn_spec = _gqa_dense_spec(regime="decode", tp=1, batch_size=64)
        gdn_spec["components"][0]["component"] = "attention/gdn"
        gdn_spec["model_overrides"].update({
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
        })
        og_gdn = api_mod.build_op_graph(gdn_spec, cells=cells)
        max_gdn = api_mod.maximal_non_barrier_groups(og_gdn)
        self.assertIn("prefill", max_gdn)
        self.assertIn("decode", max_gdn)
        res_gdn = api_mod.evaluate_fusion_groups(og_gdn, max_gdn)
        for cname in ("prefill", "decode"):
            self.assertLessEqual(
                res_gdn.by_cell[cname]["custom_fused_total_ms"],
                res_gdn.by_cell[cname]["unfused_f1_total_ms"] + 1e-12,
            )

    def test_moe_ep1_fused_permute_router_and_routed_gate_up_dedup(
            self) -> None:
        """EP=1 + moe_permute_fused_in_vmem=True preserves ffn_in_norm read when deduplicate_shared_inputs=False."""
        spec = _mla_moe_spec(ep=False, tp=1)
        spec["parallelism"] = {"tp": 1, "dp": 8, "ep": False}
        spec["model_overrides"].update({
            "num_experts": 8,
            "top_k": 2,
            "num_shared_experts": 0,
            "first_k_dense_replace": 0,
            "indexer_layers": 0,
        })
        spec["components"] = [
            {
                "id": "attn",
                "component": "attention/gqa",
                "layer_count": "L"
            },
            {
                "id": "moe",
                "component": "ffn/moe",
                "layer_count": "L"
            },
            {
                "id": "norm",
                "component": "norm/rmsnorm",
                "layer_count": "L"
            },
        ]
        spec["serving_config"]["vmem_fused_moe_roofline"] = True
        og = api_mod.build_op_graph(spec)
        lg = og.cells["decode"].layer_kinds["moe"]
        t_logits = [t for t in lg.tensors if t.name == "moe_router_logits"][0]

        grp = [{
            "id": "router_and_routed_up",
            "ops": [
                "ffn/moe::router_gate",
                "ffn/moe::routed_gate_up",
            ],
        }]
        res_nodedup = api_mod.evaluate_fusion_groups(
            og,
            grp,
            policy=FusionPolicy(deduplicate_shared_inputs=False),
        )
        res_dedup = api_mod.evaluate_fusion_groups(
            og,
            grp,
            policy=FusionPolicy(deduplicate_shared_inputs=True),
        )
        # Under deduplicate_shared_inputs=False, ONLY moe_router_logits write is eliminated
        # (not routed_gate_up's ffn_in_norm hidden-state read!).
        self.assertTrue(
            math.isclose(
                res_nodedup.groups[0]["act_bytes_saved_mib"] * (2**20),
                t_logits.prod_bytes,
                rel_tol=1e-12,
            ))
        # Under deduplicate_shared_inputs=True, shared ffn_in_norm read is also deduplicated.
        self.assertGreater(
            res_dedup.groups[0]["act_bytes_saved_mib"],
            res_nodedup.groups[0]["act_bytes_saved_mib"],
        )

    def test_multicell_declarative_regime_specific_op_with_layer_kinds(
            self) -> None:
        """Multi-cell prefill+decode declarative group with layer_kinds matches decode-only q_absorb_w_uk cleanly."""
        spec = _mla_moe_spec(ep=True, tp=1)
        cells = [
            {
                "name": "prefill",
                "tokens": 2048,
                "kv_len": 2048,
                "batch": 1,
                "mnbt": 1024,
            },
            {
                "name": "decode",
                "tokens": 64,
                "kv_len": 4096,
                "batch": 64,
            },
        ]
        og = api_mod.build_op_graph(spec, cells=cells)
        res = api_mod.evaluate_fusion_groups(
            og,
            [{
                "id":
                "decode_q_absorb_flash",
                "ops": [
                    "attention/mla::q_absorb_w_uk",
                    "attention/mla::flash_attn",
                ],
                "layer_kinds": ["dense_idx"],
            }],
        )
        matched_cells = {g["cell"] for g in res.groups}
        self.assertEqual(matched_cells, {"decode"})

        # Truly unknown op across all cells still raises FusionValidationError cleanly
        with self.assertRaisesRegex(FusionValidationError,
                                    "matched zero layer_kinds"):
            api_mod.evaluate_fusion_groups(
                og,
                [{
                    "id": "nonexistent_all_cells",
                    "ops": ["attention/mla::no_such_op"],
                    "layer_kinds": ["dense_idx"],
                }],
            )

    def test_preindexed_bitmask_out_of_range_rejected(self) -> None:
        """Negative or out-of-range integer bitmasks raise FusionValidationError."""
        spec = _gqa_dense_spec(regime="decode", tp=1, batch_size=32)
        og = api_mod.build_op_graph(spec)
        n = len(og.cells["decode"].layer_kinds["dense"].nodes)

        with self.assertRaisesRegex(FusionValidationError, "out of range"):
            api_mod.evaluate_fusion_groups(og, {"dense": [-1]})
        with self.assertRaisesRegex(FusionValidationError, "out of range"):
            api_mod.evaluate_fusion_groups(og, {"dense": [1 << n]})

    def test_sparse_mla_dsa_topk_to_flash_attn_edge_and_non_convex_rejection(
            self) -> None:
        """Sparse MLA wires dsa_indexer::topk -> mla::flash_attn and rejects non-convex bypasses."""
        spec = _mla_moe_spec(ep=True, tp=1)
        og = api_mod.build_op_graph(spec)
        lg = og.cells["decode"].layer_kinds["moe_idx"]

        topk_idx = lg.op_id_to_idx["attention/dsa_indexer::topk"]
        flash_idx = lg.op_id_to_idx["attention/mla::flash_attn"]
        self.assertIn(flash_idx, lg.adj[topk_idx])

        # Verify dsa_topk_indices hyperedge connects topk -> flash_attn with non-zero bytes
        topk_tensors = [t for t in lg.tensors if t.name == "dsa_topk_indices"]
        self.assertEqual(len(topk_tensors), 1)
        self.assertEqual(topk_tensors[0].producer, topk_idx)
        self.assertIn(flash_idx, topk_tensors[0].consumers)
        self.assertGreater(topk_tensors[0].max_bytes, 0.0)

        # Non-convex group 1: q_down -> (dsa_indexer::q_proj..topk) -> flash_attn
        with self.assertRaisesRegex(FusionValidationError, "Non-convex|cycle"):
            api_mod.evaluate_fusion_groups(
                og,
                [{
                    "id":
                    "mla_bypass_dsa",
                    "ops": [
                        "attention/mla::q_down_proj",
                        "attention/mla::q_up_proj",
                        "attention/mla::q_absorb_w_uk",
                        "attention/mla::flash_attn",
                    ],
                    "layer_kinds": ["moe_idx"],
                }],
            )

        # Non-convex group 2: topk -> (flash_attn -> absorbed_v_up) -> out_proj
        with self.assertRaisesRegex(FusionValidationError, "Non-convex|cycle"):
            api_mod.evaluate_fusion_groups(
                og,
                [{
                    "id":
                    "topk_skip_flash",
                    "ops": [
                        "attention/dsa_indexer::topk",
                        "attention/mla::out_proj",
                    ],
                    "layer_kinds": ["moe_idx"],
                }],
            )

    def test_moe_permute_combine_and_routed_gate_up_fusion_hbm_and_vmem(
            self) -> None:
        """Fusing permute_combine + routed_gate_up eliminates moe_routed_in HBM write+read and reports VMEM."""
        spec = _mla_moe_spec(ep=True, tp=1)
        spec["serving_config"]["vmem_fused_moe_roofline"] = False
        og = api_mod.build_op_graph(spec)
        lg = og.cells["decode"].layer_kinds["moe_idx"]

        perm_idx = lg.op_id_to_idx["ffn/moe::permute_combine"]
        gate_idx = lg.op_id_to_idx["ffn/moe::routed_gate_up"]
        t_in = [t for t in lg.tensors if t.name == "moe_routed_in"][0]
        self.assertEqual(t_in.producer, perm_idx)
        self.assertIn(gate_idx, t_in.consumers)
        self.assertGreater(t_in.prod_bytes, 0.0)
        cons_b = dict(t_in.cons_bytes)[gate_idx]
        self.assertGreater(cons_b, 0.0)
        self.assertGreaterEqual(lg.nodes[perm_idx].local_act_bytes, 0.0)

        res = api_mod.evaluate_fusion_groups(
            og,
            [{
                "id": "perm_and_routed_up",
                "ops": [
                    "ffn/moe::permute_combine",
                    "ffn/moe::routed_gate_up",
                ],
                "layer_kinds": ["moe_idx"],
            }],
        )
        g = res.groups[0]
        expected_saved = t_in.prod_bytes + cons_b
        self.assertTrue(
            math.isclose(
                g["act_bytes_saved_mib"] * (2**20),
                expected_saved,
                rel_tol=1e-6,
            ))
        self.assertGreater(g["vmem_tiled_mib"], 0.0)
        self.assertGreater(g["vmem_untiled_mib"], 0.0)

    def test_gdn_prefill_partial_short_conv1d_fusion_preserves_boundary_hbm(
            self) -> None:
        """GDN prefill partial fusions with short_conv1d still pay boundary HBM transfers."""
        spec = _gqa_dense_spec(regime="prefill",
                               tp=1,
                               batch_size=1,
                               prompt_len=2048,
                               context_len=2048)
        spec["components"][0]["component"] = "attention/gdn"
        spec["model_overrides"].update({
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
        })
        og = api_mod.build_op_graph(spec)
        lg = og.cells["prefill"].layer_kinds["dense"]

        in_idx = lg.op_id_to_idx["attention/gdn::in_proj"]
        conv_idx = lg.op_id_to_idx["attention/gdn::short_conv1d"]
        state_idx = lg.op_id_to_idx["attention/gdn::state_recurrence"]

        # Case 1: {in_proj, short_conv1d} without state_recurrence
        res_a = api_mod.evaluate_fusion_groups(
            og,
            [{
                "id":
                "gdn_in_conv",
                "ops": [
                    "attention/gdn::in_proj",
                    "attention/gdn::short_conv1d",
                ],
            }],
        )
        g_a = res_a.groups[0]
        row_a = [
            r for r in res_a.rows if r.get("fusion_group_id") == "gdn_in_conv"
        ][0]
        in_unfused_act = lg.nodes[in_idx].act_bytes_unfused
        self.assertTrue(
            math.isclose(
                g_a["act_bytes_saved_mib"] * (2**20),
                0.0,
                abs_tol=1e-3,
            ))
        self.assertTrue(
            math.isclose(
                row_a["act_mib"] * (2**20),
                in_unfused_act,
                rel_tol=1e-6,
            ))
        self.assertGreater(g_a["fused_floor_ms"], 0.0)

        # Case 2: {short_conv1d, state_recurrence} without in_proj
        res_b = api_mod.evaluate_fusion_groups(
            og,
            [{
                "id":
                "gdn_conv_state",
                "ops": [
                    "attention/gdn::short_conv1d",
                    "attention/gdn::state_recurrence",
                ],
            }],
        )
        g_b = res_b.groups[0]
        row_b = [
            r for r in res_b.rows
            if r.get("fusion_group_id") == "gdn_conv_state"
        ][0]
        state_unfused_act = lg.nodes[state_idx].act_bytes_unfused
        self.assertTrue(
            math.isclose(
                g_b["act_bytes_saved_mib"] * (2**20),
                0.0,
                abs_tol=1e-3,
            ))
        self.assertTrue(
            math.isclose(
                row_b["act_mib"] * (2**20),
                state_unfused_act,
                rel_tol=1e-6,
            ))
        self.assertGreater(g_b["fused_floor_ms"], 0.0)

        # Case 3: Full {in_proj, short_conv1d, state_recurrence} eliminates internal traffic
        res_full = api_mod.evaluate_fusion_groups(
            og,
            [{
                "id":
                "gdn_in_conv_state",
                "ops": [
                    "attention/gdn::in_proj",
                    "attention/gdn::short_conv1d",
                    "attention/gdn::state_recurrence",
                ],
            }],
        )
        g_full = res_full.groups[0]
        self.assertGreater(g_full["act_bytes_saved_mib"], 0.0)
        self.assertGreater(in_unfused_act, 0.0)
        self.assertEqual(lg.nodes[conv_idx].act_bytes_unfused, 0.0)
        self.assertGreater(lg.nodes[state_idx].act_bytes_unfused, 0.0)

    def test_explicit_unfused_mode_and_serving_scheduler_with_fusion_groups(
            self) -> None:
        """Explicit fusion_mode='unfused' stays unfused and serving_scheduler works with fusion_groups."""
        import serving_scheduler

        spec = _mla_moe_spec(ep=True, tp=1)
        spec["fusion_groups"] = [{
            "id":
            "mla_q_abs_decode_only",
            "ops": [
                "attention/mla::q_up_proj",
                "attention/mla::q_absorb_w_uk",
            ],
            "layer_kinds": ["moe_idx"],
        }]
        # Default (None) auto-selects custom when fusion_groups is present
        tbl_auto = op_table_mod.build_op_table(spec)
        self.assertIn("fusion_groups_summary", tbl_auto)

        # Explicit fusion_mode="unfused" MUST stay unfused
        tbl_unfused = op_table_mod.build_op_table(spec, fusion_mode="unfused")
        self.assertNotIn("fusion_groups_summary", tbl_unfused)
        self.assertFalse(
            any(r.get("fusion_group_id") for r in tbl_unfused["rows"]))

        # serving_scheduler passes fusion_mode="unfused" and succeeds with decode-only fusion_groups
        sched = serving_scheduler.evaluate_serving_schedule(
            spec,
            {
                "isl": 2048,
                "osl": 256,
                "max_num_batched_tokens": 1024,
                "concurrency": 64,
            },
            roofline_model="both",
        )
        m1_pt = sched["models"]["model1"]["points"][0]
        m2_pt = sched["models"]["model2"]["points"][0]
        self.assertTrue(m1_pt["feasible"])
        self.assertTrue(m2_pt["feasible"])

    def test_comm_fusion_partial_boundary_retains_external_hbm(self) -> None:
        """Partial boundary fusion with a TP collective retains external HBM transfer."""
        spec = _gqa_dense_spec(regime="decode", tp=8, batch_size=32)
        og = api_mod.build_op_graph(spec)
        lg = og.cells["decode"].layer_kinds["dense"]

        out_idx = lg.op_id_to_idx["attention/gqa::out_proj"]
        norm_idx = lg.op_id_to_idx["norm/rmsnorm::pre_ffn_norm"]
        tp_ids = [
            n.op_id for n in lg.nodes
            if n.component_id == "attention/gqa" and n.comm_axis == "TP"
        ]
        self.assertTrue(tp_ids)
        tp_oid = tp_ids[0]
        tp_idx = lg.op_id_to_idx[tp_oid]
        # Singleton collective still has 0 HBM traffic (exact F1 parity)
        self.assertEqual(lg.nodes[tp_idx].act_bytes_unfused, 0.0)
        self.assertEqual(lg.nodes[tp_idx].unfused_memory_ns, 0.0)

        # Partial fusion {out_proj, tp_allreduce} without pre_ffn_norm retains attn_out write
        res_up = api_mod.evaluate_fusion_groups(
            og,
            [{
                "id": "out_plus_tp",
                "ops": ["attention/gqa::out_proj", tp_oid],
                "allow_comm_fusion": True,
            }],
        )
        row_up = [
            r for r in res_up.rows if r.get("fusion_group_id") == "out_plus_tp"
        ][0]
        self.assertTrue(
            math.isclose(
                row_up["act_mib"] * (2**20),
                lg.nodes[out_idx].act_bytes_unfused,
                rel_tol=1e-6,
            ))
        self.assertTrue(
            math.isclose(
                res_up.groups[0]["act_bytes_saved_mib"],
                0.0,
                abs_tol=1e-6,
            ))

        # Partial fusion {tp_allreduce, pre_ffn_norm} without out_proj retains external input
        res_dn = api_mod.evaluate_fusion_groups(
            og,
            [{
                "id": "tp_plus_norm",
                "ops": [tp_oid, "norm/rmsnorm::pre_ffn_norm"],
                "allow_comm_fusion": True,
            }],
        )
        row_dn = [
            r for r in res_dn.rows
            if r.get("fusion_group_id") == "tp_plus_norm"
        ][0]
        self.assertGreaterEqual(
            row_dn["act_mib"] * (2**20),
            lg.nodes[norm_idx].act_bytes_unfused,
        )

    def test_mla_dcp_lse_merge_fusion_eliminates_hbm_and_reports_vmem(
            self) -> None:
        """Fusing dcp_lse_merge + absorbed_v_up_proj eliminates internal HBM traffic and reports VMEM."""
        spec = _mla_moe_spec(ep=True, tp=1)
        spec["parallelism"]["dcp"] = 4
        spec["serving_config"]["mla_absorb_decode"] = True
        og = api_mod.build_op_graph(spec)
        lg = og.cells["decode"].layer_kinds["moe_idx"]

        lse_idx = lg.op_id_to_idx["attention/mla::dcp_lse_merge"]
        vup_idx = lg.op_id_to_idx["attention/mla::absorbed_v_up_proj"]
        self.assertEqual(lg.nodes[lse_idx].local_act_bytes, 0.0)
        self.assertGreater(lg.nodes[lse_idx].act_bytes_unfused, 0.0)

        t_av = [t for t in lg.tensors if t.name == "mla_av_out"][0]
        self.assertEqual(t_av.producer, lse_idx)
        self.assertIn(vup_idx, t_av.consumers)
        self.assertGreater(t_av.prod_bytes, 0.0)

        res = api_mod.evaluate_fusion_groups(
            og,
            [{
                "id":
                "lse_plus_vup",
                "ops": [
                    "attention/mla::dcp_lse_merge",
                    "attention/mla::absorbed_v_up_proj",
                ],
                "layer_kinds": ["moe_idx"],
            }],
        )
        g = res.groups[0]
        self.assertGreater(g["act_bytes_saved_mib"], 0.0)
        self.assertGreater(g["vmem_tiled_mib"], 0.0)
        self.assertGreater(g["vmem_untiled_mib"], 0.0)

    def test_pct_of_megakernel_gap_captured_le_100_on_large_prefill(
            self) -> None:
        """Large prefill (B=8, S=8192) keeps pct_of_megakernel_gap_captured <= 100.0."""
        spec = _gqa_dense_spec(
            regime="prefill",
            tp=8,
            batch_size=8,
            prompt_len=8192,
            context_len=8192,
        )
        tbl = op_table_mod.build_op_table(
            spec,
            fusion_mode="custom",
            fusion_groups=[{
                "id":
                "ffn_fused",
                "ops": [
                    "ffn/dense_ffn::gate_up",
                    "ffn/dense_ffn::swiglu",
                    "ffn/dense_ffn::down",
                ],
            }],
        )
        c_blk = tbl["fusion_groups_summary"]["by_cell"]["prefill"]
        self.assertLessEqual(
            c_blk["megakernel_f2_total_ms"],
            c_blk["custom_fused_total_ms"] + 1e-9,
        )
        self.assertGreaterEqual(c_blk["pct_of_megakernel_gap_captured"], 0.0)
        self.assertLessEqual(c_blk["pct_of_megakernel_gap_captured"], 100.0)

    def test_component_selector_with_allow_comm_fusion_includes_barriers(
            self) -> None:
        """{"component": "ffn/moe"} with allow_comm_fusion=True includes EP collectives."""
        spec = _mla_moe_spec(ep=True, tp=1)
        og = api_mod.build_op_graph(spec)
        lg = og.cells["decode"].layer_kinds["moe_idx"]
        moe_barriers = [
            n.op_id for n in lg.nodes
            if n.component_id == "ffn/moe" and n.is_barrier
        ]
        self.assertTrue(moe_barriers)

        res = api_mod.evaluate_fusion_groups(
            og,
            [{
                "id": "moe_full_with_comm",
                "ops": [{
                    "component": "ffn/moe"
                }],
                "layer_kinds": ["moe_idx"],
                "allow_comm_fusion": True,
            }],
        )
        g = res.groups[0]
        for b_id in moe_barriers:
            self.assertIn(b_id, g["member_op_ids"])

    def test_custom_mode_chunked_prefill_preserves_shape_by_pass_and_comments(
            self) -> None:
        """Custom mode on chunked prefill preserves shape['by_pass'] and null-shape comments."""
        spec = _gqa_dense_spec(regime="prefill", tp=8, batch_size=1)
        cells = [{
            "name": "prefill_chunked",
            "regime": "prefill",
            "tokens": 3000,
            "kv_len": 3000,
            "batch": 1,
            "mnbt": 1024,
        }]
        tbl = op_table_mod.build_op_table(
            spec,
            cells=cells,
            fusion_mode="custom",
            fusion_groups=[{
                "id":
                "ffn_fused",
                "ops": [
                    "ffn/dense_ffn::gate_up",
                    "ffn/dense_ffn::swiglu",
                    "ffn/dense_ffn::down",
                ],
            }],
        )
        rows = tbl["rows"]
        # Unfused singleton MXU op (q_proj) has varying m across 3 passes -> shape['by_pass']
        q_row = [r for r in rows if r["op_id"] == "attention/gqa::q_proj"][0]
        self.assertIn("by_pass", q_row["shape"])
        self.assertEqual(len(q_row["shape"]["by_pass"]), 3)

        # Fused member sub-op (gate_up) also preserves shape['by_pass']
        gu_row = [r for r in rows if r["op_id"] == "ffn/dense_ffn::gate_up"][0]
        self.assertEqual(gu_row["role"], "sub")
        self.assertIn("by_pass", gu_row["shape"])
        self.assertEqual(len(gu_row["shape"]["by_pass"]), 3)

        # Collective rows retain null-shape explanation
        coll_rows = [r for r in rows if r["unit"] == "collective"]
        self.assertTrue(coll_rows)
        for cr in coll_rows:
            self.assertIsNone(cr["shape"])
            self.assertIn("shape null:", cr["comment"])

    def test_deduplicate_kv_reads_policy_toggle(self) -> None:
        """FusionPolicy(deduplicate_kv_reads=True) deduplicates KV traffic across kv_write -> flash_attn."""
        spec = _gqa_dense_spec(regime="decode", tp=1, batch_size=32)
        og = api_mod.build_op_graph(spec)
        groups = [{
            "id":
            "kv_write_and_flash",
            "ops": [
                "attention/gqa::kv_cache_write",
                "attention/gqa::flash_attn",
            ],
        }]
        res_off = api_mod.evaluate_fusion_groups(
            og,
            groups,
            policy=api_mod.FusionPolicy(deduplicate_kv_reads=False),
        )
        res_on = api_mod.evaluate_fusion_groups(
            og,
            groups,
            policy=api_mod.FusionPolicy(deduplicate_kv_reads=True),
        )
        row_off = [
            r for r in res_off.rows
            if r.get("fusion_group_id") == "kv_write_and_flash"
        ][0]
        row_on = [
            r for r in res_on.rows
            if r.get("fusion_group_id") == "kv_write_and_flash"
        ][0]
        self.assertLess(row_on["memory_ms"], row_off["memory_ms"])

    def test_enforce_vmem_feasibility_rejects_oversized_group(self) -> None:
        """FusionPolicy(enforce_vmem_feasibility=True) raises FusionValidationError when VMEM overflows."""
        spec = _gqa_dense_spec(
            regime="prefill",
            tp=1,
            batch_size=8,
            prompt_len=4096,
            context_len=4096,
        )
        og = api_mod.build_op_graph(spec)
        # Shrink VMEM capacity on the OpGraph to guarantee tiled working set overflows
        lg = og.cells["prefill"].layer_kinds["dense"]
        lg.vmem_cap_bytes = 1024.0
        with self.assertRaises(api_mod.FusionValidationError):
            api_mod.evaluate_fusion_groups(
                og,
                [{
                    "id":
                    "ffn_overflow",
                    "ops": [
                        "ffn/dense_ffn::gate_up",
                        "ffn/dense_ffn::swiglu",
                        "ffn/dense_ffn::down",
                    ],
                }],
                policy=api_mod.FusionPolicy(enforce_vmem_feasibility=True),
            )

    def test_vmem_feasible_true_when_untiled_fits_despite_double_buffered_tile_overflow(
            self) -> None:
        """Untiled group fitting in usable VMEM stays feasible even if 2x double-buffered tile overflows."""
        base_params, base_comps = fixtures.get_arch_fixture("llama3_1_405b")
        spec = {
            "model": "custom",
            "tpu": {
                "accelerator_type": "v6e-8",
                "topology": "2x4",
            },
            "regime": "prefill",
            "components": base_comps,
            "model_overrides": {
                "name": "llama3_1_405b",
                **base_params,
            },
            "parallelism": {
                "tp": 1,
                "dp": 8,
            },
            "serving_config": {
                "batch_size": 1,
                "prompt_len": 256,
                "active_tokens": 256,
                "context_len": 256,
                "weight_dtype": "bf16",
                "kv_dtype": "bf16",
            },
        }
        og = api_mod.build_op_graph(spec)
        policy = api_mod.FusionPolicy(enforce_vmem_feasibility=True)
        groups = [{
            "id":
            "ffn_fused",
            "ops": [
                "ffn/dense_ffn::gate_up",
                "ffn/dense_ffn::swiglu",
                "ffn/dense_ffn::down",
            ],
        }]
        res = api_mod.evaluate_fusion_groups(og, groups, policy=policy)
        g = res.groups[0]
        usable_vmem_mib = g["vmem_capacity_mib"] * policy.vmem_usable_frac
        self.assertLessEqual(g["vmem_untiled_mib"], usable_vmem_mib)
        self.assertLess(usable_vmem_mib, g["vmem_tiled_mib"])
        self.assertTrue(g["vmem_feasible"])
        self.assertFalse(g["vmem_requires_tiling"])

    def test_preindexed_duplicate_node_indices_within_group_deduplicated(
            self) -> None:
        """Duplicate node indices inside a pre-indexed group are deduplicated without double-counting."""
        from core import fusion as fusion_mod

        base_params, base_comps = fixtures.get_arch_fixture("llama3_8b")
        spec = {
            "model": "custom",
            "tpu": {
                "accelerator_type": "v6e-8",
                "topology": "2x4",
            },
            "regime": "decode",
            "components": base_comps,
            "model_overrides": {
                "name": "llama3_8b",
                **base_params,
            },
            "parallelism": {
                "tp": 1,
                "dp": 8,
            },
            "serving_config": {
                "batch_size": 32,
                "context_len": 4096,
                "weight_dtype": "bf16",
                "kv_dtype": "bf16",
            },
        }
        og = api_mod.build_op_graph(spec)
        lg = og.cells["decode"].layer_kinds["dense"]

        resolved = fusion_mod._resolve_preindexed_groups_for_layer(
            lg, [[0, 0, 1]], FusionPolicy())
        self.assertEqual(resolved[0].member_indices, (0, 1))

        res_dup = api_mod.evaluate_fusion_groups(og, {"dense": [[0, 0, 1]]})
        res_clean = api_mod.evaluate_fusion_groups(og, {"dense": [[0, 1]]})

        self.assertEqual(
            res_dup.groups[0]["member_op_ids"],
            res_clean.groups[0]["member_op_ids"],
        )
        self.assertEqual(
            res_dup.groups[0]["fused_floor_ms"],
            res_clean.groups[0]["fused_floor_ms"],
        )
        self.assertEqual(
            res_dup.by_cell["decode"]["custom_fused_total_ms"],
            res_clean.by_cell["decode"]["custom_fused_total_ms"],
        )

    def test_custom_fusion_group_dominant_unit_picks_vpu_when_vpu_exceeds_mxu(
            self) -> None:
        """Custom multi-op fusion group sets unit='vpu' when sum_vpu_ms > sum_mxu_ms."""
        spec = {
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
            "prefill",
            "parallelism": {
                "tp": 1,
                "dp": 1,
                "ep": 1,
                "attn_dp": 8,
            },
            "serving_config": {
                "batch_size": 8,
                "prompt_len": 1024,
                "context_len": 1024,
                "weight_dtype": "fp8",
                "kv_dtype": "fp8",
                "use_fp8_gemm": True,
            },
            "backend_options": {
                "analytic_roofline": {
                    "conventions": {
                        "linear_attention_output_gate": True,
                        "linear_attention_state_dtype": "bf16",
                        "gdn_non_chunked_prefill": True,
                        "include_lm_head": False,
                        "count_norm_ops": False,
                    }
                }
            },
        }
        fg = api_mod.evaluate_fusion_groups(
            api_mod.build_op_graph(spec),
            [{
                "id":
                "fuse_gdn",
                "ops": [
                    "attention/gdn::in_proj",
                    "attention/gdn::short_conv1d",
                    "attention/gdn::state_recurrence",
                ],
            }],
        )
        row = [r for r in fg.rows if r["op_id"] == "fused::fuse_gdn"][0]
        self.assertGreater(row["vpu_ms"], row["mxu_ms"])
        self.assertEqual((row["unit"], row["bound_by"]), ("vpu", "VPU"))
        self.assertEqual(fg.groups[0]["bound_by"], "VPU")
        sub_units = {
            r["op_id"]: (r["unit"], r["bound_by"])
            for r in fg.rows
            if r["role"] == "sub" and r["parent"] == "Fused: fuse_gdn"
        }
        self.assertEqual(
            sub_units,
            {
                "attention/gdn::in_proj": ("mxu", "MXU"),
                "attention/gdn::short_conv1d": ("vpu", "VPU"),
                "attention/gdn::state_recurrence": ("vpu", "VPU"),
            },
        )


if __name__ == "__main__":
    unittest.main()
