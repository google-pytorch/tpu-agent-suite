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
"""Serving parity tests for GLM-5.2-FP8 (DSA, PP, PCP, DCP, w8a16, hierarchical_ag)."""

from __future__ import annotations

import copy
import unittest
from typing import Any

from package.tests.tpu_train_roofline import RooflineImportGuard
from package.tests.tpu_train_roofline.fixtures import (GLM52_COMPONENTS,
                                                       GLM52_MODEL_OVERRIDES)

_IMPORT_GUARD = RooflineImportGuard()
run_roofline_spec: Any = None
pp_default_partition: Any = None
indexer_layer_ids: Any = None


def setUpModule() -> None:
    global run_roofline_spec, pp_default_partition, indexer_layer_ids
    api_mod, agg_mod = _IMPORT_GUARD.enter("api", "core.aggregator")
    run_roofline_spec = api_mod.evaluate_roofline_spec
    pp_default_partition = agg_mod.pp_default_partition
    indexer_layer_ids = agg_mod.indexer_layer_ids


def tearDownModule() -> None:
    _IMPORT_GUARD.exit()


_GLM52_MODEL_OVERRIDES: dict[str, Any] = {
    k: v
    for k, v in GLM52_MODEL_OVERRIDES.items()
    if k not in ("indexer_freq", "indexer_offset")
} | {
    "name": "glm-5.2-fp8",
    "indexer_layers": 78,
}

_GLM52_COMPONENTS: list[dict[str, Any]] = GLM52_COMPONENTS


def _make_glm52_spec(
    *,
    regime: str = "decode",
    hardware: str = "v7x_2x2x2",
    parallelism: dict[str, Any] | None = None,
    serving_config: dict[str, Any] | None = None,
    model_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    mo = copy.deepcopy(_GLM52_MODEL_OVERRIDES)
    if model_overrides:
        mo.update(model_overrides)
    return {
        "model": "custom",
        "hardware": hardware,
        "regime": regime,
        "components": copy.deepcopy(_GLM52_COMPONENTS),
        "model_overrides": mo,
        "parallelism": parallelism or {
            "tp": 2,
            "dp": 8,
            "ep": 16,
            "ep_comm": "hierarchical_ag"
        },
        "serving_config": serving_config or {
            "batch_size": 128,
            "context_len": 9216,
            "weight_dtype": "fp8",
            "kv_dtype": "fp8",
            "kv_write_dtype": "bf16",
            "ep_dispatch_dtype": "fp8",
            "ep_combine_dtype": "bf16",
            "mla_absorb_decode": True,
        },
    }


class Glm52ServingParityTest(unittest.TestCase):
    """Tests GLM-5.2-FP8 serving features across 8k/1k, 256k/1k, and 128k configs."""

    def test_dsa_indexer_and_sparse_mla_at_128k_context(self) -> None:
        """DSA reduces MLA KV cache read & attention FLOPs from S_kv=131072 to K_idx=2048."""
        sparse_spec = _make_glm52_spec(
            regime="decode",
            hardware="v7x_1",
            parallelism={
                "tp": 2,
                "dp": 1,
                "ep": 2
            },
            serving_config={
                "batch_size": 4,
                "context_len": 131072,
                "weight_dtype": "fp8",
                "kv_dtype": "fp8",
                "mla_absorb_decode": True,
            },
        )
        dense_spec = _make_glm52_spec(
            regime="decode",
            hardware="v7x_1",
            parallelism={
                "tp": 2,
                "dp": 1,
                "ep": 2
            },
            serving_config={
                "batch_size": 4,
                "context_len": 131072,
                "weight_dtype": "fp8",
                "kv_dtype": "fp8",
                "mla_absorb_decode": True,
            },
            model_overrides={
                "indexer_layers": 0,
                "use_dsa_sparse_attention": False,
            },
        )
        dense_spec["components"] = [
            c for c in dense_spec["components"]
            if c["component"] != "attention/dsa_indexer"
        ]

        sparse_res = run_roofline_spec(sparse_spec).native_result
        dense_res = run_roofline_spec(dense_spec).native_result

        sparse_mods = {m["id"]: m for m in sparse_res["modules"]}
        dense_mods = {m["id"]: m for m in dense_res["modules"]}
        self.assertIn("dsa_indexer", sparse_mods)
        self.assertEqual(sparse_mods["dsa_indexer"]["layer_count"], 78)

        # Check DSA indexer uses BF16 MXU for projections and FP8 MXU for Q_idx @ K_idx^T
        idx_pipes = {
            t["name"]: t["pipe"]
            for t in sparse_mods["dsa_indexer"]["compute_terms"]
        }
        self.assertEqual(idx_pipes["DSA Indexer Q Projection (W_q_idx)"],
                         "Peak_MXU_BF16")
        self.assertEqual(idx_pipes["DSA Indexer K Projection (W_k_idx)"],
                         "Peak_MXU_BF16")
        self.assertEqual(
            idx_pipes["DSA Indexer Head Weights Projection (w_proj)"],
            "Peak_MXU_BF16")
        self.assertEqual(
            idx_pipes["DSA Indexer FP8 Logits Matmul (Q_idx @ K_idx^T)"],
            "Peak_MXU_FP8")

        # Sparse MLA reads 2048 tokens instead of 131072 tokens (~64x reduction on KV read)
        sparse_kv_terms = [
            t for t in sparse_mods["mla_attn"]["memory_terms"]
            if t["tensor_class"] == "kv_cache" and "Read" in t["name"]
        ]
        dense_kv_terms = [
            t for t in dense_mods["mla_attn"]["memory_terms"]
            if t["tensor_class"] == "kv_cache" and "Read" in t["name"]
        ]
        self.assertEqual(len(sparse_kv_terms), 1)
        self.assertAlmostEqual(
            dense_kv_terms[0]["value"] / sparse_kv_terms[0]["value"],
            (131072.0 + 1.0) / (2048.0 + 1.0),
            places=5,
        )

        # Resident KV cache includes 132 B/tok DSA indexer K cache across 78 layers
        self.assertGreater(
            sparse_res["hbm_budget"]["kv_cache_gb"],
            dense_res["hbm_budget"]["kv_cache_gb"],
        )

    def test_glm52_8k1k_hierarchical_ag_and_bf16_router_pipe(self) -> None:
        """Verifies GLM-5.2 8k/1k 2x2x2 decode & prefill with hierarchical_ag and BF16 router."""
        dec_spec = _make_glm52_spec(
            regime="decode",
            hardware="v7x_2x2x2",
            parallelism={
                "tp": 2,
                "dp": 8,
                "ep": True,
                "ep_comm": "hierarchical_ag"
            },
            serving_config={
                "batch_size": 128,
                "context_len": 9216,
                "weight_dtype": "fp8",
                "kv_dtype": "fp8",
                "kv_write_dtype": "bf16",
                "ep_dispatch_dtype": "fp8",
                "ep_combine_dtype": "bf16",
                "mla_absorb_decode": True,
            },
        )
        res = run_roofline_spec(dec_spec).native_result
        mods = {m["id"]: m for m in res["modules"]}
        moe = mods["moe_ffn"]

        # Router gate GEMM defaults to Peak_MXU_BF16 even when routed experts run FP8
        compute_by_name = {t["name"]: t for t in moe["compute_terms"]}
        self.assertEqual(
            compute_by_name["MoE Router Gate GEMM (S_q = 1)"]["pipe"],
            "Peak_MXU_BF16",
        )
        self.assertEqual(
            compute_by_name["Routed Experts Gate & Up GEMMs (S_q = 1)"]
            ["pipe"],
            "Peak_MXU_FP8",
        )
        self.assertEqual(
            compute_by_name["Routed Experts Down GEMM (S_q = 1)"]["pipe"],
            "Peak_MXU_FP8",
        )

        # Hierarchical AllGather dispatch term is emitted on EP=16
        comm_names = [t["name"] for t in moe["comm_terms"]]
        self.assertIn("MoE EP Dispatch Hierarchical AllGather", comm_names)
        self.assertIn("MoE EP Combine ReduceScatter", comm_names)
        self.assertTrue(res["hbm_budget"]["fits_in_hbm"])

    def test_glm52_256k1k_dcp_and_pcp_collectives(self) -> None:
        """Verifies DCP (two_ag vs single_ag) in decode and PCP (ring vs allgather) in prefill."""
        dcp_two_ag = run_roofline_spec(
            _make_glm52_spec(
                regime="decode",
                hardware="v7x_2x2x2",
                parallelism={
                    "tp": 2,
                    "dp": 1,
                    "dcp": 8,
                    "ep": 16,
                    "ep_comm": "hierarchical_ag"
                },
                serving_config={
                    "batch_size": 16,
                    "context_len": 263168,
                    "weight_dtype": "fp8",
                    "kv_dtype": "fp8",
                    "dcp_indexer_gather": "two_ag",
                    "mla_absorb_decode": True,
                },
            )).native_result
        dcp_single_ag = run_roofline_spec(
            _make_glm52_spec(
                regime="decode",
                hardware="v7x_2x2x2",
                parallelism={
                    "tp": 2,
                    "dp": 1,
                    "dcp": 8,
                    "ep": 16,
                    "ep_comm": "hierarchical_ag"
                },
                serving_config={
                    "batch_size": 16,
                    "context_len": 263168,
                    "weight_dtype": "fp8",
                    "kv_dtype": "fp8",
                    "dcp_indexer_gather": "single_ag",
                    "mla_absorb_decode": True,
                },
            )).native_result
        dcp_off = run_roofline_spec(
            _make_glm52_spec(
                regime="decode",
                hardware="v7x_2x2x2",
                parallelism={
                    "tp": 2,
                    "dp": 1,
                    "dcp": 1,
                    "ep": 16,
                    "ep_comm": "hierarchical_ag"
                },
                serving_config={
                    "batch_size": 16,
                    "context_len": 263168,
                    "weight_dtype": "fp8",
                    "kv_dtype": "fp8",
                    "mla_absorb_decode": True,
                },
            )).native_result

        # DCP=8 divides per-core KV cache residency by 8
        self.assertAlmostEqual(
            dcp_off["hbm_budget"]["kv_cache_gb"] /
            dcp_two_ag["hbm_budget"]["kv_cache_gb"],
            8.0,
            places=5,
        )
        # two_ag has num_calls=2.0 vs num_calls=1.0 in single_ag
        idx_two = {m["id"]: m for m in dcp_two_ag["modules"]}["dsa_indexer"]
        idx_one = {m["id"]: m for m in dcp_single_ag["modules"]}["dsa_indexer"]
        self.assertEqual(idx_two["comm_terms"][0]["num_calls"], 2.0)
        self.assertEqual(idx_one["comm_terms"][0]["num_calls"], 1.0)

        # Prefill PCP=8: ring shards KV residency by 8 whereas allgather replicates KV cache
        pcp_ring = run_roofline_spec(
            _make_glm52_spec(
                regime="prefill",
                hardware="v7x_2x2x2",
                parallelism={
                    "tp": 2,
                    "dp": 1,
                    "pcp": 8,
                    "ep": 16,
                    "ep_comm": "hierarchical_ag"
                },
                serving_config={
                    "batch_size": 1,
                    "prompt_len": 8192,
                    "context_len": 262144,
                    "kv_prefix": 253952,
                    "active_tokens": 8192,
                    "weight_dtype": "fp8",
                    "kv_dtype": "fp8",
                    "pcp_kv_strategy": "ring",
                },
            )).native_result
        pcp_ag = run_roofline_spec(
            _make_glm52_spec(
                regime="prefill",
                hardware="v7x_2x2x2",
                parallelism={
                    "tp": 2,
                    "dp": 1,
                    "pcp": 8,
                    "ep": 16,
                    "ep_comm": "hierarchical_ag"
                },
                serving_config={
                    "batch_size": 1,
                    "prompt_len": 8192,
                    "context_len": 262144,
                    "kv_prefix": 253952,
                    "active_tokens": 8192,
                    "weight_dtype": "fp8",
                    "kv_dtype": "fp8",
                    "pcp_kv_strategy": "allgather",
                },
            )).native_result
        self.assertAlmostEqual(
            pcp_ag["hbm_budget"]["kv_cache_gb"] /
            pcp_ring["hbm_budget"]["kv_cache_gb"],
            8.0,
            places=5,
        )
        # At 256k context with 8k chunk, allgather moves only new tokens -> smaller comm than ring
        self.assertLess(
            pcp_ag["summary"]["total_comm_time_ms"],
            pcp_ring["summary"]["total_comm_time_ms"],
        )

    def test_pipeline_parallelism_uneven_partition_and_p2p_handoff(
            self) -> None:
        """PP=4 on 78-layer GLM-5.2 partitions [19, 20, 20, 19] and prices P2P handoff."""
        pp1_res = run_roofline_spec(
            _make_glm52_spec(
                regime="decode",
                hardware="v7x_2x2x2",
                parallelism={
                    "tp": 4,
                    "pp": 1,
                    "dp": 1,
                    "ep": 4
                },
                serving_config={
                    "batch_size": 32,
                    "context_len": 8192,
                    "weight_dtype": "fp8",
                    "kv_dtype": "fp8",
                },
            )).native_result
        pp4_res = run_roofline_spec(
            _make_glm52_spec(
                regime="decode",
                hardware="v7x_2x2x2",
                parallelism={
                    "tp": 4,
                    "pp": 4,
                    "dp": 1,
                    "ep": 4
                },
                serving_config={
                    "batch_size": 32,
                    "context_len": 8192,
                    "weight_dtype": "fp8",
                    "kv_dtype": "fp8",
                },
            )).native_result

        pp_info = pp4_res["summary"]["pp_stages"]
        self.assertEqual(pp_info["stage_layers"], [19, 20, 20, 19])
        self.assertGreater(pp_info["handoff_time_ms"], 0.0)
        # Stage 0 has 3 dense + 16 MoE layers, whereas Stage 1 & 2 have 20 MoE layers
        self.assertLess(pp_info["stage_weights_gb"][0],
                        pp_info["stage_weights_gb"][2])
        self.assertLess(
            pp4_res["hbm_budget"]["model_weights_gb"],
            pp1_res["hbm_budget"]["model_weights_gb"] * 0.35,
        )
        mod_ids = {m["id"] for m in pp4_res["modules"]}
        self.assertIn("pp_p2p_handoff", mod_ids)

    def test_w8a16_widest_operand_mxu_pipe(self) -> None:
        """w8a16 (weight_dtype='fp8', act_dtype='bf16') uses Peak_MXU_BF16 + 1-byte weights."""
        w8a16 = run_roofline_spec(
            _make_glm52_spec(
                regime="prefill",
                hardware="v7x_2x2x2",
                parallelism={
                    "tp": 2,
                    "dp": 8,
                    "ep": 16
                },
                serving_config={
                    "batch_size": 8,
                    "prompt_len": 2048,
                    "context_len": 2048,
                    "weight_dtype": "fp8",
                    "act_dtype": "bf16",
                    "kv_dtype": "fp8",
                },
            )).native_result
        w8a8 = run_roofline_spec(
            _make_glm52_spec(
                regime="prefill",
                hardware="v7x_2x2x2",
                parallelism={
                    "tp": 2,
                    "dp": 8,
                    "ep": 16
                },
                serving_config={
                    "batch_size": 8,
                    "prompt_len": 2048,
                    "context_len": 2048,
                    "weight_dtype": "fp8",
                    "act_dtype": "fp8",
                    "kv_dtype": "fp8",
                },
            )).native_result

        # Resident weights are identical (1-byte FP8 in both w8a16 and w8a8)
        self.assertAlmostEqual(
            w8a16["hbm_budget"]["model_weights_gb"],
            w8a8["hbm_budget"]["model_weights_gb"],
            places=6,
        )
        # Compute pipe in w8a16 is Peak_MXU_BF16 vs Peak_MXU_FP8 in w8a8 (~2x compute time)
        moe_w8a16 = {m["id"]: m for m in w8a16["modules"]}["moe_ffn"]
        moe_w8a8 = {m["id"]: m for m in w8a8["modules"]}["moe_ffn"]
        routed_16 = [
            t for t in moe_w8a16["compute_terms"]
            if "Routed Experts" in t["name"]
        ][0]
        routed_8 = [
            t for t in moe_w8a8["compute_terms"]
            if "Routed Experts" in t["name"]
        ][0]
        self.assertEqual(routed_16["pipe"], "Peak_MXU_BF16")
        self.assertEqual(routed_8["pipe"], "Peak_MXU_FP8")
        self.assertAlmostEqual(
            routed_16["time_ns"] / routed_8["time_ns"],
            2.0,
            places=5,
        )

    def test_pp_partition_remainder_indexer_ids_and_non_vanishing_components(
            self) -> None:
        """Checks vLLM PP remainder order, GLM-5.2 indexer_layer_ids, and non-vanishing PP ops."""
        self.assertEqual(pp_default_partition(61, 2), [31, 30])
        self.assertEqual(pp_default_partition(7, 4), [2, 2, 2, 1])
        self.assertEqual(pp_default_partition(78, 4), [19, 20, 20, 19])

        expected_glm52_ids = {0, 1, 2} | set(range(6, 78, 4))
        self.assertEqual(len(expected_glm52_ids), 21)
        self.assertEqual(
            indexer_layer_ids(78, 21, freq=4, offset=3),
            expected_glm52_ids,
        )

        # Non-hardcoded layer_count=1 component must not vanish on stage 0,
        # and attention/dsa_indexer with layer_count='L' and unset L_dsa distributes cleanly.
        spec = {
            "model":
            "custom",
            "hardware":
            "v7x_2x2x2",
            "regime":
            "training",
            "components": [
                {
                    "id": "dsa_all",
                    "component": "attention/dsa_indexer",
                    "layer_count": "L",
                },
                {
                    "id": "mla",
                    "component": "attention/mla",
                    "layer_count": "L",
                },
                {
                    "id": "custom_once",
                    "component": "primitives/custom_kernel",
                    "layer_count": 1,
                    "params": {
                        "compute_terms": [{
                            "name": "Custom Op",
                            "formula": "2 * B * S * D",
                            "pipe": "Peak_MXU_BF16",
                        }],
                        "memory_terms": [{
                            "name": "Custom Weight",
                            "formula": "D * D * bytes_weight_read",
                            "tensor_class": "weight",
                        }],
                    },
                },
            ],
            "model_overrides": {
                "L": 8,
                "D": 4096,
                "H_q": 32,
                "D_cq": 1536,
                "D_c": 512,
                "D_nope": 128,
                "D_rope": 64,
                "D_v": 128,
                "H_idx": 32,
                "D_idx": 128,
                "K_idx": 2048,
            },
            "parallelism": {
                "tp": 2,
                "pp": 4,
                "dp": 2,
                "fsdp": 1,
                "pp_stage_index": 0,
            },
            "training_config": {
                "global_batch_size": 16,
                "seq_len": 4096,
                "fsdp_comm_overlap_window": "default",
            },
        }
        res = run_roofline_spec(spec).native_result
        mods = {m["id"]: m for m in res["modules"]}
        self.assertIn("custom_once", mods)
        self.assertEqual(mods["custom_once"]["layer_count"], 1)
        self.assertIn("dsa_all", mods)
        self.assertEqual(mods["dsa_all"]["layer_count"], 2)
        # DSA indexer training emits DP grad AllReduce when DP > 1
        self.assertTrue(
            any(t["axis"] == "DP" for t in mods["dsa_all"]["comm_terms"]))
        # P2P handoff is included in MegaKernel communication time
        self.assertGreater(
            res["summary"]["megakernel"]["communication_time_ms"],
            0.0,
        )

    def test_kv_write_dtype_preserves_megakernel_kv_bytes_and_no_double_pad(
            self) -> None:
        """Verifies kv_write_dtype keeps unavoidable KV writes in MegaKernel and avoids double pad."""
        pref_spec = _make_glm52_spec(
            regime="prefill",
            hardware="v7x_2x2x2",
            parallelism={
                "tp": 2,
                "dp": 1,
                "ep": 2,
            },
            serving_config={
                "batch_size": 2,
                "prompt_len": 4096,
                "context_len": 4096,
                "weight_dtype": "fp8",
                "kv_dtype": "fp8",
                "kv_write_dtype": "bf16",
            },
        )
        res = run_roofline_spec(pref_spec).native_result
        mla_mod = {m["id"]: m for m in res["modules"]}["mla_attn"]
        kv_write_terms = [
            t for t in mla_mod["memory_terms"]
            if "Latent KV Cache Write" in t["name"]
        ]
        self.assertEqual(len(kv_write_terms), 2)
        self.assertEqual(kv_write_terms[0]["tensor_class"], "kv_cache")
        self.assertEqual(kv_write_terms[1]["tensor_class"], "activation")
        self.assertGreater(
            res["summary"]["megakernel"]["unavoidable_memory"]
            ["kv_cache_bytes"],
            0.0,
        )
        # Indexer K-cache write defaults to fp8 / kv_cache even when main kv_write_dtype=bf16
        idx_mod = {m["id"]: m for m in res["modules"]}["dsa_indexer"]
        idx_k_writes = [
            t for t in idx_mod["memory_terms"]
            if t["name"] == "DSA Indexer K Cache Write"
        ]
        self.assertEqual(len(idx_k_writes), 1)
        self.assertEqual(idx_k_writes[0]["dtype"], "fp8")
        self.assertEqual(idx_k_writes[0]["tensor_class"], "kv_cache")

        # flash_systolic_underfill must NOT halve already-padded DSA indexer logits
        underfill_spec = copy.deepcopy(pref_spec)
        underfill_spec["hw_overrides"] = {"flash_systolic_underfill": True}
        res_underfill = run_roofline_spec(underfill_spec).native_result
        idx_underfill = {
            m["id"]: m
            for m in res_underfill["modules"]
        }["dsa_indexer"]
        logits_base = [
            t for t in idx_mod["compute_terms"] if "Logits Matmul" in t["name"]
        ][0]
        logits_underfill = [
            t for t in idx_underfill["compute_terms"]
            if "Logits Matmul" in t["name"]
        ][0]
        self.assertAlmostEqual(
            logits_base["peak_tflops"],
            logits_underfill["peak_tflops"],
            places=6,
        )

    def test_routed_expert_bf16_fallback_without_explicit_act_dtype(
            self) -> None:
        """Routed experts with bf16 weights fall back to Peak_MXU_BF16 even if use_fp8_gemm=True."""
        spec = _make_glm52_spec(
            regime="decode",
            hardware="v7x_1",
            parallelism={
                "tp": 2,
                "dp": 1,
                "ep": 2,
            },
            serving_config={
                "batch_size": 4,
                "context_len": 1024,
                "weight_dtype": "fp8",
                "kv_dtype": "fp8",
                "routed_weight_dtype": "bf16",
                "routed_weight_read_dtype": "bf16",
                "use_fp8_gemm": True,
            },
        )
        res = run_roofline_spec(spec).native_result
        moe = {m["id"]: m for m in res["modules"]}["moe_ffn"]
        routed = [
            t for t in moe["compute_terms"] if "Routed Experts" in t["name"]
        ][0]
        self.assertEqual(routed["pipe"], "Peak_MXU_BF16")


if __name__ == "__main__":
    unittest.main()
