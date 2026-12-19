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
"""Tests for op_table.py, op_descriptors reconciliation, and Step 3/4 SQL joins."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sqlite3
import tempfile
import unittest
from typing import Any

from package.tests.tpu_train_roofline import RooflineImportGuard
from package.tests.tpu_train_roofline.fixtures import glm52_spec

_IMPORT_GUARD = RooflineImportGuard()
cli_mod: Any = None
fusion_mod: Any = None
op_table_mod: Any = None
presets_mod: Any = None


def setUpModule() -> None:
    global cli_mod, fusion_mod, op_table_mod, presets_mod
    cli_mod, fusion_mod, op_table_mod, presets_mod = _IMPORT_GUARD.enter(
        "cli", "core.fusion", "op_table", "presets")


def tearDownModule() -> None:
    _IMPORT_GUARD.exit()


class OpTableAndSqlJoinTest(unittest.TestCase):
    """Tests op_table invariants, 0-based layer schedules, and Step 3/4 SQL joins."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = glm52_spec(
            use_tpu_object=True,
            serving_config={
                "kv_write_dtype": "bf16",
                "ep_dispatch_dtype": "fp8",
                "ep_combine_dtype": "bf16",
            },
        )
        cls.cells = [
            {
                "name": "prefill",
                "tokens": 8192,
                "kv_len": 8192,
                "batch": 1,
                "mnbt": 1024,
            },
            {
                "name": "decode",
                "tokens": 64,
                "kv_len": 9216,
                "batch": 64,
                "mnbt": 1024,
            },
        ]
        cls.data = op_table_mod.build_op_table(
            cls.spec,
            cells=cls.cells,
            fusion_mode="both",
            rows_filter=["MLA: QK Rope", "MLA: Query Down Proj"],
        )

    def test_layer_type_map_covers_every_layer_once(self) -> None:
        """GLM-5.2, SWA+Global, and GDN+GQA schedules preserve exact counts."""
        kinds = self.data["layer_types"]
        self.assertEqual(kinds["dense_idx"]["layers"], [0, 1, 2])
        self.assertEqual(kinds["moe_idx"]["layers"][:3], [6, 10, 14])
        self.assertEqual(
            {
                k: v["count"]
                for k, v in kinds.items()
            },
            {
                "dense_idx": 3,
                "moe_idx": 18,
                "moe": 57
            },
        )
        every = sorted(i for v in kinds.values() for i in v["layers"])
        self.assertEqual(every, list(range(78)))

        # Divisible SWA+Global (60 layers: 50 SWA + 10 global)
        swa_lt = presets_mod.resolve_layer_types_schedule(
            {
                "L": 60,
                "L_swa": 50,
                "L_global": 10,
                "E": 1
            },
            {},
        )
        self.assertEqual(swa_lt["dense_swa"]["count"], 50)
        self.assertEqual(swa_lt["dense_global"]["count"], 10)
        self.assertEqual(
            sorted(i for v in swa_lt.values() for i in v["layers"]),
            list(range(60)),
        )

        # Non-divisible SWA+Global (30 layers: 23 SWA + 7 global)
        swa_nondiv = presets_mod.resolve_layer_types_schedule(
            {
                "L": 30,
                "L_swa": 23,
                "L_global": 7,
                "E": 1
            },
            {},
        )
        self.assertEqual(swa_nondiv["dense_swa"]["count"], 23)
        self.assertEqual(swa_nondiv["dense_global"]["count"], 7)
        self.assertEqual(
            sorted(i for v in swa_nondiv.values() for i in v["layers"]),
            list(range(30)),
        )

        # Non-divisible GDN+GQA (45 layers: 34 GDN + 11 GQA)
        gdn_nondiv = presets_mod.resolve_layer_types_schedule(
            {
                "L": 45,
                "L_gdn": 34,
                "L_gqa": 11,
                "E": 256,
                "L_moe": 45
            },
            {"full_attention_interval": 4},
        )
        self.assertEqual(gdn_nondiv["moe_gdn"]["count"], 34)
        self.assertEqual(gdn_nondiv["moe_gqa"]["count"], 11)
        self.assertEqual(
            sorted(i for v in gdn_nondiv.values() for i in v["layers"]),
            list(range(45)),
        )

    def test_sub_rows_parent_grouping_and_bound_by_enum(self) -> None:
        """FlashAttention sub-ops link to their fused parent and are not double-counted."""
        qk_rope = next(
            r for r in self.data["rows"]
            if r["regime"] == "decode" and r["layer_kind"] == "moe_idx"
            and r["operator"] == "MLA: QK Rope")
        self.assertEqual(qk_rope["role"], "sub")
        self.assertEqual(qk_rope["parent"], "MLA: Flash Attention QK+AV")
        self.assertEqual(qk_rope["count_per_step"], 18)
        self.assertIn(qk_rope["bound_by"], ("HBM", "MXU", "VPU", "collective"))
        self.assertTrue(
            all(r["parent"] is None for r in self.data["rows"]
                if r["role"] != "sub"))
        bounds = {r["bound_by"] for r in self.data["rows"]}
        self.assertIn("collective", bounds)
        self.assertNotIn("ICI", bounds)

    def test_every_mxu_row_shape_reproduces_flops_and_passes_reconcile(
            self) -> None:
        """Verifies OpDescriptor.flops directly against shape and checks by_cell fusion."""
        prefill_reg = self.data["regimes"]["prefill"]
        self.assertEqual(
            (
                prefill_reg["tokens"],
                prefill_reg["kv_len"],
                prefill_reg["batch"],
                prefill_reg["passes"],
            ),
            (8192, 8192, 1, 8),
        )

        # Directly verify OpDescriptor.flops and compute_time_ns against shape
        _, dec_outs, dec_syms = op_table_mod.evaluate_pass_components(
            self.spec)
        mxu_dim = float(dec_syms["MXU_DIM"])
        for comp_out, ctx in dec_outs:
            for op in comp_out.op_descriptors:
                if op.unit == "mxu" and op.role in ("op", "sub"):
                    s = op.shape
                    self.assertIsNotNone(s)
                    k_val = float(s["k"])
                    k_eff = (max(k_val, mxu_dim) if
                             (ctx.conventions.mxu_contraction_padding
                              and k_val > 0.0) else k_val)
                    expected_flops = (2.0 * float(s["batch"]) * float(s["m"]) *
                                      k_eff * float(s["n"]) *
                                      float(s["n_mat"]))
                    self.assertAlmostEqual(
                        op.flops,
                        expected_flops,
                        delta=max(1.0, expected_flops * 1e-9),
                    )
                    peak = float(dec_syms[op.compute_pipe])
                    self.assertAlmostEqual(
                        op.compute_time_ns,
                        op.flops / (peak * 1e3),
                        places=6,
                    )

        for r in self.data["rows"]:
            if r["regime"] == "prefill":
                self.assertEqual(r["passes"], 8)
            else:
                self.assertEqual(r["passes"], 1)
            self.assertAlmostEqual(
                r["floor_ms_per_pass"] * r["passes"],
                r["floor_ms"],
                places=9,
            )
            self.assertAlmostEqual(
                r["floor_ms"] * r["count_per_step"],
                r["layer_total_ms"],
                places=9,
            )
            if r["unit"] == "collective" and r["role"] == "op":
                self.assertIsNone(r["shape"])
                self.assertIn("shape", r["comment"])
            elif r["unit"] == "mxu" and r["role"] in ("op", "sub"):
                self.assertIsNotNone(r["shape"])
                self.assertTrue(r["shape"]["dtype"])

        # Prefill QK Rope attends over growing context per chunk -> carries by_pass
        pre_qk_rope = next(
            r for r in self.data["rows"]
            if r["regime"] == "prefill" and r["layer_kind"] == "moe_idx"
            and r["operator"] == "MLA: QK Rope")
        self.assertIn("by_pass", pre_qk_rope["shape"])
        self.assertEqual(len(pre_qk_rope["shape"]["by_pass"]), 8)

        # Multi-cell fusion_comparison emits per-cell entries (no mixed scalar sum)
        fc = self.data["fusion_comparison"]
        self.assertNotIn("unfused_total_ms", fc)
        self.assertIn("by_cell", fc)
        for c_name in ("prefill", "decode"):
            c_fc = fc["by_cell"][c_name]
            self.assertLessEqual(c_fc["megakernel_total_ms"],
                                 c_fc["unfused_total_ms"])
            self.assertGreaterEqual(c_fc["speedup_x"], 1.0)

    def test_prefill_batch_gt_1_and_peak_kv_mib(self) -> None:
        """Prefill cells with batch > 1 do not inflate S/kv_mib and report peak kv_mib."""
        gqa_spec = {
            "model":
            "custom",
            "tpu": {
                "accelerator_type": "v6e-8",
                "topology": "2x4"
            },
            "regime":
            "prefill",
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
            ],
            "model_overrides": {
                "name": "llama3-8b",
                "L": 32,
                "D": 4096,
                "F": 14336,
                "H_q": 32,
                "H_kv": 8,
                "D_h": 128,
            },
            "parallelism": {
                "tp": 8,
                "dp": 1
            },
            "serving_config": {
                "batch_size": 1,
                "prompt_len": 1024,
                "weight_dtype": "bf16",
                "kv_dtype": "bf16",
            },
        }
        # Compare batch=1 (1024 tok, kv=1024) vs batch=4 (4096 tok, kv=1024)
        tbl = op_table_mod.build_op_table(
            gqa_spec,
            cells=[
                {
                    "name": "prefill_b1",
                    "tokens": 1024,
                    "kv_len": 1024,
                    "batch": 1,
                    "mnbt": 0,
                },
                {
                    "name": "prefill_b4",
                    "tokens": 4096,
                    "kv_len": 1024,
                    "batch": 4,
                    "mnbt": 0,
                },
                {
                    "name": "prefill_b4_chunked",
                    "tokens": 4096,
                    "kv_len": 1024,
                    "batch": 4,
                    "mnbt": 1024,
                },
            ],
        )
        qk_b1 = next(
            r for r in tbl["rows"]
            if r["regime"] == "prefill_b1" and r["operator"] == "Attn: QK")
        qk_b4 = next(
            r for r in tbl["rows"]
            if r["regime"] == "prefill_b4" and r["operator"] == "Attn: QK")
        # Per-request context length n stays 512 (causal 0.5*1024), NOT 4x inflated
        self.assertEqual(qk_b4["shape"]["n"], qk_b1["shape"]["n"])
        # Compute scales linearly with batch (4x), NOT 16x
        self.assertAlmostEqual(qk_b4["compute_ms"] / qk_b1["compute_ms"],
                               4.0,
                               places=6)

        # Peak kv_mib on chunked prefill equals final full-context kv_mib, not chunk 0
        fa_b4 = next(r for r in tbl["rows"] if r["regime"] == "prefill_b4"
                     and r["operator"] == "Attn: Flash Attention QK+AV")
        fa_b4_ch = next(r for r in tbl["rows"]
                        if r["regime"] == "prefill_b4_chunked"
                        and r["operator"] == "Attn: Flash Attention QK+AV")
        self.assertAlmostEqual(fa_b4_ch["kv_mib"], fa_b4["kv_mib"], places=6)

    def test_custom_kernel_per_step_not_multiplied_by_layers(self) -> None:
        """A layer_count=1 primitives/custom_kernel emits once per step, not L times."""
        spec = {
            "model":
            "custom",
            "tpu": {
                "accelerator_type": "v6e-8",
                "topology": "2x4"
            },
            "regime":
            "decode",
            "components": [
                {
                    "id": "attn",
                    "component": "attention/gqa",
                    "layer_count": "L"
                },
                {
                    "id": "custom_post",
                    "component": "primitives/custom_kernel",
                    "name": "Custom Post-Step Kernel",
                    "layer_count": "1",
                    "params": {
                        "compute_terms": [{
                            "name": "Custom Matmul",
                            "formula": "2 * B * S_q * D * 1024",
                            "pipe": "Peak_MXU_BF16",
                        }],
                        "memory_terms": [{
                            "name": "Custom Weight Read",
                            "formula": "D * 1024 * bytes_weight_read",
                            "tensor_class": "weight",
                        }],
                    },
                },
            ],
            "model_overrides": {
                "name": "custom-test",
                "L": 32,
                "D": 4096,
                "H_q": 32,
                "H_kv": 8,
                "D_h": 128,
            },
            "parallelism": {
                "tp": 8,
                "dp": 1
            },
            "serving_config": {
                "batch_size": 16,
                "context_len": 2048,
                "weight_dtype": "bf16",
                "kv_dtype": "bf16",
            },
        }
        tbl = op_table_mod.build_op_table(spec)
        custom_rows = [
            r for r in tbl["rows"]
            if r["operator"] == "Custom Post-Step Kernel"
        ]
        self.assertEqual(len(custom_rows), 1)
        self.assertEqual(custom_rows[0]["layer_kind"], "per_step")
        self.assertEqual(custom_rows[0]["count_per_step"], 1)
        self.assertAlmostEqual(
            custom_rows[0]["layer_total_ms"],
            custom_rows[0]["floor_ms"],
            places=9,
        )

    def test_op_descriptors_reconcile_with_component_totals(self) -> None:
        """Asserts sum(op_descriptors) matches component totals across components/regimes."""
        test_cases: list[tuple[str, dict[str, Any]]] = [
            (
                "gqa_prefill_dcp",
                {
                    "model":
                    "custom",
                    "hardware":
                    "v7x_2x2x2",
                    "regime":
                    "prefill",
                    "components": [{
                        "id": "attn",
                        "component": "attention/gqa",
                        "layer_count": 4,
                    }],
                    "model_overrides": {
                        "L": 4,
                        "D": 4096,
                        "H_q": 32,
                        "H_kv": 8,
                        "D_h": 128,
                    },
                    "parallelism": {
                        "tp": 2,
                        "dp": 1,
                        "dcp": 2,
                        "pcp": 2
                    },
                    "serving_config": {
                        "batch_size": 2,
                        "kv_prefix": 2048,
                        "active_tokens": 512,
                        "weight_dtype": "bf16",
                        "kv_dtype": "bf16",
                    },
                },
            ),
            (
                "mla_sparse_chunked_prefill_pcp_dcp",
                glm52_spec(
                    use_tpu_object=False,
                    regime="prefill",
                    parallelism={
                        "tp": 2,
                        "dp": 1,
                        "pcp": 2,
                        "dcp": 2,
                        "ep": False
                    },
                    serving_config={
                        "batch_size": 2,
                        "kv_prefix": 4096,
                        "active_tokens": 512,
                        "mla_absorb_decode": True,
                    },
                ),
            ),
            (
                "mla_unabsorbed_decode",
                glm52_spec(
                    use_tpu_object=False,
                    regime="decode",
                    serving_config={"mla_absorb_decode": False},
                ),
            ),
            (
                "swa_chunked_prefill_and_decode",
                {
                    "model":
                    "custom",
                    "hardware":
                    "v7x_2x2x2",
                    "regime":
                    "prefill",
                    "components": [{
                        "id": "swa",
                        "component": "attention/swa",
                        "layer_count": 4,
                    }],
                    "model_overrides": {
                        "L": 4,
                        "D": 4096,
                        "H_q": 32,
                        "H_kv": 8,
                        "D_h": 128,
                        "W_swa": 1024,
                    },
                    "parallelism": {
                        "tp": 2,
                        "dp": 1,
                        "dcp": 2,
                        "pcp": 2
                    },
                    "serving_config": {
                        "batch_size": 2,
                        "kv_prefix": 2048,
                        "active_tokens": 2048,
                        "weight_dtype": "bf16",
                        "kv_dtype": "bf16",
                    },
                },
            ),
            (
                "gdn_prefill",
                {
                    "model":
                    "custom",
                    "hardware":
                    "v7x_2x2x2",
                    "regime":
                    "prefill",
                    "components": [{
                        "id": "gdn",
                        "component": "attention/gdn",
                        "layer_count": 4,
                    }],
                    "model_overrides": {
                        "L": 4,
                        "D": 4096,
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
                        "batch_size": 2,
                        "prompt_len": 1024,
                        "weight_dtype": "bf16",
                        "kv_dtype": "bf16",
                    },
                },
            ),
            (
                "dsa_ring_pcp_prefill_no_prefix",
                glm52_spec(
                    use_tpu_object=False,
                    regime="prefill",
                    parallelism={
                        "tp": 2,
                        "dp": 1,
                        "pcp": 2,
                        "ep": False
                    },
                    serving_config={
                        "batch_size": 1,
                        "prompt_len": 4096,
                        "pcp_kv_strategy": "ring",
                    },
                ),
            ),
        ]
        for label, sp in test_cases:
            with self.subTest(case=label):
                _, comp_outs, _ = op_table_mod.evaluate_pass_components(sp)
                for comp_out, _ in comp_outs:
                    if comp_out.component_id == "norm/rmsnorm":
                        continue
                    top_ops = [
                        o for o in comp_out.op_descriptors if o.role != "sub"
                    ]
                    leaf_ops = [
                        o for o in comp_out.op_descriptors if o.role != "fused"
                    ]
                    desc_mxu_flops = sum(o.flops for o in leaf_ops
                                         if o.unit == "mxu")
                    desc_w_read = sum(o.weight_read_bytes for o in top_ops)
                    desc_w_res = sum(o.weight_resident_bytes for o in top_ops)
                    desc_kv_res = sum(o.kv_resident_bytes for o in top_ops)
                    comp_w_read = sum(m.bytes_transferred
                                      for m in comp_out.memory_terms
                                      if m.tensor_class == "weight")
                    comp_kv_mem = sum(m.bytes_transferred
                                      for m in comp_out.memory_terms
                                      if m.tensor_class == "kv_cache")
                    desc_kv_mem = sum(o.kv_read_bytes for o in top_ops)

                    # MXU FLOPs match component mxu_flops
                    self.assertAlmostEqual(
                        desc_mxu_flops,
                        comp_out.mxu_flops,
                        delta=max(1.0, comp_out.mxu_flops * 1e-6),
                        msg=f"{label}/{comp_out.component_id} MXU FLOPs",
                    )
                    # Weight read & residency match
                    self.assertAlmostEqual(
                        desc_w_read,
                        comp_w_read,
                        delta=max(1.0, comp_w_read * 1e-6),
                        msg=f"{label}/{comp_out.component_id} weight_read",
                    )
                    self.assertAlmostEqual(
                        desc_w_res,
                        comp_out.weight_bytes,
                        delta=max(1.0, comp_out.weight_bytes * 1e-6),
                        msg=f"{label}/{comp_out.component_id} weight_res",
                    )
                    self.assertAlmostEqual(
                        desc_kv_res,
                        comp_out.kv_cache_bytes,
                        delta=max(1.0, comp_out.kv_cache_bytes * 1e-6),
                        msg=f"{label}/{comp_out.component_id} kv_res",
                    )
                    self.assertAlmostEqual(
                        desc_kv_mem,
                        comp_kv_mem,
                        delta=max(1.0, comp_kv_mem * 1e-6),
                        msg=f"{label}/{comp_out.component_id} kv_mem",
                    )

    def test_sql_join_reconciles_step3_and_step4_headroom_ranking(
            self) -> None:
        """Executes Step 3 count reconciliation & Step 4 e2e ceiling ranking via SQL."""
        with tempfile.TemporaryDirectory() as tmp:
            json_path = pathlib.Path(tmp) / "roofline_data.json"
            cli_mod.main([
                "--spec",
                json.dumps(self.spec),
                "--cells",
                json.dumps(self.cells),
                "--output",
                str(json_path),
            ])
            loaded = json.loads(json_path.read_text(encoding="utf-8"))

            # Relational SQL join matching tpu-performance-optimization Steps 3 & 4
            con = sqlite3.connect(":memory:")
            con.execute("""
                CREATE TABLE roofline_rows (
                    regime TEXT,
                    layer_kind TEXT,
                    count_per_step INTEGER,
                    passes INTEGER,
                    role TEXT,
                    operator TEXT,
                    floor_ms REAL,
                    layer_total_ms REAL,
                    bound_by TEXT
                )
                """)
            con.executemany(
                "INSERT INTO roofline_rows VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(
                    r["regime"],
                    r["layer_kind"],
                    r["count_per_step"],
                    r["passes"],
                    r["role"],
                    r["operator"],
                    r["floor_ms"],
                    r["layer_total_ms"],
                    r["bound_by"],
                ) for r in loaded["rows"]],
            )
            con.execute("""
                CREATE TABLE observed_census (
                    regime TEXT,
                    operator TEXT,
                    observed_count INTEGER,
                    measured_ms REAL,
                    step_ms REAL,
                    regime_weight REAL
                )
                """)
            con.executemany(
                "INSERT INTO observed_census VALUES (?, ?, ?, ?, ?, ?)",
                [
                    ("decode", "MoE: Routed Gate & Up", 75, 48.0, 95.0, 0.70),
                    ("decode", "MLA: Query Down Proj", 78, 4.5, 95.0, 0.70),
                    ("prefill", "MoE: Routed Gate & Up", 600, 180.0, 420.0,
                     0.30),
                    ("prefill", "MLA: Query Down Proj", 624, 22.0, 420.0,
                     0.30),
                ],
            )
            # Step 3: Assert predicted_count == observed_count for every joined row
            step3_rows = con.execute("""
                WITH pred AS (
                    SELECT
                        regime,
                        operator,
                        SUM(count_per_step * passes) AS predicted_count,
                        SUM(layer_total_ms) AS floor_ms
                    FROM roofline_rows
                    WHERE role IN ('op', 'fused')
                    GROUP BY regime, operator
                )
                SELECT o.regime, o.operator, p.predicted_count, o.observed_count
                FROM observed_census o
                JOIN pred p USING (regime, operator)
                ORDER BY o.regime, o.operator
                """).fetchall()
            self.assertEqual(len(step3_rows), 4)
            for reg_n, op_n, pred_cnt, obs_cnt in step3_rows:
                self.assertEqual(
                    pred_cnt,
                    obs_cnt,
                    msg=f"Step 3 count mismatch for ({reg_n}, {op_n})",
                )

            # Step 4: E2E ceiling ranking
            ranked = con.execute("""
                WITH pred AS (
                    SELECT
                        regime,
                        operator,
                        SUM(count_per_step * passes) AS predicted_count,
                        SUM(layer_total_ms) AS floor_ms
                    FROM roofline_rows
                    WHERE role IN ('op', 'fused')
                    GROUP BY regime, operator
                )
                SELECT
                    o.operator,
                    SUM(o.regime_weight * (o.measured_ms - p.floor_ms) / o.step_ms) AS e2e_ceiling
                FROM observed_census o
                JOIN pred p USING (regime, operator)
                GROUP BY o.operator
                ORDER BY e2e_ceiling DESC
                """).fetchall()
            con.close()
            self.assertEqual(len(ranked), 2)
            self.assertEqual(ranked[0][0], "MoE: Routed Gate & Up")
            self.assertGreater(ranked[0][1], ranked[1][1])

            if importlib.util.find_spec("duckdb") is not None:
                import duckdb

                duck_con = duckdb.connect(":memory:")
                duck_con.execute("""
                    CREATE TABLE observed_census (
                        regime VARCHAR,
                        operator VARCHAR,
                        observed_count BIGINT,
                        measured_ms DOUBLE,
                        step_ms DOUBLE,
                        regime_weight DOUBLE
                    )
                    """)
                duck_con.executemany(
                    "INSERT INTO observed_census VALUES (?, ?, ?, ?, ?, ?)",
                    [
                        ("decode", "MoE: Routed Gate & Up", 75, 48.0, 95.0,
                         0.70),
                        ("decode", "MLA: Query Down Proj", 78, 4.5, 95.0,
                         0.70),
                        ("prefill", "MoE: Routed Gate & Up", 600, 180.0, 420.0,
                         0.30),
                        ("prefill", "MLA: Query Down Proj", 624, 22.0, 420.0,
                         0.30),
                    ],
                )
                duck_step3 = duck_con.sql(f"""
                    WITH pred AS (
                        SELECT
                            r.regime AS regime,
                            r.operator AS operator,
                            SUM(r.count_per_step * r.passes) AS predicted_count,
                            SUM(r.layer_total_ms) AS floor_ms
                        FROM (
                            SELECT UNNEST(rows) AS r
                            FROM read_json_auto('{json_path.as_posix()}')
                        )
                        WHERE r.role IN ('op', 'fused')
                        GROUP BY r.regime, r.operator
                    )
                    SELECT o.regime, o.operator, p.predicted_count, o.observed_count
                    FROM observed_census o
                    JOIN pred p USING (regime, operator)
                    ORDER BY o.regime, o.operator
                    """).fetchall()
                self.assertEqual(len(duck_step3), 4)
                for _, _, pred_cnt, obs_cnt in duck_step3:
                    self.assertEqual(pred_cnt, obs_cnt)
                duck_ranked = duck_con.sql(f"""
                    WITH pred AS (
                        SELECT
                            r.regime AS regime,
                            r.operator AS operator,
                            SUM(r.layer_total_ms) AS floor_ms
                        FROM (
                            SELECT UNNEST(rows) AS r
                            FROM read_json_auto('{json_path.as_posix()}')
                        )
                        WHERE r.role IN ('op', 'fused')
                        GROUP BY r.regime, r.operator
                    )
                    SELECT
                        o.operator,
                        SUM(o.regime_weight * (o.measured_ms - p.floor_ms) / o.step_ms) AS e2e_ceiling
                    FROM observed_census o
                    JOIN pred p USING (regime, operator)
                    GROUP BY o.operator
                    ORDER BY e2e_ceiling DESC
                    """).fetchall()
                duck_con.close()
                self.assertEqual(len(duck_ranked), 2)
                self.assertEqual(duck_ranked[0][0], "MoE: Routed Gate & Up")
                self.assertAlmostEqual(duck_ranked[0][1],
                                       ranked[0][1],
                                       places=6)

    def test_chunked_prefill_multipass_dominant_unit_and_bound_parity(
            self) -> None:
        """Chunked prefill aggregates mxu_ms/vpu_ms across passes in op_table and fusion."""
        gqa_spec = {
            "backend":
            "analytic_roofline",
            "model":
            "custom",
            "model_overrides": {
                "name": "gqa_probe",
                "hidden_dim": 4096,
                "num_layers": 1,
                "num_q_heads": 32,
                "num_kv_heads": 8,
                "head_dim": 160,
                "vocab_size": 128256,
            },
            "components": [{
                "id": "attn",
                "component": "attention/gqa",
                "layer_count": "1",
            }],
            "hardware":
            "v7x_2x2x1",
            "regime":
            "prefill",
            "parallelism": {
                "tp": 8,
                "dp": 1,
                "ep": 1,
            },
            "serving_config": {
                "batch_size": 1,
                "prompt_len": 1024,
                "context_len": 1024,
                "max_num_batched_tokens": 64,
                "weight_dtype": "fp8",
                "kv_dtype": "fp8",
                "use_fp8_gemm": True,
            },
            "backend_options": {
                "analytic_roofline": {
                    "conventions": {
                        "attention_matmul_dtype": "fp8",
                        "attention_low_contraction_half_rate": True,
                        "include_lm_head": False,
                        "count_norm_ops": False,
                    }
                }
            },
        }
        rt = [
            r for r in op_table_mod.build_op_table(gqa_spec)["rows"]
            if r["op_id"] == "attention/gqa::flash_attn"
        ][0]
        og = fusion_mod.build_op_graph(gqa_spec)
        pass_units = []
        for lk_map in og.cells["prefill"].pass_layer_graphs:
            lg = next(iter(lk_map.values()))
            node = lg.nodes[lg.op_id_to_idx["attention/gqa::flash_attn"]]
            pass_units.append(node.unit)
        rf = [
            r for r in fusion_mod.evaluate_fusion_groups(og, []).rows
            if r["op_id"] == "attention/gqa::flash_attn"
        ][0]
        self.assertGreater(rt["passes"], 1)
        self.assertEqual(pass_units[0], "mxu")
        self.assertEqual(pass_units[-1], "vpu")
        self.assertEqual(rt["unit"], "vpu")
        self.assertEqual(rt["bound_by"], "VPU")
        self.assertEqual(rt["bound_by"], rf["bound_by"])
        self.assertEqual(rt["unit"], rf["unit"])


if __name__ == "__main__":
    unittest.main()
