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
"""Hardware presets (v5p/v5e/v6e/v7x, VPU split, granularity, ICI) & chunked prefill tests."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from typing import Any

import jsonschema

from package.tests.tpu_train_roofline import RooflineImportGuard, fixtures

_IMPORT_GUARD = RooflineImportGuard()
run_roofline_spec: Any = None
evaluate_to_roofline_ir: Any = None
load_preset_file: Any = None
normalize_to_engine_spec: Any = None
parse_tpu_target: Any = None
validate_call_spec: Any = None
run_cli: Any = None
RooflineCallSpec: Any = None


def setUpModule() -> None:
    global run_roofline_spec, evaluate_to_roofline_ir, load_preset_file
    global normalize_to_engine_spec, parse_tpu_target, validate_call_spec
    global run_cli, RooflineCallSpec
    api_mod, res_mod, presets_mod, cs_mod, cli_mod = _IMPORT_GUARD.enter(
        "api", "core.resolver", "presets", "call_spec", "cli")
    run_roofline_spec = api_mod.evaluate_roofline_spec
    evaluate_to_roofline_ir = api_mod.evaluate_to_roofline_ir
    load_preset_file = res_mod.load_preset_file
    normalize_to_engine_spec = presets_mod.normalize_to_engine_spec
    parse_tpu_target = presets_mod.parse_tpu_target
    validate_call_spec = cs_mod.validate_call_spec
    RooflineCallSpec = cs_mod.RooflineCallSpec
    run_cli = cli_mod.run_cli


def tearDownModule() -> None:
    _IMPORT_GUARD.exit()


class HardwareAndChunkedPrefillTest(unittest.TestCase):
    """Verifies TPU v5p/v5e/v6e/v7x hardware specs, granularity, ICI links, and S_q != S_kv."""

    def test_tpu_v5p_and_v5e_presets_and_vpu_split(self) -> None:
        """Checks v5p/v5e MXU_DIM=128 specs and v7x/v6e Peak_VPU_BF16 vs Peak_VPU_FP32."""
        v5p = load_preset_file("tpu_v5p", category="hardware")["parameters"]
        self.assertEqual(v5p["MXU_DIM"], 128)
        self.assertEqual(v5p["Peak_MXU_BF16"], 459.0)
        self.assertEqual(v5p["BW_HBM"], 2765.0)
        self.assertEqual(v5p["HBM_CAPACITY_GB"], 95.0)
        self.assertEqual(v5p["devices_per_chip"], 1)
        self.assertEqual(v5p["ICI_AXES"], 3.0)

        v5e = load_preset_file("tpu_v5e", category="hardware")["parameters"]
        self.assertEqual(v5e["MXU_DIM"], 128)
        self.assertEqual(v5e["Peak_MXU_BF16"], 197.0)
        self.assertEqual(v5e["BW_HBM"], 819.0)
        self.assertEqual(v5e["HBM_CAPACITY_GB"], 16.0)
        self.assertEqual(v5e["ICI_AXES"], 2.0)

        v7x = load_preset_file("tpu_v7x", category="hardware")["parameters"]
        self.assertEqual(v7x["Peak_VPU_BF16"], 18.0)
        self.assertEqual(v7x["Peak_VPU_FP32"], 9.0)

        v6e_doc = load_preset_file("tpu_v6e", category="hardware")
        self.assertEqual(v6e_doc["parameters"]["Peak_VPU_BF16"], 14.3)
        self.assertEqual(v6e_doc["parameters"]["Peak_VPU_FP32"], 7.15)
        self.assertTrue(v6e_doc["sources"]["Peak_VPU_BF16"].startswith("A"))

    def test_parse_tpu_target_and_device_granularity(self) -> None:
        """Checks GCP accelerator_type parsing and prevents 2x core->chip silent doubling."""
        t7_4 = parse_tpu_target("tpu7x-4", "2x2x1")
        self.assertEqual(t7_4["hw_preset_id"], "tpu_v7x")
        self.assertEqual(t7_4["slice_shape"], (2, 2, 1))
        self.assertEqual(t7_4["slice_chips"], 4)
        self.assertEqual(t7_4["cores_per_chip"], 2)

        t6_8 = parse_tpu_target("v6e-8", "2x4")
        self.assertEqual(t6_8["hw_preset_id"], "tpu_v6e")
        self.assertEqual(t6_8["slice_shape"], (2, 4))

        t5p = parse_tpu_target("v5p-128", "4x4x4")
        self.assertEqual(t5p["hw_preset_id"], "tpu_v5p")
        self.assertEqual(t5p["slice_shape"], (4, 4, 4))
        self.assertEqual(t5p["slice_chips"], 64)

        # GCP v5p-N and tpu7x-N count TensorCores (2/chip) when topology is omitted,
        # whereas internal underscore catalog keys (v5p_8, v7x_8) count physical chips.
        t5p_tc = parse_tpu_target("v5p-8")
        self.assertEqual(t5p_tc["hw_preset_id"], "tpu_v5p")
        self.assertEqual(t5p_tc["slice_shape"], (2, 2, 1))
        self.assertEqual(t5p_tc["slice_chips"], 4)

        t7x_tc = parse_tpu_target("tpu7x-8")
        self.assertEqual(t7x_tc["hw_preset_id"], "tpu_v7x")
        self.assertEqual(t7x_tc["slice_shape"], (2, 2, 1))
        self.assertEqual(t7x_tc["slice_chips"], 4)

        t5p_chip = parse_tpu_target("v5p_8")
        self.assertEqual(t5p_chip["slice_shape"], (2, 2, 2))
        self.assertEqual(t5p_chip["slice_chips"], 8)

        t5e = parse_tpu_target("v5litepod-16", "4x4")
        self.assertEqual(t5e["hw_preset_id"], "tpu_v5e")
        self.assertEqual(t5e["slice_shape"], (4, 4))

        # Single-core Path A (tp=1 on tpu7x-4 2x2x1) stays per-TensorCore by default
        base_spec = {
            "model":
            "custom",
            "tpu": {
                "accelerator_type": "tpu7x-4",
                "topology": "2x2x1"
            },
            "regime":
            "decode",
            "components": [
                {
                    "id": "ffn",
                    "component": "ffn/dense_ffn",
                    "layer_count": 1
                },
            ],
            "model_overrides": {
                "D": 4096,
                "F": 16384,
                "L": 1
            },
            "parallelism": {
                "tp": 1,
                "dp": 1
            },
            "serving_config": {
                "batch_size": 1,
                "context_len": 1024
            },
        }
        norm_auto = normalize_to_engine_spec(base_spec)
        self.assertEqual(norm_auto["_meta"]["core_divisor"], 2.0)
        self.assertNotIn("Peak_MXU_BF16", norm_auto["hardware_overrides"])

        # Explicit device_granularity='chip' scales per-rank rates 2x to full 2-core chip
        chip_spec = {**base_spec, "device_granularity": "chip"}
        norm_chip = normalize_to_engine_spec(chip_spec)
        self.assertEqual(norm_chip["_meta"]["core_divisor"], 1.0)
        self.assertEqual(norm_chip["hardware_overrides"]["Peak_MXU_BF16"],
                         2307.0)
        self.assertEqual(norm_chip["hardware_overrides"]["BW_HBM"], 7380.0)

    def test_open_mesh_non_wraparound_ici_link_counts(self) -> None:
        """Checks open-mesh (1.0) vs torus wraparound (2.0) ICI link directions across gens."""

        def _dirs(hw: str, topo: str) -> float:
            norm = normalize_to_engine_spec({
                "model":
                "custom",
                "tpu": {
                    "accelerator_type": hw,
                    "topology": topo
                },
                "regime":
                "decode",
                "components": [{
                    "id": "ffn",
                    "component": "ffn/dense_ffn",
                    "layer_count": 1
                }],
                "model_overrides": {
                    "D": 4096,
                    "F": 16384,
                    "L": 1
                },
                "parallelism": {
                    "tp": 2,
                    "dp": 1
                },
                "serving_config": {
                    "batch_size": 1,
                    "context_len": 1024
                },
            })
            return float(norm["hardware_overrides"].get(
                "ICI_DIRECTIONS_PER_AXIS", 2.0))

        # v6e (full_axis=16): 2x4 open mesh -> 1.0; 8x16 mixed -> 1.5; 16x16 torus -> 2.0
        self.assertAlmostEqual(_dirs("v6e-8", "2x4"), 1.0)
        self.assertAlmostEqual(_dirs("v6e-128", "8x16"), 1.5)
        self.assertAlmostEqual(_dirs("v6e-256", "16x16"), 2.0)

        # v5e (full_axis=16): 4x4 open mesh -> 1.0; 16x16 torus -> 2.0
        self.assertAlmostEqual(_dirs("v5e-16", "4x4"), 1.0)
        self.assertAlmostEqual(_dirs("v5e-256", "16x16"), 2.0)

        # v5p (full_axis=4; GCP counts TensorCores = 2/chip):
        # v5p-16 = 8 chips (2x2x2 open mesh -> 1.0); v5p-64 = 32 chips (2x4x4 -> 5/3);
        # v5p-128 = 64 chips (4x4x4 torus -> 2.0)
        self.assertAlmostEqual(_dirs("v5p-16", "2x2x2"), 1.0)
        self.assertAlmostEqual(_dirs("v5p-64", "2x4x4"), 5.0 / 3.0)
        self.assertAlmostEqual(_dirs("v5p-128", "4x4x4"), 2.0)

        # v7x (full_axis=4): 2x2x1 open mesh -> 1.0; 4x4x4 torus -> 2.0
        self.assertAlmostEqual(_dirs("tpu7x-8", "2x2x1"), 1.0)
        self.assertAlmostEqual(_dirs("tpu7x-128", "4x4x4"), 2.0)

    def test_decoupled_sq_and_kv_prefix_chunked_prefill(self) -> None:
        """Verifies chunked prefill across GQA, MLA, SWA, GDN without double-applying 0.5."""

        # Compare unchunked 8192-tok prefill vs 8 chunks of S_q=1024 at kv_prefix=0..7168:
        # Sum of causal attention FLOPs across chunks:
        # sum_{i=0..7} [1024 * (1024*i + 0.5*1024)] = 1024^2 * (28 + 4) = 32 * 1024^2
        # Full causal 8192 prefill: 0.5 * 8192^2 = 32 * 1024^2 -> EXACT mathematical identity!
        def _gqa_spec(s_q: int, kv_prefix: int,
                      s_total: int) -> dict[str, Any]:
            return {
                "model":
                "custom",
                "hardware":
                "v6e_8",
                "regime":
                "prefill",
                "components": [
                    {
                        "id": "attn",
                        "component": "attention/gqa",
                        "layer_count": 1
                    },
                    {
                        "id": "ffn",
                        "component": "ffn/dense_ffn",
                        "layer_count": 1
                    },
                ],
                "model_overrides": {
                    "L": 1,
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
                    "context_len": s_total,
                    "kv_prefix": kv_prefix,
                    "active_tokens": s_q,
                    "weight_dtype": "bf16",
                    "kv_dtype": "bf16",
                },
            }

        full_8k = run_roofline_spec({
            **_gqa_spec(8192, 0, 8192),
            "serving_config": {
                "batch_size": 1,
                "prompt_len": 8192,
                "context_len": 8192,
                "weight_dtype": "bf16",
                "kv_dtype": "bf16",
            },
        }).native_result
        chunk_results = [
            run_roofline_spec(_gqa_spec(1024, i * 1024,
                                        (i + 1) * 1024)).native_result
            for i in range(8)
        ]

        # Total FLOPs summed across the 8 chunks MUST equal full 8k prefill FLOPs to 1e-9!
        sum_chunk_flops = sum(r["summary"]["total_flops"]
                              for r in chunk_results)
        self.assertAlmostEqual(
            sum_chunk_flops / full_8k["summary"]["total_flops"],
            1.0,
            places=9,
        )

        # Later chunks read cached kv_prefix bytes from HBM while FFN FLOPs stay constant!
        chunk0_mods = {m["id"]: m for m in chunk_results[0]["modules"]}
        chunk7_mods = {m["id"]: m for m in chunk_results[7]["modules"]}
        self.assertAlmostEqual(
            chunk0_mods["ffn"]["total_flops"],
            chunk7_mods["ffn"]["total_flops"],
            places=6,
        )
        self.assertGreater(
            chunk7_mods["attn"]["total_bytes"],
            chunk0_mods["attn"]["total_bytes"],
        )

        # Verify MLA FLOPs conservation across 4 chunks of S_q=1024 vs full 4096 prefill
        def _comp_spec(
            comp_id: str,
            s_q: int,
            kv_prefix: int,
            s_total: int,
            extra_par: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            return {
                "model":
                "custom",
                "hardware":
                "v5p_8",
                "regime":
                "prefill",
                "components": [{
                    "id": "attn",
                    "component": comp_id,
                    "layer_count": 1,
                }],
                "model_overrides": {
                    "L": 1,
                    "D": 4096,
                    "H_q": 32,
                    "H_kv": 8,
                    "D_h": 128,
                    "W_swa": 2048,
                },
                "parallelism": {
                    "tp": 4,
                    "dp": 2,
                    **(extra_par or {}),
                },
                "serving_config": {
                    "batch_size": 2,
                    "context_len": s_total,
                    "kv_prefix": kv_prefix,
                    "active_tokens": s_q,
                    "weight_dtype": "bf16",
                    "kv_dtype": "bf16",
                },
            }

        mla_full = run_roofline_spec({
            **_comp_spec("attention/mla", 4096, 0, 4096),
            "serving_config": {
                "batch_size": 2,
                "prompt_len": 4096,
                "context_len": 4096,
                "weight_dtype": "bf16",
                "kv_dtype": "bf16",
            },
        }).native_result
        mla_chunks = [
            run_roofline_spec(
                _comp_spec("attention/mla", 1024, i * 1024,
                           (i + 1) * 1024)).native_result for i in range(4)
        ]
        self.assertAlmostEqual(
            sum(r["summary"]["total_flops"]
                for r in mla_chunks) / mla_full["summary"]["total_flops"],
            1.0,
            places=9,
        )
        self.assertGreater(
            mla_chunks[3]["modules"][0]["total_bytes"],
            mla_chunks[0]["modules"][0]["total_bytes"],
        )

        # SWA: kv_prefix reads & attention window cap at W_swa=2048; PCP=2 halves per-rank FLOPs
        # without a 2x causal window jump when S > 2 * W_swa.
        swa_late1 = run_roofline_spec(
            _comp_spec("attention/swa", 1024, 3072, 4096)).native_result
        swa_late2 = run_roofline_spec(
            _comp_spec("attention/swa", 1024, 7168, 8192)).native_result
        self.assertAlmostEqual(
            swa_late1["summary"]["total_flops"],
            swa_late2["summary"]["total_flops"],
            places=6,
        )
        self.assertAlmostEqual(
            swa_late1["modules"][0]["total_bytes"],
            swa_late2["modules"][0]["total_bytes"],
            places=6,
        )
        swa_pcp1 = run_roofline_spec({
            **_comp_spec("attention/swa", 8192, 0, 8192),
            "serving_config": {
                "batch_size": 2,
                "prompt_len": 8192,
                "context_len": 8192,
                "weight_dtype": "bf16",
                "kv_dtype": "bf16",
            },
        }).native_result
        swa_pcp2 = run_roofline_spec({
            **_comp_spec("attention/swa", 8192, 0, 8192, {"pcp": 2}),
            "serving_config": {
                "batch_size": 2,
                "prompt_len": 8192,
                "context_len": 8192,
                "weight_dtype": "bf16",
                "kv_dtype": "bf16",
            },
        }).native_result
        self.assertAlmostEqual(
            swa_pcp1["summary"]["total_flops"] /
            swa_pcp2["summary"]["total_flops"],
            2.0,
            places=6,
        )
        self.assertTrue(
            any("PCP" in t["name"]
                for t in swa_pcp2["modules"][0]["comm_terms"]))

        # GDN: FLOPs scale linearly with S_q; kv_prefix > 0 reads+writes recurrent state (2x)
        gdn_512 = run_roofline_spec(_comp_spec("attention/gdn", 512, 0,
                                               512)).native_result
        gdn_1024 = run_roofline_spec(_comp_spec("attention/gdn", 1024, 0,
                                                1024)).native_result
        self.assertAlmostEqual(
            gdn_1024["summary"]["total_flops"] /
            gdn_512["summary"]["total_flops"],
            2.0,
            places=6,
        )
        gdn_pref = run_roofline_spec(
            _comp_spec("attention/gdn", 1024, 2048, 3072)).native_result
        self.assertAlmostEqual(
            gdn_pref["summary"]["total_flops"],
            gdn_1024["summary"]["total_flops"],
            places=6,
        )
        self.assertGreater(
            gdn_pref["modules"][0]["total_bytes"],
            gdn_1024["modules"][0]["total_bytes"],
        )

    def test_call_spec_schema_validation_and_cli_tpu_only(self) -> None:
        """Validates tpu-only specs, CP/PP/ep:true/kv_prefix/granularity, and rejects ep<=0."""
        tpu_only_spec: dict[str, Any] = {
            "model":
            "custom",
            "tpu": {
                "accelerator_type": "tpu7x-8",
                "topology": "2x2x1",
            },
            "device_granularity":
            "core",
            "regime":
            "prefill",
            "components": [
                {
                    "id": "swa",
                    "component": "attention/swa",
                    "layer_count": "L",
                },
                {
                    "id": "ffn",
                    "component": "ffn/dense_ffn",
                    "layer_count": "L",
                },
            ],
            "model_overrides": {
                "L": 4,
                "D": 4096,
                "F": 14336,
                "H_q": 32,
                "H_kv": 8,
                "D_h": 128,
                "W_swa": 1024,
            },
            "parallelism": {
                "tp": 2,
                "dp": 1,
                "pcp": 2,
                "dcp": 1,
                "pp": 2,
                "pp_layers": [2, 2],
                "ep": True,
            },
            "serving_config": {
                "batch_size": 2,
                "context_len": 4096,
                "kv_prefix": 3072,
                "active_tokens": 1024,
                "weight_dtype": "bf16",
                "kv_dtype": "bf16",
            },
        }
        validate_call_spec(tpu_only_spec)
        roundtrip = RooflineCallSpec.from_dict(tpu_only_spec).to_dict()
        self.assertNotIn("hardware", roundtrip)
        self.assertEqual(roundtrip["tpu"]["accelerator_type"], "tpu7x-8")
        validate_call_spec(roundtrip)

        # Reject ep <= 0
        for bad_ep in (0, -1):
            bad_spec = {
                **tpu_only_spec,
                "parallelism": {
                    **tpu_only_spec["parallelism"],
                    "ep": bad_ep,
                },
            }
            with self.assertRaises(jsonschema.ValidationError):
                validate_call_spec(bad_spec)

        # Reject spec missing both hardware and tpu
        missing_hw = {k: v for k, v in tpu_only_spec.items() if k != "tpu"}
        with self.assertRaises(jsonschema.ValidationError):
            validate_call_spec(missing_hw)

        # Execute end-to-end through cli.run_cli with tpu-only spec
        with tempfile.TemporaryDirectory() as tmpdir:
            spec_path = os.path.join(tmpdir, "spec.json")
            out_path = os.path.join(tmpdir, "out.json")
            with open(spec_path, "w", encoding="utf-8") as f:
                json.dump(tpu_only_spec, f)
            out_dict = run_cli(spec_path=spec_path, output_path=out_path)
            self.assertIsInstance(out_dict, dict)
            with open(out_path, encoding="utf-8") as f:
                out_data = json.load(f)
            self.assertGreater(out_data["summary"]["total_step_time_ms"], 0.0)

    def test_decode_clamps_pcp_and_swa_honors_dcp_and_kv_write_dtype(
            self) -> None:
        """Verifies PCP=1 clamping in decode and SWA decode DCP + kv_write_dtype."""
        base_decode = {
            "model":
            "custom",
            "hardware":
            "v7x_2x2x2",
            "regime":
            "decode",
            "components": [
                {
                    "id": "swa",
                    "component": "attention/swa",
                    "layer_count": 1,
                },
                {
                    "id": "ffn",
                    "component": "ffn/dense_ffn",
                    "layer_count": 1,
                },
            ],
            "model_overrides": {
                "L": 1,
                "D": 4096,
                "F": 14336,
                "H_q": 32,
                "H_kv": 8,
                "D_h": 128,
                "W_swa": 2048,
            },
            "parallelism": {
                "tp": 2,
                "dp": 1,
                "pcp": 1,
                "dcp": 1,
            },
            "serving_config": {
                "batch_size": 4,
                "context_len": 8192,
                "weight_dtype": "bf16",
                "kv_dtype": "fp8",
                "kv_write_dtype": "bf16",
            },
        }
        res_pcp1 = run_roofline_spec(base_decode).native_result
        res_kv_fp8_write = run_roofline_spec({
            **base_decode,
            "serving_config": {
                **base_decode["serving_config"],
                "kv_write_dtype": "fp8",
            },
        }).native_result
        swa_bf16_write = {m["id"]: m for m in res_pcp1["modules"]}["swa"]
        swa_fp8_write = {
            m["id"]: m
            for m in res_kv_fp8_write["modules"]
        }["swa"]
        self.assertGreater(
            swa_bf16_write["total_bytes"],
            swa_fp8_write["total_bytes"],
        )
        res_pcp8 = run_roofline_spec({
            **base_decode,
            "parallelism": {
                **base_decode["parallelism"],
                "pcp": 8,
            },
        }).native_result
        # Decode forces PCP=1 so decode tokens (S_q=1) are never divided by PCP
        self.assertAlmostEqual(
            res_pcp1["summary"]["total_flops"],
            res_pcp8["summary"]["total_flops"],
            places=6,
        )

        res_dcp4 = run_roofline_spec({
            **base_decode,
            "parallelism": {
                **base_decode["parallelism"],
                "dcp": 4,
            },
        }).native_result
        self.assertAlmostEqual(
            res_pcp1["hbm_budget"]["kv_cache_gb"] /
            res_dcp4["hbm_budget"]["kv_cache_gb"],
            4.0,
            places=6,
        )
        swa_dcp4 = {m["id"]: m for m in res_dcp4["modules"]}["swa"]
        self.assertTrue(any("DCP" in t["name"]
                            for t in swa_dcp4["comm_terms"]))

        # Decode with ep=True must use clamped PCP=1 (EP = tp * 1 * dp = 8, not 16)
        norm_ep_true = normalize_to_engine_spec({
            **base_decode,
            "parallelism": {
                "tp": 2,
                "dp": 4,
                "pcp": 2,
                "ep": True,
            },
        })
        self.assertEqual(norm_ep_true["parameters"]["PCP"], 1)
        self.assertEqual(norm_ep_true["parameters"]["EP"], 8)
        self.assertEqual(norm_ep_true["_meta"]["ep"], 8)

        # Explicit topology overriding a catalog key updates description accordingly
        overridden = parse_tpu_target("v5p_8", topology="2x2x1")
        self.assertEqual(overridden["slice_chips"], 4)
        self.assertEqual(overridden["slice_shape"], (2, 2, 1))
        self.assertIn("4-chip (2x2x1)", overridden["description"])

    def test_fsdp_cross_cores_with_chip_granularity_guard(self) -> None:
        """Rejects contradictory fsdp_cross_cores=True + device_granularity='chip' on multi-core chips."""
        base_train: dict[str, Any] = {
            "model":
            "custom",
            "hardware":
            "v7x_64",
            "regime":
            "training",
            "components": [
                {
                    "id": "attn",
                    "component": "attention/gqa",
                    "layer_count": 2,
                },
                {
                    "id": "ffn",
                    "component": "ffn/dense_ffn",
                    "layer_count": 2,
                },
            ],
            "model_overrides": {
                "L": 2,
                "D": 4096,
                "F": 14336,
                "H_q": 32,
                "H_kv": 8,
                "D_h": 128,
            },
            "training_config": {
                "global_batch_size": 128,
                "seq_len": 4096,
            },
            "parallelism": {
                "fsdp_mesh": [4, 4, 4],
                "fsdp_cross_cores": True,
            },
        }

        # Rejected via parallelism.device_granularity='chip' (use sub-slice
        # fsdp_mesh=[4, 4] so in_slice_non_dp <= slice_chips and the
        # fsdp_cross_cores guard is uniquely exercised).
        with self.assertRaisesRegex(ValueError, "fsdp_cross_cores"):
            normalize_to_engine_spec({
                **base_train,
                "parallelism": {
                    "fsdp_mesh": [4, 4],
                    "fsdp_cross_cores": True,
                    "device_granularity": "chip",
                },
            })

        # Rejected via hw_overrides.device_granularity='chip'
        with self.assertRaisesRegex(ValueError, "fsdp_cross_cores"):
            normalize_to_engine_spec({
                **base_train,
                "hw_overrides": {
                    "device_granularity": "chip",
                },
            })

        # Rejected via top-level spec.device_granularity='chip' and deprecated fsdp_uses_cores alias
        with self.assertRaisesRegex(ValueError, "fsdp_cross_cores"):
            normalize_to_engine_spec({
                **base_train,
                "device_granularity": "chip",
                "parallelism": {
                    "fsdp_mesh": [4, 4],
                    "fsdp_uses_cores": True,
                },
            })

        # Valid 2-slice v7x_64 spec with dp=2, fsdp=64, device_granularity='chip',
        # fsdp_cross_cores=False must NOT falsely trigger the intra-chip DP guard.
        norm_two_slice = normalize_to_engine_spec({
            **base_train,
            "parallelism": {
                "dp": 2,
                "fsdp": 64,
                "fsdp_cross_cores": False,
                "device_granularity": "chip",
            },
        })
        self.assertEqual(norm_two_slice["_meta"]["core_divisor"], 1)

        # Intra-chip dual-core DP (dp_mesh=[2] with fsdp_mesh=[4, 4, 4] on v7x_64)
        # must still be rejected with device_granularity='chip'.
        with self.assertRaisesRegex(ValueError, "intra-chip dual-core DP"):
            normalize_to_engine_spec({
                **base_train,
                "parallelism": {
                    "fsdp_mesh": [4, 4, 4],
                    "dp_mesh": [2],
                    "fsdp_cross_cores": False,
                    "device_granularity": "chip",
                },
            })

        # fsdp_cross_cores=True with device_granularity='core' or omitted (auto) matches
        # fsdp_cross_cores=False with device_granularity='chip' on total_compute_time_ms.
        res_default = run_roofline_spec(base_train).native_result
        res_core = run_roofline_spec({
            **base_train,
            "device_granularity":
            "core",
        }).native_result
        res_chip_no_cross = run_roofline_spec({
            **base_train,
            "device_granularity":
            "chip",
            "parallelism": {
                "fsdp_mesh": [4, 4, 4],
                "fsdp_cross_cores": False,
            },
        }).native_result
        self.assertAlmostEqual(
            res_default["summary"]["total_compute_time_ms"],
            res_core["summary"]["total_compute_time_ms"],
            places=6,
        )
        self.assertAlmostEqual(
            res_core["summary"]["total_compute_time_ms"],
            res_chip_no_cross["summary"]["total_compute_time_ms"],
            places=6,
        )

        # Single-core chips (v6e_8, cores_per_chip == 1) are unaffected
        res_v6e = run_roofline_spec({
            **base_train,
            "hardware": "v6e_8",
            "device_granularity": "chip",
            "parallelism": {
                "fsdp_mesh": [2, 4],
                "fsdp_cross_cores": True,
            },
        }).native_result
        self.assertGreater(res_v6e["summary"]["total_compute_time_ms"], 0.0)

        # Serving regimes (decode/prefill) are unaffected by the training-only guard.
        for serving_regime in ("decode", "prefill"):
            res_srv = run_roofline_spec({
                "model":
                "custom",
                "hardware":
                "v7x_64",
                "regime":
                serving_regime,
                "device_granularity":
                "chip",
                "model_overrides":
                dict(base_train["model_overrides"]),
                "components":
                list(base_train["components"]),
                "parallelism": {
                    "tp": 4,
                    "fsdp_cross_cores": True,
                },
                "serving_config": {
                    "batch_size": 16,
                    "context_len": 2048,
                },
            }).native_result
            self.assertGreater(res_srv["summary"]["total_step_time_ms"], 0.0)

        # Tightened training guardrails on dual-core TPU7x:
        # 1) Non-DP in-slice ranks exceeding slice_chips (deepseek_v3 on v7x_4x8x8: 128*4=512 > 256)
        dsv3_cfg, dsv3_comps = fixtures.MODEL_ARCH_FIXTURES["deepseek_v3"]
        with self.assertRaisesRegex(ValueError, "in-slice non-DP ranks"):
            run_roofline_spec({
                "model": "custom",
                "hardware": "v7x_4x8x8",
                "regime": "training",
                "device_granularity": "chip",
                "model_overrides": dict(dsv3_cfg),
                "components": list(dsv3_comps),
                "parallelism": {
                    "fsdp": 128,
                    "tp": 4,
                },
                "training_config": {
                    "global_batch_size": 1024,
                    "seq_len": 4096,
                    "remat_policy": "full",
                },
            })

        # 2) Intra-chip dual-core DP (gpt_oss_120b on v7x_64: fsdp=[4,4,4], dp=[2], fsdp_cross_cores=False)
        gpt_cfg, gpt_comps = fixtures.MODEL_ARCH_FIXTURES["gpt_oss_120b"]
        with self.assertRaisesRegex(ValueError, "intra-chip dual-core DP"):
            run_roofline_spec({
                "model": "custom",
                "hardware": "v7x_64",
                "regime": "training",
                "device_granularity": "chip",
                "model_overrides": dict(gpt_cfg),
                "components": list(gpt_comps),
                "parallelism": {
                    "fsdp_mesh": [4, 4, 4],
                    "dp_mesh": [2],
                    "fsdp_cross_cores": False,
                },
                "training_config": {
                    "global_batch_size": 1280,
                    "seq_len": 8192,
                    "remat_policy": "full",
                },
            })

        # 3) True multi-slice DCN DP (v7x_64 with scalar dp=2, fsdp=64, device_granularity='chip')
        #    remains valid and is NOT falsely rejected.
        res_multi_slice = run_roofline_spec({
            "model":
            "custom",
            "hardware":
            "v7x_64",
            "regime":
            "training",
            "device_granularity":
            "chip",
            "model_overrides":
            dict(base_train["model_overrides"]),
            "components":
            list(base_train["components"]),
            "parallelism": {
                "dp": 2,
                "fsdp": 64,
            },
            "training_config": {
                "global_batch_size": 128,
                "seq_len": 4096,
                "remat_policy": "full",
            },
        })
        self.assertEqual(
            res_multi_slice.engine_spec["parameters"].get("dp_comm_pipe"),
            "BW_DCN",
        )

    def test_2d_4x4_vs_3d_2x2x4_slice_ici_axes(self) -> None:
        """Preserves explicit 2D 4x4 topology (ICI_AXES=2) while keeping 2x2x4 as 3D (ICI_AXES=3)."""
        # Explicit 2D 4x4 specifications via catalog-style key, GCP key, or topology arg
        for accel, topo in (
            ("v7x_4x4", None),
            ("tpu7x-4x4", None),
            ("v7x_16", "4x4"),
            ("tpu7x-32", "4x4"),
            ("v7x_16", [4, 4]),
        ):
            with self.subTest(accel=accel, topo=topo):
                parsed = parse_tpu_target(accel, topology=topo)
                self.assertEqual(parsed["hw_preset_id"], "tpu_v7x")
                self.assertEqual(parsed["slice_shape"], (4, 4))
                self.assertEqual(parsed["slice_chips"], 16)
                self.assertEqual(parsed["hw_params"]["ICI_AXES"], 2.0)
                self.assertEqual(
                    parsed["hw_params"]["ICI_DIRECTIONS_PER_AXIS"], 2.0)

        # Degenerate 3D 4x4x1 also has 2 active wraparound axes
        parsed_4x4x1 = parse_tpu_target("v7x_4x4x1")
        self.assertEqual(parsed_4x4x1["slice_shape"], (4, 4, 1))
        self.assertEqual(parsed_4x4x1["hw_params"]["ICI_AXES"], 2.0)
        self.assertEqual(parsed_4x4x1["hw_params"]["ICI_DIRECTIONS_PER_AXIS"],
                         2.0)

        # Explicit or default 3D 2x2x4 keeps ICI_AXES=3 and sub-torus dirs=4/3
        for accel, topo in (
            ("v7x_2x2x4", None),
            ("v7x_16", None),
            ("tpu7x-32", "2x2x4"),
            ("v7x_16", "2x2x4"),
        ):
            with self.subTest(accel=accel, topo=topo):
                parsed = parse_tpu_target(accel, topology=topo)
                self.assertEqual(parsed["hw_preset_id"], "tpu_v7x")
                self.assertEqual(parsed["slice_shape"], (2, 2, 4))
                self.assertEqual(parsed["slice_chips"], 16)
                self.assertEqual(parsed["hw_params"]["ICI_AXES"], 3.0)
                self.assertAlmostEqual(
                    parsed["hw_params"]["ICI_DIRECTIONS_PER_AXIS"],
                    4.0 / 3.0,
                    places=6,
                )

        # Multi-slice 4-tuple (2 x 8x16x64) keeps intra-slice ICI_AXES=3 (not 4)
        parsed_2pods = parse_tpu_target("v7x_2pods_16K")
        self.assertEqual(parsed_2pods["hw_params"]["ICI_AXES"], 3.0)
        self.assertEqual(parsed_2pods["hw_params"]["ICI_DIRECTIONS_PER_AXIS"],
                         2.0)

        # End-to-end evaluator reflects ICI_AXES=2 for 4x4, 3 for 2x2x4, and
        # intra-slice ICI_AXES=3 (dirs=2.0) for multi-slice 4-tuples (not 4 / 1.75).
        def _eval_hw_params(hardware: str,
                            hw_overrides: dict | None = None) -> dict:
            spec = {
                "model":
                "custom",
                "hardware":
                hardware,
                "hw_overrides":
                hw_overrides or {},
                "regime":
                "decode",
                "model_overrides": {
                    "L": 1,
                    "D": 2048,
                    "F": 4096,
                },
                "components": [{
                    "id": "ffn",
                    "component": "ffn/dense_ffn",
                    "layer_count": "1",
                }],
                "parallelism": {
                    "tp": 4,
                    "dp": 1,
                },
                "serving_config": {
                    "batch_size": 16,
                    "context_len": 1024,
                },
            }
            ir = evaluate_to_roofline_ir(spec)
            return {
                p["symbol"]: p["value"]
                for p in ir["parameters"]["hardware"]
            }

        hw_4x4 = _eval_hw_params("v7x_4x4")
        hw_override_4x4 = _eval_hw_params("v7x_16", {"slice_shape": [4, 4]})
        hw_2x2x4 = _eval_hw_params("v7x_2x2x4")
        hw_2pods = _eval_hw_params("v7x_2pods_16K")
        hw_4pods = _eval_hw_params("v7x_4pods_32K")

        self.assertEqual(hw_4x4["ICI_AXES"], 2.0)
        self.assertEqual(hw_4x4["ICI_DIRECTIONS_PER_AXIS"], 2.0)
        self.assertEqual(hw_override_4x4["ICI_AXES"], 2.0)
        self.assertEqual(hw_override_4x4["ICI_DIRECTIONS_PER_AXIS"], 2.0)
        self.assertEqual(hw_2x2x4["ICI_AXES"], 3.0)
        self.assertAlmostEqual(hw_2x2x4["ICI_DIRECTIONS_PER_AXIS"],
                               4.0 / 3.0,
                               places=6)
        # Multi-slice 4-tuple regression guards: old inline code computed
        # ICI_AXES=4.0 and ICI_DIRECTIONS_PER_AXIS=1.75 on v7x_2pods_16K.
        self.assertEqual(hw_2pods["ICI_AXES"], 3.0)
        self.assertEqual(hw_2pods["ICI_DIRECTIONS_PER_AXIS"], 2.0)
        self.assertEqual(hw_4pods["ICI_AXES"], 3.0)
        self.assertEqual(hw_4pods["ICI_DIRECTIONS_PER_AXIS"], 2.0)

        # Reduced-axis v7x_4 (2x2x1 -> ICI_AXES=2, dirs=1.0) combined with
        # explicit hw_overrides: user overrides must take precedence over
        # topology-derived ICI parameters while keeping non-overridden defaults.
        hw_v7x4_default = _eval_hw_params("v7x_4")
        self.assertEqual(hw_v7x4_default["ICI_AXES"], 2.0)
        self.assertEqual(hw_v7x4_default["ICI_DIRECTIONS_PER_AXIS"], 1.0)

        hw_v7x4_explicit_axes = _eval_hw_params("v7x_4", {"ICI_AXES": 3})
        self.assertEqual(hw_v7x4_explicit_axes["ICI_AXES"], 3.0)
        self.assertEqual(hw_v7x4_explicit_axes["ICI_DIRECTIONS_PER_AXIS"], 1.0)

        hw_v7x4_all_ici_ov = _eval_hw_params(
            "v7x_4",
            {
                "ICI_AXES": 3,
                "ICI_DIRECTIONS_PER_AXIS": 2.0,
                "ici_bw_gbs_per_link": 150.0,
            },
        )
        self.assertEqual(hw_v7x4_all_ici_ov["ICI_AXES"], 3.0)
        self.assertEqual(hw_v7x4_all_ici_ov["ICI_DIRECTIONS_PER_AXIS"], 2.0)
        self.assertEqual(hw_v7x4_all_ici_ov["BW_ICI"], 150.0)

    def test_2d_multipod_and_trailing_unit_ici_axes(self) -> None:
        """Caps 2D v6e/v5e intra-slice ICI at 2 axes on 3-tuple multi-pod and trailing-1 shapes."""
        # 1) parse_tpu_target consistency across (2, 4, 4), (2, 16, 16), and (4, 4, 1)
        parse_cases = (
            ("v6e_2x4x4", None, "tpu_v6e", (2, 4, 4), 2.0, 1.0),
            ("v6e-32", "2x4x4", "tpu_v6e", (2, 4, 4), 2.0, 1.0),
            ("v5e_2x4x4", None, "tpu_v5e", (2, 4, 4), 2.0, 1.0),
            ("v5e-32", [2, 4, 4], "tpu_v5e", (2, 4, 4), 2.0, 1.0),
            ("v6e_2x16x16", None, "tpu_v6e", (2, 16, 16), 2.0, 2.0),
            ("v6e-512", "2x16x16", "tpu_v6e", (2, 16, 16), 2.0, 2.0),
            ("v5e_2x16x16", None, "tpu_v5e", (2, 16, 16), 2.0, 2.0),
            ("v5litepod-512", "2x16x16", "tpu_v5e", (2, 16, 16), 2.0, 2.0),
            ("v6e_4x4x1", None, "tpu_v6e", (4, 4, 1), 2.0, 1.0),
            ("v6e-16", "4x4x1", "tpu_v6e", (4, 4, 1), 2.0, 1.0),
            ("v6e_16x16x1", None, "tpu_v6e", (16, 16, 1), 2.0, 2.0),
            ("tpu7x-8", "2x2x2x1", "tpu_v7x", (2, 2, 2, 1), 2.0, 1.0),
        )
        for accel, topo, exp_hw, exp_shape, exp_axes, exp_dirs in parse_cases:
            with self.subTest(stage="parse_tpu_target", accel=accel,
                              topo=topo):
                parsed = parse_tpu_target(accel, topology=topo)
                self.assertEqual(parsed["hw_preset_id"], exp_hw)
                self.assertEqual(parsed["slice_shape"], exp_shape)
                self.assertEqual(parsed["hw_params"]["ICI_AXES"], exp_axes)
                self.assertAlmostEqual(
                    parsed["hw_params"]["ICI_DIRECTIONS_PER_AXIS"],
                    exp_dirs,
                    places=6,
                )

        # 2) normalize_to_engine_spec and evaluate_to_roofline_ir / evaluate_roofline
        def _base_spec(hw_fields: dict[str, Any]) -> dict[str, Any]:
            return {
                "model":
                "custom",
                **hw_fields,
                "regime":
                "decode",
                "model_overrides": {
                    "L": 1,
                    "D": 2048,
                    "F": 4096,
                },
                "components": [{
                    "id": "ffn",
                    "component": "ffn/dense_ffn",
                    "layer_count": "1",
                }],
                "parallelism": {
                    "tp": 4,
                    "dp": 1,
                },
                "serving_config": {
                    "batch_size": 16,
                    "context_len": 1024,
                },
            }

        eval_cases = (
            ({
                "hardware": "v6e_2x4x4"
            }, 2.0, 1.0),
            ({
                "hardware": "v6e_16",
                "hw_overrides": {
                    "slice_shape": [2, 4, 4]
                }
            }, 2.0, 1.0),
            ({
                "tpu": {
                    "accelerator_type": "v6e-32",
                    "topology": "2x4x4"
                }
            }, 2.0, 1.0),
            ({
                "hardware": "v5e_2x4x4"
            }, 2.0, 1.0),
            ({
                "hardware": "v5e_16",
                "hw_overrides": {
                    "slice_shape": [2, 4, 4]
                }
            }, 2.0, 1.0),
            ({
                "hardware": "v6e_2x16x16"
            }, 2.0, 2.0),
            ({
                "hardware": "v6e_256",
                "hw_overrides": {
                    "slice_shape": [2, 16, 16]
                }
            }, 2.0, 2.0),
            ({
                "hardware": "v5e_2x16x16"
            }, 2.0, 2.0),
            ({
                "tpu": {
                    "accelerator_type": "v5litepod-512",
                    "topology": "2x16x16"
                }
            }, 2.0, 2.0),
            ({
                "hardware": "v6e_4x4x1"
            }, 2.0, 1.0),
            ({
                "hardware": "v6e_16",
                "hw_overrides": {
                    "slice_shape": [4, 4, 1]
                }
            }, 2.0, 1.0),
            ({
                "tpu": {
                    "accelerator_type": "v6e-16",
                    "topology": "4x4x1"
                }
            }, 2.0, 1.0),
            ({
                "tpu": {
                    "accelerator_type": "tpu7x-8",
                    "topology": "2x2x2x1"
                }
            }, 2.0, 1.0),
        )
        for hw_fields, exp_axes, exp_dirs in eval_cases:
            with self.subTest(stage="normalize_and_eval", hw_fields=hw_fields):
                spec = _base_spec(hw_fields)
                norm = normalize_to_engine_spec(spec)
                self.assertEqual(norm["hardware_overrides"]["ICI_AXES"],
                                 exp_axes)
                self.assertAlmostEqual(
                    norm["hardware_overrides"]["ICI_DIRECTIONS_PER_AXIS"],
                    exp_dirs,
                    places=6,
                )
                run_res = run_roofline_spec(spec)
                self.assertEqual(
                    run_res.symbols["ICI_AXES"],
                    exp_axes,
                )
                self.assertAlmostEqual(
                    run_res.symbols["ICI_DIRECTIONS_PER_AXIS"],
                    exp_dirs,
                    places=6,
                )
                ir = evaluate_to_roofline_ir(spec)
                ir_hw = {
                    p["symbol"]: p["value"]
                    for p in ir["parameters"]["hardware"]
                }
                self.assertEqual(ir_hw["ICI_AXES"], exp_axes)
                self.assertAlmostEqual(ir_hw["ICI_DIRECTIONS_PER_AXIS"],
                                       exp_dirs,
                                       places=6)

        # 4-tuple on custom hardware strips the leading pod dimension too
        custom_4tuple = _base_spec({
            "hardware": "custom",
            "hw_overrides": {
                "slice_shape": [2, 4, 4, 1],
                "bf16_tflops_per_chip": 1000.0,
                "hbm_bw_gbs_per_chip": 3000.0,
                "hbm_capacity_gb_per_chip": 192.0,
                "ici_link_bw_gbs_per_direction": 100.0,
            },
        })
        custom_norm = normalize_to_engine_spec(custom_4tuple)
        self.assertEqual(custom_norm["hardware_overrides"]["ICI_AXES"], 2.0)


if __name__ == "__main__":
    unittest.main()
