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
"""Tests for the simultaneous Standard Roofline and MegaKernel Roofline."""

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


def _dense_70b_spec(regime: str, params: dict[str, Any]) -> dict[str, Any]:
    """Builds an explicit Llama-3.1-70B-shaped workload spec."""
    # Shape from https://huggingface.co/meta-llama/Llama-3.1-70B/blob/main/config.json
    merged = {
        "D": 8192,
        "V": 128256,
        "L": 80,
        "H_q": 64,
        "H_kv": 8,
        "D_h": 128,
        "F": 28672,
        **params,
    }
    return {
        "regime":
        regime,
        "hardware_preset":
        "tpu_v7x",
        "parameters":
        merged,
        "components": [
            {
                "id": "tok_embed",
                "component": "embedding/token_embedding",
                "layer_count": "1",
            },
            {
                "id": "gqa_attn",
                "component": "attention/gqa",
                "layer_count": "L",
            },
            {
                "id": "dense_ffn",
                "component": "ffn/dense_ffn",
                "layer_count": "L",
            },
            {
                "id": "rmsnorm_blocks",
                "component": "norm/rmsnorm",
                "layer_count": "L",
            },
            {
                "id": "lm_head",
                "component": "head/lm_head",
                "layer_count": "1",
            },
        ],
    }


class MegaKernelRooflineTest(unittest.TestCase):
    """Verifies naive and unavoidable-memory MegaKernel lower bounds."""

    def test_decode_megakernel_roofline_formula(self) -> None:
        """Checks decode MegaKernel step time and unavoidable HBM byte invariants."""
        res = evaluate_roofline(
            _dense_70b_spec(
                "decode",
                {
                    "B": 32,
                    "S_q": 1,
                    "S": 4096,
                    "TP": 8,
                },
            ))
        summary = res["summary"]
        std_ms = summary["single_step_time_ms"]
        mk = summary["megakernel"]
        unavoidable = mk["unavoidable_memory"]

        self.assertLessEqual(unavoidable["step_time_ms"], std_ms + 1e-12)
        self.assertGreaterEqual(unavoidable["speedup_vs_per_kernel"],
                                1.0 - 1e-9)
        self.assertLess(unavoidable["memory_time_ms"],
                        mk["naive"]["memory_time_ms"])
        expected_step_ms = max(
            mk["compute_time_ms"],
            unavoidable["memory_time_ms"],
            mk["communication_time_ms"],
        )
        self.assertTrue(
            math.isclose(unavoidable["step_time_ms"],
                         expected_step_ms,
                         rel_tol=1e-9))

        expected_unavoidable = (unavoidable["weight_bytes"] +
                                unavoidable["kv_cache_bytes"] +
                                unavoidable["other_unavoidable_bytes"])
        self.assertTrue(
            math.isclose(unavoidable["memory_bytes"],
                         expected_unavoidable,
                         rel_tol=1e-9))
        self.assertLess(unavoidable["memory_bytes"],
                        summary["total_hbm_bytes"])
        self.assertEqual(
            unavoidable["memory_time_formula"],
            ("(active_parameter_bytes + batch_size * kv_cache_bytes_per_seq +"
             " io_bytes) / BW_HBM"),
        )
        self.assertEqual(mk["mxu_vpu_overlap"], "parallel")
        self.assertGreater(mk["mxu_time_ms"], 0.0)
        self.assertGreater(mk["vpu_time_ms"], 0.0)
        self.assertTrue(
            math.isclose(
                mk["compute_time_ms"],
                max(mk["mxu_time_ms"], mk["vpu_time_ms"]),
                rel_tol=1e-12,
            ))

    def test_megakernel_parallel_vs_serial_mxu_vpu_overlap(self) -> None:
        """Checks parallel default vs explicit serial MXU/VPU overlap in compute_megakernel_roofline."""
        from core.megakernel import compute_megakernel_roofline
        from core.types import ComponentOutput

        mod = ComponentOutput(
            component_id="test/mod",
            name="TestMod",
            category="FFN",
            regime="decode",
            layer_count=10,
            compute_time_ns=1500.0,
            mxu_time_ns=1000.0,
            vpu_time_ns=500.0,
            memory_time_ns=200.0,
            megakernel_memory_time_ns=100.0,
        )
        symbols = {"BW_HBM": 7372.8}
        par = compute_megakernel_roofline([mod], "decode", symbols, 1.0)
        ser = compute_megakernel_roofline(
            [mod],
            "decode",
            symbols,
            1.0,
            mxu_vpu_overlap="serial",
        )
        self.assertEqual(par["mxu_vpu_overlap"], "parallel")
        self.assertEqual(ser["mxu_vpu_overlap"], "serial")
        self.assertTrue(
            math.isclose(par["compute_time_ms"], 0.01, rel_tol=1e-12))
        self.assertTrue(
            math.isclose(ser["compute_time_ms"], 0.015, rel_tol=1e-12))
        self.assertTrue(math.isclose(par["mxu_time_ms"], 0.01, rel_tol=1e-12))
        self.assertTrue(math.isclose(par["vpu_time_ms"], 0.005, rel_tol=1e-12))
        self.assertLess(par["unavoidable_memory"]["step_time_ms"],
                        ser["unavoidable_memory"]["step_time_ms"])

    def test_megakernel_vpu_dominated_and_invalid_overlap_raises(self) -> None:
        """Checks VPU-dominated parallel overlap and ValueError on invalid mxu_vpu_overlap."""
        from core.megakernel import compute_megakernel_roofline
        from core.types import ComponentOutput

        vpu_dom = ComponentOutput(
            component_id="test/vpu_mod",
            name="TestVpuMod",
            category="Norm",
            regime="decode",
            layer_count=10,
            compute_time_ns=1500.0,
            mxu_time_ns=300.0,
            vpu_time_ns=1200.0,
            memory_time_ns=200.0,
            megakernel_memory_time_ns=100.0,
        )
        symbols = {"BW_HBM": 7372.8}
        par = compute_megakernel_roofline([vpu_dom], "decode", symbols, 1.0)
        ser = compute_megakernel_roofline(
            [vpu_dom],
            "decode",
            symbols,
            1.0,
            mxu_vpu_overlap="serial",
        )
        self.assertTrue(
            math.isclose(par["compute_time_ms"], 0.012, rel_tol=1e-12))
        self.assertTrue(
            math.isclose(ser["compute_time_ms"], 0.015, rel_tol=1e-12))
        self.assertEqual(par["unavoidable_memory"]["bottleneck"], "Compute")
        self.assertLess(par["unavoidable_memory"]["step_time_ms"],
                        ser["unavoidable_memory"]["step_time_ms"])

        with self.assertRaises(ValueError):
            compute_megakernel_roofline(
                [vpu_dom],
                "decode",
                symbols,
                1.0,
                mxu_vpu_overlap="invalid",
            )

    def test_prefill_and_training_megakernel_roofline(self) -> None:
        """Checks MegaKernel invariants across prefill and training regimes."""
        for regime in ("prefill", "training"):
            with self.subTest(regime=regime):
                res = evaluate_roofline(
                    _dense_70b_spec(
                        regime,
                        {
                            "B": 2,
                            "S": 2048,
                            "TP": 8,
                        },
                    ))
                summary = res["summary"]
                unavoidable = summary["megakernel"]["unavoidable_memory"]
                self.assertLessEqual(
                    unavoidable["step_time_ms"],
                    summary["single_step_time_ms"] + 1e-12,
                )
                self.assertLess(unavoidable["memory_bytes"],
                                summary["total_hbm_bytes"])


if __name__ == "__main__":
    unittest.main()
