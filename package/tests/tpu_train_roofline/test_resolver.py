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
"""Tests for workload resolution, overrides, additional_components, and path containment."""

from __future__ import annotations

import unittest
from typing import Any

from package.tests.tpu_train_roofline import RooflineImportGuard

_IMPORT_GUARD = RooflineImportGuard()
evaluate_roofline: Any = None
resolve_component_path: Any = None
load_preset_file: Any = None


def setUpModule() -> None:
    global evaluate_roofline, resolve_component_path, load_preset_file
    api_mod, reg_mod, res_mod = _IMPORT_GUARD.enter("api", "core.registry",
                                                    "core.resolver")
    evaluate_roofline = api_mod.evaluate_roofline
    resolve_component_path = reg_mod.resolve_component_path
    load_preset_file = res_mod.load_preset_file


def tearDownModule() -> None:
    _IMPORT_GUARD.exit()


_BASE_COMPONENTS = [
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
]


class ResolverTest(unittest.TestCase):
    """Verifies workload resolution, component splice edits, and path-traversal guards."""

    def test_component_overrides_and_additional_components(self) -> None:
        """Evaluates component_overrides and additional_components splicing."""
        # Shape from https://huggingface.co/meta-llama/Llama-3.1-70B/blob/main/config.json
        base_params = {
            "D": 8192,
            "V": 128256,
            "L": 80,
            "H_q": 64,
            "H_kv": 8,
            "D_h": 128,
            "F": 28672,
            "B": 1,
            "S": 2048,
            "TP": 8,
        }
        base_res = evaluate_roofline({
            "regime": "prefill",
            "hardware_preset": "tpu_v7x",
            "parameters": base_params,
            "components": _BASE_COMPONENTS,
        })
        overridden_res = evaluate_roofline({
            "regime":
            "prefill",
            "hardware_preset":
            "tpu_v7x",
            "parameters": {
                **base_params,
                "F": 32768,
            },
            "components":
            _BASE_COMPONENTS,
            "component_overrides": {
                "dense_ffn": {
                    "layer_count": 40
                },
            },
            "additional_components": [{
                "action": "append",
                "id": "extra_norm",
                "component": "norm/rmsnorm",
                "layer_count": "2",
            }],
        })
        self.assertGreater(base_res["summary"]["total_step_time_ms"], 0)
        self.assertNotEqual(
            overridden_res["summary"]["total_step_time_ms"],
            base_res["summary"]["total_step_time_ms"],
        )
        mod_by_id = {m["id"]: m for m in overridden_res["modules"]}
        self.assertIn("extra_norm", mod_by_id)
        self.assertEqual(mod_by_id["dense_ffn"]["layer_count"], 40)

        # Verify component_overrides takes effect independently of parameter changes
        only_override_res = evaluate_roofline({
            "regime": "prefill",
            "hardware_preset": "tpu_v7x",
            "parameters": base_params,
            "components": _BASE_COMPONENTS,
            "component_overrides": {
                "dense_ffn": {
                    "layer_count": 40
                },
            },
        })
        only_override_mods = {m["id"]: m for m in only_override_res["modules"]}
        self.assertEqual(only_override_mods["dense_ffn"]["layer_count"], 40)
        self.assertNotEqual(
            only_override_res["summary"]["total_step_time_ms"],
            base_res["summary"]["total_step_time_ms"],
        )

        # Verify unmatched target_id or missing target_id on remove raises ValueError
        for bad_item in (
            {
                "action": "remove",
                "target_id": "nonexistent_comp"
            },
            {
                "action": "remove"
            },
            {
                "action": "insert_before",
                "target_id": "nonexistent_comp",
                "component": "norm/rmsnorm",
            },
            {
                "action": "insert_after",
                "target_id": "nonexistent_comp",
                "component": "norm/rmsnorm",
            },
        ):
            with self.subTest(bad_item=bad_item):
                with self.assertRaises(ValueError):
                    evaluate_roofline({
                        "regime": "prefill",
                        "hardware_preset": "tpu_v7x",
                        "parameters": base_params,
                        "components": _BASE_COMPONENTS,
                        "additional_components": [bad_item],
                    })

    def test_preset_and_component_path_traversal_rejected(self) -> None:
        """Rejects path traversal and arbitrary file paths in preset/component loaders."""
        for bad_preset in ("../models/deepseek_v3", "../../etc/passwd", "a/b"):
            with self.subTest(bad_preset=bad_preset):
                with self.assertRaises(ValueError):
                    load_preset_file(bad_preset, category="hardware")

        for bad_comp in (
                "../../etc/passwd.py",
                "/tmp/evil_component.py",
                "../core/evaluator",
                "attention/../ffn/moe",
        ):
            with self.subTest(bad_comp=bad_comp):
                with self.assertRaises(ValueError):
                    resolve_component_path(bad_comp)


if __name__ == "__main__":
    unittest.main()
