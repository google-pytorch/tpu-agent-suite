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
"""Tests CLI --emit-result-json against package/schemas/roofline-result.json and agent_contracts."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from typing import Any

from framework import agent_contracts
from package.tests.tpu_train_roofline import REPO_ROOT, RooflineImportGuard

_IMPORT_GUARD = RooflineImportGuard()
cli_mod: Any = None


def setUpModule() -> None:
    global cli_mod
    (cli_mod, ) = _IMPORT_GUARD.enter("cli")


def tearDownModule() -> None:
    _IMPORT_GUARD.exit()


_RESULT_SCHEMA_PATH = REPO_ROOT / "package" / "schemas" / "roofline-result.json"


class AgentResultContractTest(unittest.TestCase):
    """Verifies --emit-result-json conforms to roofline-result.json and check_status_payload."""

    def test_emit_result_json_single_spec_and_cells_rows(self) -> None:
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
                "batch_size": 32,
                "context_len": 4096,
                "weight_dtype": "bf16",
                "kv_dtype": "bf16",
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            spec_p = tmp_p / "spec.json"
            data_p = tmp_p / "roofline_data.json"
            md_p = tmp_p / "roofline_report.md"
            res_p = tmp_p / "roofline_result.json"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")

            cli_mod.main([
                "--spec",
                str(spec_p),
                "--output",
                str(data_p),
                "--render-md",
                str(md_p),
                "--emit-result-json",
                str(res_p),
            ])
            errors = agent_contracts.validate_json_file(
                _RESULT_SCHEMA_PATH, res_p)
            self.assertEqual(errors, [])

            res_obj = json.loads(res_p.read_text(encoding="utf-8"))
            self.assertEqual(res_obj["status"], "modeled")
            self.assertEqual(res_obj["provenance"], "modeled")
            self.assertEqual(res_obj["hardware"]["accelerator_type"], "v6e-8")
            self.assertIn("assumed", res_obj["hardware"])
            self.assertEqual(len(res_obj["artifacts"]), 2)

            # Now test --cells + --rows mode
            cells_res_p = tmp_p / "cells_result.json"
            cells_data_p = tmp_p / "cells_data.json"
            cli_mod.main([
                "--spec",
                str(spec_p),
                "--cells",
                json.dumps([
                    {
                        "name": "decode-b32",
                        "tokens": 32,
                        "kv_len": 4096,
                        "batch": 32
                    },
                    {
                        "name": "prefill-2k",
                        "tokens": 2048,
                        "kv_len": 2048,
                        "batch": 1
                    },
                ]),
                "--rows",
                "Attn: QK,Dense FFN: Down Proj",
                "--output",
                str(cells_data_p),
                "--emit-result-json",
                str(cells_res_p),
            ])
            errors_cells = agent_contracts.validate_json_file(
                _RESULT_SCHEMA_PATH, cells_res_p)
            self.assertEqual(errors_cells, [])
            cells_obj = json.loads(cells_res_p.read_text(encoding="utf-8"))
            self.assertEqual(len(cells_obj["rows"]), 4)
            self.assertTrue(
                all(r["bound_by"] in ("HBM", "MXU", "VPU", "collective")
                    for r in cells_obj["rows"]))

    def test_validate_result_payload_finds_schema_and_rejects_invalid(
            self) -> None:
        """Schema discovery finds roofline-result.json and rejects invalid payloads."""
        import jsonschema

        schema_path = cli_mod._find_result_schema_path()
        self.assertIsNotNone(schema_path)
        self.assertEqual(
            pathlib.Path(schema_path).resolve(),
            _RESULT_SCHEMA_PATH.resolve(),
        )
        with self.assertRaises(ValueError):
            cli_mod.validate_result_payload({
                "status":
                "modeled",
                "summary":
                "missing required fields",
            })
        with self.assertRaises(jsonschema.ValidationError):
            cli_mod.validate_result_payload({
                "status": "modeled",
                "summary": "unknown extra key",
                "provenance": "modeled",
                "results": {
                    "roofline_ms": 1.0
                },
                "hardware": {
                    "accelerator_type": "v6e-8",
                    "sources": ["preset:tpu_v6e"],
                },
                "artifacts": ["/tmp/a.json"],
                "run_id": "should-be-rejected",
            })


if __name__ == "__main__":
    unittest.main()
