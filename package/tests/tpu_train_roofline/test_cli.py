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
"""Unit tests for the analytic_roofline CLI, custom kernels, hardware citations, and schema validation."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from typing import Any

import jsonschema

from package.tests.tpu_train_roofline import (ROOFLINE_SCRIPTS_DIR,
                                              RooflineImportGuard, fixtures)

_IMPORT_GUARD = RooflineImportGuard()
call_spec: Any = None
cli: Any = None
formatter: Any = None


def setUpModule() -> None:
    global call_spec, cli, formatter
    call_spec, cli, formatter = _IMPORT_GUARD.enter("call_spec", "cli",
                                                    "formatter")


def tearDownModule() -> None:
    _IMPORT_GUARD.exit()


def _run_cli_in_process(argv: list[str]) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cli.main(argv)
    return buf.getvalue()


class RooflineCliTest(unittest.TestCase):

    def test_cli_subprocess_entrypoint_and_in_process_flags(self) -> None:
        cli_script = ROOFLINE_SCRIPTS_DIR / "cli.py"

        # 1 subprocess smoke check for executable CLI entrypoint & exit code
        proc = subprocess.run(
            [sys.executable, str(cli_script), "--list-presets"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        presets_payload = json.loads(proc.stdout)
        self.assertEqual(presets_payload["roofline_engine"],
                         "analytic_roofline")
        self.assertNotIn("model_presets", presets_payload)
        self.assertNotIn("model_preset_summaries", presets_payload)
        hw_sums = presets_payload["hw_preset_summaries"]
        self.assertGreater(hw_sums["v7x_64"]["Peak_MXU_BF16"], 0)
        self.assertEqual(hw_sums["v7x_64"]["slice_size"], 64)
        self.assertGreater(hw_sums["v6e_8"]["BW_HBM"], 0)

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as bad_flag_ctx:
                cli.main(["--unknown-typo-flag"])
        self.assertNotEqual(bad_flag_ctx.exception.code, 0)

        # Remaining CLI checks run in-process via cli.main([...])
        hw_inspect = json.loads(
            _run_cli_in_process(["--inspect-preset", "v6e_8"]))
        self.assertEqual(hw_inspect["base_hardware"], "tpu_v6e")

        call_schema = json.loads(
            _run_cli_in_process(["--show-call-spec-schema"]))
        self.assertEqual(call_schema["title"], "RooflineCallSpec")

        out_schema = json.loads(_run_cli_in_process(["--show-output-schema"]))
        self.assertIn("hbm_budget", out_schema["properties"])
        self.assertIn("what_if_scenarios", out_schema["properties"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            spec_path = tmp_p / "spec.json"
            out_json = tmp_p / "roofline_data.json"
            out_md = tmp_p / "roofline_report.md"
            base_params, base_comps = fixtures.get_arch_fixture("llama3_8b")
            spec_path.write_text(
                json.dumps({
                    "model": "custom",
                    "model_overrides": {
                        "name": "llama3_8b",
                        **base_params,
                    },
                    "components": base_comps,
                    "hardware": "v6e_8",
                    "regime": "decode",
                    "parallelism": {
                        "tp": 8,
                        "ep": 1,
                        "dp": 1,
                    },
                    "serving_config": {
                        "batch_size": 64,
                        "context_len": 1024,
                        "prompt_len": 512,
                    },
                }),
                encoding="utf-8",
            )
            _run_cli_in_process([
                "--spec",
                str(spec_path),
                "--output",
                str(out_json),
                "--render-md",
                str(out_md),
            ])
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())
            ir = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(ir["metadata"]["roofline_engine"],
                             "analytic_roofline")
            self.assertNotIn("simulator_backend", ir["metadata"])
            self.assertIn("megakernel", ir["summary"])
            md_text = out_md.read_text(encoding="utf-8")
            self.assertIn("Roofline Engine `analytic_roofline`", md_text)
            self.assertIn("### Assumptions", md_text)

    def test_custom_model_components_and_custom_kernel(self) -> None:
        comp_catalog = json.loads(_run_cli_in_process(["--list-components"]))
        comp_ids = {c["component"] for c in comp_catalog["components"]}
        self.assertIn("attention/mla", comp_ids)
        self.assertIn("primitives/custom_kernel", comp_ids)

        insp_data = json.loads(
            _run_cli_in_process(
                ["--inspect-component", "primitives/custom_kernel"]))
        self.assertEqual(insp_data["component"], "primitives/custom_kernel")
        self.assertIn("compute_terms", insp_data["params"])

        base_params, base_comps = fixtures.get_arch_fixture("gemma4_26b")
        base_comps.insert(
            -1,
            {
                "id": "novel_fused_gate",
                "component": "primitives/custom_kernel",
                "name": "Novel Fused Adapter Kernel",
                "layer_count": "1",
                "params": {
                    "compute_terms": [{
                        "name": "Low-rank adapter GEMM",
                        "formula": "2 * B * S_q * D * 64 / TP",
                        "pipe": "Peak_MXU_BF16",
                    }],
                    "memory_terms": [{
                        "name": "Adapter weight read",
                        "formula": "D * 64 * bytes_weight_read / TP",
                        "tensor_class": "weight",
                    }],
                    "comm_terms": [{
                        "name": "TP AllReduce",
                        "collective_type": "AllReduce",
                        "axis": "TP",
                        "volume_formula": "B * S_q * D * bytes_act",
                    }],
                },
            },
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            custom_spec = tmp_p / "custom_spec.json"
            out_ir_path = tmp_p / "custom_ir.json"
            custom_spec.write_text(
                json.dumps({
                    "model": "custom",
                    "hardware": "v6e_8",
                    "regime": "decode",
                    "parallelism": {
                        "tp": 8,
                        "ep": 8,
                        "dp": 1,
                    },
                    "serving_config": {
                        "batch_size": 128,
                        "context_len": 1024,
                        "prompt_len": 512,
                    },
                    "model_overrides": {
                        "name": "gemma4_26b_custom",
                        **base_params,
                    },
                    "components": base_comps,
                }),
                encoding="utf-8",
            )
            _run_cli_in_process([
                "--spec",
                str(custom_spec),
                "--output",
                str(out_ir_path),
            ])
            custom_ir = json.loads(out_ir_path.read_text(encoding="utf-8"))
            self.assertGreater(custom_ir["summary"]["total_step_time_ms"], 0.0)
            mod_names = [m["name"] for m in custom_ir["modules"]]
            self.assertTrue(
                any("Novel Fused Adapter Kernel" in n for n in mod_names))

    def test_hardware_citations_and_schema_validation(self) -> None:
        hw_dir = ROOFLINE_SCRIPTS_DIR / "hardware"
        hw_files = sorted(hw_dir.glob("*.json"))
        self.assertTrue(hw_files)
        for pfile in hw_files:
            data = json.loads(pfile.read_text(encoding="utf-8"))
            sources = data.get("sources", {})
            for k, v in data.get("parameters", {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    self.assertIn(
                        k,
                        sources,
                        f"{pfile.name} numeric hardware parameter {k!r} lacks citation in 'sources'",
                    )

        with self.assertRaises(jsonschema.ValidationError):
            call_spec.validate_call_spec({})
        with self.assertRaises(jsonschema.ValidationError):
            formatter.load_and_validate({})

    def test_rows_file_path_and_at_path_filtering(self) -> None:
        """Verifies --rows accepts JSON file paths and @paths end-to-end."""
        base_params, base_comps = fixtures.get_arch_fixture("llama3_8b")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            spec_p = tmp_p / "spec.json"
            cells_p = tmp_p / "cells.json"
            rows_p = tmp_p / "rows.json"
            spec_p.write_text(
                json.dumps({
                    "model": "custom",
                    "model_overrides": {
                        "name": "llama3_8b",
                        **base_params,
                    },
                    "components": base_comps,
                    "tpu": {
                        "accelerator_type": "v6e-8",
                        "topology": "2x4",
                    },
                    "regime": "decode",
                    "parallelism": {
                        "tp": 8,
                        "ep": 1,
                        "dp": 1,
                    },
                    "serving_config": {
                        "batch_size": 32,
                        "context_len": 4096,
                        "prompt_len": 1024,
                    },
                }),
                encoding="utf-8",
            )
            cells_p.write_text(
                json.dumps([
                    {
                        "name": "decode-b32",
                        "tokens": 32,
                        "kv_len": 4096,
                        "batch": 32,
                    },
                    {
                        "name": "prefill-2k",
                        "tokens": 2048,
                        "kv_len": 2048,
                        "batch": 1,
                    },
                ]),
                encoding="utf-8",
            )
            requested_rows = ["Attn: QK", "Dense FFN: Down Proj"]
            rows_p.write_text(json.dumps(requested_rows), encoding="utf-8")

            for label, rows_arg in (("plain_path", str(rows_p)),
                                    ("at_path", f"@{rows_p}")):
                with self.subTest(rows_arg=label):
                    out_data = tmp_p / f"data_{label}.json"
                    out_res = tmp_p / f"result_{label}.json"
                    _run_cli_in_process([
                        "--spec",
                        str(spec_p),
                        "--cells",
                        str(cells_p),
                        "--rows",
                        rows_arg,
                        "--output",
                        str(out_data),
                        "--emit-result-json",
                        str(out_res),
                    ])
                    res_payload = json.loads(
                        out_res.read_text(encoding="utf-8"))
                    self.assertEqual(res_payload["status"], "modeled")
                    self.assertEqual(len(res_payload["rows"]), 4)
                    self.assertEqual(
                        {r["operator"]
                         for r in res_payload["rows"]},
                        set(requested_rows),
                    )
                    self.assertEqual(
                        {r["cell"]
                         for r in res_payload["rows"]},
                        {"decode-b32", "prefill-2k"},
                    )

            with self.assertRaises(FileNotFoundError):
                cli._parse_rows_arg(f"@{tmp_p / 'missing_rows.json'}")
            with self.assertRaises(FileNotFoundError):
                cli._parse_rows_arg(str(tmp_p / "missing_rows.json"))
            with self.assertRaises(FileNotFoundError):
                cli._parse_rows_arg("nonexistent_rows.json")

            str_json_p = tmp_p / "rows_str.json"
            str_json_p.write_text(json.dumps("Attn: QK, Dense FFN: Down Proj"),
                                  encoding="utf-8")
            self.assertEqual(
                cli._parse_rows_arg(str(str_json_p)),
                ["Attn: QK", "Dense FFN: Down Proj"],
            )

            bad_json_p = tmp_p / "rows_obj.json"
            bad_json_p.write_text(json.dumps({"not": "a list"}),
                                  encoding="utf-8")
            with self.assertRaises(ValueError):
                cli._parse_rows_arg(str(bad_json_p))

    def test_hw_overrides_excluded_from_hardware_assumed(self) -> None:
        """Explicit hw_overrides must not appear in hardware.assumed and must be cited in sources."""
        base_params, base_comps = fixtures.get_arch_fixture("llama3_8b")
        base_spec: dict[str, Any] = {
            "model": "custom",
            "model_overrides": {
                "name": "llama3_8b",
                **base_params,
            },
            "components": base_comps,
            "tpu": {
                "accelerator_type": "v6e-8",
                "topology": "2x4",
            },
            "regime": "decode",
            "parallelism": {
                "tp": 8,
                "ep": 1,
                "dp": 1,
            },
            "serving_config": {
                "batch_size": 32,
                "context_len": 2048,
                "prompt_len": 1024,
            },
        }
        dummy_payload = {
            "summary": {
                "total_step_time_ms": 1.23,
                "overall_bound": "Memory",
            }
        }

        default_res = cli.build_agent_result_payload(
            spec_dict=base_spec,
            roofline_payload=dummy_payload,
            artifacts=["/tmp/roofline_data.json"],
        )
        default_assumed_keys = {
            item.split("=", 1)[0]
            for item in default_res["hardware"].get("assumed", [])
        }
        self.assertIn("ICI_LATENCY_US", default_assumed_keys)
        self.assertIn("Peak_VPU_BF16", default_assumed_keys)

        overridden_spec = dict(base_spec)
        overridden_spec["hw_overrides"] = {
            "ici_latency_us": 1.25,
            "vpu_bf16_tflops_per_chip": 99.0,
            "vpu_fp32_tflops_per_chip": 55.0,
        }
        eval_res = cli.api.evaluate_roofline_spec(overridden_spec)
        self.assertAlmostEqual(eval_res.symbols["Peak_VPU_BF16"],
                               99.0,
                               places=6)
        self.assertAlmostEqual(eval_res.symbols["Peak_VPU_FP32"],
                               55.0,
                               places=6)
        overridden_res = cli.build_agent_result_payload(
            spec_dict=overridden_spec,
            roofline_payload=dummy_payload,
            artifacts=["/tmp/roofline_data.json"],
        )
        overridden_assumed_keys = {
            item.split("=", 1)[0]
            for item in overridden_res["hardware"].get("assumed", [])
        }
        self.assertNotIn("ICI_LATENCY_US", overridden_assumed_keys)
        self.assertNotIn("Peak_VPU", overridden_assumed_keys)
        self.assertNotIn("Peak_VPU_BF16", overridden_assumed_keys)
        self.assertNotIn("Peak_VPU_FP32", overridden_assumed_keys)
        sources_text = "\n".join(overridden_res["hardware"]["sources"])
        self.assertIn("ICI_LATENCY_US: caller/KB override", sources_text)
        self.assertIn("Peak_VPU_BF16: caller/KB override", sources_text)

        # Verify TPU7x d2d_bw_gbs override updates BW_D2D in both evaluator and provenance.
        v7x_spec = dict(base_spec)
        v7x_spec["tpu"] = {"accelerator_type": "tpu7x-8", "topology": "2x2x1"}
        v7x_spec["hw_overrides"] = {"d2d_bw_gbs": 800.0}
        v7x_eval = cli.api.evaluate_roofline_spec(v7x_spec)
        self.assertAlmostEqual(v7x_eval.symbols["BW_D2D"], 800.0, places=6)
        v7x_res = cli.build_agent_result_payload(
            spec_dict=v7x_spec,
            roofline_payload=dummy_payload,
            artifacts=["/tmp/roofline_data.json"],
        )
        v7x_assumed_keys = {
            item.split("=", 1)[0]
            for item in v7x_res["hardware"].get("assumed", [])
        }
        self.assertNotIn("BW_D2D", v7x_assumed_keys)
        self.assertIn(
            "BW_D2D: caller/KB override",
            "\n".join(v7x_res["hardware"]["sources"]),
        )

    def test_bf16_serving_emits_fp8_kv_and_fp8_full_what_if(self) -> None:
        """BF16 serving specs emit both fp8_kv and fp8_full what-if scenarios consistently."""
        base_params, base_comps = fixtures.get_arch_fixture("llama3_8b")
        gemma_like_spec: dict[str, Any] = {
            "model": "custom",
            "model_overrides": {
                "name": "gemma4_31b_like_bf16",
                **base_params,
                "num_layers": 60,
                "hidden_dim": 5376,
                "ffn_hidden_dim": 21504,
                "num_q_heads": 32,
                "num_kv_heads": 16,
                "head_dim": 256,
            },
            "components": base_comps,
            "tpu": {
                "accelerator_type": "tpu7x-8",
                "topology": "2x2x1",
            },
            "regime": "decode",
            "parallelism": {
                "tp": 4,
                "dp": 2,
                "ep": 1,
            },
            "serving_config": {
                "batch_size": 64,
                "context_len": 4096,
                "prompt_len": 2048,
                "weight_dtype": "bf16",
                "kv_dtype": "bf16",
            },
        }
        workload = {
            "isl": 2048,
            "osl": 512,
            "concurrency": 64,
            "max_num_batched_tokens": 2048,
            "max_num_seqs": 128,
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            out_json = tmp_p / "roofline_data.json"
            out_md = tmp_p / "roofline_report.md"
            out_res = tmp_p / "roofline_result.json"

            data = cli.run_cli(
                spec_path=gemma_like_spec,
                output_path=str(out_json),
                render_md_path=str(out_md),
                serving_workload=workload,
                roofline_model="1",
                emit_result_json=str(out_res),
            )

            scenarios = data.get("what_if_scenarios")
            self.assertIsInstance(scenarios, list)
            by_name = {s["scenario"]: s for s in scenarios}
            self.assertEqual(list(by_name.keys()), ["fp8_kv", "fp8_full"])

            base_step_ms = float(data["summary"]["total_step_time_ms"])
            base_weights_gib = float(data["hbm_budget"]["weights_gib"])
            base_kv_gib = float(data["hbm_budget"]["kv_cache_gib"])
            base_hbm_gib = float(data["hbm_budget"]["total_required_gib"])
            base_m1_tps = float(data["serving_schedule"]["models"]["model1"]
                                ["peak_output_tok_s"])

            fp8_kv = by_name["fp8_kv"]
            fp8_full = by_name["fp8_full"]

            # fp8_kv: weights unchanged (bf16), KV halved (fp8), step time <= baseline.
            self.assertEqual(fp8_kv["label"], "bf16w + fp8kv")
            self.assertEqual(fp8_kv["weight_dtype"], "bf16")
            self.assertEqual(fp8_kv["kv_dtype"], "fp8")
            self.assertAlmostEqual(fp8_kv["weights_gib"],
                                   base_weights_gib,
                                   places=3)
            self.assertAlmostEqual(fp8_kv["kv_cache_gib"],
                                   base_kv_gib * 0.5,
                                   places=3)
            self.assertLessEqual(fp8_kv["step_time_ms"], base_step_ms)
            self.assertGreaterEqual(fp8_kv["speedup_vs_baseline"], 1.0)

            # fp8_full: weights halved (fp8), KV halved (fp8), strictly faster than fp8_kv.
            self.assertEqual(fp8_full["label"], "fp8w + fp8a + fp8kv")
            self.assertEqual(fp8_full["weight_dtype"], "fp8")
            self.assertEqual(fp8_full["kv_dtype"], "fp8")
            self.assertEqual(fp8_full["act_dtype"], "fp8")
            self.assertLess(fp8_full["weights_gib"], base_weights_gib * 0.6)
            self.assertAlmostEqual(fp8_full["kv_cache_gib"],
                                   fp8_kv["kv_cache_gib"],
                                   places=3)
            self.assertLess(fp8_full["hbm_total_gib"], fp8_kv["hbm_total_gib"])
            self.assertLess(fp8_kv["hbm_total_gib"], base_hbm_gib)
            self.assertLess(fp8_full["step_time_ms"], fp8_kv["step_time_ms"])
            self.assertGreater(fp8_full["speedup_vs_baseline"],
                               fp8_kv["speedup_vs_baseline"])
            self.assertAlmostEqual(
                fp8_full["speedup_vs_baseline"],
                base_step_ms / fp8_full["step_time_ms"],
                places=3,
            )

            # Serving schedule consistency: fp8_full expands KV pool and peak throughput.
            self.assertGreater(fp8_full["kv_pool_gib"], fp8_kv["kv_pool_gib"])
            self.assertGreater(
                fp8_full["model1_peak_output_tok_s"],
                fp8_kv["model1_peak_output_tok_s"],
            )
            self.assertGreater(fp8_kv["model1_peak_output_tok_s"], base_m1_tps)

            # Markdown report and roofline_result.json both surface fp8_kv and fp8_full.
            md_text = out_md.read_text(encoding="utf-8")
            self.assertIn("Precision What-If Scenarios", md_text)
            self.assertIn("`fp8_kv`", md_text)
            self.assertIn("`fp8_full`", md_text)
            self.assertIn("Model1 Peak (tok/s)", md_text)
            self.assertNotIn("Model2 Peak (tok/s)", md_text)
            res_payload = json.loads(out_res.read_text(encoding="utf-8"))
            self.assertEqual(res_payload["status"], "modeled")
            self.assertIn("fp8_full",
                          res_payload["results"]["what_if_scenarios"])

            # When baseline already has fp8 KV + bf16 weights, only fp8_full is emitted.
            bf16w_fp8kv_spec = copy.deepcopy(gemma_like_spec)
            bf16w_fp8kv_spec["serving_config"]["kv_dtype"] = "fp8"
            data_kv8 = cli.run_cli(spec_path=bf16w_fp8kv_spec,
                                   output_path=None)
            self.assertEqual(
                [s["scenario"] for s in data_kv8.get("what_if_scenarios", [])],
                ["fp8_full"],
            )

            # When baseline is already full FP8, no what_if_scenarios are emitted.
            fp8_spec = copy.deepcopy(gemma_like_spec)
            fp8_spec["serving_config"]["weight_dtype"] = "fp8"
            fp8_spec["serving_config"]["kv_dtype"] = "fp8"
            data_fp8 = cli.run_cli(spec_path=fp8_spec, output_path=None)
            self.assertNotIn("what_if_scenarios", data_fp8)

    def test_precision_what_if_edge_cases_and_cells_markdown(self) -> None:
        """Covers training suppression, fp8=0 suppression, v6e, MoE routed weights, fp8w+bf16kv, and --cells --render-md."""
        base_params, base_comps = fixtures.get_arch_fixture("llama3_8b")
        workload = {
            "isl": 2048,
            "osl": 512,
            "concurrency": 32,
            "max_num_batched_tokens": 2048,
            "max_num_seqs": 64,
        }

        # (a) Training regime emits no what_if_scenarios even with --serving-workload.
        train_spec: dict[str, Any] = {
            "model": "custom",
            "model_overrides": {
                "name": "llama3_8b_train",
                **base_params,
            },
            "components": base_comps,
            "tpu": {
                "accelerator_type": "tpu7x-8",
                "topology": "2x2x1",
            },
            "regime": "training",
            "parallelism": {
                "tp": 4,
                "fsdp": 2,
                "dp": 1,
                "ep": 1,
            },
            "training_config": {
                "global_batch_size": 32,
                "seq_len": 4096,
                "param_dtype": "bf16",
            },
        }
        train_data = cli.run_cli(
            spec_path=train_spec,
            output_path=None,
            serving_workload=workload,
            roofline_model="1",
        )
        self.assertNotIn("what_if_scenarios", train_data)
        self.assertEqual(
            cli.build_precision_what_ifs(
                train_spec,
                parsed_workload=workload,
                roofline_model="1",
            ),
            [],
        )

        # (b) Hardware with fp8_tflops_per_chip=0 suppresses what-ifs.
        no_fp8_spec: dict[str, Any] = {
            "model": "custom",
            "model_overrides": {
                "name": "llama3_8b_no_fp8",
                **base_params,
            },
            "components": base_comps,
            "tpu": {
                "accelerator_type": "tpu7x-8",
                "topology": "2x2x1",
            },
            "hw_overrides": {
                "fp8_tflops_per_chip": 0.0,
            },
            "regime": "decode",
            "parallelism": {
                "tp": 4,
                "dp": 2,
                "ep": 1,
            },
            "serving_config": {
                "batch_size": 32,
                "context_len": 2048,
                "prompt_len": 1024,
                "weight_dtype": "bf16",
                "kv_dtype": "bf16",
            },
        }
        no_fp8_data = cli.run_cli(spec_path=no_fp8_spec, output_path=None)
        self.assertNotIn("what_if_scenarios", no_fp8_data)

        # (c) Non-v7x TPU (v6e, where Peak_MXU_FP8 == Peak_MXU_BF16):
        # compute_time_ms is unchanged while weights_gib halves in fp8_full.
        v6e_spec: dict[str, Any] = {
            "model": "custom",
            "model_overrides": {
                "name": "llama3_8b_v6e",
                **base_params,
            },
            "components": base_comps,
            "hardware": "v6e_8",
            "regime": "decode",
            "parallelism": {
                "tp": 8,
                "dp": 1,
                "ep": 1,
            },
            "serving_config": {
                "batch_size": 32,
                "context_len": 2048,
                "prompt_len": 1024,
                "weight_dtype": "bf16",
                "kv_dtype": "bf16",
            },
        }
        v6e_data = cli.run_cli(spec_path=v6e_spec, output_path=None)
        v6e_by_name = {
            s["scenario"]: s
            for s in v6e_data.get("what_if_scenarios", [])
        }
        self.assertEqual(list(v6e_by_name.keys()), ["fp8_kv", "fp8_full"])
        base_compute_ms = float(v6e_data["summary"]["total_compute_time_ms"])
        base_weights_gib = float(v6e_data["hbm_budget"]["weights_gib"])
        self.assertAlmostEqual(
            v6e_by_name["fp8_full"]["compute_time_ms"],
            base_compute_ms,
            places=5,
        )
        self.assertAlmostEqual(
            v6e_by_name["fp8_full"]["weights_gib"],
            base_weights_gib * 0.5,
            places=3,
        )

        # (d) MoE spec with explicit routed_weight_dtype="bf16" halves weights_gib in fp8_full.
        moe_params, moe_comps = fixtures.get_arch_fixture("gemma4_26b")
        moe_spec: dict[str, Any] = {
            "model": "custom",
            "model_overrides": {
                "name": "gemma4_26b_bf16_routed",
                **moe_params,
            },
            "components": moe_comps,
            "tpu": {
                "accelerator_type": "tpu7x-8",
                "topology": "2x2x1",
            },
            "regime": "decode",
            "parallelism": {
                "tp": 4,
                "ep": 4,
                "dp": 1,
            },
            "serving_config": {
                "batch_size": 64,
                "context_len": 2048,
                "prompt_len": 1024,
                "weight_dtype": "bf16",
                "routed_weight_dtype": "bf16",
                "routed_weight_read_dtype": "bf16",
                "kv_dtype": "bf16",
                "kv_write_dtype": "bf16",
            },
        }
        moe_data = cli.run_cli(spec_path=moe_spec, output_path=None)
        moe_by_name = {
            s["scenario"]: s
            for s in moe_data.get("what_if_scenarios", [])
        }
        self.assertEqual(list(moe_by_name.keys()), ["fp8_kv", "fp8_full"])
        moe_base_w = float(moe_data["hbm_budget"]["weights_gib"])
        moe_base_kv = float(moe_data["hbm_budget"]["kv_cache_gib"])
        self.assertAlmostEqual(
            moe_by_name["fp8_full"]["weights_gib"],
            moe_base_w * 0.5,
            places=2,
        )
        self.assertAlmostEqual(
            moe_by_name["fp8_kv"]["kv_cache_gib"],
            moe_base_kv * 0.5,
            places=2,
        )

        # (e) W8A8 fp8 weights + bf16 KV emits fp8_kv (upgrading KV to FP8 without redundant fp8_full).
        fp8w_bf16kv_spec = copy.deepcopy(v6e_spec)
        fp8w_bf16kv_spec["serving_config"]["weight_dtype"] = "fp8"
        fp8w_bf16kv_spec["serving_config"]["kv_dtype"] = "bf16"
        fp8w_data = cli.run_cli(spec_path=fp8w_bf16kv_spec, output_path=None)
        fp8w_scens = fp8w_data.get("what_if_scenarios") or []
        self.assertEqual([s["scenario"] for s in fp8w_scens], ["fp8_kv"])
        self.assertEqual(fp8w_scens[0]["label"], "fp8w + fp8kv")
        self.assertAlmostEqual(
            fp8w_scens[0]["kv_cache_gib"],
            float(fp8w_data["hbm_budget"]["kv_cache_gib"]) * 0.5,
            places=3,
        )

        # (f) --cells + --serving-workload + --render-md includes Precision What-If Scenarios in Markdown.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            out_json = tmp_p / "cells_data.json"
            out_md = tmp_p / "cells_report.md"
            cells = [
                {
                    "name": "decode-b32",
                    "tokens": 32,
                    "kv_len": 2048,
                    "batch": 32,
                },
                {
                    "name": "prefill-2k",
                    "tokens": 2048,
                    "kv_len": 2048,
                    "batch": 1,
                },
            ]
            cells_data = cli.run_cli(
                spec_path=v6e_spec,
                output_path=str(out_json),
                render_md_path=str(out_md),
                cells=cells,
                serving_workload=workload,
                roofline_model="both",
            )
            self.assertIn("what_if_scenarios", cells_data)
            self.assertTrue(out_md.is_file())
            cells_md = out_md.read_text(encoding="utf-8")
            self.assertIn("## Precision What-If Scenarios", cells_md)
            self.assertIn("`fp8_kv`", cells_md)
            self.assertIn("`fp8_full`", cells_md)
            self.assertIn("Model1 Peak (tok/s)", cells_md)
            self.assertIn("Model2 Peak (tok/s)", cells_md)

    def test_rows_slash_operator_and_padded_matmul_and_cells_baseline(
            self) -> None:
        """Regression tests for --rows with '/', padded matmul, and --cells what-if baseline."""
        # --rows containing '/' inside an operator name must not be treated as a file path
        self.assertEqual(
            cli._parse_rows_arg("Embedding TP AllGather / AllReduce"),
            ["Embedding TP AllGather / AllReduce"],
        )
        with self.assertRaises(FileNotFoundError):
            cli._parse_rows_arg("./nonexistent_rows.json")
        with self.assertRaises(FileNotFoundError):
            cli._parse_rows_arg("@nonexistent_rows.txt")

        # Padded primitives/matmul passes CLI IR validation, pads only K,
        # defaults K to 1024 (not global MoE K=1), and honors rhs_tensor_class bytes.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            mm_spec = tmp_p / "mm_spec.json"
            mm_out = tmp_p / "mm_out.json"
            mm_spec.write_text(
                json.dumps({
                    "model":
                    "custom",
                    "hardware":
                    "v7x_2x2x1",
                    "regime":
                    "decode",
                    "parallelism": {
                        "tp": 1,
                        "dp": 1
                    },
                    "serving_config": {
                        "batch_size": 1,
                        "context_len": 1024,
                        "weight_dtype": "fp8",
                        "act_dtype": "bf16",
                        "mxu_contraction_padding": True,
                    },
                    "model_overrides": {
                        "name": "matmul_unit",
                        "L": 1,
                        "D": 1024
                    },
                    "components": [
                        {
                            "id": "mm_default_k",
                            "name": "mm_default_k",
                            "component": "primitives/matmul",
                            "layer_count": "1",
                            "params": {
                                "M": 8,
                                "N": 2048,
                                "rhs_tensor_class": "activation",
                            },
                        },
                        {
                            "id": "mm_small_k",
                            "name": "mm_small_k",
                            "component": "primitives/matmul",
                            "layer_count": "1",
                            "params": {
                                "M": 8,
                                "N": 2048,
                                "K": 64,
                            },
                        },
                    ],
                }),
                encoding="utf-8",
            )
            mm_data = cli.run_cli(spec_path=str(mm_spec),
                                  output_path=str(mm_out))
            self.assertGreater(mm_data["summary"]["total_step_time_ms"], 0.0)
            mods = {m["name"]: m for m in mm_data["modules"]}
            # Default K=1024 -> FLOPs = 2 * 8 * 2048 * 1024 (M=8 is NOT padded to 256)
            self.assertAlmostEqual(
                mods["mm_default_k"]["unit_flops"],
                2.0 * 8 * 2048 * 1024,
                places=3,
            )
            # rhs_tensor_class="activation" under fp8w/bf16a uses bytes_act=2, not bytes_weight_read=1
            expected_bytes = ((8 * 1024 + 8 * 2048) + 1024 * 2048) * 2.0
            self.assertAlmostEqual(
                mods["mm_default_k"]["unit_bytes"],
                expected_bytes,
                places=3,
            )
            # K=64 < MXU_DIM=256 -> K padded to 256, M/N unpadded
            self.assertAlmostEqual(
                mods["mm_small_k"]["unit_flops"],
                2.0 * 8 * 2048 * 256,
                places=3,
            )

            # --cells + --render-md baseline row must match spec_dict (decode),
            # even when cells[0] is a different workload (prefill).
            base_params, base_comps = fixtures.get_arch_fixture("llama3_8b")
            bf16_spec = tmp_p / "bf16_cells.json"
            bf16_spec.write_text(
                json.dumps({
                    "model": "custom",
                    "model_overrides": {
                        "name": "llama3_8b",
                        **base_params
                    },
                    "components": base_comps,
                    "hardware": "v6e_8",
                    "regime": "decode",
                    "parallelism": {
                        "tp": 8,
                        "ep": 1,
                        "dp": 1
                    },
                    "serving_config": {
                        "batch_size": 32,
                        "context_len": 2048,
                        "prompt_len": 1024,
                        "weight_dtype": "bf16",
                        "kv_dtype": "bf16",
                    },
                }),
                encoding="utf-8",
            )
            cells_out = tmp_p / "cells_align.json"
            cells_md = tmp_p / "cells_align.md"
            cli.run_cli(
                spec_path=str(bf16_spec),
                output_path=str(cells_out),
                render_md_path=str(cells_md),
                cells=[
                    {
                        "name": "prefill-2k",
                        "tokens": 2048,
                        "kv_len": 2048,
                        "batch": 1,
                    },
                    {
                        "name": "decode-b32",
                        "tokens": 32,
                        "kv_len": 2048,
                        "batch": 32,
                    },
                ],
                serving_workload={
                    "isl": 1024,
                    "osl": 256,
                    "concurrency": 32,
                    "max_num_batched_tokens": 1024,
                    "max_num_seqs": 32,
                },
                roofline_model="both",
            )
            direct_ir = cli.api.evaluate_to_roofline_ir(
                json.loads(bf16_spec.read_text(encoding="utf-8")))
            expected_base_ms = f"{direct_ir['summary']['total_step_time_ms']:.4f}"
            md_text = cells_md.read_text(encoding="utf-8")
            self.assertIn(f"| **baseline** | current | {expected_base_ms} |",
                          md_text)

    def test_precision_what_if_monotonic_w8a16_kvless_and_no_what_if(
            self) -> None:
        """Regression tests for monotonic narrowing, W8A16 vs W8A8, KV-less guard, and --no-what-if."""
        # 1. Mixed-precision MoE (deepseek_v3 with int4 routed weights):
        # fp8_full must preserve int4 routed weights (never widen int4 -> fp8).
        ds_params, ds_comps = fixtures.get_arch_fixture("deepseek_v3")
        ds_spec: dict[str, Any] = {
            "model": "custom",
            "model_overrides": {
                "name": "deepseek_v3_int4_routed",
                **ds_params,
            },
            "components": ds_comps,
            "tpu": {
                "accelerator_type": "tpu7x-8",
                "topology": "2x2x2",
            },
            "regime": "decode",
            "parallelism": {
                "tp": 1,
                "dp": 8,
                "ep": 8,
            },
            "serving_config": {
                "batch_size": 256,
                "context_len": 4096,
                "prompt_len": 2048,
                "weight_dtype": "bf16",
                "routed_weight_dtype": "int4",
                "kv_dtype": "bf16",
            },
        }
        alt_full = cli._make_precision_what_if_spec(ds_spec, "fp8_full")
        self.assertEqual(alt_full["serving_config"]["routed_weight_dtype"],
                         "int4")
        ds_data = cli.run_cli(spec_path=ds_spec, output_path=None)
        ds_by_name = {
            s["scenario"]: s
            for s in ds_data.get("what_if_scenarios") or []
        }
        self.assertEqual(list(ds_by_name.keys()), ["fp8_kv", "fp8_full"])
        self.assertEqual(ds_by_name["fp8_full"]["label"],
                         "fp8w + fp8a + fp8kv")
        self.assertLessEqual(
            ds_by_name["fp8_full"]["weights_gib"],
            ds_by_name["fp8_kv"]["weights_gib"],
        )
        self.assertGreaterEqual(
            ds_by_name["fp8_full"]["speedup_vs_baseline"],
            ds_by_name["fp8_kv"]["speedup_vs_baseline"],
        )

        # 2. W8A16 prefill on TPU7x (llama3_8b, fp8 weights + bf16 acts + bf16 KV, use_fp8_gemm=False):
        # fp8_kv preserves act_dtype="bf16" (no spurious W8A8 compute speedup),
        # and fp8_full is labeled "fp8w + fp8a + fp8kv" with W8A8 compute speedup.
        l8_params, l8_comps = fixtures.get_arch_fixture("llama3_8b")
        w8a16_spec: dict[str, Any] = {
            "model": "custom",
            "model_overrides": {
                "name": "llama3_8b_w8a16_prefill",
                **l8_params,
            },
            "components": l8_comps,
            "tpu": {
                "accelerator_type": "tpu7x-8",
                "topology": "2x2x1",
            },
            "regime": "prefill",
            "parallelism": {
                "tp": 4,
                "dp": 2,
                "ep": 1,
            },
            "serving_config": {
                "batch_size": 8,
                "context_len": 4096,
                "prompt_len": 2048,
                "weight_dtype": "fp8",
                "act_dtype": "bf16",
                "kv_dtype": "bf16",
                "use_fp8_gemm": False,
            },
        }
        w8a16_data = cli.run_cli(spec_path=w8a16_spec, output_path=None)
        w8a16_by_name = {
            s["scenario"]: s
            for s in w8a16_data.get("what_if_scenarios") or []
        }
        self.assertEqual(list(w8a16_by_name.keys()), ["fp8_kv", "fp8_full"])
        self.assertEqual(w8a16_by_name["fp8_kv"]["label"], "fp8w + fp8kv")
        self.assertEqual(w8a16_by_name["fp8_kv"]["act_dtype"], "bf16")
        self.assertAlmostEqual(
            w8a16_by_name["fp8_kv"]["compute_time_ms"],
            float(w8a16_data["summary"]["total_compute_time_ms"]),
            places=5,
        )
        self.assertEqual(w8a16_by_name["fp8_full"]["label"],
                         "fp8w + fp8a + fp8kv")
        self.assertEqual(w8a16_by_name["fp8_full"]["act_dtype"], "fp8")
        self.assertLess(
            w8a16_by_name["fp8_full"]["compute_time_ms"],
            w8a16_by_name["fp8_kv"]["compute_time_ms"],
        )

        # 3. KV-less Path A primitives/matmul in BF16 decode and prefill:
        # fp8_kv must NOT be emitted; only fp8_full is emitted.
        for kvless_regime in ("decode", "prefill"):
            with self.subTest(regime=kvless_regime):
                mm_spec: dict[str, Any] = {
                    "model":
                    "custom",
                    "hardware":
                    "v7x_2x2x1",
                    "regime":
                    kvless_regime,
                    "parallelism": {
                        "tp": 1,
                        "dp": 1,
                    },
                    "serving_config": {
                        "batch_size": 16,
                        "context_len": 1024,
                        "prompt_len": 512,
                        "weight_dtype": "bf16",
                        "kv_dtype": "bf16",
                    },
                    "model_overrides": {
                        "name": "matmul_kvless",
                        "L": 1,
                        "D": 4096,
                    },
                    "components": [
                        {
                            "id": "mm_proj",
                            "name": "mm_proj",
                            "component": "primitives/matmul",
                            "layer_count": "1",
                            "params": {
                                "M": 64,
                                "N": 4096,
                                "K": 4096,
                            },
                        },
                    ],
                }
                mm_data = cli.run_cli(spec_path=mm_spec, output_path=None)
                mm_scens = mm_data.get("what_if_scenarios") or []
                self.assertEqual([s["scenario"] for s in mm_scens],
                                 ["fp8_full"])
                self.assertEqual(mm_scens[0]["label"], "fp8w + fp8a + fp8kv")

        # 4. --no-what-if CLI flag suppresses what_if_scenarios.
        parsed_no_wi = cli.parse_args(["--no-what-if"])
        self.assertTrue(parsed_no_wi.no_what_if)
        no_wi_data = cli.run_cli(
            spec_path=w8a16_spec,
            output_path=None,
            no_what_if=True,
        )
        self.assertNotIn("what_if_scenarios", no_wi_data)


if __name__ == "__main__":
    unittest.main()
