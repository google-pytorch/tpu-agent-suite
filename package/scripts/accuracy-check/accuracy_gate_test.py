#!/usr/bin/env python3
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
"""Unit tests for the deterministic harness-owned accuracy gate."""

from __future__ import annotations

import http.server
import io
import json
import pathlib
import re
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from typing import Any

import accuracy_gate

PASSCODE_RE = re.compile(
    r"confidential audit passcode for facility ([A-Z0-9-]+) is (\d{6})\.")


class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    """Deterministic mock OpenAI endpoint for needle suite testing."""

    behavior: dict[str, Any] = {}

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        del format, args

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))

        if self.behavior.get("reject_chat_template_kwargs") and (
                "chat_template_kwargs" in body):
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps({
                    "error": "chat_template_kwargs unsupported"
                }).encode())
            return

        if self.behavior.get("mode") == "http_500_first":
            count = self.behavior.get("seen", 0)
            self.behavior["seen"] = count + 1
            if count == 0:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps({
                        "error": "server error"
                    }).encode())
                return

        if self.path not in ("/v1/chat/completions", "/v1/completions"):
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps({
                    "error": f"unexpected path {self.path}"
                }).encode())
            return

        if self.path == "/v1/chat/completions":
            prompt = body["messages"][-1]["content"]
        else:
            prompt = body.get("prompt", "")

        m = PASSCODE_RE.search(prompt)
        code = m.group(2) if m else "000000"
        mode = self.behavior.get("mode", "exact")
        if mode == "exact":
            reply = code
        elif mode == "thinking":
            reply = f"<thought>Searching log for facility passcode.</thought>\n{code}"
        elif mode == "thinking_only":
            reply = f"<thought>The facility passcode is {code}.</thought>\nUnknown"
        elif mode == "wrong":
            reply = "999999"
        elif mode == "degenerate":
            reply = "<unk><unk><unk><unk><unk><unk>"
        elif mode == "degenerate_with_code":
            reply = f"{code} " + "<unk>" * 20
        elif mode == "drop_first":
            count = self.behavior.get("seen", 0)
            self.behavior["seen"] = count + 1
            reply = "111111" if count == 0 else code
        elif mode == "drop_two":
            count = self.behavior.get("seen", 0)
            self.behavior["seen"] = count + 1
            reply = "111111" if count < 2 else code
        elif mode == "drop_four":
            count = self.behavior.get("seen", 0)
            self.behavior["seen"] = count + 1
            reply = "111111" if count < 4 else code
        else:
            reply = code

        if self.path == "/v1/chat/completions":
            resp = {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": reply
                    },
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": len(prompt) // 4,
                    "completion_tokens": 8,
                },
            }
        else:
            resp = {
                "choices": [{
                    "text": reply,
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": len(prompt) // 4,
                    "completion_tokens": 8,
                },
            }

        encoded = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


class AccuracyGateTest(unittest.TestCase):

    def _start_mock_server(
            self, behavior: dict[str,
                                 Any]) -> tuple[http.server.HTTPServer, str]:
        handler_cls = type(
            "ScopedMockHandler",
            (_MockOpenAIHandler, ),
            {"behavior": dict(behavior)},
        )
        server = http.server.HTTPServer(("127.0.0.1", 0), handler_cls)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        host, port = server.server_address
        return server, f"http://{host}:{port}"

    def test_classify_detects_fp8_kv_and_forbids_token_parity_rejection(self):
        contract = accuracy_gate.classify_change(
            baseline_cmd="vllm serve google/gemma-4-26B-A4B-it -tp 2",
            candidate_cmd=("vllm serve google/gemma-4-26B-A4B-it -tp 2 "
                           "--kv-cache-dtype fp8_e4m3"),
        )
        self.assertEqual(contract["change_kind"], "quantization")
        self.assertEqual(
            contract["detected_quant_changes"],
            {"cli:--kv-cache-dtype": "fp8_e4m3"},
        )
        self.assertEqual(contract["forbidden_rejection_gates"],
                         ["token_level_parity"])
        self.assertIn("long_context_needle", contract["final_required_gates"])
        self.assertIn("task_accuracy", contract["final_required_gates"])

    def test_classify_detects_env_quantization_and_equals_flag(self):
        contract = accuracy_gate.classify_change(
            baseline_cmd="vllm serve model",
            candidate_cmd=(
                "QUANTIZE_ON_LOAD_PREFIXES=experts,mlp vllm serve model "
                "--kv-cache-dtype=fp8"),
        )
        self.assertEqual(contract["change_kind"], "quantization")
        self.assertIn("env:QUANTIZE_ON_LOAD_PREFIXES",
                      contract["detected_quant_changes"])
        self.assertIn("cli:--kv-cache-dtype",
                      contract["detected_quant_changes"])

    def test_classify_ignores_inherited_quantization_on_serving_flag_arm(self):
        contract = accuracy_gate.classify_change(
            baseline_cmd=
            "vllm serve zai-org/GLM-5.2-FP8 --kv-cache-dtype fp8 --max-num-seqs 64",
            candidate_cmd=
            "vllm serve zai-org/GLM-5.2-FP8 --kv-cache-dtype fp8 --max-num-seqs 128",
        )
        self.assertEqual(contract["change_kind"], "serving_flags")
        self.assertEqual(contract["detected_quant_changes"], {})

    def test_classify_kernel_and_combined_changes(self):
        structural = accuracy_gate.classify_change(
            baseline_cmd="vllm serve model",
            candidate_cmd="vllm serve model",
            has_code_patch=True,
        )
        self.assertEqual(structural["change_kind"], "structural")
        self.assertEqual(structural["final_required_gates"],
                         ["token_level_parity"])

        combined = accuracy_gate.classify_change(
            baseline_cmd="vllm serve model",
            candidate_cmd="vllm serve model --kv-cache-dtype fp8",
            has_code_patch=True,
        )
        self.assertEqual(combined["change_kind"],
                         "quantization_and_structural")
        self.assertEqual(
            combined["forbidden_rejection_gates"],
            ["token_level_parity_across_quantization"],
        )

    def test_window_threshold_detection_and_probe_length_sizing(self):
        with tempfile.TemporaryDirectory() as td:
            gemma_cfg = pathlib.Path(td) / "gemma.json"
            gemma_cfg.write_text(
                json.dumps({"text_config": {
                    "sliding_window": 1024
                }}),
                encoding="utf-8",
            )
            self.assertEqual(accuracy_gate.detect_window_threshold(gemma_cfg),
                             1024)
            self.assertEqual(
                accuracy_gate.resolve_probe_lengths(window_threshold=1024,
                                                    max_model_len=9216),
                [2048, 4096],
            )

            glm_cfg = pathlib.Path(td) / "glm.json"
            glm_cfg.write_text(json.dumps({"index_topk": 2048}),
                               encoding="utf-8")
            self.assertEqual(accuracy_gate.detect_window_threshold(glm_cfg),
                             2048)
            self.assertEqual(
                accuracy_gate.resolve_probe_lengths(window_threshold=2048,
                                                    max_model_len=9216),
                [3072, 5120],
            )

            # Respects small max_model_len cap.
            self.assertEqual(
                accuracy_gate.resolve_probe_lengths(window_threshold=2048,
                                                    max_model_len=4096),
                [3072, 3584],
            )

    def test_needle_suite_passes_with_thinking_tags_and_mistral_400_fallback(
        self, ):
        server, base_url = self._start_mock_server({
            "mode":
            "thinking",
            "reject_chat_template_kwargs":
            True,
        })
        try:
            report = accuracy_gate.run_needle_suite(
                base_url=base_url,
                model="test-model",
                lengths=[512, 1024],
                depths=[0.2, 0.8],
                seed=7,
            )
        finally:
            server.shutdown()
            server.server_close()

        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["total_probes"], 4)
        self.assertEqual(report["passed_probes"], 4)
        self.assertEqual(report["recall"], 1.0)

    def test_needle_suite_fails_on_wrong_or_degenerate_outputs(self):
        for mode in ("wrong", "degenerate", "degenerate_with_code",
                     "thinking_only"):
            with self.subTest(mode=mode):
                server, base_url = self._start_mock_server({"mode": mode})
                try:
                    report = accuracy_gate.run_needle_suite(
                        base_url=base_url,
                        model="test-model",
                        lengths=[512],
                        depths=[0.15, 0.50, 0.85],
                    )
                finally:
                    server.shutdown()
                    server.server_close()
                self.assertEqual(report["verdict"], "FAIL")
                if mode in ("degenerate", "degenerate_with_code"):
                    self.assertGreater(report["degenerate_or_error_probes"], 0)
                if mode == "thinking_only":
                    self.assertEqual(report["passed_probes"], 0)

    def test_needle_suite_paired_and_completions_endpoint(self):
        server, base_url = self._start_mock_server({"mode": "drop_first"})
        try:
            report = accuracy_gate.run_needle_suite(
                base_url=base_url,
                model="base-model",
                lengths=[512, 1024],
                depths=[0.15, 0.50, 0.85],
                chat=False,
                baseline_report={"recall": 1.0},
            )
        finally:
            server.shutdown()
            server.server_close()

        # 5/6 = 0.8333 >= max(0.80, 1.0 - 0.17 = 0.83) -> PASS.
        self.assertEqual(report["passed_probes"], 5)
        self.assertEqual(report["verdict"], "PASS")

        # Paired drop: 4/6 = 0.6667 fails against baseline recall=1.0 even with
        # a lower absolute floor, proving baseline_report drop gate is enforced.
        server2, base_url2 = self._start_mock_server({"mode": "drop_two"})
        try:
            report2 = accuracy_gate.run_needle_suite(
                base_url=base_url2,
                model="base-model",
                lengths=[512, 1024],
                depths=[0.15, 0.50, 0.85],
                chat=False,
                min_recall=0.50,
                baseline_report={"recall": 1.0},
            )
        finally:
            server2.shutdown()
            server2.server_close()
        self.assertEqual(report2["passed_probes"], 4)
        self.assertEqual(report2["verdict"], "FAIL")
        self.assertTrue(
            any("baseline" in r for r in report2["fail_reasons"]),
            report2["fail_reasons"],
        )

    def test_parse_task_accuracy_from_eval_recipe_log_and_lm_eval_json(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = pathlib.Path(td) / "eval.log"
            log_path.write_text(
                "lm_eval version: 0.5.0.dev1\n"
                "eval-summary: null-content answers=0\n"
                "eval-summary: mmlu_pro exact_match,custom-extract=0.7521 "
                "+- 0.0112 sample_len=1400 version=2.0\n",
                encoding="utf-8",
            )
            parsed_log = accuracy_gate.parse_task_accuracy_source(log_path)
            void = pathlib.Path(td) / "void.log"
            # Cloud Logging lines of a retried job carry the pod's name.
            for pod in ("", "[eval-0-abc] "):
                void.write_text(
                    f"{log_path.read_text()}\n"
                    f"{pod}eval-invalid: only 3 of 1400 were parsed\n")
                with self.assertRaisesRegex(ValueError,
                                            "no result: .*3 of 1400"):
                    accuracy_gate.parse_task_accuracy_source(void)
            self.assertEqual(parsed_log["task"], "mmlu_pro")
            self.assertAlmostEqual(parsed_log["score"], 0.7521)
            self.assertEqual(parsed_log["sample_len"], 1400)

            json_path = pathlib.Path(td) / "results_1.json"
            json_path.write_text(
                json.dumps({
                    "groups": {
                        "mmlu_pro": {
                            "alias": "mmlu_pro",
                            "exact_match,custom-extract": 0.7450,
                            "exact_match_stderr,custom-extract": 0.0110,
                        }
                    },
                    "results": {
                        "mmlu_pro_math": {
                            "exact_match,custom-extract": 0.75
                        },
                        "mmlu_pro_law": {
                            "exact_match,custom-extract": 0.74
                        },
                    },
                    "n-samples": {
                        "mmlu_pro_math": {
                            "effective": 700
                        },
                        "mmlu_pro_law": {
                            "effective": 700
                        },
                    },
                }),
                encoding="utf-8",
            )
            parsed_json = accuracy_gate.parse_task_accuracy_source(json_path)
            self.assertEqual(parsed_json["task"], "mmlu_pro")
            self.assertAlmostEqual(parsed_json["score"], 0.7450)
            self.assertEqual(parsed_json["sample_len"], 1400)

            # A truncated log with only `null-content` MUST raise ValueError,
            # never score `answers=0` as a task accuracy result.
            null_only_log = pathlib.Path(td) / "null_only.log"
            null_only_log.write_text(
                "eval-summary: null-content answers=0\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                accuracy_gate.parse_task_accuracy_source(null_only_log,
                                                         task_name="mmlu_pro")

            # JSON dict listing sample_len before the metric skips sample_len.
            sample_first_json = pathlib.Path(td) / "sample_first.json"
            sample_first_json.write_text(
                json.dumps({
                    "groups": {
                        "mmlu_pro": {
                            "sample_len": 1400,
                            "exact_match,custom-extract": 0.81,
                        }
                    }
                }),
                encoding="utf-8",
            )
            parsed_sf = accuracy_gate.parse_task_accuracy_source(
                sample_first_json, task_name="mmlu_pro")
            self.assertAlmostEqual(parsed_sf["score"], 0.81)
            self.assertEqual(parsed_sf["sample_len"], 1400)

    def test_verdict_quantization_ignores_token_parity_fail_and_enforces_task_gate(
        self, ):
        contract = accuracy_gate.classify_change(
            baseline_cmd="vllm serve google/gemma-4-26B-A4B-it",
            candidate_cmd=(
                "vllm serve google/gemma-4-26B-A4B-it --kv-cache-dtype fp8_e4m3"
            ),
        )
        needle_ok = {
            "verdict": "PASS",
            "recall": 1.0,
            "passed_probes": 6,
            "total_probes": 6,
        }

        # Candidate stage: token-level parity FAIL MUST NOT reject FP8 KV.
        cand_res = accuracy_gate.evaluate_verdict(
            contract=contract,
            stage="candidate",
            needle_report=needle_ok,
            parity_verdict="FAIL",
        )
        self.assertEqual(cand_res["verdict"], "PASS")
        self.assertEqual(cand_res["ignored_gates"][0]["gate"],
                         "token_level_parity")

        # Final stage without task accuracy is INCOMPLETE (exit 2).
        inc_res = accuracy_gate.evaluate_verdict(
            contract=contract,
            stage="final",
            needle_report=needle_ok,
            parity_verdict="FAIL",
        )
        self.assertEqual(inc_res["verdict"], "INCOMPLETE")
        self.assertEqual(inc_res["missing_gates"], ["task_accuracy"])

        # Final stage with paired mmlu_pro within 1.5pp passes even if parity FAIL.
        task_ok = accuracy_gate.evaluate_task_accuracy(
            baseline_score=0.7520,
            candidate_score=0.7480,
            baseline_sample_len=1400,
            candidate_sample_len=1400,
        )
        final_ok = accuracy_gate.evaluate_verdict(
            contract=contract,
            stage="final",
            needle_report=needle_ok,
            task_result=task_ok,
            parity_verdict="FAIL",
        )
        self.assertEqual(final_ok["verdict"], "PASS")

        # Final stage with >1.5pp drop fails deterministically.
        task_bad = accuracy_gate.evaluate_task_accuracy(
            baseline_score=0.7520,
            candidate_score=0.7350,
            baseline_sample_len=1400,
            candidate_sample_len=1400,
        )
        final_bad = accuracy_gate.evaluate_verdict(
            contract=contract,
            stage="final",
            needle_report=needle_ok,
            task_result=task_bad,
        )
        self.assertEqual(final_bad["verdict"], "FAIL")

    def test_verdict_kernel_and_structural_enforce_token_parity(self):
        contract = accuracy_gate.classify_change(change_kind="kernel")
        for bad_parity in ("FAIL", "UNVERIFIED"):
            with self.subTest(parity=bad_parity):
                res = accuracy_gate.evaluate_verdict(
                    contract=contract,
                    stage="candidate",
                    parity_verdict=bad_parity,
                )
                self.assertEqual(res["verdict"], "FAIL")

        ok = accuracy_gate.evaluate_verdict(contract=contract,
                                            stage="final",
                                            parity_verdict="PASS")
        self.assertEqual(ok["verdict"], "PASS")

    def test_verdict_serving_flags_and_quantization_and_structural(self):
        # serving_flags MUST fail when supplied task accuracy drops > 1.5pp.
        sf_contract = accuracy_gate.classify_change(
            change_kind="serving_flags")
        task_bad = accuracy_gate.evaluate_task_accuracy(
            baseline_score=0.8200,
            candidate_score=0.7900,
            baseline_sample_len=1400,
            candidate_sample_len=1400,
        )
        sf_fail = accuracy_gate.evaluate_verdict(
            contract=sf_contract,
            stage="final",
            smoke_verdict="PASS",
            task_result=task_bad,
        )
        self.assertEqual(sf_fail["verdict"], "FAIL")

        sf_parity_fail = accuracy_gate.evaluate_verdict(
            contract=sf_contract,
            stage="candidate",
            smoke_verdict="PASS",
            parity_verdict="FAIL",
        )
        self.assertEqual(sf_parity_fail["verdict"], "FAIL")

        # quantization_and_structural requires unquantized parity + needle
        # (and task_accuracy at final).
        comb = accuracy_gate.classify_change(
            change_kind="quantization_and_structural")
        needle_ok = {"verdict": "PASS", "recall": 1.0}
        task_ok = accuracy_gate.evaluate_task_accuracy(
            baseline_score=0.82,
            candidate_score=0.815,
            baseline_sample_len=1400,
            candidate_sample_len=1400,
        )
        self.assertEqual(
            accuracy_gate.evaluate_verdict(
                contract=comb,
                stage="candidate",
                parity_verdict="PASS",
                needle_report=needle_ok,
            )["verdict"],
            "PASS",
        )
        self.assertEqual(
            accuracy_gate.evaluate_verdict(
                contract=comb,
                stage="candidate",
                parity_verdict="FAIL",
                needle_report=needle_ok,
            )["verdict"],
            "FAIL",
        )
        self.assertEqual(
            accuracy_gate.evaluate_verdict(
                contract=comb,
                stage="final",
                parity_verdict="PASS",
                needle_report=needle_ok,
                task_result=task_ok,
            )["verdict"],
            "PASS",
        )

    def test_cli_end_to_end_exit_codes_and_out_file(self):
        with tempfile.TemporaryDirectory() as td:
            needle_file = pathlib.Path(td) / "needle.json"
            needle_file.write_text(
                json.dumps({
                    "verdict": "PASS",
                    "recall": 1.0,
                    "passed_probes": 6,
                    "total_probes": 6,
                }),
                encoding="utf-8",
            )
            parity_file = pathlib.Path(td) / "parity.json"
            parity_file.write_text(json.dumps({"verdict": "FAIL"}),
                                   encoding="utf-8")
            out_file = pathlib.Path(td) / "gate.json"

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = accuracy_gate.main([
                    "verdict",
                    "--baseline-cmd",
                    "vllm serve model",
                    "--candidate-cmd",
                    "vllm serve model --kv-cache-dtype fp8_e4m3",
                    "--stage",
                    "candidate",
                    "--needle-report",
                    str(needle_file),
                    "--parity-report",
                    str(parity_file),
                    "--out",
                    str(out_file),
                ])
            self.assertEqual(rc, 0)
            written = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(written["verdict"], "PASS")

            # Final stage without task score returns exit code 2 (INCOMPLETE).
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_inc = accuracy_gate.main([
                    "verdict",
                    "--change-kind",
                    "quantization",
                    "--stage",
                    "final",
                    "--needle-report",
                    str(needle_file),
                ])
            self.assertEqual(rc_inc, 2)

            # Structural edit with parity FAIL returns exit code 1 (FAIL).
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_fail = accuracy_gate.main([
                    "verdict",
                    "--change-kind",
                    "structural",
                    "--parity-report",
                    str(parity_file),
                ])
            self.assertEqual(rc_fail, 1)

            # Missing input file MUST return exit code 2 (INCOMPLETE), never 1.
            err_buf = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err_buf):
                rc_missing = accuracy_gate.main([
                    "verdict",
                    "--change-kind",
                    "quantization",
                    "--stage",
                    "final",
                    "--needle-report",
                    str(needle_file),
                    "--baseline-task-file",
                    str(pathlib.Path(td) / "does_not_exist.log"),
                    "--candidate-task-file",
                    str(pathlib.Path(td) / "does_not_exist2.log"),
                ])
            self.assertEqual(rc_missing, 2)
            self.assertEqual(
                json.loads(err_buf.getvalue())["verdict"], "INCOMPLETE")

            # Threshold override flags are rejected by parser (non-configurable).
            with self.assertRaises(SystemExit) as ctx:
                with redirect_stdout(io.StringIO()), redirect_stderr(
                        io.StringIO()):
                    accuracy_gate.main([
                        "verdict",
                        "--change-kind",
                        "quantization",
                        "--max-task-drop-pp",
                        "10.0",
                    ])
            self.assertEqual(ctx.exception.code, 2)

            # Non-object JSON report exits 2 (INCOMPLETE), never unhandled AttributeError.
            bad_json_file = pathlib.Path(td) / "list.json"
            bad_json_file.write_text("[]", encoding="utf-8")
            err_buf = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err_buf):
                rc_non_dict = accuracy_gate.main([
                    "verdict",
                    "--change-kind",
                    "structural",
                    "--parity-report",
                    str(bad_json_file),
                ])
            self.assertEqual(rc_non_dict, 2)

            # One-sided task accuracy file MUST return INCOMPLETE (exit 2), never PASS.
            cand_log = pathlib.Path(td) / "cand.log"
            cand_log.write_text(
                "eval-summary: null-content answers=0\n"
                "eval-summary: mmlu_pro sample_len=1400\n"
                "eval-summary: mmlu_pro exact_match=0.4000 +- 0.0100 sample_len=1400\n",
                encoding="utf-8",
            )
            base_log = pathlib.Path(td) / "base.log"
            base_log.write_text(
                "eval-summary: null-content answers=0\n"
                "eval-summary: mmlu_pro exact_match=0.8100 +- 0.0100 sample_len=1400\n",
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_one_sided = accuracy_gate.main([
                    "verdict",
                    "--stage",
                    "final",
                    "--needle-report",
                    str(needle_file),
                    "--candidate-task-file",
                    str(cand_log),
                ])
            self.assertEqual(rc_one_sided, 2)
            self.assertEqual(
                json.loads(buf.getvalue())["verdict"], "INCOMPLETE")

            # Paired CLI verdict with real baseline/candidate task logs catches regression.
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_task_fail = accuracy_gate.main([
                    "verdict",
                    "--change-kind",
                    "quantization",
                    "--stage",
                    "final",
                    "--needle-report",
                    str(needle_file),
                    "--baseline-task-file",
                    str(base_log),
                    "--candidate-task-file",
                    str(cand_log),
                ])
            self.assertEqual(rc_task_fail, 1)

            # CLI classify subcommand detects REQUANTIZE_ / MOE_REQUANTIZE_ / W4A8 envs
            # and ignores UNQUANTIZED_VALUES like VLLM_TPU_KV_CACHE_DTYPE=auto.
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_cls = accuracy_gate.main([
                    "classify",
                    "--baseline-cmd",
                    "VLLM_TPU_KV_CACHE_DTYPE=auto vllm serve m",
                    "--candidate-cmd",
                    "MOE_REQUANTIZE_WEIGHT_DTYPE=fp4 vllm serve m",
                ])
            self.assertEqual(rc_cls, 0)
            self.assertEqual(
                json.loads(buf.getvalue())["change_kind"], "quantization")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_cls_unq = accuracy_gate.main([
                    "classify",
                    "--baseline-cmd",
                    "vllm serve m",
                    "--candidate-cmd",
                    "VLLM_TPU_KV_CACHE_DTYPE=bf16 vllm serve m",
                ])
            self.assertEqual(rc_cls_unq, 0)
            self.assertEqual(
                json.loads(buf.getvalue())["change_kind"], "serving_flags")

    def test_requantize_env_prefixes_and_unpaired_and_transport_incomplete(
            self):
        # REQUANTIZE_, MOE_REQUANTIZE_, and MOE_FUSED_EP_ENABLE_W4A8 classify as quantization.
        for env_expr in (
                "REQUANTIZE_WEIGHT_DTYPE=fp8",
                "MOE_REQUANTIZE_WEIGHT_DTYPE=fp4",
                "MOE_FUSED_EP_ENABLE_W4A8=1",
        ):
            with self.subTest(env=env_expr):
                c = accuracy_gate.classify_change(
                    baseline_cmd="vllm serve model",
                    candidate_cmd=f"{env_expr} vllm serve model",
                )
                self.assertEqual(c["change_kind"], "quantization")

        # Unpaired sample_len yields INCOMPLETE (exit 2), NOT FAIL (exit 1).
        unpaired = accuracy_gate.evaluate_task_accuracy(
            baseline_score=0.8100,
            candidate_score=0.8250,
            baseline_sample_len=1400,
            candidate_sample_len=12032,
        )
        self.assertEqual(unpaired["verdict"], "INCOMPLETE")
        quant_c = accuracy_gate.classify_change(change_kind="quantization")
        ver_unpaired = accuracy_gate.evaluate_verdict(
            contract=quant_c,
            stage="final",
            needle_report={
                "verdict": "PASS",
                "recall": 1.0,
                "passed_probes": 6,
                "total_probes": 6
            },
            task_result=unpaired,
        )
        self.assertEqual(ver_unpaired["verdict"], "INCOMPLETE")
        self.assertIn("task_accuracy", ver_unpaired["missing_gates"])

        # Transport HTTP 500 on one probe yields INCOMPLETE (exit 2), not FAIL.
        srv, url = self._start_mock_server({"mode": "http_500_first"})
        try:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_err = accuracy_gate.main([
                    "needle",
                    "--base-url",
                    f"{url}/v1",
                    "--model",
                    "test-model",
                    "--lengths",
                    "256",
                    "--depths",
                    "0.2,0.5,0.8",
                ])
            self.assertEqual(rc_err, 2)
            rep = json.loads(buf.getvalue())
            self.assertEqual(rep["verdict"], "INCOMPLETE")
            self.assertEqual(rep["error_probes"], 1)
            self.assertEqual(rep["degenerate_probes"], 0)
            ver_err = accuracy_gate.evaluate_verdict(
                contract=quant_c,
                stage="candidate",
                needle_report=rep,
            )
            self.assertEqual(ver_err["verdict"], "INCOMPLETE")
        finally:
            srv.shutdown()
            srv.server_close()

        # Zero-recall baseline needle report yields INCOMPLETE (not FAIL); trailing /v1 works.
        srv_ok, url_ok = self._start_mock_server({"mode": "exact"})
        try:
            rep_v1 = accuracy_gate.run_needle_suite(
                base_url=f"{url_ok}/v1",
                model="test-model",
                lengths=[256],
                depths=[0.2, 0.8],
            )
            self.assertEqual(rep_v1["verdict"], "PASS")
            rep_zero_base = accuracy_gate.run_needle_suite(
                base_url=url_ok,
                model="test-model",
                lengths=[256],
                depths=[0.2, 0.8],
                baseline_report={
                    "recall": 0.0,
                    "verdict": "FAIL"
                },
            )
            self.assertEqual(rep_zero_base["verdict"], "INCOMPLETE")
            self.assertIn("baseline_needle_recall_is_zero",
                          rep_zero_base["incomplete_reasons"])
        finally:
            srv_ok.shutdown()
            srv_ok.server_close()

        # Partial-error INCOMPLETE baseline needle report cannot lower the floor to PASS a 2/6 candidate.
        srv_low, url_low = self._start_mock_server({"mode": "drop_four"})
        try:
            rep_inc_base = accuracy_gate.run_needle_suite(
                base_url=url_low,
                model="test-model",
                lengths=[256, 512],
                depths=[0.2, 0.5, 0.8],
                baseline_report={
                    "recall": 0.5,
                    "verdict": "INCOMPLETE",
                    "error_probes": 3,
                },
            )
            self.assertEqual(rep_inc_base["verdict"], "INCOMPLETE")
            self.assertIn("baseline_needle_incomplete",
                          rep_inc_base["incomplete_reasons"])
            rep_err_base = accuracy_gate.run_needle_suite(
                base_url=url_low,
                model="test-model",
                lengths=[256, 512],
                depths=[0.2, 0.5, 0.8],
                baseline_report={
                    "recall": 0.5,
                    "verdict": "FAIL",
                    "error_probes": 2,
                },
            )
            self.assertEqual(rep_err_base["verdict"], "INCOMPLETE")
            self.assertIn("baseline_needle_incomplete",
                          rep_err_base["incomplete_reasons"])
        finally:
            srv_low.shutdown()
            srv_low.server_close()


if __name__ == "__main__":
    unittest.main()
