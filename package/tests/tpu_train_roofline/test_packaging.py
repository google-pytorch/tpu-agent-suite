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
"""Packaging and translation tests for `tpu-train-roofline`."""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from typing import Any

from framework import compiler
from framework.builder import package_loader
from package.tests.tpu_train_roofline import (REPO_ROOT, ROOFLINE_SCRIPTS_DIR,
                                              RooflineImportGuard, fixtures)

Path = pathlib.Path
_PACKAGE_DIR = REPO_ROOT / "package"

_IMPORT_GUARD = RooflineImportGuard()
cli_mod: Any = None


def setUpModule() -> None:
    global cli_mod
    (cli_mod, ) = _IMPORT_GUARD.enter("cli")


def tearDownModule() -> None:
    _IMPORT_GUARD.exit()


def _run_cli_in_process(argv: list[str]) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cli_mod.main(argv)
    return buf.getvalue()


class TpuRooflinePackagingTest(unittest.TestCase):

    def test_manifests_verify_lint_translate_and_execute(self) -> None:
        # Verify `tpu-train-roofline` is declared as a skill in package.train.json
        # and isolated from package.release.json.
        train_manifest = package_loader.load_package(
            _PACKAGE_DIR, manifest="package.train.json")
        self.assertIn(
            "tpu-train-roofline",
            {
                s["name"]
                for s in train_manifest.get("skills", [])
                if isinstance(s, dict)
            },
        )
        release_manifest = package_loader.load_package(
            _PACKAGE_DIR, manifest="package.release.json")
        self.assertNotIn(
            "tpu-train-roofline",
            {
                s["name"]
                for s in release_manifest.get("skills", [])
                if isinstance(s, dict)
            },
        )

        # Fast in-process smoke checks for all discovery/schema/selftest CLI flags.
        self.assertTrue((ROOFLINE_SCRIPTS_DIR / "cli.py").is_file())
        for args_check, expected_substr in (
            (["--selftest"], "OK"),
            (["--list-presets"], '"v7x_64"'),
            (["--inspect-preset", "v6e_8"], '"tpu_v6e"'),
            (["--list-components"], '"attention/dsa_indexer"'),
            (["--inspect-component", "attention/mla"], '"attention/mla"'),
            (["--show-call-spec-schema"], '"RooflineCallSpec"'),
            (["--show-output-schema"], '"hbm_budget"'),
        ):
            with self.subTest(cli_flag=args_check[0]):
                stdout = _run_cli_in_process(args_check)
                self.assertIn(expected_substr, stdout)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dist_train = tmp_path / "dist-train"
            rc = compiler.main([
                "translate",
                str(_PACKAGE_DIR),
                "--manifest",
                "package.train.json",
                "--no-overlays",
                "--harness",
                "claude-code",
                "--output",
                str(dist_train),
            ])
            self.assertEqual(0, rc)
            self.assertTrue((dist_train / "scripts" / "tpu-train-roofline" /
                             "cli.py").is_file())
            for hw_name in (
                    "tpu_v7x.json",
                    "tpu_v6e.json",
                    "tpu_v5p.json",
                    "tpu_v5e.json",
            ):
                self.assertTrue(
                    (dist_train / "scripts" / "tpu-train-roofline" /
                     "hardware" / hw_name).is_file())
            req_text = (dist_train /
                        "requirements-client.txt").read_text(encoding="utf-8")
            self.assertIn("jsonschema", req_text)

            # Single end-to-end translated-dist subprocess smoke execution.
            dist_cli = dist_train / "scripts" / "tpu-train-roofline" / "cli.py"
            work_dir = tmp_path / "work"
            work_dir.mkdir()
            spec_file = work_dir / "roofline_call_spec.json"
            out_json = work_dir / "roofline_data.json"
            out_md = work_dir / "roofline_report.md"
            out_res = work_dir / "roofline_result.json"
            base_params, base_comps = fixtures.get_arch_fixture("llama3_8b")
            spec_file.write_text(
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
                        "context_len": 2048,
                        "prompt_len": 1024,
                    },
                }),
                encoding="utf-8",
            )
            eval_proc = subprocess.run(
                [
                    sys.executable,
                    str(dist_cli),
                    "--spec",
                    str(spec_file),
                    "--output",
                    str(out_json),
                    "--render-md",
                    str(out_md),
                    "--emit-result-json",
                    str(out_res),
                ],
                cwd=str(work_dir),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                0,
                eval_proc.returncode,
                f"dist cli.py failed: {eval_proc.stderr}",
            )
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())
            self.assertTrue(out_res.is_file())
            ir_data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual("analytic_roofline",
                             ir_data["metadata"]["roofline_engine"])
            self.assertGreater(ir_data["summary"]["total_step_time_ms"], 0.0)
            self.assertTrue(ir_data.get("rows"))
            res_payload = json.loads(out_res.read_text(encoding="utf-8"))
            self.assertEqual("modeled", res_payload["status"])


if __name__ == "__main__":
    unittest.main()
