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
"""analyze.py -> propose.py through their command lines, judge.py, and knob_probe.py."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(os.path.dirname(_ROOT), "common"))

import analyze  # noqa: E402  # pylint: disable=wrong-import-position
import knob_probe  # noqa: E402  # pylint: disable=wrong-import-position
import propose  # noqa: E402  # pylint: disable=wrong-import-position

_DATA = os.path.join(_ROOT, "testdata")
_CONFIGS = os.path.join(os.path.dirname(_ROOT), "common", "testdata",
                        "oss_configs")


def _qwen38_sol_sweep() -> dict[str, object]:
    return {
        "hardware": {
            "devices": 8
        },
        "workload": {
            "isl": 8192,
            "osl": 1024,
            "concurrency": 256
        },
        "ceilings": {
            "same_precision": "bf16",
            "same_precision_sol_tps": 8400.9,
        },
        "grid": [
            {
                "precision": "bf16",
                "tp": 2,
                "dp": 4,
                "ep": 1,
                "output_tok_s": 8400.9,
                "mem_gib": 47.8,
                "avail_gib": 86.4,
                "fits_hbm": True,
                "meets_slo": True,
            },
            {
                "precision": "bf16",
                "tp": 4,
                "dp": 2,
                "ep": 1,
                "output_tok_s": 5796.6,
                "mem_gib": 35.3,
                "avail_gib": 86.4,
                "fits_hbm": True,
                "meets_slo": True,
            },
        ],
    }


class CliTest(unittest.TestCase):

    def test_analyze_then_propose_writes_manifests(self):
        d = os.path.join(_DATA, "deployments", "gemma4")
        dep_path = os.path.join(d, "deployments.json")
        recipe = os.path.join(d, "launch_vllm.sh")
        with open(os.path.join(d, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        points = ",".join(meta["points"])
        with tempfile.TemporaryDirectory() as out:
            events = os.path.join(_DATA, "events",
                                  "gemma4_8k1k_prefill.parquet")
            self.assertEqual(
                analyze.main([
                    "--deployments", dep_path, "--launch-recipe", recipe,
                    "--points", points, "--events",
                    f"{events},role=prefill,point=8192:1024:128", "--out-dir",
                    out
                ]), 0)
            self.assertTrue(os.path.exists(os.path.join(out, "report.md")))
            self.assertEqual(
                propose.main([
                    "--findings",
                    os.path.join(out, "findings.json"), "--deployments",
                    dep_path, "--launch-recipe", recipe, "--points", points,
                    "--image", meta["image"], "--hf-config",
                    os.path.join(_CONFIGS, "gemma-4-31B-it.json"),
                    "--hbm-gib-per-device", "94.75", "--out",
                    os.path.join(out, "candidates.json"), "--changes-dir",
                    os.path.join(out, "changes")
                ]), 0)
            with open(os.path.join(out, "candidates.json"),
                      encoding="utf-8") as f:
                cand = json.load(f)["candidates"][0]
            with open(cand["deployments_json"], encoding="utf-8") as f:
                (dep, ) = json.load(f)["deployments"]
            with open(dep_path, encoding="utf-8") as f:
                (base, ) = json.load(f)["deployments"]
            self.assertEqual(
                (dep["tensor_parallel_size"], dep["data_parallel_size"]),
                (2, 4))
            # Everything else is the baseline's, including the flags only the
            # recipe held, now in the manifest so the launch path keeps them.
            for key in ("model_id", "engine", "port", "max_model_len",
                        "parallelism"):
                self.assertEqual(dep[key], base[key], key)
            self.assertEqual(dep["attention_backend"], "CUSTOM")
            self.assertIs(dep["no_enable_prefix_caching"], True)
            self.assertNotIn("host", dep)
            # The recipe's env is unchanged, so the manifest holds none.
            self.assertNotIn("env", dep)

    def test_serve_command_from_baseline(self):
        cmd = analyze.serve_command({
            "model_path":
            "/model",
            "tp":
            4,
            "dp":
            2,
            "env": {
                "A": "1"
            },
            "vllm_args": ["--max-num-batched-tokens", "4096"]
        })
        self.assertEqual(
            cmd, "A=1 vllm serve /model --tensor-parallel-size 4 "
            "--data-parallel-size 2 --max-num-batched-tokens 4096")

    def test_bad_events_option(self):
        with self.assertRaises(ValueError):
            analyze.parse_events("x.parquet,role=warmup")

    def test_propose_with_sol_sweep_without_findings(self):
        d = os.path.join(_DATA, "deployments", "qwen38")
        dep_path = os.path.join(d, "deployments.json")
        recipe = os.path.join(d, "launch_vllm.sh")
        with tempfile.TemporaryDirectory() as out:
            sweep_path = os.path.join(out, "sol_e2e_sweep.json")
            with open(sweep_path, "w", encoding="utf-8") as f:
                json.dump(_qwen38_sol_sweep(), f)
            rc = propose.main([
                "--sol-sweep", sweep_path, "--deployments", dep_path,
                "--launch-recipe", recipe, "--points",
                "1024:1024:32,8192:1024:256", "--image", "sha256:51a392f6",
                "--hf-config",
                os.path.join(_CONFIGS,
                             "Qwen3.8-27B.json"), "--hbm-gib-per-device",
                "94.75", "--accelerator", "tpu7x", "--out",
                os.path.join(out, "candidates.json"), "--changes-dir",
                os.path.join(out, "changes")
            ])
            self.assertEqual(rc, 0)
            with open(os.path.join(out, "candidates.json"),
                      encoding="utf-8") as f:
                payload = json.load(f)
            self.assertEqual(payload["candidates"][0]["cand_id"], "m-tp2xdp4")
            self.assertTrue(payload["candidates"][0]["target_phase_match"])
            self.assertIn("SOL_e2e_sweep",
                          payload["candidates"][0]["provenance"]["findings"])
            self.assertTrue(
                os.path.exists(payload["candidates"][0]["deployments_json"]))

    def test_propose_ranks_higher_score_ahead_of_workload_dependent(self):
        # When D7 fires across an 8k/1k concurrency ladder, TP2xDP4 is positive
        # at every point (`status="unmeasured"`) and scores higher via SoL than
        # TP1xPP4xDP2 (which regresses at low c and is `workload_dependent`).
        # `status` is measurement-scope metadata, not a superiority tier, so
        # TP2xDP4 must rank #1 while TP1xPP4xDP2 keeps its exploratory slot.
        d = os.path.join(_DATA, "deployments", "qwen38")
        dep_path = os.path.join(d, "deployments.json")
        recipe = os.path.join(d, "launch_vllm.sh")
        findings = {
            "profiles": [{
                "role": "prefill",
                "point": [8192, 1024, 256],
                "result": {
                    "phase_stats": [{
                        "phase": "prefill_or_mixed",
                        "mean_dur_ms": 100.0,
                        "mean_bucket": 2048,
                    }],
                    "findings": [{
                        "detector_id": "D7_collective_bound",
                        "phase": "prefill_or_mixed",
                    }],
                },
            }],
        }
        with tempfile.TemporaryDirectory() as out:
            findings_path = os.path.join(out, "findings.json")
            sweep_path = os.path.join(out, "sol_e2e_sweep.json")
            with open(findings_path, "w", encoding="utf-8") as f:
                json.dump(findings, f)
            with open(sweep_path, "w", encoding="utf-8") as f:
                json.dump(_qwen38_sol_sweep(), f)
            rc = propose.main([
                "--findings",
                findings_path,
                "--sol-sweep",
                sweep_path,
                "--deployments",
                dep_path,
                "--launch-recipe",
                recipe,
                "--points",
                "8192:1024:1,8192:1024:32,8192:1024:256",
                "--image",
                "sha256:51a392f6",
                "--hf-config",
                os.path.join(_CONFIGS, "Qwen3.8-27B.json"),
                "--hbm-gib-per-device",
                "94.75",
                "--accelerator",
                "tpu7x",
                "--out",
                os.path.join(out, "candidates.json"),
            ])
            self.assertEqual(rc, 0)
            with open(os.path.join(out, "candidates.json"),
                      encoding="utf-8") as f:
                payload = json.load(f)
            cands = payload["candidates"]
            self.assertGreaterEqual(len(cands), 2)
            self.assertEqual(cands[0]["cand_id"], "m-tp2xdp4")
            self.assertEqual(cands[0]["status"], "unmeasured")
            self.assertEqual(cands[1]["cand_id"], "m-tp1xpp4xdp2")
            self.assertEqual(cands[1]["status"], "workload_dependent")


class KnobProbeTest(unittest.TestCase):

    def test_tokens(self):
        self.assertEqual(knob_probe.tokens("--async-scheduling", "cli"),
                         ("--async-scheduling", "async_scheduling"))
        self.assertEqual(knob_probe.tokens("TPU_X", "env"),
                         ('"TPU_X"', "'TPU_X'"))

    def test_finds_knobs_in_source(self):
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "envs.py"), "w",
                      encoding="utf-8") as f:
                f.write('environment_variables = {"TPU_PRESENT": int}\n')
            text = knob_probe.source_text([root])
            self.assertTrue(
                any(t in text
                    for t in knob_probe.tokens("TPU_PRESENT", "env")))
            self.assertFalse(
                any(t in text for t in knob_probe.tokens("TPU_ABSENT", "env")))

    def test_probe_reads_hypotheses_libtpu_and_the_image_env(self):
        # No findings: each named switch gets an answer, an XLA flag's from
        # libtpu, and the image's own LIBTPU_INIT_ARGS is written.
        with tempfile.TemporaryDirectory() as d:
            names, out = os.path.join(d, "h.json"), os.path.join(d, "o.json")
            with open(names, "w", encoding="utf-8") as f:
                json.dump([{
                    "serving_change": {
                        "env": {
                            "TPU_ABSENT": "1",
                            "USE_X": "1",
                            "LIBTPU_INIT_ARGS": "--xla_tpu_dvfs_p_state=7"
                        },
                        "vllm_args": ["--kv-cache-dtype"]
                    }
                }, {
                    "lever": "`LIBTPU_INIT_ARGS=--xla_tpu_y=1`"
                }], f)
            with open(os.path.join(d, "args.py"), "w", encoding="utf-8") as f:
                f.write("'--kv-cache-dtype' 'USE_X'")
            with open(os.path.join(d, "libtpu.so"), "wb") as f:
                f.write(b"\0xla_tpu_dvfs_p_state\0xla_tpu_y\0")
            with mock.patch.dict(os.environ,
                                 {"LIBTPU_INIT_ARGS": "--image=1"}), \
                    mock.patch.object(knob_probe,
                                      "package_roots",
                                      return_value=[d]), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    knob_probe.main(["--hypotheses", names, "--out", out]), 0)
            with open(out, encoding="utf-8") as f:
                got = json.load(f)
        self.assertEqual(got["tpu_env"], {"LIBTPU_INIT_ARGS": "--image=1"})
        self.assertEqual({n
                          for n, there in got["present"].items() if there}, {
                              "--kv-cache-dtype", "USE_X",
                              "--xla_tpu_dvfs_p_state", "--xla_tpu_y"
                          })


if __name__ == "__main__":
    unittest.main()
