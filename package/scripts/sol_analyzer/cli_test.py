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
"""Unit tests for standalone sol_analyzer CLI and local xplane.pb discovery."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

_SELF_DIR = str(pathlib.Path(__file__).resolve().parent)
if _SELF_DIR not in sys.path:
    sys.path.insert(0, _SELF_DIR)

import cli  # noqa: E402
import e2e_gaps  # noqa: E402
import fixtures_for_test as fx  # noqa: E402
import wire_proto  # noqa: E402
import xprof_reader  # noqa: E402


class SolAnalyzerCliTest(unittest.TestCase):

    def test_e2e_sweep_selects_tp2_dp4_and_writes_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "config.json")
            out = os.path.join(tmp, "sweep.json")
            pathlib.Path(cfg).write_text(fx.QWEN36_JSON, encoding="utf-8")
            rc = cli.main([
                "--e2e_sweep",
                "--hf_config",
                cfg,
                "--hardware",
                "tpu7x=2x2x1",
                "--concurrency",
                "256",
                "--isl",
                "8192",
                "--osl",
                "1024",
                "--chunk_budget",
                "2048",
                "--allowed_precisions",
                "bf16,fp8_selective,fp8_full",
                "--json_out",
                out,
            ])
            self.assertEqual(rc, 0)
            data = json.loads(pathlib.Path(out).read_text(encoding="utf-8"))
            self.assertEqual(data["recommended_sharding"]["baseline"]["label"],
                             "TP2xDP4")
            self.assertEqual(data["recommended_sharding"]["target"]["label"],
                             "TP2xDP4")
            self.assertGreater(data["ceilings"]["same_precision_sol_tps"],
                               8000)
            self.assertGreater(
                data["ceilings"]["quantized_target_sol_tps"],
                data["ceilings"]["same_precision_sol_tps"],
            )

    def test_cli_accepts_valid_dp_and_rejects_mismatched_dp(self):
        args_ok = cli._parse_args([
            "--e2e_sweep",
            "--hf_config",
            "cfg.json",
            "--hardware",
            "tpu7x=2x2x1",
            "--tp",
            "4",
            "--dp",
            "2",
            "--concurrency",
            "256",
        ])
        cfg = json.loads(cli._serving_text(args_ok))
        self.assertEqual(cfg["tp"], 4)
        self.assertEqual(cfg["batch"], 256)

        args_bad = cli._parse_args([
            "--e2e_sweep",
            "--hf_config",
            "cfg.json",
            "--hardware",
            "tpu7x=2x2x1",
            "--tp",
            "4",
            "--dp",
            "4",
            "--concurrency",
            "256",
        ])
        with self.assertRaises(SystemExit):
            cli._serving_text(args_bad)

    def test_cli_forwards_min_tp_gpu_mem_util_and_max_num_seqs(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "config.json")
            out = os.path.join(tmp, "sweep.json")
            pathlib.Path(cfg).write_text(fx.QWEN36_JSON, encoding="utf-8")
            rc = cli.main([
                "--e2e_sweep",
                "--hf_config",
                cfg,
                "--hardware",
                "tpu7x=2x2x1",
                "--concurrency",
                "256",
                "--max_num_seqs",
                "64",
                "--min_tp",
                "2",
                "--gpu_memory_utilization",
                "0.80",
                "--allowed_precisions",
                "bf16,bf16_fp8kv,fp8_online_unfused",
                "--json_out",
                out,
            ])
            self.assertEqual(rc, 0)
            data = json.loads(pathlib.Path(out).read_text(encoding="utf-8"))
            self.assertEqual(data["workload"]["max_num_seqs"], 64)
            self.assertTrue(all(pt["tp"] >= 2 for pt in data["grid"]))
            self.assertIn("bf16_fp8kv",
                          {pt["precision"]
                           for pt in data["grid"]})
            self.assertIn("fp8_online_unfused",
                          {pt["precision"]
                           for pt in data["grid"]})
            self.assertLess(data["grid"][0]["avail_gib"], 80.0)

    def test_cli_forwards_slo_limits_to_the_sweep(self):
        dense = fx.make_hf_config("dense_gqa",
                                  hidden=5120,
                                  ffn=17408,
                                  layers=32,
                                  heads=32,
                                  kv_heads=8,
                                  head_dim=128)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "config.json")
            pathlib.Path(cfg).write_text(json.dumps(dense), encoding="utf-8")
            base = [
                "--e2e_sweep", "--hf_config", cfg, "--hardware", "tpu7x=2x2x1",
                "--concurrency", "256", "--allowed_precisions", "bf16"
            ]
            loose = os.path.join(tmp, "loose.json")
            self.assertEqual(cli.main(base + ["--json_out", loose]), 0)
            data = json.loads(pathlib.Path(loose).read_text(encoding="utf-8"))
            self.assertIsNone(data["workload"]["max_ttft_ms"])
            self.assertIsNone(data["workload"]["max_itl_ms"])
            # An ITL limit below every modeled point marks none of them feasible.
            min_itl = min(pt["itl_ms"] for pt in data["grid"])
            tight = os.path.join(tmp, "tight.json")
            self.assertEqual(
                cli.main(base + [
                    "--max-ttft-ms", "1e9", "--max_itl_ms",
                    str(min_itl / 2), "--json_out", tight
                ]), 0)
            data = json.loads(pathlib.Path(tight).read_text(encoding="utf-8"))
            self.assertEqual(data["workload"]["max_ttft_ms"], 1e9)
            self.assertEqual(data["workload"]["max_itl_ms"], min_itl / 2)
            self.assertFalse(any(pt["meets_slo"] for pt in data["grid"]))
            # A limit only some layouts meet still yields a peak that meets it.
            data = json.loads(pathlib.Path(loose).read_text(encoding="utf-8"))
            ttfts = sorted(
                {pt["ttft_ms"]
                 for pt in data["grid"] if pt["meets_slo"]})
            self.assertGreater(len(ttfts), 1)
            for i, (lo, hi) in enumerate(zip(ttfts, ttfts[1:])):
                limit = (lo + hi) / 2  # Between two layouts; JSON is rounded.
                mixed = os.path.join(tmp, f"mixed_{i}.json")
                self.assertEqual(
                    cli.main(
                        base +
                        ["--max_ttft_ms",
                         str(limit), "--json_out", mixed]), 0)
                data = json.loads(
                    pathlib.Path(mixed).read_text(encoding="utf-8"))
                self.assertTrue(any(pt["meets_slo"] for pt in data["grid"]))
                self.assertIsNotNone(data["peak_capacity"], limit)
                self.assertLessEqual(data["peak_capacity"]["ttft_ms"], limit)

    def test_cli_e2e_gaps_requires_sessions_and_wires_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "config.json")
            out = os.path.join(tmp, "gaps.json")
            pathlib.Path(cfg).write_text(fx.QWEN36_JSON, encoding="utf-8")
            self.assertEqual(
                cli.main([
                    "--e2e_gaps", "--hf_config", cfg, "--hardware",
                    "tpu7x=2x2x1"
                ]), 2)

            fake_report = e2e_gaps.E2EGapsReport(
                label="TP2xDP4",
                analytical_f_mix=0.25,
                t_mix_sol_ms=40.0,
                t_dec_sol_ms=10.0,
                t_avg_sol_ms=17.5,
                t_mix_measured_ms=50.0,
                t_dec_measured_ms=12.0,
                t_avg_measured_ms=21.5,
                current_sol_tps=10000.0,
                target_sol_tps=15000.0,
                predicted_e2e_tps=8100.0,
                achieved_pct_current_sol=81.0,
                achieved_pct_target_sol=54.0,
                pf_hlo_ok=True,
                dec_hlo_ok=True,
                mixed_stats=None,
                gaps=(),
            )
            argv = [
                "--e2e_gaps",
                "--hf_config",
                cfg,
                "--hardware",
                "tpu7x=2x2x1",
                "--tp",
                "2",
                "--ep",
                "4",
                "--weight_dtype",
                "fp8",
                "--act_dtype",
                "fp8",
                "--kv_cache_dtype",
                "fp8",
                "--concurrency",
                "128",
                "--chunk_budget",
                "1024",
                "--isl",
                "4096",
                "--osl",
                "512",
                "--xprof_prefill_session",
                "/tmp/pf",
                "--xprof_decode_session",
                "/tmp/dec",
                "--xprof_mixed_session",
                "/tmp/mix",
                "--min_tp",
                "2",
                "--gpu_memory_utilization",
                "0.90",
                "--max_num_seqs",
                "64",
                "--allow_hlo_mismatch",
                "--json_out",
                out,
            ]
            with mock.patch.object(e2e_gaps,
                                   "analyze_tpu_e2e_gaps",
                                   autospec=True,
                                   return_value=fake_report) as m:
                self.assertEqual(cli.main(argv), 0)
                _, kw = m.call_args
                expected = {
                    "prefill_session_dir": "/tmp/pf",
                    "decode_session_dir": "/tmp/dec",
                    "mixed_session_dir": "/tmp/mix",
                    "concurrency": 128,
                    "chunk_budget": 1024,
                    "isl": 4096,
                    "osl": 512,
                    "min_tp": 2,
                    "max_num_seqs": 64,
                    "strict_hlo_check": False,
                }
                for k, v in expected.items():
                    self.assertEqual(kw[k], v, k)
                self.assertAlmostEqual(kw["gpu_memory_utilization"], 0.90)
                serving = json.loads(m.call_args.args[1])
                self.assertEqual((serving["ep"], serving["weight_dtype"]),
                                 (4, "fp8"))
            self.assertEqual(
                json.loads(
                    pathlib.Path(out).read_text(encoding="utf-8"))["sharding"],
                "TP2xDP4")

    def test_host_files_includes_all_ranks_and_skips_lanes(self):
        with tempfile.TemporaryDirectory() as tmp:
            cap = pathlib.Path(tmp) / "capture" / "plugins" / "profile" / "t1"
            lanes = (pathlib.Path(tmp) / "lanes" / "r0" / "plugins" /
                     "profile" / "t1")
            cap.mkdir(parents=True)
            lanes.mkdir(parents=True)
            r0 = cap / "rank0_host.xplane.pb"
            r1 = cap / "rank1_host.xplane.pb"
            dup = lanes / "rank0_host.xplane.pb"
            r0.write_bytes(b"/device:TPU:0")
            r1.write_bytes(b"/device:TPU:2")
            dup.write_bytes(b"/device:TPU:0")
            self.assertEqual(xprof_reader.host_files(tmp), [str(r0), str(r1)])

    def test_hlo_modules_ignores_corrupt_buffer_assignment(self):
        bad_f3 = b"\x1a\x0b\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01"
        corrupt_hlo_proto = fx.encode_hlo_proto(
            wire_proto.HloModule(name="test_mod_64l"),
            extra_fields=bad_f3,
        )
        space_bytes = fx.encode_xspace(
            wire_proto.XSpace(planes=[
                wire_proto.XPlane(
                    name="/host:metadata",
                    stat_metadata={
                        1: wire_proto.XStatMetadata(id=1, name="Hlo Proto")
                    },
                    event_metadata={
                        42:
                        wire_proto.XEventMetadata(
                            id=42,
                            name="test_mod_64l",
                            stats=[
                                wire_proto.XStat(
                                    metadata_id=1,
                                    value_kind="bytes_value",
                                    bytes_value=corrupt_hlo_proto,
                                )
                            ],
                        )
                    },
                )
            ]))
        space = wire_proto.parse_xspace(space_bytes)
        mods = xprof_reader.hlo_modules(space)
        self.assertIn(42, mods)
        self.assertEqual(mods[42].name, "test_mod_64l")

    def test_e2e_sweep_works_without_protobuf(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "config.json")
            out = os.path.join(tmp, "sweep.json")
            pathlib.Path(cfg).write_text(fx.QWEN36_JSON, encoding="utf-8")
            script = (
                "import sys\n"
                f"sys.path.insert(0, {_SELF_DIR!r})\n"
                "class _BlockProtobuf:\n"
                "    def find_spec(self, fullname, path=None, target=None):\n"
                "        if fullname == 'google.protobuf' or fullname.startswith('google.protobuf.'):\n"
                "            raise ModuleNotFoundError('protobuf blocked for test')\n"
                "        return None\n"
                "sys.meta_path.insert(0, _BlockProtobuf())\n"
                "import cli\n"
                "rc = cli.main([\n"
                "    '--e2e_sweep', '--hf_config', "
                f"{cfg!r}, '--hardware', 'tpu7x=2x2x1',\n"
                "    '--concurrency', '256', '--isl', '8192', '--osl', '1024',\n"
                "    '--chunk_budget', '2048', '--min_tp', '2',\n"
                "    '--json_out', "
                f"{out!r},\n"
                "])\n"
                "assert rc == 0, rc\n")
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(pathlib.Path(out).read_text(encoding="utf-8"))
            self.assertEqual(data["schema_version"], "2.1")
            self.assertGreater(data["ceilings"]["same_precision_sol_tps"],
                               7000)


if __name__ == "__main__":
    unittest.main()
