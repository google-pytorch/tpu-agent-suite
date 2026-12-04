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
"""Unit tests for sol_analyzer.gap_ledger and CLI --gap_ledger."""

from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import unittest

_SELF_DIR = str(pathlib.Path(__file__).resolve().parent)
if _SELF_DIR not in sys.path:
    sys.path.insert(0, _SELF_DIR)

import cli  # noqa: E402
import fixtures_for_test as fx  # noqa: E402
import gap_ledger  # noqa: E402


class GapLedgerTest(unittest.TestCase):

    def test_cli_gap_ledger_scan_and_explicit_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            art = root / "artifacts"
            d0 = art / "tpu-diagnostics" / "sol"
            d1 = art / "tpu-diagnostics" / "post_hc" / "sol"
            d0.mkdir(parents=True)
            d1.mkdir(parents=True)
            p0 = fx.make_gap_payload(
                sharding="TP4xDP2",
                f_mix=0.43,
                t_avg_measured_ms=35.8,
                t_avg_sol_ms=16.6,
                predicted_e2e_tps=7100.0,
                current_sol_tps=15385.0,
                target_sol_tps=35000.0,
                gaps=[("ffn_out_comm", 4.4, 12.3), ("moe_permute", 2.4, 6.7)],
                unmodeled=[("ovh_runtime", 1.0, 2.8)],
            )
            p1 = fx.make_gap_payload(
                sharding="TP2xDP4",
                f_mix=0.25,
                t_avg_measured_ms=47.5,
                t_avg_sol_ms=22.6,
                predicted_e2e_tps=21500.0,
                current_sol_tps=45000.0,
                target_sol_tps=54000.0,
                gaps=[("moe_permute", 3.8, 8.0), ("attn_core", 1.7, 3.6)],
                unmodeled=[("ovh_runtime", 3.1, 6.5)],
            )
            f0 = d0 / "sol_e2e_gaps.json"
            f1 = d1 / "sol_e2e_gaps.json"
            f0.write_text(json.dumps(p0), encoding="utf-8")
            f1.write_text(json.dumps(p1), encoding="utf-8")

            # 1) --scan_dir mode
            out_scan = root / "out_scan"
            rc = cli.main([
                "--gap_ledger",
                "--scan_dir",
                str(art),
                "--action",
                "moe_permute=router gather patch",
                "--out_dir",
                str(out_scan),
            ])
            self.assertEqual(rc, 0)
            data = json.loads(
                (out_scan /
                 "e2e_gap_closure.json").read_text(encoding="utf-8"))
            self.assertEqual(data["summary"]["num_passes"], 2)
            self.assertGreater(
                data["summary"]["pct_total_gap_closed_vs_campaign_sol"], 60.0)
            by_key = {o["key"]: o for o in data["op_closures"]}
            self.assertEqual(by_key["ffn_out_comm"]["status"], "CLOSED")
            self.assertEqual(by_key["moe_permute"]["attacked_source"],
                             "action")
            self.assertTrue((out_scan / "e2e_gap_closure.md").is_file())
            self.assertFalse((out_scan / "e2e_gap_closure.html").exists())

            # 2) Explicit --gap_pass label=path mode
            out_exp = root / "out_explicit"
            rc2 = cli.main([
                "--gap_ledger",
                "--gap_pass",
                f"init={f0}",
                "--gap_pass",
                f"after_hc={f1}",
                "--action",
                "attn_core=fused splash attn",
                "--out_dir",
                str(out_exp),
            ])
            self.assertEqual(rc2, 0)
            data2 = json.loads(
                (out_exp / "e2e_gap_closure.json").read_text(encoding="utf-8"))
            self.assertEqual([p["label"] for p in data2["passes"]],
                             ["init", "after_hc"])
            by_key2 = {o["key"]: o for o in data2["op_closures"]}
            self.assertEqual(by_key2["attn_core"]["attack_note"],
                             "fused splash attn")

    def test_discover_ignores_ancestor_dir_names_and_sorts_by_mtime(
        self, ) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Ancestor dir named "final" must NOT corrupt relative stage_rank.
            art = pathlib.Path(td) / "final" / "run1" / "artifacts"
            base_dir = art / "sol"
            r2_a = art / "r2_fast"
            r2_b = art / "r2_regressed"
            for d in (base_dir, r2_a, r2_b):
                d.mkdir(parents=True)

            f_base = base_dir / "sol_e2e_gaps.json"
            f_fast = r2_a / "sol_e2e_gaps.json"
            f_reg = r2_b / "sol_e2e_gaps.json"

            f_base.write_text(
                json.dumps(
                    fx.make_gap_payload(
                        sharding="TP4xDP2",
                        t_avg_measured_ms=40.0,
                        t_avg_sol_ms=20.0,
                        predicted_e2e_tps=5000.0,
                        current_sol_tps=10000.0,
                        target_sol_tps=20000.0,
                        gaps=[("op_a", 4.0, 10.0)],
                    )),
                encoding="utf-8",
            )
            f_fast.write_text(
                json.dumps(
                    fx.make_gap_payload(
                        sharding="TP2xDP4",
                        t_avg_measured_ms=30.0,
                        t_avg_sol_ms=20.0,
                        predicted_e2e_tps=12000.0,
                        current_sol_tps=18000.0,
                        target_sol_tps=20000.0,
                        gaps=[("op_a", 2.0, 6.7)],
                    )),
                encoding="utf-8",
            )
            # Later round with LOWER throughput (regression) must sort AFTER.
            f_reg.write_text(
                json.dumps(
                    fx.make_gap_payload(
                        sharding="TP2xDP4",
                        t_avg_measured_ms=35.0,
                        t_avg_sol_ms=20.0,
                        predicted_e2e_tps=9500.0,
                        current_sol_tps=18000.0,
                        target_sol_tps=20000.0,
                        gaps=[("op_a", 3.0, 8.6)],
                    )),
                encoding="utf-8",
            )
            os.utime(f_base, (1000, 1000))
            os.utime(f_fast, (2000, 2000))
            os.utime(f_reg, (3000, 3000))

            passes = gap_ledger.discover_gap_passes([art])
            self.assertEqual([lbl for lbl, _ in passes],
                             ["baseline", "r2_fast", "r2_regressed"])

    def test_refresh_preserves_actions_and_skips_when_fresh(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            art = pathlib.Path(td) / "artifacts"
            d0 = art / "sol"
            d0.mkdir(parents=True)
            f0 = d0 / "sol_e2e_gaps.json"
            f0.write_text(
                json.dumps(
                    fx.make_gap_payload(
                        sharding="TP4xDP2",
                        t_avg_measured_ms=36.0,
                        t_avg_sol_ms=20.0,
                        predicted_e2e_tps=7000.0,
                        current_sol_tps=14000.0,
                        target_sol_tps=20000.0,
                        gaps=[("moe_permute", 3.0, 8.3)],
                    )),
                encoding="utf-8",
            )
            os.utime(f0, (1000, 1000))

            # Explicit run writes --action annotation.
            rep1 = gap_ledger.refresh_run_gap_ledger(
                [art],
                out_dirs=[art],
                actions={"moe_permute": ["fused gather kernel"]},
                force=True,
            )
            self.assertIsNotNone(rep1)
            jp = art / "e2e_gap_closure.json"
            mp = art / "e2e_gap_closure.md"
            os.utime(jp, (2000, 2000))
            os.utime(mp, (2000, 2000))

            # Auto-refresh with no newer inputs skips regeneration.
            rep_skip = gap_ledger.refresh_run_gap_ledger([art],
                                                         out_dirs=[art],
                                                         force=False)
            self.assertIsNone(rep_skip)

            # Adding a newer pass triggers refresh AND preserves prior --action.
            d1 = art / "post_hc"
            d1.mkdir(parents=True)
            f1 = d1 / "sol_e2e_gaps.json"
            f1.write_text(
                json.dumps(
                    fx.make_gap_payload(
                        sharding="TP2xDP4",
                        t_avg_measured_ms=28.0,
                        t_avg_sol_ms=20.0,
                        predicted_e2e_tps=15000.0,
                        current_sol_tps=20000.0,
                        target_sol_tps=20000.0,
                        gaps=[("moe_permute", 1.2, 4.3)],
                    )),
                encoding="utf-8",
            )
            os.utime(f1, (3000, 3000))

            rep2 = gap_ledger.refresh_run_gap_ledger([art],
                                                     out_dirs=[art],
                                                     force=False)
            self.assertIsNotNone(rep2)
            data = json.loads(jp.read_text(encoding="utf-8"))
            self.assertEqual(data["summary"]["num_passes"], 2)
            ops = {o["key"]: o for o in data["op_closures"]}
            self.assertEqual(ops["moe_permute"]["attacked_source"], "action")
            self.assertEqual(ops["moe_permute"]["attack_note"],
                             "fused gather kernel")

    def test_same_config_diff_and_strict_ledger_key_match(self) -> None:
        p0 = fx.make_gap_payload(
            sharding="TP2xDP4",
            f_mix=0.127,
            t_avg_measured_ms=56.0,
            t_avg_sol_ms=35.8,
            predicted_e2e_tps=9120.0,
            current_sol_tps=14278.0,
            target_sol_tps=15596.0,
            gaps=[("gdn_attn_prefill", 3.8, 6.8)],
        )
        p1 = fx.make_gap_payload(
            sharding="TP2xDP4",
            f_mix=0.127,
            t_avg_measured_ms=50.2,
            t_avg_sol_ms=35.8,
            predicted_e2e_tps=10184.0,
            current_sol_tps=14278.0,
            target_sol_tps=15596.0,
            gaps=[("gdn_attn_prefill", 3.6, 7.1)],
        )
        # Single-token `attn` in ledger must NOT falsely match `gdn_attn_prefill`.
        report = gap_ledger.build_gap_ledger(
            [("r1", p0), ("r2", p1)],
            ledger_statuses={"attn": ("win", "unrelated attn op")},
        )
        self.assertEqual(len(report.same_config_diffs), 1)
        self.assertAlmostEqual(report.same_config_diffs[0].total_gap_closed_ms,
                               5.8,
                               places=1)
        ops = {o.key: o for o in report.op_closures}
        self.assertFalse(ops["gdn_attn_prefill"].attacked)

    def test_sub_ops_phase_split_and_fixed_campaign_sol(self) -> None:
        p0 = fx.make_gap_payload(
            sharding="TP4xDP2",
            f_mix=0.43,
            t_avg_measured_ms=35.8,
            t_avg_sol_ms=16.6,
            predicted_e2e_tps=7123.0,
            current_sol_tps=15385.0,
            target_sol_tps=34982.0,
            gaps=[("moe_permute", 2.38, 6.65)],
            unmodeled=[("ovh_runtime", 1.04, 2.89)],
        )
        p0["e2e_biggest_gaps"][0]["pf_gap_ms"] = 4.24
        p0["e2e_biggest_gaps"][0]["dec_gap_ms"] = 0.97
        p1 = fx.make_gap_payload(
            sharding="TP2xDP4",
            f_mix=0.26,
            t_avg_measured_ms=47.6,
            t_avg_sol_ms=22.7,
            predicted_e2e_tps=21486.6,
            current_sol_tps=45093.0,
            target_sol_tps=54122.0,
            gaps=[("moe_permute", 3.80, 7.98)],
            unmodeled=[("ovh_runtime", 3.10, 6.51)],
        )
        p1["e2e_biggest_gaps"][0]["pf_gap_ms"] = 11.13
        p1["e2e_biggest_gaps"][0]["dec_gap_ms"] = 1.25
        p1["e2e_biggest_gaps"][0]["sub_ops"] = [{
            "label": "async-done: gather bf16[65536,2816]",
            "phase": "prefill",
            "raw_ms": 17.42,
        }]
        p1["unmodeled_upper_bound"][0]["sub_ops"] = [{
            "label": "data formatting: cat bf16[8192,4,128]",
            "phase": "prefill",
            "raw_ms": 3.88,
        }]
        report = gap_ledger.build_gap_ledger(
            [("baseline", p0), ("post_hc", p1)],
            actions={"moe_permute": ["R2 router table gather removal"]},
        )
        md = gap_ledger.format_gap_ledger_markdown(report)
        self.assertIn("| Op | Implemented Raw Kernel(s) |", md)
        self.assertIn(
            "| `moe_permute` | `pf:async-done: gather bf16[65536,2816] (17.42ms)` |",
            md,
        )
        self.assertIn("pf:11.1", md)
        self.assertIn("data formatting: cat bf16[8192,4,128]", md)
        # Fixed campaign SoL denominator: 7123 / 54122 = 13.2%, 21486.6 / 54122 = 39.7%.
        self.assertAlmostEqual(report.passes[0].achieved_pct_campaign_sol,
                               13.2,
                               places=1)
        self.assertAlmostEqual(report.passes[-1].achieved_pct_campaign_sol,
                               39.7,
                               places=1)
        self.assertIn("% of SoL Reached (`54,122 tok/s` ceiling)", md)

    def test_untouched_open_ledger_rows_not_counted_as_attacked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ledger = pathlib.Path(td) / "ledger.md"
            ledger.write_text(
                "## The list\n"
                "| rank | gap | op / block | gap ms | e2e % | route | review | status | closed % | gain % | class + artifact | file |\n"
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
                "| 1 | gdn_prefill | GDN prefill | 10 | 8.0 | kernel | — | open | | | | g1.md |\n"
                "| 2 | mlp_down | MLP down | 6 | 5.0 | kernel | — | todo | | | | g2.md |\n"
                "| 3 | moe_permute | MoE permute | 4 | 3.5 | code | pass | closed | 100 | 3.5 | win: fused | g3.md |\n",
                encoding="utf-8",
            )
            statuses = gap_ledger.parse_ledger_actions([pathlib.Path(td)])
            self.assertNotIn("gdn_prefill", statuses)
            self.assertNotIn("mlp_down", statuses)
            self.assertIn("moe_permute", statuses)

            p0 = fx.make_gap_payload(
                sharding="TP2xDP4",
                t_avg_measured_ms=30.0,
                t_avg_sol_ms=20.0,
                predicted_e2e_tps=8000.0,
                current_sol_tps=12000.0,
                target_sol_tps=12000.0,
                gaps=[
                    ("gdn_prefill", 2.4, 8.0),
                    ("mlp_down", 1.5, 5.0),
                    ("moe_permute", 1.1, 3.5),
                ],
            )
            # Even if a caller passes raw ("open", ...) in ledger_statuses,
            # build_gap_ledger must not count it as attacked.
            direct_statuses = dict(statuses)
            direct_statuses["gdn_prefill"] = ("open", "gdn_prefill: open")
            direct_statuses["mlp_down"] = ("pending", "mlp_down: pending")
            report = gap_ledger.build_gap_ledger(
                [("base", p0)],
                ledger_statuses=direct_statuses,
            )
            ops = {o.key: o for o in report.op_closures}
            self.assertFalse(ops["gdn_prefill"].attacked)
            self.assertFalse(ops["mlp_down"].attacked)
            self.assertTrue(ops["moe_permute"].attacked)
            self.assertEqual(report.summary["attacked_count"], 1)

    def test_ledger_parser_resets_columns_and_reads_gap_first_tables(
            self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ledger = pathlib.Path(td) / "ledger.md"
            ledger.write_text(
                "## The list\n"
                "| rank | gap | op / block | gap ms | e2e % | route | review | status | closed % | gain % | class + artifact | file |\n"
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
                "| 1 | gdn_prefill | GDN prefill | 10 | 8.0 | kernel | — | open | | | | g1.md |\n"
                "\n"
                "## Kept\n"
                "| Round | Target | Change | Gain |\n"
                "| --- | --- | --- | --- |\n"
                "| R1 | gdn_prefill | fused Pallas kernel | +6.4% |\n"
                "\n"
                "## Rounds\n"
                "| Gap | Status | Note |\n"
                "| --- | --- | --- |\n"
                "| moe_comm_in | closed | overlapped EP dispatch |\n",
                encoding="utf-8",
            )
            statuses = gap_ledger.parse_ledger_actions([pathlib.Path(td)])
            self.assertIn("gdn_prefill", statuses)
            self.assertEqual(statuses["gdn_prefill"][0], "attacked")
            self.assertIn("fused Pallas kernel", statuses["gdn_prefill"][1])
            self.assertIn("+6.4%", statuses["gdn_prefill"][1])
            self.assertIn("moe_comm_in", statuses)
            self.assertEqual(statuses["moe_comm_in"][0], "closed")
            self.assertIn("overlapped EP dispatch", statuses["moe_comm_in"][1])

    def test_refresh_regenerates_when_older_workspace_ledger_missing_from_sources(
            self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            art = root / "artifacts"
            ws = root / "workspace"
            ledger = ws / ".work" / "m" / "hill-climb" / "j1" / "ledger.md"
            ledger.parent.mkdir(parents=True)
            ledger.write_text(
                "## The list\n"
                "| rank | gap | op / block | gap ms | e2e % | route | review | status | closed % | gain % | class + artifact | file |\n"
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
                "| 1 | gdn_prefill | GDN prefill | 10 | 8.0 | kernel | pass | closed | 90 | 7.2 | win: fused | g1.md |\n",
                encoding="utf-8",
            )
            # Make ledger.md strictly older than sol_e2e_gaps.json.
            old_ts = 1_700_000_000.0
            os.utime(ledger, (old_ts, old_ts))

            gap_file = art / "pass1" / "sol_e2e_gaps.json"
            gap_file.parent.mkdir(parents=True)
            gap_file.write_text(
                json.dumps(
                    fx.make_gap_payload(
                        sharding="TP2xDP4",
                        t_avg_measured_ms=30.0,
                        t_avg_sol_ms=20.0,
                        predicted_e2e_tps=8000.0,
                        current_sol_tps=12000.0,
                        target_sol_tps=12000.0,
                        gaps=[("gdn_prefill", 2.4, 8.0)],
                    )),
                encoding="utf-8",
            )
            # First pass: cli.py refreshes with workspace=None (no ledger seen).
            rep1 = gap_ledger.refresh_run_gap_ledger(
                [art],
                out_dirs=[art],
                workspace=None,
                force=False,
            )
            self.assertIsNotNone(rep1)
            assert rep1 is not None
            self.assertEqual(rep1.summary["attacked_count"], 0)

            # Second pass: SessionEnd hook runs with workspace=ws, force=False.
            # Even though ledger.md is older than e2e_gap_closure.json, it is
            # missing from sources.ledgers so refresh must regenerate.
            rep2 = gap_ledger.refresh_run_gap_ledger(
                [art],
                out_dirs=[art],
                workspace=ws,
                force=False,
            )
            self.assertIsNotNone(rep2)
            assert rep2 is not None
            self.assertEqual(rep2.summary["attacked_count"], 1)
            written = json.loads(
                (art / "e2e_gap_closure.json").read_text(encoding="utf-8"))
            self.assertIn(str(ledger.resolve()), written["sources"]["ledgers"])

            # Third pass: now truly fresh -> skips regeneration.
            rep3 = gap_ledger.refresh_run_gap_ledger(
                [art],
                out_dirs=[art],
                workspace=ws,
                force=False,
            )
            self.assertIsNone(rep3)


if __name__ == "__main__":
    unittest.main()
