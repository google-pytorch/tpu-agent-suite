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
"""Unit tests for `runtime.py hc status` and dual-mode JSONL search commands."""

from __future__ import annotations

import json
import unittest
from typing import Any
from unittest import mock

from framework import jsonio
from framework.hc import (campaign_ops, constants, db, decisions, jobs_ops,
                          status_ops, telemetry)
from framework.tests.hc import _helpers


class TestStatusAndSearchCommands(_helpers.HcCliTestCase):
    """Tests `hc status` and all 6 dual-mode JSONL search subcommands."""

    def setUp(self) -> None:
        super().setUp()
        self.assertEqual(
            self._run_hc("campaign", "open", str(self.camp_json),
                         str(self.proto_json), "--code-dir",
                         str(self.code_dir))[0],
            0,
        )

    def _anchor_with_job_and_open_round(self) -> None:
        self._anchor_campaign()
        with db.open_db() as conn, db.transaction(conn):
            conn.execute(
                "UPDATE Protocols SET accuracy_gate_relative_to = 0.80 WHERE id = 1"
            )
            conn.execute(
                "INSERT INTO Jobs (job_id, round, candidate, protocol, trial, kind, measurement, status) "
                "VALUES ('j_base', NULL, 1, 1, 'trial_base', 'E2E_Benchmark', 1, 'Succeeded')"
            )
            conn.execute(
                "INSERT INTO Measurement_Metrics (measurement_id, cell_id, metric_name, "
                "value, n, stdev, min_val, max_val) "
                "VALUES (1, 1, 'output_tokens_per_s', 1000.0, 2, 5.0, 995.0, 1005.0)"
            )
            conn.execute(
                "INSERT INTO Measurement_Jobs (measurement_id, job_index, job_id) "
                "VALUES (1, 0, 'j_base')")
        self.assertEqual(self._run_hc("round", "open")[0], 0)

    def _parse_jsonl(self, text: str) -> list[dict[str, Any]]:
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    def test_status_hypothesis_and_review_dual_mode_search(self) -> None:
        self._anchor_with_job_and_open_round()
        long_claim, long_refute = "C" * 700, "X" * 650
        long_ev, long_cond = "E" * 620, "K" * 610

        h1 = self._write_hyp(
            "h1.json",
            target_scope="canonical_ops",
            target_canonical_ops=[{
                "layer_kind": "decoder",
                "operator": "flash_attention",
            }],
            claim=long_claim,
            short_claim="Short h1 claim.",
            evidence=[{
                "source_type": "xplane",
                "locator": "trace1",
                "summary": long_ev,
            }],
        )
        h2 = self._write_hyp(
            "h2.json",
            lever_kind="sharding",
            target_scope="redundant_relayout",
            target_relayout_edges=[{
                "producer": None,
                "consumer": {
                    "layer_kind": "decoder",
                    "operator": "qkv"
                },
            }],
            claim=long_claim,
            short_claim="Short h2 claim.",
        )
        self.assertEqual(self._run_hc("hypothesis", "add", str(h1))[0], 0)
        self.assertEqual(self._run_hc("hypothesis", "add", str(h2))[0], 0)
        self.assertEqual(
            self._run_hc("hypothesis", "refute", "2", long_refute)[0], 0)
        self.assertEqual(
            self._run_hc("review", "add", "--hypothesis", "1", "--approval",
                         "ConditionalPass", "--comments", "Rev 1 " + "Z" * 600,
                         "--short-comments", "Short 1", "--conditions",
                         long_cond)[0],
            0,
        )
        self.assertEqual(
            self._run_hc("review", "add", "--hypothesis", "1", "--approval",
                         "Pass", "--comments", "Rev 2", "--short-comments",
                         "Short 2")[0],
            0,
        )

        rc_st, out_st = self._run_hc("status")
        self.assertEqual(rc_st, 0)
        st = json.loads(out_st)
        self.assertEqual(
            (st["open_round_id"], st["champion"]["id"],
             len(st["open_hypotheses"]), st["protocol"]["primary_metric"]),
            (1, 1, 1, "output_tokens_per_s"),
        )

        # Broad search (2 rows) omits `claim`/`comments` and truncates prose without `short_*`.
        hyps_broad = self._parse_jsonl(self._run_hc("hypothesis", "search")[1])
        self.assertEqual(len(hyps_broad), 2)
        self.assertNotIn("claim", hyps_broad[0])
        self.assertTrue(
            str(hyps_broad[0]["evidence"][0]["summary"]).endswith(
                constants.TRUNCATION_SUFFIX))
        self.assertNotIn("comments", hyps_broad[0]["reviews"][0])
        self.assertTrue(
            str(hyps_broad[0]["reviews"][0]["conditions"]).endswith(
                constants.TRUNCATION_SUFFIX))
        self.assertEqual(
            len(str(hyps_broad[1]["refutation_reason"])),
            constants.MAX_SHORT_LENGTH + len(constants.TRUNCATION_SUFFIX),
        )

        # Specific single-row searches return unabridged prose.
        h_spec = self._parse_jsonl(
            self._run_hc("hypothesis", "search", "--target-canonical-op",
                         "decoder:flash_attention")[1])
        self.assertEqual(
            (len(h_spec), h_spec[0]["claim"],
             h_spec[0]["evidence"][0]["summary"]),
            (1, long_claim, long_ev),
        )
        self.assertIn("comments", h_spec[0]["reviews"][0])

        h_edge = self._parse_jsonl(
            self._run_hc("hypothesis", "search", "--target-relayout-edge",
                         "null->decoder:qkv")[1])
        self.assertEqual(h_edge[0]["id"], 2)

        revs_broad = self._parse_jsonl(self._run_hc("review", "search")[1])
        self.assertEqual(len(revs_broad), 2)
        self.assertNotIn("comments", revs_broad[0])
        revs_spec = self._parse_jsonl(
            self._run_hc("review", "search", "--id", "1")[1])
        self.assertEqual(revs_spec[0]["conditions"], long_cond)
        self.assertIn("comments", revs_spec[0])

    def test_candidate_measurement_decision_job_search_and_strict_filters(
            self) -> None:
        # Before anchor, --id 1 --diff-base champion fails; --diff-base without --id also fails.
        self.assertNotEqual(
            self._run_hc("candidate", "search", "--id", "1", "--diff-base",
                         "champion")[0],
            0,
        )
        self.assertNotEqual(
            self._run_hc("candidate", "search", "--diff-base", "initial")[0],
            0)

        self._anchor_with_job_and_open_round()
        wid1, wt1 = self._prepare_wt("1")
        (wt1 / "model.py").write_text("TILE_M = 256\n", encoding="utf-8")
        jsonio.write_json(wt1 / "__flags.json",
                          {"env": {
                              "XLA_FLAGS": "--xla_test=1"
                          }})
        self.assertEqual(
            self._run_hc("candidate", "propose", "--worktree", wid1,
                         "--innovation", "I" * 700, "--short-innovation",
                         "Short c2")[0], 0)

        with db.open_db() as conn:
            telem = telemetry.TelemetryBuffer(run_id=self.run_id,
                                              campaign_id=1,
                                              round_id=1)
            with db.transaction(conn):
                conn.execute(
                    "INSERT INTO Measurements (trial, subject, protocol, env_image) "
                    "VALUES ('t_c2', 2, 1, 'img')")
                conn.execute(
                    "INSERT INTO Measurement_Metrics (measurement_id, cell_id, "
                    "metric_name, value, n) VALUES (2, 1, 'output_tokens_per_s', 1050.0, 2)"
                )
            p_row, p_cells = campaign_ops.load_protocol_and_cells(conn, 1)
            decisions.record_decision_if_needed(
                conn,
                campaign_id=1,
                round_id=1,
                is_e2e=True,
                subject_measurement_id=2,
                reference_measurement_id=1,
                protocol_row=p_row,
                protocol_cells=p_cells,
                telem=telem,
            )
            # Advance champion & current_baseline past initial_version (1 -> 2)
            # so --diff-base champion and --baseline-measurement 1 diverge from defaults.
            with db.transaction(conn):
                conn.execute(
                    "UPDATE Campaigns SET champion = 2, current_baseline = 2 WHERE id = 1"
                )
                conn.execute(
                    "UPDATE Rounds SET current_champion = 2 WHERE id = 1")

        wid2, wt2 = self._prepare_wt("2")
        (wt2 / "model.py").write_text("TILE_M = 256\nTILE_N = 512\n",
                                      encoding="utf-8")
        jsonio.write_json(wt2 / "__flags.json",
                          {"env": {
                              "XLA_FLAGS": "--xla_test=2"
                          }})
        self.assertEqual(
            self._run_hc("candidate", "propose", "--worktree", wid2,
                         "--innovation", "J" * 700, "--short-innovation",
                         "Short c3")[0], 0)

        cands_broad = self._parse_jsonl(self._run_hc("candidate", "search")[1])
        self.assertEqual(len(cands_broad), 3)
        self.assertNotIn("innovation", cands_broad[2])
        self.assertNotIn("code_diff", cands_broad[2])

        # Verify --diff-base champion diffs against champion (2), not initial_version (1).
        cand3_champ = self._parse_jsonl(
            self._run_hc("candidate", "search", "--id", "3", "--diff-base",
                         "champion")[1])[0]
        cand3_init = self._parse_jsonl(
            self._run_hc("candidate", "search", "--id", "3", "--diff-base",
                         "initial")[1])[0]
        self.assertEqual(
            (cand3_champ["benchmark_state"], cand3_champ["accuracy_state"]),
            ("Unbenchmarked", "Accuracy_Unchecked"),
        )
        self.assertIn("+TILE_N = 512", str(cand3_champ["code_diff"]))
        self.assertNotIn("state", cand3_champ)
        self.assertNotIn("+TILE_M = 256", str(cand3_champ["code_diff"]))
        self.assertIn("+TILE_M = 256", str(cand3_init["code_diff"]))
        self.assertIn("+TILE_N = 512", str(cand3_init["code_diff"]))
        self.assertNotIn("__flags.json", str(cand3_champ["code_diff"]))
        self.assertIn("--xla_test=2", str(cand3_champ["flags_diff"]))
        self.assertEqual(cand3_champ["flags"],
                         {"env": {
                             "XLA_FLAGS": "--xla_test=2"
                         }})

        # Verify --baseline-measurement 1 overrides current_baseline (2) for candidate 2.
        cand2_default = self._parse_jsonl(
            self._run_hc("candidate", "search", "--id", "2")[1])[0]
        cand2_over = self._parse_jsonl(
            self._run_hc("candidate", "search", "--id", "2",
                         "--baseline-measurement", "1")[1])[0]
        self.assertEqual(
            (cand2_default["benchmark_state"], cand2_default["accuracy_state"],
             cand2_default["prior_decisions_count"]),
            ("Promoted", "Accuracy_Unchecked", 1),
        )
        self.assertEqual(
            (cand2_over["benchmark_state"], cand2_over["accuracy_state"],
             cand2_over["prior_decisions_count"]),
            ("E2E_Win", "Accuracy_Unchecked", 0),
        )
        self.assertEqual(
            [
                c["id"] for c in self._parse_jsonl(
                    self._run_hc("candidate", "search", "--benchmark-state",
                                 "Unbenchmarked")[1])
            ],
            [3],
        )
        self.assertEqual(
            [
                c["id"] for c in self._parse_jsonl(
                    self._run_hc("candidate", "search", "--benchmark-state",
                                 "Unbenchmarked", "--accuracy-state",
                                 "Accuracy_Unchecked")[1])
            ],
            [3],
        )
        self.assertEqual(
            self._parse_jsonl(
                self._run_hc("candidate", "search", "--accuracy-state",
                             "Accuracy_Passed")[1]),
            [],
        )

        # Non-empty --accuracy-state filters (Passed, Failed, In_Flight) and abandon contract.
        with db.open_db() as conn:
            with db.transaction(conn):
                conn.execute(
                    "INSERT INTO Jobs (job_id, round, candidate, protocol, kind, "
                    "accuracy_value, passed_accuracy, status) VALUES "
                    "('j_acc_c1', NULL, 1, 1, 'Accuracy', 0.85, 1, 'Succeeded'), "
                    "('j_acc_c2', 1, 2, 1, 'Accuracy', 0.60, 0, 'Succeeded'), "
                    "('j_acc_c3', 1, 3, 1, 'Accuracy', NULL, NULL, 'Dispatched')"
                )
        with mock.patch.object(jobs_ops, "settle_campaign_jobs"):
            for acc_state, expected_ids in (
                ("Accuracy_Passed", [1]),
                ("Accuracy_Failed", [2]),
                ("Accuracy_In_Flight", [3]),
            ):
                self.assertEqual(
                    [
                        c["id"] for c in self._parse_jsonl(
                            self._run_hc("candidate", "search",
                                         "--accuracy-state", acc_state)[1])
                    ],
                    expected_ids,
                )
            rc_ab, out_ab = self._run_hc("candidate", "abandon", "3", "test")
            self.assertEqual(rc_ab, 0)
            ab_doc = json.loads(out_ab)
            self.assertEqual(ab_doc["benchmark_state"], "Abandoned")
            self.assertNotIn("state", ab_doc)
        with db.open_db() as conn:
            with db.transaction(conn):
                conn.execute(
                    "DELETE FROM Jobs WHERE job_id IN ('j_acc_c1', 'j_acc_c2', 'j_acc_c3')"
                )
                conn.execute(
                    "UPDATE Candidates SET abandoned_reason = NULL WHERE id = 3"
                )

        # Legacy `--state` flag on candidate search must exit 2 (INVALID_ARGS).
        self.assertEqual(
            self._run_hc("candidate", "search", "--state", "Unbenchmarked")[0],
            2,
        )

        self.assertEqual(
            (len(self._parse_jsonl(self._run_hc("measurement", "search")[1])),
             len(
                 self._parse_jsonl(
                     self._run_hc("decision", "search", "--id", "1",
                                  "--candidate", "2")[1])),
             len(
                 self._parse_jsonl(
                     self._run_hc("job", "search", "--status",
                                  "Succeeded")[1]))),
            (2, 1, 1),
        )

        # Custom filter / local-file errors must fail fast without settling/polling jobs.
        with mock.patch.object(jobs_ops,
                               "settle_campaign_jobs") as settle_mock:
            for bad_syntax in (
                ("candidate", "search", "--diff-base", "champion"),
                ("candidate", "search", "--benchmark-state", "Untested"),
                ("candidate", "search", "--accuracy-state", "Passed"),
                ("hypothesis", "search", "--target-canonical-op", "badformat"),
                ("hypothesis", "search", "--target-relayout-edge",
                 "null->null"),
                ("hypothesis", "search", "--profile",
                 str(self.base / "p.json")),
                ("hypothesis", "search", "--roofline",
                 str(self.base / "missing_rf.json"), "--profile",
                 str(self.base / "missing_p.json")),
            ):
                with self.subTest(bad_syntax=bad_syntax):
                    self.assertNotEqual(self._run_hc(*bad_syntax)[0], 0)
            settle_mock.assert_not_called()

        # Nonexistent IDs / FKs must fail rather than returning empty JSONL.
        for bad_fk in (
            ("candidate", "search", "--id", "999"),
            ("decision", "search", "--id", "999"),
        ):
            with self.subTest(bad_fk=bad_fk):
                self.assertNotEqual(self._run_hc(*bad_fk)[0], 0)

        # `status` reloads campaign after settlement and stays pinned to one WAL snapshot.
        settled = False
        mutated = False
        saw_in_tx = False

        def mutate_during_settle(conn, **_kw):
            nonlocal settled
            settled = True
            with db.open_db() as wconn, db.transaction(wconn):
                wconn.execute(
                    "UPDATE Campaigns SET num_consecutive_barren_rounds = 1 WHERE id = 1"
                )
            return []

        real_get_open = campaign_ops.get_open_round

        def close_round_mid_snapshot(conn, cid):
            nonlocal mutated, saw_in_tx
            if settled and not mutated:
                mutated = True
                saw_in_tx = conn.in_transaction
                with db.open_db() as wconn, db.transaction(wconn):
                    wconn.execute(
                        "UPDATE Rounds SET state = 'Barren' WHERE id = 1")
                    wconn.execute(
                        "UPDATE Campaigns SET num_consecutive_barren_rounds = 2 WHERE id = 1"
                    )
            return real_get_open(conn, cid)

        with mock.patch.object(
                jobs_ops,
                "settle_campaign_jobs",
                side_effect=mutate_during_settle,
        ), mock.patch.object(
                campaign_ops,
                "get_open_round",
                side_effect=close_round_mid_snapshot,
        ):
            rc_snap, out_snap = self._run_hc("status")
        self.assertEqual(rc_snap, 0)
        self.assertEqual((mutated, saw_in_tx), (True, True))
        snap = json.loads(out_snap)
        self.assertEqual(
            (snap["stopping_rule_progress"]["num_consecutive_barren_rounds"],
             snap["open_round_id"]),
            (1, 1),
        )

        # Read-only candidate resolution (`status`, `get-protocol`, `candidate search`)
        # continues to work after `campaign close` for post-climb verification sweeps.
        self.assertEqual(self._run_hc("campaign", "close")[0], 0)
        rc_cst, out_cst = self._run_hc("status")
        rc_cpr, out_cpr = self._run_hc("campaign", "get-protocol")
        rc_ccand, out_ccand = self._run_hc("candidate", "search", "--id", "2",
                                           "--diff-base", "initial")
        self.assertEqual((rc_cst, rc_cpr, rc_ccand), (0, 0, 0))
        self.assertEqual(json.loads(out_cst)["campaign_state"], "Closed")
        self.assertIn("execution_spec", json.loads(out_cpr))
        closed_cand2 = self._parse_jsonl(out_ccand)[0]
        self.assertEqual(closed_cand2["id"], 2)
        self.assertIn("+TILE_M = 256", str(closed_cand2["code_diff"]))

    def test_get_status_readonly_matches_without_settling(self) -> None:
        self._anchor_with_job_and_open_round()
        rc_st, out_st = self._run_hc("status")
        self.assertEqual(rc_st, 0)
        expected = json.loads(out_st)

        conn = db.connect_readonly()
        self.assertIsNotNone(conn)
        try:
            with mock.patch.object(jobs_ops, "settle_campaign_jobs") as settle:
                self.assertIsNone(
                    status_ops.get_status_readonly(
                        conn, run_id="20261110T170000Z-ffffffffffff"))
                actual = status_ops.get_status_readonly(conn,
                                                        run_id=self.run_id)
                settle.assert_not_called()
        finally:
            conn.close()
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
