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
"""Minimal unit tests for `campaign set-baseline` and `round close`."""

from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import sqlite3
import unittest
from unittest import mock

from framework import jsonio
from framework.hc import (campaign_ops, constants, db, decisions, jobs_ops,
                          paths, round_ops, telemetry)
from framework.tests.hc import _helpers, test_jobs_ops


class TestBaselineAndRoundClose(test_jobs_ops.LocalHcJobsTestCase):
    """Tests `campaign set-baseline`, `round close` promotion, and stopping rules."""

    def test_set_baseline_path_hypothesis_promotion_and_target_met(
            self) -> None:
        protocol_json = self.base / "protocol_target.json"
        protocol_cfg = _helpers.make_protocol_cfg(is_micro=False)
        protocol_cfg["target_improvement_percent"] = 10.0
        jsonio.write_json(protocol_json, protocol_cfg)

        self.assertEqual(
            self._run_hc("campaign", "open", str(self.camp_json),
                         str(protocol_json), "--code-dir",
                         str(self.code_dir))[0],
            0,
        )
        self.assertNotEqual(
            self._run_hc("campaign", "set-baseline", "1")[0], 0)

        self.assertEqual(
            self._run_hc("e2e-benchmark", "submit", "--candidate", "1")[0], 0)
        self.assertEqual(
            self._run_hc("accuracy", "submit", "--candidate", "1")[0], 0)
        self._wait_all_settled()

        rc_base, out_base = self._run_hc("campaign", "set-baseline", "1")
        self.assertEqual(rc_base, 0)
        self.assertAlmostEqual(
            json.loads(out_base)["accuracy_relative_to"], 0.85)

        # Round 1: under-replicated c2 implements h1, h1 is refuted, and round close emits Invalid.
        self.assertEqual(self._run_hc("round", "open")[0], 0)
        hyp_path = self._write_hyp()
        self.assertEqual(
            self._run_hc("hypothesis", "add", str(hyp_path))[0], 0)
        self.assertEqual(
            self._run_hc("hypothesis", "add", str(hyp_path))[0], 0)

        wid1, wt1 = self._prepare_wt("1")
        jsonio.write_json(
            wt1 / "__flags.json",
            {"env": {
                "HC_TEST_TOK_S": "1060.0",
                "HC_TEST_REPS": "1"
            }},
        )
        self.assertEqual(
            self._run_hc("candidate", "propose", "--worktree", wid1,
                         "--hypotheses", "1", "--innovation", "c2",
                         "--short-innovation", "c2")[0],
            0,
        )
        self.assertEqual(
            self._run_hc("e2e-benchmark", "submit", "--candidate", "2")[0], 0)
        self._wait_all_settled()
        self.assertEqual(
            self._run_hc("hypothesis", "refute", "1", "Under-replicated")[0],
            0)

        _, out_r1 = self._run_hc("round", "close", "2")
        self.assertEqual(json.loads(out_r1)["outcome"], "Barren")
        with db.open_db() as conn:
            dec_r1 = conn.execute("SELECT verdict FROM Decisions").fetchone()
            self.assertEqual(dec_r1["verdict"], "Invalid")

        # Round 2: c3 stacked on c2; if paired champion job fails, no stale-baseline Decision is emitted.
        self.assertEqual(self._run_hc("round", "open")[0], 0)
        wid2, wt2 = self._prepare_wt("2")
        jsonio.write_json(
            wt2 / "__flags.json",
            {
                "env": {
                    "HC_TEST_TOK_S": "1150.0",
                    "HC_TEST_REPS": "2",
                    "HC_TEST_ACC": "0.848",
                }
            },
        )
        self.assertEqual(
            self._run_hc("candidate", "propose", "--worktree", wid2,
                         "--hypotheses", "2", "--innovation", "c3",
                         "--short-innovation", "c3")[0],
            0,
        )
        self.assertEqual(
            self._run_hc("candidate", "abandon", "2", "under-replicated")[0],
            0)
        self.assertNotEqual(self._run_hc("round", "close", "2")[0], 0)

        with mock.patch.dict(os.environ, {"HC_TEST_FAIL_SWEEP": "1"}):
            self.assertEqual(
                self._run_hc("e2e-benchmark", "submit", "--candidate", "1",
                             "--trial", "ab_fail")[0], 0)
        self.assertEqual(
            self._run_hc("e2e-benchmark", "submit", "--candidate", "3",
                         "--trial", "ab_fail")[0], 0)
        self._wait_all_settled()
        _, out_r2_barren = self._run_hc("round", "close", "3")
        self.assertEqual(json.loads(out_r2_barren)["outcome"], "Barren")
        with db.open_db() as conn:
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM Decisions").fetchone()[0],
                1,
            )

        # Round 3: standalone E2E + accuracy on c3 -> promotes [1, 2] and triggers TargetMet.
        self.assertEqual(self._run_hc("round", "open")[0], 0)
        self.assertEqual(
            self._run_hc("e2e-benchmark", "submit", "--candidate", "3")[0], 0)
        self._wait_all_settled()
        self.assertEqual(
            self._run_hc("accuracy", "submit", "--candidate", "3")[0], 0)
        self._wait_all_settled()

        _, out_r3 = self._run_hc("round", "close", "3")
        r3_doc = json.loads(out_r3)
        self.assertEqual(r3_doc["outcome"], "Progressed")
        self.assertEqual(r3_doc["promoted_hypotheses"], [1, 2])
        self.assertEqual(r3_doc["stopping_rule_triggered"], "TargetMet")
        self.assertEqual(r3_doc["campaign_state"], "Closed")

    def test_plateau_and_max_rounds_stopping_rules(self) -> None:
        with db.open_db() as conn:
            self.assertEqual(
                round_ops._evaluate_stopping_rule(
                    conn,
                    protocol_row={
                        "target_improvement_percent": None,
                        "max_barren_rounds": 2,
                        "max_rounds": 5,
                    },
                    protocol_cells=[],
                    entry_baseline_id=1,
                    current_baseline_id=1,
                    closed_round_number=2,
                    barren_streak=2,
                ),
                constants.CloseReason.PLATEAU,
            )
            self.assertEqual(
                round_ops._evaluate_stopping_rule(
                    conn,
                    protocol_row={
                        "target_improvement_percent": None,
                        "max_barren_rounds": 5,
                        "max_rounds": 3,
                    },
                    protocol_cells=[],
                    entry_baseline_id=1,
                    current_baseline_id=1,
                    closed_round_number=3,
                    barren_streak=1,
                ),
                constants.CloseReason.MAX_ROUNDS,
            )

    def test_concurrent_open_and_set_baseline_in_flight_guard(self) -> None:
        # Concurrent `campaign open` on the same run_id creates exactly one campaign
        # (call `campaign_ops.open_campaign` directly so threads don't race `redirect_stdout`).
        def try_open(_idx: int) -> str:
            with db.open_db() as c_open:
                try:
                    campaign_ops.open_campaign(
                        c_open,
                        run_id=self.run_id,
                        workspace=self.workspace,
                        campaign_config_path=self.camp_json,
                        protocol_config_path=self.proto_json,
                        code_dir=self.code_dir,
                        microbenchmark_protocol_path=self.micro_json,
                        telem=telemetry.TelemetryBuffer(run_id=self.run_id),
                    )
                    return "ok"
                except constants.InvalidStateError:
                    return "rejected"

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = sorted(pool.map(try_open, range(2)))
        self.assertEqual(outcomes, ["ok", "rejected"])
        with db.open_db() as conn:
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM Campaigns").fetchone()[0],
                1)

        # Seed a baseline Measurement + Accuracy job so `set-baseline` would not
        # fail early on missing baseline artifacts, and verify the in-flight check
        # executes while holding SQLite's `BEGIN IMMEDIATE` write lock.
        with db.open_db() as conn, db.transaction(conn):
            conn.execute(
                "INSERT INTO Measurements (trial, subject, protocol, env_image) "
                "VALUES ('t_base', 1, 1, 'img')")
            db.exec_query(conn,
                          "insert_job",
                          job_id="job-20261118000010-111111",
                          round=None,
                          candidate=1,
                          protocol=1,
                          trial="t_race",
                          kind="E2E_Benchmark",
                          baseline_candidate=None,
                          baseline_measurement=None,
                          accuracy_value=None,
                          passed_accuracy=None,
                          status="Dispatched")

        saw_in_tx = False
        blocked_concurrent_writer = False
        real_exec_query = db.exec_query
        db_file = str(db.paths.get_campaign_db_path())

        def spy_exec_query(conn, name, /, **params):
            nonlocal saw_in_tx, blocked_concurrent_writer
            if name == "list_candidate_in_flight_e2e_or_accuracy_jobs":
                saw_in_tx = conn.in_transaction
                probe = sqlite3.connect(db_file,
                                        timeout=0.05,
                                        isolation_level=None)
                try:
                    probe.execute("PRAGMA busy_timeout = 50")
                    try:
                        probe.execute("BEGIN IMMEDIATE")
                        probe.execute("ROLLBACK")
                    except sqlite3.OperationalError:
                        blocked_concurrent_writer = True
                finally:
                    probe.close()
            return real_exec_query(conn, name, **params)

        with mock.patch.object(jobs_ops,
                               "settle_campaign_jobs",
                               return_value=[]), mock.patch.object(
                                   db,
                                   "exec_query",
                                   side_effect=spy_exec_query):
            rc = self._run_hc("campaign", "set-baseline", "1")[0]
        self.assertEqual(rc, 1)
        self.assertIn("while jobs remain Dispatched", self._last_stderr)
        self.assertEqual((saw_in_tx, blocked_concurrent_writer), (True, True))

    def test_submit_toctou_and_close_cas_guards(self) -> None:
        self.assertEqual(
            self._run_hc("campaign", "open", str(self.camp_json),
                         str(self.proto_json), "--code-dir",
                         str(self.code_dir), "--microbenchmark-protocol",
                         str(self.micro_json))[0], 0)
        self._anchor_campaign()
        self.assertEqual(self._run_hc("round", "open")[0], 0)
        wid, wt_dir = self._prepare_wt("1")
        (wt_dir / "model.py").write_text("X = 2\n", encoding="utf-8")
        self.assertEqual(
            self._run_hc("candidate", "propose", "--worktree", wid,
                         "--innovation", "c2", "--short-innovation", "c2")[0],
            0)

        # `_record_dispatched_job` cancels and rejects on E2E trial conflict,
        # replaced microbenchmark protocol, or closed round/campaign.
        cancelled: list[str] = []
        with db.open_db() as conn, mock.patch.object(
                jobs_ops,
                "_best_effort_cancel_unrecorded_job",
                side_effect=lambda **kw: cancelled.append(kw["job_id"])):
            telem = telemetry.TelemetryBuffer(run_id=self.run_id,
                                              campaign_id=1,
                                              round_id=1)

            def _record(jid: str, kind: str, pid: int, tr: str) -> None:
                jobs_ops._record_dispatched_job(
                    conn,
                    telem=telem,
                    run_id=self.run_id,
                    workspace=self.workspace,
                    profile="tpu-v6e-8",
                    campaign_id=1,
                    round_id=1,
                    job_id=jid,
                    kind=kind,
                    candidate_id=2,
                    protocol_id=pid,
                    trial=tr,
                    patch_sha="p",
                )

            _record("sweep_20261118000011_aaaaaa", "E2E_Benchmark", 1, "t1")
            for jid, kind, pid, tr in (
                ("sweep_20261118000012_bbbbbb", "E2E_Benchmark", 1, "t2"),
                ("job-20261118000013-cccccc", "Microbenchmark", 999, "tm"),
            ):
                with self.assertRaises(constants.InvalidStateError):
                    _record(jid, kind, pid, tr)

            # Concurrent `round close` caught via re-check inside BEGIN IMMEDIATE.
            def close_mid_settle(c, **_kw):
                with db.transaction(c):
                    c.execute(
                        "UPDATE Rounds SET state = 'Barren' WHERE id = 1")
                return []

            with mock.patch.object(jobs_ops,
                                   "settle_campaign_jobs",
                                   side_effect=close_mid_settle):
                self.assertEqual(self._run_hc("round", "close")[0], 1)

            # Submitting into the now-closed round cancels and raises.
            with self.assertRaises(constants.InvalidStateError):
                _record("job-20261118000014-dddddd", "Microbenchmark", 2,
                        "tm2")
            self.assertEqual(
                cancelled,
                [
                    "sweep_20261118000012_bbbbbb",
                    "job-20261118000013-cccccc",
                    "job-20261118000014-dddddd",
                ],
            )

            # `campaign close` marks state='Closed' BEFORE cancelling live jobs, and rejects duplicate close.
            seen_states: list[str] = []

            def spy_cancel(c, cid, *_a, **_kw):
                seen_states.append(
                    str(
                        c.execute("SELECT state FROM Campaigns WHERE id = ?",
                                  (cid, )).fetchone()["state"]))
                return []

            with mock.patch.object(campaign_ops,
                                   "cancel_dispatched_jobs",
                                   side_effect=spy_cancel):
                campaign_ops.finalize_campaign_close(
                    conn,
                    campaign_id=1,
                    workspace=self.workspace,
                    run_id=self.run_id,
                    close_reason="Manual",
                    telem=telem,
                )
            self.assertEqual(seen_states, ["Closed"])
            with self.assertRaises(constants.InvalidStateError):
                campaign_ops.finalize_campaign_close(
                    conn,
                    campaign_id=1,
                    workspace=self.workspace,
                    run_id=self.run_id,
                    close_reason="Aborted",
                    telem=telem,
                )

    def test_set_baseline_imports_summary_and_accuracy(self) -> None:
        proto_cfg = _helpers.make_protocol_cfg(is_micro=False)
        proto_cfg["execution_spec"]["base_server_args"] = (
            "--max-model-len 32768 --enable-prefix-caching --port 8000")
        proto_path = self.base / "proto_import.json"
        jsonio.write_json(proto_path, proto_cfg)
        self.assertEqual(
            self._run_hc("campaign", "open", str(self.camp_json),
                         str(proto_path), "--code-dir", str(self.code_dir))[0],
            0,
        )

        # Under-replicated imported summary fails and rolls back cleanly.
        bad_summary = self.base / "underrep_summary.json"
        jsonio.write_json(
            bad_summary,
            {
                "status":
                "ok",
                "environment": {
                    "image": proto_cfg["execution_spec"]["image"]
                },
                "cells": [{
                    "prefill":
                    1024,
                    "decode":
                    1024,
                    "concurrency":
                    16,
                    "status":
                    "ok",
                    "replicates": [{
                        "replicate": 1,
                        "output_tokens_per_s": 1000.0
                    }],
                }],
            },
        )
        self.assertNotEqual(
            self._run_hc("campaign", "set-baseline", "1", "--summary",
                         str(bad_summary), "--accuracy-score", "0.825")[0],
            0,
        )
        with db.open_db() as conn:
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM Measurements").fetchone()
                [0],
                0,
            )
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM Jobs").fetchone()[0], 0)
        self.assertFalse(
            (paths.get_campaign_root(1) / "imported_baseline").exists())

        # Summary with mismatched image is rejected and rolled back.
        wrong_img_summary = self.base / "wrong_img_summary.json"
        jsonio.write_json(
            wrong_img_summary,
            {
                "status":
                "ok",
                "environment": {
                    "image": "gcr.io/other/wrong:v9"
                },
                "cells": [{
                    "prefill":
                    1024,
                    "decode":
                    1024,
                    "concurrency":
                    16,
                    "status":
                    "ok",
                    "replicates": [
                        {
                            "replicate": 1,
                            "output_tokens_per_s": 1000.0
                        },
                        {
                            "replicate": 2,
                            "output_tokens_per_s": 1000.0
                        },
                    ],
                }],
            },
        )
        self.assertNotEqual(
            self._run_hc("campaign", "set-baseline", "1", "--summary",
                         str(wrong_img_summary), "--accuracy-score",
                         "0.825")[0],
            0,
        )
        self.assertIn("does not match protocol execution_spec.image",
                      self._last_stderr)
        self.assertFalse(
            (paths.get_campaign_root(1) / "imported_baseline").exists())

        # Valid imported summary + recorded accuracy score activates campaign with 0 live jobs.
        good_summary = self.base / "baseline_summary.json"
        jsonio.write_json(
            good_summary,
            {
                "status":
                "ok",
                "environment": {
                    "image": proto_cfg["execution_spec"]["image"],
                    "engine_version": "0.10.0",
                },
                "cells": [{
                    "prefill":
                    1024,
                    "decode":
                    1024,
                    "concurrency":
                    16,
                    "status":
                    "ok",
                    "replicates": [
                        {
                            "replicate": 1,
                            "output_tokens_per_s": 1000.0
                        },
                        {
                            "replicate": 2,
                            "output_tokens_per_s": 1000.0
                        },
                    ],
                }],
            },
        )
        rc_imp, out_imp = self._run_hc("campaign",
                                       "set-baseline", "1", "--summary",
                                       str(good_summary), "--accuracy-score",
                                       "0.825")
        self.assertEqual(rc_imp, 0, msg=self._last_stderr)
        imp_doc = json.loads(out_imp)
        self.assertEqual(imp_doc["state"], "Active")
        self.assertAlmostEqual(imp_doc["accuracy_relative_to"], 0.825)
        self.assertEqual(imp_doc["entry_baseline"], 1)
        self.assertEqual(
            imp_doc["imported"],
            {
                "benchmark_summary": str(good_summary.resolve()),
                "accuracy_summary": None,
                "accuracy_score": 0.825,
            },
        )

        rc_st, out_st = self._run_hc("status")
        self.assertEqual(rc_st, 0)
        st_doc = json.loads(out_st)
        self.assertEqual(st_doc["campaign_state"], "Active")
        self.assertAlmostEqual(
            st_doc["protocol"]["accuracy_gate"]["relative_to"], 0.825)

        # Also verify --accuracy-summary path in a fresh campaign (and mutual exclusion).
        self.assertEqual(self._run_hc("campaign", "close")[0], 0)
        shutil.rmtree(self.workspace / "worktrees", ignore_errors=True)
        self.assertEqual(
            self._run_hc("campaign", "open", str(self.camp_json),
                         str(proto_path), "--code-dir", str(self.code_dir))[0],
            0,
        )
        acc_summary = self.base / "acc_summary.json"
        jsonio.write_json(
            acc_summary,
            {
                "status": "ok",
                "scores": {
                    "mmlu_pro/exact_match,custom-extract": 0.75
                },
            },
        )
        self.assertNotEqual(
            self._run_hc("campaign", "set-baseline", "2", "--summary",
                         str(good_summary), "--accuracy-score", "0.75",
                         "--accuracy-summary", str(acc_summary))[0],
            0,
        )
        # Seed an earlier lower-scoring unanchored accuracy run on candidate 2 so
        # set-baseline re-scores it as failed while anchoring on the newer 0.75 import;
        # the anchored champion must still report Accuracy_Passed (not Accuracy_Failed).
        with db.open_db() as conn, db.transaction(conn):
            conn.execute(
                "INSERT INTO Jobs (job_id, round, candidate, protocol, kind, "
                "accuracy_value, passed_accuracy, status) "
                "VALUES ('j_pre_anchor_low', NULL, 2, 2, 'Accuracy', 0.60, NULL, 'Succeeded')"
            )
        rc_imp2, out_imp2 = self._run_hc("campaign", "set-baseline", "2",
                                         "--summary", str(good_summary),
                                         "--accuracy-summary",
                                         str(acc_summary))
        self.assertEqual(rc_imp2, 0, msg=self._last_stderr)
        self.assertAlmostEqual(
            json.loads(out_imp2)["accuracy_relative_to"], 0.75)
        rc_cs, out_cs = self._run_hc("candidate", "search", "--id", "2")
        self.assertEqual(rc_cs, 0, msg=self._last_stderr)
        self.assertEqual(
            json.loads(out_cs)["accuracy_state"], "Accuracy_Passed")

    @staticmethod
    def _seed_e2e_measurement(
        conn,
        *,
        trial: str,
        candidate: int,
        value: float,
        round_id: int | None = None,
        job_id: str | None = None,
    ) -> int:
        with db.transaction(conn):
            cur = conn.execute(
                "INSERT INTO Measurements (trial, subject, protocol, env_image) "
                "VALUES (?, ?, 1, 'img')",
                (trial, candidate),
            )
            mid = int(cur.lastrowid)
            conn.execute(
                "INSERT INTO Measurement_Metrics "
                "(measurement_id, cell_id, metric_name, value, n) "
                "VALUES (?, 1, 'output_tokens_per_s', ?, 2)",
                (mid, value),
            )
            if job_id is not None:
                conn.execute(
                    "INSERT INTO Jobs (job_id, round, candidate, protocol, trial, kind, "
                    "measurement, status) VALUES "
                    "(?, ?, ?, 1, ?, 'E2E_Benchmark', ?, 'Succeeded')",
                    (job_id, round_id, candidate, trial, mid),
                )
        return mid

    def _open_round_with_c2_and_c3(self) -> None:
        proto_cfg = jsonio.load_json(self.proto_json)
        proto_cfg["max_barren_rounds"] = 10
        proto_cfg["max_rounds"] = 10
        jsonio.write_json(self.proto_json, proto_cfg)
        self._open_anchored_round_with_c2()
        wid3, wt3 = self._prepare_wt("1")
        jsonio.write_json(wt3 / "__flags.json",
                          {"env": {
                              "HC_TEST_TOK_S": "1060.0"
                          }})
        self.assertEqual(
            self._run_hc("candidate", "propose", "--worktree", wid3,
                         "--innovation", "c3", "--short-innovation", "c3")[0],
            0,
        )

    def test_round_close_cancels_remaining_jobs_and_enforces_decoupled_matrix(
            self) -> None:
        self._open_round_with_c2_and_c3()

        # Barren `round close` cancels still-Dispatched parallel Accuracy + E2E jobs.
        with mock.patch.dict(os.environ, {"HC_TEST_SLEEP_S": "30"}):
            rc_acc, out_acc = self._run_hc("accuracy", "submit", "--candidate",
                                           "2")
            rc_e2e, out_e2e = self._run_hc("e2e-benchmark", "submit",
                                           "--candidate", "3")
        self.assertEqual((rc_acc, rc_e2e), (0, 0))
        acc_id, e2e_id = json.loads(out_acc)["job_id"], json.loads(
            out_e2e)["job_id"]

        rc_barren, out_barren = self._run_hc("round", "close")
        self.assertEqual(rc_barren, 0, msg=self._last_stderr)
        barren_doc = json.loads(out_barren)
        self.assertEqual(
            (barren_doc["outcome"], barren_doc["campaign_state"]),
            ("Barren", "Active"),
        )
        self.assertIn(acc_id, barren_doc["cancelled_jobs"])
        self.assertIn(e2e_id, barren_doc["cancelled_jobs"])
        with db.open_db() as conn:
            statuses = dict(
                conn.execute(
                    "SELECT job_id, status FROM Jobs WHERE job_id IN (?, ?)",
                    (acc_id, e2e_id),
                ).fetchall())
            for jid in (acc_id, e2e_id):
                self.assertNotEqual(statuses[jid], "Dispatched")

            camp = conn.execute(
                "SELECT * FROM Campaigns WHERE id = 1").fetchone()
            cur_base = int(camp["current_baseline"])
            p_row, p_cells = campaign_ops.load_protocol_and_cells(conn, 1)
            telem = telemetry.TelemetryBuffer(run_id=self.run_id,
                                              campaign_id=1)
            win_mid = self._seed_e2e_measurement(conn,
                                                 trial="c2_win",
                                                 candidate=2,
                                                 value=1050.0,
                                                 round_id=1,
                                                 job_id="j_c2_win")
            decisions.record_decision_if_needed(
                conn,
                campaign_id=1,
                round_id=1,
                is_e2e=True,
                subject_measurement_id=win_mid,
                reference_measurement_id=cur_base,
                protocol_row=p_row,
                protocol_cells=p_cells,
                telem=telem,
            )

            # Table-driven decoupled close matrix: (label, need_open, setup_fn, cand, expect_err, expect_out).
            def _exec(sql: str, params: tuple = ()) -> None:
                with db.transaction(conn):
                    conn.execute(sql, params)

            def _seed_viable_c3() -> None:
                _exec(
                    "UPDATE Jobs SET status = 'Cancelled' WHERE job_id = 'j_e2e1_pair'"
                )
                v_mid = self._seed_e2e_measurement(conn,
                                                   trial="te3_viable",
                                                   candidate=3,
                                                   value=1012.0)
                decisions.record_decision_if_needed(
                    conn,
                    campaign_id=1,
                    round_id=5,
                    is_e2e=True,
                    subject_measurement_id=v_mid,
                    reference_measurement_id=cur_base,
                    protocol_row=p_row,
                    protocol_cells=p_cells,
                    telem=telem,
                )

            cases = (
                ("win_acc_in_flight", True, lambda: _exec(
                    "INSERT INTO Jobs (job_id, round, candidate, protocol, kind, status) "
                    "VALUES ('j_acc_flight', 2, 2, 1, 'Accuracy', 'Dispatched')"
                ), "2", True, None),
                ("win_acc_unchecked", False, lambda: _exec(
                    "UPDATE Jobs SET status = 'Failed' WHERE job_id = 'j_acc_flight'"
                ), "2", False, "Barren"),
                ("win_acc_failed", True, lambda: _exec(
                    "INSERT INTO Jobs (job_id, round, candidate, protocol, kind, "
                    "accuracy_value, passed_accuracy, status) VALUES "
                    "('j_acc_fail', 3, 2, 1, 'Accuracy', 0.60, 0, 'Succeeded')"
                ), "2", False, "Barren"),
                ("unbenchmarked_acc_passed", True, lambda: _exec(
                    "INSERT INTO Jobs (job_id, round, candidate, protocol, kind, "
                    "accuracy_value, passed_accuracy, status) VALUES "
                    "('j_acc3_pass', 4, 3, 1, 'Accuracy', 0.85, 1, 'Succeeded')"
                ), "3", False, "Barren"),
                ("e2e_own_in_flight_acc_passed", True, lambda: _exec(
                    "INSERT INTO Jobs (job_id, round, candidate, protocol, trial, kind, status) "
                    "VALUES ('j_e2e3_own', 5, 3, 1, 'te3_own', 'E2E_Benchmark', 'Dispatched')"
                ), "3", True, None),
                ("e2e_paired_in_flight_acc_passed", False, lambda: (
                    _exec(
                        "UPDATE Jobs SET status = 'Succeeded' WHERE job_id = 'j_e2e3_own'"
                    ),
                    _exec(
                        "INSERT INTO Jobs (job_id, round, candidate, protocol, trial, kind, status) "
                        "VALUES ('j_e2e1_pair', 5, 1, 1, 'te3_own', 'E2E_Benchmark', 'Dispatched')"
                    ),
                ), "3", True, None),
                ("e2e_viable_acc_passed", False, _seed_viable_c3, "3", False,
                 "Barren"),
                ("win_acc_passed_progressed", True, lambda: _exec(
                    "INSERT INTO Jobs (job_id, round, candidate, protocol, kind, "
                    "accuracy_value, passed_accuracy, status) VALUES "
                    "('j_acc2_pass', 6, 2, 1, 'Accuracy', 0.85, 1, 'Succeeded')"
                ), "2", False, "Progressed"),
            )
            for label, need_open, setup_fn, cand, expect_err, expect_out in cases:
                with self.subTest(case=label):
                    if need_open:
                        self.assertEqual(self._run_hc("round", "open")[0], 0)
                    setup_fn()
                    if expect_err:
                        with mock.patch.object(jobs_ops,
                                               "settle_campaign_jobs"):
                            self.assertNotEqual(
                                self._run_hc("round", "close", cand)[0], 0)
                    else:
                        rc, out = self._run_hc("round", "close", cand)
                        self.assertEqual(rc, 0, msg=self._last_stderr)
                        self.assertEqual(
                            json.loads(out)["outcome"], expect_out)

    def test_late_and_reused_trial_settlement_round_attribution(self) -> None:
        self._open_round_with_c2_and_c3()
        self.assertEqual(self._run_hc("round", "close")[0], 0)
        self.assertEqual(self._run_hc("round", "open")[0], 0)
        telem = telemetry.TelemetryBuffer(run_id=self.run_id, campaign_id=1)

        with db.open_db() as conn:
            # Late-settling closed-round E2E job stamps its original round (1), not open round (2).
            late_mid = self._seed_e2e_measurement(conn,
                                                  trial="late_r1",
                                                  candidate=2,
                                                  value=1050.0,
                                                  round_id=1,
                                                  job_id="j_late_r1")
            camp = conn.execute(
                "SELECT * FROM Campaigns WHERE id = 1").fetchone()
            jobs_ops._emit_decisions_for_settled_trial(
                conn,
                campaign_row=camp,
                trial="late_r1",
                protocol_id=1,
                kind="E2E_Benchmark",
                telem=telem,
            )
            dec_late = conn.execute(
                "SELECT round, verdict FROM Decisions WHERE subject_measurement = ?",
                (late_mid, ),
            ).fetchone()
            self.assertEqual((int(dec_late["round"]), dec_late["verdict"]),
                             (1, "Win"))

            # Promote c2, open round 3: stale round-1 E2E trial is skipped against new champion,
            # while reused trial with a round-1 Failed job + open-round Succeeded job emits Win.
            with db.transaction(conn):
                conn.execute(
                    "INSERT INTO Jobs (job_id, round, candidate, protocol, kind, "
                    "accuracy_value, passed_accuracy, status) VALUES "
                    "('j_acc2_ok', 2, 2, 1, 'Accuracy', 0.85, 1, 'Succeeded')")
            self.assertEqual(self._run_hc("round", "close", "2")[0], 0)
            self.assertEqual(self._run_hc("round", "open")[0], 0)
            camp_after = conn.execute(
                "SELECT * FROM Campaigns WHERE id = 1").fetchone()

            stale_mid = self._seed_e2e_measurement(conn,
                                                   trial="stale_r1",
                                                   candidate=3,
                                                   value=1080.0,
                                                   round_id=1,
                                                   job_id="j_stale_r1")
            with db.transaction(conn):
                conn.execute(
                    "INSERT INTO Jobs (job_id, round, candidate, protocol, trial, kind, "
                    "measurement, status) VALUES "
                    "('j_reused_r1_fail', 1, 3, 1, 'reused_tr', 'E2E_Benchmark', NULL, 'Failed')"
                )
            reused_mid = self._seed_e2e_measurement(conn,
                                                    trial="reused_tr",
                                                    candidate=3,
                                                    value=1200.0,
                                                    round_id=3,
                                                    job_id="j_reused_r3_ok")

            jobs_ops._emit_decisions_for_settled_trial(
                conn,
                campaign_row=camp_after,
                trial="stale_r1",
                protocol_id=1,
                kind="E2E_Benchmark",
                telem=telem,
            )
            self.assertIsNone(
                conn.execute(
                    "SELECT 1 FROM Decisions WHERE subject_measurement = ?",
                    (stale_mid, ),
                ).fetchone())
            jobs_ops._emit_decisions_for_settled_trial(
                conn,
                campaign_row=camp_after,
                trial="reused_tr",
                protocol_id=1,
                kind="E2E_Benchmark",
                telem=telem,
            )
            dec_reused = conn.execute(
                "SELECT round, verdict FROM Decisions WHERE subject_measurement = ?",
                (reused_mid, ),
            ).fetchone()
            self.assertIsNotNone(dec_reused)
            self.assertEqual((int(dec_reused["round"]), dec_reused["verdict"]),
                             (3, "Win"))


if __name__ == "__main__":
    unittest.main()
