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
"""Minimal unit tests for `framework.hc.decisions` and `framework.hc.candidate_state`."""

from __future__ import annotations

import sqlite3
import unittest
from typing import Any

from framework.hc import candidate_state, constants, db, decisions, telemetry
from framework.tests.hc import _helpers


class TestDecisionsAndStates(_helpers.HcCliTestCase):
    """Tests benchmark verdicts, accuracy gates, and derived candidate states."""

    def test_benchmark_verdicts_and_weighted_geomean(self) -> None:
        proto = dict(
            primary_metric="step_ms",
            primary_metric_direction="minimum",
            min_replicates=2,
            min_win_percentage=2.0,
            noise_floor_percentage=0.5,
            max_cell_regression_percentage=1.5,
        )
        cells = [
            dict(id=10, cell_index=0, weight=3.0),
            dict(id=11, cell_index=1, weight=1.0),
        ]
        ref = {10: (100.0, 2), 11: (200.0, 2)}
        for subj, expected in (
            ({
                10: (95.0, 1),
                11: (190.0, 2)
            }, constants.DecisionVerdict.INVALID),
            ({
                10: (90.0, 2),
                11: (204.0, 2)
            }, constants.DecisionVerdict.INVALID),
            ({
                10: (100.0 / 1.005, 2),
                11: (200.0 / 1.005, 2)
            }, constants.DecisionVerdict.NEUTRAL),
            ({
                10: (100.0 / 1.01, 2),
                11: (200.0 / 1.01, 2)
            }, constants.DecisionVerdict.VIABLE),
            ({
                10: (100.0 / 0.99, 2),
                11: (200.0 / 0.99, 2)
            }, constants.DecisionVerdict.LOSS),
            ({
                10: (100.0 / 1.20, 2),
                11: (200.0, 2)
            }, constants.DecisionVerdict.WIN),
        ):
            ev = decisions.evaluate_benchmark_comparison(
                protocol_row=proto,
                protocol_cells=cells,
                subject_cells=subj,
                reference_cells=ref,
            )
            self.assertEqual(ev.verdict, expected)
        assert ev.weighted_geomean_delta_pct is not None
        self.assertAlmostEqual(ev.weighted_geomean_delta_pct,
                               ((1.20**0.75) - 1.0) * 100.0)

    def test_accuracy_gates(self) -> None:
        gate = dict(
            has_accuracy_gate=1,
            accuracy_gate_comparator="gte",
            accuracy_gate_threshold=-0.015,
            accuracy_gate_is_relative=1,
            accuracy_gate_relative_to=None,
        )
        self.assertIsNone(decisions.evaluate_accuracy_gate(gate, 0.80))
        anchored = {**gate, "accuracy_gate_relative_to": 0.80}
        self.assertTrue(decisions.evaluate_accuracy_gate(anchored, 0.785))
        self.assertFalse(decisions.evaluate_accuracy_gate(anchored, 0.784))
        abs_lte = {
            **anchored,
            "accuracy_gate_comparator": "lte",
            "accuracy_gate_is_relative": 0,
            "accuracy_gate_threshold": 2.5,
        }
        self.assertTrue(decisions.evaluate_accuracy_gate(abs_lte, 2.5))
        self.assertFalse(decisions.evaluate_accuracy_gate(abs_lte, 2.501))

    @staticmethod
    def _meas(conn: sqlite3.Connection, trial: str, subj: int, proto: int,
              cell: int, val: float) -> int:
        with db.transaction(conn):
            cur = conn.execute(
                "INSERT INTO Measurements (trial, subject, protocol, env_image) "
                "VALUES (?, ?, ?, 'img')", (trial, subj, proto))
            mid = int(cur.lastrowid)
            conn.execute(
                "INSERT INTO Measurement_Metrics (measurement_id, cell_id, metric_name, value, n) "
                "VALUES (?, ?, 'output_tokens_per_s', ?, 2)", (mid, cell, val))
        return mid

    @staticmethod
    def _state(conn: sqlite3.Connection, cid: int) -> tuple[str, str, int]:
        camp = conn.execute("SELECT * FROM Campaigns WHERE id = 1").fetchone()
        cand = conn.execute("SELECT * FROM Candidates WHERE id = ?",
                            (cid, )).fetchone()
        b_st, a_st, prior = (
            candidate_state.compute_candidate_state_and_prior_decisions(
                conn, campaign_row=camp, candidate_row=cand))
        return b_st.value, a_st.value, prior

    def _open_ladder_campaign(
        self, conn: sqlite3.Connection, extra_cands: tuple[int, ...] = (2, 3)
    ) -> tuple[int, Any, Any, Any]:
        self.assertEqual(
            self._run_hc("campaign", "open", str(self.camp_json),
                         str(self.proto_json), "--code-dir",
                         str(self.code_dir), "--microbenchmark-protocol",
                         str(self.micro_json))[0],
            0,
        )
        m1 = self._meas(conn, "t0", 1, 1, 1, 1000.0)
        with db.transaction(conn):
            conn.execute(
                "UPDATE Protocols SET accuracy_gate_relative_to = 0.80 WHERE id = 1"
            )
            conn.execute(
                "UPDATE Campaigns SET state = 'Active', champion = 1, "
                "entry_baseline = ?, current_baseline = ? WHERE id = 1",
                (m1, m1))
        self.assertEqual(self._run_hc("round", "open")[0], 0)
        for idx in extra_cands:
            wid, wt_dir = self._prepare_wt("1")
            (wt_dir / "model.py").write_text(f"X = {idx}\n", encoding="utf-8")
            self.assertEqual(
                self._run_hc("candidate", "propose", "--worktree", wid,
                             "--innovation", f"c{idx}", "--short-innovation",
                             f"c{idx}")[0], 0)
        p_row = conn.execute("SELECT * FROM Protocols WHERE id = 1").fetchone()
        p_cells = conn.execute(
            "SELECT * FROM Protocol_Cells WHERE protocol_id = 1").fetchall()
        telem = telemetry.TelemetryBuffer(run_id=self.run_id,
                                          campaign_id=1,
                                          round_id=1)
        return m1, p_row, p_cells, telem

    def test_candidate_state_ladder(self) -> None:
        with db.open_db() as conn:
            m1, p_row, p_cells, telem = self._open_ladder_campaign(conn)
            self.assertEqual(
                (self._state(conn, 1), self._state(conn, 2)),
                (("Promoted", "Accuracy_Unchecked", 0),
                 ("Unbenchmarked", "Accuracy_Unchecked", 0)),
            )

            # Parallel E2E + Accuracy in flight -> Accuracy settles first -> E2E Win.
            with db.transaction(conn):
                conn.execute(
                    "INSERT INTO Jobs (job_id, round, candidate, protocol, trial, kind, status) "
                    "VALUES ('je2_live', 1, 2, 1, 'te2', 'E2E_Benchmark', 'Dispatched'), "
                    "('ja2_live', 1, 2, 1, NULL, 'Accuracy', 'Dispatched')")
            self.assertEqual(self._state(conn, 2),
                             ("E2E_In_Flight", "Accuracy_In_Flight", 0))
            with db.transaction(conn):
                conn.execute(
                    "UPDATE Jobs SET status = 'Succeeded', accuracy_value = 0.80, "
                    "passed_accuracy = 1 WHERE job_id = 'ja2_live'")
            self.assertEqual(self._state(conn, 2),
                             ("E2E_In_Flight", "Accuracy_Passed", 0))
            with db.transaction(conn):
                conn.execute(
                    "UPDATE Jobs SET status = 'Succeeded' WHERE job_id = 'je2_live'"
                )
            m_c2 = self._meas(conn, "te2", 2, 1, 1, 1050.0)
            decisions.record_decision_if_needed(
                conn,
                campaign_id=1,
                round_id=1,
                is_e2e=True,
                subject_measurement_id=m_c2,
                reference_measurement_id=m1,
                protocol_row=p_row,
                protocol_cells=p_cells,
                telem=telem,
            )
            self.assertEqual(self._state(conn, 2),
                             ("E2E_Win", "Accuracy_Passed", 0))

            # Infra-crashed accuracy stays Unchecked; gate failure is Accuracy_Failed
            # and survives champion promotion & Abandonment.
            with db.transaction(conn):
                conn.execute(
                    "INSERT INTO Jobs (job_id, round, candidate, protocol, kind, status) "
                    "VALUES ('ja3_crash', 1, 3, 1, 'Accuracy', 'Failed')")
            self.assertEqual(self._state(conn, 3),
                             ("Unbenchmarked", "Accuracy_Unchecked", 0))
            with db.transaction(conn):
                conn.execute(
                    "INSERT INTO Jobs (job_id, round, candidate, protocol, kind, "
                    "accuracy_value, passed_accuracy, status) "
                    "VALUES ('ja3_fail', 1, 3, 1, 'Accuracy', 0.70, 0, 'Succeeded')"
                )
            m_c3 = self._meas(conn, "te3", 3, 1, 1, 1012.0)
            decisions.record_decision_if_needed(
                conn,
                campaign_id=1,
                round_id=1,
                is_e2e=True,
                subject_measurement_id=m_c3,
                reference_measurement_id=m1,
                protocol_row=p_row,
                protocol_cells=p_cells,
                telem=telem,
            )
            self.assertEqual(self._state(conn, 3),
                             ("E2E_Viable", "Accuracy_Failed", 0))
            with db.transaction(conn):
                conn.execute(
                    "UPDATE Campaigns SET champion = 2, current_baseline = ? WHERE id = 1",
                    (m_c2, ))
            self.assertEqual(self._state(conn, 2),
                             ("Promoted", "Accuracy_Passed", 1))
            self.assertEqual(self._state(conn, 3),
                             ("Unbenchmarked", "Accuracy_Failed", 1))
            self.assertEqual(
                self._run_hc("candidate", "abandon", "3",
                             "failed accuracy")[0], 0)
            self.assertEqual(self._state(conn, 3),
                             ("Abandoned", "Accuracy_Failed", 1))

    def test_orthogonal_benchmark_and_accuracy_combinations(self) -> None:
        with db.open_db() as conn:
            m1, p_row, p_cells, telem = self._open_ladder_campaign(conn)
            mp_row = conn.execute(
                "SELECT * FROM Protocols WHERE id = 2").fetchone()
            mp_cells = conn.execute(
                "SELECT * FROM Protocol_Cells WHERE protocol_id = 2").fetchall(
                )

            def _exec(sql: str) -> None:
                with db.transaction(conn):
                    conn.execute(sql)

            def _add_micro_win() -> None:
                m_ref = self._meas(conn, "tmb2", 1, 2, 2, 100.0)
                m_sub = self._meas(conn, "tmb2", 2, 2, 2, 110.0)
                decisions.record_decision_if_needed(
                    conn,
                    campaign_id=1,
                    round_id=1,
                    is_e2e=False,
                    subject_measurement_id=m_sub,
                    reference_measurement_id=m_ref,
                    protocol_row=mp_row,
                    protocol_cells=mp_cells,
                    telem=telem,
                )

            def _add_e2e_win_with_live_acc() -> None:
                m_c2 = self._meas(conn, "te2", 2, 1, 1, 1120.0)
                decisions.record_decision_if_needed(
                    conn,
                    campaign_id=1,
                    round_id=1,
                    is_e2e=True,
                    subject_measurement_id=m_c2,
                    reference_measurement_id=m1,
                    protocol_row=p_row,
                    protocol_cells=p_cells,
                    telem=telem,
                )
                _exec(
                    "INSERT INTO Jobs (job_id, round, candidate, protocol, kind, status) "
                    "VALUES ('ja2_live2', 1, 2, 1, 'Accuracy', 'Dispatched')")

            def _supersede_c2() -> None:
                wid, wt = self._prepare_wt("1")
                (wt / "model.py").write_text("X = 4\n", encoding="utf-8")
                self.assertEqual(
                    self._run_hc("candidate", "propose", "--worktree", wid,
                                 "--supersedes", "2", "--innovation", "c4",
                                 "--short-innovation", "c4")[0], 0)

            cases = (
                ("acc_in_flight_alone", 2, lambda: _exec(
                    "INSERT INTO Jobs (job_id, round, candidate, protocol, kind, status) "
                    "VALUES ('ja2_live', 1, 2, 1, 'Accuracy', 'Dispatched')"),
                 ("Unbenchmarked", "Accuracy_In_Flight", 0)),
                ("micro_passed_acc_in_flight", 2, _add_micro_win,
                 ("Microbench_Passed", "Accuracy_In_Flight", 0)),
                ("acc_passed_survives_infra_fail", 2, lambda: (
                    _exec(
                        "UPDATE Jobs SET status = 'Succeeded', accuracy_value = 0.85, "
                        "passed_accuracy = 1 WHERE job_id = 'ja2_live'"),
                    _exec(
                        "INSERT INTO Jobs (job_id, round, candidate, protocol, kind, status) "
                        "VALUES ('ja2_crash', 1, 2, 1, 'Accuracy', 'Failed')"),
                ), ("Microbench_Passed", "Accuracy_Passed", 0)),
                ("e2e_win_acc_in_flight", 2, _add_e2e_win_with_live_acc,
                 ("E2E_Win", "Accuracy_In_Flight", 0)),
                ("paired_champ_e2e_in_flight", 2, lambda: (
                    _exec(
                        "UPDATE Jobs SET status = 'Cancelled' WHERE job_id = 'ja2_live2'"
                    ),
                    _exec(
                        "INSERT INTO Jobs (job_id, round, candidate, protocol, trial, kind, status) "
                        "VALUES ('je2_done', 1, 2, 1, 'te2_pair', 'E2E_Benchmark', 'Succeeded'), "
                        "('je1_pair', 1, 1, 1, 'te2_pair', 'E2E_Benchmark', 'Dispatched')"
                    ),
                ), ("E2E_In_Flight", "Accuracy_Passed", 0)),
                ("superseded_keeps_accuracy", 2, _supersede_c2,
                 ("Superseded", "Accuracy_Passed", 0)),
                ("latest_settled_accuracy_wins", 3, lambda: _exec(
                    "INSERT INTO Jobs (job_id, round, candidate, protocol, kind, "
                    "accuracy_value, passed_accuracy, status) VALUES "
                    "('ja3_fail', 1, 3, 1, 'Accuracy', 0.60, 0, 'Succeeded'), "
                    "('ja3_later_pass', 1, 3, 1, 'Accuracy', 0.85, 1, 'Succeeded')"
                ), ("Unbenchmarked", "Accuracy_Passed", 0)),
            )
            for label, cid, setup_fn, expected in cases:
                with self.subTest(case=label):
                    setup_fn()
                    self.assertEqual(self._state(conn, cid), expected)


if __name__ == "__main__":
    unittest.main()
