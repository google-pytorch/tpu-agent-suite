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

import json
import os
import unittest
from unittest import mock

from framework import jsonio
from framework.hc import constants, db, round_ops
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


if __name__ == "__main__":
    unittest.main()
