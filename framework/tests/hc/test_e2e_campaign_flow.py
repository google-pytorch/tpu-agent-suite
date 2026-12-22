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
"""End-to-end CLI smoke test for `runtime.py hc` across campaign lifecycle and search."""

from __future__ import annotations

import json
import time
import unittest

from framework import jsonio
from framework.hc import paths
from framework.tests.hc import test_jobs_ops


class TestEndToEndHillclimberCampaignFlow(test_jobs_ops.LocalHcJobsTestCase):
    """Drives a full campaign from open to TargetMet close purely through `runtime.py hc`."""

    def _hc(self, *args: str) -> str:
        rc, out = self._run_hc(*args)
        self.assertEqual(rc, 0, msg=f"hc {args} failed (rc={rc}): {out}")
        return out

    def _wait_no_dispatched_via_cli(self, timeout_s: float = 12.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if not self._hc("job", "search", "--status", "Dispatched").strip():
                return
            time.sleep(0.1)
        self.fail("Dispatched jobs did not settle within timeout")

    def test_campaign_cli_smoke_to_target_met_champion(self) -> None:
        # 1. Open campaign and anchor baseline via CLI-driven lazy settlement.
        self._hc("campaign", "open", str(self.camp_json), str(self.proto_json),
                 "--code-dir", str(self.code_dir))
        self._hc("e2e-benchmark", "submit", "--candidate", "1")
        self._hc("accuracy", "submit", "--candidate", "1")
        self._wait_no_dispatched_via_cli()
        self.assertEqual(
            json.loads(self._hc("campaign", "set-baseline", "1"))["state"],
            "Active",
        )

        # 2. Single round: propose c2 (+20% speedup >= 15% target), settle, and close -> TargetMet.
        self._hc("round", "open")
        h1 = self._write_hyp("h1.json", target_scope="step")
        self._hc("hypothesis", "add", str(h1))

        wid, wt_dir = self._prepare_wt("1")
        (wt_dir / "model.py").write_text("TILE_M = 256\nTILE_N = 256\n",
                                         encoding="utf-8")
        jsonio.write_json(wt_dir / "__flags.json",
                          {"env": {
                              "HC_TEST_TOK_S": "1200.0"
                          }})
        self._hc("candidate", "propose", "--worktree", wid, "--hypotheses",
                 "1", "--innovation", "ATTN tile", "--short-innovation",
                 "ATTN tile")

        # Dispatch E2E and accuracy in parallel before waiting for settlement.
        self._hc("e2e-benchmark", "submit", "--candidate", "2")
        self._hc("accuracy", "submit", "--candidate", "2")
        self._wait_no_dispatched_via_cli()

        r1 = json.loads(self._hc("round", "close", "2"))
        self.assertEqual(
            (r1["outcome"], r1["champion_after"], r1["promoted_hypotheses"],
             r1["stopping_rule_triggered"], r1["campaign_state"]),
            ("Progressed", 2, [1], "TargetMet", "Closed"),
        )

        # 3. Post-close status, candidate search, and telemetry audit.
        st = json.loads(self._hc("status"))
        self.assertEqual(
            (st["campaign_state"], st["close_reason"], st["champion"]["id"]),
            ("Closed", "TargetMet", 2),
        )
        self.assertAlmostEqual(
            st["stopping_rule_progress"]["improvement_percent"],
            20.0,
            places=3,
        )
        cands = [
            json.loads(line)
            for line in self._hc("candidate", "search").splitlines()
            if line.strip()
        ]
        self.assertEqual(
            [(c["id"], c["benchmark_state"], c["accuracy_state"])
             for c in cands],
            [
                (1, "Promoted", "Accuracy_Passed"),
                (2, "Promoted", "Accuracy_Passed"),
            ],
        )

        event_names = {
            e["event_name"]
            for e in jsonio.read_jsonl(paths.get_campaign_events_log(1))
        }
        expected = {
            "campaign.opened",
            "campaign.baseline_set",
            "round.opened",
            "hypothesis.added",
            "candidate.prepared",
            "candidate.proposed",
            "job.dispatched",
            "job.settled",
            "measurement.recorded",
            "decision.recorded",
            "hypothesis.promoted",
            "round.closed",
            "campaign.closed",
        }
        self.assertTrue(expected.issubset(event_names),
                        f"missing events: {expected - event_names}")


if __name__ == "__main__":
    unittest.main()
