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
"""Unit tests for the read-only `framework.hc`-backed hillclimb_stop_gate."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_HOOK_PATH = (_REPO_ROOT / "package" / "scripts" / "tpu-agent" /
              "hillclimb_stop_gate.py")
_SPEC = importlib.util.spec_from_file_location("hillclimb_stop_gate",
                                               _HOOK_PATH)
assert _SPEC and _SPEC.loader
gate = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gate)

from framework.hc import db as hc_db  # noqa: E402
from framework.hc import paths as hc_paths  # noqa: E402


def _seed_campaign(
    home: pathlib.Path,
    *,
    run_id: str,
    state: str = "Active",
    round_state: str | None = "Open",
    add_open_hyp: bool = True,
) -> int:
    with mock.patch.dict(os.environ, {"TPU_AGENT_SUITE_HOME": str(home)}):
        conn = hc_db.connect()
        try:
            with hc_db.transaction(conn):
                pid = int(
                    conn.execute(
                        "INSERT INTO Protocols ("
                        "workload_kind, compute_profile, primary_metric, "
                        "primary_metric_unit, primary_metric_direction, "
                        "primary_metric_statistic, min_replicates, "
                        "min_win_percentage, noise_floor_percentage, "
                        "has_accuracy_gate, exec_image) VALUES ("
                        "'inference', 'p', 'output_tokens_per_s', 'tok/s', "
                        "'higher_is_better', 'mean', 1, 1.0, 0.5, 0, "
                        "'img@sha256:" + "0" * 64 + "')").lastrowid)
                cid = int(
                    conn.execute(
                        "INSERT INTO Campaigns ("
                        "name, owner, target_model, engine, accelerator, "
                        "created_at, protocol, initial_version, state) VALUES ("
                        "'c', 'o', 'm', 'vllm', 'tpu7x-8', "
                        "'2026-12-16T00:00:00Z', ?, 0, ?)",
                        (pid, state)).lastrowid)
                cand_id = int(
                    conn.execute(
                        "INSERT INTO Candidates ("
                        "campaign_id, sha, tree_sha, patch_sha, "
                        "short_innovation, innovation) VALUES ("
                        "?, 'a', 'b', 'c', 'init', 'init')",
                        (cid, )).lastrowid)
                conn.execute(
                    "UPDATE Campaigns SET initial_version = ? WHERE id = ?",
                    (cand_id, cid))
                if round_state is not None:
                    rid = int(
                        conn.execute(
                            "INSERT INTO Rounds ("
                            "campaign, round_number, current_champion, state) "
                            "VALUES (?, 1, ?, ?)",
                            (cid, cand_id, round_state)).lastrowid)
                    if add_open_hyp:
                        hc_db.exec_query(
                            conn,
                            "insert_hypothesis",
                            round_created=rid,
                            lever_kind="kernel",
                            target_scope="canonical_ops",
                            short_claim="Fuse RMSNorm",
                            state="Open",
                            claim="Fuse RMSNorm",
                        )
            hc_paths.record_active_campaign(run_id, cid)
            return cid
        finally:
            conn.close()


class TestHillclimbStopGate(unittest.TestCase):
    """Read-only `framework.hc` Stop-gate behavior and cap tests."""

    def test_allows_error_stops_and_runs_without_campaign(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = pathlib.Path(tmp) / "home"
            sdir = pathlib.Path(tmp) / "state"
            sdir.mkdir()
            r_active = "20261216T000000Z-000000000001"
            _seed_campaign(home,
                           run_id=r_active,
                           state="Active",
                           round_state="Open",
                           add_open_hyp=True)
            with mock.patch.dict(os.environ,
                                 {"TPU_AGENT_SUITE_HOME": str(home)}):
                for term in (
                    {
                        "reason": "error"
                    },
                    {
                        "reason": "USER_CANCELED"
                    },
                    {
                        "reason": "TERMINATION_REASON_USER_CANCELED"
                    },
                    {
                        "reason": "TERMINATION_REASON_ERROR"
                    },
                    {
                        "error": "quota exhausted"
                    },
                ):
                    self.assertEqual(
                        gate.evaluate_stop(
                            {
                                "termination": term,
                                "context": {
                                    "run_id": r_active,
                                    "conversation_id": "conv-err",
                                },
                            },
                            state_dir=sdir)["decision"],
                        "allow",
                        msg=f"term={term}",
                    )
                self.assertEqual(
                    gate.evaluate_stop(
                        {
                            "context": {
                                "run_id": "20261216T000000Z-000000000002"
                            }
                        },
                        state_dir=sdir)["decision"],
                    "allow",
                )

    def test_allows_closed_blocked_and_idle_campaigns(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = pathlib.Path(tmp) / "home"
            sdir = pathlib.Path(tmp) / "state"
            sdir.mkdir()
            r_closed = "20261216T000000Z-000000000003"
            r_blocked = "20261216T000000Z-000000000004"
            r_idle = "20261216T000000Z-000000000005"
            _seed_campaign(home, run_id=r_closed, state="Closed")
            _seed_campaign(home, run_id=r_blocked, state="Blocked")
            _seed_campaign(home,
                           run_id=r_idle,
                           state="Active",
                           round_state="Progressed",
                           add_open_hyp=False)
            with mock.patch.dict(os.environ,
                                 {"TPU_AGENT_SUITE_HOME": str(home)}):
                for rid in (r_closed, r_blocked, r_idle):
                    self.assertEqual(
                        gate.evaluate_stop({"context": {
                            "run_id": rid
                        }},
                                           state_dir=sdir)["decision"],
                        "allow",
                        msg=rid,
                    )

    def test_nudges_active_campaign_up_to_cap_without_settling_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = pathlib.Path(tmp) / "home"
            sdir = pathlib.Path(tmp) / "state"
            sdir.mkdir()
            r_active = "20261216T000000Z-000000000006"
            cid = _seed_campaign(home,
                                 run_id=r_active,
                                 state="Active",
                                 round_state="Open",
                                 add_open_hyp=True)
            payload = {
                "context": {
                    "run_id": r_active,
                    "conversation_id": "conv-1",
                }
            }
            with (
                    mock.patch.dict(os.environ,
                                    {"TPU_AGENT_SUITE_HOME": str(home)}),
                    mock.patch(
                        "framework.hc.jobs_ops.settle_campaign_jobs",
                        side_effect=AssertionError("must not settle jobs")),
            ):
                r1 = gate.evaluate_stop(payload, state_dir=sdir)
                r2 = gate.evaluate_stop(payload, state_dir=sdir)
                r3 = gate.evaluate_stop(payload, state_dir=sdir)
            self.assertEqual(r1["decision"], "retry")
            self.assertIn(f"campaign {cid}", r1["reason"])
            self.assertIn("Fuse RMSNorm", r1["reason"])
            self.assertIn("hc round close", r1["reason"])
            self.assertIn("nudge 1 of 2", r1["reason"])
            self.assertEqual(r2["decision"], "retry")
            self.assertIn("nudge 2 of 2", r2["reason"])
            self.assertEqual(r3["decision"], "allow")

            # Between rounds (no Open round, but Open hypotheses remain): still retries
            # and advises `hc round open` rather than closing an open round.
            r_between = "20261216T000000Z-000000000007"
            _seed_campaign(home,
                           run_id=r_between,
                           state="Active",
                           round_state="Progressed",
                           add_open_hyp=True)
            with mock.patch.dict(os.environ,
                                 {"TPU_AGENT_SUITE_HOME": str(home)}):
                rb = gate.evaluate_stop(
                    {
                        "context": {
                            "run_id": r_between,
                            "conversation_id": "conv-between",
                        }
                    },
                    state_dir=sdir)
            self.assertEqual(rb["decision"], "retry")
            self.assertIn("Fuse RMSNorm", rb["reason"])
            self.assertIn("hc round open", rb["reason"])
            self.assertNotIn("closing the open round", rb["reason"])


if __name__ == "__main__":
    unittest.main()
