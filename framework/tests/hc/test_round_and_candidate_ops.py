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
"""Unit tests for rounds, hypotheses, candidates, and qualitative reviews."""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import unittest
from unittest import mock

from framework import jsonio
from framework.hc import constants, db, git_ops, paths
from framework.tests.hc import _helpers


class TestRoundHypothesisCandidateAndReviewOps(_helpers.HcCliTestCase):
    """End-to-end tests for round, hypothesis, candidate, and review commands."""

    def setUp(self) -> None:
        super().setUp()
        self.assertEqual(
            self._run_hc("campaign", "open", str(self.camp_json),
                         str(self.proto_json), "--code-dir",
                         str(self.code_dir))[0], 0)

    def test_rounds_and_hypotheses(self) -> None:
        self.assertNotEqual(self._run_hc("round", "open")[0], 0)
        self._anchor_campaign()

        hyp1 = self._write_hyp(
            "hyp1.json",
            target_scope="canonical_ops",
            target_canonical_ops=[
                dict(layer_kind="decoder", operator="flash_attention")
            ],
            evidence=[
                dict(source_type="xplane",
                     locator="runs/trace.xplane.pb",
                     summary="flash_attention occupies 42% of step time.")
            ],
        )
        self.assertNotEqual(self._run_hc("hypothesis", "add", str(hyp1))[0], 0)

        rc_open, out_open = self._run_hc("round", "open")
        self.assertEqual((rc_open, json.loads(out_open)["round_number"]),
                         (0, 1))
        self.assertNotEqual(self._run_hc("round", "open")[0], 0)

        self.assertEqual(self._run_hc("hypothesis", "add", str(hyp1))[0], 0)
        op_qkv = dict(layer_kind="decoder", operator="qkv_proj")
        op_fa = dict(layer_kind="decoder", operator="flash_attention")
        op_out = dict(layer_kind="decoder", operator="o_proj")
        hyp2 = self._write_hyp(
            "hyp2.json",
            lever_kind="sharding",
            target_scope="redundant_relayout",
            target_relayout_edges=[
                dict(producer=op_qkv, consumer=op_fa),
                dict(producer=op_fa, consumer=op_out),
            ],
        )
        self.assertEqual(self._run_hc("hypothesis", "add", str(hyp2))[0], 0)

        self.assertEqual(
            self._run_hc("hypothesis", "refute", "1", "VREG spills.")[0], 0)
        self.assertNotEqual(
            self._run_hc("hypothesis", "refute", "1", "Overwrite.")[0], 0)

        with db.open_db() as conn:
            with db.transaction(conn):
                conn.execute(
                    "UPDATE Hypotheses SET state = 'Promoted' WHERE id = 2")
            self.assertEqual(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM Hypothesis_Canonical_Ops WHERE hypothesis_id = 1"
                ).fetchone()["c"], 1)
            self.assertEqual(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM Hypothesis_Relayout_Edges WHERE hypothesis_id = 2"
                ).fetchone()["c"], 2)
        self.assertNotEqual(
            self._run_hc("hypothesis", "refute", "2", "Promoted.")[0], 0)

    def test_candidates_lineage_merges_supersedes_abandon_and_reviews(
            self) -> None:
        self._anchor_campaign()
        self.assertEqual(self._run_hc("round", "open")[0], 0)
        hyp_json = self._write_hyp()
        for _ in range(2):
            self.assertEqual(
                self._run_hc("hypothesis", "add", str(hyp_json))[0], 0)
        self.assertEqual(
            self._run_hc("hypothesis", "refute", "2", "Out of VMEM")[0], 0)

        rc_p1, out_p1 = self._run_hc("candidate", "prepare", "1")
        self.assertEqual(rc_p1, 0)
        p1 = json.loads(out_p1)
        self.assertEqual((p1["worktree"], p1["reused"]), ("wt-1", False))
        wt1_file = pathlib.Path(p1["worktree_path"]) / "model.py"
        wt1_file.write_text("TILE_M = 256\nTILE_N = 128\n", encoding="utf-8")

        self.assertNotEqual(
            self._run_hc("candidate", "propose", "--worktree", "wt-1",
                         "--hypotheses", "2", "--innovation", "Refuted",
                         "--short-innovation", "Refuted")[0], 0)
        self.assertIs(git_ops.read_worktree_state(1, "wt-1").available, False)
        rc_c2, out_c2 = self._run_hc("candidate", "propose", "--worktree",
                                     "wt-1", "--hypotheses", "1",
                                     "--innovation", "Set TILE_M = 256.",
                                     "--short-innovation", "Set TILE_M = 256.")
        c2 = json.loads(out_c2)
        self.assertEqual(
            (rc_c2, c2["candidate_id"], c2["worktree"],
             c2["worktree_available"]),
            (0, 2, "wt-1", True),
        )

        rc_p2, out_p2 = self._run_hc("candidate", "prepare", "1")
        p2 = json.loads(out_p2)
        self.assertEqual((rc_p2, p2["worktree"], p2["reused"]),
                         (0, "wt-1", True))
        wt1_file.write_text("TILE_M = 128\nTILE_N = 256\n", encoding="utf-8")
        self.assertEqual(
            self._run_hc("candidate", "propose", "--worktree", "wt-1",
                         "--hypotheses", "1", "--innovation",
                         "Set TILE_N = 256.", "--short-innovation",
                         "Set TILE_N = 256.")[0], 0)

        with db.open_db() as conn, db.transaction(conn):
            conn.execute("UPDATE Rounds SET state = 'Progressed' WHERE id = 1")
            conn.execute("UPDATE Campaigns SET champion = 2 WHERE id = 1")
        self.assertEqual(self._run_hc("round", "open")[0], 0)

        self.assertNotEqual(self._run_hc("candidate", "prepare", "3")[0], 0)
        rc_merge, out_merge = self._run_hc("candidate", "prepare", "2", "3")
        self.assertEqual(rc_merge, 0)
        merge_doc = json.loads(out_merge)
        merge_wt = merge_doc["worktree"]
        if merge_doc["has_conflicts"]:
            (pathlib.Path(merge_doc["worktree_path"]) / "model.py").write_text(
                "TILE_M = 256\nTILE_N = 256\n", encoding="utf-8")

        self.assertNotEqual(
            self._run_hc("candidate", "propose", "--worktree", merge_wt,
                         "--supersedes", "2", "--innovation", "x",
                         "--short-innovation", "x")[0], 0)
        rc_c4, out_c4 = self._run_hc("candidate", "propose", "--worktree",
                                     merge_wt, "--hypotheses", "1",
                                     "--supersedes", "3", "--innovation",
                                     "Merged 256x256.", "--short-innovation",
                                     "Merged 256x256.")
        self.assertEqual(rc_c4, 0)
        c4 = json.loads(out_c4)
        self.assertEqual((c4["candidate_id"], c4["parents"], c4["supersedes"]),
                         (4, [2, 3], 3))

        for bad_cid in ("1", "2", "3"):
            self.assertNotEqual(
                self._run_hc("candidate", "abandon", bad_cid, "nope")[0], 0)
        rc_ab, out_ab = self._run_hc("candidate", "abandon", "4", "Timeout")
        self.assertEqual(rc_ab, 0)
        self.assertEqual(json.loads(out_ab)["benchmark_state"], "Abandoned")
        wid_sup, _ = self._prepare_wt("2")
        self.assertNotEqual(
            self._run_hc("candidate", "propose", "--worktree", wid_sup,
                         "--supersedes", "4", "--innovation", "x",
                         "--short-innovation", "x")[0], 0)

        for bad_rev in (
            ("--candidate", "4", "--approval", "ConditionalPass", "--comments",
             "x", "--conditions", "   "),
            ("--candidate", "4", "--approval", "Pass", "--comments", "x",
             "--conditions", "extra"),
            ("--candidate", "4", "--hypothesis", "1", "--approval", "Pass",
             "--comments", "XOR"),
        ):
            self.assertNotEqual(self._run_hc("review", "add", *bad_rev)[0], 0)

        with mock.patch.dict(
                os.environ,
            {
                "HC_REVIEWER": "critic-subagent",
                "HC_HUMAN_AUTHORED": "0"
            },
        ):
            rc_rev, out_rev = self._run_hc("review", "add", "--candidate", "4",
                                           "--approval", "ConditionalPass",
                                           "--comments", "  " + ("R" * 620),
                                           "--conditions",
                                           "  Verify bf16 numerics.  ")
        self.assertEqual(rc_rev, 0)
        rev = json.loads(out_rev)
        self.assertEqual(
            (rev["reviewer"], rev["human_authored"], len(
                rev["short_comments"]), rev["conditions"]),
            ("critic-subagent", False, constants.MAX_SHORT_LENGTH,
             "Verify bf16 numerics."),
        )

        # Also exercise hypothesis review + human reviewer identity fallback.
        with mock.patch.dict(
                os.environ,
            {
                "HC_HUMAN_AUTHORED": "1",
                "USER": "alice",
                "HC_REVIEWER": "",
                "TPU_AGENT_SUITE_AGENT": "",
                "AGENT_NAME": "",
                "TPU_AGENT_SUITE_HARNESS": "",
            },
        ):
            rc_hrev, out_hrev = self._run_hc("review", "add", "--hypothesis",
                                             "1", "--approval", "Pass",
                                             "--comments",
                                             "Solid roofline grounding.",
                                             "--short-comments",
                                             "Solid grounding.")
        self.assertEqual((rc_hrev, json.loads(out_hrev)["reviewer"]),
                         (0, "alice"))

        events = jsonio.read_jsonl(paths.get_campaign_events_log(1))
        names = [e["event_name"] for e in events]
        for expected in ("round.opened", "hypothesis.added",
                         "hypothesis.refuted", "candidate.prepared",
                         "candidate.proposed", "candidate.superseded",
                         "candidate.abandoned", "review.added"):
            self.assertIn(expected, names)
        for ev_name in ("candidate.prepared", "candidate.proposed"):
            matching = [e for e in events if e["event_name"] == ev_name]
            self.assertTrue(all(e.get("worktree") == "wt-1" for e in matching))

    @staticmethod
    def _ref_exists(campaign_id: int, cand_id: int) -> bool:
        git_dir = paths.get_campaign_git_dir(campaign_id)
        return subprocess.run(
            [
                "git",
                f"--git-dir={git_dir}",
                "show-ref",
                "--verify",
                f"refs/candidates/{cand_id}",
            ],
            capture_output=True,
            check=False,
        ).returncode == 0

    def test_worktree_cli_flags_revalidation_and_unpin(self) -> None:
        self._anchor_campaign()
        self.assertEqual(self._run_hc("round", "open")[0], 0)
        hyp_json = self._write_hyp()
        self.assertEqual(
            self._run_hc("hypothesis", "add", str(hyp_json))[0], 0)

        # `--discard` without `--worktree` fails; `--worktree` on propose is required (exit 2).
        self.assertEqual(
            self._run_hc("candidate", "prepare", "1", "--discard")[0], 1)
        wid, wt_dir = self._prepare_wt("1")
        self.assertEqual(
            self._run_hc("candidate", "propose", "--innovation", "no wt",
                         "--short-innovation", "no wt")[0], 2)

        # Explicit `--worktree` rejects checked-out slot; `--worktree --discard` reclaims it.
        (wt_dir / "scratch.py").write_text("TMP = 1\n", encoding="utf-8")
        self.assertEqual(
            self._run_hc("candidate", "prepare", "1", "--worktree", wid)[0], 1)
        wid_reclaimed, _ = self._prepare_wt("1", worktree=wid, discard=True)
        self.assertEqual(wid_reclaimed, wid)
        self.assertFalse((wt_dir / "scratch.py").exists())

        # `--keep` holds available=False for chained propose.
        (wt_dir / "model.py").write_text("TILE_M = 256\n", encoding="utf-8")
        rc_k, out_k = self._run_hc("candidate", "propose", "--worktree", wid,
                                   "--keep", "--innovation", "k1",
                                   "--short-innovation", "k1")
        self.assertEqual((rc_k, json.loads(out_k)["worktree_available"]),
                         (0, False))
        self.assertIs(git_ops.read_worktree_state(1, wid).available, False)

        # Concurrent hypothesis refutation during git staging is caught inside BEGIN IMMEDIATE.
        real_commit = git_ops.propose_candidate_commit
        refute_rc: int | None = None

        def refute_mid_flight(*args, **kwargs):
            nonlocal refute_rc
            res = real_commit(*args, **kwargs)
            refute_rc = self._run_hc("hypothesis", "refute", "1", "raced")[0]
            return res

        with mock.patch.object(git_ops,
                               "propose_candidate_commit",
                               side_effect=refute_mid_flight):
            rc_raced = self._run_hc("candidate", "propose", "--worktree", wid,
                                    "--hypotheses", "1", "--innovation",
                                    "raced", "--short-innovation", "raced")[0]
        self.assertEqual((refute_rc, rc_raced), (0, 1))
        events = jsonio.read_jsonl(paths.get_campaign_events_log(1))
        self.assertEqual(events[-1]["error_code"], "INVALID_STATE")
        self.assertIs(git_ops.read_worktree_state(1, wid).available, False)

        # Rollback after `pin_candidate_ref` unpins `refs/candidates/<id>` and keeps available=False.
        pinned_before_rollback = False
        with db.open_db() as conn:
            before_count = conn.execute(
                "SELECT COUNT(*) FROM Candidates").fetchone()[0]
        next_cid = before_count + 1

        @contextlib.contextmanager
        def fail_on_commit(conn):
            nonlocal pinned_before_rollback
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                pinned_before_rollback = self._ref_exists(1, next_cid)
                raise RuntimeError("simulated commit failure")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

        with mock.patch.object(db, "transaction", side_effect=fail_on_commit):
            self.assertNotEqual(
                self._run_hc("candidate", "propose", "--worktree", wid,
                             "--innovation", "rollback", "--short-innovation",
                             "rollback")[0], 0)
        self.assertTrue(pinned_before_rollback)
        self.assertFalse(self._ref_exists(1, next_cid))
        self.assertIs(git_ops.read_worktree_state(1, wid).available, False)
        with db.open_db() as conn:
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM Candidates").fetchone()[0],
                before_count)

        # Releasing allows explicit `--worktree <id>` reuse without `--discard`.
        (wt_dir / "model.py").write_text("TILE_M = 512\n", encoding="utf-8")
        rc_rel, out_rel = self._run_hc("candidate", "propose", "--worktree",
                                       wid, "--innovation", "k2",
                                       "--short-innovation", "k2")
        rel_doc = json.loads(out_rel)
        self.assertEqual(
            (rc_rel, rel_doc["parents"], rel_doc["worktree_available"]),
            (0, [2], True),
        )
        self.assertEqual(self._prepare_wt("1", worktree=wid)[0], wid)

        # Closing campaign 1 and opening campaign 2 rejects leftover non-empty `worktrees/`.
        self.assertEqual(self._run_hc("campaign", "close")[0], 0)
        open_args = ("campaign", "open", str(self.camp_json),
                     str(self.proto_json), "--code-dir", str(self.code_dir))
        self.assertEqual(self._run_hc(*open_args)[0], 1)
        shutil.rmtree(git_ops.get_worktrees_root(self.workspace))
        self.assertEqual(self._run_hc(*open_args)[0], 0)

    def test_parallel_worktree_subprocesses(self) -> None:
        self._anchor_campaign()
        self.assertEqual(self._run_hc("round", "open")[0], 0)

        # Seed wt-1 as available=True so wave 1 exercises 1 reused + 1 fresh slot.
        wid, wt_dir = self._prepare_wt("1")
        (wt_dir / "model.py").write_text("TILE_M = 256\n", encoding="utf-8")
        self.assertEqual(
            self._run_hc("candidate", "propose", "--worktree", wid,
                         "--innovation", "seed", "--short-innovation",
                         "seed")[0], 0)

        runtime_script = pathlib.Path(
            __file__).resolve().parents[2] / "runtime.py"
        env = {**os.environ, "TPU_AGENT_SUITE_HOME": str(self.home)}

        def run_sub(*args: str) -> dict:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(runtime_script),
                    "hc",
                    "--workspace",
                    str(self.workspace),
                    *args,
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=
                f"hc {args} failed: stdout={proc.stdout} stderr={proc.stderr}",
            )
            return json.loads(proc.stdout)

        k = 2
        expected_wids = {f"wt-{i}" for i in range(1, k + 1)}
        with concurrent.futures.ThreadPoolExecutor(max_workers=k) as pool:
            preps = list(
                pool.map(lambda _: run_sub("candidate", "prepare", "1"),
                         range(k)))
            self.assertEqual({p["worktree"] for p in preps}, expected_wids)
            self.assertEqual(sum(1 for p in preps if p["reused"]), 1)

            for idx, p in enumerate(preps):
                (pathlib.Path(p["worktree_path"]) /
                 f"worker_{idx}.py").write_text(f"W = {idx}\n",
                                                encoding="utf-8")

            props = list(
                pool.map(
                    lambda item: run_sub(
                        "candidate",
                        "propose",
                        "--worktree",
                        item[1]["worktree"],
                        "--innovation",
                        f"w{item[0]}",
                        "--short-innovation",
                        f"w{item[0]}",
                    ),
                    enumerate(preps),
                ))
            self.assertEqual(len({p["candidate_id"] for p in props}), k)
            for idx, prop in enumerate(props):
                self.assertEqual((prop["parents"], prop["worktree_available"]),
                                 ([1], True))
                self.assertIs(
                    git_ops.read_worktree_state(1, prop["worktree"]).available,
                    True)
                self.assertTrue(self._ref_exists(1, prop["candidate_id"]))
                c_info = json.loads(
                    self._run_hc("candidate", "search", "--id",
                                 str(prop["candidate_id"]), "--diff-base",
                                 "initial")[1])
                self.assertIn(f"worker_{idx}.py", c_info["code_diff"])
                for other in range(k):
                    if other != idx:
                        self.assertNotIn(f"worker_{other}.py",
                                         c_info["code_diff"])

            # Second parallel wave recycles wt-1..wt-k with no extra slot allocated.
            preps2 = list(
                pool.map(lambda _: run_sub("candidate", "prepare", "1"),
                         range(k)))
        self.assertEqual({p["worktree"] for p in preps2}, expected_wids)
        self.assertTrue(all(p["reused"] for p in preps2))
        self.assertFalse(
            git_ops.get_worktree_meta_dir(1, f"wt-{k + 1}").exists())


if __name__ == "__main__":
    unittest.main()
