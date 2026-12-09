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
"""Unit tests for `framework.hc.git_ops`."""

from __future__ import annotations

import hashlib
import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest
from typing import Sequence
from unittest import mock

from framework.hc import constants, git_ops

Path = pathlib.Path


def _wt(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


class TestGitOps(unittest.TestCase):
    """Tests for bare repo init, worktree pool, hygiene, candidate DAG, and merges."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.home, self.ws, self.code_dir = (self.base / "h", self.base / "ws",
                                             self.base / "src_in")
        for d in (self.home, self.ws, self.code_dir):
            d.mkdir()
        p = mock.patch.dict(os.environ,
                            {"TPU_AGENT_SUITE_HOME": str(self.home)})
        p.start()
        self.addCleanup(p.stop)

    def _propose(
        self,
        cid: int,
        wid: str,
        init_sha: str,
        cand_id: int | None = None,
        *,
        keep: bool = False,
        workspace: Path | None = None,
    ) -> dict:
        ws = workspace or self.ws
        res = git_ops.propose_candidate_commit(cid,
                                               ws,
                                               wid,
                                               init_sha,
                                               message="c")
        if cand_id is not None:
            git_ops.pin_candidate_ref(cid, cand_id, res["sha"])
            git_ops.finalize_worktree_after_propose(
                cid,
                wid,
                cand_id,
                res["sha"],
                res["tree_sha"],
                res["worktree_path"],
                keep=keep,
            )
        return res

    def _prep(
        self,
        cid: int,
        parents: Sequence[str],
        ids: Sequence[int] | None = None,
        *,
        worktree_id: str | None = None,
        discard: bool = False,
        workspace: Path | None = None,
    ) -> dict:
        return git_ops.prepare_worktree(
            cid,
            workspace or self.ws,
            parents,
            parent_ids=ids,
            worktree_id=worktree_id,
            discard=discard,
        )

    def test_init_hygiene_and_workspace_subpaths(self) -> None:
        _wt(self.code_dir / "model.py", "x = 1\n")
        (self.code_dir / ".git").mkdir()
        _wt(self.code_dir / ".git/HEAD", "ref: refs/heads/main\n")

        info = git_ops.init_campaign_repo(1, self.code_dir, self.ws)
        git_ops.pin_candidate_ref(1, 1, info["sha"])
        # Init is read-only on `--code-dir` and creates no editable worktree.
        self.assertTrue((self.code_dir / ".git/HEAD").is_file())
        self.assertFalse((self.code_dir / constants.FLAGS_FILENAME).exists())
        self.assertFalse((self.ws / "src").exists())
        self.assertFalse((self.ws / git_ops.WORKTREES_SUBDIR).exists())

        prep = self._prep(1, [info["sha"]], [1])
        self.assertEqual((prep["worktree"], prep["reused"]), ("wt-1", False))
        wt_dir = git_ops.get_worktree_dir(self.ws, "wt-1")
        state = git_ops.read_worktree_state(1, "wt-1")
        self.assertIs(state.available, False)
        self.assertEqual(state.worktree_path, str(wt_dir.resolve()))
        self.assertFalse((wt_dir / ".git").exists())
        self.assertEqual(
            ((wt_dir / constants.FLAGS_FILENAME).read_text(encoding="utf-8"),
             info["patch_sha"], state.prepared_tree_sha,
             git_ops.read_flags_from_commit(1, info["sha"])),
            ("{}\n", hashlib.sha256(b"").hexdigest(), info["tree_sha"], {}),
        )
        proc = subprocess.run(["git", "rev-parse", "--git-dir"],
                              cwd=wt_dir,
                              capture_output=True,
                              check=False)
        self.assertNotEqual(proc.returncode, 0)

        (wt_dir / "weights.bin").write_bytes(b"\x00\x01\n=======\n\x00")
        _wt(wt_dir / "README.rst", "Install\n=======\nRun pip.\n")
        git_ops.verify_worktree_hygiene(
            wt_dir, conflicted_paths=["weights.bin", "README.rst"])

        _wt(wt_dir / "model.py",
            "<<<<<<< HEAD\nx = 1\n=======\nx = 2\n>>>>>>> b\n")
        git_ops.verify_worktree_hygiene(wt_dir)
        with self.assertRaises(constants.ValidationError):
            git_ops.verify_worktree_hygiene(wt_dir,
                                            conflicted_paths=["model.py"])

        _wt(wt_dir / "model.py", "x = 2\n")
        outside = self.base / "secret.txt"
        _wt(outside, "secret")
        (wt_dir / "escape_link").symlink_to(outside)
        with self.assertRaises(constants.ValidationError):
            git_ops.verify_worktree_hygiene(wt_dir)
        (wt_dir / "escape_link").unlink()

        ws_sym_wt = self.base / "ws_sym_wt"
        ws_sym_wt.mkdir()
        (ws_sym_wt / git_ops.WORKTREES_SUBDIR).symlink_to(self.code_dir)
        code_in_wt = self.ws / git_ops.WORKTREES_SUBDIR / "nested_code"
        code_in_wt.mkdir(parents=True)
        for cid, bad_code, bad_ws in (
            (20, self.code_dir, ws_sym_wt),
            (21, self.code_dir, self.code_dir / "nested"),
            (22, code_in_wt, self.ws),
        ):
            with self.assertRaises(constants.ValidationError):
                git_ops.init_campaign_repo(cid, bad_code, bad_ws)
        self.assertTrue((self.code_dir / ".git").is_dir())

    def test_candidate_dag_diffs_discard_and_merges(self) -> None:
        ops_t = "def op_top():\n    return {t}\n\n\ndef op_bottom():\n    return {b}\n"
        _wt(self.code_dir / "ops.py", ops_t.format(t=1, b=2))
        for name, body in (("cfg.py", "TILE = 64\n"), ("keep.py", "K = 1\n"),
                           ("old.py", "DEAD = 1\n"), ("mod_del.py",
                                                      "M = 1\n")):
            _wt(self.code_dir / name, body)
        (self.code_dir / "blob.bin").write_bytes(b"\x00\x01")
        c1 = git_ops.init_campaign_repo(2, self.code_dir, self.ws)
        git_ops.pin_candidate_ref(2, 1, c1["sha"])
        self._prep(2, [c1["sha"]], [1])
        wt1, patch_path = (git_ops.get_worktree_dir(self.ws, "wt-1"),
                           self.base / "c.patch")

        # c2 (flags-only): worktree_state stays at c1 (available=False) until finalize.
        _wt(wt1 / constants.FLAGS_FILENAME,
            '{"env": {"XLA_FLAGS": "--xla_a=true"}}\n')
        c2 = self._propose(2, "wt-1", c1["sha"])
        st_pre = git_ops.read_worktree_state(2, "wt-1")
        self.assertEqual((st_pre.staged_parents, st_pre.available),
                         ((c1["sha"], ), False))
        git_ops.pin_candidate_ref(2, 2, c2["sha"])
        git_ops.finalize_worktree_after_propose(2,
                                                "wt-1",
                                                2,
                                                c2["sha"],
                                                c2["tree_sha"],
                                                c2["worktree_path"],
                                                keep=True)
        self.assertIs(git_ops.read_worktree_state(2, "wt-1").available, False)
        self.assertIsNone(
            git_ops.export_code_patch(2, c1["sha"], c2["sha"], patch_path))
        self.assertNotEqual(git_ops.compute_patch_sha(2, c1["sha"], c2["sha"]),
                            c1["patch_sha"])
        code_d, flags_d = git_ops.compute_candidate_diffs(
            2, c1["sha"], c2["sha"])
        self.assertTrue(code_d == "" and "XLA_FLAGS" in flags_d)

        # c3 (Branch A chained on c2 via keep=True): code + `.gitignore`-matched file + deletions.
        _wt(wt1 / "ops.py", ops_t.format(t=10, b=2))
        _wt(wt1 / "cfg.py", "TILE = 128\n")
        _wt(wt1 / ".gitignore", "ignored_kernel.py\n")
        _wt(wt1 / "ignored_kernel.py", "IK = 1\n")
        for victim in ("old.py", "mod_del.py", "blob.bin"):
            (wt1 / victim).unlink()
        c3 = self._propose(2, "wt-1", c1["sha"], cand_id=3)
        self.assertIs(git_ops.read_worktree_state(2, "wt-1").available, True)
        self.assertEqual(
            git_ops.export_code_patch(2, c1["sha"], c3["sha"], patch_path),
            patch_path)
        ptxt = patch_path.read_text(encoding="utf-8")
        self.assertTrue("ignored_kernel.py" in ptxt
                        and constants.FLAGS_FILENAME not in ptxt)
        self.assertEqual(
            git_ops.compute_candidate_diffs(2, c2["sha"], c3["sha"])[1], "")

        # Dirty check blocks explicit prepare; --discard requires --worktree and works from transient cwd.
        _wt(wt1 / "ignored_kernel.py", "IK = 9\n")
        self.assertTrue(
            git_ops.worktree_has_uncommitted_changes(2, self.ws, "wt-1"))
        transient = wt1 / "transient_dir"
        transient.mkdir()
        _wt(transient / "scratch.txt", "tmp\n")
        with self.assertRaises(constants.ValidationError):
            self._prep(2, [c1["sha"]], [1], discard=True)
        with self.assertRaises(constants.InvalidStateError):
            self._prep(2, [c1["sha"]], [1], worktree_id="wt-1")
        keep_mtime, prev_cwd = (wt1 / "keep.py").stat().st_mtime_ns, Path.cwd()
        os.chdir(transient)
        try:
            prep = self._prep(2, [c1["sha"]], [1],
                              worktree_id="wt-1",
                              discard=True)
        finally:
            os.chdir(prev_cwd)
        self.assertFalse(prep["has_conflicts"] or transient.exists()
                         or (wt1 / "ignored_kernel.py").exists())
        self.assertEqual((wt1 / "keep.py").stat().st_mtime_ns, keep_mtime)
        for bad_parents in ([], [c1["sha"], c1["sha"]], ["a", "b", "c"]):
            with self.assertRaises(constants.ValidationError):
                self._prep(2, bad_parents)

        # Binary and file/directory conflicts fail before allocating any new slot.
        (wt1 / "blob.bin").write_bytes(b"\x00\x02")
        c_bin = self._propose(2, "wt-1", c1["sha"])
        with self.assertRaisesRegex(constants.GitOperationError, "binary"):
            self._prep(2, [c_bin["sha"], c3["sha"]])
        self.assertEqual(git_ops._list_allocated_worktree_ids(2), ["wt-1"])
        self._prep(2, [c1["sha"]], [1], worktree_id="wt-1", discard=True)
        (wt1 / "cfg.py").unlink()
        (wt1 / "cfg.py").mkdir()
        _wt(wt1 / "cfg.py/nested.py", "X = 1\n")
        c_dir = self._propose(2, "wt-1", c1["sha"])
        with self.assertRaisesRegex(constants.GitOperationError,
                                    "file/directory"):
            self._prep(2, [c_dir["sha"], c3["sha"]])
        self.assertEqual(git_ops._list_allocated_worktree_ids(2), ["wt-1"])

        # c4 (Branch B from c1) -> 2-parent merge with c3 -> resolve -> c5 + lineage queries.
        self._prep(2, [c1["sha"]], [1], worktree_id="wt-1", discard=True)
        _wt(wt1 / "ops.py", ops_t.format(t=1, b=20))
        _wt(wt1 / "cfg.py", "TILE = 256\n")
        _wt(wt1 / "mod_del.py", "M = 2\n")
        c4 = self._propose(2, "wt-1", c1["sha"], cand_id=4)

        merge_res = self._prep(2, [c4["sha"], c3["sha"]], [4, 3])
        self.assertEqual((merge_res["worktree"], merge_res["reused"]),
                         ("wt-1", True))
        self.assertTrue(merge_res["has_conflicts"])
        self.assertEqual(
            git_ops.read_worktree_state(2, "wt-1").conflicted_paths,
            ("cfg.py", "mod_del.py"))
        self.assertFalse((wt1 / "old.py").exists()
                         or (wt1 / "blob.bin").exists())
        self.assertIn("(deleted)",
                      (wt1 / "mod_del.py").read_text(encoding="utf-8"))
        m_ops = (wt1 / "ops.py").read_text(encoding="utf-8")
        self.assertTrue("return 10" in m_ops and "return 20" in m_ops
                        and "<<<<<<<" not in m_ops)
        self.assertIn("<<<<<<< ", (wt1 / "cfg.py").read_text(encoding="utf-8"))
        with self.assertRaises(constants.ValidationError):
            self._propose(2, "wt-1", c1["sha"])
        self.assertIs(git_ops.read_worktree_state(2, "wt-1").available, False)

        _wt(wt1 / "cfg.py", "TILE = 512\n")
        (wt1 / "mod_del.py").unlink()
        c5 = self._propose(2, "wt-1", c1["sha"], cand_id=5)
        self.assertEqual(c5["staged_parent_ids"], [4, 3])
        self.assertEqual(
            git_ops.read_worktree_state(2, "wt-1").conflicted_paths, ())
        self.assertEqual(
            [
                git_ops.is_ancestor(2, a, c5["sha"])
                for a in (c1["sha"], c3["sha"], c4["sha"])
            ] + [git_ops.is_ancestor(2, c3["sha"], c4["sha"])],
            [True, True, True, False],
        )
        self.assertEqual(
            (git_ops.candidates_on_path(2, c1["sha"], c5["sha"]),
             git_ops.candidates_on_path(2, c4["sha"], c5["sha"]),
             git_ops.candidates_on_path(2, c5["sha"], c5["sha"])),
            ([2, 3, 4, 5], [2, 3, 5], []),
        )

    def _init_simple_repo(self, cid: int = 3) -> dict:
        _wt(self.code_dir / "model.py", "X = 1\n")
        c1 = git_ops.init_campaign_repo(cid, self.code_dir, self.ws)
        git_ops.pin_candidate_ref(cid, 1, c1["sha"])
        return c1

    def _release(self, cid: int, wid: str, cand_id: int, info: dict,
                 path: str | Path) -> None:
        git_ops.finalize_worktree_after_propose(cid, wid, cand_id, info["sha"],
                                                info["tree_sha"], path)

    def test_worktree_pool_validation_and_reuse(self) -> None:
        c1 = self._init_simple_repo(3)

        for bad_wid in ("wt-0", "wt-01", "../wt-1", "foo", ""):
            with self.assertRaises(constants.ValidationError):
                git_ops.validate_worktree_id(bad_wid)
        for fn in (
                lambda: git_ops.read_worktree_state(3, "wt-99"),
                lambda: self._prep(3, [c1["sha"]], [1], worktree_id="wt-99"),
                lambda: self._propose(3, "wt-99", c1["sha"]),
        ):
            with self.assertRaises(constants.NotFoundError):
                fn()
        self.assertFalse(git_ops.get_worktree_meta_dir(3, "wt-99").exists())

        # Clean checked-out slot is never reused (no thinking race).
        p1 = self._prep(3, [c1["sha"]], [1])
        p2 = self._prep(3, [c1["sha"]], [1])
        self.assertTrue(git_ops.get_worktrees_lock_path(3).is_file())
        self.assertEqual(
            git_ops.get_worktrees_meta_root(3).name, "hc-worktrees")
        subprocess.run(
            [
                "git",
                f"--git-dir={git_ops.get_worktrees_lock_path(3).parent}",
                "worktree",
                "prune",
            ],
            check=True,
            capture_output=True,
        )
        self.assertTrue(git_ops.get_worktree_state_path(3, "wt-1").is_file())
        self.assertEqual((p1["worktree"], p1["reused"]), ("wt-1", False))
        self.assertEqual((p2["worktree"], p2["reused"]), ("wt-2", False))
        with self.assertRaises(constants.InvalidStateError):
            self._prep(3, [c1["sha"]], [1], worktree_id="wt-1")

        # Release wt-1 at c1 and wt-2 at c2; propose on available slot fails.
        self._release(3, "wt-1", 1, c1, p1["worktree_path"])
        with self.assertRaises(constants.InvalidStateError):
            self._propose(3, "wt-1", c1["sha"])
        wt2 = Path(p2["worktree_path"])
        _wt(wt2 / "model.py", "X = 2\n")
        c2 = self._propose(3, "wt-2", c1["sha"], cand_id=2)

        # Reuse prefers slot matching p1, then tie-breaks by smallest N.
        p_match = self._prep(3, [c2["sha"]], [2])
        self.assertEqual((p_match["worktree"], p_match["reused"]),
                         ("wt-2", True))
        _wt(wt2 / "model.py", "X = 3\n")
        self._propose(3, "wt-2", c1["sha"], cand_id=3)
        p_tie = self._prep(3, [c2["sha"]], [2])
        self.assertEqual((p_tie["worktree"], p_tie["reused"]), ("wt-1", True))

    def test_worktree_pool_skips_dirty_missing_corrupt_and_reclaims(
            self) -> None:
        c1 = self._init_simple_repo(4)
        p1 = self._prep(4, [c1["sha"]], [1])
        p2 = self._prep(4, [c1["sha"]], [1])
        wt1, wt2 = Path(p1["worktree_path"]), Path(p2["worktree_path"])
        self._release(4, "wt-1", 1, c1, wt1)
        self._release(4, "wt-2", 1, c1, wt2)

        # Dirty, missing, or corrupt available slots are skipped (not wiped).
        _wt(wt1 / "untracked.txt", "keep me\n")
        shutil.rmtree(wt2)
        p3 = self._prep(4, [c1["sha"]], [1])
        self.assertEqual((p3["worktree"], p3["reused"]), ("wt-3", False))
        self.assertEqual((wt1 / "untracked.txt").read_text(encoding="utf-8"),
                         "keep me\n")
        _wt(git_ops.get_worktree_state_path(4, "wt-2"), "{corrupt")
        self._release(4, "wt-3", 1, c1, p3["worktree_path"])
        self.assertEqual(self._prep(4, [c1["sha"]], [1])["worktree"], "wt-3")
        with self.assertRaises(constants.GitOperationError):
            self._prep(4, [c1["sha"]], [1], worktree_id="wt-2")
        self.assertEqual(
            self._prep(4, [c1["sha"]], [1], worktree_id="wt-2",
                       discard=True)["worktree"],
            "wt-2",
        )

        # Explicit --worktree --discard reclaims dirty slot; symlink/file targets still fail.
        reclaimed = self._prep(4, [c1["sha"]], [1],
                               worktree_id="wt-1",
                               discard=True)
        self.assertEqual((reclaimed["worktree"], reclaimed["reused"]),
                         ("wt-1", True))
        self.assertFalse((wt1 / "untracked.txt").exists())

        outside_dir = self.base / "outside_dir"
        outside_dir.mkdir()
        ws_bad = self.base / "ws_bad"
        ws_bad.mkdir()
        (ws_bad / "worktrees").symlink_to(outside_dir)
        shutil.rmtree(wt1)
        for make_bad, target_ws in (
            (lambda: wt1.symlink_to(outside_dir), self.ws),
            (lambda: _wt(wt1, "regular file\n"), self.ws),
            (lambda: None, ws_bad),
        ):
            make_bad()
            with self.assertRaises(constants.ValidationError):
                self._prep(4, [c1["sha"]], [1],
                           worktree_id="wt-1",
                           discard=True,
                           workspace=target_ws)
            if wt1.is_symlink() or wt1.is_file():
                wt1.unlink()

    def test_worktree_pool_cross_workspace_isolation(self) -> None:
        c1 = self._init_simple_repo(5)
        p1 = self._prep(5, [c1["sha"]], [1])
        ws2 = self.base / "ws2"
        ws2.mkdir()
        with self.assertRaises(constants.InvalidStateError):
            self._propose(5, "wt-1", c1["sha"], workspace=ws2)
        self._release(5, "wt-1", 1, c1, p1["worktree_path"])
        with self.assertRaises(constants.InvalidStateError):
            self._prep(5, [c1["sha"]], [1], worktree_id="wt-1", workspace=ws2)
        p_ws2 = self._prep(5, [c1["sha"]], [1], workspace=ws2)
        self.assertEqual((p_ws2["worktree"], p_ws2["reused"]), ("wt-2", False))
        rebound = self._prep(5, [c1["sha"]], [1],
                             worktree_id="wt-1",
                             discard=True,
                             workspace=ws2)
        self.assertEqual(rebound["worktree_path"],
                         str((ws2 / "worktrees" / "wt-1").resolve()))

    def test_worktree_pool_rollback_and_nonempty_root_rejection(self) -> None:
        c1 = self._init_simple_repo(6)
        real_run_git = git_ops._run_git

        def fail_read_tree(git_dir, args, **kw):
            if args and args[0] == "read-tree":
                raise constants.GitOperationError("simulated read-tree error")
            return real_run_git(git_dir, args, **kw)

        # Fresh slot failure cleans up both meta dir and worktree dir.
        with mock.patch.object(git_ops, "_run_git",
                               side_effect=fail_read_tree):
            with self.assertRaises(constants.GitOperationError):
                self._prep(6, [c1["sha"]], [1])
        self.assertFalse(git_ops.get_worktree_meta_dir(6, "wt-1").exists())
        self.assertFalse(git_ops.get_worktree_dir(self.ws, "wt-1").exists())

        # Reused available slot failure keeps available=False so half-written state isn't reused.
        p1 = self._prep(6, [c1["sha"]], [1])
        self._release(6, "wt-1", 1, c1, p1["worktree_path"])
        with mock.patch.object(git_ops, "_run_git",
                               side_effect=fail_read_tree):
            with self.assertRaises(constants.GitOperationError):
                self._prep(6, [c1["sha"]], [1], worktree_id="wt-1")
        self.assertIs(git_ops.read_worktree_state(6, "wt-1").available, False)

        # Corrupt --discard failure leaves corrupt state file untouched.
        state_path = git_ops.get_worktree_state_path(6, "wt-1")
        _wt(state_path, "{corrupt")
        with mock.patch.object(git_ops, "_run_git",
                               side_effect=fail_read_tree):
            with self.assertRaises(constants.GitOperationError):
                self._prep(6, [c1["sha"]], [1],
                           worktree_id="wt-1",
                           discard=True)
        self.assertEqual(state_path.read_text(encoding="utf-8"), "{corrupt")

        # Opening a new campaign against a non-empty `<workspace>/worktrees/` fails fast.
        with self.assertRaises(constants.InvalidStateError):
            git_ops.init_campaign_repo(7, self.code_dir, self.ws)
        shutil.rmtree(git_ops.get_worktrees_root(self.ws))
        c_next = git_ops.init_campaign_repo(7, self.code_dir, self.ws)
        self.assertEqual(
            self._prep(7, [c_next["sha"]], [1])["worktree"], "wt-1")

    def test_init_reroots_vllm_plugin_and_patch_applies(self) -> None:
        vllm_repo = self.base / "vllm_torchtpu_src"
        (vllm_repo / "src" / "vllm_torchtpu").mkdir(parents=True)
        (vllm_repo / "tests").mkdir(parents=True)
        _wt(vllm_repo / "src" / "vllm_torchtpu" / "__init__.py", "V = 1\n")
        _wt(vllm_repo / "src" / "vllm_torchtpu" / "attn.py", "TILE = 64\n")
        _wt(vllm_repo / "tests" / "test_attn.py", "assert True\n")
        _wt(vllm_repo / "__flags.json", '{"env": {"ROOT_FLAG": 1}}\n')

        ws = self.base / "ws_vllm"
        ws.mkdir()
        init = git_ops.init_campaign_repo(
            8,
            vllm_repo,
            ws,
            initial_flags={"server_args": ["--max-num-seqs", "32"]},
        )
        self.assertEqual(init["code_prefix"], "src")
        # Only `vllm_torchtpu/` + `__flags.json` land in the repo; --initial-flags wins.
        tree = subprocess.run(
            [
                "git", f"--git-dir={git_ops.paths.get_campaign_git_dir(8)}",
                "ls-tree", "-r", "--name-only", init["sha"]
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        self.assertEqual(
            sorted(tree),
            [
                "__flags.json", "vllm_torchtpu/__init__.py",
                "vllm_torchtpu/attn.py"
            ],
        )
        self.assertEqual(
            git_ops.read_flags_from_commit(8, init["sha"]),
            {"server_args": ["--max-num-seqs", "32"]},
        )

        prep = git_ops.prepare_worktree(8, ws, [init["sha"]], parent_ids=[1])
        wt = Path(prep["worktree_path"])
        _wt(wt / "vllm_torchtpu" / "attn.py", "TILE = 128\n")
        _wt(wt / "__flags.json", '{"server_args": ["--max-num-seqs", "64"]}\n')
        c2 = git_ops.propose_candidate_commit(8, ws, prep["worktree"],
                                              init["sha"])
        code_diff, flags_diff = git_ops.compute_candidate_diffs(
            8, init["sha"], c2["sha"])
        self.assertIn("a/vllm_torchtpu/attn.py", code_diff)
        self.assertNotIn("__flags.json", code_diff)
        self.assertIn("64", flags_diff)

        # The exported patch applies cleanly and idempotently via apply_vllm_patch.sh.
        patch_path = self.base / "cand.patch"
        self.assertEqual(
            git_ops.export_code_patch(8, init["sha"], c2["sha"], patch_path),
            patch_path)
        target_src = self.base / "installed_src"
        shutil.copytree(vllm_repo / "src", target_src)
        applier = (Path(__file__).resolve().parents[3] / "package" /
                   "scripts" / "common" / "vllm_patches" /
                   "apply_vllm_patch.sh")
        for _ in range(2):
            proc = subprocess.run(
                ["bash",
                 str(applier),
                 str(patch_path),
                 str(target_src)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        self.assertEqual(
            (target_src / "vllm_torchtpu" /
             "attn.py").read_text(encoding="utf-8"),
            "TILE = 128\n",
        )

        # Other layouts: --code-dir at the package itself, an explicit probe
        # prefix (good and bad), and a tree with no plugin (imported as-is).
        ws2 = self.base / "ws_pkg"
        ws2.mkdir()
        pkg_init = git_ops.init_campaign_repo(
            9, vllm_repo / "src" / "vllm_torchtpu", ws2)
        self.assertEqual(pkg_init["code_prefix"], ".")
        ws3 = self.base / "ws_prefix"
        ws3.mkdir()
        prefixed = git_ops.init_campaign_repo(10,
                                              vllm_repo,
                                              ws3,
                                              code_prefix="src")
        self.assertEqual(prefixed["code_prefix"], "src")
        # Without --initial-flags the source root's __flags.json is kept (else {}).
        self.assertEqual(git_ops.read_flags_from_commit(10, prefixed["sha"]),
                         {"env": {
                             "ROOT_FLAG": 1
                         }})
        self.assertEqual(git_ops.read_flags_from_commit(9, pkg_init["sha"]),
                         {})
        with self.assertRaises(constants.ValidationError):
            git_ops.init_campaign_repo(11, vllm_repo, ws3, code_prefix="lib")
        self.assertIsNone(
            git_ops.init_campaign_repo(12, self.code_dir, ws3)["code_prefix"])


if __name__ == "__main__":
    unittest.main()
