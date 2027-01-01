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
"""CPU tests for core/forward_run.py and core/cachelocal.py: node prep, compile cache, twin inputs and KV fill.

Run from scripts/workload-microbenchmark/: `python3 -m unittest discover tests`.
"""

import json
import os
import sys
import time
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)


class NodePrep(unittest.TestCase):

    def test_node_prep_prints_only_exports_of_the_run_env(self):
        import subprocess
        import tempfile
        plan = {
            "twin": {
                "env": {
                    "LIBTPU_INIT_ARGS": "--a=1 --b='x y'",
                    "FOO": "bar"
                }
            }
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                         delete=False) as fh:
            json.dump(plan, fh)
        out = subprocess.run([
            sys.executable,
            os.path.join(SCRIPTS, "core", "forward_run.py"), "--steps",
            fh.name, "--node-prep"
        ],
                             capture_output=True,
                             text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = out.stdout.strip().splitlines()
        self.assertTrue(all(line.startswith("export ") for line in lines))
        got = subprocess.run([
            "bash", "-c",
            out.stdout + '\nprintf "%s|%s|%s" "$LIBTPU_INIT_ARGS" '
            '"$WMB_NODE_PREPPED" "$VLLM_CACHE_ROOT"'
        ],
                             capture_output=True,
                             text=True)
        self.assertEqual(got.stdout, "--a=1 --b='x y'|1|/tmp/wmb_cache")


class ForwardCompat(unittest.TestCase):

    def test_unknown_flag_becomes_env(self):
        import argparse

        from core import forward_run
        p = argparse.ArgumentParser()
        p.add_argument("--tensor-parallel-size")
        os.environ.pop("VLLM_DCP_Q_REPLICATE", None)
        argv, notes = forward_run._compat(
            ["--tensor-parallel-size", "8", "--no-dcp-q-replicate"], p)
        self.assertEqual(argv, ["--tensor-parallel-size", "8"])
        self.assertEqual(os.environ.pop("VLLM_DCP_Q_REPLICATE"), "0")
        self.assertEqual(len(notes), 1)

    def test_known_flag_is_kept(self):
        import argparse

        from core import forward_run
        p = argparse.ArgumentParser()
        p.add_argument("--no-dcp-q-replicate", action="store_true")
        self.assertEqual(forward_run._compat(["--no-dcp-q-replicate"], p),
                         (["--no-dcp-q-replicate"], []))

    def test_cache_key_includes_env(self):
        from core import cachelocal
        self.assertNotEqual(
            cachelocal.key("img", ["--a"], {"LIBTPU_INIT_ARGS": "--x"}),
            cachelocal.key("img", ["--a"], {"LIBTPU_INIT_ARGS": "--y"}))


class ReorderThreshold(unittest.TestCase):
    """Verify windows count as decode only when the runner reorders (threshold > 1)."""

    def test_none_and_absent_mean_no_reorder(self):
        from core import forward_run

        class R:
            pass

        r = R()
        self.assertFalse(forward_run._reorders_windows(r))
        r.reorder_batch_threshold = None
        self.assertFalse(forward_run._reorders_windows(r))
        r.reorder_batch_threshold = 1
        self.assertFalse(forward_run._reorders_windows(r))
        r.reorder_batch_threshold = 4
        self.assertTrue(forward_run._reorders_windows(r))


class CachePrune(unittest.TestCase):

    def test_cold_save_keeps_tier3_drops_own_dir_restored_save_the_reverse(
            self):
        import tempfile

        from core import forward_run as fr
        d = tempfile.mkdtemp()
        tcc = os.path.join(d, "torch_compile_cache")
        os.makedirs(os.path.join(tcc, "torch_aot_compile", "a"))
        os.makedirs(os.path.join(d, "tier3", "k"))
        open(os.path.join(d, "tier3", "k", "small.bin"),
             "wb").write(b"0" * 100)
        open(os.path.join(d, "tier3", "k", "big.bin"),
             "wb").write(b"0" * (fr.TIER3_KEEP_BYTES + 1))
        os.makedirs(os.path.join(tcc, "cold1"))  # made by the cold boot
        r1 = fr._prune_for_save(d, set(), restored=False)
        # the next (restored) boot can't load cold1 but can reuse the big Tier-3 executable
        self.assertEqual(
            (r1["compile_dirs_dropped"], r1["tier3_large_dropped"]),
            (["cold1"], 0))
        self.assertTrue(
            os.path.isfile(os.path.join(d, "tier3", "k", "big.bin")))
        before = fr._compile_dirs(d)
        os.makedirs(os.path.join(tcc, "warm1"))  # restored boot's own dir
        r2 = fr._prune_for_save(d, before, restored=True)
        self.assertEqual(r2["tier3_large_dropped"],
                         1)  # warm1 holds those graphs now
        self.assertEqual(sorted(os.listdir(tcc)),
                         ["torch_aot_compile", "warm1"])
        self.assertEqual(os.listdir(os.path.join(d, "tier3", "k")),
                         ["small.bin"])


class CacheParts(unittest.TestCase):

    def test_round_trip_and_old_format(self):
        import hashlib
        import tempfile

        from core import forward_run as fr
        src = tempfile.mkdtemp()
        for i in range(20):
            d = os.path.join(src, f"d{i % 3}")
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, f"f{i}"),
                 "wb").write(os.urandom(1000 * (i + 1)))

        def digest(root):
            return sorted((
                os.path.relpath(os.path.join(r, f), root),
                hashlib.md5(open(os.path.join(r, f), "rb").read()).hexdigest())
                          for r, _, fs in os.walk(root) for f in fs)

        out = tempfile.mktemp(suffix=".tgz")
        fr._save_parts(src, out)
        self.assertNotEqual(open(out, "rb").read(2),
                            b"\x1f\x8b")  # outer tar, not gzip
        dst = tempfile.mkdtemp()
        fr._restore_parts(out, dst)
        self.assertEqual(digest(src), digest(dst))
        old = tempfile.mktemp(suffix=".tgz")
        os.system(f"tar -czf {old} -C {src} .")
        dst2 = tempfile.mkdtemp()
        fr._restore_parts(old, dst2)
        self.assertEqual(digest(src), digest(dst2))

    def test_a_relative_output_path_is_read_from_the_working_directory(self):
        """Saves to a relative path, as a job does with the default `--out`.

        `forward_run.py` passes `wmb_out/wmb/forward/compile_cache.tgz`, which
        is relative to the job's working directory. `_save_parts` must write
        the file there, not under its own temporary directory.
        """
        import tempfile

        from core import forward_run as fr
        src = tempfile.mkdtemp()
        open(os.path.join(src, "f"), "wb").write(os.urandom(1000))
        work = tempfile.mkdtemp()
        os.makedirs(os.path.join(work, "wmb_out", "wmb", "forward"))
        cwd = os.getcwd()
        os.chdir(work)
        try:
            fr._save_parts(src, "wmb_out/wmb/forward/compile_cache.tgz")
        finally:
            os.chdir(cwd)
        self.assertTrue(
            os.path.isfile(
                os.path.join(work, "wmb_out", "wmb", "forward",
                             "compile_cache.tgz")))

    def test_a_failed_save_raises(self):
        """Raises when tar cannot write the output file.

        Before this check, a failed tar went unnoticed, and the job crashed
        later with a less clear error.
        """
        import tempfile

        from core import forward_run as fr
        src = tempfile.mkdtemp()
        open(os.path.join(src, "f"), "wb").write(os.urandom(1000))
        missing = os.path.join(tempfile.mkdtemp(), "no_such_dir", "out.tgz")
        with self.assertRaises(RuntimeError):
            fr._save_parts(src, missing)

    def test_an_empty_cache_saves_an_empty_archive(self):
        """Saves an empty cache directory as an archive with no parts."""
        import tempfile

        from core import forward_run as fr
        out = os.path.join(tempfile.mkdtemp(), "out.tgz")
        fr._save_parts(tempfile.mkdtemp(), out)
        dst = tempfile.mkdtemp()
        fr._restore_parts(out, dst)
        self.assertEqual(os.listdir(dst), [])

    def test_scratch_space_is_private_and_removed(self):
        """Keeps the scratch files in a private temporary directory.

        A fixed path such as `/tmp/wmb_parts_out` raises PermissionError on a
        shared VM when another user already owns it. Both functions must
        create their scratch directory under `tempfile.gettempdir()` and
        remove it when they finish.
        """
        import subprocess
        import tempfile
        from unittest import mock

        from core import forward_run as fr
        src = tempfile.mkdtemp()
        open(os.path.join(src, "f"), "wb").write(os.urandom(1000))
        out = os.path.join(tempfile.mkdtemp(), "out.tgz")
        dst = tempfile.mkdtemp()
        scratch = tempfile.mkdtemp()
        parts = []  # every part archive a tar command writes or reads
        real_popen = subprocess.Popen

        def spy(args, *rest, **kw):
            parts.extend(a for a in args
                         if os.path.isabs(a) and a.endswith("part0.tgz"))
            return real_popen(args, *rest, **kw)

        with mock.patch.object(tempfile, "tempdir", scratch), \
                mock.patch.object(subprocess, "Popen", spy):
            fr._save_parts(src, out)
            self.assertEqual(os.listdir(scratch), [])
            fr._restore_parts(out, dst)
            self.assertEqual(os.listdir(scratch), [])
        self.assertEqual(len(parts), 2)  # one save, one restore
        for p in parts:
            self.assertTrue(p.startswith(scratch + os.sep), p)
        self.assertEqual(os.listdir(dst), ["f"])


class CachePruneGuards(unittest.TestCase):
    """Restored saves: a dir tagged "cold" in the manifest (e.g. from an older tarball) is
    dropped only if this boot flipped keys, and never if a worker reports using it."""

    def _cache(self):
        import json
        import tempfile

        from core import forward_run as fr
        d = tempfile.mkdtemp()
        os.makedirs(os.path.join(d, "torch_compile_cache", "same_hash"))
        json.dump({"same_hash": "cold"}, open(os.path.join(d, fr.MANIFEST),
                                              "w"))
        return d

    def test_no_flip_keeps_cold_dirs(self):
        from core import forward_run as fr
        d = self._cache()
        r = fr._prune_for_save(d, fr._compile_dirs(d),
                               restored=True)  # restored, no new dir
        self.assertEqual(r["compile_dirs_dropped"], [])
        self.assertTrue(
            os.path.isdir(os.path.join(d, "torch_compile_cache", "same_hash")))

    def test_used_dir_is_kept_even_after_a_flip(self):
        from core import forward_run as fr
        d = self._cache()
        before = fr._compile_dirs(d)
        os.makedirs(os.path.join(d, "torch_compile_cache",
                                 "flipped"))  # a flip happened
        r = fr._prune_for_save(d, before, restored=True, used={"same_hash"})
        self.assertEqual(r["compile_dirs_dropped"], [])

    def test_unused_cold_dir_dropped_after_a_flip(self):
        # negative control for the two above: the same setup without the guard's reason drops it
        from core import forward_run as fr
        d = self._cache()
        before = fr._compile_dirs(d)
        os.makedirs(os.path.join(d, "torch_compile_cache", "flipped"))
        r = fr._prune_for_save(d, before, restored=True, used=set())
        self.assertEqual(r["compile_dirs_dropped"], ["same_hash"])


class TwinInputs(unittest.TestCase):
    """forward_run feeds each request real, distinct inputs: a shared zero page table made every
    request read page 0 (decode RPA 2.5x slower than served) and collapsed MoE routing."""
    GROUPS = [{
        "gid": 0,
        "block_size": 1152,
        "is_mamba": True,
        "width": 232,
        "ckpt_window": 4
    }, {
        "gid": 1,
        "block_size": 1152,
        "is_mamba": False,
        "width": 228
    }]

    def test_pages_distinct_nonnull_and_sized(self):
        from core.forward_run import _page_plan
        rows = [[4, 159232], [4, 95498], [16376, 16376 + 30000]]
        pp = _page_plan(rows, self.GROUPS, 4007)
        attn, mamba = pp["tables"][1], pp["tables"][0]
        for (q, sl), row in zip(rows, attn):
            ids = [x for x in row if x]
            self.assertEqual(len(ids), -(-sl // 1152))  # cdiv(seq_len, page)
            self.assertEqual(row[:len(ids)], ids)  # a prefix of the row
            self.assertEqual(len(row), 228)
        for (q, sl), row in zip(rows, mamba):  # state block + 3 checkpoints
            so = (sl - 1) // 1152
            self.assertEqual([j for j, x in enumerate(row) if x],
                             list(range(so, so + 4)))
        every = [
            x for t in pp["tables"].values() for row in t for x in row if x
        ]
        self.assertEqual(len(every),
                         len(set(every)))  # no block shared, any group
        self.assertNotIn(0, every)  # 0 is the null block
        self.assertEqual(pp["used"], len(every))

    def test_kernel_pages_never_alias_another_groups_block(self):
        """j-61d110ab: the attention tables count 128-token kernel pages, the pool hands out
        1152-token blocks (9 kernel pages each) shared with the GDN state; numbering kernel pages
        from 1 put attention KV inside the GDN state blocks (and the output went non-finite)."""
        from core.forward_run import _page_plan
        g = [{
            "gid": 0,
            "block_size": 1152,
            "is_mamba": True,
            "width": 231,
            "ckpt_window": 4
        }, {
            "gid": 1,
            "block_size": 128,
            "is_mamba": False,
            "width": 2052
        }, {
            "gid": 2,
            "block_size": 128,
            "is_mamba": False,
            "width": 2052
        }]
        pp = _page_plan([[4, 159236], [4, 95498]], g, 4007, alloc_block=1152)
        owner = {}
        for gid, rows in pp["tables"].items():
            r_ = 1 if gid == 0 else 9
            for i, row in enumerate(rows):
                ids = [x for x in row if x]
                if gid:
                    self.assertEqual(len(ids), -(- [159236, 95498][i] // 128))
                    self.assertEqual(ids, list(range(ids[0],
                                                     ids[0] + len(ids))))
                    self.assertEqual(ids[0] % 9, 0)  # block-aligned
                for b in {x // r_ for x in ids}:  # pool block of each entry
                    self.assertNotIn(b, owner)  # one owner per pool block
                    owner[b] = (gid, i)
        self.assertNotIn(0, owner)
        self.assertEqual(pp["used"], len(owner))

    def test_kv_pages_never_land_in_another_batchs_state_blocks(self):
        """State blocks come from the top of the pool, KV blocks from the bottom, so a decode
        batch's KV pages never hold what a mixed batch's GDN state wrote (and vice versa)."""
        from core.forward_run import _page_plan
        g = [{
            "gid": 0,
            "block_size": 1152,
            "is_mamba": True,
            "width": 231,
            "ckpt_window": 4
        }, {
            "gid": 1,
            "block_size": 128,
            "is_mamba": False,
            "width": 2052
        }]
        mixed = _page_plan([[4, 118182], [4, 118182], [16376, 72824]],
                           g,
                           4007,
                           alloc_block=1152)
        dec = _page_plan([[4, 118182], [4, 118182]], g, 4007, alloc_block=1152)

        def state(pp):
            return {x for row in pp["tables"][0] for x in row if x}

        def kv(pp):
            return {x // 9 for row in pp["tables"][1] for x in row if x}

        self.assertFalse(kv(dec) & state(mixed))
        self.assertFalse(kv(mixed) & state(dec))
        self.assertTrue(min(state(dec)) > max(kv(mixed)))

    def test_pool_overflow_and_row_width_are_errors(self):
        from core.forward_run import _page_plan
        with self.assertRaises(ValueError):
            _page_plan([[4, 159232]] * 30, self.GROUPS,
                       4007)  # 30 x 139 pages > pool
        with self.assertRaises(ValueError):
            _page_plan([[4, 300000]], self.GROUPS,
                       4007)  # > the row's 228 pages

    def test_a_batch_too_large_for_the_pool_runs_the_decode_rows_that_fit(
            self):
        from core.forward_run import _fit_rows

        # 209 rows planned, 24 blocks a row, 4,558 usable: 189 run, the prefill row kept
        g = [{"gid": 0, "block_size": 16, "is_mamba": False, "width": 24}]
        rows = [[4, 384]] * 208 + [[368, 384]]
        fit = _fit_rows(rows, g, 4559)
        self.assertEqual((len(fit), fit[-1]), (189, [368, 384]))
        with self.assertRaises(
                ValueError):  # fewer than half fit: the error stands
            _fit_rows(rows, g, 24 * 100 + 1)

    def test_dcp_virtual_block(self):
        from core.forward_run import _page_plan
        g = [{"gid": 0, "block_size": 256, "is_mamba": False, "width": 1024}]
        pp = _page_plan([[4, 100000]], g, 10000, dcp=8)
        self.assertEqual(pp["used"], -(-100000 // (256 * 8)))

    def test_positions_and_state_slots(self):
        from core.forward_run import _mamba_slots, _positions
        self.assertEqual(_positions([[4, 100], [1, 7]], 8),
                         [96, 97, 98, 99, 6, 0, 0, 0])
        self.assertEqual(_mamba_slots(3, 4),
                         [1, 5, 9])  # slot 0 is null; stride 1+k


class ForwardCmdDefaults(unittest.TestCase):

    def test_iters_default_is_10(self):
        # 3 iterations let one slow host iteration move a repeat by 20-45%
        src = open(os.path.join(SCRIPTS, "core", "cli.py")).read()
        self.assertIn('("iters", 10, 10)', src)
        self.assertRegex(
            open(os.path.join(SCRIPTS, "core", "forward_run.py")).read(),
            r'"--iters",\s*type=int,\s*default=10\b')


class Supervise(unittest.TestCase):
    """Tests for forward_run.supervise.

    Each test replaces forward_run.py with a short stand-in script. Like vLLM, the
    stand-in starts its engine as a separate process. Each test runs supervise in a new
    Python interpreter, the way the recipe does, so that the test can check what
    supervise prints.
    """

    READY = ("[t+    1.0s] engine init (weights + KV + compile of buckets "
             "[16]): 1.0 s")
    ENGINE_ERROR = (
        "(EngineCore pid=786) RuntimeError: Worker failed with error "
        "'failed to compile MLIR module: CompileTimeScopedVmemOom', "
        "please check the stack trace above for the root cause")

    def _fake(self, body):
        """Writes a stand-in for forward_run.py; returns (stand-in, OUT, PIDS)."""
        import tempfile
        d = tempfile.mkdtemp()
        fake, out, pids = (os.path.join(d, n)
                           for n in ("fake_forward_run.py", "out", "pids"))
        with open(fake, "w") as f:
            f.write("import os, subprocess, sys, time\n"
                    f"OUT = {out!r}\nPIDS = {pids!r}\n" + body)
        return fake, out, pids

    def _supervise_cmd(self, fake, out, timeout_s, grace_s):
        """Returns the command that runs supervise around `fake`, as the recipe does."""
        code = ("import sys; from core.forward_run import supervise; "
                f"sys.exit(supervise([], {out!r}, {timeout_s}, {grace_s}, "
                f"[sys.executable, {fake!r}]))")
        return [sys.executable, "-c", code]

    def _run(self, body, timeout_s=60, grace_s=0.5):
        """Runs supervise around a stand-in; returns (process, failure.json, PIDS)."""
        import subprocess
        fake, out, pids = self._fake(body)
        p = subprocess.run(self._supervise_cmd(fake, out, timeout_s, grace_s),
                           cwd=SCRIPTS,
                           capture_output=True,
                           text=True,
                           timeout=120)
        failure = os.path.join(out, "failure.json")
        f = json.load(open(failure)) if os.path.exists(failure) else None
        ids = ([int(x) for x in open(pids).read().split()]
               if os.path.exists(pids) else [])
        return p, f, ids

    #: A stand-in whose engine process prints ERR to standard error, and then neither
    #: exits nor logs anything else. The stand-in waits for its engine, as vLLM's main
    #: process does.
    STUCK_ENGINE = (
        "print('ENGINE ARGS: --model x', flush=True)\n"
        "eng = subprocess.Popen([sys.executable, '-c', 'import sys, time; "
        "print(sys.argv[1], file=sys.stderr, flush=True); time.sleep(600)', "
        "ERR])\n"
        "open(PIDS, 'w').write(f'{os.getpid()} {eng.pid}')\n"
        "eng.wait()\n")

    def assertExited(self, pids):
        from core import forward_run as fr
        self.assertEqual(len(pids), 2)
        for pid in pids:
            self.assertIn(fr._proc_state(pid), (None, "Z"))

    def test_an_engine_that_logs_a_start_up_error_and_stays_alive_is_stopped(
            self):
        from core import forward_run as fr
        p, f, pids = self._run(f"ERR = {self.ENGINE_ERROR!r}\n" +
                               self.STUCK_ENGINE)
        self.assertEqual(p.returncode, fr.STOPPED_RC)
        self.assertEqual((f["stage"], f["reason"]),
                         ("engine start-up", "start_up_error"))
        self.assertEqual(f["detail"], self.ENGINE_ERROR)
        self.assertEqual(f["cause_context"][0], self.ENGINE_ERROR)
        # supervise copies the run's output, unchanged, to its standard output.
        self.assertIn("ENGINE ARGS: --model x\n" + self.ENGINE_ERROR, p.stdout)
        self.assertIn(
            "WMB FAILED during engine start-up. Reason: start_up_error.",
            p.stderr)
        self.assertExited(pids)

    def test_a_start_up_that_hangs_stops_at_the_limit(self):
        # The early ValueError says nothing about where start-up stopped, so
        # cause_context stays empty and `collect` prints the end of log_tail.
        from core import forward_run as fr
        p, f, pids = self._run("ERR = 'still compiling'\n"
                               "print('ValueError: harmless', flush=True)\n" +
                               self.STUCK_ENGINE,
                               timeout_s=0.5)
        self.assertEqual(p.returncode, fr.STOPPED_RC)
        self.assertEqual((f["reason"], f["start_up_limit_s"]),
                         ("start_up_timeout", 0.5))
        self.assertEqual(f["cause_context"], [])
        self.assertEqual(f["log_tail"][-1], "still compiling")
        self.assertExited(pids)

    def test_a_cancel_of_the_supervisor_stops_the_run(self):
        # `compute job cancel` sends SIGTERM to the process group of the recipe. The
        # run leads a process group of its own, so supervise must stop it.
        import signal
        import subprocess
        fake, out, pids_file = self._fake("ERR = 'compiling'\n" +
                                          self.STUCK_ENGINE)
        sup = subprocess.Popen(self._supervise_cmd(fake, out, 600, 600),
                               cwd=SCRIPTS,
                               stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL,
                               start_new_session=True)
        try:
            deadline, pids = time.time() + 60, []
            while len(pids) < 2 and time.time() < deadline:
                time.sleep(0.2)
                if os.path.exists(pids_file):
                    pids = [int(x) for x in open(pids_file).read().split()]
            os.killpg(sup.pid, signal.SIGTERM)
            self.assertEqual(sup.wait(timeout=60), 128 + signal.SIGTERM)
        finally:
            if sup.poll() is None:
                sup.kill()
        self.assertExited(pids)
        self.assertFalse(os.path.exists(os.path.join(out, "failure.json")))

    def test_a_run_whose_engine_starts_is_not_stopped(self):
        # vLLM logs a start-up error, but the engine becomes ready anyway. Then the
        # same error is logged again, and the steps run past both the grace period
        # and the start-up limit.
        p, f, _ = self._run(
            "print('ENGINE ARGS: --model x', flush=True)\n"
            f"print({self.ENGINE_ERROR!r}, file=sys.stderr, flush=True)\n"
            "time.sleep(0.2)\n"
            f"print({self.READY!r}, flush=True)\n"
            "time.sleep(0.2)\n"
            f"print({self.ENGINE_ERROR!r}, file=sys.stderr, flush=True)\n"
            "time.sleep(1)\n"
            "os.makedirs(OUT, exist_ok=True)\n"
            "open(os.path.join(OUT, 'result.json'), 'w').write('{{}}')\n",
            timeout_s=0.5)
        self.assertEqual(p.returncode, 0)
        self.assertIsNone(f)

    def test_the_recipe_runs_forward_run_under_supervise_and_packs_the_failure(
            self):
        # This test runs the real recipe and the real forward_run.py, with arguments
        # that forward_run.py rejects.
        import shutil
        import subprocess
        import tarfile
        import tempfile

        from core import cli
        d = tempfile.mkdtemp()
        shutil.copy(os.path.join(SCRIPTS, "core", "forward_run.py"), d)
        recipe = os.path.join(d, "recipe.py")
        with open(recipe, "w") as f:
            f.write(
                cli._RECIPE.format(plan="x.steps.json",
                                   out=cli.OUT_TGZ,
                                   image="img",
                                   args=["--no-such-flag"],
                                   start_timeout_s=45 * 60,
                                   apply="",
                                   guard=""))
        p = subprocess.run([sys.executable, recipe],
                           capture_output=True,
                           text=True,
                           timeout=120)
        # The recipe passes on the exit code from argparse.
        self.assertEqual(p.returncode, 2)
        with tarfile.open(os.path.join(d, cli.OUT_TGZ)) as t:
            f = json.load(t.extractfile("./wmb/forward/failure.json"))
        self.assertEqual((f["stage"], f["reason"]),
                         ("before engine start-up", "exited"))
        self.assertTrue(
            any("required: --steps" in line for line in f["log_tail"]))


class HarnessSalt(unittest.TestCase):

    def test_salt_moves_the_compile_key(self):
        from core import cachelocal
        from core import forward_run as fr
        tw = {"hf_overrides": {"a": 1}, "server_args": {}, "env": {}}
        argv = fr.engine_argv(tw, "/m", [16], "/p")
        self.assertIn(fr.HARNESS_SALT, " ".join(argv))
        fr.HARNESS_SALT, old = "other", fr.HARNESS_SALT
        try:
            self.assertNotEqual(
                cachelocal.key("img", argv),
                cachelocal.key("img", fr.engine_argv(tw, "/m", [16], "/p")))
        finally:
            fr.HARNESS_SALT = old


class PrefixCachingArg(unittest.TestCase):
    """The twin starts with the served prefix-caching setting, either way: on vllm-torchtpu it
    picks the mamba cache mode, so a twin that dropped `--no-enable-prefix-caching` compiled a
    different GDN program from the served one."""

    def _argv(self, **sv):
        from core import forward_run as fr
        return fr.engine_argv(
            {
                "hf_overrides": {},
                "server_args": sv,
                "env": {}
            }, "/m", [16, 8192], "/p")

    def test_engine_argv_renders_prefix_caching_false(self):
        argv = self._argv(**{"enable-prefix-caching": False})
        self.assertIn("--no-enable-prefix-caching", argv)
        self.assertNotIn("--enable-prefix-caching", argv)
        self.assertNotIn("False", argv)

    def test_true_and_absent(self):
        self.assertIn("--enable-prefix-caching",
                      self._argv(**{"enable-prefix-caching": True}))
        argv = self._argv(**{"max-num-seqs": 64})
        self.assertFalse(any("prefix-caching" in t for t in argv))


class GdnPrefillCheckpoints(unittest.TestCase):
    """`_run_batch` passes `mamba_prefill_ckpt_offsets` as the image's dummy run does: without it
    the Qwen3.6 GDN program got 35 arguments where the compiled one expected 37."""

    class Runner:
        _prefill_ckpt_units = 4

        def _dummy_prefill_ckpt_offsets(self, n):
            return ("offsets", n)

    def _tr(self, with_field: bool, dataclass: bool = True):
        import dataclasses
        import types
        if dataclass:
            fields = [
                ("num_reqs", int)
            ] + ([("mamba_prefill_ckpt_offsets", object,
                   dataclasses.field(default=None))] if with_field else [])
            ctx = dataclasses.make_dataclass("AttentionMetadataBuilderContext",
                                             fields)
        elif with_field:

            class ctx:  # noqa: N801  a plain class: read from its signature

                def __init__(self, num_reqs, mamba_prefill_ckpt_offsets=None):
                    pass
        else:

            class ctx:  # noqa: N801

                def __init__(self, num_reqs):
                    pass

        return types.SimpleNamespace(AttentionMetadataBuilderContext=ctx)

    def test_ctx_kwargs_ckpt_offsets(self):
        from core.forward_run import _ctx_kwargs
        r = self.Runner()
        for dc in (True, False):
            with self.subTest(dataclass=dc):
                self.assertEqual(
                    _ctx_kwargs(self._tr(True, dc), r, 256),
                    {"mamba_prefill_ckpt_offsets": ("offsets", 256)})
                self.assertEqual(_ctx_kwargs(self._tr(False, dc), r, 256), {})
        r._prefill_ckpt_units = None  # checkpoints off (no prefix caching): field, no offsets
        self.assertEqual(_ctx_kwargs(self._tr(True), r, 256),
                         {"mamba_prefill_ckpt_offsets": None})
        self.assertEqual(_ctx_kwargs(object(), r, 256),
                         {})  # no context class at all

    def test_the_runner_functions_are_recorded(self):
        from core.forward_run import IMAGE_SOURCE_FUNCS
        quals = {q for _, q in IMAGE_SOURCE_FUNCS}
        self.assertIn("TPUModelRunner._init_prefill_checkpoint_units", quals)
        self.assertIn("TPUModelRunner._dummy_prefill_ckpt_offsets", quals)


class NeverRaiseOnAWorker(unittest.TestCase):
    """A worker exception in collective_rpc poisons the NEXT call (the other ranks' failure
    replies stay queued): `VllmConfig.compute_hash`, absent on vLLM 0.34, killed three runs at
    their first `_run_batch`. Diagnostic RPCs return their errors instead."""

    def _worker(self):
        import types
        cfg = types.SimpleNamespace(  # a VllmConfig with no compute_hash
            compilation_config=types.SimpleNamespace(
                cache_dir="/c/torch_compile_cache/abc"),
            cache_config=types.SimpleNamespace(num_gpu_blocks=7))
        return types.SimpleNamespace(model_runner=types.SimpleNamespace(
            vllm_config=cfg))

    def _modules(self):
        import types
        tc = types.ModuleType("tpu_compiler")
        tc.compute_tpu_compilation_hash = lambda cfg: "c0ffee"
        tc._tpu_compile_env_factors = lambda: {"TPU_X": 1}
        comp = types.ModuleType("vllm_torchtpu.compilation")
        comp.tpu_compiler = tc
        return {
            "vllm":
            None,  # import fails: not installed / moved in this version
            "vllm.compilation": None,
            "vllm.compilation.backends": None,
            "vllm_torchtpu": types.ModuleType("vllm_torchtpu"),
            "vllm_torchtpu.compilation": comp,
            "vllm_torchtpu.compilation.tpu_compiler": tc,
        }

    def test_key_factors_never_raises(self):
        from unittest import mock

        from core import forward_run as fr
        with mock.patch.dict(sys.modules, self._modules()):
            out = fr._key_factors(self._worker())
        self.assertEqual(out["cache_dir"], "/c/torch_compile_cache/abc")
        self.assertEqual(out["num_gpu_blocks"], 7)
        self.assertEqual(out["compiler_hash"], "c0ffee")
        self.assertEqual(out["tpu_env"], {"TPU_X": "1"})
        self.assertEqual(len(out["tpu_env_hash"]), 10)
        self.assertEqual(sorted(out["errors"]), ["config_hash", "env_hash"])
        self.assertIn("compute_hash", out["errors"]["config_hash"])
        # nothing readable at all: every field is an error, still no raise
        import types
        out = fr._key_factors(types.SimpleNamespace())
        self.assertNotIn("cache_dir", out)
        self.assertIn("cache_dir", out["errors"])

    def test_diagnostics_return_their_errors(self):
        import types

        from core import forward_run as fr
        w = types.SimpleNamespace(
        )  # no model_runner (and maybe no torch here)
        for fn in (fr._diagnose, fr._used_compile_dirs, fr._last_draft_inputs):
            with self.subTest(fn=fn.__name__):
                res = fn(w)
                self.assertRegex(
                    fr._rpc_failed(res) or "",
                    r"^(AttributeError|ModuleNotFoundError): ")
        self.assertIsNone(fr._rpc_failed(["abc"]))
        self.assertIsNone(fr._rpc_failed({"attention_scales": []}))

    def test_warm_falls_back_to_new_dir_diff(self):
        from core.forward_run import _warm
        self.assertEqual(_warm("abc", {"abc"}, set(), True),
                         (True, "cache_dir"))
        self.assertEqual(_warm("abc", {"old"}, {"abc"}, True),
                         (False, "cache_dir"))
        # no dir name from the worker: restored and no dir of its own = warm
        self.assertEqual(_warm("", {"old"}, set(), True),
                         (True, "no new compile dir"))
        self.assertEqual(_warm("", {"old"}, {"new"}, True),
                         (False, "no new compile dir"))
        self.assertEqual(
            _warm("", set(), set(), False),
            (False, "no new compile dir"))  # nothing restored: cold


IMG = "r/img@sha256:" + "0" * 64


class PatchStack(unittest.TestCase):
    """An arm is the pinned image plus an ordered vllm_torchtpu patch list (forward-cmd --patch)."""

    def setUp(self):
        import tempfile

        from core import cachelocal
        self.d = tempfile.mkdtemp()
        self._root, cachelocal.ROOT = cachelocal.ROOT, os.path.join(
            self.d, "xla")
        self.plan = os.path.join(self.d, "p.steps.json")
        json.dump(
            {
                "source_image": IMG,
                "compile_buckets": [16],
                "twin": {
                    "hf_overrides": {},
                    "server_args": {},
                    "env": {}
                }
            }, open(self.plan, "w"))
        self.patches = []
        for n, body in (("b.patch", "b"), ("a.py", "a")):
            self.patches.append(os.path.join(self.d, n))
            open(self.patches[-1], "w").write(body)

    def tearDown(self):
        from core import cachelocal
        cachelocal.ROOT = self._root

    def _run_cmd(self, steps=None, **kw):
        import argparse
        import contextlib
        import io

        from core import cli
        kw.setdefault("patch", None)
        kw.setdefault("kernel_trace", False)
        kw.setdefault("profile_options", "")
        kw.setdefault("interpreter", None)
        kw.setdefault("engine_start_timeout", None)
        kw.setdefault("tpu_topology", None)
        a = argparse.Namespace(steps=steps or self.plan,
                               iters=None,
                               repeats=None,
                               profile_iters=None,
                               no_profile=True,
                               resave=False,
                               compute="rt compute",
                               recipe=None,
                               image="job",
                               **kw)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.cmd_forward_cmd(a)
        return rc, out.getvalue(), err.getvalue()

    def _cmd(self, **kw):
        rc, stdout, stderr = self._run_cmd(**kw)
        self.assertEqual(rc, 0, stderr)
        out = stdout.splitlines()
        return out[-1], open(os.path.join(self.d, "p.recipe.py")).read(), out

    def test_patches_ship_in_order_with_the_applier(self):
        cmd, recipe, _ = self._cmd(patch=self.patches)
        ins = [x.split(":", 1)[-1] for x in cmd.split(" --input ")[1:]]
        ins[-1] = ins[-1].split(" ")[0]
        self.assertEqual(ins[2:], ["apply_vllm_patch.sh", "b.patch", "a.py"])
        self.assertIn(f"--image {IMG}", cmd)
        # the stack is applied before supervise starts forward_run.py
        self.assertLess(recipe.index("apply_vllm_patch.sh"),
                        recipe.index("supervise(ARGS"))

    def test_a_kernel_trace_profiles_and_never_saves_the_cache(self):
        import unittest.mock

        from core import cachelocal
        hit = os.path.join(self.d, "hit")
        os.makedirs(hit)
        open(os.path.join(hit, "compile_cache.tgz"), "w").close()
        with unittest.mock.patch.object(cachelocal, "find", return_value=hit):
            self.assertIn("'--cache-in'", self._cmd(patch=None)[1])
            _, recipe, _ = self._cmd(patch=None, kernel_trace=True)
        self.assertIn("'--kernel-trace'", recipe)
        self.assertIn("'--profile'", recipe)
        # instrumented programs must not become the scored arms' compile cache, and a
        # restored cache, compiled without the flags, would trace blank
        self.assertNotIn("'--save-cache'", recipe)
        self.assertNotIn("'--cache-in'", recipe)

    def test_empty_patch_list_is_todays_command_and_recipe(self):
        from core import cli
        cmd, recipe, _ = self._cmd(patch=None)
        self.assertEqual(self._cmd(patch=[])[:2], (cmd, recipe))
        self.assertEqual(
            cmd, f"rt compute submit --recipe {self.d}/p.recipe.py --image "
            f"{IMG} --input {cli.HERE}/forward_run.py --input {self.plan} "
            "--output wmb_out.tgz")
        self.assertNotIn("apply_vllm_patch", recipe)

    def test_tpu_topology_flag_for_image_and_omitted_for_interpreter(self):
        cmd_img, _, _ = self._cmd(patch=None, tpu_topology="2x2x1")
        self.assertIn(f"--image {IMG} --tpu-topology 2x2x1 ", cmd_img)
        cmd_interp, _, _ = self._cmd(patch=None,
                                     tpu_topology="2x2x1",
                                     interpreter="/usr/bin/python3")
        self.assertIn("--interpreter /usr/bin/python3 ", cmd_interp)
        self.assertNotIn("--tpu-topology", cmd_interp)
        # Host backend drops --tpu-topology, so validation is skipped too.
        cmd_interp_bad, _, _ = self._cmd(patch=None,
                                         tpu_topology="not-a-topo",
                                         interpreter="/usr/bin/python3")
        self.assertNotIn("--tpu-topology", cmd_interp_bad)

    def test_tpu_topology_validation_rejects_free_text_and_mismatched_world(
            self):

        def _plan(twin_world):
            p = os.path.join(self.d, f"p{twin_world}.steps.json")
            json.dump(
                {
                    "source_image": IMG,
                    "compile_buckets": [16],
                    "sharding": {
                        "twin_world": twin_world,
                        "twin": f"tp1-dp{twin_world}-ep"
                    },
                    "twin": {
                        "hf_overrides": {},
                        "server_args": {},
                        "env": {}
                    }
                }, open(p, "w"))
            return p

        plan4, plan8, plan16 = _plan(4), _plan(8), _plan(16)

        def _rc(topo, steps=plan8):
            rc, _, err = self._run_cmd(steps=steps, tpu_topology=topo)
            return rc, err

        # Valid 1-host topologies: 3D (tpu7x 2 cores/chip & v4/v5p 1 device/chip)
        # and 2D (v5e/v6e 1 core/chip & v3 2 cores/chip).
        for topo, plan in (("2x2x1", plan8), ("2x2x1", plan4), ("2x4", plan8),
                           ("2x2", plan4), ("2x2", plan8)):
            with self.subTest(valid=(topo, os.path.basename(plan))):
                rc, err = _rc(topo, steps=plan)
                self.assertEqual(rc, 0, err)

        rc_bad_fmt, err_fmt = _rc("2x2x1; rm -rf /")
        self.assertEqual(rc_bad_fmt, 2)
        self.assertIn("invalid --tpu-topology", err_fmt)
        rc_zero, err_zero = _rc("2x0x1")
        self.assertEqual(rc_zero, 2)
        self.assertIn("dimensions must be > 0", err_zero)
        # Multi-host topologies exceed 1 host (4 chips for 3D, 8 chips for 2D).
        rc_mh3d, err_mh3d = _rc("2x2x2")
        self.assertEqual(rc_mh3d, 2)
        self.assertIn("exceeds 1 host", err_mh3d)
        rc_mh2d, err_mh2d = _rc("4x4")
        self.assertEqual(rc_mh2d, 2)
        self.assertIn("exceeds 1 host", err_mh2d)
        # 3D and 2D core-count mismatches against twin_world.
        for topo, plan, tw in (("1x1x1", plan8, 8), ("2x1", plan8, 8),
                               ("2x4", plan4, 4), ("2x2", plan16, 16)):
            with self.subTest(mismatch=(topo, tw)):
                rc_mis, err_mis = _rc(topo, steps=plan)
                self.assertEqual(rc_mis, 2)
                self.assertIn(f"twin_world={tw}", err_mis)

    def _run_recipe(self, applier_rc: int):
        import subprocess
        import tarfile
        _, recipe, _ = self._cmd(patch=self.patches)
        job = os.path.join(self.d, f"job{applier_rc}")
        os.makedirs(job)
        open(os.path.join(job, "r.py"), "w").write(recipe)
        open(os.path.join(job, "apply_vllm_patch.sh"),
             "w").write(f"exit {applier_rc}\n")
        open(os.path.join(job, "forward_run.py"),
             "w").write("def supervise(args, out, timeout):\n"
                        "    open('ran', 'w')\n"
                        "    return 0\n")
        for p in self.patches:
            open(os.path.join(job, os.path.basename(p)), "w").write("x")
        r = subprocess.run([sys.executable, "r.py"],
                           cwd=job,
                           capture_output=True,
                           text=True)
        with tarfile.open(os.path.join(job, "wmb_out.tgz")) as t:
            self.assertIn("./image.txt", t.getnames())
        return r, os.path.isfile(os.path.join(job, "ran"))

    def test_job_applies_the_stack_then_runs_and_stops_on_a_failed_patch(self):
        r, ran = self._run_recipe(0)
        self.assertEqual((r.returncode, ran), (0, True))
        self.assertEqual([
            line.split()[1]
            for line in r.stdout.splitlines() if line.startswith("WMB_PATCH")
        ], ["name=b.patch", "name=a.py"])
        r, ran = self._run_recipe(4)
        self.assertEqual((r.returncode, ran), (4, False))
        self.assertEqual(r.stdout.count("WMB_PATCH"), 1)
        self.assertIn("exit=4", r.stdout)

    def _collect(self, log: str) -> dict:
        import argparse
        import contextlib
        import io

        from core import cli, jobdata
        root = os.path.join(self.d, "jobs")
        os.makedirs(os.path.join(root, "j-1", "outputs"))
        open(os.path.join(root, "j-1", "j-1.log"), "w").write(log)
        old, jobdata.DEFAULT_ROOT = jobdata.DEFAULT_ROOT, root
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                cli.cmd_collect(
                    argparse.Namespace(job="j-1", steps=self.plan, image=None))
        finally:
            jobdata.DEFAULT_ROOT = old
        return json.load(
            open(
                os.path.join(root, "j-1", "outputs", "wmb", "forward",
                             "evidence.json")))

    def test_collect_records_exit_4_as_does_not_apply_with_no_metric(self):
        ev = self._collect("x\nWMB_PATCH name=b.patch sha256=ab exit=0\n"
                           "WMB_PATCH name=a.py sha256=cd exit=4\n")
        self.assertEqual(ev["patches"]["outcome"], "patch does not apply")
        self.assertEqual(ev["patches"]["exit"], 4)
        self.assertEqual([p["name"] for p in ev["patches"]["stack"]],
                         ["b.patch", "a.py"])
        self.assertIsNone(ev["result"])

    def test_collect_records_exit_3_as_infrastructure_failure(self):
        ev = self._collect("WMB_PATCH name=b.patch sha256=ab exit=3\n")
        self.assertEqual(ev["patches"]["outcome"], "infrastructure failure")
        self.assertEqual(ev["patches"]["exit"], 3)
        self.assertIsNone(ev["result"])

    def test_cache_key_includes_each_patch_hash(self):
        from core import cachelocal
        k = cachelocal.key
        self.assertEqual(k("img", ["--a"], {}, []), k("img", ["--a"], {}))
        self.assertEqual(k("img", ["--a"], {}, ["h1"]),
                         k("img", ["--a"], {}, ["h1"]))
        self.assertNotEqual(k("img", ["--a"], {}, ["h1"]),
                            k("img", ["--a"], {}, ["h2"]))
        # an entry filed for this stack hits; a changed patch body misses
        _, _, out = self._cmd(patch=self.patches)
        self.assertIn("# local cache: miss", "\n".join(out))
        from core.forward_run import engine_argv
        pl = json.load(open(self.plan))
        argv = engine_argv(pl["twin"], "/tmp/wmb_model", [16],
                           "/tmp/wmb_xprof")
        import hashlib
        hs = [
            hashlib.sha256(open(p, "rb").read()).hexdigest()
            for p in self.patches
        ]
        d = cachelocal.entry_dir(IMG, argv, {}, hs)
        os.makedirs(d)
        open(os.path.join(d, "compile_cache.tgz"), "w").write("")
        _, _, out = self._cmd(patch=self.patches)
        self.assertIn("# local cache: HIT", "\n".join(out))
        open(self.patches[0], "w").write("changed")
        _, _, out = self._cmd(patch=self.patches)
        self.assertIn("# local cache: miss", "\n".join(out))


try:
    import torch  # noqa: F401
    _HAVE_TORCH = True
except ImportError:
    _HAVE_TORCH = False


@unittest.skipUnless(
    _HAVE_TORCH, "needs torch (run with vllm-torchtpu/uv_venv/bin/python)")
class FillPages(unittest.TestCase):
    """The KV fill decides what the indexer scores and therefore who owns the top-k under DCP.
    Unfilled integer caches (fp8 stored as u8/u32) or repeated pages tie every score, the top-k
    breaks ties by index, and one DCP rank owns nearly every slot: a twin-only straggler."""

    @staticmethod
    def _caches():
        import torch
        return [
            torch.zeros(40, 8, 16, dtype=torch.bfloat16),
            torch.zeros(40, 4, 8, dtype=torch.float8_e4m3fn),
            torch.zeros(40, 6, 4,
                        dtype=torch.uint8),  # indexer K (fp8 as bytes)
            torch.zeros(40, 6, 4, dtype=torch.int32)
        ]  # SparseCore MLA layout (packed)

    def _fill(self, rank):
        import types
        from unittest import mock

        from core.forward_run import _fill_pages
        r = types.SimpleNamespace(kv_caches=self._caches())
        grp = types.SimpleNamespace(rank=rank)
        with mock.patch("vllm.distributed.get_world_group",
                        return_value=grp,
                        create=True):
            out = _fill_pages(r, list(range(5, 35)))
        return r.kv_caches, out

    def test_every_cache_filled_distinct_finite_and_only_its_pages(self):
        import torch
        caches, out = self._fill(0)
        self.assertEqual(out["tensors"],
                         [0, 1, 2, 3])  # integer caches included
        for t in caches:
            b = t.contiguous().view(torch.uint8)
            self.assertTrue(bool(
                b[:5].eq(0).all()))  # pages outside the list untouched
            pages = {bytes(b[j].flatten().tolist()) for j in range(5, 35)}
            self.assertEqual(len(pages), 30)  # no page repeats another
            vals = t[5:35].float() if torch.is_floating_point(t) else \
                b[5:35].view(torch.float8_e4m3fn).float()
            self.assertTrue(bool(
                torch.isfinite(vals).all()))  # no e4m3 NaN bytes

    def test_ranks_get_different_contents(self):
        import torch
        a, _ = self._fill(0)
        b, _ = self._fill(3)
        for x, y in zip(a, b):
            self.assertFalse(
                torch.equal(x.contiguous().view(torch.uint8),
                            y.contiguous().view(torch.uint8)))


class LayoutPlanner(unittest.TestCase):
    """Both vllm-torchtpu runner APIs for the sequence layout planner."""

    def test_module_helper_on_older_plugins(self):
        import types

        from core import forward_run as fr
        planner = object()
        tr = types.SimpleNamespace(
            _get_sequence_layout_planner_for_runner=lambda r: planner)
        self.assertIs(fr._layout_planner(tr, types.SimpleNamespace()), planner)

    def test_runner_attribute_on_newer_plugins(self):
        import types

        from core import forward_run as fr
        planner = object()
        r = types.SimpleNamespace(sequence_layout_planner=planner,
                                  pcp_manager=None)
        self.assertIs(fr._layout_planner(types.SimpleNamespace(), r), planner)

    def test_pcp_manager_runner_is_refused_by_name(self):
        import types

        from core import forward_run as fr
        r = types.SimpleNamespace(sequence_layout_planner=None,
                                  pcp_manager=object())
        with self.assertRaisesRegex(RuntimeError, "PCP manager"):
            fr._layout_planner(types.SimpleNamespace(), r)


class RecipeFindsItsInputs(unittest.TestCase):
    """forward-cmd's recipe runs beside its inputs, or from a mount with inputs in cwd."""

    def _run(self, recipe_dir, inputs_dir):
        import subprocess
        import tarfile

        from core import cli
        with open(os.path.join(inputs_dir, "forward_run.py"), "w") as f:
            f.write(
                "import os\n"
                "def supervise(args, out, timeout):\n"
                "    os.makedirs(out, exist_ok=True)\n"
                "    open(os.path.join(out, 'result.json'), 'w').write('{}')\n"
                "    return 0\n")
        recipe = os.path.join(recipe_dir, "recipe.py")
        with open(recipe, "w") as f:
            f.write(
                cli._RECIPE.format(plan="plan.steps.json",
                                   out=cli.OUT_TGZ,
                                   image="img@sha256:0",
                                   args=[],
                                   start_timeout_s=1,
                                   apply="",
                                   guard=""))
        rc = subprocess.call([sys.executable, recipe], cwd=inputs_dir)
        self.assertEqual(rc, 0)
        with tarfile.open(os.path.join(inputs_dir, cli.OUT_TGZ)) as t:
            self.assertIn("./wmb/forward/result.json", t.getnames())

    def test_inputs_beside_the_recipe(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            self._run(d, d)

    def test_recipe_mounted_away_from_its_inputs(self):
        import tempfile
        with tempfile.TemporaryDirectory() as mount, \
                tempfile.TemporaryDirectory() as work:
            self._run(mount, work)


class KeyFactors(unittest.TestCase):

    def _run_with_cfg(self, cfg, *, env_fn=lambda: {"X": "1"}):
        from unittest.mock import patch

        from core import forward_run

        vllm_mod = types.ModuleType("vllm")
        vllm_mod.envs = types.SimpleNamespace(compile_factors=lambda: ["a"])
        comp_mod = types.ModuleType("vllm.compilation")
        backends_mod = types.ModuleType("vllm.compilation.backends")
        backends_mod.hash_factors = lambda factors: "envhash"
        vt_mod = types.ModuleType("vllm_torchtpu")
        vt_comp = types.ModuleType("vllm_torchtpu.compilation")
        tc_mod = types.ModuleType("vllm_torchtpu.compilation.tpu_compiler")
        tc_mod._tpu_compile_env_factors = env_fn
        tc_mod.compute_tpu_compilation_hash = lambda _c: "comphash"
        vt_comp.tpu_compiler = tc_mod
        worker = types.SimpleNamespace(model_runner=types.SimpleNamespace(
            vllm_config=cfg))
        with patch.dict(
                sys.modules,
            {
                "vllm": vllm_mod,
                "vllm.compilation": comp_mod,
                "vllm.compilation.backends": backends_mod,
                "vllm_torchtpu": vt_mod,
                "vllm_torchtpu.compilation": vt_comp,
                "vllm_torchtpu.compilation.tpu_compiler": tc_mod,
            },
        ):
            return forward_run._key_factors(worker)

    def test_compute_hash_present_and_missing(self):
        for label, extra, expected in (
            ("present", {
                "compute_hash": lambda: "cfghash"
            }, "cfghash"),
            ("missing", {}, None),
        ):
            with self.subTest(label):
                cfg = types.SimpleNamespace(
                    compilation_config=types.SimpleNamespace(
                        cache_dir="/tmp/cache"),
                    cache_config=types.SimpleNamespace(num_gpu_blocks=128),
                    **extra,
                )
                out = self._run_with_cfg(cfg)
                if expected is not None:
                    self.assertEqual(out["config_hash"], expected)
                else:
                    self.assertNotIn("config_hash", out)
                    self.assertIn("config_hash", out["errors"])
                self.assertEqual(out["env_hash"], "envhash")
                self.assertEqual(out["compiler_hash"], "comphash")
                self.assertEqual(out["cache_dir"], "/tmp/cache")
                self.assertEqual(out["num_gpu_blocks"], 128)

    def test_internal_error_records_per_field_errors_instead_of_raising(self):

        def _boom():
            raise RuntimeError("api drift")

        out = self._run_with_cfg(types.SimpleNamespace(), env_fn=_boom)
        self.assertIn("api drift", out["errors"]["tpu_env"])


class DpCollectiveRpc(unittest.TestCase):
    """Concurrent DP > 1 broadcast avoids SyncMPClient DP0-only Gloo deadlock."""

    def test_dp1_delegates_directly_to_engine_collective_rpc(self):
        from core import forward_run

        called = []

        class FakeEngine:

            def collective_rpc(self,
                               method,
                               timeout=None,
                               args=(),
                               kwargs=None):
                called.append((method, timeout, args, kwargs))
                return [["ok"]]

        res = forward_run._collective_rpc(FakeEngine(), "m", args=(1, 2))
        self.assertEqual(res, [["ok"]])
        self.assertEqual(called, [("m", None, (1, 2), None)])

    def test_dp8_enqueues_all_ranks_before_blocking_and_flattens_results(self):
        from core import forward_run

        # Barrier-style fake SyncMPClient: ONLY resolves Futures once ALL 8 DP
        # ranks have received _send_input (serial or DP0-only calls would hang/fail).
        engines = [i.to_bytes(2, "little") for i in range(8)]
        sent_to = []
        pending = []

        class FakeCore:
            core_engines = engines
            core_engine = engines[0]
            utility_results = {}
            _utility_request_type = "UTILITY"
            vllm_config = types.SimpleNamespace(
                parallel_config=types.SimpleNamespace(data_parallel_size=8))

            def _send_input(self, req_type, payload):
                _, call_id, method, args = payload
                sent_to.append(self.core_engine)
                pending.append(
                    (self.core_engine, call_id, req_type, method, args))
                if len(pending) == 8:
                    # Only resolve once every DP rank has entered concurrently.
                    for eng_id, cid, _, _, _ in pending:
                        rank = int.from_bytes(eng_id, "little")
                        self.utility_results.pop(cid).set_result(
                            [[float(rank)]])

        class FakeEngine:
            engine_core = FakeCore()
            vllm_config = engine_core.vllm_config

            def collective_rpc(self, *a, **kw):
                raise AssertionError(
                    "Must not call DP0-only SyncMPClient.collective_rpc")

        eng = FakeEngine()
        res = forward_run._collective_rpc(eng, "run_batch", args=("rows", ))
        self.assertEqual(sent_to, engines)
        self.assertEqual(eng.engine_core.core_engine, engines[0])
        self.assertEqual(len(pending), 8)
        for _, _, req_type, method, rpc_args in pending:
            self.assertEqual(req_type, "UTILITY")
            self.assertEqual(method, "collective_rpc")
            self.assertEqual(
                rpc_args,
                ("run_batch", forward_run.DEFAULT_COLLECTIVE_RPC_TIMEOUT_S,
                 ("rows", ), None),
            )
        self.assertEqual(res, [[float(i)] for i in range(8)])

    def test_dp_send_input_failure_pops_unsent_and_restores_engine(self):
        from core import forward_run

        engines = [i.to_bytes(2, "little") for i in range(4)]
        sent_cids = []

        class FailingSendCore:
            core_engines = engines
            core_engine = engines[0]
            utility_results = {}
            _utility_request_type = "UTILITY"
            vllm_config = types.SimpleNamespace(
                parallel_config=types.SimpleNamespace(data_parallel_size=4))
            calls = 0

            def _send_input(self, req_type, payload):
                _, call_id, _, _ = payload
                self.calls += 1
                if self.calls == 3:
                    raise OSError("zmq socket broken")
                sent_cids.append(call_id)

        class FakeEngine:
            engine_core = FailingSendCore()
            vllm_config = engine_core.vllm_config

        eng = FakeEngine()
        with self.assertRaisesRegex(OSError, "zmq socket broken"):
            forward_run._collective_rpc(eng, "run_batch", args=("rows", ))
        self.assertEqual(eng.engine_core.core_engine, engines[0])
        # Unsent 3rd call_id was popped; already-sent 1st & 2nd remain
        # registered so vLLM's _process_utility_output can pop late replies
        # without KeyError.
        self.assertEqual(set(eng.engine_core.utility_results.keys()),
                         set(sent_cids))
        for cid in sent_cids:
            eng.engine_core.utility_results.pop(cid).set_result([[0.0]])
        self.assertEqual(eng.engine_core.utility_results, {})

    def test_dp_timeout_shares_deadline_and_allows_late_replies(self):
        import concurrent.futures
        import unittest.mock

        from core import forward_run

        engines = [i.to_bytes(2, "little") for i in range(4)]
        unresolved_cids = []

        class HangingCore:
            core_engines = engines
            core_engine = engines[0]
            utility_results = {}
            _utility_request_type = "UTILITY"
            vllm_config = types.SimpleNamespace(
                parallel_config=types.SimpleNamespace(data_parallel_size=4))

            def _send_input(self, req_type, payload):
                _, call_id, _, _ = payload
                if self.core_engine in (engines[0], engines[1]):
                    self.utility_results.pop(call_id).set_result([[0.0]])
                else:
                    unresolved_cids.append(call_id)

        class FakeEngine:
            engine_core = HangingCore()
            vllm_config = engine_core.vllm_config

        eng = FakeEngine()
        # Monotonic ticks: deadline=100+10=110; rank0 rem=10; rank1 rem=4;
        # rank2 rem=max(0, 110-110.5)=0.0 -> immediate TimeoutError.
        ticks = iter([100.0, 100.0, 106.0, 110.5])
        seen_timeouts = []
        orig_result = concurrent.futures.Future.result

        def _spy_result(fut, timeout=None):
            seen_timeouts.append(timeout)
            return orig_result(fut, timeout=timeout)

        with (
                unittest.mock.patch.object(
                    forward_run, "time",
                    types.SimpleNamespace(monotonic=lambda: next(ticks))),
                unittest.mock.patch.object(concurrent.futures.Future, "result",
                                           _spy_result),
        ):
            with self.assertRaises(TimeoutError):
                forward_run._collective_rpc(eng, "run_batch", timeout=10.0)
        self.assertEqual(seen_timeouts, [10.0, 4.0, 0.0])
        self.assertEqual(eng.engine_core.core_engine, engines[0])
        # Already-sent call_ids remain registered (uncancelled) so late replies
        # calling utility_results.pop(cid) succeed without KeyError.
        self.assertEqual(set(eng.engine_core.utility_results.keys()),
                         set(unresolved_cids))
        for cid in unresolved_cids:
            eng.engine_core.utility_results.pop(cid).set_result([[1.0]])
        self.assertEqual(eng.engine_core.utility_results, {})

    def test_dp8_fails_fast_when_core_engines_missing(self):
        from core import forward_run

        class BadCore:
            core_engines = [b"\x00\x00"]
            vllm_config = types.SimpleNamespace(
                parallel_config=types.SimpleNamespace(data_parallel_size=8))

        class FakeEngine:
            engine_core = BadCore()
            vllm_config = engine_core.vllm_config

        with self.assertRaisesRegex(RuntimeError, "refusing to deadlock"):
            forward_run._collective_rpc(FakeEngine(), "run_batch")

    def test_dp_forward_context_args(self):
        from core import forward_run

        # DP == 1 -> (0, None)
        r_dp1 = types.SimpleNamespace(vllm_config=types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(data_parallel_size=1)))
        self.assertEqual(forward_run._dp_forward_context_args(r_dp1, 512),
                         (0, None))

        # DP > 1 with runner hook -> uses hook result and passes num_tokens
        hook_calls = []
        sentinel = ("dp_tokens", 512)
        r_hook = types.SimpleNamespace(
            vllm_config=types.SimpleNamespace(
                parallel_config=types.SimpleNamespace(data_parallel_size=8)),
            _dp_num_tokens_across_dp=lambda n:
            (hook_calls.append(n) or sentinel),
        )
        self.assertEqual(forward_run._dp_forward_context_args(r_hook, 512),
                         (512, sentinel))
        self.assertEqual(hook_calls, [512])

        # DP > 1 without hook (or hook returning None) -> torch.full fallback
        full_calls = []
        fake_torch = types.SimpleNamespace(
            int32="int32",
            full=lambda shape, fill, dtype=None, device=None:
            (full_calls.append(
                (shape, fill, dtype, device)) or f"tensor:{shape}:{fill}"),
        )
        r_fallback = types.SimpleNamespace(
            vllm_config=types.SimpleNamespace(
                parallel_config=types.SimpleNamespace(data_parallel_size=8)),
            _dp_num_tokens_across_dp=lambda n: None,
        )
        fc_nt, across = forward_run._dp_forward_context_args(
            r_fallback, 256, torch_mod=fake_torch)
        self.assertEqual(fc_nt, 256)
        self.assertEqual(across, "tensor:(8,):256")
        self.assertEqual(full_calls, [((8, ), 256, "int32", "cpu")])


class ImageSourceGitGuard(unittest.TestCase):
    """`_image_source` degrades cleanly when `git` is absent in slim containers."""

    def test_image_source_handles_missing_git_binary(self):
        import importlib.util
        import subprocess
        import tempfile
        import unittest.mock

        from core import forward_run

        with tempfile.TemporaryDirectory() as tmp:
            pkg_dir = os.path.join(tmp, "repo", "src", "vllm_torchtpu")
            os.makedirs(pkg_dir)
            out_dir = os.path.join(tmp, "out")
            os.makedirs(out_dir)
            fake_spec = types.SimpleNamespace(
                submodule_search_locations=[pkg_dir])
            with (
                    unittest.mock.patch.object(importlib.util,
                                               "find_spec",
                                               return_value=fake_spec),
                    unittest.mock.patch.object(subprocess,
                                               "run",
                                               side_effect=FileNotFoundError(
                                                   2,
                                                   "No such file or directory",
                                                   "git")),
            ):
                rec = forward_run._image_source(out_dir)
        self.assertEqual(rec["package_dir"], pkg_dir)
        self.assertTrue(rec["git"].startswith("git unavailable ("))


try:
    import numpy  # noqa: F401
    _HAVE_NUMPY = True
except ImportError:
    _HAVE_NUMPY = False

_NEEDS_NUMPY = unittest.skipUnless(
    _HAVE_NUMPY, "needs numpy (the runner's fill_offsets takes numpy arrays)")


class PrefillCkptOffsets(unittest.TestCase):
    """GDN prefill checkpoint offsets and their state blocks, the way serving builds them."""

    HASH, MAMBA = 64, 256

    class Units:
        """CPU stand-in for vllm-torchtpu `PrefillCheckpointUnits.fill_offsets`: zero `out`,
        then give each request whose query is longer than one hash block an offset (the real
        rule calls vLLM's `compute_mamba_prefill_checkpoints`; any nonzero value tests the
        plumbing)."""

        def __init__(self, hash_block, mamba_block):
            self.hash_block_size, self.mamba_block = hash_block, mamba_block
            self.calls = 0

        def fill_offsets(self, out, seq_lens, query_lens):
            import numpy as np
            self.calls += 1
            out[:] = 0
            for i in np.flatnonzero(query_lens > self.hash_block_size):
                s, q = int(seq_lens[i]), int(query_lens[i])
                end = (s // self.mamba_block) * self.mamba_block
                out[i] = max(end - (s - q), 1)

    @staticmethod
    def _ctx(with_field: bool):
        import dataclasses
        fields = [("num_reqs", int)]
        if with_field:
            fields.append(("mamba_prefill_ckpt_offsets", object, None))
        return dataclasses.make_dataclass("Ctx", fields)

    def _runner(self):
        return types.SimpleNamespace(
            _prefill_ckpt_units=self.Units(self.HASH, self.MAMBA))

    def _serving(self, units, rows, max_num_reqs):
        """What serving's `_prepare_inputs` computes for the same rows: fill_offsets on the
        full persistent buffer, with seq_lens and the scheduled tokens of the active rows."""
        import numpy as np
        out = np.zeros((max_num_reqs, ), dtype=np.int32)
        units.fill_offsets(out, np.asarray([s for _, s in rows],
                                           dtype=np.int32),
                           np.asarray([q for q, _ in rows], dtype=np.int32))
        return [int(x) for x in out]

    @_NEEDS_NUMPY
    def test_mixed_batch_matches_serving_and_is_nonzero(self):
        from core import forward_run as fr
        rows = [[1, 900], [1, 1200], [700,
                                      1500]]  # two decodes, one long chunk
        r = self._runner()
        got = fr._prefill_ckpt_offsets(self._ctx(True), r, rows, 8)
        want = self._serving(self.Units(self.HASH, self.MAMBA), rows, 8)
        self.assertEqual(got, want)
        self.assertEqual(got[:2], [0, 0])
        self.assertGreater(got[2], 0)
        self.assertEqual(got[3:], [0] * 5)
        self.assertEqual(r._prefill_ckpt_units.calls, 1)

    @_NEEDS_NUMPY
    def test_decode_only_batch_is_all_zero(self):
        from core import forward_run as fr
        got = fr._prefill_ckpt_offsets(self._ctx(True), self._runner(),
                                       [[1, 900], [1, 1200], [2, 400]], 8)
        self.assertEqual(got, [0] * 8)

    def test_older_context_or_no_units_takes_none(self):
        from core import forward_run as fr
        self.assertIsNone(
            fr._prefill_ckpt_offsets(self._ctx(False), self._runner(),
                                     [[700, 1500]], 8))
        r = types.SimpleNamespace(_prefill_ckpt_units=None)
        self.assertIsNone(
            fr._prefill_ckpt_offsets(self._ctx(True), r, [[700, 1500]], 8))

    def test_units_without_fill_offsets_is_refused_by_name(self):
        from core import forward_run as fr
        r = types.SimpleNamespace(_prefill_ckpt_units=object())
        with self.assertRaisesRegex(RuntimeError, "fill_offsets"):
            fr._prefill_ckpt_offsets(self._ctx(True), r, [[700, 1500]], 8)

    @staticmethod
    def _gather_ckpt_id(row, seq_len, block, offset, spec_blocks=0):
        """Pure mirror of vllm-torchtpu `attention_metadata._gather_prefill_ckpt_ids` for one
        row: the block at column state_col - 1, or -1 when offset is 0, the column is null or
        before the row, or the id reappears in the state / speculative tail."""
        col = min(max(seq_len - 1, 0) // block, len(row) - 1)
        if offset <= 0 or col - 1 < 0 or row[col - 1] == 0:
            return -1
        if row[col - 1] in row[col:col + spec_blocks + 1]:
            return -1
        return row[col - 1]

    def test_page_plan_reserves_the_checkpoint_block_serving_reads(self):
        from core import forward_run as fr
        rows = [[1, 900], [700, 1500]]
        groups = [{
            "gid": 0,
            "block_size": 16,
            "is_mamba": False,
            "width": 128
        }, {
            "gid": 1,
            "block_size": self.MAMBA,
            "is_mamba": True,
            "width": 8,
            "ckpt_window": 1,
            "prefill_ckpt": True
        }]
        # row 1 (a 700-token chunk) has a checkpoint, row 0 (a decode) has none; pure
        # Python, so this runs without numpy
        offsets = [0, 1]
        ckpt_rows = {1}
        pp = fr._page_plan(rows, groups, 4096, ckpt_rows=ckpt_rows)
        mamba = pp["tables"][1]
        ids = [
            self._gather_ckpt_id(mamba[i], s, self.MAMBA, offsets[i])
            for i, (_, s) in enumerate(rows)
        ]
        self.assertEqual(ids[0], -1)  # decode row: no checkpoint
        self.assertGreater(ids[1], 0)  # chunk row: a reserved block
        attn = {x for row in pp["tables"][0] for x in row if x}
        state = {
            row[min((s - 1) // self.MAMBA, 7)]
            for row, (_, s) in zip(mamba, rows)
        }
        self.assertNotIn(ids[1], attn | state)
        # without checkpoint rows the plan is unchanged from before
        plain = fr._page_plan(rows, groups, 4096)
        self.assertEqual(plain["tables"][1][0], mamba[0])
        self.assertEqual(sum(1 for x in plain["tables"][1][1] if x), 1)

    def test_page_plan_adds_no_checkpoint_block_without_prefill_ckpt_or_a_prior_column(
            self):
        from core import forward_run as fr
        mamba = {
            "gid": 1,
            "block_size": self.MAMBA,
            "is_mamba": True,
            "width": 8,
            "ckpt_window": 1
        }
        rows = [[1, 900], [700, 1500]]
        # a group without `prefill_ckpt`: a checkpoint row gets no extra block
        no_ckpt = fr._page_plan(rows, [dict(mamba)], 4096, ckpt_rows={1})
        self.assertEqual(sum(1 for x in no_ckpt["tables"][1][1] if x), 1)
        self.assertEqual(no_ckpt, fr._page_plan(rows, [dict(mamba)], 4096))
        # seq_len <= block_size puts the state block at column 0: no column before it
        short = [[1, 900], [self.MAMBA, self.MAMBA]]
        g = dict(mamba, prefill_ckpt=True)
        pp = fr._page_plan(short, [g], 4096, ckpt_rows={1})
        self.assertEqual(sum(1 for x in pp["tables"][1][1] if x), 1)
        self.assertEqual(pp, fr._page_plan(short, [g], 4096))

    def test_run_batch_passes_the_offsets_and_the_checkpoint_rows(self):
        import ast
        with open(os.path.join(SCRIPTS, "core", "forward_run.py"),
                  encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        fn = next(n for n in tree.body
                  if isinstance(n, ast.FunctionDef) and n.name == "_run_batch")
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
        names = {
            getattr(c.func, "id", getattr(c.func, "attr", ""))
            for c in calls
        }
        self.assertIn("_prefill_ckpt_offsets", names)
        self.assertNotIn("_dummy_prefill_ckpt_offsets", names)
        plan = next(c for c in calls
                    if getattr(c.func, "id", "") == "_page_plan")
        self.assertIn("ckpt_rows", {k.arg for k in plan.keywords})
        ctx = next(c for c in calls if getattr(c.func, "attr", "") ==
                   "AttentionMetadataBuilderContext")
        self.assertTrue(any(k.arg is None for k in ctx.keywords))

    def test_run_batch_context_carries_the_serving_offsets_once(self):
        """Runs `_run_batch`'s own context construction (from `ctx_kw = _ctx_kwargs(...)` to
        the `AttentionMetadataBuilderContext(...)` call) on CPU, with checkpoint units set.
        The context gets the serving offsets, not the dummy run's zeros, and the offsets key
        reaches the call once: unpacking a second dict with the same key raises TypeError."""
        import ast

        from core import forward_run as fr
        with open(os.path.join(SCRIPTS, "core", "forward_run.py"),
                  encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        fn = next(n for n in tree.body
                  if isinstance(n, ast.FunctionDef) and n.name == "_run_batch")

        def assigns(stmt, name):
            return isinstance(stmt, ast.Assign) and any(
                ast.unparse(t) == name for t in stmt.targets)

        start = next(i for i, s in enumerate(fn.body) if assigns(s, "ctx_kw"))
        end = next(i for i, s in enumerate(fn.body)
                   if assigns(s, "r._attn_metadata_builder_ctx"))
        segment = compile(
            ast.Module(body=fn.body[start:end + 1], type_ignores=[]),
            "_run_batch", "exec")

        class Ctx:

            def __init__(self, *, mamba_prefill_ckpt_offsets=None, **fields):
                self.mamba_prefill_ckpt_offsets = mamba_prefill_ckpt_offsets

        class Tensor(list):

            def to(self, device):
                return list(self)

        torch = types.SimpleNamespace(int32="int32",
                                      tensor=lambda x, dtype=None: Tensor(x))
        serving = [0, 640, 0, 0]  # a decode row and a 700-token prefill chunk
        for units, offsets, want in ((object(), serving, serving), (None, None,
                                                                    None)):
            with self.subTest(units=units is not None):
                r = types.SimpleNamespace(
                    _prefill_ckpt_units=units,
                    _dummy_prefill_ckpt_offsets=lambda n: [0] * n,
                    device="cpu",
                    mamba_slot_read_offsets=None,
                    _mamba_ckpt_window=1)
                env = dict(_ctx_kwargs=fr._ctx_kwargs,
                           tr=types.SimpleNamespace(
                               AttentionMetadataBuilderContext=Ctx),
                           r=r,
                           torch=torch,
                           num_reqs=len(serving),
                           ckpt_offsets=offsets,
                           q=[1, 700],
                           seq_lens=None,
                           query_start_loc=None,
                           request_distribution=None,
                           mamba_idx=None,
                           mamba_dist=None,
                           plan=types.SimpleNamespace(descriptor=None))
                try:
                    exec(segment, env)  # pylint: disable=exec-used
                except TypeError as e:
                    self.fail(f"the context call takes the offsets twice: {e}")
                self.assertEqual(
                    r._attn_metadata_builder_ctx.mamba_prefill_ckpt_offsets,
                    want)


if __name__ == "__main__":
    unittest.main()
