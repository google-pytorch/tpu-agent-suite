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
"""CPU tests for core/steps.py and core/mix.py: steps, step mix, mix plan, repeat merging and token paddings.

Run from scripts/workload-microbenchmark/: `python3 -m unittest discover tests`.
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)

from core.deploy import Deploy  # noqa: E402


class Steps(unittest.TestCase):
    D = Deploy(tp=16,
               dcp=16,
               ep=True,
               block_size=256,
               mnbt=4096,
               mns=8,
               spec_method="mtp",
               spec_tokens=3,
               prefix_caching=True)

    def test_parse_point(self):
        from core.steps import Point, parse_point
        self.assertEqual(parse_point("P90=299K/6K/1.4K@8"),
                         Point("P90", 299000, 6000, 1400, 8))
        with self.assertRaises(ValueError):
            parse_point("P90=299K/6K@8")

    def test_point_steps(self):
        from core.steps import Point, point_steps
        s = point_steps(Point("x", 65000, 1000, 200, 7), self.D, acc=3.0)
        # hit: 15 whole 4096-blocks of 65000, minus the MTP-dropped block
        self.assertEqual(s["hit"], 14 * 4096)
        self.assertEqual(s["computed"], 66000 - 14 * 4096)
        self.assertEqual(s["chunk_tokens"],
                         4096 - 6 * 4)  # 6 neighbours x 4 rows
        self.assertEqual(len(s["mixed"]["batches"]), s["chunks_full"])
        b = s["mixed"]["batches"][-1]
        self.assertEqual(sum(r["q"] for r in b), 4096)
        self.assertEqual((s["decode"]["tokens"], s["decode"]["bucket"]),
                         (28, 32))
        self.assertEqual(s["last_chunk"]["bucket"], 1024)  # 896 + 24 tokens

    def test_step_mix(self):
        from core.steps import step_mix
        m = step_mix(C=4, chunks=2, output=300, acc=3.0)
        # 8 mixed steps give 24 decode slots of the 400 needed; 376 / 4 decode-only steps
        self.assertEqual((m["mixed_steps"], m["decode_steps"]), (8, 94.0))


class StepMix(unittest.TestCase):
    """core/mix.py: a job's per-second step histogram + its requests -> the step mix."""
    D = Deploy(tp=16,
               dcp=16,
               ep=True,
               block_size=256,
               mnbt=4096,
               mns=8,
               spec_method="mtp",
               spec_tokens=3,
               prefix_caching=True)

    @staticmethod
    def _snap():
        # 0-99 s: one request decoding alone, 25 steps/s (40 ms, bucket <=8)
        # 100-102 s: a 3 s prefill step (no steps end, then one > 512-token step ends)
        # 103-109 s: nothing running (idle)
        rows = [[t, 0, 25, 0, 0, 0, 0, 1, 1, 1.0] for t in range(100)]
        rows += [[100, 0, 0, 0, 0, 0, 0, 2, 2, 2.0],
                 [101, 0, 0, 0, 0, 0, 0, 2, 2, 2.0],
                 [102, 0, 0, 0, 0, 0, 1, 2, 2, 2.0]]
        rows += [[t, 0, 0, 0, 0, 0, 0, 0, 0, 0.0] for t in range(103, 110)]

        def req(conv, turn, t0, t1, ttft, isl, osl):
            return {
                "conv": conv,
                "turn": turn,
                "kind": "main",
                "phase": "profiling",
                "t0": t0,
                "t1": t1,
                "isl": isl,
                "osl": osl,
                "ttft_ms": ttft,
                "error": False
            }

        return {
            "step_slices": {
                "rows": rows
            },
            "requests": [
                req("a", 1, 0.0, 103.0, 10.0, 100_000, 7000),
                req("b", 1, 99.5, 110.0, 3500.0, 50_000, 10)
            ]
        }

    def test_time_split_and_counts(self):
        from core import mix
        m = mix.build(self._snap(), self.D)
        self.assertAlmostEqual(m["measured_step_ms"]["D1-2"], 40.0, places=1)
        self.assertEqual(m["steps"], {
            "D1-2": 2500,
            "D3-4": 0,
            "D5-8": 0,
            "mixed": 1
        })
        sh = m["measured_share_of_wall"]
        self.assertAlmostEqual(sh["decode D1-2"], 100 / 110, places=3)
        self.assertAlmostEqual(sh["mixed"], 3 / 110, places=3)
        self.assertAlmostEqual(sh["idle"], 7 / 110, places=3)

    def test_cells_conserve_steps_and_share(self):
        from core import mix
        m = mix.build(self._snap(), self.D)
        dec = [c for c in m["cells"] if c["kind"] == "decode"]
        self.assertAlmostEqual(sum(c["steps"] for c in dec), 2500, delta=0.5)
        self.assertAlmostEqual(sum(c["share"] for c in m["cells"]),
                               1.0,
                               places=3)
        self.assertTrue(all(c["batch"] == 1
                            for c in dec))  # one request decoding
        mx = [c for c in m["cells"] if c["kind"] == "mixed"]
        self.assertTrue(mx and all(c["chunk"] == 4096 - c["batch"] * 4
                                   for c in mx))

    def test_no_slices_is_an_error_not_a_guess(self):
        from core import mix
        with self.assertRaises(ValueError):
            mix.build({"requests": [], "step_slices": None}, self.D)


class DecodeClasses(unittest.TestCase):
    """The decode classes follow from the job: tokens per request (1 + MTP k) and mns."""
    EDGES = ["1.0", "8.0", "16.0", "32.0", "512.0", "+Inf"]

    @staticmethod
    def _deploy(spec_tokens, mns):
        return Deploy(tp=8,
                      mnbt=4096,
                      mns=mns,
                      spec_method="mtp" if spec_tokens else None,
                      spec_tokens=spec_tokens)

    def _classes(self, spec_tokens, mns):
        from core import mix
        return [(n, lo, hi, bins) for n, lo, hi, bins in mix.decode_classes(
            self.EDGES, self._deploy(spec_tokens, mns))]

    def test_mtp3_mns8_is_the_reference_split(self):
        # the <=1-token bin holds no whole 4-token request: it joins D1-2
        self.assertEqual(self._classes(3, 8), [("D1-2", 1, 2, [0, 1]),
                                               ("D3-4", 3, 4, [2]),
                                               ("D5-8", 5, 8, [3])])

    def test_no_mtp_counts_one_token_per_request(self):
        self.assertEqual(self._classes(0, 8), [("D1", 1, 1, [0]),
                                               ("D2-8", 2, 8, [1])])

    def test_more_running_requests_add_classes(self):
        self.assertEqual([c[0] for c in self._classes(3, 16)],
                         ["D1-2", "D3-4", "D5-8", "D9-16"])
        self.assertEqual([c[0] for c in self._classes(0, 64)],
                         ["D1", "D2-8", "D9-16", "D17-32", "D33-64"])

    def test_no_mtp_mix_reads_batch_from_the_right_bin(self):
        # 0-99 s: four requests decoding without MTP, 25 steps/s of 4 tokens (bin <=8)
        from core import mix
        rows = [[t, 0, 25, 0, 0, 0, 0, 4, 4, 4.0] for t in range(100)]

        def req(c):
            return {
                "conv": c,
                "turn": 1,
                "kind": "main",
                "phase": "profiling",
                "t0": 0.0,
                "t1": 100.0,
                "ttft_ms": 1.0,
                "isl": 1000,
                "osl": 2500,
                "error": False
            }

        m = mix.build(
            {
                "step_slices": {
                    "edges": self.EDGES,
                    "rows": rows
                },
                "requests": [req(c) for c in "abcd"]
            }, self._deploy(0, 8))
        self.assertEqual(m["steps"], {"D1": 0, "D2-8": 2500, "mixed": 0})
        dec = [c for c in m["cells"] if c["kind"] == "decode"]
        self.assertTrue(dec and all(c["class"] == "D2-8" for c in dec))
        batch = sum(c["batch"] * c["steps"] for c in dec) / 2500
        self.assertAlmostEqual(batch, 4.0, places=2)  # MTP-4 rule would say 1


class MixPlan(unittest.TestCase):
    D = StepMix.D

    def _mix(self):

        def cell(name, kind, cls, b, ctx, steps, share, **kw):
            return {
                "name": name,
                "kind": kind,
                "class": cls,
                "batch": b,
                "context": ctx,
                "steps": steps,
                "share": share,
                "measured_step_ms": 1.0,
                **kw
            }

        return {
            "rows_per_decode":
            4,
            "busy_s":
            100.0,
            "idle_s":
            5.0,
            "steps": {},
            "measured_share_of_wall": {},
            "measured_step_ms": {},
            "cells": [
                cell("d1", "decode", "D1-2", 1, 100_000, 1000, 0.6),
                cell("d2", "decode", "D1-2", 2, 300_000, 400, 0.3),
                cell("m2",
                     "mixed",
                     "mixed",
                     2,
                     150_000,
                     10,
                     0.099,
                     chunk=4088,
                     prefix=40_000),
                cell("tiny", "decode", "D5-8", 6, 100_000, 1, 0.001)
            ]
        }

    def test_entries(self):
        from core.steps import mix_steps, token_paddings
        e = {
            x["point"]["name"]: x
            for x in mix_steps(
                self._mix(), self.D, token_paddings(4096), min_share=0.002)
        }
        self.assertNotIn("tiny", e)  # under min_share
        self.assertEqual(
            (e["d1"]["decode"]["tokens"], e["d1"]["decode"]["bucket"]),
            (4, 16))
        self.assertEqual(e["d1"]["mixed"]["batches"], [])
        b = e["m2"]["mixed"]["batches"][0]
        self.assertEqual(sum(r["q"] for r in b),
                         4096)  # decode first, chunk fills
        self.assertEqual(b[-1], {"q": 4088, "seq": 40_000 + 4088})
        self.assertEqual(len(e["m2"]["decode"]["batch"]),
                         2)  # its decode rows alone
        self.assertEqual([n for n, x in e.items() if x["profile"]],
                         ["d1", "m2"])

    def test_top_keeps_the_heaviest_and_a_floor_kind_and_profiles_all(self):
        from core.steps import (mix_steps, steps_per_shape, token_paddings,
                                top_cells)
        mx = self._mix()
        mx["cells"][2][
            "share"] = 0.12  # mixed carries >= 10% but is lighter than d1, d2
        mx["cells"].insert(2, {**mx["cells"][1], "name": "d3", "share": 0.2})
        self.assertEqual([c["name"] for c in top_cells(mx["cells"], 2)],
                         ["d1", "m2"])
        self.assertEqual([c["name"] for c in top_cells(mx["cells"], 3)],
                         ["d1", "d2", "m2"])
        with self.assertRaises(ValueError):
            top_cells(mx["cells"], 6)
        e = mix_steps(mx, self.D, token_paddings(4096), top=3)
        self.assertTrue(all(x["profile"] for x in e))
        # decode: 1 batch x 10 x 2 + 5 profiled; mixed: (chunk + its decode rows) x that
        self.assertEqual([steps_per_shape(x, 10, 2, 5) for x in e],
                         [25, 25, 50])

    def test_forward_run_times_cells_and_rolls_up(self):
        from core import forward_run as fr
        from core.steps import plan

        class Engine:  # ms = 10 per request + 1000 for the 4096 bucket

            def collective_rpc(self, fn, args):
                if fn is fr._last_inputs:  # the batch's input record (rank 0)
                    return [None]
                rows, bucket, iters = args[:3]  # + the verify-window width
                return [
                    [10.0 * len(rows) +
                     (1000.0 if bucket == 4096 else 0.0)] * iters
                ]

        pl = plan([], self.D, 3.0, "given", mix=self._mix(), min_share=0.002)

        class A:
            iters = 2

        reps = [fr._time_points(Engine(), pl, 0.5, A, r)[0] for r in range(2)]
        pts = fr._merge_repeats(reps)
        m = {p["point"]["name"]: p["twin_model"] for p in pts}
        self.assertEqual((m["d1"]["step_ms"], m["d2"]["step_ms"]),
                         (10.0, 20.0))
        self.assertEqual((m["m2"]["step_ms"], m["m2"]["chunk_ms"]),
                         (1030.0, 1010.0))
        r = fr._mix_rollup(pl, pts)
        self.assertAlmostEqual(r["busy_twin_s"],
                               (1000 * 10 + 400 * 20 + 10 * 1030) / 1e3)
        window = fr._time_points(Engine(), pl, 0.5, A, 0)[1]
        self.assertEqual([w[0] for w in window],
                         ["d1/decode", "m2/mixed/chunk0", "m2/decode"])
        # the sample-stage warm-up covers every TIMED shape, profiled or not (d2 is not)
        self.assertEqual([(x[0], x[2]) for x in fr._plan_shapes(pl, 0.5)],
                         [("d1/decode", 16), ("d2/decode", 16),
                          ("m2/mixed/chunk0", 4096), ("m2/decode", 16)])


class MergeRepeats(unittest.TestCase):

    def test_median_of_repeat_medians_and_all_kept(self):
        from core.forward_run import _merge_repeats

        def rep(m, d):
            return [{
                "point": {
                    "name": "P"
                },
                "twin_model": {},
                "mixed_ms": [{
                    "chunk": 0,
                    "median_after_first": m,
                    "all": [m + 5, m, m]
                }],
                "decode_ms": {
                    "median_after_first": d,
                    "all": [d, d, d]
                },
                "last_chunk_ms":
                None
            }]

        out = _merge_repeats(
            [rep(300.0, 4.0),
             rep(310.0, 5.0),
             rep(305.0, 4.5)])
        x = out[0]["mixed_ms"][0]
        self.assertEqual(x["median_after_first"], 305.0)
        self.assertEqual(x["by_repeat"], [300.0, 310.0, 305.0])
        self.assertEqual(len(x["all"]), 3)
        self.assertAlmostEqual(x["spread_pct"], 100 * 10 / 305, places=1)
        self.assertEqual(out[0]["decode_ms"]["median_after_first"], 4.5)


class TokenPaddings(unittest.TestCase):

    def test_runner_rule(self):
        from core.steps import bucket, token_paddings
        self.assertEqual(token_paddings(4096),
                         [16, 32, 64, 128, 256, 512, 1024, 2048, 4096])
        self.assertEqual(token_paddings(5000)[-2:],
                         [4096, 5000])  # last bucket = mnbt
        self.assertEqual(
            token_paddings(4096, {"TPU_TOKEN_BUCKET_EXTRA": "24,9000"})[:3],
            [16, 24, 32])
        self.assertEqual(token_paddings(4096, compile_sizes=[4096, 32]),
                         [32, 4096])
        self.assertEqual(bucket(28, token_paddings(4096)), 32)
        self.assertEqual(bucket(4096, token_paddings(4096)), 4096)
        with self.assertRaises(ValueError):
            bucket(4097, token_paddings(4096))


class SummaryCellsMix(unittest.TestCase):
    """A serving_benchmark.py source (Mistral-Small-24B, TP2xDP4, mns 256, 128-token pages, an
    851,456-token pool per engine): its mix is modelled per engine, with admission applied."""

    D = None

    def setUp(self):
        from core.deploy import Deploy
        self.D = Deploy(tp=2, dp=4, block_size=128, mnbt=2048, mns=256)
        self.cells = [
            {
                "cell": "isl8192_osl1024_c128",
                "isl": 8192,
                "osl": 1024,
                "concurrency": 128,
                "requests": 512,
                "duration_s": 120.0
            },
            {
                "cell": "isl8192_osl1024_c1024",
                "isl": 8192,
                "osl": 1024,
                "concurrency": 1024,
                "requests": 2048,
                "duration_s": 360.0
            },
        ]

    def test_client_concurrency_is_split_over_dp(self):
        from core import mix
        c, why = mix.admitted_concurrency(128, 8192, 1024, self.D, 851456)
        self.assertEqual(c, 32)
        self.assertTrue(any("4 DP engines" in w for w in why))

    def test_kv_admission_caps_the_batch(self):
        from core import mix

        # 256 per engine would need 256 x 8,704 tokens; the pool holds 97 such requests
        c, why = mix.admitted_concurrency(1024, 8192, 1024, self.D, 851456)
        self.assertEqual(c, 851456 // 8704)
        self.assertTrue(any("KV admission" in w for w in why))
        # no pool known: only max-num-seqs caps it
        c, _ = mix.admitted_concurrency(1024, 8192, 1024, self.D, None)
        self.assertEqual(c, 256)

    def test_cells_have_steps_and_shares(self):
        from core import mix
        m = mix.from_summary_cells(self.cells, self.D, 851456)
        names = [c["name"] for c in m["cells"]]
        self.assertEqual(names, [
            "isl8192_osl1024_c128-mixed", "isl8192_osl1024_c128-decode",
            "isl8192_osl1024_c1024-mixed", "isl8192_osl1024_c1024-decode"
        ])
        self.assertAlmostEqual(sum(c["share"] for c in m["cells"]),
                               1.0,
                               places=2)
        for c in m["cells"]:
            self.assertGreater(c["steps"], 0)
            self.assertLessEqual(c["batch"], 97)
        dec = m["cells"][3]
        self.assertEqual(dec["batch"], 97)
        self.assertEqual(m["cells"][2]["batch"], 96)

    def test_mix_steps_accepts_the_modelled_mix(self):
        from core import mix, steps
        m = mix.from_summary_cells(self.cells, self.D, 851456)
        pl = steps.plan([], self.D, 1.0, "test", mix=m, top=2)
        kept = [s for s in pl["points"] if s.get("cell")]
        self.assertEqual(len(kept), 2)
        self.assertGreater(pl["mix"]["share_kept"], 0)
        self.assertEqual(pl["mix"]["share_basis"], "step_count")

    def test_no_mixed_step_runs_past_its_prompt(self):
        from core import mix, steps

        # 8192 tokens: two chunks and a rest, one and a rest, less than one
        for mnbt, prefix in ((3000, 2969), (7940, 0), (16384, 0)):
            d = Deploy(tp=2, dp=4, block_size=128, mnbt=mnbt, mns=256)
            m = mix.from_summary_cells(self.cells, d, None)
            self.assertEqual(m["cells"][0]["prefix"], prefix)
            pl = steps.plan([], d, 1.0, "test", mix=m, top=4)
            for e in pl["points"]:
                for batch in e["mixed"].get("batches") or []:
                    self.assertLessEqual(batch[-1]["seq"], 8192)

    def _sweep(self):
        """An 8k/1k concurrency sweep c1..c256 on TP2 x DP4, mns 128, mnbt 8192: by step
        count its mixed cells are a few percent of the mix (they are ~5x more by time)."""
        from core.deploy import Deploy
        d = Deploy(tp=2, dp=4, block_size=64, mnbt=8192, mns=128)
        cells = [{
            "cell": f"isl8192_osl1024_c{c}",
            "isl": 8192,
            "osl": 1024,
            "concurrency": c,
            "requests": 8 * c,
            "duration_s": 120.0 + 2.0 * c
        } for c in (1, 2, 4, 8, 16, 32, 64, 128, 256)]
        return d, cells

    def test_top_plan_keeps_a_mixed_cell_and_the_budget_bucket(self):
        from core import mix, steps
        d, cells = self._sweep()
        m = mix.from_summary_cells(cells, d, None)
        mixed_share = sum(c["share"] for c in m["cells"]
                          if c["kind"] == "mixed")
        self.assertLess(mixed_share, steps.TOP_KIND_FLOOR)
        # the 10% floor alone picks five decode cells: the plan that could not boot
        self.assertEqual({c["kind"]
                          for c in steps.top_cells(m["cells"], 5)}, {"decode"})
        pl = steps.plan([], d, 1.0, "test", mix=m, top=5)
        kinds = [s["cell"]["kind"] for s in pl["points"] if s.get("cell")]
        self.assertEqual(len(kinds), 5)
        self.assertIn("mixed", kinds)
        self.assertEqual(pl["compile_buckets"][-1], d.mnbt)
        self.assertIn("every kind", pl["top"]["rule"])

    def test_measured_mix_keeps_the_floor(self):
        from core import steps
        self.assertEqual(
            steps.kind_floor({"measured_step_ms": {
                "mixed": 1.0
            }}), steps.TOP_KIND_FLOOR)
        self.assertEqual(steps.kind_floor({"measured_step_ms": None}), 0.0)

    def test_min_share_never_drops_the_only_mixed_cells_of_a_modelled_mix(
            self):
        from core import mix, steps
        d, cells = self._sweep()
        m = mix.from_summary_cells(cells[:1], d,
                                   None)  # c1: prefill is 0.1% of its steps
        self.assertLess(m["cells"][0]["share"], 0.002)
        pl = steps.plan([], d, 1.0, "test", mix=m, min_share=0.002, top=2)
        self.assertEqual({s["cell"]["kind"]
                          for s in pl["points"]}, {"mixed", "decode"})
        # without --top, --min-share still drops it (and reports the kept share)
        pl = steps.plan([], d, 1.0, "test", mix=m, min_share=0.002)
        self.assertEqual({s["cell"]["kind"] for s in pl["points"]}, {"decode"})

    def test_decode_only_points_still_compile_mnbt(self):
        from core import steps
        d, _ = self._sweep()
        # 100 new tokens < one chunk: no full mixed step, only the decode batch is run
        pl = steps.plan([steps.parse_point("x=0/100/1000@4")], d, 1.0, "test")
        self.assertEqual(pl["points"][0]["mixed"]["batches"], [])
        self.assertEqual(pl["compile_buckets"], [16, d.mnbt])
        # explicit served compile sizes: their largest, which covers mnbt
        pl = steps.plan([steps.parse_point("x=0/100/1000@4")],
                        d,
                        1.0,
                        "test",
                        compile_sizes=[1, 2, 4, 8, 16, 32, 64, 128, 8192])
        self.assertEqual(pl["compile_buckets"], [4, 8192])

    def test_points_budget_below_mnbt_still_compiles_mnbt(self):
        from core import steps
        d, _ = self._sweep()
        self.assertGreater(d.mnbt, 1024)
        pl = steps.plan([steps.parse_point("x=0/100/1000@4")],
                        d,
                        1.0,
                        "test",
                        budget=1024)
        self.assertIn(1024, pl["compile_buckets"])
        self.assertEqual(pl["compile_buckets"][-1], d.mnbt)


class DataParallelConcurrency(unittest.TestCase):
    """A client concurrency above one engine's max-num-seqs is fine when DP splits it."""

    def setUp(self):
        from core.deploy import Deploy
        self.D = Deploy(tp=4, dp=2, block_size=128, mnbt=2048, mns=16)

    def test_summary_cell_above_max_num_seqs_plans_per_engine(self):
        # the shape of a DP2 serving_benchmark.py source: c32 against mns 16
        from core import mix, steps
        cells = [{
            "cell": "isl1024_osl1024_c32",
            "isl": 1024,
            "osl": 1024,
            "concurrency": 32,
            "requests": 320,
            "duration_s": 60.0
        }]
        m = mix.from_summary_cells(cells, self.D, None)
        self.assertEqual(m["cells"][1]["batch"], 16)
        pl = steps.plan([], self.D, 1.0, "test", mix=m)
        self.assertTrue(pl["points"])

    def test_typed_point_above_max_num_seqs_says_it_is_per_engine(self):
        from core.steps import Point, point_steps
        with self.assertRaises(ValueError) as cm:
            point_steps(Point("p", 0, 1024, 1024, 32), self.D, acc=1.0)
        msg = str(cm.exception)
        self.assertIn("per engine", msg)
        self.assertIn("data-parallel 2", msg)
        self.assertIn("@16", msg)

    def test_uneven_client_concurrency_splits_per_engine(self):
        # c24 over DP2 is 12 per engine, below the mns cap of 16
        from core import mix
        from core.steps import Point, point_steps
        cells = [{
            "cell": "isl1024_osl1024_c24",
            "isl": 1024,
            "osl": 1024,
            "concurrency": 24,
            "requests": 240,
            "duration_s": 60.0
        }]
        m = mix.from_summary_cells(cells, self.D, None)
        self.assertEqual(m["cells"][1]["batch"], 12)
        with self.assertRaises(ValueError) as cm:
            point_steps(Point("p", 0, 1024, 1024, 24), self.D, acc=1.0)
        self.assertIn("@12", str(cm.exception))

    def test_concurrency_below_one_gets_no_per_engine_hint(self):
        from core.steps import Point, point_steps
        with self.assertRaises(ValueError) as cm:
            point_steps(Point("p", 0, 1024, 1024, 0), self.D, acc=1.0)
        self.assertNotIn("per engine", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
