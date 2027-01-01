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
"""propose.py's fast-stack bundle: compatible same-mesh levers in one arm.

The hill-climb's serving lane keeps one candidate per round, so levers that
only pay off together lose one at a time. The bundle applies every compatible
same-mesh knob candidate at once, with a bisection plan for when it fails.
"""

import importlib.util
import json
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

# pylint: disable=g-import-not-at-top,wrong-import-position
import events_test as fixtures  # noqa: E402
import propose  # noqa: E402

_GEMMA4 = ("gemma4_8k1k_prefill.parquet", "prefill", "8192:1024:128")
_BENCH = {"tp": 1, "dp": 8, "patches": [], "env": {}, "vllm_args": []}


def _knob(cid,
          *,
          env=None,
          argv=None,
          add=None,
          remove=None,
          tp=1,
          dp=8,
          patches=None):
    sc = {"tp": tp, "dp": dp, "patches": list(patches or [])}
    return {
        "cand_id": cid,
        "kind": "knob",
        "status": "unmeasured",
        "argv_set": dict(argv or {}),
        "argv_add_flags": list(add or []),
        "argv_remove_flags": list(remove or []),
        "env_set": dict(env or {}),
        "additional_config_set": {},
        "serving_change": sc,
        "provenance": {},
    }


class FastStackBundleTest(unittest.TestCase):

    def test_compatible_levers_become_one_arm(self):
        entries = [
            _knob("s-fused-ep", env={"USE_MOE_FUSED_EP_KERNEL": "1"}),
            _knob("s-skip-pad", env={"TPU_MOE_SKIP_PADDED_TOKENS": "1"}),
            _knob("s-kv-fp8", argv={"--kv-cache-dtype": "fp8"}),
            _knob("s-mns", argv={"--max-num-seqs": "64"}),
        ]
        b = propose.fast_stack_bundle(entries, _BENCH)
        self.assertEqual(b["cand_id"], propose.FAST_STACK_BUNDLE_ID)
        self.assertEqual(b["members"],
                         ["s-fused-ep", "s-skip-pad", "s-kv-fp8", "s-mns"])
        env = b["serving_change"]["env"]
        self.assertEqual(env["USE_MOE_FUSED_EP_KERNEL"], "1")
        self.assertEqual(env["TPU_MOE_SKIP_PADDED_TOKENS"], "1")
        self.assertIn("--kv-cache-dtype", b["serving_change"]["vllm_args"])
        self.assertEqual(b["serving_change"]["max_num_seqs"], 64)
        # FP8 KV changes precision: the bundle needs the task-accuracy gate.
        self.assertTrue(b["quality_gate"]["required"])
        self.assertEqual(b["quality_gate"]["members"], ["s-kv-fp8"])
        self.assertIn("token-level parity is informational",
                      b["quality_gate"]["rule"])

    def test_conflicting_mesh_and_patch_candidates_stay_out(self):
        entries = [
            _knob("s-mns-64", argv={"--max-num-seqs": "64"}),
            _knob("s-mns-128", argv={"--max-num-seqs": "128"}),  # conflicts
            _knob("s-prefix-on", add=["--enable-prefix-caching"]),
            _knob("s-prefix-off", remove=["--enable-prefix-caching"]),
            _knob("m-tp2", env={"X": "1"}, tp=2, dp=4),  # moves the mesh
            _knob("s-patched", env={"Y": "1"}, patches=["p.patch"]),
            dict(_knob("m-layout"), kind="mesh"),
            _knob("s-vocab", env={"TPU_DP_VOCAB_PARALLEL": "1"}),
        ]
        b = propose.fast_stack_bundle(entries, _BENCH)
        self.assertEqual(b["members"], ["s-mns-64", "s-prefix-on", "s-vocab"])
        self.assertFalse(b["quality_gate"]["required"])

    def test_fp8_kv_spellings_do_not_conflict(self):
        b = propose.fast_stack_bundle([
            _knob("s-d12", argv={"--kv-cache-dtype": "fp8_e4m3"}),
            _knob("h-w-1", argv={"--kv-cache-dtype": "fp8"}),
            _knob("s-env", env={"A": "1"}),
        ], _BENCH)
        # The hypothesis' FP8 KV is the detector's: it adds nothing.
        self.assertEqual(b["members"], ["s-d12", "s-env"])
        # With a second setting the same spelling is not a conflict: it joins.
        b = propose.fast_stack_bundle([
            _knob("s-d12", argv={"--kv-cache-dtype": "fp8_e4m3"}),
            _knob("h-w-2", argv={"--kv-cache-dtype": "fp8"}, env={"B": "1"}),
        ], _BENCH)
        self.assertEqual(b["members"], ["s-d12", "h-w-2"])

    def test_a_flag_and_its_no_form_conflict(self):
        # `--no-async-scheduling` turns off what `--async-scheduling` turns
        # on: the later one stays out of the bundle.
        b = propose.fast_stack_bundle([
            _knob("s-async", add=["--async-scheduling"]),
            _knob("s-env", env={"A": "1"}),
            _knob("h-no-async", add=["--no-async-scheduling"]),
        ], _BENCH)
        self.assertEqual(b["members"], ["s-async", "s-env"])
        self.assertNotIn("--no-async-scheduling",
                         b["serving_change"]["vllm_args"])

    def test_one_lever_is_not_a_bundle(self):
        self.assertIsNone(
            propose.fast_stack_bundle([
                _knob("s-a", env={"A": "1"}),
                _knob("m-b", env={"B": "1"}, tp=2, dp=4)
            ], _BENCH))

    def test_bisection_drops_the_riskiest_lever_first(self):
        entries = [
            _knob("s-env", env={"TPU_MOE_SKIP_PADDED_TOKENS": "1"}),
            _knob("s-mns", argv={"--max-num-seqs": "128"}),
            _knob("s-kv-fp8", argv={"--kv-cache-dtype": "fp8"}),
        ]
        plan = propose.fast_stack_bundle(entries, _BENCH)["bisection_plan"]
        # FP8 KV, then the batch size. Dropping FP8 KV alone would leave
        # exactly the throughput-only twin, which wave 1 already measured:
        # that step is skipped, here and after an accuracy failure.
        self.assertEqual(plan["on_startup_failure"], [{
            "drop_cand_ids": ["s-kv-fp8", "s-mns"],
            "keep_members": ["s-env"]
        }])
        self.assertEqual(plan["on_accuracy_failure"], [])
        self.assertEqual(plan["on_throughput_loss"][0]["measure_together"],
                         [["s-env", "s-mns"], ["s-kv-fp8"]])
        # The throughput levers alone, benched beside the bundle.
        self.assertEqual(plan["perf_only"], ["s-env", "s-mns"])

    def test_bisection_compares_steps_with_the_real_twin(self):
        # s-hbm mixes a batch size with FP8 KV: the twin keeps its batch size
        # (s-hbm-throughput), so keeping s-env alone is a different arm.
        entries = [
            _knob("s-env", env={"A": "1"}),
            _knob("s-hbm",
                  argv={
                      "--max-num-seqs": "128",
                      "--kv-cache-dtype": "fp8"
                  }),
        ]
        bundle = propose.fast_stack_bundle(entries, _BENCH)
        plan = bundle["bisection_plan"]
        twin = propose.perf_only_twin(bundle, entries, _BENCH)
        self.assertEqual(twin["members"], ["s-env", "s-hbm-throughput"])
        self.assertIn(["s-env"],
                      [s["keep_members"] for s in plan["on_startup_failure"]])
        self.assertIn(["s-env"],
                      [s["keep_members"] for s in plan["on_accuracy_failure"]])

    def test_twin_keeps_the_throughput_part_of_a_mixed_member(self):
        entries = [
            _knob("s-d36",
                  argv={
                      "--kv-cache-dtype": "fp8",
                      "--max-num-seqs": "128",
                      "--gpu-memory-utilization": "0.90"
                  }),
            _knob("s-env", env={"A": "1"}),
        ]
        bundle = propose.fast_stack_bundle(entries, _BENCH)
        twin = propose.perf_only_twin(bundle, entries, _BENCH)
        self.assertEqual(twin["members"], ["s-d36-throughput", "s-env"])
        self.assertEqual(twin["argv_set"], {
            "--max-num-seqs": "128",
            "--gpu-memory-utilization": "0.90"
        })
        self.assertNotIn("--kv-cache-dtype",
                         twin["serving_change"]["vllm_args"])

    def test_a_utilization_that_is_no_number_is_its_own_arm(self):
        entries = [
            _knob("s-gmu", argv={"--gpu-memory-utilization": "0.94"}),
            _knob("s-env-a", env={"A": "1"}),
            _knob("s-env-b", env={"B": "1"}),
        ]
        # A number joins the bundle, at any value.
        self.assertEqual(
            propose.fast_stack_bundle(entries, _BENCH)["members"],
            ["s-gmu", "s-env-a", "s-env-b"])
        # A value that is no number is a server that may not start.
        for high in ({
                "argv": {
                    "--gpu-memory-utilization": "auto"
                }
        }, {
                "add": ["--gpu-memory-utilization"]
        }, {
                "remove": ["--gpu-memory-utilization"]
        }):
            entries[0] = _knob("s-gmu-high", **high)
            bundle = propose.fast_stack_bundle(entries, _BENCH)
            self.assertEqual(bundle["members"], ["s-env-a", "s-env-b"], high)

    def test_no_perf_only_twin_without_quality_members(self):
        plan = propose.fast_stack_bundle([
            _knob("s-a", env={"A": "1"}),
            _knob("s-b", env={"B": "1"}),
        ], _BENCH)["bisection_plan"]
        self.assertEqual(plan["perf_only"], [])

    def test_perf_only_twin_is_the_bundle_without_quality_members(self):
        entries = [
            _knob("s-env", env={"TPU_MOE_SKIP_PADDED_TOKENS": "1"}),
            _knob("s-mns", argv={"--max-num-seqs": "128"}),
            _knob("s-kv-fp8", argv={"--kv-cache-dtype": "fp8"}),
        ]
        bundle = propose.fast_stack_bundle(entries, _BENCH)
        twin = propose.perf_only_twin(bundle, entries, _BENCH)
        self.assertEqual(twin["cand_id"], propose.FAST_STACK_PERF_ID)
        self.assertEqual(twin["members"], ["s-env", "s-mns"])
        self.assertFalse(twin["quality_gate"]["required"])
        self.assertNotIn("--kv-cache-dtype",
                         twin["serving_change"]["vllm_args"])
        self.assertEqual(
            twin["serving_change"]["env"]["TPU_MOE_SKIP_PADDED_TOKENS"], "1")
        # One throughput member: the twin is that member's change.
        single = propose.fast_stack_bundle(entries[1:], _BENCH)
        one = propose.perf_only_twin(single, entries[1:], _BENCH)
        self.assertEqual(one["members"], ["s-mns"])
        self.assertEqual(one["argv_set"], {"--max-num-seqs": "128"})
        self.assertNotIn("bundle_member_of", one)

    def test_member_cap(self):
        entries = [_knob(f"s-{i}", env={f"E{i}": "1"}) for i in range(15)]
        b = propose.fast_stack_bundle(entries, _BENCH)
        self.assertEqual(len(b["members"]), propose._MAX_BUNDLE_MEMBERS)

    def test_same_change_reads_fp8_kv_spellings_as_one(self):
        # `fp8` and `fp8_e4m3` are one KV dtype, and `--flag=value` is
        # `--flag value`: a hypothesis spelled either way merges with the
        # detector's candidate instead of becoming a second arm.
        def sc(*args):
            return {"env": {}, "vllm_args": list(args), "patches": []}

        same = propose._same_change  # pylint: disable=protected-access
        self.assertTrue(
            same(sc("--kv-cache-dtype", "fp8"),
                 sc("--kv-cache-dtype", "fp8_e4m3")))
        self.assertTrue(
            same(sc("--kv-cache-dtype=fp8"), sc("--kv-cache-dtype",
                                                "fp8_e4m3")))
        self.assertTrue(
            same(sc("--async-scheduling", "--kv-cache-dtype=fp8"),
                 sc("--async-scheduling", "--kv-cache-dtype", "fp8")))
        self.assertFalse(
            same(sc("--kv-cache-dtype=fp8"), sc("--kv-cache-dtype",
                                                "fp8_e5m2")))
        self.assertFalse(
            same(sc("--async-scheduling", "--kv-cache-dtype", "fp8"),
                 sc("--kv-cache-dtype", "fp8")))

    def test_quantization_env_switches_need_the_accuracy_gate(self):
        # A member that quantizes through an env switch changes precision
        # like `--quantization`: it must not land in the throughput-only
        # twin, which is kept with no accuracy check.
        entries = [
            _knob("s-env", env={"TPU_MOE_SKIP_PADDED_TOKENS": "1"}),
            _knob("s-qol", env={"QUANTIZE_ON_LOAD": "fp8"}),
            _knob("s-w4a8", env={"MOE_FUSED_EP_ENABLE_W4A8": "1"}),
            _knob("s-kvs", add=["--calculate-kv-scales"]),
        ]
        bundle = propose.fast_stack_bundle(entries, _BENCH)
        self.assertEqual(bundle["quality_gate"]["members"],
                         ["s-qol", "s-w4a8", "s-kvs"])
        twin = propose.perf_only_twin(bundle, entries, _BENCH)
        self.assertEqual(twin["members"], ["s-env"])
        self.assertNotIn("QUANTIZE_ON_LOAD", twin["serving_change"]["env"])

    def test_twin_strips_a_quantization_env_switch_from_a_mixed_member(self):
        # A member that mixes an env quantization switch with FP8 KV and a
        # batch size: the twin keeps only the batch size. If the env
        # prefixes were not quality keys, QUANTIZE_ON_LOAD would leak into
        # s-fast-stack-perf, which is kept with no accuracy check.
        entries = [
            _knob("s-env", env={"TPU_MOE_SKIP_PADDED_TOKENS": "1"}),
            _knob("s-mixed",
                  env={"QUANTIZE_ON_LOAD": "fp8"},
                  argv={
                      "--kv-cache-dtype": "fp8",
                      "--max-num-seqs": "128"
                  }),
        ]
        bundle = propose.fast_stack_bundle(entries, _BENCH)
        twin = propose.perf_only_twin(bundle, entries, _BENCH)
        self.assertEqual(twin["members"], ["s-env", "s-mixed-throughput"])
        self.assertEqual(twin["argv_set"], {"--max-num-seqs": "128"})
        self.assertNotIn("QUANTIZE_ON_LOAD", twin["serving_change"]["env"])
        self.assertEqual(
            twin["serving_change"]["env"]["TPU_MOE_SKIP_PADDED_TOKENS"], "1")

    def test_precision_keys_cover_the_accuracy_gate(self):
        # Every flag and env prefix the accuracy gate classifies as
        # quantization is a precision member here.
        spec = importlib.util.spec_from_file_location(
            "accuracy_gate",
            os.path.join(_HERE, "..", "accuracy-check", "accuracy_gate.py"))
        gate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gate)
        for flag in gate.QUANT_CLI_FLAGS:
            self.assertTrue(propose._is_precision_key(flag), flag)
        for prefix in gate.QUANT_ENV_PREFIXES:
            self.assertTrue(propose._is_precision_key(prefix + "X"), prefix)


class ProposeWithBundleTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.gemma4 = fixtures._findings("gemma4", _GEMMA4)
        cls.gpt_oss = fixtures._load(fixtures._CONFIGS, "gpt-oss-20b.json")

    def _propose(self, hyps, max_candidates=5):
        payload, bench = self.gemma4
        return propose.propose(payload,
                               bench,
                               self.gpt_oss,
                               fixtures._HBM,
                               devices=8,
                               hypotheses=hyps,
                               max_candidates=max_candidates)

    def test_round_levers_land_in_one_bundle_first(self):
        hyps = [
            {
                "source": "tpu-performance-optimization",
                "id": "g1.h1",
                "lever": "`VLLM_TEST_ONLY_ENV_A=1`"
            },
            {
                "source": "tpu-performance-optimization",
                "id": "g1.h2",
                "lever": "`VLLM_TEST_ONLY_ENV_B=1`"
            },
        ]
        out = self._propose(hyps)
        cands = out["candidates"]
        self.assertLessEqual(len(cands), 5)
        bundle = cands[0]
        self.assertEqual((bundle["cand_id"], bundle["rank"]),
                         (propose.FAST_STACK_BUNDLE_ID, 1))
        env = bundle["serving_change"]["env"]
        self.assertEqual(env.get("VLLM_TEST_ONLY_ENV_A"), "1")
        self.assertEqual(env.get("VLLM_TEST_ONLY_ENV_B"), "1")
        members = [
            e for e in out["reported_only"]
            if e.get("bundle_member_of") == propose.FAST_STACK_BUNDLE_ID
        ]
        self.assertEqual(sorted(e["cand_id"] for e in members),
                         sorted(bundle["members"]))
        # No member is also launched on its own.
        self.assertFalse(
            set(bundle["members"]) & {c["cand_id"]
                                      for c in cands[1:]})
        for hid in ("g1.h1", "g1.h2"):
            v = next(x for x in out["vetted_hypotheses"]
                     if x["hypothesis"] == hid)
            self.assertEqual((v["outcome"], v["cand_id"], v["rank"]),
                             ("merged", propose.FAST_STACK_BUNDLE_ID, 1))
        json.dumps(out)  # serializable

    def test_round_one_levers_are_all_vetted_into_the_bundle(self):
        # The levers hill-climb.md step 1b sends from round 1. MTP stays out
        # of the bundle; its twin runs when a slot is left beside the mesh.
        levers = [
            "`--kv-cache-dtype fp8`",
            "`--speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":1}'`",
            "`--max-num-seqs 256`",
            "`USE_MOE_FUSED_EP_KERNEL=1`",
            "`TPU_MOE_SKIP_PADDED_TOKENS=1 DP_SCHED_ENABLED=1`",
            "`TPU_DP_VOCAB_PARALLEL=1`",
            "`MOE_FUSED_EP_V2_SHARDED_PLAN=1`",
        ]
        hyps = [{
            "source": "hill-climb",
            "id": f"w.{i}",
            "lever": lev
        } for i, lev in enumerate(levers, 1)]
        out = self._propose(hyps, max_candidates=3)
        by_id = {v["hypothesis"]: v for v in out["vetted_hypotheses"]}
        # All 6 non-speculative levers merge into the safe main bundle.
        for i in (1, 3, 4, 5, 6, 7):
            self.assertEqual(by_id[f"w.{i}"]["outcome"], "merged")
            self.assertEqual(by_id[f"w.{i}"]["cand_id"],
                             propose.FAST_STACK_BUNDLE_ID)
        bundle, twin = out["candidates"][:2]
        self.assertEqual(len(bundle["members"]), len(levers) - 1)
        self.assertEqual(len(bundle["quality_gate"]["members"]), 1)
        self.assertNotIn('{"method":"mtp","num_speculative_tokens":1}',
                         bundle["serving_change"]["vllm_args"])
        self.assertEqual(twin["cand_id"], propose.FAST_STACK_PERF_ID)
        self.assertEqual(len(twin["members"]), len(levers) - 2)
        self.assertLessEqual(len(out["candidates"]), 3)
        # One slot after the bundle and its perf twin: the mesh keeps it, the
        # speculative twin is not proposed, and MTP is reported with why.
        self.assertEqual(out["candidates"][2]["kind"], "mesh")
        self.assertEqual(by_id["w.2"]["outcome"], "reported_only")
        self.assertIn("found no slot", by_id["w.2"]["reason"])
        self.assertNotIn(propose.FAST_STACK_SPECULATIVE_ID,
                         [e["cand_id"] for e in out["reported_only"]])
        # With a 4th slot the mesh still runs, and the twin comes last.
        four = self._propose(hyps, max_candidates=4)
        self.assertEqual(
            [c["cand_id"] for c in four["candidates"][:2]],
            [propose.FAST_STACK_BUNDLE_ID, propose.FAST_STACK_PERF_ID])
        self.assertEqual(four["candidates"][2]["kind"], "mesh")
        self.assertEqual(four["candidates"][3]["cand_id"],
                         propose.FAST_STACK_SPECULATIVE_ID)

    def test_speculative_twin_fits_checks_the_candidate_taking_the_slot(self):

        def knob(i):
            return (0, float(i), {"cand_id": f"k{i}", "kind": "knob"})

        def mesh(i):
            return (0, float(i), {"cand_id": f"m{i}", "kind": "mesh"})

        fits = propose.speculative_twin_fits
        # No slot at all.
        self.assertFalse(fits([knob(1)], 0))
        # Nothing waiting, or only knobs waiting: the twin takes the slot.
        self.assertTrue(fits([], 1))
        self.assertTrue(fits([knob(1), knob(2)], 1))
        # A mesh next in line for the last slot keeps it.
        self.assertFalse(fits([mesh(1), knob(2)], 1))
        # A knob that would take the last slot anyway does not block the
        # twin, even with a mesh waiting behind it.
        self.assertTrue(fits([knob(1), mesh(2)], 1))
        # Two slots, knob then mesh: the twin would push the only mesh out.
        self.assertFalse(fits([knob(1), mesh(2)], 2))
        # Three slots: select_kinds still keeps a mesh beside the twin.
        self.assertTrue(fits([knob(1), knob(2), mesh(3)], 3))

    def test_speculative_knob_subsumed_by_twin_is_merged_not_standalone(self):
        spec = "'{\"method\":\"mtp\",\"num_speculative_tokens\":1}'"
        levers = [
            "`VLLM_TEST_ONLY_ENV_A=1`",
            "`VLLM_TEST_ONLY_ENV_B=1`",
            f"`--speculative-config {spec} MTP_EXTRA=1`",
            f"`--speculative-config {spec}`",
        ]
        hyps = [{
            "source": "hill-climb",
            "id": f"w.{i}",
            "lever": lev
        } for i, lev in enumerate(levers, 1)]
        out = self._propose(hyps, max_candidates=5)
        cids = [c["cand_id"] for c in out["candidates"]]
        self.assertIn(propose.FAST_STACK_SPECULATIVE_ID, cids)
        by_id = {v["hypothesis"]: v for v in out["vetted_hypotheses"]}
        for h in ("w.3", "w.4"):
            self.assertEqual((by_id[h]["outcome"], by_id[h]["cand_id"]),
                             ("merged", propose.FAST_STACK_SPECULATIVE_ID))
        standalone = {
            c["cand_id"]
            for c in out["candidates"] if c["cand_id"] not in (
                propose.FAST_STACK_BUNDLE_ID,
                propose.FAST_STACK_SPECULATIVE_ID) and c["kind"] == "knob"
        }
        self.assertEqual(standalone, set())

    def test_mtp_runs_in_its_own_twin_not_in_the_bundle(self):
        spec = "--speculative-config"
        mtp = '{"method":"mtp","num_speculative_tokens":1}'
        hyps = [{
            "source": "hill-climb",
            "id": f"w.{i}",
            "lever": lev
        } for i, lev in enumerate(("`VLLM_TEST_ONLY_ENV_A=1`",
                                   "`VLLM_TEST_ONLY_ENV_B=1`",
                                   f"`{spec} '{mtp}'`"), 1)]
        cands = self._propose(hyps, max_candidates=3)["candidates"]
        bundle, twin = cands[0], cands[-1]
        # Ranked last, after every candidate the bundle's wave may bench.
        self.assertEqual(
            (bundle["cand_id"], twin["cand_id"]),
            (propose.FAST_STACK_BUNDLE_ID, propose.FAST_STACK_SPECULATIVE_ID))
        self.assertNotIn(spec, bundle["serving_change"]["vllm_args"])
        self.assertIn(spec, twin["serving_change"]["vllm_args"])
        self.assertEqual(twin["members"],
                         bundle["members"] + twin["speculative_members"])
        self.assertNotIn("bisection_plan", twin)
        # One lever beside MTP is no bundle: neither jumps the ranking.
        out = self._propose(hyps[1:], max_candidates=5)
        self.assertFalse([
            c for c in out["candidates"] + out["reported_only"] if
            c["cand_id"].startswith("s-fast-stack") or "bundle_member_of" in c
        ])

    def test_with_one_slot_the_twin_step_stays_in_the_plan(self):
        # With `max_candidates: 1` there is no slot for s-fast-stack-perf,
        # so the plan must keep the step that equals it: wave 1 did not
        # measure it.
        hyps = [{
            "source": "hill-climb",
            "id": f"w.{i}",
            "lever": lev
        } for i, lev in enumerate([
            "`--kv-cache-dtype fp8`",
            "`TPU_MOE_SKIP_PADDED_TOKENS=1`",
        ], 1)]

        def twin_steps(out):
            plan = out["candidates"][0]["bisection_plan"]
            twin = set(plan["perf_only"])
            return [
                s for key in ("on_startup_failure", "on_accuracy_failure")
                for s in plan[key] if set(s["keep_members"]) == twin
            ]

        three = self._propose(hyps, max_candidates=3)
        self.assertEqual(three["candidates"][1]["cand_id"],
                         propose.FAST_STACK_PERF_ID)
        self.assertEqual(twin_steps(three), [])
        one = self._propose(hyps, max_candidates=1)
        self.assertEqual([c["cand_id"] for c in one["candidates"]],
                         [propose.FAST_STACK_BUNDLE_ID])
        self.assertTrue(twin_steps(one))

    def test_a_lever_the_bundle_already_covers_is_not_benched_again(self):
        # g2.h3 sets both settings the bundle already applies: the bundle
        # measures it, so it is a member, not a candidate of its own.
        hyps = [{
            "source": "tpu-performance-optimization",
            "id": hid,
            "lever": lever
        } for hid, lever in (
            ("g2.h1", "`VLLM_TEST_ONLY_ENV_A=1`"),
            ("g2.h2", "`VLLM_TEST_ONLY_ENV_B=1`"),
            ("g2.h3", "`VLLM_TEST_ONLY_ENV_A=1 VLLM_TEST_ONLY_ENV_B=1`"),
        )]
        out = self._propose(hyps)
        covered = next(
            e for e in out["reported_only"]
            if "g2.h3" in (e.get("provenance") or {}).get("hypotheses", []))
        self.assertEqual(covered.get("bundle_member_of"),
                         propose.FAST_STACK_BUNDLE_ID)
        self.assertNotIn(covered["cand_id"],
                         [c["cand_id"] for c in out["candidates"]])

    def test_no_bundle_keeps_the_old_ranking(self):
        out = self._propose([])
        ids = [c["cand_id"] for c in out["candidates"]]
        self.assertNotIn(propose.FAST_STACK_BUNDLE_ID, ids)
        self.assertEqual([c["rank"] for c in out["candidates"]],
                         list(range(1,
                                    len(ids) + 1)))


if __name__ == "__main__":
    unittest.main()
