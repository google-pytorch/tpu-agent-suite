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
"""Hypotheses another agent hands propose.py, vetted like its own candidates.

On the events fixtures (vLLM-TorchTPU on tpu7x 2x2x1, 8 devices): Gemma-4's
collective-bound 8k/1k prefill read against gpt-oss-20b's config argues for
four layouts, one of them on an unverified axis; Qwen3.8 TP 4 x DP 2 has a
structural refusal at TP 2 and a failure recorded on its image at TP 8.
"""

import json
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

# pylint: disable=g-import-not-at-top,wrong-import-position
import events_test as fixtures  # noqa: E402
import knob_probe  # noqa: E402
import propose  # noqa: E402
from serving_analysis import hypotheses  # noqa: E402

_GEMMA4 = ("gemma4_8k1k_prefill.parquet", "prefill", "8192:1024:128")
_QWEN38 = ("qwen38_1k1k_prefill.parquet", "prefill", "1024:1024:64")


def _hyp(hid, lever=None, **change):
    h = {"source": "tpu-performance-optimization", "id": hid}
    if lever is not None:
        h["lever"] = lever
    else:
        h["serving_change"] = change
    return h


def _vetted(out, hid):
    return next(v for v in out["vetted_hypotheses"] if v["hypothesis"] == hid)


class ParseLeverTest(unittest.TestCase):

    def test_settings_in_backticks_and_bare(self):
        self.assertEqual(
            hypotheses.parse_lever(
                "set `VLLM_X=1` and `--max-num-seqs 256`, then compare"),
            ({
                "VLLM_X": "1"
            }, ["--max-num-seqs", "256"]))
        self.assertEqual(hypotheses.parse_lever("--async-scheduling; FOO=bar"),
                         ({
                             "FOO": "bar"
                         }, ["--async-scheduling"]))

    def test_quotes_group_one_value(self):
        self.assertEqual(
            hypotheses.parse_lever("`LIBTPU_INIT_ARGS='--xla_a=1 --xla_b=2'`"),
            ({
                "LIBTPU_INIT_ARGS": "--xla_a=1 --xla_b=2"
            }, []))

    def test_prose_is_not_a_change(self):
        self.assertIsNone(hypotheses.parse_lever("raise the RPA block size"))
        self.assertIsNone(hypotheses.parse_lever(""))

    # The two levers a GLM-5.2-FP8 round refused as not_a_serving_change,
    # verbatim.
    GOLDEN_ENV = (
        "`USE_MOE_SPARSE_CORE=1` `ONEHOT_MOE_PERMUTE_THRESHOLD=2048` "
        "`FUSED_MOE_DECODE_KERNEL=1` `TPU_MOE_SKIP_PADDED_TOKENS=1` "
        "`TPU_SPARSE_MLA_CHUNK_TOKENS=256` `TPU_STREAMIDX_CHUNK_TOKENS=1024` "
        "`TPU_ROPE_CACHE_TRUNCATE=1` `TPU_TOKEN_BUCKET_EXTRA=4,8` (env of the "
        "measured TP1xDP16+EP GLM-5.2-FP8 config on vllm-torchtpu v0.33.0, "
        "KB golden-config-glm-5-2)")
    COMPILE_SIZES = (
        '`--compilation-config {"compile_sizes":[1,2,4,8,16,32,64,128,256,'
        '512,1024]}` (add buckets between 64 and 1024 so mostly-decode steps '
        'pad less; measured 87.8% decode-phase waste)')

    def test_a_comma_inside_a_value_stays(self):
        env, args = hypotheses.parse_lever(self.GOLDEN_ENV)
        self.assertEqual(len(env), 8)
        self.assertEqual(env["TPU_TOKEN_BUCKET_EXTRA"], "4,8")
        self.assertEqual(env["TPU_MOE_SKIP_PADDED_TOKENS"], "1")
        self.assertEqual(args, [])

    def test_a_comma_before_the_next_setting_separates(self):
        self.assertEqual(hypotheses.parse_lever("A_X=4,8,B_Y=1"), ({
            "A_X": "4,8",
            "B_Y": "1"
        }, []))
        self.assertEqual(hypotheses.parse_lever("A_X=1,--foo, B_Y=2,"),
                         ({
                             "A_X": "1",
                             "B_Y": "2"
                         }, ["--foo"]))

    def test_an_unquoted_json_value_is_kept_whole(self):
        self.assertEqual(hypotheses.parse_lever(self.COMPILE_SIZES), ({}, [
            "--compilation-config",
            '{"compile_sizes":[1,2,4,8,16,32,64,128,256,512,1024]}'
        ]))

    def test_two_json_flags_in_one_span_keep_their_own_values(self):
        self.assertEqual(
            hypotheses.parse_lever(
                '`--speculative-config {"method": "mtp", '
                '"num_speculative_tokens": 1} '
                '--compilation-config={"compile_sizes":[1,64]} FOO_X=1`'),
            ({
                "FOO_X": "1"
            }, [
                "--speculative-config",
                '{"method":"mtp","num_speculative_tokens":1}',
                '--compilation-config={"compile_sizes":[1,64]}',
            ]))

    def test_quoted_json_is_grouped_by_the_quotes(self):
        self.assertEqual(
            hypotheses.parse_lever(
                "`--speculative-config "
                "'{\"method\": \"mtp\", \"num_speculative_tokens\": 1}'`"),
            ({}, [
                "--speculative-config",
                '{"method":"mtp","num_speculative_tokens":1}'
            ]))

    def test_json_values_are_written_with_no_whitespace(self):
        # deployment.py reads a value with whitespace as a note and drops it
        # from deployments.json and launch_vllm.sh.
        self.assertEqual(
            hypotheses.parse_lever(
                '`--compilation-config={"compile_sizes": [1, 2]}`'),
            ({}, ['--compilation-config={"compile_sizes":[1,2]}']))

    def test_levers_that_parsed_before_parse_the_same(self):
        # Spellings the rules and earlier rounds sent; none holds a comma
        # inside a value or unquoted JSON, so the result must not change.
        for lever, want in (
            ("`USE_MOE_FUSED_EP_KERNEL=1` (SOL ep_overlap_gain_pct 63-94%)", ({
                "USE_MOE_FUSED_EP_KERNEL":
                "1"
            }, [])),
            ("`--max-num-seqs 96`", ({}, ["--max-num-seqs", "96"])),
            ("`--max-num-batched-tokens 8192`",
             ({}, ["--max-num-batched-tokens", "8192"])),
            ("`--speculative-config '{\"method\":\"mtp\","
             "\"num_speculative_tokens\":1}'`", ({}, [
                 "--speculative-config",
                 '{"method":"mtp","num_speculative_tokens":1}'
             ])),
            ("A_X=1, B_Y=2; --async-scheduling", ({
                "A_X": "1",
                "B_Y": "2"
            }, ["--async-scheduling"])),
            ("`--kv-cache-dtype fp8` `--max-num-seqs=128`",
             ({}, ["--kv-cache-dtype", "fp8", "--max-num-seqs=128"])),
        ):
            with self.subTest(lever=lever):
                self.assertEqual(hypotheses.parse_lever(lever), want)

    def test_text_that_is_not_json_is_left_alone(self):
        self.assertIsNone(hypotheses.parse_lever("`--foo {not json`"))


class VetTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.gemma4 = fixtures._findings("gemma4", _GEMMA4)
        cls.qwen38 = fixtures._findings("qwen38", _QWEN38)
        cls.gpt_oss = fixtures._load(fixtures._CONFIGS, "gpt-oss-20b.json")
        cls.qwen_cfg = fixtures._load(fixtures._CONFIGS, "Qwen3.8-27B.json")

    def _gpt_oss(self, hyps, **kw):
        payload, bench = self.gemma4
        kw.setdefault("max_candidates", 5)
        return propose.propose(payload,
                               bench,
                               self.gpt_oss,
                               fixtures._HBM,
                               devices=8,
                               hypotheses=hyps,
                               **kw)

    def test_a_passing_knob_becomes_a_ranked_candidate(self):
        out = self._gpt_oss([
            _hyp("g3.h1", "`VLLM_TEST_ONLY_ENV=1`"),
        ])
        v = _vetted(out, "g3.h1")
        self.assertEqual(v["outcome"], "candidate")
        cand = next(c for c in out["candidates"]
                    if c["cand_id"] == v["cand_id"])
        self.assertEqual(cand["rank"], v["rank"])
        self.assertEqual(cand["kind"], "knob")
        self.assertEqual(cand["provenance"]["source"],
                         "tpu-performance-optimization")
        self.assertEqual(cand["provenance"]["hypotheses"], ["g3.h1"])
        self.assertEqual(cand["serving_change"]["env"]["VLLM_TEST_ONLY_ENV"],
                         "1")
        self.assertLessEqual(len(out["candidates"]), 5)

    def test_a_layout_the_proposer_argues_for_is_merged(self):
        out = self._gpt_oss([_hyp("g1.h1", "`--tensor-parallel-size 2`")])
        v = _vetted(out, "g1.h1")
        self.assertEqual((v["outcome"], v["cand_id"]), ("merged", "m-tp2xdp4"))
        cand = next(c for c in out["candidates"]
                    if c["cand_id"] == "m-tp2xdp4")
        self.assertEqual(cand["provenance"]["sources"],
                         ["tpu-sharding", "tpu-performance-optimization"])
        self.assertEqual([c["cand_id"]
                          for c in out["candidates"]].count("m-tp2xdp4"), 1)

    def test_a_structural_refusal_is_legality(self):
        payload, bench = self.qwen38
        out = propose.propose(payload,
                              bench,
                              self.qwen_cfg,
                              fixtures._HBM,
                              devices=8,
                              hypotheses=[_hyp("g2.h1", tp=4, pp=2)])
        v = _vetted(out, "g2.h1")
        self.assertEqual(
            (v["outcome"], v["kind"], v["rule"]),
            ("rejected", "legality", "torchtpu_pp_with_tp_unsupported"))

    def test_an_image_scoped_rule_seen_on_this_image_is_a_recorded_failure(
            self):
        payload, bench = self.qwen38
        out = propose.propose(payload,
                              bench,
                              self.qwen_cfg,
                              fixtures._HBM,
                              devices=8,
                              hypotheses=[_hyp("g2.h3", tp=2, dp=4)])
        v = _vetted(out, "g2.h3")
        self.assertEqual(
            (v["outcome"], v["kind"], v["rule"]),
            ("rejected", "recorded_failure", "gdn_v3_triangular_block"))

    def test_a_failure_recorded_on_this_image_is_refused(self):
        payload, bench = self.qwen38
        out = propose.propose(
            payload,
            bench,
            self.qwen_cfg,
            fixtures._HBM,
            devices=8,
            hypotheses=[_hyp("g2.h2", "`--tensor-parallel-size 8`")])
        v = _vetted(out, "g2.h2")
        self.assertEqual(
            (v["outcome"], v["kind"], v["rule"]),
            ("rejected", "recorded_failure", "qwen38_tp8_engine_init"))
        self.assertFalse(
            [c for c in out["candidates"] if "g2.h2" in json.dumps(c)])

    def test_the_candidate_budget_holds_hypotheses_too(self):
        out = self._gpt_oss([_hyp("g3.h1", "`VLLM_TEST_ONLY_ENV=1`")],
                            max_candidates=1)
        self.assertEqual(len(out["candidates"]), 1)
        v = _vetted(out, "g3.h1")
        self.assertEqual(v["outcome"], "reported_only")
        self.assertIn("beyond the first 1", v["reason"])

    def test_the_exploratory_slot_is_not_taken_twice(self):
        # The proposer already holds it with TP1xPP4xDP2+EP2.
        out = self._gpt_oss([
            _hyp("g4.h1",
                 "`--tensor-parallel-size 1 --pipeline-parallel-size 2`")
        ])
        v = _vetted(out, "g4.h1")
        self.assertEqual((v["outcome"], v["kind"]),
                         ("rejected", "unverified_cap"))

    def test_guardrails_apply_unless_ttft_is_free(self):
        lever = "`--max-num-batched-tokens 16384`"
        out = self._gpt_oss([_hyp("g5.h1", lever)])
        self.assertEqual(_vetted(out, "g5.h1")["kind"], "guardrail")
        out = self._gpt_oss([_hyp("g5.h1", lever)], ttft_sensitive=False)
        self.assertEqual(_vetted(out, "g5.h1")["outcome"], "candidate")

    def test_prose_and_no_ops_are_refused(self):
        out = self._gpt_oss([
            _hyp("g6.h1", "rewrite the combine kernel"),
            _hyp("g6.h2", tp=4, dp=2),
        ])
        self.assertEqual(_vetted(out, "g6.h1")["kind"], "not_a_serving_change")
        self.assertEqual(_vetted(out, "g6.h2")["kind"], "no_change")

    def test_an_ep_baseline_is_not_proposed_as_a_change(self):
        payload, bench = self.gemma4
        served = dict(bench,
                      vllm_args=list(bench["vllm_args"]) +
                      ["--enable-expert-parallel"])
        self.assertEqual(hypotheses.baseline_axes(served)["ep"], 8)
        out = propose.propose(payload,
                              served,
                              self.gpt_oss,
                              fixtures._HBM,
                              devices=8,
                              max_candidates=5)
        ids = [c["cand_id"] for c in out["candidates"] + out["reported_only"]]
        self.assertNotIn("m-tp4xdp2-ep8", ids)
        self.assertEqual(out["baseline"]["ep"], 8)

    def test_the_ep_flag_with_a_value_is_the_ep_flag(self):
        for lever in ("`--enable-expert-parallel=true`",
                      "`--enable-expert-parallel true`"):
            h = hypotheses.normalize(_hyp("g7.h1", lever))
            self.assertEqual(h.axes.get("ep"), 0, lever)
            self.assertFalse(h.vllm_args, lever)

    def test_a_setting_the_baseline_already_has_is_no_change(self):
        out = self._gpt_oss([
            _hyp("g8.h1", "`--attention-backend=CUSTOM`"),
            _hyp("g8.h2", "`VLLM_SERVER_DEV_MODE=1`"),
        ])
        self.assertEqual(_vetted(out, "g8.h1")["kind"], "no_change")
        self.assertEqual(_vetted(out, "g8.h2")["kind"], "no_change")

    def test_libtpu_flags_that_already_run_are_no_change(self):
        # Merged by flag, they would run the baseline a second time.
        payload, bench = self.gemma4
        own = {"LIBTPU_INIT_ARGS": "--xla_c=7  --xla_a=1"}
        for ran in ({"env": own}, {"env": {}, "image_env": own}):
            out = propose.propose(payload,
                                  dict(bench, **ran),
                                  self.gpt_oss,
                                  fixtures._HBM,
                                  devices=8,
                                  hypotheses=[
                                      _hyp("h1",
                                           "`LIBTPU_INIT_ARGS=--xla_a=1`"),
                                      _hyp("h2",
                                           "`LIBTPU_INIT_ARGS=--xla_a=2`")
                                  ])
            self.assertEqual(_vetted(out, "h1")["kind"], "no_change")
            self.assertNotEqual(_vetted(out, "h2")["outcome"], "rejected")
        # The image must have each flag, not just the variable.
        out = propose.propose(
            payload,
            bench,
            self.gpt_oss,
            fixtures._HBM,
            devices=8,
            knobs_present={"present": {
                "--xla_a": False
            }},
            hypotheses=[_hyp("h3", "`LIBTPU_INIT_ARGS=--xla_a=1`")])
        self.assertIn("--xla_a", _vetted(out, "h3")["reason"])

    def test_a_knob_the_probe_never_looked_at_is_not_assumed_present(self):
        out = self._gpt_oss([_hyp("g9.h1", "`VLLM_TEST_ONLY_ENV=1`")],
                            knobs_present={
                                "present": {},
                                "patches": {}
                            })
        v = _vetted(out, "g9.h1")
        self.assertEqual((v["outcome"], v["kind"]),
                         ("rejected", "not_in_image"))

    def test_patches_do_not_make_two_changes_different(self):
        a = {"env": {}, "vllm_args": ["--x=1"], "patches": ["p.patch"]}
        b = {"env": {}, "vllm_args": ["--x=1"], "patches": []}
        self.assertTrue(propose._same_change(a, b))  # pylint: disable=protected-access
        self.assertFalse(propose._same_change(a, dict(b, vllm_args=["--x=2"])))  # pylint: disable=protected-access

    def test_the_probe_reads_the_hypotheses_knobs(self):
        names = knob_probe.hypothesis_knob_names([
            _hyp("a", "`MOE_X=1 --foo-bar 3`"),
            _hyp("b", env={"BAZ_Q": "2"}, vllm_args=["--qux=1"]),
        ])
        self.assertEqual(names, {
            "MOE_X": "env",
            "--foo-bar": "cli",
            "BAZ_Q": "env",
            "--qux": "cli"
        })

    def _served_ep(self):
        payload, bench = self.gemma4
        return payload, dict(bench,
                             vllm_args=list(bench["vllm_args"]) +
                             ["--enable-expert-parallel"])

    def test_a_tp_change_on_an_ep_baseline_keeps_ep(self):
        _, served = self._served_ep()
        h = hypotheses.normalize(_hyp("g10.h1", "`--tensor-parallel-size 2`"))
        mesh = hypotheses._mesh(h, served, 8)  # pylint: disable=protected-access
        self.assertEqual((mesh.tp, mesh.dp, mesh.ep), (2, 4, 8))

    def test_ep_turned_off_removes_the_baseline_flag(self):
        payload, served = self._served_ep()
        h = hypotheses.normalize(
            _hyp("g11.h1",
                 "`--tensor-parallel-size 2 --enable-expert-parallel=false`"))
        self.assertEqual(h.axes.get("ep"), 1)
        out = propose.propose(payload,
                              served,
                              self.gpt_oss,
                              fixtures._HBM,
                              devices=8,
                              max_candidates=5,
                              hypotheses=[
                                  _hyp(
                                      "g11.h1", "`--tensor-parallel-size 2"
                                      " --enable-expert-parallel=false`")
                              ])
        v = _vetted(out, "g11.h1")
        entry = next(c for c in out["candidates"] + out["reported_only"]
                     if c["cand_id"] == v["cand_id"])
        self.assertNotIn("--enable-expert-parallel",
                         entry["serving_change"]["vllm_args"])

    def test_a_lever_turns_ep_off_with_the_flag_set_false(self):
        payload, served = self._served_ep()
        out = propose.propose(payload,
                              served,
                              self.gpt_oss,
                              fixtures._HBM,
                              devices=8,
                              max_candidates=5,
                              hypotheses=[
                                  _hyp("g11.h2",
                                       "`--enable-expert-parallel=false`"),
                                  _hyp("g11.h3", "`ep: 1`"),
                              ])
        v = _vetted(out, "g11.h2")
        entry = next(c for c in out["candidates"] + out["reported_only"]
                     if c["cand_id"] == v["cand_id"])
        self.assertEqual(entry["kind"], "mesh")
        self.assertEqual(entry["argv_remove_flags"],
                         ["--enable-expert-parallel"])
        self.assertNotIn("--enable-expert-parallel",
                         entry["serving_change"]["vllm_args"])
        self.assertEqual(
            _vetted(out, "g11.h3")["kind"], "not_a_serving_change")

    def test_a_lever_that_drops_a_flag_removes_it(self):
        h = hypotheses.normalize(
            _hyp("g11.h4", "drop `--enable-expert-parallel`"))
        self.assertEqual(h.axes.get("ep"), 1)
        self.assertFalse(h.vllm_args)
        h = hypotheses.normalize(_hyp("g11.h5", "remove `--enforce-eager`"))
        self.assertEqual((h.remove, h.vllm_args), (["--enforce-eager"], []))
        self.assertIsInstance(
            hypotheses.normalize(_hyp("g11.h6", "unset `VLLM_X=1`")), str)

    def test_an_argued_for_layout_keeps_its_score(self):
        captured = {}
        real = hypotheses.vet

        def spy(*a, **kw):
            captured["out"] = real(*a, **kw)
            return captured["out"]

        hypotheses.vet = spy
        try:
            self._gpt_oss([
                _hyp(
                    "g12.h1", "`--tensor-parallel-size 2"
                    " --enable-expert-parallel` `VLLM_TEST_ONLY_ENV=1`")
            ])
        finally:
            hypotheses.vet = real
        (v, ), _ = captured["out"]
        self.assertGreater(v.candidate.score, 0)

    def test_a_hypothesis_with_no_phase_matches_the_target_phase(self):
        # A whole-model lever (phase unset or `all`) acts on the requested
        # phase too: it ranks in the target-phase bucket (0), ahead of a
        # lever for another phase, which is listed first here.
        real = propose.fast_stack_bundle
        captured = {}

        def spy(entries, *a, **kw):
            captured.setdefault("ranked", list(entries))
            return real(entries, *a, **kw)

        propose.fast_stack_bundle = spy
        try:
            self._gpt_oss([
                dict(_hyp("g20.h1", "`VLLM_TEST_ONLY_DECODE=1`"),
                     phase="decode"),
                _hyp("g20.h2", "`VLLM_TEST_ONLY_NONE=1`"),
                dict(_hyp("g20.h3", "`VLLM_TEST_ONLY_ALL=1`"), phase="all"),
            ],
                          target_phase="prefill")
        finally:
            propose.fast_stack_bundle = real
        by_hyp = {
            h: e
            for e in captured["ranked"]
            for h in (e.get("provenance") or {}).get("hypotheses") or []
        }
        self.assertFalse(by_hyp["g20.h1"]["target_phase_match"])
        self.assertTrue(by_hyp["g20.h2"]["target_phase_match"])
        self.assertTrue(by_hyp["g20.h3"]["target_phase_match"])
        order = [id(e) for e in captured["ranked"]]
        self.assertLess(order.index(id(by_hyp["g20.h2"])),
                        order.index(id(by_hyp["g20.h1"])))
        self.assertLess(order.index(id(by_hyp["g20.h3"])),
                        order.index(id(by_hyp["g20.h1"])))

    def test_a_hypothesis_merged_into_a_capped_entry_is_reported_only(self):
        real = propose.select_kinds

        def tp2xdp4_last(ranked, n):
            r = real(ranked, n)
            return ([x for x in r if x[2]["cand_id"] != "m-tp2xdp4"] +
                    [x for x in r if x[2]["cand_id"] == "m-tp2xdp4"])

        propose.select_kinds = tp2xdp4_last
        try:
            out = self._gpt_oss([
                _hyp("g13.h1", "`--tensor-parallel-size 2`"),
                dict(_hyp("g13.h2", "`VLLM_TEST_ONLY_ENV=1`"),
                     phase="prefill"),
            ],
                                max_candidates=2)
        finally:
            propose.select_kinds = real
        v = _vetted(out, "g13.h1")
        self.assertEqual(v["outcome"], "reported_only")
        self.assertIn("beyond the first 2", v["reason"])

    def test_a_guardrail_refusal_does_not_take_the_exploratory_slot(self):
        mesh = {"tp": 1, "dp": 4, "ep": 1, "pp": 2, "dcp": 1, "pcp": 1}
        other = dict(mesh, dp=2, pp=4)

        def rec(m):
            return {"mesh": m, "rejected_by": [], "warnings": []}

        meshes = {"meshes": [rec(mesh), rec(other)], "candidates": []}
        bench = {"tp": 4, "dp": 2, "vllm_args": [], "env": {}}
        ok, bad = hypotheses.vet([
            _hyp(
                "g14.h1", "`--tensor-parallel-size 1"
                " --pipeline-parallel-size 2 --max-num-batched-tokens 16384`"),
            _hyp(
                "g14.h2", "`--tensor-parallel-size 1"
                " --pipeline-parallel-size 4` `VLLM_X=1`"),
            _hyp(
                "g14.h3", "`--tensor-parallel-size 1"
                " --pipeline-parallel-size 4` `VLLM_Y=1`"),
        ],
                                 bench=bench,
                                 meshes=meshes,
                                 devices=8,
                                 ttft_sensitive=True)
        self.assertEqual([r["kind"] for r in bad], ["guardrail"])
        # Two hypotheses on the same unverified layout share the one slot.
        self.assertEqual([v.hypothesis.id for v in ok], ["g14.h2", "g14.h3"])

    def test_cli_reads_the_request_hypotheses(self):
        d = os.path.join(fixtures._DATA, "deployments", "gemma4")
        meta = fixtures._load(d, "meta.json")
        with tempfile.TemporaryDirectory() as out:
            payload, _ = self.gemma4
            findings = os.path.join(out, "findings.json")
            with open(findings, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            hyp = os.path.join(out, "hypotheses.json")
            with open(hyp, "w", encoding="utf-8") as f:
                json.dump({"hypotheses": [_hyp("g3.h1", "`FOO_BAR=1`")]}, f)
            cand = os.path.join(out, "candidates.json")
            self.assertEqual(
                propose.main([
                    "--findings", findings, "--deployments",
                    os.path.join(d, "deployments.json"), "--launch-recipe",
                    os.path.join(d, "launch_vllm.sh"), "--points",
                    ",".join(meta["points"]), "--image", meta["image"],
                    "--hf-config",
                    os.path.join(fixtures._CONFIGS,
                                 "gpt-oss-20b.json"), "--hbm-gib-per-device",
                    "94.75", "--max", "5", "--hypotheses", hyp, "--out", cand
                ]), 0)
            with open(cand, encoding="utf-8") as f:
                got = json.load(f)
        self.assertEqual(got["vetted_hypotheses"][0]["outcome"], "candidate")


if __name__ == "__main__":
    unittest.main()
