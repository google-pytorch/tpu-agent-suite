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
"""propose.py's scope split between tpu-optimization-proposer (mesh) and
tpu-serving-tuning (serving), on the same fixtures as hypotheses_test: Gemma-4's
collective-bound 8k/1k prefill read against gpt-oss-20b's config on 8 devices.
"""

import json
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, _HERE)

# pylint: disable=g-import-not-at-top,wrong-import-position
import events_test as fixtures  # noqa: E402
import propose  # noqa: E402
from serving_analysis import scope  # noqa: E402

_GEMMA4 = ("gemma4_8k1k_prefill.parquet", "prefill", "8192:1024:128")


def _hyp(hid, lever=None, **change):
    h = {"source": "tpu-performance-optimization", "id": hid}
    if lever is not None:
        h["lever"] = lever
    else:
        h["serving_change"] = change
    return h


def _vetted(out, hid):
    return next(v for v in out["vetted_hypotheses"] if v["hypothesis"] == hid)


class RuleTest(unittest.TestCase):

    def test_a_parallel_axis_is_mesh(self):
        self.assertEqual(scope.of_change(mesh={"tp": 2, "dp": 4}), "mesh")
        self.assertEqual(scope.of_change(axes={"pcp": 2}), "mesh")
        for flag in ("--tensor-parallel-size=2", "--enable-expert-parallel",
                     "--enable-ep-weight-filter",
                     "--cp-kv-cache-interleave-size"):
            self.assertEqual(scope.of_change(flags=[flag]), "mesh", flag)
        self.assertEqual(scope.of_change(additional_config={"sharding": {}}),
                         "mesh")

    def test_everything_else_is_serving(self):
        self.assertEqual(
            scope.of_change(flags=["--max-num-seqs", "--async-scheduling"]),
            "serving")
        self.assertEqual(
            scope.of_change(additional_config={"compilation": {}}), "serving")
        self.assertEqual(scope.of_change(), "serving")

    def test_owner(self):
        self.assertEqual(scope.owner("mesh"), "tpu-optimization-proposer")
        self.assertEqual(scope.owner("serving"), "tpu-serving-tuning")


class ProposeScopeTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.gemma4 = fixtures._findings("gemma4", _GEMMA4)
        cls.gpt_oss = fixtures._load(fixtures._CONFIGS, "gpt-oss-20b.json")

    def _run(self, **kw):
        payload, bench = self.gemma4
        kw.setdefault("max_candidates", 5)
        return propose.propose(payload,
                               bench,
                               self.gpt_oss,
                               fixtures._HBM,
                               devices=8,
                               **kw)

    def test_all_is_the_default_and_keeps_both(self):
        out = self._run()
        self.assertEqual(out["scope"], "all")
        self.assertEqual(out["out_of_scope"], [])
        scopes = {c["scope"] for c in out["candidates"]}
        self.assertIn("mesh", scopes)

    def test_mesh_scope_keeps_only_layouts(self):
        out = self._run(scope="mesh")
        self.assertTrue(out["candidates"])
        self.assertEqual({c["scope"] for c in out["candidates"]}, {"mesh"})
        self.assertTrue(out["rejected_meshes"] or out["not_argued_for"])
        for o in out["out_of_scope"]:
            self.assertEqual((o["scope"], o["owner"]),
                             ("serving", "tpu-serving-tuning"))

    def test_serving_scope_keeps_no_layout(self):
        out = self._run(scope="serving")
        self.assertEqual(out["scope"], "serving")
        self.assertFalse(
            [c for c in out["candidates"] if c["scope"] != "serving"])
        self.assertEqual((out["rejected_meshes"], out["not_argued_for"]),
                         ([], []))
        owners = {o["owner"] for o in out["out_of_scope"]}
        self.assertEqual(owners, {"tpu-optimization-proposer"})

    def test_the_cap_counts_only_the_scope(self):
        both = self._run()
        meshes = [c for c in both["candidates"] if c["scope"] == "mesh"]
        out = self._run(scope="mesh", max_candidates=1)
        self.assertEqual(len(out["candidates"]), 1)
        self.assertEqual(out["candidates"][0]["cand_id"], meshes[0]["cand_id"])
        self.assertEqual(out["candidates"][0]["rank"], 1)

    def test_a_hypothesis_outside_the_scope_is_out_of_scope(self):
        hyps = [
            _hyp("g1.h1", "`--tensor-parallel-size 2`"),
            _hyp("g3.h1", "`VLLM_TEST_ONLY_ENV=1`"),
        ]
        out = self._run(scope="serving", hypotheses=hyps)
        v = _vetted(out, "g1.h1")
        self.assertEqual((v["outcome"], v["owner"]),
                         ("out_of_scope", "tpu-optimization-proposer"))
        self.assertEqual(_vetted(out, "g3.h1")["outcome"], "candidate")
        out = self._run(scope="mesh", hypotheses=hyps)
        self.assertEqual(_vetted(out, "g1.h1")["outcome"], "merged")
        v = _vetted(out, "g3.h1")
        self.assertEqual((v["outcome"], v["owner"]),
                         ("out_of_scope", "tpu-serving-tuning"))

    def test_a_parse_failure_is_rejected_in_any_scope(self):
        out = self._run(scope="serving",
                        hypotheses=[_hyp("g6.h1", "rewrite the kernel")])
        self.assertEqual(_vetted(out, "g6.h1")["kind"], "not_a_serving_change")

    def test_the_exploratory_slot_binds_only_in_mesh_scope(self):
        # The proposer holds the slot with TP1xPP4xDP2+EP2; a second
        # unverified layout is refused in mesh scope and is simply not this
        # agent's in serving scope.
        hyp = [
            _hyp("g4.h1",
                 "`--tensor-parallel-size 1 --pipeline-parallel-size 2`")
        ]
        self.assertEqual(
            _vetted(self._run(scope="mesh", hypotheses=hyp), "g4.h1")["kind"],
            "unverified_cap")
        self.assertEqual(
            _vetted(self._run(scope="serving", hypotheses=hyp),
                    "g4.h1")["outcome"], "out_of_scope")

    def test_a_knob_finding_is_serving_tunings(self):
        # Gemma-3's stock RPA decode block fires D45: an env change.
        payload, bench = fixtures._findings(
            "gemma3", ("gemma3_stock.parquet", "mixed", "1024:1024:64"))
        cfg = fixtures._load(fixtures._CONFIGS, "gemma-3-27b-it.json")

        serving = propose.propose(payload,
                                  bench,
                                  cfg,
                                  fixtures._HBM,
                                  devices=8,
                                  scope="serving")
        kept = serving["candidates"] + serving["reported_only"]
        self.assertTrue([
            c for c in kept
            if "D45_rpa_decode_block_oversized" in c["provenance"]["findings"]
        ])
        self.assertEqual({c["scope"] for c in kept}, {"serving"})
        mesh = propose.propose(payload,
                               bench,
                               cfg,
                               fixtures._HBM,
                               devices=8,
                               scope="mesh")
        self.assertFalse([
            c for c in mesh["candidates"] + mesh["reported_only"]
            if c["scope"] == "serving"
        ])
        self.assertIn("tpu-serving-tuning",
                      {o["owner"]
                       for o in mesh["out_of_scope"]})

    def test_a_bad_scope_is_refused(self):
        with self.assertRaises(ValueError):
            self._run(scope="kernels")

    def test_cli_scope(self):
        d = os.path.join(fixtures._DATA, "deployments", "gemma4")
        meta = fixtures._load(d, "meta.json")
        with tempfile.TemporaryDirectory() as out:
            payload, _ = self.gemma4
            findings = os.path.join(out, "findings.json")
            with open(findings, "w", encoding="utf-8") as f:
                json.dump(payload, f)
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
                    "94.75", "--max", "5", "--scope", "mesh", "--out", cand
                ]), 0)
            with open(cand, encoding="utf-8") as f:
                got = json.load(f)
        self.assertEqual(got["scope"], "mesh")
        self.assertEqual({c["scope"] for c in got["candidates"]}, {"mesh"})


if __name__ == "__main__":
    unittest.main()
