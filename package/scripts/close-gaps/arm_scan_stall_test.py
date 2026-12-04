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
"""arm_preflight switch-scan and arm_verdict stall (ported 2026-11-12)."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from arm_preflight import cli as preflight_cli  # noqa: E402
from arm_preflight import model_plugins  # noqa: E402
from arm_preflight import predictor  # noqa: E402
from arm_preflight import switch_scan  # noqa: E402
from arm_verdict import cli as verdict_cli  # noqa: E402
from arm_verdict import run_history  # noqa: E402
from arm_verdict import stall  # noqa: E402

_ENVS = '''
environment_variables = {
    "TPU_FAST_PATH": env_bool("TPU_FAST_PATH", False),
    "TPU_BLOCK": env_int("TPU_BLOCK", default=256),
    "TPU_ON_BY_DEFAULT": env_bool("TPU_ON_BY_DEFAULT", True),
    "TPU_ODD": lambda: env_with_choices("TPU_ODD", "a", ["a", "b"])(),
}
'''


def _run(run_id, knobs=None, p90=None):
    m = {} if p90 is None else {"p90_interactivity_tok_s": p90}
    return run_history.record_from_row({
        "run_id": run_id,
        "knobs": knobs or {},
        "metrics": m
    })


class SwitchScanTest(unittest.TestCase):

    def test_parse_env_switches(self):
        sw, unparsed = switch_scan.parse_env_switches(_ENVS)
        self.assertEqual([(s.name, s.kind, s.default) for s in sw],
                         [("TPU_FAST_PATH", "bool", "False"),
                          ("TPU_BLOCK", "int", "256"),
                          ("TPU_ON_BY_DEFAULT", "bool", "True")])
        self.assertEqual(unparsed, ["TPU_ODD"])

    def test_never_enabled_and_upstream_value_differs(self):
        sw, _ = switch_scan.parse_env_switches(_ENVS)
        runs = [_run("a", {"EXTRA_ENV_DECODE": "TPU_BLOCK=128;X=1"})]
        recs = switch_scan.upstream_recommended({
            "101":
            "## How to enable\nSet `TPU_FAST_PATH=1`.",
            "102":
            "```\nTPU_ON_BY_DEFAULT=0\n```",
        })
        never, differs = switch_scan.scan(sw, switch_scan.used_switches(runs),
                                          recs)
        self.assertEqual([r["name"] for r in never], ["TPU_FAST_PATH"])
        self.assertEqual(never[0]["_score"], 2)
        self.assertEqual([r["name"] for r in differs], ["TPU_ON_BY_DEFAULT"])
        # A switch a run turned on is not reported.
        never2, _ = switch_scan.scan(
            sw,
            switch_scan.used_switches(
                [_run("b", {"EXTRA_ENV": "TPU_FAST_PATH=1"})]), recs)
        self.assertNotIn("TPU_FAST_PATH", [r["name"] for r in never2])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, switch_scan.ENVS_PY)
            os.makedirs(os.path.dirname(p))
            with open(p, "w", encoding="utf-8") as f:
                f.write(_ENVS)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = preflight_cli.main(["switch-scan", "--repo", d, "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(
            [r["name"] for r in json.loads(out.getvalue())["never_enabled"]],
            ["TPU_FAST_PATH"])


class StallTest(unittest.TestCase):

    def _setup(self):
        runs = {"base": _run("base", p90=95.0)}
        verdicts = []
        for i, (dec, delta, p90) in enumerate([("KEEP", 0.10, 95.0),
                                               ("DISCARD", -0.02, 95.0),
                                               ("INCONCLUSIVE", 0.01, 95.0),
                                               ("KEEP", 0.06, 80.0),
                                               ("DISCARD", -0.01, 94.0),
                                               ("DISCARD", 0.0, 96.0)]):
            arm = f"arm{i}"
            runs[arm] = _run(arm, p90=p90)
            verdicts.append(
                stall.Verdict(arm, "base", dec, delta, f"2026-11-0{i + 1}"))
        return runs, verdicts

    def test_a_gain_bought_with_interactivity_is_not_a_win(self):
        runs, verdicts = self._setup()
        (s, ) = stall.find_stalls(verdicts, runs)
        # arm3 kept +6% but dropped p90 95 -> 80: a miss at this band.
        self.assertEqual(s.arms, ("arm1", "arm2", "arm3", "arm4", "arm5"))
        self.assertAlmostEqual(s.best_delta, 0.06)
        self.assertTrue(s.covers(97.0))

    def test_a_recent_win_clears_the_band(self):
        runs, verdicts = self._setup()
        verdicts.append(
            stall.Verdict("arm9", "base", "KEEP", 0.05, "2026-11-09"))
        runs["arm9"] = _run("arm9", p90=95.0)
        self.assertEqual(stall.find_stalls(verdicts, runs), [])

    def test_win_threshold(self):
        self.assertEqual(stall.win_threshold(0.02), 0.04)
        self.assertEqual(stall.win_threshold(None), stall.DEFAULT_WIN)

    def test_cli(self):
        runs, verdicts = self._setup()
        with tempfile.TemporaryDirectory() as d:
            h, v = os.path.join(d, "runs.jsonl"), os.path.join(d, "v.jsonl")
            with open(h, "w", encoding="utf-8") as f:
                for r in runs.values():
                    f.write(
                        json.dumps({
                            "run_id": r.run_id,
                            "metrics": dict(r.metrics)
                        }) + "\n")
            with open(v, "w", encoding="utf-8") as f:
                for x in verdicts:
                    f.write(
                        json.dumps({
                            "arm": x.arm,
                            "baseline": x.baseline,
                            "decision": x.decision,
                            "delta_rel": x.delta_rel,
                            "created": x.created
                        }) + "\n")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = verdict_cli.main(
                    ["stall", "--history", h, "--verdicts", v])
        self.assertEqual(rc, 0)
        self.assertIn("STALL at p90 ~95", out.getvalue())


class PluginsTest(unittest.TestCase):

    def test_packs_load_by_name(self):
        for name in ("qsa_attention", "disagg_kv_cache_offload"):
            self.assertIn(name, model_plugins.PACK_REGISTRY)


class MultiHostPredictorTest(unittest.TestCase):

    def test_parse_nh_topologies(self):
        self.assertEqual(predictor.parse_topology("2H"),
                         ("single_host", 0, 2, 8))
        self.assertEqual(predictor.parse_topology("1H"),
                         ("single_host", 0, 1, 4))
        self.assertEqual(predictor.parse_topology("AGG", 8),
                         ("single_host", 0, 2, 8))
        with self.assertRaises(ValueError):
            predictor.parse_topology("0H")

    def test_nh_spans_more_chips_and_kv(self):

        def run(topology):
            return predictor.predict_serving(
                predictor.PredictConfig(plugin_name="qwen3_5_hybrid_moe",
                                        topology=topology,
                                        concurrency=64,
                                        cap=32))

        one, two = run("1H"), run("2H")
        self.assertEqual((one.topology, one.chips), ("1H", 4))
        self.assertEqual((two.topology, two.chips), ("2H", 8))
        # An aggregated plugin with no topology resolves to its host count.
        self.assertEqual(run("").topology, "1H")


if __name__ == "__main__":
    unittest.main()
