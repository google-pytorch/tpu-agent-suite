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
"""tpu-sharding results pass the checks `SubagentStop` runs on them.

One result per (mode, workload) pair, built from what the scripts print, goes
through `agent_contracts.result_problems`: the schema with the runtime
validator (where `additionalProperties: true` is closed) and the
`status_requires` payload rule.
"""

# ruff: noqa: E402 -- framework is imported after the repo root joins sys.path
from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import unittest

_PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
_REPO_ROOT = _PACKAGE_ROOT.parent
_OH = _PACKAGE_ROOT / "scripts" / "tpu-sharding"
_SCRIPT_DIRS = [str(_OH), str(_OH / "training_mesh")]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from framework import agent_contracts, jsonio, utils

# The scripts use generic module names (`start`, `cli`, `report`). Import them
# with their directories on sys.path, then restore sys.path and sys.modules
# right away so the rest of test discovery never sees them; setUpModule puts
# both back for this module's tests only.
_SAVED_PATH = list(sys.path)
_SAVED_MODULES = set(sys.modules)
sys.path[:0] = _SCRIPT_DIRS
import propose  # noqa: E402
import start  # noqa: E402
import trainer_optimize  # noqa: E402

_LOADED = {
    name: mod
    for name, mod in sys.modules.items() if name not in _SAVED_MODULES
}
sys.path[:] = _SAVED_PATH
for _name in _LOADED:
    sys.modules.pop(_name, None)
_OUTER_PATH: list[str] = []


def setUpModule():  # pylint: disable=invalid-name
    _OUTER_PATH[:] = sys.path
    sys.path[:0] = _SCRIPT_DIRS
    sys.modules.update(_LOADED)


def tearDownModule():  # pylint: disable=invalid-name
    sys.path[:] = _OUTER_PATH
    for name in _LOADED:
        sys.modules.pop(name, None)


_CONFIGS = _PACKAGE_ROOT / "scripts" / "common" / "testdata" / "oss_configs"
_MESH = {"data": 1, "fsdp": 8, "tensor": 4, "sequence": 1, "expert": 2}
_OPS = [{
    "operation":
    "all-gather.10",
    "category":
    "all-gather",
    "raw_time_ps":
    450_000_000.0,
    "occurrences":
    32,
    "expression": ("%all-gather.10 = bf16[8192,4096] all-gather(bf16[1024,"
                   "4096] %p), replica_groups=[8,8]<=[64]"),
    "provenance":
    "jit(train_step)/params/fsdp",
}, {
    "operation": "dot.12",
    "category": "convolution",
    "raw_time_ps": 350_000_000.0,
    "occurrences": 32,
    "expression": "%dot.12 = bf16[1024,4096] dot(...)",
    "provenance": "jit(train_step)/mlp/wi",
}]


def _schema() -> dict:
    return jsonio.load_json(_PACKAGE_ROOT / "schemas" / "sharding-result.json")


def _base(mode: str, workload: str, status: str) -> dict:
    return {
        "status": status,
        "summary": "Rules only, nothing measured.",
        "run_id": "20261123T000000Z-000000000000",
        "mode": mode,
        "workload": workload,
    }


class ShardingResultSchemaTest(unittest.TestCase):

    def assertClean(self, result: dict) -> None:
        self.assertEqual(agent_contracts.result_problems(_schema(), result),
                         [])

    def test_start_vllm(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "layouts.json")
            self.assertEqual(
                start.main([
                    "--workload", "vllm", "--hf-config",
                    str(_CONFIGS / "Qwen3.8-27B.json"), "--devices", "8",
                    "--hbm-gib-per-device", "94.75", "--accelerator", "tpu7x",
                    "--out", out_path
                ]), 0)
            with open(out_path, encoding="utf-8") as f:
                out = json.load(f)
        result = _base("start", "vllm", "planned")
        result["start"] = dict(out, layouts_path=out_path)
        self.assertTrue(result["start"]["legal"])
        self.assertClean(result)

    def test_start_trainer(self):
        out = start.start_trainer(dict(_MESH),
                                  topology="4x4x4",
                                  platform="v5p",
                                  batch_size=128,
                                  num_heads=32,
                                  num_kv_heads=8)
        result = _base("start", "trainer", "planned")
        result["start"] = dict(out, workload="trainer", priced=False)
        self.assertClean(result)

    def test_optimize_trainer(self):
        with tempfile.TemporaryDirectory() as tmp:
            ops = os.path.join(tmp, "op_profile.json")
            with open(ops, "w", encoding="utf-8") as f:
                json.dump(_OPS, f)
            payload = trainer_optimize.analyze({
                "mesh": dict(_MESH),
                "topology": "4x4x4",
                "platform": "v5p",
                "ops_json": ops,
                "batch_size": 128,
                "num_heads": 32,
                "num_kv_heads": 8,
            })
            out = trainer_optimize.propose(
                payload, 2, [{
                    "source": "tpu-performance-optimization",
                    "id": "g1.h1",
                    "lever": "`MOE_APPROX_TOPK=1`"
                }])
        self.assertTrue(out["candidates"])
        result = _base("optimize", "trainer", "proposed")
        result.update(candidates_path=os.path.join(tmp, "candidates.json"),
                      candidates=out["candidates"],
                      vetted_hypotheses=out["vetted_hypotheses"])
        self.assertClean(result)

    def test_optimize_vllm(self):
        result = _base("optimize", "vllm", "proposed")
        result.update(
            candidates_path="/runs/r/artifacts/tpu-sharding/candidates.json",
            target={
                "points": ["8192/1024 c128"],
                "phase": "decode",
                "phase_source": "captured step times",
            },
            candidates=[{
                "cand_id": "m-tp2xdp4",
                "kind": "mesh",
                "status": "workload_dependent",
                "provenance": {
                    "detectors": ["D7_ar_plus_slice"]
                },
                "serving_change": {
                    "tp": 2,
                    "dp": 4
                },
                "deployments_json": "/runs/r/changes/m-tp2xdp4.json",
                "rank": 1,
                "target_phase_match": True,
            }])
        self.assertClean(result)

    def test_every_arm_propose_builds_is_a_valid_candidate(self):
        # The closed candidate schema must know each field of the bundle
        # and its two twins.
        bench = {"tp": 1, "dp": 8, "env": {}, "vllm_args": [], "patches": []}
        knobs = [{
            "cand_id": cid,
            "kind": "knob",
            "status": "unmeasured",
            "serving_change": {
                "tp": 1,
                "dp": 8
            },
            "argv_set": argv,
            "provenance": {},
        } for cid, argv in (("s-mns", {
            "--max-num-seqs": "64"
        }), ("s-kv", {
            "--kv-cache-dtype": "fp8"
        }), ("s-mtp", {
            "--speculative-config": '{"method": "mtp"}'
        }))]
        bundle = propose.fast_stack_bundle(knobs, bench)
        arms = [
            bundle,
            propose.perf_only_twin(bundle, knobs[:2], bench),
            propose.speculative_twin(bundle, knobs, bench)
        ]
        result = _base("optimize", "vllm", "proposed")
        result.update(candidates_path="/runs/r/candidates.json",
                      target={
                          "points": ["8k/1k c128"],
                          "phase": "decode",
                          "phase_source": "request shape"
                      },
                      candidates=[dict(a, rank=1) for a in arms])
        self.assertEqual(arms[2]["speculative_members"], ["s-mtp"])
        self.assertClean(result)

    def test_start_is_planned_not_proposed(self):
        result = _base("start", "vllm", "proposed")
        result["start"] = {"workload": "vllm", "priced": False, "legal": []}
        self.assertTrue(agent_contracts.result_problems(_schema(), result))


class ShardingResultContractTest(unittest.TestCase):
    """The schema's own examples, one per status, and the #246 rules."""

    @classmethod
    def setUpClass(cls):
        cls.schema = _schema()
        cls.request = jsonio.load_json(_PACKAGE_ROOT / "schemas" /
                                       "sharding-request.json")

    def _problems(self, payload: dict) -> list[str]:
        return agent_contracts.result_problems(self.schema, payload)

    def test_examples_validate(self):
        for rel, schema in (("result", self.schema), ("request",
                                                      self.request)):
            examples = schema.get("examples", [])
            self.assertTrue(examples, f"{rel} has no examples")
        for i, example in enumerate(self.schema["examples"]):
            with self.subTest(example=i, status=example["status"]):
                self.assertEqual(self._problems(example), [])

    def test_request_accepts_optional_sol_sweep(self):
        req = dict(self.request["examples"][0],
                   sol_sweep="/runs/x/artifacts/roofline/sol_e2e_sweep.json")
        self.assertEqual(utils.validate_instance(req, self.request), [])

    def test_request_hypothesis_accepts_phase_all(self):
        hyp = {
            "source": "tpu-performance-optimization",
            "id": "g1.h1",
            "lever": "--kv-cache-dtype=fp8",
            "rationale": "Halves KV cache HBM traffic",
            "expected_gain_pct": 12.0,
            "phase": "all",
        }
        req = dict(self.request["examples"][0], hypotheses=[hyp])
        self.assertEqual(utils.validate_instance(req, self.request), [])
        bad_req = dict(self.request["examples"][0],
                       hypotheses=[dict(hyp, phase="unknown")])
        self.assertNotEqual(utils.validate_instance(bad_req, self.request), [])

    def test_every_status_has_an_example(self):
        self.assertEqual({e["status"]
                          for e in self.schema["examples"]},
                         set(self.schema["properties"]["status"]["enum"]))

    def test_invalid_input_names_what_is_missing(self):
        bad = next(e for e in self.schema["examples"]
                   if e["status"] == "invalid_input")
        self.assertTrue(
            self._problems({
                k: v
                for k, v in bad.items() if k != "missing"
            }))
        self.assertNotIn("needs_input",
                         self.schema["properties"]["status"]["enum"])
        self.assertNotIn("failed", self.schema["status_requires"])

    def test_run_id_has_the_run_namespace_shape(self):
        ok = self.schema["examples"][0]
        self.assertTrue(self._problems(dict(ok, run_id="run-1")))

    def test_nested_objects_are_closed(self):
        proposed = next(e for e in self.schema["examples"]
                        if e["status"] == "proposed")
        cand = dict(proposed["candidates"][0], unexpected=1)
        self.assertTrue(self._problems(dict(proposed, candidates=[cand])))
        planned = next(e for e in self.schema["examples"]
                       if e["status"] == "planned")
        start = dict(planned["start"], unexpected=1)
        self.assertTrue(self._problems(dict(planned, start=start)))

    def test_knobs_present_path_is_optional_string(self):
        proposed = next(e for e in self.schema["examples"]
                        if e["status"] == "proposed")
        self.assertEqual(
            self._problems(
                dict(proposed,
                     knobs_present_path="/runs/r/artifacts/knobs_present.json")
            ), [])
        self.assertTrue(self._problems(dict(proposed, knobs_present_path=123)))

    def test_knob_probe_runs_on_a_cpu_node(self):
        """The probe needs no chip; without a CPU request it queues for one.

        `--cpu-requests` is a gke_job flag, so the command marks it optional
        and the text says to leave it out on other backends.
        """
        text = " ".join(
            (_PACKAGE_ROOT / "agents" / "tpu-sharding.md").read_text().split())
        self.assertIn(
            "knob_probe.py}} \\ [--cpu-requests cpu=1,memory=4Gi] \\", text)
        self.assertIn(
            "`--cpu-requests` is a `gke_job` flag: leave it out on other "
            "backends.", text)


if __name__ == "__main__":
    unittest.main()
