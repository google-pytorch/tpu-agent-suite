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
"""plan_meshes.py: legal meshes with reasons, before anything is served."""

import json
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import plan_meshes  # noqa: E402

_CONFIGS = os.path.join(os.path.dirname(_HERE), "common", "testdata",
                        "oss_configs")


def _config(name):
    with open(os.path.join(_CONFIGS, name), encoding="utf-8") as f:
        return json.load(f)


class PlanMeshesTest(unittest.TestCase):

    def test_unranked_legal_first_and_every_rejection_has_a_reason(self):
        out = plan_meshes.plan(_config("Qwen3.8-27B.json"),
                               devices=8,
                               hbm_gib=94.75,
                               accelerator="tpu7x")
        self.assertFalse(out["priced"])
        legal = [x["label"] for x in out["legal"]]
        self.assertIn("TP4xDP2", legal)
        # Verified meshes come before meshes on never-served axes.
        n_verified = sum(1 for x in out["legal"]
                         if not x["unverified_on_torch_tpu"])
        self.assertTrue(
            all(not x["unverified_on_torch_tpu"]
                for x in out["legal"][:n_verified]))
        for x in out["rejected"]:
            self.assertTrue(x["rejected_by"], x["label"])
        tp1 = next(x for x in out["rejected"] if x["label"] == "TP1xDP8")
        self.assertIn("torchtpu_tp1_no_layout",
                      [r["id"] for r in tp1["rejected_by"]])

    def test_the_v7_tp1_rule_does_not_fire_on_v6e(self):
        out = plan_meshes.plan(_config("Qwen3.8-27B.json"),
                               devices=8,
                               hbm_gib=94.75,
                               accelerator="v6e")
        self.assertIn("TP1xDP8", [x["label"] for x in out["legal"]])

    def test_cli_writes_the_plan(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "plan", "meshes.json")
            rc = plan_meshes.main([
                "--hf-config",
                os.path.join(_CONFIGS, "gemma-4-31B-it.json"), "--devices",
                "8", "--hbm-gib-per-device", "94.75", "--accelerator", "tpu7x",
                "--out", out
            ])
            self.assertEqual(rc, 0)
            with open(out, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["mode"], "plan")
        self.assertEqual(
            plan_meshes.main([
                "--hf-config", "/nonexistent.json", "--devices", "8",
                "--hbm-gib-per-device", "94.75", "--out", "/tmp/x.json"
            ]), 2)


if __name__ == "__main__":
    unittest.main()
