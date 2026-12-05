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
"""One registry, two modes: workloads never mix; start and optimize for both."""

import json
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_OH = _HERE
sys.path.insert(0, _OH)
sys.path.insert(0, os.path.join(_OH, "training_mesh"))

import analyze  # noqa: E402
import detector_registry  # noqa: E402
import propose  # noqa: E402
import start  # noqa: E402
import trainer_detectors  # noqa: E402
import trainer_optimize  # noqa: E402

_CONFIGS = os.path.join(os.path.dirname(_OH), "common", "testdata",
                        "oss_configs")

# A training step whose largest reducible collective is an fsdp all-gather
# (45% of op time) next to a tensor all-reduce (20%) and a matmul.
_OPS = [
    {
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
    },
    {
        "operation":
        "all-reduce.11",
        "category":
        "all-reduce",
        "raw_time_ps":
        200_000_000.0,
        "occurrences":
        32,
        "expression": ("%all-reduce.11 = bf16[1024,4096] all-reduce(bf16[1024,"
                       "4096] %x), replica_groups=[16,4]<=[64]"),
        "provenance":
        "jit(train_step)/mlp/wo",
    },
    {
        "operation": "dot.12",
        "category": "convolution",
        "raw_time_ps": 350_000_000.0,
        "occurrences": 32,
        "expression": "%dot.12 = bf16[1024,4096] dot(...)",
        "provenance": "jit(train_step)/mlp/wi",
    },
]
_MESH = {"data": 1, "fsdp": 8, "tensor": 4, "sequence": 1, "expert": 2}


def _trainer_inputs(tmp, **over):
    ops = os.path.join(tmp, "op_profile.json")
    with open(ops, "w", encoding="utf-8") as f:
        json.dump(_OPS, f)
    out = {
        "mesh": dict(_MESH),
        "topology": "4x4x4",
        "platform": "v5p",
        "ops_json": ops,
        "batch_size": 128,
        "sequence_length": 8192,
        "num_heads": 32,
        "num_kv_heads": 8,
    }
    out.update(over)
    return out


class RegistryTest(unittest.TestCase):

    def test_each_workload_gets_only_its_own_detectors(self):
        vllm = detector_registry.detectors("vllm")
        trainer = detector_registry.detectors("trainer")
        self.assertTrue(vllm and trainer)
        self.assertFalse(set(vllm) & set(trainer))
        self.assertTrue(all(d.workloads == ("trainer", ) for d in trainer))
        names = {d.__name__ for d in trainer}
        self.assertIn("t1_axis_collective_bound", names)
        self.assertNotIn("d1_host_gap", names)
        self.assertIn("d1_host_gap", {d.__name__ for d in vllm})

    def test_untagged_entries_are_serving_and_tags_are_checked(self):
        self.assertEqual(detector_registry.workloads_of(lambda: None),
                         ("vllm", ))
        with self.assertRaises(ValueError):
            detector_registry.for_workloads("sglang")
        with self.assertRaises(ValueError):
            detector_registry.detectors("training")

    def test_catalog_names_every_detector_once(self):
        cat = detector_registry.catalog()
        self.assertEqual(
            len(cat),
            len(detector_registry.detectors("vllm")) +
            len(detector_registry.detectors("trainer")))


class TrainerDetectorsTest(unittest.TestCase):

    def test_fsdp_gather_fires_t1_and_the_split_mesh_fires_t2(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = trainer_detectors.build_context(_trainer_inputs(tmp))
        found, errors = trainer_detectors.run(t)
        self.assertEqual(errors, [])
        ids = [f.detector_id for f in found]
        self.assertEqual(ids, ["T1_axis_collective_bound", "T2_torus_misfit"])
        axes = [e.value for e in found[0].evidence if e.metric == "axes"]
        self.assertEqual(axes, ["fsdp"])
        # No trainer finding ever names a knob.
        self.assertTrue(all(not f.knob_changes for f in found))

    def test_small_collectives_and_a_fitting_mesh_fire_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            inputs = _trainer_inputs(tmp)
            ops = [dict(o) for o in _OPS]
            ops[0]["raw_time_ps"] = 1_000_000.0
            ops[1]["raw_time_ps"] = 1_000_000.0
            with open(inputs["ops_json"], "w", encoding="utf-8") as f:
                json.dump(ops, f)
            inputs["mesh"] = {"fsdp": 16, "tensor": 4}
            t = trainer_detectors.build_context(inputs)
        found, _ = trainer_detectors.run(t)
        self.assertEqual([f.detector_id for f in found], [])

    def test_hbm_dcn_and_compile_rules(self):
        t = trainer_detectors.TrainerContext(mesh=dict(_MESH),
                                             memory={"peak_fraction": 0.95},
                                             dcn_pct=12.0,
                                             num_slices=2)
        ids = [f.detector_id for f in trainer_detectors.run(t)[0]]
        self.assertEqual(ids, ["T4_dcn_exposed", "T5_hbm_pressure"])
        with tempfile.TemporaryDirectory() as tmp:
            t = trainer_detectors.TrainerContext(
                mesh=dict(_MESH),
                compile={
                    "candidate_dir": tmp,
                    "exit_code": 1,
                    "compile_log": "RESOURCE_EXHAUSTED: out of memory"
                })
            found = trainer_detectors.t7_compile_not_landed(t)
        self.assertEqual(found[0].detector_id, "T7_compile_not_landed")
        self.assertIn("DROPPED", found[0].title)

    def test_global_collectives_and_a_mesh_mismatch_fire_t3_and_t6(self):
        t = trainer_detectors.TrainerContext(mesh=dict(_MESH),
                                             breakdown={
                                                 "global": {
                                                     "pct": 10.0
                                                 },
                                                 "mesh_mismatch": True
                                             })
        ids = [f.detector_id for f in trainer_detectors.run(t)[0]]
        self.assertIn("T3_global_collective", ids)
        self.assertIn("T6_mesh_mismatch", ids)

    def test_t4_names_no_axis_to_shrink(self):
        t = trainer_detectors.TrainerContext(mesh=dict(_MESH),
                                             dcn_pct=12.0,
                                             num_slices=2)
        (t4, ) = [
            f for f in trainer_detectors.run(t)[0]
            if f.detector_id == "T4_dcn_exposed"
        ]
        self.assertNotIn("axes", [e.metric for e in t4.evidence])

    def test_a_serving_mesh_is_refused(self):
        with self.assertRaisesRegex(ValueError, "vllm workload"):
            trainer_detectors.build_context({"mesh": {"tp": 4, "dp": 2}})


class TrainerOptimizeTest(unittest.TestCase):

    def _run(self, tmp, max_candidates=3, gates=None, **over):
        payload = trainer_optimize.analyze(_trainer_inputs(tmp, **over))
        if gates is None:
            return payload, trainer_optimize.propose(payload, max_candidates)
        # Patch the extension source, not candidate_gates, so the real
        # workload filter runs.
        saved = detector_registry._extensions  # pylint: disable=protected-access

        def extensions(attr):
            return tuple(gates) if attr == "CANDIDATE_GATES" else saved(attr)

        detector_registry._extensions = extensions  # pylint: disable=protected-access
        try:
            return payload, trainer_optimize.propose(payload, max_candidates)
        finally:
            detector_registry._extensions = saved  # pylint: disable=protected-access

    def test_only_moves_off_the_argued_axis_are_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, out = self._run(tmp)
        self.assertTrue(out["candidates"])
        for c in out["candidates"]:
            donors = {m.split("/")[0] for m in c["trainer_change"]["moves"]}
            self.assertTrue(
                "fsdp" in donors or c["provenance"]["hypothesis"] == "fsdp"
                or "T2_torus_misfit" in c["provenance"]["findings"], c)
            self.assertEqual(c["workload"], "trainer")
            self.assertNotIn("serving_change", c)
        # Moves that only grow fsdp are not argued for by an fsdp gather.
        growers = [x["label"] for x in out["not_argued_for"]]
        self.assertIn("m-data2xfsdp16xexpert2", growers)
        gains = [c["estimated_gain_pct"] for c in out["candidates"]]
        self.assertEqual(gains, sorted(gains, reverse=True))

    def test_max_caps_and_the_rest_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, out = self._run(tmp, max_candidates=1)
        self.assertEqual(len(out["candidates"]), 1)
        self.assertTrue(out["reported_only"])

    def test_a_gate_refuses_with_its_name(self):

        def no_sequence(cand, t):
            del t
            seq = cand["trainer_change"]["mesh"].get("sequence", 1)
            return (["sequence axis not allowed"] if seq > 1 else []), []

        no_sequence.workloads = ("trainer", )
        with tempfile.TemporaryDirectory() as tmp:
            _, out = self._run(tmp, gates=(no_sequence, ))
        refused = out["rejected_meshes"]
        self.assertTrue(refused)
        self.assertTrue(
            all(r["rejected_by"][0].startswith("no_sequence:")
                for r in refused))
        self.assertTrue(
            all(c["trainer_change"]["mesh"].get("sequence", 1) == 1
                for c in out["candidates"]))

    def test_a_gate_not_tagged_for_the_trainer_is_an_error(self):

        def serving_gate(cand, t):
            del cand, t
            return ["never"], []

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "for_workloads"):
                self._run(tmp, gates=(serving_gate, ))

    def test_modelled_losses_are_not_argued_for(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, out = self._run(tmp, max_candidates=10)
        self.assertTrue(
            all((c.get("estimated_gain_pct") or 0) > 0
                for c in out["candidates"]))

    def test_no_ops_json_proposes_no_move(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = trainer_optimize.analyze(_trainer_inputs(tmp))
            payload["trainer"].pop("ops_json")
            out = trainer_optimize.propose(payload, 3)
        self.assertEqual(out["candidates"], [])

    def test_a_reshape_carries_its_slice_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, out = self._run(tmp,
                               max_candidates=10,
                               allow_reshape=True,
                               topology="2x4x8")
        reshaped = [
            c for c in out["candidates"] + out["rejected_meshes"]
            if "on-4x4x4" in (c.get("cand_id") or c.get("label") or "")
        ]
        self.assertTrue(reshaped)
        every = out["candidates"] + [{
            "cand_id": x["label"]
        } for x in out["not_argued_for"]]
        ids = [c["cand_id"] for c in every]
        self.assertEqual(len(ids), len(set(ids)))
        for c in out["candidates"]:
            tc = c["trainer_change"]
            if "topology" in tc:
                self.assertIn(f"-on-{tc['topology']}", c["cand_id"])

    def test_serving_hypotheses_are_out_of_scope_for_a_trainer(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = trainer_optimize.analyze(_trainer_inputs(tmp))
            out = trainer_optimize.propose(
                payload, 3, [{
                    "source": "tpu-performance-optimization",
                    "id": "g1.h1",
                    "lever": "`MOE_APPROX_TOPK=1`"
                }])
        self.assertEqual(out["vetted_hypotheses"][0]["outcome"],
                         "out_of_scope")

    def test_a_mesh_without_an_op_profile_proposes_nothing(self):
        payload = trainer_optimize.analyze({
            "mesh": dict(_MESH),
            "topology": "4x4x4",
            "platform": "v5p",
        })
        out = trainer_optimize.propose(
            payload, 2, [{
                "source": "tpu-performance-optimization",
                "id": "g1.h1",
                "lever": "`MOE_APPROX_TOPK=1`"
            }])
        self.assertEqual(out["candidates"], [])
        self.assertEqual(out["vetted_hypotheses"][0]["hypothesis"], "g1.h1")

    def test_cli_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            trainer = os.path.join(tmp, "trainer.json")
            with open(trainer, "w", encoding="utf-8") as f:
                json.dump(_trainer_inputs(tmp), f)
            self.assertEqual(
                analyze.main([
                    "--workload", "trainer", "--trainer", trainer, "--out-dir",
                    tmp
                ]), 0)
            cands = os.path.join(tmp, "candidates.json")
            self.assertEqual(
                propose.main([
                    "--workload", "trainer", "--findings",
                    os.path.join(tmp, "findings.json"), "--max", "2", "--out",
                    cands
                ]), 0)
            with open(cands, encoding="utf-8") as f:
                out = json.load(f)
            with open(os.path.join(tmp, "findings.json"),
                      encoding="utf-8") as f:
                findings = json.load(f)
        self.assertEqual(findings["workload"], "trainer")
        self.assertEqual(len(out["candidates"]), 2)


class StartTest(unittest.TestCase):

    def test_vllm_start_is_the_layout_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "layouts.json")
            rc = start.main([
                "--workload", "vllm", "--hf-config",
                os.path.join(_CONFIGS, "Qwen3.8-27B.json"), "--devices", "8",
                "--hbm-gib-per-device", "94.75", "--accelerator", "tpu7x",
                "--out", out_path
            ])
            with open(out_path, encoding="utf-8") as f:
                out = json.load(f)
        self.assertEqual(rc, 0)
        self.assertEqual((out["mode"], out["workload"]), ("start", "vllm"))
        self.assertIn("TP4xDP2", [x["label"] for x in out["legal"]])

    def test_trainer_start_lists_moves_with_torus_fit(self):
        out = start.start_trainer(dict(_MESH),
                                  topology="4x4x4",
                                  platform="v5p",
                                  batch_size=128,
                                  num_heads=32,
                                  num_kv_heads=8)
        self.assertEqual(out["legal"][0]["kind"], "baseline")
        self.assertFalse(out["legal"][0]["fits_without_split"])
        later = out["legal"][1:]
        self.assertTrue(later)
        fits = [r["fits_without_split"] for r in later]
        self.assertEqual(fits, sorted(fits, reverse=True))

    def test_trainer_start_checks_a_trainer_not_a_vllm_engine(self):
        cfg = {
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "num_experts": 8,
        }
        out = start.start_trainer({
            "fsdp": 8,
            "tensor": 4,
            "expert": 2
        },
                                  topology="4x4x4",
                                  platform="v5p",
                                  model_config=cfg)
        reasons = " ".join(" ".join(r["rejected_by"]) for r in out["rejected"])
        self.assertNotIn("vLLM", reasons)

    def test_an_illegal_baseline_is_not_listed_as_legal(self):
        out = start.start_trainer(dict(_MESH),
                                  topology="4x4x4",
                                  platform="v5p",
                                  batch_size=4)
        kinds = [r["kind"] for r in out["legal"]]
        self.assertNotIn("baseline", kinds)
        base = next(r for r in out["rejected"] if r["kind"] == "baseline")
        self.assertTrue(base["rejected_by"])

    def test_trainer_start_refuses_a_serving_mesh_and_missing_inputs(self):
        with self.assertRaises(ValueError):
            start.start_trainer({"tp": 4, "dp": 2}, topology="2x2x1")
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(
                start.main([
                    "--workload", "trainer", "--out",
                    os.path.join(tmp, "x.json")
                ]), 2)
            self.assertEqual(
                start.main([
                    "--workload", "vllm", "--out",
                    os.path.join(tmp, "x.json")
                ]), 2)


if __name__ == "__main__":
    unittest.main()
