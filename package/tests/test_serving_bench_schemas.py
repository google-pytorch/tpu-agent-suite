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
"""Tests for the tpu-serving-bench request and result contracts."""

from __future__ import annotations

import pathlib
import sys
import unittest

_PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
_REPO_ROOT = _PACKAGE_ROOT.parent

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from framework import agent_contracts, compiler, jsonio, utils  # noqa: E402
from framework.builder import package_checks  # noqa: E402

REQUEST = "schemas/serving-bench-request.json"
RESULT = "schemas/serving-bench-result.json"


def _load(rel: str) -> dict:
    return jsonio.load_json(_PACKAGE_ROOT / rel)


def _errors(payload: dict, schema: dict) -> list[str]:
    """Both halves the SubagentStop hook applies: shape, then status."""
    return (utils.validate_instance(payload, schema) +
            agent_contracts.check_status_payload(schema, payload))


def _example(schema: dict, action: str) -> dict:
    return dict(next(e for e in schema["examples"] if e["action"] == action))


class TestServingBenchSchemas(unittest.TestCase):
    """The serving-bench pair and the agent that binds it."""

    def test_schemas_are_registered_and_valid(self):
        registered = set(compiler.load_package(_PACKAGE_ROOT)["schemas"])
        for rel in (REQUEST, RESULT):
            with self.subTest(schema=rel):
                self.assertIn(rel, registered)
                self.assertEqual(utils.validate_schema_definition(_load(rel)),
                                 [])

    def test_examples_validate_and_cover_every_action(self):
        for rel in (REQUEST, RESULT):
            schema = _load(rel)
            examples = schema.get("examples", [])
            self.assertTrue(examples, f"{rel} has no examples")
            for i, example in enumerate(examples):
                with self.subTest(schema=rel, example=i):
                    self.assertEqual(_errors(example, schema), [])
        actions = {e["action"] for e in _load(REQUEST)["examples"]}
        self.assertEqual(actions, {"bench", "serve", "stop", "eval"})

    def test_the_engine_is_explicit_and_only_a_supported_one(self):
        schema = _load(REQUEST)
        request = _example(schema, "bench")
        del request["engine"]
        self.assertNotEqual(utils.validate_instance(request, schema), [])
        request["engine"] = "custom_fastapi"
        self.assertNotEqual(utils.validate_instance(request, schema), [])

    def test_each_action_needs_its_own_inputs(self):
        schema = _load(REQUEST)
        for action, field in (("bench", "arms"), ("serve", "deployment"),
                              ("stop", "servers")):
            with self.subTest(action=action):
                request = _example(schema, action)
                del request[field]
                self.assertNotEqual(utils.validate_instance(request, schema),
                                    [])
        # A bench names its workload once: a bench_request or a deployment.
        request = _example(schema, "bench")
        request["deployment"] = _example(schema, "serve")["deployment"]
        self.assertNotEqual(utils.validate_instance(request, schema), [])

    def test_an_eval_needs_its_config_and_limit(self):
        """They pick the protocol, the baseline and the gate size."""
        schema = _load(REQUEST)
        for field in ("config", "limit"):
            with self.subTest(field=field):
                request = _example(schema, "eval")
                del request[field]
                self.assertNotEqual(utils.validate_instance(request, schema),
                                    [])

    def test_a_bench_carrying_eval_fields_is_rejected(self):
        schema = _load(REQUEST)
        evaluation = _example(schema, "eval")
        for field in ("limit", "config", "vllm_server_cmd"):
            with self.subTest(field=field):
                request = _example(schema, "bench")
                request[field] = evaluation[field]
                self.assertNotEqual(utils.validate_instance(request, schema),
                                    [])

    def test_plugin_and_candidate_arms_require_digest_pinned_image(self):
        """`plugin` and `candidate_id` arms need a digest-pinned image; bare/patches arms may omit image or use a tag."""
        schema = _load(REQUEST)
        request = _example(schema, "bench")
        plugin_arm = next(a for a in request["arms"] if "plugin" in a)
        cand_arm = {
            "label": "cand",
            "image": plugin_arm["image"],
            "candidate_id": 7,
        }
        for arm in (plugin_arm, cand_arm):
            with self.subTest(arm_label=arm["label"]):
                # Moving tag with `plugin` or `candidate_id` is rejected.
                bad_tag = dict(arm, image="vllm/vllm:latest")
                self.assertNotEqual(
                    utils.validate_instance(dict(request, arms=[bad_tag]),
                                            schema), [])
                # Missing image with `plugin` or `candidate_id` is rejected.
                no_img = {k: v for k, v in arm.items() if k != "image"}
                self.assertNotEqual(
                    utils.validate_instance(dict(request, arms=[no_img]),
                                            schema), [])
                # An image that is only a newline is no digest either.
                blank = dict(arm, image="\n")
                self.assertNotEqual(
                    utils.validate_instance(dict(request, arms=[blank]),
                                            schema), [])
        # Non-plugin onboarding arm with a tag image or without an image
        # (single-target backend) is accepted.
        bare_arm = {"label": "baseline", "baseline": True}
        tag_arm = {
            "label": "baseline",
            "baseline": True,
            "image": "vllm/vllm:latest",
        }
        for ok in (bare_arm, tag_arm):
            with self.subTest(arm=ok):
                self.assertEqual(
                    utils.validate_instance(dict(request, arms=[ok]), schema),
                    [])
        # Unknown keys on an arm are still rejected by outer additionalProperties: false.
        extra_key_arm = dict(bare_arm, unknown_field=1)
        self.assertNotEqual(
            utils.validate_instance(dict(request, arms=[extra_key_arm]),
                                    schema), [])

    def test_arms_that_are_compared_run_images_pinned_by_digest(self):
        """One arm alone may name a tag; multi-arm comparisons must all use digests or all omit image."""
        schema = _load(REQUEST)
        request = _example(schema, "bench")
        digest = next(a for a in request["arms"] if "plugin" in a)["image"]
        tag = "vllm/vllm:latest"
        baseline = {"label": "baseline", "baseline": True}
        stack = {
            "label": "stack",
            "patches": ["scripts/common/vllm_patches/gpt_oss_mxfp4.py"],
        }

        def errors(*images):
            arms = [
                dict(arm, image=image) if image else arm
                for arm, image in zip((baseline, stack), images)
            ]
            return utils.validate_instance(dict(request, arms=arms), schema)

        for images in ((tag, ), (digest, ), (None, ), (digest, digest),
                       (None, None)):
            with self.subTest(accepted=images):
                self.assertEqual(errors(*images), [])
        for images in ((tag, tag), (tag, digest), (digest, tag), (tag, None),
                       (None, tag), (digest, None), (None, digest)):
            with self.subTest(rejected=images):
                self.assertNotEqual(errors(*images), [])
        # Empty arms list is rejected.
        self.assertNotEqual(
            utils.validate_instance(dict(request, arms=[]), schema), [])

    def test_an_image_is_a_digest_or_a_tag_never_empty(self):
        """`servers[].image` and `arms[].image` take any non-empty reference."""
        request_schema, result_schema = _load(REQUEST), _load(RESULT)
        stop = _example(request_schema, "stop")
        served = next(e for e in result_schema["examples"]
                      if e["status"] == "served")
        for name, payload, schema, check in (
            ("stop request", stop, request_schema, utils.validate_instance),
            ("served result", served, result_schema, _errors),
        ):
            server = payload["servers"][0]
            with self.subTest(payload=name):
                tagged = dict(server, image="vllm/vllm:latest")
                self.assertEqual(
                    check(dict(payload, servers=[tagged]), schema), [])
                empty = dict(server, image="")
                self.assertNotEqual(
                    check(dict(payload, servers=[empty]), schema), [])
        bench = _example(request_schema, "bench")
        empty_arm = {"label": "baseline", "baseline": True, "image": ""}
        self.assertNotEqual(
            utils.validate_instance(dict(bench, arms=[empty_arm]),
                                    request_schema), [])

    def test_tpu_topology_is_optional_for_single_slot_profiles(self):
        """Single-target profiles may omit `tpu.topology`, while malformed values are rejected."""
        schema = _load(REQUEST)
        bench = _example(schema, "bench")
        self.assertEqual(
            utils.validate_instance(
                dict(bench, tpu={"accelerator_type": "v6e-4"}), schema), [])
        self.assertNotEqual(
            utils.validate_instance(
                dict(bench,
                     tpu={
                         "accelerator_type": "v6e-4",
                         "topology": "unknown",
                     }), schema), [])

    def test_compute_profile_is_optional_and_non_empty_for_single_slot_claims(
            self):
        """Single-target requests may pin a plain compute profile name without colliding with boolean `profile`."""
        schema = _load(REQUEST)
        for action in ("bench", "serve"):
            request = _example(schema, action)
            with self.subTest(action=action):
                for ok_profile in ("v6e-vm-1", "my_vm.1"):
                    with self.subTest(compute_profile=ok_profile):
                        self.assertEqual(
                            utils.validate_instance(
                                dict(request, compute_profile=ok_profile),
                                schema), [])
                for bad_profile in ("", "v6e; id", "v6e'x", "v6e 1",
                                    "--profile"):
                    with self.subTest(compute_profile=bad_profile):
                        self.assertNotEqual(
                            utils.validate_instance(
                                dict(request, compute_profile=bad_profile),
                                schema), [])

    def test_non_container_measured_and_served_results_validate_without_image(
            self):
        """Single-target backends omit `image` and `sweep_dir` on measured/served results."""
        schema = _load(RESULT)
        served = next(e for e in schema["examples"] if e["status"] == "served")
        no_img_server = {
            k: v
            for k, v in served["servers"][0].items()
            if k not in ("image", "plugin", "sweep_dir")
        }
        self.assertEqual(
            _errors(dict(served, servers=[no_img_server]), schema), [])
        measured = next(e for e in schema["examples"]
                        if e["status"] == "measured")
        no_img_arm = {
            k: v
            for k, v in measured["arms"][0].items()
            if k not in ("image", "sweep_dir")
        }
        self.assertEqual(_errors(dict(measured, arms=[no_img_arm]), schema),
                         [])
        self.assertEqual(
            _errors(dict(measured, hardware="unknown", arms=[no_img_arm]),
                    schema), [])
        self.assertNotEqual(
            _errors(dict(measured, arms=[dict(no_img_arm, image="")]), schema),
            [])

    def test_an_arm_takes_its_own_server_args(self):
        """One arm adds vllm serve flags (an MTP arm); an empty or non-string flag is refused."""
        schema = _load(REQUEST)
        request = _example(schema, "bench")
        arm = dict(request["arms"][-1],
                   server_args=["--speculative-config", '{"method":"mtp"}'])
        ok = dict(request, arms=request["arms"][:-1] + [arm])
        self.assertEqual(utils.validate_instance(ok, schema), [])
        for bad in ([""], [3]):
            with self.subTest(server_args=bad):
                arms = request["arms"][:-1] + [dict(arm, server_args=bad)]
                self.assertNotEqual(
                    utils.validate_instance(dict(request, arms=arms), schema),
                    [])

    def test_a_short_plugin_sha_padded_with_zeros_is_refused(self):
        """A hill-climb session padded `2efe916` to 40 characters with zeros; that names no commit."""
        schema = _load(REQUEST)
        for request in schema["examples"]:
            arms = request.get("arms") or []
            for i, arm in enumerate(arms):
                if "plugin" not in arm:
                    continue
                padded = dict(arm,
                              plugin=dict(arm["plugin"],
                                          sha="2efe916" + "0" * 33))
                bad = dict(request, arms=arms[:i] + [padded] + arms[i + 1:])
                with self.subTest(action=request["action"]):
                    self.assertNotEqual(utils.validate_instance(bad, schema),
                                        [])

    def test_an_arm_takes_a_plugin_ref_or_registry_patches_not_both(self):
        """`plugin`, `patches`, or `candidate_id` — never any two (nor `candidate_id` + `server_args`)."""
        schema, res_schema = _load(REQUEST), _load(RESULT)
        request = _example(schema, "bench")
        arm = next(a for a in request["arms"] if "plugin" in a)
        base = {k: v for k, v in arm.items() if k != "plugin"}
        registry = dict(
            base, patches=["scripts/common/vllm_patches/gpt_oss_mxfp4.py"])
        cand = dict(base, candidate_id=7)
        for ok in (arm, registry, cand):
            self.assertEqual(
                utils.validate_instance(dict(request, arms=[ok]), schema), [])
        for bad in (dict(arm, patches=registry["patches"]),
                    dict(base, candidate_id=0), dict(arm, candidate_id=7),
                    dict(registry, candidate_id=7),
                    dict(cand, server_args=["--enable-expert-parallel"])):
            self.assertNotEqual(
                utils.validate_instance(dict(request, arms=[bad]), schema), [])
        # `eval` forbids `candidate_id` on arms (hc campaigns use `hc accuracy submit`).
        eval_req = _example(schema, "eval")
        eval_base = {
            k: v
            for k, v in eval_req["arms"][0].items()
            if k not in ("plugin", "patches")
        }
        self.assertNotEqual(
            utils.validate_instance(
                dict(eval_req, arms=[dict(eval_base, candidate_id=7)]),
                schema), [])
        # Result arms and `servers[]` enforce the same exclusivity.
        measured = next(e for e in res_schema["examples"]
                        if e["status"] == "measured")
        res_base = {
            k: v
            for k, v in measured["arms"][0].items() if k != "plugin"
        }
        res_cand = dict(res_base, candidate_id=7)
        self.assertEqual(_errors(dict(measured, arms=[res_cand]), res_schema),
                         [])
        self.assertNotEqual(
            _errors(dict(measured, arms=[dict(res_cand, patches=["p.patch"])]),
                    res_schema), [])
        stop_req = _example(schema, "stop")
        srv = dict(stop_req["servers"][0], candidate_id=7)
        self.assertEqual(
            utils.validate_instance(dict(stop_req, servers=[srv]), schema), [])
        self.assertNotEqual(
            utils.validate_instance(
                dict(stop_req, servers=[dict(srv, patches=["p.patch"])]),
                schema), [])
        served = next(e for e in res_schema["examples"]
                      if e["status"] == "served")
        self.assertNotEqual(
            _errors(
                dict(served,
                     servers=[dict(served["servers"][0], candidate_id=7)]),
                res_schema), [])

    def test_replay_record_is_a_request(self):
        """serving_bench_request.json re-sends as is, with its plan."""
        schema = _load(REQUEST)
        replays = [e for e in schema["examples"] if "plan" in e]
        self.assertTrue(replays)
        for replay in replays:
            self.assertEqual(utils.validate_instance(replay, schema), [])
            self.assertIn("hardware", replay)

    def test_served_servers_stop_as_returned(self):
        """`stop` takes the `servers` a `serve` result returned, as is."""
        req_schema, res_schema = _load(REQUEST), _load(RESULT)
        served = next(e for e in res_schema["examples"]
                      if e["status"] == "served")
        stop = dict(_example(req_schema, "stop"), servers=served["servers"])
        self.assertEqual(utils.validate_instance(stop, req_schema), [])

    def test_a_screening_read_names_its_cells_and_prompts(self):
        """A screening read names target cells and prompts per concurrency."""
        schema = _load(REQUEST)
        screening = [e for e in schema["examples"] if "points" in e]
        self.assertTrue(screening)
        request = dict(
            _example(schema, "bench"),
            label="serving-r1",
            points=["8192:1024:512", "8192:1024:1024"],
            prompts_per_concurrency=4,
            profile=False,
        )
        self.assertEqual(utils.validate_instance(request, schema), [])
        for omitted in ("points", "prompts_per_concurrency"):
            with self.subTest(omitted=omitted):
                partial = {k: v for k, v in request.items() if k != omitted}
                self.assertEqual(utils.validate_instance(partial, schema), [])
        bad_cases = (
            ("points", []),
            ("points", ["8192:1024"]),
            ("points", ["isl8192_osl1024_c512"]),
            ("prompts_per_concurrency", 3),
            ("prompts_per_concurrency", 4.5),
            ("lane", "other"),
        )
        for field, bad in bad_cases:
            with self.subTest(field=field, value=bad):
                self.assertNotEqual(
                    utils.validate_instance(dict(request, **{field: bad}),
                                            schema), [])
        for action in ("bench", "serve"):
            for lane in ("serving", "code"):
                with self.subTest(action=action, lane=lane):
                    self.assertEqual(
                        utils.validate_instance(
                            dict(_example(schema, action), lane=lane), schema),
                        [])

    def test_each_outcome_owes_its_payload(self):
        schema = _load(RESULT)
        for status, fields in (("measured", ("arms", "replay", "report")),
                               ("evaluated", ("arms", "gate", "gate_pp",
                                              "delta_pp", "report")),
                               ("served", ("servers", )), ("stopped",
                                                           ("stopped", ))):
            example = next(e for e in schema["examples"]
                           if e["status"] == status)
            for field in fields:
                with self.subTest(status=status, field=field):
                    payload = {k: v for k, v in example.items() if k != field}
                    self.assertNotEqual(_errors(payload, schema), [])

    def test_baseline_only_eval_result_validates_with_null_delta_pp(self):
        """A baseline-only eval returns status='evaluated' with delta_pp=None."""
        schema = _load(RESULT)
        evaluated = next(e for e in schema["examples"]
                         if e["status"] == "evaluated")
        baseline_arm = next(a for a in evaluated["arms"] if a.get("baseline"))
        payload = dict(
            evaluated,
            arms=[baseline_arm],
            gate="inconclusive",
            delta_pp=None,
        )
        self.assertEqual(_errors(payload, schema), [])
        # Omitting delta_pp is still rejected by dependentRequired on gate.
        without_delta = {k: v for k, v in payload.items() if k != "delta_pp"}
        self.assertNotEqual(_errors(without_delta, schema), [])

    def test_failures_owe_nothing(self):
        schema = _load(RESULT)
        for status in ("blocked", "failed"):
            with self.subTest(status=status):
                self.assertEqual(
                    _errors(
                        {
                            "status": status,
                            "summary": "stopped",
                            "failure_reason": "no slot",
                        }, schema), [])

    def test_missing_inputs_are_invalid_input(self):
        """The agent cannot ask, so a missing input is the caller's omission."""
        schema = _load(RESULT)
        self.assertNotIn("needs_input", schema["properties"]["status"]["enum"])
        self.assertNotEqual(
            _errors({
                "status": "invalid_input",
                "summary": "no workload",
            }, schema), [])

    def test_agent_binds_its_pair_and_delegates(self):
        agents = {
            a["name"]: a
            for a in compiler.load_package(_PACKAGE_ROOT)["agents"]
        }
        agent = agents["tpu-serving-bench"]
        self.assertEqual(agent.get("accepts"), REQUEST)
        self.assertEqual(agent.get("produces"), RESULT)
        self.assertEqual(agent.get("delegates"), ["tpu-diagnostics"])

    def test_chain_fits_the_depth(self):
        """tpu-agent -> tpu-serving-bench -> tpu-diagnostics."""
        manifest = compiler.load_package(_PACKAGE_ROOT)
        skills = [s for s in manifest["skills"] if s["name"] == "tpu-agent"]
        agents = {a["name"]: a for a in manifest["agents"]}
        self.assertIn("tpu-serving-bench", skills[0]["delegates"])
        package_checks.validate_delegation_graph(skills, agents, set())

    def test_served_server_accepts_optional_start_time(self):
        request_schema, result_schema = _load(REQUEST), _load(RESULT)
        served = next(e for e in result_schema["examples"]
                      if e["status"] == "served")
        stop = _example(request_schema, "stop")
        forwarded = {
            k: v
            for k, v in served["servers"][0].items() if k != "verification"
        }
        for name, payload, base_srv, schema, check in (
            ("served result", served, served["servers"][0], result_schema,
             _errors),
            ("stop request", stop, forwarded, request_schema,
             utils.validate_instance),
        ):
            with self.subTest(payload=name):
                for val in ("2026-11-28T20:15:00Z", None):
                    srv = dict(base_srv, start_time=val)
                    self.assertEqual(
                        check(dict(payload, servers=[srv]), schema), [])
                bad = dict(base_srv, start_time=123)
                self.assertNotEqual(
                    check(dict(payload, servers=[bad]), schema), [])


if __name__ == "__main__":
    unittest.main()
