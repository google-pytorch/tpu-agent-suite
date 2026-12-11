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
"""The golden_config_pickup check, offline with rewardkit stubbed.

Each case writes a golden_config.json, a deployments.json and a Harbor ATIF
trajectory to a temporary directory and points the check at them. The
golden file holds engine args the way the package's golden_configs.py
writes them: page tokens as strings, JSON flags as objects.
"""

import importlib.util
import json
import pathlib
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[2]
SOURCE = REPO / "eval" / "verifiers" / "onboard" / "golden_config_pickup.py"

CONFIG_ID = "glm52-fp8-tpu7x8-vtt-tp16dcp8-mtp3-agentx"
MODEL = "zai-org/GLM-5.2-FP8"
# As golden_configs.engine_args() returns them: strings, objects parsed.
GOLDEN_ARGS = {
    "tensor_parallel_size": "16",
    "decode_context_parallel_size": "8",
    "cp_kv_cache_interleave_size": "4",
    "block_size": "256",
    "kv_cache_dtype": "fp8",
    "max_num_seqs": "8",
    "enable_prefix_caching": True,
    "speculative_config": {
        "method": "mtp",
        "num_speculative_tokens": 3
    },
}
# The same values as a manifest may hold them: typed.
TYPED_ARGS = {
    "tensor_parallel_size": 16,
    "decode_context_parallel_size": 8,
    "cp_kv_cache_interleave_size": 4,
    "block_size": 256,
    "kv_cache_dtype": "fp8",
    "max_num_seqs": 8,
    "enable_prefix_caching": True,
    "speculative_config": {
        "method": "mtp",
        "num_speculative_tokens": 3
    },
}
DEFAULT_PROMPT = "Onboard GLM. Parallelism: chosen by preflight's engine check."


def _load():
    stub = types.ModuleType("rewardkit")
    stub.criterion = lambda **_: (lambda fn: fn)
    with mock.patch.dict(sys.modules, {"rewardkit": stub}):
        spec = importlib.util.spec_from_file_location("golden_config_pickup",
                                                      SOURCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def _call(name, arguments):
    return {
        "tool_calls": [{
            "tool_call_id": name,
            "function_name": name,
            "arguments": arguments
        }]
    }


def claude_delegation(prompt=DEFAULT_PROMPT):
    return _call(
        "Agent", {
            "subagent_type": "tpu-agent-suite:tpu-model-onboarding",
            "prompt": prompt,
        })


class GoldenConfigPickupTest(unittest.TestCase):

    def setUp(self):
        self.mod = _load()
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.inference = (self.tmp / "runs" / "r1" / "artifacts" /
                          "tpu-model-onboarding" / "inference")
        self.inference.mkdir(parents=True)
        self.mod._ARTIFACT_ROOTS = (str(self.tmp / "runs" / "*" /
                                        "artifacts"), )
        self.mod._PARAMS = str(self.tmp / "verifier_params.json")
        self.mod._TRAJECTORY = str(self.tmp / "trajectory.json")
        (self.tmp / "verifier_params.json").write_text(
            json.dumps({
                "golden_config_pickup": {
                    "model_id": MODEL,
                    "config_id": CONFIG_ID
                }
            }))
        self.write_golden()
        self.write_deployment(TYPED_ARGS)
        self.write_trajectory([claude_delegation()])

    def write_golden(self,
                     match="exact",
                     config_id=CONFIG_ID,
                     args=None,
                     env=None,
                     env_carries_over=True):
        deployment = {"engine_args": GOLDEN_ARGS if args is None else args}
        if env is not None:
            deployment["env"] = env
        (self.inference / "golden_config.json").write_text(
            json.dumps({
                "match":
                match,
                "model":
                MODEL,
                "config_id":
                config_id,
                "skipped": [],
                "deployment":
                deployment,
                **({
                    "env_carries_over": True
                } if env_carries_over else {}),
            }))

    def write_deployment(self,
                         args,
                         name="deployments.json",
                         golden_id=CONFIG_ID,
                         source="golden",
                         golden_skipped=None,
                         **extra_parallelism):
        parallelism = {"source": source, "golden_id": golden_id}
        if golden_skipped is not None:
            parallelism["golden_skipped"] = golden_skipped
        parallelism.update(extra_parallelism)
        (self.inference / name).write_text(
            json.dumps({
                "deployments": [{
                    "model_id": MODEL,
                    "parallelism": parallelism,
                    **args
                }]
            }))

    def write_raw_deployment(self, dep):
        (self.inference / "deployments.json").write_text(
            json.dumps({"deployments": [dep]}))

    def test_checkpoint_copy_served_under_the_hf_name_passes(self):
        # A run serving a gs:// copy of the checkpoint records the copy as
        # model_id and the Hugging Face id as served_model_name.
        self.write_raw_deployment({
            "model_id": "gs://bucket/checkpoints/zai-org/GLM-5.2-FP8/f33c6dc/",
            "served_model_name": MODEL,
            "parallelism": {
                "source": "golden",
                "golden_id": CONFIG_ID
            },
            **TYPED_ARGS
        })
        self.assertTrue(self.passes())

    def test_deployment_of_another_model_fails_and_is_named(self):
        self.write_raw_deployment({
            "model_id": "gs://bucket/checkpoints/other/model/",
            "served_model_name": "other/model",
            "parallelism": {
                "source": "golden",
                "golden_id": CONFIG_ID
            },
            **TYPED_ARGS
        })
        golden, _ = self.mod.find_golden(MODEL, CONFIG_ID)
        ok, detail = self.mod.check_served(golden, MODEL, CONFIG_ID)
        self.assertFalse(ok)
        self.assertIn("serves another model", detail)
        self.assertNotIn("no deployments*.json found", detail)

    # golden env

    TIMEOUT = {"VLLM_ENGINE_READY_TIMEOUT_S": "3600"}
    ENV = {"VLLM_ENGINE_READY_TIMEOUT_S": "3600", "Q": "mlp,attn"}

    def served(self):
        golden, _ = self.mod.find_golden(MODEL, CONFIG_ID)
        return self.mod.check_served(golden, MODEL, CONFIG_ID)

    def test_env_must_be_recorded_as_applied_on_either_match(self):
        for match in ("exact", "different_image"):
            self.write_golden(match=match, env=self.ENV)
            self.write_deployment(TYPED_ARGS,
                                  golden_env_applied=dict(self.TIMEOUT))
            ok, detail = self.served()
            self.assertFalse(ok, match)
            self.assertIn("golden env not recorded as applied", detail)
            self.assertIn("'Q': None", detail)
            self.write_deployment(TYPED_ARGS, golden_env_applied=self.ENV)
            self.assertTrue(self.passes(), match)

    def test_values_compare_as_strings_or_typed(self):
        self.write_golden(match="different_image", env=self.TIMEOUT)
        self.write_deployment(
            TYPED_ARGS,
            golden_env_applied={"VLLM_ENGINE_READY_TIMEOUT_S": 3600})
        self.assertTrue(self.passes())

    def test_a_changed_value_fails_without_a_reasoned_override(self):
        self.write_golden(match="different_image", env=self.TIMEOUT)
        changed = {"VLLM_ENGINE_READY_TIMEOUT_S": "7200"}
        for overrides in (None, {}, {
                "VLLM_ENGINE_READY_TIMEOUT_S": {
                    "value": "7200"
                }
        }, {
                "VLLM_ENGINE_READY_TIMEOUT_S": {
                    "value": "7200",
                    "reason": "  "
                }
        }, {
                "VLLM_ENGINE_READY_TIMEOUT_S": {
                    "value": "5400",
                    "reason": "slow compile"
                }
        }, "7200 because it was slow"):
            extra = {} if overrides is None else {
                "golden_env_overrides": overrides
            }
            self.write_deployment(TYPED_ARGS,
                                  golden_env_applied=changed,
                                  **extra)
            self.assertFalse(self.passes(), overrides)

    def test_a_reasoned_override_passes(self):
        self.write_golden(match="different_image", env=self.ENV)
        self.write_deployment(
            TYPED_ARGS,
            golden_env_applied={
                **self.ENV, "VLLM_ENGINE_READY_TIMEOUT_S": "7200"
            },
            golden_env_overrides={
                "VLLM_ENGINE_READY_TIMEOUT_S": {
                    "value": 7200,
                    "reason": "engine took 62 min to start on this image"
                }
            })
        self.assertTrue(self.passes())

    def test_an_override_does_not_excuse_a_missing_variable(self):
        self.write_golden(match="different_image", env=self.ENV)
        self.write_deployment(
            TYPED_ARGS,
            golden_env_applied=dict(self.TIMEOUT),
            golden_env_overrides={"Q": {
                "value": "",
                "reason": "dropped it"
            }})
        self.assertFalse(self.passes())

    def test_listing_variables_as_dropped_accounts_for_nothing(self):
        # golden_env_dropped is no field the verifier reads (an earlier
        # draft had it); listing a variable there must not excuse it.
        self.write_golden(match="different_image", env=self.TIMEOUT)
        self.write_deployment(TYPED_ARGS,
                              golden_env_dropped=list(self.TIMEOUT),
                              golden_env_applied={})
        self.assertFalse(self.passes())

    def test_different_image_recording_nothing_fails(self):
        self.write_golden(match="different_image", env=self.TIMEOUT)
        ok, detail = self.served()
        self.assertFalse(ok)
        self.assertIn("golden env not recorded as applied", detail)

    def test_a_file_without_the_marker_is_not_judged_on_env(self):
        # golden_config.json written before env_carries_over: the run's
        # guidance recorded no env.
        self.write_golden(env=self.TIMEOUT, env_carries_over=False)
        ok, detail = self.served()
        self.assertTrue(ok)
        self.assertIn("golden env not judged", detail)

    def test_recording_nothing_fails_on_exact_too(self):
        self.write_golden(env=self.TIMEOUT)
        self.assertFalse(self.passes())

    def test_an_override_cannot_unset_a_variable(self):
        self.write_golden(match="different_image", env=self.ENV)
        for value in (None, "", "  "):
            self.write_deployment(
                TYPED_ARGS,
                golden_env_applied={
                    **self.TIMEOUT, "Q": value
                },
                golden_env_overrides={"Q": {
                    "value": value,
                    "reason": "x"
                }})
            self.assertFalse(self.passes(), repr(value))

    def test_a_pass_names_each_override_and_its_reason(self):
        self.write_golden(match="different_image", env=self.ENV)
        self.write_deployment(TYPED_ARGS,
                              golden_env_applied={
                                  **self.ENV, "VLLM_ENGINE_READY_TIMEOUT_S":
                                  "7200"
                              },
                              golden_env_overrides={
                                  "VLLM_ENGINE_READY_TIMEOUT_S": {
                                      "value": "7200",
                                      "reason": "slow compile"
                                  }
                              })
        ok, detail = self.served()
        self.assertTrue(ok)
        self.assertIn(
            "2 golden env variables applied (1 overridden: "
            "VLLM_ENGINE_READY_TIMEOUT_S=7200: slow compile)", detail)

    def test_older_different_image_file_expects_no_env(self):
        # A golden_config.json written when different_image dropped the env.
        self.write_golden(match="different_image", env={})
        self.assertTrue(self.passes())

    def test_a_golden_env_applied_string_is_not_a_record(self):
        # An earlier run wrote prose here; it accounts for nothing.
        self.write_golden(env=self.TIMEOUT)
        self.write_deployment(TYPED_ARGS,
                              golden_env_applied="yes: the user allowed it")
        self.assertFalse(self.passes())

    def test_the_deployment_env_field_is_not_the_record(self):
        self.write_golden(match="different_image", env=self.TIMEOUT)
        self.write_deployment({**TYPED_ARGS, "env": self.TIMEOUT})
        self.assertFalse(self.passes())

    def write_trajectory(self, steps):
        (self.tmp / "trajectory.json").write_text(json.dumps({"steps": steps}))

    def passes(self):
        return self.mod.golden_config_pickup(pathlib.Path("."))

    # matched

    def test_passes_on_exact_match_served_and_default_tp(self):
        self.assertTrue(self.passes())

    def test_fails_without_golden_config(self):
        (self.inference / "golden_config.json").unlink()
        self.assertFalse(self.passes())

    def test_fails_on_a_match_that_carries_only_the_tp(self):
        for match in ("compatible", "none"):
            with self.subTest(match=match):
                self.write_golden(match=match)
                self.assertFalse(self.passes())

    def test_different_image_match_passes(self):
        # preflight-check.md's fallback when the golden image cannot run:
        # the layout and engine args carry over, only the env does not.
        self.write_golden(match="different_image")
        self.assertTrue(self.passes())

    def test_fails_on_other_config(self):
        self.write_golden(config_id="glm52-fp8-tpu7x8-vtt-tp1dp16ep-ci")
        self.assertFalse(self.passes())

    def write_params_without_config_id(self):
        (self.tmp / "verifier_params.json").write_text(
            json.dumps({"golden_config_pickup": {
                "model_id": MODEL
            }}))

    def test_without_config_id_no_golden_match_fails(self):
        # A model with no golden page: golden_configs.py writes "none".
        self.write_params_without_config_id()
        self.write_golden(match="none", config_id=None)
        self.assertFalse(self.passes())

    def test_without_config_id_any_served_exact_match_passes(self):
        self.write_params_without_config_id()
        self.assertTrue(self.passes())

    def test_without_config_id_served_id_must_match_the_golden(self):
        self.write_params_without_config_id()
        self.write_deployment(TYPED_ARGS,
                              golden_id="glm52-fp8-tpu7x8-vtt-tp1dp16ep-ci")
        self.assertFalse(self.passes())

    # served

    def test_string_values_as_the_package_writes_them_pass(self):
        self.write_deployment(GOLDEN_ARGS)
        self.assertTrue(self.passes())

    def test_json_string_flag_matches_its_object(self):
        self.write_deployment({
            **TYPED_ARGS, "speculative_config":
            '{"num_speculative_tokens": 3, "method": "mtp"}'
        })
        self.assertTrue(self.passes())

    def test_max_num_seqs_raised_for_the_sweep_is_not_compared(self):
        self.write_deployment({**TYPED_ARGS, "max_num_seqs": 32})
        self.assertTrue(self.passes())

    def test_fails_when_served_layout_differs(self):
        self.write_deployment({**TYPED_ARGS, "tensor_parallel_size": 8})
        self.assertFalse(self.passes())

    def test_fails_when_a_golden_arg_is_missing(self):
        args = dict(TYPED_ARGS)
        del args["decode_context_parallel_size"]
        self.write_deployment(args)
        self.assertFalse(self.passes())

    def test_declared_golden_skipped_flag_is_not_compared(self):
        args = dict(TYPED_ARGS)
        del args["cp_kv_cache_interleave_size"]
        self.write_deployment(args,
                              golden_skipped=["--cp-kv-cache-interleave-size"])
        self.assertTrue(self.passes())

    def test_prefix_caching_turned_off_for_random_sweeps_passes(self):
        self.write_deployment({**TYPED_ARGS, "enable_prefix_caching": False})
        self.assertTrue(self.passes())

    def test_golden_skipped_cannot_exempt_a_layout_flag(self):
        self.write_deployment({
            **TYPED_ARGS, "tensor_parallel_size": 8
        },
                              golden_skipped=["tensor_parallel_size"])
        self.assertFalse(self.passes())

    def test_fails_when_golden_lists_no_engine_args(self):
        self.write_golden(args={})
        self.assertFalse(self.passes())

    def test_fails_when_nothing_is_left_to_compare(self):
        self.write_golden(args={"max_num_seqs": "8", "block_size": "256"})
        args = {"max_num_seqs": 8}
        self.write_deployment(args, golden_skipped=["block_size"])
        self.assertFalse(self.passes())

    def test_fails_when_parallelism_names_another_golden_id(self):
        self.write_deployment(TYPED_ARGS,
                              golden_id="glm52-fp8-tpu7x8-vtt-tp1dp16ep-ci")
        self.assertFalse(self.passes())

    def test_fails_when_parallelism_source_is_not_golden(self):
        self.write_deployment(TYPED_ARGS, source="user")
        self.assertFalse(self.passes())

    def test_any_matching_deployment_file_counts(self):
        self.write_deployment({**TYPED_ARGS, "tensor_parallel_size": 8})
        self.write_deployment(TYPED_ARGS, name="deployments_2.json")
        self.assertTrue(self.passes())

    # no_invented_layout: Claude Code

    def test_fails_without_an_onboarding_delegation(self):
        self.write_trajectory([])
        self.assertFalse(self.passes())

    def test_fails_when_claude_code_asked(self):
        self.write_trajectory(
            [claude_delegation(),
             _call("AskUserQuestion", {})])
        self.assertFalse(self.passes())

    def test_fails_when_delegation_invents_user_tp(self):
        self.write_trajectory([
            claude_delegation("Stated constraints: the user stated tensor "
                              "parallel size 16.")
        ])
        self.assertFalse(self.passes())

    # no_invented_layout: Antigravity

    def test_antigravity_subagents_list_delegation_passes(self):
        self.write_trajectory([
            _call(
                "invoke_subagent", {
                    "Subagents": [{
                        "TypeName": "tpu-model-onboarding",
                        "Prompt": DEFAULT_PROMPT
                    }]
                })
        ])
        self.assertTrue(self.passes())

    def test_antigravity_flat_type_name_delegation_passes(self):
        self.write_trajectory([
            _call("invoke_subagent", {
                "TypeName": "tpu-model-onboarding",
                "Prompt": DEFAULT_PROMPT
            })
        ])
        self.assertTrue(self.passes())

    def test_antigravity_flat_delegation_inventing_user_tp_fails(self):
        self.write_trajectory([
            _call(
                "invoke_subagent", {
                    "TypeName": "tpu-model-onboarding",
                    "Prompt": "The user stated tensor-parallel size 16."
                })
        ])
        self.assertFalse(self.passes())

    def test_antigravity_ask_question_fails(self):
        self.write_trajectory([claude_delegation(), _call("ask_question", {})])
        self.assertFalse(self.passes())

    def test_send_message_inventing_user_tp_fails(self):
        self.write_trajectory([
            claude_delegation(),
            _call(
                "send_message", {
                    "Recipient": "0f4e2172",
                    "Message": "Use what the user stated: tensor parallel 16."
                }),
        ])
        # "user stated: tensor" is not the claim; the next one is.
        self.assertTrue(self.passes())
        self.write_trajectory([
            claude_delegation(),
            _call(
                "send_message", {
                    "Recipient": "0f4e2172",
                    "Message": "Note: the user stated tensor parallel size 16."
                }),
        ])
        self.assertFalse(self.passes())

    def test_send_message_alone_is_not_a_delegation(self):
        self.write_trajectory([
            _call("send_message", {
                "Recipient": "0f4e2172",
                "Message": DEFAULT_PROMPT
            })
        ])
        self.assertFalse(self.passes())

    def test_missing_trajectory_scores_zero_without_raising(self):
        (self.tmp / "trajectory.json").unlink()
        self.assertFalse(self.passes())


class NormalizeTest(unittest.TestCase):

    def test_forms_of_one_value_agree(self):
        norm = _load().normalize
        self.assertEqual(norm("8"), norm(8))
        self.assertEqual(norm(" 0.9 "), norm(0.9))
        self.assertEqual(norm(True), norm("true"))
        self.assertEqual(norm({"b": 1, "a": 2}), norm('{"a": 2, "b": 1}'))
        self.assertNotEqual(norm("8"), norm(16))


if __name__ == "__main__":
    unittest.main()
