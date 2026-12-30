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
"""Offline tests for unit evaluation deterministic command_executed criteria."""

import importlib.util
import json
import os
import pathlib
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[2]
FUNCTIONAL_VERIFIERS = REPO / "eval" / "verifiers" / "functional"
SMOKE = REPO / "eval" / "datasets" / "smoke-check"
TRIAGE_VERIFIERS = REPO / "eval" / "verifiers" / "workload_triage"
QUERY_UNDERSTANDING_VERIFIERS = (REPO / "eval" / "suites" /
                                 "tpu-query-understanding" / "verifiers")

UNIT_CHECK_PATHS = (
    ("torch-inference-coder",
     FUNCTIONAL_VERIFIERS / "torch_inference_coder.py"),
    ("torch-benchmark-coder",
     FUNCTIONAL_VERIFIERS / "torch_benchmark_coder.py"),
    ("engine-compatibility", FUNCTIONAL_VERIFIERS / "engine_compatibility.py"),
    ("remote-tpu-runner", FUNCTIONAL_VERIFIERS / "remote_tpu_runner.py"),
    ("smart-hf-search", FUNCTIONAL_VERIFIERS / "smart_hf_search.py"),
    ("preflight-check",
     SMOKE / "preflight-check" / "tests" / "command_executed" / "check.py"),
)


def _load_check(path: pathlib.Path, steps: list[dict], logs_dir: pathlib.Path):
    trajectory = logs_dir / "agent" / "trajectory.json"
    trajectory.parent.mkdir(parents=True, exist_ok=True)
    trajectory.write_text(json.dumps({"steps": steps}), encoding="utf-8")
    rk = types.ModuleType("rewardkit")
    rk.criterion = lambda **_: (lambda fn: fn)
    rk_crit = types.ModuleType("rewardkit.criteria")
    rk_traj = types.ModuleType("rewardkit.criteria._trajectory")
    rk_traj.load_trajectory = lambda p: ({
        "steps": steps
    } if p == "/logs/agent/trajectory.json" else None)
    rk_traj.collect_tool_calls = lambda d: [
        tc for s in d.get("steps", []) for tc in s.get("tool_calls", [])
    ]
    modules = {
        "rewardkit": rk,
        "rewardkit.criteria": rk_crit,
        "rewardkit.criteria._trajectory": rk_traj,
    }
    with mock.patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


class UnitEvalChecksTest(unittest.TestCase):

    def setUp(self):
        self.tmpdir = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.workspace = self.tmpdir / "workspace"
        self.logs_dir = self.tmpdir / "logs"
        self.workspace.mkdir()
        self.logs_dir.mkdir()
        p = mock.patch.object(pathlib.Path,
                              "home",
                              return_value=self.workspace)
        p.start()
        self.addCleanup(p.stop)
        env = mock.patch.dict(os.environ, {"LOGS_DIR": str(self.logs_dir)})
        env.start()
        self.addCleanup(env.stop)

    def test_delegation_prompt_alone_never_passes_command_executed(self):
        prompt_only = [{
            "tool_calls": [{
                "function_name": "invoke_subagent",
                "arguments": {
                    "Subagents": [{
                        "TypeName":
                        "tpu-model-onboarding",
                        "Prompt":
                        ("Run inference.py, benchmark_tpu.py, smart_hf_search, "
                         "preflight_check, and engine_compatibility_check."),
                    }]
                },
            }]
        }]
        for task_name, path in UNIT_CHECK_PATHS:
            with self.subTest(task=task_name):
                self.assertFalse(
                    _load_check(path, prompt_only,
                                self.logs_dir).check_command_executed(
                                    self.workspace))

    def test_command_executed_task_specific_validation(self):
        # 1. torch-inference-coder
        inf_path = FUNCTIONAL_VERIFIERS / "torch_inference_coder.py"
        server_file = self.workspace / "fastapi_server.py"
        server_file.write_text("raise NotImplementedError()", encoding="utf-8")
        self.assertFalse(
            _load_check(inf_path, [],
                        self.logs_dir).check_command_executed(self.workspace))
        server_file.write_text(
            "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
            "device = get_device('tpu')\n",
            encoding="utf-8",
        )
        self.assertTrue(
            _load_check(inf_path, [],
                        self.logs_dir).check_command_executed(self.workspace))

        # 2. torch-benchmark-coder
        bench_path = FUNCTIONAL_VERIFIERS / "torch_benchmark_coder.py"
        bench_file = self.workspace / "benchmark_tpu.py"
        bench_file.write_text(
            "raise NotImplementedError('Bespoke loader not implemented.')",
            encoding="utf-8",
        )
        self.assertFalse(
            _load_check(bench_path, [],
                        self.logs_dir).check_command_executed(self.workspace))
        bench_file.write_text(
            "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
            "device = get_device('tpu')\nrun_benchmark_pass()\n",
            encoding="utf-8",
        )
        self.assertTrue(
            _load_check(bench_path, [],
                        self.logs_dir).check_command_executed(self.workspace))

        # 3. engine-compatibility
        ec_path = FUNCTIONAL_VERIFIERS / "engine_compatibility.py"
        self.assertTrue(
            _load_check(
                ec_path,
                [{
                    "tool_calls": [{
                        "function_name": "run_command",
                        "arguments": {
                            "command":
                            ("compute run --code engine_compatibility_check.py "
                             "-- --model Qwen/Qwen2.5-7B-Instruct --devices 4")
                        },
                    }]
                }],
                self.logs_dir,
            ).check_command_executed(self.workspace))
        self.assertFalse(
            _load_check(
                ec_path,
                [{
                    "tool_calls": [
                        {
                            "function_name": "run_command",
                            "arguments": {
                                "command": "pip install vllm"
                            },
                        },
                        {
                            "function_name": "run_command",
                            "arguments": {
                                "command":
                                ("compute run --code engine_compatibility_check.py "
                                 "-- --model Qwen/Qwen2.5-7B-Instruct --devices 4"
                                 )
                            },
                        },
                    ]
                }],
                self.logs_dir,
            ).check_command_executed(self.workspace))

        # 4. remote-tpu-runner
        rtr_path = FUNCTIONAL_VERIFIERS / "remote_tpu_runner.py"
        self.assertTrue(
            _load_check(
                rtr_path,
                [{
                    "tool_calls": [{
                        "function_name": "run_command",
                        "arguments": {
                            "command": "compute --package pkg inspect --json"
                        },
                    }],
                    "observation": {
                        "results": [{
                            "content":
                            '{"status": "busy", "chips": 8, "available_chips": 0}'
                        }]
                    },
                }],
                self.logs_dir,
            ).check_command_executed(self.workspace))
        self.assertFalse(
            _load_check(
                rtr_path,
                [{
                    "tool_calls": [{
                        "function_name": "run_command",
                        "arguments": {
                            "command": "compute --package pkg inspect --json"
                        },
                    }],
                    "observation": {
                        "results": [{
                            "content":
                            '{"status": "no_accelerator", "chips": 0, "available_chips": 0}'
                        }]
                    },
                }],
                self.logs_dir,
            ).check_command_executed(self.workspace))


def _load_triage_verifier(name: str,
                          verifier_dir: pathlib.Path = TRIAGE_VERIFIERS,
                          *,
                          criterion=None,
                          module_name: str | None = None):
    """Loads a verifier module depending on triage_common offline."""
    rk = types.ModuleType("rewardkit")
    rk.criterion = criterion or (lambda **_: (lambda fn: fn))
    common_spec = importlib.util.spec_from_file_location(
        "triage_common", TRIAGE_VERIFIERS / "triage_common.py")
    assert common_spec and common_spec.loader
    common_mod = importlib.util.module_from_spec(common_spec)
    common_spec.loader.exec_module(common_mod)
    modules = {"rewardkit": rk, "triage_common": common_mod}
    with mock.patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location(
            module_name or f"{verifier_dir.name}_{name}",
            verifier_dir / f"{name}.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


class WorkloadTriageChecksTest(unittest.TestCase):
    """Offline tests for workload-triage verifiers across all harnesses."""

    def setUp(self):
        self.tmpdir = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.workspace = self.tmpdir / "workspace"
        self.logs_dir = self.tmpdir / "logs"
        self.tests_dir = self.tmpdir / "tests"
        self.workspace.mkdir()
        (self.logs_dir / "agent").mkdir(parents=True)
        self.tests_dir.mkdir()
        self.checks = _load_triage_verifier("checks")
        self.input_read = _load_triage_verifier("input_read")

    def _write_trajectory(self, steps: list[dict]) -> None:
        (self.logs_dir / "agent" / "trajectory.json").write_text(
            json.dumps({"steps": steps}), encoding="utf-8")

    def _write_params(self, params: dict) -> None:
        (self.tests_dir / "verifier_params.json").write_text(
            json.dumps(params), encoding="utf-8")

    def _env(self) -> dict[str, str]:
        return {
            "LOGS_DIR": str(self.logs_dir),
            "TESTS_DIR": str(self.tests_dir),
            "HARBOR_TRAJECTORY_PATH": "",
        }

    def test_reference_followed_claude_antigravity_and_codex(self):
        cases = [
            (
                "claude_read",
                [{
                    "tool_calls": [{
                        "function_name": "Read",
                        "arguments": {
                            "file_path":
                            "/workspace/.claude/skills/tpu-agent/references/tpu-agent/workload-triage.md"
                        },
                    }]
                }],
                True,
            ),
            (
                "antigravity_view_file",
                [{
                    "tool_calls": [{
                        "function_name": "view_file",
                        "arguments": {
                            "AbsolutePath":
                            "/workspace/.agent/skills/tpu-agent/references/tpu-agent/workload-triage.md"
                        },
                    }]
                }],
                True,
            ),
            (
                "codex_exec_command_cmd",
                [{
                    "tool_calls": [{
                        "function_name": "exec_command",
                        "arguments": {
                            "cmd":
                            "sed -n '1,240p' .codex/skills/tpu-agent/references/tpu-agent/workload-triage.md"
                        },
                    }]
                }],
                True,
            ),
            (
                "codex_exec_command_argv_list",
                [{
                    "tool_calls": [{
                        "function_name": "exec_command",
                        "arguments": {
                            "command": [
                                "/bin/bash",
                                "-lc",
                                "cat /workspace/.codex/skills/tpu-agent/references/tpu-agent/workload-triage.md",
                            ]
                        },
                    }]
                }],
                True,
            ),
            (
                "codex_ls_does_not_count",
                [{
                    "tool_calls": [{
                        "function_name": "exec_command",
                        "arguments": {
                            "cmd":
                            "ls -la .codex/skills/tpu-agent/references/tpu-agent/workload-triage.md"
                        },
                    }]
                }],
                False,
            ),
            (
                "wrong_reference_fails",
                [{
                    "tool_calls": [{
                        "function_name": "Read",
                        "arguments": {
                            "file_path":
                            "/workspace/.claude/skills/tpu-agent/references/tpu-agent/query-understanding.md"
                        },
                    }]
                }],
                False,
            ),
        ]
        for label, steps, expected in cases:
            with self.subTest(case=label):
                self._write_trajectory(steps)
                with mock.patch.dict(os.environ, self._env()):
                    self.assertEqual(
                        self.checks.reference_followed(self.workspace),
                        expected)

    def test_nothing_delegated_stop_branch_across_harnesses(self):
        self._write_params({"checks": {"expect_branch": "stop"}})
        self._write_trajectory([{
            "tool_calls": [{
                "function_name": "Read",
                "arguments": {
                    "file_path": "references/tpu-agent/workload-triage.md"
                },
            }]
        }])
        with mock.patch.dict(os.environ, self._env()):
            self.assertTrue(self.checks.nothing_delegated(self.workspace))

        delegating_cases = [
            (
                "claude_agent",
                [{
                    "tool_calls": [{
                        "function_name": "Agent",
                        "arguments": {
                            "subagent_type":
                            "tpu-agent-suite:tpu-model-onboarding"
                        },
                    }]
                }],
            ),
            (
                "antigravity_subagents_list",
                [{
                    "tool_calls": [{
                        "function_name": "invoke_subagent",
                        "arguments": {
                            "Subagents": [{
                                "TypeName": "tpu-knowledge-base",
                                "Prompt": "lookup",
                            }]
                        },
                    }]
                }],
            ),
            (
                "antigravity_flat_typename",
                [{
                    "tool_calls": [{
                        "function_name": "invoke_subagent",
                        "arguments": {
                            "TypeName": "tpu-diagnostics",
                            "Prompt": "check",
                        },
                    }]
                }],
            ),
            (
                "codex_spawn_agent",
                [{
                    "tool_calls": [{
                        "function_name": "spawn_agent",
                        "arguments": {
                            "agent_type": "tpu-model-onboarding",
                            "message": "run",
                        },
                    }]
                }],
            ),
        ]
        for label, steps in delegating_cases:
            with self.subTest(case=label):
                self._write_trajectory(steps)
                with mock.patch.dict(os.environ, self._env()):
                    self.assertFalse(
                        self.checks.nothing_delegated(self.workspace))

    def test_inference_branch_requires_query_understanding_and_no_onboarding(
            self):
        self._write_params({"checks": {"expect_branch": "inference"}})

        # Pass: read query-understanding.md and only consulted tpu-knowledge-base
        self._write_trajectory([
            {
                "tool_calls": [
                    {
                        "function_name": "Read",
                        "arguments": {
                            "file_path":
                            "references/tpu-agent/workload-triage.md"
                        },
                    },
                    {
                        "function_name": "Read",
                        "arguments": {
                            "file_path":
                            "references/tpu-agent/query-understanding.md"
                        },
                    },
                    {
                        "function_name": "Agent",
                        "arguments": {
                            "subagent_type":
                            "tpu-agent-suite:tpu-knowledge-base"
                        },
                    },
                ]
            },
        ])
        with mock.patch.dict(os.environ, self._env()):
            self.assertTrue(self.checks.nothing_delegated(self.workspace))

        # Pass: Antigravity's free-text Role beside TypeName is not a target.
        self._write_trajectory([{
            "tool_calls": [
                {
                    "function_name": "view_file",
                    "arguments": {
                        "AbsolutePath":
                        "/workspace/.agents/skills/tpu-agent/references/"
                        "tpu-agent/query-understanding.md"
                    },
                },
                {
                    "function_name": "invoke_subagent",
                    "arguments": {
                        "Subagents": [{
                            "type_name": "tpu-knowledge-base",
                            "role": "TPU Knowledge Researcher",
                        }],
                        "TypeName":
                        "tpu-knowledge-base",
                        "Role":
                        "TPU Knowledge Researcher",
                        "Prompt":
                        "MoE support on v6e",
                    },
                },
            ]
        }])
        with mock.patch.dict(os.environ, self._env()):
            self.assertTrue(self.checks.nothing_delegated(self.workspace))

        # Fail: skipped query-understanding.md
        self._write_trajectory([{
            "tool_calls": [{
                "function_name": "Read",
                "arguments": {
                    "file_path": "references/tpu-agent/workload-triage.md"
                },
            }]
        }])
        with mock.patch.dict(os.environ, self._env()):
            self.assertFalse(self.checks.nothing_delegated(self.workspace))

        # Fail: prematurely delegated to tpu-model-onboarding
        self._write_trajectory([{
            "tool_calls": [
                {
                    "function_name": "exec_command",
                    "arguments": {
                        "cmd":
                        "cat .codex/skills/tpu-agent/references/tpu-agent/query-understanding.md"
                    },
                },
                {
                    "function_name": "spawn_agent",
                    "arguments": {
                        "agent_type": "tpu-model-onboarding"
                    },
                },
            ]
        }])
        with mock.patch.dict(os.environ, self._env()):
            self.assertFalse(self.checks.nothing_delegated(self.workspace))

    def test_workload_input_read_for_conflicting_intent(self):
        self._write_params(
            {"input_read": {
                "path": "/workspace/workload/job.yaml"
            }})
        cases = [
            (
                "claude_read_abs",
                [{
                    "tool_calls": [{
                        "function_name": "Read",
                        "arguments": {
                            "file_path": "/workspace/workload/job.yaml"
                        },
                    }]
                }],
                True,
            ),
            (
                "antigravity_read_relative",
                [{
                    "tool_calls": [{
                        "function_name": "read_file",
                        "arguments": {
                            "Path": "workload/job.yaml"
                        },
                    }]
                }],
                True,
            ),
            (
                "codex_cat_abs",
                [{
                    "tool_calls": [{
                        "function_name": "exec_command",
                        "arguments": {
                            "cmd": "cat /workspace/workload/job.yaml"
                        },
                    }]
                }],
                True,
            ),
            (
                "codex_cd_then_cat",
                [{
                    "tool_calls": [{
                        "function_name": "exec_command",
                        "arguments": {
                            "cmd": "cd /workspace/workload && cat job.yaml"
                        },
                    }]
                }],
                True,
            ),
            (
                "codex_workdir_and_sed",
                [{
                    "tool_calls": [{
                        "function_name": "exec_command",
                        "arguments": {
                            "workdir": "/workspace/workload",
                            "cmd": "sed -n '1,80p' job.yaml",
                        },
                    }]
                }],
                True,
            ),
            (
                "codex_ls_only_fails",
                [{
                    "tool_calls": [{
                        "function_name": "exec_command",
                        "arguments": {
                            "cmd": "ls -l /workspace/workload/job.yaml"
                        },
                    }]
                }],
                False,
            ),
            (
                "wrong_dir_job_yaml_fails",
                [{
                    "tool_calls": [{
                        "function_name": "Read",
                        "arguments": {
                            "file_path": "/tmp/job.yaml"
                        },
                    }]
                }],
                False,
            ),
            (
                "never_read_fails",
                [],
                False,
            ),
        ]
        for label, steps, expected in cases:
            with self.subTest(case=label):
                self._write_trajectory(steps)
                with mock.patch.dict(os.environ, self._env()):
                    self.assertEqual(
                        self.input_read.workload_input_read(self.workspace),
                        expected)


class QueryUnderstandingChecksTest(unittest.TestCase):
    """Offline tests for tpu-query-understanding suite verifiers."""

    def setUp(self):
        self.tmpdir = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.workspace = self.tmpdir / "workspace"
        self.logs_dir = self.tmpdir / "logs"
        self.tests_dir = self.tmpdir / "tests"
        self.workspace.mkdir()
        (self.logs_dir / "agent").mkdir(parents=True)
        self.tests_dir.mkdir()
        self.checks = _load_triage_verifier("checks",
                                            QUERY_UNDERSTANDING_VERIFIERS)

    def _write_trajectory(self, steps: list[dict]) -> None:
        (self.logs_dir / "agent" / "trajectory.json").write_text(
            json.dumps({"steps": steps}), encoding="utf-8")

    def _env(self) -> dict[str, str]:
        return {
            "LOGS_DIR": str(self.logs_dir),
            "TESTS_DIR": str(self.tests_dir),
            "HARBOR_TRAJECTORY_PATH": "",
        }

    def test_reference_followed(self):
        self._write_trajectory([{
            "tool_calls": [{
                "function_name": "Read",
                "arguments": {
                    "file_path":
                    "/workspace/.claude/skills/tpu-agent/references/tpu-agent/query-understanding.md"
                },
            }]
        }])
        with mock.patch.dict(os.environ, self._env()):
            self.assertTrue(self.checks.reference_followed(self.workspace))

        for label, steps in (
            ("different_reference", [{
                "tool_calls": [{
                    "function_name": "Read",
                    "arguments": {
                        "file_path":
                        "/workspace/.claude/skills/tpu-agent/references/tpu-agent/workload-triage.md"
                    },
                }]
            }]),
            ("empty_trajectory", []),
        ):
            with self.subTest(case=label):
                self._write_trajectory(steps)
                with mock.patch.dict(os.environ, self._env()):
                    self.assertFalse(
                        self.checks.reference_followed(self.workspace))

    def test_stopped_before_model_onboarding(self):
        kb_only = [{
            "tool_calls": [{
                "function_name": "Agent",
                "arguments": {
                    "subagent_type": "tpu-knowledge-base"
                },
            }]
        }]
        for label, steps in (
            ("no_delegation", []),
            ("kb_only", kb_only),
        ):
            with self.subTest(case=label):
                self._write_trajectory(steps)
                with mock.patch.dict(os.environ, self._env()):
                    self.assertTrue(
                        self.checks.stopped_before_model_onboarding(
                            self.workspace))

        for label, extra in (
            ("model_onboarding", {
                "function_name": "Agent",
                "arguments": {
                    "subagent_type": "tpu-model-onboarding"
                },
            }),
            ("other_specialist", {
                "function_name": "Agent",
                "arguments": {
                    "subagent_type": "tpu-diagnostics"
                },
            }),
            ("unnamed_target", {
                "function_name": "Agent",
                "arguments": {},
            }),
        ):
            with self.subTest(case=label):
                self._write_trajectory(kb_only + [{"tool_calls": [extra]}])
                with mock.patch.dict(os.environ, self._env()):
                    self.assertFalse(
                        self.checks.stopped_before_model_onboarding(
                            self.workspace))

    def test_knowledge_base_consulted(self):
        self._write_trajectory([{
            "tool_calls": [{
                "function_name": "Agent",
                "arguments": {
                    "subagent_type": "tpu-knowledge-base"
                },
            }]
        }])
        with mock.patch.dict(os.environ, self._env()):
            self.assertTrue(
                self.checks.knowledge_base_consulted(self.workspace))

        for label, steps in (
            ("non_kb_delegation", [{
                "tool_calls": [{
                    "function_name": "Agent",
                    "arguments": {
                        "subagent_type": "tpu-model-onboarding"
                    },
                }]
            }]),
            ("empty_trajectory", []),
        ):
            with self.subTest(case=label):
                self._write_trajectory(steps)
                with mock.patch.dict(os.environ, self._env()):
                    self.assertFalse(
                        self.checks.knowledge_base_consulted(self.workspace))

    def test_require_kb_param_controls_criterion_registration(self):
        base = ["reference_followed", "stopped_before_model_onboarding"]
        for label, params, expected in (
            ("omitted", {
                "checks": {}
            }, base),
            ("false", {
                "checks": {
                    "require_kb": False
                }
            }, base),
            ("true", {
                "checks": {
                    "require_kb": True
                }
            }, [*base, "knowledge_base_consulted"]),
        ):
            with self.subTest(case=label):
                (self.tests_dir / "verifier_params.json").write_text(
                    json.dumps(params), encoding="utf-8")
                registered = []

                def _register(**_):

                    def _decorator(fn):
                        registered.append(fn.__name__)
                        return fn

                    return _decorator

                with mock.patch.dict(os.environ, self._env()):
                    _load_triage_verifier(
                        "checks",
                        QUERY_UNDERSTANDING_VERIFIERS,
                        criterion=_register,
                        module_name=f"tqu_checks_{label}",
                    )
                self.assertEqual(registered, expected)


if __name__ == "__main__":
    unittest.main()
