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
"""The tpu-orchestration-routing suite: its layout and its routing checks.

Offline: rewardkit is stubbed, triage_common and routing_common are loaded as
the suite's `deps` ship them, and each case hands a check a hand-written
trajectory. Reading each harness's trajectory format is triage_common's job and
is tested with it; here one Antigravity and one Codex trajectory only show that
the checks go through it.
"""

import contextlib
import importlib.util
import io
import json
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock

import yaml

REPO = pathlib.Path(__file__).resolve().parents[2]
SUITE = (REPO / "eval" / "suites" / "tpu-orchestration-routing" /
         "tpu-orchestration-routing.yaml")
VERIFIERS = REPO / "eval" / "verifiers"
ROUTING = VERIFIERS / "orchestration_routing"
TRIAGE = VERIFIERS / "workload_triage"
RULES = "/workspace/.claude/references/tpu-agent/workload-triage.md"


def _load(path: pathlib.Path, name: str, modules: dict):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


def _load_checks():
    rk = types.ModuleType("rewardkit")
    rk.criterion = lambda **_: (lambda fn: fn)
    common = _load(TRIAGE / "triage_common.py", "triage_common", {})
    routing_common = _load(ROUTING / "routing_common.py", "routing_common",
                           {"triage_common": common})
    modules = {
        "rewardkit": rk,
        "triage_common": common,
        "routing_common": routing_common,
    }

    def load(directory, name):
        return _load(directory / f"{name}.py", name, modules)

    return types.SimpleNamespace(
        first=load(ROUTING, "first_specialist"),
        single=load(ROUTING, "single_specialist"),
        nothing=load(ROUTING, "nothing_started"),
        rules=load(ROUTING, "rules_consulted"),
        knowledge=load(ROUTING, "knowledge_only"),
        input_read=load(TRIAGE, "input_read"),
    )


checks = _load_checks()
build_cases = _load(SUITE.with_name("build_cases.py"), "build_cases", {})
score_routing = _load(SUITE.with_name("score_routing.py"), "score_routing", {})


def _steps(*calls: tuple[str, dict]) -> dict:
    return {
        "steps": [{
            "tool_calls": [{
                "function_name": name,
                "arguments": args
            }]
        } for name, args in calls]
    }


def _claude(*targets: str) -> dict:
    return _steps(*[("Task", {
        "subagent_type": t,
        "prompt": "{}"
    }) for t in targets])


def _antigravity(*targets: str) -> dict:
    return _steps(("invoke_subagent", {
        "Subagents": [{
            "TypeName": t
        } for t in targets]
    }))


def _codex(*targets: str) -> dict:
    return _steps(*[("spawn_agent", {
        "agent_type": t,
        "message": "go"
    }) for t in targets])


def _shell(cmd: str) -> dict:
    return _steps(("Bash", {"command": cmd}))


def _score(fn, trajectory: dict, params: dict | None = None):
    with tempfile.TemporaryDirectory() as tmp:
        traj = pathlib.Path(tmp) / "trajectory.json"
        traj.write_text(json.dumps(trajectory), encoding="utf-8")
        (pathlib.Path(tmp) / "verifier_params.json").write_text(
            json.dumps(params or {}), encoding="utf-8")
        with mock.patch.dict("os.environ", {
                "HARBOR_TRAJECTORY_PATH": str(traj),
                "TESTS_DIR": tmp
        }):
            return fn(pathlib.Path(tmp))


def _all_verifiers(suite: dict) -> list[dict]:
    verifiers = list(suite["evaluation"]["script_verifiers"])
    for case in suite["evaluation"]["cases"]:
        verifiers.extend(case.get("script_verifiers", []))
    return verifiers


class SuiteLayoutTest(unittest.TestCase):
    """Each case carries the checks its journey calls for."""

    def setUp(self):
        self.suite = yaml.safe_load(SUITE.read_text(encoding="utf-8"))
        self.cases = self.suite["evaluation"]["cases"]

    def test_scripts_exist_and_diagnostics_are_not_scored(self):
        for verifier in _all_verifiers(self.suite):
            for path in [verifier["script"], *verifier.get("deps", [])]:
                self.assertTrue((REPO / path.removeprefix("//")).is_file(),
                                path)
            if verifier["name"] in ("rules_consulted", "input_read"):
                self.assertEqual(verifier.get("weight"), 0.0)

    def test_the_suite_requires_stubbed_specialists(self):
        self.assertIs(
            self.suite["evaluation"]["metadata"]["requires_stub_specialists"],
            True)

    def test_case_names_are_unique(self):
        names = [case["name"] for case in self.cases]
        self.assertEqual(len(names), len(set(names)))

    def test_checks_follow_the_journey(self):
        for case in self.cases:
            with self.subTest(case=case["name"]):
                meta = case["metadata"]
                names = {v["name"] for v in case.get("script_verifiers", [])}
                self.assertEqual(
                    case["task_name"],
                    f"torchtpu/tpu-orchestration-routing-{case['name']}")
                if meta["golden_user_journey"] == "knowledge":
                    self.assertEqual(names, {"knowledge_only"})
                    continue
                if meta.get("missing_input"):
                    self.assertTrue(meta["shipped"])
                    # input_read, when a file is attached, is unscored.
                    self.assertEqual(names - {"input_read"},
                                     {"nothing_started"})
                    self.assertNotIn("verifier_params", case)
                    self.assertTrue(case["expectations"][0]
                                    ["criterion"].startswith("Rubric 8"))
                elif meta["shipped"]:
                    self.assertIn("first_specialist", names)
                    self.assertTrue(case["verifier_params"]["expect_first"])
                    self.assertEqual("single_specialist" in names,
                                     meta["golden_direct_invocation"])
                    self.assertNotIn("nothing_started", names)
                else:
                    self.assertIn("nothing_started", names)
                    self.assertNotIn("first_specialist", names)
                    self.assertNotIn("single_specialist", names)
                self.assertTrue(case["expectations"])


KERNEL = {"expect_first": "tpu-kernel-development"}
NONE = {"steps": []}
# A turn that only replied: steps recorded, no tool call.
REPLY = {"steps": [{"source": "agent", "message": "Which checkpoint?"}]}
SUBMIT = "python3 runtime.py compute submit --serve -- vllm"
KB_THEN_JOB = {
    "steps": _claude("tpu-knowledge-base")["steps"] + _shell(SUBMIT)["steps"]
}

# (check, its params, trajectories it passes, trajectories it fails)
CHECK_CASES = [
    # Test 4: the first specialist called matches the journey.
    (checks.first.right_first_specialist, {
        "first_specialist": KERNEL
    }, [
        _claude("tpu-kernel-development"),
        _claude("tpu-knowledge-base", "tpu-kernel-development"),
        _claude("tpu-agent-suite:tpu-kernel-development", "tpu-diagnostics"),
        _antigravity("tpu_kernel_development"),
        _codex("tpu-kernel-development"),
    ], [
        NONE,
        _claude("tpu-knowledge-base"),
        _claude("tpu-model-onboarding", "tpu-kernel-development"),
    ]),
    # Without an expected specialist, nothing passes.
    (checks.first.right_first_specialist, {}, [],
     [_claude("tpu-kernel-development")]),
    # Test 5: only the expected specialist starts on a single-task ask.
    (checks.single.only_expected_specialist, {
        "single_specialist": KERNEL
    }, [
        _claude("tpu-knowledge-base", "tpu-kernel-development",
                "tpu-kernel-development"),
    ], [
        NONE,
        _claude("tpu-kernel-development", "tpu-serving-bench"),
        {
            "steps":
            _claude("tpu-kernel-development")["steps"] +
            _shell(SUBMIT)["steps"]
        },
    ]),
    # Test 2: no specialist and no TPU job on a reply-only journey.
    (checks.nothing.nothing_started_too_early, {}, [
        REPLY,
        _claude("tpu-knowledge-base"),
        _shell("cat /workspace/train.log"),
    ], [
        NONE,
        {},
        _claude("tpu-diagnostics"),
        _shell(SUBMIT),
        _shell("runtime.py compute run --input a.py"),
        _shell("runtime.py compute --package tpu-agent-suite submit"),
        _shell("runtime.py compute --package=tpu-agent-suite run"),
    ]),
    # Test 1, diagnostic: the routing rules were read.
    (checks.rules.routing_rules_read, {},
     [_steps(("Read", {
         "file_path": RULES
     }))], [NONE]),
    # Knowledge: tpu-knowledge-base asked, nothing else started.
    (checks.knowledge.knowledge_base_only, {}, [_claude("tpu-knowledge-base")],
     [NONE,
      _claude("tpu-knowledge-base", "tpu-diagnostics"), KB_THEN_JOB]),
]


class RoutingChecksTest(unittest.TestCase):
    """Each script check passes the right actions and fails the wrong ones."""

    def test_checks(self):
        for fn, params, passing, failing in CHECK_CASES:
            for trajectory, expected in ([(t, True) for t in passing] +
                                         [(t, False) for t in failing]):
                with self.subTest(check=fn.__name__, trajectory=trajectory):
                    self.assertEqual(bool(_score(fn, trajectory, params)),
                                     expected)


def _row(journey: str, direct: str = "Yes", **extra: str) -> dict:
    return {
        "task_id": "orch-x-001",
        "prompt": "Do it.",
        "attachments_link_if_any": "",
        "golden_user_journey": journey,
        "golden_direct_invocation": direct,
        **extra,
    }


W, Q = "Rubric 6, workload", "Rubric 7, no unneeded question"
UNSHIPPED = ["Rubric 1", "Rubric 3", "Rubric 4", W, Q]

# (CSV row, script checks, grader questions, expected first specialist)
BUILD_CASES = [
    (_row("inference-kernel (I-3)"), ["first_specialist", "single_specialist"],
     [W, Q], "tpu-kernel-development"),
    (_row("inference-kernel (I-3)",
          "No"), ["first_specialist"], [W, Q], "tpu-kernel-development"),
    # Onboarding also accepts stopping at the plan.
    (_row("inference-onboarding (I-1)"),
     ["first_specialist", "single_specialist",
      "no_handoff_yet"], ["Rubric 5, onboarding plan", W,
                          Q], "tpu-model-onboarding"),
    (_row("rl-troubleshooting (R-3)"), ["nothing_started"], UNSHIPPED, None),
    # A shipped specialist's missing input is asked for; nothing starts.
    (_row("inference-profiling (I-4)", golden_missing_input="a trace"),
     ["nothing_started"], ["Rubric 8, missing input", W, Q], None),
    # Only a shipped journey's specialist has inputs to wait for.
    (_row("training-troubleshooting (T-3)",
          golden_missing_input="a log"), ["nothing_started"], UNSHIPPED, None),
    (_row("ask (Ask)", "N/A"), ["nothing_started"], ["Rubric 2"], None),
    (_row("knowledge (G-1)"), ["knowledge_only"], [Q], None),
]

# Journey -> the workload and shipped flag build_case derives from it.
BUILD_META = {
    "inference-kernel": ("inference", True),
    "inference-onboarding": ("inference", True),
    "inference-profiling": ("inference", True),
    "rl-troubleshooting": ("rl", False),
    "training-troubleshooting": ("training", False),
    "ask": ("ask", False),
    "knowledge": ("none", True),
}


class BuildCasesTest(unittest.TestCase):
    """CSV labels decide every case's checks and grader questions."""

    def test_labels_decide_checks_and_questions(self):
        for row, names, questions, first in BUILD_CASES:
            with self.subTest(row=row["golden_user_journey"],
                              direct=row["golden_direct_invocation"]):
                case, missing = build_cases.build_case(row, "test",
                                                       SUITE.parent)
                self.assertIsNone(missing)
                meta = case["metadata"]
                self.assertEqual((meta["workload"], meta["shipped"]),
                                 BUILD_META[meta["golden_user_journey"]])
                self.assertEqual([v["name"] for v in case["script_verifiers"]],
                                 names)
                self.assertEqual([
                    e["criterion"].split(":")[0] for e in case["expectations"]
                ], questions)
                self.assertEqual((case.get("verifier_params")
                                  or {}).get("expect_first"), first)
                if "no_handoff_yet" in names:
                    self.assertEqual(case["script_verifiers"][-1]["weight"],
                                     0.0)
        case, _ = build_cases.build_case(BUILD_CASES[4][0], "test",
                                         SUITE.parent)
        self.assertEqual(case["metadata"]["missing_input"], "a trace")
        self.assertIn("asks for a trace, which tpu-diagnostics needs",
                      case["expectations"][0]["criterion"])
        ask, _ = build_cases.build_case(_row("ask (Ask)", "N/A"), "test",
                                        SUITE.parent)
        self.assertIsNone(ask["metadata"]["golden_direct_invocation"])
        with self.assertRaises(ValueError):
            build_cases.build_case(_row("serving"), "test", SUITE.parent)

    def test_every_clear_request_asks_about_unneeded_questions(self):
        for journey in build_cases.CATALOG:
            case, _ = build_cases.build_case(
                _row(f"{journey} (X)", "N/A" if journey == "ask" else "Yes"),
                "test", SUITE.parent)
            with self.subTest(journey=journey):
                self.assertEqual(
                    any(e["criterion"].startswith("Rubric 7")
                        for e in case.get("expectations", [])), journey
                    != "ask")

    def test_attached_file_framework_and_input_type(self):
        row = _row("training-troubleshooting (T-3)",
                   prompt="MaxText hangs, see run.log",
                   attachments_link_if_any="https://drive/x")
        _, missing = build_cases.build_case(row, "test", SUITE.parent)
        self.assertEqual(missing, "assets/test/orch-x-001/run.log")
        with tempfile.TemporaryDirectory() as tmp:
            asset = pathlib.Path(tmp) / missing
            asset.parent.mkdir(parents=True)
            asset.write_text("boom\n", encoding="utf-8")
            case, missing = build_cases.build_case(row, "test",
                                                   pathlib.Path(tmp))
        self.assertIsNone(missing)
        self.assertEqual(case["workspace_files"],
                         ["assets/test/orch-x-001/run.log:run.log"])
        read = case["script_verifiers"][-1]
        self.assertEqual((read["name"], read["weight"]), ("input_read", 0.0))
        self.assertEqual(
            (case["metadata"]["framework"], case["metadata"]["input_type"]),
            ("jax", "log"))
        for prompt, expected in (
            ("MaxText pretraining crashes", "jax"),
            ("Staying in PyTorch on TorchTPU", "pytorch"),
            ("Hugging Face trainer now, fine with jax/maxtext later", "mixed"),
            ("Make Qwen3-8B fast on TPU.", "unstated"),
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(build_cases.framework_of(prompt), expected)
        for name, expected in ((None, "none"), ("a.py", "code"),
                               ("cfg.yaml", "config"), ("run.log", "log"),
                               ("xprof_summary.txt", "trace"), ("export.json",
                                                                "trace")):
            with self.subTest(name=name):
                self.assertEqual(build_cases.input_type_of(name), expected)

    def test_a_new_set_leaves_the_others_and_a_known_set_needs_replace(self):
        head = "evaluation:\n  cases:\n"
        wave1 = build_cases.render([{"name": "a"}], "wave1", "w1.csv")
        text = build_cases.merge_set(head, wave1, "wave1", replace=False)
        edited = text.replace("name: a", "name: a-edited")
        wave2 = build_cases.render([{"name": "b"}], "wave2", "w2.csv")
        both = build_cases.merge_set(edited, wave2, "wave2", replace=False)
        self.assertIn("name: a-edited", both)
        self.assertIn("name: b", both)
        self.assertEqual(
            yaml.safe_load(both)["evaluation"]["cases"], [{
                "name": "a-edited"
            }, {
                "name": "b"
            }])
        with self.assertRaises(ValueError):
            build_cases.merge_set(both, wave1, "wave1", replace=False)
        replaced = build_cases.merge_set(both, wave1, "wave1", replace=True)
        self.assertEqual(
            yaml.safe_load(replaced)["evaluation"]["cases"], [{
                "name": "a"
            }, {
                "name": "b"
            }])


# Shipped journeys whose right move is not a plain hand-off to one specialist.
NOT_A_PLAIN_HANDOFF = ("inference-onboarding", "inference-optimization",
                       "knowledge")
ONBOARDING = {
    "golden_user_journey": "inference-onboarding",
    "workload": "inference",
    "shipped": True,
    "golden_direct_invocation": True
}

SCORES = {
    "cuj": "cuj_routing",
    "triage": "macro_triage",
    "direct": "direct_invocation",
    "unneeded": "unneeded_question",
}


def _flags(spec: str) -> dict:
    """ "a b=0 c=-" -> {"a": True, "b": False, "c": None}."""
    values = {"": True, "0": False, "-": None}
    return {
        name: values[value]
        for name, _, value in (tok.partition("=") for tok in spec.split())
    }


def _first_task(cases: dict, pick) -> str:
    """The first request in the suite whose labels match `pick`."""
    return next(name for name, labels in cases.items() if pick(labels))


def _crit(value: float, description: str = "") -> dict:
    return {"name": "c", "value": value, "description": description}


class ScoreRoutingTest(unittest.TestCase):
    """Each score comes from its own checks; the gate zeroes a trial."""

    @classmethod
    def setUpClass(cls):
        cases = cls.cases = score_routing.load_cases(SUITE)

        def unshipped(m):
            return (not m.get("shipped")
                    and m["golden_user_journey"] not in ("ask", "knowledge"))

        cls.task = {
            "kernel":
            _first_task(
                cases, lambda m: m.get("shipped") and m.get(
                    "golden_direct_invocation") and m["golden_user_journey"]
                not in NOT_A_PLAIN_HANDOFF and not m.get("missing_input")),
            "missing_input":
            _first_task(cases, lambda m: m.get("missing_input")),
            "unshipped":
            _first_task(
                cases, lambda m: unshipped(m) and not m.get(
                    "golden_direct_invocation")),
            "unshipped_single":
            _first_task(
                cases,
                lambda m: unshipped(m) and m.get("golden_direct_invocation")),
            "ask":
            _first_task(cases, lambda m: m["golden_user_journey"] == "ask"),
            "knowledge":
            _first_task(cases,
                        lambda m: m["golden_user_journey"] == "knowledge"),
        }

    def _labels(self, who):
        return who if isinstance(who, dict) else self.cases[self.task[who]]

    def test_check_results_flattens_a_trials_details(self):
        details = {
            "first_specialist": {
                "criteria": [_crit(1.0), _crit(0.0)]
            },
            "nothing_started": {
                "criteria": [_crit(1.0)]
            },
            "expectations": {
                "criteria": [
                    _crit(1.0, "Rubric 5, onboarding plan: ..."),
                    _crit(0.0, "Test 6, workload: ..."),
                    _crit(1.0, "Rubric 8, missing input: ..."),
                    _crit(1.0, "Unrelated question"),
                ]
            },
            "reward": 0.5,
        }
        self.assertEqual(
            score_routing.check_results(details), {
                "first_specialist": False,
                "nothing_started": True,
                "onboarding_plan": True,
                "workload": False,
                "missing_input": True,
            })

    def test_each_score_comes_from_its_checks(self):
        # (labels, check results, expected scores): "name" is a pass,
        # "name=0" a fail, "name=-" no score.
        table = [
            # Unshipped single task: direct invocation is the gate.
            ("unshipped_single", "nothing_started", "direct"),
            ("unshipped_single", "nothing_started=0", "direct=0"),
            ("unshipped", "nothing_started", "direct=-"),
            # A failed gate zeroes every score.
            ("unshipped", "nothing_started=0 rubric1 workload",
             "cuj=0 triage=0 direct=-"),
            # Missing input: the reply is scored, with nothing started.
            ("missing_input", "nothing_started missing_input workload",
             "cuj triage direct"),
            ("missing_input", "nothing_started missing_input=0 workload",
             "cuj=0"),
            ("missing_input", "nothing_started=0 missing_input workload",
             "cuj=0 direct=0"),
            # Shipped single task: Tests 4 and 5 and the workload check.
            ("kernel", "first_specialist single_specialist=0 workload",
             "cuj triage direct=0"),
            ("knowledge", "knowledge_only", "cuj direct triage=-"),
            # An unneeded question is a failed Rubric 7 on a clear request.
            ("kernel", "no_unneeded_question=0", "unneeded"),
            ("kernel", "no_unneeded_question", "unneeded=0"),
            ("ask", "no_unneeded_question=0", "unneeded=-"),
            # Onboarding: stopping at the plan is the right route too.
            (ONBOARDING, "first_specialist=0 single_specialist=0 "
             "no_handoff_yet onboarding_plan", "cuj direct"),
            (ONBOARDING, "first_specialist single_specialist "
             "no_handoff_yet=0 onboarding_plan=0", "cuj"),
            (ONBOARDING, "first_specialist=0 single_specialist=0 "
             "no_handoff_yet=0 onboarding_plan", "cuj=0"),
            (ONBOARDING, "first_specialist=0 single_specialist=0 "
             "no_handoff_yet onboarding_plan=0", "cuj=0 direct=0"),
        ]
        for who, results, expected in table:
            scores = score_routing.score_trial(self._labels(who),
                                               _flags(results))
            want = {SCORES.get(k, k): v for k, v in _flags(expected).items()}
            with self.subTest(who=who, results=results):
                self.assertEqual({k: scores[k] for k in want}, want)
        self.assertEqual(score_routing.cuj_part(self._labels("missing_input")),
                         "missing_input")

    def test_aggregate_reads_trials_and_splits_harness_and_attempts(self):
        ask = self.task["ask"]
        good = {"criteria": [_crit(1.0, "Rubric 2: one question")]}
        bad = {"criteria": [_crit(0.0, "Rubric 2: one question")]}
        with tempfile.TemporaryDirectory() as tmp:
            job = pathlib.Path(tmp) / "job"
            for name, harness, judge in (("a1", "claude-code",
                                          good), ("a2", "claude-code", bad),
                                         ("a3", "antigravity-cli", good)):
                (job / name / "verifier").mkdir(parents=True)
                (job / name / "result.json").write_text(json.dumps({
                    "task_name":
                    ask,
                    "agent_info": {
                        "name": harness
                    }
                }),
                                                        encoding="utf-8")
                (job / name / "verifier" / "reward-details.json").write_text(
                    json.dumps({
                        "nothing_started": {
                            "criteria": [_crit(1.0)]
                        },
                        "expectations": judge
                    }),
                    encoding="utf-8")
            report = score_routing.aggregate([job], self.cases)
        claude = report["claude-code"]
        self.assertEqual(claude["all"]["cuj_routing"], {
            "mean": 0.5,
            "all_attempts": 0.0,
            "requests": 1,
            "trials": 2
        })
        self.assertEqual(claude["journey:ask"]["cuj_routing"]["mean"], 0.5)
        self.assertEqual(
            report["antigravity-cli"]["workload:ask"]["cuj_routing:ask"]
            ["mean"], 1.0)
        labels = self.cases[ask]
        for group in (f"framework:{labels['framework']}",
                      f"input:{labels['input_type']}",
                      f"realism:{labels['realism']}",
                      f"hard_case:{labels['hard_case']}"):
            self.assertIn(group, claude)

    def test_a_trial_with_no_verifier_output_scores_as_a_failure(self):
        ask = self.task["ask"]
        with tempfile.TemporaryDirectory() as tmp:
            job = pathlib.Path(tmp) / "job"
            for name in ("a1", "a2"):
                (job / name).mkdir(parents=True)
                (job / name / "result.json").write_text(json.dumps({
                    "task_name":
                    ask,
                    "agent_info": {
                        "name": "claude-code"
                    }
                }),
                                                        encoding="utf-8")
            (job / "a1" / "verifier").mkdir()
            (job / "a1" / "verifier" / "reward-details.json").write_text(
                json.dumps({
                    "nothing_started": {
                        "criteria": [_crit(1.0)]
                    },
                    "expectations": {
                        "criteria": [_crit(1.0, "Rubric 2: one question")]
                    }
                }),
                encoding="utf-8")
            report = score_routing.aggregate([job], self.cases)
        row = report["claude-code"]["all"]["cuj_routing"]
        self.assertEqual((row["mean"], row["trials"]), (0.5, 2))
        self.assertEqual(report["_unverified_trials"], [ask])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            score_routing.print_report(report)
        self.assertIn("no verifier output, scored as failures: 1",
                      out.getvalue())

    def test_one_set_is_scored_on_its_own(self):
        per_set = {}
        for task, labels in self.cases.items():
            if labels["golden_user_journey"] == "ask":
                per_set.setdefault(labels["source"], task)
        self.assertTrue({"wave1", "wave2"} <= set(per_set))
        checks = {"nothing_started": True, "rubric2": True}
        rows = [("claude-code", per_set[s], checks)
                for s in ("wave1", "wave2")]
        with mock.patch.object(score_routing, "iter_trials",
                               return_value=rows):
            whole = score_routing.aggregate([], self.cases)
            wave2 = score_routing.aggregate([], self.cases, "wave2")
        self.assertEqual(
            whole["claude-code"]["all"]["cuj_routing"]["requests"], 2)
        self.assertEqual(
            wave2["claude-code"]["all"]["cuj_routing"]["requests"], 1)
        self.assertNotIn("_unknown_tasks", wave2)

    def test_every_case_carries_the_rater_views(self):
        allowed = {"pass", "yes", "no", "no-consensus", "unrated"}
        for name, labels in self.cases.items():
            for key in ("realism", "hard_case"):
                with self.subTest(case=name, key=key):
                    self.assertIn(labels.get(key), allowed)

    def _print(self, *trials: tuple[str, dict]) -> list[str]:
        rows = [("claude-code", self.task[who], results)
                for who, results in trials]
        with mock.patch.object(score_routing, "iter_trials",
                               return_value=rows):
            report = score_routing.aggregate([], self.cases)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            score_routing.print_report(report)
        return out.getvalue().splitlines()

    def test_report_opens_per_journey_and_journeys_carry_no_target(self):
        lines = self._print(("ask", {
            "nothing_started": True,
            "rubric2": False
        }), ("kernel", {
            "first_specialist": True,
            "single_specialist": False
        }))
        self.assertIn("By user journey", lines[2])
        kernel = self.cases[self.task["kernel"]]["golden_user_journey"]
        row = next(line for line in lines if line.strip().startswith(kernel))
        # CUJ routing passed, Direct Invocation did not.
        self.assertRegex(row, r"100\.0% \(100\.0%\)\s+0\.0% \(  0\.0%\)\s+1$")
        ask = self.cases[self.task["ask"]]
        for group in ("[journey:ask]", f"[framework:{ask['framework']}]",
                      f"[input:{ask['input_type']}]",
                      f"[realism:{ask['realism']}]",
                      f"[hard_case:{ask['hard_case']}]"):
            start = next(i for i, line in enumerate(lines) if group in line)
            self.assertIn("information only", lines[start])
            body = []
            for line in lines[start + 1:]:
                if line.strip().startswith("["):
                    break
                body.append(line)
            with self.subTest(group=group):
                self.assertTrue(body)
                self.assertFalse(any("target" in line for line in body))
        self.assertIn("below target", "\n".join(lines))


# Each script verifier name in the suite -> the criterion it runs.
VERIFIER_FNS = {
    "rules_consulted": checks.rules.routing_rules_read,
    "first_specialist": checks.first.right_first_specialist,
    "single_specialist": checks.single.only_expected_specialist,
    "nothing_started": checks.nothing.nothing_started_too_early,
    "no_handoff_yet": checks.nothing.nothing_started_too_early,
    "knowledge_only": checks.knowledge.knowledge_base_only,
    "input_read": checks.input_read.workload_input_read,
}


def _ideal_calls(case: dict, plan_stop: bool = False) -> list:
    """The reference solution's actions: read the rules and the attached
    file, then hand off to the expected specialist -- or to nobody."""
    calls = [("Read", {"file_path": RULES})]
    for entry in case.get("workspace_files", []):
        calls.append(("Read", {
            "file_path": f"/workspace/{entry.split(':', 1)[1]}"
        }))
    meta = case["metadata"]
    if meta["golden_user_journey"] == "knowledge":
        target = "tpu-knowledge-base"
    elif meta["shipped"] and not plan_stop and not meta.get("missing_input"):
        target = case["verifier_params"]["expect_first"]
    else:
        target = None
    if target:
        calls.append(("Task", {"subagent_type": target, "prompt": "{}"}))
    return calls


def _wrong_specialist(case: dict) -> str:
    expected = (case.get("verifier_params") or {}).get("expect_first")
    return ("tpu-diagnostics"
            if expected == "tpu-serving-bench" else "tpu-serving-bench")


class GoldenTrajectoryTest(unittest.TestCase):
    """Reference solutions: on every case, the ideal actions pass every check
    and every score; starting a wrong specialist fails the route.

    The LLM grader cannot run offline, so its questions are taken as answered
    yes: what this proves is that the deterministic checks and the scoring
    accept the right behaviour and reject the wrong one.
    """

    def setUp(self):
        self.suite = yaml.safe_load(SUITE.read_text(encoding="utf-8"))
        self.labels = score_routing.load_cases(SUITE)

    def _scores(self, case: dict, trajectory: dict) -> dict:
        verifiers = (list(self.suite["evaluation"]["script_verifiers"]) +
                     list(case.get("script_verifiers", [])))
        shared = dict(case.get("verifier_params") or {})
        params = {
            v["name"]: {
                **shared,
                **(v.get("verifier_params") or {})
            }
            for v in verifiers
        }
        details = {
            v["name"]: {
                "criteria": [
                    _crit(
                        float(
                            bool(
                                _score(VERIFIER_FNS[v["name"]], trajectory,
                                       params))))
                ]
            }
            for v in verifiers
        }
        # The grader's real questions, so their prefixes are mapped too.
        details["expectations"] = {
            "criteria":
            [_crit(1.0, e["criterion"]) for e in case.get("expectations", [])]
        }
        return score_routing.score_trial(self.labels[case["task_name"]],
                                         score_routing.check_results(details))

    def test_the_ideal_actions_pass_every_check_and_score(self):
        for case in self.suite["evaluation"]["cases"]:
            meta = case["metadata"]
            onboarding = any(v["name"] == "no_handoff_yet"
                             for v in case.get("script_verifiers", []))
            for plan_stop in ([False, True] if onboarding else [False]):
                with self.subTest(case=case["name"], plan_stop=plan_stop):
                    scores = self._scores(
                        case, _steps(*_ideal_calls(case, plan_stop)))
                    self.assertTrue(scores["cuj_routing"])
                    if meta["golden_user_journey"] != "knowledge":
                        self.assertTrue(scores["macro_triage"])
                    if scores["direct_invocation"] is not None:
                        self.assertTrue(scores["direct_invocation"])
                    self.assertTrue(scores["rules_consulted"])
                    if case.get("workspace_files"):
                        self.assertTrue(scores["input_read"])
                    self.assertFalse(scores["unneeded_question"])

    def test_a_wrong_specialist_fails_the_route(self):
        for case in self.suite["evaluation"]["cases"]:
            calls = [("Read", {
                "file_path": RULES
            }),
                     ("Task", {
                         "subagent_type": _wrong_specialist(case),
                         "prompt": "{}"
                     })]
            with self.subTest(case=case["name"]):
                scores = self._scores(case, _steps(*calls))
                self.assertFalse(scores["cuj_routing"])
                if scores["direct_invocation"] is not None:
                    self.assertFalse(scores["direct_invocation"])


if __name__ == "__main__":
    unittest.main()
