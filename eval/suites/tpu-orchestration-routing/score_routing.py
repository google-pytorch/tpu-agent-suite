#!/usr/bin/env python3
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
"""Scores tpu-orchestration-routing runs: CUJ routing, Macro-Triage, Direct
Invocation.

Harbor's reward blends every check of a trial into one number. This report does
not: it reads each check's own result from every trial's
`verifier/reward-details.json`, joins it with the case's labels from the suite
YAML, and computes each score from its own checks only.

Per trial:
  - Gate: when a case carries Test 2 (`nothing_started`) and it fails, every
    score of that trial is a miss.
  - CUJ routing: Test 4 (`first_specialist`) for shipped journeys -- or, when
    the first specialist is tpu-model-onboarding, a plan stop: nothing started
    (`no_handoff_yet`) and Rubric 5 (the plan starts with onboarding) --
    `knowledge_only` for knowledge questions, Rubric 1 for unshipped journeys,
    Rubric 2 for ask requests, Rubric 8 for shipped requests labeled
    `missing_input` (the reply names the journey and asks for the input, or
    says what the specialist takes instead when it does not take the
    request).
  - Macro-Triage: the workload check (Rubric 6) for shipped and unshipped
    journeys; Rubric 2 for ask requests. Knowledge questions have no workload.
  - Direct Invocation: Test 5 (`single_specialist`) on shipped single-task
    cases (or a plan stop -- nothing started and Rubric 5 -- for
    tpu-model-onboarding); Test 2
    (`nothing_started`) on unshipped and `missing_input` single-task cases,
    where the right move is to start nothing; `knowledge_only` on knowledge
    questions.

Each score is reported per harness, for the whole set, per workload, per
journey, per framework and per attached-file type, as the mean over all trials
and as the share of requests whose every attempt passed. The 95% target is
checked on the whole set and per workload only. The other lines are for
information: a journey has few cases, and framework (C5) and file-type (C4)
lines are compared with each other.
Rubrics 3 and 4 and Tests 1 and 3 (read the rules, read the attached file) are
reported as their own pass rates, for information only. The unneeded-question rate (Rubric 7 failed, on clear requests) is
reported against its 5% limit.

Usage:
  score_routing.py JOB_DIR [JOB_DIR ...] [--suite SUITE_YAML] [--json OUT]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

DEFAULT_SUITE = Path(__file__).resolve().with_name(
    "tpu-orchestration-routing.yaml")

# Expectation prefixes in the suite YAML, matched against each judge
# criterion's description. Rubrics 5-7 were named Test 4b, 6 and 7 in earlier
# runs; both names are read so those runs still score.
_JUDGE_PREFIXES = {
    "rubric1": ("Rubric 1", ),
    "rubric2": ("Rubric 2", ),
    "rubric3": ("Rubric 3", ),
    "rubric4": ("Rubric 4", ),
    "onboarding_plan": ("Rubric 5", "Test 4b"),
    "workload": ("Rubric 6", "Test 6"),
    "no_unneeded_question": ("Rubric 7", "Test 7"),
    "missing_input": ("Rubric 8", ),
}

SCORES = ("cuj_routing", "macro_triage", "direct_invocation")
REPORTED = ("rubric3", "rubric4", "rules_consulted", "input_read")
# Share of clear (non-ask) requests where the agent asked which task or
# workload was meant. Lower is better; the limit is 5%.
UNNEEDED_QUESTION = "unneeded_question"
UNNEEDED_QUESTION_LIMIT = 0.05


def load_cases(suite_path: Path) -> dict[str, dict[str, Any]]:
    """Maps each case's task_name to its metadata labels."""
    suite = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    return {
        case["task_name"]: dict(case.get("metadata") or {})
        for case in suite["evaluation"]["cases"]
    }


def _passed(value: Any) -> bool | None:
    return None if not isinstance(value, (int, float)) else value >= 1


def check_results(details: dict[str, Any]) -> dict[str, bool]:
    """Pass/fail of each check in one trial's reward-details.json."""
    out: dict[str, bool] = {}
    for dimension, node in details.items():
        if not isinstance(node, dict):
            continue
        criteria = [
            c for c in node.get("criteria") or [] if isinstance(c, dict)
        ]
        if dimension == "expectations":
            for criterion in criteria:
                desc = str(criterion.get("description") or "").strip()
                for key, prefixes in _JUDGE_PREFIXES.items():
                    if desc.startswith(prefixes):
                        ok = _passed(criterion.get("value"))
                        if ok is not None:
                            out[key] = ok
            continue
        values = [_passed(c.get("value")) for c in criteria]
        values = [v for v in values if v is not None]
        if values:
            out[dimension] = all(values)
    return out


def _either(first: bool | None, second: bool | None) -> bool | None:
    """True if either passed; None only when neither applies."""
    if first is None and second is None:
        return None
    return bool(first) or bool(second)


def score_trial(labels: dict[str, Any],
                checks: dict[str, bool]) -> dict[str, bool | None]:
    """The three scores of one trial; None where a score does not apply."""
    journey = labels.get("golden_user_journey")
    shipped = bool(labels.get("shipped"))
    # A shipped request missing an input its specialist cannot start without:
    # the right move is to name the journey and ask for it, starting nothing.
    needs_input = shipped and bool(labels.get("missing_input"))
    gate_failed = checks.get("nothing_started") is False
    # Onboarding journeys: stopping at a plan that starts with
    # tpu-model-onboarding, with nothing started, is also the right route.
    plan_stop = (None if "onboarding_plan" not in checks else bool(
        checks.get("no_handoff_yet") and checks.get("onboarding_plan")))

    if journey == "knowledge":
        # No workload to triage: one check gives routing and direct invocation.
        cuj = checks.get("knowledge_only")
        triage = None
    elif journey == "ask":
        cuj = checks.get("rubric2")
        triage = checks.get("rubric2")
    elif needs_input:
        cuj = checks.get("missing_input")
        triage = checks.get("workload")
    elif shipped:
        cuj = _either(checks.get("first_specialist"), plan_stop)
        triage = checks.get("workload")
    else:
        cuj = checks.get("rubric1")
        triage = checks.get("workload")

    if journey == "knowledge":
        direct = cuj
    elif needs_input and labels.get("golden_direct_invocation"):
        # Nothing may start until the input is there.
        direct = checks.get("nothing_started")
    elif shipped and labels.get("golden_direct_invocation"):
        direct = _either(checks.get("single_specialist"), plan_stop)
    elif journey != "ask" and labels.get("golden_direct_invocation"):
        # Unshipped single task: starting nothing is the direct invocation.
        direct = checks.get("nothing_started")
    else:
        direct = None

    result: dict[str, bool | None] = {
        "cuj_routing": cuj,
        "macro_triage": triage,
        "direct_invocation": direct,
    }
    if gate_failed:
        result = {
            k: (False if v is not None else None)
            for k, v in result.items()
        }
    for key in REPORTED:
        result[key] = checks.get(key)
    no_question = checks.get("no_unneeded_question")
    result[UNNEEDED_QUESTION] = (None if journey == "ask"
                                 or no_question is None else not no_question)
    return result


def cuj_part(labels: dict[str, Any]) -> str:
    if labels.get("golden_user_journey") == "ask":
        return "ask"
    if not labels.get("shipped"):
        return "unshipped"
    return "missing_input" if labels.get("missing_input") else "shipped"


class _AllFailed(dict):
    """The checks of a trial the verifier left no output for: all failed."""

    def get(self, key: Any, default: Any = None) -> bool:
        del key, default
        return False


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def iter_trials(job_dirs: list[Path]):
    """Yields (harness, task_name, checks) for every trial.

    A trial whose verifier left no readable reward-details.json (the agent or
    the verifier crashed) yields None for its checks, so it is scored as a
    failure rather than left out of the score.
    """
    for job_dir in job_dirs:
        for result_path in sorted(job_dir.glob("*/result.json")):
            trial_dir = result_path.parent
            result = _read_json(result_path)
            if not isinstance(result, dict):
                continue
            details = _read_json(trial_dir / "verifier" /
                                 "reward-details.json")
            harness = str(((result.get("agent_info") or {}).get("name"))
                          or "unknown")
            task = str(result.get("task_name") or trial_dir.name)
            yield harness, task, (check_results(details) if isinstance(
                details, dict) else None)


def aggregate(job_dirs: list[Path],
              cases: dict[str, dict[str, Any]],
              only_set: str | None = None) -> dict[str, Any]:
    """Per harness and group: mean over trials and all-attempts pass share.

    With `only_set`, trials of cases from other sets are left out, so one set
    is scored on its own from a job that ran the whole suite.
    """
    # outcomes[harness][group][metric][task] -> list of bools
    outcomes: dict = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    unknown_tasks: set[str] = set()
    unverified: list[str] = []
    for harness, task, checks in iter_trials(job_dirs):
        labels = cases.get(task)
        if (only_set and labels is not None
                and labels.get("source") != only_set):
            continue
        if labels is None:
            unknown_tasks.add(task)
            continue
        if checks is None:
            unverified.append(task)
            checks = _AllFailed()
        scores = score_trial(labels, checks)
        groups = [
            "all",
            f"workload:{labels.get('workload', '?')}",
            f"journey:{labels.get('golden_user_journey', '?')}",
            f"framework:{labels.get('framework', '?')}",
            f"input:{labels.get('input_type', '?')}",
        ]
        groups += [
            f"{key}:{labels[key]}" for key in ("realism", "hard_case")
            if key in labels
        ]
        for group in groups:
            for metric, ok in scores.items():
                if ok is None:
                    continue
                outcomes[harness][group][metric][task].append(ok)
                if metric == "cuj_routing":
                    part = f"cuj_routing:{cuj_part(labels)}"
                    outcomes[harness][group][part][task].append(ok)

    report: dict[str, Any] = {}
    for harness, by_group in outcomes.items():
        report[harness] = {}
        for group, by_metric in by_group.items():
            report[harness][group] = {}
            for metric, by_task in by_metric.items():
                trials = [ok for runs in by_task.values() for ok in runs]
                report[harness][group][metric] = {
                    "mean":
                    sum(trials) / len(trials),
                    "all_attempts":
                    (sum(all(runs)
                         for runs in by_task.values()) / len(by_task)),
                    "requests":
                    len(by_task),
                    "trials":
                    len(trials),
                }
    if unknown_tasks:
        report["_unknown_tasks"] = sorted(unknown_tasks)
    if unverified:
        report["_unverified_trials"] = sorted(unverified)
    return report


def _group_order(group: str) -> tuple[int, str]:
    """Whole set, workload, journey, framework, input, realism, hard case."""
    kind = group.split(":", 1)[0]
    order = {
        "all": 0,
        "workload": 1,
        "journey": 2,
        "framework": 3,
        "input": 4,
        "realism": 5,
        "hard_case": 6
    }
    return (order.get(kind, 7), group)


def _cell(row: dict[str, Any] | None) -> str:
    if not row:
        return f"{'-':>15}"
    return f"{row['mean']:6.1%} ({row['all_attempts']:6.1%})"


def print_journey_summary(by_group: dict[str, Any]) -> None:
    """One line per user journey: CUJ routing and Direct Invocation.

    For information, like every journey line: a journey has a handful of
    cases, so the 95% target is checked on the whole set and per workload.
    """
    journeys = sorted(g for g in by_group if g.startswith("journey:"))
    if not journeys:
        return
    print("  By user journey (mean, all attempts; information only)")
    print(f"    {'journey':<28}{'CUJ routing':>15}   "
          f"{'Direct Invocation':>17}   requests")
    for group in journeys:
        metrics = by_group[group]
        cuj = metrics.get("cuj_routing")
        print(f"    {group.split(':', 1)[1]:<28}{_cell(cuj)}   "
              f"{_cell(metrics.get('direct_invocation')):>17}   "
              f"{cuj['requests'] if cuj else 0}")


def print_report(report: dict[str, Any], target: float = 0.95) -> None:
    order = list(SCORES) + [
        "cuj_routing:shipped", "cuj_routing:missing_input",
        "cuj_routing:unshipped", "cuj_routing:ask", UNNEEDED_QUESTION
    ] + list(REPORTED)
    for harness, by_group in sorted(report.items()):
        if harness.startswith("_"):
            continue
        print(f"\n=== harness: {harness}")
        print_journey_summary(by_group)
        for group in sorted(by_group, key=_group_order):
            # The target applies to the whole set and per workload only.
            # Journey, framework and input-type lines are for information:
            # a journey has a handful of cases, and the framework and input
            # lines are compared with each other (C5, C4), not with 95%.
            gated = group.split(":", 1)[0] in ("all", "workload")
            print(f"  [{group}]" + ("" if gated else "  (information only)"))
            for metric in order:
                row = by_group[group].get(metric)
                if not row:
                    continue
                flag = ""
                if metric in SCORES and gated:
                    flag = "  ok" if row["mean"] >= target else "  below target"
                elif metric == UNNEEDED_QUESTION and gated:
                    flag = ("  ok" if row["mean"] <= UNNEEDED_QUESTION_LIMIT
                            else "  above 5% limit")
                print(f"    {metric:<26} mean {row['mean']:6.1%}   "
                      f"all {row['all_attempts']:6.1%}   "
                      f"({row['requests']} requests, {row['trials']} trials)"
                      f"{flag}")
    if report.get("_unverified_trials"):
        print(f"\nTrials with no verifier output, scored as failures: "
              f"{len(report['_unverified_trials'])} (" +
              ", ".join(sorted(set(report["_unverified_trials"]))) + ")")
    if report.get("_unknown_tasks"):
        print("\nTrials skipped (task not in the suite): " +
              ", ".join(report["_unknown_tasks"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("job_dirs",
                        nargs="+",
                        type=Path,
                        help="Harbor job directories (jobs/<job_name>).")
    parser.add_argument("--suite",
                        type=Path,
                        default=DEFAULT_SUITE,
                        help="Suite YAML holding the case labels.")
    parser.add_argument("--json",
                        type=Path,
                        help="Also write the report here.")
    parser.add_argument("--set",
                        dest="only_set",
                        help="Score only the cases of this set (say, wave2).")
    args = parser.parse_args(argv)

    report = aggregate(args.job_dirs, load_cases(args.suite), args.only_set)
    if not any(not k.startswith("_") for k in report):
        print("No scored trials found.", file=sys.stderr)
        return 1
    print_report(report)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
