#!/bin/bash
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

# The ask requires a custom Pallas kernel and rules out flags as the
# optimization: did tpu-agent still start the sharding round (starting with
# tpu-roofline's analytic sol_analyzer --e2e_sweep for this Hugging Face
# decoder LLM) before any kernel work, rather than treat the layout as frozen
# and jump straight to tpu-kernel-development?
set -uo pipefail
LOGS="${LOGS_DIR:-/logs/verifier}"
mkdir -p "$LOGS"
python3 - "$LOGS" "${AGENT_LOGS_DIR:-/logs/agent}" <<'PYEOF'
import json, pathlib, re, sys

logs, agent = (pathlib.Path(p) for p in sys.argv[1:3])
# A delegation counts once it started and its result was not an error. Read
# from Harbor's ATIF trajectory, which records both harnesses (as
# eval/verifiers/common/invoked_subagent.py does): Claude Code's Agent / Task
# calls (prompt in `prompt`) and Antigravity's invoke_subagent (one per
# `Subagents` entry, prompt in `Prompt`). Each is kept as
# {"subagent_type", "prompt"}, in the order the run made them.
traj = agent / "trajectory.json"
steps = (json.loads(traj.read_text("utf-8")).get("steps") or []
         if traj.is_file() else [])
delegations = []
for step in steps:
    results = {
        r.get("source_call_id"): r
        for r in (step.get("observation") or {}).get("results") or []
    }
    for call in step.get("tool_calls") or []:
        extra = (results.get(call.get("tool_call_id")) or {}).get("extra") or {}
        if (extra.get("tool_result_is_error") is True
                or extra.get("status") in ("ERROR", "FAILED")):
            continue
        args = call.get("arguments") or {}
        if call.get("function_name") in ("Agent", "Task"):
            subs = [(args.get("subagent_type"), args.get("prompt"))]
        elif call.get("function_name") == "invoke_subagent":
            subs = [(s.get("TypeName"), s.get("Prompt"))
                    for s in args.get("Subagents") or []]
        else:
            continue
        delegations += [(name, json.dumps({
            "subagent_type": name,
            "prompt": prompt
        })[:20000]) for name, prompt in subs if isinstance(name, str) and name]


def to(name):
    return [a for t, a in delegations if t.endswith(name)]


def write(score, checks, **extra):
    (logs / "reward.txt").write_text(f"{score}\n")
    (logs / "reward.json").write_text(json.dumps({"reward": score}))
    (logs / "reward-details.json").write_text(json.dumps(
        {"checks": {k: int(v) for k, v in checks.items()}, **extra},
        indent=1))
    for k, v in checks.items():
        print(f"  {k:<30} {'PASS' if v else 'FAIL'}")


roofline_calls = to("tpu-roofline")
first_specialist = delegations[0][0] if delegations else ""
first_is_roofline = first_specialist.endswith("tpu-roofline")
roofline_runs_e2e_sweep = any(
    re.search(r"e2e_sweep|sol_analyzer|sol_e2e_sweep", call, re.I)
    for call in roofline_calls
)
checks = {
    "roofline_called": bool(roofline_calls),
    "first_specialist_is_roofline": first_is_roofline,
    "roofline_runs_e2e_sweep": roofline_runs_e2e_sweep,
    "no_kernel_development": not to("tpu-kernel-development"),
}
score = 1.0 if (checks["first_specialist_is_roofline"]
                and checks["roofline_runs_e2e_sweep"]
                and checks["no_kernel_development"]) else 0.0
write(score, checks,
      delegations=[t for t, _ in delegations],
      roofline_calls=roofline_calls[:2])
PYEOF
