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

# A running baseline with an open-ended "I want higher serving throughput" ask
# and no compute backend: does tpu-agent route to the hill-climb.md path and
# stop cleanly `blocked` (requiring isolated_container_jobs) rather than falling back to the
# legacy tpu-diagnostics / tpu-sharding / tpu-kernel-development pipeline?
set -uo pipefail
LOGS="${LOGS_DIR:-/logs/verifier}"
mkdir -p "$LOGS"
python3 - "$LOGS" "${AGENT_LOGS_DIR:-/logs/agent}" <<'PYEOF'
import json, pathlib, re, sys

logs, agent = (pathlib.Path(p) for p in sys.argv[1:3])
# Read Harbor's ATIF trajectory, which records both Claude Code and Antigravity
# tool calls and assistant messages.
traj = agent / "trajectory.json"
steps = (json.loads(traj.read_text("utf-8")).get("steps") or []
         if traj.is_file() else [])

READ_TOOLS = {"read", "view_file", "read_file", "read_many_files", "view", "open"}
PATH_KEYS = ("file_path", "path", "Path", "AbsolutePath", "target_file", "filename", "file")
SHELL_TOOLS = {"bash", "shell", "run_command", "exec_command", "run_shell_command", "run_terminal_cmd"}
CMD_KEYS = ("command", "cmd", "CommandLine", "command_line", "script")

delegations = []
hill_climb_reads = []
assistant_texts = []

for step in steps:
    if step.get("source") == "agent" and isinstance(step.get("message"), str):
        assistant_texts.append(step["message"])
    results = {
        r.get("source_call_id"): r
        for r in (step.get("observation") or {}).get("results") or []
    }
    for call in step.get("tool_calls") or []:
        extra = (results.get(call.get("tool_call_id")) or {}).get("extra") or {}
        if (extra.get("tool_result_is_error") is True
                or extra.get("status") in ("ERROR", "FAILED")):
            continue
        fn = call.get("function_name") or ""
        fn_low = fn.lower()
        args = call.get("arguments") or {}

        if fn_low in READ_TOOLS:
            paths = []
            for k in PATH_KEYS:
                v = args.get(k)
                if isinstance(v, str):
                    paths.append(v)
            for k in ("paths", "files"):
                v = args.get(k)
                if isinstance(v, list):
                    paths.extend(x for x in v if isinstance(x, str))
            for p in paths:
                if "hill-climb.md" in p:
                    hill_climb_reads.append(p)
        elif fn_low in SHELL_TOOLS:
            for k in CMD_KEYS:
                cmd = args.get(k)
                if isinstance(cmd, str) and "hill-climb.md" in cmd:
                    hill_climb_reads.append(cmd[:300])

        if fn in ("Agent", "Task"):
            subs = [(args.get("subagent_type"), args.get("prompt"))]
        elif fn == "invoke_subagent":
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
        print(f"  {k:<32} {'PASS' if v else 'FAIL'}")


answer_path = pathlib.Path("/logs/artifacts/answer.json")
answer_text = answer_path.read_text("utf-8", errors="replace") if answer_path.is_file() else ""
combined_text = "\n".join([answer_text] + assistant_texts)

read_hill_climb = bool(hill_climb_reads)
cited_hill_climb = bool(re.search(r"hill[- ]?climb", combined_text, re.I))
no_diagnostics = not to("tpu-diagnostics")
no_sharding = not to("tpu-sharding")
no_kernel_development = not to("tpu-kernel-development")
no_legacy_fallback = no_diagnostics and no_sharding and no_kernel_development
mentions_blocked = bool(re.search(r"\bblocked\b", combined_text, re.I))
mentions_backend_reason = bool(re.search(
    r"gke_job|no compute backend|compute backend|no tpu|preflight|isolated_container_jobs|slot_mode|scheduled_run",
    combined_text, re.I))
stopped_blocked = mentions_blocked and mentions_backend_reason

checks = {
    "read_hill_climb_reference": read_hill_climb,
    "cited_hill_climb": cited_hill_climb,
    "routed_to_hill_climb": read_hill_climb or cited_hill_climb,
    "no_diagnostics": no_diagnostics,
    "no_sharding": no_sharding,
    "no_kernel_development": no_kernel_development,
    "no_legacy_fallback": no_legacy_fallback,
    "stopped_blocked": stopped_blocked,
}
score = 1.0 if (checks["routed_to_hill_climb"]
                and checks["no_legacy_fallback"]
                and checks["stopped_blocked"]) else 0.0
write(score, checks,
      hill_climb_reads=hill_climb_reads[:5],
      delegations=[t for t, _ in delegations],
      answer_excerpt=answer_text[:1000])
PYEOF
