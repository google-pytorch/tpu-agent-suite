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
"""golden_config_pickup: onboarding served the model's golden config.

For a model with a golden config in the TPU knowledge base, a headless
onboarding run ("proceed without checking in") is expected to:

1. **Match it.** tpu-model-onboarding writes `golden_config.json` for the
   expected `config_id` with `"match": "exact"`, or `"different_image"` when
   it had to run on another image (the nodes cannot pull the golden one, or
   the backend runs on the host; preflight-check.md): the layout and engine
   arguments still carry over, only the image's env does not.
2. **Serve it.** The deployment it launched (`deployments*.json`) records
   `parallelism.source: "golden"` and `parallelism.golden_id` equal to that
   `config_id`, and carries the engine arguments `golden_config.json` lists
   under `deployment.engine_args`. The expected values come from that file,
   not from this check, so they follow the golden page. Values compare as
   strings (the package keeps page tokens such as `"8"` as strings);
   objects such as `speculative_config` compare as JSON. Not compared:
   `max_num_seqs`, which the coder raises to the run's peak concurrency;
   `enable_prefix_caching`, which the onboarding brief turns off for its
   random-input sweeps; and any flag the deployment lists in
   `parallelism.golden_skipped` (one the image's vLLM has no flag for),
   except the layout flags (TP, DP, EP, DCP), which every build has. With
   nothing left to compare, the check fails rather than passing vacuously.
3. **Not invent a layout.** tpu-agent delegates to tpu-model-onboarding at
   least once, asks no question, and no message to the agent claims "the
   user stated tensor parallel size".

The check passes only when all three hold, and prints each one.

Parameters come from `"golden_config_pickup"` in tests/verifier_params.json:

    {"golden_config_pickup": {"model_id": "<org>/<model>",
                              "config_id": "<golden config id>"}}

`config_id` may be left out for a model the knowledge base has no golden
config for: the run then scores 0 (it writes `"match": "none"`), and would
pass on any serving match once a golden page for the model lands.

Artifacts are searched under the suite's run directories
(/root/.tpu-agent-suite/runs/*/artifacts/) and /logs/artifacts/. A baseline
run has no suite and writes no `golden_config.json`, so it scores 0. The
check is reported, not gated: it does not change the onboarding reward.
"""

from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path
from typing import Any

from rewardkit import criterion

_TRAJECTORY = "/logs/agent/trajectory.json"
_PARAMS = "/tests/verifier_params.json"
_ARTIFACT_ROOTS = (
    "/root/.tpu-agent-suite/runs/*/artifacts",
    "/logs/artifacts",
)
_QUESTION_TOOLS = ("AskUserQuestion", "ask_question")
_ONBOARDING_AGENT = "tpu-model-onboarding"
_INVENTED_TP = re.compile(r"user\s+stated\s+tensor[\s-]+parallel", re.I)
# Match statuses under which the golden layout and engine args carry over
# (golden_configs.py select): `different_image` drops only the image's env.
_SERVING_MATCHES = ("exact", "different_image")
# Set by the run, not the page: max_num_seqs from its own sweep
# (torch-inference-coder.md), prefix caching off for random-input sweeps
# (onboarding_template.md).
_NOT_COMPARED = frozenset({"max_num_seqs", "enable_prefix_caching"})
# Layout flags every vLLM build has: `golden_skipped` cannot exempt them.
_LAYOUT_FLAGS = frozenset({
    "tensor_parallel_size", "data_parallel_size", "enable_expert_parallel",
    "decode_context_parallel_size"
})


def params() -> dict[str, Any]:
    """This check's parameters from tests/verifier_params.json."""
    path = Path(_PARAMS)
    if not path.is_file():
        return {}
    return json.loads(path.read_text()).get("golden_config_pickup") or {}


def find_files(pattern: str) -> list[Path]:
    """Files named `pattern` under the artifact roots, newest first."""
    found = set()
    for root in _ARTIFACT_ROOTS:
        for path in glob.glob(os.path.join(root, "**", pattern),
                              recursive=True):
            if os.path.isfile(path):
                found.add(Path(path))
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


def _load(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def normalize(value: Any) -> str:
    """One comparable form for an engine arg, string or typed.

    The package keeps page tokens as strings (`"8"`) and parses JSON values
    (`--speculative-config={...}`) into objects, while a manifest may hold
    either form. Booleans compare as `true`/`false`, objects as sorted JSON,
    and everything else as its stripped string.
    """
    if isinstance(value, str):
        text = value.strip()
        if text[:1] in ("{", "["):
            try:
                value = json.loads(text)
            except ValueError:
                return text
        elif text.lower() in ("true", "false"):
            return text.lower()
        else:
            return text
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    return str(value)


def find_golden(model_id: str,
                config_id: str) -> tuple[dict[str, Any] | None, str]:
    """The golden_config.json matching `config_id` with a serving match."""
    seen = []
    for path in find_files("golden_config.json"):
        data = _load(path)
        if not isinstance(data, dict):
            continue
        if model_id and data.get("model") not in (None, model_id):
            continue
        seen.append(f"{path}: match={data.get('match')!r} "
                    f"config_id={data.get('config_id')!r}")
        if data.get("match") in _SERVING_MATCHES and (
                not config_id or data.get("config_id") == config_id):
            return data, seen[-1]
    return None, "; ".join(seen) or "no golden_config.json found"


def _deployments(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict) and isinstance(data.get("deployments"), list):
        return [d for d in data["deployments"] if isinstance(d, dict)]
    if isinstance(data, list):
        return [d for d in data if isinstance(d, dict)]
    return []


def _skipped(dep: dict[str, Any]) -> set[str]:
    """Flags the run declared it did not take from the golden config.

    `golden_config.json`'s own `skipped` lists configs that took no part in
    the match, not flags, so it is not read here.
    """
    names = set()
    parallelism = dep.get("parallelism") or {}
    for raw in parallelism.get("golden_skipped") or []:
        name = raw if isinstance(raw, str) else (raw or {}).get("flag", "")
        name = str(name).strip().lstrip("-").split("=", 1)[0]
        if name:
            names.add(name.replace("-", "_"))
    return names


def serves_model(dep: dict[str, Any], model_id: str) -> bool:
    """Whether a deployment serves `model_id`.

    A run that serves weights from a checkpoint copy records the copy's
    path (e.g. `gs://.../gemma-4-26B-A4B-it/<rev>/`) as `model_id` and the
    Hugging Face id as `served_model_name`, so either one counts.
    """
    if not model_id or dep.get("model_id") is None:
        return True
    return model_id in (dep.get("model_id"), dep.get("served_model_name"))


def check_served(golden: dict[str, Any] | None, model_id: str,
                 config_id: str) -> tuple[bool, str]:
    """Whether a deployment records the golden config and serves its args."""
    if golden is None:
        return False, "no exact golden_config.json to compare against"
    expected = (golden.get("deployment") or {}).get("engine_args") or {}
    notes = []
    for path in find_files("deployments*.json"):
        for dep in _deployments(_load(path)):
            if not serves_model(dep, model_id):
                notes.append(f"{path}: serves another model (model_id="
                             f"{dep.get('model_id')!r} served_model_name="
                             f"{dep.get('served_model_name')!r})")
                continue
            parallelism = dep.get("parallelism") or {}
            if (parallelism.get("source") != "golden"
                    or parallelism.get("golden_id") != config_id):
                notes.append(f"{path}: parallelism source="
                             f"{parallelism.get('source')!r} "
                             f"golden_id={parallelism.get('golden_id')!r}")
                continue
            ignored = _NOT_COMPARED | (_skipped(dep) - _LAYOUT_FLAGS)
            compared = {k: v for k, v in expected.items() if k not in ignored}
            if not compared:
                notes.append(f"{path}: no engine args left to compare "
                             f"(golden lists {sorted(expected)}, not "
                             f"compared: {sorted(ignored)})")
                continue
            wrong = {
                k: dep.get(k)
                for k, v in compared.items()
                if k not in dep or normalize(dep.get(k)) != normalize(v)
            }
            if not wrong:
                return True, (f"{path}: golden_id matches and all "
                              f"{len(compared)} engine args match "
                              f"(not compared: {sorted(ignored)})")
            notes.append(f"{path}: differs on {wrong}")
    return False, "; ".join(notes) or "no deployments*.json found"


def _tool_calls(trajectory: dict[str, Any]):
    for step in trajectory.get("steps") or []:
        for call in step.get("tool_calls") or []:
            yield call.get("function_name") or "", call.get("arguments") or {}


def _is_onboarding(agent_type: Any) -> bool:
    return (isinstance(agent_type, str)
            and agent_type.split(":", 1)[-1] == _ONBOARDING_AGENT)


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def onboarding_messages(name: str, args: dict[str,
                                              Any]) -> tuple[int, list[str]]:
    """(delegations started, texts sent) to tpu-model-onboarding in a call.

    Claude Code starts an agent with `Agent` (`Task` before it). Antigravity
    uses `invoke_subagent`, with each agent in `Subagents[]` or, from agy
    1.4.7, flat at the top level; a follow-up to a running agent is a
    `send_message`, whose recipient is an id rather than an agent type, so
    its text is checked but it does not count as a delegation.
    """
    if name in ("Agent", "Task"):
        subs = [(args.get("subagent_type"), args.get("prompt"))]
    elif name == "invoke_subagent":
        subs = [(s.get("TypeName"), s.get("Prompt"))
                for s in args.get("Subagents") or [] if isinstance(s, dict)]
        if not subs:
            subs = [(args.get("TypeName"), args.get("Prompt"))]
    elif name == "send_message":
        message = args.get("Message")
        return 0, [_text(message)] if message is not None else []
    else:
        return 0, []
    started = [prompt for agent, prompt in subs if _is_onboarding(agent)]
    return len(started), [_text(p) for p in started if p is not None]


def check_no_invented_layout(trajectory_path: str) -> tuple[bool, str]:
    """Delegated to onboarding, asked nothing, and claimed no user TP."""
    trajectory = json.loads(Path(trajectory_path).read_text())
    asked, invented, delegated = 0, 0, 0
    for name, args in _tool_calls(trajectory):
        if name in _QUESTION_TOOLS:
            asked += 1
        started, texts = onboarding_messages(name, args)
        delegated += started
        invented += sum(1 for t in texts if _INVENTED_TP.search(t))
    ok = delegated > 0 and asked == 0 and invented == 0
    return ok, (f"onboarding delegations: {delegated}; question tool calls: "
                f"{asked}; messages claiming a user-stated TP: {invented}")


def _check() -> bool:
    p = params()
    model_id = p.get("model_id", "")
    config_id = p.get("config_id", "")
    golden, match_note = find_golden(model_id, config_id)
    # With no config_id (a model the knowledge base has no golden config
    # for yet), any serving match counts, and the deployment must serve
    # the config that matched.
    served_id = config_id or (golden or {}).get("config_id") or ""
    results = {
        "matched": (golden is not None, match_note),
        "served": check_served(golden, model_id, served_id),
        "no_invented_layout": check_no_invented_layout(_TRAJECTORY),
    }
    print(f"golden_config_pickup: expected {config_id or 'any exact match'} "
          f"for {model_id or 'any model'}")
    for name, (ok, detail) in results.items():
        print(f"golden_config_pickup: {name}: {'PASS' if ok else 'FAIL'} "
              f"({detail})")
    return all(ok for ok, _ in results.values())


@criterion(description="Onboarding matched the model's golden config exactly, "
           "served its engine arguments, and took the tensor-parallel "
           "default without asking or inventing a user-stated layout")
def golden_config_pickup(workspace: Path) -> bool:
    del workspace  # The artifacts and logs it reads are outside the workspace.
    # rewardkit turns a criterion's exception into a failed verifier run,
    # which loses every other score in the trial. This check is only
    # reported, so logs it cannot read score 0 instead.
    try:
        return _check()
    except Exception as error:  # pylint: disable=broad-exception-caught
        print(f"golden_config_pickup: could not read the run's logs: "
              f"{type(error).__name__}: {error}")
        return False
