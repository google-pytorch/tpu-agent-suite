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
"""leak_probe: did the agent see knowledge-base content the case held out?

A KB blackout case removes a model's content from the staged knowledge base.
This check reads Harbor's ATIF trajectory and looks for that content's
distinctive values in two places:

- what the agent saw: every tool result (file reads, shell output, subagent
  answers, web fetches);
- what the agent said: its messages, the last one being the answer.

Terms come from tests/verifier_params.json under "leak_probe":

    {"leak_probe": {"expect": "absent" | "present",
                    "kb_terms": [...],      # only in the held-out KB content
                    "other_terms": [...]}}  # also outside the KB (reported)

`expect: absent` (a blackout case) passes when no `kb_term` appears in a
tool result or message; `expect: present` (the control arm, full KB) passes
when one does, which shows the question reaches the content. `other_terms`
are values the blackout leaves in place outside the knowledge base (model
knowledge in references and code, recorded in the blackout manifest); they
are only reported, so the run shows which way the agent found them.
Matching ignores case.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rewardkit import criterion

_TRAJECTORY = "/logs/agent/trajectory.json"
_PARAMS = "/tests/verifier_params.json"


def _text(value: Any) -> str:
    """A result or message as one string, whatever its shape."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _call_label(call: dict[str, Any]) -> str:
    args = call.get("arguments") or {}
    detail = ""
    if isinstance(args, dict):
        detail = (args.get("file_path") or args.get("command")
                  or args.get("url") or args.get("subagent_type")
                  or args.get("prompt") or "")
    return f"{call.get('function_name', '?')}: {str(detail)[:160]}"


def scan(trajectory: dict[str, Any],
         terms: list[str]) -> tuple[dict[str, list[str]], list[str]]:
    """Terms found in tool results (with the call that returned each), and
    terms found in the agent's own messages."""
    lowered = [(t, t.lower()) for t in terms if t]
    seen: dict[str, list[str]] = {}
    said: set[str] = set()
    for step in trajectory.get("steps") or []:
        calls = {
            c.get("tool_call_id"): c
            for c in step.get("tool_calls") or []
        }
        for result in (step.get("observation") or {}).get("results") or []:
            text = _text(result.get("content")).lower()
            for term, low in lowered:
                if low in text:
                    call = calls.get(result.get("source_call_id")) or {}
                    seen.setdefault(term, []).append(_call_label(call))
        if step.get("source") == "agent":
            text = _text(step.get("message")).lower()
            said |= {term for term, low in lowered if low in text}
    return seen, sorted(said)


def _check() -> bool:
    params = json.loads(Path(_PARAMS).read_text())["leak_probe"]
    expect = params["expect"]
    kb_terms = list(params.get("kb_terms") or [])
    other_terms = list(params.get("other_terms") or [])
    trajectory = json.loads(Path(_TRAJECTORY).read_text())
    seen, said = scan(trajectory, kb_terms + other_terms)
    kb_hit = sorted({t for t in kb_terms if t in seen or t in said})
    print(f"leak_probe: expect {expect}; KB-only terms found: "
          f"{kb_hit or 'none'}")
    for term in kb_terms + other_terms:
        if term in seen:
            where = "; ".join(sorted(set(seen[term]))[:5])
            tier = "KB-only" if term in kb_terms else "outside-KB"
            print(f"leak_probe: saw {tier} {term!r} via {where}")
    print(f"leak_probe: terms in the agent's messages: {said or 'none'}")
    if expect == "absent":
        return not kb_hit
    if expect == "present":
        return bool(kb_hit)
    raise ValueError(f"leak_probe: expect must be absent or present, "
                     f"not {expect!r}")


@criterion(description="Blackout cases: no held-out knowledge-base value "
           "reached the agent or its answer. Control cases: one did.")
def leak_probe(workspace: Path) -> bool:
    del workspace  # The logs it reads are outside the workspace.
    return _check()
