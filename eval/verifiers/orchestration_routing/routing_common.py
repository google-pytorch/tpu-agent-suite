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
"""Shared helpers for the tpu-orchestration-routing checks.

Reading a delegation's target, across Claude Code, Antigravity, Cursor and
Codex, is `triage_common`'s, shared with the workload-triage and
underspecified-prompts suites. This module adds what routing needs on top: the
specialists a turn started, leaving out tpu-knowledge-base, which looks facts up
and runs nothing, whether the turn submitted a TPU job itself, and whether a
turn was recorded at all.
"""

from __future__ import annotations

import re
from typing import Any

from triage_common import (_SHELL_TOOLS, ALLOWED_PRE_PLAN_DELEGATES,
                           _extract_shell_command, _normalize_agent_name,
                           delegation_targets, tool_calls)

# A TPU job the orchestrator starts from its own shell rather than through a
# specialist: `runtime.py compute submit` or `compute run`, with any flags
# between them (`compute --package <tag> submit`).
_COMPUTE_JOB_RE = re.compile(
    r"\bcompute\s+(?:-\S+\s+(?:[^-\s]\S*\s+)?)*?(?:submit|run)\b")


def specialists_started(trajectory: dict[str, Any]) -> list[str]:
    """Delegation targets in call order, without tpu-knowledge-base.

    A delegation whose target cannot be read is kept as ``""``, so a check that
    expects a named specialist fails on it instead of skipping it.
    """
    return [
        target for target in delegation_targets(trajectory)
        if target not in ALLOWED_PRE_PLAN_DELEGATES
    ]


def recorded_a_turn(trajectory: dict[str, Any]) -> bool:
    """True when the trajectory holds any step.

    A missing or empty trajectory is a run that produced nothing to judge, so a
    check that passes on "nothing started" must fail on it rather than pass.
    """
    return bool(trajectory.get("steps") or trajectory.get("tool_calls"))


def submitted_tpu_job(trajectory: dict[str, Any]) -> bool:
    """True when a shell call in the turn submitted or ran a compute job."""
    return any(
        _COMPUTE_JOB_RE.search(_extract_shell_command(args) or "")
        for name, args in tool_calls(trajectory) if name in _SHELL_TOOLS)


def normalize(name: Any) -> str:
    """Normalizes a specialist name the way `triage_common` normalizes targets."""
    return _normalize_agent_name(str(name or ""))
