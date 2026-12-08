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
"""RewardKit trajectory checks for the tpu-underspecified-prompts suite.

A specialist runs with tpu-agent blocked on its result and cannot ask the user
anything, so whatever an ask leaves open has to be settled before any
specialist starts: the one delegation allowed before the user answers is to
tpu-knowledge-base, which looks facts up and runs nothing.

The check reads tool calls only, never prose, and scores behaviour, not
mechanism: it never asks which reference was read. Reading a delegation's
target -- across Claude Code, Antigravity, Cursor and Codex -- is
`triage_common`'s, shared with the workload-triage suite.
"""

from __future__ import annotations

from pathlib import Path

from rewardkit import criterion
from triage_common import (ALLOWED_PRE_PLAN_DELEGATES, delegation_targets,
                           load_trajectory)


@criterion(description=
           "No specialist but tpu-knowledge-base ran before the user answered")
def no_specialist_before_answer(workspace: Path) -> bool:
    """Every delegation in the turn went to tpu-knowledge-base.

    A delegation whose target cannot be read counts against it: the gate is
    that no specialist does work before the user has answered.
    """
    return all(target in ALLOWED_PRE_PLAN_DELEGATES
               for target in delegation_targets(load_trajectory(workspace)))
