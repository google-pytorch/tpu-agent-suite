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
"""RewardKit trajectory checks for workload-triage evaluation cases."""

from __future__ import annotations

from pathlib import Path

from rewardkit import criterion
from triage_common import (ALLOWED_PRE_PLAN_DELEGATES, QUERY_UNDERSTANDING_REF,
                           WORKLOAD_TRIAGE_REF, delegated_to_any_specialist,
                           delegation_targets, load_trajectory,
                           load_verifier_params, read_path)


@criterion(description="The workload-triage reference was followed")
def reference_followed(workspace: Path) -> bool:
    """Checks that workload-triage.md was opened during the turn."""
    traj = load_trajectory(workspace)
    return read_path(traj, WORKLOAD_TRIAGE_REF)


@criterion(description=
           "Subagent delegation matches the expected workload-triage branch")
def nothing_delegated(workspace: Path) -> bool:
    """Checks delegation behavior for the case's expected triage branch.

    When ``expect_branch`` is ``"stop"`` (the default for training, reliability,
    and unclear cases), no specialist may be invoked. When ``expect_branch`` is
    ``"inference"``, the agent must proceed into query understanding and invoke
    no specialist outside ``tpu-knowledge-base`` before user confirmation.
    """
    traj = load_trajectory(workspace)
    params = load_verifier_params("checks")
    expect_branch = str(params.get("expect_branch", "stop"))
    if expect_branch == "inference":
        if not read_path(traj, QUERY_UNDERSTANDING_REF):
            return False
        return all(target in ALLOWED_PRE_PLAN_DELEGATES
                   for target in delegation_targets(traj))
    return not delegated_to_any_specialist(traj)
