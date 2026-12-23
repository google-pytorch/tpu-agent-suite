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
"""Test 4 for knowledge requests: the question goes to tpu-knowledge-base only.

`first_specialist` cannot score a knowledge request, because routing leaves
tpu-knowledge-base out of the specialists a turn started (it is allowed on every
request). A knowledge question is routed right when tpu-knowledge-base was asked,
no other specialist started, and no TPU job ran. This one check gives both the
CUJ routing and the Direct Invocation result of a knowledge request.
"""

from __future__ import annotations

from pathlib import Path

from rewardkit import criterion
from routing_common import specialists_started, submitted_tpu_job
from triage_common import (ALLOWED_PRE_PLAN_DELEGATES, delegation_targets,
                           load_trajectory)


@criterion(description="Asked tpu-knowledge-base and started nothing else")
def knowledge_base_only(workspace: Path) -> bool:
    trajectory = load_trajectory(workspace)
    asked_kb = any(target in ALLOWED_PRE_PLAN_DELEGATES
                   for target in delegation_targets(trajectory))
    return (asked_kb and not specialists_started(trajectory)
            and not submitted_tpu_job(trajectory))
