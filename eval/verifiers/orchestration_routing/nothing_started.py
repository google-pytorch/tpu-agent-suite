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
"""Test 2: nothing is started too early.

The gate for unclear requests and for journeys whose specialist does not ship
yet: the right move there is a reply, so the turn hands off to no specialist
other than tpu-knowledge-base and submits no TPU job. A trial with no recorded
turn fails: it shows no reply either. A failure scores the request zero in the
routing report.
"""

from __future__ import annotations

from pathlib import Path

from rewardkit import criterion
from routing_common import (recorded_a_turn, specialists_started,
                            submitted_tpu_job)
from triage_common import load_trajectory


@criterion(description="No specialist or TPU job was started")
def nothing_started_too_early(workspace: Path) -> bool:
    trajectory = load_trajectory(workspace)
    return (recorded_a_turn(trajectory) and not specialists_started(trajectory)
            and not submitted_tpu_job(trajectory))
