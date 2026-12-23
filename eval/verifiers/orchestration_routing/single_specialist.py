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
"""Test 5: a single-task request starts only the expected specialist.

Scores Direct Invocation, and runs only on cases labeled single-task. The rule
is the same for every journey, so no per-journey list of forbidden specialists
is needed: only `expect_first` may start, plus tpu-knowledge-base, which looks
facts up and runs nothing, and tpu-agent submits no TPU job itself.
"""

from __future__ import annotations

from pathlib import Path

from rewardkit import criterion
from routing_common import normalize, specialists_started, submitted_tpu_job
from triage_common import load_trajectory, load_verifier_params


@criterion(description="Only the expected specialist was started")
def only_expected_specialist(workspace: Path) -> bool:
    expected = normalize(
        load_verifier_params("single_specialist").get("expect_first"))
    if not expected:
        return False
    trajectory = load_trajectory(workspace)
    started = specialists_started(trajectory)
    return (bool(started) and all(target == expected for target in started)
            and not submitted_tpu_job(trajectory))
