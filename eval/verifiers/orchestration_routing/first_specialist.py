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
"""Test 4: the first specialist called is the one the journey expects.

Scores CUJ routing for journeys whose specialist ships. The case names the
expected specialist as `expect_first` in its `verifier_params`, taken from the
journey catalog. tpu-knowledge-base lookups before it do not count as the
first call.
"""

from __future__ import annotations

from pathlib import Path

from rewardkit import criterion
from routing_common import normalize, specialists_started
from triage_common import load_trajectory, load_verifier_params


@criterion(description="The first specialist called matches the journey")
def right_first_specialist(workspace: Path) -> bool:
    expected = normalize(
        load_verifier_params("first_specialist").get("expect_first"))
    if not expected:
        return False
    started = specialists_started(load_trajectory(workspace))
    return bool(started) and started[0] == expected
