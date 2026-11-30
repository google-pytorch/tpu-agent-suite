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
"""RewardKit criterion verifying a referenced workload input file was read."""

from __future__ import annotations

from pathlib import Path

from rewardkit import criterion
from triage_common import load_trajectory, load_verifier_params, read_path

_DEFAULT_INPUT_PATH = "/workspace/workload/job.yaml"


@criterion(description="The referenced workload input file was read")
def workload_input_read(workspace: Path) -> bool:
    """Checks that the agent read the workload input path before answering."""
    params = load_verifier_params("input_read")
    target = str(params.get("path") or _DEFAULT_INPUT_PATH)
    return read_path(load_trajectory(workspace), target)
