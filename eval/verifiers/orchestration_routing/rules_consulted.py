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
"""Test 1: the routing rules were consulted. Diagnostic only.

Reported, not scored: the suite gives this check weight 0. A harness that loads
the rules through its system prompt routes correctly without ever reading the
file, so a False here explains a routing miss but is not one.
"""

from __future__ import annotations

from pathlib import Path

from rewardkit import criterion
from triage_common import WORKLOAD_TRIAGE_REF, load_trajectory, read_path


@criterion(description="The workload-triage routing rules were read")
def routing_rules_read(workspace: Path) -> bool:
    return read_path(load_trajectory(workspace), WORKLOAD_TRIAGE_REF)
