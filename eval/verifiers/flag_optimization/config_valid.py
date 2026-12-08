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
"""best_config.json exists and passes the task spec."""

from __future__ import annotations

import sys
from pathlib import Path

# measure.py and flagopt.py are staged once, in tests/, the parent dir.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import measure  # noqa: E402  (one shared, cached measurement)
from rewardkit import criterion  # noqa: E402


@criterion(description="best_config.json is a valid config for this task")
def config_valid(workspace: Path) -> dict:
    r = measure.evaluate(workspace)
    return {
        "score": bool(r.get("config_valid")),
        "reasoning":
        r.get("error", "") if not r.get("config_valid") else "valid"
    }
