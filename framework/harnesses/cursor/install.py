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
"""Cursor: where an install puts a build.

Skills, the rules file and hooks go under `.cursor/`. Cursor's install writes
no config, so the user grants it the store by hand. Ships with the runtime.
"""

from __future__ import annotations

from typing import Any, Sequence

from framework.harnesses import base


class CursorInstall(base.HarnessInstall):
    """Where an install puts a build for Cursor."""

    needs_store_grant = True

    def spec(
        self,
        skill_names: Sequence[str],
        package_name: str,
        limits: base.HarnessLimits,
    ) -> dict[str, Any]:
        """Skills, the package's rules file and hooks; no config."""
        del limits
        return {
            "version_command": ["cursor", "--version"],
            "copies": [
                *base.skill_copies(skill_names, "skills", ".cursor/skills"),
                {
                    "source": f".cursor/rules/{package_name}.mdc",
                    "destination": f".cursor/rules/{package_name}.mdc",
                },
            ],
            "hook_copies": [{
                "source": ".cursor/hooks.json",
                "destination": ".cursor/hooks.json",
            }],
            "json_merges": [],
            "toml_sets": [],
        }
