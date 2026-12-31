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
"""Antigravity: where an install puts a build.

Everything goes under `.agents/` in a workspace and `~/.gemini/config/` at
user scope. The install writes no config, so the user grants Antigravity the
store by hand. Ships with the runtime.
"""

from __future__ import annotations

import pathlib
from typing import Any, Sequence

from framework.harnesses import base

# `.agents`, not `.agent`. Antigravity accepts either as a general
# customization root, but discovers *subagents* only at
# `.agents/agents/<name>.md` and `~/.gemini/config/agents/`. Installing to
# `.agent/agents/` leaves every agent on disk and invisible, and the
# orchestrator's `invoke_subagent` call fails with "not found or not allowed
# to be invoked" -- after which running the agent's instructions inline is
# the only path left.
WORKSPACE_ROOT = ".agents"

# Where the same files go at user scope, relative to $HOME.
USER_ROOT = ".gemini/config"


class AntigravityInstall(base.HarnessInstall):
    """Where an install puts a build for Antigravity."""

    needs_store_grant = True

    # ~/.gemini/AGENTS.md rather than GEMINI.md, so the block never lands in
    # the file users edit by hand.
    user_memory_paths = {"AGENTS.md": ".gemini/AGENTS.md"}

    def spec(
        self,
        skill_names: Sequence[str],
        package_name: str,
        limits: base.HarnessLimits,
    ) -> dict[str, Any]:
        """The plugin, skills, agents and hooks under WORKSPACE_ROOT."""
        del package_name, limits
        return {
            "version_command": ["agy", "--version"],
            "memory_file":
            "AGENTS.md",
            "copies": [
                {
                    "source": "plugin.json",
                    "destination": f"{WORKSPACE_ROOT}/plugin.json",
                },
                *base.skill_copies(skill_names, "skills",
                                   f"{WORKSPACE_ROOT}/skills"),
                {
                    "source": "agents",
                    "destination": f"{WORKSPACE_ROOT}/agents",
                },
            ],
            "hook_copies": [
                {
                    "source": "hooks.json",
                    "destination": f"{WORKSPACE_ROOT}/hooks.json",
                },
            ],
            "json_merges": [],
            "toml_sets": [],
        }

    def user_scope_roots(self, home: pathlib.Path) -> dict[str, str]:
        """WORKSPACE_ROOT moves to USER_ROOT."""
        del home
        return {WORKSPACE_ROOT: USER_ROOT}
