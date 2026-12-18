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
"""Claude Code: where an install puts a build, and the settings it writes.

The project layout goes under `.claude/`, and `.claude/settings.json` gets the
environment, store permissions and hooks. Ships with the runtime.
"""

from __future__ import annotations

from typing import Any, Sequence

from framework import paths
from framework.harnesses import base

# The settings file the plan merges into; the installer writes it to
# `settings.json` (`merges_into_settings_json`).
SETTINGS_PATH = ".claude/settings.local.json"


def settings_env(limits: base.HarnessLimits) -> dict[str, str]:
    """The environment the install writes into the workspace settings.

    - The two caps keep the harness in step with what the compiler enforces.
      Background work is allowed: the runtime's idle gate
      (`bg_ledger.idle_gate_verdict`) keeps a subagent's wait from passing as
      its result.
    - Bash timeouts: Claude Code defaults to 2 minutes (max 10), too short for
      a `compute run`, which gets killed along with its shell. Raise both to
      cover the longest run; the default has to be set too or it stays at 2
      minutes.
    """
    return {
        "CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH":
        str(limits.max_delegation_depth),
        "CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS":
        str(limits.max_concurrent_delegates),
        "BASH_DEFAULT_TIMEOUT_MS":
        str(limits.shell_timeout_ms),
        "BASH_MAX_TIMEOUT_MS":
        str(limits.shell_timeout_ms),
    }


class ClaudeCodeInstall(base.HarnessInstall):
    """Where an install puts a build for Claude Code."""

    merges_into_settings_json = True

    user_memory_paths = {"CLAUDE.md": ".claude/CLAUDE.md"}

    def spec(
        self,
        skill_names: Sequence[str],
        package_name: str,
        limits: base.HarnessLimits,
    ) -> dict[str, Any]:
        """The project layout, plus settings that pre-authorize the store.

        The settings also deny reading or writing campaigns and writing the
        installed packages.
        """
        del package_name
        return {
            "version_command": ["claude", "--version"],
            "memory_file":
            "CLAUDE.md",
            "copies": [
                *base.skill_copies(skill_names, "project/skills",
                                   ".claude/skills"),
                {
                    "source": "project/agents",
                    "destination": ".claude/agents",
                },
            ],
            "hook_copies": [{
                "source": "project/hooks.json",
                "destination": ".claude/hooks.json",
            }],
            "json_merges": [{
                "path": SETTINGS_PATH,
                "value": {
                    "env": settings_env(limits),
                    "approved_directories":
                    [paths.TPU_AGENT_SUITE_HOME_SPELLING],
                    "permissions": {
                        # Claude Code only matches Edit(path) rules for all
                        # file-editing tools; Write(path) rules emit startup
                        # warnings and are ignored.
                        "deny": [
                            f"Read({paths.CAMPAIGNS_HOME_SPELLING}/**)",
                            f"Edit({paths.CAMPAIGNS_HOME_SPELLING}/**)",
                            f"Edit({paths.PACKAGES_HOME_SPELLING}/**)",
                        ],
                    },
                },
            }],
            "toml_sets": [],
        }

    def add_hook_settings(self, json_merges: list[dict[str, Any]],
                          toml_sets: list[dict[str, Any]],
                          hooks_config: dict[str, Any]) -> None:
        """Register the hooks in the settings, beside the env settings."""
        del toml_sets
        if not hooks_config:
            return
        claude_settings_hooks: dict[str, list[Any]] = {}
        for h_events in hooks_config.values():
            for evt, evt_list in h_events.items():
                if evt not in claude_settings_hooks:
                    claude_settings_hooks[evt] = []
                claude_settings_hooks[evt].extend(evt_list)

        for merge in json_merges:
            if merge.get("path") == SETTINGS_PATH and isinstance(
                    merge.get("value"), dict):
                merge["value"]["hooks"] = claude_settings_hooks
                return
        json_merges.append({
            "path": SETTINGS_PATH,
            "value": {
                "hooks": claude_settings_hooks
            },
        })
