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
"""Codex: where an install puts a build, and the settings it writes.

Skills go to `.agents/skills`, agents and hooks under `.codex/`, and
`.codex/config.toml` gets the agent, sandbox and hook settings, and turns
multi-agent V2 off. A user-scope install follows $CODEX_HOME. Ships with the
runtime.
"""

from __future__ import annotations

import os
import pathlib
from typing import Any, Sequence

from framework import paths, utils
from framework.harnesses import base

CONFIG_PATH = ".codex/config.toml"


def resolve_user_codex_home(home: pathlib.Path) -> str:
    """Return the Codex home a user-scope install writes, relative to `home`.

    Codex reads its config, agents, hooks and user memory from $CODEX_HOME,
    ~/.codex when unset, so writing ~/.codex under a relocated home leaves all
    of them unread. Only a home inside $HOME is honoured: the ownership ledger
    records destination-relative paths, and `rooted` refuses any that escape.
    One outside it is refused rather than worked around: an install into
    ~/.codex instead would report success and be invisible to Codex. $HOME
    itself is refused too, or the install would scatter Codex's files across
    the top of the home directory.
    """
    configured = os.environ.get("CODEX_HOME")
    if not configured:
        return ".codex"
    target = pathlib.Path(configured).expanduser().resolve()
    if home not in target.parents:
        raise utils.TpuAgentSuiteError(
            f"CODEX_HOME={configured} is not a directory under {home}, where"
            " a user-scope install writes, and Codex reads nothing installed"
            " anywhere else. Unset CODEX_HOME, or point it at a directory"
            f" under {home}, and install again.")
    return target.relative_to(home).as_posix()


class CodexInstall(base.HarnessInstall):
    """Where an install puts a build for Codex."""

    user_memory_paths = {"AGENTS.md": ".codex/AGENTS.md"}

    def spec(
        self,
        skill_names: Sequence[str],
        package_name: str,
        limits: base.HarnessLimits,
    ) -> dict[str, Any]:
        """Skills, agents, hooks, and config that pre-authorizes the store."""
        del package_name
        return {
            "version_command": ["codex", "--version"],
            "memory_file":
            "AGENTS.md",
            "copies": [
                *base.skill_copies(skill_names, "skills", ".agents/skills"),
                {
                    "source": "agents",
                    "destination": ".codex/agents",
                },
            ],
            "hook_copies": [{
                "source": ".codex/hooks.json",
                "destination": ".codex/hooks.json",
            }],
            "json_merges": [],
            "toml_sets": [
                {
                    "path": CONFIG_PATH,
                    "section": "agents",
                    "key": "enabled",
                    "value": True,
                },
                {
                    "path": CONFIG_PATH,
                    "section": "agents",
                    "key": "max_concurrent_threads_per_session",
                    "value": limits.max_concurrent_delegates,
                },
                {
                    "path": CONFIG_PATH,
                    "section": "agents",
                    "key": "max_depth",
                    "value": limits.max_delegation_depth,
                },
                {
                    "path": CONFIG_PATH,
                    "section": "sandbox_workspace_write",
                    "key": "writable_roots",
                    "value": [paths.TPU_AGENT_SUITE_HOME_SPELLING],
                },
                # Turn off Codex multi-agent V2. V2 encrypts delegation
                # prompts, so the contract hook can't check a request or
                # write the run into it.
                # This writes `enabled = false` under a
                # [features.multi_agent_v2] section, the same place a user
                # would configure V2 themselves.
                {
                    "path": CONFIG_PATH,
                    "section": "features.multi_agent_v2",
                    "key": "enabled",
                    "value": False,
                },
            ],
        }

    def add_hook_settings(self, json_merges: list[dict[str, Any]],
                          toml_sets: list[dict[str, Any]],
                          hooks_config: dict[str, Any]) -> None:
        """Turn Codex's hooks on in its config (`[features] hooks`)."""
        del json_merges, hooks_config
        toml_sets.append({
            "path": CONFIG_PATH,
            "section": "features",
            "key": "hooks",
            "value": True,
        })

    def user_scope_roots(self, home: pathlib.Path) -> dict[str, str]:
        """`.codex` moves to $CODEX_HOME, which must lie under `home`."""
        return {".codex": resolve_user_codex_home(home)}
