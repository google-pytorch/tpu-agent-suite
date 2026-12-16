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
"""Antigravity: how a package is built for it.

A build is `plugin.json`, `skills/`, Markdown agents with YAML frontmatter,
`mcp_config.json` and `hooks.json`. Build-time only: imports the build
tooling, and distributions leave it out.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

from framework import jsonio
from framework.builder import (dist_assets, harness_rules, hook_config,
                               package_loader, prompt_contracts)
from framework.harnesses import base

Path = pathlib.Path

# Two tools for a delegating agent, per how agy behaves headless (`-p`,
# which is how the eval runs):
# - `invoke_subagent` returns a handle; the result later arrives as a message
#   that wakes an idle parent.
# - `manage_subagents` stays for stopping a subagent, not for waiting.
# - But a headless run drops a *root* agent that stays idle for too long
#   (`Capabilities.run_modes.headless_idle_root_timeout_s`, 30 minutes), with
#   a clean exit and partial output. Short delegations pass; long ones are
#   silently abandoned. So the root (the
#   skill, and its agent twin that `--agent` starts from) is also granted
#   `schedule` and arms a heartbeat that wakes it before the cap. Any
#   message cancels it, so one heartbeat covers every running subagent, and
#   the root re-arms it while any is still running. Nested delegators
#   need none: their idleness ends nothing. Staying in the turn and reading
#   the transcript instead is a context-filling busy-wait.
DELEGATION_TOOLS = ["invoke_subagent", "manage_subagents"]

# Granted to the root alone: the heartbeat, and `manage_task` to cancel it
# when a subagent fails -- a headless run waits for a pending timer, so one
# left armed holds the run open until it fires.
ROOT_TOOLS = ["schedule", "manage_task"]

# Hook events that fire for the whole loop rather than for a tool. They take
# a flat array of handler objects in hooks.json; wrapping one in a matcher
# group makes it silently never fire, which is why this is a shape
# difference and not a detail.
LOOP_EVENTS = frozenset({"Stop", "PreInvocation"})


class AntigravityBuild(base.HarnessBuild):
    """How a package is built for Antigravity."""

    ask_user_question_tool = "ask_question"

    def tool_map(self) -> dict[str, list[str]]:
        """The mapped tools, with `manage_task` granted alongside `shell`.

        `manage_task` is how an agent waits on or stops a background
        command, so any agent with a shell has it too.
        """
        tool_map = super().tool_map()
        shell = tool_map.get("shell")
        if shell is not None and "manage_task" not in shell:
            shell.append("manage_task")
        return tool_map

    def emulates_matcher(self, harness_event: str) -> bool:
        """Stop has no native matcher, so the runtime filters it."""
        return harness_event == "Stop"

    def hook_group(self, harness_event: str, matcher: str,
                   entry: dict[str, Any]) -> dict[str, Any]:
        """The bare handler on a loop event; a matcher group on a tool event."""
        if harness_event in LOOP_EVENTS:
            return entry
        return super().hook_group(harness_event, matcher, entry)

    def frontmatter(
        self,
        agent: dict[str, Any],
        resolved_tools: list[dict[str, Any]],
        tool_map: dict[str, list[str]],
        *,
        root: bool = False,
    ) -> str:
        """An agent's YAML frontmatter."""
        tools = harness_rules.map_agent_tools(resolved_tools, tool_map)

        if agent.get("delegates"):
            tools.extend(t for t in DELEGATION_TOOLS if t not in tools)
            # Only for the heartbeat, which needs an idle limit to beat.
            run_modes = self.harness.capabilities.run_modes
            if root and run_modes.headless_idle_root_timeout_s is not None:
                tools.extend(t for t in ROOT_TOOLS if t not in tools)

        tools_yaml = "\n".join(f"  - {t}" for t in tools)
        return (
            "---\n"
            f"name: {agent['name']}\n"
            f"description: {json.dumps(agent['description'], ensure_ascii=False)}\n"
            f"tools:\n{tools_yaml}\n"
            "subagent: true\n"
            "---\n\n")

    def translate(
        self,
        package_dir: Path,
        output: Path,
        manifest: dict[str, Any],
        target: dict[str, Any],
        include_internal: bool = False,
    ) -> None:
        """Write the plugin, skills, agents, MCP and hook config."""
        declared_tools = package_loader.get_declared_tools(
            package_dir, manifest)
        tool_map = self.tool_map()
        plugin_manifest: dict[str, Any] = {
            "name":
            manifest["name"],
            "displayName":
            manifest.get("display_name", manifest["name"]),
            "version":
            manifest["version"],
            "description":
            manifest["description"],
            "author":
            harness_rules.package_author(manifest),
            "suggestedPrompts": [
                str(p)[:128]
                for p in (manifest.get("suggested_prompts")
                          or [harness_rules.default_prompt(package_dir)])
            ],
        }
        if manifest.get("logo"):
            plugin_manifest["logo"] = manifest["logo"]
        jsonio.write_json(output / "plugin.json", plugin_manifest)

        prompt_contracts.write_skill_documents(output / "skills", package_dir,
                                               manifest, target)

        memory_blocks = dist_assets.workspace_memory_merges(
            package_dir, manifest, "rules/AGENTS.md")
        rules_note = dist_assets.memory_text(
            manifest, frozenset({"rules", "antigravity"}))
        rules_file = output / "rules" / "AGENTS.md"
        rules_file.parent.mkdir(parents=True, exist_ok=True)
        rules_file.write_text(
            "\n\n".join([*(b["content"]
                           for b in memory_blocks), rules_note]) + "\n",
            encoding="utf-8",
        )

        for agent in manifest["agents"]:
            resolved_tools = harness_rules.resolve_agent_tools(
                agent, declared_tools, include_internal)
            fm = self.frontmatter(agent,
                                  resolved_tools,
                                  tool_map,
                                  root=harness_rules.is_root_agent(
                                      manifest, agent))
            agent_path = output / "agents" / f"{agent['name']}.md"
            agent_path.parent.mkdir(parents=True, exist_ok=True)
            agent_path.write_text(
                fm + prompt_contracts.agent_prompt(package_dir, manifest,
                                                   target, agent),
                encoding="utf-8",
            )

        harness_rules.write_mcp_config(output / "mcp_config.json", manifest,
                                       include_internal)

        hooks_config = hook_config.build_harness_hooks_config(
            manifest["name"],
            manifest,
            self.harness.name,
            include_internal,
            plugin_mode=True)
        if hooks_config:
            jsonio.write_json(output / "hooks.json", hooks_config)
