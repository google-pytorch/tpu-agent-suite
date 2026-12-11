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
"""Claude Code: how a package is built for it.

A build is a plugin (`.claude-plugin/`, `skills/`, `agents/`) plus the same
skills and agents in a project layout under `project/`. Agents are Markdown
with YAML frontmatter. Build-time only: imports the build tooling, and
distributions leave it out.
"""

from __future__ import annotations

import pathlib
from typing import Any

from framework import jsonio
from framework.builder import (harness_rules, hook_config, package_loader,
                               prompt_contracts)
from framework.harnesses import base

Path = pathlib.Path


class ClaudeCodeBuild(base.HarnessBuild):
    """How a package is built for Claude Code."""

    # Enforced by the skill-tools hook, which limits the main thread only.
    # These are always allowed, whatever a skill's `tools` list says. None of
    # them run commands or edit files.
    skill_always_allowed_tools = (
        "delegate",
        "Skill",
        "ToolSearch",
        "TodoWrite",
        "TaskCreate",
        "TaskGet",
        "TaskList",
        "TaskUpdate",
        "TaskOutput",
    )

    ask_user_question_tool = "AskUserQuestion"

    def frontmatter(self, agent: dict[str, Any],
                    resolved_tools: list[dict[str, Any]],
                    tool_map: dict[str, list[str]]) -> str:
        """An agent's YAML frontmatter, with mapped native and custom tools."""
        tools = harness_rules.map_agent_tools(resolved_tools, tool_map)

        if agent.get("delegates"):
            tools.append(self.delegation_tool)

        # Claude Code reads effort from the agent's own file; the Agent tool
        # has no per-call effort.
        optional = (f"effort: {agent['effort']}\n" if agent.get("effort")
                    and self.harness.capabilities.effort else "")
        return ("---\n"
                f"name: {agent['name']}\n"
                f"description: {agent['description']}\n"
                f"tools: {', '.join(tools)}\n"
                f"{optional}"
                "background: false\n"
                "---\n\n")

    def translate(
        self,
        package_dir: Path,
        output: Path,
        manifest: dict[str, Any],
        target: dict[str, Any],
        include_internal: bool = False,
    ) -> None:
        """Write the plugin and project layouts."""
        declared_tools = package_loader.get_declared_tools(
            package_dir, manifest)
        tool_map = self.tool_map()
        plugin = output / ".claude-plugin"
        jsonio.write_json(
            plugin / "plugin.json",
            {
                "name": manifest["name"],
                "displayName": manifest.get("display_name", manifest["name"]),
                "version": manifest["version"],
                "description": manifest["description"],
                "license": manifest.get("license", "Apache-2.0"),
                "author": {
                    "name": harness_rules.package_author(manifest)
                },
            },
        )
        jsonio.write_json(plugin / "marketplace.json",
                          harness_rules.marketplace_manifest(manifest))

        plugin_agent_prefix = f"{manifest['name']}:"

        # Write plugin skill and standalone project skill
        prompt_contracts.write_skill_documents(output / "skills", package_dir,
                                               manifest, target,
                                               plugin_agent_prefix)
        prompt_contracts.write_skill_documents(output / "project" / "skills",
                                               package_dir, manifest, target)

        # Write plugin agents and project agents
        for agent in manifest["agents"]:
            resolved_tools = harness_rules.resolve_agent_tools(
                agent, declared_tools, include_internal)
            fm = self.frontmatter(agent, resolved_tools, tool_map)
            path = output / "agents" / f"{agent['name']}.md"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                fm + prompt_contracts.agent_prompt(
                    package_dir, manifest, target, agent, plugin_agent_prefix),
                encoding="utf-8",
            )

            project_agent = (output / "project" / "agents" /
                             f"{agent['name']}.md")
            project_agent.parent.mkdir(parents=True, exist_ok=True)
            project_agent.write_text(
                fm + prompt_contracts.agent_prompt(package_dir, manifest,
                                                   target, agent),
                encoding="utf-8",
            )

        # Export MCP server configurations if declared
        harness_rules.write_mcp_config(output / ".claude-plugin" / "mcp.json",
                                       manifest, include_internal)

        project_hooks = hook_config.build_harness_hooks_config(
            manifest["name"], manifest, self.harness.name, include_internal)
        plugin_hooks = hook_config.build_harness_hooks_config(
            manifest["name"],
            manifest,
            self.harness.name,
            include_internal,
            plugin_mode=True)
        if project_hooks:
            jsonio.write_json(output / ".claude-plugin" / "hooks.json",
                              project_hooks)
            jsonio.write_json(output / "project" / "hooks.json", project_hooks)
            harness_rules.write_event_hooks(output / "hooks" / "hooks.json",
                                            manifest["description"],
                                            plugin_hooks)
