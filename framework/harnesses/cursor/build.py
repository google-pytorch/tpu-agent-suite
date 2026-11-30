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
"""Cursor: how a package is built for it.

Cursor runs one context, so a build is a single rules file
(`.cursor/rules/<package>.mdc`) that inlines every agent as a persona, plus
skills, MCP and hook config under `.cursor/`. Build-time only: imports the
build tooling, and distributions leave it out.
"""

from __future__ import annotations

import pathlib
from typing import Any

from framework import jsonio
from framework.builder import harness_rules, hook_config, prompt_contracts
from framework.harnesses import base

Path = pathlib.Path


class CursorBuild(base.HarnessBuild):
    """How a package is built for Cursor."""

    # `translate` inlines each agent into one rules file as a persona, so
    # there is no subagent to call. The `delegate` mapping still lists a tool
    # for Cursor; that tool is for intercepting a call this build never emits.
    delegation_tool = base.DELEGATION_NONE

    def translate(
        self,
        package_dir: Path,
        output: Path,
        manifest: dict[str, Any],
        target: dict[str, Any],
        include_internal: bool = False,
    ) -> None:
        """Write Cursor rules, skills, and MCP and hook configurations."""
        prompt_contracts.write_skill_documents(output / "skills", package_dir,
                                               manifest, target)

        # Generate consolidated Cursor rule (.mdc)
        rules_dir = output / ".cursor" / "rules"
        rules_dir.mkdir(parents=True, exist_ok=True)

        rule_content = [
            "---",
            f'description: "{manifest["description"]}"',
            'globs: "*"',
            "alwaysApply: true",
            "---",
            "",
            f"# {manifest.get('display_name', manifest['name'])}"
            " Workflow Rules",
            "",
            # Cursor runs one context, so a skill that delegates needs the
            # agents it names in that context with it. A skill that does not
            # delegate is served from `.cursor/skills` like any other.
            *[
                prompt_contracts.skill_document(package_dir, manifest, target,
                                                skill)
                for skill in manifest["skills"] if skill["delegates"]
            ],
            "",
            "## Agent Personas & Execution Contracts",
            "",
        ]

        for agent in manifest["agents"]:
            rule_content.append(f"### Persona: {agent['name']}")
            rule_content.append(
                prompt_contracts.agent_prompt(package_dir, manifest, target,
                                              agent))
            rule_content.append("")

        (rules_dir / f"{manifest['name']}.mdc").write_text(
            "\n".join(rule_content), encoding="utf-8")

        harness_rules.write_mcp_config(output / ".cursor" / "mcp.json",
                                       manifest, include_internal)

        hooks_config = hook_config.build_harness_hooks_config(
            manifest["name"], manifest, self.harness.name, include_internal)
        if hooks_config:
            events: dict[str, list[dict[str, Any]]] = {}
            for hook_name in sorted(hooks_config):
                for event, groups in sorted(hooks_config[hook_name].items()):
                    for group in groups:
                        for entry in group["hooks"]:
                            events.setdefault(event, []).append({
                                "type":
                                "command",
                                "command":
                                entry["command"],
                                "timeout":
                                entry["timeout"],
                                "matcher":
                                group["matcher"],
                            })
            jsonio.write_json(output / ".cursor" / "hooks.json", {
                "version": 1,
                "hooks": events
            })
