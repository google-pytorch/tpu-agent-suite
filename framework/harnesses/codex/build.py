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
"""Codex: how a package is built for it.

A build is a Codex plugin (`.codex-plugin/`, `skills/`) plus one TOML file
per agent, with a sandbox mode and approval policy derived from the agent's
tools. Build-time only: imports the build tooling, and distributions leave it
out.
"""

from __future__ import annotations

import pathlib
from typing import Any

from framework import jsonio
from framework.builder import (harness_rules, hook_config, package_loader,
                               prompt_contracts)
from framework.harnesses import base

Path = pathlib.Path


def toml_basic_string(value: str) -> str:
    """Escape a value for a TOML basic (double-quoted) string."""
    return (value.replace("\\", "\\\\").replace('"', '\\"').replace(
        "\n", "\\n").replace("\r", "\\r").replace("\t", "\\t"))


def toml_multiline_string(value: str) -> str:
    r"""Escape a value for a TOML multi-line basic string.

    Prompts are authored as markdown and routinely contain backslashes -- an
    escaped paren such as `1\)` carried over from the source package is
    enough. TOML reads `\` as the start of an escape sequence, so an
    unescaped prompt produces an agent config that does not parse at all.
    Backslashes are doubled first, then any run of three double quotes that
    would otherwise terminate the literal early.
    """
    return value.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')


def sandbox_mode(resolved_tools: list[dict[str, Any]]) -> str:
    """Determine Codex sandbox mode based on action_levels of resolved tools."""
    has_host_or_exec = any(
        t.get("action_level", {}).get("scope") == "host"
        or t.get("action_level", {}).get("effect") == "execute"
        or t.get("name") == "shell" for t in resolved_tools)
    if has_host_or_exec:
        return "danger-full-access"

    has_workspace_write = any(
        (t.get("action_level", {}).get("scope") == "workspace"
         and t.get("action_level", {}).get("effect") in ("write", "delete"))
        or t.get("name") in ("write", "edit") for t in resolved_tools)
    if has_workspace_write:
        return "workspace-write"

    return "read-only"


def approval_policy(resolved_tools: list[dict[str, Any]]) -> str:
    """Determine Codex's interactive approval policy from tool action levels."""
    if any(
            t.get("action_level", {}).get("approval") == "always"
            for t in resolved_tools):
        return "untrusted"
    if any(
            t.get("action_level", {}).get("approval") == "on-demand"
            for t in resolved_tools):
        return "on-request"
    return "never"


class CodexBuild(base.HarnessBuild):
    """How a package is built for Codex."""

    def delegation_lines(self, tool: str, *, root: bool, shell: bool) -> str:
        """The call returns a handle; `wait_agent` waits for the result.

        Ending the turn early aborts the subagent, so the agent waits in the
        turn rather than idling.
        """
        del root, shell
        return (
            f"\n- `{tool}` returns a handle, not a result: call `wait_agent`"
            ' (repeating on `"timed_out": true`) until the subagent finishes;'
            " ending your turn early aborts it."
            "\n- If the subagent limit is reached, wait for one to finish (and"
            " call `close_agent` if available) before retrying." +
            base.DELEGATION_WHOLE_PIECES_LINE)

    def translate(
        self,
        package_dir: Path,
        output: Path,
        manifest: dict[str, Any],
        target: dict[str, Any],
        include_internal: bool = False,
    ) -> None:
        """Write the plugin and agents layouts."""
        declared_tools = package_loader.get_declared_tools(
            package_dir, manifest)
        project_hooks = hook_config.build_harness_hooks_config(
            manifest["name"], manifest, self.harness.name, include_internal)
        plugin_hooks = hook_config.build_harness_hooks_config(
            manifest["name"],
            manifest,
            self.harness.name,
            include_internal,
            plugin_mode=True)
        plugin = output / ".codex-plugin"
        author_name = harness_rules.package_author(manifest)
        plugin_manifest: dict[str, Any] = {
            "name": manifest["name"],
            "version": manifest["version"],
            "description": manifest["description"],
            "author": {
                "name": author_name
            },
            "skills": "./skills/",
            "interface": {
                "displayName": manifest.get("display_name", manifest["name"]),
                "shortDescription": manifest["description"][:80],
                "longDescription": manifest["description"],
                "developerName": author_name,
                "category": "Productivity",
                "capabilities": ["Interactive", "Write"],
                "defaultPrompt":
                [harness_rules.default_prompt(package_dir)[:128]],
            },
        }
        # Codex defaults to `hooks/hooks.json` at the plugin root, which here
        # holds the package's own hook scripts. Declaring the path keeps the
        # generated file beside the rest of the generated plugin config.
        if plugin_hooks:
            plugin_manifest["hooks"] = "./.codex-plugin/hooks.json"
        jsonio.write_json(plugin / "plugin.json", plugin_manifest)
        jsonio.write_json(output / ".agents" / "plugins" / "marketplace.json",
                          harness_rules.marketplace_manifest(manifest))

        prompt_contracts.write_skill_documents(output / "skills", package_dir,
                                               manifest, target)

        for agent in manifest["agents"]:
            resolved_tools = harness_rules.resolve_agent_tools(
                agent, declared_tools, include_internal)
            config = output / "agents" / f"{agent['name']}.toml"
            config.parent.mkdir(parents=True, exist_ok=True)
            prompt = toml_multiline_string(
                prompt_contracts.agent_prompt(package_dir, manifest, target,
                                              agent))
            sandbox = sandbox_mode(resolved_tools)
            approval = approval_policy(resolved_tools)
            config.write_text(
                f'name = "{toml_basic_string(agent["name"])}"\n'
                f'description = "{toml_basic_string(agent["description"])}"\n'
                f'sandbox_mode = "{sandbox}"\n'
                f'approval_policy = "{approval}"\n'
                f'developer_instructions = """\n{prompt}\n"""\n',
                encoding="utf-8",
            )

        if project_hooks:
            harness_rules.write_event_hooks(plugin / "hooks.json",
                                            manifest["description"],
                                            plugin_hooks,
                                            omit_wildcard_matcher=True)
            harness_rules.write_event_hooks(output / ".codex" / "hooks.json",
                                            manifest["description"],
                                            project_hooks,
                                            omit_wildcard_matcher=True)
