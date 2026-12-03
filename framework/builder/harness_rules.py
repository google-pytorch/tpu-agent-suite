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
"""Build rules every harness shares.

What differs by harness (tool names, agent file headers, how one agent calls
another and waits on it) lives in each harness's `build.py`. This module
holds what is common: the shell timeouts and subagent limits every harness
has to allow, resolving and mapping an agent's tools, the delegation
contract's checks and shared wording, which call the harness for the rest,
and the helpers every `build.py` uses (MCP config, the default prompt).
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any

from framework import harnesses, jsonio, utils
from framework.builder import package_checks, package_loader
from framework.harnesses import base

# Delegates a single session may run at once. A parent waiting on its child
# still holds a slot, so a nested chain needs one slot per level, and
# delegates running side by side need one slot each.
MAX_CONCURRENT_DELEGATES = 20

# Longest `compute run --timeout` a package prompt may ask for, in seconds.
# A synchronous run holds the shell call open for its whole duration, so the
# harness's shell timeout has to outlast it.
MAX_SYNC_COMPUTE_TIMEOUT_S = 3600

# Margin over the run's own timeout for staging inputs, pulling outputs, and
# the run reporting its own timeout before the shell kills it.
SHELL_TIMEOUT_HEADROOM_S = 300

# How long a harness shell call must be allowed to stay open.
SHELL_TIMEOUT_MS = (MAX_SYNC_COMPUTE_TIMEOUT_S +
                    SHELL_TIMEOUT_HEADROOM_S) * 1000

# The limits above, as each harness's install spec receives them to write
# into the harness's own settings (`HarnessInstall.spec`).
LIMITS = base.HarnessLimits(
    max_delegation_depth=package_checks.MAX_DELEGATION_DEPTH,
    max_concurrent_delegates=MAX_CONCURRENT_DELEGATES,
    shell_timeout_ms=SHELL_TIMEOUT_MS,
)


def resolve_agent_tools(
    agent: dict[str, Any],
    declared_tools: dict[str, dict[str, Any]],
    include_internal: bool,
) -> list[dict[str, Any]]:
    """Resolve tool metadata for an agent, filtering internal tools with warnings if unrequested."""
    resolved: list[dict[str, Any]] = []
    agent_name = agent.get("name", "unnamed")
    for tool_name in agent.get("tools", []):
        tool = package_checks.validate_agent_tool(tool_name, declared_tools,
                                                  agent_name)
        if package_loader.excluded_internal(tool, include_internal):
            print(
                f"WARNING: Skipping internal tool '{tool_name}' for agent"
                f" '{agent['name']}' (use --include-internal to include).",
                file=sys.stderr,
            )
            continue
        resolved.append(tool)
    return resolved


def is_root_agent(manifest: dict[str, Any], agent: dict[str, Any]) -> bool:
    """Report whether `agent` is a skill's twin, the agent a run starts from.

    A skill that delegates is also built as an agent of the same name
    (`--agent <skill>`), and that is how the eval launches the root: its
    idleness is what ends a headless run, so it alone carries the heartbeat
    and the tool to arm it.
    """
    return any(skill["name"] == agent["name"]
               for skill in manifest.get("skills", []))


# The delegation mechanism other than a tool name, as defined in
# `harnesses.base`.
DELEGATION_NONE = base.DELEGATION_NONE


def delegation_tool_for(harness: str, delegates: list[str]) -> str:
    """Return the tool that performs a delegation on `harness`.

    Empty when nothing is delegated. Raises when work *is* routed to an agent
    but the harness declares no mechanism (`HarnessBuild.delegation_tool`):
    shipping that package produces instructions the runtime cannot honor,
    and the model's remaining move is to read the agent's definition and run
    it inline -- which silently collapses the isolation the delegation
    existed to provide. Failing the build is cheaper than discovering it in
    a transcript.
    """
    if not delegates:
        return ""
    adaptor = harnesses.get(harness)
    tool = adaptor.build.delegation_tool if adaptor is not None else ""
    if not tool:
        raise utils.TpuAgentSuiteError(
            f"harness {harness} has no delegation mechanism declared, but"
            f" delegation to {sorted(delegates)} was requested; add its"
            " `delegate` entry to tool-mappings.json or drop the routing")
    return tool


def delegation_mechanism_lines(harness: str,
                               delegates: list[str],
                               *,
                               root: bool = False,
                               shell: bool = True) -> str:
    """Render the contract line naming *how* to delegate, not just to whom.

    `root` marks the agent whose idleness ends a headless run (the skill, on
    Antigravity); `shell` says whether the agent has a shell.

    Naming targets alone leaves the mechanism to be guessed, and the guess that
    costs the most is doing the work inline: it looks like progress, produces a
    plausible answer, and quietly spends the orchestrator's context on output
    that was supposed to stay behind an agent boundary.

    How to wait is the second guess, and the right answer differs by harness,
    so the harness states it (`HarnessBuild.delegation_lines`): a skill body
    is compiled for every harness and cannot know which one it is on.
    """
    tool = delegation_tool_for(harness, delegates)
    if not tool:
        return ""
    if tool == DELEGATION_NONE:
        return ("\n- This harness runs every agent in one context: there is no"
                " subagent to call. Adopt each persona's contract yourself,"
                " in sequence.")
    how = (f"\n- Delegate by calling the `{tool}` tool. Reading an agent's"
           " definition and following it yourself is not delegation: it"
           " discards the isolation delegating exists to provide, and is"
           " never the fallback when the call seems unavailable.")
    return how + harnesses.require(harness).build.delegation_lines(
        tool, root=root, shell=shell)


def map_agent_tools(
    resolved_tools: list[dict[str, Any]],
    tool_map: dict[str, list[str]],
) -> list[str]:
    """Map an agent's resolved tools into one harness's native vocabulary.

    Order is the declaration order of the agent's tools, de-duplicated: a
    harness config is easier to review when it does not reshuffle between
    builds. Script and MCP tools pass through under their own names.
    """
    tools: list[str] = []
    for tool in resolved_tools:
        if tool["category"] == "native":
            for native in tool_map.get(tool["name"], [tool["name"]]):
                if native not in tools:
                    tools.append(native)
        elif tool["category"] in ("script", "mcp"):
            if tool["name"] not in tools:
                tools.append(tool["name"])
    return tools


def write_mcp_config(path: pathlib.Path, manifest: dict[str, Any],
                     include_internal: bool) -> None:
    """Write the package's MCP servers to `path`, if a build ships any.

    Every harness reads the same `mcpServers` block; only where it lives
    differs.
    """
    mcp_configs: dict[str, Any] = {}
    for mcp in manifest.get("mcp_servers", []):
        if package_loader.excluded_internal(mcp, include_internal):
            continue
        mcp_configs[mcp["name"]] = {
            "command": mcp["command"],
            "args": mcp.get("args", []),
            "env": mcp.get("env", {}),
        }
    if mcp_configs:
        jsonio.write_json(path, {"mcpServers": mcp_configs})


DEFAULT_PROMPT_FILE = "default-prompt.md"


def default_prompt(package_dir: pathlib.Path) -> str:
    """The prompt a harness offers a new user, from `default-prompt.md`.

    Build input, not shipped content: it names what the package is for in one
    line a user can run as written.
    """
    path = package_dir / DEFAULT_PROMPT_FILE
    if not path.is_file():
        return "Run this workflow."
    text = " ".join(path.read_text(encoding="utf-8").split())
    return text or "Run this workflow."


def package_author(manifest: dict[str, Any]) -> str:
    """Return the manifest's author display name with a consistent fallback."""
    return str(manifest.get("author", "TPU agent suite framework"))


def write_event_hooks(path: pathlib.Path,
                      desc: str,
                      hooks_config: dict[str, Any],
                      *,
                      omit_wildcard_matcher: bool = False) -> None:
    """Write `{description, hooks: {event: [groups]}}` flattened hook manifest."""
    events: dict[str, list[dict[str, Any]]] = {}
    for hook_name in sorted(hooks_config):
        for event, groups in sorted(hooks_config[hook_name].items()):
            for group in groups:
                events.setdefault(event, []).append({
                    k: v
                    for k, v in group.items() if not (
                        omit_wildcard_matcher and k == "matcher" and v == "*")
                })
    jsonio.write_json(path, {"description": desc, "hooks": events})


def marketplace_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Build a single-plugin marketplace manifest document for `manifest`."""
    desc = manifest["description"]
    return {
        "name":
        f"{manifest['name']}-marketplace",
        "metadata": {
            "description": desc
        },
        "owner": {
            "name": package_author(manifest)
        },
        "plugins": [{
            "name": manifest["name"],
            "source": "./",
            "description": desc,
            "version": manifest["version"]
        }],
    }
