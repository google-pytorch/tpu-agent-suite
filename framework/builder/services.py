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
"""Shared services: runtime capabilities a skill or agent opts into.

A service is something the runtime offers that only some prose units use,
such as compute access. Only the units that use a service get its guidance.

A unit opts in one of two ways:

- It declares `services` in its frontmatter. The list is the whole answer:
  `services: []` opts a unit with a shell out of everything.
- It leaves `services` out, and gets every service its tools can use.

Declaring a service the unit's tools cannot use, or one that does not
exist, fails the build.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from framework import harnesses, utils


@dataclasses.dataclass(frozen=True)
class Service:
    """One shared service and the tools a unit needs to use it."""

    name: str
    requires_tools: frozenset[str]


SERVICES: dict[str, Service] = {
    # Every compute command is a `{{runtime}} compute ...` shell call.
    "compute": Service("compute", frozenset({"shell"})),
}


def _skill_tools(skill: dict[str, Any]) -> set[str] | None:
    """The tools a skill declares, or None when it leaves them unrestricted.

    A skill that omits `tools` may use every tool, unlike an agent, for which
    an empty list grants none.
    """
    return set(skill["tools"]) if skill.get("tools") else None


def _can_use(service: Service, tools: set[str] | None) -> bool:
    return tools is None or service.requires_tools <= tools


def resolve(unit: dict[str, Any],
            kind: str,
            harness: str | None = None) -> frozenset[str]:
    """The services `unit` uses.

    `kind` is "skill" or "agent". A declared `services` list is returned as
    is. Otherwise the unit gets every service its tools can use. For a skill,
    that includes a harness that cannot limit a skill's tools (no
    `skill_tool_limits`), since the tools are all there anyway.
    """
    if "services" in unit:
        return frozenset(unit["services"])
    if kind == "skill":
        tools = _skill_tools(unit)
        adaptor = harnesses.get(harness) if harness else None
        if adaptor is not None and not adaptor.capabilities.skill_tool_limits:
            tools = None
    else:
        tools = set(unit.get("tools") or [])
    return frozenset(name for name, service in SERVICES.items()
                     if _can_use(service, tools))


def reaches(manifest: dict[str, Any],
            unit: dict[str, Any],
            kind: str,
            service: str,
            harness: str | None = None) -> bool:
    """Whether `unit`, or anything it delegates to, uses `service`.

    Follows `delegates` transitively. A name that is a skill is resolved as
    the skill rather than as the agent built from it.
    """
    skills = {skill["name"]: skill for skill in manifest.get("skills", [])}
    agents = {agent["name"]: agent for agent in manifest.get("agents", [])}
    pending = [(unit, kind)]
    seen: set[str] = set()
    while pending:
        current, current_kind = pending.pop()
        if current["name"] in seen:
            continue
        seen.add(current["name"])
        if service in resolve(current, current_kind, harness):
            return True
        for name in current.get("delegates", []):
            if name in skills:
                pending.append((skills[name], "skill"))
            elif name in agents:
                pending.append((agents[name], "agent"))
    return False


def check_declared(unit: dict[str, Any], kind: str) -> None:
    """Fail when `unit` declares services it cannot use or that do nothing."""
    label = f"{kind} {unit['name']}"
    # A skill that delegates to nothing gets no contract: it runs with the
    # guidance of whoever loaded it, so a declaration there would do nothing.
    if kind == "skill" and "services" in unit and not unit.get("delegates"):
        raise utils.TpuAgentSuiteError(
            f"{label} declares `services` but delegates to nothing, so it"
            " gets no contract to add them to; drop `services`")
    declared = unit.get("services") or []
    if len(declared) != len(set(declared)):
        raise utils.TpuAgentSuiteError(
            f"{label} lists a service more than once: {declared}")
    unknown = sorted(set(declared) - set(SERVICES))
    if unknown:
        raise utils.TpuAgentSuiteError(
            f"{label} declares unknown services {unknown}; known services:"
            f" {sorted(SERVICES)}")
    tools = _skill_tools(unit) if kind == "skill" else set(
        unit.get("tools") or [])
    if tools is None:
        return
    for name in declared:
        missing = SERVICES[name].requires_tools - tools
        if missing:
            raise utils.TpuAgentSuiteError(
                f"{label} declares service {name!r}, which needs the"
                f" {', '.join(sorted(missing))} tool; add it to `tools` or"
                " drop the service")
