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
such as compute access or the session journal. Only the units that use a
service get its guidance.

- An agent declares the services it uses in its frontmatter, such as
  `services: [compute, journal]`. An agent that leaves `services` out uses
  none: a shell alone doesn't mean the agent runs compute or experiments, and
  every agent that got the guidance without using it would pay for it on
  every dispatch.
- A skill, and the agent twin built from it, may declare `services` too, and
  the list is the whole answer (`services: []` opts out of everything). A
  skill that leaves it out gets every service its tools can use.

Declaring a service the unit's tools cannot use, or one that does not
exist, fails the build.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from framework import utils


@dataclasses.dataclass(frozen=True)
class Service:
    """One shared service and the tools a unit needs to use it."""

    name: str
    requires_tools: frozenset[str]


SERVICES: dict[str, Service] = {
    # Every compute command is a `{{runtime}} compute ...` shell call.
    "compute": Service("compute", frozenset({"shell"})),
    # The run's experiment journal, written with `{{runtime}} journal ...`;
    # for units that form and test hypotheses, not lookups or bookkeeping.
    "journal": Service("journal", frozenset({"shell"})),
}


def _unit_tools(unit: dict[str, Any], kind: str) -> set[str] | None:
    """The tools `unit` lists, or None for a skill that lists none.

    A skill that omits `tools` may use every tool, unlike an agent, for which
    an empty list grants none.
    """
    tools = unit.get("tools") or []
    if kind == "skill" and not tools:
        return None
    return set(tools)


def has_shell(unit: dict[str, Any], kind: str) -> bool:
    """Whether `unit` has a shell; a skill that lists no tools has one."""
    tools = _unit_tools(unit, kind)
    return tools is None or "shell" in tools


def resolve(unit: dict[str, Any], kind: str) -> frozenset[str]:
    """The services `unit` uses.

    `kind` is "skill" or "agent". A declared `services` list is returned as
    is. Otherwise an agent uses none, and a skill gets every service the
    tools it lists can use: all of them if it lists none. This holds on a
    harness that can't enforce a skill's `tools` too, since a skill that
    leaves a tool out isn't written to use it.
    """
    if "services" in unit:
        return frozenset(unit["services"])
    if kind != "skill":
        return frozenset()
    tools = _unit_tools(unit, kind)
    return frozenset(name for name, service in SERVICES.items()
                     if tools is None or service.requires_tools <= tools)


def reaches(manifest: dict[str, Any], unit: dict[str, Any], kind: str,
            service: str) -> bool:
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
        if service in resolve(current, current_kind):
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
    tools = _unit_tools(unit, kind)
    if tools is None:
        return
    for name in declared:
        missing = SERVICES[name].requires_tools - tools
        if missing:
            raise utils.TpuAgentSuiteError(
                f"{label} declares service {name!r}, which needs the"
                f" {', '.join(sorted(missing))} tool; add it to `tools` or"
                " drop the service")
