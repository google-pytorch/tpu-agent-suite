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
"""Builds the contract appended to agent prompts and skills.

The text is in `framework/prompts/contract.md`. This module picks the blocks a
unit gets and fills in their values, both from `contract_inputs`.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Any, Callable

from framework import (compute, frontmatter, harnesses, journal, jsonio, paths,
                       prompt_text, utils)
from framework.builder import (harness_rules, hook_config, package_loader,
                               services, tokens)

Path = pathlib.Path

# Harness names are tags too; a unit has exactly one of them.
HARNESS_TAGS = frozenset(harnesses.names())


def _delegation_coverage(document: prompt_text.Document) -> list[str]:
    """Each harness with subagents needs a block saying how to delegate."""
    missing = [
        name for name in sorted(HARNESS_TAGS)
        if harnesses.require(name).capabilities.subagents and not any(
            {"delegates", name} <= block.tags for block in document.blocks)
    ]
    if not missing:
        return []
    return [
        f"{document.source}: no `requires: delegates, <harness>` block for"
        f" {', '.join(missing)}; each harness with subagents needs one"
    ]


def skill_frontmatter(name: str, description: str) -> str:
    """Generate YAML frontmatter for a skill."""
    escaped = description.replace('"', "'")
    return f'---\nname: {name}\ndescription: "{escaped}"\n---\n\n'


def load_produces_schema(
    package_dir: Path | None,
    produces: str | None,
) -> dict[str, Any] | None:
    """Load an agent's produces schema, or None if it cannot be read."""
    if not package_dir or not produces:
        return None
    path = Path(package_dir) / produces
    if not path.is_file():
        return None
    try:
        schema = jsonio.load_json(path)
    except (utils.TpuAgentSuiteError, ValueError):
        return None
    return schema if isinstance(schema, dict) else None


def result_facts(
        schema: dict[str, Any] | None) -> tuple[list[str], list[str], bool]:
    """Read what an agent's result must contain from its produces schema.

    Returns three things:
    - the statuses the result may have;
    - one line per status that requires fields, listing those fields;
    - whether a `completed` result must include an artifact. This is True
      only when the runtime actually checks it.
    """
    statuses: list[str] = []
    payload_rules: dict[str, Any] = {}
    declares_artifacts = False
    if schema:
        properties = schema.get("properties", {})
        declares_artifacts = isinstance(properties,
                                        dict) and "artifacts" in properties
        status_prop = properties.get("status", {}) if isinstance(
            properties, dict) else {}
        if isinstance(status_prop, dict) and isinstance(
                status_prop.get("enum"), list):
            statuses = [str(value) for value in status_prop["enum"]]
        if isinstance(schema.get("status_requires"), dict):
            payload_rules = schema["status_requires"]
            # A status named only in `status_requires` is still allowed.
            statuses += [
                str(status) for status in payload_rules
                if str(status) not in statuses
            ]

    rules = [
        f"  - `{status}`: " + ", ".join(f"`{field}`" for field in fields)
        for status, fields in payload_rules.items()
        if isinstance(fields, list) and fields
    ]
    completed_needs_artifact = (not payload_rules and declares_artifacts
                                and "completed" in statuses)
    return statuses, rules, completed_needs_artifact


def delegation_payloads(
    manifest: dict[str, Any],
    delegates: list[str],
    package_dir: Path | None = None,
    agent_prefix: str = "",
) -> str:
    """Each delegate's request shape, grouped by `accepts` schema."""
    all_agents = package_loader.get_manifest_agent_map(manifest)
    groups: dict[str, list[str]] = {}
    for d in delegates:
        clean_name = (d[len(agent_prefix):]
                      if agent_prefix and d.startswith(agent_prefix) else d)
        agent_obj = all_agents.get(d) or all_agents.get(clean_name)
        if not agent_obj:
            continue
        accepts = agent_obj.get("accepts")
        if accepts:
            groups.setdefault(accepts, []).append(d)

    lines: list[str] = []
    for schema_path, targets in groups.items():
        example = utils.load_schema_example(package_dir, schema_path)
        targets_str = ", ".join(f"`{t}`" for t in targets)
        lines.append(f"- Targets: {targets_str} (`{schema_path}`):")
        if example is not None:
            lines.append("```json")
            lines.append(json.dumps(example, indent=2))
            lines.append("```")
        lines.append("")
    return "\n".join(lines).strip()


def compute_backends() -> str:
    """One line per registered compute backend and its flags.

    Read from the registry, so the contract never names a backend the build
    doesn't have.
    """
    required = compute.describe_required_flags()
    lines = []
    for name, flags in compute.describe_backends().items():
        needed = required.get(name, set())
        rendered = " ".join(f"`{flag} <value>`" +
                            ("" if flag in needed else " (optional)")
                            for flag in flags)
        lines.append(
            f"- `{name}`: {rendered or '(no backend-specific flags)'}")
    return "\n".join(lines)


def _has_shell(unit: dict[str, Any], kind: str) -> bool:
    """Whether the unit has a shell; a skill that lists no tools has one."""
    if kind == "skill":
        return not unit.get("tools") or "shell" in unit["tools"]
    return "shell" in (unit.get("tools") or [])


@dataclasses.dataclass(frozen=True)
class _Unit:
    """A skill or agent, and what its contract is built from."""

    manifest: dict[str, Any]
    unit: dict[str, Any]
    kind: str
    harness: str
    delegates: list[str]
    produces: str
    statuses: list[str]
    status_rules: list[str]
    completed_needs_artifact: bool
    example: Any
    payloads: str
    uses_compute: bool
    root: bool
    runtime: str
    package_tag: str
    package_path: str
    idle_limit_s: int | None


def _read_unit(
    manifest: dict[str, Any],
    unit: dict[str, Any],
    kind: str,
    harness: str,
    package_dir: Path | None = None,
    agent_prefix: str = "",
) -> _Unit:
    """Read everything the contract's tags and values need, once."""
    delegates = [agent_prefix + name for name in unit.get("delegates", [])]
    produces = unit.get("produces") or ""
    statuses, status_rules, completed_needs_artifact = result_facts(
        load_produces_schema(package_dir, produces))
    services_used = (services.resolve(unit, "skill", harness)
                     if kind == "skill" else services.resolve(unit, "agent"))
    uses_compute = "compute" in services_used
    # Like a harness that can't delegate: compute guidance this build can't
    # back is an error, not text.
    if uses_compute and not compute.describe_backends():
        raise utils.TpuAgentSuiteError(
            f"{kind} {unit['name']!r} uses compute, but this build registers"
            " no compute backends")
    package_tag, package_path, runtime = tokens.package_runtime_paths(manifest)
    adaptor = harnesses.get(harness)
    return _Unit(
        manifest=manifest,
        unit=unit,
        kind=kind,
        harness=harness,
        delegates=delegates,
        produces=produces,
        statuses=statuses,
        status_rules=status_rules,
        completed_needs_artifact=completed_needs_artifact,
        example=(utils.load_schema_example(package_dir, produces)
                 if produces else None),
        payloads=delegation_payloads(manifest, delegates, package_dir,
                                     agent_prefix),
        uses_compute=uses_compute,
        # A skill, or a skill's agent twin, is where the run starts.
        root=kind == "skill" or harness_rules.is_root_agent(manifest, unit),
        runtime=runtime,
        package_tag=package_tag,
        package_path=package_path,
        idle_limit_s=(
            adaptor.capabilities.run_modes.headless_idle_root_timeout_s
            if adaptor is not None else None),
    )


def _is_agent(u: _Unit) -> bool:
    return u.kind == "agent"


def _has_subagents(u: _Unit) -> bool:
    adaptor = harnesses.get(u.harness)
    return adaptor is not None and adaptor.capabilities.subagents


# Every tag contract.md may use, and when a unit has it.
_TAGS: dict[str, Callable[[_Unit], bool]] = {
    "agent":
    _is_agent,
    "skill":
    lambda u: u.kind == "skill",
    # Same condition under which antigravity/build.py grants `schedule`.
    "heartbeat":
    lambda u: u.root and u.idle_limit_s is not None,
    "shell":
    lambda u: _has_shell(u.unit, u.kind),
    "delegates":
    lambda u: bool(u.delegates),
    "payloads":
    lambda u: bool(u.payloads),
    "subagents":
    _has_subagents,
    "compute":
    lambda u: u.uses_compute,
    # Covers the skill's whole delegation tree.
    "reaches-compute":
    lambda u: u.kind == "skill" and services.reaches(
        u.manifest, u.unit, "skill", "compute", u.harness),
    "accepts":
    lambda u: _is_agent(u) and bool(u.unit.get("accepts")),
    "produces":
    lambda u: _is_agent(u) and bool(u.produces),
    "statuses":
    lambda u: _is_agent(u) and bool(u.statuses),
    "status-rules":
    lambda u: _is_agent(u) and bool(u.status_rules),
    "completed-needs-artifact":
    lambda u: _is_agent(u) and u.completed_needs_artifact,
    "result-example":
    lambda u: _is_agent(u) and u.example is not None,
    **{
        name: (lambda u, name=name: u.harness == name)
        for name in sorted(HARNESS_TAGS)
    },
}

# Every value contract.md may use, and how it is worked out.
_VALUES: dict[str, Callable[[_Unit], str]] = {
    "unit_name":
    lambda u: u.unit["name"],
    "runtime":
    lambda u: u.runtime,
    "package_tag":
    lambda u: u.package_tag,
    "runs_home":
    lambda u: paths.RUNS_HOME_SPELLING,
    "home":
    lambda u: paths.TPU_AGENT_SUITE_HOME_SPELLING,
    "environment_file":
    lambda u: paths.ENVIRONMENT_FILE,
    "delegate_tool":
    lambda u: harness_rules.delegation_tool_for(u.harness, u.delegates),
    # The root's heartbeat wakes it at half the harness's idle limit.
    "heartbeat_s":
    lambda u: str(u.idle_limit_s // 2) if u.idle_limit_s else "",
    "idle_limit_min":
    lambda u: str(u.idle_limit_s // 60) if u.idle_limit_s else "",
    "delegates":
    lambda u: ", ".join(u.delegates) or "none",
    "delegation_payloads":
    lambda u: u.payloads,
    "produces":
    lambda u: u.produces,
    "result_example":
    lambda u: json.dumps(u.example, indent=2) if u.example is not None else "",
    "statuses":
    lambda u: ", ".join(f"`{status}`" for status in u.statuses),
    "status_rules":
    lambda u: "\n".join(u.status_rules),
    "journal_file":
    lambda u: journal.JOURNAL_FILE,
    "rendered_file":
    lambda u: journal.RENDERED_FILE,
    "journal_kinds":
    lambda u: "|".join(journal.KINDS),
    "compute_cmd":
    lambda u: f"{u.runtime} compute --package {u.package_tag}",
    "compute_backends":
    lambda u: compute_backends(),
    # `wait` has its own line: it takes its own flags, and its point -- use
    # it instead of a sleep loop -- is lost in a list of action names.
    "job_actions":
    lambda u: "|".join(a for a in compute.JOB_ACTIONS if a != "wait"),
    "wait_reached":
    lambda u: str(compute.cli.WAIT_REACHED),
    "wait_failure_logged":
    lambda u: str(compute.cli.WAIT_FAILURE_LOGGED),
    "wait_timed_out":
    lambda u: str(compute.cli.WAIT_TIMED_OUT),
    "wait_job_ended":
    lambda u: str(compute.cli.WAIT_JOB_ENDED),
    "wait_timeout_sec":
    lambda u: str(compute.cli.WAIT_TIMEOUT_SEC),
    "setup_guide":
    lambda u: (f"{u.package_path}/{utils.REFERENCES_DIRNAME}"
               f"/{compute.SETUP_GUIDE.name}"),
    "shell_headroom_s":
    lambda u: str(harness_rules.SHELL_TIMEOUT_HEADROOM_S),
    "max_sync_timeout_s":
    lambda u: str(harness_rules.MAX_SYNC_COMPUTE_TIMEOUT_S),
}

CONTRACT = prompt_text.PromptDocument(
    path=utils.get_framework_dir() / "prompts" / "contract.md",
    tags=frozenset(_TAGS),
    values=frozenset(_VALUES),
    exclusive=(HARNESS_TAGS, frozenset({"agent", "skill"})),
    rules=(_delegation_coverage, ),
)


def contract_inputs(
    manifest: dict[str, Any],
    unit: dict[str, Any],
    kind: str,
    harness: str,
    package_dir: Path | None = None,
    agent_prefix: str = "",
) -> tuple[set[str], dict[str, str]]:
    """The contract.md tags and values for `unit`, from one read of it.

    `kind` is "agent" or "skill".
    """
    read = _read_unit(manifest, unit, kind, harness, package_dir, agent_prefix)
    tags = {name for name, applies in _TAGS.items() if applies(read)}
    values = {name: value(read) for name, value in _VALUES.items()}
    return tags, values


def _contract(
    manifest: dict[str, Any],
    unit: dict[str, Any],
    kind: str,
    harness: str,
    package_dir: Path | None,
    agent_prefix: str,
) -> str:
    """Compose contract.md for `unit`."""
    text = CONTRACT.compose(*contract_inputs(manifest, unit, kind, harness,
                                             package_dir, agent_prefix))
    return "\n\n" + text.strip() + "\n"


def skill_package_contract(
    manifest: dict[str, Any],
    skill: dict[str, Any],
    harness: str,
    package_dir: Path | None = None,
    agent_prefix: str = "",
) -> str:
    """Build the contract section for an installed skill package."""
    return _contract(manifest, skill, "skill", harness, package_dir,
                     agent_prefix)


def agent_execution_contract(
    manifest: dict[str, Any],
    agent: dict[str, Any],
    harness: str,
    package_dir: Path | None = None,
    agent_prefix: str = "",
) -> str:
    """Build the contract section for an agent prompt."""
    return _contract(manifest, agent, "agent", harness, package_dir,
                     agent_prefix)


def skill_document(
    package_dir: Path,
    manifest: dict[str, Any],
    target: dict[str, Any],
    skill: dict[str, Any],
    agent_prefix: str = "",
) -> str:
    """Generate the SKILL.md of one skill.

    A skill that delegates carries the installed package contract, which
    names its delegates and how to reach them. A skill that does not is a
    plain document: it drives a runtime command rather than orchestrating.
    """
    header = skill_frontmatter(skill["name"], skill["description"])
    hook_config.warn_if_skill_tools_ignored(skill, target["harness"])

    source_path = utils.rooted(package_dir, skill["instructions"],
                               f"instructions for skill {skill['name']}")
    if not source_path.is_file():
        raise utils.TpuAgentSuiteError(
            f"skill {skill['name']!r} declares instructions that do not "
            f"exist: {skill['instructions']}")
    _, body, _ = frontmatter.read_frontmatter_document(source_path)
    rendered_body = tokens.render_harness_tokens(
        tokens.render_agent_references(body, manifest, agent_prefix).rstrip(),
        target["harness"])

    if not skill.get("delegates"):
        return f"{header}{rendered_body}\n"
    contract = skill_package_contract(
        manifest,
        skill,
        target["harness"],
        package_dir=package_dir,
        agent_prefix=agent_prefix,
    )

    return f"{header}{rendered_body}{contract}"


def iter_skill_documents(
    package_dir: Path,
    manifest: dict[str, Any],
    target: dict[str, Any],
    agent_prefix: str = "",
) -> list[tuple[str, str]]:
    """List (skill name, SKILL.md text) for every released skill."""
    return [(skill["name"],
             skill_document(package_dir, manifest, target, skill,
                            agent_prefix)) for skill in manifest["skills"]]


def write_skill_documents(
    skills_root: Path,
    package_dir: Path,
    manifest: dict[str, Any],
    target: dict[str, Any],
    agent_prefix: str = "",
) -> None:
    """Write every skill's SKILL.md beneath `skills_root`."""
    for name, document in iter_skill_documents(package_dir, manifest, target,
                                               agent_prefix):
        path = skills_root / name / "SKILL.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(document, encoding="utf-8")


def agent_prompt(
    package_dir: Path,
    manifest: dict[str, Any],
    target: dict[str, Any],
    agent: dict[str, Any],
    agent_prefix: str = "",
) -> str:
    """Generate agent instruction prompt document with generated execution contract."""
    source_path = utils.rooted(package_dir, agent["instructions"],
                               "agent instructions")
    _, body, _ = frontmatter.read_frontmatter_document(source_path)
    rendered_body = tokens.render_harness_tokens(
        tokens.render_agent_references(body, manifest, agent_prefix).rstrip(),
        target["harness"])

    contract = agent_execution_contract(
        manifest,
        agent,
        target["harness"],
        package_dir=package_dir,
        agent_prefix=agent_prefix,
    )

    return f"{rendered_body}{contract}"
