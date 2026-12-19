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
"""Checks a translated distribution parses the way a harness will read it.

`compiler.py verify` checks the package source; this checks what `translate`
wrote from it. A harness that cannot parse an agent's frontmatter skips the
agent without failing, so a translator that emits bad YAML only shows up hours
into a run as "subagent not found". Every `.md` frontmatter is parsed with a
strict YAML loader, every `.toml` and `.json` file is parsed, and each
manifest agent and skill must be emitted with the name and description the
manifest declares.
"""

from __future__ import annotations

import json
import pathlib
import tomllib
from typing import Any

from framework import frontmatter, utils

Path = pathlib.Path


def _parse_file(path: Path) -> dict[str, Any] | None:
    """The header fields of one emitted file, or None if it has none.

    Raises for a file that does not parse. JSON files are parsed but return
    None, since no agent or skill is declared in one.
    """
    if path.suffix == ".md":
        text = path.read_text(encoding="utf-8")
        if not text.lstrip().startswith("---"):
            return None
        fields, _ = frontmatter.parse_frontmatter_document(text, str(path))
        return fields
    if path.suffix == ".toml":
        return tomllib.loads(path.read_text(encoding="utf-8"))
    if path.suffix == ".json":
        json.loads(path.read_text(encoding="utf-8"))
    return None


def _declared_unit(path: Path, agents: dict[str, dict[str, Any]],
                   skills: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """The manifest agent or skill `path` is the emitted form of, if any."""
    if path.parent.name == "agents" and path.suffix in (".md", ".toml"):
        return agents.get(path.stem)
    if path.name == "SKILL.md" and path.parent.parent.name == "skills":
        return skills.get(path.parent.name)
    return None


def check_emitted_output(output: Path, manifest: dict[str, Any]) -> None:
    """Raise if anything under `output` would not load in its harness."""
    agents = {a["name"]: a for a in manifest.get("agents", [])}
    skills = {s["name"]: s for s in manifest.get("skills", [])}
    emitted_agents: set[str] = set()
    emitted_skills: set[str] = set()
    problems: list[str] = []

    for path in sorted(output.rglob("*")):
        if path.suffix not in (".md", ".toml", ".json") or not path.is_file():
            continue
        rel = path.relative_to(output)
        try:
            fields = _parse_file(path)
        except (utils.TpuAgentSuiteError, tomllib.TOMLDecodeError,
                json.JSONDecodeError, UnicodeDecodeError) as exc:
            problems.append(f"{rel}: does not parse: {exc}")
            continue

        unit = _declared_unit(path, agents, skills)
        if unit is None:
            continue
        if fields is None:
            problems.append(f"{rel}: has no frontmatter")
            continue
        if path.parent.name == "agents":
            emitted_agents.add(unit["name"])
        else:
            emitted_skills.add(unit["name"])
        for key in ("name", "description"):
            if fields.get(key) != unit[key]:
                problems.append(
                    f"{rel}: {key} reads back as {fields.get(key)!r}, "
                    f"manifest declares {unit[key]!r}")

    missing_agents = sorted(set(agents) - emitted_agents)
    if missing_agents:
        problems.append(f"agents not emitted under any agents/ directory: "
                        f"{', '.join(missing_agents)}")
    missing_skills = sorted(set(skills) - emitted_skills)
    if missing_skills:
        problems.append(f"skills not emitted as any skills/<name>/SKILL.md: "
                        f"{', '.join(missing_skills)}")
    if problems:
        raise utils.TpuAgentSuiteError(
            f"translated output in {output} would not load as declared:\n  " +
            "\n  ".join(problems))
