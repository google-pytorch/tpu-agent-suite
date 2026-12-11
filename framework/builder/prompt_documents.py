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
"""Checks and explains the prompt documents in `framework/prompts/`.

Each document holds the text the framework adds in one place: `contract.md`
for agent and skill prompts, `memory.md` for memory files, and
`session-start.md` for the start of a session. The module that composes each
document declares it as a `prompt_text.PromptDocument`, with the tags and
`{{values}}` its code can supply; `DOCUMENTS` collects them.

This module backs three compiler commands:
- `verify` calls `check_documents`, which fails if a document uses a tag or
  value its code doesn't provide.
- `lint` calls `unused_tags_and_values`, which warns about tags and values the
  code provides but no document uses.
- `explain` calls `explain`, which shows the blocks one skill or agent gets and
  the text they produce.
"""

from __future__ import annotations

import pathlib
from collections.abc import Iterable
from typing import Any

from framework import prompt_text, run_state
from framework.builder import dist_assets, prompt_contracts

Path = pathlib.Path

# Every prompt document, as its owner module declares it.
DOCUMENTS = (prompt_contracts.CONTRACT, dist_assets.MEMORY,
             run_state.SESSION_START)

HARNESS_TAGS = prompt_contracts.HARNESS_TAGS


def check_documents() -> None:
    """Check every prompt document against what its code can supply.

    Raises:
        PromptTextError: listing every problem in every document.
    """
    problems: list[str] = []
    for document in DOCUMENTS:
        try:
            document.check()
        except prompt_text.PromptTextError as exc:
            problems.append(str(exc))
    if problems:
        raise prompt_text.PromptTextError("\n".join(problems))


def unused_tags_and_values() -> list[str]:
    """Tags and values a document's code can supply but no block uses.

    Harness names are left out: every document accepts all of them.
    """
    warnings: list[str] = []
    for document in DOCUMENTS:
        parsed = document.document()
        used_tags = set().union(*(block.tags for block in parsed.blocks))
        for tag in sorted(document.tags - HARNESS_TAGS - used_tags):
            warnings.append(f"{document.name}: tag `{tag}` is never used")
        for value in sorted(document.values - prompt_text.value_names(parsed)):
            warnings.append(f"{document.name}: value `{value}` is never used")
    return warnings


def _label(block: prompt_text.Block) -> str:
    return ("requires: " +
            ", ".join(sorted(block.tags))) if block.tags else "always"


def _picked(document: prompt_text.PromptDocument,
            tags: Iterable[str]) -> list[str]:
    """One line per block `tags` selects, as `<file>:L<line>  <label>`."""
    return [
        f"{document.name}:L{block.line}  {_label(block)}"
        for block in prompt_text.select(document.document(), tags)
    ]


def explain(package_dir: Path, manifest: dict[str, Any], unit: str,
            harness: str) -> str:
    """What the prompt documents add for `unit` on `harness`, and from where.

    For each document, the blocks picked up and the rendered text.
    Session-start text depends on the session, so only its blocks are listed.
    """
    skills = [s for s in manifest["skills"] if s["name"] == unit]
    agents = [a for a in manifest["agents"] if a["name"] == unit]
    if not skills and not agents:
        names = sorted(
            {u["name"]
             for u in (*manifest["skills"], *manifest["agents"])})
        raise prompt_text.PromptTextError(
            f"no skill or agent named {unit!r}; the package has"
            f" {', '.join(names)}")

    out: list[str] = []
    contract = prompt_contracts.CONTRACT
    for kind, found in (("skill", skills), ("agent", agents)):
        for item in found:
            out.append(f"== {contract.name}: {kind} {unit} on {harness}")
            if kind == "skill" and not item.get("delegates"):
                out.append("(none: a skill that delegates nothing gets no"
                           " contract)\n")
                continue
            tags, values = prompt_contracts.contract_inputs(
                manifest, item, kind, harness, package_dir)
            out.extend(_picked(contract, tags))
            out.append("")
            out.append(contract.compose(tags, values).strip())
            out.append("")

    memory = dist_assets.MEMORY
    memory_cases = [("workspace memory blocks", frozenset())]
    if any({"rules", harness} <= block.tags
           for block in memory.document().blocks):
        memory_cases.append(("rules file", frozenset({"rules", harness})))
    for where, tags in memory_cases:
        out.append(f"== {memory.name}: {where} on {harness}")
        out.extend(_picked(memory, tags))
        out.append("")
        out.append(dist_assets.memory_text(manifest, tags))
        out.append("")

    session = run_state.SESSION_START
    out.append(f"== {session.name}: chosen from the session's state")
    out.extend(_picked(session, session.tags))
    return "\n".join(out).rstrip() + "\n"
