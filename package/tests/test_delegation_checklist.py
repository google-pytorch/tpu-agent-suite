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
"""Keeps query-understanding's per-specialist checklist in step with schemas.

Section 0 of references/tpu-agent/query-understanding.md lists, under a
`### <agent>` heading per specialist, the request inputs tpu-agent settles
before delegating. It is hand-written, so nothing regenerates it when a
schema changes: this fails when a heading names an agent tpu-agent does not
delegate to, or a bullet names a field its request schema no longer has.
"""

from __future__ import annotations

import pathlib
import re
import sys
import unittest

_PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
_REPO_ROOT = _PACKAGE_ROOT.parent

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from framework import frontmatter, jsonio  # noqa: E402

_REFERENCE = (_PACKAGE_ROOT / "references" / "tpu-agent" /
              "query-understanding.md")
_SKILL = _PACKAGE_ROOT / "skills" / "tpu-agent" / "SKILL.md"
# A bullet names its fields first, as backticked identifiers, before " -- ".
_FIELD = re.compile(r"`([a-z_][a-z0-9_]*)`")


def _section_zero() -> str:
    text = _REFERENCE.read_text(encoding="utf-8")
    start = text.index("## 0. ")
    return text[start:text.index("\n## 1. ", start)]


def checklist() -> dict[str, list[list[str]]]:
    """Agent name -> the fields each of its bullets names, in order."""
    blocks: dict[str, list[list[str]]] = {}
    agent = None
    for line in _section_zero().splitlines():
        heading = re.match(r"### (tpu-[a-z0-9-]+)\s*$", line)
        if heading:
            agent = heading.group(1)
            blocks[agent] = []
        elif line.startswith("### "):
            agent = None
        elif agent and line.startswith("- `"):
            lead = line[2:].split(" -- ", 1)[0]
            blocks[agent].append(_FIELD.findall(lead))
    return blocks


def _delegates() -> list[str]:
    meta, _, _ = frontmatter.read_frontmatter_document(_SKILL)
    return list(meta.get("delegates", []))


def _request_properties(agent: str) -> set[str]:
    meta, _, _ = frontmatter.read_frontmatter_document(
        _PACKAGE_ROOT / "agents" / f"{agent}.md")
    schema = jsonio.load_json(_PACKAGE_ROOT / meta["accepts"])
    return set(schema.get("properties", {}))


class TestDelegationChecklist(unittest.TestCase):
    """Section 0 names real delegates and real request fields."""

    def test_checklist_is_parsed(self):
        blocks = checklist()
        self.assertIn("tpu-model-onboarding", blocks)
        for agent, bullets in blocks.items():
            with self.subTest(agent=agent):
                self.assertTrue(bullets, "a heading with no inputs listed")
                for fields in bullets:
                    self.assertTrue(fields, "a bullet that names no field")

    def test_every_heading_is_a_delegate_of_tpu_agent(self):
        delegates = _delegates()
        for agent in checklist():
            with self.subTest(agent=agent):
                self.assertIn(agent, delegates)

    def test_every_field_named_is_in_the_request_schema(self):
        for agent, bullets in checklist().items():
            properties = _request_properties(agent)
            for fields in bullets:
                for field in fields:
                    with self.subTest(agent=agent, field=field):
                        self.assertIn(field, properties)


if __name__ == "__main__":
    unittest.main()
