# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Automated hygiene checks for core repository Markdown documentation."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
HEADING_RE = re.compile(r"^#{1,6}\s+(.*)$")
MAKE_CMD_RE = re.compile(r"`make\s+([a-zA-Z0-9_-]+)(?:\s[^`]*)?`")
RETIRED_HARNESS_RE = re.compile(
    r"\b(?:four|4)\s+harnesses\b|`cursor`|\bcursor\s+harness\b", re.IGNORECASE)


def _core_doc_files() -> list[Path]:
    """Return core repository Markdown files that must stay link-clean."""
    files: list[Path] = []
    for rel_path in (
            "README.md",
            "AGENTS.md",
            "CLAUDE.md",
            "CONTRIBUTING.md",
            "eval/README.md",
            "package/README.md",
    ):
        path = REPO_ROOT / rel_path
        if path.is_file():
            files.append(path)

    for directory in ("docs", "framework"):
        base = REPO_ROOT / directory
        if base.is_dir():
            for md in sorted(base.rglob("*.md")):
                if (not md.relative_to(REPO_ROOT).as_posix().startswith(
                        "framework/tests/builder/testdata/")):
                    files.append(md)

    return sorted(set(files))


def _github_heading_slugs(md_path: Path) -> set[str]:
    """Extract GitHub-compatible heading anchor slugs from a Markdown file."""
    slugs: set[str] = set()
    counts: dict[str, int] = {}
    in_code_block = False
    for line in md_path.read_text(encoding="utf-8",
                                  errors="replace").splitlines():
        if line.strip().startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue
        match = HEADING_RE.match(line)
        if not match:
            continue
        raw = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", match.group(1).strip())
        raw = raw.replace("`", "").replace("*", "")
        slug = re.sub(r"[^\w\s-]", "", raw.lower()).strip().replace(" ", "-")
        counts[slug] = counts.get(slug, -1) + 1
        slugs.add(f"{slug}-{counts[slug]}" if counts[slug] else slug)
    return slugs


def _makefile_targets() -> set[str]:
    """Parse top-level target names from the repository Makefile."""
    makefile = REPO_ROOT / "Makefile"
    if not makefile.is_file():
        return set()
    return set(
        re.findall(
            r"^([a-zA-Z0-9_.-]+)\s*:(?![=:])",
            makefile.read_text(encoding="utf-8"),
            re.MULTILINE,
        ))


class TestDocsHygiene(unittest.TestCase):
    """Guard core Markdown documentation against dead links and drift."""

    def test_core_doc_relative_links_and_anchors(self) -> None:
        """Every relative link and anchor in core docs must resolve."""
        anchor_cache: dict[Path, set[str]] = {}
        has_internal_dir = (REPO_ROOT / "google").is_dir()
        failures: list[str] = []

        for md_path in _core_doc_files():
            rel = md_path.relative_to(REPO_ROOT).as_posix()
            in_code_block = False
            for lineno, line in enumerate(
                    md_path.read_text(encoding="utf-8",
                                      errors="replace").splitlines(), 1):
                if line.strip().startswith("```"):
                    in_code_block = not in_code_block
                    continue
                if in_code_block:
                    continue
                for raw_target in LINK_RE.findall(line):
                    parts = raw_target.strip().split()
                    if not parts:
                        failures.append(f"{rel}:{lineno}: empty link target")
                        continue
                    target = parts[0]
                    if target.startswith(("http://", "https://", "mailto:",
                                          "file://", "{{", "<")):
                        continue
                    path_part, _, fragment = target.partition("#")
                    # In public-export checks, google/ is removed before README.md is rewritten.
                    if (not has_internal_dir and rel == "README.md"
                            and path_part.startswith("google/")):
                        continue
                    resolved = (md_path if not path_part else
                                (md_path.parent / path_part).resolve())
                    if not resolved.exists():
                        failures.append(
                            f"{rel}:{lineno}: broken link target `{target}`")
                        continue
                    if fragment and resolved.is_file(
                    ) and resolved.suffix == ".md":
                        if resolved not in anchor_cache:
                            anchor_cache[resolved] = _github_heading_slugs(
                                resolved)
                        if fragment.lower() not in anchor_cache[resolved]:
                            failures.append(
                                f"{rel}:{lineno}: broken anchor `{target}`")

        self.assertEqual(failures, [], "\n".join(failures))

    def test_framework_readme_lists_all_modules(self) -> None:
        """Every top-level framework Python module must appear in framework/README.md."""
        readme_text = (REPO_ROOT /
                       "framework/README.md").read_text(encoding="utf-8")
        modules = sorted(p.name for p in (REPO_ROOT / "framework").glob("*.py")
                         if p.name != "__init__.py")
        missing = [mod for mod in modules if f"`{mod}`" not in readme_text]
        self.assertEqual(
            missing,
            [],
            f"Undocumented framework/*.py modules in framework/README.md: {missing}",
        )

    def test_core_docs_no_dead_make_targets(self) -> None:
        """Every backticked `make <target>` command in core docs must exist in Makefile."""
        targets = _makefile_targets()
        self.assertTrue(targets, "Expected Makefile targets to be non-empty.")
        failures: list[str] = []

        for md_path in _core_doc_files():
            rel = md_path.relative_to(REPO_ROOT).as_posix()
            for lineno, line in enumerate(
                    md_path.read_text(encoding="utf-8",
                                      errors="replace").splitlines(), 1):
                for match in MAKE_CMD_RE.finditer(line):
                    target = match.group(1)
                    if target not in targets:
                        failures.append(
                            f"{rel}:{lineno}: unknown Makefile target `make {target}`"
                        )

        self.assertEqual(failures, [], "\n".join(failures))

    def test_core_docs_no_retired_harness_references(self) -> None:
        """Core docs must not re-introduce retired harness names or counts."""
        failures: list[str] = []
        for md_path in _core_doc_files():
            rel = md_path.relative_to(REPO_ROOT).as_posix()
            for lineno, line in enumerate(
                    md_path.read_text(encoding="utf-8",
                                      errors="replace").splitlines(), 1):
                match = RETIRED_HARNESS_RE.search(line)
                if match:
                    failures.append(
                        f"{rel}:{lineno}: retired harness reference `{match.group(0)}`"
                    )

        self.assertEqual(failures, [], "\n".join(failures))


if __name__ == "__main__":
    unittest.main()
