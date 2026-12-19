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
"""Deterministic golden/snapshot tests for cross-harness compiler translation.

Locks down compiled frontmatter, tool lists, injected prompt contracts,
template tokens (`{{agent:...}}`, `{{script:...}}`, `{{runtime}}`,
`{{reference:...}}`), `workspace_memory` rules, and hook/MCP configs across
`claude-code`, `codex`, and `antigravity` as human-reviewable files
under `testdata/translation_goldens/<harness>/`.

To intentionally update goldens after a deliberate compiler change:
    UPDATE_GOLDENS=1 python3 -m unittest framework/tests/builder/test_translation_goldens.py
"""

import os
import pathlib
import re
import shutil
import unittest

from framework import harnesses
from framework.builder import translators
from framework.tests.builder import helpers

Path = pathlib.Path
GOLDENS_DIR = Path(
    __file__).resolve().parent / "testdata" / "translation_goldens"
SKIP_PREFIXES = (
    "framework/",
    "docs/",
    "schemas/",
    "references/",
    "environment/",
    "scripts/",
)
# Collapse shared runtime prose sections (`compute`, `journal`) whose wording
# is tested in their own modules, so copy edits or driver-flag additions (1P vs
# 3P) don't churn cross-harness compiler translation goldens while still
# verifying each section is injected in the right files and order.
_SHARED_CONTRACT_RES = (
    (re.compile(
        r"(?m)(^## Accelerator Compute Access\n).*?(?=\n^#{1,6} |\n^\"\"\"|\Z)",
        re.DOTALL), r"\1<COMPUTE_CONTRACT>"),
    (re.compile(r"(?m)(^## Session journal\n).*?(?=\n^#{1,6} |\n^\"\"\"|\Z)",
                re.DOTALL), r"\1<JOURNAL_CONTRACT>"),
)


def _snapshot_tree(root: Path) -> dict[str, str]:
    """Capture translated harness artifacts under `root`, normalized for determinism."""
    snap: dict[str, str] = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        if rel.startswith(SKIP_PREFIXES):
            continue
        text = path.read_text(encoding="utf-8")
        for pattern, repl in _SHARED_CONTRACT_RES:
            text = pattern.sub(repl, text)
        snap[rel] = text
    return snap


class TestCrossHarnessTranslationGoldens(helpers.CompilerTestCase):
    """Snapshot compiled artifacts across all 3 supported harnesses."""

    def _create_golden_package(self) -> Path:
        """Build a synthetic package exercising all cross-harness features."""
        pkg_dir = self._create_valid_package()
        manifest = self._read_manifest(pkg_dir)

        # Add `shell` native tool so shell-tool translation is locked down.
        manifest["native_tools"].append({
            "name": "shell",
            "visibility": "external",
            "action_level": {
                "effect": "execute",
                "scope": "host"
            },
        })

        # Add workspace_memory rules and references to test memory/token output.
        (pkg_dir / "memory").mkdir(parents=True, exist_ok=True)
        (pkg_dir / "memory" / "guidelines.md").write_text(
            "Always run {{runtime}} compute instead of raw kubectl.\n",
            encoding="utf-8",
        )
        manifest["workspace_memory"] = [{
            "marker": "guidelines",
            "content": "memory/guidelines.md",
        }]
        (pkg_dir / "references").mkdir(parents=True, exist_ok=True)
        (pkg_dir / "references" / "guide.md").write_text(
            "# Reference Guide\n",
            encoding="utf-8",
        )
        manifest["copy"] = sorted(
            set(manifest.get("copy", [])) | {"memory", "references"})

        def _hook(name: str,
                  event: str,
                  action: str,
                  description: str,
                  *,
                  timeout: int = 15,
                  on_failure: str = "allow",
                  action_level: dict | None = None) -> dict:
            entry = {
                "name": name,
                "event": event,
                "action": action,
                "timeout": timeout,
                "on_failure": on_failure,
                "visibility": "external",
                "description": description,
            }
            if action_level is not None:
                entry["action_level"] = action_level
            return entry

        # Add representative hooks covering all translation axes:
        # session/tool/subagent events, builtin vs script, allow vs deny,
        # and capability-gated `skill-tools`.
        manifest["hooks"] = [
            _hook("session-run-init",
                  "SessionStart",
                  "builtin:start-run",
                  "Initialize run namespace.",
                  timeout=30),
            _hook("enforce-skill-tools",
                  "PreToolUse",
                  "builtin:skill-tools",
                  "Enforce active skill tool limits where supported.",
                  on_failure="deny"),
            _hook("validate-delegate-request",
                  "PreToolUse",
                  "builtin:validate-schema",
                  "Validate subagent delegation request schema.",
                  on_failure="deny"),
            _hook("validate-delegate-result",
                  "SubagentStop",
                  "builtin:validate-schema",
                  "Validate subagent result schema.",
                  on_failure="deny"),
            _hook("custom-start-script",
                  "SessionStart",
                  "script:scripts/custom.py",
                  "Run custom startup script.",
                  action_level={
                      "effect": "execute",
                      "scope": "host",
                      "approval": "never",
                  }),
        ]
        self._write_manifest(pkg_dir, manifest)

        # Exercise {{agent:...}}, {{script:...}}, {{runtime}}, {{reference:...}},
        # and harness-scoped tokens ({{harness}}, {{built-in:ask_user_question}}).
        (pkg_dir / "skills" / "entry" / "SKILL.md").write_text(
            "---\n"
            "name: entry\n"
            "description: Entry description\n"
            "tools:\n"
            "  - read\n"
            "delegates:\n"
            "  - worker\n"
            "references:\n"
            "  - references/guide.md\n"
            "scripts:\n"
            "  - scripts/custom.py\n"
            "---\n"
            "Read {{reference:guide.md}}, then call {{agent:worker}}.\n"
            "Use {{runtime}} compute or {{script:custom.py}}.\n"
            "Ask via {{built-in:ask_user_question}} on {{harness}}.\n",
            encoding="utf-8",
        )
        (pkg_dir / "agents" / "worker.md").write_text(
            "---\n"
            "name: worker\n"
            "description: Worker\n"
            "effort: high\n"
            "tools:\n"
            "  - read\n"
            "  - write\n"
            "  - shell\n"
            "  - custom_runner\n"
            "  - query_db\n"
            "services: [compute, journal]\n"
            "delegates: []\n"
            "scripts:\n"
            "  - scripts/custom.py\n"
            "host_dependencies:\n"
            "  - python3\n"
            "tpu_dependencies:\n"
            "  - torch_tpu\n"
            "accepts: schemas/in.json\n"
            "produces: schemas/out.json\n"
            "---\n"
            "Run {{script:custom.py}} via {{runtime}} or {{runtime}} hc status.\n",
            encoding="utf-8",
        )
        # Give `schemas/in.json` a minimal example so prompt_contracts exercises
        # inlined JSON example rendering after `- Targets: ... (schemas/in.json):`.
        (pkg_dir / "schemas" / "in.json").write_text(
            '{"type": "object", "examples": [{"task": "demo"}]}\n',
            encoding="utf-8",
        )
        return pkg_dir

    def test_compiled_outputs_match_goldens(self):
        self.maxDiff = None
        pkg_dir = self._create_golden_package()
        update = os.environ.get("UPDATE_GOLDENS") == "1"
        if update:
            shutil.rmtree(GOLDENS_DIR, ignore_errors=True)
        for harness in sorted(harnesses.HARNESSES):
            out_dir = self.temp_dir / f"out-{harness}"
            translators.translate(pkg_dir, harness, out_dir)
            actual = _snapshot_tree(out_dir)
            harness_dir = GOLDENS_DIR / harness
            if update:
                for rel, text in actual.items():
                    dest = harness_dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(text, encoding="utf-8")
                continue
            with self.subTest(harness=harness):
                self.assertTrue(
                    harness_dir.is_dir(),
                    f"Missing golden dir {harness_dir}. Run with UPDATE_GOLDENS=1.",
                )
            if not harness_dir.is_dir():
                continue
            expected = _snapshot_tree(harness_dir)
            for rel in sorted(set(actual) | set(expected)):
                with self.subTest(harness=harness, file=rel):
                    self.assertEqual(
                        actual.get(rel),
                        expected.get(rel),
                        f"{harness}: golden mismatch in {rel} "
                        "(set UPDATE_GOLDENS=1 if intentional)",
                    )


if __name__ == "__main__":
    unittest.main()
