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
"""Tests for the tpu-troubleshoot schemas, bindings, and experimental build."""

from __future__ import annotations

import importlib
import pathlib
import sys
import tempfile
import unittest
from typing import Any

_PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
_REPO_ROOT = _PACKAGE_ROOT.parent

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

agent_contracts = importlib.import_module("framework.agent_contracts")
compiler = importlib.import_module("framework.compiler")
jsonio = importlib.import_module("framework.jsonio")
utils = importlib.import_module("framework.utils")
package_discovery = importlib.import_module(
    "framework.builder.package_discovery")
verify = importlib.import_module("framework.builder.verify")

EXPERIMENTAL_MANIFEST = "package.experimental.json"
TROUBLESHOOT_REQUEST = "schemas/troubleshoot-request.json"
TROUBLESHOOT_RESULT = "schemas/troubleshoot-result.json"
REVIEW_REQUEST = "schemas/troubleshoot-review-request.json"
REVIEW_RESULT = "schemas/troubleshoot-review-result.json"

REQUEST_SCHEMAS = (TROUBLESHOOT_REQUEST, REVIEW_REQUEST)
RESULT_SCHEMAS = (TROUBLESHOOT_RESULT, REVIEW_RESULT)
ALL_SCHEMAS = REQUEST_SCHEMAS + RESULT_SCHEMAS

BINDINGS = {
    "tpu-workload-troubleshooting":
    (TROUBLESHOOT_REQUEST, TROUBLESHOOT_RESULT),
    "tpu-troubleshoot-reviewer": (REVIEW_REQUEST, REVIEW_RESULT),
}

DELEGATES = {
    "tpu-workload-troubleshooting": {
        "tpu-troubleshoot-reviewer",
        "tpu-diagnostics",
        "tpu-knowledge-base",
    },
    "tpu-troubleshoot-reviewer": set(),
}

HARNESSES = ("claude-code", "codex", "antigravity")


def _load(rel: str) -> dict[str, Any]:
    return jsonio.load_json(_PACKAGE_ROOT / rel)


def _errors(payload: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    """Runs both shape validation and status_requires validation."""
    return utils.validate_instance(
        payload, schema) + agent_contracts.check_status_payload(
            schema, payload)


class TestTroubleshootSchemas(unittest.TestCase):
    """Contracts, agent bindings, and experimental build for tpu-troubleshoot."""

    def test_schemas_are_registered_and_valid(self):
        manifest = compiler.load_package(_PACKAGE_ROOT,
                                         manifest=EXPERIMENTAL_MANIFEST)
        registered = set(manifest["schemas"])
        for rel in ALL_SCHEMAS:
            with self.subTest(schema=rel):
                self.assertIn(rel, registered)
                self.assertEqual(utils.validate_schema_definition(_load(rel)),
                                 [])

    def test_request_schemas_require_prompt(self):
        for rel in REQUEST_SCHEMAS:
            with self.subTest(schema=rel):
                schema = _load(rel)
                self.assertIn("prompt", schema.get("required", []))

    def test_examples_validate(self):
        for rel in ALL_SCHEMAS:
            schema = _load(rel)
            examples = schema.get("examples", [])
            self.assertTrue(examples, f"{rel} has no examples")
            for idx, example in enumerate(examples):
                with self.subTest(schema=rel, example=idx):
                    self.assertEqual(_errors(example, schema), [])

    def test_result_status_requires_enforced(self):
        for rel in RESULT_SCHEMAS:
            schema = _load(rel)
            for status, owed in schema.get("status_requires", {}).items():
                example = next(e for e in schema["examples"]
                               if e["status"] == status)
                for field in owed:
                    with self.subTest(schema=rel, status=status, field=field):
                        payload = {
                            k: v
                            for k, v in example.items() if k != field
                        }
                        self.assertNotEqual(_errors(payload, schema), [])

    def test_agent_bindings_and_tools(self):
        for name, (req, res) in BINDINGS.items():
            with self.subTest(agent=name):
                agent = package_discovery.load_agent_document(
                    _PACKAGE_ROOT / "agents" / f"{name}.md", _PACKAGE_ROOT)
                self.assertEqual(agent.get("accepts"), req)
                self.assertEqual(agent.get("produces"), res)
                self.assertEqual(set(agent.get("delegates", [])),
                                 DELEGATES[name])
                self.assertNotIn("ask", agent.get("tools", []))

    def test_skill_holds_ask_and_delegates_to_specialist(self):
        skill = package_discovery.load_skill_document(
            _PACKAGE_ROOT / "skills" / "tpu-troubleshoot" / "SKILL.md",
            _PACKAGE_ROOT,
        )
        self.assertIn("ask", skill.get("tools", []))
        self.assertEqual(skill.get("delegates"),
                         ["tpu-workload-troubleshooting"])

    def test_verify_experimental_passes(self):
        verify.verify_package(_PACKAGE_ROOT,
                              manifest_name=EXPERIMENTAL_MANIFEST)

    def test_experimental_translation_all_harnesses(self):
        """Tests experimental translation across all supported harnesses."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = pathlib.Path(tmp)
            for harness in HARNESSES:
                with self.subTest(harness=harness):
                    out_dir = tmp_root / harness
                    compiler.translate(
                        _PACKAGE_ROOT,
                        harness=harness,
                        output=out_dir,
                        manifest_name=EXPERIMENTAL_MANIFEST,
                    )
                    self.assertTrue(
                        (out_dir / "data" / "tpu-workload-troubleshooting" /
                         "INDEX.md").is_file())
                    self.assertTrue(
                        (out_dir / "scripts" / "tpu-workload-troubleshooting" /
                         "runner_adapter.py").is_file())


if __name__ == "__main__":
    unittest.main()
