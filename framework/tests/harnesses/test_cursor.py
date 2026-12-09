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
"""Cursor adaptor."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from framework import frontmatter  # noqa: E402
from framework import harnesses  # noqa: E402
from framework.tests.harnesses import conformance  # noqa: E402


class CursorTest(conformance.HarnessConformance):
    harness = harnesses.require("cursor")

    def test_stop_reply(self):
        retry = self._reply({
            "decision": "retry",
            "reason": "waited for quota"
        }, "Stop", "resume-after-quota")
        self.assertEqual(retry["decision"], "cancel")
        self.assertIn("waited", retry["reason"])
        allow = self._reply({"decision": "allow"}, "Stop",
                            "resume-after-quota")
        self.assertEqual(allow, {})

    def test_session_start_reply(self):
        # Handed the native event name, as the hook command is registered.
        allow = self._reply(
            {
                "decision": "allow",
                "context": "Context for cursor"
            }, "sessionStart", "init-guard")
        self.assertEqual(allow.get("additional_context"), "Context for cursor")
        deny = self._reply({
            "decision": "deny",
            "reason": "Cluster down"
        }, "sessionStart", "init-guard")
        self.assertEqual(deny.get("decision"), "cancel")
        self.assertEqual(deny.get("reason"), "Cluster down")

    def test_rule_frontmatter_escapes_quoted_description(self):
        desc = 'Answers "what next?": handles \\path\\, --- cleanly.'
        manifest = {
            "name": "sample",
            "description": desc,
            "skills": [],
            "agents": [],
            "hooks": [],
            "mcp_servers": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pkg = root / "pkg"
            out = root / "out"
            pkg.mkdir()
            self.harness.build.translate(pkg, out, manifest,
                                         {"name": "cursor"})
            mdc = (out / ".cursor" / "rules" /
                   "sample.mdc").read_text(encoding="utf-8")
        parsed, _ = frontmatter.parse_frontmatter_document(mdc, "sample.mdc")
        self.assertEqual(parsed["description"], desc)


if __name__ == "__main__":
    unittest.main()
