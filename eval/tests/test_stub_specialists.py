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
"""stage_stub_specialists_variant: a routing eval's copy with stub specialists.

Offline: a hand-built staged root stands in for a real staging run.
"""

import json
import os
import pathlib
import tempfile
import unittest
from unittest import mock

from eval import staging

AGENTS = pathlib.Path(".claude/agents")


def _agent(name: str, description: str, tools: str = "Read, Bash") -> str:
    return (f"---\nname: {name}\ndescription: {description}\n"
            f"tools: {tools}\n---\n\nYou are the real {name}.\n")


def _base(tmp: pathlib.Path) -> staging.StagingResult:
    root = tmp / "eval_staged_user_abc"
    workspace = root / "workspace"
    (workspace / AGENTS).mkdir(parents=True)
    for name, desc in (("tpu-agent", "The router."), ("tpu-knowledge-base",
                                                      "Looks facts up."),
                       ("tpu-diagnostics", "Profiles on TPU."),
                       ("tpu-model-onboarding", "Onboards a model.")):
        (workspace / AGENTS / f"{name}.md").write_text(_agent(name, desc),
                                                       encoding="utf-8")
    (workspace / staging.WORKSPACE_STATE_DIRNAME).mkdir()
    (root / "dist").mkdir()
    (root / "packages" / "pkg").mkdir(parents=True)
    (root / staging.SENTINEL).write_text("ok\n", encoding="utf-8")
    return staging.StagingResult(staged_root=root,
                                 staged_workspace=workspace,
                                 staged_dist=root / "dist",
                                 central_pkg_dir=root / "packages" / "pkg",
                                 is_empty=False)


class StubSpecialistsTest(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        env = mock.patch.dict("os.environ", {})
        env.start()
        self.addCleanup(env.stop)

    def test_specialists_become_stubs_and_the_rest_is_untouched(self):
        base = _base(self.tmp)
        result = staging.stage_stub_specialists_variant(base,
                                                        harness="claude-code")
        agents = result.staged_workspace / AGENTS
        diag = (agents / "tpu-diagnostics.md").read_text(encoding="utf-8")
        self.assertIn("name: tpu-diagnostics", diag)
        self.assertIn("description: Profiles on TPU.", diag)
        self.assertIn("tools: Read\n", diag)
        self.assertIn("STUB tpu-diagnostics: request received.", diag)
        for kept in ("tpu-agent", "tpu-knowledge-base"):
            self.assertIn(f"You are the real {kept}.",
                          (agents / f"{kept}.md").read_text(encoding="utf-8"))
        # The base is never edited through a shared inode.
        self.assertIn("You are the real tpu-diagnostics.",
                      (base.staged_workspace / AGENTS /
                       "tpu-diagnostics.md").read_text(encoding="utf-8"))
        manifest = json.loads(
            (result.staged_root /
             staging.STUB_SPECIALISTS_MANIFEST).read_text(encoding="utf-8"))
        self.assertEqual(["tpu-diagnostics", "tpu-model-onboarding"],
                         manifest["stubbed"])
        self.assertTrue((result.staged_root / staging.SENTINEL).is_file())

    def test_stubs_lose_their_produces_check_and_keep_accepts(self):
        base = _base(self.tmp)
        contracts = {
            name: {
                "accepts": f"schemas/{name}-request.json",
                "produces": f"schemas/{name}-result.json"
            }
            for name in ("tpu-agent", "tpu-diagnostics")
        }
        build_file = base.central_pkg_dir / staging.BUILD_INFO_FILENAME
        build_file.write_text(json.dumps({"contracts": contracts}),
                              encoding="utf-8")
        result = staging.stage_stub_specialists_variant(base,
                                                        harness="claude-code")
        stubbed = json.loads(
            (result.central_pkg_dir /
             staging.BUILD_INFO_FILENAME).read_text(encoding="utf-8"))
        self.assertEqual({"accepts": "schemas/tpu-diagnostics-request.json"},
                         stubbed["contracts"]["tpu-diagnostics"])
        self.assertEqual(contracts["tpu-agent"],
                         stubbed["contracts"]["tpu-agent"])
        # The base keeps its produces check.
        self.assertEqual(
            contracts,
            json.loads(build_file.read_text(encoding="utf-8"))["contracts"])

    def test_a_second_run_reuses_the_copy(self):
        base = _base(self.tmp)
        first = staging.stage_stub_specialists_variant(base,
                                                       harness="claude-code")
        with mock.patch.object(staging, "link_tree") as link:
            second = staging.stage_stub_specialists_variant(
                base, harness="claude-code")
        link.assert_not_called()
        self.assertEqual(first.staged_root, second.staged_root)

    def test_the_mounts_point_at_the_copy(self):
        result = staging.stage_stub_specialists_variant(_base(self.tmp),
                                                        harness="claude-code")
        self.assertEqual(str(result.staged_workspace),
                         os.environ["STAGED_WORKSPACE"])

    def test_a_control_arm_is_returned_unchanged(self):
        empty = staging.StagingResult(staged_root=self.tmp,
                                      staged_workspace=self.tmp,
                                      staged_dist=self.tmp,
                                      central_pkg_dir=self.tmp,
                                      is_empty=True)
        self.assertIs(
            empty,
            staging.stage_stub_specialists_variant(empty,
                                                   harness="claude-code"))

    def test_an_unsupported_harness_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "antigravity"):
            staging.stage_stub_specialists_variant(_base(self.tmp),
                                                   harness="antigravity")


if __name__ == "__main__":
    unittest.main()
