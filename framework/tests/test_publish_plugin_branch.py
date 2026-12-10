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
"""Unit tests for .ci/publish_plugin_branch.py."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_PATH = (Path(__file__).resolve().parents[2] / ".ci" /
               "publish_plugin_branch.py")
_SPEC = importlib.util.spec_from_file_location("publish_plugin_branch",
                                               SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
ppb = importlib.util.module_from_spec(_SPEC)
sys.modules["publish_plugin_branch"] = ppb
_SPEC.loader.exec_module(ppb)


def _make_fake_plugin(root: Path, harness: str) -> Path:
    for rel in ppb.REQUIRED_FILES_BY_HARNESS[harness]:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"name": "tpu-agent-suite"}\n', encoding="utf-8")
    (root / "framework").mkdir(parents=True, exist_ok=True)
    (root / "framework" / "runtime.py").write_text("print('ok')\n",
                                                   encoding="utf-8")
    (root / "framework" / "__pycache__").mkdir(exist_ok=True)
    (root / "framework" / "__pycache__" / "runtime.pyc").write_bytes(b"\x00")
    return root


def _clone_branch(bare: Path, branch: str, dest: Path) -> str:
    subprocess.run(
        ["git", "clone", "-q", "--branch", branch,
         str(bare),
         str(dest)],
        check=True,
    )
    return subprocess.check_output(
        ["git", "-C", str(dest), "rev-list", "--count", "HEAD"],
        text=True,
    ).strip()


class PublishPluginBranchTest(unittest.TestCase):

    def test_publish_and_fast_forward_update_source_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bare = root / "remote.git"
            subprocess.run(["git", "init", "-q", "--bare",
                            str(bare)],
                           check=True)
            src = _make_fake_plugin(root / "claude-code", "claude-code")
            stale = src / "obsolete.txt"
            stale.write_text("remove me in v0.8.0\n", encoding="utf-8")

            res1 = ppb.publish_plugin_branch(
                source_dir=src,
                harness="claude-code",
                branch="plugin/claude-code",
                repo_url=str(bare),
                version="0.7.0",
                source_commit="deadbeef",
            )
            stale.unlink()
            res2 = ppb.publish_plugin_branch(
                source_dir=src,
                harness="claude-code",
                branch="plugin/claude-code",
                repo_url=str(bare),
                version="0.8.0",
                source_commit="cafebabe",
            )
            self.assertTrue(res1["pushed"] and res2["pushed"])
            self.assertEqual(res2["files"], 3)
            self.assertNotEqual(res1["commit"], res2["commit"])

            clone = root / "clone"
            self.assertEqual(_clone_branch(bare, "plugin/claude-code", clone),
                             "2")
            parent_sha = subprocess.check_output(
                ["git", "-C", str(clone), "rev-parse", "HEAD~1"],
                text=True,
            ).strip()
            self.assertEqual(parent_sha, res1["commit"])
            self.assertFalse((clone / "obsolete.txt").exists())
            self.assertTrue(
                (clone / ".claude-plugin" / "marketplace.json").is_file())
            self.assertFalse((clone / "framework" / "__pycache__").exists())

    def test_publish_cli_codex(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bare = root / "remote.git"
            subprocess.run(["git", "init", "-q", "--bare",
                            str(bare)],
                           check=True)
            src = _make_fake_plugin(root / "tpu-agent-suite-codex-v0.7.0",
                                    "codex")

            self.assertEqual(
                ppb.main([
                    "--source-dir",
                    str(src),
                    "--harness",
                    "codex",
                    "--repo-url",
                    str(bare),
                    "--version",
                    "0.7.0",
                ]),
                0,
            )
            clone = root / "clone"
            self.assertEqual(_clone_branch(bare, "plugin/codex", clone), "1")
            self.assertTrue(
                (clone / ".agents" / "plugins" / "marketplace.json").is_file())

    def test_validation_guards_and_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_fake_plugin(root / "src", "claude-code")
            empty = root / "empty"
            empty.mkdir()

            with self.assertRaisesRegex(ValueError,
                                        "must start with 'plugin/'"):
                ppb.publish_plugin_branch(source_dir=src,
                                          harness="claude-code",
                                          branch="main",
                                          version="0.7.0",
                                          dry_run=True)
            with self.assertRaisesRegex(ValueError,
                                        "missing required manifest"):
                ppb.validate_plugin_tree(empty, "claude-code")

            res = ppb.publish_plugin_branch(source_dir=src,
                                            harness="claude-code",
                                            branch="plugin/claude-code",
                                            version="0.7.0",
                                            dry_run=True)
            self.assertFalse(res["pushed"])
            self.assertEqual(res["files"], 3)


if __name__ == "__main__":
    unittest.main()
