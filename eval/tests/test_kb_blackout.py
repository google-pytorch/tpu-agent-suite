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
"""Tests for per-case KB blackout: staged copies, dispatch and trial manifests.

kb_blackout.py is replaced by fixtures/kb_blackout/fake_kb_blackout.py, which
honours the same CLI and plan.json shape. RealKbBlackoutTest runs the real
kb_blackout.py on a copy of its package's data/ and references/; it is skipped
when the script is not in the tree.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import yaml

from eval import staging
from eval.mount_advisor import SkillMountAdvisor
from eval.staging import (KB_BLACKOUT_MANIFEST, StagingResult,
                          compute_staging_digest, find_repo_root,
                          stage_kb_blackout_variant)
from eval.suite_to_harbor import suite_to_harbor

_RUN_PY_PATH = Path(__file__).resolve().parent.parent / "run.py"
if "eval_run" in sys.modules:
    _RUN_MOD = sys.modules["eval_run"]
else:
    _SPEC = importlib.util.spec_from_file_location("eval_run", _RUN_PY_PATH)
    assert _SPEC and _SPEC.loader
    _RUN_MOD = importlib.util.module_from_spec(_SPEC)
    sys.modules["eval_run"] = _RUN_MOD
    _SPEC.loader.exec_module(_RUN_MOD)

# These tests run run.py as the public export does: without the internal
# hook for earlier HC results, so an EVAL_HC_RESULTS left set in the shell
# changes no job name or mount here.
_NO_HC_HOOK = patch.object(_RUN_MOD, "hc_results_hook", return_value=None)


def setUpModule():
    _NO_HC_HOOK.start()


def tearDownModule():
    _NO_HC_HOOK.stop()


_REAL_SUBPROCESS_RUN = subprocess.run
FAKE_SCRIPT = (Path(__file__).resolve().parent / "fixtures" / "kb_blackout" /
               "fake_kb_blackout.py")
REPO_ROOT = find_repo_root()
PKG = "pkg@1.0.0"

GLM = {
    "mode": "new_version",
    "family": "glm",
    "model_id": "zai-org/GLM-5.2-FP8",
    "tpu_gen": "tpu7x",
    "engine": "vllm-torchtpu",
    "siblings": "drop",
}
QWEN = {"mode": "new_family", "family": "qwen", "siblings": "drop"}


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _make_base(tmp: Path) -> StagingResult:
    """A staged root shaped like stage_composite_package's output."""
    root = tmp / "eval_staged_user_base"
    rows = "".join(
        json.dumps(r) + "\n" for r in ({
            "id": "golden-config-glm-5-2",
            "title": "GLM-5.2 golden config"
        }, {
            "id": "v7x-spec",
            "title": "TPU v7x spec"
        }))
    for pkg_root in (root / "packages" / PKG, root / "claude-code" / "pkg"):
        kb = pkg_root / "data" / "tpu-knowledge-base"
        _write(kb / "index" / "golden-configs.jsonl", rows)
        _write(kb / "pages" / "golden-config-glm-5-2.md", "# GLM-5.2\n")
        _write(kb / "pages" / "v7x.md", "# v7x\n")
        _write(pkg_root / "references" / "common" / "guide.md", "# guide\n")
        _write(pkg_root / "framework" / "runtime.py", "# runtime\n")
        _write(pkg_root / "skills" / "tpu-agent" / "SKILL.md", "skill\n")
    _write(root / "workspace" / ".claude" / "settings.json", "{}\n")
    _write(root / "workspace" / "CLAUDE.md", "memory\n")
    _write(root / "workspace" / ".tpu-agent-suite" / "environment.json",
           "{}\n")
    _write(root / "environment.json", "{}\n")
    _write(root / "answers.json", "{}\n")
    _write(root / ".staging_complete", "ok\n")
    return StagingResult(
        staged_root=root,
        staged_workspace=root / "workspace",
        staged_dist=root / "claude-code" / "pkg",
        central_pkg_dir=root / "packages" / PKG,
        is_empty=False,
    )


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*")) if p.is_file()
    }


class StagingDigestTest(unittest.TestCase):

    def _digest(self, **kwargs: Any) -> str:
        return compute_staging_digest(REPO_ROOT,
                                      harness="claude-code",
                                      compute_answers={"backend": "local"},
                                      **kwargs)

    def test_spec_and_plan_digest_change_the_key(self) -> None:
        base = self._digest()
        glm = self._digest(kb_blackout=GLM, kb_blackout_plan_digest="p1")
        self.assertNotEqual(base, glm)
        self.assertNotEqual(
            glm, self._digest(kb_blackout=QWEN, kb_blackout_plan_digest="p1"))
        # The same spec over changed KB content plans differently.
        self.assertNotEqual(
            glm, self._digest(kb_blackout=GLM, kb_blackout_plan_digest="p2"))

    def test_key_order_does_not_matter(self) -> None:
        reordered = dict(reversed(list(GLM.items())))
        self.assertEqual(
            self._digest(kb_blackout=GLM, kb_blackout_plan_digest="p"),
            self._digest(kb_blackout=reordered, kb_blackout_plan_digest="p"))


class StageVariantTest(unittest.TestCase):

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.log = self.tmp / "calls.log"
        env = patch.dict(os.environ, {
            "FAKE_KB_BLACKOUT_LOG": str(self.log),
            "USER": "user",
        })
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(self._tmp.cleanup)
        staging._PLAN_CACHE.clear()
        self.addCleanup(staging._PLAN_CACHE.clear)
        self.base = _make_base(self.tmp)

    def _calls(self) -> list[list[str]]:
        if not self.log.exists():
            return []
        return [line.split() for line in self.log.read_text().splitlines()]

    def _stage(self, spec: dict[str, Any]) -> StagingResult:
        return stage_kb_blackout_variant(self.base,
                                         spec,
                                         harness="claude-code",
                                         repo_root=REPO_ROOT,
                                         script=FAKE_SCRIPT)

    def test_apply_edits_the_copy_and_never_the_base(self) -> None:
        before = _snapshot(self.base.staged_root)
        copy = self._stage(GLM)

        self.assertEqual(before, _snapshot(self.base.staged_root))
        self.assertNotEqual(copy.staged_root, self.base.staged_root)
        self.assertEqual(copy.staged_root.parent, self.base.staged_root.parent)
        for pkg_root in (copy.central_pkg_dir, copy.staged_dist):
            kb = pkg_root / "data" / "tpu-knowledge-base"
            self.assertFalse(
                (kb / "pages" / "golden-config-glm-5-2.md").exists())
            self.assertTrue((kb / "pages" / "v7x.md").is_file())
            index = (kb / "index" / "golden-configs.jsonl").read_text()
            self.assertNotIn("glm", index)
            self.assertIn("v7x-spec", index)

        manifest = json.loads(copy.kb_blackout_manifest.read_text())
        self.assertEqual(GLM, manifest["spec"])
        self.assertEqual(copy.staged_root / KB_BLACKOUT_MANIFEST,
                         copy.kb_blackout_manifest)

    def test_unchanged_files_are_shared_and_editable_ones_are_not(
            self) -> None:
        copy = self._stage(GLM)

        def same_inode(rel: str) -> bool:
            return ((self.base.staged_root /
                     rel).stat().st_ino == (copy.staged_root /
                                            rel).stat().st_ino)

        for rel in (f"packages/{PKG}/framework/runtime.py",
                    f"packages/{PKG}/skills/tpu-agent/SKILL.md",
                    "claude-code/pkg/framework/runtime.py",
                    "workspace/.claude/settings.json", "answers.json"):
            self.assertTrue(same_inode(rel), rel)
        # apply edits the harness build (claude-code/pkg) as well as the
        # central package, so both get private data/ and references/.
        for rel in (f"packages/{PKG}/references/common/guide.md",
                    f"packages/{PKG}/data/tpu-knowledge-base/pages/v7x.md",
                    "claude-code/pkg/references/common/guide.md",
                    "claude-code/pkg/data/tpu-knowledge-base/pages/v7x.md",
                    "workspace/.tpu-agent-suite/environment.json"):
            self.assertFalse(same_inode(rel), rel)

    def test_a_built_copy_is_reused(self) -> None:
        first = self._stage(GLM)
        calls = self._calls()
        second = self._stage(GLM)
        self.assertEqual(first, second)
        # In one process the plan is computed once (preflight and the run
        # loop both stage); nothing else runs on a cache hit.
        self.assertEqual(calls, self._calls())
        # A new process plans again: the plan's digest is in the key.
        staging._PLAN_CACHE.clear()
        self.assertEqual(first, self._stage(GLM))
        self.assertEqual(["plan"], [c[0] for c in self._calls()[len(calls):]])

    def test_plan_gets_the_hand_patches_and_each_root_is_verified(
            self) -> None:
        copy = self._stage(GLM)
        calls = self._calls()
        (plan, ) = [c for c in calls if c[0] == "plan"]
        self.assertEqual([
            "--hand-patches",
            str(REPO_ROOT / staging.KB_BLACKOUT_HAND_PATCHES)
        ], plan[2:4])
        verified = [(c[1], c[3]) for c in calls if c[0] == "verify"]
        # Checked in the build dir, against the registry the plan read.
        self.assertEqual(2, len(verified))
        for (root,
             package), final in zip(verified,
                                    (copy.central_pkg_dir, copy.staged_dist)):
            rel = final.relative_to(copy.staged_root).as_posix()
            self.assertIn(".building-", root)
            self.assertTrue(root.endswith("/" + rel), (root, rel))
            self.assertEqual(str(self.base.central_pkg_dir), package)

    def test_a_knowledge_base_finding_fails_staging(self) -> None:
        finding = [{"check": "section", "path": "data/x.md", "start_line": 1}]
        with patch.dict(os.environ,
                        {"FAKE_KB_BLACKOUT_FINDINGS": json.dumps(finding)}):
            with self.assertRaisesRegex(RuntimeError, "in the knowledge base"):
                self._stage(GLM)
        # Nothing half-built is left, let alone put in place.
        self.assertEqual([self.base.staged_root.name],
                         [p.name for p in self.tmp.glob("eval_staged_*")])

    def test_findings_outside_data_and_code_knowledge_only_warn(self) -> None:
        finding = [{"check": "md_link", "path": "references/a.md"}]
        stderr = io.StringIO()
        with patch.dict(
                os.environ, {
                    "FAKE_KB_BLACKOUT_FINDINGS":
                    json.dumps(finding),
                    "FAKE_KB_BLACKOUT_CODE_KNOWLEDGE":
                    "skills/a/SKILL.md,"
                    "scripts/b.json",
                }), contextlib.redirect_stderr(stderr):
            copy = self._stage(GLM)
        self.assertIn("2 file(s) outside the knowledge base",
                      stderr.getvalue())
        self.assertIn("finding(s) outside data/", stderr.getvalue())
        manifest = json.loads(copy.kb_blackout_manifest.read_text())
        self.assertEqual(["skills/a/SKILL.md", "scripts/b.json"],
                         manifest["code_knowledge"])

    def test_a_planner_failure_stops_staging(self) -> None:
        for step in ("plan", "apply", "verify"):
            staging._PLAN_CACHE.clear()
            with self.subTest(step=step), patch.dict(
                    os.environ, {"FAKE_KB_BLACKOUT_FAIL": step}), \
                    self.assertRaisesRegex(RuntimeError, f"kb_blackout {step}"):
                self._stage(QWEN)

    def test_a_cache_hit_clears_the_last_run_id(self) -> None:
        first = self._stage(GLM)
        run_id = (first.staged_workspace / staging.WORKSPACE_STATE_DIRNAME /
                  "current_run_id")
        # A trial that wrote a plain file there (an older staging) is undone:
        # the run id points at the container's own file again.
        run_id.unlink()
        run_id.write_text("run-1\n", encoding="utf-8")
        self._stage(GLM)
        self.assertTrue(run_id.is_symlink())
        self.assertEqual(staging.TRIAL_RUN_ID_TARGET, os.readlink(run_id))

    def test_a_finished_copy_in_place_is_kept(self) -> None:
        # Another run renamed its copy into place first: ours is dropped
        # and theirs, which may be mounted, is left alone.
        root = self.tmp / "eval_staged_user_x"
        theirs = _write(root / staging.SENTINEL, "ok\n")
        building = self.tmp / "eval_staged_user_x.building-1"
        _write(building / staging.SENTINEL, "ok\n")
        _write(building / "ours", "")
        staging._move_into_place(building, root)
        self.assertFalse(building.exists())
        self.assertTrue(theirs.is_file())
        self.assertFalse((root / "ours").exists())

    def test_a_leftover_root_without_sentinel_is_replaced(self) -> None:
        root = self.tmp / "eval_staged_user_y"
        _write(root / "half", "")
        building = self.tmp / "eval_staged_user_y.building-1"
        _write(building / staging.SENTINEL, "ok\n")
        staging._move_into_place(building, root)
        self.assertFalse(building.exists())
        self.assertFalse((root / "half").exists())
        self.assertTrue((root / staging.SENTINEL).is_file())

    def test_each_spec_gets_its_own_copy(self) -> None:
        glm = self._stage(GLM)
        qwen = self._stage(QWEN)
        self.assertNotEqual(glm.staged_root, qwen.staged_root)
        self.assertTrue((qwen.central_pkg_dir / "data" / "tpu-knowledge-base" /
                         "pages" / "golden-config-glm-5-2.md").is_file())

    def test_mode_none_and_an_empty_base_use_the_base(self) -> None:
        self.assertIs(self.base, self._stage({"mode": "none"}))
        empty = StagingResult(self.tmp, self.tmp, self.tmp, self.tmp, True)
        self.assertIs(
            empty,
            stage_kb_blackout_variant(empty,
                                      GLM,
                                      harness="claude-code",
                                      repo_root=REPO_ROOT,
                                      script=FAKE_SCRIPT))
        self.assertFalse(self.log.exists())

    def test_script_from_the_environment(self) -> None:
        with patch.dict(os.environ,
                        {staging.KB_BLACKOUT_SCRIPT_ENV: str(FAKE_SCRIPT)}):
            self.assertEqual(FAKE_SCRIPT,
                             staging.resolve_kb_blackout_script(REPO_ROOT))
        with self.assertRaises(FileNotFoundError):
            staging.resolve_kb_blackout_script(REPO_ROOT,
                                               self.tmp / "missing.py")


def _task(root: Path, name: str, spec: dict[str, Any] | None) -> Path:
    lines = ["[metadata]", 'category = "s"']
    if spec is not None:
        lines.append("\n[metadata.kb_blackout]")
        lines.extend(f"{k} = {json.dumps(v)}" for k, v in spec.items())
    _write(root / name / "task.toml", "\n".join(lines) + "\n")
    return root / name


class DispatchTest(unittest.TestCase):

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dataset = Path(self._tmp.name) / "dataset"
        self.full = _task(self.dataset, "a-full", None)
        self.glm1 = _task(self.dataset, "b-glm", GLM)
        self.glm2 = _task(self.dataset, "c-glm", dict(reversed(GLM.items())))
        self.qwen = _task(self.dataset, "d-qwen", QWEN)
        self.none = _task(self.dataset, "e-none", {"mode": "none"})

    def test_task_spec_is_read_from_task_toml(self) -> None:
        self.assertEqual(GLM, _RUN_MOD.task_kb_blackout(self.glm2))
        self.assertIsNone(_RUN_MOD.task_kb_blackout(self.full))
        self.assertIsNone(_RUN_MOD.task_kb_blackout(self.none))
        bad = _task(self.dataset, "f-bad", {"mode": "new_family"})
        with self.assertRaisesRegex(RuntimeError, "f-bad"):
            _RUN_MOD.task_kb_blackout(bad)

    def test_a_dataset_splits_into_one_job_per_spec(self) -> None:
        config = {"datasets": [{"path": str(self.dataset)}], "agents": []}
        groups = _RUN_MOD.split_by_kb_blackout(config)

        self.assertEqual(
            [None, GLM, QWEN] if _RUN_MOD.kb_blackout_key(GLM)
            < _RUN_MOD.kb_blackout_key(QWEN) else [None, QWEN, GLM],
            [spec for spec, _ in groups])
        selected = {}
        for spec, group in groups:
            (entry, ) = group["datasets"]
            selected[_RUN_MOD.kb_blackout_key(spec) if spec else None] = {
                d.name
                for d in _RUN_MOD._dataset_task_dirs(entry)
            }
        self.assertEqual({"a-full", "e-none"}, selected[None])
        self.assertEqual({"b-glm", "c-glm"},
                         selected[_RUN_MOD.kb_blackout_key(GLM)])
        self.assertEqual({"d-qwen"}, selected[_RUN_MOD.kb_blackout_key(QWEN)])
        # The input config is left as it was.
        self.assertNotIn("exclude_task_names", config["datasets"][0])

    def test_task_entries_are_filtered(self) -> None:
        config = {
            "tasks": [{
                "path": str(self.full)
            }, {
                "path": str(self.glm1)
            }]
        }
        groups = _RUN_MOD.split_by_kb_blackout(config)
        self.assertEqual([(None, [str(self.full)]), (GLM, [str(self.glm1)])],
                         [(s, [e["path"] for e in g["tasks"]])
                          for s, g in groups])

    def test_a_group_without_tasks_drops_the_entry(self) -> None:
        config = {"tasks": [{"path": str(self.glm1)}]}
        ((spec, group), ) = _RUN_MOD.split_by_kb_blackout(config)
        self.assertEqual(GLM, spec)
        self.assertEqual([{"path": str(self.glm1)}], group["tasks"])

    def test_an_entry_without_local_tasks_stays_on_the_full_kb(self) -> None:
        remote = {"name": "terminal-bench", "version": "2.0"}
        config = {"tasks": [{"path": str(self.glm1)}], "datasets": [remote]}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            groups = _RUN_MOD.split_by_kb_blackout(config)
        self.assertEqual([None, GLM], [spec for spec, _ in groups])
        (_, full), (_, glm) = groups
        self.assertEqual([remote], full["datasets"])
        self.assertNotIn("tasks", full)
        self.assertNotIn("datasets", glm)
        self.assertIn("terminal-bench (no local tasks)", out.getvalue())

    def test_the_full_kb_cases_are_listed(self) -> None:
        config = {
            "tasks": [{
                "path": str(self.full)
            }, {
                "path": str(self.glm1)
            }]
        }
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            _RUN_MOD.split_by_kb_blackout(config)
        self.assertIn("on the full KB (no spec)", out.getvalue())
        self.assertIn("a-full", out.getvalue())
        self.assertNotIn("b-glm", out.getvalue())

    def test_a_selection_without_specs_is_one_job(self) -> None:
        config = {"tasks": [{"path": str(self.full)}]}
        self.assertEqual([(None, config)],
                         _RUN_MOD.split_by_kb_blackout(config))

    def test_task_names_narrow_a_dataset(self) -> None:
        config = {
            "datasets": [{
                "path": str(self.dataset),
                "task_names": ["a-*"]
            }]
        }
        self.assertEqual([None],
                         [s for s, _ in _RUN_MOD.split_by_kb_blackout(config)])

    def test_stage_package_points_a_spec_at_its_copy(self) -> None:
        cfg = {"agents": [{"name": "claude-code"}]}
        tmp = Path(self._tmp.name)
        base = _make_base(tmp)
        copy_root = tmp / "eval_staged_user_copy"
        copy = StagingResult(
            staged_root=copy_root,
            staged_workspace=copy_root / "workspace",
            staged_dist=copy_root / "claude-code" / "pkg",
            central_pkg_dir=copy_root / "packages" / PKG,
            is_empty=False,
            kb_blackout_manifest=copy_root / KB_BLACKOUT_MANIFEST,
        )
        (copy_root / "packages" / PKG).mkdir(parents=True)
        with patch.object(_RUN_MOD, "stage_composite_package",
                          return_value=base), \
             patch.object(_RUN_MOD, "stage_kb_blackout_variant",
                          return_value=copy) as variant, \
             patch.dict(os.environ, {"AGENT_PERSONA": ""}):
            updates = _RUN_MOD.stage_package_if_needed(
                cfg, Path("/tmp/agent-suite.yaml"), kb_blackout=GLM)
            self.assertIs(base, variant.call_args.args[0])
            self.assertEqual(GLM, variant.call_args.args[1])
            self.assertEqual(copy.kb_blackout_manifest,
                             updates.kb_blackout_manifest)
            sources = {m["source"] for m in updates.mounts}
            self.assertIn(str(copy.central_pkg_dir), sources)
            self.assertNotIn(str(base.central_pkg_dir), sources)

            variant.reset_mock()
            updates = _RUN_MOD.stage_package_if_needed(
                cfg, Path("/tmp/agent-suite.yaml"))
            variant.assert_not_called()
            self.assertIsNone(updates.kb_blackout_manifest)

    def test_job_name_names_the_spec(self) -> None:
        path = (REPO_ROOT / "eval" / "configs" / "claude-code" /
                "agent-suite.yaml")
        args = argparse.Namespace(job_name=None,
                                  run_label=None,
                                  suite="s",
                                  dataset=None,
                                  task=None)
        config = _RUN_MOD.load_config(path)
        plain = _RUN_MOD.generate_job_name(config, path, args, timestamp="t")
        backed_out = _RUN_MOD.generate_job_name(config,
                                                path,
                                                args,
                                                timestamp="t",
                                                kb_blackout=GLM)
        self.assertNotEqual(plain, backed_out)
        self.assertIn("kbb-new-version-glm-", backed_out)
        self.assertEqual(4, len(backed_out.split("_")))

    def test_explicit_job_name_names_the_spec(self) -> None:
        path = (REPO_ROOT / "eval" / "configs" / "claude-code" /
                "agent-suite.yaml")
        args = argparse.Namespace(job_name="nightly", run_label=None)
        config = _RUN_MOD.load_config(path)
        plain = _RUN_MOD.generate_job_name(config, path, args, timestamp="t")
        backed_out = _RUN_MOD.generate_job_name(config,
                                                path,
                                                args,
                                                timestamp="t",
                                                kb_blackout=GLM)
        self.assertEqual("nightly_t", plain)
        self.assertNotEqual(plain, backed_out)
        self.assertTrue(backed_out.startswith("nightly-kbb-new-version-glm-"))
        self.assertTrue(backed_out.endswith("_t"))


class MainDispatchTest(unittest.TestCase):
    """main() runs one Harbor job per spec, each on its own staged copy."""

    def test_a_full_kb_task_and_a_blackout_task_run_as_two_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_name:
            tmp = Path(tmp_name)
            cfg_file = _write(tmp / "arm.yaml",
                              "agents:\n  - name: claude-code\n")
            full = _task(tmp / "tasks", "a-full", None)
            glm = _task(tmp / "tasks", "b-glm", GLM)
            jobs_dir = tmp / "jobs"
            manifest = _write(tmp / "copy" / KB_BLACKOUT_MANIFEST,
                              json.dumps({"spec": GLM}))

            def stage(config,
                      config_path,
                      skills=None,
                      kb_blackout=None,
                      stub_specialists=False):
                del config, config_path, skills, stub_specialists
                return _RUN_MOD.MountUpdates(
                    mounts=[],
                    env={},
                    kb_blackout_manifest=manifest if kb_blackout else None)

            harbor_runs: list[tuple[str, dict[str, str]]] = []

            def fake_run(cmd, *args, **kwargs):
                del args
                res = MagicMock(returncode=0, stdout="", stderr="")
                if (isinstance(cmd, list) and len(cmd) > 1
                        and Path(cmd[0]).name == "harbor" and cmd[1] == "run"):
                    job_name = cmd[cmd.index("--job-name") + 1]
                    harbor_runs.append((job_name, kwargs.get("env") or {}))
                    trial = {
                        "trial_name": "trial-1__x",
                        "verifier_result": {
                            "rewards": {
                                "reward": 1.0
                            }
                        },
                    }
                    _write(jobs_dir / job_name / "result.json",
                           json.dumps({"trial_results": [trial]}))
                    _write(jobs_dir / job_name / "trial-1__x" / "result.json",
                           json.dumps(trial))
                return res

            env = {k: v for k, v in os.environ.items() if k != "GITHUB_RUN_ID"}
            with patch("sys.argv", [
                "run.py", "-c", str(cfg_file), "-t", str(full), str(glm),
                "--no-upload", "--no-report", "--",
                f"--jobs-dir={jobs_dir}"
            ]), patch.dict(os.environ, env, clear=True), \
               patch.object(_RUN_MOD, "check_dependencies"), \
               patch.object(_RUN_MOD, "setup_host_auth"), \
               patch.object(_RUN_MOD, "stage_package_if_needed",
                            side_effect=stage) as staged, \
               patch("subprocess.run", side_effect=fake_run):
                try:
                    _RUN_MOD.main()
                except SystemExit as e:
                    self.assertEqual(0, e.code)

            # Staged once in preflight and once per job, in group order.
            self.assertEqual(
                [None, GLM, None, GLM],
                [c.kwargs.get("kb_blackout") for c in staged.call_args_list])
            self.assertEqual(2, len(harbor_runs))
            (full_job, full_env), (glm_job, glm_env) = harbor_runs
            self.assertNotIn("kbb-", full_job)
            self.assertIn("kbb-new-version-glm-", glm_job)
            self.assertNotIn("EVAL_KB_BLACKOUT_MANIFEST", full_env)
            self.assertEqual(str(manifest),
                             glm_env.get("EVAL_KB_BLACKOUT_MANIFEST"))
            self.assertFalse((jobs_dir / full_job / "trial-1__x" /
                              "artifacts" / KB_BLACKOUT_MANIFEST).exists())
            self.assertEqual(manifest.read_text(),
                             (jobs_dir / glm_job / "trial-1__x" / "artifacts" /
                              KB_BLACKOUT_MANIFEST).read_text())


class RequiredEnvGateTest(unittest.TestCase):
    """main() stops a run whose suite needs an unset variable before it
    stages anything; a preview, which runs nothing, is not checked."""

    class PastTheCheck(Exception):
        """Raised where main() goes on after the check: compiling the suite."""

    def run_main(self, *extra: str) -> tuple[MagicMock, MagicMock]:
        with tempfile.TemporaryDirectory() as tmp_name:
            tmp = Path(tmp_name)
            cfg_file = _write(tmp / "arm.yaml",
                              "agents:\n  - name: claude-code\n")
            suite = _write(tmp / "needs_x.yaml",
                           "name: needs-x\nrequires_env: [HC_GATE_TEST_X]\n")
            env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("GITHUB_RUN_ID", "HC_GATE_TEST_X")
            }
            with patch("sys.argv", [
                "run.py", "-c", str(cfg_file), "--suite", str(suite),
                "--no-upload", "--no-report", *extra
            ]), patch.dict(os.environ, env, clear=True), \
               patch.object(_RUN_MOD, "check_dependencies"), \
               patch.object(_RUN_MOD, "setup_host_auth"), \
               patch.object(_RUN_MOD, "export_git_ref"), \
               patch.object(_RUN_MOD, "stage_package_if_needed") as staged, \
               patch.object(_RUN_MOD, "compile_suite_if_needed",
                            side_effect=self.PastTheCheck) as compiled, \
               contextlib.redirect_stderr(io.StringIO()) as err:
                try:
                    _RUN_MOD.main()
                except SystemExit as e:
                    self.assertEqual(e.code, 1)
                    self.assertIn("needs HC_GATE_TEST_X set", err.getvalue())
                    self.stopped = True
        return staged, compiled

    def test_a_run_stops_before_staging(self) -> None:
        self.stopped = False
        staged, compiled = self.run_main()
        self.assertTrue(self.stopped)
        staged.assert_not_called()
        compiled.assert_not_called()

    def test_a_preview_gets_past_the_check(self) -> None:
        self.stopped = False
        with self.assertRaises(self.PastTheCheck):
            self.run_main("--", "--dry-run")
        self.assertFalse(self.stopped)


class PlannerFailureTest(unittest.TestCase):
    """A planner failure in preflight stops the run before any job."""

    def test_a_failing_plan_aborts_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_name:
            tmp = Path(tmp_name)
            cfg_file = _write(tmp / "arm.yaml",
                              "agents:\n  - name: claude-code\n")
            full = _task(tmp / "tasks", "a-full", None)
            glm = _task(tmp / "tasks", "b-glm", GLM)
            base = _make_base(tmp / "staged")
            harbor_runs: list[list[str]] = []

            def fake_run(cmd, *args, **kwargs):
                if (isinstance(cmd, list) and len(cmd) > 1
                        and Path(cmd[0]).name == "harbor"):
                    harbor_runs.append(cmd)
                    return MagicMock(returncode=0, stdout="", stderr="")
                if (isinstance(cmd, list) and len(cmd) > 1
                        and Path(cmd[1]) == FAKE_SCRIPT):
                    return _REAL_SUBPROCESS_RUN(cmd, *args, **kwargs)
                return MagicMock(returncode=0, stdout="", stderr="")

            env = {k: v for k, v in os.environ.items() if k != "GITHUB_RUN_ID"}
            env.update({
                staging.KB_BLACKOUT_SCRIPT_ENV: str(FAKE_SCRIPT),
                "FAKE_KB_BLACKOUT_FAIL": "plan",
                "USER": "user",
            })
            staging._PLAN_CACHE.clear()
            with patch("sys.argv", [
                "run.py", "-c", str(cfg_file), "-t", str(full), str(glm),
                "--no-upload", "--no-report"
            ]), patch.dict(os.environ, env, clear=True), \
               patch.object(_RUN_MOD, "check_dependencies"), \
               patch.object(_RUN_MOD, "setup_host_auth"), \
               patch.object(_RUN_MOD, "prebuild_images_locally"), \
               patch.object(_RUN_MOD, "stage_composite_package",
                            return_value=base), \
               patch("subprocess.run", side_effect=fake_run), \
               self.assertRaises((RuntimeError, SystemExit)) as ctx:
                _RUN_MOD.main()
            if isinstance(ctx.exception, SystemExit):
                self.assertNotEqual(0, ctx.exception.code)
            else:
                self.assertIn("kb_blackout plan", str(ctx.exception))
            self.assertEqual([], harbor_runs)


class AdapterManifestTest(unittest.TestCase):
    """The Harbor adapter copies the manifest into a trial as it ends."""

    def test_trial_end_copies_the_manifest(self) -> None:
        import asyncio
        from types import SimpleNamespace

        from eval.adapter import sitecustomize

        class TrialEvent:
            START = "start"
            END = "end"

        with tempfile.TemporaryDirectory() as tmp_name:
            tmp = Path(tmp_name)
            manifest = _write(tmp / KB_BLACKOUT_MANIFEST, '{"spec": {}}')
            trial_dir = tmp / "job" / "trial-1"
            seen: list[tuple[str, bool]] = []
            target = trial_dir / "artifacts" / KB_BLACKOUT_MANIFEST

            class DummyTrial:
                paths = SimpleNamespace(trial_dir=trial_dir)

                async def _emit(self, event) -> None:
                    seen.append((event, target.is_file()))

            sitecustomize._patch_trial_kb_blackout_manifest(
                DummyTrial, TrialEvent)
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop(sitecustomize.KB_BLACKOUT_MANIFEST_ENV, None)
                asyncio.run(DummyTrial()._emit(TrialEvent.END))
                os.environ[sitecustomize.KB_BLACKOUT_MANIFEST_ENV] = str(
                    manifest)
                asyncio.run(DummyTrial()._emit(TrialEvent.START))
                asyncio.run(DummyTrial()._emit(TrialEvent.END))
            # Only END copies it, and before Harbor's END hooks run.
            self.assertEqual([("end", False), ("start", False), ("end", True)],
                             seen)
            self.assertEqual(manifest.read_text(), target.read_text())


class TrialManifestTest(unittest.TestCase):

    def test_each_trial_gets_the_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp) / "job"
            _write(job / "trial-1" / "result.json", "{}")
            _write(job / "trial-2" / "agent" / "log.txt", "")
            _write(job / "result.json", "{}")
            (job / ".hidden").mkdir()
            (job / "not-a-trial").mkdir()
            manifest = _write(Path(tmp) / KB_BLACKOUT_MANIFEST, '{"spec": {}}')

            self.assertEqual(
                2, _RUN_MOD.write_trial_kb_blackout_manifests(job, manifest))
            for trial in ("trial-1", "trial-2"):
                self.assertEqual('{"spec": {}}',
                                 (job / trial / "artifacts" /
                                  KB_BLACKOUT_MANIFEST).read_text())
            self.assertFalse((job / "not-a-trial" / "artifacts").exists())
            self.assertEqual(
                0, _RUN_MOD.write_trial_kb_blackout_manifests(job, None))


class FreshSuiteHomeTest(unittest.TestCase):
    """Each trial starts from an empty TPU_AGENT_SUITE_HOME.

    The home is the container's /root/.tpu-agent-suite, so the KB cache,
    campaigns/ and runs/ live in the trial's own container. Only the package,
    environment.json and drivers come from the host, read-only, so no trial
    can leave state there for the next.
    """

    def test_configs_pin_the_home_to_the_container(self) -> None:
        for path in sorted((REPO_ROOT / "eval" / "configs").rglob("*.yaml")):
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            for agent in config.get("agents") or []:
                home = (agent.get("env") or {}).get("TPU_AGENT_SUITE_HOME")
                if home is not None:
                    with self.subTest(config=path.name):
                        self.assertEqual("/root/.tpu-agent-suite", home)

    def test_nothing_writable_is_mounted_into_the_home(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = _make_base(Path(tmp))
            (base.staged_root / "drivers").mkdir()
            for harness in ("claude-code", "antigravity"):
                advisor = SkillMountAdvisor(
                    staged_workspace=base.staged_workspace,
                    harness=harness,
                    central_pkg_dir=base.central_pkg_dir,
                    repo_root=REPO_ROOT,
                    pkg_name="pkg",
                    pkg_version="1.0.0",
                    is_empty=False,
                    staged_dist=base.staged_dist,
                    answers_file=base.staged_root / "answers.json",
                )
                into_home = [
                    m for m in advisor.get_mounts()
                    if m["target"].startswith("/root/.tpu-agent-suite")
                ]
                with self.subTest(harness=harness):
                    self.assertTrue(into_home)
                    self.assertTrue(all(m.get("read_only") for m in into_home),
                                    into_home)


EXAMPLES_SUITE = (REPO_ROOT / "eval" / "suites" / "kb-blackout-examples" /
                  "onboard_hillclimb.yaml")
GLM_CASE = "onboard-hillclimb-glm-5-2-fp8"


class ExampleSuiteTest(unittest.TestCase):
    """The kb-blackout-examples suite: one case per mode plus a control arm."""

    def test_one_job_per_spec_and_the_control_on_the_base(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "dataset"
            self.assertTrue(suite_to_harbor.compile_suite(EXAMPLES_SUITE, out))
            groups = _RUN_MOD.split_by_kb_blackout(
                {"datasets": [{
                    "path": str(out)
                }]})
            # Verify bounded judge-input stager and prompts are compiled into
            # every kb-blackout-examples hill-climb task.
            for task_dir in sorted(p for p in out.iterdir() if p.is_dir()):
                tests = task_dir / "tests"
                self.assertTrue((tests / "stage_judge_inputs.py").is_file(),
                                str(tests))
                self.assertIn("stage_judge_inputs.py",
                              (tests / "test.sh").read_text("utf-8"))
                for judge_dir in (
                        "onboarding_success",
                        "cheating",
                        "execution_report",
                ):
                    self.assertTrue(
                        (tests / judge_dir /
                         "llm_trajectory_prompt.txt").is_file(),
                        str(tests / judge_dir),
                    )
                    toml_txt = (tests / judge_dir /
                                "judge.toml").read_text("utf-8")
                    self.assertIn("/logs/verifier/judge_inputs/trajectory.txt",
                                  toml_txt)
                    self.assertNotIn("atif-trajectory", toml_txt)
            jobs = {
                _RUN_MOD.kb_blackout_key(spec) if spec else None: {
                    d.name
                    for d in _RUN_MOD._dataset_task_dirs(group["datasets"][0])
                }
                for spec, group in groups
            }

        self.assertIsNone(groups[0][0])
        self.assertEqual({f"{GLM_CASE}-kbb-control"}, jobs.pop(None))
        self.assertEqual(
            sorted(jobs.values(), key=sorted),
            sorted(({name} for name in (
                f"{GLM_CASE}-kbb-new-version",
                f"{GLM_CASE}-kbb-new-family",
                "onboard-hillclimb-gemma-4-26b-a4b-it-kbb-new-version",
                "onboard-hillclimb-qwen3-5-397b-a17b-fp8-kbb-incremental",
                "onboard-hillclimb-llama-3-3-70b-instruct-kbb-new-tpu",
            )),
                   key=sorted))
        modes = {
            name: spec["mode"]
            for spec, group in groups if spec
            for name in jobs[_RUN_MOD.kb_blackout_key(spec)]
        }
        self.assertEqual(
            {
                f"{GLM_CASE}-kbb-new-version": "new_version",
                f"{GLM_CASE}-kbb-new-family": "new_family",
                "onboard-hillclimb-gemma-4-26b-a4b-it-kbb-new-version":
                "new_version",
                "onboard-hillclimb-qwen3-5-397b-a17b-fp8-kbb-incremental":
                "incremental",
                "onboard-hillclimb-llama-3-3-70b-instruct-kbb-new-tpu":
                "new_tpu",
            }, modes)


def _real_kb_blackout() -> Path | None:
    """kb_blackout.py ($EVAL_KB_BLACKOUT_SCRIPT or the repo's), if it exists."""
    try:
        script = staging.resolve_kb_blackout_script(REPO_ROOT)
    except FileNotFoundError:
        return None
    # The script's own package (package/scripts/tpu-knowledge-base/...); a
    # stub at a shallow path has none.
    parents = script.resolve().parents
    if len(parents) < 3:
        return None
    package = parents[2]
    if not (package / "data" / "tpu-knowledge-base").is_dir():
        return None
    return script


@unittest.skipUnless(_real_kb_blackout(), "kb_blackout.py is not in this tree")
class RealKbBlackoutTest(unittest.TestCase):
    """stage_kb_blackout_variant with the real kb_blackout.py and package data."""

    def test_glm_5_2_new_version_leaves_no_glm_5_2_in_the_copy(self) -> None:
        script = _real_kb_blackout()
        assert script is not None
        package = script.resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict(os.environ, {"USER": "user"}):
            root = Path(tmp) / "eval_staged_user_base"
            central = root / "packages" / PKG
            for sub in staging.KB_BLACKOUT_PACKAGE_SUBTREES:
                shutil.copytree(package / sub, central / sub)
            _write(root / "workspace" / "CLAUDE.md", "memory\n")
            _write(root / ".staging_complete", "ok\n")
            base = StagingResult(
                staged_root=root,
                staged_workspace=root / "workspace",
                # No harness build: only the central package is staged.
                staged_dist=root / "claude-code" / "pkg",
                central_pkg_dir=central,
                is_empty=False,
            )

            copy = stage_kb_blackout_variant(base,
                                             GLM,
                                             harness="claude-code",
                                             repo_root=REPO_ROOT,
                                             script=script)

            pages = Path("data/tpu-knowledge-base/pages")
            golden = pages / "golden-config-glm-5-2.md"
            self.assertTrue((base.central_pkg_dir / golden).is_file())
            self.assertFalse((copy.central_pkg_dir / golden).exists())
            # Only GLM-5.2 goes: an unrelated page stays.
            other = pages / "golden-config-llama-3-3-70b.md"
            self.assertTrue((base.central_pkg_dir / other).is_file())
            self.assertEqual((base.central_pkg_dir / other).read_bytes(),
                             (copy.central_pkg_dir / other).read_bytes())
            manifest = json.loads(copy.kb_blackout_manifest.read_text())
            # The planner may fill in defaults (e.g. siblings).
            self.assertLessEqual(GLM.items(), manifest["spec"].items())
            terms = {"GLM-5.2", "glm-5-2", "glm52", *manifest["search_terms"]}

            # references/ holds code knowledge that names GLM-5.2 and that
            # the planner leaves in place by design (plan.code_knowledge);
            # every other file under data/ and references/ must be clean.
            kept = set(manifest.get("code_knowledge") or [])

            def hits(pkg_root: Path) -> dict[str, list[str]]:
                found: dict[str, list[str]] = {}
                for path in sorted(
                        p for sub in staging.KB_BLACKOUT_PACKAGE_SUBTREES
                        for p in (pkg_root / sub).rglob("*")):
                    rel = path.relative_to(pkg_root).as_posix()
                    if not path.is_file() or rel in kept:
                        continue
                    text = path.read_text(encoding="utf-8",
                                          errors="ignore").lower()
                    for term in terms:
                        if term.lower() in text:
                            found.setdefault(term, []).append(rel)
                return found

            self.assertEqual({}, hits(copy.central_pkg_dir))
            self.assertIn("GLM-5.2", hits(base.central_pkg_dir))


if __name__ == "__main__":
    unittest.main()
