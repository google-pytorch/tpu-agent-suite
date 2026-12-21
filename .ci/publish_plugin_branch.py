#!/usr/bin/env python3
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
"""Publish a compiled harness plugin tree to a `plugin/<harness>` branch."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REQUIRED_FILES_BY_HARNESS: dict[str, tuple[str, ...]] = {
    "antigravity": ("plugin.json", ),
    "claude-code": (
        ".claude-plugin/plugin.json",
        ".claude-plugin/marketplace.json",
    ),
    "codex": (
        ".codex-plugin/plugin.json",
        ".agents/plugins/marketplace.json",
    ),
}

BOT_NAME = "TPU Agent Suite Bot"
BOT_EMAIL = "tpu-agent-suite-feedback@google.com"


def _ignore_junk(_src: str, names: list[str]) -> set[str]:
    return {
        n
        for n in names
        if n in {"__pycache__", ".git", ".DS_Store"} or n.endswith(".pyc")
    }


def validate_plugin_tree(source_dir: Path, harness: str) -> None:
    """Verify `source_dir` contains the expected plugin & marketplace manifests."""
    if harness not in REQUIRED_FILES_BY_HARNESS:
        supported = ", ".join(sorted(REQUIRED_FILES_BY_HARNESS))
        raise ValueError(
            f"Unsupported harness {harness!r}; expected one of: {supported}")
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Plugin directory not found: {source_dir}")
    missing = [
        rel for rel in REQUIRED_FILES_BY_HARNESS[harness]
        if not (source_dir / rel).is_file()
    ]
    if missing:
        raise ValueError(
            f"Compiled {harness} plugin at {source_dir} is missing required "
            f"manifest(s): {', '.join(missing)}")


def _run_git(repo_dir: Path, args: list[str], env: dict[str, str]) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(
            f"git {' '.join(args)} failed (exit {proc.returncode}): {detail}")
    return proc.stdout.strip()


def publish_plugin_branch(
    *,
    source_dir: Path,
    harness: str,
    branch: str,
    repo_url: str = "",
    version: str,
    source_commit: str = "",
    dry_run: bool = False,
) -> dict[str, str | int | bool]:
    """Commit the compiled plugin tree onto `branch` (fast-forward if it exists)."""
    if not branch.startswith("plugin/"):
        raise ValueError(
            f"Refusing to publish branch {branch!r}: must start with 'plugin/'."
        )

    validate_plugin_tree(source_dir, harness)

    with tempfile.TemporaryDirectory(prefix="publish-plugin-") as tmp:
        stage_dir = Path(tmp) / "repo"
        stage_dir.mkdir()

        git_env = {
            **os.environ,
            "GIT_AUTHOR_NAME": BOT_NAME,
            "GIT_AUTHOR_EMAIL": BOT_EMAIL,
            "GIT_COMMITTER_NAME": BOT_NAME,
            "GIT_COMMITTER_EMAIL": BOT_EMAIL,
        }
        _run_git(stage_dir, ["init", "-q"], git_env)

        has_existing = False
        if not dry_run and repo_url:
            ls_out = _run_git(
                stage_dir,
                ["ls-remote", "--heads", repo_url, f"refs/heads/{branch}"],
                git_env,
            )
            if ls_out:
                _run_git(
                    stage_dir,
                    [
                        "fetch", "-q", "--depth=1", repo_url,
                        f"refs/heads/{branch}"
                    ],
                    git_env,
                )
                _run_git(stage_dir,
                         ["checkout", "-q", "-b", branch, "FETCH_HEAD"],
                         git_env)
                has_existing = True

        if not has_existing:
            _run_git(stage_dir, ["checkout", "-q", "--orphan", branch],
                     git_env)

        for entry in list(stage_dir.iterdir()):
            if entry.name == ".git":
                continue
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()

        shutil.copytree(source_dir,
                        stage_dir,
                        ignore=_ignore_junk,
                        symlinks=False,
                        dirs_exist_ok=True)

        _run_git(stage_dir, ["add", "-A"], git_env)

        msg = f"chore(plugin): publish {harness} plugin v{version}"
        if source_commit:
            msg += f"\n\nSource-Commit: {source_commit}"
        _run_git(
            stage_dir,
            [
                "-c", "commit.gpgsign=false", "commit", "-q", "--allow-empty",
                "-m", msg
            ],
            git_env,
        )
        commit_sha = _run_git(stage_dir, ["rev-parse", "HEAD"], git_env)
        file_count = len(
            _run_git(stage_dir, ["ls-files"], git_env).splitlines())

        pushed = False
        if not dry_run:
            if not repo_url:
                raise ValueError(
                    "--repo-url is required unless --dry-run is set")
            _run_git(
                stage_dir,
                ["push", repo_url, f"HEAD:refs/heads/{branch}"],
                git_env,
            )
            pushed = True

        return {
            "harness": harness,
            "branch": branch,
            "version": version,
            "commit": commit_sha,
            "files": file_count,
            "pushed": pushed,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--harness",
                        required=True,
                        choices=sorted(REQUIRED_FILES_BY_HARNESS))
    parser.add_argument("--branch", default="")
    parser.add_argument("--repo-url", default="")
    parser.add_argument("--version", required=True)
    parser.add_argument("--source-commit", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    result = publish_plugin_branch(
        source_dir=args.source_dir,
        harness=args.harness,
        branch=args.branch or f"plugin/{args.harness}",
        repo_url=args.repo_url,
        version=args.version,
        source_commit=args.source_commit,
        dry_run=args.dry_run,
    )
    action = "Published" if result["pushed"] else "Dry-run verified"
    print(f"{action} {result['harness']} v{result['version']} -> "
          f"{result['branch']} ({str(result['commit'])[:12]}, "
          f"{result['files']} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
