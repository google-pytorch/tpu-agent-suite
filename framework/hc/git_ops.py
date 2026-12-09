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
"""Detached bare-repository Git operations and managed worktree pool for `runtime.py hc`."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import uuid
from typing import Any, Iterator, Mapping, Sequence

from framework import jsonio, utils
from framework.hc import constants, paths, schemas

Path = pathlib.Path

WORKTREES_SUBDIR: str = paths.WORKTREES_SUBDIR
_WORKTREES_META_SUBDIR = "hc-worktrees"
_WORKTREE_ID_RE = re.compile(r"^wt-([1-9][0-9]*)$")
_WORKTREES_LOCK_FILENAME = ".worktrees.lock"
_VLLM_PLUGIN_PKG = "vllm_torchtpu"
_GIT_IDENTITY_ENV = {
    "GIT_AUTHOR_NAME": "TPU agent suite",
    "GIT_AUTHOR_EMAIL": "hc@tpu-agent-suite.local",
    "GIT_COMMITTER_NAME": "TPU agent suite",
    "GIT_COMMITTER_EMAIL": "hc@tpu-agent-suite.local",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "LC_ALL": "C",
}


def validate_worktree_id(worktree_id: str) -> str:
    """Validate and normalize a managed worktree slot ID (`wt-<N>`, `N >= 1`)."""
    if not isinstance(worktree_id, str):
        raise constants.ValidationError(
            f"invalid worktree ID {worktree_id!r}: expected 'wt-<N>'")
    cleaned = worktree_id.strip()
    if not _WORKTREE_ID_RE.fullmatch(cleaned):
        raise constants.ValidationError(
            f"invalid worktree ID {worktree_id!r}: expected 'wt-<N>' "
            "(positive integer without leading zeros)")
    return cleaned


def _worktree_number(worktree_id: str) -> int:
    return int(worktree_id.split("-", 1)[1])


def get_worktrees_root(workspace: str | Path) -> Path:
    """Return the managed worktrees root directory (`<workspace>/worktrees`)."""
    return Path(workspace) / WORKTREES_SUBDIR


def get_worktree_dir(workspace: str | Path, worktree_id: str) -> Path:
    """Return the detached source worktree directory (`<workspace>/worktrees/<id>`)."""
    return get_worktrees_root(workspace) / validate_worktree_id(worktree_id)


def get_worktrees_meta_root(campaign_id: int | str) -> Path:
    """Return `campaigns/<campaign-id>/git/hc-worktrees` (outside Git's `worktrees/` dir)."""
    return paths.get_campaign_git_dir(campaign_id) / _WORKTREES_META_SUBDIR


def get_worktree_meta_dir(campaign_id: int | str, worktree_id: str) -> Path:
    """Return `campaigns/<campaign-id>/git/hc-worktrees/<id>`."""
    return get_worktrees_meta_root(campaign_id) / validate_worktree_id(
        worktree_id)


def get_worktree_state_path(campaign_id: int | str, worktree_id: str) -> Path:
    """Return `campaigns/<campaign-id>/git/hc-worktrees/<id>/worktree_state.json`."""
    return get_worktree_meta_dir(
        campaign_id, worktree_id) / constants.WORKTREE_STATE_FILENAME


def get_git_index_path(campaign_id: int | str, worktree_id: str) -> Path:
    """Return `campaigns/<campaign-id>/git/hc-worktrees/<id>/index`."""
    return get_worktree_meta_dir(campaign_id, worktree_id) / "index"


def get_worktrees_lock_path(campaign_id: int | str) -> Path:
    """Return `campaigns/<campaign-id>/git/.worktrees.lock`."""
    return paths.get_campaign_git_dir(campaign_id) / _WORKTREES_LOCK_FILENAME


@contextlib.contextmanager
def lock_worktrees(campaign_id: int | str) -> Iterator[None]:
    """Acquire the exclusive per-campaign advisory worktree lock (`git/.worktrees.lock`)."""
    cid = paths.validate_campaign_id(campaign_id)
    with utils.path_lock(get_worktrees_lock_path(cid)):
        yield


def _require_dir_or_absent(path: Path, label: str) -> None:
    if path.is_symlink():
        raise constants.ValidationError(
            f"symlink forbidden at {label}: {path}")
    if path.exists() and not path.is_dir():
        raise constants.ValidationError(
            f"{label} must be a directory, got file: {path}")


def _validate_worktrees_root(workspace: Path,
                             *,
                             require_workspace_dir: bool = True) -> Path:
    if workspace.is_symlink():
        raise constants.ValidationError(f"workspace is a symlink: {workspace}")
    if require_workspace_dir and not workspace.is_dir():
        raise constants.ValidationError(
            f"workspace directory not found: {workspace}")
    wt_root = get_worktrees_root(workspace)
    _require_dir_or_absent(wt_root, "worktrees root")
    return wt_root


def _worktree_path_matches(state: WorktreeState, wt_dir: Path) -> bool:
    return state.worktree_path == str(wt_dir.resolve())


def _run_git(
    git_dir: Path,
    args: Sequence[str],
    *,
    work_tree: Path | None = None,
    index_file: Path | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    """Invoke `git -c gc.auto=0` against `git_dir` with explicit isolated environment."""
    resolved_git = git_dir.resolve()
    resolved_wt = work_tree.resolve() if work_tree is not None else None
    cmd = ["git", "-c", "gc.auto=0", f"--git-dir={resolved_git}"]
    if resolved_wt is not None:
        cmd.append(f"--work-tree={resolved_wt}")
    cmd.extend(args)

    env = os.environ.copy()
    env.update(_GIT_IDENTITY_ENV)
    if index_file is not None:
        env["GIT_INDEX_FILE"] = str(index_file.resolve())
    else:
        env.pop("GIT_INDEX_FILE", None)
    # Prevent ambient git environment variables from overriding explicit flags.
    env.pop("GIT_DIR", None)
    env.pop("GIT_WORK_TREE", None)

    run_cwd = (resolved_wt if resolved_wt is not None and resolved_wt.is_dir()
               else resolved_git if resolved_git.is_dir() else None)
    proc = subprocess.run(cmd,
                          cwd=run_cwd,
                          capture_output=True,
                          env=env,
                          check=False)
    if check and proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise constants.GitOperationError(
            f"git {' '.join(args[:3])} failed (exit {proc.returncode}): {stderr}"
        )
    return proc


def _stage_and_write_tree(git_dir: Path, work_tree: Path,
                          index_file: Path) -> str:
    """Stage all files (including `.gitignore` matches) into `index_file` and return tree SHA."""
    _run_git(git_dir, ["add", "--force", "-A"],
             work_tree=work_tree,
             index_file=index_file)
    return _run_git(git_dir, ["write-tree"],
                    index_file=index_file).stdout.decode("ascii").strip()


def validate_and_canonicalize_flags_file(
    flags_path: Path,
    *,
    base_server_args: str | None = None,
) -> dict[str, Any]:
    """Validate `flags_path` as canonical `__flags.json`, rewriting canonical form if needed."""
    if flags_path.is_symlink() or not flags_path.is_file():
        raise constants.ValidationError(
            f"missing required {constants.FLAGS_FILENAME} in worktree root")
    try:
        raw_text = flags_path.read_text(encoding="utf-8")
        parsed = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise constants.ValidationError(
            f"invalid JSON in {constants.FLAGS_FILENAME}: {exc}") from exc
    validated = schemas.validate_flags_dict(parsed,
                                            base_server_args=base_server_args)
    canonical_text = schemas.format_canonical_flags(validated)
    if raw_text != canonical_text:
        jsonio.write_text_atomic(flags_path, canonical_text, mkdir=False)
    return validated


def _file_has_conflict_marker(path: Path) -> int | None:
    """Return 1-based line number of first unresolved conflict marker, or None."""
    data = path.read_bytes()
    if b"\x00" in data:
        return None  # Binary blob; git never writes conflict markers to binary files.
    # Only flag `<<<<<<< ` / `>>>>>>> ` delimiters; a standalone `=======` line
    # underlines 7-character headings in reStructuredText and setext Markdown.
    for idx, line in enumerate(data.splitlines(), start=1):
        stripped = line.rstrip(b"\r")
        if stripped.startswith(b"<<<<<<< ") or stripped.startswith(
                b">>>>>>> "):
            return idx
    return None


def _find_worktree_anomaly(wt_dir: Path) -> str | None:
    """Return an error description if `wt_dir` contains any `.git` entry or symlink."""
    for dirpath, dirnames, filenames in os.walk(wt_dir, followlinks=False):
        current = Path(dirpath)
        if ".git" in dirnames or ".git" in filenames:
            return f"'.git' entry is forbidden inside worktree: {current / '.git'}"
        for name in (*dirnames, *filenames):
            entry = current / name
            if entry.is_symlink():
                return f"symlink forbidden inside worktree: {entry}"
    return None


def verify_worktree_hygiene(
    wt_dir: Path,
    *,
    conflicted_paths: Sequence[str] = (),
    base_server_args: str | None = None,
) -> None:
    """Verify a worktree has no `.git`, no symlinks, no unresolved conflicts, and valid `__flags.json`."""
    if wt_dir.is_symlink():
        raise constants.ValidationError(
            f"symlink forbidden at worktree path: {wt_dir}")
    if not wt_dir.is_dir():
        raise constants.ValidationError(
            f"worktree directory not found: {wt_dir}")
    anomaly = _find_worktree_anomaly(wt_dir)
    if anomaly is not None:
        raise constants.ValidationError(anomaly)

    for rel_str in conflicted_paths:
        try:
            rel = utils.safe_relative(rel_str, "conflicted_paths")
        except utils.TpuAgentSuiteError as exc:
            raise constants.GitOperationError(str(exc)) from exc
        fpath = wt_dir / rel
        if fpath.is_file():
            marker_line = _file_has_conflict_marker(fpath)
            if marker_line is not None:
                raise constants.ValidationError(
                    f"unresolved conflict marker in {rel.as_posix()}:{marker_line}"
                )

    validate_and_canonicalize_flags_file(wt_dir / constants.FLAGS_FILENAME,
                                         base_server_args=base_server_args)


@dataclasses.dataclass(frozen=True)
class WorktreeState:
    """Validated contents of `git/hc-worktrees/<id>/worktree_state.json`."""

    available: bool
    staged_parents: tuple[str, ...]
    prepared_tree_sha: str
    worktree_path: str
    staged_parent_ids: tuple[int, ...] | None = None
    conflicted_paths: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Any) -> WorktreeState:
        """Validate a decoded JSON object into a `WorktreeState`."""
        if not isinstance(data, dict):
            raise constants.GitOperationError(
                "worktree_state.json must be a JSON object")
        available = data.get("available")
        if not isinstance(available, bool):
            raise constants.GitOperationError(
                "corrupt available flag in worktree_state.json")
        parents = data.get("staged_parents")
        prepared_tree = data.get("prepared_tree_sha")
        parent_ids = data.get("staged_parent_ids")
        worktree_path = data.get("worktree_path")
        if (not isinstance(parents, list) or not (1 <= len(parents) <= 2)
                or not all(isinstance(p, str) and p for p in parents)
                or not isinstance(prepared_tree, str) or not prepared_tree
                or not isinstance(worktree_path, str)
                or not worktree_path.strip()):
            raise constants.GitOperationError("corrupt worktree_state.json")
        parsed_parent_ids: tuple[int, ...] | None = None
        if parent_ids is not None:
            if (not isinstance(parent_ids, list)
                    or len(parent_ids) != len(parents) or not all(
                        isinstance(pid, int) and not isinstance(pid, bool)
                        for pid in parent_ids)):
                raise constants.GitOperationError(
                    "corrupt staged_parent_ids in worktree_state.json")
            parsed_parent_ids = tuple(parent_ids)
        raw_conflicts = data.get("conflicted_paths", [])
        if not isinstance(raw_conflicts, list) or not all(
                isinstance(p, str) and bool(p) for p in raw_conflicts):
            raise constants.GitOperationError(
                "corrupt conflicted_paths in worktree_state.json")
        try:
            conflicted_paths = tuple(
                utils.safe_relative(p, "conflicted_paths").as_posix()
                for p in raw_conflicts)
        except utils.TpuAgentSuiteError as exc:
            raise constants.GitOperationError(str(exc)) from exc
        return cls(
            available=available,
            staged_parents=tuple(parents),
            prepared_tree_sha=prepared_tree,
            worktree_path=worktree_path,
            staged_parent_ids=parsed_parent_ids,
            conflicted_paths=conflicted_paths,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this `WorktreeState` to its JSON payload."""
        payload: dict[str, Any] = {
            "available": bool(self.available),
            "staged_parents": list(self.staged_parents),
            "prepared_tree_sha": self.prepared_tree_sha,
            "conflicted_paths": list(self.conflicted_paths),
            "worktree_path": str(Path(self.worktree_path).resolve()),
        }
        if self.staged_parent_ids is not None:
            payload["staged_parent_ids"] = [
                int(pid) for pid in self.staged_parent_ids
            ]
        return payload


def read_worktree_state(campaign_id: int | str,
                        worktree_id: str) -> WorktreeState:
    """Load and validate `git/hc-worktrees/<id>/worktree_state.json`."""
    cid = paths.validate_campaign_id(campaign_id)
    wid = validate_worktree_id(worktree_id)
    state_path = get_worktree_state_path(cid, wid)
    if not state_path.is_file():
        raise constants.NotFoundError(
            f"worktree {wid!r} not found in campaign {cid}")
    try:
        data = jsonio.load_json(state_path)
    except utils.TpuAgentSuiteError as exc:
        raise constants.GitOperationError(
            f"corrupt worktree_state.json for {wid}: {exc}") from exc
    return WorktreeState.from_dict(data)


def write_worktree_state(
    campaign_id: int | str,
    worktree_id: str,
    state: WorktreeState,
) -> None:
    """Atomically persist `git/hc-worktrees/<id>/worktree_state.json`."""
    wid = validate_worktree_id(worktree_id)
    jsonio.write_json(get_worktree_state_path(campaign_id, wid),
                      state.to_dict())


def require_checked_out_worktree(
    campaign_id: int | str,
    workspace: str | Path,
    worktree_id: str,
) -> tuple[Path, WorktreeState]:
    """Return `(resolved_wt, state)` if `worktree_id` is checked out for `workspace`."""
    cid = paths.validate_campaign_id(campaign_id)
    wid = validate_worktree_id(worktree_id)
    ws_path = Path(workspace)
    _validate_worktrees_root(ws_path)
    wt_dir = get_worktree_dir(ws_path, wid)
    _require_dir_or_absent(wt_dir, "worktree path")
    resolved_wt = wt_dir.resolve()
    state = read_worktree_state(cid, wid)
    if state.available:
        raise constants.InvalidStateError(
            f"worktree {wid} is already available; run `runtime.py hc candidate prepare` "
            "first (or pass --keep on the prior propose)")
    if not _worktree_path_matches(state, resolved_wt):
        raise constants.InvalidStateError(
            f"worktree {wid} is bound to {state.worktree_path}, "
            f"not {resolved_wt}")
    return resolved_wt, state


def verify_init_worktree_inputs(code_dir: Path, workspace: Path) -> None:
    """Validate `--code-dir` and `<workspace>/worktrees` before initializing a campaign repo."""
    paths.verify_no_symlinks(code_dir, "--code-dir", ignore_git_dir=True)
    wt_root = _validate_worktrees_root(workspace, require_workspace_dir=False)
    code_resolved = code_dir.resolve()
    wt_root_resolved = wt_root.resolve()
    if (code_resolved == wt_root_resolved
            or code_resolved.is_relative_to(wt_root_resolved)
            or wt_root_resolved.is_relative_to(code_resolved)):
        raise constants.ValidationError(
            f"--code-dir ({code_dir}) must not overlap worktrees root ({wt_root})"
        )
    if wt_root.exists() and any(wt_root.iterdir()):
        raise constants.InvalidStateError(
            f"worktrees root {wt_root} already exists and is non-empty")
    flags_file = code_dir / constants.FLAGS_FILENAME
    if flags_file.exists():
        schemas.validate_flags_dict(
            schemas.load_json_object(flags_file, constants.FLAGS_FILENAME))


def pin_candidate_ref(campaign_id: int | str, candidate_id: int,
                      sha: str) -> None:
    """Pin `refs/candidates/<candidate_id>` to `sha` so `git gc` never prunes it."""
    git_dir = paths.get_campaign_git_dir(campaign_id)
    _run_git(git_dir, ["update-ref", f"refs/candidates/{candidate_id}", sha])


def unpin_candidate_ref(campaign_id: int | str, candidate_id: int) -> None:
    """Best-effort remove `refs/candidates/<candidate_id>` after a rolled-back insert."""
    git_dir = paths.get_campaign_git_dir(campaign_id)
    _run_git(
        git_dir,
        ["update-ref", "-d", f"refs/candidates/{candidate_id}"],
        check=False,
    )


def _normalize_code_prefix(prefix: str) -> str:
    """Normalize a repo-relative plugin prefix to `'.'` or a POSIX relative path."""
    cleaned = prefix.strip().strip("/")
    if not cleaned or cleaned == ".":
        return "."
    try:
        rel = utils.safe_relative(cleaned, "code_prefix")
    except utils.TpuAgentSuiteError as exc:
        raise constants.ValidationError(str(exc)) from exc
    return rel.as_posix() if rel.parts else "."


def _locate_plugin(code_path: Path,
                   code_prefix: str | None) -> tuple[Path, str] | None:
    """Return `(plugin_dir, prefix)` for `vllm_torchtpu/` inside `code_path`, or None.

    With `code_prefix`, the plugin must be at `<prefix>/vllm_torchtpu/`.
    Otherwise the shallowest `vllm_torchtpu/__init__.py` wins (skipping
    `.git`, `__pycache__` and `build/lib`); a source directory that is itself
    the package (`code_path.resolve().name == "vllm_torchtpu"` with an
    `__init__.py`) returns `(code_path, ".")`.
    """
    if code_prefix is not None:
        prefix = _normalize_code_prefix(code_prefix)
        plugin_dir = (code_path if prefix == "." else code_path /
                      prefix) / _VLLM_PLUGIN_PKG
        if not (plugin_dir / "__init__.py").is_file():
            raise constants.ValidationError(
                f"no {_VLLM_PLUGIN_PKG}/__init__.py under code prefix {prefix!r}"
            )
        return plugin_dir, prefix
    if (code_path.resolve().name == _VLLM_PLUGIN_PKG
            and (code_path / "__init__.py").is_file()):
        return code_path, "."
    best: tuple[int, str, Path] | None = None
    for dirpath, dirnames, filenames in os.walk(code_path, followlinks=False):
        cur = Path(dirpath)
        rel = cur.relative_to(code_path)
        dirnames[:] = [
            d for d in dirnames if d not in (".git", "__pycache__")
            and not (rel.parts == ("build", ) and d == "lib")
        ]
        if cur.name == _VLLM_PLUGIN_PKG and "__init__.py" in filenames:
            prefix = rel.parent.as_posix() if rel.parent.parts else "."
            key = (len(rel.parts), prefix, cur)
            if best is None or key < best:
                best = key
    return (best[2], best[1]) if best is not None else None


def _git_diff(
        campaign_id: int | str,
        base_sha: str,
        target_sha: str,
        *,
        binary: bool = False,
        pathspecs: Sequence[str] = (),
) -> bytes:
    """Run deterministic `git diff` between two commits in the bare repository."""
    git_dir = paths.get_campaign_git_dir(campaign_id)
    args = ["diff"]
    if binary:
        args.append("--binary")
    args.extend([
        "--full-index",
        "--no-renames",
        "--no-ext-diff",
        "--no-color",
        base_sha,
        target_sha,
    ])
    if pathspecs:
        args.extend(["--", *pathspecs])
    return _run_git(git_dir, args).stdout


def compute_patch_sha(
    campaign_id: int | str,
    initial_sha: str,
    candidate_sha: str,
) -> str:
    """Return SHA-256 hex digest of canonical git diff from `initial_sha` to `candidate_sha`."""
    raw = _git_diff(campaign_id, initial_sha, candidate_sha, binary=True)
    return hashlib.sha256(raw).hexdigest()


def export_code_patch(
    campaign_id: int | str,
    initial_sha: str,
    candidate_sha: str,
    dest_path: Path,
) -> Path | None:
    """Export code-only `.patch` excluding `__flags.json`; return None when code is unchanged."""
    raw = _git_diff(
        campaign_id,
        initial_sha,
        candidate_sha,
        binary=True,
        pathspecs=[".", f":(exclude){constants.FLAGS_FILENAME}"],
    )
    if not raw:
        return None
    jsonio.write_bytes_atomic(dest_path, raw)
    return dest_path


def compute_candidate_diffs(
    campaign_id: int | str,
    base_sha: str,
    candidate_sha: str,
) -> tuple[str, str]:
    """Return `(code_diff, flags_diff)` between `base_sha` and `candidate_sha`."""
    code_raw = _git_diff(
        campaign_id,
        base_sha,
        candidate_sha,
        pathspecs=[".", f":(exclude){constants.FLAGS_FILENAME}"],
    )
    flags_raw = _git_diff(
        campaign_id,
        base_sha,
        candidate_sha,
        pathspecs=[constants.FLAGS_FILENAME],
    )
    return (
        code_raw.decode("utf-8", errors="replace"),
        flags_raw.decode("utf-8", errors="replace"),
    )


def read_flags_from_commit(campaign_id: int | str, sha: str) -> dict[str, Any]:
    """Read and validate `__flags.json` directly from a commit in the bare repository."""
    git_dir = paths.get_campaign_git_dir(campaign_id)
    proc = _run_git(git_dir, ["show", f"{sha}:{constants.FLAGS_FILENAME}"])
    try:
        parsed = json.loads(proc.stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise constants.GitOperationError(
            f"corrupt {constants.FLAGS_FILENAME} in commit {sha}: {exc}"
        ) from exc
    return schemas.validate_flags_dict(parsed)


def init_campaign_repo(
    campaign_id: int | str,
    code_dir: str | Path,
    workspace: str | Path,
    *,
    code_prefix: str | None = None,
    initial_flags: Mapping[str, Any] | None = None,
    base_server_args: str | None = None,
) -> dict[str, Any]:
    """Import `code_dir` read-only into a fresh bare git repo as `initial_version`.

    Uses a transient staging copy (omitting `.git`) so `code_dir` is never
    mutated and no editable worktree is created until `candidate prepare` runs.
    When the tree holds a `vllm_torchtpu/` package (at `code_prefix`, or
    auto-detected), only that package is imported, re-rooted so the repo is
    exactly `vllm_torchtpu/` + `__flags.json` and candidate patches apply with
    `apply_vllm_patch.sh` as-is; any other tree is imported unchanged.
    `__flags.json` comes from `initial_flags`, else the source root's file,
    else `{}`.
    """
    cid = paths.validate_campaign_id(campaign_id)
    git_dir = paths.get_campaign_git_dir(cid)
    if git_dir.exists() and any(git_dir.iterdir()):
        raise constants.InvalidStateError(
            f"bare git repository already exists for campaign {cid}: {git_dir}"
        )

    code_path = Path(code_dir)
    ws_path = Path(workspace)
    verify_init_worktree_inputs(code_path, ws_path)

    located = _locate_plugin(code_path, code_prefix)
    campaign_root = paths.get_campaign_root(cid)
    campaign_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=campaign_root,
                                     prefix=".init_stage.") as tmp:
        tmp_path = Path(tmp)
        stage_dir = tmp_path / "snapshot"
        if located is None:
            shutil.copytree(
                code_path,
                stage_dir,
                symlinks=True,
                ignore=shutil.ignore_patterns(".git"),
            )
            resolved_prefix = None
        else:
            plugin_dir, resolved_prefix = located
            stage_dir.mkdir()
            ignore = ([".git", constants.FLAGS_FILENAME]
                      if plugin_dir == code_path else [".git"])
            shutil.copytree(
                plugin_dir,
                stage_dir / _VLLM_PLUGIN_PKG,
                symlinks=True,
                ignore=shutil.ignore_patterns(*ignore),
            )
            source_flags = code_path / constants.FLAGS_FILENAME
            if source_flags.is_file() and not source_flags.is_symlink():
                shutil.copy2(source_flags,
                             stage_dir / constants.FLAGS_FILENAME)

        flags_path = stage_dir / constants.FLAGS_FILENAME
        if initial_flags is not None:
            jsonio.write_text_atomic(
                flags_path,
                schemas.format_canonical_flags(initial_flags),
                mkdir=False,
            )
        elif not flags_path.exists():
            jsonio.write_text_atomic(flags_path, "{}\n", mkdir=False)
        verify_worktree_hygiene(stage_dir, base_server_args=base_server_args)

        git_dir.mkdir(parents=True, exist_ok=True)
        tmp_index = tmp_path / "index"
        _run_git(git_dir, ["init", "--bare", "--quiet"])
        tree_sha = _stage_and_write_tree(git_dir, stage_dir, tmp_index)
        sha = _run_git(
            git_dir,
            ["commit-tree", tree_sha, "-m", "initial_version"],
        ).stdout.decode("ascii").strip()

    patch_sha = compute_patch_sha(cid, sha, sha)
    return {
        "sha": sha,
        "tree_sha": tree_sha,
        "patch_sha": patch_sha,
        "code_prefix": resolved_prefix,
    }


def _strip_worktree_anomalies(wt_dir: Path) -> None:
    """Remove nested symlinks or `.git` entries inside `wt_dir` before tree reset."""
    _require_dir_or_absent(wt_dir, "worktree path")
    if not wt_dir.exists():
        wt_dir.mkdir(parents=True, exist_ok=True)
        return
    for dirpath, dirnames, filenames in os.walk(wt_dir, followlinks=False):
        current = Path(dirpath)
        for dname in list(dirnames):
            entry = current / dname
            if entry.is_symlink():
                entry.unlink()
                dirnames.remove(dname)
            elif dname == ".git":
                shutil.rmtree(entry)
                dirnames.remove(dname)
        for fname in list(filenames):
            entry = current / fname
            if entry.is_symlink() or fname == ".git":
                entry.unlink()


def worktree_has_uncommitted_changes(
    campaign_id: int | str,
    workspace: str | Path,
    worktree_id: str,
    *,
    state: WorktreeState | None = None,
) -> bool:
    """Return True if `<workspace>/worktrees/<id>/` differs from `prepared_tree_sha`."""
    cid = paths.validate_campaign_id(campaign_id)
    wid = validate_worktree_id(worktree_id)
    wt_state = read_worktree_state(cid, wid) if state is None else state
    ws_path = Path(workspace)
    wt_root = get_worktrees_root(ws_path)
    wt_dir = get_worktree_dir(ws_path, wid)
    if (ws_path.is_symlink() or wt_root.is_symlink() or wt_dir.is_symlink()
            or not wt_dir.is_dir()):
        return True
    if not _worktree_path_matches(wt_state, wt_dir):
        return True
    if _find_worktree_anomaly(wt_dir) is not None:
        return True

    git_dir = paths.get_campaign_git_dir(cid)
    meta_dir = get_worktree_meta_dir(cid, wid)
    main_index = get_git_index_path(cid, wid)
    tmp_index = meta_dir / f".check_index.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        if main_index.is_file():
            shutil.copy2(main_index, tmp_index)
        current_tree = _stage_and_write_tree(git_dir, wt_dir, tmp_index)
    finally:
        tmp_index.unlink(missing_ok=True)
    return current_tree != wt_state.prepared_tree_sha


def _list_allocated_worktree_ids(campaign_id: int) -> list[str]:
    """Return allocated `wt-<N>` directory names ordered by ascending `N`."""
    meta_root = get_worktrees_meta_root(campaign_id)
    if not meta_root.is_dir():
        return []
    found = [
        entry.name for entry in meta_root.iterdir()
        if entry.is_dir() and _WORKTREE_ID_RE.fullmatch(entry.name)
    ]
    found.sort(key=_worktree_number)
    return found


def _merge_trees(
    git_dir: Path,
    p1_sha: str,
    p2_sha: str,
) -> tuple[str, list[str], dict[str, str]]:
    """Merge `p1_sha` and `p2_sha` via `git merge-tree --write-tree -z`.

    Returns `(tree_sha, conflicted_paths, modify_delete_markers)` where
    `modify_delete_markers` maps each text modify/delete path to its explicit
    conflict-marker payload (`merge-tree` already writes conflict markers into
    `tree_sha` for content and add/add conflicts, while leaving modify/delete
    files unmarked). Binary and file/directory conflicts raise
    `GitOperationError` before touching any worktree.
    """
    proc = _run_git(
        git_dir,
        ["merge-tree", "--write-tree", "-z", p1_sha, p2_sha],
        check=False,
    )
    if proc.returncode not in (0, 1):
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise constants.GitOperationError(
            f"cannot merge {p1_sha[:12]} and {p2_sha[:12]}: {stderr or 'unrelated histories'}"
        )

    parts = proc.stdout.split(b"\x00")
    tree_sha = parts[0].decode("ascii").strip()
    if proc.returncode == 0:
        return tree_sha, [], {}

    # `merge-tree -z` emits: tree_oid \0 (<mode> <oid> <stage>\t<path> \0)* \0 (<n> \0 <path>*n <type> \0 <msg> \0)*
    sep = parts.index(b"", 1) if b"" in parts[1:] else len(parts)
    unmerged: dict[str, dict[int, str]] = {}
    for entry in parts[1:sep]:
        meta_bytes, path_bytes = entry.split(b"\t", 1)
        _mode, blob_sha, stage_str = meta_bytes.decode("ascii").split()
        unmerged.setdefault(path_bytes.decode("utf-8"),
                            {})[int(stage_str)] = blob_sha

    conflicted_paths: list[str] = list(unmerged)
    modify_delete_paths: list[str] = []
    idx = sep + 1
    while idx < len(parts) and parts[idx]:
        count = int(parts[idx].decode("ascii"))
        cpaths = [p.decode("utf-8") for p in parts[idx + 1:idx + 1 + count]]
        ctype = parts[idx + 1 + count].decode("utf-8", errors="replace")
        detail = parts[idx + 2 + count].decode("utf-8",
                                               errors="replace").strip()
        idx += 3 + count
        if not ctype.startswith("CONFLICT"):
            continue
        if ctype in ("CONFLICT (contents)", "CONFLICT (content)",
                     "CONFLICT (add/add)"):
            conflicted_paths.extend(cpaths)
            continue
        if ctype == "CONFLICT (modify/delete)" and len(cpaths) == 1:
            conflicted_paths.append(cpaths[0])
            modify_delete_paths.append(cpaths[0])
            continue
        raise constants.GitOperationError(detail or f"unmergeable {ctype}")

    markers: dict[str, str] = {}
    for rel_path in modify_delete_paths:
        stages = unmerged.get(rel_path, {})
        ours = (_run_git(git_dir, ["cat-file", "blob", stages[2]]).stdout
                if 2 in stages else None)
        theirs = (_run_git(git_dir, ["cat-file", "blob", stages[3]]).stdout
                  if 3 in stages else None)
        surviving = ours if ours is not None else theirs
        if surviving is not None and b"\x00" in surviving:
            raise constants.GitOperationError(
                f"cannot 3-way merge modify/delete conflict on binary file: {rel_path}"
            )
        ours_text = (ours.decode("utf-8", errors="replace")
                     if ours is not None else "")
        theirs_text = (theirs.decode("utf-8", errors="replace")
                       if theirs is not None else "")
        if ours_text and not ours_text.endswith("\n"):
            ours_text += "\n"
        if theirs_text and not theirs_text.endswith("\n"):
            theirs_text += "\n"
        ours_tag = (f"parent1:{p1_sha[:12]}" if ours is not None else
                    f"parent1:{p1_sha[:12]} (deleted)")
        theirs_tag = (f"parent2:{p2_sha[:12]}" if theirs is not None else
                      f"parent2:{p2_sha[:12]} (deleted)")
        markers[rel_path] = (f"<<<<<<< {ours_tag}\n{ours_text}"
                             f"=======\n{theirs_text}"
                             f">>>>>>> {theirs_tag}\n")
    return tree_sha, sorted(set(conflicted_paths)), markers


def _pick_reusable_slot(
    cid: int,
    ws_path: Path,
    git_dir: Path,
    existing_ids: Sequence[str],
    p1_sha: str,
) -> tuple[str, WorktreeState] | None:
    """Select an eligible clean `available=True` slot (preferring matching `p1`, then smallest `N`)."""
    fallback: tuple[str, WorktreeState] | None = None
    p1_tree_sha: str | None = None
    for cand_wid in existing_ids:
        try:
            st = read_worktree_state(cid, cand_wid)
        except constants.HcError:
            continue
        if not st.available or st.conflicted_paths:
            continue
        if worktree_has_uncommitted_changes(cid, ws_path, cand_wid, state=st):
            continue
        if st.staged_parents == (p1_sha, ):
            return cand_wid, st
        if p1_tree_sha is None:
            p1_tree_sha = _run_git(git_dir,
                                   ["rev-parse", f"{p1_sha}^{{tree}}"
                                    ]).stdout.decode("ascii").strip()
        if st.prepared_tree_sha == p1_tree_sha:
            return cand_wid, st
        if fallback is None:
            fallback = (cand_wid, st)
    return fallback


def _select_worktree_slot(
    cid: int,
    ws_path: Path,
    git_dir: Path,
    p1_sha: str,
    explicit_wid: str | None,
    discard: bool,
) -> tuple[str, bool, bool, WorktreeState | None]:
    """Resolve `(worktree_id, reused, created_new, prev_state)` under `lock_worktrees(cid)`."""
    if explicit_wid is not None:
        wt_dir = get_worktree_dir(ws_path, explicit_wid)
        _require_dir_or_absent(wt_dir, "worktree path")
        try:
            prev_state: WorktreeState | None = read_worktree_state(
                cid, explicit_wid)
        except constants.GitOperationError:
            if not discard:
                raise
            prev_state = None
        if not discard and prev_state is not None:
            if not prev_state.available:
                raise constants.InvalidStateError(
                    f"worktree {explicit_wid} is currently checked out (available=false); "
                    "omit --worktree to acquire another slot, or pass --discard to reset it"
                )
            if prev_state.conflicted_paths:
                raise constants.InvalidStateError(
                    f"worktree {explicit_wid} has unresolved conflict metadata; "
                    "pass --discard to overwrite")
            if not _worktree_path_matches(prev_state, wt_dir):
                raise constants.InvalidStateError(
                    f"worktree {explicit_wid} is bound to {prev_state.worktree_path}; "
                    "pass --discard to rebind it to this workspace")
            if worktree_has_uncommitted_changes(cid,
                                                ws_path,
                                                explicit_wid,
                                                state=prev_state):
                raise constants.InvalidStateError(
                    f"uncommitted modifications exist in worktree {explicit_wid}; "
                    "pass --discard to overwrite")
        return explicit_wid, True, False, prev_state

    existing_ids = _list_allocated_worktree_ids(cid)
    picked = _pick_reusable_slot(cid, ws_path, git_dir, existing_ids, p1_sha)
    if picked is not None:
        return picked[0], True, False, picked[1]

    next_num = (_worktree_number(existing_ids[-1]) + 1) if existing_ids else 1
    chosen_wid = f"wt-{next_num}"
    wt_dir = get_worktree_dir(ws_path, chosen_wid)
    _require_dir_or_absent(wt_dir, "worktree path")
    if wt_dir.exists() and any(wt_dir.iterdir()):
        raise constants.InvalidStateError(
            f"worktree directory {wt_dir} already exists and is non-empty")
    get_worktree_meta_dir(cid, chosen_wid).mkdir(parents=True, exist_ok=True)
    return chosen_wid, False, True, None


def _checkout_tree(
    git_dir: Path,
    wt_dir: Path,
    index_path: Path,
    target_tree: str,
    md_markers: dict[str, str],
) -> str:
    """Populate `wt_dir` from `target_tree`, write modify/delete markers, and return tree SHA."""
    _strip_worktree_anomalies(wt_dir)
    # Sync slot index to on-disk state so `read-tree --reset -u` updates only changed files.
    _run_git(git_dir, ["add", "--force", "-A"],
             work_tree=wt_dir,
             index_file=index_path)
    _run_git(git_dir, ["read-tree", "--reset", "-u", target_tree],
             work_tree=wt_dir,
             index_file=index_path)
    _run_git(git_dir, ["clean", "-fdxq"],
             work_tree=wt_dir,
             index_file=index_path)
    for rel_path, conflict_doc in md_markers.items():
        dest_file = wt_dir / rel_path
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        dest_file.write_text(conflict_doc, encoding="utf-8")
    # Normalize index to stage-0 snapshot (even with conflict markers) so
    # `prepared_tree_sha` tracks post-prepare edits accurately.
    return _stage_and_write_tree(git_dir, wt_dir, index_path)


def prepare_worktree(
    campaign_id: int | str,
    workspace: str | Path,
    parent_shas: Sequence[str],
    *,
    parent_ids: Sequence[int] | None = None,
    worktree_id: str | None = None,
    discard: bool = False,
) -> dict[str, Any]:
    """Acquire and populate `<workspace>/worktrees/wt-<N>/` from 1 or 2 parent commits."""
    cid = paths.validate_campaign_id(campaign_id)
    parents = list(parent_shas)
    if not (1 <= len(parents) <= 2):
        raise constants.ValidationError(
            f"candidate prepare requires 1 or 2 parents, got {len(parents)}")
    if len(parents) == 2 and parents[0] == parents[1]:
        raise constants.ValidationError(
            "candidate prepare requires distinct parent commits")
    if parent_ids is not None and len(parent_ids) != len(parents):
        raise constants.ValidationError(
            "parent_ids length must match parent_shas length")
    if discard and worktree_id is None:
        raise constants.ValidationError("--discard requires --worktree <id>")

    ws_path = Path(workspace)
    _validate_worktrees_root(ws_path)
    explicit_wid = (validate_worktree_id(worktree_id)
                    if worktree_id is not None else None)

    git_dir = paths.get_campaign_git_dir(cid)
    conflicted_paths: list[str] = []
    md_markers: dict[str, str] = {}
    if len(parents) == 1:
        target_tree = parents[0]
    else:
        target_tree, conflicted_paths, md_markers = _merge_trees(
            git_dir, parents[0], parents[1])

    # Strict lock order: git/.worktrees.lock -> SQLite BEGIN IMMEDIATE (none held here).
    with lock_worktrees(cid):
        chosen_wid, reused, created_new, prev_state = _select_worktree_slot(
            cid, ws_path, git_dir, parents[0], explicit_wid, discard)
        wt_dir = get_worktree_dir(ws_path, chosen_wid)
        index_path = get_git_index_path(cid, chosen_wid)
        try:
            if prev_state is not None and prev_state.available:
                write_worktree_state(
                    cid,
                    chosen_wid,
                    dataclasses.replace(prev_state, available=False),
                )
            prepared_tree_sha = _checkout_tree(git_dir, wt_dir, index_path,
                                               target_tree, md_markers)
            resolved_wt = wt_dir.resolve()
            write_worktree_state(
                cid,
                chosen_wid,
                WorktreeState(
                    available=False,
                    staged_parents=tuple(parents),
                    prepared_tree_sha=prepared_tree_sha,
                    worktree_path=str(resolved_wt),
                    staged_parent_ids=(tuple(int(pid) for pid in parent_ids)
                                       if parent_ids is not None else None),
                    conflicted_paths=tuple(conflicted_paths),
                ),
            )
        except BaseException:
            if created_new:
                shutil.rmtree(wt_dir, ignore_errors=True)
                shutil.rmtree(get_worktree_meta_dir(cid, chosen_wid),
                              ignore_errors=True)
            raise
        return {
            "worktree":
            chosen_wid,
            "worktree_path":
            str(resolved_wt),
            "reused":
            reused,
            "staged_parents":
            parents,
            "staged_parent_ids":
            (list(parent_ids) if parent_ids is not None else None),
            "prepared_tree_sha":
            prepared_tree_sha,
            "conflicted_paths":
            conflicted_paths,
            "has_conflicts":
            bool(conflicted_paths),
        }


def propose_candidate_commit(
    campaign_id: int | str,
    workspace: str | Path,
    worktree_id: str,
    initial_sha: str,
    *,
    message: str = "candidate",
    state: WorktreeState | None = None,
    worktree_dir: Path | None = None,
    base_server_args: str | None = None,
) -> dict[str, Any]:
    """Validate `<workspace>/worktrees/<id>/`, write a commit on `staged_parents`, and return metadata."""
    cid = paths.validate_campaign_id(campaign_id)
    wid = validate_worktree_id(worktree_id)
    if state is None:
        resolved_wt, wt_state = require_checked_out_worktree(
            cid, workspace, wid)
    else:
        wt_state = state
        resolved_wt = (worktree_dir.resolve() if worktree_dir is not None else
                       get_worktree_dir(workspace, wid).resolve())
    staged_parents = list(wt_state.staged_parents)

    verify_worktree_hygiene(resolved_wt,
                            conflicted_paths=wt_state.conflicted_paths,
                            base_server_args=base_server_args)

    git_dir = paths.get_campaign_git_dir(cid)
    tree_sha = _stage_and_write_tree(git_dir, resolved_wt,
                                     get_git_index_path(cid, wid))

    commit_args = ["commit-tree", tree_sha]
    for parent_sha in staged_parents:
        commit_args.extend(["-p", parent_sha])
    commit_args.extend(["-m", message])
    sha = _run_git(git_dir, commit_args).stdout.decode("ascii").strip()
    patch_sha = compute_patch_sha(cid, initial_sha, sha)

    # `worktree_state.json` stays untouched (`available=False`) until
    # `finalize_worktree_after_propose` runs strictly after SQLite COMMIT.
    return {
        "worktree":
        wid,
        "worktree_path":
        str(resolved_wt),
        "sha":
        sha,
        "tree_sha":
        tree_sha,
        "patch_sha":
        patch_sha,
        "staged_parents":
        staged_parents,
        "staged_parent_ids":
        (list(wt_state.staged_parent_ids)
         if wt_state.staged_parent_ids is not None else None),
    }


def finalize_worktree_after_propose(
    campaign_id: int | str,
    worktree_id: str,
    candidate_id: int,
    sha: str,
    tree_sha: str,
    worktree_path: str | Path,
    *,
    keep: bool = False,
) -> None:
    """Update the slot's `worktree_state.json` after DB commit, releasing unless `keep=True`."""
    write_worktree_state(
        campaign_id,
        worktree_id,
        WorktreeState(
            available=not keep,
            staged_parents=(sha, ),
            prepared_tree_sha=tree_sha,
            worktree_path=str(Path(worktree_path).resolve()),
            staged_parent_ids=(int(candidate_id), ),
        ),
    )


def is_ancestor(
    campaign_id: int | str,
    ancestor_sha: str,
    descendant_sha: str,
) -> bool:
    """Return True iff `ancestor_sha` is an ancestor of (or equal to) `descendant_sha`."""
    git_dir = paths.get_campaign_git_dir(campaign_id)
    proc = _run_git(
        git_dir,
        ["merge-base", "--is-ancestor", ancestor_sha, descendant_sha],
        check=False,
    )
    if proc.returncode == 0:
        return True
    if proc.returncode == 1:
        return False
    stderr = proc.stderr.decode("utf-8", errors="replace").strip()
    raise constants.GitOperationError(
        f"git merge-base --is-ancestor failed: {stderr}")


def candidates_on_path(
    campaign_id: int | str,
    prior_champion_sha: str,
    new_champion_sha: str,
) -> list[int]:
    """Return sorted candidate IDs whose commits lie in `git rev-list <prior>..<new>`."""
    if prior_champion_sha == new_champion_sha:
        return []
    if not is_ancestor(campaign_id, prior_champion_sha, new_champion_sha):
        raise constants.InvalidStateError(
            f"new champion {new_champion_sha[:12]} is not a descendant of "
            f"prior champion {prior_champion_sha[:12]}")

    git_dir = paths.get_campaign_git_dir(campaign_id)
    refs_proc = _run_git(
        git_dir,
        [
            "for-each-ref", "--format=%(refname) %(objectname)",
            "refs/candidates/"
        ],
    )
    sha_to_cids: dict[str, list[int]] = {}
    prefix = "refs/candidates/"
    for line in refs_proc.stdout.decode("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        refname, obj_sha = line.split(None, 1)
        if not refname.startswith(prefix):
            continue
        cid_str = refname[len(prefix):]
        if cid_str.isdigit():
            sha_to_cids.setdefault(obj_sha.strip(), []).append(int(cid_str))

    rev_proc = _run_git(
        git_dir, ["rev-list", f"{prior_champion_sha}..{new_champion_sha}"])
    matched: set[int] = set()
    for rev_sha in rev_proc.stdout.decode("ascii").splitlines():
        for cid in sha_to_cids.get(rev_sha.strip(), ()):
            matched.add(cid)
    return sorted(matched)
