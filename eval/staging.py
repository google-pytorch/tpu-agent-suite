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
"""Staging pipeline for evaluation packages.

Implements single-translation, single-installation composite workspace staging
with multi-factor SHA-256 cache invalidation and empty-set bypass.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval.utils import (RELEASE_MANIFEST, check_eval_harness_allowed,
                        find_repo_root, package_identity)
from framework.compute.drivers import external as external_drivers

# Overrides the kb_blackout.py a blackout runs, e.g. a stub in tests.
KB_BLACKOUT_SCRIPT_ENV = "EVAL_KB_BLACKOUT_SCRIPT"
KB_BLACKOUT_SCRIPT = Path("package/scripts/tpu-knowledge-base/kb_blackout.py")
# Written into a blacked-out staging root, and copied into each trial's
# artifacts by eval/run.py.
KB_BLACKOUT_MANIFEST = "kb_blackout_manifest.json"
KB_BLACKOUT_PLAN = "kb_blackout_plan.json"
# Hand-written patches for content that cannot be tagged yet
# (`kb_blackout.py plan --hand-patches`), relative to the repository root.
KB_BLACKOUT_HAND_PATCHES = Path("eval/kb-blackout")
# The package subtrees `kb_blackout.py apply` may write (its contract: only
# package-relative paths under data/ and references/). A blacked-out copy gets
# its own copy of these; every other file is a hard link to the base.
KB_BLACKOUT_PACKAGE_SUBTREES = ("data", "references")
SENTINEL = ".staging_complete"
# The workspace state directory trials mount writable.
WORKSPACE_STATE_DIRNAME = ".tpu-agent-suite"
# Stubbed-specialist copies (stage_stub_specialists_variant): the agents a
# routing eval leaves real -- the orchestrator itself, and the knowledge base,
# which looks facts up and runs nothing -- and where each harness's installed
# agent definitions live in the staged workspace.
STUB_SPECIALISTS_KEEP = frozenset({"tpu-agent", "tpu-knowledge-base"})
STUB_SPECIALISTS_AGENT_DIRS = {"claude-code": Path(".claude/agents")}
STUB_SPECIALISTS_MANIFEST = "stub_specialists.json"
STUB_SPECIALISTS_VERSION = "v2"
# The compiled package's build record, which holds each agent's contracts.
BUILD_INFO_FILENAME = "tpu-agent-suite-build.json"


@dataclass(frozen=True)
class StagingResult:
    """Artifacts produced by staging a package selection."""
    staged_root: Path
    staged_workspace: Path
    staged_dist: Path
    central_pkg_dir: Path
    is_empty: bool
    # Set on a blacked-out copy (stage_kb_blackout_variant) only.
    kb_blackout_manifest: Path | None = None


def get_git_commit_hash(repo_root: Path) -> str:
    """Identify current Git commit hash, including dirty state for cache safety."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=repo_root,
        )
        commit = res.stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "-uno"],
            capture_output=True,
            text=True,
            check=True,
            cwd=repo_root,
        )
        if status.stdout.strip():
            diff = subprocess.run(
                ["git", "diff", "--binary", "HEAD"],
                capture_output=True,
                check=True,
                cwd=repo_root,
            )
            hasher = hashlib.sha256(status.stdout.encode("utf-8"))
            hasher.update(b"\x00")
            hasher.update(diff.stdout)
            dirty_hash = hasher.hexdigest()[:12]
            return f"{commit[:12]}-dirty-{dirty_hash}"
        return commit[:16]
    except Exception:
        return "unknown"


# Every trial of a job bind-mounts the same staged workspace state, so a plain
# current_run_id file there is shared: the last trial to start wins, and the
# others resolve its run, whose sealed guardrails exist only in its container
# (BUDGET_EXCEEDED: sealed guardrails missing). A symlink to an absolute path
# in the container's own /tmp is shared too, but each container resolves it to
# its own file, so every trial keeps its own run id. /tmp, not /root: Harbor
# stats every collected artifact on the host, where /root is unreadable and a
# missing /tmp file is simply skipped.
TRIAL_RUN_ID_TARGET = "/tmp/.tpu-agent-suite-current-run-id"


def _clean_run_ids(ws: Path) -> None:
    """Point the staged workspace's run id at a per-container file."""
    marker = ws / WORKSPACE_STATE_DIRNAME / "current_run_id"
    try:
        if not marker.parent.is_dir():
            return
        if marker.is_symlink() and os.readlink(marker) == TRIAL_RUN_ID_TARGET:
            return
        marker.unlink(missing_ok=True)
        marker.symlink_to(TRIAL_RUN_ID_TARGET)
    except Exception:
        pass


def kb_blackout_key(spec: Mapping[str, Any]) -> str:
    """Canonical text of a blackout spec: equal specs give equal keys."""
    return json.dumps(dict(spec), sort_keys=True, separators=(",", ":"))


def compute_staging_digest(
    repo_root: Path,
    harness: str,
    compute_answers: dict[str, Any],
    skills: list[str] | None = None,
    manifest: str = RELEASE_MANIFEST,
    kb_blackout: Mapping[str, Any] | None = None,
    kb_blackout_plan_digest: str | None = None,
) -> str:
    """Generate fast multi-factor cache digest.

    Incorporates:
      - Git commit hash of the repository
      - Target harness
      - Resolved compute answers
      - The skill subset, when one was chosen
      - The package manifest built
      - For a blacked-out copy, the blackout spec and its plan's digest
    """
    commit_hash = get_git_commit_hash(repo_root)
    answers_str = json.dumps(compute_answers, sort_keys=True)
    subset = ",".join(skills) if skills else "ALL"
    ext_sources, _ = external_drivers.find_sources()
    ext_sig_parts: list[str] = []
    for src in ext_sources:
        if src.is_file():
            ext_sig_parts.append(
                f"{src.name}:{hashlib.sha256(src.read_bytes()).hexdigest()[:12]}"
            )
        elif src.is_dir():
            dir_hasher = hashlib.sha256()
            for child in sorted(src.rglob("*.py")):
                if child.is_file():
                    dir_hasher.update(
                        child.relative_to(src).as_posix().encode("utf-8"))
                    dir_hasher.update(child.read_bytes())
            ext_sig_parts.append(f"{src.name}:{dir_hasher.hexdigest()[:12]}")
    ext_sig = ",".join(ext_sig_parts)
    raw_key = (f"{repo_root}:{commit_hash}:{harness}:{answers_str}:{subset}:"
               f"{manifest}:{ext_sig}")
    if kb_blackout is not None:
        raw_key += (f":kb_blackout={kb_blackout_key(kb_blackout)}"
                    f":plan={kb_blackout_plan_digest or ''}")
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16]


def stage_composite_package(
    harness: str,
    *,
    control_arm: bool = False,
    skills: list[str] | None = None,
    compute_answers: dict[str, Any] | None = None,
    repo_root: Path | None = None,
    manifest: str = RELEASE_MANIFEST,
) -> StagingResult:
    """Compile and install the composite package distribution into a staged workspace.

    Executes a single `compiler.py translate` pass and a single `installer.py install` pass
    of the whole package `manifest` names, or of `skills` when a debugging run
    chose a subset. The installed package's name and version are read from
    `manifest`. A control arm installs nothing, so it stages nothing.
    """
    repo = repo_root or find_repo_root()
    check_eval_harness_allowed(harness)
    compute = compute_answers or {"backend": "local"}

    if control_arm:
        dummy_path = Path(tempfile.gettempdir()) / "eval_empty_stage"
        return StagingResult(
            staged_root=dummy_path,
            staged_workspace=dummy_path,
            staged_dist=dummy_path,
            central_pkg_dir=dummy_path,
            is_empty=True,
        )

    pkg_name, pkg_version = package_identity(manifest, repo)

    # Compute cache digest
    digest = compute_staging_digest(
        repo_root=repo,
        harness=harness,
        compute_answers=compute,
        skills=skills,
        manifest=manifest,
    )
    user = os.environ.get("USER", "user")
    staged_root = Path(tempfile.gettempdir()) / f"eval_staged_{user}_{digest}"
    staged_dist = staged_root / harness / pkg_name
    staged_workspace = staged_root / "workspace"
    central_pkg_dir = staged_root / "packages" / f"{pkg_name}@{pkg_version}"

    # Export paths into os.environ for legacy configs and substitution
    os.environ["STAGED_WORKSPACE"] = str(staged_workspace)
    os.environ["HOST_CENTRAL_PKG"] = str(central_pkg_dir)
    os.environ["HOST_CENTRAL_PKG_TARGET"] = (
        f"/root/.tpu-agent-suite/packages/{pkg_name}@{pkg_version}")

    packages_dir = staged_root / "packages"
    if packages_dir.is_dir():
        matches = sorted(packages_dir.glob(f"{pkg_name}@*"))
        if matches:
            central_pkg_dir = matches[-1]
            os.environ["HOST_CENTRAL_PKG"] = str(central_pkg_dir)
            os.environ["HOST_CENTRAL_PKG_TARGET"] = (
                f"/root/.tpu-agent-suite/packages/{central_pkg_dir.name}")

    # Check cache freshness via sentinel file and directory structure
    sentinel = staged_root / SENTINEL
    fresh = (sentinel.is_file() and (staged_dist / "skills").is_dir()
             and ((staged_workspace / ".agents").is_dir() or
                  (staged_workspace / ".claude").is_dir())
             and central_pkg_dir.is_dir()
             and (central_pkg_dir / "framework" / "runtime.py").is_file())

    if fresh:
        _clean_run_ids(staged_workspace)
        ws_env = staged_workspace / ".tpu-agent-suite" / "environment.json"
        if (ws_env.is_file()
                and not (staged_root / "environment.json").is_file()):
            shutil.copy2(ws_env, staged_root / "environment.json")
        print(f"==> staged package cache hit: {staged_workspace}")
        return StagingResult(
            staged_root=staged_root,
            staged_workspace=staged_workspace,
            staged_dist=staged_dist,
            central_pkg_dir=central_pkg_dir,
            is_empty=False,
        )

    # Cache miss: Clean leftover run IDs
    staged_workspace.mkdir(parents=True, exist_ok=True)
    _clean_run_ids(staged_workspace)

    # 1. SINGLE Translation Pass
    compiler_script = repo / "framework" / "compiler.py"
    translate_cmd = [
        sys.executable,
        str(compiler_script),
        "translate",
        str(repo / "package"),
        "--harness",
        harness,
        "--output",
        str(staged_dist),
        "--manifest",
        manifest,
    ]
    if skills:
        translate_cmd.extend(["--skills", ",".join(skills)])
        print(f"==> compiling skills {', '.join(skills)} for '{harness}'...")
    else:
        print(
            f"==> compiling the whole package ({manifest}) for '{harness}'...")
    subprocess.run(translate_cmd, cwd=repo, check=True)

    # 2. SINGLE Installation Pass, then the `default` profile from the answers
    flat_answers: dict[str, Any] = dict(compute)

    # Keep only the profile fields questions.json defines for this backend
    questions_file = staged_dist / "environment" / "questions.json"
    if not questions_file.is_file():
        questions_file = repo / "package" / "environment" / "questions.json"
    if questions_file.is_file():
        try:
            q_data = json.loads(questions_file.read_text(encoding="utf-8"))
            backend = flat_answers.get("backend")
            backend_choices = set()
            for q in q_data.get("questions", []):
                if q.get("name") == "backend":
                    backend_choices.update(q.get("choices", []))
            if backend in backend_choices:
                valid_q_names = {
                    q["name"]
                    for q in q_data.get("questions", [])
                    if str(q.get("path") or q["name"]).startswith("compute.")
                    and backend in q.get("when", {}).get("backend", [backend])
                }
                # Include on-demand driver fields (e.g. gke_job `slots`), which
                # have no interactive question in questions.json yet are valid
                # profile params accepted by `compute setup apply`.
                try:
                    from framework.compute import get_driver  # noqa: PLC0415
                    driver_cls = get_driver(backend)
                    if driver_cls is not None:
                        valid_q_names.update(
                            driver_cls.SETUP_FIELDS.all_fields())
                except Exception as exc:  # pragma: no cover - defensive fallback
                    print(
                        f"Warning: could not inspect SETUP_FIELDS for backend "
                        f"{backend!r}: {exc}",
                        file=sys.stderr,
                    )
                flat_answers = {
                    k: v
                    for k, v in flat_answers.items() if k in valid_q_names
                }
        except Exception:
            pass

    ext_sources, _ = external_drivers.find_sources()
    bundled_drivers_dir = staged_dist / "framework" / "compute" / "drivers"
    unbundled_sources = [
        src for src in ext_sources
        if not (bundled_drivers_dir / src.name).exists()
    ]
    if unbundled_sources:
        staged_drivers = staged_root / "drivers"
        staged_drivers.mkdir(parents=True, exist_ok=True)
        for src in unbundled_sources:
            dst = staged_drivers / src.name
            if src.is_dir():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)

    answers_file = staged_root / "answers.json"
    answers_file.write_text(json.dumps(flat_answers, indent=2),
                            encoding="utf-8")
    installer_script = repo / "framework" / "installer.py"

    print(f"==> installing staged package to {staged_workspace}...")
    staged_workspace.parent.mkdir(parents=True, exist_ok=True)
    installer_env = {
        k: v
        for k, v in os.environ.items() if k != external_drivers.ENV_VAR
    }
    installer_env["TPU_AGENT_SUITE_HOME"] = str(staged_root)
    subprocess.run(
        [
            sys.executable,
            str(installer_script),
            "install",
            str(staged_dist),
            "--destination",
            str(staged_workspace),
            "--non-interactive",
            "--skip-harness-check",
            # Hooks find the store because the container mounts
            # staged_root's package at /root/.tpu-agent-suite.
            "--relocated-store",
        ],
        cwd=repo,
        env=installer_env,
        check=True,
    )

    packages_dir = staged_root / "packages"
    if packages_dir.is_dir():
        matches = sorted(packages_dir.glob(f"{pkg_name}@*"))
        if matches:
            central_pkg_dir = matches[-1]
            os.environ["HOST_CENTRAL_PKG"] = str(central_pkg_dir)
            os.environ["HOST_CENTRAL_PKG_TARGET"] = (
                f"/root/.tpu-agent-suite/packages/{central_pkg_dir.name}")

    # Install sets up no compute; the runtime saves the profile, with the
    # same checks as a session's setup.
    subprocess.run(
        [
            sys.executable,
            str(central_pkg_dir / "framework" / "runtime.py"),
            "compute",
            "--package",
            central_pkg_dir.name,
            "setup",
            "apply",
            "--profile",
            "default",
            "--answers",
            str(answers_file),
            "--workspace",
            str(staged_workspace),
        ],
        cwd=staged_workspace,
        env=installer_env,
        check=True,
    )

    # Propagate environment.json to the central store (staged_root is the
    # installer's TPU_AGENT_SUITE_HOME), so a command run outside the workspace
    # still resolves it, as a user-scope install would.
    ws_env = staged_workspace / ".tpu-agent-suite" / "environment.json"
    if ws_env.is_file():
        shutil.copy2(ws_env, staged_root / "environment.json")

    # The installer has just created .tpu-agent-suite/: point its run id at a
    # per-container file now, not only on the next cache hit.
    _clean_run_ids(staged_workspace)

    # Write sentinel indicating complete and successful staging
    sentinel.write_text("ok\n", encoding="utf-8")

    return StagingResult(
        staged_root=staged_root,
        staged_workspace=staged_workspace,
        staged_dist=staged_dist,
        central_pkg_dir=central_pkg_dir,
        is_empty=False,
    )


def resolve_kb_blackout_script(repo_root: Path,
                               script: Path | str | None = None) -> Path:
    """The kb_blackout.py to run: `script`, $EVAL_KB_BLACKOUT_SCRIPT, or the repo's."""
    chosen = script or os.environ.get(KB_BLACKOUT_SCRIPT_ENV)
    path = Path(chosen) if chosen else repo_root / KB_BLACKOUT_SCRIPT
    if not path.is_file():
        raise FileNotFoundError(
            f"kb_blackout script not found: {path} (set {KB_BLACKOUT_SCRIPT_ENV}"
            " to use another)")
    return path


def _private_paths(base: StagingResult) -> list[Path]:
    """Staging-root-relative paths a blacked-out copy must not share with the base.

    The data/ and references/ trees of each package root `apply` edits (the
    central store, and the harness build a user-scope arm installs from), and
    the workspace's .tpu-agent-suite/, which trials mount writable.
    """
    root = base.staged_root
    private = [
        (base.staged_workspace / WORKSPACE_STATE_DIRNAME).relative_to(root),
    ]
    for pkg_root in (base.central_pkg_dir, base.staged_dist):
        if pkg_root.is_relative_to(root):
            rel = pkg_root.relative_to(root)
            private.extend(rel / sub for sub in KB_BLACKOUT_PACKAGE_SUBTREES)
    return private


def link_tree(source: Path, destination: Path, private: list[Path]) -> None:
    """Mirror source at destination, sharing files by hard link.

    Files under a `private` path (relative to source) are copied instead, so
    an in-place write to them in the mirror never reaches source through a
    shared inode. Symlinks are recreated as symlinks; a file that cannot be
    hard-linked (another filesystem) is copied.
    """

    def is_private(rel: Path) -> bool:
        return any(rel == p or rel.is_relative_to(p) for p in private)

    for dirpath, dirnames, filenames in os.walk(source):
        here = Path(dirpath)
        rel_dir = here.relative_to(source)
        (destination / rel_dir).mkdir(parents=True, exist_ok=True)
        for name in [
                *filenames, *(d for d in dirnames if (here / d).is_symlink())
        ]:
            src = here / name
            dst = destination / rel_dir / name
            rel = rel_dir / name
            if rel == Path(SENTINEL):
                continue
            if src.is_symlink():
                os.symlink(os.readlink(src), dst)
            elif is_private(rel):
                shutil.copy2(src, dst)
            else:
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)


def _rebase(base: StagingResult, root: Path,
            manifest: Path | None) -> StagingResult:
    """The base's StagingResult with every path moved under root."""

    def moved(path: Path) -> Path:
        return root / path.relative_to(base.staged_root)

    return StagingResult(
        staged_root=root,
        staged_workspace=moved(base.staged_workspace),
        staged_dist=moved(base.staged_dist),
        central_pkg_dir=moved(base.central_pkg_dir),
        is_empty=False,
        kb_blackout_manifest=manifest,
    )


def export_staging_env(result: StagingResult) -> None:
    """Point the mount variables configs substitute at a staging result."""
    os.environ["STAGED_WORKSPACE"] = str(result.staged_workspace)
    os.environ["HOST_CENTRAL_PKG"] = str(result.central_pkg_dir)
    os.environ["HOST_CENTRAL_PKG_TARGET"] = (
        f"/root/.tpu-agent-suite/packages/{result.central_pkg_dir.name}")


def stage_kb_blackout_variant(
    base: StagingResult,
    spec: Mapping[str, Any],
    *,
    harness: str,
    compute_answers: dict[str, Any] | None = None,
    skills: list[str] | None = None,
    repo_root: Path | None = None,
    manifest: str = RELEASE_MANIFEST,
    script: Path | str | None = None,
) -> StagingResult:
    """Derive a copy of a staged package with one blackout spec's content removed.

    Install copies files and generates no knowledge-base content anywhere
    else (no index cache, no copied KB: the KB reaches the agent only through
    the package's data/ and references/), so the plan is applied after
    install, to a copy of the shared base. `kb_blackout.py plan` reads the
    base's installed package -- the same rendered files the copy holds, so
    the plan's line ranges match -- and `apply` edits the copy's central
    package and harness build. The copy shares every file `apply` cannot
    write with the base by hard link (link_tree). The repository's package/
    is never touched.

    A spec with mode `none`, or a base with nothing staged (a control arm),
    returns the base unchanged.

    The workspace (the compiled skills, agents and memory file, hard-linked
    from the base) carries no knowledge-base page: those files come from the
    package's skills/ and agents/, not from data/ or references/. They do use
    model ids such as GLM-5.2 in their message-shape examples (paths, model
    fields), which, like other code knowledge, the plan leaves in place.

    Once applied, each edited root is checked with `kb_blackout.py verify`.
    A finding in the knowledge base (data/, or an index row) fails staging;
    one elsewhere is reported loudly. The files outside the knowledge base
    that still name the held-out models (the plan's `code_knowledge`) are
    left in place by design and recorded in the manifest; staging warns with
    their count.

    The plan is computed once per base and spec in a process (the preflight
    and the run loop both stage each job).
    """
    if base.is_empty or spec.get("mode") == "none":
        return base
    repo = repo_root or find_repo_root()
    check_eval_harness_allowed(harness)
    compute = compute_answers or {"backend": "local"}
    kb_blackout = resolve_kb_blackout_script(repo, script)

    plan_text = _kb_blackout_plan(kb_blackout, spec, base, repo)
    plan = json.loads(plan_text)
    _warn_code_knowledge(spec, plan)

    digest = compute_staging_digest(
        repo_root=repo,
        harness=harness,
        compute_answers=compute,
        skills=skills,
        manifest=manifest,
        kb_blackout=spec,
        kb_blackout_plan_digest=str(plan.get("digest", "")),
    )
    user = os.environ.get("USER", "user")
    root = base.staged_root.parent / f"eval_staged_{user}_{digest}"
    result = _rebase(base, root, root / KB_BLACKOUT_MANIFEST)

    if (root / SENTINEL).is_file() and (root / KB_BLACKOUT_MANIFEST).is_file():
        # The copy's .tpu-agent-suite/ is its own, not the base's: clear it
        # the way the base's cache hit does.
        _clean_run_ids(result.staged_workspace)
        export_staging_env(result)
        print(f"==> kb_blackout copy cache hit: {root}")
        return result

    # Built beside its final name and renamed into place, so a run that dies
    # half way leaves no copy that looks complete.
    building = root.with_name(f"{root.name}.building-{os.getpid()}")
    shutil.rmtree(building, ignore_errors=True)
    print(f"==> kb_blackout {kb_blackout_key(spec)}: deriving {root}...")
    try:
        _build_kb_blackout_copy(base, building, plan_text, kb_blackout, repo,
                                spec)
    except BaseException:
        shutil.rmtree(building, ignore_errors=True)
        raise

    _move_into_place(building, root)
    export_staging_env(result)
    return result


def _build_kb_blackout_copy(base: StagingResult, building: Path,
                            plan_text: str, kb_blackout: Path, repo: Path,
                            spec: Mapping[str, Any]) -> None:
    """Link the base into building, apply the plan there and verify it."""
    link_tree(base.staged_root, building, _private_paths(base))
    built = _rebase(base, building, building / KB_BLACKOUT_MANIFEST)
    plan_copy = building / KB_BLACKOUT_PLAN
    plan_copy.write_text(plan_text, encoding="utf-8")

    for pkg_root, manifest_out in ((built.central_pkg_dir,
                                    built.kb_blackout_manifest),
                                   (built.staged_dist, None)):
        if not pkg_root.is_dir():
            continue
        cmd = [
            sys.executable,
            str(kb_blackout),
            "apply",
            "--plan",
            str(plan_copy),
            "--root",
            str(pkg_root),
        ]
        if manifest_out is not None:
            cmd.extend(["--manifest-out", str(manifest_out)])
        _run_kb_blackout(cmd, repo, "apply", spec)
    if not (building / KB_BLACKOUT_MANIFEST).is_file():
        raise RuntimeError(
            f"{kb_blackout} apply wrote no manifest to {building}")
    for pkg_root in (built.central_pkg_dir, built.staged_dist):
        if pkg_root.is_dir():
            _verify_kb_blackout(kb_blackout, plan_copy, pkg_root, base, repo,
                                spec)
    _clean_run_ids(built.staged_workspace)
    (building / SENTINEL).write_text("ok\n", encoding="utf-8")


# (script, central package, spec key) -> plan text, for this process.
_PLAN_CACHE: dict[tuple[str, str, str], str] = {}


def _run_kb_blackout(cmd: list[str], repo: Path, step: str, spec: Mapping[str,
                                                                          Any],
                     **kwargs: Any) -> subprocess.CompletedProcess:
    """Run a kb_blackout.py step; a failure stops staging, naming the spec."""
    try:
        return subprocess.run(cmd, cwd=repo, check=True, **kwargs)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip() if isinstance(exc.stderr,
                                                          str) else ""
        raise RuntimeError(
            f"kb_blackout {step} failed (exit {exc.returncode}) for "
            f"{kb_blackout_key(spec)}" +
            (f": {detail}" if detail else "")) from exc


def _kb_blackout_plan(kb_blackout: Path, spec: Mapping[str, Any],
                      base: StagingResult, repo: Path) -> str:
    """The plan for spec against the base's installed package, as text."""
    key = (str(kb_blackout), str(base.central_pkg_dir), kb_blackout_key(spec))
    if key in _PLAN_CACHE:
        return _PLAN_CACHE[key]
    with tempfile.TemporaryDirectory(prefix="kb_blackout_plan_") as tmp:
        spec_file = Path(tmp) / "spec.json"
        spec_file.write_text(json.dumps(dict(spec), indent=2),
                             encoding="utf-8")
        plan_file = Path(tmp) / KB_BLACKOUT_PLAN
        _run_kb_blackout([
            sys.executable,
            str(kb_blackout),
            "plan",
            "--spec",
            str(spec_file),
            "--package",
            str(base.central_pkg_dir),
            "--hand-patches",
            str(repo / KB_BLACKOUT_HAND_PATCHES),
            "--out",
            str(plan_file),
        ], repo, "plan", spec)
        _PLAN_CACHE[key] = plan_file.read_text(encoding="utf-8")
    return _PLAN_CACHE[key]


def _warn_code_knowledge(spec: Mapping[str, Any], plan: Mapping[str,
                                                                Any]) -> None:
    """Say loudly how many files outside the KB still name the held-out models.

    They stay by design (the plan's `code_knowledge`, recorded in the
    manifest): skills, references and scripts the agent needs as code.
    """
    kept = plan.get("code_knowledge") or []
    if kept:
        print(
            f"WARNING: kb_blackout {kb_blackout_key(spec)}: {len(kept)} "
            "file(s) outside the knowledge base still name the held-out "
            "models and stay visible (code_knowledge in the manifest), e.g. " +
            ", ".join(kept[:3]),
            file=sys.stderr)


def _in_knowledge_base(finding: Mapping[str, Any]) -> bool:
    """A verify finding about data/: a path under it, or an index row."""
    path = finding.get("path")
    return not isinstance(path, str) or path.startswith("data/")


def _verify_kb_blackout(kb_blackout: Path, plan_file: Path, pkg_root: Path,
                        base: StagingResult, repo: Path,
                        spec: Mapping[str, Any]) -> None:
    """Run `kb_blackout.py verify` on an applied root; fail on a KB leak."""
    cmd = [
        sys.executable,
        str(kb_blackout),
        "verify",
        "--plan",
        str(plan_file),
        "--root",
        str(pkg_root),
        # The registry the plan was made from.
        "--package",
        str(base.central_pkg_dir),
    ]
    res = subprocess.run(cmd,
                         cwd=repo,
                         check=False,
                         capture_output=True,
                         text=True)
    if res.returncode not in (0, 1):
        raise RuntimeError(
            f"kb_blackout verify failed (exit {res.returncode}) for "
            f"{kb_blackout_key(spec)} on {pkg_root}: {res.stderr.strip()}")
    try:
        findings = json.loads(res.stdout or "{}").get("findings") or []
    except (json.JSONDecodeError, AttributeError) as exc:
        raise RuntimeError(f"kb_blackout verify on {pkg_root} printed no "
                           f"findings JSON: {res.stdout[:200]!r}") from exc
    if res.returncode == 1 and not findings:
        raise RuntimeError(f"kb_blackout verify on {pkg_root} failed with "
                           f"no findings: {res.stderr.strip()}")
    leaks = [f for f in findings if _in_knowledge_base(f)]
    others = [f for f in findings if not _in_knowledge_base(f)]
    if others:
        print(f"WARNING: kb_blackout verify {kb_blackout_key(spec)} on "
              f"{pkg_root}: {len(others)} finding(s) outside data/: " +
              json.dumps(others[:5]),
              file=sys.stderr)
    if leaks:
        raise RuntimeError(
            f"kb_blackout verify {kb_blackout_key(spec)} on {pkg_root}: "
            f"{len(leaks)} finding(s) in the knowledge base: " +
            json.dumps(leaks[:10]))


def _frontmatter_field(text: str, field: str) -> str:
    """A single-line `field:` value from a document's YAML frontmatter."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return ""
    for line in lines[1:]:
        if line.strip() == "---":
            break
        key, sep, value = line.partition(":")
        if sep and key.strip() == field:
            return value.strip()
    return ""


def stub_agent_document(name: str, description: str) -> str:
    """A Claude Code agent definition that records its request and stops.

    It keeps the specialist's name and description, so the orchestrator routes
    to it exactly as it would to the real one, and grants only Read, so it can
    start no job. The trajectory records the delegation either way: the stub
    only has to return at once.
    """
    return (
        f"---\nname: {name}\ndescription: {description}\ntools: Read\n"
        "background: false\n---\n\n"
        f"You stand in for the `{name}` specialist in a routing evaluation."
        " The evaluation only checks that this agent was called. Do not "
        "do the task, run commands, or delegate. Reply with exactly this "
        f"one line and stop:\n\nSTUB {name}: request received.\n")


def _drop_produces(build_file: Path, stubbed: list[str]) -> None:
    """Remove the `produces` contract of each stubbed agent from build_file.

    A stub replies in plain text, and the SubagentStop schema check denies a
    reply with no JSON object, which would send the stub back for more turns.
    `accepts` stays, so the orchestrator's requests are still checked.
    """
    if not build_file.is_file():
        return
    build = json.loads(build_file.read_text(encoding="utf-8"))
    contracts = build.get("contracts") or {}
    for name in stubbed:
        contract = contracts.get(name)
        if isinstance(contract, dict):
            contract.pop("produces", None)
    build_file.write_text(json.dumps(build, indent=2) + "\n", encoding="utf-8")


def stage_stub_specialists_variant(
    base: StagingResult,
    *,
    harness: str,
    keep: frozenset[str] = STUB_SPECIALISTS_KEEP,
) -> StagingResult:
    """Derive a copy of a staged package whose specialists are stubs.

    For routing evals: the orchestrator is real, but every agent it can
    delegate to, other than those in `keep`, is replaced by a stub that records
    the call and returns at once (stub_agent_document), so a trial checks who
    was called without starting any specialist's work or TPU job.

    Like stage_kb_blackout_variant, the copy shares every file with the base by
    hard link except the ones it rewrites (the workspace's agent definitions)
    and the workspace state trials mount writable. The repository's package/
    is never touched. A base with nothing staged (a control arm) is returned
    unchanged.
    """
    if base.is_empty:
        return base
    agents_rel = STUB_SPECIALISTS_AGENT_DIRS.get(harness)
    if agents_rel is None:
        raise RuntimeError(
            f"--stub-specialists does not support the {harness!r} harness yet "
            f"(supported: {', '.join(sorted(STUB_SPECIALISTS_AGENT_DIRS))})")

    root = base.staged_root.with_name(
        f"{base.staged_root.name}-stubs-{STUB_SPECIALISTS_VERSION}")
    result = _rebase(
        base, root, base.kb_blackout_manifest
        and root / base.kb_blackout_manifest.name)
    if (root / SENTINEL).is_file() and (root /
                                        STUB_SPECIALISTS_MANIFEST).is_file():
        _clean_run_ids(result.staged_workspace)
        export_staging_env(result)
        print(f"==> stub-specialists copy cache hit: {root}")
        return result

    building = root.with_name(f"{root.name}.building-{os.getpid()}")
    shutil.rmtree(building, ignore_errors=True)
    print(f"==> stub-specialists: deriving {root}...")
    try:
        workspace_rel = base.staged_workspace.relative_to(base.staged_root)
        private = [
            workspace_rel / WORKSPACE_STATE_DIRNAME,
            workspace_rel / agents_rel,
        ]
        build_rel = None
        if base.central_pkg_dir.is_relative_to(base.staged_root):
            build_rel = (base.central_pkg_dir.relative_to(base.staged_root) /
                         BUILD_INFO_FILENAME)
            private.append(build_rel)
        link_tree(base.staged_root, building, private)
        agents_dir = building / workspace_rel / agents_rel
        stubbed: list[str] = []
        for path in sorted(agents_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            name = _frontmatter_field(text, "name") or path.stem
            if name in keep:
                continue
            path.write_text(stub_agent_document(
                name, _frontmatter_field(text, "description")),
                            encoding="utf-8")
            stubbed.append(name)
        if not stubbed:
            raise RuntimeError(
                f"--stub-specialists found no specialist to stub in "
                f"{agents_dir}")
        if build_rel is not None:
            _drop_produces(building / build_rel, stubbed)
        (building / STUB_SPECIALISTS_MANIFEST).write_text(json.dumps(
            {
                "version": STUB_SPECIALISTS_VERSION,
                "harness": harness,
                "stubbed": stubbed,
                "kept": sorted(keep),
            },
            indent=2),
                                                          encoding="utf-8")
        _clean_run_ids(building / workspace_rel)
        (building / SENTINEL).write_text("ok\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(building, ignore_errors=True)
        raise

    _move_into_place(building, root)
    export_staging_env(result)
    return result


def _move_into_place(building: Path, root: Path) -> None:
    """Rename a finished copy to root, never deleting a finished root.

    Several runs may derive the same copy at once; they take turns here
    under a lock file beside root. A copy is only ever renamed into place
    with its sentinel already written, so a root with a sentinel is another
    run's finished copy, which may be mounted: ours is discarded and theirs
    is used. A root without one is a leftover no run uses, and is replaced.
    """
    with open(root.with_name(f"{root.name}.lock"), "w",
              encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (root / SENTINEL).is_file():
            shutil.rmtree(building, ignore_errors=True)
            return
        shutil.rmtree(root, ignore_errors=True)
        os.rename(building, root)
