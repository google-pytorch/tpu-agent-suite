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
"""Locating the git repository, the central store, and its packages.

Covers the enclosing git repository, the ~/.tpu-agent-suite store, and the
packages installed in it.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
from typing import Any

from framework import jsonio, utils

Path = pathlib.Path

# Plan-relative prefix for central-store payloads
# (~/.tpu-agent-suite/packages/), as spelled by central_prefix_for.
TPU_AGENT_SUITE_DIRNAME = ".tpu-agent-suite"
PACKAGES_DIRNAME = "packages"
RUNS_DIRNAME = "runs"
SESSIONS_DIRNAME = "sessions"
STUDIES_DIRNAME = "studies"
# Protected campaign store: the Hillclimber's sealed jobs (`sealed_jobs/`),
# per-run sealed guardrails (`runs/<run_id>/guardrails.json`), and
# `framework.hc.paths` data.
CAMPAIGNS_DIRNAME = "campaigns"
SEALED_JOBS_DIRNAME = "sealed_jobs"
GUARDRAILS_FILENAME = "guardrails.json"
CENTRAL_PACKAGES_PREFIX = f"{TPU_AGENT_SUITE_DIRNAME}/{PACKAGES_DIRNAME}"
# Per-install config files in .tpu-agent-suite/ (at most one package per
# workspace or user scope).
ENVIRONMENT_FILE = "environment.json"
OWNERSHIP_FILE = "ownership.json"
# Each profile's last `compute setup verify` result, beside environment.json.
VERIFICATION_FILE = "verification.json"

# Home-anchored paths for compiled prompts ("~/" expands on the target machine).
# Runtime code uses get_tpu_agent_suite_home() instead so $TPU_AGENT_SUITE_HOME
# works.
TPU_AGENT_SUITE_HOME_SPELLING = f"~/{TPU_AGENT_SUITE_DIRNAME}"
PACKAGES_HOME_SPELLING = f"{TPU_AGENT_SUITE_HOME_SPELLING}/{PACKAGES_DIRNAME}"
RUNS_HOME_SPELLING = f"{TPU_AGENT_SUITE_HOME_SPELLING}/{RUNS_DIRNAME}"
CAMPAIGNS_HOME_SPELLING = (
    f"{TPU_AGENT_SUITE_HOME_SPELLING}/{CAMPAIGNS_DIRNAME}")

# The workspace file naming its active run (see record_active_run).
ACTIVE_RUN_FILE = "current_run_id"


def find_git_root(start: Path) -> Path | None:
    """Nearest ancestor of `start` (inclusive) containing `.git`, or None."""
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def default_tpu_agent_suite_home() -> Path:
    """Default central store path (~/.tpu-agent-suite)."""
    return (Path.home() / TPU_AGENT_SUITE_DIRNAME).resolve()


def get_tpu_agent_suite_home() -> Path:
    """Return the central storage root ($TPU_AGENT_SUITE_HOME or ~/.tpu-agent-suite).

    $TPU_AGENT_SUITE_HOME is for test isolation. Compiled hooks and prompts
    hardcode ~/.tpu-agent-suite, so real installs reject custom values unless
    --relocated-store is passed.
    """
    env_home = os.environ.get("TPU_AGENT_SUITE_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser().resolve()
    return default_tpu_agent_suite_home()


def get_package_storage_root(package: str = "", version: str = "") -> Path:
    """Return the central storage path for a package (~/.tpu-agent-suite/packages/<pkg>@<ver>/)."""
    tpu_agent_suite_home = get_tpu_agent_suite_home()
    if not package:
        return tpu_agent_suite_home
    utils.validate_package_name(package)
    pkg_tag = utils.format_package_tag(package, version)
    return tpu_agent_suite_home / PACKAGES_DIRNAME / pkg_tag


def tpu_agent_suite_dir_for(workspace: "Path | str") -> Path:
    """Return the .tpu-agent-suite/ config directory for a workspace or $HOME."""
    ws = Path(workspace).expanduser().resolve()
    if ws == Path.home().resolve():
        return get_tpu_agent_suite_home()
    return ws / TPU_AGENT_SUITE_DIRNAME


def safe_is_file(path: Path) -> bool:
    """Return `path.is_file()`, treating OS permission errors as False."""
    try:
        return path.is_file()
    except OSError:
        return False


def safe_is_dir(path: Path) -> bool:
    """Return `path.is_dir()`, treating OS permission errors as False."""
    try:
        return path.is_dir()
    except OSError:
        return False


def find_bundle_root(start: Path | str) -> Path | None:
    """Return the enclosing compiled distribution/plugin root, or None."""
    p = Path(start).resolve()
    candidates = [p, *p.parents] if safe_is_dir(p) else list(p.parents)
    return next((c for c in candidates
                 if safe_is_file(c / "tpu-agent-suite-build.json")), None)


def _installed_package_dir(pkg_base: str,
                           pkg_version: str = "") -> Path | None:
    """Return in-bundle or central directory for `pkg_base` (and optional `pkg_version`)."""
    bundle = find_bundle_root(__file__)
    info = (jsonio.load_json_or_empty(bundle / "tpu-agent-suite-build.json")
            if bundle else {})
    if (bundle and info.get("source") == pkg_base and
        (not pkg_version or str(info.get("version") or "") == pkg_version)):
        return bundle
    central_pkg = get_package_storage_root(pkg_base, pkg_version)
    if safe_is_dir(central_pkg):
        return central_pkg
    return latest_installed_package(pkg_base) if not pkg_version else None


def resolve_environment(
        package: str,
        workspace: "Path | str | None" = None) -> "tuple[dict, Path | None]":
    """Resolve environment.json for `package`, checking `workspace` then user scope.

    Returns (config_dict, path), or ({}, None) if the package isn't installed
    in either scope. Raises TpuAgentSuiteError if ownership.json claims the
    package is installed but environment.json is missing.
    """
    if not package:
        raise utils.TpuAgentSuiteError(
            "a package is required to resolve environment config")
    base, version = utils.parse_package_tag(package)

    home = get_tpu_agent_suite_home()
    levels = [tpu_agent_suite_dir_for(workspace)
              ] if workspace is not None else []
    levels.append(home)
    for tpu_agent_suite_dir in dict.fromkeys(levels):
        env_file = tpu_agent_suite_dir / ENVIRONMENT_FILE
        ledger_file = tpu_agent_suite_dir / OWNERSHIP_FILE
        owner = jsonio.load_json_or_empty(ledger_file) if safe_is_file(
            ledger_file) else None
        if owner is not None and owner.get("package") != base:
            if not (tpu_agent_suite_dir == home
                    and _installed_package_dir(base, version) is not None):
                continue
            owner = None
        if safe_is_file(env_file):
            return json.loads(env_file.read_text(encoding="utf-8")), env_file
        if owner is not None:
            raise utils.TpuAgentSuiteError(
                f"{base} is installed ({ledger_file}) but"
                f" {env_file} is missing -- re-run the installer to"
                " restore it, then set compute up again")

    return {}, None


def get_runs_root() -> Path:
    """Return the central runs directory (~/.tpu-agent-suite/runs/)."""
    return get_tpu_agent_suite_home() / RUNS_DIRNAME


def get_sessions_root() -> Path:
    """Return the central session records directory (~/.tpu-agent-suite/sessions/)."""
    return get_tpu_agent_suite_home() / SESSIONS_DIRNAME


def get_run_root(run_id: str) -> Path:
    """Return the run directory for `run_id` (~/.tpu-agent-suite/runs/<run_id>/)."""
    utils.validate_run_id(run_id)
    return get_runs_root() / run_id


def get_started_run_root(run_id: str) -> Path:
    """The run directory a session created; refused, never made, if absent.

    Writing under an id no session started would build a second, silently
    diverging set of run files.
    """
    root = get_run_root(run_id)
    if not root.is_dir():
        raise utils.TpuAgentSuiteError(
            f"run {run_id} has no directory at {root}; use the run id your"
            " session was given")
    return root


def get_run_artifacts_dir(run_id: str) -> Path:
    """Return the artifacts directory for `run_id` (~/.tpu-agent-suite/runs/<run_id>/artifacts/)."""
    return get_run_root(run_id) / "artifacts"


def get_items_dir(run_id: str) -> Path:
    """The delegation item store of a run (~/.tpu-agent-suite/runs/<id>/items/).

    Items are the run's unit of delegated work: one run's agents queue,
    claim and answer each other's requests in here, so the store belongs to
    the run rather than to a session or a workspace. A subagent started from
    another directory reaches the same store from the same run id.
    """
    return get_run_root(run_id) / "items"


def get_items_lock(run_id: str) -> Path:
    """The advisory lock guarding a run's item store.

    A hidden regular file beside the run directory, not inside `items/`, so
    taking the lock to create the store does not create it first.
    """
    utils.validate_run_id(run_id)
    return get_runs_root() / f".{run_id}.items.lock"


def get_studies_root() -> Path:
    """Return the central studies directory (~/.tpu-agent-suite/studies/)."""
    return get_tpu_agent_suite_home() / STUDIES_DIRNAME


def get_study_root(study_id: str) -> Path:
    """Return the directory for `study_id` (~/.tpu-agent-suite/studies/<study_id>/)."""
    utils.validate_study_id(study_id)
    return get_studies_root() / study_id


def get_campaigns_root() -> Path:
    """Return the Hillclimber's protected store (~/.tpu-agent-suite/campaigns/).

    Harness sandboxes deny agents this directory. What is inside it is laid
    out by `framework.hc.paths`; `compute` needs only the sealed-jobs root.
    """
    return get_tpu_agent_suite_home() / CAMPAIGNS_DIRNAME


def get_sealed_jobs_root() -> Path:
    """Return where jobs hc.py submits live (~/.tpu-agent-suite/campaigns/sealed_jobs/)."""
    return get_campaigns_root() / SEALED_JOBS_DIRNAME


def get_sealed_guardrails_root() -> Path:
    """Return the protected per-run store (`~/.tpu-agent-suite/campaigns/runs/`)."""
    return get_campaigns_root() / RUNS_DIRNAME


def get_run_guardrails_file(run_id: str) -> Path:
    """Return the protected guardrails state file for `run_id`."""
    utils.validate_run_id(run_id)
    return get_sealed_guardrails_root() / run_id / GUARDRAILS_FILENAME


def central_prefix_for(package: str, version: str = "") -> str:
    """Return the plan-relative central payload prefix for a package version."""
    return f"{CENTRAL_PACKAGES_PREFIX}/{utils.format_package_tag(package, version)}"


def central_home_spelling_for(package: str, version: str = "") -> str:
    """Return the home-anchored spelling of a central package dir for prose."""
    return f"~/{central_prefix_for(package, version)}"


def _central_workspace_active_run_file(workspace: Path) -> Path:
    """Return central active-run pointer path for zero-repo native plugin workspaces."""
    digest = hashlib.sha256(str(
        workspace.resolve()).encode("utf-8")).hexdigest()[:16]
    return get_sessions_root() / "workspaces" / digest / ACTIVE_RUN_FILE


def record_active_run(run_id: str, workspace: Path | str) -> None:
    """Record `run_id` in `.tpu-agent-suite/current_run_id` if present, else centrally."""
    utils.validate_run_id(run_id)
    local_dir = Path(workspace) / TPU_AGENT_SUITE_DIRNAME
    marker = (local_dir / ACTIVE_RUN_FILE if safe_is_dir(local_dir) else
              _central_workspace_active_run_file(Path(workspace)))
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(run_id, encoding="utf-8")


def get_active_run_id(workspace: Path | str | None = None) -> str | None:
    """Return the active run ID for `workspace` (or cwd), searching parent directories."""
    start = Path(workspace) if workspace else Path.cwd()
    for candidate in (start, *start.parents):
        for marker in (candidate / TPU_AGENT_SUITE_DIRNAME / ACTIVE_RUN_FILE,
                       _central_workspace_active_run_file(candidate)):
            try:
                if marker.is_file():
                    run_id = marker.read_text(encoding="utf-8").strip()
                    utils.validate_run_id(run_id)
                    return run_id
            except (OSError, utils.TpuAgentSuiteError):
                continue
    return None


def get_installed_package_root(package: str = "") -> Path:
    """Return the installed package directory (or suite home when `package` is empty)."""
    if not package:
        return get_tpu_agent_suite_home()
    installed = _installed_package_dir(*utils.parse_package_tag(package))
    if installed is not None:
        return installed
    raise utils.TpuAgentSuiteError(
        f"package {package} is not installed in"
        f" {get_tpu_agent_suite_home() / PACKAGES_DIRNAME} --"
        " install the distribution first")


def get_environment(workspace: Path | str | None = None,
                    package: str = "") -> tuple[dict[str, Any], Path | None]:
    """Load environment.json for `package` in `workspace` or user scope."""
    try:
        return resolve_environment(package, workspace)
    except ValueError as exc:
        raise utils.TpuAgentSuiteError(
            f"environment.json is not valid JSON: {exc}. Fix it, or delete "
            "it and set compute up again.") from exc


def latest_installed_package(package: str) -> Path | None:
    """Return the highest installed version directory for `package`, or None."""
    if not package:
        return None
    packages_root = get_tpu_agent_suite_home() / PACKAGES_DIRNAME
    if not safe_is_dir(packages_root):
        return None

    candidates: list[tuple[utils.SemVer, Path]] = []
    for entry in packages_root.iterdir():
        if not entry.is_dir():
            continue
        name, _, version = entry.name.partition("@")
        if name != package or not version:
            continue
        try:
            candidates.append((utils.SemVer.parse(version), entry))
        except (ValueError, utils.TpuAgentSuiteError):
            continue

    if not candidates:
        return None
    return max(candidates, key=lambda pair: pair[0])[1]


def is_protected_script_path(raw_path: str) -> bool:
    """True when `raw_path` lives under installed package or campaign `scripts/`."""
    if not raw_path:
        return False
    try:
        resolved = Path(raw_path).expanduser().resolve()
    except (OSError, ValueError):
        return False
    for root in (get_tpu_agent_suite_home() / PACKAGES_DIRNAME,
                 get_campaigns_root()):
        try:
            rel = resolved.relative_to(root.resolve()).as_posix()
        except (OSError, ValueError):
            continue
        parts = rel.split("/")
        if len(parts) >= 3 and parts[1] == "scripts":
            return True
    return False
