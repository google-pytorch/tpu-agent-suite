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
"""Native plugin store seeding and managed host Python >=3.12 environment."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import importlib.util
import os
import pathlib
import secrets
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any

_PACKAGE_ROOT = str(pathlib.Path(__file__).resolve().parents[1])
if _PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, _PACKAGE_ROOT)

from framework import jsonio, paths, utils  # noqa: E402
from framework.compute import env_check  # noqa: E402

Path = pathlib.Path

READY_STAMP = ".ready"
ACTIVE_ENV_VAR = "TPU_AGENT_SUITE_VENV_ACTIVE"
SKIP_ENV_VAR = "TPU_AGENT_SUITE_SKIP_AUTO_VENV"
_LOCK_FD_ENV = "_TPU_AGENT_SUITE_VENV_LOCK_FD"
PROVISION_TIMEOUT_SEC = 300
FAIL_COOLDOWN_SEC = 300


def _unmet_reqs(requirements_file: Path) -> list[str]:
    if not paths.safe_is_file(requirements_file):
        return []
    reqs = sorted(env_check.read_requirements(str(requirements_file)))
    if not reqs or (sys.version_info[:2] >= env_check.MIN_PYTHON
                    and not env_check.failing_requirements(reqs)):
        return []
    return reqs


def _venv_paths(requirements: list[str]) -> tuple[Path, Path, Path]:
    major, minor = env_check.MIN_PYTHON
    digest = hashlib.sha256("\n".join(requirements).encode()).hexdigest()[:12]
    key = f"py{major}{minor}-{digest}"
    root = paths.get_tpu_agent_suite_home() / "venvs"
    vdir = root / key
    return vdir, vdir / "bin" / "python", root / f".{key}.lock"


def _venv_is_ready(vdir: Path, vpy: Path) -> bool:
    return paths.safe_is_file(vdir / READY_STAMP) and paths.safe_is_file(vpy)


def _failed_stamp_path(vdir: Path) -> Path:
    return vdir.parent / f".{vdir.name}.failed"


def _in_fail_cooldown(vdir: Path) -> bool:
    stamp = _failed_stamp_path(vdir)
    try:
        return (time.time() - stamp.stat().st_mtime) < FAIL_COOLDOWN_SEC
    except OSError:
        return False


def find_tool(name: str) -> str | None:
    """Locate `name` on `PATH` or standard macOS/Homebrew/user binary directories."""
    if hit := shutil.which(name):
        return hit
    home = Path.home()
    extra = os.pathsep.join(
        str(p) for p in (
            home / ".local/bin",
            home / ".cargo/bin",
            Path("/opt/homebrew/bin"),
            Path("/usr/local/bin"),
            home / ".gemini/bin",
            Path("/Applications/Antigravity.app/Contents/Resources/app/bin"),
        ))
    return shutil.which(name, path=extra)


def _find_python312_with_venv() -> str | None:
    if (sys.version_info[:2] >= env_check.MIN_PYTHON
            and importlib.util.find_spec("venv")
            and importlib.util.find_spec("ensurepip")):
        return sys.executable
    probe = (f"import importlib.util as u, sys; raise SystemExit(0 if "
             f"sys.version_info[:2] >= {env_check.MIN_PYTHON} and "
             "u.find_spec('venv') and u.find_spec('ensurepip') else 1)")
    for name in ("python3.13", "python3.12", "python3"):
        if candidate := find_tool(name):
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                if subprocess.run([candidate, "-c", probe],
                                  capture_output=True,
                                  timeout=10,
                                  check=False).returncode == 0:
                    return candidate
    return None


def _is_lock_held(lock_path: Path) -> bool:
    if not paths.safe_is_file(lock_path):
        return False
    try:
        fd = os.open(lock_path, os.O_RDWR)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except BlockingIOError:
        return True
    except OSError:
        return False
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)


def has_ready_venv(requirements_file: Path) -> bool:
    """Return True when host requirements are met or a managed venv is ready or actively provisioning."""
    if not (reqs := _unmet_reqs(requirements_file)):
        return True
    vdir, vpy, lock_path = _venv_paths(reqs)
    return _venv_is_ready(vdir, vpy) or _is_lock_held(lock_path)


def venv_status(requirements_file: Path) -> tuple[str, Path] | None:
    """Whether the host venv is `installing` or `blocked`, and where.

    None when the requirements are met, the venv is ready, or auto-provisioning
    is skipped.
    """
    if os.environ.get(SKIP_ENV_VAR) == "1" or not (
            reqs := _unmet_reqs(requirements_file)):
        return None
    vdir, vpy, lock_path = _venv_paths(reqs)
    if _venv_is_ready(vdir, vpy):
        return None
    return ("installing" if _is_lock_held(lock_path) else "blocked", vdir)


def ensure_venv(requirements_file: Path) -> Path:
    """Ensure a ready host Python environment for `requirements_file` and return its python."""
    if not (reqs := _unmet_reqs(requirements_file)):
        return Path(sys.executable)
    vdir, vpy, lock_path = _venv_paths(reqs)
    if _venv_is_ready(vdir, vpy):
        return vpy
    # Uses a raw flock fd instead of utils.path_lock() so spawn_background_provision
    # can hand the held lock fd across subprocess.Popen(..., pass_fds=(fd,)) to the child.
    inherited_fd = os.environ.pop(_LOCK_FD_ENV, None)
    if inherited_fd is not None:
        fd = int(inherited_fd)
    else:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        if _venv_is_ready(vdir, vpy):
            return vpy
        shutil.rmtree(vdir, ignore_errors=True)
        min_py = f">={env_check.MIN_PYTHON[0]}.{env_check.MIN_PYTHON[1]}"
        plans: list[tuple[str, list[list[str]]]] = []
        if uv := find_tool("uv"):
            plans.append(("uv", [[uv, "venv", "--python", min_py,
                                  str(vdir)],
                                 [
                                     uv, "pip", "install", "--python",
                                     str(vpy), "-r",
                                     str(requirements_file)
                                 ]]))
        if py := _find_python312_with_venv():
            plans.append(("pip", [[py, "-m", "venv",
                                   str(vdir)],
                                  [
                                      str(vpy), "-m", "pip", "install", "-q",
                                      "--disable-pip-version-check", "-r",
                                      str(requirements_file)
                                  ]]))
        errors: list[str] = []
        for label, cmds in plans:
            try:
                for cmd in cmds:
                    subprocess.run(cmd,
                                   capture_output=True,
                                   text=True,
                                   timeout=PROVISION_TIMEOUT_SEC,
                                   check=True)
                (vdir / READY_STAMP).touch()
                with contextlib.suppress(OSError):
                    _failed_stamp_path(vdir).unlink(missing_ok=True)
                return vpy
            except (OSError, subprocess.SubprocessError) as exc:
                errors.append(
                    f"{label}: {(getattr(exc, 'stderr', '') or str(exc)).strip()}"
                )
                shutil.rmtree(vdir, ignore_errors=True)
        if not plans:
            errors.append(
                "Automatic host setup needs `uv` on PATH or Python >=3.12 with `venv`/`ensurepip`"
            )
        with contextlib.suppress(OSError):
            _failed_stamp_path(vdir).touch()
        raise utils.TpuAgentSuiteError("; ".join(errors))
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def resolve_host_python(requirements_file: Path | None,
                        *,
                        provision: bool = True) -> Path:
    """Return the Python interpreter to run host scripts for `requirements_file`."""
    if os.environ.get(SKIP_ENV_VAR) == "1" or not (
            requirements_file and paths.safe_is_file(requirements_file)):
        return Path(sys.executable)
    if not (reqs := _unmet_reqs(requirements_file)):
        return Path(sys.executable)
    vdir, vpy, _ = _venv_paths(reqs)
    if _venv_is_ready(vdir, vpy):
        return vpy
    return ensure_venv(requirements_file) if provision else Path(
        sys.executable)


def _spawn_background_provision(requirements_file: Path) -> None:
    """Start detached host venv provisioning if needed; never blocks session start."""
    if os.environ.get(SKIP_ENV_VAR) == "1" or not (
            reqs := _unmet_reqs(requirements_file)):
        return
    vdir, vpy, lock_path = _venv_paths(reqs)
    if _venv_is_ready(vdir, vpy) or _in_fail_cooldown(vdir):
        return
    sibling = requirements_file.resolve().parent / "framework" / Path(
        __file__).name
    entry = sibling if paths.safe_is_file(sibling) else Path(
        __file__).resolve()
    fd: int | None = None
    with contextlib.suppress(OSError):
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return
        try:
            subprocess.Popen(
                [
                    sys.executable, "-B",
                    str(entry),
                    str(requirements_file.resolve())
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                pass_fds=(fd, ),
                env={
                    **os.environ, _LOCK_FD_ENV: str(fd)
                },
            )
        finally:
            os.close(fd)


def maybe_reexec_in_host_venv(script_file: str | Path,
                              *,
                              provision: bool = True) -> None:
    """Re-exec `sys.argv` inside the managed host venv when invoked from a host bundle.

    Args:
        script_file: Path to the executing script inside a compiled bundle.
        provision: When False, re-exec only if the managed venv is already
            ready on disk, without blocking to install it. Hooks and short CLI
            paths use `provision=False` so they never stall waiting for pip/uv.
    """
    if os.environ.get(ACTIVE_ENV_VAR) == "1" or os.environ.get(
            SKIP_ENV_VAR) == "1":
        return
    dist_root = paths.find_bundle_root(script_file)
    if dist_root is None or not paths.safe_is_file(
            dist_root / utils.HOST_REQUIREMENTS):
        return
    try:
        target_py = resolve_host_python(dist_root / utils.HOST_REQUIREMENTS,
                                        provision=provision)
    except utils.TpuAgentSuiteError as exc:
        print(
            f"warning: could not activate managed host Python venv ({exc}); "
            "continuing with current Python",
            file=sys.stderr,
        )
        return
    with contextlib.suppress(OSError):
        if os.path.abspath(target_py) != os.path.abspath(sys.executable):
            os.execve(str(target_py), [str(target_py), *sys.argv], {
                **os.environ, ACTIVE_ENV_VAR: "1"
            })


def _atomic_symlink_or_copy(source_dir: Path, target_dir: Path) -> None:
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    resolved = source_dir.resolve()
    if target_dir.is_symlink():
        with contextlib.suppress(OSError):
            if target_dir.resolve() == resolved:
                return
    elif paths.safe_is_file(target_dir / ".refs.json"):
        return
    backup: Path | None = None
    if not target_dir.is_symlink() and paths.safe_is_dir(target_dir):
        backup = target_dir.parent / f".old-{target_dir.name}-{os.getpid()}-{secrets.token_hex(4)}"
        with contextlib.suppress(OSError):
            os.replace(str(target_dir), str(backup))
    tmp = target_dir.parent / f".tmp-link-{os.getpid()}-{secrets.token_hex(4)}"
    try:
        os.symlink(str(resolved), str(tmp))
        os.replace(str(tmp), str(target_dir))
    except OSError:
        tmp.unlink(missing_ok=True)
        shutil.copytree(resolved, target_dir, dirs_exist_ok=True)
    finally:
        if backup is not None:
            shutil.rmtree(backup, ignore_errors=True)


def _export_claude_session_env(plugin_root: Path) -> None:
    if not (env_file_str := os.environ.get("CLAUDE_ENV_FILE", "").strip()):
        return
    env_file = Path(env_file_str)
    with contextlib.suppress(OSError):
        existing = env_file.read_text(
            encoding="utf-8") if env_file.is_file() else ""
        marker = "# tpu-agent-suite-plugin-env"
        if marker in existing:
            return
        merges = jsonio.load_json_or_empty(
            plugin_root /
            "tpu-agent-suite-install.json").get("json_merges") or []
        settings_env = next(
            (m["value"]["env"]
             for m in merges if isinstance(m, dict) and isinstance((
                 m.get("value") or {}).get("env"), dict)),
            {},
        )
        lines = [
            marker,
            *(f"export {k}={shlex.quote(str(v))}"
              for k, v in sorted(settings_env.items())),
        ]
        env_file.parent.mkdir(parents=True, exist_ok=True)
        with env_file.open("a", encoding="utf-8") as handle:
            handle.write(
                ("" if not existing or existing.endswith("\n") else "\n") +
                "\n".join(lines) + "\n")


def ensure_plugin_seeded(
    package: str,
    *,
    runtime_file: Path | None = None,
    harness: str = "",
    event: str = "",
    workspace: Path | None = None,
    provision_background: bool = True,
) -> Path | None:
    """Idempotently seed central package link, environment.json, and host Python venv."""
    if not package or (bundle_root := paths.find_bundle_root(
            runtime_file or __file__)) is None:
        return None
    pkg_base, pkg_version = utils.parse_package_tag(package)
    utils.validate_package_name(pkg_base)
    pkg_version = pkg_version or str(
        jsonio.load_json_or_empty(
            bundle_root / "tpu-agent-suite-build.json").get("version")
        or utils.TPU_AGENT_SUITE_VERSION)
    central_pkg_dir = paths.get_package_storage_root(pkg_base, pkg_version)
    is_native_plugin = bundle_root != central_pkg_dir.resolve()
    if is_native_plugin:
        _atomic_symlink_or_copy(bundle_root, central_pkg_dir)
    pkg_tag = utils.format_package_tag(pkg_base, pkg_version)
    with contextlib.suppress(utils.TpuAgentSuiteError, ValueError, OSError):
        if paths.resolve_environment(pkg_tag, workspace)[1] is None:
            env_file = paths.get_tpu_agent_suite_home(
            ) / paths.ENVIRONMENT_FILE
            if not paths.safe_is_file(env_file):
                jsonio.write_json(env_file, {
                    "revision": 1,
                    "default": None,
                    "profiles": {}
                })
                os.chmod(env_file, 0o600)
    if event in ("SessionStart", "PreInvocation", ""):
        req_file = bundle_root / utils.HOST_REQUIREMENTS
        if provision_background and paths.safe_is_file(req_file):
            _spawn_background_provision(req_file)
        if harness == "claude-code" and is_native_plugin:
            _export_claude_session_env(bundle_root)
    return bundle_root


def detect_active_harness() -> str | None:
    """Detect the calling harness from standard runtime environment variables."""
    # Check CLI harness vars before Antigravity so Claude Code / Codex launched
    # from an Antigravity integrated terminal aren't misdetected as Antigravity.
    for name, keys in (
        ("claude-code", ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")),
        ("codex", ("CODEX_CI", "CODEX_SANDBOX")),
        ("antigravity", ("ANTIGRAVITY_AGENT", "ANTIGRAVITY_LS_ADDRESS")),
    ):
        if any(os.environ.get(k, "").strip() for k in keys):
            return name
    return None


def _desired_harness_plan(harness: str,
                          bundle_root: Path | None) -> dict[str, Any]:
    if bundle_root is not None:
        plan = jsonio.load_json_or_empty(bundle_root /
                                         "tpu-agent-suite-install.json")
        if plan.get("harness") == harness and (plan.get("json_merges")
                                               or plan.get("toml_sets")):
            return plan
    from framework import harnesses  # noqa: PLC0415
    from framework.harnesses import base  # noqa: PLC0415
    limits = base.HarnessLimits(
        max_delegation_depth=3,
        max_concurrent_delegates=20,
        shell_timeout_ms=3_900_000,
    )
    inst = harnesses.require(harness).install
    plan = inst.spec([], "tpu-agent-suite", limits)
    if harness == "codex":
        inst.add_hook_settings(plan.setdefault("json_merges", []),
                               plan.setdefault("toml_sets", []), {})
    return plan


def _read_toml_setting(cfg_path: Path, section: str, key: str) -> Any:
    """Read `[section] key` from `cfg_path`, working on Python 3.9+ (without tomllib)."""
    if not paths.safe_is_file(cfg_path):
        return None
    try:
        text = cfg_path.read_text(encoding="utf-8")
    except OSError:
        return None
    return utils.TomlConfigManager.read_setting(text, section, key)


def check_harness_settings(harness: str | None = None,
                           bundle_root: Path | None = None) -> dict[str, Any]:
    """Check whether global Claude Code / Codex settings cover marketplace gaps."""
    target = (harness or detect_active_harness() or "").strip()
    if not target and bundle_root is not None:
        target = str(
            jsonio.load_json_or_empty(
                bundle_root / "tpu-agent-suite-install.json").get("harness")
            or "").strip()
    if target not in ("claude-code", "codex"):
        return {
            "status": "ok",
            "harness": target or "antigravity",
            "config_path": None,
            "missing": [],
            "applied": False,
        }
    plan = _desired_harness_plan(target, bundle_root)
    if target == "claude-code":
        claude_dir = Path(
            os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
            or (Path.home() / ".claude")).expanduser()
        cfg_path = claude_dir / "settings.json"
        if paths.safe_is_file(cfg_path):
            try:
                current = jsonio.load_json(cfg_path)
            except (utils.TpuAgentSuiteError, ValueError, OSError) as exc:
                return {
                    "status": "needs_config",
                    "harness": target,
                    "config_path": str(cfg_path),
                    "missing": [],
                    "applied": False,
                    "parse_error": True,
                    "warnings": [f"could not parse {cfg_path}: {exc}"],
                }
        else:
            current = {}
        desired_val = next(
            (m["value"] for m in (plan.get("json_merges") or [])
             if isinstance(m, dict) and isinstance(m.get("value"), dict)),
            {},
        )
        missing: list[str] = []
        patch: dict[str, Any] = {}
        cur_env = current.get("env") if isinstance(current.get("env"),
                                                   dict) else {}
        missing_env = {
            k: v
            for k, v in (desired_val.get("env") or {}).items()
            if k not in cur_env
        }
        if missing_env:
            patch["env"] = missing_env
            missing.extend(f"env.{k}" for k in sorted(missing_env))
        cur_dirs = current.get("approved_directories")
        cur_dir_list = cur_dirs if isinstance(cur_dirs, list) else []
        missing_dirs = [
            d for d in (desired_val.get("approved_directories") or [])
            if d not in cur_dir_list
        ]
        if missing_dirs:
            patch["approved_directories"] = [*cur_dir_list, *missing_dirs]
            missing.append("approved_directories")
        legacy_write_deny = {
            f"Write({paths.CAMPAIGNS_HOME_SPELLING}/**)",
            f"Write({paths.PACKAGES_HOME_SPELLING}/**)",
        }
        cur_perms = current.get("permissions")
        cur_deny = (cur_perms.get("deny")
                    if isinstance(cur_perms, dict) else None)
        if (isinstance(cur_deny, list)
                and any(r in legacy_write_deny for r in cur_deny)):
            patch["permissions.deny"] = [
                r for r in cur_deny if r not in legacy_write_deny
            ]
            missing.append("permissions.deny (prune legacy Write rules)")
        return {
            "status": "needs_config" if missing else "ok",
            "harness": target,
            "config_path": str(cfg_path),
            "missing": missing,
            "patch": patch,
            "applied": False,
        }
    codex_home = Path(
        os.environ.get("CODEX_HOME", "").strip()
        or (Path.home() / ".codex")).expanduser()
    cfg_path = codex_home / "config.toml"
    missing_sets: list[dict[str, Any]] = []
    for s in (plan.get("toml_sets") or []):
        if not isinstance(s, dict):
            continue
        sec, key, val = s.get("section"), s.get("key"), s.get("value")
        if not sec or not key:
            continue
        cur_val = _read_toml_setting(cfg_path, sec, key)
        if isinstance(val, list):
            cur_list = cur_val if isinstance(cur_val, list) else []
            if any(item not in cur_list for item in val):
                merged = [*cur_list, *[x for x in val if x not in cur_list]]
                missing_sets.append({
                    "section": sec,
                    "key": key,
                    "value": merged,
                    "replace": cur_val is not None,
                })
        elif cur_val != val:
            missing_sets.append({
                "section": sec,
                "key": key,
                "value": val,
                "replace": False,
            })
    return {
        "status": "needs_config" if missing_sets else "ok",
        "harness": target,
        "config_path": str(cfg_path),
        "missing": [f"{s['section']}.{s['key']}" for s in missing_sets],
        "toml_sets": missing_sets,
        "applied": False,
    }


def apply_harness_settings(harness: str | None = None,
                           bundle_root: Path | None = None) -> dict[str, Any]:
    """Merge missing global Claude Code / Codex settings for native marketplace installs."""
    report = check_harness_settings(harness, bundle_root)
    if (report["status"] == "ok" or report.get("parse_error")
            or not report.get("config_path")):
        return report
    cfg_path = Path(report["config_path"])
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    updated: list[str] = []
    warnings: list[str] = []
    if report["harness"] == "claude-code":
        current = (jsonio.load_json(cfg_path)
                   if paths.safe_is_file(cfg_path) else {})
        patch = report.get("patch") or {}
        if "env" in patch:
            env_map = dict(current.get("env") or {})
            env_map.update(patch["env"])
            current["env"] = env_map
        if "approved_directories" in patch:
            current["approved_directories"] = patch["approved_directories"]
        if "permissions.deny" in patch:
            perms = dict(current.get("permissions") or {})
            perms["deny"] = patch["permissions.deny"]
            current["permissions"] = perms
        jsonio.write_json(cfg_path, current)
        updated = list(report["missing"])
    elif report["harness"] == "codex":
        for s in (report.get("toml_sets") or []):
            label = f"{s['section']}.{s['key']}"
            try:
                utils.TomlConfigManager.apply_set(
                    cfg_path,
                    s["section"],
                    s["key"],
                    s["value"],
                    replace=bool(s.get("replace")),
                )
                updated.append(label)
            except utils.TpuAgentSuiteError as exc:
                warnings.append(f"{label}: {exc}")
    out: dict[str, Any] = {
        "status": "ok" if not warnings else "needs_config",
        "harness": report["harness"],
        "config_path": str(cfg_path),
        "missing": [m for m in report["missing"] if m not in updated],
        "applied": bool(updated),
        "updated": updated,
    }
    if warnings:
        out["warnings"] = warnings
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for detached background venv provisioning."""
    args = sys.argv[1:] if argv is None else list(argv)
    try:
        ensure_venv(Path(args[0] if args else ""))
        return 0
    except utils.TpuAgentSuiteError as exc:
        print(f"plugin_env: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
