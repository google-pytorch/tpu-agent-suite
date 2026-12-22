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
"""Detached host wrapper for multi-job inference serving sweeps."""

from __future__ import annotations

import argparse
import datetime
import os
import pathlib
import shlex
import signal
import subprocess
import sys
import time
import uuid
from typing import Any, Mapping, Sequence

from framework import jsonio
from framework import paths as base_paths
from framework import utils
from framework.compute import config as compute_config
from framework.compute import lease as compute_lease
from framework.compute.drivers import jobs as compute_jobs
from framework.hc import campaign_ops, constants, paths

Path = pathlib.Path
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]

WRAPPER_SPEC_FILE = "wrapper_spec.json"
WRAPPER_META_FILE = "wrapper_meta.json"
WRAPPER_DONE_FILE = "wrapper_done.json"
WRAPPER_CANCELLED_FILE = "wrapper_cancelled.json"
WRAPPER_LOG_FILE = "wrapper.log"
CLEANUP_LOCK_FILENAME = ".cleanup.lock"
SWEEP_ALREADY_DONE = "Done"


def new_sweep_job_id() -> str:
    """Mint a collision-free `sweep_<YYYYMMDDHHMMSS>_<6 hex>` identifier."""
    stamp = datetime.datetime.now(
        datetime.timezone.utc).strftime("%Y%m%d%H%M%S")
    return f"sweep_{stamp}_{uuid.uuid4().hex[:6]}"


def is_sweep_job_id(job_id: str) -> bool:
    """Return True iff `job_id` is a detached sweep wrapper ID (`sweep_...`)."""
    return job_id.startswith("sweep_")


def runtime_entrypoint() -> Path:
    """Return absolute path to `framework/runtime.py`."""
    return _PACKAGE_ROOT / "framework" / "runtime.py"


def hc_subprocess_env() -> dict[str, str]:
    """Build a child-only environment pointing `compute` jobs at `sealed_jobs/`.

    Copies `os.environ` without mutating it or applying candidate flags so host
    processes writing to `campaigns/` and `sealed_jobs/` cannot be clobbered.
    """
    env = os.environ.copy()
    env["TPU_AGENT_SUITE_HOME"] = str(base_paths.get_tpu_agent_suite_home())
    env[compute_jobs.JOBS_DIR_ENV] = str(paths.get_sealed_jobs_root())
    return env


def _verify_manifest_entry(entry: Mapping[str, Any], label: str) -> Path:
    raw_path = entry.get("source_path")
    expected_sha = entry.get("sha256")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise constants.ValidationError(f"{label} missing source_path")
    if not isinstance(expected_sha, str) or not expected_sha.strip():
        raise constants.ValidationError(f"{label} missing sha256")
    src = Path(raw_path)
    if src.is_symlink() or not src.is_file():
        raise constants.ValidationError(
            f"{label} is missing or a symlink: {src}")
    actual_sha = utils.compute_digest(src)
    if actual_sha != expected_sha:
        raise constants.ValidationError(
            f"{label} digest mismatch at {src}: expected {expected_sha}, got {actual_sha}"
        )
    return src


def verify_host_sweep_script(campaign_id: int) -> Path:
    """Verify SHA-256 digests of host `serving_sweep.py` and its companions."""
    manifest_path = (paths.get_campaign_scripts_dir(campaign_id) /
                     campaign_ops.SEALED_MANIFEST_FILENAME)
    manifest = jsonio.load_json_or_empty(manifest_path)
    sweep_entry = manifest.get("e2e_sweep")
    if not isinstance(sweep_entry, Mapping):
        raise constants.ValidationError(
            f"sealed manifest {manifest_path} missing 'e2e_sweep' entry")
    sweep_src = _verify_manifest_entry(sweep_entry, "e2e_sweep")
    companions = sweep_entry.get("companions") or {}
    if not isinstance(companions, Mapping):
        raise constants.ValidationError(
            f"sealed manifest {manifest_path} has invalid 'e2e_sweep.companions'"
        )
    for rel, comp_entry in companions.items():
        if not isinstance(comp_entry, Mapping):
            raise constants.ValidationError(
                f"invalid companion manifest entry for {rel!r}")
        _verify_manifest_entry(comp_entry, f"e2e_sweep.companions[{rel!r}]")
    return sweep_src


def extract_arg_list(flags: Mapping[str, Any], key: str) -> list[str]:
    """Extract CLI argument tokens from `flags[key]` (string or list of strings)."""
    raw = flags.get(key)
    if isinstance(raw, str):
        return shlex.split(raw)
    if isinstance(raw, list):
        return [str(x) for x in raw]
    return []


def extract_serving_port(
    flags: Mapping[str, Any],
    base_server_args: str | None = None,
) -> int:
    """Resolve the HTTP `--port` from `base_server_args` + `flags['server_args']` (default `8000`)."""
    tokens = shlex.split(base_server_args) if base_server_args else []
    tokens.extend(extract_arg_list(flags, "server_args"))
    resolved = 8000
    for idx, tok in enumerate(tokens):
        cand = (tokens[idx +
                       1] if tok == "--port" and idx + 1 < len(tokens) else
                tok.split("=", 1)[1] if tok.startswith("--port=") else None)
        if cand is not None:
            try:
                port = int(cand.strip())
                if 1 <= port <= 65535:
                    resolved = port
            except ValueError:
                pass
    return resolved


def spawn_detached_sweep(
    *,
    sweep_dir: Path,
    spec: dict[str, Any],
) -> dict[str, Any]:
    """Write `wrapper_spec.json`, spawn detached runner, and write `wrapper_meta.json`."""
    sweep_dir.mkdir(parents=True, exist_ok=True)
    spec_path = sweep_dir / WRAPPER_SPEC_FILE
    jsonio.write_json(spec_path, spec)

    log_path = sweep_dir / WRAPPER_LOG_FILE
    with log_path.open("ab") as log_handle:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "framework.hc.sweep_runner",
                "--spec",
                str(spec_path),
            ],
            cwd=str(_PACKAGE_ROOT),
            env=hc_subprocess_env(),
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    meta = {
        "pid": proc.pid,
        "pid_start_token": compute_jobs.process_started(proc.pid),
        "started_at": compute_jobs.utc_now(),
        "sweep_job_id": spec["sweep_job_id"],
        "campaign_id": spec["campaign_id"],
        "run_id": spec["run_id"],
        "workspace": spec["workspace"],
        "mirror_dir": spec["mirror_dir"],
    }
    jsonio.write_json(sweep_dir / WRAPPER_META_FILE, meta)
    try:
        compute_lease.spawn_watcher(str(spec["run_id"]))
    except Exception as exc:  # noqa: BLE001 - best-effort watcher spawn
        print(
            f"hc: could not start lease watcher for run {spec['run_id']}: {exc}",
            file=sys.stderr,
        )
    return meta


def is_wrapper_alive(meta: Mapping[str, Any]) -> bool | None:
    """Return True if wrapper is alive, False if gone, None if OS check indeterminate."""
    pid = meta.get("pid")
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        info = compute_jobs.process_info(pid)
    except compute_jobs.ProcessUnknown:
        return None
    if info is None:
        return False
    expected_token = meta.get("pid_start_token")
    if expected_token and info[1] != expected_token:
        return False
    return True


def collect_inference_runtime_jobs(bench_dir: Path) -> dict[str, str | None]:
    """Map spawned server/client runtime job IDs to their recorded compute profile."""
    found: dict[str, str | None] = {}

    def _add(jid: Any, profile: Any = None) -> None:
        if isinstance(jid, str) and jid:
            prof_str = (str(profile).strip() if isinstance(profile, str)
                        and profile.strip() else None)
            if jid not in found or (found[jid] is None and prof_str):
                found[jid] = prof_str

    status_doc = jsonio.load_json_or_empty(bench_dir / "sweep_status.json")
    profile_by_label: dict[str, Any] = {}
    for srv in status_doc.get("servers") or []:
        if isinstance(srv, Mapping):
            if isinstance(srv.get("label"), str):
                profile_by_label[srv["label"]] = srv.get("profile")
            _add(srv.get("job_id"), srv.get("profile"))
    shapes = status_doc.get("shapes")
    if isinstance(shapes, Mapping):
        for sh in shapes.values():
            if isinstance(sh, Mapping):
                _add(sh.get("job_id"),
                     profile_by_label.get(str(sh.get("server") or "")))

    summary_doc = jsonio.load_json_or_empty(bench_dir / "serving_bench" /
                                            "summary.json")
    for srv in summary_doc.get("servers") or []:
        if isinstance(srv, Mapping):
            _add(srv.get("job_id"), srv.get("profile"))
    for sh in summary_doc.get("shards") or []:
        if isinstance(sh, Mapping):
            _add(sh.get("server_job_id"), sh.get("profile"))
            _add(sh.get("client_job_id"), sh.get("profile"))
    return found


def run_inference_cleanup(spec: Mapping[str, Any], bench_dir: Path) -> bool:
    """Run `serving_sweep.py cleanup` on `bench_dir`; return True if exit code == 0."""
    if not (bench_dir / "sweep_status.json").is_file():
        return True
    try:
        sweep_script = verify_host_sweep_script(int(spec["campaign_id"]))
    except (KeyError, TypeError, ValueError, constants.HcError):
        return False
    runtime_cmd = (
        f"{shlex.quote(sys.executable)} {shlex.quote(str(runtime_entrypoint()))}"
    )
    cmd = [
        sys.executable,
        str(sweep_script),
        "cleanup",
        "--runtime",
        runtime_cmd,
        "--run-id",
        str(spec["run_id"]),
        "--out-dir",
        str(bench_dir),
    ]
    if spec.get("package"):
        cmd.extend(["--package", str(spec["package"])])
    ws = str(spec.get("workspace") or "").strip()
    if ws:
        cmd.extend(["--workspace", ws])
    try:
        proc = subprocess.run(
            cmd,
            cwd=ws if (ws and Path(ws).is_dir()) else None,
            capture_output=True,
            env=hc_subprocess_env(),
            check=False,
            timeout=180,
        )
    except subprocess.TimeoutExpired:
        return False
    return proc.returncode == 0


def _owned_servers_terminal(bench_dir: Path) -> bool:
    """Return True when no owned, unreleased server in `sweep_status.json` is live."""
    servers = (jsonio.load_json_or_empty(
        bench_dir / "sweep_status.json").get("servers") or [])
    for srv in servers:
        if not isinstance(
                srv, Mapping) or not srv.get("owned") or srv.get("released"):
            continue
        jid = str(srv.get("job_id") or "").strip()
        if not jid:
            continue
        rec = compute_jobs.JobRecord.load(jid)
        if rec is not None and rec.status not in compute_jobs.TERMINAL_STATUSES:
            return False
    return True


def cancel_sweep_wrapper(sweep_dir: Path,
                         *,
                         preserve_done: bool = False) -> str:
    """Terminate a detached sweep wrapper and clean up its child jobs.

    Returns `'Cancelled'`, `'Unknown'`, or (when `preserve_done=True` and the
    sweep finished writing `wrapper_done.json` before cancellation) `'Done'`.
    """
    meta = jsonio.load_json_or_empty(sweep_dir / WRAPPER_META_FILE)
    spec = jsonio.load_json_or_empty(sweep_dir / WRAPPER_SPEC_FILE)
    alive = is_wrapper_alive(meta) if meta else False
    if alive is None:
        return "Unknown"
    # Fast path: avoid taking the cleanup lock for an already-exited finished sweep.
    if (preserve_done and not alive
            and (sweep_dir / WRAPPER_DONE_FILE).is_file()
            and not is_sweep_cancelled(sweep_dir)):
        return SWEEP_ALREADY_DONE

    if alive:
        pid = int(meta["pid"])
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(os.getpgid(pid), sig)
            except OSError:
                try:
                    os.kill(pid, sig)
                except OSError:
                    pass
            time.sleep(0.05)
            if is_wrapper_alive(meta) is False:
                break

    if (is_wrapper_alive(meta) if meta else False) is not False:
        return "Unknown"

    bench_dir = Path(spec.get("bench_dir") or (sweep_dir / "bench"))
    # Avoid letting `path_lock` create an empty directory for a missing sweep.
    if sweep_dir.is_dir():
        with utils.path_lock(sweep_dir / CLEANUP_LOCK_FILENAME):
            if (sweep_dir / WRAPPER_CANCELLED_FILE).is_file():
                return "Cancelled"
            if preserve_done and (sweep_dir / WRAPPER_DONE_FILE).is_file():
                return SWEEP_ALREADY_DONE
            cleaned = (run_inference_cleanup(spec, bench_dir)
                       and _owned_servers_terminal(bench_dir))
            if cleaned:
                jsonio.write_json(
                    sweep_dir / WRAPPER_CANCELLED_FILE,
                    {
                        "cancelled_at":
                        compute_jobs.utc_now(),
                        "sweep_job_id":
                        str(
                            meta.get("sweep_job_id")
                            or spec.get("sweep_job_id") or sweep_dir.name),
                    },
                )
    else:
        cleaned = (run_inference_cleanup(spec, bench_dir)
                   and _owned_servers_terminal(bench_dir))
    if not cleaned:
        return "Unknown"
    return "Cancelled"


def is_sweep_cancelled(sweep_dir: Path) -> bool:
    """Return True if `sweep_dir` has been marked cleanly cancelled by reaping."""
    return (sweep_dir / WRAPPER_CANCELLED_FILE).is_file()


def list_active_sweeps(
        run_id: str | None = None) -> list[tuple[str, str, Path]]:
    """Return `(run_id, sweep_job_id, sweep_dir)` for live or uncleaned sweeps."""
    root = paths.get_campaigns_root()
    if root.is_symlink() or not root.is_dir():
        return []
    found: list[tuple[str, str, Path]] = []
    for sweep_dir in sorted(root.glob("*/sweeps/sweep_*")):
        camp = sweep_dir.parent.parent
        if (any(p.is_symlink() or not p.is_dir()
                for p in (camp, sweep_dir.parent, sweep_dir))
                or not (camp.name.isascii() and camp.name.isdecimal())
                or not is_sweep_job_id(sweep_dir.name)
                or (sweep_dir / WRAPPER_DONE_FILE).is_file()
                or is_sweep_cancelled(sweep_dir)):
            continue
        meta = jsonio.load_json_or_empty(sweep_dir / WRAPPER_META_FILE)
        spec = jsonio.load_json_or_empty(sweep_dir / WRAPPER_SPEC_FILE)
        sweep_run_id = str(meta.get("run_id") or spec.get("run_id")
                           or "").strip()
        if not sweep_run_id or (run_id is not None and sweep_run_id != run_id):
            continue
        if (is_wrapper_alive(meta) if meta else False) is False:
            bench_dir = Path(spec.get("bench_dir") or (sweep_dir / "bench"))
            servers = (jsonio.load_json_or_empty(
                bench_dir / "sweep_status.json").get("servers") or [])
            if not any(
                    isinstance(s, Mapping) and s.get("owned")
                    and not s.get("released") for s in servers):
                continue
        sweep_id = str(
            meta.get("sweep_job_id") or spec.get("sweep_job_id")
            or sweep_dir.name)
        found.append((sweep_run_id, sweep_id, sweep_dir))
    return found


def reap_run_sweeps(run_id: str) -> tuple[list[str], dict[str, str]]:
    """Cancel every active detached sweep wrapper of `run_id`."""
    reaped: list[str] = []
    failed: dict[str, str] = {}
    for _, sweep_job_id, sweep_dir in list_active_sweeps(run_id=run_id):
        try:
            outcome = cancel_sweep_wrapper(sweep_dir)
        except Exception as exc:  # noqa: BLE001 - reported per sweep
            failed[sweep_job_id] = str(exc)
            continue
        if outcome == "Cancelled":
            reaped.append(sweep_job_id)
        else:
            failed[sweep_job_id] = (
                "could not terminate sweep wrapper or clean up child jobs")
    return reaped, failed


def _profile_hardware_key(spec: Mapping[str, Any]) -> str | None:
    """Resolve `tpu_slots` hardware key for `spec['compute_profile']`."""
    profile_name = str(spec.get("compute_profile") or "").strip()
    package = str(spec.get("package") or "").strip() or None
    if not profile_name or not package:
        return None
    try:
        env_data = compute_config.find_environment_data(
            Path(spec["workspace"]), package)
        profiles, _ = compute_config.normalize_environment_profiles(env_data)
    except utils.TpuAgentSuiteError:
        return None
    prof = profiles.get(profile_name) or {}
    backend = prof.get("backend")
    if not isinstance(backend, str):
        return None
    driver_cls = compute_config.get_registered_drivers().get(backend)
    if driver_cls is None or driver_cls.slot_mode != "pool":
        return None
    # Must match `tpu_slots.plan_slots`, which keys `parallel.json` slots by
    # the profile's image while `serving_sweep.py --server-image` overrides it.
    return driver_cls.resolve_hardware_key(prof.get("params") or {})


def _execute_inference_sweep(spec: dict[str, Any]) -> dict[str, Any]:
    bench_dir = Path(spec["bench_dir"])
    mirror_dir = Path(spec["mirror_dir"])
    mirror_dir.mkdir(parents=True, exist_ok=True)

    sweep_script = verify_host_sweep_script(int(spec["campaign_id"]))
    runtime_cmd = (
        f"{shlex.quote(sys.executable)} {shlex.quote(str(runtime_entrypoint()))}"
    )
    cmd = [
        sys.executable,
        str(sweep_script),
        "run",
        "--runtime",
        runtime_cmd,
        "--run-id",
        str(spec["run_id"]),
        "--name",
        str(spec["job_name"]),
        "--port",
        str(int(spec.get("port") or 8000)),
        "--recipe",
        str(spec["recipe_path"]),
        "--server-image",
        str(spec["image"]),
        "--out-dir",
        str(bench_dir),
        "--mirror-dir",
        str(mirror_dir),
    ]
    if spec.get("package"):
        cmd.extend(["--package", str(spec["package"])])
    hw_key = _profile_hardware_key(spec)
    if hw_key:
        cmd.extend(["--hardware", hw_key])
    for srv_in in spec.get("server_inputs") or []:
        cmd.extend(["--server-input", str(srv_in)])

    cmd.append("--")
    cmd.extend(spec.get("client_args") or [])

    proc = subprocess.run(
        cmd,
        cwd=str(spec["workspace"]),
        env=hc_subprocess_env(),
        check=False,
    )
    return {
        "exit_code": proc.returncode,
        "summary_path": str(bench_dir / "serving_bench" / "summary.json"),
        "runtime_job_ids": list(collect_inference_runtime_jobs(bench_dir)),
    }


def run_from_spec(spec_path: Path) -> int:
    """Entrypoint executed inside the detached sweep wrapper process."""
    spec = jsonio.load_json(spec_path)
    sweep_dir = spec_path.parent
    started = time.monotonic()
    try:
        outcome = _execute_inference_sweep(spec)
    except Exception as exc:  # noqa: BLE001
        done_doc = {
            "exit_code": 1,
            "error": f"{type(exc).__name__}: {exc}",
            "finished_at": compute_jobs.utc_now(),
            "elapsed_s": round(time.monotonic() - started, 3),
            "summary_path": "",
            "runtime_job_ids": [],
        }
        jsonio.write_json(sweep_dir / WRAPPER_DONE_FILE, done_doc)
        return 1

    done_doc = {
        "exit_code": int(outcome["exit_code"]),
        "finished_at": compute_jobs.utc_now(),
        "elapsed_s": round(time.monotonic() - started, 3),
        "summary_path": outcome["summary_path"],
        "runtime_job_ids": outcome["runtime_job_ids"],
    }
    jsonio.write_json(sweep_dir / WRAPPER_DONE_FILE, done_doc)
    return int(outcome["exit_code"])


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the internal `runtime.py hc` inference sweep runner."""
    parser = argparse.ArgumentParser(
        description="Internal runtime.py hc sweep wrapper")
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args(argv)
    return run_from_spec(args.spec)


if __name__ == "__main__":
    raise SystemExit(main())
