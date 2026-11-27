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
"""Framework-enforced TPU compute and wall-clock guardrails with SHA-256 run sealing."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
import pathlib
import uuid
from collections.abc import Callable, Iterator, Mapping
from typing import Any

from framework import jsonio, paths, utils
from framework.compute import lease as compute_lease
from framework.compute.drivers import errors as compute_errors
from framework.compute.drivers import jobs as compute_jobs

Path = pathlib.Path
TpuAgentSuiteError = utils.TpuAgentSuiteError

BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
ENV_PREFIX = "TPU_AGENT_SUITE_"
_CAP_SPECS: dict[str, dict[str, Any]] = {
    "max_tpu_jobs": {
        "name": "max_tpu_jobs",
        "type": "integer",
        "minimum": 0,
    },
    "max_wall_clock_seconds": {
        "name": "max_wall_clock_seconds",
        "type": "integer",
        "minimum": 1,
    },
}


@dataclasses.dataclass(frozen=True)
class GuardrailsConfig:
    """Normalized, immutable guardrail settings for a run."""

    max_tpu_jobs: int | None = None
    max_wall_clock_seconds: int | None = None

    def is_default(self) -> bool:
        """Return True when no guardrails are configured."""
        return self == GuardrailsConfig()

    def to_dict(self) -> dict[str, Any]:
        """Serialize active guardrails to a JSON-compatible dictionary."""
        return {
            k: val
            for k in _CAP_SPECS if (val := getattr(self, k)) is not None
        }


def _parse_cap(field: str, raw: Any) -> Any:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    return utils.parse_answer(_CAP_SPECS[field], raw)


def parse_guardrails_dict(data: Mapping[str, Any] | None) -> GuardrailsConfig:
    """Parse and validate a dictionary into a `GuardrailsConfig`."""
    return GuardrailsConfig(
        **{k: _parse_cap(k, data.get(k))
           for k in _CAP_SPECS}) if data else GuardrailsConfig()


def _validate_env_overrides(environ: Mapping[str, str] | None = None) -> None:
    """Fail closed if any `TPU_AGENT_SUITE_MAX_*` env var is malformed."""
    env_vars = os.environ if environ is None else environ
    overrides: dict[str, Any] = {}
    for f in dataclasses.fields(GuardrailsConfig):
        if (raw :=
                env_vars.get(f"{ENV_PREFIX}{f.name.upper()}")) and raw.strip():
            overrides[f.name] = raw
    if overrides:
        try:
            parse_guardrails_dict(overrides)
        except TpuAgentSuiteError as exc:
            raise compute_errors.ComputeConfigError(
                f"{BUDGET_EXCEEDED}: malformed guardrail env override: {exc}",
                error_code=BUDGET_EXCEEDED) from exc


def resolve_guardrails_config(
        package: str = "",
        workspace: Path | str | None = None,
        environ: Mapping[str, str] | None = None) -> GuardrailsConfig:
    """Resolve active guardrails from `environment.json` overlaid with env vars."""
    env_vars = os.environ if environ is None else environ
    merged: dict[str, Any] = {}
    if package:
        env_doc, _ = paths.resolve_environment(package, workspace)
        if isinstance(p := (env_doc.get("guardrails") or {}).get("params"),
                      dict):
            merged.update(p)
    for f in dataclasses.fields(GuardrailsConfig):
        if (raw :=
                env_vars.get(f"{ENV_PREFIX}{f.name.upper()}")) and raw.strip():
            merged[f.name] = raw
    return parse_guardrails_dict(merged)


def sealed_digest(run_id: str, sealed_at: str, payload: Mapping[str,
                                                                Any]) -> str:
    """Compute canonical SHA-256 digest over sealed guardrail state."""
    body = {"run_id": run_id, "sealed_at": sealed_at, "guardrails": payload}
    return utils.digest_text(
        json.dumps(body, sort_keys=True, separators=(",", ":")))


@contextlib.contextmanager
def _state_lock(run_id: str) -> Iterator[Path]:
    state_file = paths.get_run_guardrails_file(run_id)
    with utils.path_lock(state_file.with_name(f".{run_id}.lock")):
        yield state_file


def _new_state(run_id: str, sealed_at: str,
               payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "sealed_at": sealed_at,
        "guardrails": payload,
        "sha256": sealed_digest(run_id, sealed_at, payload),
        "compute_launches": [],
        "halted": None,
        "wall_clock_reaped": False,
    }


def _read_verified_state(run_id: str, state_file: Path) -> dict[str, Any]:
    doc = jsonio.load_json(state_file)
    payload = doc.get("guardrails") if isinstance(doc, dict) else None
    sealed_at = str(doc.get("sealed_at") or "") if isinstance(doc,
                                                              dict) else ""
    if (not isinstance(payload, dict) or doc.get("run_id") != run_id
            or doc.get("sha256") != sealed_digest(run_id, sealed_at, payload)):
        raise TpuAgentSuiteError(
            f"sealed guardrails integrity check failed for run {run_id}")
    for k, default in (("compute_launches", []), ("halted", None),
                       ("wall_clock_reaped", False)):
        doc.setdefault(k, default)
    return doc


def _open_state(run_id: str, state_file: Path) -> dict[str, Any]:
    if not state_file.is_file():
        raise TpuAgentSuiteError(f"sealed guardrails missing for run {run_id}")
    return _read_verified_state(run_id, state_file)


def seal_run_guardrails(run_id: str,
                        config: GuardrailsConfig,
                        *,
                        started_at: str | None = None) -> dict[str, Any]:
    """Write `config` into protected `campaigns/runs/<run_id>/guardrails.json`."""
    payload, stamped = config.to_dict(), started_at or utils.utc_now_iso()
    with _state_lock(run_id) as state_file:
        if state_file.is_file():
            return dict(_read_verified_state(run_id, state_file)["guardrails"])
        jsonio.write_json(state_file, _new_state(run_id, stamped, payload))
    return payload


def load_run_guardrails(run_id: str) -> GuardrailsConfig:
    """Load `run_id`'s sealed `GuardrailsConfig`, failing closed if missing or tampered."""
    state_file = paths.get_run_guardrails_file(run_id)
    return parse_guardrails_dict(_open_state(run_id, state_file)["guardrails"])


def _peek_state(run_id: str) -> dict[str, Any]:
    sf = paths.get_run_guardrails_file(run_id)
    return jsonio.load_json_or_empty(sf) if sf.is_file() else {}


def _update_state(run_id: str | None, mutator: Callable[[dict[str, Any]],
                                                        bool]) -> None:
    if not run_id:
        return
    with contextlib.suppress(TpuAgentSuiteError):
        utils.validate_run_id(run_id)
        with _state_lock(run_id) as state_file:
            doc = _open_state(run_id, state_file)
            if mutator(doc):
                jsonio.write_json(state_file, doc)


def format_guardrails_context(config: GuardrailsConfig) -> str:
    """Format a concise run-context line describing active non-default guardrails."""
    if config.is_default():
        return ""
    parts = ([f"max_tpu_jobs={config.max_tpu_jobs}"]
             if config.max_tpu_jobs is not None else [])
    if config.max_wall_clock_seconds is not None:
        parts.append(
            f"max_wall_clock_seconds={config.max_wall_clock_seconds}s")
    return "Active guardrails: " + ", ".join(parts)


def run_elapsed_seconds(run_id: str) -> float:
    """Return elapsed wall-clock seconds since `run_id` started."""
    started = str(_peek_state(run_id).get("sealed_at") or "")
    if not started and (rf :=
                        paths.get_run_root(run_id) / "run.json").is_file():
        started = str(jsonio.load_json_or_empty(rf).get("created_at") or "")
    return utils.elapsed_seconds_since(started)


def _remaining_wall_sec(run_id: str, config: GuardrailsConfig) -> float | None:
    return (None if config.max_wall_clock_seconds is None else
            float(config.max_wall_clock_seconds) - run_elapsed_seconds(run_id))


def count_run_tpu_jobs(run_id: str,
                       state: Mapping[str, Any] | None = None) -> int:
    """Count total synchronous (`run`) and asynchronous (`submit`) TPU launches."""
    launches = [
        e for e in ((_peek_state(run_id) if state is None else state
                     ).get("compute_launches") or []) if not e.get("cpu_only")
    ]
    linked = {str(e["job_id"]) for e in launches if e.get("job_id")}
    done_no_id = sum(1 for e in launches
                     if not e.get("job_id") and e.get("completed"))
    pending_entries = [
        e for e in launches if not e.get("job_id") and not e.get("completed")
    ]
    tpu_records: list[compute_jobs.JobRecord] = []
    with contextlib.suppress(Exception):
        tpu_records = [
            r for r in compute_jobs.list_jobs(run_id=run_id)
            if r.job_id and not (r.extra or {}).get("cpu_only")
        ]
    records = {r.job_id for r in tpu_records}
    unlinked_records = [r for r in tpu_records if r.job_id not in linked]
    matched_pending = 0
    if pending_entries and unlinked_records:
        # Only deduplicate a pending reservation against an unlinked record
        # created at or after that reservation's `launched_at` so an older
        # orphaned record cannot cancel out a later in-flight launch.
        def _ts(raw: Any) -> float | None:
            dt = utils.parse_iso_utc(raw)
            return None if dt is None else dt.timestamp()

        avail = sorted((_ts(r.start_time) for r in unlinked_records),
                       key=lambda t: float("-inf") if t is None else t)
        for entry in sorted(
                pending_entries,
                key=lambda e:
            (float("-inf") if (t := _ts(e.get("launched_at"))) is None else t),
        ):
            launched_at = _ts(entry.get("launched_at"))
            for idx, rec_time in enumerate(avail):
                if (rec_time is None or launched_at is None
                        or rec_time >= launched_at):
                    avail.pop(idx)
                    matched_pending += 1
                    break
    return (len(linked | records) + done_no_id +
            max(0,
                len(pending_entries) - matched_pending))


def _reap_run_jobs_best_effort(run_id: str,
                               package: str = "",
                               workspace: Path | None = None) -> bool:
    from framework import compute

    try:
        _, failed = compute_jobs.reap_jobs(
            run_id,
            lambda jid: compute.resolve_driver(workspace=workspace,
                                               package=package or None,
                                               run_id=run_id,
                                               job_id=jid),
            include_serving=True)
    except Exception:  # noqa: BLE001 - retry on next wall-clock check
        return False
    return not failed


def _check_and_record_global_halt(
        run_id: str,
        config: GuardrailsConfig,
        *,
        package: str = "",
        workspace: Path | None = None) -> dict[str, Any] | None:
    if config.max_wall_clock_seconds is None:
        h = _peek_state(run_id).get("halted")
        return h if isinstance(h, dict) else None
    elapsed = run_elapsed_seconds(run_id)
    expired = elapsed >= config.max_wall_clock_seconds
    need_reap = False
    with _state_lock(run_id) as state_file:
        doc = _open_state(run_id, state_file)
        changed = False
        if expired and not doc.get("wall_clock_reaped"):
            need_reap = True
        halt_rec = doc.get("halted") if isinstance(doc.get("halted"),
                                                   dict) else None
        if halt_rec is None and expired:
            halt_rec = doc["halted"] = {
                "code":
                BUDGET_EXCEEDED,
                "metric":
                "wall_clock_seconds",
                "limit":
                config.max_wall_clock_seconds,
                "observed":
                round(elapsed, 2),
                "triggered_at":
                utils.utc_now_iso(),
                "reason":
                (f"{BUDGET_EXCEEDED}: wall-clock cap reached "
                 f"({round(elapsed, 1)}s >= {config.max_wall_clock_seconds}s). "
                 "Active TPU jobs have been reaped. Report the best verified "
                 "results so far to the user."),
            }
            changed = True
        if changed:
            jsonio.write_json(state_file, doc)
    if need_reap and _reap_run_jobs_best_effort(
            run_id, package=package, workspace=workspace):
        _update_state(
            run_id, lambda d:
            (d.__setitem__("wall_clock_reaped", True) or True))
    return halt_rec


def _load_and_check_compute(run_id: str,
                            package: str = "",
                            workspace: Path | None = None
                            ) -> tuple[GuardrailsConfig, float | None]:
    _validate_env_overrides()
    try:
        config = load_run_guardrails(run_id)
    except TpuAgentSuiteError as exc:
        raise compute_errors.ComputeConfigError(
            str(exc), error_code=BUDGET_EXCEEDED) from exc
    if halt := _check_and_record_global_halt(run_id,
                                             config,
                                             package=package,
                                             workspace=workspace):
        raise compute_errors.ComputeConfigError(halt["reason"],
                                                error_code=BUDGET_EXCEEDED)
    return config, _remaining_wall_sec(run_id, config)


def enforce_compute_launch(
        run_id: str | None,
        *,
        kind: str,
        target: str,
        timeout: int | None = None,
        cpu_only: bool = False,
        package: str = "",
        workspace: Path | None = None) -> tuple[int | None, str]:
    """Gate and atomically reserve a `compute run` / `compute submit` slot."""
    _validate_env_overrides()
    if not run_id:
        return timeout, ""
    config, rem = _load_and_check_compute(run_id, package, workspace)
    clamped = None if rem is None else max(1, math.ceil(rem))
    eff = (timeout if clamped is None else
           (clamped if timeout is None else min(timeout, clamped)))
    if cpu_only:
        return eff, ""
    res_id = f"res-{uuid.uuid4().hex[:12]}"
    with _state_lock(run_id) as state_file:
        doc = _open_state(run_id, state_file)
        used = count_run_tpu_jobs(run_id, doc)
        if config.max_tpu_jobs is not None and used >= config.max_tpu_jobs:
            raise compute_errors.ComputeConfigError(
                f"{BUDGET_EXCEEDED}: TPU job-launch limit reached "
                f"({used}/{config.max_tpu_jobs} jobs launched in run {run_id}).",
                error_code=BUDGET_EXCEEDED)
        doc["compute_launches"].append({
            "id": res_id,
            "kind": kind,
            "target": str(target),
            "launched_at": utils.utc_now_iso(),
        })
        jsonio.write_json(state_file, doc)
    return eff, res_id


def finish_compute_launch(run_id: str | None,
                          reservation_id: str,
                          *,
                          job_id: Any = None,
                          failed: bool = False,
                          cpu_only: bool = False) -> None:
    """Finalize a launch reservation by linking `job_id` or dropping failed/CPU-only ones."""
    if not run_id or not reservation_id:
        return
    jid = job_id.strip() if isinstance(job_id, str) else ""

    def _mutate(doc: dict[str, Any]) -> bool:
        launches = doc["compute_launches"]
        for idx, entry in enumerate(launches):
            if entry.get("id") != reservation_id:
                continue
            if cpu_only or (failed and not jid):
                launches.pop(idx)
            else:
                entry["completed"] = True
                if jid:
                    entry["job_id"] = jid
            return True
        return False

    _update_state(run_id, _mutate)


def check_wait_wall_clock(run_id: str | None,
                          *,
                          requested_timeout: float | None,
                          default_timeout: float,
                          package: str = "",
                          workspace: Path | None = None) -> tuple[float, bool]:
    """Clamp `compute job wait` timeout to remaining wall-clock budget."""
    base = default_timeout if requested_timeout is None else float(
        requested_timeout)
    if not run_id:
        return base, False
    _, rem = _load_and_check_compute(run_id, package, workspace)
    return (rem, True) if (rem is not None and rem < base) else (base, False)


def expire_wall_clock_after_wait(
        run_id: str | None,
        *,
        package: str = "",
        workspace: Path | None = None) -> dict[str, Any] | None:
    """Record wall-clock expiry after a wall-clamped run or wait and reap."""
    if not run_id:
        return None
    try:
        config = load_run_guardrails(run_id)
    except TpuAgentSuiteError:
        return None
    if _remaining_wall_sec(run_id, config) is None:
        return None
    return _check_and_record_global_halt(run_id,
                                         config,
                                         package=package,
                                         workspace=workspace)


def guardrails_status(run_id: str,
                      *,
                      package: str = "",
                      workspace: Path | None = None) -> dict[str, Any]:
    """Return a structured snapshot of `run_id`'s guardrails and live usage."""
    utils.validate_run_id(run_id)
    config = load_run_guardrails(run_id)
    halt = _check_and_record_global_halt(run_id,
                                         config,
                                         package=package,
                                         workspace=workspace)
    doc, rem = _peek_state(run_id), _remaining_wall_sec(run_id, config)
    return {
        "run_id": run_id,
        "guardrails": config.to_dict(),
        "usage": {
            "tpu_jobs_launched":
            count_run_tpu_jobs(run_id, doc),
            "elapsed_wall_clock_seconds":
            round(run_elapsed_seconds(run_id), 2),
            "remaining_wall_clock_seconds":
            round(max(0.0, rem), 2) if rem is not None else None,
        },
        "halted": halt or doc.get("halted"),
    }


def register_guardrails_parser(
        subparsers: argparse._SubParsersAction[argparse.ArgumentParser]
) -> None:
    """Register `runtime.py guardrails` CLI subcommands."""
    common = argparse.ArgumentParser(add_help=False)
    for flag, kw in (("--run-id", {}), ("--workspace", {
            "type": Path
    }), ("--package", {}), ("--json", {
            "action": "store_true"
    })):
        common.add_argument(flag, default=argparse.SUPPRESS, **kw)
    p_guard = subparsers.add_parser(
        "guardrails",
        parents=[common],
        help="Inspect sealed compute and wall-clock guardrails")
    sub = p_guard.add_subparsers(dest="guardrails_action", required=True)
    sub.add_parser("status",
                   parents=[common],
                   help="Print active guardrails and usage")


def dispatch_guardrails_command(args: argparse.Namespace) -> int:
    """Execute `runtime.py guardrails ...` CLI commands."""
    explicit_ws = getattr(args, "workspace", None)
    leased = (None if getattr(args, "run_id", None) else
              compute_lease.session_run())
    ws = explicit_ws or (leased[1] if leased else Path.cwd())
    run_id = (getattr(args, "run_id", None) or (leased[0] if leased else None)
              or paths.get_active_run_id(ws))
    if not run_id:
        raise TpuAgentSuiteError("no active run found; pass --run-id <run_id>")
    report = guardrails_status(run_id,
                               package=getattr(args, "package", "") or "",
                               workspace=ws)
    print(
        json.dumps(report) if getattr(args, "json", False) else jsonio.
        format_json(report))
    return 0
