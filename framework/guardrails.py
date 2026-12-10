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
"""Framework-enforced token, compute, wall-clock, iteration, and scope guardrails."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
import pathlib
import re
import shlex
import uuid
from collections.abc import Callable, Iterator, Mapping
from typing import Any

from framework import (harnesses, jsonio, paths, scope_fencing, token_usage,
                       utils)
from framework.compute import lease as compute_lease
from framework.compute.drivers import errors as compute_errors
from framework.compute.drivers import jobs as compute_jobs

Path = pathlib.Path
TpuAgentSuiteError = utils.TpuAgentSuiteError

BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
SCOPE_VIOLATION = scope_fencing.SCOPE_VIOLATION
VALID_SCOPES = scope_fencing.VALID_SCOPES
DEFAULT_SCOPE = scope_fencing.DEFAULT_SCOPE
SCOPE_BLOCKED_AGENTS = scope_fencing.SCOPE_BLOCKED_AGENTS
CODE_EXTENSIONS = scope_fencing.CODE_EXTENSIONS
LOW_LEVEL_KERNEL_EXTENSIONS = scope_fencing.LOW_LEVEL_KERNEL_EXTENSIONS
validate_glob_pattern = scope_fencing.validate_glob_pattern
check_path_fence = scope_fencing.check_path_fence
check_delegate_scope = scope_fencing.check_delegate_scope
extract_mutation_paths = scope_fencing.extract_mutation_paths
_resolve_candidate = scope_fencing._resolve_candidate
_is_run_artifact_path = scope_fencing._is_run_artifact_path
_write_edit_spec = scope_fencing._write_edit_spec
ENV_PREFIX = "TPU_AGENT_SUITE_"
ENV_MODEL_PRICING_JSON = token_usage.ENV_MODEL_PRICING_JSON
model_rates_per_1m = token_usage.model_rates_per_1m
measure_run_tokens = token_usage.measure_run_tokens
trajectory_resolvers = token_usage.trajectory_resolvers
_num = token_usage._num

_CAP_SPECS: dict[str, dict[str, Any]] = {
    "max_tokens": {
        "name": "max_tokens",
        "type": "integer",
        "minimum": 1,
    },
    "max_cost_usd": {
        "name": "max_cost_usd",
        "type": "number",
        "minimum": 0.0001,
    },
    "max_iterations": {
        "name": "max_iterations",
        "type": "integer",
        "minimum": 1,
    },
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
_SCOPE_SPEC = {
    "name": "optimization_scope",
    "type": "string",
    "choices": list(VALID_SCOPES)
}

# Default optimization-arm specialist names counted toward `max_iterations`
# (can be moved to package build metadata once a second package needs custom names).
OPTIMIZATION_ARM_AGENTS = frozenset(
    {"tpu-pallas", "tpu-kernel-development", "tpu-code-arm"})
# `hc <domain> search` domains allowed post-halt by `is_readonly_runtime_command`.
_HC_READONLY_SEARCH_DOMAINS = frozenset(
    {"hypothesis", "candidate", "review", "measurement", "decision", "job"})
_READONLY_VERBS = {
    "guardrails": ("status", ),
    "trajectory": ("export", ),
}
_READONLY_POST_HALT_TOOLS = frozenset(
    {"read", "search", "ask", "web_search", "web_fetch"})
_RUNTIME_VALUE_FLAGS = frozenset(
    {"--package", "--workspace", "--run-id", "--profile"})
_PYTHON_BIN_RE = re.compile(r"^python(?:3(?:\.\d+)?)?$")


@dataclasses.dataclass(frozen=True)
class GuardrailsConfig:
    """Normalized, immutable guardrail settings for a run."""

    max_tokens: int | None = None
    max_cost_usd: float | None = None
    max_iterations: int | None = None
    max_tpu_jobs: int | None = None
    max_wall_clock_seconds: int | None = None
    optimization_scope: str = DEFAULT_SCOPE
    allowed_paths: tuple[str, ...] = ()
    denied_paths: tuple[str, ...] = ()
    require_protected_recipe: bool = False

    def is_default(self) -> bool:
        """Return True when no caps, non-default scope, or path globs are set."""
        return self == GuardrailsConfig()

    def has_scope_or_path_fence(self) -> bool:
        """Return True when optimization-scope or path-glob fencing is active."""
        return bool(self.optimization_scope != DEFAULT_SCOPE
                    or self.allowed_paths or self.denied_paths)

    def to_dict(self) -> dict[str, Any]:
        """Serialize active guardrails to a JSON-compatible dictionary."""
        out: dict[str, Any] = {}
        if self.optimization_scope != DEFAULT_SCOPE:
            out["optimization_scope"] = self.optimization_scope
        for k in _CAP_SPECS:
            if (val := getattr(self, k)) is not None:
                out[k] = val
        for k in ("allowed_paths", "denied_paths"):
            if vals := getattr(self, k):
                out[k] = list(vals)
        if self.require_protected_recipe:
            out["require_protected_recipe"] = True
        return out


def _parse_cap(field: str, raw: Any) -> Any:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    return utils.parse_answer(_CAP_SPECS[field], raw)


def _parse_globs(field: str, raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    items = utils.parse_answer({"name": field, "type": "array"}, raw)
    return tuple(validate_glob_pattern(item, field) for item in items)


def _parse_bool(name: str, raw: Any) -> bool:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return False
    val = {
        "1": "true",
        "0": "false"
    }.get(raw.strip(), raw) if isinstance(raw, str) else raw
    return bool(utils.parse_answer({"name": name, "type": "boolean"}, val))


def parse_guardrails_dict(data: Mapping[str, Any] | None) -> GuardrailsConfig:
    """Parse and validate a dictionary into a `GuardrailsConfig`."""
    if not data:
        return GuardrailsConfig()
    rs = data.get("optimization_scope")
    scope = (DEFAULT_SCOPE if rs is None or
             (isinstance(rs, str) and not rs.strip()) else utils.parse_answer(
                 _SCOPE_SPEC,
                 rs.strip() if isinstance(rs, str) else rs))
    return GuardrailsConfig(
        **{k: _parse_cap(k, data.get(k))
           for k in _CAP_SPECS},
        optimization_scope=scope,
        allowed_paths=_parse_globs("allowed_paths", data.get("allowed_paths")),
        denied_paths=_parse_globs("denied_paths", data.get("denied_paths")),
        require_protected_recipe=_parse_bool(
            "require_protected_recipe", data.get("require_protected_recipe")),
    )


def _env_overrides(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    env_vars = os.environ if environ is None else environ
    return {
        f.name: raw
        for f in dataclasses.fields(GuardrailsConfig) if
        (raw := env_vars.get(f"{ENV_PREFIX}{f.name.upper()}")) and raw.strip()
    }


def _validate_env_overrides(environ: Mapping[str, str] | None = None) -> None:
    """Fail closed if any `TPU_AGENT_SUITE_MAX_*` env var is malformed."""
    if overrides := _env_overrides(environ):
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
    merged: dict[str, Any] = {}
    if package:
        env_doc, _ = paths.resolve_environment(package, workspace)
        if isinstance(p := (env_doc.get("guardrails") or {}).get("params"),
                      dict):
            merged.update(p)
    merged.update(_env_overrides(environ))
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


def _default_state_fields() -> dict[str, Any]:
    return {
        "activated_at": None,
        "compute_launches": [],
        "iterations": [],
        "sessions": {},
        "transcripts": {},
        "session_cuts": {},
        "halted": None,
        "wall_clock_reaped": False,
    }


def _open_state(run_id: str, state_file: Path) -> dict[str, Any]:
    if not state_file.is_file():
        raise TpuAgentSuiteError(f"sealed guardrails missing for run {run_id}")
    doc = jsonio.load_json(state_file)
    payload = doc.get("guardrails") if isinstance(doc, dict) else None
    sealed_at = str(doc.get("sealed_at") or "") if isinstance(doc,
                                                              dict) else ""
    if (not isinstance(payload, dict) or doc.get("run_id") != run_id
            or doc.get("sha256") != sealed_digest(run_id, sealed_at, payload)):
        raise TpuAgentSuiteError(
            f"sealed guardrails integrity check failed for run {run_id}")
    for k, default in _default_state_fields().items():
        doc.setdefault(k, default)
    return doc


def seal_run_guardrails(run_id: str,
                        config: GuardrailsConfig,
                        *,
                        started_at: str | None = None) -> dict[str, Any]:
    """Write `config` into protected `campaigns/runs/<run_id>/guardrails.json`."""
    payload, stamped = config.to_dict(), started_at or utils.utc_now_iso()
    with _state_lock(run_id) as state_file:
        if state_file.is_file():
            return dict(_open_state(run_id, state_file)["guardrails"])
        doc = {
            "run_id":
            run_id,
            "sealed_at":
            stamped,
            "guardrails":
            payload,
            "sha256":
            sealed_digest(run_id, stamped, payload),
            **_default_state_fields(),
            "activated_at":
            stamped if _env_overrides() else None,
        }
        jsonio.write_json(state_file, doc)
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
    parts = ([f"scope={config.optimization_scope}"]
             if config.optimization_scope != DEFAULT_SCOPE else [])
    parts.extend(f"{k}={val}"
                 for k in ("max_tokens", "max_iterations", "max_tpu_jobs")
                 if (val := getattr(config, k)) is not None)
    if config.max_cost_usd is not None:
        parts.append(f"max_cost_usd=${config.max_cost_usd:g}")
    if config.max_wall_clock_seconds is not None:
        parts.append(
            f"max_wall_clock_seconds={config.max_wall_clock_seconds}s")
    parts.extend(f"{k}={list(vals)}" for k in ("allowed_paths", "denied_paths")
                 if (vals := getattr(config, k)))
    return "Active guardrails: " + ", ".join(parts)


def extract_event_transcript_path(
        event_payload: Mapping[str, Any] | None) -> str:
    """Extract a session or subagent transcript path from a normalized hook event."""
    if not event_payload:
        return ""
    keys = ([
        "args.transcript_path", "raw_input.agent_transcript_path",
        "args.agent_transcript_path", "raw_input.transcriptPath"
    ] if str(event_payload.get("event") or "") == "SubagentStop" else [
        "args.transcript_path", "raw_input.transcript_path",
        "raw_input.transcriptPath"
    ])
    val = utils.extract_first_field(dict(event_payload), keys)
    return str(val) if val else ""


def _activate_run(run_id: str) -> None:
    if (_peek_state(run_id)).get("activated_at"):
        return
    _update_state(
        run_id, lambda doc: False if doc.get("activated_at") else
        (doc.__setitem__("activated_at", utils.utc_now_iso()) or True))


def _record_state_entry(run_id: str, bucket: str, key: str,
                        entry: dict[str, Any], *, overwrite: bool) -> None:
    existing = (_peek_state(run_id).get(bucket) or {}).get(key)
    if existing == entry or (not overwrite and existing is not None):
        return

    def _mutate(doc: dict[str, Any]) -> bool:
        cur = doc[bucket].get(key)
        if cur == entry or (not overwrite and cur is not None):
            return False
        doc[bucket][key] = entry
        return True

    _update_state(run_id, _mutate)


def record_run_session(run_id: str,
                       session_id: str,
                       *,
                       package: str = "",
                       harness: str = "",
                       transcript_path: str = "") -> None:
    """Cache session metadata in `run_id`'s state to avoid scanning `sessions/`."""
    if not run_id or not session_id:
        return
    _record_state_entry(
        run_id,
        "sessions",
        session_id,
        {
            "session_id": session_id,
            "package": package,
            "harness": harness,
            "transcript_path": transcript_path,
        },
        overwrite=True,
    )


def record_session_transcript(run_id: str,
                              actor_id: str,
                              transcript_path: str,
                              harness: str = "") -> None:
    """Record a discovered session or subagent transcript path in `run_id`'s state."""
    if not transcript_path or "\x00" in transcript_path:
        return
    if not (key := os.path.expanduser(transcript_path.strip())):
        return
    _record_state_entry(
        run_id,
        "transcripts",
        key,
        {
            "path": key,
            "actor": actor_id.strip(),
            "harness": harness
        },
        overwrite=False,
    )


def run_elapsed_seconds(run_id: str) -> float:
    """Return elapsed wall-clock seconds since `run_id` activated or started."""
    state = _peek_state(run_id)
    started = str(state.get("activated_at") or state.get("sealed_at") or "")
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
            and not (r.extra or {}).get("preempted_retry")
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
    workspace: Path | None = None,
    precomputed_usage: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    if (config.max_wall_clock_seconds is None and config.max_tokens is None
            and config.max_cost_usd is None):
        h = _peek_state(run_id).get("halted")
        return h if isinstance(h, dict) else None
    elapsed = run_elapsed_seconds(run_id)
    wall_expired = (config.max_wall_clock_seconds is not None
                    and elapsed >= config.max_wall_clock_seconds)
    usage = (precomputed_usage if precomputed_usage is not None else
             (measure_run_tokens(run_id) if
              (config.max_tokens is not None
               or config.max_cost_usd is not None) else {
                   "total_tokens": 0,
                   "estimated_cost_usd": 0.0
               }))
    tot_tok, cost = int(usage["total_tokens"]), float(
        usage["estimated_cost_usd"])
    unknown_models = list(usage.get("unknown_models") or [])
    checks = (
        ("wall_clock_seconds", config.max_wall_clock_seconds,
         round(elapsed, 2), elapsed,
         (f"wall-clock cap reached ({round(elapsed, 1)}s >= "
          f"{config.max_wall_clock_seconds}s). Active TPU jobs have been reaped."
          )),
        ("tokens", config.max_tokens, tot_tok, tot_tok,
         f"token budget reached ({tot_tok:,} >= {config.max_tokens or 0:,} tokens)."
         ),
        ("cost_usd", config.max_cost_usd, round(cost, 4), cost,
         f"dollar budget reached (${cost:.4f} >= ${config.max_cost_usd or 0:.4f})."
         ),
    )
    hit = next(((m, lim, obs, msg) for m, lim, obs, raw, msg in checks
                if lim is not None and raw >= lim), None)
    if hit is None and config.max_cost_usd is not None and unknown_models:
        hit = (
            "cost_usd",
            config.max_cost_usd,
            round(cost, 4),
            (f"unknown pricing for model(s) {', '.join(unknown_models)}; "
             f"set {ENV_MODEL_PRICING_JSON} or use max_tokens."),
        )
    need_reap = False
    with _state_lock(run_id) as state_file:
        doc = _open_state(run_id, state_file)
        changed = False
        if wall_expired and not doc.get("wall_clock_reaped"):
            need_reap = True
        halt_rec = doc.get("halted") if isinstance(doc.get("halted"),
                                                   dict) else None
        if halt_rec is None and hit is not None:
            metric, limit, obs, msg = hit
            halt_rec = doc["halted"] = {
                "code":
                BUDGET_EXCEEDED,
                "metric":
                metric,
                "limit":
                limit,
                "observed":
                obs,
                "triggered_at":
                utils.utc_now_iso(),
                "reason": (f"{BUDGET_EXCEEDED}: {msg} Do not launch new jobs, "
                           "subagents, or workspace edits; report the best "
                           "verified results so far to the user."),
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


def _load_and_check_compute(
        run_id: str,
        package: str = "",
        workspace: Path | None = None,
        wall_only: bool = False) -> tuple[GuardrailsConfig, float | None]:
    _validate_env_overrides()
    try:
        config = load_run_guardrails(run_id)
    except TpuAgentSuiteError as exc:
        raise compute_errors.ComputeConfigError(
            str(exc), error_code=BUDGET_EXCEEDED) from exc
    if wall_only and config.max_wall_clock_seconds is None:
        return config, None
    halt = _check_and_record_global_halt(
        run_id,
        config,
        package=package,
        workspace=workspace,
        precomputed_usage=({
            "total_tokens": 0,
            "estimated_cost_usd": 0.0
        } if wall_only else None))
    rem = _remaining_wall_sec(run_id, config)
    if wall_only:
        if rem is not None and rem <= 0:
            msg = (halt["reason"]
                   if halt and halt.get("metric") == "wall_clock_seconds" else
                   f"{BUDGET_EXCEEDED}: wall-clock cap reached "
                   f"({config.max_wall_clock_seconds}s). Active TPU jobs have "
                   "been reaped.")
            raise compute_errors.ComputeConfigError(msg,
                                                    error_code=BUDGET_EXCEEDED)
        return config, rem
    if halt is not None:
        raise compute_errors.ComputeConfigError(halt["reason"],
                                                error_code=BUDGET_EXCEEDED)
    return config, rem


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
    _activate_run(run_id)
    config, rem = _load_and_check_compute(run_id, package, workspace)
    if (kind == "submit" and config.require_protected_recipe
            and not paths.is_protected_script_path(target)):
        raise compute_errors.ComputeConfigError(
            f"--recipe {target!r} is outside protected package/campaign "
            "scripts/ directories (enforced by run guardrails).",
            error_code="RECIPE_INTEGRITY_ERROR",
        )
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
                          cpu_only: bool = False,
                          script_sha256: str = "",
                          script_protected: bool | None = None) -> None:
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
                if script_sha256:
                    entry["script_sha256"] = script_sha256
                if script_protected is not None:
                    entry["script_protected"] = script_protected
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
    _, rem = _load_and_check_compute(run_id,
                                     package,
                                     workspace,
                                     wall_only=True)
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


def _strip_runtime_flags(tokens: list[str]) -> list[str]:
    out, it = [], iter(tokens)
    for tok in it:
        if tok == "--":
            out.extend(it)
            break
        if tok in _RUNTIME_VALUE_FLAGS:
            next(it, None)
        elif tok != "--json" and not any(
                tok.startswith(f"{f}=") for f in _RUNTIME_VALUE_FLAGS):
            out.append(tok)
    return out


def is_readonly_runtime_command(command: str,
                                *,
                                workspace: Path | None = None,
                                package: str = "") -> bool:
    """Return True if `command` invokes this runtime's read-only/cleanup verbs."""
    tokens = utils.tokenize_simple_shell_command(command)
    if (not tokens or len(tokens) < 3
            or not _PYTHON_BIN_RE.match(os.path.basename(tokens[0]))):
        return False
    try:
        cand_rt = _resolve_candidate(tokens[1], workspace or Path.cwd())
    except (OSError, ValueError, RuntimeError):
        return False
    allowed = {(Path(__file__).resolve().parent / "runtime.py").resolve()}
    if package:
        with contextlib.suppress(TpuAgentSuiteError, OSError):
            allowed.add((paths.get_installed_package_root(package) /
                         "framework" / "runtime.py").resolve())
    if cand_rt not in allowed:
        return False
    stripped = _strip_runtime_flags(tokens[2:])
    if not stripped:
        return False
    sub, pos = stripped[0], stripped[1:]
    if sub in _READONLY_VERBS:
        return bool(pos) and pos[0] in _READONLY_VERBS[sub]
    if sub == "config":
        return not pos or pos[0] == "show"
    if sub == "hc":
        return bool(pos) and (
            pos[0] == "status" or
            (len(pos) >= 2 and pos[0] == "campaign"
             and pos[1] in ("close", "block", "get-protocol")) or
            (len(pos) >= 2 and pos[0] in _HC_READONLY_SEARCH_DOMAINS
             and pos[1] == "search") or (len(pos) >= 2 and pos[0] == "job"
                                         and pos[1] in ("logs", "artifacts")))
    return (sub == "compute" and len(pos) >= 2 and pos[0] == "job" and pos[1]
            in ("status", "logs", "artifacts", "list", "cancel", "reap"))


def _subagent_field(raw_input: Any,
                    harness: str,
                    *,
                    include_type: bool = False) -> str:
    if not isinstance(raw_input, dict):
        return ""
    idle = harnesses.subagent_idle_mapping(harness) if harness else None
    keys = [*(idle.get("agent_id", []) if idle else ()), "agent_id"]
    if include_type:
        keys.extend(
            [*(idle.get("agent_type", []) if idle else ()), "agent_type"])
    return str(utils.extract_first_field(raw_input, keys) or "")


def _is_subagent_event(event_payload: Mapping[str, Any], harness: str,
                       session_id: str, run_id: str) -> bool:
    from framework import run_state

    if _subagent_field(event_payload.get("raw_input"), harness):
        return True
    if not session_id:
        return False
    if run_state.parent_session_id(session_id) is not None:
        return True
    s_rid = jsonio.load_json_or_empty(
        run_state.get_session_file(session_id)).get("run_id")
    return bool(s_rid and s_rid != run_id)


def _extract_tool_call_id(payload: Mapping[str, Any]) -> str:
    raw = payload.get("raw_input")
    tc = raw.get("toolCall") if isinstance(raw, dict) else None
    return str(
        payload.get("tool_use_id") or (utils.extract_first_field(
            raw, ["tool_use_id", "call_id", "toolCallId", "id"]) if isinstance(
                raw, dict) else "")
        or (tc.get("id") if isinstance(tc, dict) else "") or "")


def _reserve_arm_iteration(run_id: str, config: GuardrailsConfig, bare: str,
                           call_id: str) -> str | None:
    """Atomically check `max_iterations` and reserve an optimization-arm slot."""
    with _state_lock(run_id) as state_file:
        doc = _open_state(run_id, state_file)
        used = len(doc["iterations"])
        if config.max_iterations is not None and used >= config.max_iterations:
            return (f"{BUDGET_EXCEEDED}: max optimization iterations reached "
                    f"({used}/{config.max_iterations}). Verify or report the "
                    "best result so far.")
        doc["iterations"].append({
            "index": used + 1,
            "kind": "delegate",
            "target": bare,
            "started_at": utils.utc_now_iso(),
            **({
                "call_id": call_id
            } if call_id else {}),
        })
        jsonio.write_json(state_file, doc)
    return None


def _finish_arm_iteration(run_id: str, bare: str, call_id: str, *,
                          failed: bool) -> None:
    """Finalize reserved iteration slot(s) on `PostToolUse`, releasing failed ones."""

    def _mutate(doc: dict[str, Any]) -> bool:
        iters = doc["iterations"]
        if call_id:
            matched = [
                i for i, e in enumerate(iters) if e.get("call_id") == call_id
            ]
            if not matched:
                return False
            for idx in reversed(matched):
                iters.pop(idx) if failed else iters[idx].__setitem__(
                    "completed", True)
            return True
        for idx in range(len(iters) - 1, -1, -1):
            e = iters[idx]
            if e.get("target") == bare and not e.get("completed"):
                iters.pop(idx) if failed else e.__setitem__("completed", True)
                return True
        return False

    _update_state(run_id, _mutate)


def _allow_post_halt(tool: str, args: Mapping[str, Any], raw_input: Any,
                     harness: str, workspace: Path, package: str,
                     run_id: str) -> bool:
    from framework.hooks import events

    if tool in _READONLY_POST_HALT_TOOLS or (
            harness and events._match_handback(raw_input, harness)):
        return True
    if tool in _write_edit_spec()[0]:
        raw_muts = extract_mutation_paths(tool, args)
        with contextlib.suppress(OSError, ValueError, RuntimeError):
            return bool(raw_muts) and all(
                _is_run_artifact_path(_resolve_candidate(mp, workspace),
                                      run_id) for mp in raw_muts)
        return False
    if tool == "shell":
        return is_readonly_runtime_command(str(args.get("command") or ""),
                                           workspace=workspace,
                                           package=package)
    return False


def _ensure_run_activated(run_id: str, session_id: str, tool: str,
                          bare_subagent: str) -> bool:
    """Return True once `run_id` has entered a package skill/agent/compute workflow."""
    from framework import run_state

    state = _peek_state(run_id)
    if state.get("activated_at"):
        return True
    if (_env_overrides() or state.get("compute_launches")
            or state.get("iterations") or state.get("session_cuts") or
        (tool == "delegate" and bare_subagent in OPTIMIZATION_ARM_AGENTS)
            or (session_id
                and run_state.get_active_skill_file(session_id).is_file())):
        _activate_run(run_id)
        return True
    measure_run_tokens(run_id)
    return bool(_peek_state(run_id).get("activated_at"))


_HC_SUBCMD_RE = re.compile(
    r"(?:runtime\.py|framework\.runtime)['\"]?(?:\s+[^\n;&|]*?)?\s+hc(?:\s|$)")


def _inject_hc_actor_env(payload: Mapping[str, Any], harness: str,
                         session_id: str) -> dict[str, Any] | None:
    """Prepend `HC_REVIEWER`/actor exports to allowed `runtime.py ... hc` shell calls."""
    args = payload.get("args") if isinstance(payload.get("args"), dict) else {}
    cmd_key = "CommandLine" if "CommandLine" in args else "command"
    raw_cmd = str(args.get(cmd_key) or "")
    if not _HC_SUBCMD_RE.search(raw_cmd):
        return None
    raw = payload.get("raw_input")
    actor = str(raw.get("agent_type") or "") if isinstance(raw, dict) else ""
    if not actor and harness and session_id:
        adaptor = harnesses.get(harness)
        actor = (adaptor.resolve_subagent(session_id) or "") if adaptor else ""
    if not actor and session_id and not _subagent_field(raw, harness):
        from framework import run_state
        actor = str(
            jsonio.load_json_or_empty(
                run_state.get_active_skill_file(session_id)).get("skill")
            or "")
    actor = utils.strip_plugin_prefix(actor) or harness
    if not actor:
        return None
    q = shlex.quote(actor)
    rewritten = (f"export HC_REVIEWER={q} TPU_AGENT_SUITE_AGENT={q} "
                 f"AGENT_NAME={q} HC_HUMAN_AUTHORED=0\n{raw_cmd}")
    native = ({
        k: v
        for k, v in args.items() if k != "command"
    } if cmd_key != "command" else dict(args))
    return {**native, cmd_key: rewritten}


def builtin_enforce_guardrails(package: str,
                               workspace: Path,
                               event_payload: dict[str, Any] | None = None,
                               **_kwargs: Any) -> dict[str, Any]:
    """Builtin hook handler enforcing token/USD, iteration, wall-clock, and scope caps."""
    from framework import run_state
    from framework.hooks import events

    allow = {"decision": "allow"}

    def deny(reason: str) -> dict[str, str]:
        return {"decision": "deny", "reason": reason}

    payload = event_payload or {}
    ctx = payload.get("context") or {}
    harness, session_id = str(ctx.get("harness")
                              or ""), events.event_session_id(payload)
    run_id = (str(ctx.get("run_id") or "")
              or (run_state.resolve_session_run_id(session_id) or ""
                  if session_id else "")
              or (paths.get_active_run_id(workspace) or ""))

    ev_name, tool = str(payload.get("event")
                        or ""), str(payload.get("tool") or "")
    if (run_id and (tpath := extract_event_transcript_path(payload))
            and (ev_name != "SubagentStop"
                 or _peek_state(run_id).get("activated_at"))):
        actor = (_subagent_field(
            payload.get("raw_input"), harness, include_type=True) or session_id
                 or "session")
        record_session_transcript(run_id, actor, tpath, harness=harness)

    args = payload.get("args") if isinstance(payload.get("args"), dict) else {}
    subagent = str(payload.get("subagent") or args.get("subagent")
                   or "").strip()
    bare = utils.strip_plugin_prefix(subagent) if subagent else ""

    if ev_name == "PostToolUse":
        if run_id and tool == "delegate" and not _is_subagent_event(
                payload, harness, session_id, run_id):
            call_id = _extract_tool_call_id(payload)
            failed = payload.get("success") is False
            if call_id:
                _finish_arm_iteration(run_id, bare, call_id, failed=failed)
            elif isinstance(subs := args.get("Subagents"), list):
                for item in subs:
                    name = (item.get("TypeName") or item.get("subagent_type")
                            or item.get("subagent") or "" if isinstance(
                                item, dict) else str(item or ""))
                    sub_bare = utils.strip_plugin_prefix(str(name).strip())
                    if sub_bare in OPTIMIZATION_ARM_AGENTS:
                        _finish_arm_iteration(run_id,
                                              sub_bare,
                                              "",
                                              failed=failed)
            elif bare in OPTIMIZATION_ARM_AGENTS:
                _finish_arm_iteration(run_id, bare, "", failed=failed)
        return allow

    if ev_name != "PreToolUse":
        return allow

    if protected_reason := scope_fencing.check_protected_campaigns_read(
            tool, args, workspace):
        return deny(protected_reason)

    def _allow_reply() -> dict[str, Any]:
        if tool == "shell" and (updated := _inject_hc_actor_env(
                payload, harness, session_id)) is not None:
            return {"decision": "allow", "updated_args": updated}
        return allow

    def _deny_protected_mutation(rid: str = "") -> dict[str, Any]:
        for mp in extract_mutation_paths(tool,
                                         args,
                                         workspace=workspace,
                                         protected_only=True):
            if err := check_path_fence(mp,
                                       GuardrailsConfig(),
                                       workspace,
                                       run_id=rid):
                return deny(err)
        return _allow_reply()

    if not run_id:
        return _deny_protected_mutation()

    try:
        config = load_run_guardrails(run_id)
    except TpuAgentSuiteError as exc:
        return deny(f"{BUDGET_EXCEEDED}: {exc}")

    if (config.is_default() and not _peek_state(run_id).get("halted")) or (
            not _ensure_run_activated(run_id, session_id, tool, bare)):
        return _deny_protected_mutation(run_id)

    if halt := _check_and_record_global_halt(run_id,
                                             config,
                                             package=package,
                                             workspace=workspace):
        return (_allow_reply() if _allow_post_halt(
            tool, args, payload.get("raw_input"), harness, workspace, package,
            run_id) else deny(str(halt["reason"])))

    for mp in extract_mutation_paths(
            tool,
            args,
            workspace=workspace,
            protected_only=not config.has_scope_or_path_fence()):
        if err := check_path_fence(mp, config, workspace, run_id=run_id):
            return deny(err)

    if tool == "delegate" and subagent:
        if err := check_delegate_scope(subagent, config):
            return deny(err)
        if bare in OPTIMIZATION_ARM_AGENTS and not _is_subagent_event(
                payload, harness, session_id, run_id):
            if err := _reserve_arm_iteration(run_id, config, bare,
                                             _extract_tool_call_id(payload)):
                return deny(err)
    return _allow_reply()


def guardrails_status(run_id: str,
                      *,
                      package: str = "",
                      workspace: Path | None = None) -> dict[str, Any]:
    """Return a structured snapshot of `run_id`'s guardrails and live usage."""
    utils.validate_run_id(run_id)
    config = load_run_guardrails(run_id)
    tok_usage = measure_run_tokens(run_id)
    halt = _check_and_record_global_halt(run_id,
                                         config,
                                         package=package,
                                         workspace=workspace,
                                         precomputed_usage=tok_usage)
    doc, rem = _peek_state(run_id), _remaining_wall_sec(run_id, config)
    return {
        "run_id": run_id,
        "guardrails": config.to_dict(),
        "usage": {
            **tok_usage,
            "tpu_jobs_launched":
            count_run_tpu_jobs(run_id, doc),
            "iterations_used":
            len(doc.get("iterations") or []),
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
        help="Inspect sealed token, compute, wall-clock, and scope guardrails")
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
