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
"""Protected job submission, detached sweep dispatch, and lazy job settlement."""

from __future__ import annotations

import datetime
import json
import pathlib
import shlex
import subprocess
import sys
import tempfile
import uuid
from typing import Any, Mapping, Sequence

from framework import jsonio, utils
from framework.compute.drivers import jobs as compute_jobs
from framework.hc import (campaign_ops, candidate_ops, constants, db,
                          decisions, git_ops, metrics, paths, schemas,
                          sweep_runner, telemetry)

Path = pathlib.Path


def _resolve_protected_script(
    campaign_id: int,
    script_rel: str,
    label: str | None = None,
) -> Path:
    """Resolve `script_rel` inside `campaigns/<id>/scripts/` and verify its SHA-256 digest."""
    resolved_label = label or script_rel
    scripts_dir = paths.get_campaign_scripts_dir(campaign_id)
    resolved = campaign_ops.verify_contained_file(scripts_dir, script_rel,
                                                  resolved_label)
    manifest = jsonio.load_json_or_empty(scripts_dir /
                                         campaign_ops.SEALED_MANIFEST_FILENAME)
    sealed_files = manifest.get("sealed_files")
    if not isinstance(sealed_files, Mapping) or script_rel not in sealed_files:
        raise constants.ValidationError(
            f"sealed {resolved_label} script {script_rel!r} missing from {campaign_ops.SEALED_MANIFEST_FILENAME}"
        )
    if utils.compute_digest(resolved) != sealed_files[script_rel]:
        raise constants.ValidationError(
            f"sealed {resolved_label} script {script_rel!r} failed SHA-256 verification"
        )
    return resolved


def run_runtime_compute(
    *,
    workspace: Path,
    run_id: str,
    profile: str,
    package: str | None,
    subargs: Sequence[str],
) -> subprocess.CompletedProcess[str]:
    """Invoke `framework/runtime.py compute` with a child-scoped sealed jobs env."""
    resolved_pkg = campaign_ops.resolve_package_tag(run_id, package)
    cmd = [
        sys.executable,
        str(sweep_runner.runtime_entrypoint()),
        "compute",
        "--workspace",
        str(workspace),
        "--run-id",
        run_id,
        "--profile",
        profile,
    ]
    if resolved_pkg:
        cmd.extend(["--package", resolved_pkg])
    cmd.extend(subargs)
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=sweep_runner.hc_subprocess_env(),
        check=False,
    )


def _parse_compute_json(
    proc: subprocess.CompletedProcess[str],
    *,
    check: bool = False,
    require_json: bool = True,
    context: str = "runtime compute",
) -> dict[str, Any] | None:
    """Parse the trailing JSON object from a `runtime.py compute --json` call."""
    if proc.returncode != 0:
        if not check:
            return None
        detail = (proc.stderr.strip() or proc.stdout.strip()
                  or f"exit {proc.returncode}")
        raise constants.HcError(f"{context} failed: {detail}",
                                error_code="COMPUTE_ERROR")
    try:
        doc = json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        if not (check and require_json):
            return None
        raise constants.HcError(
            f"unparseable {context} output: {proc.stdout!r}",
            error_code="COMPUTE_ERROR",
        ) from exc
    return doc if isinstance(doc, dict) else None


def _stage_target_inputs(
    *,
    campaign_id: int,
    candidate_id: int,
    initial_sha: str,
    candidate_sha: str,
    campaign_row: Mapping[str, Any],
    protocol_row: Mapping[str, Any],
    runner_mode: str,
    staging_dir: Path,
    companion_rels: Sequence[tuple[str, str]],
    extra_context: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Stage `__flags.json`, `candidate.patch`, `__hc_context.json`, and sealed scripts."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    flags = git_ops.read_flags_from_commit(campaign_id, candidate_sha)
    flags_file = staging_dir / f"cand_{candidate_id}_flags.json"
    jsonio.write_text_atomic(flags_file, schemas.format_canonical_flags(flags))
    inputs = [f"{flags_file}:{constants.FLAGS_FILENAME}"]

    exported_patch = git_ops.export_code_patch(
        campaign_id,
        initial_sha,
        candidate_sha,
        staging_dir / f"cand_{candidate_id}.patch",
    )
    if exported_patch is not None:
        inputs.append(f"{exported_patch}:candidate.patch")

    ctx_doc: dict[str, Any] = {
        "runner_mode": runner_mode,
        "target_model": str(campaign_row["target_model"]),
        "engine": str(campaign_row["engine"]),
        "accelerator": str(campaign_row["accelerator"]),
        "base_server_args": protocol_row["exec_base_server_args"],
        "base_client_args": protocol_row["exec_base_client_args"],
        "base_eval_args": protocol_row["exec_base_eval_args"],
        "eval_recipe_args": protocol_row["exec_eval_recipe_args"],
        "accuracy_metric": protocol_row["accuracy_gate_metric"],
    }
    if extra_context:
        ctx_doc.update(extra_context)
    ctx_file = staging_dir / "__hc_context.json"
    jsonio.write_json(ctx_file, ctx_doc)
    inputs.append(f"{ctx_file}:__hc_context.json")

    for script_rel, remote_name in companion_rels:
        src = _resolve_protected_script(campaign_id, script_rel, remote_name)
        inputs.append(f"{src}:{remote_name}")
    return flags, inputs


def _staged_job_dir(campaign_id: int) -> tempfile.TemporaryDirectory[str]:
    """Create a temporary staging directory under protected `campaigns/<id>/staged_inputs/`."""
    staged_root = paths.get_campaign_root(campaign_id) / "staged_inputs"
    staged_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = tempfile.TemporaryDirectory(dir=staged_root)
    try:
        # Match kube_gate_setup.sh (`chmod 0750 /root`): TemporaryDirectory
        # hardcodes 0o700, which blocks `kube-gate` (member of group `agent`)
        # from reading `--from-file` staged inputs under Harbor gke_job/gke_pod.
        Path(tmp_dir.name).chmod(0o750)
    except BaseException:
        tmp_dir.cleanup()
        raise
    return tmp_dir


def _single_job_topology(
    protocol_cells: Sequence[Mapping[str, Any]],
    label: str,
) -> str | None:
    """Resolve the single topology for a single-pod job, rejecting mixed topologies."""
    topos = {str(c["topology"]) for c in protocol_cells if c["topology"]}
    if len(topos) > 1:
        raise constants.ValidationError(
            f"{label} requires a single topology across protocol cells, got {sorted(topos)}"
        )
    return next(iter(topos), None)


def _parse_iso_elapsed_s(started_iso: str | None) -> float | None:
    if not started_iso:
        return None
    try:
        dt = datetime.datetime.fromisoformat(started_iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        now = datetime.datetime.now(datetime.timezone.utc)
        return round(max(0.0, (now - dt).total_seconds()), 3)
    except ValueError:
        return None


def sealed_summary_path_for_job(campaign_id: int, job_id: str) -> Path | None:
    """Locate the authoritative sealed `summary.json` for a finished job or sweep."""
    cand = ((paths.get_campaign_sweeps_dir(campaign_id) / job_id / "bench" /
             "serving_bench" /
             "summary.json") if sweep_runner.is_sweep_job_id(job_id) else
            (paths.get_sealed_job_artifacts_dir(job_id) / "summary.json"))
    return cand if cand.is_file() else None


def _ready_group_measurement(
    conn: Any,
    *,
    trial: str,
    candidate_id: int,
    protocol_row: Mapping[str, Any],
    protocol_cells: Sequence[Mapping[str, Any]],
    kind: str,
    require_replicates: bool = True,
) -> tuple[list[Any], Any | None]:
    """Return `(group_jobs, measurement_or_none)` when no job in the group is `Dispatched`."""
    protocol_id = int(protocol_row["id"])
    jobs = db.exec_query(
        conn,
        "list_group_jobs",
        trial=trial,
        candidate_id=candidate_id,
        protocol_id=protocol_id,
        kind=kind,
    ).fetchall()
    if any(r["status"] == constants.JobStatus.DISPATCHED.value for r in jobs):
        return list(jobs), None
    meas = db.exec_query(
        conn,
        "get_latest_group_measurement",
        trial=trial,
        candidate_id=candidate_id,
        protocol_id=protocol_id,
    ).fetchone()
    if meas is None or (
            require_replicates
            and not decisions.measurement_meets_min_replicates(
                conn, int(meas["id"]), protocol_row, protocol_cells)):
        return list(jobs), None
    return list(jobs), meas


def resolve_e2e_trial_reference(
    conn: Any,
    *,
    trial: str,
    champion_id: int,
    current_baseline_id: int | None,
    protocol_row: Mapping[str, Any],
    protocol_cells: Sequence[Mapping[str, Any]],
    require_champion_replicates: bool = True,
) -> int | None:
    """Resolve the reference `Measurement` ID for an E2E `trial` (paired champion or `current_baseline`)."""
    champ_jobs, champ_m = _ready_group_measurement(
        conn,
        trial=trial,
        candidate_id=champion_id,
        protocol_row=protocol_row,
        protocol_cells=protocol_cells,
        kind=constants.JobKind.E2E_BENCHMARK.value,
        require_replicates=require_champion_replicates,
    )
    if champ_jobs:
        return int(champ_m["id"]) if champ_m is not None else None
    return current_baseline_id


def _resolve_settled_trial_round(
        jmeta: Sequence[Mapping[str, Any]]) -> int | None:
    """Return the round ID of the newest Succeeded job in `jmeta` (falling back to newest row with a round)."""
    for row in reversed(jmeta):
        if (row["status"] == constants.JobStatus.SUCCEEDED.value
                and row["round"] is not None):
            return int(row["round"])
    for row in reversed(jmeta):
        if row["round"] is not None:
            return int(row["round"])
    return None


def _emit_decisions_for_settled_trial(
    conn: Any,
    *,
    campaign_row: Mapping[str, Any],
    trial: str,
    protocol_id: int,
    kind: str,
    telem: telemetry.TelemetryBuffer,
) -> None:
    """Emit automatic `is_e2e=True` or `is_e2e=False` `Decisions` for `trial` if ready."""
    campaign_id = int(campaign_row["id"])
    protocol_row, protocol_cells = campaign_ops.load_protocol_and_cells(
        conn, protocol_id)
    open_rnd = campaign_ops.get_open_round(conn, campaign_id)
    open_round_id = int(open_rnd["id"]) if open_rnd is not None else None
    champion_id = (int(campaign_row["champion"])
                   if campaign_row["champion"] is not None else None)

    cand_rows = db.exec_query(
        conn,
        "list_trial_candidates",
        trial=trial,
        protocol_id=protocol_id,
        kind=kind,
    ).fetchall()
    candidate_ids = [int(r["candidate"]) for r in cand_rows]

    if kind == constants.JobKind.E2E_BENCHMARK.value:
        if campaign_row["state"] != constants.CampaignState.ACTIVE.value:
            return
        assert champion_id is not None
        cur_base = (int(campaign_row["current_baseline"])
                    if campaign_row["current_baseline"] is not None else None)
        ref_mid = resolve_e2e_trial_reference(
            conn,
            trial=trial,
            champion_id=champion_id,
            current_baseline_id=cur_base,
            protocol_row=protocol_row,
            protocol_cells=protocol_cells,
            require_champion_replicates=True,
        )
        if ref_mid is None:
            return

        for cid in candidate_ids:
            if cid == champion_id:
                continue
            jmeta, subj_m = _ready_group_measurement(
                conn,
                trial=trial,
                candidate_id=cid,
                protocol_row=protocol_row,
                protocol_cells=protocol_cells,
                kind=kind,
            )
            if subj_m is None:
                continue
            job_round_id = _resolve_settled_trial_round(jmeta)
            if job_round_id is not None:
                rnd_row = db.exec_query(
                    conn,
                    "get_round_by_id",
                    id=job_round_id,
                ).fetchone()
                # Never compare a late-settling closed-round E2E job against a
                # newer round's promoted champion/baseline.
                if (rnd_row is not None and str(
                        rnd_row["state"]) != constants.RoundState.OPEN.value
                        and int(rnd_row["current_champion"]) != champion_id):
                    continue
            dec_round = (job_round_id
                         if job_round_id is not None else open_round_id)
            decisions.record_decision_if_needed(
                conn,
                campaign_id=campaign_id,
                round_id=dec_round,
                is_e2e=True,
                subject_measurement_id=int(subj_m["id"]),
                reference_measurement_id=ref_mid,
                protocol_row=protocol_row,
                protocol_cells=protocol_cells,
                telem=telem,
            )
        return

    if kind == constants.JobKind.MICROBENCHMARK.value:
        for cid in candidate_ids:
            jmeta, subj_m = _ready_group_measurement(
                conn,
                trial=trial,
                candidate_id=cid,
                protocol_row=protocol_row,
                protocol_cells=protocol_cells,
                kind=kind,
            )
            if subj_m is None:
                continue

            explicit_b_mid = next(
                (int(r["baseline_measurement"])
                 for r in jmeta if r["baseline_measurement"] is not None),
                None,
            )
            explicit_b_cid = next(
                (int(r["baseline_candidate"])
                 for r in jmeta if r["baseline_candidate"] is not None),
                None,
            )
            job_round_id = _resolve_settled_trial_round(jmeta)
            dec_round = (job_round_id
                         if job_round_id is not None else open_round_id)

            ref_mid_micro: int | None = None
            if explicit_b_mid is not None:
                if decisions.measurement_meets_min_replicates(
                        conn, explicit_b_mid, protocol_row, protocol_cells):
                    ref_mid_micro = explicit_b_mid
            else:
                target_b_cid = explicit_b_cid
                if (target_b_cid is None and champion_id is not None
                        and cid != champion_id
                        and champion_id in candidate_ids):
                    target_b_cid = champion_id
                if target_b_cid is not None and target_b_cid != cid:
                    _, co_m = _ready_group_measurement(
                        conn,
                        trial=trial,
                        candidate_id=target_b_cid,
                        protocol_row=protocol_row,
                        protocol_cells=protocol_cells,
                        kind=kind,
                    )
                    if co_m is not None:
                        ref_mid_micro = int(co_m["id"])

            if ref_mid_micro is not None:
                decisions.record_decision_if_needed(
                    conn,
                    campaign_id=campaign_id,
                    round_id=dec_round,
                    is_e2e=False,
                    subject_measurement_id=int(subj_m["id"]),
                    reference_measurement_id=ref_mid_micro,
                    protocol_row=protocol_row,
                    protocol_cells=protocol_cells,
                    telem=telem,
                )


def _list_succeeded_group_job_ids(
    conn: Any,
    *,
    trial: str | None,
    candidate_id: int,
    protocol_id: int,
    kind: str,
) -> list[str]:
    if trial is None:
        return []
    rows = db.exec_query(
        conn,
        "list_succeeded_group_jobs",
        trial=trial,
        candidate_id=candidate_id,
        protocol_id=protocol_id,
        kind=kind,
        status=constants.JobStatus.SUCCEEDED.value,
    ).fetchall()
    return [str(r["job_id"]) for r in rows]


def _parse_and_pool_jobs(
    *,
    campaign_id: int,
    job_ids: Sequence[str],
    protocol_row: Mapping[str, Any],
    protocol_cells: Sequence[Mapping[str, Any]],
    flags: Mapping[str, Any],
    trial: str | None,
    cache: dict[str, metrics.ParsedBenchmarkJob],
) -> list[metrics.ParsedBenchmarkJob] | None:
    """Parse any uncached jobs in `job_ids` and verify group pooling invariants."""
    parsed_jobs: list[metrics.ParsedBenchmarkJob] = []
    try:
        for jid in job_ids:
            parsed = cache.get(jid)
            if parsed is None:
                sum_path = sealed_summary_path_for_job(campaign_id, jid)
                if sum_path is None:
                    return None
                parsed = metrics.parse_benchmark_summary(
                    job_id=jid,
                    summary_path=sum_path,
                    protocol_row=protocol_row,
                    protocol_cells=protocol_cells,
                    flags=flags,
                )
                cache[jid] = parsed
            parsed_jobs.append(parsed)
        if trial is not None:
            metrics.pool_parsed_jobs(parsed_jobs, protocol_row, protocol_cells)
    except constants.HcError:
        return None
    return parsed_jobs


def _emit_job_settled_bookkeeping(
    *,
    campaign_id: int,
    round_id: int | None,
    job_id: str,
    kind: str,
    to_status: str,
    protocol_id: int,
    trial: str | None,
    elapsed_s: float | None,
    telem: telemetry.TelemetryBuffer,
    settled_job_ids: list[str],
    affected_trials: list[tuple[str, int, str]],
    extra_telem: Mapping[str, Any] | None = None,
) -> None:
    telem.record(
        "job.settled",
        campaign_id=campaign_id,
        round_id=round_id,
        job_id=job_id,
        kind=kind,
        from_status=constants.JobStatus.DISPATCHED.value,
        to_status=to_status,
        elapsed_s=elapsed_s,
        **(dict(extra_telem) if extra_telem else {}),
    )
    settled_job_ids.append(job_id)
    if trial is not None:
        key = (trial, protocol_id, kind)
        if key not in affected_trials:
            affected_trials.append(key)


def _record_job_settled(
    conn: Any,
    *,
    campaign_id: int,
    round_id: int | None,
    job_id: str,
    kind: str,
    to_status: str,
    protocol_id: int,
    trial: str | None,
    elapsed_s: float | None,
    telem: telemetry.TelemetryBuffer,
    settled_job_ids: list[str],
    affected_trials: list[tuple[str, int, str]],
    extra_telem: Mapping[str, Any] | None = None,
) -> None:
    with db.transaction(conn):
        cur = db.exec_query(conn,
                            "update_job_status",
                            status=to_status,
                            job_id=job_id)
        if cur.rowcount != 1:
            return
    _emit_job_settled_bookkeeping(
        campaign_id=campaign_id,
        round_id=round_id,
        job_id=job_id,
        kind=kind,
        to_status=to_status,
        protocol_id=protocol_id,
        trial=trial,
        elapsed_s=elapsed_s,
        telem=telem,
        settled_job_ids=settled_job_ids,
        affected_trials=affected_trials,
        extra_telem=extra_telem,
    )


def _finish_benchmark_settlement(
    conn: Any,
    *,
    campaign_id: int,
    round_id: int | None,
    job_id: str,
    kind: str,
    candidate_id: int,
    protocol_row: Mapping[str, Any],
    protocol_cells: Sequence[Mapping[str, Any]],
    trial: str | None,
    allow_summary: bool,
    elapsed_s: float | None,
    telem: telemetry.TelemetryBuffer,
    settled_job_ids: list[str],
    affected_trials: list[tuple[str, int, str]],
    extra_telem: Mapping[str, Any] | None = None,
    failure_status: str = constants.JobStatus.FAILED.value,
) -> None:
    protocol_id = int(protocol_row["id"])
    parsed_cache: dict[str, metrics.ParsedBenchmarkJob] = {}
    flags: dict[str, Any] = {}
    initial_prior_ids: list[str] = []
    parsed_jobs: list[metrics.ParsedBenchmarkJob] | None = None

    if allow_summary:
        cand_row = candidate_ops.get_campaign_candidate(
            conn, campaign_id, candidate_id)
        flags = git_ops.read_flags_from_commit(campaign_id,
                                               str(cand_row["sha"]))
        initial_prior_ids = _list_succeeded_group_job_ids(
            conn,
            trial=trial,
            candidate_id=candidate_id,
            protocol_id=protocol_id,
            kind=kind,
        )
        parsed_jobs = _parse_and_pool_jobs(
            campaign_id=campaign_id,
            job_ids=(*initial_prior_ids, job_id),
            protocol_row=protocol_row,
            protocol_cells=protocol_cells,
            flags=flags,
            trial=trial,
            cache=parsed_cache,
        )

    with db.transaction(conn):
        fresh = db.exec_query(conn,
                              "get_campaign_job",
                              job_id=job_id,
                              campaign_id=campaign_id).fetchone()
        if (fresh is None
                or fresh["status"] != constants.JobStatus.DISPATCHED.value):
            return
        if parsed_jobs is not None and trial is not None:
            current_prior_ids = _list_succeeded_group_job_ids(
                conn,
                trial=trial,
                candidate_id=candidate_id,
                protocol_id=protocol_id,
                kind=kind,
            )
            if current_prior_ids != initial_prior_ids:
                parsed_jobs = _parse_and_pool_jobs(
                    campaign_id=campaign_id,
                    job_ids=(*current_prior_ids, job_id),
                    protocol_row=protocol_row,
                    protocol_cells=protocol_cells,
                    flags=flags,
                    trial=trial,
                    cache=parsed_cache,
                )
        to_status = (constants.JobStatus.SUCCEEDED.value
                     if parsed_jobs is not None else failure_status)
        db.exec_query(conn,
                      "update_job_status",
                      status=to_status,
                      job_id=job_id)
        meas_telem = telemetry.TelemetryBuffer(run_id=telem.run_id,
                                               campaign_id=campaign_id,
                                               round_id=round_id)
        if parsed_jobs is not None and trial is not None:
            metrics.record_pooled_measurement(
                conn,
                campaign_id=campaign_id,
                round_id=round_id,
                trial=trial,
                candidate_id=candidate_id,
                protocol_row=protocol_row,
                protocol_cells=protocol_cells,
                parsed_jobs=parsed_jobs,
                trigger_job_id=job_id,
                telem=meas_telem,
            )

    _emit_job_settled_bookkeeping(
        campaign_id=campaign_id,
        round_id=round_id,
        job_id=job_id,
        kind=kind,
        to_status=to_status,
        protocol_id=protocol_id,
        trial=trial,
        elapsed_s=elapsed_s,
        telem=telem,
        settled_job_ids=settled_job_ids,
        affected_trials=affected_trials,
        extra_telem=extra_telem,
    )
    telem.absorb(meas_telem)


def _read_sweep_done(
    done_path: Path,
    meta: Mapping[str, Any],
) -> tuple[bool, list[str], float | None]:
    done_doc = jsonio.load_json_or_empty(done_path)
    clean_exit = done_doc.get("exit_code") == 0
    runtime_ids = list(done_doc.get("runtime_job_ids") or [])
    raw_el = done_doc.get("elapsed_s")
    elapsed_s = (float(raw_el) if isinstance(raw_el, (int, float)) else
                 _parse_iso_elapsed_s(meta.get("started_at")))
    return clean_exit, runtime_ids, elapsed_s


def _settle_sweep_job(
    conn: Any,
    *,
    jrow: Mapping[str, Any],
    campaign_id: int,
    protocol_row: Mapping[str, Any],
    protocol_cells: Sequence[Mapping[str, Any]],
    telem: telemetry.TelemetryBuffer,
    settled_job_ids: list[str],
    affected_trials: list[tuple[str, int, str]],
) -> None:
    job_id = str(jrow["job_id"])
    sweep_dir = paths.get_campaign_sweeps_dir(campaign_id) / job_id
    done_path = sweep_dir / sweep_runner.WRAPPER_DONE_FILE
    meta = jsonio.load_json_or_empty(sweep_dir /
                                     sweep_runner.WRAPPER_META_FILE)
    spec = jsonio.load_json_or_empty(sweep_dir /
                                     sweep_runner.WRAPPER_SPEC_FILE)

    def _finish(
        clean_exit: bool,
        runtime_ids: list[str],
        elapsed_s: float | None,
        failure_status: str = constants.JobStatus.FAILED.value,
    ) -> None:
        _finish_benchmark_settlement(
            conn,
            campaign_id=campaign_id,
            round_id=jrow["round"],
            job_id=job_id,
            kind=str(jrow["kind"]),
            candidate_id=int(jrow["candidate"]),
            protocol_row=protocol_row,
            protocol_cells=protocol_cells,
            trial=str(jrow["trial"]) if jrow["trial"] is not None else None,
            allow_summary=clean_exit,
            elapsed_s=elapsed_s,
            telem=telem,
            settled_job_ids=settled_job_ids,
            affected_trials=affected_trials,
            extra_telem={"runtime_job_ids": runtime_ids},
            failure_status=failure_status,
        )

    if done_path.is_file():
        _finish(*_read_sweep_done(done_path, meta))
        return

    alive = sweep_runner.is_wrapper_alive(meta) if meta else False
    if alive is True or alive is None:
        return

    with utils.path_lock(sweep_dir / sweep_runner.CLEANUP_LOCK_FILENAME):
        fresh = db.exec_query(conn,
                              "get_campaign_job",
                              job_id=job_id,
                              campaign_id=campaign_id).fetchone()
        if (fresh is None
                or fresh["status"] != constants.JobStatus.DISPATCHED.value):
            return
        if done_path.is_file():
            _finish(*_read_sweep_done(done_path, meta))
            return
        bench_dir = Path(spec.get("bench_dir") or (sweep_dir / "bench"))
        cancelled = sweep_runner.is_sweep_cancelled(sweep_dir)
        if not cancelled:
            sweep_runner.run_inference_cleanup(spec, bench_dir)
        _finish(
            False,
            list(sweep_runner.collect_inference_runtime_jobs(bench_dir)),
            _parse_iso_elapsed_s(meta.get("started_at")),
            failure_status=(constants.JobStatus.CANCELLED.value if cancelled
                            else constants.JobStatus.FAILED.value),
        )


def _settle_single_job(
    conn: Any,
    *,
    jrow: Mapping[str, Any],
    campaign_id: int,
    workspace: Path,
    run_id: str,
    package: str | None,
    protocol_row: Mapping[str, Any],
    protocol_cells: Sequence[Mapping[str, Any]],
    telem: telemetry.TelemetryBuffer,
    settled_job_ids: list[str],
    affected_trials: list[tuple[str, int, str]],
) -> None:
    job_id = str(jrow["job_id"])
    kind = str(jrow["kind"])
    protocol_id = int(protocol_row["id"])
    profile = str(protocol_row["compute_profile"])
    trial = str(jrow["trial"]) if jrow["trial"] is not None else None

    st_doc = _parse_compute_json(
        run_runtime_compute(
            workspace=workspace,
            run_id=run_id,
            profile=profile,
            package=package,
            subargs=["job", "status", "--job-id", job_id, "--json"],
        ))
    if st_doc is None or st_doc.get(
            "status") not in compute_jobs.TERMINAL_STATUSES:
        return
    backend_status = st_doc["status"]

    sealed_rec = compute_jobs.JobRecord.load(job_id)
    elapsed_s = _parse_iso_elapsed_s(
        sealed_rec.start_time if sealed_rec is not None else None)

    if backend_status != "COMPLETED":
        run_runtime_compute(
            workspace=workspace,
            run_id=run_id,
            profile=profile,
            package=package,
            subargs=["job", "artifacts", "--job-id", job_id, "--json"],
        )
        to_status = (constants.JobStatus.CANCELLED.value if backend_status
                     == "CANCELLED" else constants.JobStatus.FAILED.value)
        extra = ({
            "accuracy_value": None,
            "passed_accuracy": None
        } if kind == constants.JobKind.ACCURACY.value else None)
        _record_job_settled(
            conn,
            campaign_id=campaign_id,
            round_id=jrow["round"],
            job_id=job_id,
            kind=kind,
            to_status=to_status,
            protocol_id=protocol_id,
            trial=trial,
            elapsed_s=elapsed_s,
            telem=telem,
            settled_job_ids=settled_job_ids,
            affected_trials=affected_trials,
            extra_telem=extra,
        )
        return

    art_proc = run_runtime_compute(
        workspace=workspace,
        run_id=run_id,
        profile=profile,
        package=package,
        subargs=["job", "artifacts", "--job-id", job_id, "--json"],
    )
    sealed_rec = compute_jobs.JobRecord.load(job_id)
    art_err = f"{art_proc.stderr}\n{art_proc.stdout}".lower()
    symlink_refused = art_proc.returncode != 0 and "refusing to seal" in art_err
    if (art_proc.returncode != 0 and not symlink_refused and
        (sealed_rec is None or not sealed_rec.extra.get("artifacts_sealed"))):
        return

    if kind == constants.JobKind.ACCURACY.value:
        sum_path = (None if symlink_refused else sealed_summary_path_for_job(
            campaign_id, job_id))
        acc_val: float | None = None
        passed_acc: bool | None = None
        succeeded = False
        if sum_path is not None and protocol_row["accuracy_gate_metric"]:
            try:
                acc_val = metrics.parse_accuracy_summary(
                    job_id=job_id,
                    summary_path=sum_path,
                    metric_name=str(protocol_row["accuracy_gate_metric"]),
                )
                passed_acc = decisions.evaluate_accuracy_gate(
                    protocol_row, acc_val)
                succeeded = True
            except constants.HcError:
                succeeded = False

        to_status = (constants.JobStatus.SUCCEEDED.value
                     if succeeded else constants.JobStatus.FAILED.value)
        db_passed = (None if passed_acc is None else (1 if passed_acc else 0))
        with db.transaction(conn):
            cur = db.exec_query(
                conn,
                "update_accuracy_job_settled",
                status=to_status,
                accuracy_value=acc_val,
                passed_accuracy=db_passed,
                job_id=job_id,
            )
            if cur.rowcount != 1:
                return
        telem.record(
            "job.settled",
            campaign_id=campaign_id,
            round_id=jrow["round"],
            job_id=job_id,
            kind=kind,
            from_status=constants.JobStatus.DISPATCHED.value,
            to_status=to_status,
            accuracy_value=acc_val,
            passed_accuracy=passed_acc,
            elapsed_s=elapsed_s,
        )
        settled_job_ids.append(job_id)
        return

    _finish_benchmark_settlement(
        conn,
        campaign_id=campaign_id,
        round_id=jrow["round"],
        job_id=job_id,
        kind=kind,
        candidate_id=int(jrow["candidate"]),
        protocol_row=protocol_row,
        protocol_cells=protocol_cells,
        trial=trial,
        allow_summary=not symlink_refused,
        elapsed_s=elapsed_s,
        telem=telem,
        settled_job_ids=settled_job_ids,
        affected_trials=affected_trials,
    )


def settle_campaign_jobs(
    conn: Any,
    *,
    campaign_id: int,
    workspace: Path,
    run_id: str,
    package: str | None = None,
    telem: telemetry.TelemetryBuffer,
) -> list[str]:
    """Lazily poll and settle any finished `Dispatched` jobs in `campaign_id`."""
    dispatched = db.exec_query(
        conn,
        "list_dispatched_jobs",
        campaign_id=campaign_id,
        status=constants.JobStatus.DISPATCHED.value,
    ).fetchall()
    if not dispatched:
        return []

    campaign_ops.bind_telemetry(conn, telem, campaign_id)
    settled_job_ids: list[str] = []
    affected_trials: list[tuple[str, int, str]] = []

    for jrow in dispatched:
        protocol_row, protocol_cells = campaign_ops.load_protocol_and_cells(
            conn, int(jrow["protocol"]))
        if sweep_runner.is_sweep_job_id(str(jrow["job_id"])):
            _settle_sweep_job(
                conn,
                jrow=jrow,
                campaign_id=campaign_id,
                protocol_row=protocol_row,
                protocol_cells=protocol_cells,
                telem=telem,
                settled_job_ids=settled_job_ids,
                affected_trials=affected_trials,
            )
        else:
            _settle_single_job(
                conn,
                jrow=jrow,
                campaign_id=campaign_id,
                workspace=workspace,
                run_id=run_id,
                package=package,
                protocol_row=protocol_row,
                protocol_cells=protocol_cells,
                telem=telem,
                settled_job_ids=settled_job_ids,
                affected_trials=affected_trials,
            )

    campaign_row = db.exec_query(conn, "get_campaign_by_id",
                                 id=campaign_id).fetchone()
    if campaign_row is not None:
        for trial_key, protocol_id, kind in affected_trials:
            _emit_decisions_for_settled_trial(
                conn,
                campaign_row=campaign_row,
                trial=trial_key,
                protocol_id=protocol_id,
                kind=kind,
                telem=telem,
            )
    if settled_job_ids:
        telem.flush()
    return settled_job_ids


_FINISHED_BACKEND_STATUSES = frozenset({"COMPLETED", "FAILED"})


def _cancel_live_job(
    *,
    campaign_id: int,
    workspace: Path,
    run_id: str,
    profile: str,
    job_id: str,
    package: str | None = None,
    preserve_done: bool = False,
) -> str | None:
    """Cancel one live sweep wrapper or runtime job; return terminal status, `'Done'`, or None."""
    if sweep_runner.is_sweep_job_id(job_id):
        sweep_dir = paths.get_campaign_sweeps_dir(campaign_id) / job_id
        return sweep_runner.cancel_sweep_wrapper(sweep_dir,
                                                 preserve_done=preserve_done)
    rec = compute_jobs.JobRecord.load(job_id)
    if rec is None:
        return None
    if preserve_done and rec.status in _FINISHED_BACKEND_STATUSES:
        return sweep_runner.SWEEP_ALREADY_DONE
    c_proc = run_runtime_compute(
        workspace=workspace,
        run_id=run_id,
        profile=profile,
        package=package,
        subargs=["job", "cancel", "--job-id", job_id, "--json"],
    )
    if preserve_done:
        rec_after = compute_jobs.JobRecord.load(job_id)
        if (rec_after is not None
                and rec_after.status in _FINISHED_BACKEND_STATUSES):
            return sweep_runner.SWEEP_ALREADY_DONE
    return (constants.JobStatus.CANCELLED.value
            if c_proc.returncode == 0 else constants.JobStatus.UNKNOWN.value)


def cancel_live_jobs(
    conn: Any,
    campaign_id: int,
    workspace: Path,
    run_id: str,
    telem: telemetry.TelemetryBuffer,
    *,
    round_id: int | None = None,
    package: str | None = None,
) -> list[str]:
    """Best-effort live cancellation of `Dispatched` runtime jobs & sweep wrappers.

    Any job or sweep that already finished before cancellation landed is
    settled rather than overwritten as `Cancelled`.
    """
    rows = campaign_ops._list_dispatched_job_rows(  # pylint: disable=protected-access
        conn,
        campaign_id,
        round_id=round_id,
    )
    cancelled_ids: list[str] = []
    settled_ids: list[str] = []
    affected_trials: list[tuple[str, int, str]] = []

    for jrow in rows:
        job_id = str(jrow["job_id"])
        protocol_row, protocol_cells = campaign_ops.load_protocol_and_cells(
            conn, int(jrow["protocol"]))
        profile = str(protocol_row["compute_profile"])

        final_status = _cancel_live_job(
            campaign_id=campaign_id,
            workspace=workspace,
            run_id=run_id,
            profile=profile,
            job_id=job_id,
            package=package,
            preserve_done=True,
        )
        if final_status is None:
            continue
        if final_status == sweep_runner.SWEEP_ALREADY_DONE:
            if sweep_runner.is_sweep_job_id(job_id):
                _settle_sweep_job(
                    conn,
                    jrow=jrow,
                    campaign_id=campaign_id,
                    protocol_row=protocol_row,
                    protocol_cells=protocol_cells,
                    telem=telem,
                    settled_job_ids=settled_ids,
                    affected_trials=affected_trials,
                )
            else:
                _settle_single_job(
                    conn,
                    jrow=jrow,
                    campaign_id=campaign_id,
                    workspace=workspace,
                    run_id=run_id,
                    package=package,
                    protocol_row=protocol_row,
                    protocol_cells=protocol_cells,
                    telem=telem,
                    settled_job_ids=settled_ids,
                    affected_trials=affected_trials,
                )
            telem.flush()
            continue

        with db.transaction(conn):
            cur = db.exec_query(conn,
                                "update_job_status",
                                status=final_status,
                                job_id=job_id)
            if cur.rowcount != 1:
                continue
        cancelled_ids.append(job_id)
        telem.record(
            "job.settled",
            campaign_id=campaign_id,
            round_id=jrow["round"],
            job_id=job_id,
            kind=str(jrow["kind"]),
            from_status=constants.JobStatus.DISPATCHED.value,
            to_status=final_status,
            elapsed_s=None,
        )
        telem.flush()

    if affected_trials:
        campaign_row = db.exec_query(conn,
                                     "get_campaign_by_id",
                                     id=campaign_id).fetchone()
        if campaign_row is not None:
            for trial_key, protocol_id, kind in affected_trials:
                _emit_decisions_for_settled_trial(
                    conn,
                    campaign_row=campaign_row,
                    trial=trial_key,
                    protocol_id=protocol_id,
                    kind=kind,
                    telem=telem,
                )
            telem.flush()
    return cancelled_ids


def _base_client_args(raw: str | None, concs: Sequence[int]) -> list[str]:
    """Split `base_client_args`, dropping a cap below a protocol load.

    A `--max-concurrency-limit` below a load in `concs` (e.g. the onboarding
    baseline's own slots) would skip it and leave the sweep nothing to run.
    """
    args, out, skip = shlex.split(str(raw or "")), [], False
    flag, top = "--max-concurrency-limit", max(concs, default=0)
    for i, arg in enumerate(args):
        if skip:
            skip = False
            continue
        value = (arg[len(flag) + 1:] if arg.startswith(flag + "=") else
                 args[i + 1] if arg == flag and i + 1 < len(args) else None)
        if (value is not None and value.isascii() and value.isdigit()
                and int(value) < top):
            print(f"hc: dropped {flag} {value} < load {top}", file=sys.stderr)
            skip = arg == flag
            continue
        out.append(arg)
    return out


def _unique_job_name(prefix: str, candidate_id: int) -> str:
    """Return a short per-dispatch job name avoiding concurrent `gke_job` collisions."""
    return f"{prefix}-c{candidate_id}-{uuid.uuid4().hex[:6]}"


def _submit_single_runtime_job(
    *,
    workspace: Path,
    run_id: str,
    package: str | None,
    protocol_row: Mapping[str, Any],
    recipe_path: Path,
    job_name: str,
    inputs: Sequence[str],
    script_args: Sequence[str],
    outputs: Sequence[str] = ("summary.json", ),
    topology: str | None = None,
) -> str:
    """Dispatch one job via `runtime.py compute submit` into `sealed_jobs/`."""
    subargs = ["--image", str(protocol_row["exec_image"])]
    if topology:
        subargs.extend(["--tpu-topology", topology])
    subargs.extend([
        "submit",
        "--recipe",
        str(recipe_path),
        "--name",
        job_name,
    ])
    for out_name in outputs:
        subargs.extend(["--output", out_name])
    subargs.append("--json")
    for inp in inputs:
        subargs.extend(["--input", inp])
    if script_args:
        subargs.append("--")
        subargs.extend(script_args)

    payload = _parse_compute_json(
        run_runtime_compute(
            workspace=workspace,
            run_id=run_id,
            profile=str(protocol_row["compute_profile"]),
            package=package,
            subargs=subargs,
        ),
        check=True,
        context="runtime compute submit",
    )
    if payload is None or "job_id" not in payload:
        raise constants.HcError(
            f"missing job_id in runtime compute submit output: {payload!r}",
            error_code="COMPUTE_ERROR",
        )
    job_id = str(payload["job_id"])
    rec = compute_jobs.JobRecord.load(job_id)
    if rec is None or not rec.is_sealed:
        raise constants.HcError(
            f"runtime compute submit did not create sealed job record for {job_id!r}",
            error_code="COMPUTE_ERROR",
        )
    return job_id


def _stage_and_submit_single_job(
    conn: Any,
    *,
    workspace: Path,
    run_id: str,
    package: str | None,
    campaign_row: Mapping[str, Any],
    protocol_row: Mapping[str, Any],
    protocol_cells: Sequence[Mapping[str, Any]],
    candidate_id: int,
    candidate_sha: str,
    runner_mode: str,
    job_name: str,
    companion_rels: Sequence[tuple[str, str]],
    outputs: Sequence[str] = ("summary.json", ),
    extra_context: Mapping[str, Any] | None = None,
    include_client_flags: bool = False,
    topology_label: str,
) -> str:
    """Stage inputs for a single-pod job (`microbenchmark` or `accuracy`) and submit it."""
    campaign_id = int(campaign_row["id"])
    recipe_path = _resolve_protected_script(
        campaign_id, campaign_ops.TARGET_RUNNER_FILENAME)
    topo = _single_job_topology(protocol_cells, topology_label)
    init_row = candidate_ops.get_campaign_candidate(
        conn, campaign_id, int(campaign_row["initial_version"]))
    with _staged_job_dir(campaign_id) as tmp_stage:
        flags, inputs = _stage_target_inputs(
            campaign_id=campaign_id,
            candidate_id=candidate_id,
            initial_sha=str(init_row["sha"]),
            candidate_sha=candidate_sha,
            campaign_row=campaign_row,
            protocol_row=protocol_row,
            runner_mode=runner_mode,
            staging_dir=Path(tmp_stage),
            companion_rels=companion_rels,
            extra_context=extra_context,
        )
        extra_args: list[str] = []
        if include_client_flags:
            if protocol_row["exec_base_client_args"]:
                extra_args.extend(
                    shlex.split(str(protocol_row["exec_base_client_args"])))
            extra_args.extend(
                sweep_runner.extract_arg_list(flags, "runtime_args"))
            extra_args.extend(
                sweep_runner.extract_arg_list(flags, "script_args"))
        script_args = ([runner_mode, "--", *extra_args]
                       if extra_args else [runner_mode])
        return _submit_single_runtime_job(
            workspace=workspace,
            run_id=run_id,
            package=package,
            protocol_row=protocol_row,
            recipe_path=recipe_path,
            job_name=job_name,
            inputs=inputs,
            script_args=script_args,
            outputs=outputs,
            topology=topo,
        )


def _verify_microbenchmark_group_baseline(
    conn: Any,
    *,
    trial: str | None,
    candidate_id: int,
    protocol_id: int,
    baseline_candidate_id: int | None,
    baseline_measurement_id: int | None,
) -> None:
    """Require exact `(baseline_candidate, baseline_measurement)` match in a trial group."""
    if trial is None:
        return
    prior_jobs = db.exec_query(
        conn,
        "list_group_jobs",
        trial=trial,
        candidate_id=candidate_id,
        protocol_id=protocol_id,
        kind=constants.JobKind.MICROBENCHMARK.value,
    ).fetchall()
    requested = (baseline_candidate_id, baseline_measurement_id)
    for row in prior_jobs:
        existing = (row["baseline_candidate"], row["baseline_measurement"])
        if existing != requested:
            raise constants.InvalidStateError(
                f"microbenchmark trial {trial!r} for candidate {candidate_id} "
                f"already binds baseline (candidate={existing[0]}, "
                f"measurement={existing[1]}); got (candidate={requested[0]}, "
                f"measurement={requested[1]})")


def _verify_single_e2e_round_trial(
    conn: Any,
    *,
    candidate_id: int,
    round_id: int,
    trial: str | None,
) -> None:
    """Enforce at most one non-failed E2E trial per non-champion candidate per round."""
    prior_trials = db.exec_query(
        conn,
        "list_non_failed_candidate_round_trials",
        candidate_id=candidate_id,
        round_id=round_id,
        kind=constants.JobKind.E2E_BENCHMARK.value,
        failed_status=constants.JobStatus.FAILED.value,
    ).fetchall()
    active_trials = [
        str(r["trial"]) for r in prior_trials if r["trial"] is not None
    ]
    if active_trials and trial != active_trials[0]:
        allowed = active_trials[0]
        raise constants.InvalidStateError(
            f"candidate {candidate_id} already has non-failed E2E trial {allowed!r} "
            f"in round {round_id}; pass --trial {allowed} to add replicates")


def _verify_accuracy_submission_eligible(
    conn: Any,
    *,
    campaign_id: int,
    candidate_id: int,
) -> Mapping[str, Any]:
    """Refuse accuracy submission on Abandoned/Superseded, in-flight, or already-evaluated candidates."""
    row = candidate_ops.get_campaign_candidate(conn, campaign_id, candidate_id)
    if row["abandoned_reason"] is not None:
        raise constants.InvalidStateError(
            f"cannot submit accuracy for Abandoned candidate {candidate_id}")
    if row["superseded_by"] is not None:
        raise constants.InvalidStateError(
            f"cannot submit accuracy for Superseded candidate {candidate_id}")
    in_flight = db.exec_query(
        conn,
        "has_dispatched_job_by_kind",
        candidate_id=candidate_id,
        kind=constants.JobKind.ACCURACY.value,
        status=constants.JobStatus.DISPATCHED.value,
    ).fetchone()
    if in_flight is not None:
        raise constants.InvalidStateError(
            f"candidate {candidate_id} already has a Dispatched Accuracy job "
            f"({in_flight['job_id']}); wait for it to settle before submitting another"
        )
    settled = db.exec_query(
        conn,
        "get_latest_settled_accuracy",
        candidate_id=candidate_id,
        kind=constants.JobKind.ACCURACY.value,
        status=constants.JobStatus.SUCCEEDED.value,
    ).fetchone()
    if settled is not None:
        verdict_label = (constants.AccuracyState.PASSED.value
                         if bool(settled["passed_accuracy"]) else
                         constants.AccuracyState.FAILED.value)
        raise constants.InvalidStateError(
            f"candidate {candidate_id} already has a settled Accuracy evaluation "
            f"({settled['job_id']}: {verdict_label}); propose a new candidate "
            f"instead of re-running accuracy")
    return row


def _best_effort_cancel_unrecorded_job(
    *,
    campaign_id: int,
    workspace: Path,
    run_id: str,
    profile: str,
    package: str | None = None,
    job_id: str,
) -> None:
    """Best-effort cancel a just-launched job/sweep when DB recording is rejected."""
    try:
        _cancel_live_job(
            campaign_id=campaign_id,
            workspace=workspace,
            run_id=run_id,
            profile=profile,
            job_id=job_id,
            package=package,
        )
    except Exception:  # noqa: BLE001 - preserve the original InvalidStateError
        pass


def _record_dispatched_job(
    conn: Any,
    *,
    telem: telemetry.TelemetryBuffer,
    run_id: str,
    workspace: Path,
    profile: str,
    package: str | None = None,
    campaign_id: int,
    round_id: int | None,
    job_id: str,
    kind: str,
    candidate_id: int,
    protocol_id: int,
    trial: str | None,
    patch_sha: str,
    baseline_candidate_id: int | None = None,
    baseline_measurement_id: int | None = None,
) -> dict[str, Any]:
    expected_state = (constants.CampaignState.UNANCHORED.value if round_id
                      is None else constants.CampaignState.ACTIVE.value)
    try:
        with db.transaction(conn):
            fresh_camp = campaign_ops.get_campaign_for_run(conn, run_id)
            if int(fresh_camp["id"]) != campaign_id:
                raise constants.InvalidStateError(
                    f"active campaign for run {run_id!r} changed from {campaign_id} to {fresh_camp['id']}"
                )
            if str(fresh_camp["state"]) != expected_state:
                raise constants.InvalidStateError(
                    f"campaign {campaign_id} transitioned from {expected_state} "
                    f"to {fresh_camp['state']} during job dispatch")
            if round_id is not None:
                open_rnd = campaign_ops.require_open_round(conn, campaign_id)
                if int(open_rnd["id"]) != round_id:
                    raise constants.InvalidStateError(
                        f"round {round_id} closed during job dispatch "
                        f"(current open round is {open_rnd['id']})")
            if kind == constants.JobKind.MICROBENCHMARK.value:
                cur_micro = fresh_camp["microbenchmark_protocol"]
                if cur_micro is None or int(cur_micro) != protocol_id:
                    raise constants.InvalidStateError(
                        f"microbenchmark_protocol changed during job dispatch "
                        f"(expected {protocol_id}, got {cur_micro})")
                _verify_microbenchmark_group_baseline(
                    conn,
                    trial=trial,
                    candidate_id=candidate_id,
                    protocol_id=protocol_id,
                    baseline_candidate_id=baseline_candidate_id,
                    baseline_measurement_id=baseline_measurement_id,
                )
            elif (kind == constants.JobKind.E2E_BENCHMARK.value
                  and round_id is not None
                  and candidate_id != int(fresh_camp["champion"])):
                _verify_single_e2e_round_trial(
                    conn,
                    candidate_id=candidate_id,
                    round_id=round_id,
                    trial=trial,
                )
            elif kind == constants.JobKind.ACCURACY.value:
                _verify_accuracy_submission_eligible(
                    conn,
                    campaign_id=campaign_id,
                    candidate_id=candidate_id,
                )
            db.exec_query(
                conn,
                "insert_job",
                job_id=job_id,
                round=round_id,
                candidate=candidate_id,
                protocol=protocol_id,
                trial=trial,
                kind=kind,
                baseline_candidate=baseline_candidate_id,
                baseline_measurement=baseline_measurement_id,
                accuracy_value=None,
                passed_accuracy=None,
                status=constants.JobStatus.DISPATCHED.value,
            )
    except BaseException:
        _best_effort_cancel_unrecorded_job(
            campaign_id=campaign_id,
            workspace=workspace,
            run_id=run_id,
            profile=profile,
            package=package,
            job_id=job_id,
        )
        raise
    telem.campaign_id = campaign_id
    telem.round_id = round_id
    telem.record(
        "job.dispatched",
        campaign_id=campaign_id,
        round_id=round_id,
        job_id=job_id,
        kind=kind,
        candidate_id=candidate_id,
        protocol_id=protocol_id,
        trial=trial,
        patch_sha=patch_sha,
    )
    return {
        "job_id": job_id,
        "kind": kind,
        "candidate": candidate_id,
        "protocol": protocol_id,
        "trial": trial,
        "status": constants.JobStatus.DISPATCHED.value,
    }


def _settle_and_load_campaign(
    conn: Any,
    *,
    run_id: str,
    workspace: Path,
    package: str | None,
    telem: telemetry.TelemetryBuffer,
    action_label: str,
) -> tuple[Any, int, str, int | None]:
    """Settle finished jobs and verify the campaign is `Unanchored` or `Active` (with open round)."""
    campaign = campaign_ops.get_campaign_for_run(conn, run_id)
    campaign_id = int(campaign["id"])
    settle_campaign_jobs(
        conn,
        campaign_id=campaign_id,
        workspace=workspace,
        run_id=run_id,
        package=package,
        telem=telem,
    )
    campaign = campaign_ops.get_campaign_for_run(conn, run_id)
    if int(campaign["id"]) != campaign_id:
        raise constants.InvalidStateError(
            f"active campaign for run {run_id!r} changed from {campaign_id} to {campaign['id']}"
        )
    state = str(campaign["state"])
    if state == constants.CampaignState.UNANCHORED.value:
        return campaign, campaign_id, state, None
    if state == constants.CampaignState.ACTIVE.value:
        open_rnd = campaign_ops.require_open_round(conn, campaign_id)
        return campaign, campaign_id, state, int(open_rnd["id"])
    raise constants.InvalidStateError(
        f"cannot {action_label} when campaign is {state}")


def submit_microbenchmark(
    conn: Any,
    *,
    run_id: str,
    workspace: Path,
    package: str | None = None,
    candidate_id: int,
    trial: str | None,
    baseline_candidate_id: int | None,
    baseline_measurement_id: int | None,
    telem: telemetry.TelemetryBuffer,
) -> dict[str, Any]:
    """Implement `runtime.py hc microbenchmark submit`."""
    if baseline_candidate_id is not None and baseline_measurement_id is not None:
        raise constants.ValidationError(
            "--baseline-candidate and --baseline-measurement are mutually exclusive"
        )

    campaign, campaign_id, _, round_id = _settle_and_load_campaign(
        conn,
        run_id=run_id,
        workspace=workspace,
        package=package,
        telem=telem,
        action_label="submit microbenchmark",
    )

    micro_protocol_id = campaign["microbenchmark_protocol"]
    if micro_protocol_id is None:
        raise constants.InvalidStateError(
            "no microbenchmark_protocol is configured on this campaign")
    protocol_id = int(micro_protocol_id)

    cand_row = candidate_ops.get_campaign_candidate(conn, campaign_id,
                                                    candidate_id)
    if baseline_candidate_id is not None:
        candidate_ops.get_campaign_candidate(conn, campaign_id,
                                             baseline_candidate_id)
    if baseline_measurement_id is not None:
        bm_row = db.exec_query(
            conn,
            "get_campaign_measurement",
            measurement_id=baseline_measurement_id,
            campaign_id=campaign_id,
        ).fetchone()
        if bm_row is None:
            raise constants.NotFoundError(
                f"baseline measurement {baseline_measurement_id} not found in campaign {campaign_id}"
            )
        if int(bm_row["protocol"]) != protocol_id:
            raise constants.ValidationError(
                f"baseline measurement {baseline_measurement_id} was not recorded under microbenchmark_protocol {protocol_id}"
            )

    requested_trial = trial.strip() if trial and trial.strip() else None
    if requested_trial == campaign_ops.IMPORTED_BASELINE_TRIAL:
        raise constants.ValidationError(
            f"trial name {requested_trial!r} is reserved for imported baselines"
        )
    if requested_trial is not None:
        _verify_microbenchmark_group_baseline(
            conn,
            trial=requested_trial,
            candidate_id=candidate_id,
            protocol_id=protocol_id,
            baseline_candidate_id=baseline_candidate_id,
            baseline_measurement_id=baseline_measurement_id,
        )

    protocol_row, protocol_cells = campaign_ops.load_protocol_and_cells(
        conn, protocol_id)
    if protocol_row["workload_kind"] != constants.WorkloadKind.INFERENCE.value:
        raise constants.ValidationError(
            f"only workload_kind='inference' is supported for microbenchmark, got {protocol_row['workload_kind']!r}"
        )
    target_rel = protocol_row["exec_microbenchmark_target"]
    if not target_rel:
        raise constants.InvalidStateError(
            f"microbenchmark_protocol {protocol_id} has no microbenchmark_target configured"
        )
    target_path = _resolve_protected_script(campaign_id, str(target_rel),
                                            "microbenchmark_target")

    companion_rels: list[tuple[str,
                               str]] = [(str(target_rel), target_path.name)]
    if target_path.suffix == ".json":
        companion_rels.append(("forward_run.py", "forward_run.py"))
    if str(campaign["engine"]) == "vllm":
        companion_rels.append(("apply_vllm_patch.sh", "apply_vllm_patch.sh"))

    cell_dicts = [{
        "cell_index":
        int(c["cell_index"]),
        "topology":
        str(c["topology"]),
        **({
            k: int(c[k])
            for k in ("prefill", "decode", "concurrency") if c[k] is not None
        }),
    } for c in protocol_cells]

    job_outputs = (("summary.json",
                    "wmb_out.tgz") if target_path.suffix == ".json" else
                   ("summary.json", ))
    job_id = _stage_and_submit_single_job(
        conn,
        workspace=workspace,
        run_id=run_id,
        package=package,
        campaign_row=campaign,
        protocol_row=protocol_row,
        protocol_cells=protocol_cells,
        candidate_id=candidate_id,
        candidate_sha=str(cand_row["sha"]),
        runner_mode="run-microbenchmark",
        job_name=_unique_job_name("hc-micro", candidate_id),
        companion_rels=companion_rels,
        outputs=job_outputs,
        extra_context={
            "image": str(protocol_row["exec_image"]),
            "microbenchmark_target": target_path.name,
            "primary_metric": str(protocol_row["primary_metric"]),
            "min_replicates": int(protocol_row["min_replicates"]),
            "protocol_cells": cell_dicts,
        },
        include_client_flags=True,
        topology_label="microbenchmark submit",
    )

    resolved_trial = requested_trial or f"trial_{job_id}"
    return _record_dispatched_job(
        conn,
        telem=telem,
        run_id=run_id,
        workspace=workspace,
        profile=str(protocol_row["compute_profile"]),
        package=package,
        campaign_id=campaign_id,
        round_id=round_id,
        job_id=job_id,
        kind=constants.JobKind.MICROBENCHMARK.value,
        candidate_id=candidate_id,
        protocol_id=protocol_id,
        trial=resolved_trial,
        patch_sha=str(cand_row["patch_sha"]),
        baseline_candidate_id=baseline_candidate_id,
        baseline_measurement_id=baseline_measurement_id,
    )


def submit_e2e_benchmark(
    conn: Any,
    *,
    run_id: str,
    workspace: Path,
    package: str | None = None,
    candidate_id: int,
    trial: str | None,
    out_dir: Path | None,
    telem: telemetry.TelemetryBuffer,
) -> dict[str, Any]:
    """Implement `runtime.py hc e2e-benchmark submit`."""
    campaign, campaign_id, state, round_id = _settle_and_load_campaign(
        conn,
        run_id=run_id,
        workspace=workspace,
        package=package,
        telem=telem,
        action_label="submit e2e-benchmark",
    )
    if (state == constants.CampaignState.UNANCHORED.value
            and candidate_id != int(campaign["initial_version"])):
        raise constants.InvalidStateError(
            f"while campaign is Unanchored, only initial_version ({campaign['initial_version']}) "
            f"may run e2e-benchmark; got candidate {candidate_id}")

    cand_row = candidate_ops.get_campaign_candidate(conn, campaign_id,
                                                    candidate_id)
    protocol_id = int(campaign["protocol"])
    protocol_row, protocol_cells = campaign_ops.load_protocol_and_cells(
        conn, protocol_id)
    if protocol_row["workload_kind"] != constants.WorkloadKind.INFERENCE.value:
        raise constants.ValidationError(
            f"only workload_kind='inference' is supported for e2e-benchmark, got {protocol_row['workload_kind']!r}"
        )

    verified_out_dir = (paths.verify_workspace_subpath(
        workspace, out_dir, "--out-dir") if out_dir is not None else None)

    requested_trial = trial.strip() if trial and trial.strip() else None
    if requested_trial == campaign_ops.IMPORTED_BASELINE_TRIAL:
        raise constants.ValidationError(
            f"trial name {requested_trial!r} is reserved for imported baselines"
        )
    if (state == constants.CampaignState.ACTIVE.value
            and candidate_id != int(campaign["champion"])):
        assert round_id is not None
        _verify_single_e2e_round_trial(
            conn,
            candidate_id=candidate_id,
            round_id=round_id,
            trial=requested_trial,
        )

    sweep_runner.verify_host_sweep_script(campaign_id)

    engine = str(campaign["engine"])
    recipe_path = _resolve_protected_script(
        campaign_id, campaign_ops.TARGET_RUNNER_FILENAME)
    companion_rels: list[tuple[str, str]] = [
        (f"serve_{engine}.sh", f"serve_{engine}.sh"),
    ]
    if engine == "vllm":
        companion_rels.append(("apply_vllm_patch.sh", "apply_vllm_patch.sh"))

    sweep_id = sweep_runner.new_sweep_job_id()
    sweep_dir = paths.get_campaign_sweeps_dir(campaign_id) / sweep_id
    mirror_path = (verified_out_dir if verified_out_dir is not None else
                   paths.verify_workspace_subpath(
                       workspace, workspace / "sweeps" /
                       sweep_id, "--mirror-dir"))
    init_row = candidate_ops.get_campaign_candidate(
        conn, campaign_id, int(campaign["initial_version"]))
    flags, inputs = _stage_target_inputs(
        campaign_id=campaign_id,
        candidate_id=candidate_id,
        initial_sha=str(init_row["sha"]),
        candidate_sha=str(cand_row["sha"]),
        campaign_row=campaign,
        protocol_row=protocol_row,
        runner_mode=f"serve-{engine}",
        staging_dir=sweep_dir / "inputs",
        companion_rels=companion_rels,
    )

    shapes = sorted(
        {f"{int(c['prefill'])}:{int(c['decode'])}"
         for c in protocol_cells})
    concs = sorted({str(int(c["concurrency"]))
                    for c in protocol_cells},
                   key=int)
    client_args = [
        "--engine",
        engine,
        "--model",
        str(campaign["target_model"]),
        "--isl-osl",
        ",".join(shapes),
        "--concurrency",
        ",".join(concs),
        "--replicates",
        str(protocol_row["min_replicates"]),
    ]
    client_args.extend(
        _base_client_args(protocol_row["exec_base_client_args"],
                          [int(c) for c in concs]))

    spec: dict[str, Any] = {
        "sweep_job_id":
        sweep_id,
        "campaign_id":
        campaign_id,
        "run_id":
        run_id,
        "workspace":
        str(workspace),
        "package":
        campaign_ops.resolve_package_tag(run_id, package),
        "compute_profile":
        str(protocol_row["compute_profile"]),
        "image":
        str(protocol_row["exec_image"]),
        "recipe_path":
        str(recipe_path),
        "job_name":
        _unique_job_name("hc-e2e", candidate_id),
        "port":
        sweep_runner.extract_serving_port(
            flags,
            protocol_row["exec_base_server_args"],
        ),
        "bench_dir":
        str(sweep_dir / "bench"),
        "mirror_dir":
        str(mirror_path),
        "server_inputs":
        inputs,
        "client_args":
        client_args,
    }
    sweep_runner.spawn_detached_sweep(sweep_dir=sweep_dir, spec=spec)

    resolved_trial = requested_trial or f"trial_{sweep_id}"
    res = _record_dispatched_job(
        conn,
        telem=telem,
        run_id=run_id,
        workspace=workspace,
        profile=str(protocol_row["compute_profile"]),
        package=package,
        campaign_id=campaign_id,
        round_id=round_id,
        job_id=sweep_id,
        kind=constants.JobKind.E2E_BENCHMARK.value,
        candidate_id=candidate_id,
        protocol_id=protocol_id,
        trial=resolved_trial,
        patch_sha=str(cand_row["patch_sha"]),
    )
    res["mirror_dir"] = str(mirror_path)
    return res


def submit_accuracy(
    conn: Any,
    *,
    run_id: str,
    workspace: Path,
    package: str | None = None,
    candidate_id: int,
    telem: telemetry.TelemetryBuffer,
) -> dict[str, Any]:
    """Implement `runtime.py hc accuracy submit --candidate <cid>`."""
    campaign, campaign_id, state, round_id = _settle_and_load_campaign(
        conn,
        run_id=run_id,
        workspace=workspace,
        package=package,
        telem=telem,
        action_label="submit accuracy",
    )
    initial_id = int(campaign["initial_version"])
    protocol_id = int(campaign["protocol"])

    if (state == constants.CampaignState.UNANCHORED.value
            and candidate_id != initial_id):
        raise constants.InvalidStateError(
            f"accuracy submit refused for candidate {candidate_id} when campaign is {state}"
        )

    cand_row = _verify_accuracy_submission_eligible(
        conn,
        campaign_id=campaign_id,
        candidate_id=candidate_id,
    )
    protocol_row, protocol_cells = campaign_ops.load_protocol_and_cells(
        conn, protocol_id)
    assert int(protocol_row["has_accuracy_gate"]) == 1
    if str(campaign["engine"]) != "vllm":
        raise constants.InvalidStateError(
            f"accuracy evaluation is only supported for engine='vllm', got {campaign['engine']!r}"
        )

    job_id = _stage_and_submit_single_job(
        conn,
        workspace=workspace,
        run_id=run_id,
        package=package,
        campaign_row=campaign,
        protocol_row=protocol_row,
        protocol_cells=protocol_cells,
        candidate_id=candidate_id,
        candidate_sha=str(cand_row["sha"]),
        runner_mode="eval-vllm",
        job_name=_unique_job_name("hc-acc", candidate_id),
        companion_rels=[
            ("eval_recipe.sh", "eval_recipe.sh"),
            ("serve_vllm.sh", "serve_vllm.sh"),
            ("apply_vllm_patch.sh", "apply_vllm_patch.sh"),
        ],
        outputs=("summary.json", "eval_out.tar.gz", "server.log"),
        include_client_flags=False,
        topology_label="accuracy submit",
    )

    return _record_dispatched_job(
        conn,
        telem=telem,
        run_id=run_id,
        workspace=workspace,
        profile=str(protocol_row["compute_profile"]),
        package=package,
        campaign_id=campaign_id,
        round_id=round_id,
        job_id=job_id,
        kind=constants.JobKind.ACCURACY.value,
        candidate_id=candidate_id,
        protocol_id=protocol_id,
        trial=None,
        patch_sha=str(cand_row["patch_sha"]),
    )


def _find_sweep_runtime_job(campaign_id: int,
                            job_id: str) -> tuple[bool, str | None]:
    sweeps_root = paths.get_campaign_sweeps_dir(campaign_id)
    if not sweeps_root.is_dir():
        return False, None
    for child in sweeps_root.iterdir():
        if not child.is_dir():
            continue
        jobs_map = sweep_runner.collect_inference_runtime_jobs(child / "bench")
        if job_id in jobs_map:
            return True, jobs_map[job_id]
    return False, None


def resolve_campaign_job_target(
    conn: Any,
    *,
    run_id: str,
    job_id: str,
) -> dict[str, Any]:
    """Resolve `job_id` within `run_id`'s campaign as `single`, `sweep`, `sweep_child`, or `imported`."""
    job_id = str(job_id).strip()
    if not job_id:
        raise constants.ValidationError("job_id must not be empty")
    campaign = campaign_ops.get_campaign_for_run(conn,
                                                 run_id,
                                                 allow_closed=True)
    campaign_id = int(campaign["id"])

    jrow = db.exec_query(
        conn,
        "get_campaign_job",
        job_id=job_id,
        campaign_id=campaign_id,
    ).fetchone()
    if jrow is not None:
        if sweep_runner.is_sweep_job_id(job_id):
            kind = "sweep"
        elif job_id.startswith("imported_"):
            kind = "imported"
        else:
            kind = "single"
        return {
            "job_id": job_id,
            "campaign": campaign,
            "campaign_id": campaign_id,
            "kind": kind,
            "profile": str(jrow["compute_profile"]),
            "status": str(jrow["status"]),
        }

    try:
        compute_jobs.validate_job_id(job_id)
    except utils.TpuAgentSuiteError as exc:
        raise constants.ValidationError(str(exc)) from exc
    owned, child_profile = _find_sweep_runtime_job(campaign_id, job_id)
    if not owned:
        raise constants.NotFoundError(
            f"job {job_id!r} not found in campaign {campaign_id}")
    if child_profile:
        profile = child_profile
    else:
        protocol_row, _ = campaign_ops.load_protocol_and_cells(
            conn, int(campaign["protocol"]))
        profile = str(protocol_row["compute_profile"])
    return {
        "job_id": job_id,
        "campaign": campaign,
        "campaign_id": campaign_id,
        "kind": "sweep_child",
        "profile": profile,
        "status": None,
    }


def get_job_logs(
    conn: Any,
    *,
    run_id: str,
    workspace: Path,
    package: str | None = None,
    job_id: str,
) -> dict[str, Any]:
    """Implement `runtime.py hc job logs <job_id>`."""
    target = resolve_campaign_job_target(conn, run_id=run_id, job_id=job_id)
    job_id = target["job_id"]
    campaign_id = int(target["campaign_id"])
    if target["kind"] == "sweep":
        log_path = (paths.get_campaign_sweeps_dir(campaign_id) / job_id /
                    sweep_runner.WRAPPER_LOG_FILE)
        logs = (log_path.read_text(encoding="utf-8", errors="replace")
                if log_path.is_file() else "")
        return {"job_id": job_id, "logs": logs}

    proc = run_runtime_compute(
        workspace=workspace,
        run_id=run_id,
        profile=target["profile"],
        package=package,
        subargs=["job", "logs", "--job-id", job_id, "--json"],
    )
    doc = _parse_compute_json(proc,
                              check=True,
                              require_json=False,
                              context=f"compute job logs for {job_id}")
    logs = str(doc.get("logs") or "") if doc is not None else proc.stdout
    return {"job_id": job_id, "logs": logs}
