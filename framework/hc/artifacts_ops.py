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
"""Read-only CLI view over sealed job and sweep artifacts (`runtime.py hc job artifacts`)."""

from __future__ import annotations

import pathlib
import shutil
from typing import Any, Mapping

from framework import utils
from framework.compute.drivers import jobs as compute_jobs
from framework.hc import (campaign_ops, constants, db, jobs_ops, paths,
                          telemetry)

Path = pathlib.Path

DEFAULT_MAX_BYTES = 262_144
MAX_ALLOWED_BYTES = 4 * 1024 * 1024


def _settle_if_dispatched(
    conn: Any,
    *,
    campaign_id: int,
    status: str | None,
    is_closed: bool,
    run_id: str,
    workspace: Path,
    package: str | None,
    telem: telemetry.TelemetryBuffer,
) -> None:
    if status == constants.JobStatus.DISPATCHED.value and not is_closed:
        campaign_ops.bind_telemetry(conn, telem, campaign_id)
        jobs_ops.settle_campaign_jobs(
            conn,
            campaign_id=campaign_id,
            workspace=workspace,
            run_id=run_id,
            package=package,
            telem=telem,
        )


def _current_job_status(conn: Any, campaign_id: int, job_id: str,
                        fallback: str | None) -> str | None:
    row = db.exec_query(
        conn,
        "get_campaign_job",
        job_id=job_id,
        campaign_id=campaign_id,
    ).fetchone()
    return str(row["status"]) if row is not None else fallback


def _imported_allowed_files(job_id: str) -> set[str] | None:
    if job_id.startswith("imported_e2e_"):
        return {"benchmark_summary.json"}
    if job_id.startswith("imported_acc_"):
        return {"accuracy_summary.json"}
    return None


def _resolve_artifact_root(
    conn: Any,
    *,
    target: Mapping[str, Any],
    run_id: str,
    workspace: Path,
    package: str | None,
    telem: telemetry.TelemetryBuffer,
) -> tuple[Path, set[str] | None, str | None]:
    """Return `(root_dir, allowed_relpaths, status)` for a resolved campaign job."""
    job_id = str(target["job_id"])
    campaign = target["campaign"]
    campaign_id = int(target["campaign_id"])
    kind = str(target["kind"])
    is_closed = campaign["state"] == constants.CampaignState.CLOSED.value

    if kind == "sweep":
        _settle_if_dispatched(
            conn,
            campaign_id=campaign_id,
            status=target["status"],
            is_closed=is_closed,
            run_id=run_id,
            workspace=workspace,
            package=package,
            telem=telem,
        )
        status = _current_job_status(conn, campaign_id, job_id,
                                     target["status"])
        if status == constants.JobStatus.DISPATCHED.value:
            raise constants.InvalidStateError(
                f"artifacts for sweep {job_id!r} are not ready yet "
                f"(status={status})")
        bench_dir = paths.get_campaign_sweeps_dir(
            campaign_id) / job_id / "bench"
        if not bench_dir.is_dir():
            raise constants.InvalidStateError(
                f"sweep artifacts directory is not available yet for {job_id!r}"
            )
        paths.verify_no_symlinks(bench_dir, f"sweep artifacts for {job_id!r}")
        return bench_dir, None, status

    if kind == "imported":
        import_dir = paths.get_campaign_root(campaign_id) / "imported_baseline"
        if not import_dir.is_dir():
            raise constants.NotFoundError(
                f"imported baseline artifacts not found for {job_id!r}")
        paths.verify_no_symlinks(import_dir,
                                 f"imported artifacts for {job_id!r}")
        return import_dir, _imported_allowed_files(job_id), target["status"]

    record = compute_jobs.JobRecord.load(job_id)
    if record is None or not record.is_sealed:
        raise constants.NotFoundError(
            f"sealed job record not found for {job_id!r}")

    status = target["status"]
    if not record.extra.get("artifacts_sealed"):
        if kind == "single":
            _settle_if_dispatched(
                conn,
                campaign_id=campaign_id,
                status=status,
                is_closed=is_closed,
                run_id=run_id,
                workspace=workspace,
                package=package,
                telem=telem,
            )
            status = _current_job_status(conn, campaign_id, job_id, status)
            record = compute_jobs.JobRecord.load(job_id) or record
        # Retry sealing on demand for sweep child jobs and already-settled
        # single jobs (e.g. Failed/Cancelled after a transient seal error),
        # including on closed campaigns (does not mutate campaign.db).
        if not record.extra.get("artifacts_sealed") and (
                kind == "sweep_child"
                or status != constants.JobStatus.DISPATCHED.value):
            jobs_ops.run_runtime_compute(
                workspace=workspace,
                run_id=run_id,
                profile=str(target["profile"]),
                package=package,
                subargs=["job", "artifacts", "--job-id", job_id, "--json"],
            )
            record = compute_jobs.JobRecord.load(job_id) or record

    if not record.extra.get("artifacts_sealed"):
        raise constants.InvalidStateError(
            f"artifacts for job {job_id!r} are not sealed yet "
            f"(status={record.status})")

    sealed_dir = record.directory / compute_jobs.SEALED_ARTIFACTS_DIRNAME
    paths.verify_no_symlinks(record.directory, f"sealed job {job_id!r}")
    if not sealed_dir.is_dir():
        raise constants.NotFoundError(
            f"sealed artifacts directory missing for job {job_id!r}")
    return sealed_dir, None, status or record.status


def _decode_text_bytes(raw: bytes, total_size: int, max_bytes: int,
                       label: str) -> tuple[str, bool]:
    truncated = len(raw) > max_bytes or total_size > max_bytes
    sample = raw[:max_bytes]
    if b"\x00" in sample:
        raise constants.ValidationError(
            f"artifact {label!r} is binary; use --export <dir> to materialize it"
        )
    try:
        text = sample.decode("utf-8")
    except UnicodeDecodeError as exc:
        if truncated:
            for trim in range(1, 4):
                if len(sample) <= trim:
                    break
                try:
                    return sample[:-trim].decode("utf-8"), True
                except UnicodeDecodeError:
                    continue
        raise constants.ValidationError(
            f"artifact {label!r} is not valid UTF-8 text; use --export <dir> to materialize it"
        ) from exc
    return text, truncated


def _read_file(
    *,
    job_id: str,
    root_dir: Path,
    allowed_relpaths: set[str] | None,
    file_spec: str,
    max_bytes: int,
) -> dict[str, Any]:
    if not (1 <= max_bytes <= MAX_ALLOWED_BYTES):
        raise constants.ValidationError(
            f"--max-bytes must be between 1 and {MAX_ALLOWED_BYTES}, got {max_bytes}"
        )
    raw_spec = file_spec.strip()
    if not raw_spec:
        raise constants.ValidationError("--file must not be empty")

    try:
        norm_rel = utils.safe_relative(raw_spec, "--file").as_posix()
        file_path = utils.rooted(root_dir, norm_rel, "--file")
    except utils.TpuAgentSuiteError as exc:
        raise constants.ValidationError(str(exc)) from exc
    if ((allowed_relpaths is not None and norm_rel not in allowed_relpaths)
            or file_path.is_symlink() or not file_path.is_file()):
        raise constants.NotFoundError(
            f"artifact {norm_rel!r} not found for job {job_id!r}")

    total_size = file_path.stat().st_size
    with file_path.open("rb") as fh:
        raw = fh.read(max_bytes + 1)
    text, truncated = _decode_text_bytes(raw, total_size, max_bytes, norm_rel)
    return {
        "job_id": job_id,
        "path": norm_rel,
        "size_bytes": int(total_size),
        "truncated": truncated,
        "content": text,
    }


def _collect_files(
    root_dir: Path,
    *,
    allowed_relpaths: set[str] | None,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for item in sorted(root_dir.rglob("*")):
        if item.is_symlink() or not item.is_file():
            continue
        rel = item.relative_to(root_dir).as_posix()
        if allowed_relpaths is not None and rel not in allowed_relpaths:
            continue
        entries.append({
            "path": rel,
            "size_bytes": int(item.stat().st_size),
        })
    return entries


def get_job_artifacts(
    conn: Any,
    *,
    run_id: str,
    workspace: Path,
    package: str | None = None,
    job_id: str,
    file_spec: str | None = None,
    export_dir: Path | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    telem: telemetry.TelemetryBuffer,
) -> dict[str, Any]:
    """Implement `runtime.py hc job artifacts <job_id> [--file <p> | --export <d>]`."""
    if file_spec is not None and export_dir is not None:
        raise constants.ValidationError(
            "--file and --export are mutually exclusive")

    target = jobs_ops.resolve_campaign_job_target(conn,
                                                  run_id=run_id,
                                                  job_id=job_id)
    resolved_id = str(target["job_id"])
    kind = str(target["kind"])
    root_dir, allowed, status = _resolve_artifact_root(
        conn,
        target=target,
        run_id=run_id,
        workspace=workspace,
        package=package,
        telem=telem,
    )

    if file_spec is not None:
        return _read_file(
            job_id=resolved_id,
            root_dir=root_dir,
            allowed_relpaths=allowed,
            file_spec=file_spec,
            max_bytes=max_bytes,
        )

    sealed = kind in ("single", "sweep_child")
    if export_dir is not None:
        dest = paths.verify_export_subpath(workspace, run_id, export_dir,
                                           "--export")
        dest.mkdir(parents=True, exist_ok=True)
        files = _collect_files(root_dir, allowed_relpaths=allowed)
        if allowed is None:
            compute_jobs.copy_tree(root_dir, dest)
        else:
            for entry in files:
                dst = dest / entry["path"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.is_dir() and not dst.is_symlink():
                    shutil.rmtree(dst)
                elif dst.is_symlink() or dst.exists():
                    dst.unlink()
                shutil.copy2(root_dir / entry["path"], dst)
        return {
            "job_id": resolved_id,
            "kind": kind,
            "status": status,
            "sealed": sealed,
            "export_dir": str(dest),
            "files": files,
        }

    return {
        "job_id": resolved_id,
        "kind": kind,
        "status": status,
        "sealed": sealed,
        "files": _collect_files(root_dir, allowed_relpaths=allowed),
    }
