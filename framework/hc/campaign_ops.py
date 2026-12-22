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
"""Campaign lifecycle operations and shared DB lookup helpers for `runtime.py hc`."""

from __future__ import annotations

import math
import os
import pathlib
import shutil
import sqlite3
import uuid
from typing import Any, Sequence

from framework import items, jsonio
from framework import paths as base_paths
from framework import utils
from framework.hc import constants, db, git_ops, paths, schemas, telemetry

Path = pathlib.Path
_HC_DIR = pathlib.Path(__file__).resolve().parent
_REPO_OR_PKG_ROOT = _HC_DIR.parents[1]
TARGET_RUNNER_FILENAME = "target_runner.py"
SEALED_MANIFEST_FILENAME = "manifest.json"
IMPORTED_BASELINE_TRIAL = "imported_baseline"


def _list_dispatched_job_rows(
    conn: sqlite3.Connection,
    campaign_id: int,
    *,
    round_id: int | None = None,
) -> list[sqlite3.Row]:
    if round_id is not None:
        return db.exec_query(
            conn,
            "list_round_dispatched_jobs",
            campaign_id=campaign_id,
            round_id=round_id,
            status=constants.JobStatus.DISPATCHED.value,
        ).fetchall()
    return db.exec_query(
        conn,
        "list_dispatched_jobs",
        campaign_id=campaign_id,
        status=constants.JobStatus.DISPATCHED.value,
    ).fetchall()


def cancel_dispatched_jobs(
    conn: sqlite3.Connection,
    campaign_id: int,
    workspace: Path,
    run_id: str,
    telem: telemetry.TelemetryBuffer,
    *,
    round_id: int | None = None,
    package: str | None = None,
) -> list[str]:
    """Cancel remaining `Dispatched` jobs for `campaign_id` (optionally scoped to `round_id`)."""
    from framework.hc import jobs_ops

    rows = _list_dispatched_job_rows(conn, campaign_id, round_id=round_id)
    if not rows:
        return []
    handled_ids = jobs_ops.cancel_live_jobs(
        conn,
        campaign_id,
        workspace,
        run_id,
        telem,
        round_id=round_id,
        package=package,
    )
    rows = _list_dispatched_job_rows(conn, campaign_id, round_id=round_id)
    if rows:
        with db.transaction(conn):
            for row in rows:
                cur = db.exec_query(
                    conn,
                    "update_job_status",
                    status=constants.JobStatus.CANCELLED.value,
                    job_id=row["job_id"],
                )
                if cur.rowcount != 1:
                    continue
                handled_ids.append(str(row["job_id"]))
                telem.record(
                    "job.settled",
                    round_id=row["round"],
                    campaign_id=campaign_id,
                    job_id=row["job_id"],
                    kind=row["kind"],
                    from_status=constants.JobStatus.DISPATCHED.value,
                    to_status=constants.JobStatus.CANCELLED.value,
                    elapsed_s=None,
                )
    return handled_ids


def insert_protocol(conn: sqlite3.Connection, validated: dict[str,
                                                              Any]) -> int:
    """Insert a `Protocols` row and its `Protocol_Cells` child rows; return `protocol_id`."""
    gate = validated["accuracy_gate"]
    exec_spec = validated["execution_spec"]
    cur = db.exec_query(
        conn,
        "insert_protocol",
        workload_kind=validated["workload_kind"],
        primary_metric=validated["primary_metric"],
        compute_profile=validated["compute_profile"],
        primary_metric_unit=validated["primary_metric_unit"],
        primary_metric_direction=validated["primary_metric_direction"],
        primary_metric_statistic=validated["primary_metric_statistic"],
        min_replicates=validated["min_replicates"],
        min_win_percentage=validated["min_win_percentage"],
        max_cell_regression_percentage=validated[
            "max_cell_regression_percentage"],
        noise_floor_percentage=validated["noise_floor_percentage"],
        max_rounds=validated["max_rounds"],
        max_barren_rounds=validated["max_barren_rounds"],
        target_improvement_percent=validated["target_improvement_percent"],
        has_accuracy_gate=1 if gate is not None else 0,
        accuracy_gate_metric=gate["metric"] if gate is not None else None,
        accuracy_gate_comparator=gate["comparator"]
        if gate is not None else None,
        accuracy_gate_threshold=gate["threshold"]
        if gate is not None else None,
        accuracy_gate_is_relative=(1 if gate["is_relative"] else 0)
        if gate is not None else None,
        accuracy_gate_relative_to=gate["relative_to"]
        if gate is not None else None,
        exec_image=exec_spec["image"],
        exec_microbenchmark_target=exec_spec["microbenchmark_target"],
        exec_base_server_args=exec_spec["base_server_args"],
        exec_base_client_args=exec_spec["base_client_args"],
        exec_base_eval_args=exec_spec["base_eval_args"],
        exec_eval_recipe_args=exec_spec["eval_recipe_args"],
    )
    protocol_id = int(cur.lastrowid)
    for idx, cell in enumerate(validated["measurement_cells"]):
        db.exec_query(
            conn,
            "insert_protocol_cell",
            protocol_id=protocol_id,
            cell_index=idx,
            topology=cell["topology"],
            weight=cell["weight"],
            prefill=cell["prefill"],
            decode=cell["decode"],
            concurrency=cell["concurrency"],
            sequence_length=cell["sequence_length"],
            global_batch_size=cell["global_batch_size"],
            per_device_batch_size=cell["per_device_batch_size"],
        )
    return protocol_id


def insert_candidate(
    conn: sqlite3.Connection,
    *,
    campaign_id: int,
    round_id: int | None,
    sha: str,
    tree_sha: str,
    patch_sha: str,
    short_innovation: str,
    innovation: str,
) -> int:
    """Insert a `Candidates` row and return its primary key."""
    cur = db.exec_query(
        conn,
        "insert_candidate",
        campaign_id=campaign_id,
        round=round_id,
        sha=sha,
        tree_sha=tree_sha,
        patch_sha=patch_sha,
        short_innovation=short_innovation,
        innovation=innovation,
    )
    return int(cur.lastrowid)


def get_campaign_for_run(
    conn: sqlite3.Connection,
    run_id: str,
    *,
    allow_closed: bool = False,
) -> sqlite3.Row:
    """Fetch the `Campaigns` row recorded for `run_id`."""
    cid = paths.get_active_campaign_id(run_id)
    if cid is None:
        raise constants.InvalidStateError(
            f"no campaign is active in run {run_id!r}; run `runtime.py hc campaign open` first"
        )
    row = db.exec_query(conn, "get_campaign_by_id", id=cid).fetchone()
    if row is None:
        raise constants.NotFoundError(
            f"active campaign {cid} recorded in run {run_id!r} does not exist in campaign.db"
        )
    if not allow_closed and row[
            "state"] == constants.CampaignState.CLOSED.value:
        raise constants.InvalidStateError(
            f"campaign {cid} is Closed (close_reason={row['close_reason']})")
    return row


def get_open_round(conn: sqlite3.Connection,
                   campaign_id: int) -> sqlite3.Row | None:
    """Return the currently `Open` round row for `campaign_id`, or None."""
    return db.exec_query(
        conn,
        "get_open_round",
        campaign_id=campaign_id,
        state=constants.RoundState.OPEN.value,
    ).fetchone()


def require_active_campaign(conn: sqlite3.Connection,
                            run_id: str) -> sqlite3.Row:
    """Return the active `Campaigns` row, requiring `state == Active` and a non-null `champion`."""
    campaign = get_campaign_for_run(conn, run_id)
    if campaign["state"] != constants.CampaignState.ACTIVE.value:
        raise constants.InvalidStateError(
            f"operation requires Active campaign, got {campaign['state']}")
    if campaign["champion"] is None:
        raise constants.InvalidStateError(
            f"campaign {campaign['id']} has no champion; run `runtime.py hc campaign set-baseline` first"
        )
    return campaign


def require_open_round(conn: sqlite3.Connection,
                       campaign_id: int) -> sqlite3.Row:
    """Return the `Open` round row for `campaign_id`, raising `InvalidStateError` if none."""
    rnd = get_open_round(conn, campaign_id)
    if rnd is None:
        raise constants.InvalidStateError(
            f"no open round in campaign {campaign_id}; run `runtime.py hc round open` first"
        )
    return rnd


def bind_telemetry(
    conn: sqlite3.Connection,
    telem: telemetry.TelemetryBuffer,
    campaign_id: int,
) -> None:
    """Populate `telem` campaign and open-round context if not already bound."""
    if telem.campaign_id != campaign_id:
        telem.campaign_id = campaign_id
        open_rnd = get_open_round(conn, campaign_id)
        telem.round_id = int(open_rnd["id"]) if open_rnd is not None else None


_PROTOCOL_CELL_KEYS = (
    "topology",
    "weight",
    "prefill",
    "decode",
    "concurrency",
    "sequence_length",
    "global_batch_size",
    "per_device_batch_size",
)


def serialize_protocol(
    protocol_row: sqlite3.Row,
    protocol_cells: Sequence[sqlite3.Row],
) -> dict[str, Any]:
    """Serialize a `Protocols` row + cells in `hc-protocol.json` schema shape."""
    gate = None
    if int(protocol_row["has_accuracy_gate"]):
        gate = {
            "metric": protocol_row["accuracy_gate_metric"],
            "comparator": protocol_row["accuracy_gate_comparator"],
            "threshold": float(protocol_row["accuracy_gate_threshold"]),
            "is_relative": bool(protocol_row["accuracy_gate_is_relative"]),
            "relative_to": protocol_row["accuracy_gate_relative_to"],
        }
    return {
        "workload_kind":
        protocol_row["workload_kind"],
        "primary_metric":
        protocol_row["primary_metric"],
        "compute_profile":
        protocol_row["compute_profile"],
        "primary_metric_unit":
        protocol_row["primary_metric_unit"],
        "primary_metric_direction":
        protocol_row["primary_metric_direction"],
        "primary_metric_statistic":
        protocol_row["primary_metric_statistic"],
        "measurement_cells": [{
            k: float(cell[k]) if k == "weight" else cell[k]
            for k in _PROTOCOL_CELL_KEYS
        } for cell in protocol_cells],
        "min_replicates":
        int(protocol_row["min_replicates"]),
        "min_win_percentage":
        float(protocol_row["min_win_percentage"]),
        "max_cell_regression_percentage":
        protocol_row["max_cell_regression_percentage"],
        "noise_floor_percentage":
        float(protocol_row["noise_floor_percentage"]),
        "max_rounds":
        protocol_row["max_rounds"],
        "max_barren_rounds":
        protocol_row["max_barren_rounds"],
        "target_improvement_percent":
        protocol_row["target_improvement_percent"],
        "accuracy_gate":
        gate,
        "execution_spec": {
            "image": protocol_row["exec_image"],
            "microbenchmark_target":
            protocol_row["exec_microbenchmark_target"],
            "base_server_args": protocol_row["exec_base_server_args"],
            "base_client_args": protocol_row["exec_base_client_args"],
            "base_eval_args": protocol_row["exec_base_eval_args"],
            "eval_recipe_args": protocol_row["exec_eval_recipe_args"],
        },
    }


def get_campaign_protocol(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    microbenchmark: bool = False,
    telem: telemetry.TelemetryBuffer,
) -> dict[str, Any]:
    """Implement `runtime.py hc campaign get-protocol [--microbenchmark]`."""
    started = not conn.in_transaction
    if started:
        conn.execute("BEGIN DEFERRED")
    try:
        campaign = get_campaign_for_run(conn, run_id, allow_closed=True)
        campaign_id = int(campaign["id"])
        bind_telemetry(conn, telem, campaign_id)
        if microbenchmark:
            raw_pid = campaign["microbenchmark_protocol"]
            if raw_pid is None:
                raise constants.NotFoundError(
                    f"campaign {campaign_id} has no microbenchmark protocol")
            protocol_id = int(raw_pid)
        else:
            protocol_id = int(campaign["protocol"])
        protocol_row, protocol_cells = load_protocol_and_cells(
            conn, protocol_id)
        return serialize_protocol(protocol_row, protocol_cells)
    finally:
        if started and conn.in_transaction:
            conn.execute("ROLLBACK")


def load_protocol_and_cells(
    conn: sqlite3.Connection,
    protocol_id: int,
) -> tuple[sqlite3.Row, list[sqlite3.Row]]:
    """Return `(protocol_row, protocol_cells)` for `protocol_id`."""
    protocol_row = db.exec_query(conn, "get_protocol_by_id",
                                 id=protocol_id).fetchone()
    if protocol_row is None:
        raise constants.NotFoundError(f"protocol {protocol_id} not found")
    protocol_cells = list(
        db.exec_query(
            conn,
            "list_protocol_cells",
            protocol_id=protocol_id,
        ).fetchall())
    return protocol_row, protocol_cells


def resolve_package_tag(
    run_id: str,
    explicit_package: str | None = None,
) -> str | None:
    """Resolve package tag from CLI override, `run.json`, env, or release metadata."""
    if explicit_package and explicit_package.strip():
        return explicit_package.strip()
    pkg = items.resolve_package(run_id).strip()
    if pkg:
        return pkg
    env_pkg = (os.environ.get("TPU_AGENT_SUITE_PACKAGE") or "").strip()
    if env_pkg:
        return env_pkg
    for meta_rel in ("tpu-agent-suite-build.json", "package.release.json",
                     "package/package.release.json"):
        rel_doc = jsonio.load_json_or_empty(_REPO_OR_PKG_ROOT / meta_rel)
        rel_name = str(
            rel_doc.get("source") or rel_doc.get("package")
            or rel_doc.get("name") or "").strip()
        rel_ver = str(rel_doc.get("version") or "").strip()
        if rel_name:
            return f"{rel_name}@{rel_ver}" if rel_ver else rel_name
    return None


def verify_contained_file(
    root: Path,
    rel_str: str,
    label: str,
    *,
    allow_root_symlink: bool = False,
) -> Path:
    """Verify `root / rel_str` resolves to a regular file inside `root` without internal symlinks.

    When `allow_root_symlink=True`, `root` itself may be a symlink to an
    existing directory; symlinks along `rel_str` beneath it remain forbidden.
    """
    if (not allow_root_symlink and root.is_symlink()) or not root.is_dir():
        kind = ("an existing directory"
                if allow_root_symlink else "an existing non-symlink directory")
        raise constants.ValidationError(f"{label} root must be {kind}: {root}")
    base_root = root.resolve() if allow_root_symlink else root
    try:
        rel = utils.safe_relative(rel_str, label)
        cand = utils.rooted(base_root, rel, label)
    except utils.TpuAgentSuiteError as exc:
        raise constants.ValidationError(str(exc)) from exc
    cur = base_root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise constants.ValidationError(
                f"symlink forbidden along {label}: {cur}")
        if not cur.exists():
            raise constants.ValidationError(f"{label} not found: {cand}")
    if not cand.is_file():
        raise constants.ValidationError(
            f"{label} must be a regular file, got: {cand}")
    return cand.resolve()


def _verify_workspace_file(workspace: Path, rel_str: str, label: str) -> Path:
    """Verify `workspace / rel_str` is a regular file inside `workspace` and outside `worktrees/`."""
    try:
        rel = utils.safe_relative(rel_str, label)
    except utils.TpuAgentSuiteError as exc:
        raise constants.ValidationError(str(exc)) from exc
    resolved = paths.verify_workspace_subpath(workspace,
                                              rel,
                                              label,
                                              allow_file=True)
    if not resolved.exists():
        raise constants.ValidationError(f"{label} not found: {resolved}")
    if not resolved.is_file():
        raise constants.ValidationError(
            f"{label} must be a regular file, got: {resolved}")
    return resolved


def resolve_package_hillclimber(
    run_id: str,
    explicit_package: str | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """Return `(assets_root, hc_framework_dir, hillclimber_cfg)` from build or repo manifest."""
    pkg_tag = resolve_package_tag(run_id, explicit_package)
    if pkg_tag:
        try:
            pkg_root = base_paths.get_installed_package_root(pkg_tag)
        except utils.TpuAgentSuiteError as exc:
            pkg_root = None
            explicit_clean = (explicit_package or "").strip()
            repo_manifest = jsonio.load_json_or_empty(
                _REPO_OR_PKG_ROOT / "package" / "package.release.json")
            repo_name = str(repo_manifest.get("name") or "").strip()
            if explicit_clean and utils.parse_package_tag(
                    explicit_clean)[0] != repo_name:
                raise constants.ValidationError(str(exc)) from exc
        if pkg_root is not None:
            build_doc = jsonio.load_json_or_empty(pkg_root /
                                                  "tpu-agent-suite-build.json")
            hc_cfg = build_doc.get("hillclimber")
            if not isinstance(hc_cfg, dict):
                raise constants.ValidationError(
                    f"installed package at {pkg_root} does not declare 'hillclimber' scripts"
                )
            hc_dir = pkg_root / "framework" / "hc"
            return pkg_root, (hc_dir if hc_dir.is_dir() else _HC_DIR), hc_cfg

    if (_REPO_OR_PKG_ROOT / "tpu-agent-suite-build.json").is_file():
        doc = jsonio.load_json_or_empty(_REPO_OR_PKG_ROOT /
                                        "tpu-agent-suite-build.json")
        assets_root = _REPO_OR_PKG_ROOT
    else:
        assets_root = _REPO_OR_PKG_ROOT / "package"
        doc = jsonio.load_json_or_empty(assets_root / "package.release.json")
    hc_cfg = doc.get("hillclimber")
    if not isinstance(hc_cfg, dict):
        raise constants.ValidationError(
            "active package manifest does not declare 'hillclimber' scripts")
    return assets_root, _HC_DIR, hc_cfg


def _require_inference_workload(protocol_cfg: dict[str, Any],
                                label: str) -> None:
    if protocol_cfg["workload_kind"] != constants.WorkloadKind.INFERENCE.value:
        raise constants.ValidationError(
            f"{label}: only workload_kind='inference' is currently supported")


def _resolve_campaign_scripts(
    *,
    engine: str,
    has_accuracy_gate: bool,
    run_id: str,
    package: str | None,
) -> tuple[dict[str, Path], Path, dict[str, Path]]:
    """Resolve canonical target scripts and host `e2e_sweep` scripts before DB writes."""
    pkg_root, hc_dir, hc_cfg = resolve_package_hillclimber(run_id, package)
    runner_src = (verify_contained_file(
        pkg_root,
        f"framework/hc/{TARGET_RUNNER_FILENAME}",
        TARGET_RUNNER_FILENAME,
        allow_root_symlink=True,
    ) if hc_dir == pkg_root / "framework" / "hc" else verify_contained_file(
        hc_dir, TARGET_RUNNER_FILENAME, TARGET_RUNNER_FILENAME))
    to_copy: dict[str, Path] = {
        TARGET_RUNNER_FILENAME: runner_src,
    }

    serving_map = hc_cfg.get("serving_scripts") or {}
    if engine not in serving_map:
        raise constants.ValidationError(
            f"engine {engine!r} is not supported by package hillclimber.serving_scripts"
        )
    to_copy[f"serve_{engine}.sh"] = verify_contained_file(
        pkg_root,
        serving_map[engine],
        f"hillclimber.serving_scripts[{engine!r}]",
        allow_root_symlink=True,
    )

    if engine == "vllm":
        to_copy["apply_vllm_patch.sh"] = verify_contained_file(
            pkg_root,
            str(hc_cfg.get("vllm_patch_applier") or ""),
            "hillclimber.vllm_patch_applier",
            allow_root_symlink=True,
        )

    if has_accuracy_gate:
        acc_map = hc_cfg.get("accuracy_scripts") or {}
        if engine not in acc_map:
            raise constants.ValidationError(
                f"accuracy_gate is not supported for engine {engine!r}: "
                "no entry in package hillclimber.accuracy_scripts")
        to_copy["eval_recipe.sh"] = verify_contained_file(
            pkg_root,
            acc_map[engine],
            f"hillclimber.accuracy_scripts[{engine!r}]",
            allow_root_symlink=True,
        )

    sweep_src = verify_contained_file(
        pkg_root,
        str(hc_cfg.get("e2e_sweep_script") or ""),
        "hillclimber.e2e_sweep_script",
        allow_root_symlink=True,
    )
    to_copy["serving_sweep.py"] = sweep_src
    companions: dict[str, Path] = {
        rel:
        verify_contained_file(
            pkg_root,
            rel,
            f"hillclimber.e2e_sweep_companions[{rel!r}]",
            allow_root_symlink=True,
        )
        for rel in hc_cfg.get("e2e_sweep_companions", ())
    }
    return to_copy, sweep_src, companions


def _resolve_microbenchmark_scripts(
    micro_cfg: dict[str, Any],
    *,
    workspace: Path,
    run_id: str,
    package: str | None,
    prefix: str,
) -> tuple[str, Path, Path | None]:
    """Resolve `microbenchmark_target` (plus `forward_run.py` for `.json` plans)."""
    _require_inference_workload(micro_cfg, prefix)
    target_rel: str = micro_cfg["execution_spec"]["microbenchmark_target"]
    target_src = _verify_workspace_file(workspace, target_rel,
                                        f"{prefix}.microbenchmark_target")
    runner_src: Path | None = None
    if target_rel.endswith(".json"):
        pkg_root, _, hc_cfg = resolve_package_hillclimber(run_id, package)
        runner_src = verify_contained_file(
            pkg_root,
            str(hc_cfg.get("microbenchmark_runner") or ""),
            "hillclimber.microbenchmark_runner",
            allow_root_symlink=True,
        )
    return target_rel, target_src, runner_src


def _copy_and_digest(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_file():
        shutil.copy2(src, dst)
    return utils.compute_digest(dst)


def _seal_campaign_scripts(
    campaign_id: int,
    *,
    to_copy: dict[str, Path],
    sweep_src: Path,
    companions: dict[str, Path],
) -> dict[str, str]:
    """Write canonical sealed scripts and `manifest.json` under `campaigns/<id>/scripts/`."""
    scripts_root = paths.get_campaign_scripts_dir(campaign_id)
    scripts_root.mkdir(parents=True, exist_ok=True)
    digests = {
        rel: _copy_and_digest(src, scripts_root / rel)
        for rel, src in to_copy.items()
    }
    manifest_doc = {
        "sealed_files": dict(digests),
        "e2e_sweep": {
            "source_path": str(sweep_src),
            "sha256": digests["serving_sweep.py"],
            "companions": {
                rel: {
                    "source_path": str(c_src),
                    "sha256": utils.compute_digest(c_src),
                }
                for rel, c_src in companions.items()
            },
        },
    }
    jsonio.write_json(scripts_root / SEALED_MANIFEST_FILENAME, manifest_doc)
    return digests


def _seal_microbenchmark_scripts(
    conn: sqlite3.Connection,
    *,
    campaign_id: int,
    protocol_id: int,
    target_rel: str,
    target_src: Path,
    runner_src: Path | None,
) -> dict[str, str]:
    """Seal `microbenchmark_target` (and `forward_run.py` if `.json`) and bind `Protocols`."""
    scripts_root = paths.get_campaign_scripts_dir(campaign_id)
    sealed_rel = f"microbenchmark_p{protocol_id}/{target_rel}"
    digests = {
        sealed_rel: _copy_and_digest(target_src, scripts_root / sealed_rel)
    }
    if runner_src is not None:
        digests["forward_run.py"] = _copy_and_digest(
            runner_src, scripts_root / "forward_run.py")
    db.exec_query(
        conn,
        "update_protocol_microbenchmark_target",
        target=sealed_rel,
        id=protocol_id,
    )
    manifest_path = scripts_root / SEALED_MANIFEST_FILENAME
    manifest_doc = jsonio.load_json_or_empty(manifest_path)
    sealed_files = dict(manifest_doc.get("sealed_files") or {})
    sealed_files.update(digests)
    manifest_doc["sealed_files"] = sealed_files
    jsonio.write_json(manifest_path, manifest_doc)
    return digests


def open_campaign(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    workspace: Path,
    campaign_config_path: Path,
    protocol_config_path: Path,
    code_dir: Path,
    initial_flags_path: Path | None = None,
    microbenchmark_protocol_path: Path | None = None,
    package: str | None = None,
    telem: telemetry.TelemetryBuffer,
) -> dict[str, Any]:
    """Implement `runtime.py hc campaign open`."""
    open_lock = paths.get_campaign_run_dir(run_id) / ".open.lock"
    with utils.path_lock(open_lock):
        existing_cid = paths.get_active_campaign_id(run_id)
        if existing_cid is not None:
            existing_row = db.exec_query(conn,
                                         "get_campaign_by_id",
                                         id=existing_cid).fetchone()
            if (existing_row is not None and existing_row["state"]
                    != constants.CampaignState.CLOSED.value):
                raise constants.InvalidStateError(
                    f"campaign {existing_cid} is already open in run {run_id!r} "
                    f"(state={existing_row['state']})")

        campaign_cfg = schemas.validate_campaign_config(
            schemas.load_json_object(campaign_config_path, "Campaign Config"))
        protocol_cfg = schemas.validate_protocol_config(
            schemas.load_json_object(protocol_config_path, "Protocol Config"),
            is_microbenchmark=False,
        )
        _require_inference_workload(protocol_cfg, "Protocol Config")
        micro_cfg = (schemas.validate_protocol_config(
            schemas.load_json_object(microbenchmark_protocol_path,
                                     "Microbenchmark Protocol Config"),
            is_microbenchmark=True,
        ) if microbenchmark_protocol_path is not None else None)

        base_server_args = protocol_cfg["execution_spec"]["base_server_args"]
        initial_flags: dict[str, Any] | None = None
        if initial_flags_path is not None:
            initial_flags = schemas.validate_flags_dict(
                schemas.load_json_object(initial_flags_path,
                                         "--initial-flags"),
                base_server_args=base_server_args,
            )

        to_copy, sweep_src, companions = _resolve_campaign_scripts(
            engine=campaign_cfg["engine"],
            has_accuracy_gate=protocol_cfg["accuracy_gate"] is not None,
            run_id=run_id,
            package=package,
        )
        micro_resolved = (_resolve_microbenchmark_scripts(
            micro_cfg,
            workspace=workspace,
            run_id=run_id,
            package=package,
            prefix="Microbenchmark Protocol Config.execution_spec",
        ) if micro_cfg is not None else None)

        git_ops.verify_init_worktree_inputs(code_dir, workspace)

        created_at = utils.utc_now_iso()
        created_campaign_root: Path | None = None
        script_digests: dict[str, str] = {}
        try:
            with db.transaction(conn):
                protocol_id = insert_protocol(conn, protocol_cfg)
                micro_id = (insert_protocol(conn, micro_cfg)
                            if micro_cfg is not None else None)

                # Deferred FK on initial_version lets us allocate campaign_id first,
                # initialize `campaigns/<campaign_id>/git/` and `scripts/`, insert
                # `initial_version`, and bind `Campaigns.initial_version` before COMMIT.
                cur_camp = db.exec_query(
                    conn,
                    "insert_campaign",
                    name=campaign_cfg["name"],
                    owner=campaign_cfg["owner"],
                    target_model=campaign_cfg["target_model"],
                    engine=campaign_cfg["engine"],
                    accelerator=campaign_cfg["accelerator"],
                    created_at=created_at,
                    protocol=protocol_id,
                    microbenchmark_protocol=micro_id,
                    state=constants.CampaignState.UNANCHORED.value,
                )
                campaign_id = int(cur_camp.lastrowid)
                created_campaign_root = paths.get_campaign_root(campaign_id)

                script_digests.update(
                    _seal_campaign_scripts(
                        campaign_id,
                        to_copy=to_copy,
                        sweep_src=sweep_src,
                        companions=companions,
                    ))
                if micro_id is not None and micro_resolved is not None:
                    target_rel, target_src, runner_src = micro_resolved
                    script_digests.update(
                        _seal_microbenchmark_scripts(
                            conn,
                            campaign_id=campaign_id,
                            protocol_id=micro_id,
                            target_rel=target_rel,
                            target_src=target_src,
                            runner_src=runner_src,
                        ))

                git_info = git_ops.init_campaign_repo(
                    campaign_id,
                    code_dir,
                    workspace,
                    initial_flags=initial_flags,
                    base_server_args=base_server_args,
                )

                initial_cand_id = insert_candidate(
                    conn,
                    campaign_id=campaign_id,
                    round_id=None,
                    sha=git_info["sha"],
                    tree_sha=git_info["tree_sha"],
                    patch_sha=git_info["patch_sha"],
                    short_innovation="Initial baseline model version",
                    innovation="Initial baseline model version",
                )
                db.exec_query(
                    conn,
                    "set_campaign_initial_version",
                    initial_version=initial_cand_id,
                    id=campaign_id,
                )
                git_ops.pin_candidate_ref(
                    campaign_id,
                    initial_cand_id,
                    git_info["sha"],
                )
        except BaseException:
            if created_campaign_root is not None and created_campaign_root.exists(
            ):
                shutil.rmtree(created_campaign_root, ignore_errors=True)
            raise

        paths.record_active_campaign(run_id, campaign_id)
    telem.campaign_id = campaign_id
    telem.round_id = None
    telem.record(
        "campaign.opened",
        campaign_id=campaign_id,
        protocol_id=protocol_id,
        microbenchmark_protocol_id=micro_id,
        initial_version=initial_cand_id,
        sha=git_info["sha"],
        code_prefix=git_info["code_prefix"],
        script_digests=script_digests,
    )
    return {
        "campaign_id": campaign_id,
        "state": constants.CampaignState.UNANCHORED.value,
        "protocol_id": protocol_id,
        "microbenchmark_protocol_id": micro_id,
        "initial_version": initial_cand_id,
        "sha": git_info["sha"],
        "code_prefix": git_info["code_prefix"],
        "script_digests": script_digests,
    }


def set_microbenchmark_protocol(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    workspace: Path,
    protocol_config_path: Path,
    package: str | None = None,
    telem: telemetry.TelemetryBuffer,
) -> dict[str, Any]:
    """Implement `runtime.py hc campaign set-microbenchmark-protocol`."""
    validated = schemas.validate_protocol_config(
        schemas.load_json_object(protocol_config_path,
                                 "Microbenchmark Protocol Config"),
        is_microbenchmark=True,
    )
    target_rel, target_src, runner_src = _resolve_microbenchmark_scripts(
        validated,
        workspace=workspace,
        run_id=run_id,
        package=package,
        prefix="Microbenchmark Protocol Config.execution_spec",
    )
    created_scope_dir: Path | None = None
    try:
        with db.transaction(conn):
            campaign = get_campaign_for_run(conn, run_id)
            campaign_id = int(campaign["id"])
            state = campaign["state"]
            if state not in (
                    constants.CampaignState.UNANCHORED.value,
                    constants.CampaignState.ACTIVE.value,
            ):
                raise constants.InvalidStateError(
                    f"campaign set-microbenchmark-protocol requires Unanchored or Active campaign, got {state}"
                )
            micro_job_row = db.exec_query(
                conn,
                "count_campaign_jobs_by_kind",
                campaign_id=campaign_id,
                kind=constants.JobKind.MICROBENCHMARK.value,
            ).fetchone()
            if micro_job_row is not None and int(micro_job_row["cnt"]) > 0:
                raise constants.InvalidStateError(
                    "microbenchmark_protocol is immutable once a Microbenchmark job has been submitted"
                )
            replaced_id = campaign["microbenchmark_protocol"]
            new_protocol_id = insert_protocol(conn, validated)
            created_scope_dir = (paths.get_campaign_scripts_dir(campaign_id) /
                                 f"microbenchmark_p{new_protocol_id}")
            script_digests = _seal_microbenchmark_scripts(
                conn,
                campaign_id=campaign_id,
                protocol_id=new_protocol_id,
                target_rel=target_rel,
                target_src=target_src,
                runner_src=runner_src,
            )
            db.exec_query(
                conn,
                "set_campaign_microbenchmark_protocol",
                protocol_id=new_protocol_id,
                id=campaign_id,
            )
    except BaseException:
        if created_scope_dir is not None and created_scope_dir.exists():
            shutil.rmtree(created_scope_dir, ignore_errors=True)
        raise

    bind_telemetry(conn, telem, campaign_id)
    telem.record(
        "campaign.microbenchmark_protocol_set",
        campaign_id=campaign_id,
        protocol_id=new_protocol_id,
        replaced_protocol_id=replaced_id,
        script_digests=script_digests,
    )
    return {
        "campaign_id": campaign_id,
        "microbenchmark_protocol_id": new_protocol_id,
        "replaced_protocol_id": replaced_id,
        "script_digests": script_digests,
    }


def block_campaign(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    reason: str,
    telem: telemetry.TelemetryBuffer,
) -> dict[str, Any]:
    """Implement `runtime.py hc campaign block <reason>`."""
    reason = schemas.require_text(reason, "block reason")

    with db.transaction(conn):
        campaign = get_campaign_for_run(conn, run_id)
        campaign_id = int(campaign["id"])
        state = campaign["state"]
        if state not in (
                constants.CampaignState.UNANCHORED.value,
                constants.CampaignState.ACTIVE.value,
        ):
            raise constants.InvalidStateError(
                f"cannot block campaign in state {state}")
        db.exec_query(
            conn,
            "update_campaign_block_state",
            state=constants.CampaignState.BLOCKED.value,
            block_reason=reason,
            id=campaign_id,
        )

    bind_telemetry(conn, telem, campaign_id)
    telem.record("campaign.blocked", campaign_id=campaign_id, reason=reason)
    return {
        "campaign_id": campaign_id,
        "state": constants.CampaignState.BLOCKED.value,
        "block_reason": reason,
    }


def unblock_campaign(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    telem: telemetry.TelemetryBuffer,
) -> dict[str, Any]:
    """Implement `runtime.py hc campaign unblock`."""
    with db.transaction(conn):
        campaign = get_campaign_for_run(conn, run_id)
        campaign_id = int(campaign["id"])
        if campaign["state"] != constants.CampaignState.BLOCKED.value:
            raise constants.InvalidStateError(
                f"campaign unblock requires Blocked campaign, got {campaign['state']}"
            )
        restored_state = (constants.CampaignState.ACTIVE.value
                          if campaign["entry_baseline"] is not None else
                          constants.CampaignState.UNANCHORED.value)
        db.exec_query(
            conn,
            "update_campaign_block_state",
            state=restored_state,
            block_reason=None,
            id=campaign_id,
        )

    bind_telemetry(conn, telem, campaign_id)
    telem.record("campaign.unblocked",
                 campaign_id=campaign_id,
                 state=restored_state)
    return {
        "campaign_id": campaign_id,
        "state": restored_state,
    }


def mark_campaign_closed(
    conn: sqlite3.Connection,
    *,
    campaign_id: int,
    close_reason: str,
) -> str:
    """CAS-transition `Campaigns.state` to `Closed` (must be called inside a transaction)."""
    closed_at = utils.utc_now_iso()
    cur = db.exec_query(
        conn,
        "close_campaign",
        state=constants.CampaignState.CLOSED.value,
        close_reason=close_reason,
        closed_at=closed_at,
        id=campaign_id,
    )
    if cur.rowcount != 1:
        raise constants.InvalidStateError(
            f"campaign {campaign_id} is already Closed")
    return closed_at


def finalize_campaign_close(
    conn: sqlite3.Connection,
    *,
    campaign_id: int,
    workspace: Path,
    run_id: str,
    close_reason: str,
    telem: telemetry.TelemetryBuffer,
    round_id: int | None = None,
    closed_at: str | None = None,
    package: str | None = None,
) -> tuple[str, list[str]]:
    """Mark `Campaigns` Closed first (unless already closed), cancel live jobs, and emit telemetry."""
    if closed_at is None:
        with db.transaction(conn):
            closed_at = mark_campaign_closed(conn,
                                             campaign_id=campaign_id,
                                             close_reason=close_reason)
    extra = {"round_id": round_id} if round_id is not None else {}
    telem.record(
        "campaign.closed",
        campaign_id=campaign_id,
        close_reason=close_reason,
        **extra,
    )
    # Flush committed close (and any prior round.closed / hypothesis.promoted)
    # before live cancellation so a cancellation failure cannot discard them.
    telem.flush()
    cancelled_jobs = cancel_dispatched_jobs(conn,
                                            campaign_id,
                                            workspace,
                                            run_id,
                                            telem,
                                            package=package)
    return closed_at, cancelled_jobs


def close_campaign(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    workspace: Path,
    package: str | None = None,
    abort: bool,
    telem: telemetry.TelemetryBuffer,
) -> dict[str, Any]:
    """Implement `runtime.py hc campaign close [--abort]`."""
    from framework.hc import jobs_ops

    campaign = get_campaign_for_run(conn, run_id)
    campaign_id = int(campaign["id"])
    bind_telemetry(conn, telem, campaign_id)

    jobs_ops.settle_campaign_jobs(
        conn,
        campaign_id=campaign_id,
        workspace=workspace,
        run_id=run_id,
        package=package,
        telem=telem,
    )

    close_reason = (constants.CloseReason.ABORTED.value
                    if abort else constants.CloseReason.MANUAL.value)
    closed_at, cancelled_jobs = finalize_campaign_close(
        conn,
        campaign_id=campaign_id,
        workspace=workspace,
        run_id=run_id,
        close_reason=close_reason,
        telem=telem,
        package=package,
    )
    return {
        "campaign_id": campaign_id,
        "state": constants.CampaignState.CLOSED.value,
        "close_reason": close_reason,
        "closed_at": closed_at,
        "cancelled_jobs": cancelled_jobs,
    }


def _validate_import_file(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise constants.ValidationError(
            f"{label} must be an existing non-symlink file: {path}")


def _stage_and_insert_imported_baseline(
    conn: sqlite3.Connection,
    *,
    campaign_id: int,
    initial_id: int,
    protocol_id: int,
    protocol_row: sqlite3.Row,
    protocol_cells: list[sqlite3.Row],
    summary_path: Path | None,
    accuracy_score: float | None,
    accuracy_summary_path: Path | None,
    telem: telemetry.TelemetryBuffer,
) -> tuple[Path | None, str | None]:
    """Stage imported baseline summaries and insert synthetic `Succeeded` rows.

    Returns `(created_import_dir, imported_acc_job_id)`. Runs inside the caller's
    DB transaction so any downstream verification failure rolls back cleanly.
    """
    from framework.hc import candidate_ops, metrics

    import_dir = paths.get_campaign_root(campaign_id) / "imported_baseline"
    created_import_dir: Path | None = None

    def _ensure_import_dir() -> Path:
        nonlocal created_import_dir
        if not import_dir.exists():
            import_dir.mkdir(parents=True, exist_ok=True)
            created_import_dir = import_dir
        return import_dir

    try:
        if summary_path is not None:
            sealed_summary = _ensure_import_dir() / "benchmark_summary.json"
            shutil.copy2(summary_path, sealed_summary)
            init_row = candidate_ops.get_campaign_candidate(
                conn, campaign_id, initial_id)
            init_flags = git_ops.read_flags_from_commit(
                campaign_id, str(init_row["sha"]))
            imp_e2e_job_id = (
                f"imported_e2e_c{campaign_id}_{uuid.uuid4().hex[:8]}")
            parsed_import = metrics.parse_benchmark_summary(
                job_id=imp_e2e_job_id,
                summary_path=sealed_summary,
                protocol_row=protocol_row,
                protocol_cells=protocol_cells,
                flags=init_flags,
            )
            summary_image = parsed_import.environment.get("image")
            expected_image = protocol_row["exec_image"]
            if (summary_image and expected_image
                    and str(summary_image) != str(expected_image)):
                raise constants.ValidationError(
                    f"imported benchmark summary image {summary_image!r} does not "
                    f"match protocol execution_spec.image {expected_image!r}")
            db.exec_query(
                conn,
                "insert_job",
                job_id=imp_e2e_job_id,
                round=None,
                candidate=initial_id,
                protocol=protocol_id,
                trial=IMPORTED_BASELINE_TRIAL,
                kind=constants.JobKind.E2E_BENCHMARK.value,
                baseline_candidate=None,
                baseline_measurement=None,
                accuracy_value=None,
                passed_accuracy=None,
                status=constants.JobStatus.SUCCEEDED.value,
            )
            metrics.record_pooled_measurement(
                conn,
                campaign_id=campaign_id,
                round_id=None,
                trial=IMPORTED_BASELINE_TRIAL,
                candidate_id=initial_id,
                protocol_row=protocol_row,
                protocol_cells=protocol_cells,
                parsed_jobs=[parsed_import],
                trigger_job_id=imp_e2e_job_id,
                telem=telem,
            )

        imp_acc_job_id: str | None = None
        imported_acc_val: float | None = None
        if accuracy_summary_path is not None:
            sealed_acc = _ensure_import_dir() / "accuracy_summary.json"
            shutil.copy2(accuracy_summary_path, sealed_acc)
            imp_acc_job_id = (
                f"imported_acc_c{campaign_id}_{uuid.uuid4().hex[:8]}")
            imported_acc_val = metrics.parse_accuracy_summary(
                job_id=imp_acc_job_id,
                summary_path=sealed_acc,
                metric_name=str(protocol_row["accuracy_gate_metric"]),
            )
        elif accuracy_score is not None:
            imp_acc_job_id = (
                f"imported_acc_c{campaign_id}_{uuid.uuid4().hex[:8]}")
            imported_acc_val = float(accuracy_score)

        if imp_acc_job_id is not None and imported_acc_val is not None:
            db.exec_query(
                conn,
                "insert_job",
                job_id=imp_acc_job_id,
                round=None,
                candidate=initial_id,
                protocol=protocol_id,
                trial=None,
                kind=constants.JobKind.ACCURACY.value,
                baseline_candidate=None,
                baseline_measurement=None,
                accuracy_value=imported_acc_val,
                passed_accuracy=None,
                status=constants.JobStatus.SUCCEEDED.value,
            )
    except BaseException:
        if created_import_dir is not None and created_import_dir.exists():
            shutil.rmtree(created_import_dir, ignore_errors=True)
        raise

    return created_import_dir, imp_acc_job_id


def set_campaign_baseline(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    workspace: Path,
    package: str | None = None,
    candidate_id: int,
    summary_path: Path | None = None,
    accuracy_score: float | None = None,
    accuracy_summary_path: Path | None = None,
    telem: telemetry.TelemetryBuffer,
) -> dict[str, Any]:
    """Implement `runtime.py hc campaign set-baseline <candidate ID>`."""
    from framework.hc import decisions, jobs_ops

    if accuracy_score is not None and accuracy_summary_path is not None:
        raise constants.ValidationError(
            "--accuracy-score and --accuracy-summary are mutually exclusive")
    if accuracy_score is not None and (isinstance(accuracy_score, bool)
                                       or not math.isfinite(accuracy_score)):
        raise constants.ValidationError(
            f"--accuracy-score must be a finite number, got {accuracy_score!r}"
        )
    if summary_path is not None:
        _validate_import_file(summary_path, "--summary")
    if accuracy_summary_path is not None:
        _validate_import_file(accuracy_summary_path, "--accuracy-summary")

    campaign = get_campaign_for_run(conn, run_id)
    campaign_id = int(campaign["id"])
    bind_telemetry(conn, telem, campaign_id)
    if campaign["state"] != constants.CampaignState.UNANCHORED.value:
        raise constants.InvalidStateError(
            f"campaign set-baseline is only allowed while Unanchored, got {campaign['state']}"
        )

    initial_id = int(campaign["initial_version"])
    if int(candidate_id) != initial_id:
        raise constants.ValidationError(
            f"campaign set-baseline must target initial_version ({initial_id}), got {candidate_id}"
        )

    jobs_ops.settle_campaign_jobs(
        conn,
        campaign_id=campaign_id,
        workspace=workspace,
        run_id=run_id,
        package=package,
        telem=telem,
    )

    created_import_dir: Path | None = None
    try:
        with db.transaction(conn):
            fresh = get_campaign_for_run(conn, run_id)
            if int(fresh["id"]) != campaign_id:
                raise constants.InvalidStateError(
                    f"active campaign for run {run_id!r} changed from {campaign_id} to {fresh['id']}"
                )
            if fresh["state"] != constants.CampaignState.UNANCHORED.value:
                raise constants.InvalidStateError(
                    f"campaign set-baseline is only allowed while Unanchored, got {fresh['state']}"
                )

            in_flight = db.exec_query(
                conn,
                "list_candidate_in_flight_e2e_or_accuracy_jobs",
                candidate_id=initial_id,
                e2e_kind=constants.JobKind.E2E_BENCHMARK.value,
                accuracy_kind=constants.JobKind.ACCURACY.value,
                status=constants.JobStatus.DISPATCHED.value,
            ).fetchall()
            if in_flight:
                ids = ", ".join(str(r["job_id"]) for r in in_flight)
                raise constants.InvalidStateError(
                    f"cannot set-baseline while jobs remain Dispatched: {ids}")

            protocol_id = int(fresh["protocol"])
            protocol_row, protocol_cells = load_protocol_and_cells(
                conn, protocol_id)
            assert int(protocol_row["has_accuracy_gate"]) == 1

            imp_acc_job_id: str | None = None
            if (summary_path is not None or accuracy_score is not None
                    or accuracy_summary_path is not None):
                created_import_dir, imp_acc_job_id = (
                    _stage_and_insert_imported_baseline(
                        conn,
                        campaign_id=campaign_id,
                        initial_id=initial_id,
                        protocol_id=protocol_id,
                        protocol_row=protocol_row,
                        protocol_cells=protocol_cells,
                        summary_path=summary_path,
                        accuracy_score=accuracy_score,
                        accuracy_summary_path=accuracy_summary_path,
                        telem=telem,
                    ))

            base_meas = db.exec_query(
                conn,
                "get_latest_subject_protocol_measurement",
                subject_id=initial_id,
                protocol_id=protocol_id,
            ).fetchone()
            if base_meas is None:
                raise constants.InvalidStateError(
                    f"initial_version ({initial_id}) has no Succeeded E2E_Benchmark Measurement"
                )
            baseline_mid = int(base_meas["id"])
            if not decisions.measurement_meets_min_replicates(
                    conn, baseline_mid, protocol_row, protocol_cells):
                raise constants.InvalidStateError(
                    f"initial_version E2E Measurement {baseline_mid} does not meet "
                    f"min_replicates={protocol_row['min_replicates']} on every protocol cell"
                )

            acc_jobs = db.exec_query(
                conn,
                "list_candidate_succeeded_accuracy_jobs",
                candidate_id=initial_id,
                protocol_id=protocol_id,
                kind=constants.JobKind.ACCURACY.value,
                status=constants.JobStatus.SUCCEEDED.value,
            ).fetchall()
            if not acc_jobs or acc_jobs[0]["accuracy_value"] is None:
                raise constants.InvalidStateError(
                    f"initial_version ({initial_id}) has no Succeeded Accuracy job"
                )
            latest_acc_val = float(acc_jobs[0]["accuracy_value"])

            relative_to_val = protocol_row["accuracy_gate_relative_to"]
            anchoring_relative = (bool(
                protocol_row["accuracy_gate_is_relative"])
                                  and relative_to_val is None)
            effective_protocol = dict(protocol_row)
            if anchoring_relative:
                relative_to_val = latest_acc_val
                effective_protocol["accuracy_gate_relative_to"] = (
                    relative_to_val)

            if decisions.evaluate_accuracy_gate(effective_protocol,
                                                latest_acc_val) is not True:
                raise constants.InvalidStateError(
                    f"initial_version accuracy ({latest_acc_val}) did not satisfy protocol.accuracy_gate"
                )

            if anchoring_relative:
                db.exec_query(
                    conn,
                    "set_protocol_accuracy_relative_to",
                    relative_to=relative_to_val,
                    id=protocol_id,
                )
                for aj in acc_jobs:
                    if aj["accuracy_value"] is not None:
                        passed_j = decisions.evaluate_accuracy_gate(
                            effective_protocol, float(aj["accuracy_value"]))
                        db.exec_query(
                            conn,
                            "set_job_passed_accuracy",
                            passed_accuracy=1 if passed_j else 0,
                            job_id=str(aj["job_id"]),
                        )
            elif imp_acc_job_id is not None:
                db.exec_query(
                    conn,
                    "set_job_passed_accuracy",
                    passed_accuracy=1,
                    job_id=imp_acc_job_id,
                )

            cur = db.exec_query(
                conn,
                "anchor_campaign_baseline",
                champion=initial_id,
                entry_baseline=baseline_mid,
                current_baseline=baseline_mid,
                state=constants.CampaignState.ACTIVE.value,
                id=campaign_id,
            )
            if cur.rowcount != 1:
                raise constants.InvalidStateError(
                    f"campaign {campaign_id} is no longer Unanchored")
    except BaseException:
        if created_import_dir is not None and created_import_dir.exists():
            shutil.rmtree(created_import_dir, ignore_errors=True)
        raise

    telem.campaign_id = campaign_id
    telem.round_id = None
    imported = {
        "benchmark_summary":
        str(summary_path.resolve()) if summary_path is not None else None,
        "accuracy_summary": (str(accuracy_summary_path.resolve())
                             if accuracy_summary_path is not None else None),
        "accuracy_score":
        float(accuracy_score) if accuracy_score is not None else None,
    }
    telem.record(
        "campaign.baseline_set",
        campaign_id=campaign_id,
        champion=initial_id,
        entry_baseline=baseline_mid,
        current_baseline=baseline_mid,
        accuracy_relative_to=relative_to_val,
        imported=imported,
    )
    return {
        "campaign_id": campaign_id,
        "state": constants.CampaignState.ACTIVE.value,
        "champion": initial_id,
        "entry_baseline": baseline_mid,
        "current_baseline": baseline_mid,
        "accuracy_relative_to": relative_to_val,
        "imported": imported,
    }
