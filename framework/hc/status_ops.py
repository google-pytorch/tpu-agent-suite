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
"""Campaign status summary (`runtime.py hc status`) and shared read-command setup."""

from __future__ import annotations

import contextlib
import pathlib
import sqlite3
from typing import Any, Iterator, Sequence

from framework.hc import (campaign_ops, candidate_ops, constants, db,
                          decisions, jobs_ops, paths, telemetry)

Path = pathlib.Path


@contextlib.contextmanager
def read_campaign_snapshot(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    workspace: Path,
    package: str | None,
    telem: telemetry.TelemetryBuffer,
) -> Iterator[sqlite3.Row]:
    """Settle jobs, then yield a reloaded campaign row inside a `BEGIN DEFERRED` WAL snapshot."""
    campaign = campaign_ops.get_campaign_for_run(conn,
                                                 run_id,
                                                 allow_closed=True)
    campaign_id = int(campaign["id"])
    campaign_ops.bind_telemetry(conn, telem, campaign_id)
    if campaign["state"] != constants.CampaignState.CLOSED.value:
        jobs_ops.settle_campaign_jobs(
            conn,
            campaign_id=campaign_id,
            workspace=workspace,
            run_id=run_id,
            package=package,
            telem=telem,
        )
    started = not conn.in_transaction
    if started:
        conn.execute("BEGIN DEFERRED")
    try:
        # First SELECT inside BEGIN DEFERRED pins the WAL read snapshot;
        # query by `campaign_id` directly so the snapshot matches the settled campaign and `telem`.
        row = db.exec_query(conn, "get_campaign_by_id",
                            id=campaign_id).fetchone()
        if row is None:
            raise constants.NotFoundError(f"campaign {campaign_id} not found")
        yield row
    finally:
        if started and conn.in_transaction:
            conn.execute("ROLLBACK")


def _serialize_protocol_summary(
    protocol_row: sqlite3.Row,
    protocol_cells: Sequence[sqlite3.Row],
) -> dict[str, Any]:
    gate = None
    if int(protocol_row["has_accuracy_gate"]):
        gate = {
            "metric": protocol_row["accuracy_gate_metric"],
            "comparator": protocol_row["accuracy_gate_comparator"],
            "threshold": protocol_row["accuracy_gate_threshold"],
            "is_relative": bool(protocol_row["accuracy_gate_is_relative"]),
            "relative_to": protocol_row["accuracy_gate_relative_to"],
        }
    return {
        "id":
        int(protocol_row["id"]),
        "workload_kind":
        protocol_row["workload_kind"],
        "compute_profile":
        protocol_row["compute_profile"],
        "primary_metric":
        protocol_row["primary_metric"],
        "primary_metric_unit":
        protocol_row["primary_metric_unit"],
        "primary_metric_direction":
        protocol_row["primary_metric_direction"],
        "primary_metric_statistic":
        protocol_row["primary_metric_statistic"],
        "measurement_cells": [{
            k: cell[k]
            for k in cell.keys() if k != "protocol_id"
        } for cell in protocol_cells],
        "min_replicates":
        int(protocol_row["min_replicates"]),
        "min_win_percentage":
        float(protocol_row["min_win_percentage"]),
        "max_cell_regression_percentage":
        protocol_row["max_cell_regression_percentage"],
        "noise_floor_percentage":
        float(protocol_row["noise_floor_percentage"]),
        "accuracy_gate":
        gate,
    }


def _collect_status(
    conn: sqlite3.Connection,
    campaign: sqlite3.Row,
) -> dict[str, Any]:
    """Build the status payload for `campaign` using read-only queries."""
    campaign_id = int(campaign["id"])
    open_rnd = campaign_ops.get_open_round(conn, campaign_id)
    open_round_id = int(open_rnd["id"]) if open_rnd is not None else None

    champion_info: dict[str, Any] | None = None
    if campaign["champion"] is not None:
        crow = candidate_ops.get_campaign_candidate(conn, campaign_id,
                                                    int(campaign["champion"]))
        champion_info = {
            "id": int(crow["id"]),
            "sha": crow["sha"],
            "short_innovation": crow["short_innovation"],
            "innovation": crow["innovation"],
        }

    protocol_row, protocol_cells = campaign_ops.load_protocol_and_cells(
        conn, int(campaign["protocol"]))
    closed_rounds_cnt = int(
        db.exec_query(
            conn,
            "count_closed_rounds",
            campaign_id=campaign_id,
            open_state=constants.RoundState.OPEN.value,
        ).fetchone()["cnt"])

    imp_pct: float | None = None
    if (campaign["entry_baseline"] is not None
            and campaign["current_baseline"] is not None):
        if int(campaign["current_baseline"]) == int(
                campaign["entry_baseline"]):
            imp_pct = 0.0
        else:
            imp_pct = decisions.compute_improvement_pct(
                conn,
                protocol_row,
                protocol_cells,
                int(campaign["current_baseline"]),
                int(campaign["entry_baseline"]),
            )

    open_hyps = db.exec_query(
        conn,
        "list_open_hypotheses",
        campaign_id=campaign_id,
        open_state=constants.HypothesisState.OPEN.value,
    ).fetchall()

    return {
        "campaign_id":
        campaign_id,
        "campaign_name":
        campaign["name"],
        "campaign_state":
        campaign["state"],
        "block_reason":
        campaign["block_reason"],
        "close_reason":
        campaign["close_reason"],
        "open_round_id":
        open_round_id,
        "champion":
        champion_info,
        "stopping_rule_progress": {
            "rounds_completed":
            closed_rounds_cnt,
            "max_rounds":
            protocol_row["max_rounds"],
            "num_consecutive_barren_rounds":
            int(campaign["num_consecutive_barren_rounds"]),
            "max_barren_rounds":
            protocol_row["max_barren_rounds"],
            "improvement_percent":
            imp_pct,
            "target_improvement_percent":
            protocol_row["target_improvement_percent"],
            "entry_baseline":
            campaign["entry_baseline"],
            "current_baseline":
            campaign["current_baseline"],
        },
        "open_hypotheses": [{
            "id": int(h["id"]),
            "lever_kind": h["lever_kind"],
            "target_scope": h["target_scope"],
            "short_claim": h["short_claim"],
        } for h in open_hyps],
        "protocol":
        _serialize_protocol_summary(protocol_row, protocol_cells),
        "microbenchmark_protocol_id":
        campaign["microbenchmark_protocol"],
    }


def get_status(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    workspace: Path,
    package: str | None = None,
    telem: telemetry.TelemetryBuffer,
) -> dict[str, Any]:
    """Implement `runtime.py hc status`."""
    with read_campaign_snapshot(
            conn,
            run_id=run_id,
            workspace=workspace,
            package=package,
            telem=telem,
    ) as campaign:
        return _collect_status(conn, campaign)


def get_status_readonly(
    conn: sqlite3.Connection,
    *,
    run_id: str,
) -> dict[str, Any] | None:
    """Read campaign status for `run_id` without settling jobs or writing."""
    cid = paths.get_active_campaign_id(run_id)
    if cid is None:
        return None
    started = not conn.in_transaction
    if started:
        conn.execute("BEGIN DEFERRED")
    try:
        campaign = db.exec_query(conn, "get_campaign_by_id", id=cid).fetchone()
        if campaign is None:
            return None
        return _collect_status(conn, campaign)
    finally:
        if started and conn.in_transaction:
            conn.execute("ROLLBACK")
