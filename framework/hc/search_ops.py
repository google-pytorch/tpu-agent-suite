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
"""Dual-mode JSONL search commands for `runtime.py hc`."""

from __future__ import annotations

import enum
import json
import pathlib
import sqlite3
from typing import Any, TypeVar

from framework.hc import (candidate_ops, candidate_state, constants, db,
                          git_ops, headroom, hypothesis_ops, metrics,
                          status_ops, telemetry)

Path = pathlib.Path
_E = TypeVar("_E", bound=enum.StrEnum)


def _parse_opt_enum(enum_cls: type[_E], value: str | None,
                    label: str) -> _E | None:
    return (constants.parse_enum(enum_cls, value, label)
            if value is not None else None)


def truncate_prose(text: str | None) -> str | None:
    """Shorten prose without a `short_*` counterpart to <= `MAX_SHORT_LENGTH` chars + `[...]`."""
    if text is None or len(text) <= constants.MAX_SHORT_LENGTH:
        return text
    return text[:constants.MAX_SHORT_LENGTH] + constants.TRUNCATION_SUFFIX


def _require_campaign_row(
    conn: sqlite3.Connection,
    query_name: str,
    label: str,
    value: Any,
    campaign_id: int,
    **params: Any,
) -> None:
    if db.exec_query(conn, query_name, campaign_id=campaign_id,
                     **params).fetchone() is None:
        shown = repr(value) if isinstance(value, str) else value
        raise constants.NotFoundError(
            f"{label} {shown} not found in campaign {campaign_id}")


def _group_rows(
    conn: sqlite3.Connection,
    query_name: str,
    ids_json: str,
    key: str,
) -> dict[int, list[sqlite3.Row]]:
    grouped: dict[int, list[sqlite3.Row]] = {}
    for row in db.exec_query(conn, query_name, ids_json=ids_json).fetchall():
        grouped.setdefault(int(row[key]), []).append(row)
    return grouped


def _parse_canonical_op_filter(raw: str,
                               label: str = "--target-canonical-op"
                               ) -> tuple[str, str]:
    if ":" not in raw:
        raise constants.ValidationError(
            f"{label} must have format 'layer_kind:operator', got {raw!r}")
    lk, op = (part.strip() for part in raw.split(":", 1))
    if not lk or not op:
        raise constants.ValidationError(
            f"{label} must have non-empty layer_kind and operator, got {raw!r}"
        )
    return lk, op


def _parse_endpoint_spec(raw: str,
                         label: str) -> tuple[str | None, str | None]:
    stripped = raw.strip()
    if not stripped or stripped.lower() in ("null", "none"):
        return None, None
    return _parse_canonical_op_filter(stripped, f"{label} endpoint")


def _clean_non_empty(value: str | None, flag: str) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        raise constants.ValidationError(f"{flag} must be a non-empty string")
    return cleaned


def _parse_relayout_edge_filter(
    raw: str,
) -> tuple[tuple[str | None, str | None], tuple[str | None, str | None]]:
    if "->" not in raw:
        raise constants.ValidationError(
            f"--target-relayout-edge must have format 'producer->consumer', got {raw!r}"
        )
    prod_raw, cons_raw = raw.split("->", 1)
    prod = _parse_endpoint_spec(prod_raw, "producer")
    cons = _parse_endpoint_spec(cons_raw, "consumer")
    if prod == (None, None) and cons == (None, None):
        raise constants.ValidationError(
            "--target-relayout-edge must specify at least one non-null endpoint"
        )
    return prod, cons


def _serialize_review(row: sqlite3.Row, *, broad: bool) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "id":
        int(row["id"]),
        "candidate":
        row["candidate"],
        "hypothesis":
        row["hypothesis"],
        "human_authored":
        bool(row["human_authored"]),
        "reviewer":
        row["reviewer"],
        "approval":
        row["approval"],
        "conditions":
        (truncate_prose(row["conditions"]) if broad else row["conditions"]),
        "short_comments":
        row["short_comments"],
    }
    if not broad:
        doc["comments"] = row["comments"]
    return doc


def search_hypotheses(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    workspace: Path,
    package: str | None = None,
    hypothesis_id: int | None = None,
    round_created: int | None = None,
    lever_kind: str | None = None,
    target_scope: str | None = None,
    target_canonical_op: str | None = None,
    target_relayout_edge: str | None = None,
    state: str | None = None,
    roofline_path: Path | None = None,
    profile_path: Path | None = None,
    telem: telemetry.TelemetryBuffer,
) -> list[dict[str, Any]]:
    """Implement `runtime.py hc hypothesis search`."""
    if (roofline_path is not None) != (profile_path is not None):
        raise constants.ValidationError(
            "--roofline and --profile must be supplied together")
    lever_val = _parse_opt_enum(constants.LeverKind, lever_kind, "lever_kind")
    scope_val = _parse_opt_enum(constants.TargetScope, target_scope,
                                "target_scope")
    state_val = _parse_opt_enum(constants.HypothesisState, state, "state")
    op_filter = (_parse_canonical_op_filter(target_canonical_op)
                 if target_canonical_op is not None else None)
    edge_filter = (_parse_relayout_edge_filter(target_relayout_edge)
                   if target_relayout_edge is not None else None)
    profile_regimes = (headroom.load_profile_regimes(
        roofline_path, profile_path) if roofline_path is not None
                       and profile_path is not None else None)

    with status_ops.read_campaign_snapshot(
            conn,
            run_id=run_id,
            workspace=workspace,
            package=package,
            telem=telem,
    ) as campaign:
        campaign_id = int(campaign["id"])
        main_rows = db.exec_query(
            conn,
            "search_hypotheses",
            campaign_id=campaign_id,
            hypothesis_id=hypothesis_id,
            round_created=round_created,
            lever_kind=lever_val,
            target_scope=scope_val,
            state=state_val,
            op_layer_kind=op_filter[0] if op_filter is not None else None,
            op_operator=op_filter[1] if op_filter is not None else None,
            has_edge_filter=1 if edge_filter is not None else 0,
            edge_prod_lk=edge_filter[0][0]
            if edge_filter is not None else None,
            edge_prod_op=edge_filter[0][1]
            if edge_filter is not None else None,
            edge_cons_lk=edge_filter[1][0]
            if edge_filter is not None else None,
            edge_cons_op=edge_filter[1][1]
            if edge_filter is not None else None,
        ).fetchall()
        if not main_rows:
            if hypothesis_id is not None:
                hypothesis_ops.get_campaign_hypothesis(conn, campaign_id,
                                                       hypothesis_id)
            if round_created is not None:
                _require_campaign_row(conn,
                                      "get_campaign_round",
                                      "round",
                                      round_created,
                                      campaign_id,
                                      round_id=round_created)
            return []

        broad = len(main_rows) > 1
        ids_json = json.dumps([int(r["id"]) for r in main_rows])
        ops_by_hid = _group_rows(conn, "list_hypothesis_canonical_ops_for_ids",
                                 ids_json, "hypothesis_id")
        edges_by_hid = _group_rows(conn,
                                   "list_hypothesis_relayout_edges_for_ids",
                                   ids_json, "hypothesis_id")
        ev_by_hid = _group_rows(conn, "list_hypothesis_evidence_for_ids",
                                ids_json, "hypothesis_id")
        refs_by_hid = _group_rows(conn, "list_hypothesis_code_refs_for_ids",
                                  ids_json, "hypothesis_id")
        impls_by_hid = _group_rows(
            conn, "list_hypothesis_candidates_for_hypotheses", ids_json,
            "hypothesis_id")
        revs_by_hid = _group_rows(conn, "list_reviews_for_hypotheses",
                                  ids_json, "hypothesis")

    results: list[dict[str, Any]] = []
    for hrow in main_rows:
        hid = int(hrow["id"])
        doc: dict[str, Any] = {
            "id":
            hid,
            "round_created":
            int(hrow["round_created"]),
            "lever_kind":
            hrow["lever_kind"],
            "target_scope":
            hrow["target_scope"],
            "target_canonical_ops": [{
                "layer_kind": r["layer_kind"],
                "operator": r["operator"],
            } for r in ops_by_hid.get(hid, ())],
            "target_relayout_edges": [{
                "producer": ({
                    "layer_kind": r["producer_layer_kind"],
                    "operator": r["producer_operator"],
                } if r["producer_operator"] is not None else None),
                "consumer": ({
                    "layer_kind": r["consumer_layer_kind"],
                    "operator": r["consumer_operator"],
                } if r["consumer_operator"] is not None else None),
            } for r in edges_by_hid.get(hid, ())],
            "short_claim":
            hrow["short_claim"],
        }
        if not broad:
            doc["claim"] = hrow["claim"]
        doc["evidence"] = [{
            "source_type":
            r["source_type"],
            "locator":
            r["locator"],
            "summary":
            (truncate_prose(r["summary"]) if broad else r["summary"]),
        } for r in ev_by_hid.get(hid, ())]
        doc["target_code_refs"] = [
            str(r["code_ref"]) for r in refs_by_hid.get(hid, ())
        ]
        doc["implementations"] = [
            int(r["candidate_id"]) for r in impls_by_hid.get(hid, ())
        ]
        doc["refutation_reason"] = (truncate_prose(hrow["refutation_reason"])
                                    if broad else hrow["refutation_reason"])
        doc["state"] = hrow["state"]
        doc["reviews"] = [
            _serialize_review(r, broad=broad)
            for r in revs_by_hid.get(hid, ())
        ]
        doc["headroom"] = (
            headroom.evaluate_hypothesis_headroom(doc, profile_regimes)
            if profile_regimes is not None else {
                "headroom_status": constants.HeadroomStatus.UNPROFILED.value,
                "e2e_ceiling_pct": None,
                "regimes": [],
            })
        results.append(doc)
    return results


def search_candidates(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    workspace: Path,
    package: str | None = None,
    candidate_id: int | None = None,
    round_created: int | None = None,
    benchmark_state: str | None = None,
    accuracy_state: str | None = None,
    baseline_measurement: int | None = None,
    diff_base: str | None = None,
    telem: telemetry.TelemetryBuffer,
) -> list[dict[str, Any]]:
    """Implement `runtime.py hc candidate search`."""
    bench_filter = _parse_opt_enum(constants.BenchmarkState, benchmark_state,
                                   "benchmark_state")
    acc_filter = _parse_opt_enum(constants.AccuracyState, accuracy_state,
                                 "accuracy_state")
    diff_base_enum = (_parse_opt_enum(constants.DiffBase, diff_base,
                                      "diff_base")
                      or constants.DiffBase.INITIAL)
    if diff_base is not None and candidate_id is None:
        raise constants.ValidationError(
            "--diff-base is only valid with --id <candidate_id>")

    with status_ops.read_campaign_snapshot(
            conn,
            run_id=run_id,
            workspace=workspace,
            package=package,
            telem=telem,
    ) as campaign:
        campaign_id = int(campaign["id"])

        if (candidate_id is not None
                and diff_base_enum == constants.DiffBase.CHAMPION
                and campaign["champion"] is None):
            raise constants.InvalidStateError(
                "--diff-base champion requires an anchored champion")

        rows = db.exec_query(
            conn,
            "search_candidates",
            campaign_id=campaign_id,
            candidate_id=candidate_id,
            round_created=round_created,
        ).fetchall()
        if not rows:
            if candidate_id is not None:
                candidate_ops.get_campaign_candidate(conn, campaign_id,
                                                     candidate_id)
            if round_created is not None:
                _require_campaign_row(conn,
                                      "get_campaign_round",
                                      "round",
                                      round_created,
                                      campaign_id,
                                      round_id=round_created)
            if baseline_measurement is not None:
                candidate_state.resolve_reference_baseline(
                    conn, campaign, baseline_measurement)
            return []

        matched: list[tuple[sqlite3.Row, constants.BenchmarkState,
                            constants.AccuracyState, int]] = []
        for row in rows:
            b_state, a_state, prior_cnt = (
                candidate_state.compute_candidate_state_and_prior_decisions(
                    conn,
                    campaign_row=campaign,
                    candidate_row=row,
                    baseline_measurement_override=baseline_measurement,
                ))
            if bench_filter is not None and b_state != bench_filter:
                continue
            if acc_filter is not None and a_state != acc_filter:
                continue
            matched.append((row, b_state, a_state, prior_cnt))

        if not matched:
            return []

        broad = len(matched) > 1
        ids_json = json.dumps([int(r["id"]) for r, _, _, _ in matched])
        parents_by_cid = _group_rows(conn, "list_candidate_parents_for_ids",
                                     ids_json, "candidate_id")
        hyps_by_cid = _group_rows(conn,
                                  "list_hypothesis_candidates_for_candidates",
                                  ids_json, "candidate_id")

        diff_base_sha: str | None = None
        if candidate_id is not None:
            base_cid = (int(campaign["champion"])
                        if diff_base_enum == constants.DiffBase.CHAMPION else
                        int(campaign["initial_version"]))
            diff_base_sha = str(
                candidate_ops.get_campaign_candidate(conn, campaign_id,
                                                     base_cid)["sha"])

    results: list[dict[str, Any]] = []
    for row, b_state, a_state, prior_cnt in matched:
        cid = int(row["id"])
        doc: dict[str, Any] = {
            "id":
            cid,
            "round":
            row["round"],
            "sha":
            row["sha"],
            "tree_sha":
            row["tree_sha"],
            "patch_sha":
            row["patch_sha"],
            "parents":
            [int(r["parent_id"]) for r in parents_by_cid.get(cid, ())],
            "hypotheses":
            [int(r["hypothesis_id"]) for r in hyps_by_cid.get(cid, ())],
            "short_innovation":
            row["short_innovation"],
        }
        if not broad:
            doc["innovation"] = row["innovation"]
        doc["superseded_by"] = row["superseded_by"]
        doc["abandoned_reason"] = (truncate_prose(row["abandoned_reason"])
                                   if broad else row["abandoned_reason"])
        doc["benchmark_state"] = b_state.value
        doc["accuracy_state"] = a_state.value
        doc["prior_decisions_count"] = prior_cnt

        if candidate_id is not None and diff_base_sha is not None:
            code_diff, flags_diff = git_ops.compute_candidate_diffs(
                campaign_id, diff_base_sha, str(row["sha"]))
            doc["diff_base"] = diff_base_enum.value
            doc["code_diff"] = code_diff
            doc["flags_diff"] = flags_diff
            doc["flags"] = git_ops.read_flags_from_commit(
                campaign_id, str(row["sha"]))
        results.append(doc)
    return results


def search_measurements(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    workspace: Path,
    package: str | None = None,
    measurement_id: int | None = None,
    candidate_id: int | None = None,
    trial: str | None = None,
    telem: telemetry.TelemetryBuffer,
) -> list[dict[str, Any]]:
    """Implement `runtime.py hc measurement search`."""
    trial_clean = _clean_non_empty(trial, "--trial")

    with status_ops.read_campaign_snapshot(
            conn,
            run_id=run_id,
            workspace=workspace,
            package=package,
            telem=telem,
    ) as campaign:
        campaign_id = int(campaign["id"])

        rows = db.exec_query(
            conn,
            "search_measurements",
            campaign_id=campaign_id,
            measurement_id=measurement_id,
            candidate_id=candidate_id,
            trial=trial_clean,
        ).fetchall()
        if not rows:
            if measurement_id is not None:
                _require_campaign_row(conn,
                                      "get_campaign_measurement",
                                      "measurement",
                                      measurement_id,
                                      campaign_id,
                                      measurement_id=measurement_id)
            if candidate_id is not None:
                candidate_ops.get_campaign_candidate(conn, campaign_id,
                                                     candidate_id)
            return []

        ids_json = json.dumps([int(r["id"]) for r in rows])
        artifacts_by_mid = _group_rows(conn,
                                       "list_measurement_artifacts_for_ids",
                                       ids_json, "measurement_id")
        jobs_by_mid = _group_rows(conn, "list_measurement_jobs_for_ids",
                                  ids_json, "measurement_id")
        metrics_by_mid = _group_rows(conn, "list_measurement_metrics_for_ids",
                                     ids_json, "measurement_id")

    results: list[dict[str, Any]] = []
    for mrow in rows:
        mid = int(mrow["id"])
        metrics_map: dict[str, dict[str, dict[str, Any]]] = {}
        for mm in metrics_by_mid.get(mid, ()):
            metrics_map.setdefault(str(mm["cell_id"]),
                                   {})[str(mm["metric_name"])] = {
                                       "value": float(mm["value"]),
                                       "n": int(mm["n"]),
                                       "stdev": mm["stdev"],
                                       "min": mm["min_val"],
                                       "max": mm["max_val"],
                                   }
        results.append({
            "id":
            mid,
            "trial":
            mrow["trial"],
            "subject":
            int(mrow["subject"]),
            "protocol":
            int(mrow["protocol"]),
            "environment": {
                f: mrow[f"env_{f}"]
                for f in metrics.ENVIRONMENT_FIELDS
            },
            "artifacts":
            [str(r["artifact_path"]) for r in artifacts_by_mid.get(mid, ())],
            "job_ids": [str(r["job_id"]) for r in jobs_by_mid.get(mid, ())],
            "metrics":
            metrics_map,
        })
    return results


def search_decisions(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    workspace: Path,
    package: str | None = None,
    decision_id: int | None = None,
    candidate_id: int | None = None,
    round_id: int | None = None,
    telem: telemetry.TelemetryBuffer,
) -> list[dict[str, Any]]:
    """Implement `runtime.py hc decision search`."""
    with status_ops.read_campaign_snapshot(
            conn,
            run_id=run_id,
            workspace=workspace,
            package=package,
            telem=telem,
    ) as campaign:
        campaign_id = int(campaign["id"])

        rows = db.exec_query(
            conn,
            "search_decisions",
            campaign_id=campaign_id,
            decision_id=decision_id,
            candidate_id=candidate_id,
            round_id=round_id,
        ).fetchall()
        if not rows:
            if decision_id is not None:
                _require_campaign_row(conn,
                                      "search_decisions",
                                      "decision",
                                      decision_id,
                                      campaign_id,
                                      decision_id=decision_id,
                                      candidate_id=None,
                                      round_id=None)
            if candidate_id is not None:
                candidate_ops.get_campaign_candidate(conn, campaign_id,
                                                     candidate_id)
            if round_id is not None:
                _require_campaign_row(conn,
                                      "get_campaign_round",
                                      "round",
                                      round_id,
                                      campaign_id,
                                      round_id=round_id)
            return []
    return [{
        "id": int(r["id"]),
        "round": r["round"],
        "is_e2e": bool(r["is_e2e"]),
        "subject_measurement": int(r["subject_measurement"]),
        "reference_measurement": int(r["reference_measurement"]),
        "verdict": r["verdict"],
        "reason": r["reason"],
    } for r in rows]


def search_jobs(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    workspace: Path,
    package: str | None = None,
    job_id: str | None = None,
    candidate_id: int | None = None,
    trial: str | None = None,
    kind: str | None = None,
    status: str | None = None,
    telem: telemetry.TelemetryBuffer,
) -> list[dict[str, Any]]:
    """Implement `runtime.py hc job search`."""
    job_id_clean = _clean_non_empty(job_id, "--id")
    trial_clean = _clean_non_empty(trial, "--trial")
    kind_val = _parse_opt_enum(constants.JobKind, kind, "kind")
    status_val = _parse_opt_enum(constants.JobStatus, status, "status")

    with status_ops.read_campaign_snapshot(
            conn,
            run_id=run_id,
            workspace=workspace,
            package=package,
            telem=telem,
    ) as campaign:
        campaign_id = int(campaign["id"])

        rows = db.exec_query(
            conn,
            "search_jobs",
            campaign_id=campaign_id,
            job_id=job_id_clean,
            candidate_id=candidate_id,
            trial=trial_clean,
            kind=kind_val,
            status=status_val,
        ).fetchall()
        if not rows:
            if job_id_clean is not None:
                _require_campaign_row(conn,
                                      "get_campaign_job",
                                      "job",
                                      job_id_clean,
                                      campaign_id,
                                      job_id=job_id_clean)
            if candidate_id is not None:
                candidate_ops.get_campaign_candidate(conn, campaign_id,
                                                     candidate_id)
            return []
    return [{
        "job_id":
        r["job_id"],
        "round":
        r["round"],
        "candidate":
        int(r["candidate"]),
        "protocol":
        int(r["protocol"]),
        "trial":
        r["trial"],
        "kind":
        r["kind"],
        "measurement":
        r["measurement"],
        "baseline_candidate":
        r["baseline_candidate"],
        "baseline_measurement":
        r["baseline_measurement"],
        "accuracy_value":
        r["accuracy_value"],
        "passed_accuracy":
        (None if r["passed_accuracy"] is None else bool(r["passed_accuracy"])),
        "status":
        r["status"],
    } for r in rows]


def search_reviews(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    workspace: Path,
    package: str | None = None,
    review_id: int | None = None,
    candidate_id: int | None = None,
    hypothesis_id: int | None = None,
    telem: telemetry.TelemetryBuffer,
) -> list[dict[str, Any]]:
    """Implement `runtime.py hc review search`."""
    if candidate_id is not None and hypothesis_id is not None:
        raise constants.ValidationError(
            "--candidate and --hypothesis cannot both be passed to review search"
        )

    with status_ops.read_campaign_snapshot(
            conn,
            run_id=run_id,
            workspace=workspace,
            package=package,
            telem=telem,
    ) as campaign:
        campaign_id = int(campaign["id"])

        rows = db.exec_query(
            conn,
            "search_reviews",
            campaign_id=campaign_id,
            review_id=review_id,
            candidate_id=candidate_id,
            hypothesis_id=hypothesis_id,
        ).fetchall()
        if not rows:
            if review_id is not None:
                _require_campaign_row(conn,
                                      "search_reviews",
                                      "review",
                                      review_id,
                                      campaign_id,
                                      review_id=review_id,
                                      candidate_id=None,
                                      hypothesis_id=None)
            if candidate_id is not None:
                candidate_ops.get_campaign_candidate(conn, campaign_id,
                                                     candidate_id)
            if hypothesis_id is not None:
                hypothesis_ops.get_campaign_hypothesis(conn, campaign_id,
                                                       hypothesis_id)
            return []
    broad = len(rows) > 1
    return [_serialize_review(r, broad=broad) for r in rows]
