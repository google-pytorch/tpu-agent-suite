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
"""Round lifecycle operations for `runtime.py hc`."""

from __future__ import annotations

import json
import pathlib
import sqlite3
from typing import Any, Mapping, Sequence

from framework.hc import campaign_ops, constants, db, git_ops, telemetry

Path = pathlib.Path


def open_round(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    telem: telemetry.TelemetryBuffer,
) -> dict[str, Any]:
    """Implement `runtime.py hc round open`."""
    with db.transaction(conn):
        campaign = campaign_ops.require_active_campaign(conn, run_id)
        campaign_id = int(campaign["id"])
        champion_id = int(campaign["champion"])

        existing_open = campaign_ops.get_open_round(conn, campaign_id)
        if existing_open is not None:
            raise constants.InvalidStateError(
                f"round {existing_open['id']} (round_number={existing_open['round_number']}) "
                f"is already Open in campaign {campaign_id}")

        max_row = db.exec_query(conn,
                                "get_max_round_number",
                                campaign_id=campaign_id).fetchone()
        next_number = int(max_row["max_num"]) + 1
        cur = db.exec_query(
            conn,
            "insert_round",
            campaign_id=campaign_id,
            round_number=next_number,
            current_champion=champion_id,
            state=constants.RoundState.OPEN.value,
        )
        round_id = int(cur.lastrowid)

    telem.campaign_id = campaign_id
    telem.round_id = round_id
    telem.record(
        "round.opened",
        campaign_id=campaign_id,
        round_id=round_id,
        round_number=next_number,
        current_champion=champion_id,
    )
    return {
        "round_id": round_id,
        "campaign_id": campaign_id,
        "round_number": next_number,
        "current_champion": champion_id,
        "state": constants.RoundState.OPEN.value,
    }


def _evaluate_stopping_rule(
    conn: sqlite3.Connection,
    *,
    protocol_row: Mapping[str, Any],
    protocol_cells: Sequence[Mapping[str, Any]],
    entry_baseline_id: int,
    current_baseline_id: int,
    closed_round_number: int,
    barren_streak: int,
) -> constants.CloseReason | None:
    """Evaluate `TargetMet`, `Plateau`, and `MaxRounds` stopping rules."""
    from framework.hc import decisions

    target_imp = protocol_row["target_improvement_percent"]
    if target_imp is not None and current_baseline_id != entry_baseline_id:
        imp_pct = decisions.compute_improvement_pct(
            conn,
            protocol_row,
            protocol_cells,
            current_baseline_id,
            entry_baseline_id,
        )
        if imp_pct is not None and imp_pct >= (float(target_imp) -
                                               decisions.FP_EPS):
            return constants.CloseReason.TARGET_MET

    max_barren = protocol_row["max_barren_rounds"]
    if max_barren is not None and barren_streak >= int(max_barren):
        return constants.CloseReason.PLATEAU

    max_rounds = protocol_row["max_rounds"]
    if max_rounds is not None and closed_round_number >= int(max_rounds):
        return constants.CloseReason.MAX_ROUNDS

    return None


def close_round(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    workspace: Path,
    package: str | None = None,
    candidate_id: int | None,
    telem: telemetry.TelemetryBuffer,
) -> dict[str, Any]:
    """Implement `runtime.py hc round close [<candidate ID>]`."""
    from framework.hc import (candidate_ops, candidate_state, decisions,
                              jobs_ops)

    campaign = campaign_ops.require_active_campaign(conn, run_id)
    campaign_id = int(campaign["id"])
    open_rnd = campaign_ops.require_open_round(conn, campaign_id)
    round_id = int(open_rnd["id"])
    round_number = int(open_rnd["round_number"])
    campaign_ops.bind_telemetry(conn, telem, campaign_id)

    jobs_ops.settle_campaign_jobs(
        conn,
        campaign_id=campaign_id,
        workspace=workspace,
        run_id=run_id,
        package=package,
        telem=telem,
    )
    promoted_events: list[tuple[int, str, int]] = []
    closed_at: str | None = None
    tx_telem = telemetry.TelemetryBuffer(run_id=telem.run_id,
                                         campaign_id=campaign_id,
                                         round_id=round_id)
    with db.transaction(conn):
        campaign = campaign_ops.require_active_campaign(conn, run_id)
        if int(campaign["id"]) != campaign_id:
            raise constants.InvalidStateError(
                f"active campaign for run {run_id!r} changed from {campaign_id} to {campaign['id']}"
            )
        fresh_rnd = campaign_ops.require_open_round(conn, campaign_id)
        if int(fresh_rnd["id"]) != round_id:
            raise constants.InvalidStateError(
                f"round {round_id} is no longer Open (current open round is {fresh_rnd['id']})"
            )

        champion_before = int(fresh_rnd["current_champion"])
        champ_before_row = candidate_ops.get_campaign_candidate(
            conn, campaign_id, champion_before)
        champ_before_sha = str(champ_before_row["sha"])

        protocol_id = int(campaign["protocol"])
        protocol_row, protocol_cells = campaign_ops.load_protocol_and_cells(
            conn, protocol_id)

        progressed = False
        champion_after = champion_before
        new_current_baseline = int(campaign["current_baseline"])

        if candidate_id is not None:
            cand_row = candidate_ops.get_campaign_candidate(
                conn, campaign_id, candidate_id)
            if cand_row["abandoned_reason"] is not None:
                raise constants.InvalidStateError(
                    f"cannot close round on Abandoned candidate {candidate_id}"
                )
            if cand_row["superseded_by"] is not None:
                raise constants.InvalidStateError(
                    f"cannot close round on Superseded candidate {candidate_id}"
                )
            cand_sha = str(cand_row["sha"])
            if not git_ops.is_ancestor(campaign_id, champ_before_sha,
                                       cand_sha):
                raise constants.InvalidStateError(
                    f"candidate {candidate_id} is not a git descendant of round champion {champion_before}"
                )

            if candidate_state.has_e2e_or_accuracy_in_flight(
                    conn,
                    candidate_id=candidate_id,
                    champion_candidate_id=champion_before,
            ):
                raise constants.InvalidStateError(
                    f"cannot close round on candidate {candidate_id} while E2E_Benchmark or Accuracy jobs remain Dispatched"
                )

            cur_base_row = db.exec_query(
                conn,
                "get_measurement_by_id",
                id=new_current_baseline,
            ).fetchone()
            if cur_base_row is None:
                raise constants.NotFoundError(
                    f"current_baseline measurement {new_current_baseline} not found"
                )

            # Decisions are emitted on lazy job settlement; the sole exception on
            # `round close` is finalizing an under-replicated E2E measurement as `Invalid`.
            latest_cand_e2e_m = db.exec_query(
                conn,
                "get_latest_subject_protocol_measurement",
                subject_id=candidate_id,
                protocol_id=protocol_id,
            ).fetchone()
            if latest_cand_e2e_m is not None and candidate_id != champion_before:
                ref_mid = jobs_ops.resolve_e2e_trial_reference(
                    conn,
                    trial=str(latest_cand_e2e_m["trial"]),
                    champion_id=champion_before,
                    current_baseline_id=new_current_baseline,
                    protocol_row=protocol_row,
                    protocol_cells=protocol_cells,
                    require_champion_replicates=False,
                )
                if ref_mid is not None:
                    decisions.record_under_replicated_decision_if_needed(
                        conn,
                        campaign_id=campaign_id,
                        round_id=round_id,
                        is_e2e=True,
                        subject_measurement_id=int(latest_cand_e2e_m["id"]),
                        reference_measurement_id=ref_mid,
                        protocol_row=protocol_row,
                        protocol_cells=protocol_cells,
                        telem=tx_telem,
                    )

            e2e_dec = candidate_state.get_latest_qualifying_e2e_decision(
                conn,
                candidate_id=candidate_id,
                main_protocol_id=protocol_id,
                baseline_measurement_row=cur_base_row,
                explicit_override=False,
            )
            latest_acc = candidate_state.get_latest_settled_accuracy(
                conn, candidate_id)

            if (e2e_dec is not None and e2e_dec["verdict"]
                    == constants.DecisionVerdict.WIN.value
                    and latest_acc is True):
                progressed = True
                champion_after = candidate_id
                new_current_baseline = int(e2e_dec["subject_measurement"])

        outcome = (constants.RoundState.PROGRESSED
                   if progressed else constants.RoundState.BARREN)
        barren_streak = (0 if progressed else
                         int(campaign["num_consecutive_barren_rounds"]) + 1)

        cur = db.exec_query(
            conn,
            "update_round_state",
            state=outcome.value,
            id=round_id,
        )
        if cur.rowcount != 1:
            raise constants.InvalidStateError(
                f"round {round_id} is no longer Open")
        db.exec_query(
            conn,
            "update_campaign_after_round",
            champion=champion_after,
            current_baseline=new_current_baseline,
            barren_streak=barren_streak,
            id=campaign_id,
        )

        if progressed and champion_after != champion_before:
            new_champ_row = candidate_ops.get_campaign_candidate(
                conn, campaign_id, champion_after)
            path_cids = git_ops.candidates_on_path(
                campaign_id,
                champ_before_sha,
                str(new_champ_row["sha"]),
            )
            if path_cids:
                hyp_rows = db.exec_query(
                    conn,
                    "list_promotable_hypotheses_on_path",
                    candidate_ids_json=json.dumps(path_cids),
                    open_state=constants.HypothesisState.OPEN.value,
                    refuted_state=constants.HypothesisState.REFUTED.value,
                ).fetchall()
                for hrow in hyp_rows:
                    hid = int(hrow["hyp_id"])
                    old_state = str(hrow["hyp_state"])
                    impl_cid = int(hrow["impl_cid"])
                    db.exec_query(
                        conn,
                        "promote_hypothesis",
                        state=constants.HypothesisState.PROMOTED.value,
                        id=hid,
                    )
                    promoted_events.append((hid, old_state, impl_cid))

        stopping_rule = _evaluate_stopping_rule(
            conn,
            protocol_row=protocol_row,
            protocol_cells=protocol_cells,
            entry_baseline_id=int(campaign["entry_baseline"]),
            current_baseline_id=new_current_baseline,
            closed_round_number=round_number,
            barren_streak=barren_streak,
        )
        if stopping_rule is not None:
            closed_at = campaign_ops.mark_campaign_closed(
                conn,
                campaign_id=campaign_id,
                close_reason=stopping_rule.value,
            )

    promoted_hypotheses = [hid for hid, _, _ in promoted_events]
    telem.campaign_id = campaign_id
    telem.round_id = round_id
    telem.absorb(tx_telem)
    for hid, old_state, impl_cid in promoted_events:
        telem.record(
            "hypothesis.promoted",
            campaign_id=campaign_id,
            round_id=round_id,
            hypothesis_id=hid,
            from_state=old_state,
            candidate_id=impl_cid,
        )

    telem.record(
        "round.closed",
        campaign_id=campaign_id,
        round_id=round_id,
        outcome=outcome.value,
        candidate_id=candidate_id,
        champion_before=champion_before,
        champion_after=champion_after,
        barren_streak=barren_streak,
        stopping_rule_triggered=(stopping_rule.value
                                 if stopping_rule is not None else None),
    )

    cancelled_jobs: list[str] = []
    campaign_state_out = constants.CampaignState.ACTIVE.value
    if stopping_rule is not None:
        _, cancelled_jobs = campaign_ops.finalize_campaign_close(
            conn,
            campaign_id=campaign_id,
            workspace=workspace,
            run_id=run_id,
            close_reason=stopping_rule.value,
            telem=telem,
            round_id=round_id,
            closed_at=closed_at,
            package=package,
        )
        campaign_state_out = constants.CampaignState.CLOSED.value
    else:
        # Flush committed round close before cancelling any leftover round jobs
        # (e.g. a sibling E2E sweep or parallel Accuracy job on a barren close).
        telem.flush()
        cancelled_jobs = campaign_ops.cancel_dispatched_jobs(
            conn,
            campaign_id,
            workspace,
            run_id,
            telem,
            round_id=round_id,
            package=package,
        )

    return {
        "round_id":
        round_id,
        "round_number":
        round_number,
        "outcome":
        outcome.value,
        "candidate_id":
        candidate_id,
        "champion_before":
        champion_before,
        "champion_after":
        champion_after,
        "current_baseline":
        new_current_baseline,
        "barren_streak":
        barren_streak,
        "promoted_hypotheses":
        promoted_hypotheses,
        "stopping_rule_triggered":
        (stopping_rule.value if stopping_rule is not None else None),
        "campaign_state":
        campaign_state_out,
        "cancelled_jobs":
        cancelled_jobs,
    }
