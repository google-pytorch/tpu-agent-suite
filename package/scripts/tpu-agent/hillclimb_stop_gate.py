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
"""Stop-hook: nudge active `runtime.py hc` campaigns before premature exit.

Reads `campaign.db` strictly read-only via `framework.hc` without running lazy
job settlement or cluster calls, and caps nudges at `MAX_NUDGES` per session.
"""

from __future__ import annotations

import json
import pathlib
import sqlite3
import sys
from typing import Any

_HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))
import _hook_utils  # noqa: E402  # pylint: disable=wrong-import-position

for _parent in _HERE.parents:
    if (_parent / "framework" / "hc").is_dir():
        if str(_parent) not in sys.path:
            sys.path.insert(0, str(_parent))
        break

MAX_NUDGES = 2


def state_path(
    key: str,
    state_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Per-conversation nudge counter path."""
    return _hook_utils.state_path(key,
                                  "tpu-agent-suite-hillclimb-gate",
                                  state_dir=state_dir)


def _read_active_campaign_work(run_id: str) -> dict[str, Any] | None:
    """Return active campaign summary if work remains, else None (read-only)."""
    from framework.hc import constants
    from framework.hc import db as hc_db  # noqa: PLC0415
    from framework.hc import paths as hc_paths

    campaign_id = hc_paths.get_active_campaign_id(run_id)
    if campaign_id is None:
        return None
    db_path = hc_paths.get_campaign_db_path()
    if not db_path.is_file():
        return None

    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro",
                           uri=True,
                           timeout=2.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        campaign = hc_db.exec_query(conn, "get_campaign_by_id",
                                    id=campaign_id).fetchone()
        if (campaign is None
                or campaign["state"] != constants.CampaignState.ACTIVE.value):
            return None
        open_round = hc_db.exec_query(
            conn,
            "get_open_round",
            campaign_id=campaign_id,
            state=constants.RoundState.OPEN.value,
        ).fetchone()
        open_hyps = hc_db.exec_query(
            conn,
            "list_open_hypotheses",
            campaign_id=campaign_id,
            open_state=constants.HypothesisState.OPEN.value,
        ).fetchall()
        if open_round is None and not open_hyps:
            return None
        return {
            "campaign_id":
            campaign_id,
            "open_round_id":
            int(open_round["id"]) if open_round is not None else None,
            "open_round_number": (int(open_round["round_number"])
                                  if open_round is not None else None),
            "open_hypotheses":
            [(int(r["id"]), str(r["short_claim"])) for r in open_hyps[:5]],
            "open_hypotheses_total":
            len(open_hyps),
        }
    finally:
        conn.close()


def _resolve_run_id(ctx: dict[str, Any]) -> str | None:
    run_id = str(ctx.get("run_id") or "").strip()
    if run_id:
        return run_id
    workspace = str(ctx.get("workspace") or "").strip()
    if not workspace:
        return None
    from framework import paths as fw_paths  # noqa: PLC0415
    return fw_paths.get_active_run_id(workspace)


def evaluate_stop(
    payload: dict[str, Any],
    *,
    state_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Evaluate a Stop event and return `allow` or a capped `retry`."""
    termination = payload.get("termination")
    term = termination if isinstance(termination, dict) else {}
    reason = str(term.get("reason") or payload.get("reason")
                 or "").strip().lower()
    if reason.startswith("termination_reason_"):
        reason = reason[len("termination_reason_"):]
    error = str(term.get("error") or payload.get("error") or "").strip()
    if reason in ("error", "cancelled", "canceled", "user_cancel",
                  "user_canceled", "user_cancelled") or bool(error):
        return {"decision": "allow"}

    ctx = payload.get("context")
    if not isinstance(ctx, dict):
        return {"decision": "allow"}

    try:
        run_id = _resolve_run_id(ctx)
        if not run_id:
            return {"decision": "allow"}
        work = _read_active_campaign_work(run_id)
    except Exception:  # pylint: disable=broad-exception-caught
        return {"decision": "allow"}
    if work is None:
        return {"decision": "allow"}

    conv_key = str(
        ctx.get("conversation_id") or payload.get("conversationId")
        or ctx.get("session_id") or run_id)
    spath = state_path(conv_key, state_dir=state_dir)
    nudges = _hook_utils.read_count(spath)
    if nudges >= MAX_NUDGES:
        return {"decision": "allow"}
    nudges += 1
    _hook_utils.write_count(spath, nudges)

    parts = [f"campaign {work['campaign_id']} is still Active"]
    if work["open_round_id"] is not None:
        parts.append(
            f"round {work['open_round_number']} (id={work['open_round_id']}) "
            "is Open")
    if work["open_hypotheses"]:
        hyps = ", ".join(f"#{hid} ({claim})"
                         for hid, claim in work["open_hypotheses"])
        parts.append(f"{work['open_hypotheses_total']} Open hypothesis(es): "
                     f"{hyps}")

    next_step = (
        "finish testing/closing the open round via `hc round close`"
        if work["open_round_id"] is not None else
        "open the next round via `hc round open` to test remaining open hypotheses"
    )
    return {
        "decision":
        "retry",
        "reason":
        (f"Premature stop blocked by hillclimb-stop-gate (nudge {nudges} of "
         f"{MAX_NUDGES}): {'; '.join(parts)}. Continue the hill-climb loop "
         f"({next_step}), or explicitly call `hc campaign close` / "
         "`hc campaign block` if stopping early due to a budget limit or "
         "blocker."),
    }


def main() -> int:
    payload = _hook_utils.parse_hook_stdin()
    json.dump(evaluate_stop(payload), sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
