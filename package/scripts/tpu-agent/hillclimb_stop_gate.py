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
"""Stop-hook: prevent premature exit in active optimization/hill-climb sessions.

Guardrails that keep this backstop zero-false-positive and bounded:

  * Error stops are allowed through untouched (`resume-after-quota` owns those).
  * Only fires when the session has explicit hill-climb markers
    (`hill-climb`, `hillclimb`, or a `ledger.md`), or an active
    `tpu-sharding` (formerly `optimization-heuristics`) dir paired with
    `sol_e2e_gaps*.json` reporting
    `continue_recommended == true` — never on onboarding-only, read-only
    profiling, heuristics-only rounds without `sol_e2e_gaps*.json`, Phase-2a
    roofline-only `hillclimb/roofline/` dirs, or generic `candidates/`
    directories.
  * Allows clean exit when `## Now` in `ledger.md` records a genuine blocker
    reason (e.g. auth/quota exhaustion), OR when `sol_e2e_gaps*.json` reports
    `continue_recommended == false` with no open ledger rows, OR when every
    ranked gap (`>= 2.0%` E2E) has a verified terminal class (`floor`,
    `ceiling`, `refuted`, `budget`, `blocked`, `parked`, `closed`, `win`,
    `done`).
  * Uses bounded directory walks pruning `.git` and build trees so it stays
    well under the 15s Stop hook timeout.
  * Emits `"decision": "retry"` (matching `hook-output.schema.json` across all
    harnesses) and caps nudges at `MAX_NUDGES` per conversation.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _hook_utils  # pylint: disable=wrong-import-position

MAX_NUDGES = 2
MIN_ACTIONABLE_GAP_PCT = 2.0

_HILLCLIMB_MARKERS = ("hillclimb", "hill-climb")
# `tpu-sharding` is the sharding round's artifact dir; `optimization-heuristics`
# is its name before the rename, kept for older runs.
_HEURISTICS_MARKERS = ("tpu-sharding", "optimization-heuristics")


def state_path(
    key: str,
    state_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Per-conversation nudge counter path."""
    return _hook_utils.state_path(key,
                                  "tpu-agent-suite-hillclimb-gate",
                                  state_dir=state_dir)


def find_latest_sol_e2e_gaps(
    search_roots: list[pathlib.Path],
) -> tuple[pathlib.Path, dict[str, Any]] | None:
    """Returns `(path, parsed_json)` for the newest `sol_e2e_gaps*.json`."""
    candidates: list[tuple[float, pathlib.Path]] = []
    seen: set[pathlib.Path] = set()
    for root in search_roots:
        for p in _hook_utils.iter_bounded_files(root,
                                                "sol_e2e_gaps*.json",
                                                max_depth=5):
            try:
                rp = p.resolve()
                if rp in seen or not rp.is_file():
                    continue
                seen.add(rp)
                candidates.append((rp.stat().st_mtime, rp))
            except OSError:
                continue
    candidates.sort(key=lambda item: item[0], reverse=True)
    for _, p in candidates:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(
                    data.get("stopping_signal"), dict):
                return p, data
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return None


def _is_roofline_only_hillclimb_dir(root: pathlib.Path) -> bool:
    """Returns True if `hillclimb/` under `root` only contains Phase-2a roofline."""
    hc_dir = root / "hillclimb"
    if not hc_dir.is_dir():
        return False
    try:
        entries = list(hc_dir.iterdir())
    except OSError:
        return False
    return bool(entries) and all(e.name == "roofline" and e.is_dir()
                                 for e in entries)


def is_hillclimb_session(
    search_roots: list[pathlib.Path],
    workspace: pathlib.Path | None,
    ledgers: list[pathlib.Path],
    *,
    has_sol_gaps: bool = False,
    sol_continue_recommended: bool = False,
) -> bool:
    """Returns True only when artifacts show an active hill-climb session."""
    if ledgers:
        return True
    dirs_to_check = list(search_roots)
    if workspace and (workspace / ".work").is_dir():
        dirs_to_check.append(workspace / ".work")
    for root in dirs_to_check:
        if _hook_utils.has_bounded_dir(root, ("hill-climb", ), max_depth=4):
            return True
        if _hook_utils.has_bounded_dir(root, ("hillclimb", ), max_depth=4):
            if has_sol_gaps or not _is_roofline_only_hillclimb_dir(root):
                return True
        if sol_continue_recommended and _hook_utils.has_bounded_dir(
                root, _HEURISTICS_MARKERS, max_depth=4):
            return True
    return False


def _is_key_terminal(gap_key: str, terminal_keys: set[str]) -> bool:
    return any(_hook_utils.keys_match(gap_key, tk) for tk in terminal_keys)


def evaluate_stop(
    payload: dict[str, Any],
    *,
    home_dir: pathlib.Path | None = None,
    state_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Decides whether to allow or retry a Stop event."""
    termination = payload.get("termination") or {}
    reason = str(termination.get("reason", ""))
    error = str(termination.get("error", ""))
    if reason == "error" or bool(error):
        return {"decision": "allow"}

    ctx = payload.get("context") or {}
    search_roots, workspace, run_id = _hook_utils.resolve_search_roots(
        ctx, home_dir=home_dir)

    ledgers = _hook_utils.find_ledgers(search_roots, workspace)
    found_sol = find_latest_sol_e2e_gaps(search_roots)
    sol_continue = bool(
        (found_sol[1].get("stopping_signal") or
         {}).get("continue_recommended")) if found_sol is not None else False
    if not is_hillclimb_session(
            search_roots,
            workspace,
            ledgers,
            has_sol_gaps=found_sol is not None,
            sol_continue_recommended=sol_continue,
    ):
        return {"decision": "allow"}

    ledger = _hook_utils.parse_ledger_files(ledgers)
    if ledger.is_blocked:
        return {"decision": "allow"}

    sol_detail = ""
    reprofile_hint = ""
    if found_sol is not None:
        gaps_path, gaps_data = found_sol
        sig = gaps_data.get("stopping_signal") or {}
        if not sig.get("continue_recommended") and not ledger.open_gaps:
            return {"decision": "allow"}
        raw_gaps = gaps_data.get("e2e_biggest_gaps") or []
        actionable_gaps = [
            g for g in raw_gaps if isinstance(g, dict)
            and float(g.get("e2e_delta_pct") or 0.0) >= MIN_ACTIONABLE_GAP_PCT
        ]
        untried_actionable = [
            g for g in actionable_gaps if
            not _is_key_terminal(str(g.get("key") or ""), ledger.terminal_keys)
        ]
        if ledger.found_any and not ledger.open_gaps and not untried_actionable:
            return {"decision": "allow"}
        ceilings = gaps_data.get("ceilings") or {}
        cur_pct = ceilings.get("achieved_pct_current_sol", "?")
        tgt_pct = ceilings.get("achieved_pct_target_sol", "?")
        summary_gaps = untried_actionable or actionable_gaps
        top_summary = ", ".join(
            f"#{g.get('rank', i + 1)} {g.get('key')} ({g.get('e2e_delta_pct')}%"
            f" E2E, lever={g.get('lever_hint', 'unknown')})"
            for i, g in enumerate(summary_gaps[:5]))
        if top_summary:
            sol_detail = (
                f" Latest {gaps_path.name} reports continue_recommended="
                f"{bool(sig.get('continue_recommended'))} (achieved {cur_pct}%"
                f" current SoL / {tgt_pct}% target SoL) with actionable E2E"
                f" gaps >= {MIN_ACTIONABLE_GAP_PCT:.1f}%: {top_summary}.")
        reprofile_hint = (
            " Re-profile after each kept stack win until continue_recommended"
            " becomes false or")
    else:
        if ledger.found_any and not ledger.open_gaps:
            return {"decision": "allow"}
        reprofile_hint = " Work through ranked gaps until"

    conv_key = str(
        ctx.get("conversation_id") or payload.get("conversationId")
        or ctx.get("session_id") or run_id or "default")
    # Isolate pre-SoL and post-SoL nudge budgets so early turns before
    # sol_e2e_gaps*.json lands can never exhaust the post-SoL gap gate.
    phase_key = f"{conv_key}:gaps" if found_sol is not None else conv_key
    spath = state_path(phase_key, state_dir=state_dir)

    nudges = _hook_utils.read_count(spath)
    if nudges >= MAX_NUDGES:
        return {"decision": "allow"}

    nudges += 1
    _hook_utils.write_count(spath, nudges)

    if not ledger.found_any:
        ledger_detail = (
            "No hill-climb ledger (references/tpu-agent/hill-climb.md) has been"
            " seeded yet.")
    elif ledger.open_gaps:
        ledger_detail = (f"Existing hill-climb ledger still has open gap rows:"
                         f" {ledger.open_gaps}.")
    else:
        ledger_detail = (
            f"Untried actionable E2E gaps (>= {MIN_ACTIONABLE_GAP_PCT:.1f}%)"
            " remain outside the ledger.")

    return {
        "decision":
        "retry",
        "reason":
        (f"Premature stop blocked by hillclimb-stop-gate (nudge {nudges} of"
         f" {MAX_NUDGES}): {ledger_detail}{sol_detail} Transition into"
         " references/tpu-agent/hill-climb.md (ledger at"
         " ./.work/<MODEL_DIR>/hill-climb/<job-id>/ledger.md on scheduled"
         " container-job backends, or"
         " ./.work/<MODEL_DIR>/hill-climb/ledger.md on other backends"
         " or serving-bench fallback), seed ledger.md with all ranked gaps"
         f" >= {MIN_ACTIONABLE_GAP_PCT:.1f}% E2E, and work through them"
         f" top-to-bottom.{reprofile_hint} every ranked gap has a verified"
         " terminal class (floor/ceiling/refuted/budget/blocked)."),
    }


def main() -> int:
    payload = _hook_utils.parse_hook_stdin()
    result = evaluate_stop(payload)
    json.dump(result, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
