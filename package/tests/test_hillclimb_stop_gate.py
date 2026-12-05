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
"""Tests for the hill-climb Stop gate hook and shared _hook_utils helpers."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import tempfile
import unittest

_HOOK_DIR = (pathlib.Path(__file__).resolve().parents[1] / "scripts" /
             "tpu-agent")
_SPEC = importlib.util.spec_from_file_location(
    "hillclimb_stop_gate", _HOOK_DIR / "hillclimb_stop_gate.py")
assert _SPEC is not None and _SPEC.loader is not None
_GATE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_GATE)

_UTILS_SPEC = importlib.util.spec_from_file_location(
    "_hook_utils", _HOOK_DIR / "_hook_utils.py")
assert _UTILS_SPEC is not None and _UTILS_SPEC.loader is not None
_UTILS = importlib.util.module_from_spec(_UTILS_SPEC)
_UTILS_SPEC.loader.exec_module(_UTILS)


def _write_gaps(path: pathlib.Path, *, continue_rec: bool,
                gaps: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({
            "stopping_signal": {
                "continue_recommended": continue_rec,
            },
            "ceilings": {
                "achieved_pct_current_sol": 62.5,
                "achieved_pct_target_sol": 50.8,
            },
            "e2e_biggest_gaps": gaps,
        }),
        encoding="utf-8",
    )


class HillclimbStopGateTest(unittest.TestCase):

    def _run_dir(self, home: pathlib.Path, run_id: str) -> pathlib.Path:
        d = home / ".tpu-agent-suite" / "runs" / run_id / "artifacts"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def test_allows_error_stops_and_non_hillclimb_sessions(self):
        with tempfile.TemporaryDirectory() as td:
            home = pathlib.Path(td) / "home"
            ws = pathlib.Path(td) / "ws"
            state = pathlib.Path(td) / "state"
            ws.mkdir()
            state.mkdir()

            # Error stops belong to resume-after-quota.
            res = _GATE.evaluate_stop(
                {"termination": {
                    "reason": "error",
                    "error": "429"
                }},
                home_dir=home,
                state_dir=state,
            )
            self.assertEqual(res["decision"], "allow")

            # Generic `candidates/` dirs and read-only multi-trace gaps alone are allowed.
            art = self._run_dir(home, "r-readonly")
            (art / "candidates").mkdir()
            _write_gaps(
                art / "p1" / "sol_e2e_gaps.json",
                continue_rec=True,
                gaps=[{
                    "rank": 1,
                    "key": "gdn_prefill",
                    "e2e_delta_pct": 8.1
                }],
            )
            _write_gaps(
                art / "p2" / "sol_e2e_gaps.json",
                continue_rec=True,
                gaps=[{
                    "rank": 1,
                    "key": "gdn_prefill",
                    "e2e_delta_pct": 8.1
                }],
            )
            payload = {
                "context": {
                    "run_id": "r-readonly",
                    "workspace": str(ws)
                }
            }
            self.assertEqual(
                _GATE.evaluate_stop(payload, home_dir=home,
                                    state_dir=state)["decision"],
                "allow",
            )

            # Heuristics-only session WITHOUT sol_e2e_gaps.json must allow cleanly.
            art_heur = self._run_dir(home, "r-heur-only")
            (art_heur / "optimization-heuristics").mkdir()
            self.assertEqual(
                _GATE.evaluate_stop(
                    {
                        "context": {
                            "run_id": "r-heur-only",
                            "workspace": str(ws),
                        }
                    },
                    home_dir=home,
                    state_dir=state,
                )["decision"],
                "allow",
            )

            # Active `optimization-heuristics/` round paired with sol_e2e_gaps
            # (`continue_recommended=True`) triggers a retry.
            (art / "optimization-heuristics").mkdir()
            r_heur = _GATE.evaluate_stop(payload,
                                         home_dir=home,
                                         state_dir=state)
            self.assertEqual(r_heur["decision"], "retry")
            self.assertIn("hill-climb/<job-id>/ledger.md", r_heur["reason"])
            self.assertNotIn("**Step:** blocked", r_heur["reason"])

    def test_retries_active_tpu_sharding_round_with_open_gaps(self):
        # The sharding round's artifact dir after the rename is `tpu-sharding`.
        with tempfile.TemporaryDirectory() as td:
            home = pathlib.Path(td) / "home"
            ws = pathlib.Path(td) / "ws"
            state = pathlib.Path(td) / "state"
            ws.mkdir()
            state.mkdir()
            art = self._run_dir(home, "r-sharding")
            _write_gaps(
                art / "p1" / "sol_e2e_gaps.json",
                continue_rec=True,
                gaps=[{
                    "rank": 1,
                    "key": "gdn_prefill",
                    "e2e_delta_pct": 8.1
                }],
            )
            payload = {
                "context": {
                    "run_id": "r-sharding",
                    "workspace": str(ws)
                }
            }
            self.assertEqual(
                _GATE.evaluate_stop(payload, home_dir=home,
                                    state_dir=state)["decision"], "allow")
            (art / "tpu-sharding").mkdir()
            self.assertEqual(
                _GATE.evaluate_stop(payload, home_dir=home,
                                    state_dir=state)["decision"], "retry")

    def test_retries_hillclimb_without_ledger_then_caps_nudges(self):
        with tempfile.TemporaryDirectory() as td:
            home = pathlib.Path(td) / "home"
            ws = pathlib.Path(td) / "ws"
            state = pathlib.Path(td) / "state"
            ws.mkdir()
            state.mkdir()
            art = self._run_dir(home, "r-hc")
            (art / "hillclimb").mkdir()
            payload = {
                "context": {
                    "run_id": "r-hc",
                    "workspace": str(ws),
                    "conversation_id": "conv-1",
                }
            }
            r1 = _GATE.evaluate_stop(payload, home_dir=home, state_dir=state)
            self.assertEqual(r1["decision"], "retry")
            self.assertIn("nudge 1 of 2", r1["reason"])
            # Without sol_e2e_gaps*.json present, reason must not mention sol_analyzer.
            self.assertNotIn("sol_analyzer", r1["reason"])
            self.assertIn("<MODEL_DIR>/hill-climb/<job-id>/ledger.md",
                          r1["reason"])

            r2 = _GATE.evaluate_stop(payload, home_dir=home, state_dir=state)
            self.assertEqual(r2["decision"], "retry")
            self.assertIn("nudge 2 of 2", r2["reason"])

            r3 = _GATE.evaluate_stop(payload, home_dir=home, state_dir=state)
            self.assertEqual(r3["decision"], "allow")

    def test_allows_only_genuine_blocked_reason_not_placeholders_or_done(self):
        with tempfile.TemporaryDirectory() as td:
            home = pathlib.Path(td) / "home"
            ws = pathlib.Path(td) / "ws"
            state = pathlib.Path(td) / "state"
            ws.mkdir()
            state.mkdir()
            ledger = ws / ".work" / "model" / "hill-climb" / "j-1" / "ledger.md"
            ledger.parent.mkdir(parents=True)
            row = (
                "## The list\n"
                "| rank | gap | op / block | gap ms | e2e % | route | review | status | closed % | gain % | class + artifact | file |\n"
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
                "| 1 | moe_comm_in | all-gather | 100 | 20 | code | — | open | | | | g1.md |\n"
            )
            # Placeholder `Blocked: —`, `Blocked: none yet`, or `Step: done` must NOT bypass open rows.
            for idx, now_block in enumerate([
                    "## Now\n- **Step:** 4 gap 1\n- **Blocked:** —\n\n",
                    "## Now\n- **Step:** 4 gap 1\n- **Blocked:** none yet\n\n",
                    "## Now\n- **Step:** done\n- **Blocked:** none\n\n",
            ]):
                ledger.write_text("# hill-climb ledger\n\n" + now_block + row,
                                  encoding="utf-8")
                payload = {
                    "context": {
                        "run_id": f"r-ph-{idx}",
                        "workspace": str(ws),
                        "conversation_id": f"conv-ph-{idx}",
                    }
                }
                res = _GATE.evaluate_stop(payload,
                                          home_dir=home,
                                          state_dir=state)
                self.assertEqual(res["decision"], "retry")

            # Genuine blocker reason allows exit cleanly.
            ledger.write_text(
                "# hill-climb ledger\n\n"
                "## Now\n"
                "- **Step:** blocked\n"
                "- **Blocked:** cold-host quota exhausted\n\n" + row,
                encoding="utf-8",
            )
            payload = {
                "context": {
                    "run_id": "r-blk",
                    "workspace": str(ws),
                    "conversation_id": "conv-blk",
                }
            }
            res = _GATE.evaluate_stop(payload, home_dir=home, state_dir=state)
            self.assertEqual(res["decision"], "allow")

    def test_enforces_2pct_actionable_gap_threshold(self):
        with tempfile.TemporaryDirectory() as td:
            home = pathlib.Path(td) / "home"
            ws = pathlib.Path(td) / "ws"
            state = pathlib.Path(td) / "state"
            ws.mkdir()
            state.mkdir()
            art = self._run_dir(home, "r-2pct")
            _write_gaps(
                art / "sol" / "sol_e2e_gaps.json",
                continue_rec=True,
                gaps=[
                    {
                        "rank": 1,
                        "key": "gdn_recurrence",
                        "e2e_delta_pct": 2.7
                    },
                ],
            )
            ledger = ws / ".work" / "m" / "hill-climb" / "j-1" / "ledger.md"
            ledger.parent.mkdir(parents=True)
            ledger.write_text(
                "## Now\n- **Step:** 4 gap 1\n- **Blocked:** —\n\n"
                "## The list\n"
                "| rank | gap | op / block | gap ms | e2e % | route | review | status | closed % | gain % | class + artifact | file |\n"
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
                "| 1 | moe_comm_in | ep | 20 | 12 | code | pass | ab | | | ceiling: hw floor | g1.md |\n",
                encoding="utf-8",
            )
            payload = {
                "context": {
                    "run_id": "r-2pct",
                    "workspace": str(ws),
                    "conversation_id": "conv-2pct",
                }
            }
            res = _GATE.evaluate_stop(payload, home_dir=home, state_dir=state)
            self.assertEqual(res["decision"], "retry")
            self.assertIn("gdn_recurrence", res["reason"])
            self.assertIn(">= 2.0%", res["reason"])

    def test_recognizes_terminal_class_column_and_strict_key_match(self):
        with tempfile.TemporaryDirectory() as td:
            home = pathlib.Path(td) / "home"
            ws = pathlib.Path(td) / "ws"
            state = pathlib.Path(td) / "state"
            ws.mkdir()
            state.mkdir()
            art = self._run_dir(home, "r-cls")
            _write_gaps(
                art / "sol" / "sol_e2e_gaps.json",
                continue_rec=True,
                gaps=[
                    {
                        "rank": 1,
                        "key": "gdn_attn_prefill",
                        "e2e_delta_pct": 8.0
                    },
                    {
                        "rank": 2,
                        "key": "moe_comm_in",
                        "e2e_delta_pct": 12.0
                    },
                ],
            )
            ledger = ws / ".work" / "m" / "j-1" / "hill-climb" / "ledger.md"
            ledger.parent.mkdir(parents=True)
            # Short key `attn` must NOT match `gdn_attn_prefill`, while
            # `class + artifact` terminal prefix `ceiling:` closes `moe_comm_in`.
            ledger.write_text(
                "## Now\n- **Step:** 4 gap 1\n- **Blocked:** none\n\n"
                "## The list\n"
                "| rank | gap | op / block | gap ms | e2e % | route | review | status | closed % | gain % | class + artifact | file |\n"
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
                "| 1 | attn | attn | 10 | 5 | kernel | pass | done | | | refuted: no win | g1.md |\n"
                "| 2 | moe_comm_in | ep | 20 | 12 | code | pass | ab | | | ceiling: hw floor | g2.md |\n",
                encoding="utf-8",
            )
            payload = {"context": {"run_id": "r-cls", "workspace": str(ws)}}
            res = _GATE.evaluate_stop(payload, home_dir=home, state_dir=state)
            self.assertEqual(res["decision"], "retry")
            self.assertIn("gdn_attn_prefill", res["reason"])
            self.assertNotIn("moe_comm_in", res["reason"])

            # Once `gdn_attn_prefill` itself has a terminal class, allow cleanly.
            ledger.write_text(
                ledger.read_text(encoding="utf-8") +
                "| 3 | gdn_attn_prefill | gdn | 15 | 8 | kernel | pass | ab | | | floor: at SoL | g3.md |\n",
                encoding="utf-8",
            )
            res2 = _GATE.evaluate_stop(payload, home_dir=home, state_dir=state)
            self.assertEqual(res2["decision"], "allow")

    def test_bounded_walk_prunes_git_dirs(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            git_ledger = root / ".git" / "hill-climb" / "ledger.md"
            git_ledger.parent.mkdir(parents=True)
            git_ledger.write_text("ignored", encoding="utf-8")
            self.assertEqual(
                list(_UTILS.iter_bounded_files(root, "ledger.md")), [])
            self.assertFalse(_UTILS.has_bounded_dir(root, ("hill-climb", )))

    def test_roofline_only_dir_allows_and_phase_keys_isolate_nudges(self):
        with tempfile.TemporaryDirectory() as td:
            home = pathlib.Path(td) / "home"
            ws = pathlib.Path(td) / "ws"
            state = pathlib.Path(td) / "state"
            ws.mkdir()
            state.mkdir()
            art = self._run_dir(home, "r-phase")
            (art / "hillclimb" / "roofline").mkdir(parents=True)
            (art / "hillclimb" / "roofline" / "sol_e2e_sweep.json").write_text(
                "{}", encoding="utf-8")
            payload = {
                "context": {
                    "run_id": "r-phase",
                    "workspace": str(ws),
                    "conversation_id": "conv-phase",
                }
            }
            # Phase-2a roofline alone before sol_e2e_gaps / ledger must allow.
            self.assertEqual(
                _GATE.evaluate_stop(payload, home_dir=home,
                                    state_dir=state)["decision"],
                "allow",
            )
            # Exhaust pre-SoL nudges on hill-climb/ without sol_e2e_gaps.json.
            (art / "hill-climb").mkdir()
            self.assertEqual(
                _GATE.evaluate_stop(payload, home_dir=home,
                                    state_dir=state)["decision"],
                "retry",
            )
            self.assertEqual(
                _GATE.evaluate_stop(payload, home_dir=home,
                                    state_dir=state)["decision"],
                "retry",
            )
            self.assertEqual(
                _GATE.evaluate_stop(payload, home_dir=home,
                                    state_dir=state)["decision"],
                "allow",
            )
            # Once sol_e2e_gaps.json lands, post-SoL gate gets fresh nudges.
            _write_gaps(
                art / "tpu-diagnostics" / "sol_e2e_gaps.json",
                continue_rec=True,
                gaps=[{
                    "rank": 1,
                    "key": "moe_permute",
                    "e2e_delta_pct": 8.44,
                    "lever_hint": "code",
                }],
            )
            res = _GATE.evaluate_stop(payload, home_dir=home, state_dir=state)
            self.assertEqual(res["decision"], "retry")
            self.assertIn("moe_permute", res["reason"])

    def test_parses_alphanumeric_ranks_and_sol_gaps_section(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = pathlib.Path(td) / "ledger.md"
            ledger.write_text(
                "## Now\n- **Step:** 4/6\n- **Blocked:** none\n\n"
                "## The list\n"
                "| rank | gap | op / block | status | class + artifact |\n"
                "| --- | --- | --- | --- | --- |\n"
                "| A | capacity | mns | win | win: +13% |\n"
                "| A0 | skip_padded | moe | open | |\n\n"
                "## sol_gaps (baseline)\n"
                "| key | e2e % | route | status |\n"
                "| --- | --- | --- | --- |\n"
                "| moe_permute | 8.44 | code | open |\n",
                encoding="utf-8",
            )
            parsed = _UTILS.parse_ledger_files([ledger])
            self.assertTrue(parsed.found_any)
            self.assertIn("capacity", parsed.terminal_keys)
            self.assertIn("skip_padded", parsed.open_gaps)
            self.assertIn("moe_permute", parsed.open_gaps)


if __name__ == "__main__":
    unittest.main()
