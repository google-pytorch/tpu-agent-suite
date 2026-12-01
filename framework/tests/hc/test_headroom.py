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
"""Unit tests for live roofline headroom in `runtime.py hc hypothesis search`."""

from __future__ import annotations

import json
import pathlib
import unittest

from framework import jsonio
from framework.hc import constants, headroom
from framework.tests.hc import _helpers

Path = pathlib.Path


def _op(operator: str, layer_kind: str = "moe") -> dict[str, str]:
    return dict(layer_kind=layer_kind, operator=operator)


def _row(role: str,
         operator: str,
         ms: float,
         parent: str | None = None,
         regime: str = "prefill",
         layer_kind: str = "moe",
         **extra: object) -> dict[str, object]:
    return dict(regime=regime,
                layer_kind=layer_kind,
                role=role,
                operator=operator,
                parent=parent,
                layer_total_ms=ms,
                **extra)


def _cblk(ops: list[dict[str, str]], ms: float) -> dict[str, object]:
    return dict(ops=ops, measured_ms=ms)


def _eblk(edges: list[dict[str, object]], ms: float) -> dict[str, object]:
    return dict(edges=edges, measured_ms=ms)


def _reg(name: str,
         step_ms: float = 100.0,
         weight: float = 1.0,
         **extra: object) -> dict[str, object]:
    return dict(name=name, step_ms=step_ms, weight=weight, **extra)


def _prof(regimes: list[dict[str, object]],
          unpriced: float = 0.0) -> dict[str, object]:
    return dict(unpriced_weight=unpriced, regimes=regimes)


class TestLiveRooflineHeadroom(_helpers.HcCliTestCase):
    """Tests `headroom.py`, `hc-profile.json`, and `hypothesis search --roofline --profile`."""

    def test_roofline_and_profile_validation_rejects_bad_inputs(self) -> None:
        good_rf = self.base / "rf.json"
        jsonio.write_json(
            good_rf,
            dict(
                regimes=dict(prefill=dict(passes=2)),
                rows=[
                    _row("fused", "attn", 20.0),
                    _row("sub", "qk", 12.0, parent="attn"),
                    _row("sub", "av", 8.0, parent="attn"),
                    _row("total", "TOTAL", 20.0),
                ],
            ),
        )
        regimes = headroom.load_roofline_regimes(good_rf)
        self.assertAlmostEqual(regimes["prefill"].leaf_floors[("moe", "qk")],
                               6.0,
                               places=6)

        for label, bad_rf in (
            ("fused_no_subs", dict(rows=[_row("fused", "x", 1.0)])),
            ("orphan_sub",
             dict(rows=[_row("sub", "qk", 5.0, parent="missing_fused")])),
            ("dup_op", dict(rows=[_row("op", "x", 1.0),
                                  _row("op", "x", 2.0)])),
            ("passes_conflict",
             dict(regimes=dict(prefill=dict(passes=2)),
                  rows=[_row("op", "x", 1.0, passes=4)])),
        ):
            p = self.base / f"rf_{label}.json"
            jsonio.write_json(p, bad_rf)
            with self.subTest(rf=label), self.assertRaises(
                    constants.ValidationError):
                headroom.load_roofline_regimes(p)

        edge = dict(producer=_op("qk"), consumer=_op("av"))
        bad_profiles = dict(
            total_op=_prof(
                [_reg("prefill", canonical_ops=[_cblk([_op("TOTAL")],
                                                      10.0)])]),
            fused_overlap=_prof([
                _reg("prefill",
                     canonical_ops=[
                         _cblk([_op("attn")], 30.0),
                         _cblk([_op("qk")], 10.0),
                     ])
            ]),
            edge_overlap=_prof([
                _reg("prefill",
                     relayout_edges=[_eblk([edge], 5.0),
                                     _eblk([edge], 3.0)])
            ]),
            bad_weights=_prof([_reg("prefill", weight=0.5)], unpriced=0.1),
            unknown_regime=_prof([_reg("prefill", roofline_regime="missing")]),
        )
        for label, payload in bad_profiles.items():
            path = self.base / f"bad_{label}.json"
            jsonio.write_json(path, payload)
            with self.subTest(profile=label), self.assertRaises(
                    constants.ValidationError):
                headroom.load_and_validate_profile(path, regimes)

    def test_headroom_math_and_cli_smoke(self) -> None:
        rf_json = self.base / "roofline_data.json"
        jsonio.write_json(
            rf_json,
            dict(
                regimes=dict(prefill=dict(passes=2), decode=dict(passes=1)),
                rows=[
                    _row("fused", "attn", 20.0),
                    _row("sub", "qk", 12.0, parent="attn"),
                    _row("sub", "av", 8.0, parent="attn"),
                    _row("op", "collect", 20.0),
                    _row("op", "o_proj", 4.0),
                    _row("total", "TOTAL", 44.0),
                    _row("fused", "attn", 4.0, regime="decode"),
                    _row("sub", "qk", 2.0, parent="attn", regime="decode"),
                    _row("sub", "av", 2.0, parent="attn", regime="decode"),
                    _row("op", "o_proj", 1.0, regime="decode"),
                    _row("total", "TOTAL", 5.0, regime="decode"),
                    # Training regime omits `passes` (defaults to 1).
                    _row("op",
                         "mlp_bwd",
                         60.0,
                         regime="train_step",
                         layer_kind="transformer_block"),
                ],
            ),
        )

        rel_edge = dict(producer=_op("o_proj"), consumer=_op("collect"))
        # Async overlap (`40 + 70 = 110 > step_ms = 100`) is permitted.
        profile_json = self.base / "profile.json"
        jsonio.write_json(
            profile_json,
            _prof(
                [
                    _reg("prefill",
                         100.0,
                         0.5,
                         canonical_ops=[
                             _cblk([_op("attn")], 40.0),
                             _cblk([_op("collect")], 70.0),
                         ],
                         relayout_edges=[_eblk([rel_edge], 10.0)]),
                    _reg("decode",
                         40.0,
                         0.3,
                         canonical_ops=[_cblk([_op("attn")], 12.0)],
                         relayout_edges=[_eblk([rel_edge], 4.0)]),
                ],
                unpriced=0.2,
            ),
        )

        regimes = headroom.load_profile_regimes(rf_json, profile_json)

        def _eval(scope: str,
                  ops: list[dict[str, str]] | None = None,
                  edges: list[dict[str, object]] | None = None) -> dict:
            return headroom.evaluate_hypothesis_headroom(
                dict(target_scope=scope,
                     target_canonical_ops=ops or [],
                     target_relayout_edges=edges or []),
                regimes,
            )

        # Fused + redundant sub-op deduplicates to exact {qk, av}:
        # prefill floor=10, gap=30, share=40%, headroom=75%, ceiling=30%
        # decode  floor=4,  gap=8,  ceiling=20% -> e2e = 0.5*30 + 0.3*20 = 21%.
        hr_exact = _eval("canonical_ops", ops=[_op("attn"), _op("qk")])
        self.assertEqual(hr_exact["headroom_status"], "exact")
        self.assertAlmostEqual(hr_exact["regimes"][0]["floor_ms"],
                               10.0,
                               places=6)
        self.assertAlmostEqual(hr_exact["regimes"][0]["gap_ms"],
                               30.0,
                               places=6)
        self.assertAlmostEqual(hr_exact["regimes"][0]["share_pct"],
                               40.0,
                               places=5)
        self.assertAlmostEqual(hr_exact["regimes"][0]["headroom_pct"],
                               75.0,
                               places=5)
        self.assertAlmostEqual(hr_exact["e2e_ceiling_pct"], 21.0, places=6)

        hr_sub = _eval("canonical_ops", ops=[_op("qk")])
        self.assertEqual(hr_sub["headroom_status"], "subsumed")
        self.assertAlmostEqual(hr_sub["e2e_ceiling_pct"], 21.0, places=6)

        for unprof in (
                _eval("canonical_ops", ops=[_op("non_roofline")]),
                _eval("canonical_ops", ops=[_op("o_proj")]),
                _eval("redundant_relayout",
                      edges=[dict(producer=_op("o_proj"), consumer=None)]),
        ):
            self.assertEqual(
                (unprof["headroom_status"], unprof["e2e_ceiling_pct"]),
                ("unprofiled", None),
            )

        # Relayout: 0.5*(10/100*100) + 0.3*(4/40*100) = 8.0%.
        hr_rel = _eval("redundant_relayout", edges=[rel_edge])
        self.assertEqual(hr_rel["regimes"][0]["floor_ms"], 0.0)
        self.assertAlmostEqual(hr_rel["e2e_ceiling_pct"], 8.0, places=6)

        # Step: prefill floor = (12+8+20+4)/2 = 22.0 ms.
        hr_step = _eval("step")
        self.assertEqual(hr_step["regimes"][0]["share_pct"], 100.0)
        self.assertAlmostEqual(hr_step["regimes"][0]["floor_ms"],
                               22.0,
                               places=6)

        # Training regime using `roofline_regime` alias and default passes=1.
        train_prof = self.base / "train_prof.json"
        jsonio.write_json(
            train_prof,
            _prof([
                _reg("fwd_bwd",
                     200.0,
                     1.0,
                     roofline_regime="train_step",
                     canonical_ops=[
                         _cblk([_op("mlp_bwd", "transformer_block")], 100.0)
                     ])
            ]),
        )
        train_res = headroom.evaluate_hypothesis_headroom(
            dict(target_scope="canonical_ops",
                 target_canonical_ops=[_op("mlp_bwd", "transformer_block")],
                 target_relayout_edges=[]),
            headroom.load_profile_regimes(rf_json, train_prof),
        )
        self.assertEqual(train_res["headroom_status"], "exact")
        self.assertAlmostEqual(train_res["e2e_ceiling_pct"], 20.0, places=6)

        # Thin CLI smoke check for `hypothesis search --roofline --profile` wiring.
        self.assertEqual(
            self._run_hc("campaign", "open", str(self.camp_json),
                         str(self.proto_json), "--code-dir",
                         str(self.code_dir))[0],
            0,
        )
        self._anchor_campaign()
        self.assertEqual(self._run_hc("round", "open")[0], 0)
        hyp_path = self._write_hyp("h_attn.json",
                                   target_scope="canonical_ops",
                                   target_canonical_ops=[_op("attn")])
        self.assertEqual(
            self._run_hc("hypothesis", "add", str(hyp_path))[0], 0)
        rc, out = self._run_hc("hypothesis", "search", "--roofline",
                               str(rf_json), "--profile", str(profile_json))
        self.assertEqual(rc, 0)
        row = json.loads(out.strip())
        self.assertAlmostEqual(row["headroom"]["e2e_ceiling_pct"],
                               21.0,
                               places=6)


if __name__ == "__main__":
    unittest.main()
