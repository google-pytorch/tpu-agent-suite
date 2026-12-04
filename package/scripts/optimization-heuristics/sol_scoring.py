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
"""Adapter scoring vLLM-legal `oss_meshes` layouts from `sol_e2e_sweep.json`.

Keeps `oss_meshes.py` focused on mesh enumeration, HBM estimation, and kernel
constraints while translating `sol_analyzer --e2e_sweep` outputs into verified
`(TP x DP [x EP])` candidate scores, EP-dominance penalties, and precision-
frontier metadata.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any

import oss_meshes

# Minimum modeled E2E SoL throughput gain ratio required to propose a mesh
# change (avoids churn on <3% modeled deltas).
SOL_MIN_GAIN_RATIO = 1.03

# Ratio threshold below which adding --enable-expert-parallel when the same
# (TP, DP) without EP already fits HBM is considered strictly EP-dominated.
SOL_EP_DOMINATED_RATIO = 0.98


@dataclasses.dataclass(frozen=True)
class SolScorer:
    """Scores verified `(TP x DP [x EP])` meshes using a `sol_e2e_sweep` grid."""

    precision: str
    index: Mapping[tuple[int, int, int], Mapping[str, Any]]
    workload: tuple[int, int, int] | None
    frontier: Mapping[str, Any] | None = None

    @classmethod
    def from_sweep(
        cls,
        sol_sweep: Mapping[str, Any] | None,
        m: oss_meshes.ModelShape,
        devices: int,
        *,
        kv_dtype_bytes: int | None = None,
    ) -> SolScorer | None:
        """Indexes vLLM-expressible same-precision points from `sol_sweep`.

        vLLM expresses `--enable-expert-parallel` OFF as `ep == 1` and ON
        strictly as `ep == tp * dp` (`expert_tp == 1`). Intra-replica EP points
        where `1 < ep < tp * dp` cannot be launched via vLLM CLI flags and are
        filtered out.
        """
        if not isinstance(sol_sweep, Mapping):
            return None
        hw = sol_sweep.get('hardware')
        if isinstance(hw, Mapping) and hw.get('devices') is not None:
            if int(hw['devices']) != devices:
                return None
        grid = sol_sweep.get('grid')
        if not isinstance(grid, Sequence) or not grid:
            return None
        precisions = {
            str(pt['precision'])
            for pt in grid if isinstance(pt, Mapping) and pt.get('precision')
        }
        ceilings = sol_sweep.get('ceilings') or {}
        rec_base = (sol_sweep.get('recommended_sharding')
                    or {}).get('baseline')
        same_prec = (ceilings.get('same_precision')
                     or (rec_base.get('precision') if isinstance(
                         rec_base, Mapping) else None)
                     or (grid[0].get('precision') if isinstance(
                         grid[0], Mapping) else None))
        if (kv_dtype_bytes == 1 and m.linear_weight_bytes is None
                and 'bf16_fp8kv' in precisions):
            target_prec = 'bf16_fp8kv'
        else:
            target_prec = str(same_prec) if same_prec else None
        if not target_prec:
            return None

        index: dict[tuple[int, int, int], dict[str, Any]] = {}
        for pt in grid:
            if not isinstance(pt, Mapping):
                continue
            if str(pt.get('precision') or '') != target_prec:
                continue
            try:
                tp = int(pt['tp'])
                dp = int(pt['dp'])
                ep = int(pt.get('ep', 1))
            except (KeyError, TypeError, ValueError):
                continue
            if tp * dp != devices or ep not in (1, tp * dp):
                continue
            key = (tp, dp, ep)
            prev = index.get(key)
            if prev is None or float(pt.get('output_tok_s') or 0.0) > float(
                    prev.get('output_tok_s') or 0.0):
                index[key] = dict(pt)
        if not index:
            return None

        wl = sol_sweep.get('workload')
        sol_wl: tuple[int, int, int] | None = None
        if isinstance(wl, Mapping) and all(
                wl.get(k) for k in ('isl', 'osl', 'concurrency')):
            sol_wl = (int(wl['isl']), int(wl['osl']), int(wl['concurrency']))

        frontier = _extract_precision_frontier(ceilings)
        return cls(precision=target_prec,
                   index=index,
                   workload=sol_wl,
                   frontier=frontier)

    def matches_workload(
        self,
        isl: int | None,
        osl: int | None,
        concurrency: int | None,
    ) -> bool:
        """True when `(isl, osl, concurrency)` matches the swept workload."""
        if self.workload is None:
            return True
        return (isl, osl, concurrency) == self.workload

    def ep_dominance(self, mesh: oss_meshes.Mesh) -> tuple[float, str] | None:
        """Returns `(penalty, rationale)` if EP is strictly slower than no-EP."""
        if mesh.ep <= 1 or mesh.unverified_axes:
            return None
        ep_pt = self.index.get((mesh.tp, mesh.dp, mesh.ep))
        no_ep_pt = self.index.get((mesh.tp, mesh.dp, 1))
        if not ep_pt or not no_ep_pt:
            return None
        if not no_ep_pt.get('fits_hbm', True) or not no_ep_pt.get(
                'meets_slo', True):
            return None
        ep_tps = float(ep_pt.get('output_tok_s') or 0.0)
        no_ep_tps = float(no_ep_pt.get('output_tok_s') or 0.0)
        if no_ep_tps <= 0 or ep_tps >= no_ep_tps * SOL_EP_DOMINATED_RATIO:
            return None
        pct = (ep_tps / no_ep_tps - 1.0) * 100.0
        penalty = min(-0.5, 4.0 * math.log2(max(ep_tps / no_ep_tps, 0.1)))
        no_ep_label = f'TP{mesh.tp}xDP{mesh.dp}'
        return (penalty,
                f'sol_analyzer ({self.precision}): EP adds overhead vs no-EP'
                f' {no_ep_label} ({ep_tps:.1f} vs {no_ep_tps:.1f} tok/s,'
                f' {pct:+.1f}%) while {no_ep_label} fits HBM')

    def score_mesh(
        self,
        mesh: oss_meshes.Mesh,
        baseline: oss_meshes.Mesh,
        warnings: Sequence[Mapping[str, Any]],
    ) -> tuple[float, str, list[str]] | None:
        """Scores a verified (PP=PCP=DCP=1) mesh from the indexed sweep."""
        if mesh.unverified_axes:
            return None
        base_pt = self.index.get((baseline.tp, baseline.dp, baseline.ep))
        cand_pt = self.index.get((mesh.tp, mesh.dp, mesh.ep))
        if not base_pt or not cand_pt:
            return None

        risks: list[str] = []
        dec_risk = oss_meshes.decode_weight_risk(mesh, baseline)
        if dec_risk:
            risks.append(dec_risk)
        for w in warnings:
            risks.append(w['reason'])

        mem_gib = cand_pt.get('mem_gib')
        avail_gib = cand_pt.get('avail_gib')
        mem_str = (f', {float(mem_gib):g}/{float(avail_gib):g} GiB'
                   if mem_gib is not None and avail_gib is not None else '')
        if not cand_pt.get('fits_hbm', True):
            return (-2.0,
                    f'sol_analyzer ({self.precision}): {mesh.label} overflows'
                    f' HBM{mem_str}', risks)
        if not cand_pt.get('meets_slo', True):
            return (-2.0,
                    f'sol_analyzer ({self.precision}): {mesh.label} misses'
                    ' latency SLO', risks)

        dom = self.ep_dominance(mesh)
        if dom is not None:
            return dom[0], dom[1], risks

        base_tps = float(base_pt.get('output_tok_s') or 0.0)
        cand_tps = float(cand_pt.get('output_tok_s') or 0.0)
        if base_tps <= 0 or cand_tps <= 0:
            return None
        ratio = cand_tps / base_tps
        pct = (ratio - 1.0) * 100.0
        if ratio >= SOL_MIN_GAIN_RATIO:
            score = 4.0 * math.log2(ratio)
            why = (
                f'sol_analyzer ({self.precision}): {cand_tps:.1f} vs baseline'
                f' {base_tps:.1f} tok/s ({pct:+.1f}% E2E SoL{mem_str})')
        else:
            score = min(-0.25, 4.0 * math.log2(max(ratio, 0.1)))
            why = (
                f'sol_analyzer ({self.precision}): {cand_tps:.1f} vs baseline'
                f' {base_tps:.1f} tok/s ({pct:+.1f}% E2E SoL; below'
                f' +{(SOL_MIN_GAIN_RATIO - 1.0) * 100:.0f}% threshold)')
        return score, why, risks

    def precision_frontier(self) -> dict[str, Any] | None:
        return dict(self.frontier) if self.frontier else None


def _extract_precision_frontier(
        ceilings: Mapping[str, Any]) -> dict[str, Any] | None:
    same_tps = float(ceilings.get('same_precision_sol_tps') or 0.0)
    q_tps = float(ceilings.get('quantized_target_sol_tps') or 0.0)
    q_prec = ceilings.get('target_precision')
    if same_tps > 0 and q_tps >= same_tps * 1.15 and q_prec:
        gain_pct = (q_tps / same_tps - 1.0) * 100.0
        note = (f'sol_analyzer precision frontier: {q_prec} models'
                f' {q_tps:.1f} vs same-precision {same_tps:.1f} tok/s'
                f' ({gain_pct:+.1f}%); evaluate quantization separately with'
                ' accuracy/parity gating when permitted by task scope.')
        return {
            'target_precision': str(q_prec),
            'same_precision_sol_tps': round(same_tps, 1),
            'quantized_target_sol_tps': round(q_tps, 1),
            'gain_pct': round(gain_pct, 1),
            'note': note,
        }
    return None


def enumerate_with_sol(
    config: Mapping[str, Any],
    *,
    devices: int,
    hbm_gib: float,
    sol_sweep: Mapping[str, Any] | None = None,
    kv_dtype_bytes: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper binding `SolScorer` into `oss_meshes.enumerate_oss_meshes`."""
    m = oss_meshes.ModelShape.from_hf_config(config)
    scorer = SolScorer.from_sweep(sol_sweep,
                                  m,
                                  devices,
                                  kv_dtype_bytes=kv_dtype_bytes)
    return oss_meshes.enumerate_oss_meshes(
        config,
        devices=devices,
        hbm_gib=hbm_gib,
        kv_dtype_bytes=kv_dtype_bytes,
        sol_scorer=scorer,
        **kwargs,
    )
