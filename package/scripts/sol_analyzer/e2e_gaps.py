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
"""Multi-phase TPU XProf gap merging, step-mix stats, and stopping signals."""

from __future__ import annotations

import dataclasses
import json
import statistics
import sys
import types
from collections.abc import Mapping, Sequence
from typing import Any

import collective_cost
import e2e_sweep
import expr
import hf_model
import hlo_collectives
import roofline_model
import xprof_reader

# Ragged decode state ops execute on BOTH pure decode steps and mixed steps
# (for the piggybacking decode sequences), so their E2E step weight is 1.0.
_RAGGED_DECODE_KEYS = frozenset({
    'gdn_recurrence',
    'kda_recurrence',
    'attn_core',
    'swa_core',
    'mla_core',
})
_PREFILL_ONLY_KEYS = frozenset({
    'gdn_prefill',
    'kda_prefill',
    'attn_prefill',
    'swa_prefill',
    'mla_prefill',
})
_OVERLAPPED_COMM_KEYS = frozenset({'moe_comm_in', 'moe_comm_out'})
_ACTIONABLE_OVH_KEYS = frozenset({'ovh_act_quant'})
_W8A8_WEIGHT_DTYPES = frozenset({'fp8', 'fp8_e4m3', 'fp8_e5m2', 'int8'})
_LOW_COVERAGE_THRESHOLD_PCT = 70.0
_SEVERE_COVERAGE_COLLAPSE_PCT = 25.0

_LEVER_HINTS = types.MappingProxyType({
    'gdn_prefill': 'pallas_kernel',
    'gdn_recurrence': 'pallas_kernel',
    'kda_prefill': 'pallas_kernel',
    'kda_recurrence': 'pallas_kernel',
    'attn_prefill': 'pallas_kernel',
    'attn_core': 'pallas_kernel_or_k_eq_v_or_fp8kv',
    'swa_prefill': 'pallas_kernel',
    'swa_core': 'pallas_kernel_or_fp8kv',
    'mla_prefill': 'pallas_sparse_mla_or_gather_kernel',
    'mla_core': 'pallas_sparse_mla_or_gather_kernel',
    'mla_kv_write': 'sparsecore_kv_scatter_fusion',
    'dsa_indexer_score': 'pallas_dsa_indexer_kernel',
    'dsa_k_cache_write': 'avoid_cache_relayout_or_pallas_scatter',
    'mhc_sinkhorn': 'fuse_mhc_sinkhorn_pallas_or_xla',
    'mhc_post_mix': 'fuse_mhc_stream_mix',
    'mhc_pre_proj': 'fuse_mhc_pre_norm_proj',
    'moe_gate_up': 'gmm_v2_tuning_or_ep',
    'moe_down': 'gmm_v2_tuning_or_ep',
    'moe_permute': 'fuse_permute_into_gmm_or_fastmoe',
    'moe_combine': 'fuse_combine_into_gmm_down',
    'moe_router_topk': 'fastmoe_routing_patch',
    'moe_comm_in': 'ep_alltoall_or_sharding_overlap',
    'moe_comm_out': 'ep_alltoall_or_sharding_overlap',
    'moe_out_comm': 'collective_overlap_or_sharding',
    'mlp_act_quant': 'xla_fusion_or_pallas',
    'mla_act_quant': 'xla_fusion_or_pallas',
    'gdn_act_quant': 'xla_fusion_or_pallas',
    'attn_act_quant': 'xla_fusion_or_pallas',
    'mlp_out_comm': 'collective_overlap',
    'ffn_out_comm': 'fuse_dense_moe_ar_or_sharding',
    'swa_out_comm': 'sharding_or_collective_overlap',
    'gdn_out_comm': 'collective_overlap',
    'kda_out_comm': 'collective_overlap',
    'attn_out_comm': 'sharding_or_collective_overlap',
    'swa_norms': 'fuse_rmsnorm',
    'attn_norms': 'fuse_rmsnorm',
    'mlp_norms': 'fuse_rmsnorm',
    'moe_norms': 'fuse_rmsnorm',
    'ovh_act_quant': 'fuse_act_quant_or_static_fp8_scales',
    'ovh_runtime': 'mixed_layout_or_flag',
    'ovh_attn_misc': 'mixed_layout_or_flag',
    'gdn_out_norm': 'xla_fusion_or_pallas',
    'kda_out_norm': 'xla_fusion_or_pallas',
})

# Generic optimization route kinds (`kernel`, `code`, `config`), decoupled from
# specific agent names so callers map route kinds to their own specialists.
_ROUTE_BY_KEY = types.MappingProxyType({
    'gdn_prefill': 'kernel',
    'gdn_recurrence': 'kernel',
    'kda_prefill': 'kernel',
    'kda_recurrence': 'kernel',
    'attn_prefill': 'kernel',
    'attn_core': 'kernel',
    'swa_prefill': 'kernel',
    'swa_core': 'kernel',
    'mla_prefill': 'kernel',
    'mla_core': 'kernel',
    'dsa_indexer_score': 'kernel',
    'dsa_k_cache_write': 'code',
    'mhc_sinkhorn': 'kernel',
    'mhc_post_mix': 'code',
    'mhc_pre_proj': 'code',
    'moe_gate_up': 'kernel',
    'moe_down': 'kernel',
    'moe_permute': 'code',
    'moe_combine': 'code',
    'moe_router_topk': 'code',
    'moe_comm_in': 'code',
    'moe_comm_out': 'code',
    'moe_out_comm': 'code',
    'mlp_act_quant': 'code',
    'moe_act_quant': 'code',
    'mla_act_quant': 'code',
    'gdn_act_quant': 'code',
    'attn_act_quant': 'code',
    'ovh_act_quant': 'code',
    'ffn_out_comm': 'code',
    'swa_out_comm': 'code',
    'attn_out_comm': 'code',
    'mlp_out_comm': 'code',
    'gdn_out_comm': 'code',
    'kda_out_comm': 'code',
    'swa_qk_norm_rope': 'code',
    'swa_norms': 'code',
    'attn_norms': 'code',
    'mlp_norms': 'code',
    'moe_norms': 'code',
})

_SUB_OP_ROUND = types.MappingProxyType({'raw_ms': 3, 'e2e_weighted_ms': 3})
_GAP_ENTRY_ROUND = types.MappingProxyType({
    'pf_gap_ms': 3,
    'dec_gap_ms': 3,
    'pf_measured_ms': 3,
    'dec_measured_ms': 3,
    'e2e_delta_ms': 3,
    'e2e_delta_pct': 2,
    'raw_ms': 3,
    'e2e_weighted_ms': 3,
})
_MIXED_STATS_ROUND = types.MappingProxyType({
    'empirical_f_mix': 4,
    'median_mixed_ms': 2,
    'median_decode_ms': 2,
    'decode_spill_frac': 4,
})
_NEG_GAP_ROUND = types.MappingProxyType({
    'measured_ms': 3,
    'roofline_ms': 3,
    'delta_ms': 3,
})


@dataclasses.dataclass(frozen=True)
class SubOpContribution:
    """One concrete kernel/fusion contributor inside an E2E gap row."""

    label: str
    phase: str
    raw_ms: float
    e2e_weighted_ms: float

    def to_dict(self) -> dict[str, Any]:
        return e2e_sweep.round_dict(self, _SUB_OP_ROUND)


@dataclasses.dataclass(frozen=True)
class E2EGapEntry:
    """One phase-weighted gap entry in the combined E2E leaderboard."""

    rank: int
    key: str
    label: str
    kind: str
    weight_rule: str
    pf_gap_ms: float
    dec_gap_ms: float
    pf_measured_ms: float
    dec_measured_ms: float
    e2e_delta_ms: float
    e2e_delta_pct: float
    lever_hint: str
    sub_ops: tuple[SubOpContribution, ...]
    route: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return e2e_sweep.round_dict(self, _GAP_ENTRY_ROUND)


@dataclasses.dataclass(frozen=True)
class MixedSessionStats:
    """Empirical step-bucket statistics from a `prefill_heavy` XProf session."""

    total_steps: int
    mixed_steps: int
    decode_steps: int
    empirical_f_mix: float
    median_mixed_ms: float
    median_decode_ms: float
    decode_spill_steps: int
    decode_spill_frac: float

    def to_dict(self) -> dict[str, Any]:
        return e2e_sweep.round_dict(self, _MIXED_STATS_ROUND)


@dataclasses.dataclass(frozen=True)
class NegativeGapEntry:
    """One modeled operator measured faster than its analytical floor."""

    key: str
    label: str
    phase: str
    measured_ms: float
    roofline_ms: float
    delta_ms: float

    def to_dict(self) -> dict[str, Any]:
        return e2e_sweep.round_dict(self, _NEG_GAP_ROUND)


@dataclasses.dataclass(frozen=True)
class E2EGapsReport:
    """Combined multi-phase E2E headroom & gap ranking report."""

    label: str
    analytical_f_mix: float
    t_mix_sol_ms: float
    t_dec_sol_ms: float
    t_avg_sol_ms: float
    t_mix_measured_ms: float
    t_dec_measured_ms: float
    t_avg_measured_ms: float
    current_sol_tps: float
    target_sol_tps: float
    predicted_e2e_tps: float
    achieved_pct_current_sol: float
    achieved_pct_target_sol: float
    pf_hlo_ok: bool | None
    dec_hlo_ok: bool | None
    mixed_stats: MixedSessionStats | None
    gaps: tuple[E2EGapEntry, ...]
    moe_decode_routing_scale: float | None = None
    unmodeled_gaps: tuple[E2EGapEntry, ...] = ()
    negative_gaps: tuple[NegativeGapEntry, ...] = ()
    warnings: tuple[str, ...] = ()
    coverage_pct: float = 100.0
    profiled_devices: int = 0
    expected_devices: int = 0
    effective_f_mix: float | None = None
    f_mix_source: str = 'analytical'

    def stopping_signal(self) -> dict[str, Any]:
        """Computes structured hill-climb continuation/routing signals."""
        modeled_gaps = [
            g for g in self.gaps
            if (g.kind == 'row' and not g.key.startswith('ovh_'))
            or g.key in _ACTIONABLE_OVH_KEYS
        ]
        top_gap_pct = modeled_gaps[0].e2e_delta_pct if modeled_gaps else 0.0
        top_decode = (max(modeled_gaps, key=lambda g: g.dec_gap_ms) if any(
            g.dec_gap_ms > 0.0 for g in modeled_gaps) else None)
        top_actionable = next(
            (g for g in modeled_gaps
             if _ROUTE_BY_KEY.get(g.key) in ('kernel', 'code', 'config')),
            modeled_gaps[0] if modeled_gaps else None,
        )
        top_act_pct = top_actionable.e2e_delta_pct if top_actionable else 0.0
        route = (_ROUTE_BY_KEY.get(top_actionable.key, 'code')
                 if top_actionable else None)
        top_any_gap_pct = max(top_gap_pct, top_act_pct)
        continue_rec = top_any_gap_pct >= 8.0 or (
            top_any_gap_pct >= 4.0 and
            (self.achieved_pct_current_sol < 85.0
             or self.achieved_pct_target_sol < 75.0))
        unmodeled_pct = sum(g.e2e_delta_pct for g in self.unmodeled_gaps)
        hlo_failed = (self.pf_hlo_ok is not None
                      and not self.pf_hlo_ok) or (self.dec_hlo_ok is not None
                                                  and not self.dec_hlo_ok)
        low_coverage_guard = (self.coverage_pct < _LOW_COVERAGE_THRESHOLD_PCT
                              or hlo_failed)
        severe_collapse = (hlo_failed or self.coverage_pct
                           < _SEVERE_COVERAGE_COLLAPSE_PCT)
        if (severe_collapse and unmodeled_pct >= 4.0
                and (self.achieved_pct_current_sol < 85.0
                     or self.achieved_pct_target_sol < 75.0)):
            continue_rec = True
        return {
            'top_gap_pct':
            round(top_gap_pct, 2),
            'below_2pct_floor':
            top_gap_pct < 2.0 and not low_coverage_guard,
            'top_decode_gap_key':
            top_decode.key if top_decode else None,
            'top_decode_gap_pct':
            round(top_decode.e2e_delta_pct, 2) if top_decode else 0.0,
            'top_actionable_gap_key':
            top_actionable.key if top_actionable else None,
            'top_actionable_gap_pct':
            round(top_act_pct, 2),
            'recommended_route':
            route,
            'continue_recommended':
            continue_rec,
            'low_coverage_guard':
            low_coverage_guard,
            'moe_decode_routing_scale':
            (round(self.moe_decode_routing_scale, 3)
             if self.moe_decode_routing_scale is not None else None),
            'sol_violation_count':
            len(self.negative_gaps),
            'coverage_pct':
            round(self.coverage_pct, 2),
            'unmodeled_upper_bound_pct':
            round(unmodeled_pct, 2),
        }

    def to_dict(self) -> dict[str, Any]:
        eff_f = (self.effective_f_mix if self.effective_f_mix is not None else
                 self.analytical_f_mix)
        return {
            'schema_version': e2e_sweep.SCHEMA_VERSION,
            'sharding': self.label,
            'hlo_check': {
                'prefill_ok': self.pf_hlo_ok,
                'decode_ok': self.dec_hlo_ok,
            },
            'coverage_pct': round(self.coverage_pct, 2),
            'device_coverage': {
                'profiled_devices': self.profiled_devices,
                'expected_devices': self.expected_devices,
            },
            'step_mix': {
                'analytical_f_mix':
                round(self.analytical_f_mix, 4),
                'effective_f_mix':
                round(eff_f, 4),
                'f_mix_source':
                self.f_mix_source,
                't_mix_sol_ms':
                round(self.t_mix_sol_ms, 2),
                't_dec_sol_ms':
                round(self.t_dec_sol_ms, 2),
                't_avg_sol_ms':
                round(self.t_avg_sol_ms, 2),
                't_mix_measured_ms':
                round(self.t_mix_measured_ms, 2),
                't_dec_measured_ms':
                round(self.t_dec_measured_ms, 2),
                't_avg_measured_ms':
                round(self.t_avg_measured_ms, 2),
                'predicted_e2e_tps':
                round(self.predicted_e2e_tps, 1),
                'empirical_mixed':
                self.mixed_stats.to_dict() if self.mixed_stats else None,
            },
            'ceilings': {
                'current_config_sol_tps': round(self.current_sol_tps, 1),
                'target_sol_tps': round(self.target_sol_tps, 1),
                'achieved_pct_current_sol':
                round(self.achieved_pct_current_sol, 1),
                'achieved_pct_target_sol': round(self.achieved_pct_target_sol,
                                                 1),
            },
            'stopping_signal': self.stopping_signal(),
            'e2e_biggest_gaps': [g.to_dict() for g in self.gaps],
            'unmodeled_upper_bound':
            [g.to_dict() for g in self.unmodeled_gaps],
            'negative_gaps': [n.to_dict() for n in self.negative_gaps],
            'warnings': list(self.warnings),
        }


def extract_gap_maps(comp: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Extracts signed and clamped gap records per key from one phase.

    When a fused kernel row absorbs sibling modeled rows whose standalone
    `measured_ms < roofline_ms`, folds their unmeasured floor deficits into the
    host row (and overlaps EP collective floors via `max(compute, comm)`).
    """
    out: dict[str, dict[str, Any]] = {}
    fused_into_by_key: dict[str, list[str]] = {}
    for row in comp.get('rows', ()):
        meas = float(row['measured_ms'])
        raw_gap = float(row['gap_ms'])
        sol = float(row.get('roofline_ms', meas - raw_gap))
        key = row['key']
        out[key] = {
            'label': row['label'],
            'kind': 'row',
            'raw_gap_ms': meas - sol,
            'gap_ms': max(0.0, meas - sol),
            'measured_ms': meas,
            'roofline_ms': sol,
            'top': list(row.get('top', ())),
        }
        fi = row.get('fused_into')
        if fi:
            fused_into_by_key[key] = [str(pair[0]) for pair in fi if pair]

    absorbed_compute: dict[str, float] = {}
    absorbed_comm: dict[str, float] = {}
    for sub_key, hosts in fused_into_by_key.items():
        sub = out.get(sub_key)
        if (sub is None or sub['measured_ms'] >= sub['roofline_ms']
                or len(hosts) != 1):
            continue
        host_key = hosts[0]
        host = out.get(host_key)
        if host is None or host['measured_ms'] <= 1e-9:
            continue
        sub_sol_deficit = max(0.0, sub['roofline_ms'] - sub['measured_ms'])
        if sub_key in _OVERLAPPED_COMM_KEYS:
            absorbed_comm[host_key] = (absorbed_comm.get(host_key, 0.0) +
                                       sub_sol_deficit)
        else:
            absorbed_compute[host_key] = (absorbed_compute.get(host_key, 0.0) +
                                          sub_sol_deficit)
        sub['roofline_ms'] = sub['measured_ms']
        sub['raw_gap_ms'] = 0.0
        sub['gap_ms'] = 0.0

    for host_key in set(absorbed_compute) | set(absorbed_comm):
        host = out[host_key]
        compute_sol = host['roofline_ms'] + absorbed_compute.get(host_key, 0.0)
        comm_sol = absorbed_comm.get(host_key, 0.0)
        eff_sol = max(compute_sol, comm_sol)
        host['roofline_ms'] = eff_sol
        host['raw_gap_ms'] = host['measured_ms'] - eff_sol
        host['gap_ms'] = max(0.0, host['raw_gap_ms'])

    for ovh in comp.get('overhead', ()):
        ms = float(ovh['measured_ms'])
        out[ovh['key']] = {
            'label': ovh['label'],
            'kind': 'overhead',
            'raw_gap_ms': ms,
            'gap_ms': max(0.0, ms),
            'measured_ms': ms,
            'roofline_ms': 0.0,
            'top': list(ovh.get('top', ())),
        }
    return out


def combine_e2e_gaps(
    steady_state: roofline_model.SteadyStateE2E,
    *,
    pf_result: xprof_reader.XprofResult,
    pf_roofline: roofline_model.RooflineResult,
    pf_specs: Sequence[collective_cost.CollectiveSpec],
    dec_result: xprof_reader.XprofResult,
    dec_roofline: roofline_model.RooflineResult,
    dec_specs: Sequence[collective_cost.CollectiveSpec],
    pf_hlo_ok: bool | None = None,
    dec_hlo_ok: bool | None = None,
    target_sol_tps: float | None = None,
    mixed_stats: MixedSessionStats | None = None,
    top_n: int = 12,
    top_sub_ops: int = 3,
    measured_f_mix: float | None = None,
    moe_active_expert_frac: float | None = None,
    extra_warnings: Sequence[str] = (),
    profiled_devices: int = 0,
) -> E2EGapsReport:
    """Merges prefill and decode attributions into one E2E-ranked gap list.

    `measured_f_mix` (optional `[0, 1]`) overrides analytical `f_mix` for E2E
    gap weighting when supplied from an empirical mixed trace.
    """
    if measured_f_mix is not None and not (0.0 <= measured_f_mix <= 1.0):
        raise ValueError(
            f'measured_f_mix must be in [0, 1], got {measured_f_mix}')
    if moe_active_expert_frac is not None and not (0.0 < moe_active_expert_frac
                                                   <= 1.0):
        raise ValueError('moe_active_expert_frac must be in (0, 1], got'
                         f' {moe_active_expert_frac}')

    pf_comp = xprof_reader.comparison_dict(pf_result, pf_roofline, pf_specs,
                                           max(top_sub_ops, 5))
    dec_comp = xprof_reader.comparison_dict(dec_result, dec_roofline,
                                            dec_specs, max(top_sub_ops, 5))
    pf_map = extract_gap_maps(pf_comp)
    dec_map = extract_gap_maps(dec_comp)

    warnings: list[str] = []

    def _add_warn(msg: str) -> None:
        if msg and msg not in warnings:
            warnings.append(msg)

    for w in pf_result.warnings:
        _add_warn(f'[prefill] {w}')
    for w in dec_result.warnings:
        _add_warn(f'[decode] {w}')
    for w in extra_warnings:
        _add_warn(w)

    moe_routing_scale: float | None = None
    t_dec_sol_adj = steady_state.t_dec_ms
    if 'moe_gate_up' in dec_map and 'moe_down' in dec_map:
        gu_dec = dec_map['moe_gate_up']
        dn_dec = dec_map['moe_down']
        sol_gu, sol_dn = gu_dec['roofline_ms'], dn_dec['roofline_ms']
        meas_gu, meas_dn = gu_dec['measured_ms'], dn_dec['measured_ms']
        if moe_active_expert_frac is not None and sol_gu > 0.0 and sol_dn > 0.0:
            moe_routing_scale = moe_active_expert_frac
            new_sol_gu = sol_gu * moe_active_expert_frac
            new_sol_dn = sol_dn * moe_active_expert_frac
            delta_sol = (sol_gu - new_sol_gu) + (sol_dn - new_sol_dn)
            gu_dec['roofline_ms'] = new_sol_gu
            gu_dec['raw_gap_ms'] = meas_gu - new_sol_gu
            gu_dec['gap_ms'] = max(0.0, meas_gu - new_sol_gu)
            dn_dec['roofline_ms'] = new_sol_dn
            dn_dec['raw_gap_ms'] = meas_dn - new_sol_dn
            dn_dec['gap_ms'] = max(0.0, meas_dn - new_sol_dn)
            t_dec_sol_adj = max(0.1, steady_state.t_dec_ms - delta_sol)
        elif (sol_gu > 0.0 and sol_dn > 0.0 and meas_gu > 0.0
              and meas_gu < sol_gu - 1e-6 and 1.7 <= (sol_gu / sol_dn) <= 2.3):
            _add_warn(
                f'Gated MoE decode moe_gate_up measured ({meas_gu:.2f} ms) <'
                f' uniform routing floor ({sol_gu:.2f} ms); likely non-uniform'
                ' Zipf routing. Supply measured moe_active_expert_frac from'
                ' router top-k counts to adjust.')

    neg_gaps: list[NegativeGapEntry] = []
    for phase_name, pmap in (('prefill', pf_map), ('decode', dec_map)):
        for key in sorted(pmap):
            info = pmap[key]
            if info['kind'] == 'row' and info['raw_gap_ms'] < -1e-6:
                neg_gaps.append(
                    NegativeGapEntry(
                        key=key,
                        label=str(info['label']),
                        phase=phase_name,
                        measured_ms=info['measured_ms'],
                        roofline_ms=info['roofline_ms'],
                        delta_ms=info['raw_gap_ms'],
                    ))
    neg_gaps.sort(key=lambda n: n.delta_ms)

    analytical_f_mix = steady_state.mixed_step_frac
    if measured_f_mix is not None:
        f_mix = measured_f_mix
        f_mix_source = 'measured'
    else:
        f_mix = analytical_f_mix
        f_mix_source = 'analytical'

    if (mixed_stats is not None
            and abs(mixed_stats.empirical_f_mix - f_mix) > 0.30):
        _add_warn(
            'Burst-capture step-mix skew: empirical_f_mix='
            f'{mixed_stats.empirical_f_mix:.3f} diverges from {f_mix_source}'
            f' f_mix={f_mix:.3f} (>0.30).')

    expected_devices = steady_state.tp * steady_state.dp
    if 0 < profiled_devices < expected_devices:
        _add_warn(f'Partial device coverage: profiled {profiled_devices} of'
                  f' {expected_devices} expected TPU devices.')

    t_avg_sol_adj = f_mix * steady_state.t_mix_ms + (1.0 -
                                                     f_mix) * t_dec_sol_adj
    current_sol_tps_adj = ((steady_state.dp * steady_state.n_dec_per_copy) /
                           (t_avg_sol_adj / 1000.0) if t_avg_sol_adj > 0.0 else
                           steady_state.output_tok_s)
    pf_is_pure = pf_roofline.env.get('decode_seqs', 0.0) <= 0.0
    piggyback_dec_ms = sum(dec_map[k]['measured_ms']
                           for k in _RAGGED_DECODE_KEYS if k in dec_map)
    pf_model_ms = float(pf_comp.get('model_ms', pf_comp.get('busy_ms', 0.0)))
    dec_model_ms = float(dec_comp.get('model_ms', dec_comp.get('busy_ms',
                                                               0.0)))
    t_mix_meas = pf_model_ms + (piggyback_dec_ms if pf_is_pure else 0.0)
    t_dec_meas = dec_model_ms
    t_avg_meas = f_mix * t_mix_meas + (1.0 - f_mix) * t_dec_meas
    pred_tps = ((steady_state.dp * steady_state.n_dec_per_copy) /
                (t_avg_meas / 1000.0) if t_avg_meas > 0.0 else 0.0)

    modeled_entries: list[E2EGapEntry] = []
    unmodeled_entries: list[E2EGapEntry] = []
    modeled_e2e_meas = 0.0
    unmodeled_e2e_meas = 0.0

    for key in sorted(set(pf_map) | set(dec_map)):
        pf_info = pf_map.get(key)
        dec_info = dec_map.get(key)
        pf_gap = pf_info['gap_ms'] if pf_info else 0.0
        dec_gap = dec_info['gap_ms'] if dec_info else 0.0
        pf_meas = pf_info['measured_ms'] if pf_info else 0.0
        dec_meas = dec_info['measured_ms'] if dec_info else 0.0

        if key in _RAGGED_DECODE_KEYS:
            weight_rule = 'ragged_decode_100pct'
            e2e_ms, e2e_meas = dec_gap, dec_meas
            pf_w, dec_w = 0.0, 1.0
        elif key in _PREFILL_ONLY_KEYS:
            weight_rule = 'prefill_only'
            e2e_ms, e2e_meas = f_mix * pf_gap, f_mix * pf_meas
            pf_w, dec_w = f_mix, 0.0
        else:
            weight_rule = 'shared'
            e2e_ms = f_mix * pf_gap + (1.0 - f_mix) * dec_gap
            e2e_meas = f_mix * pf_meas + (1.0 - f_mix) * dec_meas
            pf_w, dec_w = f_mix, 1.0 - f_mix

        meta_info = pf_info or dec_info
        if meta_info is None:
            continue
        is_actionable_ovh = key in _ACTIONABLE_OVH_KEYS
        is_unmodeled = (meta_info['kind'] == 'overhead'
                        or key.startswith('ovh_')) and not is_actionable_ovh
        if is_unmodeled:
            unmodeled_e2e_meas += e2e_meas
        else:
            modeled_e2e_meas += e2e_meas

        if e2e_ms <= 1e-6:
            continue

        sub_ops: list[SubOpContribution] = []
        if pf_info and pf_w > 0.0:
            for lab, ms in pf_info['top']:
                sub_ops.append(
                    SubOpContribution(
                        label=str(lab),
                        phase='prefill',
                        raw_ms=float(ms),
                        e2e_weighted_ms=pf_w * float(ms),
                    ))
        if dec_info and dec_w > 0.0:
            for lab, ms in dec_info['top']:
                sub_ops.append(
                    SubOpContribution(
                        label=str(lab),
                        phase='decode',
                        raw_ms=float(ms),
                        e2e_weighted_ms=dec_w * float(ms),
                    ))
        sub_ops.sort(key=lambda s: -s.e2e_weighted_ms)

        entry = E2EGapEntry(
            rank=0,
            key=key,
            label=str(meta_info['label']),
            kind=str(meta_info['kind']),
            weight_rule=weight_rule,
            pf_gap_ms=pf_gap,
            dec_gap_ms=dec_gap,
            pf_measured_ms=pf_meas,
            dec_measured_ms=dec_meas,
            e2e_delta_ms=e2e_ms,
            e2e_delta_pct=((e2e_ms / t_avg_meas *
                            100.0) if t_avg_meas > 0.0 else 0.0),
            lever_hint=_LEVER_HINTS.get(
                key,
                'unmodeled_overhead' if is_unmodeled else 'gemm_or_kernel'),
            sub_ops=tuple(sub_ops[:top_sub_ops]),
            route=None if is_unmodeled else _ROUTE_BY_KEY.get(key),
        )
        if is_unmodeled:
            unmodeled_entries.append(entry)
        else:
            modeled_entries.append(entry)

    total_e2e_meas = modeled_e2e_meas + unmodeled_e2e_meas
    coverage_pct = (100.0 * modeled_e2e_meas /
                    total_e2e_meas if total_e2e_meas > 0.0 else 100.0)

    modeled_entries.sort(key=lambda entry: -entry.e2e_delta_ms)
    ranked_modeled = tuple(
        dataclasses.replace(entry, rank=idx)
        for idx, entry in enumerate(modeled_entries[:top_n], 1))
    unmodeled_entries.sort(key=lambda entry: -entry.e2e_delta_ms)
    ranked_unmodeled = tuple(
        dataclasses.replace(entry, rank=idx)
        for idx, entry in enumerate(unmodeled_entries[:top_n], 1))
    eff_target = max(
        current_sol_tps_adj,
        target_sol_tps if target_sol_tps is not None and target_sol_tps > 0.0
        else current_sol_tps_adj,
    )
    return E2EGapsReport(
        label=steady_state.label,
        analytical_f_mix=analytical_f_mix,
        t_mix_sol_ms=steady_state.t_mix_ms,
        t_dec_sol_ms=t_dec_sol_adj,
        t_avg_sol_ms=t_avg_sol_adj,
        t_mix_measured_ms=t_mix_meas,
        t_dec_measured_ms=t_dec_meas,
        t_avg_measured_ms=t_avg_meas,
        current_sol_tps=current_sol_tps_adj,
        target_sol_tps=eff_target,
        predicted_e2e_tps=pred_tps,
        achieved_pct_current_sol=(pred_tps / current_sol_tps_adj *
                                  100.0 if current_sol_tps_adj > 0.0 else 0.0),
        achieved_pct_target_sol=(pred_tps / eff_target *
                                 100.0 if eff_target > 0.0 else 0.0),
        pf_hlo_ok=pf_hlo_ok,
        dec_hlo_ok=dec_hlo_ok,
        mixed_stats=mixed_stats,
        gaps=ranked_modeled,
        moe_decode_routing_scale=moe_routing_scale,
        unmodeled_gaps=ranked_unmodeled,
        negative_gaps=tuple(neg_gaps),
        warnings=tuple(warnings),
        coverage_pct=coverage_pct,
        profiled_devices=profiled_devices,
        expected_devices=expected_devices,
        effective_f_mix=f_mix,
        f_mix_source=f_mix_source,
    )


def summarize_mixed_session(
    traces: Sequence[xprof_reader.CoreTrace], ) -> MixedSessionStats | None:
    """Classifies main-program step runs in a `prefill_heavy` trace by duration."""
    step_ms: list[float] = []
    for trace in traces:
        for run in trace.runs:
            dur_ms = (run.end_ps - run.start_ps) / 1e9
            if dur_ms >= 4.0:
                step_ms.append(dur_ms)
    if not step_ms:
        return None

    lo, hi = min(step_ms), max(step_ms)
    if hi >= 2.0 * lo:
        threshold = (lo * hi)**0.5
        mixed = [d for d in step_ms if d >= threshold]
        decode = [d for d in step_ms if d < threshold]
    elif statistics.median(step_ms) >= 30.0:
        mixed, decode = step_ms, []
    else:
        mixed, decode = [], step_ms

    med_mixed = statistics.median(mixed) if mixed else 0.0
    med_decode = statistics.median(decode) if decode else 0.0
    spills = [d for d in decode if med_decode > 0.0 and d > 1.3 * med_decode]
    return MixedSessionStats(
        total_steps=len(step_ms),
        mixed_steps=len(mixed),
        decode_steps=len(decode),
        empirical_f_mix=len(mixed) / len(step_ms),
        median_mixed_ms=med_mixed,
        median_decode_ms=med_decode,
        decode_spill_steps=len(spills),
        decode_spill_frac=(len(spills) / len(decode)) if decode else 0.0,
    )


def analyze_single_tpu_phase(
    session_dir: str,
    extracted: hf_model.Extracted,
    *,
    preloaded: (tuple[Sequence[xprof_reader.CoreTrace], Mapping[int, Any]]
                | None) = None,
) -> tuple[
        xprof_reader.XprofResult,
        roofline_model.RooflineResult,
        list[collective_cost.CollectiveSpec],
        bool | None,
        str,
]:
    """Evaluates roofline and TPU HLO-DAG attribution for one phase session."""
    import tpu_attribution  # pylint: disable=g-import-not-at-top

    prog = extracted.program
    if prog is None:
        raise ValueError('Expected PhaseProgram for TPU E2E gap analysis.')
    colls = list(prog.collectives)
    roof = roofline_model.evaluate(extracted.params, colls, program=prog)
    if preloaded is not None:
        traces, modules = preloaded
    else:
        traces, modules = xprof_reader.read_session(session_dir)
    steps = tpu_attribution.find_step_programs(traces, roof.env, prog)
    xr = tpu_attribution.analyze(traces,
                                 prog,
                                 roof.env,
                                 steps,
                                 modules=modules)
    fused_comm_counts = {
        rk: round(rm.fused_kernels)
        for rk, rm in xr.rows.items()
        if rm.fused_into and rk in _OVERLAPPED_COMM_KEYS
    }
    colls_to_check = []
    for c in colls:
        fused_n = fused_comm_counts.get(c.row, 0)
        if fused_n <= 0:
            colls_to_check.append(c)
            continue
        exp_n = round(expr.evaluate(c.count, roof.env))
        rem_n = max(0, exp_n - fused_n)
        if rem_n > 0:
            colls_to_check.append(dataclasses.replace(c, count=str(rem_n)))
    rows, missing = tpu_attribution.compiled_collectives(modules, steps)
    has_main_hlo = bool(rows) or (steps.main not in missing)
    chk = (hlo_collectives.check(colls_to_check, roof.env, rows)
           if has_main_hlo else None)
    chk_ok = chk.ok() if chk is not None else None
    chk_detail = ''
    if chk is not None and not chk.ok():
        chk_detail = '; '.join(
            f'{m.key}: expected {round(m.expected_count)}x'
            f'{m.expected_payload:.0f}B, matched {m.matched_count}'
            for m in chk.matches
            if m.matched_count != round(m.expected_count) or any(
                abs(p - m.expected_payload) > 0.30 * m.expected_payload
                for p in m.hlo_payloads))
    return xr, roof, colls, chk_ok, chk_detail


def analyze_tpu_e2e_gaps(
    hf_text: str,
    serving_text: str,
    *,
    prefill_session_dir: str,
    decode_session_dir: str,
    mixed_session_dir: str = '',
    concurrency: int | None = None,
    chunk_budget: int | None = None,
    isl: int | None = None,
    osl: int | None = None,
    overrides: Mapping[str, float] | None = None,
    target_precision: str = 'fp8_full',
    top_n: int = 12,
    min_tp: int = 1,
    gpu_memory_utilization: float | None = None,
    max_num_seqs: int | None = None,
    clock_mode: str = 'xprof',
    measured_f_mix: float | None = None,
    moe_active_expert_frac: float | None = None,
    strict_hlo_check: bool = True,
) -> E2EGapsReport:
    """Runs end-to-end TPU HLO-DAG gap attribution across prefill and decode."""
    import tpu_attribution  # pylint: disable=g-import-not-at-top
    import tpu_op_match  # pylint: disable=g-import-not-at-top

    eff_serving_text = e2e_sweep.apply_precision_preset(serving_text,
                                                        'current',
                                                        clock_mode=clock_mode)
    dec_ex = hf_model.extract(hf_text, eff_serving_text, phase='decode')
    pf_ex = hf_model.extract(hf_text, eff_serving_text, phase='prefill')
    if overrides:
        dec_ex = hf_model.override(dec_ex, dict(overrides), '--set')
        pf_ex = hf_model.override(pf_ex, dict(overrides), '--set')
    if dec_ex.program is None or pf_ex.program is None:
        raise ValueError('Expected PhaseProgram from hf_model.extract.')

    eff_conc = concurrency
    eff_chunk = chunk_budget
    ss = roofline_model.steady_state_e2e(
        dec_ex.program,
        pf_ex.program,
        concurrency=eff_conc,
        chunk_budget=eff_chunk,
        isl=isl,
        osl=osl,
        max_num_seqs=max_num_seqs,
    )

    extra_warnings: list[str] = list(dec_ex.warnings)
    pf_preloaded = xprof_reader.read_session(prefill_session_dir,
                                             warnings=extra_warnings)
    dec_preloaded = xprof_reader.read_session(decode_session_dir,
                                              warnings=extra_warnings)

    pf_roof_init = roofline_model.evaluate(pf_ex.params,
                                           list(pf_ex.program.collectives),
                                           program=pf_ex.program)
    dec_roof_init = roofline_model.evaluate(dec_ex.params,
                                            list(dec_ex.program.collectives),
                                            program=dec_ex.program)
    pf_inferred = tpu_attribution.infer_compiled_tokens(
        pf_preloaded[0], pf_roof_init.env, pf_ex.program)
    dec_inferred = tpu_attribution.infer_compiled_tokens(
        dec_preloaded[0], dec_roof_init.env, dec_ex.program)
    pf_want = round(
        pf_roof_init.env.get('hf_tok', pf_roof_init.env.get('tokens', 0.0)))
    dec_want = round(
        dec_roof_init.env.get('hf_tok', dec_roof_init.env.get('tokens', 0.0)))
    raw_serving: dict[str, Any] = json.loads(eff_serving_text)
    changed_pf = pf_inferred is not None and pf_inferred != pf_want
    changed_dec = dec_inferred is not None and dec_inferred != dec_want
    changed_act_dtype = False
    w_dtype_raw = str(raw_serving.get('weight_dtype') or '').strip().lower()
    if (w_dtype_raw in _W8A8_WEIGHT_DTYPES and not raw_serving.get('act_dtype')
            and (tpu_op_match.traces_show_w8a8_fp8(pf_preloaded[0])
                 or tpu_op_match.traces_show_w8a8_fp8(dec_preloaded[0]))):
        raw_serving['act_dtype'] = raw_serving['weight_dtype']
        changed_act_dtype = True
        inferred_a = raw_serving['act_dtype']
        msg = ('Trace shows W8A8 activation quantization while --act_dtype was'
               f' omitted; auto-inferred act_dtype={inferred_a!r}'
               ' (pass --act_dtype bf16 explicitly for W8A16).')
        extra_warnings.append(msg)
        print(f'[sol_analyzer] Note: {msg}', file=sys.stderr)
    if changed_pf and pf_inferred is not None:
        msg = (
            f'Prefill trace compiled for {pf_inferred} tokens/step'
            f' (requested {pf_want}); auto-aligned chunk_budget to {pf_inferred}.'
        )
        extra_warnings.append(msg)
        print(f'[sol_analyzer] Note: {msg}', file=sys.stderr)
        raw_serving['prefill_tokens'] = pf_inferred
        eff_chunk = pf_inferred
    if changed_dec and dec_inferred is not None:
        aligned_slice_c = dec_inferred * max(1, ss.dp)
        msg = (
            f'Decode trace compiled for {dec_inferred} tokens/replica'
            f' (DP={ss.dp} -> slice concurrency={aligned_slice_c}, requested'
            f' {dec_want}/replica); auto-aligned concurrency to {aligned_slice_c}.'
        )
        extra_warnings.append(msg)
        print(f'[sol_analyzer] Note: {msg}', file=sys.stderr)
        if (pf_inferred is not None and dec_inferred == pf_inferred
                and dec_inferred >= 512 and dec_want > 0
                and dec_inferred >= 4 * dec_want):
            pad_msg = (
                f'Decode trace compiled for {dec_inferred} tokens/replica'
                f' (matching prefill chunk {pf_inferred}, >> requested'
                f' {dec_want}); verify whether decode capture hit a prefill'
                ' or padded bucket.')
            extra_warnings.append(pad_msg)
            print(f'[sol_analyzer] Warning: {pad_msg}', file=sys.stderr)
        raw_serving['batch'] = aligned_slice_c
        eff_conc = aligned_slice_c
    if changed_pf or changed_dec or changed_act_dtype:
        eff_serving_text = json.dumps(raw_serving)
        if changed_dec or changed_act_dtype:
            dec_ex = hf_model.extract(hf_text,
                                      eff_serving_text,
                                      phase='decode')
            if overrides:
                dec_ex = hf_model.override(dec_ex, dict(overrides), '--set')
        if changed_pf or changed_act_dtype:
            pf_ex = hf_model.extract(hf_text,
                                     eff_serving_text,
                                     phase='prefill')
            if overrides:
                pf_ex = hf_model.override(pf_ex, dict(overrides), '--set')
        if dec_ex.program is None or pf_ex.program is None:
            raise ValueError(
                'Expected PhaseProgram after trace bucket alignment.')
        ss = roofline_model.steady_state_e2e(
            dec_ex.program,
            pf_ex.program,
            concurrency=eff_conc,
            chunk_budget=eff_chunk,
            isl=isl,
            osl=osl,
            max_num_seqs=max_num_seqs,
        )

    pf_xr, pf_roof, pf_colls, pf_ok, pf_detail = analyze_single_tpu_phase(
        prefill_session_dir, pf_ex, preloaded=pf_preloaded)
    dec_xr, dec_roof, dec_colls, dec_ok, dec_detail = analyze_single_tpu_phase(
        decode_session_dir, dec_ex, preloaded=dec_preloaded)
    pf_failed = pf_ok is not None and not pf_ok
    dec_failed = dec_ok is not None and not dec_ok
    if strict_hlo_check and (pf_failed or dec_failed):
        bad = []
        if pf_failed:
            bad.append(f'prefill ({pf_detail or "collective mismatch"})')
        if dec_failed:
            bad.append(f'decode ({dec_detail or "collective mismatch"})')
        raise ValueError(
            'HLO collective check failed for ' + '; '.join(bad) +
            '. Verify --tp/--dp/--ep/--weight_dtype match the profiled trace'
            ' (or pass strict_hlo_check=False / --allow_hlo_mismatch to inspect).'
        )

    mixed_stats = None
    if mixed_session_dir:
        mixed_traces, _ = xprof_reader.read_session(mixed_session_dir,
                                                    warnings=extra_warnings)
        mixed_stats = summarize_mixed_session(mixed_traces)

    target_tps: float | None = None
    if target_precision in e2e_sweep.PRECISION_PRESETS:
        target_sweep = e2e_sweep.run_e2e_sweep(
            hf_text,
            eff_serving_text,
            allowed_precisions=(target_precision, ),
            concurrency=eff_conc,
            chunk_budget=eff_chunk,
            isl=isl,
            osl=osl,
            overrides=overrides,
            min_tp=min_tp,
            gpu_memory_utilization=gpu_memory_utilization,
            max_num_seqs=max_num_seqs,
            clock_mode=clock_mode,
        )
        if target_sweep.target_best is not None:
            target_tps = target_sweep.target_best.result.output_tok_s

    profiled_devs = max(len(pf_preloaded[0]), len(dec_preloaded[0]))
    return combine_e2e_gaps(
        ss,
        pf_result=pf_xr,
        pf_roofline=pf_roof,
        pf_specs=pf_colls,
        dec_result=dec_xr,
        dec_roofline=dec_roof,
        dec_specs=dec_colls,
        pf_hlo_ok=pf_ok,
        dec_hlo_ok=dec_ok,
        target_sol_tps=target_tps,
        mixed_stats=mixed_stats,
        top_n=top_n,
        measured_f_mix=measured_f_mix,
        moe_active_expert_frac=moe_active_expert_frac,
        extra_warnings=extra_warnings,
        profiled_devices=profiled_devs,
    )
