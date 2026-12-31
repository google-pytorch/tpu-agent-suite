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
"""Steady-state E2E `(TP x DP) x Precision` sharding sweeps and KV frontier."""

from __future__ import annotations

import dataclasses
import json
import math
import types
from collections.abc import Mapping, Sequence
from typing import Any

import hf_model
import hw_config
import roofline_model

SCHEMA_VERSION = '2.1'

DEFAULT_ALLOWED_PRECISIONS: tuple[str, ...] = (
    'bf16',
    'bf16_fp8kv',
    'fp8_online_unfused',
    'fp8_online_bf16kv',
    'fp8_selective',
    'fp8_full',
)

UnsupportedModelFamilyError = hf_model.UnsupportedModelConfigError

_CAPACITY_MNBT_LADDER: tuple[int, ...] = (256, 512, 1024, 2048)
_CAPACITY_MAX_CONCURRENCY = 2048

_PRESET_BASE_FIELDS: dict[str, str | None] = {
    'weight_dtype': 'bf16',
    'act_dtype': 'bf16',
    'kv_cache_dtype': 'fp8',
    'gdn_state_dtype': 'fp32',
    'mlp_dtype': None,
    'moe_dtype': None,
    'shared_dtype': None,
    'attn_proj_dtype': None,
    'mla_dtype': None,
    'kda_dtype': None,
    'dsa_wq_dtype': None,
    'gdn_in_proj_dtype': None,
    'gdn_ba_proj_dtype': None,
    'gdn_out_proj_dtype': None,
    'lm_head_dtype': None,
}

_FP8_SELECTIVE_OVERRIDES: dict[str, str | None] = {
    'weight_dtype': 'fp8',
    'act_dtype': 'fp8',
    'mlp_dtype': 'fp8',
    'attn_proj_dtype': 'fp8',
    'gdn_in_proj_dtype': 'fp8',
    'gdn_ba_proj_dtype': 'bf16',
    'gdn_out_proj_dtype': 'bf16',
    'lm_head_dtype': 'bf16',
}


@dataclasses.dataclass(frozen=True)
class PrecisionPreset:
    """Named operand and per-module precision overrides for `ServingConfig`."""

    name: str
    description: str
    fields: Mapping[str, str | None]
    l2_step_overhead_frac: float = 0.0


def _preset(
    name: str,
    description: str,
    *,
    l2_step_overhead_frac: float = 0.0,
    **overrides: str | None,
) -> PrecisionPreset:
    fields = dict(_PRESET_BASE_FIELDS)
    fields.update(overrides)
    return PrecisionPreset(
        name=name,
        description=description,
        fields=types.MappingProxyType(fields),
        l2_step_overhead_frac=l2_step_overhead_frac,
    )


PRECISION_PRESETS: Mapping[str, PrecisionPreset] = types.MappingProxyType({
    'current':
    PrecisionPreset(
        name='current',
        description='Exact dtypes from serving config verbatim',
        fields=types.MappingProxyType({}),
    ),
    'bf16':
    _preset(
        'bf16',
        'All BF16 weights/act/KV, FP32 linear-attn state',
        kv_cache_dtype='bf16',
    ),
    'bf16_fp8kv':
    _preset('bf16_fp8kv', 'BF16 weights/act, FP8 KV cache'),
    'fp8_moe':
    _preset(
        'fp8_moe',
        'FP8 W/A on routed MoE, BF16 dense/attn/head, FP8 KV',
        mlp_dtype='bf16',
        moe_dtype='fp8',
        shared_dtype='bf16',
        attn_proj_dtype='bf16',
        mla_dtype='bf16',
        kda_dtype='bf16',
        dsa_wq_dtype='bf16',
        lm_head_dtype='bf16',
    ),
    'fp8_w8a16':
    _preset(
        'fp8_w8a16',
        'Weight-only FP8 (W8A16, no dynamic act quant), FP8 KV, FP32 SSM',
        weight_dtype='fp8',
        gdn_ba_proj_dtype='bf16',
        gdn_out_proj_dtype='bf16',
        lm_head_dtype='bf16',
    ),
    'fp8_mlp_attn':
    _preset(
        'fp8_mlp_attn',
        'FP8 W/A on MLP+Attn, FP8 KV, BF16 linear-attn, FP32 SSM',
        mlp_dtype='fp8',
        moe_dtype='bf16',
        shared_dtype='fp8',
        attn_proj_dtype='fp8',
        mla_dtype='fp8',
        kda_dtype='bf16',
        dsa_wq_dtype='bf16',
        gdn_in_proj_dtype='bf16',
        gdn_ba_proj_dtype='bf16',
        gdn_out_proj_dtype='bf16',
        lm_head_dtype='bf16',
    ),
    'fp8_online_unfused':
    _preset(
        'fp8_online_unfused',
        ('L2 expected online FP8 W/A (+12% unfused dynamic act-quant'
         ' overhead), FP8 KV, FP32 SSM'),
        l2_step_overhead_frac=0.12,
        **_FP8_SELECTIVE_OVERRIDES,
    ),
    'fp8_online_bf16kv':
    _preset(
        'fp8_online_bf16kv',
        ('fp8_online_unfused with a BF16 KV cache: what online FP8 weights'
         ' serve with when the KV cache dtype stays auto'),
        l2_step_overhead_frac=0.12,
        **_FP8_SELECTIVE_OVERRIDES,
        kv_cache_dtype='bf16',
    ),
    'fp8_selective':
    _preset(
        'fp8_selective',
        ('L1 fused FP8 W/A on FFN+Attn+GDN in_proj_qkvz, BF16'
         ' out_proj/ba/lm_head, FP8 KV, FP32 SSM'),
        **_FP8_SELECTIVE_OVERRIDES,
    ),
    'fp8_full':
    _preset(
        'fp8_full',
        ('L1 full FP8 W/A (incl. out_proj, lm_head, FP8 KV, and BF16 SSM'
         ' state)'),
        **{
            **_FP8_SELECTIVE_OVERRIDES,
            'gdn_state_dtype': 'bf16',
            'gdn_out_proj_dtype': 'fp8',
            'lm_head_dtype': 'fp8',
        },
    ),
})


def round_dict(obj: Any, digits: Mapping[str, int]) -> dict[str, Any]:
    """Converts a dataclass to a dict with per-key float rounding."""
    data = dataclasses.asdict(obj)
    return _round_mapping(data, digits)


def _round_mapping(data: dict[str, Any],
                   digits: Mapping[str, int]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in data.items():
        if isinstance(v, float) and k in digits:
            out[k] = round(v, digits[k])
        elif isinstance(v, (list, tuple)):
            out[k] = [
                _round_mapping(item, digits)
                if isinstance(item, dict) else item for item in v
            ]
        elif isinstance(v, dict):
            out[k] = _round_mapping(v, digits)
        else:
            out[k] = v
    return out


@dataclasses.dataclass(frozen=True)
class SweepPoint:
    """One `(precision, TP x DP)` point from `run_e2e_sweep`."""

    precision: str
    result: roofline_model.SteadyStateE2E
    meets_slo: bool = True
    sol_level: str = 'L1_practical'

    def to_dict(self) -> dict[str, Any]:
        r = self.result
        gb_per_gib = 1024**3 / 1e9
        return {
            'precision': self.precision,
            'sol_level': self.sol_level,
            'label': r.label,
            'tp': r.tp,
            'dp': r.dp,
            'ep': r.ep,
            'expert_tp': r.expert_tp,
            'f_mix': round(r.mixed_step_frac, 4),
            'n_dec_per_copy': round(r.n_dec_per_copy, 2),
            'prefill_tokens_per_mix': round(r.prefill_tokens_per_mix, 1),
            'saturated': r.saturated,
            't_mix_ms': round(r.t_mix_ms, 2),
            't_dec_ms': round(r.t_dec_ms, 2),
            't_avg_ms': round(r.t_avg_ms, 2),
            'ttft_ms': round(r.ttft_ms, 1),
            'itl_ms': round(r.itl_ms, 2),
            'output_tok_s': round(r.output_tok_s, 1),
            'overlapped_output_tok_s': round(r.overlapped_output_tok_s, 1),
            'l0_sol_output_tok_s': round(r.l0_sol_output_tok_s, 1),
            'per_user_tok_s': round(r.per_user_tok_s, 1),
            'mtp_tokens_per_step': round(r.mtp_tokens_per_step, 3),
            'mem_gib': round(r.mem_gb / gb_per_gib, 2),
            'avail_gib': round(r.hbm_avail_gb / gb_per_gib, 2),
            'fits_hbm': r.fits_hbm,
            'meets_slo': self.meets_slo,
        }


_CAPACITY_ROUND = types.MappingProxyType({
    'output_tok_s': 1,
    'overlapped_output_tok_s': 1,
    'ep_overlap_gain_pct': 1,
    'ttft_ms': 1,
    'itl_ms': 2,
    'mem_gib': 2,
    'avail_gib': 2,
})


@dataclasses.dataclass(frozen=True)
class CapacityFrontierPoint:
    """One `(layout, concurrency, MNBT)` point on the KV-HBM frontier."""

    precision: str
    label: str
    tp: int
    dp: int
    ep: int
    expert_tp: int
    concurrency: int
    max_num_seqs_per_replica: int
    chunk_budget: int
    output_tok_s: float
    overlapped_output_tok_s: float
    ep_overlap_gain_pct: float
    ttft_ms: float
    itl_ms: float
    mem_gib: float
    avail_gib: float
    sol_level: str = 'L1_practical'

    def to_dict(self) -> dict[str, Any]:
        return round_dict(self, _CAPACITY_ROUND)


@dataclasses.dataclass(frozen=True)
class E2ESweepReport:
    """Complete `(TP x DP) x Precision` pre-launch sweep report."""

    model_name: str
    hardware_name: str
    devices: int
    bf16_tflops: float
    hbm_gb_s: float
    isl: int
    osl: int
    concurrency: int
    chunk_budget: int
    allowed_precisions: tuple[str, ...]
    precision_locked: bool
    baseline_best: SweepPoint | None
    target_best: SweepPoint | None
    sharding_changes_with_precision: bool
    grid: tuple[SweepPoint, ...]
    clock_mode: str = 'xprof'
    clock_source: str = 'xprof_profiled_clock'
    bf16_tflops_vendor: float = 0.0
    hbm_gb_s_vendor: float = 0.0
    mxu_derate: float = 1.0
    max_num_seqs: int | None = None
    max_ttft_ms: float | None = None
    max_itl_ms: float | None = None
    mtp_tokens: int = 0
    mtp_acceptance_rate: float = 0.0
    warnings: tuple[str, ...] = ()
    peak_capacity: CapacityFrontierPoint | None = None
    capacity_frontier: tuple[CapacityFrontierPoint, ...] = ()

    def slo_pareto(self) -> tuple[SweepPoint, ...]:
        """Returns non-dominated SLO-feasible points (throughput vs ITL/TTFT)."""
        feasible = [pt for pt in self.grid if pt.meets_slo]
        feasible.sort(
            key=lambda pt: (-pt.result.output_tok_s, pt.result.itl_ms))
        front: list[SweepPoint] = []
        for pt in feasible:
            dominated = any(
                other.result.output_tok_s >= pt.result.output_tok_s
                and other.result.itl_ms <= pt.result.itl_ms
                and other.result.ttft_ms <= pt.result.ttft_ms and (
                    other.result.output_tok_s > pt.result.output_tok_s
                    or other.result.itl_ms < pt.result.itl_ms
                    or other.result.ttft_ms < pt.result.ttft_ms)
                for other in feasible)
            if not dominated:
                front.append(pt)
        return tuple(front)

    def to_dict(self) -> dict[str, Any]:
        same_pt = self.baseline_best
        target_pt = self.target_best
        return {
            'schema_version':
            SCHEMA_VERSION,
            'model':
            self.model_name,
            'hardware': {
                'name': self.hardware_name,
                'devices': self.devices,
                'clock_mode': self.clock_mode,
                'clock_source': self.clock_source,
                'bf16_tflops_vendor': round(self.bf16_tflops_vendor, 2),
                'bf16_tflops_sustained': round(self.bf16_tflops, 2),
                'mxu_derate': round(self.mxu_derate, 4),
                'hbm_gb_s_vendor': round(self.hbm_gb_s_vendor, 2),
                'hbm_gb_s_sustained': round(self.hbm_gb_s, 2),
            },
            'workload': {
                'isl': self.isl,
                'osl': self.osl,
                'concurrency': self.concurrency,
                'chunk_budget': self.chunk_budget,
                'max_num_seqs': self.max_num_seqs,
                'max_ttft_ms': self.max_ttft_ms,
                'max_itl_ms': self.max_itl_ms,
                'mtp_tokens': self.mtp_tokens,
                'mtp_acceptance_rate': self.mtp_acceptance_rate,
            },
            'recommended_sharding': {
                'baseline': same_pt.to_dict() if same_pt else None,
                'target': target_pt.to_dict() if target_pt else None,
            },
            'sharding_changes_with_precision':
            self.sharding_changes_with_precision,
            'ceilings': {
                'same_precision':
                same_pt.precision if same_pt else None,
                'same_precision_sol_tps':
                round(same_pt.result.output_tok_s, 1) if same_pt else 0.0,
                'same_precision_l0_sol_tps':
                round(same_pt.result.l0_sol_output_tok_s, 1)
                if same_pt else 0.0,
                'same_precision_t_avg_ms':
                round(same_pt.result.t_avg_ms, 2) if same_pt else 0.0,
                'target_precision':
                target_pt.precision if target_pt else None,
                'quantized_target_sol_tps':
                round(target_pt.result.output_tok_s, 1) if target_pt else 0.0,
                'quantized_target_l0_sol_tps':
                round(target_pt.result.l0_sol_output_tok_s, 1)
                if target_pt else 0.0,
                'quantized_target_t_avg_ms':
                round(target_pt.result.t_avg_ms, 2) if target_pt else 0.0,
                'precision_locked':
                self.precision_locked,
            },
            'slo_pareto': [pt.to_dict() for pt in self.slo_pareto()],
            'peak_capacity':
            self.peak_capacity.to_dict() if self.peak_capacity else None,
            'capacity_frontier':
            [pt.to_dict() for pt in self.capacity_frontier],
            'warnings':
            list(self.warnings),
            'grid': [pt.to_dict() for pt in self.grid],
        }


def default_allowed_precisions(hf_text: str) -> tuple[str, ...]:
    """Returns default `--e2e_sweep` presets, auto-detecting quantized weights."""
    qm = hf_model.checkpoint_quant_method(json.loads(hf_text))
    if qm == 'fp8':
        return ('current', 'fp8_full')
    if qm in ('mxfp4', 'fp4'):
        return ('current', )
    return DEFAULT_ALLOWED_PRECISIONS


def apply_precision_preset(
    serving_text: str,
    preset_name: str,
    *,
    clock_mode: str = 'xprof',
) -> str:
    """Returns serving JSON with `preset_name` dtype and `clock_mode` applied."""
    if preset_name not in PRECISION_PRESETS:
        known = ', '.join(sorted(PRECISION_PRESETS))
        raise ValueError(
            f'Unknown precision preset {preset_name!r}; expected one of: {known}'
        )
    base = hf_model.ServingConfig.from_json(serving_text)
    known_fields = {f.name for f in dataclasses.fields(hf_model.ServingConfig)}
    preset = PRECISION_PRESETS[preset_name]
    merged: dict[str, Any] = dataclasses.asdict(base)
    for k, v in preset.fields.items():
        if k in known_fields:
            merged[k] = v
    if clock_mode:
        merged['clock_mode'] = clock_mode
    return json.dumps(merged)


def _apply_l2_overhead(res: roofline_model.SteadyStateE2E,
                       overhead_frac: float) -> roofline_model.SteadyStateE2E:
    """Scales step times by `(1 + overhead_frac)` for L2 expected presets."""
    if overhead_frac <= 0.0:
        return res
    scale = 1.0 + overhead_frac
    itl = res.itl_ms * scale
    return dataclasses.replace(
        res,
        t_mix_ms=res.t_mix_ms * scale,
        t_dec_ms=res.t_dec_ms * scale,
        t_avg_ms=res.t_avg_ms * scale,
        ttft_ms=res.ttft_ms * scale,
        itl_ms=itl,
        output_tok_s=res.output_tok_s / scale,
        per_device_output_tok_s=res.per_device_output_tok_s / scale,
        per_user_tok_s=1000.0 / itl if itl > 0.0 else res.per_user_tok_s /
        scale,
    )


def run_e2e_sweep(
    hf_text: str,
    serving_text: str,
    *,
    allowed_precisions: Sequence[str] = DEFAULT_ALLOWED_PRECISIONS,
    concurrency: int | None = None,
    chunk_budget: int | None = None,
    isl: int | None = None,
    osl: int | None = None,
    overrides: Mapping[str, float] | None = None,
    min_tp: int = 1,
    gpu_memory_utilization: float | None = None,
    max_num_seqs: int | None = None,
    max_ttft_ms: float | None = None,
    max_itl_ms: float | None = None,
    mtp_tokens: int = 0,
    mtp_acceptance_rate: float = 0.0,
    clock_mode: str = 'xprof',
) -> E2ESweepReport:
    """Sweeps `(TP x DP)` across all `allowed_precisions` under steady state."""
    presets = tuple(allowed_precisions)
    if not presets:
        raise ValueError(
            'allowed_precisions must contain at least one preset.')
    if gpu_memory_utilization is not None and not (0.0 < gpu_memory_utilization
                                                   <= 1.0):
        raise ValueError('gpu_memory_utilization must be in (0, 1], got'
                         f' {gpu_memory_utilization!r}.')
    if clock_mode not in hw_config.CLOCK_MODES:
        raise ValueError(f'Unknown clock_mode {clock_mode!r}; expected one of'
                         f' {sorted(hw_config.CLOCK_MODES)}')

    grid: list[SweepPoint] = []
    best_by_preset: dict[str, SweepPoint] = {}
    preset_programs: dict[str, tuple[Any, Any, str, float]] = {}
    first_dec_ex: hf_model.Extracted | None = None
    sweep_warnings: list[str] = []

    for preset_name in presets:
        preset_serving = apply_precision_preset(serving_text,
                                                preset_name,
                                                clock_mode=clock_mode)
        preset_obj = PRECISION_PRESETS[preset_name]
        dec_ex = hf_model.extract(hf_text, preset_serving, phase='decode')
        pf_ex = hf_model.extract(hf_text, preset_serving, phase='prefill')
        eff_overrides = dict(overrides) if overrides else {}
        if (gpu_memory_utilization is not None
                and 'hbm_reserved_gib' not in eff_overrides):
            min_res = dec_ex.hardware.hbm_capacity_gib * (
                1.0 - gpu_memory_utilization)
            cur_res = float(dec_ex.params.get('hbm_reserved_gib', 0.0))
            if min_res > cur_res:
                eff_overrides['hbm_reserved_gib'] = min_res
        if eff_overrides:
            dec_ex = hf_model.override(dec_ex, eff_overrides, '--set')
            pf_ex = hf_model.override(pf_ex, eff_overrides, '--set')
        if first_dec_ex is None:
            first_dec_ex = dec_ex
            for w in dec_ex.warnings:
                if w not in sweep_warnings:
                    sweep_warnings.append(w)
        if dec_ex.program is None or pf_ex.program is None:
            raise ValueError('Expected PhaseProgram from hf_model.extract.')
        points = roofline_model.e2e_sharding_sweep(
            dec_ex.program,
            pf_ex.program,
            concurrency=concurrency,
            chunk_budget=chunk_budget,
            isl=isl,
            osl=osl,
            max_num_seqs=max_num_seqs,
            mtp_tokens=mtp_tokens,
            mtp_acceptance_rate=mtp_acceptance_rate,
        )
        if min_tp > 1:
            points = [res for res in points if res.tp >= min_tp]
        sol_level = ('L2_expected' if preset_obj.l2_step_overhead_frac > 0.0
                     else 'L1_practical')
        preset_programs[preset_name] = (
            dec_ex.program,
            pf_ex.program,
            sol_level,
            preset_obj.l2_step_overhead_frac,
        )
        for raw_res in points:
            res = _apply_l2_overhead(raw_res, preset_obj.l2_step_overhead_frac)
            meets_slo = (res.fits_hbm and
                         (max_ttft_ms is None or res.ttft_ms <= max_ttft_ms)
                         and (max_itl_ms is None or res.itl_ms <= max_itl_ms))
            pt = SweepPoint(
                precision=preset_name,
                result=res,
                meets_slo=meets_slo,
                sol_level=sol_level,
            )
            grid.append(pt)
            if meets_slo and (
                    preset_name not in best_by_preset or pt.result.output_tok_s
                    > best_by_preset[preset_name].result.output_tok_s):
                best_by_preset[preset_name] = pt

    if first_dec_ex is None:
        raise ValueError('No precision presets were evaluated.')
    baseline_best = best_by_preset.get(presets[0])
    feasible_bests = list(best_by_preset.values())
    target_best = (max(feasible_bests, key=lambda pt: pt.result.output_tok_s)
                   if feasible_bests else None)
    sharding_flips = (baseline_best is not None and target_best is not None and
                      baseline_best.result.label != target_best.result.label)
    params = first_dec_ex.params
    eff_conc = round(
        concurrency if concurrency is not None else params['batch'])
    eff_isl = round(isl if isl is not None else params['kv_init'])
    eff_osl = round(osl if osl is not None else params['out_len'])
    eff_chunk = round(chunk_budget if chunk_budget is not None else hf_model.
                      ServingConfig.from_json(serving_text).prefill_tokens)
    peak_cap, cap_frontier = _build_capacity_frontier(
        grid=grid,
        preset_programs=preset_programs,
        target_precision=target_best.precision if target_best else presets[0],
        baseline_precision=presets[0],
        eff_conc=eff_conc,
        eff_chunk=eff_chunk,
        eff_isl=eff_isl,
        eff_osl=eff_osl,
        max_ttft_ms=max_ttft_ms,
        max_itl_ms=max_itl_ms,
        mtp_tokens=mtp_tokens,
        mtp_acceptance_rate=mtp_acceptance_rate,
    )
    hw = first_dec_ex.hardware
    return E2ESweepReport(
        model_name=first_dec_ex.config_name,
        hardware_name=hw.name,
        devices=round(params['gpus']),
        bf16_tflops=hw.matrix_bf16_tflops * hw.compute_derate,
        hbm_gb_s=hw.hbm_bw_gbps * hw.hbm_derate,
        isl=eff_isl,
        osl=eff_osl,
        concurrency=eff_conc,
        chunk_budget=eff_chunk,
        allowed_precisions=presets,
        precision_locked=len(presets) == 1,
        baseline_best=baseline_best,
        target_best=target_best,
        sharding_changes_with_precision=sharding_flips,
        grid=tuple(grid),
        clock_mode=clock_mode,
        clock_source=hw.clock_source,
        bf16_tflops_vendor=hw.vendor_bf16_tflops,
        hbm_gb_s_vendor=hw.vendor_hbm_bw_gbps,
        mxu_derate=hw.compute_derate,
        max_num_seqs=max_num_seqs,
        max_ttft_ms=max_ttft_ms,
        max_itl_ms=max_itl_ms,
        mtp_tokens=mtp_tokens,
        mtp_acceptance_rate=mtp_acceptance_rate,
        warnings=tuple(sweep_warnings),
        peak_capacity=peak_cap,
        capacity_frontier=cap_frontier,
    )


def _build_capacity_frontier(
    *,
    grid: Sequence[SweepPoint],
    preset_programs: Mapping[str, tuple[Any, Any, str, float]],
    target_precision: str,
    baseline_precision: str,
    eff_conc: int,
    eff_chunk: int,
    eff_isl: int,
    eff_osl: int,
    max_ttft_ms: float | None,
    max_itl_ms: float | None,
    mtp_tokens: int,
    mtp_acceptance_rate: float,
) -> tuple[CapacityFrontierPoint | None, tuple[CapacityFrontierPoint, ...]]:
    """Auto-sweeps top feasible layouts across concurrency up to HBM cap and MNBT."""
    preset_name = target_precision
    feasible_preset = [
        p for p in grid if p.precision == preset_name and p.meets_slo
    ]
    if not feasible_preset and baseline_precision != target_precision:
        preset_name = baseline_precision
        feasible_preset = [
            p for p in grid if p.precision == preset_name and p.meets_slo
        ]
    prog_entry = preset_programs.get(preset_name)
    if prog_entry is None or not feasible_preset:
        return None, ()

    dec_prog, pf_prog, sol_level, l2_overhead = prog_entry
    is_vllm_rep = ('res_tok_rep' in dec_prog.params
                   or 'moe_tok_rep' in dec_prog.params)

    seen_layouts: set[tuple[int, int, int]] = set()
    top_pts: list[SweepPoint] = []
    best_now = max(feasible_preset, key=lambda p: p.result.output_tok_s)
    seen_layouts.add(
        (best_now.result.tp, best_now.result.ep, best_now.result.expert_tp))
    top_pts.append(best_now)
    max_dp_pt = max(
        feasible_preset,
        key=lambda p: (p.result.dp, p.result.ep, p.result.output_tok_s),
    )
    lk_dp = (max_dp_pt.result.tp, max_dp_pt.result.ep,
             max_dp_pt.result.expert_tp)
    if lk_dp not in seen_layouts:
        seen_layouts.add(lk_dp)
        top_pts.append(max_dp_pt)

    def _layout_overrides(tp: int, ep: int,
                          expert_tp: int) -> dict[str, float]:
        ov: dict[str, float] = {
            'attn_tp': float(tp),
            'attn_cp': 1.0,
            'ep': float(ep),
            'expert_tp': float(expert_tp),
        }
        if is_vllm_rep:
            ov['vocab_tp'] = float(tp)
            ov['res_tok_rep'] = float(tp)
            ov['moe_tok_rep'] = float(tp)
        return ov

    def _eval_point(tp: int, ep: int, expert_tp: int, c: int,
                    mb: int) -> CapacityFrontierPoint | None:
        raw = roofline_model.steady_state_e2e(
            dec_prog,
            pf_prog,
            concurrency=c,
            chunk_budget=mb,
            isl=eff_isl,
            osl=eff_osl,
            overrides={
                **_layout_overrides(tp, ep, expert_tp),
                'batch': float(c),
            },
            max_num_seqs=None,
            mtp_tokens=mtp_tokens,
            mtp_acceptance_rate=mtp_acceptance_rate,
        )
        res = _apply_l2_overhead(raw, l2_overhead)
        if not res.fits_hbm:
            return None
        if max_ttft_ms is not None and res.ttft_ms > max_ttft_ms:
            return None
        if max_itl_ms is not None and res.itl_ms > max_itl_ms:
            return None
        ep_gain = (((res.overlapped_output_tok_s - res.output_tok_s) /
                    res.output_tok_s *
                    100.0) if res.ep > 1 and res.output_tok_s > 0.0 else 0.0)
        gb_per_gib = 1024**3 / 1e9
        return CapacityFrontierPoint(
            precision=preset_name,
            label=res.label,
            tp=res.tp,
            dp=res.dp,
            ep=res.ep,
            expert_tp=res.expert_tp,
            concurrency=c,
            max_num_seqs_per_replica=max(1, math.ceil(c / max(res.dp, 1))),
            chunk_budget=mb,
            output_tok_s=res.output_tok_s,
            overlapped_output_tok_s=res.overlapped_output_tok_s,
            ep_overlap_gain_pct=max(0.0, ep_gain),
            ttft_ms=res.ttft_ms,
            itl_ms=res.itl_ms,
            mem_gib=res.mem_gb / gb_per_gib,
            avail_gib=res.hbm_avail_gb / gb_per_gib,
            sol_level=sol_level,
        )

    probe_mb = min(2048, max(512, eff_chunk))
    best_by_conc: dict[int, list[CapacityFrontierPoint]] = {}
    for pt in top_pts:
        r0 = pt.result
        ov_fit = {
            **_layout_overrides(r0.tp, r0.ep, r0.expert_tp),
            'kv_init':
            float(eff_isl),
            'out_len':
            float(eff_osl),
        }
        max_fit = int(
            roofline_model.max_batch_fit({
                **dec_prog.params,
                **ov_fit
            },
                                         program=dec_prog))
        cap_c = min(_CAPACITY_MAX_CONCURRENCY, max(max_fit, eff_conc))
        concs: list[int] = []
        c_val = max(r0.dp, 1)
        while c_val <= cap_c:
            if c_val >= max(eff_conc, r0.dp):
                concs.append(c_val)
            c_val *= 2
        if eff_conc not in concs and eff_conc <= cap_c:
            concs.append(eff_conc)
        concs.sort()
        for c in concs:
            cand = _eval_point(r0.tp, r0.ep, r0.expert_tp, c, probe_mb)
            if cand is not None:
                best_by_conc.setdefault(c, []).append(cand)

    frontier = [
        max(best_by_conc[c], key=lambda p: p.output_tok_s)
        for c in sorted(best_by_conc)
    ]
    if not frontier:
        return None, ()

    global_max = max(pt.output_tok_s for pt in frontier)
    near_global = [
        pt for pt in frontier if pt.output_tok_s >= 0.99 * global_max
    ]
    seed_peak = min(near_global,
                    key=lambda pt: (pt.concurrency, -pt.output_tok_s))
    mnbts = tuple(sorted(set(_CAPACITY_MNBT_LADDER) | {max(128, eff_chunk)}))
    mnbt_cands: list[CapacityFrontierPoint] = []
    for mb in mnbts:
        cand = (seed_peak if mb == seed_peak.chunk_budget else _eval_point(
            seed_peak.tp,
            seed_peak.ep,
            seed_peak.expert_tp,
            seed_peak.concurrency,
            mb,
        ))
        if cand is not None:
            mnbt_cands.append(cand)
    if mnbt_cands:
        peak_tps = max(p.output_tok_s for p in mnbt_cands)
        near_mnbt = [
            p for p in mnbt_cands if p.output_tok_s >= 0.99 * peak_tps
        ]
        peak = min(near_mnbt, key=lambda p: (p.chunk_budget, -p.output_tok_s))
        frontier = [
            peak if p.concurrency == peak.concurrency else p for p in frontier
        ]
    else:
        peak = seed_peak
    return peak, tuple(frontier)
