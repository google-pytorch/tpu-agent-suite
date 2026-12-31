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
"""Compact text formatters for `E2ESweepReport` and `E2EGapsReport`."""

from __future__ import annotations

import e2e_gaps
import e2e_sweep


def format_e2e_sweep(report: e2e_sweep.E2ESweepReport) -> str:
    """Formats a compact, token-efficient summary table for `E2ESweepReport`."""
    lines = [
        (f'== E2E Sharding x Precision Sweep: {report.model_name} on'
         f' {report.hardware_name} ({report.devices} devices) =='),
        (f'  Workload: {report.isl}:{report.osl} @ c={report.concurrency}'
         f' (MNBT={report.chunk_budget}' +
         (f', mns={report.max_num_seqs}'
          if report.max_num_seqs is not None else '') +
         (f', MTP={report.mtp_tokens}@{report.mtp_acceptance_rate:.2f}'
          if report.mtp_tokens > 0 else '') +
         f') | L1 ({report.clock_mode}, {report.clock_source}):'
         f' {report.bf16_tflops:.1f} TF BF16 (vendor'
         f' {report.bf16_tflops_vendor:.1f} TF, derate'
         f' {report.mxu_derate:.2f}), {report.hbm_gb_s:.1f} GB/s HBM'),
    ]
    if report.baseline_best is not None:
        b = report.baseline_best.result
        lines.append(
            f'  Baseline SOL ({report.baseline_best.precision}): {b.label} ->'
            f' {b.output_tok_s:,.1f} tok/s (L0 {b.l0_sol_output_tok_s:,.1f},'
            f' T_avg={b.t_avg_ms:.2f} ms, TTFT={b.ttft_ms:.0f} ms,'
            f' ITL={b.itl_ms:.2f} ms, f_mix={b.mixed_step_frac:.3f})')
    if report.target_best is not None:
        t = report.target_best.result
        lines.append(
            f'  Target SOL   ({report.target_best.precision}): {t.label} ->'
            f' {t.output_tok_s:,.1f} tok/s (L0 {t.l0_sol_output_tok_s:,.1f},'
            f' T_avg={t.t_avg_ms:.2f} ms, TTFT={t.ttft_ms:.0f} ms,'
            f' ITL={t.itl_ms:.2f} ms,'
            f' sharding_flips={report.sharding_changes_with_precision})')
    if report.peak_capacity is not None:
        pc = report.peak_capacity
        lines.append(
            f'  Peak capacity ({pc.precision}): {pc.label} @ c={pc.concurrency}'
            f' (mns={pc.max_num_seqs_per_replica}/replica,'
            f' MNBT={pc.chunk_budget}) -> {pc.output_tok_s:,.1f} tok/s'
            f' (overlapped {pc.overlapped_output_tok_s:,.1f},'
            f' HBM {pc.mem_gib:.1f}/{pc.avail_gib:.1f} GiB)')
        if pc.ep > 1 and pc.ep_overlap_gain_pct >= 15.0:
            lines.append(
                f'  Note (EP overlap headroom): {pc.label} has'
                f' +{pc.ep_overlap_gain_pct:.1f}% modeled comm/compute overlap'
                f' upside ({pc.output_tok_s:,.1f} serialized ->'
                f' {pc.overlapped_output_tok_s:,.1f} tok/s overlapped); inspect'
                ' whether the installed runtime supports overlapping or fusing'
                ' EP collectives with expert compute.')
    lines.append(
        f'\n  {"Precision":18s} {"Layout":18s} {"f_mix":>6s} {"T_mix":>7s}'
        f' {"T_dec":>7s} {"TTFTms":>7s} {"ITLms":>6s} {"tok/s":>9s}'
        f' {"HBM GiB":>11s} {"Fits":>5s}')
    for pt in report.grid:
        d = pt.to_dict()
        fits = 'YES' if d['meets_slo'] else ('SLO' if d['fits_hbm'] else 'OOM')
        lines.append(
            f'  {d["precision"]:18s} {d["label"]:18s} {d["f_mix"]:6.3f}'
            f' {d["t_mix_ms"]:7.2f} {d["t_dec_ms"]:7.2f} {d["ttft_ms"]:7.0f}'
            f' {d["itl_ms"]:6.2f} {d["output_tok_s"]:9,.1f}'
            f' {d["mem_gib"]:5.1f}/{d["avail_gib"]:<5.1f} {fits:>5s}')
    if any('EP1xETP' in pt.result.label for pt in report.grid):
        lines.append(
            '\n  Note (vLLM flags): EP1xETP<tp> = omit --enable-expert-parallel'
            ' (single vLLM DP deployment, zero cross-chip MoE all-to-all);'
            ' --enable-expert-parallel forces global EP=TP*DP across chips.')
    if any(p in ('fp8_online_unfused', 'fp8_selective', 'fp8_full',
                 'fp8_mlp_attn') for p in report.allowed_precisions):
        lines.append(
            '  Note (FP8 online quant): fp8_online_unfused shows L2 expected'
            ' (+12% unfused ovh_act_quant); fp8_selective/fp8_full show L1'
            ' fused floors. Re-profile with --e2e_gaps after enabling FP8.')
    return '\n'.join(lines)


def format_e2e_gaps(report: e2e_gaps.E2EGapsReport) -> str:
    """Formats a compact, token-efficient E2E gap leaderboard."""
    eff_f = (report.effective_f_mix if report.effective_f_mix is not None else
             report.analytical_f_mix)
    lines = [
        (f'== E2E-Weighted Biggest Gaps ({report.label},'
         f' f_mix={eff_f:.3f} [{report.f_mix_source}]) =='),
        (f'  Step ms: T_mix={report.t_mix_measured_ms:.2f} (SOL'
         f' {report.t_mix_sol_ms:.2f}) | T_dec={report.t_dec_measured_ms:.2f}'
         f' (SOL {report.t_dec_sol_ms:.2f}) ->'
         f' T_avg={report.t_avg_measured_ms:.2f} ms (SOL'
         f' {report.t_avg_sol_ms:.2f} ms)'),
        (f'  Throughput: pred {report.predicted_e2e_tps:,.1f} tok/s ='
         f' {report.achieved_pct_current_sol:.1f}% current SOL'
         f' ({report.current_sol_tps:,.0f}) /'
         f' {report.achieved_pct_target_sol:.1f}% target SOL'
         f' ({report.target_sol_tps:,.0f}) | Coverage:'
         f' {report.coverage_pct:.1f}% modeled | Devices:'
         f' {report.profiled_devices}/{report.expected_devices} | HLO check:'
         f' pf={report.pf_hlo_ok} dec={report.dec_hlo_ok}'),
    ]
    if report.moe_decode_routing_scale is not None:
        lines.append(
            '  MoE decode routing skew applied:'
            f' measured active_expert_frac={report.moe_decode_routing_scale:.2f}x'
        )
    sig = report.stopping_signal()
    lines.append(
        f'  Stopping signal: achieved={report.achieved_pct_current_sol:.1f}%'
        f' current SOL / {report.achieved_pct_target_sol:.1f}% target SOL |'
        f' continue_recommended={sig["continue_recommended"]} |'
        f' top_actionable={sig["top_actionable_gap_key"]}'
        f' ({sig["top_actionable_gap_pct"]:.1f}% E2E) ->'
        f' {sig["recommended_route"]} |'
        f' violations={sig["sol_violation_count"]}' +
        (' | LOW_COVERAGE_GUARD=True (inspect unmodeled_upper_bound)' if sig.
         get('low_coverage_guard') else ''))
    if report.mixed_stats is not None:
        ms = report.mixed_stats
        lines.append(f'  Empirical mixed trace: f_mix={ms.empirical_f_mix:.3f}'
                     f' ({ms.mixed_steps}/{ms.total_steps} steps,'
                     f' med_mix={ms.median_mixed_ms:.1f} ms,'
                     f' med_dec={ms.median_decode_ms:.1f} ms,'
                     f' dec_spills={ms.decode_spill_steps}/{ms.decode_steps})')
    lines.append(
        f'\n  {"#":>2s} {"Modeled Op Key":18s} {"PfGap":>7s} {"DecGap":>7s}'
        f' {"E2E ms":>7s} {"%Step":>6s} {"Weight":20s} {"Lever"}')
    for g in report.gaps:
        lines.append(
            f'  {g.rank:2d} {g.key:18s} {g.pf_gap_ms:7.2f} {g.dec_gap_ms:7.2f}'
            f' {g.e2e_delta_ms:7.3f} {g.e2e_delta_pct:5.2f}%'
            f' {g.weight_rule:20s} {g.lever_hint}')
        if g.sub_ops:
            top_str = ', '.join(f'{s.label} ({s.phase[0]}:{s.raw_ms:.2f}ms ->'
                                f' {s.e2e_weighted_ms:.2f}ms)'
                                for s in g.sub_ops[:2])
            lines.append(f'     -> {top_str}')
    if report.unmodeled_gaps:
        lines.append(
            '\n  -- Unmodeled / Overhead Upper-Bound Lane (not routed by'
            ' stopping_signal) --')
        for g in report.unmodeled_gaps:
            lines.append(
                f'  U{g.rank:d} {g.key:18s} {g.pf_gap_ms:7.2f} {g.dec_gap_ms:7.2f}'
                f' {g.e2e_delta_ms:7.3f} {g.e2e_delta_pct:5.2f}%'
                f' {g.weight_rule:20s} {g.lever_hint}')
    if report.negative_gaps:
        lines.append(
            '\n  -- Negative Gaps / SoL Violations (measured < floor; model'
            ' error) --')
        for n in report.negative_gaps[:5]:
            lines.append(
                f'  ! {n.key:18s} [{n.phase}] meas={n.measured_ms:.2f}ms <'
                f' floor={n.roofline_ms:.2f}ms (delta={n.delta_ms:.2f}ms)')
    if report.warnings:
        lines.append('\n  Warnings:')
        for w in report.warnings:
            lines.append(f'  - {w}')
    return '\n'.join(lines)
