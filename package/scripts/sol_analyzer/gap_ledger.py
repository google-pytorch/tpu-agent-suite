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
"""Campaign-level E2E roofline gap closure ledger (JSON + Markdown).

Aggregates multiple `sol_e2e_gaps*.json` passes from an optimization campaign
(baseline -> intermediate rounds -> final stack) together with hill-climb
`ledger.md` statuses and optional `--action` annotations into:

  - `e2e_gap_closure.json` (structured machine-readable ledger, schema 1.0)
  - `e2e_gap_closure.md` (human-readable Markdown report)

Per-op and total E2E gaps are tracked both as `% of steady-state step` and
normalized to `ms per 1,000 output tokens` (`1e6 / predicted_e2e_tps`) against
a single fixed campaign SoL ceiling so comparisons stay apples-to-apples across
sharding, concurrency, and `f_mix` transitions.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import os
import pathlib
import re
import sys
from collections.abc import Mapping, Sequence
from typing import Any

_TPU_AGENT_SCRIPTS = str(
    pathlib.Path(__file__).resolve().parent.parent / 'tpu-agent')
if _TPU_AGENT_SCRIPTS not in sys.path:
    sys.path.insert(0, _TPU_AGENT_SCRIPTS)
import _hook_utils  # noqa: E402

LEDGER_SCHEMA_VERSION = '1.0'
DEFAULT_MIN_GAP_PCT = 2.0
_DEFAULT_LIST_GAP_PCT = 1.0
_ROUND_NUM_RE = re.compile(r'(?:^|[_/-])r(?:ound)?(\d+)(?:$|[_/-])')
_UNATTACKED_LEDGER_STATUSES = frozenset({
    '',
    'open',
    'todo',
    'to do',
    'pending',
    'unstarted',
    'new',
    'queued',
})


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or isinstance(value, bool):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _ms_per_1k_tokens(tps: float) -> float:
    return 1_000_000.0 / tps if tps > 0.0 else 0.0


def _digits_for_key(key: str) -> int:
    if key == 'f_mix':
        return 4
    if key.endswith(('_tps', '_sol', '_vs_peak', '_closed_pct')):
        return 1
    return 2


def _round_value(val: Any, ndigits: int) -> Any:
    if isinstance(val, float):
        return round(val, ndigits)
    if isinstance(val, (tuple, list)):
        return [round(x, ndigits) if isinstance(x, float) else x for x in val]
    return val


def _serialize_dc(obj: Any, *, exclude: Sequence[str] = ()) -> dict[str, Any]:
    skip = set(exclude)
    return {
        k: _round_value(v, _digits_for_key(k))
        for k, v in dataclasses.asdict(obj).items() if k not in skip
    }


@dataclasses.dataclass(frozen=True)
class OpPassMetrics:
    """Per-operator gap measurements within a single profiling pass."""

    pct: float
    ms_per_1k: float
    step_ms: float = 0.0
    pf_gap_ms: float = 0.0
    dec_gap_ms: float = 0.0
    sub_ops: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class GapPassSummary:
    """Normalized summary of one `sol_e2e_gaps.json` profiling pass."""

    index: int
    label: str
    source_path: str
    sharding: str
    f_mix: float
    t_avg_measured_ms: float
    t_avg_sol_ms: float
    predicted_e2e_tps: float
    current_sol_tps: float
    target_sol_tps: float
    achieved_pct_current_sol: float
    achieved_pct_target_sol: float
    achieved_pct_campaign_sol: float
    measured_ms_per_1k_tok: float
    current_sol_ms_per_1k_tok: float
    target_sol_ms_per_1k_tok: float
    gap_vs_current_sol_ms_per_1k: float
    gap_vs_target_sol_ms_per_1k: float
    gap_vs_campaign_sol_ms_per_1k: float
    modeled_gap_pct: float
    modeled_gap_ms_per_1k: float
    unmodeled_ovh_pct: float
    unmodeled_ovh_ms_per_1k: float
    coverage_pct: float
    continue_recommended: bool
    top_gap_key: str
    top_gap_pct: float
    ops: Mapping[str, OpPassMetrics] = dataclasses.field(default_factory=dict)
    unmodeled: Mapping[str,
                       OpPassMetrics] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _serialize_dc(self, exclude=('ops', 'unmodeled'))


@dataclasses.dataclass(frozen=True)
class OpGapClosure:
    """Per-operator gap lifecycle across all campaign passes."""

    key: str
    label: str
    lever_hint: str
    baseline_pct: float
    baseline_ms_per_1k: float
    peak_pct: float
    peak_ms_per_1k: float
    peak_pass_label: str
    final_pct: float
    final_ms_per_1k: float
    delta_vs_baseline_ms_per_1k: float
    delta_vs_peak_ms_per_1k: float
    pct_closed_vs_peak: float
    was_baseline_gap: bool
    emerged_later: bool
    attacked: bool
    attacked_source: str
    attack_note: str
    status: str
    per_pass_pct: tuple[float, ...]
    per_pass_ms_per_1k: tuple[float, ...]
    baseline_pf_gap_ms: float = 0.0
    baseline_dec_gap_ms: float = 0.0
    final_pf_gap_ms: float = 0.0
    final_dec_gap_ms: float = 0.0
    baseline_sub_ops: tuple[str, ...] = ()
    peak_sub_ops: tuple[str, ...] = ()
    final_sub_ops: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return _serialize_dc(self)


@dataclasses.dataclass(frozen=True)
class SameConfigDiff:
    """Direct raw-step-ms diff between consecutive matched-config passes."""

    before_label: str
    after_label: str
    sharding: str
    f_mix: float
    t_avg_before_ms: float
    t_avg_after_ms: float
    t_sol_ms: float
    total_gap_before_ms: float
    total_gap_after_ms: float
    total_gap_closed_ms: float
    total_gap_closed_pct: float
    top_op_diffs: tuple[Mapping[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return _serialize_dc(self)


@dataclasses.dataclass(frozen=True)
class GapLedgerReport:
    """Complete campaign E2E gap closure ledger."""

    schema_version: str
    generated_utc: str
    title: str
    min_gap_pct: float
    passes: tuple[GapPassSummary, ...]
    op_closures: tuple[OpGapClosure, ...]
    same_config_diffs: tuple[SameConfigDiff, ...]
    summary: Mapping[str, Any]
    ovh_audit: Mapping[str, Any]
    warnings: tuple[str, ...]
    ledger_paths: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            'schema_version': self.schema_version,
            'generated_utc': self.generated_utc,
            'title': self.title,
            'min_gap_pct': self.min_gap_pct,
            'sources': {
                'ledgers': list(self.ledger_paths),
            },
            'summary': dict(self.summary),
            'ovh_audit': dict(self.ovh_audit),
            'passes': [p.to_dict() for p in self.passes],
            'same_config_diffs': [d.to_dict() for d in self.same_config_diffs],
            'op_closures': [o.to_dict() for o in self.op_closures],
            'warnings': list(self.warnings),
        }


def _infer_stage_rank(rel_path: str) -> tuple[int, str]:
    """Infers chronological stage rank and label from a root-relative path."""
    low = rel_path.lower().replace('\\', '/')
    for anchor in ('tpu-diagnostics/', 'hillclimb/', 'artifacts/'):
        if anchor in low:
            low = low.rsplit(anchor, 1)[1]
            break
    parts = [
        p for p in low.split('/')
        if p not in ('sol', 'analysis', 'raw', 'roofline', 'tpu-diagnostics',
                     '') and not p.endswith('.json')
    ]
    stem = pathlib.Path(low).stem
    label_raw = parts[-1] if parts else stem
    if stem not in ('sol_e2e_gaps', 'e2e_gaps'):
        suffix = stem.replace('sol_e2e_gaps_', '').replace('sol_e2e_gaps', '')
        if suffix:
            label_raw = suffix
    label = _hook_utils.norm_key(label_raw) or 'pass'
    is_generic_base = label in ('sol', 'pass', 'sol_e2e_gaps', 'e2e_gaps')

    if 'baseline' in low or 'base_' in low or is_generic_base:
        return 0, 'baseline' if is_generic_base else label
    if 'final_sweep' in low or 'final-sweep' in low or 'final_read' in low:
        return 5, label
    if 'post_hc' in low or 'post_hillclimb' in low or 'post-hillclimb' in low:
        return 4, label
    if 'final' in low:
        return 3, label
    rmatch = _ROUND_NUM_RE.search(low)
    if rmatch:
        return (1 if int(rmatch.group(1)) <= 1 else 2), label
    if 'post_' in low or 'kept' in low:
        return 2, label
    return 1, label


def discover_gap_passes(
    scan_dirs: Sequence[str | os.PathLike[str]],
    *,
    max_depth: int = 6,
) -> tuple[tuple[str, pathlib.Path], ...]:
    """Discovers, deduplicates, and orders `sol_e2e_gaps*.json` passes."""
    raw_found: list[tuple[pathlib.Path, pathlib.Path]] = []
    seen_paths: set[pathlib.Path] = set()
    for root_raw in scan_dirs:
        root = pathlib.Path(root_raw)
        if not root.is_dir():
            continue
        root_resolved = root.resolve()
        for match in sorted(
                _hook_utils.iter_bounded_files(root_resolved,
                                               '*e2e_gaps*.json',
                                               max_depth=max_depth)):
            try:
                resolved = match.resolve()
            except OSError:
                continue
            if resolved in seen_paths or not resolved.is_file():
                continue
            seen_paths.add(resolved)
            raw_found.append((root_resolved, resolved))

    # Deduplicate identical snapshots by content signature; keep shortest rel.
    by_sig: dict[tuple[Any, ...], list[tuple[int, int, str, float,
                                             pathlib.Path]]] = {}
    for root_resolved, path in raw_found:
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict) or 'e2e_biggest_gaps' not in payload:
            continue
        step_mix = payload.get('step_mix') or {}
        if not isinstance(step_mix, dict):
            continue
        try:
            rel = str(path.relative_to(root_resolved))
        except ValueError:
            rel = path.name
        f_mix_val = _safe_float(
            step_mix.get('effective_f_mix', step_mix.get('analytical_f_mix')))
        sig = (
            str(payload.get('sharding') or ''),
            round(_safe_float(step_mix.get('t_avg_measured_ms')), 1),
            round(_safe_float(step_mix.get('t_avg_sol_ms')), 1),
            round(f_mix_val, 2),
            round(_safe_float(payload.get('coverage_pct')), 1),
        )
        stage_rank, label = _infer_stage_rank(rel)
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        by_sig.setdefault(sig, []).append(
            (len(rel), stage_rank, label, mtime, path))

    selected: list[tuple[int, float, str, pathlib.Path]] = []
    for candidates in by_sig.values():
        candidates.sort(key=lambda item: (item[0], item[3], str(item[4])))
        _, stage_rank, label, mtime, path = candidates[0]
        selected.append((stage_rank, mtime, label, path))

    selected.sort(key=lambda item: (item[0], item[1], item[2]))

    used_labels: dict[str, int] = {}
    ordered: list[tuple[str, pathlib.Path]] = []
    for _, _, label, path in selected:
        count = used_labels.get(label, 0) + 1
        used_labels[label] = count
        ordered.append((label if count == 1 else f'{label}_{count}', path))
    return tuple(ordered)


def parse_ledger_actions(
    search_roots: Sequence[pathlib.Path],
    workspace: pathlib.Path | None = None,
) -> Mapping[str, tuple[str, str]]:
    """Extracts op-level attack statuses via shared `_hook_utils` parser."""
    ledgers = _hook_utils.find_ledgers(list(search_roots), workspace)
    return _hook_utils.parse_ledger_files(ledgers).statuses


def _format_sub_ops(raw_sub_ops: Any, limit: int = 3) -> tuple[str, ...]:
    """Extracts compact `phase:label (raw_ms)` entries from `sub_ops`."""
    if not isinstance(raw_sub_ops, list):
        return ()
    out: list[str] = []
    for sub in raw_sub_ops[:limit]:
        if not isinstance(sub, dict):
            continue
        lbl = str(sub.get('label') or '').strip()
        if not lbl:
            continue
        phase = str(sub.get('phase') or '').lower()
        p_tag = ('pf' if phase.startswith('pre') else
                 ('dec' if phase.startswith('dec') else phase[:3]))
        raw_ms = _safe_float(sub.get('raw_ms'))
        prefix = f'{p_tag}:' if p_tag else ''
        out.append(f'{prefix}{lbl} ({raw_ms:.2f}ms)' if raw_ms >
                   0 else f'{prefix}{lbl}')
    return tuple(out)


def _extract_op_metrics(
    raw_items: Any,
    meas_1k: float,
) -> dict[str, OpPassMetrics]:
    metrics: dict[str, OpPassMetrics] = {}
    if not isinstance(raw_items, list):
        return metrics
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        key = str(item.get('key') or '')
        if not key:
            continue
        pct = _safe_float(item.get('e2e_delta_pct'))
        metrics[key] = OpPassMetrics(
            pct=pct,
            ms_per_1k=(pct / 100.0) * meas_1k,
            step_ms=_safe_float(item.get('e2e_delta_ms')),
            pf_gap_ms=_safe_float(item.get('pf_gap_ms')),
            dec_gap_ms=_safe_float(item.get('dec_gap_ms')),
            sub_ops=_format_sub_ops(item.get('sub_ops')),
        )
    return metrics


def _summarize_pass(
    index: int,
    label: str,
    payload: Mapping[str, Any],
    source_path: str = '',
) -> GapPassSummary:
    """Converts one parsed `sol_e2e_gaps.json` payload into `GapPassSummary`."""
    step_mix = payload.get('step_mix') or {}
    ceilings = payload.get('ceilings') or {}
    stopping = payload.get('stopping_signal') or {}
    raw_gaps = payload.get('e2e_biggest_gaps') or []

    t_meas = _safe_float(step_mix.get('t_avg_measured_ms'))
    t_sol = _safe_float(step_mix.get('t_avg_sol_ms'))
    pred_tps = _safe_float(step_mix.get('predicted_e2e_tps'))
    cur_sol_tps = _safe_float(ceilings.get('current_config_sol_tps'))
    tgt_sol_tps = _safe_float(ceilings.get('target_sol_tps')) or cur_sol_tps
    ach_cur = _safe_float(
        ceilings.get('achieved_pct_current_sol'),
        (100.0 * pred_tps / cur_sol_tps) if cur_sol_tps > 0 else 0.0,
    )
    ach_tgt = _safe_float(
        ceilings.get('achieved_pct_target_sol'),
        (100.0 * pred_tps / tgt_sol_tps) if tgt_sol_tps > 0 else 0.0,
    )

    meas_1k = _ms_per_1k_tokens(pred_tps)
    cur_sol_1k = _ms_per_1k_tokens(cur_sol_tps)
    tgt_sol_1k = _ms_per_1k_tokens(tgt_sol_tps)
    gap_cur_1k = max(0.0, meas_1k - cur_sol_1k) if cur_sol_1k > 0 else 0.0
    gap_tgt_1k = max(0.0, meas_1k - tgt_sol_1k) if tgt_sol_1k > 0 else 0.0

    ops = _extract_op_metrics(raw_gaps, meas_1k)
    unmodeled = _extract_op_metrics(
        payload.get('unmodeled_upper_bound') or [], meas_1k)

    top_key = ''
    top_pct = 0.0
    if raw_gaps and isinstance(raw_gaps[0], dict):
        top_key = str(raw_gaps[0].get('key') or '')
        top_pct = _safe_float(raw_gaps[0].get('e2e_delta_pct'))

    return GapPassSummary(
        index=index,
        label=label,
        source_path=source_path,
        sharding=str(payload.get('sharding') or 'unknown'),
        f_mix=_safe_float(
            step_mix.get('effective_f_mix', step_mix.get('analytical_f_mix'))),
        t_avg_measured_ms=t_meas,
        t_avg_sol_ms=t_sol,
        predicted_e2e_tps=pred_tps,
        current_sol_tps=cur_sol_tps,
        target_sol_tps=tgt_sol_tps,
        achieved_pct_current_sol=ach_cur,
        achieved_pct_target_sol=ach_tgt,
        achieved_pct_campaign_sol=ach_tgt,
        measured_ms_per_1k_tok=meas_1k,
        current_sol_ms_per_1k_tok=cur_sol_1k,
        target_sol_ms_per_1k_tok=tgt_sol_1k,
        gap_vs_current_sol_ms_per_1k=gap_cur_1k,
        gap_vs_target_sol_ms_per_1k=gap_tgt_1k,
        gap_vs_campaign_sol_ms_per_1k=gap_tgt_1k,
        modeled_gap_pct=sum(m.pct for m in ops.values()),
        modeled_gap_ms_per_1k=sum(m.ms_per_1k for m in ops.values()),
        unmodeled_ovh_pct=sum(m.pct for m in unmodeled.values()),
        unmodeled_ovh_ms_per_1k=sum(m.ms_per_1k for m in unmodeled.values()),
        coverage_pct=_safe_float(payload.get('coverage_pct')),
        continue_recommended=bool(stopping.get('continue_recommended', False)),
        top_gap_key=top_key,
        top_gap_pct=top_pct,
        ops=ops,
        unmodeled=unmodeled,
    )


def _compute_same_config_diffs(
    pass_summaries: Sequence[GapPassSummary], ) -> tuple[SameConfigDiff, ...]:
    """Builds raw-step-ms diffs for consecutive passes with matching config."""
    diffs: list[SameConfigDiff] = []
    for prev, curr in zip(pass_summaries, pass_summaries[1:]):
        if prev.sharding != curr.sharding:
            continue
        if abs(prev.f_mix - curr.f_mix) > 0.02:
            continue
        if (prev.t_avg_sol_ms > 0
                and abs(prev.t_avg_sol_ms - curr.t_avg_sol_ms) /
                max(prev.t_avg_sol_ms, 1e-6) > 0.05):
            continue
        gap_before = max(0.0, prev.t_avg_measured_ms - prev.t_avg_sol_ms)
        gap_after = max(0.0, curr.t_avg_measured_ms - curr.t_avg_sol_ms)
        closed_ms = gap_before - gap_after
        closed_pct = (100.0 * closed_ms /
                      gap_before) if gap_before > 0 else 0.0
        all_keys = sorted(set(prev.ops) | set(curr.ops))
        op_diffs: list[dict[str, Any]] = []
        for key in all_keys:
            b_ms = prev.ops[key].step_ms if key in prev.ops else 0.0
            a_ms = curr.ops[key].step_ms if key in curr.ops else 0.0
            delta = a_ms - b_ms
            if abs(delta) >= 0.1:
                op_diffs.append({
                    'key': key,
                    'before_ms': round(b_ms, 2),
                    'after_ms': round(a_ms, 2),
                    'delta_ms': round(delta, 2),
                })
        op_diffs.sort(key=lambda item: item['delta_ms'])
        diffs.append(
            SameConfigDiff(
                before_label=prev.label,
                after_label=curr.label,
                sharding=curr.sharding,
                f_mix=curr.f_mix,
                t_avg_before_ms=prev.t_avg_measured_ms,
                t_avg_after_ms=curr.t_avg_measured_ms,
                t_sol_ms=curr.t_avg_sol_ms,
                total_gap_before_ms=gap_before,
                total_gap_after_ms=gap_after,
                total_gap_closed_ms=closed_ms,
                total_gap_closed_pct=closed_pct,
                top_op_diffs=tuple(op_diffs[:10]),
            ))
    return tuple(diffs)


def _build_op_closure(
    key: str,
    label: str,
    lever_hint: str,
    summaries: Sequence[GapPassSummary],
    actions_map: Mapping[str, Sequence[str]],
    ledger_map: Mapping[str, tuple[str, str]],
    min_gap_pct: float,
) -> OpGapClosure | None:
    """Computes the cross-pass closure lifecycle for a single operator."""
    zero_m = OpPassMetrics(0.0, 0.0)
    per_m = [s.ops.get(key, zero_m) for s in summaries]
    per_pct = tuple(m.pct for m in per_m)
    per_1k = tuple(m.ms_per_1k for m in per_m)
    base_pct, base_1k = per_pct[0], per_1k[0]
    final_pct, final_1k = per_pct[-1], per_1k[-1]

    peak_idx = max(range(len(summaries)),
                   key=lambda i: (per_1k[i], per_pct[i]))
    peak_pct = max(per_pct)
    peak_1k = per_1k[peak_idx]
    peak_label = summaries[peak_idx].label

    nk = _hook_utils.norm_key(key)
    if peak_pct < _DEFAULT_LIST_GAP_PCT and nk not in actions_map:
        return None

    pct_closed_peak = (100.0 * (peak_1k - final_1k) /
                       peak_1k if peak_1k > 0.0 else 0.0)
    was_base = base_pct >= min_gap_pct
    emerged = (not was_base) and (peak_pct >= min_gap_pct)

    explicit_actions = actions_map.get(nk, ())
    ledger_match = _hook_utils.match_ledger_status(key, ledger_map)
    first, last = summaries[0], summaries[-1]

    attacked = False
    attacked_source = 'none'
    attack_note = ''
    if explicit_actions:
        attacked = True
        attacked_source = 'action'
        attack_note = '; '.join(explicit_actions)
    elif (ledger_match is not None and ledger_match[0].strip().lower()
          not in _UNATTACKED_LEDGER_STATUSES):
        attacked = True
        attacked_source = 'ledger'
        attack_note = ledger_match[1]
    elif len(summaries) >= 2 and peak_1k > 0.0 and (pct_closed_peak >= 25.0 or
                                                    (peak_pct - final_pct)
                                                    >= 1.5):
        attacked = True
        attacked_source = 'macro_or_measured_drop'
        if (first.sharding != last.sharding and was_base
                and final_pct < min_gap_pct):
            attack_note = (f'resolved by layout/config shift '
                           f'({first.sharding} -> {last.sharding})')
        else:
            attack_note = f'reduced {peak_1k:.1f} -> {final_1k:.1f} ms/1k tok'

    if peak_pct < min_gap_pct:
        status = 'BELOW_FLOOR'
    elif final_pct < min_gap_pct:
        status = 'CLOSED'
    elif pct_closed_peak >= 15.0 or (peak_pct - final_pct) >= 1.0:
        status = 'PARTIAL'
    elif emerged:
        status = 'EMERGED_OPEN'
    else:
        status = 'OPEN'

    return OpGapClosure(
        key=key,
        label=label,
        lever_hint=lever_hint,
        baseline_pct=base_pct,
        baseline_ms_per_1k=base_1k,
        peak_pct=peak_pct,
        peak_ms_per_1k=peak_1k,
        peak_pass_label=peak_label,
        final_pct=final_pct,
        final_ms_per_1k=final_1k,
        delta_vs_baseline_ms_per_1k=final_1k - base_1k,
        delta_vs_peak_ms_per_1k=final_1k - peak_1k,
        pct_closed_vs_peak=pct_closed_peak,
        was_baseline_gap=was_base,
        emerged_later=emerged,
        attacked=attacked,
        attacked_source=attacked_source,
        attack_note=attack_note,
        status=status,
        per_pass_pct=per_pct,
        per_pass_ms_per_1k=per_1k,
        baseline_pf_gap_ms=per_m[0].pf_gap_ms,
        baseline_dec_gap_ms=per_m[0].dec_gap_ms,
        final_pf_gap_ms=per_m[-1].pf_gap_ms,
        final_dec_gap_ms=per_m[-1].dec_gap_ms,
        baseline_sub_ops=per_m[0].sub_ops,
        peak_sub_ops=per_m[peak_idx].sub_ops,
        final_sub_ops=per_m[-1].sub_ops,
    )


def build_gap_ledger(
    passes: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    pass_paths: Sequence[str] | None = None,
    ledger_paths: Sequence[str] | None = None,
    actions: Mapping[str, Sequence[str]] | None = None,
    ledger_statuses: Mapping[str, tuple[str, str]] | None = None,
    min_gap_pct: float = DEFAULT_MIN_GAP_PCT,
    title: str = '',
) -> GapLedgerReport:
    """Builds a complete campaign E2E gap closure ledger from ordered passes."""
    if not passes:
        raise ValueError('build_gap_ledger requires at least one pass.')

    paths = (list(pass_paths) if pass_paths is not None
             and len(pass_paths) == len(passes) else [''] * len(passes))
    raw_summaries = [
        _summarize_pass(idx, label, payload, paths[idx])
        for idx, (label, payload) in enumerate(passes)
    ]

    # Normalize every pass against one fixed campaign SoL ceiling.
    campaign_sol_tps = max(s.target_sol_tps for s in raw_summaries)
    campaign_sol_1k = _ms_per_1k_tokens(campaign_sol_tps)
    summaries = tuple(
        dataclasses.replace(
            s,
            achieved_pct_campaign_sol=(100.0 * s.predicted_e2e_tps /
                                       campaign_sol_tps if campaign_sol_tps >
                                       0 else s.achieved_pct_target_sol),
            gap_vs_campaign_sol_ms_per_1k=(
                max(0.0, s.measured_ms_per_1k_tok -
                    campaign_sol_1k) if campaign_sol_1k >
                0 else s.gap_vs_target_sol_ms_per_1k),
        ) for s in raw_summaries)

    actions_map = {
        _hook_utils.norm_key(k): list(v)
        for k, v in (actions or {}).items()
    }
    ledger_map = dict(ledger_statuses or {})

    op_meta: dict[str, tuple[str, str]] = {}
    for _, payload in passes:
        for item in payload.get('e2e_biggest_gaps') or []:
            if isinstance(item, dict) and item.get('key'):
                key = str(item['key'])
                if key not in op_meta:
                    op_meta[key] = (
                        str(item.get('label') or key),
                        str(item.get('lever_hint') or ''),
                    )

    first, last = summaries[0], summaries[-1]
    closures = [
        c for key, (label, lever_hint) in op_meta.items()
        if (c := _build_op_closure(key, label, lever_hint, summaries,
                                   actions_map, ledger_map, min_gap_pct)
            ) is not None
    ]
    closures.sort(key=lambda item: (item.peak_ms_per_1k, item.peak_pct),
                  reverse=True)

    sig_ops = [o for o in closures if o.was_baseline_gap or o.emerged_later]
    base_gap_camp = first.gap_vs_campaign_sol_ms_per_1k
    closed_camp = base_gap_camp - last.gap_vs_campaign_sol_ms_per_1k
    pct_closed_camp = (100.0 * closed_camp /
                       base_gap_camp if base_gap_camp > 0.0 else 0.0)

    base_gap_cur = first.gap_vs_current_sol_ms_per_1k
    closed_cur = base_gap_cur - last.gap_vs_current_sol_ms_per_1k
    pct_closed_cur = (100.0 * closed_cur /
                      base_gap_cur if base_gap_cur > 0.0 else 0.0)

    warnings: list[str] = []
    ovh_delta_1k = last.unmodeled_ovh_ms_per_1k - first.unmodeled_ovh_ms_per_1k
    ovh_leak_warning = (len(summaries) >= 2 and last.unmodeled_ovh_pct
                        > first.unmodeled_ovh_pct + 2.0
                        and last.unmodeled_ovh_ms_per_1k
                        > first.unmodeled_ovh_ms_per_1k * 1.15)
    if ovh_leak_warning:
        warnings.append(
            f'Unmodeled overhead grew ({first.unmodeled_ovh_pct:.1f}% / '
            f'{first.unmodeled_ovh_ms_per_1k:.1f} ms/1k -> '
            f'{last.unmodeled_ovh_pct:.1f}% / '
            f'{last.unmodeled_ovh_ms_per_1k:.1f} ms/1k): custom kernels may be '
            'landing in ovh_runtime instead of their semantic op rows.')

    ovh_audit = {
        'baseline_unmodeled_pct': round(first.unmodeled_ovh_pct, 2),
        'final_unmodeled_pct': round(last.unmodeled_ovh_pct, 2),
        'baseline_unmodeled_ms_per_1k': round(first.unmodeled_ovh_ms_per_1k,
                                              2),
        'final_unmodeled_ms_per_1k': round(last.unmodeled_ovh_ms_per_1k, 2),
        'delta_unmodeled_ms_per_1k': round(ovh_delta_1k, 2),
        'baseline_coverage_pct': round(first.coverage_pct, 2),
        'final_coverage_pct': round(last.coverage_pct, 2),
        'leak_warning': ovh_leak_warning,
    }

    # Keep only cross-pass rollups here; single-pass fields live on passes[0/-1].
    summary: dict[str, Any] = {
        'num_passes':
        len(summaries),
        'pred_speedup_x':
        (round(last.predicted_e2e_tps / first.predicted_e2e_tps, 2)
         if first.predicted_e2e_tps > 0 else 0.0),
        'campaign_sol_tps':
        round(campaign_sol_tps, 1),
        'total_gap_closed_vs_campaign_sol_ms_per_1k':
        round(closed_camp, 2),
        'pct_total_gap_closed_vs_campaign_sol':
        round(pct_closed_camp, 1),
        'total_gap_closed_vs_current_sol_ms_per_1k':
        round(closed_cur, 2),
        'pct_total_gap_closed_vs_current_sol':
        round(pct_closed_cur, 1),
        'total_distinct_gaps_ge_threshold':
        len(sig_ops),
        'baseline_gaps_ge_threshold':
        sum(1 for o in sig_ops if o.was_baseline_gap),
        'emerged_gaps_ge_threshold':
        sum(1 for o in sig_ops if o.emerged_later),
        'attacked_count':
        sum(1 for o in sig_ops if o.attacked),
        'closed_count':
        sum(1 for o in sig_ops if o.status == 'CLOSED'),
        'partial_count':
        sum(1 for o in sig_ops if o.status == 'PARTIAL'),
        'remaining_open_count':
        sum(1 for o in sig_ops if o.status in ('OPEN', 'EMERGED_OPEN')),
    }

    report_title = title or (
        f'E2E Roofline Gap Closure Ledger ({first.sharding} -> {last.sharding})'
    )
    now_utc = datetime.datetime.now(
        datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    return GapLedgerReport(
        schema_version=LEDGER_SCHEMA_VERSION,
        generated_utc=now_utc,
        title=report_title,
        min_gap_pct=min_gap_pct,
        passes=summaries,
        op_closures=tuple(closures),
        same_config_diffs=_compute_same_config_diffs(summaries),
        summary=summary,
        ovh_audit=ovh_audit,
        warnings=tuple(warnings),
        ledger_paths=tuple(sorted({str(p)
                                   for p in (ledger_paths or ()) if p})),
    )


def format_gap_ledger_text(report: GapLedgerReport) -> str:
    """Formats a compact plain-text summary suitable for CLI stdout."""
    s = report.summary
    first, last = report.passes[0], report.passes[-1]
    lines = [
        f'== {report.title} ==',
        (f'  Passes ({s["num_passes"]}): ' +
         ' -> '.join(p.label for p in report.passes)),
        (f'  Trace-predicted throughput: {first.predicted_e2e_tps:,.1f} -> '
         f'{last.predicted_e2e_tps:,.1f} tok/s ({s["pred_speedup_x"]:.2f}x) | '
         f'% of SoL ({s["campaign_sol_tps"]:,.0f} tok/s): '
         f'{first.achieved_pct_campaign_sol:.1f}% -> '
         f'{last.achieved_pct_campaign_sol:.1f}% | '
         f'Final layout kernel eff: {last.achieved_pct_current_sol:.1f}%'),
        ('  Total E2E gap vs Campaign SoL: '
         f'{first.gap_vs_campaign_sol_ms_per_1k:.1f} -> '
         f'{last.gap_vs_campaign_sol_ms_per_1k:.1f} ms/1k tok '
         f'(closed {s["total_gap_closed_vs_campaign_sol_ms_per_1k"]:+.1f} '
         f'ms/1k tok = {s["pct_total_gap_closed_vs_campaign_sol"]:.1f}%)'),
        (f'  Op gaps >= {report.min_gap_pct:.1f}% E2E: '
         f'{s["total_distinct_gaps_ge_threshold"]} total '
         f'({s["baseline_gaps_ge_threshold"]} baseline + '
         f'{s["emerged_gaps_ge_threshold"]} emerged) | '
         f'{s["attacked_count"]} attacked | '
         f'{s["closed_count"]} CLOSED, {s["partial_count"]} PARTIAL, '
         f'{s["remaining_open_count"]} OPEN'),
        '',
        (f'  {"Op Key":22s} {"Base%":>6s} {"Peak%":>6s} {"Fin%":>6s} '
         f'{"Peak->Fin ms/1k":>16s} {"Closed%":>8s} {"Status":12s} Note'),
    ]
    for op in report.op_closures[:15]:
        lines.append(
            f'  {op.key[:22]:22s} {op.baseline_pct:5.1f}% {op.peak_pct:5.1f}% '
            f'{op.final_pct:5.1f}% '
            f'{op.peak_ms_per_1k:7.1f}->{op.final_ms_per_1k:<7.1f} '
            f'{op.pct_closed_vs_peak:7.1f}% {op.status:12s} '
            f'{op.attack_note[:50]}')
    return '\n'.join(lines)


def format_gap_ledger_markdown(report: GapLedgerReport) -> str:
    """Renders the campaign gap closure ledger as GitHub-flavored Markdown."""
    s = report.summary
    ovh = report.ovh_audit
    first, last = report.passes[0], report.passes[-1]
    sol_ref_tps = _safe_float(s.get('campaign_sol_tps'))
    pct_pp = last.achieved_pct_campaign_sol - first.achieved_pct_campaign_sol

    lines = [
        f'# {report.title}',
        '',
        (f'_Generated `{report.generated_utc}` (schema'
         f' `{report.schema_version}`). Per-op and campaign gaps are'
         ' normalized to `ms per 1,000 output tokens` (`1e6 /'
         ' predicted_e2e_tps`) against a single fixed campaign SoL ceiling'
         f' (`{sol_ref_tps:,.0f} tok/s`) so comparisons stay apples-to-apples'
         ' across layout, concurrency, and `f_mix` changes._'),
        '',
        '## 1. Campaign E2E Gap Closure Summary',
        '',
        '| Metric | Phase 1 (Onboarding) | Phase 2 (Hillclimb) | Change / Closed |',
        '| :--- | ---: | ---: | :--- |',
        ('| **Trace-predicted throughput** | '
         f'`{first.predicted_e2e_tps:,.1f} tok/s` | '
         f'`{last.predicted_e2e_tps:,.1f} tok/s` | '
         f'**`{s["pred_speedup_x"]:.2f}x`** |'),
        (f'| **% of SoL Reached (`{sol_ref_tps:,.0f} tok/s` ceiling)** |'
         f' `{first.achieved_pct_campaign_sol:.1f}%` |'
         f' `{last.achieved_pct_campaign_sol:.1f}%` |'
         f' **`{pct_pp:+.1f} pp`** (fixed SoL ceiling) |'),
        (f'| **Total E2E Gap to SoL (`{sol_ref_tps:,.0f} tok/s`)** |'
         f' `{first.gap_vs_campaign_sol_ms_per_1k:.1f} ms/1k tok`'
         f' | `{last.gap_vs_campaign_sol_ms_per_1k:.1f} ms/1k tok` |'
         f' **`-{s["total_gap_closed_vs_campaign_sol_ms_per_1k"]:.1f} ms/1k tok`'
         f' (`{s["pct_total_gap_closed_vs_campaign_sol"]:.1f}%` closed)** |'),
        ('| **Phase 2 Layout Kernel Efficiency** | — |'
         f' `{last.achieved_pct_current_sol:.1f}%` of'
         f' `{last.current_sol_tps:,.0f} tok/s` (`{last.sharding}`) |'
         f' `{last.gap_vs_current_sol_ms_per_1k:.1f} ms/1k tok`'
         ' kernel gap left on final layout |'),
        (f'| **Op Gaps (`>= {report.min_gap_pct:.1f}%` E2E)** |'
         f' `{s["baseline_gaps_ge_threshold"]}` ops |'
         f' `{s["total_distinct_gaps_ge_threshold"]}` total'
         f' (`+{s["emerged_gaps_ge_threshold"]}` new in Phase 2) |'
         f' **`{s["attacked_count"]}` worked on · `{s["closed_count"]}` CLOSED'
         f' (`<{report.min_gap_pct:.0f}%`) · `{s["partial_count"]}` PARTIAL ·'
         f' `{s["remaining_open_count"]}` OPEN** |'),
        ('| **Attribution Coverage / Unmodeled `ovh_*`** | '
         f'`{ovh["baseline_coverage_pct"]:.1f}%` cov'
         f' (`{ovh["baseline_unmodeled_pct"]:.1f}%` ovh) | '
         f'`{ovh["final_coverage_pct"]:.1f}%` cov'
         f' (`{ovh["final_unmodeled_pct"]:.1f}%` ovh) | '
         f'`{ovh["delta_unmodeled_ms_per_1k"]:+.1f} ms/1k tok` '
         f'({"WARNING: check custom-kernel leak" if ovh["leak_warning"] else "clean"}) |'
         ),
    ]

    if report.warnings:
        lines.append('')
        for warn in report.warnings:
            lines.append(f'> **Note:** {warn}')

    lines += [
        '',
        '## 2. Pass-by-Pass Progression',
        '',
        ('| Pass | Sharding | `f_mix` | Step ms (Meas / SoL) | Pred tok/s | %'
         ' of SoL | Layout Eff % | Gap to SoL (`ms/1k`) | Cov % | Top Open'
         ' Gap |'),
        '| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |',
    ]
    for p in report.passes:
        lines.append(f'| `{p.label}` | `{p.sharding}` | `{p.f_mix:.3f}` | '
                     f'`{p.t_avg_measured_ms:.1f} / {p.t_avg_sol_ms:.1f}` | '
                     f'`{p.predicted_e2e_tps:,.1f}` | '
                     f'`{p.achieved_pct_campaign_sol:.1f}%` | '
                     f'`{p.achieved_pct_current_sol:.1f}%` | '
                     f'`{p.gap_vs_campaign_sol_ms_per_1k:.1f}` | '
                     f'`{p.coverage_pct:.1f}%` | '
                     f'`{p.top_gap_key}` (`{p.top_gap_pct:.1f}%`) |')

    next_section = 3
    if report.same_config_diffs:
        lines += [
            '',
            (f'## {next_section}. Direct Same-Config Step-Time Diffs (Matched'
             ' Sharding & `f_mix`)'),
            '',
        ]
        next_section += 1
        for diff in report.same_config_diffs:
            lines.append(
                f'- **`{diff.before_label}` → `{diff.after_label}`**'
                f' (`{diff.sharding}`, `f_mix={diff.f_mix:.3f}`, SoL'
                f' `{diff.t_sol_ms:.2f} ms`): step `{diff.t_avg_before_ms:.2f} →'
                f' {diff.t_avg_after_ms:.2f} ms`, raw E2E gap'
                f' **`{diff.total_gap_before_ms:.2f} → {diff.total_gap_after_ms:.2f}'
                f' ms`** (**`-{diff.total_gap_closed_ms:.2f} ms`**,'
                f' **`{diff.total_gap_closed_pct:.1f}%`** closed).')
            for item in diff.top_op_diffs[:6]:
                lines.append(
                    f'  - `{item["key"]}`: `{item["before_ms"]:.2f} → '
                    f'{item["after_ms"]:.2f} ms` (`{item["delta_ms"]:+.2f} ms`)'
                )

    lines += [
        '',
        (f'## {next_section}. Per-Op E2E Gap Closure Breakdown (Op →'
         ' Implemented Raw Kernels → Actual Gap → How Optimized →'
         ' Improvement)'),
        '',
        ('| Op | Implemented Raw Kernel(s) | Phase 1 (Onboarding) | Peak'
         ' (`%` / `ms/1k`) | Phase 2 (Hillclimb, `Pf/Dec ms`) | Improvement'
         ' vs Peak | Status | How Agent Optimized It |'),
        '| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |',
    ]
    next_section += 1
    for op in report.op_closures:
        note = (op.attack_note or op.lever_hint).replace('|', '\\|')
        subs = op.final_sub_ops or op.peak_sub_ops or op.baseline_sub_ops
        sub_str = ('<br>'.join(f'`{s.replace("|", "/")}`'
                               for s in subs[:3]) if subs else '-')
        pf_dec_str = (
            f' (`pf:{op.final_pf_gap_ms:.1f}` / `dec:{op.final_dec_gap_ms:.1f}`)'
            if (op.final_pf_gap_ms > 0.0 or op.final_dec_gap_ms > 0.0) else '')
        lines.append(
            f'| `{op.key}` | {sub_str} | `{op.baseline_pct:.1f}%` /'
            f' `{op.baseline_ms_per_1k:.1f}` | `{op.peak_pct:.1f}%` /'
            f' `{op.peak_ms_per_1k:.1f}` (`{op.peak_pass_label}`) |'
            f' `{op.final_pct:.1f}%` / `{op.final_ms_per_1k:.1f}`{pf_dec_str} |'
            f' `{op.delta_vs_peak_ms_per_1k:+.1f}` (`{op.pct_closed_vs_peak:.0f}%`)'
            f' | **{op.status}** | {note} |')

    zero_m = OpPassMetrics(0.0, 0.0)
    unmod_keys = sorted(
        set(first.unmodeled) | set(last.unmodeled),
        key=lambda k: (last.unmodeled.get(k, zero_m).ms_per_1k,
                       first.unmodeled.get(k, zero_m).ms_per_1k),
        reverse=True,
    )
    unmod_keys = [
        k for k in unmod_keys if max(
            first.unmodeled.get(k, zero_m).pct,
            last.unmodeled.get(k, zero_m).pct) >= 0.25
    ]
    if unmod_keys:
        lines += [
            '',
            f'## {next_section}. Unmodeled Overhead (`ovh_*`) Breakdown',
            '',
            ('| Overhead Row | Phase 1 (Onboarding) | Phase 2 (Hillclimb)'
             ' | Top Raw Kernels (`sub_ops`) |'),
            '| :--- | ---: | ---: | :--- |',
        ]
        for uk in unmod_keys:
            bm = first.unmodeled.get(uk, zero_m)
            fm = last.unmodeled.get(uk, zero_m)
            usubs = fm.sub_ops or bm.sub_ops
            ustr = '; '.join(f'`{u}`' for u in usubs[:3]) if usubs else '-'
            lines.append(f'| `{uk}` | `{bm.pct:.1f}%` / `{bm.ms_per_1k:.1f}` |'
                         f' `{fm.pct:.1f}%` / `{fm.ms_per_1k:.1f}` | {ustr} |')

    lines.append('')
    return '\n'.join(lines)


def _resolve_output_path(
    explicit: str | os.PathLike[str] | None,
    base: pathlib.Path | None,
    filename: str,
) -> pathlib.Path | None:
    if explicit:
        return pathlib.Path(explicit)
    if base is not None:
        return base / filename
    return None


def write_gap_ledger_artifacts(
    report: GapLedgerReport,
    out_dir: str | os.PathLike[str] | None = None,
    *,
    json_path: str | os.PathLike[str] | None = None,
    md_path: str | os.PathLike[str] | None = None,
) -> Mapping[str, pathlib.Path]:
    """Writes JSON and Markdown gap-closure artifacts to disk."""
    written: dict[str, pathlib.Path] = {}
    base = pathlib.Path(out_dir) if out_dir is not None else None
    targets: list[tuple[str, pathlib.Path | None]] = [
        ('json', _resolve_output_path(json_path, base,
                                      'e2e_gap_closure.json')),
        ('md', _resolve_output_path(md_path, base, 'e2e_gap_closure.md')),
    ]
    for fmt, target in targets:
        if target is None:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if fmt == 'json':
            target.write_text(json.dumps(report.to_dict(), indent=1) + '\n',
                              encoding='utf-8')
        elif fmt == 'md':
            target.write_text(format_gap_ledger_markdown(report),
                              encoding='utf-8')
        written[fmt] = target
    return written


def _load_existing_action_annotations(
    json_paths: Sequence[pathlib.Path], ) -> dict[str, list[str]]:
    """Extracts prior `--action` notes so auto-refreshes never wipe them."""
    preserved: dict[str, list[str]] = {}
    for jp in json_paths:
        if not jp.is_file():
            continue
        try:
            data = json.loads(jp.read_text(encoding='utf-8'))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        for op in data.get('op_closures') or []:
            if not isinstance(op, dict):
                continue
            if op.get('attacked_source') != 'action':
                continue
            key = _hook_utils.norm_key(str(op.get('key') or ''))
            note = str(op.get('attack_note') or '').strip()
            if key and note and key not in preserved:
                preserved[key] = [note]
    return preserved


def _target_outputs(
    out_dirs: Sequence[pathlib.Path],
    json_path: str | os.PathLike[str] | None,
    md_path: str | os.PathLike[str] | None,
) -> tuple[list[pathlib.Path], list[pathlib.Path]]:
    json_targets: list[pathlib.Path] = []
    md_targets: list[pathlib.Path] = []
    if len(out_dirs) == 1 and (json_path or md_path):
        jp = _resolve_output_path(json_path, out_dirs[0],
                                  'e2e_gap_closure.json')
        mp = _resolve_output_path(md_path, out_dirs[0], 'e2e_gap_closure.md')
        if jp is not None:
            json_targets.append(jp)
        if mp is not None:
            md_targets.append(mp)
        return json_targets, md_targets
    for dest in out_dirs:
        json_targets.append(dest / 'e2e_gap_closure.json')
        md_targets.append(dest / 'e2e_gap_closure.md')
    if json_path:
        p = pathlib.Path(json_path)
        if p not in json_targets:
            json_targets.append(p)
    if md_path:
        p = pathlib.Path(md_path)
        if p not in md_targets:
            md_targets.append(p)
    return json_targets, md_targets


def _outputs_are_fresh(
        output_paths: Sequence[pathlib.Path],
        input_paths: Sequence[pathlib.Path],
        *,
        json_targets: Sequence[pathlib.Path] = (),
        expected_ledgers: Sequence[str] = (),
) -> bool:
    if not output_paths or not input_paths:
        return False
    try:
        latest_in = max(p.stat().st_mtime for p in input_paths if p.is_file())
        if not all(p.is_file() and p.stat().st_mtime >= latest_in
                   for p in output_paths):
            return False
    except (OSError, ValueError):
        return False
    if expected_ledgers and json_targets:
        want = set(expected_ledgers)
        for jp in json_targets:
            try:
                data = json.loads(jp.read_text(encoding='utf-8'))
            except (OSError, ValueError, json.JSONDecodeError):
                return False
            sources = data.get('sources') if isinstance(data, dict) else None
            recorded = (sources.get('ledgers')
                        if isinstance(sources, dict) else None)
            if not isinstance(recorded, list) or not want.issubset(
                    set(recorded)):
                return False
    return True


def refresh_run_gap_ledger(
    search_roots: Sequence[pathlib.Path] = (),
    *,
    out_dirs: Sequence[pathlib.Path] = (),
    explicit_passes: Sequence[tuple[str, pathlib.Path]] | None = None,
    actions: Mapping[str, Sequence[str]] | None = None,
    ledger_statuses: Mapping[str, tuple[str, str]] | None = None,
    workspace: pathlib.Path | None = None,
    min_gap_pct: float = DEFAULT_MIN_GAP_PCT,
    title: str = '',
    json_path: str | os.PathLike[str] | None = None,
    md_path: str | os.PathLike[str] | None = None,
    force: bool = False,
) -> GapLedgerReport | None:
    """Discovers or loads gap passes, preserves `--action` notes, writes outputs.

    When `force=False` and `actions` is empty, skips regeneration if every
    target JSON/Markdown output is already newer than all input passes and
    `ledger.md` files. Whenever regenerating, any prior `attacked_source ==
    "action"` annotations in existing `e2e_gap_closure.json` outputs are
    preserved unless explicitly overridden by `actions`.
    """
    discovered = (tuple(explicit_passes) if explicit_passes is not None else
                  discover_gap_passes(search_roots))
    if not discovered:
        return None

    ledger_paths = (_hook_utils.find_ledgers(list(search_roots), workspace)
                    if ledger_statuses is None else [])
    resolved_ledger_strs = sorted({str(p.resolve()) for p in ledger_paths})
    json_targets, md_targets = _target_outputs(out_dirs, json_path, md_path)
    all_targets = json_targets + md_targets
    input_paths = [p for _, p in discovered] + list(ledger_paths)

    if not force and not actions and all_targets and _outputs_are_fresh(
            all_targets,
            input_paths,
            json_targets=json_targets,
            expected_ledgers=resolved_ledger_strs,
    ):
        return None

    loaded_passes: list[tuple[str, Mapping[str, Any]]] = []
    pass_paths: list[str] = []
    for label, path in discovered:
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            loaded_passes.append((label, payload))
            pass_paths.append(str(path))
    if not loaded_passes:
        return None

    merged_actions = _load_existing_action_annotations(json_targets)
    for k, notes in (actions or {}).items():
        nk = _hook_utils.norm_key(k)
        if nk:
            merged_actions[nk] = list(notes)

    resolved_statuses = (ledger_statuses if ledger_statuses is not None else
                         _hook_utils.parse_ledger_files(ledger_paths).statuses)

    report = build_gap_ledger(
        loaded_passes,
        pass_paths=pass_paths,
        ledger_paths=resolved_ledger_strs,
        actions=merged_actions or None,
        ledger_statuses=resolved_statuses,
        min_gap_pct=min_gap_pct,
        title=title,
    )
    if len(out_dirs) == 1 and (json_path or md_path):
        try:
            write_gap_ledger_artifacts(report,
                                       out_dirs[0],
                                       json_path=json_path,
                                       md_path=md_path)
        except OSError:
            pass
    else:
        for dest in out_dirs:
            try:
                write_gap_ledger_artifacts(report, dest)
            except OSError:
                continue
        if json_path or md_path:
            try:
                write_gap_ledger_artifacts(report,
                                           json_path=json_path,
                                           md_path=md_path)
            except OSError:
                pass
    return report
