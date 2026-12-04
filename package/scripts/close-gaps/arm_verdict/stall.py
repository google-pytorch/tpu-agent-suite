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
"""Notices when knob search has stalled at an interactivity point.

On GLM-5.2-FP8 P/D (tpu7x, 2026-10-30 to 11-02) the hill-climb kept spending
16-chip runs at a p90 of about 95 tok/s/user on prefill/decode ratios, client
lanes and decode caps after those arms had stopped moving the curve: every
verdict there was a reject, within noise, or a gain bought with lower
interactivity. The one change that moved anything was in code (the fused MoE
decode kernel's step table), found by reading source.

This reads the arms' verdicts with each arm's interactivity and reports the
bands where the last few arms all missed, so the next step is a step
decomposition and a code-limit scan (`arm_preflight code-limits`) rather than
another knob-only arm. Ported from the Copilot serving optimizer (2026-11-12).

Verdicts come from a JSONL file, one object per finished arm:
`{"arm": <run id>, "baseline": <run id>, "decision": "KEEP"|"DISCARD"|
"INCONCLUSIVE", "delta_rel": <float>, "created": <ISO time>, "workload": ...}`
(`arm_verdict verify` output plus the run ids). Interactivity comes from the
run history (`p90_interactivity_tok_s`). Stdlib only.
"""

from __future__ import annotations

import dataclasses
import json
import statistics
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from arm_verdict import run_history

# The smallest relative gain that counts as a win without a noise estimate.
DEFAULT_WIN = 0.028


@dataclasses.dataclass(frozen=True)
class Verdict:
    """One finished arm's verdict."""

    arm: str
    baseline: str
    decision: str
    delta_rel: float | None
    created: str
    workload: str = ''

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> 'Verdict':
        delta = d.get('delta_rel')
        return cls(
            arm=str(d.get('arm') or d.get('run_id') or ''),
            baseline=str(d.get('baseline') or ''),
            decision=str(d.get('decision') or '').upper(),
            delta_rel=(float(delta) if isinstance(delta,
                                                  (int, float)) else None),
            created=str(d.get('created') or ''),
            workload=str(d.get('workload') or ''))


def load_verdicts(lines: Iterable[str]) -> list[Verdict]:
    return [Verdict.from_dict(json.loads(x)) for x in lines if x.strip()]


@dataclasses.dataclass(frozen=True)
class Stall:
    """An interactivity band where the last few arms all missed."""

    center: float  # median p90 tok/s/user of the arms' baselines
    arms: tuple[str, ...]  # the flat arms, oldest first
    best_delta: float | None
    first: str  # when the oldest of them was recorded

    def covers(self, p90: float | None, band: float = 0.1) -> bool:
        """Whether a run at `p90` tok/s/user falls in this band."""
        return p90 is not None and abs(p90 - self.center) <= band * self.center


def win_threshold(noise_sd_rel: float | None) -> float:
    """Two noise SDs, or DEFAULT_WIN without a noise estimate."""
    if noise_sd_rel is not None and noise_sd_rel > 0:
        return round(2.0 * noise_sd_rel, 4)
    return DEFAULT_WIN


def find_stalls(verdicts: Sequence[Verdict],
                runs: Mapping[str, run_history.RunRecord],
                min_arms: int = 4,
                win: float = DEFAULT_WIN,
                band: float = 0.1,
                max_interactivity_drop: float = 0.05,
                workload: str = '') -> list[Stall]:
    """Interactivity bands whose last `min_arms` or more verdicts all missed.

    A win is a KEEP with a delta of at least `win` whose arm held its
    baseline's p90 interactivity (within `max_interactivity_drop`): a gain
    bought by moving along the curve is not a win at the band. The newest
    verdict per arm counts; verdicts group by their baseline's p90, within
    `band` of each other.
    """
    newest: dict[str, Verdict] = {}
    for v in verdicts:
        if workload and v.workload != workload:
            continue
        newest[v.arm] = v
    placed = []
    for v in newest.values():
        run, base = runs.get(v.arm), runs.get(v.baseline)
        run_p90 = run.p90_interactivity if run else None
        base_p90 = base.p90_interactivity if base else None
        center = base_p90 or run_p90
        if center is None:
            continue
        held = (run_p90 is None or base_p90 is None
                or run_p90 >= base_p90 * (1 - max_interactivity_drop))
        is_win = (v.decision == 'KEEP' and v.delta_rel is not None
                  and v.delta_rel >= win and held)
        placed.append((center, v, is_win))
    placed.sort(key=lambda x: x[0])
    groups: list[list[tuple[float, Verdict, bool]]] = []
    for item in placed:
        if groups and item[0] <= groups[-1][0][0] * (1 + band):
            groups[-1].append(item)
        else:
            groups.append([item])
    stalls = []
    for group in groups:
        tail = []
        for item in sorted(group, key=lambda x: x[1].created, reverse=True):
            if item[2]:
                break
            tail.append(item[1])
        if len(tail) < min_arms:
            continue
        tail.reverse()
        deltas = [v.delta_rel for v in tail if v.delta_rel is not None]
        stalls.append(
            Stall(center=statistics.median(c for c, _, _ in group),
                  arms=tuple(v.arm for v in tail),
                  best_delta=max(deltas) if deltas else None,
                  first=tail[0].created))
    return stalls


def render(stalls: Sequence[Stall]) -> str:
    """The stalls as text, with the step to take next."""
    if not stalls:
        return 'No stalled interactivity band.\n'
    lines = []
    for s in stalls:
        best = f'{s.best_delta:+.1%}' if s.best_delta is not None else 'n/a'
        lines.append(
            f'STALL at p90 ~{s.center:.0f} tok/s/user: the last {len(s.arms)}'
            f' arms missed since {s.first[:16]} (best {best}):'
            f' {", ".join(s.arms)}. Next: decompose the decode step (server'
            ' counters or a profile) and scan the served code for limits'
            ' (arm_preflight code-limits) before another knob-only arm.')
    return '\n'.join(lines) + '\n'
