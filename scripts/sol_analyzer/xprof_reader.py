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
"""TPU XProf `.xplane.pb` reader, attribution result types, and roofline diffs.

Combines pure-stdlib `.xplane.pb` / `.xplane.pb.gz` session decoding across DP
ranks with XProf measurement containers, overlap accounting, and measured vs.
roofline comparison formatting.
"""

from __future__ import annotations

import bisect
import collections
import dataclasses
import functools
import gzip
import logging
import os
import pathlib
import re
from collections.abc import Mapping, Sequence
from typing import Any

import collective_cost
import expr
import roofline_model
import wire_proto

# ---------------------------------------------------------------------------
# `.xplane.pb` wire reading and TensorCore trace extraction
# ---------------------------------------------------------------------------

XPLANE_SUFFIX = '.xplane.pb'
XPLANE_GZ_SUFFIX = '.xplane.pb.gz'
METADATA_PLANE = '/host:metadata'
_TPU_PLANE = re.compile(r'^/device:TPU:(\d+)$')
_PROGRAM_ID = re.compile(r'\((\d+)\)\s*$')
_UINT64 = (1 << 64) - 1

operand_shapes = wire_proto.parse_operand_shapes
result_shape = wire_proto.parse_result_shape


@dataclasses.dataclass(frozen=True)
class Op:
    """One executed HLO instruction on a TensorCore."""

    start_ps: int
    end_ps: int
    name: str
    category: str
    tf_op: str
    source: str
    program_id: int
    text: str

    @property
    def dur_ps(self) -> int:
        return self.end_ps - self.start_ps


@dataclasses.dataclass(frozen=True)
class ProgramRun:
    """One execution of a program (HLO module) on a TensorCore."""

    program_id: int
    name: str
    start_ps: int
    end_ps: int


@dataclasses.dataclass
class CoreTrace:
    """Program runs and ops of one TensorCore, sorted by start time."""

    device: str
    runs: list[ProgramRun]
    ops: list[Op]

    @functools.cached_property
    def _starts(self) -> list[int]:
        return [op.start_ps for op in self.ops]

    def ops_in(self, start_ps: int, end_ps: int) -> list[Op]:
        lo = bisect.bisect_left(self._starts, start_ps)
        hi = bisect.bisect_left(self._starts, end_ps)
        return self.ops[lo:hi]


def host_files(path_or_dir: str) -> list[str]:
    """Returns all local `.xplane.pb` / `.xplane.pb.gz` files across DP ranks."""
    p = pathlib.Path(path_or_dir)
    if p.is_file():
        return [str(p)]
    if not p.is_dir():
        raise FileNotFoundError(f'XProf path not found: {path_or_dir}')
    all_files = sorted(
        str(f) for f in p.rglob('*') if f.is_file() and
        (f.name.endswith(XPLANE_SUFFIX) or f.name.endswith(XPLANE_GZ_SUFFIX)))
    non_lanes = [f for f in all_files if '/lanes/' not in f]
    candidates = non_lanes or all_files
    with_tpu = [f for f in candidates if b'/device:TPU:' in _raw_bytes(f)]
    return with_tpu or candidates


def _raw_bytes(path: str) -> bytes:
    raw = pathlib.Path(path).read_bytes()
    if path.endswith('.gz'):
        return gzip.decompress(raw)
    return raw


def _is_relevant_plane(name: str) -> bool:
    return name == METADATA_PLANE or bool(_TPU_PLANE.match(name))


def read_space(path: str) -> wire_proto.XSpace:
    """Reads TPU and metadata planes from a local `.xplane.pb` / `.gz` file."""
    return wire_proto.parse_xspace(_raw_bytes(path),
                                   keep_plane=_is_relevant_plane)


def tpu_planes(space: wire_proto.XSpace) -> list[wire_proto.XPlane]:
    """TensorCore planes (`/device:TPU:<n>`, never SparseCore) by ordinal."""
    found = []
    for plane in space.planes:
        m = _TPU_PLANE.match(plane.name)
        if m:
            found.append((int(m.group(1)), plane))
    return [p for _, p in sorted(found, key=lambda item: item[0])]


def _stat_value(stat: wire_proto.XStat, plane: wire_proto.XPlane) -> object:
    kind = stat.WhichOneof('value')
    if kind == 'ref_value':
        smd = plane.stat_metadata.get(stat.ref_value)
        return smd.name if smd is not None else ''
    return getattr(stat, kind) if kind else None


def _line(plane: wire_proto.XPlane, name: str) -> wire_proto.XLine | None:
    for line in plane.lines:
        if line.name == name or line.display_name == name:
            return line
    return None


def _unsigned(value: int) -> int:
    return value & _UINT64


def _program_id(name: str) -> int:
    m = _PROGRAM_ID.search(name)
    return int(m.group(1)) if m else -1


def core_trace(plane: wire_proto.XPlane) -> CoreTrace:
    """Extracts the program runs and op events of one TensorCore plane."""
    stat_names = {k: m.name for k, m in plane.stat_metadata.items()}
    wanted = ('hlo_category', 'tf_op', 'source', 'program_id')
    md_cache: dict[int, tuple[str, str, str, str, int, str]] = {}

    def op_meta(metadata_id: int) -> tuple[str, str, str, str, int, str]:
        hit = md_cache.get(metadata_id)
        if hit is not None:
            return hit
        md = plane.event_metadata[metadata_id]
        st: dict[str, object] = {}
        for s in md.stats:
            name = stat_names.get(s.metadata_id, '')
            if name in wanted:
                st[name] = _stat_value(s, plane)
        text = md.name
        inst = text.split(' = ', 1)[0].lstrip('%').strip()
        pid = st.get('program_id')
        meta = (
            inst,
            str(st.get('hlo_category', '') or ''),
            str(st.get('tf_op', '') or ''),
            str(st.get('source', '') or ''),
            _unsigned(pid) if isinstance(pid, int) else -1,
            text,
        )
        md_cache[metadata_id] = meta
        return meta

    runs: list[ProgramRun] = []
    modules = _line(plane, 'XLA Modules')
    if modules is not None:
        base = modules.timestamp_ns * 1000
        for e in modules.events:
            name = plane.event_metadata[e.metadata_id].name
            start = base + e.offset_ps
            runs.append(
                ProgramRun(_program_id(name), name, start,
                           start + e.duration_ps))
    ops: list[Op] = []
    op_line = _line(plane, 'XLA Ops')
    if op_line is not None:
        base = op_line.timestamp_ns * 1000
        for e in op_line.events:
            inst, cat, tf_op, src, pid, text = op_meta(e.metadata_id)
            start = base + e.offset_ps
            ops.append(
                Op(start, start + e.duration_ps, inst, cat, tf_op, src, pid,
                   text))
    runs.sort(key=lambda r: r.start_ps)
    ops.sort(key=lambda o: (o.start_ps, o.end_ps))
    return CoreTrace(plane.name, runs, ops)


def core_traces(space: wire_proto.XSpace) -> list[CoreTrace]:
    return [core_trace(p) for p in tpu_planes(space)]


def hlo_modules(
    space: wire_proto.XSpace,
    warnings: list[str] | None = None,
) -> dict[int, wire_proto.HloModule]:
    """Returns `{program_id: HloModule}` from `/host:metadata`."""
    out: dict[int, wire_proto.HloModule] = {}
    for plane in space.planes:
        if plane.name != METADATA_PLANE:
            continue
        stat_names = {k: m.name for k, m in plane.stat_metadata.items()}
        for pid, md in plane.event_metadata.items():
            for s in md.stats:
                if stat_names.get(
                        s.metadata_id) == 'Hlo Proto' and s.bytes_value:
                    up = _unsigned(pid)
                    try:
                        out[up] = wire_proto.parse_hlo_proto(s.bytes_value)
                    except Exception as exc:  # pylint: disable=broad-except
                        msg = (f'Failed to decode HloProto for program {up}:'
                               f' {exc}')
                        logging.warning('%s', msg)
                        if warnings is not None:
                            warnings.append(msg)
    return out


def read_session(
    directory: str,
    warnings: list[str] | None = None,
) -> tuple[list[CoreTrace], dict[int, wire_proto.HloModule]]:
    """Reads TensorCore traces and HLO modules across all DP rank `.xplane.pb`s."""
    traces: list[CoreTrace] = []
    seen_sigs: set[tuple[str, int, int, int]] = set()
    modules: dict[int, wire_proto.HloModule] = {}
    for path in host_files(directory):
        space = read_space(path)
        rank_tag = os.path.basename(path)
        for tr in core_traces(space):
            first_start = tr.runs[0].start_ps if tr.runs else 0
            sig = (tr.device, len(tr.runs), first_start, len(tr.ops))
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            if any(existing.device == tr.device for existing in traces):
                tr = CoreTrace(
                    device=f'{rank_tag}:{tr.device}',
                    runs=tr.runs,
                    ops=tr.ops,
                )
            traces.append(tr)
        modules.update(hlo_modules(space, warnings=warnings))
    return traces, modules


# ---------------------------------------------------------------------------
# Attribution result types, overlap accounting, and roofline diffs
# ---------------------------------------------------------------------------

OVERHEAD: tuple[tuple[str, str], ...] = (
    (
        'ovh_sync_wait',
        'XProf / cross-device sync overhead (warmup & arrival skew)',
    ),
    ('ovh_impl_coll', 'Extra collectives the compiler added'),
    ('ovh_unmodeled', 'Model work the roofline does not model'),
    ('ovh_attn_misc', 'Small helper kernels: attention (casts, masks)'),
    ('ovh_moe_misc', 'Small helper kernels: MoE (all-to-all offsets)'),
    ('ovh_act_quant', 'Dynamic activation quantization overhead (FP8/INT8)'),
    ('ovh_runtime', 'Memory copies & loop control'),
    ('ovh_other', 'Unclassified kernels'),
)

_COLL_KERNEL = re.compile(
    r'RaggedAllToAll|all_gather_persistent|one_shot_pallas_all_gather'
    r'|(?:^|\b)(?:all_gather|reduce_scatter|all_reduce|all_to_all'
    r'|ragged_all_to_all|collective_permute|pmax|psum)_\d+.*_fusion',
    re.IGNORECASE,
)

_NAME_CACHE_SIZE = 1 << 16


@functools.lru_cache(maxsize=_NAME_CACHE_SIZE)
def _strip_sig(name: str) -> str:
    return re.sub(r'[(<].*', '', name.replace('(anonymous namespace)::', ''))


@functools.lru_cache(maxsize=_NAME_CACHE_SIZE)
def _is_coll_kernel_name(name: str) -> bool:
    return bool(_COLL_KERNEL.search(_strip_sig(name)))


@dataclasses.dataclass
class Kernel:
    """One TPU op execution in a profiled step."""

    start_ns: int
    end_ns: int
    name: str
    hlo_op: str
    op: str | None = None
    resolved: bool = False
    excl_ns: int = 0
    region: str = ''  # pre | attn | ffn | head
    layer: int = -1
    layer_type: str = ''  # GLOBAL | LOCAL
    coll: str = ''
    row: str = ''
    coll_key: str = ''
    label: str = ''
    tf_op: str = ''
    src: str = ''
    wait_ns: int = 0
    fused_roles: tuple[str, ...] = ()

    @property
    def dur_ns(self) -> int:
        return self.end_ns - self.start_ns


@dataclasses.dataclass
class RowMeasure:
    """Aggregated per-step XProf measurements for one roofline or overhead row."""

    key: str
    ms: float = 0.0
    kernels: float = 0.0
    calls: float = 0.0
    fused_kernels: float = 0.0
    by_label: dict[str, float] = dataclasses.field(
        default_factory=lambda: collections.defaultdict(float))
    fused_roles: dict[str, float] = dataclasses.field(
        default_factory=lambda: collections.defaultdict(float))
    fused_into: dict[str, float] = dataclasses.field(
        default_factory=lambda: collections.defaultdict(float))
    by_src: dict[str, float] = dataclasses.field(
        default_factory=lambda: collections.defaultdict(float))

    def top(self, n: int) -> list[tuple[str, float]]:
        return sorted(self.by_label.items(), key=lambda kv: -kv[1])[:n]


REGION_SEGMENT = {
    'attn': 'layer',
    'ffn': 'layer',
    'pre': 'embed',
    'head': 'head',
}


@dataclasses.dataclass
class OverlapMeasure:
    """Measured comm / compute concurrency of one segment (ms per step)."""

    comm_ms: float = 0.0
    compute_ms: float = 0.0
    overlapped_ms: float = 0.0

    @property
    def alpha(self) -> float:
        m = min(self.comm_ms, self.compute_ms)
        return self.overlapped_ms / m if m > 0 else 0.0


@dataclasses.dataclass
class XprofResult:
    """Aggregated TPU XProf op attribution and overlap across steps."""

    n_steps: int
    rows: dict[str, RowMeasure]
    collectives: dict[str, RowMeasure]
    span_ms: float
    busy_ms: float
    sum_ms: float
    warnings: list[str]
    overlap: dict[str,
                  OverlapMeasure] = dataclasses.field(default_factory=dict)
    kernels: list[list[Kernel]] | None = None
    n_devices: int = 1
    pass_ms: list[dict[str, float]] = dataclasses.field(default_factory=list)
    device: str = 'TensorCore'

    @property
    def idle_ms(self) -> float:
        return self.span_ms - self.busy_ms

    @property
    def sync_wait_ms(self) -> float:
        return self.row_ms('ovh_sync_wait')

    @property
    def xprof_overhead_ms(self) -> float:
        """Profiling & cross-device sync overhead (sync_wait_ms + idle_ms)."""
        return self.sync_wait_ms + self.idle_ms

    @property
    def model_ms(self) -> float:
        """Measured model execution time excluding XProf / sync overhead."""
        return self.busy_ms - self.sync_wait_ms

    def row_ms(self, key: str) -> float:
        m = self.rows.get(key)
        return m.ms if m else 0.0


def exclusive_times(kernels: Sequence[Kernel]) -> int:
    """Sets `excl_ns` in earliest-start order so overlapping time is charged once."""
    covered: int | None = None
    for k in kernels:
        lo = k.start_ns if covered is None else max(k.start_ns, covered)
        k.excl_ns = max(0, k.end_ns - lo)
        covered = k.end_ns if covered is None else max(covered, k.end_ns)
    return sum(k.excl_ns for k in kernels)


def _merge(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _covered_ns(merged: list[tuple[int, int]], a: int, b: int) -> int:
    i = max(bisect.bisect_right(merged, (a, a)) - 1, 0)
    total = 0
    while i < len(merged) and merged[i][0] < b:
        lo, hi = max(a, merged[i][0]), min(b, merged[i][1])
        if hi > lo:
            total += hi - lo
        i += 1
    return total


def is_collective(k: Kernel) -> bool:
    return bool(k.coll) or _is_coll_kernel_name(k.name)


def measure_overlap(
    steps: Sequence[Sequence[Kernel]], ) -> dict[str, OverlapMeasure]:
    """Per segment: collective time that ran while a compute op ran."""
    out = {
        seg: OverlapMeasure()
        for seg in dict.fromkeys(REGION_SEGMENT.values())
    }
    n = max(len(steps), 1)
    for ks in steps:
        compute = _merge([(k.start_ns, k.end_ns) for k in ks
                          if not is_collective(k)])
        for k in ks:
            seg = REGION_SEGMENT.get(k.region)
            if seg is None:
                continue
            m = out[seg]
            if is_collective(k):
                m.comm_ms += k.dur_ns / 1e6 / n
                m.overlapped_ms += _covered_ns(compute, k.start_ns,
                                               k.end_ns) / 1e6 / n
            else:
                m.compute_ms += k.dur_ns / 1e6 / n
    return out


def _priced_collectives(
    roof: roofline_model.RooflineResult,
) -> dict[str, roofline_model.CollectiveCost]:
    out: dict[str, roofline_model.CollectiveCost] = {}
    for op_res in roof.ops_mean:
        for cc in op_res.collectives:
            out[cc.key] = cc
    return out


def _eval_collective_roofline(
    c: collective_cost.CollectiveSpec,
    priced_colls: Mapping[str, roofline_model.CollectiveCost],
    env: Mapping[str, float],
) -> tuple[float, float]:
    cc = priced_colls.get(c.key)
    if cc is not None:
        return cc.count, cc.t_ms
    n = expr.evaluate(c.count, env)
    if n <= 0:
        return 0.0, 0.0
    g = (max(0, round(expr.evaluate(c.group_expr, env)))
         if c.group_expr else c.group_size)
    chip_only = roofline_model.is_tpu_chip_only(c, g, env)
    t = n * collective_cost.call_ms(
        c.kind, expr.evaluate(c.payload, env), g, env, chip_only=chip_only)
    return n, t


def comparison_dict(
    xr: XprofResult,
    roof: roofline_model.RooflineResult,
    specs: Sequence[collective_cost.CollectiveSpec],
    top_labels: int = 5,
) -> dict[str, Any]:
    """Produces JSON-serializable measured vs. roofline comparison data."""
    mean = {o.key: o for o in roof.ops_mean}
    active_ops = [op for op in roof.program.ops if op.key in mean]
    rows: list[dict[str, Any]] = []
    for op in active_ops:
        r = mean[op.key]
        m = xr.rows.get(op.key)
        x = m.ms if m else 0.0
        row_item: dict[str, Any] = dict(
            key=op.key,
            label=r.label,
            category=op.category,
            bound=r.bound,
            roofline_ms=r.t_ms,
            measured_ms=x,
            gap_ms=x - r.t_ms,
            ratio=x / r.t_ms if r.t_ms > 0 and x > 0 else None,
            kernels=m.kernels if m else 0.0,
            top=[[lab, v] for lab, v in m.top(top_labels)] if m else [],
        )
        if m and m.fused_roles:
            row_item['fused_roles'] = [[
                k, v
            ] for k, v in sorted(m.fused_roles.items(), key=lambda kv: -kv[1])]
        if m and m.fused_into:
            row_item['fused_into'] = [[
                k, v
            ] for k, v in sorted(m.fused_into.items(), key=lambda kv: -kv[1])]
        if m and m.by_src:
            row_item['by_src'] = dict(m.by_src)
        rows.append(row_item)

    overhead: list[dict[str, Any]] = []
    for key, label in OVERHEAD:
        m = xr.rows.get(key)
        if not m:
            continue
        overhead.append(
            dict(
                key=key,
                label=label,
                measured_ms=m.ms,
                kernels=m.kernels,
                top=[[lab, v] for lab, v in m.top(top_labels)],
            ))
    gaps = [
        dict(key=r['key'], label=r['label'], kind='row', gap_ms=r['gap_ms'])
        for r in rows
    ] + [
        dict(
            key=o['key'],
            label=o['label'],
            kind='overhead',
            gap_ms=o['measured_ms'],
        ) for o in overhead if o['key'] != 'ovh_sync_wait'
    ]
    gaps.sort(key=lambda g: -g['gap_ms'])
    rows_ms = sum(r['measured_ms'] for r in rows)
    ovh_ms = sum(o['measured_ms'] for o in overhead)
    tol = 1e-6 * max(xr.busy_ms, 1.0)
    overlap = []
    for sg in roof.segments('mean'):
        m = xr.overlap.get(sg.key, OverlapMeasure())
        overlap.append(
            dict(
                key=sg.key,
                label=sg.label,
                roofline_alpha=sg.alpha,
                roofline_hidden_ms=sg.hidden_ms,
                measured_comm_ms=m.comm_ms,
                measured_compute_ms=m.compute_ms,
                measured_overlapped_ms=m.overlapped_ms,
                measured_alpha=m.alpha,
            ))
    env = dict(roof.env, kv=roof.env['kv_mean'])
    priced_colls = _priced_collectives(roof)
    colls = []
    for c in specs:
        n, t = _eval_collective_roofline(c, priced_colls, env)
        if n <= 0:
            continue
        m = xr.collectives.get(c.key)
        colls.append(
            dict(
                key=c.key,
                kind=c.kind,
                calls_roofline=n,
                calls_measured=m.calls if m else 0.0,
                ms_roofline=t,
                ms_measured=m.ms if m else 0.0,
            ))
    return dict(
        n_steps=xr.n_steps,
        n_devices=xr.n_devices,
        device=xr.device,
        span_ms=xr.span_ms,
        busy_ms=xr.busy_ms,
        model_ms=xr.model_ms,
        sync_wait_ms=xr.sync_wait_ms,
        xprof_overhead_ms=xr.xprof_overhead_ms,
        idle_ms=xr.idle_ms,
        sum_ms=xr.sum_ms,
        profiler_overhead=dict(
            sync_wait_ms=xr.sync_wait_ms,
            idle_ms=xr.idle_ms,
            total_ms=xr.xprof_overhead_ms,
        ),
        warnings=list(xr.warnings),
        rows=rows,
        overhead=overhead,
        biggest_gaps=gaps,
        invariants=dict(
            rows_ms=rows_ms,
            overhead_ms=ovh_ms,
            rows_plus_overhead_eq_busy=abs(rows_ms + ovh_ms - xr.busy_ms)
            <= tol,
            busy_plus_idle_eq_span=abs(xr.busy_ms + xr.idle_ms - xr.span_ms)
            <= tol,
            model_plus_xprof_overhead_eq_span=abs(xr.model_ms +
                                                  xr.xprof_overhead_ms -
                                                  xr.span_ms) <= tol,
        ),
        overlap=overlap,
        collectives=colls,
        pass_ms=list(xr.pass_ms),
    )
