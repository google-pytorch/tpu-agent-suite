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
"""Extracts compiled TPU collectives from an `HloModule` and checks roofline parity.

Compiler-side ground truth used to verify that every collective expected by the
analytical roofline exists in the compiled XLA HLO (same family, group size,
count, and payload) and to identify compiler-added collectives.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import re
from collections.abc import Mapping, Sequence

import collective_cost
import expr
import wire_proto

_COLLECTIVE_OPCODES = frozenset({
    'all-gather',
    'all-gather-start',
    'all-reduce',
    'all-reduce-start',
    'reduce-scatter',
    'reduce-scatter-start',
    'all-to-all',
    'all-to-all-start',
    'ragged-all-to-all',
    'ragged-all-to-all-start',
    'collective-permute',
    'collective-permute-start',
    'collective-broadcast',
})

_COMPILER_INTRINSIC_TARGETS = frozenset({
    'Pin',
    'Unpin',
    'SliceToDynamic',
    'PadToStatic',
    'annotate_device_placement',
})

_FLOAT_DTYPES = frozenset({
    'f4e2m1fn',
    'f8e8m0fnu',
    'f8e4m3',
    'f8e4m3fn',
    'f8e4m3fnuz',
    'f8e4m3b11fnuz',
    'f8e5m2',
    'f8e5m2fnuz',
    'f8e3m4',
    'f16',
    'bf16',
    'f32',
    'f64',
})
_INT_DTYPES = frozenset(
    {'s4', 'u4', 's8', 'u8', 's16', 'u16', 's32', 'u32', 's64', 'u64'})


@dataclasses.dataclass(frozen=True)
class HloCollective:
    """One collective instruction in the compiled TPU HLO."""

    name: str
    opcode: str
    kind: str
    group_size: int
    num_groups: int
    result_shapes: tuple[str, ...]
    result_bytes: float
    op_name: str
    computation: str
    multiplicity: int
    in_conditional: bool
    operand_shapes: tuple[str, ...] = ()
    operand_bytes: float = 0.0
    source: str = ''
    impl_name: str = ''
    strategy: str = ''


def _shape_str_and_bytes(shape: wire_proto.Shape) -> tuple[list[str], float]:
    """Returns printable leaf shapes and total bytes (tokens/opaque excluded)."""
    if shape.element_type == wire_proto.PrimitiveType.TUPLE:
        strs: list[str] = []
        total = 0.0
        for sub in shape.tuple_shapes:
            s, b = _shape_str_and_bytes(sub)
            strs.extend(s)
            total += b
        return strs, total
    elem_b = wire_proto.primitive_bytes(shape.element_type)
    if elem_b <= 0.0:
        return [], 0.0
    dims = list(shape.dimensions)
    numel = 1
    for d in dims:
        numel *= d
    dtype = wire_proto.primitive_name(shape.element_type)
    return [f'{dtype}[{",".join(str(d) for d in dims)}]'], numel * elem_b


def _parse_group_str(spec: str) -> tuple[int, int]:
    """Parses `'0,1,2,3;4,5,6,7'` into `(devices_per_group, num_groups)`."""
    groups = [g.strip() for g in spec.split(';') if g.strip()]
    if not groups:
        return 0, 0
    first = [tok.strip() for tok in groups[0].split(',') if tok.strip()]
    return len(first), len(groups)


def _raw_backend_config(
    inst: wire_proto.HloInstruction,
    module: wire_proto.HloModule | None,
) -> bytes:
    """Returns raw `backend_config` bytes, resolving payload table references."""
    if inst.backend_config_payload is not None:
        payload = inst.backend_config_payload
        if payload.HasField('id'):
            if module is not None and 0 <= payload.id < len(module.payloads):
                return module.payloads[payload.id]
            return b''
        if payload.value:
            return payload.value
    return inst.backend_config


def _mlir_collective_attrs(text: str) -> tuple[bool, int, int]:
    grp_match = re.search(
        r'\b(?:replica_groups|collective_groups)\s*=\s*"([^"]*)"', text)
    ranks_match = re.search(r'\b(?:num_ranks|world_size)\s*=\s*(\d+)', text)
    if grp_match:
        g, ng = _parse_group_str(grp_match.group(1))
        if g > 0:
            return True, g, ng
    if ranks_match:
        ranks = int(ranks_match.group(1))
        if ranks > 1:
            return True, ranks, 1
    return False, 0, 0


def _json_group_list(groups: object) -> tuple[int, int]:
    if isinstance(groups, str):
        return _parse_group_str(groups)
    if isinstance(groups, list) and groups:
        first = groups[0]
        if isinstance(first, dict) and isinstance(first.get('replica_ids'),
                                                  list):
            return len(first['replica_ids']), len(groups)
        if isinstance(first, list):
            return len(first), len(groups)
    return 0, 0


def _backend_collective_info(raw: bytes) -> tuple[bool, int, int]:
    if not raw:
        return False, 0, 0
    text = raw.decode('utf-8', errors='ignore').strip()
    if not text:
        return False, 0, 0
    try:
        cfg = json.loads(text)
    except json.JSONDecodeError:
        return _mlir_collective_attrs(text)
    if not isinstance(cfg, dict):
        return False, 0, 0
    cc_cfg = cfg.get('custom_call_backend_config')
    if isinstance(cc_cfg, dict) and isinstance(cc_cfg.get('attributes'), str):
        has_coll, g, ng = _mlir_collective_attrs(cc_cfg['attributes'])
        if has_coll:
            return True, g, ng
    coll_cfg = cfg.get('collective_backend_config')
    for sub in (coll_cfg if isinstance(coll_cfg, dict) else {}, cfg):
        for key in ('replica_groups', 'collective_groups'):
            if key in sub:
                g, ng = _json_group_list(sub[key])
                if g > 0:
                    return True, g, ng
        for key in ('num_ranks', 'world_size'):
            if isinstance(sub.get(key),
                          (int, str)) and str(sub[key]).isdigit():
                ranks = int(sub[key])
                if ranks > 1:
                    return True, ranks, 1
    return False, 0, 0


def _backend_collective_strategy(raw: bytes) -> str:
    """Extracts XLA TPU `collective_algorithm_config` strategy/emitter."""
    if not raw or b'collective_algorithm_config' not in raw:
        return ''
    try:
        cfg = json.loads(raw.decode('utf-8', errors='ignore'))
    except json.JSONDecodeError:
        return ''
    if not isinstance(cfg, dict):
        return ''
    cac = cfg.get('collective_algorithm_config')
    if not isinstance(cac, dict):
        return ''
    strategy = str(cac.get('strategy') or '').strip()
    emitter = str(cac.get('emitter') or '').strip()
    if strategy and emitter:
        return f'{strategy} ({emitter})'
    return strategy or emitter


def _group_info(
    inst: wire_proto.HloInstruction,
    module: wire_proto.HloModule | None = None,
) -> tuple[int, int]:
    """Returns `(devices per group, number of groups)`."""
    if inst.iota_collective_device_list is not None:
        iota = inst.iota_collective_device_list
        return int(iota.num_devices_per_group), int(iota.num_replica_groups)
    if inst.collective_device_list is not None:
        if inst.collective_device_list.iota_replica_group_list is not None:
            iota = inst.collective_device_list.iota_replica_group_list
            return int(iota.num_devices_per_group), int(
                iota.num_replica_groups)
        groups = inst.collective_device_list.replica_groups
        if groups:
            return len(groups[0].replica_ids), len(groups)
    if inst.replica_groups:
        return len(inst.replica_groups[0].replica_ids), len(
            inst.replica_groups)
    _, g, ng = _backend_collective_info(_raw_backend_config(inst, module))
    return g, ng


def _shape_meta(shape_str: str) -> tuple[str, list[int], int]:
    dtype, dims, numel, _ = wire_proto.parse_shape_str(shape_str)
    cat = ('float' if dtype in _FLOAT_DTYPES else
           ('int' if dtype in _INT_DTYPES else 'other'))
    return cat, dims, numel


def _infer_collective_kind(
    opcode: str,
    target: str,
    op_shapes: Sequence[str],
    res_shapes: Sequence[str],
    group_size: int,
) -> str:
    """Infers normalized collective kind from HLO opcode or tensor contract."""
    op_low = opcode.lower()
    if 'ragged-all-to-all' in op_low:
        return 'RaggedAllToAll'
    if 'all-gather' in op_low:
        return 'AllGather'
    if 'reduce-scatter' in op_low:
        return 'ReduceScatter'
    if 'all-reduce' in op_low:
        return 'AllReduce'
    if 'all-to-all' in op_low:
        return 'AllToAll'
    if 'collective-permute' in op_low:
        return 'CollectivePermute'
    if 'collective-broadcast' in op_low:
        return 'CollectiveBroadcast'

    key = (opcode + ' ' + target).lower()
    if 'ragged' in key:
        return 'RaggedAllToAll'
    if 'all_gather' in key or 'all-gather' in key:
        return 'AllGather'
    if 'reduce_scatter' in key or 'reduce-scatter' in key:
        return 'ReduceScatter'
    if 'all_reduce' in key or 'all-reduce' in key:
        return 'AllReduce'
    if 'all_to_all' in key or 'all-to-all' in key:
        return 'AllToAll'

    op_meta = [_shape_meta(s) for s in op_shapes]
    res_meta = [_shape_meta(s) for s in res_shapes]
    if op_meta and len(op_meta) == len(res_meta):
        same_cat = all(o[0] == r[0] for o, r in zip(op_meta, res_meta))
        if same_cat and group_size > 1:
            if all(r[2] == o[2] * group_size
                   for o, r in zip(op_meta, res_meta)):
                return 'AllGather'
            if all(o[2] == r[2] * group_size
                   for o, r in zip(op_meta, res_meta)):
                return 'ReduceScatter'
        if same_cat and group_size == 0:
            if all(r[2] > o[2] and len(r[1]) == len(o[1])
                   for o, r in zip(op_meta, res_meta)):
                return 'AllGather'
            if all(o[2] > r[2] and len(r[1]) == len(o[1])
                   for o, r in zip(op_meta, res_meta)):
                return 'ReduceScatter'
        if tuple(op_shapes) == tuple(res_shapes):
            return 'AllReduce'
    if (len(op_meta) >= 2 and res_meta
            and any(m[0] == 'int' and m[2] > 1 for m in op_meta[1:])
            and tuple(op_shapes) != tuple(res_shapes)):
        return 'RaggedAllToAll'
    return 'OtherCollective'


def _known_trip_count(
    inst: wire_proto.HloInstruction,
    module: wire_proto.HloModule | None = None,
) -> int | None:
    """Reads `known_trip_count` from a while-loop backend_config."""
    raw = _raw_backend_config(inst, module)
    if not raw:
        return None
    try:
        cfg = json.loads(raw.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError):
        match = re.search(rb'known_trip_count.{0,20}?(\d+)', raw)
        return int(match.group(1)) if match else None
    ktc = cfg.get('known_trip_count') if isinstance(cfg, dict) else None
    if isinstance(ktc, dict) and 'n' in ktc:
        return int(ktc['n'])
    return None


def _is_collective(
    inst: wire_proto.HloInstruction,
    module: wire_proto.HloModule | None = None,
) -> bool:
    """Returns True if `inst` is a TPU collective instruction."""
    if inst.opcode in _COLLECTIVE_OPCODES:
        return True
    if inst.opcode != 'custom-call':
        return False
    target = inst.custom_call_target
    if target in _COMPILER_INTRINSIC_TARGETS or target.startswith('__'):
        return False
    g, _ = _group_info(inst, module)
    if g > 1:
        return True
    has_coll, _, _ = _backend_collective_info(_raw_backend_config(
        inst, module))
    return has_coll


def _norm_kernel_spelling(name: str) -> str:
    return name.replace('.', '_').replace('-', '_')


def _wrapped_collective(
    inst: wire_proto.HloInstruction,
    comps: Mapping[int, wire_proto.HloComputation],
    module: wire_proto.HloModule,
) -> (tuple[wire_proto.HloInstruction, int, wire_proto.OpMetadata, str] | None
      ):
    """Unwraps `async-start` or `fusion` collectives with `impl_name`."""
    if inst.opcode == 'fusion':
        for fcid in inst.called_computation_ids:
            fcomp = comps.get(fcid)
            if fcomp is None:
                continue
            for fsub in fcomp.instructions:
                if _is_collective(fsub, module):
                    md = fsub.metadata if fsub.metadata.op_name else inst.metadata
                    return fsub, fcid, md, _norm_kernel_spelling(inst.name)
        return None
    if inst.opcode != 'async-start':
        return None
    for cid in inst.called_computation_ids:
        comp = comps.get(cid)
        if comp is None:
            continue
        for sub in comp.instructions:
            if _is_collective(sub, module):
                md = sub.metadata if sub.metadata.op_name else inst.metadata
                return sub, cid, md, _norm_kernel_spelling(sub.name)
            if sub.opcode == 'fusion':
                for fcid in sub.called_computation_ids:
                    fcomp = comps.get(fcid)
                    if fcomp is None:
                        continue
                    for fsub in fcomp.instructions:
                        if _is_collective(fsub, module):
                            md = (fsub.metadata if fsub.metadata.op_name else
                                  (sub.metadata
                                   if sub.metadata.op_name else inst.metadata))
                            return fsub, fcid, md, _norm_kernel_spelling(
                                sub.name)
    return None


def extract_collectives(module: wire_proto.HloModule) -> list[HloCollective]:
    """Walks the call graph from the entry and returns all collectives."""
    comps = {c.id: c for c in module.computations}
    results: list[HloCollective] = []
    visiting: set[int] = set()

    def visit(comp_id: int, multiplicity: int, in_conditional: bool) -> None:
        comp = comps.get(comp_id)
        if comp is None or comp_id in visiting:
            return
        visiting.add(comp_id)
        by_id = {i.id: i for i in comp.instructions}
        for inst in comp.instructions:
            wrapped = _wrapped_collective(inst, comps, module)
            if _is_collective(inst, module) or wrapped is not None:
                src = wrapped[0] if wrapped is not None else inst
                target = src.custom_call_target
                md = wrapped[2] if wrapped is not None else inst.metadata
                opcode = (f'custom-call:{target}'
                          if src.opcode == 'custom-call' else src.opcode)
                group_size, num_groups = _group_info(src, module)
                res_proto = src.shape
                if (src.opcode
                        in ('all-gather-start', 'collective-permute-start')
                        and res_proto.element_type
                        == wire_proto.PrimitiveType.TUPLE
                        and len(res_proto.tuple_shapes) >= 2):
                    res_proto = res_proto.tuple_shapes[1]
                shapes, nbytes = _shape_str_and_bytes(res_proto)
                op_shapes: list[str] = []
                op_bytes = 0.0
                if wrapped is None:
                    operand_owner = by_id
                else:
                    operand_owner = {
                        i.id: i
                        for i in comps[wrapped[1]].instructions
                    }
                for oid in src.operand_ids:
                    operand = operand_owner.get(oid)
                    if operand is None:
                        continue
                    s, b = _shape_str_and_bytes(operand.shape)
                    op_shapes.extend(s)
                    op_bytes += b
                impl_name = (wrapped[3] if wrapped is not None else
                             _norm_kernel_spelling(inst.name))
                kind = _infer_collective_kind(src.opcode, target, op_shapes,
                                              shapes, group_size)
                if (src.opcode == 'custom-call' and group_size == 0
                        and op_shapes and shapes):
                    op0_meta = _shape_meta(op_shapes[0])
                    res0_meta = _shape_meta(shapes[0])
                    if (kind == 'AllGather' and op0_meta[2] > 0
                            and res0_meta[2] > op0_meta[2]
                            and res0_meta[2] % op0_meta[2] == 0):
                        group_size = res0_meta[2] // op0_meta[2]
                    elif (kind == 'ReduceScatter' and res0_meta[2] > 0
                          and op0_meta[2] > res0_meta[2]
                          and op0_meta[2] % res0_meta[2] == 0):
                        group_size = op0_meta[2] // res0_meta[2]
                strategy = _backend_collective_strategy(
                    _raw_backend_config(src, module))
                if not strategy and src is not inst:
                    strategy = _backend_collective_strategy(
                        _raw_backend_config(inst, module))
                results.append(
                    HloCollective(
                        name=inst.name,
                        opcode=opcode,
                        kind=kind,
                        group_size=group_size,
                        num_groups=num_groups,
                        result_shapes=tuple(shapes),
                        result_bytes=nbytes,
                        op_name=md.op_name,
                        computation=comp.name,
                        multiplicity=multiplicity,
                        in_conditional=in_conditional,
                        operand_shapes=tuple(op_shapes),
                        operand_bytes=op_bytes,
                        source=f'{md.source_file}:{md.source_line}'
                        if md.source_file else '',
                        impl_name=impl_name,
                        strategy=strategy,
                    ))
                continue
            if inst.opcode == 'while':
                trip = _known_trip_count(inst, module)
                body = (inst.called_computation_ids[-1]
                        if inst.called_computation_ids else None)
                if len(inst.called_computation_ids) == 2:
                    body = inst.called_computation_ids[1]
                if body is not None:
                    visit(body, multiplicity * (trip if trip else 1),
                          in_conditional)
            elif inst.opcode == 'conditional':
                for cid in inst.called_computation_ids:
                    visit(cid, multiplicity, True)
            elif inst.opcode in ('call', 'async-start', 'command-buffer'):
                for cid in inst.called_computation_ids:
                    visit(cid, multiplicity, in_conditional)
        visiting.discard(comp_id)

    visit(module.entry_computation_id, 1, False)
    return results


def scheduled_collectives(
    module: wire_proto.HloModule, ) -> list[HloCollective]:
    """Collectives in execution order, following the module schedule."""
    comps = {c.id: c for c in module.computations}
    seqs: dict[int, list[int]] = {}
    if module.schedule is not None:
        for cid, seq in module.schedule.sequences.items():
            seqs[cid] = list(seq.instruction_ids)
    by_name = {c.name: c for c in extract_collectives(module)}
    out: list[HloCollective] = []

    def walk(comp_id: int) -> None:
        comp = comps.get(comp_id)
        if comp is None:
            return
        insts = {i.id: i for i in comp.instructions}
        order = seqs.get(comp_id) or [i.id for i in comp.instructions]
        for iid in order:
            inst = insts.get(iid)
            if inst is None:
                continue
            if inst.name in by_name:
                out.append(by_name[inst.name])
                continue
            if inst.opcode == 'while' and len(
                    inst.called_computation_ids) == 2:
                trip = _known_trip_count(inst, module) or 1
                for _ in range(trip):
                    walk(inst.called_computation_ids[1])
            elif inst.opcode in (
                    'call',
                    'conditional',
                    'command-buffer',
                    'async-start',
            ):
                for cid in inst.called_computation_ids:
                    walk(cid)

    walk(module.entry_computation_id)
    return out


# ---------------------------------------------------------------------------
# Verification check: roofline collectives vs. compiled TPU HLO
# ---------------------------------------------------------------------------

_FAMILY = {
    'AllGather': 'gather',
    'ReduceScatter': 'reduce',
    'AllReduce': 'reduce',
    'RaggedAllToAll': 'a2a',
    'AllToAll': 'a2a',
}

_RAGGED_DIRECTION = {'moe_ep_dispatch': 1, 'moe_ep_combine': -1}


def _shape_bytes(shape: str) -> float:
    return wire_proto.parse_shape_str(shape)[3]


def hlo_payload(row: Mapping[str, object]) -> float:
    """Per-device payload under the roofline convention."""
    kind = str(row['kind'])
    res = float(row['result_bytes'])  # type: ignore[arg-type]
    opd = float(row.get('operand_bytes', 0.0))  # type: ignore[arg-type]
    shapes = row.get('operand_shapes') or ()
    res_shapes = row.get('result_shapes') or ()
    if kind == 'AllGather':
        return res
    if kind == 'RaggedAllToAll':
        op0 = str(shapes[0]) if shapes else ''  # type: ignore[index]
        rs0 = str(res_shapes[0]) if res_shapes else ''  # type: ignore[index]
        first = _shape_bytes(op0) if op0 else opd
        res0 = _shape_bytes(rs0) if rs0 else res
        return min(first, res0 if res0 > 0 else res)
    return opd if opd else res


def _ragged_direction(row: Mapping[str, object]) -> int:
    shapes = row.get('operand_shapes') or ()
    if not shapes:
        return 0
    send = _shape_bytes(str(shapes[0]))  # type: ignore[index]
    res = float(row['result_bytes'])  # type: ignore[arg-type]
    return (res > send) - (res < send)


def _candidate_payloads(row: Mapping[str, object]) -> list[float]:
    """Returns candidate per-device payloads accounting for tuple leaves."""
    base = hlo_payload(row)
    out = [base]
    kind = str(row['kind'])
    shapes = [str(s) for s in row.get('operand_shapes') or ()
              ]  # type: ignore[union-attr]
    res_shapes = [str(s) for s in row.get('result_shapes') or ()
                  ]  # type: ignore[union-attr]

    if kind == 'AllGather':
        leaf_list = res_shapes
    elif kind in ('ReduceScatter', 'AllReduce'):
        leaf_list = shapes or res_shapes
    else:
        leaf_list = []
    if len(leaf_list) >= 2:
        by_numel: dict[int, float] = collections.defaultdict(float)
        for s in leaf_list:
            dt, _, numel, b = wire_proto.parse_shape_str(s)
            if b > 0:
                out.append(b)
                if dt in ('f32', 'bf16', 'f16', 's32'):
                    by_numel[numel] += b
        for total_b in by_numel.values():
            if total_b > 0:
                out.append(total_b)
    return out


@dataclasses.dataclass
class MatchResult:
    key: str
    kind: str
    expected_count: float
    matched_count: int
    expected_payload: float
    hlo_payloads: list[float]
    lowered_as: list[str]
    hlo_names: list[str] = dataclasses.field(default_factory=list)
    strategies: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class HloCheck:
    """Summary of roofline-to-HLO collective matching results."""

    matches: list[MatchResult]
    unmatched: list[Mapping[str, object]]
    hlo_total: int

    def ok(self, payload_tol: float = 0.30) -> bool:
        for m in self.matches:
            if m.matched_count != round(m.expected_count):
                return False
            for p in m.hlo_payloads:
                if abs(p -
                       m.expected_payload) > payload_tol * m.expected_payload:
                    return False
        return True


def check(
    collectives: Sequence[collective_cost.CollectiveSpec],
    env: Mapping[str, float],
    hlo_rows: Sequence[Mapping[str, object]],
) -> HloCheck:
    """Greedy matching of roofline collectives to compiled TPU collectives."""
    devices = env['gpus']
    pool = []
    for r in hlo_rows:
        for _ in range(int(r.get('multiplicity',
                                 1))):  # type: ignore[arg-type]
            pool.append(r)
    used = [False] * len(pool)
    results = []
    specs = sorted(collectives, key=lambda c: -expr.evaluate(c.payload, env))
    for c in specs:
        want_n = expr.evaluate(c.count, env)
        want_p = expr.evaluate(c.payload, env)
        fam = _FAMILY[c.kind]
        want_g = (round(expr.evaluate(c.group_expr, env))
                  if c.group_expr else c.group_size)
        cands = []
        for i, r in enumerate(pool):
            if used[i] or _FAMILY.get(str(r['kind'])) != fam:
                continue
            raw_g = int(r['group_size'])  # type: ignore[arg-type]
            is_custom = str(r.get('opcode', '')).startswith('custom-call:')
            g = raw_g or (0 if is_custom else int(devices))
            if g and g != want_g:
                continue
            want_dir = _RAGGED_DIRECTION.get(c.key)
            if (want_dir and str(r['kind']) == 'RaggedAllToAll'
                    and _ragged_direction(r) not in (0, want_dir)):
                continue
            cand_ps = _candidate_payloads(r)
            best_p = min(cand_ps, key=lambda p, wp=want_p: abs(p - wp))
            cands.append((abs(best_p - want_p) / max(want_p, 1.0), i, best_p))
        cands.sort()
        take = [x for x in cands if x[0] <= 0.30][:int(round(want_n))]
        for _, i, _ in take:
            used[i] = True
        results.append(
            MatchResult(
                key=c.key,
                kind=c.kind,
                expected_count=want_n,
                matched_count=len(take),
                expected_payload=want_p,
                hlo_payloads=[p for _, _, p in take],
                lowered_as=sorted({str(pool[i]['opcode'])
                                   for _, i, _ in take}),
                hlo_names=[str(pool[i].get('name', '')) for _, i, _ in take],
                strategies=sorted({
                    str(pool[i].get('strategy', ''))
                    for _, i, _ in take if pool[i].get('strategy')
                }),
            ))
    unmatched = [pool[i] for i in range(len(pool)) if not used[i]]
    return HloCheck(results, unmatched, len(pool))
