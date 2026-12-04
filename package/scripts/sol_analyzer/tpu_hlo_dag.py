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
"""HLO DAG and inner-fusion attribution for TPU XProf profiles.

Replaces positional slot guessing with compiler ground truth from the compiled
`HloModule` in XProf's `/host:metadata` plane:

1. Landmark-anchored backbone DAG (`_detect_landmarks`, `_attach_collectives`,
   `_compute_spine_bounds`): locates per-layer FFN exit landmarks, mixer exit
   GEMMs, embedding, and output collectives, then computes O(V+E) topological
   `(pred, succ)` bounds along the `2L` sublayer spine.
2. Inner-fusion semantic classification (`_compute_sublayer_stages`,
   `_collect_special_regions`, `_classify_ops`): inspects each fusion's inner
   computation body alongside its exact intra-sublayer DAG edge.
3. Explicit multi-role fusion tracking (`_detect_fused_roles`).
4. Hard guardrail: unrecognized ops route to `ovh_unmodeled` with producer/
   consumer landmark hints.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

import tpu_op_match
import wire_proto

GemmSpec = tpu_op_match.GemmSpec
DagContext = tpu_op_match.DagContext

_PT = wire_proto.PrimitiveType
_FP8_TYPES = frozenset({
    _PT.F8E4M3FN,
    _PT.F8E5M2,
    _PT.F8E4M3FNUZ,
    _PT.F8E5M2FNUZ,
    _PT.F8E4M3B11FNUZ,
    _PT.F8E3M4,
    _PT.F8E4M3,
})
_INT_TYPES = frozenset({
    _PT.PRED,
    _PT.S4,
    _PT.U4,
    _PT.S8,
    _PT.U8,
    _PT.S16,
    _PT.U16,
    _PT.S32,
    _PT.U32,
    _PT.S64,
    _PT.U64,
})
_COLLECTIVE_OPCODES = frozenset({
    'all-reduce',
    'all-reduce-start',
    'all-reduce-done',
    'all-gather',
    'all-gather-start',
    'all-gather-done',
    'reduce-scatter',
    'reduce-scatter-start',
    'reduce-scatter-done',
    'all-to-all',
    'all-to-all-start',
    'all-to-all-done',
    'ragged-all-to-all',
    'collective-permute',
    'collective-permute-start',
    'collective-permute-done',
})
_ALL_REDUCE_OPCODES = frozenset(
    {'all-reduce', 'all-reduce-start', 'all-reduce-done'})
_ALL_GATHER_OPCODES = frozenset(
    {'all-gather', 'all-gather-start', 'all-gather-done'})
_REDUCE_SCATTER_OPCODES = frozenset(
    {'reduce-scatter', 'reduce-scatter-start', 'reduce-scatter-done'})
_TRANSPARENT_OPCODES = frozenset({
    'bitcast',
    'bitcast-convert',
    'copy',
    'copy-start',
    'copy-done',
    'get-tuple-element',
    'reshape',
    'transpose',
    'tuple',
    'domain',
    'optimization-barrier',
})
_PURE_DATA_OPCODES = _TRANSPARENT_OPCODES | frozenset({
    'async-start',
    'async-update',
    'async-done',
    'broadcast',
    'concatenate',
    'constant',
    'convert',
    'dynamic-slice',
    'dynamic-update-slice',
    'iota',
    'pad',
    'parameter',
    'reverse',
    'slice',
})
_INDEX_MATH_OPCODES = frozenset({
    'add',
    'and',
    'clamp',
    'compare',
    'divide',
    'gather',
    'iota',
    'maximum',
    'minimum',
    'multiply',
    'not',
    'or',
    'remainder',
    'select',
    'shift-left',
    'shift-right-arithmetic',
    'shift-right-logical',
    'subtract',
    'xor',
})
_MOE_EXIT_KINDS = frozenset({'moe_down', 'moe_fused_ep'})
_PRE = -1
_POST = -2
_SHARED = -3


@dataclasses.dataclass(frozen=True)
class OpAttribution:
    """Compiler-grounded attribution of one HLO instruction."""

    row: str
    region: str
    layer: int = -1
    layer_type: str = ''
    coll_key: str = ''
    is_coll: bool = False
    src: str = 'hlo_dag'
    fused_roles: tuple[str, ...] = ()
    gemm_dims: tuple[int, int] | None = None
    producer_hint: str = ''
    consumer_hint: str = ''
    inner_ops: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class ModuleAttribution:
    """Attribution map for every instruction in a compiled `HloModule`."""

    by_name: Mapping[str, OpAttribution]
    mismatched_mixers: int = 0
    warnings: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class _InstFeatures:
    """Extracted opcode, shape, inner-fusion, and metadata facts of an HLO op."""

    inst: wire_proto.HloInstruction
    opcode: str
    eff_opcode: str
    inner_opcodes: frozenset[str]
    reduce_ops: frozenset[str]
    source: str
    op_name: str
    inner_sources: frozenset[str]
    inner_op_names: frozenset[str]
    has_gemm: bool
    gemm_dims: tuple[int, int] | None
    is_fp8_output: bool
    has_fp8_convert: bool
    has_abs_max: bool
    has_rsqrt_or_var: bool
    has_rsqrt: bool
    has_silu: bool
    has_logistic: bool
    has_quant_guard: bool
    is_pure_data: bool
    is_pure_layout: bool
    is_int_only: bool
    kernel_kind: str
    result_numel: int
    result_shapes: tuple[tuple[int, ...], ...]
    operand_shapes: tuple[tuple[int, ...], ...]


@dataclasses.dataclass(frozen=True)
class _DagGraph:
    """Precomputed entry-computation graph, features, and active model traits."""

    insts: list[wire_proto.HloInstruction]
    entry_by_id: dict[int, wire_proto.HloInstruction]
    comp_by_id: dict[int, wire_proto.HloComputation]
    order: list[int]
    operands: dict[int, tuple[int, ...]]
    users: dict[int, tuple[int, ...]]
    feats: dict[int, _InstFeatures]
    has_swa: bool
    has_kda: bool
    has_mla: bool
    has_moe: bool
    has_parallel_dense_moe: bool
    has_sandwich_norms: bool
    ar_row_map: dict[str, str]
    in_norm_map: dict[str, str]


@dataclasses.dataclass(frozen=True)
class _BackboneLandmarks:
    """Anchor landmarks defining the L-layer decoder backbone."""

    mlp_downs: list[int]
    mlp_down_idx: dict[int, int]
    mlp_down_specs: list[GemmSpec]
    moe_layer_set: set[int]
    pred_mlp_in: dict[int, int]
    succ_mlp_out: dict[int, int]
    mixer_outs: list[int]
    emb_ids: list[int]
    emb_main: int | None
    exit_landmarks: dict[int, str]


@dataclasses.dataclass(frozen=True)
class _SpecialRegions:
    """Pre-identified mHC and MLA/DSA cache-relayout node sets."""

    from_mhc_pre: set[int]
    to_mhc_post: set[int]
    to_mhc_pre: set[int]
    dsa_scatter_ids: set[int]
    dsa_cache_write_layout_ids: set[int]
    dsa_score_layout_ids: set[int]
    mla_kv_layout_ids: set[int]


def _leaf_shapes(shape: wire_proto.Shape) -> list[wire_proto.Shape]:
    if shape.element_type == _PT.TUPLE:
        out: list[wire_proto.Shape] = []
        for sub in shape.tuple_shapes:
            out.extend(_leaf_shapes(sub))
        return out
    if shape.element_type in (
            _PT.PRIMITIVE_TYPE_INVALID,
            _PT.TOKEN,
            _PT.OPAQUE_TYPE,
    ):
        return []
    return [shape]


def _resolve_source(
    md: wire_proto.OpMetadata,
    sfi: wire_proto.StackFrameIndex | None,
) -> str:
    if md.source_file:
        return (f'{md.source_file}:{md.source_line}'
                if md.source_line else md.source_file)
    if sfi is None or md.stack_frame_id <= 0:
        return ''
    fid = md.stack_frame_id
    if fid > len(sfi.stack_frames):
        return ''
    frame = sfi.stack_frames[fid - 1]
    loc_id = frame.file_location_id
    if loc_id <= 0 or loc_id > len(sfi.file_locations):
        return ''
    loc = sfi.file_locations[loc_id - 1]
    fn_id = loc.file_name_id
    if fn_id <= 0 or fn_id > len(sfi.file_names):
        return ''
    fname = sfi.file_names[fn_id - 1]
    return f'{fname}:{loc.line}' if loc.line else fname


def _gemm_dims_from_shapes(
    res_shapes: Sequence[tuple[int, ...]],
    op_shapes: Sequence[tuple[int, ...]],
    tokens: int,
) -> tuple[int, int] | None:
    for raw_res in res_shapes:
        res = [x for x in raw_res if x != 1]
        if len(res) < 2:
            continue
        if len(res) == 2 and tokens in res:
            n = res[1] if res[0] == tokens else res[0]
        else:
            n = res[-1]
        best: tuple[tuple[bool, int], int] | None = None
        for shape in op_shapes:
            s = [x for x in shape if x != 1]
            if len(s) != 2 or n not in s:
                continue
            k = s[0] if s[1] == n else s[1]
            score = (k != tokens, s[0] * s[1])
            if best is None or score > best[0]:
                best = (score, k)
        if best is not None:
            return (best[1], n)
    return None


def _is_bmm_conv(
    inst: wire_proto.HloInstruction,
    local_by_id: Mapping[int, wire_proto.HloInstruction],
) -> bool:
    if (inst.opcode != 'convolution' or inst.feature_group_count > 1
            or inst.batch_group_count > 1
            or inst.convolution_dimension_numbers is None
            or len(inst.operand_ids) < 2):
        return False
    cdn = inst.convolution_dimension_numbers
    if (len(cdn.input_spatial_dimensions) != 1
            or len(cdn.kernel_spatial_dimensions) != 1
            or len(cdn.output_spatial_dimensions) != 1):
        return False
    lhs = local_by_id.get(inst.operand_ids[0])
    rhs = local_by_id.get(inst.operand_ids[1])
    if lhs is None or rhs is None:
        return False
    lhs_dims, rhs_dims, out_dims = (
        lhs.shape.dimensions,
        rhs.shape.dimensions,
        inst.shape.dimensions,
    )
    isd = cdn.input_spatial_dimensions[0]
    ksd = cdn.kernel_spatial_dimensions[0]
    osd = cdn.output_spatial_dimensions[0]
    if not (0 <= isd < len(lhs_dims) and 0 <= ksd < len(rhs_dims)
            and 0 <= osd < len(out_dims)):
        return False
    return (lhs_dims[isd] == rhs_dims[ksd] == out_dims[osd]
            and lhs_dims[cdn.input_feature_dimension]
            == rhs_dims[cdn.kernel_input_feature_dimension])


def _is_spatial_conv(
    inst: wire_proto.HloInstruction,
    local_by_id: Mapping[int, wire_proto.HloInstruction],
) -> bool:
    if inst.opcode != 'convolution':
        return False
    if _is_bmm_conv(inst, local_by_id):
        return False
    if inst.feature_group_count > 1 or inst.batch_group_count > 1:
        return True
    if inst.window is not None:
        for wd in inst.window.dimensions:
            if (wd.size > 1 or wd.stride > 1 or wd.padding_low != 0
                    or wd.padding_high != 0 or wd.window_dilation > 1
                    or wd.base_dilation > 1):
                return True
    if inst.convolution_dimension_numbers is not None and len(
            inst.operand_ids) >= 2:
        cdn = inst.convolution_dimension_numbers
        rhs = local_by_id.get(inst.operand_ids[1])
        if rhs is not None:
            rhs_dims = rhs.shape.dimensions
            if any(0 <= d < len(rhs_dims) and rhs_dims[d] > 1
                   for d in cdn.kernel_spatial_dimensions):
                return True
    return False


def _gemm_dims_from_dot(
    inst: wire_proto.HloInstruction,
    local_by_id: Mapping[int, wire_proto.HloInstruction],
    tokens: int,
) -> tuple[tuple[int, int] | None, bool]:
    if inst.opcode == 'dot' and len(inst.operand_ids) >= 2:
        lhs = local_by_id.get(inst.operand_ids[0])
        rhs = local_by_id.get(inst.operand_ids[1])
        ddn = inst.dot_dimension_numbers
        if (lhs is not None and rhs is not None and ddn is not None
                and ddn.lhs_contracting_dimensions
                and ddn.rhs_contracting_dimensions):
            lhs_dims = lhs.shape.dimensions
            rhs_dims = rhs.shape.dimensions
            lhs_b = set(ddn.lhs_batch_dimensions)
            rhs_b = set(ddn.rhs_batch_dimensions)
            lhs_c = set(ddn.lhs_contracting_dimensions)
            rhs_c = set(ddn.rhs_contracting_dimensions)
            k = tpu_op_match.numel(
                [lhs_dims[d] for d in ddn.lhs_contracting_dimensions])
            lhs_non = tpu_op_match.numel([
                d for i, d in enumerate(lhs_dims)
                if i not in lhs_c and i not in lhs_b
            ])
            rhs_non = tpu_op_match.numel([
                d for i, d in enumerate(rhs_dims)
                if i not in rhs_c and i not in rhs_b
            ])
            batch_n = (tpu_op_match.numel(
                [lhs_dims[d]
                 for d in ddn.lhs_batch_dimensions]) if lhs_b else 1)
            if not lhs_b:
                if lhs_non == tokens and rhs_non != tokens:
                    return (k, rhs_non), True
                if rhs_non == tokens and lhs_non != tokens:
                    return (k, lhs_non), True
                return (k, rhs_non), True
            if lhs_non == tokens:
                return (k, rhs_non), True
            if rhs_non == tokens:
                return (k, lhs_non), True
            if batch_n == tokens and lhs_non == k:
                return (k, rhs_non), True
            return None, True
    if (inst.opcode == 'convolution' and len(inst.operand_ids) >= 2
            and inst.convolution_dimension_numbers is not None):
        if _is_spatial_conv(inst, local_by_id):
            return None, True
        lhs = local_by_id.get(inst.operand_ids[0])
        rhs = local_by_id.get(inst.operand_ids[1])
        if lhs is not None and rhs is not None:
            cdn = inst.convolution_dimension_numbers
            lhs_dims = lhs.shape.dimensions
            rhs_dims = rhs.shape.dimensions
            lb = cdn.input_batch_dimension
            li = cdn.input_feature_dimension
            ki = cdn.kernel_input_feature_dimension
            ko = cdn.kernel_output_feature_dimension
            if (lb != li and ki != ko and 0 <= lb < len(lhs_dims)
                    and 0 <= li < len(lhs_dims) and 0 <= ki < len(rhs_dims)
                    and 0 <= ko < len(rhs_dims)
                    and all(0 <= d < len(lhs_dims)
                            for d in cdn.input_spatial_dimensions)
                    and lhs_dims[li] == rhs_dims[ki]):
                k = rhs_dims[ki]
                rhs_out = rhs_dims[ko]
                if _is_bmm_conv(inst, local_by_id):
                    return (k, rhs_out), True
                lhs_non = lhs_dims[lb] * tpu_op_match.numel(
                    [lhs_dims[d] for d in cdn.input_spatial_dimensions])
                if lhs_non == tokens and rhs_out != tokens:
                    return (k, rhs_out), True
                if rhs_out == tokens and lhs_non != tokens:
                    return (k, lhs_non), True
                return (k, rhs_out), True
    res_shapes = [tuple(s.dimensions) for s in _leaf_shapes(inst.shape)]
    op_shapes: list[tuple[int, ...]] = []
    for oid in inst.operand_ids:
        o = local_by_id.get(oid)
        if o is not None:
            op_shapes.extend(
                tuple(s.dimensions) for s in _leaf_shapes(o.shape))
    return _gemm_dims_from_shapes(res_shapes, op_shapes, tokens), False


def _extract_features(
    inst: wire_proto.HloInstruction,
    entry_by_id: Mapping[int, wire_proto.HloInstruction],
    comp_by_id: Mapping[int, wire_proto.HloComputation],
    sfi: wire_proto.StackFrameIndex | None,
    tokens: int,
    d_model: int = 0,
) -> _InstFeatures:
    """Inspects an entry instruction and its fused/called computations."""
    opcode = inst.opcode
    eff_opcode = opcode
    source = _resolve_source(inst.metadata, sfi)
    op_name = inst.metadata.op_name or ''
    inner_opcodes: set[str] = set()
    reduce_ops: set[str] = set()
    inner_sources: set[str] = set()
    inner_op_names: set[str] = set()
    has_fp8_convert = False
    dot_dims: tuple[int, int] | None = None
    explicit_dot_dims = False
    has_dot_or_conv = opcode == 'dot' or (
        opcode == 'convolution' and not _is_spatial_conv(inst, entry_by_id))

    if opcode in ('async-start', 'async-update', 'async-done'):
        wrapped = None
        cur = inst
        for _ in range(6):
            if cur.called_computation_ids:
                wrapped = comp_by_id.get(cur.called_computation_ids[0])
                break
            if cur.opcode in ('async-done',
                              'async-update') and cur.operand_ids:
                nxt = entry_by_id.get(cur.operand_ids[0])
                if nxt is None:
                    break
                cur = nxt
            else:
                break
        if wrapped is not None:
            queue = [wrapped]
            seen_c: set[int] = set()
            found_eff = False
            while queue and not found_eff:
                wc = queue.pop(0)
                if wc.id in seen_c:
                    continue
                seen_c.add(wc.id)
                for wi in wc.instructions:
                    if wi.opcode in _COLLECTIVE_OPCODES:
                        eff_opcode = (f'{wi.opcode}-done'
                                      if opcode == 'async-done' else wi.opcode)
                        if not op_name and wi.metadata.op_name:
                            op_name = wi.metadata.op_name
                        if not source:
                            source = _resolve_source(wi.metadata, sfi)
                        found_eff = True
                        break
                    if wi.opcode == 'gather':
                        eff_opcode = 'gather'
                        inner_opcodes.add('gather')
                    elif wi.opcode in ('call',
                                       'fusion') and wi.called_computation_ids:
                        for scid in wi.called_computation_ids:
                            sc = comp_by_id.get(scid)
                            if sc is not None:
                                queue.append(sc)
        if eff_opcode == opcode and ('all-reduce' in inst.name
                                     or 'all_reduce' in op_name):
            eff_opcode = ('all-reduce-done'
                          if opcode == 'async-done' else 'all-reduce-start')

    if opcode == 'fusion' and inst.called_computation_ids:
        fcomp = comp_by_id.get(inst.called_computation_ids[0])
        if fcomp is not None:
            local_by_id = {ci.id: ci for ci in fcomp.instructions}
            for ci in fcomp.instructions:
                oc = ci.opcode
                inner_opcodes.add(oc)
                cs = _resolve_source(ci.metadata, sfi)
                if cs:
                    inner_sources.add(cs)
                if ci.metadata.op_name:
                    inner_op_names.add(ci.metadata.op_name)
                if oc == 'convert' and ci.shape.element_type in _FP8_TYPES:
                    has_fp8_convert = True
                elif oc == 'reduce':
                    for rcid in ci.called_computation_ids:
                        rcomp = comp_by_id.get(rcid)
                        if rcomp is not None:
                            for ri in rcomp.instructions:
                                if ri.opcode not in ('parameter', 'constant',
                                                     'tuple'):
                                    reduce_ops.add(ri.opcode)
                elif oc == 'dot' or (oc == 'convolution' and
                                     not _is_spatial_conv(ci, local_by_id)):
                    has_dot_or_conv = True
                    if dot_dims is None:
                        dot_dims, explicit_dot_dims = _gemm_dims_from_dot(
                            ci, local_by_id, tokens)
    elif opcode == 'reduce':
        for rcid in inst.called_computation_ids:
            rcomp = comp_by_id.get(rcid)
            if rcomp is not None:
                for ri in rcomp.instructions:
                    if ri.opcode not in ('parameter', 'constant', 'tuple'):
                        reduce_ops.add(ri.opcode)
    elif has_dot_or_conv:
        dot_dims, explicit_dot_dims = _gemm_dims_from_dot(
            inst, entry_by_id, tokens)

    res_leaves = _leaf_shapes(inst.shape)
    res_shapes = tuple(tuple(s.dimensions) for s in res_leaves)
    op_shapes: list[tuple[int, ...]] = []
    for oid in inst.operand_ids:
        o = entry_by_id.get(oid)
        if o is not None:
            op_shapes.extend(
                tuple(s.dimensions) for s in _leaf_shapes(o.shape))

    if has_dot_or_conv and not explicit_dot_dims:
        outer_dims = _gemm_dims_from_shapes(res_shapes, op_shapes, tokens)
        if dot_dims is None or (outer_dims is not None
                                and dot_dims[0] == tokens
                                and outer_dims[0] != tokens):
            dot_dims = outer_dims

    is_fp8_output = any(s.element_type in _FP8_TYPES for s in res_leaves)
    is_int_only = bool(res_leaves) and all(s.element_type in _INT_TYPES
                                           for s in res_leaves)
    result_numel = tpu_op_match.numel(res_shapes[0]) if res_shapes else 0

    all_ops = inner_opcodes if opcode == 'fusion' else frozenset({opcode})
    has_abs_max = 'abs' in all_ops and 'maximum' in reduce_ops
    has_rsqrt = 'rsqrt' in all_ops
    has_var = 'multiply' in all_ops and 'add' in reduce_ops
    has_rsqrt_or_var = has_rsqrt or has_var
    has_logistic = 'logistic' in all_ops
    has_silu = has_logistic and 'multiply' in all_ops
    has_quant_guard = 'select' in all_ops and ('compare' in all_ops
                                               or 'divide' in all_ops
                                               or 'maximum' in all_ops)
    layout_only_ops = _TRANSPARENT_OPCODES | frozenset({
        'async-start',
        'async-update',
        'async-done',
        'slice',
        'dynamic-slice',
        'pad',
        'parameter',
        'constant',
        'reverse',
    })
    if opcode == 'fusion':
        is_pure_layout = bool(inner_opcodes) and inner_opcodes.issubset(
            layout_only_ops)
        is_pure_data = (bool(inner_opcodes)
                        and inner_opcodes.issubset(_PURE_DATA_OPCODES)
                        and not is_fp8_output and not has_fp8_convert)
    else:
        is_layout_cc = (opcode == 'custom-call' and inst.custom_call_target
                        in tpu_op_match.LAYOUT_CUSTOM_CALLS)
        is_pure_layout = (eff_opcode in layout_only_ops
                          and opcode != 'custom-call') or is_layout_cc
        is_pure_data = (eff_opcode in _PURE_DATA_OPCODES and not is_fp8_output
                        and opcode != 'custom-call') or (is_layout_cc
                                                         and not is_fp8_output)

    return _InstFeatures(
        inst=inst,
        opcode=opcode,
        eff_opcode=eff_opcode,
        inner_opcodes=frozenset(inner_opcodes),
        reduce_ops=frozenset(reduce_ops),
        source=source,
        op_name=op_name,
        inner_sources=frozenset(inner_sources),
        inner_op_names=frozenset(inner_op_names),
        has_gemm=has_dot_or_conv and dot_dims is not None,
        gemm_dims=dot_dims,
        is_fp8_output=is_fp8_output,
        has_fp8_convert=has_fp8_convert,
        has_abs_max=has_abs_max,
        has_rsqrt_or_var=has_rsqrt_or_var,
        has_rsqrt=has_rsqrt,
        has_silu=has_silu,
        has_logistic=has_logistic,
        has_quant_guard=has_quant_guard,
        is_pure_data=is_pure_data,
        is_pure_layout=is_pure_layout,
        is_int_only=is_int_only,
        kernel_kind=tpu_op_match.kernel_kind_from_inst(inst,
                                                       op_name,
                                                       d_model=d_model),
        result_numel=result_numel,
        result_shapes=res_shapes,
        operand_shapes=tuple(op_shapes),
    )


def _topo_order(insts: Sequence[wire_proto.HloInstruction]) -> list[int]:
    by_id = {i.id: i for i in insts}
    in_deg: dict[int, int] = {i.id: 0 for i in insts}
    users: dict[int, list[int]] = {i.id: [] for i in insts}
    for i in insts:
        seen: set[int] = set()
        for oid in i.operand_ids:
            if oid in by_id and oid not in seen:
                seen.add(oid)
                in_deg[i.id] += 1
                users[oid].append(i.id)
    ready = [i.id for i in insts if in_deg[i.id] == 0]
    order: list[int] = []
    idx = 0
    while idx < len(ready):
        u = ready[idx]
        idx += 1
        order.append(u)
        for v in users[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                ready.append(v)
    if len(order) < len(insts):
        seen_set = set(order)
        order.extend(i.id for i in insts if i.id not in seen_set)
    return order


def _all_sources(f: _InstFeatures) -> str:
    return ' '.join(
        (f.source, *sorted(f.inner_sources))) if f.inner_sources else f.source


def _all_op_names(f: _InstFeatures) -> str:
    return ' '.join(
        (f.op_name,
         *sorted(f.inner_op_names))) if f.inner_op_names else f.op_name


def _is_embed_inst(f: _InstFeatures, ctx: DagContext) -> bool:
    if tpu_op_match.EMBED_SOURCE_RE.search(_all_sources(f)):
        return True
    if tpu_op_match.head(f.op_name) == 'embedding':
        return True
    if f.opcode == 'gather' or 'gather' in f.inner_opcodes:
        if any(
                len(s) == 2 and s[1] == ctx.d_model and s[0] > ctx.d_model
                for s in f.operand_shapes) and any(
                    len(s) == 2 and s[0] == ctx.tokens and s[1] == ctx.d_model
                    for s in f.result_shapes):
            return True
    return False


def _is_layer_ar(f: _InstFeatures, ctx: DagContext) -> bool:
    if f.eff_opcode not in _ALL_REDUCE_OPCODES:
        return False
    want = ctx.tokens * ctx.d_model
    return f.result_numel == want or any(
        tpu_op_match.numel(sh) == want for sh in f.result_shapes)


def _is_rope_inst(f: _InstFeatures) -> bool:
    return bool(tpu_op_match.ROPE_SOURCE_RE.search(_all_sources(f)))


def _is_layernorm_source(f: _InstFeatures) -> bool:
    return bool(tpu_op_match.LAYERNORM_SOURCE_RE.search(_all_sources(f)))


def _is_quant_telemetry(f: _InstFeatures) -> bool:
    return bool(
        tpu_op_match.QUANT_RE.search(_all_op_names(f))
        or tpu_op_match.QUANT_RE.search(f.inst.name))


def _trace_back_to_landmark(
    uid: int,
    operands: Mapping[int, tuple[int, ...]],
    feats: Mapping[int, _InstFeatures],
    landmarks: Mapping[int, str],
    allow_mask: bool = False,
) -> int | None:
    stack = list(operands[uid])
    visited: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        if cur in landmarks:
            return cur
        cf = feats[cur]
        is_emb_mask = allow_mask and (
            cf.opcode == 'select' or
            (cf.opcode == 'fusion' and bool(cf.inner_opcodes)
             and cf.inner_opcodes.issubset(_PURE_DATA_OPCODES
                                           | _INDEX_MATH_OPCODES)))
        if (cf.is_pure_data or cf.is_pure_layout or is_emb_mask
                or cf.opcode in (
                    'all-reduce-start',
                    'async-start',
                    'async-update',
                    'get-tuple-element',
                )):
            stack.extend(operands[cur])
    return None


def _reaches_back_through_layout(
    uid: int,
    operands: Mapping[int, tuple[int, ...]],
    feats: Mapping[int, _InstFeatures],
    targets: set[int],
) -> bool:
    stack = list(operands[uid])
    visited: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        if cur in targets:
            return True
        if feats[cur].is_pure_layout or feats[cur].is_pure_data:
            stack.extend(operands[cur])
    return False


def _short_hint(uid: int, feats: Mapping[int, _InstFeatures],
                rows: Mapping[int, str]) -> str:
    r = rows.get(uid)
    if r and not r.startswith('ovh_'):
        return r
    f = feats[uid]
    return 'param' if f.opcode == 'parameter' else f'{f.opcode}:{f.inst.name[:24]}'


def _nearest_hints(
    uid: int,
    operands: Mapping[int, tuple[int, ...]],
    users: Mapping[int, tuple[int, ...]],
    feats: Mapping[int, _InstFeatures],
    rows: Mapping[int, str],
) -> tuple[str, str]:

    def _search(adj: Mapping[int, tuple[int, ...]]) -> str:
        frontier = list(adj[uid])
        seen: set[int] = {uid}
        best_fallback = ''
        steps = 0
        while frontier and steps < 24:
            cur = frontier.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            steps += 1
            r = rows.get(cur, '')
            if r and not r.startswith('ovh_'):
                return r
            if not best_fallback:
                best_fallback = _short_hint(cur, feats, rows)
            if feats[cur].is_pure_data:
                frontier.extend(adj[cur])
        return best_fallback or 'none'

    return _search(operands), _search(users)


def _sublayer_reach(
    seeds: set[int],
    sub_order: Sequence[int],
    allowed: set[int],
    adj: Mapping[int, tuple[int, ...]],
) -> set[int]:
    reach = set(seeds)
    for u in sub_order:
        if u not in reach and any(p in reach for p in adj[u] if p in allowed):
            reach.add(u)
    return reach


def _index_nested_names(
    entry_insts: Sequence[wire_proto.HloInstruction],
    comp_by_id: Mapping[int, wire_proto.HloComputation],
) -> dict[str, int]:
    out: dict[str, int] = {}
    for inst in entry_insts:
        if not inst.called_computation_ids or inst.opcode == 'fusion':
            continue
        queue = list(inst.called_computation_ids)
        visited: set[int] = set()
        while queue:
            cid = queue.pop()
            if cid in visited:
                continue
            visited.add(cid)
            comp = comp_by_id.get(cid)
            if comp is None:
                continue
            for ci in comp.instructions:
                out.setdefault(ci.name, inst.id)
                for sub_cid in ci.called_computation_ids:
                    if sub_cid not in visited:
                        queue.append(sub_cid)
    return out


# ---------------------------------------------------------------------------
# Focused helper stages for `attribute_main_module`
# ---------------------------------------------------------------------------


def _build_dag_graph(
    module: wire_proto.HloModule,
    ctx: DagContext,
    *,
    tokens: int,
) -> _DagGraph | None:
    if not module.computations:
        return None
    comp_by_id = {c.id: c for c in module.computations}
    entry = (comp_by_id.get(module.entry_computation_id)
             or module.computations[-1])
    insts = list(entry.instructions)
    if not insts:
        return None
    entry_by_id = {i.id: i for i in insts}
    sfi = module.stack_frame_index
    order = _topo_order(insts)
    operands = {
        i.id: tuple(oid for oid in i.operand_ids if oid in entry_by_id)
        for i in insts
    }
    users_mut: dict[int, list[int]] = {i.id: [] for i in insts}
    for i in insts:
        for oid in operands[i.id]:
            users_mut[oid].append(i.id)
    users = {k: tuple(v) for k, v in users_mut.items()}
    feats = {
        uid:
        _extract_features(entry_by_id[uid],
                          entry_by_id,
                          comp_by_id,
                          sfi,
                          tokens,
                          d_model=ctx.d_model)
        for uid in order
    }
    has_swa = 'swa_qkv_proj' in ctx.rows
    has_kda = 'kda_qkvb_proj' in ctx.rows
    has_mla = 'mla_qkv_a_proj' in ctx.rows
    has_moe = 'moe_gate_up' in ctx.rows
    has_parallel_dense_moe = 'ffn_out_comm' in ctx.rows and has_moe
    has_sandwich_norms = ('swa_norms' in ctx.rows or 'attn_norms' in ctx.rows
                          or 'mlp_norms' in ctx.rows)
    ar_row_map = {
        'pre':
        'emb_comm',
        'local': ('swa_out_comm' if has_swa else
                  ('kda_out_comm' if has_kda else 'gdn_out_comm')),
        'global':
        'attn_out_comm',
        'mlp':
        'ffn_out_comm' if 'ffn_out_comm' in ctx.rows else 'mlp_out_comm',
    }
    local_in_norm = ('swa_norms' if 'swa_norms' in ctx.rows else
                     ('swa_in_norm' if has_swa else
                      ('kda_in_norm' if has_kda else 'gdn_in_norm')))
    in_norm_map = {
        'local':
        local_in_norm,
        'global':
        ('mla_in_norm' if has_mla else
         ('attn_norms' if 'attn_norms' in ctx.rows else 'attn_in_norm')),
        'mlp':
        'mlp_norms' if 'mlp_norms' in ctx.rows else 'mlp_in_norm',
    }
    return _DagGraph(
        insts=insts,
        entry_by_id=entry_by_id,
        comp_by_id=comp_by_id,
        order=order,
        operands=operands,
        users=users,
        feats=feats,
        has_swa=has_swa,
        has_kda=has_kda,
        has_mla=has_mla,
        has_moe=has_moe,
        has_parallel_dense_moe=has_parallel_dense_moe,
        has_sandwich_norms=has_sandwich_norms,
        ar_row_map=ar_row_map,
        in_norm_map=in_norm_map,
    )


def _detect_landmarks(
    g: _DagGraph,
    kinds: Sequence[str],
    ctx: DagContext,
) -> _BackboneLandmarks | None:
    """Locates the L FFN exit landmarks, L mixer exit GEMMs, and embedding."""
    n_layers = len(kinds)
    mlp_down_specs = [s for s in ctx.gemms if s.row == 'mlp_down']
    mlp_down_shapes = {(s.k, s.n) for s in mlp_down_specs}
    mlp_gate_up_shapes = {(s.k, s.n)
                          for s in ctx.gemms if s.row == 'mlp_gate_up'}
    raw_mlp_downs = [
        uid for uid in g.order
        if (g.feats[uid].has_gemm and g.feats[uid].gemm_dims in mlp_down_shapes
            ) or (not g.has_parallel_dense_moe
                  and g.feats[uid].kernel_kind in _MOE_EXIT_KINDS)
    ]
    if len(raw_mlp_downs) > n_layers and mlp_gate_up_shapes:

        def _fed_by_mlp_gate_up(start_uid: int) -> bool:
            stack = list(g.operands[start_uid])
            seen: set[int] = set()
            steps = 0
            while stack and steps < 256:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                steps += 1
                cf = g.feats[cur]
                if cf.has_gemm:
                    if cf.gemm_dims in mlp_gate_up_shapes:
                        return True
                    continue
                if cf.kernel_kind or cf.eff_opcode in _COLLECTIVE_OPCODES:
                    continue
                stack.extend(g.operands[cur])
            return False

        mlp_downs = [
            uid for uid in raw_mlp_downs
            if g.feats[uid].kernel_kind in _MOE_EXIT_KINDS
            or _fed_by_mlp_gate_up(uid)
        ]
    else:
        mlp_downs = raw_mlp_downs
    if len(mlp_downs) != n_layers:
        return None
    mlp_down_idx = {uid: i for i, uid in enumerate(mlp_downs)}
    moe_layer_set = {
        i
        for i, uid in enumerate(mlp_downs)
        if g.feats[uid].kernel_kind in _MOE_EXIT_KINDS
    }

    pred_mlp_in: dict[int, int] = {}
    pred_mlp_out: dict[int, int] = {}
    for uid in g.order:
        pin = max((pred_mlp_out[p] for p in g.operands[uid]), default=-1)
        pred_mlp_in[uid] = pin
        pred_mlp_out[uid] = mlp_down_idx.get(uid, pin)

    succ_mlp_in: dict[int, int] = {}
    succ_mlp_out: dict[int, int] = {}
    for uid in reversed(g.order):
        sout = min((succ_mlp_in[v] for v in g.users[uid]), default=n_layers)
        succ_mlp_out[uid] = sout
        succ_mlp_in[uid] = mlp_down_idx.get(uid, sout)

    for layer_idx in range(1, n_layers):
        if pred_mlp_in[mlp_downs[layer_idx]] != layer_idx - 1:
            return None

    mixer_exit_shapes = {
        'local': {(s.k, s.n)
                  for s in ctx.gemms
                  if s.row in ('gdn_out_proj', 'swa_o_proj', 'kda_o_proj')},
        'global': {(s.k, s.n)
                   for s in ctx.gemms
                   if s.row in ('attn_o_proj', 'mla_o_proj')},
    }
    mixer_outs: list[int] = []
    for layer_idx, kind in enumerate(kinds):
        want_shapes = mixer_exit_shapes[kind]
        cands = [
            uid for uid in g.order
            if uid not in mlp_down_idx and g.feats[uid].has_gemm
            and g.feats[uid].gemm_dims in want_shapes and pred_mlp_in[uid] ==
            layer_idx - 1 and succ_mlp_out[uid] == layer_idx
        ]
        if len(cands) != 1:
            return None
        mixer_outs.append(cands[0])

    emb_ids = [
        uid for uid in g.order if pred_mlp_in[uid] == -1
        and succ_mlp_out[uid] == 0 and _is_embed_inst(g.feats[uid], ctx)
    ]
    emb_main = emb_ids[-1] if emb_ids else None

    exit_landmarks: dict[int, str] = {}
    if emb_main is not None:
        exit_landmarks[emb_main] = 'pre'
    for layer_idx in range(n_layers):
        exit_landmarks[mixer_outs[layer_idx]] = f'mixer:{layer_idx}'
        exit_landmarks[mlp_downs[layer_idx]] = f'mlp:{layer_idx}'
    if g.has_parallel_dense_moe:
        for uid in g.order:
            if g.feats[uid].kernel_kind in _MOE_EXIT_KINDS:
                l_idx = pred_mlp_in[uid] + 1
                if 0 <= l_idx < n_layers:
                    exit_landmarks[uid] = f'mlp:{l_idx}'
    shared_down_shapes = {(s.k, s.n)
                          for s in ctx.gemms if s.row == 'shared_down'}
    if shared_down_shapes:
        for uid in g.order:
            if (g.feats[uid].has_gemm
                    and g.feats[uid].gemm_dims in shared_down_shapes):
                l_idx = succ_mlp_out[uid] - 1
                if 0 <= l_idx < n_layers:
                    exit_landmarks[uid] = f'mlp:{l_idx}'
    if g.has_moe and not g.has_parallel_dense_moe:
        for uid in g.order:
            if g.feats[uid].kernel_kind == 'moe_combine':
                l_idx = pred_mlp_in[uid]
                if 0 <= l_idx < n_layers:
                    exit_landmarks[uid] = f'mlp:{l_idx}'

    return _BackboneLandmarks(
        mlp_downs=mlp_downs,
        mlp_down_idx=mlp_down_idx,
        mlp_down_specs=mlp_down_specs,
        moe_layer_set=moe_layer_set,
        pred_mlp_in=pred_mlp_in,
        succ_mlp_out=succ_mlp_out,
        mixer_outs=mixer_outs,
        emb_ids=emb_ids,
        emb_main=emb_main,
        exit_landmarks=exit_landmarks,
    )


def _attach_collectives(
    g: _DagGraph,
    lm: _BackboneLandmarks,
    kinds: Sequence[str],
    ctx: DagContext,
) -> tuple[int | None, dict[int, list[int]], dict[int, list[int]], dict[
        int, tuple[str, int]], set[int]]:
    """Attaches embedding and per-sublayer output collectives via DAG edges."""
    n_layers = len(kinds)
    emb_ar: int | None = None
    mixer_ars: dict[int, list[int]] = {i: [] for i in range(n_layers)}
    mlp_ars: dict[int, list[int]] = {i: [] for i in range(n_layers)}
    ar_owner: dict[int, tuple[str, int]] = {}
    pos_in_order = {uid: idx for idx, uid in enumerate(g.order)}
    mixer0_pos = pos_in_order[lm.mixer_outs[0]]

    for uid in g.order:
        f = g.feats[uid]
        is_rs = ((g.has_moe or bool(lm.moe_layer_set))
                 and f.eff_opcode in _REDUCE_SCATTER_OPCODES
                 and f.result_numel == ctx.tokens * ctx.d_model)
        if not _is_layer_ar(f, ctx) and not is_rs:
            continue
        if is_rs:
            l_idx = lm.pred_mlp_in[uid]
            if 0 <= l_idx < n_layers and (
                    lm.succ_mlp_out[uid] == l_idx + 1 or
                (l_idx == n_layers - 1 and lm.succ_mlp_out[uid] == n_layers)):
                mlp_ars[l_idx].append(uid)
                ar_owner[uid] = ('mlp', l_idx)
            continue
        pre_l0 = lm.pred_mlp_in[uid] == -1 and lm.succ_mlp_out[uid] == 0
        src_lm = _trace_back_to_landmark(uid,
                                         g.operands,
                                         g.feats,
                                         lm.exit_landmarks,
                                         allow_mask=pre_l0)
        if src_lm is None and pre_l0 and pos_in_order[uid] < mixer0_pos:
            emb_ar = uid
            ar_owner[uid] = ('pre', -1)
            continue
        if src_lm is None and (g.has_moe or lm.moe_layer_set):
            l_idx = lm.pred_mlp_in[uid]
            if 0 <= l_idx < n_layers and lm.succ_mlp_out[uid] > l_idx:
                if (lm.succ_mlp_out[uid] == l_idx + 1
                        or (l_idx == n_layers - 1
                            and lm.succ_mlp_out[uid] == n_layers)):
                    mlp_ars[l_idx].append(uid)
                    ar_owner[uid] = ('mlp', l_idx)
                    continue
        if src_lm is None:
            continue
        tag = lm.exit_landmarks[src_lm]
        if tag == 'pre':
            emb_ar = uid
            ar_owner[uid] = ('pre', -1)
        elif tag.startswith('mixer:'):
            layer_idx = int(tag.split(':', 1)[1])
            mixer_ars[layer_idx].append(uid)
            ar_owner[uid] = (kinds[layer_idx], layer_idx)
        elif tag.startswith('mlp:'):
            layer_idx = int(tag.split(':', 1)[1])
            mlp_ars[layer_idx].append(uid)
            ar_owner[uid] = ('mlp', layer_idx)

    emb_mask_ids: set[int] = set()
    if emb_ar is not None and lm.emb_main is not None:
        stack = list(g.operands[emb_ar])
        seen_m: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in seen_m or cur == lm.emb_main:
                continue
            seen_m.add(cur)
            cf = g.feats[cur]
            if cf.opcode == 'select' or (
                    cf.opcode == 'fusion' and not cf.is_int_only
                    and bool(cf.inner_opcodes)
                    and cf.inner_opcodes.issubset(_PURE_DATA_OPCODES
                                                  | _INDEX_MATH_OPCODES)):
                emb_mask_ids.add(cur)
                stack.extend(g.operands[cur])
            elif cf.is_pure_data:
                stack.extend(g.operands[cur])

    return emb_ar, mixer_ars, mlp_ars, ar_owner, emb_mask_ids


def _compute_spine_bounds(
    g: _DagGraph,
    lm: _BackboneLandmarks,
    kinds: Sequence[str],
    emb_ar: int | None,
    mixer_ars: Mapping[int, list[int]],
    mlp_ars: Mapping[int, list[int]],
    emb_mask_ids: set[int],
) -> tuple[dict[int, int], dict[int, list[int]], dict[int, str]]:
    """Assigns every instruction to a sublayer `0..2L-1`, `_PRE`, `_POST`, or `_SHARED`."""
    n_layers = len(kinds)
    n_subs = 2 * n_layers
    spine_end: list[int] = []
    for layer_idx in range(n_layers):
        spine_end.append(mixer_ars[layer_idx][-1]
                         if mixer_ars[layer_idx] else lm.mixer_outs[layer_idx])
        spine_end.append(mlp_ars[layer_idx][-1] if mlp_ars[layer_idx] else lm.
                         mlp_downs[layer_idx])
    spine_idx = {uid: s for s, uid in enumerate(spine_end)}

    after_emb: dict[int, bool] = {}
    emb_seed = emb_ar if emb_ar is not None else lm.emb_main
    for uid in g.order:
        f = g.feats[uid]
        if uid == emb_seed or uid in spine_idx or uid in lm.mlp_down_idx:
            after_emb[uid] = True
        elif (emb_seed is None and lm.pred_mlp_in[uid] == -1
              and lm.succ_mlp_out[uid] == 0
              and (uid == lm.mixer_outs[0] or f.has_gemm or bool(f.kernel_kind)
                   or f.has_rsqrt_or_var)):
            after_emb[uid] = True
        else:
            after_emb[uid] = any(after_emb[p] for p in g.operands[uid])

    pred_sub_in: dict[int, int] = {}
    pred_sub_out: dict[int, int] = {}
    for uid in g.order:
        pin = max((pred_sub_out[p] for p in g.operands[uid]), default=-1)
        pred_sub_in[uid] = pin
        pred_sub_out[uid] = spine_idx.get(uid, pin)

    succ_sub_in: dict[int, int] = {}
    succ_sub_out: dict[int, int] = {}
    for uid in reversed(g.order):
        sout = min((succ_sub_in[v] for v in g.users[uid]), default=n_subs)
        succ_sub_out[uid] = sout
        succ_sub_in[uid] = spine_idx.get(uid, sout)

    sub_of: dict[int, int] = {}
    for uid in lm.emb_ids:
        sub_of[uid] = _PRE
    for uid in emb_mask_ids:
        sub_of[uid] = _PRE
    if emb_ar is not None:
        sub_of[emb_ar] = _PRE
    for layer_idx in range(n_layers):
        sub_of[lm.mixer_outs[layer_idx]] = 2 * layer_idx
        sub_of[lm.mlp_downs[layer_idx]] = 2 * layer_idx + 1
        for a in mixer_ars[layer_idx]:
            sub_of[a] = 2 * layer_idx
        for a in mlp_ars[layer_idx]:
            sub_of[a] = 2 * layer_idx + 1

    for uid in g.order:
        if uid in sub_of or not after_emb[uid]:
            continue
        sout = succ_sub_out[uid]
        pin = pred_sub_in[uid]
        if sout < n_subs:
            sub_of[uid] = sout
        elif pin == n_subs - 1:
            sub_of[uid] = _POST
        else:
            op_subs = [
                sub_of[p] for p in g.operands[uid]
                if p in sub_of and sub_of[p] >= 0
            ]
            sub_of[uid] = max(op_subs) if op_subs else _POST

    param_targets: dict[int, set[int]] = {}
    for uid in reversed(g.order):
        if uid in sub_of:
            continue
        t: set[int] = set()
        for v in g.users[uid]:
            if v in sub_of:
                t.add(sub_of[v])
            else:
                t.update(param_targets.get(v, ()))
        param_targets[uid] = t
        if not t:
            sub_of[uid] = _PRE
        elif len(t) == 1:
            sub_of[uid] = next(iter(t))
        else:
            non_special = {s for s in t if s >= 0}
            layers = {s // 2 for s in non_special}
            if _PRE in t and not non_special:
                sub_of[uid] = _PRE
            elif len(layers) == 1 and _PRE not in t and _POST not in t:
                sub_of[uid] = min(non_special)
            else:
                sub_of[uid] = _SHARED

    sub_nodes: dict[int, list[int]] = {s: [] for s in range(n_subs)}
    for uid in g.order:
        s = sub_of[uid]
        if s >= 0:
            sub_nodes[s].append(uid)
    sub_kind: dict[int, str] = {}
    for layer_idx, kind in enumerate(kinds):
        sub_kind[2 * layer_idx] = kind
        sub_kind[2 * layer_idx + 1] = 'mlp'
    return sub_of, sub_nodes, sub_kind


def _compute_sublayer_stages(
    g: _DagGraph,
    lm: _BackboneLandmarks,
    sub_of: Mapping[int, int],
    sub_nodes: Mapping[int, list[int]],
    sub_kind: Mapping[int, str],
    ar_owner: Mapping[int, tuple[str, int]],
    ctx: DagContext,
) -> tuple[dict[int, str], dict[int, str], int, list[str]]:
    """Identifies per-sublayer landmarks and computes intra-sublayer DAG stages."""
    first_gemm_rows = {
        'local':
        frozenset({
            'gdn_in_proj',
            'gdn_in_proj_ba',
            'swa_qkv_proj',
            'kda_qkvb_proj',
            'kda_gate_a_proj',
        }),
        'global':
        frozenset({'attn_qkv_proj', 'mla_qkv_a_proj'}),
        'mlp':
        frozenset({'mlp_gate_up', 'moe_router', 'shared_gate_up'}),
    }
    last_gemm_row = {
        'local': ('swa_o_proj' if g.has_swa else
                  ('kda_o_proj' if g.has_kda else 'gdn_out_proj')),
        'global':
        'mla_o_proj' if g.has_mla else 'attn_o_proj',
        'mlp':
        'mlp_down',
    }
    router_shapes = {(s.k, s.n) for s in ctx.gemms if s.row == 'moe_router'}
    shared_gu_shapes = {(s.k, s.n)
                        for s in ctx.gemms if s.row == 'shared_gate_up'}
    router_shared_collision = router_shapes & shared_gu_shapes

    stage_of: dict[int, str] = {}
    landmark_row: dict[int, str] = {}
    mismatched_mixers = 0
    warns: list[str] = []

    for s, nodes in sub_nodes.items():
        node_set = set(nodes)
        kind = sub_kind[s]
        layer_idx = s // 2
        is_moe_sub = kind == 'mlp' and layer_idx in lm.moe_layer_set
        first_ids: set[int] = set()
        kern_ids: set[int] = set()
        last_ids: set[int] = set()
        found_kern_families: set[str] = set()
        to_moe_router: set[int] = set()
        if is_moe_sub and router_shared_collision:
            moe_router_targets = {
                uid
                for uid in nodes
                if g.feats[uid].kernel_kind in ('moe_router_topk',
                                                'moe_permute', 'moe_gate_up')
                or g.feats[uid].eff_opcode in _ALL_GATHER_OPCODES
            }
            to_moe_router = set(moe_router_targets)
            for uid in reversed(nodes):
                if uid not in to_moe_router and any(
                        v in to_moe_router and
                    (v in moe_router_targets or not g.feats[v].has_gemm)
                        for v in g.users[uid] if v in node_set):
                    to_moe_router.add(uid)

        for uid in nodes:
            f = g.feats[uid]
            op_all = _all_op_names(f).lower()
            if uid in ar_owner:
                if (is_moe_sub and f.eff_opcode in _REDUCE_SCATTER_OPCODES
                        and 'moe_comm_out' in ctx.rows):
                    landmark_row[uid] = 'moe_comm_out'
                elif is_moe_sub and 'moe_out_comm' in ctx.rows:
                    landmark_row[uid] = 'moe_out_comm'
                else:
                    landmark_row[uid] = g.ar_row_map[kind]
            elif f.eff_opcode in _COLLECTIVE_OPCODES:
                if (is_moe_sub and f.eff_opcode in _ALL_GATHER_OPCODES
                        and 'moe_comm_in' in ctx.rows):
                    landmark_row[uid] = 'moe_comm_in'
                elif (is_moe_sub and f.eff_opcode in _REDUCE_SCATTER_OPCODES
                      and 'moe_comm_out' in ctx.rows):
                    landmark_row[uid] = 'moe_comm_out'
                else:
                    landmark_row[uid] = 'ovh_impl_coll'
            elif f.kernel_kind:
                r = tpu_op_match.kernel_row(f.kernel_kind, ctx.rows)
                landmark_row[uid] = r
                fam = tpu_op_match.kernel_family(f.kernel_kind)
                if fam:
                    found_kern_families.add(fam)
                    kern_ids.add(uid)
                elif f.kernel_kind in ('moe_gate_up', 'moe_down',
                                       'moe_fused_ep'):
                    kern_ids.add(uid)
                    if is_moe_sub and f.kernel_kind in _MOE_EXIT_KINDS:
                        last_ids.add(uid)
            elif f.has_gemm:
                if kind == 'mlp' and ('ij,bje->bie' in op_all or 'ab,be->ae'
                                      in op_all or 'e,ef->f' in op_all):
                    landmark_row[uid] = ('moe_permute' if 'moe_permute'
                                         in ctx.rows else 'ovh_moe_misc')
                    continue
                if (g.has_mla and kind == 'global' and
                    ('ch,chp->cp' in op_all or 'while/body' in op_all)):
                    landmark_row[uid] = ('dsa_indexer_score'
                                         if 'dsa_indexer_score' in ctx.rows
                                         else 'ovh_attn_misc')
                    continue
                if (is_moe_sub and router_shared_collision
                        and f.gemm_dims in router_shared_collision):
                    r = ('moe_router'
                         if uid in to_moe_router else 'shared_gate_up')
                    own = True
                else:
                    r, own = tpu_op_match.match_gemm(f.gemm_dims, kind, ctx)
                if not r:
                    landmark_row[uid] = 'ovh_unmodeled'
                    warns.append(
                        f'GEMM with weight {f.gemm_dims} matches no roofline GEMM'
                    )
                else:
                    if not own:
                        warns.append(f'{r} GEMM found in a {kind} sublayer')
                    landmark_row[uid] = r
                    if r in first_gemm_rows[kind]:
                        first_ids.add(uid)
                    if r == last_gemm_row[kind] or (is_moe_sub
                                                    and r == 'shared_down'):
                        last_ids.add(uid)

        if kind in ('local', 'global'):
            local_fam = ('swa' if g.has_swa else
                         ('kda' if g.has_kda else 'gdn'))
            global_fam = 'mla' if g.has_mla else 'attn'
            want_fam = local_fam if kind == 'local' else global_fam
            other_fam = global_fam if kind == 'local' else local_fam
            if (want_fam not in found_kern_families
                    or other_fam in found_kern_families):
                mismatched_mixers += 1

        rev_nodes = list(reversed(nodes))
        from_first = (_sublayer_reach(first_ids, nodes, node_set, g.operands) -
                      first_ids)
        to_first = (_sublayer_reach(first_ids, rev_nodes, node_set, g.users) -
                    first_ids)
        from_kern = (_sublayer_reach(kern_ids, nodes, node_set, g.operands) -
                     kern_ids)
        to_kern = (_sublayer_reach(kern_ids, rev_nodes, node_set, g.users) -
                   kern_ids)
        from_last = (_sublayer_reach(last_ids, nodes, node_set, g.operands) -
                     last_ids)
        to_last = (_sublayer_reach(last_ids, rev_nodes, node_set, g.users) -
                   last_ids)

        for u in nodes:
            if u in first_ids or u in kern_ids or u in last_ids:
                stage_of[u] = 'landmark'
            elif u in from_last:
                stage_of[u] = 'post_last'
            elif u in to_first and u not in from_first:
                stage_of[u] = 'pre_first'
            elif kind == 'mlp' and u in from_first and u in to_last:
                stage_of[u] = 'mlp_mid'
            elif u in from_first and u in to_kern:
                stage_of[u] = 'first_to_kern'
            elif u in from_kern and u in to_last:
                stage_of[u] = 'kern_to_last'
            elif u in from_first and u in to_last:
                stage_of[u] = 'bypass_kern'
            elif u in to_kern:
                stage_of[u] = 'param_to_kern'
            elif u in to_last:
                stage_of[u] = 'param_to_last'
            else:
                stage_of[u] = 'side'

    for uid in g.order:
        if uid in landmark_row:
            continue
        s = sub_of[uid]
        if s in (_POST, _PRE) and g.feats[uid].has_gemm:
            r, _ = tpu_op_match.match_gemm(g.feats[uid].gemm_dims,
                                           'post' if s == _POST else 'pre',
                                           ctx)
            if r:
                landmark_row[uid] = r

    return stage_of, landmark_row, mismatched_mixers, warns


def _collect_special_regions(
    g: _DagGraph,
    sub_of: Mapping[int, int],
    sub_kind: Mapping[int, str],
    landmark_row: Mapping[int, str],
    ctx: DagContext,
) -> _SpecialRegions:
    """Identifies mHC spans and MLA/DSA huge-cache relayout subgraphs."""
    from_mhc_pre: set[int] = set()
    to_mhc_post: set[int] = set()
    to_mhc_pre: set[int] = set()
    if 'mhc_sinkhorn' in ctx.rows:
        mhc_pre_ids = {
            u
            for u, r in landmark_row.items() if r == 'mhc_pre_proj'
        }
        mhc_post_ids = {
            u
            for u, r in landmark_row.items() if r == 'mhc_post_mix'
        }
        if mhc_pre_ids:
            seen_f = set(mhc_pre_ids)
            for uid in g.order:
                if uid not in mhc_pre_ids and uid not in landmark_row and any(
                        p in seen_f for p in g.operands[uid]):
                    seen_f.add(uid)
                    from_mhc_pre.add(uid)
            seen_bp = set(mhc_pre_ids)
            for uid in reversed(g.order):
                if uid not in mhc_pre_ids and uid not in landmark_row and any(
                        v in seen_bp for v in g.users[uid]):
                    seen_bp.add(uid)
                    to_mhc_pre.add(uid)
        if mhc_post_ids:
            seen_b = set(mhc_post_ids)
            for uid in reversed(g.order):
                if uid not in mhc_post_ids and uid not in landmark_row and any(
                        v in seen_b for v in g.users[uid]):
                    seen_b.add(uid)
                    to_mhc_post.add(uid)

    dsa_scatter_ids: set[int] = set()
    dsa_cache_write_layout_ids: set[int] = set()
    dsa_score_layout_ids: set[int] = set()
    mla_kv_layout_ids: set[int] = set()
    if g.has_mla and ('dsa_k_cache_write' in ctx.rows or 'dsa_indexer_score'
                      in ctx.rows or 'mla_kv_write' in ctx.rows):
        dsa_score_seeds: set[int] = set()
        mla_kv_seeds = {
            u
            for u in g.order if g.feats[u].kernel_kind == 'mla_kv_write'
        }
        for uid in g.order:
            s = sub_of[uid]
            if s < 0 or sub_kind[s] != 'global':
                continue
            f = g.feats[uid]
            op_all = _all_op_names(f).lower()
            src_all = _all_sources(f).lower()
            nm_low = f.inst.name.lower()
            if uid not in landmark_row and (
                    f.opcode == 'scatter' or 'scatter' in f.inner_opcodes
                    or 'scatter' in op_all or 'scatter' in nm_low
                    or 'kpool_indexer.py:114' in src_all):
                dsa_scatter_ids.add(uid)
            elif (f.opcode in ('conditional', 'while', 'sort')
                  or 'kpool_indexer' in src_all or 'gather_offload' in nm_low
                  or landmark_row.get(uid) == 'dsa_indexer_score'):
                dsa_score_seeds.add(uid)

        def _walk_huge_cache_layout(seeds: set[int],
                                    exclude: set[int]) -> set[int]:
            found: set[int] = set()
            frontier = set(seeds)
            for _ in range(4):
                nxt: set[int] = set()
                for cur in frontier:
                    for nb in (*g.operands[cur], *g.users[cur]):
                        if (nb in seeds or nb in found or nb in exclude
                                or nb in landmark_row):
                            continue
                        nf = g.feats[nb]
                        if ('gather' in nf.inst.name.lower()
                                or 'gather' in _all_op_names(nf).lower()):
                            continue
                        if (nf.is_int_only and nf.result_numel >= 1_000_000
                                and nf.opcode in (
                                    'reshape',
                                    'copy',
                                    'bitcast',
                                    'bitcast-convert',
                                    'slice',
                                )):
                            found.add(nb)
                            nxt.add(nb)
                frontier = nxt
                if not frontier:
                    break
            return found

        if dsa_scatter_ids:
            dsa_cache_write_layout_ids = _walk_huge_cache_layout(
                dsa_scatter_ids, dsa_score_seeds | mla_kv_seeds)
        if mla_kv_seeds:
            mla_kv_layout_ids = _walk_huge_cache_layout(
                mla_kv_seeds,
                dsa_scatter_ids | dsa_cache_write_layout_ids | dsa_score_seeds,
            )
        if dsa_score_seeds:
            dsa_score_layout_ids = _walk_huge_cache_layout(
                dsa_score_seeds,
                dsa_scatter_ids
                | dsa_cache_write_layout_ids
                | mla_kv_seeds
                | mla_kv_layout_ids,
            )

    return _SpecialRegions(
        from_mhc_pre=from_mhc_pre,
        to_mhc_post=to_mhc_post,
        to_mhc_pre=to_mhc_pre,
        dsa_scatter_ids=dsa_scatter_ids,
        dsa_cache_write_layout_ids=dsa_cache_write_layout_ids,
        dsa_score_layout_ids=dsa_score_layout_ids,
        mla_kv_layout_ids=mla_kv_layout_ids,
    )


def _classify_direct_moe_op(
    f: _InstFeatures,
    st: str,
    *,
    is_moe_sub: bool,
    has_parallel_dense_moe: bool,
    ctx: DagContext,
) -> tuple[str, str] | None:
    """Classifies MoE routing, permute, shared-MLP activation, and combine ops."""
    src_all = _all_sources(f).lower()
    op_all = _all_op_names(f).lower()
    nm_low = f.inst.name.lower()
    if (is_moe_sub and 'shared_act' in ctx.rows and st == 'mlp_mid'
            and (f.has_silu or f.has_logistic
                 or tpu_op_match.head(f.op_name) in ('silu', 'swish', 'gelu'))
            and not ('sigmoid' in op_all and 'router' in op_all)):
        return ('shared_act', 'hlo_fusion' if
                (f.has_silu or f.has_logistic) else 'hlo_dag')
    if (not _is_layernorm_source(f) and not f.has_rsqrt_or_var and
        (f.opcode == 'sort' or 'topk' in op_all or 'topk' in nm_low
         or 'router' in op_all or 'sort' in f.inner_opcodes or
         (has_parallel_dense_moe and
          ('softmax' in op_all or 'exponential' in f.inner_opcodes)
          and 'scatter' not in op_all and 'gather' not in op_all and 'gather'
          not in f.inner_opcodes and 'scatter' not in f.inner_opcodes))):
        return ('moe_router_topk' if 'moe_router_topk' in ctx.rows else
                'ovh_moe_misc', 'hlo_dag')
    if (f.eff_opcode == 'gather' or f.opcode in ('gather', 'scatter')
            or 'gather' in f.inner_opcodes or 'scatter' in f.inner_opcodes
            or 'gather' in nm_low or 'scatter' in nm_low or 'permute' in op_all
            or 'index_select' in op_all):
        return ('moe_permute' if 'moe_permute' in ctx.rows else 'ovh_moe_misc',
                'hlo_dag')
    if ('reduce_sum' in op_all or 'convert_reduce_fusion' in nm_low
            or 'select_reduce_fusion' in nm_low or
        ('add' in f.reduce_ops and not f.has_rsqrt_or_var
         and not _is_layernorm_source(f) and 'layernorm' not in src_all)):
        return ('moe_combine' if 'moe_combine' in ctx.rows else 'ovh_moe_misc',
                'hlo_fusion' if f.opcode == 'fusion' else 'hlo_dag')
    return None


def _classify_direct_ops(
    g: _DagGraph,
    lm: _BackboneLandmarks,
    sub_of: Mapping[int, int],
    sub_kind: Mapping[int, str],
    stage_of: Mapping[int, str],
    landmark_row: Mapping[int, str],
    ar_owner: Mapping[int, tuple[str, int]],
    emb_mask_ids: set[int],
    sp: _SpecialRegions,
    ctx: DagContext,
) -> tuple[dict[int, str], dict[int, str], set[int], set[int], set[int],
           set[int]]:
    """Pass 3A: classifies non-landmark ops from direct HLO/inner-fusion rules."""
    row_of: dict[int, str] = dict(landmark_row)
    src_of: dict[int, str] = {uid: 'hlo_dag' for uid in landmark_row}
    act_quant_ids: set[int] = set()
    norm_var_ids: set[int] = set()
    rope_ids: set[int] = set()
    attn_gate_ids: set[int] = set()

    def _qrow(kind: str) -> str:
        return tpu_op_match.quant_row(kind,
                                      ctx,
                                      has_mla=g.has_mla,
                                      has_swa=g.has_swa)

    for uid in g.order:
        if uid in row_of:
            continue
        f = g.feats[uid]
        s = sub_of[uid]
        kind = sub_kind[s] if s >= 0 else ('post' if s == _POST else 'pre')
        st = stage_of.get(uid, '')
        is_moe_sub = kind == 'mlp' and s >= 0 and (s // 2) in lm.moe_layer_set

        if uid in ar_owner:
            ar_kind, _ = ar_owner[uid]
            row_of[uid] = g.ar_row_map.get(ar_kind,
                                           tpu_op_match.AR_ROW[ar_kind])
            src_of[uid] = 'hlo_dag'
            continue
        if f.eff_opcode in _COLLECTIVE_OPCODES:
            row_of[uid] = 'ovh_impl_coll'
            src_of[uid] = 'hlo_dag'
            continue
        if f.kernel_kind:
            row_of[uid] = tpu_op_match.kernel_row(f.kernel_kind, ctx.rows)
            src_of[uid] = 'hlo_dag'
            continue
        if uid in emb_mask_ids or _is_embed_inst(f, ctx):
            row_of[uid] = 'emb'
            src_of[uid] = 'hlo_dag'
            continue
        if f.opcode in ('parameter', 'constant', 'tuple', 'get-tuple-element'):
            row_of[uid] = 'ovh_runtime'
            src_of[uid] = 'hlo_dag'
            continue

        if uid in sp.dsa_scatter_ids or uid in sp.dsa_cache_write_layout_ids:
            row_of[uid] = ('dsa_k_cache_write' if 'dsa_k_cache_write'
                           in ctx.rows else 'ovh_attn_misc')
            src_of[uid] = 'hlo_fusion' if f.opcode == 'fusion' else 'hlo_dag'
            continue
        if uid in sp.mla_kv_layout_ids:
            row_of[uid] = ('mla_kv_write'
                           if 'mla_kv_write' in ctx.rows else 'ovh_attn_misc')
            src_of[uid] = 'hlo_fusion' if f.opcode == 'fusion' else 'hlo_dag'
            continue
        if uid in sp.dsa_score_layout_ids:
            row_of[uid] = ('dsa_indexer_score' if 'dsa_indexer_score'
                           in ctx.rows else 'ovh_attn_misc')
            src_of[uid] = 'hlo_fusion' if f.opcode == 'fusion' else 'hlo_dag'
            continue

        if 'mhc_sinkhorn' in ctx.rows:
            if uid in sp.from_mhc_pre and uid in sp.to_mhc_post:
                row_of[uid] = 'mhc_sinkhorn'
                src_of[uid] = ('hlo_fusion'
                               if f.opcode == 'fusion' else 'hlo_dag')
                continue
            if (uid in sp.from_mhc_pre and not f.has_rsqrt
                    and not _is_layernorm_source(f) and not f.is_fp8_output
                    and not f.has_fp8_convert and not f.has_abs_max
                    and st == 'pre_first' and not f.is_pure_layout):
                row_of[uid] = 'mhc_sinkhorn'
                src_of[uid] = ('hlo_fusion'
                               if f.opcode == 'fusion' else 'hlo_dag')
                continue
            if uid in sp.to_mhc_pre and (f.has_rsqrt_or_var
                                         or _is_layernorm_source(f)):
                row_of[uid] = 'mhc_pre_proj'
                src_of[uid] = 'hlo_fusion' if f.has_rsqrt_or_var else 'hlo_dag'
                norm_var_ids.add(uid)
                continue

        if g.has_mla and kind == 'global':
            op_all = _all_op_names(f).lower()
            src_all = _all_sources(f).lower()
            nm_low = f.inst.name.lower()
            if (f.opcode in ('conditional', 'while', 'sort')
                    or 'sort' in f.inner_opcodes or 'top_k' in op_all
                    or 'topk' in op_all or 'streamidx' in op_all
                    or 'kpool' in op_all or 'kpool_indexer' in src_all
                    or ((f.eff_opcode == 'gather' or 'gather_offload' in nm_low
                         or 'gather' in f.inner_opcodes) and
                        ('jit(fn)/gather' in op_all
                         or 'gather_offload' in nm_low or f.is_int_only))):
                row_of[uid] = ('dsa_indexer_score' if 'dsa_indexer_score'
                               in ctx.rows else 'ovh_attn_misc')
                src_of[uid] = ('hlo_fusion'
                               if f.opcode == 'fusion' else 'hlo_dag')
                continue

        if (g.has_parallel_dense_moe and kind == 'mlp') or is_moe_sub:
            moe_hit = _classify_direct_moe_op(
                f,
                st,
                is_moe_sub=is_moe_sub,
                has_parallel_dense_moe=g.has_parallel_dense_moe,
                ctx=ctx,
            )
            if moe_hit is not None:
                row_of[uid], src_of[uid] = moe_hit
                continue

        if f.is_pure_layout:
            if 'gdn' in _all_op_names(f).lower():
                row_of[uid] = 'ovh_attn_misc'
            elif 'new_kv' in f.inst.name.lower() and (
                    'swa_kv_write' in ctx.rows or 'attn_kv_write' in ctx.rows):
                row_of[uid] = ('swa_kv_write' if
                               (g.has_swa and kind == 'local'
                                and 'swa_kv_write' in ctx.rows) else
                               'attn_kv_write')
            else:
                row_of[uid] = 'ovh_runtime'
            src_of[uid] = 'hlo_dag'
            continue

        gemm_feed_stage = st in (
            'pre_first',
            'kern_to_last',
            'bypass_kern',
            'mlp_mid',
        ) or kind in ('post', 'head')
        if gemm_feed_stage and (f.is_fp8_output or f.has_fp8_convert
                                or f.has_abs_max or _is_quant_telemetry(f)):
            row_of[uid] = _qrow(kind)
            src_of[uid] = ('hlo_fusion' if
                           (f.is_fp8_output or f.has_fp8_convert
                            or f.has_abs_max) else 'hlo_dag')
            act_quant_ids.add(uid)
            continue

        if (kind == 'global' and st == 'first_to_kern'
                and (f.is_fp8_output or f.has_fp8_convert or f.has_abs_max)):
            if g.has_mla:
                if f.has_abs_max or _is_quant_telemetry(f):
                    row_of[uid] = _qrow(kind)
                    act_quant_ids.add(uid)
                elif (f.has_rsqrt_or_var or _is_layernorm_source(f)
                      or _is_rope_inst(f)):
                    row_of[uid] = 'mla_a_norms'
                    rope_ids.add(uid)
                else:
                    row_of[uid] = ('mla_kv_write' if 'mla_kv_write' in ctx.rows
                                   else 'ovh_attn_misc')
                src_of[uid] = 'hlo_fusion'
                continue
            if (f.has_rsqrt_or_var or _is_layernorm_source(f)
                    or _is_rope_inst(f) or 'concatenate' in f.inner_opcodes
                    or any(p in rope_ids for p in g.operands[uid])):
                row_of[uid] = 'attn_qk_norm_rope'
                rope_ids.add(uid)
            else:
                row_of[uid] = ('attn_kv_write' if 'attn_kv_write' in ctx.rows
                               else 'ovh_attn_misc')
            src_of[uid] = 'hlo_fusion'
            continue

        if _is_rope_inst(f):
            if g.has_mla:
                row_of[uid] = ('mla_a_norms' if 'mla_a_norms' in ctx.rows else
                               'ovh_attn_misc')
            elif g.has_swa and kind == 'local':
                row_of[uid] = 'swa_qk_norm_rope'
            else:
                row_of[uid] = 'attn_qk_norm_rope'
            src_of[uid] = 'hlo_dag'
            rope_ids.add(uid)
            continue

        if ('attn_out_gate' in ctx.rows and kind == 'global'
                and st in ('first_to_kern', 'bypass_kern', 'kern_to_last') and
            (f.has_logistic or tpu_op_match.head(f.op_name) == 'sigmoid')):
            row_of[uid] = 'attn_out_gate'
            src_of[uid] = 'hlo_fusion' if f.has_logistic else 'hlo_dag'
            attn_gate_ids.add(uid)
            if f.has_rsqrt_or_var and any(
                    len(sh) <= 2 and tpu_op_match.numel(sh) < ctx.tokens *
                    ctx.d_model for sh in f.result_shapes):
                norm_var_ids.add(uid)
            continue

        if f.is_pure_data:
            if (kind in ('local', 'global')
                    and st in ('first_to_kern', 'param_to_kern')
                    and f.opcode == 'broadcast'):
                row_of[uid] = 'ovh_attn_misc'
            elif ('gdn' in _all_op_names(f).lower()
                  or (g.has_kda and 'kda' in _all_op_names(f).lower())):
                row_of[uid] = 'ovh_attn_misc'
            else:
                row_of[uid] = 'ovh_runtime'
            src_of[uid] = 'hlo_dag'
            continue

        if f.has_rsqrt_or_var or _is_layernorm_source(f):
            if kind == 'post':
                row_of[uid] = 'final_norm'
            elif (g.has_mla and kind == 'global'
                  and st in ('first_to_kern', 'param_to_kern')):
                row_of[uid] = 'mla_a_norms'
            elif (g.has_swa and kind == 'local'
                  and st in ('first_to_kern', 'param_to_kern')):
                row_of[uid] = 'swa_qk_norm_rope'
            elif kind == 'global' and st in ('first_to_kern', 'param_to_kern'):
                row_of[uid] = 'attn_qk_norm_rope'
            elif g.has_sandwich_norms and kind in g.in_norm_map:
                row_of[uid] = g.in_norm_map[kind]
            elif st == 'pre_first' and kind in g.in_norm_map:
                row_of[uid] = g.in_norm_map[kind]
            elif kind == 'local' and st in ('kern_to_last', 'bypass_kern',
                                            'param_to_kern'):
                row_of[uid] = 'kda_out_norm' if g.has_kda else 'gdn_out_norm'
            elif kind in g.in_norm_map and not st:
                row_of[uid] = g.in_norm_map[kind]
            else:
                row_of[uid] = 'ovh_unmodeled'
                src_of[uid] = 'unmodeled'
                continue
            src_of[uid] = 'hlo_fusion' if f.has_rsqrt_or_var else 'hlo_dag'
            if f.has_rsqrt_or_var and any(
                    len(sh) <= 2 and tpu_op_match.numel(sh) < ctx.tokens *
                    ctx.d_model for sh in f.result_shapes):
                norm_var_ids.add(uid)
            continue

        if (kind == 'mlp' and st == 'mlp_mid' and
            (f.has_silu or f.has_logistic or 'tanh' in f.inner_opcodes
             or tpu_op_match.head(f.op_name) in ('silu', 'swish', 'gelu'))):
            row_of[uid] = 'mlp_act'
            src_of[uid] = ('hlo_fusion' if
                           (f.has_silu or f.has_logistic
                            or 'tanh' in f.inner_opcodes) else 'hlo_dag')
            continue
        if ('attn_out_gate' in ctx.rows and kind == 'global'
                and st in ('bypass_kern', 'kern_to_last')
                and ('multiply' in f.inner_opcodes or f.opcode == 'multiply'
                     or tpu_op_match.head(f.op_name) == 'mul')):
            row_of[uid] = 'attn_out_gate'
            src_of[uid] = ('hlo_fusion'
                           if 'multiply' in f.inner_opcodes else 'hlo_dag')
            attn_gate_ids.add(uid)
            continue
        if (kind == 'local' and st in ('kern_to_last', 'bypass_kern') and
            (f.has_silu or f.has_logistic or 'multiply' in f.inner_opcodes
             or f.opcode == 'multiply')):
            row_of[uid] = 'kda_out_norm' if g.has_kda else 'gdn_out_norm'
            src_of[uid] = 'hlo_fusion'
            continue

        if ('gdn' in _all_op_names(f).lower()
                or (g.has_kda and 'kda' in _all_op_names(f).lower())):
            row_of[uid] = 'ovh_attn_misc'
            src_of[uid] = 'hlo_dag'
            continue

        if s in (_PRE, _SHARED):
            if any(g.feats[v].kernel_kind == 'attn_meta'
                   or row_of.get(v) == 'ovh_attn_misc' for v in g.users[uid]):
                row_of[uid] = 'ovh_attn_misc'
            elif f.is_int_only or (
                    f.inner_opcodes
                    and f.inner_opcodes.issubset(_PURE_DATA_OPCODES
                                                 | _INDEX_MATH_OPCODES)):
                row_of[uid] = 'ovh_runtime'
            else:
                row_of[uid] = 'ovh_unmodeled'
                src_of[uid] = 'unmodeled'
            src_of.setdefault(uid, 'hlo_dag')

    return (
        row_of,
        src_of,
        act_quant_ids,
        norm_var_ids,
        rope_ids,
        attn_gate_ids,
    )


def _refine_neighbor_ops(
    g: _DagGraph,
    lm: _BackboneLandmarks,
    sub_of: Mapping[int, int],
    sub_kind: Mapping[int, str],
    stage_of: Mapping[int, str],
    row_of: dict[int, str],
    src_of: dict[int, str],
    act_quant_ids: set[int],
    norm_var_ids: set[int],
    rope_ids: set[int],
    ctx: DagContext,
) -> None:
    """Pass 3B: resolves remaining ops via neighbor edges and marks unmodeled."""
    qk_norm_rope_ids: set[int] = {
        u
        for u, r in row_of.items()
        if r in ('attn_qk_norm_rope', 'swa_qk_norm_rope', 'mla_a_norms')
    } | rope_ids
    for uid in g.order:
        if uid in row_of:
            continue
        f = g.feats[uid]
        s = sub_of[uid]
        kind = sub_kind[s] if s >= 0 else ('post' if s == _POST else 'pre')
        st = stage_of.get(uid, '')

        if f.has_quant_guard and (any(p in act_quant_ids
                                      for p in g.operands[uid])
                                  or any(v in act_quant_ids
                                         for v in g.users[uid])):
            row_of[uid] = tpu_op_match.quant_row(kind,
                                                 ctx,
                                                 has_mla=g.has_mla,
                                                 has_swa=g.has_swa)
            src_of[uid] = 'hlo_dag'
            act_quant_ids.add(uid)
            continue

        norm_preds = [p for p in g.operands[uid] if p in norm_var_ids]
        if norm_preds and ('multiply' in f.inner_opcodes
                           or f.opcode == 'multiply'
                           or 'add' in f.inner_opcodes or f.opcode == 'add'):
            row_of[uid] = row_of[norm_preds[0]]
            src_of[uid] = 'hlo_dag'
            if row_of[uid] == 'attn_qk_norm_rope':
                qk_norm_rope_ids.add(uid)
            continue

        is_rope_join = (
            'concatenate' in f.inner_opcodes or f.opcode == 'concatenate'
            or ('pad' in f.inner_opcodes and 'maximum' in f.inner_opcodes)
            or tpu_op_match.head(f.op_name) in ('cat', 'concatenate'))
        if ((kind == 'global' or (g.has_swa and kind == 'local'))
                and st == 'first_to_kern'
                and (any(p in rope_ids for p in g.operands[uid]) or
                     (is_rope_join and _reaches_back_through_layout(
                         uid, g.operands, g.feats, qk_norm_rope_ids)))):
            row_of[uid] = ('mla_a_norms' if g.has_mla else (
                'swa_qk_norm_rope' if
                (g.has_swa and kind == 'local') else 'attn_qk_norm_rope'))
            src_of[uid] = 'hlo_dag'
            rope_ids.add(uid)
            qk_norm_rope_ids.add(uid)
            continue

        all_ops = (f.inner_opcodes
                   if f.opcode == 'fusion' else frozenset({f.opcode}))
        if (kind in ('local', 'global')
                and st in ('first_to_kern', 'param_to_kern', 'side')
                and (f.is_int_only or
                     (all_ops and all_ops.issubset(_PURE_DATA_OPCODES
                                                   | _INDEX_MATH_OPCODES)))):
            row_of[uid] = 'ovh_attn_misc'
            src_of[uid] = 'hlo_dag'
            continue

        if kind == 'mlp' and s >= 0 and (s // 2) in lm.moe_layer_set:
            src_all = _all_sources(f).lower()
            if (any(row_of.get(p) == 'moe_combine' for p in g.operands[uid])
                    or any(
                        row_of.get(v) == 'moe_comm_out'
                        for v in g.users[uid])):
                row_of[uid] = ('moe_combine' if 'moe_combine' in ctx.rows else
                               'ovh_moe_misc')
                src_of[uid] = ('hlo_fusion'
                               if f.opcode == 'fusion' else 'hlo_dag')
                continue
            if ('moe_routing' in src_all or 'fused_moe' in src_all or any(
                    row_of.get(p) in ('moe_router_topk', 'moe_permute')
                    for p in g.operands[uid])):
                if (any(row_of.get(v) == 'moe_permute' for v in g.users[uid])
                        or 'fused_moe' in src_all or 'moe_routing' in src_all):
                    row_of[uid] = ('moe_permute' if 'moe_permute' in ctx.rows
                                   else 'ovh_moe_misc')
                else:
                    row_of[uid] = ('moe_router_topk' if 'moe_router_topk'
                                   in ctx.rows else 'ovh_moe_misc')
                src_of[uid] = 'hlo_dag'
                continue

        row_of[uid] = 'ovh_unmodeled'
        src_of[uid] = 'unmodeled'


def _classify_ops(
    g: _DagGraph,
    lm: _BackboneLandmarks,
    sub_of: Mapping[int, int],
    sub_kind: Mapping[int, str],
    stage_of: Mapping[int, str],
    landmark_row: Mapping[int, str],
    ar_owner: Mapping[int, tuple[str, int]],
    emb_mask_ids: set[int],
    sp: _SpecialRegions,
    ctx: DagContext,
) -> tuple[dict[int, str], dict[int, str], set[int], set[int]]:
    """Classifies every non-landmark op from inner HLO ops, DAG edges, and telemetry."""
    (
        row_of,
        src_of,
        act_quant_ids,
        norm_var_ids,
        rope_ids,
        attn_gate_ids,
    ) = _classify_direct_ops(
        g,
        lm,
        sub_of,
        sub_kind,
        stage_of,
        landmark_row,
        ar_owner,
        emb_mask_ids,
        sp,
        ctx,
    )
    _refine_neighbor_ops(
        g,
        lm,
        sub_of,
        sub_kind,
        stage_of,
        row_of,
        src_of,
        act_quant_ids,
        norm_var_ids,
        rope_ids,
        ctx,
    )
    return row_of, src_of, norm_var_ids, attn_gate_ids


def _detect_fused_roles(
    g: _DagGraph,
    lm: _BackboneLandmarks,
    sub_of: Mapping[int, int],
    sub_kind: Mapping[int, str],
    stage_of: Mapping[int, str],
    row_of: Mapping[int, str],
    norm_var_ids: set[int],
    attn_gate_ids: set[int],
    ctx: DagContext,
) -> dict[int, tuple[str, ...]]:
    """Detects secondary roofline roles fused into dominant ops."""
    fused_roles_of: dict[int, tuple[str, ...]] = {}
    mlp_cols_set = {s.k for s in lm.mlp_down_specs}

    for uid in g.order:
        r = row_of[uid]
        f = g.feats[uid]
        s = sub_of[uid]
        kind = sub_kind[s] if s >= 0 else ('post' if s == _POST else 'pre')
        st = stage_of.get(uid, '')
        extra: list[str] = []

        if r == 'mlp_down':
            has_double_act = any(
                len(sh) == 2 and sh[0] == ctx.tokens and sh[1] //
                2 in mlp_cols_set for sh in f.operand_shapes)
            if f.has_silu or has_double_act:
                extra.append('mlp_act')
        elif r == 'shared_down':
            if f.has_silu:
                extra.append('shared_act')
        elif r == 'mlp_act_quant':
            if st == 'mlp_mid' and (f.has_silu or f.has_logistic):
                extra.append('shared_act' if (s >= 0 and (
                    s // 2) in lm.moe_layer_set and 'shared_act' in ctx.rows
                                              ) else 'mlp_act')
            if st == 'pre_first' and (f.has_rsqrt_or_var
                                      or any(p in norm_var_ids
                                             for p in g.operands[uid])):
                extra.append('mlp_in_norm')
        elif r in (
                'mlp_gate_up',
                'attn_qkv_proj',
                'swa_qkv_proj',
                'gdn_in_proj',
                'gdn_in_proj_ba',
                'mla_qkv_a_proj',
                'kda_qkvb_proj',
        ):
            in_norm = g.in_norm_map.get(kind, '')
            if in_norm and (f.has_rsqrt or any(
                    p in norm_var_ids and row_of.get(p) == in_norm
                    for p in g.operands[uid])):
                extra.append(in_norm)
        elif r in ('attn_act_quant', 'swa_act_quant', 'gdn_act_quant',
                   'mla_act_quant'):
            in_norm = g.in_norm_map.get(kind, '')
            if (st == 'pre_first' and in_norm
                    and (f.has_rsqrt_or_var
                         or any(p in norm_var_ids and row_of.get(p) == in_norm
                                for p in g.operands[uid]))):
                extra.append(in_norm)
            if (kind == 'global' and st in ('kern_to_last', 'bypass_kern')
                    and (f.has_logistic or _reaches_back_through_layout(
                        uid, g.operands, g.feats, attn_gate_ids))):
                extra.append('attn_out_gate')
            if (kind == 'local' and st in ('kern_to_last', 'bypass_kern') and
                (f.has_rsqrt_or_var or f.has_silu
                 or any(p in norm_var_ids and row_of.get(p) == 'gdn_out_norm'
                        for p in g.operands[uid]))):
                extra.append('gdn_out_norm')
        elif r == 'attn_out_gate':
            if kind == 'global' and f.has_rsqrt_or_var:
                extra.append('attn_qk_norm_rope')
        elif r == 'attn_qk_norm_rope':
            if f.is_fp8_output or f.has_fp8_convert:
                extra.append('attn_kv_write')
        elif r == 'attn_o_proj':
            o_k = f.gemm_dims[0] if f.gemm_dims else -1
            act_matches = sum(
                1 for sh in f.operand_shapes
                if len(sh) == 2 and sh[0] == ctx.tokens and sh[1] == o_k)
            if (f.has_logistic
                    or act_matches >= 2 or _reaches_back_through_layout(
                        uid, g.operands, g.feats, attn_gate_ids)):
                extra.append('attn_out_gate')
        elif r == 'gdn_out_proj':
            if (f.has_rsqrt or f.has_silu or any(
                    p in norm_var_ids and row_of.get(p) == 'gdn_out_norm'
                    for p in g.operands[uid])):
                extra.append('gdn_out_norm')
        elif r in ('attn_core', 'attn_prefill', 'attn_decode'):
            if 'attn_kv_write' in ctx.rows:
                extra.append('attn_kv_write')
        elif r in ('swa_core', 'swa_prefill', 'swa_decode'):
            if 'swa_kv_write' in ctx.rows:
                extra.append('swa_kv_write')
        elif f.kernel_kind == 'moe_fused_ep':
            for fused_key in ('moe_gate_up', 'moe_permute', 'moe_combine',
                              'moe_comm_in', 'moe_comm_out'):
                if fused_key in ctx.rows:
                    extra.append(fused_key)

        clean_extra = tuple(
            dict.fromkeys(er for er in extra if er != r and er in ctx.rows))
        if clean_extra:
            fused_roles_of[uid] = clean_extra
    return fused_roles_of


def _assemble_module_attribution(
    g: _DagGraph,
    sub_of: Mapping[int, int],
    sub_kind: Mapping[int, str],
    row_of: Mapping[int, str],
    src_of: Mapping[int, str],
    fused_roles_of: Mapping[int, tuple[str, ...]],
    mismatched_mixers: int,
    warns: list[str],
    ctx: DagContext,
) -> ModuleAttribution:
    """Packages per-instruction attributions + nested computation aliases."""
    by_id_attr: dict[int, OpAttribution] = {}
    for uid in g.order:
        f = g.feats[uid]
        r = row_of[uid]
        if r not in ctx.rows and not r.startswith('ovh_'):
            warns.append(
                f'row {r} is not in the roofline; counted as unmodeled')
            r = 'ovh_unmodeled'
            src = 'unmodeled'
        else:
            src = src_of[uid]
        s = sub_of[uid]
        if s >= 0:
            layer = s // 2
            kind = sub_kind[s]
            region = tpu_op_match.REGION[kind]
            ltype = kind.upper() if kind in ('local', 'global') else ''
        elif s == _POST:
            layer, region, ltype = -1, 'head', ''
        else:
            layer, region, ltype = -1, 'pre', ''

        is_coll = f.eff_opcode in _COLLECTIVE_OPCODES
        prod_hint = cons_hint = ''
        inner_ops: tuple[str, ...] = ()
        if r == 'ovh_unmodeled':
            prod_hint, cons_hint = _nearest_hints(uid, g.operands, g.users,
                                                  g.feats, row_of)
            inner_ops = tuple(
                sorted(f.inner_opcodes -
                       _PURE_DATA_OPCODES) if f.opcode == 'fusion' else (
                           f.opcode, ))
        by_id_attr[uid] = OpAttribution(
            row=r,
            region=region,
            layer=layer,
            layer_type=ltype,
            coll_key=ctx.coll_key.get(r, '') if is_coll else '',
            is_coll=is_coll,
            src=src,
            fused_roles=fused_roles_of.get(uid, ()),
            gemm_dims=f.gemm_dims if f.has_gemm else None,
            producer_hint=prod_hint,
            consumer_hint=cons_hint,
            inner_ops=inner_ops,
        )

    by_name: dict[str, OpAttribution] = {
        g.entry_by_id[uid].name: attr
        for uid, attr in by_id_attr.items()
    }
    for nested_name, parent_uid in _index_nested_names(g.insts,
                                                       g.comp_by_id).items():
        by_name.setdefault(nested_name, by_id_attr[parent_uid])

    return ModuleAttribution(
        by_name=by_name,
        mismatched_mixers=mismatched_mixers,
        warnings=tuple(dict.fromkeys(warns)),
    )


def attribute_main_module(
    module: wire_proto.HloModule,
    kinds: Sequence[str],
    ctx: DagContext,
) -> ModuleAttribution | None:
    """Attributes every instruction in the compiled main decoder `HloModule`."""
    g = _build_dag_graph(module, ctx, tokens=ctx.tokens)
    if g is None:
        return None
    lm = _detect_landmarks(g, kinds, ctx)
    if lm is None:
        return None
    emb_ar, mixer_ars, mlp_ars, ar_owner, emb_mask_ids = _attach_collectives(
        g, lm, kinds, ctx)
    sub_of, sub_nodes, sub_kind = _compute_spine_bounds(
        g, lm, kinds, emb_ar, mixer_ars, mlp_ars, emb_mask_ids)
    stage_of, landmark_row, mismatched_mixers, warns = _compute_sublayer_stages(
        g, lm, sub_of, sub_nodes, sub_kind, ar_owner, ctx)
    sp = _collect_special_regions(g, sub_of, sub_kind, landmark_row, ctx)
    row_of, src_of, norm_var_ids, attn_gate_ids = _classify_ops(
        g, lm, sub_of, sub_kind, stage_of, landmark_row, ar_owner,
        emb_mask_ids, sp, ctx)
    fused_roles_of = _detect_fused_roles(g, lm, sub_of, sub_kind, stage_of,
                                         row_of, norm_var_ids, attn_gate_ids,
                                         ctx)
    return _assemble_module_attribution(g, sub_of, sub_kind, row_of, src_of,
                                        fused_roles_of, mismatched_mixers,
                                        warns, ctx)


def attribute_head_module(
    module: wire_proto.HloModule,
    ctx: DagContext,
) -> ModuleAttribution | None:
    """Attributes every instruction in a compiled LM-head `HloModule`."""
    g = _build_dag_graph(module, ctx, tokens=ctx.head_tokens)
    if g is None:
        return None

    row_of: dict[int, str] = {}
    src_of: dict[int, str] = {}
    act_quant_ids: set[int] = set()
    warns: list[str] = []

    for uid in g.order:
        f = g.feats[uid]
        if f.eff_opcode in _COLLECTIVE_OPCODES:
            row_of[uid] = (tpu_op_match.GATHER_ROW if f.eff_opcode
                           in _ALL_GATHER_OPCODES else 'ovh_impl_coll')
            src_of[uid] = 'hlo_dag'
        elif f.has_gemm:
            r, _ = tpu_op_match.match_gemm(f.gemm_dims, 'head', ctx)
            if not r:
                row_of[uid] = 'ovh_unmodeled'
                src_of[uid] = 'unmodeled'
                warns.append(
                    f'LM-head GEMM with weight {f.gemm_dims} matches no roofline GEMM'
                )
            else:
                row_of[uid] = r
                src_of[uid] = 'hlo_dag'
        elif f.is_pure_layout:
            row_of[uid] = 'ovh_runtime'
            src_of[uid] = 'hlo_dag'
        elif (f.is_fp8_output or f.has_fp8_convert or f.has_abs_max
              or _is_quant_telemetry(f)):
            row_of[uid] = tpu_op_match.quant_row('head',
                                                 ctx,
                                                 fallback='ovh_runtime')
            src_of[uid] = ('hlo_fusion' if
                           (f.is_fp8_output or f.has_fp8_convert
                            or f.has_abs_max) else 'hlo_dag')
            act_quant_ids.add(uid)
        elif (f.is_pure_data or f.opcode in (
                'parameter',
                'constant',
                'tuple',
                'get-tuple-element',
                'gather',
        ) or tpu_op_match.head(f.op_name) == 'index_select'
              or (f.opcode == 'fusion' and f.inner_opcodes.issubset(
                  _PURE_DATA_OPCODES | {'gather', 'clamp', 'custom-call'}))):
            row_of[uid] = 'ovh_runtime'
            src_of[uid] = 'hlo_dag'
        elif f.has_rsqrt_or_var or _is_layernorm_source(f):
            row_of[uid] = ('final_norm'
                           if 'final_norm' in ctx.rows else 'ovh_runtime')
            src_of[uid] = 'hlo_fusion' if f.has_rsqrt_or_var else 'hlo_dag'

    for uid in g.order:
        if uid in row_of:
            continue
        f = g.feats[uid]
        if f.has_quant_guard and (any(p in act_quant_ids
                                      for p in g.operands[uid])
                                  or any(v in act_quant_ids
                                         for v in g.users[uid])):
            row_of[uid] = tpu_op_match.quant_row('head',
                                                 ctx,
                                                 fallback='ovh_runtime')
            src_of[uid] = 'hlo_dag'
            act_quant_ids.add(uid)
        else:
            row_of[uid] = 'ovh_unmodeled'
            src_of[uid] = 'unmodeled'

    return _assemble_module_attribution(
        g,
        sub_of={uid: _POST
                for uid in g.order},
        sub_kind={},
        row_of=row_of,
        src_of=src_of,
        fused_roles_of={},
        mismatched_mixers=0,
        warns=warns,
        ctx=ctx,
    )
