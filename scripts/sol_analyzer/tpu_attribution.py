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
"""Maps TPU XProf decode or prefill profiles onto analytical roofline rows.

Uses compiled `HloModule`s from `/host:metadata` (`tpu_hlo_dag`) as the primary
attribution path, sharing kernel/GEMM matching with `tpu_op_match`. Any op not
present in a compiled module (or when a module is absent) falls back to strict
explicit-telemetry classification (`_post_hlo_telemetry_attr`), routing
unrecognized ops to `ovh_unmodeled` with structured warnings.
"""

from __future__ import annotations

import collections
import dataclasses
import os
import re
import statistics
from collections.abc import Mapping, Sequence

import hlo_collectives
import program as program_mod
import tpu_hlo_dag
import tpu_op_match
import wire_proto
import xprof_reader

FAMILY = 'hf_llm'
SUPPORTED_FAMILIES = frozenset({'hf_llm'})
DEVICE = 'TensorCore'

_COLLECTIVE_CATEGORIES = frozenset({
    'all-reduce',
    'all-reduce-start',
    'all-reduce-done',
    'all-gather',
    'all-gather-start',
    'all-gather-done',
    'reduce-scatter',
    'all-to-all',
    'ragged-all-to-all',
    'collective-permute',
    'collective-permute-start',
    'collective-permute-done',
})
_GEMM_CATEGORIES = frozenset({'convolution fusion', 'convolution', 'dot'})
_GEMM_TF_OPS = frozenset({'mm', 'addmm', 'bmm', 'matmul', 'linear', 'einsum'})
_COPY_CATEGORIES = frozenset({
    'copy',
    'copy-start',
    'copy-done',
    'async-start',
    'async-update',
    'async-done',
})
_CAST_TF_OPS = frozenset({
    'to_copy',
    '_to_copy',
    'copy_',
    'clone',
    'contiguous',
    'convert_element_type',
})
_LAYOUT_TF_OPS = _CAST_TF_OPS | frozenset({
    '',
    'reshape',
    'view',
    'transpose',
    'permute',
    'as_strided',
    'expand',
    'squeeze',
    'unsqueeze',
    'slice',
    'select',
    'cat',
    'concatenate',
    'gather',
    'bitcast',
    'traverse_and_compile',
})
_HLO_COPY = re.compile(r'\s+copy\(')


@dataclasses.dataclass(frozen=True)
class StepPrograms:
    """The programs of one decode/prefill step and the step windows per core."""

    main: int
    lm_head: frozenset[int]
    sampler: frozenset[int]
    names: Mapping[int, str]
    windows: tuple[tuple[tuple[int, int], ...], ...]
    warnings: tuple[str, ...] = ()
    embed: frozenset[int] = frozenset()


@dataclasses.dataclass(frozen=True)
class _Attr:
    """Attribution of one executed op."""

    row: str
    label: str
    region: str
    layer: int = -1
    layer_type: str = ''
    coll_key: str = ''
    is_coll: bool = False
    src: str = 'telemetry'
    fused_roles: tuple[str, ...] = ()
    unmodeled_key: str = ''


def _shape_text(text: str) -> str:
    m = re.search(r'=\s*\(?\s*(\w+\[[\d,]*\])', text)
    return m.group(1) if m else ''


def gemm_dims(op: xprof_reader.Op, tokens: int) -> tuple[int, int] | None:
    """`(in, out)` features of a GEMM op from its weight and result shapes."""
    res = [x for x in xprof_reader.result_shape(op.text) if x != 1]
    if len(res) < 2:
        return None
    if len(res) == 2 and tokens in res:
        n = res[1] if res[0] == tokens else res[0]
    else:
        n = res[-1]
    best: tuple[tuple[bool, int], int] | None = None
    for shape in xprof_reader.operand_shapes(op.text):
        s = [x for x in shape if x != 1]
        if len(s) != 2 or n not in s:
            continue
        k = s[0] if s[1] == n else s[1]
        score = (k != tokens, s[0] * s[1])
        if best is None or score > best[0]:
            best = (score, k)
    return (best[1], n) if best else None


def _is_gemm(op: xprof_reader.Op) -> bool:
    if op.category in _GEMM_CATEGORIES:
        return True
    if op.category == 'data formatting' or op.category in _COPY_CATEGORIES:
        return False
    return tpu_op_match.head(op.tf_op) in _GEMM_TF_OPS


def _is_all_reduce_op(op: xprof_reader.Op) -> bool:
    return op.category in ('all-reduce', 'all-reduce-done') or (
        op.category == 'async-done' and
        ('all-reduce' in op.name or 'all_reduce' in op.tf_op))


def _is_layer_all_reduce(op: xprof_reader.Op, tokens: int,
                         d_model: int) -> bool:
    if not _is_all_reduce_op(op):
        return False
    return tpu_op_match.numel(xprof_reader.result_shape(
        op.text)) == tokens * d_model


def _is_runtime_copy(op: xprof_reader.Op) -> bool:
    if op.category in _COPY_CATEGORIES:
        return True
    head = tpu_op_match.head(op.tf_op)
    if head in _CAST_TF_OPS or head.startswith('Arg_'):
        return True
    return op.category == 'data formatting' and (
        head in _LAYOUT_TF_OPS or bool(_HLO_COPY.search(op.text)))


def _is_act_quant(op: xprof_reader.Op) -> bool:
    if (tpu_op_match.QUANT_RE.search(op.tf_op)
            or tpu_op_match.QUANT_RE.search(op.name)):
        return True
    return bool(tpu_op_match.FP8_TYPE_RE.search(_shape_text(op.text)))


def _label(op: xprof_reader.Op, gemm: tuple[int, int] | None = None) -> str:
    if gemm is not None:
        return f'GEMM {gemm[0]}x{gemm[1]}'
    head = tpu_op_match.head(op.tf_op)
    if op.category in _COLLECTIVE_CATEGORIES:
        return f'{op.category} {_shape_text(op.text)}'
    if op.category == 'custom-call':
        if head and head != 'custom-call':
            return head
        m = re.search(r'custom_call_target="([^"]+)"', op.text)
        return f'custom-call {m.group(1) if m else op.name}'
    if _is_runtime_copy(op):
        return f'{op.category}: {head or "-"} {_shape_text(op.text)}'
    src = os.path.basename(op.source)
    return f'{op.category}: {head or op.name}' + (f' @{src}' if src else '')


def _post_hlo_telemetry_attr(
    op: xprof_reader.Op,
    ctx: tpu_op_match.DagContext,
    *,
    default_region: str = 'pre',
) -> _Attr:
    """Attributes an op absent from `HloModule` using explicit telemetry only."""
    if op.category in _COLLECTIVE_CATEGORIES:
        is_gather = (default_region == 'head'
                     and op.category.startswith('all-gather'))
        row = tpu_op_match.GATHER_ROW if is_gather else 'ovh_impl_coll'
        return _Attr(
            row,
            _label(op),
            default_region,
            coll_key=ctx.coll_key.get(row, '') if is_gather else '',
            is_coll=True,
            src='telemetry',
        )
    kk = tpu_op_match.kernel_kind_from_op(op, d_model=ctx.d_model)
    if kk:
        row = tpu_op_match.kernel_row(kk, ctx.rows)
        fused: tuple[str, ...] = ()
        if (row in ('attn_core', 'attn_prefill', 'attn_decode')
                and 'attn_kv_write' in ctx.rows):
            fused = ('attn_kv_write', )
        elif kk == 'moe_fused_ep':
            fused = tuple(k for k in ('moe_gate_up', 'moe_permute',
                                      'moe_combine', 'moe_comm_in',
                                      'moe_comm_out') if k in ctx.rows)
        region = 'ffn' if kk.startswith('moe_') else 'attn'
        return _Attr(row,
                     _label(op),
                     region,
                     src='telemetry',
                     fused_roles=fused)
    if _is_gemm(op):
        toks = ctx.head_tokens if default_region == 'head' else ctx.tokens
        gemm = gemm_dims(op, toks)
        row, _ = tpu_op_match.match_gemm(
            gemm, 'head' if default_region == 'head' else 'unknown', ctx)
        if row:
            region = ('head' if default_region == 'head' else
                      ('ffn' if row.startswith('mlp_') else 'attn'))
            return _Attr(row, _label(op, gemm), region, src='telemetry')
    if _is_runtime_copy(op):
        return _Attr('ovh_runtime',
                     _label(op),
                     default_region,
                     src='telemetry')
    if tpu_op_match.ROPE_SOURCE_RE.search(op.source):
        return _Attr('attn_qk_norm_rope', _label(op), 'attn', src='telemetry')
    if (tpu_op_match.EMBED_SOURCE_RE.search(op.source)
            or tpu_op_match.head(op.tf_op) == 'embedding'):
        return _Attr('emb', _label(op), 'pre', src='telemetry')
    if any(tok in op.tf_op.lower()
           for tok in ('gdn', 'kda', 'deltanet', 'mamba', 'linear_attn')):
        return _Attr('ovh_attn_misc', _label(op), 'attn', src='telemetry')
    if _is_act_quant(op):
        row = (tpu_op_match.quant_row('head', ctx, fallback='ovh_runtime')
               if default_region == 'head' else 'ovh_act_quant')
        return _Attr(row, _label(op), default_region, src='telemetry')
    lab = _label(op)
    return _Attr(
        'ovh_unmodeled',
        lab,
        default_region,
        src='unmodeled',
        unmodeled_key=f'{lab} [post-HLO {op.name}]',
    )


def _attrs_from_dag(
    ops: Sequence[xprof_reader.Op],
    dag: tpu_hlo_dag.ModuleAttribution | None,
    n_layers: int,
    ctx: tpu_op_match.DagContext,
    warns: set[str],
    *,
    is_head: bool = False,
) -> list[_Attr]:
    """Maps executed ops onto compiled `HloModule` DAG attributions."""
    default_region = 'head' if is_head else 'pre'
    if dag is None:
        return [
            _post_hlo_telemetry_attr(op, ctx, default_region=default_region)
            for op in ops
        ]
    warns.update(dag.warnings)
    if not is_head and dag.mismatched_mixers:
        warns.add(
            f'{dag.mismatched_mixers} of {n_layers} token mixers run a kernel'
            ' that does not match their layer kind')
    out: list[_Attr] = []
    for op in ops:
        hit = dag.by_name.get(op.name)
        if hit is None:
            out.append(
                _post_hlo_telemetry_attr(op,
                                         ctx,
                                         default_region=default_region))
            continue
        lab = _label(op, hit.gemm_dims)
        ukey = ''
        if hit.row == 'ovh_unmodeled':
            inner = f' ops={",".join(hit.inner_ops[:5])}' if hit.inner_ops else ''
            ukey = f'{lab} [{hit.producer_hint} -> {hit.consumer_hint}]{inner}'
        out.append(
            _Attr(
                row=hit.row,
                label=lab,
                region='head' if is_head else hit.region,
                layer=-1 if is_head else hit.layer,
                layer_type='' if is_head else hit.layer_type,
                coll_key=hit.coll_key,
                is_coll=hit.is_coll,
                src=hit.src,
                fused_roles=hit.fused_roles,
                unmodeled_key=ukey,
            ))
    return out


def _sampler_attrs(ops: Sequence[xprof_reader.Op]) -> list[_Attr]:
    return [
        _Attr(
            'ovh_runtime' if _is_runtime_copy(op) else 'sample_argmax',
            _label(op),
            'head',
            src='telemetry',
        ) for op in ops
    ]


def _embed_attrs(
    ops: Sequence[xprof_reader.Op],
    ctx: tpu_op_match.DagContext,
) -> list[_Attr]:
    out: list[_Attr] = []
    for op in ops:
        if op.category in _COLLECTIVE_CATEGORIES:
            is_ar = _is_layer_all_reduce(op, ctx.tokens, ctx.d_model)
            row = 'emb_comm' if is_ar else 'ovh_impl_coll'
            out.append(
                _Attr(
                    row=row,
                    label=_label(op),
                    region='pre',
                    coll_key=ctx.coll_key.get(row, ''),
                    is_coll=True,
                    src='telemetry',
                ))
        elif (tpu_op_match.EMBED_SOURCE_RE.search(op.source)
              or tpu_op_match.head(op.tf_op) == 'embedding'):
            out.append(_Attr('emb', _label(op), 'pre', src='telemetry'))
        else:
            out.append(_Attr('ovh_runtime', _label(op), 'pre',
                             src='telemetry'))
    return out


def _aux_attrs(ops: Sequence[xprof_reader.Op], name: str) -> list[_Attr]:
    row = 'ovh_attn_misc' if 'attention_metadata' in name else 'ovh_runtime'
    short = re.sub(r'\(\d+\)$', '', name).removeprefix('tt_jit_')
    return [
        _Attr(row, f'{short}: {_label(op)}', 'head', src='telemetry')
        for op in ops
    ]


def _window_attrs(
    ops: Sequence[xprof_reader.Op],
    steps: StepPrograms,
    n_layers: int,
    ctx: tpu_op_match.DagContext,
    warns: set[str],
    main_dag: tpu_hlo_dag.ModuleAttribution | None = None,
    head_dags: Mapping[int, tpu_hlo_dag.ModuleAttribution] | None = None,
) -> list[_Attr]:
    by_pid: dict[int, list[int]] = collections.defaultdict(list)
    for i, op in enumerate(ops):
        by_pid[op.program_id].append(i)
    attrs: list[_Attr | None] = [None] * len(ops)
    for pid, idx in by_pid.items():
        sub = [ops[i] for i in idx]
        if pid == steps.main:
            got = _attrs_from_dag(sub, main_dag, n_layers, ctx, warns)
        elif pid in steps.embed:
            got = _embed_attrs(sub, ctx)
        elif pid in steps.lm_head:
            hdag = head_dags.get(pid) if head_dags else None
            got = _attrs_from_dag(sub,
                                  hdag,
                                  n_layers,
                                  ctx,
                                  warns,
                                  is_head=True)
        elif pid in steps.sampler:
            got = _sampler_attrs(sub)
        else:
            got = _aux_attrs(sub, steps.names.get(pid, str(pid)))
        for i, a in zip(idx, got):
            attrs[i] = a
    return [a for a in attrs if a is not None]


def _program_runs(
    trace: xprof_reader.CoreTrace,
) -> list[tuple[int, xprof_reader.ProgramRun]]:
    out = []
    for run in trace.runs:
        pid = run.program_id
        if pid < 0:
            ops = trace.ops_in(run.start_ps, run.end_ps)
            counts = collections.Counter(op.program_id for op in ops)
            pid = counts.most_common(1)[0][0] if counts else -1
        out.append((pid, run))
    return out


def _is_all_gather_op(op: xprof_reader.Op) -> bool:
    return op.category in ('all-gather', 'all-gather-done') or (
        op.category == 'async-done' and
        ('all-gather' in op.name or 'all_gather' in op.tf_op))


def _is_reduce_scatter_op(op: xprof_reader.Op) -> bool:
    return op.category in ('reduce-scatter', 'reduce-scatter-done') or (
        op.category == 'async-done' and
        ('reduce-scatter' in op.name or 'reduce_scatter' in op.tf_op))


def _trailing_matches_d_model(res: Sequence[int], d_model: int) -> bool:
    """True if a proper trailing suffix of `res` has product == `d_model`.

    Matches both flat `[..., d_model]` and TPU-tiled `[..., d_model // 128, 128]`
    hidden layouts while rejecting router/metadata collectives such as
    `[ep_dp * T, n_experts]` or `[ep_dp, 1, meta]`.
    """
    if len(res) < 2 or d_model <= 0:
        return False
    prod = 1
    for dim in reversed(res[1:]):
        if dim <= 0:
            return False
        prod *= dim
        if prod == d_model:
            return True
        if prod > d_model:
            return False
    return False


def _out_proj_ks(ctx: tpu_op_match.DagContext) -> frozenset[int]:
    """Contracting dims `K` of layer output-proj GEMMs (`N == d_model`)."""
    return frozenset(g.k for g in ctx.gemms
                     if g.n == ctx.d_model and g.row != 'unembed')


def _out_proj_gemm_tokens(
    op: xprof_reader.Op,
    d_model: int,
    out_proj_ks: frozenset[int],
) -> int | None:
    """Returns token dim `T` if `op` is a `[T, d_model]` layer output-proj GEMM."""
    if not _is_gemm(op) or not out_proj_ks or d_model <= 0:
        return None
    res = [x for x in xprof_reader.result_shape(op.text) if x != 1]
    if len(res) != 2 or res[1] != d_model:
        return None
    tok = res[0]
    if tok <= 0:
        return None
    for shape in xprof_reader.operand_shapes(op.text):
        s = [x for x in shape if x != 1]
        if len(s) != 2 or d_model not in s:
            continue
        k = s[0] if s[1] == d_model else s[1]
        if k in out_proj_ks:
            return tok
    return None


def _pick_tp1_tokens(
    by_tok: Mapping[int, Mapping[int, int]],
    min_ops: int,
    want_tokens: int,
    n_runs: Mapping[int, int],
) -> int | None:
    """Selects compiled per-replica token count from a TP=1 `(tok -> pid -> count)` map."""

    def _best(tok: int) -> tuple[int, int] | None:
        counts = by_tok.get(tok)
        if not counts:
            return None
        qual = [(n_runs[pid], cnt) for pid, cnt in counts.items()
                if cnt >= min_ops]
        return max(qual) if qual else None

    if _best(want_tokens) is not None:
        return want_tokens
    matched = [(score, tok) for tok in by_tok
               if (score := _best(tok)) is not None]
    return max(matched)[1] if matched else None


def infer_compiled_tokens(
    traces: Sequence[xprof_reader.CoreTrace],
    env: Mapping[str, float],
    program: program_mod.PhaseProgram,
) -> int | None:
    """Infers the compiled per-replica token count from trace op shapes."""
    ctx = tpu_op_match.make_context(env, program)
    if ctx.d_model <= 0:
        return None
    n_layers = len(program.layer_kinds)
    want_ar = (1 if ctx.vocab_tp > 1 else 0) + (2 * n_layers
                                                if ctx.attn_tp > 1 else 0)
    runs = [_program_runs(t) for t in traces]
    sample: dict[int, list[xprof_reader.Op]] = {}
    n_runs: collections.Counter[int] = collections.Counter()
    for trace, pruns in zip(traces, runs):
        for pid, run in pruns:
            n_runs[pid] += 1
            if pid not in sample:
                sample[pid] = trace.ops_in(run.start_ps, run.end_ps)
    if not sample:
        return None

    if want_ar <= 0:
        n_moe = int(round(env.get('n_moe_layers', 0.0)))
        ep_dp = int(round(env.get('hf_ep_dp', 0.0)))
        if ep_dp <= 1:
            ep_dp = int(round(env.get('ep', 1.0)))
        out_proj_ks = _out_proj_ks(ctx)
        ep_ag_by_tok: dict[int, dict[int, int]] = {}
        ep_rs_by_tok: dict[int, dict[int, int]] = {}
        fused_by_tok: dict[int, dict[int, int]] = {}
        gemm_by_tok: dict[int, dict[int, int]] = {}
        for pid, ops in sample.items():
            for op in ops:
                if n_moe > 0 and ep_dp > 1:
                    if _is_all_gather_op(op):
                        res = xprof_reader.result_shape(op.text)
                        num = tpu_op_match.numel(res)
                        denom = ep_dp * ctx.d_model
                        if (_trailing_matches_d_model(res, ctx.d_model)
                                and num > 0 and num % denom == 0):
                            tok = num // denom
                            pc = ep_ag_by_tok.setdefault(tok, {})
                            pc[pid] = pc.get(pid, 0) + 1
                    elif _is_reduce_scatter_op(op):
                        res = xprof_reader.result_shape(op.text)
                        num = tpu_op_match.numel(res)
                        if _trailing_matches_d_model(res,
                                                     ctx.d_model) and num > 0:
                            tok = num // ctx.d_model
                            pc = ep_rs_by_tok.setdefault(tok, {})
                            pc[pid] = pc.get(pid, 0) + 1
                if n_moe > 0 and tpu_op_match.kernel_kind_from_op(
                        op, d_model=ctx.d_model) == 'moe_fused_ep':
                    res = xprof_reader.result_shape(op.text)
                    num = tpu_op_match.numel(res)
                    if len(res) == 2 and res[-1] == ctx.d_model and num > 0:
                        tok = num // ctx.d_model
                        pc = fused_by_tok.setdefault(tok, {})
                        pc[pid] = pc.get(pid, 0) + 1
                gtok = _out_proj_gemm_tokens(op, ctx.d_model, out_proj_ks)
                if gtok is not None:
                    pc = gemm_by_tok.setdefault(gtok, {})
                    pc[pid] = pc.get(pid, 0) + 1

        moe_min = n_moe if n_moe <= 4 else max(1, (n_moe * 4) // 5)
        layer_min = n_layers if n_layers <= 4 else max(1, (n_layers * 4) // 5)
        for table, thresh in (
            (ep_ag_by_tok, moe_min),
            (ep_rs_by_tok, moe_min),
            (fused_by_tok, moe_min),
            (gemm_by_tok, layer_min),
        ):
            if thresh <= 0 or not table:
                continue
            picked = _pick_tp1_tokens(table, thresh, ctx.tokens, n_runs)
            if picked is not None:
                return picked
        return None

    by_tok: dict[int, dict[int, int]] = {}
    for pid, ops in sample.items():
        for op in ops:
            if not _is_all_reduce_op(op):
                continue
            num = tpu_op_match.numel(xprof_reader.result_shape(op.text))
            if num > 0 and num % ctx.d_model == 0:
                tok = num // ctx.d_model
                pid_counts = by_tok.setdefault(tok, {})
                pid_counts[pid] = pid_counts.get(pid, 0) + 1

    def _best_main_runs(tok: int) -> int | None:
        counts = by_tok.get(tok)
        if not counts:
            return None
        exact = [pid for pid, c in counts.items() if c == want_ar]
        if exact:
            return max(n_runs[pid] for pid in exact)
        if (ctx.vocab_tp > 1 and want_ar > 1
                and any(c == want_ar - 1 for c in counts.values())
                and any(c == 1 for c in counts.values())):
            exact_no_emb = [
                pid for pid, c in counts.items() if c == want_ar - 1
            ]
            return max(n_runs[pid] for pid in exact_no_emb)
        return None

    if _best_main_runs(ctx.tokens) is not None:
        return ctx.tokens
    matched = [(best_r, tok) for tok in by_tok
               if (best_r := _best_main_runs(tok)) is not None]
    return max(matched)[1] if matched else None


def find_step_programs(
    traces: Sequence[xprof_reader.CoreTrace],
    env: Mapping[str, float],
    program: program_mod.PhaseProgram,
) -> StepPrograms:
    """Identifies the programs of a decode/prefill step and step windows."""
    ctx = tpu_op_match.make_context(env, program)
    n_layers = len(program.layer_kinds)
    want_ar = (1 if ctx.vocab_tp > 1 else 0) + (2 * n_layers
                                                if ctx.attn_tp > 1 else 0)
    runs = [_program_runs(t) for t in traces]
    sample: dict[int, list[xprof_reader.Op]] = {}
    names: dict[int, str] = {}
    n_runs: collections.Counter[int] = collections.Counter()
    for trace, pruns in zip(traces, runs):
        for pid, run in pruns:
            n_runs[pid] += 1
            if pid not in sample:
                sample[pid] = trace.ops_in(run.start_ps, run.end_ps)
                names[pid] = run.name
    if not n_runs:
        raise ValueError('no program runs on any TensorCore')
    warns: list[str] = []
    ar = {
        pid:
        sum(_is_layer_all_reduce(op, ctx.tokens, ctx.d_model) for op in ops)
        for pid, ops in sample.items()
    }
    split_embed_ar = False
    if want_ar > 0:
        exact = [pid for pid in ar if ar[pid] == want_ar]
        if exact:
            main = max(exact, key=lambda p: n_runs[p])
        elif (ctx.vocab_tp > 1 and want_ar > 1
              and any(ar[pid] == want_ar - 1 for pid in ar)
              and any(ar[pid] == 1 for pid in ar)):
            exact_no_emb = [pid for pid in ar if ar[pid] == want_ar - 1]
            main = max(exact_no_emb, key=lambda p: n_runs[p])
            split_embed_ar = True
        else:
            main = max(ar, key=lambda p: (ar[p], n_runs[p]))
            warns.append(
                f'no program has {want_ar} all-reduces of [{ctx.tokens},'
                f' {ctx.d_model}]; main program = {names[main]} ({ar[main]} of them)'
            )
    else:
        has_parallel_dense_moe = ('ffn_out_comm' in ctx.rows
                                  and 'moe_gate_up' in ctx.rows)

        def _is_ffn_exit_op(op: xprof_reader.Op) -> bool:
            if (_is_gemm(op) and tpu_op_match.match_gemm(
                    gemm_dims(op, ctx.tokens), 'mlp', ctx)[0] == 'mlp_down'):
                return True
            if not has_parallel_dense_moe:
                kk = tpu_op_match.kernel_kind_from_op(op, d_model=ctx.d_model)
                if kk in ('moe_down', 'moe_fused_ep'):
                    return True
            return False

        downs = {
            pid: sum(_is_ffn_exit_op(op) for op in ops)
            for pid, ops in sample.items()
        }
        n_moe = int(round(env.get('n_moe_layers', 0.0)))
        moe_min = (n_moe if n_moe <= 4 else max(
            1, n_moe - max(2, n_moe // 20))) if n_moe > 0 else 0
        exact = [pid for pid in downs if downs[pid] == n_layers]
        if exact:
            main = max(exact, key=lambda p: n_runs[p])
        elif not has_parallel_dense_moe and moe_min > 0 and any(
                downs[pid] >= moe_min for pid in downs):
            moe_cands = [pid for pid in downs if downs[pid] >= moe_min]
            main = max(moe_cands, key=lambda p: (downs[p], n_runs[p]))
        else:
            max_down = max(downs.values(), default=0)
            if max_down > 0:
                main = max(downs, key=lambda p: (downs[p], n_runs[p]))
                detail = f'{downs[main]} of them'
            else:
                out_proj_ks = _out_proj_ks(ctx)
                out_projs = {
                    pid:
                    sum(
                        _out_proj_gemm_tokens(op, ctx.d_model, out_proj_ks) ==
                        ctx.tokens for op in ops)
                    for pid, ops in sample.items()
                }
                if max(out_projs.values(), default=0) > 0:
                    main = max(out_projs,
                               key=lambda p: (out_projs[p], n_runs[p]))
                    detail = f'{out_projs[main]} output-proj GEMMs'
                else:
                    main = max(downs, key=lambda p: (downs[p], n_runs[p]))
                    detail = f'{downs[main]} of them'
            warns.append(
                f'no TP=1 program has {n_layers} mlp_down/moe_down ops at'
                f' tokens={ctx.tokens}; main program = {names[main]}'
                f' ({detail})')

    main_durs = [
        r.end_ps - r.start_ps for pruns in runs for pid, r in pruns
        if pid == main
    ]
    outlier_thresh = float('inf')
    if len(main_durs) >= 3:
        ref_dur = statistics.median(main_durs)
        outlier_thresh = 3.0 * ref_dur
    elif len(main_durs) == 2 and max(main_durs) > 5.0 * min(main_durs):
        ref_dur = min(main_durs)
        outlier_thresh = 3.0 * ref_dur
    else:
        ref_dur = statistics.median(main_durs)
    n_outliers = sum(1 for d in main_durs if d > outlier_thresh)
    if n_outliers:
        warns.append(
            f'{n_outliers} outlier main-program run(s) excluded'
            f' (>3x steady-state {ref_dur / 1e9:.1f} ms; warmup/barrier stall)'
        )
    main_dur = ref_dur

    inside: set[int] = set()
    for pruns in runs:
        starts = [run.start_ps for pid, run in pruns if pid == main]
        for pid, run in pruns:
            if pid != main and starts and starts[0] <= run.start_ps < starts[
                    -1]:
                inside.add(pid)
    cand_pids = inside if inside else {pid for pid in sample if pid != main}
    lm_head, sampler, embed = set(), set(), set()
    for pid in cand_pids:
        ops = sample[pid]
        if any(
                _is_gemm(op)
                and tpu_op_match.match_gemm(gemm_dims(op, ctx.head_tokens),
                                            'head', ctx)[0] == 'unembed'
                for op in ops):
            lm_head.add(pid)
        elif (re.search(r'sampl|argmax', names[pid], re.IGNORECASE)
              or any(tpu_op_match.head(op.tf_op) == 'argmax' for op in ops)):
            sampler.add(pid)
        elif split_embed_ar and ar.get(pid, 0) == 1:
            embed.add(pid)
    if split_embed_ar and not embed:
        for pid in sample:
            if (pid != main and pid not in lm_head and pid not in sampler
                    and ar.get(pid, 0) == 1):
                embed.add(pid)
    if not lm_head:
        for pid in sample:
            if pid == main or pid in sampler or pid in embed:
                continue
            if any(
                    _is_gemm(op)
                    and tpu_op_match.match_gemm(gemm_dims(op, ctx.head_tokens),
                                                'head', ctx)[0] == 'unembed'
                    for op in sample[pid]):
                lm_head.add(pid)
    if not lm_head:
        warns.append(
            'no LM-head program (vocab-parallel unembedding GEMM) found')

    windows: list[tuple[tuple[int, int], ...]] = []
    skipped = 0
    for pruns in runs:
        mains = [
            run for pid, run in pruns
            if pid == main and (run.end_ps - run.start_ps) <= outlier_thresh
        ]
        wins = []
        for a, b in zip(mains, mains[1:]):
            foreign = [
                run for pid, run in pruns
                if a.start_ps <= run.start_ps < b.start_ps and pid not in (
                    main, *lm_head, *sampler,
                    *embed) and run.end_ps - run.start_ps > 0.25 * main_dur
            ]
            if foreign:
                skipped += 1
                continue
            wins.append((a.start_ps, b.start_ps))
        windows.append(tuple(wins))
    if skipped:
        warns.append(
            f'{skipped} step windows skipped: another large program ran inside'
        )
    if not any(windows):
        fallback_windows: list[tuple[tuple[int, int], ...]] = []
        tail_pad_ps = int(max(50e9, 0.5 * main_dur))
        for pruns in runs:
            mains = [
                run for pid, run in pruns
                if pid == main and (run.end_ps -
                                    run.start_ps) <= outlier_thresh
            ]
            wins = []
            for a in mains:
                w0, w1 = a.start_ps, a.end_ps
                for pid, run in pruns:
                    if (pid in embed and a.start_ps - tail_pad_ps <=
                            run.start_ps < a.start_ps):
                        w0 = min(w0, run.start_ps)
                    if (pid in (*lm_head, *sampler) and a.end_ps <=
                            run.start_ps <= a.end_ps + tail_pad_ps):
                        w1 = max(w1, run.end_ps)
                wins.append((w0, w1))
            fallback_windows.append(tuple(wins))
        if any(fallback_windows):
            windows = fallback_windows
            warns.append(
                'using single-run step window (only 1 clean main-program'
                ' execution in trace)')
        else:
            warns.append(
                'no complete step (two runs of the main program) on any'
                ' TensorCore')
    return StepPrograms(
        main,
        frozenset(lm_head),
        frozenset(sampler),
        names,
        tuple(windows),
        tuple(warns),
        frozenset(embed),
    )


def compiled_collectives(
    modules: Mapping[int, wire_proto.HloModule],
    steps: StepPrograms,
) -> tuple[list[dict[str, object]], list[int]]:
    """Compiled collectives of one step in schedule order, for `hlo_collectives.check`."""
    rows: list[dict[str, object]] = []
    missing: list[int] = []
    for pid in (*sorted(steps.embed), steps.main, *sorted(steps.lm_head)):
        module = modules.get(pid)
        if module is None:
            missing.append(pid)
            continue
        rows += [
            dict(c.__dict__)
            for c in hlo_collectives.scheduled_collectives(module)
        ]
    return rows, missing


def _fusion_warnings(
    rows: Mapping[str, xprof_reader.RowMeasure],
    used_hlo_dag: bool,
) -> list[str]:
    notes: list[str] = []
    via = 'HLO fusion' if used_hlo_dag else 'telemetry'
    for row_key, rm in sorted(rows.items()):
        if not rm.fused_into:
            continue
        hosts = [
            h for h, _ in sorted(rm.fused_into.items(), key=lambda kv: -kv[1])
        ]
        if row_key == 'mlp_act':
            if 'mlp_down' in hosts:
                notes.append(
                    'mlp_act: SiLU(gate) x up runs inside the down GEMM'
                    f' (fused; counted in mlp_down; {via})')
            elif 'mlp_act_quant' in hosts:
                notes.append(
                    'mlp_act: SiLU(gate) x up runs inside the dynamic FP8'
                    f' activation quant fusion (counted in mlp_act_quant; {via})'
                )
            else:
                notes.append(
                    f'mlp_act: fused inside {", ".join(hosts)} ({via})')
        elif row_key == 'attn_kv_write':
            if rm.ms == 0.0:
                notes.append(
                    'attn_kv_write: no separate KV-cache write op; the ragged'
                    f' paged attention kernel writes new K/V (counted in {hosts[0]})'
                )
            else:
                notes.append(
                    'attn_kv_write: FP8 KV-cache cast runs separately; paged'
                    f' cache write runs inside {", ".join(hosts)} ({via})')
        else:
            qualifier = 'partially fused' if rm.ms > 0.0 else 'fused'
            notes.append(
                f'{row_key}: {qualifier} into {", ".join(hosts)} ({via})')
    return notes


def analyze(
    traces: Sequence[xprof_reader.CoreTrace],
    program: program_mod.PhaseProgram,
    env: Mapping[str, float],
    steps: StepPrograms | None = None,
    modules: Mapping[int, wire_proto.HloModule] | None = None,
    keep_kernels: bool = False,
) -> xprof_reader.XprofResult:
    """Attributes every op of every decode or prefill step; averages per step."""
    if program.family not in SUPPORTED_FAMILIES:
        raise ValueError(
            f'TPU attribution supports {sorted(SUPPORTED_FAMILIES)}, not'
            f' {program.family!r}')
    steps = steps or find_step_programs(traces, env, program)
    ctx = tpu_op_match.make_context(env, program)
    kinds = program.layer_kinds

    main_dag: tpu_hlo_dag.ModuleAttribution | None = None
    head_dags: dict[int, tpu_hlo_dag.ModuleAttribution] = {}
    dag_warns: list[str] = []
    if modules:
        main_mod = modules.get(steps.main)
        if main_mod is not None:
            main_dag = tpu_hlo_dag.attribute_main_module(main_mod, kinds, ctx)
            if main_dag is None:
                dag_warns.append(
                    'HLO DAG backbone did not match expected layer GEMMs for'
                    ' main program; using explicit telemetry only')
        for pid in sorted(steps.lm_head):
            hmod = modules.get(pid)
            if hmod is not None:
                hdag = tpu_hlo_dag.attribute_head_module(hmod, ctx)
                if hdag is not None:
                    head_dags[pid] = hdag
    else:
        dag_warns.append(
            'no HloModule metadata supplied; using explicit telemetry only')

    samples: list[tuple[tuple[int, int], list[xprof_reader.Kernel]]] = []
    warn_count: collections.Counter[str] = collections.Counter()
    unmodeled_ms: dict[str, float] = collections.defaultdict(float)
    unmodeled_cnt: dict[str, int] = collections.defaultdict(int)
    span = busy = raw = 0
    window_idles_ms: list[float] = []
    cores = 0
    for trace, windows in zip(traces, steps.windows):
        cores += bool(windows)
        for w0_ps, w1_ps in windows:
            w0, w1 = w0_ps // 1000, w1_ps // 1000
            ops = trace.ops_in(w0_ps, w1_ps)
            warns: set[str] = set()
            attrs = _window_attrs(
                ops,
                steps,
                len(kinds),
                ctx,
                warns,
                main_dag=main_dag,
                head_dags=head_dags,
            )
            ks = [
                xprof_reader.Kernel(
                    start_ns=max(op.start_ps // 1000, w0),
                    end_ns=min(op.end_ps // 1000, w1),
                    name=a.label,
                    hlo_op=op.name,
                    op=op.tf_op,
                    resolved=a.src in ('hlo_dag', 'hlo_fusion', 'telemetry'),
                    region=a.region,
                    layer=a.layer,
                    layer_type=a.layer_type,
                    coll=op.name if a.is_coll else '',
                    row=a.row,
                    coll_key=a.coll_key,
                    label=a.label,
                    src=a.src,
                    fused_roles=a.fused_roles,
                ) for op, a in zip(ops, attrs)
            ]
            w_busy = xprof_reader.exclusive_times(ks)
            for k, a in zip(ks, attrs):
                if a.unmodeled_key:
                    unmodeled_ms[a.unmodeled_key] += k.excl_ns / 1e6
                    unmodeled_cnt[a.unmodeled_key] += 1
            busy += w_busy
            raw += sum(max(k.dur_ns, 0) for k in ks)
            w_span = w1 - w0
            span += w_span
            window_idles_ms.append(max(w_span - w_busy, 0) / 1e6)
            samples.append(((w0, w1), ks))
            warn_count.update(dict.fromkeys(warns, 1))
    n = len(samples)
    if not n:
        raise ValueError(f'no complete {program.phase} step in the profile')

    rows: dict[str, xprof_reader.RowMeasure] = {}
    colls: dict[str, xprof_reader.RowMeasure] = {}
    n_passes = len(kinds)
    pass_ms = [{
        'pass_idx': p,
        'ms': 0.0,
        'attn_ms': 0.0,
        'ffn_ms': 0.0,
        'comm_ms': 0.0,
    } for p in range(n_passes)]
    for _, ks in samples:
        seen_fused_layers: set[tuple[str, int]] = set()
        for k in ks:
            ms = k.excl_ns / 1e6 / n
            m = rows.setdefault(k.row, xprof_reader.RowMeasure(k.row))
            m.ms += ms
            m.kernels += 1 / n
            m.by_label[k.label] += ms
            m.by_src[k.src] += ms
            for fr in k.fused_roles:
                m.fused_roles[fr] += ms
                fm = rows.setdefault(fr, xprof_reader.RowMeasure(fr))
                fm.fused_into[k.row] += ms
                if k.layer < 0 or (fr, k.layer) not in seen_fused_layers:
                    if k.layer >= 0:
                        seen_fused_layers.add((fr, k.layer))
                    fm.fused_kernels += 1 / n
            if k.coll_key:
                c = colls.setdefault(k.coll_key,
                                     xprof_reader.RowMeasure(k.coll_key))
                c.ms += ms
                c.kernels += 1 / n
                c.calls += 1 / n
            if 0 <= k.layer < n_passes:
                pe = pass_ms[k.layer]
                pe['ms'] += ms
                pe['ffn_ms' if k.region == 'ffn' else 'attn_ms'] += ms
                if k.coll:
                    pe['comm_ms'] += ms

    unit = 'steps' if cores == 1 else f'step-{DEVICE}s'
    warnings = (list(steps.warnings) + dag_warns +
                [f'{w} ({c}/{n} {unit})' for w, c in warn_count.items()])
    devices = env.get('gpus', 0.0)
    if 0 < len(traces) < devices:
        names = ', '.join(t.device.removeprefix('/device:') for t in traces)
        warnings.append(
            f'profile has {len(traces)} of the {devices:.0f} {DEVICE}s'
            f' ({names}); the others are assumed to run the same program')
    if len(window_idles_ms) >= 3:
        med_idle = statistics.median(window_idles_ms)
        max_idle = max(window_idles_ms)
        thresh = max(5.0, 5.0 * med_idle)
        if max_idle > thresh:
            n_high = sum(1 for g in window_idles_ms if g > thresh)
            warnings.append(
                f'{n_high} of {n} step windows have a large idle gap (up to'
                f' {max_idle:.1f} ms vs median {med_idle:.2f} ms), inflating'
                ' mean idle time (excluded from measured model step)')
    warnings.extend(_fusion_warnings(rows, used_hlo_dag=main_dag is not None))
    for ukey, tot_ms in sorted(unmodeled_ms.items(),
                               key=lambda kv: -kv[1])[:8]:
        warnings.append(f'unmodeled op: {ukey} ({tot_ms / n:.4f} ms/step,'
                        f' {unmodeled_cnt[ukey] / n:.1f} calls/step)')
    return xprof_reader.XprofResult(
        n_steps=n // max(cores, 1),
        rows=rows,
        collectives=colls,
        span_ms=span / 1e6 / n,
        busy_ms=busy / 1e6 / n,
        sum_ms=raw / 1e6 / n,
        warnings=warnings,
        overlap=xprof_reader.measure_overlap([ks for _, ks in samples]),
        kernels=[ks for _, ks in samples] if keep_kernels else None,
        n_devices=cores,
        pass_ms=pass_ms,
        device=DEVICE,
    )
