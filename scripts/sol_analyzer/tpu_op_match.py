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
"""Shared TPU op/kernel matching vocabulary for `tpu_attribution` and `tpu_hlo_dag`.

Single source of truth for roofline GEMM tables, Pallas/SparseCore custom-call
classification, quantization/norm/collective row mappings, and FP8 trace
detection so telemetry and HLO-DAG attribution cannot drift.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping, Sequence

import program as program_mod
import wire_proto
import xprof_reader

LAYOUT_CUSTOM_CALLS = frozenset({
    'ConcatBitcast',
    'WindowPrefetch',
    'Pin',
    'Unpin',
    'MoveToHost',
    'MoveToDevice',
    'PinToDevice',
    'PinToDeviceSram',
    'tpu_get_view',
    'PadToStatic',
    'PadRealToStatic',
    'SliceToDynamic',
})

ROPE_SOURCE_RE = re.compile(r'rotary_embedding|mrope|rope\.py', re.IGNORECASE)
EMBED_SOURCE_RE = re.compile(r'vocab_parallel_embedding', re.IGNORECASE)
LAYERNORM_SOURCE_RE = re.compile(r'layernorm|rms_?norm', re.IGNORECASE)
QUANT_RE = re.compile(r'_quantized_matmul|quantiz|abs_reduce|clamp_convert',
                      re.IGNORECASE)
FP8_TYPE_RE = re.compile(r'\bf8e[45]m[23]\w*\[')

AR_ROW: Mapping[str, str] = {
    'pre': 'emb_comm',
    'local': 'gdn_out_comm',
    'global': 'attn_out_comm',
    'mlp': 'mlp_out_comm',
}
QUANT_ROW: Mapping[str, str] = {
    'local': 'gdn_act_quant',
    'global': 'attn_act_quant',
    'mlp': 'mlp_act_quant',
    'post': 'unembed_act_quant',
    'head': 'unembed_act_quant',
}
IN_NORM_ROW: Mapping[str, str] = {
    'local': 'gdn_in_norm',
    'global': 'attn_in_norm',
    'mlp': 'mlp_in_norm',
}
GATHER_ROW = 'logits_comm'
REGION: Mapping[str, str] = {
    'pre': 'pre',
    'local': 'attn',
    'global': 'attn',
    'mlp': 'ffn',
    'post': 'head',
    'head': 'head',
    'unknown': '',
}


@dataclasses.dataclass(frozen=True)
class GemmSpec:
    """One expected roofline GEMM shape (per device)."""

    row: str
    k: int
    n: int
    kinds: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class DagContext:
    """Per-analysis model constants shared by attribution and HLO DAG matching."""

    tokens: int
    head_tokens: int
    d_model: int
    attn_tp: int
    vocab_tp: int
    gemms: tuple[GemmSpec, ...]
    rows: frozenset[str]
    coll_key: Mapping[str, str]


def head(op_name: str) -> str:
    """Leading framework op of a tf_op/op_name path, e.g. 'mul/as_strided:' -> 'mul'."""
    h = re.split(r'[/;:]', op_name, maxsplit=1)[0]
    return re.sub(r'\.\d+$', '', h)


def numel(dims: Sequence[int]) -> int:
    """Product of tensor dimensions."""
    n = 1
    for d in dims:
        n *= d
    return n


def _round(env: Mapping[str, float], name: str) -> int:
    return int(round(env[name]))


def gemm_table(
    env: Mapping[str, float],
    program_rows: frozenset[str],
) -> tuple[GemmSpec, ...]:
    """Builds `(in, out)` features of every active weight GEMM per device."""
    d = _round(env, 'd_model')
    vocab = int(round(env['vocab_text'] / max(env['vocab_tp'], 1.0)))
    rows: list[GemmSpec] = [GemmSpec('unembed', d, vocab, ('post', 'head'))]

    if 'swa_qkv_proj' in program_rows:
        rows.extend([
            GemmSpec('swa_qkv_proj', d, _round(env, 'hf_local_qkv_cols'),
                     ('local', )),
            GemmSpec('swa_o_proj', _round(env, 'hf_local_o_rows'), d,
                     ('local', )),
        ])

    if 'attn_qkv_proj' in program_rows:
        g_qkv = _round(env, 'hf_global_qkv_cols')
        g_o = _round(env, 'hf_global_o_rows')
        rows.append(GemmSpec('attn_qkv_proj', d, g_qkv, ('global', )))
        if env.get('attn_k_eq_v', 0.0) > 0.0:
            g_kv_extra = _round(env, 'hf_kv_global_heads') * _round(
                env, 'global_head_dim')
            rows.append(
                GemmSpec('attn_qkv_proj', d, g_o + 2 * g_kv_extra,
                         ('global', )))
        rows.append(GemmSpec('attn_o_proj', g_o, d, ('global', )))

    if 'mla_qkv_a_proj' in program_rows:
        qkv_a = _round(env, 'hf_qkv_a_cols')
        q_lora = _round(env, 'q_lora_rank')
        kv_lora = _round(env, 'kv_lora_rank')
        qk_nope = _round(env, 'qk_nope_head_dim')
        qk_rope = _round(env, 'qk_rope_head_dim')
        v_hd = _round(env, 'v_head_dim')
        q_b = _round(env, 'hf_q_b_cols')
        mla_o = _round(env, 'hf_mla_o_rows')
        rows.extend([
            GemmSpec('mla_qkv_a_proj', d, qkv_a, ('global', )),
            GemmSpec('mla_q_absorb', qk_nope, kv_lora, ('global', )),
            GemmSpec('mla_v_unabsorb', kv_lora, v_hd, ('global', )),
            GemmSpec('mla_o_proj', mla_o, d, ('global', )),
        ])
        if q_lora > 0:
            rows.extend([
                GemmSpec('mla_qkv_a_proj', d, q_lora, ('global', )),
                GemmSpec('mla_qkv_a_proj', d, kv_lora + qk_rope, ('global', )),
                GemmSpec('mla_q_b_proj', q_lora, q_b, ('global', )),
            ])
        else:
            rows.append(GemmSpec('mla_q_b_proj', d, q_b, ('global', )))

    if 'dsa_wq_b' in program_rows or 'dsa_wk_proj' in program_rows:
        q_lora = _round(env, 'q_lora_rank')
        dsa_q = _round(env, 'hf_dsa_q_cols')
        dsa_wk = _round(env, 'hf_dsa_wk_cols')
        idx_hd = _round(env, 'index_head_dim')
        idx_heads = _round(env, 'index_n_heads')
        if dsa_q > 0 and q_lora > 0:
            rows.append(GemmSpec('dsa_wq_b', q_lora, dsa_q, ('global', )))
        if dsa_wk > 0:
            rows.append(GemmSpec('dsa_wk_proj', d, dsa_wk, ('global', )))
        if idx_hd > 0:
            rows.append(GemmSpec('dsa_wk_proj', d, idx_hd, ('global', )))
        if idx_heads > 0 and idx_heads != dsa_wk:
            rows.append(GemmSpec('dsa_wk_proj', d, idx_heads, ('global', )))

    if 'gdn_in_proj' in program_rows:
        qkvz_cols = _round(env, 'hf_gdn_qkvz_cols')
        ba_cols = _round(env, 'hf_gdn_ba_cols')
        in_cols = qkvz_cols + ba_cols
        rows.extend([
            GemmSpec('gdn_in_proj', d, in_cols, ('local', )),
            GemmSpec('gdn_in_proj', d, qkvz_cols, ('local', )),
            GemmSpec('gdn_in_proj_ba', d, ba_cols, ('local', )),
            GemmSpec('gdn_out_proj', _round(env, 'hf_gdn_val_dim'), d,
                     ('local', )),
        ])

    if 'kda_qkvb_proj' in program_rows:
        kda_dim = _round(env, 'hf_kda_dim')
        kda_qkvb = _round(env, 'hf_kda_qkvb_cols')
        kda_hd = _round(env, 'kda_head_dim')
        if kda_dim > 0:
            rows.extend([
                GemmSpec('kda_qkvb_proj', d, kda_qkvb, ('local', )),
                GemmSpec('kda_gate_a_proj', d, 2 * kda_hd, ('local', )),
                GemmSpec('kda_gate_a_proj', d, kda_hd, ('local', )),
                GemmSpec('kda_gate_b_proj', kda_hd, kda_dim, ('local', )),
                GemmSpec('kda_o_proj', kda_dim, d, ('local', )),
            ])

    if 'mhc_pre_proj' in program_rows:
        hc_mult = _round(env, 'hc_mult')
        mhc_in = _round(env, 'hf_mhc_in')
        mhc_mix = _round(env, 'hf_mhc_mix')
        if hc_mult > 1:
            rows.extend([
                GemmSpec('mhc_pre_proj', mhc_in, mhc_mix,
                         ('local', 'global', 'mlp', 'post')),
                GemmSpec('mhc_post_mix', hc_mult, d,
                         ('local', 'global', 'mlp', 'post')),
            ])

    if 'mlp_gate_up' in program_rows:
        dense = _round(env, 'hf_dense_cols')
        if dense > 0:
            rows.extend([
                GemmSpec('mlp_gate_up', d, 2 * dense, ('mlp', )),
                GemmSpec('mlp_gate_up', d, dense, ('mlp', )),
                GemmSpec('mlp_down', dense, d, ('mlp', )),
            ])

    if 'shared_gate_up' in program_rows:
        shared = _round(env, 'hf_shared_cols')
        if shared > 0:
            rows.extend([
                GemmSpec('shared_gate_up', d, 2 * shared, ('mlp', )),
                GemmSpec('shared_gate_up', d, shared, ('mlp', )),
                GemmSpec('shared_down', shared, d, ('mlp', )),
            ])

    if 'moe_router' in program_rows:
        n_exp = _round(env, 'n_experts')
        if n_exp > 0:
            rows.append(GemmSpec('moe_router', d, n_exp, ('mlp', )))

    return tuple(rows)


def make_context(
    env: Mapping[str, float],
    program: program_mod.PhaseProgram,
) -> DagContext:
    """Constructs the shared `DagContext` for a `PhaseProgram`."""
    tokens = _round(env, 'hf_tok')
    head_tokens = (_round(env, 'hf_head_tok')
                   if 'hf_head_tok' in env else tokens)
    program_rows = frozenset(op.key for op in program.ops)
    return DagContext(
        tokens=tokens,
        head_tokens=head_tokens,
        d_model=_round(env, 'd_model'),
        attn_tp=max(_round(env, 'attn_tp'), 1),
        vocab_tp=max(_round(env, 'vocab_tp'), 1),
        gemms=gemm_table(env, program_rows),
        rows=program_rows,
        coll_key={c.row: c.key
                  for c in program.collectives},
    )


def match_gemm(
    dims: tuple[int, int] | None,
    kind: str,
    ctx: DagContext,
) -> tuple[str, bool]:
    """Row of a GEMM and whether it belongs to `kind` (`''` if unknown)."""
    cands = [g for g in ctx.gemms if dims == (g.k, g.n)]
    for g in cands:
        if kind in g.kinds:
            return g.row, True
    return (cands[0].row, False) if cands else ('', False)


def quant_row(
    kind: str,
    ctx: DagContext,
    *,
    has_mla: bool = False,
    has_swa: bool = False,
    fallback: str = 'ovh_act_quant',
) -> str:
    """Roofline row for a dynamic activation-quantization op in `kind`."""
    if has_mla and kind == 'global' and 'mla_act_quant' in ctx.rows:
        return 'mla_act_quant'
    if has_swa and kind == 'local' and 'swa_act_quant' in ctx.rows:
        return 'swa_act_quant'
    row = QUANT_ROW.get(kind, '')
    return row if row in ctx.rows else fallback


def classify_kernel_kind(
        opcode: str,
        name: str,
        op_name: str,
        *,
        custom_call_target: str = '',
        result_dims: Sequence[int] = (),
        d_model: int = 0,
) -> str:
    """Unified classifier for Pallas custom calls and SparseCore async ops."""
    if opcode in ('async-start', 'async-update', 'async-done'):
        text = f'{op_name} {name}'.lower()
        if 'sc_native_sc_gather' in text:
            return 'mla_gather'
        if ('scatter_nope_sparsecore_cache' in text
                or 'scatter_rope_sparsecore_cache' in text):
            return 'mla_kv_write'
        if 'sc_ragged_gather_reduce' in text:
            return 'moe_combine'
        if 'sc_ragged_gather' in text:
            return 'moe_permute'
        if 'sc_topk_direct' in text:
            return 'dsa_indexer_score'
        return ''
    if opcode != 'custom-call' or custom_call_target in LAYOUT_CUSTOM_CALLS:
        return ''
    text = f'{op_name} {custom_call_target} {name}'.lower()
    if 'rpa_metadata' in text:
        return 'attn_meta'
    if 'router_topk' in text:
        return 'moe_router_topk'
    if ('mla-sparsecore' in text or 'mla_ragged_paged_attention' in text
            or 'sparse_ragged_paged_attention' in text):
        return 'mla'
    if 'indexer_k_scatter' in text:
        return 'dsa_k_cache_write'
    if ('streamidx' in text or 'sc_topk_direct' in text
            or 'gather_page_ids' in text or 'capped_window_indices' in text):
        return 'dsa_indexer_score'
    if 'fused_ep_moe' in text:
        return 'moe_fused_ep'
    if 'moe_with_score_bias' in text:
        return 'moe_permute'
    if 'gmm' in text:
        if ('act_gelu' in text or 'act_silu' in text or 'act_swiglu' in text
                or 'act_geglu' in text):
            return 'moe_gate_up'
        if 'act_none' in text:
            return 'moe_down'
        if (d_model > 0 and f'-n_{d_model}' in text
                and f'-k_{d_model}' not in text):
            return 'moe_down'
        if d_model > 0 and f'-k_{d_model}' in text:
            return 'moe_gate_up'
        if d_model > 0 and len(
                result_dims) >= 2 and result_dims[-1] == d_model:
            return 'moe_down'
        return 'moe_gate_up'
    is_swa = '-sw' in text
    if re.search(r'(?:^|[^a-z])rpam', text):
        return 'swa_prefill' if is_swa else 'attn_prefill'
    if re.search(r'(?:^|[^a-z])rpad', text):
        return 'swa_decode' if is_swa else 'attn_decode'
    if re.search(r'(?:^|[^a-z])rpa', text) or 'ragged_paged_attention' in text:
        return 'swa' if is_swa else 'attn'
    if 'kda' in text and 'per_seq' in text:
        return 'kda_prefill'
    if 'kda' in text and 'batched' in text:
        return 'kda_decode'
    if 'kda' in text:
        return 'kda'
    if ('gdn' in text or 'delta' in text) and 'per_seq' in text:
        return 'gdn_prefill'
    if ('gdn' in text or 'delta' in text) and 'batched' in text:
        return 'gdn_decode'
    if 'gdn' in text or 'delta' in text:
        return 'gdn'
    return 'other'


def kernel_kind_from_op(op: xprof_reader.Op, d_model: int = 0) -> str:
    """Classifies an `xprof_reader.Op` using the unified kernel classifier."""
    return classify_kernel_kind(
        op.category,
        op.name,
        op.tf_op,
        result_dims=xprof_reader.result_shape(op.text),
        d_model=d_model,
    )


def _first_leaf_dims(shape: wire_proto.Shape) -> tuple[int, ...]:
    if shape.element_type == wire_proto.PrimitiveType.TUPLE:
        for sub in shape.tuple_shapes:
            d = _first_leaf_dims(sub)
            if d:
                return d
        return ()
    if shape.element_type in (
            wire_proto.PrimitiveType.PRIMITIVE_TYPE_INVALID,
            wire_proto.PrimitiveType.TOKEN,
            wire_proto.PrimitiveType.OPAQUE_TYPE,
    ):
        return ()
    return tuple(shape.dimensions)


def kernel_kind_from_inst(
    inst: wire_proto.HloInstruction,
    op_name: str,
    d_model: int = 0,
) -> str:
    """Classifies a `wire_proto.HloInstruction` using the unified classifier."""
    return classify_kernel_kind(
        inst.opcode,
        inst.name,
        op_name,
        custom_call_target=inst.custom_call_target,
        result_dims=_first_leaf_dims(inst.shape),
        d_model=d_model,
    )


def kernel_family(kk: str) -> str:
    """`'gdn' | 'kda' | 'swa' | 'mla' | 'attn' | ''` for layer-kind checks."""
    if kk.startswith('kda'):
        return 'kda'
    if kk.startswith('gdn'):
        return 'gdn'
    if kk.startswith('swa'):
        return 'swa'
    if kk in ('mla', 'mla_gather'):
        return 'mla'
    if kk.startswith('attn') and kk != 'attn_meta':
        return 'attn'
    return ''


def kernel_row(kk: str, rows: frozenset[str]) -> str:
    """Roofline row for a custom-call kernel kind, matching the active phase."""
    if kk in ('mla', 'mla_gather'):
        return 'mla_prefill' if 'mla_prefill' in rows else 'mla_core'
    if kk == 'mla_kv_write':
        return 'mla_kv_write' if 'mla_kv_write' in rows else 'ovh_attn_misc'
    if kk == 'dsa_k_cache_write':
        return ('dsa_k_cache_write'
                if 'dsa_k_cache_write' in rows else 'ovh_attn_misc')
    if kk == 'dsa_indexer_score':
        return ('dsa_indexer_score'
                if 'dsa_indexer_score' in rows else 'ovh_attn_misc')
    if kk in ('kda_prefill', 'kda'):
        return 'kda_prefill' if 'kda_prefill' in rows else 'kda_recurrence'
    if kk == 'kda_decode':
        return 'kda_decode' if 'kda_decode' in rows else 'kda_recurrence'
    if kk in ('swa_prefill', 'swa'):
        if 'swa_prefill' in rows:
            return 'swa_prefill'
        if 'swa_core' in rows:
            return 'swa_core'
        return 'attn_prefill' if 'attn_prefill' in rows else 'attn_core'
    if kk == 'swa_decode':
        if 'swa_decode' in rows:
            return 'swa_decode'
        if 'swa_core' in rows:
            return 'swa_core'
        return 'attn_decode' if 'attn_decode' in rows else 'attn_core'
    if kk in ('attn_prefill', 'attn'):
        return 'attn_prefill' if 'attn_prefill' in rows else 'attn_core'
    if kk == 'attn_decode':
        return 'attn_decode' if 'attn_decode' in rows else 'attn_core'
    if kk in ('gdn_prefill', 'gdn'):
        return 'gdn_prefill' if 'gdn_prefill' in rows else 'gdn_recurrence'
    if kk == 'gdn_decode':
        return 'gdn_decode' if 'gdn_decode' in rows else 'gdn_recurrence'
    if kk == 'moe_gate_up':
        return 'moe_gate_up' if 'moe_gate_up' in rows else 'ovh_runtime'
    if kk in ('moe_down', 'moe_fused_ep'):
        return 'moe_down' if 'moe_down' in rows else 'ovh_runtime'
    if kk == 'moe_router_topk':
        return 'moe_router_topk' if 'moe_router_topk' in rows else 'ovh_moe_misc'
    if kk == 'moe_permute':
        return 'moe_permute' if 'moe_permute' in rows else 'ovh_moe_misc'
    if kk == 'moe_combine':
        return 'moe_combine' if 'moe_combine' in rows else 'ovh_moe_misc'
    if kk == 'attn_meta':
        return 'ovh_attn_misc'
    return 'ovh_runtime'


def traces_show_w8a8_fp8(traces: Sequence[object]) -> bool:
    """Returns True if any TPU trace contains dynamic FP8 activation quant/GEMMs."""
    for tr in traces:
        for op in getattr(tr, 'ops', ()):
            tf_op = getattr(op, 'tf_op', '') or ''
            name = getattr(op, 'name', '') or ''
            if QUANT_RE.search(tf_op) or QUANT_RE.search(name):
                return True
            cat = getattr(op, 'category', '') or ''
            text = getattr(op, 'text', '') or ''
            is_gemm = (cat in ('convolution fusion', 'convolution', 'dot')
                       or 'dot' in name.lower() or 'dot(' in text
                       or 'convolution' in name.lower())
            if is_gemm and len(FP8_TYPE_RE.findall(text)) >= 2:
                return True
    return False
