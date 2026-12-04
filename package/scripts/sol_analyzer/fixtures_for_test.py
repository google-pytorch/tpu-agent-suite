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
"""Shared Hugging Face model configs for sol_analyzer unit tests."""

from __future__ import annotations

import copy
import json
import struct
from collections.abc import Mapping

import wire_proto
import xprof_reader


def make_hf_config(
    model_type: str,
    *,
    hidden: int,
    ffn: int,
    layers: int,
    heads: int,
    kv_heads: int | None = None,
    vocab: int = 128256,
    tie: bool = False,
    **extra: object,
) -> dict[str, object]:
    """Builds a compact Hugging Face decoder config dict."""
    cfg: dict[str, object] = {
        'model_type': model_type,
        'dtype': 'bfloat16',
        'hidden_size': hidden,
        'intermediate_size': ffn,
        'num_hidden_layers': layers,
        'num_attention_heads': heads,
        'vocab_size': vocab,
        'tie_word_embeddings': tie,
    }
    if kv_heads is not None:
        cfg['num_key_value_heads'] = kv_heads
    cfg.update(extra)
    return cfg


def clone_with(
    base: Mapping[str, object],
    *,
    text_overrides: Mapping[str, object] | None = None,
    **top_overrides: object,
) -> dict[str, object]:
    """Deep-copies a config dict and applies optional top/text overrides."""
    out = copy.deepcopy(dict(base))
    out.update(top_overrides)
    if text_overrides and isinstance(out.get('text_config'), dict):
        out['text_config'].update(text_overrides)
    return out


QWEN36_DICT = {
    'architectures': ['Qwen3_5ForConditionalGeneration'],
    'model_type':
    'qwen3_5',
    'tie_word_embeddings':
    False,
    'text_config':
    make_hf_config(
        'qwen3_5_text',
        hidden=5120,
        ffn=17408,
        layers=64,
        heads=24,
        kv_heads=4,
        vocab=248320,
        head_dim=256,
        partial_rotary_factor=0.25,
        attn_output_gate=True,
        full_attention_interval=4,
        layer_types=(['linear_attention'] * 3 + ['full_attention']) * 16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_value_head_dim=128,
        mamba_ssm_dtype='float32',
    ),
}
QWEN36_JSON = json.dumps(QWEN36_DICT)

GEMMA4_26B_DICT = {
    'model_type':
    'gemma4',
    'text_config':
    make_hf_config(
        'gemma4_text',
        hidden=2816,
        ffn=2112,
        layers=30,
        heads=16,
        kv_heads=8,
        vocab=262144,
        tie=True,
        moe_intermediate_size=704,
        num_global_key_value_heads=2,
        head_dim=256,
        global_head_dim=512,
        sliding_window=1024,
        attention_k_eq_v=True,
        enable_moe_block=True,
        num_experts=128,
        top_k_experts=8,
        layer_types=(['sliding_attention'] * 5 + ['full_attention']) * 5,
        rope_parameters={
            'sliding_attention': {
                'partial_rotary_factor': 1.0
            },
            'full_attention': {
                'partial_rotary_factor': 0.25
            },
        },
    ),
}
GEMMA4_26B_JSON = json.dumps(GEMMA4_26B_DICT)

LLAMA3_70B_DICT = make_hf_config('llama',
                                 hidden=8192,
                                 ffn=28672,
                                 layers=80,
                                 heads=64,
                                 kv_heads=8,
                                 head_dim=128)
LLAMA3_70B_JSON = json.dumps(LLAMA3_70B_DICT)

QWEN3_32B_JSON = json.dumps(
    make_hf_config('qwen3',
                   hidden=5120,
                   ffn=25600,
                   layers=64,
                   heads=64,
                   kv_heads=8,
                   head_dim=128,
                   vocab=151936))

MIXTRAL_8X7B_JSON = json.dumps(
    make_hf_config(
        'mixtral',
        hidden=4096,
        ffn=14336,
        layers=32,
        heads=32,
        kv_heads=8,
        vocab=32000,
        num_local_experts=8,
        num_experts_per_tok=2,
    ))

DEEPSEEK_V3_DICT = make_hf_config(
    'deepseek_v3',
    hidden=7168,
    ffn=18432,
    layers=61,
    heads=128,
    kv_heads=128,
    vocab=129280,
    moe_intermediate_size=2048,
    first_k_dense_replace=3,
    q_lora_rank=1536,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
    n_routed_experts=256,
    n_shared_experts=1,
    num_experts_per_tok=8,
)
DEEPSEEK_V3_FP8_JSON = json.dumps(
    clone_with(DEEPSEEK_V3_DICT, quantization_config={'quant_method': 'fp8'}))

GLM52_FP8_DICT = make_hf_config(
    'glm_moe_dsa',
    hidden=6144,
    ffn=12288,
    layers=78,
    heads=64,
    kv_heads=64,
    vocab=154880,
    moe_intermediate_size=2048,
    first_k_dense_replace=3,
    q_lora_rank=2048,
    kv_lora_rank=512,
    qk_nope_head_dim=192,
    qk_rope_head_dim=64,
    v_head_dim=256,
    index_head_dim=128,
    index_n_heads=32,
    index_topk=2048,
    n_routed_experts=256,
    n_shared_experts=1,
    num_experts_per_tok=8,
    quantization_config={
        'quant_method': 'fp8',
        'fmt': 'e4m3'
    },
)
GLM52_FP8_JSON = json.dumps(GLM52_FP8_DICT)

_UINT64_MASK = (1 << 64) - 1

BASE_SERVING_JSON = json.dumps({
    'model': 'Qwen/Qwen3.6-27B',
    'hardware': 'tpu7x=2x2x1',
    'tp': 2,
    'batch': 256,
    'prompt_len': 8192,
    'output_len': 1024,
    'prefill_tokens': 2048,
    'hbm_reserved_gib': 11.7,
})


def make_xprof_result(
    row_ms: dict[str, float],
    row_tops: dict[str, list[tuple[str, float]]] | None = None,
) -> xprof_reader.XprofResult:
    """Builds a minimal `XprofResult` from per-row durations."""
    rows: dict[str, xprof_reader.RowMeasure] = {}
    tops = row_tops or {}
    for key, ms in row_ms.items():
        rm = xprof_reader.RowMeasure(key=key, ms=ms, kernels=1.0)
        for label, sub_ms in tops.get(key, [(key, ms)]):
            rm.by_label[label] = sub_ms
        rows[key] = rm
    total_ms = sum(row_ms.values())
    return xprof_reader.XprofResult(
        n_steps=4,
        rows=rows,
        collectives={},
        span_ms=total_ms,
        busy_ms=total_ms,
        sum_ms=total_ms,
        warnings=[],
        device='TensorCore',
    )


# ---------------------------------------------------------------------------
# Minimal wire encoders (used by unit tests to build synthetic `.xplane.pb`s)
# ---------------------------------------------------------------------------


def _enc_varint(n: int) -> bytes:
    n &= _UINT64_MASK
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _enc_field_varint(fnum: int, val: int) -> bytes:
    return _enc_varint((fnum << 3) | 0) + _enc_varint(val)


def _enc_field_bytes(fnum: int, data: bytes) -> bytes:
    return _enc_varint((fnum << 3) | 2) + _enc_varint(len(data)) + data


def _enc_field_str(fnum: int, text: str) -> bytes:
    return _enc_field_bytes(fnum, text.encode('utf-8'))


def encode_hlo_module(mod: wire_proto.HloModule) -> bytes:
    """Serializes a minimal `HloModule` to `HloModuleProto` wire bytes."""
    parts: list[bytes] = []
    if mod.name:
        parts.append(_enc_field_str(1, mod.name))
    if mod.entry_computation_id:
        parts.append(_enc_field_varint(6, mod.entry_computation_id))
    for comp in mod.computations:
        cp: list[bytes] = []
        if comp.name:
            cp.append(_enc_field_str(1, comp.name))
        if comp.id:
            cp.append(_enc_field_varint(5, comp.id))
        for inst in comp.instructions:
            ip: list[bytes] = []
            if inst.name:
                ip.append(_enc_field_str(1, inst.name))
            if inst.opcode:
                ip.append(_enc_field_str(2, inst.opcode))
            if inst.shape.element_type or inst.shape.dimensions:
                sp = []
                if inst.shape.element_type:
                    sp.append(_enc_field_varint(2, inst.shape.element_type))
                for d in inst.shape.dimensions:
                    sp.append(_enc_field_varint(3, d))
                ip.append(_enc_field_bytes(3, b''.join(sp)))
            if inst.metadata.op_name or inst.metadata.source_file:
                mp = []
                if inst.metadata.op_name:
                    mp.append(_enc_field_str(2, inst.metadata.op_name))
                if inst.metadata.source_file:
                    mp.append(_enc_field_str(3, inst.metadata.source_file))
                if inst.metadata.source_line:
                    mp.append(_enc_field_varint(4, inst.metadata.source_line))
                ip.append(_enc_field_bytes(7, b''.join(mp)))
            if inst.custom_call_target:
                ip.append(_enc_field_str(28, inst.custom_call_target))
            if inst.id:
                ip.append(_enc_field_varint(35, inst.id))
            for oid in inst.operand_ids:
                ip.append(_enc_field_varint(36, oid))
            for cid in inst.called_computation_ids:
                ip.append(_enc_field_varint(38, cid))
            if inst.backend_config:
                ip.append(_enc_field_bytes(43, inst.backend_config))
            for rg in inst.replica_groups:
                rp = b''.join(_enc_field_varint(1, r) for r in rg.replica_ids)
                ip.append(_enc_field_bytes(49, rp))
            if inst.collective_device_list is not None:
                cdl = inst.collective_device_list
                cp_cdl: list[bytes] = []
                for rg in cdl.replica_groups:
                    rp = b''.join(
                        _enc_field_varint(1, r) for r in rg.replica_ids)
                    cp_cdl.append(_enc_field_bytes(1, rp))
                if cdl.iota_replica_group_list is not None:
                    iota = cdl.iota_replica_group_list
                    iota_b = (_enc_field_varint(1, iota.num_replica_groups) +
                              _enc_field_varint(2, iota.num_devices_per_group))
                    cp_cdl.append(_enc_field_bytes(2, iota_b))
                ip.append(_enc_field_bytes(87, b''.join(cp_cdl)))
            cp.append(_enc_field_bytes(2, b''.join(ip)))
        parts.append(_enc_field_bytes(3, b''.join(cp)))
    if mod.schedule is not None:
        sp_all = []
        for cid, seq in mod.schedule.sequences.items():
            sb = b''.join(
                _enc_field_varint(1, iid) for iid in seq.instruction_ids)
            entry = _enc_field_varint(1, cid) + _enc_field_bytes(2, sb)
            sp_all.append(_enc_field_bytes(1, entry))
        parts.append(_enc_field_bytes(7, b''.join(sp_all)))
    return b''.join(parts)


def encode_hlo_proto(mod: wire_proto.HloModule,
                     extra_fields: bytes = b'') -> bytes:
    """Serializes an `HloModule` wrapped in `HloProto` field 1."""
    return _enc_field_bytes(1, encode_hlo_module(mod)) + extra_fields


def encode_xstat(st: wire_proto.XStat) -> bytes:
    parts = [_enc_field_varint(1, st.metadata_id)]
    if st.value_kind == 'double_value':
        parts.append(
            _enc_varint((2 << 3) | 1) + struct.pack('<d', st.double_value))
    elif st.value_kind == 'uint64_value':
        parts.append(_enc_field_varint(3, st.uint64_value))
    elif st.value_kind == 'int64_value':
        parts.append(_enc_field_varint(4, st.int64_value))
    elif st.value_kind == 'str_value':
        parts.append(_enc_field_str(5, st.str_value))
    elif st.value_kind == 'bytes_value':
        parts.append(_enc_field_bytes(6, st.bytes_value))
    elif st.value_kind == 'ref_value':
        parts.append(_enc_field_varint(7, st.ref_value))
    return b''.join(parts)


def encode_xspace(space: wire_proto.XSpace) -> bytes:
    """Serializes an `XSpace` to `.xplane.pb` wire bytes."""
    out: list[bytes] = []
    for plane in space.planes:
        pp: list[bytes] = []
        if plane.id:
            pp.append(_enc_field_varint(1, plane.id))
        if plane.name:
            pp.append(_enc_field_str(2, plane.name))
        for line in plane.lines:
            lp: list[bytes] = []
            if line.id:
                lp.append(_enc_field_varint(1, line.id))
            if line.name:
                lp.append(_enc_field_str(2, line.name))
            if line.timestamp_ns:
                lp.append(_enc_field_varint(3, line.timestamp_ns))
            if line.display_name:
                lp.append(_enc_field_str(11, line.display_name))
            for ev in line.events:
                ep = [
                    _enc_field_varint(1, ev.metadata_id),
                    _enc_field_varint(2, ev.offset_ps),
                    _enc_field_varint(3, ev.duration_ps),
                ]
                lp.append(_enc_field_bytes(4, b''.join(ep)))
            pp.append(_enc_field_bytes(3, b''.join(lp)))
        for k, emd in plane.event_metadata.items():
            mp = [_enc_field_varint(1, emd.id or k)]
            if emd.name:
                mp.append(_enc_field_str(2, emd.name))
            for st in emd.stats:
                mp.append(_enc_field_bytes(5, encode_xstat(st)))
            entry = _enc_field_varint(1, k) + _enc_field_bytes(2, b''.join(mp))
            pp.append(_enc_field_bytes(4, entry))
        for k, smd in plane.stat_metadata.items():
            mp = [_enc_field_varint(1, smd.id or k)]
            if smd.name:
                mp.append(_enc_field_str(2, smd.name))
            entry = _enc_field_varint(1, k) + _enc_field_bytes(2, b''.join(mp))
            pp.append(_enc_field_bytes(5, entry))
        out.append(_enc_field_bytes(1, b''.join(pp)))
    return b''.join(out)


def make_gap_payload(
    *,
    sharding: str,
    f_mix: float = 0.25,
    t_avg_measured_ms: float,
    t_avg_sol_ms: float,
    predicted_e2e_tps: float,
    current_sol_tps: float,
    target_sol_tps: float,
    gaps: list[tuple[str, float, float]],
    unmodeled: list[tuple[str, float, float]] | None = None,
    coverage_pct: float = 95.0,
) -> dict:
    """Builds a minimal `sol_e2e_gaps.json` payload for ledger and hook tests."""
    return {
        'schema_version':
        '2.1',
        'sharding':
        sharding,
        'coverage_pct':
        coverage_pct,
        'step_mix': {
            'analytical_f_mix': f_mix,
            'effective_f_mix': f_mix,
            't_avg_measured_ms': t_avg_measured_ms,
            't_avg_sol_ms': t_avg_sol_ms,
            'predicted_e2e_tps': predicted_e2e_tps,
        },
        'ceilings': {
            'current_config_sol_tps':
            current_sol_tps,
            'target_sol_tps':
            target_sol_tps,
            'achieved_pct_current_sol':
            round(100.0 * predicted_e2e_tps / current_sol_tps, 1),
            'achieved_pct_target_sol':
            round(100.0 * predicted_e2e_tps / target_sol_tps, 1),
        },
        'stopping_signal': {
            'continue_recommended': True,
        },
        'e2e_biggest_gaps': [{
            'rank': i + 1,
            'key': k,
            'label': f'Op {k}',
            'e2e_delta_ms': ms,
            'e2e_delta_pct': pct,
            'lever_hint': 'kernel',
        } for i, (k, ms, pct) in enumerate(gaps)],
        'unmodeled_upper_bound': [{
            'rank': i + 1,
            'key': k,
            'label': f'Ovh {k}',
            'e2e_delta_ms': ms,
            'e2e_delta_pct': pct,
        } for i, (k, ms, pct) in enumerate(unmodeled or [])],
    }
