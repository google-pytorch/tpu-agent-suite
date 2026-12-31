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
"""Phase-aware IR (`PhaseProgram`), `SemanticBlock` assembly, and pipe dispatch.

Models one execution phase (`decode` or `prefill`) as a self-contained bundle of
mounted `SemanticBlock`s, active `ParamSpec`s, symbolic `derived` formulas,
`OpSpec`s, `memory_rows`, and `CollectiveSpec`s.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Literal

import collective_cost
import dtypes
import hw_config

PhaseKind = Literal['decode', 'prefill']


@dataclasses.dataclass(frozen=True)
class ParamSpec:
    """Metadata for one input parameter."""

    name: str
    group: str  # 'arch' | 'sharding' | 'serving' | 'dtype' | 'hw'
    label: str
    unit: str = ''
    step: float = 1.0
    default: float | None = None


@dataclasses.dataclass(frozen=True)
class OpSpec:
    """Symbolic roofline formula for one operation row."""

    key: str
    category: str  # 'attn' | 'gdn' | 'mhc' | 'moe' | 'mlp' | 'once' | 'samp'
    label: str
    sheet_row: str = ''
    count: str = '0'
    flops: str = '0'  # FLOPs per call per device
    nbytes: str = '0'  # Bytes per call per device
    pipe: str = 'tf_matrix'
    bw: str = 'hbm_bw'
    mode: str = 'bw'  # 'bw' | 'floor' | 'comm'
    compute_label: str = 'compute'
    kv_dependent: bool = False
    transfers: str = '2'
    segment: str = ''
    block_key: str = ''
    layer_kinds: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class TokenGeometry:
    """Symbolic token and sequence geometry for one execution phase."""

    phase: PhaseKind = 'decode'
    batch_expr: str = 'batch'
    q_tokens_per_seq_expr: str = '1'
    kv_first_expr: str = 'kv_init'
    kv_last_expr: str = 'kv_init + out_len - 1'
    kv_mean_expr: str = '(kv_init + kv_last) / 2'
    causal_mask_factor: float = 1.0
    hlo_module_regex: str = r'generate'

    @classmethod
    def for_phase(
        cls,
        phase: PhaseKind = 'decode',
        *,
        q_tokens_expr: str | None = None,
    ) -> TokenGeometry:
        """Constructs default `TokenGeometry` for `decode` or `prefill`."""
        if phase == 'prefill':
            q_expr = q_tokens_expr or 'kv_init'
            return cls(
                phase='prefill',
                batch_expr='batch',
                q_tokens_per_seq_expr=q_expr,
                kv_first_expr=q_expr,
                kv_last_expr=q_expr,
                kv_mean_expr=q_expr,
                causal_mask_factor=0.5,
                hlo_module_regex=r'prefill',
            )
        return cls(
            phase='decode',
            batch_expr='batch',
            q_tokens_per_seq_expr=q_tokens_expr or '1',
        )


class SemanticBlock:
    """Base class for composable architectural blocks mounted in a `PhaseProgram`."""

    key: str = 'block'
    stage: str = 'backbone'
    label: str = 'Block'

    def param_names(self) -> tuple[str, ...]:
        """Names of `ParamSpec`s referenced by this block."""
        return ()

    def derived_specs(self) -> tuple[tuple[str, str], ...]:
        """Ordered `(name, expr)` derived variables owned by this block."""
        return ()

    def memory_rows(self) -> tuple[tuple[str, str], ...]:
        """Ordered `(key, label)` HBM memory rows owned by this block."""
        return ()

    def op_specs(self) -> tuple[OpSpec, ...]:
        """Ordered `OpSpec`s emitted by this block."""
        return ()


@dataclasses.dataclass(frozen=True)
class PhaseProgram:
    """Complete phase-aware roofline program assembled from mounted blocks."""

    phase: PhaseKind
    family: str
    config_name: str
    token_geometry: TokenGeometry
    blocks: tuple[SemanticBlock, ...]
    param_specs: tuple[ParamSpec, ...]
    derived: tuple[tuple[str, str], ...]
    ops: tuple[OpSpec, ...]
    categories: tuple[tuple[str, str], ...]
    memory_rows: tuple[tuple[str, str], ...]
    segments: tuple[tuple[str, str, str], ...]
    op_segment: dict[str, str]
    collectives: tuple[collective_cost.CollectiveSpec, ...]
    sharding_keys: tuple[str, ...]
    params: dict[str, float]
    provenance: dict[str, str]
    hardware: hw_config.HardwareSpec
    layer_kinds: tuple[str, ...] = ()
    warnings: list[str] = dataclasses.field(default_factory=list)


_FAMILY_WIDTH: dict[str, float] = {
    'fp4': 0.5,
    'int4': 0.5,
    'fp8': 1.0,
    'int8': 1.0,
    'bf16': 2.0,
    'fp16': 2.0,
    'int16': 2.0,
    'fp32': 4.0,
    'int32': 4.0,
    'fp64': 8.0,
    'int64': 8.0,
}

_FAMILY_TO_PIPE: dict[str, str] = {
    'fp4': 'tf_matrix_fp4',
    'int4': 'tf_matrix_int4',
    'fp8': 'tf_matrix_fp8',
    'int8': 'tf_matrix_int8',
    'bf16': 'tf_matrix',
    'fp16': 'tf_matrix',
    'int16': 'tf_matrix',
    'fp32': 'tf_alu_fp32',
    'int32': 'tf_alu_fp32',
    'fp64': 'tf_alu_fp32',
    'int64': 'tf_alu_fp32',
}


def pipe_for_family(lhs_family: str, rhs_family: str | None = None) -> str:
    """Returns the symbolic pipe name (`tf_matrix*`) for a matmul's operands.

    A mixed-precision matmul runs at the tensor-core pipe of the wider operand
    family.
    """
    lhs = lhs_family.strip().lower()
    if lhs not in _FAMILY_WIDTH:
        lhs = dtypes.dtype_pipe_family(lhs)
    rhs_raw = (rhs_family if rhs_family is not None else lhs).strip().lower()
    rhs = (rhs_raw
           if rhs_raw in _FAMILY_WIDTH else dtypes.dtype_pipe_family(rhs_raw))
    chosen = lhs if _FAMILY_WIDTH[lhs] >= _FAMILY_WIDTH[rhs] else rhs
    return _FAMILY_TO_PIPE[chosen]


def assemble_ops_and_memory(
    blocks: Sequence[SemanticBlock],
) -> tuple[
        tuple[OpSpec, ...],
        tuple[tuple[str, str], ...],
        tuple[tuple[str, str], ...],
]:
    """Collects `(ops, categories, memory_rows)` from mounted `blocks`."""
    by_cat: dict[str, list[OpSpec]] = {}
    seen_ops: set[str] = set()
    mem_map: dict[str, str] = {}
    for blk in blocks:
        for k, label in blk.memory_rows():
            if k not in mem_map:
                mem_map[k] = label
        for op in blk.op_specs():
            if op.key in seen_ops:
                continue
            seen_ops.add(op.key)
            by_cat.setdefault(op.category, []).append(op)

    cat_labels = (
        ('attn', 'Attention'),
        ('gdn', 'Linear attention (Gated DeltaNet)'),
        ('mhc', 'Hyper-Connections (mHC)'),
        ('moe', 'MoE'),
        ('mlp', 'Dense MLP'),
        ('once', 'Embed & head'),
        ('samp', 'Sampling'),
    )
    ops: list[OpSpec] = []
    categories: list[tuple[str, str]] = []
    known_cats = {ckey for ckey, _ in cat_labels}
    for ckey, clabel in cat_labels:
        c_ops = by_cat.get(ckey, [])
        if c_ops:
            ops.extend(c_ops)
            categories.append((ckey, clabel))
    for ckey, c_ops in by_cat.items():
        if ckey not in known_cats and c_ops:
            ops.extend(c_ops)
            categories.append((ckey, ckey))

    canonical_mem_order = (
        'mem_attn',
        'mem_gdn',
        'mem_kda',
        'mem_mhc',
        'mem_experts',
        'mem_router',
        'mem_embed',
        'mem_act',
        'mem_kv_global',
        'mem_kv_local',
        'mem_kv_prefix',
        'mem_gdn_state',
        'mem_kda_state',
    )
    mem_map.setdefault('mem_act', 'Peak live activations')
    memory_rows: list[tuple[str, str]] = []
    for mk in canonical_mem_order:
        if mk in mem_map:
            memory_rows.append((mk, mem_map[mk]))
    for mk, mlabel in mem_map.items():
        if mk not in canonical_mem_order:
            memory_rows.append((mk, mlabel))

    return tuple(ops), tuple(categories), tuple(memory_rows)
