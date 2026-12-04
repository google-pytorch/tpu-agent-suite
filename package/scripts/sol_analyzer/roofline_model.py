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
"""First-principles decode/prefill TPU roofline: f(PhaseProgram, serving, hw).

Consolidation plan (per `docs/developing.md` Groundrule #5):
  `sol_analyzer` complements `package/scripts/tpu-roofline/` and
  `package/scripts/roofline-analysis/` with per-op symbolic roofline modeling
  and steady-state chunked-prefill + decode E2E sweeps across arbitrary HF
  architectures (GQA/SWA/GDN/KDA/MLA/DSA/mHC/MoE). It already sources canonical
  public TPU hardware specs from `package/scripts/ici-mesh-sharding/tpu_specs.py`
  via `hw_config.py`. Consolidation steps:
    1. Validate `sol_analyzer` under `package.experimental.json` without
       changing `package.release.json` behavior.
    2. Unify `collective_cost.py` with `tpu-roofline/cost_estimator/collective.py`
       into one shared TPU D2D + 1D-3D ICI collective estimator.
    3. Migrate `tpu-roofline` and `roofline-analysis` callers onto the unified
       engine and deprecate duplicate analytical implementations.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence

import collective_cost
import expr
import hw_config
import program

OpSpec = program.OpSpec
ParamSpec = program.ParamSpec
PhaseProgram = program.PhaseProgram
TokenGeometry = program.TokenGeometry

CORE_PARAM_SPECS: tuple[ParamSpec, ...] = (
    # ----- model -----
    ParamSpec('n_layers', 'model', 'Backbone layers'),
    ParamSpec('global_frac', 'model', 'Global-attention layer fraction'),
    ParamSpec('window', 'model', 'Local sliding window', 'tok'),
    ParamSpec('d_model', 'model', 'Hidden dim (d_model)'),
    ParamSpec('n_q', 'model', 'Query heads'),
    ParamSpec('n_kv', 'model', 'KV heads'),
    ParamSpec('head_dim', 'model', 'Head dim'),
    ParamSpec('n_experts', 'model', 'Routed experts'),
    ParamSpec('top_k', 'model', 'Experts per token (top-k)'),
    ParamSpec('vocab_text', 'model', 'Text vocab'),
    ParamSpec('vocab_in', 'model', 'Input-embedding vocab rows'),
    ParamSpec('head_ops', 'model', 'Model final norms + sampling (1/0)'),
    # ----- serving / sharding -----
    ParamSpec('gpus', 'serving', 'TPU TensorCore devices in slice'),
    ParamSpec('attn_tp', 'serving', 'Attention TP'),
    ParamSpec(
        'res_tok_rep',
        'serving',
        'Residual token replication (devices / token shards)',
    ),
    ParamSpec(
        'moe_tok_rep',
        'serving',
        'FFN-input token replication (devices / token shards)',
    ),
    ParamSpec('ep', 'serving', 'MoE EP (expert shards)'),
    ParamSpec('expert_tp', 'serving', 'Expert TP (expert d_ff shards)'),
    ParamSpec('vocab_tp', 'serving', 'Vocab TP'),
    ParamSpec('batch', 'serving', 'Batch (seqs / slice)'),
    ParamSpec('kv_init', 'serving', 'Initial KV context', 'tok'),
    ParamSpec('out_len', 'serving', 'Output length', 'tok'),
    ParamSpec('accepted', 'serving', 'Accepted tokens / step'),
    ParamSpec('gen_cache', 'serving', 'generate_cache_length', 'tok'),
    ParamSpec('kv_cap_includes_prompt', 'serving',
              'KV slot = prompt + generate (1/0)'),
    ParamSpec('coll_wire', 'serving', 'Collectives charge wire bytes (1/0)'),
    # ----- dtypes (bytes / element) -----
    ParamSpec('attn_w_b', 'dtype', 'Attention weight bytes', 'B'),
    ParamSpec('exp_w_b', 'dtype', 'Expert weight bytes', 'B'),
    ParamSpec('kv_b_local', 'dtype', 'Local KV bytes', 'B'),
    ParamSpec('kv_b_global', 'dtype', 'Global KV bytes', 'B'),
    ParamSpec('kv_scale_b', 'dtype', 'KV scale bytes per token per head', 'B'),
    ParamSpec('embed_b', 'dtype', 'Output embedding (unembed) bytes', 'B'),
    ParamSpec('embed_in_b', 'dtype', 'Input embedding bytes', 'B'),
    ParamSpec('coll_b', 'dtype', 'Collective payload bytes', 'B'),
    ParamSpec('dispatch_b', 'dtype', 'MoE dispatch payload bytes', 'B'),
    ParamSpec('resid_b', 'dtype', 'Residual-stream bytes', 'B'),
    ParamSpec('act_b', 'dtype', 'Activation bytes', 'B'),
    ParamSpec('router_w_b', 'dtype', 'Router weight bytes', 'B'),
    # ----- hardware (raw x derate) -----
    ParamSpec('tf_matrix_peak', 'hardware', 'Matrix peak (bf16)', 'TFLOP/s'),
    ParamSpec('compute_derate', 'hardware', 'Matrix derate'),
    ParamSpec('tf_alu_bf16_peak', 'hardware', 'ALU bf16 peak', 'TFLOP/s'),
    ParamSpec('tf_alu_fp32_peak', 'hardware', 'ALU fp32 peak', 'TFLOP/s'),
    ParamSpec('alu_derate', 'hardware', 'ALU derate'),
    ParamSpec('tf_sfu_peak', 'hardware', 'SFU peak', 'TFLOP/s'),
    ParamSpec('sfu_derate', 'hardware', 'SFU derate'),
    ParamSpec('hbm_bw_peak', 'hardware', 'HBM peak', 'GB/s'),
    ParamSpec('hbm_derate', 'hardware', 'HBM derate'),
    ParamSpec('hbm_floor_us', 'hardware', 'HBM transfer latency', 'us'),
    ParamSpec(
        'hbm_model',
        'hardware',
        'HBM model (1 = one floor per op, 2 = per operand transfer, 0 = raw)',
    ),
    ParamSpec('comm_bw_raw', 'hardware', 'Interconnect raw BW', 'GB/s'),
    ParamSpec('comm_derate', 'hardware', 'Interconnect BW derate'),
    ParamSpec('coll_floor_ns', 'hardware', 'Collective launch overhead', 'ns'),
    ParamSpec('coll_hop_ns', 'hardware', 'Interconnect hop latency', 'ns'),
    ParamSpec(
        'coll_model',
        'hardware',
        'Collective algorithm (1=ring, 2=min of TPU algos, 0=flat)',
    ),
    ParamSpec('hbm_capacity_gib', 'hardware', 'HBM capacity', 'GiB'),
    ParamSpec('hbm_reserved_gib', 'hardware', 'HBM reserved', 'GiB'),
    # ----- comm / compute overlap (see SEGMENTS) -----
    ParamSpec('overlap', 'overlap', 'Overlap efficiency, all segments (0-1)'),
    ParamSpec('overlap_layer', 'overlap',
              'Overlap: decoder layers (-1 = global)'),
    ParamSpec('overlap_embed', 'overlap', 'Overlap: embedding (-1 = global)'),
    ParamSpec('overlap_head', 'overlap', 'Overlap: head (-1 = global)'),
)

EXTENSION_PARAM_SPECS: tuple[ParamSpec, ...] = (
    # Optional serving / quantization knobs with clean defaults.
    ParamSpec('attn_cp',
              'serving',
              'Attention CP (KV-sequence shards)',
              default=1.0),
    ParamSpec('imbalance',
              'serving',
              'MoE imbalance (max / mean rows per device)',
              default=1.0),
    ParamSpec('exp_scale_b', 'dtype', 'Expert scale bytes', 'B', default=0.0),
    ParamSpec('subchannel', 'dtype', 'Expert subchannel size', default=0.0),
    # Low-precision matrix peaks.
    ParamSpec('tf_matrix_fp8_peak',
              'hardware',
              'Matrix fp8 peak',
              'TFLOP/s',
              default=2057.5),
    ParamSpec('tf_matrix_int8_peak',
              'hardware',
              'Matrix int8 peak',
              'TFLOP/s',
              default=1028.75),
    ParamSpec('tf_matrix_int4_peak',
              'hardware',
              'Matrix int4 peak',
              'TFLOP/s',
              default=1028.75),
    ParamSpec('tf_matrix_fp4_peak',
              'hardware',
              'Matrix fp4 peak',
              'TFLOP/s',
              default=1028.75),
    # TPU two-tier interconnect (`hw_config.TpuLinks`).
    ParamSpec('tpu_cores_per_chip',
              'hardware',
              'TPU TensorCores per chip',
              default=1.0),
    ParamSpec('tpu_mesh_x',
              'hardware',
              'TPU chip mesh X (0 = auto balanced torus)',
              default=0.0),
    ParamSpec('tpu_mesh_y',
              'hardware',
              'TPU chip mesh Y (0 = auto balanced torus)',
              default=0.0),
    ParamSpec('tpu_mesh_z',
              'hardware',
              'TPU chip mesh Z (0 = auto balanced torus)',
              default=0.0),
    ParamSpec('ici_core_bw_raw',
              'hardware',
              'TPU core-to-core link raw BW (same chip)',
              'GB/s',
              default=0.0),
    ParamSpec('ici_core_derate',
              'hardware',
              'TPU core-to-core link derate',
              default=1.0),
    ParamSpec('ici_core_hop_ns',
              'hardware',
              'TPU core-to-core latency',
              'ns',
              default=0.0),
    ParamSpec('ici_chip_bw_raw',
              'hardware',
              'TPU ICI raw BW per chip-to-chip link',
              'GB/s',
              default=0.0),
    ParamSpec('ici_chip_derate',
              'hardware',
              'TPU ICI link derate',
              default=1.0),
    ParamSpec('ici_chip_hop_ns',
              'hardware',
              'TPU neighbour-chip ICI latency',
              'ns',
              default=0.0),
    ParamSpec('ici_extra_hop_ns',
              'hardware',
              'TPU ICI latency per further hop',
              'ns',
              default=0.0),
    ParamSpec('ici_links_per_pair',
              'hardware',
              'TPU ICI links between neighbouring chips',
              default=1.0),
)

PARAM_SPECS: tuple[ParamSpec, ...] = CORE_PARAM_SPECS + EXTENSION_PARAM_SPECS
CORE_PARAM_NAMES: tuple[str, ...] = tuple(p.name for p in CORE_PARAM_SPECS)


def with_default_params(params: Mapping[str, float]) -> dict[str, float]:
    """Validates `CORE_PARAM_NAMES` and fills defaults for `EXTENSION_PARAM_SPECS`."""
    missing = set(CORE_PARAM_NAMES) - set(params)
    if missing:
        raise KeyError(f'Missing params: {sorted(missing)}')
    env = {k: float(params[k]) for k in CORE_PARAM_NAMES}
    dyn_defaults: dict[str, float] = {
        'attn_cp': 1.0,
        'imbalance': 1.0,
        'exp_scale_b': 0.0,
        'subchannel': 0.0,
        'tf_matrix_fp8_peak': env['tf_matrix_peak'] * 2.0,
        'tf_matrix_int8_peak': env['tf_matrix_peak'],
        'tf_matrix_int4_peak': env['tf_matrix_peak'],
        'tf_matrix_fp4_peak': env['tf_matrix_peak'],
        'tpu_cores_per_chip': 1.0,
        'tpu_mesh_x': 0.0,
        'tpu_mesh_y': 0.0,
        'tpu_mesh_z': 0.0,
        'ici_core_bw_raw': 0.0,
        'ici_core_derate': 1.0,
        'ici_core_hop_ns': 0.0,
        'ici_chip_bw_raw': 0.0,
        'ici_chip_derate': 1.0,
        'ici_chip_hop_ns': 0.0,
        'ici_extra_hop_ns': 0.0,
        'ici_links_per_pair': 1.0,
    }
    for spec in EXTENSION_PARAM_SPECS:
        if spec.name in params:
            env[spec.name] = float(params[spec.name])
        else:
            env[spec.name] = dyn_defaults[spec.name]
    for name, value in params.items():
        env.setdefault(name, float(value))
    return env


def build_derived(
    token_geometry: TokenGeometry | None = None,
) -> tuple[tuple[str, str], ...]:
    """Builds the ordered `(name, expr)` `DERIVED` tuple for a `PhaseProgram`."""
    tg = token_geometry or TokenGeometry.for_phase('decode')
    return (
        # Effective hardware rates.
        ('tf_matrix', 'tf_matrix_peak * compute_derate'),
        ('tf_matrix_fp8', 'tf_matrix_fp8_peak * compute_derate'),
        ('tf_matrix_int8', 'tf_matrix_int8_peak * compute_derate'),
        ('tf_matrix_int4', 'tf_matrix_int4_peak * compute_derate'),
        ('tf_matrix_fp4', 'tf_matrix_fp4_peak * compute_derate'),
        ('tf_alu_bf16', 'tf_alu_bf16_peak * alu_derate'),
        ('tf_alu_fp32', 'tf_alu_fp32_peak * alu_derate'),
        ('tf_sfu', 'tf_sfu_peak * sfu_derate'),
        ('hbm_bw', 'hbm_bw_peak * hbm_derate'),
        ('comm_bw', 'comm_bw_raw * comm_derate'),
        ('floor_ms', 'hbm_floor_us / 1000'),
        ('coll_ms', 'coll_floor_ns / 1e6'),
        # Serving geometry.
        ('attn_dp', 'gpus / (attn_tp * attn_cp)'),
        ('ver_tok', tg.q_tokens_per_seq_expr),
        ('tok_slice', f'{tg.batch_expr} * ver_tok'),
        ('seqs_gpu', 'batch / attn_dp'),
        ('attn_tok_gpu', 'tok_slice / attn_dp'),
        ('exp_gpu', 'n_experts / ep'),
        ('tok_gpu', 'tok_slice * res_tok_rep / gpus'),
        ('moe_tok_gpu', 'tok_slice * moe_tok_rep / gpus'),
        # Architecture.
        ('n_global', 'ROUND(global_frac * n_layers)'),
        ('n_local', 'n_layers - n_global'),
        ('q_proj', 'n_q * head_dim'),
        ('kv_proj', 'n_kv * head_dim'),
        ('o_proj', 'n_q * head_dim'),
        # KV cache geometry.
        ('kv_cap_global', 'gen_cache + IF(kv_cap_includes_prompt, kv_init, 0)'
         ),
        (
            'kv_cap_local',
            'MIN(gen_cache + IF(kv_cap_includes_prompt, kv_init, 0), window)',
        ),
        ('kv_first', tg.kv_first_expr),
        ('kv_last', tg.kv_last_expr),
        ('kv_mean', tg.kv_mean_expr),
        (
            'exp_bytes_per_p',
            ('IF(subchannel > 0, exp_w_b + exp_scale_b / MAX(subchannel, 1),'
             ' exp_w_b)'),
        ),
        # Base memory terms (overridden by `hf_blocks.DERIVED` where needed).
        (
            'mem_embed',
            ('(vocab_in * embed_in_b + vocab_text * embed_b) * d_model /'
             ' vocab_tp / 1e9'),
        ),
        (
            'hbm_avail',
            '(hbm_capacity_gib - hbm_reserved_gib) * 1073741824 / 1e9',
        ),
    )


DERIVED: tuple[tuple[str, str], ...] = build_derived()

CATEGORIES = (
    ('attn', 'Attention'),
    ('gdn', 'Linear attention'),
    ('mhc', 'Hyper-Connections (mHC)'),
    ('moe', 'MoE'),
    ('mlp', 'Dense MLP'),
    ('once', 'Embed & head'),
    ('samp', 'Sampling'),
)


@dataclasses.dataclass(frozen=True)
class CollectiveCost:
    key: str
    kind: str
    count: float
    nbytes: float
    t_ms: float


@dataclasses.dataclass
class OpResult:
    """Evaluated roofline cost for one operation row."""

    key: str
    category: str
    label: str
    count: float
    flops_each: float
    bytes_each: float
    t_compute_ms: float
    t_memory_ms: float
    t_ms: float
    bound: str
    collectives: list[CollectiveCost] = dataclasses.field(default_factory=list)


SEGMENTS: tuple[tuple[str, str, str], ...] = (
    ('layer', 'Decoder layers', 'overlap_layer'),
    ('embed', 'Embedding', 'overlap_embed'),
    ('head', 'Head (prelogit, unembed, sampling)', 'overlap_head'),
)
_EMBED_OPS = ('emb', )
_HEAD_OPS = ('final_norm', 'prelogit', 'unembed')


def segment_of(op: OpSpec) -> str:
    """Overlap segment of a roofline row."""
    if op.segment:
        return op.segment
    if op.category in ('attn', 'gdn', 'moe', 'mlp', 'mhc'):
        return 'layer'
    if op.category == 'samp':
        return 'head'
    if op.key in _EMBED_OPS:
        return 'embed'
    if op.key in _HEAD_OPS:
        return 'head'
    raise ValueError(f'roofline row {op.key} has no overlap segment')


SHARDING_KEYS = (
    'attn_tp',
    'attn_cp',
    'ep',
    'expert_tp',
    'vocab_tp',
)


def _check_redefinitions(
    base: Sequence[tuple[str, str]],
    extra: Sequence[tuple[str, str]],
) -> None:
    """Rejects `extra` derived entries that would leave stale values behind."""
    redefined = {n for n, _ in extra} & {n for n, _ in base}
    extra_names = {n for n, _ in extra}
    for name, e in base:
        stale = expr.names_in(e) & redefined
        if stale and name not in extra_names:
            raise ValueError(
                f'derived {name!r} uses {sorted(stale)}, which the family'
                f' redefines; redefine {name!r} too')
    position = {n: i for i, (n, _) in enumerate(extra)}
    for i, (name, e) in enumerate(extra):
        late = sorted(m for m in expr.names_in(e) & redefined
                      if position[m] > i)
        if late:
            raise ValueError(
                f'derived {name!r} uses {late} before redefining them')


def build_phase_program(
    params: Mapping[str, float],
    collectives: Sequence[collective_cost.CollectiveSpec],
    *,
    phase: program.PhaseKind = 'decode',
    family: str = 'hf_llm',
    config_name: str = '',
    provenance: Mapping[str, str] | None = None,
    hardware: hw_config.HardwareSpec | None = None,
    token_geometry: TokenGeometry | None = None,
    blocks: Sequence[program.SemanticBlock],
    attention_pattern: Sequence[str] = (),
    warnings: Sequence[str] = (),
    extra_derived: Sequence[tuple[str, str]] = (),
    extra_param_specs: Sequence[ParamSpec] = (),
    sharding_keys: Sequence[str] = SHARDING_KEYS,
) -> PhaseProgram:
    """Constructs a self-contained `PhaseProgram` from parameters and blocks."""
    full_params = with_default_params(params)
    tg = token_geometry or TokenGeometry.for_phase(phase)
    mounted = tuple(blocks)
    ops, categories, memory_rows = program.assemble_ops_and_memory(mounted)
    base_derived = build_derived(tg)
    _check_redefinitions(base_derived, extra_derived)
    derived = base_derived + tuple(extra_derived)
    op_seg = {op.key: segment_of(op) for op in ops}
    layer_kinds = tuple(k.lower() for k in attention_pattern)
    if not layer_kinds:
        n_layers = max(1, round(full_params['n_layers']))
        n_global = round(full_params['global_frac'] * n_layers)
        layer_kinds = tuple(['local'] * (n_layers - n_global) +
                            ['global'] * n_global)
    return PhaseProgram(
        phase=phase,
        family=family,
        config_name=config_name,
        token_geometry=tg,
        blocks=mounted,
        param_specs=PARAM_SPECS + tuple(extra_param_specs),
        derived=derived,
        ops=ops,
        categories=categories,
        memory_rows=memory_rows,
        segments=SEGMENTS,
        op_segment=op_seg,
        collectives=tuple(collectives),
        sharding_keys=tuple(sharding_keys),
        params=full_params,
        provenance=dict(provenance or {}),
        hardware=hardware or hw_config.TPU7X,
        layer_kinds=layer_kinds,
        warnings=list(warnings),
    )


def overlap_alpha(env: Mapping[str, float], seg_param: str) -> float:
    """Segment overlap efficiency: its override if >= 0, else the global one."""
    v = env[seg_param]
    a = env['overlap'] if v < 0 else v
    return min(max(a, 0.0), 1.0)


@dataclasses.dataclass(frozen=True)
class SegmentOverlap:
    """Overlap breakdown for one decode-step segment."""

    key: str
    label: str
    compute_ms: float
    comm_ms: float
    alpha: float

    @property
    def hideable_ms(self) -> float:
        return min(self.compute_ms, self.comm_ms)

    @property
    def hidden_ms(self) -> float:
        return self.alpha * self.hideable_ms


@dataclasses.dataclass
class RooflineResult:
    """Per-op results at three KV lengths; step times include overlap."""

    env: dict[str, float]
    ops_first: list[OpResult]
    ops_last: list[OpResult]
    ops_mean: list[OpResult]
    program: PhaseProgram

    def serial_ms(self, which: str = 'mean') -> float:
        """Sum of every row (no comm / compute overlap)."""
        return sum(o.t_ms for o in getattr(self, f'ops_{which}'))

    def segments(self, which: str = 'mean') -> list[SegmentOverlap]:
        """Returns per-segment compute, collective, and hidden times."""
        ops: list[OpResult] = getattr(self, f'ops_{which}')
        op_seg = self.program.op_segment
        comm_keys = frozenset(op.key for op in self.program.ops
                              if op.mode == 'comm')
        out = []
        for key, label, param in SEGMENTS:
            mine = [o for o in ops if op_seg.get(o.key, 'layer') == key]
            comm = sum(o.t_ms for o in mine if o.key in comm_keys)
            compute = sum(o.t_ms for o in mine if o.key not in comm_keys)
            out.append(
                SegmentOverlap(key, label, compute, comm,
                               overlap_alpha(self.env, param)))
        return out

    def hidden_ms(self, which: str = 'mean') -> float:
        return sum(s.hidden_ms for s in self.segments(which))

    def step_ms(self, which: str = 'mean') -> float:
        """Roofline step: serial minus the comm hidden behind compute."""
        return self.serial_ms(which) - self.hidden_ms(which)

    def overlapped_step_ms(self, which: str = 'mean') -> float:
        """Full compute/collective overlap lower bound (alpha = 1.0 per segment)."""
        return sum(max(s.compute_ms, s.comm_ms) for s in self.segments(which))


def _price_single(
    op: OpSpec,
    count: float,
    flops: float,
    nbytes: float,
    env: Mapping[str, float],
) -> tuple[float, float, float, str]:
    """Prices `(count, flops, nbytes)` for a non-collective op."""
    if count <= 0:
        return 0.0, 0.0, 0.0, 'fused'
    t_comp = count * flops / env[op.pipe] / 1e9 if env[op.pipe] > 0 else 0.0
    t_bw = count * nbytes / env[op.bw] / 1e6
    if (env['hbm_model'] and env['floor_ms'] > 0
            and (nbytes > 0 or op.mode == 'floor')):
        n = expr.evaluate(op.transfers, env) if env['hbm_model'] >= 2 else 1.0
        per = nbytes / n / env[op.bw] / 1e6
        t_mem = count * n * math.sqrt(env['floor_ms']**2 + per**2)
        latency_bound = env['floor_ms'] > per
    elif op.mode == 'floor':
        t_mem = count * max(nbytes / env[op.bw] / 1e6, env['floor_ms'])
        latency_bound = t_mem > t_bw * 1.000001
    else:
        t_mem = t_bw
        latency_bound = False
    t = max(t_comp, t_mem)
    if t_comp > t_mem:
        bound = op.compute_label
    elif latency_bound:
        bound = 'latency floor'
    else:
        bound = 'HBM BW'
    return t_comp, t_mem, t, bound


def is_tpu_chip_only(
    c: collective_cost.CollectiveSpec,
    g: int,
    env: Mapping[str, float],
) -> bool:
    """Returns True when all `g` collective peers sit on distinct physical chips.

    True for cross-DP EP subgroups (`g = ep // attn_tp`) on multi-core TPU chips
    when `attn_tp >= cores_per_chip` already owns the intra-chip D2D axis. False
    for full-EP collectives (`g == ep`, e.g. `RaggedAllToAll` across all devices)
    that span both cores of every chip.
    """
    cores = round(env.get('tpu_cores_per_chip', 0.0))
    if cores <= 1 or 'ep' not in c.axes or 'tp' in c.axes:
        return False
    if env.get('attn_tp', 1.0) < cores:
        return False
    ep = round(env.get('ep', 0.0))
    return g > 0 and ep > 0 and g * cores <= ep


def _price(
    op: OpSpec,
    env: Mapping[str, float],
    collectives: Sequence[collective_cost.CollectiveSpec],
) -> OpResult:
    """Prices one roofline row."""
    n_kv_layers = env['n_local'] + env['n_global']
    label = op.label.format(**env, n_kv_layers=n_kv_layers)
    if op.mode == 'comm':
        mine = [c for c in collectives if c.row == op.key]
        count = 0.0
        t_mem = 0.0
        total_bytes = 0.0
        details: list[CollectiveCost] = []
        for c in mine:
            n = expr.evaluate(c.count, env)
            if c.what_if and n <= 0:
                continue
            b = expr.evaluate(c.payload, env)
            g = (max(0, round(expr.evaluate(c.group_expr, env)))
                 if c.group_expr else c.group_size)
            chip_only = is_tpu_chip_only(c, g, env)
            t = n * collective_cost.call_ms(
                c.kind, b, g, env, chip_only=chip_only)
            count += n
            total_bytes += n * b
            t_mem += t
            details.append(CollectiveCost(c.key, c.kind, n, b, t))
        return OpResult(
            op.key,
            op.category,
            label,
            count,
            0.0,
            total_bytes / count if count else 0.0,
            0.0,
            t_mem,
            t_mem,
            'comm' if count else 'fused',
            details,
        )

    count = expr.evaluate(op.count, env)
    flops = expr.evaluate(op.flops, env)
    nbytes = expr.evaluate(op.nbytes, env)
    t_comp, t_mem, t, bound = _price_single(op, count, flops, nbytes, env)
    return OpResult(op.key, op.category, label, count, flops, nbytes, t_comp,
                    t_mem, t, bound)


def evaluate(
    params_or_program: Mapping[str, float] | PhaseProgram,
    collectives: Sequence[collective_cost.CollectiveSpec] = (),
    *,
    program: PhaseProgram | None = None,
) -> RooflineResult:
    """Evaluates the roofline at the first, last, and mean KV length."""
    if isinstance(params_or_program, PhaseProgram):
        program = params_or_program
        params: Mapping[str, float] = program.params
        collectives = program.collectives
    else:
        if program is None:
            raise ValueError(
                'evaluate() requires a PhaseProgram (pass program=...)')
        params = params_or_program
        if not collectives:
            collectives = program.collectives

    env = with_default_params(params)
    env = expr.evaluate_all(list(program.derived), env)
    out = {}
    for which, kv in (
        ('first', env.get('kv_first', env['kv_init'])),
        ('last', env['kv_last']),
        ('mean', env['kv_mean']),
    ):
        e = dict(env, kv=kv)
        out[which] = [_price(op, e, collectives) for op in program.ops]
    return RooflineResult(env,
                          out['first'],
                          out['last'],
                          out['mean'],
                          program=program)


def summary(result: RooflineResult) -> dict[str, float]:
    """Headline roofline numbers, overlap included."""
    env = result.env
    first, last, mean = (result.step_ms(w) for w in ('first', 'last', 'mean'))
    steps = env['out_len'] / env['accepted']
    return {
        'step_ms_first':
        first,
        'step_ms_last':
        last,
        'step_ms_mean':
        mean,
        'step_ms_mean_serial':
        result.serial_ms('mean'),
        'overlap_hidden_ms_mean':
        result.hidden_ms('mean'),
        'per_user_tok_s':
        env['accepted'] / (mean / 1000),
        'per_gpu_tok_s':
        (env['batch'] * env['accepted'] / (mean / 1000) / env['gpus']),
        'slice_tok_s':
        env['batch'] * env['accepted'] / (mean / 1000),
        'decode_steps':
        steps,
        'decode_latency_s': (first + last) / 2 * steps / 1000,
        'mem_total_gb':
        env['mem_total'],
        'hbm_avail_gb':
        env['hbm_avail'],
        'total_params':
        env['total_p'],
        'activated_params':
        env['act_p'],
    }


def _is_pos_int(x: float) -> bool:
    return math.isfinite(x) and x >= 1 and abs(x - round(x)) < 1e-9


def _divides(n: float, d: float) -> bool:
    return _is_pos_int(n) and _is_pos_int(d) and round(n) % round(d) == 0


def _divisors(n: int) -> list[int]:
    if n < 1:
        return []
    return [d for d in range(1, n + 1) if n % d == 0]


def _allows_kv_replication(program: program.PhaseProgram | None, ) -> bool:
    """Whether the model family replicates KV heads when `attn_tp > n_kv`."""
    return program is not None and program.family == 'hf_llm'


def validate_sharding(
    env: Mapping[str, float],
    program: program.PhaseProgram | None = None,
) -> list[tuple[str, str]]:
    """Checks physical mesh & head/expert divisibility constraints on `env`."""
    errs: list[tuple[str, str]] = []
    allow_kv_rep = _allows_kv_replication(program)
    gpus = env['gpus']
    if not _is_pos_int(gpus):
        errs.append(
            ('gpus', f'Devices ({gpus:g}) must be a positive integer.'))
        return errs
    for k, label in (
        ('attn_tp', 'Attention TP'),
        ('attn_cp', 'Attention CP'),
        ('ep', 'MoE EP'),
        ('expert_tp', 'Expert TP'),
        ('vocab_tp', 'Vocab TP'),
    ):
        if not _is_pos_int(env[k]):
            errs.append(
                (k, f'{label} ({env[k]:g}) must be a positive integer.'))

    tp, cp = env['attn_tp'], env['attn_cp']
    if _is_pos_int(tp) and _is_pos_int(cp):
        if tp * cp > gpus:
            errs.append((
                'attn_tp',
                (f'Attention TP ({tp:g}) x CP ({cp:g}) = {tp * cp:g} exceeds'
                 f' devices ({gpus:g}).'),
            ))
        elif not _divides(gpus, tp * cp):
            errs.append((
                'attn_tp',
                (f'Devices ({gpus:g}) must be divisible by Attention TP x CP'
                 f' ({tp * cp:g}); attn_dp = {gpus / (tp * cp):.2f} is'
                 ' fractional.'),
            ))
        else:
            dp = round(gpus) // round(tp * cp)
            if not _divides(env['batch'], dp):
                errs.append((
                    'batch',
                    (f'Batch ({env["batch"]:g}) must be a multiple of Attention'
                     f' DP ({dp} = {gpus:g} / ({tp:g} x {cp:g})).'),
                ))
        if not _divides(env['n_q'], tp):
            errs.append((
                'attn_tp',
                (f'Query heads n_q ({env["n_q"]:g}) must be divisible by'
                 f' Attention TP ({tp:g}).'),
            ))
        kv_ok = _divides(env['n_kv'], tp) or (allow_kv_rep
                                              and _divides(tp, env['n_kv']))
        if not kv_ok:
            errs.append((
                'attn_tp',
                (f'KV heads n_kv ({env["n_kv"]:g}) must be divisible by'
                 f' Attention TP ({tp:g}).'),
            ))
        if allow_kv_rep:
            for hk, hlabel in (
                ('gdn_k_heads', 'GDN key heads'),
                ('gdn_v_heads', 'GDN value heads'),
                ('kda_heads', 'KDA linear-attention heads'),
            ):
                if hk in env and env[hk] > 0 and not _divides(env[hk], tp):
                    errs.append((
                        'attn_tp',
                        (f'{hlabel} {hk} ({env[hk]:g}) must be divisible by'
                         f' Attention TP ({tp:g}).'),
                    ))

    ep, etp = env['ep'], env['expert_tp']
    if _is_pos_int(ep) and _is_pos_int(etp):
        if ep * etp > gpus:
            errs.append((
                'ep',
                (f'MoE EP ({ep:g}) x Expert TP ({etp:g}) = {ep * etp:g} exceeds'
                 f' devices ({gpus:g}).'),
            ))
        elif not _divides(gpus, ep * etp):
            errs.append((
                'ep',
                (f'Devices ({gpus:g}) must be divisible by MoE EP x Expert TP'
                 f' ({ep * etp:g}).'),
            ))
        if env['n_experts'] > 0 and not _divides(env['n_experts'], ep):
            errs.append((
                'ep',
                (f'Routed experts n_experts ({env["n_experts"]:g}) must be'
                 f' divisible by MoE EP ({ep:g}).'),
            ))

    vtp = env['vocab_tp']
    if _is_pos_int(vtp):
        if vtp > gpus:
            errs.append(('vocab_tp',
                         f'Vocab TP ({vtp:g}) exceeds devices ({gpus:g}).'))
        elif not _divides(gpus, vtp):
            errs.append((
                'vocab_tp',
                f'Devices ({gpus:g}) must be divisible by Vocab TP ({vtp:g}).',
            ))
    return errs


MAX_BATCH_SEARCH = 65536


def max_batch_fit(
    params: Mapping[str, float],
    program: program.PhaseProgram | None = None,
) -> float:
    """Largest batch size whose memory fits in HBM."""
    base = with_default_params(params)
    derived = list(program.derived) if program is not None else list(DERIVED)
    dp_value = expr.evaluate_all(derived, dict(base))['attn_dp']
    if not _is_pos_int(dp_value):
        return 0.0
    dp = round(dp_value)

    def fits(b: int) -> bool:
        env = expr.evaluate_all(derived, dict(base, batch=float(b)))
        return env['mem_total'] <= env['hbm_avail']

    if not fits(dp):
        return 0.0
    b = dp
    while 2 * b <= MAX_BATCH_SEARCH and fits(2 * b):
        b *= 2
    return float(b)


@dataclasses.dataclass(frozen=True)
class SteadyStateE2E:
    """Steady-state chunked-prefill + decode throughput on a serving slice."""

    label: str
    tp: int
    dp: int
    concurrency: int
    n_dec_per_copy: float
    prefill_tokens_per_mix: float
    mixed_step_frac: float
    saturated: bool
    t_mix_ms: float
    t_dec_ms: float
    t_avg_ms: float
    output_tok_s: float
    per_device_output_tok_s: float
    per_user_tok_s: float
    mem_gb: float
    hbm_avail_gb: float
    fits_hbm: bool
    ep: int = 1
    expert_tp: int = 1
    ttft_ms: float = 0.0
    itl_ms: float = 0.0
    pf_steps_per_req: int = 0
    max_num_seqs: int | None = None
    mtp_tokens: int = 0
    mtp_acceptance_rate: float = 0.0
    mtp_tokens_per_step: float = 1.0
    overlapped_t_avg_ms: float = 0.0
    overlapped_output_tok_s: float = 0.0
    l0_sol_output_tok_s: float = 0.0


def _mtp_draft_step_ms(dec_res: RooflineResult, which: str) -> float:
    """Estimates one lightweight MTP draft step (1 backbone layer + LM head)."""
    n_layers = max(1.0, dec_res.env.get('n_layers', 1.0))
    ops: list[OpResult] = getattr(dec_res, f'ops_{which}')
    op_seg = dec_res.program.op_segment
    layer_ms = sum(o.t_ms for o in ops
                   if op_seg.get(o.key, 'layer') == 'layer')
    head_ms = sum(o.t_ms for o in ops if op_seg.get(o.key, 'layer') == 'head')
    return layer_ms / n_layers + head_ms


def steady_state_e2e(
    decode_program: program.PhaseProgram,
    prefill_program: program.PhaseProgram,
    *,
    concurrency: int | None = None,
    chunk_budget: int | None = None,
    isl: int | None = None,
    osl: int | None = None,
    which: str = 'mean',
    overrides: Mapping[str, float] | None = None,
    max_num_seqs: int | None = None,
    mtp_tokens: int = 0,
    mtp_acceptance_rate: float = 0.0,
) -> SteadyStateE2E:
    """Combines mixed-prefill and decode rooflines into steady-state output tok/s."""
    ov = dict(overrides or {})
    dec_base = dict(decode_program.params, **ov)
    pf_base = dict(prefill_program.params, **ov)
    gpus = round(dec_base['gpus'])
    tp = round(dec_base['attn_tp'])
    cp = round(dec_base.get('attn_cp', 1.0))
    if gpus < 1 or tp < 1 or cp < 1 or gpus % (tp * cp):
        raise ValueError(
            f'Invalid slice sharding: gpus={gpus}, attn_tp={tp}, attn_cp={cp}')
    dp = gpus // (tp * cp)
    conc = round(concurrency if concurrency is not None else dec_base['batch'])
    c_budget = round(chunk_budget if chunk_budget is not None else pf_base.
                     get('prefill_tokens', 2048.0))
    prompt_len = round(isl if isl is not None else dec_base['kv_init'])
    out_len = round(osl if osl is not None else dec_base['out_len'])
    if conc < 1 or c_budget < 2 or prompt_len < 1 or out_len < 1:
        raise ValueError(
            f'Expected positive concurrency={conc}, chunk_budget={c_budget},'
            f' isl={prompt_len}, osl={out_len}')
    if max_num_seqs is not None and max_num_seqs < 1:
        raise ValueError(f'Expected max_num_seqs >= 1, got {max_num_seqs}')
    if mtp_tokens < 0:
        raise ValueError(f'Expected mtp_tokens >= 0, got {mtp_tokens}')
    if not (0.0 <= mtp_acceptance_rate <= 1.0):
        raise ValueError(
            f'Expected mtp_acceptance_rate in [0, 1], got {mtp_acceptance_rate}'
        )

    c_rep = (min(conc / dp, float(max_num_seqs))
             if max_num_seqs is not None else conc / dp)
    resident_conc = c_rep * dp
    gain = (1.0 + sum(mtp_acceptance_rate**k for k in range(1, mtp_tokens + 1))
            if mtp_tokens > 0 and mtp_acceptance_rate > 0.0 else 1.0)
    verify_mult = (1 + mtp_tokens) if mtp_tokens > 0 else 1
    decode_tokens_per_req = max(out_len - 1, 1)
    decode_steps_per_req = decode_tokens_per_req / gain
    ratio_per_step = prompt_len / decode_steps_per_req

    n_dec_cap = c_budget / (verify_mult + ratio_per_step)
    n_dec = min(c_rep, n_dec_cap)
    pf_steps_per_req = 1
    saturated = False
    for _ in range(4):
        avail_pf = max(c_budget - min(n_dec * verify_mult, c_budget - 1.0),
                       1.0)
        pf_steps_per_req = math.ceil(prompt_len / avail_pf)
        n_dec_unsat = (c_rep * decode_steps_per_req /
                       (decode_steps_per_req + pf_steps_per_req))
        saturated = n_dec_unsat >= n_dec_cap
        n_dec = n_dec_cap if saturated else n_dec_unsat
    p_tok = max(c_budget - n_dec * verify_mult, 1.0)
    f_mix = 1.0 if saturated else min(1.0, (n_dec * ratio_per_step) / p_tok)

    dec_params = dict(
        dec_base,
        batch=float(resident_conc),
        kv_init=float(prompt_len),
        out_len=float(out_len),
        gen_cache=float(out_len),
    )
    if 'active_seqs' in dec_params:
        dec_params['active_seqs'] = float(n_dec * dp)
    if 'decode_tokens' in dec_params:
        dec_params['decode_tokens'] = float(n_dec * verify_mult)

    pf_params = dict(
        pf_base,
        batch=float(resident_conc),
        kv_init=float(prompt_len),
        out_len=float(out_len),
        gen_cache=float(out_len),
        prefill_tokens=float(p_tok),
        decode_seqs=float(n_dec * verify_mult),
        decode_kv=float(prompt_len + out_len / 2.0),
        head_seqs=float(max(n_dec * verify_mult, 1.0)),
    )

    dec_res = evaluate(dec_params,
                       decode_program.collectives,
                       program=decode_program)
    pf_res = evaluate(pf_params,
                      prefill_program.collectives,
                      program=prefill_program)
    draft_ms = (mtp_tokens *
                _mtp_draft_step_ms(dec_res, which) if mtp_tokens > 0 else 0.0)
    t_dec_ms = dec_res.step_ms(which) + draft_ms
    t_mix_ms = pf_res.step_ms(which) + draft_ms
    t_avg_ms = f_mix * t_mix_ms + (1.0 - f_mix) * t_dec_ms
    ovl_dec_ms = dec_res.overlapped_step_ms(which) + draft_ms
    ovl_mix_ms = pf_res.overlapped_step_ms(which) + draft_ms
    ovl_avg_ms = f_mix * ovl_mix_ms + (1.0 - f_mix) * ovl_dec_ms

    hw_l0 = hw_config.with_clock_mode(decode_program.hardware, 'vendor_l0')
    l0_hw_params = {
        k: v
        for k, v in hw_l0.to_params().items()
        if k not in ('tpu_mesh_x', 'tpu_mesh_y', 'tpu_mesh_z')
    }
    l0_dec_res = evaluate(
        {
            **dec_params,
            **l0_hw_params
        },
        decode_program.collectives,
        program=decode_program,
    )
    l0_pf_res = evaluate(
        {
            **pf_params,
            **l0_hw_params
        },
        prefill_program.collectives,
        program=prefill_program,
    )
    l0_draft_ms = (mtp_tokens * _mtp_draft_step_ms(l0_dec_res, which)
                   if mtp_tokens > 0 else 0.0)
    l0_avg_ms = f_mix * (l0_pf_res.overlapped_step_ms(which) + l0_draft_ms) + (
        1.0 - f_mix) * (l0_dec_res.overlapped_step_ms(which) + l0_draft_ms)

    first_tok_factor = out_len / float(decode_tokens_per_req)
    toks_per_step_slice = dp * n_dec * gain * first_tok_factor
    output_tok_s = toks_per_step_slice / (t_avg_ms / 1000.0)
    overlapped_output_tok_s = (toks_per_step_slice / (ovl_avg_ms / 1000.0)
                               if ovl_avg_ms > 0.0 else 0.0)
    l0_sol_output_tok_s = (toks_per_step_slice /
                           (l0_avg_ms / 1000.0) if l0_avg_ms > 0.0 else 0.0)
    ttft_ms = pf_steps_per_req * t_mix_ms
    itl_ms = t_avg_ms / gain
    mem_gb = max(dec_res.env['mem_total'], pf_res.env['mem_total'])
    hbm_avail_gb = dec_res.env['hbm_avail']
    ep = round(dec_base.get('ep', 1.0))
    etp = round(dec_base.get('expert_tp', 1.0))
    has_moe = dec_base.get('n_experts', 0.0) > 0.0
    if has_moe:
        lbl = (f'TP{tp}xDP{dp}·EP{ep}'
               if etp == 1 else f'TP{tp}xDP{dp}·EP{ep}xETP{etp}')
    else:
        lbl = f'TP{tp}xDP{dp}'
    return SteadyStateE2E(
        label=lbl,
        tp=tp,
        dp=dp,
        concurrency=conc,
        n_dec_per_copy=n_dec,
        prefill_tokens_per_mix=p_tok,
        mixed_step_frac=f_mix,
        saturated=saturated,
        t_mix_ms=t_mix_ms,
        t_dec_ms=t_dec_ms,
        t_avg_ms=t_avg_ms,
        output_tok_s=output_tok_s,
        per_device_output_tok_s=output_tok_s / gpus,
        per_user_tok_s=1000.0 / itl_ms,
        mem_gb=mem_gb,
        hbm_avail_gb=hbm_avail_gb,
        fits_hbm=mem_gb <= hbm_avail_gb,
        ep=ep,
        expert_tp=etp,
        ttft_ms=ttft_ms,
        itl_ms=itl_ms,
        pf_steps_per_req=pf_steps_per_req,
        max_num_seqs=max_num_seqs,
        mtp_tokens=mtp_tokens,
        mtp_acceptance_rate=mtp_acceptance_rate,
        mtp_tokens_per_step=gain,
        overlapped_t_avg_ms=ovl_avg_ms,
        overlapped_output_tok_s=overlapped_output_tok_s,
        l0_sol_output_tok_s=l0_sol_output_tok_s,
    )


def e2e_sharding_sweep(
    decode_program: program.PhaseProgram,
    prefill_program: program.PhaseProgram,
    *,
    concurrency: int | None = None,
    chunk_budget: int | None = None,
    isl: int | None = None,
    osl: int | None = None,
    which: str = 'mean',
    max_num_seqs: int | None = None,
    mtp_tokens: int = 0,
    mtp_acceptance_rate: float = 0.0,
) -> list[SteadyStateE2E]:
    """Sweeps valid (TP x DP [x EP x ETP]) partitions under steady-state E2E."""
    gpus = round(decode_program.params['gpus'])
    is_vllm_rep = _allows_kv_replication(decode_program)
    n_exp = round(decode_program.params.get('n_experts', 0.0))
    conc = round(concurrency if concurrency is not None else decode_program.
                 params['batch'])
    results: list[SteadyStateE2E] = []
    seen: set[tuple[int, int, int]] = set()
    for tp in _divisors(gpus):
        if n_exp > 0:
            ep_etp_cands: list[tuple[int, int]] = [(1, tp)]
            if tp > 1 and n_exp % tp == 0:
                ep_etp_cands.append((tp, 1))
            if gpus > tp and n_exp % gpus == 0:
                ep_etp_cands.append((gpus, 1))
        else:
            ep_etp_cands = [(1, 1)]
        for ep, etp in ep_etp_cands:
            key = (tp, ep, etp)
            if key in seen:
                continue
            seen.add(key)
            ov: dict[str, float] = {
                'attn_tp': float(tp),
                'attn_cp': 1.0,
                'ep': float(ep),
                'expert_tp': float(etp),
                'batch': float(conc),
            }
            if is_vllm_rep:
                ov['vocab_tp'] = float(tp)
                ov['res_tok_rep'] = float(tp)
                ov['moe_tok_rep'] = float(tp)
            dp = gpus // tp
            val_batch = float(math.ceil(conc / dp) *
                              dp) if dp > 0 else float(conc)
            test_env = evaluate(
                {
                    **decode_program.params,
                    **ov, 'batch': val_batch
                },
                decode_program.collectives,
                program=decode_program,
            ).env
            if validate_sharding(test_env, program=decode_program):
                continue
            results.append(
                steady_state_e2e(
                    decode_program,
                    prefill_program,
                    concurrency=conc,
                    chunk_budget=chunk_budget,
                    isl=isl,
                    osl=osl,
                    which=which,
                    overrides=ov,
                    max_num_seqs=max_num_seqs,
                    mtp_tokens=mtp_tokens,
                    mtp_acceptance_rate=mtp_acceptance_rate,
                ))
    results.sort(key=lambda r: (not r.fits_hbm, -r.output_tok_s))
    return results
