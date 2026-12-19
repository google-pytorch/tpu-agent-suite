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
"""Core dataclasses for analytic_roofline components, terms, contexts, and outputs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from core.conventions import ModelingConventions

Regime = Literal["prefill", "decode", "training"]

OpKind = Literal[
    "matmul",
    "attention",
    "norm",
    "rope",
    "elementwise",
    "router",
    "optimizer",
]

TensorClass = Literal[
    "weight",  # Unavoidable in all regimes (model parameters read from HBM)
    "kv_cache",  # Unavoidable in prefill (write) and decode (read + write)
    "activation",  # Avoidable inter-kernel round-trip (DROPPED in MegaKernel unavoidable_memory)
    "activation_stash",  # Unavoidable in training when saved in HBM for backward pass
    "gradient",  # Unavoidable in training (weight/activation gradients committed to HBM)
    "optimizer_state",  # Unavoidable in training optimizer step (m, v, master weights)
    "io",  # Unavoidable step input/output tokens or image latents
]

VmemFusibleGroup = Literal["swiglu", "moe_permute"] | None
CommGroup = Literal["tp_ep", "fsdp", "dp", "cp", "pp"]
CollectiveType = Literal["AllReduce", "AllGather", "ReduceScatter", "AllToAll",
                         "P2P"]

DTYPE_BYTES: dict[str, float] = {
    "fp32": 4.0,
    "f32": 4.0,
    "tf32": 4.0,
    "int32": 4.0,
    "i32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "f16": 2.0,
    "int16": 2.0,
    "fp8": 1.0,
    "e4m3": 1.0,
    "e5m2": 1.0,
    "int8": 1.0,
    "uint8": 1.0,
    "int4": 0.5,
    "fp4": 0.5,
    "e2m1": 0.5,
}


def dtype_to_bytes(dtype: str) -> float:
    """Returns byte width per element for a canonical dtype string."""
    return DTYPE_BYTES.get(dtype.lower().strip(), 2.0)


@dataclass
class ParamItem:
    """A single model, execution, or hardware parameter entry."""

    symbol: str
    value: float | int | str
    unit: str = ""
    description: str = ""


@dataclass
class ComputeTerm:
    """A single compute sub-operation (MXU/TensorCore GEMM or VPU/Vector op)."""

    name: str
    formula: str
    pipe: str = "Peak_MXU_BF16"
    op_kind: OpKind = "matmul"
    contraction_dim_formula: str = ""
    note: str = ""
    # Populated by evaluator.evaluate_component(output, ctx)
    substituted_formula: str = ""
    flops: float = 0.0
    peak_tflops: float = 0.0
    time_ns: float = 0.0


@dataclass
class MemoryTerm:
    """A single HBM (or VMEM) memory traffic term."""

    name: str
    formula: str
    pipe: str = "BW_HBM"
    dtype: str = "bf16"
    tensor_class: TensorClass = "activation"
    op_kind: OpKind = "matmul"
    vmem_fusible_group: VmemFusibleGroup = None
    note: str = ""
    # Populated by evaluator.evaluate_component(output, ctx)
    substituted_formula: str = ""
    bytes_transferred: float = 0.0
    bw_gbs: float = 0.0
    time_ns: float = 0.0


@dataclass
class CommTerm:
    """A single collective communication operation over ICI / NVLink / DCN."""

    name: str
    collective_type: CollectiveType
    axis: str
    volume_formula: str
    pipe: str = "BW_ICI"
    comm_group: CommGroup = "tp_ep"
    dtype: str = "bf16"
    num_calls: float = 1.0
    note: str = ""
    # Populated by evaluator.evaluate_component(output, ctx)
    substituted_formula: str = ""
    raw_volume_bytes: float = 0.0
    effective_comm_bytes: float = 0.0
    bandwidth_time_ns: float = 0.0
    latency_time_ns: float = 0.0
    time_ns: float = 0.0


@dataclass(frozen=True)
class TensorRef:
    """Logical tensor consumed or produced by an OpDescriptor."""

    name: str
    size_bytes: float
    dtype: str = "bf16"
    tensor_class: TensorClass = "activation"
    is_residual: bool = False
    tile_bytes: float | None = None


@dataclass
class OpDescriptor:
    """Structured per-layer operator record for op_table / DuckDB joins."""

    operator: str
    role: Literal["op", "fused", "sub"] = "op"
    parent: str | None = None
    unit: Literal["mxu", "vpu", "collective"] = "mxu"
    flops: float = 0.0
    compute_pipe: str = "Peak_MXU_BF16"
    compute_time_ns: float = 0.0
    act_bytes: float = 0.0
    weight_read_bytes: float = 0.0
    kv_read_bytes: float = 0.0
    memory_time_ns: float = 0.0
    ici_bw_ns: float = 0.0
    ici_latency_ns: float = 0.0
    weight_resident_bytes: float = 0.0
    kv_resident_bytes: float = 0.0
    shape: dict[str, Any] | None = None
    vmem_fusible: bool = False
    comment: str = ""
    is_per_step: bool = False
    op_id: str = ""
    component_id: str = ""
    inputs: tuple[TensorRef, ...] = ()
    outputs: tuple[TensorRef, ...] = ()
    is_barrier: bool = False
    comm_axis: str | None = None
    vmem_tile_bytes: float = 0.0


@dataclass
class ComponentOutput:
    """Return type of compute_prefill, compute_decode, compute_training, and compute_component."""

    component_id: str
    name: str
    category: str
    regime: Regime
    instance_id: str = ""
    layer_count_formula: str = "1"

    # Declarative term lists returned by the component
    compute_terms: list[ComputeTerm] = field(default_factory=list)
    memory_terms: list[MemoryTerm] = field(default_factory=list)
    comm_terms: list[CommTerm] = field(default_factory=list)
    op_descriptors: list[OpDescriptor] = field(default_factory=list)

    # Optional static HBM & VMEM footprint formulas (per layer, per device)
    weight_bytes_formula: str = "0"
    kv_cache_bytes_formula: str = "0"
    activation_stash_bytes_formula: str = "0"
    vmem_peak_bytes_formula: str = "0"
    notes: list[str] = field(default_factory=list)

    # Evaluated Per-Layer Rollup (populated by evaluator.evaluate_component)
    layer_count: int = 1
    mxu_flops: float = 0.0
    vpu_flops: float = 0.0
    total_flops: float = 0.0
    total_hbm_bytes: float = 0.0
    unavoidable_hbm_bytes: float = 0.0
    total_comm_bytes: float = 0.0
    compute_time_ns: float = 0.0
    mxu_time_ns: float = 0.0
    vpu_time_ns: float = 0.0
    memory_time_ns: float = 0.0
    megakernel_memory_time_ns: float = 0.0
    tp_ep_comm_time_ns: float = 0.0
    fsdp_comm_time_ns: float = 0.0
    dp_comm_time_ns: float = 0.0
    exposed_dp_comm_time_ns: float = 0.0
    communication_time_ns: float = 0.0
    roofline_time_ns: float = 0.0
    bottleneck: str = "Compute"
    weight_bytes: float = 0.0
    kv_cache_bytes: float = 0.0
    activation_stash_bytes: float = 0.0
    vmem_peak_bytes: float = 0.0


@dataclass
class ComponentContext:
    """Execution context passed to every component's compute_* functions."""

    regime: Regime
    symbols: dict[str, float | int]
    params: dict[str, Any]
    conventions: ModelingConventions
    instance_id: str = ""
    instance_name: str = ""
    layer_count_formula: str = "1"
    weight_dtype: str = "bf16"
    weight_read_dtype: str = "bf16"
    act_dtype: str = "bf16"
    kv_dtype: str = "bf16"
    kv_write_dtype: str = "bf16"
    grad_dtype: str = "bf16"
    fsdp_ag_dtype: str = "bf16"
    fsdp_rs_dtype: str = "bf16"
    proj_compute_pipe: str = "Peak_MXU_BF16"
    routed_compute_pipe: str = "Peak_MXU_BF16"
    router_compute_pipe: str = "Peak_MXU_BF16"
    attn_compute_pipe: str = "Peak_MXU_BF16"
    av_compute_pipe: str = "Peak_MXU_BF16"
    tp_comm_pipe: str = "BW_ICI"
    dp_comm_pipe: str = "BW_ICI"
    has_sparse_mla: bool = False

    def vpu_pipe(self, dtype: str | None = None) -> str:
        """Selects FP32 VPU pipe for 32-bit ops and default BF16 VPU pipe otherwise."""
        if dtype is not None and dtype_to_bytes(dtype) >= 4.0:
            return "Peak_VPU_FP32"
        return "Peak_VPU"

    def active_tok_sym(self) -> str:
        """Returns active query-token symbol ('S_q' or 'S') for the current regime."""
        if self.regime == "decode":
            return "S_q"
        s_total = float(self.sym("S", 1.0))
        s_q_val = float(self.sym("S_q", s_total))
        kv_p = float(self.sym("kv_prefix", 0.0))
        return "S_q" if (s_q_val != s_total or kv_p > 0.0) else "S"

    def active_tok_expr(self) -> str:
        """Returns per-rank active token expression (forces PCP=1 in decode)."""
        tok_sym = self.active_tok_sym()
        if self.regime == "prefill" and float(self.sym("PCP", 1.0)) > 1.0:
            return f"({tok_sym} / PCP)"
        return tok_sym

    def cp_kv_res_div(self) -> str:
        """Returns KV residency divisor suffix (' / DCP', ' / (DCP * PCP)', or '')."""
        dcp = float(self.sym("DCP", 1.0))
        pcp = float(self.sym("PCP", 1.0)) if self.regime == "prefill" else 1.0
        ring_pcp = pcp > 1.0 and self.conventions.pcp_kv_strategy == "ring"
        div_parts: list[str] = []
        if dcp > 1.0:
            div_parts.append("DCP")
        if ring_pcp:
            div_parts.append("PCP")
        if len(div_parts) == 1:
            return f" / {div_parts[0]}"
        if div_parts:
            return f" / ({' * '.join(div_parts)})"
        return ""

    def attention_cp_collectives(
        self,
        name_prefix: str,
        kv_mult: str,
        kv_tp: str,
        d_h: str,
        kv_ring_len_expr: str = "S",
        kv_ag_len_expr: str | None = None,
    ) -> list[CommTerm]:
        """Builds DCP and PCP collectives shared by GQA and SWA components."""
        tok_sym = self.active_tok_sym()
        tok_expr = self.active_tok_expr()
        dcp = float(self.sym("DCP", 1.0))
        pcp = float(self.sym("PCP", 1.0)) if self.regime == "prefill" else 1.0
        ring_pcp = pcp > 1.0 and self.conventions.pcp_kv_strategy == "ring"
        dcp_pipe = str(self.param("dcp_comm_pipe", "BW_ICI"))
        pcp_pipe = str(self.param("pcp_comm_pipe", "BW_ICI"))
        cp_comms: list[CommTerm] = []
        if dcp > 1.0:
            cp_comms.extend([
                CommTerm(
                    name=f"{name_prefix} DCP Query Head AllGather",
                    collective_type="AllGather",
                    axis="DCP",
                    volume_formula=(
                        f"(B / Attn_DP) * {tok_expr} * (H_q / TP * DCP) *"
                        f" {d_h} * bytes_attn_qk"),
                    pipe=dcp_pipe,
                    comm_group="cp",
                    dtype=self.act_dtype,
                ),
                CommTerm(
                    name=f"{name_prefix} DCP LSE & Partial Merge AllGather",
                    collective_type="AllGather",
                    axis="DCP",
                    volume_formula=(
                        f"(B / Attn_DP) * {tok_expr} * (H_q / TP * DCP) * DCP"
                        f" * ({d_h} * bytes_attn_qk + 4)"),
                    pipe=dcp_pipe,
                    comm_group="cp",
                    dtype="fp32",
                ),
            ])
        if pcp > 1.0:
            if ring_pcp:
                cp_comms.append(
                    CommTerm(
                        name=f"{name_prefix} PCP KV Ring",
                        collective_type="AllGather",
                        axis="PCP",
                        volume_formula=(
                            f"{kv_mult} * (B / Attn_DP) * {kv_ring_len_expr} *"
                            f" ({kv_tp}) * {d_h} * bytes_kv"),
                        pipe=pcp_pipe,
                        comm_group="cp",
                        dtype=self.kv_dtype,
                    ))
            else:
                ag_len = kv_ag_len_expr or tok_sym
                cp_comms.append(
                    CommTerm(
                        name=f"{name_prefix} PCP KV AllGather",
                        collective_type="AllGather",
                        axis="PCP",
                        volume_formula=(
                            f"{kv_mult} * (B / Attn_DP) * {ag_len} * ({kv_tp})"
                            f" * {d_h} * bytes_kv"),
                        pipe=pcp_pipe,
                        comm_group="cp",
                        dtype=self.kv_dtype,
                    ))
        return cp_comms

    def kv_write_memory_terms(
        self,
        name: str,
        base_elems_expr: str,
    ) -> list[MemoryTerm]:
        """Builds prefill KV-cache write term(s), keeping unavoidable kv_dtype in kv_cache."""
        if self.kv_write_dtype == self.kv_dtype:
            return [
                MemoryTerm(
                    name=name,
                    formula=f"{base_elems_expr} * bytes_kv",
                    dtype=self.kv_dtype,
                    tensor_class="kv_cache",
                    op_kind="attention",
                )
            ]
        write_b = dtype_to_bytes(self.kv_write_dtype)
        kv_b = dtype_to_bytes(self.kv_dtype)
        if write_b > kv_b:
            return [
                MemoryTerm(
                    name=name,
                    formula=f"{base_elems_expr} * bytes_kv",
                    dtype=self.kv_dtype,
                    tensor_class="kv_cache",
                    op_kind="attention",
                ),
                MemoryTerm(
                    name=f"{name} (Cast/Write Excess)",
                    formula=f"{base_elems_expr} * (bytes_kv_write - bytes_kv)",
                    dtype=self.kv_write_dtype,
                    tensor_class="activation",
                    op_kind="attention",
                ),
            ]
        return [
            MemoryTerm(
                name=name,
                formula=f"{base_elems_expr} * bytes_kv_write",
                dtype=self.kv_write_dtype,
                tensor_class="kv_cache",
                op_kind="attention",
            )
        ]

    def sym(self, key: str, default: float | int = 0) -> float | int:
        """Looks up a numeric symbol from the context's merged symbol table."""
        if key in self.params and isinstance(self.params[key], (int, float)):
            val: float | int = self.params[key]
            return val
        return self.symbols.get(key, default)

    def param(self, key: str, default: Any = None) -> Any:
        """Looks up a component-specific or global parameter value."""
        if key in self.params:
            return self.params[key]
        return self.symbols.get(key, default)

    def is_recomputed(self,
                      sub_op: str,
                      default_recompute: bool = False) -> bool:
        """Determines whether a sub-operation is rematerialized during training backward."""
        conv = self.conventions
        if sub_op in ("mlpwo",
                      "moe_mlpwo") and conv.recompute_ffn_down_projection:
            return True
        if sub_op == "lm_head" and conv.recompute_lm_head:
            return True
        if conv.recompute_policy == "none":
            return False
        if conv.recompute_policy == "full":
            return True
        if conv.recompute_policy == "custom":
            saved = set(conv.recompute_saved_on_device) | set(
                conv.recompute_offloaded_to_host)
            return sub_op not in saved
        return default_recompute

    def is_stashed_on_device(self,
                             sub_op: str,
                             default_recompute: bool = False) -> bool:
        """Returns True when a forward activation sub-tensor remains resident in HBM."""
        if self.is_recomputed(sub_op, default_recompute=default_recompute):
            return False
        if sub_op in self.conventions.recompute_offloaded_to_host:
            return False
        return True

    def tp_collectives(
        self,
        name_prefix: str,
        token_elems_expr: str,
        num_calls: float = 1.0,
        axis: str = "TP",
    ) -> list[CommTerm]:
        """Builds TP output collective(s), supporting split RS/AG dtypes and D2D pipes."""
        if "tp_rs_dtype" in self.params or "tp_ag_dtype" in self.params:
            rs_dt = str(self.params.get("tp_rs_dtype", self.act_dtype))
            ag_dt = str(self.params.get("tp_ag_dtype", self.act_dtype))
            return [
                CommTerm(
                    name=f"{name_prefix} TP ReduceScatter",
                    collective_type="ReduceScatter",
                    axis=axis,
                    volume_formula=f"({token_elems_expr}) * bytes_tp_rs",
                    pipe=self.tp_comm_pipe,
                    comm_group="tp_ep",
                    dtype=rs_dt,
                    num_calls=num_calls,
                ),
                CommTerm(
                    name=f"{name_prefix} TP AllGather",
                    collective_type="AllGather",
                    axis=axis,
                    volume_formula=f"({token_elems_expr}) * bytes_tp_ag",
                    pipe=self.tp_comm_pipe,
                    comm_group="tp_ep",
                    dtype=ag_dt,
                    num_calls=num_calls,
                ),
            ]
        return [
            CommTerm(
                name=f"{name_prefix} TP AllReduce",
                collective_type="AllReduce",
                axis=axis,
                volume_formula=f"({token_elems_expr}) * bytes_act",
                pipe=self.tp_comm_pipe,
                comm_group="tp_ep",
                dtype=self.act_dtype,
                num_calls=num_calls,
            )
        ]

    def dp_grad_allreduce(self, name: str,
                          resident_param_elems_expr: str) -> list[CommTerm]:
        """Builds a data-parallel weight-gradient AllReduce over axis DP when DP > 1."""
        if float(self.sym("DP", 1)) <= 1.0:
            return []
        return [
            CommTerm(
                name=name,
                collective_type="AllReduce",
                axis="DP",
                volume_formula=f"({resident_param_elems_expr}) * bytes_grad",
                pipe=self.dp_comm_pipe,
                comm_group="dp",
                dtype=self.grad_dtype,
                num_calls=1.0,
            )
        ]

    def fsdp_ag_calls(self, is_vocab: bool = False) -> float:
        """Returns the number of FSDP AllGather calls per training step for a weight tensor."""
        if is_vocab and self.conventions.vocab_table_regather_in_backward is False:
            return 1.0
        mode = self.conventions.fsdp_weight_gather
        if mode == "forward_gather_only":
            return 1.0
        if mode == "regather_for_recompute":
            return 2.0
        # Default "once_per_layer_backward": 1 in forward + 1 in backward
        return 2.0

    def evaluate(self, output: ComponentOutput) -> ComponentOutput:
        """Evaluates all formulas in ``output`` against this context and populates numeric fields."""
        from core.evaluator import evaluate_component

        return evaluate_component(output, self)


def _clean_dim(val: float) -> int | float:
    r = round(float(val))
    return int(r) if abs(float(val) - r) < 1e-9 else float(val)


def make_mxu_op(
    ctx: ComponentContext,
    operator: str,
    *,
    batch: float = 1.0,
    m: float,
    k: float,
    n: float,
    n_mat: float = 1.0,
    pipe: str | None = None,
    op_kind: OpKind = "matmul",
    dtype_a: str | None = None,
    dtype_b: str | None = None,
    act_bytes: float = 0.0,
    weight_read_bytes: float = 0.0,
    kv_read_bytes: float = 0.0,
    weight_resident_bytes: float = 0.0,
    kv_resident_bytes: float = 0.0,
    role: Literal["op", "fused", "sub"] = "op",
    parent: str | None = None,
    vmem_fusible: bool = False,
    comment: str = "",
    is_per_step: bool = False,
    op_id: str = "",
    component_id: str = "",
    inputs: tuple[TensorRef, ...] = (),
    outputs: tuple[TensorRef, ...] = (),
    is_barrier: bool = False,
    comm_axis: str | None = None,
    vmem_tile_bytes: float = 0.0,
) -> OpDescriptor:
    """Constructs a priced MXU ``OpDescriptor`` whose ``shape`` matches ``flops``."""
    comp_pipe = pipe or ctx.proj_compute_pipe
    mxu_dim = float(ctx.sym("MXU_DIM", 128))
    b_clean = _clean_dim(batch)
    m_clean = _clean_dim(m)
    k_clean = _clean_dim(k)
    n_clean = _clean_dim(n)
    nm_clean = _clean_dim(n_mat)
    k_eff = (max(float(k_clean), mxu_dim) if
             (ctx.conventions.mxu_contraction_padding
              and float(k_clean) > 0.0) else float(k_clean))
    flops = 2.0 * float(b_clean) * float(m_clean) * k_eff * float(
        n_clean) * float(nm_clean)

    peak_tflops = float(ctx.sym(comp_pipe, 1.0))
    if (ctx.conventions.attention_low_contraction_half_rate
            and not ctx.conventions.mxu_contraction_padding
            and float(k_clean) <= mxu_dim / 2.0 and op_kind == "attention"):
        peak_tflops *= 0.5
    comp_ns = flops / (peak_tflops * 1e3) if peak_tflops > 0 else 0.0

    bw_gbs = float(ctx.sym("BW_HBM", 1.0))
    mem_bytes = float(act_bytes) + float(weight_read_bytes) + float(
        kv_read_bytes)
    mem_ns = mem_bytes / bw_gbs if bw_gbs > 0 else 0.0

    dt_a = dtype_a or ctx.act_dtype
    dt_b = dtype_b or (ctx.weight_read_dtype
                       if weight_read_bytes > 0 else dt_a)
    shape = {
        "batch": b_clean,
        "m": m_clean,
        "k": k_clean,
        "n": n_clean,
        "n_mat": nm_clean,
        "dtype": dt_a,
        "dtype_b": dt_b,
    }
    return OpDescriptor(
        operator=operator,
        role=role,
        parent=parent,
        unit="mxu",
        flops=flops,
        compute_pipe=comp_pipe,
        compute_time_ns=comp_ns,
        act_bytes=float(act_bytes),
        weight_read_bytes=float(weight_read_bytes),
        kv_read_bytes=float(kv_read_bytes),
        memory_time_ns=mem_ns,
        weight_resident_bytes=float(weight_resident_bytes),
        kv_resident_bytes=float(kv_resident_bytes),
        shape=shape,
        vmem_fusible=vmem_fusible,
        comment=comment,
        is_per_step=is_per_step,
        op_id=op_id,
        component_id=component_id,
        inputs=inputs,
        outputs=outputs,
        is_barrier=is_barrier,
        comm_axis=comm_axis,
        vmem_tile_bytes=float(vmem_tile_bytes),
    )


def make_vpu_op(
    ctx: ComponentContext,
    operator: str,
    *,
    elems: float,
    flops: float,
    pipe: str | None = None,
    dtype_a: str | None = None,
    dtype_b: str | None = None,
    act_bytes: float = 0.0,
    weight_read_bytes: float = 0.0,
    kv_read_bytes: float = 0.0,
    weight_resident_bytes: float = 0.0,
    kv_resident_bytes: float = 0.0,
    role: Literal["op", "fused", "sub"] = "op",
    parent: str | None = None,
    vmem_fusible: bool = False,
    comment: str = "",
    is_per_step: bool = False,
    op_id: str = "",
    component_id: str = "",
    inputs: tuple[TensorRef, ...] = (),
    outputs: tuple[TensorRef, ...] = (),
    is_barrier: bool = False,
    comm_axis: str | None = None,
    vmem_tile_bytes: float = 0.0,
) -> OpDescriptor:
    """Constructs a priced VPU / HBM elementwise ``OpDescriptor``."""
    dt_a = dtype_a or ctx.act_dtype
    dt_b = dtype_b or dt_a
    comp_pipe = pipe or ctx.vpu_pipe(dt_a)
    peak_tflops = float(ctx.sym(comp_pipe, ctx.sym("Peak_VPU", 1.0)))
    comp_ns = float(flops) / (peak_tflops * 1e3) if peak_tflops > 0 else 0.0

    bw_gbs = float(ctx.sym("BW_HBM", 1.0))
    mem_bytes = float(act_bytes) + float(weight_read_bytes) + float(
        kv_read_bytes)
    mem_ns = mem_bytes / bw_gbs if bw_gbs > 0 else 0.0

    shape = {
        "elems": _clean_dim(elems),
        "dtype": dt_a,
        "dtype_b": dt_b,
    }
    return OpDescriptor(
        operator=operator,
        role=role,
        parent=parent,
        unit="vpu",
        flops=float(flops),
        compute_pipe=comp_pipe,
        compute_time_ns=comp_ns,
        act_bytes=float(act_bytes),
        weight_read_bytes=float(weight_read_bytes),
        kv_read_bytes=float(kv_read_bytes),
        memory_time_ns=mem_ns,
        weight_resident_bytes=float(weight_resident_bytes),
        kv_resident_bytes=float(kv_resident_bytes),
        shape=shape,
        vmem_fusible=vmem_fusible,
        comment=comment,
        is_per_step=is_per_step,
        op_id=op_id,
        component_id=component_id,
        inputs=inputs,
        outputs=outputs,
        is_barrier=is_barrier,
        comm_axis=comm_axis,
        vmem_tile_bytes=float(vmem_tile_bytes),
    )


def group_fused_ops(
    ops: Sequence[OpDescriptor],
) -> list[tuple[OpDescriptor, list[OpDescriptor]]]:
    """Groups ``role='sub'`` children under their preceding ``role='fused'`` parent."""
    grouped: list[tuple[OpDescriptor, list[OpDescriptor]]] = []
    for op in ops:
        if op.role == "sub" and grouped and grouped[-1][0].role == "fused":
            grouped[-1][1].append(op)
        else:
            grouped.append((op, []))
    return grouped


def op_compute_split_ns(
        op: OpDescriptor,
        children: Sequence[OpDescriptor] = (),
) -> tuple[float, float]:
    """Returns ``(mxu_ns, vpu_ns)`` for an ``OpDescriptor`` and optional ``sub`` children."""
    if op.role == "fused" and children:
        mxu_ns = sum(c.compute_time_ns for c in children if c.unit == "mxu")
        vpu_ns = sum(c.compute_time_ns for c in children if c.unit == "vpu")
        return mxu_ns, vpu_ns
    mxu_ns = op.compute_time_ns if op.unit == "mxu" else 0.0
    vpu_ns = op.compute_time_ns if op.unit == "vpu" else 0.0
    return mxu_ns, vpu_ns


def resolve_dominant_compute_unit(
    mxu_time: float,
    vpu_time: float,
    fallback_unit: Literal["mxu", "vpu", "collective"] = "mxu",
) -> Literal["mxu", "vpu", "collective"]:
    """Returns dominant compute unit (``'vpu'`` when ``vpu_time > mxu_time``, else ``'mxu'``, or ``fallback_unit`` when both are zero)."""
    if vpu_time > mxu_time:
        return "vpu"
    if mxu_time > 0.0:
        return "mxu"
    return fallback_unit


def make_fused_op(
    operator: str,
    sub_ops: list[OpDescriptor],
    *,
    act_bytes_override: float | None = None,
    memory_time_ns_override: float | None = None,
    kv_resident_bytes: float = 0.0,
    comment: str = "",
    op_id: str = "",
    component_id: str = "",
    inputs: tuple[TensorRef, ...] = (),
    outputs: tuple[TensorRef, ...] = (),
    vmem_tile_bytes: float = 0.0,
) -> list[OpDescriptor]:
    """Wraps ``sub_ops`` under a ``role='fused'`` parent and marks children ``role='sub'``."""
    children: list[OpDescriptor] = []
    for s in sub_ops:
        s.role = "sub"
        s.parent = operator
        if component_id and not s.component_id:
            s.component_id = component_id
        children.append(s)
    act_b = (float(act_bytes_override) if act_bytes_override is not None else
             max((c.act_bytes for c in children), default=0.0))
    w_read = sum(c.weight_read_bytes for c in children)
    kv_read = sum(c.kv_read_bytes for c in children)
    mem_ns = (float(memory_time_ns_override) if memory_time_ns_override
              is not None else sum(c.memory_time_ns for c in children))
    vpu_ns = sum(c.compute_time_ns for c in children if c.unit == "vpu")
    mxu_ns = sum(c.compute_time_ns for c in children if c.unit == "mxu")
    fallback_unit: Literal["mxu", "vpu"] = ("vpu" if (children and all(
        c.unit == "vpu" for c in children)) else "mxu")
    dominant_unit = resolve_dominant_compute_unit(mxu_ns, vpu_ns,
                                                  fallback_unit)
    dominant_children = [c for c in children if c.unit == dominant_unit]
    dominant_child = max(dominant_children,
                         key=lambda c: c.compute_time_ns,
                         default=None)
    dominant_pipe = (
        dominant_child.compute_pipe if dominant_child is not None else
        (children[0].compute_pipe if children else "Peak_MXU_BF16"))
    parent_op = OpDescriptor(
        operator=operator,
        role="fused",
        parent=None,
        unit=dominant_unit,
        flops=sum(c.flops for c in children),
        compute_pipe=dominant_pipe,
        compute_time_ns=sum(c.compute_time_ns for c in children),
        act_bytes=act_b,
        weight_read_bytes=w_read,
        kv_read_bytes=kv_read,
        memory_time_ns=mem_ns,
        weight_resident_bytes=sum(c.weight_resident_bytes for c in children),
        kv_resident_bytes=(float(kv_resident_bytes) if kv_resident_bytes > 0
                           else sum(c.kv_resident_bytes for c in children)),
        shape=None,
        comment=comment,
        op_id=op_id,
        component_id=component_id,
        inputs=inputs,
        outputs=outputs,
        vmem_tile_bytes=float(vmem_tile_bytes),
    )
    return [parent_op, *children]


def _slugify_comm_name(name: str, default: str = "comm") -> str:
    """Converts an operator label into a stable snake_case op_id suffix."""
    chars: list[str] = []
    prev_us = False
    for ch in name.lower():
        if ch.isalnum():
            chars.append(ch)
            prev_us = False
        elif not prev_us:
            chars.append("_")
            prev_us = True
    return "".join(chars).strip("_") or default


def chain_comm_ops(
    comm_ops: Sequence[OpDescriptor],
    *,
    start_name: str,
    mid_prefix: str,
    size_bytes: float,
    dtype: str,
    end_name: str | None = None,
    tensor_class: TensorClass = "activation",
    end_is_residual: bool = False,
    extra_inputs: Sequence[TensorRef] = (),
    in_size_bytes: float | None = None,
) -> str:
    """Wires a sequential chain of collective ops with carried TensorRef sizes.

    Propagates non-zero carried tensor byte sizes so partial boundary fusions
    (e.g., ``{out_proj, tp_allreduce}`` or ``{tp_allreduce, pre_ffn_norm}``)
    retain the external HBM transfer while singletons preserve exact unfused
    F1 parity (0 HBM bytes on collective singletons).

    Returns the final output tensor name (or ``end_name`` / ``start_name`` if
    ``comm_ops`` is empty).
    """
    if not comm_ops:
        return end_name if end_name is not None else start_name
    prev_name = start_name
    first_in_bytes = size_bytes if in_size_bytes is None else in_size_bytes
    last_idx = len(comm_ops) - 1
    for idx, cop in enumerate(comm_ops):
        nxt_name = (end_name if (idx == last_idx and end_name is not None) else
                    f"{mid_prefix}_{idx}")
        in_b = first_in_bytes if idx == 0 else size_bytes
        in_refs: list[TensorRef] = [
            TensorRef(prev_name, in_b, dtype, tensor_class=tensor_class)
        ]
        if extra_inputs and idx == 0:
            in_refs.extend(extra_inputs)
        cop.inputs = tuple(in_refs)
        cop.outputs = (TensorRef(
            nxt_name,
            size_bytes,
            dtype,
            tensor_class=tensor_class,
            is_residual=(end_is_residual and idx == last_idx),
        ), )
        prev_name = nxt_name
    return prev_name


def make_comm_ops_from_terms(
    comm_terms: list[CommTerm],
    *,
    name_map: dict[str, str] | None = None,
    is_per_step: bool = False,
    component_id: str = "",
) -> list[OpDescriptor]:
    """Builds ``unit='collective'`` ``OpDescriptor`` records from evaluated ``CommTerm``s."""
    from core.collective import comm_time_split_ns

    out: list[OpDescriptor] = []
    seen_ids: dict[str, int] = {}
    for ct in comm_terms:
        bw_ns, lat_ns = comm_time_split_ns(ct)
        if bw_ns <= 0.0 and lat_ns <= 0.0:
            continue
        op_name = (name_map or {}).get(ct.name, ct.name)
        slug = _slugify_comm_name(op_name)
        base_id = f"{component_id}::{slug}" if component_id else f"comm::{slug}"
        count = seen_ids.get(base_id, 0)
        seen_ids[base_id] = count + 1
        op_id = base_id if count == 0 else f"{base_id}_{count + 1}"
        note_parts = [
            x for x in (
                ct.note,
                "shape null: collective: its payload is in the ici_* fields",
            ) if x
        ]
        out.append(
            OpDescriptor(
                operator=op_name,
                role="op",
                parent=None,
                unit="collective",
                ici_bw_ns=bw_ns,
                ici_latency_ns=lat_ns,
                shape=None,
                comment="; ".join(note_parts),
                is_per_step=is_per_step,
                op_id=op_id,
                component_id=component_id,
                is_barrier=True,
                comm_axis=ct.axis,
            ))
    return out


@dataclass(frozen=True)
class AttentionProjConfig:
    """Head/projection dimension symbols and multipliers for GQA/SWA."""

    h_kv: str
    d_h: str
    gated_q: bool
    q_mult_int: int
    q_mult: str
    q_out_mult: str
    kv_mult_int: int
    kv_mult: str


@dataclass(frozen=True)
class AttentionTrainingHbmPlan:
    """Shared training remat, stash, and transient HBM expressions for GQA/SWA."""

    qkv_remat: int
    out_remat: int
    qkv_mult: int
    out_mult: int
    q_head_expr: str
    param_elems: str
    stash_elems_expr: str
    stash_bytes_formula: str
    stash_hbm_formula: str
    transient_bytes_formula: str


def build_attention_training_hbm_plan(
    ctx: ComponentContext,
    *,
    h_kv: str,
    d_h: str,
    q_mult_int: int,
    kv_mult_int: int,
    dp_batch_div: str,
    sp_batch_div: str,
) -> AttentionTrainingHbmPlan:
    """Builds shared GQA/SWA training stash and per-GEMM transient HBM formulas."""
    qkv_remat = 1 if ctx.is_recomputed("qkv_proj",
                                       default_recompute=False) else 0
    out_remat = 1 if ctx.is_recomputed("out_proj",
                                       default_recompute=False) else 0
    qkv_mult = 3 + qkv_remat
    out_mult = 3 + out_remat

    q_mult = str(q_mult_int)
    q_out_mult = str(q_mult_int + 1)
    kv_mult = str(kv_mult_int)
    q_head_expr = f"{q_mult} * H_q" if q_mult_int > 1 else "H_q"
    param_elems = f"D * ({q_out_mult} * H_q + {kv_mult} * {h_kv}) * {d_h} / TP"

    stash_parts: list[str] = []
    stash_d = 0
    stash_qkv = 0
    stash_ctx = 0
    if "layer_inputs" not in ctx.conventions.recompute_offloaded_to_host:
        stash_parts.append(f"(B / {sp_batch_div}) * S * D")
        stash_d += 2
    if ctx.conventions.recompute_policy != "full":
        if ctx.is_stashed_on_device("qkv_proj", default_recompute=False):
            stash_parts.append(
                f"(B / {dp_batch_div}) * S * ({q_head_expr} + {kv_mult} *"
                f" {h_kv}) * {d_h} / TP")
            stash_qkv = 2
        if ctx.is_stashed_on_device("context", default_recompute=False):
            stash_parts.append(f"(B / {dp_batch_div}) * S * H_q * {d_h} / TP")
            stash_ctx = 2
        if ctx.is_stashed_on_device("out_proj", default_recompute=False):
            stash_parts.append(f"(B / {sp_batch_div}) * S * D")
            stash_d += 2
    stash_elems_expr = " + ".join(stash_parts) if stash_parts else "0"
    stash_bytes_formula = (f"({stash_elems_expr}) * bytes_act"
                           if stash_parts else "0")
    stash_hbm_formula = (f"2 * ({stash_elems_expr}) * bytes_act"
                         if stash_parts else "0")

    # Per-GEMM + FlashAttention transient activation traffic across Fwd + Bwd +
    # optional Remat (QKV proj + attention Q/K/V/context + out proj), minus 2x
    # stashed terms already counted under activation_stash.
    d_trans = max(0, (qkv_mult + out_mult) - stash_d)
    hq_trans = max(
        0,
        qkv_mult * (q_mult_int + 2) + out_mult - stash_qkv * q_mult_int -
        stash_ctx,
    )
    hkv_trans = max(0, (2 * qkv_mult - stash_qkv) * kv_mult_int)
    transient_bytes_formula = (
        f"({d_trans} * (B / {sp_batch_div}) * S * D + (B /"
        f" {dp_batch_div}) * S * ({hq_trans} * H_q + {hkv_trans} *"
        f" {h_kv}) * {d_h} / TP) * bytes_act")
    return AttentionTrainingHbmPlan(
        qkv_remat=qkv_remat,
        out_remat=out_remat,
        qkv_mult=qkv_mult,
        out_mult=out_mult,
        q_head_expr=q_head_expr,
        param_elems=param_elems,
        stash_elems_expr=stash_elems_expr,
        stash_bytes_formula=stash_bytes_formula,
        stash_hbm_formula=stash_hbm_formula,
        transient_bytes_formula=transient_bytes_formula,
    )
