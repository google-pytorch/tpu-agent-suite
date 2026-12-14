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
"""Declarative fusion_groups engine, op-DAG builder, and MIP export API."""

from __future__ import annotations

import copy
import difflib
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

from core.types import (ComponentContext, ComponentOutput, OpDescriptor,
                        _slugify_comm_name)

_MIB = float(2**20)


class FusionValidationError(ValueError):
    """Raised when a declarative fusion_groups specification is invalid."""


@dataclass(frozen=True)
class FusionPolicy:
    """Global policy controlling fusion_groups roofline pricing and validation."""

    mxu_vpu_overlap: Literal["parallel", "serial"] = "parallel"
    deduplicate_shared_inputs: bool = True
    deduplicate_kv_reads: bool = False
    allow_comm_fusion: bool = False
    barrier_policy: Literal["reject", "split"] = "reject"
    vmem_usable_frac: float = 0.85
    enforce_vmem_feasibility: bool = False

    def __post_init__(self) -> None:
        if self.mxu_vpu_overlap not in ("parallel", "serial"):
            raise FusionValidationError(
                f"Invalid mxu_vpu_overlap {self.mxu_vpu_overlap!r}; expected"
                " 'parallel' or 'serial'.")
        if self.barrier_policy not in ("reject", "split"):
            raise FusionValidationError(
                f"Invalid barrier_policy {self.barrier_policy!r}; expected"
                " 'reject' or 'split'.")
        if not (0.1 <= float(self.vmem_usable_frac) <= 1.0):
            raise FusionValidationError(
                f"Invalid vmem_usable_frac {self.vmem_usable_frac!r}; expected"
                " a float in [0.1, 1.0].")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> FusionPolicy:
        """Builds a FusionPolicy from an optional JSON/dict mapping."""
        if data is None:
            return cls()
        if isinstance(data, cls):
            return data
        allowed = {
            "mxu_vpu_overlap",
            "deduplicate_shared_inputs",
            "deduplicate_kv_reads",
            "allow_comm_fusion",
            "barrier_policy",
            "vmem_usable_frac",
            "enforce_vmem_feasibility",
        }
        unknown = sorted(set(data.keys()) - allowed)
        if unknown:
            raise FusionValidationError(
                f"Unknown fusion_policy field(s): {unknown}")
        return cls(
            mxu_vpu_overlap=data.get("mxu_vpu_overlap", "parallel"),
            deduplicate_shared_inputs=bool(
                data.get("deduplicate_shared_inputs", True)),
            deduplicate_kv_reads=bool(data.get("deduplicate_kv_reads", False)),
            allow_comm_fusion=bool(data.get("allow_comm_fusion", False)),
            barrier_policy=data.get("barrier_policy", "reject"),
            vmem_usable_frac=float(data.get("vmem_usable_frac", 0.85)),
            enforce_vmem_feasibility=bool(
                data.get("enforce_vmem_feasibility", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serializes this policy to a plain JSON-compatible dictionary."""
        return {
            "mxu_vpu_overlap": self.mxu_vpu_overlap,
            "deduplicate_shared_inputs": self.deduplicate_shared_inputs,
            "deduplicate_kv_reads": self.deduplicate_kv_reads,
            "allow_comm_fusion": self.allow_comm_fusion,
            "barrier_policy": self.barrier_policy,
            "vmem_usable_frac": self.vmem_usable_frac,
            "enforce_vmem_feasibility": self.enforce_vmem_feasibility,
        }


@dataclass(frozen=True)
class OpNode:
    """Pre-indexed top-level operator node in a LayerOpGraph."""

    idx: int
    op_id: str
    operator: str
    component_id: str
    role: Literal["op", "fused"]
    unit: Literal["mxu", "vpu", "collective"]
    mxu_ns: float
    vpu_ns: float
    unfused_compute_ns: float
    weight_bytes: float
    kv_bytes: float
    local_act_bytes: float
    act_bytes_unfused: float
    unfused_memory_ns: float
    ici_bw_ns: float
    ici_latency_ns: float
    comm_ns: float
    is_barrier: bool
    comm_axis: str | None
    vmem_tile_bytes: float
    flops: float
    weight_resident_bytes: float
    kv_resident_bytes: float
    shape: dict[str, Any] | None
    comment: str
    sub_ops: tuple[OpDescriptor, ...] = ()
    act_mib_unfused: float = 0.0


@dataclass(frozen=True)
class TensorHyperedge:
    """Logical tensor hyperedge connecting one producer to zero or more consumers."""

    tensor_id: int
    name: str
    producer: int  # -1 for external input
    consumers: tuple[int, ...]
    has_external_consumer: bool
    cons_mask: int  # bit i set for consumer i; bit N set iff has_external_consumer
    prod_bytes: float
    cons_bytes: tuple[tuple[int, float], ...]
    max_bytes: float
    dtype: str
    tensor_class: str
    is_residual: bool
    tile_bytes: float


@dataclass
class LayerOpGraph:
    """Pre-indexed per-layer-kind op-DAG optimized for microsecond re-pricing."""

    layer_kind: str
    count_per_step: int
    stage_factor: float
    bw_hbm_gbs: float
    vmem_cap_bytes: float
    mxu_dim: float
    nodes: tuple[OpNode, ...]
    tensors: tuple[TensorHyperedge, ...]
    edges: tuple[tuple[int, int, int], ...]  # (src, dst, tensor_id)
    adj: tuple[tuple[int, ...], ...]
    op_id_to_idx: dict[str, int]
    operator_to_idx: dict[str, int]
    sub_op_to_parent: dict[str, str]
    component_to_indices: dict[str, tuple[int, ...]]
    # Pre-extracted dense tuples for the hot pricing loop
    _t_prod: tuple[int, ...] = field(init=False, repr=False)
    _t_cons_mask: tuple[int, ...] = field(init=False, repr=False)
    _t_prod_bytes: tuple[float, ...] = field(init=False, repr=False)
    _t_cons_pairs: tuple[tuple[tuple[int, float], ...],
                         ...] = field(init=False, repr=False)
    _t_is_act: tuple[bool, ...] = field(init=False, repr=False)
    _t_is_kv: tuple[bool, ...] = field(init=False, repr=False)
    _t_tile_bytes: tuple[float, ...] = field(init=False, repr=False)
    _t_max_bytes: tuple[float, ...] = field(init=False, repr=False)
    _n_mxu: tuple[float, ...] = field(init=False, repr=False)
    _n_vpu: tuple[float, ...] = field(init=False, repr=False)
    _n_ucomp: tuple[float, ...] = field(init=False, repr=False)
    _n_umem: tuple[float, ...] = field(init=False, repr=False)
    _n_w: tuple[float, ...] = field(init=False, repr=False)
    _n_kv: tuple[float, ...] = field(init=False, repr=False)
    _n_local_act: tuple[float, ...] = field(init=False, repr=False)
    _n_comm: tuple[float, ...] = field(init=False, repr=False)
    _n_barrier: tuple[bool, ...] = field(init=False, repr=False)
    _n_vmem_tile: tuple[float, ...] = field(init=False, repr=False)
    _topo_order: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._t_prod = tuple(t.producer for t in self.tensors)
        self._t_cons_mask = tuple(t.cons_mask for t in self.tensors)
        self._t_prod_bytes = tuple(t.prod_bytes for t in self.tensors)
        self._t_cons_pairs = tuple(t.cons_bytes for t in self.tensors)
        self._t_is_act = tuple(t.tensor_class == "activation"
                               for t in self.tensors)
        self._t_is_kv = tuple(t.tensor_class == "kv_cache"
                              for t in self.tensors)
        self._t_tile_bytes = tuple(t.tile_bytes for t in self.tensors)
        self._t_max_bytes = tuple(t.max_bytes for t in self.tensors)
        self._n_mxu = tuple(n.mxu_ns for n in self.nodes)
        self._n_vpu = tuple(n.vpu_ns for n in self.nodes)
        self._n_ucomp = tuple(n.unfused_compute_ns for n in self.nodes)
        self._n_umem = tuple(n.unfused_memory_ns for n in self.nodes)
        self._n_w = tuple(n.weight_bytes for n in self.nodes)
        self._n_kv = tuple(n.kv_bytes for n in self.nodes)
        self._n_local_act = tuple(n.local_act_bytes for n in self.nodes)
        self._n_comm = tuple(n.comm_ns for n in self.nodes)
        self._n_barrier = tuple(n.is_barrier for n in self.nodes)
        self._n_vmem_tile = tuple(n.vmem_tile_bytes for n in self.nodes)
        self._topo_order = _topological_order(len(self.nodes), self.adj)

    def to_mip_dict(self) -> dict[str, Any]:
        """Exports this layer kind as a MIP-ready JSON dictionary."""
        return {
            "count_per_step":
            self.count_per_step,
            "stage_factor":
            self.stage_factor,
            "nodes": [{
                "idx": n.idx,
                "op_id": n.op_id,
                "operator": n.operator,
                "component_id": n.component_id,
                "unit": n.unit,
                "mxu_ns": n.mxu_ns,
                "vpu_ns": n.vpu_ns,
                "unfused_compute_ns": n.unfused_compute_ns,
                "unfused_memory_ns": n.unfused_memory_ns,
                "weight_bytes": n.weight_bytes,
                "kv_bytes": n.kv_bytes,
                "comm_ns": n.comm_ns,
                "is_barrier": n.is_barrier,
                "comm_axis": n.comm_axis,
                "act_bytes_unfused": n.act_bytes_unfused,
                "local_act_bytes": n.local_act_bytes,
                "vmem_tile_bytes": n.vmem_tile_bytes,
                "flops": n.flops,
            } for n in self.nodes],
            "tensors": [{
                "tensor_id": t.tensor_id,
                "name": t.name,
                "producer": t.producer,
                "consumers": list(t.consumers),
                "has_external_consumer": t.has_external_consumer,
                "bytes": t.max_bytes,
                "prod_bytes": t.prod_bytes,
                "cons_bytes": {
                    str(c_idx): b
                    for c_idx, b in t.cons_bytes
                },
                "dtype": t.dtype,
                "tensor_class": t.tensor_class,
                "is_residual": t.is_residual,
                "tile_bytes": t.tile_bytes,
            } for t in self.tensors],
            "edges": [{
                "src": src,
                "dst": dst,
                "tensor_id": tid,
                "tensor_name": self.tensors[tid].name,
                "bytes": self.tensors[tid].max_bytes,
                "is_residual": self.tensors[tid].is_residual,
            } for src, dst, tid in self.edges],
        }


@dataclass
class CellOpGraph:
    """Op-DAG for one evaluation cell (possibly spanning multiple chunk passes)."""

    cell_name: str
    regime: str
    passes: int
    pass_layer_graphs: tuple[dict[str, LayerOpGraph], ...]

    @property
    def layer_kinds(self) -> dict[str, LayerOpGraph]:
        """Returns the primary pass's layer-kind op graphs."""
        return self.pass_layer_graphs[0] if self.pass_layer_graphs else {}


@dataclass
class OpGraph:
    """Complete pre-indexed op-DAG across cells and layer kinds."""

    hardware: dict[str, float]
    layers: int
    layer_types: dict[str, dict[str, Any]]
    regimes: dict[str, dict[str, Any]]
    cells: dict[str, CellOpGraph]

    def to_mip_json(self) -> dict[str, Any]:
        """Exports the full MIP-ready op-DAG JSON payload."""
        cells_out: dict[str, Any] = {}
        for cname, cgraph in self.cells.items():
            lk_dict = {
                lk: lg.to_mip_dict()
                for lk, lg in cgraph.layer_kinds.items()
            }
            entry: dict[str, Any] = {
                "regime": cgraph.regime,
                "passes": cgraph.passes,
                "layer_kinds": lk_dict,
            }
            if cgraph.passes > 1:
                entry["passes_detail"] = [{
                    lk: lg.to_mip_dict()
                    for lk, lg in p_map.items()
                } for p_map in cgraph.pass_layer_graphs]
            cells_out[cname] = entry
        return {
            "schema_version": "1.0",
            "hardware": dict(self.hardware),
            "cells": cells_out,
        }


@dataclass
class FusionEvalResult:
    """Result of evaluating a fusion_groups partition on an OpGraph."""

    total_step_ms: float
    by_cell: dict[str, dict[str, Any]]
    groups: list[dict[str, Any]]
    rows: list[dict[str, Any]]
    policy: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        """Returns the canonical ``fusion_groups_summary`` dictionary."""
        out: dict[str, Any] = {
            "policy": dict(self.policy),
            "by_cell": copy.deepcopy(self.by_cell),
            "groups": copy.deepcopy(self.groups),
        }
        if self.warnings:
            out["warnings"] = list(self.warnings)
        return out


def _topological_order(n_nodes: int,
                       adj: Sequence[Sequence[int]]) -> tuple[int, ...]:
    """Computes a deterministic topological ordering (fallback to index order on cycle)."""
    indeg = [0] * n_nodes
    for u in range(n_nodes):
        for v in adj[u]:
            indeg[v] += 1
    q = deque(i for i in range(n_nodes) if indeg[i] == 0)
    order: list[int] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) < n_nodes:
        seen = set(order)
        order.extend(i for i in range(n_nodes) if i not in seen)
    return tuple(order)


def _build_layer_op_graph(
    ops: Sequence[OpDescriptor],
    *,
    layer_kind: str,
    count_per_step: int,
    stage_factor: float,
    bw_hbm_gbs: float,
    vmem_cap_bytes: float,
    mxu_dim: float,
) -> LayerOpGraph:
    """Constructs a pre-indexed LayerOpGraph from a pass's OpDescriptor list."""
    # Group role='sub' children under their preceding role='fused' parent.
    top_entries: list[tuple[OpDescriptor, list[OpDescriptor]]] = []
    sub_op_to_parent: dict[str, str] = {}
    for op in ops:
        if op.role == "sub" and top_entries and top_entries[-1][
                0].role == "fused":
            parent_op = top_entries[-1][0]
            top_entries[-1][1].append(op)
            sub_op_to_parent[op.operator] = parent_op.operator
            if op.op_id:
                sub_op_to_parent[op.op_id] = parent_op.operator
        else:
            top_entries.append((op, []))

    n_nodes = len(top_entries)
    ext_bit = 1 << n_nodes
    seen_op_ids: dict[str, int] = {}
    raw_nodes: list[OpNode] = []
    tokens_candidates: list[float] = []

    # First pass: assign stable op_ids and compute per-node compute/memory terms.
    node_inputs: list[tuple[Any, ...]] = []
    node_outputs: list[tuple[Any, ...]] = []
    for idx, (op, children) in enumerate(top_entries):
        base_oid = op.op_id or (
            f"{op.component_id}::{_slugify_comm_name(op.operator, default='op')}"
            if op.component_id else
            f"op::{_slugify_comm_name(op.operator, default='op')}")
        c_cnt = seen_op_ids.get(base_oid, 0)
        seen_op_ids[base_oid] = c_cnt + 1
        oid = base_oid if c_cnt == 0 else f"{base_oid}_{c_cnt + 1}"

        if op.role == "fused" and children:
            mxu_ns = sum(c.compute_time_ns for c in children
                         if c.unit == "mxu")
            vpu_ns = sum(c.compute_time_ns for c in children
                         if c.unit == "vpu")
            unfused_act_bytes = sum(c.act_bytes for c in children)
        else:
            mxu_ns = op.compute_time_ns if op.unit == "mxu" else 0.0
            vpu_ns = op.compute_time_ns if op.unit == "vpu" else 0.0
            unfused_act_bytes = float(op.act_bytes)

        t_loc_node = 0.0
        if isinstance(op.shape, dict) and "m" in op.shape:
            t_loc_node = float(op.shape["m"])
            if t_loc_node > 0.0:
                tokens_candidates.append(t_loc_node)

        in_refs = tuple(op.inputs)
        out_refs = tuple(op.outputs)
        node_inputs.append(in_refs)
        node_outputs.append(out_refs)

        covered_act = (
            sum(r.size_bytes
                for r in in_refs if r.tensor_class == "activation") +
            sum(r.size_bytes
                for r in out_refs if r.tensor_class == "activation"))
        local_act = max(0.0, unfused_act_bytes - covered_act)
        if abs(local_act) < 1e-6:
            local_act = 0.0

        is_barrier = bool(op.is_barrier or op.unit == "collective")
        comm_ns = float(op.ici_bw_ns) + float(op.ici_latency_ns)
        role_val: Literal["op",
                          "fused"] = ("fused" if op.role == "fused" else "op")

        raw_nodes.append(
            OpNode(
                idx=idx,
                op_id=oid,
                operator=op.operator,
                component_id=op.component_id,
                role=role_val,
                unit=op.unit,
                mxu_ns=mxu_ns,
                vpu_ns=vpu_ns,
                unfused_compute_ns=float(op.compute_time_ns),
                weight_bytes=float(op.weight_read_bytes),
                kv_bytes=float(op.kv_read_bytes),
                local_act_bytes=local_act,
                act_bytes_unfused=unfused_act_bytes,
                unfused_memory_ns=float(op.memory_time_ns),
                ici_bw_ns=float(op.ici_bw_ns),
                ici_latency_ns=float(op.ici_latency_ns),
                comm_ns=comm_ns,
                is_barrier=is_barrier,
                comm_axis=op.comm_axis,
                vmem_tile_bytes=float(op.vmem_tile_bytes),
                flops=float(op.flops),
                weight_resident_bytes=float(op.weight_resident_bytes),
                kv_resident_bytes=float(op.kv_resident_bytes),
                shape=copy.deepcopy(op.shape)
                if op.shape is not None else None,
                comment=op.comment,
                sub_ops=tuple(children),
                act_mib_unfused=float(op.act_bytes) / _MIB,
            ))

    tokens_loc = max(tokens_candidates) if tokens_candidates else 1.0
    tile_scale = (min(1.0, mxu_dim / tokens_loc)
                  if tokens_loc > 0.0 and mxu_dim > 0.0 else 1.0)

    # Second pass: wire logical TensorRef hyperedges by canonical name.
    tensor_order: list[str] = []
    prod_map: dict[str, tuple[int, Any]] = {}
    cons_map: dict[str, list[tuple[int, Any]]] = {}

    for idx in range(n_nodes):
        for ref in node_outputs[idx]:
            if ref.name not in tensor_order:
                tensor_order.append(ref.name)
            # First producer wins if duplicate name ever appears
            if ref.name not in prod_map:
                prod_map[ref.name] = (idx, ref)
        for ref in node_inputs[idx]:
            if ref.name not in tensor_order:
                tensor_order.append(ref.name)
            cons_map.setdefault(ref.name, []).append((idx, ref))

    tensors: list[TensorHyperedge] = []
    edges: list[tuple[int, int, int]] = []
    adj_sets: list[set[int]] = [set() for _ in range(n_nodes)]

    for t_name in tensor_order:
        prod_entry = prod_map.get(t_name)
        cons_entries = cons_map.get(t_name, [])
        p_idx = prod_entry[0] if prod_entry is not None else -1
        p_ref = prod_entry[1] if prod_entry is not None else None

        # Filter out self-loops if any custom op names input/output identically
        filtered_cons = [(c_idx, c_ref) for c_idx, c_ref in cons_entries
                         if c_idx != p_idx]

        # Merge multiple references by the same consumer node (if any)
        cons_by_node: dict[int, float] = {}
        is_residual = bool(p_ref.is_residual) if p_ref is not None else False
        dtype = p_ref.dtype if p_ref is not None else "bf16"
        t_class = p_ref.tensor_class if p_ref is not None else "activation"
        explicit_tile = p_ref.tile_bytes if p_ref is not None else None
        for c_idx, c_ref in filtered_cons:
            cons_by_node[c_idx] = cons_by_node.get(c_idx, 0.0) + float(
                c_ref.size_bytes)
            if c_ref.is_residual:
                is_residual = True
            if p_ref is None:
                dtype = c_ref.dtype
                t_class = c_ref.tensor_class
                if explicit_tile is None and c_ref.tile_bytes is not None:
                    explicit_tile = c_ref.tile_bytes

        prod_bytes = float(p_ref.size_bytes) if p_ref is not None else 0.0
        cons_tuple = tuple(sorted(cons_by_node.keys()))
        cons_pairs = tuple(
            (c_idx, cons_by_node[c_idx]) for c_idx in cons_tuple)
        has_ext_cons = (len(cons_tuple) == 0) or is_residual

        c_mask = 0
        for c_idx in cons_tuple:
            c_mask |= (1 << c_idx)
        if has_ext_cons:
            c_mask |= ext_bit

        max_b = max(
            [prod_bytes] + [b for _, b in cons_pairs],
            default=0.0,
        )
        t_bytes = (float(explicit_tile)
                   if explicit_tile is not None else max_b * tile_scale)

        tid = len(tensors)
        tensors.append(
            TensorHyperedge(
                tensor_id=tid,
                name=t_name,
                producer=p_idx,
                consumers=cons_tuple,
                has_external_consumer=has_ext_cons,
                cons_mask=c_mask,
                prod_bytes=prod_bytes,
                cons_bytes=cons_pairs,
                max_bytes=max_b,
                dtype=dtype,
                tensor_class=t_class,
                is_residual=is_residual,
                tile_bytes=t_bytes,
            ))
        if p_idx >= 0:
            for c_idx in cons_tuple:
                edges.append((p_idx, c_idx, tid))
                adj_sets[p_idx].add(c_idx)

    op_id_to_idx = {n.op_id: n.idx for n in raw_nodes}
    operator_to_idx: dict[str, int] = {}
    comp_indices_mut: dict[str, list[int]] = {}
    for n in raw_nodes:
        if n.operator not in operator_to_idx:
            operator_to_idx[n.operator] = n.idx
        if n.component_id:
            comp_indices_mut.setdefault(n.component_id, []).append(n.idx)

    return LayerOpGraph(
        layer_kind=layer_kind,
        count_per_step=count_per_step,
        stage_factor=stage_factor,
        bw_hbm_gbs=bw_hbm_gbs,
        vmem_cap_bytes=vmem_cap_bytes,
        mxu_dim=mxu_dim,
        nodes=tuple(raw_nodes),
        tensors=tuple(tensors),
        edges=tuple(edges),
        adj=tuple(tuple(sorted(s)) for s in adj_sets),
        op_id_to_idx=op_id_to_idx,
        operator_to_idx=operator_to_idx,
        sub_op_to_parent=sub_op_to_parent,
        component_to_indices={
            k: tuple(v)
            for k, v in comp_indices_mut.items()
        },
    )


def build_op_graph(
    spec_dict: dict[str, Any],
    *,
    cells: Sequence[dict[str, Any]] | None = None,
    pre_evaluated: tuple[dict[str, Any], list[tuple[ComponentOutput,
                                                    ComponentContext]],
                         dict[str, float | int]] | None = None,
) -> OpGraph:
    """Stage 1 API: builds a pre-indexed OpGraph once from a call spec."""
    import op_table

    fallback_regime = str(spec_dict.get("regime", "decode")).strip().lower()
    if fallback_regime == "training":
        raise FusionValidationError(
            "Declarative fusion_groups and build_op_graph are supported for"
            " 'prefill' and 'decode' regimes only; 'training' op-DAGs are not"
            " yet supported.")

    (_, layer_types, total_layers, stage_factor, cell_defs,
     can_reuse_pre_global) = op_table._resolve_cell_defs(
         spec_dict, cells, fallback_regime, pre_evaluated)

    regimes_out: dict[str, dict[str, Any]] = {}
    cells_out: dict[str, CellOpGraph] = {}
    hw_summary: dict[str, float] = {}

    for cell in cell_defs:
        c_name = str(cell["name"])
        c_reg = str(cell["regime"])
        c_tok = int(cell["tokens"])
        c_kv = int(cell["kv_len"])
        c_batch = int(cell["batch"])
        c_mnbt = int(cell.get("mnbt") or 0)

        passes_list = op_table._chunks_of_cell(c_reg, c_tok, c_kv, c_batch,
                                               c_mnbt)
        n_passes = len(passes_list)
        regimes_out[c_name] = {
            "regime": c_reg,
            "tokens": c_tok,
            "kv_len": c_kv,
            "batch": c_batch,
            "mnbt": c_mnbt,
            "passes": n_passes,
        }

        pass_graphs: list[dict[str, LayerOpGraph]] = []
        can_reuse_pre = (can_reuse_pre_global and len(cell_defs) == 1
                         and n_passes == 1)
        for p_cfg in passes_list:
            if can_reuse_pre and pre_evaluated is not None:
                _, comp_outputs, symbols = pre_evaluated
            else:
                pass_spec = op_table._prepare_cell_pass_spec(
                    spec_dict,
                    c_reg,
                    p_cfg,
                    "unfused",
                    cell_batch_is_per_engine=True,
                )
                _, comp_outputs, symbols = op_table.evaluate_pass_components(
                    pass_spec)

            bw_hbm = float(symbols["BW_HBM"])
            vmem_cap = float(symbols["VMEM_CAPACITY_MB"]) * _MIB
            mxu_dim = float(symbols.get("MXU_DIM", 128.0))
            if not hw_summary:
                hw_summary = {
                    "bw_hbm_gbs": bw_hbm,
                    "vmem_cap_bytes": vmem_cap,
                    "mxu_dim": mxu_dim,
                }

            pass_kind_ops, step_ops = op_table._collect_pass_ops(
                comp_outputs, layer_types, deepcopy_ops=False)
            lk_map: dict[str, LayerOpGraph] = {}
            for kind_key, kind_info in layer_types.items():
                lk_map[kind_key] = _build_layer_op_graph(
                    pass_kind_ops[kind_key],
                    layer_kind=kind_key,
                    count_per_step=int(kind_info["count"]),
                    stage_factor=stage_factor,
                    bw_hbm_gbs=bw_hbm,
                    vmem_cap_bytes=vmem_cap,
                    mxu_dim=mxu_dim,
                )

            if step_ops:
                lk_map["per_step"] = _build_layer_op_graph(
                    step_ops,
                    layer_kind="per_step",
                    count_per_step=1,
                    stage_factor=stage_factor,
                    bw_hbm_gbs=bw_hbm,
                    vmem_cap_bytes=vmem_cap,
                    mxu_dim=mxu_dim,
                )
            pass_graphs.append(lk_map)

        cells_out[c_name] = CellOpGraph(
            cell_name=c_name,
            regime=c_reg,
            passes=n_passes,
            pass_layer_graphs=tuple(pass_graphs),
        )

    return OpGraph(
        hardware=hw_summary,
        layers=total_layers,
        layer_types=layer_types,
        regimes=regimes_out,
        cells=cells_out,
    )


def _check_quotient_acyclic(
    lg: LayerOpGraph,
    node_to_group: list[int],
    num_groups: int,
    group_labels: list[str],
) -> None:
    """Validates that contracting groups yields a DAG (convexity + acyclicity)."""
    # Build quotient graph adjacency with de-duplication
    q_adj: list[set[int]] = [set() for _ in range(num_groups)]
    q_indeg = [0] * num_groups
    for u, v, _ in lg.edges:
        gu = node_to_group[u]
        gv = node_to_group[v]
        if gu != gv and gv not in q_adj[gu]:
            q_adj[gu].add(gv)
            q_indeg[gv] += 1

    queue = deque(g for g in range(num_groups) if q_indeg[g] == 0)
    visited = 0
    while queue:
        g = queue.popleft()
        visited += 1
        for nxt in q_adj[g]:
            q_indeg[nxt] -= 1
            if q_indeg[nxt] == 0:
                queue.append(nxt)

    if visited < num_groups:
        cyclic_groups = [
            group_labels[g] for g in range(num_groups) if q_indeg[g] > 0
        ]
        # Find concrete intermediate ops/barriers participating in the cycle
        cyclic_set = {g for g in range(num_groups) if q_indeg[g] > 0}
        inter_ops = [
            n.op_id for n in lg.nodes
            if node_to_group[n.idx] in cyclic_set and (
                n.is_barrier
                or group_labels[node_to_group[n.idx]].startswith("singleton:"))
        ]
        detail = (f" Intermediate/barrier op(s): {inter_ops}."
                  if inter_ops else "")
        raise FusionValidationError(
            f"Non-convex or barrier-crossing fusion partition in layer_kind"
            f" '{lg.layer_kind}': quotient graph contains a cycle involving"
            f" {cyclic_groups}.{detail}")


class _GroupPrice(NamedTuple):
    """Priced metrics for a single fusion group bitmask on one LayerOpGraph."""

    floor_ns: float
    mem_ns: float
    comp_ns: float
    mxu_ns: float
    vpu_ns: float
    comm_ns: float
    act_bytes: float
    act_bytes_saved: float
    vmem_feasible: bool
    vmem_requires_tiling: bool
    vmem_tiled_bytes: float
    vmem_untiled_bytes: float


def _price_group_mask(
    lg: LayerOpGraph,
    g_mask: int,
    member_indices: tuple[int, ...],
    *,
    mxu_vpu_overlap: str,
    deduplicate_shared_inputs: bool,
    deduplicate_kv_reads: bool,
    allow_comm_fusion: bool,
    vmem_usable_frac: float,
    compute_vmem: bool = True,
) -> _GroupPrice:
    """Prices one group bitmask on a LayerOpGraph in pure integer/float arithmetic."""
    is_singleton = len(member_indices) == 1
    bw_hbm = lg.bw_hbm_gbs

    # 1. Exact hyperedge activation accounting (3 bitwise ops per tensor)
    act_bytes = 0.0
    t_prod = lg._t_prod
    t_cmask = lg._t_cons_mask
    t_pbytes = lg._t_prod_bytes
    t_cpairs = lg._t_cons_pairs
    t_is_act = lg._t_is_act

    for tid in range(len(t_prod)):
        if not t_is_act[tid]:
            continue
        p = t_prod[tid]
        cm = t_cmask[tid]
        p_in = (p >= 0) and bool((g_mask >> p) & 1)
        if p_in:
            if cm & ~g_mask:
                act_bytes += t_pbytes[tid]
        else:
            if cm & g_mask:
                pairs = t_cpairs[tid]
                if deduplicate_shared_inputs:
                    best = 0.0
                    for c_idx, c_b in pairs:
                        if (g_mask >> c_idx) & 1:
                            if c_b > best:
                                best = c_b
                    act_bytes += best
                else:
                    for c_idx, c_b in pairs:
                        if (g_mask >> c_idx) & 1:
                            act_bytes += c_b

    # 2. Local activation, weight, KV, compute, and comm aggregation
    n_mxu = lg._n_mxu
    n_vpu = lg._n_vpu
    n_ucomp = lg._n_ucomp
    n_w = lg._n_w
    n_kv = lg._n_kv
    n_l_act = lg._n_local_act
    n_comm = lg._n_comm

    mxu_ns = 0.0
    vpu_ns = 0.0
    w_bytes = 0.0
    kv_bytes = 0.0
    comm_ns = 0.0
    unfused_act_sum = 0.0
    max_op_vmem_tile = 0.0
    n_vmem_tile = lg._n_vmem_tile
    nodes = lg.nodes

    for i in member_indices:
        mxu_ns += n_mxu[i]
        vpu_ns += n_vpu[i]
        w_bytes += n_w[i]
        kv_bytes += n_kv[i]
        act_bytes += n_l_act[i]
        comm_ns += n_comm[i]
        unfused_act_sum += nodes[i].act_bytes_unfused
        vt = n_vmem_tile[i]
        if vt > max_op_vmem_tile:
            max_op_vmem_tile = vt

    if deduplicate_kv_reads and not is_singleton and kv_bytes > 0.0:
        t_is_kv = lg._t_is_kv
        for tid in range(len(t_prod)):
            if not t_is_kv[tid]:
                continue
            p = t_prod[tid]
            if p >= 0 and ((g_mask >> p) & 1) and (t_cmask[tid] & g_mask):
                p_kv = n_kv[p]
                if p_kv > 0.0:
                    for c_idx, _ in t_cpairs[tid]:
                        if (g_mask >> c_idx) & 1 and n_kv[c_idx] > 0.0:
                            kv_bytes -= min(p_kv, n_kv[c_idx])
                            break

    act_bytes_saved = max(0.0, unfused_act_sum - act_bytes)

    if is_singleton:
        i0 = member_indices[0]
        comp_ns = n_ucomp[i0]
        mem_ns = lg._n_umem[i0]
        floor_ns = max(mem_ns, comp_ns) + comm_ns
        return _GroupPrice(
            floor_ns=floor_ns,
            mem_ns=mem_ns,
            comp_ns=comp_ns,
            mxu_ns=mxu_ns,
            vpu_ns=vpu_ns,
            comm_ns=comm_ns,
            act_bytes=nodes[i0].act_bytes_unfused,
            act_bytes_saved=0.0,
            vmem_feasible=True,
            vmem_requires_tiling=False,
            vmem_tiled_bytes=0.0,
            vmem_untiled_bytes=0.0,
        )

    mem_ns = ((act_bytes + w_bytes + kv_bytes) /
              bw_hbm if bw_hbm > 0.0 else 0.0)
    if mxu_vpu_overlap == "parallel":
        comp_ns = max(mxu_ns, vpu_ns)
    else:
        comp_ns = mxu_ns + vpu_ns

    if allow_comm_fusion:
        floor_ns = max(comp_ns, mem_ns, comm_ns)
    else:
        floor_ns = max(comp_ns, mem_ns) + comm_ns

    if not compute_vmem:
        return _GroupPrice(
            floor_ns=floor_ns,
            mem_ns=mem_ns,
            comp_ns=comp_ns,
            mxu_ns=mxu_ns,
            vpu_ns=vpu_ns,
            comm_ns=comm_ns,
            act_bytes=act_bytes,
            act_bytes_saved=act_bytes_saved,
            vmem_feasible=True,
            vmem_requires_tiling=False,
            vmem_tiled_bytes=0.0,
            vmem_untiled_bytes=0.0,
        )

    # 3. Two-tier VMEM feasibility & tiling estimate over topological schedule
    t_tile = lg._t_tile_bytes
    t_max = lg._t_max_bytes
    live_untiled = 0.0
    live_tiled = 0.0
    # Tensors entering G from outside are live on kernel entry
    live_tids: set[int] = set()
    last_cons_pos: dict[int, int] = {}
    in_g_topo = [u for u in lg._topo_order if (g_mask >> u) & 1]
    pos_in_topo = {u: pos for pos, u in enumerate(in_g_topo)}

    prod_tids_by_node: dict[int, list[int]] = {}
    for tid in range(len(t_prod)):
        if not t_is_act[tid]:
            continue
        p = t_prod[tid]
        cm = t_cmask[tid]
        p_in = (p >= 0) and bool((g_mask >> p) & 1)
        has_c_in = bool(cm & g_mask)
        if not p_in and has_c_in:
            live_tids.add(tid)
            live_untiled += t_max[tid]
            live_tiled += t_tile[tid]
        elif p_in:
            prod_tids_by_node.setdefault(p, []).append(tid)
        if has_c_in and not (cm & ~g_mask):
            max_p = -1
            for c_idx, _ in t_cpairs[tid]:
                if c_idx in pos_in_topo and pos_in_topo[c_idx] > max_p:
                    max_p = pos_in_topo[c_idx]
            if max_p >= 0:
                last_cons_pos[tid] = max_p

    peak_untiled = live_untiled
    peak_tiled = live_tiled
    retire_at: dict[int, list[int]] = {}
    for tid, pos in last_cons_pos.items():
        retire_at.setdefault(pos, []).append(tid)

    for pos, u in enumerate(in_g_topo):
        for tid in prod_tids_by_node.get(u, ()):
            if tid not in live_tids:
                live_tids.add(tid)
                live_untiled += t_max[tid]
                live_tiled += t_tile[tid]
        if live_untiled > peak_untiled:
            peak_untiled = live_untiled
        if live_tiled > peak_tiled:
            peak_tiled = live_tiled
        for tid in retire_at.get(pos, ()):
            if tid in live_tids:
                live_tids.remove(tid)
                live_untiled -= t_max[tid]
                live_tiled -= t_tile[tid]

    vmem_tiled_bytes = 2.0 * peak_tiled + max_op_vmem_tile
    vmem_untiled_bytes = peak_untiled + max_op_vmem_tile
    usable_vmem = lg.vmem_cap_bytes * vmem_usable_frac
    vmem_feasible = (min(vmem_untiled_bytes, vmem_tiled_bytes)
                     <= usable_vmem) if usable_vmem > 0.0 else True
    vmem_requires_tiling = (vmem_untiled_bytes > usable_vmem) and vmem_feasible

    return _GroupPrice(
        floor_ns=floor_ns,
        mem_ns=mem_ns,
        comp_ns=comp_ns,
        mxu_ns=mxu_ns,
        vpu_ns=vpu_ns,
        comm_ns=comm_ns,
        act_bytes=act_bytes,
        act_bytes_saved=act_bytes_saved,
        vmem_feasible=vmem_feasible,
        vmem_requires_tiling=vmem_requires_tiling,
        vmem_tiled_bytes=vmem_tiled_bytes,
        vmem_untiled_bytes=vmem_untiled_bytes,
    )


def _resolve_op_ref(
    ref: str | Mapping[str, Any],
    lg: LayerOpGraph,
    *,
    strict: bool,
    include_barriers: bool = False,
) -> list[int] | None:
    """Resolves a single op reference to node indices in ``lg``."""
    if isinstance(ref, str):
        key = ref.strip()
        if key in lg.op_id_to_idx:
            return [lg.op_id_to_idx[key]]
        if key in lg.operator_to_idx:
            return [lg.operator_to_idx[key]]
        if key in lg.sub_op_to_parent:
            parent_name = lg.sub_op_to_parent[key]
            raise FusionValidationError(
                f"Op '{key}' has role='sub' inside pre-fused parent"
                f" '{parent_name}'; address the parent op instead.")
        if not strict:
            return None
        avail = sorted(lg.op_id_to_idx.keys())
        avail_ops = sorted(lg.operator_to_idx.keys())
        close = difflib.get_close_matches(key, avail + avail_ops, n=3)
        hint = f" Closest match(es): {close}." if close else ""
        raise FusionValidationError(
            f"Unknown op '{key}' in layer_kind '{lg.layer_kind}'.{hint}"
            f" Available op_ids: {avail}")

    if isinstance(ref, Mapping):
        if len(ref) != 1:
            raise FusionValidationError(
                f"Object op selector must have exactly 1 key ('op_id',"
                f" 'operator', or 'component'); got {list(ref.keys())}.")
        if "op_id" in ref:
            key = str(ref["op_id"]).strip()
            if key in lg.op_id_to_idx:
                return [lg.op_id_to_idx[key]]
            if key in lg.sub_op_to_parent:
                raise FusionValidationError(
                    f"Op '{key}' has role='sub' inside pre-fused parent"
                    f" '{lg.sub_op_to_parent[key]}'; address the parent op"
                    " instead.")
            if not strict:
                return None
            raise FusionValidationError(
                f"Unknown op_id '{key}' in layer_kind '{lg.layer_kind}'."
                f" Available op_ids: {sorted(lg.op_id_to_idx.keys())}")
        if "operator" in ref:
            key = str(ref["operator"]).strip()
            if key in lg.operator_to_idx:
                return [lg.operator_to_idx[key]]
            if key in lg.sub_op_to_parent:
                raise FusionValidationError(
                    f"Op '{key}' has role='sub' inside pre-fused parent"
                    f" '{lg.sub_op_to_parent[key]}'; address the parent op"
                    " instead.")
            if not strict:
                return None
            raise FusionValidationError(
                f"Unknown operator '{key}' in layer_kind '{lg.layer_kind}'."
                f" Available operators: {sorted(lg.operator_to_idx.keys())}")
        if "component" in ref:
            comp_key = str(ref["component"]).strip()
            indices = lg.component_to_indices.get(comp_key)
            if indices:
                return (list(indices) if include_barriers else
                        [i for i in indices if not lg.nodes[i].is_barrier])
            if not strict:
                return None
            raise FusionValidationError(
                f"Component '{comp_key}' not present in layer_kind"
                f" '{lg.layer_kind}'. Available components:"
                f" {sorted(lg.component_to_indices.keys())}")
        raise FusionValidationError(
            f"Unsupported op selector key(s): {list(ref.keys())}; expected"
            " 'op_id', 'operator', or 'component'.")

    raise FusionValidationError(
        f"Unsupported op reference type {type(ref).__name__}; expected str or"
        " dict.")


def _split_group_at_barriers(
    lg: LayerOpGraph,
    members: list[int],
) -> list[list[int]]:
    """Splits a member index list into valid convex sub-groups around barriers."""
    non_barriers = [i for i in members if not lg.nodes[i].is_barrier]
    if len(non_barriers) <= 1:
        return [non_barriers] if non_barriers else []

    n = len(lg.nodes)
    reach: list[int] = [0] * n
    for u in reversed(lg._topo_order):
        r = 0
        for v in lg.adj[u]:
            r |= (1 << v) | reach[v]
        reach[u] = r

    rev_reach: list[int] = [0] * n
    for u in lg._topo_order:
        anc = (1 << u) | rev_reach[u]
        for v in lg.adj[u]:
            rev_reach[v] |= anc

    member_set = set(non_barriers)
    member_mask = 0
    for i in non_barriers:
        member_mask |= (1 << i)
    forbidden_mask = ((1 << n) - 1) & ~member_mask

    ordered = [u for u in lg._topo_order if u in member_set]
    chunks: list[list[int]] = []
    cur: list[int] = []
    for u in ordered:
        rev_u = rev_reach[u] & forbidden_mask
        if any(reach[prev] & rev_u for prev in cur) and cur:
            chunks.append(cur)
            cur = [u]
        else:
            cur.append(u)
    if cur:
        chunks.append(cur)
    return chunks


@dataclass(frozen=True)
class _ResolvedGroupSpec:
    group_id: str
    member_indices: tuple[int, ...]
    g_mask: int
    allow_comm_fusion: bool
    mxu_vpu_overlap: str
    is_explicit: bool


def _resolve_declarative_groups_for_layer(
    lg: LayerOpGraph,
    declarative_groups: Sequence[Mapping[str, Any]],
    policy: FusionPolicy,
    warnings_out: list[str],
    matched_group_ids: set[str],
    *,
    single_cell: bool = True,
) -> list[_ResolvedGroupSpec]:
    """Resolves declarative fusion_groups for one LayerOpGraph and validates constraints."""
    n = len(lg.nodes)
    assigned_group: dict[int, str] = {}
    resolved: list[_ResolvedGroupSpec] = []

    def _commit_group(
        group_id: str,
        member_list: list[int],
        *,
        allow_comm: bool,
        overlap: str,
    ) -> None:
        mask = 0
        for m_idx in member_list:
            if m_idx in assigned_group:
                raise FusionValidationError(
                    f"Op '{lg.nodes[m_idx].op_id}' in layer_kind"
                    f" '{lg.layer_kind}' is assigned to multiple fusion"
                    f" groups: '{assigned_group[m_idx]}' and '{group_id}'.")
            assigned_group[m_idx] = group_id
            mask |= (1 << m_idx)
        resolved.append(
            _ResolvedGroupSpec(
                group_id=group_id,
                member_indices=tuple(member_list),
                g_mask=mask,
                allow_comm_fusion=allow_comm,
                mxu_vpu_overlap=overlap,
                is_explicit=True,
            ))

    for g_spec in declarative_groups:
        gid = str(g_spec.get("id") or "").strip()
        if not gid:
            raise FusionValidationError(
                "Each entry in fusion_groups must have a non-empty string 'id'."
            )
        lk_filter = g_spec.get("layer_kinds")
        explicit_lk = lk_filter is not None
        if explicit_lk:
            if lg.layer_kind not in lk_filter:
                continue

        raw_ops = g_spec.get("ops")
        if not isinstance(raw_ops, Sequence) or isinstance(
                raw_ops, (str, bytes)) or not raw_ops:
            raise FusionValidationError(
                f"Fusion group '{gid}' must specify a non-empty 'ops' list.")

        g_allow_comm = (bool(g_spec["allow_comm_fusion"])
                        if g_spec.get("allow_comm_fusion") is not None else
                        policy.allow_comm_fusion)
        g_overlap = str(g_spec["mxu_vpu_overlap"] if g_spec.get(
            "mxu_vpu_overlap") is not None else policy.mxu_vpu_overlap)
        if g_overlap not in ("parallel", "serial"):
            raise FusionValidationError(
                f"Invalid mxu_vpu_overlap {g_overlap!r} in group '{gid}'.")

        members_list: list[int] = []
        missing_any = False
        for ref in raw_ops:
            idxs = _resolve_op_ref(
                ref,
                lg,
                strict=(explicit_lk and single_cell),
                include_barriers=g_allow_comm,
            )
            if idxs is None:
                missing_any = True
                break
            for i in idxs:
                if i not in members_list:
                    members_list.append(i)
        if missing_any or not members_list:
            continue

        matched_group_ids.add(gid)

        # Barrier check
        if not g_allow_comm and len(members_list) > 1:
            barriers = [
                lg.nodes[i].op_id for i in members_list
                if lg.nodes[i].is_barrier
            ]
            if policy.barrier_policy == "split":
                sub_chunks = _split_group_at_barriers(lg, members_list)
                if barriers or len(sub_chunks) > 1 or (len(sub_chunks) == 1
                                                       and len(sub_chunks[0])
                                                       < len(members_list)):
                    reason = (f"contained barrier(s) {barriers}"
                              if barriers else
                              "crossed an intervening barrier or external op")
                    warnings_out.append(
                        f"Group '{gid}' in '{lg.layer_kind}' {reason} and was"
                        f" split into {len(sub_chunks)} part(s).")
                    for sub_i, chunk in enumerate(sub_chunks):
                        if not chunk:
                            continue
                        sub_gid = (gid if len(sub_chunks) == 1 else
                                   f"{gid}__part{sub_i + 1}")
                        _commit_group(
                            sub_gid,
                            chunk,
                            allow_comm=g_allow_comm,
                            overlap=g_overlap,
                        )
                    continue
            elif barriers:
                raise FusionValidationError(
                    f"Fusion group '{gid}' in layer_kind '{lg.layer_kind}'"
                    f" contains collective barrier op(s) {barriers} while"
                    " allow_comm_fusion=False.")

        _commit_group(
            gid,
            members_list,
            allow_comm=g_allow_comm,
            overlap=g_overlap,
        )

    # Add remaining unassigned nodes as implicit singletons
    for i in range(n):
        if i not in assigned_group:
            resolved.append(
                _ResolvedGroupSpec(
                    group_id=f"singleton:{lg.nodes[i].op_id}",
                    member_indices=(i, ),
                    g_mask=(1 << i),
                    allow_comm_fusion=policy.allow_comm_fusion,
                    mxu_vpu_overlap=policy.mxu_vpu_overlap,
                    is_explicit=False,
                ))
    return resolved


def _resolve_preindexed_groups_for_layer(
    lg: LayerOpGraph,
    raw_groups: Sequence[frozenset[int] | set[int] | Sequence[int] | int],
    policy: FusionPolicy,
) -> list[_ResolvedGroupSpec]:
    """Fast path resolving pre-indexed node-index sets or bitmasks for one LayerOpGraph."""
    n = len(lg.nodes)
    assigned_mask = 0
    resolved: list[_ResolvedGroupSpec] = []

    for g_idx, g_item in enumerate(raw_groups):
        if isinstance(g_item, int):
            g_mask = g_item
            if g_mask < 0 or (g_mask >> n):
                raise FusionValidationError(
                    f"Bitmask {g_mask} out of range for {n} nodes in"
                    f" layer_kind '{lg.layer_kind}'.")
            members = tuple(i for i in range(n) if (g_mask >> i) & 1)
        else:
            members = tuple(sorted({int(i) for i in g_item}))
            g_mask = 0
            for i in members:
                if i < 0 or i >= n:
                    raise FusionValidationError(
                        f"Node index {i} out of range [0, {n}) in layer_kind"
                        f" '{lg.layer_kind}'.")
                g_mask |= (1 << i)
        if not members:
            continue
        if assigned_mask & g_mask:
            raise FusionValidationError(
                f"Overlapping node assignment in pre-indexed fusion groups"
                f" for layer_kind '{lg.layer_kind}'.")
        if not policy.allow_comm_fusion and len(members) > 1:
            for i in members:
                if lg._n_barrier[i]:
                    raise FusionValidationError(
                        f"Pre-indexed group {g_idx} in '{lg.layer_kind}'"
                        f" contains barrier op '{lg.nodes[i].op_id}' while"
                        " allow_comm_fusion=False.")
        assigned_mask |= g_mask
        resolved.append(
            _ResolvedGroupSpec(
                group_id=f"group_{g_idx}",
                member_indices=members,
                g_mask=g_mask,
                allow_comm_fusion=policy.allow_comm_fusion,
                mxu_vpu_overlap=policy.mxu_vpu_overlap,
                is_explicit=len(members) > 1,
            ))

    for i in range(n):
        bit = 1 << i
        if not (assigned_mask & bit):
            resolved.append(
                _ResolvedGroupSpec(
                    group_id=f"singleton:{lg.nodes[i].op_id}",
                    member_indices=(i, ),
                    g_mask=bit,
                    allow_comm_fusion=policy.allow_comm_fusion,
                    mxu_vpu_overlap=policy.mxu_vpu_overlap,
                    is_explicit=False,
                ))
    return resolved


def evaluate_fusion_groups(
    op_graph: OpGraph,
    fusion_groups: Sequence[Mapping[str, Any]]
    | Mapping[str, Sequence[frozenset[int] | set[int] | Sequence[int] | int]]
    | Mapping[str, Mapping[str, Sequence[frozenset[int] | set[int]
                                         | Sequence[int] | int]]],
    *,
    policy: FusionPolicy | Mapping[str, Any] | None = None,
    validate_convexity: bool = True,
    build_rows: bool = True,
) -> FusionEvalResult:
    """Stage 2 API: fast (<100 us) evaluation of a fusion partition on an OpGraph."""
    import op_table

    pol = (policy if isinstance(policy, FusionPolicy) else
           FusionPolicy.from_dict(policy))
    is_preindexed = isinstance(fusion_groups, Mapping)

    if not is_preindexed:
        seen_gids: set[str] = set()
        for g in fusion_groups:
            gid = str(g.get("id") or "").strip()
            if not gid:
                raise FusionValidationError(
                    "Each fusion group must define a non-empty string 'id'.")
            if gid in seen_gids:
                raise FusionValidationError(
                    f"Duplicate fusion group id '{gid}'.")
            seen_gids.add(gid)

    warnings_out: list[str] = []
    matched_group_ids: set[str] = set()
    by_cell: dict[str, dict[str, Any]] = {}
    groups_summary: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    total_step_ms = 0.0

    is_preindexed_per_cell = (is_preindexed and any(
        isinstance(v, Mapping) for v in fusion_groups.values()))
    single_cell = len(op_graph.cells) == 1

    for cell_name, cgraph in op_graph.cells.items():
        n_passes = cgraph.passes
        cell_unfused_ms = 0.0
        cell_custom_ms = 0.0
        cell_act_saved_bytes = 0.0
        cell_all_vmem_ok = True

        # Determine layer kinds in deterministic order
        lk_keys = list(cgraph.layer_kinds.keys())
        for lk in lk_keys:
            pass_lgs = [p_map[lk] for p_map in cgraph.pass_layer_graphs]
            lg0 = pass_lgs[0]
            count_per_step = lg0.count_per_step
            stage_factor = lg0.stage_factor
            layer_mult = float(count_per_step) * stage_factor

            # Resolve partition once using pass 0 (op structure is identical across passes)
            if is_preindexed:
                if is_preindexed_per_cell:
                    cell_map = fusion_groups.get(cell_name)
                    raw_lk = (cell_map.get(lk, ()) if isinstance(
                        cell_map, Mapping) else ())
                else:
                    raw_lk = fusion_groups.get(lk, ())
                resolved_groups = _resolve_preindexed_groups_for_layer(
                    lg0, raw_lk, pol)
            else:
                resolved_groups = _resolve_declarative_groups_for_layer(
                    lg0,
                    fusion_groups,
                    pol,
                    warnings_out,
                    matched_group_ids,
                    single_cell=single_cell,
                )

            # Validate convexity/acyclicity on pass 0
            if validate_convexity:
                n_nodes = len(lg0.nodes)
                node_to_grp = [0] * n_nodes
                grp_labels = [g.group_id for g in resolved_groups]
                for g_i, rg in enumerate(resolved_groups):
                    for m_idx in rg.member_indices:
                        node_to_grp[m_idx] = g_i
                _check_quotient_acyclic(lg0, node_to_grp, len(resolved_groups),
                                        grp_labels)

            # Price each group across all chunk passes
            for rg in resolved_groups:
                is_multi = len(rg.member_indices) > 1
                sum_floor_ms = 0.0
                sum_mem_ms = 0.0
                sum_comp_ms = 0.0
                sum_mxu_ms = 0.0
                sum_vpu_ms = 0.0
                sum_comm_ms = 0.0
                sum_unfused_floor_ms = 0.0
                sum_act_saved_bytes = 0.0
                peak_act_bytes = 0.0
                peak_vmem_tiled = 0.0
                peak_vmem_untiled = 0.0
                grp_vmem_ok = True
                grp_req_tiling = False

                for plg in pass_lgs:
                    gp = _price_group_mask(
                        plg,
                        rg.g_mask,
                        rg.member_indices,
                        mxu_vpu_overlap=rg.mxu_vpu_overlap,
                        deduplicate_shared_inputs=pol.
                        deduplicate_shared_inputs,
                        deduplicate_kv_reads=pol.deduplicate_kv_reads,
                        allow_comm_fusion=rg.allow_comm_fusion,
                        vmem_usable_frac=pol.vmem_usable_frac,
                        compute_vmem=is_multi,
                    )
                    sum_floor_ms += gp.floor_ns / 1e6
                    sum_mem_ms += gp.mem_ns / 1e6
                    sum_comp_ms += gp.comp_ns / 1e6
                    sum_mxu_ms += gp.mxu_ns / 1e6
                    sum_vpu_ms += gp.vpu_ns / 1e6
                    sum_comm_ms += gp.comm_ns / 1e6
                    sum_act_saved_bytes += gp.act_bytes_saved
                    if gp.act_bytes > peak_act_bytes:
                        peak_act_bytes = gp.act_bytes
                    if gp.vmem_tiled_bytes > peak_vmem_tiled:
                        peak_vmem_tiled = gp.vmem_tiled_bytes
                    if gp.vmem_untiled_bytes > peak_vmem_untiled:
                        peak_vmem_untiled = gp.vmem_untiled_bytes
                    if not gp.vmem_feasible:
                        grp_vmem_ok = False
                    if gp.vmem_requires_tiling:
                        grp_req_tiling = True
                    # Unfused reference floor for this group's members
                    for m_idx in rg.member_indices:
                        um_ns = plg._n_umem[m_idx]
                        uc_ns = plg._n_ucomp[m_idx]
                        sum_unfused_floor_ms += (max(um_ns, uc_ns) +
                                                 plg._n_comm[m_idx]) / 1e6

                if is_multi and pol.enforce_vmem_feasibility and not grp_vmem_ok:
                    raise FusionValidationError(
                        f"Fusion group '{rg.group_id}' in layer_kind '{lk}'"
                        f" exceeds usable VMEM capacity"
                        f" ({peak_vmem_tiled / _MIB:.2f} MiB >"
                        f" {lg0.vmem_cap_bytes * pol.vmem_usable_frac / _MIB:.2f}"
                        " MiB).")

                if not grp_vmem_ok:
                    cell_all_vmem_ok = False

                cell_unfused_ms += sum_unfused_floor_ms * layer_mult
                cell_custom_ms += sum_floor_ms * layer_mult
                cell_act_saved_bytes += sum_act_saved_bytes * layer_mult

                if rg.is_explicit:
                    g_unit = ("mxu" if sum_mxu_ms > 0.0 else
                              ("vpu" if sum_vpu_ms > 0.0 else
                               lg0.nodes[rg.member_indices[0]].unit))
                    g_bound = op_table._bound_by(
                        sum_mem_ms,
                        sum_comp_ms,
                        sum_comm_ms,
                        g_unit,
                        mxu_ms=sum_mxu_ms,
                        vpu_ms=sum_vpu_ms,
                    )
                    groups_summary.append({
                        "id":
                        rg.group_id,
                        "cell":
                        cell_name,
                        "layer_kind":
                        lk,
                        "member_op_ids":
                        [lg0.nodes[i].op_id for i in rg.member_indices],
                        "unfused_floor_ms":
                        sum_unfused_floor_ms,
                        "fused_floor_ms":
                        sum_floor_ms,
                        "delta_ms":
                        sum_floor_ms - sum_unfused_floor_ms,
                        "act_bytes_saved_mib":
                        sum_act_saved_bytes / _MIB,
                        "bound_by":
                        g_bound,
                        "vmem_feasible":
                        grp_vmem_ok,
                        "vmem_requires_tiling":
                        grp_req_tiling,
                        "vmem_tiled_mib":
                        peak_vmem_tiled / _MIB,
                        "vmem_untiled_mib":
                        peak_vmem_untiled / _MIB,
                        "vmem_capacity_mib":
                        lg0.vmem_cap_bytes / _MIB,
                    })

                if build_rows:
                    if not is_multi:
                        m_idx = rg.member_indices[0]
                        n0 = lg0.nodes[m_idx]
                        lat_ms = sum(plg.nodes[m_idx].ici_latency_ns / 1e6
                                     for plg in pass_lgs)
                        bw_ms = sum(plg.nodes[m_idx].ici_bw_ns / 1e6
                                    for plg in pass_lgs)
                        w_mib = n0.weight_resident_bytes / _MIB
                        kv_mib = max(
                            (plg.nodes[m_idx].kv_resident_bytes
                             for plg in pass_lgs),
                            default=0.0,
                        ) / _MIB
                        act_mib = max(
                            (plg.nodes[m_idx].act_mib_unfused
                             for plg in pass_lgs),
                            default=0.0,
                        )
                        bound = op_table._bound_by(
                            sum_mem_ms,
                            sum_comp_ms,
                            sum_comm_ms,
                            n0.unit,
                            mxu_ms=sum_mxu_ms,
                            vpu_ms=sum_vpu_ms,
                        )
                        all_rows.append(
                            op_table._build_op_row(
                                cell_name=cell_name,
                                kind_key=lk,
                                count_per_step=count_per_step,
                                role=n0.role,
                                operator=n0.operator,
                                op_id=n0.op_id,
                                parent=None,
                                unit=n0.unit,
                                floor_ms=sum_floor_ms,
                                layer_total_ms=sum_floor_ms * layer_mult,
                                mem_ms=sum_mem_ms,
                                comp_ms=sum_comp_ms,
                                ici_ms=sum_comm_ms,
                                lat_ms=lat_ms,
                                bw_ms=bw_ms,
                                bound_by=bound,
                                act_mib=act_mib,
                                weight_mib=w_mib,
                                kv_mib=kv_mib,
                                n_passes=n_passes,
                                shape=op_table._reconcile_pass_shape([
                                    plg.nodes[m_idx].shape for plg in pass_lgs
                                ]),
                                comment=n0.comment,
                            ))
                        if n0.role == "fused" and n0.sub_ops:
                            for s_idx, sub in enumerate(n0.sub_ops):
                                s_across = [
                                    plg.nodes[m_idx].sub_ops[s_idx]
                                    for plg in pass_lgs
                                ]
                                s_mem = sum(o.memory_time_ns / 1e6
                                            for o in s_across)
                                s_comp = sum(o.compute_time_ns / 1e6
                                             for o in s_across)
                                s_floor = sum(
                                    max(o.memory_time_ns, o.compute_time_ns) /
                                    1e6 for o in s_across)
                                all_rows.append(
                                    op_table._build_op_row(
                                        cell_name=cell_name,
                                        kind_key=lk,
                                        count_per_step=count_per_step,
                                        role="sub",
                                        operator=sub.operator,
                                        op_id=sub.op_id,
                                        parent=n0.operator,
                                        unit=sub.unit,
                                        floor_ms=s_floor,
                                        layer_total_ms=s_floor * layer_mult,
                                        mem_ms=s_mem,
                                        comp_ms=s_comp,
                                        ici_ms=0.0,
                                        lat_ms=0.0,
                                        bw_ms=0.0,
                                        bound_by=op_table._bound_by(
                                            s_mem, s_comp, 0.0, sub.unit),
                                        act_mib=max(
                                            (o.act_bytes for o in s_across),
                                            default=0.0) / _MIB,
                                        weight_mib=sub.weight_resident_bytes /
                                        _MIB,
                                        kv_mib=max((o.kv_resident_bytes
                                                    for o in s_across),
                                                   default=0.0) / _MIB,
                                        n_passes=n_passes,
                                        shape=op_table._reconcile_pass_shape(
                                            [o.shape for o in s_across]),
                                        comment=sub.comment,
                                    ))
                    else:
                        parent_label = f"Fused: {rg.group_id}"
                        g_unit = ("mxu" if sum_mxu_ms > 0.0 else
                                  ("vpu" if sum_vpu_ms > 0.0 else
                                   lg0.nodes[rg.member_indices[0]].unit))
                        g_bound = op_table._bound_by(
                            sum_mem_ms,
                            sum_comp_ms,
                            sum_comm_ms,
                            g_unit,
                            mxu_ms=sum_mxu_ms,
                            vpu_ms=sum_vpu_ms,
                        )
                        lat_ms = sum(
                            sum(plg.nodes[i].ici_latency_ns / 1e6
                                for i in rg.member_indices)
                            for plg in pass_lgs)
                        bw_ms = sum(
                            sum(plg.nodes[i].ici_bw_ns / 1e6
                                for i in rg.member_indices)
                            for plg in pass_lgs)
                        w_mib = sum(lg0.nodes[i].weight_resident_bytes
                                    for i in rg.member_indices) / _MIB
                        kv_mib = max(
                            (sum(plg.nodes[i].kv_resident_bytes
                                 for i in rg.member_indices)
                             for plg in pass_lgs),
                            default=0.0,
                        ) / _MIB
                        all_rows.append(
                            op_table._build_op_row(
                                cell_name=cell_name,
                                kind_key=lk,
                                count_per_step=count_per_step,
                                role="fused",
                                operator=parent_label,
                                op_id=f"fused::{rg.group_id}",
                                parent=None,
                                unit=g_unit,
                                floor_ms=sum_floor_ms,
                                layer_total_ms=sum_floor_ms * layer_mult,
                                mem_ms=sum_mem_ms,
                                comp_ms=sum_comp_ms,
                                ici_ms=sum_comm_ms,
                                lat_ms=lat_ms,
                                bw_ms=bw_ms,
                                bound_by=g_bound,
                                act_mib=peak_act_bytes / _MIB,
                                weight_mib=w_mib,
                                kv_mib=kv_mib,
                                n_passes=n_passes,
                                shape=None,
                                comment=(f"Custom fusion group '{rg.group_id}'"
                                         f" ({len(rg.member_indices)} ops)"),
                                extra={
                                    "fusion_group_id": rg.group_id,
                                    "mxu_ms": sum_mxu_ms,
                                    "vpu_ms": sum_vpu_ms,
                                    "act_bytes_saved_mib":
                                    sum_act_saved_bytes / _MIB,
                                    "vmem_feasible": grp_vmem_ok,
                                    "vmem_requires_tiling": grp_req_tiling,
                                    "vmem_tiled_mib": peak_vmem_tiled / _MIB,
                                    "vmem_untiled_mib":
                                    peak_vmem_untiled / _MIB,
                                },
                            ))
                        for m_idx in rg.member_indices:
                            mn = lg0.nodes[m_idx]
                            s_mem = sum(plg._n_umem[m_idx] / 1e6
                                        for plg in pass_lgs)
                            s_comp = sum(plg._n_ucomp[m_idx] / 1e6
                                         for plg in pass_lgs)
                            s_comm = sum(plg._n_comm[m_idx] / 1e6
                                         for plg in pass_lgs)
                            s_lat = sum(plg.nodes[m_idx].ici_latency_ns / 1e6
                                        for plg in pass_lgs)
                            s_bw = sum(plg.nodes[m_idx].ici_bw_ns / 1e6
                                       for plg in pass_lgs)
                            s_floor = sum(
                                (max(plg._n_umem[m_idx], plg._n_ucomp[m_idx]) +
                                 plg._n_comm[m_idx]) / 1e6 for plg in pass_lgs)
                            all_rows.append(
                                op_table._build_op_row(
                                    cell_name=cell_name,
                                    kind_key=lk,
                                    count_per_step=count_per_step,
                                    role="sub",
                                    operator=mn.operator,
                                    op_id=mn.op_id,
                                    parent=parent_label,
                                    unit=mn.unit,
                                    floor_ms=s_floor,
                                    layer_total_ms=s_floor * layer_mult,
                                    mem_ms=s_mem,
                                    comp_ms=s_comp,
                                    ici_ms=s_comm,
                                    lat_ms=s_lat,
                                    bw_ms=s_bw,
                                    bound_by=op_table._bound_by(
                                        s_mem,
                                        s_comp,
                                        s_comm,
                                        mn.unit,
                                        mxu_ms=sum(plg._n_mxu[m_idx] / 1e6
                                                   for plg in pass_lgs),
                                        vpu_ms=sum(plg._n_vpu[m_idx] / 1e6
                                                   for plg in pass_lgs),
                                    ),
                                    act_mib=max(
                                        (plg.nodes[m_idx].act_mib_unfused
                                         for plg in pass_lgs),
                                        default=0.0),
                                    weight_mib=mn.weight_resident_bytes / _MIB,
                                    kv_mib=max(
                                        (plg.nodes[m_idx].kv_resident_bytes
                                         for plg in pass_lgs),
                                        default=0.0) / _MIB,
                                    n_passes=n_passes,
                                    shape=op_table._reconcile_pass_shape([
                                        plg.nodes[m_idx].shape
                                        for plg in pass_lgs
                                    ]),
                                    comment=mn.comment,
                                ))

        speedup = (cell_unfused_ms /
                   cell_custom_ms if cell_custom_ms > 0.0 else 1.0)
        by_cell[cell_name] = {
            "unfused_f1_total_ms": cell_unfused_ms,
            "custom_fused_total_ms": cell_custom_ms,
            "speedup_vs_unfused_x": speedup,
            "delta_vs_unfused_ms": cell_custom_ms - cell_unfused_ms,
            "hbm_act_bytes_saved_mib": cell_act_saved_bytes / _MIB,
            "all_groups_vmem_feasible": cell_all_vmem_ok,
        }
        total_step_ms += cell_custom_ms

    # Check that every declarative group matched at least one layer_kind
    if not is_preindexed:
        for g in fusion_groups:
            gid = str(g.get("id") or "").strip()
            if gid and gid not in matched_group_ids:
                all_lks = sorted({
                    lk
                    for cg in op_graph.cells.values()
                    for lk in cg.layer_kinds
                })
                avail_by_lk: dict[str, list[str]] = {}
                for lk in all_lks:
                    union_oids: set[str] = set()
                    for cg in op_graph.cells.values():
                        if lk in cg.layer_kinds:
                            union_oids.update(
                                cg.layer_kinds[lk].op_id_to_idx.keys())
                    avail_by_lk[lk] = sorted(union_oids)
                raise FusionValidationError(
                    f"Fusion group '{gid}' matched zero layer_kinds (ops="
                    f"{g.get('ops')!r}, layer_kinds={g.get('layer_kinds')!r})."
                    f" Available op_ids by layer_kind: {avail_by_lk}")

    return FusionEvalResult(
        total_step_ms=total_step_ms,
        by_cell=by_cell,
        groups=groups_summary,
        rows=all_rows,
        policy=pol.to_dict(),
        warnings=warnings_out,
    )


def maximal_non_barrier_groups(
    op_graph: OpGraph,
) -> dict[str, list[frozenset[int]]] | dict[str, dict[str,
                                                      list[frozenset[int]]]]:
    """Returns maximal non-barrier connected segments (flat for 1 cell, per-cell for multi-cell)."""
    if not op_graph.cells:
        return {}
    out_by_cell: dict[str, dict[str, list[frozenset[int]]]] = {
        cell_name: {
            lk: [
                frozenset(c) for c in _split_group_at_barriers(
                    lg, [n.idx for n in lg.nodes if not n.is_barrier])
                if len(c) > 1
            ]
            for lk, lg in cgraph.layer_kinds.items()
        }
        for cell_name, cgraph in op_graph.cells.items()
    }
    if len(out_by_cell) == 1:
        return next(iter(out_by_cell.values()))
    return out_by_cell
