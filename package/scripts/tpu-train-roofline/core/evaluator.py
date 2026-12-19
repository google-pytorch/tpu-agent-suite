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
"""Safe AST formula evaluator and symbol substitutor for analytic_roofline components."""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable
from typing import Any

from core.collective import evaluate_comm_term
from core.types import ComponentContext, ComponentOutput

_SAFE_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_SAFE_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _ceil_div(a: float, b: float) -> int:
    return math.ceil(a / b)


def _pad_to(val: float, multiple: float) -> float:
    if multiple <= 0:
        return val
    return float(math.ceil(val / multiple) * multiple)


_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "max": max,
    "min": min,
    "ceil": math.ceil,
    "floor": math.floor,
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "int": int,
    "float": float,
    "log2": math.log2,
    "ceil_div": _ceil_div,
    "pad_to": _pad_to,
}


class FormulaEvaluationError(ValueError):
    """Raised when a formula string contains invalid syntax or unknown symbols."""


def _eval_node(node: ast.AST, symbols: dict[str, float | int]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, symbols)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id not in symbols:
            raise FormulaEvaluationError(
                f"Unknown symbol '{node.id}' in formula")
        return float(symbols[node.id])
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _SAFE_BIN_OPS:
            raise FormulaEvaluationError(
                f"Unsupported binary operator: {op_type.__name__}")
        left = _eval_node(node.left, symbols)
        right = _eval_node(node.right, symbols)
        return float(_SAFE_BIN_OPS[op_type](left, right))
    if isinstance(node, ast.UnaryOp):
        uop_type = type(node.op)
        if uop_type not in _SAFE_UNARY_OPS:
            raise FormulaEvaluationError(
                f"Unsupported unary operator: {uop_type.__name__}")
        return float(_SAFE_UNARY_OPS[uop_type](_eval_node(
            node.operand, symbols)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func_name = node.func.id
        if func_name not in _SAFE_FUNCS:
            raise FormulaEvaluationError(
                f"Unsupported function '{func_name}' in formula")
        args = [_eval_node(arg, symbols) for arg in node.args]
        return float(_SAFE_FUNCS[func_name](*args))
    raise FormulaEvaluationError(
        f"Unsupported AST construct: {type(node).__name__}")


def eval_formula(formula: str, symbols: dict[str, float | int]) -> float:
    """Safely evaluates an algebraic formula string against ``symbols``."""
    cleaned = formula.strip()
    if not cleaned:
        return 0.0
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise FormulaEvaluationError(
            f"Syntax error in formula '{formula}': {exc}") from exc
    return _eval_node(tree, symbols)


_IDENTIFIER_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")


def _format_num(val: float | int) -> str:
    if isinstance(val, int) or (isinstance(val, float) and val.is_integer()):
        return str(int(val))
    return f"{val:g}"


def substitute_formula(formula: str, symbols: dict[str, float | int]) -> str:
    """Replaces symbol identifiers in ``formula`` with their numeric values."""

    def _repl(match: re.Match[str]) -> str:
        ident = match.group(1)
        if ident in _SAFE_FUNCS:
            return ident
        if ident in symbols:
            return _format_num(symbols[ident])
        return ident

    return _IDENTIFIER_RE.sub(_repl, formula.strip())


def evaluate_component(output: ComponentOutput,
                       ctx: ComponentContext) -> ComponentOutput:
    """Evaluates all terms and static footprint formulas in ``output`` using ``ctx``."""
    # Merge context symbols with any numeric component-local params
    merged_symbols: dict[str, float | int] = dict(ctx.symbols)
    for k, v in ctx.params.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            merged_symbols[k] = v

    if output.instance_id == "" and ctx.instance_id:
        output.instance_id = ctx.instance_id

    output.layer_count = max(
        int(round(eval_formula(output.layer_count_formula, merged_symbols))),
        0)

    mxu_flops = 0.0
    vpu_flops = 0.0
    mxu_time_ns = 0.0
    vpu_time_ns = 0.0
    compute_time_ns = 0.0

    for term in output.compute_terms:
        term.flops = eval_formula(term.formula, merged_symbols)
        term.substituted_formula = substitute_formula(term.formula,
                                                      merged_symbols)
        if term.pipe not in merged_symbols:
            raise FormulaEvaluationError(
                f"Hardware pipe '{term.pipe}' not found in symbol table for"
                f" ComputeTerm '{term.name}'")
        peak_tflops = float(merged_symbols[term.pipe])

        # Honor mxu_contraction_padding convention when contraction dim < MXU_DIM.
        # D: systolic MXU tiles pad short contraction dimensions up to MXU_DIM
        # (e.g., 256 on TPU v6e / TPU7x [CT-arch]).
        if (ctx.conventions.mxu_contraction_padding
                and term.contraction_dim_formula
                and "VPU" not in term.pipe.upper()):
            mxu_dim = float(merged_symbols["MXU_DIM"])
            c_dim_pad = eval_formula(term.contraction_dim_formula,
                                     merged_symbols)
            if 0.0 < c_dim_pad < mxu_dim:
                term.flops *= mxu_dim / c_dim_pad

        # Honor attention_low_contraction_half_rate convention when the contraction
        # dim is <= MXU_DIM / 2.
        # D: a contraction dim <= MXU_DIM / 2 fills at most half of an
        # MXU_DIM x MXU_DIM systolic array (256 x 256 on TPU v6e / TPU7x [CT-arch]).
        if (ctx.conventions.attention_low_contraction_half_rate
                and not ctx.conventions.mxu_contraction_padding
                and term.op_kind == "attention"):
            half_mxu = float(merged_symbols["MXU_DIM"]) / 2.0
            c_dim = (eval_formula(term.contraction_dim_formula, merged_symbols)
                     if term.contraction_dim_formula else float(
                         merged_symbols["D_h"]))
            if c_dim <= half_mxu:
                peak_tflops *= 0.5

        term.peak_tflops = peak_tflops
        # flops / (TFLOP/s * 1e12) * 1e9 ns/s = flops / (peak_tflops * 1e3)
        term.time_ns = term.flops / (peak_tflops *
                                     1e3) if peak_tflops > 0 else 0.0
        compute_time_ns += term.time_ns
        if "VPU" in term.pipe.upper():
            vpu_flops += term.flops
            vpu_time_ns += term.time_ns
        else:
            mxu_flops += term.flops
            mxu_time_ns += term.time_ns

    total_hbm_bytes = 0.0
    unavoidable_hbm_bytes = 0.0
    memory_time_ns = 0.0
    megakernel_memory_time_ns = 0.0

    for mterm in output.memory_terms:
        mterm.bytes_transferred = eval_formula(mterm.formula, merged_symbols)
        mterm.substituted_formula = substitute_formula(mterm.formula,
                                                       merged_symbols)
        if mterm.pipe not in merged_symbols:
            raise FormulaEvaluationError(
                f"Hardware pipe '{mterm.pipe}' not found in symbol table for"
                f" MemoryTerm '{mterm.name}'")
        bw_gbs = float(merged_symbols[mterm.pipe])
        mterm.bw_gbs = bw_gbs
        # bytes / (GB/s * 1e9) * 1e9 ns/s = bytes / bw_gbs
        mterm.time_ns = mterm.bytes_transferred / bw_gbs if bw_gbs > 0 else 0.0
        if mterm.pipe == "BW_HBM":
            total_hbm_bytes += mterm.bytes_transferred
            memory_time_ns += mterm.time_ns
            if mterm.tensor_class != "activation":
                unavoidable_hbm_bytes += mterm.bytes_transferred
                megakernel_memory_time_ns += mterm.time_ns

    total_comm_bytes = 0.0
    tp_ep_comm_time_ns = 0.0
    fsdp_comm_time_ns = 0.0
    dp_comm_time_ns = 0.0
    ep_comm_time_ns = 0.0
    dcn_dp_comm_time_ns = 0.0
    fwd_fsdp_ag_time_ns = 0.0

    for cterm in output.comm_terms:
        evaluate_comm_term(cterm,
                           merged_symbols,
                           ctx.conventions,
                           params=ctx.params)
        total_comm_bytes += cterm.effective_comm_bytes
        if cterm.comm_group == "fsdp":
            fsdp_comm_time_ns += cterm.time_ns
            if cterm.collective_type == "AllGather":
                fwd_fsdp_ag_time_ns += cterm.time_ns / max(
                    cterm.num_calls, 1.0)
        elif cterm.comm_group == "dp":
            dp_comm_time_ns += cterm.time_ns
            if cterm.pipe == "BW_DCN":
                dcn_dp_comm_time_ns += cterm.time_ns
        else:
            tp_ep_comm_time_ns += cterm.time_ns
            if cterm.axis == "EP":
                ep_comm_time_ns += cterm.time_ns

    output.mxu_flops = mxu_flops
    output.vpu_flops = vpu_flops
    output.total_flops = mxu_flops + vpu_flops
    output.total_hbm_bytes = total_hbm_bytes
    output.unavoidable_hbm_bytes = unavoidable_hbm_bytes
    output.total_comm_bytes = total_comm_bytes
    output.compute_time_ns = compute_time_ns
    output.mxu_time_ns = mxu_time_ns
    output.vpu_time_ns = vpu_time_ns
    output.memory_time_ns = memory_time_ns
    output.megakernel_memory_time_ns = megakernel_memory_time_ns
    output.tp_ep_comm_time_ns = tp_ep_comm_time_ns
    output.fsdp_comm_time_ns = fsdp_comm_time_ns
    output.dp_comm_time_ns = dp_comm_time_ns

    if ctx.conventions.comm_compute_overlap == "none":
        output.communication_time_ns = tp_ep_comm_time_ns
    else:
        output.communication_time_ns = (tp_ep_comm_time_ns +
                                        fsdp_comm_time_ns + dp_comm_time_ns)

    if ctx.conventions.ep_comm_compute_overlap == "serial":
        serial_ep = True
    elif ctx.conventions.ep_comm_compute_overlap == "overlapped":
        serial_ep = False
    else:  # "auto"
        serial_ep = (ctx.regime == "decode"
                     and ctx.conventions.ping_pong_microbatches <= 1)

    exposed_dp_comm_time_ns = 0.0
    if (ctx.regime in ("decode", "prefill") and serial_ep
            and ep_comm_time_ns > 0.0):
        non_ep_comm_ns = max(0.0,
                             output.communication_time_ns - ep_comm_time_ns)
        output.roofline_time_ns = (max(output.compute_time_ns,
                                       output.memory_time_ns, non_ep_comm_ns) +
                                   ep_comm_time_ns)
    elif (ctx.regime == "training"
          and ctx.conventions.comm_compute_overlap == "per_pass_module"
          and output.component_id != "head/optimizer_step"):
        bwd_fsdp_ns = max(0.0, output.fsdp_comm_time_ns - fwd_fsdp_ag_time_ns)
        local_dp_ns = max(0.0, output.dp_comm_time_ns - dcn_dp_comm_time_ns)
        if output.compute_time_ns == 0.0 and output.fsdp_comm_time_ns > 0.0:
            fwd_env = max(0.5 * output.memory_time_ns, fwd_fsdp_ag_time_ns)
            bwd_env_no_dp = max(0.5 * output.memory_time_ns, bwd_fsdp_ns)
            bwd_env = max(0.5 * output.memory_time_ns,
                          bwd_fsdp_ns + local_dp_ns)
        else:
            has_remat = ((ctx.conventions.recompute_policy == "full")
                         or (output.component_id in (
                             "ffn/dense_ffn",
                             "ffn/moe",
                             "ffn/latent_moe",
                         ) and ctx.conventions.recompute_ffn_down_projection)
                         or (output.component_id == "head/lm_head"
                             and ctx.conventions.recompute_lm_head))
            # D: 1 forward pass out of 4 GEMM passes with rematerialization,
            # or 1 out of 3 without.
            f_fwd = 0.25 if has_remat else (1.0 / 3.0)
            f_bwd = 1.0 - f_fwd
            fwd_env = max(
                f_fwd * output.compute_time_ns,
                f_fwd * output.memory_time_ns,
                f_fwd * output.tp_ep_comm_time_ns + fwd_fsdp_ag_time_ns,
            )
            bwd_env_no_dp = max(
                f_bwd * output.compute_time_ns,
                f_bwd * output.memory_time_ns,
                f_bwd * output.tp_ep_comm_time_ns + bwd_fsdp_ns,
            )
            bwd_env = max(
                bwd_env_no_dp,
                f_bwd * output.tp_ep_comm_time_ns + bwd_fsdp_ns + local_dp_ns,
            )
        output.roofline_time_ns = fwd_env + bwd_env + dcn_dp_comm_time_ns
        exposed_dp_comm_time_ns = (max(0.0, bwd_env - bwd_env_no_dp) +
                                   dcn_dp_comm_time_ns)
    elif (ctx.regime == "training"
          and ctx.conventions.comm_compute_overlap == "per_module"
          and dcn_dp_comm_time_ns > 0.0):
        non_dcn_comm_ns = max(
            0.0, output.communication_time_ns - dcn_dp_comm_time_ns)
        output.roofline_time_ns = (max(
            output.compute_time_ns, output.memory_time_ns, non_dcn_comm_ns) +
                                   dcn_dp_comm_time_ns)
        non_dp_comm_ns = max(
            0.0, output.communication_time_ns - output.dp_comm_time_ns)
        env_no_dp = max(output.compute_time_ns, output.memory_time_ns,
                        non_dp_comm_ns)
        exposed_dp_comm_time_ns = max(0.0, output.roofline_time_ns - env_no_dp)
    else:
        output.roofline_time_ns = max(
            output.compute_time_ns,
            output.memory_time_ns,
            output.communication_time_ns,
        )
        if ctx.regime == "training" and output.dp_comm_time_ns > 0.0:
            if ctx.conventions.comm_compute_overlap in ("default", "none"):
                exposed_dp_comm_time_ns = output.dp_comm_time_ns
            else:
                non_dp_comm_ns = max(
                    0.0, output.communication_time_ns - output.dp_comm_time_ns)
                env_no_dp = max(output.compute_time_ns, output.memory_time_ns,
                                non_dp_comm_ns)
                exposed_dp_comm_time_ns = max(
                    0.0, output.roofline_time_ns - env_no_dp)
    output.exposed_dp_comm_time_ns = exposed_dp_comm_time_ns

    if (output.compute_time_ns >= output.memory_time_ns
            and output.compute_time_ns >= output.communication_time_ns):
        output.bottleneck = "Compute"
    elif output.memory_time_ns >= output.communication_time_ns:
        output.bottleneck = "HBM Memory"
    else:
        output.bottleneck = "Communication"

    output.weight_bytes = eval_formula(output.weight_bytes_formula,
                                       merged_symbols)
    output.kv_cache_bytes = eval_formula(output.kv_cache_bytes_formula,
                                         merged_symbols)
    output.activation_stash_bytes = eval_formula(
        output.activation_stash_bytes_formula, merged_symbols)
    output.vmem_peak_bytes = eval_formula(output.vmem_peak_bytes_formula,
                                          merged_symbols)

    # Fallback OpDescriptor synthesis for primitive or custom kernel components
    if not output.op_descriptors and output.regime in ("prefill", "decode"):
        from core.types import (OpDescriptor, _slugify_comm_name,
                                make_comm_ops_from_terms)

        fallback_ops: list[OpDescriptor] = []
        is_step = output.layer_count_formula.strip() == "1"
        if output.compute_terms or output.memory_terms:
            is_vpu = bool(output.compute_terms) and all(
                "VPU" in t.pipe.upper() for t in output.compute_terms)
            act_b = sum(m.bytes_transferred for m in output.memory_terms
                        if m.tensor_class in ("activation", "io"))
            w_b = sum(m.bytes_transferred for m in output.memory_terms
                      if m.tensor_class == "weight")
            kv_b = sum(m.bytes_transferred for m in output.memory_terms
                       if m.tensor_class == "kv_cache")
            comp_slug = _slugify_comm_name(
                (output.instance_id or output.component_id
                 or "custom").strip(),
                default="custom",
            )
            fallback_ops.append(
                OpDescriptor(
                    operator=output.name or output.component_id,
                    role="op",
                    unit="vpu" if is_vpu else "mxu",
                    flops=output.total_flops,
                    compute_pipe=(output.compute_terms[0].pipe
                                  if output.compute_terms else
                                  ctx.proj_compute_pipe),
                    compute_time_ns=output.compute_time_ns,
                    act_bytes=act_b,
                    weight_read_bytes=w_b,
                    kv_read_bytes=kv_b,
                    memory_time_ns=output.memory_time_ns,
                    weight_resident_bytes=output.weight_bytes,
                    kv_resident_bytes=output.kv_cache_bytes,
                    shape=None,
                    comment="shape null: custom or primitive component",
                    is_per_step=is_step,
                    op_id=f"{output.component_id}::{comp_slug}",
                    component_id=output.component_id,
                ))
        fallback_ops.extend(
            make_comm_ops_from_terms(output.comm_terms,
                                     is_per_step=is_step,
                                     component_id=output.component_id))
        output.op_descriptors = fallback_ops

    return output
