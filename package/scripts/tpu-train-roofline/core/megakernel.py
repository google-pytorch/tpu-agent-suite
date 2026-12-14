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
"""MegaKernel roofline lower-bound calculator for analytic_roofline."""

from __future__ import annotations

from typing import Any

from core.types import ComponentOutput, Regime


def compute_megakernel_roofline(
    modules: list[ComponentOutput],
    regime: Regime,
    symbols: dict[str, float | int],
    standard_step_time_ms: float,
    *,
    mxu_vpu_overlap: str = "parallel",
) -> dict[str, Any]:
    """Computes both naive and unavoidable-memory MegaKernel rooflines and symbolic bounds."""
    if mxu_vpu_overlap not in ("parallel", "serial"):
        raise ValueError(
            f"Unsupported mxu_vpu_overlap {mxu_vpu_overlap!r}; expected"
            " 'parallel' or 'serial'.")
    bw_hbm = float(symbols["BW_HBM"])
    total_serial_compute_ns = 0.0
    total_mxu_ns = 0.0
    total_vpu_ns = 0.0
    total_all_mem_ns = 0.0
    total_unavoidable_mem_ns = 0.0
    total_comm_ns = 0.0

    total_all_hbm_bytes = 0.0
    total_unavoidable_hbm_bytes = 0.0
    unavoidable_weight_bytes = 0.0
    unavoidable_kv_bytes = 0.0
    unavoidable_other_bytes = 0.0

    for mod in modules:
        L = float(mod.layer_count)
        if L <= 0:
            continue
        total_serial_compute_ns += L * mod.compute_time_ns
        if mod.mxu_time_ns > 0.0 or mod.vpu_time_ns > 0.0:
            total_mxu_ns += L * mod.mxu_time_ns
            total_vpu_ns += L * mod.vpu_time_ns
        else:
            total_mxu_ns += L * mod.compute_time_ns
        total_all_mem_ns += L * mod.memory_time_ns
        total_unavoidable_mem_ns += L * mod.megakernel_memory_time_ns
        mod_comm_ns = mod.tp_ep_comm_time_ns + mod.fsdp_comm_time_ns
        if mod_comm_ns == 0.0 and mod.dp_comm_time_ns == 0.0:
            mod_comm_ns = mod.communication_time_ns
        total_comm_ns += L * mod_comm_ns

        total_all_hbm_bytes += L * mod.total_hbm_bytes
        total_unavoidable_hbm_bytes += L * mod.unavoidable_hbm_bytes

        for mterm in mod.memory_terms:
            if mterm.pipe != "BW_HBM":
                continue
            if mterm.tensor_class == "weight":
                unavoidable_weight_bytes += L * mterm.bytes_transferred
            elif mterm.tensor_class == "kv_cache":
                unavoidable_kv_bytes += L * mterm.bytes_transferred
            elif mterm.tensor_class != "activation":
                unavoidable_other_bytes += L * mterm.bytes_transferred

    total_compute_ns = (max(total_mxu_ns, total_vpu_ns) if mxu_vpu_overlap
                        == "parallel" else total_serial_compute_ns)

    # 1. Naive MegaKernel: fuses kernel barriers max(C_mk, sum M_all, sum N)
    naive_step_ns = max(total_compute_ns, total_all_mem_ns, total_comm_ns)
    naive_step_ms = naive_step_ns / 1e6
    if (naive_step_ns == total_compute_ns
            and total_compute_ns >= total_all_mem_ns
            and total_compute_ns >= total_comm_ns):
        naive_bottleneck = "Compute"
    elif naive_step_ns == total_all_mem_ns:
        naive_bottleneck = "HBM Memory"
    else:
        naive_bottleneck = "Communication"

    # 2. Unavoidable-Memory MegaKernel: intermediate activations stay in VMEM/SRAM
    unavoidable_step_ns = max(total_compute_ns, total_unavoidable_mem_ns,
                              total_comm_ns)
    unavoidable_step_ms = unavoidable_step_ns / 1e6
    if (unavoidable_step_ns == total_compute_ns
            and total_compute_ns >= total_unavoidable_mem_ns
            and total_compute_ns >= total_comm_ns):
        unavoidable_bottleneck = "Compute"
    elif unavoidable_step_ns == total_unavoidable_mem_ns:
        unavoidable_bottleneck = "HBM Memory"
    else:
        unavoidable_bottleneck = "Communication"

    naive_speedup = (standard_step_time_ms /
                     naive_step_ms if naive_step_ms > 0 else 1.0)
    unavoidable_speedup = (standard_step_time_ms / unavoidable_step_ms
                           if unavoidable_step_ms > 0 else 1.0)

    if regime == "decode":
        mem_formula = (
            "(active_parameter_bytes + batch_size * kv_cache_bytes_per_seq +"
            " io_bytes) / BW_HBM")
    elif regime == "prefill":
        mem_formula = (
            "(active_parameter_bytes + kv_cache_write_bytes + io_bytes) / BW_HBM"
        )
    else:
        mem_formula = (
            "(fwd_bwd_weight_bytes + gradient_bytes + optimizer_state_bytes"
            " + 2 * stashed_activation_bytes + io_bytes) / BW_HBM")

    compute_formula = ("max(sum(L_i * C_mxu_i), sum(L_i * C_vpu_i))"
                       if mxu_vpu_overlap == "parallel" else "sum(L_i * C_i)")

    return {
        "compute_time_ms": total_compute_ns / 1e6,
        "mxu_time_ms": total_mxu_ns / 1e6,
        "vpu_time_ms": total_vpu_ns / 1e6,
        "mxu_vpu_overlap": mxu_vpu_overlap,
        "communication_time_ms": total_comm_ns / 1e6,
        "naive": {
            "memory_bytes": total_all_hbm_bytes,
            "memory_time_ms": total_all_mem_ns / 1e6,
            "step_time_ms": naive_step_ms,
            "bottleneck": naive_bottleneck,
            "speedup_vs_per_kernel": naive_speedup,
        },
        "unavoidable_memory": {
            "memory_bytes": total_unavoidable_hbm_bytes,
            "weight_bytes": unavoidable_weight_bytes,
            "kv_cache_bytes": unavoidable_kv_bytes,
            "other_unavoidable_bytes": unavoidable_other_bytes,
            "memory_time_ms": total_unavoidable_mem_ns / 1e6,
            "step_time_ms": unavoidable_step_ms,
            "bottleneck": unavoidable_bottleneck,
            "speedup_vs_per_kernel": unavoidable_speedup,
            "memory_time_formula": mem_formula,
            "step_time_formula":
            f"max({compute_formula}, {mem_formula}, sum(L_i * N_i))",
            "effective_bw_hbm_gbs": bw_hbm,
        },
    }
