#!/usr/bin/env python3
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
"""Deterministic HBM Out of Memory (Error E1000) and Host RAM OOM Analyzer.

Parses XLA TPU HBM OOM allocation summaries (`Out of memory in memory space hbm`
Error E1000, `TPU TensorCore Hbm usage ... SparseCore Hbm usage ...`,
`Allocation (size=...) would exceed memory`), runtime HBM buffer exhaustion, and
Kubernetes container host RAM OOMs (`OOMKilled`, `exit code 137`) to classify
the OOM category and E1000 scenario (Scenario 1: TC vs SC balance, Scenario 2:
unexpectedly large >50% allocations, Scenario 3: aggregate allocations), extract
peak memory demand and top offending HLO operations/tags, and generate targeted
XLA/JAX mitigations.
"""

import argparse
import importlib
import json
import os
import re
import subprocess
import sys
from typing import Any

if __package__:
  log_query = importlib.import_module(".log_query", __package__)
else:
  sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
  log_query = importlib.import_module("log_query")

_UNIT_PAT = r"(?:[GMKT](?:i?B)?|bytes|B)"

_POD_BRACKET_RE = re.compile(
    r"^\s*(?:\[\d{4}-\d{2}-\d{2}[^\]]*\]\s*)?\[(?P<pod>[a-zA-Z0-9_.-]+)\]:"
)
_PEAK_MEM_RE = re.compile(
    r"(?:Peak memory usage|peak_memory_usage|Peak HBM usage)\s*[:=]\s*"
    rf"(?P<val>[0-9.]+\s*{_UNIT_PAT})",
    re.IGNORECASE,
)
_USED_OF_HBM_RE = re.compile(
    rf"Used\s+(?P<used>[0-9.]+\s*{_UNIT_PAT})\s+of\s+"
    rf"(?P<limit>[0-9.]+\s*{_UNIT_PAT})\s+hbm",
    re.IGNORECASE,
)
_EXCEEDED_HBM_RE = re.compile(
    r"(?:exceeding available bytes|Exceeded hbm capacity by)\s*[:=]?\s*"
    rf"(?P<excess>[0-9.]+\s*{_UNIT_PAT})",
    re.IGNORECASE,
)
_TRIED_ALLOC_RE = re.compile(
    r"(?:(?:tried to allocate|trying to allocate)\s+|"
    r"Allocation\s*\(size\s*=\s*)"
    rf"(?P<alloc>[0-9.]+\s*{_UNIT_PAT}?|\d+)\)?\s*"
    r"(?:would exceed memory\s*\(size\s*=\s*(?P<limit>\d+)\)|"
    rf"[^\n]*?(?:limit|capacity)\s*[:=]?\s*(?P<limit2>[0-9.]+\s*{_UNIT_PAT}))?",
    re.IGNORECASE,
)
_CATEGORY_BYTES_RE = {
    "tensorcore_hbm": re.compile(
        r"(?:TPU\s+)?(?:TensorCore|TC)\s+HBM(?:\s+usage)?\s*[:=]?\s*"
        rf"(?P<val>[0-9.]+\s*{_UNIT_PAT})",
        re.IGNORECASE,
    ),
    "sparsecore_hbm": re.compile(
        r"(?:SparseCore\s+HBM(?:\s+usage)?|sparse_core[^\n:]*hbm|"
        r"SC\s+HBM(?:\s+usage)?|sc_hbm)\s*[:=]?\s*"
        rf"(?P<val>[0-9.]+\s*{_UNIT_PAT})",
        re.IGNORECASE,
    ),
    "temporaries": re.compile(
        r"(?:Temporaries|Temporary buffers|Activations)\s*[:=]\s*"
        rf"(?P<val>[0-9.]+\s*{_UNIT_PAT})",
        re.IGNORECASE,
    ),
    "parameters": re.compile(
        r"(?:Arguments|Parameters|Weights|Input/Output arguments)\s*[:=]\s*"
        rf"(?P<val>[0-9.]+\s*{_UNIT_PAT})",
        re.IGNORECASE,
    ),
    "outputs": re.compile(
        r"(?:Outputs|Output buffers)\s*[:=]\s*"
        rf"(?P<val>[0-9.]+\s*{_UNIT_PAT})",
        re.IGNORECASE,
    ),
    "aliases": re.compile(
        r"(?:Aliases|Aliased buffers)\s*[:=]\s*"
        rf"(?P<val>[0-9.]+\s*{_UNIT_PAT})",
        re.IGNORECASE,
    ),
}
_HASH_ALLOC_RE = re.compile(
    r"(?P<id>#allocation\d+)\s*\[(?P<body>(?:[^'\[\]]|'[^']*'|\[[^\]]*\])+)\]"
)
_SINGLE_ALLOC_SIZE_RE = re.compile(
    r"(?:allocation|buffer)\s+(?:#allocation\d+|#?\d+)\s*[:=]?\s*"
    rf"(?P<val>[0-9.]+\s*{_UNIT_PAT})",
    re.IGNORECASE,
)
_ALLOCATION_LINE_RE = re.compile(
    r"(#allocation\d+\s*\[(?:[^'\[\]]|'[^']*'|\[[^\]]*\])+\]|"
    r"(?:fusion|all-gather|all-reduce|reduce-scatter|custom-call|convolution|"
    r"dot|parameter|tuple|bitcast|reshape|transpose|broadcast|slice|"
    r"dynamic-slice|sort|while|conditional)\.[0-9a-zA-Z_.-]+"
    r"(?:\s*\[[^\]]+\])?|"
    r"tag\s*=\s*'[^']+')"
)
_SHAPE_RE = re.compile(
    r"\b(?P<dtype>bf16|f32|f16|f64|s64|u64|s32|u32|s16|u16|s8|u8|pred|"
    r"f8e4m3b11fnuz|f8e4m3fn|f8e5m2)"
    r"\[(?P<dims>[0-9,]+)\](?:\{[0-9,:T() ]+\})?"
)
_TAG_OR_LABEL_RE = re.compile(
    r"(?:tag|label|XLA label)\s*[:=]\s*['\"]?(?P<tag>[^'\"\],;\n]+)['\"]?",
    re.IGNORECASE,
)

_DTYPE_BYTES = {
    "f64": 8,
    "s64": 8,
    "u64": 8,
    "f32": 4,
    "s32": 4,
    "u32": 4,
    "bf16": 2,
    "f16": 2,
    "s16": 2,
    "u16": 2,
    "s8": 1,
    "u8": 1,
    "pred": 1,
    "f8e4m3b11fnuz": 1,
    "f8e4m3fn": 1,
    "f8e5m2": 1,
}

REMATERIALIZATION_FLAGS = (
    "--xla_tpu_max_hbm_size_mib=<mib>",
    "--xla_tpu_rematerialization_algo=PEAK_PRIORITY",
    "--xla_tpu_rematerialization_max_block_size_limit=32",
    "--xla_tpu_rematerialization_block_effort_factor=10.0",
    "--xla_tpu_pre_fusion_remat=true",
)


def _parse_size_to_bytes(size_str: str | None) -> float:
  """Converts a human-readable or integer byte string into float bytes."""
  if not size_str:
    return 0.0
  cleaned = size_str.strip()
  paren_match = re.search(r"\((\d+)\s*bytes\)", cleaned)
  if paren_match:
    return float(paren_match.group(1))
  m = re.fullmatch(
      r"(?P<num>[0-9.]+)\s*(?P<unit>[GMKT](?:i?B)?|bytes|B)?",
      cleaned,
      re.IGNORECASE,
  )
  if not m:
    return 0.0
  num = float(m.group("num"))
  unit = (m.group("unit") or "B").upper()
  multipliers = {
      "B": 1.0,
      "BYTES": 1.0,
      "K": 1024.0,
      "KB": 1e3,
      "KIB": 1024.0,
      "M": 1024.0**2,
      "MB": 1e6,
      "MIB": 1024.0**2,
      "G": 1024.0**3,
      "GB": 1e9,
      "GIB": 1024.0**3,
      "T": 1024.0**4,
      "TB": 1e12,
      "TIB": 1024.0**4,
  }
  return num * multipliers.get(unit, 1.0)


def _format_bytes_gib(num_bytes: float) -> str:
  """Formats raw byte count as GiB string."""
  gib = num_bytes / (1024.0**3)
  return f"{gib:.2f}GiB ({int(num_bytes)} bytes)"


def _estimate_shape_bytes(shape_str: str) -> float:
  """Estimates byte size of an XLA tensor shape (e.g. u8[327680,327680])."""
  m = _SHAPE_RE.search(shape_str)
  if not m:
    return 0.0
  dtype = m.group("dtype").lower()
  elem_bytes = _DTYPE_BYTES.get(dtype, 0)
  if elem_bytes <= 0:
    return 0.0
  dims_raw = [d.strip() for d in m.group("dims").split(",") if d.strip()]
  if not dims_raw:
    return 0.0
  total = float(elem_bytes)
  for d in dims_raw:
    if not d.isdigit():
      return 0.0
    total *= float(d)
  return total


def _parse_allocation_entries(
    log_text: str,
) -> list[dict[str, Any]]:
  """Parses `#allocationN [shape = '...', space=hbm, ...]` entries from logs."""
  entries: list[dict[str, Any]] = []
  for m in _HASH_ALLOC_RE.finditer(log_text):
    alloc_id = m.group("id")
    body = m.group("body")
    shape_m = re.search(r"shape\s*=\s*'([^']+)'", body)
    space_m = re.search(r"space\s*=\s*([a-zA-Z0-9_]+)", body)
    size_m = re.search(r"size\s*=\s*([^\s,\]]+)", body)
    tag_m = re.search(r"(?:tag|label)\s*=\s*'([^']+)'", body)

    shape_val = shape_m.group(1) if shape_m else ""
    space_val = space_m.group(1) if space_m else ""
    raw_size = size_m.group(1) if size_m else ""
    tag_val = tag_m.group(1) if tag_m else ""

    size_bytes = 0.0
    if raw_size:
      low_size = raw_size.lower()
      if low_size.startswith("0x"):
        if low_size != "0xffffffffffffffff":
          try:
            size_bytes = float(int(low_size, 16))
          except ValueError:
            size_bytes = 0.0
      else:
        size_bytes = _parse_size_to_bytes(raw_size)

    if size_bytes <= 0.0 and shape_val:
      size_bytes = _estimate_shape_bytes(shape_val)

    entries.append({
        "allocation_id": alloc_id,
        "shape": shape_val,
        "space": space_val,
        "raw_size": raw_size,
        "size_bytes": size_bytes,
        "tag": tag_val,
    })
  return entries


def _build_scenario_3_interventions() -> dict[str, list[str]]:
  """Builds structured Scenario 3A-3F interventions from the 3P E1000 guide."""
  return {
      "3a_adjust_configuration": [
          (
              "reduce_batch_size: Reduce global or per-chip batch size"
              " (retune learning rate/momentum/optimizer hyperparameters)."
          ),
          (
              "micro_batching: Split each batch of size M into n micro-batches"
              " and accumulate gradients to cut activation memory to M/n."
          ),
          (
              "donate_argnums: Pass donate_argnums to jax.jit to alias input"
              " buffers with matching outputs in-place."
          ),
          (
              "bfloat16: Enable mixed precision (bfloat16) or quantization"
              " (int8) for the largest float32 tensors."
          ),
      ],
      "3b_architecture_and_sharding": [
          (
              "larger_topology: Switch to newer TPU generations with more HBM"
              " per chip or shard weights across a larger chip topology."
          ),
          (
              "sharding_hints: Apply data/tensor/pipeline parallelism and"
              " constrain intermediate shardings in jitted code."
          ),
          (
              "cpu_host_offloading: Offload activations or optimizer states to"
              " CPU host RAM as a last resort (impacts step time)."
          ),
      ],
      "3c_tensor_padding_alignment": [
          (
              "align_dimensions_128x8: Audit shapes in XProf Memory Viewer and"
              " align large tensor dimensions to multiples of 128 (minor-most)"
              " and 8 (second-minor) to avoid XLA padding waste."
          ),
      ],
      "3d_memory_xla_flags": [
          (
              "Tune OpenXLA key memory flags"
              " (https://openxla.org/xla/flags_guidance#memory_flags) and"
              " --xla_tpu_impure_enable_packed_bf16_types_to_s32=false."
          ),
      ],
      "3e_rematerialization_and_checkpointing": [
          (
              "jax.checkpoint / jax.remat: Recompute forward activations on the"
              " backward pass to trade FLOPs for lower peak HBM."
          ),
          (
              "--xla_tpu_max_hbm_size_mib: Manually cap HBM size used by the"
              " XLA::Rematerialization pass."
          ),
          (
              "--xla_tpu_rematerialization_algo=PEAK_PRIORITY: Focus"
              " rematerialization efforts at peak memory usage points."
          ),
          (
              "--xla_tpu_rematerialization_max_block_size_limit=32: Increase"
              " maximum instructions per rematerialized block."
          ),
          (
              "--xla_tpu_rematerialization_block_effort_factor=10.0: Increase"
              " compile-time search effort for blocks to rematerialize."
          ),
          (
              "--xla_tpu_pre_fusion_remat=true: Enable an additional"
              " rematerialization pass before the fusion pass."
          ),
      ],
      "3f_advanced_profiling": [
          (
              "xprof_memory_viewer: Capture profiles with"
              " jax.profiler.trace('/tmp/xprof') and inspect 'HLO Ops at Peak"
              " Memory Allocation' via xprof --logdir=/tmp/xprof/ --port=6006."
          ),
      ],
  }


def analyze_hbm_oom_logs(
    log_text: str,
    workload_name: str = "",
    project_id: str = "",
) -> dict[str, Any]:
  """Analyzes log text for TPU HBM OOM (E1000) and Host RAM OOM signatures."""
  lines = log_text.splitlines()
  pods: list[str] = []
  for line in lines:
    pm = _POD_BRACKET_RE.search(line)
    if pm:
      pod = pm.group("pod")
      if pod not in pods:
        pods.append(pod)

  lower_text = log_text.lower()
  has_e1000_error = bool(
      re.search(r"\b(?:error(?:\s+code)?\s*:?\s*1000|e1000)\b", lower_text)
  )
  is_explicit_non_hbm = (
      "memory space vmem" in lower_text
      or "space=vmem" in lower_text
      or "space: vmem" in lower_text
      or "memory space host" in lower_text
  )
  has_resource_exhausted = (
      "resource_exhausted" in lower_text
      or "ran out of memory" in lower_text
      or "out of memory in memory space" in lower_text
      or "out of memory while trying to allocate" in lower_text
      or "out of memory for sparsecore" in lower_text
      or bool(
          re.search(
              r"out of memory[^\n]*(?:hbm|sparsecore|tensorcore|xla)",
              lower_text,
          )
      )
      or bool(
          re.search(
              r"(?:hbm|sparsecore|tensorcore|xla)[^\n]*out of memory",
              lower_text,
          )
      )
      or "would exceed memory" in lower_text
      or "exceeding available bytes" in lower_text
      or "exceeded hbm capacity" in lower_text
      or "hbm oom" in lower_text
      or "hbm exhaustion" in lower_text
  )
  has_hbm_or_xla_memory = (
      "memory space hbm" in lower_text
      or "space=hbm" in lower_text
      or "space: hbm" in lower_text
      or "hbm oom" in lower_text
      or "hbm usage" in lower_text
      or "hbm capacity" in lower_text
      or "tensorcore hbm" in lower_text
      or "sparsecore hbm" in lower_text
      or "xlaruntimeerror" in lower_text
      or "xlacompile" in lower_text
      or "xla:tpu" in lower_text
      or has_e1000_error
  )
  has_host_oom = (
      "oomkilled" in lower_text
      or "exit code 137" in lower_text
      or "memory cgroup out of memory" in lower_text
      or "host ram oom" in lower_text
  )
  has_compile_marker = (
      "xlacompile" in lower_text
      or "compile permanent error" in lower_text
      or "compiletimehbmoom" in lower_text
      or "compile time hbm oom" in lower_text
      or "compile time: hbm oom" in lower_text
      or "tensorcore hbm usage" in lower_text
      or "sparsecore hbm usage" in lower_text
      or "exceeded hbm capacity by" in lower_text
      or "allocation summary" in lower_text
      or "hbm memory usageest" in lower_text
  )
  has_runtime_marker = (
      "xlaexecute" in lower_text
      or "xlaruntimeerror" in lower_text
      or "would exceed memory" in lower_text
      or "out of memory while trying to allocate" in lower_text
      or "runtime allocation" in lower_text
      or "runtime hbm oom" in lower_text
      or "fragmentation" in lower_text
  )
  has_explicit_hbm_oom = (
      "memory space hbm" in lower_text
      or "exceeded hbm capacity" in lower_text
      or "hbm oom" in lower_text
      or (
          ("space=hbm" in lower_text or "space: hbm" in lower_text)
          and "memory space vmem" not in lower_text
          and "vmem oom" not in lower_text
      )
  )
  has_hbm_oom = (
      has_hbm_or_xla_memory
      and has_resource_exhausted
      and (has_explicit_hbm_oom or not is_explicit_non_hbm)
  )
  has_sparsecore_oom = (
      "sparsecore" in lower_text
      or "sparse_core" in lower_text
      or "xla_sc_" in lower_text
  ) and has_hbm_oom

  # 1. Classify OOM category
  if has_host_oom and not has_hbm_oom:
    oom_category = "host_ram_oom"
  elif has_hbm_oom:
    if has_runtime_marker and not has_compile_marker:
      oom_category = "runtime_hbm_oom"
    else:
      oom_category = "compile_time_hbm_oom"
  elif has_host_oom:
    oom_category = "host_ram_oom"
  else:
    oom_category = "unknown"

  # 2. Extract peak HBM bytes, device limit, excess bytes & category breakdowns
  peak_hbm_bytes: str | None = None
  device_limit_bytes: str | None = None
  excess_bytes: str | None = None
  single_tried_alloc_bytes = 0.0

  pm_match = _PEAK_MEM_RE.search(log_text)
  if pm_match:
    peak_hbm_bytes = pm_match.group("val").strip()

  used_match = _USED_OF_HBM_RE.search(log_text)
  if used_match:
    peak_hbm_bytes = used_match.group("used").strip()
    device_limit_bytes = used_match.group("limit").strip()

  ex_match = _EXCEEDED_HBM_RE.search(log_text)
  if ex_match:
    excess_bytes = ex_match.group("excess").strip()

  ta_match = _TRIED_ALLOC_RE.search(log_text)
  if ta_match:
    raw_alloc = ta_match.group("alloc").strip()
    single_tried_alloc_bytes = _parse_size_to_bytes(raw_alloc)
    if raw_alloc.isdigit() or re.search(r"^\d+\s*bytes$", raw_alloc, re.I):
      peak_hbm_bytes = _format_bytes_gib(single_tried_alloc_bytes)
    elif not peak_hbm_bytes:
      peak_hbm_bytes = raw_alloc
    raw_limit = ta_match.group("limit") or ta_match.group("limit2")
    if raw_limit:
      raw_limit = raw_limit.strip()
      if raw_limit.isdigit() or re.search(r"^\d+\s*bytes$", raw_limit, re.I):
        device_limit_bytes = _format_bytes_gib(_parse_size_to_bytes(raw_limit))
      elif not device_limit_bytes:
        device_limit_bytes = raw_limit

  allocation_breakdown: dict[str, str] = {}
  category_numeric: dict[str, float] = {}
  for cat, pat in _CATEGORY_BYTES_RE.items():
    m = pat.search(log_text)
    if m:
      val_str = m.group("val").strip()
      allocation_breakdown[cat] = val_str
      category_numeric[cat] = _parse_size_to_bytes(val_str)

  # Compute peak & limit for Signature A (TC + SC breakdown with excess bytes)
  has_tc_and_sc = (
      "tensorcore_hbm" in category_numeric
      and "sparsecore_hbm" in category_numeric
  )
  if has_tc_and_sc:
    dominant_cat = "tensorcore_hbm"
    if category_numeric["sparsecore_hbm"] >= category_numeric["tensorcore_hbm"]:
      dominant_cat = "sparsecore_hbm"
    unit_match = re.search(
        r"([GMKT](?:i?B)?|bytes|B)$",
        allocation_breakdown[dominant_cat],
        re.IGNORECASE,
    )
    unit_suffix = unit_match.group(1) if unit_match else "G"
    unit_scale = _parse_size_to_bytes(f"1{unit_suffix}") or (1024.0**3)
    total_tc_sc_bytes = (
        category_numeric["tensorcore_hbm"] + category_numeric["sparsecore_hbm"]
    )
    if not peak_hbm_bytes:
      peak_hbm_bytes = f"{total_tc_sc_bytes / unit_scale:.2f}{unit_suffix}"
    if excess_bytes and not device_limit_bytes:
      avail_bytes = total_tc_sc_bytes - _parse_size_to_bytes(excess_bytes)
      if avail_bytes > 0:
        device_limit_bytes = f"{avail_bytes / unit_scale:.2f}{unit_suffix}"

  peak_num_bytes = _parse_size_to_bytes(peak_hbm_bytes)
  limit_num_bytes = _parse_size_to_bytes(device_limit_bytes)
  if not excess_bytes and peak_num_bytes > limit_num_bytes > 0:
    diff_bytes = peak_num_bytes - limit_num_bytes
    if (
        peak_hbm_bytes
        and peak_hbm_bytes.endswith(")")
        and "GiB" in peak_hbm_bytes
    ):
      excess_bytes = _format_bytes_gib(diff_bytes)
    else:
      diff_gib = diff_bytes / (1024.0**3)
      excess_bytes = f"{diff_gib:.2f}G"

  peak_requested_bytes = peak_hbm_bytes

  # 3. Parse #allocationN entries, tags/labels, and individual allocation sizes
  parsed_allocations = _parse_allocation_entries(log_text)
  xla_labels: list[str] = []
  for entry in parsed_allocations:
    tag_val = entry.get("tag", "")
    if tag_val and tag_val not in xla_labels:
      xla_labels.append(tag_val)
  for tm in _TAG_OR_LABEL_RE.finditer(log_text):
    tag_str = tm.group("tag").strip()
    if tag_str and tag_str not in xla_labels:
      xla_labels.append(tag_str)

  max_single_alloc_bytes = single_tried_alloc_bytes
  for entry in parsed_allocations:
    space_val = (entry.get("space") or "").lower()
    if space_val and space_val != "hbm":
      continue
    eb = float(entry.get("size_bytes") or 0.0)
    if eb > max_single_alloc_bytes:
      max_single_alloc_bytes = eb
  for sm in _SINGLE_ALLOC_SIZE_RE.finditer(log_text):
    sb = _parse_size_to_bytes(sm.group("val"))
    if sb > max_single_alloc_bytes:
      max_single_alloc_bytes = sb
  if max_single_alloc_bytes <= 0.0:
    for sh_m in _SHAPE_RE.finditer(log_text):
      sh_bytes = _estimate_shape_bytes(sh_m.group(0))
      if sh_bytes > max_single_alloc_bytes:
        max_single_alloc_bytes = sh_bytes

  largest_allocation_ratio: float | None = None
  if limit_num_bytes > 0 and max_single_alloc_bytes > 0:
    largest_allocation_ratio = round(
        max_single_alloc_bytes / limit_num_bytes, 4
    )

  # 4. Determine E1000 3-Scenario classification & dominant consumer
  e1000_scenario: str | None = None
  tc_sc_balance_diagnosis: str | None = None
  has_debug_or_replication_hint = (
      "jax.debug.print" in lower_text
      or "debug_callback" in lower_text
      or "replicated across all" in lower_text
      or "un-sharded" in lower_text
      or "unsharded" in lower_text
  )

  if oom_category in ("compile_time_hbm_oom", "runtime_hbm_oom"):
    if has_tc_and_sc or has_sparsecore_oom:
      e1000_scenario = "scenario_1_balance_tc_and_sc"
      tc_b = category_numeric.get("tensorcore_hbm", 0.0)
      sc_b = category_numeric.get("sparsecore_hbm", 0.0)
      if sc_b > 0 and (tc_b <= 0 or sc_b >= 1.5 * tc_b):
        tc_sc_balance_diagnosis = "high_sparsecore_usage"
      elif tc_b > 0 and sc_b > 0 and tc_b >= 1.5 * sc_b:
        tc_sc_balance_diagnosis = "high_tensorcore_usage"
      elif tc_b > 0 and sc_b > 0:
        tc_sc_balance_diagnosis = "balanced_tc_sc_capacity"
      else:
        tc_sc_balance_diagnosis = "high_sparsecore_usage"
    elif (
        largest_allocation_ratio is not None and largest_allocation_ratio > 0.5
    ) or has_debug_or_replication_hint:
      e1000_scenario = "scenario_2_unexpectedly_large_allocations"
    else:
      e1000_scenario = "scenario_3_aggregate_allocations"

  if oom_category == "host_ram_oom":
    dominant_consumer = "host_ram"
  elif tc_sc_balance_diagnosis == "high_sparsecore_usage":
    dominant_consumer = "sparsecore_hbm"
  elif tc_sc_balance_diagnosis == "high_tensorcore_usage":
    dominant_consumer = "tensorcore_hbm"
  elif tc_sc_balance_diagnosis == "balanced_tc_sc_capacity":
    dominant_consumer = "balanced_tc_and_sc_hbm"
  elif has_sparsecore_oom or (
      "sparsecore_hbm" in category_numeric
      and category_numeric["sparsecore_hbm"] > 0
  ):
    dominant_consumer = "sparsecore_hbm"
  elif category_numeric:
    dominant_consumer = max(category_numeric, key=lambda k: category_numeric[k])
  elif "output of " in lower_text or "temporaries" in lower_text:
    dominant_consumer = "temporaries"
  elif "parameter" in lower_text or "argument" in lower_text:
    dominant_consumer = "parameters"
  elif oom_category in ("compile_time_hbm_oom", "runtime_hbm_oom"):
    dominant_consumer = "temporaries"
  else:
    dominant_consumer = "unknown"

  # 5. Extract top offending ops and shapes
  top_offending_ops: list[str] = []
  for m in _ALLOCATION_LINE_RE.finditer(log_text):
    op_str = m.group(0).strip()
    if op_str not in top_offending_ops:
      top_offending_ops.append(op_str)
  for m in _SHAPE_RE.finditer(log_text):
    shape_str = m.group(0).strip()
    if shape_str not in top_offending_ops:
      top_offending_ops.append(shape_str)
  top_offending_ops = top_offending_ops[:10]

  # 6. Build root cause, structured interventions, and recommended mitigations
  mitigations: list[str] = []
  scenario_interventions: dict[str, list[str]] = {}
  if oom_category in ("compile_time_hbm_oom", "runtime_hbm_oom"):
    limit_clause = ""
    if device_limit_bytes:
      limit_clause = f" against device HBM capacity {device_limit_bytes}"
    excess_clause = f" (exceeded by {excess_bytes})" if excess_bytes else ""
    peak_clause = ""
    if peak_hbm_bytes:
      peak_clause = (
          f" (requested/peak allocation: {peak_hbm_bytes}"
          f"{limit_clause}{excess_clause})"
      )
    scenario_clause = f" [{e1000_scenario}]" if e1000_scenario else ""
    label_clause = ""
    if xla_labels:
      label_clause = f" XLA labels/tags: {', '.join(xla_labels[:3])}."
    ops_clause = ""
    if top_offending_ops:
      ops_clause = (
          f" Top offending allocations/ops: {', '.join(top_offending_ops[:4])}."
      )
    root_cause = (
        f"TPU High Bandwidth Memory (HBM) exhaustion ({oom_category}, Error"
        f" E1000){scenario_clause}{peak_clause} dominated by"
        f" {dominant_consumer}.{label_clause}{ops_clause}"
    )

    if e1000_scenario == "scenario_1_balance_tc_and_sc":
      if tc_sc_balance_diagnosis in (
          "high_sparsecore_usage",
          "balanced_tc_sc_capacity",
      ):
        mitigations.extend([
            (
                "Tune --xla_sc_num_serialized_tables_to_optimize_hbm to"
                " serialize SparseCore embedding table processing and reduce"
                " peak HBM stack usage."
            ),
            (
                "Check SparseCore 32B (8-float) embedding table width"
                " alignment to avoid padding overhead on narrow tables (<8"
                " floats)."
            ),
            (
                "Lower maximum_parallel_iterations to reduce input data"
                " prefetched into the SparseCore HBM heap, and verify embedding"
                " tables are mod-sharded across all chips."
            ),
        ])
      if tc_sc_balance_diagnosis in (
          "high_tensorcore_usage",
          "balanced_tc_sc_capacity",
      ):
        mitigations.extend([
            (
                "Inspect TensorCore allocations for >50% unsharded tensors or"
                " leftover jax.debug.print() calls (Scenario 2), and apply"
                " micro-batching, donate_argnums, or jax.checkpoint / jax.remat"
                " (Scenario 3)."
            ),
        ])
    elif e1000_scenario == "scenario_2_unexpectedly_large_allocations":
      label_hint = (
          f" (inspect XLA tag/label: {', '.join(xla_labels[:3])})"
          if xla_labels
          else ""
      )
      mitigations.extend([
          (
              "Configuration / sharding replication error likely (single"
              " allocation exceeds 50% of HBM limit)"
              f"{label_hint}: verify mesh shapes and sharding annotations so"
              " XLA does not default to replicating large tensors on a single"
              " chip."
          ),
          (
              "Remove any leftover jax.debug.print() calls, which force XLA to"
              " materialize full tensors in HBM for CPU transfer and break"
              " fusion."
          ),
      ])
      if dominant_consumer == "parameters":
        mitigations.append(
            "Enable buffer donation (donate_argnums in jax.jit) and shard"
            " model parameters/optimizer states across ICI/DCN."
        )
    else:
      scenario_interventions = _build_scenario_3_interventions()
      mitigations.extend([
          (
              "Scenario 3A (Configuration): Reduce batch size or apply"
              " micro_batching (splitting batch M into n micro-batches for M/n"
              " activation memory), enable buffer donation (donate_argnums in"
              " jax.jit), and use bfloat16 mixed precision."
          ),
          (
              "Scenario 3B (Architecture & Sharding): Use a larger chip"
              " topology or newer TPU generation, add sharding hints for"
              " intermediates, or use JAX CPU host offloading as a last resort."
          ),
          (
              "Scenario 3C (Tensor Padding & Alignment): Align large tensor"
              " dimensions (batch, embedding, hidden size) to multiples of 128"
              " (minor-most) and 8 (second-minor) to eliminate layout padding."
          ),
          (
              "Scenario 3E (Rematerialization): Apply jax.checkpoint /"
              " jax.remat or tune XLA::Rematerialization flags:"
              " --xla_tpu_max_hbm_size_mib=<mib>,"
              " --xla_tpu_rematerialization_algo=PEAK_PRIORITY,"
              " --xla_tpu_rematerialization_max_block_size_limit=32,"
              " --xla_tpu_rematerialization_block_effort_factor=10.0,"
              " --xla_tpu_pre_fusion_remat=true."
          ),
      ])

    mitigations.append(
        "Scenario 3F (XProf Memory Viewer): Capture a profile with"
        " jax.profiler.trace('/tmp/xprof'), launch xprof --logdir=/tmp/xprof/"
        " --port=6006, and inspect 'HLO Ops at Peak Memory Allocation' or HLO"
        " dumps (--xla_dump_to)."
    )
  elif oom_category == "host_ram_oom":
    root_cause = (
        "Kubernetes container terminated by Linux kernel OOM killer"
        " (OOMKilled / exit code 137) due to host CPU RAM exhaustion rather"
        " than TPU on-chip HBM exhaustion."
    )
    mitigations.extend([
        (
            "Reduce host-side data loader prefetch workers, in-memory dataset"
            " caching, or concurrent Orbax checkpoint staging buffers."
        ),
        (
            "Increase the Kubernetes pod memory limit or offload host-side"
            " tensor initialization directly to device shards."
        ),
    ])
  else:
    root_cause = (
        "No definitive TPU HBM OOM (Error E1000) or Host RAM OOM signature"
        " found in the provided log window."
    )
    mitigations.append(
        "Re-query workload logs around the pod termination timestamp with"
        " RESOURCE_EXHAUSTED, Allocation Summary, or OOMKilled filters."
    )

  return {
      "execution_status": (
          "success" if oom_category != "unknown" else "no_oom_found"
      ),
      "workload_name": workload_name,
      "project_id": project_id,
      "oom_category": oom_category,
      "e1000_scenario": e1000_scenario,
      "tc_sc_balance_diagnosis": tc_sc_balance_diagnosis,
      "peak_hbm_bytes": peak_hbm_bytes,
      "peak_requested_bytes": peak_requested_bytes,
      "device_limit_bytes": device_limit_bytes,
      "excess_bytes": excess_bytes,
      "dominant_consumer": dominant_consumer,
      "allocation_breakdown": allocation_breakdown,
      "parsed_allocations": parsed_allocations,
      "xla_labels": xla_labels,
      "largest_allocation_ratio": largest_allocation_ratio,
      "top_offending_ops": top_offending_ops,
      "culprit_pods": pods,
      "root_cause": root_cause,
      "scenario_interventions": scenario_interventions,
      "rematerialization_flags": list(REMATERIALIZATION_FLAGS),
      "recommended_mitigations": mitigations,
      "next_steps_recommended": mitigations,
  }


def _fetch_logs_via_helper(
    workload_name: str,
    project_id: str,
    start_time: str,
    end_time: str,
) -> str:
  """Invokes pull_and_format_logs.py when inline/file logs are not supplied."""
  script_dir = os.path.dirname(os.path.abspath(__file__))
  helper = os.path.join(script_dir, "pull_and_format_logs.py")
  if not os.path.exists(helper) or not workload_name or not project_id:
    return ""
  scratch_dir = os.environ.get("WIKI_SCRATCH_DIR", "").strip() or os.path.join(
      os.path.dirname(os.path.dirname(script_dir)),
      "scratch",
  )
  out_tmp = os.path.join(scratch_dir, "hbm_oom_queried_logs.txt")
  os.makedirs(os.path.dirname(out_tmp), exist_ok=True)
  cmd = [
      sys.executable,
      helper,
      f"--workload_name={workload_name}",
      f"--project_id={project_id}",
      (
          '--filter_extra=("Out of memory in memory space hbm" OR "Allocation'
          ' Summary" OR "OOMKilled" OR "RESOURCE_EXHAUSTED" OR "exit code 137")'
      ),
      f"--output_file={out_tmp}",
  ]
  if start_time:
    cmd.append(f"--start_time={start_time}")
  if end_time:
    cmd.append(f"--end_time={end_time}")
  subprocess.run(cmd, check=False, capture_output=True, text=True)
  if os.path.exists(out_tmp):
    with open(out_tmp, "r", encoding="utf-8", errors="replace") as f:
      return f.read()
  return ""


def main() -> int:
  parser = argparse.ArgumentParser(
      description="Analyze XLA TPU HBM OOM (Error E1000) and Host RAM OOM logs."
  )
  parser.add_argument(
      "--workload_name", default="", help="Target TPU workload name."
  )
  parser.add_argument("--project_id", default="", help="GCP Project ID.")
  parser.add_argument(
      "--logs_file",
      default="",
      help="Path to file containing queried workload logs.",
  )
  parser.add_argument(
      "--logs",
      default="",
      help="Raw or formatted log text passed inline.",
  )
  parser.add_argument(
      "--start_time", default="", help="Optional ISO-8601 start timestamp."
  )
  parser.add_argument(
      "--end_time", default="", help="Optional ISO-8601 end timestamp."
  )
  parser.add_argument(
      "--output_file",
      default="scratch/hbm_oom_analysis.json",
      help="Output JSON file path.",
  )
  args = parser.parse_args()

  log_text = ""
  if args.logs_file and os.path.exists(args.logs_file):
    with open(args.logs_file, "r", encoding="utf-8", errors="replace") as f:
      log_text = f.read()
  elif args.logs:
    log_text = args.logs
  else:
    env_scratch = os.environ.get("WIKI_SCRATCH_DIR", "").strip()
    default_logs = (
        os.path.join(env_scratch, "queried_logs.txt")
        if env_scratch
        else "scratch/queried_logs.txt"
    )
    if os.path.exists(default_logs):
      with open(default_logs, "r", encoding="utf-8", errors="replace") as f:
        log_text = f.read()
    else:
      log_text = _fetch_logs_via_helper(
          args.workload_name, args.project_id, args.start_time, args.end_time
      )

  result = analyze_hbm_oom_logs(
      log_text=log_text,
      workload_name=args.workload_name,
      project_id=args.project_id,
  )

  output_file = log_query.resolve_scratch_path(
      args.output_file or "scratch/hbm_oom_analysis.json"
  )
  if output_file:
    out_dir = os.path.dirname(os.path.abspath(output_file))
    os.makedirs(out_dir, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
      json.dump(result, f, indent=2)
    result["output_file"] = output_file

  print(json.dumps(result, indent=2))
  return 0


if __name__ == "__main__":
  sys.exit(main())
