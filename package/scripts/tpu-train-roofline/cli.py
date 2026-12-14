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
"""CLI entrypoint for deterministic roofline evaluation and report rendering via the analytic_roofline engine."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import pathlib
import re
import sys
import warnings
from typing import Any

import jsonschema

warnings.filterwarnings("ignore", category=UserWarning)

_ROOFLINE_DIR = os.path.dirname(os.path.abspath(__file__))
if _ROOFLINE_DIR not in sys.path:
    sys.path.insert(0, _ROOFLINE_DIR)

import formatter  # noqa: E402

import api  # noqa: E402
import call_spec  # noqa: E402
import ir_validation  # noqa: E402
import op_table  # noqa: E402
import parallelism_sweep  # noqa: E402
import presets  # noqa: E402
import serving_scheduler  # noqa: E402
import translator  # noqa: E402
from core import registry as comp_registry  # noqa: E402
from core import types as core_types  # noqa: E402

_SAFE_PRESET_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_SWEEP_AUTO_OR_EMBEDDED = "__AUTO_OR_EMBEDDED__"

_HW_SUMMARY_PARAM_KEYS = (
    "Peak_MXU_BF16",
    "Peak_MXU_FP8",
    "Peak_VPU",
    "BW_HBM",
    "BW_ICI",
    "BW_D2D",
    "BW_DCN",
    "HBM_CAPACITY_GB",
    "VMEM_CAPACITY_MB",
    "tensor_cores_per_chip",
)


def _to_json_safe(val: Any) -> Any:
    """Recursively converts tuples, dataclasses, and non-string dict keys for JSON serialization."""
    if isinstance(val, dict):
        out: dict[str, Any] = {}
        for k, v in val.items():
            if isinstance(k, tuple):
                k_str = ":".join(str(item) for item in k)
            elif isinstance(k, str):
                k_str = k
            else:
                k_str = str(k)
            out[k_str] = _to_json_safe(v)
        return out
    if isinstance(val, (list, tuple)):
        return [_to_json_safe(item) for item in val]
    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        raw = dataclasses.asdict(val)
        if hasattr(val, "slice_size") and "slice_size" not in raw:
            raw["slice_size"] = val.slice_size
        return _to_json_safe(raw)
    return val


def list_presets() -> dict[str, Any]:
    """Builds a JSON-serializable summary of analytic_roofline hardware presets."""
    hw_map = presets.get_hw_presets()
    hw_keys = sorted(hw_map.keys())

    hw_summaries: dict[str, dict[str, Any]] = {}
    for k in hw_keys:
        obj = hw_map[k]
        params = dict(obj.get("parameters") or {})
        entry = {
            "name": obj.get("name", k),
            "base_hardware": obj.get("base_hardware", k),
            "description": obj.get("description", ""),
            "slice_shape": _to_json_safe(obj.get("slice_shape", [])),
            "slice_size": int(obj.get("slice_size", 1)),
        }
        for sym in _HW_SUMMARY_PARAM_KEYS:
            if sym in params and params[sym] is not None:
                entry[sym] = _to_json_safe(params[sym])
        hw_summaries[k] = entry

    return {
        "roofline_engine": "analytic_roofline",
        "hw_presets": hw_keys,
        "hw_preset_summaries": hw_summaries,
    }


def inspect_preset(preset_name: str) -> dict[str, Any]:
    """Looks up `preset_name` in analytic_roofline hardware presets and returns its full dict."""
    key = str(preset_name or "").strip()
    if not key or not _SAFE_PRESET_NAME_RE.fullmatch(key):
        sys.stderr.write(
            f"Error: Invalid preset name {key!r}. Expected alphanumeric"
            " characters, underscores, or hyphens.\n")
        sys.exit(1)

    hw_map = presets.get_hw_presets()
    alt_hw = key.replace("-", "_")
    if key in hw_map:
        return _to_json_safe(copy.deepcopy(hw_map[key]))
    if alt_hw in hw_map:
        return _to_json_safe(copy.deepcopy(hw_map[alt_hw]))

    hw_keys = sorted(hw_map.keys())
    sys.stderr.write(
        f"Error: Hardware preset {key!r} not found.\n"
        f"Available hardware presets ({len(hw_keys)}): {', '.join(hw_keys)}\n")
    sys.exit(1)


def list_roofline_components() -> dict[str, Any]:
    """Returns metadata for all modular analytic_roofline building-block components."""
    catalog = comp_registry.list_components_catalog()
    return {
        "roofline_engine": "analytic_roofline",
        "count": len(catalog),
        "components": catalog,
    }


def inspect_roofline_component(component_id: str) -> dict[str, Any]:
    """Returns detailed parameters, docstring, and symbol usage for one analytic_roofline component."""
    try:
        return comp_registry.inspect_component_metadata(component_id)
    except (LookupError, ValueError) as exc:
        sys.stderr.write(f"Error: {exc}\n")
        sys.exit(1)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses command-line arguments for cli.py."""
    if argv is None:
        argv = sys.argv[1:]
    elif argv and not argv[0].startswith("-") and argv[0].endswith(".py"):
        argv = argv[1:]

    parser = argparse.ArgumentParser(description=(
        "Run deterministic analytical roofline evaluation via the"
        " analytic_roofline engine and generate synchronized JSON/Markdown reports."
    ))
    parser.add_argument(
        "--show-call-spec-schema",
        action="store_true",
        help="Print the RooflineCallSpec JSON schema and exit.",
    )
    parser.add_argument(
        "--show-output-schema",
        action="store_true",
        help="Print the canonical Roofline output JSON schema and exit.",
    )
    parser.add_argument(
        "--list-presets",
        "--list_presets",
        dest="list_presets",
        action="store_true",
        help=
        ("List available analytic_roofline hardware presets and summary metadata as"
         " JSON and exit."),
    )
    parser.add_argument(
        "--inspect-preset",
        "--inspect_preset",
        dest="inspect_preset",
        type=str,
        default=None,
        help=
        ("Inspect all fields of a specific analytic_roofline hardware preset as"
         " JSON and exit."),
    )
    parser.add_argument(
        "--list-components",
        "--list_components",
        dest="list_components",
        action="store_true",
        help=
        ("List all modular analytic_roofline building-block components, accepted"
         " params, and referenced symbols as JSON and exit."),
    )
    parser.add_argument(
        "--inspect-component",
        "--inspect_component",
        dest="inspect_component",
        type=str,
        default=None,
        help=
        ("Inspect a specific analytic_roofline component (e.g., 'attention/mla',"
         " 'ffn/moe', 'primitives/custom_kernel') as JSON and exit."),
    )
    parser.add_argument(
        "--spec",
        default=None,
        help=
        "Path to input roofline_call_spec.json (auto-detected if omitted).",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        default=None,
        help="Optional output directory for generated roofline artifacts.",
    )
    parser.add_argument(
        "--output",
        "--output-json",
        "--output_json",
        "--json-out",
        "--json_out",
        dest="output",
        default=None,
        help="Path to output roofline_data.json (default: roofline_data.json).",
    )
    parser.add_argument(
        "--render-md",
        "--render_md",
        "--output-md",
        "--output_md",
        "--md-out",
        "--md_out",
        dest="render_md",
        default=None,
        help=
        "Optional path to output Markdown report (e.g. roofline_report.md).",
    )
    parser.add_argument(
        "--compare-specs",
        "--compare_specs",
        dest="compare_specs",
        default=None,
        help=(
            "Comma-separated list of candidate call spec JSON paths to evaluate"
            " and compare."),
    )
    parser.add_argument(
        "--comparison-output",
        "--comparison_output",
        dest="comparison_output",
        default="roofline_comparison.json",
        help=(
            "Output path for candidate comparison JSON when --compare-specs is"
            " used (default: roofline_comparison.json)."),
    )
    parser.add_argument(
        "--cells",
        default=None,
        help=("JSON array (or path/@path to JSON file) of microbenchmark cells"
              " [{name, tokens, kv_len, batch, mnbt}, ...]."),
    )
    parser.add_argument(
        "--rows",
        default=None,
        help=("Comma-separated list, JSON array, or path/@path to JSON file of"
              " operator names to filter and summarize per cell."),
    )
    parser.add_argument(
        "--fusion-mode",
        "--fusion_mode",
        dest="fusion_mode",
        choices=("unfused", "megakernel", "both", "custom"),
        default=None,
        help=("Intra-layer activation fusion mode: unfused (F1), megakernel"
              " (F2), both, or custom (defaults to 'custom' when fusion_groups"
              " is provided, else 'unfused')."),
    )
    parser.add_argument(
        "--fusion-groups",
        "--fusion_groups",
        dest="fusion_groups",
        default=None,
        help=("JSON array (or path/@path to JSON file) of declarative custom"
              " fusion groups [{id, ops, layer_kinds?, allow_comm_fusion?,"
              " mxu_vpu_overlap?}]. Overrides spec['fusion_groups']."),
    )
    parser.add_argument(
        "--fusion-policy",
        "--fusion_policy",
        dest="fusion_policy",
        default=None,
        help=(
            "JSON object (or path/@path) overriding fusion_policy"
            " {mxu_vpu_overlap: 'parallel'|'serial',"
            " deduplicate_shared_inputs: true|false (true deduplicates shared"
            " external reads like fused QKV; set false if VMEM spills or"
            " incompatible tiling force independent reads),"
            " deduplicate_kv_reads: false|true,"
            " allow_comm_fusion: false|true, barrier_policy: 'reject'|'split',"
            " vmem_usable_frac: 0.85, enforce_vmem_feasibility: false|true}."),
    )
    parser.add_argument(
        "--export-op-graph",
        "--export_op_graph",
        dest="export_op_graph",
        default=None,
        help=(
            "Optional path to export the MIP-ready op-DAG JSON"
            " (OpGraph.to_mip_json()) for external fusion-boundary optimizers."
        ),
    )
    parser.add_argument(
        "--serving-workload",
        "--serving_workload",
        dest="serving_workload",
        default=None,
        help=("JSON object (or path/@path) with serving workload {isl, osl,"
              " max_num_batched_tokens, max_num_seqs, concurrency}."),
    )
    parser.add_argument(
        "--roofline-model",
        "--roofline_model",
        dest="roofline_model",
        choices=("1", "2", "both", "model1", "model2"),
        default="both",
        help=
        "Serving step composition model: 1 (separate), 2 (mixed), or both.",
    )
    parser.add_argument(
        "--emit-result-json",
        "--emit_result_json",
        dest="emit_result_json",
        default=None,
        help=
        "Optional path to emit schema-validated tpu-train-roofline result JSON.",
    )
    parser.add_argument(
        "--no-what-if",
        "--no_what_if",
        dest="no_what_if",
        action="store_true",
        help="Disable automatic precision what-if scenario evaluation.",
    )
    parser.add_argument(
        "--sweep-parallelism",
        "--sweep_parallelism",
        dest="sweep_parallelism",
        nargs="?",
        const=_SWEEP_AUTO_OR_EMBEDDED,
        default=None,
        help=(
            "Run deterministic multi-parallelism & remat sweep (training specs"
            " only; cannot be combined with --cells or --compare-specs). Omit"
            " value to use embedded parallelism_candidates when present or"
            " auto-enumerate valid slice meshes otherwise; pass 'auto' to force"
            " auto-enumeration, or pass a JSON array / path / @path of"
            " explicit candidate dicts."),
    )
    parser.add_argument(
        "--sweep-max-tp",
        "--sweep_max_tp",
        dest="sweep_max_tp",
        type=int,
        default=None,
        help=("Optional maximum TP degree during --sweep-parallelism auto"
              " (ignored for explicit/embedded candidates)."),
    )
    parser.add_argument(
        "--sweep-allow-pp",
        "--sweep_allow_pp",
        dest="sweep_allow_pp",
        action="store_true",
        default=False,
        help=("Allow PP > 1 during --sweep-parallelism auto"
              " (ignored for explicit/embedded candidates)."),
    )
    parser.add_argument(
        "--sweep-allow-ep",
        "--sweep_allow_ep",
        dest="sweep_allow_ep",
        action="store_true",
        default=False,
        help=("Allow EP > 1 for MoE models during --sweep-parallelism auto"
              " (ignored for explicit/embedded candidates)."),
    )
    parser.add_argument(
        "--sweep-allow-cp",
        "--sweep_allow_cp",
        dest="sweep_allow_cp",
        action="store_true",
        default=False,
        help=("Allow CP > 1 during --sweep-parallelism auto"
              " (ignored for explicit/embedded candidates)."),
    )
    parser.add_argument(
        "--sweep-remat-modes",
        "--sweep_remat_modes",
        dest="sweep_remat_modes",
        type=str,
        default=None,
        help=("Comma-separated remat modes for --sweep-parallelism auto"
              " (default: none,selective,full; ignored for explicit/embedded"
              " candidates)."),
    )
    parser.add_argument(
        "--sweep-hbm-margin",
        "--sweep_hbm_margin",
        dest="sweep_hbm_margin",
        type=float,
        default=None,
        help=
        "Usable HBM capacity fraction for sweep feasibility (default: 0.90).",
    )
    parser.add_argument(
        "--sweep-top-k",
        "--sweep_top_k",
        dest="sweep_top_k",
        type=int,
        default=None,
        help="Maximum ranked feasible candidates to return (default: 10).",
    )
    parser.add_argument(
        "--sweep-max-candidates",
        "--sweep_max_candidates",
        dest="sweep_max_candidates",
        type=int,
        default=None,
        help=("Safety cap on auto-enumerated parallelism candidates (default:"
              f" {parallelism_sweep.DEFAULT_MAX_AUTO_CANDIDATES})."),
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help=
        "Run built-in deterministic engine, op_table, and scheduler selftests.",
    )

    return parser.parse_args(argv)


def _compute_throughput_tokens_per_s(
    ir_data: dict[str, Any],
    spec_dict: dict[str, Any],
    step_ms_override: float | None = None,
) -> float:
    """Computes throughput_tokens_per_s from IR summary, parameters, and spec."""
    summary = ir_data.get("summary") or {}
    step_ms = float(step_ms_override if step_ms_override is not None else (
        summary.get("total_step_time_ms") or 0.0))
    if step_ms <= 0.0:
        return 0.0
    batch_size = 1.0
    seq_tokens = 1.0
    params = ir_data.get("parameters") or {}
    if isinstance(params, dict):
        sharded = params.get("sharded") or []
        if isinstance(sharded, list):
            sym_map = {
                str(p.get("symbol", "")): float(p.get("value") or 1.0)
                for p in sharded
                if isinstance(p, dict) and p.get("value") is not None
            }
            if "B" in sym_map:
                batch_size = max(1.0, sym_map["B"])
            if "S_q" in sym_map:
                seq_tokens = max(1.0, sym_map["S_q"])
            elif "S" in sym_map:
                meta = ir_data.get("metadata") or {}
                phase = str(meta.get("execution_phase", "")).lower()
                if phase in ("prefill", "training"):
                    seq_tokens = max(1.0, sym_map["S"])
    srv = (spec_dict.get("serving_config") or spec_dict.get("serving")
           or spec_dict.get("training_config") or spec_dict.get("training")
           or {})
    if isinstance(srv, dict):
        if srv.get("batch_size") is not None:
            batch_size = max(1.0, float(srv["batch_size"]))
        elif srv.get("global_batch_size") is not None:
            batch_size = max(1.0, float(srv["global_batch_size"]))
    return round((batch_size * seq_tokens) / (step_ms / 1000.0), 2)


def _render_candidate_comparison_markdown(
    comparison_payload: dict[str, Any], ) -> str:
    """Renders a Markdown summary table for multi-candidate comparisons."""
    lines = [
        "",
        "## Candidate Comparison Summary",
        "",
        ("- **Roofline Engine**:"
         f" `{comparison_payload.get('roofline_engine', 'analytic_roofline')}`"
         ),
        ("- **Baseline Candidate**:"
         f" `{comparison_payload.get('baseline_candidate_id', '')}`"),
        ("- **Recommended Candidate**:"
         f" `{comparison_payload.get('recommended_candidate_id', '')}`"),
        ("- **Relative Step Time Reduction**:"
         f" `{comparison_payload.get('relative_step_time_reduction_pct', 0.0):.2f}%`"
         ),
        "",
        ("| Candidate ID | Step Time (ms) | Compute (ms) | Memory (ms) | Comm"
         " (ms) | Bound | Throughput (tok/s) | HBM (GiB) | Compute Util (%) |"
         ),
        "| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |",
    ]
    for cand in comparison_payload.get("candidates") or []:
        lines.append(
            f"| `{cand.get('candidate_id', '')}` |"
            f" {float(cand.get('total_step_time_ms', 0.0)):.4f} |"
            f" {float(cand.get('total_compute_time_ms', 0.0)):.4f} |"
            f" {float(cand.get('total_memory_time_ms', 0.0)):.4f} |"
            f" {float(cand.get('total_comm_time_ms', 0.0)):.4f} |"
            f" {cand.get('overall_bound', 'Memory')} |"
            f" {float(cand.get('throughput_tokens_per_s', 0.0)):.2f} |"
            f" {float(cand.get('hbm_total_gb', 0.0)):.2f} |"
            f" {float(cand.get('compute_util_pct', 0.0)):.2f}% |")
    return "\n".join(lines) + "\n"


def _load_json_arg(raw_arg: Any) -> Any:
    """Loads a CLI argument given as a JSON literal, file path, or @file path."""
    if raw_arg is None or isinstance(raw_arg, (dict, list)):
        return raw_arg
    text = str(raw_arg).strip()
    if text.startswith("@"):
        text = text[1:].strip()
    if os.path.isfile(text):
        with open(text, "r", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(text)


def _parse_rows_arg(raw_rows: Any) -> list[str]:
    """Parses --rows from a list, JSON array, path/@path to a JSON file, or comma list."""
    if raw_rows is None:
        return []
    if isinstance(raw_rows, list):
        return [str(x).strip() for x in raw_rows if str(x).strip()]
    text = str(raw_rows).strip()
    if not text:
        return []
    file_candidate = text[1:].strip() if text.startswith("@") else text
    looks_like_path = (text.startswith("@")
                       or file_candidate.lower().endswith(".json")
                       or file_candidate.startswith(
                           ("/", "./", "../", "~/", "\\")))
    if (looks_like_path and not text.startswith("[")
            and not os.path.isfile(file_candidate)):
        raise FileNotFoundError(f"--rows file not found: {file_candidate}")
    if text.startswith(("[", "@")) or os.path.isfile(file_candidate):
        parsed = _load_json_arg(text)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
        if isinstance(parsed, str):
            return [x.strip() for x in parsed.split(",") if x.strip()]
        raise ValueError(
            f"--rows JSON must be a list of operator names, got {type(parsed).__name__}"
        )
    return [x.strip() for x in text.split(",") if x.strip()]


def _find_result_schema_path() -> str | None:
    base = pathlib.Path(_ROOFLINE_DIR).resolve()
    for parent in (base, *base.parents):
        for rel in (("schemas", "roofline-result.json"),
                    ("package", "schemas", "roofline-result.json")):
            cand = parent.joinpath(*rel)
            if cand.is_file():
                return str(cand)
    return None


def validate_result_payload(payload: dict[str, Any]) -> None:
    """Validates ``payload`` against ``roofline-result.json`` and ``status_requires``."""
    schema_path = _find_result_schema_path()
    if not schema_path:
        raise FileNotFoundError(
            "Could not locate schemas/roofline-result.json relative to"
            f" {_ROOFLINE_DIR}")
    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)
    jsonschema.validate(instance=payload, schema=schema)
    rules = schema.get("status_requires") or {}
    req_fields = rules.get(str(payload.get("status"))) or []
    missing = [
        fld for fld in req_fields
        if fld not in payload or payload[fld] in (None, "", [], {})
    ]
    if missing:
        raise ValueError(
            f"roofline-result.json status '{payload.get('status')}' missing"
            f" required non-empty fields: {missing}")


def build_agent_result_payload(
    *,
    spec_dict: dict[str, Any],
    roofline_payload: dict[str, Any],
    artifacts: list[str],
    rows_summary: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Constructs a validated ``roofline-result.json`` payload from modeled outputs."""
    norm = presets.normalize_to_engine_spec(spec_dict)
    hw_id = str(norm.get("hardware_preset", "tpu_v7x"))
    meta = norm.get("_meta") or {}
    topo = meta.get("slice_shape") or [1]
    chips = int(meta.get("slice_chips") or 1)
    tpu_obj = spec_dict.get("tpu") or {}
    accel = str(
        tpu_obj.get("accelerator_type") or spec_dict.get("hardware")
        or f"{hw_id.replace('tpu_', '')}-{chips}")
    if "-" not in accel and "_" in accel:
        accel = accel.replace("_", "-", 1)

    _override_to_hw_params: dict[str, tuple[str, ...]] = {
        "bf16_tflops_per_chip": ("Peak_MXU_BF16", ),
        "fp8_tflops_per_chip": ("Peak_MXU_FP8", ),
        "hbm_bw_gbs_per_chip": ("BW_HBM", ),
        "hbm_capacity_gib_per_chip": ("HBM_CAPACITY_GB", ),
        "ici_bw_gbs_per_link": ("BW_ICI", ),
        "d2d_bw_gbs": ("BW_D2D", ),
        "core_to_core_bw_gbs": ("BW_D2D", ),
        "ici_latency_us": ("ICI_LATENCY_US", ),
        "ici_latency_us_per_hop": ("ICI_LATENCY_US", ),
        "vpu_bf16_tflops_per_chip": ("Peak_VPU", "Peak_VPU_BF16"),
        "peak_vpu_bf16_tflops_per_chip": ("Peak_VPU", "Peak_VPU_BF16"),
        "vpu_fp32_tflops_per_chip": ("Peak_VPU_FP32", ),
        "peak_vpu_fp32_tflops_per_chip": ("Peak_VPU_FP32", ),
    }
    raw_hw_overrides: dict[str, Any] = {}
    if isinstance(spec_dict.get("hw_overrides"), dict):
        raw_hw_overrides.update(spec_dict["hw_overrides"])
    if isinstance(spec_dict.get("hardware_overrides"), dict):
        raw_hw_overrides.update(spec_dict["hardware_overrides"])
    backend_opts_map = spec_dict.get("backend_options") or {}
    if isinstance(backend_opts_map, dict):
        for b_cfg in backend_opts_map.values():
            if not isinstance(b_cfg, dict):
                continue
            if isinstance(b_cfg.get("hardware_overrides"), dict):
                raw_hw_overrides.update(b_cfg["hardware_overrides"])
            for conv_key in ("conventions", "modeling_conventions"):
                if isinstance(b_cfg.get(conv_key), dict):
                    for ck in (
                            "peak_vpu_bf16_tflops_per_chip",
                            "peak_vpu_fp32_tflops_per_chip",
                            "core_to_core_bw_gbs",
                            "ici_latency_us_per_hop",
                    ):
                        if ck in b_cfg[conv_key]:
                            raw_hw_overrides[ck] = b_cfg[conv_key][ck]

    overridden_hw_params: dict[str, tuple[str, Any]] = {}
    for ok, ov in raw_hw_overrides.items():
        overridden_hw_params[ok] = (ok, ov)
        for mapped_k in _override_to_hw_params.get(ok, ()):
            overridden_hw_params[mapped_k] = (ok, ov)

    hw_sources_list: list[str] = []
    assumed_list: list[str] = []
    if hw_id != "custom":
        hw_doc = api.load_preset_file(hw_id, category="hardware")
        for k, src in sorted((hw_doc.get("sources") or {}).items()):
            if k in overridden_hw_params:
                orig_k, orig_v = overridden_hw_params[k]
                hw_sources_list.append(
                    f"{k}: caller/KB override ({orig_k}={orig_v})")
                continue
            src_s = str(src)
            if src_s.startswith("A"):
                val = (hw_doc.get("parameters") or {}).get(k)
                assumed_list.append(f"{k}={val}")
            else:
                hw_sources_list.append(f"{k}: {src_s}")
    if not hw_sources_list:
        hw_sources_list.append(
            f"preset:{hw_id} ({'x'.join(str(d) for d in topo)})")

    results_map: dict[str, Any] = {}
    if "summary" in roofline_payload and isinstance(
            roofline_payload["summary"], dict):
        s_blk = roofline_payload["summary"]
        results_map["roofline_ms"] = round(
            float(s_blk.get("total_step_time_ms") or 0.0), 6)
        results_map["bound_by"] = str(s_blk.get("overall_bound") or "Memory")
        if s_blk.get("throughput_tokens_per_s") is not None:
            results_map["throughput_tokens_per_s"] = float(
                s_blk["throughput_tokens_per_s"])
    elif "regimes" in roofline_payload and isinstance(
            roofline_payload["regimes"], dict):
        cell_totals: dict[str, float] = {}
        for r in roofline_payload.get("rows") or []:
            if r.get("role") in ("op", "fused"):
                c_n = str(r["regime"])
                cell_totals[c_n] = cell_totals.get(c_n, 0.0) + float(
                    r["layer_total_ms"])
        results_map["cell_roofline_ms"] = {
            k: round(v, 6)
            for k, v in cell_totals.items()
        }

    srv_sched = roofline_payload.get("serving_schedule")
    if isinstance(srv_sched, dict):
        for m_key, m_val in (srv_sched.get("models") or {}).items():
            results_map[f"{m_key}_peak_output_tok_s"] = round(
                float(m_val.get("peak_output_tok_s") or 0.0), 2)

    what_ifs = roofline_payload.get("what_if_scenarios")
    if isinstance(what_ifs, list) and what_ifs:
        results_map["what_if_scenarios"] = {
            str(entry["scenario"]): {
                k: v
                for k, v in entry.items() if k != "scenario"
            }
            for entry in what_ifs
            if isinstance(entry, dict) and entry.get("scenario")
        }
    par_sweep = roofline_payload.get("parallelism_sweep")
    if isinstance(par_sweep, dict):
        sweep_res: dict[str, Any] = {
            "best": par_sweep.get("best"),
            "hbm_margin": par_sweep.get("hbm_margin"),
            "hbm_budget_gib": par_sweep.get("hbm_budget_gib"),
            "num_evaluated": par_sweep.get("num_evaluated"),
            "num_feasible": par_sweep.get("num_feasible"),
            "num_infeasible": par_sweep.get("num_infeasible"),
        }
        if par_sweep.get("truncated_from") is not None:
            sweep_res["truncated_from"] = par_sweep["truncated_from"]
        results_map["parallelism_sweep"] = sweep_res

    model_label = str(meta.get("resolved_model_name") or "custom")
    lt_summary = ", ".join(
        f"{k}:{v['count']}"
        for k, v in (roofline_payload.get("layer_types") or {}).items())
    headline_ms = results_map.get("roofline_ms")
    summary_text = (
        f"Modeled {model_label} on {accel}" +
        (f" (layers [{lt_summary}])" if lt_summary else "") +
        (f": step floor {headline_ms:.4f} ms ({results_map.get('bound_by')})."
         if isinstance(headline_ms, (int, float)) else
         f": evaluated {len(roofline_payload.get('regimes') or {})} cell(s)."))

    hw_block: dict[str, Any] = {
        "accelerator_type": accel,
        "sources": hw_sources_list,
    }
    if assumed_list:
        hw_block["assumed"] = assumed_list

    result_obj: dict[str, Any] = {
        "status": "modeled",
        "summary": summary_text,
        "provenance": "modeled",
        "results": results_map or {
            "modeled": True
        },
        "hardware": hw_block,
        "artifacts": [os.path.abspath(a) for a in artifacts if a],
    }
    if rows_summary is not None:
        result_obj["rows"] = rows_summary

    validate_result_payload(result_obj)
    return result_obj


def _make_precision_what_if_spec(spec_dict: dict[str, Any],
                                 scenario: str) -> dict[str, Any]:
    """Builds a precision what-if variant (``fp8_kv`` or ``fp8_full``) of a serving call spec.

    All dtype rewrites are strictly monotonic narrowing (only overwriting dtypes
    wider than 1.0 byte) so sub-byte/8-bit dtypes like ``int4``/``fp4``/``fp8``
    are never widened.
    """
    alt = copy.deepcopy(spec_dict)
    srv = dict(alt.get("serving_config") or {})
    ov = dict(alt.get("model_overrides") or {})

    def _narrow_if_present(container: dict[str, Any], key: str) -> None:
        if (key in container and container[key] is not None
                and core_types.dtype_to_bytes(str(container[key])) > 1.0):
            container[key] = "fp8"

    eff_w = str(srv.get("weight_dtype") or ov.get("param_dtype") or "bf16")
    eff_wr = str(srv.get("weight_read_dtype") or eff_w)
    eff_kv = str(srv.get("kv_dtype") or ov.get("kv_dtype") or eff_w)
    eff_act = str(srv.get("act_dtype") or ov.get("act_dtype") or "bf16")

    if scenario == "fp8_kv":
        if core_types.dtype_to_bytes(eff_kv) > 1.0:
            srv["kv_dtype"] = "fp8"
        _narrow_if_present(srv, "kv_write_dtype")
        for dt_key in ("kv_dtype", "kv_write_dtype"):
            _narrow_if_present(ov, dt_key)
    elif scenario == "fp8_full":
        if core_types.dtype_to_bytes(eff_w) > 1.0:
            srv["weight_dtype"] = "fp8"
        if core_types.dtype_to_bytes(eff_wr) > 1.0:
            srv["weight_read_dtype"] = "fp8"
        if core_types.dtype_to_bytes(eff_kv) > 1.0:
            srv["kv_dtype"] = "fp8"
        if core_types.dtype_to_bytes(eff_act) > 1.0:
            srv["act_dtype"] = "fp8"
        srv["use_fp8_gemm"] = True
        for dt_key in (
                "kv_write_dtype",
                "routed_weight_dtype",
                "routed_weight_read_dtype",
        ):
            _narrow_if_present(srv, dt_key)
        for dt_key in (
                "param_dtype",
                "kv_dtype",
                "kv_write_dtype",
                "act_dtype",
                "routed_weight_dtype",
                "routed_weight_read_dtype",
        ):
            _narrow_if_present(ov, dt_key)
    else:
        raise ValueError(f"Unknown precision what-if scenario: {scenario!r}")
    alt["serving_config"] = srv
    if ov:
        alt["model_overrides"] = ov
    return alt


def build_precision_what_ifs(
    spec_dict: dict[str, Any],
    *,
    baseline_ir: dict[str, Any] | None = None,
    baseline_symbols: dict[str, Any] | None = None,
    baseline_serving_schedule: dict[str, Any] | None = None,
    parsed_workload: dict[str, Any] | None = None,
    roofline_model: str = "both",
) -> list[dict[str, Any]]:
    """Emits automatic FP8 precision what-if rows for serving workloads.

    When a serving workload uses 16-bit weights (``bf16``/``fp16``) on
    FP8-capable TPU hardware, emits:
      - ``fp8_kv`` (``bf16w + fp8kv``) when baseline KV cache is 16-bit and
        ``base_kv_gib > 0``;
      - ``fp8_full`` (``fp8w + fp8a + fp8kv``, W8A8 FP8 GEMM + FP8 KV) so
        optimization agents see both KV-only and full W8A8 FP8 headroom.
    When a serving workload already uses ``fp8`` weights with 16-bit KV cache:
      - emits ``fp8_kv`` (``fp8w + fp8kv``, preserving baseline ``act_dtype``
        and ``use_fp8_gemm``) when ``base_kv_gib > 0``;
      - emits ``fp8_full`` (``fp8w + fp8a + fp8kv``) only if the baseline is
        not already W8A8 (i.e. ``dtype_to_bytes(act_dtype) > 1.0`` or
        ``not use_fp8_gemm``).
    """
    norm = presets.normalize_to_engine_spec(spec_dict)
    params = norm.get("parameters") or {}
    meta = norm.get("_meta") or {}
    regime = str(meta.get("regime") or spec_dict.get("regime") or "").lower()
    if regime not in ("decode", "prefill"):
        return []

    w_dt = str(params.get("weight_dtype") or "bf16").lower()
    kv_dt = str(params.get("kv_dtype") or w_dt).lower()
    act_dt = str(params.get("act_dtype") or "bf16").lower()
    use_fp8_gemm = bool(params.get("use_fp8_gemm", False))
    if w_dt not in ("bf16", "fp16") and not (w_dt == "fp8"
                                             and kv_dt in ("bf16", "fp16")):
        return []

    base_step_ms = 0.0
    base_weights_gib = 0.0
    base_kv_gib = 0.0
    sym_map: dict[str, Any] = dict(baseline_symbols or {})
    if isinstance(baseline_ir, dict):
        base_summary = baseline_ir.get("summary") or {}
        base_step_ms = float(base_summary.get("total_step_time_ms") or 0.0)
        base_hbm = baseline_ir.get("hbm_budget") or {}
        base_weights_gib = float(base_hbm.get("weights_gib") or 0.0)
        base_kv_gib = float(base_hbm.get("kv_cache_gib") or 0.0)
        if not sym_map:
            for item in (baseline_ir.get("parameters")
                         or {}).get("hardware") or []:
                if isinstance(item, dict) and item.get("symbol"):
                    sym_map[str(item["symbol"])] = item.get("value")
    else:
        base_run = api.evaluate_roofline_spec(spec_dict)
        sym_map = dict(base_run.symbols)
        base_hbm_native = base_run.native_result.get("hbm_budget") or {}
        base_weights_gib = float(
            base_hbm_native.get("weights_only_gb")
            or base_hbm_native.get("model_weights_gb") or 0.0)
        base_kv_gib = float(base_hbm_native.get("kv_cache_gb") or 0.0)
        base_step_ms = float((base_run.native_result.get("summary")
                              or {}).get("total_step_time_ms") or 0.0)

    if float(sym_map.get("Peak_MXU_FP8") or params.get("Peak_MXU_FP8")
             or 0.0) <= 0.0:
        return []

    if base_weights_gib <= 0.0 and base_kv_gib <= 0.0:
        return []

    scenario_specs: list[tuple[str, str]] = []
    if w_dt in ("bf16", "fp16"):
        if kv_dt in ("bf16", "fp16") and base_kv_gib > 0.0:
            scenario_specs.append(("fp8_kv", f"{w_dt}w + fp8kv"))
        scenario_specs.append(("fp8_full", "fp8w + fp8a + fp8kv"))
    elif w_dt == "fp8" and kv_dt in ("bf16", "fp16"):
        if base_kv_gib > 0.0:
            scenario_specs.append(("fp8_kv", "fp8w + fp8kv"))
        if core_types.dtype_to_bytes(act_dt) > 1.0 or not use_fp8_gemm:
            scenario_specs.append(("fp8_full", "fp8w + fp8a + fp8kv"))

    if not scenario_specs:
        return []

    out: list[dict[str, Any]] = []
    for scen_name, label in scenario_specs:
        alt_spec = _make_precision_what_if_spec(spec_dict, scen_name)
        alt_run = api.evaluate_roofline_spec(alt_spec)
        alt_ir = translator.translate_to_roofline_ir(alt_run)
        alt_sum = alt_ir.get("summary") or {}
        alt_hbm = alt_ir.get("hbm_budget") or {}
        alt_step_ms = float(alt_sum.get("total_step_time_ms") or 0.0)
        alt_params = alt_run.engine_spec.get("parameters") or {}

        row: dict[str, Any] = {
            "scenario":
            scen_name,
            "label":
            label,
            "weight_dtype":
            str(alt_params.get("weight_dtype") or w_dt),
            "kv_dtype":
            str(alt_params.get("kv_dtype") or "fp8"),
            "act_dtype":
            str(alt_params.get("act_dtype") or w_dt),
            "step_time_ms":
            round(alt_step_ms, 6),
            "compute_time_ms":
            round(float(alt_sum.get("total_compute_time_ms") or 0.0), 6),
            "memory_time_ms":
            round(float(alt_sum.get("total_memory_time_ms") or 0.0), 6),
            "comm_time_ms":
            round(float(alt_sum.get("total_comm_time_ms") or 0.0), 6),
            "overall_bound":
            str(alt_sum.get("overall_bound") or "Memory"),
            "weights_gib":
            round(float(alt_hbm.get("weights_gib") or 0.0), 4),
            "kv_cache_gib":
            round(float(alt_hbm.get("kv_cache_gib") or 0.0), 4),
            "hbm_total_gib":
            round(float(alt_hbm.get("total_required_gib") or 0.0), 4),
            "speedup_vs_baseline":
            round(base_step_ms / alt_step_ms, 4) if
            (base_step_ms > 0.0 and alt_step_ms > 0.0) else 1.0,
        }

        if parsed_workload is not None:
            alt_sched = serving_scheduler.evaluate_serving_schedule(
                alt_spec,
                parsed_workload,
                roofline_model=roofline_model,
            )
            alt_adm = alt_sched.get("admission") or {}
            row["kv_pool_gib"] = round(
                float(alt_adm.get("kv_pool_gib") or 0.0), 4)
            row["kv_cap_reqs_per_engine"] = round(
                float(alt_adm.get("kv_cap_reqs_per_engine") or 0.0), 2)
            base_models = (baseline_serving_schedule.get("models")
                           if isinstance(baseline_serving_schedule, dict) else
                           {}) or {}
            for m_key, m_val in (alt_sched.get("models") or {}).items():
                alt_tps = float(m_val.get("peak_output_tok_s") or 0.0)
                row[f"{m_key}_peak_output_tok_s"] = round(alt_tps, 2)
                base_tps = float(
                    (base_models.get(m_key) or {}).get("peak_output_tok_s")
                    or 0.0)
                if base_tps > 0.0 and alt_tps > 0.0:
                    row[f"{m_key}_speedup_vs_baseline"] = round(
                        alt_tps / base_tps, 4)

        out.append(row)

    return out


def run_cli(
    spec_path: str | os.PathLike[str] | dict[str, Any] | None = None,
    output_path: str | None = "roofline_data.json",
    render_md_path: str | None = None,
    output_dir: str | None = None,
    *,
    cells: Any = None,
    rows: Any = None,
    fusion_mode: str | None = None,
    fusion_groups: Any = None,
    fusion_policy: Any = None,
    export_op_graph: str | None = None,
    serving_workload: Any = None,
    roofline_model: str = "both",
    emit_result_json: str | None = None,
    no_what_if: bool = False,
    sweep_parallelism: Any = None,
    sweep_max_tp: int | None = None,
    sweep_allow_pp: bool = False,
    sweep_allow_ep: bool = False,
    sweep_allow_cp: bool = False,
    sweep_remat_modes: Any = None,
    sweep_hbm_margin: float | None = None,
    sweep_top_k: int | None = None,
    sweep_max_candidates: int | None = None,
) -> dict[str, Any]:
    """Evaluates a call spec with the analytic_roofline engine, validates IR, and writes artifacts."""
    if isinstance(spec_path, dict):
        raw_spec = dict(spec_path)
    elif isinstance(spec_path, str) and spec_path.strip().startswith("{"):
        raw_spec = json.loads(spec_path)
    else:
        resolved_spec_file = call_spec.resolve_call_spec_path(spec_path)
        with open(resolved_spec_file, "r", encoding="utf-8") as f:
            raw_spec = json.load(f)

    for extra_key in ("candidate_id", "id", "name"):
        raw_spec.pop(extra_key, None)

    parsed_fg = (_load_json_arg(fusion_groups)
                 if fusion_groups is not None else None)
    parsed_fp = (_load_json_arg(fusion_policy)
                 if fusion_policy is not None else None)
    if parsed_fg is not None:
        raw_spec["fusion_groups"] = parsed_fg
    if parsed_fp is not None:
        raw_spec["fusion_policy"] = parsed_fp

    validated_spec = call_spec.load_and_validate_call_spec(raw_spec)
    spec_dict = dict(validated_spec)
    parsed_cells = _load_json_arg(cells) if cells is not None else None
    parsed_rows = _parse_rows_arg(rows)
    parsed_workload = (_load_json_arg(serving_workload)
                       if serving_workload is not None else None)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        if not output_path or output_path == "roofline_data.json":
            output_path = os.path.join(output_dir, "roofline_data.json")
        if render_md_path is None and parsed_cells is None:
            render_md_path = os.path.join(output_dir, "roofline_report.md")

    written_artifacts: list[str] = []
    pre_eval_tuple: Any = None
    exported_og: Any = None

    spec_regime = str(spec_dict.get("regime") or "decode").strip().lower()
    is_serving_regime = spec_regime in ("decode", "prefill")
    should_sweep = (sweep_parallelism is not None
                    or spec_dict.get("parallelism_candidates") is not None)
    has_sweep_tuning_flags = any([
        sweep_max_tp is not None,
        bool(sweep_allow_pp),
        bool(sweep_allow_ep),
        bool(sweep_allow_cp),
        sweep_remat_modes is not None,
        sweep_hbm_margin is not None,
        sweep_top_k is not None,
        sweep_max_candidates is not None,
    ])
    if has_sweep_tuning_flags and not should_sweep:
        raise ValueError(
            "--sweep-* tuning flags require --sweep-parallelism or embedded"
            " parallelism_candidates in the call spec.")
    if parsed_cells is not None and should_sweep:
        raise ValueError(
            "--sweep-parallelism / parallelism_candidates cannot be combined"
            " with --cells.")

    what_if_baseline_ir: dict[str, Any] | None = None
    if parsed_cells is not None:
        if export_op_graph:
            exported_og = api.build_op_graph(spec_dict, cells=parsed_cells)
        roofline_data = op_table.build_op_table(
            spec_dict,
            cells=parsed_cells,
            fusion_mode=fusion_mode,
            rows_filter=parsed_rows or None,
            fusion_groups=spec_dict.get("fusion_groups"),
            fusion_policy=spec_dict.get("fusion_policy"),
            op_graph=exported_og,
        )
        if parsed_workload is not None and is_serving_regime:
            roofline_data["serving_schedule"] = (
                serving_scheduler.evaluate_serving_schedule(
                    spec_dict,
                    parsed_workload,
                    roofline_model=roofline_model,
                ))
            if not no_what_if:
                base_run = api.evaluate_roofline_spec(spec_dict)
                what_if_baseline_ir = translator.translate_to_roofline_ir(
                    base_run)
                what_ifs = build_precision_what_ifs(
                    spec_dict,
                    baseline_ir=what_if_baseline_ir,
                    baseline_symbols=base_run.symbols,
                    baseline_serving_schedule=roofline_data[
                        "serving_schedule"],
                    parsed_workload=parsed_workload,
                    roofline_model=roofline_model,
                )
                if what_ifs:
                    roofline_data["what_if_scenarios"] = what_ifs
    else:
        run_res = api.evaluate_roofline_spec(spec_dict)
        pre_eval_tuple = (run_res.engine_spec, run_res.raw_outputs,
                          run_res.symbols)
        roofline_data = translator.translate_to_roofline_ir(run_res)
        roofline_data.setdefault("metadata",
                                 {})["roofline_engine"] = "analytic_roofline"

        if export_op_graph:
            exported_og = api.build_op_graph(
                spec_dict,
                cells=None,
                pre_evaluated=pre_eval_tuple,
            )
        op_tbl = op_table.build_op_table(
            spec_dict,
            cells=None,
            fusion_mode=fusion_mode,
            rows_filter=parsed_rows or None,
            pre_evaluated=pre_eval_tuple,
            fusion_groups=spec_dict.get("fusion_groups"),
            fusion_policy=spec_dict.get("fusion_policy"),
            op_graph=exported_og,
        )
        roofline_data["provenance"] = op_tbl["provenance"]
        roofline_data["layers"] = op_tbl["layers"]
        roofline_data["layer_types"] = op_tbl["layer_types"]
        roofline_data["regimes"] = op_tbl["regimes"]
        roofline_data["rows"] = op_tbl["rows"]
        if "fusion_comparison" in op_tbl:
            roofline_data["fusion_comparison"] = op_tbl["fusion_comparison"]
        if "fusion_groups_summary" in op_tbl:
            roofline_data["fusion_groups_summary"] = op_tbl[
                "fusion_groups_summary"]
        if "filtered_rows_summary" in op_tbl:
            roofline_data["filtered_rows_summary"] = op_tbl[
                "filtered_rows_summary"]
        if parsed_workload is not None and is_serving_regime:
            roofline_data["serving_schedule"] = (
                serving_scheduler.evaluate_serving_schedule(
                    spec_dict,
                    parsed_workload,
                    roofline_model=roofline_model,
                ))

        if not no_what_if:
            what_ifs = build_precision_what_ifs(
                spec_dict,
                baseline_ir=roofline_data,
                baseline_symbols=run_res.symbols,
                baseline_serving_schedule=roofline_data.get(
                    "serving_schedule"),
                parsed_workload=parsed_workload,
                roofline_model=roofline_model,
            )
            if what_ifs:
                roofline_data["what_if_scenarios"] = what_ifs

        if should_sweep:
            base_summary = run_res.native_result.get("summary") or {}
            base_tcfg_cli = spec_dict.get("training_config") or {}
            base_ga_cli = max(
                1, int(base_tcfg_cli.get("gradient_accumulation_steps") or 1))
            base_pp_cli = max(
                1, int(round(float(run_res.symbols.get("PP") or 1))))
            base_step_ms = parallelism_sweep.compute_ga_step_time_ms(
                base_summary, base_pp_cli, base_ga_cli)
            effective_sweep_candidates = (None if sweep_parallelism
                                          == _SWEEP_AUTO_OR_EMBEDDED else
                                          sweep_parallelism)
            eff_hbm_margin = (0.90 if sweep_hbm_margin is None else
                              sweep_hbm_margin)
            eff_top_k = 10 if sweep_top_k is None else sweep_top_k
            eff_max_cands = (parallelism_sweep.DEFAULT_MAX_AUTO_CANDIDATES
                             if sweep_max_candidates is None else
                             sweep_max_candidates)
            roofline_data["parallelism_sweep"] = (
                parallelism_sweep.sweep_parallelism(
                    spec_dict,
                    candidates=effective_sweep_candidates,
                    max_tp=sweep_max_tp,
                    allow_pp=sweep_allow_pp,
                    allow_ep=sweep_allow_ep,
                    allow_cp=sweep_allow_cp,
                    remat_modes=sweep_remat_modes,
                    hbm_margin=eff_hbm_margin,
                    top_k=eff_top_k,
                    max_candidates=eff_max_cands,
                    baseline_step_time_ms=(base_step_ms
                                           if base_step_ms > 0.0 else None),
                ))

        formatter.load_and_validate(roofline_data)
        param_errors = ir_validation.validate_json_parameters(roofline_data)
        if param_errors:
            raise ValueError(
                f"Parameter validation failed for analytic_roofline: {param_errors}"
            )

    if export_op_graph and exported_og is not None:
        og_dir = os.path.dirname(os.path.abspath(export_op_graph))
        if og_dir:
            os.makedirs(og_dir, exist_ok=True)
        with open(export_op_graph, "w", encoding="utf-8") as f:
            json.dump(exported_og.to_mip_json(), f, indent=2)
        written_artifacts.append(os.path.abspath(export_op_graph))

    if output_path:
        out_dir_path = os.path.dirname(os.path.abspath(output_path))
        if out_dir_path:
            os.makedirs(out_dir_path, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(roofline_data, f, indent=2)
        written_artifacts.append(os.path.abspath(output_path))

    if render_md_path:
        md_dir = os.path.dirname(os.path.abspath(render_md_path))
        if md_dir:
            os.makedirs(md_dir, exist_ok=True)
        if parsed_cells is not None and roofline_data.get("per_regime_ir"):
            first_ir = dict(next(iter(
                roofline_data["per_regime_ir"].values())))
            if "serving_schedule" in roofline_data:
                first_ir["serving_schedule"] = roofline_data[
                    "serving_schedule"]
            if "what_if_scenarios" in roofline_data:
                first_ir["what_if_scenarios"] = roofline_data[
                    "what_if_scenarios"]
                if what_if_baseline_ir is not None:
                    first_ir["what_if_baseline"] = {
                        "summary": what_if_baseline_ir.get("summary") or {},
                        "hbm_budget": what_if_baseline_ir.get("hbm_budget")
                        or {},
                    }
            render_fn = getattr(formatter, "render_markdown_report",
                                formatter.render_markdown)
            md_content = render_fn(first_ir)
        else:
            render_fn = getattr(formatter, "render_markdown_report",
                                formatter.render_markdown)
            md_content = render_fn(roofline_data)
        with open(render_md_path, "w", encoding="utf-8") as f:
            f.write(md_content)
        written_artifacts.append(os.path.abspath(render_md_path))

    if emit_result_json:
        res_dir = os.path.dirname(os.path.abspath(emit_result_json))
        if res_dir:
            os.makedirs(res_dir, exist_ok=True)
        if not written_artifacts:
            written_artifacts.append(os.path.abspath(emit_result_json))
        rows_sum = (op_table.filter_rows_for_result(
            roofline_data.get("rows") or [], parsed_rows)
                    if parsed_rows else None)
        res_payload = build_agent_result_payload(
            spec_dict=spec_dict,
            roofline_payload=roofline_data,
            artifacts=written_artifacts,
            rows_summary=rows_sum,
        )
        with open(emit_result_json, "w", encoding="utf-8") as f:
            json.dump(res_payload, f, indent=2)

    return roofline_data


def run_compare_specs(
    compare_specs: str | list[str | dict[str, Any]],
    comparison_output_path: str | None = "roofline_comparison.json",
    output_path: str | None = "roofline_data.json",
    render_md_path: str | None = None,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Evaluates multiple candidate specs and writes roofline_comparison.json and winning IR."""
    if isinstance(compare_specs, str):
        spec_items: list[str | dict[str, Any]] = [
            s.strip() for s in compare_specs.split(",") if s.strip()
        ]
    else:
        spec_items = list(compare_specs)

    if not spec_items:
        raise ValueError(
            "--compare-specs requires at least one candidate spec.")

    candidates_out: list[dict[str, Any]] = []
    candidate_irs: list[dict[str, Any]] = []
    seen_cids: set[str] = set()

    for idx, item in enumerate(spec_items):
        if isinstance(item, dict):
            raw_spec = copy.deepcopy(item)
            spec_path_str: str | None = None
        else:
            item_str = str(item)
            with open(item_str, "r", encoding="utf-8") as f:
                raw_spec = json.load(f)
            spec_path_str = item_str

        cid = str(
            raw_spec.get("candidate_id") or raw_spec.get("id")
            or raw_spec.get("name")
            or (os.path.splitext(os.path.basename(spec_path_str))[0]
                if spec_path_str else f"candidate_{idx}"))
        if cid in seen_cids:
            cid = f"{cid}_{idx}"
        seen_cids.add(cid)

        spec_for_run = copy.deepcopy(raw_spec)
        if spec_for_run.get("parallelism_candidates") is not None:
            raise ValueError("parallelism_candidates cannot be combined with"
                             " --compare-specs.")
        for extra_key in ("candidate_id", "id", "name"):
            spec_for_run.pop(extra_key, None)

        ir_data = run_cli(
            spec_path=spec_for_run,
            output_path=None,
            render_md_path=None,
            output_dir=None,
        )
        candidate_irs.append(ir_data)

        summary = ir_data.get("summary") or {}
        step_ms = float(summary.get("total_step_time_ms", 0.0) or 0.0)
        comp_ms = float(summary.get("total_compute_time_ms", 0.0) or 0.0)
        mem_ms = float(summary.get("total_memory_time_ms", 0.0) or 0.0)
        comm_ms = float(summary.get("total_comm_time_ms", 0.0) or 0.0)
        bound = str(summary.get("overall_bound") or "Memory")
        hbm_gb = float(
            (ir_data.get("hbm_budget") or {}).get("total_required_gib", 0.0)
            or 0.0)
        comp_util_pct = round(
            (comp_ms / step_ms * 100.0) if step_ms > 0.0 else 0.0, 4)
        tput = _compute_throughput_tokens_per_s(ir_data, spec_for_run)

        cand_entry: dict[str, Any] = {
            "candidate_id": cid,
            "spec": spec_for_run,
            "model_overrides": dict(spec_for_run.get("model_overrides") or {}),
            "parallelism": dict(spec_for_run.get("parallelism") or {}),
            "total_step_time_ms": step_ms,
            "total_compute_time_ms": comp_ms,
            "total_memory_time_ms": mem_ms,
            "total_comm_time_ms": comm_ms,
            "overall_bound": bound,
            "throughput_tokens_per_s": tput,
            "hbm_total_gb": hbm_gb,
            "compute_util_pct": comp_util_pct,
        }
        mk_block = summary.get("megakernel")
        if isinstance(mk_block, dict):
            for variant_key in ("naive", "unavoidable_memory"):
                variant = mk_block.get(variant_key)
                if not isinstance(variant, dict):
                    continue
                v_step = float(variant.get("step_time_ms") or 0.0)
                cand_entry[f"megakernel_{variant_key}_step_time_ms"] = v_step
                cand_entry[f"megakernel_{variant_key}_bound"] = variant.get(
                    "bound")
                cand_entry[
                    f"megakernel_{variant_key}_throughput_tokens_per_s"] = _compute_throughput_tokens_per_s(
                        ir_data, spec_for_run, step_ms_override=v_step)
        if spec_path_str:
            cand_entry["spec_path"] = spec_path_str
        if spec_for_run.get("serving_config"):
            cand_entry["serving_config"] = dict(spec_for_run["serving_config"])
        candidates_out.append(cand_entry)

    baseline_cid = candidates_out[0]["candidate_id"]
    base_step = float(candidates_out[0]["total_step_time_ms"])
    best_idx = min(
        range(len(candidates_out)),
        key=lambda i: float(candidates_out[i]["total_step_time_ms"]),
    )
    rec_cid = candidates_out[best_idx]["candidate_id"]
    min_step = float(candidates_out[best_idx]["total_step_time_ms"])
    rel_reduction_pct = round(
        ((base_step - min_step) / base_step *
         100.0) if base_step > 0.0 else 0.0,
        4,
    )
    ranking_asc = [
        c["candidate_id"]
        for c in sorted(candidates_out,
                        key=lambda c: float(c["total_step_time_ms"]))
    ]
    winning_ir = candidate_irs[best_idx]
    winning_spec = candidates_out[best_idx]["spec"]
    engine_id = str((winning_ir.get("metadata") or {}).get("roofline_engine")
                    or "analytic_roofline")

    comparison_payload: dict[str, Any] = {
        "roofline_engine": engine_id,
        "baseline_candidate_id": baseline_cid,
        "recommended_candidate_id": rec_cid,
        "relative_step_time_reduction_pct": rel_reduction_pct,
        "ranking_by_step_time_asc": ranking_asc,
        "candidates": candidates_out,
    }

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        if not output_path or output_path == "roofline_data.json":
            output_path = os.path.join(output_dir, "roofline_data.json")
        if (not comparison_output_path
                or comparison_output_path == "roofline_comparison.json"):
            comparison_output_path = os.path.join(output_dir,
                                                  "roofline_comparison.json")
        if render_md_path is None:
            render_md_path = os.path.join(output_dir, "roofline_report.md")
    else:
        if output_path is None:
            output_path = "roofline_data.json"
        if comparison_output_path is None:
            comparison_output_path = "roofline_comparison.json"
        if render_md_path is None:
            base_out_dir = os.path.dirname(os.path.abspath(output_path))
            render_md_path = os.path.join(base_out_dir, "roofline_report.md")

    if comparison_output_path:
        comp_dir = os.path.dirname(os.path.abspath(comparison_output_path))
        if comp_dir:
            os.makedirs(comp_dir, exist_ok=True)
        with open(comparison_output_path, "w", encoding="utf-8") as f:
            json.dump(comparison_payload, f, indent=2)

    if output_path:
        out_dir_path = os.path.dirname(os.path.abspath(output_path))
        if out_dir_path:
            os.makedirs(out_dir_path, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(winning_ir, f, indent=2)

        std_spec_path = os.path.join(out_dir_path, "roofline_call_spec.json")
        if not os.path.isfile(std_spec_path):
            with open(std_spec_path, "w", encoding="utf-8") as f:
                json.dump(winning_spec, f, indent=2)

    if render_md_path:
        md_dir = os.path.dirname(os.path.abspath(render_md_path))
        if md_dir:
            os.makedirs(md_dir, exist_ok=True)
        render_fn = getattr(formatter, "render_markdown_report",
                            formatter.render_markdown)
        md_content = render_fn(winning_ir)
        md_content = (
            md_content.rstrip() + "\n" +
            _render_candidate_comparison_markdown(comparison_payload))
        with open(render_md_path, "w", encoding="utf-8") as f:
            f.write(md_content)

    return comparison_payload


def run_selftest() -> None:
    """Runs deterministic selftests for op_table, serving_scheduler, and contracts."""
    import math
    import tempfile

    spec = {
        "model":
        "custom",
        "tpu": {
            "accelerator_type": "tpu7x-8",
            "topology": "2x2x2"
        },
        "regime":
        "decode",
        "components": [
            {
                "id": "emb",
                "component": "embedding/token_embedding",
                "layer_count": 1
            },
            {
                "id": "idx",
                "component": "attention/dsa_indexer",
                "layer_count": "L_dsa"
            },
            {
                "id": "attn",
                "component": "attention/mla",
                "layer_count": "L"
            },
            {
                "id": "dense",
                "component": "ffn/dense_ffn",
                "layer_count": "L_dense"
            },
            {
                "id": "moe",
                "component": "ffn/moe",
                "layer_count": "L_moe"
            },
            {
                "id": "norm",
                "component": "norm/rmsnorm",
                "layer_count": "L"
            },
            {
                "id": "head",
                "component": "head/lm_head",
                "layer_count": 1
            },
        ],
        "model_overrides": {
            "name": "glm-5.2-fp8",
            "num_layers": 78,
            "first_k_dense_replace": 3,
            "hidden_dim": 6144,
            "dense_ffn_hidden_dim": 12288,
            "vocab_size": 154880,
            "untied_embeddings": True,
            "num_q_heads": 64,
            "q_lora_rank": 2048,
            "kv_compressed_dim": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "num_experts": 256,
            "top_k": 8,
            "expert_hidden_dim": 2048,
            "num_shared_experts": 1,
            "shared_expert_hidden_dim": 2048,
            "indexer_layers": 21,
            "indexer_freq": 4,
            "indexer_offset": 3,
            "indexer_heads": 32,
            "indexer_head_dim": 128,
            "indexer_topk": 2048,
        },
        "parallelism": {
            "tp": 1,
            "dp": 16,
            "ep": True,
            "ep_comm": "hierarchical_ag"
        },
        "serving_config": {
            "batch_size": 1024,
            "context_len": 9216,
            "weight_dtype": "fp8",
            "kv_dtype": "fp8",
            "mla_absorb_decode": True,
        },
    }
    cells = [
        {
            "name": "prefill",
            "tokens": 8192,
            "kv_len": 8192,
            "batch": 1,
            "mnbt": 1024
        },
        {
            "name": "decode",
            "tokens": 64,
            "kv_len": 9216,
            "batch": 64
        },
    ]
    with tempfile.TemporaryDirectory() as tmp:
        out_json = os.path.join(tmp, "roofline_data.json")
        res_json = os.path.join(tmp, "roofline_result.json")
        data = run_cli(
            spec_path=spec,
            output_path=out_json,
            cells=cells,
            rows=["MLA: QK Rope", "MLA: Query Down Proj"],
            fusion_mode="both",
            serving_workload={
                "isl": 8192,
                "osl": 1024,
                "mnbt": 1024,
                "concurrency": 256
            },
            roofline_model="both",
            emit_result_json=res_json,
        )
        assert data["layers"] == 78
        all_lids = sorted(i for v in data["layer_types"].values()
                          for i in v["layers"])
        assert all_lids == list(range(78))
        for r in data["rows"]:
            if r["unit"] == "mxu" and r["role"] in ("op", "sub"):
                s = r["shape"]
                assert s is not None
                assert s["k"] > 0 and s["m"] > 0 and s["n"] > 0
            assert math.isclose(r["floor_ms_per_pass"] * r["passes"],
                                r["floor_ms"],
                                rel_tol=1e-9)
        m1 = data["serving_schedule"]["models"]["model1"]["points"][0]
        m2 = data["serving_schedule"]["models"]["model2"]["points"][0]
        assert m1["feasible"] and m2["feasible"]
        assert m1["output_tok_s"] > 0 and m2["output_tok_s"] > 0
        assert os.path.isfile(res_json)
        og = api.build_op_graph(spec, cells=cells)
        mip_doc = og.to_mip_json()
        assert mip_doc["schema_version"] == "1.0"
        fg_res = api.evaluate_fusion_groups(
            og,
            [{
                "id":
                "dense_ffn_fused",
                "ops": [
                    "ffn/dense_ffn::gate_up",
                    "ffn/dense_ffn::swiglu",
                    "ffn/dense_ffn::down",
                ],
            }],
        )
        assert fg_res.groups, "Expected non-empty fusion groups in selftest"
        assert fg_res.by_cell["decode"]["custom_fused_total_ms"] < (
            fg_res.by_cell["decode"]["unfused_f1_total_ms"])
    print("selftest: OK")


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    args = parse_args(argv)

    if getattr(args, "selftest", False):
        run_selftest()
        return

    if getattr(args, "show_call_spec_schema", False):
        with open(call_spec.DEFAULT_CALL_SPEC_SCHEMA_PATH,
                  "r",
                  encoding="utf-8") as f:
            sys.stdout.write(f.read())
        return
    if getattr(args, "show_output_schema", False):
        with open(formatter._DEFAULT_SCHEMA_PATH, "r", encoding="utf-8") as f:
            sys.stdout.write(f.read())
        return
    if getattr(args, "list_presets", False):
        print(json.dumps(list_presets(), indent=2))
        return

    if getattr(args, "inspect_preset", None) is not None:
        print(json.dumps(inspect_preset(args.inspect_preset), indent=2))
        return

    if getattr(args, "list_components", False):
        print(json.dumps(list_roofline_components(), indent=2))
        return

    if getattr(args, "inspect_component", None) is not None:
        print(
            json.dumps(inspect_roofline_component(args.inspect_component),
                       indent=2))
        return

    out_dir = args.output_dir
    out_path = args.output
    if out_path is None and out_dir is None:
        out_path = "roofline_data.json"

    if getattr(args, "compare_specs", None):
        if any([
                getattr(args, "sweep_parallelism", None) is not None,
                getattr(args, "sweep_max_tp", None) is not None,
                getattr(args, "sweep_allow_pp", False),
                getattr(args, "sweep_allow_ep", False),
                getattr(args, "sweep_allow_cp", False),
                getattr(args, "sweep_remat_modes", None) is not None,
                getattr(args, "sweep_hbm_margin", None) is not None,
                getattr(args, "sweep_top_k", None) is not None,
                getattr(args, "sweep_max_candidates", None) is not None,
        ]):
            raise ValueError(
                "--sweep-parallelism and --sweep-* flags cannot be combined"
                " with --compare-specs.")
        comp_out = getattr(args, "comparison_output",
                           "roofline_comparison.json")
        run_compare_specs(
            compare_specs=args.compare_specs,
            comparison_output_path=comp_out,
            output_path=out_path,
            render_md_path=args.render_md,
            output_dir=out_dir,
        )
    else:
        run_cli(
            spec_path=args.spec,
            output_path=out_path,
            render_md_path=args.render_md,
            output_dir=out_dir,
            cells=getattr(args, "cells", None),
            rows=getattr(args, "rows", None),
            fusion_mode=getattr(args, "fusion_mode", None),
            fusion_groups=getattr(args, "fusion_groups", None),
            fusion_policy=getattr(args, "fusion_policy", None),
            export_op_graph=getattr(args, "export_op_graph", None),
            serving_workload=getattr(args, "serving_workload", None),
            roofline_model=getattr(args, "roofline_model", "both"),
            emit_result_json=getattr(args, "emit_result_json", None),
            no_what_if=getattr(args, "no_what_if", False),
            sweep_parallelism=getattr(args, "sweep_parallelism", None),
            sweep_max_tp=getattr(args, "sweep_max_tp", None),
            sweep_allow_pp=getattr(args, "sweep_allow_pp", False),
            sweep_allow_ep=getattr(args, "sweep_allow_ep", False),
            sweep_allow_cp=getattr(args, "sweep_allow_cp", False),
            sweep_remat_modes=getattr(args, "sweep_remat_modes", None),
            sweep_hbm_margin=getattr(args, "sweep_hbm_margin", None),
            sweep_top_k=getattr(args, "sweep_top_k", None),
            sweep_max_candidates=getattr(args, "sweep_max_candidates", None),
        )


if __name__ == "__main__":
    main()
