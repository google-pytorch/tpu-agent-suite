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
"""Standalone CLI for sol_analyzer steady-state E2E sweeps and XProf gap ranking.

Subcommands (selected via flags):
  --e2e_sweep:
    Sweep valid (TP x DP) layouts across an allowed precision ladder and emit
    compact JSON (`sol_e2e_sweep.json`) with recommended sharding and dual SOL
    ceilings (same-precision + accuracy-gated quantized).

  --e2e_gaps:
    Read local `.xplane.pb` traces (prefill_only, decode_only, optional
    prefill_heavy), run `tpu_hlo_dag` compiler-DAG attribution, combine by
    steady-state step mix (f_mix vs 1 - f_mix, with ragged decode ops weighted
    at 100%), and emit ranked `e2e_biggest_gaps` JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

# Allow direct invocation `python3 .../sol_analyzer/cli.py` without PYTHONPATH.
_SELF_DIR = str(pathlib.Path(__file__).resolve().parent)
if _SELF_DIR not in sys.path:
    sys.path.insert(0, _SELF_DIR)

import e2e_format  # noqa: E402
import e2e_gaps  # noqa: E402
import e2e_sweep  # noqa: E402
import hw_config  # noqa: E402


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=(
        "Deterministic TPU E2E sharding/precision sweep (--e2e_sweep) and "
        "multi-phase XProf gap ranker (--e2e_gaps)."))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--e2e_sweep",
        action="store_true",
        help="Run a steady-state (TP x DP) x Precision sharding sweep.",
    )
    mode.add_argument(
        "--e2e_gaps",
        action="store_true",
        help=("Combine local prefill/decode/mixed .xplane.pb traces into "
              "ranked E2E gaps."),
    )
    p.add_argument(
        "--hf_config",
        default="",
        help="Path to HuggingFace model config.json (--e2e_sweep, --e2e_gaps).",
    )
    p.add_argument(
        "--hardware",
        default="tpu7x=2x2x1",
        help="Hardware spec (default: tpu7x=2x2x1).",
    )
    p.add_argument("--tp", type=int, default=2, help="TP degree (default: 2).")
    p.add_argument(
        "--dp",
        type=int,
        default=0,
        help=("Optional DP replica count (0 = auto-derived as "
              "total_devices // tp). Validated when provided."),
    )
    p.add_argument(
        "--ep",
        type=int,
        default=1,
        help="Expert parallelism degree for MoE models (default: 1).",
    )
    p.add_argument(
        "--weight_dtype",
        default="",
        help="Weight dtype override (default: auto from config.json).",
    )
    p.add_argument(
        "--act_dtype",
        default="",
        help="Activation dtype override (default: auto from config.json).",
    )
    p.add_argument(
        "--kv_cache_dtype",
        default="",
        help="KV cache dtype override (default: auto from config.json).",
    )
    p.add_argument(
        "--allowed_precisions",
        default="",
        help=("Comma-separated precision presets for --e2e_sweep "
              "(bf16,bf16_fp8kv,fp8_online_unfused,fp8_online_bf16kv,"
              "fp8_moe,fp8_w8a16,"
              "fp8_mlp_attn,fp8_selective,fp8_full,current)."),
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=0,
        help="Slice-wide concurrency across all DP replicas.",
    )
    p.add_argument(
        "--chunk_budget",
        type=int,
        default=0,
        help="Per-replica mixed-step token budget (MNBT).",
    )
    p.add_argument("--isl", type=int, default=0, help="Prompt length (ISL).")
    p.add_argument("--osl", type=int, default=0, help="Output length (OSL).")
    p.add_argument(
        "--xprof_prefill_session",
        default="",
        help=
        "Local .xplane.pb file or directory for prefill_only (--e2e_gaps).",
    )
    p.add_argument(
        "--xprof_decode_session",
        default="",
        help="Local .xplane.pb file or directory for decode_only (--e2e_gaps).",
    )
    p.add_argument(
        "--xprof_mixed_session",
        default="",
        help=("Optional local .xplane.pb file or directory for prefill_heavy "
              "(--e2e_gaps)."),
    )
    p.add_argument(
        "--min_tp",
        type=int,
        default=1,
        help=("Minimum deployable TP degree for --e2e_sweep and --e2e_gaps "
              "target ceiling."),
    )
    p.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.0,
        help=("Optional serving HBM utilization fraction in (0, 1] "
              "(0 = hardware default reserve)."),
    )
    p.add_argument(
        "--max_num_seqs",
        type=int,
        default=0,
        help="Optional per-replica active sequence cap (0 = uncapped).",
    )
    p.add_argument(
        "--max_ttft_ms",
        "--max-ttft-ms",
        dest="max_ttft_ms",
        type=float,
        default=None,
        help=("Optional TTFT SLO in ms for --e2e_sweep; a point over it gets "
              "meets_slo=false."),
    )
    p.add_argument(
        "--max_itl_ms",
        "--max-itl-ms",
        dest="max_itl_ms",
        type=float,
        default=None,
        help=("Optional ITL (TPOT) SLO in ms for --e2e_sweep. The modeled ITL "
              "is uncalibrated; confirm feasibility with a measured cell."),
    )
    p.add_argument(
        "--allow_hlo_mismatch",
        action="store_true",
        help=("Warn instead of failing when compiled HLO collectives fail "
              "hlo_check in --e2e_gaps."),
    )
    p.add_argument(
        "--json_out",
        default="",
        help="Write structured JSON output to this path.",
    )
    return p.parse_args(argv)


def _serving_text(args: argparse.Namespace) -> str:
    if args.dp > 0:
        _, total_devices, _ = hw_config.parse_slice_dims(args.hardware)
        if args.tp * args.dp != total_devices:
            raise SystemExit(
                f"ERROR: --tp {args.tp} * --dp {args.dp} != {total_devices} "
                f"devices on --hardware {args.hardware}")
    cfg: dict[str, object] = {
        "hardware": args.hardware,
        "tp": args.tp,
        "batch": args.concurrency or 256,
        "prompt_len": args.isl or 8192,
        "output_len": args.osl or 1024,
        "prefill_tokens": args.chunk_budget or 2048,
    }
    if args.weight_dtype:
        cfg["weight_dtype"] = args.weight_dtype
    if args.act_dtype:
        cfg["act_dtype"] = args.act_dtype
    if args.kv_cache_dtype:
        cfg["kv_cache_dtype"] = args.kv_cache_dtype
    if args.ep > 1:
        cfg["ep"] = args.ep
    return json.dumps(cfg)


def _write_json(path: str, payload: dict[str, object]) -> None:
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
    print(f"wrote {path}")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if not args.hf_config:
        print(
            "ERROR: --hf_config is required for --e2e_sweep and --e2e_gaps.",
            file=sys.stderr,
        )
        return 2

    hf_text = pathlib.Path(args.hf_config).read_text(encoding="utf-8")
    serving_text = _serving_text(args)
    conc = args.concurrency or None
    chunk = args.chunk_budget or None
    isl = args.isl or None
    osl = args.osl or None
    gpu_mem = (args.gpu_memory_utilization
               if args.gpu_memory_utilization > 0.0 else None)

    if args.e2e_sweep:
        if args.allowed_precisions.strip():
            precisions = [
                p.strip() for p in args.allowed_precisions.split(",")
                if p.strip()
            ]
        else:
            precisions = list(e2e_sweep.default_allowed_precisions(hf_text))
        report = e2e_sweep.run_e2e_sweep(
            hf_text,
            serving_text,
            allowed_precisions=precisions,
            concurrency=conc,
            chunk_budget=chunk,
            isl=isl,
            osl=osl,
            min_tp=args.min_tp,
            gpu_memory_utilization=gpu_mem,
            max_num_seqs=args.max_num_seqs or None,
            max_ttft_ms=args.max_ttft_ms,
            max_itl_ms=args.max_itl_ms,
        )
        print(e2e_format.format_e2e_sweep(report))
        _write_json(args.json_out, report.to_dict())
        return 0

    if not args.xprof_prefill_session or not args.xprof_decode_session:
        print(
            "ERROR: --e2e_gaps requires --xprof_prefill_session and"
            " --xprof_decode_session",
            file=sys.stderr,
        )
        return 2
    report = e2e_gaps.analyze_tpu_e2e_gaps(
        hf_text,
        serving_text,
        prefill_session_dir=args.xprof_prefill_session,
        decode_session_dir=args.xprof_decode_session,
        mixed_session_dir=args.xprof_mixed_session or "",
        concurrency=conc,
        chunk_budget=chunk,
        isl=isl,
        osl=osl,
        min_tp=args.min_tp,
        gpu_memory_utilization=gpu_mem,
        max_num_seqs=args.max_num_seqs or None,
        strict_hlo_check=not args.allow_hlo_mismatch,
    )
    print(e2e_format.format_e2e_gaps(report))
    _write_json(args.json_out, report.to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
