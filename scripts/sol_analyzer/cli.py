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

  --gap_ledger:
    Aggregate one or more `sol_e2e_gaps*.json` passes (plus optional
    `ledger.md` statuses and `--action` notes) into `e2e_gap_closure.{json,md}`.
"""

from __future__ import annotations
if __name__ == '__main__':
    import contextlib as _c, os as _o, pathlib as _p, sys as _s
    if _o.environ.get('TPU_AGENT_SUITE_VENV_ACTIVE') != '1' and _o.environ.get('TPU_AGENT_SUITE_SKIP_AUTO_VENV') != '1':
        with _c.suppress(OSError):
            for _d in _p.Path(__file__).resolve().parents:
                if (_d / 'tpu-agent-suite-build.json').is_file() and (_d / 'framework' / 'plugin_env.py').is_file():
                    _s.path[:0] = [] if str(_d) in _s.path else [str(_d)]
                    from framework import plugin_env as _p_env; _p_env.maybe_reexec_in_host_venv(__file__); break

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
import gap_ledger  # noqa: E402
import hw_config  # noqa: E402


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=(
        "Deterministic TPU E2E sharding/precision sweep (--e2e_sweep), "
        "multi-phase XProf gap ranker (--e2e_gaps), and campaign gap closure "
        "ledger (--gap_ledger)."))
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
    mode.add_argument(
        "--gap_ledger",
        action="store_true",
        help=("Aggregate multiple sol_e2e_gaps*.json passes into "
              "e2e_gap_closure.{json,md}."),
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
              "(bf16,bf16_fp8kv,fp8_online_unfused,fp8_moe,fp8_w8a16,"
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
    p.add_argument(
        "--scan_dir",
        action="append",
        default=[],
        help=("Artifact directory to scan for sol_e2e_gaps*.json passes "
              "(--gap_ledger; repeatable)."),
    )
    p.add_argument(
        "--gap_pass",
        action="append",
        default=[],
        help=("Explicit pass `label=path/to/sol_e2e_gaps.json` in order "
              "(--gap_ledger; repeatable)."),
    )
    p.add_argument(
        "--action",
        action="append",
        default=[],
        help=("Annotate an op attack `op_key=description` "
              "(--gap_ledger; repeatable)."),
    )
    p.add_argument(
        "--out_dir",
        default="",
        help=("Output directory for e2e_gap_closure.{json,md} "
              "(--gap_ledger)."),
    )
    p.add_argument(
        "--md_out",
        default="",
        help="Optional explicit Markdown output path (--gap_ledger).",
    )
    p.add_argument(
        "--min_gap_pct",
        type=float,
        default=gap_ledger.DEFAULT_MIN_GAP_PCT,
        help="Minimum E2E %% threshold for significant gaps (--gap_ledger).",
    )
    p.add_argument(
        "--title",
        default="",
        help="Optional title for the gap closure ledger (--gap_ledger).",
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


def _enclosing_artifacts_dir(json_out_path: str) -> pathlib.Path:
    """Finds the enclosing `artifacts` root for auto-refreshing the ledger."""
    p = pathlib.Path(json_out_path).resolve()
    for parent in p.parents:
        if parent.name == "artifacts":
            return parent
    return p.parent


def _auto_refresh_gap_ledger(json_out_path: str) -> None:
    """Best-effort refresh of `e2e_gap_closure.{json,md}` in the run root."""
    if not json_out_path:
        return
    try:
        artifacts_dir = _enclosing_artifacts_dir(json_out_path)
        gap_ledger.refresh_run_gap_ledger(
            [artifacts_dir],
            out_dirs=[artifacts_dir],
            force=False,
        )
    except Exception:  # noqa: BLE001 — never fail --e2e_gaps on ledger refresh.
        pass


def _run_gap_ledger(args: argparse.Namespace) -> int:
    explicit_passes: list[tuple[str, pathlib.Path]] | None = None
    if args.gap_pass:
        explicit_passes = []
        for idx, spec in enumerate(args.gap_pass, start=1):
            if "=" in spec:
                label, raw_path = spec.split("=", 1)
            else:
                label, raw_path = f"pass_{idx}", spec
            explicit_passes.append((label.strip(), pathlib.Path(raw_path)))

    scan_roots = [pathlib.Path(d) for d in args.scan_dir]
    if not explicit_passes and not scan_roots:
        print(
            "ERROR: --gap_ledger requires --scan_dir or --gap_pass.",
            file=sys.stderr,
        )
        return 2

    actions: dict[str, list[str]] = {}
    for raw in args.action:
        if "=" not in raw:
            continue
        k, note = raw.split("=", 1)
        actions.setdefault(k.strip(), []).append(note.strip())

    out_dirs = [pathlib.Path(args.out_dir)] if args.out_dir else []
    report = gap_ledger.refresh_run_gap_ledger(
        scan_roots,
        out_dirs=out_dirs,
        explicit_passes=explicit_passes,
        actions=actions or None,
        min_gap_pct=args.min_gap_pct,
        title=args.title,
        json_path=args.json_out or None,
        md_path=args.md_out or None,
        force=True,
    )
    if report is None:
        print(
            "ERROR: no valid sol_e2e_gaps*.json passes found.",
            file=sys.stderr,
        )
        return 2

    print(gap_ledger.format_gap_ledger_text(report))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.gap_ledger:
        return _run_gap_ledger(args)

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
    _auto_refresh_gap_ledger(args.json_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
