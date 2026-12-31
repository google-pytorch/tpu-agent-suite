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
"""Post-run serving hill-climb readings (`arm_verdict`).

Run on an arm that is running or finished: did it work, is it noise, why did
it fail. Advisory and stateless.

    early-verdict     Equal-time realtime telemetry early stopping
    verify            Mechanism + noise-aware KEEP/DISCARD read
    noise             Per-concurrency replicate noise vs pooled-sweep variance
    diagnose-failure  Classify failed container logs (vmem_oom vs hbm_oom, ...)
    microbench        Emit a single-host TPU harness (--repo) or grade its log
    stall             Interactivity bands where the last few arms all missed

Pre-launch gates (preflight, legs, kv-replay, roofline, code-limits,
code-gap, ports, predict) are `arm_preflight/cli.py`.
"""
if __name__ == '__main__':
    import contextlib as _c, os as _o, pathlib as _p, sys as _s
    if _o.environ.get('TPU_AGENT_SUITE_VENV_ACTIVE') != '1' and _o.environ.get('TPU_AGENT_SUITE_SKIP_AUTO_VENV') != '1':
        with _c.suppress(OSError):
            for _d in _p.Path(__file__).resolve().parents:
                if (_d / 'tpu-agent-suite-build.json').is_file() and (_d / 'framework' / 'plugin_env.py').is_file():
                    _s.path[:0] = [] if str(_d) in _s.path else [str(_d)]
                    from framework import plugin_env as _p_env; _p_env.maybe_reexec_in_host_venv(__file__); break

import argparse
import dataclasses
import json
import os
import pathlib
import sys
from collections.abc import Mapping, Sequence

# Make `arm_preflight` and `arm_verdict` importable however this is invoked.
_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)
# serving_analysis (detector IDs, serving limits) lives in the sibling
# tpu-sharding family.
_SHARDING_DIR = os.path.join(os.path.dirname(_PARENT_DIR), "tpu-sharding")
if _SHARDING_DIR not in sys.path:
    sys.path.append(_SHARDING_DIR)

# pylint: disable=g-import-not-at-top,wrong-import-position
from arm_preflight import code_gap  # noqa: E402
from arm_preflight import code_limits  # noqa: E402
from arm_preflight import model_plugins  # noqa: E402
from arm_preflight import preflight  # noqa: E402
from arm_verdict import early_verdict  # noqa: E402
from arm_verdict import lessons  # noqa: E402
from arm_verdict import microbench  # noqa: E402
from arm_verdict import run_history  # noqa: E402
from arm_verdict import stall  # noqa: E402
from arm_verdict import verify  # noqa: E402


class CliError(Exception):
    """Bad or missing input; `main` prints it and exits 2 without a traceback."""


_parse_kv_pairs = run_history.parse_kv_pairs
_load_knobs_input = run_history.load_knobs_input


def _cmd_early_verdict(args: argparse.Namespace) -> int:
    arm_text = pathlib.Path(args.arm_log).read_text(encoding="utf-8",
                                                    errors="replace")
    base_text = pathlib.Path(args.baseline_log).read_text(encoding="utf-8",
                                                          errors="replace")
    verdict = early_verdict.assess(
        early_verdict.parse_blocks(arm_text),
        args.arm_chips,
        early_verdict.parse_blocks(base_text),
        args.baseline_chips,
        same_shape=not args.cross_shape,
        target_ratio=args.target_ratio,
        running_s=args.running_seconds,
    )
    if args.json:
        sys.stdout.write(
            json.dumps(dataclasses.asdict(verdict), indent=2) + "\n")
    else:
        sys.stdout.write(
            early_verdict.render(verdict, args.arm_name, args.baseline_name))
    return 0


def _knob_map(plugin_name: str) -> tuple[preflight.KnobMap, str]:
    """Resolves `--plugin` (name, alias or JSON path) to its knob map.

    Returns the map and, when none is registered for the plugin, a warning: the
    checks then fall back to the GLM-5 P/D knob names and limits, which another
    model's recipe may not use.
    """
    kmap = preflight.KNOB_MAPS.get(plugin_name)
    if kmap is None:
        try:
            kmap = preflight.KNOB_MAPS.get(
                model_plugins.get_plugin(plugin_name).name)
        except (KeyError, ValueError, OSError):
            kmap = None
    if kmap is not None:
        return kmap, ""
    fallback = preflight.GLM5_PD_KNOB_MAP
    known = ", ".join(sorted(preflight.KNOB_MAPS))
    return fallback, (
        f"No knob map is registered for --plugin {plugin_name!r}; "
        f"checks use {fallback.name}'s knob names and limits. "
        f"Registered: {known}.")


def _resolve_steps(
    step_args: Sequence[int],
    knobs: Mapping[str, str],
    plugin_name: str,
) -> list[int]:
    if step_args:
        return [int(s) for s in step_args]
    kmap, plugin_warning = _knob_map(plugin_name)
    if plugin_warning:
        sys.stderr.write(f"warning: {plugin_warning}\n")
    shape = preflight.decode_shape(knobs, kmap)
    if shape is not None and shape.cap > 0:
        return [shape.step_tokens]
    return []


def _cmd_microbench(args: argparse.Namespace) -> int:
    if args.bench_log:
        stdout = pathlib.Path(args.bench_log).read_text(encoding="utf-8")
        verdicts = [
            microbench.evaluate_result(p, steps=args.steps)
            for p in microbench.parse_results(stdout)
        ]
        failed = any(not v.passed for v in verdicts)
        if args.json:
            body = (verdicts[0].to_dict()
                    if len(verdicts) == 1 else [v.to_dict() for v in verdicts])
            sys.stdout.write(json.dumps(body, indent=2) + "\n")
        else:
            sys.stdout.write("\n".join(
                microbench.render_verdict(v) for v in verdicts))
        return 1 if failed else 0

    if not args.repo:
        raise ValueError(
            "Provide --bench-log to evaluate or --repo to generate.")
    _, knobs = _load_knobs_input(args.knob, args.config)
    steps = _resolve_steps(args.steps, knobs, args.plugin)
    if not steps:
        raise ValueError(
            "Provide --steps or DECODE_BATCH_CAP via --knob/--config.")
    env = code_gap.recipe_env("", knobs)
    limits = code_limits.scan(args.repo)
    found = (code_limits.new_crossings(limits, steps, args.base_steps, env)
             if args.base_steps else code_limits.crossings(limits, steps, env))
    if not found:
        raise ValueError(f"No crossed size limits found at steps {steps}.")
    if args.limit_name:
        matches = [c for c in found if c.limit.name == args.limit_name]
        if not matches:
            raise ValueError(
                f"Limit {args.limit_name!r} not among crossed limits.")
        chosen = matches[0]
    else:
        non_env = [c for c in found if not c.limit.overridable]
        chosen = non_env[0] if non_env else found[0]
    spec = microbench.spec_from_crossing(chosen,
                                         base_steps=args.base_steps,
                                         env=env)
    script = microbench.render_pytest(spec)
    if args.out:
        out_path = pathlib.Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(script, encoding="utf-8")
    sys.stdout.write(script)
    return 0


def _read_metrics(path: str, point: str) -> dict:
    """A metrics JSON; with `point`, that cell of a serving summary.json."""
    raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not point:
        if isinstance(raw, Mapping) and isinstance(raw.get("cells"), list):
            raise CliError(
                f"{path} is a serving summary.json with several cells: "
                "pass --point <isl>:<osl>:<concurrency>")
        return raw
    try:
        return verify.summary_cell(raw, point)
    except (KeyError, ValueError) as e:
        raise CliError(f"{path}: {e.args[0]}") from e


def _cmd_verify(args: argparse.Namespace) -> int:
    before = _read_metrics(args.baseline, args.point)
    after = _read_metrics(args.candidate, args.point)
    noise_rel = args.noise_rel
    if noise_rel is None:
        # From the two cells' replicates when both have them, else 1%.
        cell_noise = [
            m.get("noise_rel") for m in (before, after)
            if args.point and isinstance(m.get("noise_rel"), float)
        ]
        noise_rel = max(cell_noise) if len(cell_noise) == 2 else 0.01
    comp = verify.compare(before, after)
    mech = None
    if args.target_detector and args.before_findings and args.after_findings:
        b_raw = json.loads(
            pathlib.Path(args.before_findings).read_text(encoding="utf-8"))
        a_raw = json.loads(
            pathlib.Path(args.after_findings).read_text(encoding="utf-8"))
        b_list = b_raw.get("findings", b_raw) if isinstance(b_raw,
                                                            Mapping) else b_raw
        a_list = a_raw.get("findings", a_raw) if isinstance(a_raw,
                                                            Mapping) else a_raw
        mech = verify.check_mechanism(args.target_detector, b_list, a_list)

    failed = after.get("failed") if args.point else None
    verdict = verify.decide_verdict(
        comp,
        noise_rel=noise_rel,
        mechanism=mech,
        eval_drop=args.eval_drop,
        latency_cost=args.latency_cost,
        ttft_limit_ms=args.ttft_limit_ms,
        itl_limit_ms=args.itl_limit_ms,
        failed_requests=failed,
        candidate_metrics=after,
        candidate_status=after.get("status") if args.point else None,
        baseline_status=before.get("status") if args.point else None,
    )
    if args.json:
        sys.stdout.write(json.dumps(verdict.to_dict(), indent=2) + "\n")
    else:
        sys.stdout.write(verify.render_verdict(verdict))
    return 0


def _cmd_stall(args: argparse.Namespace) -> int:
    with open(args.history, encoding="utf-8") as f:
        runs = {r.run_id: r for r in run_history.load_jsonl(f)}
    with open(args.verdicts, encoding="utf-8") as f:
        verdicts = stall.load_verdicts(f)
    win = (args.win
           if args.win is not None else stall.win_threshold(args.noise_rel))
    found = stall.find_stalls(verdicts,
                              runs,
                              min_arms=args.min_arms,
                              win=win,
                              band=args.band,
                              workload=args.workload)
    if args.json:
        sys.stdout.write(
            json.dumps({"stalls": [dataclasses.asdict(s) for s in found]},
                       indent=2) + "\n")
    else:
        sys.stdout.write(stall.render(found))
    return 0


def _cmd_noise(args: argparse.Namespace) -> int:
    lines = pathlib.Path(args.history).read_text(encoding="utf-8").splitlines()
    runs = run_history.load_jsonl(lines)
    recipe = args.recipe or (runs[0].recipe if runs else "default")
    est = run_history.noise_estimate(runs, recipe)
    if args.json:
        body = dataclasses.asdict(est) if est is not None else None
        sys.stdout.write(
            json.dumps({
                "recipe": recipe,
                "noise": body
            }, indent=2) + "\n")
    else:
        sys.stdout.write(run_history.render_noise_markdown(est, recipe))
    return 0


def _cmd_diagnose_failure(args: argparse.Namespace) -> int:
    log_text = pathlib.Path(args.log).read_text(encoding="utf-8",
                                                errors="replace")
    diag = lessons.diagnose_log(
        log_text,
        run_id=args.run_id,
        container=args.container,
    )
    if args.json:
        sys.stdout.write(json.dumps(diag.to_dict(), indent=2) + "\n")
    else:
        sys.stdout.write(lessons.render_diagnosis(diag))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Builds the `arm_verdict/cli.py` argument parser."""
    parser = argparse.ArgumentParser(
        prog="arm_verdict/cli.py",
        description=
        "Deterministic gates, roofline analysis, and predictors for TPU serving hill-climbing.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # 2. early-verdict
    p_ev = sub.add_parser(
        "early-verdict",
        help="Equal-time early stopping from aiperf realtime logs.",
    )
    p_ev.add_argument("--arm-log", required=True, help="Candidate aiperf log.")
    p_ev.add_argument("--baseline-log",
                      required=True,
                      help="Baseline aiperf log.")
    p_ev.add_argument("--arm-chips",
                      type=int,
                      default=16,
                      help="Candidate chip count.")
    p_ev.add_argument("--baseline-chips",
                      type=int,
                      default=16,
                      help="Baseline chip count.")
    p_ev.add_argument("--arm-name", default="candidate")
    p_ev.add_argument("--baseline-name", default="baseline")
    p_ev.add_argument("--target-ratio", type=float, default=1.0)
    p_ev.add_argument(
        "--running-seconds",
        type=float,
        default=0.0,
        help="Elapsed Running seconds for startup wedge check.",
    )
    p_ev.add_argument("--cross-shape", action="store_true")
    p_ev.add_argument("--json", action="store_true")
    p_ev.set_defaults(func=_cmd_early_verdict)

    # 8. microbench
    p_mb = sub.add_parser(
        "microbench",
        help="Generate single-host TPU pytest microbench or gate RESULT log.",
    )
    p_mb.add_argument("--repo", default="")
    p_mb.add_argument("--bench-log", default="")
    p_mb.add_argument("--out", default="")
    p_mb.add_argument("--limit-name", default="")
    p_mb.add_argument("--steps", type=int, nargs="*", default=[])
    p_mb.add_argument("--base-steps", type=int, nargs="*", default=[])
    p_mb.add_argument("--config", default="")
    p_mb.add_argument("--knob", action="append", default=[])
    p_mb.add_argument("--plugin", default=model_plugins.DEFAULT_PLUGIN_NAME)
    p_mb.add_argument("--json", action="store_true")
    p_mb.set_defaults(func=_cmd_microbench)

    # 11. verify
    p_ver = sub.add_parser(
        "verify", help="Verify mechanism & compute noise-aware A/B verdict.")
    p_ver.add_argument("--baseline",
                       required=True,
                       help="Baseline metrics JSON.")
    p_ver.add_argument("--candidate",
                       required=True,
                       help="Candidate metrics JSON.")
    p_ver.add_argument(
        "--noise-rel",
        type=float,
        default=None,
        help=("Replicate noise SD (relative). Default: with --point, the "
              "larger of the two cells' output tokens/s replicate SDs when "
              "both have replicates; else 0.01."))
    p_ver.add_argument("--eval-drop", type=float, default=None)
    p_ver.add_argument(
        "--point",
        default="",
        help=("<isl>:<osl>:<concurrency>: read --baseline and --candidate as "
              "serving_benchmark.py summary.json files and compare that "
              "cell. A candidate cell with failed requests, or whose status "
              "is failed, is DISCARD; a cell that is not ok on the stack arm, "
              "or skipped on the candidate, is INCONCLUSIVE."))
    p_ver.add_argument(
        "--latency-cost",
        choices=verify.LATENCY_COSTS,
        default="veto",
        help=("What a throughput win that worsens latency past 5%% reads as: "
              "veto (default) = INCONCLUSIVE until compared at matched "
              "interactivity; tradeoff = KEEP with the cost listed under "
              "`tradeoffs` (the serving round's rule when no limit was "
              "stated)."))
    p_ver.add_argument("--ttft-limit-ms",
                       type=float,
                       default=None,
                       help="Stated limit on the candidate's median TTFT.")
    p_ver.add_argument("--itl-limit-ms",
                       type=float,
                       default=None,
                       help="Stated limit on the candidate's median ITL.")
    p_ver.add_argument(
        "--target-detector",
        action="append",
        default=[],
        help=(
            "Detector ID (`D8_kv_head_padding`), unambiguous `D<N>` (`D8`), "
            "or semantic slug (`batched_rpa_decode_untunable`). Repeatable."),
    )
    p_ver.add_argument("--before-findings", default="")
    p_ver.add_argument("--after-findings", default="")
    p_ver.add_argument("--json", action="store_true")
    p_ver.set_defaults(func=_cmd_verify)

    # stall
    p_st = sub.add_parser(
        "stall",
        help="Interactivity bands where the last few arms all missed.",
    )
    p_st.add_argument("--history", required=True, help="Run history JSONL.")
    p_st.add_argument("--verdicts",
                      required=True,
                      help="Verdicts JSONL: arm, baseline, decision,"
                      " delta_rel, created[, workload].")
    p_st.add_argument("--min-arms", type=int, default=4)
    p_st.add_argument("--win",
                      type=float,
                      default=None,
                      help="Smallest relative gain that counts as a win.")
    p_st.add_argument("--noise-rel",
                      type=float,
                      default=None,
                      help="Replicate noise SD (relative): win = 2 SDs.")
    p_st.add_argument("--band", type=float, default=0.1)
    p_st.add_argument("--workload", default="")
    p_st.add_argument("--json", action="store_true")
    p_st.set_defaults(func=_cmd_stall)

    # 12. noise
    p_noise = sub.add_parser(
        "noise",
        help="Estimate per-concurrency replicate noise from history JSONL.",
    )
    p_noise.add_argument("--history", required=True)
    p_noise.add_argument("--recipe", default="")
    p_noise.add_argument("--json", action="store_true")
    p_noise.set_defaults(func=_cmd_noise)

    # 13. diagnose-failure
    p_diag = sub.add_parser(
        "diagnose-failure",
        help="Classify failed container log (vmem_oom vs hbm_oom, etc.).",
    )
    p_diag.add_argument("--log", required=True)
    p_diag.add_argument("--run-id", default="failed-run")
    p_diag.add_argument("--container", default="")
    p_diag.add_argument("--json", action="store_true")
    p_diag.set_defaults(func=_cmd_diagnose_failure)

    _add_extension_commands(sub)
    return parser


def _add_extension_commands(sub: argparse._SubParsersAction) -> None:
    """Subcommands a build-time extension adds (`arm_verdict/extensions`)."""
    from arm_verdict import extensions  # pylint: disable=g-import-not-at-top
    for cmd in extensions.collect("COMMANDS"):
        if cmd.name in sub.choices:
            raise ValueError(
                f"extension command {cmd.name!r} redefines a built-in one")
        p = sub.add_parser(cmd.name, help=cmd.help)
        cmd.add_arguments(p)
        p.set_defaults(func=cmd.run)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except CliError as err:
        sys.stderr.write(
            f"arm_verdict/cli.py {args.subcommand}: error: {err}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
