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
"""Checks the harness against production, on the same clock: device time.

A served call's `per_call_us` is XProf device time: the kernel's own time on
the chip, read by tpu-diagnostics from a profile of the server. The harness's
`BASE_TIME_CASE_<i>` is host wall-clock time around the whole compiled step,
dispatch included, and the two cannot be compared. Production has no per-call
wall-clock time either -- the kernel runs inside a larger compiled step -- so
the only valid comparison is device time against device time.

The kernel-worker captures a profile of the *base* kernel on one
`get_inputs()` config (`assemble_profile_run.py base.py ... --configs <j>`),
and tpu-diagnostics reads it, as it read the server's: traces are read there
and nowhere else. One capture records every kernel the config launches, so
every served case checked on that config shares its trace. This script takes
the profiling result it returned, finds the served call's kernel among that
trace's custom calls -- by its operand and output shapes first, then by
name -- and compares the row's `per_call_us` with production's.

Shapes alone do not always pick one kernel. A ragged attention wrapper
launches a decode, a prefill and a mixed kernel on the same buffers, so all
three have the served call's shapes. Among rows with those shapes the one
with the served kernel's name wins, then one of its family (the name before
its first `-`, which survives a change of block sizes). Rows of different
kernels are never averaged: when none of them is named like the served
kernel, the case is `not_comparable`. Averaging them once read a harness
identical to production as 0.54x for the prefill kernel and 2.38x for the
mixed one.

It is a smoke detector, not a target, and it only reports: no verdict stops
a run. A harness whose inputs give the kernel no work -- all-zero lengths,
one shared page -- runs far faster than production, and one that fills every
slot production left empty runs far slower: outside the band (1.5x either
way by default) the verdict is `too_fast` or `too_slow`, with the ratio, so
the report says how far off it is. But production's number is an average over
batches that changed every step, measured inside the model, while the harness
runs one fixed batch alone, so a gap can also be honest.

The 1.5x default is tentative: a guess, not a calibration. It was picked to
sit above the variation one fixed batch could plausibly show against a
moving average, and well below the several-fold gap an empty or overfilled
harness gives. One kernel has been measured so far (ragged paged attention
on a v6e, each config against itself as production): new random data at the
same lengths read 1.000; every slot full read 1.55-1.59 for the decode and
prefill kernels; underfilled, length-1 and empty calls read 0.002 on at
least one kernel each, though the decode kernel alone read 0.843 for the
length-1 call -- so every kernel of a call is checked, each as its own
served case. A served workload's mix of batches has not been
measured, so the band may change once more runs record real ratios. Until
then a gap is flagged, not enforced. Never change inputs to move the ratio
into the band: that makes the check pass by construction.

Printed, one per line, for the worker to read:

    VERDICT: match|too_fast|too_slow|not_comparable|unmeasured|no_reference
    CASE: <served_calls index> <label>
    OP: <the harness op matched, or the candidates when several were>
    MATCHED_BY: shapes|name
    SHAPES: match|differ|unknown, then the served call's and the harness's
            shapes for differ and unknown (unknown: one side recorded none)
    HARNESS_DEVICE_US: <per-call device time in the harness>
    HARNESS_TOTAL_US: <a plain-jax base's listed ops, for reading only>
    PRODUCTION_US: <per_call_us>
    RATIO: <harness / production>
    DETAIL: <why, for anything but match>

Usage:
    python3 check_device_time.py <profiling_result.json> \\
        --state <work>/state.json --case <i> --config <j> \\
        --trace-label config<j> --out <record.json> \\
        [--band 1.5]

Exits 0 once it has a verdict, 2 when an input is unusable.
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
import json
import math
import pathlib
import re
import sys

Path = pathlib.Path

# Tentative: a guess, not a measurement. It may change once TPU runs record
# real harness-to-production ratios (see the module docstring).
DEFAULT_BAND = 1.5
# The instance suffix XLA gives an instruction: `.15` in
# `RPAd-nhs-p128-b8-q1-k768.15`, one per call site in the served graph.
_INSTANCE_SUFFIX = re.compile(r"(\.\d+)+$")
# The layout a shape may end in: `{4,3,2,1,0}` in `bf16[8,16]{1,0}`. The
# harness cannot set it, so it is not part of the comparison.
_LAYOUT = re.compile(r"\{[^}]*\}$")


def kernel_name(name):
    """The kernel's name with any instance suffix removed.

    A served case's `label` is the trace's label or phase, then the trace
    name: `decode / RPA-HD_64-bq_16-bkvp_16-p_256`. The name is its last
    word. A Pallas kernel's trace name carries its block configuration, so a
    harness that compiled a different variant of the kernel shows a
    different name.
    """
    words = str(name).split()
    return _INSTANCE_SUFFIX.sub("", words[-1]) if words else ""


def kernel_family(name):
    """`RPAd-p_16-bq_1_1-bkv_4096_4096.1` -> `RPAd`: the kernel without its
    block configuration, which a harness compiled for other inputs may pick
    differently."""
    return kernel_name(name).split("-", 1)[0]


def _shapes(call_shapes):
    """(operands, outputs) with layouts removed, or None when not given."""
    if not isinstance(call_shapes, dict):
        return None
    operands = call_shapes.get("operands")
    outputs = call_shapes.get("outputs")
    if not operands and not outputs:
        return None
    return (tuple(_LAYOUT.sub("",
                              str(s).strip()) for s in operands or []),
            tuple(_LAYOUT.sub("",
                              str(s).strip()) for s in outputs or []))


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def is_custom_call(row):
    """A Pallas or Mosaic kernel's row.

    Every served case is a custom call -- `served_calls` collects the rows
    whose `source_file` is the kernel's, and only a custom call has one -- so
    only a custom call in the harness can be the same kernel. `hlo_op`
    decides when the row has one: tpu-diagnostics records `call_shapes` for
    copies and fusions too, so on a TPU trace a shape says nothing about what
    kind of op the row is. Only a row without `hlo_op` falls back to having
    shapes at all.
    """
    hlo_op = str(row.get("hlo_op") or "")
    if hlo_op:
        # `custom-call.3` (an instruction) or `custom-call` (a category).
        return "customcall" in re.sub(r"[\s_-]", "", hlo_op.lower())
    return _shapes(row.get("call_shapes")) is not None


def _names(rows):
    return [kernel_name(row.get("trace_name", "")) for row in rows]


def find_kernel(hot_ops, case):
    """(matching custom-call rows, 'shapes' | 'name' | None).

    Shapes first: they are what production's call and the harness's call
    have in common however each was compiled and named, and a match also
    proves the profiled config is the served call. The name only when no
    row has the case's shapes.

    One wrapper can launch several kernels on the same buffers -- a ragged
    attention call runs a decode, a prefill and a mixed kernel -- so several
    rows can have the served call's shapes. Those are narrowed to the rows
    with the served kernel's name, or failing that its family. When they
    still name more than one family, `check()` refuses to pick one.
    """
    calls = [row for row in hot_ops if is_custom_call(row)]
    want = _shapes(case.get("call_shapes"))
    name = kernel_name(case.get("label", ""))
    if want is not None:
        rows = [
            row for row in calls if _shapes(row.get("call_shapes")) == want
        ]
        if len(set(_names(rows))) > 1:
            for same in (
                    lambda r: kernel_name(r.get("trace_name", "")) == name,
                    lambda r: kernel_family(r.get("trace_name", "")
                                            ) == kernel_family(name)):
                narrowed = [row for row in rows if same(row)]
                if narrowed:
                    rows = narrowed
                    break
        if rows:
            return rows, "shapes"
    rows = [
        row for row in calls if kernel_name(row.get("trace_name", "")) == name
    ]
    return rows, ("name" if rows else None)


def _listed(hot_ops, limit=8):
    return ", ".join(
        f"{row.get('trace_name')} ({row.get('per_call_us')} us/call,"
        f" {(row.get('call_shapes') or {}).get('operands')})"
        for row in hot_ops[:limit]) or "none"


def _trace(result, trace_label):
    for trace in result.get("traces") or []:
        if isinstance(trace, dict) and trace.get("label") == trace_label:
            return trace
    return None


def _shape_text(shapes):
    if shapes is None:
        return "none recorded"
    operands, outputs = shapes
    return f"({', '.join(operands)}) -> ({', '.join(outputs)})"


def check(result,
          case,
          case_index,
          config_index,
          trace_label,
          band=DEFAULT_BAND):
    """The verdict record for one served case."""
    record = {
        "case": case_index,
        "label": case.get("label", ""),
        "config": config_index,
        "trace_label": trace_label,
        "op": None,
        "matched_by": None,
        "shapes_match": None,
        "served_shapes": None,
        "harness_shapes": None,
        "harness_device_us": None,
        "harness_total_us": None,
        "production_us": _number(case.get("per_call_us")),
        "ratio": None,
        "band": band,
        "verdict": None,
        "detail": "",
    }
    if record["production_us"] is None:
        record["verdict"] = "no_reference"
        record["detail"] = (
            f"served case {case_index} has no numeric per_call_us"
            f" ({case.get('per_call_us')!r}): there is no production device"
            " time to check against")
        return record

    if result.get("status") != "reported":
        why = (result.get("summary") or result.get("failure_reason")
               or "no reason given")
        record["verdict"] = "unmeasured"
        record["detail"] = (
            f"tpu-diagnostics returned"
            f" {result.get('status')!r}, not 'reported': {why}")
        return record
    trace = _trace(result, trace_label)
    if trace is None:
        record["verdict"] = "unmeasured"
        record["detail"] = (
            f"the profiling result has no trace labelled {trace_label!r}")
        return record
    hot_ops = [
        row for row in trace.get("hot_ops") or [] if isinstance(row, dict)
    ]
    if not hot_ops:
        record["verdict"] = "unmeasured"
        record["detail"] = (
            f"trace {trace_label!r} lists no hot_ops: tpu-diagnostics found no"
            " op with device time in the harness capture")
        return record

    if not any(is_custom_call(row) for row in hot_ops):
        # A base kernel written in plain jax: XLA fusions, no custom call.
        # It is a different implementation of the served kernel, so its
        # time says how fast that implementation is, not how much work the
        # inputs carry; a total is recorded for reading, never judged.
        times = [_number(row.get("per_call_us")) for row in hot_ops]
        if all(t is not None for t in times):
            record["harness_total_us"] = round(sum(times), 3)
            total = (" Sum of the listed ops' per-call times, for reading"
                     f" only: {record['harness_total_us']} us against"
                     f" production's {record['production_us']} us.")
        else:
            total = (" No total: not every listed op has a numeric"
                     " per_call_us.")
        record["verdict"] = "not_comparable"
        record["detail"] = (
            "the base kernel compiles to no custom call -- it is plain jax,"
            " a different implementation from the served kernel -- so its"
            " device time cannot show whether the inputs match the served"
            f" call.{total} Harness ops: {_listed(hot_ops)}")
        return record

    rows, matched_by = find_kernel(hot_ops, case)
    if not rows:
        record["verdict"] = "not_comparable"
        record["detail"] = (
            "no custom call in the harness capture has the served call's"
            " shapes or is named"
            f" {kernel_name(record['label'])!r}, so the harness ran a"
            " different call or variant than the served one. Harness ops:"
            f" {_listed(hot_ops)}")
        return record

    names = [row.get("trace_name") for row in rows]
    record["op"] = names[0] if len(names) == 1 else names
    record["matched_by"] = matched_by
    served_shapes = _shapes(case.get("call_shapes"))
    harness_shapes = _shapes(rows[0].get("call_shapes"))
    record["served_shapes"] = _shape_text(served_shapes)
    record["harness_shapes"] = _shape_text(harness_shapes)
    if matched_by == "shapes":
        record["shapes_match"] = True
    elif served_shapes is not None and all(
            _shapes(row.get("call_shapes")) is not None for row in rows):
        # Both sides recorded shapes, and they are not the same.
        record["shapes_match"] = False
    # Otherwise one side recorded none -- XProf printed no instruction text
    # for the op -- and `shapes_match` stays None: unknown, not a difference.

    families = sorted({kernel_family(name) for name in names})
    if len(families) > 1:
        record["verdict"] = "not_comparable"
        record["detail"] = (
            f"{len(names)} custom calls of different kernels"
            f" ({', '.join(families)}) have the served call's shapes, and"
            " none is named like the served kernel"
            f" {kernel_name(record['label'])!r}, so it cannot be told which"
            " one is the served call; their times are not averaged. Harness"
            f" ops: {_listed(rows)}")
        return record

    shape_note = ""
    if record["shapes_match"] is False:
        shape_note = (" The profiled config does not have the served call's"
                      f" shapes: served {_shape_text(served_shapes)},"
                      f" harness {_shape_text(harness_shapes)}.")
    elif record["shapes_match"] is None:
        shape_note = (" Shapes not compared: the served call or the harness"
                      " op has none recorded (served"
                      f" {_shape_text(served_shapes)}, harness"
                      f" {_shape_text(harness_shapes)}).")

    times = [_number(row.get("per_call_us")) for row in rows]
    if any(t is None for t in times):
        record["verdict"] = "unmeasured"
        record["detail"] = (
            "tpu-diagnostics gave no numeric per_call_us for the matched op: "
            + ", ".join(f"{row.get('trace_name')}={row.get('per_call_us')!r}"
                        for row in rows) + shape_note)
        return record

    # Two rows are two call sites of the kernel in one config: equal weight,
    # since each runs once per step.
    per_call = sum(times) / len(times)
    ratio = per_call / record["production_us"]
    record.update({
        "harness_device_us": round(per_call, 3),
        "ratio": round(ratio, 3),
    })
    production = record["production_us"]
    if ratio < 1.0:
        gap = (f"{1 / ratio:.2f}x below production's {production} us: the"
               " inputs likely give it less work than production -- fewer"
               " live sequences, shorter or zero lengths, every sequence on"
               " the same pages")
    else:
        gap = (f"{ratio:.2f}x above production's {production} us: the inputs"
               " likely give it more work than production -- every slot"
               " live, or contexts longer than the served load")
    measured = f"the base kernel ran {per_call:.3f} us per call on the device, "
    if ratio < 1.0 / band:
        record["verdict"] = "too_fast"
    elif ratio > band:
        record["verdict"] = "too_slow"
    else:
        record["verdict"] = "match"
        if shape_note:
            record["detail"] = shape_note.strip()
        return record
    record["detail"] = (
        measured + gap + f"; outside the {band}x band. Reported"
        " only: the band is a tentative guess, so this does not"
        " stop the run." + shape_note)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare the base kernel's device time in the harness"
        " with a served call's production device time.")
    parser.add_argument("result_json",
                        help="The profiling result tpu-diagnostics returned"
                        " for the harness captures, as the loop saved it.")
    parser.add_argument("--state",
                        required=True,
                        help="<work>/state.json, for `served_calls`.")
    parser.add_argument("--case",
                        type=int,
                        required=True,
                        help="Index of the case in `served_calls.cases`.")
    parser.add_argument("--config",
                        type=int,
                        required=True,
                        help="Index of the `get_inputs()` config that was"
                        " profiled for it.")
    parser.add_argument("--trace-label",
                        required=True,
                        help="The label the capture of this case's config"
                        " carries in the profiling result, e.g. `config0`."
                        " Every case checked on one config shares it.")
    parser.add_argument("--out",
                        required=True,
                        help="Where to write the verdict record as JSON.")
    parser.add_argument("--band",
                        type=float,
                        default=DEFAULT_BAND,
                        help="Outside this ratio either way: `too_fast` or"
                        " `too_slow`. Reported only; no verdict stops a run.")
    args = parser.parse_args(argv)

    if not math.isfinite(args.band) or args.band <= 1.0:
        print(f"ERROR: --band must be a finite number above 1.0, got"
              f" {args.band}")
        return 2
    try:
        result = json.loads(Path(args.result_json).read_text())
        state = json.loads(Path(args.state).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: cannot read the inputs: {exc}")
        return 2
    if not isinstance(result, dict) or "status" not in result:
        print(f"ERROR: {args.result_json} is not a profiling result: no"
              " `status` field")
        return 2
    cases = ((state.get("served_calls") or {}).get("cases") or [])
    if not 0 <= args.case < len(cases):
        print(f"ERROR: state.served_calls has no case {args.case}"
              f" ({len(cases)} cases)")
        return 2

    record = check(result, cases[args.case], args.case, args.config,
                   args.trace_label, args.band)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=2) + "\n")

    print(f"VERDICT: {record['verdict']}")
    print(f"CASE: {args.case} {record['label']}")
    if record["op"] is not None:
        print(f"OP: {record['op']}")
        print(f"MATCHED_BY: {record['matched_by']}")
        if record["shapes_match"] is True:
            print("SHAPES: match")
        else:
            word = "differ" if record["shapes_match"] is False else "unknown"
            print(f"SHAPES: {word}: served {record['served_shapes']},"
                  f" harness {record['harness_shapes']}")
    for key, field in (("HARNESS_DEVICE_US", "harness_device_us"),
                       ("HARNESS_TOTAL_US", "harness_total_us"),
                       ("PRODUCTION_US", "production_us"), ("RATIO", "ratio")):
        if record[field] is not None:
            print(f"{key}: {record[field]}")
    if record["detail"]:
        print(f"DETAIL: {record['detail']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
