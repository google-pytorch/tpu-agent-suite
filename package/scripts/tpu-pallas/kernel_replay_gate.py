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
"""Replay gate: do generated instruments reproduce production?

    kernel_replay_gate.py run --instruments <dir> --trace-names NAME ... \
        [--served-per-call-us NAME=US ...] [--timing-cell NAME=CELL ...] \
        [--tolerance 0.15] --out gate.json
    kernel_replay_gate.py evaluate --evidence evidence.json [same options]

`run` imports the instruments (on the target, in tpu-pallas Job #1),
collects evidence and evaluates it; `evaluate` judges evidence collected
elsewhere. Four gates:

- G1 identity: every kernel the incumbent lowers is a served trace name, and
  every served trace name is lowered by some cell.
- G2 copy fidelity: two runs of every cell are bitwise equal, and so is a run
  with the identity override (the tile config the heuristic chose, passed
  explicitly). No identity override is `incomplete`, which fails.
- G3 timing fidelity: mean per-call microseconds across the production cells
  that lower a trace name (or the explicit cell given via `--timing-cell`) is
  within the tolerance of the served per-call time given for it.
  No served number is `not_run`: the gate can still pass, but no served-time
  claim may rest on the harness.
- G4 the oracle can fail: the oracle accepts the incumbent on every cell, and
  rejects every injected fault on the production cell classes.

The instruments protocol, as gen_kernel_harness.py writes it:

    cells.load_cells() -> [cell]          cell.name, .phase, .production
    incumbent.incumbent(cell, **overrides) -> output
    incumbent.identity_overrides(cell) -> dict | None
    incumbent.lowered_kernel_names(cell) -> [str]
    bench.time_per_call_us(cell) -> float
    test_accuracy.check(cell, output) -> bool
    test_accuracy.fault_classes(cell) -> [str]
    test_accuracy.inject(cell, fault) -> cell

A passing `gate.json` records `file_sha256` for the harness files (omitted on fail).
Exit codes: 0 pass; 1 fail; 2 usage; 3 the instruments miss the protocol.
Standard library only; `run` needs whatever the instruments import.
"""

import argparse
import hashlib
import importlib
import json
import math
import os
import sys
import traceback

DEFAULT_TOLERANCE = 0.15
PROTOCOL = {
    "cells": ("load_cells", ),
    "incumbent": ("incumbent", "identity_overrides", "lowered_kernel_names"),
    "bench": ("time_per_call_us", ),
    "test_accuracy": ("check", "fault_classes", "inject"),
}
HARNESS_FILES = (
    "capture_cells.json",
    "cells.py",
    "incumbent.py",
    "bench.py",
    "test_accuracy.py",
)

# --------------------------------------------------------------------------
# Digests: bitwise identity of whatever the incumbent returns.


def digest(value):
    """sha256 over dtype, shape and bytes of every leaf of `value`."""
    h = hashlib.sha256()
    _feed(h, value)
    return h.hexdigest()


def _feed(h, value):
    if isinstance(value, (list, tuple)):
        h.update(f"seq{len(value)}(".encode())
        for item in value:
            _feed(h, item)
        h.update(b")")
        return
    if isinstance(value, dict):
        for key in sorted(value):
            h.update(f"key:{key}".encode())
            _feed(h, value[key])
        return
    if isinstance(value, (bytes, bytearray)):
        h.update(bytes(value))
        return
    if hasattr(value, "tobytes") and not hasattr(value, "__array__"):
        h.update(value.tobytes())
        return
    if hasattr(value, "__array__") or hasattr(value, "tobytes"):
        import numpy as np  # only for array outputs, on the target
        array = np.asarray(value)
        h.update(f"{array.dtype}{array.shape}".encode())
        h.update(array.tobytes())
        return
    h.update(repr(value).encode())


# --------------------------------------------------------------------------
# Judging evidence


def _gate(status, **detail):
    return dict(status=status, **detail)


def judge_identity(cells, trace_names):
    if not trace_names:
        return _gate("fail", reason="no served trace names given")
    lowered = {c["name"]: list(c.get("lowered_names") or []) for c in cells}
    union = sorted({n for names in lowered.values() for n in names})
    unexpected = sorted(set(union) - set(trace_names))
    missing = sorted(set(trace_names) - set(union))
    status = "pass" if not unexpected and not missing else "fail"
    return _gate(status,
                 lowered=lowered,
                 unexpected=unexpected,
                 missing=missing)


def judge_fidelity(cells):
    problems = {}
    incomplete = []
    for c in cells:
        runs = c.get("digests") or []
        if len(runs) < 2 or len(set(runs)) != 1:
            problems[c["name"]] = "two runs differ" if len(
                runs) >= 2 else "fewer than two runs"
            continue
        identity = c.get("identity_digest")
        if identity is None:
            incomplete.append(c["name"])
        elif identity == "error":
            problems[c["name"]] = "identity override raised an error"
        elif identity != runs[0]:
            problems[c["name"]] = "identity override changes the output"
    if problems:
        return _gate("fail", problems=problems, incomplete=incomplete)
    if incomplete:
        return _gate("incomplete",
                     incomplete=incomplete,
                     reason="no identity override: finish"
                     " incumbent.identity_overrides")
    return _gate("pass")


def judge_timing(cells, served, tolerance, timing_cells=None):
    if not served:
        return _gate("not_run", reason="no served per-call time given")
    timing_cells = dict(timing_cells or {})
    rows, failed = {}, False
    for name, served_us in sorted(served.items()):
        lowering = [
            c for c in cells if name in (c.get("lowered_names") or [])
            and isinstance(c.get("per_call_us"), (int, float))
        ]
        lowering.sort(key=lambda c: (not c.get("production"), c["name"]))
        if not lowering:
            rows[name] = {
                "served_us": served_us,
                "status": "fail",
                "reason": "no measured cell lowers this kernel"
            }
            failed = True
            continue
        chosen_name = timing_cells.get(name)
        if chosen_name is not None:
            selected = [c for c in lowering if c["name"] == chosen_name]
            if not selected:
                rows[name] = {
                    "served_us":
                    served_us,
                    "status":
                    "fail",
                    "reason":
                    f"requested timing cell {chosen_name!r} does not lower"
                    " this kernel",
                }
                failed = True
                continue
        else:
            prod = [c for c in lowering if c.get("production")]
            selected = prod or lowering
        measured = sum(float(c["per_call_us"])
                       for c in selected) / len(selected)
        ratio = measured / served_us if served_us else math.inf
        ok = abs(ratio - 1.0) <= tolerance + 1e-9
        failed |= not ok
        cell_label = (selected[0]["name"] if len(selected) == 1 else
                      f"mean({','.join(c['name'] for c in selected)})")
        rows[name] = {
            "cell": cell_label,
            "cells": {
                c["name"]: round(float(c["per_call_us"]), 3)
                for c in selected
            },
            "measured_us": round(measured, 3),
            "served_us": served_us,
            "delta_pct": round((ratio - 1.0) * 100, 2),
            "status": "pass" if ok else "fail",
        }
    return _gate("fail" if failed else "pass", tolerance=tolerance, rows=rows)


def judge_oracle(cells):
    rejected = [c["name"] for c in cells if c.get("oracle_clean") is not True]
    rates, blind = {}, {}
    for c in cells:
        if not c.get("production"):
            continue
        faults = c.get("faults") or {}
        caught = sum(1 for hit in faults.values() if hit is True)
        phase = c.get("phase", c["name"])
        prev = rates.get(phase, [0, 0])
        rates[phase] = [prev[0] + caught, prev[1] + len(faults)]
        missed = sorted(f for f, hit in faults.items() if hit is not True)
        if missed:
            blind.setdefault(phase, []).extend(missed)
        if not faults:
            blind.setdefault(phase, []).append("no fault classes")
    status = "pass" if not rejected and not blind and rates else "fail"
    return _gate(status,
                 oracle_rejects_incumbent=rejected,
                 catch_rate={
                     k: f"{v[0]}/{v[1]}"
                     for k, v in rates.items()
                 },
                 blind=blind,
                 reason=None if rates else "no production cell")


def evaluate(evidence,
             trace_names,
             served,
             tolerance=DEFAULT_TOLERANCE,
             timing_cells=None):
    cells = evidence.get("cells") or []
    gates = {
        "G1": judge_identity(cells, trace_names),
        "G2": judge_fidelity(cells),
        "G3": judge_timing(cells, served, tolerance, timing_cells),
        "G4": judge_oracle(cells),
    }
    passing = all(gates[g]["status"] == "pass" for g in ("G1", "G2", "G4"))
    passing &= gates["G3"]["status"] in ("pass", "not_run")
    failed = [
        g for g, r in gates.items() if r["status"] not in ("pass", "not_run")
    ]
    result = {
        "status": "pass" if passing else "fail",
        "failed": failed,
        "gates": gates,
        "trace_names": list(trace_names),
        "served_per_call_us": dict(served),
        "errors": evidence.get("errors", []),
    }
    if passing and evidence.get("file_sha256"):
        result["file_sha256"] = dict(evidence["file_sha256"])
    return result


# --------------------------------------------------------------------------
# Collecting evidence from instruments


class ProtocolError(Exception):
    """The instruments do not implement the gate protocol."""


def hash_harness_files(directory):
    """sha256 hex digest of each standard harness file present in `directory`."""
    hashes = {}
    for name in HARNESS_FILES:
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)
            hashes[name] = h.hexdigest()
    return hashes


def load_instruments(directory):
    directory = os.path.abspath(directory)
    if directory not in sys.path:
        sys.path.insert(0, directory)
    modules = {}
    for name, functions in PROTOCOL.items():
        if not os.path.isfile(os.path.join(directory, name + ".py")):
            raise ProtocolError(f"{name}.py is missing from {directory}")
        sys.modules.pop(name, None)
        module = importlib.import_module(name)
        missing = [
            f for f in functions if not callable(getattr(module, f, None))
        ]
        if missing:
            raise ProtocolError(f"{name}.py lacks {', '.join(missing)}")
        modules[name] = module
    return modules


def _attempt(errors, where, fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs), True
    except Exception as e:  # noqa: BLE001 - every failure is evidence
        errors.append(f"{where}: {type(e).__name__}: {e}")
        if os.environ.get("KERNEL_REPLAY_GATE_TRACEBACK"):
            traceback.print_exc()
        return None, False


def collect(modules):
    """Evidence for every cell: names, digests, timing, oracle and faults."""
    cells_mod, inc, bench, acc = (modules["cells"], modules["incumbent"],
                                  modules["bench"], modules["test_accuracy"])
    errors, out = [], []
    loaded, ok = _attempt(errors, "load_cells", cells_mod.load_cells)
    for cell in (loaded or []) if ok else []:
        name = getattr(cell, "name", repr(cell))
        row = {
            "name": name,
            "phase": getattr(cell, "phase", name),
            "production": bool(getattr(cell, "production", True)),
        }
        row["lowered_names"], _ = _attempt(errors, f"{name} lowered names",
                                           inc.lowered_kernel_names, cell)
        first, ok1 = _attempt(errors, f"{name} run 1", inc.incumbent, cell)
        second, ok2 = _attempt(errors, f"{name} run 2", inc.incumbent, cell)
        row["digests"] = [
            digest(o) for o, ok in ((first, ok1), (second, ok2)) if ok
        ]
        overrides, ok = _attempt(errors, f"{name} identity overrides",
                                 inc.identity_overrides, cell)
        if not ok:
            row["identity_digest"] = "error"
        elif overrides is not None:
            same, ok = _attempt(errors, f"{name} identity run", inc.incumbent,
                                cell, **overrides)
            row["identity_digest"] = digest(same) if ok else "error"
        row["per_call_us"], _ = _attempt(errors, f"{name} timing",
                                         bench.time_per_call_us, cell)
        clean, _ = _attempt(errors, f"{name} oracle", acc.check, cell, first)
        row["oracle_clean"] = clean is True and ok1
        faults = {}
        classes, _ = _attempt(errors, f"{name} fault classes",
                              acc.fault_classes, cell)
        for fault in classes or []:
            broken, ok = _attempt(errors, f"{name} inject {fault}", acc.inject,
                                  cell, fault)
            out_broken, ok = (_attempt(errors, f"{name} run {fault}",
                                       inc.incumbent, broken) if ok else
                              (None, False))
            if not ok:
                # Faults keep the metadata runnable, so a crash is a broken
                # instrument, not a catch: the oracle never judged it.
                faults[fault] = "crashed"
                continue
            accepted, ok = _attempt(errors, f"{name} check {fault}", acc.check,
                                    cell, out_broken)
            faults[fault] = ok and accepted is False
        row["faults"] = faults
        out.append(row)
    return {"cells": out, "errors": errors}


# --------------------------------------------------------------------------
# CLI


def parse_served(items):
    served = {}
    for item in items or []:
        name, sep, value = item.rpartition("=")
        if not sep or not name:
            raise ValueError(f"expected NAME=US, got {item!r}")
        served[name] = float(value)
        if served[name] <= 0 or not math.isfinite(served[name]):
            raise ValueError(f"served per-call time must be > 0: {item!r}")
    return served


def parse_timing_cells(items):
    out = {}
    for item in items or []:
        name, sep, cell = item.rpartition("=")
        if not sep or not name or not cell:
            raise ValueError(f"expected NAME=CELL, got {item!r}")
        out[name] = cell
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "evaluate"):
        p = sub.add_parser(name)
        if name == "run":
            p.add_argument("--instruments", required=True)
            p.add_argument("--evidence-out")
        else:
            p.add_argument("--evidence", required=True)
        p.add_argument("--trace-names", nargs="+", default=[])
        p.add_argument("--served-per-call-us",
                       nargs="*",
                       default=[],
                       metavar="NAME=US")
        p.add_argument("--timing-cell",
                       nargs="*",
                       default=[],
                       metavar="NAME=CELL",
                       help="override the G3 comparison cell for a trace name")
        p.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
        p.add_argument("--out", required=True)
    try:
        args = parser.parse_args(argv)
        served = parse_served(args.served_per_call_us)
        timing_cells = parse_timing_cells(args.timing_cell)
    except SystemExit as e:
        return 2 if e.code else 0
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    if args.command == "run":
        try:
            evidence = collect(load_instruments(args.instruments))
        except ProtocolError as e:
            print(f"not gateable: {e}", file=sys.stderr)
            return 3
        evidence["file_sha256"] = hash_harness_files(args.instruments)
        if args.evidence_out:
            with open(args.evidence_out, "w", encoding="utf-8") as f:
                json.dump(evidence, f, indent=1, default=str)
    else:
        with open(args.evidence, encoding="utf-8") as f:
            evidence = json.load(f)
    result = evaluate(evidence, args.trace_names, served, args.tolerance,
                      timing_cells)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, default=str)
        f.write("\n")
    print(json.dumps({"status": result["status"], "failed": result["failed"]}))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
