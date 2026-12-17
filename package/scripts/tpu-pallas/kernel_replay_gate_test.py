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
"""Tests for kernel_replay_gate.py, on a toy paged kernel in plain Python.

The toy instruments implement the gate protocol: a paged gather-sum over a
page pool stands in for the kernel, a float reference for the oracle, and
fixed per-call times for the benchmark. Variants break one gate each.
"""

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "kernel_replay_gate.py")

_spec = importlib.util.spec_from_file_location("kernel_replay_gate", SCRIPT)
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)

TOY_CELLS = '''
import copy

POOL = [float((i * 7) % 11) for i in range(64)]


class Cell:
    def __init__(self, name, phase, production, kv_lens, pages, page_size=4):
        self.name, self.phase, self.production = name, phase, production
        self.kv_lens, self.pages, self.page_size = kv_lens, pages, page_size


def load_cells():
    return [
        Cell("decode_first", "decode_first", True, [5, 3], [[1, 2], [3, 9]]),
        Cell("decode_last", "decode_last", True, [8, 7], [[4, 5], [6, 7]]),
        Cell("ragged_decode", "ragged_decode", False, [6, 4], [[1, 3], [2, 5]]),
        Cell("prefill", "prefill", True, [12], [[8, 10, 11]]),
    ]
'''

TOY_INCUMBENT = '''
import cells

BLOCK = 4
CALLS = [0]
NONDETERMINISTIC = {nondeterministic}
IDENTITY = {identity}
OVERRIDE_DRIFT = {override_drift}
OVERRIDE_ERROR = {override_error}
OVERRIDES_FN_ERROR = {overrides_fn_error}
CRASH_RUN_FAULT = {crash_run_fault!r}


def kernel(cell, block):
    del block  # the tile only changes the loop order, never the sum order
    out = []
    for r, n in enumerate(cell.kv_lens):
        total = 0.0
        for t in range(n):
            page = cell.pages[r][t // cell.page_size]
            total += cells.POOL[page * cell.page_size + t % cell.page_size]
        out.append(total)
    return out


def incumbent(cell, block=None):
    CALLS[0] += 1
    if CRASH_RUN_FAULT and getattr(cell, "fault", None) == CRASH_RUN_FAULT:
        raise RuntimeError("incumbent crashed on faulted cell")
    if block is not None and OVERRIDE_ERROR:
        raise RuntimeError("identity override crashed")
    out = kernel(cell, block or BLOCK)
    if block is not None and OVERRIDE_DRIFT:
        out[0] += 1.0
    if NONDETERMINISTIC:
        out[0] += CALLS[0] * 1e-6
    return out


def identity_overrides(cell):
    if OVERRIDES_FN_ERROR:
        raise RuntimeError("identity_overrides lookup failed")
    return {{"block": BLOCK}} if IDENTITY else None


def lowered_kernel_names(cell):
    kind = "p" if cell.phase == "prefill" else "d"
    return [f"TOY{{kind}}-p_{{cell.page_size}}-b_{{BLOCK}}"]
'''

TOY_BENCH = '''
TIMES = {{
    "decode_first": 40.0,
    "decode_last": 52.0,
    "ragged_decode": 999.0,
    "prefill": 118.0,
}}


def time_per_call_us(cell):
    return TIMES[cell.name] * {scale}
'''

TOY_ACCURACY = '''
import copy

import cells

BLIND = {blind}
CRASH_FAULT = {crash_fault!r}


def oracle(cell):
    out = []
    for r, n in enumerate(cell.kv_lens):
        pages = cell.pages[r]
        out.append(sum(cells.POOL[pages[t // cell.page_size] * cell.page_size
                                  + t % cell.page_size] for t in range(n)))
    return out


def check(cell, output):
    if BLIND:
        return True
    want = oracle(cell)
    return len(output) == len(want) and all(
        abs(a - b) <= 1e-9 for a, b in zip(output, want))


def fault_classes(cell):
    return ["page_id_plus_one", "kv_len_minus_one"]


def inject(cell, fault):
    if fault == CRASH_FAULT:
        raise RuntimeError("fault injection crashed")
    broken = copy.deepcopy(cell)
    broken.fault = fault
    if fault == "page_id_plus_one":
        broken.pages[0][0] += 1
    else:
        broken.kv_lens[0] -= 1
    return broken
'''

SERVED = {"TOYd-p_4-b_4": 45.0, "TOYp-p_4-b_4": 120.0}
NAMES = sorted(SERVED)


def write_toy(root,
              nondeterministic=False,
              identity=True,
              scale=1.0,
              blind=False,
              skip=(),
              override_drift=False,
              override_error=False,
              overrides_fn_error=False,
              crash_fault=None,
              crash_run_fault=None):
    os.makedirs(root, exist_ok=True)
    files = {
        "cells.py":
        TOY_CELLS,
        "incumbent.py":
        TOY_INCUMBENT.format(nondeterministic=nondeterministic,
                             identity=identity,
                             override_drift=override_drift,
                             override_error=override_error,
                             overrides_fn_error=overrides_fn_error,
                             crash_run_fault=crash_run_fault),
        "bench.py":
        TOY_BENCH.format(scale=scale),
        "test_accuracy.py":
        TOY_ACCURACY.format(blind=blind, crash_fault=crash_fault),
    }
    for name, text in files.items():
        if name not in skip:
            with open(os.path.join(root, name), "w", encoding="utf-8") as f:
                f.write(text)


class GateRunTest(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.toy = os.path.join(self.root, "instruments")
        self.out = os.path.join(self.root, "gate.json")

    def run_gate(self, *extra, served=SERVED, names=NAMES):
        args = [
            sys.executable, SCRIPT, "run", "--instruments", self.toy, "--out",
            self.out, "--trace-names", *names
        ]
        if served:
            args += ["--served-per-call-us"
                     ] + [f"{k}={v}" for k, v in served.items()]
        done = subprocess.run(args + list(extra),
                              capture_output=True,
                              text=True,
                              check=False)
        result = None
        if os.path.isfile(self.out):
            with open(self.out, encoding="utf-8") as f:
                result = json.load(f)
        return done, result

    def test_faithful_instruments_pass_every_gate(self):
        write_toy(self.toy)
        evidence = os.path.join(self.root, "evidence.json")
        done, result = self.run_gate("--evidence-out", evidence)
        self.assertEqual(done.returncode, 0, done.stderr + done.stdout)
        self.assertEqual(result["status"], "pass")
        gates = result["gates"]
        self.assertEqual({
            g: r["status"]
            for g, r in gates.items()
        }, {
            "G1": "pass",
            "G2": "pass",
            "G3": "pass",
            "G4": "pass"
        })
        self.assertEqual(gates["G3"]["rows"]["TOYd-p_4-b_4"]["cell"],
                         "mean(decode_first,decode_last)")
        self.assertEqual(gates["G3"]["rows"]["TOYd-p_4-b_4"]["cells"], {
            "decode_first": 40.0,
            "decode_last": 52.0
        })
        self.assertNotIn("ragged_decode",
                         gates["G3"]["rows"]["TOYd-p_4-b_4"]["cells"])
        self.assertEqual(gates["G3"]["rows"]["TOYd-p_4-b_4"]["measured_us"],
                         46.0)
        self.assertEqual(gates["G3"]["rows"]["TOYd-p_4-b_4"]["delta_pct"],
                         2.22)
        self.assertEqual(gates["G4"]["catch_rate"]["decode_last"], "2/2")
        self.assertEqual(
            sorted(result["file_sha256"]),
            ["bench.py", "cells.py", "incumbent.py", "test_accuracy.py"])
        # The saved evidence is judged the same way by `evaluate`.
        again = os.path.join(self.root, "again.json")
        done = subprocess.run([
            sys.executable, SCRIPT, "evaluate", "--evidence", evidence,
            "--out", again, "--trace-names", *NAMES, "--served-per-call-us",
            *[f"{k}={v}" for k, v in SERVED.items()]
        ],
                              capture_output=True,
                              text=True,
                              check=False)
        self.assertEqual(done.returncode, 0, done.stderr)
        with open(again, encoding="utf-8") as f:
            again_result = json.load(f)
            self.assertEqual(again_result["gates"], gates)
            self.assertEqual(again_result["file_sha256"],
                             result["file_sha256"])

    def test_passing_gate_records_file_sha256_and_failing_gate_omits_it(self):
        write_toy(self.toy)
        cells_json = os.path.join(self.toy, "capture_cells.json")
        with open(cells_json, "w", encoding="utf-8") as f:
            f.write('{"op": "toy"}\n')
        done, result = self.run_gate()
        self.assertEqual(done.returncode, 0, done.stderr + done.stdout)
        expected = {}
        for name in ("capture_cells.json", "cells.py", "incumbent.py",
                     "bench.py", "test_accuracy.py"):
            with open(os.path.join(self.toy, name), "rb") as f:
                expected[name] = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(result["file_sha256"], expected)
        # Failing gate must not emit frozen file_sha256 hashes.
        write_toy(self.toy, nondeterministic=True)
        done_fail, result_fail = self.run_gate()
        self.assertEqual(done_fail.returncode, 1)
        self.assertNotIn("file_sha256", result_fail)

    def test_timing_outside_the_tolerance_fails_g3_with_the_delta(self):
        write_toy(self.toy, scale=1.5)
        done, result = self.run_gate()
        self.assertEqual(done.returncode, 1)
        self.assertEqual(result["failed"], ["G3"])
        row = result["gates"]["G3"]["rows"]["TOYd-p_4-b_4"]
        self.assertEqual(row["status"], "fail")
        self.assertEqual(row["measured_us"], 69.0)
        self.assertGreater(row["delta_pct"], 15)

    def test_timing_cell_override_selects_explicit_cell(self):
        write_toy(self.toy)
        done, result = self.run_gate("--timing-cell",
                                     "TOYd-p_4-b_4=decode_last",
                                     served={
                                         "TOYd-p_4-b_4": 52.0,
                                         "TOYp-p_4-b_4": 120.0
                                     })
        self.assertEqual(done.returncode, 0, done.stderr + done.stdout)
        row = result["gates"]["G3"]["rows"]["TOYd-p_4-b_4"]
        self.assertEqual(row["cell"], "decode_last")
        self.assertEqual(row["measured_us"], 52.0)
        self.assertEqual(row["delta_pct"], 0.0)

    def test_without_a_served_time_g3_is_not_run_and_does_not_block(self):
        write_toy(self.toy)
        done, result = self.run_gate(served={})
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertEqual(result["gates"]["G3"]["status"], "not_run")

    def test_a_kernel_name_that_does_not_match_fails_g1(self):
        write_toy(self.toy)
        done, result = self.run_gate(names=["TOYd-p_4-b_4", "TOYp-p_4-b_8"])
        self.assertEqual(done.returncode, 1)
        g1 = result["gates"]["G1"]
        self.assertEqual(g1["status"], "fail")
        self.assertEqual(g1["missing"], ["TOYp-p_4-b_8"])
        self.assertEqual(g1["unexpected"], ["TOYp-p_4-b_4"])

    def test_nondeterminism_fails_g2(self):
        write_toy(self.toy, nondeterministic=True)
        done, result = self.run_gate()
        self.assertEqual(done.returncode, 1)
        self.assertEqual(result["gates"]["G2"]["status"], "fail")
        self.assertIn("two runs differ",
                      result["gates"]["G2"]["problems"].values())

    def test_a_missing_identity_override_is_incomplete_and_fails(self):
        write_toy(self.toy, identity=False)
        done, result = self.run_gate()
        self.assertEqual(done.returncode, 1)
        self.assertEqual(result["gates"]["G2"]["status"], "incomplete")
        self.assertIn("G2", result["failed"])

    def test_a_blind_oracle_fails_g4(self):
        write_toy(self.toy, blind=True)
        done, result = self.run_gate()
        self.assertEqual(done.returncode, 1)
        g4 = result["gates"]["G4"]
        self.assertEqual(g4["status"], "fail")
        self.assertEqual(sorted(g4["blind"]["decode_first"]),
                         ["kv_len_minus_one", "page_id_plus_one"])

    def test_instruments_without_the_protocol_are_not_gateable(self):
        write_toy(self.toy, skip=("bench.py", ))
        done, _ = self.run_gate()
        self.assertEqual(done.returncode, 3)
        self.assertIn("bench.py is missing", done.stderr)

    def test_a_malformed_served_time_is_usage(self):
        write_toy(self.toy)
        done, _ = self.run_gate(served={"TOYd-p_4-b_4": "-3"})
        self.assertEqual(done.returncode, 2)

    def test_identity_override_that_changes_output_fails_g2(self):
        write_toy(self.toy, override_drift=True)
        done, result = self.run_gate()
        self.assertEqual(done.returncode, 1)
        g2 = result["gates"]["G2"]
        self.assertEqual(g2["status"], "fail")
        self.assertIn("identity override changes the output",
                      g2["problems"].values())

    def test_identity_override_error_reports_distinct_g2_reason(self):
        write_toy(self.toy, override_error=True)
        done, result = self.run_gate()
        self.assertEqual(done.returncode, 1)
        g2 = result["gates"]["G2"]
        self.assertEqual(g2["status"], "fail")
        self.assertIn("identity override raised an error",
                      g2["problems"].values())

    def test_identity_overrides_fn_error_reports_distinct_g2_reason(self):
        write_toy(self.toy, overrides_fn_error=True)
        done, result = self.run_gate()
        self.assertEqual(done.returncode, 1)
        g2 = result["gates"]["G2"]
        self.assertEqual(g2["status"], "fail")
        self.assertIn("identity override raised an error",
                      g2["problems"].values())

    def test_crashed_fault_during_inject_is_not_a_catch(self):
        write_toy(self.toy, crash_fault="page_id_plus_one")
        done, result = self.run_gate()
        self.assertEqual(done.returncode, 1)
        g4 = result["gates"]["G4"]
        self.assertEqual(g4["status"], "fail")
        self.assertIn("page_id_plus_one", g4["blind"]["decode_first"])

    def test_crashed_fault_during_incumbent_run_is_not_a_catch(self):
        write_toy(self.toy, crash_run_fault="page_id_plus_one")
        done, result = self.run_gate()
        self.assertEqual(done.returncode, 1)
        g4 = result["gates"]["G4"]
        self.assertEqual(g4["status"], "fail")
        self.assertIn("page_id_plus_one", g4["blind"]["decode_first"])


class EvaluateTest(unittest.TestCase):
    """The judgement alone, on hand-written evidence."""

    def cell(self, **kw):
        row = {
            "name": "decode_last",
            "phase": "decode_last",
            "production": True,
            "lowered_names": ["K"],
            "digests": ["a", "a"],
            "identity_digest": "a",
            "per_call_us": 10.0,
            "oracle_clean": True,
            "faults": {
                "f": True
            },
        }
        row.update(kw)
        return row

    def test_tolerance_edges(self):
        for measured, status in ((11.5, "pass"), (8.5, "pass"), (11.6, "fail"),
                                 (8.4, "fail")):
            with self.subTest(measured=measured):
                result = gate.evaluate(
                    {"cells": [self.cell(per_call_us=measured)]}, ["K"],
                    {"K": 10.0})
                self.assertEqual(result["gates"]["G3"]["status"], status)

    def test_an_oracle_that_rejects_the_incumbent_fails_g4(self):
        result = gate.evaluate({"cells": [self.cell(oracle_clean=False)]},
                               ["K"], {})
        self.assertEqual(result["gates"]["G4"]["oracle_rejects_incumbent"],
                         ["decode_last"])
        self.assertEqual(result["status"], "fail")

    def test_a_crashed_fault_is_not_a_catch(self):
        result = gate.evaluate({"cells": [self.cell(faults={"f": "crashed"})]},
                               ["K"], {})
        self.assertEqual(result["gates"]["G4"]["blind"],
                         {"decode_last": ["f"]})

    def test_faults_only_count_on_production_cells(self):
        cells = [
            self.cell(),
            self.cell(name="edge",
                      phase="edge",
                      production=False,
                      faults={"f": False})
        ]
        result = gate.evaluate({"cells": cells}, ["K"], {})
        self.assertEqual(result["gates"]["G4"]["status"], "pass")

    def test_digest_is_bitwise(self):
        self.assertEqual(gate.digest([1.0, 2.0]), gate.digest([1.0, 2.0]))
        self.assertNotEqual(gate.digest([1.0, 2.0]),
                            gate.digest([1.0, 2.0000001]))
        self.assertNotEqual(gate.digest(b"ab"), gate.digest(b"ba"))


if __name__ == "__main__":
    unittest.main()
