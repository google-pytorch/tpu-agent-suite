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
"""Run the knowledge-base tests one class per process.

`unittest discover` runs them one after another on one core, and the
real-package blackout tests take seconds each. A class is the unit, so
`setUpClass` still runs once per class; a module that fails to import is
reported as unittest reports it. Standard library only: CI installs no
test runner.

    python3 run_parallel.py [-j N] [-s DIR] [-p PATTERN] [-v]

Prints each class's result as it finishes, then unittest's own summary
(`Ran N tests in Xs`, `OK` or `FAILED`), and exits non-zero on a failure.
Like `unittest discover`, it prints `NO TESTS RAN` and exits 5 when nothing
ran, so a mistyped pattern or a moved directory cannot pass.
"""

import argparse
import concurrent.futures
import io
import multiprocessing
import os
import pathlib
import sys
import time
import unittest

HERE = pathlib.Path(__file__).resolve().parent


def _cases(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _cases(item)
        else:
            yield item


def units(start: pathlib.Path, pattern: str) -> list[list[unittest.TestCase]]:
    """The discovered tests, grouped by class, in discovery order."""
    groups: dict[str, list[unittest.TestCase]] = {}
    for case in _cases(
            unittest.defaultTestLoader.discover(str(start), pattern=pattern)):
        key = f"{type(case).__module__}.{type(case).__qualname__}"
        groups.setdefault(key, []).append(case)
    return list(groups.values())


def _run(index: int, verbosity: int) -> tuple:
    """Runs unit `index` of the units forked from the parent."""
    stream = io.StringIO()
    start = time.perf_counter()
    result = unittest.TextTestRunner(stream=stream, verbosity=verbosity).run(
        unittest.TestSuite(_UNITS[index]))
    return (result.testsRun, len(result.failures), len(result.errors),
            len(result.skipped), result.wasSuccessful(), stream.getvalue(),
            time.perf_counter() - start)


_UNITS: list[list[unittest.TestCase]] = []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-j",
                        "--jobs",
                        type=int,
                        default=os.cpu_count() or 1,
                        help="worker processes (default: CPU count)")
    parser.add_argument("-s",
                        "--start",
                        type=pathlib.Path,
                        default=HERE,
                        help="directory to discover in (default: this one)")
    parser.add_argument("-p", "--pattern", default="*_test.py")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    _UNITS[:] = units(args.start, args.pattern)
    verbosity = 2 if args.verbose else 1
    start = time.perf_counter()
    ran = failures = errors = skipped = 0
    ok = True
    # fork: the workers inherit the discovered tests and sys.path, so
    # nothing is imported or discovered twice.
    context = multiprocessing.get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs,
                                                mp_context=context) as pool:
        futures = {
            pool.submit(_run, i, verbosity): i
            for i in range(len(_UNITS))
        }
        for future in concurrent.futures.as_completed(futures):
            first = _UNITS[futures[future]][0]
            name = f"{type(first).__module__}.{type(first).__qualname__}"
            n, f, e, s, passed, output, took = future.result()
            ran, failures, errors, skipped = (ran + n, failures + f,
                                              errors + e, skipped + s)
            ok = ok and passed
            print(
                f"{'ok  ' if passed else 'FAIL'} {name}: {n} tests, "
                f"{took:.1f}s",
                flush=True)
            if args.verbose or not passed:
                sys.stdout.write(output)
    took = time.perf_counter() - start
    print("-" * 70)
    print(f"Ran {ran} tests in {took:.3f}s\n")
    extra = [
        f"{label}={count}"
        for label, count in (("failures", failures), ("errors", errors),
                             ("skipped", skipped)) if count
    ]
    if ok and ran == 0 and skipped == 0:
        print("NO TESTS RAN")
        return 5
    status = "OK" if ok else "FAILED"
    print(f"{status} ({', '.join(extra)})" if extra else status)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
