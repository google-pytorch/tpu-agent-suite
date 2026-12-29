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
"""A `--max-concurrency-limit` in `base_client_args` never empties the sweep."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import pathlib
import unittest

from framework.hc import jobs_ops

_BENCH = (pathlib.Path(__file__).resolve().parents[3] / "package" / "scripts" /
          "common" / "serving_benchmark.py")


def _serving_benchmark():
    spec = importlib.util.spec_from_file_location("serving_benchmark", _BENCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _kept(client_args: list[str]) -> list[int]:
    """The loads serving_benchmark.py would run for these client args."""
    bench = _serving_benchmark()
    args = bench.parse_args(["--output-dir", "out", *client_args])
    isl, osl = args.cells[0]
    kept, _ = bench.filter_c_range(
        isl,
        osl,
        args.concurrencies,
        max_concurrency_limit=args.max_concurrency_limit)
    return kept


class BaseClientArgsTest(unittest.TestCase):

    def _args(self, base: str, concs: list[int]) -> list[str]:
        with contextlib.redirect_stderr(io.StringIO()):
            extra = jobs_ops._base_client_args(base, concs)  # pylint: disable=protected-access
        return [
            "--isl-osl", "8192:1024", "--concurrency",
            ",".join(map(str, concs)), *extra
        ]

    def test_a_limit_below_the_protocol_load_is_dropped(self) -> None:
        for base in ("--seed 42 --max-concurrency-limit 512",
                     "--max-concurrency-limit=512 --seed 42"):
            with self.subTest(base=base):
                args = self._args(base, [1024])
                self.assertEqual(_kept(args), [1024])
                self.assertIn("--seed", args)
                self.assertNotIn("512", " ".join(args))

    def test_a_limit_at_or_above_every_load_stays(self) -> None:
        args = self._args("--max-concurrency-limit 1024", [512, 1024])
        self.assertIn("--max-concurrency-limit", args)
        self.assertEqual(_kept(args), [512, 1024])
        self.assertEqual(jobs_ops._base_client_args(None, [8]), [])  # pylint: disable=protected-access

    def test_a_limit_between_two_loads_is_dropped(self) -> None:
        args = self._args("--max-concurrency-limit 768", [512, 1024])
        self.assertNotIn("--max-concurrency-limit", args)
        self.assertEqual(_kept(args), [512, 1024])

    def test_a_non_ascii_digit_limit_is_left_to_the_bench(self) -> None:
        # str.isdigit() accepts superscripts, which int() refuses.
        args = self._args("--max-concurrency-limit \u00b2", [16])
        self.assertIn("\u00b2", args)


if __name__ == "__main__":
    unittest.main()
