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
"""The parallel runner reports what unittest would, and fails when it does."""

import pathlib
import subprocess
import sys
import tempfile
import textwrap
import unittest

_RUNNER = pathlib.Path(__file__).resolve().parent / "run_parallel.py"


class RunParallelTest(unittest.TestCase):

    def run_on(self, files: dict[str, str]):
        with tempfile.TemporaryDirectory() as tmp:
            for name, body in files.items():
                (pathlib.Path(tmp) / name).write_text(textwrap.dedent(body))
            return subprocess.run(
                [sys.executable,
                 str(_RUNNER), "-s", tmp, "-j", "2"],
                capture_output=True,
                text=True,
                check=False)

    def test_passing_classes_sum_to_ok(self):
        done = self.run_on({
            "a_test.py":
            """
                import unittest
                class A(unittest.TestCase):
                    def test_one(self): pass
                    def test_two(self): pass
                class B(unittest.TestCase):
                    @unittest.skip("no")
                    def test_three(self): pass
                """
        })
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertIn("Ran 3 tests in", done.stdout)
        self.assertIn("OK (skipped=1)", done.stdout)

    def test_a_failure_or_a_broken_import_fails_the_run(self):
        done = self.run_on({
            "a_test.py":
            """
                import unittest
                class A(unittest.TestCase):
                    def test_bad(self): self.assertEqual(1, 2)
                """,
            "b_test.py":
            "import no_such_module_for_this_test\n",
        })
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAILED (failures=1, errors=1)", done.stdout)
        self.assertIn("AssertionError: 1 != 2", done.stdout)
        self.assertIn("no_such_module_for_this_test", done.stdout)

    def test_set_up_class_runs_once_per_class(self):
        done = self.run_on({
            "a_test.py":
            """
                import unittest
                class A(unittest.TestCase):
                    calls = 0
                    @classmethod
                    def setUpClass(cls): cls.calls += 1
                    def test_one(self): self.assertEqual(self.calls, 1)
                    def test_two(self): self.assertEqual(self.calls, 1)
                """
        })
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertIn("ok   a_test.A: 2 tests", done.stdout)

    def test_no_tests_found_fails_the_run(self):
        done = self.run_on({})
        self.assertEqual(done.returncode, 5, done.stdout)
        self.assertIn("NO TESTS RAN", done.stdout)


if __name__ == "__main__":
    unittest.main()
