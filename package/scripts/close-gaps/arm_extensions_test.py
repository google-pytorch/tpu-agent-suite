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
"""arm_preflight / arm_verdict build-time extensions are picked up."""

import contextlib
import importlib
import io
import os
import sys
import tempfile
import textwrap
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import arm_preflight.extensions as pre_ext  # noqa: E402
import arm_verdict.extensions as ver_ext  # noqa: E402
from arm_preflight import cli as preflight_cli  # noqa: E402
from arm_verdict import cli as verdict_cli  # noqa: E402
from arm_verdict import lessons  # noqa: E402


class ArmExtensionsTest(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def _drop(self, package, name, body):
        d = os.path.join(self._tmp.name, package.__name__.replace(".", "_"))
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, name), "w", encoding="utf-8") as f:
            f.write(textwrap.dedent(body))
        package.__path__.append(d)
        self.addCleanup(package.__path__.remove, d)

    def test_public_build_ships_none(self):
        for ext in (pre_ext, ver_ext):
            self.assertEqual(ext.collect("COMMANDS"), ())
        self.assertEqual(ver_ext.collect("FAILURE_PATTERNS"), ())

    def test_commands_join_both_clis(self):
        body = """
            class _Hello:
                name = 'hello'
                help = 'say hello'

                def add_arguments(self, p):
                    p.add_argument('--who', default='tpu')

                def run(self, args):
                    print('hello', args.who)
                    return 0

            COMMANDS = (_Hello(),)
            """
        for ext, cli in ((pre_ext, preflight_cli), (ver_ext, verdict_cli)):
            self._drop(ext, "hello_cmd.py", body)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cli.main(["hello", "--who", "x"]), 0)
            self.assertEqual(out.getvalue().strip(), "hello x")

    def test_failure_patterns_come_first(self):
        self._drop(
            ver_ext, "toy_lessons.py", """
            from arm_verdict import lessons

            FAILURE_PATTERNS = (lessons.FailurePattern(
                'toy_pending', lessons.CAPACITY, (r'toy pending',),
                'A toy lesson.', 'Retry the toy.', False),)
            """)
        merged = importlib.reload(lessons)
        self.addCleanup(importlib.reload, lessons)
        self.assertEqual(merged.all_patterns()[0].name, "toy_pending")
        self.assertEqual(
            merged.diagnose_log("x toy pending y").pattern, "toy_pending")


if __name__ == "__main__":
    unittest.main()
