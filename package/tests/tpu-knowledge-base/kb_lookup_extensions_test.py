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
"""Build-time extensions to kb_lookup.py: none here, and then nothing changes.

A private build drops modules into kb_lookup_extensions/; the public package
ships only its loader, and a lookup answers exactly as it did without it.
"""

import contextlib
import importlib.util
import io
import json
import os
import pathlib
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

_SCRIPTS = (pathlib.Path(__file__).resolve().parents[2] / "scripts" /
            "tpu-knowledge-base")
_spec = importlib.util.spec_from_file_location("kb_lookup",
                                               _SCRIPTS / "kb_lookup.py")
lookup = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lookup)
sys.path.insert(0, str(_SCRIPTS))
import kb_lookup_extensions  # noqa: E402  pylint: disable=g-import-not-at-top

ANSWER = {
    "status": "cached",
    "summary": "1 source(s) for vpu.",
    "sources": [],
    "references": [],
    "matched": ["vpu"],
    "suggestions": {},
    "unmatched": [],
}


class ExtensionsTest(unittest.TestCase):

    def run_main(self, argv):
        out = io.StringIO()
        with mock.patch.object(lookup, "route",
                               return_value=dict(ANSWER)) as route, \
                mock.patch.object(lookup.catalog, "rows", return_value=[]), \
                contextlib.redirect_stdout(out):
            code = lookup.main(argv)
        return code, json.loads(out.getvalue()), route

    def test_public_build_ships_no_extensions(self):
        self.assertEqual(kb_lookup_extensions.collect("COMMANDS"), ())
        self.assertEqual(kb_lookup_extensions.collect("KEY_HINTS"), ())
        self.assertEqual(
            sorted(p.name
                   for p in (_SCRIPTS / "kb_lookup_extensions").iterdir()
                   if p.suffix == ".py"), ["__init__.py"])

    def test_without_extensions_every_argument_is_a_key(self):
        # Unchanged: the keys reach route() as given and its answer is
        # printed as it is, whatever they spell, a subcommand's name too.
        for argv in (["vpu"], ["hc-results", "some/model"], ["prior runs"]):
            with self.subTest(argv=argv):
                code, out, route = self.run_main(argv)
                self.assertEqual(code, 0)
                self.assertEqual(out, ANSWER)
                self.assertEqual(route.call_args.args[1], argv)

    def test_a_dropped_module_adds_a_command_and_a_key_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "toy.py"), "w", encoding="utf-8") as f:
                f.write(
                    textwrap.dedent("""
                    import json

                    class _Toy:
                        name = "toy"

                        @staticmethod
                        def main(argv):
                            print(json.dumps({"toy": argv}))
                            return 3

                    def _hint(keys):
                        if keys == ["only-toy"]:
                            return [], {"status": "hint"}, {}
                        rest = [k for k in keys if k != "toy-key"]
                        return rest, None, ({"hint": "toy"}
                                            if rest != keys else {})

                    def _hint2(keys):
                        rest = [k for k in keys if k != "toy-key-2"]
                        return rest, None, ({"hint2": "toy"}
                                            if rest != keys else {})

                    COMMANDS = (_Toy(),)
                    KEY_HINTS = (_hint, _hint2)
                    """))
            # Private and test modules beside it are never imported.
            for skipped in ("_private.py", "toy_test.py"):
                with open(os.path.join(tmp, skipped), "w",
                          encoding="utf-8") as f:
                    f.write("raise ImportError('must not be imported')\n")
            kb_lookup_extensions.__path__.append(tmp)
            self.addCleanup(kb_lookup_extensions.__path__.remove, tmp)
            self.addCleanup(sys.modules.pop, "kb_lookup_extensions.toy", None)
            code, out, route = self.run_main(["toy", "a", "--b"])
            self.assertEqual((code, out), (3, {"toy": ["a", "--b"]}))
            route.assert_not_called()
            code, out, route = self.run_main(["only-toy"])
            self.assertEqual(out, {"status": "hint"})
            route.assert_not_called()
            code, out, route = self.run_main(["toy-key", "vpu"])
            self.assertEqual(route.call_args.args[1], ["vpu"])
            self.assertEqual(out, dict(ANSWER, hint="toy"))
            # Each hint's fields are merged with the others', not replaced.
            code, out, route = self.run_main(["toy-key", "toy-key-2", "vpu"])
            self.assertEqual(route.call_args.args[1], ["vpu"])
            self.assertEqual(out, dict(ANSWER, hint="toy", hint2="toy"))


if __name__ == "__main__":
    unittest.main()
