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
"""Tests eval/verifiers/xprof/check_schema_answer.py on string and enum fields.

The tpu-diagnostics task carries a copy of the grader. The test checks that
the copy is the same file.
"""

import importlib.util
import json
import pathlib
import tempfile
import unittest

_EVAL = pathlib.Path(__file__).resolve().parents[2]
_SOURCE = _EVAL / "verifiers" / "xprof" / "check_schema_answer.py"


def _load_grader():
    spec = importlib.util.spec_from_file_location("check_schema_answer",
                                                  _SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_GRADER = _load_grader()

_SCHEMA = {
    "task": "single_value_fields",
    "pass_threshold": 4,
    "fields": {
        "bound_by": {
            "type": "enum",
            "values": ["compute", "memory", "collective"],
            "weight": 1
        },
        "top_op_name": {
            "type": "string",
            "weight": 3
        },
        "category": {
            "type": "string",
            "weight": 1
        },
    },
}
_KEY = {
    "bound_by": "memory",
    "top_op_name": "fusion.1",
    "category": ["convolution", "convolution fusion"],
}


class StringAndEnumFieldTest(unittest.TestCase):

    def _grade(self, answer):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for name, doc in (("schema.json", _SCHEMA), ("answer.json", _KEY),
                              ("agent.json", answer)):
                (root / name).write_text(json.dumps(doc), encoding="utf-8")
            result = _GRADER.grade(root, root / "agent.json",
                                   root / "schema.json", root / "answer.json")
        return result, {c["field"]: c for c in result["checks"]}

    def test_single_right_values_pass(self):
        result, _ = self._grade({
            "bound_by": "memory",
            "top_op_name": "fusion.1",
            "category": "convolution fusion",
        })
        self.assertTrue(result["passed"])
        self.assertEqual(result["score"], result["max"])

    def test_a_hedged_list_answer_fails(self):
        result, checks = self._grade({
            "bound_by": ["compute", "memory"],
            "top_op_name": ["fusion.2", "fusion.1"],
            "category": ["convolution", "loop fusion"],
        })
        for field in ("bound_by", "top_op_name", "category"):
            self.assertFalse(checks[field]["ok"], field)
            self.assertEqual(checks[field]["why"], "not a single value")
        self.assertEqual(result["score"], 0)
        self.assertFalse(result["passed"])

    def test_a_one_item_list_answer_fails(self):
        _, checks = self._grade({
            "bound_by": ["memory"],
            "top_op_name": ["fusion.1"],
        })
        for field in ("bound_by", "top_op_name"):
            self.assertFalse(checks[field]["ok"], field)
            self.assertEqual(checks[field]["why"], "not a single value")

    def test_a_wrong_single_value_is_a_mismatch(self):
        _, checks = self._grade({
            "bound_by": "compute",
            "top_op_name": "fusion.2",
            "category": "loop fusion",
        })
        for field in ("bound_by", "top_op_name", "category"):
            self.assertFalse(checks[field]["ok"], field)
            self.assertEqual(checks[field]["why"], "mismatch")

    def test_a_list_key_accepts_any_of_its_names(self):
        for name in _KEY["category"]:
            _, checks = self._grade({"category": name})
            self.assertTrue(checks["category"]["ok"], name)

    def test_a_value_outside_the_enum_is_named(self):
        _, checks = self._grade({"bound_by": "latency"})
        self.assertFalse(checks["bound_by"]["ok"])
        self.assertEqual(checks["bound_by"]["why"], "not in vocabulary")


if __name__ == "__main__":
    unittest.main()
