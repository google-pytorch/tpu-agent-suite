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
"""The registry, `mapping_block`, and the capability model."""

from __future__ import annotations

import dataclasses
import pathlib
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from framework import harnesses, utils  # noqa: E402
from framework.harnesses import base  # noqa: E402
from framework.hooks import dispatch  # noqa: E402


class RegistryTest(unittest.TestCase):

    def test_unknown_harness(self):
        self.assertIsNone(harnesses.get("no-such-harness"))
        with self.assertRaises(utils.TpuAgentSuiteError):
            harnesses.require("no-such-harness")
        with self.assertRaises(utils.TpuAgentSuiteError):
            dispatch.translate_canonical_output({}, "no-such-harness",
                                                "PreToolUse", "hk")

    def test_registry_matches_the_mapping_tables(self):
        """A name in the tables or the registry alone is a half-added harness.

        The registry alone decides what is supported. Each table on its own: a
        block missing from one makes every lookup in it empty.
        """
        for loader in (utils.get_tool_mappings, utils.get_event_mappings):
            table_names: set[str] = set()
            for entry in loader().values():
                table_names.update(entry.get("harnesses", {}))
            self.assertEqual(table_names, set(harnesses.HARNESSES),
                             loader.__name__)
        self.assertEqual(harnesses.supported_harnesses(), harnesses.names())


class MappingBlockTest(unittest.TestCase):
    """`mapping_block` reads the harness's own block only."""

    def test_a_harness_reads_only_its_own_block(self):

        class Lone(base.Harness):
            name = "lone"
            display_name = "Lone"
            config_dir = ".lone"

        self.assertEqual(Lone().mapping_block({"lone": {"x": 1}}), {"x": 1})
        self.assertEqual(Lone().mapping_block({"antigravity": {"x": 1}}), {})
        # An unregistered name behaves the same through the module function.
        blocks = {"other": {"tools": ["o"]}, "antigravity": {"tools": ["a"]}}
        self.assertEqual(harnesses.harness_mapping(blocks, "other"),
                         {"tools": ["o"]})
        self.assertEqual(harnesses.harness_mapping(blocks, "unknown"), {})


class CapabilitiesTest(unittest.TestCase):
    """Shape of the capability model."""

    def test_every_capability_must_be_declared(self):
        """Every field must be set explicitly.

        Otherwise a forgotten field would look the same as a capability the
        harness doesn't have.
        """
        for model in (base.Capabilities, base.RunModes):
            for field in dataclasses.fields(model):
                with self.subTest(model=model.__name__, field=field.name):
                    self.assertIs(field.default, dataclasses.MISSING)
                    self.assertIs(field.default_factory, dataclasses.MISSING)


if __name__ == "__main__":
    unittest.main()
