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
"""Tests for rendering YAML frontmatter that strict loaders read back."""

import pathlib
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from framework import frontmatter, utils  # noqa: E402

ROUND_TRIP_VALUES = (
    "plain",
    'has "double" and \'single\' quotes',
    "mapping: lookalike",
    "trailing colon:",
    "hash # not a comment",
    "#leading hash",
    "C:\\path\\to\\x",
    "ends with backslash \\",
    "---",
    "a\n---\nb",
    "line\nbreaks\r\nand\ttabs",
    "caf\u00e9 \u2713 \U0001f680",
    "line\u2028separator and next\u0085line",
    "bom\ufeff and del\x7f and nul\0",
    "",
    " leading and trailing ",
    "true",
    "null",
    "yes",
    "1.0",
    "0o17",
    "- list lookalike",
    "{flow: map}",
    "[flow, seq]",
    "& anchor * alias ! tag | pipe > fold % directive @ at ` tick",
)


class RenderFrontmatterTest(unittest.TestCase):
    """`render_frontmatter` writes YAML that parses back to its input."""

    def test_round_trips_every_value(self):
        for value in ROUND_TRIP_VALUES:
            with self.subTest(value=value):
                block = frontmatter.render_frontmatter({
                    "name": "agent",
                    "description": value
                })
                parsed, body = frontmatter.parse_frontmatter_document(
                    block + "Body.\n")
                self.assertEqual(parsed, {
                    "name": "agent",
                    "description": value
                })
                self.assertEqual(body, "Body.\n")

    def test_identifiers_stay_plain_and_everything_else_is_quoted(self):
        self.assertEqual(frontmatter.yaml_scalar("tpu-agent"), "tpu-agent")
        self.assertEqual(frontmatter.yaml_scalar("high"), "high")
        self.assertEqual(frontmatter.yaml_scalar("mcp__srv__tool"),
                         "mcp__srv__tool")
        for value in ("true", "null", "yes", "1.0", "two words", "a: b"):
            with self.subTest(value=value):
                self.assertTrue(frontmatter.yaml_scalar(value).startswith('"'))

    def test_renders_bools_ints_and_lists(self):
        block = frontmatter.render_frontmatter({
            "name": "agent",
            "tools": ["read", "two words"],
            "subagent": True,
            "background": False,
            "count": 3,
        })
        self.assertEqual(
            block, "---\n"
            "name: agent\n"
            "tools:\n"
            "  - read\n"
            '  - "two words"\n'
            "subagent: true\n"
            "background: false\n"
            "count: 3\n"
            "---\n\n")

    def test_empty_list_reads_back_as_a_list(self):
        block = frontmatter.render_frontmatter({"tools": []})
        self.assertEqual(block, "---\ntools: []\n---\n\n")

    def test_rejects_values_it_cannot_write(self):
        with self.assertRaises(TypeError):
            frontmatter.render_frontmatter({"name": None})
        with self.assertRaises(TypeError):
            frontmatter.render_frontmatter({"nested": {"a": 1}})
        with self.assertRaises(ValueError):
            frontmatter.render_frontmatter({"bad key": "x"})

    def test_parse_rejects_the_old_unquoted_description(self):
        """What the Claude Code translator used to write does not load."""
        with self.assertRaises(utils.TpuAgentSuiteError):
            frontmatter.parse_frontmatter_document(
                "---\nname: a\ndescription: Owns sharding: mesh and layout\n"
                "---\n")


if __name__ == "__main__":
    unittest.main()
