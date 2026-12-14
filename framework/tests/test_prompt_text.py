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
"""Tests for the prompt document format in `framework/prompt_text.py`."""

from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import textwrap
import unittest

from framework import prompt_text


def doc(text: str) -> prompt_text.Document:
    """Parse a dedented document."""
    return prompt_text.parse(textwrap.dedent(text).lstrip("\n"), "test.md")


class ParseTest(unittest.TestCase):

    def test_labels(self):
        document = doc("""
            <!-- always -->
            ## Heading
            <!-- requires: shell, codex | note: Codex needs it. -->
            - Codex line.
            <!-- requires: delegates, antigravity
                 note: the call returns a handle,
                 and the result arrives later. -->
            - Wait idle.
            """)
        self.assertEqual(
            [(b.tags, b.note, b.text, b.line) for b in document.blocks], [
                (frozenset(), "", "## Heading\n", 1),
                (frozenset({"shell", "codex"
                            }), "Codex needs it.", "- Codex line.\n", 3),
                (frozenset({"delegates", "antigravity"}),
                 "the call returns a handle, and the result arrives later.",
                 "- Wait idle.\n", 5),
            ])

    def test_errors(self):
        cases = {
            "Stray.\n<!-- always -->\n": "1: text before the first label",
            "<!-- if: shell -->\n": "1: a label is `<!-- always -->`",
            "<!-- always -->\nSome <!-- aside --> text.\n":
            "2: HTML comment that is not a label",
            "<!-- always -->\n<!-- requires: shell\n":
            "2: label is never closed",
            "<!-- always --> trailing\n": "1: text after a label",
            "<!-- requires: -->\n": "1: `requires:` names no tags",
            "<!-- always | note: -->\n": "1: after `|` a label takes `note:",
            "<!-- requires: Shell, !compute -->\n":
            "1: not a tag: 'Shell', '!compute'",
            "<!-- requires: shell, shell -->\n": "1: tag named twice",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(prompt_text.PromptTextError,
                                            "test.md:" + message):
                    prompt_text.parse(text, "test.md")

    def test_reports_every_problem(self):
        with self.assertRaises(prompt_text.PromptTextError) as ctx:
            prompt_text.parse(
                "Stray.\n<!-- requires: Shell -->\n<!-- if: x -->\n",
                "test.md")
        for line in ("test.md:1:", "test.md:2:", "test.md:3:"):
            self.assertIn(line, str(ctx.exception))


class SelectTest(unittest.TestCase):

    def test_every_tag_must_match_and_order_is_kept(self):
        document = doc("""
            <!-- always -->
            A
            <!-- requires: shell -->
            B
            <!-- requires: shell, codex -->
            C
            <!-- requires: compute -->
            D
            """)
        cases = {
            (): ["A"],
            ("codex", ): ["A"],
            ("compute", "shell"): ["A", "B", "D"],
            ("shell", "codex", "other"): ["A", "B", "C"],
        }
        for tags, expected in cases.items():
            with self.subTest(tags=tags):
                self.assertEqual([
                    b.text.strip() for b in prompt_text.select(document, tags)
                ], expected)


class SubstituteTest(unittest.TestCase):

    def test_single_pass(self):
        values = {"example": '{"a": "{{runtime}}"}', "runtime": "rt"}
        self.assertEqual(
            prompt_text.substitute("{{runtime}}: {{example}}", values),
            'rt: {"a": "{{runtime}}"}')

    def test_errors(self):
        cases = {
            "{{runtime}}": "no value for `{{runtime}}`",
            "{{agent:tpu-x}}": "`{{agent:tpu-x}}` is not a value",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(prompt_text.PromptTextError,
                                            message):
                    prompt_text.substitute(text, {})


class ComposeTest(unittest.TestCase):

    DOCUMENT = doc("""
        <!-- always -->
        ## Contract

        <!-- requires: accepts -->
        - Require the run_id.
        <!-- always -->
        - Keep outputs under {{artifacts}}.

        <!-- requires: compute -->
        Run {{compute_cmd}}.
        """)

    def test_blocks_join_exactly_as_written(self):
        values = {"artifacts": "artifacts/"}
        self.assertEqual(
            prompt_text.compose(self.DOCUMENT, ["accepts"], values),
            "## Contract\n\n- Require the run_id.\n"
            "- Keep outputs under artifacts/.\n\n")
        self.assertEqual(
            prompt_text.compose(self.DOCUMENT, [], values),
            "## Contract\n\n- Keep outputs under artifacts/.\n\n")

    def test_missing_value_names_the_block(self):
        with self.assertRaisesRegex(prompt_text.PromptTextError,
                                    "test.md:9: no value for"):
            prompt_text.compose(self.DOCUMENT, ["compute"],
                                {"artifacts": "a/"})


class CheckTest(unittest.TestCase):

    TAGS = {"shell", "codex", "antigravity"}
    HARNESSES = [{"codex", "antigravity"}]

    def test_passes(self):
        document = doc("""
            <!-- requires: shell, codex -->
            Run `{{runtime}}`.
            """)
        prompt_text.check(document,
                          self.TAGS, {"runtime"},
                          exclusive=self.HARNESSES)

    def test_errors(self):
        cases = {
            "<!-- requires: bogus -->\n":
            "unknown tag bogus",
            "<!-- requires: codex, antigravity -->\n":
            "no unit is antigravity and codex at once",
            "<!-- always -->\n{{nope}}\n":
            r"unknown value `\{\{nope\}\}`",
            "<!-- always -->\n{{script:a.py}}\n":
            r"`\{\{script:a.py\}\}` is not a value",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(prompt_text.PromptTextError,
                                            "test.md:1: " + message):
                    prompt_text.check(prompt_text.parse(text, "test.md"),
                                      self.TAGS,
                                      set(),
                                      exclusive=self.HARNESSES)


class PromptDocumentTest(unittest.TestCase):

    def test_composes_and_checks_its_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "notes.md"
            path.write_text(
                "<!-- always -->\nHi {{name}}.\n"
                "<!-- requires: extra -->\nMore.\n",
                encoding="utf-8")
            document = prompt_text.PromptDocument(path, frozenset({"extra"}),
                                                  frozenset({"name"}))
            self.assertEqual(document.name, "notes.md")
            self.assertEqual(document.compose(["extra"], {"name": "Ada"}),
                             "Hi Ada.\nMore.\n")
            document.check()
            with self.assertRaisesRegex(prompt_text.PromptTextError,
                                        "not declared.*: other, stray"):
                document.compose(["other"], {"name": "Ada", "stray": "x"})
            with self.assertRaisesRegex(prompt_text.PromptTextError,
                                        "unknown tag extra"):
                dataclasses.replace(document, tags=frozenset()).check()
            with self.assertRaisesRegex(prompt_text.PromptTextError,
                                        "rule broke"):
                dataclasses.replace(
                    document, rules=(lambda d: ["rule broke"], )).check()


if __name__ == "__main__":
    unittest.main()
