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
"""Checks every adaptor must pass; each `test_<harness>.py` subclasses this."""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import tomllib
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from framework import frontmatter, harnesses, trajectory, utils  # noqa: E402
from framework.builder import translators  # noqa: E402
from framework.harnesses import base  # noqa: E402
from framework.hooks import dispatch  # noqa: E402
from framework.tests.builder import helpers  # noqa: E402


class HarnessConformance(unittest.TestCase):
    """Shared checks. Skipped when collected as the base class itself."""

    harness: harnesses.Harness

    @classmethod
    def setUpClass(cls) -> None:
        if cls is HarnessConformance:
            raise unittest.SkipTest("abstract conformance suite")
        super().setUpClass()

    def _reply(self, result: dict, event: str, hook: str = "guard") -> dict:
        """`result` translated into this harness's reply, as dispatch does."""
        return dispatch.translate_canonical_output(result, self.harness.name,
                                                   event, hook)

    def _hook_reply(self, event: str, decision: str) -> harnesses.HookReply:
        return harnesses.HookReply(event=event,
                                   hook_name="hk",
                                   decision=decision,
                                   reason="why",
                                   followup_message=None,
                                   message="banner",
                                   context="ctx",
                                   updated_args={"a": 1})

    def test_has_a_build(self):
        """The adaptor's build implements the interface and writes files."""
        harness_build = self.harness.build
        self.assertIsInstance(harness_build, base.HarnessBuild)
        self.assertIs(harness_build.harness, self.harness)
        self.assertIs(self.harness.build, harness_build, "build is cached")
        self.assertIsNot(
            type(harness_build).translate, base.HarnessBuild.translate,
            "a harness build must write its own files")

    def test_has_an_install_spec(self):
        """The adaptor's install spec names a version command and copies."""
        harness_install = self.harness.install
        self.assertIsInstance(harness_install, base.HarnessInstall)
        self.assertIs(harness_install.harness, self.harness)
        self.assertIs(self.harness.install, harness_install,
                      "install is cached")
        limits = base.HarnessLimits(max_delegation_depth=1,
                                    max_concurrent_delegates=2,
                                    shell_timeout_ms=3)
        spec = harness_install.spec(["entry"], "pkg", limits)
        self.assertTrue(spec["version_command"])
        for key in ("copies", "hook_copies", "json_merges", "toml_sets"):
            self.assertIsInstance(spec[key], list, key)

    def test_transcripts_decide_export_support(self):
        """Export is declared exactly when the adaptor has transcripts."""
        harness_transcripts = self.harness.transcripts
        if harness_transcripts is not None:
            self.assertIsInstance(harness_transcripts, base.HarnessTranscripts)
            self.assertIs(harness_transcripts.harness, self.harness)
            self.assertIs(self.harness.transcripts, harness_transcripts,
                          "transcripts is cached")
        self.assertEqual(self.harness.capabilities.trajectory_export,
                         harness_transcripts is not None)
        self.assertEqual(trajectory.supported(self.harness.name),
                         harness_transcripts is not None)

    def test_declares_session_process_names(self):
        """Every adaptor declares at least one session process name."""
        self.assertTrue(self.harness.capabilities.session_process_names)

    def test_renders_a_reply_for_every_canonical_event(self):
        """Every canonical event renders to a dict for every verdict.

        The unknown-event path is made to fail for the duration, so a
        canonical event that `render_reply` does not dispatch -- which would
        otherwise land there and still return a dict -- fails here, as does
        a `reply_*` left on the base.
        """

        def not_canonical(reply: harnesses.HookReply) -> dict:
            self.fail(f"{reply.event} fell through to reply_unknown_event")

        with mock.patch.object(self.harness, "reply_unknown_event",
                               not_canonical):
            for event in utils.SUPPORTED_HOOK_EVENTS:
                for decision in ("allow", "deny", "retry"):
                    with self.subTest(event=event, decision=decision), \
                            contextlib.redirect_stderr(io.StringIO()):
                        self.assertIsInstance(
                            self.harness.render_reply(
                                self._hook_reply(event, decision)), dict)

    def test_renders_a_reply_for_an_unknown_event(self):
        """An event outside the canonical set takes the unknown-event path."""
        for decision in ("allow", "deny", "retry"):
            with self.subTest(decision=decision), \
                    contextlib.redirect_stderr(io.StringIO()), \
                    mock.patch.object(self.harness, "reply_unknown_event",
                                      wraps=self.harness.reply_unknown_event
                                      ) as unknown:
                self.assertIsInstance(
                    self.harness.render_reply(
                        self._hook_reply("NoSuchEvent", decision)), dict)
                unknown.assert_called_once()

    def test_canonical_event_resolves_canonical_and_native_names(self):
        """Canonical events resolve to themselves; native ones to a mapping.

        Every native event resolves to one of the canonical events mapped onto
        it.
        """
        mappings = utils.get_event_mappings()
        by_native: dict[str, set[str]] = {}
        for canonical, entry in mappings.items():
            block = self.harness.mapping_block(entry.get("harnesses", {}))
            native = block.get("event_name")
            if native:
                by_native.setdefault(native, set()).add(canonical)

        for canonical in utils.SUPPORTED_HOOK_EVENTS:
            with self.subTest(canonical=canonical):
                self.assertEqual(self.harness.canonical_event(canonical, {}),
                                 canonical)
        for native, candidates in by_native.items():
            with self.subTest(native=native):
                self.assertIn(self.harness.canonical_event(native, {}),
                              candidates)
        self.assertEqual(self.harness.canonical_event("NoSuchEvent", {}),
                         "NoSuchEvent")

    def test_emitted_descriptions_round_trip_through_a_strict_parser(self):
        """Agent and skill headers read back exactly, whatever the text.

        A description holding `": "` or `"` once produced frontmatter that a
        strict YAML loader rejected, and the harness then dropped the agent
        without an error. Every header this adaptor writes is parsed the way
        a harness parses it and must return the declared name and description.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pkg_dir = helpers.create_valid_package(root)
            for doc, description in (
                (pkg_dir / "agents" / "worker.md", ADVERSARIAL_DESCRIPTION),
                (pkg_dir / "skills" / "entry" / "SKILL.md",
                 "Skill " + ADVERSARIAL_DESCRIPTION),
            ):
                text = doc.read_text(encoding="utf-8")
                old = next(line for line in text.splitlines()
                           if line.startswith("description:"))
                doc.write_text(text.replace(
                    old, "description: " +
                    json.dumps(description, ensure_ascii=False), 1),
                               encoding="utf-8")

            output = root / "out"
            with contextlib.redirect_stderr(io.StringIO()):
                translators.translate(pkg_dir, self.harness.name, output)

            expected = {
                ("agents", "worker"): ADVERSARIAL_DESCRIPTION,
                ("skills", "entry"): "Skill " + ADVERSARIAL_DESCRIPTION,
            }
            seen: set[tuple[str, str]] = set()
            for path in sorted(output.rglob("*")):
                if path.parent.name == "agents" and path.suffix in (".md",
                                                                    ".toml"):
                    key = ("agents", path.stem)
                elif path.name == "SKILL.md":
                    key = ("skills", path.parent.name)
                else:
                    continue
                if key not in expected:
                    continue
                text = path.read_text(encoding="utf-8")
                if path.suffix == ".toml":
                    fields = tomllib.loads(text)
                else:
                    fields, _ = frontmatter.parse_frontmatter_document(
                        text, str(path))
                with self.subTest(path=str(path.relative_to(output))):
                    self.assertEqual(fields["name"], key[1])
                    self.assertEqual(fields["description"], expected[key])
                seen.add(key)
            self.assertEqual(seen, set(expected))


# Everything a hand-written YAML or TOML f-string gets wrong: quotes of both
# kinds, `": "` (a mapping), ` #` (a comment), backslashes, a `---` line, a
# tab, a newline, non-ASCII and astral characters, and a trailing backslash.
ADVERSARIAL_DESCRIPTION = (
    'Answers "what should this start from": it\'s # not a comment, '
    'C:\\path\\x, a --- rule,\ta tab,\na newline, '
    'caf\u00e9 \u2713 \U0001f680, ends \\')
