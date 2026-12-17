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
"""Unit tests for shared utils module."""

import json
import pathlib
import shutil
import tempfile
import unittest
from unittest import mock

from framework import harnesses, jsonio, utils

Path = pathlib.Path


class TempDirTestCase(unittest.TestCase):
    """Base that gives each test a scratch directory, removed afterwards."""

    def setUp(self):
        super().setUp()
        self.temp_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.temp_dir, ignore_errors=True)


class TestUtils(unittest.TestCase):
    """Unit tests for utils functions and config managers."""

    def test_semver_parsing_and_ranges(self):
        v1 = utils.SemVer.parse("1.2.3")
        v2 = utils.SemVer.parse("1.2.4")
        v3 = utils.SemVer.parse("2.0.0")
        self.assertTrue(v1 < v2 < v3)
        self.assertTrue(utils.version_satisfies(v1, ">=1.0.0,<2.0.0"))
        self.assertTrue(utils.version_satisfies(v1, "==1.2.3"))
        self.assertFalse(utils.version_satisfies(v1, ">1.2.3"))
        self.assertTrue(utils.version_satisfies(v2, ">=1.2.0"))

    def test_schema_validator(self):
        props = dict(name=dict(type="string",
                               maxLength=8,
                               pattern=r"^[A-Z][a-z]+$"),
                     age=dict(type="integer"),
                     score=dict(type="number", minimum=0.0),
                     tags=dict(type="array",
                               minItems=1,
                               items=dict(type="string")),
                     nick=dict(type=["string", "null"]))
        schema = dict(type="object",
                      required=["name", "age"],
                      properties=props,
                      additionalProperties=False)
        ok = dict(name="Alice", age=30)
        self.assertEqual(utils.validate_instance(dict(ok, nick=None), schema),
                         [])
        for instance, expected in (
            (dict(ok, nick=1), "$/nick: expected string or null, got int"),
            (dict(name="Alice"), "$/age: required property is missing"),
            (dict(ok, age=True), "$/age: expected integer, got bool"),
            (dict(ok, name="alice1"), "$/name: string does not match"),
            (dict(ok, name="Alexander"), "$/name: string exceeds maxLength 8"),
            (dict(ok, tags=[]), "$/tags: array is too short"),
            (dict(ok, score=float("nan")), "$/score: number must be finite"),
            (dict(ok, score=float("inf")), "$/score: number must be finite"),
        ):
            with self.subTest(instance=instance):
                errors = utils.validate_instance(instance, schema)
                self.assertTrue(any(e.startswith(expected) for e in errors))
        # additionalProperties: False wins over the flag; omitted means strict;
        # True needs the flag; a schema value validates the extra values.
        extra = "$/x: additional property is not allowed"
        integer = dict(type="integer")
        for additional, allow, value, expected in (
            (False, True, 1, [extra]),
            (None, False, 1, [extra]),
            (True, False, 1, [extra]),
            (True, True, 1, []),
            (integer, False, 1, []),
            (integer, False, "s", ["$/x: expected integer, got str"]),
        ):
            sub = dict(type="object",
                       properties=dict(name=dict(type="string")))
            if additional is not None:
                sub["additionalProperties"] = additional
            with self.subTest(additional=additional, allow=allow):
                self.assertEqual(
                    utils.validate_instance(dict(x=value),
                                            sub,
                                            allow_additional_properties=allow),
                    expected)

    def test_every_repo_schema_is_valid(self):
        """Checks every schema file, whether or not package.release.json lists it."""
        repo_root = Path(__file__).resolve().parents[2]
        not_schemas = {"event-mappings.json", "tool-mappings.json"}  # data
        paths = [
            p for d in ("package/schemas", "framework/schemas")
            for p in (repo_root / d).glob("*.json")
            if p.name not in not_schemas
        ]
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(schema=path.name):
                self.assertEqual(
                    utils.validate_schema_definition(jsonio.load_json(path)),
                    [])

    def test_event_mappings_cover_every_event_and_harness(self):
        """Every supported event maps, on every harness, to a named event.

        Each has a session_id source (else its run namespace cannot resolve).
        SubagentStart is the exception: only Codex has it.
        """
        events = utils.get_event_mappings()
        required = {
            "SubagentStop": ("subagent", "output"),
            "SessionStart": ("cwd", "source")
        }
        only_on = {"SubagentStart": {"codex"}}
        for event in utils.get_supported_hook_events():
            self.assertEqual(events[event]["canonical_name"], event)
            for h in harnesses.HARNESSES:
                with self.subTest(event=event, harness=h):
                    if h not in only_on.get(event, {h}):
                        self.assertNotIn(h, events[event]["harnesses"])
                        continue
                    block = events[event]["harnesses"][h]
                    self.assertTrue(block["event_name"])
                    fields = block.get("fields", {})
                    for name in ("session_id", *required.get(event, ())):
                        self.assertIsInstance(fields.get(name), list)
                        self.assertTrue(fields[name])

    def test_json_config_manager(self):
        doc = {"a": {"b": 1}}
        records = []
        utils.JsonConfigManager.merge(doc, {
            "a": {
                "c": 2
            },
            "d": 3
        }, [], records)
        self.assertEqual(doc, {"a": {"b": 1, "c": 2}, "d": 3})
        self.assertEqual(len(records), 2)


class TestMarkdownBlockManager(TempDirTestCase):
    """Unit tests for marker-delimited managed blocks in markdown files."""

    MARKER = "tpu-agent-suite:pkg:kb"

    def setUp(self):
        super().setUp()
        self.path = self.temp_dir / "CLAUDE.md"

    def test_malformed_markers_rejected(self):
        self.path.write_text(f"<!-- {self.MARKER}:begin -->\nno end marker\n",
                             encoding="utf-8")
        with self.assertRaises(utils.TpuAgentSuiteError):
            utils.MarkdownBlockManager.locate(
                self.path.read_text(encoding="utf-8"), self.MARKER)


class TestHookEventSources(unittest.TestCase):
    """The runtime and the schema must name the same lifecycle events."""

    def test_lookup_survives_a_missing_schema(self):
        """The fallback constant names the events the manifest schema declares.

        An installed package has no manifest schema beside its runtime, so
        the fallback is all it has.
        """
        self.assertEqual(utils.get_supported_hook_events(),
                         list(utils.SUPPORTED_HOOK_EVENTS))
        with mock.patch.object(
                utils,
                "get_package_manifest_schema",
                side_effect=utils.TpuAgentSuiteError("missing")):
            self.assertEqual(utils.get_supported_hook_events(),
                             list(utils.SUPPORTED_HOOK_EVENTS))


class TestExtractJsonObjects(unittest.TestCase):
    """Tests for extracting JSON dictionaries from raw text, code fences, and prose."""

    def test_extract_all_json_objects_from_text(self):
        """Extracts JSON dictionaries from code fences and unfenced text.

        Both 3- and 4-backtick fences count; prose, empty and non-string
        inputs yield none.
        """
        raw = ("Context config: {\"lr\": 0.01}\n\n"
               "Step 1 output:\n"
               "```json\n"
               '{"step": 1, "nested": {"val": [1, 2]}}\n'
               "```\n\n"
               "Final envelope:\n"
               "````json\n"
               '{"step": 2, "status": "completed"}\n'
               "````\n"
               "All done!")
        objs = utils.extract_all_json_objects(raw)
        self.assertEqual(objs, [{
            "lr": 0.01
        }, {
            "step": 1,
            "nested": {
                "val": [1, 2]
            }
        }, {
            "step": 2,
            "status": "completed"
        }])
        for raw in ("Just prose text", "", None):
            self.assertEqual(utils.extract_all_json_objects(raw), [])

    def test_extract_single_json_object_accepts_one_object(self):
        """The whole text, or one fenced block with prose around it."""
        body = {"step": 1, "nested": {"val": [1, 2]}}
        text = json.dumps(body)
        for label, raw in (
            ("whole message", text),
            ("fenced with prose",
             f"Here it is:\n\n```json\n{text}\n```\nDone."),
            ("4-backtick fence", f"````json\n{text}\n````"),
            ("untagged fence", f"```\n{text}\n```"),
            ("CRLF line endings",
             f"Here it is:\r\n```json\r\n{text}\r\n```\r\nDone.\r\n"),
                # A `{` before the fence and a `}` after it are prose, not one
                # object stitched across the fence.
            ("braces on both sides of the fence",
             f"Fill in {{ these\n```json\n{text}\n```\nand }} those"),
            ("empty braces and inline code in prose",
             f"Unlike `{{\"tp\": 8}}` or {{}}:\n```json\n{text}\n```"),
            ("a python block beside the json one",
             f"```python\nx = {{\"k\": \"v\"}}\n```\n```json\n{text}\n```"),
        ):
            with self.subTest(case=label):
                self.assertEqual(utils.extract_single_json_object(raw),
                                 (body, None))

    def test_extract_single_json_object_without_any_object(self):
        """Text with no JSON object gives no object and no error.

        Empty braces, inline code and non-json fences are prose.
        """
        for raw in ("Just prose text", None, "```python\nprint('hi')\n```",
                    "Use {placeholder} here", "Debug why model_args={} fails",
                    "Pass `{\"tp\": 8}` to the server",
                    "```yaml\n{\"k\": \"v\"}\n```"):
            with self.subTest(raw=raw):
                self.assertEqual(utils.extract_single_json_object(raw),
                                 (None, None))

    def test_replace_single_json_object(self):
        """The object is replaced where it is; the rest of the text stays."""
        new = {"a": 1, "run_id": "r"}
        cases = (
            ("whole message", '{"a": 1}', json.dumps(new)),
            ("fenced with prose", 'Do:\n```json\n{"a": 1}\n```\nThanks.',
             f"Do:\n```json\n{json.dumps(new, indent=2)}\n```\nThanks."),
            ("CRLF line endings", 'Do:\r\n```json\r\n{"a": 1}\r\n```\r\n',
             f"Do:\r\n```json\r\n{json.dumps(new, indent=2)}\r\n```\r\n"),
            ("python block left alone",
             'x:\n```python\n{"k": 1}\n```\n```json\n{"a": 1}\n```',
             f'x:\n```python\n{{"k": 1}}\n```\n```json\n'
             f"{json.dumps(new, indent=2)}\n```"),
        )
        for label, raw, want in cases:
            with self.subTest(case=label):
                self.assertEqual(utils.replace_single_json_object(raw, new),
                                 want)
        with self.assertRaises(ValueError):
            utils.replace_single_json_object("no object here", new)

    def test_extract_single_json_object_refuses_ambiguity(self):
        """Several objects, a loose object or a malformed fence is an error."""
        one = '{"a": 1}'
        two = '{"b": 2}'
        cases = (
            ("two fenced blocks",
             f"```json\n{one}\n```\n\n```json\n{two}\n```", "2 JSON objects"),
            ("fence plus loose object",
             f"Example: {two}\n\n```json\n{one}\n```", "2 JSON objects"),
            ("loose object in prose", f"Please run this: {one} thanks",
             "mixed into prose"),
            ("broken fenced json", "```json\n{\"a\": \n```", "not valid JSON"),
            ("whole message is a list", "[1, 2]", "not an object"),
        )
        for label, raw, why in cases:
            with self.subTest(case=label):
                obj, error = utils.extract_single_json_object(raw)
                self.assertIsNone(obj)
                self.assertIn(why, error)


class TestTomlConfigManager(unittest.TestCase):
    """`[a.b] enabled` and its flat spelling `b = ...` under `[a]`."""

    SECTION, KEY = "features.multi_agent_v2", "enabled"

    def _config(self, text: str) -> pathlib.Path:
        path = pathlib.Path(tempfile.mkdtemp()) / "config.toml"
        self.addCleanup(shutil.rmtree, path.parent)
        path.write_text(text, encoding="utf-8")
        return path

    # Every way to spell `[features.multi_agent_v2] enabled`. Writing the
    # table next to any of the others would make the file invalid TOML.
    SPELLINGS = (
        "[features]\nhooks = true\nmulti_agent_v2 = {}\n",
        "[features.multi_agent_v2]\nenabled = {}\n",
        "[features]\nmulti_agent_v2.enabled = {}\n",
        "features . multi_agent_v2 . enabled = {}\n",
    )

    def test_every_spelling_counts_as_the_setting(self):
        """A `false` is left alone, and a user's `true` is never overwritten.

        `tomllib` is imported here, not at the top: the runtime still
        supports Python 3.9 and 3.10, which don't have it.
        """
        import tomllib
        for spelling in self.SPELLINGS:
            for value, refused in (("false", False), ("true", True)):
                with self.subTest(spelling=spelling, value=value):
                    text = spelling.format(value)
                    path = self._config(text)
                    if refused:
                        with self.assertRaises(utils.TpuAgentSuiteError):
                            utils.TomlConfigManager.apply_set(
                                path, self.SECTION, self.KEY, False)
                    else:
                        self.assertIsNone(
                            utils.TomlConfigManager.apply_set(
                                path, self.SECTION, self.KEY, False))
                    self.assertEqual(path.read_text(encoding="utf-8"), text)
                    tomllib.loads(text)

    def test_read_setting_reads_every_spelling(self):
        """The one reader `find_key` and `plugin_env` both rely on."""
        for spelling in self.SPELLINGS:
            with self.subTest(spelling=spelling):
                self.assertIs(
                    utils.TomlConfigManager.read_setting(
                        spelling.format("true"), self.SECTION, self.KEY), True)
        self.assertIsNone(
            utils.TomlConfigManager.read_setting("[features]\nhooks = true\n",
                                                 self.SECTION, self.KEY))

    def test_table_is_written_when_neither_spelling_is_there(self):
        """With no setting at all, the table form is added."""
        import tomllib
        path = self._config("[features]\nhooks = true\n")
        utils.TomlConfigManager.apply_set(path, self.SECTION, self.KEY, False)
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["features"]["multi_agent_v2"],
                         {"enabled": False})

    def test_replace_writes_values_as_they_are(self):
        """Non-ASCII and backslashes survive a replace, and the key stays."""
        import tomllib
        roots = ["/home/josé/data", "C:\\data", "~/.tpu-agent-suite"]
        path = self._config(
            '[sandbox_workspace_write]\nwritable_roots = ["/home/josé/data"]\n'
        )
        utils.TomlConfigManager.apply_set(path,
                                          "sandbox_workspace_write",
                                          "writable_roots",
                                          roots,
                                          replace=True)
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["sandbox_workspace_write"]["writable_roots"],
                         roots)

        path = self._config("[features]\nmulti_agent_v2 = true\n")
        utils.TomlConfigManager.apply_set(path,
                                          self.SECTION,
                                          self.KEY,
                                          False,
                                          replace=True)
        self.assertEqual(path.read_text(encoding="utf-8"),
                         "[features]\nmulti_agent_v2 = false\n")


class TestJsonSchemaDefinitionErrors(unittest.TestCase):
    """Malformed schema definitions are reported, not silently accepted."""

    def test_malformed_definitions_are_reported(self):
        """A malformed `type`, `oneOf` or `dependentRequired` is an error.

        It is a definition error, not a schema that silently validates
        nothing.
        """
        validate = utils.JsonSchemaValidator.validate_schema_definition
        for schema, expected in (
            ({
                "type": []
            }, "$/type: type array must not be empty"),
            ({
                "type": ["string", "string"]
            }, "$/type: type array must contain unique values"),
            ({
                "type": ["string", "bogus"]
            }, "$/type: unsupported type 'bogus'"),
            ({
                "oneOf": []
            }, "$/oneOf: expected a non-empty array of schemas"),
            ({
                "type": "string",
                "x-evidence": "file"
            }, "$/x-evidence: expected one of artifact, job_id"),
            ({
                "type": "array",
                "x-evidence": "artifact"
            }, "$/x-evidence: only applies to a string"),
            ({
                "oneOf": [{
                    "bogus": 1
                }]
            }, "$/oneOf/0: unsupported schema keyword(s): bogus"),
            ({
                "dependentRequired": ["path"]
            },
             "$/dependentRequired: expected an object keyed by property name"),
            ({
                "dependentRequired": {
                    "slot": "path"
                }
            }, "$/dependentRequired/slot: expected an array of strings"),
        ):
            with self.subTest(schema=schema):
                self.assertEqual(validate(schema), [expected])


class TestJsonConfigManagerLists(unittest.TestCase):
    """List-valued settings merge as a union and unmerge back to what was there."""

    def test_a_list_the_package_created_is_removed_whole_with_its_empty_parent(
            self):
        document: dict = {"env": {"X": "1"}}
        records: list = []
        utils.JsonConfigManager.merge(
            document, {"permissions": {
                "deny": ["Read(a)", "Write(b)"]
            }}, [], records)
        self.assertEqual(document["permissions"]["deny"],
                         ["Read(a)", "Write(b)"])
        kinds = [(r["kind"], tuple(r["keys"])) for r in records]
        self.assertEqual(kinds, [("json_container", ("permissions", )),
                                 ("json_value", ("permissions", "deny"))])
        self.assertNotIn("list_extended", records[1])

        for record in reversed(records):
            utils.JsonConfigManager.remove_added(
                document,
                record["keys"],
                record.get("value", {}),
                is_container=record["kind"] == "json_container")
        # Neither an empty `deny` nor an empty `permissions` is left behind.
        self.assertEqual(document, {"env": {"X": "1"}})

    def test_a_list_the_user_had_keeps_their_items_and_loses_only_ours(self):
        document: dict = {"permissions": {"deny": ["Bash(rm -rf *)"]}}
        records: list = []
        utils.JsonConfigManager.merge(
            document, {"permissions": {
                "deny": ["Read(a)", "Bash(rm -rf *)"]
            }}, [], records)
        self.assertEqual(document["permissions"]["deny"],
                         ["Bash(rm -rf *)", "Read(a)"])
        # Only what was added is recorded, so only that comes out again.
        self.assertEqual([r["value"] for r in records], [["Read(a)"]])
        document["permissions"]["deny"].append("Read(.env)")

        utils.JsonConfigManager.remove_added(document, records[0]["keys"],
                                             records[0]["value"])
        self.assertEqual(
            document,
            {"permissions": {
                "deny": ["Bash(rm -rf *)", "Read(.env)"]
            }})

        # If one of ours has since been removed by hand, nothing is touched.
        document["permissions"]["deny"] = ["Bash(rm -rf *)"]
        self.assertFalse(
            utils.JsonConfigManager.remove_added(document, records[0]["keys"],
                                                 ["Read(a)"]))
        self.assertEqual(document["permissions"]["deny"], ["Bash(rm -rf *)"])


if __name__ == "__main__":
    unittest.main()
