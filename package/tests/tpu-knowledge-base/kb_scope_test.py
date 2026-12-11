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
"""Scope tags: the marker parser, the registry reader, the mode rules, and
the coverage lint over the shipped knowledge base."""

import datetime
import importlib.util
import json
import os
import pathlib
import shutil
import tempfile
import unittest

_PACKAGE = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "kb_scope", _PACKAGE / "scripts" / "tpu-knowledge-base" / "kb_scope.py")
kb_scope = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kb_scope)

GLM52 = "zai-org/GLM-5.2-FP8"
QWEN_MODELS = {
    "Qwen/Qwen3.5-397B-A17B-FP8",
    "Qwen/Qwen3.5-35B-A3B-FP8",
    "Qwen/Qwen3.5-27B",
    "Qwen/Qwen3.6-27B",
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen3-32B",
    "Qwen/Qwen3-30B-A3B",
    "Qwen/Qwen3-235B-A22B",
    "Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8",
    "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8",
    "Qwen/Qwen3-Next-80B-A3B-Instruct",
}
GEMMA_MODELS = {"google/gemma-4-31B-it", "google/gemma-4-26B-A4B-it"}
LLAMA33 = "meta-llama/Llama-3.3-70B-Instruct"

# Models whose untagged mentions fail the lint. The rest are printed, so the
# list grows one model at a time as its content is tagged: GLM-5.2 first,
# then the Qwen models, then Gemma 4 and Llama-3.3-70B.
ENFORCED_MODELS = {GLM52, LLAMA33} | QWEN_MODELS | GEMMA_MODELS

# Mentions that are generic and need no tag: row id or package-relative
# path -> why.
ALLOWLIST: dict[str, str] = {}


def _page(hf_id,
          family,
          version=None,
          aliases=None,
          blocks="",
          release_date=None):
    model = [f"  hf_id: {hf_id}", f"  family: {family}"]
    if version:
        model.append(f"  version: '{version}'")
    if aliases:
        model.append(f"  aliases: {json.dumps(aliases)}")
    if release_date:
        model.append(f"  release_date: '{release_date}'")
    return ("---\nentry: x\nkeyword: x\nmodel:\n" + "\n".join(model) +
            "\narchitecture: {kind: dense}\n---\n\n# x\n\n" + blocks)


class MarkerTest(unittest.TestCase):

    def test_block_and_inline_markers(self):
        text = ("intro\n"
                f"<!-- kb-scope kind=recipe model_ids={GLM52},GLM-5.2 "
                "tpu_gen=tpu7x -->\n"
                "\n## GLM\n\nbody\n\n<!-- /kb-scope -->\n"
                "| a | b <!-- kb-scope kind=measured_result model_family=glm "
                "knowledge_date=2026-11-24 --> |\n")
        secs = kb_scope.find_sections(text)
        self.assertEqual([(s.start_line, s.end_line, s.inline) for s in secs],
                         [(2, 8, False), (9, 9, True)])
        self.assertEqual(
            secs[0].scope, {
                "kind": "recipe",
                "model_ids": [GLM52, "GLM-5.2"],
                "tpu_gen": ["tpu7x"]
            })
        self.assertEqual(secs[1].scope["knowledge_date"], "2026-11-24")

    def test_a_frontmatter_that_does_not_parse_fails(self):
        with self.assertRaisesRegex(kb_scope.ScopeError,
                                    "p.md: frontmatter does not parse"):
            kb_scope.page_scope("---\nscope: {kind: [\n---\n\nbody\n", "p.md")
        self.assertIsNone(kb_scope.page_scope("# no frontmatter\n"))

    def test_markers_in_code_fences_are_text(self):
        text = "```markdown\n<!-- kb-scope kind=recipe -->\n```\n"
        self.assertEqual(kb_scope.find_sections(text), [])

    def test_malformed_markers_fail_naming_the_line(self):
        for text, msg in (
            ("<!-- kb-scope kind=recipe -->\nx\n", "never closed"),
            ("<!-- /kb-scope -->\n", "no open"),
            ("<!-- kb-scope kind=recipe -->\n<!-- kb-scope kind=guide -->\n"
             "<!-- /kb-scope -->\n<!-- /kb-scope -->\n", "do not nest"),
            ("<!-- kb-scope model_family=glm -->\n<!-- /kb-scope -->\n",
             "missing `kind`"),
            ("<!-- kb-scope kind=recipe colour=red -->\n<!-- /kb-scope -->\n",
             "unknown key"),
            ("<!-- kb-scope kind=recipy -->\n<!-- /kb-scope -->\n",
             "not one of"),
            ("<!-- kb-scope kind=recipe knowledge_date=2026-1-2 -->\n"
             "<!-- /kb-scope -->\n", "does not match"),
            ("<!-- kb-scope kind -->\n<!-- /kb-scope -->\n", "key=value"),
            ("<!-- kb-scope kind=recipe -->\n"
             "| a | b <!-- kb-scope kind=measured_result --> |\n"
             "<!-- /kb-scope -->\n", "do not nest"),
            ("| a <!-- kb-scope kind=recipe --> | b |\n", "ends its line"),
            ("* x <!-- kb-scope kind=recipe --> more\n", "ends its line"),
            ("* x <!-- kb-scope kind=recipe --> "
             "<!-- kb-scope kind=guide -->\n", "one kb-scope marker"),
        ):
            with self.subTest(msg=msg):
                with self.assertRaisesRegex(kb_scope.ScopeError, msg):
                    kb_scope.find_sections(text, "p.md")


GENERIC_PAGE = ("intro\n\n"
                f"<!-- kb-scope kind=hc_outcome model_ids={GLM52} -->\n"
                "\n## GLM-5.2 rule\n\nGLM-5.2 numbers.\n\n"
                "<!-- kb-scope-generic\n## A rule\n\n```\nx\n```\n-->\n"
                "\n<!-- /kb-scope -->\n\nafter\n")


class GenericTest(unittest.TestCase):

    def test_a_generic_part_is_read_with_its_section(self):
        (sec, ) = kb_scope.find_sections(GENERIC_PAGE)
        self.assertEqual((sec.start_line, sec.end_line), (3, 17))
        self.assertEqual(sec.generic, "## A rule\n\n```\nx\n```")
        self.assertEqual(sec.specific(GENERIC_PAGE),
                         "\n## GLM-5.2 rule\n\nGLM-5.2 numbers.\n".strip("\n"))
        self.assertEqual(
            sec.marker, f"<!-- kb-scope kind=hc_outcome model_ids={GLM52} -->")
        self.assertIsNone(kb_scope.OPEN.search("<!-- kb-scope-generic -->"))

    def test_a_generic_part_may_sit_anywhere_in_its_section(self):
        text = ("<!-- kb-scope kind=recipe model_family=glm -->\n"
                "<!-- kb-scope-generic\ng\n-->\nspecific\n"
                "<!-- /kb-scope -->\n")
        (sec, ) = kb_scope.find_sections(text)
        self.assertEqual((sec.generic, sec.specific(text)), ("g", "specific"))

    def test_a_generic_part_in_a_code_fence_is_text(self):
        text = "```markdown\n<!-- kb-scope-generic\n```\n"
        self.assertEqual(kb_scope.find_sections(text), [])

    def test_malformed_generic_parts_fail_naming_the_line(self):
        sec = "<!-- kb-scope kind=recipe -->\n{}<!-- /kb-scope -->\n"
        for text, msg in (
            ("<!-- kb-scope-generic\nx\n-->\n", "outside a kb-scope"),
            (sec.format("<!-- kb-scope-generic\nx\n-->\n"
                        "<!-- kb-scope-generic\ny\n-->\n"), "a second"),
            (sec.format("<!-- kb-scope-generic\nx\n"), "never closed"),
            (sec.format("<!-- kb-scope-generic x -->\n"), "its own line"),
            (sec.format("<!-- kb-scope-generic\na <!-- b\n-->\n"),
             "no HTML comment"),
            (sec.format("<!-- kb-scope-generic\na --> b\n-->\n"),
             "no HTML comment"),
            (sec.format("<!-- kb-scope-generic\n\n-->\n"), "empty"),
            ("<!-- kb-scope kind=guide -->\n<!-- kb-scope-generic\nx\n-->\n"
             "<!-- /kb-scope -->\n", "never used"),
            ("x <!-- kb-scope kind=recipe -->\n<!-- kb-scope-generic\ny\n"
             "-->\n", "outside a kb-scope"),
        ):
            with self.subTest(msg=msg):
                with self.assertRaisesRegex(kb_scope.ScopeError, msg):
                    kb_scope.find_sections(text, "p.md")


class RegistryTest(unittest.TestCase):

    def _registry(self, pages: dict) -> "kb_scope.Registry":
        tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        d = tmp / kb_scope.PAGE_DIR
        d.mkdir(parents=True)
        for name, text in pages.items():
            (d / name).write_text(text)
        return kb_scope.load_registry(tmp)

    def test_the_registry_is_golden_configs_models(self):
        reg = self._registry({
            "golden-config-glm-5-2.md":
            _page(GLM52, "glm", "5.2", ["GLM-5.2", "glm5.2"]),
            "golden-config-qwen.md":
            _page("Qwen/Qwen3.5-397B-A17B-FP8", "qwen"),
            "golden-config-ds.md":
            _page("deepseek-ai/DeepSeek-V4-Flash", "deepseek", "4"),
        })
        glm = reg.resolve("glm5.2")
        self.assertEqual((glm.family, glm.version), ("glm", "5.2"))
        self.assertIs(reg.resolve("GLM-5.2-fp8"), glm)
        self.assertEqual((glm.hf_id, glm.page),
                         (GLM52, "golden-config-glm-5-2"))
        qwen = reg.resolve("Qwen3.5-397B-A17B")
        self.assertEqual((qwen.family, qwen.version), ("qwen", "3.5"),
                         "a page without a version takes its name's")
        self.assertEqual(reg.resolve("DeepSeek-V4-Flash").family, "deepseek")
        self.assertEqual(
            reg.describe("zai-org/GLM-5.3").version, "5.3",
            "an id the registry lacks takes its version from its name")

    def test_an_unregistered_name_takes_a_registry_family(self):
        reg = self._registry({
            "golden-config-gpt-oss.md":
            _page("openai/gpt-oss-20b", "gpt-oss"),
        })
        self.assertEqual(reg.describe("openai/gpt-oss-120b").family, "gpt-oss")
        self.assertEqual(reg.describe("gpt-5").family, "gpt")

    def test_names_match_spellings_not_longer_names(self):
        names = ["zai-org/GLM-5.2-FP8", "GLM-5.2"]
        self.assertTrue(kb_scope.mentions("runs GLM 5.2 on v7x", names))
        self.assertTrue(kb_scope.mentions("glm-5.2-fp8-dp16-ep", names))
        self.assertFalse(kb_scope.mentions("GLM-5.25", names))
        self.assertFalse(kb_scope.mentions("GLM-5", names))


def _block(config_id, knowledge_date):
    return (
        "```yaml\n"
        f"id: {config_id}\n"
        "slice: {chip_gen: tpu7x, topology: 2x2x2, chips: 8, devices: 16, "
        "hosts: 2}\n"
        "backend: vllm-torchtpu\n"
        f"scope: {{kind: golden_config, knowledge_date: '{knowledge_date}'}}"
        "\n```\n\n")


GLM5 = "zai-org/GLM-5"


class DecideTest(unittest.TestCase):

    def setUp(self):
        tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        d = tmp / kb_scope.PAGE_DIR
        d.mkdir(parents=True)
        (d / "golden-config-glm-5-2.md").write_text(
            _page(GLM52,
                  "glm",
                  "5.2",
                  release_date="2026-10-01",
                  blocks=_block("glm52-start", "2026-11-01") +
                  _block("glm52-other", "2026-11-10")))
        (d / "golden-config-glm-5.md").write_text(_page(GLM5, "glm"))
        self.reg = kb_scope.load_registry(tmp)

    def decide(self, scope, config_id=None, **spec):
        return kb_scope.decide(scope, kb_scope.load_spec(spec, self.reg),
                               self.reg, config_id)[0]

    def check(self, spec, cases):
        """`cases`: (scope, config_id, removed, why)."""
        for scope, config_id, removed, why in cases:
            with self.subTest(why=why):
                self.assertEqual(self.decide(scope, config_id, **spec),
                                 removed, (scope, why))

    def test_version_rules(self):
        nv = {"mode": "new_version", "family": "glm", "model_id": GLM52}
        self.assertTrue(
            self.decide({
                "kind": "recipe",
                "model_ids": [GLM52]
            }, **nv))
        self.assertFalse(
            self.decide({
                "kind": "recipe",
                "model_ids": ["zai-org/GLM-5"]
            }, **nv), "older version kept")
        self.assertTrue(
            self.decide({
                "kind": "recipe",
                "model_family": "glm"
            }, **nv), "family-only without guide removed")
        self.assertFalse(
            self.decide({
                "kind": "guide",
                "model_family": "glm"
            }, **nv), "family-only guide kept")
        self.assertFalse(
            self.decide(
                {
                    "kind": "recipe",
                    "model_family": "glm",
                    "model_version": "4.6"
                }, **nv))
        self.assertTrue(
            self.decide(
                {
                    "kind": "model_card",
                    "model_ids": ["zai-org/GLM-5.3"]
                }, **nv), "newer version removed")
        self.assertFalse(
            self.decide({
                "kind": "recipe",
                "model_ids": ["Qwen/Qwen3-32B"]
            }, **nv), "another family")

    def test_new_version_date_cut(self):
        nv = {"mode": "new_version", "family": "glm", "model_id": GLM52}
        old = {"kind": "measured_result", "model_ids": [GLM5]}
        self.check(nv, (
            (dict(old, knowledge_date="2026-10-15"), None, True,
             "older version dated after the target's release"),
            (dict(old, knowledge_date="2026-10-01"), None, True,
             "older version dated on the target's release"),
            (dict(old, knowledge_date="2026-09-01"), None, False,
             "older version dated before the target's release"),
            (old, None, False, "older version, undated"),
            ({
                "kind": "model_card",
                "model_ids": [GLM5],
                "knowledge_date": "2026-10-15"
            }, None, False, "a card is not cut by date"),
        ))
        self.check(dict(nv, cutoff_date="2026-09-01"), (
            (dict(old, knowledge_date="2026-09-15"), None, True,
             "cutoff_date replaces the release date"),
            (dict(old, knowledge_date="2026-08-15"), None, False,
             "dated before the cutoff"),
        ))

    def test_new_version_siblings(self):
        nv = {"mode": "new_version", "family": "glm", "model_id": GLM52}
        sibling = "zai-org/GLM-5.2-Air"
        card = {"kind": "model_card", "model_ids": [sibling]}
        recipe = {"kind": "recipe", "model_ids": [sibling]}
        self.check(dict(nv, siblings="keep"), (
            (card, None, False, "sibling card kept with siblings: keep"),
            (recipe, None, True, "sibling recipe removed even with keep"),
        ))
        self.check(nv,
                   ((card, None, True, "sibling card removed by default"), ))

    def test_new_family_rules(self):
        nf = {"mode": "new_family", "family": "glm"}
        self.check(nf, (
            ({
                "kind": "model_card",
                "model_ids": [GLM5]
            }, None, True, "an older version of the family"),
            ({
                "kind": "recipe",
                "model_family": "glm"
            }, None, True, "a family-only tag"),
            ({
                "kind": "guide",
                "model_family": "glm"
            }, None, False, "a guide"),
            ({
                "kind": "recipe",
                "model_ids": ["Qwen/Qwen3-32B"]
            }, None, False, "another family"),
        ))

    def test_new_tpu_rules(self):
        nt = {
            "mode": "new_tpu",
            "family": "glm",
            "model_id": GLM52,
            "tpu_gen": "tpu7x"
        }
        self.check(nt, (
            ({
                "kind": "recipe",
                "model_ids": [GLM52],
                "tpu_gen": ["tpu7x"]
            }, None, True, "a recipe on the target TPU"),
            ({
                "kind": "golden_config",
                "model_ids": [GLM52],
                "tpu_gen": ["v6e"]
            }, None, False, "another TPU"),
            ({
                "kind": "recipe",
                "model_ids": [GLM52]
            }, None, False, "no TPU stated"),
            ({
                "kind": "model_card",
                "model_ids": [GLM52],
                "tpu_gen": ["tpu7x"]
            }, None, False, "model facts kept"),
            ({
                "kind": "recipe",
                "model_ids": [GLM5],
                "tpu_gen": ["tpu7x"]
            }, None, False, "another model of the family"),
        ))

    def test_incremental_rules(self):
        inc = {
            "mode": "incremental",
            "family": "glm",
            "model_id": GLM52,
            "tpu_gen": "tpu7x",
            "engine": "vllm-torchtpu",
            "start_from": "glm52-start"
        }
        glm = {"model_ids": [GLM52], "tpu_gen": ["tpu7x"]}
        self.check(inc, (
            (dict(glm, kind="golden_config"), "glm52-start", False,
             "the start config"),
            (dict(glm, kind="golden_config"), "glm52-other", True,
             "another golden config"),
            (dict(glm, kind="hc_outcome"), None, True, "a hill-climb outcome"),
            (dict(glm, kind="hc_outcome",
                  tpu_gen=["v6e"]), None, False, "another TPU"),
            (dict(glm, kind="measured_result", knowledge_date="2026-10-15"),
             None, False, "measured before the start config"),
            (dict(glm, kind="measured_result", knowledge_date="2026-11-01"),
             None, False, "measured on the start config's date"),
            (dict(glm, kind="measured_result", knowledge_date="2026-11-20"),
             None, True, "measured after the start config"),
            (dict(glm, kind="measured_result"), None, True, "undated result"),
            (dict(glm, kind="recipe"), None, False, "a recipe is kept"),
            (dict(glm, kind="model_card"), None, False, "a card is kept"),
        ))

    def test_new_workload_rules(self):
        nw = {
            "mode": "new_workload",
            "family": "glm",
            "model_id": GLM52,
            "engine": "vllm-torchtpu",
            "workload": "8k/1k"
        }
        glm = {"kind": "recipe", "model_ids": [GLM52]}
        self.check(nw, (
            (dict(glm, workload=["8k/1k"]), None, True, "states the workload"),
            (dict(glm, engine=["vllm-torchtpu"
                               ]), None, True, "states the engine"),
            (dict(glm, workload=["1k/1k"]), None, False, "another workload"),
            (dict(glm, workload=["8k/1k"],
                  engine=["sglang-jax"]), None, False, "another engine"),
            (dict(glm, tpu_gen=["tpu7x"]), None, False,
             "states neither workload nor engine"),
            (dict(glm, kind="model_card",
                  workload=["8k/1k"]), None, False, "model facts kept"),
        ))

    def test_an_unknown_target_version_keeps_no_versioned_family_tag(self):
        nt = {
            "mode": "new_tpu",
            "family": "glm",
            "model_id": "zai-org/GLM-Next",
            "tpu_gen": "tpu7x"
        }
        tag = {
            "kind": "recipe",
            "model_family": "glm",
            "model_version": "5",
            "tpu_gen": ["tpu7x"]
        }
        self.assertTrue(self.decide(tag, **nt))
        self.assertTrue(
            self.decide(tag,
                        mode="new_version",
                        family="glm",
                        model_id="zai-org/GLM-Next"))

    def test_start_from_is_one_of_the_target_models_configs(self):
        with self.assertRaisesRegex(kb_scope.ScopeError,
                                    "no golden config of zai-org/GLM-5"):
            kb_scope.load_spec(
                {
                    "mode": "incremental",
                    "family": "glm",
                    "model_id": GLM5,
                    "start_from": "glm52-start"
                }, self.reg)

    def test_a_malformed_cutoff_date_is_rejected(self):
        nv = {"mode": "new_version", "family": "glm", "model_id": GLM52}
        for bad in ("Nov 2026", "2026-13-45", "2026-11"):
            with self.subTest(cutoff=bad):
                with self.assertRaisesRegex(kb_scope.ScopeError,
                                            "cutoff_date"):
                    kb_scope.load_spec(dict(nv, cutoff_date=bad), self.reg)
        spec = kb_scope.load_spec(
            dict(nv, cutoff_date=datetime.date(2026, 9, 1)), self.reg)
        self.assertEqual(spec.cutoff_date, "2026-09-01")

    def test_a_model_page_scope_date_is_a_string(self):
        scope = kb_scope.model_page_scope({
            "scope": {
                "kind": "model_card",
                "knowledge_date": datetime.date(2026, 9, 1)
            }
        })
        self.assertEqual(scope["knowledge_date"], "2026-09-01")

    def test_specs_are_validated(self):
        for spec, msg in (({
                "mode": "new_versions"
        }, "mode"), ({
                "mode": "new_family"
        }, "family"), ({
                "mode": "new_tpu",
                "family": "glm",
                "model_id": GLM52
        }, "tpu_gen"), ({
                "mode": "incremental",
                "family": "glm",
                "model_id": GLM52
        }, "start_from"), ({
                "mode": "none",
                "colour": 1
        }, "unknown")):
            with self.subTest(msg=msg):
                with self.assertRaisesRegex(kb_scope.ScopeError, msg):
                    kb_scope.load_spec(spec, self.reg)


def _rows():
    out = []
    for path in sorted((_PACKAGE / kb_scope.INDEX_DIR).glob("*.jsonl")):
        if path.name in kb_scope.NOT_ENTRIES:
            continue
        out += [
            json.loads(ln) for ln in path.read_text("utf-8").splitlines()
            if ln.strip()
        ]
    return out


def _row_page(row) -> str | None:
    if row.get("page"):
        return f"{kb_scope.PAGE_DIR}/{row['page']}"
    if row.get("file"):
        return row["file"]
    url = row.get("url") or ""
    marker = "/tpu-agent-suite/blob/main/package/"
    return url.split(marker, 1)[1] if marker in url else None


def _pages():
    for tree in (kb_scope.PAGE_DIR, kb_scope.WIKI_DIR):
        for p in sorted((_PACKAGE / tree).rglob("*.md")):
            yield p.relative_to(_PACKAGE).as_posix(), p.read_text("utf-8")


def _is_registry_page(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return rel.startswith(kb_scope.PAGE_DIR + "/") and (
        name == kb_scope.INDEX_PAGE
        or pathlib.PurePosixPath(name).match(kb_scope.MODEL_PAGE_GLOB))


def _goes_with_its_rows(rows, model, reg) -> bool:
    """Whether a page leaves every build that removes `model` along with the
    rows that read it: each reader has a non-guide tag covering the model
    and no generic (a row with a generic stays, and so does its page)."""
    return bool(rows) and all(
        r.get("scope") and r["scope"].get("kind") != "guide"
        and "generic" not in r and kb_scope.covers(r["scope"], model, reg)
        for r in rows)


class ShippedTagsTest(unittest.TestCase):
    """Every tag in the knowledge base parses and validates."""

    def test_every_marker_closes_and_validates(self):
        for rel, text in _pages():
            with self.subTest(page=rel):
                kb_scope.find_sections(text, rel)
                scope = kb_scope.page_scope(text, rel)
                if scope is not None:
                    self.assertEqual(kb_scope.scope_errors(scope, rel), [])

    def test_every_row_scope_validates(self):
        for row in _rows():
            if "scope" in row:
                with self.subTest(row=row["id"]):
                    self.assertEqual(
                        kb_scope.scope_errors(row["scope"], row["id"]), [])


class CoverageLintTest(unittest.TestCase):
    """Content that names a registry model carries a tag that covers it.

    Rows are read where a caller or the ranking sees them (id, url,
    keywords, summary, note, verified_from); pages line by line, outside the
    model pages, which are the registry and tagged by their own frontmatter
    and blocks. A line is covered by a section or page tag naming the model,
    or by the rows that read the page when each has a non-guide tag covering
    the model and no generic (the page goes with them).
    """

    def test_registry_models_are_tagged(self):
        reg = kb_scope.load_registry(_PACKAGE)
        rows = _rows()
        readers: dict[str, list[dict]] = {}
        for row in rows:
            page = _row_page(row)
            if page:
                readers.setdefault(page, []).append(row)
        missing: dict[str, list[str]] = {}
        warnings: list[str] = []

        for model in reg.models:
            pat = kb_scope.mention_pattern(model.names())
            out = missing.setdefault(model.hf_id, [])
            for row in rows:
                page = _row_page(row)
                if page and _is_registry_page(page):
                    continue
                text = " ".join([
                    row.get("id", ""),
                    row.get("url", ""),
                    row.get("summary", ""),
                    row.get("note", ""),
                    row.get("verified_from", ""),
                ] + list(row.get("keywords") or []))
                if not pat.search(text) or row["id"] in ALLOWLIST:
                    continue
                scope = row.get("scope")
                if not (scope and kb_scope.covers(scope, model, reg)):
                    out.append(f"row {row['id']}")
                elif pat.search(json.dumps(row.get("generic") or {})):
                    out.append(f"row {row['id']} (its generic)")
            for rel, text in _pages():
                if _is_registry_page(rel) or rel in ALLOWLIST:
                    continue
                if not pat.search(text):
                    continue
                scope = kb_scope.page_scope(text, rel)
                if scope and kb_scope.covers(scope, model, reg):
                    continue
                if _goes_with_its_rows(readers.get(rel, []), model, reg):
                    continue
                secs = kb_scope.find_sections(text, rel)
                for s in secs:
                    if s.generic and pat.search(s.generic) and \
                            kb_scope.covers(s.scope, model, reg):
                        out.append(f"{rel}:{s.start_line} (its generic part)")
                for n, line in enumerate(text.splitlines(), 1):
                    if not pat.search(line):
                        continue
                    if not any(s.start_line <= n <= s.end_line
                               and kb_scope.covers(s.scope, model, reg)
                               for s in secs):
                        out.append(f"{rel}:{n}")

        for rel, text in _pages():
            for s in kb_scope.find_sections(text, rel):
                if kb_scope.family_only_unguided(s.scope):
                    warnings.append(f"{rel}:{s.start_line}")
        for row in rows:
            if row.get("scope") and kb_scope.family_only_unguided(
                    row["scope"]):
                warnings.append(f"row {row['id']}")

        report = [(hf_id, where) for hf_id, where in sorted(missing.items())
                  if where and hf_id not in ENFORCED_MODELS]
        if os.environ.get("KB_SCOPE_LINT_VERBOSE") == "1":
            for hf_id, where in report:
                print(f"\nkb-scope coverage: {hf_id} untagged in "
                      f"{len(where)} place(s): {', '.join(where)}")
            if warnings:
                print("\nkb-scope coverage: family-only tags without kind "
                      "guide (new_version removes them; add model_ids): "
                      f"{', '.join(warnings)}")
        elif report or warnings:
            print(f"\nkb-scope coverage: {sum(len(w) for _, w in report)} "
                  f"untagged mention(s) of {len(report)} unenforced "
                  f"model(s), {len(warnings)} family-only tag(s); "
                  "KB_SCOPE_LINT_VERBOSE=1 lists them")
        for hf_id in sorted(ENFORCED_MODELS):
            with self.subTest(model=hf_id):
                self.assertIsNotNone(reg.resolve(hf_id),
                                     f"{hf_id} is not in the registry")
                self.assertEqual(missing.get(hf_id), [],
                                 f"untagged mentions of {hf_id}")


if __name__ == "__main__":
    unittest.main()
