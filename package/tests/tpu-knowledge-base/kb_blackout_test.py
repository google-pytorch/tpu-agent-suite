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
"""kb_blackout.py: plans per mode on a fixture knowledge base, apply and
verify, hand-written patches, and the GLM-5.2 plan on the shipped package.

The fixture is GLM-5.2 (the first worked example) with a same-version
sibling (GLM-5.2-Flash, a fixture name), an older version (GLM-5) and a
model of another family (Qwen3-32B).
"""

import contextlib
import datetime
import importlib.util
import io
import json
import os
import pathlib
import re
import shutil
import tempfile
import unittest
from unittest import mock

_PACKAGE = pathlib.Path(__file__).resolve().parents[2]
_SCRIPTS = _PACKAGE / "scripts" / "tpu-knowledge-base"


def _load(name):
    spec = importlib.util.spec_from_file_location(name,
                                                  _SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


kb_blackout = _load("kb_blackout")
kb_scope = kb_blackout.kb_scope
catalog = kb_blackout.catalog

GLM52 = "zai-org/GLM-5.2-FP8"
FLASH = "zai-org/GLM-5.2-Flash"
GLM5 = "zai-org/GLM-5"
QWEN = "Qwen/Qwen3-32B"
PAGES = "data/tpu-knowledge-base/pages"


def _arch_spec(stem: str) -> set[str]:
    """The model's arch-spec page, when the package ships one."""
    path = f"{PAGES}/arch-spec-{stem}.md"
    return {path} if (_PACKAGE / path).is_file() else set()


WIKI = "data/knowledgebase/wiki/codebases/demo"
REPO = "https://github.com/google-pytorch/tpu-agent-suite/blob/main/package/"

ARCH = ("architecture:\n  kind: dense\n  attention: {type: gqa, q_heads: 8, "
        "kv_heads: 2, head_dim: 128}\n  params: {total: 1B}\n")


def _golden(stem, hf_id, version, blocks, extra_front="", body=""):
    out = [
        "---", f"entry: {stem}", f"keyword: {stem}", "model:",
        f"  hf_id: {hf_id}",
        f"  family: {'qwen' if 'Qwen' in hf_id else 'glm'}",
        f"  version: '{version}'"
    ]
    out.append(extra_front.rstrip("\n")) if extra_front else None
    text = "\n".join(out) + "\n" + ARCH + "---\n\n# Golden configs\n\n" + body
    text += "## Configs\n\n"
    for cid, gen, backend, load, date in blocks:
        text += f"### {cid} on {gen}\n\n```yaml\nid: {cid}\n"
        text += f"slice: {{chip_gen: {gen}, topology: 2x2, chips: 4}}\n"
        text += f"backend: {backend}\n"
        if date:
            text += f"source: {{measured_date: '{date}'}}\n"
        text += "```\n\n```bash\nvllm serve x\n```\n\n"
        if load:
            isl, osl = load
            text += (
                f"```yaml\nworkload: {{isl: {isl}, osl: {osl}}}\n```\n\n"
                "| Concurrency | tok/s |\n| ---: | ---: |\n| 1 | 10 |\n\n")
        text += f"Notes on {cid}.\n\n"
    return text + "## Sources\n\n- fixture.\n"


GLM52_BLOCKS = [
    ("glm52-v7x-ci", "tpu7x", "vllm-torchtpu", (8192, 1024), "2026-09-01"),
    ("glm52-v7x-agentx", "tpu7x", "vllm-torchtpu", ("trace", "trace"),
     "2026-11-24"),
    ("glm52-v7x-alt", "tpu7x", "vllm-torchtpu", (8192, 1024), "2026-10-01"),
    ("glm52-v6e", "v6e", "tpu-inference", (8192, 1024), None),
]

NOTES = """---
entry: serving-notes
keyword: serving-notes
---

# Serving notes

Generic intro. Recipes: `index.py get glm52-recipe`, `index.py get generic-row`.

- GLM-5.2 recipe: `index.py get glm52-recipe`.
- Generic: `index.py get generic-row`.

Some text. See `index.py get glm52-recipe` for the flags. More generic text.

<!-- kb-scope kind=hc_outcome model_ids=zai-org/GLM-5.2-FP8 tpu_gen=tpu7x workload=8k/1k -->

## GLM-5.2 hill-climb

TP16 won.

<!-- /kb-scope -->

<!-- kb-scope kind=guide model_family=glm -->

## GLM family tips

MLA everywhere.

<!-- /kb-scope -->

<!-- kb-scope kind=measured_result model_family=glm -->

## GLM result of no stated version

Something measured.

<!-- /kb-scope -->

| Model | Result |
| --- | --- |
| GLM-5 on v6e | 1.0 <!-- kb-scope kind=measured_result model_ids=zai-org/GLM-5 tpu_gen=v6e knowledge_date=2026-05-02 --> |
| GLM-5 on v6e late | 1.1 <!-- kb-scope kind=measured_result model_ids=zai-org/GLM-5 tpu_gen=v6e knowledge_date=2026-12-01 --> |
| GLM-5.2 on tpu7x | 2.0 <!-- kb-scope kind=measured_result model_ids=zai-org/GLM-5.2-FP8 tpu_gen=tpu7x workload=8k/1k knowledge_date=2026-08-01 --> |
| GLM-5.2-Flash card | 3.0 <!-- kb-scope kind=model_card model_ids=zai-org/GLM-5.2-Flash --> |
| Qwen3-32B | 4.0 <!-- kb-scope kind=measured_result model_ids=Qwen/Qwen3-32B tpu_gen=tpu7x --> |

<!-- kb-scope kind=hc_outcome model_ids=zai-org/GLM-5.2-FP8 tpu_gen=tpu7x -->

## Bucket rule

GLM-5.2 at decode cap 20 lost 28% (`index.py get glm52-recipe`).

<!-- kb-scope-generic
## Bucket rule

Keep each decode step within the largest fused bucket.
-->

<!-- /kb-scope -->

## Related

- Generic: `index.py get generic-row`.
"""

# Each section of NOTES by the text that starts it.
SECTIONS = {
    "hc":
    "<!-- kb-scope kind=hc_outcome",
    "tips":
    "<!-- kb-scope kind=guide",
    "nover":
    "<!-- kb-scope kind=measured_result model_family=glm",
    "glm5":
    "| GLM-5 on v6e |",
    "glm5late":
    "| GLM-5 on v6e late",
    "glm52":
    "| GLM-5.2 on tpu7x",
    "flash":
    "| GLM-5.2-Flash card",
    "qwen":
    "| Qwen3-32B",
    "bucket":
    "<!-- kb-scope kind=hc_outcome model_ids=zai-org/GLM-5.2-FP8 "
    "tpu_gen=tpu7x -->",
}


def _row(rid, scope=None, **src):
    row = {"id": rid, **src, "prompt": "reference", "keywords": [rid]}
    if scope:
        row["scope"] = scope
    return row


def _scope(kind, ids=None, **kw):
    out = {"kind": kind}
    if ids:
        out["model_ids"] = ids
    for k, v in kw.items():
        out[k] = v
    return out


ROWS = [
    _row("generic-row", url="https://example.com/generic"),
    _row("serving-notes", _scope("guide", [GLM52]), page="serving-notes.md"),
    _row("glm52-recipe",
         _scope("recipe", [GLM52], tpu_gen=["tpu7x"],
                engine=["vllm-torchtpu"]),
         page="glm52-recipe.md"),
    _row("glm-guide", page="glm-guide.md"),
    _row("glm52-card", file=f"{PAGES}/glm52-card.md"),
    _row("glm5-v6e-result",
         _scope("measured_result", [GLM5],
                tpu_gen=["v6e"],
                knowledge_date="2026-05-02"),
         url="https://example.com/glm5"),
    _row("glm-family-result",
         _scope("measured_result", model_family="glm"),
         url="https://example.com/glm"),
    _row("glm52-hc",
         _scope("hc_outcome", [GLM52],
                tpu_gen=["tpu7x"],
                workload=["8k/1k"],
                engine=["vllm-torchtpu"]),
         url="https://example.com/hc"),
    _row("glm52-hc-128k",
         _scope("hc_outcome", [GLM52], tpu_gen=["tpu7x"],
                workload=["128k/1k"]),
         url="https://example.com/hc128"),
    _row("glm52-flash-card",
         _scope("model_card", [FLASH]),
         url="https://example.com/flash"),
    _row("glm53-preview",
         _scope("model_card", ["zai-org/GLM-5.3"]),
         url="https://example.com/glm53"),
    _row("qwen-recipe",
         _scope("recipe", [QWEN], tpu_gen=["tpu7x"]),
         url="https://example.com/qwen"),
    _row("kb-demo-glm52-train", url=f"{REPO}{WIKI}/glm52-train.md"),
    _row("kb-demo-glm52-notes",
         _scope("hc_outcome", [GLM52], tpu_gen=["tpu7x"]),
         url=f"{REPO}{WIKI}/glm52-notes.md"),
    dict(_row("glm52-tips",
              _scope("hc_outcome", [GLM52], tpu_gen=["tpu7x"]),
              url="https://example.com/tips"),
         summary="GLM-5.2 tips: cap 16 won.",
         note="Measured on one deployment.",
         generic={
             "summary": "Serving tips: keep the decode cap in the bucket.",
             "keywords": ["glm52-tips", "serving-tips"],
         }),
    dict(_row("glm52-card-alias",
              _scope("model_card", [GLM52]),
              page="glm52-card.md"),
         generic={"summary": "A model card."}),
]
GOLDEN_ROWS = [
    _row("golden-configs", page="golden-configs.md"),
    _row("golden-config-glm-5-2",
         _scope("golden_config", [GLM52], tpu_gen=["tpu7x"]),
         page="golden-config-glm-5-2.md"),
    _row("golden-config-glm-5-2-flash", page="golden-config-glm-5-2-flash.md"),
    _row("golden-config-glm-5", page="golden-config-glm-5.md"),
    _row("golden-config-qwen3-32b", page="golden-config-qwen3-32b.md"),
]
SUBJECTS = [
    {
        "name": "glm-serving",
        "members": ["glm52-recipe", "generic-row"],
        "note": "x"
    },
    {
        "name": "glm-only",
        "members": ["glm52-hc"]
    },
]


def _front(entry, scope=None):
    out = f"---\nentry: {entry}\nkeyword: {entry}\n"
    if scope:
        out += "scope: " + json.dumps(scope) + "\n"
    return out + "---\n\n"


def build_fixture(root: pathlib.Path) -> pathlib.Path:
    """A package-shaped knowledge base under `root`."""
    pages = root / PAGES
    wiki = root / WIKI
    index = root / "data/tpu-knowledge-base/index"
    for d in (pages, wiki, index, root / "references"):
        d.mkdir(parents=True, exist_ok=True)
    (pages / "golden-config-glm-5-2.md").write_text(
        _golden("golden-config-glm-5-2",
                GLM52,
                "5.2",
                GLM52_BLOCKS,
                extra_front="  aliases: [GLM-5.2, glm-5.2]\n"
                "  release_date: '2026-11-01'",
                body="## Prerequisites\n\n- The recipe: "
                "`index.py get glm52-recipe`.\n\n"))
    (pages / "golden-config-glm-5-2-flash.md").write_text(
        _golden("golden-config-glm-5-2-flash", FLASH, "5.2",
                [("glm52f-v7x", "tpu7x", "vllm-torchtpu",
                  (8192, 1024), "2026-11-02")]))
    (pages / "golden-config-glm-5.md").write_text(
        _golden("golden-config-glm-5", GLM5, "5",
                [("glm5-v6e", "v6e", "tpu-inference",
                  (8192, 1024), "2026-05-01")]))
    (pages / "golden-config-qwen3-32b.md").write_text(
        _golden("golden-config-qwen3-32b", QWEN, "3",
                [("q3-v7x", "tpu7x", "vllm-torchtpu", (1024, 1024), None)]))
    (pages / "serving-notes.md").write_text(NOTES)
    (pages / "glm52-recipe.md"
     ).write_text(_front("glm52-recipe") + "# GLM-5.2 recipe\n\nFlags.\n")
    (pages / "glm-guide.md").write_text(
        _front("glm-guide", {
            "kind": "guide",
            "model_family": "glm"
        }) + "# GLM guide\n\nGeneric.\n")
    (pages / "glm52-card.md").write_text(
        _front("glm52-card", {
            "kind": "model_card",
            "model_ids": [GLM52]
        }) + "# GLM-5.2 card\n\nFacts.\n")
    (wiki / "glm52-train.md").write_text(
        _front("glm52-train", {
            "kind": "hc_outcome",
            "model_ids": [GLM52],
            "tpu_gen": ["tpu7x"]
        }) + "# GLM-5.2 training\n\nOutcomes.\n")
    (wiki / "glm52-notes.md").write_text("# GLM-5.2 notes\n\nOutcomes.\n")
    (wiki /
     "generic.md").write_text("# Generic\n\n`index.py get generic-row`\n")
    (index / "serving.jsonl").write_text("".join(
        json.dumps(r) + "\n" for r in ROWS))
    (index / "golden-configs.jsonl").write_text("".join(
        json.dumps(r) + "\n" for r in GOLDEN_ROWS))
    (index / "subjects.jsonl").write_text("".join(
        json.dumps(s) + "\n" for s in SUBJECTS))
    (pages / "golden-configs.md").write_text(kb_blackout.render_index(root))
    return root


def _section_lines():
    lines = NOTES.splitlines()
    out = {}
    for name, start in SECTIONS.items():
        hits = [n for n, ln in enumerate(lines, 1) if ln.startswith(start)]
        out[name] = hits[0]
    return out


def md_link_errors(root: pathlib.Path,
                   base: pathlib.Path = _PACKAGE) -> list[dict]:
    """Relative markdown links under data/ of a staged `root` that dangle,
    less those already dangling in `base` (templates, code spans)."""
    known = {(d["path"], d["link"])
             for d in kb_blackout.dangling_md_links(base, ("data", ))}
    return [
        d for d in kb_blackout.dangling_md_links(root, ("data", ))
        if (d["path"], d["link"]) not in known
    ]


def link_errors(root: pathlib.Path) -> list[str]:
    """PageLinkTest on a staged root: every `index.py get X` in its pages
    resolves against its rows."""
    rows = [r for _, r in kb_blackout._read_rows(root)]  # pylint: disable=protected-access
    errs = []
    for page in sorted((root / PAGES).rglob("*.md")):
        for n, line in enumerate(page.read_text().splitlines(), 1):
            for key in re.findall(r"index\.py get ([^\s`)<]+)", line):
                if catalog.find(rows, key) is None:
                    errs.append(f"{page.name}:{n}: {key}")
    return errs


class FixturePlanTest(unittest.TestCase):

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.pkg = build_fixture(self.tmp / "package")
        self.lines = _section_lines()

    def plan(self, **spec):
        return kb_blackout.build_plan(spec, self.pkg, self.tmp / "no-patches")

    def check(self, plan, rows, paths, sections, blocks, amends=()):
        self.assertEqual(set(plan["remove_rows"]), set(rows))
        self.assertEqual(set(plan["remove_paths"]), set(paths))
        got = {
            s["start_line"]
            for s in plan["remove_sections"]
            if s["path"] == f"{PAGES}/serving-notes.md"
        }
        self.assertEqual(got, {self.lines[n] for n in sections})
        self.assertEqual(
            {b["config_id"]
             for b in plan["remove_golden_blocks"]}, set(blocks))
        self.assertEqual(
            {(a["path"].rsplit("/", 1)[-1], a["link"])
             for a in plan["amends"] if "link" in a}, set(amends))
        self.applied(plan)

    def applied(self, plan):
        """Apply onto a copy: verify is clean, every link resolves, the
        model index is current, select can't reach a removed block."""
        root = self.tmp / f"root-{len(list(self.tmp.iterdir()))}"
        shutil.copytree(self.pkg, root)
        manifest = kb_blackout.apply_plan(plan, root)
        self.assertEqual(manifest["applied"]["rows_removed"],
                         len(plan["remove_rows"]))
        findings = kb_blackout.verify(plan, root, self.pkg)
        if plan["spec"]["mode"] == "new_family":
            # The fixture's family guides name the family on purpose
            # (test_new_family_reports_mentions_in_kept_guides).
            findings = [f for f in findings if f["check"] != "mention"]
        self.assertEqual(findings, [])
        self.assertEqual(link_errors(root), [])
        for rel in plan["remove_paths"]:
            self.assertFalse((root / rel).exists(), rel)
        gc = kb_scope.golden_configs()
        with mock.patch.dict(
                os.environ, {
                    "TPU_AGENT_SUITE_KNOWLEDGE_BASE_HOME":
                    str(root / "data/tpu-knowledge-base")
                }):
            ids = {c["config"]["id"] for c in gc.load_configs()}
        removed = {b["config_id"] for b in plan["remove_golden_blocks"]}
        self.assertFalse(ids & removed)
        for page in (root / PAGES).glob("golden-config-*.md"):
            gc.parse_page(page.read_text())  # still a parseable model page
        return root

    def test_new_version(self):
        plan = self.plan(mode="new_version", family="glm", model_id=GLM52)
        self.check(plan,
                   rows={
                       "golden-config-glm-5-2", "golden-config-glm-5-2-flash",
                       "glm52-card", "kb-demo-glm52-train", "glm52-recipe",
                       "kb-demo-glm52-notes", "glm-family-result", "glm52-hc",
                       "glm52-hc-128k", "glm52-flash-card", "glm53-preview",
                       "glm52-card-alias"
                   },
                   paths={
                       f"{PAGES}/golden-config-glm-5-2.md",
                       f"{PAGES}/golden-config-glm-5-2-flash.md",
                       f"{PAGES}/glm52-card.md", f"{PAGES}/glm52-recipe.md",
                       f"{WIKI}/glm52-train.md", f"{WIKI}/glm52-notes.md"
                   },
                   sections={"hc", "nover", "glm5late", "glm52", "flash"},
                   blocks=set(),
                   amends={("serving-notes.md", "glm52-recipe")})
        self.assertIn(GLM52, plan["search_terms"])
        self.assertIn("GLM-5.2", plan["search_terms"])
        self.assertIn("glm52-v7x-ci", plan["search_terms"])

    def test_new_version_keeps_sibling_cards(self):
        plan = self.plan(mode="new_version",
                         family="glm",
                         model_id=GLM52,
                         siblings="keep")
        self.assertNotIn(f"{PAGES}/golden-config-glm-5-2-flash.md",
                         plan["remove_paths"])
        self.assertNotIn("glm52-flash-card", plan["remove_rows"])
        self.assertEqual(
            [b["config_id"] for b in plan["remove_golden_blocks"]],
            ["glm52f-v7x"], "the sibling's golden config is dated after")
        self.applied(plan)

    def test_new_family(self):
        plan = self.plan(mode="new_family", family="glm")
        self.check(
            plan,
            rows={
                "golden-config-glm-5-2", "golden-config-glm-5-2-flash",
                "golden-config-glm-5", "glm52-card", "kb-demo-glm52-train",
                "glm52-recipe", "kb-demo-glm52-notes", "glm-family-result",
                "glm52-hc", "glm52-hc-128k", "glm52-flash-card",
                "glm53-preview", "glm5-v6e-result", "glm52-card-alias"
            },
            paths={
                f"{PAGES}/golden-config-glm-5-2.md",
                f"{PAGES}/golden-config-glm-5-2-flash.md",
                f"{PAGES}/golden-config-glm-5.md", f"{PAGES}/glm52-card.md",
                f"{PAGES}/glm52-recipe.md", f"{WIKI}/glm52-train.md",
                f"{WIKI}/glm52-notes.md"
            },
            sections={"hc", "nover", "glm5", "glm5late", "glm52", "flash"},
            blocks=set(),
            amends={("serving-notes.md", "glm52-recipe")})

    def test_incremental(self):
        plan = self.plan(mode="incremental",
                         family="glm",
                         model_id=GLM52,
                         tpu_gen="tpu7x",
                         engine="vllm-torchtpu",
                         workload="8k/1k",
                         start_from="glm52-v7x-ci")
        self.check(plan,
                   rows={
                       "glm52-hc", "kb-demo-glm52-notes",
                       "kb-demo-glm52-train", "glm-family-result"
                   },
                   paths={f"{WIKI}/glm52-train.md", f"{WIKI}/glm52-notes.md"},
                   sections={"hc", "nover"},
                   blocks={"glm52-v7x-alt"})

    def test_new_tpu(self):
        plan = self.plan(mode="new_tpu",
                         family="glm",
                         model_id=GLM52,
                         tpu_gen="tpu7x")
        self.check(
            plan,
            rows={
                "glm52-recipe", "glm52-hc", "glm52-hc-128k",
                "kb-demo-glm52-notes", "kb-demo-glm52-train"
            },
            paths={
                f"{PAGES}/glm52-recipe.md", f"{WIKI}/glm52-train.md",
                f"{WIKI}/glm52-notes.md"
            },
            sections={"hc", "glm52"},
            blocks={"glm52-v7x-ci", "glm52-v7x-agentx", "glm52-v7x-alt"},
            amends={("serving-notes.md", "glm52-recipe"),
                    ("golden-config-glm-5-2.md", "glm52-recipe")})

    def test_new_workload(self):
        plan = self.plan(mode="new_workload",
                         family="glm",
                         model_id=GLM52,
                         workload="128k/1k")
        self.check(plan,
                   rows={"glm52-hc-128k"},
                   paths=set(),
                   sections=set(),
                   blocks=set())

    def test_none(self):
        plan = self.plan(mode="none")
        self.check(plan, set(), set(), set(), set())

    def replaced(self, plan):
        return ({s["start_line"]
                 for s in plan["replace_sections"]},
                {r["id"]
                 for r in plan["replace_rows"]})

    def test_generic_replacements_per_mode(self):
        bucket = self.lines["bucket"]
        for spec, sections, rows in (
            (dict(mode="new_version", family="glm",
                  model_id=GLM52), {bucket}, {"glm52-tips"}),
            (dict(mode="new_family", family="glm"), {bucket}, {"glm52-tips"}),
            (dict(mode="new_tpu",
                  family="glm",
                  model_id=GLM52,
                  tpu_gen="tpu7x"), {bucket}, {"glm52-tips"}),
            (dict(mode="new_tpu", family="glm", model_id=GLM52,
                  tpu_gen="v6e"), set(), set()),
            (dict(mode="new_workload",
                  family="glm",
                  model_id=GLM52,
                  workload="128k/1k"), set(), set()),
            (dict(mode="none"), set(), set()),
        ):
            with self.subTest(spec=spec):
                plan = self.plan(**spec)
                self.assertEqual(self.replaced(plan), (sections, rows))
                self.assertNotIn("glm52-tips", plan["remove_rows"])
                self.applied(plan)

    def test_a_generic_row_whose_page_goes_goes_too(self):
        plan = self.plan(mode="new_version", family="glm", model_id=GLM52)
        self.assertIn("glm52-card-alias", plan["remove_rows"])
        self.assertNotIn("glm52-card-alias", self.replaced(plan)[1])
        plan = self.plan(mode="new_tpu",
                         family="glm",
                         model_id=GLM52,
                         tpu_gen="tpu7x")
        self.assertNotIn("glm52-card-alias", plan["remove_rows"])

    def test_apply_swaps_in_the_generic_text(self):
        plan = self.plan(mode="new_version", family="glm", model_id=GLM52)
        (sec, ) = plan["replace_sections"]
        self.assertEqual(
            sec["generic"], "## Bucket rule\n\n"
            "Keep each decode step within the largest fused bucket.")
        self.assertIn("GLM-5.2 at decode cap 20", sec["specific"])
        root = self.applied(plan)
        notes = (root / PAGES / "serving-notes.md").read_text()
        self.assertIn(
            "\n\n## Bucket rule\n\nKeep each decode step within the "
            "largest fused bucket.\n\n## Related\n", notes)
        self.assertNotIn("decode cap 20", notes)
        self.assertNotIn("kb-scope",
                         notes.split("| Qwen3-32B")[1].split("\n", 1)[1])
        rows = {
            r["id"]: r
            for _, r in kb_blackout._read_rows(root)  # pylint: disable=protected-access
        }
        self.assertEqual(
            rows["glm52-tips"], {
                "id": "glm52-tips",
                "url": "https://example.com/tips",
                "prompt": "reference",
                "keywords": ["glm52-tips", "serving-tips"],
                "summary": "Serving tips: keep the decode cap in the bucket.",
                "note": "Measured on one deployment.",
            }, "only the fields generic names are swapped")
        manifest = kb_blackout.apply_plan(plan, self.copy())
        self.assertEqual(manifest["applied"]["sections_replaced"], 1)
        self.assertEqual(manifest["applied"]["rows_replaced"], 1)
        self.assertEqual(manifest["replace_rows"][0]["id"], "glm52-tips")

    def copy(self):
        root = self.tmp / f"copy-{len(list(self.tmp.iterdir()))}"
        shutil.copytree(self.pkg, root)
        return root

    def test_generic_text_that_names_a_held_out_model_fails_the_plan(self):
        page = self.pkg / PAGES / "serving-notes.md"
        page.write_text(page.read_text().replace(
            "Keep each decode step", "Keep each GLM 5.2 decode step"))
        with self.assertRaisesRegex(kb_blackout.BlackoutError,
                                    "names 'GLM 5.2'"):
            self.plan(mode="new_version", family="glm", model_id=GLM52)
        self.plan(mode="new_tpu",
                  family="glm",
                  model_id=GLM52,
                  tpu_gen="tpu7x")  # names no search term: GLM-5.2 stays
        rows = self.pkg / "data/tpu-knowledge-base/index/serving.jsonl"
        page.write_text(NOTES)
        rows.write_text(rows.read_text().replace("Serving tips:",
                                                 "glm-5.2-fp8 tips:"))
        with self.assertRaisesRegex(kb_blackout.BlackoutError,
                                    "row glm52-tips names"):
            self.plan(mode="new_family", family="glm")

    def test_a_changed_generic_part_is_stale(self):
        plan = self.plan(mode="new_version", family="glm", model_id=GLM52)
        root = self.copy()
        page = root / PAGES / "serving-notes.md"
        page.write_text(page.read_text().replace("largest fused bucket",
                                                 "largest bucket"))
        with self.assertRaisesRegex(kb_blackout.BlackoutError,
                                    "stale, the section's generic part"):
            kb_blackout.apply_plan(plan, root)
        root = self.copy()
        rows = root / "data/tpu-knowledge-base/index/serving.jsonl"
        rows.write_text("".join(
            ln for ln in rows.read_text().splitlines(keepends=True)
            if '"glm52-tips"' not in ln))
        with self.assertRaisesRegex(kb_blackout.BlackoutError,
                                    r"stale, rows not in .*glm52-tips"):
            kb_blackout.apply_plan(plan, root)

    def test_verify_checks_each_replacement(self):
        plan = self.plan(mode="new_version", family="glm", model_id=GLM52)
        root = self.applied(plan)
        page = root / PAGES / "serving-notes.md"
        page.write_text(page.read_text().replace(
            "Keep each decode step within the largest fused bucket.",
            "GLM-5.2 at decode cap 20 lost 28% (`index.py get glm52-recipe`).")
                        )
        rows = root / "data/tpu-knowledge-base/index/serving.jsonl"
        rows.write_text(rows.read_text().replace(
            "Serving tips: keep the decode cap in the bucket.", "changed"))
        checks = {f["check"] for f in kb_blackout.verify(plan, root, self.pkg)}
        self.assertTrue({"generic_missing", "specific_left", "replaced_row"}
                        <= checks, checks)

    def test_apply_edits_text_as_planned(self):
        plan = self.plan(mode="new_tpu",
                         family="glm",
                         model_id=GLM52,
                         tpu_gen="tpu7x")
        root = self.applied(plan)
        notes = (root / PAGES / "serving-notes.md").read_text()
        self.assertIn("Recipes: `index.py get generic-row`.", notes)
        self.assertNotIn("GLM-5.2 recipe:", notes)
        self.assertIn("Some text. More generic text.", notes)
        self.assertNotIn("## GLM-5.2 hill-climb", notes)
        self.assertIn("## GLM result of no stated version", notes)
        self.assertNotIn("\n\n\n", notes)
        self.assertIn("| GLM-5 on v6e |", notes)
        self.assertNotIn("| GLM-5.2 on tpu7x", notes)
        page = (root / PAGES / "golden-config-glm-5-2.md").read_text()
        self.assertIn("id: glm52-v6e", page)
        self.assertNotIn("glm52-v7x", page)
        self.assertNotIn("Notes on glm52-v7x-alt", page)
        self.assertIn("Notes on glm52-v6e", page)
        index = (root / PAGES / "golden-configs.md").read_text()
        self.assertIn("v6e 2x2 (4 chips): tpu-inference", index)
        self.assertNotIn("tpu7x 2x2 (4 chips): vllm-torchtpu |",
                         index.split(GLM52)[1].split("\n")[0])
        subjects = [
            json.loads(ln)
            for ln in (root / "data/tpu-knowledge-base/index/subjects.jsonl"
                       ).read_text().splitlines()
        ]
        self.assertEqual(subjects, [{
            "name": "glm-serving",
            "members": ["generic-row"],
            "note": "x"
        }])

    def test_sections_are_found_after_lines_move(self):
        plan = self.plan(mode="new_version", family="glm", model_id=GLM52)
        root = self.tmp / "moved"
        shutil.copytree(self.pkg, root)
        notes = root / PAGES / "serving-notes.md"
        notes.write_text(notes.read_text().replace(
            "---\n\n# Serving notes",
            "---\n\n<!-- added -->\n\n# Serving notes"))
        kb_blackout.apply_plan(plan, root)
        self.assertEqual(kb_blackout.verify(plan, root, self.pkg), [])
        # A section the plan names is gone.
        stale = self.tmp / "stale"
        shutil.copytree(self.pkg, stale)
        page = stale / PAGES / "serving-notes.md"
        page.write_text(page.read_text().replace(
            " <!-- kb-scope kind=measured_result model_ids=zai-org/GLM-5.2-FP8"
            " tpu_gen=tpu7x workload=8k/1k knowledge_date=2026-08-01 -->", ""))
        with self.assertRaisesRegex(kb_blackout.BlackoutError, "stale"):
            kb_blackout.apply_plan(plan, stale)

    def test_verify_reports_what_is_left(self):
        plan = self.plan(mode="new_version", family="glm", model_id=GLM52)
        root = self.tmp / "unapplied"
        shutil.copytree(self.pkg, root)
        out = io.StringIO()
        plan_path = self.tmp / "plan.json"
        plan_path.write_text(json.dumps(plan))
        with contextlib.redirect_stdout(out):
            rc = kb_blackout.main([
                "verify", "--plan",
                str(plan_path), "--root",
                str(root), "--package",
                str(self.pkg)
            ])
        self.assertEqual(rc, 1)
        checks = {f["check"] for f in json.loads(out.getvalue())["findings"]}
        self.assertTrue({
            "row", "path", "section", "row_scope", "generic_missing",
            "specific_left", "replaced_row"
        } <= checks, checks)

    def test_cli_plan_takes_json_or_yaml(self):
        for name, text in (("s.json",
                            json.dumps({
                                "mode": "new_family",
                                "family": "glm"
                            })), ("s.yaml",
                                  "kb_blackout:\n  mode: new_family\n"
                                  "  family: glm\n")):
            spec = self.tmp / name
            spec.write_text(text)
            out = self.tmp / f"{name}.plan.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = kb_blackout.main([
                    "plan", "--spec",
                    str(spec), "--package",
                    str(self.pkg), "--out",
                    str(out), "--hand-patches",
                    str(self.tmp / "none")
                ])
            self.assertEqual(rc, 0)
            plan = json.loads(out.read_text())
            self.assertEqual(plan["spec"]["family"], "glm")
            self.assertEqual(len(plan["digest"]), 64)

    def test_new_family_reports_mentions_in_kept_guides(self):
        plan = self.plan(mode="new_family", family="glm")
        self.assertTrue({"glm", "glm-5", "glm-5.2", "glm5.2"} <=
                        {t.lower()
                         for t in plan["search_terms"]})
        root = self.applied(plan)
        found = {(f["path"].rsplit("/", 1)[-1], f["term"])
                 for f in kb_blackout.verify(plan, root, self.pkg)
                 if f["check"] == "mention"}
        self.assertIn(("glm-guide.md", "GLM"), found)
        self.assertIn(("serving-notes.md", "GLM"), found)

    def test_verify_reports_an_untagged_mention(self):
        plan = self.plan(mode="new_version",
                         family="glm",
                         model_id=GLM52,
                         siblings="keep")
        root = self.copy()
        kb_blackout.apply_plan(plan, root)
        with (root / WIKI / "generic.md").open("a") as f:
            f.write("\nGLM-5.2 runs best at TP16.\n")
        (root / WIKI / "flash.md").write_text("GLM-5.2-Flash is kept.\n")
        mentions = [
            f for f in kb_blackout.verify(plan, root, self.pkg)
            if f["check"] == "mention"
        ]
        self.assertEqual(mentions, [{
            "check": "mention",
            "path": f"{WIKI}/generic.md",
            "line": 5,
            "term": "GLM-5.2"
        }])

    def test_verify_skips_code_names(self):
        plan = self.plan(mode="new_family", family="glm")
        root = self.copy()
        kb_blackout.apply_plan(plan, root)
        (root / WIKI / "code.md").write_text(
            "See [the model](https://example.com/glm5/model.py).\n"
            "Run `glm5_tp16.sh` from [here](models/glm5/README.md).\n"
            "- models/glm5/model.py and the glm5_moe class\n"
            "GLM-5 runs at TP16 (models/glm5/).\n")
        mentions = [
            (f["line"], f["term"])
            for f in kb_blackout.verify(plan, root, self.pkg)
            if f["check"] == "mention" and f["path"].endswith("/code.md")
        ]
        self.assertEqual(mentions, [(4, "GLM-5")])

    def test_version_level_terms_follow_siblings(self):
        drop = self.plan(mode="new_version", family="glm", model_id=GLM52)
        keep = self.plan(mode="new_version",
                         family="glm",
                         model_id=GLM52,
                         siblings="keep")
        self.assertIn(FLASH, drop["search_terms"])
        self.assertNotIn(FLASH, keep["search_terms"])
        self.assertNotIn("glm", drop["search_terms"])
        self.assertNotIn(GLM5, drop["search_terms"])

    def test_kept_url_rows_are_listed(self):
        plan = self.plan(mode="new_version", family="glm", model_id=GLM52)
        self.assertEqual(plan["url_rows_kept"],
                         [{
                             "id": "glm52-tips",
                             "url": "https://example.com/tips"
                         }])

    def test_apply_refuses_the_source_package_and_symlinks(self):
        plan = self.plan(mode="new_version", family="glm", model_id=GLM52)
        with self.assertRaisesRegex(kb_blackout.BlackoutError,
                                    "source package"):
            kb_blackout.apply_plan(plan, _PACKAGE)
        root = self.tmp / "linked"
        root.mkdir()
        (root / "data").symlink_to(self.copy() / "data")
        with self.assertRaisesRegex(kb_blackout.BlackoutError,
                                    "resolves outside"):
            kb_blackout.apply_plan(plan, root)

    def test_overlapping_sections_are_rejected(self):
        text = "a\nb\nc\nd\n"
        sec = [{"start_line": 1, "end_line": 3}]
        with self.assertRaisesRegex(kb_blackout.BlackoutError, "overlap"):
            kb_blackout.edit_file(text, sec, [], [], [{
                "start_line": 2,
                "end_line": 4,
                "generic": "g"
            }])
        self.assertEqual(kb_blackout.drop_lines("a\nb\nc", [(2, 2)]), "a\nc",
                         "no trailing newline the source did not have")

    def test_a_section_inside_a_removed_block_goes_with_it(self):
        page = self.pkg / PAGES / "golden-config-glm-5-2.md"
        text = page.read_text().replace(
            "Notes on glm52-v6e.\n",
            "<!-- kb-scope kind=measured_result model_ids=zai-org/GLM-5.2-FP8 "
            "-->\nNotes on glm52-v6e.\n<!-- kb-scope-generic\nNotes.\n-->\n"
            "<!-- /kb-scope -->\n")
        secs = kb_scope.find_sections(text)
        out = kb_blackout.edit_file(text, [], ["glm52-v6e"], [],
                                    [{
                                        "start_line": secs[0].start_line,
                                        "end_line": secs[0].end_line,
                                        "generic": secs[0].generic
                                    }])
        self.assertNotIn("Notes.", out)
        self.assertNotIn("glm52-v6e", out)

    def test_a_section_in_a_blocks_tail_ends_the_block(self):
        page = self.pkg / PAGES / "golden-config-glm-5-2.md"
        text = page.read_text().replace(
            "Notes on glm52-v6e.\n",
            "Notes on glm52-v6e.\n\n<!-- kb-scope kind=hc_outcome "
            "model_family=glm -->\nTail.\n\n## Which config\n\nRanking.\n"
            "<!-- kb-scope-generic\nNo ranking.\n-->\n<!-- /kb-scope -->\n")
        (sec, ) = kb_scope.find_sections(text)
        out = kb_blackout.edit_file(text, [], ["glm52-v6e"], [],
                                    [{
                                        "start_line": sec.start_line,
                                        "end_line": sec.end_line,
                                        "generic": sec.generic
                                    }])
        self.assertNotIn("Notes on glm52-v6e", out)
        self.assertIn("No ranking.", out)
        self.assertNotIn("Ranking.", out)

    def test_verify_checks_links_in_every_link_tree(self):
        plan = self.plan(mode="new_version", family="glm", model_id=GLM52)
        root = self.copy()
        kb_blackout.apply_plan(plan, root)
        (root / "references" /
         "r.md").write_text("See `index.py get glm52-recipe`.\n")
        self.assertIn(
            {
                "check": "link",
                "path": "references/r.md",
                "line": 1,
                "link": "glm52-recipe"
            }, kb_blackout.verify(plan, root, self.pkg))

    def test_cli_warns_about_code_knowledge(self):
        (self.pkg / "references" / "skill.md").write_text("GLM-5.2 notes.\n")
        spec = self.tmp / "s.json"
        spec.write_text(
            json.dumps({
                "mode": "new_version",
                "family": "glm",
                "model_id": GLM52
            }))
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            rc = kb_blackout.main([
                "plan", "--spec",
                str(spec), "--package",
                str(self.pkg), "--out",
                str(self.tmp / "p.json"), "--hand-patches",
                str(self.tmp / "none")
            ])
        self.assertEqual(rc, 0)
        self.assertIn("warning: 1 file(s) outside the knowledge base",
                      err.getvalue())

    def test_a_missing_default_hand_patch_root_is_an_error(self):
        with self.assertRaisesRegex(kb_blackout.BlackoutError,
                                    "--hand-patches"):
            kb_blackout.build_plan({"mode": "none"}, self.pkg)

    def test_a_malformed_json_input_exits_2(self):
        bad = self.tmp / "bad.json"
        bad.write_text("{not json")
        spec = self.tmp / "bad.yaml"
        spec.write_text("mode: [unclosed\n")
        for argv in (
            ["apply", "--plan",
             str(bad), "--root",
             str(self.pkg)],
            ["verify", "--plan",
             str(bad), "--root",
             str(self.pkg)],
            ["plan", "--spec",
             str(spec), "--out",
             str(self.tmp / "o.json")],
        ):
            with self.subTest(cmd=argv[0]), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(kb_blackout.main(argv), 2)
                self.assertIn("kb_blackout:", err.getvalue())
        plan = self.plan(mode="new_version", family="glm", model_id=GLM52)
        root = self.copy()
        with (root / PAGES.replace("pages", "index") /
              "serving.jsonl").open("a") as f:
            f.write("{broken\n")
        with self.assertRaisesRegex(kb_blackout.BlackoutError,
                                    r"serving\.jsonl:\d+"):
            kb_blackout.apply_plan(plan, root)

    def test_a_link_to_a_keyword_the_generic_drops_is_amended(self):
        index = self.pkg / "data/tpu-knowledge-base/index/serving.jsonl"
        rows = [json.loads(ln) for ln in index.read_text().splitlines()]
        for row in rows:
            if row["id"] == "glm52-tips":
                row["keywords"] = ["glm52-tips", "glm52-cap16"]
        index.write_text("".join(json.dumps(r) + "\n" for r in rows))
        (self.pkg / PAGES / "tips-links.md").write_text(
            "# Tips\n\n- Cap: `index.py get glm52-cap16`.\n"
            "- Tips: `index.py get serving-tips`.\n")
        for spec in (dict(mode="new_version", family="glm", model_id=GLM52),
                     dict(mode="new_tpu",
                          family="glm",
                          model_id=GLM52,
                          tpu_gen="tpu7x")):
            with self.subTest(mode=spec["mode"]):
                plan = self.plan(**spec)
                self.assertIn("glm52-tips", self.replaced(plan)[1])
                self.assertIn(
                    {
                        "path": f"{PAGES}/tips-links.md",
                        "link": "glm52-cap16"
                    }, plan["amends"])
                self.assertNotIn("serving-tips",
                                 {a.get("link")
                                  for a in plan["amends"]})
                root = self.applied(plan)
                self.assertEqual(
                    (root / PAGES / "tips-links.md").read_text(),
                    "# Tips\n\n- Tips: `index.py get serving-tips`.\n")

    def test_a_link_the_amend_rules_cannot_drop_fails_the_plan(self):
        (self.pkg / PAGES / "cli.md").write_text(
            "# CLI\n\nRun `python3 index.py get glm52-recipe --raw`.\n")
        with self.assertRaisesRegex(kb_blackout.BlackoutError,
                                    "cannot drop .*glm52-recipe"):
            self.plan(mode="new_version", family="glm", model_id=GLM52)

    def test_apply_skips_an_amend_only_file_the_root_lacks(self):
        (self.pkg / "references" / "tool.md").write_text(
            "# Tool\n\n- Recipe: `index.py get glm52-recipe`.\n- Keep.\n")
        plan = self.plan(mode="new_version", family="glm", model_id=GLM52)
        self.assertIn({
            "path": "references/tool.md",
            "link": "glm52-recipe"
        }, plan["amends"])
        root = self.copy()
        (root / "references" / "tool.md").unlink()
        manifest = kb_blackout.apply_plan(plan, root)
        self.assertEqual(manifest["applied"]["amend_only_files_absent"], 1)
        self.assertEqual(kb_blackout.verify(plan, root, self.pkg), [])
        root = self.copy()
        (root / PAGES / "serving-notes.md").unlink()
        with self.assertRaisesRegex(kb_blackout.BlackoutError, "stale"):
            kb_blackout.apply_plan(plan, root)

    def test_the_digest_follows_spec_and_content(self):
        a = self.plan(mode="new_family", family="glm")["digest"]
        self.assertEqual(a,
                         self.plan(mode="new_family", family="glm")["digest"])
        self.assertNotEqual(
            a,
            self.plan(mode="new_version", family="glm",
                      model_id=GLM52)["digest"])
        (self.pkg / PAGES / "glm-guide.md").write_text("changed\n")
        self.assertNotEqual(
            a,
            self.plan(mode="new_family", family="glm")["digest"])

    def test_apply_writes_only_data_and_references(self):
        plan = self.plan(mode="none")
        plan["remove_paths"] = ["scripts/tpu-knowledge-base/kb_blackout.py"]
        with self.assertRaisesRegex(kb_blackout.BlackoutError, "only under"):
            kb_blackout.apply_plan(plan, self.pkg)


class HandPatchTest(unittest.TestCase):

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.pkg = build_fixture(self.tmp / "package")
        self.patches = self.tmp / "eval" / "kb-blackout"

    def patch(self, target, expires="2099-01-01", applies=None):
        d = self.patches / "glm-notes"
        (d / PAGES).mkdir(parents=True, exist_ok=True)
        (d / "patch.json").write_text(
            json.dumps({
                "owner": "fixture",
                "expires": expires,
                "reason": "untaggable",
                "applies_to": applies or {
                    "mode": "new_version"
                }
            }))
        (d / PAGES / "glm-guide.md.edits.json").write_text(
            json.dumps(
                {"edits": [{
                    "target": target,
                    "replacement": "Edited."
                }]}))

    def plan(self):
        return kb_blackout.build_plan(
            {
                "mode": "new_version",
                "family": "glm",
                "model_id": GLM52
            },
            self.pkg,
            today=datetime.date(2026, 12, 2))

    def test_default_root_is_eval_beside_the_package(self):
        self.patch("Generic.")
        plan = self.plan()
        self.assertEqual([e["patch"] for e in plan["hand_edits"]],
                         ["glm-notes"])
        root = self.tmp / "root"
        shutil.copytree(self.pkg, root)
        manifest = kb_blackout.apply_plan(plan, root)
        self.assertEqual(manifest["applied"]["hand_edits_applied"], 1)
        self.assertIn("Edited.", (root / PAGES / "glm-guide.md").read_text())

    def test_a_stale_edit_fails_loudly(self):
        self.patch("text that is not on the page")
        with self.assertRaisesRegex(kb_blackout.BlackoutError, "stale"):
            self.plan()

    def test_an_edit_gone_by_apply_time_fails_loudly(self):
        self.patch("Generic.")
        plan = self.plan()
        root = self.tmp / "root"
        shutil.copytree(self.pkg, root)
        (root / PAGES / "glm-guide.md").write_text("rewritten\n")
        with self.assertRaisesRegex(kb_blackout.BlackoutError, "stale"):
            kb_blackout.apply_plan(plan, root)

    def test_an_edit_inside_a_cut_section_fails_the_plan(self):
        d = self.patches / "glm-notes"
        (d / PAGES).mkdir(parents=True)
        (d / "patch.json").write_text(
            json.dumps({
                "owner": "fixture",
                "expires": "2099-01-01",
                "applies_to": {
                    "mode": "new_version"
                }
            }))
        (d / PAGES / "serving-notes.md.edits.json").write_text(
            json.dumps([{
                "target": "TP16 won.",
                "replacement": "Edited."
            }]))
        with self.assertRaisesRegex(kb_blackout.BlackoutError,
                                    "stale, target text not found after"):
            self.plan()

    def test_the_digest_does_not_depend_on_the_checkout_path(self):
        self.patch("Generic.")
        a = self.plan()["digest"]
        moved = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, moved)
        shutil.copytree(self.tmp, moved / "elsewhere")
        b = kb_blackout.build_plan(
            {
                "mode": "new_version",
                "family": "glm",
                "model_id": GLM52
            },
            moved / "elsewhere" / "package",
            today=datetime.date(2026, 12, 2))["digest"]
        self.assertEqual(a, b)
        (moved / "elsewhere" / "eval" / "kb-blackout" / "glm-notes" /
         "patch.json").write_text(
             json.dumps({
                 "owner": "fixture2",
                 "expires": "2099-01-01",
                 "applies_to": {
                     "mode": "new_version"
                 }
             }))
        self.assertNotEqual(
            a,
            kb_blackout.build_plan(
                {
                    "mode": "new_version",
                    "family": "glm",
                    "model_id": GLM52
                },
                moved / "elsewhere" / "package",
                today=datetime.date(2026, 12, 2))["digest"])

    def test_a_malformed_patch_file_fails_the_plan(self):
        self.patch("Generic.")
        (self.patches / "glm-notes" / "patch.json").write_text("{x")
        with self.assertRaisesRegex(kb_blackout.BlackoutError,
                                    "patch.json: not JSON"):
            self.plan()
        self.patch("Generic.")
        (self.patches / "glm-notes" / PAGES /
         "glm-guide.md.edits.json").write_text("[")
        with self.assertRaisesRegex(kb_blackout.BlackoutError,
                                    "edits.json: not JSON"):
            self.plan()

    def test_an_expired_patch_fails(self):
        self.patch("Generic.", expires="2026-11-30")
        with self.assertRaisesRegex(kb_blackout.BlackoutError, "expired"):
            self.plan()

    def test_a_patch_for_another_spec_is_skipped(self):
        self.patch("missing", applies={"mode": "new_tpu"})
        self.assertNotIn("hand_edits", self.plan())


class AmendTest(unittest.TestCase):

    def test_md_link_forms(self):
        h = "doc/gone.md"
        for before, after in (
            ("- [gone](doc/gone.md)\n- Keep.\n", "- Keep.\n"),
            ("- Related: [gone](doc/gone.md), [g2](doc/gone.md).\n- K.\n",
             "- K.\n"),
            ("See [a](a.md), [gone](doc/gone.md) and [b](b.md).\n",
             "See [a](a.md) and [b](b.md).\n"),
            ("See [a](a.md), [b](b.md), [gone](doc/gone.md) and\n"
             "[c](c.md).\n", "See [a](a.md), [b](b.md) and\n[c](c.md).\n"),
            ("See [a](a.md) and\n[gone](doc/gone.md).\n", "See [a](a.md).\n"),
            ("Use it (see [gone](doc/gone.md)) now.\n", "Use it now.\n"),
            ("The [gone page](doc/gone.md) says so.\n",
             "The gone page says so.\n"),
            ("| a | [gone](doc/gone.md), [b](b.md) |\n",
             "| a | [b](b.md) |\n"),
            ("- [a](a.md)\n- [gone](doc/gone.md#x)\n", "- [a](a.md)\n"),
        ):
            with self.subTest(before=before):
                href = re.search(r"\]\((doc/gone\.md[^)]*)\)", before).group(1)
                self.assertEqual(kb_blackout.amend_md_link(before, href),
                                 after)
        self.assertEqual(kb_blackout.md_target("w/x/y.md", "../doc/gone.md#a"),
                         "w/doc/gone.md")
        for href in ("https://a/b.md", "#anchor", "/abs.md"):
            self.assertIsNone(kb_blackout.md_target("w/y.md", href))

    def test_plan_drops_markdown_links_to_removed_pages(self):
        tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        pkg = build_fixture(tmp / "package")
        (pkg / WIKI / "generic.md").write_text(
            "# Generic\n\n`index.py get generic-row`\n\n"
            "- [glm52-train](glm52-train.md)\n"
            "- Notes: [notes](./glm52-notes.md), [train](glm52-train.md).\n"
            "- Kept: [generic](generic.md).\n\n"
            "The [training page](glm52-train.md#outcomes) has outcomes.\n")
        plan = kb_blackout.build_plan(
            {
                "mode": "new_version",
                "family": "glm",
                "model_id": GLM52
            }, pkg, tmp / "no-patches")
        md = {(a["path"], a["md_link"])
              for a in plan["amends"] if "md_link" in a}
        self.assertEqual(
            md, {(f"{WIKI}/generic.md", "glm52-train.md"),
                 (f"{WIKI}/generic.md", "./glm52-notes.md"),
                 (f"{WIKI}/generic.md", "glm52-train.md#outcomes")})
        root = tmp / "root"
        shutil.copytree(pkg, root)
        kb_blackout.apply_plan(plan, root)
        self.assertEqual(kb_blackout.verify(plan, root, pkg), [])
        self.assertEqual(kb_blackout.dangling_md_links(root), [])
        self.assertEqual((root / WIKI / "generic.md").read_text(),
                         "# Generic\n\n`index.py get generic-row`\n\n"
                         "- Kept: [generic](generic.md).\n\n"
                         "The training page has outcomes.\n")

    def test_forms(self):
        k = "gone"
        for before, after in (
            ("- Recipe: `index.py get gone`.\n- Keep.\n", "- Keep.\n"),
            ("- Recipe: `index.py get gone`\n  (`x.sh`).\n- Keep.\n",
             "- Keep.\n"),
            ("A: `index.py get a`, `index.py get gone`, `index.py get b`.\n",
             "A: `index.py get a`, `index.py get b`.\n"),
            ("A: `index.py get gone` (`x`), `index.py get b`.\n",
             "A: `index.py get b`.\n"),
            ("Use it (`index.py get gone`) now.\n", "Use it now.\n"),
            ("One. See `index.py get gone` for more. Two.\n", "One. Two.\n"),
            ("See `index.py get gone` for more. Two.\n", "Two.\n"),
            ("| a | see `index.py get gone` |\n", "| a |  |\n"),
            ("- Keep `index.py get a` and `index.py get gone`.\n",
             "- Keep `index.py get a`.\n"),
            ("One. See `index.py get gone` - the flags. Two.\n",
             "One. Two.\n"),
            ("- One. See `index.py get gone` * here.\n- Two.\n",
             "- One.\n- Two.\n"),
            ("Use it (<code>index.py get gone</code>) now.\n",
             "Use it now.\n"),
            ("  <li><b>Parity:</b> see Precision (<code>index.py get gone"
             "</code>).</li>\n", "  <li><b>Parity:</b> see Precision.</li>\n"),
            ("One. See index.py get gone for more. Two.\n", "One. Two.\n"),
            ("A: `index.py get a` and index.py get gone\n",
             "A: `index.py get a`\n"),
            ("```\nindex.py get gone\n```\n", "```\nindex.py get gone\n```\n"),
            ("Run `python3 index.py get gone`.\n",
             "Run `python3 index.py get gone`.\n"),
        ):
            with self.subTest(before=before):
                self.assertEqual(kb_blackout.amend_text(before, k), after)
        self.assertTrue(
            kb_blackout.links_to("<code>index.py get gone</code>", k))
        self.assertFalse(kb_blackout.links_to("`index.py get gone-2`", k))

    def test_code_links_on_a_shipped_page(self):
        key = "torch-tpu-precision-management"
        page = _PACKAGE / PAGES / "numerical_stability_and_nans.md"
        text = page.read_text()
        self.assertIn(f"<code>index.py get {key}</code>", text)
        out = kb_blackout.amend_text(text, key)
        self.assertFalse(kb_blackout.links_to(out, key))
        self.assertEqual(len(out.splitlines()), len(text.splitlines()))


class ShippedPackageTest(unittest.TestCase):
    """GLM-5.2 as a new version, planned on the shipped package."""

    @classmethod
    def setUpClass(cls):
        cls.plan = kb_blackout.build_plan(
            {
                "mode": "new_version",
                "family": "glm",
                "model_id": GLM52,
                "tpu_gen": "tpu7x",
                "engine": "vllm-torchtpu"
            }, _PACKAGE)

    def test_the_plan_holds_the_glm52_content(self):
        plan = self.plan
        self.assertIn(f"{PAGES}/golden-config-glm-5-2.md",
                      plan["remove_paths"])
        self.assertIn("golden-config-glm-5-2", plan["remove_rows"])
        self.assertIn("vllm-torchtpu-v7x-recipes", plan["remove_rows"])
        self.assertTrue({
            "vllm-torchtpu-model-support",
            "vllm-torchtpu-supported-models-upstream",
            "vllm-serving-heuristics", "vllm-torchtpu-serving-hillclimb"
        } <= {r["id"]
              for r in plan["replace_rows"]})
        paths = {
            s["path"].rsplit("/", 1)[-1]
            for s in plan["replace_sections"]
        }
        self.assertTrue({
            "vllm-serving-heuristics.md", "vllm-torchtpu-model-support.md",
            "vllm-torchtpu-serving-hillclimb.md"
        } <= paths)
        self.assertIn(GLM52, plan["search_terms"])
        for gone in plan["remove_paths"]:
            self.assertTrue((_PACKAGE / gone).is_file(), gone)

    def test_apply_on_a_copy_leaves_no_glm52_and_keeps_the_rules(self):
        tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        root = tmp / "package"
        for tree in ("data", "references"):
            shutil.copytree(_PACKAGE / tree, root / tree)
        kb_blackout.apply_plan(self.plan, root)
        self.assertEqual(kb_blackout.verify(self.plan, root, _PACKAGE), [])
        self.assertEqual(link_errors(root), [])
        self.assertEqual(md_link_errors(root), [])
        glm52 = re.compile(r"glm[-_ ]?5\.2", re.I)
        left = [
            p.relative_to(root).as_posix()
            for p in sorted((root / "data").rglob("*")) if p.is_file()
            and glm52.search(p.read_bytes().decode("utf-8", "ignore"))
        ]
        self.assertEqual(left, [], "GLM-5.2 left under data/")
        page = (root / PAGES /
                "vllm-torchtpu-serving-hillclimb.md").read_text("utf-8")
        self.assertNotIn("kb-scope", page)
        for kept in (
                "## 1. Asymmetric P/D DCP (1P1D, `tpu7x`)",
                "Rule: to lower DCP for decode, change `DECODE_DCP_SIZE` only",
                "`TPU_KV_STRIPED_LAYOUT=0`",
                "## 2. Fused TP MoE decode kernel cap",
                "Rule: under TP MoE, keep `cap x (1 + speculative tokens)`",
                "## 3. 1P1D leg-bottleneck gating",
                "## 4. Equal-time `aiperf` early stopping",
                "On 15 finished full-hour P/D runs (105 pairs)",
                "Rule (same concurrency and chip count)",
                "## 6. XLA VMEM OOM gate",
                "| Disaggregated P/D | `24` E2E runs |",
                "| Single-host | `17` E2E runs |",
        ):
            self.assertIn(kept, page)
        # Measured outcomes and the measured deployment's layout are gone.
        for gone in ("11.89M", "PREFILL_DCP_SIZE=16 DECODE_DCP_SIZE=8",
                     "438 us", "175 us", "-28%", "-24.8%", "-23.3%",
                     "TP16 per-rank", "2x 2x2x2", "two `2x2x2` slices",
                     "c=32..96", "cap `16` with 3 speculative tokens"):
            self.assertNotIn(gone, page)
        rows = {
            r["id"]: r
            for _, r in kb_blackout._read_rows(root)  # pylint: disable=protected-access
        }
        hc = rows["vllm-torchtpu-serving-hillclimb"]
        self.assertNotIn("scope", hc)
        self.assertIn("disaggregated 1P1D", hc["summary"])
        for gone in ("438 us", "-28%", "PREFILL_DCP_SIZE=16"):
            self.assertNotIn(gone, hc["summary"])
        gc = kb_scope.golden_configs()
        with kb_blackout._golden_root(root):  # pylint: disable=protected-access
            self.assertEqual(gc.check_all(), [])


# A bare GLM version name in prose (`GLM-5`, `GLM 4.7`), outside code spans.
BARE_GLM = re.compile(r"(?<![\w./-])glm[-_ ]?\d+(?:\.\d+)?(?![\w.])", re.I)


def bare_glm_left(root: pathlib.Path) -> list[str]:
    """`path:line` of every bare GLM version name left in the markdown and
    index rows under `root`'s data/, code spans and scope tags aside."""
    out = []
    for p in sorted((root / "data").rglob("*")):
        if not p.is_file() or p.suffix not in (".md", ".jsonl"):
            continue
        rel = p.relative_to(root).as_posix()
        for n, line in enumerate(p.read_text("utf-8").splitlines(), 1):
            if p.suffix == ".jsonl" and line.strip():
                row = json.loads(line)
                line = json.dumps({
                    k: v
                    for k, v in row.items() if k not in ("scope", "generic")
                })
            line = re.sub(r"`[^`]*`", "", kb_scope.OPEN.sub("", line))
            if BARE_GLM.search(line):
                out.append(f"{rel}:{n}")
    return out


class ShippedGlmNewFamilyTest(unittest.TestCase):
    """The whole GLM family held out, on the shipped package."""

    def test_no_glm_version_is_left_in_prose(self):
        plan = kb_blackout.build_plan({
            "mode": "new_family",
            "family": "glm"
        }, _PACKAGE)
        tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        root = tmp / "package"
        for tree in ("data", "references"):
            shutil.copytree(_PACKAGE / tree, root / tree)
        kb_blackout.apply_plan(plan, root)
        self.assertEqual(kb_blackout.verify(plan, root, _PACKAGE), [])
        self.assertEqual(bare_glm_left(root), [])
        page = (root / WIKI.replace("demo", "torchtitan") / "doc-concepts" /
                "transformers-modeling-backend.md").read_text("utf-8")
        self.assertIn("| DSA models | MLA + DSA | no | yes | no |", page)


def _staged(test, plan) -> pathlib.Path:
    """`plan` applied to a copy of the shipped package; verified and linted."""
    tmp = pathlib.Path(tempfile.mkdtemp())
    test.addCleanup(shutil.rmtree, tmp)
    root = tmp / "package"
    for tree in ("data", "references"):
        shutil.copytree(_PACKAGE / tree, root / tree)
    kb_blackout.apply_plan(plan, root)
    findings = kb_blackout.verify(plan, root, _PACKAGE)
    test.assertEqual(findings, [])
    test.assertEqual(link_errors(root), [])
    test.assertEqual(md_link_errors(root), [])
    gc = kb_scope.golden_configs()
    with kb_blackout._golden_root(root):  # pylint: disable=protected-access
        test.assertEqual(gc.check_all(), [])
    return root


def _mentions(root: pathlib.Path, pattern: re.Pattern) -> dict[str, set]:
    """Text files under data/ (code-symbol catalogs aside) naming `pattern`:
    the files verify searches. Raw upstream captures (`raw/docs/*.html`) are
    verbatim sources, not served text, and cannot carry tags."""
    found = {}
    for p in sorted((root / "data").rglob("*")):
        rel = p.relative_to(root).as_posix()
        if (not p.is_file() or "/catalog/" in rel
                or p.suffix not in kb_blackout.MENTION_TEXT):
            continue
        hits = set(pattern.findall(p.read_bytes().decode("utf-8", "ignore")))
        if hits:
            found[rel] = hits
    return found


def _bare(family: str, version: str) -> re.Pattern:
    """`family` and `version` written as a bare name ("Qwen3.5", "Qwen 3.5",
    "Gemma-4"), which no registry name or alias matches. Code paths, code
    spans and identifiers (`models/qwen3_5/`, `qwen3_8b`) are not names, and
    neither is a size ("Gemma 7B")."""
    return re.compile(
        rf"(?<![/\w`]){family}[- ]?{version}(?![\w/`]|[.\d]*b\b)", re.I)


QWEN35 = "Qwen/Qwen3.5-397B-A17B-FP8"


class ShippedQwenNewVersionTest(unittest.TestCase):
    """Qwen3.5-397B as a new version, planned on the shipped package."""

    @classmethod
    def setUpClass(cls):
        cls.plan = kb_blackout.build_plan(
            {
                "mode": "new_version",
                "family": "qwen",
                "model_id": QWEN35,
                "tpu_gen": "tpu7x"
            }, _PACKAGE)

    def test_the_plan_holds_the_qwen35_content(self):
        plan = self.plan
        for stem in ("qwen3-5-397b-a17b", "qwen3-5-35b-a3b", "qwen3-8-27b"):
            self.assertIn(f"{PAGES}/golden-config-{stem}.md",
                          plan["remove_paths"])
        for kept in ("qwen3-32b", "qwen3-coder-480b-a35b", "glm-5-2"):
            self.assertNotIn(f"{PAGES}/golden-config-{kept}.md",
                             plan["remove_paths"])
        self.assertTrue({
            "vllm-torchtpu-serving-hillclimb",
            "vllm-torchtpu-mesh-constraints", "vllm-tp-dp-plan",
            "vllm-torchtpu-model-support"
        } <= {r["id"]
              for r in plan["replace_rows"]})

    def test_apply_leaves_no_qwen35_397b_and_keeps_the_rules(self):
        root = _staged(self, self.plan)
        left = _mentions(root, re.compile(r"qwen[-_ ]?3[._-]?5[-_ ]?397b",
                                          re.I))
        self.assertEqual(left, {}, "Qwen3.5-397B left under data/")
        # Siblings drop: the whole 3.5 version and the newer ones are held
        # out, so a bare "Qwen3.5" or "Qwen 3.8" may not be left either.
        self.assertEqual(_mentions(root, _bare("qwen", r"3\.[5-9]")), {})
        hc = (root / PAGES /
              "vllm-torchtpu-serving-hillclimb.md").read_text("utf-8")
        for kept in (
                "## 2. Fused TP MoE decode kernel cap",
                "Rule: under TP MoE, keep `cap x (1 + speculative tokens)`",
                "| Single-host | `17` E2E runs |"):
            self.assertIn(kept, hc)
        mesh = (root / PAGES /
                "vllm-torchtpu-mesh-constraints.md").read_text("utf-8")
        self.assertNotIn("kb-scope", mesh)
        for kept in (
                "## TP 1 on tpu7x: no single-device layout",
                "## Gated DeltaNet v3 block size (seen on specific images; fixed in v0.34.0)",
                "## Data-parallel replicas hang on first requests"):
            self.assertIn(kept, mesh)
        self.assertTrue(
            (root / PAGES / "golden-config-qwen3-32b.md").is_file())


class ShippedQwenIncrementalTest(unittest.TestCase):
    """Qwen3.5-397B incremental from its TP1 x DP8 CI config."""

    START = "q35-397b-tpu7x4-vtt-tp1dp8ep-ci"

    @classmethod
    def setUpClass(cls):
        cls.plan = kb_blackout.build_plan(
            {
                "mode": "incremental",
                "family": "qwen",
                "model_id": QWEN35,
                "tpu_gen": "tpu7x",
                "start_from": cls.START
            }, _PACKAGE)

    def test_only_the_start_config_is_served(self):
        blocks = {b["config_id"] for b in self.plan["remove_golden_blocks"]}
        self.assertEqual(
            blocks, {
                "q35-397b-tpu7x4-vtt-tp2dp4ep-ci",
                "q35-397b-tpu7x4-vtt-tp8ep-ci",
                "q35-397b-tpu7x4-tpuinf-tp8ep-dpattn",
                "q35-397b-tpu7x4-vtt-tp8ep-recipe"
            })
        self.assertEqual(self.plan["remove_paths"], [])
        root = _staged(self, self.plan)
        page = (root / PAGES /
                "golden-config-qwen3-5-397b-a17b.md").read_text("utf-8")
        self.assertIn(f"id: {self.START}", page)
        self.assertNotIn("kb-scope", page)
        for gone in blocks | {
                "## Which config for which use case",
                "## Third-party reference: InferenceX", "InferenceX results",
                "from the InferenceX API", "output_tput_per_gpu"
        }:
            self.assertNotIn(gone, page)
        hc = (root / PAGES /
              "vllm-torchtpu-serving-hillclimb.md").read_text("utf-8")
        self.assertNotIn("Qwen3.5", hc)
        self.assertIn("| Single-host | `17` E2E runs |", hc)
        # Other models' configs stay.
        self.assertIn("id: q3-32b-v6e4-tpuinf-tp4-bf16",
                      (root / PAGES /
                       "golden-config-qwen3-32b.md").read_text("utf-8"))


class ShippedQwenNewFamilyTest(unittest.TestCase):
    """The whole Qwen family held out."""

    def test_no_qwen_model_is_left(self):
        plan = kb_blackout.build_plan({
            "mode": "new_family",
            "family": "qwen"
        }, _PACKAGE)
        stems = {
            p.rsplit("/", 1)[-1]
            for p in plan["remove_paths"] if p.startswith(PAGES)
        }
        self.assertEqual(
            stems, {
                f"golden-config-{s}.md"
                for s in ("qwen3-235b-a22b", "qwen3-30b-a3b", "qwen3-32b",
                          "qwen3-5-27b", "qwen3-5-35b-a3b",
                          "qwen3-5-397b-a17b", "qwen3-6-27b", "qwen3-8-27b",
                          "qwen3-coder-30b-a3b", "qwen3-coder-480b-a35b",
                          "qwen3-next-80b-a3b")
            }
            | {p.rsplit("/", 1)[-1]
               for p in _arch_spec("qwen3-5-397b-a17b")})
        root = _staged(self, plan)
        # Nor a bare family-version name ("Qwen3", "Qwen 3.5", "Qwen-2.5")
        # in prose. Code names (`qwen3_8b`, `models/qwen3/`) are model
        # knowledge in code (D6) and stay.
        self.assertEqual(_mentions(root, _bare("qwen", r"\d(?:\.\d)?")), {})
        self.assertTrue((root / PAGES / "golden-config-glm-5-2.md").is_file())


G26 = "google/gemma-4-26B-A4B-it"
_G4_31B = re.compile(r"gemma[-_ ]?4[-_ ]?31b", re.I)
_G4_26B = re.compile(r"gemma[-_ ]?4[-_ ]?26b", re.I)


class ShippedGemmaNewVersionTest(unittest.TestCase):
    """Gemma-4-26B-A4B as a new version, with siblings dropped or kept."""

    def plan(self, siblings):
        return kb_blackout.build_plan(
            {
                "mode": "new_version",
                "family": "gemma",
                "model_id": G26,
                "siblings": siblings
            }, _PACKAGE)

    def test_siblings_drop_removes_the_31b_too(self):
        plan = self.plan("drop")
        for stem in ("golden-config-gemma-4-26b-a4b",
                     "golden-config-gemma-4-31b", "gemma-4-serving"):
            self.assertIn(f"{PAGES}/{stem}.md", plan["remove_paths"])
        root = _staged(self, plan)
        self.assertEqual(_mentions(root, _G4_26B), {})
        self.assertEqual(_mentions(root, _G4_31B), {})
        # Siblings drop holds out the whole version: no bare "Gemma-4" or
        # "Gemma 4" either.
        self.assertEqual(_mentions(root, _bare("gemma", "4")), {})
        page = (root / PAGES / "fp8-kv-cache-rpa.md").read_text("utf-8")
        self.assertIn("roughly doubled the KV capacity per replica", page)
        for gone in ("35.2%", "TP=4 x DP=2", "77,213"):
            self.assertNotIn(gone, page)
        plan_page = (root / PAGES / "vllm-tp-dp-plan.md").read_text("utf-8")
        self.assertIn(
            "| Point (input/output, concurrency) | Mistral-Small-24B "
            "TP 4 x DP 2 | TP 2 x DP 4 |", plan_page)
        self.assertNotIn("2443", plan_page)

    def test_siblings_keep_keeps_the_31b_page_and_architecture(self):
        plan = self.plan("keep")
        self.assertEqual(set(plan["remove_paths"]),
                         {f"{PAGES}/golden-config-gemma-4-26b-a4b.md"}
                         | _arch_spec("gemma-4-26b-a4b"))
        self.assertEqual(
            {b["config_id"]
             for b in plan["remove_golden_blocks"]},
            {
                "g4-31b-tpu7x4-vtt-fp8-tp2dp4-mm",
                "g4-31b-tpu7x4-tpuinf-tp2dp4-qwixfp8", "g4-31b-v6e8-tpuinf-tp8"
            })
        root = _staged(self, plan)
        self.assertEqual(_mentions(root, _G4_26B), {})
        page = (root / PAGES /
                "golden-config-gemma-4-31b.md").read_text("utf-8")
        self.assertIn("hf_id: google/gemma-4-31B-it", page)
        self.assertIn("layer_mix: {sliding_attention: 50, full_attention: 10}",
                      page)
        for gone in ("Only the CI config has measured numbers",
                     "only one config has numbers", "kb-scope"):
            self.assertNotIn(gone, page)
        serving = (root / PAGES / "gemma-4-serving.md").read_text("utf-8")
        self.assertIn("## The attention layout", serving)
        self.assertNotIn("## Observed", serving)
        self.assertNotIn("175 of 179", serving)


class ShippedGemmaNewFamilyTest(unittest.TestCase):
    """The whole Gemma family held out."""

    def test_no_gemma_model_is_left(self):
        plan = kb_blackout.build_plan({
            "mode": "new_family",
            "family": "gemma"
        }, _PACKAGE)
        root = _staged(self, plan)
        self.assertEqual(
            _mentions(root, kb_scope.mention_pattern(plan["search_terms"])),
            {})
        # Gemma-3-27B has no registry page; its tagged results go too.
        left = _mentions(root, re.compile(r"gemma[-_ ]?3[-_ ]?27b", re.I))
        self.assertEqual(left, {})
        # Nor a bare family-version name ("Gemma-4", "Gemma 3", "Gemma 2").
        self.assertEqual(_mentions(root, _bare("gemma", r"\d")), {})
        self.assertTrue(
            (root / PAGES / "golden-config-qwen3-32b.md").is_file())


class ShippedGemmaNewTpuTest(unittest.TestCase):
    """A Gemma 4 model on a new TPU (tpu7x): its tpu7x setup goes too."""

    def staged_page(self, model_id, stem):
        plan = kb_blackout.build_plan(
            {
                "mode": "new_tpu",
                "family": "gemma",
                "model_id": model_id,
                "tpu_gen": "tpu7x"
            }, _PACKAGE)
        self.assertEqual(plan["remove_paths"], [])
        root = _staged(self, plan)
        page = (root / PAGES / f"{stem}.md").read_text("utf-8")
        return plan, page.split("\n---\n", 1)[1]

    def test_26b_keeps_no_tpu7x_setup(self):
        plan, body = self.staged_page(G26, "golden-config-gemma-4-26b-a4b")
        self.assertEqual(
            [b["config_id"] for b in plan["remove_golden_blocks"]],
            ["g4-26b-a4b-tpu7x4-vtt-tp2dp4-kvfp8"])
        self.assertIn("Serving configs for this model (MoE", body)
        self.assertIn("A TPU slice that fits the config you run", body)
        for gone in ("TPU7x", "tpu7x", "2x2x1", "nightly-20261204",
                     "sha256:6d7318d7", "kb-scope"):
            self.assertNotIn(gone, body)

    def test_31b_sources_name_no_tpu7x_checkpoint_or_image(self):
        _, body = self.staged_page("google/gemma-4-31B-it",
                                   "golden-config-gemma-4-31b")
        self.assertIn("id: g4-31b-v6e8-tpuinf-tp8", body)
        for gone in ("TPU7x", "tpu7x", "Hugging Face: `google/gemma-4-31B-it`",
                     "Docker Hub tags", "nightly-20261124-ec99d51"):
            self.assertNotIn(gone, body)


class ShippedLlamaNewTpuTest(unittest.TestCase):
    """Llama-3.3-70B on a new TPU (tpu7x): its tpu7x config goes."""

    def test_only_the_tpu7x_config_goes(self):
        plan = kb_blackout.build_plan(
            {
                "mode": "new_tpu",
                "family": "llama",
                "model_id": "meta-llama/Llama-3.3-70B-Instruct",
                "tpu_gen": "tpu7x"
            }, _PACKAGE)
        self.assertEqual(plan["remove_paths"], [])
        self.assertEqual(
            [b["config_id"] for b in plan["remove_golden_blocks"]],
            ["l33-70b-tpu7x4-sgljax-tp8-bf16"])
        root = _staged(self, plan)
        page = (root / PAGES /
                "golden-config-llama-3-3-70b.md").read_text("utf-8")
        for kept in ("l33-70b-v6e8-tpuinf-tp8-bf16-mbt512",
                     "l33-70b-v6e8-tpuinf-tp8-bf16-mbt2048",
                     "l33-70b-v6e16-sgljax-tp16-bf16"):
            self.assertIn(f"id: {kept}", page)
        for gone in ("l33-70b-tpu7x4-sgljax-tp8-bf16", "v7x", "TPU7x",
                     "3,609.65", "kb-scope"):
            self.assertNotIn(gone, page)
        rows = {
            r["id"]: r
            for _, r in kb_blackout._read_rows(root)  # pylint: disable=protected-access
        }
        self.assertNotIn("Llama-3.3-70B",
                         rows["tpu-inference-model-support-v7x"]["summary"])
        self.assertIn("golden-config-llama-3-3-70b", rows)


def _prose_mentions(root: pathlib.Path,
                    pattern: re.Pattern) -> dict[str, list]:
    """Like `_mentions`, on each line with code spans, link targets and URLs
    blanked and lowercase path or identifier parts skipped, as `verify`
    does: `deepseek_v3` in a package list or a code span is code knowledge
    (D6), not a name in prose. A tag is metadata, not text: a `kb-scope`
    marker and a frontmatter `scope:` line (a `kind: guide` tag stays) are
    not searched. The wikify configs under `config/` are not edited by
    `apply` (they are not page trees)."""
    found = {}
    for p in sorted((root / "data").rglob("*")):
        rel = p.relative_to(root).as_posix()
        if (not p.is_file() or "/catalog/" in rel
                or rel.startswith("data/knowledgebase/config/")
                or p.suffix not in kb_blackout.MENTION_TEXT):
            continue
        text = p.read_bytes().decode("utf-8", "ignore")
        for n, line in enumerate(text.splitlines(), 1):
            line = kb_scope.OPEN.sub("", line)
            if re.match(r"^scope:\s", line):
                continue
            free = kb_blackout._code_free(line)  # pylint: disable=protected-access
            if any(not kb_blackout._code_name(free, m)  # pylint: disable=protected-access
                   for m in pattern.finditer(free)):
                found.setdefault(rel, []).append(n)
    return found


def _family(family: str, letter: str) -> re.Pattern:
    """`family` as a word, alone or with its version ("DeepSeek",
    "DeepSeek V3", "Kimi K2.5"). A run-together code name
    (`parallelize_deepseekv3`) is not a name."""
    return re.compile(
        rf"(?<![/\w`]){family}(?:[- ]{letter}\d(?:\.\d)?)?(?![\w/`])", re.I)


TOKAMAX = "data/knowledgebase/wiki/codebases/tokamax"
TORCHTITAN = "data/knowledgebase/wiki/codebases/torchtitan"
DSV4F = "deepseek-ai/DeepSeek-V4-Flash"
DSV41F = "deepseek-ai/DeepSeek-V4.1-Flash"
DS_STEMS = ("deepseek-v2-lite", "deepseek-v3", "deepseek-r1",
            "deepseek-v4-flash", "deepseek-v4-pro", "deepseek-v4-1-flash")
KIMI_STEMS = ("kimi-k2", "kimi-k2-5", "kimi-k2-6", "kimi-k2-7", "kimi-k3",
              "kimi-linear-48b-a3b", "kimi-vl-a3b")


class ShippedDeepSeekNewFamilyTest(unittest.TestCase):
    """The whole DeepSeek family held out."""

    def test_no_deepseek_model_is_left(self):
        plan = kb_blackout.build_plan(
            {
                "mode": "new_family",
                "family": "deepseek"
            }, _PACKAGE)
        for stem in DS_STEMS:
            self.assertIn(f"{PAGES}/golden-config-{stem}.md",
                          plan["remove_paths"])
        self.assertIn(f"{PAGES}/arch-spec-deepseek-v3-671b.md",
                      plan["remove_paths"])
        root = _staged(self, plan)
        self.assertEqual(
            _prose_mentions(root,
                            kb_scope.mention_pattern(plan["search_terms"])),
            {})
        # Nor a bare family name ("DeepSeek", "DeepSeek V3", "DeepSeek-style").
        self.assertEqual(_prose_mentions(root, _family("deepseek", "v")), {})
        for kept in ("golden-config-qwen3-32b.md", "golden-config-kimi-k3.md"):
            self.assertTrue((root / PAGES / kept).is_file(), kept)
        page = (root / PAGES / "expert-parallelism.md").read_text("utf-8")
        self.assertIn("`B > 120·E/k` tokens with int8 weights", page)
        # The tokamax MLA page stays, in its generic form (body markers and
        # the `mla-frontmatter` hand patch for its frontmatter).
        mla = (root / TOKAMAX / "concepts/multi-head-latent-attention.md")
        self.assertIn("MLA (multi-head latent attention)", mla.read_text())
        # The Kimi-VL text tower ("DeepSeekV3", which no name pattern
        # matches) takes its generic copy.
        defs = (root / TORCHTITAN /
                "concepts/model-definitions.md").read_text()
        self.assertNotIn("DeepSeekV3", defs)
        self.assertIn("is the shared 16B-A3B text tower behind the smaller",
                      defs)
        # DeepSeek-V3's MXFP8 save policy goes; the Llama 3 one stays.
        mxfp8 = (root / TORCHTITAN /
                 "doc-concepts/mxfp8-training.md").read_text()
        for gone in ("deepseek_v3_mxfp8_linear_converter_config",
                     "attention.wkv_b"):
            self.assertNotIn(gone, mxfp8)
        self.assertIn("llama3_mxfp8_linear_converter_config", mxfp8)
        # So do its float8 recipe and that recipe's converter settings; the
        # Llama 3 recipes stay.
        float8 = (root / TORCHTITAN /
                  "doc-concepts/float8-training.md").read_text()
        for gone in ("deepseek_v3_671b_float8",
                     'filter_fqns=["lm_head", "router.gate"]'):
            self.assertNotIn(gone, float8)
        for kept in ("is one of the recipes that ship with float8",
                     "llama3_debugmodel_float8_emulate_lora"):
            self.assertIn(kept, float8)


def _assert_overview_keeps_kda(test, root):
    """The tokamax overview's diagram legend and task table keep their KDA
    lines, relabelled by `kda-frontmatter`, as the diagram and the KDA pages
    stay."""
    text = (root / TOKAMAX / "overview.md").read_text("utf-8")
    test.assertIn("- `KDA` - [chunked-kda](concepts/kimi-delta-attention.md)",
                  text)
    test.assertIn(
        "| Change or debug the KDA kernels | "
        "[chunked-kda](concepts/kimi-delta-attention.md) |", text)
    test.assertNotIn("[kimi-delta-attention](", text)


class ShippedKimiNewFamilyTest(unittest.TestCase):
    """The whole Kimi family held out."""

    def test_no_kimi_model_is_left(self):
        plan = kb_blackout.build_plan({
            "mode": "new_family",
            "family": "kimi"
        }, _PACKAGE)
        for stem in KIMI_STEMS:
            self.assertIn(f"{PAGES}/golden-config-{stem}.md",
                          plan["remove_paths"])
        self.assertIn(f"{PAGES}/arch-spec-kimi-k3.md", plan["remove_paths"])
        root = _staged(self, plan)
        self.assertEqual(
            _prose_mentions(root,
                            kb_scope.mention_pattern(plan["search_terms"])),
            {})
        self.assertEqual(_prose_mentions(root, _family("kimi", "k")), {})
        self.assertTrue(
            (root / PAGES / "golden-config-deepseek-v4-flash.md").is_file())
        # The KDA concept and design pages stay, in their generic form; the
        # `kda-frontmatter` hand patch renames the concept page's row.
        kda = (root / TOKAMAX / "concepts/kimi-delta-attention.md").read_text()
        self.assertIn("title: Chunked KDA", kda)
        self.assertEqual(
            len(list((root / TOKAMAX / "doc-concepts").glob("kda-*.md"))), 6)
        ids = {r["id"] for _, r in kb_blackout._read_rows(root)}  # pylint: disable=protected-access
        self.assertIn("kb-tokamax-concepts-chunked-kda", ids)
        # The kernel catalog still lists the Mosaic TPU KDA kernels and
        # their dispatch, relabelled KDA, as the kept KDA page describes.
        catalog = (root / TOKAMAX / "concepts/kernel-catalog.md").read_text()
        for kept in ("| KDA (`mosaic_tpu`, via `mosaic`) |",
                     "PallasMosaicTpuKimiDeltaAttentionVjp",
                     "| KDA | `mosaic_tpu`, `xla`, `xla_chunked` |"):
            self.assertIn(kept, catalog)
        self.assertNotIn("Kimi delta attention", catalog)
        # The TPU-only op list keeps its KDA bullet, relabelled.
        ops = (root / TOKAMAX /
               "doc-concepts/supported-ops-and-hardware.md").read_text()
        self.assertIn("\n- KDA: [`kimi_delta_attention`]", ops)
        _assert_overview_keeps_kda(self, root)
        # DeepSeek-V3 is another family's: its architecture stays, without
        # the line on Kimi reusing its MLA config.
        defs = (root / TORCHTITAN /
                "concepts/model-definitions.md").read_text()
        self.assertIn(
            "**DeepSeek-V3 (MLA + fine-grained MoE, optional MTP).**", defs)
        self.assertIn("256 routed experts plus one shared expert", defs)
        self.assertNotIn("now public so Kimi reuses it", defs)


class ShippedDeepSeekNewVersionTest(unittest.TestCase):
    """DeepSeek-V4.1-Flash as a new version: older DeepSeek content stays."""

    def test_only_v41_goes(self):
        plan = kb_blackout.build_plan(
            {
                "mode": "new_version",
                "family": "deepseek",
                "model_id": DSV41F
            }, _PACKAGE)
        self.assertEqual(plan["remove_paths"],
                         [f"{PAGES}/golden-config-deepseek-v4-1-flash.md"])
        self.assertEqual(plan["remove_rows"],
                         ["golden-config-deepseek-v4-1-flash"])
        # MaxText's row names the versions it implemented when it was
        # verified, which predate V4.1-Flash.
        self.assertEqual(plan["replace_rows"], [])
        root = _staged(self, plan)
        self.assertEqual(
            _mentions(root, re.compile(r"deepseek[-_ ]?v4\.1", re.I)), {})
        for kept in ("golden-config-deepseek-v4-flash.md",
                     "golden-config-deepseek-v4-pro.md",
                     "golden-config-deepseek-v3.md"):
            self.assertTrue((root / PAGES / kept).is_file(), kept)
        # DeepSeek-V3 is older: the sections that name it stay as written.
        defs = (root / TORCHTITAN /
                "concepts/model-definitions.md").read_text()
        self.assertIn("Shared Moonshot 16B-A3B DeepSeekV3 text tower", defs)
        mxfp8 = (root / TORCHTITAN /
                 "doc-concepts/mxfp8-training.md").read_text()
        self.assertIn("deepseek_v3_mxfp8_linear_converter_config", mxfp8)


DSV4F_CI = "dsv4-flash-tpu7x4-vtt-tp1dp8ep-ci"
DSV4F_RECIPE = "dsv4-flash-tpu7x4-vtt-tp1dp8ep-recipe"


class ShippedDeepSeekV4FlashTest(unittest.TestCase):
    """DeepSeek-V4-Flash on a new TPU, and incremental from either config."""

    def assert_row_is_generic(self, root):
        """The page's golden-configs row follows the page, not its own tag,
        so it stays: its summary names none of the configs' slice, layout,
        quantization settings or concurrency, and its verified_from none of
        their sources (the CI script, its measured commit, the recipe)."""
        rows = {
            r["id"]: r
            for _, r in kb_blackout._read_rows(root)  # pylint: disable=protected-access
        }
        row = rows["golden-config-deepseek-v4-flash"]
        for gone in ("TP1", "DP8", "2x2x1", "2048", "4 chips", "v7x",
                     "concurrency", "fp8_e4m3", "W4A8"):
            self.assertNotIn(gone, row["summary"])
        for gone in ("deepseek-v4-flash-dp8-ep", "7de7a3f5e", "ec99d51",
                     "tpu-recipes", "v7x_recipes", "ironwood"):
            self.assertNotIn(gone, row["verified_from"])
        self.assertNotIn("deepseek-v4-flash-dp8-ep", row["keywords"])
        self.assertIn("deepseek-ai/DeepSeek-V4-Flash-0731", row["keywords"])

    def incremental_page(self, start, removed):
        plan = kb_blackout.build_plan(
            {
                "mode": "incremental",
                "family": "deepseek",
                "model_id": DSV4F,
                "tpu_gen": "tpu7x",
                "start_from": start
            }, _PACKAGE)
        self.assertEqual(
            [b["config_id"] for b in plan["remove_golden_blocks"]], [removed])
        root = _staged(self, plan)
        self.assert_row_is_generic(root)
        page = (root / PAGES /
                "golden-config-deepseek-v4-flash.md").read_text("utf-8")
        self.assertIn(f"id: {start}", page)
        self.assertIn("No ranking is possible from the configs", page)
        self.assertNotIn("one vllm-torchtpu CI baseline", page)
        # Neither start shows what the other config enables.
        self.assertNotIn("Neither CI nor tpu-recipes", page)
        self.assertIn("Whether a config enables speculative decoding", page)
        return page

    def test_new_tpu_keeps_the_model_card_only(self):
        plan = kb_blackout.build_plan(
            {
                "mode": "new_tpu",
                "family": "deepseek",
                "model_id": DSV4F,
                "tpu_gen": "tpu7x"
            }, _PACKAGE)
        self.assertEqual(plan["remove_paths"], [])
        self.assertEqual(
            sorted(b["config_id"] for b in plan["remove_golden_blocks"]), [
                "dsv4-flash-tpu7x4-vtt-tp1dp8ep-ci",
                "dsv4-flash-tpu7x4-vtt-tp1dp8ep-recipe"
            ])
        root = _staged(self, plan)
        self.assert_row_is_generic(root)
        page = (root / PAGES /
                "golden-config-deepseek-v4-flash.md").read_text("utf-8")
        self.assertIn("hf_id: deepseek-ai/DeepSeek-V4-Flash", page)
        # The DeepSeek-V4-Pro Sources bullet is another model's and stays,
        # with its tag.
        for gone in ("2x2x1 (4 chips", "5,709", "500Gi", "v0.29.0",
                     "HF id (CI config)", "Neither CI nor tpu-recipes",
                     "The CI checkpoint"):
            self.assertNotIn(gone, page)
        self.assertIn("| HF id (official release) |", page)
        self.assertIn("Whether a config enables speculative decoding", page)

    def test_incremental_serves_only_the_start_config(self):
        page = self.incremental_page(DSV4F_CI, DSV4F_RECIPE)
        # The recipe config's sources go with it: its repo, its doc
        # section, its image and its volume size.
        for gone in ("5,381", "one tpu-recipes recipe",
                     "No ranking: the two configs", "tpu-recipes@09a37a1",
                     "b185118d8d", "v0.29.0", "500Gi"):
            self.assertNotIn(gone, page)
        # The CI config keeps its own sources.
        for kept in ("deepseek-v4-flash-dp8-ep.baseline.json", "7de7a3f5e",
                     "nightly-20261124-ec99d51-v0.33.0"):
            self.assertIn(kept, page)

    def test_incremental_from_the_recipe_serves_only_the_recipe(self):
        page = self.incremental_page(DSV4F_RECIPE, DSV4F_CI)
        # The CI config's script, baseline, measured commit, image,
        # checkpoint ranking and settings go (tags and the
        # `dsv4-flash-recipe-start` hand patch).
        for gone in ("deepseek-v4-flash-dp8-ep", "7de7a3f5e", "5,709",
                     "`-0731` vs the preview", "nightly-20261124",
                     "HF id (CI config)", "CI baseline JSON",
                     "NEW_MODEL_DESIGN"):
            self.assertNotIn(gone, page)
        # The recipe keeps its own sources: the v7x_recipes.md doc, the
        # tpu-recipes repo, its image and its volume size.
        for kept in ("docs/deployment/v7x_recipes.md", "tpu-recipes@09a37a1",
                     "Docker Hub: `vllm/vllm-torchtpu:v0.29.0`", "500Gi"):
            self.assertIn(kept, page)

    def test_the_recipe_start_patch_follows_an_alias(self):
        # The hand patch matches on start_from, not the spelling of the
        # model, so a spec naming the -0731 alias still applies it.
        plan = kb_blackout.build_plan(
            {
                "mode": "incremental",
                "family": "deepseek",
                "model_id": "deepseek-ai/DeepSeek-V4-Flash-0731",
                "tpu_gen": "tpu7x",
                "start_from": DSV4F_RECIPE
            }, _PACKAGE)
        self.assertIn("dsv4-flash-recipe-start",
                      {h["patch"]
                       for h in plan.get("hand_edits", [])})
        page = (_staged(self, plan) / PAGES /
                "golden-config-deepseek-v4-flash.md").read_text("utf-8")
        for gone in ("deepseek-v4-flash-dp8-ep", "7de7a3f5e",
                     "CI baseline JSON", "NEW_MODEL_DESIGN"):
            self.assertNotIn(gone, page)

    def test_new_tpu_drops_the_v7x_recipes_row(self):
        plan = kb_blackout.build_plan(
            {
                "mode": "new_tpu",
                "family": "deepseek",
                "model_id": DSV4F,
                "tpu_gen": "tpu7x"
            }, _PACKAGE)
        self.assertIn("vllm-torchtpu-v7x-recipes", plan["remove_rows"])


class ShippedKimiNewVersionTest(unittest.TestCase):
    """Kimi-K3 as a new version: the older K2.x facts stay."""

    def test_k2_architecture_survives(self):
        plan = kb_blackout.build_plan(
            {
                "mode": "new_version",
                "family": "kimi",
                "model_id": "moonshotai/Kimi-K3"
            }, _PACKAGE)
        root = _staged(self, plan)
        defs = (root / "data/knowledgebase/wiki/codebases/torchtitan/"
                "concepts/model-definitions.md").read_text("utf-8")
        self.assertIn("Architecture shared by Kimi K2.5, K2.6, and K2.7-Code",
                      defs)
        self.assertNotIn("Kimi-VL", defs)
        k27 = (root / "data/knowledgebase/wiki/codebases/torchtitan/"
               "doc-concepts/kimi-k2-7-model.md").read_text("utf-8")
        self.assertIn("share an architecture that pairs", k27)
        self.assertIn("QK clipping", k27)
        # Kimi-Linear is held out too: the TPU-only op list keeps KDA.
        ops = (root / "data/knowledgebase/wiki/codebases/tokamax/"
               "doc-concepts/supported-ops-and-hardware.md").read_text("utf-8")
        self.assertIn("\n- KDA: [`kimi_delta_attention`]", ops)
        _assert_overview_keeps_kda(self, root)


if __name__ == "__main__":
    unittest.main()
