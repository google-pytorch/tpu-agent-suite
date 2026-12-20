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
"""Tests for the tpu-knowledge-base request contract.

What a `kb-request` may hold is decided by the schema's constraints, which the
delegation hook enforces, and not by its `description` text, which only the
model reads. `CONSTRAINTS` pins the first, so rewording a description passes
and changing what is accepted fails here. The corpus tests hold every request
the repo shows a caller to both the live schema and the pinned constraints.

Agents also returned result `suggestions` entries shortened to bare keyword
strings, or objects without `score`. kb-result.json keeps kb_lookup.py's object
shape, and the agent document spells it out.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import sys
import unittest
from typing import Any
from unittest import mock

_PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
_REPO_ROOT = _PACKAGE_ROOT.parent

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from framework import agent_contracts, compiler, jsonio, utils  # noqa: E402
from framework.builder import package_discovery  # noqa: E402

REQUEST = "schemas/kb-request.json"
RESULT = "schemas/kb-result.json"
AGENT = "agents/tpu-knowledge-base.md"

# Keywords that annotate a schema without constraining an instance.
ANNOTATIONS = frozenset({"description", "title", "examples"})

# kb-request.json without its annotations. A failure here means the change
# alters which requests the hook accepts: that is a behavior change, so say so
# in the PR, then paste the "now" schema from the failure message here.
CONSTRAINTS: dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "additionalProperties": False,
    "required": ["query"],
    "properties": {
        "query": {
            "type": "string"
        },
        "entry_id": {
            "type": "string"
        },
        "vars": {
            "type": "object",
            "additionalProperties": {
                "type": "string"
            },
        },
        "allow_crawl": {
            "type": "boolean",
            "default": True
        },
        "run_id": {
            "type": "string"
        },
    },
}

# One of each shape the contract names: key terms, a question naming them,
# numbered questions, and the optional fields.
REPRESENTATIVE: dict[str, dict[str, Any]] = {
    "single term": {
        "query": "pallas-tpu"
    },
    "several terms": {
        "query": "tpu7x hbm-capacity"
    },
    "page path": {
        "query": "pages/kernel-optimization-index.md"
    },
    "question": {
        "query": "What is the HBM capacity per chip of TPU v6e?"
    },
    "numbered": {
        "query": ("1. Does vLLM on TPU v6e support MoE routing? "
                  "2. Is MXFP4 supported on TPU v6e?"),
        "run_id":
        "20260914T120000Z-000000000000",
    },
    "every field": {
        "query": "tokamax-public-api",
        "entry_id": "tokamax-public-api",
        "vars": {
            "TPU": "v6e"
        },
        "allow_crawl": False,
        "run_id": "20260914T120000Z-000000000000",
    },
}

# Requests the hook refuses, which it must keep refusing.
REJECTED: dict[str, Any] = {
    "plain text": "What is the HBM capacity of v6e?",
    "no query": {
        "run_id": "20260914T120000Z-000000000000"
    },
    "query not a string": {
        "query": ["tpu7x", "hbm"]
    },
    "numbered list instead of a string": {
        "query": {
            "1": "tpu7x hbm"
        }
    },
    "unknown field": {
        "query": "tpu7x",
        "keys": ["tpu7x"]
    },
    "allow_crawl not a boolean": {
        "query": "tpu7x",
        "allow_crawl": "false"
    },
    "vars value not a string": {
        "query": "tpu7x",
        "vars": {
            "chips": 8
        }
    },
}

# Markdown a caller reads; every JSON object in it with a `query` is a request
# to tpu-knowledge-base.
_PROSE_DIRS = ("agents", "skills", "memory", "references")
_EVAL_DATASETS = _REPO_ROOT / "eval" / "datasets"
_SEARCH_FIXTURES = ("search_eval.jsonl", "search_typos.jsonl")
# The knowledge-base eval cases name what to pass "exactly as written".
_KEYWORD_CASE = re.compile(
    r"about `([^`]+)`, passing the keyword exactly as written")
_QUESTION_CASE = re.compile(r'passing it exactly as written: "([^"]+)"')


def strip_annotations(node: Any) -> Any:
    """`node` without the keywords that do not constrain an instance."""
    if isinstance(node, dict):
        return {
            k: strip_annotations(v)
            for k, v in node.items() if k not in ANNOTATIONS
        }
    if isinstance(node, list):
        return [strip_annotations(v) for v in node]
    return node


def _requests_in(path: pathlib.Path) -> list[dict[str, Any]]:
    text = path.read_text("utf-8")
    return [
        obj for obj in utils.extract_all_json_objects(text) if "query" in obj
    ]


def request_corpus() -> dict[str, list[dict[str, Any]]]:
    """Every kb-request the repo holds, by where it came from."""
    corpus: dict[str, list[dict[str, Any]]] = {}

    def add(source: pathlib.Path, requests: list[dict[str, Any]]) -> None:
        if requests:
            corpus.setdefault(str(source.relative_to(_REPO_ROOT)),
                              []).extend(requests)

    for sub in _PROSE_DIRS:
        for path in sorted((_PACKAGE_ROOT / sub).rglob("*.md")):
            add(path, _requests_in(path))
    schema_path = _PACKAGE_ROOT / REQUEST
    add(schema_path, list(jsonio.load_json(schema_path)["examples"]))
    for name in _SEARCH_FIXTURES:
        path = _PACKAGE_ROOT / "tests" / "tpu-knowledge-base" / name
        rows = [
            json.loads(line) for line in path.read_text("utf-8").splitlines()
            if line.strip()
        ]
        add(path, [{"query": row["query"]} for row in rows])
    # The eval tree is not part of an installed package.
    if _EVAL_DATASETS.is_dir():
        for path in sorted(_EVAL_DATASETS.rglob("instruction.md")):
            text = path.read_text("utf-8")
            derived = [{
                "query": q
            } for q in _KEYWORD_CASE.findall(text) +
                       _QUESTION_CASE.findall(text)]
            add(path, _requests_in(path) + derived)
    user_scope = _REPO_ROOT / "eval" / "tests" / "test_user_scope.py"
    if user_scope.is_file():
        add(user_scope, _requests_in(user_scope))
    return corpus


def _hook_decision(schema: dict[str, Any], payload: Any) -> str:
    """The delegation hook's decision on `payload`, sent as a fenced prompt."""
    if isinstance(payload, dict):
        prompt = f"Ask:\n```json\n{json.dumps(payload)}\n```\n"
    else:
        prompt = payload
    env = {
        k: v
        for k, v in os.environ.items()
        if k != agent_contracts.DISABLE_SCHEMA_VERIFIERS_ENV_VAR
    }
    with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
            agent_contracts, "_load_build_info",
            return_value={}), mock.patch.object(agent_contracts,
                                                "_contract_schemas",
                                                return_value=(schema, None)):
        return agent_contracts.builtin_validate_schema(
            package="tpu-agent-suite",
            workspace=_REPO_ROOT,
            event_payload={
                "event": "PreToolUse",
                "tool": "delegate",
                "subagent": "tpu-knowledge-base",
                "context": {},
                "args": {
                    "prompt": prompt
                },
            },
        )["decision"]


class TestKnowledgeBaseRequestSchema(unittest.TestCase):
    """kb-request.json: what it constrains, and every request in the repo."""

    @classmethod
    def setUpClass(cls):
        cls.request = jsonio.load_json(_PACKAGE_ROOT / REQUEST)
        cls.corpus = request_corpus()

    def _all_requests(self):
        for source, requests in self.corpus.items():
            for i, request in enumerate(requests):
                yield source, i, request

    def test_schema_is_registered_and_bound(self):
        registered = set(compiler.load_package(_PACKAGE_ROOT)["schemas"])
        self.assertIn(REQUEST, registered)
        agent = package_discovery.load_agent_document(
            _PACKAGE_ROOT / "agents/tpu-knowledge-base.md", _PACKAGE_ROOT)
        self.assertEqual(agent.get("accepts"), REQUEST)

    def test_schema_definitions_are_structurally_valid(self):
        self.assertEqual(utils.validate_schema_definition(self.request), [])
        self.assertEqual(utils.validate_schema_definition(CONSTRAINTS), [])

    def test_constraints_unchanged(self):
        """Only annotations may change without updating CONSTRAINTS."""
        now = strip_annotations(self.request)
        self.assertEqual(
            now, CONSTRAINTS,
            "kb-request.json now accepts different requests. If that is "
            "intended, it is a behavior change; update CONSTRAINTS to:\n" +
            json.dumps(now, indent=2))

    def test_corpus_holds_the_contract_examples(self):
        """The collector still finds the requests the contract is shown by."""
        sources = set(self.corpus)
        for rel in ("package/agents/tpu-kernel-development.md",
                    "package/skills/tpu-agent/SKILL.md",
                    "package/memory/tpu-knowledge-base.md",
                    "package/references/tpu-agent/query-understanding.md",
                    "package/" + REQUEST):
            with self.subTest(source=rel):
                self.assertIn(rel, sources)
        tokamax = [
            r["query"]
            for r in self.corpus["package/agents/tpu-kernel-development.md"]
            if "tokamax-public-api" in r["query"]
        ]
        self.assertEqual(len(tokamax), 1)
        self.assertRegex(tokamax[0], r"^1\. .* 2\. .* 3\. ")

    def test_corpus_validates_against_schema_and_constraints(self):
        count = 0
        for source, i, request in self._all_requests():
            count += 1
            with self.subTest(source=source, request=i):
                self.assertEqual(
                    utils.validate_instance(request, self.request), [])
                self.assertEqual(utils.validate_instance(request, CONSTRAINTS),
                                 [])
        self.assertGreater(count, 0)

    def test_representative_requests_pass_the_hook(self):
        for name, request in REPRESENTATIVE.items():
            with self.subTest(request=name):
                self.assertEqual(
                    utils.validate_instance(request, self.request), [])
                self.assertEqual(_hook_decision(self.request, request),
                                 "allow")
                self.assertEqual(_hook_decision(CONSTRAINTS, request), "allow")

    def test_hook_reads_back_the_request_as_written(self):
        """What the hook validates is the object the caller wrote."""
        for name, request in REPRESENTATIVE.items():
            with self.subTest(request=name):
                prompt = f"Ask:\n```json\n{json.dumps(request)}\n```\n"
                self.assertEqual(utils.extract_all_json_objects(prompt),
                                 [request])

    def test_rejected_requests_stay_rejected(self):
        for name, payload in REJECTED.items():
            with self.subTest(request=name):
                if isinstance(payload, dict):
                    live = utils.validate_instance(payload, self.request)
                    self.assertNotEqual(live, [])
                    self.assertEqual(
                        live, utils.validate_instance(payload, CONSTRAINTS))
                self.assertEqual(_hook_decision(self.request, payload), "deny")
                self.assertEqual(_hook_decision(CONSTRAINTS, payload), "deny")


class TestKnowledgeBaseSuggestions(unittest.TestCase):
    """`suggestions` maps a missed key to kb_lookup.py's objects."""

    @classmethod
    def setUpClass(cls):
        cls.schema = jsonio.load_json(_PACKAGE_ROOT / RESULT)
        cls.base = cls.schema["examples"][0]

    def _errors(self, suggestions: dict) -> list[str]:
        return utils.validate_instance(
            dict(self.base, suggestions=suggestions), self.schema)

    def test_suggestions_are_kb_lookup_objects(self):
        offered = {
            "keyword": "hyper-connections",
            "entry": "mhc",
            "summary": "Manifold-constrained hyper-connections.",
            "score": 21.7,
        }
        self.assertEqual(self._errors({}), [])
        self.assertEqual(self._errors({"mhc": [offered]}), [])
        for bad in ("hyper-connections", {
                "keyword": "hyper-connections",
                "entry": "mhc"
        }):
            with self.subTest(bad=bad):
                self.assertTrue(self._errors({"mhc": [bad]}))

    def test_agent_document_spells_out_the_object_shape(self):
        text = " ".join((_PACKAGE_ROOT / AGENT).read_text().split())
        self.assertIn('"score": <number>', text)
        self.assertIn("`keyword`, `entry` and `score` are required", text)
        self.assertIn("never shorten one to its keyword string", text)


if __name__ == "__main__":
    unittest.main()
