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
"""Every tpu-knowledge-base case, scored without a model or a cluster.

The smoke check runs two tasks through Harbor and a judge, which gates
that the package builds; it cannot tell whether a key still reaches its
page. That is deterministic, so it is a test: each dataset's `EXPECT`
goes through the real catalog and the real checker, and a key that stops
resolving -- or a page that stops saying its figure -- fails here, in
seconds, rather than in a trial.

Offline. A url source is handed back as a url and cited, never fetched,
so nothing here depends on the network or on a harness CLI.
"""

import contextlib
import importlib.util
import inspect
import io
import json
import os
import pathlib
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

import yaml

REPO = pathlib.Path(__file__).resolve().parents[2]
SUITE_YAML = (REPO / "eval" / "suites" / "tpu-knowledge-base" /
              "tpu-knowledge-base.yaml")
CHECKER_PY = REPO / "eval" / "verifiers" / "knowledgebase" / "check_answer.py"
LOOKUP_PY = REPO / "package" / "scripts" / "tpu-knowledge-base" / "kb_lookup.py"


def _load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_suite() -> dict:
    """Load the declarative tpu-knowledge-base suite YAML."""
    return yaml.safe_load(SUITE_YAML.read_text("utf-8"))


def _expectations() -> list[tuple[str, dict]]:
    """Each case's name and the expectation in its verifier_params."""
    suite = _load_suite()
    return [(case["name"], case.get("verifier_params") or {})
            for case in suite["evaluation"]["cases"]]


class DatasetExpectationsTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.lookup = _load("kb_lookup", LOOKUP_PY)
        # The module, not its function: a function on the class would bind
        # as a method and take `self` as its first argument.
        cls.checker = _load("check_answer", CHECKER_PY)
        cls.entries = cls.lookup.catalog.rows()

    def test_every_case_still_reaches_what_it_expects(self):
        """The catalog half of each case, which needs no model.

        The shared checker scores what a reply wrote; it cannot run here,
        because there is no reply. What is deterministic is the lookup:
        the case's keys must resolve, and the url its expectation names
        must be among what the lookup cites. A keyword that stops
        resolving fails here in under a second rather than in a trial.
        """
        cases = _expectations()
        self.assertGreater(len(cases), 20, "the suite cases went missing")
        scored = 0
        for name, expect in cases:
            with self.subTest(case=name):
                self.assertTrue(expect, f"{name}: missing verifier_params")
                keys = expect.get("keys")
                self.assertTrue(keys, f"{name}: missing expectation keys")
                with mock.patch.object(self.lookup.summarize,
                                       "build",
                                       side_effect=ValueError("offline")), \
                     mock.patch.object(self.lookup.summarize,
                                       "download",
                                       side_effect=OSError("offline")):
                    with contextlib.redirect_stdout(io.StringIO()):
                        result = self.lookup.route(self.entries, keys, None)
                # Offline, every url is left to read, which is `partial`:
                # still served, just not summarised yet.
                self.assertIn(result["status"], ("cached", "partial"),
                              f"{name}: {keys} served nothing")
                cited = " ".join(r["url"] for r in result["references"])
                for wanted in expect.get("references") or []:
                    self.assertIn(wanted, cited, f"{name}: not cited")
                scored += 1
        self.assertGreater(scored, 20, "nothing was scored")

    def test_csat006_fails_an_answer_written_without_the_lookup(self):
        """The one gating knowledge case must not pass on a sourceless reply.

        With delegation broken, the router answered csat006 itself, citing
        the PagedAttention paper and general docs, and the smoke check
        stayed green. An answer from tpu-knowledge-base cites the source
        the engine-args page names.
        """
        smoke = _load(
            "check_question", REPO / "eval" / "datasets" / "smoke-check" /
            "knowledge-qa-csat006" / "tests" / "question_csat006_kv_block" /
            "check_question.py")
        looked_up = {
            "answer":
            "Block size moves fragmentation, not the pool.",
            "reference": [
                "https://github.com/vllm-project/vllm/blob/main/vllm/config/"
                "cache.py",
                "https://github.com/vllm-project/vllm/blob/main/docs/"
                "configuration/engine_args.md",
            ],
        }
        sourceless = {
            "answer":
            "Block size moves fragmentation, not the pool.",
            "reference":
            "1. Kwon et al., PagedAttention, SOSP '23, "
            "https://arxiv.org/abs/2309.06180",
        }
        self.assertEqual(smoke.check(looked_up, smoke.EXPECT), (True, []))
        structured_refs = {
            "answer":
            "Block size moves fragmentation, not the pool.",
            "reference": [{
                "title":
                "vLLM CacheConfig",
                "url":
                "https://github.com/vllm-project/vllm/blob/main/vllm/config/cache.py",
            }],
        }
        self.assertEqual(smoke.check(structured_refs, smoke.EXPECT),
                         (True, []))
        bare_dict_ref = {
            "answer": "Block size moves fragmentation, not the pool.",
            "reference": {
                "title":
                "vLLM CacheConfig",
                "url":
                "https://github.com/vllm-project/vllm/blob/main/vllm/config/cache.py",
            },
        }
        self.assertEqual(smoke.check(bare_dict_ref, smoke.EXPECT), (True, []))
        no_ref_expect = {"contains": [["fragmentation"]]}
        for empty_ref in ({}, [{}], [None], {"url": ""}, [{"url": "  "}]):
            with self.subTest(empty_ref=empty_ref):
                ok, why = smoke.check(
                    {
                        "answer": "Block size moves fragmentation.",
                        "reference": empty_ref,
                    },
                    no_ref_expect,
                )
                self.assertFalse(ok)
                self.assertIn("nothing cited", why)
        ok, why = smoke.check(sourceless, smoke.EXPECT)
        self.assertFalse(ok)
        self.assertIn("never cites vllm/config/cache.py", why)

    def test_every_checker_is_the_shared_one(self):
        """A per-case edit to the scoring is drift.

        Every suite case must use the canonical check_answer.py verifier
        without overriding it, and the smoke check's csat006 copy must keep
        identical scoring helpers so a fix lands once.
        """
        suite = _load_suite()
        evaluation = suite["evaluation"]
        self.assertEqual(
            evaluation.get("verifiers"),
            [{
                "name": "check_answer",
                "files": "//eval/verifiers/knowledgebase/check_answer.py",
            }],
        )
        for case in evaluation["cases"]:
            with self.subTest(case=case["name"]):
                self.assertNotIn("verifiers", case)
                self.assertNotIn("script_verifiers", case)

        # The smoke check's csat006 scores the same record, under the
        # criterion name its verifier_params and Harbor wiring already use.
        smoke = _load(
            "check_question_parity",
            REPO / "eval" / "datasets" / "smoke-check" /
            "knowledge-qa-csat006" / "tests" / "question_csat006_kv_block" /
            "check_question.py",
        )
        self.assertEqual(smoke.ANSWER, self.checker.ANSWER)
        for symbol in ("spoken", "_citation_text", "check", "found_result"):
            with self.subTest(symbol=symbol):
                self.assertEqual(
                    inspect.getsource(getattr(smoke, symbol)),
                    inspect.getsource(getattr(self.checker, symbol)),
                )

    def test_staged_checker_reads_verifier_params_and_fails_closed(self):
        """A staged check_answer.py loads verifier_params.json and fails closed."""
        fake_rewardkit = types.ModuleType("rewardkit")
        fake_rewardkit.criterion = lambda **kwargs: (lambda fn: fn)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            tests_dir = root / "tests"
            staged = tests_dir / "check_answer" / "check_answer.py"
            staged.parent.mkdir(parents=True)
            shutil.copy2(CHECKER_PY, staged)
            answer_path = root / "answer.json"
            answer_path.write_text(
                json.dumps({
                    "answer":
                    "TPU v6e has 32 GB of HBM per chip.",
                    "reference":
                    "https://cloud.google.com/tpu/docs/v6e",
                }),
                encoding="utf-8",
            )
            expect = {
                "keys": ["tpu-v6e-spec"],
                "references": ["cloud.google.com/tpu/docs/v6e"],
                "contains": [["32 GB", "32GB"]],
            }

            with mock.patch.dict(sys.modules, {"rewardkit": fake_rewardkit}):
                mod = _load("staged_check_answer", staged)

            env_without_tests_dir = {
                k: v
                for k, v in os.environ.items() if k != "TESTS_DIR"
            }
            with mock.patch.dict(os.environ, env_without_tests_dir, clear=True), \
                 mock.patch.object(mod, "ANSWER", answer_path):
                # Missing verifier_params.json fails closed instead of passing.
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertFalse(mod.right_page(root))
                    self.assertEqual(mod.main(["--result",
                                               str(answer_path)]), 1)

                # Empty entry also fails closed.
                params_path = tests_dir / "verifier_params.json"
                params_path.write_text(json.dumps({"check_answer": {}}),
                                       encoding="utf-8")
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertFalse(mod.right_page(root))
                    self.assertEqual(mod.main(["--result",
                                               str(answer_path)]), 1)

                # Malformed JSON raises rather than silently grading against {}.
                params_path.write_text("{not-json", encoding="utf-8")
                with self.assertRaises(ValueError):
                    mod.load_expect()

                # Default relative <tests>/verifier_params.json passes/fails.
                params_path.write_text(json.dumps({"check_answer": expect}),
                                       encoding="utf-8")
                self.assertEqual(mod.load_expect(), expect)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertTrue(mod.right_page(root))
                    self.assertEqual(mod.main(["--result",
                                               str(answer_path)]), 0)
                    self.assertEqual(
                        mod.main([
                            "--result",
                            str(answer_path),
                            "--expect",
                            json.dumps({"contains": [["64 GB"]]}),
                        ]),
                        1,
                    )

                # TESTS_DIR overrides the sibling lookup directory.
                alt_tests = root / "alt_tests"
                alt_tests.mkdir()
                (alt_tests / "verifier_params.json").write_text(
                    json.dumps({"check_answer": {
                        "contains": [["64 GB"]]
                    }}),
                    encoding="utf-8",
                )
                with mock.patch.dict(os.environ,
                                     {"TESTS_DIR": str(alt_tests)}):
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertFalse(mod.right_page(root))
                        self.assertEqual(
                            mod.main(["--result", str(answer_path)]), 1)


if __name__ == "__main__":
    unittest.main()
