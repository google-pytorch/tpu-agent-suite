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
"""`golden_configs.py select` on the shipped pages, held to checked-in
output: what onboarding's preflight writes to golden_config.json, for every
kind of match, stays the same unless the expected file changes with it.

The expected file was written by the script as it stood before the schemas
(origin/main at 59c1a6392) on these pages, so a change here is a change in
what the onboarding agent is handed. To update it after a deliberate change
to selection or to a golden-config page:

    UPDATE_GOLDENS=1 python3 -m unittest \
        package/tests/tpu-knowledge-base/golden_configs_select_golden_test.py
"""

import importlib.util
import io
import json
import os
import pathlib
import unittest
from contextlib import redirect_stdout
from unittest import mock

_PACKAGE = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "golden_configs",
    _PACKAGE / "scripts" / "tpu-knowledge-base" / "golden_configs.py")
gc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gc)

EXPECTED = (pathlib.Path(__file__).resolve().parent / "testdata" /
            "golden_configs_select.json")

GLM = "zai-org/GLM-5.2-FP8"
GLM_DIGEST = ("sha256:77a50a5283f91497c60f80ab1319b68d63e046afd216ea5c02bc0f"
              "523f382047")
Q35 = "Qwen/Qwen3.5-397B-A17B-FP8"
Q36 = "Qwen/Qwen3.6-27B"
Q35_27B = "Qwen/Qwen3.5-27B"
Q36_DIGEST = ("sha256:6d7318d7957dbf6ce8bdb63545531f67e928fb207d952df24664"
              "72fea40d114d")
G26 = "google/gemma-4-26B-A4B-it"
G31_FP8 = "RedHatAI/gemma-4-31B-it-FP8-Dynamic"
DSV4 = "deepseek-ai/DeepSeek-V4-Flash"
DSV4_0731 = "deepseek-ai/DeepSeek-V4-Flash-0731"
LLAMA = "meta-llama/Llama-3.3-70B-Instruct"
Q3_32B = "Qwen/Qwen3-32B"
NIGHTLY = "vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0"

# name -> select's CLI arguments. One or more per match kind, with the
# multi-config pages (GLM-5.2, Qwen3.5-397B, Qwen3.5-27B, Gemma 4 31B,
# DeepSeek V4) taken through their objectives, points, slices and images.
CASES = {
    # exact: the page's default, and each objective's pick.
    "glm52-default": [GLM, "tpu7x", 16, 2, "vllm", "8192:1024:8"],
    "glm52-no-points": [GLM, "tpu7x", 16, 2, "vllm", ""],
    "glm52-latency": [GLM, "v7x", 16, 2, "vllm", "8192:1024:8", "latency"],
    "glm52-throughput":
    [GLM, "tpu7x", 16, 2, "vllm", "1024:1024:256", "throughput"],
    "glm52-long-context": [GLM, "ironwood", 16, 2, "vllm", "200000:2000:1"],
    "q35-default": [Q35, "tpu7x", 8, 1, "vllm", "1024:8192:512"],
    "q35-latency-low": [Q35, "tpu7x", 8, 1, "vllm", "8192:1024:8", "latency"],
    "q35-latency-high":
    [Q35, "tpu7x", 8, 1, "vllm", "8192:1024:128", "latency"],
    "q35-latency-between":
    [Q35, "tpu7x", 8, 1, "vllm", "8192:1024:24", "latency"],
    "q35-throughput":
    [Q35, "tpu7x-standard-4t", 8, 1, "vllm", "1024:1024:512", "throughput"],
    "q36-exact": [Q36, "tpu7x", 8, 1, "vllm", "1024:1024:64"],
    "q35-27b-four-chips": [Q35_27B, "tpu7x", 8, 1, "vllm", "1024:1024:64"],
    "q35-27b-one-chip": [Q35_27B, "tpu7x", 2, 1, "vllm", "1024:1024:8"],
    "g26-exact": [G26, "tpu7x", 8, 1, "vllm", "1024:1024:64"],
    "g31-fp8-exact": [G31_FP8, "tpu7x", 8, 1, "vllm", "1024:1024:64"],
    "dsv4-two-defaults": [DSV4, "tpu7x", 8, 1, "vllm", "1024:1024:64"],
    "dsv4-config-checkpoint": [DSV4_0731, "tpu7x", 8, 1, "vllm", ""],
    # exact on another spelling, or a mirror, of the page's image.
    "glm52-same-image-docker-io":
    [GLM, "tpu7x", 16, 2, "vllm", "8192:1024:8", None, "docker.io/" + NIGHTLY],
    "glm52-mirror-of-digest": [
        GLM, "tpu7x", 16, 2, "vllm", "8192:1024:8", None,
        "us-docker.pkg.dev/example/mirror/vllm-torchtpu@" + GLM_DIGEST
    ],
    "q36-repo-at-digest":
    [Q36, "tpu7x", 8, 1, "vllm", "", None, "vllm/vllm-torchtpu@" + Q36_DIGEST],
    # different_image: env dropped.
    "glm52-other-image":
    [GLM, "tpu7x", 16, 2, "vllm", "8192:1024:8", None, "example/other:1"],
    "glm52-other-digest": [
        GLM, "tpu7x", 16, 2, "vllm", "8192:1024:8", None,
        "vllm/vllm-torchtpu@sha256:" + "0" * 64
    ],
    "q35-latency-other-image":
    [Q35, "tpu7x", 8, 1, "vllm", "8192:1024:8", "latency", "example/other:1"],
    "g26-other-image":
    [G26, "tpu7x", 8, 1, "vllm", "", None, "example/other@sha256:" + "1" * 64],
    # compatible: another slice lends only the TP.
    "glm52-bigger-slice": [GLM, "tpu7x", 32, 4, "vllm", "1024:1024:8"],
    "q36-bigger-slice": [Q36, "tpu7x", 16, 2, "vllm", "1024:1024:64"],
    "g26-smaller-slice": [G26, "tpu7x", 4, 1, "vllm", ""],
    "q35-27b-between-slices": [Q35_27B, "tpu7x", 4, 1, "vllm", ""],
    "g31-fp8-too-short": [G31_FP8, "tpu7x", 8, 1, "vllm", "100000:1000:1"],
    "glm52-wrong-hosts": [GLM, "tpu7x", 16, 1, "vllm", "8192:1024:8"],
    "q36-too-long-lends-tp": [Q36, "tpu7x", 16, 2, "vllm", "2000000:1000:1"],
    # none: nothing takes part, or everything is skipped.
    "q35-ep-only-elsewhere": [Q35, "tpu7x", 16, 2, "vllm", "1024:1024:8"],
    "q35-odd-devices": [Q35, "tpu7x", 3, 1, "vllm", ""],
    "glm52-zero-devices": [GLM, "tpu7x", 0, 1, "vllm", ""],
    "g31-bf16-not-the-checkpoint":
    ["google/gemma-4-31B-it", "tpu7x", 8, 1, "vllm", "1024:1024:64"],
    "glm52-alias-is-not-an-id": ["GLM-5.2", "tpu7x", 16, 2, "vllm", ""],
    "glm52-on-v6e": [GLM, "v6e-8", 16, 2, "vllm", ""],
    "glm52-unknown-accelerator": [GLM, "gpu-h100", 16, 2, "vllm", ""],
    "llama-no-vllm-torchtpu-config": [LLAMA, "v6e", 8, 1, "vllm", ""],
    "q3-32b-tpu-inference-only": [Q3_32B, "tpu7x", 2, 1, "vllm", ""],
    "glm52-sglang": [GLM, "tpu7x", 16, 2, "sglang", ""],
    "unknown-model": ["org/no-such-model", "tpu7x", 8, 1, "vllm", ""],
}


def _argv(args: list) -> list[str]:
    model, acc, devices, hosts, engine, points = args[:6]
    objective = args[6] if len(args) > 6 else None
    image = args[7] if len(args) > 7 else None
    argv = [
        "select", "--model", model, "--accelerator", acc, "--devices",
        str(devices), "--hosts",
        str(hosts), "--engine", engine, "--points", points
    ]
    if objective:
        argv += ["--objective", objective]
    if image:
        argv += ["--image", image]
    return argv


def _run(args: list) -> dict:
    out = io.StringIO()
    with redirect_stdout(out):
        rc = gc.main(_argv(args))
    if rc != 0:
        raise AssertionError(f"select exited {rc}")
    return json.loads(out.getvalue())


class SelectGoldenTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # The pages under test are the package's, whatever the shell sets.
        with mock.patch.dict(os.environ,
                             {"TPU_AGENT_SUITE_KNOWLEDGE_BASE_HOME": ""}):
            cls.results = {name: _run(args) for name, args in CASES.items()}

    def test_select_output_matches_the_checked_in_output(self):
        if os.environ.get("UPDATE_GOLDENS") == "1":
            EXPECTED.parent.mkdir(parents=True, exist_ok=True)
            EXPECTED.write_text(json.dumps(self.results, indent=2) + "\n")
        expected = json.loads(EXPECTED.read_text())
        self.assertEqual(
            set(expected), set(CASES), "cases and expected output differ; "
            "set UPDATE_GOLDENS=1 if intentional")
        for name, res in self.results.items():
            with self.subTest(case=name):
                self.assertEqual(res, expected[name],
                                 "set UPDATE_GOLDENS=1 if intentional")

    def test_the_cases_cover_every_match(self):
        self.assertEqual({r["match"]
                          for r in self.results.values()},
                         {"exact", "different_image", "compatible", "none"})

    def test_every_output_matches_the_selection_schema(self):
        for name, res in self.results.items():
            with self.subTest(case=name):
                self.assertEqual(gc.schema_errors(res, gc.SELECTION_SCHEMA),
                                 [])


class ShippedConfigSchemaTest(unittest.TestCase):

    def test_every_shipped_config_block_matches_the_config_schema(self):
        pages = sorted(gc.PAGE_DIR.glob(gc.MODEL_PAGE_GLOB))
        self.assertTrue(pages)
        blocks = 0
        for path in pages:
            _, configs = gc.parse_page(path.read_text())
            for item in configs:
                blocks += 1
                with self.subTest(page=path.stem,
                                  config=item["config"].get("id")):
                    self.assertEqual(gc.schema_errors(item["config"]), [])
        self.assertGreater(blocks, 0)


if __name__ == "__main__":
    unittest.main()
