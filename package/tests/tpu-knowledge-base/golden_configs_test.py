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
"""Golden Config pages: each model page holds its facts once, and holds them
in a shape an agent can deploy from or compare against."""

import importlib.util
import io
import json
import os
import pathlib
import tempfile
import unittest
from unittest import mock

_PACKAGE = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "golden_configs",
    _PACKAGE / "scripts" / "tpu-knowledge-base" / "golden_configs.py")
gc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gc)

FRONT = """---
entry: golden-config-toy
keyword: golden-config-toy
url: not applicable -- see Sources
authority: first-party-verified
retrieved: 2026-11-24
source_updated: 2026-11-24
generator: authored
model: {hf_id: org/Toy-8B, hf_revision: abc123, family: toy, license: apache-2.0, gated: false}
architecture: {kind: dense, layers: 2, attention: {type: gqa, q_heads: 8, kv_heads: 2, head_dim: 128}, special: [], params: {total: 8B}}
---
"""

FULL = """```yaml
id: toy-full
slice: {chip_gen: tpu7x, topology: 2x2x1, chips: 4, devices: 8, hosts: 1}
backend: vllm-torchtpu
completeness: full
image: vllm/vllm-torchtpu:v0.33.0
required: {env: {A: "1"}, args: ["--block-size 256"]}
tunable: {tp: 2, dp: 4, ep: false, max_num_seqs: 64}
runnable_as_written: "yes"
verification_state: source-checked
source: {kind: ci-baseline, repo: org/repo, sha: deadbee}
```
"""

PARTIAL = """```yaml
id: toy-partial
slice: {chip_gen: tpu7x, topology: 2x2x1, chips: 4, devices: 8, hosts: 1}
backend: vllm-torchtpu
completeness: partial
missing: [image, env]
runnable_as_written: "yes"
verification_state: source-checked
source: {kind: third-party-benchmark, url: https://example.com/run/1, retrieved: 2026-11-24}
```

```yaml
workload: {tool: benchmark_serving.py, dataset: random, isl: 1024, osl: 1024, concurrency: [64]}
```

| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip |
| :--- | ---: | ---: | ---: |
| 1k/1k | 64 | 4,000 | 1,000 |
"""


def _page(body: str) -> str:
    return FRONT + "\n" + body


class RunItTest(unittest.TestCase):

    def setUp(self):
        self.front, self.configs = gc.parse_page(_page(FULL))

    def test_the_command_is_built_from_the_fields(self):
        cmd = gc.render_run_it(self.front, self.configs[0]["config"])
        self.assertIn("-e A=1", cmd)
        self.assertIn("vllm/vllm-torchtpu:v0.33.0", cmd)
        self.assertIn("vllm serve org/Toy-8B", cmd)
        self.assertIn("--tensor-parallel-size=2", cmd)
        self.assertIn("--data-parallel-size=4", cmd)
        self.assertNotIn("--enable-expert-parallel", cmd)
        self.assertIn("--block-size 256", cmd)
        self.assertTrue(cmd.endswith("--port 8000"))

    def test_a_full_config_without_its_run_it_block_fails(self):
        errs = gc.check_config(self.front, self.configs[0])
        self.assertTrue(any("Run-it" in e for e in errs), errs)

    def test_a_full_config_with_its_run_it_block_passes(self):
        cmd = gc.render_run_it(self.front, self.configs[0]["config"])
        front, configs = gc.parse_page(_page(FULL +
                                             f"\n```bash\n{cmd}\n```\n"))
        self.assertEqual(gc.check_config(front, configs[0]), [])

    def test_a_gated_model_asks_for_a_token(self):
        self.front["model"]["gated"] = True
        cmd = gc.render_run_it(self.front, self.configs[0]["config"])
        self.assertIn("  -e HF_TOKEN \\\n", cmd)
        self.assertNotIn("<", cmd)  # pasted into bash as written

    def test_an_unknown_setting_must_go_in_args(self):
        self.configs[0]["config"]["tunable"]["mystery_knob"] = 1
        errs = gc.check_config(self.front, self.configs[0])
        self.assertTrue(any("unknown settings" in e for e in errs), errs)


class PartialTest(unittest.TestCase):

    def test_a_partial_config_with_a_table_passes(self):
        front, configs = gc.parse_page(_page(PARTIAL))
        self.assertEqual(gc.check_config(front, configs[0]), [])

    def test_a_partial_config_must_say_what_is_missing(self):
        front, configs = gc.parse_page(
            _page(PARTIAL.replace("missing: [image, env]\n", "")))
        errs = gc.check_config(front, configs[0])
        self.assertTrue(any("missing" in e for e in errs), errs)

    def test_a_partial_config_gets_no_run_it_block(self):
        body = PARTIAL.replace(
            "```\n\n```yaml\nworkload", "```\n\n```bash\nvllm serve x\n```\n\n"
            "```yaml\nworkload", 1)
        front, configs = gc.parse_page(_page(body))
        errs = gc.check_config(front, configs[0])
        self.assertTrue(any("no Run-it" in e for e in errs), errs)


class SliceAndTableTest(unittest.TestCase):

    def _errs(self, old, new):
        front, configs = gc.parse_page(_page(PARTIAL.replace(old, new)))
        return gc.check_config(front, configs[0])

    def test_tpu7x_has_two_devices_per_chip(self):
        errs = self._errs("devices: 8", "devices: 4")
        self.assertTrue(any("devices should be 8" in e for e in errs), errs)

    def test_the_topology_must_match_the_chip_count(self):
        errs = self._errs("topology: 2x2x1", "topology: 2x2x2")
        self.assertTrue(any("is not 4 chips" in e for e in errs), errs)

    def test_per_chip_is_the_slice_total_over_its_chips(self):
        errs = self._errs("| 1,000 |", "| 4,000 |")
        self.assertTrue(any("per chip" in e for e in errs), errs)

    def test_a_slice_needs_enough_hosts(self):
        errs = self._errs("hosts: 1}", "hosts: 0}")
        self.assertTrue(any("need at least 1 hosts" in e for e in errs), errs)

    def test_the_source_kind_is_one_of_the_known_kinds(self):
        errs = self._errs("kind: third-party-benchmark", "kind: blog-post")
        self.assertTrue(any("source kind" in e for e in errs), errs)

    def test_a_config_that_does_not_run_as_written_says_why(self):
        errs = self._errs('runnable_as_written: "yes"',
                          "runnable_as_written: partial")
        self.assertTrue(any("needs a reason" in e for e in errs), errs)

    def test_only_the_first_table_after_a_workload_is_its_table(self):
        body = PARTIAL + (
            "\n## Which config for which use case\n\n"
            "| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip |\n"
            "| --- | --- | --- | --- |\n| 1k/1k | 64 | 4,000 | 9 |\n")
        front, configs = gc.parse_page(_page(body))
        self.assertEqual(gc.check_config(front, configs[0]), [])

    def test_the_table_names_the_slice_chip_count(self):
        errs = self._errs("Output tok/s (4 chips)", "Output tok/s (8 chips)")
        self.assertTrue(any("should name 4 chips" in e for e in errs), errs)


class ReviewRulesTest(unittest.TestCase):
    """Rules added after review: raw values, fit, totals, recommendations,
    multi-host commands."""

    def _cfg(self, body=FULL):
        front, configs = gc.parse_page(_page(body))
        return front, configs[0]

    def test_raw_values_are_quoted_only_in_the_command(self):
        body = FULL.replace('args: ["--block-size 256"]',
                            "args: ['--limit-mm-per-prompt={\"image\":0}']")
        body = body.replace('env: {A: "1"}', 'env: {A: "x y"}')
        front, item = self._cfg(body)
        cmd = gc.render_run_it(front, item["config"])
        self.assertIn("-e A='x y'", cmd)
        self.assertIn("'--limit-mm-per-prompt={\"image\":0}'", cmd)

    def test_a_shell_quoted_value_is_rejected(self):
        body = FULL.replace('args: ["--block-size 256"]',
                            "args: [\"'--block-size=256'\"]")
        front, item = self._cfg(body)
        errs = gc.check_config(front, item)
        self.assertTrue(any("shell-quoted" in e for e in errs), errs)

    def test_tp_times_dp_fits_the_slice(self):
        front, item = self._cfg(FULL.replace("dp: 4", "dp: 8"))
        errs = gc.check_config(front, item)
        self.assertTrue(any("exceeds 8 devices" in e for e in errs), errs)

    def test_max_model_len_holds_the_workload(self):
        body = PARTIAL.replace(
            "backend: vllm-torchtpu",
            "backend: vllm-torchtpu\ntunable: {max_model_len: 1524}")
        front, configs = gc.parse_page(_page(body))
        errs = gc.check_config(front, configs[0])
        self.assertTrue(any("max_model_len 1524" in e for e in errs), errs)

    def test_total_per_chip_is_checked(self):
        body = PARTIAL.replace(
            "| Per chip |\n| :--- | ---: | ---: | ---: |\n| 1k/1k | 64 | 4,000 | 1,000 |",
            "| Per chip | Total tok/s (4 chips) | Total per chip |\n"
            "| :--- | ---: | ---: | ---: | ---: | ---: |\n| 1k/1k | 64 | 4,000 | 1,000 | 8,000 | 9 |"
        )
        front, configs = gc.parse_page(_page(body))
        errs = gc.check_config(front, configs[0])
        self.assertTrue(any("total per chip" in e for e in errs), errs)

    def test_a_total_only_table_is_accepted(self):
        body = PARTIAL.replace(
            "| ISL/OSL | Concurrency | Output tok/s (4 chips) | Per chip |\n| :--- | ---: | ---: | ---: |\n| 1k/1k | 64 | 4,000 | 1,000 |",
            "| Concurrency | Total tok/s per chip |\n| ---: | ---: |\n| 64 | 900 |"
        )
        front, configs = gc.parse_page(_page(body))
        self.assertEqual(gc.check_config(front, configs[0]), [])

    def test_a_recommendation_needs_a_basis(self):
        body = FULL.replace("completeness: full",
                            "completeness: full\nrecommended_for: [default]")
        front, item = self._cfg(body)
        item["run_it"] = gc.render_run_it(front, item["config"])
        errs = gc.check_config(front, item)
        self.assertTrue(any("needs a basis" in e for e in errs), errs)

    def test_only_a_full_config_can_be_recommended(self):
        body = PARTIAL.replace(
            "completeness: partial",
            "completeness: partial\nrecommended_for: [default]\nbasis: only-option\n"
            "basis_detail: the only config")
        front, configs = gc.parse_page(_page(body))
        errs = gc.check_config(front, configs[0])
        self.assertTrue(any("only a full config" in e for e in errs), errs)

    def test_one_default_per_model_slice_and_backend(self):
        cfg = FULL.replace(
            "completeness: full",
            "completeness: full\nrecommended_for: [default]\nbasis: only-option"
        )
        front, configs = gc.parse_page(_page(cfg))
        cmd = gc.render_run_it(front, configs[0]["config"])
        one = cfg + f"\n```bash\n{cmd}\n```\n"
        two = one + "\n" + one.replace("id: toy-full", "id: toy-full-2")
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "golden-config-toy.md"
            path.write_text(_page(two))
            errs = gc.check_page(path)
        self.assertTrue(any("more than one default" in e for e in errs), errs)

    def test_a_multi_host_command_runs_on_the_ray_head(self):
        body = FULL.replace(
            "topology: 2x2x1, chips: 4, devices: 8, hosts: 1",
            "topology: 2x2x2, chips: 8, devices: 16, hosts: 2")
        front, item = self._cfg(body)
        cmd = gc.render_run_it(front, item["config"])
        self.assertTrue(cmd.startswith("# 2 hosts: start a Ray cluster"))
        self.assertIn("export A=1", cmd)
        self.assertNotIn("docker run", cmd)


class RecommendedWorkloadsTest(unittest.TestCase):
    """A latency or throughput recommendation may repeat within a model,
    checkpoint, slice and backend only when the configs' recommended
    workloads claim no point in common."""

    def _two(self, first: str, second: str) -> list[str]:
        cfg = FULL.replace(
            "completeness: full",
            "completeness: full\nrecommended_for: [latency]\n"
            "basis: source-designated\nbasis_detail: the source says so"
            "@WORKLOADS@")
        front, configs = gc.parse_page(_page(cfg.replace("@WORKLOADS@", "")))
        cmd = gc.render_run_it(front, configs[0]["config"])
        run = f"\n```bash\n{cmd}\n```\n"
        page = (cfg.replace("@WORKLOADS@", first) + run + "\n" + cfg.replace(
            "@WORKLOADS@", second).replace("id: toy-full", "id: toy-full-2") +
                run)
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "golden-config-toy.md"
            path.write_text(_page(page))
            return gc.check_page(path)

    @staticmethod
    def _rw(*entries: str) -> str:
        return "\nrecommended_workloads:\n" + "".join(f"- {e}\n"
                                                      for e in entries)

    def test_two_latency_configs_need_workloads(self):
        errs = self._two("", "")
        self.assertTrue(
            any("give each its recommended_workloads" in e for e in errs),
            errs)

    def test_disjoint_concurrencies_pass(self):
        self.assertEqual(
            self._two(self._rw("{isl: 8192, osl: 1024, concurrency: [4, 8]}"),
                      self._rw("{isl: 8192, osl: 1024, concurrency: [32]}")),
            [])

    def test_the_same_concurrency_on_another_workload_passes(self):
        self.assertEqual(
            self._two(self._rw("{isl: 8192, osl: 1024, concurrency: [8]}"),
                      self._rw("{isl: 1024, osl: 8192, concurrency: [8]}")),
            [])

    def test_a_shared_point_fails(self):
        errs = self._two(
            self._rw("{isl: 8192, osl: 1024, concurrency: [4, 8]}"),
            self._rw("{concurrency: [8, 16]}"))  # no lengths: any workload
        self.assertTrue(
            any("share ['8192/1024 concurrency 8']" in e for e in errs), errs)

    def test_a_workload_lists_whole_concurrencies_once(self):
        for bad in ("{concurrency: []}", "{concurrency: [8, 8]}",
                    "{concurrency: [0]}", "{isl: 8k, concurrency: [8]}",
                    "{concurrency: [8], rate: 2}"):
            body = FULL.replace(
                "completeness: full",
                "completeness: full\nrecommended_for: [latency]\n"
                "basis: only-option\nbasis_detail: x" + self._rw(bad))
            front, configs = gc.parse_page(_page(body))
            configs[0]["run_it"] = gc.render_run_it(front,
                                                    configs[0]["config"])
            errs = gc.check_config(front, configs[0])
            self.assertTrue(any("recommended workload" in e for e in errs),
                            (bad, errs))

    def test_workloads_need_a_latency_or_throughput_recommendation(self):
        body = FULL.replace(
            "completeness: full",
            "completeness: full" + self._rw("{concurrency: [1, 8]}"))
        front, configs = gc.parse_page(_page(body))
        configs[0]["run_it"] = gc.render_run_it(front, configs[0]["config"])
        errs = gc.check_config(front, configs[0])
        self.assertTrue(
            any("needs a latency or throughput" in e for e in errs), errs)

    def test_nearest_point_is_on_a_log_scale(self):
        cfg = {
            "recommended_workloads": [{
                "isl": 8192,
                "osl": 1024,
                "concurrency": [4, 8, 16]
            }]
        }
        # 8 and 16 meet at 11.3 on a log scale, not at 12.
        self.assertEqual(gc._fit(cfg, (8192, 1024, 12))[2], 16)
        self.assertEqual(gc._fit(cfg, (8192, 1024, 11))[2], 8)
        tie = {"recommended_workloads": [{"concurrency": [4, 16]}]}
        self.assertEqual(gc._fit(tie, (8192, 1024, 8))[2], 16)  # the higher
        self.assertEqual(gc._fit(cfg, (8192, 1024, 1))[2], 4)
        key, _, x = gc._fit(cfg, (8192, 1024, 8))
        self.assertEqual((key[:2], x), ((0, 0), 8))


class SelectTest(unittest.TestCase):
    """`select` on the shipped pages: what onboarding's preflight gets."""

    def setUp(self):
        # The pages under test are the package's, whatever the shell sets.
        patcher = mock.patch.dict(os.environ,
                                  {"TPU_AGENT_SUITE_KNOWLEDGE_BASE_HOME": ""})
        patcher.start()
        self.addCleanup(patcher.stop)

    def _select(self, model, devices, points, **kw):
        kw.setdefault("hosts", 1)
        return gc.select(model, kw.pop("accelerator", "tpu7x"), devices,
                         kw.pop("hosts"), kw.pop("engine", "vllm"), points,
                         **kw)

    def test_glm52_on_its_slice_takes_the_default(self):
        res = self._select("zai-org/GLM-5.2-FP8",
                           16,
                           "8192:1024:8",
                           hosts=2,
                           accelerator="v7x")
        self.assertEqual(res["match"], "exact")
        self.assertEqual(res["config_id"],
                         "glm52-fp8-tpu7x8-vtt-tp16dcp8-mtp3-agentx")
        args = res["deployment"]["engine_args"]
        self.assertEqual(args["tensor_parallel_size"], 16)
        self.assertEqual(args["decode_context_parallel_size"], "8")
        self.assertEqual(args["speculative_config"], {
            "method": "mtp",
            "num_speculative_tokens": 3
        })
        self.assertTrue(args["enable_prefix_caching"])
        env = res["deployment"]["env"]
        self.assertEqual(env["VLLM_DCP_Q_REPLICATE"], "1")
        # The deployment sets how its hosts find each other.
        self.assertNotIn("TPU_MULTIHOST_BACKEND", env)
        self.assertTrue(
            res["deployment"]["image"].startswith("vllm/vllm-torchtpu:"))

    def test_qwen35_latency_follows_the_concurrency_ranges(self):
        low = self._select("Qwen/Qwen3.5-397B-A17B-FP8",
                           8,
                           "8192:1024:8",
                           objective="latency")
        high = self._select("Qwen/Qwen3.5-397B-A17B-FP8",
                            8,
                            "8192:1024:128",
                            objective="latency")
        self.assertEqual(low["config_id"], "q35-397b-tpu7x4-vtt-tp8ep-ci")
        self.assertIn("8192/1024, concurrency 8 (exact)", low["picked_by"])
        self.assertEqual(high["config_id"], "q35-397b-tpu7x4-vtt-tp2dp4ep-ci")
        between = self._select("Qwen/Qwen3.5-397B-A17B-FP8",
                               8,
                               "8192:1024:24",
                               objective="latency")
        self.assertEqual(between["config_id"],
                         "q35-397b-tpu7x4-vtt-tp2dp4ep-ci")
        self.assertIn("nearest", between["picked_by"])

    def test_qwen35_without_an_objective_takes_the_default(self):
        res = self._select("Qwen/Qwen3.5-397B-A17B-FP8", 8, "1024:8192:512")
        self.assertEqual(res["config_id"], "q35-397b-tpu7x4-vtt-tp1dp8ep-ci")
        self.assertEqual(res["deployment"]["engine_args"]["api_server_count"],
                         1)

    def test_a_checkpoint_only_matches_itself(self):
        # The page's CI config serves the FP8 checkpoint, not the BF16 model.
        self.assertEqual(
            self._select("google/gemma-4-31B-it", 8, "1024:1024:64")["match"],
            "none")
        self.assertEqual(
            self._select("RedHatAI/gemma-4-31B-it-FP8-Dynamic", 8,
                         "1024:1024:64")["match"], "exact")

    def test_only_onboarding_backends_are_chosen(self):
        # Llama's configs are tpu-inference and sglang-jax.
        self.assertEqual(
            self._select("meta-llama/Llama-3.3-70B-Instruct",
                         8,
                         "1000:1000:64",
                         accelerator="v6e")["match"], "none")
        self.assertEqual(
            self._select("zai-org/GLM-5.2-FP8",
                         16,
                         "8192:1024:8",
                         hosts=2,
                         engine="sglang")["match"], "none")

    def test_a_config_too_short_for_the_points_is_skipped(self):
        res = self._select("zai-org/GLM-5.2-FP8",
                           16,
                           "8192:1024:8",
                           hosts=2,
                           objective="throughput")
        self.assertEqual(res["config_id"],
                         "glm52-fp8-tpu7x8-vtt-tp16dcp8-mtp3-agentx")
        res = self._select("zai-org/GLM-5.2-FP8", 16, "300000:1024:8", hosts=2)
        self.assertEqual(res["config_id"],
                         "glm52-fp8-tpu7x8-vtt-tp16dcp8-mtp3-agentx")
        self.assertTrue(any("max_model_len 9216" in s for s in res["skipped"]),
                        res["skipped"])
        self.assertNotIn("glm52-fp8-tpu7x8-vtt-tp1dp16ep-ci",
                         res["candidates"])

    def test_points_no_config_holds_give_none(self):
        # Every Qwen3.5 config's max_model_len is 10240 or less.
        res = self._select("Qwen/Qwen3.5-397B-A17B-FP8", 8, "16384:1024:8")
        self.assertEqual(res["match"], "none")
        self.assertTrue(res["skipped"])

    def test_a_point_below_one_is_ignored(self):
        self.assertEqual(gc._points("0:1024:8,8192:1024:0"), (None, None))
        self.assertEqual(gc._points("8192:1024:8,0:1:1"),
                         (9216, (8192, 1024, 8)))

    def test_another_slice_gives_only_the_tp(self):
        res = self._select("zai-org/GLM-5.2-FP8", 32, "8192:1024:8", hosts=4)
        self.assertEqual(res["match"], "compatible")
        self.assertEqual(res["deployment"],
                         {"engine_args": {
                             "tensor_parallel_size": 16
                         }})

    def test_an_expert_parallel_layout_is_not_compatible_elsewhere(self):
        # TP1 x DP8 + EP keeps 1/8 of the experts per device; its TP alone on
        # another slice would not hold them.
        res = self._select("Qwen/Qwen3.5-397B-A17B-FP8",
                           16,
                           "8192:1024:8",
                           hosts=2)
        self.assertEqual(res["match"], "none")
        self.assertTrue(all("expert parallelism" in s for s in res["skipped"]),
                        res["skipped"])

    def test_an_exact_match_pins_the_image_to_its_digest(self):
        res = self._select("zai-org/GLM-5.2-FP8", 16, "", hosts=2)
        self.assertEqual(
            res["deployment"]["image_ref"], "vllm/vllm-torchtpu@sha256:"
            "77a50a5283f91497c60f80ab1319b68d63e046afd216ea5c02bc0f523f382047")
        self.assertEqual(gc._pinned("host:5000/repo", "sha256:ab"),
                         "host:5000/repo@sha256:ab")
        self.assertIsNone(gc._pinned("repo:tag", None))

    def test_select_writes_its_out_file_into_a_new_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "inference" / "golden_config.json"
            with mock.patch("sys.stdout", io.StringIO()):
                rc = gc.main([
                    "select", "--model", "zai-org/GLM-5.2-FP8",
                    "--accelerator", "v7x", "--devices", "16", "--hosts", "2",
                    "--engine", "vllm", "--points", "8192:1024:8", "--out",
                    str(out)
                ])
            self.assertEqual(rc, 0)
            res = json.loads(out.read_text())
        self.assertEqual(res["match"], "exact")
        self.assertEqual(res["config_id"],
                         "glm52-fp8-tpu7x8-vtt-tp16dcp8-mtp3-agentx")

    def test_another_image_drops_the_env(self):
        res = self._select("zai-org/GLM-5.2-FP8",
                           16,
                           "8192:1024:8",
                           hosts=2,
                           image="registry.example/other:tag")
        self.assertEqual(res["match"], "different_image")
        self.assertEqual(res["deployment"]["image"],
                         "registry.example/other:tag")
        self.assertEqual(res["deployment"]["env"], {})
        self.assertEqual(
            res["deployment"]["engine_args"]["tensor_parallel_size"], 16)

    def test_flags_parse_to_engine_args(self):
        self.assertEqual(gc._flag("--max-logprobs=0"), ("max_logprobs", "0"))
        self.assertEqual(gc._flag("--no-enable-prefix-caching"),
                         ("enable_prefix_caching", False))
        self.assertEqual(gc._flag("--enable-auto-tool-choice"),
                         ("enable_auto_tool_choice", True))
        self.assertEqual(gc._flag("--block-size 256"), ("block_size", "256"))
        self.assertEqual(gc._flag("--tool-call-parser=glm47"),
                         ("tool_call_parser", "glm47"))

    def test_values_stay_strings_but_json_objects_parse(self):
        self.assertEqual(gc._flag("--revision=1e5"), ("revision", "1e5"))
        self.assertEqual(gc._flag("--served-model-name=123"),
                         ("served_model_name", "123"))
        self.assertEqual(gc._flag('--limit-mm-per-prompt={"image":0}'),
                         ("limit_mm_per_prompt", {
                             "image": 0
                         }))

    def test_the_same_image_written_another_way_keeps_the_env(self):
        digest = ("sha256:77a50a5283f91497c60f80ab1319b68d63e046afd216ea5c02"
                  "bc0f523f382047")
        for image in (f"vllm/vllm-torchtpu@{digest}",
                      f"docker.io/vllm/vllm-torchtpu@{digest}",
                      "docker.io/vllm/vllm-torchtpu:"
                      "nightly-20261124-ec99d51-v0.33.0"):
            res = self._select("zai-org/GLM-5.2-FP8",
                               16,
                               "8192:1024:8",
                               hosts=2,
                               image=image)
            self.assertEqual(res["match"], "exact", image)
            self.assertTrue(res["deployment"]["env"], image)
            # The caller's spelling of the image is the one returned.
            self.assertEqual(res["deployment"]["image"], image)
            self.assertTrue(res["deployment"]["image_ref"].endswith(digest),
                            image)

    def test_a_mirror_of_the_same_digest_is_the_image_returned(self):
        # Step 2b's pull-failure fallback reruns select with the image the
        # cluster can pull; select must not hand the page's image back.
        digest = ("sha256:77a50a5283f91497c60f80ab1319b68d63e046afd216ea5c02"
                  "bc0f523f382047")
        mirror = f"us-docker.pkg.dev/example/mirror/vllm-torchtpu@{digest}"
        res = self._select("zai-org/GLM-5.2-FP8",
                           16,
                           "8192:1024:8",
                           hosts=2,
                           image=mirror)
        self.assertEqual(res["match"], "exact")
        self.assertEqual(res["deployment"]["image"], mirror)
        self.assertEqual(res["deployment"]["image_ref"], mirror)
        self.assertTrue(res["deployment"]["env"])
        res = self._select("zai-org/GLM-5.2-FP8",
                           16,
                           "8192:1024:8",
                           hosts=2,
                           image="vllm/vllm-torchtpu@sha256:" + "0" * 64)
        self.assertEqual(res["match"], "different_image")

    def test_a_workload_without_lengths_is_not_an_exact_fit(self):
        res = self._select("zai-org/GLM-5.2-FP8",
                           16,
                           "8192:1024:8",
                           hosts=2,
                           objective="latency")
        self.assertNotIn("(exact)", res["picked_by"])
        self.assertIn("gives no lengths", res["picked_by"])
        cfg = {
            "recommended_workloads": [{
                "dataset": "traces",
                "concurrency": [8]
            }, {
                "isl": 1024,
                "osl": 8192,
                "concurrency": [64]
            }]
        }
        # The workload with lengths wins, however far its concurrency.
        self.assertEqual(gc._fit(cfg, (8192, 1024, 8))[2], 64)

    def test_accelerator_spellings(self):
        for name in ("v7x", "tpu7x", "tpu7x-standard-4t", "TPU7x"):
            self.assertEqual(gc.normalize_accelerator(name), "tpu7x")
        self.assertEqual(gc.normalize_accelerator("v6e-8"), "v6e")
        for name in ("v5litepod-8", "tpu-v5-lite-podslice", "v5e"):
            self.assertEqual(gc.normalize_accelerator(name), "v5e")
        self.assertEqual(gc.normalize_accelerator("v5p-8"), "v5p")
        for name, gen in (("ironwood", "tpu7x"), ("v7", "tpu7x"),
                          ("trillium", "v6e"), ("ct5e-hightpu-4t", "v5e"),
                          ("ct4p-hightpu-4t", "v4"), ("ct6e-standard-4t",
                                                      "v6e"),
                          ("ct5lp-hightpu-8t", "v5e"), ("ct5p-hightpu-4t",
                                                        "v5p")):
            self.assertEqual(gc.normalize_accelerator(name), gen)


def _cfg(cid, devices, tp, *, rec=None, full=True, mml=None, wl=None):
    """A config entry as select reads it, on tpu7x with vllm-torchtpu."""
    hosts = max(1, devices // 8)
    tunable = {"tp": tp, "dp": devices // tp}
    if mml:
        tunable["max_model_len"] = mml
    cfg = {
        "id": cid,
        "slice": {
            "chip_gen": "tpu7x",
            "topology": f"x{devices}",
            "chips": devices // 2,
            "devices": devices,
            "hosts": hosts
        },
        "backend": "vllm-torchtpu",
        "completeness": "full" if full else "partial",
        "image": "vllm/vllm-torchtpu:v1",
        "tunable": tunable,
        "source": {
            "kind": "ci-baseline"
        },
        "verification_state": "source-checked",
    }
    if rec:
        cfg["recommended_for"] = rec
    if wl:
        cfg["recommended_workloads"] = wl
    return {
        "page": "golden-config-toy",
        "front": {
            "model": {
                "hf_id": "org/m"
            }
        },
        "config": cfg
    }


class SelectRulesTest(unittest.TestCase):
    """`select` on hand-made configs, for rules the shipped pages do not
    exercise."""

    def test_a_config_without_workloads_comes_after_one_near_the_request(self):
        configs = [
            _cfg("bare", 8, 8, rec=["latency"]),
            _cfg("near",
                 16,
                 4,
                 rec=["latency"],
                 wl=[{
                     "isl": 8192,
                     "osl": 1024,
                     "concurrency": [16]
                 }]),
        ]
        res = gc.select("org/m",
                        "tpu7x",
                        32,
                        4,
                        "vllm",
                        "8192:1024:24",
                        objective="latency",
                        configs=configs)
        self.assertEqual(res["config_id"], "near")

    def test_defaults_among_compatible_candidates_follow_the_points(self):
        configs = [
            _cfg("a",
                 8,
                 8,
                 rec=["default", "latency"],
                 wl=[{
                     "isl": 8192,
                     "osl": 1024,
                     "concurrency": [4]
                 }]),
            _cfg("b",
                 16,
                 4,
                 rec=["default", "latency"],
                 wl=[{
                     "isl": 8192,
                     "osl": 1024,
                     "concurrency": [256]
                 }]),
        ]
        res = gc.select("org/m",
                        "tpu7x",
                        32,
                        4,
                        "vllm",
                        "8192:1024:256",
                        configs=configs)
        self.assertEqual((res["match"], res["config_id"]), ("compatible", "b"))

    def test_a_partial_config_still_lends_its_tp(self):
        res = gc.select("org/m",
                        "tpu7x",
                        16,
                        2,
                        "vllm",
                        "",
                        configs=[_cfg("p", 8, 4, full=False)])
        self.assertEqual(res["match"], "compatible")
        self.assertEqual(res["deployment"]["engine_args"],
                         {"tensor_parallel_size": 4})

    def test_a_lent_config_is_not_also_skipped(self):
        res = gc.select("org/m",
                        "tpu7x",
                        16,
                        2,
                        "vllm",
                        "",
                        configs=[_cfg("p", 8, 4, full=False)])
        self.assertEqual(res["skipped"], [])
        self.assertIn("not a full config", res["reason"])

    def test_a_config_without_a_tp(self):
        full = _cfg("f", 8, 1)
        del full["config"]["tunable"]["tp"]
        res = gc.select("org/m", "tpu7x", 16, 2, "vllm", "", configs=[full])
        # A full config without a TP runs at vLLM's default, TP 1.
        self.assertEqual(res["deployment"]["engine_args"],
                         {"tensor_parallel_size": 1})
        res = gc.select("org/m", "tpu7x", 8, 1, "vllm", "", configs=[full])
        self.assertEqual(res["match"], "exact")
        self.assertEqual(
            res["deployment"]["engine_args"]["tensor_parallel_size"], 1)
        partial = _cfg("p", 8, 1, full=False)
        del partial["config"]["tunable"]["tp"]
        res = gc.select("org/m", "tpu7x", 16, 2, "vllm", "", configs=[partial])
        self.assertEqual(res["match"], "none")
        self.assertEqual(res["skipped"],
                         ["p: not a full config; no TP to lend"])

    def test_an_args_token_keeps_the_typed_tunable_value(self):
        # The Gemma CI config passes --max-num-seqs=512 in args too.
        res = gc.select("RedHatAI/gemma-4-31B-it-FP8-Dynamic", "tpu7x", 8, 1,
                        "vllm", "1024:1024:64")
        self.assertEqual(res["deployment"]["engine_args"]["max_num_seqs"], 512)

    def test_a_config_too_short_on_this_slice_still_lends_its_tp(self):
        res = gc.select("org/m",
                        "tpu7x",
                        8,
                        1,
                        "vllm",
                        "16384:1024:8",
                        configs=[_cfg("s", 8, 8, mml=9216)])
        self.assertEqual(res["match"], "compatible")
        self.assertIn("max_model_len 9216", res["reason"])


class ShippedPagesTest(unittest.TestCase):

    def test_every_golden_config_page_and_the_index_check_clean(self):
        self.assertEqual(gc.check_all(), [])

    def test_the_index_renders_from_a_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            front, configs = gc.parse_page(_page(FULL))
            cmd = gc.render_run_it(front, configs[0]["config"])
            (tmp / "golden-config-toy.md").write_text(
                _page(FULL + f"\n```bash\n{cmd}\n```\n"))
            with mock.patch.object(gc, "PAGE_DIR", tmp):
                index = gc.render_index()
        self.assertIn("`org/Toy-8B`", index)
        self.assertIn("tpu7x 2x2x1 (4 chips): vllm-torchtpu", index)
        self.assertIn("`index.py get golden-config-toy`", index)


if __name__ == "__main__":
    unittest.main()
