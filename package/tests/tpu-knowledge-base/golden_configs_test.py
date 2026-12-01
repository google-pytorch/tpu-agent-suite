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
