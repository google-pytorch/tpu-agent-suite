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
"""CPU tests for core/jobdata.py, core/derive.py, core/cells.py and core/deploy.py: serve args, overrides, reference derivations, recipes and env audit.

Run from scripts/workload-microbenchmark/: `python3 -m unittest discover tests`.
"""

import glob
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)

from core import cells  # noqa: E402
from core import derive  # noqa: E402
from core import jobdata  # noqa: E402
from core import jobdata_agentx  # noqa: E402
from core import project  # noqa: E402
from core import report  # noqa: E402
from core.deploy import prefix_caching_known  # noqa: E402
from core.deploy import Deploy, apply_overrides, deploy_from_args  # noqa: E402


class ServeArgs(unittest.TestCase):

    def test_array_form_with_appended_flag_and_redirect(self):
        script = '''VLLM_ARGS=(
  vllm serve "$MODEL_PATH"
  --tensor-parallel-size=16
  --block-size=256
  --async-scheduling
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
  "${OFFLOAD_ARGS[@]}"
)
"${VLLM_ARGS[@]}" --no-dcp-q-replicate 2>&1 | tee "$LOG"
'''
        args, model = jobdata_agentx._parse_serve_args(script)
        self.assertEqual(model, ["$MODEL_PATH"])
        self.assertEqual(args["tensor-parallel-size"], "16")
        self.assertIs(args["async-scheduling"], True)
        self.assertIs(args["no-dcp-q-replicate"], True)  # not "2>&1"
        self.assertEqual(
            json.loads(args["speculative-config"])["method"], "mtp")

    def test_plain_line_form(self):
        args, _ = jobdata_agentx._parse_serve_args(
            "vllm serve m --max-num-seqs 8 --enable-prefix-caching > log")
        self.assertEqual(args, {
            "max-num-seqs": "8",
            "enable-prefix-caching": True
        })


class Recompute(unittest.TestCase):
    D = Deploy(block_size=256,
               dcp=16,
               prefix_caching=True,
               spec_method="mtp",
               spec_tokens=3)

    def _req(self, conv, isl, osl, phase="profiling"):
        return {"conv": conv, "isl": isl, "osl": osl, "phase": phase}

    def test_floor_is_one_block_plus_misalignment_with_eagle_drop(self):
        # prior turn 100,000 + 200 out; next prompt appends 500 tokens
        reqs = [
            self._req("a", 100_000, 200, "warmup"),
            self._req("a", 100_700, 50)
        ]
        r = cells.recompute(reqs, self.D)[0]
        G = 4096
        self.assertEqual(r["hit"], (100_200 // G) * G -
                         G)  # full blocks of the prefix, minus one
        self.assertTrue(G < r["computed"] <= 2 * G + 700)

    def test_no_eagle_no_drop(self):
        d = Deploy(block_size=256, dcp=16, prefix_caching=True)
        reqs = [
            self._req("a", 100_000, 200, "warmup"),
            self._req("a", 100_700, 50)
        ]
        self.assertEqual(
            cells.recompute(reqs, d)[0]["hit"], (100_200 // 4096) * 4096)

    def test_cold_request_computes_everything(self):
        r = cells.recompute([self._req("b", 50_000, 10)], self.D)[0]
        self.assertEqual(r["computed"], 50_000)

    def test_block_granularity_scales_with_dcp(self):
        self.assertEqual(self.D.cache_block_tokens, 4096)
        self.assertEqual(
            apply_overrides(self.D, {
                "dcp": "8"
            }).cache_block_tokens, 2048)


class Overrides(unittest.TestCase):

    def test_unknown_key_is_an_error(self):
        with self.assertRaises(ValueError):
            apply_overrides(Deploy(), {"dcpp": "8"})

    def test_env_overrides_do_not_touch_deploy(self):
        self.assertEqual(apply_overrides(Deploy(dcp=2), {"env.X": "1"}),
                         Deploy(dcp=2))


class CarriedServedArgs(unittest.TestCase):
    """The recurrent-state dtype the server ran with reaches every twin, adapter or not."""

    def _snap(self):
        p = sorted(
            glob.glob(
                os.path.join(SCRIPTS, "Qwen3.5-397B-A17B-FP8", "config",
                             "*.source.json")))
        if not p:
            self.skipTest("no Qwen3.5-397B-A17B-FP8 reference snapshot")
        return json.load(open(p[0]))

    def test_mamba_ssm_cache_dtype_is_carried(self):
        snap = self._snap()
        snap["recipe"]["server_args"]["mamba-ssm-cache-dtype"] = "bfloat16"
        cfg = derive.derive(snap, "Qwen3.5-397B-A17B-FP8")
        tw = project.project(cfg, snap,
                             derive.load_model("Qwen3.5-397B-A17B-FP8"), 8)
        self.assertEqual(tw["twin"]["server_args"]["mamba-ssm-cache-dtype"],
                         "bfloat16")

    def test_absent_flag_is_not_invented(self):
        snap = self._snap()
        cfg = derive.derive(snap, "Qwen3.5-397B-A17B-FP8")
        tw = project.project(cfg, snap,
                             derive.load_model("Qwen3.5-397B-A17B-FP8"), 8)
        self.assertNotIn("mamba-ssm-cache-dtype", tw["twin"]["server_args"])


def _reference():
    p = sorted(
        glob.glob(
            os.path.join(SCRIPTS, "GLM-5.2-FP8", "config", "*.source.json")))
    return json.load(open(p[0])) if p else None


@unittest.skipIf(_reference() is None, "no GLM-5.2-FP8 reference snapshot")
class GlmReference(unittest.TestCase):
    snap = _reference()

    def _twin(self, world=8):
        cfg = derive.derive(self.snap, "GLM-5.2-FP8")
        return cfg, project.project(cfg, self.snap,
                                    derive.load_model("GLM-5.2-FP8"), world)

    def test_mirror_mode_scales_nothing_and_spans_hosts(self):
        """twin_world == the served world: only the layer count shrinks; nothing deviates."""
        cfg, tw = self._twin(16)
        f, hf, sv = cfg["facts"], tw["twin"]["hf_overrides"], tw["twin"][
            "server_args"]
        self.assertEqual(tw["mode"], "mirror")
        self.assertEqual((tw["twin"]["multihost"], tw["twin"]["hosts"]),
                         (True, 2))
        self.assertEqual(tw["context_scale"], 1.0)
        self.assertEqual((hf["num_attention_heads"], hf["n_routed_experts"],
                          hf["num_experts_per_tok"], hf["intermediate_size"]),
                         (f["heads"], f["experts"], f["topk"], f["dense_ffn"]))
        self.assertEqual(
            (sv["tensor-parallel-size"], sv["decode-context-parallel-size"]),
            (cfg["deploy"]["tp"], cfg["deploy"]["dcp"]))
        self.assertEqual(hf["num_hidden_layers"], 3)
        self.assertEqual([
            r["per_rank"]
            for r in tw["projection"] if r["status"] == "deviation"
        ], [])
        _, sc = self._twin(8)
        self.assertEqual((sc["mode"], sc["twin"]["multihost"]),
                         ("scaled", False))

    def test_twin_keeps_the_block_count_the_server_logged(self):
        snap = {
            **self.snap, "log": {
                **self.snap["log"], "kv_num_blocks": 4559
            }
        }
        cfg = derive.derive(snap, "GLM-5.2-FP8")
        tw = project.project(cfg, snap, derive.load_model("GLM-5.2-FP8"), 8)
        self.assertEqual(tw["twin"]["server_args"]["num-gpu-blocks-override"],
                         4559)

    def test_twin_rule_preserves_per_rank_shapes(self):
        """global' / degree' == global / degree for every scaled tensor."""
        cfg, tw = self._twin()
        d, f, t = cfg["deploy"], cfg["facts"], tw
        hf, sv = tw["twin"]["hf_overrides"], tw["twin"]["server_args"]
        ep_real, ep_twin = d["tp"] * d["dp"], sv["tensor-parallel-size"] * sv[
            "data-parallel-size"]
        self.assertEqual(
            hf["num_attention_heads"] // sv["tensor-parallel-size"],
            f["heads"] // d["tp"])
        self.assertEqual(hf["n_routed_experts"] // ep_twin,
                         f["experts"] // ep_real)
        self.assertEqual(hf["num_experts_per_tok"] / ep_twin,
                         f["topk"] / ep_real)
        self.assertEqual(hf["intermediate_size"] // sv["tensor-parallel-size"],
                         f["dense_ffn"] // d["tp"])
        # the per-rank KV page is the served one (page-granular work matches), and so is the
        # per-rank KV pool; the prefix-cache block (block x DCP) is not used by forward_run
        self.assertEqual(sv["block-size"], d["block_size"])
        pool = {
            r["per_rank"]: r
            for r in tw["projection"]
        }["kv_pool_tokens_per_rank"]
        self.assertEqual(pool["real"], pool["twin"])
        self.assertEqual(t["layers"], ["dense_idx", "moe_idx", "moe"])
        # every row the rule controls matches; only group-size rows and the shared expert deviate
        dev = {
            r["per_rank"]
            for r in tw["projection"] if r["status"] == "deviation"
        }
        self.assertEqual(
            dev, {
                "heads_in_attention", "indexer_merge_width",
                "shared_expert_ffn_per_rank"
            })
        self.assertEqual(hf["index_topk_pattern"], ["F", "F", "S"])

    def test_fp8_skip_list_follows_layer_kind(self):
        """Routers, indexer projections and MTP projections keep their served dtype in the twin."""
        q = self._twin()[1]["twin"]["hf_overrides"]["quantization_config"]
        skip = set(q["modules_to_not_convert"])
        self.assertIn("model.layers.1.mlp.gate",
                      skip)  # twin layer 1 = MoE + indexer
        self.assertIn("model.layers.1.self_attn.indexers_proj", skip)
        self.assertNotIn("model.layers.2.self_attn.indexers_proj",
                         skip)  # reuse layer
        self.assertIn("model.layers.3.eh_proj",
                      skip)  # MTP layer is id 3 in the twin
        self.assertFalse(any(m.startswith("model.layers.4") for m in skip))

    def test_counts_reproduce_the_server(self):
        c = derive.derive(self.snap, "GLM-5.2-FP8")["cells"]
        self.assertAlmostEqual(c["recompute"]["model_over_server"],
                               1.0,
                               delta=0.03)
        self.assertAlmostEqual(sum(p["weight"] for p in c["prefill_cells"]),
                               1.0,
                               delta=0.01)
        self.assertAlmostEqual(sum(q["weight"] for q in c["decode_cells"]),
                               1.0,
                               delta=0.01)

    def test_dcp1_is_refused_with_alternatives(self):
        cfg = derive.derive(self.snap, "GLM-5.2-FP8", {"dcp": "1"})
        self.assertFalse(cfg["feasibility"]["feasible"])
        self.assertNotIn("cells", cfg)
        self.assertGreater(
            cfg["feasibility"]["kv"]["min_dcp_for_recorded_peak"], 1)

    def test_scheduling_override_is_labelled_L2(self):
        cfg = derive.derive(self.snap, "GLM-5.2-FP8", {"mnbt": "8192"})
        self.assertTrue(cfg["decidable_at"].startswith("L1 per-layer"))
        self.assertEqual(
            derive.derive(
                self.snap, "GLM-5.2-FP8",
                {"env.TPU_STREAMIDX_CHUNK_TOKENS": "128"})["decidable_at"],
            "L1")

    def _with_header(self, cfg):
        return {
            "_header": {
                "generated_by": "test",
                "generated_at": "2026-01-01",
                "harness_commit": "abc1234",
                "snapshot": "snap.json",
            },
            **cfg,
        }

    def test_report_bars_and_worked_example_with_server_metrics(self):
        cfg = self._with_header(derive.derive(self.snap, "GLM-5.2-FP8"))
        bars = report.bars(cfg, self.snap, "GLM-5.2-FP8")
        expect0 = bars["cases"][0]["expect"]
        self.assertIn("cells.recompute.model_over_server", expect0)
        self.assertIn("closure_G0.ratio", expect0)
        dcp1_cases = [
            c for c in bars["cases"] if c.get("overrides") == {
                "dcp": "1"
            }
        ]
        self.assertEqual(len(dcp1_cases), 1)
        self.assertEqual(dcp1_cases[0]["expect"]["feasibility.feasible"],
                         {"eq": False})
        self.assertIn("feasibility.kv.min_dcp_for_recorded_peak",
                      dcp1_cases[0]["expect"])
        for case in bars["cases"]:
            c_case = derive.derive(self.snap, "GLM-5.2-FP8",
                                   case.get("overrides", {}))
            self.assertEqual(report.check(c_case, case["expect"]), [])
        example_md = report.worked_example(cfg, self.snap)
        self.assertIn(f"{self.snap['server']['profiling_duration_s']:.0f} s.",
                      example_md)
        self.assertIn("(ratio ", example_md)
        self.assertNotIn("N/A (not recorded)", example_md)

        # Recorded KV peak that exceeds every TP divisor still emits the dcp=1 refusal bar.
        snap_over = {
            **self.snap,
            "server": {
                **self.snap["server"],
                "kv_usage": {
                    "max": 99.0
                },
            },
        }
        cfg_over = self._with_header(derive.derive(snap_over, "GLM-5.2-FP8"))
        self.assertIsNone(
            cfg_over["feasibility"]["kv"]["min_dcp_for_recorded_peak"])
        bars_over = report.bars(cfg_over, snap_over, "GLM-5.2-FP8")
        dcp1_over = [
            c for c in bars_over["cases"] if c.get("overrides") == {
                "dcp": "1"
            }
        ]
        self.assertEqual(len(dcp1_over), 1)
        self.assertEqual(dcp1_over[0]["expect"],
                         {"feasibility.feasible": {
                             "eq": False
                         }})

    def test_missing_server_metrics_keeps_replay_bar_fail_closed_and_formats_worked_example(
            self):
        cases = (
            ({}, False),
            ({
                "prompt_tokens_computed": 0.0,
                "profiling_duration_s": None,
                "iterations": 1000,
                "itl_s": {
                    "p50": 0.01
                },
            }, True),
        )
        for srv, has_closure in cases:
            with self.subTest(server=srv):
                snap_no_srv = {**self.snap, "server": srv}
                cfg = self._with_header(
                    derive.derive(snap_no_srv, "GLM-5.2-FP8"))
                self.assertIsNone(
                    cfg["cells"]["recompute"]["model_over_server"])
                self.assertEqual(
                    cfg.get("closure_G0") is not None, has_closure)
                self.assertIsNone((cfg.get("closure_G0") or {}).get("ratio"))
                bars = report.bars(cfg, snap_no_srv, "GLM-5.2-FP8")
                expect0 = bars["cases"][0]["expect"]
                # Multi-turn jobs with prefix caching on/unknown keep the
                # replay bar fail-closed (`server_check.status == "missing"`)
                # with a `why` explanation; `SummarySourceServerCheck` covers
                # the `not_applicable` skip for summary.json + prefix caching off.
                self.assertEqual(
                    cfg["cells"]["recompute"]["server_check"]["status"],
                    "missing")
                self.assertIn("why",
                              expect0["cells.recompute.model_over_server"])
                self.assertNotIn("closure_G0.ratio", expect0)
                self.assertFalse(
                    any(
                        c.get("overrides") == {"dcp": "1"}
                        for c in bars["cases"]))
                c0 = derive.derive(snap_no_srv, "GLM-5.2-FP8",
                                   bars["cases"][0].get("overrides", {}))
                errs0 = report.check(c0, expect0)
                self.assertEqual(len(errs0), 1)
                self.assertIn("model_over_server: None not in", errs0[0])
                for case in bars["cases"][1:]:
                    c_case = derive.derive(snap_no_srv, "GLM-5.2-FP8",
                                           case.get("overrides", {}))
                    self.assertEqual(report.check(c_case, case["expect"]), [])
                self.assertIn("recompute:", report.summary(cfg))
                example_md = report.worked_example(cfg, snap_no_srv)
                self.assertIn("N/A (not recorded)", example_md)
                self.assertNotIn("ratio None", example_md)


class RecipeEval(unittest.TestCase):
    """The recipe script is evaluated as bash would, and nothing in it actually runs."""
    SCRIPT = r'''set -euo pipefail
# Wait for vllm serve to come up
[ -f "/nonexistent-pvc/config.json" ] || { echo "missing"; exit 1; }
gsutil -m rsync -r gs://x /root/ckpt || exit 1
/bin/touch "$MARK"
echo hi > "$MARK.redirect"
if [ "${USE_MOE_FUSED_EP_KERNEL:-0}" = "1" ]; then
  export TPU_MOE_FUSED_EP_ASYNC_ROW_GATHER="${TPU_MOE_FUSED_EP_ASYNC_ROW_GATHER:-1}"
fi
export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:+$LIBTPU_INIT_ARGS }--flag=$(( 2 * 4096 ))"
MNBT="16384"
if [ "$JOBSET_JOB_INDEX" = "0" ]; then
  until ray status 2>/dev/null | grep -q "16.0 TPU"; do sleep 5; done
  vllm serve \
    /root/ckpt \
    --tensor-parallel-size=8 \
    --max-num-batched-tokens=${MNBT} \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' 2>&1 | tee "$MARK.log" &
else
  ray start --block
fi
'''

    def _run(self, env):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            mark = os.path.join(tmp, "ran")
            ev = jobdata_agentx._eval_script(self.SCRIPT, {
                "JOBSET_JOB_INDEX": "0",
                "MARK": mark,
                **env
            })
            self.assertFalse(os.path.exists(mark),
                             "an absolute-path command ran")
            self.assertFalse(os.path.exists(mark + ".redirect"),
                             "a file redirect was written")
            self.assertFalse(os.path.exists(mark + ".log"))
            return ev

    def test_args_expanded_and_env_from_branches(self):
        argv, env = self._run({
            "USE_MOE_FUSED_EP_KERNEL": "1",
            "LIBTPU_INIT_ARGS": "--base"
        })
        args, model = jobdata_agentx._args_from_tokens(argv)
        self.assertEqual(model, ["/root/ckpt"])
        self.assertEqual(args["max-num-batched-tokens"],
                         "16384")  # shell var expanded
        self.assertEqual(
            json.loads(args["speculative-config"])["method"], "mtp")
        self.assertEqual(env["TPU_MOE_FUSED_EP_ASYNC_ROW_GATHER"],
                         "1")  # branch taken
        self.assertEqual(env["LIBTPU_INIT_ARGS"], "--base --flag=8192")

    def test_branch_not_taken(self):
        _, env = self._run({"USE_MOE_FUSED_EP_KERNEL": "0"})
        self.assertNotIn("TPU_MOE_FUSED_EP_ASYNC_ROW_GATHER", env)
        self.assertEqual(env["LIBTPU_INIT_ARGS"], "--flag=8192")

    def test_never_reaches_vllm(self):
        self.assertIsNone(
            jobdata_agentx._eval_script(
                "python3 -m vllm.entrypoints.api_server --x 1\n", {}))

    def test_fallback_parser_and_comment_guard(self):
        self.assertFalse(jobdata_agentx._is_server_script("# vllm serve /x\n"))
        self.assertTrue(jobdata_agentx._is_server_script(self.SCRIPT))
        env = {"VLLM_SERVER_CMD": "cd /ws; vllm serve /m --port=8000"}
        self.assertFalse(
            jobdata_agentx._is_server_script('echo "${VLLM_SERVER_CMD}"\n',
                                             env))
        self.assertTrue(
            jobdata_agentx._is_server_script('eval "${VLLM_SERVER_CMD}"\n',
                                             env))
        args, pos = jobdata_agentx._parse_serve_args(env["VLLM_SERVER_CMD"])
        self.assertEqual((pos, args["port"]), (["/m"], "8000"))
        args, pos = jobdata_agentx._parse_serve_args(self.SCRIPT)
        self.assertEqual((pos, args["tensor-parallel-size"]),
                         (["/root/ckpt"], "8"))
        # In bash, a `#` comment inside a `\`-continuation swallows its own trailing `\`
        # and terminates the command, so `--tensor-parallel-size=8` is NOT passed to `vllm`.
        broken = ("vllm serve /ckpt \\\n"
                  "  # --enable-prefix-caching \\\n"
                  "  --tensor-parallel-size=8\n")
        argv, _ = jobdata_agentx._eval_script(broken, {})
        self.assertEqual(jobdata_agentx._args_from_tokens(argv),
                         ({}, ["/ckpt"]))
        self.assertEqual(jobdata_agentx._parse_serve_args(broken),
                         ({}, ["/ckpt"]))


class RecipeSource(unittest.TestCase):
    """`jobdata_agentx.read_recipe` picks the server's source in one place: an AgentX job's
    `recipe.yaml`, else the vLLM log of a server this package started (`jobdata.read_recipe`,
    which reads only the log)."""

    MANIFEST = {
        "metadata": {
            "name": "j-agentx"
        },
        "spec": {
            "replicatedJobs": [{
                "name": "server",
                "replicas": 1,
                "template": {
                    "spec": {
                        "template": {
                            "spec": {
                                "containers": [{
                                    "name":
                                    "vllm",
                                    "image":
                                    "repo/vllm@sha256:abc",
                                    "args": [
                                        "vllm serve /ckpt --tensor-parallel-size 4"
                                    ],
                                    "env": [{
                                        "name": "X",
                                        "value": "1"
                                    }],
                                }]
                            }
                        }
                    }
                }
            }]
        },
    }
    LOG = "INFO non-default args: {'model': '/m', 'tensor_parallel_size': 8}\n"

    def _job(self, tmp, manifest=False, log=False):
        job = os.path.join(tmp, "j")
        os.makedirs(os.path.join(job, "logs"))
        if manifest:
            with open(os.path.join(job, "recipe.yaml"), "w") as f:
                json.dump(self.MANIFEST, f)  # JSON is YAML
        if log:
            with open(os.path.join(job, "logs", "server.log"), "w") as f:
                f.write(self.LOG)
        return job

    def test_manifest_is_read_by_agentx_reader(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            # a vLLM log beside it does not matter: the manifest wins
            rec = jobdata_agentx.read_recipe(
                self._job(tmp, manifest=True, log=True))
        self.assertEqual(rec["job_id"], "j-agentx")
        self.assertEqual(rec["serve_parse"], "bash-eval")
        self.assertEqual(rec["image"], "repo/vllm@sha256:abc")
        self.assertEqual(rec["model_path"], "/ckpt")
        self.assertEqual(rec["server_args"]["tensor-parallel-size"], "4")
        self.assertEqual(rec["env_container"], {"X": "1"})

    def test_no_manifest_reads_vllm_log(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            rec = jobdata_agentx.read_recipe(self._job(tmp, log=True))
        self.assertEqual(rec["serve_parse"], "vllm-log")
        self.assertEqual(rec["server_args"]["tensor-parallel-size"], 8)

    def test_base_reader_ignores_manifest(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            rec = jobdata.read_recipe(self._job(tmp, manifest=True, log=True))
        self.assertEqual(rec["serve_parse"], "vllm-log")

    def test_neither_is_a_clear_error(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(
                    FileNotFoundError, "no recipe.yaml .* no vLLM server log"):
                jobdata_agentx.read_recipe(self._job(tmp))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError,
                                        "no vLLM server log"):
                jobdata.read_recipe(self._job(tmp))


class VllmServerLog(unittest.TestCase):
    """A server with no recipe.yaml is read from vLLM's own log: the `non-default args` line for
    the recipe, the engine config line for prefix caching, the checkpoint's config.json from the
    model path, and the page size from vllm_torchtpu's "Using KV cache block size" line. vLLM
    logs no env: the model's TWIN_ENV supplies what it needs."""

    ARGS = (
        "(APIServer pid=1) INFO 10-14 20:16:02 [api_utils.py:286] non-default args: "
        "{'model_tag': '%s', 'host': '0.0.0.0', 'model': '%s', 'max_model_len': 8192, "
        "'served_model_name': ['openai/gpt-oss-20b'], 'attention_backend': 'CUSTOM', "
        "'tensor_parallel_size': 2, 'max_num_batched_tokens': 4096, "
        "'profiler_config': ProfilerConfig(profiler='torch', torch_profiler_dir='/p')}"
    )

    def _job(self, tmp):
        model = os.path.join(tmp, "ckpt")
        os.makedirs(model)
        with open(os.path.join(model, "config.json"), "w") as f:
            json.dump({"num_hidden_layers": 24}, f)
        job = os.path.join(tmp, "j-srv")
        os.makedirs(os.path.join(job, "logs"))
        lines = [
            self.ARGS % (model, model),
            "(EngineCore pid=2) INFO [core.py:112] Initializing a V1 LLM engine (v0.29.0) "
            "with config: model='%s', tensor_parallel_size=2, enable_prefix_caching=True, "
            "enable_chunked_prefill=True" % model,
            "(Worker_TP0 pid=3) INFO [tpu_platform.py:1112] Using KV cache block size: 256",
            "(EngineCore pid=2) INFO [kv_cache_utils.py:2032] GPU KV cache size: 1,000 tokens",
        ]
        with open(os.path.join(job, "logs", "server.log"), "w") as f:
            f.write("\n".join(lines) + "\n")
        out = os.path.join(job, "outputs", "serving_bench")
        os.makedirs(out)
        with open(os.path.join(out, "summary.json"), "w") as f:
            json.dump(
                {
                    "settings": {},
                    "cells": [{
                        "cell":
                        "isl1024_osl128_c1",
                        "isl":
                        1024,
                        "osl":
                        128,
                        "concurrency":
                        1,
                        "status":
                        "ok",
                        "replicates": [{
                            "completed": 4,
                            "duration_s": 2.0,
                            "ttft_mean_ms": 35.0
                        }]
                    }]
                }, f)
        return job, model

    def test_args_line_keeps_non_literal_values(self):
        d = jobdata.parse_args_line(self.ARGS % ("/m", "/m"))
        self.assertEqual(d["tensor_parallel_size"], 2)
        self.assertEqual(d["served_model_name"], ["openai/gpt-oss-20b"])
        self.assertTrue(d["profiler_config"].startswith("ProfilerConfig("))
        self.assertIsNone(jobdata.parse_args_line("INFO no args here"))

    def test_recipe_from_vllm_log(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            job, model = self._job(tmp)
            rec = jobdata.read_recipe(job)
        self.assertEqual(rec["job_id"], "j-srv")
        self.assertEqual(rec["serve_parse"], "vllm-log")
        self.assertEqual(rec["model_path"], model)
        self.assertEqual(rec["server_args"]["tensor-parallel-size"], 2)
        self.assertEqual(rec["server_args"]["max-num-batched-tokens"], 4096)
        self.assertEqual(rec["server_args"]["attention-backend"], "CUSTOM")
        self.assertNotIn("model", rec["server_args"])
        # left at vLLM's default, so taken from the engine config line
        self.assertIs(rec["server_args"]["enable-prefix-caching"], True)
        self.assertEqual(rec["env"], {})
        self.assertIsNone(rec["image"])
        rows = derive.env_provenance(rec, {
            "USE_MOE_SPARSE_CORE": "0",
            "X": "1"
        }, {"env.X": "1"}, {"USE_MOE_SPARSE_CORE": "0"})
        self.assertEqual([(r["name"], r["source"]) for r in rows],
                         [("USE_MOE_SPARSE_CORE", "model"), ("X", "override")])

    ENGINE = (
        "(EngineCore pid=2) INFO [core.py:112] Initializing a V1 LLM engine (v0.29.0) "
        "with config: model='/m', enable_prefix_caching=%s, enable_chunked_prefill=True"
    )

    def _recipe(self, lines, name="server.log"):
        """_recipe_from_vllm_log on a log holding `lines` (gzipped when `name` ends in .gz)."""
        import gzip
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            job = os.path.join(tmp, "j-srv")
            os.makedirs(os.path.join(job, "logs"))
            log = os.path.join(job, "logs", name)
            with (gzip.open(log, "wt") if name.endswith(".gz") else open(
                    log, "w")) as f:
                f.write("\n".join(lines) + "\n")
            return jobdata._recipe_from_vllm_log(job, log)

    def test_explicit_prefix_caching_flag_wins_over_engine_line(self):
        args = (
            "INFO non-default args: {'model': '/m', 'enable_prefix_caching': False}"
        )
        rec = self._recipe([args, self.ENGINE % "True"])
        self.assertIs(rec["server_args"]["enable-prefix-caching"], False)

    def test_prefix_caching_from_engine_line(self):
        args = "INFO non-default args: {'model': '/m'}"
        rec = self._recipe([args, self.ENGINE % "False"])
        self.assertIs(rec["server_args"]["enable-prefix-caching"], False)
        # no engine line: the flag is left out, not guessed
        rec = self._recipe([args])
        self.assertNotIn("enable-prefix-caching", rec["server_args"])

    def test_first_args_line_only(self):
        # a restarted server logs a second args line; the first one is the run being read
        rec = self._recipe([
            "INFO non-default args: {'model': '/m', 'tensor_parallel_size': 2}",
            "INFO non-default args: {'model': '/m', 'tensor_parallel_size': 8}",
        ])
        self.assertEqual(rec["server_args"]["tensor-parallel-size"], 2)

    def test_model_tag_when_no_model_key(self):
        rec = self._recipe([
            "INFO non-default args: {'model_tag': 'openai/gpt-oss-20b', "
            "'max_model_len': 8192}"
        ])
        self.assertEqual(rec["model_path"], "openai/gpt-oss-20b")
        self.assertEqual(rec["server_args"], {"max-model-len": 8192})

    def test_gzipped_log(self):
        rec = self._recipe([
            "INFO non-default args: {'model': '/m', 'tensor_parallel_size': 4}"
        ],
                           name="server.log.gz")
        self.assertEqual(rec["server_args"]["tensor-parallel-size"], 4)
        self.assertEqual(rec["launch_log"],
                         os.path.join("logs", "server.log.gz"))

    def test_a_manifest_that_only_unpacks_a_launcher_falls_back_to_the_log(
            self):
        import tempfile
        with tempfile.TemporaryDirectory() as job:
            with open(os.path.join(job, "recipe.yaml"), "w") as f:
                f.write(
                    json.dumps(RecipeSource.MANIFEST).replace(
                        "vllm serve /ckpt", "bash serve_vllm.sh"))
            os.mkdir(os.path.join(job, "logs"))
            with open(os.path.join(job, "logs", "server.log"), "w") as f:
                f.write("INFO non-default args: {'model': '/m'}\n")
            self.assertEqual(
                jobdata_agentx.read_recipe(job)["model_path"], "/m")

    def test_snapshot_from_vllm_log(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            job, model = self._job(tmp)
            snap = jobdata.snapshot("j-srv", root=tmp)
        self.assertEqual(snap["checkpoint_config"]["num_hidden_layers"], 24)
        self.assertTrue(snap["checkpoint_config"]["_source"].startswith(
            os.path.join(model, "config.json")))
        self.assertEqual(snap["log"]["block_size_resolved"], 256)
        self.assertEqual(snap["log"]["kv_pool_tokens"], 1000)
        # no aiperf export: no server counters and no step slices (no metrics poller)
        self.assertEqual(snap["server"], {})
        self.assertIsNone(snap["step_slices"])

    def test_snapshot_reads_the_tpu_kv_cache_line(self):
        # Builds whose platform reports itself as TPU log "TPU KV cache size"; missing it lost
        # the served pool, and the twin booted with all of HBM as KV.
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            job, _ = self._job(tmp)
            log = os.path.join(job, "logs", "server.log")
            with open(log) as f:
                text = f.read().replace("GPU KV cache size: 1,000",
                                        "TPU KV cache size: 851,456")
            with open(log, "w") as f:
                f.write(text)
            snap = jobdata.snapshot("j-srv", root=tmp)
        self.assertEqual(snap["log"]["kv_pool_tokens"], 851456)


class ServingBenchmarkSummary(unittest.TestCase):
    """A serving_benchmark.py job (summary.json, no per-request records): its cells, and requests
    modelled from them as a closed loop."""

    def test_cells_and_modelled_requests(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "j", "outputs", "serving_bench")
            os.makedirs(out)
            rep = {"completed": 8, "duration_s": 10.0, "ttft_mean_ms": 200.0}
            with open(os.path.join(out, "summary.json"), "w") as f:
                json.dump(
                    {
                        "settings": {},
                        "cells": [{
                            "cell": "isl100_osl10_c4",
                            "isl": 100,
                            "osl": 10,
                            "concurrency": 4,
                            "status": "ok",
                            "replicates": [rep]
                        }, {
                            "cell": "skipped",
                            "isl": 9,
                            "osl": 9,
                            "concurrency": 1,
                            "status": "skipped",
                            "replicates": []
                        }]
                    }, f)
            cells = jobdata.read_summary_cells(os.path.join(tmp, "j"))
            reqs = jobdata.read_requests(os.path.join(tmp, "j"))
        self.assertEqual([c["cell"] for c in cells], ["isl100_osl10_c4"])
        self.assertEqual(len(reqs), 8)
        # 8 requests on 4 slots in 10 s: each lasts 5 s, the second wave starts at 5 s
        self.assertEqual([(r["t0"], r["t1"]) for r in reqs[3:5]],
                         [(0.0, 5.0), (5.0, 10.0)])
        self.assertTrue(
            all(r["isl"] == 100 and r["osl"] == 10 and r["ttft_ms"] == 200.0
                for r in reqs))


#: A dense checkpoint the generic adapter takes (no model.py of its own needed).
QWEN3_32B = os.path.join(SCRIPTS, "generic", "tests", "fixtures",
                         "qwen3-32b.config.json")


def _summary_job(tmp,
                 args_prefix=None,
                 engine_prefix=None,
                 summary_in_outputs=True,
                 extra_lines=()):
    """A server this package started (vLLM log, no recipe.yaml) whose client was
    serving_benchmark.py: 8 requests of 100 / 10 tokens at concurrency 4. `args_prefix` /
    `engine_prefix`: prefix caching in the `non-default args` / engine config line (None: not
    logged). Returns (job id, summary.json path)."""
    import shutil
    model = os.path.join(tmp, "ckpt")
    os.makedirs(model)
    shutil.copy(QWEN3_32B, os.path.join(model, "config.json"))
    job = os.path.join(tmp, "j-srv")
    os.makedirs(os.path.join(job, "logs"))
    args = {
        "model": model,
        "tensor_parallel_size": 2,
        "data_parallel_size": 4,
        "max_num_seqs": 64,
        "max_model_len": 4096
    }
    if args_prefix is not None:
        args["enable_prefix_caching"] = args_prefix
    lines = [f"(APIServer pid=1) INFO [utils.py:1] non-default args: {args!r}"]
    lines += list(extra_lines)
    if engine_prefix is not None:
        lines.append(
            "(EngineCore pid=2) INFO [core.py:1] Initializing a V1 LLM engine (v0.34.0) "
            f"with config: model='{model}', enable_prefix_caching={engine_prefix}, "
            "enable_chunked_prefill=True")
    lines.append(
        "(EngineCore pid=2) INFO [kv_cache_utils.py:1] GPU KV cache size: 100,000 tokens"
    )
    with open(os.path.join(job, "logs", "server.log"), "w") as f:
        f.write("\n".join(lines) + "\n")
    out = os.path.join(job, "outputs", "serving_bench") if summary_in_outputs \
        else os.path.join(tmp, "client-job", "serving_bench")
    os.makedirs(out)
    path = os.path.join(out, "summary.json")
    with open(path, "w") as f:
        json.dump(
            {
                "settings": {},
                "cells": [{
                    "cell":
                    "isl100_osl10_c4",
                    "isl":
                    100,
                    "osl":
                    10,
                    "concurrency":
                    4,
                    "status":
                    "ok",
                    "replicates": [{
                        "completed": 8,
                        "duration_s": 10.0,
                        "ttft_mean_ms": 200.0
                    }]
                }]
            }, f)
    return "j-srv", path


class SummarySourceServerCheck(unittest.TestCase):
    """A serving_benchmark.py source has no server counters: with prefix caching off every
    modelled request computes its whole prompt, so the server cross-check has nothing to test
    (`not_applicable`) and the bars pin the modelled count instead. Hits that cannot be ruled
    out (prefix caching on, or not logged) keep the ratio bar, which then fails."""

    MODEL = "Qwen3-32B-summary-test"  # no model.py: the generic adapter

    HEADER = {
        "generated_by": "test",
        "generated_at": "now",
        "harness_commit": None,
        "snapshot": "j-srv.source.json"
    }

    def _derive(self, **kw):
        """(snapshot, config with a header, as `onboard` writes it)."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            job, _ = _summary_job(tmp, **kw)
            snap = jobdata.snapshot(job, root=tmp)
        return snap, {
            "_header": self.HEADER,
            **derive.derive(snap, self.MODEL)
        }

    def test_summary_source_server_check_not_applicable(self):
        snap, cfg = self._derive(args_prefix=False)
        rc = cfg["cells"]["recompute"]
        self.assertEqual(rc["server_check"]["status"], "not_applicable")
        self.assertEqual(rc["computed_tokens_model"], 8 * 100)
        self.assertIsNone(rc["model_over_server"])
        bars = report.bars(cfg, snap, self.MODEL)
        expect = bars["cases"][0]["expect"]
        self.assertNotIn("cells.recompute.model_over_server", expect)
        self.assertEqual(expect["cells.recompute.computed_tokens_model"],
                         {"eq": 800})
        self.assertEqual(expect["cells.recompute.server_check.status"],
                         {"eq": "not_applicable"})
        for case in bars["cases"]:
            self.assertEqual(
                report.check(
                    derive.derive(snap, self.MODEL, case["overrides"]),
                    case["expect"]), [])
        # the exact bar still catches a change to the modelled count
        self.assertTrue(
            report.check(
                cfg, {"cells.recompute.computed_tokens_model": {
                    "eq": 801
                }}))

    def test_prefix_caching_off_from_the_engine_line_counts_as_known(self):
        _, cfg = self._derive(engine_prefix="False")
        self.assertEqual(cfg["cells"]["recompute"]["server_check"]["status"],
                         "not_applicable")

    def test_prefix_caching_known_no_flag_and_overrides(self):
        # Direct checks for every branch of prefix_caching_known.
        self.assertFalse(prefix_caching_known({}))
        self.assertFalse(prefix_caching_known({"enable-prefix-caching": None}))
        self.assertFalse(prefix_caching_known({}, {"tp": "8"}))
        self.assertTrue(prefix_caching_known({"enable-prefix-caching": False}))
        self.assertTrue(prefix_caching_known({"enable-prefix-caching": True}))
        self.assertTrue(
            prefix_caching_known({"no-enable-prefix-caching": True}))
        self.assertTrue(prefix_caching_known({}, {"prefix_caching": "false"}))
        self.assertTrue(prefix_caching_known({}, {"prefix_caching": "true"}))

        # AgentX manifests passing --no-enable-prefix-caching (no
        # enable-prefix-caching key in server_args): derive marks server_check
        # not_applicable and project emits enable-prefix-caching=False.
        snap_base, _ = self._derive()
        snap_no_flag = json.loads(json.dumps(snap_base))
        snap_no_flag["recipe"]["server_args"][
            "no-enable-prefix-caching"] = True
        cfg_no_flag = derive.derive(snap_no_flag, self.MODEL)
        self.assertEqual(
            cfg_no_flag["cells"]["recompute"]["server_check"]["status"],
            "not_applicable")
        tw_no_flag = project.project(
            cfg_no_flag, snap_no_flag,
            derive.load_model(self.MODEL, snap_no_flag["checkpoint_config"]),
            8)
        self.assertIs(
            tw_no_flag["twin"]["server_args"]["enable-prefix-caching"], False)

        # Unlogged prefix caching + explicit override: false -> not_applicable
        # and twin carries False; true -> keeps missing gate and twin carries True.
        for val, want_status, want_flag in (("false", "not_applicable", False),
                                            ("true", "missing", True)):
            with self.subTest(prefix_caching=val):
                cfg_ov = derive.derive(snap_base, self.MODEL,
                                       {"prefix_caching": val})
                self.assertEqual(
                    cfg_ov["cells"]["recompute"]["server_check"]["status"],
                    want_status)
                tw_ov = project.project(
                    cfg_ov, snap_base,
                    derive.load_model(self.MODEL,
                                      snap_base["checkpoint_config"]), 8)
                self.assertIs(
                    tw_ov["twin"]["server_args"]["enable-prefix-caching"],
                    want_flag)

    def test_summary_source_with_prefix_caching_keeps_the_gate(self):
        for kw in ({"args_prefix": True}, {}):  # on; not logged (vLLM default)
            with self.subTest(**kw):
                snap, cfg = self._derive(**kw)
                rc = cfg["cells"]["recompute"]
                self.assertEqual(rc["server_check"]["status"], "missing")
                expect = report.bars(cfg, snap,
                                     self.MODEL)["cases"][0]["expect"]
                self.assertIn("between",
                              expect["cells.recompute.model_over_server"])
                errs = report.check(cfg, expect)
                self.assertEqual(len(errs), 1)
                self.assertIn("model_over_server: None not in", errs[0])
                self.assertIn("cannot be ruled out", errs[0])

    def test_worked_example_without_server_counter(self):
        snap, cfg = self._derive(args_prefix=False)
        text = report.worked_example(cfg, snap, None)
        self.assertIn("vs server n/a (not_applicable: ", text)

    def test_twin_carries_prefix_caching_only_when_known(self):
        for kw, want in (({
                "args_prefix": False
        }, False), ({
                "engine_prefix": "True"
        }, True), ({}, None)):
            with self.subTest(**kw):
                snap, cfg = self._derive(**kw)
                tw = project.project(
                    cfg, snap,
                    derive.load_model(self.MODEL, snap["checkpoint_config"]),
                    8)
                self.assertEqual(
                    tw["twin"]["server_args"].get("enable-prefix-caching"),
                    want)

    def test_bars_unchanged_for_measured_sources(self):
        snap = _reference()
        if snap is None:
            self.skipTest("no GLM-5.2-FP8 reference snapshot")
        cfg = {"_header": self.HEADER, **derive.derive(snap, "GLM-5.2-FP8")}
        self.assertEqual(cfg["cells"]["recompute"]["server_check"],
                         {"status": "measured"})
        bars = glob.glob(
            os.path.join(SCRIPTS, "GLM-5.2-FP8", "config", "*.bars.json"))
        checked = json.load(open(bars[0]))["cases"][0]["expect"]
        got = report.bars(cfg, snap, "GLM-5.2-FP8")["cases"][0]["expect"]
        row = "cells.recompute.model_over_server"
        self.assertEqual(got[row], checked[row])
        self.assertNotIn("cells.recompute.server_check.status", got)


class SummaryOutsideOutputs(unittest.TestCase):
    """The client's summary.json is read where it is (`--summary`), not copied into the job's
    outputs/ by hand; the snapshot names where it came from."""

    def test_summary_outside_outputs_is_read_and_named(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            job, path = _summary_job(tmp,
                                     args_prefix=False,
                                     summary_in_outputs=False)
            with self.assertRaisesRegex(ValueError, "--summary"):
                jobdata.snapshot(job, root=tmp)  # nothing under outputs/
            snap = jobdata.snapshot(job, root=tmp, summary=path)
            self.assertEqual(snap["summary_source"], path)
            self.assertEqual([c["cell"] for c in snap["summary_cells"]],
                             ["isl100_osl10_c4"])
            self.assertEqual(len(snap["requests"]), 8)
            with self.assertRaises(FileNotFoundError):
                jobdata.snapshot(job,
                                 root=tmp,
                                 summary=os.path.join(tmp, "missing.json"))
            bad = os.path.join(tmp, "bad.json")
            with open(bad, "w") as f:
                json.dump({"cells": []}, f)
            with self.assertRaisesRegex(ValueError, "not a serving_benchmark"):
                jobdata.snapshot(job, root=tmp, summary=bad)

    def test_summary_under_outputs_is_named_relative_to_the_job(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            job, _ = _summary_job(tmp, args_prefix=False)
            snap = jobdata.snapshot(job, root=tmp)
        self.assertEqual(
            snap["summary_source"],
            os.path.join("outputs", "serving_bench", "summary.json"))

    def test_onboard_with_summary_then_selftest(self):
        """The eval's path end to end: onboard a summary-only source (the worked example used to
        crash on the missing server count), then selftest passes with no bar hand-edited."""
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            job, path = _summary_job(tmp,
                                     args_prefix=False,
                                     summary_in_outputs=False)
            mdir = os.path.join(tmp, "work", "models", "Qwen3-32B-x")
            os.makedirs(mdir)
            with open(os.path.join(mdir, "model.py"), "w") as f:
                f.write(  # an adapter that is the generic one
                    "import importlib.util\n"
                    "_s = importlib.util.spec_from_file_location('g', %r)\n"
                    "_g = importlib.util.module_from_spec(_s)\n"
                    "_s.loader.exec_module(_g)\n"
                    "globals().update({k: v for k, v in vars(_g).items() "
                    "if not k.startswith('__')})\n" %
                    os.path.join(SCRIPTS, "generic", "model.py"))
            cli = [
                sys.executable,
                os.path.join(SCRIPTS, "core", "cli.py"), "--work",
                os.path.join(tmp, "work"), "--jobs", tmp
            ]
            p = subprocess.run(
                cli +
                ["onboard", "Qwen3-32B-x", "--job", job, "--summary", path],
                capture_output=True,
                text=True,
                cwd=tmp)
            self.assertEqual(p.returncode, 0, p.stderr)
            ex = glob.glob(os.path.join(mdir, "examples", "*.md"))
            self.assertEqual(len(ex), 1)
            self.assertIn("n/a (not_applicable", open(ex[0]).read())
            src = glob.glob(os.path.join(mdir, "config", "*.source.json"))
            self.assertEqual(json.load(open(src[0]))["summary_source"], path)
            p = subprocess.run(cli + ["selftest"],
                               capture_output=True,
                               text=True,
                               cwd=tmp)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertIn("passed:", p.stdout)
            # the plan boots and measures prefill; the twin keeps prefix caching off
            twin = glob.glob(os.path.join(mdir, "config", "*.twin8.json"))[0]
            out = os.path.join(tmp, "plan.steps.json")
            p = subprocess.run(cli +
                               ["points", twin, "--top", "5", "--out", out],
                               capture_output=True,
                               text=True,
                               cwd=tmp)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            pl = json.load(open(out))
        from core import forward_run
        kinds = {s["cell"]["kind"] for s in pl["points"]}
        self.assertEqual(kinds, {"mixed", "decode"})
        self.assertEqual(pl["compile_buckets"][-1], pl["deploy"]["mnbt"])
        argv = forward_run.engine_argv(pl["twin"], "/m", pl["compile_buckets"],
                                       "/p")
        self.assertIn("--no-enable-prefix-caching", argv)
        sizes = json.loads(argv[argv.index("--compilation-config") +
                                1])["compile_sizes"]
        mnbt = int(argv[argv.index("--max-num-batched-tokens") + 1])
        self.assertGreaterEqual(max(sizes), mnbt)

    def test_derive_with_summary_records_summary_source(self):
        """`cli.py derive --summary` passes the external summary path through `_snapshot`."""
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            job, path = _summary_job(tmp,
                                     args_prefix=False,
                                     summary_in_outputs=False)
            mdir = os.path.join(tmp, "work", "models", "Qwen3-32B-x")
            os.makedirs(mdir)
            with open(os.path.join(mdir, "model.py"), "w") as f:
                f.write(
                    "import importlib.util\n"
                    "_s = importlib.util.spec_from_file_location('g', %r)\n"
                    "_g = importlib.util.module_from_spec(_s)\n"
                    "_s.loader.exec_module(_g)\n"
                    "globals().update({k: v for k, v in vars(_g).items() "
                    "if not k.startswith('__')})\n" %
                    os.path.join(SCRIPTS, "generic", "model.py"))
            cli = [
                sys.executable,
                os.path.join(SCRIPTS, "core", "cli.py"), "--work",
                os.path.join(tmp, "work"), "--jobs", tmp
            ]
            p = subprocess.run(
                cli +
                ["derive", "Qwen3-32B-x", "--job", job, "--summary", path],
                capture_output=True,
                text=True,
                cwd=tmp)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            snaps = glob.glob(
                os.path.join(tmp, "work", "Qwen3-32B-x",
                             "workload-microbenchmark", "snapshots", "*.json"))
            self.assertEqual(len(snaps), 1)
            self.assertEqual(json.load(open(snaps[0]))["summary_source"], path)


class ResolvedStepBudget(unittest.TestCase):
    """A server left at the default `--max-num-batched-tokens` ran the budget its platform
    resolved (2048 on one), not the 8192 `deploy_from_args` assumes: the log's resolved value
    is read, and where it came from is recorded."""

    ENGINE = VllmServerLog.ENGINE

    def _recipe(self, lines):
        return VllmServerLog._recipe(self, lines)

    def test_scheduler_line_fills_an_absent_flag(self):
        rec = self._recipe([
            "INFO non-default args: {'model': '/m'}",
            "INFO [scheduler.py:1] Chunked prefill is enabled with "
            "max_num_batched_tokens=2048.", self.ENGINE % "False"
        ])
        self.assertEqual(rec["server_args"]["max-num-batched-tokens"], 2048)
        self.assertTrue(rec["arg_sources"]
                        ["max-num-batched-tokens"].startswith("log line: "))
        self.assertEqual(rec["arg_sources"]["enable-prefix-caching"],
                         "engine config line")
        self.assertEqual(deploy_from_args(rec["server_args"]).mnbt, 2048)

    def test_engine_line_value_wins_over_the_scheduler_line(self):
        rec = self._recipe([
            "INFO non-default args: {'model': '/m'}",
            "INFO Chunked prefill is enabled with max_num_batched_tokens=8192.",
            "INFO Initializing a V1 LLM engine (v0.34.0) with config: model='/m', "
            "max_num_batched_tokens=2048, enable_prefix_caching=False"
        ])
        self.assertEqual(rec["server_args"]["max-num-batched-tokens"], 2048)
        self.assertEqual(rec["arg_sources"]["max-num-batched-tokens"],
                         "engine config line")

    def test_explicit_flag_wins_and_a_disagreeing_log_is_recorded(self):
        rec = self._recipe([
            "INFO non-default args: {'model': '/m', 'max_num_batched_tokens': 4096}",
            "INFO Chunked prefill is enabled with max_num_batched_tokens=2048.",
            self.ENGINE % "True"
        ])
        self.assertEqual(rec["server_args"]["max-num-batched-tokens"], 4096)
        self.assertIn("the log says 2048",
                      rec["arg_sources"]["max-num-batched-tokens"])

    def test_not_logged_stays_absent_and_says_so(self):
        rec = self._recipe(["INFO non-default args: {'model': '/m'}"])
        self.assertNotIn("max-num-batched-tokens", rec["server_args"])
        self.assertIn("not logged",
                      rec["arg_sources"]["max-num-batched-tokens"])
        self.assertIsNone(rec["arg_sources"]["enable-prefix-caching"])

    def test_derive_uses_the_logged_budget(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            job, _ = _summary_job(
                tmp,
                args_prefix=False,
                extra_lines=[
                    "(APIServer pid=1) INFO [scheduler.py:1] Chunked prefill is "
                    "enabled with max_num_batched_tokens=2048."
                ])
            snap = jobdata.snapshot(job, root=tmp)
        cfg = derive.derive(snap, SummarySourceServerCheck.MODEL)
        self.assertEqual(cfg["deploy"]["mnbt"], 2048)
        self.assertTrue(cfg["source"]["arg_sources"]
                        ["max-num-batched-tokens"].startswith("log line: "))

    def test_unrelated_mnbt_ignored_and_last_scheduler_line_wins(self):
        rec = self._recipe([
            "INFO non-default args: {'model': '/m'}",
            "DEBUG unrelated config dump: max_num_batched_tokens=16384",
            "INFO [scheduler.py:100] Chunked prefill is enabled with "
            "max_num_batched_tokens=8192.",
            "INFO [scheduler.py:310] Chunked prefill is enabled with "
            "max_num_batched_tokens=2048.",
            self.ENGINE % "False",
        ])
        self.assertEqual(rec["server_args"]["max-num-batched-tokens"], 2048)
        self.assertIn("2048", rec["arg_sources"]["max-num-batched-tokens"])
        rec_unrelated_only = self._recipe([
            "INFO non-default args: {'model': '/m'}",
            "DEBUG unrelated config dump: max_num_batched_tokens=16384",
            self.ENGINE % "False",
        ])
        self.assertNotIn("max-num-batched-tokens",
                         rec_unrelated_only["server_args"])

    def test_mnbt_regex_each_alternation_branch_independently(self):
        rec_sched = self._recipe([
            "INFO non-default args: {'model': '/m'}",
            "INFO [scheduler.py:42] resolved max_num_batched_tokens=4096",
            self.ENGINE % "False",
        ])
        self.assertEqual(rec_sched["server_args"]["max-num-batched-tokens"],
                         4096)
        self.assertTrue(rec_sched["arg_sources"]
                        ["max-num-batched-tokens"].startswith("log line: "))

        rec_chunked = self._recipe([
            "INFO non-default args: {'model': '/m'}",
            "INFO Chunked prefill is enabled with max_num_batched_tokens=3072.",
            self.ENGINE % "False",
        ])
        self.assertEqual(rec_chunked["server_args"]["max-num-batched-tokens"],
                         3072)
        self.assertTrue(rec_chunked["arg_sources"]
                        ["max-num-batched-tokens"].startswith("log line: "))


class SnapshotFormat(unittest.TestCase):
    """Snapshots are written one record per line and read back unchanged."""

    def test_round_trip_and_layout(self):
        snap = {
            "job_id": "j-1",
            "requests": [{
                "conv": i,
                "isl": 100 + i,
                "osl": 20
            } for i in range(3)],
            "step_slices": {
                "rows": [[float(i), 0, 1] for i in range(40)]
            },
            "recipe": {
                "script": "x" * 300
            },
        }
        text = jobdata.dumps_snapshot(snap, width=80)
        self.assertEqual(json.loads(text), snap)
        lines = text.splitlines()
        # A record that fits stays on one line.
        self.assertIn('  {"conv": 0, "isl": 100, "osl": 20},', lines)
        # Short flat rows share a line.
        rows = [line for line in lines if line.strip().startswith("[0.0")]
        self.assertIn("[1.0, 0, 1]", rows[0])
        # An object too long for the width is expanded, a long string is not split.
        self.assertTrue(
            any(line.startswith('  "script": "xxx') for line in lines))


class PrefixChainAndConcurrency(unittest.TestCase):

    def test_chain_and_gap_fallback(self):
        reqs = [
            {
                "conv": "a",
                "turn": 0,
                "phase": "warmup",
                "t0": 0,
                "isl": 100,
                "osl": 50
            },
            {
                "conv": "a",
                "turn": 1,
                "phase": "profiling",
                "t0": 1,
                "isl": 200,
                "osl": 80
            },
            # shorter than turn 1's prompt+output (280): falls back to turn 0 (150)
            {
                "conv": "a",
                "turn": 2,
                "phase": "profiling",
                "t0": 2,
                "isl": 260,
                "osl": 10
            }
        ]
        r = jobdata.prefix_chain(reqs)
        self.assertEqual([(x["reusable"], x["src_turn"], x["gap"]) for x in r],
                         [(0, None, False), (150, 0, False), (150, 0, True)])
        self.assertEqual(r[2]["new"], 110)

    def test_concurrency_time_weighted(self):
        reqs = [{
            "phase": "profiling",
            "t0": 0,
            "t1": 10
        }, {
            "phase": "profiling",
            "t0": 0,
            "t1": 2
        }, {
            "phase": "warmup",
            "t0": 0,
            "t1": 10
        }]
        c = jobdata.concurrency(reqs)
        self.assertEqual(c["time_share"], {1: 0.8, 2: 0.2})
        self.assertEqual((c["p50"], c["p90"], c["max"]), (1, 2, 2))


class EnvAudit(unittest.TestCase):
    REC = {
        "serve_parse": "bash-eval",
        "env_from_script": {
            "LIBTPU_INIT_ARGS": "--x"
        }
    }
    ENV = {
        "LIBTPU_INIT_ARGS": "--x",
        "USE_MOE_SPARSE_CORE": "1",
        "VLLM_DCP_Q_REPLICATE": "0"
    }

    def test_sources(self):
        rows = {
            r["name"]: r
            for r in derive.env_provenance(self.REC, self.ENV,
                                           {"env.USE_MOE_SPARSE_CORE": "1"})
        }
        self.assertEqual(rows["LIBTPU_INIT_ARGS"]["source"], "script")
        self.assertEqual(rows["USE_MOE_SPARSE_CORE"]["source"], "override")
        self.assertEqual(rows["VLLM_DCP_Q_REPLICATE"]["source"], "container")
        self.assertFalse(any("review" in r
                             for r in rows.values()))  # no resharding

    def test_resharding_flags_sharding_env_for_review(self):
        rows = {
            r["name"]: r
            for r in derive.env_provenance(self.REC, self.ENV, {
                "dcp": "8",
                "env.VLLM_DCP_Q_REPLICATE": "1"
            })
        }
        self.assertIn("review", rows["LIBTPU_INIT_ARGS"])
        self.assertNotIn("review",
                         rows["VLLM_DCP_Q_REPLICATE"])  # set explicitly
        self.assertNotIn("review",
                         rows["USE_MOE_SPARSE_CORE"])  # not a sharding knob

    def test_unevaluated_script_is_labelled(self):
        rows = derive.env_provenance({"serve_parse": "regex-fallback"},
                                     {"A": "1"}, {})
        self.assertIn("NOT evaluated", rows[0]["source"])

    def test_node_ids_are_plumbing(self):
        self.assertEqual(
            derive.server_env({
                "TPU_NODE_ID": "0",
                "TPU_WORKER_ID": "0",
                "X": "1"
            }), {"X": "1"})


class InstallCheck(unittest.TestCase):
    """cli.py refuses to start, with a clear message, when a core module is missing."""

    def _copy_core(self, dest: str, drop: str | None = None) -> str:
        import shutil
        core = os.path.join(dest, "core")
        shutil.copytree(os.path.join(SCRIPTS, "core"),
                        core,
                        ignore=shutil.ignore_patterns("__pycache__"))
        if drop:
            os.remove(os.path.join(core, drop))
        return os.path.join(core, "cli.py")

    def _run(self, cli: str):
        import subprocess
        return subprocess.run([sys.executable, cli, "--help"],
                              capture_output=True,
                              text=True,
                              cwd=os.path.dirname(cli))

    def test_missing_module_names_it_and_asks_for_a_reinstall(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            out = self._run(self._copy_core(tmp, drop="jobdata_agentx.py"))
        self.assertEqual(out.returncode, 2, out.stderr)
        self.assertIn("core/jobdata_agentx.py", out.stderr)
        self.assertIn("reinstall", out.stderr)
        self.assertNotIn("Traceback", out.stderr)

    def test_missing_third_party_package_is_named_as_a_dependency(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            cli = self._copy_core(tmp)
            path = os.path.join(os.path.dirname(cli), "jobdata_agentx.py")
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(
                    "\nimport wmb_absent_dependency_pkg  # noqa: E402,F401\n")
            out = self._run(cli)
        self.assertEqual(out.returncode, 2, out.stderr)
        self.assertIn("missing dependency wmb_absent_dependency_pkg",
                      out.stderr)
        self.assertNotIn("stale", out.stderr)
        self.assertNotIn("Traceback", out.stderr)

    def test_broken_module_is_named_with_its_error(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            cli = self._copy_core(tmp)
            path = os.path.join(os.path.dirname(cli), "evidence.py")
            with open(path, "a", encoding="utf-8") as fh:
                fh.write("\ndef broken(:\n")
            out = self._run(cli)
        self.assertEqual(out.returncode, 2, out.stderr)
        self.assertIn("core/evidence.py does not import: SyntaxError",
                      out.stderr)
        self.assertNotIn("Traceback", out.stderr)

    def test_complete_install_starts(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            out = self._run(self._copy_core(tmp))
        self.assertEqual(out.returncode, 0, out.stderr)

    def test_checked_modules_are_every_core_module(self):
        import ast
        with open(os.path.join(SCRIPTS, "core", "cli.py"),
                  encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        checked = None
        for node in tree.body:
            if (isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "CORE_MODULES"
                    for t in node.targets)):
                checked = set(ast.literal_eval(node.value))
        self.assertIsNotNone(checked, "cli.py has no CORE_MODULES")
        on_disk = {
            os.path.splitext(os.path.basename(p))[0]
            for p in glob.glob(os.path.join(SCRIPTS, "core", "*.py"))
        } - {"cli"}
        self.assertEqual(checked, on_disk)


if __name__ == "__main__":
    unittest.main()
