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
"""Unit tests for scripts/tpu-sharding/hc_flags_adapter.py."""

from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "package/scripts/tpu-sharding")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import deployment  # noqa: E402
import hc_flags_adapter as adapter  # noqa: E402

from framework.hc import schemas as hc_schemas  # noqa: E402


def _run_cli(*argv: str) -> tuple[int, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = adapter.main(list(argv))
    return rc, out.getvalue()


class TestHcFlagsAdapter(unittest.TestCase):
    """Round-trip translation and flag-policy checks for `hc_flags_adapter`."""

    def test_to_deployment_renders_manifest_and_recipe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cand = root / "cand.json"
            cand.write_text(json.dumps({
                "id": 7,
                "flags": {
                    "server_args": [
                        "--tensor-parallel-size",
                        "4",
                        "--data-parallel-size",
                        "2",
                        "--speculative-config",
                        '{"method": "mtp", "k": 3}',
                        "--gpu-memory-utilization",
                        "-1",
                    ],
                    "env": {
                        "VLLM_TPU_BUCKET_PADDING": True,
                        "FOO": "bar"
                    },
                },
            }),
                            encoding="utf-8")
            base_recipe = root / "base.sh"
            base_recipe.write_text(
                "#!/bin/bash\nexport KEEP=1\nexport FOO=old\n"
                "exec bash serve_vllm.sh /model --port 8000 --tensor-parallel-size 8\n",
                encoding="utf-8")
            proto_json = root / "hc-protocol.json"
            proto_json.write_text(json.dumps({
                "execution_spec": {
                    "base_server_args":
                    ('--max-model-len 10240 --enable-expert-parallel '
                     '--served-model-name glm --gpu-memory-utilization 0.90 '
                     '--speculative-config \'{"method":"mtp","k":3}\'')
                }
            }),
                                  encoding="utf-8")
            rc, stdout = _run_cli("to-deployment", "--candidate-json",
                                  str(cand), "--protocol-json",
                                  str(proto_json), "--base-launch-recipe",
                                  str(base_recipe), "--model",
                                  "zai-org/GLM-5.2-FP8", "--out-dir",
                                  str(root / "out"))
            self.assertEqual(rc, 0)
            res = json.loads(stdout)
            dep = deployment.load(res["deployments_json"])
            recipe = pathlib.Path(
                res["launch_recipe"]).read_text(encoding="utf-8")
            self.assertTrue(os.access(res["launch_recipe"], os.X_OK))
            self.assertEqual(dep["speculative_config"], {
                "method": "mtp",
                "k": 3
            })
            self.assertIn("export KEEP=1", recipe)
            self.assertIn("export FOO=bar", recipe)
            base = deployment.baseline(dep, recipe=recipe)
            self.assertEqual((base["tp"], base["dp"], base["max_model_len"]),
                             (4, 2, 10240))
            self.assertEqual(base["env"]["VLLM_TPU_BUCKET_PADDING"], "true")

            # Non-object `flags` fails cleanly with exit 2.
            bad_cand = root / "bad_cand.json"
            bad_cand.write_text(json.dumps({
                "id": 8,
                "flags": []
            }),
                                encoding="utf-8")
            self.assertEqual(
                _run_cli("to-deployment", "--candidate-json", str(bad_cand),
                         "--out-dir", str(root / "bad_out"))[0], 2)

    def test_apply_candidate_strips_locked_validates_policy_and_returns_patches(
            self):
        base_args = ('--max-model-len 10240 --enable_expert_parallel '
                     '--served-model-name glm --tokenizer-mode auto '
                     '--gpu-memory-utilization 0.90 '
                     '--speculative-config \'{"method":"mtp","k":3}\'')
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            wt = root / "wt-1"
            wt.mkdir()
            (wt / "__flags.json").write_text('{"runtime_args": ["--keep"]}\n',
                                             encoding="utf-8")
            cands = root / "candidates.json"
            cands.write_text(json.dumps({
                "candidates": [{
                    "cand_id": "c1",
                    "serving_change": {
                        "tp":
                        2,
                        "dp":
                        4,
                        "max_model_len":
                        10240,
                        "vllm_args": [
                            "--enable-expert-parallel",
                            "--tokenizer-mode",
                            "auto",
                            "--gpu-memory-utilization",
                            "0.9",
                            "--speculative-config",
                            '{"k": 3, "method": "mtp"}',
                            "--foo",
                            "-1",
                        ],
                        "env": {
                            "VLLM_TPU_BUCKET_PADDING": "true"
                        },
                        "patches": ["rpa.patch"],
                    },
                }]
            }),
                             encoding="utf-8")
            proto_json = root / "hc-protocol.json"
            proto_json.write_text(json.dumps(
                {"execution_spec": {
                    "base_server_args": base_args
                }}),
                                  encoding="utf-8")
            rc, stdout = _run_cli("apply-candidate",
                                  "--worktree", str(wt), "--serving-change",
                                  str(cands), "--cand-id", "c1",
                                  "--protocol-json", str(proto_json))
            self.assertEqual(rc, 0)
            res = json.loads(stdout)
            self.assertEqual(res["patches"], ["rpa.patch"])
            written = json.loads(
                (wt / "__flags.json").read_text(encoding="utf-8"))
            self.assertEqual(written["runtime_args"], ["--keep"])
            self.assertEqual(written["server_args"], [
                "--tensor-parallel-size", "2", "--data-parallel-size", "4",
                "--foo", "-1"
            ])
            hc_schemas.validate_flags_dict(written, base_server_args=base_args)

            # `--deployments` + flat `--protocol-json` with single-token flag,
            # plus invalid `--protocol-json` shape and empty `candidates`.
            flat_proto = root / "flat_proto.json"
            flat_proto.write_text(json.dumps(
                {"base_server_args": "--enable-expert-parallel"}),
                                  encoding="utf-8")
            dep_path = root / "deployments.json"
            dep_path.write_text(json.dumps({
                "deployments": [{
                    "model_id": "/m",
                    "engine": "vllm",
                    "port": 8000,
                    "enable_expert_parallel": True,
                    "served_model_name": "glm",
                    "max_num_seqs": 256,
                }]
            }),
                                encoding="utf-8")
            self.assertEqual(
                _run_cli("apply-candidate", "--worktree", str(wt),
                         "--deployments", str(dep_path), "--protocol-json",
                         str(flat_proto))[0], 2)  # unlocked served-model-name
            dep_ok = root / "deployments_ok.json"
            dep_ok.write_text(json.dumps({
                "deployments": [{
                    "model_id": "/m",
                    "engine": "vllm",
                    "port": 8000,
                    "enable_expert_parallel": True,
                    "max_num_seqs": 256,
                }]
            }),
                              encoding="utf-8")
            self.assertEqual(
                _run_cli("apply-candidate", "--worktree", str(wt),
                         "--deployments", str(dep_ok), "--protocol-json",
                         str(flat_proto))[0], 0)
            self.assertEqual(
                json.loads((wt / "__flags.json").read_text())["server_args"],
                ["--max-num-seqs", "256"])

            bad_proto = root / "bad_proto.json"
            bad_proto.write_text('{"unrelated": 1}\n', encoding="utf-8")
            self.assertEqual(
                _run_cli("apply-candidate", "--worktree", str(wt),
                         "--deployments", str(dep_ok), "--protocol-json",
                         str(bad_proto))[0], 2)

            empty_cands = root / "empty.json"
            empty_cands.write_text('{"candidates": []}\n', encoding="utf-8")
            self.assertEqual(
                _run_cli("apply-candidate", "--worktree", str(wt),
                         "--serving-change", str(empty_cands))[0], 2)

        valid_locked = {
            "max_model_len":
            10240,
            "vllm_args": [
                "--enable-expert-parallel", "--tokenizer-mode", "auto",
                "--gpu-memory-utilization", "0.9", "--speculative-config",
                '{"k": 3, "method": "mtp"}'
            ],
        }
        for bad in (
            {
                **valid_locked, "max_model_len": 20480
            },  # locked override
            {
                **valid_locked,
                "vllm_args": [
                    "--no-enable-expert-parallel", "--tokenizer-mode", "auto",
                    "--gpu-memory-utilization", "0.9", "--speculative-config",
                    '{"k": 3, "method": "mtp"}'
                ],
            },  # polarity flip
            {
                "max_model_len":
                10240,
                "vllm_args": [
                    "--tokenizer-mode", "auto", "--gpu-memory-utilization",
                    "0.9", "--speculative-config", '{"k": 3, "method": "mtp"}'
                ],
            },  # dropped locked bare flag
            {
                **valid_locked, "vllm_args":
                valid_locked["vllm_args"] + ["--model", "evil/model"]
            },  # unlocked reserved flag
        ):
            with self.subTest(bad=bad), self.assertRaises(
                    adapter.AdapterError):
                adapter.serving_change_to_flags(bad,
                                                base_server_args=base_args)


if __name__ == "__main__":
    unittest.main()
