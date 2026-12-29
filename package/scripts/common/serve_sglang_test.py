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
"""Tests for serve_sglang.sh's SGLang timeout defaults.

The script runs for real, against a stub `python3` beside it: the stub's
`-m sglang.launch_server` writes the arguments and environment it was started
with to a file.
"""

import json
import os
import pathlib
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "serve_sglang.sh")
TIMEOUT_ENVS = (
    "SGLANG_WARMUP_TIMEOUT",
    "SGLANG_WATCHDOG_TIMEOUT_S",
    "SGLANG_DIST_TIMEOUT_S",
    "SGLANG_DIST_INIT_PORT",
    "SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S",
    "TPU_NUM_HOSTS",
    "TPU_WORKER_ID",
    "TPU_HEAD_HOST",
    "TPU_TOPOLOGY",
    "TORCH_TPU_TOPOLOGY",
    "TORCH_TPU_DEVICES_PER_HOST",
    "TPU_CHIPS_PER_HOST_BOUNDS",
    "TPU_HOST_BOUNDS",
    "CHIPS_PER_HOST_BOUNDS",
    "HOST_BOUNDS",
    "TPU_ACCELERATOR_TYPE",
)
ALL_FIELDS = "watchdog_timeout dist_timeout"

# Answers the ServerArgs probe with the fields in STUB_FIELDS, records the
# launch_server call, and idles as the profile file server.
STUB_PYTHON = """#!/bin/bash
case "$*" in
  *http.server*) exec sleep 30 ;;
  *server_env.json*) [ -n "$STUB_REAL_PY" ] && exec "$STUB_REAL_PY" "$@"; exit 0 ;;
  *sglang.launch_server*)
    shift 2
    {
      for arg in "$@"; do printf 'ARG %s\\n' "$arg"; done
      env | grep -E '^(SGLANG_WARMUP_TIMEOUT|SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S|TPU_TOPOLOGY|TORCH_TPU_DEVICES_PER_HOST|TORCH_TPU_TOPOLOGY)=' | sed 's/^/ENV /'
    } > "$STUB_OUT"
    ;;
  *ServerArgs*) echo "$STUB_FIELDS" ;;
  *) exit 0 ;;
esac
"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServeSglangTimeoutsTest(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        bin_dir = os.path.join(self.dir, "bin")
        os.makedirs(bin_dir)
        self.python = os.path.join(bin_dir, "python3")
        with open(self.python, "w", encoding="utf-8") as f:
            f.write(STUB_PYTHON)
        os.chmod(self.python, 0o755)
        self.out = os.path.join(self.dir, "sglang.out")

    def _serve(self, *args, fields=ALL_FIELDS, **env):
        """Run the script; return (launch_server args, env we set, stderr)."""
        full_env = {
            k: v
            for k, v in os.environ.items() if k not in TIMEOUT_ENVS
        }
        full_env.update({
            "TPU_AGENT_SUITE_PYTHON": self.python,
            "SGLANG_PROFILE_DIR": os.path.join(self.dir, "profile"),
            "SGLANG_PROFILE_FILES_PORT": str(_free_port()),
            "STUB_OUT": self.out,
            "STUB_FIELDS": fields,
        })
        full_env.update(env)
        proc = subprocess.run(["bash", SCRIPT, "/model", *args],
                              cwd=self.dir,
                              env=full_env,
                              capture_output=True,
                              text=True,
                              timeout=60,
                              check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        with open(self.out, encoding="utf-8") as f:
            lines = f.read().splitlines()
        argv = [line[4:] for line in lines if line.startswith("ARG ")]
        envs = dict(line[4:].split("=", 1) for line in lines
                    if line.startswith("ENV "))
        return argv, envs, proc.stderr

    def test_defaults_are_tpu_sized(self):
        argv, envs, stderr = self._serve("--port",
                                         "8000",
                                         STUB_REAL_PY=sys.executable)
        env_json = json.loads(
            pathlib.Path(self.dir, "profile",
                         "server_env.json").read_text(encoding="utf-8"))
        self.assertEqual(env_json["python_version"], platform.python_version())
        self.assertEqual(env_json["libtpu_init_args"],
                         "--xla_xprof_register_llo_debug_info=true")
        self.assertIn("engine_version", env_json)
        self.assertEqual(envs, {"SGLANG_WARMUP_TIMEOUT": "3600"})
        self.assertEqual(argv[:4],
                         ["--model-path", "/model", "--port", "8000"])
        i = argv.index("--watchdog-timeout")
        self.assertEqual(argv[i + 1], "3600")
        i = argv.index("--dist-timeout")
        self.assertEqual(argv[i + 1], "1800")
        self.assertIn(
            "serve_sglang: timeouts warmup=3600s watchdog=3600s dist=1800s",
            stderr)

    def test_caller_values_are_kept(self):
        argv, envs, _ = self._serve(SGLANG_WARMUP_TIMEOUT="9600",
                                    SGLANG_WATCHDOG_TIMEOUT_S="7200",
                                    SGLANG_DIST_TIMEOUT_S="2400")
        self.assertEqual(envs["SGLANG_WARMUP_TIMEOUT"], "9600")
        i = argv.index("--watchdog-timeout")
        self.assertEqual(argv[i + 1], "7200")
        i = argv.index("--dist-timeout")
        self.assertEqual(argv[i + 1], "2400")

    def test_caller_flag_is_not_duplicated(self):
        for flags in (["--watchdog-timeout", "600", "--dist-timeout", "900"],
                      ["--watchdog-timeout=600", "--dist-timeout=900"]):
            with self.subTest(flags=flags):
                argv, _, stderr = self._serve(*flags)
                for flag in ("--watchdog-timeout", "--dist-timeout"):
                    self.assertEqual(sum(a.startswith(flag) for a in argv), 1)
                self.assertNotIn("3600", argv)
                self.assertNotIn("1800", argv)
                self.assertIn("watchdog=caller's dist=caller's", stderr)

    def test_flags_left_out_where_sglang_lacks_them(self):
        argv, envs, stderr = self._serve(fields="")
        self.assertNotIn("--watchdog-timeout", argv)
        self.assertNotIn("--dist-timeout", argv)
        self.assertEqual(envs["SGLANG_WARMUP_TIMEOUT"], "3600")
        self.assertIn("no --watchdog-timeout in this SGLang", stderr)
        self.assertIn("no --dist-timeout in this SGLang", stderr)
        argv, _, _ = self._serve(fields="dist_timeout")
        self.assertNotIn("--watchdog-timeout", argv)
        self.assertIn("--dist-timeout", argv)

    def test_multihost_leader_and_worker_flags(self):
        for worker_id in ("0", "1"):
            with self.subTest(worker_id=worker_id):
                argv, _, stderr = self._serve(
                    "--tp-size",
                    "8",
                    TPU_NUM_HOSTS="2",
                    TPU_WORKER_ID=worker_id,
                    TPU_HEAD_HOST="10.0.0.1",
                )
                self.assertEqual(argv[argv.index("--nnodes") + 1], "2")
                self.assertEqual(argv[argv.index("--node-rank") + 1],
                                 worker_id)
                self.assertEqual(argv[argv.index("--dist-init-addr") + 1],
                                 "10.0.0.1:9100")
                if worker_id == "0":
                    self.assertIn("profile directory served on port", stderr)
                else:
                    self.assertNotIn("profile directory served on port",
                                     stderr)

    def test_multihost_ipv6_head_is_bracketed(self):
        argv, _, _ = self._serve(
            TPU_NUM_HOSTS="2",
            TPU_WORKER_ID="1",
            TPU_HEAD_HOST="2001:db8::1",
            SGLANG_DIST_INIT_PORT="9120",
        )
        self.assertEqual(argv[argv.index("--dist-init-addr") + 1],
                         "[2001:db8::1]:9120")
        self.assertEqual(argv[argv.index("--host") + 1], "::")

    def test_multihost_caller_flags_are_not_duplicated(self):
        argv, _, _ = self._serve(
            "--nnodes",
            "4",
            "--node-rank=2",
            "--dist-init-addr=10.1.2.3:9200",
            TPU_NUM_HOSTS="2",
            TPU_WORKER_ID="1",
            TPU_HEAD_HOST="10.0.0.1",
        )
        for flag in ("--nnodes", "--node-rank", "--dist-init-addr"):
            self.assertEqual(sum(a.startswith(flag) for a in argv), 1)
        self.assertEqual(argv[argv.index("--nnodes") + 1], "4")
        self.assertIn("--node-rank=2", argv)
        self.assertIn("--dist-init-addr=10.1.2.3:9200", argv)

    def test_multihost_missing_head_host_fails(self):
        full_env = {
            k: v
            for k, v in os.environ.items() if k not in TIMEOUT_ENVS
        }
        full_env.update({
            "TPU_AGENT_SUITE_PYTHON": self.python,
            "SGLANG_PROFILE_DIR": os.path.join(self.dir, "profile"),
            "SGLANG_PROFILE_FILES_PORT": str(_free_port()),
            "STUB_OUT": self.out,
            "STUB_FIELDS": ALL_FIELDS,
            "TPU_NUM_HOSTS": "2",
            "TPU_WORKER_ID": "0",
        })
        proc = subprocess.run(["bash", SCRIPT, "/model"],
                              cwd=self.dir,
                              env=full_env,
                              capture_output=True,
                              text=True,
                              timeout=30,
                              check=False)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("no TPU_HEAD_HOST", proc.stderr)

    def test_multihost_derives_torch_tpu_topology_from_bounds(self):
        argv, _, stderr = self._serve(
            fields="watchdog_timeout dist_timeout torch_tpu_topology",
            TPU_NUM_HOSTS="2",
            TPU_WORKER_ID="0",
            TPU_HEAD_HOST="2001:db8::1",
            TPU_CHIPS_PER_HOST_BOUNDS="2,2,1",
            TPU_HOST_BOUNDS="1,1,2",
            TPU_ACCELERATOR_TYPE="tpu7x-16",
        )
        self.assertEqual(argv[argv.index("--torch-tpu-topology") + 1],
                         "2,2,2,2")
        self.assertIn("torch_tpu_topology=2,2,2,2", stderr)

    def test_multihost_derives_topology_from_unprefixed_bounds(self):
        argv, env, _ = self._serve(
            fields="watchdog_timeout dist_timeout torch_tpu_topology",
            TPU_NUM_HOSTS="4",
            TPU_WORKER_ID="0",
            TPU_HEAD_HOST="2001:db8::1",
            CHIPS_PER_HOST_BOUNDS="2,2,1",
            HOST_BOUNDS="1,1,4",
            TPU_ACCELERATOR_TYPE="tpu7x-32",
        )
        self.assertEqual(argv[argv.index("--torch-tpu-topology") + 1],
                         "2,2,4,2")
        self.assertEqual(env.get("TPU_TOPOLOGY"), "2x2x4")
        self.assertEqual(env.get("TORCH_TPU_DEVICES_PER_HOST"), "8")
        self.assertEqual(env.get("SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S"),
                         "3600")

    def test_multihost_omits_topology_flag_when_sglang_lacks_it(self):
        argv, env, stderr = self._serve(
            fields="watchdog_timeout dist_timeout",
            TPU_NUM_HOSTS="2",
            TPU_WORKER_ID="0",
            TPU_HEAD_HOST="2001:db8::1",
            CHIPS_PER_HOST_BOUNDS="2,2,1",
            HOST_BOUNDS="1,1,2",
            TPU_ACCELERATOR_TYPE="tpu7x-16",
        )
        self.assertNotIn("--torch-tpu-topology", argv)
        self.assertEqual(env.get("TORCH_TPU_TOPOLOGY"), "2,2,2,2")
        self.assertIn("TORCH_TPU_TOPOLOGY=2,2,2,2", stderr)

    def test_multihost_caller_nnodes_1_skips_rank_and_dist_init(self):
        argv, _, _ = self._serve(
            "--nnodes",
            "1",
            fields="watchdog_timeout dist_timeout torch_tpu_topology",
            TPU_NUM_HOSTS="2",
            TPU_WORKER_ID="1",
            TPU_HEAD_HOST="10.0.0.1",
            CHIPS_PER_HOST_BOUNDS="2,2,1",
            HOST_BOUNDS="1,1,2",
            TPU_ACCELERATOR_TYPE="tpu7x-16",
        )
        self.assertEqual(argv[argv.index("--nnodes") + 1], "1")
        self.assertNotIn("--node-rank", argv)
        self.assertNotIn("--dist-init-addr", argv)
        self.assertNotIn("--torch-tpu-topology", argv)

    def test_multihost_caller_dist_init_addr_needs_no_head_host(self):
        argv, _, _ = self._serve(
            "--nnodes",
            "2",
            "--dist-init-addr",
            "10.0.0.5:9200",
            TPU_NUM_HOSTS="2",
            TPU_WORKER_ID="1",
        )
        self.assertEqual(argv[argv.index("--dist-init-addr") + 1],
                         "10.0.0.5:9200")
        self.assertEqual(argv[argv.index("--node-rank") + 1], "1")
        argv_v6, _, _ = self._serve(
            "--nnodes",
            "2",
            "--dist-init-addr",
            "[2001:db8::1]:9200",
            TPU_NUM_HOSTS="2",
            TPU_WORKER_ID="0",
            TPU_HEAD_HOST="2001:db8::1",
        )
        self.assertEqual(argv_v6[argv_v6.index("--host") + 1], "::")


if __name__ == "__main__":
    unittest.main()
