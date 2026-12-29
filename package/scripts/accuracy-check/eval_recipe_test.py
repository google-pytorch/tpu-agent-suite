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
"""Tests for eval_recipe.sh single-host and multi-host execution."""

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import time
import unittest

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "eval_recipe.sh")
TIMEOUT_ENVS = ("VLLM_ENGINE_READY_TIMEOUT_S",
                "VLLM_ENGINE_ITERATION_TIMEOUT_S",
                "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS",
                "VLLM_HTTP_TIMEOUT_KEEP_ALIVE")

FAKE_SERVER_PY = textwrap.dedent("""\
    import http.server
    import json
    import os
    import signal
    import sys

    port = int(sys.argv[1])
    env_out = sys.argv[2]
    stop_flag = sys.argv[3] if len(sys.argv) > 3 else ""

    with open(env_out, "w", encoding="utf-8") as fh:
        for key in (
            "VLLM_ENGINE_READY_TIMEOUT_S",
            "VLLM_ENGINE_ITERATION_TIMEOUT_S",
            "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS",
            "VLLM_HTTP_TIMEOUT_KEEP_ALIVE",
            "TORCH_DEVICE_BACKEND_AUTOLOAD",
        ):
            fh.write(f"{key}={os.environ.get(key, '')}\\n")

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps({
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"content": "391"},
                }],
                "usage": {"completion_tokens": 1},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # pylint: disable=redefined-builtin
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)

    def _stop(_signum, _frame):
        if stop_flag:
            with open(stop_flag, "w", encoding="utf-8") as fh:
                fh.write("stopped\\n")
        os._exit(0)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    srv.serve_forever()
""")

FAKE_EVAL_PY = textwrap.dedent("""\
    import json
    import os
    import sys

    out_dir = os.environ["EVAL_OUTPUT_DIR"]
    marker = sys.argv[1]
    exit_code = int(sys.argv[2])
    eval_env_out = sys.argv[3] if len(sys.argv) > 3 else ""
    with open(marker, "a", encoding="utf-8") as fh:
        fh.write(f"ran worker={os.environ.get('TPU_WORKER_ID', '0')}\\n")
    if eval_env_out:
        with open(eval_env_out, "w", encoding="utf-8") as fh:
            fh.write(
                f"TORCH_DEVICE_BACKEND_AUTOLOAD={os.environ.get('TORCH_DEVICE_BACKEND_AUTOLOAD', '')}\\n"
            )
            fh.write(
                f"HF_DATASETS_OFFLINE={os.environ.get('HF_DATASETS_OFFLINE', '')}\\n"
            )
    os.makedirs(out_dir, exist_ok=True)
    if exit_code == 0:
        results = {
            "groups": {
                "mmlu_pro": {
                    "alias": "mmlu_pro",
                    "exact_match,custom-extract": 0.75,
                    "exact_match_stderr,custom-extract": 0.01,
                }
            },
            "results": {
                "mmlu_pro": {
                    "alias": "mmlu_pro",
                    "exact_match,custom-extract": 0.75,
                    "exact_match_stderr,custom-extract": 0.01,
                },
                "mmlu_pro_math": {
                    "exact_match,custom-extract": 0.75,
                    "exact_match_stderr,custom-extract": 0.01,
                },
            },
            "n-samples": {
                "mmlu_pro_math": {"effective": 1400},
            },
            "versions": {
                "mmlu_pro": "2.0",
                "mmlu_pro_math": "3.0",
            },
        }
        with open(
            os.path.join(out_dir, "results_2026-01-01.json"),
            "w",
            encoding="utf-8",
        ) as fh:
            json.dump(results, fh)
        with open(
            os.path.join(out_dir, "samples_mmlu_pro_math.jsonl"),
            "w",
            encoding="utf-8",
        ) as fh:
            fh.write(json.dumps({"resps": [["(A)"]]}) + "\\n")
    sys.exit(exit_code)
""")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class _Case(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        # Stub `lm_eval` so the recipe skips pip install.
        self.stub_py = os.path.join(self.root, "pylib")
        os.makedirs(self.stub_py)
        with open(os.path.join(self.stub_py, "lm_eval.py"),
                  "w",
                  encoding="utf-8") as fh:
            fh.write("__version__ = '0.5.0.dev1'\n")
        self.fake_server = os.path.join(self.root, "fake_server.py")
        with open(self.fake_server, "w", encoding="utf-8") as fh:
            fh.write(FAKE_SERVER_PY)
        self.fake_eval = os.path.join(self.root, "fake_eval.py")
        with open(self.fake_eval, "w", encoding="utf-8") as fh:
            fh.write(FAKE_EVAL_PY)

    def _base_env(self, extra=None):
        env = os.environ.copy()
        for key in (*TIMEOUT_ENVS, "TORCH_DEVICE_BACKEND_AUTOLOAD",
                    "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE",
                    "TRANSFORMERS_OFFLINE", "TPU_NUM_HOSTS", "TPU_WORKER_ID",
                    "TPU_HEAD_HOST", "JOB_COMPLETION_INDEX", "EVAL_COORD_PORT",
                    "EVAL_COORD_GRACE_S", "EVAL_COORD_POLL_S",
                    "EVAL_COORD_EXIT_RETRIES"):
            env.pop(key, None)
        existing_py = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (f"{self.stub_py}:{existing_py}"
                             if existing_py else self.stub_py)
        env["SERVER_HEALTH_POLL_S"] = "0.1"
        if extra:
            env.update(extra)
        return env

    def _make_workdir(self, name, server_cmd, eval_cmd):
        work = os.path.join(self.root, name)
        os.makedirs(work, exist_ok=True)
        with open(os.path.join(work, "vllm_server_cmd.txt"),
                  "w",
                  encoding="utf-8") as fh:
            fh.write(server_cmd)
        with open(os.path.join(work, "eval_cmd.txt"), "w",
                  encoding="utf-8") as fh:
            fh.write(eval_cmd)
        return work


class EvalRecipeTest(_Case):

    def test_single_host_happy_path_and_timeout_defaults(self):
        port = _free_port()
        env_out = os.path.join(self.root, "server_env.txt")
        eval_env_out = os.path.join(self.root, "eval_env.txt")
        eval_marker = os.path.join(self.root, "eval_ran.txt")
        work = self._make_workdir(
            "single",
            f"python3 {self.fake_server} {port} {env_out}",
            f"python3 {self.fake_eval} {eval_marker} 0 {eval_env_out} # base_url=${{EVAL_BASE_URL}}",
        )
        proc = subprocess.run(
            [
                "bash",
                SCRIPT,
                "SERVED_MODEL_NAME=test/model",
                f"SERVER_PORT={port}",
                "SERVER_WAIT_TIMEOUT_S=30",
            ],
            cwd=work,
            env=self._base_env(),
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("smoke: content=391", proc.stdout)
        self.assertIn("effective TORCH_DEVICE_BACKEND_AUTOLOAD: 0",
                      proc.stdout)
        self.assertIn("eval-summary: null-content answers=0", proc.stdout)
        self.assertIn("eval-summary: mmlu_pro exact_match,custom-extract=0.75",
                      proc.stdout)
        self.assertIn("eval exited rc=0", proc.stdout)
        with open(env_out, encoding="utf-8") as fh:
            recorded = dict(line.strip().split("=", 1) for line in fh
                            if "=" in line)
        with open(eval_env_out, encoding="utf-8") as fh:
            eval_env = dict(line.strip().split("=", 1) for line in fh
                            if "=" in line)
        self.assertEqual(recorded["VLLM_ENGINE_READY_TIMEOUT_S"], "3600")
        self.assertEqual(recorded["VLLM_ENGINE_ITERATION_TIMEOUT_S"], "1800")
        self.assertEqual(recorded["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"],
                         "1800")
        self.assertEqual(recorded["VLLM_HTTP_TIMEOUT_KEEP_ALIVE"], "120")
        self.assertEqual(recorded["TORCH_DEVICE_BACKEND_AUTOLOAD"], "")
        self.assertEqual(eval_env["TORCH_DEVICE_BACKEND_AUTOLOAD"], "0")
        self.assertEqual(eval_env["HF_DATASETS_OFFLINE"], "")
        with tarfile.open(os.path.join(work, "eval_out.tar.gz")) as tar:
            names = tar.getnames()
        self.assertTrue(any("results_2026-01-01.json" in n for n in names),
                        names)

    def test_timeout_env_override_preserved(self):
        port = _free_port()
        env_out = os.path.join(self.root, "server_env_override.txt")
        eval_env_out = os.path.join(self.root, "eval_env_override.txt")
        eval_marker = os.path.join(self.root, "eval_override.txt")
        work = self._make_workdir(
            "override",
            f"python3 {self.fake_server} {port} {env_out}",
            f"python3 {self.fake_eval} {eval_marker} 0 {eval_env_out} # base_url=${{EVAL_BASE_URL}}",
        )
        proc = subprocess.run(
            [
                "bash",
                SCRIPT,
                "SERVED_MODEL_NAME=test/model",
                f"SERVER_PORT={port}",
            ],
            cwd=work,
            env=self._base_env({
                "VLLM_ENGINE_READY_TIMEOUT_S": "9600",
                "VLLM_HTTP_TIMEOUT_KEEP_ALIVE": "300",
                "TORCH_DEVICE_BACKEND_AUTOLOAD": "1",
            }),
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("effective TORCH_DEVICE_BACKEND_AUTOLOAD: 0",
                      proc.stdout)
        with open(env_out, encoding="utf-8") as fh:
            recorded = dict(line.strip().split("=", 1) for line in fh
                            if "=" in line)
        with open(eval_env_out, encoding="utf-8") as fh:
            eval_env = dict(line.strip().split("=", 1) for line in fh
                            if "=" in line)
        self.assertEqual(recorded["VLLM_ENGINE_READY_TIMEOUT_S"], "9600")
        self.assertEqual(recorded["VLLM_HTTP_TIMEOUT_KEEP_ALIVE"], "300")
        self.assertEqual(recorded["TORCH_DEVICE_BACKEND_AUTOLOAD"], "1")
        self.assertEqual(eval_env["TORCH_DEVICE_BACKEND_AUTOLOAD"], "0")

    def test_multihost_leader_and_worker_happy_path(self):
        server_port = _free_port()
        coord_port = _free_port()
        env_out = os.path.join(self.root, "mh_env.txt")
        eval_env_out = os.path.join(self.root, "mh_eval_env.txt")
        eval_marker = os.path.join(self.root, "mh_eval_ran.txt")
        worker_started = os.path.join(self.root, "worker_started.txt")
        worker_stopped = os.path.join(self.root, "worker_stopped.txt")

        # Same command on both hosts, branching on TPU_WORKER_ID like serve_vllm.sh.
        server_cmd = textwrap.dedent(f"""\
            if [ "${{TPU_WORKER_ID:-0}}" = "0" ]; then
              exec python3 {self.fake_server} {server_port} {env_out}
            else
              trap 'echo stopped > {worker_stopped}; exit 0' TERM INT
              echo started > {worker_started}
              while true; do sleep 0.2; done
            fi
        """)
        eval_cmd = (f"python3 {self.fake_eval} {eval_marker} 0 {eval_env_out} "
                    "# base_url=${EVAL_BASE_URL}")
        leader_dir = self._make_workdir("mh_leader", server_cmd, eval_cmd)
        worker_dir = self._make_workdir("mh_worker", server_cmd, eval_cmd)

        common_args = [
            "bash",
            SCRIPT,
            "SERVED_MODEL_NAME=test/model",
            f"SERVER_PORT={server_port}",
            f"EVAL_COORD_PORT={coord_port}",
        ]
        shared_env = {
            "TPU_NUM_HOSTS": "2",
            "TPU_HEAD_HOST": "127.0.0.1",
            "EVAL_COORD_POLL_S": "0.2",
            "EVAL_COORD_GRACE_S": "15",
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "1",
        }
        worker_proc = subprocess.Popen(
            common_args,
            cwd=worker_dir,
            env=self._base_env({
                **shared_env, "TPU_WORKER_ID": "1"
            }),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        leader_proc = subprocess.Popen(
            common_args,
            cwd=leader_dir,
            env=self._base_env({
                **shared_env, "TPU_WORKER_ID": "0"
            }),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            l_out, l_err = leader_proc.communicate(timeout=30)
            w_out, w_err = worker_proc.communicate(timeout=30)
        finally:
            for p in (leader_proc, worker_proc):
                if p.poll() is None:
                    p.kill()

        self.assertEqual(leader_proc.returncode, 0, l_out + l_err)
        self.assertEqual(worker_proc.returncode, 0, w_out + w_err)
        self.assertIn("effective TORCH_DEVICE_BACKEND_AUTOLOAD: 0", l_out)
        self.assertIn("eval exited rc=0", l_out)
        self.assertIn("received leader done", w_out)
        self.assertIn("eval worker exited rc=0", w_out)
        self.assertTrue(os.path.exists(worker_started))
        self.assertTrue(os.path.exists(worker_stopped))
        with open(env_out, encoding="utf-8") as fh:
            server_env = dict(line.strip().split("=", 1) for line in fh
                              if "=" in line)
        with open(eval_env_out, encoding="utf-8") as fh:
            eval_env = dict(line.strip().split("=", 1) for line in fh
                            if "=" in line)
        self.assertEqual(server_env["TORCH_DEVICE_BACKEND_AUTOLOAD"], "1")
        self.assertEqual(eval_env["TORCH_DEVICE_BACKEND_AUTOLOAD"], "0")
        with open(eval_marker, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        self.assertEqual(lines, ["ran worker=0"])

    def test_multihost_worker_server_exits_nonzero_on_leader_stop(self):
        server_port = _free_port()
        coord_port = _free_port()
        env_out = os.path.join(self.root, "race_env.txt")
        leader_stopped = os.path.join(self.root, "leader_stopped.txt")
        eval_marker = os.path.join(self.root, "race_eval.txt")

        # Worker exits rc=1 as soon as leader stops its server (simulating an
        # mp headless peer disconnect before the next poll interval).
        server_cmd = textwrap.dedent(f"""\
            if [ "${{TPU_WORKER_ID:-0}}" = "0" ]; then
              exec python3 {self.fake_server} {server_port} {env_out} {leader_stopped}
            else
              while [ ! -f {leader_stopped} ]; do sleep 0.05; done
              exit 1
            fi
        """)
        eval_cmd = (f"python3 {self.fake_eval} {eval_marker} 0 "
                    "# base_url=${EVAL_BASE_URL}")
        leader_dir = self._make_workdir("race_leader", server_cmd, eval_cmd)
        worker_dir = self._make_workdir("race_worker", server_cmd, eval_cmd)

        common_args = [
            "bash",
            SCRIPT,
            "SERVED_MODEL_NAME=test/model",
            f"SERVER_PORT={server_port}",
            f"EVAL_COORD_PORT={coord_port}",
        ]
        shared_env = {
            "TPU_NUM_HOSTS": "2",
            "TPU_HEAD_HOST": "127.0.0.1",
            "EVAL_COORD_POLL_S": "5",
            "EVAL_COORD_GRACE_S": "15",
            "EVAL_COORD_EXIT_RETRIES": "10",
        }
        worker_proc = subprocess.Popen(
            common_args,
            cwd=worker_dir,
            env=self._base_env({
                **shared_env, "TPU_WORKER_ID": "1"
            }),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        leader_proc = subprocess.Popen(
            common_args,
            cwd=leader_dir,
            env=self._base_env({
                **shared_env, "TPU_WORKER_ID": "0"
            }),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            l_out, l_err = leader_proc.communicate(timeout=30)
            w_out, w_err = worker_proc.communicate(timeout=30)
        finally:
            for p in (leader_proc, worker_proc):
                if p.poll() is None:
                    p.kill()

        self.assertEqual(leader_proc.returncode, 0, l_out + l_err)
        self.assertEqual(worker_proc.returncode, 0, w_out + w_err)
        expected = ("after leader done; exiting 0", "received leader done")
        self.assertTrue(any(msg in w_out for msg in expected), w_out + w_err)

    def test_multihost_leader_eval_failure_still_stops_worker_cleanly(self):
        server_port = _free_port()
        coord_port = _free_port()
        env_out = os.path.join(self.root, "fail_env.txt")
        eval_marker = os.path.join(self.root, "fail_eval.txt")

        server_cmd = textwrap.dedent(f"""\
            if [ "${{TPU_WORKER_ID:-0}}" = "0" ]; then
              exec python3 {self.fake_server} {server_port} {env_out}
            else
              while true; do sleep 0.2; done
            fi
        """)
        eval_cmd = (f"python3 {self.fake_eval} {eval_marker} 1 "
                    "# base_url=${EVAL_BASE_URL}")
        leader_dir = self._make_workdir("fail_leader", server_cmd, eval_cmd)
        worker_dir = self._make_workdir("fail_worker", server_cmd, eval_cmd)

        common_args = [
            "bash",
            SCRIPT,
            "SERVED_MODEL_NAME=test/model",
            f"SERVER_PORT={server_port}",
            f"EVAL_COORD_PORT={coord_port}",
        ]
        shared_env = {
            "TPU_NUM_HOSTS": "2",
            "TPU_HEAD_HOST": "127.0.0.1",
            "EVAL_COORD_POLL_S": "0.2",
            "EVAL_COORD_GRACE_S": "15",
        }
        worker_proc = subprocess.Popen(
            common_args,
            cwd=worker_dir,
            env=self._base_env({
                **shared_env, "TPU_WORKER_ID": "1"
            }),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        leader_proc = subprocess.Popen(
            common_args,
            cwd=leader_dir,
            env=self._base_env({
                **shared_env, "TPU_WORKER_ID": "0"
            }),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            l_out, l_err = leader_proc.communicate(timeout=30)
            w_out, w_err = worker_proc.communicate(timeout=30)
        finally:
            for p in (leader_proc, worker_proc):
                if p.poll() is None:
                    p.kill()

        self.assertEqual(leader_proc.returncode, 1, l_out + l_err)
        self.assertEqual(worker_proc.returncode, 0, w_out + w_err)
        self.assertIn("eval exited rc=1", l_out)

    def test_multihost_worker_early_crash_fails_fast(self):
        coord_port = _free_port()
        work = self._make_workdir(
            "early_crash",
            "echo 'vllm patch does not apply: bad.patch'; exit 4",
            "echo base_url",
        )
        proc = subprocess.run(
            [
                "bash",
                SCRIPT,
                "SERVED_MODEL_NAME=test/model",
                f"EVAL_COORD_PORT={coord_port}",
            ],
            cwd=work,
            env=self._base_env({
                "TPU_NUM_HOSTS": "2",
                "TPU_WORKER_ID": "1",
                "TPU_HEAD_HOST": "127.0.0.1",
                "EVAL_COORD_POLL_S": "0.2",
                "EVAL_COORD_EXIT_RETRIES": "2",
            }),
            text=True,
            capture_output=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(proc.returncode, 4, proc.stdout + proc.stderr)
        self.assertIn("server exited early (rc=4)", proc.stdout)
        self.assertIn("vllm patch does not apply: bad.patch", proc.stdout)

    def test_multihost_missing_head_host_fails_fast(self):
        work = self._make_workdir("no_head", "true", "echo base_url")
        t0 = time.monotonic()
        proc = subprocess.run(
            ["bash", SCRIPT, "SERVED_MODEL_NAME=test/model"],
            cwd=work,
            env=self._base_env({
                "TPU_NUM_HOSTS": "2",
                "TPU_WORKER_ID": "0"
            }),
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(proc.returncode, 1)
        self.assertLess(time.monotonic() - t0, 5.0)
        self.assertIn("requires TPU_HEAD_HOST", proc.stderr)

    def test_multihost_leader_sigterm_stops_beacon_and_closes_pipe(self):
        server_port = _free_port()
        coord_port = _free_port()
        env_out = os.path.join(self.root, "sigterm_env.txt")
        leader_stopped = os.path.join(self.root, "sigterm_leader_stopped.txt")
        eval_marker = os.path.join(self.root, "sigterm_eval.txt")

        server_cmd = (f"exec python3 {self.fake_server} {server_port} "
                      f"{env_out} {leader_stopped}")
        eval_cmd = (f"python3 {self.fake_eval} {eval_marker} 0 "
                    "# base_url=${EVAL_BASE_URL}")
        leader_dir = self._make_workdir("sigterm_leader", server_cmd, eval_cmd)
        ready_file = os.path.join(leader_dir, ".eval_coord_ready")

        leader_proc = subprocess.Popen(
            [
                "bash",
                SCRIPT,
                "SERVED_MODEL_NAME=test/model",
                f"SERVER_PORT={server_port}",
                f"EVAL_COORD_PORT={coord_port}",
            ],
            cwd=leader_dir,
            env=self._base_env({
                "TPU_NUM_HOSTS": "2",
                "TPU_WORKER_ID": "0",
                "TPU_HEAD_HOST": "127.0.0.1",
                "EVAL_COORD_GRACE_S": "60",
            }),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                ready = os.path.exists(ready_file)
                stopped = os.path.exists(leader_stopped)
                if ready and stopped:
                    break
                if leader_proc.poll() is not None:
                    break
                time.sleep(0.05)
            self.assertTrue(os.path.exists(ready_file), "beacon not ready")
            self.assertTrue(os.path.exists(leader_stopped), "server still up")

            t0 = time.monotonic()
            leader_proc.send_signal(signal.SIGTERM)
            # communicate() waits for pipe EOF across all inheritors, mirroring
            # gcs_staging.py's FIFO/tee wait on pod teardown.
            l_out, _ = leader_proc.communicate(timeout=10)
            elapsed = time.monotonic() - t0
        finally:
            if leader_proc.poll() is None:
                leader_proc.kill()

        self.assertLess(elapsed, 5.0, f"hung {elapsed:.2f}s:\n{l_out}")
        self.assertFalse(os.path.exists(ready_file))
        with self.assertRaises(OSError):
            with socket.create_connection(("127.0.0.1", coord_port), 1.0):
                pass

    def test_unknown_key_fails(self):
        work = self._make_workdir("bad_key", "true", "echo base_url")
        proc = subprocess.run(
            ["bash", SCRIPT, "SERVED_MODEL_NAME=test/model", "BOGUS=1"],
            cwd=work,
            env=self._base_env(),
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn("unknown key 'BOGUS'", proc.stderr)

    def test_offline_missing_lm_eval_fails_fast_without_pip_or_server(self):
        server_marker = os.path.join(self.root, "offline_server_ran.txt")
        uv_marker = os.path.join(self.root, "offline_uv_ran.txt")
        fake_bin = os.path.join(self.root, "offline_bin")
        os.makedirs(fake_bin)
        fake_uv = os.path.join(fake_bin, "uv")
        with open(fake_uv, "w", encoding="utf-8") as fh:
            fh.write(f"#!/bin/sh\necho ran > {uv_marker}\nexit 0\n")
        os.chmod(fake_uv, 0o755)

        # Shadow `lm_eval` with a broken module so `import lm_eval` fails even
        # if the host Python happens to have `lm_eval` installed.
        broken_py = os.path.join(self.root, "broken_pylib")
        os.makedirs(broken_py)
        with open(os.path.join(broken_py, "lm_eval.py"), "w",
                  encoding="utf-8") as fh:
            fh.write("raise ImportError('no lm_eval in image')\n")

        work = self._make_workdir(
            "offline_no_lmeval",
            f"echo started > {server_marker}",
            "echo base_url",
        )
        for offline_var, offline_val in (
            ("HF_HUB_OFFLINE", "1"),
            ("HF_HUB_OFFLINE", "true"),
            ("HF_DATASETS_OFFLINE", "1"),
            ("TRANSFORMERS_OFFLINE", "1"),
        ):
            with self.subTest(offline_var=offline_var,
                              offline_val=offline_val):
                env = self._base_env({
                    offline_var:
                    offline_val,
                    "PYTHONPATH":
                    broken_py,
                    "PATH":
                    f"{fake_bin}:{os.environ.get('PATH', '')}",
                })
                proc = subprocess.run(
                    ["bash", SCRIPT, "SERVED_MODEL_NAME=test/model"],
                    cwd=work,
                    env=env,
                    text=True,
                    capture_output=True,
                    timeout=10,
                    check=False,
                )
                self.assertEqual(proc.returncode, 1)
                self.assertIn("lm_eval is not installed", proc.stderr)
                self.assertIn("offline mode is active", proc.stderr)
                self.assertIn("lm-eval[api]==0.5.0.dev1", proc.stderr)
                self.assertFalse(os.path.exists(uv_marker))
                self.assertFalse(os.path.exists(server_marker))

    def test_offline_exports_hf_datasets_offline_to_eval(self):
        port = _free_port()
        env_out = os.path.join(self.root, "offline_srv_env.txt")
        eval_env_out = os.path.join(self.root, "offline_eval_env.txt")
        eval_marker = os.path.join(self.root, "offline_eval_ran.txt")
        work = self._make_workdir(
            "offline_happy",
            f"python3 {self.fake_server} {port} {env_out}",
            f"python3 {self.fake_eval} {eval_marker} 0 {eval_env_out} # base_url=${{EVAL_BASE_URL}}",
        )
        proc = subprocess.run(
            [
                "bash",
                SCRIPT,
                "SERVED_MODEL_NAME=test/model",
                f"SERVER_PORT={port}",
            ],
            cwd=work,
            env=self._base_env({"HF_HUB_OFFLINE": "1"}),
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        with open(eval_env_out, encoding="utf-8") as fh:
            eval_env = dict(line.strip().split("=", 1) for line in fh
                            if "=" in line)
        self.assertEqual(eval_env["HF_DATASETS_OFFLINE"], "1")


# lm_eval as far as the recipe can tell: `datasets` writes a filter's result
# beside the data it read, and takes a lock in the cache folder.
STUB_LM_EVAL = textwrap.dedent("""\
    import os
    import pathlib


    class TaskManager:
        pass


    class Task:
        dataset = None
        instances = ()

        def __init__(self, name):
            self.task_name = name

        def download(self):
            cache = pathlib.Path(os.environ.get("HF_DATASETS_CACHE")
                                 or os.environ["HF_HOME"] + "/datasets")
            (cache / f"{self.task_name}.lock").write_text("")
            self.folder = cache / self.task_name
            self.dataset = (self.folder / "data.arrow").read_text().split()

        @property
        def eval_docs(self):
            (self.folder / "cache-filter.arrow").write_text("x")
            return self.dataset

        def build_all_requests(self, limit, rank, world_size):
            self.instances = [(self.folder / "fewshot.arrow").read_text()]


    def get_task_dict(names, manager):
        return {"group": {n: Task(n) for n in names}}
""")
STUB_EVAL = textwrap.dedent("""\
    import os
    import pathlib
    from lm_eval.tasks import Task

    for name in os.environ["EVAL_TASKS"].split(","):
        task = Task(name)
        task.download()
        assert task.eval_docs
    print("evaluated from", os.environ["HF_HOME"])
    for model in pathlib.Path(os.environ["HF_HUB_CACHE"]).glob("models--*"):
        print("model", os.readlink(model))
""")

# Two records a question, one per filter as gsm8k writes them: the first parses
# PARSED of each ten questions, the second none. lm_eval nests an answer in one
# list or two, by its version.
TWO_FILTER_EVAL = textwrap.dedent("""\
    import json, os
    out, k = os.environ["EVAL_OUTPUT_DIR"], int(os.environ["PARSED"])
    with open(out + "/samples_t.jsonl", "w") as f:
        for i in range(20):
            for name in ("flexible-extract", "strict-match"):
                ok = name == "flexible-extract" and i % 10 < k
                got = ["42" if ok else "[invalid]"]
                print(json.dumps({
                    "doc_id": i, "filter": name,
                    "resps": [["42" if ok else "Let me think"]],
                    "filtered_resps": [got] if i % 2 else got}), file=f)
    json.dump({"results": {"t": {"exact_match,flexible-extract": k / 10}},
               "n-samples": {"t": {"effective": 20}}},
              open(out + "/results_1.json", "w"))
""")


class ParsedAnswersTest(_Case):
    """Recorded: a baseline of 0.0493 on a ten-choice test was anchored; the
    model wrote its reasoning and no answer was parsed."""

    def _eval(self, parsed):
        for name, text in (("server.py", THINKING_SERVER_PY),
                           ("ev.py", TWO_FILTER_EVAL)):
            with open(os.path.join(self.root, name), "w",
                      encoding="utf-8") as fh:
                fh.write(text)
        port = _free_port()
        work = self._make_workdir(
            "work", f"exec python3 {self.root}/server.py {port}",
            f"python3 {self.root}/ev.py --tasks t"
            " # ${EVAL_OUTPUT_DIR} base_url=${EVAL_BASE_URL}")
        return subprocess.run(
            ["bash", SCRIPT, "SERVED_MODEL_NAME=m", f"SERVER_PORT={port}"],
            cwd=work,
            env=self._base_env({
                "SWITCH": "",
                "PARSED": str(parsed)
            }),
            text=True,
            capture_output=True,
            timeout=60,
            check=False)

    def test_under_half_the_questions_parsed_is_no_result(self):
        # Each question counts once, parsed if any filter parsed it.
        for parsed, code in ((0, 3), (4, 3), (5, 0), (10, 0)):
            with self.subTest(parsed=f"{parsed}/10"):
                got = self._eval(parsed)
                self.assertEqual(got.returncode, code, got.stdout + got.stderr)
                self.assertIn(f"eval-summary: parsed answers={2 * parsed}/20",
                              got.stdout)
                self.assertEqual("eval-invalid: " in got.stdout, bool(code))
                if code:
                    self.assertRegex(
                        got.stdout, f"only {2 * parsed} of 20 questions"
                        ".*one that did not: .*Let me think")


@unittest.skipIf(os.geteuid() == 0, "root writes to a read-only folder")
class ReadOnlyStagedFolderTest(_Case):
    """A staged folder that a job may only read. Recorded: a job loaded its
    model for 20 minutes, then lm_eval's filter could not write beside the data
    in a read-only bucket mount."""

    def setUp(self):
        super().setUp()
        self.libs = os.path.join(self.root, "libs")
        os.makedirs(os.path.join(self.libs, "lm_eval"))
        for name, text in (("__init__.py", ""), ("tasks.py", STUB_LM_EVAL)):
            with open(os.path.join(self.libs, "lm_eval", name),
                      "w",
                      encoding="utf-8") as fh:
                fh.write(text)
        self.staged = os.path.join(self.root, "staged")
        self.home = os.path.join(self.staged, "hf_home")
        for path, text in (("manifest.json", '{"lm_eval_version": "x"}'),
                           ("hf_home/datasets/one/data.arrow", "a b"),
                           ("hf_home/datasets/one/fewshot.arrow",
                            "f"), ("hf_home/datasets/two/data.arrow", "c"),
                           ("hf_home/datasets/two/fewshot.arrow",
                            "f"), ("hf_home/hub/datasets--d/refs/main", "sha"),
                           ("hf_home/hub/models--m/blobs/weights", "w" * 999)):
            path = os.path.join(self.staged, path)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        self.tmp = os.path.join(self.root, "tmp")
        os.makedirs(self.tmp)
        # The pod's own cache, with the model it serves.
        self.pod = os.path.join(self.root, "pod")
        os.makedirs(os.path.join(self.pod, "hub", "models--served"))
        self.addCleanup(self._chmod, "u+w")

    def _chmod(self, mode):
        subprocess.run(["chmod", "-R", mode, self.staged], check=False)

    def _files(self):
        return sorted(
            os.path.join(folder, f)
            for folder, _, names in os.walk(self.staged) for f in names)

    def _eval(self, tasks="one,two", command="--tasks ${EVAL_TASKS}", **env):
        """(process, whether the server was started) of a job on the folder,
        read-only as the mount has it."""
        self._chmod("a-w")
        port = _free_port()
        started = os.path.join(self.root, "started")
        if os.path.exists(started):
            os.remove(started)
        script = os.path.join(self.root, "stub_eval.py")
        with open(script, "w", encoding="utf-8") as fh:
            fh.write(STUB_EVAL)
        work = self._make_workdir(
            "work", f"touch {started}; exec python3 {self.fake_server} {port}"
            f" {self.root}/server_env",
            f"python3 {script} {command} # base_url=${{EVAL_BASE_URL}}")
        env = self._base_env({"TMPDIR": self.tmp, "HF_HOME": self.pod, **env})
        env["PYTHONPATH"] = self.libs + ":" + env["PYTHONPATH"]
        # The image's python3 is the one that has the libraries.
        with open(os.path.join(self.libs, "python3"), "w",
                  encoding="utf-8") as fh:
            fh.write(f'#!/bin/bash\nexec {sys.executable} "$@"\n')
        os.chmod(fh.name, 0o755)
        env["PATH"] = self.libs + ":" + env["PATH"]
        proc = subprocess.run([
            "bash", SCRIPT, "SERVED_MODEL_NAME=m", f"EVAL_TASKS={tasks}",
            f"SERVER_PORT={port}",
            f"ACCURACY_OFFLINE_DIR={os.path.relpath(self.staged, work)}"
        ],
                              cwd=work,
                              env=env,
                              text=True,
                              capture_output=True,
                              timeout=60,
                              check=False)
        return proc, os.path.exists(started)

    def test_the_eval_runs_and_the_folder_stays_as_it_was(self):
        before = self._files()
        proc, started = self._eval()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertTrue(started)
        self.assertRegex(proc.stdout, r"eval-proof: 2 tasks, 3 documents")
        self.assertRegex(proc.stdout, f"evaluated from {self.tmp}/")
        # Models are linked, the folder's and the pod's own: the eval command
        # may name the tokenizer of either.
        for home, name in ((self.home, "m"), (self.pod, "served")):
            self.assertIn(
                f"model {os.path.realpath(home)}/hub/models--{name}\n",
                proc.stdout)
        self.assertEqual(self._files(), before)
        # The copy goes with the job.
        self.assertEqual(
            [f for _, _, names in os.walk(self.tmp) for f in names], [])

    def test_a_cache_variable_of_the_image_does_not_win(self):
        proc, _ = self._eval(HF_DATASETS_CACHE=f"{self.home}/datasets",
                             HF_HUB_CACHE=f"{self.home}/hub")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_a_task_that_cannot_run_costs_no_server(self):
        os.remove(os.path.join(self.home, "datasets", "two", "fewshot.arrow"))
        proc, started = self._eval()
        self.assertEqual(proc.returncode, 1)
        self.assertFalse(started)
        self.assertRegex(proc.stderr,
                         r"task two: FileNotFoundError: .*fewshot")
        # Neither does a task the folder was not built for.
        self._chmod("u+w")
        proc, started = self._eval(tasks="one,three")
        self.assertFalse(started)
        self.assertIn("task three: FileNotFoundError", proc.stderr)
        # Nor a command that runs others than the tasks that were checked,
        # even one that names them among others.
        for command in ("--tasks four", "--tasks one,two,four"):
            proc, started = self._eval(command=command)
            self.assertEqual((proc.returncode, started), (1, False))
            self.assertIn("does not run EVAL_TASKS=one,two", proc.stderr)

    def test_the_early_check_finds_the_fault_the_job_would_stop_on(self):
        env = self._base_env({"TMPDIR": self.tmp})
        env["PYTHONPATH"] = self.libs + ":" + env["PYTHONPATH"]
        # The proof has no server command: no template to read, so no import.
        imported = os.path.join(self.root, "transformers_imported")
        with open(os.path.join(self.libs, "transformers.py"),
                  "w",
                  encoding="utf-8") as fh:
            fh.write(f"open({imported!r}, 'w').close()\n")
        lost = os.path.join(self.home, "datasets", "two", "fewshot.arrow")
        for code, said in ((0, "eval-proof: 2 tasks, 3 documents"),
                           (1, "task two: FileNotFoundError: .*fewshot")):
            with self.subTest(said):
                self._chmod("a-w")
                done = subprocess.run([
                    sys.executable,
                    os.path.join(os.path.dirname(SCRIPT),
                                 "accuracy_offline.py"), "check", "--tasks",
                    "one,two", "--dir", self.staged
                ],
                                      cwd=self.root,
                                      env=env,
                                      text=True,
                                      capture_output=True,
                                      timeout=60,
                                      check=False)
                self.assertEqual(done.returncode, code, done.stderr)
                self.assertRegex(
                    json.loads(done.stdout.splitlines()[0])["proof"], said)
                self.assertEqual("CRITICAL ERROR: " in done.stdout, bool(code))
                self.assertFalse(os.path.exists(imported))
                self._chmod("u+w")
                if not code:
                    os.remove(lost)


# A server whose prompt changes when SWITCH is false; it refuses the names it
# does not know. An eval command that writes down its arguments.
THINKING_SERVER_PY = textwrap.dedent("""\
    import http.server, json, os, sys

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.say({})
        def do_POST(self):
            ask = json.loads(self.rfile.read(int(
                self.headers["Content-Length"])))
            switch, given = os.environ["SWITCH"], ask.get(
                "chat_template_kwargs") or {}
            if self.path == "/tokenize":
                known = not (set(given) - {switch}) or not switch
                return self.say({"tokens": [1, given.get(switch, True)]},
                                200 if known else 400)
            self.say({"choices": [{"message": {"content": "391"}}]})
        def say(self, body, code=200):
            raw = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        def log_message(self, *_):
            pass

    http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])),
                                    Handler).serve_forever()
""")
ARGV_EVAL_PY = textwrap.dedent("""\
    import json, os, sys
    with open(os.environ["RAN"], "w") as fh:
        json.dump(sys.argv[1:], fh)
""")
# transformers as far as the recipe uses it: a template that thinks.
STUB_TRANSFORMERS = textwrap.dedent("""\
    class AutoTokenizer:
        @classmethod
        def from_pretrained(cls, path, **_):
            return cls()
        def apply_chat_template(self, chat, enable_thinking=True, **_):
            return f"thinks: {enable_thinking}"
""")


class ThinkingSwitchTest(_Case):
    """Recorded: a command that left the template's thinking on got only a
    warning, and 16% of its answers were cut off and scored as wrong."""

    def _eval(self, flags="", switch="enable_thinking", server=""):
        """(process, whether the server started, the eval's arguments)."""
        ran, started = (os.path.join(self.root, n) for n in ("ran", "started"))
        for path in (ran, started):
            if os.path.exists(path):
                os.remove(path)
        for name, text in (("server.py", THINKING_SERVER_PY),
                           ("ev.py", ARGV_EVAL_PY), ("transformers.py",
                                                     STUB_TRANSFORMERS),
                           ("model/tokenizer_config.json", "{}")):
            path = os.path.join(self.root, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        port = _free_port()
        work = self._make_workdir(
            "work", f"touch {started}; exec python3 {self.root}/server.py"
            f" {port} {server}", f"python3 {self.root}/ev.py base_url {flags}")
        env = self._base_env({"SWITCH": switch, "RAN": ran})
        env["PYTHONPATH"] = f"{self.root}:{env['PYTHONPATH']}"
        proc = subprocess.run(
            ["bash", SCRIPT, "SERVED_MODEL_NAME=m", f"SERVER_PORT={port}"],
            cwd=work,
            env=env,
            text=True,
            capture_output=True,
            timeout=60,
            check=False)
        argv = None
        if os.path.exists(ran):
            with open(ran, encoding="utf-8") as fh:
                argv = json.load(fh)
        return proc, os.path.exists(started), argv

    def test_a_command_that_leaves_thinking_on_stops_with_the_flag(self):
        model = f"--model {self.root}/model"
        for flags, switch, server, started in (
                # The checkpoint's own template is read before the server starts.
            ("", "enable_thinking", model, False),
                # The server's flag may change it: then the server is asked.
            ("", "enable_thinking", f"{model} --chat-template x", True),
            ("", "enable_thinking", f"{model} --chat_template x", True),
            ("", "enable_thinking", f"{model} --tokenizer {self.root}", True),
            ("", "enable_thinking",
             f"{model} --default_chat_template_kwargs x", True),
                # Only --gen_kwargs reaches the template.
            ("--gen_kwargs max_new_tokens=4096 --model_args "
             "enable_thinking=false", "enable_thinking", "", True),
                # A name in a path sets nothing; this template refuses the other.
            ("--output_path /x/thinking=1", "thinking", "", True),
        ):
            with self.subTest(flags=flags, server=server):
                proc, did_start, argv = self._eval(flags, switch, server)
                self.assertEqual((proc.returncode, did_start, argv),
                                 (1, started, None), proc.stdout)
                self.assertIn(
                    "--gen_kwargs '{\"chat_template_kwargs\": "
                    f"{{\"{switch}\": false}}}}'", proc.stderr)

    def test_a_command_that_says_runs_as_it_is_written(self):
        off = '{"chat_template_kwargs": {"enable_thinking": false}}'
        until = 'max_new_tokens=4096,until=["<|im_end|>"]'
        for flags, switch, argv in (
            (f"--gen_kwargs '{until}' --gen_kwargs '{off}'", "enable_thinking",
             ["--gen_kwargs", until, "--gen_kwargs", off]),
                # Thinking kept on, in escaped JSON.
            ("--gen_kwargs " +
             off.replace("false", "true").replace('"', '\\"').replace(" ", ""),
             "enable_thinking",
             ["--gen_kwargs",
              off.replace("false", "true").replace(" ", "")]),
                # No switch in the template: nothing to say.
            (f"--gen_kwargs '{until}'", "", ["--gen_kwargs", until]),
        ):
            with self.subTest(flags=flags, switch=switch):
                proc, _, ran = self._eval(flags, switch)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(ran, ["base_url", *argv])


if __name__ == "__main__":
    unittest.main()
