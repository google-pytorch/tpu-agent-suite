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
"""Tests for serving_sweep_injob.sh: which loopback the in-job client uses."""

from __future__ import annotations

import json
import os
import pathlib
import re
import signal
import socket
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

SCRIPT = pathlib.Path(__file__).resolve().parent / "serving_sweep_injob.sh"

# The server recipe: answers /health on one address only.
FAKE_SERVER = r'''
import http.server, socket, sys
host, port = sys.argv[1], int(sys.argv[2])
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
    def log_message(self, *args):
        pass
class Server(http.server.HTTPServer):
    address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
Server((host, port), Handler).serve_forever()
'''
# Stands in for serving_benchmark.py: records the argv each shape was given.
FAKE_CLIENT = r'''
import json, os, sys
with open("client_calls.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(sys.argv[1:]) + "\n")
with open("client_env.json", "w", encoding="utf-8") as f:
    json.dump({"no_proxy": os.environ.get("no_proxy", ""), "NO_PROXY": os.environ.get("NO_PROXY", "")}, f)
print("{}")
'''
SID = "isl64_osl8"


def _free_port(host: str) -> int | None:
    """A free port on `host`, or None when this machine has no such address."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as s:
            s.bind((host, 0))
            return s.getsockname()[1]
    except OSError:
        return None


class InjobClientTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        (self.dir / "fake_server.py").write_text(FAKE_SERVER, encoding="utf-8")
        (self.dir / "serving_benchmark.py").write_text(FAKE_CLIENT,
                                                       encoding="utf-8")

    def _run(self,
             recipe: str,
             port: int,
             timeout: float = 30.0,
             extra_env: dict[str, str] | None = None,
             equals_flag: bool = False):
        """Run the wrapper; return (returncode, stdout, the clients' argv)."""
        (self.dir / "_server_recipe.sh").write_text(recipe, encoding="utf-8")
        (self.dir / "sweep_injob_plan.json").write_text(json.dumps({
            "port":
            port,
            "keep_server":
            False,
            "output_dirs": [],
            "recipe":
            "_server_recipe.sh",
            "interpreter":
            "",
            "shapes": [{
                "id":
                SID,
                "argv":
                (([f"--base-url=http://127.0.0.1:{port}"] if equals_flag else
                  ["--base-url", f"http://127.0.0.1:{port}"]) + [
                      "--isl-osl", "64:8", "--output-dir",
                      f"shards/{SID}/serving_bench"
                  ]),
            }],
        }),
                                                        encoding="utf-8")
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("TPU_WORKER_ID", "JOB_COMPLETION_INDEX")
            and not k.lower().endswith("_proxy")
        }
        env["TPU_AGENT_SUITE_PYTHON"] = sys.executable
        if extra_env:
            env.update(extra_env)
        # Its own process group: a wrapper that never sees the server is
        # killed with the server it started.
        with subprocess.Popen(["bash", str(SCRIPT)],
                              cwd=self.dir,
                              env=env,
                              stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL,
                              text=True,
                              start_new_session=True) as proc:
            try:
                out, _ = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.communicate()
                self.fail(f"the in-job client never reached the server on "
                          f"port {port} within {timeout:.0f}s")
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
        calls_path = self.dir / "client_calls.jsonl"
        calls = ([
            json.loads(line) for line in calls_path.read_text().splitlines()
        ] if calls_path.exists() else [])
        return proc.returncode, out, calls

    def _serve_on(self, host: str):
        port = _free_port(host)
        if port is None:
            self.skipTest(f"this machine has no {host}")
        rc, out, calls = self._run(
            f'exec "{sys.executable}" fake_server.py "{host}" {port}\n', port)
        self.assertEqual(rc, 0, out)
        self.assertIn("serving_sweep: all_shapes_done", out)
        self.assertEqual(len(calls), 1)
        self.assertEqual((self.dir / "shards" / SID / "serving_bench" /
                          "exit_code").read_text().strip(), "0")
        argv = calls[0]
        return port, argv[argv.index("--base-url") + 1], argv

    def test_ipv6_only_server_is_reached_and_named_by_ipv6_loopback(self):
        # An IPv6-only pod: nothing answers on 127.0.0.1.
        port, base_url, argv = self._serve_on("::1")
        self.assertEqual(base_url, f"http://[::1]:{port}")
        # Only --base-url is rewritten.
        self.assertEqual(argv[2:], [
            "--isl-osl", "64:8", "--output-dir", f"shards/{SID}/serving_bench"
        ])

    def test_ipv4_server_keeps_the_ipv4_loopback(self):
        port, base_url, _ = self._serve_on("127.0.0.1")
        self.assertEqual(base_url, f"http://127.0.0.1:{port}")

    def test_loopback_probe_and_client_bypass_proxy(self):
        # Verify merge/wildcard variants in-process without extra subprocesses.
        match = re.search(r"def _client_env\(\):.*?    return env\n",
                          SCRIPT.read_text(encoding="utf-8"), re.DOTALL)
        self.assertIsNotNone(match)
        ns = {"os": os}
        exec(match.group(0), ns)  # pylint: disable=exec-used
        client_env_fn = ns["_client_env"]
        for label, base_env, expected in (
            ("no_proxy_only", {
                "no_proxy": "example.internal"
            }, "example.internal,127.0.0.1,::1,localhost"),
            ("NO_PROXY_only", {
                "NO_PROXY": "metadata.google.internal,10.0.0.0/8"
            }, "metadata.google.internal,10.0.0.0/8,127.0.0.1,::1,localhost"),
            ("wildcard_preserved", {
                "NO_PROXY": "*"
            }, "*"),
        ):
            with self.subTest(label), unittest.mock.patch.dict(os.environ,
                                                               base_env,
                                                               clear=True):
                got = client_env_fn()
                self.assertEqual(got["no_proxy"], expected)
                self.assertEqual(got["NO_PROXY"], expected)
        # Single end-to-end subprocess check with unreachable proxies and
        # --base-url=<v> rewrite.
        host, port = next(
            ((h, p) for h in ("::1", "127.0.0.1")
             if (p := _free_port(h)) is not None),
            (None, None),
        )
        if host is None or port is None:
            self.skipTest("no loopback address available")
        rc, out, calls = self._run(
            f'exec "{sys.executable}" fake_server.py "{host}" {port}\n',
            port,
            extra_env={
                "http_proxy": "http://127.0.0.1:1",
                "all_proxy": "http://127.0.0.1:1",
                "no_proxy": "a.internal,shared.internal",
                "NO_PROXY": "shared.internal,b.internal",
            },
            equals_flag=True)
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(calls), 1)
        expected_url = f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"
        self.assertEqual(calls[0][0], f"--base-url={expected_url}")
        cenv = json.loads((self.dir / "client_env.json").read_text())
        expected_merged = "a.internal,shared.internal,b.internal,127.0.0.1,::1,localhost"
        self.assertEqual(cenv["no_proxy"], expected_merged)
        self.assertEqual(cenv["NO_PROXY"], expected_merged)

    def test_a_server_that_exits_ends_the_job_without_a_client(self):
        port = _free_port("127.0.0.1") or _free_port("::1")
        if port is None:
            self.skipTest("no loopback address available")
        rc, out, calls = self._run("exit 3\n", port)
        self.assertNotEqual(rc, 0)
        self.assertEqual(calls, [])
        self.assertNotIn("all_shapes_done", out)

    def _grandchild_is_stopped(self, spawn: str):
        """The server forks `spawn` (a worker that outlives it) then execs."""
        port = _free_port("127.0.0.1")
        if port is None:
            self.skipTest("this machine has no 127.0.0.1")
        recipe = (f"{spawn} &\n"
                  "echo $! > grandchild.pid\n"
                  f'exec "{sys.executable}" fake_server.py 127.0.0.1 {port}\n')
        # The worker inherits the wrapper's stdout: had it survived,
        # `communicate` would block on the open pipe until the timeout.
        rc, out, calls = self._run(
            recipe,
            port,
            timeout=25.0,
            extra_env={"SERVING_SWEEP_STOP_GRACE_S": "2"})
        self.assertEqual(rc, 0, out)
        self.assertIn("serving_sweep: all_shapes_done", out)
        self.assertEqual(len(calls), 1)
        pid = int((self.dir / "grandchild.pid").read_text())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_stopping_the_server_stops_the_workers_it_forked(self):
        self._grandchild_is_stopped("sleep 300")

    def test_a_worker_that_ignores_sigterm_is_killed(self):
        self._grandchild_is_stopped("(trap '' TERM; exec sleep 300)")


if __name__ == "__main__":
    unittest.main()
