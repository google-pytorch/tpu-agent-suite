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
"""Tests for replica_launcher.py (fake servers, standard library only)."""

from __future__ import annotations

import argparse
import io
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import replica_launcher  # noqa: E402

FAKE_SERVER = textwrap.dedent('''
    import json, os, sys
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    port, resets = int(sys.argv[1]), 0

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass
        def reply(self, code, body=b""):
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            self.reply(200, json.dumps({"port": port, "resets": resets}).encode())
        def do_POST(self):  # a cache reset; 404 with FAKE_404 set
            global resets
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if os.environ.get("FAKE_404"):
                return self.reply(404)
            resets += 1
            self.reply(200, b'{"ok": true}')

    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
''')


def _free_ports(n: int) -> list[int]:
    socks = [socket.socket() for _ in range(n)]
    for s in socks:
        s.bind(('127.0.0.1', 0))
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    return ports


def _req(url: str, data: bytes | None = None) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, data, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except OSError:
        return 0, b''


class PureFunctionsTest(unittest.TestCase):

    def test_rewrite_port(self):
        cmd = 's --port 80 --port=80 -p 80 -p=80 --portx=80 -p'.split()
        self.assertEqual(replica_launcher.rewrite_port(cmd, 1),
                         's --port 1 --port=1 -p 1 -p=1 --portx=80 -p'.split())

    def test_replica_env_pins_disjoint_cores_and_ports(self):

        def env(i, chips=1):
            return replica_launcher.replica_env(i,
                                                chips_per_replica=chips,
                                                devices_per_chip=2,
                                                port=8100 + i,
                                                process_port_base=8476)

        envs = [env(i) for i in range(4)]
        devices, topo = ['0,1', '2,3', '4,5', '6,7'], ['1,1,1,2'] * 4
        for key, want in (
            ('VLLM_TPU_DEVICE_ORDER', devices),
            ('TPU_VISIBLE_DEVICES', devices),
            ('TPU_VISIBLE_CHIPS', devices),
            ('TORCH_TPU_TOPOLOGY', topo),
            ('TPU_PROCESS_BOUNDS', topo),
            ('TPU_CHIPS_PER_PROCESS_BOUNDS', ['1,1,1,1'] * 4),
            ('REPLICA_PORT', ['8100', '8101', '8102', '8103']),
        ):
            with self.subTest(key=key):
                self.assertEqual([e[key] for e in envs], want)
        sb_ports = [
            addr for e in envs
            for addr in e['TORCH_TPU_SLICEBUILDER_ADDRESSES'].split(',')
        ]
        self.assertEqual(len(set(sb_ports)), 8)
        self.assertEqual(len({e['MASTER_PORT'] for e in envs}), 4)
        e1 = env(1, chips=2)
        self.assertEqual((e1['TPU_VISIBLE_DEVICES'], e1['TORCH_TPU_TOPOLOGY']),
                         ('4,5,6,7', '1,2,1,2'))


def _wait_for(check, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not check():
        if time.monotonic() > deadline:
            raise AssertionError('timed out')
        time.sleep(0.05)


class ReplicaTest(unittest.TestCase):
    """One `Replica` process: its mirrored output and its stop."""

    def _replica(self, tmp: str, code: str, mirror: bool = False):
        r = replica_launcher.Replica(0, 0, [sys.executable, '-c', code], {},
                                     Path(tmp) / 'replica_0.log', mirror)
        r.start()
        self.addCleanup(r.stop, 0.1)
        return r

    def test_mirrored_stdout_hides_the_ready_line_the_log_keeps(self):
        out = mock.Mock(buffer=io.BytesIO())
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
                sys, 'stdout', out):
            r = self._replica(
                tmp, 'print("INFO:     Application startup complete.")', True)
            _wait_for(lambda: r.poll() is not None and b'\n' in out.buffer.
                      getvalue())
            log = r.log_path.read_bytes()
        self.assertIn(replica_launcher.READY_LOG_MARKER, log)
        self.assertNotIn(replica_launcher.READY_LOG_MARKER,
                         out.buffer.getvalue())

    def test_stop_terminates_then_kills_what_ignores_sigterm(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = self._replica(tmp, 'import time; time.sleep(60)')
            r.stop(grace_s=5)
            self.assertEqual(r.poll(), -signal.SIGTERM)
            r = self._replica(
                tmp, 'import signal, time\n'
                'signal.signal(signal.SIGTERM, signal.SIG_IGN)\n'
                'print("ignoring", flush=True)\ntime.sleep(60)')
            _wait_for(lambda: b'ignoring' in r.log_path.read_bytes())
            r.stop(grace_s=0.5)
            _wait_for(lambda: r.poll() is not None, 5)  # SIGKILL, not reaped
            self.assertEqual(r.poll(), -signal.SIGKILL)


class ProxyTest(unittest.TestCase):
    """The launcher's proxy process alone, in front of two fake servers."""

    def test_pins_replica_0_and_broadcasts_resets(self):
        for missing, code, resets in (
            (False, 200, [1, 1]),
            (True, 404, [0, 0]),  # no replica has the path: still a 404
        ):
            with self.subTest(missing=missing), \
                    tempfile.TemporaryDirectory() as tmp:
                script = Path(tmp) / 'fake_server.py'
                script.write_text(FAKE_SERVER)
                port, *backends = _free_ports(3)
                procs = [
                    subprocess.Popen(
                        [sys.executable,
                         str(script),
                         str(backends[i])],
                        env=dict(os.environ, FAKE_404='1' if missing else ''))
                    for i in range(2)
                ]
                args = argparse.Namespace(port=port,
                                          host='127.0.0.1',
                                          proxy_workers=1,
                                          health_path='/health',
                                          health_period_s=0.2)
                procs += replica_launcher._start_proxies(args, backends)
                url = f'http://127.0.0.1:{port}'
                try:
                    _wait_for(lambda: _req(url + '/health')[0] == 200, 30)
                    self.assertEqual(
                        {
                            json.loads(_req(url + '/v1/models')[1])['port']
                            for _ in range(3)
                        }, {backends[0]})
                    self.assertEqual(
                        _req(url + '/reset_prefix_cache', b'{}')[0], code)
                    self.assertEqual([
                        json.loads(
                            _req(f'http://127.0.0.1:{backends[i]}/x')[1])
                        ['resets'] for i in range(2)
                    ], resets)
                finally:
                    for p in procs:
                        p.kill()
                        p.wait()


if __name__ == '__main__':
    unittest.main()
