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
"""Library parts for serving one model as N replicas behind one port.

One inference server per replica slice of the host, each pinned to its own
chips: nothing crosses between replicas, so a model that fits on fewer chips
stops paying cross-chip collectives on every layer. To the serving harness it
is still one server, behind `http_proxy.py`. This module has no command line
yet; it provides:

* `replica_env`: replica i's chip pin (`TPU_VISIBLE_CHIPS`,
  `TPU_VISIBLE_DEVICES`, `TPU_PROCESS_BOUNDS`, `TPU_CHIPS_PER_PROCESS_BOUNDS`,
  `ALLOW_MULTIPLE_LIBTPU_LOAD`, a distinct `TPU_PROCESS_PORT`) and its HTTP
  port as `REPLICA_PORT`.
* `rewrite_port`: a server command with its port flag pointing at a replica's.
* `Replica`: one server process, logged to a file; with `mirror`, its output
  also goes to stdout with the ready line reworded, so a log waiter does not
  see it before every replica is up. `stop()` sends its process group
  SIGTERM, then SIGKILL after a grace period.
* `_start_proxies`: `http_proxy.py` processes on one port, with
  `PINNED_REPLICA0_PATHS` pinned to replica 0 and `BROADCAST_PATHS` (cache
  resets) sent to all.
"""

from __future__ import annotations

import argparse
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import http_proxy

# The ready line log waiters match: replica 0's mirrored stdout must not print
# it before every replica and the proxy answer /health.
READY_LOG_MARKER = b'Application startup complete'
# Endpoints one server must answer (e.g. a profiler start/stop pair).
PINNED_REPLICA0_PATHS = frozenset({
    '/metrics', '/v1/models', '/version', '/start_profile', '/stop_profile',
    '/is_sleeping', '/sleep', '/wake_up'
})
# Cache resets, sent to every replica.
BROADCAST_PATHS = frozenset(
    {'/reset_prefix_cache', '/reset_mm_cache', '/flush_cache'})


def chip_bounds(chips: int) -> str:
    """3D chip bounds string for `chips` physical chips."""
    shapes = {1: '1,1,1', 2: '1,2,1', 4: '2,2,1', 8: '2,2,2', 16: '2,2,4'}
    if chips not in shapes:
        raise ValueError(f'unsupported chips per replica: {chips}')
    return shapes[chips]


def tpu_topology(chips: int, devices_per_chip: int = 2) -> str:
    """`TORCH_TPU_TOPOLOGY` / `TPU_PROCESS_BOUNDS` for one replica: 4D, e.g.
    `1,1,1,2` for one 2-TensorCore chip (TorchTPU `get_tpu_topology`)."""
    return f'{chip_bounds(chips)},{devices_per_chip}'


def worker_chip_bounds() -> str:
    """Per-worker `TPU_CHIPS_PER_PROCESS_BOUNDS` matching `tpu_topology` rank."""
    return '1,1,1,1'


def replica_env(index: int,
                *,
                chips_per_replica: int,
                devices_per_chip: int,
                port: int,
                process_port_base: int,
                master_port_base: int = 29600) -> dict[str, str]:
    """Environment overrides that pin replica `index` to its TensorCores.

    `TPU_VISIBLE_DEVICES` (one index per TensorCore) is TorchTPU's source of
    truth; `VLLM_TPU_DEVICE_ORDER` maps each worker's `local_rank` to one of
    them. Multi-device replicas also get disjoint slicebuilder addresses and
    `MASTER_PORT`.
    """
    n_devices = chips_per_replica * devices_per_chip
    devices = list(range(index * n_devices, (index + 1) * n_devices))
    topo = tpu_topology(chips_per_replica, devices_per_chip)
    sb_ports = [
        process_port_base + index * n_devices + d for d in range(n_devices)
    ]
    sb_addrs = ','.join(f'localhost:{p}' for p in sb_ports)
    visible = ','.join(map(str, devices))
    env = {
        'VLLM_TPU_DEVICE_ORDER': visible,
        'TPU_VISIBLE_DEVICES': visible,
        'TPU_VISIBLE_CHIPS': visible,
        'TORCH_TPU_TOPOLOGY': topo,
        'TPU_PROCESS_BOUNDS': topo,
        'TPU_CHIPS_PER_PROCESS_BOUNDS': worker_chip_bounds(),
        'TPU_PROCESS_PORT': str(sb_ports[0]),
        'ALLOW_MULTIPLE_LIBTPU_LOAD': '1',
        'REPLICA_INDEX': str(index),
        'REPLICA_PORT': str(port),
    }
    if n_devices > 1:
        env['TORCH_TPU_SLICEBUILDER_ADDRESSES'] = sb_addrs
        env['MASTER_ADDR'] = http_proxy.LOOPBACK
        env['MASTER_PORT'] = str(master_port_base + index)
    return env


def rewrite_port(cmd: Sequence[str], port: int) -> list[str]:
    """`cmd` with every `--port N`, `--port=N`, `-p N` or `-p=N` (the forms
    serve_vllm.sh takes) pointing at `port`."""
    out: list[str] = []
    skip = False
    for i, tok in enumerate(cmd):
        if skip:
            skip = False
            continue
        flag = tok.split('=', 1)[0]
        if flag not in ('--port', '-p'):
            out.append(tok)
        elif '=' in tok:
            out.append(f'{flag}={port}')
        elif i + 1 < len(cmd):
            out += [tok, str(port)]
            skip = True
        else:
            out.append(tok)
    return out


class Replica:
    """One server process and its routing state."""

    def __init__(self,
                 index: int,
                 port: int,
                 cmd: list[str],
                 env: dict[str, str],
                 log_path: Path,
                 mirror: bool,
                 suppress_ready_marker: bool = True) -> None:
        self.index = index
        self.port = port
        self.cmd = cmd
        self.env = env
        self.log_path = log_path
        self.mirror = mirror
        self.suppress_ready_marker = suppress_ready_marker
        self.proc: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, 'ab', buffering=0)  # noqa: SIM115
        env = dict(os.environ, **self.env)
        print(
            f'[replica_launcher] start replica {self.index} port'
            f' {self.port}: {shlex.join(self.cmd)} (pins:'
            f" {', '.join(f'{k}={v}' for k, v in sorted(self.env.items()))})",
            flush=True)
        self.proc = subprocess.Popen(  # noqa: S603
            self.cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            preexec_fn=http_proxy.die_with(os.getpid()))
        threading.Thread(target=self._pump, args=(log, ), daemon=True).start()

    def _pump(self, log) -> None:  # noqa: ANN001
        assert self.proc is not None and self.proc.stdout is not None
        for line in iter(self.proc.stdout.readline, b''):
            log.write(line)
            if self.mirror:
                out_line = line
                if self.suppress_ready_marker and READY_LOG_MARKER in out_line:
                    # The log keeps it; stdout waits for every replica.
                    out_line = out_line.replace(
                        READY_LOG_MARKER,
                        b'replica 0 startup complete (waiting for all replicas)'
                    )
                sys.stdout.buffer.write(out_line)
                sys.stdout.flush()
        log.close()

    def poll(self) -> int | None:
        return self.proc.poll() if self.proc is not None else None

    def stop(self, grace_s: float = 20.0) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline and self.proc.poll() is None:
            time.sleep(0.2)
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def _start_proxies(args: argparse.Namespace,
                   ports: Sequence[int]) -> list[subprocess.Popen]:
    """`args.proxy_workers` processes of `http_proxy.py` on `args.port`."""
    extra = [
        f'--health-path={args.health_path}',
        f'--health-period-s={args.health_period_s}',
        f"--pinned={','.join(sorted(PINNED_REPLICA0_PATHS))}",
        f"--broadcast={','.join(sorted(BROADCAST_PATHS))}"
    ]
    return http_proxy.start_proxies(args.port, ports, args.proxy_workers,
                                    args.host, extra)
