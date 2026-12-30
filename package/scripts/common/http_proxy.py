#!/usr/bin/env python3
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
"""An asyncio HTTP/1.1 proxy in front of several inference servers.

    python3 http_proxy.py --port 8000 --backends 8001,8002

A request goes to the healthy backend with the fewest in flight (round robin
on ties) and its response streams back until the backend closes it. `/health`
is 200 only when every backend is; `--pinned` paths go to backend 0 (503
while it is down), `--broadcast` paths to all. `start_proxies` runs 1 or N
processes (SO_REUSEPORT).
Override `Pool.pick` or `Proxy.handle` to route otherwise.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import os
import random
import signal
import socket
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass

HOP_BY_HOP = frozenset({
    'connection', 'keep-alive', 'proxy-connection', 'te', 'trailer', 'upgrade'
})
BACKLOG = 4096
Headers = Sequence[tuple[str, str]]


def _loopback() -> str:
    """The loopback address this host has: IPv4, else IPv6 (`::1`)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(('127.0.0.1', 0))
            return '127.0.0.1'
        except OSError:
            return '::1'


LOOPBACK = _loopback()
ANY_HOST = '::' if ':' in LOOPBACK else '0.0.0.0'


def url_host(host: str) -> str:
    """`host` as it goes in a URL or a Host header (IPv6 in brackets)."""
    return f'[{host}]' if ':' in host and not host.startswith('[') else host


def _request_head(method: str, target: str, headers: Headers, body: bytes,
                  host: str, port: int) -> bytes:
    out = [f'{method} {target} HTTP/1.1']
    for name, value in headers:
        low = name.lower()
        if low not in HOP_BY_HOP and low not in ('content-length',
                                                 'transfer-encoding', 'host'):
            out.append(f'{name}: {value}')
    out += [
        f'Host: {url_host(host)}:{port}', f'Content-Length: {len(body)}',
        'Connection: close', '', ''
    ]
    return '\r\n'.join(out).encode('latin-1')


async def request(host: str,
                  port: int,
                  method: str,
                  target: str,
                  headers: Headers = (),
                  body: bytes = b'') -> tuple[int, bytes]:
    """One non-streaming request: (status, raw response); 502 if unreachable,
    reset before its reply, or answering with no status line."""
    try:
        reader, writer = await asyncio.open_connection(host, port)
    except OSError as exc:
        return 502, _simple('502 Bad Gateway', str(exc).encode())
    try:
        writer.write(
            _request_head(method, target, headers, body, host, port) + body)
        await writer.drain()
        raw = await reader.read()
    except OSError as exc:  # e.g. reset or closed mid-request
        return 502, _simple('502 Bad Gateway', str(exc).encode())
    finally:
        await _close(writer)
    parts = raw.split(b'\r\n', 1)[0].split(b' ', 2)
    if len(parts) < 2 or not parts[1].isdigit():
        return 502, _simple('502 Bad Gateway', b'no status line')
    return int(parts[1]), raw


async def up(port: int, path: str = '/health', host: str = LOOPBACK) -> bool:
    """Whether `GET path` answers 2xx within 2 s."""
    try:
        code, _ = await asyncio.wait_for(request(host, port, 'GET', path), 2)
    except asyncio.TimeoutError:
        return False
    return 200 <= code < 300


@dataclass
class Backend:
    port: int
    host: str = LOOPBACK
    healthy: bool = False
    inflight: int = 0


class Pool:
    """Least-outstanding-requests choice over healthy backends."""

    def __init__(self, backends: Sequence[Backend], offset: int = 0) -> None:
        self.backends = list(backends)
        self._rr = itertools.count(offset)

    def all_healthy(self) -> bool:
        return bool(self.backends) and all(b.healthy for b in self.backends)

    def pick(self,
             path: str = '',
             headers: Headers = (),
             body: bytes = b'') -> Backend | None:
        """The backend for one request; None when none is healthy."""
        del path, headers, body  # every backend serves every request here
        live = [b for b in self.backends if b.healthy]
        if not live:
            return None
        low = min(b.inflight for b in live)
        tied = [b for b in live if b.inflight == low]
        return tied[next(self._rr) % len(tied)]


def _simple(status: str, body: bytes) -> bytes:
    return (f'HTTP/1.1 {status}\r\nContent-Type: text/plain; charset=utf-8\r\n'
            f'Content-Length: {len(body)}\r\nConnection: close\r\n\r\n'
            ).encode('latin-1') + body


async def _close(writer: asyncio.StreamWriter) -> None:
    writer.close()
    try:
        await writer.wait_closed()
    except Exception:  # noqa: BLE001
        pass


async def _read_body(reader: asyncio.StreamReader, headers: Headers) -> bytes:
    lowered = {k.lower(): v for k, v in headers}
    if 'content-length' in lowered:
        n = int(lowered['content-length'] or 0)
        return await reader.readexactly(n) if n > 0 else b''
    if 'chunked' not in lowered.get('transfer-encoding', '').lower():
        return b''
    body = bytearray()
    while size := int((await reader.readuntil(b'\r\n')).split(b';', 1)[0]
                      or b'0', 16):
        body += await reader.readexactly(size)
        await reader.readexactly(2)
    await reader.readuntil(b'\r\n')
    return bytes(body)


class Proxy:
    """Answers each client connection with one backend's response."""

    def __init__(
        self,
        pool: Pool,
        health_path: str = '/health',
        pinned_paths: Sequence[str] = (),
        broadcast_paths: Sequence[str] = ()
    ) -> None:
        self.pool = pool
        self.health_path = health_path
        self.pinned_paths = frozenset(pinned_paths)
        self.broadcast_paths = frozenset(broadcast_paths)

    async def connection(self, reader: asyncio.StreamReader,
                         writer: asyncio.StreamWriter) -> None:
        """The server callback: read one request, answer it, close."""
        try:
            head = await reader.readuntil(b'\r\n\r\n')
            lines = head.decode('latin-1').split('\r\n')
            method, target, _ = lines[0].split(' ', 2)
            headers = [(k.strip(), v.strip())
                       for k, _, v in (x.partition(':') for x in lines[1:]
                                       if x)]
            body = await _read_body(reader, headers)
            await self.handle(method, target, headers, body, writer)
        except (ConnectionError, asyncio.IncompleteReadError,
                asyncio.LimitOverrunError, ValueError):
            pass
        finally:
            await _close(writer)

    async def handle(self, method: str, target: str, headers: Headers,
                     body: bytes, writer: asyncio.StreamWriter) -> None:
        """Answer one parsed request on `writer`."""
        path = target.split('?', 1)[0]
        if path in (self.health_path, '/health'):
            ok = self.pool.all_healthy()
            ready = f'{sum(b.healthy for b in self.pool.backends)} healthy'
            writer.write(
                _simple('200 OK', b'ok') if ok else _simple(
                    '503 Service Unavailable', ready.encode()))
        elif path in self.broadcast_paths:
            await self.broadcast(method, target, headers, body, writer)
        else:
            if path in self.pinned_paths:  # backend 0's, or none
                first = (self.pool.backends or [None])[0]
                backend = first if first and first.healthy else None
            else:
                backend = self.pool.pick(path, headers, body)
            if backend is None:
                writer.write(_simple('503 Service Unavailable', b'no backend'))
            else:
                await self.forward(backend, method, target, headers, body,
                                   writer)
        await writer.drain()

    async def forward(self, backend: Backend, method: str, target: str,
                      headers: Headers, body: bytes,
                      writer: asyncio.StreamWriter) -> None:
        """Stream `backend`'s response to `writer` as it arrives."""
        backend.inflight += 1
        try:
            up_r, up_w = await asyncio.open_connection(backend.host,
                                                       backend.port)
        except OSError as exc:
            backend.inflight -= 1
            writer.write(_simple('502 Bad Gateway', str(exc).encode()))
            return
        sent = False
        try:
            up_w.write(
                _request_head(method, target, headers, body, backend.host,
                              backend.port) + body)
            await up_w.drain()
            while chunk := await up_r.read(65536):
                writer.write(chunk)
                sent = True
                await writer.drain()
        except OSError as exc:  # a reset before any byte came back: a 502
            if not sent:
                writer.write(_simple('502 Bad Gateway', str(exc).encode()))
        finally:
            backend.inflight -= 1
            await _close(up_w)

    async def broadcast(self, method: str, target: str, headers: Headers,
                        body: bytes, writer: asyncio.StreamWriter) -> None:
        """Send to every backend; answer with backend 0's reply when all
        succeed or none has the path (404 or 405), a 503 with no backend, else
        a 502 naming the failures."""
        if not self.pool.backends:
            writer.write(_simple('503 Service Unavailable', b'no backend'))
            return
        results = await asyncio.gather(
            *(request(b.host, b.port, method, target, headers, body)
              for b in self.pool.backends))
        failed = [(i, c) for i, (c, _) in enumerate(results)
                  if not 200 <= c < 300]
        if not failed or all(c in (404, 405) for c, _ in results):
            writer.write(results[0][1])
        else:
            detail = ', '.join(f'backend {i}: HTTP {c}' for i, c in failed)
            writer.write(
                _simple('502 Bad Gateway',
                        f'broadcast {target} failed ({detail})'.encode()))


async def health_loop(backends: Sequence, path: str, period_s: float) -> None:
    """Keep each item's `.healthy` current (anything with `.port`)."""
    while True:
        for b in backends:
            b.healthy = await up(b.port, path, getattr(b, 'host', LOOPBACK))
        await asyncio.sleep(period_s)


async def _until_parent_dies(parent: int | None) -> None:
    """Return once the process that started this proxy is gone."""
    if parent is None:
        await asyncio.Event().wait()
    while os.getppid() == parent:
        await asyncio.sleep(1.0)


async def serve(proxy: Proxy,
                host: str,
                port: int,
                health_period_s: float = 2.0,
                reuse_port: bool = False,
                backlog: int = BACKLOG,
                parent_pid: int | None = None) -> None:
    """Run `proxy` on host:port until cancelled or the parent is gone."""
    server = await asyncio.start_server(proxy.connection,
                                        host,
                                        port,
                                        limit=1 << 22,
                                        backlog=backlog,
                                        reuse_port=reuse_port)
    health = asyncio.create_task(
        health_loop(proxy.pool.backends, proxy.health_path, health_period_s))
    try:
        async with server:  # until the parent is gone (or cancelled)
            await asyncio.wait(
                {
                    asyncio.create_task(server.serve_forever()),
                    asyncio.create_task(_until_parent_dies(parent_pid))
                },
                return_when=asyncio.FIRST_COMPLETED)
    finally:
        health.cancel()


def die_with(parent: int):
    """A `preexec_fn`: the child gets SIGTERM when `parent` dies (Linux)."""

    def preexec() -> None:
        if sys.platform.startswith('linux'):
            import ctypes  # pylint: disable=import-outside-toplevel
            ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
        if os.getppid() != parent:  # it died before the prctl
            os._exit(1)

    return preexec


def start_proxies(
    port: int,
    backends: Sequence[int],
    workers: int = 1,
    host: str = ANY_HOST,
    extra: Sequence[str] = ()) -> list[subprocess.Popen]:
    """`workers` proxy processes on host:port (SO_REUSEPORT when more than
    one), each stopping when this process dies; `extra` adds CLI flags."""
    cmd = [
        sys.executable,
        os.path.abspath(__file__), f'--port={port}', f'--host={host}',
        '--backends=' + ','.join(map(str, backends)),
        f'--parent-pid={os.getpid()}', *(['--reuse-port'] * (workers > 1)),
        *extra
    ]
    return [
        subprocess.Popen(
            cmd,
            start_new_session=True,  # noqa: S603
            preexec_fn=die_with(os.getpid())) for _ in range(max(1, workers))
    ]


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--host', default=ANY_HOST)
    p.add_argument('--backends', required=True, help='comma-separated ports')
    p.add_argument('--health-path', default='/health')
    p.add_argument('--health-period-s', type=float, default=2.0)
    p.add_argument('--pinned', default='', help='comma-separated paths')
    p.add_argument('--broadcast', default='', help='comma-separated paths')
    p.add_argument('--reuse-port', action='store_true')
    p.add_argument('--parent-pid', type=int, default=None)
    a = p.parse_args(argv)
    ports = [int(x) for x in a.backends.split(',') if x]
    pool = Pool([Backend(x) for x in ports],
                offset=random.randrange(max(1, len(ports))))
    proxy = Proxy(pool, a.health_path, [x for x in a.pinned.split(',') if x],
                  [x for x in a.broadcast.split(',') if x])
    asyncio.run(
        serve(proxy,
              a.host,
              a.port,
              a.health_period_s,
              a.reuse_port,
              parent_pid=a.parent_pid))
    return 0


if __name__ == '__main__':
    sys.exit(main())
