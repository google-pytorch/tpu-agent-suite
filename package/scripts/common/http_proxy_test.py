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
"""Tests for http_proxy.py (in-process fake backends, standard library only)."""

from __future__ import annotations

import asyncio
import json
import socket
import struct
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import http_proxy  # noqa: E402

H = '127.0.0.1'


async def _fake(chunks: int = 3,
                gap_s: float = 0.0,
                cut_after: int | None = None):
    """A backend: GET answers its port; POST streams `chunks` SSE events."""

    async def conn(reader, writer):
        head = await reader.readuntil(b'\r\n\r\n')
        n = int(
            next((x.split(b':')[1] for x in head.split(b'\r\n')
                  if x.lower().startswith(b'content-length')), b'0'))
        body = await reader.readexactly(n)
        port = writer.get_extra_info('sockname')[1]
        if head.startswith(b'GET'):
            data = json.dumps({'port': port, 'path': head.split()[1].decode()})
            writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s' %
                         (len(data), data.encode()))
        else:
            writer.write(
                b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n')
            for i in range(chunks):
                if cut_after is not None and i == cut_after:
                    break
                ev = b'data: %s\n\n' % json.dumps({
                    'port': port,
                    'i': i,
                    'body': body.decode()
                }).encode()
                writer.write(b'%x\r\n%s\r\n' % (len(ev), ev))
                await writer.drain()
                await asyncio.sleep(gap_s)
            else:
                writer.write(b'0\r\n\r\n')
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(conn, H, 0)
    return server, server.sockets[0].getsockname()[1]


async def _resetting():
    """A backend that reads each request, then resets the connection."""

    async def conn(reader, writer):
        await reader.readuntil(b'\r\n\r\n')
        writer.get_extra_info('socket').setsockopt(socket.SOL_SOCKET,
                                                   socket.SO_LINGER,
                                                   struct.pack('ii', 1, 0))
        writer.transport.abort()

    server = await asyncio.start_server(conn, H, 0)
    return server, server.sockets[0].getsockname()[1]


async def _raw(port: int, method: str, path: str, body: bytes = b'') -> bytes:
    reader, writer = await asyncio.open_connection(H, port)
    writer.write(b'%s %s HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s' %
                 (method.encode(), path.encode(), len(body), body))
    await writer.drain()
    out = await reader.read()
    writer.close()
    return out


class PoolTest(unittest.TestCase):

    def test_pool_least_outstanding_then_round_robin(self):
        bs = [http_proxy.Backend(0, healthy=True) for _ in range(3)]
        pool = http_proxy.Pool(bs)
        bs[0].inflight, bs[1].inflight, bs[2].inflight = 2, 0, 1
        self.assertIs(pool.pick(), bs[1])
        bs[1].inflight = 1
        self.assertEqual({id(pool.pick())
                          for _ in range(4)}, {id(bs[1]), id(bs[2])})
        bs[1].healthy = bs[2].healthy = False
        self.assertIs(pool.pick(), bs[0])
        bs[0].healthy = False
        self.assertIsNone(pool.pick())

    def test_url_host_brackets_ipv6_only(self):
        self.assertEqual(http_proxy.url_host('::1'), '[::1]')
        self.assertEqual(http_proxy.url_host('[::1]'), '[::1]')
        self.assertEqual(http_proxy.url_host('127.0.0.1'), '127.0.0.1')
        self.assertIn(http_proxy.LOOPBACK, ('127.0.0.1', '::1'))
        self.assertEqual(http_proxy.ANY_HOST == '::', ':'
                         in http_proxy.LOOPBACK)


class WorkersTest(unittest.TestCase):

    def test_one_worker_by_default_and_reuse_port_for_more(self):
        with mock.patch.object(http_proxy.subprocess, 'Popen') as popen:
            self.assertEqual(len(http_proxy.start_proxies(9000, [1, 2])), 1)
            cmd = popen.call_args.args[0]
            self.assertIn('--backends=1,2', cmd)
            self.assertNotIn('--reuse-port', cmd)
            popen.reset_mock()
            self.assertEqual(
                len(http_proxy.start_proxies(9000, [1], 4, extra=['--x=y'])),
                4)
            for call in popen.call_args_list:
                self.assertIn('--reuse-port', call.args[0])
                self.assertEqual(call.args[0][-1], '--x=y')

    def test_backlog_default_is_at_least_1024(self):
        self.assertGreaterEqual(http_proxy.BACKLOG, 1024)
        seen = {}

        async def start_server(*a, **kw):
            seen.update(kw)
            raise RuntimeError('stop')

        proxy = http_proxy.Proxy(http_proxy.Pool([]))
        with mock.patch.object(http_proxy.asyncio, 'start_server',
                               start_server):
            with self.assertRaises(RuntimeError):
                asyncio.run(http_proxy.serve(proxy, H, 0))
        self.assertEqual(seen['backlog'], http_proxy.BACKLOG)
        self.assertFalse(seen['reuse_port'])

    def test_two_processes_share_a_port_with_reuse_port(self):

        async def go():
            proxy = http_proxy.Proxy(http_proxy.Pool([]))
            with socket.socket() as s:
                s.bind((H, 0))
                port = s.getsockname()[1]
            tasks = [
                asyncio.create_task(
                    http_proxy.serve(proxy, H, port, reuse_port=True))
                for _ in range(2)
            ]
            await asyncio.sleep(0.3)
            self.assertEqual([t.done() for t in tasks], [False, False])
            self.assertIn(b' 503 ', await _raw(port, 'GET', '/health'))
            for t in tasks:
                t.cancel()

        asyncio.run(go())


class ProxyTest(unittest.IsolatedAsyncioTestCase):

    async def _proxy(self, ports, proxy_cls=http_proxy.Proxy, pool=None, **kw):
        pool = pool or http_proxy.Pool([http_proxy.Backend(p) for p in ports])
        for b in pool.backends:
            b.healthy = await http_proxy.up(b.port, '/x')
        proxy = proxy_cls(pool, **kw)
        server = await asyncio.start_server(proxy.connection, H, 0)
        self.addAsyncCleanup(self._stop, server)
        return proxy, server.sockets[0].getsockname()[1]

    async def _stop(self, server):
        server.close()
        await server.wait_closed()

    async def _backends(self, n, **kw):
        out = []
        for _ in range(n):
            server, port = await _fake(**kw)
            self.addAsyncCleanup(self._stop, server)
            out.append(port)
        return out

    async def test_request_and_up(self):
        (port, ) = await self._backends(1)
        code, raw = await http_proxy.request(H, port, 'GET', '/v1/models')
        self.assertEqual(code, 200)
        self.assertIn(b'/v1/models', raw)
        self.assertTrue(await http_proxy.up(port, '/health', H))
        with socket.socket() as s:
            s.bind((H, 0))
            dead = s.getsockname()[1]
        self.assertEqual((await http_proxy.request(H, dead, 'GET', '/'))[0],
                         502)
        self.assertFalse(await http_proxy.up(dead))

    async def test_a_reset_mid_request_is_a_502_and_health_goes_on(self):
        server, reset = await _resetting()
        self.addAsyncCleanup(self._stop, server)
        (good, ) = await self._backends(1)
        code, _ = await http_proxy.request(H, reset, 'GET', '/health')
        self.assertEqual(code, 502)
        bs = [http_proxy.Backend(reset, H, True), http_proxy.Backend(good, H)]
        loop = asyncio.create_task(http_proxy.health_loop(bs, '/health', 0.05))
        self.addCleanup(loop.cancel)
        await asyncio.sleep(0.5)
        self.assertFalse(loop.done())
        self.assertEqual([b.healthy for b in bs], [False, True])
        loop.cancel()
        _, port = await self._proxy([good, reset], broadcast_paths=['/reset'])
        got = await _raw(port, 'POST', '/reset', b'{}')
        self.assertIn(b' 502 ', got)
        self.assertIn(b'backend 1: HTTP 502', got)
        # Forwarded, not broadcast: the client still gets a status line.
        proxy, port = await self._proxy([reset])
        proxy.pool.backends[0].healthy = True
        self.assertIn(b' 502 ', await _raw(port, 'POST', '/v1/x', b'{}'))

    async def test_streams_each_chunk_as_it_arrives(self):
        ports = await self._backends(1, chunks=3, gap_s=0.3)
        _, port = await self._proxy(ports)
        reader, writer = await asyncio.open_connection(H, port)
        writer.write(b'POST /v1/completions HTTP/1.1\r\nContent-Length: 2\r\n'
                     b'\r\n{}')
        t0 = asyncio.get_running_loop().time()
        first = await reader.readuntil(b'\n\n')
        self.assertLess(asyncio.get_running_loop().time() - t0, 0.25)
        self.assertIn(b'"i": 0', first)
        rest = await reader.read()
        self.assertEqual(rest.count(b'data: '), 2)
        self.assertTrue(rest.endswith(b'0\r\n\r\n'))
        writer.close()

    async def test_mid_stream_close_ends_the_response_and_frees_the_slot(self):
        ports = await self._backends(1, chunks=5, cut_after=2)
        proxy, port = await self._proxy(ports)
        out = await _raw(port, 'POST', '/v1/completions', b'{}')
        self.assertEqual(out.count(b'data: '), 2)
        self.assertFalse(out.endswith(b'0\r\n\r\n'))
        self.assertEqual(proxy.pool.backends[0].inflight, 0)

    async def test_pinned_and_broadcast_paths(self):
        ports = await self._backends(2)
        _, port = await self._proxy(ports,
                                    pinned_paths=['/v1/models'],
                                    broadcast_paths=['/reset'])
        seen = {
            json.loads(
                (await
                 _raw(port, 'POST', '/v1/completions',
                      b'{}')).split(b'data: ')[1].split(b'\n')[0])['port']
            for _ in range(4)
        }
        self.assertEqual(seen, set(ports))
        for _ in range(3):
            got = await _raw(port, 'GET', '/v1/models')
            self.assertEqual(
                json.loads(got.split(b'\r\n\r\n')[1])['port'], ports[0])
        with mock.patch.object(http_proxy, 'request',
                               wraps=http_proxy.request) as req:
            self.assertIn(b' 200 ', await _raw(port, 'GET', '/reset'))
        self.assertEqual(sorted(c.args[1] for c in req.call_args_list),
                         sorted(ports))

    async def test_read_body_joins_chunks_and_skips_extensions(self):
        reader = asyncio.StreamReader()
        reader.feed_data(b'3;x=1\r\nabc\r\n2\r\nde\r\n0\r\n\r\n')
        reader.feed_eof()
        body = await http_proxy._read_body(reader,
                                           [('Transfer-Encoding', 'chunked')])
        self.assertEqual(body, b'abcde')

    async def test_no_healthy_backend_answers_503(self):
        ports = await self._backends(1)
        proxy, port = await self._proxy(ports)
        self.assertIn(b' 200 ', await _raw(port, 'GET', '/health'))
        self.assertIn(b'data: ', await _raw(port, 'POST', '/v1/x', b'{}'))
        proxy.pool.backends[0].healthy = False
        self.assertIn(b'no backend', await _raw(port, 'POST', '/v1/x', b'{}'))

    async def test_a_pinned_path_is_503_while_backend_0_is_down(self):
        ports = await self._backends(2)
        proxy, port = await self._proxy(ports, pinned_paths=['/stop_profile'])
        proxy.pool.backends[0].healthy = False
        got = await _raw(port, 'POST', '/stop_profile')
        self.assertIn(b' 503 ', got)
        self.assertIn(b'no backend', got)
        _, empty = await self._proxy([],
                                     pinned_paths=['/stop_profile'],
                                     broadcast_paths=['/reset'])
        self.assertIn(b' 503 ', await _raw(empty, 'POST', '/stop_profile'))
        self.assertIn(b' 503 ', await _raw(empty, 'POST', '/reset'))

    async def test_a_subclass_routes_and_answers_its_own_paths(self):
        ports = await self._backends(2)

        class ByPath(http_proxy.Pool):

            def pick(self, path='', headers=(), body=b''):
                return self.backends[1 if path.endswith('/two') else 0]

        class TwoStage(http_proxy.Proxy):

            async def handle(self, method, target, headers, body, writer):
                if target == '/staged':
                    first = await http_proxy.request(H, ports[0], 'GET', '/a')
                    writer.write(first[1])
                    return await writer.drain()
                return await super().handle(method, target, headers, body,
                                            writer)

        pool = ByPath([http_proxy.Backend(p) for p in ports])
        _, port = await self._proxy(ports, TwoStage, pool)
        got = await _raw(port, 'GET', '/v1/two')
        self.assertEqual(
            json.loads(got.split(b'\r\n\r\n')[1])['port'], ports[1])
        got = await _raw(port, 'GET', '/staged')
        self.assertEqual(json.loads(got.split(b'\r\n\r\n')[1])['path'], '/a')


if __name__ == '__main__':
    unittest.main()
