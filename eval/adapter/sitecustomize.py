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
"""Runtime Lifecycle Adapter for Harbor GKE Environment.

Intercepts GKEEnvironment.start() to stage files declared in environment.mounts
into the remote GKE pod using GKEEnvironment's native upload_file() and upload_dir()
methods with secure permissions (chmod 600 for credentials).
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import os
import re
import shlex
import shutil
import sys
import tempfile
from pathlib import Path

try:
    from harbor.environments.gke import GKEEnvironment
except ImportError:
    GKEEnvironment = None

try:
    from harbor.cli.plugins.harbor_hub import \
        HarborHubUploadPlugin as _HarborHubUploadPlugin
    from harbor.models.task.config import \
        ArtifactConfig as _HarborArtifactConfig
    from harbor.trial.hooks import TrialEvent
    from harbor.trial.trial import Trial as _HarborTrial
except ImportError:
    _HarborArtifactConfig = None
    _HarborHubUploadPlugin = None
    _HarborTrial = None
    TrialEvent = None

# harbor imports without its `gke` extra; kubernetes then is not installed, and
# no GKE trial can run, so there is nothing to patch.
try:
    import kubernetes.stream as _k8s_stream_pkg
    from kubernetes.stream import stream
    from kubernetes.stream import ws_client as _k8s_ws_client
except ImportError:
    _k8s_stream_pkg = None
    _k8s_ws_client = None
    stream = None

# ------------------------------------------------------------------------------
# Thread-Safe Kubernetes Stream Patch
# ------------------------------------------------------------------------------
# Upstream kubernetes.stream._websocket_request() mutates `api_client.request`
# in place (`prev = api_client.request; api_client.request = ws_call; ...;
# finally: api_client.request = prev`). If two threads call `stream()` on the
# same CoreV1Api concurrently — or a thread is left running after an
# `asyncio.wait_for` timeout cancels the awaiting coroutine — the second thread
# saves `prev = ws_call` and restores it permanently. Every subsequent REST call
# on that CoreV1Api (`read_namespaced_pod`, `delete_namespaced_pod`) then hits
# `ws_client.websocket_call`, receives HTTP 200 OK instead of 101 Switching
# Protocols, and crashes in `api_client.py` with:
#   AttributeError: 'NoneType' object has no attribute 'decode'.
#
# Shallow-copying ApiClient and its API wrapper per call avoids mutating the
# shared `api_client.request` altogether while keeping the same Configuration
# and RESTClientObject (and auth token refresh state).
if (_k8s_stream_pkg is not None and _k8s_ws_client is not None
        and not getattr(_k8s_stream_pkg, "_eval_safe_stream_patched", False)):

    def _safe_stream(api_method, *args, **kwargs):
        api_obj = api_method.__self__
        api_client = api_obj.api_client
        try:
            configuration = api_client.configuration
        except AttributeError:
            configuration = api_client.config
        binary = kwargs.pop("binary", False)
        ws_client_copy = copy.copy(api_client)
        ws_client_copy.request = functools.partial(
            _k8s_ws_client.websocket_call, configuration, binary=binary)
        ws_api = copy.copy(api_obj)
        ws_api.api_client = ws_client_copy
        out = getattr(ws_api, api_method.__name__)(*args, **kwargs)
        if binary and kwargs.get("_preload_content", True):
            out = (out[2:-1].encode("latin1").decode("unicode_escape").encode(
                "latin1"))
        return out

    _k8s_stream_submod = sys.modules.get("kubernetes.stream.stream")
    if _k8s_stream_submod is not None:
        _k8s_stream_submod.stream = _safe_stream
    _k8s_stream_pkg.stream = _safe_stream
    _k8s_stream_pkg._eval_safe_stream_patched = True

    _gke_mod = sys.modules.get("harbor.environments.gke")
    if _gke_mod is not None and hasattr(_gke_mod, "stream"):
        _gke_mod.stream = _safe_stream
    stream = _safe_stream

HOST_REQUIREMENTS = "requirements-client.txt"
# tpu-diagnostics accepts only the xprof release. Drop a system xprof-nightly,
# and xprof with it: they share a package directory, so removing one breaks
# the other. The requirements install then puts xprof back.
DROP_XPROF_NIGHTLY = (
    "if python3 -m pip show -q xprof-nightly >/dev/null 2>&1; then "
    "python3 -m pip uninstall -y -q xprof-nightly xprof; fi; ")
# Large wheels (google-cloud-aiplatform, xprof) on a cold pod.
HOST_REQUIREMENTS_TIMEOUT_SEC = 900


async def _install_host_requirements(env, mounts) -> None:
    """Install the staged package's host requirements into the pod's python3.

    The package's session-start note tells the agent to stop until they are
    installed, and a task image carries only what its own checks need, so
    without this every trial stops before its first step. The file is the
    staged package's own, trimmed to the skills that build holds. Only when
    the staged package was among the mounts; a failed install is logged and
    the trial goes on, where the agent then reports what is missing.
    """
    host_pkg = os.environ.get("HOST_CENTRAL_PKG")
    pod_pkg = os.environ.get("HOST_CENTRAL_PKG_TARGET")
    if not host_pkg or not pod_pkg:
        return
    if not (Path(host_pkg) / HOST_REQUIREMENTS).is_file():
        return
    if not any(
            os.path.expandvars(mount.get("target") or "") == pod_pkg
            for mount in mounts):
        return
    requirements = f"{pod_pkg}/{HOST_REQUIREMENTS}"
    env.logger.info(
        f"[GKE-Mount-Adapter] Installing {requirements} into pod '{env.pod_name}'..."
    )
    result = await env.exec(
        DROP_XPROF_NIGHTLY +
        "python3 -m pip install --no-cache-dir --quiet -r "
        f"{shlex.quote(requirements)}",
        # An env var rather than --root-user-action, which a pip older than
        # 22.1 rejects; an older pip ignores the variable.
        env={"PIP_ROOT_USER_ACTION": "ignore"},
        user="root",
        timeout_sec=HOST_REQUIREMENTS_TIMEOUT_SEC,
    )
    if result.return_code != 0:
        detail = (result.stderr or result.stdout or "").strip()[-2000:]
        env.logger.warning(
            f"[GKE-Mount-Adapter] Installing {requirements} failed "
            f"(exit {result.return_code}); the agent will be told what is "
            f"missing: {detail}")


try:
    from harbor.environments.docker.docker import DockerEnvironment
except ImportError:
    DockerEnvironment = None

KUBECTL_WRAPPER_HOST_PATH = (Path(__file__).resolve().parent.parent /
                             "kubectl_wrapper.py")
KUBECTL_WRAPPER_CONTAINER_PATH = "/usr/libexec/kubectl-wrapper"
KUBE_GATE_SETUP_SCRIPT_PATH = (Path(__file__).resolve().parent /
                               "kube_gate_setup.sh")


def _trial_id_for_env(env) -> str:
    """Return a valid Kubernetes label value (<=63 chars) identifying the trial."""
    raw = (getattr(env, "pod_name", None) or getattr(env, "session_id", None)
           or "trial")
    sanitized = re.sub(r"[^a-z0-9A-Z_.-]+", "-", str(raw)).strip("-_.")
    if not sanitized:
        sanitized = "trial"
    if len(sanitized) <= 63:
        return sanitized
    digest = hashlib.sha256(str(raw).encode("utf-8")).hexdigest()[:8]
    prefix = sanitized[:63 - len(digest) - 1].rstrip("-_.")
    return f"{prefix}-{digest}"


async def _setup_kube_gate(env) -> None:
    """Provision `agent` and `kube-gate` isolation inside the container.

    Works on both newly built `nexus-host` images and older pinned task images:
    ensures `agent` (uid 1000) and `kube-gate` (uid 1001) exist, installs
    `/usr/libexec/kubectl-wrapper` and the `/usr/local/bin/kubectl` sudo stub,
    moves the mounted kubeconfig and copies ADC into `/etc/kube-gate/` (0600,
    owned by `kube-gate:kube-gate`), and writes `/etc/kube-gate/trial_id`.
    The shell steps are in `kube_gate_setup.sh`, which reads the trial ID from
    `KUBE_GATE_TRIAL_ID`.
    """
    if KUBECTL_WRAPPER_HOST_PATH.is_file():
        # Root-only directory: see the note in kube_gate_setup.sh.
        await env.exec("mkdir -p /usr/libexec", user="root")
        await env.upload_file(KUBECTL_WRAPPER_HOST_PATH,
                              KUBECTL_WRAPPER_CONTAINER_PATH)

    trial_id = _trial_id_for_env(env)
    setup_script = (f"KUBE_GATE_TRIAL_ID={shlex.quote(trial_id)}\n" +
                    KUBE_GATE_SETUP_SCRIPT_PATH.read_text())
    res = await env.exec(setup_script, user="root")
    if res.return_code != 0:
        env.logger.warning(
            f"[Kube-Gate-Adapter] Setup exited {res.return_code}: "
            f"{(res.stderr or res.stdout or '').strip()}")


# ------------------------------------------------------------------------------
# GKE Environment Mount Staging Adapter
# ------------------------------------------------------------------------------
if GKEEnvironment is not None and not getattr(
        GKEEnvironment, "_eval_gke_mounts_patched", False):
    _orig_gke_start = GKEEnvironment.start

    @functools.wraps(_orig_gke_start)
    async def _staged_gke_start(self, force_build: bool) -> None:
        # Execute standard GKE start (pod creation, wait for exec ready, etc.)
        await _orig_gke_start(self, force_build)

        mounts = getattr(self, "_mounts", None)
        if not mounts:
            await _setup_kube_gate(self)
            return

        self.logger.info(
            f"[GKE-Mount-Adapter] Staging {len(mounts)} mount entries into pod '{self.pod_name}'..."
        )

        for mount in mounts:
            raw_source = mount.get("source")
            raw_target = mount.get("target")
            if not raw_source or not raw_target:
                continue

            # Expand environment variables using the current host environment
            source_str = os.path.expandvars(raw_source)
            target_str = os.path.expandvars(raw_target)
            source_path = Path(source_str)

            if not source_path.exists():
                raise FileNotFoundError(
                    f"[GKE-Mount-Adapter] Required mount source path does not exist: '{source_path}' (raw: '{raw_source}')"
                )

            # Ensure destination parent directory exists inside the container
            parent_dir = target_str if source_path.is_dir() else str(
                Path(target_str).parent)
            await self.exec(f"mkdir -p '{parent_dir}'", user="root")

            self.logger.info(
                f"[GKE-Mount-Adapter] Uploading: '{source_path}' -> '{target_str}'"
            )
            try:
                if source_path.is_dir():
                    await self.upload_dir(source_path, target_str)
                else:
                    await self.upload_file(source_path, target_str)

                # Set restrictive permissions (600) on credentials inside the container
                if "adc.json" in target_str or ("config" in target_str
                                                and ".kube" in target_str):
                    await self.exec(
                        f"chmod 600 '{target_str}' 2>/dev/null || true",
                        user="root",
                    )
                elif mount.get("read_only"):
                    await self.exec(
                        f"chmod -R a+rX '{target_str}' 2>/dev/null || true",
                        user="root",
                    )
                else:
                    await self.exec(
                        f"chmod -R a+rwX '{target_str}' 2>/dev/null || true",
                        user="root",
                    )

                if target_str.endswith(".sh") or "/bin/" in target_str:
                    await self.exec(
                        f"chmod a+x '{target_str}' 2>/dev/null || true",
                        user="root",
                    )
            except Exception as e:
                self.logger.error(
                    f"[GKE-Mount-Adapter] Failed to upload '{source_path}' -> '{target_str}': {e}"
                )
                raise

        self.logger.info(
            f"[GKE-Mount-Adapter] All mounts successfully staged into pod '{self.pod_name}'."
        )
        await _install_host_requirements(self, mounts)
        await _setup_kube_gate(self)

    GKEEnvironment.start = _staged_gke_start
    GKEEnvironment._eval_gke_mounts_patched = True

if DockerEnvironment is not None and not getattr(
        DockerEnvironment, "_eval_docker_kube_gate_patched", False):
    _orig_docker_start = DockerEnvironment.start

    @functools.wraps(_orig_docker_start)
    async def _kube_gate_docker_start(self, force_build: bool) -> None:
        await _orig_docker_start(self, force_build)
        await _setup_kube_gate(self)

    DockerEnvironment.start = _kube_gate_docker_start
    DockerEnvironment._eval_docker_kube_gate_patched = True

# ------------------------------------------------------------------------------
# GKE Tar Transfer Integrity & Chunked Upload Adapter
# ------------------------------------------------------------------------------
# 1. GKEEnvironment.download_dir() and download_file() read `tar cf -` from a
#    text-mode exec websocket, which UTF-8 decodes each frame on its own with
#    errors="replace". A multi-byte character split across two frames (a
#    progress bar's "█" in claude-code.txt) comes back as two U+FFFD, which
#    shifts every byte after it. tarfile then reads the next, garbled header as
#    the end of the archive and stops without an error, so every member after it
#    is dropped -- for Claude Code, the session files Harbor builds
#    trajectory.json from.
# 2. GKEEnvironment.upload_dir() and upload_file() send the entire uncompressed
#    tar buffer in a single `resp.write_stdin(tar_buffer.read())` WebSocket
#    frame. When `/logs/agent` exceeds the GKE/Kubernetes WebSocket single-frame
#    size limit (~32 MiB, e.g. with `antigravity-conversation.db-wal`), the
#    server drops the TLS connection (`ssl.SSLEOFError` /
#    `WebSocketConnectionClosedException: socket is already closed`).
#
# These replacements read/write tar streams as binary frames, chunk stdin writes
# into 64 KiB frames, and require tar's exit status so truncated transfers fail
# and retry cleanly.
_DOWNLOAD_ATTEMPTS = 3
_DOWNLOAD_IDLE_TIMEOUT_SEC = 120.0
_UPLOAD_ATTEMPTS = 3
_UPLOAD_CHUNK_BYTES = 64 * 1024
_UPLOAD_DRAIN_TIMEOUT_SEC = 30.0

if GKEEnvironment is not None and stream is not None and not getattr(
        GKEEnvironment, "_eval_gke_download_patched", False):
    import asyncio
    import shlex
    import tarfile
    import tempfile
    import time

    from harbor.environments.tar_transfer import (extract_dir_from_file,
                                                  pack_dir_to_file)

    class _TarExitError(RuntimeError):
        """tar ran to completion and failed: retrying would not help."""

    def _validate_tar_file(archive_path: Path) -> None:
        size = archive_path.stat().st_size
        with tarfile.open(archive_path, mode="r:") as tar:
            for _ in tar:
                pass
            last_end = tar.offset
        if size - last_end < 1024:
            raise tarfile.ReadError(
                "incomplete tar archive (missing EOF blocks)")
        with archive_path.open("rb") as fh:
            fh.seek(last_end)
            if any(fh.read(1024)):
                raise tarfile.ReadError(
                    "incomplete tar archive (missing EOF blocks)")

    def _read_tar_to_file(self, resp, command: list[str],
                          archive_path: Path) -> None:
        stderr = bytearray()
        bytes_written = 0
        deadline = time.monotonic() + _DOWNLOAD_IDLE_TIMEOUT_SEC
        try:
            with archive_path.open("wb") as out:
                while resp.is_open():
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Timed out after {_DOWNLOAD_IDLE_TIMEOUT_SEC}s"
                            f" of inactivity reading `{' '.join(command)}`"
                            f" in pod {self.pod_name}")
                    resp.update(timeout=1)
                    progressed = False
                    if resp.peek_stdout():
                        chunk = resp.read_stdout()
                        if chunk:
                            out.write(chunk)
                            bytes_written += len(chunk)
                            progressed = True
                    if resp.peek_stderr():
                        err_chunk = resp.read_stderr()
                        if err_chunk:
                            stderr += err_chunk
                            progressed = True
                    if progressed:
                        deadline = (time.monotonic() +
                                    _DOWNLOAD_IDLE_TIMEOUT_SEC)
            # Raises when the stream closed before tar's exit status arrived.
            return_code = self._exec_return_code(resp)
        finally:
            resp.close()
        if return_code != 0:
            err_text = stderr.decode("utf-8", "replace").strip()
            # GNU tar exits 1 ("Some files differed" / "file changed as we read
            # it") when a live log or SQLite WAL file is appended to during
            # archiving. The tar stream on stdout is still valid and complete.
            if return_code == 1 and bytes_written > 0:
                self.logger.warning(
                    f"[GKE-Download-Adapter] `{' '.join(command)}` exited 1"
                    f" (live file modified during read) in pod"
                    f" '{self.pod_name}'; keeping {bytes_written} archive"
                    f" bytes: {err_text}")
                _validate_tar_file(archive_path)
                return
            raise _TarExitError(
                f"`{' '.join(command)}` exited {return_code} in pod"
                f" {self.pod_name}: {err_text}")
        _validate_tar_file(archive_path)

    def _write_tar_from_file(self, resp, archive_path: Path,
                             command: list[str]) -> None:
        stderr = bytearray()
        try:
            with archive_path.open("rb") as fh:
                while True:
                    chunk = fh.read(_UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    resp.write_stdin(chunk)
                    if resp.peek_stderr():
                        stderr += resp.read_stderr()
            resp.close_channel(0)
            deadline = time.monotonic() + _UPLOAD_DRAIN_TIMEOUT_SEC
            while resp.is_open():
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out after {_UPLOAD_DRAIN_TIMEOUT_SEC}s waiting"
                        f" for `{' '.join(command)}` to exit in pod"
                        f" {self.pod_name}")
                resp.update(timeout=1)
                if resp.peek_stderr():
                    stderr += resp.read_stderr()
            # Raises when the stream closed before tar's exit status arrived.
            return_code = self._exec_return_code(resp)
        finally:
            resp.close()
        if return_code != 0:
            raise _TarExitError(
                f"`{' '.join(command)}` exited {return_code} in pod"
                f" {self.pod_name}: {stderr.decode('utf-8', 'replace').strip()}"
            )

    async def _download_tar_to_file(self, command: list[str],
                                    archive_path: Path) -> None:
        await self._ensure_client()
        for attempt in range(1, _DOWNLOAD_ATTEMPTS + 1):
            try:
                resp = await asyncio.to_thread(
                    stream,
                    self._api.connect_get_namespaced_pod_exec,
                    self.pod_name,
                    self.namespace,
                    command=command,
                    stderr=True,
                    stdin=False,
                    stdout=True,
                    tty=False,
                    binary=True,
                    _preload_content=False,
                )
                await asyncio.to_thread(_read_tar_to_file, self, resp, command,
                                        archive_path)
                return
            except Exception as e:
                if isinstance(e,
                              _TarExitError) or attempt == _DOWNLOAD_ATTEMPTS:
                    raise
                self.logger.warning(
                    f"[GKE-Download-Adapter] `{' '.join(command)}` from pod"
                    f" '{self.pod_name}' failed (attempt {attempt}/"
                    f"{_DOWNLOAD_ATTEMPTS}), retrying: {e}")
                await asyncio.sleep(2**attempt)
        raise AssertionError("unreachable")

    async def _upload_tar_file(self, archive_path: Path,
                               target_dir: str) -> None:
        await self._ensure_client()
        command = ["tar", "xf", "-", "-C", target_dir]
        dir_created = False
        for attempt in range(1, _UPLOAD_ATTEMPTS + 1):
            try:
                if not dir_created:
                    await self._wait_for_container_exec_ready()
                    mkdir_result = await self.exec(
                        f"mkdir -p {shlex.quote(target_dir)}", user="root")
                    if mkdir_result.return_code != 0:
                        raise _TarExitError(
                            f"Failed to create target directory {target_dir}:"
                            f" {mkdir_result.stderr}")
                    dir_created = True
                resp = await asyncio.to_thread(
                    stream,
                    self._api.connect_get_namespaced_pod_exec,
                    self.pod_name,
                    self.namespace,
                    command=command,
                    stderr=True,
                    stdin=True,
                    stdout=True,
                    tty=False,
                    binary=True,
                    _preload_content=False,
                )
                await asyncio.to_thread(_write_tar_from_file, self, resp,
                                        archive_path, command)
                return
            except Exception as e:
                if isinstance(e, _TarExitError) or attempt == _UPLOAD_ATTEMPTS:
                    raise
                self.logger.warning(
                    f"[GKE-Upload-Adapter] `{' '.join(command)}` to pod"
                    f" '{self.pod_name}' failed (attempt {attempt}/"
                    f"{_UPLOAD_ATTEMPTS}), retrying: {e}")
                await asyncio.sleep(2**attempt)
        raise AssertionError("unreachable")

    _orig_gke_download_dir = GKEEnvironment.download_dir
    _orig_gke_download_file = GKEEnvironment.download_file
    _orig_gke_upload_dir = GKEEnvironment.upload_dir
    _orig_gke_upload_file = GKEEnvironment.upload_file

    @functools.wraps(_orig_gke_download_dir)
    async def _binary_gke_download_dir(self, source_dir: str,
                                       target_dir: Path | str):
        if self._compose_mode:
            return await _orig_gke_download_dir(self, source_dir, target_dir)
        with tempfile.TemporaryDirectory(prefix="harbor-dl-") as tmp_dir:
            archive_path = Path(tmp_dir) / "archive.tar"
            await _download_tar_to_file(
                self,
                ["sh", "-c", f"cd {shlex.quote(source_dir)} && tar cf - ."],
                archive_path)
            await asyncio.to_thread(extract_dir_from_file, archive_path,
                                    target_dir)

    @functools.wraps(_orig_gke_download_file)
    async def _binary_gke_download_file(self, source_path: str,
                                        target_path: Path | str):
        if self._compose_mode:
            return await _orig_gke_download_file(self, source_path,
                                                 target_path)
        target_path = Path(target_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="harbor-dl-") as tmp_dir:
            archive_path = Path(tmp_dir) / "archive.tar"
            await _download_tar_to_file(self, ["tar", "cf", "-", source_path],
                                        archive_path)
            with tarfile.open(archive_path, mode="r:") as tar:
                for member in tar:
                    if member.name == source_path or member.name.startswith(
                            source_path.lstrip("/")):
                        member.name = target_path.name
                        tar.extract(member,
                                    path=str(target_path.parent),
                                    filter="data")
                        break

    @functools.wraps(_orig_gke_upload_dir)
    async def _chunked_gke_upload_dir(self, source_dir: Path | str,
                                      target_dir: str):
        if self._compose_mode:
            return await _orig_gke_upload_dir(self, source_dir, target_dir)
        source_dir = Path(source_dir)
        if not source_dir.is_dir():
            self.logger.warning(f"No files to upload from {source_dir}")
            return
        with tempfile.TemporaryDirectory(prefix="harbor-ul-") as tmp_dir:
            archive_path = Path(tmp_dir) / "archive.tar"
            await asyncio.to_thread(pack_dir_to_file,
                                    source_dir,
                                    archive_path,
                                    compress=False)
            archive_size = archive_path.stat().st_size
            await _upload_tar_file(self, archive_path, target_dir)
        self.logger.debug(
            f"Successfully uploaded {source_dir} ({archive_size} bytes) to"
            f" {target_dir}")

    @functools.wraps(_orig_gke_upload_file)
    async def _chunked_gke_upload_file(self, source_path: Path | str,
                                       target_path: str):
        if self._compose_mode:
            return await _orig_gke_upload_file(self, source_path, target_path)
        source_path = Path(source_path)
        with tempfile.TemporaryDirectory(prefix="harbor-ul-") as tmp_dir:
            archive_path = Path(tmp_dir) / "archive.tar"
            with tarfile.open(archive_path, mode="w") as tar:
                tar.add(str(source_path), arcname=Path(target_path).name)
            target_dir = str(Path(target_path).parent)
            await _upload_tar_file(self, archive_path, target_dir)

    GKEEnvironment.download_dir = _binary_gke_download_dir
    GKEEnvironment.download_file = _binary_gke_download_file
    GKEEnvironment.upload_dir = _chunked_gke_upload_dir
    GKEEnvironment.upload_file = _chunked_gke_upload_file
    GKEEnvironment._eval_gke_download_patched = True

# ------------------------------------------------------------------------------
# GKE Durable Exec Adapter
# ------------------------------------------------------------------------------
# GKEEnvironment.exec() runs the command as the exec websocket's own process,
# so the command lives exactly as long as that one connection. On Autopilot the
# connection runs apiserver -> konnectivity-agent -> kubelet, and the cluster
# autoscaler drains konnectivity-agent pods whenever it removes a node. Every
# exec tunnelled through a drained agent closes, and the apiserver reports the
# closed stream as a successful exit. An agent run hours long then "finishes"
# with exit 0 mid tool call: Harbor records no exception, downloads the logs and
# scores a half-done trial (four trials cut at the same second on 2026-10-06).
#
# Here the command runs detached in the pod, its output and exit status written
# to files, and the harness attaches to it with short polling execs. A dropped
# poll is retried, and only a status the command itself wrote ends the wait.
_DURABLE_EXEC_DIR = "/tmp/.eval-exec"
# Each poll attaches for at most this long, so a stream that died without
# failing its keepalive ping costs one window, not the run.
_DURABLE_EXEC_POLL_SEC = 600
_DURABLE_EXEC_ATTEMPTS = 10

if GKEEnvironment is not None and not getattr(
        GKEEnvironment, "_eval_gke_durable_exec_patched", False):
    import asyncio
    import shlex
    import uuid

    from harbor.environments.base import ExecResult
    from harbor.environments.gke import GKEExecStreamClosedError

    _orig_gke_exec = GKEEnvironment.exec

    def _durable_launch_script(command: str, run_dir: str) -> str:
        # `mkdir` without -p makes a retried launch a no-op once one attempt
        # has started the command. The outer shell records the status, so an
        # `exit` inside the command cannot skip it.
        d = shlex.quote(run_dir)
        exec_dir = shlex.quote(_DURABLE_EXEC_DIR)
        body = (f"bash -c {shlex.quote(command)}; echo $? > {d}/rc.tmp"
                f" && mv {d}/rc.tmp {d}/rc")
        return (
            f"mkdir -p -m 1777 {exec_dir} && (chmod 1777 {exec_dir} 2>/dev/null"
            f" || true) && if mkdir {d} 2>/dev/null; then"
            f" if command -v setsid >/dev/null 2>&1; then s=setsid; else"
            f" set -m; s=; fi; $s bash -c {shlex.quote(body)} </dev/null"
            f" >{d}/out 2>{d}/err & echo $! > {d}/pid; fi")

    def _durable_wait_script(run_dir: str, sentinel: str, missing: str,
                             max_wait_sec: int) -> str:
        # Polls fast at first, so a short command returns about as soon as it
        # would have attached directly. A process gone without a status was
        # killed outright, and is reported as 255.
        d = shlex.quote(run_dir)
        return (
            f"if [ ! -f {d}/pid ]; then echo {shlex.quote(missing)}; exit 0;"
            f" fi; while [ ! -f {d}/rc ] && [ $SECONDS -lt {max_wait_sec} ];"
            f" do if ! kill -0 \"$(cat {d}/pid)\" 2>/dev/null; then sleep 1;"
            f" if [ ! -f {d}/rc ]; then echo 255 > {d}/rc;"
            f" echo '[GKE-Exec-Adapter] command exited without recording a status'"
            f" >> {d}/err; fi; break; fi;"
            f" if [ $SECONDS -lt 10 ]; then sleep 0.2; else sleep 2; fi; done;"
            f" if [ -f {d}/rc ]; then cat {d}/err >&2; cat {d}/out;"
            f" printf '\\n%s%s\\n' {shlex.quote(sentinel)} \"$(cat {d}/rc)\";"
            f" fi")

    def _split_sentinel(stdout: str | None,
                        sentinel: str) -> tuple[str, int] | None:
        stdout = stdout or ""
        idx = stdout.rfind("\n" + sentinel)
        if idx < 0:
            return None
        try:
            return_code = int(stdout[idx + 1 + len(sentinel):].strip())
        except ValueError:
            return None
        return stdout[:idx], return_code

    @functools.wraps(_orig_gke_exec)
    async def _durable_gke_exec(self,
                                command: str,
                                cwd: str | None = None,
                                env: dict[str, str] | None = None,
                                timeout_sec: int | None = None,
                                user: str | int | None = None) -> ExecResult:
        # GKEEnvironment.exec wraps non-root users in `su <user> -s /bin/bash -c`
        # without `-`. Set HOME, USER, and LOGNAME explicitly when running as
        # `agent` (whose home is `/root`), so `~`, `$HOME` and `$USER` are right
        # whatever the image's `su` passes through.
        effective_user = (user if user is not None else getattr(
            self, "default_user", None))
        if str(effective_user) in ("agent", "1000"):
            env = {
                "HOME": "/root",
                "USER": "agent",
                "LOGNAME": "agent",
                **(env or {}),
            }

        if self._compose_mode:
            return await _orig_gke_exec(self,
                                        command,
                                        cwd=cwd,
                                        env=env,
                                        timeout_sec=timeout_sec,
                                        user=user)

        token = uuid.uuid4().hex
        run_dir = f"{_DURABLE_EXEC_DIR}/{token}"
        sentinel = f"__EVAL_EXEC_{token}_RC="
        missing = f"__EVAL_EXEC_{token}_MISSING"
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_sec if timeout_sec else None

        async def _run(script: str, **kwargs) -> ExecResult | None:
            """One attach; None when the stream closed under it."""
            try:
                return await _orig_gke_exec(self, script, user=user, **kwargs)
            except GKEExecStreamClosedError as e:
                self.logger.warning(
                    f"[GKE-Exec-Adapter] Exec stream to pod '{self.pod_name}'"
                    f" closed early: {e}")
                return None

        async def _kill() -> None:
            d = shlex.quote(run_dir)
            try:
                await asyncio.wait_for(
                    _orig_gke_exec(
                        self,
                        f"p=$(cat {d}/pid 2>/dev/null) && {{ kill -TERM -- -$p"
                        f" 2>/dev/null || {{ pkill -TERM -P $p; kill -TERM $p;"
                        f" }} 2>/dev/null; for _ in $(seq 1 30); do"
                        f" kill -0 -- -$p 2>/dev/null || kill -0 $p"
                        f" 2>/dev/null || break; sleep 0.5; done; }}; true",
                        user=user,
                        timeout_sec=30), 45)
            except Exception as e:
                self.logger.warning(
                    f"[GKE-Exec-Adapter] Could not stop {run_dir} in pod"
                    f" '{self.pod_name}': {e}")

        try:
            launched = False
            failures = 0
            last_error: object = None
            while True:
                if not launched:
                    launch = await _run(_durable_launch_script(
                        command, run_dir),
                                        cwd=cwd,
                                        env=env)
                    if launch is not None and launch.return_code != 0:
                        # Never started (pod not ready, bad user): report it
                        # as the direct exec would have.
                        return launch
                    launched = launch is not None

                if launched:
                    max_wait = _DURABLE_EXEC_POLL_SEC
                    if deadline is not None:
                        remaining = deadline - loop.time()
                        if remaining <= 0:
                            await _kill()
                            return ExecResult(stdout=None,
                                              stderr=f"Command timed out after"
                                              f" {timeout_sec} seconds",
                                              return_code=124)
                        max_wait = max(1, min(max_wait, int(remaining) + 1))
                    started = loop.time()
                    poll = await _run(
                        _durable_wait_script(run_dir, sentinel, missing,
                                             max_wait))
                    done = _split_sentinel(poll.stdout if poll else None,
                                           sentinel)
                    if done is not None:
                        stdout, return_code = done
                        try:
                            await asyncio.wait_for(
                                _orig_gke_exec(
                                    self,
                                    f"rm -rf {shlex.quote(run_dir)}",
                                    user=user,
                                    timeout_sec=30), 45)
                        except Exception:
                            pass
                        return ExecResult(stdout=stdout,
                                          stderr=poll.stderr,
                                          return_code=return_code)
                    if poll is not None and missing in (poll.stdout or ""):
                        # The launch reported success but never ran.
                        launched = False
                    elif (poll is not None and poll.return_code == 0
                          and loop.time() - started >= max_wait - 1):
                        # Still running when the window closed: attach again.
                        failures = 0
                        continue
                    last_error = poll.stderr if poll else "stream closed"
                else:
                    last_error = "launch stream closed"

                # A cut stream, a failed poll or a launch that never ran. Each
                # is retried; a run of them means the pod is gone.
                failures += 1
                if failures >= _DURABLE_EXEC_ATTEMPTS:
                    return ExecResult(
                        stdout=None,
                        stderr=f"Lost contact with {run_dir} in pod"
                        f" {self.pod_name} after {failures} attempts:"
                        f" {last_error}",
                        return_code=1)
                self.logger.warning(
                    f"[GKE-Exec-Adapter] Re-attaching to {run_dir} in pod"
                    f" '{self.pod_name}' ({failures}/{_DURABLE_EXEC_ATTEMPTS}):"
                    f" {last_error}")
                await asyncio.sleep(min(2**failures, 30))
        except asyncio.CancelledError:
            # Harbor cancels the agent run at its timeout. Stop the detached
            # command too, as it would have died with its stream before.
            await _kill()
            raise

    GKEEnvironment.exec = _durable_gke_exec
    GKEEnvironment._eval_gke_durable_exec_patched = True

# ------------------------------------------------------------------------------
# GKE Image Cache Adapter
# ------------------------------------------------------------------------------
# GKEEnvironment._image_exists() asks `gcloud artifacts docker images describe`
# whether the environment's content-addressed tag is already in the registry.
# describe also looks up the image's Container Analysis metadata, through the
# Service Usage API, which a service account bills to its own project. On the
# CI runner that is ml-velocity-actions-production, which has not enabled it,
# so describe fails, Harbor discards its stderr, reads the failure as "not
# found", and rebuilds and pushes the same tag on every run.
#
# `gcloud artifacts docker tags list` only calls Artifact Registry. A failure
# still falls back to building, but is logged.
if GKEEnvironment is not None and not getattr(
        GKEEnvironment, "_eval_gke_image_check_patched", False):
    import asyncio

    @functools.wraps(GKEEnvironment._image_exists)
    async def _tag_list_image_exists(self) -> bool:
        image, tag = self._get_image_url().rsplit(":", 1)
        proc = await asyncio.create_subprocess_exec(
            "gcloud",
            "artifacts",
            "docker",
            "tags",
            "list",
            image,
            "--project",
            self.project_id,
            f"--filter=tag~/{tag}$",
            "--format=value(tag)",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            self.logger.warning(
                f"[GKE-Image-Adapter] Could not check for {image}:{tag}, will"
                f" build it: {stderr.decode('utf-8', 'replace').strip()}")
            return False
        return tag in stdout.decode().split()

    GKEEnvironment._image_exists = _tag_list_image_exists
    GKEEnvironment._eval_gke_image_check_patched = True

# ------------------------------------------------------------------------------
# Antigravity CLI Version Pin
# ------------------------------------------------------------------------------
# Harbor's antigravity-cli agent installs whatever the CLI's installer serves
# as the latest release, so a CLI release would change every trial without a
# change here. Instead each trial container runs .ci/install-agy.sh with the
# pin from .ci/pins.conf: the same script and pin the harness E2E presubmit job
# installs from, so presubmit and the evals exercise one binary. pins.conf
# explains the release choice and the byte patch the script applies. The
# container turns the CLI's self-update off (AGY_CLI_DISABLE_AUTO_UPDATE, set
# by mount_advisor.py and the session supervisor) so the pin holds for the
# whole trial. EVAL_ANTIGRAVITY_CLI_VERSION=latest restores Harbor's own
# install.
CI_PINS_DIR = Path(__file__).resolve().parents[2] / ".ci"
HARNESS_PINS_FILE = CI_PINS_DIR / "pins.conf"
ANTIGRAVITY_CLI_INSTALL_SCRIPT = CI_PINS_DIR / "install-agy.sh"
ANTIGRAVITY_CLI_VERSION_ENV = "EVAL_ANTIGRAVITY_CLI_VERSION"


def antigravity_cli_pin_requested() -> bool:
    """False only when the run asked for the installer's latest release."""
    requested = os.environ.get(ANTIGRAVITY_CLI_VERSION_ENV, "")
    return requested.strip().lower() != "latest"


def read_harness_pins(path: Path = HARNESS_PINS_FILE) -> dict[str, str]:
    """The KEY=VALUE pairs of .ci/pins.conf, without comments or blank lines."""
    pins: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"{path}: expected KEY=VALUE, got {raw!r}")
        pins[key.strip()] = value.strip()
    return pins


def antigravity_cli_install_command(
        pins_file: Path = HARNESS_PINS_FILE,
        script: Path = ANTIGRAVITY_CLI_INSTALL_SCRIPT) -> str:
    """The shell script a trial container runs to install the pinned CLI.

    install-agy.sh sources pins.conf from beside itself, and the container has
    neither file, so the pin's assignments are prepended and the script finds
    its AGY_* variables already set.
    """
    return (pins_file.read_text(encoding="utf-8") + "\n" +
            script.read_text(encoding="utf-8"))


try:
    from harbor.agents.installed.antigravity_cli import AntigravityCli
except ImportError:
    AntigravityCli = None

if AntigravityCli is not None and not getattr(AntigravityCli,
                                              "_eval_cli_pin_patched", False):
    _orig_antigravity_install = AntigravityCli.install
    _orig_validate_reasoning_effort = AntigravityCli._validate_reasoning_effort

    @functools.wraps(_orig_antigravity_install)
    async def _pinned_antigravity_install(self, environment) -> None:
        if not antigravity_cli_pin_requested():
            await _orig_antigravity_install(self, environment)
            return
        await self.ensure_system_dependencies(environment, ("curl", "python3"))
        # Under bash whatever shell the environment execs with: the script
        # relies on pipefail and `case` patterns, as the upstream one does.
        await self.exec_as_agent(
            environment,
            command=f"bash -c {shlex.quote(antigravity_cli_install_command())}"
        )

    @staticmethod
    def _patched_validate_reasoning_effort(
        reasoning_effort: str | None,
        model_name: str | None,
    ) -> None:
        # Gemini 4 (e.g. gemini-4-neon) supports low, medium, and high reasoning
        # efforts, whereas Harbor 0.23.0 restricts medium to flash models.
        if (reasoning_effort == "medium" and model_name is not None
                and ("gemini-4" in model_name or "argon" in model_name)):
            return
        _orig_validate_reasoning_effort(reasoning_effort, model_name)

    AntigravityCli.install = _pinned_antigravity_install
    AntigravityCli._validate_reasoning_effort = (
        _patched_validate_reasoning_effort)
    AntigravityCli._eval_cli_pin_patched = True

# ------------------------------------------------------------------------------
# Codex Project-Scope Config Bridge Adapter
# ------------------------------------------------------------------------------
# Harbor runs `codex exec --skip-git-repo-check` with CODEX_HOME=/tmp/codex-home
# in a non-git /workspace. Because /workspace is not a trusted git repository,
# Codex ignores /workspace/.codex/{agents,hooks.json,config.toml} unless carried
# into $CODEX_HOME (leaving multi-agent delegation and hooks disabled).
# Subclasses such as UserScopeCodex / UserScopeCodexHome manage their own
# $CODEX_HOME bridge, and baseline arms have no /workspace/.codex directory.
try:
    from harbor.agents.installed.codex import Codex as _HarborCodex
except ImportError:
    _HarborCodex = None

_CODEX_PROJECT_BRIDGE = (
    'if [ -d /workspace/.codex ]; then '
    '{ [ ! -d /workspace/.codex/agents ]'
    ' || cp -R /workspace/.codex/agents "$CODEX_HOME/"; }'
    ' && { [ ! -f /workspace/.codex/hooks.json ]'
    ' || cp /workspace/.codex/hooks.json "$CODEX_HOME/hooks.json"; }'
    ' && { [ ! -f /workspace/.codex/config.toml ]'
    ' || { printf "\\n" >> "$CODEX_HOME/config.toml"'
    ' && cat /workspace/.codex/config.toml >> "$CODEX_HOME/config.toml"; }; }; '
    'fi')

if _HarborCodex is not None and not getattr(
        _HarborCodex, "_eval_project_bridge_patched", False):
    _orig_codex_register_skills = _HarborCodex._build_register_skills_command

    @functools.wraps(_orig_codex_register_skills)
    def _bridged_codex_register_skills(self) -> str | None:
        base = _orig_codex_register_skills(self)
        if type(self) is not _HarborCodex:
            return base
        return (f"{_CODEX_PROJECT_BRIDGE} && {base}"
                if base else _CODEX_PROJECT_BRIDGE)

    _HarborCodex._build_register_skills_command = _bridged_codex_register_skills
    _HarborCodex._eval_project_bridge_patched = True


def _is_codex_subagent_rollout(jsonl_path: Path) -> bool:
    """Whether a Codex rollout JSONL belongs to a spawned subagent."""
    try:
        with jsonl_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                event = json.loads(stripped)
                if event.get("type") == "session_meta":
                    payload = event.get("payload") or {}
                    if payload.get("parent_thread_id"):
                        return True
                    source = payload.get("source")
                    return isinstance(source, dict) and "subagent" in source
    except Exception:
        pass
    return False


if _HarborCodex is not None and not getattr(
        _HarborCodex, "_eval_root_rollout_patched", False):
    _orig_codex_convert_events = _HarborCodex._convert_events_to_trajectory

    @functools.wraps(_orig_codex_convert_events)
    def _root_codex_convert_events(self, session_dir: Path):
        # Harbor picks max(session_dir.glob("*.jsonl")), which selects a
        # spawned subagent's rollout instead of the root `exec` session when
        # Codex delegates via spawn_agent, dropping root tool calls from
        # trajectory.json.
        candidates = sorted(session_dir.glob("*.jsonl"))
        roots = [p for p in candidates if not _is_codex_subagent_rollout(p)]
        if not roots:
            sessions_root = getattr(self, "logs_dir", None)
            if sessions_root is not None:
                all_files = sorted(
                    (Path(sessions_root) / "sessions").rglob("*.jsonl"))
                roots = [
                    p for p in all_files if not _is_codex_subagent_rollout(p)
                ]
        if roots and (not candidates or max(roots) != max(candidates)):
            chosen = max(roots)
            with tempfile.TemporaryDirectory(
                    prefix="codex-root-session-") as tmp:
                scoped = Path(tmp) / session_dir.name
                scoped.mkdir(parents=True, exist_ok=True)
                shutil.copy2(chosen, scoped / chosen.name)
                return _orig_codex_convert_events(self, scoped)
        return _orig_codex_convert_events(self, session_dir)

    _HarborCodex._convert_events_to_trajectory = _root_codex_convert_events
    _HarborCodex._eval_root_rollout_patched = True


# ------------------------------------------------------------------------------
# Trial Pre-Upload Scrubbing Adapter
# ------------------------------------------------------------------------------
# Harbor's Trial.run() calls `await self._finalize()` (which emits
# `TrialEvent.END` and triggers `HarborHubUploadPlugin._streaming_upload_cb`)
# before calling `self._scrub_jobs_dir()`. Running `_scrub_jobs_dir()` right
# before `TrialEvent.END` is emitted ensures sensitive env values are scrubbed
# from `trial_dir` before per-trial streaming upload archives the trial.
#
# - If Harbor renames `Trial._emit` or `Trial._scrub_jobs_dir`, `sitecustomize`
#   raises `RuntimeError` at Harbor startup rather than silently running
#   unpatched.
# - If `_scrub_jobs_dir()` throws on `TrialEvent.END`, it logs a warning and
#   returns without emitting `TrialEvent.END`, skipping the streaming upload
#   hook for that trial.
def _patch_trial_pre_emit_scrub(trial_cls: object,
                                trial_event_cls: object) -> None:
    if (trial_cls is None or trial_event_cls is None
            or getattr(trial_cls, "_eval_pre_emit_scrub_patched", False)):
        return
    import logging as _logging

    if not callable(getattr(trial_cls, "_emit", None)) or not callable(
            getattr(trial_cls, "_scrub_jobs_dir", None)):
        msg = ("[Trial-Scrub-Adapter] Harbor Trial is missing _emit or"
               " _scrub_jobs_dir; refusing to run without pre-upload secret"
               " scrubbing.")
        _logging.getLogger(__name__).warning(msg)
        raise RuntimeError(msg)

    orig_trial_emit = trial_cls._emit

    @functools.wraps(orig_trial_emit)
    async def _scrubbing_trial_emit(self, event: TrialEvent) -> None:
        if event == trial_event_cls.END:
            logger = getattr(self, "logger",
                             None) or _logging.getLogger(__name__)
            scrub_fn = getattr(self, "_scrub_jobs_dir", None)
            if not callable(scrub_fn):
                logger.warning(
                    "[Trial-Scrub-Adapter] Harbor Trial._scrub_jobs_dir not"
                    " found; skipping TrialEvent.END to prevent unscrubbed"
                    " trial upload.")
                return
            try:
                scrub_fn()
            except Exception as e:
                logger.warning(
                    f"[Trial-Scrub-Adapter] Pre-upload scrub failed; skipping"
                    f" TrialEvent.END to prevent unscrubbed trial upload: {e}")
                return
        await orig_trial_emit(self, event)

    trial_cls._emit = _scrubbing_trial_emit
    trial_cls._eval_pre_emit_scrub_patched = True


_patch_trial_pre_emit_scrub(_HarborTrial, TrialEvent)


# ------------------------------------------------------------------------------
# Trial & Job Verifier Provenance Adapter (Streaming Hub Upload)
# ------------------------------------------------------------------------------
# When Harbor streams per-trial archives on `TrialEvent.END` and packs the
# final job tarball in `HarborHubUploadPlugin.on_job_end`, `eval/run.py` has
# not regained control yet. Stamping provenance in-process right before
# `_scrub_jobs_dir()` / `TrialEvent.END` and before `on_job_end()` ensures
# streamed Hub archives include full `verifier_*` metadata and `scoring_inputs`.
def _verifier_provenance_env(
) -> tuple[str, str, str | None, list[Path] | None] | None:
    family = os.environ.get("EVAL_VERIFIER_FAMILY", "").strip()
    version = os.environ.get("EVAL_VERIFIER_VERSION", "").strip()
    if not family or not version:
        return None
    commit = os.environ.get("EVAL_VERIFIER_COMMIT", "").strip() or None
    raw_roots = os.environ.get("EVAL_TASK_SEARCH_ROOTS", "").strip()
    roots = [Path(p) for p in raw_roots.split(os.pathsep) if p.strip()]
    return family, version, commit, (roots or None)


def _import_job_naming():
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.append(repo_root)
    from eval import job_naming
    return job_naming


def _patch_trial_verifier_provenance(
    trial_cls: object,
    trial_event_cls: object,
) -> None:
    if (trial_cls is None or trial_event_cls is None
            or getattr(trial_cls, "_eval_verifier_provenance_patched", False)
            or not callable(getattr(trial_cls, "_emit", None))):
        return
    import logging as _logging

    orig_trial_emit = trial_cls._emit

    @functools.wraps(orig_trial_emit)
    async def _provenance_trial_emit(self, event: object) -> None:
        if event == trial_event_cls.END:
            prov = _verifier_provenance_env()
            if prov is not None:
                family, version, commit, search_roots = prov
                trial_cfg = getattr(self, "config", None)
                trial_paths = getattr(self, "paths", None)
                trial_dir = getattr(trial_paths, "trial_dir", None)
                job_dir_hint = getattr(trial_cfg, "trials_dir", None)
                if trial_dir is None and trial_cfg is not None:
                    t_name = getattr(trial_cfg, "trial_name", None)
                    if job_dir_hint is not None and t_name:
                        trial_dir = Path(job_dir_hint) / str(t_name)
                if trial_dir is not None:
                    task_obj = getattr(self, "task", None)
                    task_paths = getattr(task_obj, "paths", None)
                    tests_dir = getattr(task_paths, "tests_dir", None)
                    logger = getattr(self, "logger",
                                     None) or _logging.getLogger(__name__)
                    try:
                        jn = _import_job_naming()
                        jn.stamp_trial_verifier_provenance(
                            Path(trial_dir),
                            verifier_family=family,
                            verifier_version=version,
                            verifier_commit=commit,
                            job_dir=(Path(job_dir_hint)
                                     if job_dir_hint is not None else None),
                            tests_dir=(Path(tests_dir) if tests_dir is not None
                                       and Path(tests_dir).is_dir() else None),
                            task_search_roots=search_roots,
                        )
                    except Exception as exc:
                        logger.warning(
                            "[Trial-Provenance-Adapter] Failed to stamp trial"
                            f" verifier provenance: {exc}")
        await orig_trial_emit(self, event)

    trial_cls._emit = _provenance_trial_emit
    trial_cls._eval_verifier_provenance_patched = True


def _patch_hub_upload_plugin_provenance(plugin_cls: object) -> None:
    if (plugin_cls is None
            or getattr(plugin_cls, "_eval_verifier_provenance_patched", False)
            or not callable(getattr(plugin_cls, "on_job_end", None))):
        return
    import logging as _logging

    orig_on_job_end = plugin_cls.on_job_end

    @functools.wraps(orig_on_job_end)
    async def _provenance_on_job_end(self, job_result: object) -> None:
        prov = _verifier_provenance_env()
        job_dir = getattr(self, "_job_dir", None)
        if prov is not None and job_dir is not None:
            family, version, commit, search_roots = prov
            try:
                jn = _import_job_naming()
                jn.stamp_job_verifier_provenance(
                    Path(job_dir),
                    verifier_family=family,
                    verifier_version=version,
                    verifier_commit=commit,
                    task_search_roots=search_roots,
                )
            except Exception as exc:
                _logging.getLogger(__name__).warning(
                    "[Job-Provenance-Adapter] Failed to stamp job verifier"
                    f" provenance before Hub upload: {exc}")
        await orig_on_job_end(self, job_result)

    plugin_cls.on_job_end = _provenance_on_job_end
    plugin_cls._eval_verifier_provenance_patched = True


_patch_trial_verifier_provenance(_HarborTrial, TrialEvent)
_patch_hub_upload_plugin_provenance(_HarborHubUploadPlugin)

# ------------------------------------------------------------------------------
# Trial KB Blackout Manifest Adapter (Streaming Hub Upload)
# ------------------------------------------------------------------------------
# A trial run on a blacked-out knowledge base records what was held out in
# artifacts/kb_blackout_manifest.json. `harbor run --upload` archives each trial
# on `TrialEvent.END`, and a later `harbor upload` skips trials already
# uploaded, so eval/run.py's copy after the job never reaches the Hub. The
# manifest is copied here, on the host, once the trial's container is gone;
# the agent never sees it. eval/run.py sets the variable per job.
KB_BLACKOUT_MANIFEST_ENV = "EVAL_KB_BLACKOUT_MANIFEST"
# eval/staging.py's KB_BLACKOUT_MANIFEST.
KB_BLACKOUT_MANIFEST_NAME = "kb_blackout_manifest.json"


def _patch_trial_kb_blackout_manifest(
    trial_cls: object,
    trial_event_cls: object,
) -> None:
    if (trial_cls is None or trial_event_cls is None
            or getattr(trial_cls, "_eval_kb_blackout_patched", False)
            or not callable(getattr(trial_cls, "_emit", None))):
        return
    import logging as _logging
    import shutil as _shutil

    orig_trial_emit = trial_cls._emit

    @functools.wraps(orig_trial_emit)
    async def _kb_blackout_trial_emit(self, event: object) -> None:
        manifest = os.environ.get(KB_BLACKOUT_MANIFEST_ENV, "").strip()
        if event == trial_event_cls.END and manifest:
            trial_dir = getattr(getattr(self, "paths", None), "trial_dir",
                                None)
            trial_cfg = getattr(self, "config", None)
            if trial_dir is None and trial_cfg is not None:
                trials_dir = getattr(trial_cfg, "trials_dir", None)
                t_name = getattr(trial_cfg, "trial_name", None)
                if trials_dir is not None and t_name:
                    trial_dir = Path(trials_dir) / str(t_name)
            if trial_dir is not None:
                try:
                    artifacts = Path(trial_dir) / "artifacts"
                    artifacts.mkdir(parents=True, exist_ok=True)
                    _shutil.copy2(manifest,
                                  artifacts / KB_BLACKOUT_MANIFEST_NAME)
                except Exception as exc:
                    (getattr(self, "logger", None)
                     or _logging.getLogger(__name__)).warning(
                         "[KB-Blackout-Adapter] Failed to copy the kb_blackout"
                         f" manifest into the trial: {exc}")
        await orig_trial_emit(self, event)

    trial_cls._emit = _kb_blackout_trial_emit
    trial_cls._eval_kb_blackout_patched = True


_patch_trial_kb_blackout_manifest(_HarborTrial, TrialEvent)


# ------------------------------------------------------------------------------
# Trial Non-Root Agent User Adapter
# ------------------------------------------------------------------------------
# Runs the agent phase (`agent.setup()` and `agent.run()`) as the non-root
# `agent` user (`uid=1000`, `/root`) when `task.config.agent.user` is not
# explicitly set, while leaving `task.config.verifier.user` as `None` (root) so
# `/tests/test.sh` and `rewardkit` can write `/logs/verifier`.
def _patch_trial_agent_user(trial_cls: object) -> None:
    if trial_cls is None or getattr(trial_cls, "_eval_agent_user_patched",
                                    False):
        return
    orig_prepare = getattr(trial_cls, "_prepare", None)
    if not callable(orig_prepare):
        return

    @functools.wraps(orig_prepare)
    async def _agent_user_prepare(self) -> None:
        task_cfg = getattr(getattr(self, "task", None), "config", None)
        agent_cfg = getattr(task_cfg, "agent", None)
        if agent_cfg is not None and getattr(agent_cfg, "user", None) is None:
            agent_cfg.user = os.environ.get("EVAL_AGENT_USER", "agent")
        task_env = getattr(getattr(task_cfg, "environment", None), "env",
                           None) or {}
        task_persona = task_env.get("TASK_AGENT_PERSONA")
        agent_obj = getattr(self, "agent", None)
        extra_env = getattr(agent_obj, "extra_env", None)
        if (task_persona and isinstance(extra_env, dict)
                and "AGENT_PERSONA" in extra_env):
            extra_env["TASK_AGENT_PERSONA"] = str(task_persona)
        await orig_prepare(self)

    trial_cls._prepare = _agent_user_prepare
    trial_cls._eval_agent_user_patched = True


_patch_trial_agent_user(_HarborTrial)

# Trial Agent-Suite Artifact Staging Adapter
# The TPU agent suite writes run outputs under
# `/root/.tpu-agent-suite/runs/<run_id>/artifacts/` (`check_completed_has_artifact`
# and `rooted` require specialists to keep outputs inside their run root), and
# the top-level `tpu-agent` router has `tools: [read, ask]` so it cannot shell
# out to copy them into Harbor's `/logs/artifacts/`.
#
# Intercepting `Trial._collect_artifacts_phased` stages each run's `artifacts/`
# directory (plus compute `job.json` records from `runs/jobs/` and
# `campaigns/sealed_jobs/` into `jobs/<job_id>/job.json`, sealed winning on
# collision) into `agent_env_paths.artifacts_dir` (`/logs/artifacts`) inside the
# agent container right after the agent completes (skipping `xprof_spill_*`
# entries and replacing oversized raw profiler traces with lightweight
# `.omitted.json` sidecars: 512 MiB cap for rank-0/unranked `.xplane.pb`, 64 MiB
# for other ranks and raw trace formats) and excludes `*/artifacts` from the
# `/root/.tpu-agent-suite/runs` artifact entry once staging succeeds (avoiding
# an unpruned duplicate mirror) before Harbor:
#   1. collects task-declared artifacts,
#   2. downloads `/logs/artifacts` to `<trial_dir>/artifacts/logs/artifacts/`,
#   3. uploads `/logs/artifacts` into a separate verifier container (if used),
#   4. runs the verifier (`test.sh`, `check.py`, `judge.toml`).
SUITE_RUNS_DIR = "/root/.tpu-agent-suite/runs"
SUITE_RUNS_ARTIFACTS_EXCLUDE = "*/artifacts"
DEFAULT_ENV_ARTIFACTS_DIR = "/logs/artifacts"
MAX_STAGED_TRACE_BYTES = 64 * 1024 * 1024
# Rank-0 (or unranked) `.xplane.pb` captures are the ones a reviewer opens in
# XProf, and a phased capture on one host is 50-150 MB, so the 64 MiB cap
# dropped exactly the traces worth keeping. They get their own, larger cap;
# other ranks and the other raw trace formats keep MAX_STAGED_TRACE_BYTES.
MAX_STAGED_RANK0_XPLANE_BYTES = 512 * 1024 * 1024
# Staging now copies those rank-0 traces too (several GB over a long
# campaign). A timeout leaves whatever was not yet copied out of the trial,
# with only a warning, so allow well over the expected copy time.
STAGE_ARTIFACTS_TIMEOUT_SEC = 600

_STAGE_SUITE_ARTIFACTS_PY = """
import fnmatch, json, os, shutil, stat, sys
from pathlib import Path

runs_dir = Path(sys.argv[1])
target_dir = Path(sys.argv[2])
max_bytes = int(sys.argv[3])
max_rank0_xplane_bytes = int(sys.argv[4])
trace_globs = (
    "*.xplane.pb",
    "*.op_stats*.pb",
    "*.pt.trace.json*",
    "*events.out.tfevents*",
)

def trace_cap(path: Path):
    # None for a file that is not a raw trace. Profilers name per-device
    # captures rank<N>_<host>.xplane.pb; rank 0, or a capture with no rank,
    # is the one XProf opens, so it gets the larger cap.
    name = path.name
    if name.endswith(".omitted.json"):
        return None
    if not any(fnmatch.fnmatch(name, pat) for pat in trace_globs):
        return None
    if name.endswith(".xplane.pb") and (name.startswith("rank0_")
                                        or not name.startswith("rank")):
        return max_rank0_xplane_bytes
    return max_bytes

def is_oversized_trace(path: Path, size: int) -> bool:
    cap = trace_cap(path)
    return cap is not None and size > cap

def write_omitted(dst: Path, size: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    meta = dst.with_name(dst.name + ".omitted.json")
    meta.write_text(
        json.dumps({
            "omitted_file": dst.name,
            "size_bytes": size,
            "max_staged_trace_bytes": trace_cap(dst),
        }) + "\\n",
        encoding="utf-8",
    )

def is_real_dir(path: Path) -> bool:
    try:
        return stat.S_ISDIR(path.lstat().st_mode)
    except OSError:
        return False

def remove_existing(path: Path) -> None:
    try:
        st = path.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISDIR(st.st_mode):
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)

def ensure_real_dir(path: Path) -> None:
    if not is_real_dir(path):
        path.unlink(missing_ok=True)
        path.mkdir(parents=True, exist_ok=True)

def copy_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    remove_existing(dst)
    os.symlink(os.readlink(src), dst)

if runs_dir.is_dir():
    for run_entry in sorted(runs_dir.iterdir()):
        art_dir = run_entry / "artifacts"
        if not art_dir.is_dir():
            continue
        for root, dirs, files in os.walk(art_dir):
            rel_root = Path(root).relative_to(art_dir)
            dst_root = target_dir / rel_root
            kept_dirs = []
            for d in dirs:
                if d.startswith("xprof_spill_"):
                    continue
                src_d = Path(root) / d
                if src_d.is_symlink():
                    try:
                        copy_symlink(src_d, dst_root / d)
                    except OSError:
                        pass
                    continue
                kept_dirs.append(d)
            dirs[:] = kept_dirs
            for fname in files:
                if fname.startswith("xprof_spill_"):
                    continue
                src_file = Path(root) / fname
                dst_file = dst_root / fname
                try:
                    if src_file.is_symlink():
                        copy_symlink(src_file, dst_file)
                        continue
                    st = src_file.stat()
                    if not stat.S_ISREG(st.st_mode):
                        continue
                    if is_oversized_trace(src_file, st.st_size):
                        write_omitted(dst_file, st.st_size)
                        continue
                    dst_root.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_file, dst_file)
                except OSError:
                    continue

# Stage only `job.json` (never logs or raw traces) into `<target>/jobs/<id>/`
# so every task captures job records under a clean path prefix.
# Sealed campaign records are copied second so they overwrite any same-id copy.
max_job_json_bytes = 1024 * 1024
no_follow = getattr(os, "O_NOFOLLOW", 0)
non_block = getattr(os, "O_NONBLOCK", 0)
read_flags = os.O_RDONLY | no_follow | non_block
write_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | no_follow

def stage_job_json(src_file: Path, dst_dir: Path) -> None:
    try:
        with open(src_file, "rb",
                  opener=lambda p, _: os.open(p, read_flags)) as sf:
            st = os.fstat(sf.fileno())
            if (not stat.S_ISREG(st.st_mode)
                    or st.st_size > max_job_json_bytes):
                return
            data = sf.read(max_job_json_bytes + 1)
        if len(data) > max_job_json_bytes:
            return
        ensure_real_dir(dst_dir.parent)
        ensure_real_dir(dst_dir)
        dst_file = dst_dir / "job.json"
        remove_existing(dst_file)
        with open(dst_file, "wb",
                  opener=lambda p, _: os.open(p, write_flags, 0o644)) as df:
            df.write(data)
    except OSError:
        return

if not target_dir.is_symlink() and is_real_dir(runs_dir.parent):
    jobs_dst = target_dir / "jobs"
    for jobs_root in (
        runs_dir / "jobs",
        runs_dir.parent / "campaigns" / "sealed_jobs",
    ):
        if not (is_real_dir(jobs_root.parent) and is_real_dir(jobs_root)):
            continue
        try:
            entries = sorted(jobs_root.iterdir())
        except OSError:
            continue
        for job_entry in entries:
            name = job_entry.name
            if name.startswith(".") or not is_real_dir(job_entry):
                continue
            stage_job_json(job_entry / "job.json", jobs_dst / name)

if target_dir.is_dir():
    for root, dirs, files in os.walk(target_dir):
        for d in list(dirs):
            if d.startswith("xprof_spill_"):
                shutil.rmtree(Path(root) / d, ignore_errors=True)
                dirs.remove(d)
        for fname in files:
            fpath = Path(root) / fname
            try:
                if fpath.is_symlink():
                    continue
                if fname.startswith("xprof_spill_"):
                    fpath.unlink(missing_ok=True)
                    continue
                st = fpath.stat()
                if not stat.S_ISREG(st.st_mode):
                    continue
                if is_oversized_trace(fpath, st.st_size):
                    write_omitted(fpath, st.st_size)
                    fpath.unlink(missing_ok=True)
            except OSError:
                continue
""".strip()


def _with_runs_artifacts_excluded(
    entries: list[object] | tuple[object, ...],
    runs_dir: str = SUITE_RUNS_DIR,
) -> list[object]:
    """Ensure Harbor artifact entries for `runs_dir` exclude `*/artifacts`.

    Run artifacts are already staged into `/logs/artifacts/` with spill/size
    pruning; collecting `/root/.tpu-agent-suite/runs` without excluding
    `*/artifacts` duplicates the entire unpruned artifact tree.
    """
    target_src = runs_dir.rstrip("/") or "/"
    updated: list[object] = []
    for entry in entries:
        if isinstance(entry, str):
            if ((entry.rstrip("/") or "/") == target_src
                    and _HarborArtifactConfig is not None):
                updated.append(
                    _HarborArtifactConfig(
                        source=entry,
                        exclude=[SUITE_RUNS_ARTIFACTS_EXCLUDE],
                    ))
            else:
                updated.append(entry)
            continue
        src = getattr(entry, "source", None)
        service = getattr(entry, "service", None)
        if (isinstance(src, str) and (src.rstrip("/") or "/") == target_src
                and service in (None, "main")):
            existing = list(getattr(entry, "exclude", None) or ())
            if (SUITE_RUNS_ARTIFACTS_EXCLUDE not in existing
                    and callable(getattr(entry, "model_copy", None))):
                entry = entry.model_copy(update={
                    "exclude": [*existing, SUITE_RUNS_ARTIFACTS_EXCLUDE]
                })
        updated.append(entry)
    return updated


def _stage_suite_artifacts_command(
        runs_dir: str = SUITE_RUNS_DIR,
        target_dir: str = DEFAULT_ENV_ARTIFACTS_DIR,
        max_trace_bytes: int = MAX_STAGED_TRACE_BYTES,
        max_rank0_xplane_bytes: int = MAX_STAGED_RANK0_XPLANE_BYTES) -> str:
    return ("python3 -c " + shlex.quote(_STAGE_SUITE_ARTIFACTS_PY) + " " +
            shlex.quote(runs_dir) + " " + shlex.quote(target_dir) + " " +
            shlex.quote(str(int(max_trace_bytes))) + " " +
            shlex.quote(str(int(max_rank0_xplane_bytes))))


def _patch_trial_stage_suite_artifacts(trial_cls: object) -> None:
    if trial_cls is None or getattr(
            trial_cls, "_eval_stage_suite_artifacts_patched", False):
        return
    import logging as _logging

    if not callable(getattr(trial_cls, "_collect_artifacts_phased", None)):
        msg = ("[Trial-Artifacts-Adapter] Harbor Trial is missing"
               " _collect_artifacts_phased; refusing to run without"
               " agent-suite artifact staging.")
        _logging.getLogger(__name__).warning(msg)
        raise RuntimeError(msg)

    orig_collect = trial_cls._collect_artifacts_phased

    @functools.wraps(orig_collect)
    async def _staging_collect_artifacts_phased(self, *, artifacts_dir: Path,
                                                **kwargs) -> None:
        env = getattr(self, "agent_environment", None)
        staged_ok = False
        if env is not None and callable(getattr(env, "exec", None)):
            logger = getattr(self, "logger",
                             None) or _logging.getLogger(__name__)
            env_paths = getattr(self, "agent_env_paths", None)
            env_artifacts = getattr(env_paths, "artifacts_dir", None)
            target_dir = (env_artifacts.as_posix() if hasattr(
                env_artifacts, "as_posix") else str(
                    env_artifacts or DEFAULT_ENV_ARTIFACTS_DIR))
            try:
                result = await env.exec(
                    _stage_suite_artifacts_command(
                        SUITE_RUNS_DIR, target_dir, MAX_STAGED_TRACE_BYTES,
                        MAX_STAGED_RANK0_XPLANE_BYTES),
                    user="root",
                    timeout_sec=STAGE_ARTIFACTS_TIMEOUT_SEC,
                )
                if getattr(result, "return_code", None) != 0:
                    detail = (getattr(result, "stderr", None)
                              or getattr(result, "stdout", None)
                              or "").strip()[-500:]
                    logger.warning(
                        f"[Trial-Artifacts-Adapter] Staging suite artifacts"
                        f" into {target_dir} exited"
                        f" {getattr(result, 'return_code', None)}: {detail}")
                else:
                    staged_ok = True
            except Exception as e:
                logger.warning(
                    f"[Trial-Artifacts-Adapter] Failed to stage suite"
                    f" artifacts into {target_dir}: {e}")
        handler = getattr(self, "_artifact_handler", None)
        orig_handler_artifacts = None
        restored_handler = False
        if staged_ok:
            handler_artifacts = getattr(handler, "artifacts", None)
            if isinstance(handler_artifacts, (list, tuple)):
                orig_handler_artifacts = handler_artifacts
                handler.artifacts = _with_runs_artifacts_excluded(
                    handler_artifacts, SUITE_RUNS_DIR)
                restored_handler = True
            step_artifacts = kwargs.get("step_artifacts")
            if isinstance(step_artifacts, (list, tuple)):
                kwargs = {
                    **kwargs,
                    "step_artifacts":
                    _with_runs_artifacts_excluded(step_artifacts,
                                                  SUITE_RUNS_DIR),
                }
        try:
            await orig_collect(self, artifacts_dir=artifacts_dir, **kwargs)
        finally:
            if restored_handler:
                handler.artifacts = orig_handler_artifacts

    trial_cls._collect_artifacts_phased = _staging_collect_artifacts_phased
    trial_cls._eval_stage_suite_artifacts_patched = True


_patch_trial_stage_suite_artifacts(_HarborTrial)

# ------------------------------------------------------------------------------
# Trial Fallback Trajectory Adapter (RC5 / RC6)
# ------------------------------------------------------------------------------
# 1. When an agent CLI crashes early (auth/model/quota/startup failure) before
#    writing its native session transcript (`antigravity-cli.trajectory.jsonl`
#    or `sessions/projects/<slug>/<sid>.jsonl`), Harbor's
#    `populate_context_post_run` returns without writing
#    `agent/trajectory.json` even though stream/stderr logs exist in
#    `agent_dir`.
# 2. When `Trial._prepare()` fails before `_run_agent_phase()`
#    (`EnvironmentStartTimeoutError`, `AgentSetupTimeoutError`, Cloud Build or
#    image pull `RuntimeError`), `self.result.agent_result` remains `None` and
#    `Trial._populate_agent_context` returns immediately without producing
#    `agent/trajectory.json`.
#
# This adapter:
# - Initializes `target.agent_result = AgentContext()` in `_sync_agent_output`
#   if `None` so `_recover_outputs()` does not skip `_populate_agent_context`.
# - Stages fallback native transcripts from `antigravity-stream.jsonl` /
#   `antigravity-cli.err` or `claude-code.txt` before
#   `populate_context_post_run` executes so Harbor's native ATIF converters run
#   whenever stream logs are present.
# - Synthesizes a valid ATIF v1.7 diagnostic `trajectory.json` when no
#   `trajectory.json` exists after `populate_context_post_run` (including
#   pre-agent environment/setup failures).
_FALLBACK_TAIL_CHARS = 4000


def _iso_utc_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _trial_instruction(trial: object) -> str:
    task = getattr(trial, "task", None)
    instruction = getattr(task, "instruction", None)
    if isinstance(instruction, str) and instruction.strip():
        return instruction
    return "[Trial task instruction unavailable]"


def _agy_file_has_valid_transcript(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    if path.suffix == ".json":
        try:
            obj = json.loads(text)
            if (isinstance(obj, dict) and isinstance(obj.get("messages"), list)
                    and obj["messages"]):
                return True
        except Exception:
            pass
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if (isinstance(rec, dict) and isinstance(rec.get("step_index"), int)
                and not isinstance(rec.get("step_index"), bool)
                and str(rec.get("type")
                        or "").upper() in ("USER_INPUT", "PLANNER_RESPONSE")):
            return True
    return False


def _stage_agy_fallback_transcript(trial: object, logs_dir: Path) -> None:
    for candidate in ("antigravity-cli.trajectory.jsonl",
                      "antigravity-cli.trajectory.json"):
        if _agy_file_has_valid_transcript(logs_dir / candidate):
            return

    existing_jsonl = logs_dir / "antigravity-cli.trajectory.jsonl"
    stream_path = logs_dir / "antigravity-stream.jsonl"
    err_path = logs_dir / "antigravity-cli.err"
    sup_path = logs_dir / "session_supervisor.log"
    if not any(p.is_file() and p.stat().st_size > 0
               for p in (stream_path, err_path, sup_path, existing_jsonl)):
        return

    now_ts = _iso_utc_now()
    records: list[dict[str, object]] = [{
        "step_index": 0,
        "type": "USER_INPUT",
        "source": "USER_EXPLICIT",
        "status": "DONE",
        "created_at": now_ts,
        "content": _trial_instruction(trial),
    }]

    stream_errors: list[str] = []
    if existing_jsonl.is_file() and existing_jsonl.stat().st_size > 0:
        for raw_line in existing_jsonl.read_text(
                encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if isinstance(rec, dict) and str(rec.get("type")
                                             or "").upper() == "SYSTEM_ERROR":
                err_val = rec.get("error") or rec.get("content")
                if isinstance(err_val, str) and err_val.strip():
                    stream_errors.append(err_val.strip())

    if stream_path.is_file():
        for raw_line in stream_path.read_text(encoding="utf-8",
                                              errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if not isinstance(ev, dict):
                continue
            ev_type = ev.get("event")
            if ev_type == "step_update" and isinstance(ev.get("step_update"),
                                                       dict):
                su = ev["step_update"]
                step_type = str(su.get("step_type") or "").lower()
                text_delta = su.get("text_delta")
                tool_name = su.get("tool_name")
                if step_type == "agent_response" or tool_name:
                    tool_calls = None
                    if tool_name:
                        tool_info = su.get("tool_info")
                        args = tool_info if isinstance(tool_info, dict) else {}
                        tool_calls = [{"name": str(tool_name), "args": args}]
                    records.append({
                        "step_index": len(records),
                        "type": "PLANNER_RESPONSE",
                        "source": "MODEL",
                        "status": str(su.get("state") or "DONE"),
                        "created_at": now_ts,
                        "content": str(text_delta or ""),
                        "tool_calls": tool_calls,
                    })
            elif ev_type == "result" and isinstance(ev.get("result"), dict):
                res = ev["result"]
                for key in ("error", "response"):
                    val = res.get(key)
                    if isinstance(val, str) and val.strip():
                        stream_errors.append(val.strip())

    err_parts = list(stream_errors)
    for p in (err_path, sup_path):
        if p.is_file() and p.stat().st_size > 0:
            txt = p.read_text(encoding="utf-8", errors="replace").strip()
            if txt:
                err_parts.append(txt[-_FALLBACK_TAIL_CHARS:])

    if err_parts or len(records) == 1:
        err_msg = "\n".join(err_parts)[-_FALLBACK_TAIL_CHARS:] or (
            "Antigravity CLI exited before writing a native transcript.")
        records.append({
            "step_index": len(records),
            "type": "SYSTEM_ERROR",
            "source": "SYSTEM",
            "status": "ERROR",
            "created_at": now_ts,
            "content": f"[Early CLI Crash / Error Output]\n{err_msg}",
            "error": err_msg,
        })

    existing_jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n",
                              encoding="utf-8")


def _claude_file_has_message_step(jsonl_path: Path) -> bool:
    if not jsonl_path.is_file() or jsonl_path.stat().st_size == 0:
        return False
    try:
        for raw_line in jsonl_path.read_text(encoding="utf-8",
                                             errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if (isinstance(ev, dict)
                    and ev.get("type") in ("user", "assistant")
                    and isinstance(ev.get("message"), dict)):
                return True
    except OSError:
        return False
    return False


def _claude_file_has_user_step(jsonl_path: Path) -> bool:
    if not jsonl_path.is_file() or jsonl_path.stat().st_size == 0:
        return False
    try:
        for raw_line in jsonl_path.read_text(encoding="utf-8",
                                             errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if not (isinstance(ev, dict) and ev.get("type") == "user"
                    and isinstance(ev.get("message"), dict)):
                continue
            content = ev["message"].get("content")
            if isinstance(content, str) and content.strip():
                return True
            if isinstance(content, list) and any(not (
                    isinstance(b, dict) and b.get("type") == "tool_result")
                                                 for b in content):
                return True
    except OSError:
        return False
    return False


def _ensure_claude_user_step(trial: object, jsonl_path: Path) -> None:
    if _claude_file_has_user_step(jsonl_path):
        return
    try:
        raw_lines = [
            ln for ln in jsonl_path.read_text(encoding="utf-8",
                                              errors="replace").splitlines()
            if ln.strip()
        ]
    except OSError:
        return

    parsed_events: list[dict[str, object]] = []
    for ln in raw_lines:
        try:
            ev = json.loads(ln)
            if isinstance(ev, dict):
                parsed_events.append(ev)
        except Exception:
            continue

    min_ts = min(
        (str(ev.get("timestamp") or "")
         for ev in parsed_events if isinstance(ev.get("message"), dict)),
        default="",
    )
    user_ev: dict[str, object] = {
        "type": "user",
        "sessionId": jsonl_path.stem,
        "message": {
            "role": "user",
            "content": _trial_instruction(trial),
        },
    }
    if min_ts:
        user_ev["timestamp"] = min_ts

    jsonl_path.write_text(
        "\n".join([json.dumps(user_ev), *raw_lines]) + "\n",
        encoding="utf-8",
    )


def _stage_claude_fallback_transcript(trial: object, logs_dir: Path) -> None:
    projects_root = logs_dir / "sessions" / "projects"
    if projects_root.is_dir():
        for jsonl_file in list(projects_root.rglob("*.jsonl")):
            try:
                if jsonl_file.is_file() and jsonl_file.stat().st_size == 0:
                    jsonl_file.unlink()
            except OSError:
                pass

    root_files = ([
        f for f in projects_root.rglob("*.jsonl")
        if "subagents" not in f.parent.parts
    ] if projects_root.is_dir() else [])
    if len(root_files) > 1 and any(
            _claude_file_has_user_step(f) for f in root_files):
        kept_roots: list[Path] = []
        for f in root_files:
            if _claude_file_has_user_step(f):
                kept_roots.append(f)
            else:
                try:
                    f.unlink()
                except OSError:
                    kept_roots.append(f)
        root_files = kept_roots
    subagent_files = ([
        f for f in projects_root.rglob("subagents/*.jsonl")
        if _claude_file_has_message_step(f)
    ] if projects_root.is_dir() else [])

    for f in root_files:
        if _claude_file_has_message_step(f):
            _ensure_claude_user_step(trial, f)
            return

    raw_txt_path = logs_dir / "claude-code.txt"
    sup_path = logs_dir / "session_supervisor.log"
    has_raw_txt = raw_txt_path.is_file() and raw_txt_path.stat().st_size > 0
    if not has_raw_txt and not subagent_files:
        return

    # Choose the single project directory Harbor's ClaudeCode._get_session_dir expects.
    proj_dir: Path | None = None
    if root_files:
        proj_dir = root_files[0].parent
    elif subagent_files:
        # `<projects_root>/<slug>/<session_id>/subagents/agent-xxx.jsonl`
        candidate = subagent_files[0].parent.parent
        proj_dir = (candidate.parent
                    if candidate.parent != projects_root else candidate)
    elif projects_root.is_dir():
        existing_dirs = sorted(d for d in projects_root.iterdir()
                               if d.is_dir())
        if len(existing_dirs) == 1:
            proj_dir = existing_dirs[0]
    if proj_dir is None:
        proj_dir = projects_root / "-workspace"
    proj_dir.mkdir(parents=True, exist_ok=True)

    target_jsonl = (root_files[0] if root_files else proj_dir /
                    "fallback-session.jsonl")
    extracted_lines: list[str] = []
    plain_errors: list[str] = []
    if has_raw_txt:
        for raw_line in raw_txt_path.read_text(encoding="utf-8",
                                               errors="replace").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                ev = json.loads(stripped)
            except Exception:
                plain_errors.append(stripped)
                continue
            if isinstance(ev, dict) and ev.get("type") is not None:
                extracted_lines.append(json.dumps(ev))
                for key in ("result", "error", "message"):
                    val = ev.get(key)
                    if isinstance(val, str) and val.strip():
                        plain_errors.append(val.strip())

    if extracted_lines and not target_jsonl.exists():
        target_jsonl.write_text("\n".join(extracted_lines) + "\n",
                                encoding="utf-8")

    if not _claude_file_has_message_step(target_jsonl):
        if sup_path.is_file() and sup_path.stat().st_size > 0:
            plain_errors.append(
                sup_path.read_text(
                    encoding="utf-8",
                    errors="replace").strip()[-_FALLBACK_TAIL_CHARS:])
        err_body = "\n".join(plain_errors)[-_FALLBACK_TAIL_CHARS:] or (
            "Claude Code exited before writing any user/assistant session steps."
        )
        now_ts = _iso_utc_now()
        user_ev = {
            "type": "user",
            "sessionId": target_jsonl.stem,
            "timestamp": now_ts,
            "message": {
                "role": "user",
                "content": _trial_instruction(trial),
            },
        }
        asst_ev = {
            "type": "assistant",
            "sessionId": target_jsonl.stem,
            "timestamp": now_ts,
            "message": {
                "role":
                "assistant",
                "content": [{
                    "type":
                    "text",
                    "text":
                    f"[Early CLI Crash / Error Output]\n{err_body}",
                }],
            },
        }
        with target_jsonl.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(user_ev) + "\n")
            handle.write(json.dumps(asst_ev) + "\n")
    else:
        _ensure_claude_user_step(trial, target_jsonl)


def _stage_native_fallback_inputs(
    trial: object,
    logs_dir: Path,
    agent_obj: object | None = None,
) -> None:
    running_agent = (agent_obj or getattr(trial, "user_agent", None)
                     or getattr(trial, "agent", None))
    agent_name = ""
    if running_agent is not None and callable(
            getattr(running_agent, "name", None)):
        try:
            agent_name = str(running_agent.name() or "")
        except Exception:
            agent_name = ""
    cls_name = type(running_agent).__name__.lower() if running_agent else ""

    if "antigravity" in agent_name or "antigravity" in cls_name or (
            logs_dir / "antigravity-stream.jsonl").exists() or (
                logs_dir / "antigravity-cli.err").exists():
        _stage_agy_fallback_transcript(trial, logs_dir)
    if "claude" in agent_name or "claude" in cls_name or (
            logs_dir / "claude-code.txt").exists() or (logs_dir / "sessions" /
                                                       "projects").exists():
        _stage_claude_fallback_transcript(trial, logs_dir)


def _trial_has_exception_source(trial: object) -> bool:
    result = getattr(trial, "result", None)
    if getattr(result, "exception_info", None) is not None:
        return True
    if sys.exc_info()[1] is not None:
        return True
    paths = getattr(trial, "paths", None)
    exc_path = getattr(paths, "exception_message_path", None)
    return (isinstance(exc_path, Path) and exc_path.is_file()
            and exc_path.stat().st_size > 0)


def _should_write_fallback_trajectory(traj_path: Path, trial: object) -> bool:
    if not traj_path.is_file() or traj_path.stat().st_size == 0:
        return True
    if not _trial_has_exception_source(trial):
        return False
    try:
        existing = json.loads(
            traj_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return False
    if not isinstance(existing, dict):
        return False
    steps = existing.get("steps")
    if not isinstance(steps, list) or not steps:
        return False
    last_step = steps[-1]
    if not isinstance(last_step, dict):
        return False
    extra = last_step.get("extra")
    return (isinstance(extra, dict)
            and extra.get("fallback_trajectory") is True
            and extra.get("exception_type") is None)


def _write_fallback_atif_trajectory(
    trial: object,
    logs_dir: Path,
    agent_obj: object | None = None,
) -> None:
    traj_path = logs_dir / "trajectory.json"
    if not _should_write_fallback_trajectory(traj_path, trial):
        return

    running_agent = (agent_obj or getattr(trial, "user_agent", None)
                     or getattr(trial, "agent", None))
    agent_name = "unknown"
    agent_version = "unknown"
    model_name = getattr(running_agent, "model_name", None)
    session_id = str(
        getattr(running_agent, "session_id", None)
        or getattr(getattr(trial, "result", None), "id", None)
        or "fallback-session")
    if running_agent is not None:
        if callable(getattr(running_agent, "name", None)):
            try:
                agent_name = str(running_agent.name() or "unknown")
            except Exception:
                pass
        if callable(getattr(running_agent, "version", None)):
            try:
                agent_version = str(running_agent.version() or "unknown")
            except Exception:
                pass

    diag_parts: list[str] = []
    result = getattr(trial, "result", None)
    exc_info = getattr(result, "exception_info", None)
    active_exc = sys.exc_info()[1] if exc_info is None else None
    exc_type_name: str | None = None
    if exc_info is not None:
        exc_type_name = getattr(exc_info, "exception_type",
                                None) or "Exception"
        exc_msg = getattr(exc_info, "exception_message", None) or ""
        diag_parts.append(f"{exc_type_name}: {exc_msg}".strip())
    elif active_exc is not None:
        exc_type_name = type(active_exc).__name__
        exc_msg = str(active_exc)
        diag_parts.append(f"{exc_type_name}: {exc_msg}".strip())

    paths = getattr(trial, "paths", None)
    exc_path = getattr(paths, "exception_message_path", None)
    if (not diag_parts and isinstance(exc_path, Path) and exc_path.is_file()
            and exc_path.stat().st_size > 0):
        diag_parts.append(
            exc_path.read_text(
                encoding="utf-8",
                errors="replace").strip()[-_FALLBACK_TAIL_CHARS:])

    candidate_logs = [
        logs_dir / "antigravity-cli.err",
        logs_dir / "antigravity-stream.jsonl",
        logs_dir / "claude-code.txt",
        logs_dir / "session_supervisor.log",
        logs_dir / "setup" / "stderr.txt",
        logs_dir / "setup" / "stdout.txt",
        *(sorted(logs_dir.glob("command-*/stderr.txt"))
          if logs_dir.is_dir() else []),
        *(sorted(logs_dir.glob("command-*/stdout.txt"))
          if logs_dir.is_dir() else []),
        logs_dir.parent / "setup" / "stderr.txt",
        logs_dir.parent / "setup" / "stdout.txt",
    ]
    for p in candidate_logs:
        if p.is_file() and p.stat().st_size > 0:
            snippet = p.read_text(encoding="utf-8", errors="replace").strip()
            if snippet:
                label = (f"{p.parent.name}/{p.name}"
                         if p.parent != logs_dir else p.name)
                diag_parts.append(
                    f"[{label}]\n{snippet[-_FALLBACK_TAIL_CHARS:]}")

    diag_message = "\n\n".join(diag_parts)[-_FALLBACK_TAIL_CHARS:] or (
        "Trial terminated before the agent produced a native trajectory.")
    now_ts = _iso_utc_now()

    payload = {
        "schema_version":
        "ATIF-v1.7",
        "session_id":
        session_id,
        "agent": {
            "name": agent_name,
            "version": agent_version,
            **({
                "model_name": model_name
            } if model_name else {}),
        },
        "steps": [
            {
                "step_id": 1,
                "timestamp": now_ts,
                "source": "user",
                "message": _trial_instruction(trial),
            },
            {
                "step_id": 2,
                "timestamp": now_ts,
                "source": "system",
                "message": f"[Fallback Diagnostic Trajectory]\n{diag_message}",
                "extra": {
                    "fallback_trajectory": True,
                    "exception_type": exc_type_name,
                },
            },
        ],
        "final_metrics": {
            "total_steps": 2,
        },
    }

    try:
        from harbor.models.trajectories import Trajectory
        validated = Trajectory.model_validate(payload)
        payload = validated.to_json_dict()
    except Exception:
        pass

    logs_dir.mkdir(parents=True, exist_ok=True)
    traj_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                         encoding="utf-8")


def _patch_trial_fallback_trajectory(trial_cls: object) -> None:
    if trial_cls is None or getattr(
            trial_cls, "_eval_fallback_trajectory_patched", False):
        return
    import logging as _logging

    orig_sync = getattr(trial_cls, "_sync_agent_output", None)
    orig_populate = getattr(trial_cls, "_populate_agent_context", None)
    if not callable(orig_sync) or not callable(orig_populate):
        return

    @functools.wraps(orig_sync)
    async def _fallback_sync_agent_output(self, target) -> None:
        if target is not None and getattr(target, "agent_result",
                                          None) is None:
            try:
                from harbor.models.agent.context import AgentContext
                target.agent_result = AgentContext()
            except Exception:
                pass
        await orig_sync(self, target)

    def _populate_role_trajectory(
        trial: object,
        agent_obj: object | None,
        logs_path: Path | None,
        populate_fn: object,
        logger: object,
    ) -> None:
        if logs_path is not None:
            traj_path = logs_path / "trajectory.json"
            if not traj_path.is_file() or traj_path.stat().st_size == 0:
                try:
                    logs_path.mkdir(parents=True, exist_ok=True)
                    _stage_native_fallback_inputs(trial,
                                                  logs_path,
                                                  agent_obj=agent_obj)
                except Exception as e:
                    logger.warning(
                        f"[Trial-Trajectory-Adapter] Staging fallback inputs"
                        f" failed: {e}")

        populate_fn()

        if logs_path is not None:
            traj_path = logs_path / "trajectory.json"
            if _should_write_fallback_trajectory(traj_path, trial):
                try:
                    _write_fallback_atif_trajectory(trial,
                                                    logs_path,
                                                    agent_obj=agent_obj)
                    logger.info(
                        f"[Trial-Trajectory-Adapter] Synthesized fallback"
                        f" trajectory at {traj_path}")
                except Exception as e:
                    logger.warning(
                        f"[Trial-Trajectory-Adapter] Failed to write fallback"
                        f" trajectory at {traj_path}: {e}")

    @functools.wraps(orig_populate)
    def _fallback_populate_agent_context(self, agent_result) -> None:
        logger = getattr(self, "logger", None) or _logging.getLogger(__name__)
        user_agent = getattr(self, "user_agent", None)
        coding_agent = getattr(self, "agent", None)
        running_agent = user_agent or coding_agent
        logs_dir = (getattr(running_agent, "logs_dir", None) or getattr(
            getattr(self, "paths", None), "agent_dir", None))
        logs_path = Path(logs_dir) if logs_dir is not None else None

        _populate_role_trajectory(
            self,
            running_agent,
            logs_path,
            lambda: orig_populate(self, agent_result),
            logger,
        )

        # In bridged trials Harbor's Trial._populate_agent_context only calls
        # populate_context_post_run on user_agent, leaving agent/trajectory.json
        # unwritten even though Uploader archives agent/trajectory.json.
        if user_agent is not None and coding_agent is not None:
            coding_dir = (getattr(coding_agent, "logs_dir", None) or getattr(
                getattr(self, "paths", None), "agent_dir", None))
            coding_path = Path(coding_dir) if coding_dir is not None else None
            if coding_path is not None and coding_path != logs_path:

                def _populate_coding() -> None:
                    pop = getattr(coding_agent, "populate_context_post_run",
                                  None)
                    if not callable(pop):
                        return
                    try:
                        from harbor.models.agent.context import AgentContext
                        ctx = AgentContext()
                    except Exception:
                        ctx = type("_DummyContext", (), {})()
                    try:
                        pop(ctx)
                    except Exception as e:
                        logger.warning(
                            f"[Trial-Trajectory-Adapter] Coding agent"
                            f" populate_context_post_run failed: {e}")

                _populate_role_trajectory(
                    self,
                    coding_agent,
                    coding_path,
                    _populate_coding,
                    logger,
                )

    trial_cls._sync_agent_output = _fallback_sync_agent_output
    trial_cls._populate_agent_context = _fallback_populate_agent_context
    trial_cls._eval_fallback_trajectory_patched = True


_patch_trial_fallback_trajectory(_HarborTrial)
