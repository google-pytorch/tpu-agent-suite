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
"""Download a Hugging Face model's weights before the engine loads them.

Runs on the target, inside the serving job, before the engine starts. It
fixes two things the engines' own downloads get wrong:

-   **What is downloaded.** Many repos carry the same weights more than once.
    `openai/gpt-oss-20b` has its 13.8 GB of Hugging Face shards, the same
    weights again under `original/` for OpenAI's reference package, and again
    under `metal/`; Mistral repos add a `consolidated.safetensors` beside the
    shards. An allow pattern such as `*.safetensors` matches across `/`, so it
    fetches `original/model.safetensors` too. This script downloads only the
    shards the repo's own index lists, which is what transformers and vLLM
    load, plus the small config and tokenizer files.
-   **What the log shows.** The library's progress bar counts files, not
    bytes, and redraws one line in place, so a multi-GB shard looks like a
    hang. This prints a plain `WEIGHTS PROGRESS` line every interval with
    bytes, rate and ETA, then `WEIGHTS READY` once every file is in the
    cache. `compute job wait --until "log:WEIGHTS READY"` waits on that line,
    so a download is never mistaken for a compile.

Before downloading, it checks that what is still missing fits where the cache
is, and fails at once with `WEIGHTS FAILED` if not, rather than part-way
through a download the pod is then evicted for.

Files already in the hub cache (`HF_HUB_CACHE`) are not downloaded again;
that is the library's own behaviour. On gke_job with `hf_cache_pvc` set, that
cache is a volume every pod shares, so a model downloads once: fetches
into it at the same time (the pods of a multi-host job) take turns, and
the later ones find the files there. Without it,
each pod starts empty and downloads again; this script makes that smaller and
visible, it does not share it.

Load the model from the snapshot path this returns, not by its repo id, and
run the engine with `HF_HUB_OFFLINE=1`. Offline, a lookup by repo id whose
patterns match a file this skipped (vLLM asking for `*.safetensors` matches
`original/model.safetensors`) fails with `IncompleteSnapshotError`; a local
directory is read as it is.

A `gs://` checkpoint folder -- for example one stage_checkpoint.py staged in
the session's bucket -- is copied to local disk instead, and the hub is
not asked. The same selection applies -- the index's shards plus the small
config and tokenizer files, not the folder's other formats or nested copies
-- and so does the space check, before any weights are copied. The copy goes
under `CHECKPOINT_DIR` when that is set, otherwise beside the hub cache
(`<HF_HUB_CACHE>/gcs/`), so it lands on the volume a hub download would: the
shared `hf_cache_pvc`, or /dev/shm on gke_job, never the pod's own disk. One
folder per URL, and a lock around the copy, so Jobs sharing that volume
neither collide nor read a file another is still writing. A file is renamed
into place only once it is whole, and a file already there at its full size
is not copied again.

The copy uses a local bucket mount under `GCS_MOUNT_ROOT` (`<root>/<bucket>/...`,
symlinking selected files in place without occupying `/dev/shm`, then reading
the weights once so the page cache holds them, unless they exceed available
memory; on a host of a multi-host server with expert parallelism only the
experts its own ranks load, see `_host_share`), else `gcloud
storage`, else `gsutil`, else the google-cloud-storage library (run as a
script, a large object as many byte ranges at once; see
`FETCH_WEIGHTS_STREAMS`), with the job's
own credentials (the TPU VM's service account, or Workload Identity on
gke_job). A pod with no identity for the bucket can be given an access token in
a file named by `GCS_TOKEN_FILE`; the token is read, never printed.

Usage, as a script:  python3 fetch_weights.py <model_id | gs://bucket/dir>
                         [--path-file FILE]
Usage, as a module:  path = fetch_weights.fetch(model_id)  # local snapshot
                     path = fetch_weights.fetch_gcs(url, small_only=True)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import dataclasses
import errno
import fcntl
import glob
import hashlib
import inspect
import json
import math
import os
import posixpath
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator

# The library's bars redraw one line with \r: in a pod log that is either
# noise or nothing. Must be set before huggingface_hub is imported.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

READY = "WEIGHTS READY"
PROGRESS = "WEIGHTS PROGRESS"
FAILED = "WEIGHTS FAILED"
DEFAULT_INTERVAL_SEC = 30

WEIGHT_EXTS = (".safetensors", ".bin", ".pth", ".pt", ".ckpt", ".h5",
               ".msgpack", ".ot", ".gguf", ".onnx", ".tflite", ".mlmodel")
# Formats no PyTorch engine here loads (TF, Flax, Rust, llama.cpp, ONNX...).
NON_TORCH_EXTS = (".h5", ".msgpack", ".ot", ".gguf", ".onnx", ".tflite",
                  ".mlmodel")
# Whole-model copies kept for other runtimes, never read by transformers.
DUPLICATE_DIRS = ("original", "metal")
# A non-weight file larger than this is a sample image, a video or an
# archive, not something a loader reads.
MAX_AUX_BYTES = 100 * 1024 * 1024

# The layouts transformers loads, in the order it prefers them: a sharded
# checkpoint names its shards in the index; a single file is the whole model.
PRIMARY_LAYOUTS = (
    ("model.safetensors.index.json", "model.safetensors"),
    ("pytorch_model.bin.index.json", "pytorch_model.bin"),
)

GB = 1e9
GiB = 1024**3

# The memory-backed /dev/shm gke_job mounts, and the env var naming its cap
# in bytes. Inside the pod, statvfs on it can report the node's whole memory
# rather than that cap, and the kubelet evicts the pod past the cap.
SHM_MOUNT = "/dev/shm"
SHM_LIMIT_ENV = "TPU_AGENT_SUITE_SHM_LIMIT_BYTES"
# Without hf_cache_pvc, the engine's compile caches land on /dev/shm beside
# the weights, after they are in, so room is kept for them. They grow with
# the model's layers, not its weights, nor its TP x DP layout: measured on
# vLLM 0.29, 0.16-0.18 GB per layer (Gemma-4-12B, 48 layers: 7.9 GB;
# Gemma-4-31B, 60 layers: 9.7 GB at TP2 x DP4 and 10.5 GB at TP8 x DP1).
# This keeps 1.5-1.9x that: a reserve too small fails a model that would
# have fit, while one too large only asks for a little more cap than was
# used. A model whose layer count cannot be read gets
# COMPILE_RESERVE_UNKNOWN.
COMPILE_RESERVE_BASE = 2 * 1024**3
COMPILE_RESERVE_PER_LAYER = 1024**3 // 4
COMPILE_RESERVE_UNKNOWN = 16 * 1024**3
# Where configs name the layer count: top level, or under the text model's
# own config for a multimodal one.
LAYER_KEYS = ("num_hidden_layers", "num_layers", "n_layer")

GCS_SCHEME = "gs://"
# Root directory where GCS buckets are FUSE-mounted locally (`<root>/<bucket>/...`).
GCS_MOUNT_ENV = "GCS_MOUNT_ROOT"
# The google-cloud-storage library reads an object as one HTTP stream:
# about 0.1 GB/s from a gke_job pod (95-105 MB/s measured on tpu7x), so the
# 756 GB of a large MoE checkpoint took over two hours, longer than a Job
# may run. That path (an image with no gcloud or gsutil) reads an object of
# at least LIBRARY_PARALLEL_MIN_BYTES as byte ranges of LIBRARY_RANGE_BYTES
# instead, LIBRARY_STREAMS processes at a time, each writing its range in
# place; the ranges' CRC32Cs are combined and checked against the object's.
# Processes, not threads: the library's reads hold the GIL, so 16 or 64
# threads read no faster than one stream (measured), while range reads
# from 64 processes on a tpu7x pod measured 3.7 GB/s against 62 MB/s for one.
# The worker processes are forked from the caller, so only the command line
# (`python3 fetch_weights.py ...`, its own process, which is how a serving
# recipe stages weights before the engine starts) reads in parallel by
# default. A caller that imports this module may already hold the TPU
# runtime (capture_parity.py, a FastAPI recipe), and forking it is unsafe,
# so the module reads one stream unless `FETCH_WEIGHTS_STREAMS` asks for
# more. `FETCH_WEIGHTS_STREAMS` sets the process count either way; 1 turns
# the ranges off.
LIBRARY_STREAMS_ENV = "FETCH_WEIGHTS_STREAMS"
LIBRARY_STREAMS = 64
LIBRARY_RANGE_BYTES = 64 * 1024 * 1024
LIBRARY_PARALLEL_MIN_BYTES = 2 * LIBRARY_RANGE_BYTES
# Weights linked from that mount are read once into the page cache, this
# many pieces at a time in reads of this size (see `_warm_page_cache`). In
# pieces, a slow stream holds up one of them, not the rest of a file: the last
# 1% of 755 GB, read file by file, once took five of eleven minutes.
WARM_THREADS = 16
WARM_BLOCK_BYTES = 16 * 1024 * 1024
WARM_PIECE_BYTES = 256 * 1024 * 1024
# The share of available memory the weights may take, as vLLM's own prefetch.
WARM_MEMORY_SHARE = 0.9
# Where gs:// checkpoints are copied when set; otherwise beside the hub cache.
CHECKPOINT_DIR_ENV = "CHECKPOINT_DIR"
# A file holding an access token, for a pod with no identity of its own for
# the bucket. Read, never printed.
GCS_TOKEN_ENV = "GCS_TOKEN_FILE"
# gcloud reads an access token from the file this property names.
GCLOUD_TOKEN_ENV = "CLOUDSDK_AUTH_ACCESS_TOKEN_FILE"
# Files are copied into `<dest>.partial/` and renamed into `<dest>` once
# whole, so a reader of `<dest>` never sees a partial copy.
PARTIAL_SUFFIX = ".partial"
# Copied before anything else: they size the compile reserve and name the
# shards, and are a few kB.
METADATA_FILES = ("config.json", ) + tuple(index
                                           for index, _ in PRIMARY_LAYOUTS)
# Substrings of a storage error that mean "not allowed" or "not there", from
# gcloud, gsutil and the client library. Denied is checked first: a failed
# credential refresh can quote a metadata server's 404.
GCS_DENIED = ("403", "401", "accessdenied", "forbidden", "permission",
              "does not have storage.", "unauthorized", "unauthenticated",
              "anonymous caller", "credentials", "auth tokens",
              "reauthentication")
GCS_MISSING = ("404", "notfound", "not found", "matched no objects",
               "no urls matched")


@dataclasses.dataclass
class Space:
    """Room under a cache path: `free` bytes; on /dev/shm, also its cap and
    what the volume already holds, else both None."""
    free: int
    shm_limit: int | None = None
    shm_used: int | None = None


@dataclasses.dataclass
class Selection:
    files: list[str]
    total_bytes: int
    skipped: list[str]
    skipped_bytes: int
    layout: str


def _ext(name: str) -> str:
    return posixpath.splitext(name)[1].lower()


def _top_dir(name: str) -> str:
    return name.split("/", 1)[0] if "/" in name else ""


def _fallback_weights(weights: list[str]) -> list[str]:
    """Every weight file a PyTorch loader might read, minus known copies."""
    kept = [
        w for w in weights
        if _top_dir(w) not in DUPLICATE_DIRS and _ext(w) not in NON_TORCH_EXTS
    ]
    # Where a folder ships safetensors, its .bin/.pth are the same weights in
    # the older format.
    has_safetensors = {
        posixpath.dirname(w)
        for w in kept if _ext(w) == ".safetensors"
    }
    kept = [
        w for w in kept if _ext(w) == ".safetensors"
        or posixpath.dirname(w) not in has_safetensors
    ]
    if kept:
        return kept
    # Never select nothing: an unfamiliar layout downloads in full rather
    # than starting an engine that has no weights.
    return [w for w in weights if _ext(w) not in NON_TORCH_EXTS] or weights


def select_files(sizes: dict[str, int],
                 read_index: Callable[[str], list[str]]) -> Selection:
    """Choose which repo files to download.

    `sizes` maps every file in the repo to its size in bytes. `read_index`
    returns the shard names an index file lists; it is called only for an
    index the repo has.
    """
    chosen: list[str] | None = None
    layout = "fallback"
    for index, single in PRIMARY_LAYOUTS:
        if index in sizes:
            shards = sorted(set(read_index(index)))
            missing = [s for s in shards if s not in sizes]
            if shards and not missing:
                chosen, layout = shards, index
                break
        if single in sizes:
            chosen, layout = [single], single
            break
    if chosen is None:
        weights = [f for f in sizes if _ext(f) in WEIGHT_EXTS]
        chosen = _fallback_weights(weights)

    aux = [
        f for f in sizes
        if _ext(f) not in WEIGHT_EXTS and sizes[f] <= MAX_AUX_BYTES
    ]
    files = sorted(set(chosen) | set(aux))
    skipped = sorted(set(sizes) - set(files))
    return Selection(files=files,
                     total_bytes=sum(sizes[f] for f in files),
                     skipped=skipped,
                     skipped_bytes=sum(sizes[f] for f in skipped),
                     layout=layout)


def _cache_bytes(blobs_dir: str) -> int:
    """Bytes in the repo's blob store, including partial `.incomplete` files."""
    total = 0
    try:
        with os.scandir(blobs_dir) as entries:
            for entry in entries:
                if entry.is_file(follow_symlinks=False):
                    total += entry.stat(follow_symlinks=False).st_size
    except FileNotFoundError:
        pass
    return total


def _cached_bytes(snapshot: str, files: list[str], sizes: dict[str,
                                                               int]) -> int:
    """Bytes of `files` already complete in a snapshot directory.

    A snapshot entry is a symlink to its blob, written only once the blob is
    whole, so an existing entry is a finished file.
    """
    return sum(sizes[f] for f in files
               if os.path.exists(os.path.join(snapshot, f)))


def cache_space(path: str) -> Space:
    """Room under `path`, which may not exist.

    statvfs's free space where `path` really is: a shared volume
    (`hf_cache_pvc`) or a cache the user moved is measured as itself. Only
    on /dev/shm, no more than its cap (`SHM_LIMIT_ENV`) less what the volume
    already holds. Symlinks are followed both ways, into /dev/shm and out.
    """
    path = existing = os.path.abspath(path)
    while not os.path.exists(existing):
        existing = os.path.dirname(existing)
    # The part not made yet keeps its place under the resolved one.
    real = os.path.normpath(
        os.path.join(os.path.realpath(existing),
                     os.path.relpath(path, existing)))
    st = os.statvfs(existing)
    free = st.f_bavail * st.f_frsize
    limit = os.environ.get(SHM_LIMIT_ENV, "")
    if limit.isdigit() and (real + "/").startswith(SHM_MOUNT + "/"):
        used = (st.f_blocks - st.f_bfree) * st.f_frsize
        return Space(min(free, max(int(limit) - used, 0)), int(limit), used)
    return Space(free)


def compile_reserve(layers: int | None) -> int:
    """Bytes kept on /dev/shm for the compile caches of a `layers`-deep
    model; `COMPILE_RESERVE_UNKNOWN` when that is not known."""
    if not layers:
        return COMPILE_RESERVE_UNKNOWN
    return COMPILE_RESERVE_BASE + COMPILE_RESERVE_PER_LAYER * layers


def config_layers(config: dict) -> int | None:
    """The layer count a model's config.json names, or None."""
    for scope in (config.get("text_config") or {}, config):
        for key in LAYER_KEYS:
            if isinstance(scope.get(key), int) and scope[key] > 0:
                return scope[key]
    return None


def space_problem(model_id: str, cache: str, needed: int, reserve: int,
                  space: Space) -> str | None:
    """Why `needed` more bytes of weights cannot go in `cache`, or None when
    they fit.

    On /dev/shm the compile caches follow the weights there, so `reserve`
    bytes are kept for them (see `compile_reserve`), and the answer names
    the `shm_size_gb` that would hold both. Elsewhere only the weights are
    sized: on a `hf_cache_pvc` the compile caches are kept across Jobs, one
    folder per TPU shape and image, so a run adds to them only when it
    compiles for a new one, and a cache the user moved is theirs to size.
    """
    if space.shm_limit is None:
        if needed <= space.free:
            return None
        return (f"{model_id} needs {needed / GB:.1f} GB more in {cache}, "
                f"which has {space.free / GB:.1f} GB free, so the download "
                f"would run out of space part-way. Free space there, or "
                f"point HF_HUB_CACHE at a larger volume")
    if needed + reserve <= space.free:
        return None
    at_least = math.ceil((space.shm_used + needed + reserve) / GiB)
    return (f"{model_id} needs {needed / GB:.1f} GB more for its weights "
            f"and {reserve / GB:.1f} GB for compile caches in {cache}, on "
            f"/dev/shm, which has {space.free / GB:.1f} GB free under its "
            f"{space.shm_limit / GiB:.0f} GiB cap, so the pod would be "
            f"evicted part-way. Set shm_size_gb to at least {at_least}, or "
            f"use hf_cache_pvc")


def format_progress(done: int, total: int, rate: float) -> str:
    pct = 100.0 * done / total if total else 100.0
    line = (f"{PROGRESS} {done / GB:.1f}/{total / GB:.1f} GB ({pct:.0f}%) "
            f"{rate / 1e6:.0f} MB/s")
    if rate > 0 and total > done:
        line += f" eta {int((total - done) / rate / 60)}m"
    return line


def _say(line: str) -> None:
    # flush: pod logs are a pipe, and a buffered line is a line not seen.
    print(line, flush=True)


def _layers(model_id: str, revision: str | None,
            sizes: dict[str, int]) -> int | None:
    """The layer count the repo's config.json names, or None. It only sizes
    the compile reserve, so a config that cannot be read is not an error."""
    if "config.json" not in sizes:
        return None
    # pylint: disable=g-import-not-at-top
    import huggingface_hub
    try:
        path = huggingface_hub.hf_hub_download(model_id,
                                               "config.json",
                                               revision=revision)
        with open(path, encoding="utf-8") as f:
            return config_layers(json.load(f))
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def parse_gcs_url(url: str) -> tuple[str, str]:
    """(bucket, folder) of a `gs://bucket/folder` URL; folder may be ''."""
    if not url.startswith(GCS_SCHEME):
        raise ValueError(f"{url!r} is not a gs:// URL")
    bucket, _, folder = url[len(GCS_SCHEME):].partition("/")
    if not bucket:
        raise ValueError(f"{url!r} names no bucket")
    return bucket, folder.strip("/")


def _hub_cache() -> str:
    """Where huggingface_hub would cache, without importing it."""
    return (os.environ.get("HF_HUB_CACHE")
            or os.environ.get("HUGGINGFACE_HUB_CACHE") or os.path.join(
                os.environ.get("HF_HOME")
                or os.path.expanduser("~/.cache/huggingface"), "hub"))


def gcs_dest(url: str) -> str:
    """The local folder a gs:// checkpoint is copied to.

    Keyed on the whole URL, not only its last folder: two buckets can each
    hold a `Qwen3-8B/`, and a cache shared between Jobs must keep them apart.
    """
    bucket, folder = parse_gcs_url(url)
    base = os.environ.get(CHECKPOINT_DIR_ENV) or os.path.join(
        _hub_cache(), "gcs")
    key = hashlib.sha256(f"{bucket}/{folder}".encode("utf-8")).hexdigest()[:16]
    return os.path.join(base, key, posixpath.basename(folder) or bucket)


def _says(text: str, marks: tuple[str, ...]) -> bool:
    """Whether a storage error has one of `marks`: a word anywhere, a status
    only on its own, not in a name (model-00403-of-00512) or a count."""
    return any(
        re.search(rf"(?<![\w./-]){m}(?![\w/-]|\.\w)", text) if m.isdigit(
        ) else m in text for m in marks)


def _gcs_problem(url: str, detail: str) -> OSError | RuntimeError:
    """The exception a storage error stands for, with a message that says
    what to do about it."""
    text = detail.lower()
    if _says(text, GCS_DENIED):
        return PermissionError(
            errno.EACCES,
            f"no permission to read {url} with this job's credentials: run "
            f"the job with an identity that can read the bucket (the TPU "
            f"VM's service account, or Workload Identity on gke_job), or "
            f"mount an access token and name its file in {GCS_TOKEN_ENV} "
            f"({detail.strip()[-300:]})")
    if _says(text, GCS_MISSING):
        return FileNotFoundError(
            errno.ENOENT, f"nothing at {url}: name the checkpoint's folder "
            f"({detail.strip()[-300:]})")
    return RuntimeError(f"could not read {url}: {detail.strip()[-300:]}")


def _parse_du(out: str, folder_url: str) -> dict[str, int]:
    """{name under the folder: size} from the `du` of gcloud or gsutil.

    Each line is `<bytes>  gs://...`; a folder placeholder ends in `/`.
    """
    sizes: dict[str, int] = {}
    for line in out.splitlines():
        parts = line.split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        path = parts[1].strip()
        if path.startswith(folder_url) and not path.endswith("/"):
            sizes[path[len(folder_url):]] = int(parts[0])
    return sizes


class _GcsError(Exception):
    """A storage call failed; its text is what the tool said."""


class _CliStorage:
    """Lists and copies objects with the gcloud or gsutil CLI."""

    def __init__(self, tool: str, token_file: str | None) -> None:
        self.tool = tool
        self.env = dict(os.environ)
        if token_file:
            # gcloud's auth/access_token_file property; the path, not the
            # token, is what goes in the environment.
            self.env[GCLOUD_TOKEN_ENV] = token_file

    def _run(self, args: list[str]) -> str:
        argv = ([self.tool, "storage"] + args + ["--verbosity=error"]
                if self.tool == "gcloud" else [self.tool, "-q"] + args)
        proc = subprocess.run(argv,
                              env=self.env,
                              capture_output=True,
                              text=True,
                              check=False)
        if proc.returncode:
            raise _GcsError(proc.stderr or proc.stdout
                            or f"{self.tool} exited {proc.returncode}")
        return proc.stdout

    def list(self, folder_url: str) -> dict[str, int]:
        return _parse_du(self._run(["du", folder_url]), folder_url)

    def copy_many(self, srcs: list[str], folder: str) -> None:
        """Copies each object into `folder`, in one call."""
        args = ["cp"] + srcs + [folder.rstrip("/") + "/"]
        if self.tool == "gsutil":
            # gsutil copies one file at a time unless told otherwise; gcloud
            # already copies in parallel.
            args = ["-m"] + args
        self._run(args)


def library_streams() -> int:
    """How many byte ranges of one object the library path reads at once:
    `FETCH_WEIGHTS_STREAMS` when it is a positive integer, else 1 (one
    stream, as before). The command line sets it to `LIBRARY_STREAMS` when
    it is unset."""
    raw = os.environ.get(LIBRARY_STREAMS_ENV, "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return 1


def _ranged_download():
    """The library's `transfer_manager` when it can read an object as
    checksummed byte ranges, else None (an older library: one stream)."""
    try:
        # pylint: disable=g-import-not-at-top
        from google.cloud.storage import transfer_manager
    except ImportError:
        return None
    fn = getattr(transfer_manager, "download_chunks_concurrently", None)
    if fn is None or not hasattr(transfer_manager, "PROCESS"):
        return None
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return None
    return transfer_manager if "crc32c_checksum" in params else None


class _LibraryStorage:
    """Lists and copies objects with the google-cloud-storage library."""

    def __init__(self, token_file: str | None) -> None:
        # pylint: disable=g-import-not-at-top
        from google.cloud import storage
        credentials = None
        if token_file:
            from google.oauth2.credentials import Credentials
            with open(token_file, encoding="utf-8") as f:
                credentials = Credentials(f.read().strip())
        # Bucket and object calls need no project, but the client asks for
        # one, and a host with no default project would fail here.
        project = (os.environ.get("GOOGLE_CLOUD_PROJECT")
                   or os.environ.get("CLOUDSDK_CORE_PROJECT") or "none")
        self.client = storage.Client(project=project, credentials=credentials)

    def _bucket(self, url: str):
        return self.client.bucket(parse_gcs_url(url)[0])

    def list(self, folder_url: str) -> dict[str, int]:
        folder = parse_gcs_url(folder_url)[1]
        prefix = f"{folder}/" if folder else ""
        try:
            return {
                b.name[len(prefix):]: int(b.size or 0)
                for b in self._bucket(folder_url).list_blobs(prefix=prefix)
                if not b.name.endswith("/")
            }
        except Exception as exc:  # pylint: disable=broad-exception-caught
            raise _GcsError(f"{type(exc).__name__}: {exc}") from exc

    def copy_many(self, srcs: list[str], folder: str) -> None:
        """Copies each object into `folder`; a large one as byte ranges
        read by parallel processes (see `LIBRARY_STREAMS`)."""
        try:
            for src in srcs:
                self._copy_one(
                    self._bucket(src).blob(parse_gcs_url(src)[1]),
                    os.path.join(folder, posixpath.basename(src)))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            raise _GcsError(f"{type(exc).__name__}: {exc}") from exc

    def _copy_one(self, blob, dst: str) -> None:
        streams = library_streams()
        ranged = _ranged_download() if streams > 1 else None
        if ranged is not None:
            blob.reload()  # size, generation and CRC32C
            if (blob.size or 0) >= LIBRARY_PARALLEL_MIN_BYTES:
                ranged.download_chunks_concurrently(
                    blob,
                    dst,
                    chunk_size=LIBRARY_RANGE_BYTES,
                    max_workers=streams,
                    worker_type=ranged.PROCESS,
                    crc32c_checksum=bool(blob.crc32c))
                return
        blob.download_to_filename(dst)


def _mounted_entry(mount_root: str, url: str) -> str | None:
    bucket, path = parse_gcs_url(url)
    try:
        bkt_dir = _local(os.path.abspath(mount_root), bucket)
        cand = _local(bkt_dir, path) if path else bkt_dir
    except ValueError:
        return None
    real_bkt = os.path.realpath(bkt_dir)
    real_cand = os.path.realpath(cand)
    if real_cand != real_bkt and not real_cand.startswith(real_bkt + os.sep):
        return None
    return cand


class _MountStorage:
    """Lists and symlinks objects from a local FUSE mount (`GCS_MOUNT_ROOT`)."""

    zero_copy = True

    def __init__(self, mount_root: str) -> None:
        self.mount_root = mount_root

    def list(self, folder_url: str) -> dict[str, int]:
        base = _mounted_entry(self.mount_root, folder_url)
        if not base or not os.path.isdir(base):
            return {}
        out: dict[str, int] = {}
        for cur, _, files in os.walk(base):
            rel_dir = os.path.relpath(cur, base)
            for f in files:
                rel = f if rel_dir == "." else posixpath.join(
                    rel_dir.replace(os.sep, "/"), f)
                with contextlib.suppress(OSError):
                    out[rel] = os.path.getsize(os.path.join(cur, f))
        return out

    def copy_many(self, srcs: list[str], folder: str) -> None:
        for src in srcs:
            target = _mounted_entry(self.mount_root, src)
            if not target or not os.path.isfile(target):
                raise _GcsError(f"missing mounted object for {src}")
            dst = os.path.join(folder, posixpath.basename(src))
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(target, dst)


def _gcs_storage(
        url: str | None = None
) -> _MountStorage | _CliStorage | _LibraryStorage:
    """The way this job reads GCS: local mount, gcloud, gsutil, or library."""
    mount_root = os.environ.get(GCS_MOUNT_ENV) or None
    if url and mount_root:
        mdir = _mounted_entry(mount_root, url)
        if mdir and os.path.isdir(mdir) and os.listdir(mdir):
            return _MountStorage(mount_root)
    token_file = os.environ.get(GCS_TOKEN_ENV) or None
    if token_file and not os.path.isfile(token_file):
        raise FileNotFoundError(
            errno.ENOENT, f"{GCS_TOKEN_ENV} names {token_file}, which is "
            f"not a file")
    if shutil.which("gcloud"):
        return _CliStorage("gcloud", token_file)
    if shutil.which("gsutil") and not token_file:
        return _CliStorage("gsutil", None)
    return _LibraryStorage(token_file)


@contextlib.contextmanager
def _locked(path: str, waiting: str = "") -> Iterator[None]:
    """Holds an exclusive lock on `path`.lock for the duration; says
    `waiting` first when another holder makes it wait."""
    with open(path + ".lock", "a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if waiting:
                _say(waiting)
            fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _local(dest: str, name: str) -> str:
    """`name`'s path under `dest`; refuses a name that would leave it."""
    path = os.path.normpath(os.path.join(dest, name))
    if os.path.isabs(
            name) or not path.startswith(os.path.normpath(dest) + os.sep):
        raise ValueError(f"refusing object name {name!r}: it leaves {dest}")
    return path


def _complete(dest: str, name: str, size: int) -> bool:
    path = _local(dest, name)
    return os.path.isfile(path) and os.path.getsize(path) == size


def _tree_bytes(root: str) -> int:
    """Bytes under `root`, partial copies included.

    A file written as ranges out of order is sparse until whole, so a file
    counts the bytes it holds (its blocks), never more than its size.
    """
    total = 0
    for folder, _, files in os.walk(root):
        for name in files:
            with contextlib.suppress(OSError):
                st = os.stat(os.path.join(folder, name))
                total += min(st.st_size, st.st_blocks * 512)
    return total


def _copy_files(storage: _CliStorage | _LibraryStorage, folder_url: str,
                dest: str, names: list[str], sizes: dict[str, int]) -> None:
    """Copies the objects into a staging folder beside `dest`, one call per
    subfolder, checks each against its listed size, then renames them all
    into place.

    Nothing is renamed until every object is in the staging folder at its
    listed size, so nothing under `dest` is ever a partial file, and a copy
    that fails, comes up short or is killed part-way leaves `dest` as it
    was, plus the staging folder, which the next copy clears. A file that
    arrives short or not at all raises OSError(EIO). The check is on size
    only: it catches a short or missing copy, not wrong bytes at the right
    size.
    """
    staging = dest + PARTIAL_SUFFIX
    groups: dict[str, list[str]] = {}
    for name in names:
        _local(dest, name)  # refuse a name that would leave `dest`
        groups.setdefault(posixpath.dirname(name), []).append(name)
    for sub, group in sorted(groups.items()):
        stage = os.path.join(staging, sub)
        os.makedirs(stage, exist_ok=True)
        storage.copy_many([folder_url + n for n in group], stage)
    short = [n for n in names if not _complete(staging, n, sizes[n])]
    if short:
        staged = _local(staging, short[0])
        got = (f"{os.path.getsize(staged)} of {sizes[short[0]]} bytes"
               if os.path.isfile(staged) else "missing")
        raise OSError(
            errno.EIO, f"{len(short)} of {len(names)} files did not arrive "
            f"whole from {folder_url}, e.g. {short[0]} ({got}); none of them "
            f"was moved into place")
    for name in names:
        path = _local(dest, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        os.replace(_local(staging, name), path)
    shutil.rmtree(staging, ignore_errors=True)


def _folder_url(url: str) -> str:
    """`gs://bucket/folder/`, the prefix every object under `url` starts with."""
    bucket, folder = parse_gcs_url(url)
    return f"{GCS_SCHEME}{bucket}/" + (f"{folder}/" if folder else "")


def _list_folder(storage: _CliStorage | _LibraryStorage, url: str,
                 folder_url: str) -> dict[str, int]:
    """{name under the folder: size}; names that would leave it are dropped.

    Raises the exception `_gcs_problem` maps a storage error to, or
    FileNotFoundError when the folder holds nothing.
    """
    try:
        sizes = storage.list(folder_url)
    except _GcsError as exc:
        raise _gcs_problem(url, str(exc)) from exc
    sizes = {n: s for n, s in sizes.items() if ".." not in n.split("/")}
    if not sizes:
        raise FileNotFoundError(
            errno.ENOENT, f"nothing at {url}: name the checkpoint's folder")
    return sizes


def gcs_listing(url: str) -> dict[str, int]:
    """{file name under the gs:// folder: size in bytes}, read with the job's
    credentials. Raises PermissionError, FileNotFoundError or RuntimeError
    with a message that says what to do."""
    return _list_folder(_gcs_storage(url), url, _folder_url(url))


def gcs_weight_bytes(url: str, local: str) -> int | None:
    """Bytes of the weights a loader reads from the gs:// folder at `url`, by
    the selection `fetch_gcs` copies, or None when it selects none.

    `local` is a copy of the folder's small files (`fetch_gcs(url,
    small_only=True)`), which holds the index the selection follows.
    """
    sizes = gcs_listing(url)

    def read_index(name: str) -> list[str]:
        with open(_local(local, name), encoding="utf-8") as f:
            return list(json.load(f).get("weight_map", {}).values())

    sel = select_files(sizes, read_index)
    return sum(sizes[f] for f in sel.files if _ext(f) in WEIGHT_EXTS) or None


# A container's memory limit: cgroup v2, then v1. Page cache counts against
# it, so it caps what the warm-up can keep cached.
CGROUP_MEMORY_LIMITS = ("/sys/fs/cgroup/memory.max",
                        "/sys/fs/cgroup/memory/memory.limit_in_bytes")


def _mem_available() -> int | None:
    """Bytes this process can fill, or None if unknown.

    The kernel's `MemAvailable`, capped by the container's cgroup memory limit
    when one is set: in a container, `/proc/meminfo` describes the whole host.
    """
    avail = None
    with contextlib.suppress(OSError, ValueError, IndexError):
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                    break
    for path in CGROUP_MEMORY_LIMITS:
        with contextlib.suppress(OSError, ValueError):
            with open(path, encoding="utf-8") as f:
                raw = f.read().strip()
            # "max" (v2) or a huge sentinel (v1) means no limit.
            if raw.isdigit() and int(raw) < 1 << 60:
                avail = min(avail, int(raw)) if avail is not None else int(raw)
            break
    return avail


# One expert's tensor, as vLLM's expert weight filter tells it.
EXPERT_ID = re.compile(r"\.experts\.(\d+)\.")
# A server that spreads the experts otherwise than in one block per rank, or
# loads all of them.
OTHER_EXPERTS = re.compile(
    r"--enable-eplb|round_robin|TPU_EXPERT_PLACEMENT|"
    r"--no-enable-ep-weight-filter|--load-format|--no-enable-expert-parallel|"
    r"TPU_MULTIHOST_BACKEND\s*=\s*['\"]?ray\b|"
    # Only literal digits are matched (e.g. -pp "$PP" or -pp '2' reads as PP=1).
    r"(?:^|\s)(?:--pipeline-parallel-size|-pp)(?:=|\s+)(?!1(?:\s|$))\d+")

_SHELL_NAMES = frozenset(("bash", "sh", "dash", "zsh", "ksh"))
_EP_FILTER_PROBE = (
    "import importlib.util, os, sys; "
    "s = importlib.util.find_spec('vllm'); "
    "ls = (s.submodule_search_locations if s else None) or (); "
    "sys.exit(0 if any('enable_ep_weight_filter' in "
    "open(os.path.join(l, 'engine', 'arg_utils.py'), "
    "encoding='utf-8', errors='replace').read() "
    "for l in ls if os.path.isfile(os.path.join(l, 'engine', 'arg_utils.py'))) "
    "else 1)")


def _engine_has_ep_weight_filter() -> bool:
    """True when the serving Python's vLLM defines enable_ep_weight_filter."""
    raw = (os.environ.get("TPU_AGENT_SUITE_PYTHON") or "").strip() or "python3"
    if os.path.basename(raw) in _SHELL_NAMES:
        raw = "python3"
    py = shutil.which(os.path.expanduser(raw))
    try:
        return py is not None and subprocess.run([py, "-c", _EP_FILTER_PROBE],
                                                 capture_output=True,
                                                 check=False,
                                                 timeout=15).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _expert_hosts() -> tuple[int, int] | None:
    """(this host, hosts) when each host's server loads its own block of the
    experts: every launch script beside this one serves with serve_vllm.sh,
    which turns the engine's expert weight filter on, on several hosts that
    hold the ranks in order (Ray may place them otherwise)."""
    # The fetch runs before the server and is not told its flags, so they are
    # read from the launch scripts. This relies on the job's staging putting
    # those beside this file; where none is, every expert is read, as before.
    hosts = int(os.environ.get("TPU_NUM_HOSTS") or 1)
    here = os.path.dirname(os.path.abspath(__file__))
    scripts = [
        re.sub(r"(^|\s)#.*", "", _read_text(p))
        for p in glob.glob(os.path.join(here, "*.sh"))
    ]
    serves = [s for s in scripts if re.search(r"bash\s+\S*serve_vllm\.sh", s)]
    if (hosts < 2 or os.environ.get("TPU_MULTIHOST_BACKEND") != "mp"
            or os.environ.get("TPU_EXPERT_PLACEMENT") or not serves or not all(
                "--enable-expert-parallel" in s and not OTHER_EXPERTS.search(s)
                for s in serves) or not _engine_has_ep_weight_filter()):
        return None
    return int(os.environ.get("TPU_WORKER_ID") or 0), hosts


def _host_share(paths: list[str]) -> list[tuple[str, int, int]]:
    """The (file, start, end) of what this host's server loads, in the order
    of `paths`: all of each file, or without the experts of other hosts."""
    whole = [(p, 0, os.path.getsize(p)) for p in paths]
    mine = _expert_hosts()
    if mine is None or not all(p.endswith(".safetensors") for p in paths):
        return whole

    def tensors(path: str) -> list[tuple[int, int, int]]:
        """(expert or -1, start, end) of each tensor, by place in the file."""
        with open(path, "rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            head = json.loads(f.read(size))
        found = ((EXPERT_ID.search(n), t["data_offsets"])
                 for n, t in head.items() if n != "__metadata__")
        return sorted(((int(m[1]) if m else -1, 8 + size + lo, 8 + size + hi)
                       for m, (lo, hi) in found),
                      key=lambda t: t[1])

    try:
        with concurrent.futures.ThreadPoolExecutor(WARM_THREADS) as pool:
            files = list(pool.map(tensors, paths))
    except (OSError, ValueError, KeyError, struct.error) as exc:
        _say(f"WEIGHTS NOTE reading all experts: {exc}")
        return whole
    experts = 1 + max((t[0] for ts in files for t in ts), default=-1)
    first, last = (experts * h // mine[1] for h in (mine[0], mine[0] + 1))
    out: list[tuple[str, int, int]] = []
    for path, ts in zip(paths, files):
        for expert, start, end in ts:
            if expert >= 0 and not first <= expert < last:
                continue
            if out and out[-1][0] == path and out[-1][2] == start:
                out[-1] = (path, out[-1][1], end)
            else:
                out.append((path, start, end))
    if experts:
        _say(f"WEIGHTS NOTE this host loads experts {first} to {last - 1} of"
             f" {experts}")
    return out


def _read_text(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return ""


def _warm_page_cache(paths: list[str],
                     interval: float = DEFAULT_INTERVAL_SEC) -> bool:
    """Read linked weight files once; whether the page cache now has them.

    Prints the rate and time left every `interval`.

    A linked file lives on a FUSE mount. An engine that memory-maps it reads
    what is not cached in small page faults, each a round trip to the
    bucket, and a multi-host engine whose prefetch is split across hosts
    leaves each host about half the shards uncached that way. Large
    sequential reads in parallel here fill the cache in minutes instead.
    Only what this host loads: a cache too full drops its oldest pages, the
    first shards, which the engine asks for first.
    Skipped when the files would not fit in available memory, where they
    would only evict each other, and a read error is left for the engine to
    report.
    """
    try:
        share = _host_share(paths)
    except OSError as exc:
        _say(f"WEIGHTS NOTE page cache warm-up stopped: {exc}")
        return False
    total = sum(end - start for _, start, end in share)
    avail = _mem_available()
    if avail is not None and total > WARM_MEMORY_SHARE * avail:
        _say(f"WEIGHTS NOTE not reading {total / GB:.1f} GB into the page "
             f"cache: only {avail / GB:.1f} GB of memory is available")
        return False
    started = time.monotonic()
    stop, read_bytes = threading.Event(), [0]

    def read(path: str, start: int, end: int) -> int:
        at = start
        buf = memoryview(bytearray(WARM_BLOCK_BYTES))
        with open(path, "rb", buffering=0) as f:
            f.seek(at)
            while not stop.is_set() and (n := f.readinto(buf[:end - at])):
                at += n
                read_bytes[0] += n  # one int add: atomic enough to report
        return at - start

    pool = concurrent.futures.ThreadPoolExecutor(WARM_THREADS)
    futures = [
        pool.submit(read, path, at, min(at + WARM_PIECE_BYTES, end))
        for path, start, end in share
        for at in range(start, end, WARM_PIECE_BYTES)
    ]
    last, last_t = 0, started
    try:
        while True:
            finished, pending = concurrent.futures.wait(futures,
                                                        timeout=interval)
            for future in finished:
                future.result()  # a read error, raised here
            if not pending:
                break
            now, now_t = read_bytes[0], time.monotonic()
            _say(
                format_progress(now, total,
                                (now - last) / max(now_t - last_t, 1e-6)))
            last, last_t = now, now_t
    except OSError as exc:
        # Drop the queued reads rather than finish them after a failure.
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
        _say(f"WEIGHTS NOTE page cache warm-up stopped: {exc}")
        return False
    pool.shutdown(wait=True)
    got = sum(f.result() for f in futures)
    _say(f"WEIGHTS CACHED {len(paths)} files, {got / GB:.1f} GB in the "
         f"page cache in {int(time.monotonic() - started)}s")
    return got == total


def fetch_gcs(url: str,
              dest: str | None = None,
              small_only: bool = False,
              interval: float = DEFAULT_INTERVAL_SEC) -> str:
    """Copy a gs:// checkpoint folder to local disk; return the local path.

    `small_only` copies the config and tokenizer files and no weights, for a
    job that only tokenizes.
    """
    started = time.monotonic()
    try:
        folder_url = _folder_url(url)
        dest = dest or gcs_dest(url)
        storage = _gcs_storage(url)
    except (ValueError, OSError) as exc:
        _say(f"{FAILED}: {exc}")
        raise
    os.makedirs(dest, exist_ok=True)
    staging = dest + PARTIAL_SUFFIX
    with _locked(
            dest, f"WEIGHTS WAIT {url}: another job is copying it to "
            f"{dest}; this one goes on when that one is done"):
        # Left by a copy that was killed part-way; nothing reads it.
        shutil.rmtree(staging, ignore_errors=True)
        try:
            sizes = _list_folder(storage, url, folder_url)
        except (OSError, RuntimeError) as exc:
            _say(f"{FAILED}: {exc}")
            raise

        try:
            # The few kB that name the shards and the layer count first.
            _copy_files(storage, folder_url, dest, [
                n for n in METADATA_FILES
                if n in sizes and not _complete(dest, n, sizes[n])
            ], sizes)

            def read_index(name: str) -> list[str]:
                with open(_local(dest, name), encoding="utf-8") as f:
                    return list(json.load(f).get("weight_map", {}).values())

            sel = select_files(sizes, read_index)
        except _GcsError as exc:
            problem = _gcs_problem(url, str(exc))
            _say(f"{FAILED}: {problem}")
            raise problem from exc
        except OSError as exc:  # a file that arrived short, or local disk
            _say(f"{FAILED}: {exc}")
            raise

        files = [
            f for f in sel.files if not (small_only and _ext(f) in WEIGHT_EXTS)
        ]
        total = sum(sizes[f] for f in files)
        todo = [f for f in files if not _complete(dest, f, sizes[f])]
        needed = sum(sizes[f] for f in todo)
        _say(f"WEIGHTS PLAN {url}: {len(files)} files, {total / GB:.1f} GB "
             f"({'small files only' if small_only else sel.layout}); "
             f"skipping {len(sizes) - len(files)} files, "
             f"{(sum(sizes.values()) - total) / GB:.1f} GB")

        layers = None
        if "config.json" in sizes:
            with contextlib.suppress(OSError, ValueError):
                with open(_local(dest, "config.json"), encoding="utf-8") as f:
                    layers = config_layers(json.load(f))
        # A job that only tokenizes compiles nothing.
        zero_copy = getattr(storage, "zero_copy", False)
        reserve = 0 if small_only else compile_reserve(layers)
        space = cache_space(dest)
        problem_text = space_problem(url, dest, 0 if zero_copy else needed,
                                     reserve, space)
        if problem_text:
            problem_text = problem_text.replace(
                "point HF_HUB_CACHE",
                f"point {CHECKPOINT_DIR_ENV} or HF_HUB_CACHE")
            _say(f"{FAILED}: {problem_text}")
            raise OSError(errno.ENOSPC, problem_text)
        cap = (f" under its {space.shm_limit / GiB:.0f} GiB cap"
               if space.shm_limit is not None else "")
        # Linked files take no local space; say so rather than "to copy".
        what = (f"0.0 GB to copy ({needed / GB:.1f} GB linked from the mount)"
                if zero_copy else f"{needed / GB:.1f} GB to copy")
        _say(f"WEIGHTS SPACE {what}, {space.free / GB:.1f} GB free{cap}")

        result: dict[str, BaseException] = {}

        def copy() -> None:
            try:
                _copy_files(storage, folder_url, dest, todo, sizes)
            except BaseException as exc:  # pylint: disable=broad-exception-caught
                result["error"] = exc

        at_start = _tree_bytes(dest)
        worker = threading.Thread(target=copy, daemon=True)
        worker.start()
        last, last_t = at_start, time.monotonic()
        while True:
            worker.join(interval)
            if not worker.is_alive():
                break
            now = _tree_bytes(dest) + _tree_bytes(staging)
            now_t = time.monotonic()
            done = min(total - needed + max(now - at_start, 0), total)
            _say(
                format_progress(done, total,
                                (now - last) / max(now_t - last_t, 1e-6)))
            last, last_t = now, now_t

        error = result.get("error")
        if isinstance(error, _GcsError):
            problem = _gcs_problem(url, str(error))
            _say(f"{FAILED}: {problem}")
            raise problem from error
        if error is not None:
            _say(f"{FAILED}: {error}")
            raise error

    verb = "linked" if zero_copy else f"copied {needed / GB:.1f} GB"
    if zero_copy and not small_only:
        weights = [f for f in files if _ext(f) in WEIGHT_EXTS]
        _warm_page_cache([_local(dest, f) for f in weights], interval)
    _say(f"{READY} {dest} ({total / GB:.1f} GB; {verb} "
         f"from {url} in {int(time.monotonic() - started)}s)")
    return dest


def fetch(model_id: str,
          revision: str | None = None,
          interval: float = DEFAULT_INTERVAL_SEC) -> str:
    """Download what the engine loads and return the local snapshot path."""
    if model_id.startswith(GCS_SCHEME):
        if revision:
            _say(f"WEIGHTS NOTE {model_id}: --revision {revision} ignored; "
                 f"a gs:// folder holds one revision")
        return fetch_gcs(model_id, interval=interval)
    if os.path.isdir(model_id):
        _say(f"{READY} {model_id} (local directory, nothing to download)")
        return model_id

    # pylint: disable=g-import-not-at-top
    import huggingface_hub
    from huggingface_hub import constants

    if os.environ.get("HF_HUB_OFFLINE"):
        dest = huggingface_hub.snapshot_download(model_id,
                                                 revision=revision,
                                                 local_files_only=True)
        _say(f"{READY} {dest} (cached snapshot, nothing to download)")
        return dest

    started = time.monotonic()
    try:
        info = huggingface_hub.HfApi().model_info(model_id,
                                                  revision=revision,
                                                  files_metadata=True)
        sizes = {s.rfilename: s.size or 0 for s in info.siblings}

        def read_index(name: str) -> list[str]:
            path = huggingface_hub.hf_hub_download(model_id,
                                                   name,
                                                   revision=revision)
            with open(path, encoding="utf-8") as f:
                return list(json.load(f).get("weight_map", {}).values())

        sel = select_files(sizes, read_index)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        _say(f"{FAILED}: could not list {model_id}: {exc}")
        raise

    _say(f"WEIGHTS PLAN {model_id}: {len(sel.files)} files, "
         f"{sel.total_bytes / GB:.1f} GB ({sel.layout}); skipping "
         f"{len(sel.skipped)} files, {sel.skipped_bytes / GB:.1f} GB")
    for name in sel.skipped:
        if sizes[name] >= 100 * 1024 * 1024:
            _say(f"  skip {name} ({sizes[name] / GB:.1f} GB)")

    repo_cache = os.path.join(constants.HF_HUB_CACHE,
                              "models--" + model_id.replace("/", "--"))
    # Under the hub's own .locks folder, which cache scans skip.
    lock = os.path.join(constants.HF_HUB_CACHE, ".locks",
                        "tpu-agent-suite-" + os.path.basename(repo_cache))
    os.makedirs(os.path.dirname(lock), exist_ok=True)
    # The pods of a multi-host job, and Jobs sharing hf_cache_pvc, run this
    # at once against one cache: one downloads while the others wait, then
    # find every file there and return the same path. On a pod's own
    # /dev/shm the lock is never held by anyone else.
    with _locked(
            lock, f"WEIGHTS WAIT {model_id}: another job is downloading "
            f"it to {constants.HF_HUB_CACHE}; this one goes on when that one "
            "is done"):
        return _download_snapshot(model_id, revision, interval, info, sizes,
                                  sel, repo_cache, started)


def _download_snapshot(model_id: str, revision: str | None, interval: float,
                       info, sizes: dict[str, int], sel: Selection,
                       repo_cache: str, started: float) -> str:
    """`fetch`'s download of the selected files, under its lock."""
    # pylint: disable=g-import-not-at-top
    import huggingface_hub
    from huggingface_hub import constants

    blobs = os.path.join(repo_cache, "blobs")
    # Progress counts this selection only. The blob store can also hold other
    # revisions and files this run skips, so its size alone overstates it:
    # count what this run adds to the store, plus the selected files that
    # are already complete in this revision's snapshot.
    at_start = _cache_bytes(blobs)
    cached = _cached_bytes(os.path.join(repo_cache, "snapshots", info.sha),
                           sel.files, sizes) if info.sha else 0
    needed, space = sel.total_bytes - cached, cache_space(repo_cache)
    problem = space_problem(
        model_id, constants.HF_HUB_CACHE, needed,
        compile_reserve(_layers(model_id, revision, sizes)), space)
    if problem:
        _say(f"{FAILED}: {problem}")
        raise OSError(errno.ENOSPC, problem)
    cap = (f" under its {space.shm_limit / GiB:.0f} GiB cap"
           if space.shm_limit is not None else "")
    _say(f"WEIGHTS SPACE {needed / GB:.1f} GB to download, "
         f"{space.free / GB:.1f} GB free{cap}")
    result: dict[str, object] = {}

    def download() -> None:
        try:
            # Exact names, escaped: allow_patterns are fnmatch patterns.
            # `revision` as given, not the resolved sha: only a download by
            # branch writes the refs/<branch> file an offline engine reads.
            result["path"] = huggingface_hub.snapshot_download(
                model_id,
                revision=revision,
                allow_patterns=[glob.escape(f) for f in sel.files])
        except BaseException as exc:  # pylint: disable=broad-exception-caught
            result["error"] = exc

    worker = threading.Thread(target=download, daemon=True)
    worker.start()
    last, last_t = at_start, time.monotonic()
    while True:
        worker.join(interval)
        if not worker.is_alive():
            break
        now, now_t = _cache_bytes(blobs), time.monotonic()
        done = min(cached + max(now - at_start, 0), sel.total_bytes)
        _say(
            format_progress(done, sel.total_bytes,
                            (now - last) / max(now_t - last_t, 1e-6)))
        last, last_t = now, now_t

    if "error" in result:
        _say(f"{FAILED}: {result['error']}")
        raise result["error"]  # type: ignore[misc]
    fetched = max(_cache_bytes(blobs) - at_start, 0)
    _say(f"{READY} {result['path']} ({sel.total_bytes / GB:.1f} GB; "
         f"downloaded {fetched / GB:.1f} GB in "
         f"{int(time.monotonic() - started)}s)")
    return str(result["path"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_id",
                        help="Hugging Face repo id, local dir, or gs:// "
                        "checkpoint folder.")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--interval",
                        type=float,
                        default=DEFAULT_INTERVAL_SEC,
                        help="Seconds between progress lines.")
    parser.add_argument("--path-file",
                        default=None,
                        help="Write the local snapshot path to this file, "
                        "for a launcher to serve from.")
    args = parser.parse_args(argv)
    # Its own process, holding no TPU runtime: safe to fork the range readers.
    os.environ.setdefault(LIBRARY_STREAMS_ENV, str(LIBRARY_STREAMS))
    path = fetch(args.model_id, revision=args.revision, interval=args.interval)
    if args.path_file:
        with open(args.path_file, "w", encoding="utf-8") as f:
            f.write(path + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
