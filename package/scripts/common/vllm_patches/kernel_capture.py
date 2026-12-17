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
"""vllm_torchtpu patch: passive kernel capture for tpu-pallas instruments.

One file, two roles.

As a patch script (`apply_vllm_patch.sh kernel_capture.py`), it copies itself
into the installed plugin as `vllm_torchtpu/_tpu_agent_kernel_capture.py` and
inserts an env-gated import at the top of `vllm_torchtpu/__init__.py`. Every
change is decided before any file is written; a second run reports the patch
present. Exit codes are the applier's: 0 applied or already applied; 2 usage;
3 plugin not found; 4 the patch does not apply to this plugin revision.

As the hook module, it does nothing unless `TPU_AGENT_KERNEL_CAPTURE` names
the ops to observe. Set, it records what production runs, without changing
it:

- registrations: every matching `torch_tpu._internal.pallas.jax_op` or
  `torch.tpu.pallas.jax_op` call, its function (module, qualname, parameters)
  and the static kwargs bound into it.
- signatures (trace time and eager): per token bucket, the op's argument shapes
  and dtypes (from the op's fake implementation during graph tracing, or on
  eager calls).
- runner (normal compiled serving): for the first N steps of each
  (phase, token bucket), the host-side metadata the runner staged for the
  step: query lengths, computed tokens, block tables and the runner's own CPU
  tensors. Integers are kept verbatim; device tensors are never read.

Everything goes under `$TPU_AGENT_KERNEL_CAPTURE_DIR`, by default
`$VLLM_TORCH_PROFILER_DIR/kernel_capture/`, one subdirectory per process. An
internal that is missing (a renamed attribute, a moved module) turns that part
off and is logged once; nothing here raises into the server.

    TPU_AGENT_KERNEL_CAPTURE         comma-separated op-name regexes (fullmatch),
                                     or `all`
    TPU_AGENT_KERNEL_CAPTURE_DIR     output directory
    TPU_AGENT_KERNEL_CAPTURE_MODES   signatures,runner (default)
    TPU_AGENT_KERNEL_CAPTURE_PER_BUCKET  steps kept per key (4)
    TPU_AGENT_KERNEL_CAPTURE_MAX_MB  total bytes written (256)
    TPU_AGENT_KERNEL_CAPTURE_RUNNER_ATTRS  extra runner attributes to snapshot
    TPU_AGENT_KERNEL_CAPTURE_PROXY   0: do not wrap the returned op (fake
                                     implementations are still observed)

Standard library only, in both roles.
"""

import ast
import atexit
import dataclasses
import enum
import functools
import gzip
import importlib.abc
import importlib.util
import inspect
import io
import json
import os
import re
import socket
import sys
import tempfile
import threading
import time
import weakref

PATCH_NAME = "kernel_capture.py"
HOOK_MODULE = "_tpu_agent_kernel_capture"
BEGIN = "# >>> tpu-agent-suite kernel capture"
END = "# <<< tpu-agent-suite kernel capture"
FORMAT = 1

ENV_OPS = "TPU_AGENT_KERNEL_CAPTURE"
ENV_DIR = "TPU_AGENT_KERNEL_CAPTURE_DIR"
ENV_MODES = "TPU_AGENT_KERNEL_CAPTURE_MODES"
ENV_PER_BUCKET = "TPU_AGENT_KERNEL_CAPTURE_PER_BUCKET"
ENV_MAX_MB = "TPU_AGENT_KERNEL_CAPTURE_MAX_MB"
ENV_RUNNER_ATTRS = "TPU_AGENT_KERNEL_CAPTURE_RUNNER_ATTRS"
ENV_PROXY = "TPU_AGENT_KERNEL_CAPTURE_PROXY"

INIT_BLOCK = f'''{BEGIN}: observation only, inert unless {ENV_OPS} is set.
import os as _tpu_agent_os

if _tpu_agent_os.environ.get("{ENV_OPS}"):
    try:
        from vllm_torchtpu import {HOOK_MODULE}

        {HOOK_MODULE}.install()
    except Exception as _tpu_agent_err:  # noqa: BLE001 - observation must never stop the plugin
        import sys as _tpu_agent_sys

        print(f"[kernel-capture] failed to install: {{_tpu_agent_err}}",
              file=_tpu_agent_sys.stderr,
              flush=True)
        del _tpu_agent_sys
del _tpu_agent_os
{END}
'''

# --------------------------------------------------------------------------
# Patch side


def find_root():
    """The directory holding `vllm_torchtpu/`, found without importing it."""
    spec = importlib.util.find_spec("vllm_torchtpu")
    if spec is None or not spec.submodule_search_locations:
        return None
    return os.path.dirname(
        os.path.abspath(list(spec.submodule_search_locations)[0]))


def own_source():
    with open(os.path.abspath(__file__), encoding="utf-8") as f:
        return f.read()


class Mismatch(Exception):
    """The plugin lacks an anchor this patch needs."""


def insertion_offset(text):
    """Character offset after the module docstring and __future__ imports."""
    body = ast.parse(text).body
    end_line, idx = 0, 0
    if (body and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)):
        end_line, idx = body[0].end_lineno, 1
    while (idx < len(body) and isinstance(body[idx], ast.ImportFrom)
           and body[idx].module == "__future__"):
        end_line, idx = body[idx].end_lineno, idx + 1
    lines = io.StringIO(text).readlines()
    return sum(len(line) for line in lines[:end_line])


def edit_init(text):
    """`__init__.py` with the gated import; (new text, state)."""
    begin = text.find(BEGIN)
    if begin >= 0:
        end = text.find(END, begin)
        if end < 0:
            raise Mismatch(f"{BEGIN!r} without {END!r} in __init__.py")
        end = text.find("\n", end)
        end = len(text) if end < 0 else end + 1
        if text[begin:end] == INIT_BLOCK:
            return text, "present"
        return text[:begin] + INIT_BLOCK + text[end:], "updated"
    try:
        pos = insertion_offset(text)
    except SyntaxError as e:
        raise Mismatch(f"__init__.py does not parse: {e.msg}") from e
    head = text[:pos]
    if head and not head.endswith("\n"):
        head += "\n"
    return head + INIT_BLOCK + text[pos:], "applied"


def plan(root, source):
    """{path: new text} for every file to write, and log lines."""
    pkg = os.path.join(root, "vllm_torchtpu")
    init = os.path.join(pkg, "__init__.py")
    if not os.path.isfile(init):
        raise Mismatch("vllm_torchtpu/__init__.py is missing (a namespace"
                       " package has no place for the import)")
    with open(init, encoding="utf-8") as f:
        text = f.read()
    writes, log = {}, []
    new, state = edit_init(text)
    try:
        ast.parse(new)
    except SyntaxError as e:
        raise Mismatch(f"the patched __init__.py would not parse: {e.msg}"
                       f" at line {e.lineno}") from e
    if new != text:
        writes[init] = new
    log.append(f"  gated-import: {state}: vllm_torchtpu/__init__.py")
    hook = os.path.join(pkg, HOOK_MODULE + ".py")
    current = None
    if os.path.isfile(hook):
        with open(hook, encoding="utf-8") as f:
            current = f.read()
    if current == source:
        log.append(f"  hook-module: present: vllm_torchtpu/{HOOK_MODULE}.py")
    else:
        writes[hook] = source
        log.append(f"  hook-module: {'updated' if current else 'applied'}:"
                   f" vllm_torchtpu/{HOOK_MODULE}.py")
    return writes, log


def write_all(writes):
    for path, text in writes.items():
        mode = os.stat(path).st_mode if os.path.exists(path) else 0o644
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path),
                                   prefix=".kernel_capture.")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
            os.chmod(tmp, mode & 0o7777)
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise


def main(argv):
    if len(argv) > 2:
        print(f"usage: {PATCH_NAME} [<plugin source root>]", file=sys.stderr)
        return 2
    root = argv[1] if len(argv) == 2 else find_root()
    if not root:
        print(
            f"vllm_torchtpu is not importable with {sys.executable};"
            " cannot patch it",
            file=sys.stderr)
        return 3
    root = os.path.abspath(root)
    if not os.path.isdir(os.path.join(root, "vllm_torchtpu")):
        print(f"no vllm_torchtpu/ under {root}", file=sys.stderr)
        return 3
    try:
        writes, log = plan(root, own_source())
    except Mismatch as e:
        print(f"vllm patch does not apply: {PATCH_NAME} to {root}.",
              file=sys.stderr)
        print(f"  {e}", file=sys.stderr)
        print("Nothing was changed.", file=sys.stderr)
        return 4
    print("\n".join(log))
    if writes:
        write_all(writes)
        print(f"vllm patch applied: {PATCH_NAME} ({root})")
    else:
        print(f"vllm patch already applied: {PATCH_NAME} ({root})")
    return 0


# --------------------------------------------------------------------------
# Hook side: runs in the served process, from vllm_torchtpu/__init__.py.

MODES = ("signatures", "runner")
DEFAULT_MODES = ("signatures", "runner")
# Host-side staging tensors the runner may hold; each is read only when it is
# on the CPU. A name that is absent on this revision is noted once.
DEFAULT_RUNNER_ATTRS = ("block_table_cpu", "query_start_loc_cpu",
                        "seq_lens_cpu", "_request_distribution_cpu")
INT_MAX_ELEMS = 4 * 1024 * 1024
MAX_GROUPS = 8
_SIMPLE = (bool, int, float, str, type(None))

_REC = None
_INSTALLED = None
_SAID = set()


def _say(key, message):
    """Logs `message` once per process, to stderr, which the server log keeps."""
    if key in _SAID:
        return
    _SAID.add(key)
    print(f"[kernel-capture] {message}", file=sys.stderr, flush=True)


class Config:
    """What to capture, from the environment."""

    def __init__(self, spec, patterns, out_dir, modes, per_bucket, max_bytes,
                 runner_attrs, proxy):
        self.spec = spec
        self.patterns = patterns
        self.out_dir = out_dir
        self.modes = modes
        self.per_bucket = per_bucket
        self.max_bytes = max_bytes
        self.runner_attrs = runner_attrs
        self.proxy = proxy

    @classmethod
    def from_env(cls, environ):
        spec = (environ.get(ENV_OPS) or "").strip()
        if spec.lower() in ("", "0", "false", "off", "no"):
            return None
        patterns = []
        for item in spec.split(","):
            item = item.strip()
            if not item:
                continue
            if item.lower() in ("1", "all", "*", "true", "on"):
                item = ".*"
            patterns.append(re.compile(item))
        if not patterns:
            return None
        base = environ.get("VLLM_TORCH_PROFILER_DIR") or os.getcwd()
        out_dir = environ.get(ENV_DIR) or os.path.join(base, "kernel_capture")
        raw_modes = environ.get(ENV_MODES) or ",".join(DEFAULT_MODES)
        modes = tuple(m for m in (x.strip() for x in raw_modes.split(","))
                      if m in MODES)
        per_bucket = max(1, int(environ.get(ENV_PER_BUCKET) or 4))
        max_bytes = int(float(environ.get(ENV_MAX_MB) or 256) * 2**20)
        extra = [
            a.strip() for a in (environ.get(ENV_RUNNER_ATTRS) or "").split(",")
            if a.strip()
        ]
        runner_attrs = tuple(dict.fromkeys(DEFAULT_RUNNER_ATTRS +
                                           tuple(extra)))
        proxy = (environ.get(ENV_PROXY) or "1").strip() != "0"
        return cls(spec, patterns, out_dir, modes, per_bucket, max_bytes,
                   runner_attrs, proxy)

    def matches(self, name):
        return isinstance(name, str) and any(
            p.fullmatch(name) for p in self.patterns)

    def as_dict(self):
        return {
            "ops": self.spec,
            "out_dir": self.out_dir,
            "modes": list(self.modes),
            "per_bucket": self.per_bucket,
            "max_bytes": self.max_bytes,
            "runner_attrs": list(self.runner_attrs),
            "proxy": self.proxy,
        }


# ---- describing values without touching devices or guarding shapes


def _type_name(x):
    t = type(x)
    return f"{t.__module__}.{t.__qualname__}"


def _short_repr(x, limit=200):
    try:
        text = repr(x)
    except Exception:  # noqa: BLE001
        text = f"<{_type_name(x)}>"
    return text if len(text) <= limit else text[:limit] + "..."


def _dim(d):
    """A dimension as an int, never forcing a symbolic one (no guard)."""
    if type(d) is int:
        return d
    hint = getattr(getattr(d, "node", None), "hint", None)
    if type(hint) is int:
        return {"sym": str(d), "hint": hint}
    return str(d)


def _dtype_name(dt):
    text = str(dt)
    return text[6:] if text.startswith("torch.") else text


def _is_array(x):
    return (not isinstance(x, type)) and hasattr(x, "shape") and hasattr(
        x, "dtype")


def _is_fake(x):
    return type(x).__name__ in ("FakeTensor", "FunctionalTensor")


def describe_arg(x, depth=0):
    """Shape, dtype and kind of a call argument; values only for scalars."""
    if x is None:
        return {"kind": "none"}
    if isinstance(x, _SIMPLE):
        if isinstance(x, float) and x != x:
            return {"kind": "scalar", "value": "nan"}
        return {"kind": "scalar", "value": x}
    if type(x).__name__ in ("SymInt", "SymFloat", "SymBool"):
        hint = getattr(getattr(x, "node", None), "hint", None)
        return {
            "kind": "sym",
            "expr": str(x),
            "hint": hint if isinstance(hint, _SIMPLE) else None
        }
    if _is_array(x):
        try:
            shape = [_dim(d) for d in x.shape]
        except Exception:  # noqa: BLE001
            shape = None
        out = {"kind": "tensor", "shape": shape, "dtype": _dtype_name(x.dtype)}
        device = getattr(x, "device", None)
        if device is not None and not isinstance(device, str):
            device = getattr(device, "type", None) or str(device)
        if device is not None:
            out["device"] = str(device)
        if _is_fake(x):
            out["fake"] = True
        return out
    if isinstance(x, (list, tuple)) and depth < 3:
        return {
            "kind": "seq",
            "tuple": isinstance(x, tuple),
            "items": [describe_arg(i, depth + 1) for i in list(x)[:64]]
        }
    return {"kind": "other", "type": _type_name(x), "repr": _short_repr(x)}


def describe_value(v, depth=0):
    """A JSON form of a static kwarg that the generator can rebuild."""
    if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
        return {"__float__": repr(v)}
    if isinstance(v, _SIMPLE):
        return v
    if depth > 4:
        return {"__repr__": _short_repr(v), "type": _type_name(v)}
    if isinstance(v, enum.Enum):
        return {
            "__enum__": f"{type(v).__module__}:{type(v).__qualname__}",
            "name": v.name
        }
    if (type(v).__name__ == "PartitionSpec"
            or (type(v).__name__ == "P"
                and getattr(type(v), "__module__", "").startswith("jax"))):
        try:
            return {"__pspec__": [describe_value(i, depth + 1) for i in v]}
        except TypeError:
            return {"__repr__": _short_repr(v), "type": _type_name(v)}
    if isinstance(v, tuple):
        return {"__tuple__": [describe_value(i, depth + 1) for i in v]}
    if isinstance(v, list):
        return [describe_value(i, depth + 1) for i in v]
    if isinstance(v, dict) and all(isinstance(k, str) for k in v):
        return {
            "__dict__": {
                k: describe_value(i, depth + 1)
                for k, i in v.items()
            }
        }
    if hasattr(v, "axis_names") and hasattr(v, "shape") and hasattr(
            v, "devices"):
        try:
            shape = {str(k): int(s) for k, s in dict(v.shape).items()}
        except Exception:  # noqa: BLE001
            shape = _short_repr(getattr(v, "shape", None))
        return {
            "__mesh__": {
                "axis_names": [str(a) for a in v.axis_names],
                "shape": shape
            }
        }
    if isinstance(v, functools.partial):
        return {"__partial__": describe_callable(v)}
    if callable(v) and hasattr(v, "__qualname__") and hasattr(v, "__module__"):
        return {"__callable__": f"{v.__module__}:{v.__qualname__}"}
    if hasattr(v, "itemsize") and hasattr(v, "name") and not _is_array(v):
        return {"__dtype__": str(v.name)}
    if str(v).startswith("torch.") and type(v).__name__ == "dtype":
        return {"__dtype__": _dtype_name(v)}
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return {
            "__dataclass__": _type_name(v),
            "fields": {
                f.name: describe_value(getattr(v, f.name, None), depth + 1)
                for f in dataclasses.fields(v)
            }
        }
    return {"__repr__": _short_repr(v), "type": _type_name(v)}


def _params(fn):
    try:
        return list(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return None


def describe_callable(fn):
    """Where `fn` lives and what a partial binds into it."""
    args, keywords, f = [], {}, fn
    while isinstance(f, functools.partial):
        args = list(f.args) + args
        keywords = {**f.keywords, **keywords}
        f = f.func
    code = getattr(inspect.unwrap(f), "__code__", None)
    qualname = getattr(f, "__qualname__", None)
    return {
        "module": getattr(f, "__module__", None),
        "qualname": qualname,
        "importable": bool(qualname) and "<locals>" not in qualname,
        "file": getattr(code, "co_filename", None),
        "line": getattr(code, "co_firstlineno", None),
        "params": _params(fn),
        "all_params": _params(f),
        "partial_args": [describe_value(a) for a in args],
        "keywords": {
            k: describe_value(v)
            for k, v in keywords.items()
        },
    }


def _fast_trim(x):
    """`x[:, :used]` by the array's own vector ops, or None when it has none.

    A block table is [max_num_reqs, max_pages]; most columns are unused, and
    trimming them in Python would stall the sampled step.
    """
    try:
        flags = (x != 0).any(0).tolist()
    except Exception:  # noqa: BLE001 - not a torch tensor or numpy array
        return None
    if not isinstance(flags, list):
        return None
    used = 0
    for i in range(len(flags) - 1, -1, -1):
        if flags[i]:
            used = i + 1
            break
    return x[:, :used], len(flags)


def _host_array(x, rows=None, trim=False):
    """(shape, flat ints, dtype) of a host array, or a reason it is skipped.

    With `trim`, a 2-D array loses its trailing all-zero columns.
    """
    device = getattr(x, "device", "cpu")
    device = getattr(device, "type", device)
    if str(device) != "cpu":
        return None, f"on {device}"
    if _is_fake(x):
        return None, "fake tensor"
    dtype = _dtype_name(getattr(x, "dtype", "list"))
    if isinstance(x, (list, tuple)):
        data = list(x)
        if rows is not None:
            data = data[:rows]
    else:
        if rows is not None and len(getattr(x, "shape", ())) >= 1:
            x = x[:rows]
        full_columns = None
        if trim and len(getattr(x, "shape", ())) == 2:
            fast = _fast_trim(x)
            if fast is not None:
                x, full_columns = fast
        numel = getattr(x, "numel", None)
        count = numel() if callable(numel) else getattr(x, "size", None)
        if isinstance(count, int) and count > INT_MAX_ELEMS:
            return None, f"{count} elements"
        data = x.tolist()
    shape, level = [], data
    while isinstance(level, list):
        shape.append(len(level))
        if not level:
            break
        level = level[0]
    if not shape:
        return {"shape": [], "dtype": dtype, "data": [data]}, None
    flat = data
    for _ in range(len(shape) - 1):
        flat = [i for row in flat for i in row]
    out = {"shape": shape, "dtype": dtype, "data": flat}
    if not isinstance(x, (list, tuple)) and trim and len(shape) == 2:
        if full_columns is not None:
            out["full_columns"] = full_columns
        else:
            out = _trim_columns(out)
    return out, None


def _trim_columns(arr):
    """A 2-D array without its trailing all-zero columns (unused pages)."""
    if len(arr["shape"]) != 2:
        return arr
    rows, cols = arr["shape"]
    data = arr["data"]
    used = 0
    for r in range(rows):
        row = data[r * cols:(r + 1) * cols]
        for c in range(cols - 1, used - 1, -1):
            if row[c]:
                used = c + 1
                break
    trimmed = [data[r * cols + c] for r in range(rows) for c in range(used)]
    return dict(arr, shape=[rows, used], data=trimmed, full_columns=cols)


def _resolve(obj, path):
    for part in path.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def classify(query_lens):
    lens = [q for q in query_lens if q > 0]
    if not lens:
        return "idle"
    if all(q == 1 for q in lens):
        return "decode"
    if all(q > 1 for q in lens):
        return "prefill"
    return "mixed"


def bucket_of(total, paddings):
    try:
        sizes = sorted(int(p) for p in paddings)
    except (TypeError, ValueError):
        sizes = []
    for size in sizes:
        if size >= total:
            return size
    return f"pow2:{1 << max(0, int(total) - 1).bit_length()}"


class Recorder:
    """Writes one process's capture, within the byte cap."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.lock = threading.RLock()
        self._host = re.sub(r"[^A-Za-z0-9_.-]", "_", socket.gethostname())[:40]
        self._pid = None
        self._dir = None
        self.made = False
        self.bytes = 0
        self.full = False
        self.counts = {}
        self.seen = set()
        self.kept = {}
        self.steps = {}
        self.notes = {}
        self.errors = []
        self.params = {}
        self.step = 0
        self.last_manifest = 0.0
        self.started = time.time()

    def _sync_pid(self):
        pid = os.getpid()
        if self._pid != pid or self._dir is None:
            self._reset_for_pid(pid)
        return self._dir

    @property
    def dir(self):
        with self.lock:
            return self._sync_pid()

    def _reset_for_pid(self, pid, forked=False):
        # Pick the per-process output directory lazily on first write (and
        # re-pick after fork so forked workers never clobber the parent).
        # forked=True also resets when os.register_at_fork runs before any
        # parent write initialized self._pid. Preserve install-time notes and
        # errors (e.g. missing:* hooks) so workers do not drop them; clear only
        # per-process byte-cap state ("full").
        if forked or (self._pid is not None and self._pid != pid):
            self.made = False
            self.bytes = 0
            self.full = False
            self.counts = {}
            self.seen = set()
            self.kept = {}
            self.steps = {}
            self.notes.pop("full", None)
            _SAID.discard("full")
            self.step = 0
            self.last_manifest = 0.0
            self.started = time.time()
        self._pid = pid
        self._dir = os.path.join(self.cfg.out_dir, f"{self._host}-p{pid}")

    # -- bookkeeping

    def note(self, key, message):
        with self.lock:
            self._sync_pid()
            if key not in self.notes:
                self.notes[key] = message
        _say(key, message)

    def error(self, where, exc):
        with self.lock:
            self._sync_pid()
            if len(self.errors) < 20:
                self.errors.append(f"{where}: {type(exc).__name__}: {exc}")
        _say(
            f"error:{where}",
            f"{where} failed ({type(exc).__name__}: {exc}); serving"
            " continues, this part of the capture may be incomplete")

    def _ensure_dir(self):
        out_dir = self._sync_pid()
        if not self.made:
            os.makedirs(out_dir, exist_ok=True)
            self.made = True

    def _budget(self, size):
        if self.full:
            return False
        if self.bytes + size > self.cfg.max_bytes:
            self.full = True
            self.note(
                "full", f"byte cap {self.cfg.max_bytes} reached; later"
                " samples are counted, not written")
            return False
        self.bytes += size
        return True

    def write_line(self, name, record):
        line = json.dumps(record, separators=(",", ":"), default=str) + "\n"
        with self.lock:
            self._sync_pid()
            if not self._budget(len(line)):
                return False
            self._ensure_dir()
            with open(os.path.join(self._dir, name), "a",
                      encoding="utf-8") as f:
                f.write(line)
            self.counts[name] = self.counts.get(name, 0) + 1
            if time.time() - self.last_manifest > 30:
                self.write_manifest()
            return True

    def write_blob(self, rel, payload):
        raw = gzip.compress(
            json.dumps(payload, separators=(",", ":"),
                       default=str).encode("utf-8"))
        with self.lock:
            self._sync_pid()
            if not self._budget(len(raw)):
                return None
            self._ensure_dir()
            path = os.path.join(self._dir, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(raw)
            return rel

    def write_manifest(self):
        with self.lock:
            self._sync_pid()
            if not self.made:
                return
            doc = {
                "format": FORMAT,
                "tool": PATCH_NAME,
                "pid": os.getpid(),
                "started": self.started,
                "updated": time.time(),
                "config": self.cfg.as_dict(),
                "counts": dict(self.counts),
                "runner_keys": {
                    k: {
                        "seen": self.steps.get(k, 0),
                        "kept": self.kept.get(k, 0)
                    }
                    for k in sorted(set(self.steps) | set(self.kept))
                },
                "bytes_written": self.bytes,
                "full": self.full,
                "notes": dict(self.notes),
                "errors": list(self.errors),
                "versions": _versions(),
                "plugin_patches": _plugin_patches(),
            }
            path = os.path.join(self._dir, "manifest.json")
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(doc, f, indent=1, default=str)
            os.replace(tmp, path)
            self.last_manifest = time.time()

    def close(self):
        try:
            self.write_manifest()
        except Exception:  # noqa: BLE001
            pass

    # -- records

    def registration(self, name, fn, options):
        described = describe_callable(fn)
        with self.lock:
            self._sync_pid()
            self.params[name] = described.get("params")
        self.write_line(
            "registrations.jsonl", {
                "op": name,
                "fn": described,
                "options": {
                    k: describe_value(v)
                    for k, v in options.items()
                },
                "t": time.time(),
            })

    def signature(self, name, args, kwargs, origin):
        record = {
            "op": name,
            "origin": origin,
            "args": [describe_arg(a) for a in args],
            "kwargs": {
                k: describe_arg(v)
                for k, v in kwargs.items()
            },
            "params": self.params.get(name),
        }
        key = json.dumps([name, record["args"], record["kwargs"]],
                         sort_keys=True,
                         default=str)
        with self.lock:
            self._sync_pid()
            if key in self.seen:
                return key
            self.seen.add(key)
        record["t"] = time.time()
        self.write_line("signatures.jsonl", record)
        return key

    def runner_step(self, runner, so):
        total = getattr(so, "total_num_scheduled_tokens", None)
        sched = getattr(so, "num_scheduled_tokens", None)
        if not isinstance(total, int) or not isinstance(sched, dict):
            self.note(
                "runner-scheduler", "the scheduler output has no"
                " total_num_scheduled_tokens / num_scheduled_tokens; runner"
                " capture is off")
            return False
        if total <= 0:
            return True
        batch = getattr(runner, "input_batch", None)
        req_ids = list(getattr(batch, "req_ids", None) or sched)
        num_reqs = getattr(batch, "num_reqs", None)
        if not isinstance(num_reqs, int):
            num_reqs = len(req_ids)
        req_ids = req_ids[:num_reqs]
        query_lens = [int(sched.get(r, 0) or 0) for r in req_ids]
        phase = classify(query_lens)
        bucket = bucket_of(total, getattr(runner, "num_tokens_paddings", None))
        key = f"{phase}|{bucket}"
        with self.lock:
            self._sync_pid()
            self.step += 1
            step = self.step
            self.steps[key] = self.steps.get(key, 0) + 1
            if self.kept.get(key, 0) >= self.cfg.per_bucket or self.full:
                return True
            self.kept[key] = self.kept.get(key, 0) + 1
        arrays, skipped = {
            "query_lens": {
                "shape": [len(query_lens)],
                "dtype": "int32",
                "data": query_lens,
                "derived":
                "scheduler_output.num_scheduled_tokens in batch order"
            }
        }, {}
        computed = getattr(batch, "num_computed_tokens_cpu", None)
        if computed is not None:
            arr, why = _host_array(computed, rows=num_reqs)
            if arr is None:
                skipped["num_computed_tokens"] = why
            else:
                arrays["num_computed_tokens"] = arr
                if len(arr["data"]) == len(query_lens):
                    arrays["seq_lens"] = {
                        "shape": [len(query_lens)],
                        "dtype":
                        "int32",
                        "data":
                        [int(c) + q for c, q in zip(arr["data"], query_lens)],
                        "derived":
                        "num_computed_tokens + query_lens"
                    }
        tables = getattr(batch, "block_table", None)
        if tables is not None:
            for group in range(MAX_GROUPS):
                try:
                    table = tables[group]
                except (IndexError, KeyError, TypeError):
                    break
                getter = getattr(table, "get_cpu_tensor", None)
                if getter is None:
                    skipped[f"block_table.g{group}"] = "no get_cpu_tensor"
                    continue
                arr, why = _host_array(getter(), rows=num_reqs, trim=True)
                if arr is None:
                    skipped[f"block_table.g{group}"] = why
                    continue
                size = getattr(table, "block_size", None)
                if isinstance(size, int):
                    arr["block_size"] = size
                arrays[f"block_table.g{group}"] = arr
        for attr in self.cfg.runner_attrs:
            value = _resolve(runner, attr)
            if value is None:
                skipped[f"runner.{attr}"] = "absent"
                continue
            if not (_is_array(value) or isinstance(value, (list, tuple))):
                skipped[
                    f"runner.{attr}"] = f"not an array: {_type_name(value)}"
                continue
            ndim = len(getattr(value, "shape", (0, )))
            arr, why = _host_array(value,
                                   rows=num_reqs if ndim >= 2 else None,
                                   trim=True)
            if arr is None:
                skipped[f"runner.{attr}"] = why
                continue
            arrays[f"runner.{attr}"] = arr
        for label, why in skipped.items():
            if why == "absent" or why.startswith("on "):
                self.note(f"skip:{label}", f"{label} not captured ({why})")
        seq = arrays.get("seq_lens", {}).get("data") or []
        summary = {
            "num_reqs": num_reqs,
            "total_tokens": total,
            "q_min": min(query_lens) if query_lens else 0,
            "q_max": max(query_lens) if query_lens else 0,
        }
        if seq:
            summary.update(kv_min=min(seq),
                           kv_max=max(seq),
                           kv_mean=sum(seq) / len(seq))
        rel = self.write_blob(f"runner/step-{step:06d}.json.gz",
                              {"arrays": arrays})
        self.write_line(
            "runner_steps.jsonl", {
                "step": step,
                "key": key,
                "phase": phase,
                "bucket": bucket,
                "summary": summary,
                "arrays": rel,
                "skipped": skipped,
                "t": time.time(),
            })
        return True


def _versions():
    out = {}
    try:
        from importlib import metadata
    except ImportError:
        return out
    for dist in ("torch", "torch_tpu", "jax", "jaxlib", "vllm",
                 "vllm_torchtpu", "vllm-torchtpu"):
        try:
            out[dist] = metadata.version(dist)
        except Exception:  # noqa: BLE001
            continue
    return out


def _plugin_patches():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        ".tpu_agent_suite_patches")
    try:
        with open(path, encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    except OSError:
        return []


# ---- the seams


def _never():
    return False


def _compiling_probe():
    torch = sys.modules.get("torch")
    probe = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    return probe if callable(probe) else _never


class CapturedOp:
    """The op `jax_op` returned, observed.

    Under torch.compile the call goes straight to the op: nothing else runs
    in the traced region. Trace-time shapes come from the op's fake
    implementation, which `register_fake` here wraps. An eager call (ITER
    mode, --enforce-eager) is observed after the op returns its output.
    """

    def __init__(self, op, name, compiling):
        self._tpu_agent_op = op
        self._tpu_agent_name = name
        self._tpu_agent_compiling = compiling

    def __call__(self, *args, **kwargs):
        if self._tpu_agent_compiling():
            return self._tpu_agent_op(*args, **kwargs)
        out = self._tpu_agent_op(*args, **kwargs)
        _observe_eager(self._tpu_agent_name, args, kwargs)
        return out

    def register_fake(self, *args, **kwargs):
        return _register_fake(self._tpu_agent_op.register_fake,
                              self._tpu_agent_name, args, kwargs)

    def __getattr__(self, attr):
        return getattr(self._tpu_agent_op, attr)

    def __repr__(self):
        return repr(self._tpu_agent_op)


def _fake_recorder(name, fn):

    @functools.wraps(fn)
    def fake(*args, **kwargs):
        try:
            if _REC is not None:
                _REC.signature(name, args, kwargs, "trace")
        except Exception as e:  # noqa: BLE001
            _REC.error(f"signature {name}", e)
        return fn(*args, **kwargs)

    return fake


def _register_fake(register, name, args, kwargs):
    if args and callable(args[0]):
        return register(_fake_recorder(name, args[0]), *args[1:], **kwargs)
    ret = register(*args, **kwargs)
    if callable(ret):

        @functools.wraps(ret)
        def _decorate(fn):
            return ret(_fake_recorder(name, fn))

        return _decorate
    return ret


def _observe_eager(name, args, kwargs):
    try:
        if _REC is None:
            return
        _REC.signature(
            name, args, kwargs,
            "eager-fake" if any(_is_fake(a) for a in args) else "eager")
    except Exception as e:  # noqa: BLE001
        _REC.error(f"eager {name}", e)


def _split_jax_op_args(real, args, kwargs):
    """(name, fn, the other arguments by name) of a jax_op call.

    The op name is the first string and the function the first callable, as
    every plugin call site passes them (`jax_op("pallas::<op>", fn, ...)`).
    """
    try:
        names = [
            p.name for p in inspect.signature(real).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
    except (TypeError, ValueError):
        names = []
    named = {}
    for i, a in enumerate(args):
        named[names[i] if i < len(names) else f"arg{i}"] = a
    named.update(kwargs)
    name = next((v for v in named.values() if isinstance(v, str)), None)
    fn = next(
        (v for v in named.values() if callable(v) and not isinstance(v, type)),
        None)
    options = {k: v for k, v in named.items() if v is not name and v is not fn}
    return name, fn, options


def _patch_aliases(real, replacement):
    """Updates early-bound `from ... import <fn>` module attributes."""
    patched = 0
    for mod in list(sys.modules.values()):
        mod_dict = getattr(mod, "__dict__", None)
        if not isinstance(mod_dict, dict):
            continue
        for attr, val in list(mod_dict.items()):
            if val is real:
                try:
                    setattr(mod, attr, replacement)
                    patched += 1
                except Exception:  # noqa: BLE001
                    continue
    return patched


def _wrap_default_fake(op, name):
    """Wraps a default fake kernel installed inside torch_tpu's jax_op."""
    default_fake = getattr(op, "_abstract_fn", None)
    if callable(default_fake) and not getattr(
            default_fake, "_tpu_agent_fake_wrapped", False):
        wrapped = _fake_recorder(name, default_fake)
        wrapped._tpu_agent_fake_wrapped = True
        try:
            op._abstract_fn = wrapped
        except Exception:  # noqa: BLE001
            pass


def _wrap_registered_op(op, name, fn, options, compiling):
    if fn is not None:
        _REC.registration(name, fn, options)
    _wrap_default_fake(op, name)
    if _REC.cfg.proxy:
        return CapturedOp(op, name, compiling)
    register = getattr(op, "register_fake", None)
    if callable(register):
        op.register_fake = functools.partial(_register_fake_direct, register,
                                             name)
    return op


def hook_jax_op(module):
    real = getattr(module, "jax_op", None)
    if real is None:
        _REC.note(
            "missing:jax_op", f"{module.__name__} has no jax_op;"
            " registrations and signatures are off")
        return
    if getattr(real, "_tpu_agent_capture", False):
        return
    compiling = _compiling_probe()

    @functools.wraps(real)
    def jax_op(*args, **kwargs):
        op = real(*args, **kwargs)
        try:
            name, fn, options = _split_jax_op_args(real, args, kwargs)
            if _REC is None or not _REC.cfg.matches(name):
                return op
            if fn is None and callable(op):
                # Decorator form: `@jax_op("ns::name", ...)` returns a
                # decorator that receives the real function when applied.
                @functools.wraps(op)
                def _decorate(target_fn, *d_args, **d_kwargs):
                    built = op(target_fn, *d_args, **d_kwargs)
                    try:
                        if _REC is None:
                            return built
                        return _wrap_registered_op(built, name, target_fn,
                                                   options, compiling)
                    except Exception as e:  # noqa: BLE001
                        _REC.error("jax_op decorator", e)
                        return built

                return _decorate
            return _wrap_registered_op(op, name, fn, options, compiling)
        except Exception as e:  # noqa: BLE001
            _REC.error("jax_op", e)
        return op

    jax_op._tpu_agent_capture = True
    module.jax_op = jax_op
    _patch_aliases(real, jax_op)


def _register_fake_direct(register, name, *args, **kwargs):
    return _register_fake(register, name, args, kwargs)


def hook_runner(module):
    cls = getattr(module, "TPUModelRunner", None)
    real = getattr(cls, "execute_model", None)
    if real is None:
        _REC.note(
            "missing:runner", f"{module.__name__} has no"
            " TPUModelRunner.execute_model; runner capture is off")
        return
    if getattr(real, "_tpu_agent_capture", False):
        return
    state = {"on": True}

    @functools.wraps(real)
    def execute_model(self, scheduler_output, *args, **kwargs):
        out = real(self, scheduler_output, *args, **kwargs)
        if state["on"] and _REC is not None:
            try:
                state["on"] = _REC.runner_step(self, scheduler_output)
            except Exception as e:  # noqa: BLE001
                _REC.error("runner step", e)
        return out

    execute_model._tpu_agent_capture = True
    cls.execute_model = execute_model


class PostImport(importlib.abc.MetaPathFinder):
    """Runs a hook on a module as soon as it has been executed."""

    def __init__(self, hooks):
        self.hooks = dict(hooks)
        self.active = set()

    def find_spec(self, fullname, path=None, target=None):
        hook = self.hooks.get(fullname)
        if hook is None or fullname in self.active:
            return None
        self.active.add(fullname)
        try:
            spec = None
            for finder in list(sys.meta_path):
                find = getattr(finder, "find_spec", None)
                if finder is self or find is None:
                    continue
                spec = find(fullname, path, target)
                if spec is not None:
                    break
        finally:
            self.active.discard(fullname)
        if spec is None or spec.loader is None or not hasattr(
                spec.loader, "exec_module"):
            return spec
        spec.loader = _HookedLoader(spec.loader, self, fullname)
        return spec

    def ran(self, fullname):
        self.hooks.pop(fullname, None)
        if not self.hooks and self in sys.meta_path:
            sys.meta_path.remove(self)


class _HookedLoader(importlib.abc.Loader):

    def __init__(self, loader, finder, fullname):
        self._loader = loader
        self._finder = finder
        self._fullname = fullname

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        hook = self._finder.hooks.get(self._fullname)
        self._finder.ran(self._fullname)
        if hook is not None:
            run_hook(hook, module, self._fullname)

    def __getattr__(self, attr):
        return getattr(self._loader, attr)


def run_hook(hook, module, name):
    try:
        hook(module)
    except Exception as e:  # noqa: BLE001
        if _REC is not None:
            _REC.error(f"hook {name}", e)


HOOKS = (
    ("torch_tpu._internal.pallas", hook_jax_op, None),
    ("torch.tpu.pallas", hook_jax_op, None),
    ("vllm_torchtpu.runner.tpu_runner", hook_runner, "runner"),
)


def _register_fork_reset(rec):
    """Registers a POSIX at-fork hook so forked workers reset immediately."""
    if not hasattr(os, "register_at_fork"):
        return
    ref = weakref.ref(rec)

    def _after_fork():
        r = ref()
        if r is not None:
            r.lock = threading.RLock()
            r._reset_for_pid(os.getpid(), forked=True)

    os.register_at_fork(after_in_child=_after_fork)


def install(environ=None):
    """Turns the capture on when the environment asks for it; idempotent."""
    global _REC, _INSTALLED
    if _INSTALLED is not None:
        return _INSTALLED
    environ = os.environ if environ is None else environ
    try:
        cfg = Config.from_env(environ)
    except (re.error, ValueError) as e:
        _say("config", f"off: {ENV_OPS} or a companion is malformed ({e})")
        _INSTALLED = False
        return False
    if cfg is None:
        _INSTALLED = False
        return False
    _REC = Recorder(cfg)
    _register_fork_reset(_REC)
    pending = {}
    for name, hook, mode in HOOKS:
        if mode is not None and mode not in cfg.modes:
            continue
        module = sys.modules.get(name)
        if module is not None:
            run_hook(hook, module, name)
        else:
            pending[name] = hook
    if pending:
        sys.meta_path.insert(0, PostImport(pending))
    atexit.register(_REC.close)
    _say(
        "installed", f"on: ops {cfg.spec!r}, modes {','.join(cfg.modes)},"
        f" writing under {cfg.out_dir}")
    _INSTALLED = True
    return True


if __name__ == "__main__":
    sys.exit(main(sys.argv))
