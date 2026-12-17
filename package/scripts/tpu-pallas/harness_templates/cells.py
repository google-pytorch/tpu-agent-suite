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
"""Captured operating-point cells for a tpu-pallas kernel harness.

Copied into an instruments directory alongside `capture_cells.json` by
`gen_kernel_harness.py`. Integer metadata is production's, verbatim; floats
are synthesized, seeded. Everything above `build_inputs()` is plain Python,
so invariants and fault injection run anywhere; `build_inputs()` needs numpy
and jax.
"""

import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "capture_cells.json")
INT_ROLES = ("kv_lens", "page_indices", "cu_q_lens", "distribution")


class Cell:
    """One operating point: a captured step and the op's signature for it."""

    def __init__(self, spec):
        self.__dict__.update(copy.deepcopy(spec))
        self.overrides = dict(spec.get("overrides", {}))

    def __repr__(self):
        return f"Cell({self.name})"


_CAPTURE_CACHE = {}


def capture(path=DATA):
    if path not in _CAPTURE_CACHE:
        with open(path, encoding="utf-8") as f:
            _CAPTURE_CACHE[path] = json.load(f)
    return _CAPTURE_CACHE[path]


def load_cells(path=DATA):
    return [Cell(c) for c in capture(path)["cells"]]


def check_invariants(cell):
    """Structural violations of a cell's metadata: [] when it is runnable."""
    m, bad = cell.metadata, []
    q = m.get("query_lens") or []
    kv = m.get("kv_lens")
    cu = m.get("cu_q_lens")
    pages = m.get("page_indices")
    size = m.get("block_size")
    n = len(q)
    if cu is not None:
        if cu[:1] != [0]:
            bad.append("cu_q_lens does not start at 0")
        if any(b < a for a, b in zip(cu, cu[1:])):
            bad.append("cu_q_lens is not monotone")
        if len(cu) > n and cu[n] != sum(q):
            bad.append("cu_q_lens[num_reqs] != total query tokens")
    if kv is not None:
        for i in range(min(n, len(kv))):
            if kv[i] < q[i]:
                bad.append(f"kv_lens[{i}] < query_lens[{i}]")
    if pages is not None:
        pool = cell.pool_pages
        for r, row in enumerate(pages):
            if pool and any(p < 0 or p >= pool for p in row):
                bad.append(f"page_indices row {r} outside the pool")
            if size and kv is not None and r < len(kv):
                if -(-kv[r] // size) > len(row):
                    bad.append(f"kv_lens[{r}] exceeds its pages")
    dist = m.get("distribution")
    if dist is not None:
        if any(b < a
               for a, b in zip(dist, dist[1:])) or (dist and dist[-1] != n):
            bad.append("distribution is not monotone ending at num_reqs")
    return bad


def _longest(cell):
    kv = cell.metadata.get("kv_lens") or [0]
    n = len(cell.metadata.get("query_lens") or kv)
    return max(range(min(n, len(kv))), key=lambda i: kv[i]) if n else 0


def _page_plus_one(cell):
    r = _longest(cell)
    row = cell.metadata["page_indices"][r]
    pool = cell.pool_pages or (
        max(max(x) for x in cell.metadata["page_indices"]) + 2)
    kv = cell.metadata.get("kv_lens") or []
    block_size = cell.metadata.get("block_size")
    if block_size and r < len(kv) and kv[r] > 0:
        # Mutate the last active page so sliding-window masking never hides it.
        idx = min((kv[r] - 1) // block_size, len(row) - 1)
    else:
        nonzero = [i for i, p in enumerate(row) if p]
        idx = nonzero[-1] if nonzero else len(row) - 1
    nxt = 1 + row[idx] % (pool - 1) if pool > 2 else (1 - row[idx])
    if nxt == row[idx]:
        nxt = (row[idx] + 1) % pool
    row[idx] = nxt
    return "page_indices", r


def _kv_plus_one(cell):
    r = _longest(cell)
    cell.metadata["kv_lens"][r] += 1
    return "kv_lens", r


def _kv_minus_one(cell):
    r = _longest(cell)
    cell.metadata["kv_lens"][r] -= 1
    return "kv_lens", r


def _drop_last_token(cell):
    cu = cell.metadata["cu_q_lens"]
    n = len(cell.metadata.get("query_lens") or cu)
    cu[n] -= 1
    return "cu_q_lens", n


def _faulted_window(cell):
    """A sliding window inside `cell`'s KV range so the mask genuinely changes."""
    kv = cell.metadata.get("kv_lens") or []
    kv_max = max(kv) if kv else 0
    if kv_max <= 1:
        return None
    window = cell.keywords.get("sliding_window")
    if isinstance(window, int) and window > 0:
        if window == 1:
            return 2
        return max(1, min(window, kv_max) // 2)
    return max(1, kv_max // 2)


def _wrong_window(cell):
    faulted = _faulted_window(cell)
    if faulted is None:
        raise ValueError(f"wrong_window does not apply to {cell.name}")
    cell.overrides["sliding_window"] = faulted
    return "sliding_window", None


FAULTS = {
    "page_id_plus_one": ("page_indices", _page_plus_one),
    "kv_len_plus_one": ("kv_lens", _kv_plus_one),
    "kv_len_minus_one": ("kv_lens", _kv_minus_one),
    "dropped_last_token": ("cu_q_lens", _drop_last_token),
    "wrong_window": ("sliding_window", _wrong_window),
}


def fault_classes(cell):
    """The fault classes that apply to `cell`."""
    names = []
    for name, (field, _) in FAULTS.items():
        if field == "sliding_window":
            if "sliding_window" in cell.keywords and _faulted_window(
                    cell) is not None:
                names.append(name)
        elif cell.metadata.get(field):
            names.append(name)
    return names


def inject(cell, fault):
    """A copy of `cell` with one fault in one place."""
    broken = Cell(cell.__dict__)
    broken.overrides = dict(cell.overrides)
    FAULTS[fault][1](broken)
    broken.name = f"{cell.name}+{fault}"
    broken.fault = fault
    return broken


# --------------------------------------------------------------------------
# Device inputs: numpy and jax from here on.


def _dims(shape):
    out = []
    for d in shape:
        if isinstance(d, dict):
            d = d.get("hint")
        if not isinstance(d, int):
            raise NotImplementedError(
                "TODO(tpu-pallas): a symbolic dimension has no hint: " +
                repr(shape))
        out.append(d)
    return out


def _padded(values, shape, fill, np, row_width=None):
    flat = []
    if len(shape) == 2 and values and isinstance(values[0], list):
        rows, cols = shape
        for r in range(rows):
            row = list(values[r]) if r < len(values) else []
            flat.extend((row + [fill] * cols)[:cols])
    elif len(shape) == 1 and values and isinstance(values[0], list):
        cols = row_width or max((len(r) for r in values), default=0)
        for row in values:
            flat.extend((list(row) + [fill] * cols)[:cols])
        total = shape[0]
        flat = (flat + [fill] * total)[:total]
    else:
        if values and isinstance(values[0], list):
            values = [x for row in values for x in row]
        total = 1
        for d in shape:
            total *= d
        flat = (list(values) + [fill] * total)[:total]
    return np.asarray(flat, dtype=np.int64).reshape(shape)


def decode(value):
    """A captured kwarg or partition spec, rebuilt (jax only for meshes)."""
    if isinstance(value, list):
        return [decode(v) for v in value]
    if not isinstance(value, dict):
        return value
    if "__tuple__" in value:
        return tuple(decode(v) for v in value["__tuple__"])
    if "__pspec__" in value:
        return tuple(decode(v) for v in value["__pspec__"])
    if "__dict__" in value:
        return {k: decode(v) for k, v in value["__dict__"].items()}
    if "__float__" in value:
        return float(value["__float__"])
    if "__dtype__" in value:
        import jax.numpy as jnp
        return jnp.dtype(value["__dtype__"])
    if "__enum__" in value or "__callable__" in value:
        import importlib
        module, _, name = (value.get("__enum__")
                           or value["__callable__"]).partition(":")
        obj = importlib.import_module(module)
        for part in name.split("."):
            obj = getattr(obj, part)
        return obj[value["name"]] if "__enum__" in value else obj
    if "__mesh__" in value:
        import jax
        import numpy as np
        spec = value["__mesh__"]
        names = spec["axis_names"]
        sizes = [int(spec["shape"][n]) for n in names]
        count = int(np.prod(sizes))
        devices = np.asarray(jax.devices()[:count]).reshape(sizes)
        return jax.sharding.Mesh(devices, tuple(names))
    raise NotImplementedError(
        "TODO(tpu-pallas): rebuild this captured value by hand: " +
        repr(value))


def mesh(cell=None):
    """The mesh production bound into the op, or None."""
    del cell
    doc = capture()
    for value in list(doc["registration"]["fn"]["keywords"].values()) + list(
            doc["registration"].get("options", {}).values()):
        if isinstance(value, dict) and "__mesh__" in value:
            return decode(value)
    return None


def _sharding(cell, index):
    specs = capture()["registration"].get("options",
                                          {}).get("input_partition_specs")
    found = mesh(cell)
    if found is None or specs is None:
        return None
    specs = decode(specs)
    if index >= len(specs) or specs[index] is None:
        return None
    import jax
    return jax.sharding.NamedSharding(
        found, jax.sharding.PartitionSpec(*specs[index]))


def _place(make, sharding):
    """Builds an array on device, sharded as production had it."""
    import jax
    if sharding is None:
        return jax.jit(make)()
    return jax.jit(make, out_shardings=sharding)()


def build_inputs(cell, seed=0):
    """The op's positional arguments for `cell`, as device arrays.

    Global shapes, placed with the captured input_partition_specs on the
    captured mesh when both exist. Floats are made on device: the KV pool is
    zeros with only the pages the block table references filled.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    meta, roles = cell.metadata, cell.roles
    by_index = {v: k for k, v in roles.items()}
    key = jax.random.PRNGKey(seed)
    args = []
    for i, arg in enumerate(cell.signature["args"]):
        if arg["kind"] == "scalar":
            args.append(arg["value"])
            continue
        if arg["kind"] == "none":
            args.append(None)
            continue
        if arg["kind"] != "tensor":
            raise NotImplementedError(
                f"TODO(tpu-pallas): argument {i} is {arg['kind']}: {arg}")
        shape, dtype = tuple(_dims(arg["shape"])), jnp.dtype(arg["dtype"])
        role, sharding = by_index.get(i), _sharding(cell, i)
        key, sub = jax.random.split(key)
        if role in INT_ROLES:
            if role not in meta:
                raise NotImplementedError(
                    f"TODO(tpu-pallas): no captured {role} for {cell.name}")
            fill = meta[role][-1] if role == "cu_q_lens" and meta[role] else 0
            row_width = None
            if role == "page_indices" and len(shape) == 1:
                row_width = meta.get("page_indices_cols")
                if not row_width and "kv_lens" in roles:
                    max_seqs = _dims(
                        cell.signature["args"][roles["kv_lens"]]["shape"])[0]
                    if max_seqs > 0 and shape[0] % max_seqs == 0:
                        row_width = shape[0] // max_seqs
            host = _padded(meta[role], shape, fill, np,
                           row_width=row_width).astype(dtype)
            args.append(
                jax.device_put(host, sharding) if sharding else jnp.
                asarray(host))
        elif jnp.issubdtype(dtype, jnp.integer) or dtype == jnp.bool_:
            raise NotImplementedError(
                f"TODO(tpu-pallas): integer argument {i} {shape} has no"
                " captured source; see capture_cells.json unmapped_int_args")
        elif role == "kv_cache":
            used = sorted(
                {p
                 for row in meta.get("page_indices", [])
                 for p in row})
            ids = jnp.asarray(used or [0], dtype=jnp.int32)

            def make(shape=shape, dtype=dtype, sub=sub, ids=ids):
                # Seed each page by its own page_id so a page_id_plus_one fault
                # never copies clean page x's values into broken page x+1.
                def page_val(pid):
                    p_key = jax.random.fold_in(sub, pid)
                    return (jax.random.normal(p_key, shape[1:], jnp.float32) *
                            0.5).astype(dtype)

                pages = jax.vmap(page_val)(ids)
                return jnp.zeros(shape, dtype).at[ids].set(pages)

            args.append(_place(make, sharding))
        else:
            # Synthetic floats: these kernels' cost is set by the integer
            # metadata. Use a deterministic seeded normal(0, 0.5).
            def make(shape=shape, dtype=dtype, sub=sub):
                return (jax.random.normal(sub, shape, jnp.float32) *
                        0.5).astype(dtype)

            args.append(_place(make, sharding))
    return args
