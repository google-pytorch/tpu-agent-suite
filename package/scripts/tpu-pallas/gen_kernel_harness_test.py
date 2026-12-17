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
"""Tests for gen_kernel_harness.py, from a capture the real hook wrote.

kernel_capture.py runs here against CPU fakes of the seams it observes (a
jax_op and a runner), so the generator reads the format the hook actually
writes rather than a hand-made copy of it.
"""

import ast
import contextlib
import copy
import functools
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "gen_kernel_harness.py")
HOOK = os.path.join(HERE, "..", "common", "vllm_patches", "kernel_capture.py")

_spec = importlib.util.spec_from_file_location("gen_kernel_harness", SCRIPT)
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---- shared lightweight numpy / jax fakes for exercising harness templates


class FakeArr:
    """Pure-Python N-D array fake supporting cells/bench/test_accuracy ops."""

    def __init__(self, data, dtype="float64", shape=None):
        self.data = data
        self.dtype = dtype
        self.shape = tuple(shape) if shape is not None else self._calc(data)
        self.ndim = len(self.shape)
        n = 1
        for d in self.shape:
            n *= d
        self.size = n

    @staticmethod
    def _calc(d):
        sh = []
        while isinstance(d, list):
            sh.append(len(d))
            d = d[0] if d else None
        return tuple(sh)

    @classmethod
    def _flatten(cls, d):
        if not isinstance(d, list):
            return [d]
        out = []
        for x in d:
            out.extend(cls._flatten(x))
        return out

    @classmethod
    def _nest(cls, flat, shape):
        if not shape:
            return flat[0]
        if len(shape) == 1:
            return list(flat[:shape[0]])
        stride = 1
        for dim in shape[1:]:
            stride *= dim
        return [
            cls._nest(flat[i * stride:(i + 1) * stride], shape[1:])
            for i in range(shape[0])
        ]

    def _map(self, fn):
        vals = [fn(x) for x in self._flatten(self.data)]
        return FakeArr(self._nest(vals, self.shape), self.dtype, self.shape)

    def _bin(self, other, fn):
        if isinstance(other, FakeArr):
            if self.ndim == 2 and other.ndim == 2 and other.shape[1] == 1:
                rows = [[fn(x, other.data[i][0]) for x in r]
                        for i, r in enumerate(self.data)]
                return FakeArr(rows, self.dtype, self.shape)
            vals = [
                fn(a, b) for a, b in zip(self._flatten(self.data),
                                         self._flatten(other.data))
            ]
            return FakeArr(self._nest(vals, self.shape), self.dtype,
                           self.shape)
        return self._map(lambda x: fn(x, other))

    def __sub__(self, other):
        return self._bin(other, lambda a, b: a - b)

    def __add__(self, other):
        return self._bin(other, lambda a, b: a + b)

    def __radd__(self, other):
        return self._bin(other, lambda a, b: b + a)

    def __mul__(self, other):
        return self._bin(other, lambda a, b: a * b)

    def __rmul__(self, other):
        return self._bin(other, lambda a, b: b * a)

    def __le__(self, other):
        return self._bin(other, lambda a, b: a <= b)

    def __getitem__(self, s):
        return FakeArr(self.data[s], self.dtype)

    def reshape(self, shape):
        flat = self._flatten(self.data)
        return FakeArr(self._nest(flat, shape), self.dtype, shape)

    def astype(self, dtype):
        return FakeArr(copy.deepcopy(self.data), dtype, self.shape)

    @property
    def at(self):
        arr = self

        class _At:

            def __getitem__(self, ids):

                class _Set:

                    def set(self, pages):
                        out = copy.deepcopy(arr.data)
                        id_list = ids.data if isinstance(
                            ids, FakeArr) else list(ids)
                        p_list = pages.data if isinstance(
                            pages, FakeArr) else list(pages)
                        for pid, val in zip(id_list, p_list):
                            out[int(pid)] = copy.deepcopy(val)
                        return FakeArr(out, arr.dtype, arr.shape)

                return _Set()

        return _At()


def _make_fake_modules():
    """Shared stdlib fakes for numpy, jax, jax.numpy, and jax.random."""
    fake_np = types.ModuleType("numpy")
    fake_np.int64 = "int64"
    fake_np.float64 = "float64"
    fake_np.asarray = lambda x, dtype=None: (x if isinstance(
        x, FakeArr) else FakeArr(copy.deepcopy(x), dtype or "float64"))
    fake_np.abs = lambda x: x._map(abs)
    fake_np.isfinite = lambda x: x._map(math.isfinite)
    fake_np.all = lambda x: all(FakeArr._flatten(x.data))
    fake_np.sqrt = lambda x: (x._map(math.sqrt)
                              if isinstance(x, FakeArr) else math.sqrt(x))

    def _mean(x, axis=None, keepdims=False):
        del keepdims
        if axis is not None and x.ndim == 2:
            rows = [[sum(r) / len(r)] for r in x.data]
            return FakeArr(rows, x.dtype, (len(rows), 1))
        flat = FakeArr._flatten(x.data)
        return sum(flat) / len(flat)

    fake_np.mean = _mean
    fake_np.maximum = lambda floor, x: (x._map(lambda v: max(floor, v))
                                        if isinstance(x, FakeArr) else max(
                                            floor, x))

    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.float32 = "float32"
    fake_jnp.int32 = "int32"
    fake_jnp.integer = "integer"
    fake_jnp.floating = "floating"
    fake_jnp.bool_ = "bool"
    fake_jnp.dtype = lambda d: str(d)
    fake_jnp.issubdtype = lambda d, k: (
        (k == "integer" and "int" in str(d)) or
        (k == "floating" and "float" in str(d)))
    fake_jnp.asarray = lambda x, dtype=None: (x if isinstance(
        x, FakeArr) else FakeArr(list(x), dtype or "int32"))

    def _zeros(shape, dtype):
        total = 1
        for dim in shape:
            total *= dim
        return FakeArr([0.0] * total, dtype, (total, )).reshape(shape)

    fake_jnp.zeros = _zeros

    fake_rand = types.ModuleType("jax.random")
    fake_rand.PRNGKey = lambda s: (int(s), 0)
    fake_rand.split = lambda k: ((k[0], k[1] + 1), (k[0], k[1] + 101))
    fake_rand.fold_in = lambda k, pid: (k[0], k[1], int(pid))

    def _normal(k, shape, dtype):
        total = 1
        for dim in shape:
            total *= dim
        seed_val = sum((idx + 1) * v for idx, v in enumerate(k))
        vals = [((seed_val * 31 + j) % 97) / 10.0 for j in range(total)]
        return FakeArr(vals, dtype, (total, )).reshape(shape)

    fake_rand.normal = _normal

    fake_jax = types.ModuleType("jax")
    fake_jax.numpy = fake_jnp
    fake_jax.random = fake_rand
    fake_jax.jit = lambda fn, out_shardings=None: fn
    fake_jax.device_put = lambda x, sh: x
    fake_jax.vmap = lambda fn: (lambda ids: FakeArr(
        [fn(p).data for p in ids.data], "bfloat16"))
    fake_jax.lax = types.SimpleNamespace(scan=lambda *a, **k: (None, None))
    fake_jax.tree_util = types.SimpleNamespace(tree_leaves=lambda x: [x])

    return {
        "numpy": fake_np,
        "jax": fake_jax,
        "jax.numpy": fake_jnp,
        "jax.random": fake_rand,
    }


@contextlib.contextmanager
def harness_env(inst_dir, extra_mods=None):
    """Installs fake numpy/jax and `inst_dir` on sys.path, restoring on exit."""
    fakes = _make_fake_modules()
    if extra_mods:
        fakes.update(extra_mods)
    managed = tuple(
        dict.fromkeys(("numpy", "jax", "jax.numpy", "jax.random", "cells",
                       "incumbent", "bench", "test_accuracy") + tuple(fakes)))
    saved_path = list(sys.path)
    saved_mods = {m: sys.modules.get(m) for m in managed}
    sys.path.insert(0, inst_dir)
    for m in ("cells", "incumbent", "bench", "test_accuracy"):
        sys.modules.pop(m, None)
    sys.modules.update(fakes)
    try:
        yield fakes
    finally:
        sys.path[:] = saved_path
        for m, orig in saved_mods.items():
            if orig is None:
                sys.modules.pop(m, None)
            else:
                sys.modules[m] = orig


# ---- capture fixture fakes


class Device:

    def __init__(self, kind):
        self.type = kind


class Tensor:

    def __init__(self, data=None, dtype="torch.int32", shape=None, fake=False):
        del fake
        self.data = data if data is not None else []
        self.dtype = dtype
        self.device = Device("cpu")
        self.shape = tuple(shape) if shape is not None else self._shape(
            self.data)

    @staticmethod
    def _shape(data):
        shape = []
        while isinstance(data, list):
            shape.append(len(data))
            data = data[0] if data else None
        return shape

    def __getitem__(self, index):
        return Tensor(self.data[index], self.dtype)

    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

    def tolist(self):
        return copy.deepcopy(self.data)


class FakeTensor(Tensor):
    pass


PAGE = 16
POOL_PAGES = 64
MAX_SEQS = 8
PAGES_PER_SEQ = 4


# The served entry point the capture registers (a stand-in, never copied).
def rpa_entry(q,
              kv_cache,
              kv_lens,
              page_indices,
              cu_q_lens,
              distribution,
              *,
              sliding_window=None,
              sm_scale=1.0,
              soft_cap=None):
    del kv_cache, kv_lens, page_indices, cu_q_lens, distribution, sm_scale
    del sliding_window, soft_cap
    return q


def signature_args(tokens):
    return (FakeTensor(dtype="torch.bfloat16", shape=(tokens, 8, 128)),
            FakeTensor(dtype="torch.bfloat16",
                       shape=(POOL_PAGES, PAGE, 2, 128)),
            FakeTensor(shape=(MAX_SEQS, )),
            FakeTensor(shape=(MAX_SEQS, PAGES_PER_SEQ)),
            FakeTensor(shape=(MAX_SEQS + 1, )), FakeTensor(shape=(3, )))


class Batch:

    def __init__(self, req_ids, computed, table):
        self.req_ids = req_ids
        self.num_reqs = len(req_ids)
        self.num_computed_tokens_cpu = Tensor(computed + [0] * 4)
        self.block_table = [
            types.SimpleNamespace(get_cpu_tensor=lambda: table,
                                  block_size=PAGE)
        ]


def write_capture(out):
    """Runs the hook on fakes: registration, two buckets, five steps."""
    hook = load(HOOK, "kernel_capture_for_gen_test")
    meta_path = list(sys.meta_path)
    try:
        hook.install({
            "TPU_AGENT_KERNEL_CAPTURE": "pallas::rpa_kernel_.*",
            "TPU_AGENT_KERNEL_CAPTURE_DIR": out,
            "TPU_AGENT_KERNEL_CAPTURE_PER_BUCKET": "8",
        })
    finally:
        sys.meta_path[:] = meta_path
    torch_tpu = types.ModuleType("fake_torch_tpu_pallas")

    class Op:

        def __init__(self, fn):
            self.fn, self.fake = fn, None

        def register_fake(self, fn):
            self.fake = fn
            return fn

        def __call__(self, *a):
            return self.fn(*a)

    torch_tpu.jax_op = lambda name, fn, *a, **k: Op(fn)
    hook.hook_jax_op(torch_tpu)
    bound = functools.partial(rpa_entry, sliding_window=1024, sm_scale=0.125)
    op = torch_tpu.jax_op("pallas::rpa_kernel_0", bound)
    torch_tpu.jax_op("pallas::gmm_kernel", bound)  # not captured
    op.register_fake(lambda *args: args[0])
    for tokens in (16, 64):
        op._tpu_agent_op.fake(*signature_args(tokens))

    class Runner:
        num_tokens_paddings = [16, 32, 64]

        def __init__(self, batch):
            self.input_batch = batch

        def execute_model(self, so):
            return so.total_num_scheduled_tokens

    module = types.ModuleType("fake_runner")
    module.TPUModelRunner = Runner
    hook.hook_runner(module)

    def step(counts, computed, table):
        so = types.SimpleNamespace(total_num_scheduled_tokens=sum(
            counts.values()),
                                   num_scheduled_tokens=dict(counts))
        Runner(Batch(list(counts), computed, Tensor(table))).execute_model(so)

    # Prefill: a 40-token chunk after 8 tokens of context, plus one decode.
    step({"a": 40, "b": 1}, [8, 20], [[5, 9, 11, 0], [7, 12, 0, 0]])
    step({"a": 1, "b": 1}, [48, 21], [[5, 9, 11, 0], [7, 12, 0, 0]])
    step({
        "a": 1,
        "b": 1,
        "c": 1
    }, [52, 22, 2], [[5, 9, 11, 13], [7, 12, 0, 0], [30, 0, 0, 0]])
    step({"a": 1, "b": 1}, [60, 30], [[5, 9, 11, 13], [7, 12, 0, 0]])
    step({"a": 1, "b": 1}, [6, 3], [[2, 0, 0, 0], [4, 0, 0, 0]])
    hook._REC.write_manifest()
    return hook


class GeneratorTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp()
        cls.capture = os.path.join(cls.root, "capture")
        write_capture(cls.capture)
        cls.out = os.path.join(cls.root, "instruments")
        cls.result = gen.generate(
            cls.capture,
            "pallas::rpa_kernel_.*",
            cls.out,
            trace_names=[f"RPAd-p_{PAGE}-sw_1024", "RPAp-p_16-sw_1024"],
        )
        with open(os.path.join(cls.out, "capture_cells.json"),
                  encoding="utf-8") as f:
            cls.data = json.load(f)
        cls.cells_mod = load(os.path.join(cls.out, "cells.py"),
                             "generated_cells")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root)

    def cell(self, name):
        return next(c for c in self.cells_mod.load_cells() if c.name == name)

    def test_writes_every_file_and_they_parse(self):
        self.assertEqual(self.result["op"], "pallas::rpa_kernel_0")
        for name in gen.FILES + ("GENERATED.md", ):
            self.assertTrue(os.path.isfile(os.path.join(self.out, name)), name)
        for name in gen.TEMPLATE_FILES:
            with self.subTest(name), open(os.path.join(self.out, name),
                                          encoding="utf-8") as f:
                ast.parse(f.read())

    def test_generated_md_records_every_file_sha256(self):
        with open(os.path.join(self.out, "GENERATED.md"),
                  encoding="utf-8") as f:
            text = f.read()
        for name in gen.FILES:
            with open(os.path.join(self.out, name), "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
            self.assertIn(f"`{name}`: {digest}", text)
        self.assertIn(f"RPAd-p_{PAGE}-sw_1024", text)
        self.assertIn("TODO(tpu-pallas)", text)

    def test_one_real_step_per_phase(self):
        cells = {c["name"]: c for c in self.data["cells"]}
        self.assertEqual(
            set(cells),
            {"prefill", "decode_first", "decode_last", "ragged_decode"})
        self.assertEqual(cells["prefill"]["bucket"], 64)
        self.assertEqual(cells["prefill"]["signature_match"], "exact")
        self.assertEqual(cells["decode_first"]["source"]["summary"]["kv_max"],
                         7)
        self.assertEqual(cells["decode_last"]["source"]["summary"]["kv_max"],
                         61)
        self.assertEqual(
            cells["decode_first"]["signature"]["args"][0]["shape"],
            [16, 8, 128])
        self.assertTrue(cells["decode_last"]["production"])
        self.assertFalse(cells["ragged_decode"]["production"])

    def test_integer_metadata_is_verbatim(self):
        prefill = self.cell("prefill")
        self.assertEqual(prefill.metadata["query_lens"], [40, 1])
        self.assertEqual(prefill.metadata["kv_lens"], [48, 21])
        self.assertEqual(prefill.metadata["cu_q_lens"], [0, 40, 41])
        self.assertEqual(prefill.metadata["page_indices"],
                         [[5, 9, 11], [7, 12, 0]])
        self.assertEqual(prefill.metadata["block_size"], PAGE)
        last = self.cell("decode_last")
        self.assertEqual(last.metadata["page_indices"],
                         [[5, 9, 11, 13], [7, 12, 0, 0]])
        self.assertEqual(last.metadata["distribution"], [2, 2, 2])

    def test_roles_follow_the_parameter_names(self):
        self.assertEqual(
            self.cell("decode_last").roles, {
                "q": 0,
                "kv_cache": 1,
                "kv_lens": 2,
                "page_indices": 3,
                "cu_q_lens": 4,
                "distribution": 5
            })
        self.assertEqual(self.cell("decode_last").pool_pages, POOL_PAGES)

    def test_captured_cells_satisfy_the_invariants(self):
        for cell in self.cells_mod.load_cells():
            with self.subTest(cell.name):
                self.assertEqual(self.cells_mod.check_invariants(cell), [])

    def test_each_fault_changes_one_field_in_one_place(self):
        for cell in self.cells_mod.load_cells():
            before = copy.deepcopy(cell.metadata)
            faults = self.cells_mod.fault_classes(cell)
            self.assertIn("wrong_window", faults)
            for fault in faults:
                with self.subTest(cell=cell.name, fault=fault):
                    broken = self.cells_mod.inject(cell, fault)
                    self.assertEqual(cell.metadata, before)  # untouched
                    changed = [
                        k for k in before if broken.metadata[k] != before[k]
                    ]
                    if fault == "wrong_window":
                        self.assertEqual(changed, [])
                        fw = broken.overrides["sliding_window"]
                        kv_max = max(cell.metadata["kv_lens"])
                        self.assertGreaterEqual(fw, 1)
                        self.assertLess(fw, kv_max)
                        self.assertNotEqual(fw, 1024)
                        continue
                    self.assertEqual(len(changed), 1, changed)
                    field = changed[0]
                    diffs = sum(
                        a != b
                        for a, b in zip(broken.metadata[field], before[field]))
                    self.assertEqual(diffs, 1)

    def test_page_fault_stays_inside_the_pool(self):
        cell = self.cell("decode_last")
        broken = self.cells_mod.inject(cell, "page_id_plus_one")
        self.assertEqual(self.cells_mod.check_invariants(broken), [])
        # decode_last has kv_lens=[61, 31], block_size=16 -> last active page
        # is index 3 (tokens 48..60), never masked out by a sliding window.
        self.assertEqual(broken.metadata["page_indices"][0][0],
                         cell.metadata["page_indices"][0][0])
        self.assertNotEqual(broken.metadata["page_indices"][0][3],
                            cell.metadata["page_indices"][0][3])

    def test_the_incumbent_is_imported_never_copied(self):
        reg_fn = self.data["registration"]["fn"]
        self.assertEqual(reg_fn["module"], rpa_entry.__module__)
        self.assertEqual(reg_fn["qualname"], "rpa_entry")
        self.assertEqual(reg_fn["keywords"], {
            "sliding_window": 1024,
            "sm_scale": 0.125
        })
        with open(os.path.join(self.out, "incumbent.py"),
                  encoding="utf-8") as f:
            self.assertIn('importlib.import_module(fn["module"])', f.read())
        for name in os.listdir(self.out):
            path = os.path.join(self.out, name)
            if os.path.isfile(path):
                with open(path, encoding="utf-8") as f:
                    self.assertNotIn("def rpa_entry", f.read(), name)

    def test_arm0_incumbent_binds_static_kwargs_and_preserves_override_types(
            self):
        recorded = []
        fake_mod = types.ModuleType(rpa_entry.__module__)

        def recording_entry(*args, **kwargs):
            recorded.append((args, kwargs))
            return "ok"

        fake_mod.rpa_entry = recording_entry
        with harness_env(self.out, extra_mods={rpa_entry.__module__:
                                               fake_mod}):
            cells_mod = importlib.import_module("cells")
            inc = load(os.path.join(self.out, "incumbent.py"),
                       "generated_arm0_inc")
            cell = next(c for c in cells_mod.load_cells()
                        if c.name == "decode_last")

            self.assertEqual(inc.incumbent(cell), "ok")
            fn_a, _ = inc.build(
                cell,
                block=8,
                tuning={
                    "bq": 16,
                    "bkv": 128
                },
                dims=[1, 2],
            )
            fn_b, _ = inc.build(
                cell,
                block=8,
                tuning={
                    "bq": 16,
                    "bkv": 128
                },
                dims=[1, 2],
            )
            self.assertIs(fn_a, fn_b)
            self.assertEqual(
                inc.incumbent(
                    cell,
                    block=8,
                    tuning={
                        "bq": 16,
                        "bkv": 128
                    },
                    dims=[1, 2],
                ),
                "ok",
            )
            fault_cell = cells_mod.inject(cell, "wrong_window")
            self.assertEqual(inc.incumbent(fault_cell), "ok")

        self.assertEqual(len(recorded), 3)
        args0, kwargs0 = recorded[0]
        self.assertGreater(len(args0), 0)
        self.assertEqual(kwargs0, {"sliding_window": 1024, "sm_scale": 0.125})

        _, kwargs1 = recorded[1]
        self.assertEqual(kwargs1["sliding_window"], 1024)
        self.assertEqual(kwargs1["sm_scale"], 0.125)
        self.assertEqual(kwargs1["block"], 8)
        self.assertIsInstance(kwargs1["tuning"], dict)
        self.assertEqual(kwargs1["tuning"], {"bq": 16, "bkv": 128})
        self.assertIsInstance(kwargs1["dims"], list)
        self.assertEqual(kwargs1["dims"], [1, 2])

        _, kwargs2 = recorded[2]
        self.assertEqual(kwargs2["sliding_window"],
                         fault_cell.overrides["sliding_window"])
        self.assertNotEqual(kwargs2["sliding_window"], 1024)
        self.assertEqual(kwargs2["sm_scale"], 0.125)

    def test_what_cannot_be_known_is_a_todo_not_a_guess(self):
        self.assertEqual(self.data["kv_shape"], [64, 16, 2, 128])
        with harness_env(self.out):
            acc = load(os.path.join(self.out, "test_accuracy.py"),
                       "generated_todo_acc")
            with self.assertRaisesRegex(
                    NotImplementedError,
                    r"TODO\(tpu-pallas\): implement gather_kv.*\[64, 16, 2, 128\]"
            ):
                acc.gather_kv(None, None, None, None)
        with open(os.path.join(self.out, "incumbent.py"),
                  encoding="utf-8") as f:
            self.assertIn("TODO(tpu-pallas): return the identity override",
                          f.read())

    def test_the_name_regex_reads_escaped_backend_configs(self):
        with harness_env(self.out):
            inc = load(os.path.join(self.out, "incumbent.py"),
                       "generated_regex_inc")
        regex = inc._NAME
        hlo = ('custom_call_target="tpu_custom_call", backend_config='
               '"{\\"custom_call_config\\": {\\"kernel_name\\": '
               '\\"RPAd-p_16-sw_1024\\"}}"')
        self.assertEqual(regex.findall(hlo), ["RPAd-p_16-sw_1024"])
        self.assertEqual(regex.findall('"kernel_name": "K2"'), ["K2"])
        mlir = (r'backend_config = "{\22custom_call_config\22: '
                r'{\22kernel_name\22: \22RPAd-mlir\22}}"')
        self.assertEqual(regex.findall(mlir), ["RPAd-mlir"])

    def test_wrong_window_omitted_when_kv_max_is_one(self):
        cell = self.cells_mod.Cell({
            **self.data["cells"][0],
            "metadata": {
                **self.data["cells"][0]["metadata"],
                "kv_lens": [1],
                "query_lens": [1],
                "cu_q_lens": [0, 1],
            },
        })
        self.assertNotIn("wrong_window", self.cells_mod.fault_classes(cell))

    def test_runner_cpu_metadata_slices_to_num_reqs(self):
        arrays = {
            "query_lens": {
                "shape": [2],
                "data": [1, 1]
            },
            "runner.seq_lens_cpu": {
                "shape": [8],
                "data": [19, 11, 99, 99, 0, 0, 0, 0]
            },
            "runner.query_start_loc_cpu": {
                "shape": [9],
                "data": [0, 1, 2, 99, 99, 0, 0, 0, 0]
            },
            "runner._request_distribution_cpu": {
                "shape": [3],
                "data": [2, 2, 2]
            },
            "block_table.g0": {
                "shape": [2, 2],
                "full_columns": 4,
                "block_size": 16,
                "data": [5, 9, 7, 0],
            },
        }
        meta, sources = gen.paged_metadata(arrays, num_reqs=2, kv_group=0)
        self.assertEqual(meta["kv_lens"], [19, 11])
        self.assertEqual(meta["cu_q_lens"], [0, 1, 2])
        self.assertEqual(meta["distribution"], [2, 2, 2])
        self.assertEqual(meta["page_indices_cols"], 4)
        self.assertEqual(sources["kv_lens"], "runner.seq_lens_cpu")
        self.assertEqual(sources["cu_q_lens"], "runner.query_start_loc_cpu")
        self.assertEqual(sources["distribution"],
                         "runner._request_distribution_cpu")

    def test_generated_cells_decode_padded_1d_and_page_fault_pool(self):
        # Test decode() including non-tuple PartitionSpec (__pspec__).
        self.assertEqual(
            self.cells_mod.decode({"__tuple__": [1, {
                "__float__": 2.5
            }]}), (1, 2.5))
        self.assertEqual(self.cells_mod.decode({"__pspec__": ["model", None]}),
                         ("model", None))

        # Build from `prefill` (cells[0]), whose rows [[5, 9, 11], [7, 12, 0]]
        # are trimmed to width 3 (< PAGES_PER_SEQ=4), so 1D page_indices row 1
        # only lands at index PAGES_PER_SEQ when row_width is passed through.
        raw_cell = copy.deepcopy(self.data["cells"][0])
        self.assertEqual(len(raw_cell["metadata"]["page_indices"][0]), 3)
        raw_cell["signature"]["args"][0]["shape"] = [4, 2, 4]
        raw_cell["signature"]["args"][1]["shape"] = [16, 2, 1, 2]
        raw_cell["signature"]["args"][3]["shape"] = [MAX_SEQS * PAGES_PER_SEQ]
        raw_cell["metadata"]["page_indices_cols"] = PAGES_PER_SEQ
        clean_cell = self.cells_mod.Cell(raw_cell)
        broken_cell = self.cells_mod.inject(clean_cell, "page_id_plus_one")

        raw_no_cols = copy.deepcopy(raw_cell)
        raw_no_cols["metadata"].pop("page_indices_cols", None)
        fallback_cell = self.cells_mod.Cell(raw_no_cols)

        with harness_env(self.out) as fakes:
            arr_1d = self.cells_mod._padded([[5, 9], [7, 0]], (32, ),
                                            0,
                                            fakes["numpy"],
                                            row_width=4)
            self.assertEqual(arr_1d.shape, (32, ))
            self.assertEqual(arr_1d.data[:8], [5, 9, 0, 0, 7, 0, 0, 0])
            self.assertEqual(arr_1d.data[8:], [0] * 24)

            clean_args = self.cells_mod.build_inputs(clean_cell)
            broken_args = self.cells_mod.build_inputs(broken_cell)
            fallback_args = self.cells_mod.build_inputs(fallback_cell)

        self.assertEqual(clean_args[3].data[PAGES_PER_SEQ:PAGES_PER_SEQ + 2],
                         [7, 12])
        self.assertEqual(
            fallback_args[3].data[PAGES_PER_SEQ:PAGES_PER_SEQ + 2], [7, 12])
        clean_kv, broken_kv = clean_args[1].data, broken_args[1].data
        old_pid = clean_cell.metadata["page_indices"][0][2]
        new_pid = broken_cell.metadata["page_indices"][0][2]
        self.assertNotEqual(old_pid, new_pid)
        self.assertNotEqual(clean_kv[old_pid], broken_kv[new_pid])
        self.assertEqual(clean_kv[9], broken_kv[9])

    def test_generic_family_and_rms_scaled_tolerances(self):
        # Verify duplicate-leading-dimension dedup in build_cells().
        doc = gen.load_capture(self.capture)
        doc["signatures"].append(copy.deepcopy(doc["signatures"][0]))
        _, _, gbuilt, _ = gen.build_cells(doc, self.capture,
                                          re.compile("pallas::rpa_kernel_0"),
                                          "generic", 0)
        gnames = [c["name"] for c in gbuilt]
        self.assertEqual(len(gnames), len(set(gnames)))
        self.assertEqual(gnames, ["bucket_16", "bucket_64", "bucket_16_2"])

        out_gen = os.path.join(self.root, "generic_inst")
        gen.generate(self.capture,
                     "pallas::rpa_kernel_0",
                     out_gen,
                     family="generic")
        with open(os.path.join(out_gen, "capture_cells.json"),
                  encoding="utf-8") as f:
            gdata = json.load(f)
        self.assertTrue(
            any("test_accuracy.oracle" in t for t in gdata["todos"]))
        self.assertEqual([c["name"] for c in gdata["cells"]],
                         ["bucket_16", "bucket_64"])

        with harness_env(out_gen) as fakes:
            acc = load(os.path.join(out_gen, "test_accuracy.py"),
                       "generated_generic_acc")
            gcells = sys.modules["cells"].load_cells()
            # Small-magnitude output (rms ~ 0.008, like kv_len=4005 attention):
            want = [[0.008, -0.008, 0.008, -0.008]]
            atol, rtol = acc.cell_tolerances(fakes["numpy"].asarray(want))
            self.assertAlmostEqual(atol.data[0][0], 2e-2 * 0.008)
            self.assertEqual(rtol, acc.RTOL)
            # Zero output hits ATOL_FLOOR.
            zero_atol, _ = acc.cell_tolerances(fakes["numpy"].asarray(
                [[0.0, 0.0]]))
            self.assertEqual(zero_atol.data[0][0], acc.ATOL_FLOOR)

            bf16_ok = [[0.00806, -0.00794, 0.00805, -0.00804]]
            all_zero = [[0.0, 0.0, 0.0, 0.0]]
            kv_fault = [[0.0084, -0.008, 0.008, -0.008]]  # 5% RMS shift
            acc.oracle = lambda cell, inputs: want
            self.assertTrue(acc.check(gcells[0], bf16_ok, inputs=[]))
            self.assertFalse(acc.check(gcells[0], all_zero, inputs=[]))
            self.assertFalse(acc.check(gcells[0], kv_fault, inputs=[]))
            self.assertFalse(
                acc.check(gcells[0], [[float("nan"), 0.0, 0.0, 0.0]],
                          inputs=[]))

    def test_generated_incumbent_lowered_kernel_names_fallbacks(self):
        """Tests _lower_text retry, compiled-HLO extraction, and trace_names fallback."""
        debug_info_calls = []

        class CompiledHloOnly:

            def as_text(self, debug_info=False):
                debug_info_calls.append(debug_info)
                return "module { func.func @main() {} }"

            def compile(self):
                return types.SimpleNamespace(as_text=lambda: (
                    '%RPAd-hlo-only.3 = (bf16[8,128]{1,0}) '
                    'custom-call(bf16[8,128]{1,0} %p0), '
                    'custom_call_target="tpu_custom_call"\n'
                    '%RPAp-hlo-only.1 = (bf16[8,128]{1,0}) '
                    'custom-call(bf16[8,128]{1,0} %p0), '
                    'custom_call_target="tpu_custom_call"\n'
                    '%ignored = f32[4]{0} custom-call(f32[4]{0} %p1), '
                    'custom_call_target="OtherCall"\n'))

        class CompiledKernelName:

            def as_text(self, debug_info=False):
                del debug_info
                return "module { func.func @main() {} }"

            def compile(self):
                return types.SimpleNamespace(
                    as_text=lambda:
                    'custom_call_target="tpu_custom_call", backend_config='
                    '"{\\"kernel_name\\": \\"RPAd-compiled-name\\"}"')

        retry_calls = []

        class NoDebugInfoKwarg:

            def as_text(self):
                retry_calls.append("called")
                return (r'backend_config = "{\22custom_call_config\22: '
                        r'{\22kernel_name\22: \22RPAd-retry\22}}"')

            def compile(self):
                raise AssertionError(
                    "compile() should not run when lowered text has name")

        class TraceNamesSubstringOnly:

            def as_text(self, debug_info=False):
                del debug_info
                return f"// opaque dump mentioning RPAd-p_{PAGE}-sw_1024 only"

            def compile(self):
                return types.SimpleNamespace(as_text=lambda: "ENTRY main {}")

        active_lowered = [None]
        with harness_env(self.out) as fakes:
            fakes["jax"].jit = lambda fn: types.SimpleNamespace(
                lower=lambda *a: active_lowered[0])
            inc = load(os.path.join(self.out, "incumbent.py"),
                       "generated_incumbent_g1_test")
            inc.build = lambda cell, **kw: (lambda *a: None, [])
            cells_mod = sys.modules["cells"]
            cell = next(c for c in cells_mod.load_cells()
                        if c.name == "decode_last")

            # Clear trace_names so CompiledHloOnly exercises _HLO_CUSTOM_CALL.
            saved_trace_names = list(cells_mod.capture()["trace_names"])
            cells_mod.capture()["trace_names"] = []
            try:
                active_lowered[0] = CompiledHloOnly()
                self.assertEqual(inc.lowered_kernel_names(cell),
                                 ["RPAd-hlo-only", "RPAp-hlo-only"])
                self.assertEqual(debug_info_calls, [True])

                active_lowered[0] = CompiledKernelName()
                self.assertEqual(inc.lowered_kernel_names(cell),
                                 ["RPAd-compiled-name"])

                active_lowered[0] = NoDebugInfoKwarg()
                self.assertEqual(inc.lowered_kernel_names(cell),
                                 ["RPAd-retry"])
                self.assertEqual(retry_calls, ["called"])
            finally:
                cells_mod.capture()["trace_names"] = saved_trace_names

            # With non-empty trace_names and no kernel_name/custom-call,
            # last-resort substring matching finds the expected trace name.
            active_lowered[0] = TraceNamesSubstringOnly()
            self.assertEqual(inc.lowered_kernel_names(cell),
                             [f"RPAd-p_{PAGE}-sw_1024"])

    def test_generated_bench_m2_compiled_hlo_and_hoist_ratio_checks(self):
        """Verifies compiled-HLO custom-call assertions and M-sweep hoist checks."""

        class FakeUnit:

            def __init__(self, compiled_hlo):
                self._hlo = compiled_hlo

            def lower(self, zero):
                del zero
                return self

            def compile(self):
                return self

            def as_text(self):
                return self._hlo

            def __call__(self, zero):
                del zero
                return types.SimpleNamespace(block_until_ready=lambda: None)

        seen_overrides = []
        fake_inc = types.ModuleType("incumbent")
        fake_inc.build = lambda cell, **kw: (
            (lambda *a: a),
            [types.SimpleNamespace(size=4, dtype="bfloat16")],
        )

        def _cc(cell, **kw):
            del cell
            seen_overrides.append(dict(kw))
            return 1

        fake_inc.custom_call_count = _cc

        with harness_env(self.out, extra_mods={"incumbent": fake_inc}):
            bench = load(os.path.join(self.out, "bench.py"),
                         "generated_bench_m2_test")
            cell = self.cell("decode_last")

            # 1) Dropped tpu_custom_call in compiled HLO -> AssertionError.
            bench._chained = lambda fn, inputs, m: FakeUnit("ENTRY main {}")
            with self.assertRaisesRegex(AssertionError, "tpu_custom_call"):
                bench.compile_cell(cell, block=8)
            self.assertEqual(seen_overrides[-1], {"block": 8})

            # 2) Loop eliminated without unrolling M calls -> AssertionError.
            bench._chained = lambda fn, inputs, m: FakeUnit(
                'ENTRY main { %c = custom-call(), custom_call_target="tpu_custom_call" }'
            )
            with self.assertRaisesRegex(AssertionError, "eliminated the scan"):
                bench.compile_cell(cell)

            # 3) Compiled HLO keeps while + tpu_custom_call -> passes.
            valid_hlo = (
                'ENTRY main { %w = while(), body=b } '
                'b { %c = custom-call(), custom_call_target="tpu_custom_call" }'
            )
            bench._chained = lambda fn, inputs, m: FakeUnit(valid_hlo)
            units, _ = bench.compile_cell(cell)
            self.assertEqual(sorted(units), list(bench.M_SWEEP))

            # 4) Flat timings across M_SWEEP + M_EXTEND -> RuntimeError.
            ticks = iter([i * 1e-4 for i in range(400)])
            orig_pc = bench.time.perf_counter
            bench.time.perf_counter = lambda: next(ticks)
            try:
                with self.assertRaisesRegex(RuntimeError, "hoist suspected"):
                    bench.time_per_call_us(cell, units=units)
            finally:
                bench.time.perf_counter = orig_pc

            # 4b) Fast microsecond kernel masked by 100us dispatch at M<=8:
            # extends to M_EXTEND and recovers the true 1us/call slope.
            orig_measure = bench._measure_unit_us
            seen_m = []

            def _fake_measure(u):
                m_val = getattr(u, "_m", 1)
                seen_m.append(m_val)
                return 100.0 + m_val * 1.0

            def _make_unit_for_m(fn, inputs, m):
                del fn, inputs
                u = FakeUnit(valid_hlo)
                u._m = m
                return u

            bench._chained = _make_unit_for_m
            units_m, _ = bench.compile_cell(cell)
            bench._measure_unit_us = _fake_measure
            try:
                us_fast = bench.time_per_call_us(cell, units=units_m)
                self.assertAlmostEqual(us_fast, 1.0, places=2)
                self.assertIn(32, seen_m)
            finally:
                bench._measure_unit_us = orig_measure

            # 5) Linearly scaling timings -> returns positive slope.
            linear_ts = []
            t = 0.0
            for m in bench.M_SWEEP:
                for _ in range(bench.REPS + 1):
                    linear_ts.append(t)
                    t += m * 10e-6
                    linear_ts.append(t)
            it = iter(linear_ts)
            bench.time.perf_counter = lambda: next(it)
            try:
                us = bench.time_per_call_us(cell, units=units)
                self.assertAlmostEqual(us, 10.0, places=3)
            finally:
                bench.time.perf_counter = orig_pc


class ExitTest(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.capture = os.path.join(self.root, "capture")
        write_capture(self.capture)

    def run_gen(self, *args):
        return subprocess.run(
            [sys.executable, SCRIPT, "--capture", self.capture, *args],
            capture_output=True,
            text=True,
            check=False)

    def test_no_captured_op_is_exit_3(self):
        done = self.run_gen("--ops", "pallas::mla.*", "--out",
                            os.path.join(self.root, "o"))
        self.assertEqual(done.returncode, 3)
        self.assertIn("pallas::rpa_kernel_0", done.stderr)

    def test_multiple_matched_ops_is_exit_3(self):
        (pdir, ) = gen.process_dirs(self.capture)
        for fname in ("registrations.jsonl", "signatures.jsonl"):
            path = os.path.join(pdir, fname)
            with open(path, encoding="utf-8") as f:
                first = json.loads(f.readline())
            first["op"] = "pallas::rpa_kernel_1"
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(first) + "\n")
        done = self.run_gen("--ops", "pallas::rpa_kernel_.*", "--out",
                            os.path.join(self.root, "multi"))
        self.assertEqual(done.returncode, 3)
        self.assertIn("matched multiple ops", done.stderr)

    def test_a_non_empty_out_needs_force(self):
        out = os.path.join(self.root, "o")
        os.makedirs(out)
        with open(os.path.join(out, "keep"), "w", encoding="utf-8") as f:
            f.write("x")
        args = ("--ops", "pallas::rpa_kernel_0", "--out", out)
        self.assertEqual(self.run_gen(*args).returncode, 4)
        self.assertEqual(self.run_gen(*args, "--force").returncode, 0)

    def test_usage(self):
        self.assertEqual(
            self.run_gen("--ops", "(", "--out", "o").returncode, 2)
        done = subprocess.run([
            sys.executable, SCRIPT, "--capture",
            os.path.join(self.root, "nope"), "--ops", "x", "--out", "o"
        ],
                              capture_output=True,
                              text=True,
                              check=False)
        self.assertEqual(done.returncode, 2)

    def test_corrupt_runner_blob_exits_1(self):
        # Corrupting a runner blob raises inside generate() and exits 1 (not 2).
        (pdir, ) = gen.process_dirs(self.capture)
        with open(os.path.join(pdir, "runner_steps.jsonl"),
                  encoding="utf-8") as f:
            for line in f:
                rel = json.loads(line).get("arrays")
                if rel:
                    with open(os.path.join(pdir, rel), "wb") as bf:
                        bf.write(b"not a valid gzip blob")
        done = self.run_gen("--ops", "pallas::rpa_kernel_0", "--out",
                            os.path.join(self.root, "corrupt"))
        self.assertEqual(done.returncode, 1)


if __name__ == "__main__":
    unittest.main()
