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
"""Tests for kernel_capture.py: the patch side and the hook, on CPU fakes.

No torch, jax or plugin is needed. The fakes keep only what the hook reads:
a `jax_op` that returns an op with `register_fake`, tensors with
shape/dtype/device/tolist, and a runner with an input batch and a scheduler
output.
"""

import ast
import contextlib
import functools
import gzip
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "kernel_capture.py")
APPLIER = os.path.join(HERE, "apply_vllm_patch.sh")


def load_hook():
    """A fresh copy of the module, so module state never leaks across tests."""
    spec = importlib.util.spec_from_file_location("kernel_capture_under_test",
                                                  SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---- fakes


class Device:

    def __init__(self, kind):
        self.type = kind


class Tensor:
    """A host or device tensor: nested-list data, shape, dtype, device."""

    def __init__(self, data, dtype="torch.int32", device="cpu", shape=None):
        self.data = data
        self.dtype = dtype
        self.device = Device(device)
        self.shape = tuple(shape) if shape is not None else self._shape(data)

    @staticmethod
    def _shape(data):
        shape = []
        while isinstance(data, list):
            shape.append(len(data))
            data = data[0] if data else None
        return shape

    def __getitem__(self, index):
        return Tensor(self.data[index], self.dtype, self.device.type)

    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

    def tolist(self):
        return json.loads(json.dumps(self.data))

    def detach(self):
        return self

    def cpu(self):
        return Tensor(self.data, self.dtype, "cpu", self.shape)

    def reshape(self, *_):
        flat = self.data
        while flat and isinstance(flat[0], list):
            flat = [i for row in flat for i in row]
        return Tensor(flat, self.dtype, self.device.type)


class FakeTensor(Tensor):
    """Named like torch's: shapes only, never values."""


class SymInt:

    def __init__(self, expr, hint):
        self.node = types.SimpleNamespace(hint=hint)
        self.expr = expr

    def __str__(self):
        return self.expr

    def __int__(self):
        raise AssertionError("int() on a symbolic size adds a guard")


class FakeOp:
    """What jax_op returns: callable, with register_fake and other attrs."""

    def __init__(self, fn):
        self.fn = fn
        self.fake = None
        self.calls = 0
        self.default = "overload"

    def register_fake(self, fn):
        self.fake = fn
        return fn

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.fn(*args, **kwargs)


def make_pallas_module():
    module = types.ModuleType("fake_torch_tpu_pallas")

    def jax_op(op_name,
               fn=None,
               donate_argnums=(),
               mesh=None,
               input_partition_specs=None):
        del op_name, donate_argnums, mesh, input_partition_specs
        if fn is None:
            return lambda target: FakeOp(target)
        return FakeOp(fn)

    module.jax_op = jax_op
    return module


class Mesh:
    axis_names = ("data", "model")
    shape = {"data": 1, "model": 4}
    devices = [[0, 1, 2, 3]]


# The plugin side: an RPA-like entry point.
def rpa_entry(q,
              kv_lens,
              page_indices,
              *,
              sliding_window=None,
              sm_scale=1.0,
              mesh=None):
    del kv_lens, page_indices, sliding_window, sm_scale, mesh
    return q


class Batch:

    def __init__(self, req_ids, computed, tables):
        self.req_ids = req_ids
        self.num_reqs = len(req_ids)
        self.num_computed_tokens_cpu = Tensor(computed + [0] * 4)
        self.block_table = [
            types.SimpleNamespace(get_cpu_tensor=lambda t=t: t, block_size=16)
            for t in tables
        ]


def runner_class():
    """A fresh runner class: hook_runner patches the class, once per process."""

    class Runner:
        num_tokens_paddings = [16, 32, 64, 128]

        def __init__(self, batch, device_table=False):
            self.input_batch = batch
            self.block_table_cpu = batch.block_table[0].get_cpu_tensor()
            self.seq_lens_cpu = Tensor([5, 9, 0, 0],
                                       device="tpu" if device_table else "cpu")
            self.outputs = []

        def execute_model(self, scheduler_output):
            self.outputs.append(scheduler_output.total_num_scheduled_tokens)
            return f"step-{len(self.outputs)}"

    return Runner


def sched(counts):
    return types.SimpleNamespace(total_num_scheduled_tokens=sum(
        counts.values()),
                                 num_scheduled_tokens=dict(counts))


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_blob(directory, rel):
    with gzip.open(os.path.join(directory, rel), "rt", encoding="utf-8") as f:
        return json.load(f)


# ---- the patch side


class PatchTest(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)

    def make_plugin(self,
                    init='"""The plugin."""\nfrom __future__ import'
                    ' annotations\n\nimport os\n\nVERSION = 1\n'):
        os.makedirs(os.path.join(self.root, "vllm_torchtpu"), exist_ok=True)
        if init is not None:
            with open(os.path.join(self.root, "vllm_torchtpu", "__init__.py"),
                      "w",
                      encoding="utf-8") as f:
                f.write(init)

    def run_patch(self, *args, env=None):
        return subprocess.run([sys.executable, SCRIPT, *args],
                              capture_output=True,
                              text=True,
                              check=False,
                              env=env)

    def read(self, rel):
        with open(os.path.join(self.root, "vllm_torchtpu", rel),
                  encoding="utf-8") as f:
            return f.read()

    def snapshot(self):
        out = {}
        for dirpath, _, names in os.walk(self.root):
            for name in names:
                path = os.path.join(dirpath, name)
                with open(path, encoding="utf-8") as f:
                    out[os.path.relpath(path, self.root)] = f.read()
        return out

    def test_applies_after_the_docstring_and_future_imports_then_is_idempotent(
            self):
        self.make_plugin()
        done = self.run_patch(self.root)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("vllm patch applied: kernel_capture.py", done.stdout)
        init = self.read("__init__.py")
        ast.parse(init)
        self.assertLess(init.index("from __future__"), init.index("# >>>"))
        self.assertLess(init.index("# <<<"), init.index("import os\n"))
        self.assertIn('environ.get("TPU_AGENT_KERNEL_CAPTURE")', init)
        with open(SCRIPT, encoding="utf-8") as f:
            self.assertEqual(self.read("_tpu_agent_kernel_capture.py"),
                             f.read())
        before = self.snapshot()
        again = self.run_patch(self.root)
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertIn("vllm patch already applied", again.stdout)
        self.assertEqual(self.snapshot(), before)

    def test_an_older_block_is_replaced_not_duplicated(self):
        hook = load_hook()
        self.make_plugin(hook.BEGIN + ": old\nprint('old')\n" + hook.END +
                         "\nVERSION = 1\n")
        done = self.run_patch(self.root)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("gated-import: updated", done.stdout)
        init = self.read("__init__.py")
        self.assertEqual(init.count(hook.BEGIN), 1)
        self.assertNotIn("print('old')", init)
        self.assertTrue(init.endswith("VERSION = 1\n"))

    def test_empty_init_is_patched(self):
        self.make_plugin("")
        self.assertEqual(self.run_patch(self.root).returncode, 0)
        ast.parse(self.read("__init__.py"))

    def test_namespace_package_does_not_apply_and_writes_nothing(self):
        self.make_plugin(init=None)
        before = self.snapshot()
        done = self.run_patch(self.root)
        self.assertEqual(done.returncode, 4)
        self.assertIn("vllm patch does not apply", done.stderr)
        self.assertEqual(self.snapshot(), before)

    def test_usage_and_missing_plugin(self):
        self.assertEqual(self.run_patch(self.root).returncode, 3)
        self.assertEqual(self.run_patch("a", "b").returncode, 2)

    def test_the_import_is_gated_on_the_environment(self):
        """Unset, the hook module is never imported: the plugin is as it was."""
        self.make_plugin("")
        self.assertEqual(self.run_patch(self.root).returncode, 0)
        probe = (
            "import sys, vllm_torchtpu;"
            " m = sys.modules.get('vllm_torchtpu._tpu_agent_kernel_capture');"
            " print('hook', m is not None,"
            " getattr(m, '_INSTALLED', None))")
        base = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("TPU_AGENT_KERNEL_CAPTURE")
        }
        base["PYTHONPATH"] = self.root
        off = subprocess.run([sys.executable, "-c", probe],
                             env=base,
                             capture_output=True,
                             text=True,
                             check=False)
        self.assertEqual(off.returncode, 0, off.stderr)
        self.assertIn("hook False None", off.stdout)
        self.assertEqual(off.stderr, "")
        on = subprocess.run([sys.executable, "-c", probe],
                            env=dict(base,
                                     TPU_AGENT_KERNEL_CAPTURE="pallas::rpa.*",
                                     TPU_AGENT_KERNEL_CAPTURE_DIR=os.path.join(
                                         self.root, "cap")),
                            capture_output=True,
                            text=True,
                            check=False)
        self.assertEqual(on.returncode, 0, on.stderr)
        self.assertIn("hook True True", on.stdout)
        self.assertIn("[kernel-capture] on:", on.stderr)
        # Nothing recorded yet, so nothing is written.
        self.assertFalse(os.path.exists(os.path.join(self.root, "cap")))

    def test_applier_runs_the_patch_script(self):
        self.make_plugin()
        inputs = os.path.join(self.root, "inputs")
        os.makedirs(inputs)
        shutil.copy(SCRIPT, inputs)
        shutil.copy(APPLIER, inputs)
        env = dict(os.environ,
                   TPU_AGENT_SUITE_PYTHON=sys.executable,
                   PYTHONPATH=self.root)
        for expected in ("vllm patch applied", "vllm patch already applied"):
            done = subprocess.run([
                "bash",
                os.path.join(inputs, "apply_vllm_patch.sh"),
                "kernel_capture.py"
            ],
                                  cwd=inputs,
                                  capture_output=True,
                                  text=True,
                                  env=env,
                                  check=False)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn(expected, done.stdout)
        self.assertIn("kernel_capture.py",
                      self.read(".tpu_agent_suite_patches"))


# ---- the hook side


class HookTest(unittest.TestCase):

    def setUp(self):
        self.out = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.out)
        self.hook = load_hook()
        self.env = {
            "TPU_AGENT_KERNEL_CAPTURE": "pallas::rpa_kernel_.*",
            "TPU_AGENT_KERNEL_CAPTURE_DIR": self.out,
        }

    def start(self, **extra):
        meta_path = list(sys.meta_path)
        self.addCleanup(
            lambda: sys.meta_path.__setitem__(slice(None), meta_path))
        self.assertTrue(self.hook.install(dict(self.env, **extra)))
        return self.hook._REC

    def capture_dir(self):
        (sub, ) = os.listdir(self.out)
        return os.path.join(self.out, sub)

    def test_unset_or_off_is_a_no_op(self):
        meta_path = list(sys.meta_path)
        for env in ({}, {
                "TPU_AGENT_KERNEL_CAPTURE": "0"
        }, {
                "TPU_AGENT_KERNEL_CAPTURE": " "
        }):
            with self.subTest(env=env):
                hook = load_hook()
                self.assertFalse(hook.install(env))
                self.assertIsNone(hook._REC)
        self.assertEqual(sys.meta_path, meta_path)

    def test_a_bad_pattern_turns_capture_off(self):
        self.assertFalse(self.hook.install({"TPU_AGENT_KERNEL_CAPTURE": "("}))
        self.assertIsNone(self.hook._REC)

    def test_install_is_idempotent(self):
        self.start()
        self.assertTrue(self.hook.install(self.env))
        self.assertEqual(
            sum(isinstance(f, self.hook.PostImport) for f in sys.meta_path), 1)

    def test_registration_signature_and_passthrough(self):
        rec = self.start()
        module = make_pallas_module()
        self.hook.hook_jax_op(module)
        bound = functools.partial(rpa_entry,
                                  sliding_window=1024,
                                  sm_scale=0.125,
                                  mesh=Mesh())
        other = module.jax_op("pallas::gmm", bound)
        self.assertIsInstance(other, FakeOp)  # not matched: the op itself
        op = module.jax_op("pallas::rpa_kernel_0", bound, (3, ), Mesh())
        self.assertIsInstance(op, self.hook.CapturedOp)
        self.assertEqual(op.default, "overload")  # attributes pass through

        def fake(q, kv_lens, page_indices):
            return ("fake", q.shape)

        self.assertIs(op.register_fake(fake).__wrapped__, fake)
        traced = (FakeTensor([],
                             "torch.bfloat16",
                             shape=(SymInt("s0", 64), 8, 128)),
                  FakeTensor([], shape=(16, )), FakeTensor([], shape=(16, 4)))
        for _ in range(3):  # the same bucket traced again is one record
            self.assertEqual(op._tpu_agent_op.fake(*traced),
                             ("fake", traced[0].shape))
        rec.write_manifest()
        out = self.capture_dir()
        (reg, ) = read_jsonl(os.path.join(out, "registrations.jsonl"))
        self.assertEqual(reg["op"], "pallas::rpa_kernel_0")
        self.assertEqual(reg["fn"]["qualname"], "rpa_entry")
        self.assertEqual(reg["fn"]["keywords"]["sliding_window"], 1024)
        self.assertEqual(reg["fn"]["keywords"]["mesh"]["__mesh__"]["shape"], {
            "data": 1,
            "model": 4
        })
        self.assertEqual(reg["fn"]["params"], [
            "q", "kv_lens", "page_indices", "sliding_window", "sm_scale",
            "mesh"
        ])
        self.assertEqual(reg["options"]["donate_argnums"], {"__tuple__": [3]})
        (sig, ) = read_jsonl(os.path.join(out, "signatures.jsonl"))
        self.assertEqual(sig["origin"], "trace")
        self.assertEqual(sig["args"][0]["shape"], [{
            "sym": "s0",
            "hint": 64
        }, 8, 128])
        self.assertEqual(sig["args"][0]["dtype"], "bfloat16")
        self.assertTrue(sig["args"][0]["fake"])
        self.assertEqual(sig["params"][:3], ["q", "kv_lens", "page_indices"])

    def test_compiled_calls_go_straight_through(self):
        rec = self.start()
        module = make_pallas_module()
        self.hook.hook_jax_op(module)
        op = module.jax_op("pallas::rpa_kernel_1", lambda *a: ("real", a))
        op._tpu_agent_compiling = lambda: True
        args = (Tensor([1, 2, 3]), )
        self.assertEqual(op(*args), ("real", args))
        self.assertEqual(rec.seen, set())
        self.assertEqual(sorted(rec.counts), ["registrations.jsonl"])

    def test_an_observer_failure_never_changes_the_call(self):
        self.start()
        module = make_pallas_module()
        self.hook.hook_jax_op(module)
        op = module.jax_op("pallas::rpa_kernel_3", lambda x: "result")

        class Broken:
            dtype = "torch.int32"

            @property
            def shape(self):
                raise RuntimeError("no shape")

        self.assertEqual(op(Broken()), "result")

    def test_without_the_proxy_fake_implementations_are_still_observed(self):
        self.start(TPU_AGENT_KERNEL_CAPTURE_PROXY="0")
        module = make_pallas_module()
        self.hook.hook_jax_op(module)
        op = module.jax_op("pallas::rpa_kernel_4", lambda x: x)
        self.assertIsInstance(op, FakeOp)
        op.register_fake(lambda x: x)
        op.fake(FakeTensor([], shape=(4, )))
        out = self.capture_dir()
        self.assertEqual(
            len(read_jsonl(os.path.join(out, "signatures.jsonl"))), 1)

    def test_runner_steps_are_sampled_per_bucket_with_verbatim_metadata(self):
        rec = self.start(TPU_AGENT_KERNEL_CAPTURE_PER_BUCKET="2")
        module = types.ModuleType("fake_runner_module")
        module.TPUModelRunner = Runner = runner_class()
        self.hook.hook_runner(module)
        table = Tensor([[3, 8, 0, 0], [5, 6, 7, 0], [0, 0, 0, 0], [0, 0, 0,
                                                                   0]])
        runner = Runner(Batch(["a", "b"], [4, 8], [table]))
        outputs = [
            runner.execute_model(sched({
                "a": 1,
                "b": 1
            })) for _ in range(5)
        ]
        outputs.append(runner.execute_model(sched({"a": 20, "b": 1})))
        self.assertEqual(outputs, [f"step-{i}" for i in range(1, 7)])
        rec.write_manifest()
        out = self.capture_dir()
        steps = read_jsonl(os.path.join(out, "runner_steps.jsonl"))
        self.assertEqual([s["key"] for s in steps],
                         ["decode|16", "decode|16", "mixed|32"])
        arrays = read_blob(out, steps[0]["arrays"])["arrays"]
        self.assertEqual(arrays["query_lens"]["data"], [1, 1])
        self.assertEqual(arrays["num_computed_tokens"]["data"], [4, 8])
        self.assertEqual(arrays["seq_lens"]["data"], [5, 9])
        bt = arrays["block_table.g0"]
        self.assertEqual(bt["shape"], [2, 3])  # unused page columns trimmed
        self.assertEqual(bt["data"], [3, 8, 0, 5, 6, 7])
        self.assertEqual(bt["block_size"], 16)
        self.assertEqual(arrays["runner.seq_lens_cpu"]["data"], [5, 9, 0, 0])
        self.assertEqual(steps[2]["summary"]["q_max"], 20)
        with open(os.path.join(out, "manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        self.assertEqual(manifest["runner_keys"]["decode|16"], {
            "seen": 5,
            "kept": 2
        })
        self.assertIn("skip:runner.query_start_loc_cpu", manifest["notes"])

    def test_device_tensors_are_never_read_on_the_runner_path(self):
        self.start()
        module = types.ModuleType("fake_runner_module")
        module.TPUModelRunner = Runner = runner_class()
        self.hook.hook_runner(module)
        runner = Runner(Batch(["a"], [4], [Tensor([[1, 0]])]),
                        device_table=True)
        runner.execute_model(sched({"a": 1}))
        out = self.capture_dir()
        (step, ) = read_jsonl(os.path.join(out, "runner_steps.jsonl"))
        self.assertEqual(step["skipped"]["runner.seq_lens_cpu"], "on tpu")
        self.assertNotIn("runner.seq_lens_cpu",
                         read_blob(out, step["arrays"])["arrays"])

    def test_missing_internals_are_noted_once_and_never_raise(self):
        rec = self.start()
        self.hook.hook_jax_op(types.ModuleType("no_jax_op"))
        self.hook.hook_runner(types.ModuleType("no_runner"))
        for key in ("missing:jax_op", "missing:runner"):
            self.assertIn(key, rec.notes)
        module = types.ModuleType("fake_runner_module")
        module.TPUModelRunner = Runner = runner_class()
        self.hook.hook_runner(module)
        runner = Runner(Batch(["a"], [4], [Tensor([[1]])]))
        odd = types.SimpleNamespace(total_num_scheduled_tokens=1,
                                    num_scheduled_tokens=None)
        self.assertEqual(runner.execute_model(odd), "step-1")
        self.assertEqual(runner.execute_model(odd), "step-2")
        self.assertIn("runner-scheduler", rec.notes)
        self.assertEqual(rec.steps, {})

    def test_the_byte_cap_stops_writing_but_not_counting(self):
        rec = self.start(TPU_AGENT_KERNEL_CAPTURE_MAX_MB="0.0005")
        module = types.ModuleType("fake_runner_module")
        module.TPUModelRunner = Runner = runner_class()
        self.hook.hook_runner(module)
        runner = Runner(Batch(["a", "b"], [4, 8], [Tensor([[3, 8], [5, 6]])]))
        for i in range(40):
            runner.execute_model(sched({"a": 1 + i, "b": 1}))
        self.assertTrue(rec.full)
        self.assertLessEqual(rec.bytes, rec.cfg.max_bytes)
        self.assertEqual(sum(rec.steps.values()), 40)

    def test_block_tables_are_trimmed_by_the_arrays_own_ops(self):
        """A real array trims its unused page columns before tolist()."""

        class Flags(list):

            def any(self, axis):
                assert axis == 0
                return Flags(any(col) for col in zip(*self))

            def tolist(self):
                return list(self)

        class Array2D:
            dtype = "int32"
            device = Device("cpu")

            def __init__(self, rows):
                self.rows = rows
                self.shape = (len(rows), len(rows[0]) if rows else 0)

            def __ne__(self, other):
                return Flags([[v != other for v in row] for row in self.rows])

            def __getitem__(self, index):
                if isinstance(index, tuple):
                    rows, cols = index
                    return Array2D([row[cols] for row in self.rows[rows]])
                return Array2D(self.rows[index])

            def numel(self):
                return self.shape[0] * self.shape[1]

            def tolist(self):
                return [list(row) for row in self.rows]

        def no_python_trim(arr):
            raise AssertionError("trimmed in Python")

        self.hook._trim_columns = no_python_trim
        table = Array2D([[3, 8, 0, 0, 0], [5, 6, 7, 0, 0], [9, 9, 9, 9, 9]])
        arr, why = self.hook._host_array(table, rows=2, trim=True)
        self.assertIsNone(why)
        self.assertEqual(arr["shape"], [2, 3])
        self.assertEqual(arr["data"], [3, 8, 0, 5, 6, 7])
        self.assertEqual(arr["full_columns"], 5)

    def test_post_import_hook_runs_once_the_module_executes(self):
        pkg = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, pkg)
        name = "kc_post_import_target"
        with open(os.path.join(pkg, name + ".py"), "w", encoding="utf-8") as f:
            f.write("def jax_op(name, fn):\n    return fn\n")
        sys.path.insert(0, pkg)
        self.addCleanup(sys.path.remove, pkg)
        self.addCleanup(sys.modules.pop, name, None)
        seen = []
        finder = self.hook.PostImport({name: lambda m: seen.append(m.jax_op)})
        sys.meta_path.insert(0, finder)
        self.addCleanup(
            lambda: finder in sys.meta_path and sys.meta_path.remove(finder))
        module = importlib.import_module(name)
        self.assertEqual(seen, [module.jax_op])
        self.assertNotIn(finder, sys.meta_path)  # removed once done
        self.assertTrue(module.__loader__.get_filename(name).endswith(".py"))

    def test_decorator_form_jax_op_records_fn_and_wraps_op(self):
        rec = self.start()
        module = make_pallas_module()
        self.hook.hook_jax_op(module)

        @module.jax_op("pallas::rpa_kernel_dec", mesh=Mesh())
        def dec_entry(q, kv_lens):
            return ("dec", q, kv_lens)

        self.assertIsInstance(dec_entry, self.hook.CapturedOp)
        dec_entry.register_fake(lambda q, kv_lens: q)
        dec_entry._tpu_agent_op.fake(FakeTensor([], shape=(8, )),
                                     FakeTensor([], shape=(2, )))
        rec.write_manifest()
        out = self.capture_dir()
        (reg, ) = read_jsonl(os.path.join(out, "registrations.jsonl"))
        self.assertEqual(reg["op"], "pallas::rpa_kernel_dec")
        self.assertTrue(reg["fn"]["qualname"].endswith("dec_entry"))
        (sig, ) = read_jsonl(os.path.join(out, "signatures.jsonl"))
        self.assertEqual(sig["origin"], "trace")

    def test_early_bound_jax_op_alias_is_patched(self):
        rec = self.start()
        module = make_pallas_module()
        consumer = types.ModuleType("kc_early_consumer")
        consumer.jax_op = module.jax_op
        sys.modules["kc_early_consumer"] = consumer
        self.addCleanup(sys.modules.pop, "kc_early_consumer", None)
        self.hook.hook_jax_op(module)
        self.assertIs(consumer.jax_op, module.jax_op)
        op = consumer.jax_op("pallas::rpa_kernel_alias", lambda x: x)
        self.assertIsInstance(op, self.hook.CapturedOp)
        rec.write_manifest()
        (reg, ) = read_jsonl(
            os.path.join(self.capture_dir(), "registrations.jsonl"))
        self.assertEqual(reg["op"], "pallas::rpa_kernel_alias")

    def test_partition_spec_non_tuple_serializes_as_pspec(self):

        class PartitionSpec:

            def __init__(self, *parts):
                self._parts = parts

            def __iter__(self):
                return iter(self._parts)

        ps = PartitionSpec("model", None, ("tp", "dp"))
        self.assertFalse(isinstance(ps, tuple))
        self.assertEqual(
            self.hook.describe_value(ps),
            {"__pspec__": ["model", None, {
                "__tuple__": ["tp", "dp"]
            }]})

    def test_recorder_dir_updates_lazily_after_pid_change(self):
        rec = self.start()
        rec.write_line("registrations.jsonl", {"op": "pallas::rpa_kernel_p1"})
        parent_dir = rec.dir
        self.assertTrue(os.path.isdir(parent_dir))
        orig_getpid = os.getpid
        fake_pid = orig_getpid() + 99999
        self.hook.os.getpid = lambda: fake_pid
        try:
            rec.write_line("registrations.jsonl",
                           {"op": "pallas::rpa_kernel_p2"})
            child_dir = rec.dir
        finally:
            self.hook.os.getpid = orig_getpid
        self.assertNotEqual(parent_dir, child_dir)
        self.assertTrue(child_dir.endswith(f"-p{fake_pid}"))
        self.assertEqual(
            len(read_jsonl(os.path.join(parent_dir, "registrations.jsonl"))),
            1)
        self.assertEqual(
            len(read_jsonl(os.path.join(child_dir, "registrations.jsonl"))), 1)

    def test_default_fake_abstract_fn_is_wrapped_once_and_records_trace(self):
        rec = self.start()
        FakeOp._abstract_fn = staticmethod(lambda x: x)
        self.addCleanup(delattr, FakeOp, "_abstract_fn")
        module = make_pallas_module()
        self.hook.hook_jax_op(module)
        op = module.jax_op("pallas::rpa_kernel_default_fake", lambda x: x)
        self.assertTrue(
            getattr(op._abstract_fn, "_tpu_agent_fake_wrapped", False))
        out_t = op._abstract_fn(FakeTensor([], shape=(4, )))
        self.assertEqual(out_t.shape, (4, ))
        rec.write_manifest()
        sigs = read_jsonl(os.path.join(self.capture_dir(), "signatures.jsonl"))
        self.assertEqual(len(sigs), 1)
        self.assertEqual(sigs[0]["origin"], "trace")
        self.assertEqual(sigs[0]["op"], "pallas::rpa_kernel_default_fake")
        self.assertEqual(sigs[0]["args"][0]["shape"], [4])
        # Second hook / wrap must not double-wrap _abstract_fn.
        first_wrapped = op._tpu_agent_op._abstract_fn
        self.hook.hook_jax_op(module)
        self.hook._wrap_default_fake(op._tpu_agent_op,
                                     "pallas::rpa_kernel_default_fake")
        self.assertIs(op._tpu_agent_op._abstract_fn, first_wrapped)

    def test_forked_child_does_not_overwrite_runner_blobs(self):
        rec = self.start()
        # Parent writes registration and runner step before fork.
        rec.registration("pallas::rpa_kernel_0", lambda x: x, {})
        Runner = runner_class()
        runner_p = Runner(Batch(["a"], [2], [Tensor([[1, 0]])]))
        rec.runner_step(runner_p, sched({"a": 1}))
        parent_dir = rec.dir

        orig_getpid = os.getpid
        fake_pid = orig_getpid() + 77777
        self.hook.os.getpid = lambda: fake_pid
        try:
            runner_c1 = Runner(Batch(["a"], [4], [Tensor([[2, 0]])]))
            runner_c2 = Runner(Batch(["a"], [8], [Tensor([[3, 0]])]))
            rec.runner_step(runner_c1, sched({"a": 1}))
            rec.runner_step(runner_c2, sched({"a": 1}))
            rec.write_manifest()
            child_dir = rec.dir
        finally:
            self.hook.os.getpid = orig_getpid

        self.assertNotEqual(parent_dir, child_dir)
        c_steps = read_jsonl(os.path.join(child_dir, "runner_steps.jsonl"))
        self.assertEqual(
            [s["arrays"] for s in c_steps],
            ["runner/step-000001.json.gz", "runner/step-000002.json.gz"])
        self.assertEqual(
            read_blob(
                child_dir,
                c_steps[0]["arrays"])["arrays"]["num_computed_tokens"]["data"],
            [4])
        self.assertEqual(
            read_blob(
                child_dir,
                c_steps[1]["arrays"])["arrays"]["num_computed_tokens"]["data"],
            [8])
        with open(os.path.join(child_dir, "manifest.json"),
                  encoding="utf-8") as f:
            c_manifest = json.load(f)
        self.assertEqual(c_manifest["runner_keys"]["decode|16"], {
            "seen": 2,
            "kept": 2
        })

    def test_forked_child_resets_full_budget_before_writing(self):
        rec = self.start(TPU_AGENT_KERNEL_CAPTURE_MAX_MB="0.002")
        Runner = runner_class()
        runner = Runner(Batch(["a", "b"], [4, 8], [Tensor([[3, 8], [5, 6]])]))
        for i in range(40):
            rec.runner_step(runner, sched({"a": 1 + i, "b": 1}))
        self.assertTrue(rec.full)
        self.assertIn("full", rec.notes)

        orig_getpid = os.getpid
        fake_pid = orig_getpid() + 88888
        self.hook.os.getpid = lambda: fake_pid
        try:
            rec.runner_step(runner, sched({"a": 1, "b": 1}))
            rec.write_manifest()
            child_dir = rec.dir
            child_full = rec.full
        finally:
            self.hook.os.getpid = orig_getpid

        self.assertFalse(child_full)
        c_steps = read_jsonl(os.path.join(child_dir, "runner_steps.jsonl"))
        self.assertEqual(len(c_steps), 1)
        self.assertEqual(c_steps[0]["arrays"], "runner/step-000001.json.gz")
        with open(os.path.join(child_dir, "manifest.json"),
                  encoding="utf-8") as f:
            c_manifest = json.load(f)
        self.assertFalse(c_manifest["full"])
        self.assertNotIn("full", c_manifest["notes"])

    def test_at_fork_hook_replaces_lock_and_preserves_install_state(self):
        orig_register = getattr(self.hook.os, "register_at_fork", None)
        if orig_register is None:
            self.skipTest("os.register_at_fork not available")
        captured = []

        def fake_register_at_fork(**kwargs):
            captured.append(kwargs.get("after_in_child"))

        self.hook.os.register_at_fork = fake_register_at_fork
        try:
            rec = self.start()
        finally:
            self.hook.os.register_at_fork = orig_register

        self.assertEqual(len(captured), 1)
        after_in_child = captured[0]
        self.assertIsNotNone(after_in_child)

        # Simulate install-time missing hook note & hook error plus runtime cap.
        self.hook.hook_jax_op(types.ModuleType("no_jax_op"))
        rec.error("hook pre_fork", RuntimeError("parent boom"))
        rec.note("full", "parent reached cap")
        rec.bytes = 123
        rec.step = 5
        rec.full = True
        self.assertIn("missing:jax_op", rec.notes)
        self.assertIn("full", rec.notes)
        self.assertTrue(rec.errors)

        # Calling after_in_child with unchanged PID exercises forked=True.
        old_lock = rec.lock
        old_lock_id = id(old_lock)
        after_in_child()
        self.assertIsNot(rec.lock, old_lock)
        self.assertNotEqual(id(rec.lock), old_lock_id)
        self.assertIsInstance(rec.lock, type(old_lock))
        self.assertEqual(rec.bytes, 0)
        self.assertEqual(rec.step, 0)
        self.assertFalse(rec.full)
        self.assertNotIn("full", rec.notes)
        self.assertNotIn("full", self.hook._SAID)
        self.assertIn("missing:jax_op", rec.notes)
        self.assertTrue(any("hook pre_fork" in e for e in rec.errors))

        # Now simulate a real child PID: install-time notes/errors survive into
        # the child manifest, while the child's own "full" warning hits stderr.
        rec.note("full", "parent reached cap again")
        orig_getpid = os.getpid
        fake_pid = orig_getpid() + 66666
        self.hook.os.getpid = lambda: fake_pid
        stderr_buf = io.StringIO()
        try:
            after_in_child()
            child_pid = rec._pid
            child_dir = rec._dir
            child_notes = dict(rec.notes)
            child_errors = list(rec.errors)
            with contextlib.redirect_stderr(stderr_buf):
                rec.note("full", "child reached cap")
            rec.write_line("registrations.jsonl",
                           {"op": "pallas::rpa_kernel_0"})
            rec.write_manifest()
        finally:
            self.hook.os.getpid = orig_getpid

        self.assertEqual(child_pid, fake_pid)
        self.assertTrue(child_dir.endswith(f"-p{fake_pid}"))
        self.assertIn("missing:jax_op", child_notes)
        self.assertNotIn("full", child_notes)
        self.assertTrue(any("hook pre_fork" in e for e in child_errors))
        self.assertIn("child reached cap", stderr_buf.getvalue())
        with open(os.path.join(child_dir, "manifest.json"),
                  encoding="utf-8") as f:
            manifest = json.load(f)
        self.assertIn("missing:jax_op", manifest["notes"])
        self.assertTrue(any("hook pre_fork" in e for e in manifest["errors"]))


if __name__ == "__main__":
    unittest.main()
