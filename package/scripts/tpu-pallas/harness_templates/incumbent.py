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
"""Installed-plugin incumbent loader for a tpu-pallas kernel harness.

Copied into an instruments directory alongside `capture_cells.json` by
`gen_kernel_harness.py`. Arm 0 imports the served plugin function by module
and qualname from `capture_cells.json` and rebinds the captured static kwargs:
it is imported, never copied.
"""

import functools
import importlib
import re

import cells


def _reg_fn():
    return cells.capture()["registration"]["fn"]


def _target():
    fn = _reg_fn()
    obj = importlib.import_module(fn["module"])
    for part in fn["qualname"].split("."):
        obj = getattr(obj, part)
    return obj


_BOUND_CACHE = {}


def _bound(overrides):
    key = _key(overrides)
    cached = _BOUND_CACHE.get(key)
    if cached is not None:
        return cached
    reg = _reg_fn()
    keywords = {k: cells.decode(v) for k, v in reg["keywords"].items()}
    keywords.update(overrides)
    args = [cells.decode(a) for a in reg["partial_args"]]
    fn = functools.partial(_target(), *args, **keywords)
    _BOUND_CACHE[key] = fn
    return fn


def _key(overrides):
    return tuple(sorted((k, _hashable(v)) for k, v in overrides.items()))


def _hashable(v):
    if isinstance(v, list):
        return ("list", tuple(_hashable(x) for x in v))
    if isinstance(v, tuple):
        return ("tuple", tuple(_hashable(x) for x in v))
    if isinstance(v, dict):
        return ("dict", tuple(sorted((k, _hashable(x)) for k, x in v.items())))
    return v


def build(cell, **overrides):
    """(callable, inputs) for `cell`; build every one before timing (M1)."""
    merged = dict(cell.overrides, **overrides)
    return _bound(merged), cells.build_inputs(cell)


def incumbent(cell, **overrides):
    fn, inputs = build(cell, **overrides)
    return fn(*inputs)


def identity_overrides(cell):
    """The tile configuration the incumbent's heuristic chose for `cell`.

    Passing it explicitly must give bitwise the same output (gate G2). It is
    kernel specific: parse it from the lowered kernel name, which encodes the
    tiles (for RPA v3: bq/bkv and their compute chunks), and map it to the
    entry point's own tuning kwargs.
    """
    del cell
    return None  # TODO(tpu-pallas): return the identity override.


_NAME = re.compile(
    r'kernel_name(?:\\22|\\?"?)\s*[:=]\s*(?:\\22|\\?")([^"\\]+)')
_HLO_CUSTOM_CALL = re.compile(
    r'%([^\s=]+?)(?:\.\d+)?\s*=\s*[^\n]*custom-call\([^\n]*custom_call_target="tpu_custom_call"'
)


def _lower_text(lowered):
    try:
        return lowered.as_text(debug_info=True)
    except TypeError:
        return lowered.as_text()


def lowered_kernel_names(cell):
    """The pallas_call names the incumbent lowers to for `cell` (gate G1)."""
    import jax
    fn, inputs = build(cell)
    lowered = jax.jit(fn).lower(*inputs)
    text = _lower_text(lowered)
    names = sorted(set(_NAME.findall(text)))
    if not names and hasattr(lowered, "compile"):
        compiled_text = lowered.compile().as_text()
        names = sorted(set(_NAME.findall(compiled_text)))
        if not names:
            names = sorted(set(_HLO_CUSTOM_CALL.findall(compiled_text)))
        text = text + "\n" + compiled_text
    if not names:
        trace_names = cells.capture().get("trace_names") or []
        names = sorted(n for n in trace_names if n in text)
    return names


def custom_call_count(cell, **overrides):
    import jax
    fn, inputs = build(cell, **overrides)
    return jax.jit(fn).lower(*inputs).as_text().count("tpu_custom_call")
