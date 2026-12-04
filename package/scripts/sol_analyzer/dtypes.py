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
"""Canonical dtype byte-width and compute-pipe family lookup for sol_analyzer."""

from __future__ import annotations

import re

_QUALIFIED_RE = re.compile(r'^(?:jnp|jax\.numpy|np|numpy|ml_dtypes|torch)\.')

# Canonical spelling -> (bytes_per_element, pipe_family).
_DTYPE_TABLE: dict[str, tuple[float, str]] = {
    'bool': (1.0, 'int8'),
    'pred': (1.0, 'int8'),
    'float4_e2m1fn': (0.5, 'fp4'),
    'f4e2m1fn': (0.5, 'fp4'),
    'fp4': (0.5, 'fp4'),
    'nvfp4': (0.5, 'fp4'),
    'mxfp4': (0.5, 'fp4'),
    'e2m1': (0.5, 'fp4'),
    'e2m1fn': (0.5, 'fp4'),
    'int4': (0.5, 'int4'),
    'uint4': (0.5, 'int4'),
    's4': (0.5, 'int4'),
    'u4': (0.5, 'int4'),
    'q4': (0.5, 'int4'),
    'float8_e4m3fn': (1.0, 'fp8'),
    'float8_e4m3fnuz': (1.0, 'fp8'),
    'float8_e4m3': (1.0, 'fp8'),
    'float8_e5m2': (1.0, 'fp8'),
    'float8_e5m2fnuz': (1.0, 'fp8'),
    'fp8': (1.0, 'fp8'),
    'fp8_e4m3': (1.0, 'fp8'),
    'fp8_e4m3fn': (1.0, 'fp8'),
    'fp8_e5m2': (1.0, 'fp8'),
    'f8e4m3': (1.0, 'fp8'),
    'f8e4m3fn': (1.0, 'fp8'),
    'f8e4m3fnuz': (1.0, 'fp8'),
    'f8e4m3b11fnuz': (1.0, 'fp8'),
    'f8e5m2': (1.0, 'fp8'),
    'f8e5m2fnuz': (1.0, 'fp8'),
    'f8e3m4': (1.0, 'fp8'),
    'f8e8m0fnu': (1.0, 'fp8'),
    'e4m3': (1.0, 'fp8'),
    'e4m3fn': (1.0, 'fp8'),
    'e5m2': (1.0, 'fp8'),
    'int8': (1.0, 'int8'),
    'uint8': (1.0, 'int8'),
    's8': (1.0, 'int8'),
    'u8': (1.0, 'int8'),
    'q8': (1.0, 'int8'),
    'bfloat16': (2.0, 'bf16'),
    'bf16': (2.0, 'bf16'),
    'float16': (2.0, 'bf16'),
    'fp16': (2.0, 'bf16'),
    'f16': (2.0, 'bf16'),
    'int16': (2.0, 'bf16'),
    'uint16': (2.0, 'bf16'),
    's16': (2.0, 'bf16'),
    'u16': (2.0, 'bf16'),
    'float32': (4.0, 'fp32'),
    'fp32': (4.0, 'fp32'),
    'f32': (4.0, 'fp32'),
    'float': (4.0, 'fp32'),
    'int32': (4.0, 'fp32'),
    'uint32': (4.0, 'fp32'),
    's32': (4.0, 'fp32'),
    'u32': (4.0, 'fp32'),
    'float64': (8.0, 'fp32'),
    'fp64': (8.0, 'fp32'),
    'f64': (8.0, 'fp32'),
    'int64': (8.0, 'fp32'),
    'uint64': (8.0, 'fp32'),
    's64': (8.0, 'fp32'),
    'u64': (8.0, 'fp32'),
}


def _lookup(spec: object) -> tuple[float, str]:
    raw = str(spec).strip().lower()
    raw = _QUALIFIED_RE.sub('', raw)
    if raw in _DTYPE_TABLE:
        return _DTYPE_TABLE[raw]
    raise KeyError(f'Unknown dtype: {spec!r}')


def dtype_bytes(spec: object) -> float:
    """Returns bytes per element for a JAX/XLA/PyTorch dtype spelling."""
    return _lookup(spec)[0]


def dtype_pipe_family(spec: object) -> str:
    """Returns compute pipe family (`fp4`, `int4`, `fp8`, `int8`, `bf16`, `fp32`)."""
    return _lookup(spec)[1]
