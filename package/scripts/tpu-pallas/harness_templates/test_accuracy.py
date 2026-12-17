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
"""Accuracy test for a tpu-pallas kernel harness: float64 oracle and faults.

Copied into an instruments directory alongside `capture_cells.json` by
`gen_kernel_harness.py`. The family and KV pool shape are read from
`capture_cells.json`. Fault classes come from `cells.FAULTS`; every one must
turn the check red on the production cell class (M7).
"""

import cells
import incumbent

ATOL_RMS = 2e-2
ATOL_FLOOR = 1e-6
RTOL = 2e-2


def cell_tolerances(want):
    """Per-row RMS-scaled (atol, rtol) tolerance."""
    import numpy as np
    if getattr(want, "ndim", 0) >= 2:
        axes = tuple(range(1, want.ndim))
        scale = np.sqrt(np.mean(want * want, axis=axes, keepdims=True))
    else:
        scale = np.sqrt(np.mean(want * want))
    return np.maximum(ATOL_FLOOR, ATOL_RMS * scale), RTOL


def _close(got, want, atol, rtol):
    import numpy as np
    if not bool(np.all(np.isfinite(got))):
        return False
    return bool(np.all(np.abs(got - want) <= atol + rtol * np.abs(want)))


def gather_kv(kv_cache, page_ids, kv_len, cell):
    """(keys, values) as float64 [kv_len, kv_heads, head_dim] for one request.

    The KV pool layout is the plugin's (packing, K/V interleave, fp8 scale),
    and the capture records only its shape in `capture_cells.json` (`kv_shape`).
    Implement it from the plugin's own cache writer before trusting the oracle.
    """
    del kv_cache, page_ids, kv_len, cell
    kv_shape = cells.capture().get("kv_shape")
    raise NotImplementedError(
        f"TODO(tpu-pallas): implement gather_kv for the pool layout {kv_shape}"
    )


def oracle(cell, inputs):
    """float64 ragged paged attention over the captured metadata.

    Assumes q and the output are [tokens, q_heads, head_dim]; check the
    entry point's layout (TODO(tpu-pallas) if it differs).
    """
    import numpy as np
    family = cells.capture().get("family")
    if family != "paged_attention":
        raise NotImplementedError(
            f"TODO(tpu-pallas): write the float64 oracle for family {family!r}"
        )
    roles = cell.roles
    q = np.asarray(inputs[roles.get("q", 0)], dtype=np.float64)
    meta = cell.metadata
    window = cell.overrides.get("sliding_window",
                                cell.keywords.get("sliding_window"))
    scale = cell.keywords.get("sm_scale") or 1.0 / np.sqrt(q.shape[-1])
    cap = cell.keywords.get("soft_cap")
    cu, kv_lens = meta["cu_q_lens"], meta["kv_lens"]
    out = np.zeros_like(q)
    for r in range(len(meta["query_lens"])):
        lo, hi = cu[r], cu[r + 1]
        k, v = gather_kv(inputs[roles["kv_cache"]], meta["page_indices"][r],
                         kv_lens[r], cell)
        heads_per_kv = q.shape[1] // k.shape[1]
        k = np.repeat(k, heads_per_kv, axis=1)
        v = np.repeat(v, heads_per_kv, axis=1)
        pos_q = kv_lens[r] - (hi - lo) + np.arange(hi - lo)
        pos_k = np.arange(kv_lens[r])
        logits = np.einsum("qhd,khd->hqk", q[lo:hi], k) * scale
        if cap:
            logits = cap * np.tanh(logits / cap)
        mask = pos_k[None, :] <= pos_q[:, None]
        if isinstance(window, int) and window:
            mask &= pos_k[None, :] > pos_q[:, None] - window
        logits = np.where(mask[None], logits, -np.inf)
        p = np.exp(logits - logits.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        out[lo:hi] = np.einsum("hqk,khd->qhd", p, v)
    return out


def check(cell, output, inputs=None):
    """True when `output` matches the float64 oracle on `cell`'s rows."""
    import numpy as np
    inputs = inputs if inputs is not None else cells.build_inputs(cell)
    want = np.asarray(oracle(cell, inputs), dtype=np.float64)
    got = np.asarray(output, dtype=np.float64)
    if (cells.capture().get("family") == "paged_attention"
            and "cu_q_lens" in cell.metadata):
        rows = cell.metadata["cu_q_lens"][len(cell.metadata["query_lens"])]
        got, want = got[:rows], want[:rows]
    atol, rtol = cell_tolerances(want)
    return _close(got, want, atol, rtol)


def fault_classes(cell):
    return cells.fault_classes(cell)


def inject(cell, fault):
    return cells.inject(cell, fault)


def main():
    caught = {}
    for cell in cells.load_cells():
        inputs = cells.build_inputs(cell)
        ok = check(cell, incumbent.incumbent(cell), inputs)
        print(f"{cell.name}: incumbent vs oracle {'PASS' if ok else 'FAIL'}")
        for fault in fault_classes(cell):
            broken = inject(cell, fault)
            hit = not check(cell, incumbent.incumbent(broken), inputs)
            caught.setdefault(cell.phase, []).append((fault, hit))
    for phase, results in caught.items():
        n = sum(hit for _, hit in results)
        blind = [f for f, hit in results if not hit]
        print(f"fault control {phase}: caught {n}/{len(results)};"
              f" blind {blind or 'none'}")


if __name__ == "__main__":
    main()
