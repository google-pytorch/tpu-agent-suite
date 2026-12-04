---
title: Static Shapes & OpenXLA Graph Tracing
type: playbook
tags:
- optimization
- static-shapes
- torch-compile
- openxla
- synchronization
- cache-hits
created: 2026-08-08
updated: 2026-11-05
sources: 1
human_reviewed: false
aliases:
- static_shapes
- openxla_caching
target_imports:
- dynamic_shapes
---
# Static Shapes & OpenXLA Graph Tracing

This playbook describes how to configure static input shapes and padding boundaries so that steady-state steps reuse a small set of compiled OpenXLA executables on Google Cloud TPUs. With `B` buckets over `N` calls, at most `B` calls compile, so the hit rate approaches 1 once `N` is much larger than `B`.

---

## Applies when

- Benchmarks or inference endpoints suffer from high per-step latency due to continuous OpenXLA recompilations.
- Profiler traces show excessive `pjrt_api` compilation bubbles.

---

## Steps & Transformation Recipes

### Step 1: Enforce Static Compilation (`dynamic=False`)
```python
import torch

# Compile with TPU backend enforcing static shapes
model = torch.compile(model, backend="tpu", dynamic=False)
```

Use `dynamic=False` when every input is padded to a fixed bucket (Step 2) or the KV cache is a preallocated static buffer. For a tensor that grows each step, such as a `torch.cat`-grown KV cache in autoregressive decode, `dynamic=False` recompiles on every new length; there, use TorchTPU's bounded dynamism instead (`dynamic=None` or `torch._dynamo.mark_dynamic`), which reuses one executable per 128-aligned bucket ([torch_tpu dynamic shapes](https://github.com/google-pytorch/torch_tpu/blob/main/docs/dynamic_shapes.md)).

### Step 2: Pad Sequences to Power-of-2 Buckets
Pad input token sequences up to the smallest fixed bucket boundary that fits ($128, 256, 512, 1024, 2048$), and return the attention mask with them:
```python
import torch
import torch.nn.functional as F

def pad_to_bucket(
    input_ids: torch.Tensor,
    buckets: tuple[int, ...] = (128, 256, 512, 1024, 2048),
    pad_token_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    seq_len = input_ids.shape[-1]
    target = next((b for b in buckets if seq_len <= b), None)
    if target is None:
        raise ValueError(f"sequence length {seq_len} exceeds the largest bucket {buckets[-1]}")
    mask = torch.ones_like(input_ids, dtype=torch.bool)
    padded = F.pad(input_ids, (0, target - seq_len), value=pad_token_id)
    mask = F.pad(mask, (0, target - seq_len), value=False)
    return padded, mask
```

### Step 3: Synchronize Only Around Timers
`torch.accelerator.synchronize()` blocks the host until queued device work finishes. It does not cut graphs or affect compilation caching under `torch.compile(backend="tpu")` (unlike `xm.mark_step()` in the old lazy-tensor stack), so do not add it to production training or inference steps. Use it only to bracket wall-clock timers in benchmarks:
```python
import time
import torch

torch.accelerator.synchronize()
start = time.perf_counter()
out = model(batch)
torch.accelerator.synchronize()
elapsed = time.perf_counter() - start
```

---

## See also

- Roofline Analysis (`index.py get concept-roofline-analysis`)
- Padding & Alignment (`index.py get padding`)
- Compute-Communication Overlap (`index.py get concept-compute-communication-overlap`)