---
title: Triton JIT Kernels to Native PyTorch Ops Conversion
type: playbook
tags:
- onboarding
- triton
- custom-kernels
- cuda-unwiring
created: 2026-08-08
updated: 2026-11-18
sources: 1
human_reviewed: true
aliases:
- triton_unwiring
target_imports:
- triton
---
# Triton JIT Kernels to Native PyTorch Ops Conversion

This playbook describes how to replace proprietary `@triton.jit` GPU kernel decorators and Triton language operators with standard PyTorch tensor operations that compile seamlessly under OpenXLA.

---

## Applies when

- Preflight check flags `triton`, `@triton.jit`, or `triton.language`.
- Model uses custom Triton kernels for LayerNorm, RMSNorm, Rotary Position Embeddings (RoPE), or SwiGLU activations.

---

## Steps & Transformation Recipes

### Step 1: Strip Triton Decorators and Replace Custom Kernels
Replace custom Triton kernel calls with vectorized PyTorch functional operations:

```python
import torch
import torch.nn.functional as F

# 1. Triton RMSNorm -> Native PyTorch RMSNorm (PyTorch 2.4+). F.rms_norm reduces
#    in fp32 for bf16/fp16 inputs; a hand-written x.pow(2).mean() in bf16 does not.
def native_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), weight, eps)

# 2. Triton SwiGLU -> Native PyTorch SwiGLU
def native_swiglu(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * x

# 3. Triton RoPE -> Native PyTorch RoPE
def native_apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, L, D)
    d_2 = x.shape[-1] // 2
    x1, x2 = x[..., :d_2], x[..., d_2:]
    rotated_x = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (rotated_x * sin)
```

### Step 2: Inject Triton Mock Module
The mock only lets the model's modules import: a Triton kernel is launched as `kernel[grid](...)`, which a plain function cannot do, so every launch site still has to call the Step 1 replacement. What the mock must cover is what runs at import time: `@triton.jit` both bare and with arguments (`@triton.jit(do_not_specialize=[...])`), `@triton.autotune(configs=[triton.Config(...)], key=[...])` and `@triton.heuristics(...)` decorators, and `tl.constexpr` in kernel signatures, which Python evaluates when the `def` runs. Add any other `tl.*` name the model reads at import time the same way.
```python
import sys
import types


def _decorator(fn=None, **kwargs):
    """@triton.jit and @triton.jit(...): return the function unchanged."""
    return fn if fn is not None else (lambda f: f)


triton_mod = types.ModuleType("triton")
triton_mod.jit = _decorator
triton_mod.autotune = lambda *args, **kwargs: (lambda f: f)
triton_mod.heuristics = lambda *args, **kwargs: (lambda f: f)
triton_mod.Config = lambda *args, **kwargs: None
triton_mod.cdiv = lambda a, b: (a + b - 1) // b
triton_mod.next_power_of_2 = lambda n: 1 << max(int(n) - 1, 0).bit_length()
triton_lang = types.ModuleType("triton.language")
triton_lang.constexpr = object  # kernel signature annotations
triton_mod.language = triton_lang  # `import triton; triton.language.X`
sys.modules["triton"] = triton_mod
sys.modules["triton.language"] = triton_lang
```

---

## See also

- APEX to Native Normalization (`index.py get apex-to-native-normalization`)
- TorchTPU Runtime Reference (`index.py get kb-torch-tpu-overview`)