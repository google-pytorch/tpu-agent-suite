---
title: NVIDIA APEX to Native PyTorch Normalization Conversion
type: playbook
tags:
- onboarding
- apex
- layernorm
- rmsnorm
- cuda-unwiring
created: 2026-08-08
updated: 2026-11-18
sources: 1
human_reviewed: true
aliases:
- apex_unwiring
target_imports:
- apex
---
# NVIDIA APEX to Native PyTorch Normalization Conversion

This playbook describes how to replace NVIDIA APEX fused operators (`FusedLayerNorm`, `FusedRMSNorm`) with standard `torch.nn` layers on TPU.

---

## Applies when

- Preflight check flags `apex` or `apex.normalization`.
- Codebase crashes with `ModuleNotFoundError: No module named 'apex'`.

---

## Steps & Transformation Recipes

Replace `apex.normalization.FusedLayerNorm` and `FusedRMSNorm` with `torch.nn.LayerNorm` and `torch.nn.RMSNorm` (PyTorch 2.4+). The thin subclasses keep APEX's constructor -- `normalized_shape`, `eps=1e-5`, `elementwise_affine`, `memory_efficient` -- so call sites pass through unchanged; `torch.nn.RMSNorm` alone would reject `memory_efficient`, and its `eps` defaults to float32's machine epsilon for bf16/fp16/fp32 inputs (PyTorch 2.11+), not APEX's `1e-5`. Their forward is the native `F.layer_norm` / `F.rms_norm`, which reduce in fp32 for bf16/fp16 inputs, as APEX does. APEX's `MixedFused*` variants differ in two ways, which the shims below keep: they return the output in the parameter dtype rather than the input dtype, and they reject `elementwise_affine=False`.
```python
import sys
import types
import torch.nn as nn


class NativeLayerNorm(nn.LayerNorm):
    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True,
                 memory_efficient=False, **kwargs):
        super().__init__(normalized_shape, eps=eps,
                         elementwise_affine=elementwise_affine)


class NativeRMSNorm(nn.RMSNorm):
    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True,
                 memory_efficient=False, **kwargs):
        super().__init__(normalized_shape, eps=eps,
                         elementwise_affine=elementwise_affine)


apex_mod = types.ModuleType("apex")
apex_norm = types.ModuleType("apex.normalization")
apex_fln = types.ModuleType("apex.normalization.fused_layer_norm")
def _mixed(base):
    """APEX MixedFused*: output in the parameter dtype; affine is required."""
    class Mixed(base):
        def __init__(self, normalized_shape, eps=1e-5, *, memory_efficient=False,
                     **kwargs):
            if not kwargs.pop("elementwise_affine", True):
                raise RuntimeError(f"MixedFused{base.__name__[6:]} does not support "
                                   "elementwise_affine=False")
            super().__init__(normalized_shape, eps=eps, elementwise_affine=True)

        def forward(self, x):
            return super().forward(x).to(self.weight.dtype)
    return Mixed


NativeMixedLayerNorm = _mixed(NativeLayerNorm)
NativeMixedRMSNorm = _mixed(NativeRMSNorm)

for mod in (apex_norm, apex_fln):
    mod.FusedLayerNorm, mod.MixedFusedLayerNorm = NativeLayerNorm, NativeMixedLayerNorm
    mod.FusedRMSNorm, mod.MixedFusedRMSNorm = NativeRMSNorm, NativeMixedRMSNorm
# `import apex; apex.normalization.X` reads attributes, not sys.modules.
apex_mod.normalization = apex_norm
apex_norm.fused_layer_norm = apex_fln

sys.modules["apex"] = apex_mod
sys.modules["apex.normalization"] = apex_norm
sys.modules["apex.normalization.fused_layer_norm"] = apex_fln
```

---

## See also

- Triton to PyTorch Ops (`index.py get triton-to-pytorch-ops`)