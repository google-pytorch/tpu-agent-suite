---
title: DeepSpeed Custom Ops Unwiring
type: playbook
tags:
- onboarding
- deepspeed
- optimizers
- cuda-unwiring
created: 2026-08-08
updated: 2026-11-18
sources: 1
human_reviewed: true
aliases:
- deepspeed_unwiring
target_imports:
- deepspeed
---
# DeepSpeed Custom Ops Unwiring

This playbook details how to unwire DeepSpeed CUDA optimizers (`FusedAdam`, `DeepSpeedCPUAdam`) and runtime wrappers for execution on Google Cloud TPUs.

---

## Applies when

- Preflight check flags `deepspeed` or `deepspeed.ops.adam`.

---

## Steps & Transformation Recipes

Replace DeepSpeed optimizers with PyTorch native implementations. `torch.optim.AdamW` is not a drop-in: it rejects `FusedAdam`'s `bias_correction`, `adam_w_mode` and `set_grad_none`, and its `weight_decay` defaults to 0.01 where DeepSpeed's is 0. The shims below keep DeepSpeed's constructors and map `adam_w_mode=False` (L2-regularized Adam) and `True` (decoupled, AdamW) onto `torch.optim.Adam`'s `decoupled_weight_decay`:
```python
import sys
import types
import torch


class NativeFusedAdam(torch.optim.Adam):
    def __init__(self, params, lr=1e-3, bias_correction=True,
                 betas=(0.9, 0.999), eps=1e-8, adam_w_mode=True,
                 weight_decay=0.0, amsgrad=False, set_grad_none=True,
                 **kwargs):
        if not bias_correction:
            raise NotImplementedError("torch.optim.Adam always bias-corrects")
        super().__init__(params, lr=lr, betas=betas, eps=eps,
                         weight_decay=weight_decay, amsgrad=amsgrad,
                         decoupled_weight_decay=adam_w_mode)


class NativeCPUAdam(NativeFusedAdam):
    def __init__(self, model_params, lr=1e-3, bias_correction=True,
                 betas=(0.9, 0.999), eps=1e-8, weight_decay=0,
                 amsgrad=False, adamw_mode=True, fp32_optimizer_states=True,
                 **kwargs):
        super().__init__(model_params, lr=lr, bias_correction=bias_correction,
                         betas=betas, eps=eps, adam_w_mode=adamw_mode,
                         weight_decay=weight_decay, amsgrad=amsgrad)


ds_mod = types.ModuleType("deepspeed")
ds_ops = types.ModuleType("deepspeed.ops")
ds_adam = types.ModuleType("deepspeed.ops.adam")
ds_adam.FusedAdam = NativeFusedAdam
ds_adam.DeepSpeedCPUAdam = NativeCPUAdam
# `import deepspeed; deepspeed.ops.adam.X` reads attributes, not sys.modules.
ds_mod.ops = ds_ops
ds_ops.adam = ds_adam

sys.modules["deepspeed"] = ds_mod
sys.modules["deepspeed.ops"] = ds_ops
sys.modules["deepspeed.ops.adam"] = ds_adam
```

---

## See also

- TPU Distributed & Environment Hygiene (`index.py get playbook-tpu-distributed-and-env-hygiene`)