---
title: Meta xFormers to PyTorch SDPA Conversion
type: playbook
tags:
- onboarding
- attention
- xformers
- sdpa
- cuda-unwiring
created: 2026-08-08
updated: 2026-11-18
sources: 1
human_reviewed: true
aliases:
- xformers_unwiring
target_imports:
- xformers
---
# Meta xFormers to PyTorch SDPA Conversion

This playbook provides recipes to unwire Meta's `xformers.ops.memory_efficient_attention` into native PyTorch `F.scaled_dot_product_attention` for execution on Google Cloud TPUs.

---

## Applies when

- Preflight check flags `xformers` or `xformers.ops.memory_efficient_attention`.
- Vision transformer or diffusion model fails to initialize due to missing `xformers` CUDA binaries.

---

## Steps & Transformation Recipes

Replace `memory_efficient_attention` calls with the wrapper below. It keeps xFormers' signature, including the keyword-only `op` and `output_dtype` that callers such as diffusers' attention processors pass (`op=self.attention_op`). xFormers takes both `[B, M, H, K]` and `[B, M, K]` inputs; diffusers folds heads into the batch (`head_to_batch_dim`) and passes the 3D form, which SDPA takes as-is, so only the 4D form is transposed. `LowerTriangularMask` is xFormers' top-left causal mask, which is SDPA's `is_causal`; a dense tensor bias is added to the scores, which is what SDPA does with a float `attn_mask`:
```python
import torch
import torch.nn.functional as F


class LowerTriangularMask:
    """Stand-in for xformers.ops.LowerTriangularMask (top-left causal)."""


def unwired_memory_efficient_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: torch.Tensor | LowerTriangularMask | None = None,
    p: float = 0.0,
    scale: float | None = None,
    *,
    op=None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if query.ndim not in (3, 4):
        # 5D [B, M, G, H, K] GQA/MQA input: SDPA would read G or H as a sequence
        # axis and attend over the wrong dimension without an error.
        raise NotImplementedError("xFormers 5D (grouped) input: fold G and H first")
    four_d = query.ndim == 4
    if four_d:
        # xFormers layout: (Batch, SeqLen, Heads, Dim) -> (Batch, Heads, SeqLen, Dim)
        query, key, value = (t.transpose(1, 2).contiguous()
                             for t in (query, key, value))

    mask, causal = None, False
    if isinstance(attn_bias, LowerTriangularMask):
        causal = True
    elif isinstance(attn_bias, torch.Tensor):
        mask = attn_bias.to(query.dtype)
    elif attn_bias is not None:
        raise NotImplementedError(f"attn_bias {type(attn_bias).__name__}")

    out = F.scaled_dot_product_attention(
        query, key, value, attn_mask=mask, is_causal=causal,
        dropout_p=p if torch.is_grad_enabled() else 0.0, scale=scale,
    )
    if four_d:
        out = out.transpose(1, 2).contiguous()
    return out if output_dtype is None else out.to(output_dtype)
```

Inject module fallback. `sys.modules` serves `from xformers.ops import ...`; `import xformers` followed by `xformers.ops.memory_efficient_attention(...)`, as diffusers calls it, reads the `ops` attribute, so link it too:
```python
import sys
import types

xf_mod = types.ModuleType("xformers")
xf_ops = types.ModuleType("xformers.ops")
xf_fmha = types.ModuleType("xformers.ops.fmha")
xf_attn_bias = types.ModuleType("xformers.ops.fmha.attn_bias")
for mod in (xf_ops, xf_fmha):
    mod.memory_efficient_attention = unwired_memory_efficient_attention
for mod in (xf_ops, xf_fmha, xf_attn_bias):
    mod.LowerTriangularMask = LowerTriangularMask
xf_mod.ops = xf_ops
xf_ops.fmha = xf_fmha
xf_fmha.attn_bias = xf_attn_bias

sys.modules["xformers"] = xf_mod
sys.modules["xformers.ops"] = xf_ops
sys.modules["xformers.ops.fmha"] = xf_fmha
sys.modules["xformers.ops.fmha.attn_bias"] = xf_attn_bias
```

Other xFormers bias classes (`BlockDiagonalMask` and the rest) are left out on purpose: a model that imports one fails at import, where the gap is visible, instead of attending with the wrong mask.

---

## See also

- FlashAttention to SDPA (`index.py get flash-attention-to-sdpa`)
- TensorCore Architecture (`index.py get concept-tensorcore`)