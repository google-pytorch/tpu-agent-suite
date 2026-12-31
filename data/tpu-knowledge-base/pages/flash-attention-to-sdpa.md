---
title: FlashAttention to Native PyTorch SDPA Conversion
type: playbook
tags:
- onboarding
- attention
- flash-attention
- fa2
- fa3
- sdpa
- pallas
- cuda-unwiring
created: 2026-08-08
updated: 2026-11-18
sources: 2
human_reviewed: true
aliases:
- flash_attn_unwiring
- fa2_to_sdpa
- fa3_to_sdpa
target_imports:
- flash_attn
- flash_attn_interface
---
# FlashAttention to Native PyTorch SDPA Conversion

This playbook provides actionable recipes to unwire FlashAttention-2 and FlashAttention-3 (Hopper/CUDA-only `.cu` kernels) into native PyTorch `torch.nn.functional.scaled_dot_product_attention` (SDPA), which compiles natively to TPU MXU and Pallas kernels via OpenXLA.

---

## Applies when

- Preflight check flags `flash_attn`, `flash_attn_interface`, or `AttentionBackend.FA3`.
- Model runtime crashes with `ModuleNotFoundError: No module named 'flash_attn'`.
- Codebase contains assertions requiring FlashAttention for KV-cache operations (e.g. `assert self.kv_cache is None, 'kv_cache requires fa3'`).

---

## Steps & Transformation Recipes

### Step 1: Handle Input Tensor Transposition $(B, L, H, D) \leftrightarrow (B, H, L, D)$
FlashAttention expects input tensors in `(Batch, SeqLen, NumHeads, HeadDim)` layout, while PyTorch's native SDPA expects `(Batch, NumHeads, SeqLen, HeadDim)`.

Replace `flash_attn_func` calls with the wrapper below. It keeps `flash_attn_func`'s full signature, and carries over three behaviours SDPA does not share by default: grouped-query K/V with fewer heads than Q (`enable_gqa`), a causal mask aligned to the bottom-right corner when `seqlen_q != seqlen_k` (SDPA's `is_causal` is top-left), and sliding-window `window_size`. Softcapping, ALiBi and returned attention probabilities have no SDPA argument, so it raises rather than silently computing different attention:
```python
import torch
import torch.nn.functional as F


def _fa_mask(sq, sk, causal, window_size, device):
    """flash_attn's mask: query i sees keys in
    [i + sk - sq - left, i + sk - sq + right]; causal means right = 0."""
    left, right = window_size
    if causal:
        right = 0
    i = torch.arange(sq, device=device)[:, None] + (sk - sq)
    j = torch.arange(sk, device=device)[None, :]
    mask = torch.ones(sq, sk, dtype=torch.bool, device=device)
    if right >= 0:
        mask &= j <= i + right
    if left >= 0:
        mask &= j >= i - left
    return mask


def _unsupported(window_size, softcap, alibi_slopes, return_attn_probs):
    if softcap or alibi_slopes is not None or return_attn_probs:
        raise NotImplementedError(
            "softcap / alibi_slopes / return_attn_probs: write the attention "
            "out explicitly (scores, bias, softmax) instead of SDPA")


def unwired_flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: torch.Tensor | None = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
) -> torch.Tensor:
    _unsupported(window_size, softcap, alibi_slopes, return_attn_probs)
    # 1. Transpose from (Batch, SeqLen, NumHeads, HeadDim) -> (Batch, NumHeads, SeqLen, HeadDim)
    q = q.transpose(1, 2).contiguous()
    k = k.transpose(1, 2).contiguous()
    v = v.transpose(1, 2).contiguous()
    sq, sk = q.shape[-2], k.shape[-2]

    # 2. SDPA's own causal path covers the square causal case; anything else
    #    gets flash_attn's bottom-right-aligned mask.
    mask = None
    if tuple(window_size) != (-1, -1) or (causal and sq != sk):
        mask = _fa_mask(sq, sk, causal, window_size, q.device)
        causal = False

    # 3. Native PyTorch SDPA (lowered to TPU MXU / Pallas)
    out = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=mask,
        dropout_p=dropout_p if torch.is_grad_enabled() else 0.0,
        is_causal=causal,
        scale=softmax_scale,
        enable_gqa=q.shape[1] != k.shape[1],
    )

    # 4. Transpose back to (Batch, SeqLen, NumHeads, HeadDim)
    return out.transpose(1, 2).contiguous()
```

`flash_attn_varlen_func` is a different call: its Q/K/V are packed `(total_tokens, NumHeads, HeadDim)` with sequence boundaries in `cu_seqlens_q` / `cu_seqlens_k`, so `unwired_flash_attn_func` cannot stand in for it. Run the packed batch as one sequence with a block-diagonal mask, which keeps shapes static; the mask is `total_q x total_k`, so for long packed batches pad to fixed-length batches instead (see the Mappings Table):
```python
def unwired_flash_attn_varlen_func(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
    dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1),
    softcap=0.0, alibi_slopes=None, deterministic=False,
    return_attn_probs=False, block_table=None,
):
    _unsupported(window_size, softcap, alibi_slopes, return_attn_probs)
    if tuple(window_size) != (-1, -1) or block_table is not None:
        raise NotImplementedError("window_size / block_table with varlen")
    tq, tk = q.shape[0], k.shape[0]
    n = cu_seqlens_q.numel() - 1
    pos_q = torch.arange(tq, device=q.device)
    pos_k = torch.arange(tk, device=q.device)
    # Static-shape padding past cu_seqlens[-1] belongs to no sequence: clamp its
    # segment index and mask it out (those rows come back as zeros).
    valid_q = pos_q < cu_seqlens_q[-1]
    valid_k = pos_k < cu_seqlens_k[-1]
    seg_q = torch.searchsorted(cu_seqlens_q[1:], pos_q, right=True).clamp(max=n - 1)
    seg_k = torch.searchsorted(cu_seqlens_k[1:], pos_k, right=True).clamp(max=n - 1)
    mask = (seg_q[:, None] == seg_k[None, :]) & valid_q[:, None] & valid_k[None, :]
    if causal:  # bottom-right aligned within each sequence
        len_q = (cu_seqlens_q[1:] - cu_seqlens_q[:-1])[seg_q]
        len_k = (cu_seqlens_k[1:] - cu_seqlens_k[:-1])[seg_q]
        i = pos_q - cu_seqlens_q[seg_q] + len_k - len_q
        j = pos_k - cu_seqlens_k[seg_k]
        mask &= j[None, :] <= i[:, None]
    # (T, H, D) -> (1, H, T, D)
    q, k, v = (t.transpose(0, 1).unsqueeze(0).contiguous() for t in (q, k, v))
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask,
        dropout_p=dropout_p if torch.is_grad_enabled() else 0.0,
        scale=softmax_scale, enable_gqa=q.shape[1] != k.shape[1],
    )
    return out.squeeze(0).transpose(0, 1).contiguous()
```

### Step 2: Global Module Monkey-Patching for Remote Hugging Face Code
When models use `trust_remote_code=True`, inject dummy `flash_attn` module definitions into `sys.modules` before instantiating the model. `sys.modules` serves `from flash_attn.flash_attn_interface import ...`; `import flash_attn` followed by `flash_attn.flash_attn_interface.X` reads attributes, so link the submodules too:
```python
import sys
import types

fa_module = types.ModuleType("flash_attn")
fa_module.flash_attn_func = unwired_flash_attn_func
fa_module.flash_attn_varlen_func = unwired_flash_attn_varlen_func
fa_modules = types.ModuleType("flash_attn.modules")
fa_mha = types.ModuleType("flash_attn.modules.mha")
fa_module.flash_attn_interface = fa_module
fa_module.modules = fa_modules
fa_modules.mha = fa_mha

# Register aliases
sys.modules["flash_attn"] = fa_module
sys.modules["flash_attn.flash_attn_interface"] = fa_module
sys.modules["flash_attn.modules"] = fa_modules
sys.modules["flash_attn.modules.mha"] = fa_mha
```

### Step 3: Handling FlashAttention-3 (FA3) & KV-Cache Assertions
In architectures that hardcode `AttentionBackend.FA3`:
1. Override the model's attention backend enum to its SDPA member (e.g. `AttentionBackend.SDPA_MATH` or `AttentionBackend.SDPA_FLASH`; the names are the model's, not PyTorch's). PyTorch's own SDPA backend selector is `torch.nn.attention.sdpa_kernel` with `SDPBackend` members.
2. For generation without native Pallas KV-cache, bypass assertions by executing full-sequence autoregressive concatenation over SDPA.

---

## Mappings Table

| CUDA Construct | TorchTPU Equivalent | Caveats & Notes |
| :--- | :--- | :--- |
| `flash_attn_func(q, k, v, causal=...)` | `F.scaled_dot_product_attention` | Must transpose dimensions 1 and 2 before and after SDPA. |
| `flash_attn_varlen_func(...)` | `unwired_flash_attn_varlen_func` (block-diagonal mask), or padded batched SDPA | Pad sequences to static batch lengths for optimal OpenXLA cache hits. |
| `AttentionBackend.FA3` | The model's SDPA backend (e.g. `AttentionBackend.SDPA_MATH`) | SDPA runs on every generation TorchTPU supports: v5e, v5p, v6e and v7x. |

---

## Common Pitfalls

> [!CAUTION]
> **Missing `.contiguous()` after Transpose:**
> Calling `transpose(1, 2)` creates non-contiguous tensor strides. Failing to call `.contiguous()` before SDPA will cause XLA graph lowering errors.

---

## Verification

- **Numerical Check:** Run forward pass with identical weights on CPU and TPU; assert $\text{MSE}(y_{\text{tpu}}, y_{\text{cpu}}) < 10^{-5}$.
- **Compilation Check:** Confirm steady-state OpenXLA compilation cache hits without graph recompilation thrashing.

---

## See also

- TensorCore Architecture (`index.py get concept-tensorcore`)
- MXU Matmul Unit (`index.py get concept-mxu`)
- Static Shapes & Tracing (`index.py get playbook-static-shapes-and-tracing`)
- TPU v6e (Trillium) Hardware Specs (`index.py get hw-tpu-v6e`)

---

## Sources

- `2025-scaling-book-tpus` — Section on systolic arrays and attention tiling.
