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
import torch
import triton
import triton.language as tl

# Matches vllm.attention.backends.utils.PAD_SLOT_ID for CUDA-graph decode padding.
PAD_SLOT_ID = -1
_CACHE_DTYPES = ("auto", "fp8", "fp8_e4m3")


@triton.jit
def _paged_kv_cache_update_kernel(
    key_ptr,
    value_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slot_mapping_ptr,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vt,
    stride_vh,
    stride_vd,
    stride_kcb,
    stride_kcp,
    stride_kch,
    stride_kcd,
    stride_vcb,
    stride_vcp,
    stride_vch,
    stride_vcd,
    inv_k_scale,
    inv_v_scale,
    head_dim,
    PAGE_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    APPLY_FP8_SCALE: tl.constexpr,
):
    tok_idx = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1).to(tl.int64)

    slot_idx = tl.load(slot_mapping_ptr + tok_idx)
    if slot_idx < 0:
        return

    block_idx = slot_idx // PAGE_SIZE
    block_offset = slot_idx % PAGE_SIZE
    d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d_offs < head_dim

    # Incoming K/V may be non-contiguous slices from a fused qkv_proj output.
    k_src = tok_idx * stride_kt + head_idx * stride_kh + d_offs * stride_kd
    v_src = tok_idx * stride_vt + head_idx * stride_vh + d_offs * stride_vd

    # vLLM NHD paged layout: [num_blocks, block_size, num_kv_heads, head_dim].
    k_dst = block_idx * stride_kcb + block_offset * stride_kcp + head_idx * stride_kch + d_offs * stride_kcd
    v_dst = block_idx * stride_vcb + block_offset * stride_vcp + head_idx * stride_vch + d_offs * stride_vcd

    k_vec = tl.load(key_ptr + k_src, mask=d_mask, other=0.0)
    v_vec = tl.load(value_ptr + v_src, mask=d_mask, other=0.0)
    if APPLY_FP8_SCALE:
        k_vec = k_vec.to(tl.float32) * inv_k_scale
        v_vec = v_vec.to(tl.float32) * inv_v_scale

    tl.store(key_cache_ptr + k_dst,
             k_vec.to(key_cache_ptr.dtype.element_ty),
             mask=d_mask)
    tl.store(value_cache_ptr + v_dst,
             v_vec.to(value_cache_ptr.dtype.element_ty),
             mask=d_mask)


@torch.inference_mode()
def reshape_and_cache_decode(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache_dtype: str = "auto",
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> None:
    """Scatter decoded K/V tokens into vLLM's unified paged KV cache.

    Expects kv_cache shape [2, num_blocks, block_size, num_kv_heads, head_dim]
    for Gemma 4 27B incremental decode (head_dim=256, block_size=16). Entries in
    slot_mapping equal to PAD_SLOT_ID (-1) are skipped without writing.
    """
    if kv_cache_dtype not in _CACHE_DTYPES:
        raise ValueError(f"Unsupported kv_cache_dtype: {kv_cache_dtype}")
    if key.ndim != 3 or value.shape != key.shape:
        raise ValueError(
            "key and value must have shape [num_tokens, num_kv_heads, head_dim]"
        )
    if kv_cache.ndim != 5 or kv_cache.shape[0] != 2:
        raise ValueError(
            "kv_cache must have shape [2, num_blocks, block_size, num_kv_heads, head_dim]"
        )
    if slot_mapping.ndim != 1 or slot_mapping.shape[0] != key.shape[0]:
        raise ValueError("slot_mapping must have shape [num_tokens]")
    if slot_mapping.dtype != torch.int64 or not slot_mapping.is_contiguous():
        raise ValueError("slot_mapping must be a contiguous int64 tensor")

    num_tokens, num_kv_heads, head_dim = key.shape
    if num_tokens == 0:
        return
    key_cache, value_cache = kv_cache[0], kv_cache[1]
    _, block_size, cache_heads, cache_dim = key_cache.shape
    if cache_heads != num_kv_heads or cache_dim != head_dim:
        raise ValueError(
            "kv_cache head dimensions do not match key/value projections")

    apply_fp8 = kv_cache_dtype in ("fp8", "fp8_e4m3")
    if apply_fp8 and (k_scale <= 0.0 or v_scale <= 0.0):
        raise ValueError("FP8 KV cache scales must be positive")
    block_d = triton.next_power_of_2(head_dim)

    _paged_kv_cache_update_kernel[(num_tokens, num_kv_heads)](
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        *key.stride(),
        *value.stride(),
        *key_cache.stride(),
        *value_cache.stride(),
        1.0 / k_scale if apply_fp8 else 1.0,
        1.0 / v_scale if apply_fp8 else 1.0,
        head_dim,
        PAGE_SIZE=block_size,
        BLOCK_D=block_d,
        APPLY_FP8_SCALE=apply_fp8,
        num_warps=4 if block_d <= 256 else 8,
    )
