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
# Source: rtl_assist/copperleaf/ops/decode_attn.py (snapshot 2026-10-18)
# Target runtime: PyTorch / TorchTPU on v6e-4 (4-way tensor parallel)

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class CopperLeafAttnSpec:
    """Per-chip attention layout for CopperLeaf on a 4-chip v6e-4 slice.

    Global model has 48 query heads and 8 KV heads; each chip owns one
    tensor-parallel shard (12 query heads, 2 KV heads, 6:1 GQA ratio).
    """

    num_local_q_heads: int = 12
    num_local_kv_heads: int = 2
    head_dim: int = 128
    max_cache_len: int = 16384
    tp_world_size: int = 4
    attn_logit_cap: Optional[float] = None

    @property
    def kv_group_size(self) -> int:
        if self.num_local_q_heads % self.num_local_kv_heads != 0:
            raise ValueError(
                "num_local_q_heads must divide evenly by num_local_kv_heads")
        return self.num_local_q_heads // self.num_local_kv_heads

    @property
    def scale(self) -> float:
        return 1.0 / math.sqrt(self.head_dim)


@dataclass
class StaticKVCache:
    """Pre-allocated static-shape KV buffer to avoid XLA recompiles."""

    k_cache: torch.Tensor  # [batch, num_local_kv_heads, max_cache_len, head_dim]
    v_cache: torch.Tensor  # [batch, num_local_kv_heads, max_cache_len, head_dim]
    cache_pos: torch.Tensor  # [batch], int32 0-indexed slot for current decode token

    @classmethod
    def allocate(cls, batch_size: int, spec: CopperLeafAttnSpec,
                 device: torch.device) -> "StaticKVCache":
        shape = (batch_size, spec.num_local_kv_heads, spec.max_cache_len,
                 spec.head_dim)
        return cls(
            k_cache=torch.zeros(shape, device=device, dtype=torch.bfloat16),
            v_cache=torch.zeros(shape, device=device, dtype=torch.bfloat16),
            cache_pos=torch.zeros((batch_size, ),
                                  device=device,
                                  dtype=torch.int32),
        )


@torch.inference_mode()
def copperleaf_decode_attention(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    cache: StaticKVCache,
    spec: CopperLeafAttnSpec,
) -> torch.Tensor:
    """Single-token incremental attention step over a static KV cache.

    Expects post-RoPE q [B, H_q, 1, D] and k_new/v_new [B, H_kv, 1, D].
    Caller advances cache.cache_pos once per step after all layers run.
    """
    batch_size, num_q_heads, step_len, head_dim = q.shape
    if step_len != 1:
        raise ValueError(
            f"Expected single-token decode query (step_len=1), got {step_len}")
    if num_q_heads != spec.num_local_q_heads or head_dim != spec.head_dim:
        raise ValueError("Query shape does not match CopperLeafAttnSpec")

    # Write current token K/V into the static cache slot without dynamic slicing.
    pos_idx = cache.cache_pos.to(torch.int64).view(batch_size, 1, 1, 1)
    scatter_idx = pos_idx.expand(batch_size, spec.num_local_kv_heads, 1,
                                 head_dim)
    cache.k_cache.scatter_(dim=2, index=scatter_idx, src=k_new)
    cache.v_cache.scatter_(dim=2, index=scatter_idx, src=v_new)

    # TODO(mchen): repeat_interleave + full 16k-slot matmul is the main latency
    # bottleneck on v6e-4 for typical 2k-6k RTL verification prompts.
    k_expanded = cache.k_cache.repeat_interleave(spec.kv_group_size, dim=1)
    v_expanded = cache.v_cache.repeat_interleave(spec.kv_group_size, dim=1)

    scores = torch.matmul(q.float(),
                          k_expanded.float().transpose(-2, -1)) * spec.scale
    if spec.attn_logit_cap is not None:
        scores = spec.attn_logit_cap * torch.tanh(scores / spec.attn_logit_cap)

    positions = torch.arange(spec.max_cache_len,
                             device=q.device,
                             dtype=cache.cache_pos.dtype)
    valid_mask = positions.unsqueeze(0) <= cache.cache_pos.unsqueeze(1)
    scores = scores.masked_fill(~valid_mask[:, None, None, :], -1e9)

    attn_weights = F.softmax(scores, dim=-1).to(q.dtype)
    return torch.matmul(attn_weights, v_expanded)
