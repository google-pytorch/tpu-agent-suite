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
"""Llama 3.1 70B incremental-decode rotary embedding and paged KV update.

Extracted from GPU vLLM attention layer for TP=4 shard geometry on v7x-4
(16 Q heads, 2 KV heads, head_dim=128, bf16 activations, fp32 freq table).
"""

import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn


@dataclass(frozen=True)
class DecodeRoPEConfig:
    num_q_heads: int = 16
    num_kv_heads: int = 2
    head_dim: int = 128
    rope_theta: float = 500000.0
    max_position_embeddings: int = 131072
    orig_max_position_embeddings: int = 8192
    scaling_factor: float = 8.0
    low_freq_factor: float = 1.0
    high_freq_factor: float = 4.0
    block_size: int = 16
    tp_size: int = 4


def _rotate_neox(x: torch.Tensor, cos: torch.Tensor,
                 sin: torch.Tensor) -> torch.Tensor:
    orig_dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    x1, x2 = x_fp32.chunk(2, dim=-1)
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.cat((out1, out2), dim=-1).to(orig_dtype)


class Llama3DecodeRoPE(nn.Module):
    """Stateless decode RoPE + paged KV write op (no trainable parameters)."""

    def __init__(self,
                 cfg: DecodeRoPEConfig | None = None,
                 device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.cfg = cfg or DecodeRoPEConfig()
        cache = self._build_cos_sin_cache(self.cfg, device=device)
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    @staticmethod
    def _build_cos_sin_cache(cfg: DecodeRoPEConfig,
                             device: torch.device | str) -> torch.Tensor:
        dim_idx = torch.arange(0,
                               cfg.head_dim,
                               2,
                               dtype=torch.float32,
                               device=device)
        inv_freq = 1.0 / (cfg.rope_theta**(dim_idx / cfg.head_dim))

        # Piecewise Llama 3.1 RoPE scaling (matches vLLM Llama3RotaryEmbedding).
        low_wavelen = cfg.orig_max_position_embeddings / cfg.low_freq_factor
        high_wavelen = cfg.orig_max_position_embeddings / cfg.high_freq_factor
        wavelen = 2.0 * math.pi / inv_freq

        scaled_low = inv_freq / cfg.scaling_factor
        smooth = (cfg.orig_max_position_embeddings / wavelen -
                  cfg.low_freq_factor) / (cfg.high_freq_factor -
                                          cfg.low_freq_factor)
        smooth_freq = (1.0 - smooth) * scaled_low + smooth * inv_freq

        inv_freq = torch.where(wavelen > low_wavelen, scaled_low, inv_freq)
        is_medium = (wavelen <= low_wavelen) & (wavelen >= high_wavelen)
        inv_freq = torch.where(is_medium, smooth_freq, inv_freq)

        positions = torch.arange(cfg.max_position_embeddings,
                                 dtype=torch.float32,
                                 device=device)
        freqs = torch.outer(positions, inv_freq)  # [max_pos, head_dim // 2]
        return torch.cat((freqs.cos(), freqs.sin()), dim=-1).contiguous()

    @torch.inference_mode()
    def forward(
        self,
        positions: torch.Tensor,  # [B] int32, S=1 token index per request
        query: torch.Tensor,  # [B, 16, 128] bf16
        key: torch.Tensor,  # [B, 2, 128] bf16
        value: torch.Tensor,  # [B, 2, 128] bf16
        k_cache: torch.Tensor,  # [num_blocks, 16, 2, 128] bf16
        v_cache: torch.Tensor,  # [num_blocks, 16, 2, 128] bf16
        slot_mapping: torch.Tensor,  # [B] int32 (-1 for padded slots)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Unfused gather + split creates redundant HBM passes when lowered naively.
        cos_sin = self.cos_sin_cache.index_select(0, positions.to(torch.int64))
        cos, sin = cos_sin.chunk(2, dim=-1)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)

        q_rot = _rotate_neox(query, cos, sin)
        k_rot = _rotate_neox(key, cos, sin)

        # Redirect padded (-1) slots to reserved tail slot for static XLA shapes.
        block_size = self.cfg.block_size
        pad_slot = k_cache.shape[0] * block_size - 1
        safe_slot = torch.where(slot_mapping >= 0, slot_mapping, pad_slot)
        block_idx = torch.div(safe_slot, block_size, rounding_mode="floor")
        block_offset = safe_slot - block_idx * block_size
        k_cache[block_idx, block_offset] = k_rot
        v_cache[block_idx, block_offset] = value
        return q_rot, k_rot
