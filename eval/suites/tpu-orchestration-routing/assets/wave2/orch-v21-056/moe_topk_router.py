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
"""Straight-through top-k MoE router for Mistral 7B MoE (E=8, top_k=2)."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from megatron.core.transformer.moe.moe_utils import \
    switch_load_balancing_loss_func
from megatron.core.transformer.transformer_config import TransformerConfig


class StraightThroughTopKRoute(torch.autograd.Function):
    """Capacity-bounded top-k routing with an STE backward into router logits."""

    @staticmethod
    def forward(
            ctx,
            logits: torch.Tensor,
            top_k: int,
            capacity_factor: float,
            eps: float = 1e-6
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_tokens, num_experts = logits.shape
        probs = torch.softmax(logits, dim=-1)
        _, topk_indices = torch.topk(probs, k=top_k, dim=-1)
        hard_mask = torch.zeros_like(probs).scatter_(1, topk_indices, 1.0)

        capacity = int(
            math.ceil((num_tokens * top_k / num_experts) * capacity_factor))
        expert_pos = torch.cumsum(hard_mask, dim=0) - 1.0
        cap_mask = hard_mask * (expert_pos < capacity).to(probs.dtype)

        masked_probs = probs * cap_mask
        denom = masked_probs.sum(dim=-1, keepdim=True).clamp_min(eps)
        dispatch_weights = masked_probs / denom

        ctx.save_for_backward(probs, cap_mask)
        ctx.mark_non_differentiable(topk_indices, cap_mask)
        return dispatch_weights, topk_indices, cap_mask

    @staticmethod
    def backward(ctx, grad_dispatch_weights: torch.Tensor, _grad_indices,
                 _grad_mask) -> Tuple[torch.Tensor, None, None, None]:
        probs, cap_mask = ctx.saved_tensors
        grad_out = grad_dispatch_weights.float()

        # Straight-through across the hard top-k/capacity mask into softmax VJP;
        # tokens dropped across every expert carry zero gradient.
        active = (cap_mask.sum(dim=-1, keepdim=True) > 0).to(probs.dtype)
        grad_out = grad_out * active
        dot = (grad_out * probs).sum(dim=-1, keepdim=True)
        grad_logits = probs * (grad_out - dot)
        return grad_logits.to(grad_dispatch_weights.dtype), None, None, None


class MistralMoETopKRouter(nn.Module):
    """NeMo / Megatron-Core top-2 MoE router keeping fp32 gating weights."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.num_experts = config.num_moe_experts
        self.top_k = config.moe_router_topk
        self.capacity_factor = config.moe_expert_capacity_factor or 1.25
        self.aux_loss_coeff = config.moe_aux_loss_coeff
        self.weight = nn.Parameter(
            torch.empty((self.num_experts, config.hidden_size),
                        dtype=torch.float32))
        nn.init.normal_(self.weight, mean=0.0, std=config.init_method_std)

    def forward(
        self, hidden_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat_tokens = hidden_states.reshape(-1, hidden_states.shape[-1])
        logits = F.linear(flat_tokens.float(), self.weight)
        dispatch_weights, topk_indices, cap_mask = StraightThroughTopKRoute.apply(
            logits, self.top_k, self.capacity_factor, 1e-6)
        probs = torch.softmax(logits, dim=-1)
        aux_loss = switch_load_balancing_loss_func(
            probs=probs,
            tokens_per_expert=cap_mask.sum(dim=0),
            total_num_tokens=logits.shape[0],
            topk=self.top_k,
            num_experts=self.num_experts,
            moe_aux_loss_coeff=self.aux_loss_coeff,
        )
        return dispatch_weights.to(hidden_states.dtype), topk_indices, aux_loss


def verify_router_microstep(seq_len: int = 4096,
                            micro_batch: int = 2) -> float:
    """Microstep gradient check for pharma_field_calls_2026_11 Mistral 7B MoE."""
    cfg = TransformerConfig(
        num_layers=32,
        hidden_size=4096,
        num_attention_heads=32,
        num_query_groups=8,
        ffn_hidden_size=14336,
        num_moe_experts=8,
        moe_router_topk=2,
        moe_router_dtype="fp32",
        moe_router_load_balancing_type="aux_loss",
        moe_aux_loss_coeff=1e-2,
        moe_expert_capacity_factor=1.25,
        moe_token_dispatcher_type="alltoall",
        bf16=True,
    )
    router = MistralMoETopKRouter(cfg)
    hidden = torch.randn(seq_len,
                         micro_batch,
                         cfg.hidden_size,
                         dtype=torch.bfloat16,
                         requires_grad=True)
    dispatch_weights, _, aux_loss = router(hidden)
    expert_scores = torch.randn_like(dispatch_weights, dtype=torch.float32)
    loss = (dispatch_weights.float() *
            expert_scores).sum(dim=-1).mean() + aux_loss
    loss.backward()
    assert router.weight.grad is not None and hidden.grad is not None
    return float(loss.detach())
