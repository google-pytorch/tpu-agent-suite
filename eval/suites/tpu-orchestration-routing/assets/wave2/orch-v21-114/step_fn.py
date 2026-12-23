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
from __future__ import annotations

import torch
import triton
import triton.language as tl
from transformers import (AutoConfig, DynamicCache, LogitsProcessor,
                          LogitsProcessorList, TextGenerationPipeline)

CHECKPOINT_DIR = "/checkpoints/hotel-review-2026-03"
DEFAULT_REPETITION_PENALTY = 1.15


@triton.jit
def _repetition_penalty_fwd_kernel(
    in_scores_ptr,
    out_scores_ptr,
    input_ids_ptr,
    stride_in_b,
    stride_out_b,
    stride_ids_b,
    vocab_size,
    seq_len,
    penalty,
    pad_token_id,
    BLOCK_T: tl.constexpr,
):
    pid_b = tl.program_id(axis=0).to(tl.int64)
    offs_t = tl.program_id(axis=1) * BLOCK_T + tl.arange(0, BLOCK_T)
    in_bounds = offs_t < seq_len

    tok_ids = tl.load(input_ids_ptr + pid_b * stride_ids_b + offs_t,
                      mask=in_bounds,
                      other=pad_token_id)
    valid = in_bounds & (tok_ids >= 0) & (tok_ids < vocab_size) & (
        tok_ids != pad_token_id)
    safe_tok = tl.where(valid, tok_ids, 0).to(tl.int64)

    # Read from immutable in_scores so duplicate prefix tokens are penalized once.
    raw = tl.load(in_scores_ptr + pid_b * stride_in_b + safe_tok,
                  mask=valid,
                  other=0.0)
    val_f32 = raw.to(tl.float32)
    adjusted = tl.where(val_f32 < 0.0, val_f32 * penalty, val_f32 / penalty)
    tl.store(out_scores_ptr + pid_b * stride_out_b + safe_tok,
             adjusted.to(raw.dtype),
             mask=valid)


@torch.inference_mode()
def apply_repetition_penalty_fwd(
    scores: torch.Tensor,
    input_ids: torch.Tensor,
    penalty: float,
    pad_token_id: int = -1,
) -> torch.Tensor:
    if penalty <= 0.0:
        raise ValueError(f"penalty must be positive, got {penalty}")
    if scores.ndim != 2 or input_ids.ndim != 2 or scores.shape[
            0] != input_ids.shape[0]:
        raise ValueError(
            "Expected 2D [batch, vocab] scores and [batch, seq] input_ids")

    seq_len = input_ids.shape[1]
    if penalty == 1.0 or seq_len == 0:
        return scores

    in_scores, ids = scores.contiguous(), input_ids.contiguous()
    out_scores = in_scores.clone()
    batch_size, vocab_size = in_scores.shape
    block_t = 256
    grid = (batch_size, triton.cdiv(seq_len, block_t))

    _repetition_penalty_fwd_kernel[grid](
        in_scores,
        out_scores,
        ids,
        in_scores.stride(0),
        out_scores.stride(0),
        ids.stride(0),
        vocab_size,
        seq_len,
        float(penalty),
        int(pad_token_id),
        BLOCK_T=block_t,
        num_warps=4,
    )
    return out_scores


class FusedRepetitionPenaltyProcessor(LogitsProcessor):

    def __init__(
        self,
        penalty: float = DEFAULT_REPETITION_PENALTY,
        pad_token_id: int = -1,
        kv_cache: DynamicCache | None = None,
    ) -> None:
        if penalty <= 0.0:
            raise ValueError(f"penalty must be positive, got {penalty}")
        self.penalty = float(penalty)
        self.pad_token_id = int(pad_token_id)
        self.kv_cache = kv_cache

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str = CHECKPOINT_DIR,
        penalty: float = DEFAULT_REPETITION_PENALTY,
        kv_cache: DynamicCache | None = None,
    ) -> FusedRepetitionPenaltyProcessor:
        cfg = AutoConfig.from_pretrained(checkpoint_dir)
        pad_id = -1 if cfg.pad_token_id is None else int(cfg.pad_token_id)
        return cls(penalty=penalty, pad_token_id=pad_id, kv_cache=kv_cache)

    @torch.inference_mode()
    def __call__(self, input_ids: torch.LongTensor,
                 scores: torch.FloatTensor) -> torch.FloatTensor:
        # Runs once per incremental decode step on [batch, vocab] next-token logits.
        cache_len = self.kv_cache.get_seq_length(
        ) if self.kv_cache is not None else 0
        active_ids = input_ids[:,
                               -cache_len:] if 0 < cache_len < input_ids.shape[
                                   1] else input_ids
        return apply_repetition_penalty_fwd(scores, active_ids, self.penalty,
                                            self.pad_token_id)


def build_pipeline_decode_kwargs(
    pipe: TextGenerationPipeline,
    penalty: float = DEFAULT_REPETITION_PENALTY,
    max_new_tokens: int = 192,
) -> dict[str, object]:
    # Build per request so each incremental decode starts with a fresh KV cache.
    kv_cache = DynamicCache()
    tok_pad = getattr(pipe.tokenizer, "pad_token_id",
                      None) if pipe.tokenizer is not None else None
    pad_id = tok_pad if tok_pad is not None else getattr(
        pipe.model.config, "pad_token_id", None)
    processor = FusedRepetitionPenaltyProcessor(
        penalty, -1 if pad_id is None else int(pad_id), kv_cache)
    return {
        "use_cache": True,
        "past_key_values": kv_cache,
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "return_full_text": False,
        "logits_processor": LogitsProcessorList([processor]),
    }
