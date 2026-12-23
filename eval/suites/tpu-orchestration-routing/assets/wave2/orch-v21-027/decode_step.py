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

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

DEFAULT_CKPT_DIR = "/checkpoints/chaptering-dec-2025-10"
DEFAULT_MAX_SEQ_LEN = 4096
RMS_NORM_EPS = 1e-6


class KVCache(NamedTuple):
    k: jax.Array  # [num_layers, batch, max_seq_len, num_heads, head_dim]
    v: jax.Array  # [num_layers, batch, max_seq_len, num_heads, head_dim]
    step: jax.Array  # scalar int32 decode position


class LayerWeights(NamedTuple):
    # Stacked on axis 0 by num_layers in DecodeWeights; sliced per layer in scan.
    attn_norm: jax.Array  # [d_model]
    wq: jax.Array  # [d_model, num_heads, head_dim]
    wk: jax.Array  # [d_model, num_heads, head_dim]
    wv: jax.Array  # [d_model, num_heads, head_dim]
    wo: jax.Array  # [num_heads, head_dim, d_model]
    ffn_norm: jax.Array  # [d_model]
    w_gate: jax.Array  # [d_model, ffn_dim]
    w_up: jax.Array  # [d_model, ffn_dim]
    w_down: jax.Array  # [ffn_dim, d_model]


class DecodeWeights(NamedTuple):
    # Loaded from f"{DEFAULT_CKPT_DIR}/params.safetensors" in host startup.
    embed: jax.Array  # [vocab_size, d_model]
    pos_embed: jax.Array  # [max_seq_len, d_model]
    layers: LayerWeights
    final_norm: jax.Array  # [d_model]
    lm_head: jax.Array  # [d_model, vocab_size]


def init_kv_cache(
    num_layers: int,
    batch_size: int,
    num_heads: int,
    head_dim: int,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> KVCache:
    shape = (num_layers, batch_size, max_seq_len, num_heads, head_dim)
    zeros = jnp.zeros(shape, dtype=dtype)
    return KVCache(k=zeros, v=jnp.zeros_like(zeros), step=jnp.int32(0))


def _rms_norm(x: jax.Array, scale: jax.Array) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(
        jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + RMS_NORM_EPS)
    return (x_f32 * inv_rms).astype(x.dtype) * scale


def swiglu_forward_proj(x: jax.Array, w_gate: jax.Array, w_up: jax.Array,
                        w_down: jax.Array) -> jax.Array:
    # Unfused path materializes separate gate/up activations before down-proj.
    gate = jnp.matmul(x, w_gate, preferred_element_type=jnp.float32)
    up = jnp.matmul(x, w_up, preferred_element_type=jnp.float32)
    hidden = (jax.nn.silu(gate) * up).astype(x.dtype)
    return jnp.matmul(hidden, w_down,
                      preferred_element_type=jnp.float32).astype(x.dtype)


def _decode_attention(
        h: jax.Array, layer_w: LayerWeights, k_cache: jax.Array,
        v_cache: jax.Array,
        step: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    q = jnp.einsum("bd,dhk->bhk", h, layer_w.wq)
    k = jnp.einsum("bd,dhk->bhk", h, layer_w.wk)
    v = jnp.einsum("bd,dhk->bhk", h, layer_w.wv)
    k_updated = jax.lax.dynamic_update_slice(k_cache, k[:, None, :, :],
                                             (0, step, 0, 0))
    v_updated = jax.lax.dynamic_update_slice(v_cache, v[:, None, :, :],
                                             (0, step, 0, 0))
    inv_scale = 1.0 / jnp.sqrt(jnp.asarray(q.shape[-1], dtype=jnp.float32))
    scores = jnp.einsum("bhk,bthk->bht", q.astype(jnp.float32),
                        k_updated.astype(jnp.float32)) * inv_scale
    valid_mask = jnp.arange(k_updated.shape[1], dtype=jnp.int32) <= step
    scores = jnp.where(valid_mask[None, None, :], scores, -1e9)
    probs = jax.nn.softmax(scores, axis=-1).astype(v_updated.dtype)
    ctx = jnp.einsum("bht,bthk->bhk", probs, v_updated)
    return jnp.einsum("bhk,hkd->bd", ctx, layer_w.wo), k_updated, v_updated


@functools.partial(jax.jit, donate_argnums=(1, ))
def decode_step(token_ids: jax.Array, cache: KVCache,
                weights: DecodeWeights) -> tuple[jax.Array, KVCache]:
    x = weights.embed[token_ids] + weights.pos_embed[cache.step]

    def _layer_body(carry: jax.Array,
                    layer_inputs: tuple[LayerWeights, jax.Array, jax.Array]):
        layer_w, k_layer, v_layer = layer_inputs
        attn_out, k_new, v_new = _decode_attention(
            _rms_norm(carry, layer_w.attn_norm), layer_w, k_layer, v_layer,
            cache.step)
        carry = carry + attn_out
        ffn_out = swiglu_forward_proj(_rms_norm(carry, layer_w.ffn_norm),
                                      layer_w.w_gate, layer_w.w_up,
                                      layer_w.w_down)
        return carry + ffn_out, (k_new, v_new)

    x, (new_k, new_v) = jax.lax.scan(_layer_body, x,
                                     (weights.layers, cache.k, cache.v))
    logits = jnp.matmul(_rms_norm(x, weights.final_norm),
                        weights.lm_head,
                        preferred_element_type=jnp.float32)
    next_step = cache.step + jnp.asarray(1, dtype=cache.step.dtype)
    return logits, KVCache(k=new_k, v=new_v, step=next_step)
