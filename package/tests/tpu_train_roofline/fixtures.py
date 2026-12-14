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
"""Shared model architecture fixtures for analytic_roofline tests."""

from __future__ import annotations

import copy
from typing import Any


def comp(
    comp_id: str,
    component: str,
    layer_count: str = "L",
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Builds a concise component entry dictionary for custom analytic_roofline specs."""
    entry: dict[str, Any] = {
        "id": comp_id,
        "component": component,
        "layer_count": layer_count,
    }
    if params:
        entry["params"] = params
    return entry


DENSE_GQA_COMPS: list[dict[str, Any]] = [
    comp("tok_embed", "embedding/token_embedding", "1"),
    comp("gqa_attn", "attention/gqa", "L"),
    comp("dense_ffn", "ffn/dense_ffn", "L"),
    comp("rmsnorm_blocks", "norm/rmsnorm", "L"),
    comp("lm_head", "head/lm_head", "1"),
]

# Public Hugging Face config.json shapes shared across roofline unit tests:
# - deepseek_v3_mla: https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json
# - kimi_k2_5: https://huggingface.co/moonshotai/Kimi-K2.5/blob/main/config.json
# - gemma4_26b: https://huggingface.co/google/gemma-4-26B-A4B/blob/main/config.json
# - gemma4_31b: https://huggingface.co/google/gemma-4-31B/blob/main/config.json
# - gpt_oss_120b: https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json
# - qwen3_5_397b: https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json
# - llama3_8b: https://huggingface.co/meta-llama/Meta-Llama-3-8B/blob/main/config.json
# - llama3_70b / llama3_1_70b: https://huggingface.co/meta-llama/Llama-3.1-70B/blob/main/config.json
# - llama3_1_405b: https://huggingface.co/meta-llama/Llama-3.1-405B/blob/main/config.json
# - mixtral_8x7b: https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/main/config.json
MODEL_ARCH_FIXTURES: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {
    "deepseek_v3_mla": (
        {
            "D": 7168,
            "V": 129280,
            "L": 61,
            "L_dense": 3,
            "L_moe": 58,
            "H_q": 128,
            "D_cq": 1536,
            "D_c": 512,
            "D_nope": 128,
            "D_rope": 64,
            "D_v": 128,
            "F": 18432,
            "E": 256,
            "K": 8,
            "E_shared": 1,
            "F_expert": 2048,
            "F_shared": 2048
        },
        [
            comp("tok_embed", "embedding/token_embedding", "1"),
            comp("mla_attn", "attention/mla", "L"),
            comp("dense_ffn_first3", "ffn/dense_ffn", "L_dense"),
            comp("moe_ffn", "ffn/moe", "L_moe"),
            comp("rmsnorm_blocks", "norm/rmsnorm", "L"),
            comp("lm_head", "head/lm_head", "1")
        ],
    ),
    "kimi_k2_5": (
        {
            "D": 7168,
            "V": 163840,
            "L": 61,
            "L_dense": 1,
            "L_moe": 60,
            "H_q": 64,
            "H_kv": 64,
            "D_cq": 1536,
            "D_c": 512,
            "D_nope": 128,
            "D_rope": 64,
            "D_v": 128,
            "F": 18432,
            "E": 384,
            "K": 8,
            "E_shared": 1,
            "F_expert": 2048,
            "F_shared": 2048
        },
        [
            comp("tok_embed", "embedding/token_embedding", "1"),
            comp("mla_attn", "attention/mla", "L"),
            comp("dense_ffn_first1", "ffn/dense_ffn", "L_dense"),
            comp("moe_ffn", "ffn/moe", "L_moe"),
            comp("rmsnorm_blocks", "norm/rmsnorm", "L"),
            comp("lm_head", "head/lm_head", "1")
        ],
    ),
    "gemma4_26b": (
        {
            "D": 2816,
            "V": 262144,
            "L": 30,
            "L_swa": 25,
            "L_global": 5,
            "H_q": 16,
            "H_kv": 8,
            "D_h": 256,
            "H_kv_global": 2,
            "D_h_global": 512,
            "W_swa": 1024,
            "E": 128,
            "K": 8,
            "E_shared": 1,
            "F_expert": 704,
            "F_shared": 2112
        },
        [
            comp("tok_embed", "embedding/token_embedding", "1"),
            comp("swa_attn", "attention/swa", "L_swa"),
            comp(
                "global_gqa_attn", "attention/gqa", "L_global", {
                    "h_kv_sym": "H_kv_global",
                    "d_h_sym": "D_h_global",
                    "attention_k_eq_v": True
                }),
            comp("moe_ffn", "ffn/moe", "L"),
            comp("rmsnorm_blocks", "norm/rmsnorm", "L"),
            comp("lm_head", "head/lm_head", "1", {"tied_embeddings": True})
        ],
    ),
    "gemma4_31b": (
        {
            "D": 5376,
            "V": 262144,
            "L": 60,
            "L_swa": 50,
            "L_global": 10,
            "H_q": 32,
            "H_kv": 16,
            "D_h": 256,
            "H_kv_global": 4,
            "D_h_global": 512,
            "W_swa": 1024,
            "F": 21504
        },
        [
            comp("tok_embed", "embedding/token_embedding", "1"),
            comp("swa_attn", "attention/swa", "L_swa"),
            comp(
                "global_gqa_attn", "attention/gqa", "L_global", {
                    "h_kv_sym": "H_kv_global",
                    "d_h_sym": "D_h_global",
                    "attention_k_eq_v": True
                }),
            comp("dense_ffn", "ffn/dense_ffn", "L"),
            comp("rmsnorm_blocks", "norm/rmsnorm", "L"),
            comp("lm_head", "head/lm_head", "1", {"tied_embeddings": True})
        ],
    ),
    "gpt_oss_120b": (
        {
            "D": 2880,
            "V": 201088,
            "L": 36,
            "L_swa": 18,
            "L_global": 18,
            "H_q": 64,
            "H_kv": 8,
            "D_h": 64,
            "W_swa": 128,
            "E": 128,
            "K": 4,
            "E_shared": 0,
            "F_expert": 2880,
            "F_shared": 0
        },
        [
            comp("tok_embed", "embedding/token_embedding", "1"),
            comp("swa_attn", "attention/swa", "L_swa"),
            comp("global_gqa_attn", "attention/gqa", "L_global"),
            comp("moe_ffn", "ffn/moe", "L"),
            comp("rmsnorm_blocks", "norm/rmsnorm", "L"),
            comp("lm_head", "head/lm_head", "1")
        ],
    ),
    "qwen3_5_397b": (
        {
            "D": 4096,
            "V": 248320,
            "L": 60,
            "L_gdn": 45,
            "L_gqa": 15,
            "H_q": 32,
            "H_kv": 2,
            "D_h": 256,
            "H_k_lin": 16,
            "H_v_lin": 64,
            "D_k_lin": 128,
            "D_v_lin": 128,
            "K_conv": 4,
            "E": 512,
            "K": 10,
            "E_shared": 1,
            "F_expert": 1024,
            "F_shared": 1024
        },
        [
            comp("tok_embed", "embedding/token_embedding", "1"),
            comp("gdn_attn", "attention/gdn", "L_gdn"),
            comp("full_gqa_attn", "attention/gqa", "L_gqa",
                 {"use_output_gate": True}),
            comp("moe_ffn", "ffn/moe", "L", {"shared_expert_gated": True}),
            comp("rmsnorm_blocks", "norm/rmsnorm", "L"),
            comp("lm_head", "head/lm_head", "1")
        ],
    ),
    "llama3_8b": (
        {
            "D": 4096,
            "F": 14336,
            "L": 32,
            "H_q": 32,
            "H_kv": 8,
            "D_h": 128,
            "V": 128256
        },
        DENSE_GQA_COMPS,
    ),
    "llama3_70b": (
        {
            "D": 8192,
            "F": 28672,
            "L": 80,
            "H_q": 64,
            "H_kv": 8,
            "D_h": 128,
            "V": 128256
        },
        DENSE_GQA_COMPS,
    ),
    "llama3_1_70b": (
        {
            "D": 8192,
            "F": 28672,
            "L": 80,
            "H_q": 64,
            "H_kv": 8,
            "D_h": 128,
            "V": 128256
        },
        DENSE_GQA_COMPS,
    ),
    "llama3_1_405b": (
        {
            "D": 16384,
            "F": 53248,
            "L": 126,
            "H_q": 128,
            "H_kv": 8,
            "D_h": 128,
            "V": 128256
        },
        DENSE_GQA_COMPS,
    ),
    "mixtral_8x7b": (
        {
            "D": 4096,
            "L": 32,
            "H_q": 32,
            "H_kv": 8,
            "D_h": 128,
            "V": 32000,
            "E": 8,
            "K": 2,
            "E_shared": 0,
            "F_expert": 14336,
            "F_shared": 0
        },
        [
            comp("tok_embed", "embedding/token_embedding", "1"),
            comp("gqa_attn", "attention/gqa", "L"),
            comp("moe_ffn", "ffn/moe", "L"),
            comp("rmsnorm_blocks", "norm/rmsnorm", "L"),
            comp("lm_head", "head/lm_head", "1")
        ],
    ),
}

# Aliases used in conventions tests
MODEL_ARCH_FIXTURES["dense_70b"] = MODEL_ARCH_FIXTURES["llama3_70b"]
MODEL_ARCH_FIXTURES["deepseek_v3"] = MODEL_ARCH_FIXTURES["deepseek_v3_mla"]


def get_arch_fixture(name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Returns a deep copy of `(parameters, components)` for `name`."""
    params, comps = MODEL_ARCH_FIXTURES[name]
    return copy.deepcopy(params), copy.deepcopy(comps)


GLM52_COMPONENTS: list[dict[str, Any]] = [
    {
        "id": "tok_embed",
        "component": "embedding/token_embedding",
        "layer_count": 1,
    },
    {
        "id": "dsa_indexer",
        "component": "attention/dsa_indexer",
        "layer_count": "L_dsa",
    },
    {
        "id": "mla_attn",
        "component": "attention/mla",
        "layer_count": "L",
    },
    {
        "id": "dense_ffn",
        "component": "ffn/dense_ffn",
        "layer_count": "L_dense",
    },
    {
        "id": "moe_ffn",
        "component": "ffn/moe",
        "layer_count": "L_moe",
    },
    {
        "id": "rmsnorm",
        "component": "norm/rmsnorm",
        "layer_count": "L",
    },
    {
        "id": "lm_head",
        "component": "head/lm_head",
        "layer_count": 1,
    },
]

GLM52_MODEL_OVERRIDES: dict[str, Any] = {
    "name": "GLM-5.2-FP8",
    "num_layers": 78,
    "first_k_dense_replace": 3,
    "hidden_dim": 6144,
    "dense_ffn_hidden_dim": 12288,
    "vocab_size": 154880,
    "untied_embeddings": True,
    "num_q_heads": 64,
    "q_lora_rank": 2048,
    "kv_compressed_dim": 512,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "v_head_dim": 256,
    "num_experts": 256,
    "top_k": 8,
    "expert_hidden_dim": 2048,
    "num_shared_experts": 1,
    "shared_expert_hidden_dim": 2048,
    "indexer_layers": 21,
    "indexer_freq": 4,
    "indexer_offset": 3,
    "indexer_heads": 32,
    "indexer_head_dim": 128,
    "indexer_topk": 2048,
    "indexer_cache_bytes_per_token": 132.0,
}


def glm52_spec(
    *,
    use_tpu_object: bool = True,
    hardware: str = "v7x_2x2x2",
    regime: str = "decode",
    model_overrides: dict[str, Any] | None = None,
    parallelism: dict[str, Any] | None = None,
    serving_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Returns a fresh GLM-5.2-FP8 RooflineCallSpec dict with optional overrides."""
    mo = copy.deepcopy(GLM52_MODEL_OVERRIDES)
    if model_overrides:
        mo.update(model_overrides)
    par: dict[str, Any] = {
        "tp": 1,
        "dp": 16,
        "ep": True,
        "ep_comm": "hierarchical_ag",
    }
    if parallelism:
        par.update(parallelism)
    srv: dict[str, Any] = {
        "batch_size": 1024,
        "context_len": 9216,
        "weight_dtype": "fp8",
        "kv_dtype": "fp8",
        "mla_absorb_decode": True,
    }
    if serving_config:
        srv.update(serving_config)
    spec: dict[str, Any] = {
        "model": "custom",
        "regime": regime,
        "components": copy.deepcopy(GLM52_COMPONENTS),
        "model_overrides": mo,
        "parallelism": par,
        "serving_config": srv,
    }
    if use_tpu_object:
        spec["tpu"] = {"accelerator_type": "tpu7x-8", "topology": "2x2x2"}
    else:
        spec["hardware"] = hardware
    return spec
