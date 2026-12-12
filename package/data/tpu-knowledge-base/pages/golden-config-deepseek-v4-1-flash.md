<!--
Copyright 2026 Google LLC

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
---
entry: golden-config-deepseek-v4-1-flash
keyword: golden-config-deepseek-v4-1-flash
url: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
authority: first-party-verified
retrieved: 2026-12-08
source_updated: 2026-10-16
generator: authored
model:
  hf_id: deepseek-ai/DeepSeek-V4.1-Flash
  hf_revision: 314113f8a7dadb388215396ba5fbee2c610a04d6
  family: deepseek
  license: mit
  gated: false
  aliases:
  - DeepSeek-V4.1-Flash
  version: '4.1'
architecture:
  kind: moe
  layers: 40
  hidden: 5120
  attention: {type: csa2, q_heads: 64, kv_heads: 1, head_dim: 512, sliding_window: 128}
  moe: {experts: 384, per_token: 6, shared_expert: true, expert_ffn: 2304}
  special: [causal_encoder_decoder, csa2_sparse_attention, hierarchical_sparse_indexer, sliding_window, fp4_kv_cache, mhc_hyper_connections, engram_memory, dspark_speculative_decoding, vision_tower, yarn_rope]
  params: {total: 552B backbone, active: 8B prefill / 16B decode}
  context: 1048576
  quant: {method: fp8, block: [32, 32], activation: dynamic, scale_fmt: ue8m0, expert_dtype: fp4}
---

# Model registry: DeepSeek-V4.1-Flash

No golden config yet: this page registers the model, its other names and its
architecture, read from its Hugging Face card and `config.json`, so content
about it can be found by name.

## Model

| Field | Value |
| :--- | :--- |
| Architecture | `DeepseekV41ForCausalLM` (`deepseek_v41`), multimodal MoE (text config `deepseek_v41_text`, vision config `deepseek_v41_vision`) |
| Layers / hidden | 40 / 5120: a 20-layer causal encoder and a 20-layer decoder (card: Causal Encoder-Decoder) |
| Attention | CSA2 (card: Full, Reindex or Reuse mode per layer, hierarchical sparse indexer); 64 query heads, 1 KV head, head dim 512, sliding window 128; FP4 main KV cache |
| Layer mix | `compress_ratios` has 43 entries with values 0, 1 and 2; `config.json` does not label them, so no count is given here |
| Other blocks | mHC (`hc_mult` 4), Engram conditional memory (196B parameters, card), DSpark speculative decoding (3 next-token layers), vision encoder (32 layers, hidden 1024) |
| MoE | 384 routed experts, 6 per token, 1 shared expert, expert FFN 2304 |
| Parameters | 552B backbone parameters; 8B activated per token in prefill, 16B in decode (card) |
| Context | 1,048,576 (`max_position_embeddings`) |
| Weights | FP8, 32x32 blocks, ue8m0 scales, dynamic activations; MoE experts FP4 |

- No `size`: the card gives no single active-parameter count (8B in prefill, 16B in decode).

## Sources

- Hugging Face `deepseek-ai/DeepSeek-V4.1-Flash` at 314113f8a7dadb388215396ba5fbee2c610a04d6 (`config.json`, `README.md`), retrieved 2026-12-08 via https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash (license `mit`, `gated: false`, last modified 2026-10-16).
  - Card: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md
  - Config: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/raw/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json
- Release date: The card states no release date, so `release_date` is left out (the repository's creation date on the HF API is not a release date).
