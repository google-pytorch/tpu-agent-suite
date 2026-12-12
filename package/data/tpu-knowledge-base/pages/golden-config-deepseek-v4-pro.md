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
entry: golden-config-deepseek-v4-pro
keyword: golden-config-deepseek-v4-pro
url: https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro
authority: first-party-verified
retrieved: 2026-12-08
source_updated: 2026-06-22
generator: authored
model:
  hf_id: deepseek-ai/DeepSeek-V4-Pro
  hf_revision: b5968e9190ef611bbf34a7229255be88a0e937c1
  family: deepseek
  license: mit
  gated: false
  aliases:
  - deepseek-ai/DeepSeek-V4-Pro-0813
  - DeepSeek-V4-Pro
  version: '4'
  size: 1.6T-A49B
architecture:
  kind: moe
  layers: 61
  hidden: 7168
  attention: {type: csa_hca, q_heads: 128, kv_heads: 1, head_dim: 512, sliding_window: 128}
  # Counts over config.json `compress_ratios`, which has 62 entries for 61
  # layers; config.json does not label the extra entry.
  layer_mix: {compress_ratio_128: 31, compress_ratio_4: 30, compress_ratio_0: 1}
  moe: {experts: 384, per_token: 6, shared_expert: true, expert_ffn: 3072}
  special: [hybrid_compressed_attention, sparse_attention_indexer, sliding_window, mhc_hyper_connections, hash_layers, mtp_1_layer, low_rank_q_and_o, yarn_rope]
  params: {total: 1.6T, active: 49B}
  context: 1048576
  quant: {method: fp8, fmt: e4m3, block: [128, 128], activation: dynamic, scale_fmt: ue8m0, expert_dtype: fp4}
---

# Model registry: DeepSeek-V4-Pro

No golden config yet: this page registers the model, its other names and its
architecture, read from its Hugging Face card and `config.json`, so content
about it can be found by name.

## Model

| Field | Value |
| :--- | :--- |
| Architecture | `DeepseekV4ForCausalLM` (`deepseek_v4`), MoE; the same structure as DeepSeek-V4-Flash, larger |
| Layers / hidden | 61 / 7168 |
| Attention | Hybrid CSA + HCA (card); 128 query heads, 1 KV head, head dim 512, sliding window 128, Q LoRA rank 1536, O LoRA rank 1024 in 16 groups |
| Layer mix | `compress_ratios`: 31 x 128, 30 x 4, 1 x 0 (62 entries) |
| Other blocks | sparse-attention indexer (64 heads, top-1024), mHC (`hc_mult` 4), 3 hash layers, 1 MTP layer, YaRN RoPE (factor 16) |
| MoE | 384 routed experts, 6 per token, 1 shared expert, expert FFN 3072 |
| Parameters | 1.6T total, 49B activated (card) |
| Context | 1,048,576 (`max_position_embeddings`) |
| Weights | FP8 e4m3, 128x128 blocks, ue8m0 scales; MoE experts FP4 (card: "FP4 + FP8 Mixed") |
| Official release | `deepseek-ai/DeepSeek-V4-Pro-0813`: "the official release of DeepSeek-V4-Pro, superseding the preview version", with a DSpark speculative decoding module attached (its card); an alias here |

## Sources

- Hugging Face `deepseek-ai/DeepSeek-V4-Pro` at b5968e9190ef611bbf34a7229255be88a0e937c1 (`config.json`, `README.md`), retrieved 2026-12-08 via https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4-Pro (license `mit`, `gated: false`, last modified 2026-06-22).
  - Card: https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/README.md
  - Config: https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/raw/b5968e9190ef611bbf34a7229255be88a0e937c1/config.json
- Hugging Face `deepseek-ai/DeepSeek-V4-Pro-0813` at 72e1d3230f6c080a530b0a1d46f8eb4602340597 (`README.md`), retrieved 2026-12-08 (license `mit`, `gated: false`, last modified 2026-08-13): the official release, an alias on this page. Its card states no release date either.
- Release date: The card states no release date, so `release_date` is left out (the repository's creation date on the HF API is not a release date).
