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
entry: golden-config-deepseek-v2-lite
keyword: golden-config-deepseek-v2-lite
url: https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite
authority: first-party-verified
retrieved: 2026-12-08
source_updated: 2024-06-25
generator: authored
model:
  hf_id: deepseek-ai/DeepSeek-V2-Lite
  hf_revision: 604d5664dddd88a0433dbae533b7fe9472482de0
  family: deepseek
  license: deepseek
  gated: false
  aliases:
  - DeepSeek-V2-Lite
  version: '2'
  size: 16B-A2.4B
  release_date: '2024-05-16'
architecture:
  kind: moe
  layers: 27
  hidden: 2048
  attention: {type: mla, q_heads: 16, kv_heads: 16, head_dim: 192, kv_lora_rank: 512}
  moe: {experts: 64, per_token: 6, shared_expert: true, expert_ffn: 1408}
  special: [first_layer_dense, yarn_rope]
  params: {total: 16B, active: 2.4B}
  context: 163840
---

# Model registry: DeepSeek-V2-Lite

No golden config yet: this page registers the model, its other names and its
architecture, read from its Hugging Face card and `config.json`, so content
about it can be found by name.

## Model

| Field | Value |
| :--- | :--- |
| Architecture | `DeepseekV2ForCausalLM` (`deepseek_v2`), MoE |
| Layers / hidden | 27 / 2048; the first layer dense |
| Attention | MLA, 16 heads, KV LoRA rank 512, no Q LoRA, QK head dim 128 + 64 RoPE, V head dim 128 |
| MoE | 64 routed experts, 6 per token, 2 shared experts, expert FFN 1408 |
| Parameters | 16B total, 2.4B active (model card) |
| Context | 163,840 (`max_position_embeddings`, YaRN factor 40); the card says 32K |
| Weights | BF16 |
| Released | 2024-05-16 (card, News: "2024.05.16: We released the DeepSeek-V2-Lite.") |

## Sources

- Hugging Face `deepseek-ai/DeepSeek-V2-Lite` at 604d5664dddd88a0433dbae533b7fe9472482de0 (`config.json`, `README.md`), retrieved 2026-12-08 via https://huggingface.co/api/models/deepseek-ai/DeepSeek-V2-Lite (`other`, license name `deepseek` (DeepSeek model license; code MIT), `gated: false`, last modified 2024-06-25).
  - Card: https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/blob/604d5664dddd88a0433dbae533b7fe9472482de0/README.md
  - Config: https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/raw/604d5664dddd88a0433dbae533b7fe9472482de0/config.json
