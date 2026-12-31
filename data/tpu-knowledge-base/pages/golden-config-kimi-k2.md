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
entry: golden-config-kimi-k2
keyword: golden-config-kimi-k2
url: https://huggingface.co/moonshotai/Kimi-K2-Instruct
authority: first-party-verified
retrieved: 2026-12-08
source_updated: 2026-04-23
generator: authored
model:
  hf_id: moonshotai/Kimi-K2-Instruct
  hf_revision: fd1984e2b7a3350dbf7305fe73a4ede25c14de50
  family: kimi
  license: modified-mit
  gated: false
  aliases:
  - Kimi-K2
  version: '2'
  size: 1T-A32B
architecture:
  kind: moe
  layers: 61
  hidden: 7168
  attention: {type: mla, q_heads: 64, kv_heads: 64, head_dim: 192, kv_lora_rank: 512, q_lora_rank: 1536}
  moe: {experts: 384, per_token: 8, shared_expert: true, expert_ffn: 2048}
  special: [first_layer_dense, yarn_rope]
  params: {total: 1T, active: 32B}
  context: 131072
  quant: {method: fp8, fmt: e4m3, block: [128, 128], activation: dynamic}
---

# Model registry: Kimi-K2-Instruct

No golden config yet: this page registers the model, its other names and its
architecture, read from its Hugging Face card and `config.json`, so content
about it can be found by name.

## Model

| Field | Value |
| :--- | :--- |
| Architecture | `DeepseekV3ForCausalLM` (`model_type: kimi_k2`), MoE |
| Layers / hidden | 61 / 7168; the first layer dense |
| Attention | MLA, 64 heads, KV LoRA rank 512, Q LoRA rank 1536, QK head dim 128 + 64 RoPE, V head dim 128 |
| MoE | 384 routed experts, 8 per token, 1 shared expert, expert FFN 2048 |
| Parameters | 1T total, 32B activated (model card) |
| Context | 131,072 (`max_position_embeddings`); the card says 128K |
| Weights | FP8 e4m3, 128x128 blocks, dynamic activations |

- Registered as the instruct checkpoint; the base model is `moonshotai/Kimi-K2-Base`.

## Sources

- Hugging Face `moonshotai/Kimi-K2-Instruct` at fd1984e2b7a3350dbf7305fe73a4ede25c14de50 (`config.json`, `README.md`), retrieved 2026-12-08 via https://huggingface.co/api/models/moonshotai/Kimi-K2-Instruct (`other`, license name `modified-mit`, `gated: false`, last modified 2026-04-23).
  - Card: https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/fd1984e2b7a3350dbf7305fe73a4ede25c14de50/README.md
  - Config: https://huggingface.co/moonshotai/Kimi-K2-Instruct/raw/fd1984e2b7a3350dbf7305fe73a4ede25c14de50/config.json
- Release date: The card states no release date, so `release_date` is left out (the repository's creation date on the HF API is not a release date).
