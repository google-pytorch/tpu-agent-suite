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
entry: golden-config-qwen3-30b-a3b
keyword: golden-config-qwen3-30b-a3b
url: https://huggingface.co/Qwen/Qwen3-30B-A3B
authority: first-party-verified
retrieved: 2026-12-03
source_updated: 2025-07-26
generator: authored
model:
  hf_id: Qwen/Qwen3-30B-A3B
  hf_revision: ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
  family: qwen
  license: apache-2.0
  gated: false
  aliases:
  - Qwen3-30B-A3B
  version: '3'
  size: 30B-A3B
architecture:
  kind: moe
  layers: 48
  hidden: 2048
  attention: {type: gqa, q_heads: 32, kv_heads: 4, head_dim: 128}
  moe: {experts: 128, per_token: 8, shared_expert: false, expert_ffn: 768}
  special: []
  params: {total: 30.5B, active: 3.3B}
  context: 40960
---

# Model registry: Qwen3-30B-A3B

No golden config yet: this page registers the model, its other names and its
architecture, read from its Hugging Face card and `config.json`, so content
about it can be found by name.

## Model

| Field | Value |
| :--- | :--- |
| Architecture | `Qwen3MoeForCausalLM` (`qwen3_moe`), MoE |
| Layers / hidden | 48 / 2048 |
| Attention | GQA, 32 query heads, 4 KV heads, head dim 128 |
| MoE | 128 experts, 8 per token, no shared expert, expert FFN 768 |
| Parameters | 30.5B total, 3.3B activated (model card) |
| Context | `max_position_embeddings` 40960; the card says 32,768 native, 131,072 with YaRN |

## Sources

- Hugging Face `Qwen/Qwen3-30B-A3B` at ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 (`config.json`, `README.md`), retrieved 2026-12-03 via https://huggingface.co/api/models/Qwen/Qwen3-30B-A3B (license `apache-2.0`, `gated: false`, last modified 2025-07-26).
  - Card: https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/README.md
  - Config: https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/config.json
