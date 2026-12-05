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
entry: golden-config-qwen3-next-80b-a3b
keyword: golden-config-qwen3-next-80b-a3b
url: https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct
authority: first-party-verified
retrieved: 2026-12-03
source_updated: 2025-09-17
generator: authored
model:
  hf_id: Qwen/Qwen3-Next-80B-A3B-Instruct
  hf_revision: 9c7f2fbe84465e40164a94cc16cd30b6999b0cc7
  family: qwen
  license: apache-2.0
  gated: false
  aliases:
  - Qwen3-Next-80B-A3B-Instruct
  - Qwen3-Next-80B-A3B
  - Qwen3-Next
  version: '3'
  size: 80B-A3B
architecture:
  kind: moe
  layers: 48
  hidden: 2048
  attention: {type: gqa, q_heads: 16, kv_heads: 2, head_dim: 256}
  moe: {experts: 512, per_token: 10, shared_expert: true, expert_ffn: 512}
  special: [linear_attention, attn_output_gate]
  params: {total: 80B, active: 3B}
  context: 262144
---

# Model registry: Qwen3-Next-80B-A3B-Instruct

No golden config yet: this page registers the model, its other names and its
architecture, read from its Hugging Face card and `config.json`, so content
about it can be found by name.

## Model

| Field | Value |
| :--- | :--- |
| Architecture | `Qwen3NextForCausalLM` (`qwen3_next`), hybrid MoE |
| Layers / hidden | 48 / 2048; every 4th layer is gated full attention (`full_attention_interval: 4`), the rest Gated DeltaNet |
| Full attention | 16 query heads, 2 KV heads, head dim 256 |
| Linear attention | 16 QK heads, 32 V heads |
| MoE | 512 experts, 10 per token, shared expert (`shared_expert_intermediate_size` 512), expert FFN 512 |
| Parameters | 80B total, 3B activated (model card) |
| Context | 262,144 (`max_position_embeddings`) |

## Sources

- Hugging Face `Qwen/Qwen3-Next-80B-A3B-Instruct` at 9c7f2fbe84465e40164a94cc16cd30b6999b0cc7 (`config.json`, `README.md`), retrieved 2026-12-03 via https://huggingface.co/api/models/Qwen/Qwen3-Next-80B-A3B-Instruct (license `apache-2.0`, `gated: false`, last modified 2025-09-17).
  - Card: https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/README.md
  - Config: https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/raw/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/config.json
