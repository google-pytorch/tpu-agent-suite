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
entry: golden-config-kimi-k2-7
keyword: golden-config-kimi-k2-7
url: https://huggingface.co/moonshotai/Kimi-K2.7-Code
authority: first-party-verified
retrieved: 2026-12-08
source_updated: 2026-06-15
generator: authored
model:
  hf_id: moonshotai/Kimi-K2.7-Code
  hf_revision: 74797c9c62378b951a1f6fcf5c4631024e9b8bef
  family: kimi
  license: modified-mit
  gated: false
  aliases:
  - Kimi-K2.7
  version: '2.7'
  size: 1T-A32B
architecture:
  kind: moe
  layers: 61
  hidden: 7168
  attention: {type: mla, q_heads: 64, kv_heads: 64, head_dim: 192, kv_lora_rank: 512, q_lora_rank: 1536}
  moe: {experts: 384, per_token: 8, shared_expert: true, expert_ffn: 2048}
  special: [first_layer_dense, vision_tower, yarn_rope]
  params: {total: 1T, active: 32B}
  context: 262144
  quant: {method: int4, group_size: 32, activation: none}
---

# Model registry: Kimi-K2.7-Code

No golden config yet: this page registers the model, its other names and its
architecture, read from its Hugging Face card and `config.json`, so content
about it can be found by name.

## Model

| Field | Value |
| :--- | :--- |
| Architecture | `KimiK25ForConditionalGeneration` (`kimi_k25`), the same architecture as Kimi K2.5 |
| Layers / hidden | 61 / 7168; the first layer dense |
| Attention | MLA, 64 heads, KV LoRA rank 512, Q LoRA rank 1536, QK head dim 128 + 64 RoPE, V head dim 128 |
| MoE | 384 routed experts, 8 per token, 1 shared expert, expert FFN 2048 |
| Parameters | 1T total, 32B activated (model card) |
| Context | 262,144 (`max_position_embeddings`); the card says 256K |
| Weights | INT4 weight-only, group size 32 (`pack-quantized`) |

- Hugging Face publishes Kimi K2.7 only as `moonshotai/Kimi-K2.7-Code`; the knowledge base's "Kimi K2.7" (torchtitan's `kimi_k2_7`) is registered under it.

## Sources

- Hugging Face `moonshotai/Kimi-K2.7-Code` at 74797c9c62378b951a1f6fcf5c4631024e9b8bef (`config.json`, `README.md`), retrieved 2026-12-08 via https://huggingface.co/api/models/moonshotai/Kimi-K2.7-Code (`other`, license name `modified-mit`, `gated: false`, last modified 2026-06-15).
  - Card: https://huggingface.co/moonshotai/Kimi-K2.7-Code/blob/74797c9c62378b951a1f6fcf5c4631024e9b8bef/README.md
  - Config: https://huggingface.co/moonshotai/Kimi-K2.7-Code/raw/74797c9c62378b951a1f6fcf5c4631024e9b8bef/config.json
- Release date: The card states no release date, so `release_date` is left out (the repository's creation date on the HF API is not a release date).
