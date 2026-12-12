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
entry: golden-config-kimi-vl-a3b
keyword: golden-config-kimi-vl-a3b
url: https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct
authority: first-party-verified
retrieved: 2026-12-08
source_updated: 2026-01-30
generator: authored
model:
  hf_id: moonshotai/Kimi-VL-A3B-Instruct
  hf_revision: 398eede0903cd983a2bfa0cc634e9ac1d843f375
  family: kimi
  license: mit
  gated: false
  aliases:
  - Kimi-VL-A3B
  - Kimi-VL
  size: 16B-A3B
architecture:
  kind: moe
  layers: 27
  hidden: 2048
  attention: {type: mla, q_heads: 16, kv_heads: 16, head_dim: 192, kv_lora_rank: 512}
  moe: {experts: 64, per_token: 6, shared_expert: true, expert_ffn: 1408}
  special: [first_layer_dense, vision_tower]
  params: {total: 16B, active: 3B}
  context: 131072
---

# Model registry: Kimi-VL-A3B-Instruct

No golden config yet: this page registers the model, its other names and its
architecture, read from its Hugging Face card and `config.json`, so content
about it can be found by name.

## Model

| Field | Value |
| :--- | :--- |
| Architecture | `KimiVLForConditionalGeneration` (`kimi_vl`): a MoonViT vision encoder and an MLA MoE text model |
| Layers / hidden | 27 / 2048; the first layer dense |
| Attention | MLA, 16 heads, KV LoRA rank 512, no Q LoRA, QK head dim 128 + 64 RoPE |
| MoE | 64 routed experts, 6 per token, 2 shared experts, expert FFN 1408 |
| Parameters | 16B total, 3B activated (card table; the text says 2.8B activated) |
| Context | 131,072 (`max_position_embeddings`); the card says 128K |
| Weights | BF16 |

- No `version`: Kimi-VL is not on the K line and its name carries no version, so a `new_version` spec for any Kimi model treats it as an unknown version and removes its content.

## Sources

- Hugging Face `moonshotai/Kimi-VL-A3B-Instruct` at 398eede0903cd983a2bfa0cc634e9ac1d843f375 (`config.json`, `README.md`), retrieved 2026-12-08 via https://huggingface.co/api/models/moonshotai/Kimi-VL-A3B-Instruct (license `mit`, `gated: false`, last modified 2026-01-30).
  - Card: https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct/blob/398eede0903cd983a2bfa0cc634e9ac1d843f375/README.md
  - Config: https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct/raw/398eede0903cd983a2bfa0cc634e9ac1d843f375/config.json
- Release date: The card states no release date, so `release_date` is left out (the repository's creation date on the HF API is not a release date).
