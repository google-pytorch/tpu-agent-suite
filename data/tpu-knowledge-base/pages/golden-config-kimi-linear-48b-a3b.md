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
entry: golden-config-kimi-linear-48b-a3b
keyword: golden-config-kimi-linear-48b-a3b
url: https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct
authority: first-party-verified
retrieved: 2026-12-08
source_updated: 2025-12-16
generator: authored
model:
  hf_id: moonshotai/Kimi-Linear-48B-A3B-Instruct
  hf_revision: e1df551a447157d4658b573f9a695d57658590e9
  family: kimi
  license: mit
  gated: false
  aliases:
  - Kimi-Linear-48B-A3B
  - Kimi-Linear
  size: 48B-A3B
architecture:
  kind: moe
  layers: 27
  hidden: 2304
  attention: {type: mla, q_heads: 32, kv_heads: 32, head_dim: 192, kv_lora_rank: 512}
  layer_mix: {kda_linear_attention: 20, mla: 7}
  moe: {experts: 256, per_token: 8, shared_expert: true, expert_ffn: 1024}
  special: [kimi_delta_attention]
  params: {total: 48B, active: 3B}
  context: 1048576
---

# Model registry: Kimi-Linear-48B-A3B-Instruct

No golden config yet: this page registers the model, its other names and its
architecture, read from its Hugging Face card and `config.json`, so content
about it can be found by name.

## Model

| Field | Value |
| :--- | :--- |
| Architecture | `KimiLinearForCausalLM` (`kimi_linear`), MoE |
| Layers / hidden | 27 / 2304: 20 KDA layers, 7 MLA layers (`linear_attn_config`) |
| Full attention | MLA, 32 heads, KV LoRA rank 512, no Q LoRA, QK head dim 128 + 64 RoPE |
| Linear attention | KDA, 32 heads of 128, short conv kernel 4 |
| MoE | 256 routed experts, 8 per token, 1 shared expert, expert FFN 1024 |
| Parameters | 48B total, 3B activated (model card) |
| Context | 1M (card); `model_max_length` 1,048,576 |
| Weights | BF16 |

- No `version`: Kimi Linear is not on the K line and its name carries no version, so a `new_version` spec for any Kimi model treats it as an unknown version and removes its content.

## Sources

- Hugging Face `moonshotai/Kimi-Linear-48B-A3B-Instruct` at e1df551a447157d4658b573f9a695d57658590e9 (`config.json`, `README.md`), retrieved 2026-12-08 via https://huggingface.co/api/models/moonshotai/Kimi-Linear-48B-A3B-Instruct (license `mit`, `gated: false`, last modified 2025-12-16).
  - Card: https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/e1df551a447157d4658b573f9a695d57658590e9/README.md
  - Config: https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/raw/e1df551a447157d4658b573f9a695d57658590e9/config.json
- Release date: The card states no release date, so `release_date` is left out (the repository's creation date on the HF API is not a release date).
