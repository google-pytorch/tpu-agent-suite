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
entry: golden-config-kimi-k3
keyword: golden-config-kimi-k3
url: https://huggingface.co/moonshotai/Kimi-K3
authority: first-party-verified
retrieved: 2026-12-08
source_updated: 2026-12-01
generator: authored
model:
  hf_id: moonshotai/Kimi-K3
  hf_revision: 0352df43ab9ad7b90c37b473adbcdda2d4a7a66b
  family: kimi
  license: kimi-k3
  gated: false
  aliases:
  - Kimi-K3
  version: '3'
  size: 2.8T-A104B
architecture:
  kind: moe
  layers: 93
  hidden: 7168
  attention: {type: mla, q_heads: 96, kv_heads: 96, head_dim: 192, kv_lora_rank: 512, q_lora_rank: 1536}
  layer_mix: {kda_linear_attention: 69, gated_mla: 24}
  moe: {experts: 896, per_token: 16, shared_expert: true, expert_ffn: 3072}
  special: [kimi_delta_attention, attn_output_gate, attention_residuals, latent_moe, vision_tower]
  params: {total: 2.8T, active: 104B}
  context: 1048576
  quant: {method: mxfp4, group_size: 32, activation: none}
---

# Model registry: Kimi-K3

No golden config yet: this page registers the model, its other names and its
architecture, read from its Hugging Face card and `config.json`, so content
about it can be found by name.

## Model

| Field | Value |
| :--- | :--- |
| Architecture | `KimiK3ForConditionalGeneration` (`kimi_k3`); text model `KimiLinearForCausalLM` (`kimi_linear`) with a vision encoder |
| Layers / hidden | 93 / 7168: 69 Kimi Delta Attention (KDA) layers, 24 full-attention layers (`linear_attn_config`) |
| Full attention | gated MLA (card: "KDA & Gated MLA"), 96 heads, KV LoRA rank 512, Q LoRA rank 1536, QK head dim 128 + 64 RoPE, output gate |
| Linear attention | KDA, 96 heads of 128, short conv kernel 4 |
| MoE | 896 routed experts, 16 per token (`num_experts_per_token`), 2 shared experts; `moe_intermediate_size` 3072, `routed_expert_hidden_size` 3584 |
| Other blocks | Attention Residuals (`attn_res_block_size` 12, card: AttnRes) |
| Parameters | 2.8T total, 104B activated (model card) |
| Context | 1,048,576 (`max_position_embeddings`, card) |
| Weights | MXFP4 weight-only, group size 32; attention not quantized |

- Shapes for roofline analysis: `index.py get arch-spec-kimi-k3`.

## Sources

- Hugging Face `moonshotai/Kimi-K3` at 0352df43ab9ad7b90c37b473adbcdda2d4a7a66b (`config.json`, `README.md`), retrieved 2026-12-08 via https://huggingface.co/api/models/moonshotai/Kimi-K3 (`other`, license name `kimi-k3`, `gated: false`, last modified 2026-12-01).
  - Card: https://huggingface.co/moonshotai/Kimi-K3/blob/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b/README.md
  - Config: https://huggingface.co/moonshotai/Kimi-K3/raw/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b/config.json
- Release date: The card states no release date, so `release_date` is left out (the repository's creation date on the HF API is not a release date).
