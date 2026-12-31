---
title: "vllm-torchtpu model support"
type: source
tags: [serving, vllm, models]
created: 2026-10-25
updated: 2026-10-25
sources: 1
human_reviewed: false
---

# `vllm-torchtpu` Model Support

This is the single source of truth for which models the `vllm-torchtpu` engine natively supports; update it here rather than repeating it elsewhere.

## 1. Native `vllm-torchtpu` Supported Models

<!-- kb-scope kind=model_card model_ids=zai-org/GLM-5.2-FP8,Qwen/Qwen3.5-397B-A17B-FP8,Qwen/Qwen3.5-35B-A3B-FP8,Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8,Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8,Qwen/Qwen3.8-27B,google/gemma-4-26B-A4B-it,google/gemma-4-31B-it,deepseek-ai/DeepSeek-V2,deepseek-ai/DeepSeek-V4-Flash,deepseek-ai/DeepSeek-V4-Pro,moonshotai/Kimi-K2.6,moonshotai/Kimi-K3 engine=vllm-torchtpu -->

These models are deployed and tuned through the `vllm-torchtpu` engine (engine serving parameters, tensor parallel sizing, Pallas paged attention kernels, continuous batching and scheduler arguments, and XLA compiler flags):

<!-- kb-scope-generic
These models, among others, are deployed and tuned through the `vllm-torchtpu` engine (engine serving parameters, tensor parallel sizing, Pallas paged attention kernels, continuous batching and scheduler arguments, and XLA compiler flags):
-->

<!-- /kb-scope -->

* **DeepSeek v2 / v4** <!-- kb-scope kind=model_card model_ids=deepseek-ai/DeepSeek-V2,deepseek-ai/DeepSeek-V4-Flash,deepseek-ai/DeepSeek-V4-Pro engine=vllm-torchtpu -->
* **Gemma 4 (26B / 31B)** <!-- kb-scope kind=model_card model_ids=google/gemma-4-26B-A4B-it,google/gemma-4-31B-it engine=vllm-torchtpu -->
* **GLM 5.2** <!-- kb-scope kind=model_card model_ids=zai-org/GLM-5.2-FP8 engine=vllm-torchtpu -->
* **GPT-OSS 20B** (`openai/gpt-oss-20b`): only with its `vllm_torchtpu` patch applied at launch, as the shared vLLM patch registry lists it. The patch dequantizes the MXFP4 experts to bf16, so MXFP4 compute is not an available knob.
* **Kimi (K2.6 / 3)** <!-- kb-scope kind=model_card model_ids=moonshotai/Kimi-K2.6,moonshotai/Kimi-K3 engine=vllm-torchtpu -->
* **Qwen 3 Coder** <!-- kb-scope kind=model_card model_ids=Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8,Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 engine=vllm-torchtpu -->
* **Qwen 3.5 (35B / 397B)** <!-- kb-scope kind=model_card model_ids=Qwen/Qwen3.5-397B-A17B-FP8,Qwen/Qwen3.5-35B-A3B-FP8 engine=vllm-torchtpu -->

## 2. Models Not Supported by `vllm-torchtpu`

<!-- kb-scope kind=model_card model_ids=zai-org/GLM-5.2-FP8,Qwen/Qwen3.5-397B-A17B-FP8,Qwen/Qwen3.5-35B-A3B-FP8,Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8,Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8,Qwen/Qwen3.8-27B,google/gemma-4-26B-A4B-it,google/gemma-4-31B-it,deepseek-ai/DeepSeek-V2,deepseek-ai/DeepSeek-V4-Flash,deepseek-ai/DeepSeek-V4-Pro,moonshotai/Kimi-K2.6,moonshotai/Kimi-K3 engine=vllm-torchtpu -->

Every model not listed in Section 1 runs as native PyTorch / `torch_tpu` without an inference engine. Representative models:

<!-- kb-scope-generic
Models without native `vllm-torchtpu` support run as native PyTorch / `torch_tpu` without an inference engine. Representative models:
-->

<!-- /kb-scope -->

* **Qwen 3.8 (27B)**: Dense Transformer testing static KV-cache preallocation, single-step decode compilation, and 128-byte tile padding alignment. <!-- kb-scope kind=model_card model_ids=Qwen/Qwen3.8-27B engine=vllm-torchtpu -->
* **Custom / Unsupported LLMs**: Arbitrary HuggingFace architectures lacking native `vllm-torchtpu` engine or kernel implementations.
