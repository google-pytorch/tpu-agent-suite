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
entry: vllm-torchtpu-mesh-constraints
keyword: vllm-torchtpu-mesh-constraints
url: not applicable -- see Sources
authority: first-party-verified
retrieved: 2026-10-16
source_updated: 2026-12-19
generator: authored
---

# vLLM layouts that fail to start on vLLM-TorchTPU

Each layout below passes vLLM's configuration dry run and then fails when
the server starts, or soon after. They are the table `KERNEL_CONSTRAINTS` in
`oss_meshes.py`: tpu-sharding never proposes a layout one of them rules out
on the serving image. Onboarding's TP plan always applies the structural
entries except the 1-device TP 1 rule, which it checks against the
installed torch_tpu live instead; the image digest (`engine_compatibility_check.py --image`) adds the
ones recorded only on particular images, so without it a launch at a planned
layout can still hit one of those. Search this page by the error a failed
launch printed; each section quotes it.

A constraint is either **structural**, coming from the kernel or engine
code, so it holds on every image until someone re-verifies it, or **seen on
specific images**, so it rules a layout out only on those images and warns
on any other.

Layouts are written TP x DP (tensor-parallel size x data-parallel replicas)
on 8 devices: a tpu7x 2x2x1 slice, two devices per chip.

## Applies when

- A vLLM server on `vllm_torchtpu` fails to start, or hangs on its first
  requests, at a layout the dry run accepted.
- A serving-candidates report lists a layout under `rejected_meshes`.
- Choosing a layout by hand with `--tp`, `--data-parallel-size`,
  `--pipeline-parallel-size` or `--enable-expert-parallel`.

## TP 1 on tpu7x: no single-device layout

- Rule: on tpu7x, torch_tpu has no layout for a 1-device engine (its v7
  topology table starts at 2 devices, one chip), so a layout whose engine
  spans one device (`engine_devices == 1` in `oss_meshes.py`) fails worker
  init: TP 1 x DP 1, or TP 1 x DP N without expert parallelism, PP or PCP
  (TP 1 x DP 8 included). For an MoE model with `--enable-expert-parallel`
  and N > 1, each engine's mesh spans the N DP ranks (EP N), so TP 1 x DP N +
  EP is not a 1-device engine and serves (see Seen on below). Expert
  parallelism applies only to MoE models: `oss_meshes.py` builds no EP layout
  for a dense model, so the flag is no way around this rule there, and no
  dense TP 1 + EP serve is recorded. TP 1 x DP 1 with the flag still has EP 1,
  one device, and fails. `PP > 1` and `PCP > 1` also give each engine more
  than one device by `engine_devices`, but both are unverified axes in
  `oss_meshes.py` (`UNVERIFIED_AXES`): a code comment there says TP 1 x PP 16
  serves, and no serve of either is recorded here. v5e, v5p and v6e have a
  1-device layout[^tt-topo].
- Fails with: `No TPU topology found for count: 1` (only when
  `engine_devices == 1`)

<!-- kb-scope kind=measured_result model_ids=Qwen/Qwen3.8-27B,google/gemma-4-31B-it,Qwen/Qwen3.5-397B-A17B-FP8,zai-org/GLM-5.2-FP8,openai/gpt-oss-20b tpu_gen=tpu7x engine=vllm-torchtpu -->

- Seen on: vLLM 0.29.0, Qwen3.8-27B (2026-10-13) and Gemma-4-31B
  (2026-10-14). The table applies the rule as structural, on every tpu7x
  image, so tpu-sharding refuses a 1-device engine on any image
  (onboarding checks the installed torch_tpu live instead; see below).
  That is stricter than the evidence: on an older image (vLLM
  0.22.1, torch_tpu 0.1.1.dev20260714, 2026-10-13) gpt-oss-20b served at
  TP 1 x DP 8 without EP (`index.py get vllm-gpt-oss-mxfp4`).
- Serves with EP (MoE): TP 1 x DP 8 + EP 8 on this 8-device 2x2x1 slice
  (Qwen3.5-397B, image `sha256:51aa3da5`, 2026-11-18, recorded in
  `oss_meshes.py` `engine_devices`), and TP 1 x DP 16 + EP on a tpu7x 2x2x2
  slice (16 devices, 2 hosts; GLM-5.2-FP8,
  `vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0`, 2026-11-24/25,
  `index.py get golden-config-glm-5-2`).

<!-- kb-scope-generic
- Seen on: vLLM 0.29.0 (2026-10-13 and 2026-10-14). The table applies the
  rule as structural, so tpu-sharding refuses a 1-device engine on every
  tpu7x image (onboarding checks the installed torch_tpu live instead),
  although an MoE model served at TP 1 x DP 8 without EP on an older image
  (vLLM 0.22.1, torch_tpu 0.1.1.dev20260714, 2026-10-13).
- Serves with EP (MoE models): TP 1 x DP N (N > 1) + EP has served on
  single-host and 2-host tpu7x slices.
-->

<!-- /kb-scope -->

- Onboarding's TP plan asks the installed torch_tpu for its layouts, so it
  never plans a 1-device TP 1 engine there. With `--enable-expert-parallel`
  on more than one device it checks the layout for each host's devices that
  EP spans instead of 1, so it can plan TP 1 + EP
  (`engine_compatibility_check.py` `topology_rejections`). That check does
  not look at whether the model is MoE; pass the flag only for MoE models.

## Pipeline parallelism with TP above 1 (structural)

- Rule: pipeline parallelism on TPU runs only with one device per stage;
  `--pipeline-parallel-size` above 1 with `--tensor-parallel-size` above 1
  fails.
- Fails with: `NotImplementedError: Pipeline parallelism on TPU does not
  support tensor parallelism inside a stage yet`[^vtt-pp]

<!-- kb-scope kind=measured_result model_ids=Qwen/Qwen3.8-27B tpu_gen=tpu7x engine=vllm-torchtpu -->

- Seen on: vLLM 0.29.0, Qwen3.8-27B TP 4 x PP 2 (2026-10-15).

<!-- kb-scope-generic
- Seen on: vLLM 0.29.0, TP 4 x PP 2 (2026-10-15).
-->

<!-- /kb-scope -->

## Gated DeltaNet v3 block size (seen on specific images; fixed in v0.34.0)

<!-- kb-scope kind=measured_result model_ids=Qwen/Qwen3.5-397B-A17B-FP8,Qwen/Qwen3.5-35B-A3B-FP8,Qwen/Qwen3.6-27B,Qwen/Qwen3.8-27B tpu_gen=tpu7x engine=vllm-torchtpu -->

- Rule, on images before vllm-torchtpu 47f0d014a: for Qwen3.5 / Qwen3.6 /
  Qwen3.8 Gated DeltaNet layers, each device's share of the value heads set the
  kernel's triangular block size, `max(2, min(16, 16 // ceil(v_local / 8)))`,
  which had to divide 16. With 48 value heads, TP 2 left 24 per device and
  failed; TP 4 and TP 8 passed.
- Fixed in the kernel by 47f0d014a (2026-11-17, first released in v0.34.0):
  the block size is now the largest power of two within the same budget, so
  it always divides the chunk[^vtt-gdn]. Qwen3.6-27B (48 value heads) serves
  at TP 2 x DP 4 on `vllm/vllm-torchtpu:nightly-20261204-08cbd64-v0.34.0`
  (`index.py get golden-config-qwen3-6-27b`).
- Fails with: `array split does not result in an equal division`
- Seen on: vLLM 0.29.0, Qwen3.8-27B TP 2 (2026-10-14). The check refuses TP 2
  only on that image and warns on others.

<!-- kb-scope-generic
- Rule, on images before vllm-torchtpu 47f0d014a: for Gated DeltaNet layers,
  each device's share of the value heads set the kernel's triangular block
  size, `max(2, min(16, 16 // ceil(v_local / 8)))`, which had to divide 16. A
  share of 24 or 40 value heads per device failed; 8, 12, 16, 32 or 48 passed.
- Fixed in the kernel by 47f0d014a (2026-11-17, first released in v0.34.0):
  the block size is now the largest power of two within the same budget, so
  it always divides the chunk[^vtt-gdn].
- Fails with: `array split does not result in an equal division`
- Seen on: vLLM 0.29.0, TP 2 (2026-10-14). The check refuses TP 2 only on that
  image and warns on others.
-->

<!-- /kb-scope -->

<!-- kb-scope kind=measured_result model_ids=Qwen/Qwen3.8-27B tpu_gen=tpu7x engine=vllm-torchtpu -->

## Qwen3.8-27B at TP 8 (seen on two images)

- Rule: Qwen3.8-27B crashes during engine init at TP 8, although its heads
  allow it (24 query heads, 4 KV heads replicated twice, 16 and 48
  linear-attention heads).
- Fails with: `Worker failed with error '(384, 256)'`
- Seen on: vLLM 0.29.0 (2026-10-14) and vLLM 0.31.0 with
  `--attention-backend CUSTOM` (2026-10-16). A newer
  plugin fails at the same TP with a GDN state assertion in
  `pool_adapters.py` (2026-10-12). TP 4 x DP 2 serves.

<!-- kb-scope-generic
## The largest TP crashing at engine init (seen on two images)

- Rule: a model can crash during engine init at the largest TP although its
  head counts allow it; a smaller TP with replicas can still serve.
- Fails with: `Worker failed with error '(384, 256)'`
- Seen on: vLLM 0.29.0 (2026-10-14) and vLLM 0.31.0 with
  `--attention-backend CUSTOM` (2026-10-16). A newer plugin fails at the same
  TP with a GDN state assertion in `pool_adapters.py` (2026-10-12).
-->

<!-- /kb-scope -->

## Expert parallelism with more than 16 experts (seen on one image)

- Rule: with `--enable-expert-parallel`, a model with more than 16 experts
  per expert-parallel group trips the MoE kernel's row-partition limit.
- Fails with: `AssertionError: num_row_partitions=32 must be <=
  num_simd_lanes=16`
- Seen on: a 2026-08-04 nightly build, gpt-oss-20b (32 experts) TP 2 x DP 4
  with expert parallelism (2026-10-14). TP 8 with expert parallelism served
  on vLLM 0.22.1, so this is not assumed to hold on other builds.

## Data-parallel replicas hang on first requests (seen on two images)

- Rule: with `--data-parallel-size` above 1 the server reports healthy, then
  the first benchmark requests never complete.
- Fails with: `TimeoutError: RPC call ... timed out`

<!-- kb-scope kind=measured_result model_ids=Qwen/Qwen3.8-27B,google/gemma-4-31B-it,google/gemma-3-27b-it tpu_gen=tpu7x engine=vllm-torchtpu -->

- Seen on: vLLM 0.22.1, Gemma-3-27B TP 4 x DP 2, and a 2026-08-04 nightly
  build, gpt-oss-20b (2026-10-14). On vLLM 0.29.0, Gemma-4-31B and
  Qwen3.8-27B serve at TP 4 x DP 2.

<!-- kb-scope-generic
- Seen on: vLLM 0.22.1 and a 2026-08-04 nightly build, gpt-oss-20b
  (2026-10-14). On vLLM 0.29.0, replicas served without the hang.
-->

<!-- /kb-scope -->

## Prefill context parallelism (vLLM, structural)

- Rule: `--prefill-context-parallel-size` above 1 runs only on vLLM's Model
  Runner V2, for MLA models, without pipeline parallelism, data parallelism
  or multimodal inputs.
- Fails with: `NotImplementedError: MRV2 PCP currently supports MLA models
  only.`[^vllm-pcp]
- Source: vLLM v0.26.1rc0, `v1/worker/gpu/pcp_manager.py`,
  `config/parallel.py` and `config/vllm.py`. Not run on torch_tpu; re-check
  on newer images.

## Caveats

- Image-scoped rules are evidence from one or two serves each, not from the
  code. A rule seen only on other images is a reason to read the error
  carefully, not to avoid the layout.
- The table has no expiry: a newer image may lift a structural rule. When a
  layout listed here starts, record the image so the rule can be scoped.

## Related

- How the plan chooses TP and DP, and what fewer TP ranks with more
  replicas did to throughput: `index.py get vllm-tp-dp-plan`.
- The head-count rules vLLM itself applies: `index.py get vllm-model-config`.

## Sources

- `package/scripts/common/oss_meshes.py` (`KERNEL_CONSTRAINTS`) and its tests.
- Serves on tpu7x 2x2x1 of 2026-10-13 to 2026-10-15, on the images named in
  each section; each failure signature is quoted from that serve's server
  log.

<!-- kb-scope kind=measured_result model_ids=Qwen/Qwen3.5-397B-A17B-FP8,zai-org/GLM-5.2-FP8 tpu_gen=tpu7x engine=vllm-torchtpu -->

- TP 1 + EP serves: TP 1 x DP 8 + EP 8 on tpu7x 2x2x1, image
  `sha256:51aa3da5`, 2026-11-18 (`oss_meshes.py` `engine_devices`); TP 1 x
  DP 16 + EP on tpu7x 2x2x2, image
  `vllm/vllm-torchtpu:nightly-20261124-ec99d51-v0.33.0`
  (`sha256:77a50a52`), 2026-11-24/25, a golden-config serve.

<!-- kb-scope-generic
- TP 1 + EP serves: TP 1 x DP N (N > 1) + EP on single-host and 2-host
  tpu7x slices (`oss_meshes.py` `engine_devices`).
-->

<!-- /kb-scope -->

[^tt-topo]: [torch_tpu `csrc/common/tpu_hardware.cc`](https://github.com/google-pytorch/torch_tpu/blob/main/csrc/common/tpu_hardware.cc). code-reference. Per-generation device topologies in the `TpuSpec` tables (v5e, v5p, v6e have 1 device; v7 starts at 2) and the `No TPU topology found for count` error; checked at commit 1658669, 2026-11-18. The Python `hardware.get_tpu_topology()` that used to hold them is deprecated since 0.2.1 in favour of `torch.tpu.get_device_properties().topology()`.
[^vtt-pp]: [vllm-torchtpu `platforms/pp_validation.py`](https://github.com/vllm-project/vllm-torchtpu/blob/main/src/vllm_torchtpu/platforms/pp_validation.py). code-reference. Rejects pipeline parallelism with tensor parallelism inside a stage; checked at commit a20f4a9b14e1. URL checked 2026-10-28.
[^vtt-gdn]: [vllm-torchtpu `kernels/gdn/v3/config.py`](https://github.com/vllm-project/vllm-torchtpu/blob/08cbd646b22ea40c82ddf32ca08482cb6c878224/src/vllm_torchtpu/kernels/gdn/v3/config.py). code-reference. `triangular_block_size` from the per-device value heads, a power of two since 47f0d014a ("GDN v3: constrain triangular_block_size to a power-of-two divisor of the chunk", #2438, 2026-11-17); checked at commit 08cbd64, 2026-12-04. The old formula was checked at a20f4a9b14e1 on 2026-10-28.
[^vllm-pcp]: [vLLM `v1/worker/gpu/pcp_manager.py`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/pcp_manager.py). code-reference. Prefill context parallelism limits (MLA only, no MM inputs); checked at commit e96b490b1204. URL checked 2026-10-28.
