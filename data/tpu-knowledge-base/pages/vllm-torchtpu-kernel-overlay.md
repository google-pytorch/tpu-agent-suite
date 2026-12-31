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
entry: vllm-torchtpu-kernel-overlay
keyword: vllm-torchtpu-kernel-overlay
url: not applicable -- see Sources
authority: first-party-verified
retrieved: 2026-12-06
source_updated: 2026-12-06
generator: authored
---

# Putting a custom Pallas kernel into vLLM on vllm-torchtpu

Two traps make a new kernel silently not run in a vllm-torchtpu server: a
Python branch in the compiled forward is decided once, when the model is
traced, and a patch applied in the API-server process never reaches the
worker processes that run the model. Ship the kernel as a vLLM general
plugin, so that every process loads it, and prove it ran from the workers'
own output. The `TPU_KERNEL_RELOAD_MODULES` hot-reload hook is for iterating
on a kernel that is already wired in, not for wiring a new one in.

Each claim below is marked **documented** (read in the cited public source)
or **observed** (seen in one agent run, not re-checked).

## Applies when

- The engine is `vllm` with the `vllm_torchtpu` platform plugin.
- You are replacing or adding a Pallas kernel on the serving path (attention,
  MoE, a fused norm) without forking the plugin.
- A patched kernel shows no effect on throughput, or never appears in a trace.

## Trap 1: a branch in the traced forward is frozen at trace time

- **Documented.** vLLM compiles the model's `forward` with `torch.compile`:
  Dynamo traces it once and later calls run the captured graph, and vLLM
  drops the guards `torch.compile` would use to notice that a traced value
  changed ([vLLM `docs/design/torch_compile.md`, "Dynamic shapes and vllm
  guard dropping"](https://github.com/vllm-project/vllm/blob/c0e35334b8c4c904f45bd41eea3035a6634377d4/docs/design/torch_compile.md#L38-L42)).
  vllm-torchtpu runs the model under `torch.compile(backend="tpu",
  fullgraph=True)`
  ([`docs/developers_guide/coding_guidance.md`](https://github.com/vllm-project/vllm-torchtpu/blob/058df2208d097feab0c4896f40d33039ff565797/docs/developers_guide/coding_guidance.md#L85-L91)).
  So a Python `if` on a non-tensor value in the traced code (a decode-vs-prefill
  flag, an environment variable) takes whichever side it took while tracing,
  for every later step. The plugin's own rule R-4.3 states the same trap for
  environment reads inside jitted kernels
  ([`coding_guidance.md`](https://github.com/vllm-project/vllm-torchtpu/blob/058df2208d097feab0c4896f40d33039ff565797/docs/developers_guide/coding_guidance.md#L264-L284)).
- **Observed.** In one kernel-development run, a decode-only kernel guarded by a
  decode check in the model's forward never ran; it ran once the check moved
  inside the op that calls the kernel.
- **Do instead:** decide inside the custom op from its inputs (shapes, or the
  attention metadata it receives), or register one op per case.

## Trap 2: a patch in the API-server process is not seen by the workers

- **Documented.** vLLM runs the model in separate processes, and "every
  process created by vLLM needs to load the plugin"
  ([vLLM `docs/design/plugin_system.md`](https://github.com/vllm-project/vllm/blob/c0e35334b8c4c904f45bd41eea3035a6634377d4/docs/design/plugin_system.md#L7)).
  vllm-torchtpu's patch guide says the same about its own patches: "Parent
  platform activation alone does not cover a spawned worker"; worker-side
  patches go in the `worker_init` stage, which runs in `TPUWorker.__init__`
  in each worker
  ([`docs/developers_guide/tpu_patch_mechanism.md`](https://github.com/vllm-project/vllm-torchtpu/blob/058df2208d097feab0c4896f40d33039ff565797/docs/developers_guide/tpu_patch_mechanism.md#L16-L22)).
  vLLM endpoint plugins, by contrast, load only in the API-server process
  ([`plugin_system.md`](https://github.com/vllm-project/vllm/blob/c0e35334b8c4c904f45bd41eea3035a6634377d4/docs/design/plugin_system.md#L56)).
- **Observed.** In the same run, a monkey-patch applied from the launch script
  (the API-server process) to skip a mixed prefill/decode pass changed
  nothing, because the engine's workers never imported it.

## The working pattern: a general-plugin overlay

- **Documented.** Register a function under the `vllm.general_plugins` entry
  point group in your own package; vLLM loads that group in every process it
  creates ([`plugin_system.md`](https://github.com/vllm-project/vllm/blob/c0e35334b8c4c904f45bd41eea3035a6634377d4/docs/design/plugin_system.md#L7-L48)).
  vllm-torchtpu itself loads its layers this way
  (`torchtpu_layers = "vllm_torchtpu.layers:register_layers"`,
  [`pyproject.toml`](https://github.com/vllm-project/vllm-torchtpu/blob/058df2208d097feab0c4896f40d33039ff565797/pyproject.toml#L134-L135)),
  and its `register_attention_backend` is meant to be called from such an
  entry point
  ([`layers/adapter/attention_backend.py`](https://github.com/vllm-project/vllm-torchtpu/blob/058df2208d097feab0c4896f40d33039ff565797/src/vllm_torchtpu/layers/adapter/attention_backend.py#L39-L47)).
- **Documented.** The plugin function must be re-entrant: vLLM may call it
  more than once in one process
  ([`plugin_system.md`](https://github.com/vllm-project/vllm/blob/c0e35334b8c4c904f45bd41eea3035a6634377d4/docs/design/plugin_system.md#L60)).
  `VLLM_PLUGINS` filters plugins by name, so if it is set it must include
  yours ([L43](https://github.com/vllm-project/vllm/blob/c0e35334b8c4c904f45bd41eea3035a6634377d4/docs/design/plugin_system.md#L43)).
- **Documented.** A registered attention backend's enum member does not
  survive spawned or Ray workers, which unpickle the config before loading
  plugins; the plugin raises rather than run with it
  ([`attention_backend.py`](https://github.com/vllm-project/vllm-torchtpu/blob/058df2208d097feab0c4896f40d33039ff565797/src/vllm_torchtpu/layers/adapter/attention_backend.py#L65-L73)).
- **Observed.** The run that hit both traps ended with a small package whose
  general-plugin entry point replaced the kernel call in the model's layer;
  the kernel then ran in every worker.

## The `TPU_KERNEL_RELOAD_MODULES` hook: a dev loop, not an overlay

Read from vllm-project/vllm-torchtpu at `058df220` (2026-12-06); the hook was
added on 2026-07-13.

- **Documented.** It works only with `TPU_KERNEL_ITER_MODE=1`, a development
  aid that is off by default
  ([`envs.py`](https://github.com/vllm-project/vllm-torchtpu/blob/058df2208d097feab0c4896f40d33039ff565797/src/vllm_torchtpu/envs.py#L823-L830)).
  That mode adds a `POST /reload_kernel` route to the API server, which asks
  every worker to run `reload_kernels`
  ([`platforms/tpu_platform.py`](https://github.com/vllm-project/vllm-torchtpu/blob/058df2208d097feab0c4896f40d33039ff565797/src/vllm_torchtpu/platforms/tpu_platform.py#L380-L427),
  [`worker/tpu_worker.py`](https://github.com/vllm-project/vllm-torchtpu/blob/058df2208d097feab0c4896f40d33039ff565797/src/vllm_torchtpu/worker/tpu_worker.py#L980-L1002)).
- **Documented.** `reload_kernels` re-imports the listed modules that are
  already imported (others are skipped with a warning) and rebuilds only the
  ops whose owners registered a builder and a `make_dispatcher` indirection.
  The default list is the plugin's experimental RPA kernels; a signature
  change still needs a restart
  ([`compilation/kernel_reload.py`](https://github.com/vllm-project/vllm-torchtpu/blob/058df2208d097feab0c4896f40d33039ff565797/src/vllm_torchtpu/compilation/kernel_reload.py#L14-L78)).
- **Documented.** The mode changes what you measure: it splits the compiled
  graph at the RPA ops so they run eagerly, and leaves TorchTPU's eager mode
  at its previous setting instead of `DEFER_AND_FUSE`
  ([`tpu_platform.py`](https://github.com/vllm-project/vllm-torchtpu/blob/058df2208d097feab0c4896f40d33039ff565797/src/vllm_torchtpu/platforms/tpu_platform.py#L1256-L1272),
  [L333-L342](https://github.com/vllm-project/vllm-torchtpu/blob/058df2208d097feab0c4896f40d33039ff565797/src/vllm_torchtpu/platforms/tpu_platform.py#L333-L342)).
- **Reading of the source, not run:** the hook cannot put a new kernel on the
  serving path by itself, because nothing calls a module the model does not
  already import and dispatch through. Use it to iterate on the body of an
  RPA kernel, or of an op your overlay registers through `make_dispatcher`
  and `register_builder`; ship the result as a plugin, and measure with the
  mode off.

## Prove the kernel ran

- **Observed.** The run confirmed its kernel from a log line printed inside
  the op, once per shard, on decode batches: one line per worker meant every
  worker took the new path. A line that appears once, or only in the
  API-server process, means trap 1 or trap 2.
- **Documented.** A Pallas kernel's name shows up in a profile trace and in
  compile errors (see `vllm-torchtpu-attention-backend` for the RPA kernel
  name forms); look for yours in a trace of a decode step.
- Compare against the same server without the overlay: a kernel that runs but
  does not change decode step time has not paid off yet.

## Sources

- vllm-project/vllm-torchtpu at
  [`058df220`](https://github.com/vllm-project/vllm-torchtpu/tree/058df2208d097feab0c4896f40d33039ff565797):
  `compilation/kernel_reload.py`, `envs.py`, `platforms/tpu_platform.py`,
  `worker/tpu_worker.py`, `layers/adapter/attention_backend.py`,
  `pyproject.toml`, `docs/developers_guide/tpu_patch_mechanism.md`,
  `docs/developers_guide/coding_guidance.md`.
- vllm-project/vllm at
  [`c0e35334`](https://github.com/vllm-project/vllm/tree/c0e35334b8c4c904f45bd41eea3035a6634377d4):
  `docs/design/plugin_system.md`, `docs/design/torch_compile.md`.
- Observed claims: one tpu-kernel-development run serving a 32B dense model on
  vllm-torchtpu (2026-10); its logs were not re-read for this page.
