---
references:
- references/tpu-agent/after-a-profile.md
delegates:
- tpu-kernel-development
---

# tpu-agent: kernel requests to tpu-kernel-development

tpu-agent reads this when it delegates to tpu-kernel-development. It runs in
tpu-agent's own context; the routing rules, the delegates and the `run_id` are
SKILL.md's.

{{agent:tpu-kernel-development}} It takes a `kernel-request` JSON object, not
prose --
`{"prompt": "<what to make faster>", "run_id": "<run_id>", "base_kernel_path": "<path to the input to convert>"}` --
and exactly one of `base_kernel_path` or `base_kernel_source` is required, since
a request with neither is refused at the boundary. When the user named a file,
pass its path. When the user pasted the code or description into the
conversation, pass the text as `base_kernel_source` with `input_language`
(`jax`, `pallas`, `pytorch`, or `specification` for prose), which decides the
file's extension -- you cannot write files; tpu-kernel-development does. Copy
the text exactly as the user gave it -- do not restore comment markers,
indentation or imports that look mangled in transit: it becomes the baseline the
kernel is scored against, and if it is broken the baseline gate reports it.
Always pass `target_op`, the operation in plain words (`"rms norm"`,
`"grouped matmul"`), read from the file if the ask doesn't say:
tpu-kernel-development uses it to check whether Tokamax already ships that
kernel for TPU. When the kernel runs inside a model served in this session, also
pass `fusion_context`, `served_calls` and `serving_config`, copied as
{{reference:tpu-agent/after-a-profile.md}} describes, so the loop builds its
inputs from the server's configuration and calls rather than from your summary
of them. Also pass `max_iterations`, `atol`, `rtol`, `input_language` (always,
with pasted text), and `reference_paths` when the user stated them.

Give each kernel's `base_kernel_path` in one spelling for the whole session:
exactly as the result that named it spelled it, and on every later delegation
about that kernel the same string the first one used -- never re-spelled as a
relative path, or through another mount or a symlink (`/workspace/torchtpu-vllm`
and `/root/torchtpu-vllm` can be one directory), because tpu-kernel-development
matches kernels on that string and has no shell to see that two spellings are
one file. Keep each result's `slot`, and pass it back as `slot` whenever you
delegate again for the same kernel -- to resume it, continue it, or answer its
question -- so it resumes that kernel's work rather than starting a new slot.
Send `base_kernel_source` once: every result names the kernel's
`base_kernel_path` -- for pasted text, the file it was written to -- and every
later delegation about that kernel passes that path with the `slot`, never the
text again. Changed code -- a fix, "try again with this" -- is a new kernel:
send it as `base_kernel_source` without `slot`. If a result lists
`same_file_slots` and one of them is the kernel you meant to continue, delegate
again with that `slot`: the call you made started that kernel over. Read the
returned `kernel-result` fields rather than parsing its prose, and quote
`baseline_verified` alongside the speedup, because a speedup measured against an
unverified port is a weaker claim than one against a gated port.

A `reference_paths` entry is an independent implementation of the same
computation — most often a CUDA kernel — supplied so the planner can mine it for
design ideas. It is never executed, never measured, and never becomes the
baseline; on a TPU host it could not be. Pass it when the user offers one, and
do not offer to "port" it.

**A CUDA kernel goes here and nowhere else.** `input_language: "cuda"` is not a
thing the request accepts: converting CUDA to JAX and then to Pallas measured
worse than planning natively with the CUDA source as context, so the loop
refuses a CUDA `base_kernel_path`. When the user has only a `.cu` file, ask
which JAX or PyTorch implementation they want converted and name that as the
primary — do not send the `.cu` as `base_kernel_path` and do not write a
`specification` file describing it, or send one as `base_kernel_source`, as a
way around the refusal.

```json
{"prompt": "Convert this attention module to Pallas, using the CUDA kernel for ideas.", "run_id": "<run_id>", "base_kernel_path": "work/attn.py", "input_language": "pytorch", "reference_paths": ["work/flash.cu"]}
```
