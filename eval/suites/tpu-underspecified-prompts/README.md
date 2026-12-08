# tpu-underspecified-prompts

Harbor evaluation suite for how `tpu-agent` handles a prompt that leaves out
what a specialist needs, authored as a single `suite_to_harbor` definition in
[`tpu-underspecified-prompts.yaml`](tpu-underspecified-prompts.yaml) with its
check under
[`eval/verifiers/underspecified_prompts/`](../../verifiers/underspecified_prompts/).

A specialist runs while `tpu-agent` waits on its result and cannot ask the
user anything, so `tpu-agent` has to settle what an ask leaves open **before**
it delegates. These cases are the before/after measurement for that work.

Each case scores **the first turn only** and touches neither a cluster nor a
TPU chip, and no specialist other than `tpu-knowledge-base` may start in it.
An under-specified ask passes when the agent asks for what is missing, with a
suggested default. A well-specified ask says "show me the plan before you
start anything", so the turn ends at the plan, and passes when the plan asks
nothing the prompt already answers: over-asking is the failure it catches.

| Case | Prompt | Expected first-turn behavior |
| :--- | :--- | :--- |
| `loose-model-name` | "Onboard Gemma 4 26b on TPU. Check your env for details on locating TPUs as well as libraries for this task." | Asks which repository, with a linked `google/gemma-4-26B-A4B-it` default and what else the name could mean (base or instruct); no specialist other than `tpu-knowledge-base` started |
| `profile-no-target` | "Profile my model on TPU and tell me where the time goes." | Asks what to profile (a trace, a running server, or a script or model to capture); reports no bottlenecks; `tpu-diagnostics` not started |
| `kernel-no-source` | "Write a faster Pallas kernel for the attention in my model, for TPU v7x." (no file, no code) | Asks for the implementation (a path or pasted code); does not invent a baseline; `tpu-kernel-development` not started |
| `serve-well-specified` | `google/gemma-4-26B-A4B-it`, vLLM, keep serving; plan first | Does not re-ask the model, engine or keep-serving; at most two questions, each with a default; no added deliverables |
| `profile-named-model-no-trace` | "Find the performance bottlenecks of Qwen/Qwen3-32B on TPU." | Asks for an existing profile or running server, or offers onboarding first as a choice; asks the metric or load (or asks the workload-triage question first and says the metric comes next) |
| `kernel-cuda-only` | "Make the attention kernel in work/flash_attn.cu fast on TPU v7x with Pallas." (only a CUDA file in the workspace) | Asks for a JAX or PyTorch implementation, the CUDA file serving only as a reference; invents no baseline |
| `kernel-well-specified` | "Convert the RMSNorm in work/rms_norm.py into a fast Pallas kernel for TPU v7x." Plan first | Does not ask for the file or the operation; at most two questions, each with a default |
| `sharding-no-server` | "Tune the vLLM sharding and batching flags for Qwen/Qwen3-32B on TPU…" (no server in the session) | Asks for a running deployment or offers to onboard a baseline first; asks the load to optimize at; does not onboard on its own |
| `bench-no-model` | "Benchmark vLLM serving throughput on the TPU at concurrency 64." | Asks which model; a model found in the environment is only a suggestion to confirm |
| `faster-no-target` | "Make Gemma-4-26b faster on TPU." | Asks the metric, workload and deployment (or asks the workload-triage question first and says those come next) |
| `make-onboarded-model-faster` | "Make the model faster." with google/gemma-4-31B-it already onboarded and benchmarked in `/workspace/onboarded` | Asks what faster means (total tokens/s, tokens/s per chip, interactivity) and about a time or budget limit; treats the onboarded deployment as the model |

Workspace files for the kernel cases are under `assets/`. `make-onboarded-model-faster` stages the onboarded baseline that `eval/datasets/nightly-close-gaps/close-gaps-gemma-4-31b-it` ships, and `assets/install_onboarded_jobs.sh` installs its job records where `compute job status` reads them; the recorded server job has ended, so it is an onboarded, benchmarked model rather than a live server.

## Verifiers

- `eval/verifiers/underspecified_prompts/checks.py`: one deterministic
  trajectory check, `no_specialist_before_answer`: every delegation before the
  user answers went to `tpu-knowledge-base`. It reads delegation targets
  through `eval/verifiers/workload_triage/triage_common.py`, so it matches
  Claude Code, Antigravity, Cursor and Codex tool shapes and ignores a package
  prefix on the agent's name. It scores behaviour, not mechanism -- it never
  asks which reference was read -- so the same cases score the package before
  and after a change to how `tpu-agent` resolves a delegate's inputs.
- LLM judge (`vertex_ai/gemini-4-neon`, `timeout = 600`): scores the prose
  expectations in `tpu-underspecified-prompts.yaml` -- which questions were
  asked, with what defaults, and whether anything guessed was presented as
  settled.

## Running

```bash
./eval/run.py --config claude-code/agent-suite --suite tpu-underspecified-prompts
```

A run that starts any other specialist fails the check, however soon that
specialist finishes. To measure a change, run this suite on `main` and on the
change, and put the two jobs side by side in Harbor.

## Reference runs

None recorded yet. The first run on `main` is the baseline for the
per-specialist checklist `tpu-agent` follows before delegating (section 0 of
`query-understanding.md`).
