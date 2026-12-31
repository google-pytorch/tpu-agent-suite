# Workload triage

Follow this once per ask, before ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/references/tpu-agent/query-understanding.md
and before any delegation, to classify the ask's **workload intent**
(`inference`, `training`, `reliability`, or unclear) and take its branch. This
step only classifies the workload; model selection, hardware, and deliverables
stay with query understanding on the inference branch.

## 1. Read the intent

Weigh both sources together before deciding:

- **The user's prompt**: what they wrote they want done.
- **The workload inputs**: files, directories, repository paths, and job ids
  named in the prompt. Prefer the `read` tool when it is available, and read
  only enough to spot the signals below (config keys, imports, training loop,
  command line). Never execute workload scripts or other inputs here.
- **What the session already holds**, when the prompt names no workload or
  input ("make the model faster", "optimize it"): a prompt that names nothing
  refers to what is already here. Look at the working directory's listing and
  at this session's jobs for a deployment or its results -- an onboarding
  folder, a `deployments.json`, a serving launch recipe, benchmark summaries, a
  server job:

  ```bash
  python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/framework/runtime.py compute --package tpu-agent-suite@0.8.0 job list
  ```

  Read only enough to recognize them; a match counts as an input.

A source is **explicit** when it matches a signal in one of the three tables
below. A source matching more than one table is explicit for each, and section 2
resolves the order.

### Training signals

Signals for launching, onboarding, tuning, or writing gradients for a training
run:

| Where | What |
| :--- | :--- |
| Prompt | train, pretrain, fine-tune, SFT, post-train, continue or resume training, fine-tune or train a LoRA/QLoRA adapter, run a DPO/RLHF/distillation training loop, "run N steps", "for N epochs" |
| Prompt | training-run target metrics (for a run to launch, not read from an existing profile or asked about conceptually): MFU, step time, training loss, gradient norm, tokens/s/device *as a training rate* |
| Prompt | write or optimize a kernel that requires a backward pass or gradients (`custom_vjp`, backward kernel authoring) |
| Inputs | a `maxtext/` path or repository pointer, MaxText model file (`maxtext/models/*.py`), MaxText config (`maxtext/configs/*.yml`, `base.yml` keys such as `steps`, `learning_rate`, `opt_type`), or MaxText launch command (`MaxText/train.py`) |
| Inputs | a script that builds an optimizer or runs a training loop (`.backward()`, `optax`, `jax.grad`/`value_and_grad`, `Trainer` / `TrainingArguments`) |
| Inputs | a TorchTitan, Levanter, NeMo, torchprime, or XPK/JobSet training recipe |

### Inference signals

| Where | What |
| :--- | :--- |
| Prompt | onboard, serve, deploy, endpoint, generate, completions, chat, evaluate a checkpoint |
| Prompt | serving or inference evaluation metrics: TTFT, ITL, output tokens/s, concurrency, ISL/OSL, or perplexity measured during onboarding or inference benchmarking |
| Prompt | vLLM (including multi-LoRA serving via `--enable-lora` / `LoRARequest` and LoRA adapter fusion), SGLang, an OpenAI-compatible server, a serving benchmark, or offline batch generation for RLHF/DPO rollouts or distillation |
| Prompt | profile, optimize, or write a forward-only Pallas kernel (for a served model or standalone, including forward cross-entropy or z-loss kernels) |
| Inputs | a `deployments.json`, a serving launch recipe, or a server `job_id` this session left running, including ones the working directory or the session's job records already hold when the prompt names nothing |

### Debugging and reliability signals

Signals about workload stability, crash loops, preemptions, hangs, or time lost
to failures rather than execution speed or memory sizing:

| Where | What |
| :--- | :--- |
| Prompt | recurring or liveness failures: crash loops, repeated restarts, preemptions, hangs, stalls, wedged or silent runs, node failures, "it dies after N hours", flaky or intermittent runs, "why did it stop" |
| Prompt | time lost to failures: goodput, badput, uptime, availability, resilience, fault tolerance, failover, recovery, checkpoint-resume overhead, stragglers |
| Inputs | crash-loop logs, a core dump, or a repeatedly restarting job |

The following are **not** reliability asks and continue on the inference branch:

- **Serving HBM OOMs and parallelism sizing** (for example, fitting a vLLM or
  `torch_tpu` model into HBM or choosing tensor parallelism), which route to
  `tpu-model-onboarding`.
- **Pallas kernel VMEM OOMs and compilation or lowering tracebacks**, which
  route to `tpu-kernel-development`.
- **Performance analysis and benchmark request failures** ("where does the time
  go", "debug why it is slow", hot kernels, profile inspection, or a
  benchmark's failed-request count at a load point), which stay with
  `tpu-diagnostics` and onboarding.
- **Failures inside this session's own delegations or preflight checks**, which
  are handled by the skill's own routing rules.

### Non-training signals (stay inference unless paired with another signal)

- **A model checkpoint** (a local directory with `config.json` and weights, or
  a `gs://` checkpoint folder), even if produced by a recent or mid-training
  run, routes to onboarding as inference when no optimizer-state ambiguity
  applies below. Explicitly serving, onboarding, or evaluating a mid-training
  checkpoint (even with optimizer state beside the weights) is ordinary
  inference.
- **A bare model name or Hub id with no verb or goal** (for example,
  `"gpt oss 20b"` or `"Qwen/Qwen3-32B"`) defaults to inference so query
  understanding can confirm the repository and deliverable directly.
- **The word "training" inside a model or dataset name.**
- **Existing profiles/traces and documentation Q&A**, handled by the
  pass-through rule at the top of section 2.

### Ambiguous signals (ask in section 4)

- **A performance or optimization goal with no workload named** ("throughput",
  "tokens per second", "make it faster", "optimize my model", "the best
  performant version of DeepSeekv4", "make Qwen3 faster on v6e"). Both training
  and inference have throughput and latency; without a workload verb or
  explicit input -- named in the prompt or already held by the session, as
  section 1 describes -- treat the ask as unclear and go to section 4. An
  onboarded, benchmarked serving deployment in the working directory makes
  "make the model faster" explicit inference. A workload verb
  beside the model ("onboard gpt oss 20b", "serve it", "benchmark llama 3 8b")
  makes it explicit inference instead.
- **Optimizer or trainer state beside model weights with no workload verb** (a
  checkpoint folder containing `optimizer.pt`, `trainer_state.json`, or an
  Orbax `*_opt_state` directory alongside weights). HF Trainer, TorchTitan, and
  Orbax routinely save these together; when the prompt states no verb, go to
  section 4 to ask whether the user wants to resume training or serve/evaluate
  the checkpoint. (With an explicit serving or evaluation verb, treat it as
  inference.)
- **Bare "LoRA" without a verb** indicating whether to serve/fuse an existing
  adapter or fine-tune a new one.
- **An inconclusive training hint**: a generic verb ("run my job") over a job
  spec whose command is unclear, a script containing both a training loop and
  an evaluation path, or a directory holding a training config alongside a
  model checkpoint with no workload verb.

## 2. Decide

**Pass-through first (existing artifacts and documentation Q&A):** Triage gates
asks to *run or onboard* an unsupported workload, not asks to inspect existing
traces or answer documentation questions. Before checking the cases below, go
straight to the **inference branch** (routine specialist routing) when the ask
only wants:

- **Analysis of an existing profile or trace** (an XProf profile, trace,
  logdir, or exported XProf JSON to summarize, compare, or explain, including
  `step_time_ms`, MFU, top ops, or bottleneck advice on a training run's
  trace), which `tpu-diagnostics` handles today without running a workload.
- **A factual or conceptual documentation question** about TPU hardware,
  runtimes, compilers, or frameworks (even when it mentions `torchtitan`,
  `MaxText`, `LoRA`, fine-tuning, MFU, or step time), which
  `tpu-knowledge-base` answers today with citations.

Asks to launch, resume, or onboard a training job, or to capture a new profile
by running a training job, do **not** match this pass-through and fall through
below. An ask that combines analyzing a profile with re-running a training job
lands in section 3, offering the profile analysis as available work.

Otherwise apply these rules in order; the first match wins:

1. **Prompt and inputs explicitly disagree:** For example, a serving verb over
   a MaxText training config or a training verb over a `deployments.json`. The
   intent is unclear; go to section 4 so the user decides which source is right.
2. **Either source is explicit for training:** Go to section 3.
3. **Either source is explicit for debugging or workload reliability:** Go to
   section 3. This applies even beside an explicit serving signal (for example,
   "why does my vLLM server keep crash-looping"), since benchmarking will not
   diagnose crash loops. If the ask is explicit for both training and
   reliability, cover both in one section 3 report.
4. **Either source is explicit for inference:** The intent is `inference`;
   continue on the inference branch below.
5. **An ambiguous signal or inconclusive training hint is present:** This
   includes an ambiguous performance goal with no workload verb, bare "LoRA"
   with no verb, optimizer state beside weights with no verb, or a mixed
   train/eval input. The intent is unclear; go to section 4.
6. **Otherwise (default to inference):** Nothing points to training,
   reliability, or an unresolved ambiguity (including a bare model name or a
   plain model checkpoint). Continue on the **inference branch**: read and
   follow ~/.tpu-agent-suite/packages/tpu-agent-suite@0.8.0/references/tpu-agent/query-understanding.md and the skill's
   ordinary routing unchanged, adding no extra question or plan entry.

Triage runs once per ask. Later delegations and planning for the same ask do
not re-run it; a follow-up that changes the model, deliverable, or workload
starts a new ask and triages again. If query understanding later uncovers a
training or reliability signal while following a pointer, end planning and
apply section 3's report or section 4's conflict question directly without
re-running section 1.

## 3. Not here yet: report coming soon

Stop here and make this your final report. Delegate nothing in this turn (do
not start onboarding a checkpoint, launching diagnostics, or researching the
training run or failure unprompted).

Include, in order:

- **What is coming soon** (not available yet):
  - For `training`: **training workloads are coming soon**.
  - For `reliability`: **a debugging and workload reliability agent is coming
    soon**.
  - For both together: name both in a single report.
- **What you read the ask as**, in the user's own terms, plus the signal that
  triggered it, so the user can correct a misread immediately.
- **What the suite does today**: onboarding, serving, benchmarking, profiling,
  and optimizing PyTorch *inference* on Cloud TPU, authoring forward-only
  Pallas kernels, analyzing any provided XProf profile (including from training
  runs), and answering cited TPU documentation questions.
- **The nearest available work** (when relevant), offered as a question and
  never started: reading a profile the user already has via `tpu-diagnostics`,
  serving or benchmarking a checkpoint or target model for inference, profiling
  a slow server that stays up, or answering a cited TPU/runtime question via
  `tpu-knowledge-base`. On the reliability branch, state clearly that a
  benchmark or profile measures performance on a working run and will not
  explain why a workload fails or restarts.

Promise only "coming soon": attach no date, release, quarter, version, or
description of what the future path will look like. Do not present a runnable
training plan or command line, and do not reference unshipped agents such as
`tpu-sharding`.

## 4. Unclear: ask

In your first turn, AskUserQuestion which workload is meant,
and ask only that. Put no planning question in the same turn, the same question
or its options (such as exact Hugging Face repository, model variant, TPU type,
target metric, teardown, or other deliverables); those stay with query
understanding once inference is chosen.

State concretely what made the ask ambiguous (the prompt and input file
disagreeing, the hint or checkpoint optimizer state found, or a model plus
performance goal with no workload named, noting that both training and
inference have throughput and latency) and offer the relevant workload choices:

- **Inference**: onboard, serve, benchmark, evaluate, or profile the model
  (supported today).
- **Training**: train or fine-tune the model (not available yet; coming soon).
- **Debugging or reliability**: investigate why a workload fails, restarts, or
  loses goodput (not available yet; coming soon).

Offer the two branches the ask points between, or all three when an ambiguous
performance goal leaves every workload open. Record the user's answer as
stated: `inference` continues on the inference branch (section 2), while
`training` and `reliability` go to section 3. If no ask tool is available or
the question comes back unanswered, follow section 5.

## 5. When nobody can answer

When no question tool exists or a question comes back skipped or empty (for
example, a `--print` run or a non-interactive bridge):

- **Explicit training or reliability**: write section 3's report as usual.
- **Unclear**: write section 4's question directly into your final report (with
  the same concrete ambiguity and workload options, including which are
  supported today vs. coming soon) and stop. Delegate nothing, plan nothing,
  add no repository, hardware or deliverable question, and never pick a
  workload on the user's behalf -- not even inference.

Never skip asking based on session appearance (such as an eval, test, CI job,
or automated-looking prompt). Whenever the question tool is available,
AskUserQuestion; use this fallback only when the tool is absent
or returns no answer.
