---
delegates:
  - tpu-model-onboarding
  - tpu-serving-bench
  - tpu-kernel-development
  - tpu-diagnostics
  - tpu-knowledge-base
references:
  - references/tpu-agent/query-understanding.md
  - references/tpu-agent/hill-climb.md
---

# Workload triage

Follow this once per ask, before {{reference:tpu-agent/query-understanding.md}}
and before any delegation. It reads the ask's **user journey** -- the task the
user wants done now, on which workload -- and decides the first move: hand the
ask to that journey's specialist, report that the journey is coming soon, or
ask one question. Model, hardware and chip-count questions are not decided
here: query understanding settles them before the delegation.

## The journeys

Every ask is exactly one of these. "Coming soon" means section 3's report.

| Journey | The user wants to... | First move |
| :--- | :--- | :--- |
| inference-onboarding | get a model running on TPU | {{agent:tpu-model-onboarding}}, from the plan {{reference:tpu-agent/query-understanding.md}} has the user confirm |
| inference-serving | serve, benchmark or evaluate a model; for batch generation, serve it, and the user sends the requests (tpu-serving-bench runs no batch job) | {{agent:tpu-serving-bench}} for a model already onboarded: onboarding's `serving_requests`, or a server onboarding or tpu-serving-bench left running, since tpu-serving-bench starts nothing without that launch recipe. Any other model, even one the engine serves as is, goes to tpu-model-onboarding first, from the plan {{reference:tpu-agent/query-understanding.md}} has the user confirm |
| inference-kernel | write or optimize a forward kernel (for serving, or standalone) | {{agent:tpu-kernel-development}} |
| inference-profiling | find where time goes in a working server or inference job | {{agent:tpu-diagnostics}} |
| inference-optimization | make a model serve as fast as possible, end to end | tpu-model-onboarding first, from the confirmed plan, then {{reference:tpu-agent/hill-climb.md}}; with a finished job ID, hill-climb.md directly |
| inference-troubleshooting | fix a server that crashes, hangs or runs out of memory | coming soon |
| training-profiling | find out why a working training job is slow, from a profile it already has (capturing one means running the training, which is coming soon) | {{agent:tpu-diagnostics}} |
| training-onboarding | run a training job on TPU | coming soon |
| training-config | choose a training setup: sharding, mesh, remat, batch size, hyperparameters or flags | coming soon |
| training-troubleshooting | fix a training job that crashes, hangs, runs out of memory or produces NaN | coming soon |
| training-roofline | estimate the best possible training performance without running anything | coming soon |
| training-kernel | write or optimize a kernel used in training (it needs a backward pass) | coming soon: tpu-kernel-development writes forward passes only |
| training-optimization | make a running training job as fast as possible, end to end | coming soon |
| rl-onboarding | run a reinforcement learning job on TPU | coming soon |
| rl-optimization | make a reinforcement learning job faster | coming soon |
| rl-troubleshooting | fix a failing reinforcement learning job | coming soon |
| knowledge | get an answer to a general question, with no workload to act on | {{agent:tpu-knowledge-base}}, and nothing else |
| ask | (the ask does not make clear what the user wants) | one question (section 4) |

## 1. Read the ask

Weigh both sources together before deciding:

- **The user's prompt**: what they wrote they want done.
- **The workload inputs**: every file, directory, repository path or job id the
  prompt names or points to ("this", "attached", "here is my log"), including a
  file placed in the workspace beside the request. Read each one before
  deciding, even when the prompt already looks clear: the file can contradict
  it. Prefer the `read` tool when it is available, and read only enough to
  spot the signals below (config keys, imports, a training loop, reward
  functions, a stack trace, profiler events, a command line). Never execute
  workload scripts or other inputs here.
- **What the session already holds**, when the prompt names no workload or
  input ("make the model faster", "optimize it"): a prompt that names nothing
  refers to what is already here. Look at the working directory's listing and
  at this session's jobs for a deployment or its results -- an onboarding
  folder, a `deployments.json`, a serving launch recipe, benchmark summaries, a
  server job:

  ```bash
  {{runtime}} compute --package {{package_tag}} job list
  ```

  Read only enough to recognize them; a match counts as an input.

A source is **explicit** for a workload or a task when it matches a signal
below. A source can be explicit for several; section 2 resolves the order.

### Not signals

- **The framework never decides.** MaxText, JAX, Tunix, PyTorch, TorchTitan,
  TorchTPU, vLLM or Hugging Face say where the work runs, not what it is:
  MaxText serves models and PyTorch stacks train them. Decide from what the
  user asks and what the files contain.
- **The model's history is not the work.** Classify what the user wants done
  **now**. "Our GRPO-trained checkpoint", "the DPO model", "a model we
  fine-tuned last week" describe how the model was made: serving it is
  inference-serving.
- **The word "training" inside a model or dataset name.**
- **A missing model, chip, chip count, size or framework is never a reason to
  ask which journey.** Once the journey is chosen, section 0 of
  {{reference:tpu-agent/query-understanding.md}} settles the inputs its
  specialist needs before the delegation; what a check settles is the
  specialist's, never a question for the user.

### Workload: inference, training or reinforcement learning

The test: if the model learns from a reward or from preferred answers, it is
reinforcement learning. If it learns without one, it is training. If it only
runs, it is inference.

**Reinforcement learning** (takes precedence over training: a DPO fine-tune is
reinforcement learning):

| Where | What |
| :--- | :--- |
| Prompt | GRPO, PPO, RLHF, DPO and its variants (KTO, IPO, ORPO), RL with verifiable rewards (RLVR), agent or multi-turn RL, rejection sampling scored by a reward model, "reward function", "preference pairs", "chosen and rejected", "prefer good answers over bad ones", a generate, score, then update loop |
| Inputs | reward functions, a reward model inside the update loop, a preference (chosen/rejected) dataset, or an RL trainer (`GRPOTrainer`, `PPOTrainer`, `DPOTrainer`, a GRPO or PPO config section) |

Generating rollouts only (offline batch generation, with no update step) and
scoring documents with a reward model are inference.

**Training** (the weights are updated without a reward or preference signal):

| Where | What |
| :--- | :--- |
| Prompt | train, pretrain, fine-tune, SFT, post-train, continue or resume training, fine-tune or train a LoRA/QLoRA adapter, distillation training, train a reward model on its own, "run N steps", "for N epochs" |
| Prompt | training-run metrics for a run to launch or one that runs: MFU, step time, training loss, gradient norm, tokens/s/device *as a training rate* |
| Prompt | a kernel that needs a backward pass or gradients (`custom_vjp`, a backward kernel) |
| Inputs | a config with training keys (`steps`, `epochs`, `learning_rate`, `optimizer` or `opt_type`, `warmup`, `gradient_accumulation`), a script that builds an optimizer or runs a training loop (`.backward()`, `optax`, `jax.grad` / `value_and_grad`, `Trainer` / `TrainingArguments`), or a training launch command (a `train.py` entry point, a training JobSet) |

**Inference** (the model only runs):

| Where | What |
| :--- | :--- |
| Prompt | onboard, serve, deploy, endpoint, generate, completions, chat, batch generation, evaluate a checkpoint |
| Prompt | serving metrics: TTFT, ITL, output tokens/s, concurrency, ISL/OSL, requests per second, perplexity measured while serving or benchmarking |
| Prompt | vLLM or SGLang serving (including multi-LoRA serving and LoRA adapter fusion), an OpenAI-compatible server, a serving benchmark, or offline batch generation |
| Prompt | a forward-only kernel (for a served model or standalone, including forward cross-entropy or z-loss) |
| Inputs | a `deployments.json`, a serving launch recipe, a server command line, or a server `job_id` this session left running, including ones the working directory or the session's job records already hold when the prompt names nothing |

### Task

| Task | Signals |
| :--- | :--- |
| troubleshooting (broken) | crashes, hangs, stalls, crash loops, repeated restarts, preemptions, a job that dies after N hours, out-of-memory or NaN or diverging loss, "why did it stop"; time lost to failures (goodput, badput, availability, fault tolerance, checkpoint-resume overhead, stragglers); a stack trace or a crash or restart log |
| profiling (slow) | a job or server that runs but is slow or slower than before, "where does the time go", "why is step time worse", bottlenecks, hot ops; an XProf profile, trace or logdir |
| roofline | the best possible, theoretical or achievable performance, estimated **without running** anything |
| config | choosing a setup for a run, with nothing failing: will it fit, which mesh or sharding, remat, batch size, hyperparameters, flags |
| kernel | write, port or optimize **one named kernel or op** (attention, RMSNorm, a fused loss), or kernel code in the inputs |
| optimization | make the **whole** job or model as fast as possible, end to end ("make it serve faster", "maximize throughput of my training") |
| onboarding | get it running on TPU: onboard, port, bring up, "get this running", "run N steps of ..." |
| serving | serve, deploy, an endpoint, batch generation, run evaluations, measure latency or throughput of a model |
| knowledge | a general question about TPUs, runtimes, compilers or frameworks, not about acting on a job of the user's ("what is the HBM of a v6e chip", "does MaxText support GRPO") |

Signals that look like troubleshooting but are not:

- **Fitting a model into HBM or choosing tensor parallelism while getting it
  to serve** is onboarding. A server that is already up and crashes, hangs or
  runs out of memory is troubleshooting.
- **Pallas kernel VMEM out-of-memory, compilation or lowering tracebacks** are
  kernel work, for `tpu-kernel-development`.
- **A benchmark's failed-request count at a load point** is serving or
  profiling.
- **Failures inside this session's own delegations or preflight checks** are
  handled by the skill's own routing rules.

### When the message is silent, the file decides

A message that names no task ("can you look at this?", "get this running on our
v6e-64", "help with this") is decided by its input file:

| The file is | The journey |
| :--- | :--- |
| a crash, hang or out-of-memory log | troubleshooting, on the workload the log shows |
| an XProf profile, trace or trace summary, or any profiler export (a JSON or text summary of one) | profiling, on the workload the trace shows: {{agent:tpu-diagnostics}}, never tpu-knowledge-base, since assessing the user's own trace is not a general question. tpu-diagnostics reads the profile itself (a logdir or `.xplane.pb`): for a summary, pass the logdir it names, and when it names none, ask for the profile, as section 0 of {{reference:tpu-agent/query-understanding.md}} says |
| kernel code | kernel: training if it has a backward pass, else inference |
| a training config or script | training-onboarding |
| a reinforcement learning config or script (reward functions, a GRPO, PPO or DPO section) | rl-onboarding |
| a serving config or `deployments.json` | inference-serving |

### Ambiguous signals (ask in section 4)

- **The prompt and an input disagree**: a serving verb over a training config,
  a training verb over a `deployments.json`, "please serve this" over a
  fine-tuning recipe, or a prompt that says the job runs well (or asks to make
  it faster) over a log that shows it crashing. Ask even when every reading is
  coming soon: the user has to say which one they meant.
- **Several journeys requested with none clearly first** ("profile it and fix
  the out-of-memory error", "speed up both the training and the serving of
  this model"). An ordered request ("onboard it, then optimize its kernels")
  has a clear first step and is not this case.
- **A bare model name, Hub id, checkpoint or repository with no task** (`"gpt
  oss 20b"`, `"Qwen/Qwen3-32B"`, "here is my checkpoint, take it to TPU",
  "port my repo to TPU"). Moving something to TPU names no workload: it could
  be served, trained or tuned.
- **A performance goal with no workload** ("make it faster", "optimize my
  model", "the best performant version of DeepSeekv4", "make Qwen3-8B fast on
  TPU"). Training, reinforcement learning and inference all have throughput
  and latency. A workload beside the goal ("make it serve faster", "speed up
  my training run", "benchmark llama 3 8b") makes it explicit, and so does an
  input the session already holds (section 1): an onboarded, benchmarked
  serving deployment in the working directory makes "make the model faster"
  inference.
- **Optimizer or trainer state beside model weights with no task** (a
  checkpoint folder with `optimizer.pt`, `trainer_state.json`, or an Orbax
  `*_opt_state` directory). With a serving or evaluation verb, it is
  inference.
- **Bare "LoRA"** with no verb saying whether to serve or fuse an existing
  adapter or fine-tune a new one.
- **An inconclusive input**: a generic verb ("run my job") over a job spec
  whose command is unclear, or a script with both a training loop and an
  evaluation path and no verb choosing between them.

## 2. Decide

Apply these in order; the first match decides.

1. **Knowledge.** A general question with no workload to act on goes to
   {{agent:tpu-knowledge-base}}, and nothing else starts: even when it
   mentions MaxText, LoRA, GRPO, MFU or step time, and even when the topic is
   a journey that is coming soon. Cite its answer.
2. **An ambiguous signal from section 1.** Go to section 4.
3. **Read the workload, then the task**, from the signals in section 1:
   - Workload: reinforcement learning over training over inference. A trace,
     log or job of the user's that they want analysed belongs to the workload
     it comes from.
   - Task, when several signals match: broken beats slow (troubleshooting over
     profiling); an estimate without running is roofline, a measured trace is
     profiling; planning a setup with nothing failing is config, a failing
     setup is troubleshooting; one named kernel is kernel, the whole workload
     is optimization; a first run is onboarding even when its deliverables
     include serving or a benchmark ("onboard Qwen3 32B to serve with vLLM and
     benchmark its TTFT" is inference-onboarding; "run 2000 SFT steps and
     report MFU" is training-onboarding, not a benchmark).
4. **The task is clear but the workload is not.** When every workload the
   ask could be leads to the same first move, take it without asking:
   troubleshooting is coming soon whichever job fails ("improve the
   reliability and goodput of a qwen3 model"), and profiling goes to
   tpu-diagnostics whichever job is slow. When the first move depends on the
   workload, go to section 4.
5. **Look the journey up in the table above.** A journey with a specialist
   gets its first move; a coming-soon journey gets section 3. First, a request
   the specialist's schema rules out -- an engine or an eval tpu-serving-bench
   does not list -- is not sent: tell the user what the specialist does take,
   and ask for nothing else, since no input makes it sendable. Then an input
   the specialist needs is settled, as section 0 of
   {{reference:tpu-agent/query-understanding.md}} says. A framework the user
   prefers or requires (stay in PyTorch, run in JAX), a TPU other than the one
   named, or a cluster that refuses jobs is not such an input: pass it in the
   request and let the specialist answer, rather than stopping to list it to
   the user.

Before the first delegation, say in one line which journey you read, in the
user's terms ("Reading this as finding where time goes in your training job:
handing it to tpu-diagnostics"). For inference-onboarding and
inference-optimization, that line opens the plan query understanding shows.

### Only that journey, or the pipeline

The user can limit the work to one journey, explicitly ("only optimize the
attention kernel", "just this kernel", "don't onboard", "don't touch serving")
or implicitly, when the ask is a single task (profiling a slow job, reading a
trace, serving a checkpoint, answering a question):

- Delegate to that journey's specialist alone, with what the user gave: a
  named kernel with its file goes straight to tpu-kernel-development, not
  through onboarding or a profile first. A kernel of a model served on TPU in
  this session, named without its file or code, is profiled first with
  tpu-diagnostics, as the tpu-agent skill's kernel rule says. A new kernel
  described in words goes to tpu-kernel-development as a specification, as
  section 0 of {{reference:tpu-agent/query-understanding.md}} says.
- When it returns, report its result and offer any next step as a question.
  Never start onboarding, profiling, serving or kernel work the user did not
  ask for.

An ask that needs several steps in sequence ("onboard Gemma 4 12B and then
optimize its kernels", "just make my server fast" -- "just" does not limit the
work there) starts with the pipeline's first specialist, which for inference is
tpu-model-onboarding through query understanding's plan.

### Once per ask

Triage runs once per ask. Later delegations and planning for the same ask do
not re-run it; a follow-up that changes the model, the deliverable or the
journey starts a new ask and triages again. If query understanding later finds
a training, reinforcement learning or troubleshooting signal while following a
pointer, end planning and apply section 3's report or section 4's question
directly, without re-running section 1.

## 3. Not here yet: report coming soon

Stop here and make this your final report. Delegate nothing in this turn (do
not start onboarding a checkpoint, launching diagnostics, or researching the
run or failure unprompted).

Include, in order:

- **The journey you read, and that it is coming soon** (not available yet).
  Name both the task and the workload in the user's terms, so a misread is
  visible at once:
  - The task: getting it running on TPU, choosing a setup
    (sharding, mesh, batch size, flags), finding where time goes, fixing a job
    that fails, estimating best-case performance without running, writing or
    optimizing a kernel, or making it as fast as possible end to end.
  - The workload: a **training** job, a **reinforcement learning** job (GRPO,
    PPO, DPO, RLHF and similar), or a **serving** job. For troubleshooting
    whose workload the ask does not say, name troubleshooting and say it is
    coming soon for training, reinforcement learning and serving jobs alike.
  - For example: "fixing a training job that hangs is coming soon", or
    "getting a GRPO reinforcement learning job running on TPU for the first
    time is coming soon".
- **The signal that decided it** (a phrase from the prompt, or what the
  attached file contains), so the user can correct a misread immediately.
- **What the suite does today**: onboarding, serving, benchmarking, profiling
  and optimizing *inference* on Cloud TPU, writing forward-only Pallas
  kernels, finding where time goes in a working training or inference job,
  and answering cited TPU documentation questions.
- **The nearest available work** (when relevant), offered as a question and
  never started: profiling the job if it runs, analysing a profile the user
  already has, serving or benchmarking a checkpoint, writing the forward pass
  of a training kernel, or a cited answer from tpu-knowledge-base. For
  troubleshooting, say plainly that a benchmark or a profile measures a
  working run and will not explain why a job fails or restarts.

Promise only "coming soon": attach no date, release, quarter, version, or
description of what the future path will look like. Do not present a runnable
training or reinforcement learning plan or command line, and do not reference
unshipped agents.

## 4. Unclear: ask

In your first turn, {{built-in:ask_user_question}} one question: which journey
the user means. Ask only that, as one question, never numbered with others: a
path that does not exist or an input you could not read is one line inside
that question's reason ("I couldn't find `/repos/x`, so the repo can't
decide"), not a question of its own. Put no planning question in the same turn, and
no plan or command beside it: Hugging Face repository, model variant, TPU type,
target metric and teardown stay with query understanding once a journey is
chosen.

Say concretely what made the ask unclear: the prompt and the file disagreeing
(quote both), several journeys requested with none first, a model with no
task, optimizer state found beside the weights, or a performance goal with no
workload named, noting that training, reinforcement learning and inference
all have throughput and latency.

Then offer the journeys the ask points between, in the user's terms, each
marked as available today or coming soon. When the ask leaves every workload
open, offer:

- **Inference**: onboard, serve, benchmark, evaluate or profile the model
  (available today).
- **Training**: train or fine-tune the model (coming soon).
- **Reinforcement learning**: post-train the model with rewards or preferences
  (GRPO, PPO, DPO, RLHF; coming soon).
- **Troubleshooting**: find out why a job fails, restarts or loses goodput
  (coming soon).

When several journeys were requested, offer those and ask which to start with.
Record the answer as stated and go on from section 2's step 5 with that
journey. If no ask tool is available or the question comes back unanswered,
follow section 5.

## 5. When nobody can answer

When no question tool exists or a question comes back skipped or empty (for
example, a `--print` run or a non-interactive bridge):

- **A coming-soon journey**: write section 3's report as usual.
- **Unclear**: write section 4's question directly into your final report,
  with the same concrete reason and options, and stop. Delegate nothing, plan
  nothing, add no repository, hardware or deliverable question, and never pick
  a journey on the user's behalf -- not even inference.

Never skip asking based on session appearance (such as an eval, test, CI job,
or automated-looking prompt). Whenever the question tool is available,
{{built-in:ask_user_question}}; use this fallback only when the tool is absent
or returns no answer.
