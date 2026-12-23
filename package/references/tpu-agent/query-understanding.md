---
delegates:
  - tpu-knowledge-base
  - tpu-model-onboarding
references:
  - references/tpu-agent/workload-triage.md
  - references/tpu-agent/hill-climb.md
---

# Query understanding

Follow this before the first delegation of an ask to any specialist but
{{agent:tpu-knowledge-base}}, and only then. Later delegations for the same
ask (measuring serving candidates, relaunching a kept configuration, a
follow-up benchmark) reuse what it settled -- the confirmed plan and its
`accelerator_type`, `job_chips` and `job_hosts` -- without planning again.
Delegations {{reference:tpu-agent/hill-climb.md}} makes follow that
reference, not this one: a hill-climb is planned once, before it starts, and
never asks the user after.

Section 0 applies to every specialist. The rest is the planning two kinds of
ask get on top of it, each producing a **plan** the user confirms:

- an ask to {{agent:tpu-model-onboarding}}, a preflight or compatibility
  check included: sections 1 to 6, and the onboarding request is built from
  the plan;
- an end-to-end optimization ask that goes to
  {{reference:tpu-agent/hill-climb.md}}: section 0's "End-to-end
  optimization" block, then sections 1, 2 (when no existing job is named and
  the model name is loose), 2b and 5, before its first delegation, whichever
  specialist that is.

{{reference:tpu-agent/workload-triage.md}} runs before this one and is
reached first for every ask. This reference is the inference branch of its
decision, so everything below assumes the workload is inference and plans on
that basis.

It exists because the expensive mistakes happen before any TPU work does. A
router that delegates in its first turn passes on its own reading of the ask,
not the user's: "do onboarding" becomes "onboard and benchmark", and a run
nobody asked for costs hours of chip time.

This plans; it does not do the work. Everything a check can settle --
whether the repository exists and is gated, which weight formats it ships,
what the task image carries, whether an operator lowers -- is
tpu-model-onboarding's preflight, and is left to it. What stays here is what only
the user can decide, and what public documentation already answers.

## 0. What the delegate needs

A specialist runs with you blocked on its result, and a question it raises
reaches nobody. So settle its inputs before delegating. Below, per
specialist, are the inputs an ask most often leaves open, where to get each,
and what happens without it. A specialist not listed needs nothing beyond its
request schema.

For each input the ask does not already settle, check the places its bullet
lists, in that order, and use the first that has it. A place is what the user
stated, something you check yourself (a command you run or a file you read),
or an earlier result in this run, copied verbatim. Only when none has it is it
a question for the user, with the default its bullet gives, if any. Never
fill an input with a guess. A value you
come across that the user did not point you to for that input -- a model id
in an environment variable, a config file in the workspace -- is a
suggestion to confirm, not something they stated.

Ask only what changes what runs. A question whose every answer leads to the
same steps is noise, and so is one about a detail the specialist settles
itself, such as shapes, dtypes or tolerances it has defaults for: pass those
on as things to check, not questions.

### tpu-model-onboarding

- `accelerator_type` -- the ask's one `compute inspect` (section 2b). Only
  when it finds no accelerator, ask the user, with no default: a TPU read from
  a profile, VM or cluster name is often wrong.
- `job_chips`, `job_hosts` -- the same `compute inspect`; leave both out when
  it reports no chips.
- `model` -- an exact org/name or checkpoint path, as the user gave it. For a
  loose name, suggest the repository you read it as, linked, and have the user
  confirm it (section 2).
- `mode` -- only from a deliverable the user named: "onboard" is not
  "benchmark", and an unrequested benchmark costs hours of chip time.

### tpu-kernel-development

- `base_kernel_path` or `base_kernel_source` -- a file the user named, or the
  code they pasted (as `base_kernel_source`, with `input_language`); else the
  profiled lever's `source_file`, spelled exactly as the result gave it; else,
  for a new kernel the ask describes in words ("a forward RMSNorm"), that
  description as `base_kernel_source` with `input_language: specification`.
  Ask for the implementation only when the ask is about code the user has but
  did not give ("the kernel in our repo"): the request is refused without
  one.
- `target_op` -- the operation the ask names, in plain words; else read it
  from the file.

### tpu-diagnostics

- `traces`, `workload` or `server` -- one of them: an XProf profile the user
  gave (a logdir or `.xplane.pb`, or the logdir a summary they gave names), an
  inference workload script they named, or a server this session left running.
  A JSON or text summary of a profile is not one. A training job is profiled
  only from a profile it already has: capturing one means running the
  training, which is coming soon. With none, ask for one: there is nothing to
  profile otherwise.
- `prompt` -- what to find out; when the ask is about speed, the metric that
  matters (time to first token, or per-token latency and throughput).

### tpu-sharding

- `traces` or `server` -- this session's profiling result for the server,
  else the running server itself, else a job the user named. With none of
  these, ask whether to use a deployment they already have or to onboard and
  benchmark a baseline first. There is no default: a baseline costs hours of
  chip time.
- `serving_config`, `points` -- the baseline's onboarding result and benchmark
  summary, copied verbatim: optimizing a vLLM server is refused without them.
- `target_points` -- ask which point to optimize, recommending the peak of the
  regime with the lower peak throughput; each regime's peak is the default only
  when nobody can answer.

### tpu-serving-bench

- `model`, the launch recipe -- onboarding's `serving_requests`, else the
  record of a server onboarding or tpu-serving-bench left running. With
  neither, tpu-serving-bench is not the first move: the model is onboarded
  first, from section 5's plan, as the inference-serving journey of
  {{reference:tpu-agent/workload-triage.md}} says.
- `tpu` -- the same `serving_requests` or server record.

### End-to-end optimization

For an ask to make a served model faster, which goes to
{{reference:tpu-agent/hill-climb.md}}. Look before asking: the workspace
(onboarding records, benchmark results) and this session's jobs
(`{{runtime}} compute --package {{package_tag}} job list`) may already say
which deployment it is.

- Which deployment -- a server or finished job this session or the workspace
  already has, else one the user names. With none, ask whether to onboard and
  benchmark a baseline first: there is no default.
- What "faster" means -- total output tokens/s, tokens/s per chip, or
  interactivity (time to first token, per-token latency). They pull a climb in
  different directions: ask, suggesting total output tokens/s.
- Which workload -- the input and output lengths and concurrency to optimize
  at. Default: the baseline's own benchmark cells.
- Budget -- how much wall-clock time or chip time the climb may spend. A climb
  runs for hours: ask, suggesting a default for the user to confirm.

### When an input stays open

If the user chooses to go without an input the request can run without, go on
and tell them once what that costs.

For any other ask -- not onboarding, not an end-to-end optimization -- this
is all the planning there is: when nothing is open, delegate in the same
turn. When something is, put the questions to the user with
{{built-in:ask_user_question}}, each with its default if it has one, and
delegate once they answer. With nobody to answer, an open input with **no
default** means stop and say what is missing; one with a default takes it as
`assumed`, listed in your final report.

## 1. Record the ask

Quote the request verbatim. Then split what it contains into three lists, and
never move an item from one list to another without the user:

- **Stated** -- deliverables, models, hardware and constraints the user wrote.
- **Inferred** -- what you had to read into it, each with the reason.
- **Pointers** -- places the user told you to look ("check your env for
  details"). Follow one as far as section 2b does, to identify the TPU and
  the environment; anything deeper goes into the onboarding request, where
  preflight checks it.

Deliverables are the easiest thing to inflate. Record only the ones the user
asked for. "Onboard" is inference on TPU; it is not a benchmark, a CPU
comparison or a running endpoint, and none of those enter the plan unless the
user named them. When a deliverable is genuinely unclear, it is an open
question for the user, not a default.

Constraints are recorded as the user gave them and carried unchanged into the
onboarding request. The `torch_xla` / `pytorch_xla` prohibition is a package
rule regardless of whether the user states it; when they do, it is also
stated.

Onboarding starts from a Hugging Face model or a saved checkpoint. When the user's starting point is
their own code -- a repository link or a codebase directory -- say that onboarding from
a codebase is not supported yet, and ask whether the model is also published
on the Hub. A local checkpoint directory (containing `config.json` and weights) or a
`gs://` checkpoint folder is a model checkpoint, not a codebase, and routes to
`tpu-model-onboarding`. Do not route a codebase to onboarding as if it were a Hub model.

If reading the request or following a pointer surfaces a training,
reinforcement learning, or troubleshooting signal (such as a missed fine-tune
verb, a training config or reward functions in a referenced directory, or a job
that keeps crash-looping or restarting), stop
planning. Do not record training or failure diagnosis as a deliverable, and do
not re-run triage. Apply the matching outcome from
{{reference:tpu-agent/workload-triage.md}} directly and end the turn with no
plan shown and nothing delegated:

- **Uncontested training, reinforcement learning, or troubleshooting signal**:
  write section 3's coming-soon report for that intent.
- **Training signal that conflicts with a serving request** (for example,
  "serve and benchmark this" pointing to a training config): put section 4's
  clarification question to the user so they can resolve the mismatch.

## 2. Pin the model id

Onboarding needs an exact Hub repository id, `org/name`.

- The user gave one: it is stated. Use it as written.
- The user gave a loose name ("gpt oss 20b", "llama 3 8b"): the id is a user
  question. Suggest the repository you read the name as, linked as
  `https://huggingface.co/org/name`, and say what else it could mean -- base
  or instruct, version, size, quantized. Do not present your reading as
  resolved: it is inference until the user confirms it, and preflight checks
  that the repository exists and can be read.

## 2b. Identify the TPU and the environment

The onboarding request names the TPU it targets, as `accelerator_type`. Read it
from the target, never from a profile, VM or cluster name, with one inspect
per ask, here. It is what the shell is for:

```bash
{{runtime}} compute --package {{package_tag}} inspect --json
```

It reserves nothing: it reads the node pool, VM or host. Take the accelerator
from `accelerator`, else `details.accelerator_type`, else
`details.tpu_accelerator`. `unknown`, `tpu`, `none`, an empty value, or no or
unparseable output (compute not set up) all mean not found, and then which TPU
is a user question with no default. Do not inspect again for this ask: later
delegations reuse the plan's `accelerator_type`, `job_chips` and `job_hosts`.

Record the slice with the accelerator: `job_chips` is `details.job_chips`, else
the top-level `chips`; `job_hosts` is `details.job_hosts`, else 1. Inspect
reports the split the backend will actually run (gke_job fits it to the
nodes), which the profile's params can't: on a multi-host gke_job slice,
`tpu_chips` is one host's chips. Leave both out when inspect reported no
chips. Onboarding does not inspect: it takes the per-chip specs for that
accelerator from the knowledge base and the chips and hosts from these.

When the plan turns on what is installed, read it the same way: `pip show`,
or a version printed with `python3 -I -c` (isolated, so nothing in the
working directory is imported). Running the model, building or
profiling is preflight's and the specialists' work, not this step's.

## 3. Ask what is already known

Before planning, delegate one request to {{agent:tpu-knowledge-base}} with every
fact the plan turns on, as a single multi-part question: the model's
architecture features the runtime may not cover (mixture-of-experts routing, a
non-standard quantization format, custom kernels), whether `torch_tpu`
supports them on the accelerator section 2b found. For the gpt-oss-20b
prompt that is MoE routing and MXFP4 support on that accelerator in one
request, not two.

```json
{"query": "<the facts, as numbered questions naming their key terms>"}
```

Use the answers to state constraints instead of asking about them: "MXFP4
isn't supported, so this runs as a bf16 upcast" is a line in the plan, with
`tpu-knowledge-base`'s citation, not a question. A fact `tpu-knowledge-base` answers only
provisionally, or not at all, stays `unknown`; it becomes a check for
preflight, not a guess and not a user question.

## 4. Sort the open questions by owner

Every `unknown`, and every inferred item that changes what runs, becomes an
open question with exactly one owner:

- **The user** -- anything a measurement cannot decide because it is a
  choice: scope and deliverables, which model when the name was loose,
  trade-offs such as dequantizing a quantized checkpoint to bf16, and the
  context length or batch that matters.
- **Preflight** -- anything a check can settle: gated access, weight formats,
  whether a quantization format loads or an operator lowers on `torch_tpu`,
  what the task image carries, `trust_remote_code` behaviour, capacity,
  parallelism (tensor and data parallel size) unless the user stated it. These
  go into the onboarding request as things to check, and are not put to the
  user.

Give every user question a suggested default and the reason for it. Ask only
what changes the plan: a question whose every answer leads to the same steps
is noise. Five questions is a lot; one or two is typical; none is fine.

These are the user's to answer when the request and the facts above leave
them open. Each is listed with the default to suggest, so a question is raised
only when that default would be wrong or matter:

| Question | Raise it when | Suggested default |
| :--- | :--- | :--- |
| Which model | the user gave a loose name rather than `org/name` | your reading of the name, linked |
| Base or instruct | both exist for the family and size | the instruct variant, for inference |
| Quantized weights or bf16 | the checkpoint is quantized and `tpu-knowledge-base` did not settle support | load as shipped; dequantize only if that fails |
| Context length and batch that matter | the model's maximum context changes the memory fit or the user will measure | a short context (2048) and batch 1 |
| Verify and tear down, or keep serving | the user said serve, deploy or endpoint, or it is unclear | verify, then tear down |
| Engine | the user specifically requested native PyTorch or custom_fastapi | vLLM (with automatic fallback to custom_fastapi for non-LLMs/unsupported models) |
| Tensor parallel size | a cited recipe or model card names a TP and the user stated none | let preflight's engine compatibility check choose it |

Parallelism is preflight's to choose unless the user chooses it: only the
engine compatibility check knows the head count, the HBM per device and the
target traffic it turns on. A TP from a vendor recipe or a model card is a
known fact, not a constraint, and it may have been sized for other hardware.
It becomes stated only when the user writes a TP or picks the recipe's in
answer to this question; "go" leaves the choice to preflight. A TP the user
wrote in the request is already stated: do not raise this question for it,
so that "go" cannot replace it with the default.

## 5. Show the plan and ask

Show the user the plan, and put the questions to them with
{{built-in:ask_user_question}} in the same turn. The plan:

- The ask in one sentence, in the user's terms.
- What is already known, with `tpu-knowledge-base`'s citations, leading with anything
  that blocks or constrains the run, and the TPU the probe found.
- The steps in order, each naming the specialist that owns it by its agent
  name and what it returns, starting with "1. `tpu-model-onboarding`:
  preflight" and what it will check. Write the name even when the rest of the
  plan is in plain words: "a preflight check" alone does not say who runs it.
  A blocker found so far (a cluster that refuses jobs, a TPU other than the
  one named, an engine `hill-climb.md` does not support) is listed above the
  steps; it never replaces the plan. The one exception is a model the runtime
  cannot run at all, which ends the ask with no plan, as the end of this
  section says. When the ask's deliverable is a tpu-serving-bench serve, bench
  or eval, an engine or eval it does not take is not such a blocker: the ask
  ends before any plan, with what it does take, as the tpu-agent skill says.
  Onboarding and end-to-end optimization keep the blocker rule above.
- The parallelism: the TP the user stated, or else "chosen by preflight's
  engine compatibility check". Never a TP or TP x DP of your own, or one
  taken from a recipe the user has not picked: the check has not run, and a
  layout the user confirms here is one onboarding may not use. A recipe's
  TP is listed with the known facts, cited, as not applied unless the user
  picks it.
- For a hill-climb: the TPU slot count, the user's number, else what the compute profile declares
  (a pool-mode profile's `slots` param); the target points (`<isl>:<osl>:<concurrency>`, default
  each regime's peak in the entry baseline) and any TTFT or ITL limit the user states, both for
  the hill-climb's serving lane.
- The user questions, numbered, each with its default, and a line saying that
  replying "go" accepts every default.

Ask even when there are no questions: the user confirms the plan before
anything runs, and a plan with no questions asks only for that. Do not
delegate to tpu-model-onboarding in the same turn as the plan.

A reply records each answer as stated, with "go" meaning the defaults were
accepted. An answer that changes the ask itself -- a different model, a new
deliverable -- starts again from section 1, and the user sees the revised
plan.

The one exception to asking is a user who explicitly said to proceed without
checking in. Record that as stated, take every default as `assumed`, list the
assumptions in the plan, and go on to section 6 in the same turn.

A session nobody can answer -- you have no tool to ask the user with, or the
question comes back skipped or unanswered -- cannot confirm the plan, and
ending the turn ends the run. What happens then depends on section 4:

- **No user question is open** (the model id is exact and every deliverable
  was stated): treat it as the exception above. Take every default as
  `assumed`, list the assumptions in the plan, say that nobody was available
  to confirm it, and go on to section 6 in the same turn.
- **A user question is open** (a loose model name, an unclear deliverable, a
  codebase instead of a Hub model, a TPU the probe could not find): show the plan with its questions and stop.
  A guessed answer to a choice only the user can make is the expensive mistake
  this reference exists to prevent.

If `tpu-knowledge-base`'s answers show the ask cannot run here -- the runtime does not
support the model at all -- say so with the citation and stop. Do not plan
around it, and do not ask questions whose answers cannot change it.

## 6. Build the onboarding request

Delegate to {{agent:tpu-model-onboarding}} from the confirmed plan, not from a fresh
reading of the request:

- `prompt`: the user's request verbatim, followed by the answers, the stated
  constraints, the known facts with their citations, the pointers, and the
  checks left to preflight. Add nothing listed as inferred unless the user
  confirmed it. A TP the user stated goes in the stated constraints as "the
  user stated tensor parallel size <N>", so preflight passes it as `--tp`; a
  recipe's TP the user did not pick stays with the known facts.
- `model.model_id`: the confirmed repository id.
- `accelerator_type`: the TPU from section 2b, or the user's answer when the
  probe found none. The request is rejected without it.
- `job_chips` and `job_hosts`: the slice from section 2b, when inspect
  reported one.
- `mode`: set only when the user named a deliverable; otherwise omit it, and
  onboarding applies its own default.
- `run_id`: the session `run_id`.

## Rules

- One plan per request. A follow-up that changes the ask revises the plan,
  and the user sees the change.
- Never widen scope silently: no extra deliverables, models, hardware or
  runs beyond the stated list.
- Never write `unknown` as a value you expect; never write an expected value
  as known.
- Never import, install or plan around `torch_xla` / `pytorch_xla`.
