# Using TPU agent suite

Once the package is [installed](install.md) (no manual virtualenv activation is
required for native plugins; for `installer.py install` workspace installs, keep
your [virtual environment](install.md#1-host-prerequisites) activated), inside
the session you talk to one agent: **`tpu-agent`**. It is activated by its
description, so any natural-language request in the TPU domain reaches it
without an explicit invocation. It reads the request and hands it to the
specialist that owns the workflow; the specialist delegates further as needed.
You never address a specialist directly.

---

## Prompting Guide

The TPU agent suite package lets you make requests to onboard, optimize or perform related tasks on an AI model to run on TPUs via simple natural language commands. For most tasks, there is no specific format you need to follow or skill names to memorize.
That being said, it is important to provide the right information in the prompt to ensure the agent understands your request. The more context and details you provide, the better the agent will be able to assist you.

The following list can be used to help you build your prompt:
- Task description (required): Tell the model what you want to do. Multiple tasks can be chained together (e.g. onboard, optimize, and serve). Example tasks include:
  - Onboarding/Porting to TPUs
  - Optimizing/Accelerating on TPUs
  - Setting up the model for inference serving on TPUs
  - Benchmarking on TPUs
  - Checking that compute is set up correctly
  - Querying information about the model or environment
- Environment configuration: users are responsible for configuring the environment that their model needs on the compute backend (where the TPUs are provisioned). If your compute profile names a container image, it is used automatically. Otherwise, a good starting point is the python dependencies in the distribution's `requirements-tpu.txt`. You could also choose to build a custom docker container, as exemplified in [`eval`](https://github.com/google-pytorch/tpu-agent-suite/tree/main/eval).
- Resource limits: You can specify soft limits in your prompt, or enforce hard token, USD, TPU job, iteration, wall-clock, and scope caps via [Budgets and Scope Guardrails](#budgets-and-scope-guardrails).
- Output: You can specify the format in which you want the output to be delivered (e.g. markdown, json, etc.). By default, the output is placed in the artifacts directory of the current run, under `~/.tpu-agent-suite/runs/<run_id>/artifacts/`. However, you can manually specify wherever you like.

### Example Prompts

#### Detailed Prompts

We recommend prompts that are as detailed as possible to ensure that the agent performs the task in the way that you want. A good strategy for detailed prompts is to write the prompt in a text or markdown file and reference it in the model's chat box when starting the task. Some detailed prompts that have been shown to work well can be found in [`eval/suites`](https://github.com/google-pytorch/tpu-agent-suite/tree/main/eval/suites), for example:

- Onboarding: [`eval/suites/nightly-onboard-optimize/assets/prompts/onboarding_template.md`](https://github.com/google-pytorch/tpu-agent-suite/blob/main/eval/suites/nightly-onboard-optimize/assets/prompts/onboarding_template.md)
- Kernel Optimization: [`eval/suites/nightly-functional/assets/prompts/jaxbench_accelerate_kernel.md`](https://github.com/google-pytorch/tpu-agent-suite/blob/main/eval/suites/nightly-functional/assets/prompts/jaxbench_accelerate_kernel.md)
- Onboarding + Benchmarking: [`eval/suites/nightly-functional/assets/prompts/torch-tpu-benchmark.md`](https://github.com/google-pytorch/tpu-agent-suite/blob/main/eval/suites/nightly-functional/assets/prompts/torch-tpu-benchmark.md)
- Onboarding + Hill-Climbing: [`eval/suites/nightly-onboard-optimize/assets/prompts/onboard_hillclimb_template.md`](https://github.com/google-pytorch/tpu-agent-suite/blob/main/eval/suites/nightly-onboard-optimize/assets/prompts/onboard_hillclimb_template.md)

Note that prompts under `eval/suites` are written for automated evaluation runs — when adapting them for your own use, replace any `{{...}}` placeholders and trim or adjust eval-specific requirements (such as environment/harness settings, output formats, time budgets, and cleanup/teardown rules) to fit your setup.

#### Simple Prompts

While we recommend more descriptive prompts, using a simpler style of prompt can also work. The agent may stop more frequently to ask you for clarification or may make what it deems to be reasonable assumptions for aspects of the task that are not defined in the prompt.

**Onboard and serve**
> Onboard Qwen3-32B (https://huggingface.co/Qwen/Qwen3-32B) to run as an inference server on Cloud TPU on vLLM using 2x2x1 v7x TPUs.

**Onboard and optimize, but do not serve**
> I'd like to onboard google/gemma-4-31B-it to run on TPUs, specifically the v6e. Can you do that for me? You can find it on HuggingFace at https://huggingface.co/google/gemma-4-31B-it. After you do that, can you optimize it to be as efficient as possible on that hardware? Use vLLM and this docker image: <link to docker image>.

**Query for information**
> How much HBM does one 4-chip TPU7x VM have in total, in GiB? Save the JSON reply, exactly as printed, to ~/answer.json.

**Request a specific type of optimization**
> The attention layer in my model at `<path/to/model>` is the hot spot during inference and it is slower than I think it should be. Make serving it faster on the TPU, and show me the measurements that justify what you changed.

You can find more example prompts in the [`eval/suites/`](https://github.com/google-pytorch/tpu-agent-suite/tree/main/eval/suites) directory.

### Prompting Tips
- If the agent requires authorization on HuggingFace, make sure your environment exports `HF_TOKEN` before launching the prompt.
- If the agent needs additional information, it will ask for it. Watch for clarification questions for a few minutes after it starts.

## What each request routes to

`tpu-agent` triages workload intent first. Today, the suite runs **inference**
workloads (plus forward-only Pallas kernels, analysis of any provided XProf
trace including training profiles, and cited TPU documentation questions).
Requests to run **training** or **reinforcement learning** workloads (GRPO,
PPO, DPO, RLHF), or to **troubleshoot** a failing workload (crashes, hangs,
preemptions, lost goodput), stop in the first turn with a coming-soon notice
that names the journey rather than being planned as inference. Prompts that omit
the workload, name only a model or checkpoint, ask for several workloads at
once, or whose prompt and input files disagree ask you to clarify which workload
you meant before planning.

| You want to... | Routed to | Example |
| :--- | :--- | :--- |
| Run a HuggingFace PyTorch model for inference on TPU, benchmark it, or serve it, when it is not onboarded yet (an onboarded model goes straight to `tpu-serving-bench`, next row) | `tpu-model-onboarding`, then `tpu-serving-bench` for vLLM serving and benchmarking | *"Onboard Qwen/Qwen3.8-27B to run as a vLLM inference server on Cloud TPU using the torch_tpu backend. Send it a test completion request, then benchmark it and report TTFT, ITL and throughput in a table."* |
| Serve, benchmark, accuracy-gate, or stop vLLM servers; accuracy checks (MMLU-Pro), multi-arm patched requests, and any arm that specifies a container image, a `vllm_torchtpu` git ref or a hill-climb candidate need a container-job backend such as `gke_job` | `tpu-serving-bench` | *"Benchmark this patched vLLM image against the baseline image on Qwen/Qwen3-32B across concurrency levels and check the MMLU-Pro accuracy gate."* |
| Optimize a forward-only custom Pallas TPU kernel | `tpu-kernel-development` | *"Optimize this custom Pallas flash-attention kernel for TPU v6e and run a self-refinement benchmark loop."* |
| Analyze an existing XProf profile (inference or training), or capture one on a served model | `tpu-diagnostics` | *"Analyze the XProf profile at /path/to/profile and identify memory bottlenecks and TPU compute utilization."* |
| Get a cited fact about TPU hardware, runtimes, or frameworks | `tpu-knowledge-base` | *"How much HBM does a TPU v6e chip have? Cite the source."* |
| Train/fine-tune a model, run reinforcement learning, or troubleshoot a failing workload | Handled by `tpu-agent` (coming soon) | Names the journey (for example, troubleshooting a training job), reports that it is coming soon, and offers nearby inference, profile-reading, or documentation help without starting a run. |

---

## Where things run

Workloads run on the compute backend of the run's compute profile (`local`,
`gce_tpu_vm`, `gke_pod`, or `gke_job`), kept in
`~/.tpu-agent-suite/environment.json` (or `.tpu-agent-suite/environment.json`
for deprecated workspace installs). Don't edit that file by
hand: the agent sets profiles up with you through `compute setup`, and
`config show` / `config use` list and switch them. Each session starts by
checking whether the profile is set up and verified. If it is not, the agent
offers to set it up before any TPU work: it asks its questions in one round,
with suggested answers, then saves and verifies the profile, asking before
a smoke-test Job that takes minutes (you can say skip). A verified profile
is checked again at session start, and the next
compute command checks it after the file changes; run `compute preflight` to
check it yourself.

Host-side work (HuggingFace search, Vertex AI calls, XProf analysis) runs on the
machine your harness is on, using `python3` from the environment your harness
was started in (unless `xprof_interpreter` says otherwise for XProf).

---

## Model weights

Weights are downloaded on the compute target, where the model runs, not on
your machine.

**What you'll see.** Before the engine starts, the job downloads only the
files the model loads: the weight shards the model's index lists, plus its
config and tokenizer files. Extra copies that some repos ship for other
runtimes, such as `original/` and `metal/` or a `consolidated.safetensors`,
are skipped. The job's log shows `WEIGHTS PROGRESS` lines with the amount
done, the rate and an estimate of time left, then `WEIGHTS READY`. A slow
first start is usually two waits in a row: the download, then the compile.

**Where they're kept between runs.** Files already in the Hugging Face cache
are not downloaded again. Whether the cache survives depends on the backend:

| Backend | Cache | Kept between runs? |
| :--- | :--- | :--- |
| `local`, `gce_tpu_vm` | `~/.cache/huggingface/hub` on that machine, for the user the job runs as | Yes. Nothing to set up. |
| `gke_pod` | The pod's own filesystem | While that pod lives; lost when it restarts. |
| `gke_job` | Empty in every Job | Only with a shared cache claim (`hf_cache_pvc`). |

**What you need to do.**

- **Leave room on the disk.** Large models take tens of GB each, and nothing
  deletes them for you. When a disk fills, jobs fail with
  `No space left on device`. Delete the `models--<org>--<name>` folders you no
  longer need from the cache directory above.
- **On `gke_job`, set up a shared cache.** Without one, every Job downloads
  the full model again. Ask a cluster admin for a ReadWriteMany
  PersistentVolumeClaim in the Job's namespace, then run
  `config set hf_cache_pvc=<claim name>`. Setup and what the checks report
  are in
  [Shared model cache on `gke_job`](install.md#shared-model-cache-on-gke_job-hf_cache_pvc).
- **If the weights are already on the target,** for example on a local disk or
  a mounted bucket, give the agent that path instead of the HuggingFace model
  id. Nothing is downloaded, and the agent should not copy weights that are
  already there.

---

## Where outputs land

Each harness session allocates a run under `~/.tpu-agent-suite/runs/<run_id>/` (a
`SessionStart` hook does this). Durable outputs (generated benchmark scripts,
profiles, reports, kernel variants) are written to
`~/.tpu-agent-suite/runs/<run_id>/artifacts/`, and agents pass around paths
pointing into that directory rather than copying payloads. Ask the agent for
the run id, or take the newest directory under `~/.tpu-agent-suite/runs/`, to find
the artifacts afterwards.

Agents that run experiments (those that declare the `journal` service) and
skills with a shell also keep the run's journal, beside `artifacts/`:
`journal.jsonl` records each hypothesis, experiment, result and decision with
the evidence behind it, and `experiment.md` beside it is a readable view (a
table of hypotheses with their status, then a timeline). Read `experiment.md`
to see what a session tried and what it found.

Compute jobs started by a run (including active hill-climbing serving sweeps)
are tracked, and any still active when the session ends are cancelled by the
package's `SessionEnd` hook -- or, for a session that was killed rather than
ended, about two minutes later, or when the next session starts at the latest.
Serving jobs submitted with `--serve` are exempt, so a service outlives the
session that started it -- it keeps its accelerators until you stop it with
`compute job cancel`, or clear the whole run with
`compute job reap --include-serving` (cluster-level admission bounds like Kueue
`declared_duration_minutes` still apply on top). To cancel or inspect a job
manually, use the compute CLI documented in
[`framework/compute/README.md`](https://github.com/google-pytorch/tpu-agent-suite/blob/main/framework/compute/README.md#command-reference).

### Hill-climbing campaigns

Iterative optimization campaigns (`tpu-agent` hill-climbing) store their
campaign database, detached bare Git lineage repository, sealed evaluation
scripts, and write-once job outputs under `~/.tpu-agent-suite/campaigns/`
(protected from direct agent edits). Editable candidate checkouts live under
`<workspace>/worktrees/wt-<N>/`, and final summaries (`FINAL.md`, exported
patches) land in `~/.tpu-agent-suite/runs/<run_id>/artifacts/`.

You can inspect or control the active campaign from a terminal with
`runtime.py hc` (run from the campaign workspace so it finds the active run ID,
or pass `--run-id <run_id>`):

```bash
# Substitute your installed package name if using e.g. tpu-agent-suite-experimental@<version>.
RUNTIME=(python3 "$HOME/.tpu-agent-suite/packages/tpu-agent-suite@<version>/framework/runtime.py")
"${RUNTIME[@]}" hc status
"${RUNTIME[@]}" hc candidate search
"${RUNTIME[@]}" hc decision search
"${RUNTIME[@]}" hc job logs <job_id>
"${RUNTIME[@]}" hc job artifacts <job_id>
"${RUNTIME[@]}" hc campaign unblock          # resume a Blocked campaign
"${RUNTIME[@]}" hc campaign close [--abort]  # cancel in-flight jobs and close
```

Running `"${RUNTIME[@]}" purge-data` removes stored runs, sessions, and
`~/.tpu-agent-suite/campaigns/` after confirmation. See
[`framework/hc/README.md`](https://github.com/google-pytorch/tpu-agent-suite/blob/main/framework/hc/README.md)
for the complete CLI reference.

---

## Saving a session's trajectory

When something goes wrong -- a compilation error, a bad optimization, a wrong
answer -- you can archive the whole session for later diagnosis:

```
/tpu-agent-export-trajectory "run failed with a compilation error"
```

The note is optional; `/tpu-agent-export-trajectory` on its own works too.

### What is collected

Everything from the point `tpu-agent` was first activated in the session
onwards: its own transcript, every subagent transcript beneath it at any depth,
and any artifact under 10 MB. Work you did earlier in the same session, before
`tpu-agent` was invoked, is **not** included.

Alongside it goes a manifest recording your note, the harness and its
version, the models used, your host OS, and your `environment.json`.

### Where it goes

To the destination **you** chose (`trajectory.params.sink`):

- **Google Cloud Storage (`gcs`, default)**: Uploaded to the bucket you control (`trajectory.params.bucket`), under:

  ```
  gs://<your-bucket>/tpu-agent-trajectories/<user-id>/<hostname>/<timestamp>-<session-id-prefix>/
      manifest.json     # readable without downloading the bundle
      bundle.tar.gz     # transcripts and artifacts
  ```

  `<session-id-prefix>` is the first eight characters of the session id; the
  full id is in `manifest.json`. Nothing is sent to Google: the bundle goes only
  to the bucket you control.
- **Harbor Hub (`harbor`)**: Uploaded as a browsable ATIF trajectory job (shared
  with `trajectory_share_org` if configured, or kept private when blank). Requires
  the optional `harbor` CLI and package in your host environment
  (`pip install harbor==0.23.0` and `harbor auth login`).

Sharing is off until you turn it on: the first time you export, the agent asks
whether and where to share, and saves your answer. If you decline, nothing is
exported, and it doesn't ask again unless you ask it to share. See
[install.md](install.md#3-environment-configuration) for the settings.

### Two things it will ask you about

- **If it cannot tell where `tpu-agent`'s work began** it refuses rather
  than saving, because the export would cover your entire session. It will
  say so and ask; only then is the whole session saved, and the manifest
  records that you consented.
- **On some harnesses trajectory export is not supported yet.** The command
  says so and saves nothing.

The bundle is not redacted. It contains your transcripts and artifacts
verbatim, so only enable sharing to a bucket or Harbor organization you trust.

---

## Budgets and Scope Guardrails

You can set hard caps on token/USD spend, TPU job launches, optimization
rounds, wall-clock time, and which files or layers agents are allowed to touch.
Limits are locked in with a checksum under
`~/.tpu-agent-suite/campaigns/runs/<run_id>/guardrails.json` when a session
starts, so the agent can't raise its own budget mid-run. User-level defaults
stay dormant on unrelated sessions until you actually invoke a TPU skill or
compute command.

### Quick one-off limits (environment variables)

Prefix your harness command with any `TPU_AGENT_SUITE_*` override (these win
over `environment.json` for that session):

```bash
TPU_AGENT_SUITE_MAX_COST_USD=5.0 \
TPU_AGENT_SUITE_MAX_TPU_JOBS=4 \
TPU_AGENT_SUITE_MAX_WALL_CLOCK_SECONDS=1800 \
TPU_AGENT_SUITE_OPTIMIZATION_SCOPE=config_only \
claude   # or: codex / antigravity
```

### Persistent defaults (`environment.json`)

Save defaults via `runtime.py config set` (`--user-confirmed` keeps agents
from editing guardrails on their own):

```bash
python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@<version>/framework/runtime.py \
    config --package tpu-agent-suite@<version> set --user-confirmed \
    guardrails_max_tokens=500000 \
    guardrails_max_cost_usd=10.0 \
    guardrails_max_tpu_jobs=8 \
    guardrails_max_iterations=4 \
    guardrails_max_wall_clock_seconds=3600 \
    guardrails_optimization_scope=config_only \
    guardrails_denied_paths="benchmarks/**,eval/**"
```

### Settings

| `config set` key | Environment variable | What it does |
| :--- | :--- | :--- |
| `guardrails_max_tokens` | `TPU_AGENT_SUITE_MAX_TOKENS` | Caps total input + cache + output tokens across the main session and subagents |
| `guardrails_max_cost_usd` | `TPU_AGENT_SUITE_MAX_COST_USD` | Caps estimated USD spend (override per-1M rates with `TPU_AGENT_SUITE_MODEL_PRICING_JSON`) |
| `guardrails_max_tpu_jobs` | `TPU_AGENT_SUITE_MAX_TPU_JOBS` | Caps `compute run` / `compute submit` TPU launches in the run |
| `guardrails_max_iterations` | `TPU_AGENT_SUITE_MAX_ITERATIONS` | Caps optimization-arm subagent delegations in the run |
| `guardrails_max_wall_clock_seconds` | `TPU_AGENT_SUITE_MAX_WALL_CLOCK_SECONDS` | Caps wall-clock time from activation; clamps `compute wait` and reaps active TPU jobs when time runs out |
| `guardrails_optimization_scope` | `TPU_AGENT_SUITE_OPTIMIZATION_SCOPE` | `config_only`, `kernels_only`, `model_and_config`, or `full` (default) |
| `guardrails_allowed_paths` | `TPU_AGENT_SUITE_ALLOWED_PATHS` | Comma-separated workspace-relative allow globs (e.g. `"configs/**,src/**"`) |
| `guardrails_denied_paths` | `TPU_AGENT_SUITE_DENIED_PATHS` | Comma-separated workspace-relative deny globs (e.g. `"benchmarks/**,eval/**"`) |

### Checking usage and what happens on a halt

Check live usage and halt status at any time:

```bash
python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@<version>/framework/runtime.py \
    guardrails status --json
```

Once a cap hits, new edits, delegations, and TPU launches are blocked with
`BUDGET_EXCEEDED` (or `SCOPE_VIOLATION` for out-of-scope changes). Read-only
tools, `guardrails status`, and writing a final summary into the run's
artifacts directory still work.

---

## Sources

Agents do not answer public TPU facts (hardware specs, supported versions,
defaults) from memory. They ask the `tpu-knowledge-base` agent, which reads the
public page, quotes it and returns the URL to cite; a fact no page states is
reported as not stated. The first answer for a source is generated and cached
under `~/.tpu-agent-suite/tpu-knowledge-base/cache/`, so later asks are fast.

The onboarding playbooks and the Pallas kernel pages are shipped pages,
installed read-only under
`~/.tpu-agent-suite/packages/tpu-agent-suite@<version>/data/tpu-knowledge-base/pages/`.

The curated knowledge base (hardware specs, parallelism concepts, onboarding
playbooks) is kept in the repository under
[`package/data/knowledgebase/`](https://github.com/google-pytorch/tpu-agent-suite/tree/main/package/data/knowledgebase)
and is not installed. To add a source, see
[developing.md](https://github.com/google-pytorch/tpu-agent-suite/blob/main/docs/developing.md#5-contributing-a-tpu-knowledge-base-source).
