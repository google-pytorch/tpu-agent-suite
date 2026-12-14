---
name: tpu-train-hillclimb
description: Direct entrypoint for iterative TPU training hill-climbing optimization. Checks the compute environment, gathers training campaign parameters, establishes a verified baseline when none exists, and executes the end-to-end training hill-climb loop without routing through tpu-agent.
delegates:
- tpu-diagnostics
- tpu-knowledge-base
- tpu-sharding
references:
- references/tpu-agent/tpu-train-hillclimb.md
- references/tpu-train-roofline/agent.md
- references/tpu-train-roofline/workflow-and-conventions.md
scripts:
- scripts/tpu-train-roofline/SOURCES.md
- scripts/tpu-train-roofline/__init__.py
- scripts/tpu-train-roofline/api.py
- scripts/tpu-train-roofline/call_spec.py
- scripts/tpu-train-roofline/cli.py
- scripts/tpu-train-roofline/components/__init__.py
- scripts/tpu-train-roofline/components/attention/__init__.py
- scripts/tpu-train-roofline/components/attention/dsa_indexer.py
- scripts/tpu-train-roofline/components/attention/gdn.py
- scripts/tpu-train-roofline/components/attention/gqa.py
- scripts/tpu-train-roofline/components/attention/mla.py
- scripts/tpu-train-roofline/components/attention/swa.py
- scripts/tpu-train-roofline/components/embedding/__init__.py
- scripts/tpu-train-roofline/components/embedding/token_embedding.py
- scripts/tpu-train-roofline/components/ffn/__init__.py
- scripts/tpu-train-roofline/components/ffn/dense_ffn.py
- scripts/tpu-train-roofline/components/ffn/moe.py
- scripts/tpu-train-roofline/components/head/__init__.py
- scripts/tpu-train-roofline/components/head/lm_head.py
- scripts/tpu-train-roofline/components/norm/__init__.py
- scripts/tpu-train-roofline/components/norm/rmsnorm.py
- scripts/tpu-train-roofline/components/primitives/__init__.py
- scripts/tpu-train-roofline/components/primitives/collective_op.py
- scripts/tpu-train-roofline/components/primitives/custom_kernel.py
- scripts/tpu-train-roofline/components/primitives/hbm_dma.py
- scripts/tpu-train-roofline/components/primitives/matmul.py
- scripts/tpu-train-roofline/components/primitives/vpu_elementwise.py
- scripts/tpu-train-roofline/core/__init__.py
- scripts/tpu-train-roofline/core/aggregator.py
- scripts/tpu-train-roofline/core/collective.py
- scripts/tpu-train-roofline/core/conventions.py
- scripts/tpu-train-roofline/core/efficiency.py
- scripts/tpu-train-roofline/core/evaluator.py
- scripts/tpu-train-roofline/core/fusion.py
- scripts/tpu-train-roofline/core/megakernel.py
- scripts/tpu-train-roofline/core/registry.py
- scripts/tpu-train-roofline/core/resolver.py
- scripts/tpu-train-roofline/core/types.py
- scripts/tpu-train-roofline/formatter.py
- scripts/tpu-train-roofline/hardware/tpu_v5e.json
- scripts/tpu-train-roofline/hardware/tpu_v5p.json
- scripts/tpu-train-roofline/hardware/tpu_v6e.json
- scripts/tpu-train-roofline/hardware/tpu_v7x.json
- scripts/tpu-train-roofline/ir_validation.py
- scripts/tpu-train-roofline/op_table.py
- scripts/tpu-train-roofline/parallelism_sweep.py
- scripts/tpu-train-roofline/presets.py
- scripts/tpu-train-roofline/schemas/roofline-call-spec.json
- scripts/tpu-train-roofline/schemas/roofline-output.json
- scripts/tpu-train-roofline/serving_scheduler.py
- scripts/tpu-train-roofline/translator.py
# `shell` is for compute probes/setup (`inspect`, `preflight`, `config set`,
# `setup verify`), deterministic roofline CLI runs,
# and campaign-state, artifact/reap, or CPU-only helper commands directed by
# `tpu-train-hillclimb.md`. XProf CLI reads go to `tpu-diagnostics`, training
# sharding/mesh analysis and proposals to `tpu-sharding`, and cited TPU doc
# lookups to `tpu-knowledge-base`. `search` and `edit` are retained for
# inspecting and updating training configs or scripts as directed by
# `tpu-train-hillclimb.md`.
tools:
- read
- write
- edit
- search
- shell
- ask
host_dependencies:
- tpu-info
- jsonschema
---

# tpu-train-hillclimb

Direct top-level entrypoint for iterative TPU training hill-climbing optimization. Use this skill instead of `tpu-agent` to gather training campaign parameters, validate the compute environment, establish a verified baseline when none exists, and drive {{reference:tpu-agent/tpu-train-hillclimb.md}} end to end.

Any additional training hill-climb specialists are inherited from {{reference:tpu-agent/tpu-train-hillclimb.md}}. Pass the session `run_id` (from the `TPU agent suite run namespace:` line in your context) verbatim on every delegation.

## 1. Gather parameters and choose the entry state

Quote the request verbatim, separating **stated** constraints/deliverables, **inferred** details (with reasons), and **pointers** (files, directories, configs, job IDs). Extract these parameters:

| Parameter | Notes |
| :--- | :--- |
| Workload & framework | Model, training framework (e.g. MaxText, TorchTitan, JAX/PyTorch script), default config or recipe, and any existing finished baseline run/job ID (`source_job`) or baseline profile path. Never guess a missing framework or config. |
| Hardware & environment | Slice topology/chip count, TPU slot count (user-stated, else the compute profile's `slots` param), and—on container-based backends whose profile defines an `image` setting (such as `gke_job`)—the required pinned container `image` digest (`@sha256:...`, never `:latest` or a mutable tag). |
| Tunable scope & invariants | Explicitly allowed tunable knobs (device mesh/sharding, activation rematerialization and offload, framework/kernel hyperparameters, XLA/libtpu flags) vs. fixed settings and cluster-hygiene rules that must not be violated. |
| Metric, parity gate & deliverables | Primary training metric (steady-state step time, tokens/s, or MFU), numerical parity gate (per-step training loss and gradient-norm tolerances against the baseline — performance knobs must not alter training math), and required deliverable paths (for example a best-config file and final report). |
| Optional controls | Explicit stopping/budget bounds (target speedup, max rounds/iterations, launch budget, or wall-clock timer), **single-iteration debug mode** (run only the baseline plus one proposal and stop — useful when debugging evaluations), and whether the user asked to proceed without checking in. |

Determine the entry state:

- **a. Resume / status**: Existing campaign state is already present (as defined and checked by `tpu-train-hillclimb.md`) → skip steps 2 and 3 and go straight to **4. Run the hill-climb** (`Resume`), or report status from that recorded state and stop if a status summary alone was asked for.
- **b. Verified baseline already provided**: A finished baseline run/job ID or baseline metrics and profile are already supplied → run step 2, skip step 3, and go to **4. Run the hill-climb** (`Start`).
- **c. No verified baseline yet**: Run step 2, establish a verified baseline in step 3, then enter **4. Run the hill-climb** (`Start`).

## 2. Check the compute environment and confirm the plan

Run the read-only checks (steps 2a–2b) **before** launching training runs so misconfigurations fail fast without wasting chip time (when the prompt or workspace explicitly supplies its own training or benchmark runner, use that runner's documented commands, slice specification, image handling, and trace-retrieval/verification steps in place of steps 2a–2c and `{{runtime}} compute` job launches):

- **a. Probe the TPU once** (do not run `inspect` again for the same ask, and never guess TPU specs from a profile, VM, or cluster name):

  ```bash
  {{runtime}} compute --package {{package_tag}} inspect --json
  ```

  Read `accelerator_type` from `accelerator`, else `details.accelerator_type`, else `details.tpu_accelerator`. Report `unknown`, `tpu`, `none`, empty, or unparseable output to the user rather than considering it a success. Record `job_chips` (`details.job_chips`, else top-level `chips`) and `job_hosts` (`details.job_hosts`, else `1`); omit both when `inspect` reports no chips.

- **b. Check the compute backend and health**:

  ```bash
  {{runtime}} compute --package {{package_tag}} preflight --json
  ```

  Confirm `status` is `ok` or `warn` (not `fail`) and that `backend` is supported by `tpu-train-hillclimb.md`. If preflight fails or reports an unsupported backend, stop and report the exact status, backend, and setup fix needed rather than launching into a blocked climb.

- **c. Verify the pinned container image digest** (for container-based backends whose profile defines an `image` setting, such as `gke_job`; skip on backends without an `image` profile field, such as `local`, `gce_tpu_vm`, or `gke_pod`): `tpu-train-hillclimb.md` requires the compute profile's container image pinned by `@sha256:...` digest (never `:latest` or a mutable tag). If the profile lacks a pinned digest and one was explicitly given in this session, save it to the profile's image setting and re-verify using separate direct commands (no `&&`, pipes, or `$`):

  ```bash
  {{runtime}} config --package {{package_tag}} set image=<digest>
  ```

  ```bash
  {{runtime}} compute --package {{package_tag}} setup verify
  ```

  Tell the user which digest was saved; never guess a digest. If no pinned digest is configured or provided on a backend that requires one, ask the user for it before launching TPU work.

- **d. Confirm the plan once**: Summarize the ask in one sentence, the probed TPU (`accelerator_type`, `job_chips`, `job_hosts`), backend, TPU slot count (user-stated, else the compute profile's `slots` param), pinned container image digest (when applicable), workload/framework, allowed tunable knobs and fixed invariants, primary metric and numerical parity gate, budget/deliverables (and single-iteration debug mode if requested), planned steps (baseline if needed, then `tpu-train-hillclimb.md`), and any lettered open questions with suggested defaults (replying "go" accepts defaults). Call {{built-in:ask_user_question}} to confirm before launching TPU work.
  - **Unattended / non-interactive runs**: If the user explicitly asked to proceed without checking in — or if no ask tool is available or returns empty/skipped — proceed immediately with stated defaults (labelled `assumed`) **only when** every required input with no safe default is already pinned (the training workload/config, tunable scope, and either a prompt/workspace-supplied runner or `accelerator_type` plus—on backends whose profile defines an `image` setting—a pinned `@sha256:...` container image digest). If any of those is missing, print the plan with its questions as your final report and stop.

## 3. Establish a verified baseline (when none exists)

Skip this step when starting from an existing verified baseline run/job.

- **a. Persist the default configuration**: Inspect the default training configuration and immediately write and validate it at any requested best-configuration output path so a verified fallback is always on disk before any tuning starts.
- **b. Run and verify the baseline**: Launch the baseline training job via `{{runtime}} compute` (or the prompt/workspace-supplied runner when provided), following any launch and profile-capture requirements in `tpu-train-hillclimb.md`, recording baseline steady-state step time / throughput and reference training loss and gradient-norm curves.
- **c. Prepare the handoff**: Confirm the baseline run completed cleanly and produced the baseline metrics and trace path (or job ID) needed by `tpu-train-hillclimb.md`. If the baseline fails, hits OOM, or lacks capacity, stop and report the exact failure (and update any requested report) rather than entering the hill-climb loop with an unverified baseline.

## 4. Run the hill-climb

Read and follow {{reference:tpu-agent/tpu-train-hillclimb.md}} (prefer the `read` tool) from **Start** (or **Resume** when existing campaign state is present).

- **Caller mapping & specialist routing**: Where {{reference:tpu-agent/tpu-train-hillclimb.md}} refers to top-level parameter gathering, environment checks, or `needs_input` handling, steps 1–3 and the rules of this skill play that role. Route specialist work rather than bypassing it:
  - Profile capture and XProf analysis → {{agent:tpu-diagnostics}} ({{schema:profiling-request.json}}).
  - Training device-mesh and sharding analysis/proposals → {{agent:tpu-sharding}} ({{schema:sharding-request.json}}, `workload: "trainer"`).
  - Analytical roofline bounds and parallelism/rematerialization sweeps → run `python3 {{script:tpu-train-roofline/cli.py}}` directly via `shell` following {{reference:tpu-train-roofline/agent.md}} and {{reference:tpu-train-roofline/workflow-and-conventions.md}} (start with `--selftest` and use `--sweep-parallelism` by default to gate HBM feasibility and rank candidates before spending TPU benchmark time; explicitly label all roofline numbers as modelled estimates; do **not** invoke `tpu-train-roofline` via `Skill` on the main thread, because `enforce-skill-tools` would overwrite active session tools and lock out `edit`, `search`, and `ask`).
  - Cited TPU hardware, sharding, rematerialization, and XLA/libtpu guidance → {{agent:tpu-knowledge-base}}.
- Once the hill-climb loop begins, it runs autonomously without prompting the user; defer all state tracking, fallback behavior, and stopping rules to {{reference:tpu-agent/tpu-train-hillclimb.md}}.
- **Single-iteration debug mode**: When requested in step 1 (e.g. to debug an evaluation by running just the baseline and a single proposal), override {{reference:tpu-agent/tpu-train-hillclimb.md}}'s unbounded continuation: complete the baseline (including initial profiling, triage, and proposal generation), select and test **only one** top-ranked actionable proposal through its validation, measurement, and parity check, record its outcome in campaign state (updating the best-config deliverable if it wins), release any unneeded TPU jobs/slots, and stop immediately into the final report without testing further proposals or starting another round.

## Operational rules

- **Shell scope**: Use `shell` for the `compute inspect`, `compute preflight`, `config set`, and `setup verify` commands directed here (or a prompt/workspace-supplied runner when provided), plus any campaign-state, artifact/reap, or CPU-only helper commands directed by {{reference:tpu-agent/tpu-train-hillclimb.md}}. Never invoke XProf CLI commands or read raw `.xplane.pb` traces directly — delegate all profile analysis to {{agent:tpu-diagnostics}}.
- **Specialist `needs_input` and environment errors**:
  - If a specialist returns `needs_input`, read the question from its `summary`. If this session already established the answer, re-delegate once with it; if it names a `compute setup` command, configure the profile via the package's compute setup guide and verify with `setup verify` (all named checks `ok`); otherwise ask the user with {{built-in:ask_user_question}} and re-delegate, or return the question verbatim and stop if no answer comes back.
  - If {{agent:tpu-diagnostics}} returns `failed` with `xprof_unavailable`, quote its reason and fix command verbatim via {{built-in:ask_user_question}} (never install/upgrade packages yourself) and re-delegate only once the user confirms.
- **Runtime requirements**: Respect the workload's framework (e.g. JAX/MaxText or PyTorch). For PyTorch workloads, `torch_xla` (and `pytorch_xla`) is deprecated and must not be imported, installed, or referenced — always use `torch_tpu` (`torch.device("tpu")`).
- **Quota refusals**: If a run is cut off by a per-minute token limit, wait a full minute and resume the same `run_id` rather than restarting from scratch.
- **Rejected or interrupted delegations**: Inspect saved campaign state (as defined by {{reference:tpu-agent/tpu-train-hillclimb.md}}) and run artifacts under `{{runs}}/<run_id>/artifacts/` before reporting. Report the delegation as **interrupted and may have partially run** — never assume nothing started — and point the user to `compute job list --run-id <run_id>`, `compute inspect`, and `compute job cancel --job-id <id>`, noting that retrying resumes from saved state.
- **Reporting**: Build the final report from specialist results and the recorded campaign state / final deliverables defined by {{reference:tpu-agent/tpu-train-hillclimb.md}}, preserving every fact verbatim (versions, image digests, configs, job IDs, step times, throughput, parity verdicts, blockers). Always label measured vs. modelled numbers, and include numbered citations with URLs for any {{agent:tpu-knowledge-base}} facts used.
