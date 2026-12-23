# TPU agent suite

> **Design:** [Overview](README.md) · [Package](package.md) · [Package format](package-format.md) · [Framework](framework.md) · [Installer](installer.md) · [Runtime](runtime.md) · [Enforcement](enforcement.md) · **TPU agent suite**

The TPU agent suite is the package in `package/`, released as
`tpu-agent-suite`. A user starts with one skill, `tpu-agent`, for all TPU
work. Behind it, specialist prose units move PyTorch models onto Cloud TPU,
write and tune Pallas kernels, profile workloads with XProf, and answer TPU
questions with a citation.

## In one minute

- The package releases skills, and a user can start any of them. For TPU work
  the one to start is `tpu-agent`. It triages the request (answering asks the
  suite does not serve yet, such as training, with a coming-soon notice) and
  routes supported work to a specialist rather than doing it itself, because a
  router that runs workloads tends to do the work instead of delegating. A
  second skill, `tpu-agent-export-trajectory`, saves a session for later
  diagnosis.
- Nobody yet knows the best way to build these agents. So we build competing
  versions side by side and let evals decide which one ships.
- A tenet for every agent we develop: the performance numbers it claims come
  from runs on real TPU hardware. When a number is an estimate, the agent says
  so; when it could not measure something, it reports that rather than
  guessing.

## What the suite does

- **Onboard** a Hugging Face PyTorch model to Cloud TPU using `torch_tpu`:
  benchmark it against a CPU or GPU baseline, or deploy it as an inference
  service.
- **Write and tune kernels:** turn one computation, given as JAX, PyTorch or a
  written description, into a fast Pallas kernel.
- **Optimize a served model** end to end (the hill-climb, today for vLLM).
- **Profile** a workload with XProf and report exactly the metrics asked for.
- **Answer** questions about TPU hardware and software, citing a public URL.
- **Work in any supported harness** the user already has: Claude Code, Codex,
  or Antigravity.

## The specialists

Each agent's `description` in
[`package/agents/`](../../package/agents/) is the authoritative summary.

| Specialist | What it does |
| --- | --- |
| tpu-model-onboarding | Onboards a model: checks hardware, finds candidates, runs preflight, benchmarks or deploys. Uses tpu-unwiring to replace CUDA-only code. |
| tpu-serving-bench | Serves, benchmarks, accuracy-checks and stops vLLM servers. |
| tpu-kernel-development | Turns one computation into a fast Pallas kernel, over a fixed iteration budget. |
| tpu-diagnostics | Captures and reads XProf traces; returns exactly the metrics requested. |
| tpu-knowledge-base | Answers a factual question with a citation from its index. |
| tpu-sharding | Proposes a model's mesh, layout and serving settings. |
| tpu-roofline, tpu-performance-optimization, tpu-forward-bench, tpu-pallas, tpu-code-arm, tpu-critical-review, tpu-code-stack | The hill-climb: price roofline floors, rank gaps, microbenchmark, test kernel and code hypotheses as commits, review claims, and manage the git stack. |

## The principle: build more than one, measure, ship the best

> Nobody yet knows the best way to build a good agent. Rather than choose one
> design on a whiteboard, we build more than one, run them on the same tasks,
> and ship the winner.

- **A new idea is cheap to try.** Every prose unit follows the same contract,
  so a new approach arrives as a new prose unit rather than a rewrite.
- **Evals decide.** Harbor runs the same tasks against every version.
- **A control arm keeps the evals honest.** It uses the same image and tools
  with no package installed. A version has to beat the plain harness model
  (without TPU agent suite), not just work.
- **A release is defined by a file.** `package.release.json` names the released
  skills, and a user gets exactly what those skills reach. Experiments can live
  in the repository without reaching any user.
- **What we avoid:** a design document that blocks a working prototype, or a
  rewrite proposal before the current version has an eval score.

## Knowledge

Every claim the agents make about TPUs must cite something a reader can check.

- **tpu-knowledge-base ships with every install.** Its index, under
  `data/tpu-knowledge-base/`, maps keywords to public URLs (fetched and
  summarised on first lookup, then cached) or to pages we wrote for knowledge
  with no citable URL. A memory block tells every session doing the suite's
  work to ask it for TPU facts rather than answer from memory.
- **The citation comes from the index.** The failure it exists to prevent is a
  URL the model recalls from memory, which may be wrong or may not exist.
- **Some reference pages ship directly.** Model onboarding recipes, Pallas
  kernel guides, tuning heuristics, and step-by-step agent procedures live
  under `references/` so agents can read them in full.
- **The curated knowledge base does not ship.** It stays in the repository, in
  `data/knowledgebase/`, and CI still validates it. Whether to keep it has not
  been decided. We will likely use a subset of the pages as a fallback if there
  is no URL mapping in tpu-knowledge-base.

## Trust

- **The user sees one assistant.** If a user has to learn a specialist's name
  to get work done, that is a bug.
- **Claimed performance numbers come from real TPU runs** (the tenet above).
  An agent that cannot measure a number says so and stops.
- **Measured values are kept apart from estimates.** tpu-diagnostics reports
  values the profiler measured, and values computed from those measurements
  together with the formula. A metric that no tool measures comes back as
  `null` rather than as a guess.
- **Contracts are enforced.** The runtime checks every request and result
  against its schema, using hooks.
- **Long sessions resume rather than restart.** Model access is limited by a
  per-minute token quota, so a long session can be cut off partway through.
  When that happens, the work resumes under the same `run_id` instead of
  starting over.

## Evals and CI

- **Harbor suites** score what the hardware and the tools report, not what the
  agent claims.
- **Eval configs pair the package with a control arm,** on Claude Code,
  Antigravity, and Codex, both locally and on GKE.
- **Pull requests that change the package, the framework or the eval runner and
  configs run smoke checks** on Claude Code and Antigravity with a small set of
  tasks.
- **Package CI** runs `verify`, `lint`, a build for every harness, the package
  tests, and the knowledge base validator.
- **Leaderboard** shows the performance on an eval dataset over a period of
  time as we make changes.
