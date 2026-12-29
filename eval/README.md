# Eval Tooling

This directory contains Harbor-based evaluation runners, container sandboxes, and system-under-test (SUT) configurations for TPU agents.

## Prerequisites & Setup

- **[uv](https://github.com/astral-sh/uv)** (Python environment manager)
- **Docker** (running daemon, required for local container trials and `sandbox.sh`)
- **API keys / credentials** (`GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, or Vertex AI ADC depending on the chosen config)

Create and activate the evaluation virtual environment from the repository root:

```bash
./eval/setup.sh
source eval/.venv/bin/activate
```

*(Optional)* Validate `harbor`, Docker, API keys, every YAML config under `eval/configs/`, and every `task.toml`:

```bash
./eval/verify.sh smoke-check                     # verify one dataset (or omit for all)
./eval/verify.sh --suite nightly-onboard-optimize # compile and verify a declarative suite
```

---

## Evaluation Configs (`eval/configs/`)

A config names the **system under test (SUT)** and nothing else: which agent harness runs, what part of the package is installed, and where the trial executes. No config carries a `tasks:` or `datasets:` key — the dataset or task is always supplied per run so A/B comparisons hold the dataset fixed and vary only the SUT.

### System-Under-Test (SUT) Matrix

Each primary harness directory (`<harness>` = `claude-code`, `agy`, or `codex`) provides the same four SUT configs (`codex/*` requires `OPENAI_API_KEY`):

| SUT (`--config <harness>/...`) | Installed Package | Agent Container Host | Default TPU Cluster |
| :--- | :--- | :--- | :--- |
| `<harness>/agent-suite` | Full package | Local Docker | Set via `GKE_CLUSTER` / `GKE_PROJECT` (direct `Job`, or Kueue if `GKE_QUEUE` is set) |
| `<harness>/agent-suite-remote` | Full package | GKE pod (`HARBOR_CLUSTER`, `GKE_AUTH_ACCOUNT=metadata`) | Set via `GKE_CLUSTER` / `GKE_PROJECT` *(used by CI smoke & nightly evals)* |
| `<harness>/baseline` | None (control arm) | Local Docker | Set via `GKE_CLUSTER` / `GKE_PROJECT` |
| `<harness>/baseline-remote` | None (control arm) | GKE pod (`HARBOR_CLUSTER`) | Set via `GKE_CLUSTER` / `GKE_PROJECT` |

**User-scope install configs (`user-scope*.yaml`):** Unlike the project-scope SUTs above (staged on the host and mounted into `/workspace`), these run `installer.py install --scope user` or `installer.py install-plugin` inside the trial (`eval/agents/user_scope.py`) and start the harness in `/workspace` outside `$HOME` for the `user-scope-install` dataset:

| SUT (`--config`) | What Runs |
| :--- | :--- |
| `claude-code/user-scope` / `agy/user-scope` | Claude Code or Antigravity after legacy `--scope user` install, in a pod on `HARBOR_CLUSTER` (no TPU cluster; run nightly). |
| `claude-code/user-scope-plugin` / `agy/user-scope-plugin` | Claude Code or Antigravity after native `installer.py install-plugin` (zero manual `pip install`, zero workspace files; in a pod on `HARBOR_CLUSTER`, no TPU cluster; run nightly). |
| `codex/user-scope` / `codex/user-scope-codex-home` | Codex after `--scope user` install in local Docker (`OPENAI_API_KEY`; `-codex-home` sets `CODEX_HOME` under `$HOME`). |
| `claude-code/cpu-simulated-user` | CPU-only multi-turn simulated-user evaluation using `simulated-user-persona.md` (no TPU cluster). |

### What Gets Installed: All, None, or Subset

| Mode | Installs | How to Select |
| :--- | :--- | :--- |
| **all** | Every skill released by `PACKAGE_MANIFEST` (`tpu-agent` entry point) | Any non-`baseline` config (e.g. `claude-code/agent-suite`) |
| **none** | Nothing (control arm; `eval/utils.py` `is_control_arm`) | Any config whose name contains `baseline` |
| **subset** | Only the named skills + their full transitive delegation tree (for debugging; job name carries `-subset-`) | Pass `--skills <s1>,<s2>` to `run.py` or `sandbox.sh` (refused with `baseline` or in CI) |

Each config defaults to `PACKAGE_MANIFEST=${PACKAGE_MANIFEST:-package.release.json}`:

| `PACKAGE_MANIFEST` | Package Installed on Treatment Arms |
| :--- | :--- |
| `package.release.json` *(default)* | `tpu-agent-suite` |
| `package.experimental.json` | `tpu-agent-suite-experimental` (release package + experimental vLLM optimization skills: `close-gaps`, `decompose-optimization`, `workload-microbenchmark`, `accuracy-check`, ...) |
| `package.train.json` | `tpu-agent-suite-train` (experimental training optimization and workload troubleshooting build) |

Packaged configs default `AGENT_PERSONA` to `tpu-agent` (`--agent tpu-agent`). When running a manifest that omits `tpu-agent` (such as `package.train.json`), also export `AGENT_PERSONA` with the agent to start as (or `AGENT_PERSONA=""` to run without `--agent`; `run.py` fails before staging if `AGENT_PERSONA` is missing from the manifest).

```bash
# Run with the experimental package manifest (job name carries `-experimental`):
PACKAGE_MANIFEST=package.experimental.json python3 eval/run.py -c claude-code/agent-suite -d <dataset>

# Run with the training package manifest:
PACKAGE_MANIFEST=package.train.json AGENT_PERSONA=tpu-train-hillclimb \
  python3 eval/run.py -c claude-code/agent-suite-shared-capacity-remote -s flag_optimization

# Debug a single skill subset:
python3 eval/run.py -c claude-code/agent-suite --skills tpu-agent -d smoke-check
```

---

## Running Evaluation Tasks (`eval/run.py`)

`run.py` compiles and caches staged packages by `(commit, harness, compute answers)` on the host (no per-run `docker build` needed for package changes), mints ephemeral single-context GKE credentials, bind-mounts staged artifacts (`mount_advisor.py`) or uploads them for `-remote` pods (`adapter/sitecustomize.py`), and drives Harbor. Omitting `--dataset` / `--task` is an error so Harbor never reports vacuous success on an empty task set.

```bash
# claude-code/* and agy/* use Vertex ADC (gcloud auth application-default login) by default; set GEMINI_API_KEY only if ADC is disabled
export VERTEXAI_PROJECT="your-gcp-project"

# Single config against a dataset
./eval/run.py --config claude-code/agent-suite --dataset tpu-hello-world

# Side-by-side A/B comparison over the same dataset
./eval/run.py --config claude-code/agent-suite claude-code/baseline --dataset tpu-hello-world

# Two harnesses over one dataset
./eval/run.py --config claude-code/agent-suite agy/agent-suite --dataset smoke-check

# One or more specific tasks in a single Harbor job (one Hub link)
./eval/run.py --config claude-code/agent-suite --suite nightly-functional --task smart-hf-search remote-tpu-runner

# A suite under eval/suites/, by path or by unique declared suite_name/name
./eval/run.py --config claude-code/agent-suite --suite knowledgebase/tpu_knowledge_qa
./eval/run.py --config claude-code/agent-suite --suite tpu-knowledge-qa --task csat006-vllm-kvcache-block-size

# Custom config file outside eval/configs/ and dataset by path
./eval/run.py --config-file /tmp/custom.yaml --dataset eval/datasets/tpu-hello-world

# Matched-SHA n_attempts >= 3 run on targeted task(s) without editing shared YAML configs
./eval/run.py --config claude-code/agent-suite --suite nightly-functional --task <task> --n-attempts 3

# Override target GKE TPU cluster via environment variables
GKE_PROJECT=... GKE_CLUSTER=... GKE_LOCATION=... \
GKE_TPU_ACCELERATOR=... GKE_TPU_TOPOLOGY=... \
  ./eval/run.py --config claude-code/agent-suite --dataset <dataset>
```

Configs resolve against `eval/configs/`, datasets against `eval/datasets/` or a path, and suites by path or unique declared `suite_name`/`name` (if two suites declare the same name, pass the file path instead). Unrecognized flags (such as `--n-attempts 3` / `-k 3`, `-n 3`, `--no-upload`, `--print-config`, `--verbose`) pass straight through to Harbor. (`HF_TOKEN` and `HF_MODEL_URL` pass through when exported for model-onboarding datasets.)

`--stub-specialists` (routing evals such as `tpu-orchestration-routing`) replaces every specialist except `tpu-agent` and `tpu-knowledge-base` with a stub that records the call and returns at once, so a run measures which specialist is called first and starts no specialist work or TPU job. It works with project-scope Claude Code configs only (a user-scope config is refused), and the job name carries `-stubs` so these runs never join a real run's dashboard.

A suite can list host variables it needs in a top-level `requires_env: [VAR, ...]`; `run.py` stops before staging when one is unset or empty.

---

## Interactive Container Sandbox (`eval/sandbox.sh`)

To iterate on a single task without Harbor scoring, `sandbox.sh` launches a persistent daemon container (`tpu-sandcastle`) attached via a host `tmux` session of the same name (`Ctrl-b d` detaches; `tmux attach -t tpu-sandcastle` or re-running `sandbox.sh` reattaches). Re-running `sandbox.sh` removes any previous `tpu-sandcastle` container first, so export anything you want to keep beforehand.

1. **Optional local environment overrides:** Copy `cp eval/env_example.txt eval/env.txt` to override cluster/project defaults from the config's `agents[].env`. Unlike `run.py`, `sandbox.sh` mints no kubeconfig — it mounts your host `~/.kube/config` if present.
2. **Launch the container** (the repository is **not** mounted so a control arm cannot `grep` `package/` or `tests/`; `/workspace` starts empty, and only `/root/sandbox/env.txt`, the task prompt, and host-compiled dists are copied in):

   ```bash
   ./eval/sandbox.sh -c claude-code/agent-suite -t tpu-hello-world/baseline
   SANDBOX_IMAGE=task:local ./eval/sandbox.sh -c claude-code/agent-suite -s nightly-onboard-optimize -t onboarding-qwen3-8-27b
   ./eval/sandbox.sh --baseline                      # control arm (installs nothing)
   ./eval/sandbox.sh -c claude-code/agent-suite --sleep   # background daemon without shell
   ```

   To run several sandboxes side by side, give each its own name with `SANDCASTLE_NAME` (it names the container, tmux session, and kube-gate trial ID; override the trial ID with `SANDBOX_TRIAL_ID`):

   ```bash
   SANDCASTLE_NAME=sandcastle-a ./eval/sandbox.sh -c claude-code/agent-suite --sleep
   SANDCASTLE_NAME=sandcastle-b ./eval/sandbox.sh -c claude-code/agent-suite --sleep
   tmux attach -t sandcastle-b
   ```

3. **Install and run inside `tpu-sandcastle`:**

   | Command | What it does |
   | :--- | :--- |
   | `install_claude` / `install_agy` / `install_codex` | Installs the pre-compiled package in user scope (omitted on `baseline` control arms). |
   | `run_claude` / `run_agy` / `run_codex` | Starts the harness CLI with `/root/sandbox/env.txt` and `/root/sandbox/venv` loaded. |

---

## Trial Isolation

### Why it exists

An eval run starts several **trials** at once against a shared GKE cluster, namespace (`default`), and credentials. Without isolation, one trial's agent could list, read logs from, or delete another concurrent trial's Kubernetes `Job`s.

### How it works

1. **Ordinary Linux user:** The agent runs as `agent` (`uid 1000`, `HOME=/root`), not `root`.
2. **Protected credentials:** Cluster kubeconfig and GCP credentials live in `/etc/kube-gate/` (readable only by system user `kube-gate`), and the real binary lives at `/usr/libexec/kubectl-real`.
3. **Label-enforcing `kubectl` wrapper:** `/usr/local/bin/kubectl` invokes [`kubectl_wrapper.py`](kubectl_wrapper.py) as `kube-gate` via a single-command `sudo` rule, stamping and filtering resources by `eval-trial-id=<trial ID>`:

| Command | What the wrapper does |
| :--- | :--- |
| `apply`, `create`, `run` | Stamps `eval-trial-id=<trial ID>` onto resources and pod templates; refuses names owned by another trial. |
| `get`, `delete`, `wait`, `logs`, `top` without a name | Appends `-l eval-trial-id=<trial ID>` so only this trial's resources appear. |
| Named resource ops (`logs job/foo`, `exec`, `attach`, `cp`, `port-forward`) | Verifies the `eval-trial-id` label first; returns `NotFound` if owned by another trial. |
| Read-only cluster info (`version`, `config`, `get nodes`, `get namespaces`, Kueue queues) | Passes through unchanged. |
| Mutating cluster ops (`edit`, `replace`, `proxy`, `drain`, ...) | Refuses with `Forbidden`. |

| File | Role |
| :--- | :--- |
| [`adapter/kube_gate_setup.sh`](adapter/kube_gate_setup.sh) | Creates users, installs wrapper & sudo rule, moves credentials, writes trial ID. |
| [`adapter/sitecustomize.py`](adapter/sitecustomize.py) | Runs `kube_gate_setup.sh` in every Harbor trial (`run.py`). |
| [`sandbox.sh`](sandbox.sh) | Runs the same setup for the interactive sandbox. |
| [`kubectl_wrapper.py`](kubectl_wrapper.py) | Wrapper implementation (tested in [`tests/test_kubectl_wrapper.py`](tests/test_kubectl_wrapper.py)). |

**Inside a trial:** `kubectl get pods` shows only this trial's pods; reusing another trial's job name fails with `AlreadyExists` (the `gke_job` driver automatically retries with a random suffix); `/usr/local/bin` and system Python belong to `root` (`pip install` defaults to `~/.local/bin` on `PATH`); and `sudo` is permitted only for `kubectl`.

---

## Datasets & Adding Tasks

- Tasks live at `eval/datasets/<dataset>/<task>/` (`task.toml`, `instruction.md`, `environment/Dockerfile`, `tests/`). Directory names must match `^[a-z0-9-]+$` (names starting with `_` or `.` like `_template` are skipped).
- Run `./eval/verify.sh <package>` before submitting to validate every config YAML and `task.toml`.
- Cases in `eval/suites/nightly-functional/` (`--suite nightly-functional`) run nightly under both `claude-code/agent-suite-remote` and `agy/agent-suite-remote` (tasks must pass both). PRs automatically run `smoke-check` when `package/`, `framework/`, or `eval/` changes.
- `xprof-*` routing tasks bake public `openxla/xprof` demo profiles into the task image and touch no TPU hardware — rewards grade accuracy against the `xprof` CLI output while recording specialist delegation alongside.

## Cluster & Kueue Configuration

Public configs under `eval/configs/` intentionally leave GCP project, cluster, and image variables unset so you point them at your own resources (see [`env_example.txt`](env_example.txt)):

```bash
export GKE_PROJECT="<your-gcp-project>"
export GKE_CLUSTER="<your-tpu-gke-cluster>"
export GKE_LOCATION="us-central2-b"          # zone or region of your cluster
export VERTEXAI_PROJECT="<your-vertex-project>"
export TASK_DOCKER="<your-tpu-workload-image>"
# Remote (`*-remote`) configs also require:
export HARBOR_PROJECT="<your-harbor-gcp-project>"
export HARBOR_CLUSTER="<your-harbor-gke-cluster>"
export HARBOR_LOCATION="<your-harbor-region>"
export HARBOR_REGISTRY="<your-artifact-registry-repo>"
```

**Running on a Kueue-enabled GKE cluster:** The same `agent-suite` / `baseline` configs support Kueue out of the box. Export your namespace and queue (and optional priority / duration cap) before running `eval/run.py`:

```bash
export GKE_NAMESPACE="<your-kueue-namespace>"
export GKE_QUEUE="default"
export GKE_PRIORITY="medium"                 # optional: Kueue WorkloadPriorityClass
export GKE_DECLARED_DURATION_MINUTES="120"   # optional: if your cluster enforces a time limit
```
