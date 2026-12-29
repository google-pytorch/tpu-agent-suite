# TPU agent suite

Autonomous TPU development and onboarding agents for Google Cloud TPUs.

This repository builds and distributes **TPU agent suite packages**: declarative bundles of multi-agent skills, routing protocols, and tools that compile and install natively across major agent harnesses—including **Claude Code**, **Antigravity**, and **Codex**.

---

## Releases

Follow **[`docs/install.md`](docs/install.md)** to install a pre-compiled archive in under 5 minutes:

- **Stable Releases (Recommended)**: Google periodically cuts verified, pre-compiled harness archives in **[GitHub Releases](https://github.com/google-pytorch/tpu-agent-suite/releases)**. End users should download and install from the [latest release](https://github.com/google-pytorch/tpu-agent-suite/releases/latest) rather than building from `main`.
- **Development (`main` Branch)**: The `main` branch tracks active ongoing development and may include unreleased or evolving changes between stable releases.

---

## Architecture

| Component | Path | Description |
| :--- | :--- | :--- |
| **Framework** | [`framework/`](framework/) | Compiler, installer, runtime and compute access layer. Lets us develop agents that run on multiple harnesses. |
| **Package** | [`package/`](package/) | The TPU agent suite, released as `tpu-agent-suite`. |
| **Evaluations** | [`eval/`](eval/) | Harbor suites and configs that score the package. |

Users talk to the **`tpu-agent`** skill. It routes each request to a
specialist: onboarding, profiling, a hardware check, cited
TPU facts, and kernels. See the [design docs](docs/design/README.md) for how the framework
and the suite are built.

---

## Quickstart (Building from Source)

> Installing a pre-compiled release archive instead? Skip straight to **[`docs/install.md`](docs/install.md)**.

### 1. Prerequisites

- [`uv`](https://docs.astral.sh/uv/) (recommended on macOS and Linux: `brew install uv` or `curl -LsSf https://astral.sh/uv/install.sh | sh`) or Python 3.12+. When installed as a native plugin (`install-plugin`), host-side Python dependencies (`requirements-client.txt`, including XProf) are provisioned automatically into a private environment on first run (even when macOS system `/usr/bin/python3` is 3.9); for manual workspace installs, see [`docs/install.md`](docs/install.md#1-host-prerequisites).
- Standalone CLI tools (backend-dependent; checked during your first session — see [`docs/install.md`](docs/install.md#check-the-setup)):
  - **`gcloud`** ([Google Cloud CLI](https://cloud.google.com/sdk/docs/install)) for Cloud TPU VMs, GCS staging, and GCP credentials (`gcloud auth login && gcloud auth application-default login`)
  - **`kubectl`** ([Kubernetes CLI](https://kubernetes.io/docs/tasks/tools/)) and **`gke-gcloud-auth-plugin`** (`gcloud components install gke-gcloud-auth-plugin`) for GKE Pod and Job workloads (`gcloud container clusters get-credentials <CLUSTER_NAME> --region=<REGION>`)

### 2. Build & Install

From a local `git clone`, build and install the native user-level plugin in one command (auto-detects installed harnesses, or pass `HARNESS=claude-code`, `antigravity`, or `codex`):

```bash
make install-plugin
```

*(Or ask Claude Code, Antigravity, or Codex directly inside this cloned repository: *"Install this plugin for me."*)*

To compile distributions without installing (`dist/<harness>/tpu-agent-suite/` for `claude-code`, `codex`, and `antigravity`), run `make build`. For pre-compiled release archives or workspace-pinned installs, see [`docs/install.md`](docs/install.md) ([headless / CI](docs/install.md#headless-installs-ci-containers)).

### 3. Use

Once installed (`make install-plugin` or `installer.py install-plugin`), open a **new session** in your project directory (or continue in place on Antigravity)—no manual virtualenv activation is required for native plugins (for `installer.py install` workspace installs, keep your [virtual environment](docs/install.md#1-host-prerequisites) activated). Inside the session, the `tpu-agent` skill activates automatically on any relevant natural language request:

- **Onboarding & Benchmarking**:
  > *"Onboard Qwen/Qwen3.8-27B to run as a vLLM inference server on Cloud TPU using the torch_tpu backend. Send it a test completion request, then benchmark it and report TTFT, ITL and throughput in a table."*

- **Profiling**:
  > *"Analyze the XProf profile at /path/to/profile and identify memory bottlenecks and TPU compute utilization."*

- **Kernel Optimization**:
  > *"Optimize this custom Pallas flash-attention kernel for TPU v6e and run a self-refinement benchmark loop."*

What each request routes to, where workloads run, and where outputs land are in [`docs/using.md`](docs/using.md).

---

## Documentation

| Guide | For |
| :--- | :--- |
| [`docs/install.md`](docs/install.md) | Host and TPU prerequisites, build, install scopes and backends, upgrade/uninstall |
| [`docs/using.md`](docs/using.md) | Prompting guide, what `tpu-agent` routes each request to, where outputs land, and budget/scope guardrails |
| [`docs/building.md`](docs/building.md) | Day-one overview for teams building TPU agents: what the framework provides vs. what you own, core APIs, and quick start |
| [`docs/developing.md`](docs/developing.md) | Dev environment, `make` loop, CI gates, adding agents, tpu-knowledge-base sources and eval contributions |
| [`docs/design/`](docs/design/README.md) | How the framework and the suite are designed |
| [`framework/README.md`](framework/README.md) | Compiler, installer, hooks, and runtime reference |
| [`framework/compute/README.md`](framework/compute/README.md) | Compute CLI and backend drivers |
| [`package/README.md`](package/README.md) | Converting an existing skill into a TPU agent suite package, step by step |
| [`eval/README.md`](eval/README.md) | Running evaluations |

---

## Running Evaluations

Evaluations are orchestrated using [Harbor](https://github.com/harbor-framework/harbor) and configured under [`eval/`](eval/):

```bash
# Set up evaluation virtual environment
./eval/setup.sh
source eval/.venv/bin/activate

# Verify evaluation configuration and dataset schemas
./eval/verify.sh smoke-check

# Run evaluation with Harbor (claude-code/* and agy/* use Vertex ADC by default; set GEMINI_API_KEY only if ADC is disabled)
gcloud auth application-default login
export VERTEXAI_PROJECT="your-gcp-project"
./eval/run.py --config claude-code/agent-suite --dataset tpu-hello-world
```

> **Automated PR Evaluations**: Smoke-check evaluations run automatically in CI whenever a pull request modifies agent packages, framework code, or evaluation files.

For the full list of configs, credentials, and the interactive sandbox, see [`eval/README.md`](eval/README.md).

---

## Contribution & Code Review Policy

All code contributions, tests, and agent packages live in this repository. Every pull request runs the following CI checks:

- **`make verify`**: manifest, delegation graph, schema, and knowledge base checks.
- **`make test`**: framework, package, and knowledge-base test suites (translation parity per harness).
- **`make build`**: distributions for all harnesses compile cleanly.
- **`make lint`**: content lint checks enforced in CI and reported as PR annotations.
- **pre-commit**: formatting and static checks (`.pre-commit-config.yaml`).

Local setup for these checks, and the short path for common contributions, is in [`docs/developing.md`](docs/developing.md). Note that external contributions are not being accepted at this time (see [`CONTRIBUTING.md`](CONTRIBUTING.md)).

---

## Security

This project is eligible for the [Google Open Source Software Vulnerability Rewards Program (OSS VRP)](https://bughunters.google.com/about/rules/6521337925468160/google-open-source-software-vulnerability-reward-program-rules).

If you suspect a security vulnerability in this project, please report it via [g.co/vulnz](https://g.co/vulnz). Please do not report security vulnerabilities through public GitHub issues.
