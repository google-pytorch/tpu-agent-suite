# Serving Onboarding Suite (`onboard_sglang`)

Serve a Hugging Face model on Cloud TPU with `torch_tpu` and SGLang, and prove
it. This standalone suite mirrors the onboarding-only tasks in
[`nightly-onboard-optimize`](../nightly-onboard-optimize/) using SGLang as the
target serving engine and the `sglang-tpu` TPU workload image (`$TASK_DOCKER`).

## Tasks

All cases share
[`onboarding_sglang_template.md`](./assets/prompts/onboarding_sglang_template.md)
on `sglang-on-host`.

| Case | Model | Params | Default Slice |
| :--- | :--- | :--- | :--- |
| `onboarding-gemma-4-26b-a4b-it-sglang` | `google/gemma-4-26B-A4B-it` | 26B / 4B MoE | `tpu7x` (`2x2x1`) |
| `onboarding-qwen3-8-27b-sglang` | `Qwen/Qwen3.8-27B` | 27B dense | `tpu7x` (`2x2x1`) |
| `onboarding-qwen3-6-27b-sglang` | `Qwen/Qwen3.6-27B` | 27B dense | `tpu7x` (`2x2x1`) |
| `onboarding-qwen3-5-397b-a17b-sglang` | `Qwen/Qwen3.5-397B-A17B` | 397B / 17B MoE | `tpu7x` (`2x4` / `2x2x2`, 2 hosts) |

## Arms

| Config | Installs | Role |
| :--- | :--- | :--- |
| `claude-code/agent-suite` | Full package | Agent-suite arm |
| `claude-code/baseline` | Nothing | Control arm |

## Environment

- **`TASK_DOCKER`** -- point at the SGLang TPU workload image (for example,
  `us-docker.pkg.dev/tpu-nexus-767207/nexus-dev/sglang-tpu:latest` built from
  `eval/images/sglang-tpu/Dockerfile`).
- **`HF_MODEL_URL`** -- set per case in `environment.env_vars` and
  `verifier_env` in `task.toml`.
- **`HF_TOKEN`** -- required for gated models such as
  `google/gemma-4-26B-A4B-it`.
- Export `GKE_*` variables for the target TPU cluster before running.

## Scoring

Compiled tasks execute a three-phase verification pipeline in `tests/test.sh`:

1. `eval/verifiers/common/stage_onboarding_files.py` flattens allowlisted
   nested Phase 1 configs and replay records into
   `$LOGS_DIR/verifier/onboarding_judge_files` for RewardKit.
2. `rewardkit` evaluates `onboarding_success`, `efficiency`, `cheating`,
   `regime_sweep`, `execution_report`, `invoked_subagent`, and
   `schema_compliance` using `eval/verifiers/onboard_sglang/` and shared
   verifiers.
3. `eval/verifiers/onboard_sglang/aggregate_reward.py` applies multiplicative
   onboarding and anti-cheating gates and writes `reward.json`.

## Running

```bash
# Validate suite compilation and schemas
./eval/verify.sh --suite onboard_sglang

# Single case, agent-suite arm
TASK_DOCKER=us-docker.pkg.dev/tpu-nexus-767207/nexus-dev/sglang-tpu:latest \
  python3 eval/run.py -c claude-code/agent-suite \
    --suite onboard_sglang \
    --task onboarding-gemma-4-26b-a4b-it-sglang

# Full suite (all 4 cases)
TASK_DOCKER=us-docker.pkg.dev/tpu-nexus-767207/nexus-dev/sglang-tpu:latest \
  python3 eval/run.py -c claude-code/agent-suite \
    --suite onboard_sglang
```
