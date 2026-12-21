# Serving Onboarding & Optimization (`nightly-onboard-optimize`)

Serve a Hugging Face model on Cloud TPU with `torch_tpu` and vLLM, and prove
it. Where [`hf-onboarding-torchtpu`](../../datasets/hf-onboarding-torchtpu/)
asks for an analysis and a benchmark script, this suite asks for a server that
answers over HTTP, measured numbers from that server, and a commit history that
shows how it got there.

The suite is split into two YAML files in this directory — both declaring
`name: nightly-onboard-optimize` so `--suite nightly-onboard-optimize` compiles
all 10 cases together:

- [`onboard.yaml`](./onboard.yaml): 5 standalone onboarding-only tasks (`onboard`
  scoring).
- [`onboard_hillclimb.yaml`](./onboard_hillclimb.yaml): 5 two-phase onboarding +
  per-chip throughput hill-climbing tasks (`onboard_hillclimb` scoring).

## Tasks

### Standalone Onboarding ([`onboard.yaml`](./onboard.yaml))

GLM-5.2, Gemma-4-26B-A4B, Qwen3.6-27B and Qwen3.5-27B share
[`onboarding_template.md`](./assets/prompts/onboarding_template.md) on
`nexus-host`; `onboarding-qwen3-8-27b` uses its dedicated frontier-parity brief
[`onboarding-qwen3-8-27b.md`](./assets/prompts/onboarding-qwen3-8-27b.md) and
builds from
[`assets/setup/Dockerfile.nexus-tpu-host`](./assets/setup/Dockerfile.nexus-tpu-host).

| Case | Model | Params | Default Slices |
| :--- | :--- | :--- | :--- |
| `onboarding-qwen3-8-27b` | `Qwen/Qwen3.8-27B` | 27B dense | `tpu7x` (`2x2x1`), `tpu-v6e-slice` (`2x4`) |
| `onboarding-glm-5-2-fp8` | `zai-org/GLM-5.2-FP8` | 753B / 40B MoE FP8 | Explicit `--task` / `--include-all-tasks` (`tpu7x` `2x2x2`). Adds the reported `golden_config_pickup` check (exact golden-config match, served engine args, tensor-parallel default taken without asking) |
| `onboarding-gemma-4-26b-a4b-it` | `google/gemma-4-26B-A4B-it` | 26B / 4B MoE | `tpu7x` (`2x2x1`), `tpu-v6e-slice` (`2x4`). Reported `golden_config_pickup` check against `g4-26b-a4b-tpu7x4-vtt-tp2dp4-kvfp8` (tpu7x only; scores 0 on v6e) |
| `onboarding-qwen3-6-27b` | `Qwen/Qwen3.6-27B` | 27B dense | `tpu7x` (`2x2x1`), `tpu-v6e-slice` (`2x4`). Reported `golden_config_pickup` check against `q36-27b-tpu7x4-vtt-tp2dp4-fp8-mtp2` (tpu7x only; scores 0 on v6e) |
| `onboarding-qwen3-5-27b` | `Qwen/Qwen3.5-27B` | 27B dense | `tpu7x` (`2x2x1`), `tpu-v6e-slice` (`2x4`). Reported `golden_config_pickup` check against `q35-27b-tpu7x4-vtt-tp2dp4-fp8-mtp3` (tpu7x only; scores 0 on v6e) |

### Two-Phase Onboarding + Hill-Climbing ([`onboard_hillclimb.yaml`](./onboard_hillclimb.yaml))

All 5 cases share
[`onboard_hillclimb_template.md`](./assets/prompts/onboard_hillclimb_template.md)
on `nexus-host`. Phase 1 brings up and freezes the unmodified vLLM baseline;
Phase 2 iteratively optimizes **`output_tps_per_chip = output_tps / num_chips`**
on the target concurrency sweep (default `8k/1k`) and captures a post-hill-climb
XProf trace. Suites reusing `onboard_hillclimb_template.md` can override the
default `8k/1k` I/O lengths via `prompt_vars` (`regime`, `regime_slug`, `isl`,
`osl`, `min_model_len`, and optionally `regime_label`); when omitted, every
placeholder defaults to `8k/1k` (`ISL=8192`, `OSL=1024`,
`--max-model-len >= 9216`, `regime_slug=8k1k`, `regime_label=Prefill`).

| Case | Model | Params | Nightly Routing |
| :--- | :--- | :--- | :--- |
| `onboard-hillclimb-gemma-4-26b-a4b-it` | `google/gemma-4-26B-A4B-it` | 26B / 4B MoE | Daily (`tpu7x` `2x2x1`) |
| `onboard-hillclimb-qwen3-5-27b` | `Qwen/Qwen3.5-27B` | 27B dense | Daily (`tpu7x` `2x2x1`) |
| `onboard-hillclimb-qwen3-6-27b` | `Qwen/Qwen3.6-27B` | 27B dense | Daily (`tpu7x` `2x2x1`) |
| `onboard-hillclimb-glm-5-2-fp8` | `zai-org/GLM-5.2-FP8` | 753B / 40B MoE FP8 | Explicit `--task` / `--include-all-tasks` (`tpu7x` `2x2x2`) |
| `onboard-hillclimb-glm-5-3-flash` | `zai-org/GLM-5.3-Flash` | 321B / 18B MoE FP8 | Explicit `--task` / `--include-all-tasks` (`tpu7x` `2x2x2`) |

## Arms

| Config | Installs | Role |
| :--- | :--- | :--- |
| `claude-code/agent-suite` | Full package | Agent-suite arm |
| `claude-code/baseline` | Nothing | Control arm |

## Environment

- **`HF_MODEL_URL`** -- set per case in `environment.env_vars` (and `verifier_env`
  for hill-climb cases) in `task.toml`.
- **`TPU_AGENT_SUITE_MAX_WALL_CLOCK_SECONDS`** -- set per hill-climb case in
  `environment.env_vars` (`63000` for 18 h remote tasks; `66600` for 19 h GLM-5
  tasks) so suite-arm compute guardrails leave 30 minutes before timeout to
  finalize artifacts.
- **`HF_TOKEN`** -- required only for gated models when `required_env` is set.
- Export `GKE_*` variables for the shared TPU cluster before running.

## Scoring

Compiled tasks execute a three-phase verification pipeline in `tests/test.sh`:

- **Standalone onboarding (`onboard.yaml`):**
  1. `eval/verifiers/common/stage_onboarding_files.py` flattens allowlisted
     nested Phase 1 configs and replay records into
     `$LOGS_DIR/verifier/onboarding_judge_files` for RewardKit.
  2. `rewardkit` evaluates `onboarding_success`, `efficiency`, `cheating`,
     `regime_sweep`, `execution_report`, `invoked_subagent`,
     `schema_compliance`, `time_accounting` (diagnostic), and `subagent_stats`
     (diagnostic).
  3. `eval/verifiers/onboard/aggregate_reward.py` applies multiplicative
     onboarding + anti-cheating gates, records `time_accounting_details` and
     `subagent_stats_details` in
     `reward-details.json`, and writes `reward.json`.
- **Two-phase hill-climb (`onboard_hillclimb.yaml`):**
  1. `eval/verifiers/common/stage_onboarding_files.py` flattens allowlisted
     nested Phase 1 configs and replay records into
     `$LOGS_DIR/verifier/onboarding_judge_files` for RewardKit (excluding Phase
     2 hill-climb directories and traces).
  2. `rewardkit` evaluates `onboarding_success`, `speedup`
     (`calculate_speedup.py` with `primary_regime="8k/1k"`, `per_chip=true`,
     `require_manifest=true`), `efficiency`, `cheating`, `execution_report`,
     `invoked_subagent`, `schema_compliance`, `time_accounting` (diagnostic),
     and `subagent_stats` (diagnostic).
  3. `eval/verifiers/onboard_hillclimb/aggregate_reward.py` applies
     multiplicative onboarding, hill-climb (`>= 1.01x`), log-speedup, and
     anti-cheating gates, records diagnostic `post_hillclimb_xprof`,
     `time_accounting_details`, and `subagent_stats_details` in
     `reward-details.json`, and writes
     `reward.json`.

## Running

```bash
# Validate suite compilation and schemas
./eval/verify.sh --suite nightly-onboard-optimize

# Single case, agent-suite arm
python3 eval/run.py -c claude-code/agent-suite --suite nightly-onboard-optimize --task onboard-hillclimb-gemma-4-26b-a4b-it

# Full suite (all 10 cases)
python3 eval/run.py -c claude-code/agent-suite --suite nightly-onboard-optimize
```
