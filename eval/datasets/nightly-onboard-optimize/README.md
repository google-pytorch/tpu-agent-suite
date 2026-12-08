# Serving Onboarding & Optimization (`nightly-onboard-optimize`)

> **Retired from `eval/datasets/`:** All nine legacy per-task directories in
> this folder have been retired. The active onboarding and hill-climbing tasks
> live in the declarative suite at
> [`eval/suites/nightly-onboard-optimize/`](../../suites/nightly-onboard-optimize/).

The legacy per-task folders duplicated verifier scripts, reward configs, prompt
boilerplate, and `test.sh` wrappers across all nine models (~30.8k lines).
Consolidating them into
[`onboard.yaml`](../../suites/nightly-onboard-optimize/onboard.yaml) and
[`onboard_hillclimb.yaml`](../../suites/nightly-onboard-optimize/onboard_hillclimb.yaml)
keeps prompts, environment config, and shared verifiers in one canonical place
and compiles Harbor bundles on demand.

- **Active in declarative suite:** `onboarding-qwen3-8-27b`, the four
  golden-config onboarding cases, and all five `onboard-hillclimb-*` tasks.
- **Retired from nightly:** `onboarding-gemma-4-31b-it`,
  `onboarding-gpt-oss-20b`, and `onboarding-mistral-small-24b` were removed
  from `onboard.yaml` in PR #408 to save nightly compute. To re-enable any of
  them, restore its ~12-line case block in `onboard.yaml` from git history
  (commit `6ef33070a~1`).

See
[`eval/suites/nightly-onboard-optimize/README.md`](../../suites/nightly-onboard-optimize/README.md)
for the current task list, arms, environment requirements, and scoring details.

## Running

Pass `--suite nightly-onboard-optimize` instead of `-d nightly-onboard-optimize`
(passing `-d nightly-onboard-optimize` now fails with a migration hint because
this directory contains no checked-in Harbor tasks):

```bash
# validate all compiled tasks in the declarative suite
./eval/verify.sh --suite nightly-onboard-optimize

# full suite (all standalone onboarding and onboard-hillclimb cases)
python3 eval/run.py -c claude-code/agent-suite --suite nightly-onboard-optimize

# standalone onboarding cases only, or hill-climb cases only
python3 eval/run.py -c claude-code/agent-suite --suite nightly-onboard-optimize/onboard
python3 eval/run.py -c claude-code/agent-suite --suite nightly-onboard-optimize/onboard_hillclimb

# single task (agent-suite or baseline arm)
python3 eval/run.py -c claude-code/agent-suite --suite nightly-onboard-optimize --task onboarding-qwen3-8-27b
python3 eval/run.py -c claude-code/baseline --suite nightly-onboard-optimize --task onboarding-qwen3-8-27b
python3 eval/run.py -c claude-code/agent-suite --suite nightly-onboard-optimize --task onboard-hillclimb-gemma-4-26b-a4b-it

# interactive local sandbox for a compiled task
SANDBOX_IMAGE=task:local ./eval/sandbox.sh -c claude-code/agent-suite -s nightly-onboard-optimize -t onboarding-qwen3-8-27b
```

## Regenerating Compiled Bundles Locally

To inspect or regenerate the compiled Harbor task bundles locally (do not commit
the generated task folders):

```bash
python3 -m eval.suite_to_harbor.suite_to_harbor \
  -s eval/suites/nightly-onboard-optimize/onboard.yaml \
  -o /tmp/nightly-onboard-optimize

python3 -m eval.suite_to_harbor.suite_to_harbor \
  -s eval/suites/nightly-onboard-optimize/onboard_hillclimb.yaml \
  -o /tmp/nightly-onboard-optimize
```

Pass `-t <task_name>` (e.g., `-t onboarding-qwen3-8-27b`) to compile a single
task.

## Related Datasets

- Combined onboarding and kernel-optimization tasks (`tpu-inference-*-vllm`)
  live in [`tpu-inference-vllm`](../tpu-inference-vllm/).
- Kernel optimization on an already-onboarded server lives in
  [`nightly-close-gaps`](../nightly-close-gaps/).
- The model catalogue lives in
  [`hf-onboarding-torchtpu/README.md`](../hf-onboarding-torchtpu/README.md).
