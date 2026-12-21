# TPU Knowledge Base (`tpu-knowledge-base`)

> **Retired from `eval/datasets/`:** All 41 legacy per-task directories in this
> folder have been retired. The active knowledge-base tasks live in the
> declarative suite at
> [`eval/suites/tpu-knowledge-base/tpu-knowledge-base.yaml`](../../suites/tpu-knowledge-base/tpu-knowledge-base.yaml).

The legacy per-task folders duplicated `check_answer.py`, `Dockerfile`,
`reward.toml`, and `test.sh` wrappers across 41 tasks (plus a `_shared/` copy
and six orphaned directories without `task.toml`). Consolidating them into
[`eval/suites/tpu-knowledge-base/tpu-knowledge-base.yaml`](../../suites/tpu-knowledge-base/tpu-knowledge-base.yaml)
keeps prompts, environment config, and per-case expectations in one canonical
place, scored by
[`eval/verifiers/knowledgebase/check_answer.py`](../../verifiers/knowledgebase/check_answer.py)
via `tests/verifier_params.json`, and compiles Harbor bundles on demand.

## Running

Pass `--suite tpu-knowledge-base` instead of `--dataset tpu-knowledge-base`
(passing `-d tpu-knowledge-base` now fails with a migration hint because this
directory contains no checked-in Harbor tasks):

```bash
# validate all compiled tasks in the declarative suite
./eval/verify.sh --suite tpu-knowledge-base

# full suite (all 41 cases)
python3 eval/run.py -c claude-code/agent-suite --suite tpu-knowledge-base

# single task
python3 eval/run.py -c claude-code/agent-suite --suite tpu-knowledge-base --task ask-v6e-hbm

# interactive local sandbox for a compiled task
SANDBOX_IMAGE=task:local ./eval/sandbox.sh -c claude-code/agent-suite -s tpu-knowledge-base -t ask-v6e-hbm
```

## Regenerating Compiled Bundles Locally

To inspect or regenerate a compiled Harbor task bundle locally (do not commit
the generated task folders):

```bash
python3 -m eval.suite_to_harbor.suite_to_harbor \
  -s eval/suites/tpu-knowledge-base/tpu-knowledge-base.yaml \
  -o /tmp/tpu-knowledge-base
```

Pass `-t <task_name>` (e.g., `-t ask-v6e-hbm`) to compile a single task.
