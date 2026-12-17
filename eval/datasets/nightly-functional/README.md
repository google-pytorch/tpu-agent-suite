# Nightly Functional (`nightly-functional`)

> **Retired from `eval/datasets/`:** All 17 legacy per-task directories in this
> folder have been retired. The active nightly functional tasks live in the
> declarative suite at
> [`eval/suites/nightly-functional/`](../../suites/nightly-functional/).

The legacy per-task folders duplicated verifier scripts, reward configs, judge
prompts, and `test.sh` wrappers across 17 tasks. Consolidating them into seven
themed YAML suites under
[`eval/suites/nightly-functional/`](../../suites/nightly-functional/) keeps
prompts, environment config, and shared verifiers under
[`eval/verifiers/`](../../verifiers/) in one canonical
place and compiles Harbor bundles on demand.

See
[`eval/suites/nightly-functional/README.md`](../../suites/nightly-functional/README.md)
for the themed suite files (`tool_workflows.yaml`, `preflight.yaml`,
`inference.yaml`, `benchmark.yaml`, `reachability.yaml`, `diagnostics.yaml`,
and `jaxbench.yaml`).

## Running

Pass `--suite nightly-functional` instead of `-d nightly-functional` (passing
`-d nightly-functional` now fails with a migration hint because this directory
contains no checked-in Harbor tasks):

```bash
# validate all compiled tasks in the declarative suite
./eval/verify.sh --suite nightly-functional

# full suite (all 17 cases across the 7 YAML files)
python3 eval/run.py -c claude-code/agent-suite --suite nightly-functional

# one themed subset (by path under eval/suites/)
python3 eval/run.py -c claude-code/agent-suite --suite nightly-functional/preflight
python3 eval/run.py -c claude-code/agent-suite --suite nightly-functional/inference

# single task
python3 eval/run.py -c claude-code/agent-suite --suite nightly-functional --task smart-hf-search

# interactive local sandbox for a compiled task
SANDBOX_IMAGE=task:local ./eval/sandbox.sh -c claude-code/agent-suite -s nightly-functional -t smart-hf-search
```

## Regenerating Compiled Bundles Locally

To inspect or regenerate a compiled Harbor task bundle locally (do not commit
the generated task folders):

```bash
python3 -m eval.suite_to_harbor.suite_to_harbor \
  -s eval/suites/nightly-functional/tool_workflows.yaml \
  -o /tmp/nightly-functional
```

Pass `-t <task_name>` (e.g., `-t smart-hf-search`) to compile a single task.
