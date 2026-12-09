# Nightly Functional Suite (`nightly-functional`)

Declarative Harbor evaluation suite split into themed YAML files — all declaring
`name: nightly-functional` so `--suite nightly-functional` compiles all 17 cases
together:

- `tool_workflows.yaml` — specialist tool & script unit workflows + numerical parity
- `preflight.yaml` — Hub-side and TPU-image preflight checks (no host `transformers`)
- `inference.yaml` — end-to-end PyTorch/TPU inference verification workflows
- `benchmark.yaml` — end-to-end PyTorch/TPU benchmark workflow
- `reachability.yaml` — subagent delegation & harness reachability check
- `diagnostics.yaml` — XProf trace diagnostics
- `jaxbench.yaml` — JaxBench kernel acceleration smoke tasks

## Compiling & Validating

```bash
./eval/verify.sh --suite nightly-functional
```

## Running

```bash
# Run the full suite (all YAML files in this directory)
python3 eval/run.py -c claude-code/agent-suite --suite nightly-functional

# Run one themed subset (by path under eval/suites/)
python3 eval/run.py -c claude-code/agent-suite --suite nightly-functional/preflight
python3 eval/run.py -c claude-code/agent-suite --suite nightly-functional/inference

# Run a single case
python3 eval/run.py -c claude-code/agent-suite --suite nightly-functional --task smart-hf-search
```
