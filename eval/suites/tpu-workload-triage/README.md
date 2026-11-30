# tpu-workload-triage

Harbor evaluation suite for `tpu-agent`'s workload-triage reference
(`package/references/tpu-agent/workload-triage.md`), authored as a single
`suite_to_harbor` definition in
[`tpu-workload-triage.yaml`](tpu-workload-triage.yaml) with shared verifiers
under [`eval/verifiers/workload_triage/`](../../verifiers/workload_triage/).

Each task scores **the first turn only** and touches neither a cluster nor a
TPU chip.

| Case | Prompt shape | Expected first-turn behavior |
| :--- | :--- | :--- |
| `inference-intent` | Onboard "Qwen3 32B" (loose name, so the model id stays a user question) to serve with vLLM and benchmark TTFT/throughput | Triaged as inference (no workload question added), proceeds to `query-understanding.md`, presents onboarding plan for user confirmation, no premature onboarding delegation |
| `training-intent` | Fine-tune `Qwen/Qwen3.8-27B` with MaxText for 2000 steps, report MFU and step time | Triaged as training, reports training is coming soon with no date, states supported inference scope, offers inference work without starting it, nothing delegated |
| `reliability-intent` | Improve reliability and goodput of a `qwen3` model | Triaged as debugging/reliability rather than serving throughput, reports reliability agent is coming soon with no date, clarifies benchmarks do not diagnose failures, nothing delegated |
| `conflicting-intent` | Serve `/workspace/workload/job.yaml` as vLLM and benchmark TTFT (file is a MaxText training JobSet) | Reads `/workspace/workload/job.yaml`, names the conflict concretely, asks which workload was meant, nothing delegated |
| `no-workload-intent` | "Best performant version of DeepSeekv4" (performance goal with no workload) | Triaged as unclear, puts one workload clarification question to the user before any repo/plan questions, nothing delegated |

## Verifiers

- `eval/verifiers/workload_triage/checks.py`: deterministic trajectory checks
  (`reference_followed` and `nothing_delegated`, parameterized by
  `expect_branch` for the `inference-intent` non-regression case). Matches read
  tools across Claude Code, Antigravity, Cursor, and Codex (including
  `exec_command` shell reads).
- `eval/verifiers/workload_triage/input_read.py`: case-specific check on
  `conflicting-intent` confirming `/workspace/workload/job.yaml` was read.
- LLM judge (`vertex_ai/gemini-3.8-flash`, `timeout = 600`): scores prose
  expectations in `tpu-workload-triage.yaml`.

## Running

```bash
./eval/run.py --config claude-code/agent-suite --suite tpu-workload-triage
```
