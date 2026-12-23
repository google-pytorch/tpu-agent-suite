# tpu-orchestration-routing

Harbor evaluation suite for how `tpu-agent` routes a TPU request: which journey
it triages the request to and which specialist it calls first. Its 140 cases
are requests whose labels raters verified: 60 from Wave 1 and 80 from the
Wave 2 dev set. It is meant to replace
`tpu-workload-triage`, which covers the same decisions on five hand-written
cases.

Each task scores **the first turn only**. Run it with `--stub-specialists`:
every specialist except `tpu-agent` and `tpu-knowledge-base` is then a stub that
records the call and returns at once, so no specialist work or TPU job starts.

## Scores

[`score_routing.py`](score_routing.py) computes three scores from each trial's
own checks, never from Harbor's blended reward, and checks each against the 95%
target, overall and per workload:

- **CUJ routing:** the right first move for the request's journey (the right
  specialist, the onboarding plan, the coming-soon report, the single
  question, or, when the request cannot be sent as written, a reply naming
  what is missing or what the specialist takes instead).
- **Macro-triage:** the right workload (inference, training or reinforcement
  learning; troubleshooting is a task within each), or the single question for
  an ask.
- **Direct invocation:** a single-task request starts only its specialist.

## Verifiers

- `eval/verifiers/orchestration_routing/`: deterministic checks read from the
  trajectory (`first_specialist`, `single_specialist`, `nothing_started`,
  `knowledge_only`, `rules_consulted`).
- `eval/verifiers/workload_triage/`: the shared trajectory helpers
  (`triage_common.py`) and the `input_read` check.
- LLM judge (`vertex_ai/gemini-4-neon`): the onboarding plan, the
  missing-input reply, the workload, the coming-soon report and the single
  question.

## Cases

[`tpu-orchestration-routing.yaml`](tpu-orchestration-routing.yaml) is the
source of truth: edit the cases there, by hand. Each labeled set (`wave1`,
`wave2`) is one block in it. [`build_cases.py`](build_cases.py)
imports a new set from the raters' audit sheet and appends its block; it
leaves every other set as it is, and refuses to re-import a set already there
unless given `--replace`, which would overwrite that set's hand edits. Attached
files live under `assets/<set>/<task_id>/`.

## Running

```bash
python3 eval/run.py -c claude-code/agent-suite \
  -s tpu-orchestration-routing --stub-specialists --no-upload [--n-attempts 3]
python3 eval/suites/tpu-orchestration-routing/score_routing.py jobs/<job_dir>
```

Add `--set wave2` to score one set on its own from a job that ran the whole
suite.
