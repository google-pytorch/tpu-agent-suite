---
name: entry
description: "Entry description"
---

Read ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/references/guide.md, then call worker.
Use python3 ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/framework/runtime.py compute --package valid-pkg@1.0.0 or ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/scripts/custom.py.
Ask via ask the user on cursor.

## Installed package contract

- Read `.tpu-agent-suite/environment.json` (workspace installs) or `~/.tpu-agent-suite/environment.json` (user-scope installs) before delegating — whichever exists; never any other location. It records which machine the work runs on and which interpreter to use for what; guessing either wastes the run. Never create, copy, move, or edit an environment.json by hand: change it only through `python3 ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/framework/runtime.py compute setup` and `python3 ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/framework/runtime.py config`, following `~/.tpu-agent-suite/packages/valid-pkg@1.0.0/references/compute-setup.md`. If the configured location is missing, report that as the blocker.
- Retain the active `run_id` assigned at session start, include it in every delegation request, and use only that run's artifact references.
- This harness runs every agent in one context: there is no subagent to call. Adopt each persona's contract yourself, in sequence.
- Direct delegation targets: worker. Do not invoke any other package agent directly.
- Run one branch at a time. A subagent may wait for its one nested helper; do not run sibling branches in parallel.
- Store durable outputs below `~/.tpu-agent-suite/runs/<run_id>/artifacts/`; never overwrite an existing artifact.

### Delegation request payloads

When delegating, format the request as a structured JSON object in the delegation prompt/message parameter matching the target contract.
Provide task inputs only; do NOT specify output format templates, response schemas, or examples in the delegation prompt.

- Targets: `worker` (`schemas/in.json`):
```json
{
  "task": "demo"
}
```

## Accelerator Compute Access
<COMPUTE_CONTRACT>