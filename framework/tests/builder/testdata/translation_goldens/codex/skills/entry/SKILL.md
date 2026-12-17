---
name: entry
description: "Entry description"
---

Read ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/references/guide.md, then call worker.
Use python3 ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/framework/runtime.py compute --package valid-pkg@1.0.0 or ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/scripts/custom.py.
Ask via ask the user on codex.

## Installed package contract

- Read `.tpu-agent-suite/environment.json` (workspace installs) or `~/.tpu-agent-suite/environment.json` (user-scope installs) before delegating — whichever exists; never any other location. It records which machine the work runs on and which interpreter to use for what; guessing either wastes the run. Never create, copy, move, or edit an environment.json by hand: change it only through `python3 ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/framework/runtime.py compute setup` and `python3 ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/framework/runtime.py config`, following `~/.tpu-agent-suite/packages/valid-pkg@1.0.0/references/compute-setup.md`. If the configured location is missing, report that as the blocker.
- Retain the active `run_id` assigned at session start and use only that run's artifact references. The runtime writes it into delegation requests it can read, replacing any `run_id` you send.
- Delegate by calling the `spawn_agent` tool. Reading an agent's definition and following it yourself is not delegation: it discards the isolation delegating exists to provide, and is never the fallback when the call seems unavailable.
- `spawn_agent` returns a handle, not a result. Call `wait_agent` on every subagent still running, and call it again on `"timed_out": true`. Ending your turn while any subagent is running aborts it.
- As soon as a subagent finishes, call `close_agent` on it if available. Finished subagents count toward the thread limit until they are closed.
- If the subagent limit is reached, wait for one to finish and close it before retrying.
- Delegate in whole pieces: pass a self-contained task that says what to produce and how it will be checked. You won't see the subagent's intermediate steps, and its intermediate output stays in its context.
- Run one delegation at a time, unless a reference you follow says to run some in parallel. Then follow that reference's limits.
- Direct delegation targets: worker. Do not invoke any other package agent directly.
- Store durable outputs below `~/.tpu-agent-suite/runs/<run_id>/artifacts/`; never overwrite an existing artifact.

### Delegation request payloads

When delegating, format the request as exactly one JSON object matching the target contract, in the delegation prompt/message parameter: either the whole parameter, or a single fenced `json` block. Runtime validation refuses a request that holds more than one JSON object, or a JSON object mixed into prose outside a fence.
Provide task inputs only; do NOT specify output format templates, response schemas, or examples in the delegation prompt.

- Targets: `worker` (`schemas/in.json`):
```json
{
  "task": "demo"
}
```

## Accelerator Compute Access
<COMPUTE_CONTRACT>