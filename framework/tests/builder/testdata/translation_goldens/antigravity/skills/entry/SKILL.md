---
name: entry
description: "Entry description"
---

Read ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/references/guide.md, then call worker.
Use python3 ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/framework/runtime.py compute --package valid-pkg@1.0.0 or ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/scripts/custom.py.
Ask via ask_question on antigravity.

## Installed package contract

- Read `.tpu-agent-suite/environment.json` (workspace installs) or `~/.tpu-agent-suite/environment.json` (user-scope installs) before delegating — whichever exists; never any other location. It records which machine the work runs on and which interpreter to use for what; guessing either wastes the run. Never create, copy, move, or edit an environment.json by hand: change it only through `python3 ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/framework/runtime.py compute setup` and `python3 ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/framework/runtime.py config`, following `~/.tpu-agent-suite/packages/valid-pkg@1.0.0/references/compute-setup.md`. If the configured location is missing, report that as the blocker.
- Retain the active `run_id` assigned at session start and use only that run's artifact references. The runtime writes it into delegation requests it can read, replacing any `run_id` you send.
- Delegate by calling the `invoke_subagent` tool. Reading an agent's definition and following it yourself is not delegation: it discards the isolation delegating exists to provide, and is never the fallback when the call seems unavailable.
- `invoke_subagent` returns a handle (the subagent's conversation id), not a result. The result arrives later as a message that wakes you. A subagent that dies sends no result, only a system message that it went idle without reporting, stopped, or failed to start: that message is its result, a failure, not a result still to come.
- Before ending a turn while any subagent is still running, call `schedule` with `DurationSeconds: 900` and `TimerCondition: "any"`. A headless run drops a root agent that is idle for 30 minutes, and this heartbeat wakes you first. Any message cancels it, so arm a new one each time you end a turn with a subagent still running.
- Then end your turn and wait idle: never read a subagent's transcript, never check on it, and never act on a result that has not arrived. Act on each result when its message wakes you. Use `manage_subagents` only to stop a subagent no longer needed.
- The heartbeat is the one exception to not checking, and the only other use of `manage_subagents`. When it wakes you, make one `manage_subagents` call (`Action: list`). Report each subagent you are still waiting on that is no longer running as stopped without a result. If any are still running, arm a new heartbeat, then end the turn.
- A failure message means that subagent has failed. If no other subagent is still running and the heartbeat is still armed, cancel it with `manage_task` (`Action: kill`, the task id `schedule` returned) before you report; otherwise the run stays open until it fires.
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