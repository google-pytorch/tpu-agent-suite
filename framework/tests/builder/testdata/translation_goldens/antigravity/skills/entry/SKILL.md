---
name: entry
description: "Entry description"
---

Read ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/references/guide.md, then call worker.
Use python3 ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/framework/runtime.py compute --package valid-pkg@1.0.0 or ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/scripts/custom.py.
Ask via ask_question on antigravity.

## Installed package contract

- Read `.tpu-agent-suite/environment.json` (workspace installs) or `~/.tpu-agent-suite/environment.json` (user-scope installs) before delegating — whichever exists; never any other location. It records which machine the work runs on and which interpreter to use for what; guessing either wastes the run. Never create, copy, move, or edit an environment.json by hand: change it only through `python3 ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/framework/runtime.py compute setup` and `python3 ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/framework/runtime.py config`, following `~/.tpu-agent-suite/packages/valid-pkg@1.0.0/references/compute-setup.md`. If the configured location is missing, report that as the blocker.
- Retain the active `run_id` assigned at session start, include it in every delegation request, and use only that run's artifact references.
- Delegate by calling the `invoke_subagent` tool. Reading an agent's definition and following it yourself is not delegation: it discards the isolation delegating exists to provide, and is never the fallback when the call seems unavailable.
- `invoke_subagent` returns a handle (the subagent's conversation id), not a result. The result arrives later as a message that wakes you. A subagent that dies sends no result, only a system message that it went idle without reporting, stopped, or failed to start: that message is its result, a failure, not a result still to come.
- Before ending the turn, call `schedule` with `DurationSeconds: 900` and `TimerCondition` set to that conversation id: a headless run drops a root agent idle for 30 minutes, and this wakes you first. It cancels itself when the result arrives.
- Then end your turn and wait idle: never read the subagent's transcript, and never act on a result that has not arrived. What wakes you decides what you do. The result: act on it. A failure message: cancel the heartbeat with `manage_task` (`Action: kill`, the task id `schedule` returned) -- otherwise the run stays open until it fires -- then report. The heartbeat, with no result yet: one `manage_subagents` call (`Action: list`), then end the turn either way -- still running, re-arm the heartbeat first; not running, report it as stopped without a result and do not re-arm. Beyond that, `manage_subagents` is only for stopping a subagent no longer needed.
- Delegate in whole pieces -- say what to produce and how it will be checked -- since you will not see intermediate steps.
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