---
name: entry
description: "Entry description"
tools:
  - view_file
  - invoke_subagent
  - manage_subagents
  - schedule
  - manage_task
subagent: true
---

Read ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/references/guide.md, then call worker.
Use python3 ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/framework/runtime.py compute --package valid-pkg@1.0.0 or ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/scripts/custom.py.
Ask via ask_question on antigravity.

## Generated execution contract

- Keep every output under `~/.tpu-agent-suite/runs/<run_id>/artifacts/`.
- Read only your own run's directory under `~/.tpu-agent-suite/runs/`, or a run the user specifies. Other runs hold other sessions' work, possibly other people's, so don't search or read them.
- Never overwrite an existing artifact.
- Reject artifact paths that escape the run's artifacts directory.
- Materialize durable outputs.
- Delegate by calling the `invoke_subagent` tool. Reading an agent's definition and following it yourself is not delegation: it discards the isolation delegating exists to provide, and is never the fallback when the call seems unavailable.
- `invoke_subagent` returns a handle (the subagent's conversation id), not a result. The result arrives later as a message that wakes you. A subagent that dies sends no result, only a system message that it went idle without reporting, stopped, or failed to start: that message is its result, a failure, not a result still to come.
- Before ending the turn, call `schedule` with `DurationSeconds: 900` and `TimerCondition` set to that conversation id: a headless run drops a root agent idle for 30 minutes, and this wakes you first. It cancels itself when the result arrives.
- Then end your turn and wait idle: never read the subagent's transcript, and never act on a result that has not arrived. What wakes you decides what you do. The result: act on it. A failure message: cancel the heartbeat with `manage_task` (`Action: kill`, the task id `schedule` returned) -- otherwise the run stays open until it fires -- then report. The heartbeat, with no result yet: one `manage_subagents` call (`Action: list`), then end the turn either way -- still running, re-arm the heartbeat first; not running, report it as stopped without a result and do not re-arm. Beyond that, `manage_subagents` is only for stopping a subagent no longer needed.
- Delegate in whole pieces -- say what to produce and how it will be checked -- since you will not see intermediate steps.
- Allowed delegation targets: worker.
- Run sequentially. Never weaken inherited permissions or approvals.

### Delegation request payloads

When delegating, format the request as a structured JSON object in the delegation prompt/message parameter matching the target contract.
Provide task inputs only; do NOT specify output format templates, response schemas, or examples in the delegation prompt.

- Targets: `worker` (`schemas/in.json`):
```json
{
  "task": "demo"
}
```
