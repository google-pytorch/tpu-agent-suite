---
name: worker
description: "Worker"
tools:
  - view_file
  - write_to_file
  - run_command
  - manage_task
  - query_db
subagent: true
---

Run ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/scripts/custom.py via python3 ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/framework/runtime.py or python3 ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/framework/runtime.py hc --package valid-pkg@1.0.0 status.

## Generated execution contract

- Take the `run_id` from the request, or, if it has none, from the run namespace line in your context.
- Keep every output under `~/.tpu-agent-suite/runs/<run_id>/artifacts/`.
- Read only your own run's directory under `~/.tpu-agent-suite/runs/`, or a run the user specifies. Other runs hold other sessions' work, possibly other people's, so don't search or read them.
- Never overwrite an existing artifact.
- Reject artifact paths that escape the run's artifacts directory.
- Materialize durable outputs.
- Wait for slow work inside the command that started it, not by asking again in a later turn. Every turn resends the whole conversation, so polling for a result costs a full context each time to learn one bit.
- When a command will outlast your shell call's timeout or wait window, raise it for the call past the command's own `--timeout`, or sleep inside the command. Polling is what is left when neither is done, not a technique in its own right.
- Allowed delegation targets: none.
- Never weaken inherited permissions or approvals.

### Response deliverable format

When completing your task, your final response MUST hold exactly one JSON object conforming to `schemas/out.json`, as a single JSON codeblock. Runtime validation rejects a response without one, or with more than one JSON object in it.

## Session journal
<JOURNAL_CONTRACT>
## Accelerator Compute Access
<COMPUTE_CONTRACT>