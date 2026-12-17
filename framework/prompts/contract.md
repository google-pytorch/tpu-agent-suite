<!-- requires: agent -->
## Generated execution contract

<!-- requires: agent, accepts -->
- Take the `run_id` from the request, or, if it has none, from the run namespace line in your context.
<!-- requires: agent, statuses -->
- Return a result whose `status` is one of {{statuses}}.
<!-- requires: agent -->
- Keep every output under `{{runs_home}}/<run_id>/artifacts/`.
- Read only your own run's directory under `{{runs_home}}/`, or a run the user specifies. Other runs hold other sessions' work, possibly other people's, so don't search or read them.
- Never overwrite an existing artifact.
- Reject artifact paths that escape the run's artifacts directory.
- Materialize durable outputs.
<!-- requires: agent, shell -->
- Wait for slow work inside the command that started it, not by asking again in a later turn. Every turn resends the whole conversation, so polling for a result costs a full context each time to learn one bit.
- When a command will outlast your shell call's timeout or wait window, raise it for the call past the command's own `--timeout`, or sleep inside the command. Polling is what is left when neither is done, not a technique in its own right.
<!-- requires: agent, status-rules -->
- A result with one of these statuses must carry the fields listed for it, each non-empty; the runtime rejects it otherwise. If the work did not produce them, return another status.
{{status_rules}}
<!-- requires: agent, completed-needs-artifact | note: only where the runtime checks it: the schema declares `artifacts` and sets no `status_requires` -->
- A `completed` result must carry at least one artifact; the runtime rejects it otherwise. Write findings to a file under the run's artifacts directory, not only into the summary.
<!-- requires: skill -->
## Installed package contract

<!-- requires: skill, reaches-compute | note: where the work runs is the delegates' question as much as the skill's -->
- Read `.tpu-agent-suite/{{environment_file}}` (workspace installs) or `{{home}}/{{environment_file}}` (user-scope installs) before delegating — whichever exists; never any other location. It records which machine the work runs on and which interpreter to use for what; guessing either wastes the run. Never create, copy, move, or edit an environment.json by hand: change it only through `{{runtime}} compute setup` and `{{runtime}} config`, following `{{setup_guide}}`. If the configured location is missing, report that as the blocker.
<!-- requires: skill -->
- Retain the active `run_id` assigned at session start and use only that run's artifact references. The runtime writes it into delegation requests it can read, replacing any `run_id` you send.
<!-- requires: delegates -->
- Delegate by calling the `{{delegate_tool}}` tool. Reading an agent's definition and following it yourself is not delegation: it discards the isolation delegating exists to provide, and is never the fallback when the call seems unavailable.
<!-- requires: delegates, antigravity -->
- `{{delegate_tool}}` returns a handle (the subagent's conversation id), not a result. The result arrives later as a message that wakes you. A subagent that dies sends no result, only a system message that it went idle without reporting, stopped, or failed to start: that message is its result, a failure, not a result still to come.
<!-- requires: delegates, antigravity, heartbeat -->
- Before ending a turn while any subagent is still running, call `schedule` with `DurationSeconds: {{heartbeat_s}}` and `TimerCondition: "any"`. A headless run drops a root agent that is idle for {{idle_limit_min}} minutes, and this heartbeat wakes you first. Any message cancels it, so arm a new one each time you end a turn with a subagent still running.
<!-- requires: delegates, antigravity | note: staying in the turn or reading the transcript instead is a context-filling busy-wait -->
- Then end your turn and wait idle: never read a subagent's transcript, never check on it, and never act on a result that has not arrived. Act on each result when its message wakes you. Use `manage_subagents` only to stop a subagent no longer needed.
<!-- requires: delegates, antigravity, heartbeat -->
- The heartbeat is the one exception to not checking, and the only other use of `manage_subagents`. When it wakes you, make one `manage_subagents` call (`Action: list`). Report each subagent you are still waiting on that is no longer running as stopped without a result. If any are still running, arm a new heartbeat, then end the turn.
- A failure message means that subagent has failed. If no other subagent is still running and the heartbeat is still armed, cancel it with `manage_task` (`Action: kill`, the task id `schedule` returned) before you report; otherwise the run stays open until it fires.
<!-- requires: delegates, claude-code | note: naming both modes keeps a headless subagent from backgrounding everything and hitting the idle gate -->
- `{{delegate_tool}}` runs the subagent and returns its report as the tool result. With `run_in_background: true` it returns a handle instead and the report reaches you later; use that only if you have a shell to wait with, otherwise the launch is refused.
- A launch that fails with `Concurrent subagent limit reached` started nothing: launch it again once one of your subagents has reported.
<!-- requires: delegates, codex -->
- `{{delegate_tool}}` returns a handle, not a result. Call `wait_agent` on every subagent still running, and call it again on `"timed_out": true`. Ending your turn while any subagent is running aborts it.
- As soon as a subagent finishes, call `close_agent` on it if available. Finished subagents count toward the thread limit until they are closed.
- If the subagent limit is reached, wait for one to finish and close it before retrying.
<!-- requires: delegates -->
- Delegate in whole pieces: pass a self-contained task that says what to produce and how it will be checked. You won't see the subagent's intermediate steps, and its intermediate output stays in its context.
<!-- requires: agent -->
- Allowed delegation targets: {{delegates}}.
- Never weaken inherited permissions or approvals.
<!-- requires: delegates, nested -->
- Run one delegation at a time: wait for each subagent's result before you start the next.
<!-- requires: delegates, root | note: hill-climb's Step 4 is the one reference that runs delegations in parallel, with its own limits -->
- Run one delegation at a time, unless a reference you follow says to run some in parallel. Then follow that reference's limits.
<!-- requires: skill -->
- Direct delegation targets: {{delegates}}. Do not invoke any other package agent directly.
- Store durable outputs below `{{runs_home}}/<run_id>/artifacts/`; never overwrite an existing artifact.
<!-- requires: payloads -->

### Delegation request payloads

When delegating, format the request as exactly one JSON object matching the target contract, in the delegation prompt/message parameter: either the whole parameter, or a single fenced `json` block. Runtime validation refuses a request that holds more than one JSON object, or a JSON object mixed into prose outside a fence.
Provide task inputs only; do NOT specify output format templates, response schemas, or examples in the delegation prompt.

{{delegation_payloads}}
<!-- requires: agent, produces -->

### Response deliverable format

When completing your task, your final response MUST hold exactly one JSON object conforming to `{{produces}}`, as a single JSON codeblock. Runtime validation rejects a response without one, or with more than one JSON object in it.
<!-- requires: agent, produces, result-example -->

```json
{{result_example}}
```
<!-- requires: shell -->

## Session journal
Keep the session's experiment journal, so the user, your caller and the next agent can see what was tried, why, and what it showed. One per run, shared by every agent in it: `{{runs_home}}/<run_id>/{{journal_file}}`, re-rendered after every entry to `{{runs_home}}/<run_id>/{{rendered_file}}`. Both sit beside `artifacts/`, not in it: they are the one exception to keeping every output under `artifacts/` or your own work directory. Write them only with these commands, never by editing either file:
- `{{runtime}} journal show --run-id <run_id> [--open] [--agent <name>] [--kind <kind>]`
- `{{runtime}} journal add --run-id <run_id> --agent {{unit_name}} --kind <{{journal_kinds}}> --text "<one or two sentences>" [--parent <id>] [--verdict supported|refuted|inconclusive] [--evidence <path or job id>]... [--metric key=value]...`

`add` prints the entry as JSON; keep its `id` to refer to it later.
- `hypothesis`: before an experiment, what will change, by how much and why; give a number when there is one.
- `experiment`: when it launches; `--parent` its hypothesis, `--evidence` the job id or config path.
- `result`: when it is measured; `--parent` its hypothesis, `--verdict`, `--evidence` the file or job the numbers came from, and the numbers as `--metric`. Say whether they are measured or modelled.
- `rejected`: a hypothesis dropped untested; `--parent` it, and why.
- `decision`: a route, an accept or revert, a stop, with the reason.
- `blocked`: you cannot go on at all; say what would unblock it. A failure you or your caller can retry is a `note`.
- `note`: anything else the next reader needs.

Run `show` before you start, and don't re-run a hypothesis this run already refuted unless the new one says what is different. Write as you go, not at the end: the journal is how a crash, a compaction or the next agent picks up the work. It is a record, not a dependency: if a write is refused, fix the call (the message says what is missing); if the command itself fails, say so in your result and carry on. Never put credentials or tokens in it.
<!-- requires: compute -->

## Accelerator Compute Access
Whenever you need to interact with TPU or compute, execute via `{{compute_cmd}}`.
Every job, server, log and port-forward goes through it. Don't run `kubectl`, `ssh`, `scp`, `xpk` or `gcloud compute` yourself, not even to read; a recipe that compute runs may. The cluster and its namespace are shared with other runs and with people: compute only acts on jobs this run submitted, and a raw command can't tell which those are. Anything already there belongs to someone else: don't read, copy, benchmark, delete or reuse it. When a compute command fails, read its error, which names the cause and usually the next command; if it still fails, stop and report the command and its error rather than working around it with raw cluster commands.
Configuration inherits from the package's installed environment (view it with `{{runtime}} compute inspect --package {{package_tag}} --json`). When overriding `--backend` via CLI, supply that backend's arguments:
{{compute_backends}}

Commands:
- Inspect hardware and health: `{{compute_cmd}} inspect [--json]`
- Releases of jax, jaxlib, libtpu, torch and torch_tpu on the target, for citing docs written for that release: `{{compute_cmd}} versions [--json]`
- Run synchronous workloads: `{{compute_cmd}} run --code <path> [--name <job_name>] [--timeout <s>] [--interpreter <python>] [--input <local>[:<name>]]... [--output <name>[:<local>]]... [-- <script args>]`
- Submit asynchronous batch workloads: `{{compute_cmd}} submit --recipe <path> [--name <job_name>] [--run-id <run_id>] [--interpreter <python>] [--serve] [--input <local>[:<name>]]... [--output <name>]... [-- <recipe args>]`
- Manage jobs and pull artifacts: `{{compute_cmd}} job [{{job_actions}}] [--job-id <id>] [--run-id <id>] [--include-serving]`
- Wait for a job instead of sleeping or polling: `{{compute_cmd}} job wait --job-id <id> [--until running|done|log:<regex>] [--fail-on-log <regex>]... [--timeout <s>]`. Exit {{wait_reached}}: reached; {{wait_failure_logged}}: a failure line was logged; {{wait_timed_out}}: timed out after `--timeout` (default {{wait_timeout_sec}}s), so run it again; {{wait_job_ended}}: the job ended first; 1: `wait` itself failed (read stderr).
- Forward ports to remote jobs: `{{compute_cmd}} port-forward --port [LOCAL:]REMOTE [--job-id <id>] [--background]`

For later `job` commands, use the `job_id` that `run` and `submit` print, not your `--name`: on `gke_job` the two can differ. Batch jobs are tagged with the session's run automatically; `--run-id <run_id>` overrides that when your request names a different run to work in. Workloads launched with `--serve` are exempt from automatic session reaping: stop one with `job cancel --job-id <id>`, or clear a run's serving jobs with `job reap --include-serving`. Port forwarding blocks in the foreground by default; pass `--background` (or run with `&` in shell) to detach and print the PID so the command does not hang. `job artifacts` defaults to the run's artifact directory (`{{runs_home}}/<run_id>/artifacts/<job_id>/`); pass `--out-dir` to override. Each `--output <name>` of a `submit` lands there as `<dir>/<name>` and nowhere else: unlike `run`, `submit` takes no `:<local>` destination, so when you need a file in your work directory, copy it from the path `job artifacts` prints (or pass `--out-dir <work>`). It exits non-zero and names the files in `missing_outputs` when the workload never produced something it declared with `--output`, however the job's own status reads: report that the workload did not produce its result and stop, rather than continuing from whatever the artifact directory happens to hold. Only `--code` and `--recipe` reach the target by themselves: declare files the workload reads with `--input` and files it writes with `--output`; both name the file relative to the workload's working directory on the target, so pass bare names after `--`.

A recipe (`--recipe`, like `run`'s `--code`) is one local script file, copied to the target and executed there with the arguments after `--`, in the working directory that holds its `--input` files and collects its `--output` files. The runner is picked by extension: a `.sh` file runs under `bash`; any other file is a Python script. There is no recipe schema or config format: the script is the whole workload. Python scripts run under the interpreter set in compute setup (`python_interpreter` in the compute profile's `params` in the workspace's `environment.json`), or the target's `python3` if none was configured; `--interpreter <python>` overrides it for one call. Nothing activates a virtualenv -- name its `bin/python3` directly. A `.sh` recipe gets that same interpreter as `$TPU_AGENT_SUITE_PYTHON`: call it instead of a bare `python3`, and look for tools installed beside it (such as a virtualenv's commands) in its directory. For example, a `train.sh` holding `exec "$TPU_AGENT_SUITE_PYTHON" train.py "$1"` runs with `{{compute_cmd}} submit --recipe train.sh --input train.py -- <config>`; then `job wait --job-id <id> --until done`.

Session start says whether compute is set up for this run, and the message is in your context. `COMPUTE_NOT_CONFIGURED` (no usable profile) and the other `*_NOT_CONFIGURED` codes such as `STAGING_NOT_CONFIGURED` (a field asked only when first needed; `missing` names it and `fix` is the command that asks for it) are fixed with the user by following the compute setup guide, `{{setup_guide}}`. Only the main session asks the user: elsewhere, stop and report the error with its `missing` and `fix`. A compute command checks the target again first if its profile changed; a failed check lists each failure and its fix, which needs a person (credentials, cluster access, configuration), so report it to the user rather than working around it. `CLUSTER_ACCESS_DENIED` means the cluster refused both the gcloud account and application default credentials; report its `fix` to the user.

`run` holds your shell call open until the workload returns, and a shell call that hits its own timeout kills the run with it. Pass `--timeout <s>`, and if your shell tool takes a per-call timeout, set it to at least `<s>` + {{shell_headroom_s}} seconds. Keep `--timeout` at or under {{max_sync_timeout_s}}; longer work goes through `submit`.

A shared cluster may stop any job a fixed time after it starts running (`declared_duration_minutes` in `compute inspect`'s `details` when configured, or a limit the prompt or an eviction message states), counted from when the job started running (`job status` shows its `start_time`):
- Budget: everything a job does must fit inside the limit, a server's startup (often 15-30 minutes) included. Plan on about 75% of it as usable, and before starting a long phase on a server that is already up, check what is left of it: the limit less the time since its `start_time`.
- Waits: wait in `job wait` calls of `--timeout` 600 or less and run the same one again on exit {{wait_timed_out}}, never in one long blocking wait or a sleep loop, so a job the cluster stops is noticed within minutes.
- Exit {{wait_job_ended}}: the job ended first; read its `error`. If the job had run and the `error` says the cluster stopped or deactivated it, or names a time limit, it outgrew the limit: split it into shorter jobs or resume from a checkpoint rather than resubmitting it as it was. If it never started (its pod never became Ready, or Kueue would not admit it), fix that cause -- image, topology, a crash, the queue or priority -- before submitting again.
- If `job status` says Kueue preempted and requeued the job, it is waiting to run again, not lost: run the same wait again, or cancel and resubmit if what is left of the limit no longer fits the work.
