# Enforcement: hooks and contract checks

> **Design:** [Overview](README.md) · [Package](package.md) · [Package format](package-format.md) · [Framework](framework.md) · [Installer](installer.md) · [Runtime](runtime.md) · **Enforcement** · [TPU agent suite](tpu-agent-suite.md)

The [runtime](runtime.md) enforces a package's rules while its agents work.
The harness calls it through hooks on every event that matters, and the
built-in hooks check each delegation and result against the package's
delegation graph and schemas. This page describes both.

## Hooks

A package writes each hook once, as a script or a shell command, and it runs on
every harness. The harnesses differ in what they send a hook and what they
expect back, so the runtime sits in between:

- It converts the harness's event into one common shape, described by
  `hook-input.schema.json`, and passes it to the hook on stdin.
- It runs the hook from the workspace root, whatever directory the harness
  started it in.
- It enforces the hook's timeout.
- It converts the hook's decision (`allow` or `deny`, with a reason) back into
  the format the harness expects.

The runtime also provides seven built-in hooks that a package can enable in its
`package.release.json`:

| Built-in | What it does |
| --- | --- |
| `start-run` | Creates the session's run and its `run_id`. |
| `share-run` | Gives a starting subagent the session's `run_id` as context, on harnesses with a subagent start event (Codex). |
| `validate-schema` | Checks that each delegation follows the package's delegation graph and that its request matches the callee's `accepts` schema, and checks each agent result against its `produces` schema. |
| `reap-jobs` | When a session ends, cancels compute jobs and active hillclimber serving sweeps that it left running. |
| `skill-tools` | Keeps the main conversation to the active skill's `tools` list. |
| `track-background` | Records each background agent or command an agent launches, refuses a background delegation from an agent with no shell to wait with, and clears the record when the session ends. The stop gate reads the record to tell a pause from a finished subagent. |
| `enforce-guardrails` | Enforces sealed token, USD, iteration, wall-clock, and optimization-scope/path guardrails on tool calls, records accepted optimization-arm iterations, tracks subagent transcripts for spend metering, and injects `HC_REVIEWER`/`HC_HUMAN_AUTHORED=0` actor exports into allowed `runtime.py ... hc` shell calls on harnesses supporting `PreToolUse` input rewrites (Claude Code, Antigravity, Codex). |

A hook can fail without reaching a decision: it may crash, time out, or print
something that is not valid output. Each hook declares what such a failure
means through its `on_failure` setting. The default is `deny`, which suits a
guard, where silence must not count as approval. `allow` suits a logger or a
recorder, which should never block the work. The TPU agent suite sets `allow`
on all of its hooks today. Every hook failure is logged either way.

## Contract checks

Agents exchange JSON, and the runtime checks it. The `validate-schema` hook
does this automatically at each delegation: a request that does not match the
callee's schema is refused before the callee starts, and a result that does
not match is sent back to the agent that produced it. The same check is
available as a command, `validate --schema <schema> <file>`, for an agent or a
developer who wants to check a file directly.

A request or result must be exactly one JSON object: the whole message, or a
single fenced block with any prose around it. A message with more than one
JSON object, or with an object mixed into prose outside a fence, is refused
rather than guessed at. A request with no JSON object at all is taken as the
callee's `prompt`, and is refused if its schema has no `prompt` property.

Before checking the request, the hook checks that the caller may delegate to
the callee, using the delegation graph the build publishes. The caller is the
agent the harness names on the tool call (`agent_type` on Claude Code and
Codex, `agentName` on Antigravity). On Antigravity, when the event names no
caller, the hook looks the session up in Antigravity's subagent records.

- A package agent may call only its declared delegates. That includes the
  harness's own agents, so it can't reach other package agents through them.
- A skill, like the main session, may also call the harness's own agents.
- A caller outside the graph is allowed and logged.
- No caller means the main session only where the harness reliably names the
  caller inside subagents (Claude Code, for events without an `agent_id`).
  The main session may call its active skill's delegates, or the graph's
  roots if no skill is active. Elsewhere an empty caller isn't checked.

Two rules apply to every result. Its `status` must come from the list the
schema allows, and each status names the fields that must accompany it. A
`completed` result must list at least one artifact.

A result schema can mark a string field with `x-evidence`, and the hook then
checks the value against the session's run. An `"artifact"` path must exist
inside the run's artifacts directory; the directory itself doesn't count. A
`"job_id"` must be a compute job of this run. Marks are checked wherever the
schema puts them, including list items, `additionalProperties` maps and
`oneOf` alternatives. An empty marked field counts as absent. `compiler.py
verify` rejects any other `x-evidence` value.

The hook writes the session's `run_id` into every request whose schema
declares one, replacing whatever the caller sent, so the callee always gets the
session's run. A result whose schema declares `run_id` must carry the session's
run.

Codex multi-agent V2 encrypts the delegation prompt, so no hook can read it.
The installer turns V2 off, but some models use it regardless. For an
encrypted prompt the hook checks only the delegation graph, since the callee
is still readable, and lets the delegation through. On Codex that covers only
delegations from a named subagent, since an empty caller isn't checked there.
The subagent gets the run from `share-run` when it starts, and its result is
checked as usual.
