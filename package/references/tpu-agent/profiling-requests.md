---
delegates:
- tpu-diagnostics
---

# tpu-agent: profiling requests to tpu-diagnostics

tpu-agent reads this when it delegates to tpu-diagnostics. It runs in
tpu-agent's own context; the routing rules, the delegates and the `run_id` are
SKILL.md's.

{{agent:tpu-diagnostics}} It takes a `profiling-request` JSON object, not prose --
`{"prompt": "<what the user wants to know>", "run_id": "<run_id>", "traces": [{"path": "<a profile the user has>"}]}` --
one entry in `traces` per profile, each with a `label` when the user is
comparing them (`"run A"`, `"run B"`; when passing a phased vLLM profile
directory, pass the phased root or each phase logdir `<profile_dir>/<phase>`
with `label: "<label> <phase>"`); `workload` when a script should be captured,
alone or next to `traces` for a before/after comparison; `server` -- its
`job_id` and `port`, and `serving_config` with the
`output_files.deployments_json` and `output_files.launch_recipe` paths
tpu-model-onboarding returned for that server, copied verbatim, and `image` only
when the server runs an image other than the compute profile's (one
tpu-model-onboarding did not launch, or one submitted with `--image`) -- when
the thing to profile is a deployment that is already serving, which it captures
in place and never restarts; and `fields` when the user named the metrics they
want. When the user wants the model to run faster, say in the `prompt` which
metric they care about (time to first token, or per-token latency and
throughput), so the profiler can rank bottlenecks for the right phase;
`serving_config` gives it the launch flags it traces each kernel to its source
file by. Only for a server tpu-model-onboarding did not launch, which has no
`serving_config`, say in the `prompt` how it was launched (the command, or the
file that has it). Read the returned `profiling-result`: its `status`, each
entry of its `traces` with that trace's `metrics`, `levers`, `coverage` and
`hot_ops`, and the report at `profiling_report_artifact`. A `coverage` that
leaves devices out, or shows only one device with op events, means the ranking
describes those devices alone: say so before choosing a target from it. A
`needs_input` that asks for a server restart is the user's decision, not yours:
on a preemptible cluster a restart can lose the slice.
