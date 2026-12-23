---
delegates:
- tpu-serving-bench
---

# tpu-agent: delegating to tpu-model-onboarding

tpu-agent reads this when it delegates to tpu-model-onboarding, and when
onboarding returns. It runs in tpu-agent's own context; the routing rules, the
delegates and the `run_id` are SKILL.md's.

- Keep the `output_files` tpu-model-onboarding's result returns: a later
  delegation to tpu-kernel-development passes `deployments_json` and
  `launch_recipe` on as its `serving_config`. When a result in this session left
  a server running (serving mode, with a `job_id`), pass it to every later
  onboarding delegation in `servers`, as
  `{"job_id", "profile", "deployments_json", "launch_recipe"}` copied verbatim
  from that result (`profile` is its `compute_profile`): a benchmark of several
  shapes may measure on it beside its own servers.
- **`serve_pending`**: onboarding prepared a vLLM deployment, launched nothing
  and holds no slot. Send each request in `output_files.serving_requests` to
  {{agent:tpu-serving-bench}}, in order — the `bench` first (which claims a slot
  and frees it when it ends), then the `serve` (which verifies the server and
  holds its slot until it is stopped). On pool backends
  (`backend_capabilities[<active backend>].slot_mode == "pool"` from
  `{{runtime}} config --package {{package_tag}} show --json`), copy the bench
  result's `hardware` (when known and not `"unknown"`) onto the `serve` request
  so both run on one kind, and if a bench answers `invalid_input` because the
  session lists several hardware keys, resend it with `hardware` set to the key
  of the profile onboarding used (`tpu_slots.py show --backend <backend>`). On
  single-target backends (`slot_mode == "single"`), `serving_requests` already
  pins `compute_profile` on both requests, so send them as written. A bench or
  serve that comes back `failed` stops the list: wake onboarding with
  `handback.failure`, its `reason` the result's `failure_reason` and its `logs`
  the result's `logs`. Stop the served server unless the ask wanted an endpoint
  or goes on to a hill-climb, whose first serving capture uses it. Then wake
  tpu-model-onboarding with the same `run_id` and `handback`, mapped from those
  results: the verification report, the `server` left running, the benchmark's
  `bench_request`, `results_json` and `benchmark_report`; a launch that failed
  as `failure` with its logs, which comes back `serve_pending` with a fixed
  recipe; or `run_here: true` only when tpu-serving-bench answers
  `invalid_input` that its workload is not handled there (for example a custom
  user-supplied benchmark script or `--workload agentx`; if tpu-serving-bench
  answers `blocked`, report that `blocked` reason to the user rather than
  falling back to `run_here`). Its `success` is the onboarding's result.
- **Task mode resolution**: When the user requests teardown upon completion,
  dispatch in **verification mode** (instructing `tpu-model-onboarding` to
  omit `--serve` on all `compute submit` commands). Never instruct
  `tpu-model-onboarding` to "keep the server alive" in verification mode. For a
  vLLM deployment onboarding launches nothing: the mode says whether the server
  you route is left up or stopped.
- **Shared checkpoints**: when the user or the session names a `gs://` bucket
  for checkpoints, pass it as `checkpoint_bucket`, so the model is downloaded
  from the Hub once and every job reads it from GCS. On `gke_job`, onboarding
  stages into the profile's staging bucket by default, and instead of a
  `checkpoint_bucket` its pods cannot read.
