# sharding-preview

Routing cases for the proposer's modes that `tpu-agent` does not route to yet:
`plan` (which layout to start from before anything is served) and `training`
(a training job's mesh). The release `tpu-agent` sends only optimize asks on a
running vLLM server to the proposer; these routes arrive with the version-bump
PR that releases them. The cases stay here, out of the `onboarding-routing`
suite, until then, and move back with the routes.
