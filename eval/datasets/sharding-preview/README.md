# sharding-preview

Routing cases for tpu-sharding's `start` mode (which layout or mesh to start
from, before anything is profiled) and its `trainer` workload (a training
job's mesh). The release `tpu-agent` routes only optimize asks on a running
vLLM server to tpu-sharding; these routes arrive with the version-bump PR that
releases them. The cases stay here, out of the `onboarding-routing` suite,
until then, and move back with the routes.
