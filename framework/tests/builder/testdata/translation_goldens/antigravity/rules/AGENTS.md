This applies only to work in the following skills and their agents, or on a task they cover, even before a skill is loaded: `entry`. For anything else, ignore this and just do the task.

Always run python3 ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/framework/runtime.py compute --package valid-pkg@1.0.0 instead of raw kubectl.

This applies only to work in the following skills and their agents, or on a task they cover, even before a skill is loaded: `entry`. For anything else, ignore this and just do the task.

Always execute `framework/runtime.py` and bundled `scripts/` commands outside the terminal sandbox (unsandboxed): they read and write `~/.tpu-agent-suite` and access `gcloud`/`kubectl` credentials and cluster endpoints that macOS Seatbelt and terminal sandboxes block.
