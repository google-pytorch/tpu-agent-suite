This applies only inside the `entry` skill or its agents, or on a task that skill covers, even before you load it. For anything else, ignore this and just do the task.

Always run python3 ~/.tpu-agent-suite/packages/valid-pkg@1.0.0/framework/runtime.py compute --package valid-pkg@1.0.0 instead of raw kubectl.

This applies only inside the `entry` skill or its agents, or on a task that skill covers, even before you load it. For anything else, ignore this and just do the task.

Always execute `framework/runtime.py` and bundled `scripts/` commands outside the terminal sandbox (unsandboxed): they read and write `~/.tpu-agent-suite` and access `gcloud`/`kubectl` credentials and cluster endpoints that macOS Seatbelt and terminal sandboxes block.
