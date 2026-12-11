<!-- always | note: memory files load in every session, so each block says it applies only to the package's skills, by name, since no harness knows what a package is -->
This applies only to work in the following skills and their agents, or on a task they cover, even before a skill is loaded: {{skills}}. For anything else, ignore this and just do the task.
<!-- requires: rules, antigravity -->

Always execute `framework/runtime.py` and bundled `scripts/` commands outside the terminal sandbox (unsandboxed): they read and write `~/.tpu-agent-suite` and access `gcloud`/`kubectl` credentials and cluster endpoints that macOS Seatbelt and terminal sandboxes block.
