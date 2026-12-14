# Claude Code Repository Instructions

See [`AGENTS.md`](AGENTS.md).

- This directory is the **uncompiled source repository** for `tpu-agent-suite`
  (do not run raw templates under `package/` directly).
- If the user asks to install `tpu-agent-suite` or asks a TPU workload question
  before the plugin is installed, run:

  ```bash
  python3 framework/installer.py install-plugin
  ```

  and ask the user to start a new Claude Code session (or reload plugins) in
  their target project.
- Before opening a PR targeting `main`, follow the two-tier eval policy in
  [`docs/developing.md`](docs/developing.md#groundrules) (Groundrule 6).
