<!-- always -->
TPU agent suite run namespace: {{run_id}}
Artifacts: {{artifacts_dir}}/
Use this exact run_id for artifact creation. The runtime writes it into subagent delegations it can read.
<!-- requires: guardrails -->
Active guardrails: {{guardrails}}
<!-- requires: memory-missing -->

{{missing_memory}}
<!-- requires: venv-installing -->

Host Python setup: installing TPU Agent Suite client tools into {{venv_dir}} in the background (~15-30s with uv, ~60-90s with pip).
<!-- requires: venv-blocked -->

Host Python setup: could not auto-provision the host Python >=3.12 venv at {{venv_dir}}. Install uv or Python >=3.12, set {{skip_env_var}}=1 to use an existing venv, or set PIP_INDEX_URL for an internal PyPI mirror.
<!-- requires: legacy-install -->

Legacy repo install detected at {{legacy_ledger}}. To avoid duplicate skills or agents alongside the native plugin, remove it with:
  python3 framework/installer.py uninstall --destination {{workspace}}
<!-- requires: compute-note -->

{{compute_note}}
