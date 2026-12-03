# Instructions For All TPU agent suite Skills & Agents

## Source Repository vs. Installed Plugin

This checkout is the **uncompiled source repository** (`package/` contains raw
compiler templates with `{{runtime}}`, `{{script:...}}`, and `{{agent:...}}`
tokens — never read or execute raw prompts under `package/` directly as a
workflow).

If the user asks to **install** this repository, or asks a **TPU onboarding,
profiling, optimization, or hardware question** when the compiled `tpu-agent`
plugin is not active yet:

1. Build and install the native user-level plugin for the current harness (`claude-code`, `antigravity`, or `codex`):

   ```bash
   make install-plugin HARNESS=<claude-code|antigravity|codex>
   ```

2. Tell the user to reload plugins or start a new session in their target
   project so the compiled `tpu-agent` skill, subagents, and `SessionStart`
   hooks take effect (see `docs/install.md` for `uv` / Python 3.12+ and
   `gcloud` / `kubectl` prerequisites).

## CRITICAL: CONVERSATION ISOLATION

Always isolate conversations. Never reference or use dynamic context from past
harness conversations or harness infrastructure Knowledge Items.

## CRITICAL: PROTOCOL ADHERENCE

**The "Path of Least Resistance" Bias (Efficiency vs. Protocol)**: Never bypass
skill steps or subagent delegations for perceived efficiency. Follow defined
protocols strictly.

## STYLE CONSIDERATIONS

Whenever performing code changes or assessing such changes, consider the
relevant styles of the codebase.
