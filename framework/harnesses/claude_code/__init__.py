# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Claude Code: everything particular to it, in one package.

- `hooks`: how its hook events are handled at run time.
- `build`: the files a package is built into. Imports the build tooling,
  so it is never shipped.
- `install`: where an install puts them.
- `transcripts`: how a session's transcripts are exported.

All but `hooks` are imported on first use, so hook dispatch never loads
them.
"""

from __future__ import annotations

import functools

from framework.harnesses import base
from framework.harnesses.claude_code import hooks


class ClaudeCode(hooks.ClaudeCodeHooks):
    """Claude Code."""

    name = "claude-code"
    display_name = "Claude Code"
    config_dir = ".claude"
    capabilities = base.Capabilities(
        subagents=True,
        skill_tool_limits=True,
        effort=True,
        trajectory_export=True,
        session_process_names=frozenset({"claude"}),
        run_modes=base.RunModes(
            # `cli` in an interactive session, `sdk-cli` in a headless one.
            interactive_env_var="CLAUDE_CODE_ENTRYPOINT",
            interactive_env_values=frozenset({"cli"}),
            resumes_paused_subagents_interactive=True,
            # Measured: in headless runs it is not woken up again.
            resumes_paused_subagents_headless=False,
            headless_idle_root_timeout_s=None,
        ),
        max_event_timeout_s={},
    )

    @functools.cached_property
    def build(self) -> base.HarnessBuild:
        """How a package is built for Claude Code (`build.py`)."""
        from framework.harnesses.claude_code import build
        return build.ClaudeCodeBuild(self)

    @functools.cached_property
    def install(self) -> base.HarnessInstall:
        """Where an install puts a build for Claude Code (`install.py`)."""
        from framework.harnesses.claude_code import install
        return install.ClaudeCodeInstall(self)

    @functools.cached_property
    def transcripts(self) -> base.HarnessTranscripts:
        """How Claude Code exports session transcripts (`transcripts.py`)."""
        from framework.harnesses.claude_code import transcripts
        return transcripts.ClaudeCodeTranscripts(self)
