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
"""Antigravity: everything particular to it, in one package.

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
from framework.harnesses.antigravity import hooks


class Antigravity(hooks.AntigravityHooks):
    """Antigravity."""

    name = "antigravity"
    display_name = "Antigravity"
    config_dir = ".agents"
    brain_dir = "antigravity-cli"
    capabilities = base.Capabilities(
        subagents=True,
        skill_tool_limits=False,
        effort=False,
        trajectory_export=True,
        session_process_names=frozenset({"agy"}),
        run_modes=base.RunModes(
            interactive_env_var=None,
            interactive_env_values=frozenset(),
            # Antigravity reports idleness itself and wakes the agent again.
            resumes_paused_subagents_interactive=True,
            resumes_paused_subagents_headless=True,
            # From changelog 1.2.9. No flag, setting or `--print-timeout`
            # lifts it.
            headless_idle_root_timeout_s=30 * 60,
        ),
        max_event_timeout_s={},
    )

    @functools.cached_property
    def build(self) -> base.HarnessBuild:
        """How a package is built for Antigravity (`build.py`)."""
        from framework.harnesses.antigravity import build
        return build.AntigravityBuild(self)

    @functools.cached_property
    def install(self) -> base.HarnessInstall:
        """Where an install puts a build for Antigravity (`install.py`)."""
        from framework.harnesses.antigravity import install
        return install.AntigravityInstall(self)

    @functools.cached_property
    def transcripts(self) -> base.HarnessTranscripts:
        """How Antigravity exports session transcripts (`transcripts.py`)."""
        from framework.harnesses.antigravity import transcripts
        return transcripts.AntigravityTranscripts(self)
