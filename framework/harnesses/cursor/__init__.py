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
"""Cursor: everything particular to it, in one package.

- `hooks`: how its hook events are handled at run time.
- `build`: the files a package is built into. Imports the build tooling,
  so it is never shipped.
- `install`: where an install puts them.

All but `hooks` are imported on first use, so hook dispatch never loads
them. There is no `transcripts` module, so Cursor doesn't declare
`trajectory_export`.
"""

from __future__ import annotations

import functools

from framework.harnesses import base
from framework.harnesses.cursor import hooks


class Cursor(hooks.CursorHooks):
    """Cursor."""

    name = "cursor"
    display_name = "Cursor"
    config_dir = ".cursor"
    # A Cursor build puts every agent into one rules file as a persona, so the
    # package has no subagents to delegate to. Cursor can still start its own
    # subagents (its `Task` tool, the `delegate` mapping), so SubagentStop
    # hooks stay registered.
    capabilities = base.Capabilities(
        subagents=False,
        skill_tool_limits=False,
        effort=False,
        trajectory_export=False,
        session_process_names=frozenset(),
        run_modes=base.RunModes(
            interactive_env_var=None,
            interactive_env_values=frozenset(),
            resumes_paused_subagents_interactive=False,
            resumes_paused_subagents_headless=False,
            headless_idle_root_timeout_s=None,
        ),
        max_event_timeout_s={},
    )

    @functools.cached_property
    def build(self) -> base.HarnessBuild:
        """How a package is built for Cursor (`build.py`)."""
        from framework.harnesses.cursor import build
        return build.CursorBuild(self)

    @functools.cached_property
    def install(self) -> base.HarnessInstall:
        """Where an install puts a build for Cursor (`install.py`)."""
        from framework.harnesses.cursor import install
        return install.CursorInstall(self)
