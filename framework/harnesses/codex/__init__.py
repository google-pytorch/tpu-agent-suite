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
"""Codex: everything particular to it, in one package.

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
from framework.harnesses.codex import hooks


class Codex(hooks.CodexHooks):
    """Codex."""

    name = "codex"
    display_name = "Codex"
    config_dir = ".codex"
    process_names = frozenset({"codex"})

    @functools.cached_property
    def build(self) -> base.HarnessBuild:
        """How a package is built for Codex (`build.py`)."""
        from framework.harnesses.codex import build
        return build.CodexBuild(self)

    @functools.cached_property
    def install(self) -> base.HarnessInstall:
        """Where an install puts a build for Codex (`install.py`)."""
        from framework.harnesses.codex import install
        return install.CodexInstall(self)

    @functools.cached_property
    def transcripts(self) -> base.HarnessTranscripts:
        """How Codex exports session transcripts (`transcripts.py`)."""
        from framework.harnesses.codex import transcripts
        return transcripts.CodexTranscripts(self)
