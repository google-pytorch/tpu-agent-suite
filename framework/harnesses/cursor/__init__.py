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
them. With no `transcripts` module, exporting a trajectory is not
supported here.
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
