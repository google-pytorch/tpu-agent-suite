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
"""Shared utilities for tpu-agent Stop hooks.

Centralizes stdin JSON parsing and hashed per-conversation counter state.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import tempfile
from typing import Any


def parse_hook_stdin(stream: Any = None) -> dict[str, Any]:
    """Reads hook JSON payload from stdin, returning `{}` on invalid input."""
    src = sys.stdin if stream is None else stream
    try:
        data = json.load(src)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, ValueError, OSError):
        return {}


def state_path(
    key: str,
    prefix: str,
    state_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Per-conversation hashed counter file path."""
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    base = state_dir if state_dir is not None else pathlib.Path(
        tempfile.gettempdir())
    return base / f"{prefix}-{digest}"


def read_count(path: pathlib.Path) -> int:
    """Reads an integer counter from `path`, defaulting to 0 on error."""
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return 0


def write_count(path: pathlib.Path, count: int) -> None:
    """Best-effort write of an integer counter to `path`."""
    try:
        path.write_text(str(count), encoding="utf-8")
    except OSError:
        pass
