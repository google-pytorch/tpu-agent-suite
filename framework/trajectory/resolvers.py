#!/usr/bin/env python3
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
"""Discovery of the transcripts belonging to one session.

Holds the types a harness's resolver returns, and dispatches to it: each
harness that supports export finds its own transcripts, in its
`transcripts.py` (`HarnessTranscripts.resolve`). Resolvers walk from the root
session rather than relying on lifecycle hooks: this runs when something has
already gone wrong, possibly the hooks themselves. They are read-only and
report what they could not find rather than raising.
"""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Any, Callable

from framework import harnesses, jsonio, utils
from framework.harnesses import base

Path = pathlib.Path
TpuAgentSuiteError = utils.TpuAgentSuiteError


@dataclasses.dataclass(frozen=True)
class Cut:
    """Where the bundle starts, and how that point was established."""

    detected: bool
    # skill-tool-use | slash-command | skill-file-read | user-consented-all |
    # none
    basis: str
    # Record index (Claude Code, Codex) or step_index (Antigravity).
    key: Any = None
    # How `key` selects records. "index" slices by position; any other value
    # names a record field compared with >=. Keeping this on the cut lets
    # slicing stay generic, so harness knowledge lives only in the resolver.
    mode: str = "index"
    # Pre-cut record positions retained at the top of an "index" slice.
    header_indices: tuple[int, ...] = ()


@dataclasses.dataclass(frozen=True)
class TranscriptRef:
    """One transcript file belonging to the session, root or subagent."""

    kind: str  # "root" | "subagent"
    label: str  # "root", or the delegate name
    agent_id: str
    parent_id: str
    depth: int
    path: Path
    order: int  # position of the launching call, for stable sorting
    bytes: int
    # Which on-disk variant this came from, where a harness keeps more than
    # one. Empty when the harness has only a single form.
    source: str = ""


@dataclasses.dataclass(frozen=True)
class SessionBundle:
    """Everything a resolver could find for one session."""

    harness: str
    session_id: str
    cut: Cut
    transcripts: list[TranscriptRef]
    harness_version: str = ""
    models: dict[str, Any] = dataclasses.field(default_factory=dict)
    missing: list[str] = dataclasses.field(default_factory=list)


def read_transcript(path: Path) -> list[dict[str, Any]]:
    """Parse a JSONL transcript, skipping lines that do not parse.

    A session killed mid-write leaves a truncated final line, so a bad line is
    expected rather than exceptional. Laxer than jsonio.read_jsonl, which it
    wraps: undecodable bytes are dropped, and a transcript that cannot be read
    at all reads as empty rather than raising, since every caller here reports
    what it could not find instead of failing.
    """
    try:
        return jsonio.read_jsonl(path, errors="ignore")
    except OSError:
        return []


def file_size(path: Path) -> int:
    """Size in bytes, 0 when the file is gone. Follows symlinks by design."""
    try:
        return path.stat().st_size
    except OSError:
        return 0


def content_text(
    content: Any, block_types: tuple[str, ...] = ("text", )) -> str:
    """Plain text from a string or a list of typed content blocks."""
    if isinstance(content, list):
        return "\n".join(
            str(block.get("text") or "") for block in content
            if isinstance(block, dict) and block.get("type") in block_types)
    return content if isinstance(content, str) else ""


def included_agents(
    agents: dict[str, dict[str, Any]],
    root_id: str,
    cut_index: int,
    spawn_order: Callable[[dict[str, Any], str, int | None], int | None],
) -> dict[str, tuple[str, int, int]]:
    """Select subagents launched at or after `cut_index`, including nested ones.

    `spawn_order(entry, parent_id, parent_order)` returns the launch record
    index when `parent_id` spawned `entry`, or None. `parent_order` is None for
    root launches and the parent's own launch order for nested spawns.
    Returns `agent_id -> (parent_id, order, depth)`.
    """
    included: dict[str, tuple[str, int, int]] = {}
    for agent_id, entry in agents.items():
        order = spawn_order(entry, root_id, None)
        if order is not None and order >= cut_index:
            included[agent_id] = (root_id, order, 1)

    changed = True
    while changed:
        changed = False
        for agent_id, entry in agents.items():
            if agent_id in included:
                continue
            for parent_id, (_, parent_order,
                            parent_depth) in list(included.items()):
                order = spawn_order(entry, parent_id, parent_order)
                if order is not None:
                    included[agent_id] = (parent_id, order, parent_depth + 1)
                    changed = True
                    break
    return included


def supported(harness: str) -> bool:
    """Whether `harness` is registered and declares `trajectory_export`.

    Harnesses that don't declare it get the "not supported" error. Adding
    support takes a `transcripts` module and the declaration; no skill
    document needs to change.
    """
    adaptor = harnesses.get(harness)
    return adaptor is not None and adaptor.capabilities.trajectory_export


def unsupported_message(harness: str) -> str:
    """The single wording for a harness with no resolver."""
    return f"exporting trajectories is not supported on {harness} at this time"


def harness_transcripts(harness: str) -> base.HarnessTranscripts:
    """The transcripts adaptor for `harness`. Raises if unsupported."""
    adaptor = harnesses.get(harness)
    found = (adaptor.transcripts if adaptor is not None
             and adaptor.capabilities.trajectory_export else None)
    if found is None:
        raise TpuAgentSuiteError(unsupported_message(harness))
    return found


def resolve_session(harness: str, session_id: str,
                    entrypoint: str) -> SessionBundle:
    """Dispatch to the resolver for `harness`, or refuse if there is none."""
    return harness_transcripts(harness).resolve(session_id, entrypoint)
