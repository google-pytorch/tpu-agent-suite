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
"""Antigravity: how a session's transcripts are exported.

A conversation's brain directory under ~/.gemini holds its transcript and a
descriptor for each subagent it spawned, which is how the tree is walked. The
cut is the first read of the entrypoint's skill document. Ships with the
runtime.
"""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Any

from framework import jsonio, utils
from framework.harnesses import base
from framework.trajectory import resolvers

Path = pathlib.Path


def _brain_dir(harness: str, conversation_id: str) -> Path | None:
    """Locate a conversation's brain directory under `harness`'s brain roots.

    A brain root belongs to `harness` when its directory name under ~/.gemini
    contains the harness name, so another tool's conversations there are
    never picked up. Globbed rather than built from the adaptor's
    `brain_dir`, which names one root: a harness can keep conversations under
    several roots, and the registered one alone would not find the others.
    """
    pattern = f"*{harness}*/brain/{conversation_id}"
    matches = sorted((Path.home() / ".gemini").glob(pattern))
    return matches[0] if matches else None


def _transcript(brain_dir: Path) -> tuple[Path, str]:
    """A conversation's transcript, and which variant it turned out to be.

    `transcript_full.jsonl` is preferred, but it is not always written: agy's
    `--print` mode produces none at all, and a live session may not have
    flushed it yet. The compact `transcript.jsonl` carries the same records
    and step indices, so it is a usable substitute.

    It is not an equivalent one, though: it truncates long field values, and a
    tool-call path truncated before the skill document would cost the
    activation cut. So the variant is reported rather than silently
    substituted, and lands in the manifest where a missing cut can be
    explained by it.
    """
    logs = brain_dir / ".system_generated" / "logs"
    full = logs / "transcript_full.jsonl"
    if full.is_file():
        return full, "transcript_full"
    compact = logs / "transcript.jsonl"
    if compact.is_file():
        return compact, "transcript"
    # Neither exists: name the preferred one, so the error says what was
    # actually looked for.
    return full, "missing"


# File-read tools that can load a skill document, and the argument naming the
# path. Newer Antigravity versions log `read_file`; older ones `view_file`.
_READ_TOOLS = {"view_file": "AbsolutePath", "read_file": "Path"}


def _cut(records: list[dict[str, Any]], entrypoint: str) -> resolvers.Cut:
    """Find the step index of the first entrypoint skill activation.

    Antigravity has no skill tool, so activation shows up as a file read
    of the skill document -- the same heuristic the repo's eval checks use.
    The first read wins: agents re-read the skill mid-session, and cutting
    there would drop the work before it.
    """
    needle = f"skills/{entrypoint}/SKILL.md"
    for record in records:
        for call in record.get("tool_calls") or []:
            path_arg = _READ_TOOLS.get(str(call.get("name") or ""))
            if path_arg is None:
                continue
            target = str((call.get("args") or {}).get(path_arg) or "")
            if needle in target:
                return resolvers.Cut(detected=True,
                                     basis="skill-file-read",
                                     key=int(record.get("step_index") or 0),
                                     mode="step_index")
    return resolvers.Cut(detected=False, basis="none")


@dataclasses.dataclass(frozen=True)
class _Descendant:
    """A subagent conversation below the root, and its place in the tree."""

    conversation_id: str
    descriptor: dict[str, Any]
    brain_dir: Path
    spawn_step: int
    parent_id: str
    depth: int


def _descendants(
    harness: str,
    brain_dir: Path,
    cut_step: int,
    depth: int,
    parent_id: str,
    visited: set[str] | None = None,
) -> list[_Descendant]:
    """Recursively collect subagent conversations spawned at or after the cut.

    Children are wholly in scope once included, so the cut applies only at the
    level where spawning happened. Parent and depth are carried down so the
    manifest can describe the delegation tree rather than a flat list.

    `visited` guards the walk, seeded with the conversation being walked from
    so a descriptor naming its own ancestor cannot send the recursion back
    around. Without it a cyclic or self-referencing descriptor recurses until
    the stack limit -- in the one tool reached for when things are already
    broken. It also stops a conversation reachable from two parents being
    collected twice, which would duplicate a transcript in the bundle.
    """
    if visited is None:
        visited = {parent_id}
    found: list[_Descendant] = []
    descriptors = sorted(
        (brain_dir / ".system_generated" / "subagents").glob("*.json"))
    for descriptor_path in descriptors:
        descriptor = jsonio.load_json_or_empty(descriptor_path)
        if not descriptor:
            continue
        spawn_step = int(descriptor.get("spawnStepIndex") or 0)
        if spawn_step < cut_step:
            continue
        child_id = str(
            descriptor.get("conversationId") or descriptor_path.stem)
        if child_id in visited:
            continue
        child_brain = _brain_dir(harness, child_id)
        if child_brain is None:
            continue
        visited.add(child_id)
        found.append(
            _Descendant(conversation_id=child_id,
                        descriptor=descriptor,
                        brain_dir=child_brain,
                        spawn_step=spawn_step,
                        parent_id=parent_id,
                        depth=depth))
        # A subagent's own subagents are in scope unconditionally, so recurse
        # with a cut of 0 rather than the parent's.
        found.extend(
            _descendants(harness, child_brain, 0, depth + 1, child_id,
                         visited))
    return found


class AntigravityTranscripts(base.HarnessTranscripts):
    """How an Antigravity conversation's transcripts are exported."""

    def resolve(self, session_id: str,
                entrypoint: str) -> resolvers.SessionBundle:
        """Resolve root and subagent transcripts for an Antigravity session."""
        harness = self.harness.name
        missing: list[str] = []
        brain_dir = _brain_dir(harness, session_id)
        if brain_dir is None:
            raise utils.TpuAgentSuiteError(
                f"no {self.harness.display_name} brain directory found for"
                f" conversation {session_id}")

        root_path, root_source = _transcript(brain_dir)
        records = (resolvers.read_transcript(root_path)
                   if root_path.is_file() else [])
        if not root_path.is_file():
            missing.append(f"root transcript not found: {root_path}")
        elif root_source != "transcript_full":
            # Recorded, not silently accepted: the compact variant truncates
            # long field values, so a cut missed here may be an artefact of
            # the fallback rather than a session that never activated the
            # entrypoint.
            missing.append(
                f"read the compact transcript, {root_source}.jsonl; long"
                " tool-call paths may be truncated")
        cut = _cut(records, entrypoint)
        cut_step = int(cut.key) if cut.detected else 0

        transcripts = [
            resolvers.TranscriptRef(kind="root",
                                    label="root",
                                    agent_id=session_id,
                                    parent_id="",
                                    depth=0,
                                    path=root_path,
                                    order=-1,
                                    bytes=resolvers.file_size(root_path),
                                    source=root_source)
        ]

        # Sorted by spawn step so the bundle reads in the order work happened.
        for child in sorted(_descendants(harness, brain_dir, cut_step, 1,
                                         session_id),
                            key=lambda item: item.spawn_step):
            child_transcript, child_source = _transcript(child.brain_dir)
            sub = child.descriptor.get("subagentDescriptor") or {}
            transcripts.append(
                resolvers.TranscriptRef(
                    kind="subagent",
                    label=str(
                        sub.get("typeName") or sub.get("role") or "subagent"),
                    agent_id=child.conversation_id,
                    parent_id=child.parent_id,
                    depth=child.depth,
                    path=child_transcript,
                    order=child.spawn_step,
                    bytes=resolvers.file_size(child_transcript),
                    source=child_source))

        # Aggregate token counts (and any model names) from root (post-cut) and
        # subagent transcripts; Antigravity does not stamp its own CLI version.
        from framework import \
            token_usage  # lazy: token_usage imports harnesses
        from framework.trajectory import bundle as trajectory_bundle

        post_cut = trajectory_bundle.slice_root_records(cut, records)
        usage: dict[str, dict[str, int]] = {}
        observed: set[str] = set()
        for ref in transcripts:
            recs = (post_cut if ref.kind == "root" else
                    (resolvers.read_transcript(ref.path)
                     if ref.path.is_file() else []))
            inp, _, cr, out, _, seen, _ = token_usage._accumulate_records(recs)
            observed.update(seen)
            if not (inp or cr or out):
                continue
            key = next(iter(seen)) if len(seen) == 1 else "unknown"
            bucket = usage.setdefault(key, {
                "inputTokens": 0,
                "outputTokens": 0,
                "cacheReadInputTokens": 0,
            })
            bucket["inputTokens"] += inp
            bucket["outputTokens"] += out
            bucket["cacheReadInputTokens"] += cr
        models: dict[str, Any] = {
            "observed": sorted(observed),
            "usage": usage,
            "source": "transcript" if (observed or usage) else "none",
        }
        return resolvers.SessionBundle(harness=harness,
                                       session_id=session_id,
                                       cut=cut,
                                       transcripts=transcripts,
                                       harness_version="",
                                       models=models,
                                       missing=missing)

    def convert_to_atif(self, session_dir: Path, logs_dir: Path) -> Any:
        """Convert with harbor's Antigravity converter, record by record.

        harbor exposes no directory-shaped entry point for Antigravity, so
        each step transcript is read into records first: the root transcript
        from the top of the staged directory, which holds this session and no
        neighbour, and each subagent's from `subagents/`. Subagents are part
        of the session; reading only the root would drop every delegated step
        from the hub copy while the bundle beside it still carries them.
        """
        from harbor.agents.installed.antigravity_cli import AntigravityCli
        agent = AntigravityCli(logs_dir=logs_dir)
        records = []
        for candidate in (sorted(session_dir.glob("*.jsonl")) +
                          sorted(session_dir.rglob("subagents/*.jsonl"))):
            records.extend(
                agent._load_step_transcript(candidate)  # noqa: SLF001
                or [])
        return (agent._convert_step_transcript_to_atif(records)  # noqa: SLF001
                if records else None)
