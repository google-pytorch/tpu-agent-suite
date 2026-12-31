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
"""Claude Code: how a session's transcripts are exported.

The root transcript is found by session id under the projects directory, and
subagent transcripts beside it. The cut is the first Skill call or slash
command activating the entrypoint. Ships with the runtime.
"""

from __future__ import annotations

import os
import pathlib
import re
from typing import Any, Iterable

from framework import jsonio, utils
from framework.harnesses import base
from framework.trajectory import resolvers

Path = pathlib.Path


def _tool_uses(record: dict[str, Any]) -> Iterable[dict[str, Any]]:
    """Yield the tool_use blocks of one transcript record."""
    content = (record.get("message") or {}).get("content")
    if not isinstance(content, list):
        return
    for block in content:
        if isinstance(block, dict) and block.get("type") == "tool_use":
            yield block


def _root_transcript(session_id: str) -> Path | None:
    """Locate the root transcript by session id.

    Globbed rather than derived from the workspace path: the project slug
    encoding is the harness's business, and a glob stays correct if it changes.

    `CLAUDE_CONFIG_DIR` moves the whole config tree, which the eval harness
    does so transcripts land under /logs; `~/.claude` then holds nothing.
    """
    config = os.environ.get("CLAUDE_CONFIG_DIR")
    projects = Path(config or Path.home() / ".claude") / "projects"
    matches = sorted(projects.glob(f"*/{session_id}.jsonl"))
    return matches[0] if matches else None


# A skill the user typed as a slash command. Claude Code expands it inline and
# records the invocation on the user record as tagged text, not as a tool call.
_COMMAND_NAME = re.compile(r"<command-name>\s*/?([^<\s]+)\s*</command-name>")


def _slash_command(record: dict[str, Any]) -> str:
    """Name of the slash command a user record carries, or "" if none.

    Claude Code writes the typed command as a plain string, but content may
    also be a block list, so text blocks are read too. Tool results are not:
    a tool that echoes a transcript (the exporter itself, for one) would
    otherwise look like an activation.
    """
    if record.get("type") != "user":
        return ""
    text = resolvers.content_text((record.get("message") or {}).get("content"))
    match = _COMMAND_NAME.search(text)
    return match.group(1) if match else ""


def _cut(records: list[dict[str, Any]], entrypoint: str) -> resolvers.Cut:
    """Find the first activation of the entrypoint skill.

    An activation is either a Skill tool call the model made or a slash
    command the user typed; both are exact records, so the cut is exact.
    The name is matched whole, so `/tpu-agent-export-trajectory` is not
    an activation of `tpu-agent`. The first activation wins: agents re-read
    the skill mid-session, and cutting there would drop the work before it.
    """
    for index, record in enumerate(records):
        if _slash_command(record) == entrypoint:
            return resolvers.Cut(detected=True,
                                 basis="slash-command",
                                 key=index)
        for block in _tool_uses(record):
            if block.get("name") != "Skill":
                continue
            if (block.get("input") or {}).get("skill") == entrypoint:
                return resolvers.Cut(detected=True,
                                     basis="skill-tool-use",
                                     key=index)
    return resolvers.Cut(detected=False, basis="none")


def _subagent_dir(root_transcript: Path, session_id: str) -> Path:
    """Durable subagent directory beside the root transcript.

    The `outputFile` paths in the transcript point into /tmp, but those are
    symlinks into this directory; going direct avoids depending on /tmp.
    """
    return root_transcript.parent / session_id / "subagents"


def _collect_agents(subagent_dir: Path) -> dict[str, dict[str, Any]]:
    """Load every subagent's metadata, keyed by agent id."""
    agents: dict[str, dict[str, Any]] = {}
    for meta_path in sorted(subagent_dir.glob("agent-*.meta.json")):
        transcript = meta_path.with_name(meta_path.name[:-len(".meta.json")] +
                                         ".jsonl")
        if not transcript.is_file():
            continue
        meta = jsonio.load_json_or_empty(meta_path)
        if not meta:
            continue
        agent_id = meta_path.name[len("agent-"):-len(".meta.json")]
        agents[agent_id] = {"meta": meta, "path": transcript}
    return agents


def _owned_tool_uses(records: list[dict[str, Any]]) -> dict[str, int]:
    """Map each tool_use id in a transcript to its record index."""
    owned: dict[str, int] = {}
    for index, record in enumerate(records):
        for block in _tool_uses(record):
            if block.get("id"):
                owned[str(block["id"])] = index
    return owned


def _included_agents(
    agents: dict[str, dict[str, Any]],
    root_tool_uses: dict[str, int],
    cut_index: int,
    root_id: str,
) -> dict[str, tuple[str, int, int]]:
    """Select subagents launched at or after the cut, including nested ones.

    An agent is in scope when the `Agent` call that launched it sits at or
    after the cut in the root, or anywhere inside an already-included agent.
    Returns agent id -> (parent id, launch order, depth), where a top-level
    agent's parent is `root_id` so the tree joins on agent ids alone.
    """
    # Index which transcript contains each tool_use id, so a nested agent can
    # be attributed to the agent that launched it rather than to the root.
    tool_uses_by_parent = {
        root_id: root_tool_uses,
        **{
            agent_id: _owned_tool_uses(resolvers.read_transcript(entry["path"]))
            for agent_id, entry in agents.items()
        },
    }

    def _order(entry: dict[str, Any], parent_id: str,
               _parent_order: int | None) -> int | None:
        tool_use_id = str(entry["meta"].get("toolUseId") or "")
        return tool_uses_by_parent.get(parent_id, {}).get(tool_use_id)

    return resolvers.included_agents(agents, root_id, cut_index, _order)


class ClaudeCodeTranscripts(base.HarnessTranscripts):
    """How a Claude Code session's transcripts are exported."""

    def resolve(self, session_id: str,
                entrypoint: str) -> resolvers.SessionBundle:
        """Resolve root and subagent transcripts for a Claude Code session."""
        missing: list[str] = []
        root_path = _root_transcript(session_id)
        if root_path is None:
            raise utils.TpuAgentSuiteError(
                f"no Claude Code transcript found for session {session_id}")

        records = resolvers.read_transcript(root_path)
        cut = _cut(records, entrypoint)
        cut_index = int(cut.key) if cut.detected else 0

        # The harness stamps its own version on transcript records, which is
        # more reliable than shelling out to `claude --version` after the fact.
        harness_version = ""
        models: dict[str, Any] = {
            "observed": [],
            "usage": {},
            "source": "none"
        }
        for record in records:
            harness_version = str(record.get("version") or harness_version)
            model = (record.get("message") or {}).get("model")
            if model and model not in models["observed"]:
                models["observed"].append(model)
                models["source"] = "transcript"
            if isinstance(record.get("modelUsage"), dict):
                models["usage"].update(record["modelUsage"])

        transcripts = [
            resolvers.TranscriptRef(kind="root",
                                    label="root",
                                    agent_id=session_id,
                                    parent_id="",
                                    depth=0,
                                    path=root_path,
                                    order=-1,
                                    bytes=resolvers.file_size(root_path))
        ]

        subagent_dir = _subagent_dir(root_path, session_id)
        if subagent_dir.is_dir():
            agents = _collect_agents(subagent_dir)
            included = _included_agents(agents, _owned_tool_uses(records),
                                        cut_index, session_id)
            # Sort by launch order so the bundle reads in the order work
            # happened.
            by_launch = sorted(included.items(), key=lambda kv: kv[1][1])
            for agent_id, (parent_id, order, depth) in by_launch:
                meta = agents[agent_id]["meta"]
                path = agents[agent_id]["path"]
                transcripts.append(
                    resolvers.TranscriptRef(
                        kind="subagent",
                        label=str(meta.get("agentType") or "subagent"),
                        agent_id=agent_id,
                        parent_id=parent_id,
                        depth=int(meta.get("spawnDepth") or depth),
                        path=path,
                        order=order,
                        bytes=resolvers.file_size(path)))
        else:
            missing.append(f"subagent directory not found: {subagent_dir}")

        return resolvers.SessionBundle(harness=self.harness.name,
                                       session_id=session_id,
                                       cut=cut,
                                       transcripts=transcripts,
                                       harness_version=harness_version,
                                       models=models,
                                       missing=missing)

    def convert_to_atif(self, session_dir: Path, logs_dir: Path) -> Any:
        """Convert the directory with harbor's Claude Code converter."""
        from harbor.agents.installed.claude_code import ClaudeCode
        agent = ClaudeCode(logs_dir=logs_dir)
        return agent._convert_events_to_trajectory(session_dir)  # noqa: SLF001
