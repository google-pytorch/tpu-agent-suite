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
"""The interface every harness adaptor implements.

An adaptor holds what is particular to one harness: its identity, what it
can do (`Harness.capabilities`, a `Capabilities`), which block of
`tool-mappings.json` and `event-mappings.json` it reads, the inbound,
dispatch, and outbound sides of a hook call, how a package is built for it
(`Harness.build`, a `HarnessBuild`), where an install puts it
(`Harness.install`, a `HarnessInstall`), and how a session's transcripts are
exported (`Harness.transcripts`, a `HarnessTranscripts`). Ships with the
runtime; imports no build tooling.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import sys
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from framework import utils

if TYPE_CHECKING:
    from framework.trajectory import resolvers


@dataclasses.dataclass(frozen=True)
class HookReply:
    """A hook's canonical verdict, ready for an adaptor to render.

    The fields are what the hook returned, except that the runtime has
    canonicalised `event` and filled `context` from a bare `run_id`.
    """

    event: str
    hook_name: str
    decision: str
    reason: str
    followup_message: str | None
    message: str | None
    context: str | None
    updated_args: Any

    @classmethod
    def allow(
        cls,
        event: str,
        hook_name: str,
        *,
        context: str | None = None,
    ) -> HookReply:
        """An empty `allow` verdict, optionally carrying `context`."""
        return cls(
            event=event,
            hook_name=hook_name,
            decision="allow",
            reason="",
            followup_message=None,
            message=None,
            context=context,
            updated_args=None,
        )

    @property
    def is_deny(self) -> bool:
        """Whether the hook refused (`decision` is `deny`)."""
        return self.decision == "deny"

    @property
    def effective_reason(self) -> str:
        """The follow-up message, else the reason, else a default naming the hook."""
        return (self.followup_message or self.reason
                or f"Denied by hook {self.hook_name}")


@dataclasses.dataclass(frozen=True)
class DispatchContext:
    """What `before_dispatch` and `after_dispatch` see of a hook invocation."""

    event: str
    canonical_event: str
    normalized_event: dict[str, Any]
    hook_name: str
    package: str
    session_id: str


HANDBACK_ASSUMED_SKIP = (
    "auto mode, but the transcript could not show whether the subagent was "
    "given the hand-back tool; this native stop is taken as a turn boundary "
    "and its result is not checked")


@dataclasses.dataclass(frozen=True)
class RunModes:
    """How a harness behaves in headless vs. interactive runs.

    Behaviour that isn't known is declared as False or None.
    """

    # Env var that is set to one of `interactive_env_values` in an
    # interactive session. None if the harness has no such variable, in
    # which case every run is treated as headless.
    interactive_env_var: str | None
    interactive_env_values: frozenset[str]
    # Whether a subagent that stopped with background work still running is
    # woken up again when that work finishes.
    resumes_paused_subagents_interactive: bool
    resumes_paused_subagents_headless: bool
    # Seconds a headless run lets the root agent sit idle before ending the
    # run. None if there is no limit.
    headless_idle_root_timeout_s: int | None

    def resumes_paused_subagents(self) -> bool:
        """Whether a subagent that stopped with work running is woken again.

        Depends on whether this run is interactive, which
        `interactive_env_var` tells.
        """
        env_value = (os.environ.get(self.interactive_env_var)
                     if self.interactive_env_var else None)
        if env_value in self.interactive_env_values:
            return self.resumes_paused_subagents_interactive
        return self.resumes_paused_subagents_headless


@dataclasses.dataclass(frozen=True)
class Capabilities:
    """What a harness can do. Each adaptor declares one."""

    # The `tools` list in a skill's frontmatter is enforced.
    skill_tool_limits: bool
    # The harness honours `effort` in an agent's frontmatter.
    effort: bool
    # A session's trajectory can be exported. Needs `Harness.transcripts`.
    trajectory_export: bool
    # Executable names of the harness process that runs a session. At session
    # start the run is leased to that process, and once it is gone (a crash
    # or an interrupt) the run's compute jobs are cancelled. Must be non-empty.
    session_process_names: frozenset[str]
    run_modes: RunModes
    # The longest a hook may run, in seconds, for each canonical event. An
    # event that is not listed has no limit.
    max_event_timeout_s: Mapping[str, int]


class Harness:
    """One harness's identity, mapping-table access, and runtime hook behaviour."""

    name: str
    display_name: str
    config_dir: str  # e.g. `.claude`, under the workspace and under `~`
    # What this harness can do. Each adaptor sets its own.
    capabilities: Capabilities

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{type(self).__name__}({self.name!r})"

    @property
    def build(self) -> HarnessBuild:
        """How a package is built for this harness (its `build.py`).

        Adaptors import the module on first use: hook dispatch loads the
        registry on every tool call, and distributions do not ship it.
        """
        raise NotImplementedError(f"{self.name}: build")

    @property
    def install(self) -> HarnessInstall:
        """Where an install puts this harness's files (its `install.py`).

        Imported on first use, so hook dispatch never loads it.
        """
        raise NotImplementedError(f"{self.name}: install")

    @property
    def transcripts(self) -> HarnessTranscripts | None:
        """How a session's transcripts are exported (its `transcripts.py`).

        None if the harness doesn't declare `trajectory_export`. Imported
        on first use, so hook dispatch never loads it.
        """
        return None

    def mapping_block(self, harnesses: dict[str, Any]) -> dict[str, Any]:
        """This harness's block of one entry's `harnesses` object, or `{}`."""
        return harnesses.get(self.name) or {}

    def event_mapping(self, canonical_event: str) -> dict[str, Any]:
        """This harness's block of `canonical_event` in `event-mappings.json`."""
        return self.mapping_block(utils.get_event_mappings().get(
            canonical_event, {}).get("harnesses", {}))

    def handback_mapping(self) -> dict[str, Any] | None:
        """The validated `handback` block of `SubagentStop`, or None."""
        handback = self.event_mapping("SubagentStop").get("handback")
        if (isinstance(handback, dict) and handback.get("event_name")
                and handback.get("matcher")):
            return handback
        return None

    # Runtime: inbound.

    # Whether a SubagentStop without a subagent name is logged to stderr.
    # True when nameless stops come from internal helper agents; False when
    # root-session turns share the same native Stop event and fire routinely.
    report_nameless_stop: bool = True

    # Whether an empty `caller` always means the main session. If not, the
    # graph check can't treat an empty caller as the main session.
    caller_field_verified: bool = False

    def parent_session_id(self, session_id: str) -> str | None:
        """The parent session ID of a subagent session, if the harness links them."""
        return None

    def canonical_event(self, event: str, raw_payload: dict[str, Any]) -> str:
        """The canonical event name for inbound `event` and `raw_payload`."""
        del raw_payload
        event_mappings = utils.get_event_mappings()
        if event in event_mappings:
            return event
        for canonical, entry in event_mappings.items():
            if event == self.mapping_block(entry.get("harnesses",
                                                     {})).get("event_name"):
                return canonical
        return event

    def resolve_subagent(self,
                         session_id: str,
                         transcript_path: str = "") -> str | None:
        """The subagent name for a session when the payload omits it, or None."""
        del session_id, transcript_path
        return None

    def complete_subagent_stop(
        self,
        subagent: str,
        output: Any,
        *,
        session_id: str = "",
        transcript_path: str = "",
    ) -> tuple[str, Any]:
        """Fill in subagent metadata absent from the raw SubagentStop payload."""
        del session_id, transcript_path
        return subagent, output

    def subagent_was_cut_short(self, event_payload: dict[str, Any]) -> bool:
        """Whether `event_payload` describes a subagent halted before finishing."""
        del event_payload
        return False

    def handback_skip_reason(self, event_payload: dict[str,
                                                       Any]) -> str | None:
        """Skip reason when a native SubagentStop is covered by a hand-back tool."""
        del event_payload
        return None

    def is_session_over(self, event_payload: dict[str, Any]) -> bool:
        """Whether `event_payload` marks the actual end of the root session."""
        return event_payload.get("event") == "SessionEnd"

    def is_encrypted_delegation(self, prompt: Any) -> bool:
        """Whether a `delegate` prompt was encrypted by the harness before PreToolUse."""
        del prompt
        return False

    def rewrite_delegate_prompt(self, raw_args: dict[str, Any],
                                prompt: str) -> dict[str, Any] | None:
        """`raw_args` of a `delegate` call with its prompt set to `prompt`.

        The prompt is the first non-empty field `tool-mappings.json` names for
        it. None if the call carries no prompt this can rewrite.
        """
        spec = self.mapping_block(utils.get_tool_mappings().get(
            "delegate", {}).get("harnesses", {})).get("args",
                                                      {}).get("prompt", [])
        for path in [spec] if isinstance(spec, str) else spec:
            value = utils.extract_by_path(raw_args, path)
            if not isinstance(value, str) or not value.strip():
                continue
            head, _, leaf = path.rpartition(".")
            if not head:
                return {**raw_args, leaf: prompt}
            container = raw_args.get(head)
            if (isinstance(container, list) and container
                    and isinstance(container[0], dict)):
                return {
                    **raw_args, head: [{
                        **container[0], leaf: prompt
                    }, *container[1:]]
                }
            if isinstance(container, dict):
                return {**raw_args, head: {**container, leaf: prompt}}
        return None

    def normalize_tool_args(
        self,
        canonical_tool: str,
        normalized_args: dict[str, Any],
        raw_args: dict[str, Any],
    ) -> None:
        """Populate harness-specific canonical tool args absent from `tool-mappings.json`."""
        del canonical_tool, normalized_args, raw_args

    # Runtime: dispatch lifecycle.

    def before_dispatch(self, ctx: DispatchContext) -> HookReply | None:
        """A canonical reply to render without running the hook, or None."""
        del ctx
        return None

    def after_dispatch(self, ctx: DispatchContext,
                       canonical_result: dict[str, Any]) -> None:
        """Record any per-turn state after the hook action has produced its verdict."""
        del ctx, canonical_result

    # Runtime: outbound.

    # Whether the hook's `message` is announced on stderr before the reply.
    # True for harnesses whose reply has no field for it; Claude Code and Codex
    # carry it as `systemMessage` in the reply instead.
    message_on_stderr: bool = False

    def render_reply(self, reply: HookReply) -> dict[str, Any]:
        """Render a hook's canonical verdict in this harness's native shape.

        Announces `message` if the harness wants it on stderr, then
        dispatches on the event to one `reply_*` method. Adaptors override
        those methods, not this one.
        """
        if self.message_on_stderr and reply.message:
            print(f"[{reply.hook_name}] {reply.message}", file=sys.stderr)
        if reply.event == "PreToolUse":
            return self.reply_pre_tool_use(reply)
        if reply.event == "PostToolUse":
            return self.reply_post_tool_use(reply)
        if reply.event == "SubagentStop":
            return self.reply_subagent_stop(reply)
        if reply.event == "SubagentStart":
            return self.reply_subagent_start(reply)
        if reply.event == "SessionStart":
            return self.reply_session_start(reply)
        if reply.event == "Stop":
            return self.reply_stop(reply)
        if reply.event == "SessionEnd":
            return self.reply_session_end(reply)
        return self.reply_unknown_event(reply)

    def reply_pre_tool_use(self, reply: HookReply) -> dict[str, Any]:
        """The reply before a tool runs: allow or refuse the call.

        May forward `updated_args` (when set) as the call's rewritten
        arguments, where the harness supports it.
        """
        raise NotImplementedError(f"{self.name}: PreToolUse")

    def reply_post_tool_use(self, reply: HookReply) -> dict[str, Any]:
        """The reply after a tool ran: flag a refusal or add `context`."""
        raise NotImplementedError(f"{self.name}: PostToolUse")

    def reply_subagent_stop(self, reply: HookReply) -> dict[str, Any]:
        """The reply as a subagent finishes: let it stop or send it back."""
        raise NotImplementedError(f"{self.name}: SubagentStop")

    def reply_subagent_start(self, reply: HookReply) -> dict[str, Any]:
        """The reply as a subagent starts. Empty unless the harness has it."""
        del reply
        return {}

    def reply_session_start(self, reply: HookReply) -> dict[str, Any]:
        """The reply as a session starts: inject `context` or refuse it."""
        raise NotImplementedError(f"{self.name}: SessionStart")

    def reply_stop(self, reply: HookReply) -> dict[str, Any]:
        """The reply as the agent stops: allow it, or block on retry or deny."""
        raise NotImplementedError(f"{self.name}: Stop")

    def reply_session_end(self, reply: HookReply) -> dict[str, Any]:
        """The reply as a session ends."""
        raise NotImplementedError(f"{self.name}: SessionEnd")

    def reply_unknown_event(self, reply: HookReply) -> dict[str, Any]:
        """The reply to an event `render_reply` does not name.

        Reachable: a native event name the mapping tables do not know
        passes through canonicalisation unchanged. Each harness answers
        as it did before the adaptors; refusing instead is a behaviour
        change left for its own PR.
        """
        raise NotImplementedError(f"{self.name}: {reply.event}")


class HarnessBuild:
    """How a package is built for one harness; each `build.py` subclasses it.

    The compiler's harness-agnostic steps (loading and checking the package,
    the contracts, hook commands, assets) ask this for everything that
    differs by harness. Subclasses import the build tooling, so they are
    reached only through `Harness.build` and never shipped.
    """

    # Tools the skill-tools hook always allows, whatever a skill's `tools`
    # list says. Only used where the harness has `skill_tool_limits`. Named
    # as the hook sees them: portable names for mapped tools, native names
    # otherwise.
    skill_always_allowed_tools: tuple[str, ...] = ()

    # What `{{built-in:ask_user_question}}` renders to; None for a harness
    # with no tool for it, where the token becomes the plain instruction.
    ask_user_question_tool: str | None = None

    def __init__(self, harness: Harness) -> None:
        self.harness = harness

    def tool_map(self) -> dict[str, list[str]]:
        """Each portable tool's native names, from `tool-mappings.json`.

        That table is the single source of truth for tool vocabulary across
        both runtime hook interception and the agent files a build writes.
        `delegate` is left out: `delegation_tool` answers for it.
        """
        tool_map: dict[str, list[str]] = {}
        for canonical_name, spec in utils.get_tool_mappings().items():
            if canonical_name == "delegate" or not isinstance(spec, dict):
                continue
            tools = self.harness.mapping_block(spec.get("harnesses")
                                               or {}).get("tools")
            if tools:
                tool_map[canonical_name] = list(tools)
        return tool_map

    @property
    def delegation_tool(self) -> str:
        """The tool call that performs a delegation.

        Read from the `delegate` entry of `tool-mappings.json`, which the
        runtime matches hook events against: deriving the compiler's answer
        from it keeps one registry. Empty when the harness has no entry,
        which fails any build that delegates.
        """
        blocks = ((utils.get_tool_mappings() or {}).get("delegate")
                  or {}).get("harnesses") or {}
        names = self.harness.mapping_block(blocks).get("tools") or []
        return names[0] if names else ""

    def emulates_matcher(self, harness_event: str) -> bool:
        """Whether the runtime filters `harness_event` by matcher itself.

        True where the harness offers no native matcher, so the hook command
        carries one for dispatch to apply.
        """
        del harness_event
        return False

    def hook_group(self, harness_event: str, matcher: str,
                   entry: dict[str, Any]) -> dict[str, Any]:
        """The hook-config item registering command `entry` on `harness_event`.

        By default a matcher group: `{"matcher": ..., "hooks": [entry]}`.
        """
        del harness_event
        return {"matcher": matcher, "hooks": [entry]}

    def translate(
        self,
        package_dir: pathlib.Path,
        output: pathlib.Path,
        manifest: dict[str, Any],
        target: dict[str, Any],
        include_internal: bool = False,
    ) -> None:
        """Write the package's agents, skills, MCP and hook config to `output`.

        The harness-agnostic rest of a build (install plan, runtime, assets,
        build metadata) is written around this by `translators.translate`.
        """
        raise NotImplementedError(f"{self.harness.name}: translate")


@dataclasses.dataclass(frozen=True)
class HarnessLimits:
    """Limits the compiler enforces, which a harness's own settings must allow.

    Handed to `HarnessInstall.spec` by the build, so an install module needs
    no build tooling to state them.
    """

    max_delegation_depth: int
    max_concurrent_delegates: int
    shell_timeout_ms: int


def skill_copies(skill_names: Sequence[str], source_root: str,
                 destination_root: str) -> list[dict[str, str]]:
    """One install copy rule per shipped skill."""
    return [{
        "source": f"{source_root}/{name}",
        "destination": f"{destination_root}/{name}",
    } for name in skill_names]


class HarnessInstall:
    """Where an install puts one harness's files; `install.py` subclasses it.

    The build asks it for the harness's part of the install plan (`spec`,
    `add_hook_settings`); the installer, which runs the plan, asks it what to
    adjust on the target machine. Ships with the runtime, so subclasses
    import no build tooling.
    """

    # Whether a JSON merge declared into `settings.local.json` is written to
    # `settings.json` beside it, for project and user scope alike.
    merges_into_settings_json: bool = False

    # Whether the user must grant the harness access to the central store
    # (~/.tpu-agent-suite) by hand, permanently, when first asked. False when
    # the installed config pre-authorizes it.
    needs_store_grant: bool = False

    # Where the harness reads user-global memory, relative to $HOME, keyed by
    # the project-scope memory file it replaces. A user-scope install's
    # destination is $HOME, but harnesses walk project memory from the
    # repository root down to the cwd, so a block left in $HOME (~/CLAUDE.md,
    # ~/AGENTS.md) reaches only a session started in $HOME itself.
    user_memory_paths: dict[str, str] = {}

    def __init__(self, harness: Harness) -> None:
        self.harness = harness

    def spec(
        self,
        skill_names: Sequence[str],
        package_name: str,
        limits: HarnessLimits,
    ) -> dict[str, Any]:
        """The harness's part of the install plan.

        `version_command`, optional `memory_file`, `copies` (one rule per
        skill in `skill_names` among them), `hook_copies`, `json_merges` and
        `toml_sets`. Workspace-relative; the build adds the payload.
        """
        raise NotImplementedError(f"{self.harness.name}: spec")

    def add_hook_settings(self, json_merges: list[dict[str, Any]],
                          toml_sets: list[dict[str, Any]],
                          hooks_config: dict[str, Any]) -> None:
        """Add the config a package with hooks needs to the plan's merges.

        `hooks_config` is the package's hook config for this harness. Adds
        nothing by default: the harness reads the copied hook files as is.
        """
        del json_merges, toml_sets, hooks_config

    def config_merge_path(self, declared_path: str) -> str:
        """The file a JSON merge declared for `declared_path` is written to."""
        path = pathlib.Path(declared_path)
        if self.merges_into_settings_json and path.name in (
                "settings.local.json", "settings.json"):
            return str(path.with_name("settings.json"))
        return declared_path

    def user_scope_roots(self, home: pathlib.Path) -> dict[str, str]:
        """Where a user-scope install moves each workspace config root.

        Keyed by the first component of a workspace path (`.agents`), valued
        by the path relative to `home` the harness reads at user scope. Raises
        when the harness reads its user config from somewhere an install
        cannot write, so the install stops before it changes anything.
        """
        del home
        return {}


class HarnessTranscripts:
    """How a harness's transcripts are exported; `transcripts.py` subclasses it.

    Finds the transcripts of one session (`resolve`) and converts a staged
    copy to ATIF for the Harbor hub (`convert_to_atif`). The bundle, its
    manifest and both uploads are the same for every harness and live in
    `framework/trajectory/`. Ships with the runtime.
    """

    def __init__(self, harness: Harness) -> None:
        self.harness = harness

    def resolve(self, session_id: str,
                entrypoint: str) -> resolvers.SessionBundle:
        """The root and subagent transcripts of `session_id`.

        Cut at the first activation of the `entrypoint` skill.
        Read-only; reports what it could not find in the bundle's `missing`
        rather than raising, except when the session itself is not found.
        """
        raise NotImplementedError(f"{self.harness.name}: resolve")

    def convert_to_atif(self, session_dir: pathlib.Path,
                        logs_dir: pathlib.Path) -> Any:
        """Convert a staged session directory with harbor's own converter.

        `session_dir` holds this session's root transcript and a
        `subagents/` directory (`bundle.stage_session_dir`). Returns harbor's
        trajectory, or None when nothing could be read. Implementations import
        harbor here, never at module import, so an environment without it
        still reaches the bucket export.
        """
        raise NotImplementedError(f"{self.harness.name}: convert_to_atif")
