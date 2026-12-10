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
"""Full-roster subagent registration check.

A single delegation check (e.g. `invoked_subagent` on `tpu-knowledge-base`)
does not catch another suite subagent being silently dropped at harness startup
due to malformed YAML frontmatter or an incompatible discovery layout.

This criterion verifies the entire compiled roster (`tpu-agent-suite-build.json`
`contracts`) in the live trial container:

1. Every expected suite agent has a staged `<agent>.md` file in the active
   harness's discovery directory with a matching `name` (and on Antigravity,
   strictly valid YAML frontmatter with a non-empty `description`).
2. On Claude Code, the live `system/init` event in `/logs/agent/claude-code.txt`
   registers 100% of the expected suite agents.
3. On Antigravity, the live `init` event in `/logs/agent/antigravity-stream.jsonl`
   shows the harness booted with `invoke_subagent` available, and stderr/logs
   contain no agent parse/load failures.
4. No `"not found or not allowed to be invoked"` or `"agent type ... not found"`
   errors appear in the trial's agent logs.
"""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import yaml

try:
    from rewardkit import criterion as _criterion
except ImportError:  # unit tests without rewardkit installed
    _criterion = None

_BUILD_MANIFESTS = "/root/.tpu-agent-suite/packages/*/tpu-agent-suite-build.json"
_CLAUDE_LOG = Path("/logs/agent/claude-code.txt")
_AGY_STREAM = Path("/logs/agent/antigravity-stream.jsonl")
_AGY_ERR = Path("/logs/agent/antigravity-cli.err")
_SUPERVISOR_LOG = Path("/logs/agent/session_supervisor.log")
_CLAUDE_AGENT_DIRS = (
    Path("/workspace/.claude/agents"),
    Path("/root/.claude/agents"),
)
_AGY_AGENT_DIRS = (
    Path("/workspace/.agents/agents"),
    Path("/root/.gemini/config/agents"),
    Path("/root/.gemini/antigravity-cli/agents"),
)
_UNREACHABLE_RE = re.compile(
    r"not found or not allowed to be invoked"
    r"|agent type ['\"]?[\w:-]+['\"]? not found",
    re.IGNORECASE,
)
_PARSE_ERR_RE = re.compile(
    r"(?:failed to (?:parse|load) agent|invalid (?:agent )?frontmatter|"
    r"skipping (?:invalid )?agent|error loading agent)",
    re.IGNORECASE,
)


def expected_roster() -> set[str]:
    """All suite agents declared in the installed build manifest."""
    names: set[str] = set()
    for path in sorted(glob.glob(_BUILD_MANIFESTS)):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        names |= set((data.get("contracts") or {}).keys())
    return names


def _parse_frontmatter(md_path: Path) -> tuple[dict | None, str]:
    """Parse leading YAML frontmatter from an agent Markdown file."""
    try:
        text = md_path.read_text(encoding="utf-8")
    except OSError as exc:
        return None, f"unreadable: {exc}"
    if not text.startswith("---\n") and not text.startswith("---\r\n"):
        return None, "missing leading '---' frontmatter delimiter"
    parts = re.split(r"^---\s*$", text, maxsplit=2, flags=re.MULTILINE)
    if len(parts) < 3:
        return None, "unclosed YAML frontmatter"
    try:
        parsed = yaml.safe_load(parts[1])
    except yaml.YAMLError as exc:
        return None, f"invalid YAML: {exc}"
    if not isinstance(parsed, dict):
        return None, "frontmatter is not a YAML mapping"
    return parsed, ""


def _find_agent_dir(candidates: tuple[Path, ...]) -> Path | None:
    for directory in candidates:
        if directory.is_dir() and any(directory.glob("*.md")):
            return directory
    return None


def _check_staged_files(agent_dir: Path, expected: set[str], *,
                        strict_yaml: bool) -> list[str]:
    errors: list[str] = []
    for name in sorted(expected):
        md_path = agent_dir / f"{name}.md"
        if not md_path.is_file():
            errors.append(f"missing {md_path}")
            continue
        if not strict_yaml:
            try:
                text = md_path.read_text(encoding="utf-8")
            except OSError as exc:
                errors.append(f"{md_path.name}: unreadable: {exc}")
                continue
            if not re.search(rf"^name:\s*['\"]?{re.escape(name)}['\"]?\s*$",
                             text, re.MULTILINE):
                errors.append(
                    f"{md_path.name}: missing frontmatter name {name!r}")
            continue
        fm, err = _parse_frontmatter(md_path)
        if fm is None:
            errors.append(f"{md_path.name}: {err}")
            continue
        fm_name = str(fm.get("name") or "").strip()
        if fm_name != name:
            errors.append(
                f"{md_path.name}: frontmatter name {fm_name!r} != {name!r}")
        desc = str(fm.get("description") or "").strip()
        if not desc:
            errors.append(f"{md_path.name}: empty description")
    return errors


def _claude_registered_agents(log_path: Path) -> set[str] | None:
    """Return agents listed in Claude Code's system/init event, or None."""
    if not log_path.is_file():
        return None
    for line in log_path.read_text(encoding="utf-8",
                                   errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if (isinstance(ev, dict) and ev.get("type") == "system"
                and ev.get("subtype") == "init"
                and isinstance(ev.get("agents"), list)):
            return {
                str(a).split(":", 1)[-1]
                for a in ev["agents"] if isinstance(a, str) and a
            }
    return None


def _agy_init_event(stream_path: Path) -> dict | None:
    if not stream_path.is_file():
        return None
    for line in stream_path.read_text(encoding="utf-8",
                                      errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if isinstance(ev, dict) and ev.get("event") == "init":
            init_data = ev.get("init")
            if isinstance(init_data, dict):
                return init_data
    return None


def _check_logs_for_errors(paths: list[Path]) -> list[str]:
    findings: list[str] = []
    for path in paths:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for rx, label in ((_UNREACHABLE_RE, "unreachable"), (_PARSE_ERR_RE,
                                                             "parse-error")):
            m = rx.search(text)
            if m:
                findings.append(f"{path.name} ({label}): {m.group(0)}")
    return findings


def check_registration() -> tuple[bool, list[str]]:
    expected = expected_roster()
    if not expected:
        return False, ["no suite agents found in tpu-agent-suite-build.json"]

    issues: list[str] = []
    is_claude = _CLAUDE_LOG.is_file() or _find_agent_dir(_CLAUDE_AGENT_DIRS)
    is_agy = (_AGY_STREAM.is_file() or _AGY_ERR.is_file()
              or _find_agent_dir(_AGY_AGENT_DIRS))

    if is_claude:
        agent_dir = _find_agent_dir(_CLAUDE_AGENT_DIRS)
        if agent_dir is None:
            issues.append("Claude Code agent directory not found")
        else:
            issues.extend(
                _check_staged_files(agent_dir, expected, strict_yaml=False))
        registered = _claude_registered_agents(_CLAUDE_LOG)
        if registered is None:
            issues.append(f"no system/init agents list found in {_CLAUDE_LOG}")
        else:
            missing = sorted(expected - registered)
            if missing:
                issues.append(
                    f"Claude Code init registered {len(expected) - len(missing)}/"
                    f"{len(expected)} suite agents; missing: {missing}")
        issues.extend(_check_logs_for_errors([_CLAUDE_LOG, _SUPERVISOR_LOG]))
    elif is_agy:
        agent_dir = _find_agent_dir(_AGY_AGENT_DIRS)
        if agent_dir is None:
            issues.append("Antigravity agent directory not found")
        else:
            issues.extend(
                _check_staged_files(agent_dir, expected, strict_yaml=True))
        init_data = _agy_init_event(_AGY_STREAM)
        if init_data is None:
            issues.append(f"no init event found in {_AGY_STREAM}")
        else:
            tools = set(init_data.get("tools") or [])
            if "invoke_subagent" not in tools:
                issues.append(
                    "Antigravity init event missing invoke_subagent tool")
        issues.extend(
            _check_logs_for_errors([_AGY_ERR, _AGY_STREAM, _SUPERVISOR_LOG]))
    else:
        issues.append(
            "could not identify active harness (Claude Code or Antigravity)")

    print(f"subagent_registration: expected {len(expected)} suite agents")
    if issues:
        for issue in issues:
            print(f"  FAIL: {issue}")
        return False, issues
    print(
        f"subagent_registration: PASS ({len(expected)}/{len(expected)} agents)"
    )
    return True, []


if _criterion is not None:

    @_criterion(description=(
        "All compiled suite subagents are validly staged and registered by "
        "the harness with zero parse or not-found errors"))
    def subagent_registration(workspace: Path) -> bool:
        del workspace
        try:
            ok, _ = check_registration()
            return ok
        except Exception as exc:  # pylint: disable=broad-exception-caught
            print(f"subagent_registration: error: {type(exc).__name__}: {exc}")
            return False
