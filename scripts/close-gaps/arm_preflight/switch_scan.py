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
"""Unused-switch scan: vllm-torchtpu env switches the hill-climb never tried.

Reads the served checkout's `src/vllm_torchtpu/envs.py` (typed `env_bool`,
`env_int`, ... entries), the switch values every recorded run set (top-level
knobs and `;`/`,` env lists), and, optionally, upstream pull request bodies
that recommend a value. Reports switches that are off by default and were
never turned on, and switches whose upstream-recommended value no run tried.
Ported from the Copilot serving optimizer (2026-11-12). Stdlib only.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterable
from typing import Any

from arm_preflight import code_gap
from arm_verdict import run_history

_TYPED_ENV_RE = re.compile(r'\benv_(bool|int|nonnegative_int|str|float)\s*\('
                           r'\s*["\']([A-Za-z0-9_]+)["\']'
                           r'(?:(?:\s*,\s*default\s*=\s*|\s*,\s*)([^,)]+))?')
_ANY_ENV_RE = re.compile(r'\benv_[a-z0-9_]+\s*\(\s*["\']([A-Za-z0-9_]+)["\']')
_ASSIGNMENT_RE = re.compile(
    r'\b(TPU_[A-Za-z0-9_]+|VLLM_TPU_[A-Za-z0-9_]+)\s*=\s*([^\s;]+)')
_FENCE_RE = re.compile(r'```.*?```', flags=re.DOTALL)
_ENABLE_SECTION_RE = re.compile(r'(?i)#+\s+How to enable.*?(?=\n#+ |\Z)',
                                flags=re.DOTALL)
_OFF_VALUES = frozenset({'', '0', 'false', 'off', 'no', 'none'})
ENVS_PY = os.path.join('src', 'vllm_torchtpu', 'envs.py')
# Knobs that hold `;`/`,`-separated env lists in recipes.
DEFAULT_EXTRA_ENV_LISTS = (
    'EXTRA_ENV_PREFILL',
    'EXTRA_ENV_DECODE',
    'EXTRA_ENV_PROXY',
    'PREFILL_EXTRA_SERVER_ENV',
    'DECODE_EXTRA_SERVER_ENV',
    'SERVER_EXTRA_ENV',
    'EXTRA_SERVER_ENV',
    'EXTRA_ENV',
)


@dataclasses.dataclass(frozen=True)
class EnvSwitch:
    name: str
    kind: str
    default: str | None


def parse_env_switches(envs_py_text: str) -> tuple[list[EnvSwitch], list[str]]:
    """Typed switches in an envs.py, and names whose entry did not parse."""
    switches, parsed = [], set()
    for m in _TYPED_ENV_RE.finditer(envs_py_text):
        kind, name, default = m.groups()
        if name in parsed:
            continue
        parsed.add(name)
        if default is not None:
            default = default.strip()
            if default in ('', '""', "''"):
                default = None
        switches.append(EnvSwitch(name=name, kind=kind, default=default))
    unparsed = []
    for m in _ANY_ENV_RE.finditer(envs_py_text):
        name = m.group(1)
        if name not in parsed and name not in unparsed:
            unparsed.append(name)
    return switches, unparsed


def _is_off(val: str | None) -> bool:
    return val is None or val.strip().strip('"\'').lower() in _OFF_VALUES


def _canonical(val: str, kind: str) -> str:
    return ('0' if _is_off(val) else '1') if kind == 'bool' else val.strip()


def used_switches(
    runs: Iterable[run_history.RunRecord], extra_env_knobs: Iterable[str] = ()
) -> dict[str, set[str]]:
    """Every switch value set across `runs` (knobs and env lists)."""
    lists = tuple(dict.fromkeys([*DEFAULT_EXTRA_ENV_LISTS, *extra_env_knobs]))
    out: dict[str, set[str]] = {}
    for run in runs:
        for k, v in run.knobs.items():
            if k not in lists:
                out.setdefault(k, set()).add(str(v))
        for env_list in lists:
            if env_list in run.knobs:
                for k, v in code_gap.parse_extra_env(
                        run.knobs[env_list]).items():
                    out.setdefault(k, set()).add(str(v))
    return out


def _in_spans(pos: int, spans: list[tuple[int, int]]) -> bool:
    return any(a <= pos <= b for a, b in spans)


def upstream_recommended(
        pr_bodies: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    """Switch assignments (TPU_*/VLLM_TPU_* = value) in pull request bodies.

    One inside a code block or a "How to enable" section counts as a
    recommendation (`in_enable_section`), which ranks first.
    """
    out: dict[str, list[dict[str, Any]]] = {}
    for pr, body in pr_bodies.items():
        spans = [(m.start(), m.end()) for m in _FENCE_RE.finditer(body)]
        spans += [(m.start(), m.end())
                  for m in _ENABLE_SECTION_RE.finditer(body)]
        for m in _ASSIGNMENT_RE.finditer(body):
            name, value = m.groups()
            value = re.sub(r'[`.,!?;]*$', '', value)
            in_enable = _in_spans(m.start(), spans)
            recs = out.setdefault(name, [])
            hit = next(
                (r for r in recs if r['pr'] == pr and r['value'] == value),
                None)
            if hit:
                hit['in_enable_section'] = hit['in_enable_section'] or in_enable
            else:
                recs.append({
                    'pr': pr,
                    'value': value,
                    'in_enable_section': in_enable
                })
    return out


def _code_reads(code_tree: str,
                switches: list[EnvSwitch]) -> dict[str, set[str]]:
    reads: dict[str, set[str]] = {}
    src = os.path.join(code_tree, 'src')
    if not os.path.isdir(src):
        return reads
    pats = {
        s.name: re.compile(r'\b' + re.escape(s.name) + r'\b')
        for s in switches
    }
    for root, _, files in os.walk(src):
        for f in files:
            if not f.endswith('.py') or f == 'envs.py':
                continue
            path = os.path.join(root, f)
            try:
                with open(path, encoding='utf-8') as fh:
                    text = fh.read()
            except (OSError, UnicodeDecodeError):
                continue
            for name, pat in pats.items():
                if pat.search(text):
                    reads.setdefault(name, set()).add(
                        os.path.relpath(path, code_tree))
    return reads


def scan(
    switches: list[EnvSwitch],
    runs_switches: dict[str, set[str]],
    pr_recs: dict[str, list[dict[str, Any]]],
    code_tree: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(never_enabled, upstream_value_differs) rows, most recommended first."""
    reads = _code_reads(code_tree, switches) if code_tree else {}
    never, differs = [], []
    for env in switches:
        seen = runs_switches.get(env.name, set())
        recs = sorted(pr_recs.get(env.name, []),
                      key=lambda r: (-r['in_enable_section'], r['pr']))
        files = sorted(reads.get(env.name, set()))
        if not _is_off(env.default) and env.default is not None:
            default = _canonical(env.default, env.kind)
            tried = {_canonical(v, env.kind) for v in seen}
            other = [
                r for r in recs
                if _canonical(str(r['value']), env.kind) not in (default,
                                                                 *tried)
            ]
            if other:
                differs.append({
                    'name':
                    env.name,
                    'kind':
                    env.kind,
                    'default':
                    env.default,
                    'status':
                    'upstream_value_differs',
                    'upstream_recommended':
                    other,
                    'files_reading_it':
                    files,
                    '_score':
                    int(any(r['in_enable_section'] for r in other)),
                })
            continue
        if any(not _is_off(v) for v in seen):
            continue
        score = (2 if any(r['in_enable_section']
                          for r in recs) else 1) if recs else 0
        never.append({
            'name': env.name,
            'kind': env.kind,
            'default': env.default,
            'status': 'never_enabled',
            'upstream_recommended': recs,
            'files_reading_it': files,
            '_score': score,
        })
    never.sort(key=lambda r: (-r['_score'], r['name']))
    differs.sort(key=lambda r: (-r['_score'], r['name']))
    return never, differs


def _format_recs(row: dict[str, Any]) -> str:
    return ', '.join(f"#{r['pr']} ({r['value']})" +
                     ('*' if r['in_enable_section'] else '')
                     for r in row['upstream_recommended']) or 'none'


def render_report(never: list[dict[str, Any]],
                  differs: list[dict[str, Any]],
                  unparsed: list[str],
                  fmt: str = 'md') -> str:
    """The scan as Markdown (or JSON with fmt='json')."""
    if fmt == 'json':
        return json.dumps(
            {
                'unparsed': unparsed,
                'never_enabled': never,
                'upstream_value_differs': differs
            },
            indent=2) + '\n'
    lines = []
    if unparsed:
        lines.append(f'Unparseable envs.py entries ({len(unparsed)}):'
                     f" {', '.join(unparsed)}\n")
    for title, rows in (('Never Enabled', never), ('Upstream Value Differs',
                                                   differs)):
        if title != 'Never Enabled' and not rows:
            continue
        lines += [
            f'### {title}', '| Switch | Status | Upstream Recs | Code Files |',
            '|---|---|---|---|'
        ]
        for row in rows:
            lines.append(f"| `{row['name']}` | {row['status']} |"
                         f" {_format_recs(row)} |"
                         f" {', '.join(row['files_reading_it']) or 'none'} |")
        lines.append('')
    return '\n'.join(lines).rstrip('\n') + '\n'


def fetch_pr_bodies(prs: list[str], repo: str) -> dict[str, str]:
    """Pull request bodies via the `gh` CLI (skipped PRs are reported)."""
    out = {}
    for pr in prs:
        try:
            res = subprocess.run(
                ['gh', 'pr', 'view', pr, '--repo', repo, '--json', 'body'],
                capture_output=True,
                text=True,
                check=True)
            out[pr] = json.loads(res.stdout)['body']
        except (subprocess.CalledProcessError, OSError, json.JSONDecodeError,
                KeyError) as e:
            print(f'switch_scan: cannot read PR {pr}: {e}', file=sys.stderr)
    return out
