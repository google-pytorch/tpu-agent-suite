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
"""Serving changes another agent proposes, vetted like the detectors' own.

A caller (the hill-climb's gap triage) can hand propose.py serving changes it
argues for: env vars, vLLM flags, a TP / DP / EP / PP / DCP / PCP layout. Each
becomes a `composer.Candidate` only after the checks the proposer's own
candidates pass before they reach a server:

- the layout is one of the meshes `oss_meshes.enumerate_oss_meshes` evaluated
  for this model, slice, image and accelerator, and none of its rules refuses
  it: head divisibility, weight fit (`hbm`), the structural kernel constraints
  (`legality`) and the failures recorded on this image (`recorded_failure`);
- a layout on an axis never served on torch_tpu takes the one exploratory slot
  (`MAX_UNVERIFIED_CANDIDATES`), and only when the proposer's own layouts left
  it free;
- the outcome-backed guardrails (`guardrails.apply`, built-in and extension)
  keep its knob changes;
- then, in propose.py, the same path as every candidate: dedup against the
  others, the serving image's knobs (`--knobs-present`), `gates.check` and the
  ranking. A hypothesis that matches one of the proposer's candidates is merged
  into it.

Nothing is chosen by a model: a lever is parsed by fixed rules, and one these
rules cannot read is refused as `not_a_serving_change`.
"""

from __future__ import annotations

import dataclasses
import json
import re
import shlex
from collections.abc import Mapping, Sequence
from typing import Any

import deployment
import oss_meshes
from serving_analysis import composer
from serving_analysis import context as context_lib
from serving_analysis import findings as findings_lib
from serving_analysis import gates, guardrails, knobs

# vLLM flags that set a mesh axis, and the axis each sets.
_AXIS_FLAGS = {
    oss_meshes.FLAG_TP: 'tp',
    oss_meshes.FLAG_DP: 'dp',
    oss_meshes.FLAG_PP: 'pp',
    oss_meshes.FLAG_DCP: 'dcp',
    oss_meshes.FLAG_PCP: 'pcp',
}
_AXES = ('tp', 'dp', 'ep', 'pp', 'dcp', 'pcp')
_ENV_RE = re.compile(r'^[A-Z][A-Z0-9_]*=.*$', re.S)
_FLAG_RE = re.compile(r'^--[a-z0-9][a-z0-9-]*(=\S*)?$')
_BACKTICKS_RE = re.compile(r'`([^`]+)`')
# A setting the lever takes away: "drop `--flag`", "without `NAME=1`".
_REMOVE_RE = re.compile(
    r'\b(?:drop|remove|disable|unset|omit|without|turn(?:ing)? off)\s+'
    r'(?:the\s+)?`((?:--)?[A-Za-z0-9_-]+)[^`]*`', re.I)
# A comma before the next `NAME=` or `--flag` separates two settings.
_NEXT_SETTING_RE = re.compile(r',(?=[A-Z][A-Z0-9_]*=|--[a-z0-9])')
# `--flag ` / `--flag=` right before an unquoted JSON object or array.
_JSON_FLAG_START_RE = re.compile(
    r'(?<![\w-])--[a-z0-9][a-z0-9-]*(?:=|\s+)(?=[{\[])')
_JSON = json.JSONDecoder()
_JSON_HOLD = '@@json{}@@'
_JSON_HOLD_RE = re.compile(r'@@json(\d+)@@')
# Rules whose refusal is about the model and slice, not a recorded failure.
_OWN_RULES = ('head_divisibility', 'hbm')


@dataclasses.dataclass
class Hypothesis:
    """One request entry, normalized."""

    source: str
    id: str
    rationale: str = ''
    evidence: list[str] = dataclasses.field(default_factory=list)
    phase: str | None = None
    expected_gain_pct: float | None = None
    env: dict[str, str] = dataclasses.field(default_factory=dict)
    vllm_args: list[str] = dataclasses.field(default_factory=list)
    axes: dict[str, int] = dataclasses.field(default_factory=dict)
    max_num_seqs: int | None = None
    remove: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Vetted:
    """A hypothesis that passed this module's checks, as a candidate."""

    hypothesis: Hypothesis
    candidate: composer.Candidate
    warnings: list[str] = dataclasses.field(default_factory=list)


def parse_lever(lever: str) -> tuple[dict[str, str], list[str]] | None:
    """(env, vllm_args) from a lever written as settings, or None.

    The settings are the backticked spans when the lever has any (prose around
    them is ignored), else the whole lever. Each token must be `NAME=value`
    (an env var: upper case), `--flag`, `--flag=value` or `--flag value`;
    whitespace and semicolons separate, and shell quotes group (so
    `LIBTPU_INIT_ARGS='--xla_a=1 --xla_b=2'` is one env var). A comma
    separates only where the next setting starts (`A=1,B=2`, `A=4,8,B=1`);
    inside a value it stays (`TPU_TOKEN_BUCKET_EXTRA=4,8`). A flag's
    unquoted JSON value (`--compilation-config {"compile_sizes":[1,2]}`) is
    kept whole. Anything else is not a serving change.
    """
    spans = _BACKTICKS_RE.findall(lever or '')
    text, json_values = _hold_json_values(' '.join(spans) if spans else (
        lever or ''))
    lex = shlex.shlex(text, posix=True)
    lex.whitespace += ';'
    lex.whitespace_split = True
    try:
        raw = [t for t in lex if t]
    except ValueError:  # An unbalanced quote.
        return None
    tokens = [
        p for t in raw for p in _NEXT_SETTING_RE.split(t.strip(',')) if p
    ]
    if not tokens:
        return None
    env: dict[str, str] = {}
    args: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if _ENV_RE.match(t):
            k, v = t.split('=', 1)
            env[k] = v
        elif _FLAG_RE.match(t):
            args.append(t)
            nxt = tokens[i + 1] if i + 1 < len(tokens) else None
            if ('=' not in t and nxt is not None and not nxt.startswith('--')
                    and not _ENV_RE.match(nxt)):
                args.append(nxt)
                i += 1
        else:
            return None
        i += 1
    if json_values:
        env = {k: _put_json_back(v, json_values) for k, v in env.items()}
        args = [_put_json_back(a, json_values) for a in args]
    return env, [_compact_json(a) for a in args]


def _compact_json(arg: str) -> str:
    """A JSON flag value written with no whitespace: deployment.py reads a
    value with whitespace as a note and drops it from the launch recipe."""
    flag, eq, value = arg.partition('=') if arg.startswith('--') else ('', '',
                                                                       arg)
    if value[:1] not in ('{', '['):
        return arg
    try:
        value = json.dumps(json.loads(value),
                           separators=(',', ':'),
                           ensure_ascii=False)
    except ValueError:
        return arg
    return flag + eq + value


def _hold_json_values(text: str) -> tuple[str, list[str]]:
    """`text` with each flag's unquoted JSON value swapped for a placeholder
    (no spaces or commas, so the lexer leaves it whole), and the values.

    A value is the JSON a decoder reads from the `{` or `[` after
    `--flag ` or `--flag=`, so several JSON flags in one span each keep
    their own. A quoted value is the lexer's to group; text that does not
    decode is left as it is.
    """
    out: list[str] = []
    values: list[str] = []
    pos = 0
    for m in _JSON_FLAG_START_RE.finditer(text):
        start = m.end()
        if start < pos:
            continue
        try:
            _, end = _JSON.raw_decode(text, start)
        except ValueError:
            continue
        out.append(text[pos:start])
        out.append(_JSON_HOLD.format(len(values)))
        values.append(text[start:end])
        pos = end
    out.append(text[pos:])
    return ''.join(out), values


def _put_json_back(token: str, values: list[str]) -> str:
    return _JSON_HOLD_RE.sub(lambda m: values[int(m.group(1))], token)


def _split_args(args: Sequence[str]) -> tuple[dict[str, str], list[str]]:
    """({flag: value}, bare flags) from a vLLM argv fragment."""
    values: dict[str, str] = {}
    bare: list[str] = []
    i, args = 0, [str(a) for a in args]
    while i < len(args):
        a = args[i]
        if '=' in a:
            k, v = a.split('=', 1)
            values[k] = v
        elif i + 1 < len(args) and not args[i + 1].startswith('--'):
            values[a] = args[i + 1]
            i += 1
        else:
            bare.append(a)
        i += 1
    return values, bare


_TRUE = ('', 'true', '1', 'yes', 'on')


def baseline_axes(bench: Mapping[str, Any]) -> dict[str, int]:
    """The served layout: `tp` / `dp` and every other axis its `vllm_args` set.

    Expert parallelism spans tp x pcp x dp when on (`Mesh.ep`), so an EP
    baseline is not mistaken for the same layout without EP.
    """
    values, bare = _split_args(bench.get('vllm_args') or ())
    ax = {'tp': int(bench.get('tp') or 1), 'dp': int(bench.get('dp') or 1)}
    for flag, axis in _AXIS_FLAGS.items():
        if axis in ('tp', 'dp'):
            continue
        v = bench.get(axis) or values.get(flag)
        try:
            ax[axis] = int(v) if v not in (None, '') else 1
        except (TypeError, ValueError):
            ax[axis] = 1
    ep_on = (oss_meshes.FLAG_EP in bare
             or str(values.get(oss_meshes.FLAG_EP, 'false')).lower() in _TRUE)
    ax['ep'] = (ax['tp'] * ax['pcp'] *
                ax['dp'] if ep_on or int(bench.get('ep') or 1) > 1 else 1)
    return ax


def normalize(entry: Mapping[str, Any]) -> Hypothesis | str:
    """A `Hypothesis` from one request entry, or why it is not one."""
    h = Hypothesis(source=str(entry.get('source') or ''),
                   id=str(entry.get('id') or ''),
                   rationale=str(entry.get('rationale') or ''),
                   evidence=[str(e) for e in entry.get('evidence') or []],
                   phase=entry.get('phase'),
                   expected_gain_pct=entry.get('expected_gain_pct'))
    if 'serving_change' in entry:
        sc = entry.get('serving_change') or {}
        env = {str(k): str(v) for k, v in (sc.get('env') or {}).items()}
        args = [str(a) for a in sc.get('vllm_args') or []]
        h.axes = {a: int(sc[a]) for a in _AXES if sc.get(a) is not None}
        if sc.get('max_num_seqs') is not None:
            h.max_num_seqs = int(sc['max_num_seqs'])
    else:
        lever = str(entry.get('lever') or '')
        h.remove = _REMOVE_RE.findall(lever)
        if any(not f.startswith('--') for f in h.remove):
            return ('not_a_serving_change: it takes an env var away; write'
                    ' the value it should have')
        rest = _REMOVE_RE.sub('', lever)
        parsed = (({},
                   []) if h.remove and '`' not in rest else parse_lever(rest))
        if parsed is None:
            return ('not_a_serving_change: the lever is not written as env'
                    ' vars and vLLM flags')
        env, args = parsed
    values, bare = _split_args(args)
    for flag, axis in {**_AXIS_FLAGS, oss_meshes.FLAG_EP: 'ep'}.items():
        if flag in h.remove:
            h.remove.remove(flag)
            h.axes.setdefault(axis, 1)
    for flag, axis in _AXIS_FLAGS.items():
        if flag in values:
            try:
                h.axes.setdefault(axis, int(values.pop(flag)))
            except ValueError:
                return f'not_a_serving_change: {flag} needs an integer'
    if oss_meshes.FLAG_EP in bare:
        bare.remove(oss_meshes.FLAG_EP)
        h.axes.setdefault('ep', 0)  # 0: EP over every TP x PCP x DP rank.
    elif oss_meshes.FLAG_EP in values:
        # `--enable-expert-parallel=true` / `... true`: the same flag.
        on = str(values.pop(oss_meshes.FLAG_EP)).lower() in _TRUE
        h.axes.setdefault('ep', 0 if on else 1)
    if '--max-num-seqs' in values:
        try:
            h.max_num_seqs = h.max_num_seqs or int(
                values.pop('--max-num-seqs'))
        except ValueError:
            return 'not_a_serving_change: --max-num-seqs needs an integer'
    h.env = env
    h.vllm_args = [x for k, v in values.items() for x in (k, v)] + bare
    if not (h.env or h.vllm_args or h.axes or h.max_num_seqs or h.remove):
        return 'not_a_serving_change: it changes nothing'
    return h


def _mesh(h: Hypothesis, bench: Mapping[str, Any],
          devices: int) -> oss_meshes.Mesh:
    """The layout `h` asks for; axes it leaves out keep the baseline's, and
    the one of TP / DP it leaves out fills the devices."""
    served = baseline_axes(bench)
    base = {k: served[k] for k in ('tp', 'dp', 'pp', 'dcp', 'pcp')}
    ax = {**base, **{k: v for k, v in h.axes.items() if k != 'ep'}}
    rest = ax['pp'] * ax['pcp']
    if 'tp' in h.axes and 'dp' not in h.axes and devices % (ax['tp'] *
                                                            rest) == 0:
        ax['dp'] = devices // (ax['tp'] * rest)
    elif 'dp' in h.axes and 'tp' not in h.axes and devices % (ax['dp'] *
                                                              rest) == 0:
        ax['tp'] = devices // (ax['dp'] * rest)
    ep = h.axes.get('ep', 2 if served['ep'] > 1 else 1)
    if ep == 0 or ep > 1:
        ep = ax['tp'] * ax['pcp'] * ax['dp']
    return oss_meshes.Mesh(ax['tp'],
                           ax['dp'],
                           ep,
                           pp=ax['pp'],
                           dcp=ax['dcp'],
                           pcp=ax['pcp'])


def _rule_kind(rule_id: str) -> str:
    if rule_id in _OWN_RULES:
        return 'legality'
    c = next((c for c in oss_meshes.KERNEL_CONSTRAINTS if c.id == rule_id),
             None)
    return 'legality' if c is None or c.structural else 'recorded_failure'


def _knob_key(name: str) -> tuple[str, str]:
    """(registry key, kind) for a literal knob name."""
    for fw in ('vllm_torchtpu', 'vllm', 'vllm_tpu'):
        for k in knobs.REGISTRY.values():
            if k.framework == fw and k.name == name:
                return k.key, k.kind
    return f'hypothesis.{name}', 'cli' if name.startswith('--') else 'env'


def _drop_unchanged(h: Hypothesis, bench: Mapping[str, Any],
                    current: Mapping[str, str]) -> None:
    """Removes from `h` every env var, flag and max-num-seqs the baseline
    already runs with the same value; LIBTPU_INIT_ARGS by flag, in the
    image's own when the baseline sets none."""
    ran = {**(bench.get('image_env') or {}), **(bench.get('env') or {})}
    flags = deployment.libtpu_flags
    h.env = {
        k: v
        for k, v in h.env.items()
        if str(ran.get(k)) != str(v) and (k != deployment.LIBTPU or not flags(
            v).items() <= flags(ran.get(k)).items())
    }
    values, bare = _split_args(h.vllm_args)
    keep: list[str] = []
    for flag, value in values.items():
        if str(current.get(flag)) != str(value):
            keep.append(f'{flag}={value}')
    keep += [b for b in bare if current.get(b) != 'true']
    h.vllm_args = keep
    if h.max_num_seqs and str(current.get('--max-num-seqs')) == str(
            h.max_num_seqs):
        h.max_num_seqs = None


def _guardrails(h: Hypothesis, current: Mapping[str, str],
                ttft_sensitive: bool) -> tuple[bool, list[str]]:
    """Whether the guardrails keep each knob change of `h`, and their notes."""
    values, bare = _split_args(h.vllm_args)
    changes = []
    for name, value in list(h.env.items()) + list(
            values.items()) + [(b, 'true') for b in bare]:
        key, kind = _knob_key(name)
        changes.append(
            findings_lib.KnobChange(knob=key,
                                    kind=kind,
                                    name=name,
                                    suggested_value=str(value),
                                    current_value=current.get(name)))
    if not changes:
        return True, []
    mnbt = current.get('--max-num-batched-tokens')
    ctx = context_lib.ServingContext(
        framework='vllm_torchtpu',
        ttft_sensitive=ttft_sensitive,
        max_num_batched_tokens=int(mnbt) if mnbt and mnbt.isdigit() else None)
    f = findings_lib.Finding(detector_id=f'hypothesis_{h.id}',
                             title=h.id,
                             phase=h.phase or 'all',
                             summary=h.rationale,
                             evidence=[],
                             knob_changes=list(changes),
                             risk=findings_lib.Risk.PERF_ONLY,
                             confidence=findings_lib.Confidence.LOW)
    kept, notes = guardrails.apply([f], ctx)
    left = {kc.name for kc in kept[0].knob_changes} if kept else set()
    if all(c.name in left for c in changes):
        return True, notes
    return False, notes or [
        f'guardrail dropped {", ".join(c.name for c in changes if c.name not in left)}'
    ]


def vet(entries: Sequence[Mapping[str, Any]],
        *,
        bench: Mapping[str, Any],
        meshes: Mapping[str, Any],
        devices: int,
        ttft_sensitive: bool = True
        ) -> tuple[list[Vetted], list[dict[str, Any]]]:
    """(hypotheses that pass, one rejection record per one that does not).

    `meshes` is the `enumerate_oss_meshes` result for this deployment (every
    layout with its verdict); `bench` the baseline (`tp`, `dp`, `env`,
    `vllm_args`).
    """
    base = oss_meshes.Mesh(**baseline_axes(bench))
    records = {
        tuple(sorted(r['mesh'].items())): r
        for r in meshes.get('meshes') or []
    }
    own_meshes = [c['mesh'] for c in meshes.get('candidates') or []]
    # The exploratory slot holds meshes, not hypotheses: two hypotheses on
    # the same unverified layout share it.
    unverified = {
        tuple(sorted(c['mesh'].items()))
        for c in meshes.get('candidates') or []
        if c.get('unverified_on_torch_tpu')
    }
    current = gates.settings_from(bench.get('env'),
                                  bench.get('vllm_args') or ())
    ok: list[Vetted] = []
    rejected: list[dict[str, Any]] = []

    def refuse(h_or_entry, kind: str, rule: str, reason: str) -> None:
        get = (h_or_entry.get if isinstance(h_or_entry, Mapping) else
               lambda k: getattr(h_or_entry, k))
        rejected.append({
            'hypothesis': str(get('id') or ''),
            'source': str(get('source') or ''),
            'outcome': 'rejected',
            'kind': kind,
            'rule': rule,
            'reason': reason,
        })

    for entry in entries:
        h = normalize(entry)
        if isinstance(h, str):
            refuse(entry, 'not_a_serving_change', 'parse',
                   h.split(': ', 1)[-1])
            continue
        mesh = None
        warnings: list[str] = []
        if h.axes:
            mesh = _mesh(h, bench, devices)
            if mesh.devices != devices:
                refuse(
                    h, 'legality', 'devices',
                    f'{mesh.label} uses {mesh.devices} devices; the deployment'
                    f' has {devices}')
                continue
            rec = records.get(tuple(sorted(mesh.to_dict().items())))
            if rec is None:
                refuse(
                    h, 'legality', 'not_a_layout',
                    f'{mesh.label} is not a vLLM layout of {devices} devices')
                continue
            if rec['rejected_by']:
                first = rec['rejected_by'][0]
                refuse(
                    h, _rule_kind(first['id']), first['id'],
                    '; '.join(f"{r['id']}: {r['reason']}"
                              for r in rec['rejected_by']))
                continue
            warnings += [f"{w['id']}: {w['reason']}" for w in rec['warnings']]
            slot = tuple(sorted(mesh.to_dict().items()))
            takes_slot = bool(mesh.unverified_axes
                              and mesh.to_dict() not in own_meshes
                              and slot not in unverified)
            if (takes_slot and len(unverified)
                    >= oss_meshes.MAX_UNVERIFIED_CANDIDATES):
                refuse(
                    h, 'unverified_cap', 'MAX_UNVERIFIED_CANDIDATES',
                    f'{mesh.label} is on an axis never served on torch_tpu'
                    f' ({", ".join(mesh.unverified_axes)}), and the'
                    ' exploratory slot is taken')
                continue
            if mesh == base:
                mesh = None
        else:
            takes_slot = False
        # Settings the baseline already has are not a change.
        _drop_unchanged(h, bench, current)
        if mesh is None and not (h.env or h.vllm_args or h.max_num_seqs):
            refuse(h, 'no_change', 'baseline',
                   'the baseline already runs every setting it asks for')
            continue
        kept, notes = _guardrails(h, current, ttft_sensitive)
        if not kept:
            refuse(h, 'guardrail', 'guardrails.apply', ' '.join(notes))
            continue
        warnings += notes
        # Only a hypothesis that passed every check takes the slot.
        if takes_slot:
            unverified.add(slot)
        values, bare = _split_args(h.vllm_args)
        argv_set = dict(values)
        add = list(bare)
        remove = list(h.remove)
        if mesh is not None:
            argv_set.update(mesh.argv_set(base))
            if mesh.ep > 1 and oss_meshes.FLAG_EP not in add:
                add.append(oss_meshes.FLAG_EP)
            elif mesh.ep == 1 and base.ep > 1:
                # EP turned off (`--enable-expert-parallel=false`, or a layout
                # without it): the baseline's flag must go, or the server runs
                # the EP layout nobody vetted.
                remove.append(oss_meshes.FLAG_EP)
        if h.max_num_seqs:
            argv_set['--max-num-seqs'] = str(h.max_num_seqs)
        score = 0.0
        if mesh is not None:
            # Argued-for meshes (score > 0) are in `candidates`, the rest in
            # `not_argued_for`.
            score = next((float(n.get('score') or 0.0)
                          for n in (meshes.get('candidates') or []) +
                          (meshes.get('not_argued_for') or [])
                          if n.get('label') == mesh.label), 0.0)
        c = composer.Candidate(
            cand_id='h-' + composer._slug(h.id),  # pylint: disable=protected-access
            skill='hypothesis',
            findings=[],
            title=f'{h.source}: {h.id}',
            rationale=h.rationale,
            argv_set=argv_set,
            argv_add_flags=add,
            argv_remove_flags=remove,
            env_set=dict(h.env),
            mesh=mesh.to_dict() if mesh is not None else None,
            evidence=list(h.evidence),
            risks=list(oss_meshes._unverified_risks(mesh))  # pylint: disable=protected-access
            if mesh is not None else [],
            score=score,
            tool=f'hypothesis from {h.source}',
        )
        ok.append(Vetted(h, c, warnings))
    return ok, rejected
