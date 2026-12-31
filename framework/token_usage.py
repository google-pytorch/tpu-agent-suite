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
"""Transcript-based token counting and USD cost estimation for a run."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import pathlib
import re
from collections.abc import Mapping
from typing import Any

from framework import harnesses, jsonio, paths, utils
from framework.trajectory import bundle as trajectory_bundle
from framework.trajectory import resolvers as trajectory_resolvers

Path = pathlib.Path
TpuAgentSuiteError = utils.TpuAgentSuiteError

ENV_MODEL_PRICING_JSON = "TPU_AGENT_SUITE_MODEL_PRICING_JSON"

# Per-1M-token USD rates: (input, cache_write, cache_read, output), hyphen-normalized.
_MODEL_RATES = (
    ("claude-opus-5", (5.0, 6.25, 0.50, 25.0)),
    ("claude-opus-4-6", (5.0, 6.25, 0.50, 25.0)),
    ("claude-opus-4-5", (5.0, 6.25, 0.50, 25.0)),
    ("claude-opus-4-1", (15.0, 18.75, 1.50, 75.0)),
    ("claude-opus-4", (15.0, 18.75, 1.50, 75.0)),
    ("claude-sonnet-4-6", (3.0, 3.75, 0.30, 15.0)),
    ("claude-sonnet-4-5", (3.0, 3.75, 0.30, 15.0)),
    ("claude-sonnet-4", (3.0, 3.75, 0.30, 15.0)),
    ("claude-3-7-sonnet", (3.0, 3.75, 0.30, 15.0)),
    ("claude-3-5-sonnet", (3.0, 3.75, 0.30, 15.0)),
    ("claude-haiku-4-5", (1.0, 1.25, 0.10, 5.0)),
    ("claude-3-5-haiku", (0.80, 1.00, 0.08, 4.0)),
    ("gemini-4-pro", (2.0, 2.0, 0.50, 12.0)),
    ("gemini-3-pro", (2.0, 2.0, 0.50, 12.0)),
    ("gemini-2-5-pro", (2.0, 2.0, 0.50, 12.0)),
    ("gemini-4-flash", (0.30, 0.30, 0.075, 2.50)),
    ("gemini-3-flash", (0.30, 0.30, 0.075, 2.50)),
    ("gemini-2-5-flash", (0.30, 0.30, 0.075, 2.50)),
    ("gpt-5-codex", (2.50, 2.50, 0.625, 10.0)),
    ("gpt-5", (2.50, 2.50, 0.625, 10.0)),
    ("gpt-4-1", (2.0, 2.0, 0.50, 8.0)),
    ("gpt-4o", (2.50, 2.50, 1.25, 10.0)),
    ("o3", (2.0, 2.0, 0.50, 8.0)),
)
_MODEL_RATE_PATTERNS = tuple(
    (re.compile(rf"(?:^|[/:@]){re.escape(pfx)}"
                r"(?:$|@|-20\d{6}|-latest|-preview|-exp|\[)"), rates)
    for pfx, rates in _MODEL_RATES)


def model_rates_per_1m(model: str) -> tuple[float, float, float, float] | None:
    """Return `(input, cache_write, cache_read, output)` USD rates per 1M tokens, or None if unknown."""
    if not (lowered := (model or "").strip().lower()):
        return None
    if raw_custom := os.environ.get(ENV_MODEL_PRICING_JSON, "").strip():
        with contextlib.suppress(ValueError, TypeError, KeyError):
            if isinstance(parsed := json.loads(raw_custom), dict):
                for key in sorted(parsed, key=len, reverse=True):
                    if str(key).lower() in lowered and isinstance(
                            r := parsed[key], dict):
                        inp, out = float(r["input"]), float(r["output"])
                        return (inp, float(r.get("cache_write", inp)),
                                float(r.get("cache_read", inp)), out)
    norm = lowered.replace(".", "-")
    return next(
        (rates for pat, rates in _MODEL_RATE_PATTERNS if pat.search(norm)),
        None)


def _num(mapping: Mapping[str, Any], *keys: str) -> int:
    for k in keys:
        v = mapping.get(k)
        if v is None or isinstance(v, bool):
            continue
        with contextlib.suppress(ValueError, TypeError):
            if n := int(v):
                return n
    return 0


def _usage_tuple(model: str,
                 u: Mapping[str, Any]) -> tuple[str, int, int, int, int]:
    cw = _num(u, "cache_creation_input_tokens", "cacheCreationInputTokens")
    cr = _num(u, "cache_read_input_tokens", "cached_tokens",
              "cacheReadInputTokens")
    inp = _num(u, "input_tokens", "prompt_tokens", "inputTokens")
    if "prompt_tokens" in u and "input_tokens" not in u and "inputTokens" not in u:
        inp = max(0, inp - cr)
    return (model, inp, cw, cr,
            _num(u, "output_tokens", "completion_tokens", "outputTokens"))


def _accumulate_records(
    records: list[dict[str, Any]]
) -> tuple[int, int, int, int, float, set[str], set[str]]:
    keyed: dict[tuple[str, Any], tuple[str, int, int, int, int]] = {}
    unkeyed: list[tuple[str, int, int, int, int]] = []
    codex_total: tuple[str, int, int, int, int] | None = None
    codex_model, fallback = "", {}

    def put(key: tuple[str, Any] | None, entry: tuple[str, int, int, int,
                                                      int]) -> None:
        if key is None:
            unkeyed.append(entry)
        elif (prev := keyed.get(key)) is None:
            keyed[key] = entry
        else:
            keyed[key] = (entry[0]
                          or prev[0], *(max(a, b)
                                        for a, b in zip(prev[1:], entry[1:])))

    for rec in records:
        if not isinstance(rec, dict):
            continue
        if isinstance(msg := rec.get("message"), dict) and isinstance(
                u := msg.get("usage"), dict):
            m_id = str(msg.get("id") or "")
            put(("claude", m_id) if m_id else None,
                _usage_tuple(str(msg.get("model") or rec.get("model") or ""),
                             u))
        elif any(k in rec for k in ("input_tokens", "output_tokens",
                                    "cache_read_tokens")):
            step = rec.get("step_index")
            put(("google", step) if isinstance(step, int) else None,
                (str(rec.get("model") or ""), _num(rec, "input_tokens"), 0,
                 _num(rec, "cache_read_tokens"), _num(rec, "output_tokens")))
        elif isinstance(payload := rec.get("payload"), dict):
            codex_model = str(payload.get("model") or codex_model)
            tot = ((payload.get("info") or {}).get("total_token_usage")
                   if payload.get("type") == "token_count" else None)
            if isinstance(tot, dict):
                cached = _num(tot, "cached_input_tokens")
                codex_total = (codex_model,
                               max(0,
                                   _num(tot, "input_tokens") - cached), 0,
                               cached, _num(tot, "output_tokens"))
        elif isinstance(top := rec.get("usage"), dict):
            put(None, _usage_tuple(str(rec.get("model") or ""), top))
        if isinstance(mu := rec.get("modelUsage"), dict):
            fallback.update(
                (str(k), v) for k, v in mu.items() if isinstance(v, dict))

    if not keyed and not unkeyed and codex_total is None and fallback:
        unkeyed.extend(_usage_tuple(m, s) for m, s in fallback.items())

    items = [
        *keyed.values(), *unkeyed, *((codex_total, ) if codex_total else ())
    ]
    tot_in = tot_cw = tot_cr = tot_out = 0
    tot_cost = 0.0
    unknown: set[str] = set()
    for m_name, inp, cw, cr, out in items:
        tot_in, tot_cw, tot_cr, tot_out = (tot_in + inp, tot_cw + cw,
                                           tot_cr + cr, tot_out + out)
        if not (inp or cw or cr or out) or m_name == "<synthetic>":
            continue
        if (rates := model_rates_per_1m(m_name)) is None:
            unknown.add(m_name or "<unknown>")
        else:
            r_in, r_cw, r_cr, r_out = rates
            tot_cost += (inp * r_in + cw * r_cw + cr * r_cr +
                         out * r_out) / 1_000_000.0
    models = {m for m, *_ in items if m and m != "<synthetic>"}
    return tot_in, tot_cw, tot_cr, tot_out, tot_cost, models, unknown


def _installed_entrypoints(package: str) -> tuple[str, ...]:
    if package:
        with contextlib.suppress(TpuAgentSuiteError):
            doc = jsonio.load_json_or_empty(
                paths.get_installed_package_root(package) /
                "tpu-agent-suite-build.json")
            if skills := tuple((doc.get("skill_allowed_tools") or {}).keys()):
                return skills
    return ("tpu-agent", )


def _resolve_bundle(
        cand: str, sid: str,
        entrypoints: tuple[str,
                           ...]) -> trajectory_resolvers.SessionBundle | None:
    if not trajectory_resolvers.supported(cand):
        return None
    first = None
    for ep in entrypoints:
        with contextlib.suppress(TpuAgentSuiteError):
            b = trajectory_resolvers.resolve_session(cand, sid, entrypoint=ep)
            if b.cut.detected:
                return b
            first = first or b
    return first


def _measure_transcript_file(
    resolved: Path,
    st: os.stat_result,
    cut: trajectory_resolvers.Cut | None,
    file_cache: dict[str, Any],
) -> tuple[int, int, int, int, float, set[str], set[str], bool]:
    """Meter one transcript file, using `(mtime_ns, size, cut)` cache entries."""
    sig = [
        st.st_mtime_ns, st.st_size,
        repr(dataclasses.asdict(cut)) if cut is not None else ""
    ]
    if (isinstance(hit := file_cache.get(str(resolved)), dict)
            and hit.get("sig") == sig and len(hit.get("val") or ()) == 7):
        inp, cw, cr, out, cost, m_list, u_list = hit["val"]
        return inp, cw, cr, out, cost, set(m_list), set(u_list), False
    all_recs = trajectory_resolvers.read_transcript(resolved)
    recs = (trajectory_bundle.slice_root_records(cut, all_recs)
            if cut is not None else all_recs)
    inp, cw, cr, out, cost, m_set, u_set = _accumulate_records(recs)
    # Codex `token_count` records are cumulative across the whole thread, so
    # subtract the pre-cut total from the full-thread total.
    if (cut is not None and cut.detected and cut.mode == "index"
            and (inp or cw or cr or out) and any(
                isinstance(r.get("payload"), dict)
                and r["payload"].get("type") == "token_count"
                for r in all_recs[:int(cut.key)])):
        fi, fcw, fcr, fout, fcost, fm, fu = _accumulate_records(all_recs)
        pi, pcw, pcr, pout, pcost, _, _ = _accumulate_records(
            all_recs[:int(cut.key)])
        inp, cw, cr, out = (max(0, fi - pi), max(0, fcw - pcw),
                            max(0, fcr - pcr), max(0, fout - pout))
        cost, m_set, u_set = max(0.0, fcost - pcost), fm or m_set, fu
    file_cache[str(resolved)] = {
        "sig": sig,
        "val": [inp, cw, cr, out, cost,
                sorted(m_set),
                sorted(u_set)]
    }
    return inp, cw, cr, out, cost, m_set, u_set, True


def _pin_session_cut(
    run_id: str,
    sid: str,
    cut: trajectory_resolvers.Cut | None = None
) -> trajectory_resolvers.Cut | None:
    """Return `sid`'s pinned cut, or pin `cut` if detected (also activating `run_id`)."""
    from framework import guardrails

    if sid and isinstance(
            p := (guardrails._peek_state(run_id).get("session_cuts")
                  or {}).get(sid), dict) and p.get("detected"):
        return trajectory_resolvers.Cut(
            detected=True,
            basis=str(p.get("basis") or ""),
            key=p.get("key"),
            mode=str(p.get("mode") or "index"),
            header_indices=tuple(p.get("header_indices") or ()),
        )
    if cut is None or not cut.detected:
        return None
    if sid:
        ser = {
            **dataclasses.asdict(cut), "header_indices":
            list(cut.header_indices)
        }

        def _pin(doc: dict[str, Any]) -> bool:
            if sid in doc["session_cuts"]:
                return False
            doc["session_cuts"][sid] = ser
            doc["activated_at"] = doc.get(
                "activated_at") or utils.utc_now_iso()
            return True

        guardrails._update_state(run_id, _pin)
    return cut


def _resolve_session_bundle(
    run_id: str, sid: str, harness: str, package: str
) -> tuple[Path | None, list[tuple[str, Path]], trajectory_resolvers.Cut
           | None, str]:
    """Return `(root_path, [(label, sub_path)], pinned_cut, cand)`."""
    eps = _installed_entrypoints(package)
    cands = ([harness] if harness else [
        h for h in sorted(harnesses.names())
        if trajectory_resolvers.supported(h)
    ])
    for cand in cands:
        if (bundle := _resolve_bundle(cand, sid, eps)) is not None:
            pinned = _pin_session_cut(run_id, sid, bundle.cut)
            root_ref = next(
                (r for r in bundle.transcripts if r.kind == "root"), None)
            subs = [(r.label or r.agent_id or sid, r.path)
                    for r in bundle.transcripts if r.kind != "root"]
            return root_ref.path if root_ref else None, subs, pinned, cand
    return None, [], None, harness


def measure_run_tokens(run_id: str) -> dict[str, Any]:
    """Compute cumulative token counts and estimated USD cost for `run_id`."""
    from framework import guardrails, run_state

    seen: set[Path] = set()
    consumed = tot_in = tot_cw = tot_cr = tot_out = 0
    tot_cost = 0.0
    models_seen, unknown_models = set(), set()

    cache_path = paths.get_run_guardrails_file(run_id).with_suffix(
        ".cache.json")
    pricing_sig = os.environ.get(ENV_MODEL_PRICING_JSON, "").strip()
    raw_cache = (jsonio.load_json_or_empty(cache_path)
                 if cache_path.is_file() else {})
    if raw_cache.get("pricing_sig") != pricing_sig:
        raw_cache = {"pricing_sig": pricing_sig, "files": {}}
    file_cache = raw_cache.setdefault("files", {})
    dirty = False

    def mark_seen(resolved: Path) -> None:
        seen.add(resolved)
        if resolved.name in ("transcript_full.jsonl", "transcript.jsonl"):
            alt = ("transcript.jsonl" if resolved.name
                   == "transcript_full.jsonl" else "transcript_full.jsonl")
            seen.add((resolved.parent / alt).resolve())

    def skip(raw_path: Path | str) -> None:
        with contextlib.suppress(OSError, ValueError):
            mark_seen(Path(os.path.expanduser(str(raw_path))).resolve())

    def consume(raw_path: Path | str,
                cut: trajectory_resolvers.Cut | None = None) -> None:
        nonlocal consumed, tot_in, tot_cw, tot_cr, tot_out, tot_cost, dirty
        p = Path(os.path.expanduser(str(raw_path)))
        try:
            st, resolved = p.stat(), p.resolve()
        except (OSError, ValueError):
            return
        if not p.is_file() or resolved in seen:
            return
        mark_seen(resolved)
        consumed += 1
        inp, cw, cr, out, cost, m_set, u_set, updated = _measure_transcript_file(
            resolved, st, cut, file_cache)
        dirty = dirty or updated
        tot_in, tot_cw, tot_cr, tot_out = (tot_in + inp, tot_cw + cw,
                                           tot_cr + cr, tot_out + out)
        tot_cost += cost
        models_seen.update(m_set)
        unknown_models.update(u_set)

    cached_sessions = guardrails._peek_state(run_id).get("sessions") or {}
    sessions = ([v for v in cached_sessions.values() if isinstance(v, dict)] if
                cached_sessions else run_state.session_records_for_run(run_id))
    for s_doc in sessions:
        sid, harness, pkg = (str(s_doc.get(k) or "")
                             for k in ("session_id", "harness", "package"))
        root_p, subs, pinned_cut, cand = _resolve_session_bundle(
            run_id, sid, harness, pkg)
        via_bundle = root_p is not None or bool(subs)
        if via_bundle and pinned_cut is None:
            for p in (*((root_p, ) if root_p else
                        ()), *(sp for _, sp in subs)):
                skip(p)
        elif via_bundle:
            if root_p is not None:
                consume(root_p, pinned_cut)
            for lbl, sp in subs:
                guardrails.record_session_transcript(run_id,
                                                     lbl,
                                                     str(sp),
                                                     harness=cand)
                consume(sp)
        if raw_sp := str(s_doc.get("transcript_path") or ""):
            skip(raw_sp) if via_bundle else consume(raw_sp)
    for item in (guardrails._peek_state(run_id).get("transcripts")
                 or {}).values():
        if raw_p := (item.get("path") if isinstance(item, dict) else item):
            consume(str(raw_p))
    if dirty:
        with contextlib.suppress(OSError, TpuAgentSuiteError):
            jsonio.write_json(cache_path, raw_cache)
    return {
        "input_tokens": tot_in,
        "cache_write_tokens": tot_cw,
        "cache_read_tokens": tot_cr,
        "output_tokens": tot_out,
        "total_tokens": tot_in + tot_cw + tot_cr + tot_out,
        "estimated_cost_usd": round(tot_cost, 6),
        "models": sorted(models_seen),
        "unknown_models": sorted(unknown_models),
        "transcript_count": consumed,
    }
