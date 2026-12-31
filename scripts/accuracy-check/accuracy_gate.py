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
"""Deterministic harness-owned accuracy gate for TPU inference hill-climbing.

Replaces agent-discretionary quality checks with a fixed contract:
  - Quantization changes (FP8/INT8 KV cache or weights): gated by long-context
    needle retrieval (exercising context past any sliding-window or sparse
    attention threshold) plus paired task-level accuracy (fixed 1.5pp drop cap
    on mmlu_pro or paired task eval). Teacher-forced token-level argmax/logprob
    parity MUST NOT fail or discard quantization arms.
  - Kernel or structural code edits (unwiring, custom Pallas/Triton ops, math
    rewrites): gated by teacher-forced numerical/token-level parity.
  - Serving-flag-only changes (same precision, no code patch): gated by
    coherence smoke (and optional needle recall when context/window flags move).

Subcommands:
  classify  Determine change kind and required/forbidden gates deterministically.
  needle    Run deterministic multi-depth long-context needle probes against a
            live OpenAI-compatible HTTP endpoint (vLLM / SGLang).
  verdict   Evaluate collected gate artifacts under the fixed contract and exit
            0 (PASS), 1 (FAIL), or 2 (INCOMPLETE / invalid input).
"""

from __future__ import annotations
if __name__ == '__main__':
    import contextlib as _c, os as _o, pathlib as _p, sys as _s
    if _o.environ.get('TPU_AGENT_SUITE_VENV_ACTIVE') != '1' and _o.environ.get('TPU_AGENT_SUITE_SKIP_AUTO_VENV') != '1':
        with _c.suppress(OSError):
            for _d in _p.Path(__file__).resolve().parents:
                if (_d / 'tpu-agent-suite-build.json').is_file() and (_d / 'framework' / 'plugin_env.py').is_file():
                    _s.path[:0] = [] if str(_d) in _s.path else [str(_d)]
                    from framework import plugin_env as _p_env; _p_env.maybe_reexec_in_host_venv(__file__); break

import argparse
import hashlib
import json
import pathlib
import re
import shlex
import sys
import urllib.error
import urllib.request
import zlib
from typing import Any, Mapping, Sequence

# Fixed gate thresholds (non-configurable contract defaults).
MAX_TASK_DROP_PP = 1.5
DEFAULT_MIN_NEEDLE_RECALL = 0.80
DEFAULT_MAX_NEEDLE_DROP = 0.17
DEFAULT_DEPTHS = (0.15, 0.50, 0.85)
DEFAULT_BASE_LENGTHS = (2048, 4096)

CHANGE_KINDS = (
    "auto",
    "quantization",
    "kernel",
    "structural",
    "serving_flags",
    "quantization_and_structural",
)

# Degeneration guards aligned with verify_inference.py.
GARBAGE_MARKERS = ("<unk>", "<pad>", "\ufffd")
MAX_GARBAGE_FRACTION = 0.2
MAX_COMPRESSION_RATIO = 2.6
MIN_COMPRESSION_BYTES = 60

# Approximate chars per token for English prose haystack sizing.
CHARS_PER_TOKEN = 4

# Quantization flags and environment variables detected in server commands.
UNQUANTIZED_VALUES = frozenset({
    "",
    "auto",
    "none",
    "bf16",
    "bfloat16",
    "fp16",
    "float16",
    "fp32",
    "float32",
})
QUANT_CLI_FLAGS = frozenset({
    "--kv-cache-dtype",
    "--quantization",
    "-q",
    "--calculate-kv-scales",
    "--fp8-kv-cache",
})
QUANT_ENV_PREFIXES = (
    "QUANTIZE_ON_LOAD",
    "VLLM_TPU_KV_CACHE_DTYPE",
    "VLLM_FP8_",
    "TORCH_TPU_QUANT",
    "REQUANTIZE_",
    "MOE_REQUANTIZE_",
    "MOE_FUSED_EP_ENABLE_W4A8",
)

# Varied, non-repetitive technical log sentences used to construct haystacks
# without accidental numeric collisions against 6-digit verification passcodes.
HAYSTACK_SENTENCES = (
    "Telemetry checkpoint verified steady thermal headroom across rack nodes.",
    "Scheduler diagnostics recorded balanced queue depth under mixed batching.",
    "Memory controller audit showed clean page allocation with zero evictions.",
    "Network fabric monitor observed nominal link utilization during transfer.",
    "Storage cache inspection confirmed intact block checksums on all shards.",
    "Runtime profiler logged consistent step latency across warmup iterations.",
    "Compiler cache summary reported full hit rate on static shape buckets.",
    "Cluster health agent validated heartbeat continuity across worker pods.",
    "Power telemetry panel displayed stable rail voltage during peak load.",
    "Routing daemon confirmed symmetric packet pacing across torus links.",
    "Checkpoint loader completed shard verification without retry overhead.",
    "Dispatch controller maintained uniform microbatch occupancy across cores.",
    "Log aggregator flushed compressed trace frames to archival storage.",
    "Ingress gateway measured predictable tail latency on streaming sessions.",
    "Watchdog service confirmed clean process teardown after sweep completion.",
    "Buffer pool manager observed zero fragmentation in host staging arenas.",
)

THINK_TAG_RE = re.compile(
    r"<(?:think|thought|\|thought\|)>.*?</(?:think|thought|\|thought\|)>",
    re.DOTALL | re.IGNORECASE,
)
EVAL_SUMMARY_RE = re.compile(r"eval-summary:\s*(?P<task>[A-Za-z0-9_.:-]+)\s+"
                             r"(?P<metric>[^=\s]+)=(?P<score>[0-9]*\.?[0-9]+)"
                             r"(?:\s*\+-\s*(?P<stderr>[0-9]*\.?[0-9]+))?"
                             r"(?:.*?sample_len=(?P<sample_len>\d+))?")
ENV_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")


def _extract_quant_signature(cmd: str) -> dict[str, str]:
    """Extract quantization-relevant CLI flags and env assignments from a command."""
    if not cmd or not cmd.strip():
        return {}
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        tokens = cmd.split()

    sig: dict[str, str] = {}
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        m = ENV_ASSIGN_RE.match(tok)
        if m:
            key, val = m.group(1), m.group(2).strip()
            if any(key.startswith(pref) for pref in QUANT_ENV_PREFIXES):
                if val.lower() not in (UNQUANTIZED_VALUES | {"0", "false"}):
                    sig[f"env:{key}"] = val
            i += 1
            continue

        if "=" in tok and tok.startswith("-"):
            flag, val = tok.split("=", 1)
            if flag in QUANT_CLI_FLAGS:
                if val.strip().lower() not in UNQUANTIZED_VALUES:
                    sig[f"cli:{flag}"] = val.strip()
            i += 1
            continue

        if tok in QUANT_CLI_FLAGS:
            if tok in ("--calculate-kv-scales", "--fp8-kv-cache"):
                sig[f"cli:{tok}"] = "true"
                i += 1
                continue
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
                val = tokens[i + 1].strip()
                if val.lower() not in UNQUANTIZED_VALUES:
                    sig[f"cli:{tok}"] = val
                i += 2
                continue
        i += 1
    return sig


def classify_change(
    *,
    change_kind: str = "auto",
    baseline_cmd: str = "",
    candidate_cmd: str = "",
    has_code_patch: bool = False,
) -> dict[str, Any]:
    """Deterministically classify a change and return its fixed gate contract."""
    if change_kind not in CHANGE_KINDS:
        raise ValueError(
            f"Unsupported change_kind {change_kind!r}; expected one of {sorted(CHANGE_KINDS)}"
        )

    base_q = _extract_quant_signature(baseline_cmd)
    cand_q = _extract_quant_signature(candidate_cmd)
    # New or modified quantization knobs between baseline and candidate.
    quant_delta = {k: v for k, v in cand_q.items() if base_q.get(k) != v}
    has_quant_change = bool(quant_delta)

    resolved_kind = change_kind
    if resolved_kind == "auto":
        if has_quant_change and has_code_patch:
            resolved_kind = "quantization_and_structural"
        elif has_quant_change:
            resolved_kind = "quantization"
        elif has_code_patch:
            resolved_kind = "structural"
        else:
            resolved_kind = "serving_flags"

    if resolved_kind == "quantization":
        return {
            "change_kind":
            resolved_kind,
            "detected_quant_changes":
            quant_delta,
            "has_code_patch":
            has_code_patch,
            "candidate_required_gates": ["long_context_needle"],
            "final_required_gates": ["long_context_needle", "task_accuracy"],
            "forbidden_rejection_gates": ["token_level_parity"],
            "max_task_drop_pp":
            MAX_TASK_DROP_PP,
            "rationale":
            ("Quantization changes (FP8/INT8 KV cache or weights) are gated "
             "by long-context needle retrieval and paired task-level "
             "accuracy (<= 1.5pp drop). Teacher-forced token-level "
             "argmax/logprob parity MUST NOT reject quantization arms."),
        }

    if resolved_kind in ("kernel", "structural"):
        return {
            "change_kind":
            resolved_kind,
            "detected_quant_changes":
            quant_delta,
            "has_code_patch":
            True,
            "candidate_required_gates": ["token_level_parity"],
            "final_required_gates": ["token_level_parity"],
            "forbidden_rejection_gates": [],
            "max_task_drop_pp":
            MAX_TASK_DROP_PP,
            "rationale":
            ("Kernel and structural code edits must preserve math and are "
             "gated by teacher-forced numerical/token-level parity."),
        }

    if resolved_kind == "quantization_and_structural":
        return {
            "change_kind":
            resolved_kind,
            "detected_quant_changes":
            quant_delta,
            "has_code_patch":
            True,
            "candidate_required_gates": [
                "token_level_parity_unquantized",
                "long_context_needle",
            ],
            "final_required_gates": [
                "token_level_parity_unquantized",
                "long_context_needle",
                "task_accuracy",
            ],
            "forbidden_rejection_gates":
            ["token_level_parity_across_quantization"],
            "max_task_drop_pp":
            MAX_TASK_DROP_PP,
            "rationale":
            ("Verify the structural/kernel code edit in isolation with "
             "token/tensor parity, and gate the quantization step strictly "
             "with long-context needle retrieval and task-level accuracy."),
        }

    return {
        "change_kind":
        "serving_flags",
        "detected_quant_changes":
        quant_delta,
        "has_code_patch":
        False,
        "candidate_required_gates": ["coherence_smoke"],
        "final_required_gates": ["coherence_smoke"],
        "forbidden_rejection_gates": [],
        "max_task_drop_pp":
        MAX_TASK_DROP_PP,
        "rationale":
        ("Same-precision serving flag changes require coherence smoke "
         "(plus needle retrieval if sparse/window context flags changed)."),
    }


def detect_window_threshold(hf_config_path: pathlib.Path | None) -> int:
    """Read sliding-window or sparse-attention topk threshold from config.json."""
    if hf_config_path is None or not hf_config_path.is_file():
        return 0
    try:
        cfg = json.loads(hf_config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0

    candidates: list[int] = []
    sections: list[Mapping[str, Any]] = [cfg]
    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, Mapping):
        sections.append(text_cfg)

    for sec in sections:
        for key in (
                "sliding_window",
                "index_topk",
                "attention_chunk_size",
                "swa_window_size",
        ):
            val = sec.get(key)
            if isinstance(val, int) and val > 0:
                candidates.append(val)
    return max(candidates) if candidates else 0


def resolve_probe_lengths(
    *,
    explicit_lengths: Sequence[int] | None = None,
    window_threshold: int = 0,
    max_model_len: int = 9216,
) -> list[int]:
    """Select context lengths guaranteed to exceed sparse/sliding window size."""
    cap = max(512, max_model_len - 512)
    if explicit_lengths:
        resolved = sorted(
            {min(cap, max(256, int(x)))
             for x in explicit_lengths})
        return resolved

    if window_threshold > 0:
        short_len = max(DEFAULT_BASE_LENGTHS[0], window_threshold + 1024)
        long_len = max(DEFAULT_BASE_LENGTHS[1], window_threshold * 2 + 1024)
    else:
        short_len, long_len = DEFAULT_BASE_LENGTHS

    short_len = min(cap, short_len)
    long_len = min(cap, long_len)
    if short_len == long_len:
        return [short_len]
    return [short_len, long_len]


def _deterministic_passcode(seed: int, probe_idx: int) -> tuple[str, str]:
    """Generate a unique facility tag and 6-digit passcode for a probe."""
    digest = hashlib.sha256(f"{seed}:{probe_idx}".encode("utf-8")).hexdigest()
    code_int = 100000 + (int(digest[:8], 16) % 900000)
    tag = f"SECTOR-{digest[8:12].upper()}"
    return tag, str(code_int)


def build_needle_prompt(
    *,
    target_tokens: int,
    depth: float,
    tag: str,
    passcode: str,
    seed: int = 42,
    probe_idx: int = 0,
) -> str:
    """Build a deterministic needle-in-a-haystack prompt at a target token count."""
    target_chars = max(512, int(target_tokens * CHARS_PER_TOKEN))
    needle = (
        f"RECORD VERIFICATION PASSCODE: The confidential audit passcode for "
        f"facility {tag} is {passcode}.")
    question = (f"\n\nQuestion: Based on the log excerpt above, what is the "
                f"confidential audit passcode for facility {tag}? "
                f"Reply with the 6-digit passcode only.")
    budget = max(256, target_chars - len(needle) - len(question) - 64)
    before_budget = int(budget * max(0.0, min(1.0, depth)))
    after_budget = max(0, budget - before_budget)

    def _fill(char_limit: int, start_idx: int) -> tuple[str, int]:
        chunks: list[str] = []
        used = 0
        idx = start_idx
        while used < char_limit:
            sentence = HAYSTACK_SENTENCES[(idx + seed + probe_idx) %
                                          len(HAYSTACK_SENTENCES)]
            line = f"[entry-{idx:04d}] {sentence}\n"
            chunks.append(line)
            used += len(line)
            idx += 1
        return "".join(chunks), idx

    before_text, next_idx = _fill(before_budget, 1)
    after_text, _ = _fill(after_budget, next_idx)
    return f"{before_text}{needle}\n{after_text}{question}"


def check_degeneration(text: str) -> tuple[bool, str | None]:
    """Return (is_degenerate, reason) for model output sanity checking."""
    if not text or not text.strip():
        return True, "empty_response"
    lowered = text.lower()
    garbage_chars = sum(lowered.count(m) * len(m) for m in GARBAGE_MARKERS)
    if garbage_chars / max(len(text), 1) > MAX_GARBAGE_FRACTION:
        return True, "garbage_tokens"
    raw = text.encode("utf-8")
    if len(raw) >= MIN_COMPRESSION_BYTES:
        compressed = zlib.compress(raw, level=6)
        ratio = len(raw) / max(len(compressed), 1)
        if ratio > MAX_COMPRESSION_RATIO:
            return True, f"high_compression_ratio:{ratio:.2f}"
    return False, None


def extract_answer_text(raw_content: str) -> str:
    """Strip reasoning tags so passcode matching checks the final answer."""
    cleaned = THINK_TAG_RE.sub(" ", raw_content or "")
    return cleaned.strip()


def _http_post_json(
    url: str,
    payload: Mapping[str, Any],
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def query_needle_probe(
    *,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 256,
    chat: bool = True,
    disable_thinking: bool = True,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Send one deterministic greedy needle request and parse its answer."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    if chat:
        url = (root if root.endswith("/v1/chat/completions") else
               f"{root}/v1/chat/completions")
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{
                "role": "user",
                "content": prompt
            }],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        if disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        try:
            resp = _http_post_json(url, payload, timeout_s=timeout_s)
        except urllib.error.HTTPError as exc:
            if exc.code == 400 and disable_thinking:
                # Some tokenizers (e.g., Mistral) reject chat_template_kwargs.
                payload.pop("chat_template_kwargs", None)
                resp = _http_post_json(url, payload, timeout_s=timeout_s)
            else:
                raise
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content")
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        used_reasoning_fallback = False
        if not content and reasoning:
            content = reasoning
            used_reasoning_fallback = True
        usage = resp.get("usage") or {}
        return {
            "raw_text": content or "",
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "used_reasoning_fallback": used_reasoning_fallback,
        }

    url = root if root.endswith(
        "/v1/completions") else f"{root}/v1/completions"
    payload = {
        "model": model,
        "prompt": prompt,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    resp = _http_post_json(url, payload, timeout_s=timeout_s)
    choice = (resp.get("choices") or [{}])[0]
    usage = resp.get("usage") or {}
    return {
        "raw_text": choice.get("text") or "",
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "used_reasoning_fallback": False,
    }


def run_needle_suite(
    *,
    base_url: str,
    model: str,
    lengths: Sequence[int],
    depths: Sequence[float] = DEFAULT_DEPTHS,
    seed: int = 42,
    max_tokens: int = 256,
    chat: bool = True,
    disable_thinking: bool = True,
    timeout_s: float = 300.0,
    min_recall: float = DEFAULT_MIN_NEEDLE_RECALL,
    max_drop_vs_baseline: float = DEFAULT_MAX_NEEDLE_DROP,
    baseline_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute the deterministic long-context needle battery against a server."""
    probes: list[dict[str, Any]] = []
    idx = 0
    for target_len in lengths:
        for depth in depths:
            tag, passcode = _deterministic_passcode(seed, idx)
            prompt = build_needle_prompt(
                target_tokens=target_len,
                depth=depth,
                tag=tag,
                passcode=passcode,
                seed=seed,
                probe_idx=idx,
            )
            error_msg = None
            raw_text = ""
            prompt_tokens = None
            completion_tokens = None
            finish_reason = None
            used_reasoning_fallback = False
            try:
                res = query_needle_probe(
                    base_url=base_url,
                    model=model,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    chat=chat,
                    disable_thinking=disable_thinking,
                    timeout_s=timeout_s,
                )
                raw_text = res["raw_text"]
                prompt_tokens = res["prompt_tokens"]
                completion_tokens = res["completion_tokens"]
                finish_reason = res["finish_reason"]
                used_reasoning_fallback = bool(res["used_reasoning_fallback"])
            except Exception as exc:  # noqa: BLE001
                error_msg = f"{type(exc).__name__}: {exc}"

            cleaned = extract_answer_text(raw_text)
            is_degen, degen_reason = check_degeneration(cleaned)
            matched = (error_msg is None and not is_degen
                       and passcode in cleaned)
            probes.append({
                "probe_id":
                f"n{idx}_len{target_len}_d{int(round(depth * 100))}",
                "target_tokens": int(target_len),
                "depth": float(depth),
                "tag": tag,
                "expected_passcode": passcode,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "finish_reason": finish_reason,
                "used_reasoning_fallback": used_reasoning_fallback,
                "response_snippet": cleaned[:160],
                "degenerate": is_degen,
                "degenerate_reason": degen_reason,
                "error": error_msg,
                "passed": matched,
            })
            idx += 1

    total = len(probes)
    passed_count = sum(1 for p in probes if p["passed"])
    error_count = sum(1 for p in probes if p["error"] is not None)
    degenerate_count = sum(1 for p in probes
                           if p["error"] is None and p["degenerate"])
    recall = (passed_count / total) if total else 0.0

    fail_reasons: list[str] = []
    incomplete_reasons: list[str] = []
    if error_count > 0:
        incomplete_reasons.append(
            f"{error_count}/{total} probes encountered transport or server errors"
        )
    if degenerate_count > 0:
        fail_reasons.append(
            f"{degenerate_count}/{total} probes produced degenerate output")

    baseline_recall: float | None = None
    if baseline_report is not None:
        if isinstance(baseline_report.get("recall"), (int, float)):
            baseline_recall = float(baseline_report["recall"])
        baseline_error_probes = baseline_report.get("error_probes", 0)
        baseline_incomplete = (baseline_report.get("verdict") == "INCOMPLETE"
                               or (isinstance(baseline_error_probes,
                                              (int, float))
                                   and baseline_error_probes > 0))
        if baseline_incomplete:
            incomplete_reasons.append("baseline_needle_incomplete")
        elif baseline_recall is None:
            incomplete_reasons.append("baseline_needle_missing_recall")
        elif baseline_recall == 0.0:
            incomplete_reasons.append("baseline_needle_recall_is_zero")
        else:
            effective_floor = max(
                0.0,
                min(min_recall, baseline_recall) -
                max_drop_vs_baseline if baseline_recall < min_recall else max(
                    min_recall, baseline_recall - max_drop_vs_baseline),
            )
            if error_count == 0 and recall < effective_floor - 1e-9:
                fail_reasons.append(
                    f"recall {recall:.3f} below paired floor {effective_floor:.3f} "
                    f"(baseline={baseline_recall:.3f}, max_drop={max_drop_vs_baseline:.3f})"
                )
    else:
        if error_count == 0 and recall < min_recall - 1e-9:
            fail_reasons.append(
                f"recall {recall:.3f} ({passed_count}/{total}) below minimum {min_recall:.3f}"
            )

    if fail_reasons:
        verdict = "FAIL"
    elif incomplete_reasons or total == 0:
        verdict = "INCOMPLETE"
    else:
        verdict = "PASS"
    return {
        "gate":
        "long_context_needle",
        "model":
        model,
        "base_url":
        base_url,
        "seed":
        seed,
        "lengths": [int(x) for x in lengths],
        "depths": [float(d) for d in depths],
        "total_probes":
        total,
        "passed_probes":
        passed_count,
        "degenerate_probes":
        degenerate_count,
        "error_probes":
        error_count,
        "degenerate_or_error_probes":
        degenerate_count + error_count,
        "recall":
        round(recall, 4),
        "baseline_recall":
        (round(baseline_recall, 4) if baseline_recall is not None else None),
        "min_recall":
        min_recall,
        "max_drop_vs_baseline":
        max_drop_vs_baseline,
        "verdict":
        verdict,
        "fail_reasons":
        fail_reasons,
        "incomplete_reasons":
        incomplete_reasons,
        "probes":
        probes,
    }


def parse_task_accuracy_source(
    path: pathlib.Path,
    task_name: str = "mmlu_pro",
) -> dict[str, Any]:
    """Parse task accuracy score from eval_recipe.sh logs or lm_eval JSON."""
    text = path.read_text(encoding="utf-8", errors="replace")
    # Try JSON first (lm_eval results_*.json or pre-parsed summary JSON).
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None

    if isinstance(data, Mapping):
        if isinstance(data.get("score"), (int, float)):
            found_task = str(data.get("task") or task_name)
            if task_name and found_task != task_name:
                raise ValueError(
                    f"Requested task {task_name!r} not found in {path} (found {found_task!r})"
                )
            return {
                "task": found_task,
                "score": float(data["score"]),
                "sample_len": data.get("sample_len"),
                "source": str(path),
            }
        groups = data.get("groups") or {}
        results = data.get("results") or {}
        n_samples = data.get("n-samples") or {}
        selected_map = None
        if isinstance(groups, Mapping) and task_name in groups:
            selected_map = groups
        elif isinstance(results, Mapping) and task_name in results:
            selected_map = results
        if selected_map is not None:
            metrics = selected_map[task_name]
            if isinstance(metrics, Mapping):
                for key, val in metrics.items():
                    if key in ("alias", "sample_len") or "_stderr" in key:
                        continue
                    if isinstance(val, (int, float)):
                        ns = n_samples.get(task_name) or {}
                        sample_len = (metrics.get("sample_len")
                                      or (ns.get("effective") if isinstance(
                                          ns, Mapping) else None))
                        if sample_len is None and isinstance(results, Mapping):
                            sub_counts = [
                                (n_samples.get(t) or {}).get("effective", 0)
                                for t in results
                                if t != task_name and t.startswith(task_name)
                            ]
                            if sub_counts:
                                sample_len = sum(sub_counts)
                        return {
                            "task": task_name,
                            "metric": key,
                            "score": float(val),
                            "sample_len": sample_len,
                            "source": str(path),
                        }
        raise ValueError(
            f"Could not find task {task_name!r} in JSON accuracy source {path}"
        )

    # Fall back to eval_recipe.sh `eval-summary:` log lines, skipping diagnostic
    # rows such as `eval-summary: null-content answers=<n>`.
    matches = [
        m for m in EVAL_SUMMARY_RE.finditer(text) if
        m.group("task") != "null-content" and m.group("metric") != "sample_len"
    ]
    chosen = next((m for m in matches if m.group("task") == task_name), None)
    if chosen is None:
        raise ValueError(
            f"Could not parse task {task_name!r} accuracy from {path}")
    sample_len_str = chosen.group("sample_len")
    return {
        "task": chosen.group("task"),
        "metric": chosen.group("metric"),
        "score": float(chosen.group("score")),
        "sample_len": int(sample_len_str) if sample_len_str else None,
        "source": str(path),
    }


def evaluate_task_accuracy(
    *,
    baseline_score: float,
    candidate_score: float,
    baseline_sample_len: int | None = None,
    candidate_sample_len: int | None = None,
    task: str = "mmlu_pro",
    max_drop_pp: float = MAX_TASK_DROP_PP,
) -> dict[str, Any]:
    """Evaluate paired task accuracy against the fixed 1.5pp drop gate."""
    fail_reasons: list[str] = []
    incomplete_reasons: list[str] = []
    if (baseline_sample_len is not None and candidate_sample_len is not None
            and baseline_sample_len != candidate_sample_len):
        incomplete_reasons.append(
            f"unpaired_sample_len: baseline={baseline_sample_len} vs "
            f"candidate={candidate_sample_len}")

    # Normalize to percentage points: scores in [0, 1] scale by 100.
    scale = 100.0 if (baseline_score <= 1.0
                      and candidate_score <= 1.0) else 1.0
    delta_pp = (candidate_score - baseline_score) * scale
    if not incomplete_reasons and delta_pp < -max_drop_pp - 1e-9:
        fail_reasons.append(
            f"{task} drop {delta_pp:+.2f}pp exceeds -{max_drop_pp:.2f}pp gate")

    if fail_reasons:
        verdict = "FAIL"
    elif incomplete_reasons:
        verdict = "INCOMPLETE"
    else:
        verdict = "PASS"

    return {
        "gate": "task_accuracy",
        "task": task,
        "baseline_score": baseline_score,
        "candidate_score": candidate_score,
        "baseline_sample_len": baseline_sample_len,
        "candidate_sample_len": candidate_sample_len,
        "delta_pp": round(delta_pp, 4),
        "max_drop_pp": max_drop_pp,
        "verdict": verdict,
        "fail_reasons": fail_reasons,
        "incomplete_reasons": incomplete_reasons,
    }


def evaluate_verdict(
    *,
    contract: Mapping[str, Any],
    stage: str = "candidate",
    needle_report: Mapping[str, Any] | None = None,
    task_result: Mapping[str, Any] | None = None,
    parity_verdict: str | None = None,
    smoke_verdict: str | None = None,
) -> dict[str, Any]:
    """Combine gate evidence under the fixed contract and emit final verdict.

    Returns a JSON-serializable report with `verdict` in {"PASS", "FAIL", "INCOMPLETE"}.
    """
    if stage not in ("candidate", "final"):
        raise ValueError(
            f"Unsupported stage {stage!r}; expected 'candidate' or 'final'")

    change_kind = str(contract["change_kind"])
    required = list(contract["candidate_required_gates"] if stage ==
                    "candidate" else contract["final_required_gates"])
    ignored_gates: list[dict[str, str]] = []
    checked_gates: dict[str, Any] = {}
    fail_reasons: list[str] = []
    missing_gates: list[str] = []

    def _record_needle(nr: Mapping[str, Any], *, detailed: bool) -> None:
        nv = nr.get("verdict")
        entry: dict[str, Any] = {
            "verdict": nv,
            "recall": nr.get("recall"),
        }
        if detailed:
            entry["passed_probes"] = nr.get("passed_probes")
            entry["total_probes"] = nr.get("total_probes")
        if nv == "INCOMPLETE":
            entry["incomplete_reasons"] = list(
                nr.get("incomplete_reasons") or ["INCOMPLETE"])
            checked_gates["long_context_needle"] = entry
            missing_gates.append("long_context_needle")
        else:
            checked_gates["long_context_needle"] = entry
            if nv != "PASS":
                fail_reasons.append(
                    "long_context_needle_failed: " +
                    "; ".join(nr.get("fail_reasons") or ["FAIL"])
                    if detailed else "long_context_needle_failed")

    def _record_task(tr: Mapping[str, Any], *, detailed: bool) -> None:
        tv = tr.get("verdict")
        entry: dict[str, Any] = {
            "verdict": tv,
            "delta_pp": tr.get("delta_pp"),
        }
        if detailed:
            entry["task"] = tr.get("task")
            entry["max_drop_pp"] = tr.get("max_drop_pp")
        if tv == "INCOMPLETE":
            entry["incomplete_reasons"] = list(
                tr.get("incomplete_reasons") or ["INCOMPLETE"])
            checked_gates["task_accuracy"] = entry
            missing_gates.append("task_accuracy")
        else:
            checked_gates["task_accuracy"] = entry
            if tv != "PASS":
                fail_reasons.append(
                    "task_accuracy_failed: " +
                    "; ".join(tr.get("fail_reasons") or ["FAIL"])
                    if detailed else "task_accuracy_failed")

    if change_kind == "quantization":
        # Fixed contract: token-level parity NEVER fails or discards quantization.
        if parity_verdict is not None:
            ignored_gates.append({
                "gate":
                "token_level_parity",
                "reported_verdict":
                parity_verdict,
                "reason":
                ("quantization_gated_by_task_and_needle_not_token_parity"),
            })

        if needle_report is None:
            missing_gates.append("long_context_needle")
        else:
            _record_needle(needle_report, detailed=True)

        if task_result is not None:
            _record_task(task_result, detailed=True)
        elif "task_accuracy" in required:
            missing_gates.append("task_accuracy")

    elif change_kind in ("kernel", "structural"):
        if parity_verdict is None:
            missing_gates.append("token_level_parity")
        else:
            checked_gates["token_level_parity"] = {"verdict": parity_verdict}
            if parity_verdict != "PASS":
                fail_reasons.append(
                    f"token_level_parity_{parity_verdict.lower()}")
        if needle_report is not None:
            _record_needle(needle_report, detailed=False)
        if task_result is not None:
            _record_task(task_result, detailed=False)

    elif change_kind == "quantization_and_structural":
        if parity_verdict is None:
            missing_gates.append("token_level_parity_unquantized")
        else:
            checked_gates["token_level_parity_unquantized"] = {
                "verdict": parity_verdict
            }
            if parity_verdict != "PASS":
                fail_reasons.append(
                    f"token_level_parity_unquantized_{parity_verdict.lower()}")
        if needle_report is None:
            missing_gates.append("long_context_needle")
        else:
            _record_needle(needle_report, detailed=False)
        if task_result is not None:
            _record_task(task_result, detailed=False)
        elif "task_accuracy" in required:
            missing_gates.append("task_accuracy")

    else:
        # serving_flags
        if smoke_verdict is None and needle_report is None:
            missing_gates.append("coherence_smoke")
        else:
            if smoke_verdict is not None:
                checked_gates["coherence_smoke"] = {"verdict": smoke_verdict}
                if smoke_verdict != "PASS":
                    fail_reasons.append(
                        f"coherence_smoke_{smoke_verdict.lower()}")
            if needle_report is not None:
                _record_needle(needle_report, detailed=False)
                if smoke_verdict is None:
                    checked_gates["coherence_smoke"] = {
                        "verdict": needle_report.get("verdict"),
                        "satisfied_by": "long_context_needle",
                    }
        if parity_verdict is not None:
            checked_gates["token_level_parity"] = {"verdict": parity_verdict}
            if parity_verdict != "PASS":
                fail_reasons.append(
                    f"token_level_parity_{parity_verdict.lower()}")
        if task_result is not None:
            _record_task(task_result, detailed=True)

    if fail_reasons:
        verdict = "FAIL"
    elif missing_gates:
        verdict = "INCOMPLETE"
    else:
        verdict = "PASS"

    return {
        "contract_version":
        "1.0",
        "change_kind":
        change_kind,
        "stage":
        stage,
        "required_gates":
        required,
        "forbidden_rejection_gates":
        list(contract.get("forbidden_rejection_gates") or []),
        "checked_gates":
        checked_gates,
        "ignored_gates":
        ignored_gates,
        "missing_gates":
        missing_gates,
        "fail_reasons":
        fail_reasons,
        "verdict":
        verdict,
    }


def _load_json_object(path: pathlib.Path, label: str) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return data


def _write_out(out_path: str | None, payload: Mapping[str, Any]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    if out_path:
        p = pathlib.Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    sys.stdout.write(text)


def _cmd_classify(args: argparse.Namespace) -> int:
    contract = classify_change(
        change_kind=args.change_kind,
        baseline_cmd=args.baseline_cmd,
        candidate_cmd=args.candidate_cmd,
        has_code_patch=args.has_code_patch,
    )
    _write_out(args.out, contract)
    return 0


def _cmd_needle(args: argparse.Namespace) -> int:
    window_threshold = args.window_threshold
    if args.hf_config:
        detected = detect_window_threshold(pathlib.Path(args.hf_config))
        window_threshold = max(window_threshold, detected)

    explicit_lengths = (
        [int(x.strip()) for x in args.lengths.split(",")
         if x.strip()] if args.lengths else None)
    depths = ([float(x.strip()) for x in args.depths.split(",")
               if x.strip()] if args.depths else list(DEFAULT_DEPTHS))
    lengths = resolve_probe_lengths(
        explicit_lengths=explicit_lengths,
        window_threshold=window_threshold,
        max_model_len=args.max_model_len,
    )

    baseline_report = None
    if args.baseline_report:
        baseline_report = _load_json_object(pathlib.Path(args.baseline_report),
                                            "baseline_report")

    report = run_needle_suite(
        base_url=args.base_url,
        model=args.model,
        lengths=lengths,
        depths=depths,
        seed=args.seed,
        max_tokens=args.max_tokens,
        chat=not args.no_chat,
        disable_thinking=not args.allow_thinking,
        timeout_s=args.timeout_s,
        min_recall=DEFAULT_MIN_NEEDLE_RECALL,
        max_drop_vs_baseline=DEFAULT_MAX_NEEDLE_DROP,
        baseline_report=baseline_report,
    )
    report["window_threshold"] = window_threshold
    _write_out(args.out, report)
    if report["verdict"] == "PASS":
        return 0
    if report["verdict"] == "FAIL":
        return 1
    return 2


def _cmd_verdict(args: argparse.Namespace) -> int:
    contract = classify_change(
        change_kind=args.change_kind,
        baseline_cmd=args.baseline_cmd,
        candidate_cmd=args.candidate_cmd,
        has_code_patch=args.has_code_patch,
    )

    needle_report = None
    if args.needle_report:
        needle_report = _load_json_object(pathlib.Path(args.needle_report),
                                          "needle_report")

    parity_verdict = args.parity_verdict
    if args.parity_report:
        parity_doc = _load_json_object(pathlib.Path(args.parity_report),
                                       "parity_report")
        parity_verdict = str(parity_doc.get("verdict") or "").upper() or None

    smoke_verdict = args.smoke_verdict

    task_result = None
    base_score = args.baseline_task_score
    cand_score = args.candidate_task_score
    base_n = args.baseline_sample_len
    cand_n = args.candidate_sample_len
    task_name = args.task_name

    if args.baseline_task_file:
        parsed = parse_task_accuracy_source(pathlib.Path(
            args.baseline_task_file),
                                            task_name=task_name)
        base_score = parsed["score"]
        if base_n is None:
            base_n = parsed.get("sample_len")
        task_name = parsed.get("task") or task_name

    if args.candidate_task_file:
        parsed = parse_task_accuracy_source(pathlib.Path(
            args.candidate_task_file),
                                            task_name=task_name)
        cand_score = parsed["score"]
        if cand_n is None:
            cand_n = parsed.get("sample_len")
        task_name = parsed.get("task") or task_name

    if base_score is not None and cand_score is not None:
        task_result = evaluate_task_accuracy(
            baseline_score=base_score,
            candidate_score=cand_score,
            baseline_sample_len=base_n,
            candidate_sample_len=cand_n,
            task=task_name,
            max_drop_pp=MAX_TASK_DROP_PP,
        )
    elif base_score is not None or cand_score is not None:
        missing_side = ("baseline" if base_score is None else "candidate")
        task_result = {
            "gate": "task_accuracy",
            "task": task_name,
            "baseline_score": base_score,
            "candidate_score": cand_score,
            "baseline_sample_len": base_n,
            "candidate_sample_len": cand_n,
            "delta_pp": None,
            "max_drop_pp": MAX_TASK_DROP_PP,
            "verdict": "INCOMPLETE",
            "fail_reasons": [],
            "incomplete_reasons": [f"missing_{missing_side}_task_score"],
        }

    report = evaluate_verdict(
        contract=contract,
        stage=args.stage,
        needle_report=needle_report,
        task_result=task_result,
        parity_verdict=parity_verdict,
        smoke_verdict=smoke_verdict,
    )
    _write_out(args.out, report)
    if report["verdict"] == "PASS":
        return 0
    if report["verdict"] == "FAIL":
        return 1
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(
        "Deterministic harness-owned accuracy gate for TPU inference "
        "hill-climbing."))
    sub = parser.add_subparsers(dest="command", required=True)

    p_cls = sub.add_parser(
        "classify",
        help="Classify a change and print its fixed accuracy gate contract.",
    )
    p_cls.add_argument(
        "--change-kind",
        default="auto",
        choices=CHANGE_KINDS,
    )
    p_cls.add_argument("--baseline-cmd", default="")
    p_cls.add_argument("--candidate-cmd", default="")
    p_cls.add_argument("--has-code-patch", action="store_true")
    p_cls.add_argument("--out", default=None)
    p_cls.set_defaults(func=_cmd_classify)

    p_needle = sub.add_parser(
        "needle",
        help="Run deterministic multi-depth long-context needle retrieval.",
    )
    p_needle.add_argument("--base-url", required=True)
    p_needle.add_argument("--model", required=True)
    p_needle.add_argument("--hf-config", default=None)
    p_needle.add_argument("--window-threshold", type=int, default=0)
    p_needle.add_argument("--max-model-len", type=int, default=9216)
    p_needle.add_argument(
        "--lengths",
        default=None,
        help=
        "Comma-separated target prompt token lengths (auto-sized if omitted).",
    )
    p_needle.add_argument(
        "--depths",
        default=None,
        help=
        "Comma-separated needle depths in [0,1] (default: 0.15,0.50,0.85).",
    )
    p_needle.add_argument("--seed", type=int, default=42)
    p_needle.add_argument("--max-tokens", type=int, default=256)
    p_needle.add_argument("--no-chat", action="store_true")
    p_needle.add_argument("--allow-thinking", action="store_true")
    p_needle.add_argument("--timeout-s", type=float, default=300.0)
    p_needle.add_argument("--baseline-report", default=None)
    p_needle.add_argument("--out", default=None)
    p_needle.set_defaults(func=_cmd_needle)

    p_ver = sub.add_parser(
        "verdict",
        help="Evaluate gate evidence under the fixed harness contract.",
    )
    p_ver.add_argument(
        "--change-kind",
        default="auto",
        choices=CHANGE_KINDS,
    )
    p_ver.add_argument("--baseline-cmd", default="")
    p_ver.add_argument("--candidate-cmd", default="")
    p_ver.add_argument("--has-code-patch", action="store_true")
    p_ver.add_argument("--stage",
                       default="candidate",
                       choices=("candidate", "final"))
    p_ver.add_argument("--needle-report", default=None)
    p_ver.add_argument("--parity-report", default=None)
    p_ver.add_argument("--parity-verdict",
                       default=None,
                       choices=("PASS", "FAIL", "UNVERIFIED"))
    p_ver.add_argument("--smoke-verdict",
                       default=None,
                       choices=("PASS", "FAIL"))
    p_ver.add_argument("--baseline-task-score", type=float, default=None)
    p_ver.add_argument("--candidate-task-score", type=float, default=None)
    p_ver.add_argument("--baseline-task-file", default=None)
    p_ver.add_argument("--candidate-task-file", default=None)
    p_ver.add_argument("--baseline-sample-len", type=int, default=None)
    p_ver.add_argument("--candidate-sample-len", type=int, default=None)
    p_ver.add_argument("--task-name", default="mmlu_pro")
    p_ver.add_argument("--out", default=None)
    p_ver.set_defaults(func=_cmd_verdict)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        err_report = {
            "verdict": "INCOMPLETE",
            "error": str(exc),
        }
        sys.stderr.write(json.dumps(err_report, indent=2) + "\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
