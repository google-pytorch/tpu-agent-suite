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
"""Pre-verify hook that stages bounded, UTF-8-safe judge inputs.

Reads `${LOGS_DIR}/agent/trajectory.json` and `${LOGS_DIR}/artifacts/` without
mutating either, and writes:
  - `${LOGS_DIR}/verifier/judge_inputs/trajectory.txt` (<= 1 MiB)
  - `${LOGS_DIR}/verifier/judge_inputs/onboarding_artifacts/*` (<= 300 KB total)
  - `${LOGS_DIR}/verifier/judge_inputs_meta.json` (merged by post_verify)

Judge TOMLs attach these staged paths via `[judge].files` (with
`prompt_template = "llm_trajectory_prompt.txt"` or
`"../llm_trajectory_prompt.txt"` in standalone `tests/` dirs) instead of
`atif-trajectory`, so RewardKit sends them verbatim without applying a second
flat per-block head-truncation pass or exceeding Gemini's 1M-token window.
"""

from __future__ import annotations

import codecs
import fnmatch
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

# Stay strictly below RewardKit's 1 MiB (1,048,576 B) per-file skip threshold.
_REWARDKIT_FILE_CEILING = 1_040_000
DEFAULT_MAX_TRAJ_BYTES = 1_000_000
DEFAULT_MAX_ARTIFACTS_BYTES = 300_000
_INDEX_RESERVE_BYTES = 4_096
_MIN_INDEX_BYTES = 1_024
_BINARY_SNIFF_BYTES = 8_192
_SKIPPED_DIR_COUNT_LIMIT = 10_000
_MAX_FILENAME_BYTES = 255
_MAX_PRESERVED_EXT_BYTES = 32
_INDEX_FILENAME = "_OMITTED_FILES_INDEX.txt"

# Explicit non-recursive directories under `${LOGS_DIR}/artifacts/` whose
# deliverables are eligible for staging. Nested trace, sweep, and diagnostic
# directories (e.g. `tpu-diagnostics/`, `tpu-kernel-development/`,
# `tpu-performance-optimization/`, `tpu-serving-bench/*/sweep/`) are never
# descended into; instead they are recorded as one-line summaries in
# `_OMITTED_FILES_INDEX.txt`.
DELIVERABLE_DIRS = (
    "",
    "onboarding",
    "onboarding/verification",
    "tpu-model-onboarding",
    "tpu-serving-bench",
)

# Priority tier 1 filename patterns matched via fnmatch inside every
# DELIVERABLE_DIRS entry. High-value onboarding, serving, and verification
# deliverables are prioritized ahead of general tier-2 text files during
# water-fill compaction.
TIER1_PATTERNS = (
    "REPORT.md",
    "REPRODUCE.md",
    "job_log.md",
    "versions.md",
    "versions.json",
    "benchmark_results.json",
    "benchmark_report.md",
    "serving_summary.json",
    "benchmark_summary.json",
    "serving_bench_request.json",
    "validation.json",
    "*completion*.json",
    "*completion*.txt",
    "health.json",
    "bench_*.md",
    "bench_*.json",
)

# Priority tier 1 filenames staged from one-level-deep per-arm directories
# `tpu-serving-bench/<label>/` (other files and nested dirs are summarized in
# `_OMITTED_FILES_INDEX.txt`).
SERVING_BENCH_SUBDIR_TIER1 = frozenset({
    "REPORT.md",
    "serving_bench_request.json",
})

# Known binary, media, document, archive, and checkpoint extensions excluded
# from tier 2. Any other readable UTF-8 text file directly inside
# DELIVERABLE_DIRS (including .py, .log, .toml, .jsonl, and extensionless
# files) is eligible for tier 2 and validated for valid UTF-8 without null
# bytes before staging.
EXCLUDED_BINARY_EXTENSIONS = frozenset({
    ".html",
    ".htm",
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".bmp",
    ".ico",
    ".svg",
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".bin",
    ".npy",
    ".npz",
    ".pb",
    ".xplane",
    ".gz",
    ".bz2",
    ".xz",
    ".zst",
    ".zip",
    ".tar",
    ".tgz",
    ".whl",
    ".so",
    ".o",
    ".a",
    ".pyc",
    ".pyo",
    ".sqlite",
    ".db",
    ".parquet",
    ".arrow",
    ".feather",
    ".mp4",
    ".wav",
    ".mp3",
})


def _env_int(name: str, default: int) -> int:
    """Reads a non-negative integer env var, falling back to default if invalid."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        return default


def _remove_path(path: Path) -> None:
    """Removes a symlink, file, or directory tree without following symlinks."""
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _sanitize_utf8(text: str) -> str:
    """Replaces lone UTF-16 surrogates so UTF-8 encoding never raises."""
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _sanitize_index_entry(entry: str) -> str:
    """Escapes newlines and surrogates so filenames cannot forge index lines."""
    return _sanitize_utf8(entry).replace("\r", "\\r").replace("\n", "\\n")


def _fit_filename_bytes(stem: str, suffix: str, max_bytes: int) -> str:
    """Trims stem on a UTF-8 boundary so stem + suffix fits in max_bytes."""
    suffix_b = len(suffix.encode("utf-8", errors="replace"))
    stem_budget = max(1, max_bytes - suffix_b)
    stem_raw = stem.encode("utf-8", errors="replace")
    if len(stem_raw) <= stem_budget:
        return stem_raw.decode("utf-8") + suffix
    return stem_raw[:stem_budget].decode("utf-8", errors="ignore") + suffix


def _safe_flat_name(rel: str, used_names: set[str]) -> str:
    """Builds a unique, <= 255-byte UTF-8 filename preserving extension."""
    raw_flat = _sanitize_utf8(rel.replace("/", "__"))
    stem, ext = os.path.splitext(raw_flat)
    if len(ext.encode("utf-8")) > _MAX_PRESERVED_EXT_BYTES:
        stem, ext = raw_flat, ""
    if len(raw_flat.encode("utf-8")) > _MAX_FILENAME_BYTES:
        digest = hashlib.sha256(rel.encode("utf-8",
                                           errors="replace")).hexdigest()[:12]
        candidate = _fit_filename_bytes(stem, f"_{digest}{ext}",
                                        _MAX_FILENAME_BYTES)
        base_stem = candidate[:-len(ext)] if ext else candidate
    else:
        candidate = raw_flat
        base_stem = stem
    if candidate in used_names:
        idx = 2
        while True:
            candidate = _fit_filename_bytes(base_stem, f"_{idx}{ext}",
                                            _MAX_FILENAME_BYTES)
            if candidate not in used_names:
                break
            idx += 1
    used_names.add(candidate)
    return candidate


def _truncate_bytes(text: str, max_bytes: int) -> str:
    """Truncates text to <= max_bytes UTF-8, keeping 60% head and 40% tail."""
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= max_bytes:
        return raw.decode("utf-8")
    if max_bytes <= 0:
        return ""
    if max_bytes <= 3:
        return "." * max_bytes
    est_marker = f" [+{len(raw) - max_bytes}B] "
    avail = max_bytes - len(est_marker.encode("utf-8"))
    if avail < 16:
        return raw[:max_bytes - 3].decode("utf-8", errors="ignore") + "..."
    for _ in range(2):
        head_n = int(avail * 0.6)
        tail_n = avail - head_n
        head = raw[:head_n].decode("utf-8", errors="ignore")
        tail = raw[-tail_n:].decode("utf-8",
                                    errors="ignore") if tail_n > 0 else ""
        omitted = len(raw) - len(head.encode("utf-8")) - len(
            tail.encode("utf-8"))
        out = f"{head} [+{omitted}B] {tail}"
        excess = len(out.encode("utf-8")) - max_bytes
        if excess <= 0:
            return out
        avail -= excess
        if avail < 16:
            break
    return raw[:max_bytes - 3].decode("utf-8", errors="ignore") + "..."


def _waterfill(lengths: list[int], budget: int) -> list[int]:
    """Allocates <= budget across items; short items donate surplus to longer ones."""
    n = len(lengths)
    caps = [0] * n
    rem = max(0, budget)
    for pos, idx in enumerate(sorted(range(n), key=lengths.__getitem__)):
        alloc = min(lengths[idx], rem // (n - pos))
        caps[idx] = alloc
        rem -= alloc
    return caps


def _content_to_str(value: Any) -> str:
    """Flattens ATIF string or multimodal content list to plain text."""
    if not isinstance(value, list):
        return "" if value is None else str(value)
    parts: list[str] = []
    for part in value:
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype == "text":
            parts.append(str(part.get("text", "")))
        elif ptype in ("image", "audio"):
            parts.append(f"[{ptype}]")
    return " ".join(parts)


def _extract_step(step: dict[str, Any]) -> tuple[str, list[tuple[str, str]]]:
    """Extracts the header and prefixed text blocks of one ATIF step."""
    hdr = _sanitize_utf8(
        f"### Step {step.get('step_id', '?')} [{step.get('source', '?')}]")
    blocks: list[tuple[str, str]] = []
    msg = _sanitize_utf8(_content_to_str(step.get("message")))
    if msg:
        blocks.append(("", msg))
    reasoning = step.get("reasoning_content")
    if reasoning:
        blocks.append(("[reasoning] ", _sanitize_utf8(str(reasoning))))
    tool_calls = step.get("tool_calls")
    for tc in (tool_calls if isinstance(tool_calls, list) else []):
        if not isinstance(tc, dict):
            continue
        name = tc.get("function_name", "unknown")
        args = tc.get("arguments", {})
        if isinstance(args, dict):
            arg_str = ", ".join(
                f'{k}="{v}"' if isinstance(v, str) else f"{k}={v}"
                for k, v in args.items())
        else:
            arg_str = str(args)
        blocks.append(("[tool_call] ", _sanitize_utf8(f"{name}({arg_str})")))
    obs = step.get("observation")
    results = obs.get("results") if isinstance(obs, dict) else None
    for res in (results if isinstance(results, list) else []):
        if isinstance(res, dict):
            body = _sanitize_utf8(_content_to_str(res.get("content")))
            if body:
                blocks.append(("[result] ", body))
    return hdr, blocks


def _overhead_bytes(
    header: str,
    extracted: list[tuple[str, list[tuple[str, str]]]],
) -> int:
    """Computes UTF-8 framing bytes (headers, prefixes, newlines)."""
    total = len(header.encode("utf-8")) + 2 * max(0, len(extracted) - 1)
    for hdr, blocks in extracted:
        total += len(hdr.encode("utf-8"))
        total += sum(1 + len(pfx.encode("utf-8")) for pfx, _ in blocks)
    return total


def render_bounded_trajectory(
    data: dict[str, Any],
    max_bytes: int,
) -> tuple[str, dict[str, Any]]:
    """Renders an ATIF trajectory dict into <= max_bytes of UTF-8 text."""
    agent_obj = data.get("agent")
    agent = (_sanitize_utf8(str(agent_obj.get("name") or "unknown"))
             if isinstance(agent_obj, dict) else "unknown")
    raw_steps_list = data.get("steps")
    extracted = [
        _extract_step(s)
        for s in (raw_steps_list if isinstance(raw_steps_list, list) else [])
        if isinstance(s, dict)
    ]
    raw_steps = len(extracted)
    header = f"## Agent Trajectory ({raw_steps} steps, agent: {agent})\n"
    raw_body_bytes = sum(
        len(body.encode("utf-8")) for _, blocks in extracted
        for _, body in blocks)
    overhead = _overhead_bytes(header, extracted)
    raw_bytes = overhead + raw_body_bytes

    # Only sample steps if the trajectory exceeds max_bytes and headers/prefixes
    # alone consume >50% of the budget.
    if raw_bytes > max_bytes and overhead > max_bytes // 2 and raw_steps > 2:
        target_steps = max(
            2, int(raw_steps * (max_bytes * 0.45) / max(1, overhead)))
        edge = min(max(1, target_steps // 4), 100)
        keep = set(range(edge)) | set(range(raw_steps - edge, raw_steps))
        middle = range(edge, raw_steps - edge)
        slots = max(0, target_steps - len(keep))
        if slots and middle:
            if slots >= len(middle):
                keep.update(middle)
            else:
                keep.update(middle[i * len(middle) // slots]
                            for i in range(slots))
        extracted = [extracted[i] for i in sorted(keep)]
        header = (f"## Agent Trajectory ({len(extracted)}/{raw_steps} "
                  f"steps sampled, agent: {agent})\n")
        overhead = _overhead_bytes(header, extracted)

    flat_lens = [
        len(body.encode("utf-8")) for _, blocks in extracted
        for _, body in blocks
    ]
    compacted = raw_bytes > max_bytes or len(extracted) < raw_steps
    caps = (iter(_waterfill(flat_lens, max(0, max_bytes - overhead)))
            if compacted else iter(flat_lens))

    rendered_steps: list[str] = []
    for hdr, blocks in extracted:
        lines = [hdr]
        for pfx, body in blocks:
            cap = next(caps)
            lines.append(
                f"{pfx}{_truncate_bytes(body, cap) if compacted else body}")
        rendered_steps.append("\n".join(lines))

    rendered = header + "\n\n".join(rendered_steps)
    if len(rendered.encode("utf-8")) > max_bytes:
        rendered = _truncate_bytes(rendered, max_bytes)
        compacted = True

    return rendered, {
        "compacted": compacted,
        "raw_steps": raw_steps,
        "out_steps": len(extracted),
        "raw_bytes": raw_bytes,
        "out_bytes": len(rendered.encode("utf-8")),
        "max_bytes": max_bytes,
    }


def _is_within(base_resolved: Path, target_resolved: Path) -> bool:
    """Returns True when target_resolved stays inside base_resolved."""
    try:
        return (os.path.commonpath([str(base_resolved),
                                    str(target_resolved)
                                    ]) == str(base_resolved))
    except ValueError:
        return False


def _is_tier1_name(name: str) -> bool:
    """Returns True if filename matches any priority Tier-1 pattern."""
    return any(fnmatch.fnmatchcase(name, pat) for pat in TIER1_PATTERNS)


def _trim_leading_utf8_cont(data: bytes) -> bytes:
    """Drops up to 3 leading UTF-8 continuation bytes after a mid-char seek."""
    idx = 0
    while idx < len(data) and idx < 3 and (data[idx] & 0xC0) == 0x80:
        idx += 1
    return data[idx:]


def _decode_head_utf8(data: bytes, at_eof: bool) -> str | None:
    """Decodes a UTF-8 head slice, dropping only an incomplete trailing char."""
    if b"\x00" in data:
        return None
    try:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
        return decoder.decode(data, final=at_eof)
    except UnicodeDecodeError:
        return None


def _decode_tail_utf8(data: bytes, from_start: bool) -> str | None:
    """Decodes a UTF-8 tail slice, trimming split leading continuation bytes."""
    if b"\x00" in data:
        return None
    trimmed = data if from_start else _trim_leading_utf8_cont(data)
    try:
        return trimmed.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return None


def _sniff_utf8_text(path: Path, st_size: int) -> bool:
    """Checks head (and tail for large files) for null bytes or invalid UTF-8."""
    if st_size == 0:
        return True
    with path.open("rb") as fh:
        if st_size <= _BINARY_SNIFF_BYTES:
            sample = fh.read(_BINARY_SNIFF_BYTES)
            return _decode_head_utf8(sample, at_eof=True) is not None
        half = _BINARY_SNIFF_BYTES // 2
        head = fh.read(half)
        if _decode_head_utf8(head, at_eof=False) is None:
            return False
        tail_offset = max(0, st_size - half)
        fh.seek(tail_offset)
        tail = fh.read(half)
        return _decode_tail_utf8(tail,
                                 from_start=(tail_offset == 0)) is not None


def _read_bounded_utf8_file(
    path: Path,
    st_size: int,
    cap: int,
) -> tuple[str, bool] | None:
    """Reads <= cap UTF-8 bytes from path, using seek for head/tail when > cap.

    Returns (text, truncated), or None if the read bytes contain null bytes or
    invalid UTF-8. Raises OSError on filesystem read failure.
    """
    if st_size <= cap:
        raw = path.read_bytes()
        if b"\x00" in raw:
            return None
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return None
        if len(raw) <= cap:
            return text, False
        return _truncate_bytes(text, cap), True

    if cap <= 0:
        return "", True
    if cap <= 3:
        return "." * cap, True

    est_marker = f"\n... [truncated {st_size} bytes] ...\n"
    avail = cap - len(est_marker.encode("utf-8"))
    with path.open("rb") as fh:
        if avail < 16:
            head_raw = fh.read(cap)
            head = _decode_head_utf8(head_raw,
                                     at_eof=(len(head_raw) >= st_size))
            if head is None:
                return None
            prefix = _decode_head_utf8(
                head_raw[:max(0, cap - 3)],
                at_eof=False,
            ) or ""
            return prefix + "...", True

        head_n = int(avail * 0.6)
        tail_n = avail - head_n
        head_raw = fh.read(head_n)
        head = _decode_head_utf8(head_raw, at_eof=(len(head_raw) >= st_size))
        if head is None:
            return None
        tail_offset = max(0, st_size - tail_n)
        fh.seek(tail_offset)
        tail_raw = fh.read(tail_n)
        tail = _decode_tail_utf8(tail_raw, from_start=(tail_offset == 0))
        if tail is None:
            return None
        omitted_bytes = max(
            0,
            st_size - len(head.encode("utf-8")) - len(tail.encode("utf-8")),
        )
        out = f"{head}\n... [truncated {omitted_bytes} bytes] ...\n{tail}"
        if len(out.encode("utf-8")) > cap:
            out = _truncate_bytes(out, cap)
        return out, True


def _summarize_skipped_dir(dir_path: Path, rel: str) -> str:
    """Returns a one-line summary for a skipped, excluded, or nested directory."""
    count = 0
    capped = False
    stack: list[Path] = [dir_path]
    while stack and not capped:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    if entry.name.startswith("."):
                        continue
                    try:
                        is_sub = entry.is_dir(follow_symlinks=False)
                    except OSError:
                        continue
                    if is_sub:
                        stack.append(Path(entry.path))
                    else:
                        count += 1
                        if count >= _SKIPPED_DIR_COUNT_LIMIT:
                            capped = True
                            break
        except OSError:
            if cur == dir_path:
                return f"{rel}/ (unreadable)"
            continue
    if capped:
        return f"{rel}/ ({count}+ files, not staged)"
    unit = "file" if count == 1 else "files"
    return f"{rel}/ ({count} {unit}, not staged)"


def _allocate_tiered_caps(
    tier1_lens: list[int],
    tier2_lens: list[int],
    budget: int,
) -> list[int]:
    """Water-fills budget across tier 1 and tier 2 with priority for tier 1."""
    if not tier2_lens:
        return _waterfill(tier1_lens, budget)
    if not tier1_lens:
        return _waterfill(tier2_lens, budget)
    t1_total = sum(tier1_lens)
    t2_total = sum(tier2_lens)
    # Give tier 1 up to max(70% of budget, budget minus tier 2), while
    # preserving up to 30% for tier 2 so huge tier-1 reports cannot starve
    # small tier-2 deliverables.
    t1_budget = min(t1_total, max(budget - t2_total, int(budget * 0.7)))
    t1_caps = _waterfill(tier1_lens, t1_budget)
    t2_caps = _waterfill(tier2_lens, max(0, budget - sum(t1_caps)))
    return t1_caps + t2_caps


def _render_omitted_index(
    omitted: list[str],
    truncated: list[str],
    max_bytes: int,
) -> str:
    """Formats _OMITTED_FILES_INDEX.txt with counts, guidance, and omitted-first order."""
    header = (
        f"# Staged Artifacts Index (omitted: {len(omitted)}, truncated: {len(truncated)})\n"
        "# Note: onboarding_artifacts/ holds flattened copies from /logs/artifacts/ (`__` means `/`).\n"
        "# Check each entry's parenthesized reason: `truncated`, `budget exhausted`,\n"
        "# `binary/excluded format`, `not staged`, and `alias of ...` entries existed on disk\n"
        "# (cut or skipped for budget/scope - do not claim they were never created).\n"
        "# `broken symlink`, `escapes artifacts dir`, `binary/non-UTF-8`, and `unreadable`\n"
        "# entries are NOT valid deliverables and their contents are not evidence.\n"
        "# Cross-check trajectory.txt when available rather than guessing missing contents.\n"
    )
    entries = ([f"- omitted: {_sanitize_index_entry(r)}" for r in omitted] +
               [f"- truncated: {_sanitize_index_entry(r)}" for r in truncated])
    full = header + "\n".join(entries) + "\n"
    if len(full.encode("utf-8")) <= max_bytes:
        return full

    hdr_bytes = len(header.encode("utf-8"))
    rem = max_bytes - hdr_bytes
    if rem <= 0:
        return _truncate_bytes(header, max_bytes)

    marker_reserve = len(
        f"... [{len(entries)} more entries omitted] ...\n".encode("utf-8"))
    avail = rem - marker_reserve
    if avail <= 0:
        unit = "entry" if len(entries) == 1 else "entries"
        marker = f"... [{len(entries)} {unit} omitted] ...\n"
        if hdr_bytes + len(marker.encode("utf-8")) <= max_bytes:
            return header + marker
        return _truncate_bytes(header, max_bytes)

    head_budget = int(avail * 0.6)
    tail_budget = avail - head_budget

    head_lines: list[str] = []
    used_head = 0
    for line in entries:
        line_b = len((line + "\n").encode("utf-8"))
        if used_head + line_b > head_budget:
            break
        head_lines.append(line)
        used_head += line_b

    remaining_entries = entries[len(head_lines):]
    tail_lines_rev: list[str] = []
    used_tail = 0
    eff_tail_budget = tail_budget + (head_budget - used_head)
    for line in reversed(remaining_entries):
        line_b = len((line + "\n").encode("utf-8"))
        if used_tail + line_b > eff_tail_budget:
            break
        tail_lines_rev.append(line)
        used_tail += line_b
    tail_lines = list(reversed(tail_lines_rev))

    dropped = len(entries) - len(head_lines) - len(tail_lines)
    parts: list[str] = [header.rstrip("\n")]
    parts.extend(head_lines)
    if dropped > 0:
        unit = "entry" if dropped == 1 else "entries"
        parts.append(f"... [{dropped} more {unit} omitted] ...")
    parts.extend(tail_lines)
    out = "\n".join(parts) + "\n"
    if len(out.encode("utf-8")) > max_bytes:
        return _truncate_bytes(out, max_bytes)
    return out


def stage_onboarding_artifacts(
    artifacts_dir: Path,
    dst_dir: Path,
    max_bytes: int,
) -> dict[str, Any]:
    """Copies bounded UTF-8 deliverables into a flat, byte-capped directory."""
    if dst_dir.is_symlink():
        dst_dir.unlink()
    dst_dir.mkdir(parents=True, exist_ok=True)
    if not artifacts_dir.is_dir():
        note = (
            "# Staged Artifacts Index (omitted: 0, truncated: 0)\n"
            "# Note: /logs/artifacts was not present when stage_judge_inputs.py ran.\n"
        )
        (dst_dir / _INDEX_FILENAME).write_text(note, encoding="utf-8")
        return {
            "present": False,
            "compacted": False,
            "kept": [],
            "truncated": [],
            "omitted": [],
            "out_bytes": len(note.encode("utf-8")),
            "max_bytes": max_bytes,
        }

    base_resolved = artifacts_dir.resolve()
    deliverable_dir_set = {d for d in DELIVERABLE_DIRS if d}
    tier1_raw: list[tuple[str, Path, Path]] = []
    tier2_raw: list[tuple[str, Path, Path]] = []
    not_staged_files: list[tuple[str, Path, Path]] = []
    omitted: list[str] = []
    scanned_dirs: dict[Path, str] = {}
    queued_deliverable_dirs: dict[str, Path] = {"": base_resolved}

    def _scan_dir(
        subdir: Path,
        rel_dir: str,
        serving_bench_arm: bool = False,
    ) -> None:
        try:
            children = sorted(subdir.iterdir(), key=lambda p: p.name)
        except OSError:
            label = f"{rel_dir}/" if rel_dir else "/logs/artifacts/"
            omitted.append(f"{label} (unreadable)")
            return

        for child in children:
            if child.name.startswith("."):
                continue
            rel = f"{rel_dir}/{child.name}" if rel_dir else child.name
            is_link = child.is_symlink()
            try:
                resolved = child.resolve(strict=True)
            except (OSError, RuntimeError):
                reason = "broken symlink" if is_link else "unreadable"
                omitted.append(f"{rel} ({reason})")
                continue
            if not _is_within(base_resolved, resolved):
                omitted.append(f"{rel} (escapes artifacts dir)")
                continue

            if resolved.is_dir():
                if not serving_bench_arm and rel in deliverable_dir_set:
                    if resolved in scanned_dirs:
                        prev = scanned_dirs[resolved] or "."
                        omitted.append(
                            f"{rel}/ -> {prev}/ (alias of scanned dir)")
                    else:
                        queued_deliverable_dirs[rel] = resolved
                elif not serving_bench_arm and rel_dir == "tpu-serving-bench":
                    if resolved in scanned_dirs:
                        prev = scanned_dirs[resolved] or "."
                        omitted.append(
                            f"{rel}/ -> {prev}/ (alias of scanned dir)")
                    else:
                        scanned_dirs[resolved] = rel
                        _scan_dir(resolved, rel, serving_bench_arm=True)
                else:
                    omitted.append(_summarize_skipped_dir(resolved, rel))
            elif resolved.is_file():
                if serving_bench_arm:
                    if child.name in SERVING_BENCH_SUBDIR_TIER1:
                        tier1_raw.append((rel, child, resolved))
                    else:
                        not_staged_files.append((rel, child, resolved))
                elif _is_tier1_name(child.name):
                    tier1_raw.append((rel, child, resolved))
                else:
                    tier2_raw.append((rel, child, resolved))

    for rel_dir in DELIVERABLE_DIRS:
        subdir = queued_deliverable_dirs.get(rel_dir)
        if subdir is None:
            continue
        if subdir in scanned_dirs:
            prev = scanned_dirs[subdir] or "."
            omitted.append(f"{rel_dir}/ -> {prev}/ (alias of scanned dir)")
            continue
        scanned_dirs[subdir] = rel_dir
        _scan_dir(subdir, rel_dir, serving_bench_arm=False)

    seen_resolved: dict[Path, str] = {}
    alias_records: list[tuple[str, str]] = []
    tier1: list[tuple[str, Path, int]] = []
    tier2: list[tuple[str, Path, int]] = []

    def _admit_candidates(
        raw_entries: list[tuple[str, Path, Path]],
        target: list[tuple[str, Path, int]],
        check_excluded_ext: bool,
    ) -> None:
        for rel, path, resolved in raw_entries:
            if resolved in seen_resolved:
                alias_records.append((rel, seen_resolved[resolved]))
                continue
            try:
                st_size = resolved.stat().st_size
            except OSError:
                seen_resolved[resolved] = rel
                omitted.append(f"{rel} (unreadable)")
                continue
            if (check_excluded_ext
                    and path.suffix.lower() in EXCLUDED_BINARY_EXTENSIONS):
                seen_resolved[resolved] = rel
                omitted.append(f"{rel} ({st_size} B, binary/excluded format)")
                continue
            try:
                is_text = _sniff_utf8_text(resolved, st_size)
            except OSError:
                seen_resolved[resolved] = rel
                omitted.append(f"{rel} ({st_size} B, unreadable)")
                continue
            seen_resolved[resolved] = rel
            if not is_text:
                omitted.append(f"{rel} ({st_size} B, binary/non-UTF-8)")
                continue
            target.append((rel, resolved, st_size))

    _admit_candidates(tier1_raw, tier1, check_excluded_ext=False)
    _admit_candidates(tier2_raw, tier2, check_excluded_ext=True)
    for rel, _, resolved in not_staged_files:
        if resolved in seen_resolved:
            alias_records.append((rel, seen_resolved[resolved]))
            continue
        seen_resolved[resolved] = rel
        try:
            st_size = resolved.stat().st_size
            omitted.append(f"{rel} ({st_size} B, not staged)")
        except OSError:
            omitted.append(f"{rel} (unreadable)")

    matched = tier1 + tier2
    total_raw = sum(size for _, _, size in matched)
    need_index = bool(omitted or alias_records or total_raw > max_bytes
                      or any(size > _REWARDKIT_FILE_CEILING
                             for _, _, size in matched))
    reserve = (min(_INDEX_RESERVE_BYTES,
                   max(max_bytes // 5, min(max_bytes, _MIN_INDEX_BYTES)))
               if need_index else 0)
    caps = _allocate_tiered_caps(
        [size for _, _, size in tier1],
        [size for _, _, size in tier2],
        max(0, max_bytes - reserve),
    )

    kept: list[str] = []
    truncated: list[str] = []
    budget_dropped = False
    used_names: set[str] = {_INDEX_FILENAME}
    out_bytes = 0
    for (rel, resolved, raw_n), cap in zip(matched, caps):
        cap = min(cap, _REWARDKIT_FILE_CEILING)
        if cap == 0 and raw_n > 0:
            budget_dropped = True
            omitted.append(f"{rel} ({raw_n} B, budget exhausted)")
            continue
        try:
            read_res = _read_bounded_utf8_file(resolved, raw_n, cap)
        except OSError:
            omitted.append(f"{rel} ({raw_n} B, unreadable)")
            continue
        if read_res is None:
            omitted.append(f"{rel} ({raw_n} B, binary/non-UTF-8)")
            continue
        staged_text, was_truncated = read_res
        (truncated if was_truncated else kept).append(rel)
        flat_name = _safe_flat_name(rel, used_names)
        (dst_dir / flat_name).write_text(staged_text, encoding="utf-8")
        out_bytes += len(staged_text.encode("utf-8"))

    staged_set = set(kept) | set(truncated)
    for alias_rel, canonical_rel in alias_records:
        if canonical_rel in staged_set:
            omitted.append(
                f"{alias_rel} -> {canonical_rel} (alias of staged file)")
        else:
            omitted.append(
                f"{alias_rel} -> {canonical_rel} (alias of omitted file)")

    if omitted or truncated:
        index_cap = max(
            min(_INDEX_RESERVE_BYTES, max(0, max_bytes - out_bytes)),
            _MIN_INDEX_BYTES,
        )
        idx_text = _render_omitted_index(omitted, truncated, index_cap)
        (dst_dir / _INDEX_FILENAME).write_text(idx_text, encoding="utf-8")
        out_bytes += len(idx_text.encode("utf-8"))

    return {
        "present": True,
        "compacted": bool(truncated or budget_dropped),
        "kept": kept,
        "truncated": truncated,
        "omitted": omitted,
        "out_bytes": out_bytes,
        "max_bytes": max_bytes,
    }


def stage_inputs(
    logs_dir: Path,
    max_traj_bytes: int = DEFAULT_MAX_TRAJ_BYTES,
    max_artifacts_bytes: int = DEFAULT_MAX_ARTIFACTS_BYTES,
) -> dict[str, Any]:
    """Stages bounded trajectory and onboarding artifacts under verifier/."""
    capped_traj = min(max(0, max_traj_bytes), _REWARDKIT_FILE_CEILING)
    capped_arts = max(0, max_artifacts_bytes)

    verifier_dir = logs_dir / "verifier"
    out_dir = verifier_dir / "judge_inputs"
    _remove_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta: dict[str, Any] = {"trajectory": {"present": False}}
    raw_traj = logs_dir / "agent" / "trajectory.json"
    if not raw_traj.is_file():
        alt_traj = logs_dir / "trajectory.json"
        if alt_traj.is_file():
            raw_traj = alt_traj

    traj_out = out_dir / "trajectory.txt"
    if raw_traj.is_file():
        try:
            data = json.loads(raw_traj.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("trajectory root is not a JSON object")
            text, stats = render_bounded_trajectory(data,
                                                    max_bytes=capped_traj)
            traj_out.write_text(text, encoding="utf-8")
            meta["trajectory"] = {"present": True, **stats}
        except (OSError, ValueError, TypeError) as exc:
            msg = _sanitize_utf8(f"(trajectory.json unreadable: {exc})\n")
            traj_out.write_text(_truncate_bytes(msg, capped_traj),
                                encoding="utf-8")
            meta["trajectory"] = {
                "present": True,
                "compacted": False,
                "error": str(exc),
                "max_bytes": capped_traj,
            }
    else:
        traj_out.write_text("(no trajectory.json found)\n", encoding="utf-8")

    meta["artifacts"] = stage_onboarding_artifacts(
        logs_dir / "artifacts",
        out_dir / "onboarding_artifacts",
        capped_arts,
    )
    meta_path = verifier_dir / "judge_inputs_meta.json"
    _remove_path(meta_path)
    meta_path.write_text(
        json.dumps(meta, indent=2),
        encoding="utf-8",
    )
    return meta


def main() -> int:
    logs_dir = Path(os.environ.get("LOGS_DIR") or "/logs")
    max_traj = _env_int("JUDGE_MAX_TRAJ_BYTES", DEFAULT_MAX_TRAJ_BYTES)
    max_arts = _env_int("JUDGE_MAX_ARTIFACTS_BYTES",
                        DEFAULT_MAX_ARTIFACTS_BYTES)
    stage_inputs(
        logs_dir=logs_dir,
        max_traj_bytes=max_traj,
        max_artifacts_bytes=max_arts,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
