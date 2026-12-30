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
"""PR diff and repository denylist scanner for internal references."""

from __future__ import annotations

import argparse
import base64
import dataclasses
import fnmatch
import hashlib
import multiprocessing
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "google" / "denylist.yaml"
CACHE_CONFIG_PATH = (Path.home() / ".cache" / "tpu-agent-suite" /
                     "denylist.yaml")
ENV_DENYLIST_B64 = "INTERNAL_DENYLIST_B64"
_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


@dataclasses.dataclass(frozen=True)
class Rule:
    """A compiled denylist regex rule."""

    id: str
    regex: re.Pattern[str]
    description: str
    # Self-test samples. Each sample is checked on its own, so a rule with
    # several alternatives can give one sample per alternative.
    must_match: tuple[str, ...] = ()
    must_not_match: tuple[str, ...] = ()


def _esc(s: str) -> str:
    return s.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


@dataclasses.dataclass(frozen=True)
class Finding:
    """One denylist match in a specific file and 1-based line."""

    rule_id: str
    file: str
    line: int
    matched: str
    description: str

    def format(self, github: bool = False, redact: bool = False) -> str:
        detail = (
            f"[{self.rule_id}] {self.description}" if redact else
            f"[{self.rule_id}] matched {self.matched!r} -- {self.description}")
        if not github:
            return f"{self.file}:{self.line}: {detail}"
        return f"::error file={_esc(self.file)},line={self.line}::{_esc(detail)}"


def _samples(value: str | Sequence[str] | None) -> tuple[str, ...]:
    """A `must_match` or `must_not_match` value as a tuple of samples."""
    if not value:
        return ()
    if isinstance(value, str):
        return (value, )
    return tuple(str(v) for v in value)


def load_config(
    config_path: Path = DEFAULT_CONFIG_PATH,
    env_b64: str | None = None,
) -> tuple[list[str], list[Rule]]:
    """Loads `(exclude_globs, rules)` from `$INTERNAL_DENYLIST_B64`, `config_path`, or cache."""
    b64 = (env_b64 if env_b64 is not None else os.environ.get(
        ENV_DENYLIST_B64, "")).strip()
    if b64:
        raw_text = base64.b64decode(b64).decode("utf-8")
    elif config_path.is_file():
        raw_text = config_path.read_text(encoding="utf-8")
    elif config_path == DEFAULT_CONFIG_PATH and CACHE_CONFIG_PATH.is_file():
        raw_text = CACHE_CONFIG_PATH.read_text(encoding="utf-8")
    else:
        raise FileNotFoundError(f"Denylist config not found: {config_path}")

    data = yaml.safe_load(raw_text) or {}
    excludes = list(data.get("exclude_paths", []))
    rules = [
        Rule(
            id=r["id"],
            regex=re.compile(r["pattern"],
                             0 if r.get("case_sensitive") else re.IGNORECASE),
            description=r["description"].strip(),
            must_match=_samples(r.get("must_match")),
            must_not_match=_samples(r.get("must_not_match")),
        ) for r in data.get("rules", [])
    ]
    return excludes, rules


def is_excluded(rel_path: str, exclude_globs: Sequence[str]) -> bool:
    """Returns True if `rel_path` matches any exclude glob."""
    norm = rel_path.lstrip("/")
    return any(fnmatch.fnmatch(norm, pat) for pat in exclude_globs)


def scan_line(rel_path: str, line_no: int, line: str,
              rules: Sequence[Rule]) -> list[Finding]:
    """Scans a single line against `rules`."""
    return [
        Finding(r.id, rel_path, line_no, m.group(0), r.description)
        for r in rules if (m := r.regex.search(line))
    ]


def parse_unified_diff(diff_text: str, exclude_globs: Sequence[str],
                       rules: Sequence[Rule]) -> list[Finding]:
    """Scans added lines (`+`) and added/renamed file paths in a unified diff."""
    findings: list[Finding] = []
    cur_file: str | None = None
    line_no = 0

    for raw in diff_text.splitlines():
        if raw.startswith("diff --git "):
            line_no = 0
            parts = raw.split(" b/", 1)
            target = parts[1].strip() if len(parts) == 2 else ""
            if not target or is_excluded(target, exclude_globs):
                cur_file = None
            else:
                cur_file = target
                findings.extend(scan_line(cur_file, 1, cur_file, rules))
        elif line_no == 0 and raw.startswith("+++ "):
            target = raw[4:].strip()
            target = target[2:] if target.startswith("b/") else target
            if target == "/dev/null" or is_excluded(target, exclude_globs):
                cur_file = None
            elif cur_file != target:
                cur_file = target
                findings.extend(scan_line(cur_file, 1, cur_file, rules))
        elif cur_file is None:
            continue
        elif m := _HUNK_RE.match(raw):
            line_no = int(m.group(1))
        elif line_no == 0:
            continue
        elif raw.startswith("+"):
            findings.extend(scan_line(cur_file, line_no, raw[1:], rules))
            line_no += 1
        elif not raw.startswith(("-", "\\")):
            line_no += 1

    return findings


_CHUNK_TARGET_BYTES = 512 * 1024
_PARALLEL_THRESHOLD_BYTES = 512 * 1024
_WORKER_RULES: Sequence[Rule] = ()


def _rule_needs_line_scan(rule: Rule, text: str) -> bool:
    """Returns True if `rule` could match any line in `text`."""
    pat = rule.regex.pattern
    if any(tok in pat for tok in ("^", "$", r"\A", r"\Z")):
        return True
    return rule.regex.search(text) is not None


def _scan_text_chunk(
    text: str,
    start_line: int,
    rules: Sequence[Rule],
) -> list[tuple[str, int, str, str]]:
    """Scans `text` (starting at 1-based `start_line`) and returns raw matches."""
    active = [r for r in rules if _rule_needs_line_scan(r, text)]
    if not active:
        return []
    hits: list[tuple[str, int, str, str]] = []
    for offset, line in enumerate(text.splitlines()):
        line_no = start_line + offset
        for r in active:
            if m := r.regex.search(line):
                hits.append((r.id, line_no, m.group(0), r.description))
    return hits


def _scan_worker_batch(
    batch: list[tuple[bytes, int, str]],
) -> list[tuple[bytes, list[tuple[str, int, str, str]]]]:
    """Worker entrypoint for forked multiprocessing pool."""
    rules = _WORKER_RULES
    out: list[tuple[bytes, list[tuple[str, int, str, str]]]] = []
    for digest, start_line, text in batch:
        hits = _scan_text_chunk(text, start_line, rules)
        if hits:
            out.append((digest, hits))
    return out


def _split_chunks(text: str) -> list[tuple[int, str]]:
    """Splits large text into line-aligned chunks for parallel scanning."""
    if len(text) <= _CHUNK_TARGET_BYTES:
        return [(1, text)]
    chunks: list[tuple[int, str]] = []
    lines = text.splitlines(keepends=True)
    buf: list[str] = []
    buf_len = 0
    chunk_start = 1
    for idx, line in enumerate(lines, start=1):
        buf.append(line)
        buf_len += len(line)
        if buf_len >= _CHUNK_TARGET_BYTES:
            chunks.append((chunk_start, "".join(buf)))
            buf = []
            buf_len = 0
            chunk_start = idx + 1
    if buf:
        chunks.append((chunk_start, "".join(buf)))
    return chunks


def _rel_posix(path: Path, root_resolved: Path) -> str:
    try:
        return path.relative_to(root_resolved).as_posix()
    except ValueError:
        return path.as_posix()


def _is_dir_excluded(rel_dir: str, exclude_globs: Sequence[str]) -> bool:
    return is_excluded(f"{rel_dir}/", exclude_globs)


def scan_paths(root: Path, targets: Sequence[Path],
               exclude_globs: Sequence[str],
               rules: Sequence[Rule]) -> list[Finding]:
    """Scans all UTF-8 text files under `targets` (relative to `root`)."""
    root_resolved = root.resolve()
    files: list[tuple[str, Path]] = []
    for t in targets:
        p = (t if t.is_absolute() else root / t).resolve()
        if p.is_file():
            rel = _rel_posix(p, root_resolved)
            if not is_excluded(rel, exclude_globs):
                files.append((rel, p))
        elif p.is_dir():
            for dirpath, dirnames, filenames in os.walk(p):
                cur_dir = Path(dirpath)
                kept_dirs: list[str] = []
                for dname in sorted(dirnames):
                    rel_d = _rel_posix(cur_dir / dname, root_resolved)
                    if not _is_dir_excluded(rel_d, exclude_globs):
                        kept_dirs.append(dname)
                dirnames[:] = kept_dirs
                for fname in sorted(filenames):
                    fpath = cur_dir / fname
                    if not fpath.is_file():
                        continue
                    rel = _rel_posix(fpath, root_resolved)
                    if not is_excluded(rel, exclude_globs):
                        files.append((rel, fpath))
        else:
            raise FileNotFoundError(f"Scan target does not exist: {t}")

    path_findings: dict[str, list[Finding]] = {}
    unique_texts: dict[bytes, str] = {}
    file_digests: list[tuple[str, bytes | None]] = []
    total_bytes = 0

    for rel, fpath in files:
        pf = scan_line(rel, 1, rel, rules)
        if pf:
            path_findings[rel] = pf
        data = fpath.read_bytes()
        if b"\x00" in data[:8192]:
            file_digests.append((rel, None))
            continue
        digest = hashlib.blake2b(data, digest_size=16).digest()
        file_digests.append((rel, digest))
        if digest not in unique_texts:
            text = data.decode("utf-8", errors="replace")
            unique_texts[digest] = text
            total_bytes += len(text)

    work_items: list[tuple[bytes, int, str]] = []
    for digest, text in unique_texts.items():
        for start_line, chunk in _split_chunks(text):
            work_items.append((digest, start_line, chunk))

    content_hits: dict[bytes, list[tuple[str, int, str, str]]] = {}
    try:
        max_workers = int(os.environ.get("DENYLIST_WORKERS", "0") or 0)
    except ValueError:
        max_workers = 0
    if max_workers <= 0:
        max_workers = min(6, os.cpu_count() or 1)
    use_pool = (total_bytes >= _PARALLEL_THRESHOLD_BYTES
                and len(work_items) > 1 and max_workers > 1
                and threading.active_count() == 1
                and "fork" in multiprocessing.get_all_start_methods())

    if use_pool:
        n_workers = min(max_workers, len(work_items))
        batches: list[list[tuple[bytes, int,
                                 str]]] = [[] for _ in range(n_workers)]
        batch_sizes = [0] * n_workers
        # Greedy LPT bin-packing so large chunks spread evenly across workers.
        for item in sorted(work_items, key=lambda x: len(x[2]), reverse=True):
            target_idx = min(range(n_workers), key=batch_sizes.__getitem__)
            batches[target_idx].append(item)
            batch_sizes[target_idx] += len(item[2])
        batches = [b for b in batches if b]
        global _WORKER_RULES
        prev_rules = _WORKER_RULES
        _WORKER_RULES = rules
        try:
            ctx = multiprocessing.get_context("fork")
            with ctx.Pool(processes=len(batches)) as pool:
                for batch_res in pool.map(_scan_worker_batch, batches):
                    for digest, hits in batch_res:
                        content_hits.setdefault(digest, []).extend(hits)
        finally:
            _WORKER_RULES = prev_rules
        for hits in content_hits.values():
            hits.sort(key=lambda h: h[1])
    else:
        for digest, start_line, chunk in work_items:
            hits = _scan_text_chunk(chunk, start_line, rules)
            if hits:
                content_hits.setdefault(digest, []).extend(hits)

    findings: list[Finding] = []
    for rel, digest in file_digests:
        if rel in path_findings:
            findings.extend(path_findings[rel])
        if digest is not None and digest in content_hits:
            for rule_id, line_no, matched, desc in content_hits[digest]:
                findings.append(Finding(rule_id, rel, line_no, matched, desc))
    return findings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--diff", metavar="RANGE")
    group.add_argument("--staged", action="store_true")
    group.add_argument("--paths",
                       nargs="+",
                       type=Path,
                       metavar="PATH",
                       help="Files or directories to scan directly")
    parser.add_argument("--output-format",
                        choices=("text", "github"),
                        default="text")
    args = parser.parse_args(argv)

    in_ci = os.environ.get("GITHUB_ACTIONS") == "true"
    used_secret = bool(os.environ.get(ENV_DENYLIST_B64, "").strip())
    try:
        excludes, rules = load_config(args.config)
    except FileNotFoundError as exc:
        if args.staged and in_ci:
            print("Skipping staged denylist check in GitHub Actions.")
            return 0
        print(
            f"{exc} (also checked ${ENV_DENYLIST_B64} and {CACHE_CONFIG_PATH}).\n"
            f"Run: mkdir -p {CACHE_CONFIG_PATH.parent} && "
            f"cp <path-to-denylist.yaml> {CACHE_CONFIG_PATH}\n"
            f"(or export {ENV_DENYLIST_B64}; see docs/developing.md).",
            file=sys.stderr,
        )
        return 1
    source = f"${ENV_DENYLIST_B64}" if used_secret else str(args.config.name)
    if args.paths:
        findings = scan_paths(args.root, args.paths, excludes, rules)
        target_label = "paths (" + ", ".join(str(p) for p in args.paths) + ")"
    else:
        from_ref = os.environ.get("PRE_COMMIT_FROM_REF", "").strip()
        to_ref = os.environ.get("PRE_COMMIT_TO_REF", "").strip()
        if args.staged and from_ref and to_ref:
            diff_target = f"{from_ref}...{to_ref}"
        else:
            diff_target = "--cached" if args.staged else args.diff
        proc = subprocess.run(
            [
                "git",
                "-C",
                str(args.root),
                "diff",
                "--unified=0",
                "--no-color",
                "--no-ext-diff",
                "--diff-filter=ACMRT",
                diff_target,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        findings = parse_unified_diff(proc.stdout, excludes, rules)
        target_label = f"diff ({diff_target})"
    if not findings:
        print(f"Denylist check passed for {target_label} "
              f"({len(rules)} rules from {source}, 0 findings).")
        return 0

    redact = used_secret and in_ci
    for f in findings:
        print(f.format(github=args.output_format == "github", redact=redact))
    print(f"\nDenylist check failed: {len(findings)} finding(s).",
          file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
