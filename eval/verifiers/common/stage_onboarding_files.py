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
"""Flattens nested Phase 1 onboarding configs and replay records for judges.

RewardKit attaches directory entries non-recursively (depth-1 only), which drops
nested Phase 1 replay artifacts such as
`tpu-serving-bench/<label>/serving_bench_request.json` and
`tpu-model-onboarding/inference/launch_vllm.sh`. This pre_verify hook copies
allowlisted nested Phase 1 files into `$LOGS_DIR/verifier/onboarding_judge_files`
while excluding Phase 2 hill-climb directories, traces, and large logs.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import sys
from pathlib import Path

SOURCE_ROOTS = ("onboarding", "tpu-model-onboarding", "tpu-serving-bench")
MAX_FILE_BYTES = 128 * 1024
MAX_TOTAL_BYTES = 256 * 1024
OMITTED_MANIFEST_NAME = "_staging_omitted.txt"
_MAX_OMITTED_ENTRIES = 200

_EXACT_FILENAMES = frozenset({
    "serving_bench_request.json",
    "bench_request.json",
    "serving_requests.json",
    "verification.json",
    "report.md",
    "summary.json",
})
_ALLOWED_NAME_RE = re.compile(
    r"^(?:launch.*\.sh|reproduce.*\.sh|serve(?:[-_].*)?\.sh|deployments.*\.json)$",
    re.IGNORECASE,
)
_PHASE1_BENCH_LABEL_RE = re.compile(
    r"(?:^|[-_])(?:onboard(?:ing)?|phase[-_]?1|golden)(?:[-_]|$)"
    r"|^baseline(?:[-_](?:bench|serve|sweep|\d+(?:k\d+k)?))*$",
    re.IGNORECASE,
)
_PHASE2_DISQUALIFIER_RE = re.compile(
    r"(?:^|[-_])(?:hillclimb|hc|opt(?:imized)?|exp\d*|cand(?:idate)?"
    r"|accuracy|e2e|profile|xprof|capture|eval"
    r"|(?:serving|base|stack)[-_]r\d+|r\d+[-_]s\d+|round[-_]?\d+)(?:[-_]|$)",
    re.IGNORECASE,
)
_SKIP_DIR_NAMES = frozenset({
    "__pycache__",
    "jobs",
    "logs",
    "node_modules",
    "profiles",
    "raw_logs",
    "traces",
    "xprof",
})


def _is_phase1_bench_label(label: str) -> bool:
    return (bool(_PHASE1_BENCH_LABEL_RE.search(label))
            and not _PHASE2_DISQUALIFIER_RE.search(label))


def _flat_dest(out_dir: Path, rel: Path) -> Path:
    name = "__".join(rel.parts)
    dst = out_dir / name
    if len(name.encode("utf-8")) <= 200 and not dst.exists():
        return dst
    digest = hashlib.sha256(rel.as_posix().encode("utf-8")).hexdigest()[:8]
    suffix = Path(rel.name).suffix[:32]
    stem = (name[:-len(suffix)] if suffix else name)[:180]
    return out_dir / f"{stem}_{digest}{suffix}"


def stage_onboarding_files(
    artifacts_dir: Path,
    out_dir: Path,
    *,
    max_file_bytes: int = MAX_FILE_BYTES,
    max_total_bytes: int = MAX_TOTAL_BYTES,
) -> list[Path]:
    """Copies nested allowlisted Phase 1 files from artifacts_dir into out_dir."""
    if out_dir.is_symlink() or out_dir.is_file():
        out_dir.unlink()
    elif out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not artifacts_dir.is_dir():
        return []

    candidates: list[tuple[int, Path, Path, int]] = []
    omitted: list[str] = []
    for root_name in SOURCE_ROOTS:
        root_dir = artifacts_dir / root_name
        if root_dir.is_symlink():
            omitted.append(f"{root_name}: skipped (symlink)")
            continue
        if not root_dir.is_dir():
            continue
        bench_root = root_dir if root_name == "tpu-serving-bench" else None
        for dirpath, dirnames, filenames in os.walk(root_dir,
                                                    followlinks=False):
            cur_dir = Path(dirpath)
            # Only descend to <root>/<sub1>/<sub2> (e.g. tpu-serving-bench/<label>/<arm>)
            # so deep sweep/servers/shards duplicate summary.json trees are skipped.
            if len(cur_dir.relative_to(root_dir).parts) >= 2:
                dirnames[:] = []
            else:
                next_dirs: list[str] = []
                for d in sorted(dirnames):
                    if (d.startswith(".") or d.lower() in _SKIP_DIR_NAMES or
                        (bench_root is not None and cur_dir == bench_root
                         and not _is_phase1_bench_label(d))):
                        continue
                    child = cur_dir / d
                    if child.is_symlink():
                        omitted.append(
                            f"{child.relative_to(artifacts_dir).as_posix()}: "
                            "skipped (symlink directory)")
                        continue
                    next_dirs.append(d)
                dirnames[:] = next_dirs
            # Depth-1 files are already attached directly by judge.toml.
            if cur_dir == root_dir:
                continue

            for fname in sorted(filenames):
                low = fname.lower()
                if (low not in _EXACT_FILENAMES
                        and not _ALLOWED_NAME_RE.match(fname)):
                    continue
                src = cur_dir / fname
                rel = src.relative_to(artifacts_dir)
                try:
                    st = src.lstat()
                except OSError as exc:
                    omitted.append(
                        f"{rel.as_posix()}: skipped (stat error: {exc.strerror or exc})"
                    )
                    continue
                if stat.S_ISLNK(st.st_mode):
                    omitted.append(f"{rel.as_posix()}: skipped (symlink)")
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                size = st.st_size
                if size <= 0:
                    omitted.append(f"{rel.as_posix()}: skipped (empty file)")
                    continue
                if size > max_file_bytes:
                    omitted.append(
                        f"{rel.as_posix()}: skipped ({size} bytes > {max_file_bytes} byte per-file limit)"
                    )
                    continue
                # Stage replay/launch/config artifacts ahead of summary.json files.
                priority = 1 if low == "summary.json" else 0
                candidates.append((priority, rel, src, size))

    candidates.sort(key=lambda item: (item[0], item[1].as_posix()))

    staged: list[Path] = []
    total_bytes = 0
    for _, rel, src, size in candidates:
        if total_bytes + size > max_total_bytes:
            omitted.append(
                f"{rel.as_posix()}: skipped ({size} bytes; would exceed {max_total_bytes} byte total budget)"
            )
            continue
        dst = _flat_dest(out_dir, rel)
        try:
            shutil.copyfile(src, dst)
        except OSError as exc:
            try:
                dst.unlink(missing_ok=True)
            except OSError:
                pass
            omitted.append(
                f"{rel.as_posix()}: skipped (copy error: {exc.strerror or exc})"
            )
            continue
        staged.append(dst)
        total_bytes += size

    if omitted:
        omitted.sort()
        shown = omitted[:_MAX_OMITTED_ENTRIES]
        extra = len(omitted) - len(shown)
        lines = [
            ("Some matching nested Phase 1 artifacts existed on disk but were not "
             "copied into this staging directory (do not assume they were never generated):"
             ),
            *[f"- {entry}" for entry in shown],
        ]
        if extra > 0:
            lines.append(f"- ... and {extra} more omitted file(s)")
        try:
            (out_dir / OMITTED_MANIFEST_NAME).write_text("\n".join(lines) +
                                                         "\n",
                                                         encoding="utf-8")
        except OSError as exc:
            print(
                f"[stage_onboarding_files] WARNING: failed to write "
                f"{OMITTED_MANIFEST_NAME}: {exc.strerror or exc}",
                file=sys.stderr,
            )
        print(
            f"[stage_onboarding_files] WARNING: omitted {len(omitted)} matching "
            f"nested Phase 1 file(s); see {OMITTED_MANIFEST_NAME}",
            file=sys.stderr,
        )

    return staged


def main() -> int:
    logs_dir = Path(os.environ.get("LOGS_DIR") or "/logs")
    stage_onboarding_files(
        logs_dir / "artifacts",
        logs_dir / "verifier" / "onboarding_judge_files",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
