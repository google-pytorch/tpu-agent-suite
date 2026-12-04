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
"""A stand-in for kb_blackout.py: the same CLI, plan and manifest shape, toy rules.

`plan` removes every file under data/ whose name holds the spec's family and
every index row (a JSONL line under data/) that mentions it; the plan carries
the real planner's keys, plus one it does not know yet, which readers must
ignore. `apply` deletes the files and rewrites the index files in place --
open, truncate, write, the same inode -- so a test sees whether a staged copy
shares an index file with its base. `verify` reports a removed path or row
still present. Errors exit 2 with `kb_blackout: ...` on stderr, as the real
script does.

Environment, for tests:
  FAKE_KB_BLACKOUT_LOG          append each call (`<cmd> <dir> ...`) to it
  FAKE_KB_BLACKOUT_FAIL         plan|apply|verify: that step fails (exit 2)
  FAKE_KB_BLACKOUT_FINDINGS     JSON list of findings verify adds
  FAKE_KB_BLACKOUT_CODE_KNOWLEDGE  comma-separated code_knowledge paths
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys

Path = pathlib.Path
MODES = ("new_family", "new_version", "new_tpu", "incremental", "new_workload",
         "none")


class BlackoutError(Exception):
    """A spec, plan or root the script refuses."""


def _log(*words: str) -> None:
    log = os.environ.get("FAKE_KB_BLACKOUT_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as f:
            f.write(" ".join(words) + "\n")


def _fail_if(step: str) -> None:
    if os.environ.get("FAKE_KB_BLACKOUT_FAIL") == step:
        raise BlackoutError(f"{step} failed (FAKE_KB_BLACKOUT_FAIL)")


def _content_hash(package: Path) -> str:
    """sha256 over data/ and references/, files named relative to package."""
    h = hashlib.sha256()
    files = [
        f for tree in ("data", "references")
        for f in (package / tree).rglob("*") if f.is_file()
    ]
    for f in sorted(files, key=lambda f: f.relative_to(package).as_posix()):
        h.update(f.relative_to(package).as_posix().encode())
        h.update(b"\0")
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def _load_spec(raw: dict) -> dict:
    if raw.get("mode") not in MODES:
        raise BlackoutError(f"spec: mode {raw.get('mode')!r} is not one of "
                            f"{MODES}")
    if raw["mode"] != "none" and not raw.get("family"):
        raise BlackoutError(f"spec: `family` is required for {raw['mode']}")
    return {"siblings": "drop", **raw}


def _rows(root: Path) -> list[tuple[Path, dict]]:
    return [(f, json.loads(line))
            for f in sorted((root / "data").rglob("*.jsonl"))
            for line in f.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def plan(args: argparse.Namespace) -> int:
    _fail_if("plan")
    spec = _load_spec(json.loads(Path(args.spec).read_text(encoding="utf-8")))
    package = Path(args.package)
    family = spec.get("family", "").lower()
    remove_paths, remove_rows = [], []
    for f in sorted((package / "data").rglob("*")):
        if f.is_file() and family and family in f.name.lower():
            remove_paths.append(f.relative_to(package).as_posix())
    for _, row in _rows(package):
        if family and family in json.dumps(row).lower():
            remove_rows.append(row["id"])
    digest = hashlib.sha256((json.dumps(spec, sort_keys=True) +
                             _content_hash(package)).encode()).hexdigest()
    kept = os.environ.get("FAKE_KB_BLACKOUT_CODE_KNOWLEDGE", "")
    out = {
        "spec": spec,
        "digest": digest,
        "remove_rows": sorted(remove_rows),
        "remove_paths": remove_paths,
        "remove_sections": [],
        "remove_golden_blocks": [],
        "replace_sections": [],
        "replace_rows": [],
        "amends": [],
        "search_terms": [family] if family else [],
        "code_knowledge": [p for p in kept.split(",") if p],
        # A key a newer planner adds: readers must take it as it comes.
        "url_rows_kept": [],
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n",
                              encoding="utf-8")
    _log("plan", str(package), "--hand-patches", str(args.hand_patches))
    print(f"plan: {len(remove_rows)} rows, {len(remove_paths)} paths -> "
          f"{args.out}")
    return 0


def apply(args: argparse.Namespace) -> int:
    _fail_if("apply")
    the_plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    root = Path(args.root)
    if not (root / "data").is_dir():
        raise BlackoutError(f"{root} is not laid out like package/")
    for rel in the_plan["remove_paths"]:
        if not (root / rel).is_file():
            raise BlackoutError(f"stale: {rel} is not in {root}")
        (root / rel).unlink()
    rows = set(the_plan["remove_rows"])
    removed_rows = 0
    for f in sorted((root / "data").rglob("*.jsonl")):
        lines = f.read_text(encoding="utf-8").splitlines(keepends=True)
        kept = [
            line for line in lines
            if not line.strip() or json.loads(line)["id"] not in rows
        ]
        removed_rows += len(lines) - len(kept)
        with open(f, "r+", encoding="utf-8") as handle:
            handle.truncate(0)
            handle.write("".join(kept))
    applied = {
        "rows_removed": removed_rows,
        "paths_removed": len(the_plan["remove_paths"]),
        "sections_removed": 0,
        "golden_blocks_removed": 0,
        "sections_replaced": 0,
        "rows_replaced": 0,
        "amends_applied": 0,
        "subjects_pruned": 0,
        "hand_edits_applied": 0,
        "amend_only_files_absent": 0,
        "index_rendered": False,
    }
    if args.manifest_out:
        Path(args.manifest_out).write_text(
            json.dumps({
                **the_plan, "applied": applied
            }, indent=2) + "\n",
            encoding="utf-8")
    _log("apply", str(root))
    print(json.dumps(applied))
    return 0


def verify(args: argparse.Namespace) -> int:
    _fail_if("verify")
    the_plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    root = Path(args.root)
    findings = [{
        "check": "path",
        "path": rel
    } for rel in the_plan["remove_paths"] if (root / rel).exists()]
    ids = {row["id"] for _, row in _rows(root)}
    findings += [{
        "check": "row",
        "id": rid
    } for rid in the_plan["remove_rows"] if rid in ids]
    findings += json.loads(os.environ.get("FAKE_KB_BLACKOUT_FINDINGS", "[]"))
    _log("verify", str(root), "--package", str(args.package))
    print(json.dumps({"findings": findings}, indent=2))
    return 1 if findings else 0


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--spec", required=True)
    p.add_argument("--package", default=str(here))
    p.add_argument("--out", required=True)
    p.add_argument("--hand-patches")
    a = sub.add_parser("apply")
    a.add_argument("--plan", required=True)
    a.add_argument("--root", required=True)
    a.add_argument("--manifest-out")
    v = sub.add_parser("verify")
    v.add_argument("--plan", required=True)
    v.add_argument("--root", required=True)
    v.add_argument("--package", default=str(here))
    args = parser.parse_args(argv)
    try:
        return {
            "plan": plan,
            "apply": apply,
            "verify": verify
        }[args.command](args)
    except BlackoutError as e:
        print(f"kb_blackout: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
