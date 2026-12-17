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
"""Sync or verify pinned external agent suites vendored into `package/`.

Each suite's lockfile at `vendor/<suite>.vendor.json` records its upstream
repo, commit, license, tarball SHA-256, copied directories, and per-file
SHA-256 digests. Run `--check` offline to catch local edits, `--suite <name>`
to fetch/sync from GitHub, or `--suite <name> --from-local <dir>` for local
iteration without modifying the lockfile.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from typing import Any, Sequence

Path = pathlib.Path
VENDOR_DIR = "vendor"
LOCK_SUFFIX = ".vendor.json"
PKG_DIR = "package"
ALLOWED_DIRS = frozenset(
    {"agents", "data", "references", "schemas", "scripts", "skills"})
IGNORED_DIRS = frozenset({"__pycache__", "tests", ".pytest_cache"})
_SUITE_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class VendorError(Exception):
    """Raised when vendoring sync or checksum verification fails."""


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise VendorError(msg)


def _sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _rel_pkg_path(raw: Any, name: str) -> Path:
    """Validate that `raw` is a clean POSIX path under `package/`."""
    _req(isinstance(raw, str) and "\\" not in raw, f"{name}: bad path {raw!r}")
    p = pathlib.PurePosixPath(raw)
    ok = (not p.is_absolute() and len(p.parts) >= 2 and p.parts[0] == PKG_DIR
          and all(part not in ("", ".", "..") for part in p.parts))
    _req(ok, f"{name}: path must stay under 'package/': {raw!r}")
    return Path(*p.parts)


def _has_symlink(root: Path, rel: Path) -> bool:
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def _is_str_list(val: Any) -> bool:
    return isinstance(val, list) and all(isinstance(x, str) for x in val)


def load_lockfile(lockfile: Path,
                  *,
                  require_pin: bool = True) -> dict[str, Any]:
    """Load and validate a `vendor/<suite>.vendor.json` lockfile."""
    name = lockfile.name
    _req(name.endswith(LOCK_SUFFIX), f"Expected '*{LOCK_SUFFIX}': {lockfile}")
    try:
        data = json.loads(lockfile.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise VendorError(f"Failed to read '{lockfile}': {exc}") from exc

    expected = name[:-len(LOCK_SUFFIX)]
    _req(isinstance(data, dict), f"'{name}': must be a JSON object")
    ver = data.get("schema_version")
    _req(ver == 1 and not isinstance(ver, bool),
         f"'{name}': schema_version!=1")
    suite = data.get("suite")
    _req(
        suite == expected and isinstance(suite, str)
        and bool(_SUITE_RE.fullmatch(suite)),
        f"'{name}': 'suite' must match {expected!r}")
    repo = data.get("repo", "")
    _req(
        isinstance(repo, str) and repo.startswith("https://"),
        f"'{name}': 'repo' must be https://")
    _req(
        data.get("license") == "Apache-2.0",
        f"'{name}': 'license' must be 'Apache-2.0'")

    for key, pat, desc in (("commit", _COMMIT_RE, "40-char hex"),
                           ("sha256", _SHA256_RE, "64-char hex")):
        val = data.get(key, "")
        if require_pin or val:
            _req(
                isinstance(val, str) and bool(pat.fullmatch(val)),
                f"'{name}': '{key}' must be {desc}")

    dirs = data.get("include_dirs")
    _req(_is_str_list(dirs) and bool(dirs), f"'{name}': bad 'include_dirs'")
    bad = sorted(set(dirs) - ALLOWED_DIRS)
    _req(not bad, f"'{name}': disallowed include_dirs {bad}")
    _req(_is_str_list(data.get("exclude_paths", [])),
         f"'{name}': bad 'exclude_paths'")

    files = data.get("files")
    _req(isinstance(files, dict), f"'{name}': 'files' must be an object")
    for rel, digest in files.items():
        _rel_pkg_path(rel, name)
        _req(
            isinstance(digest, str) and bool(_SHA256_RE.fullmatch(digest)),
            f"'{name}': invalid SHA-256 for {rel!r}")
    return data


def iter_lockfiles(repo_root: Path) -> list[Path]:
    vdir = repo_root / VENDOR_DIR
    return sorted(vdir.glob(f"*{LOCK_SUFFIX}")) if vdir.is_dir() else []


def check_all(repo_root: Path) -> int:
    """Verify all vendored lockfiles and on-disk SHA-256 checksums."""
    owners: dict[str, str] = {}
    errors: list[str] = []
    checked = 0
    for lf in iter_lockfiles(repo_root):
        spec = load_lockfile(lf, require_pin=True)
        suite = spec["suite"]
        for rel_str, expected in spec["files"].items():
            if rel_str in owners:
                errors.append(
                    f"duplicate owner '{rel_str}': {owners[rel_str]}, {suite}")
                continue
            owners[rel_str] = suite
            rel = _rel_pkg_path(rel_str, lf.name)
            full = repo_root / rel
            if _has_symlink(repo_root, rel):
                errors.append(f"{suite}: '{rel_str}' is a symlink")
            elif not full.is_file():
                errors.append(f"{suite}: '{rel_str}' is missing")
            elif (actual := _sha256(full)) != expected:
                errors.append(
                    f"{suite}: '{rel_str}' modified locally "
                    f"({expected[:12]} != {actual[:12]}); edit upstream and "
                    f"run `python3 .ci/sync_vendor.py --suite {suite}`")
            else:
                checked += 1
    _req(not errors, "Vendor check failed:\n- " + "\n- ".join(errors))
    return checked


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(
        url, headers={"User-Agent": "tpu-agent-suite-vendor/1"})
    try:
        with urllib.request.urlopen(req,
                                    timeout=60) as r, dest.open("wb") as o:
            shutil.copyfileobj(r, o)
    except urllib.error.HTTPError as exc:
        raise VendorError(f"Download failed ({url}): HTTP {exc.code}") from exc
    except (OSError, urllib.error.URLError) as exc:
        raise VendorError(f"Download failed ({url}): {exc}") from exc


def safe_extract_tarball(tar_path: Path, stage_dir: Path) -> Path:
    """Extract `tar_path` with `filter='data'`, rejecting links."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(tar_path, mode="r:*") as tar:
            for m in tar.getmembers():
                _req(not (m.issym() or m.islnk()),
                     f"Tarball contains forbidden link: {m.name!r}")
            tar.extractall(path=stage_dir, filter="data")
    except VendorError:
        raise
    except (tarfile.TarError, OSError) as exc:
        raise VendorError(f"Extract failed: {exc}") from exc
    entries = list(stage_dir.iterdir())
    root = entries[0] if len(
        entries) == 1 and entries[0].is_dir() else stage_dir
    _req(any(p.is_file() for p in root.rglob("*")), "Tarball has no files")
    return root


def _collect_files(src_root: Path, include_dirs: Sequence[str],
                   exclude_paths: Sequence[str],
                   suite: str) -> dict[str, Path]:
    nested = src_root / PKG_DIR
    pkg = nested if nested.is_dir() else src_root
    ex = {e.strip().strip("/") for e in exclude_paths if e.strip()}
    out: dict[str, Path] = {}
    for inc in include_dirs:
        sdir = pkg / inc
        _req(sdir.is_dir(), f"{suite}: missing dir '{inc}' in '{pkg}'")
        for p in sorted(sdir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(pkg)
            rp = rel.as_posix()
            if (rp in ex or any(rp.startswith(e + "/") for e in ex)
                    or IGNORED_DIRS.intersection(rel.parts)
                    or p.name == ".DS_Store" or p.name.endswith("_test.py")
                    or p.suffix in (".pyc", ".pyo")):
                continue
            out[f"{PKG_DIR}/{rp}"] = p
    return out


def _apply_files(repo_root: Path,
                 suite: str,
                 prev: dict[str, str],
                 new_srcs: dict[str, Path],
                 other_owners: dict[str, str],
                 *,
                 allow_unowned: bool = False) -> dict[str, str]:
    """Check collisions before writing, delete removed files, copy, and hash."""
    for rel in sorted(set(prev) | set(new_srcs)):
        _req(not _has_symlink(repo_root,
                              Path(rel).parent),
             f"Symlink parent directory: '{rel}'")
    for rel in sorted(new_srcs):
        _req(rel not in other_owners,
             f"File collision: '{rel}' owned by '{other_owners.get(rel)}'")
        dst = repo_root / rel
        if not allow_unowned:
            _req(rel in prev or not (dst.exists() or dst.is_symlink()),
                 f"File collision: '{rel}' exists outside '{suite}'")

    pkg_root = (repo_root / PKG_DIR).resolve()
    for rel in sorted(set(prev) - set(new_srcs)):
        stale = repo_root / rel
        if stale.is_file() or stale.is_symlink():
            stale.unlink()
            cur = stale.parent.resolve()
            while cur != pkg_root and pkg_root in cur.parents:
                try:
                    cur.rmdir()
                except OSError:
                    break
                cur = cur.parent

    recorded: dict[str, str] = {}
    for rel, src in sorted(new_srcs.items()):
        dst = repo_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink():
            dst.unlink()
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o755 if (src.stat().st_mode & 0o111) else 0o644)
        recorded[rel] = _sha256(dst)
    return recorded


def sync_suite(
    repo_root: Path,
    suite: str,
    *,
    commit: str | None = None,
    ref: str | None = None,
    expected_sha256: str | None = None,
    from_local: Path | None = None,
) -> dict[str, Any]:
    """Sync one suite into `package/` (rewriting lockfile unless local)."""
    _req(bool(_SUITE_RE.fullmatch(suite)), f"Invalid suite {suite!r}")
    lf = repo_root / VENDOR_DIR / f"{suite}{LOCK_SUFFIX}"
    _req(lf.is_file(), f"Lockfile not found: '{lf}'")
    is_bump = commit is not None
    spec = load_lockfile(lf, require_pin=(not is_bump and not from_local))
    excludes = spec.get("exclude_paths", [])
    others = {
        r: s["suite"]
        for p in iter_lockfiles(repo_root) if p != lf
        for s in (load_lockfile(p, require_pin=False), ) for r in s["files"]
    }

    if from_local is not None:
        _req(from_local.is_dir(), f"--from-local not a dir: '{from_local}'")
        srcs = _collect_files(from_local, spec["include_dirs"], excludes,
                              suite)
        _apply_files(repo_root,
                     suite,
                     spec["files"],
                     srcs,
                     others,
                     allow_unowned=True)
        print(f"Copied {len(srcs)} local file(s) (lockfile unchanged).")
        return spec

    target = commit if is_bump else spec["commit"]
    _req(bool(_COMMIT_RE.fullmatch(target)), f"Bad commit SHA: {target!r}")
    if expected_sha256 is not None:
        _req(bool(_SHA256_RE.fullmatch(expected_sha256)),
             f"Bad --sha256: {expected_sha256!r}")
    pin_sha = expected_sha256 if is_bump else spec["sha256"]

    repo_base = spec["repo"].rstrip("/")
    url = f"{repo_base}/archive/{target}.tar.gz"
    with tempfile.TemporaryDirectory(prefix=f"vendor-{suite}-") as tmp:
        tar_path = Path(tmp) / f"{suite}.tar.gz"
        print(f"Fetching '{suite}' ({target[:12]}) from {url}...")
        _download(url, tar_path)
        sha = _sha256(tar_path)
        _req(not pin_sha or sha == pin_sha,
             f"SHA-256 mismatch: expected {pin_sha}, got {sha}")
        extracted = safe_extract_tarball(tar_path, Path(tmp) / "extracted")
        srcs = _collect_files(extracted, spec["include_dirs"], excludes, suite)
        recorded = _apply_files(repo_root, suite, spec["files"], srcs, others)

    updated: dict[str, Any] = {
        "schema_version": 1,
        "suite": suite,
        "repo": spec["repo"],
        "license": spec["license"],
    }
    if ref is not None:
        updated["ref"] = ref
    elif target == spec.get("commit") and "ref" in spec:
        updated["ref"] = spec["ref"]
    updated.update(commit=target,
                   sha256=sha,
                   include_dirs=list(spec["include_dirs"]))
    if excludes:
        updated["exclude_paths"] = list(excludes)
    updated["files"] = recorded
    lf.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")

    print(f"Synced {len(recorded)} file(s) -> '{lf.name}'.")
    old = spec.get("commit", "")
    if old and old != target:
        print(f"Compare: {repo_base}/compare/{old[:12]}...{target[:12]}")
    return updated


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="sync_vendor")
    p.add_argument("--root",
                   type=Path,
                   default=Path(__file__).resolve().parents[1])
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify checksums.")
    mode.add_argument("--suite",
                      help="Suite name in vendor/<suite>.vendor.json.")
    p.add_argument("--commit", help="New 40-char commit SHA.")
    p.add_argument("--ref", help="Optional tag or ref label.")
    p.add_argument("--sha256", help="Expected tarball SHA-256 when bumping.")
    p.add_argument("--from-local", type=Path, help="Copy local checkout only.")
    a = p.parse_args(argv)
    try:
        if a.check:
            print(f"Vendor check passed ({check_all(a.root)} file(s)).")
        else:
            sync_suite(a.root,
                       a.suite,
                       commit=a.commit,
                       ref=a.ref,
                       expected_sha256=a.sha256,
                       from_local=a.from_local)
        return 0
    except VendorError as exc:
        print(f"sync_vendor: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
