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
"""Hermetic unit tests and live checksum check for `.ci/sync_vendor.py`."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import pathlib
import stat
import tarfile
import tempfile
import unittest
import urllib.error
from unittest import mock

Path = pathlib.Path
REPO_ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "sync_vendor", REPO_ROOT / ".ci" / "sync_vendor.py")
assert _SPEC and _SPEC.loader
sv = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sv)


def _tar(files, *, link=None):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel, entry in files.items():
            txt, mode = entry if isinstance(entry, tuple) else (entry, 0o644)
            raw = txt.encode()
            info = tarfile.TarInfo(rel)
            info.size, info.mode = len(raw), mode
            tar.addfile(info, io.BytesIO(raw))
        if link:
            info = tarfile.TarInfo(link[0])
            info.linkname, info.type = link[1], link[2]
            tar.addfile(info)
    data = buf.getvalue()
    return data, hashlib.sha256(data).hexdigest()


def _fetch(raw, seen=None):

    def _open(req, timeout=60):
        if seen is not None:
            seen.append(req.full_url)
        return io.BytesIO(raw)

    return mock.patch.object(sv.urllib.request, "urlopen", side_effect=_open)


def _init(root, suite="demo", **extra):
    (root / "package").mkdir(parents=True, exist_ok=True)
    (root / "vendor").mkdir(parents=True, exist_ok=True)
    lf = root / "vendor" / f"{suite}.vendor.json"
    doc = {
        "schema_version": 1,
        "suite": suite,
        "license": "Apache-2.0",
        "repo": f"https://github.com/example/{suite}",
        "include_dirs": ["agents", "scripts"],
        "exclude_paths": ["agents/skip.md"],
        "files": {},
        **extra,
    }
    lf.write_text(json.dumps(doc) + "\n", encoding="utf-8")
    return lf


class SyncVendorTest(unittest.TestCase):

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)

    def test_repo_vendored_checksums_match(self):
        # Verify committed lockfiles offline so `make test-framework` catches drift.
        sv.check_all(REPO_ROOT)

    def test_sync_and_drift_detection(self):
        # Sync downloads the GitHub archive, skips excluded/test files, keeps +x,
        # and passes `--check`; drift (edit, delete, symlink, bad tarball) fails,
        # while pinned re-sync restores the file.
        lf = _init(self.root)
        c = "a" * 40
        raw, sha = _tar({
            "d/package/agents/a.md": "ok\n",
            "d/package/agents/skip.md": "no\n",
            "d/package/scripts/run.sh": ("#!/bin/sh\n", 0o755),
            "d/package/scripts/run_test.py": "no\n",
        })
        seen = []
        with _fetch(raw, seen):
            out = sv.sync_suite(self.root,
                                "demo",
                                commit=c,
                                ref="v0.1.0",
                                expected_sha256=sha)
        self.assertEqual(
            seen, [f"https://github.com/example/demo/archive/{c}.tar.gz"])
        self.assertEqual((out["license"], out["sha256"]), ("Apache-2.0", sha))
        self.assertEqual(sorted(out["files"]),
                         ["package/agents/a.md", "package/scripts/run.sh"])
        mode = (self.root / "package/scripts/run.sh").stat().st_mode
        self.assertTrue(mode & stat.S_IXUSR)
        self.assertEqual(sv.check_all(self.root), 2)

        agent = self.root / "package/agents/a.md"
        agent.write_text("edited\n")
        with self.assertRaisesRegex(sv.VendorError, "modified locally"):
            sv.check_all(self.root)
        with _fetch(raw):
            resynced = sv.sync_suite(self.root, "demo")
        self.assertEqual(resynced["ref"], "v0.1.0")
        self.assertEqual(agent.read_text(), "ok\n")

        agent.unlink()
        with self.assertRaisesRegex(sv.VendorError, "missing"):
            sv.check_all(self.root)
        agent.symlink_to(lf)
        with self.assertRaisesRegex(sv.VendorError, "symlink"):
            sv.check_all(self.root)
        # Re-sync must unlink a symlinked tracked file instead of overwriting its target.
        lock_before = lf.read_text()
        with _fetch(raw):
            sv.sync_suite(self.root, "demo")
        self.assertFalse(agent.is_symlink())
        self.assertEqual(agent.read_text(), "ok\n")
        self.assertEqual(lf.read_text(), lock_before)

        bad, _ = _tar({"d/package/agents/a.md": "evil\n"})
        with _fetch(bad), self.assertRaisesRegex(sv.VendorError, "mismatch"):
            sv.sync_suite(self.root, "demo")
        with _fetch(bad), self.assertRaisesRegex(sv.VendorError, "mismatch"):
            sv.sync_suite(self.root,
                          "demo",
                          commit="b" * 40,
                          expected_sha256=sha)

    def test_bump_prunes_and_guards_collisions(self):
        # Bumping removes deleted files/empty dirs and prints a compare URL;
        # colliding with an unowned file aborts; duplicate owners fail `--check`.
        _init(self.root)
        base = self.root / "package/agents/base.md"
        base.parent.mkdir(parents=True)
        base.write_text("base\n")
        c1, c2, c3 = "1" * 40, "2" * 40, "3" * 40
        r1, _ = _tar({
            "d/package/agents/a.md": "1",
            "d/package/scripts/s/o.py": "1"
        })
        r2, s2 = _tar({
            "d/package/agents/a.md": "2",
            "d/package/scripts/n.py": "2"
        })
        r3, _ = _tar({
            "d/package/agents/a.md": "3",
            "d/package/agents/base.md": "x",
            "d/package/scripts/n.py": "2"
        })
        with _fetch(r1):
            sv.sync_suite(self.root, "demo", commit=c1, ref="v0.1.0")
        buf = io.StringIO()
        with _fetch(r2), contextlib.redirect_stdout(buf):
            out = sv.sync_suite(self.root, "demo", commit=c2)
        self.assertNotIn("ref", out)
        self.assertFalse((self.root / "package/scripts/s").exists())
        self.assertIn(f"/compare/{c1[:12]}...{c2[:12]}", buf.getvalue())

        with _fetch(r3), self.assertRaisesRegex(sv.VendorError, "collision"):
            sv.sync_suite(self.root, "demo", commit=c3)
        self.assertEqual(base.read_text(), "base\n")

        _init(
            self.root,
            "other",
            commit=c2,
            sha256=s2,
            include_dirs=["agents"],
            files={"package/agents/a.md": out["files"]["package/agents/a.md"]})
        with self.assertRaisesRegex(sv.VendorError, "duplicate owner"):
            sv.check_all(self.root)

    def test_from_local_and_rejections(self):
        # `--from-local` skips lockfile edits; tar links, HTTP errors, and invalid
        # lockfiles (escaping path, short SHA, non-Apache-2.0 license) are rejected.
        lf = _init(self.root, include_dirs=["agents"])
        before = lf.read_text()
        local = self.root / "src"
        (local / "package/agents").mkdir(parents=True)
        (local / "package/agents/a.md").write_text("local")
        sv.sync_suite(self.root, "demo", from_local=local)
        (local / "package/agents/a.md").write_text("local-v2")
        sv.sync_suite(self.root, "demo", from_local=local)
        self.assertEqual(lf.read_text(), before)
        self.assertEqual((self.root / "package/agents/a.md").read_text(),
                         "local-v2")

        for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
            raw, _ = _tar({"w/ok": "1"}, link=("w/l", "ok", kind))
            tp = self.root / f"bad-{kind.decode()}.tgz"
            tp.write_bytes(raw)
            with self.assertRaisesRegex(sv.VendorError, "link"):
                sv.safe_extract_tarball(tp, self.root / f"o-{kind.decode()}")

        err = urllib.error.HTTPError("https://x", 404, "no", {}, None)
        with mock.patch.object(sv.urllib.request, "urlopen", side_effect=err):
            with self.assertRaisesRegex(sv.VendorError, "HTTP 404"):
                sv.sync_suite(self.root, "demo", commit="6" * 40)

        for patch in ({
                "files": {
                    "package/../e.py": "c" * 64
                }
        }, {
                "sha256": "short"
        }, {
                "license": "MIT"
        }):
            bad = _init(self.root, "bad", **{
                "commit": "a" * 40,
                "sha256": "b" * 64,
                **patch,
            })
            with self.assertRaises(sv.VendorError, msg=str(patch)):
                sv.load_lockfile(bad)


if __name__ == "__main__":
    unittest.main()
