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
"""Unit tests for sealed jobs: records in protected storage, write-once outputs."""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from unittest import mock

from framework import jsonio, paths, utils
from framework.compute import cli as compute_cli
from framework.compute import config as compute_config
from framework.compute.drivers import gke_job, jobs
from framework.compute.drivers import local as local_driver
from framework.compute.drivers import shell as shell_driver

Path = pathlib.Path


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class _ProbeShellDriver(shell_driver.RemoteShellDriver):
    """A real RemoteShellDriver over a scripted status probe.

    Not a mock: what these tests exercise is the driver's own `get_status`
    -- how it parses the probe's output and reconciles it with the record
    (the CANCELLED-while-still-RUNNING case) -- which a MagicMock would
    stand in for rather than run. Only the transport is stubbed, as
    `test_drivers.TestRemoteShellDrivers` does with `subprocess.run`.
    """
    target_description = "stub-ssh"

    def __init__(self):
        super().__init__()
        self.probe_out = "RUNNING\n"

    @classmethod
    def from_params(cls, params):
        return cls()

    def inspect(self):
        return {}

    def _sh(self, script: str, timeout: int = 60, **_kw):
        return subprocess.CompletedProcess(["ssh"], 0, self.probe_out, "")

    def _copy_in(self, local_src: Path, remote_dest: str) -> None:
        pass

    def _copy_out(self, remote_src: str, local_dest: Path) -> None:
        pass

    def _copy_out_file(self, remote_src: str, local_dest: Path) -> None:
        pass


class TestSealedJobs(unittest.TestCase):
    """Where a job's record lives, how it is found, and when its outputs seal."""

    def setUp(self):
        self.home_dir = Path(tempfile.mkdtemp()).resolve()
        self.addCleanup(shutil.rmtree, self.home_dir, ignore_errors=True)
        patcher = mock.patch.dict(os.environ,
                                  {"TPU_AGENT_SUITE_HOME": str(self.home_dir)})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop(jobs.JOBS_DIR_ENV, None)
        self.run_id = "20261110T070000Z-abcdef012345"
        self.sealed_root = paths.get_sealed_jobs_root()

    def _sealed_env(self):
        """The environment hc.py gives the compute commands it runs."""
        return mock.patch.dict(os.environ,
                               {jobs.JOBS_DIR_ENV: str(self.sealed_root)})

    def _create_sealed(self, job_id: str, **fields) -> jobs.JobRecord:
        with self._sealed_env():
            fields.setdefault("run_id", self.run_id)
            return jobs.JobRecord.create(job_id=job_id, **fields)

    def test_sealed_records_live_in_protected_storage_and_win_every_lookup(
            self):
        """hc.py's env puts a job under sealed_jobs/; every reader finds it there first."""
        ordinary = jobs.JobRecord.create(job_id="job-a",
                                         run_id=self.run_id,
                                         backend="local")
        sealed = self._create_sealed("job-b",
                                     backend="gke_job",
                                     status="RUNNING")
        self._create_sealed("job-c", backend="local", run_id="other-run")

        # Created where the env says, with the root kept out of job.json.
        self.assertEqual(ordinary.directory, jobs.default_jobs_dir() / "job-a")
        self.assertFalse(ordinary.is_sealed)
        self.assertEqual(sealed.directory, self.sealed_root / "job-b")
        self.assertTrue(sealed.is_sealed)
        self.assertFalse((jobs.default_jobs_dir() / "job-b").exists())
        self.assertNotIn("_root",
                         jsonio.load_json(sealed.directory / "job.json"))

        # An agent plants a record of the same id in the writable root,
        # claiming another backend and a finished status. Without the env,
        # load() still finds the protected one, and only that one.
        forged = jobs.default_jobs_dir() / "job-b"
        forged.mkdir(parents=True)
        jsonio.write_json(
            forged / "job.json", {
                "job_id": "job-b",
                "backend": "local",
                "status": "COMPLETED",
                "run_id": self.run_id
            })
        self.assertNotIn(jobs.JOBS_DIR_ENV, os.environ)
        loaded = jobs.JobRecord.load("job-b")
        assert loaded is not None
        self.assertEqual((loaded.is_sealed, loaded.backend, loaded.status),
                         (True, "gke_job", "RUNNING"))
        self.assertEqual(jobs.job_directory("job-b"),
                         self.sealed_root / "job-b")

        # So resolve_driver cannot be redirected onto LocalDriver by it...
        chosen: list[str] = []
        with (mock.patch.object(compute_config,
                                "find_environment_data",
                                return_value={}),
              mock.patch.object(compute_config,
                                "resolve_profile_name",
                                return_value=("p", "default")),
              mock.patch.object(compute_config,
                                "parse_compute_section",
                                return_value=("local", {})),
              mock.patch.object(compute_config,
                                "get_driver",
                                side_effect=lambda b:
                                (chosen.append(b), mock.MagicMock())[1])):
            compute_config.resolve_driver(job_id="job-b")
        self.assertEqual(chosen, ["gke_job"])

        # ...and the reaper's list_jobs sees sealed jobs, each id once.
        listed = jobs.list_jobs(run_id=self.run_id)
        self.assertEqual([(r.job_id, r.is_sealed) for r in listed],
                         [("job-a", False), ("job-b", True)])
        self.assertEqual([r.job_id for r in jobs.list_jobs()],
                         ["job-a", "job-b", "job-c"])

        # Traversal ids and records whose own job_id disagrees are refused.
        jsonio.write_json(jobs.default_jobs_dir() / "job.json", {
            "job_id": "..",
            "backend": "local",
        })
        jsonio.write_json(ordinary.directory / "job.json", {
            "job_id": "other-id",
            "backend": "local",
        })
        for bad in ("../../runs/jobs", "..", ".", "a/b", r"a\b"):
            self.assertIsNone(jobs.JobRecord.load(bad))
            with self.assertRaises(utils.TpuAgentSuiteError):
                jobs.job_directory(bad)
        self.assertIsNone(jobs.JobRecord.load("job-a"))

    def test_a_sealed_job_seals_once_when_terminal_then_serves_the_copy(self):
        """Through `job artifacts` on a local job: not before it ends, once after, never again."""
        job_id = "job-20261110070000-990011"
        declared = [{"local": "summary.json", "remote": "summary.json"}]
        live_pid = os.getpid()
        record = self._create_sealed(
            job_id,
            backend="local",
            status="RUNNING",
            pid=live_pid,
            pid_started=jobs.process_started(live_pid),
            extra={"outputs": declared},
        )
        sealed_dir = record.directory / jobs.SEALED_ARTIFACTS_DIRNAME
        served = paths.get_run_artifacts_dir(self.run_id) / job_id
        (record.directory / "output.log").write_text("partial\n")
        (record.directory / "summary.json").write_bytes(b'{"status": "part')
        drv = local_driver.LocalDriver()
        args = mock.MagicMock(job_action="artifacts",
                              job_id=job_id,
                              out_dir=None,
                              run_id=self.run_id,
                              session_run_id=None,
                              workspace=None,
                              json=True)

        def fetch() -> tuple[int, dict]:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = compute_cli._action_job(drv, args)
            return rc, json.loads(buf.getvalue())

        # Still running (this process is alive): unsealed, exits 1, empty outputs, no shadow copy.
        rc, doc = fetch()
        self.assertEqual(rc, 1)
        self.assertFalse(doc["sealed"])
        self.assertEqual(doc["outputs"], {})
        self.assertFalse(
            jobs.JobRecord.load(job_id).extra.get("artifacts_sealed"))
        self.assertFalse(sealed_dir.exists())
        self.assertFalse(served.exists())

        # Finished: seals into protected storage without shadowing into runs/<run_id>/artifacts/.
        final = b'{"status": "ok", "latency_ms": 9.5}\n'
        (record.directory / "summary.json").write_bytes(final)
        (record.directory / "output.log").write_text("all done\n")
        (record.directory / "exit_code.txt").write_text("0\n")
        with mock.patch.object(jobs, "process_is_alive", return_value=False):
            rc, doc = fetch()
            self.assertEqual(rc, 0)
            self.assertTrue(doc["sealed"])
            self.assertEqual(doc["outputs"], {"summary.json": "summary.json"})
        after = jobs.JobRecord.load(job_id)
        assert after is not None
        self.assertEqual((after.status, after.exit_code), ("COMPLETED", 0))
        self.assertTrue(after.extra["artifacts_sealed"])
        self.assertEqual(after.extra["sealed_artifacts"],
                         {"summary.json": _sha256_bytes(final)})
        self.assertEqual((sealed_dir / "summary.json").read_bytes(), final)
        self.assertEqual((sealed_dir / f"{job_id}.log").read_text(),
                         "all done\n")
        self.assertFalse(served.exists())

        # Never collected again: tampering with the source changes nothing,
        # and explicit `--out-dir` copies from sealed/ without calling the driver.
        (record.directory / "summary.json").write_bytes(b'{"status":"fake"}')
        args.out_dir = str(self.home_dir / "custom_out")
        with mock.patch.object(drv,
                               "fetch_artifacts",
                               side_effect=AssertionError("must not refetch")):
            self.assertEqual(fetch()[0], 0)
        self.assertEqual(
            (self.home_dir / "custom_out" / "summary.json").read_bytes(),
            final)

        # A symlink anywhere in the job directory -- pre-planted in sealed/ or
        # brought in by fetch_artifacts -- refuses the seal and leaves nothing.
        secret = paths.get_campaigns_root() / "campaign.db"
        secret.write_bytes(b"SQLite format 3\x00 secrets")
        linked = self._create_sealed("job-20261110070000-990012",
                                     backend="local",
                                     status="COMPLETED",
                                     extra={"outputs": declared})
        linked_sealed = linked.directory / jobs.SEALED_ARTIFACTS_DIRNAME
        linked_sealed.mkdir()
        (linked_sealed / "summary.json").symlink_to(secret)
        with self.assertRaisesRegex(utils.TpuAgentSuiteError, "symlinks"):
            jobs.seal_artifacts(drv, linked, self.home_dir / "out")
        (linked_sealed / "summary.json").unlink()
        with mock.patch.object(drv,
                               "fetch_artifacts",
                               side_effect=lambda _j, d:
                               (Path(d) / "summary.json").symlink_to(secret)):
            with self.assertRaisesRegex(utils.TpuAgentSuiteError, "symlinks"):
                jobs.seal_artifacts(drv, linked, self.home_dir / "out")
        self.assertFalse(
            jobs.JobRecord.load(linked.job_id).extra.get("artifacts_sealed"))
        self.assertFalse(linked_sealed.exists())
        self.assertFalse((self.home_dir / "out" / "summary.json").exists())

    def test_the_backend_not_the_record_decides_when_a_seal_may_happen(self):
        """A record claiming the job is over seals nothing while the target says otherwise."""
        # Shell: the record says CANCELLED, the probe says RUNNING. get_status
        # reports RUNNING without overwriting CANCELLED on disk, so the seal
        # waits; once the probe says the process is gone, it is CANCELLED
        # for good and the seal goes through.
        sh_id = "job-20261110070000-990022"
        sh_record = self._create_sealed(sh_id,
                                        backend="ssh",
                                        status="RUNNING",
                                        extra={"outputs": []})
        sh_record.status = "CANCELLED"
        sh_record.save()
        drv = _ProbeShellDriver()
        self.assertEqual(drv.get_status(sh_id).status, "RUNNING")
        self.assertEqual(jobs.JobRecord.load(sh_id).status, "CANCELLED")
        jobs.seal_artifacts(drv, jobs.JobRecord.load(sh_id),
                            self.home_dir / "sh_mid")
        self.assertFalse(
            jobs.JobRecord.load(sh_id).extra.get("artifacts_sealed"))

        drv.probe_out = "FAILED 143\n"
        self.assertEqual(drv.get_status(sh_id).status, "CANCELLED")
        self.assertEqual(jobs.JobRecord.load(sh_id).status, "CANCELLED")
        jobs.seal_artifacts(drv, jobs.JobRecord.load(sh_id),
                            self.home_dir / "sh_done")
        self.assertTrue(jobs.JobRecord.load(sh_id).extra["artifacts_sealed"])

        # GKE: the record says COMPLETED while the Job is still active on
        # the cluster. Only the cluster's word seals, and then the final
        # pod log is what is sealed.
        gke = gke_job.GkeJobDriver.from_params({
            "namespace": "default",
            "image": "registry/torch-tpu@sha256:abc",
            "tpu_accelerator": "tpu7x",
            "tpu_topology": "2x2x1",
        })
        gke_id = "job-20261110070000-990044"
        gke_record = self._create_sealed(gke_id,
                                         backend="gke_job",
                                         status="RUNNING",
                                         extra={"outputs": []})
        gke_record.status = "COMPLETED"
        gke_record.save()
        cluster = {"job": '{"status": {"active": 1}}', "log": "partial\n"}

        def fake_kubectl(cmd, **_kw):
            joined = " ".join(cmd)
            if "logs" in joined:
                return subprocess.CompletedProcess(cmd, 0, cluster["log"], "")
            if "get job" in joined:
                return subprocess.CompletedProcess(cmd, 0, cluster["job"], "")
            return subprocess.CompletedProcess(cmd, 0, '{"items": []}', "")

        with mock.patch("subprocess.run", side_effect=fake_kubectl):
            jobs.seal_artifacts(gke, jobs.JobRecord.load(gke_id),
                                self.home_dir / "gke_mid")
        self.assertFalse(
            jobs.JobRecord.load(gke_id).extra.get("artifacts_sealed"))

        cluster.update(job='{"status": {"succeeded": 1}}', log="complete\n")
        with mock.patch("subprocess.run", side_effect=fake_kubectl):
            jobs.seal_artifacts(gke, jobs.JobRecord.load(gke_id),
                                self.home_dir / "gke_done")
        self.assertTrue(jobs.JobRecord.load(gke_id).extra["artifacts_sealed"])
        self.assertEqual(
            (self.home_dir / "gke_done" / f"{gke_id}.log").read_text(),
            "complete\n")

    def test_concurrent_seal_fetches_once_and_stale_mark_preserves_seal(self):
        """Concurrent seals fetch once; stale marks preserve concurrent extra keys and terminal status."""
        jid = "job-20261110070000-990055"
        declared = [{"remote": "summary.json"}]
        self._create_sealed(jid,
                            backend="local",
                            status="COMPLETED",
                            extra={"outputs": declared})
        stale_a = jobs.JobRecord.load(jid)
        stale_b = jobs.JobRecord.load(jid)
        stale_mark = jobs.JobRecord.load(jid)
        assert stale_a and stale_b and stale_mark

        fetches = 0
        entered = threading.Event()
        second_waiting = threading.Event()
        release = threading.Event()

        class _OneShotDriver:

            def get_status(self, _jid):
                return stale_a

            def fetch_artifacts(self, _jid, dest):
                nonlocal fetches
                fetches += 1
                if fetches > 1:
                    raise RuntimeError("remote prefix already deleted")
                entered.set()
                release.wait(timeout=5)
                (Path(dest) / "summary.json").write_text('{"ok":true}\n',
                                                         encoding="utf-8")
                return [Path(dest) / "summary.json"]

            def fetch_logs(self, _jid):
                return "done\n"

        drv = _OneShotDriver()
        out_a, out_b = self.home_dir / "out_a", self.home_dir / "out_b"
        real_path_lock = jobs.utils.path_lock
        lock_attempts = 0
        lock_mu = threading.Lock()

        def tracked_lock(lock_path):
            nonlocal lock_attempts
            if Path(lock_path).name == jobs.SEAL_LOCK_FILENAME:
                with lock_mu:
                    lock_attempts += 1
                    if lock_attempts == 2:
                        second_waiting.set()
            return real_path_lock(lock_path)

        with mock.patch.object(jobs.utils,
                               "path_lock",
                               side_effect=tracked_lock):
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fa = pool.submit(jobs.seal_artifacts, drv, stale_a, out_a)
                self.assertTrue(entered.wait(timeout=5))
                fb = pool.submit(jobs.seal_artifacts, drv, stale_b, out_b)
                self.assertTrue(second_waiting.wait(timeout=5))
                self.assertFalse(fb.done())
                release.set()
                fa.result()
                fb.result()

        self.assertEqual(fetches, 1)
        self.assertEqual((out_a / "summary.json").read_text(), '{"ok":true}\n')
        self.assertEqual((out_b / "summary.json").read_text(), '{"ok":true}\n')

        # Simulate a concurrent GCS token renewal written to `job.json` before stale `mark()`.
        renewed = jobs.JobRecord.load(jid)
        assert renewed is not None
        renewed.extra["token_expires"] = 999999.0
        renewed.save()

        # Stale terminal/non-terminal marks must preserve all on-disk extra fields and terminal status.
        stale_mark.mark("COMPLETED", exit_code=0)
        self.assertEqual(stale_mark.extra.get("token_expires"), 999999.0)
        stale_running = jobs.JobRecord.load(jid)
        assert stale_running is not None
        stale_running.status = "RUNNING"
        stale_running.mark("RUNNING")
        self.assertEqual(stale_running.status, "COMPLETED")
        reloaded = jobs.JobRecord.load(jid)
        assert reloaded is not None
        self.assertEqual(reloaded.status, "COMPLETED")
        self.assertEqual(reloaded.extra.get("token_expires"), 999999.0)
        self.assertTrue(reloaded.extra.get("artifacts_sealed"))
        self.assertIn("summary.json", reloaded.extra.get("sealed_artifacts"))

        # A symlinked `.seal.lock` must be rejected before opening the target.
        sym_jid = "job-20261110070000-990056"
        sym_rec = self._create_sealed(sym_jid,
                                      backend="local",
                                      status="COMPLETED",
                                      extra={"outputs": declared})
        outside_target = self.home_dir / "outside_lock_target"
        (sym_rec.directory /
         jobs.SEAL_LOCK_FILENAME).symlink_to(outside_target)
        with self.assertRaises(jobs.utils.TpuAgentSuiteError):
            jobs.seal_artifacts(drv, sym_rec, self.home_dir / "out_sym")
        self.assertFalse(outside_target.exists())

    def test_copy_tree_preserves_intra_tree_hardlinks_without_sharing_sealed_inodes(
            self):
        """Mirrored artifact views stay hardlinked inside dest without linking to sealed/."""
        jid = "job-20261110070000-990077"
        declared = [{"remote": "profile/rank0.xplane.pb"}]
        rec = self._create_sealed(jid,
                                  backend="local",
                                  status="COMPLETED",
                                  extra={"outputs": declared})
        payload = b"xplane-trace-bytes" * 64

        class _HardlinkFetchDriver:

            def get_status(self, _jid):
                return rec

            def fetch_artifacts(self, _jid, dest):
                dest = Path(dest)
                p1 = (dest / "outputs" / "pod-0" / "tpu-agent-suite-outputs" /
                      "profile" / "rank0.xplane.pb")
                p2 = (dest / "tpu-agent-suite-outputs" / "profile" /
                      "rank0.xplane.pb")
                p3 = dest / "profile" / "rank0.xplane.pb"
                p1.parent.mkdir(parents=True, exist_ok=True)
                p1.write_bytes(payload)
                for mirror in (p2, p3):
                    mirror.parent.mkdir(parents=True, exist_ok=True)
                    os.link(p1, mirror)
                return [p1, p2, p3]

            def fetch_logs(self, _jid):
                return "done\n"

        dest = self.home_dir / "served_hardlinks"
        jobs.seal_artifacts(_HardlinkFetchDriver(), rec, dest)

        sealed_dir = rec.directory / jobs.SEALED_ARTIFACTS_DIRNAME
        rel_paths = [
            Path(
                "outputs/pod-0/tpu-agent-suite-outputs/profile/rank0.xplane.pb"
            ),
            Path("tpu-agent-suite-outputs/profile/rank0.xplane.pb"),
            Path("profile/rank0.xplane.pb"),
        ]
        sealed_inodes = {(sealed_dir / r).stat().st_ino for r in rel_paths}
        dest_inodes = {(dest / r).stat().st_ino for r in rel_paths}
        self.assertEqual(len(sealed_inodes), 1)
        self.assertEqual(len(dest_inodes), 1)
        # Zero shared inodes between sealed/ and dest/.
        self.assertNotEqual(sealed_inodes, dest_inodes)
        self.assertEqual((dest / rel_paths[0]).stat().st_nlink, 3)

        # Mutating dest must never mutate sealed/.
        (dest / rel_paths[2]).write_bytes(b"tampered")
        self.assertEqual((sealed_dir / rel_paths[2]).read_bytes(), payload)

    def test_copy_tree_replaces_existing_directory_at_file_target(
            self) -> None:
        """_copy_tree replaces a colliding directory at `target` without raising IsADirectoryError."""
        src = self.home_dir / "copy_src"
        dest = self.home_dir / "copy_dest"
        (src / "summary.json").parent.mkdir(parents=True, exist_ok=True)
        (src / "summary.json").write_bytes(b'{"ok": true}')
        colliding_dir = dest / "summary.json"
        (colliding_dir / "nested").mkdir(parents=True, exist_ok=True)
        (colliding_dir / "nested" / "old.txt").write_bytes(b"stale")

        (src / "sub" / "nested.json").parent.mkdir(parents=True, exist_ok=True)
        (src / "sub" / "nested.json").write_bytes(b'{"n": 1}')
        (dest / "sub").write_bytes(b"file colliding with parent dir")
        copied = jobs.copy_tree(src, dest)
        self.assertEqual(copied,
                         [dest / "sub" / "nested.json", dest / "summary.json"])
        self.assertTrue((dest / "summary.json").is_file())
        self.assertEqual((dest / "summary.json").read_bytes(), b'{"ok": true}')
        self.assertEqual((dest / "sub" / "nested.json").read_bytes(),
                         b'{"n": 1}')

    def test_partial_seal_on_staging_not_configured_respects_outputs_in_log(
            self) -> None:
        """Lost large pod-log outputs still seal landed small outputs; GCS-staged ones stay unsealed."""
        from framework.compute.drivers import errors

        declared = [{"remote": "summary.json"}, {"remote": "wmb_out.tgz"}]
        payload = b'{"status": "ok"}\n'

        # 1. `outputs_in_log` set: pod already exited without GCS; partial seal + re-raise.
        log_jid = "job-20261110070000-990081"
        log_rec = self._create_sealed(
            log_jid,
            backend="gke_job",
            status="COMPLETED",
            extra={
                "outputs": declared,
                "outputs_in_log": "no_bucket"
            },
        )

        class _PartialLogDriver:

            def get_status(self, _jid):
                return log_rec

            def fetch_artifacts(self, _jid, dest):
                (Path(dest) / "summary.json").write_bytes(payload)
                raise errors.NotConfigured(
                    "outputs too large for pod log",
                    "STAGING_NOT_CONFIGURED",
                    ["staging_bucket"],
                )

            def fetch_logs(self, _jid):
                return "pod log\n"

        with self.assertRaises(errors.NotConfigured) as ctx:
            jobs.seal_artifacts(_PartialLogDriver(), log_rec, None)
        self.assertEqual(ctx.exception.error_code, "STAGING_NOT_CONFIGURED")
        reloaded = jobs.JobRecord.load(log_jid)
        assert reloaded is not None
        self.assertTrue(reloaded.extra.get("artifacts_sealed"))
        self.assertEqual(reloaded.extra.get("sealed_artifacts"),
                         {"summary.json": _sha256_bytes(payload)})

        # 2. `outputs_in_log` unset: bucket merely cleared locally; must NOT seal so retry works.
        gcs_jid = "job-20261110070000-990082"
        gcs_rec = self._create_sealed(
            gcs_jid,
            backend="gke_job",
            status="COMPLETED",
            extra={"outputs": declared},
        )
        attempts = 0

        class _RecoverableGcsDriver:

            def get_status(self, _jid):
                return gcs_rec

            def fetch_artifacts(self, _jid, dest):
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    raise errors.NotConfigured(
                        "staging_bucket unset",
                        "STAGING_NOT_CONFIGURED",
                        ["staging_bucket"],
                    )
                (Path(dest) / "summary.json").write_bytes(payload)
                (Path(dest) / "wmb_out.tgz").write_bytes(b"tgz")
                return [
                    Path(dest) / "summary.json",
                    Path(dest) / "wmb_out.tgz"
                ]

            def fetch_logs(self, _jid):
                return "pod log\n"

        drv = _RecoverableGcsDriver()
        with self.assertRaises(errors.NotConfigured):
            jobs.seal_artifacts(drv, gcs_rec, None)
        self.assertFalse(
            jobs.JobRecord.load(gcs_jid).extra.get("artifacts_sealed"))
        jobs.seal_artifacts(drv, jobs.JobRecord.load(gcs_jid), None)
        after = jobs.JobRecord.load(gcs_jid)
        assert after is not None
        self.assertTrue(after.extra.get("artifacts_sealed"))
        self.assertEqual(set(after.extra["sealed_artifacts"]),
                         {"summary.json", "wmb_out.tgz"})


if __name__ == "__main__":
    unittest.main()
