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
"""Tests for `runtime.py hc job artifacts` (manifest, `--file`, `--export`, settlement)."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import tarfile
import time
import unittest
from unittest import mock

from framework import jsonio
from framework import paths as base_paths
from framework.compute.drivers import errors as compute_errors
from framework.compute.drivers import jobs as compute_jobs
from framework.hc import db, jobs_ops, paths
from framework.tests.hc import test_jobs_ops

Path = pathlib.Path


class TestJobArtifactsCli(test_jobs_ops.LocalHcJobsTestCase):
    """End-to-end tests for sealed single jobs, sweeps, sweep children, and exports."""

    def _open_and_run_acc_and_sweep(self) -> tuple[str, str]:
        self.assertEqual(
            self._run_hc("campaign", "open", str(self.camp_json),
                         str(self.proto_json), "--code-dir",
                         str(self.code_dir))[0],
            0,
        )
        _, out_e2e = self._run_hc("e2e-benchmark", "submit", "--candidate",
                                  "1")
        _, out_acc = self._run_hc("accuracy", "submit", "--candidate", "1")
        self._wait_all_settled()
        return json.loads(out_e2e)["job_id"], json.loads(out_acc)["job_id"]

    def test_accuracy_manifest_file_reads_and_no_shadowing(self) -> None:
        _, acc_id = self._open_and_run_acc_and_sweep()
        self.assertFalse(
            (base_paths.get_run_artifacts_dir(self.run_id) / acc_id).exists())
        acc_rec = compute_jobs.JobRecord.load(acc_id)
        assert acc_rec is not None
        self.assertEqual(
            {s["remote"]
             for s in (acc_rec.extra.get("outputs") or [])},
            {"summary.json", "eval_out.tar.gz", "server.log"},
        )

        rc, out = self._run_hc("job", "artifacts", acc_id)
        self.assertEqual(rc, 0, self._last_stderr)
        manifest = json.loads(out)
        self.assertTrue(manifest["sealed"])
        self.assertEqual(manifest["status"], "Succeeded")
        by_path = {f["path"]: f for f in manifest["files"]}
        self.assertTrue(
            {"summary.json", "eval_out.tar.gz", "server.log"} <= set(by_path))
        self.assertEqual(set(by_path["summary.json"]), {"path", "size_bytes"})

        # Plain file, truncation, binary, traversal, and bad `--max-bytes` error message.
        rc, out = self._run_hc("job", "artifacts", acc_id, "--file",
                               "summary.json")
        self.assertEqual(rc, 0, self._last_stderr)
        fdoc = json.loads(out)
        self.assertEqual(
            set(fdoc),
            {"job_id", "path", "size_bytes", "truncated", "content"})
        self.assertEqual(json.loads(fdoc["content"])["status"], "ok")

        rc, out = self._run_hc("job", "artifacts", acc_id, "--file",
                               "summary.json", "--max-bytes", "8")
        self.assertEqual(rc, 0)
        trunc = json.loads(out)
        self.assertTrue(trunc["truncated"])
        self.assertEqual(len(trunc["content"].encode("utf-8")), 8)

        self.assertNotEqual(
            self._run_hc("job", "artifacts", acc_id, "--file", "summary.json",
                         "--max-bytes", "0")[0], 0)
        self.assertIn("byte count", self._last_stderr.lower())
        self.assertNotEqual(
            self._run_hc("job", "artifacts", acc_id, "--file",
                         "eval_out.tar.gz")[0], 0)
        self.assertIn("binary", self._last_stderr.lower())
        self.assertNotEqual(
            self._run_hc("job", "artifacts", acc_id, "--file",
                         "../job.json")[0], 0)

    def test_export_boundaries_and_collisions(self) -> None:
        sweep_id, acc_id = self._open_and_run_acc_and_sweep()

        # Exports into workspace and runs/<run_id>/artifacts/, replacing file/dir collisions.
        ws_export = self.workspace / "exported_sweep"
        ws_export.mkdir()
        (ws_export / "serving_bench").write_text("file collision",
                                                 encoding="utf-8")
        rc, out = self._run_hc("job", "artifacts", sweep_id, "--export",
                               str(ws_export))
        self.assertEqual(rc, 0, self._last_stderr)
        exp_doc = json.loads(out)
        self.assertFalse(exp_doc["sealed"])
        self.assertEqual(exp_doc["status"], "Succeeded")
        self.assertTrue(
            (ws_export / "serving_bench" / "summary.json").is_file())

        run_export = (base_paths.get_run_artifacts_dir(self.run_id) /
                      "review_export" / acc_id)
        rc, out = self._run_hc("job", "artifacts", acc_id, "--export",
                               str(run_export))
        self.assertEqual(rc, 0, self._last_stderr)
        self.assertTrue(json.loads(out)["sealed"])
        self.assertTrue((run_export / "summary.json").is_file())

        # Rejects outside workspace, worktrees/, and symlinked destinations.
        outside = self.workspace.parent / "outside_dir"
        outside.mkdir(exist_ok=True)
        sym_dest = self.workspace / "sym_export"
        sym_dest.symlink_to(outside)
        for bad in (outside, self.workspace / "worktrees" / "wt-1", sym_dest):
            with self.subTest(bad=bad):
                self.assertNotEqual(
                    self._run_hc("job", "artifacts", acc_id, "--export",
                                 str(bad))[0], 0)

    def test_auto_settle_on_demand_sealing_inflight_and_imported_scoping(
            self) -> None:
        self.assertEqual(
            self._run_hc("campaign", "open", str(self.camp_json),
                         str(self.proto_json), "--code-dir",
                         str(self.code_dir))[0],
            0,
        )
        _, out_e2e = self._run_hc("e2e-benchmark", "submit", "--candidate",
                                  "1")
        _, out_acc = self._run_hc("accuracy", "submit", "--candidate", "1")
        sweep_id = json.loads(out_e2e)["job_id"]
        acc_id = json.loads(out_acc)["job_id"]

        # Wait until the accuracy job finishes on the backend, WITHOUT calling hc status/poll.
        acc_dir = paths.get_sealed_jobs_root() / acc_id
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not (acc_dir /
                                                   "exit_code.txt").is_file():
            time.sleep(0.05)

        # 1. Auto-settlement: `hc job artifacts` settles a completed Dispatched single job.
        rc, out = self._run_hc("job", "artifacts", acc_id, "--file",
                               "summary.json")
        self.assertEqual(rc, 0, self._last_stderr)
        self.assertEqual(
            json.loads(json.loads(out)["content"])["status"], "ok")

        # 2. Unsealed Failed single job retries sealing on demand.
        failed_id = "job-20261118000001-fa11ed"
        f_dir = paths.get_sealed_jobs_root() / failed_id
        f_dir.mkdir(parents=True, exist_ok=True)
        (f_dir / "summary.json").write_text('{"status":"failed"}\n',
                                            encoding="utf-8")
        (f_dir / "output.log").write_text("boom\n", encoding="utf-8")
        (f_dir / "exit_code.txt").write_text("1\n", encoding="utf-8")
        jsonio.write_json(
            f_dir / "job.json", {
                "job_id": failed_id,
                "backend": "local",
                "run_id": self.run_id,
                "status": "FAILED",
                "exit_code": 1,
                "start_time": "2026-11-18T00:00:00+00:00",
                "extra": {
                    "outputs": [{
                        "remote": "summary.json",
                        "local": "summary.json"
                    }]
                },
            })
        with db.open_db() as conn, db.transaction(conn):
            conn.execute(
                "INSERT INTO Jobs (job_id, candidate, protocol, kind, status) "
                "VALUES (?, 1, 1, 'Accuracy', 'Failed')", (failed_id, ))
        rc, out = self._run_hc("job", "artifacts", failed_id, "--file",
                               "summary.json")
        self.assertEqual(rc, 0, self._last_stderr)
        self.assertEqual(
            json.loads(json.loads(out)["content"])["status"], "failed")

        # 3. In-flight Dispatched single job and sweep are rejected (even if bench/ exists).
        inflight_id = "job-20261118000002-112233"
        i_dir = paths.get_sealed_jobs_root() / inflight_id
        i_dir.mkdir(parents=True, exist_ok=True)
        jsonio.write_json(
            i_dir / "job.json", {
                "job_id": inflight_id,
                "backend": "local",
                "run_id": self.run_id,
                "status": "RUNNING",
                "pid": os.getpid(),
                "pid_started": compute_jobs.process_started(os.getpid()),
                "start_time": "2026-11-18T00:00:00+00:00",
                "extra": {
                    "outputs": [{
                        "remote": "summary.json",
                        "local": "summary.json"
                    }]
                },
            })
        inflight_sw = "sweep_20261118000002_aabbcc"
        sw_bench = paths.get_campaign_sweeps_dir(1) / inflight_sw / "bench"
        sw_bench.mkdir(parents=True, exist_ok=True)
        (sw_bench / "summary.json").write_text('{"partial": true}\n',
                                               encoding="utf-8")
        jsonio.write_json(
            sw_bench.parent / "wrapper_meta.json", {
                "pid": os.getpid(),
                "pid_start_token": compute_jobs.process_started(os.getpid()),
                "sweep_job_id": inflight_sw,
                "campaign_id": 1,
                "run_id": self.run_id,
            })
        with db.open_db() as conn, db.transaction(conn):
            conn.execute(
                "INSERT INTO Jobs (job_id, candidate, protocol, kind, status) "
                "VALUES (?, 1, 1, 'Accuracy', 'Dispatched')", (inflight_id, ))
            conn.execute(
                "INSERT INTO Jobs (job_id, candidate, protocol, trial, kind, status) "
                "VALUES (?, 1, 1, 't_live', 'E2E_Benchmark', 'Dispatched')",
                (inflight_sw, ))
        for live_id in (inflight_id, inflight_sw):
            rc, _ = self._run_hc("job", "artifacts", live_id)
            self.assertNotEqual(rc, 0, live_id)
            self.assertIn("INVALID_STATE", self._last_stderr)
        with db.open_db() as conn, db.transaction(conn):
            conn.execute(
                "UPDATE Jobs SET status = 'Cancelled' WHERE job_id IN (?, ?)",
                (inflight_id, inflight_sw))

        # 4. Imported baseline scoping + directory collision on `--export`.
        imp_dir = paths.get_campaign_root(1) / "imported_baseline"
        imp_dir.mkdir(parents=True, exist_ok=True)
        (imp_dir / "benchmark_summary.json").write_text('{"bench": 1}\n',
                                                        encoding="utf-8")
        (imp_dir / "accuracy_summary.json").write_text('{"acc": 1}\n',
                                                       encoding="utf-8")
        with db.open_db() as conn, db.transaction(conn):
            conn.execute(
                "INSERT INTO Jobs (job_id, candidate, protocol, trial, kind, status) "
                "VALUES ('imported_e2e_c1_deadbeef', 1, 1, 'imported_baseline', 'E2E', 'Succeeded')"
            )
        rc, out = self._run_hc("job", "artifacts", "imported_e2e_c1_deadbeef")
        self.assertEqual(rc, 0, self._last_stderr)
        imp_doc = json.loads(out)
        self.assertFalse(imp_doc["sealed"])
        self.assertEqual([f["path"] for f in imp_doc["files"]],
                         ["benchmark_summary.json"])
        self.assertNotEqual(
            self._run_hc("job", "artifacts", "imported_e2e_c1_deadbeef",
                         "--file", "accuracy_summary.json")[0], 0)
        imp_export = self.workspace / "imp_export"
        (imp_export / "benchmark_summary.json").mkdir(parents=True)
        rc, _ = self._run_hc("job", "artifacts", "imported_e2e_c1_deadbeef",
                             "--export", str(imp_export))
        self.assertEqual(rc, 0, self._last_stderr)
        self.assertTrue((imp_export / "benchmark_summary.json").is_file())

        # 5. On-demand `sweep_child` sealing (without pre-sealing) works even after campaign close.
        self._wait_all_settled()
        child_id = jsonio.load_json(
            paths.get_campaign_sweeps_dir(1) / sweep_id / "bench" /
            "sweep_status.json")["servers"][0]["job_id"]
        child_rec = compute_jobs.JobRecord.load(child_id)
        assert child_rec is not None
        (child_rec.directory / "exit_code.txt").write_text("0\n",
                                                           encoding="utf-8")
        (child_rec.directory / "output.log").write_text("child server log\n",
                                                        encoding="utf-8")
        self.assertFalse(child_rec.extra.get("artifacts_sealed"))
        self.assertEqual(self._run_hc("campaign", "close")[0], 0)
        rc, out = self._run_hc("job", "artifacts", child_id)
        self.assertEqual(rc, 0, self._last_stderr)
        child_doc = json.loads(out)
        self.assertTrue(child_doc["sealed"])
        self.assertIn(f"{child_id}.log",
                      {f["path"]
                       for f in child_doc["files"]})
        self.assertNotEqual(
            self._run_hc("job", "artifacts", "job-20261118000000-000000")[0],
            0)

    def test_partial_seal_on_staging_not_configured_settles_and_reads_summary(
            self) -> None:
        """A `gke_job` losing large pod-log outputs still settles Succeeded via sealed `summary.json`."""
        self.assertEqual(
            self._run_hc("campaign", "open", str(self.camp_json),
                         str(self.proto_json), "--code-dir",
                         str(self.code_dir))[0],
            0,
        )
        jid = "job-20261118000009-abcdef"
        jdir = paths.get_sealed_jobs_root() / jid
        jdir.mkdir(parents=True, exist_ok=True)
        declared = [
            {
                "remote": "summary.json",
                "local": "summary.json"
            },
            {
                "remote": "eval_out.tar.gz",
                "local": "eval_out.tar.gz"
            },
            {
                "remote": "server.log",
                "local": "server.log"
            },
        ]
        jsonio.write_json(
            jdir / "job.json", {
                "job_id": jid,
                "backend": "gke_job",
                "run_id": self.run_id,
                "status": "COMPLETED",
                "start_time": "2026-11-18T00:00:00+00:00",
                "extra": {
                    "outputs": declared,
                    "outputs_in_log": "no_bucket"
                },
            })
        rec = compute_jobs.JobRecord.load(jid)
        assert rec is not None
        with db.open_db() as conn, db.transaction(conn):
            conn.execute(
                "INSERT INTO Jobs (job_id, candidate, protocol, kind, status) "
                "VALUES (?, 1, 1, 'Accuracy', 'Dispatched')", (jid, ))

        summary_bytes = json.dumps({
            "status": "ok",
            "scores": {
                "mmlu_pro/exact_match,custom-extract": 0.72
            },
        }).encode("utf-8")

        class _PartialGkeDriver:

            def get_status(self, _jid):
                return rec

            def fetch_artifacts(self, _jid, dest):
                (Path(dest) / "summary.json").write_bytes(summary_bytes)
                raise compute_errors.NotConfigured(
                    "outputs too large for pod log",
                    "STAGING_NOT_CONFIGURED",
                    ["staging_bucket"],
                )

            def fetch_logs(self, _jid):
                return "eval log\n"

        def fake_compute(*, subargs, **_kw):
            if subargs[1] == "status":
                return subprocess.CompletedProcess(["rt"], 0,
                                                   '{"status":"COMPLETED"}\n',
                                                   "")
            try:
                compute_jobs.seal_artifacts(_PartialGkeDriver(), rec, None)
            except compute_errors.NotConfigured as exc:
                return subprocess.CompletedProcess(["rt"], 1, "",
                                                   f"{exc.error_code}: {exc}")
            return subprocess.CompletedProcess(["rt"], 0, "{}", "")

        with mock.patch.object(jobs_ops,
                               "run_runtime_compute",
                               side_effect=fake_compute):
            rc, out = self._run_hc("job", "artifacts", jid, "--file",
                                   "summary.json")
        self.assertEqual(rc, 0, self._last_stderr)
        self.assertEqual(
            json.loads(json.loads(out)["content"])["scores"]
            ["mmlu_pro/exact_match,custom-extract"], 0.72)
        with db.open_db() as conn:
            row = db.exec_query(conn,
                                "get_campaign_job",
                                job_id=jid,
                                campaign_id=1).fetchone()
        self.assertEqual(row["status"], "Succeeded")
        self.assertEqual(row["accuracy_value"], 0.72)

    def test_json_microbenchmark_declares_and_exports_wmb_out_tgz(
            self) -> None:
        steps_plan = self.workspace / "plan.steps.json"
        steps_plan.write_text('{"cells": []}\n', encoding="utf-8")
        micro_json_proto = self.workspace / "micro_json_proto.json"
        proto_doc = json.loads(self.micro_json.read_text(encoding="utf-8"))
        proto_doc["execution_spec"][
            "microbenchmark_target"] = "plan.steps.json"
        micro_json_proto.write_text(json.dumps(proto_doc), encoding="utf-8")
        self.assertEqual(
            self._run_hc("campaign", "open", str(self.camp_json),
                         str(self.proto_json), "--code-dir",
                         str(self.code_dir), "--microbenchmark-protocol",
                         str(micro_json_proto))[0],
            0,
            self._last_stderr,
        )
        rc, out = self._run_hc("microbenchmark", "submit", "--candidate", "1",
                               "--trial", "t_json")
        self.assertEqual(rc, 0, self._last_stderr)
        jid = json.loads(out)["job_id"]
        self._wait_all_settled()

        rec = compute_jobs.JobRecord.load(jid)
        assert rec is not None
        self.assertEqual(
            {s["remote"]
             for s in (rec.extra.get("outputs") or [])},
            {"summary.json", "wmb_out.tgz"},
        )
        self.assertFalse(
            (base_paths.get_run_artifacts_dir(self.run_id) / jid).exists())
        self.assertNotEqual(
            self._run_hc("job", "artifacts", jid, "--file", "wmb_out.tgz")[0],
            0)

        exp = self.workspace / "wmb_export"
        rc, _ = self._run_hc("job", "artifacts", jid, "--export", str(exp))
        self.assertEqual(rc, 0, self._last_stderr)
        with tarfile.open(exp / "wmb_out.tgz", "r:gz") as tf:
            names = {
                m.name.lstrip("./")
                for m in tf.getmembers() if m.isfile()
            }
        self.assertIn("image.txt", names)
        self.assertIn("effective_args.json", names)
        self.assertIn("wmb/forward/result.json", names)


if __name__ == "__main__":
    unittest.main()
