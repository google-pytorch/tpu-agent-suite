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
"""Hermetic unit tests for `eval/verifiers/common/time_accounting.py`."""

from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
import pathlib
import unittest

from eval.tests.verifiers import helpers
from eval.verifiers.common import time_accounting

_EPOCH = dt.datetime(2026, 1, 1, 0, 0, 0, tzinfo=dt.timezone.utc)


def _ts(offset_s: float) -> str:
    return (_EPOCH + dt.timedelta(seconds=offset_s)).isoformat().replace(
        "+00:00", "Z")


def _write_job(
    logs_dir: pathlib.Path,
    job_id: str,
    payload: dict,
    *,
    subdir: str = "artifacts/jobs",
) -> None:
    job_dir = logs_dir / subdir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "job.json").write_text(json.dumps(payload), encoding="utf-8")


def _write_result(logs_dir: pathlib.Path, start_s: float,
                  end_s: float) -> None:
    (logs_dir / "result.json").write_text(
        json.dumps({
            "started_at": _ts(start_s - 30),
            "finished_at": _ts(end_s + 30),
            "agent_execution": {
                "started_at": _ts(start_s),
                "finished_at": _ts(end_s),
            },
        }),
        encoding="utf-8",
    )


class TimeAccountingTest(unittest.TestCase):

    def test_single_job_splits_infra_tpu_exec_and_active(self) -> None:
        with helpers.harness() as dirs:
            _write_result(dirs.logs, 0, 1000)
            _write_job(
                dirs.logs,
                "job-a",
                {
                    "job_id": "job-a",
                    "status": "COMPLETED",
                    "start_time": _ts(100),
                    "end_time": _ts(920),
                    "extra": {
                        "container_started_at": _ts(300),
                        "container_finished_at": _ts(600),
                    },
                },
            )
            summary = time_accounting.summarize_logs_dir(dirs.logs)

        self.assertEqual(
            summary,
            {
                "source": "job_json",
                "total_wall_clock_s": 1000.0,
                "infra_wait_time_s": 200.0,
                "active_time_s": 800.0,
                "active_breakdown": {
                    "tpu_execution_time_s": 300.0,
                    "agent_local_time_s": 500.0,
                },
                "infra_wait_ratio": 0.2,
                "infra_bottlenecked": False,
                "tpu_job_count": 1,
            },
        )

    def test_parallel_jobs_union_merge_without_double_counting(self) -> None:
        with helpers.harness() as dirs:
            _write_result(dirs.logs, 0, 1000)
            _write_job(
                dirs.logs,
                "job-a",
                {
                    "job_id": "job-a",
                    "status": "COMPLETED",
                    "start_time": _ts(100),
                    "end_time": _ts(600),
                    "extra": {
                        "container_started_at": _ts(300),
                        "container_finished_at": _ts(600),
                    },
                },
            )
            _write_job(
                dirs.logs,
                "job-b",
                {
                    "job_id": "job-b",
                    "status": "COMPLETED",
                    "start_time": _ts(200),
                    "end_time": _ts(700),
                    "extra": {
                        "container_started_at": _ts(400),
                        "container_finished_at": _ts(700),
                    },
                },
            )
            summary = time_accounting.summarize_logs_dir(dirs.logs)

        # Running wins over pending: tpu=[300,700] (400s); pending-tpu=[100,300] (200s).
        self.assertEqual(summary["infra_wait_time_s"], 200.0)
        self.assertEqual(summary["active_time_s"], 800.0)
        self.assertEqual(
            summary["active_breakdown"],
            {
                "tpu_execution_time_s": 400.0,
                "agent_local_time_s": 400.0,
            },
        )
        self.assertEqual(summary["tpu_job_count"], 2)

    def test_running_serve_job_wins_over_concurrent_queued_job(self) -> None:
        with helpers.harness() as dirs:
            _write_result(dirs.logs, 0, 1000)
            _write_job(
                dirs.logs,
                "job-serve",
                {
                    "job_id": "job-serve",
                    "status": "COMPLETED",
                    "start_time": _ts(100),
                    "end_time": _ts(900),
                    "extra": {
                        "container_started_at": _ts(100),
                        "container_finished_at": _ts(900),
                    },
                },
            )
            _write_job(
                dirs.logs,
                "job-queued",
                {
                    "job_id": "job-queued",
                    "status": "CANCELLED",
                    "start_time": _ts(150),
                    "end_time": _ts(850),
                    "extra": {
                        "never_started": True
                    },
                },
            )
            summary = time_accounting.summarize_logs_dir(dirs.logs)

        self.assertEqual(summary["infra_wait_time_s"], 0.0)
        self.assertFalse(summary["infra_bottlenecked"])
        self.assertEqual(summary["active_breakdown"]["tpu_execution_time_s"],
                         800.0)

    def test_cpu_only_jobs_excluded_from_tpu_spans(self) -> None:
        with helpers.harness() as dirs:
            _write_result(dirs.logs, 0, 500)
            _write_job(
                dirs.logs,
                "cpu-helper",
                {
                    "job_id": "cpu-helper",
                    "status": "COMPLETED",
                    "start_time": _ts(10),
                    "end_time": _ts(400),
                    "extra": {
                        "cpu_only": True,
                        "container_started_at": _ts(12),
                        "container_finished_at": _ts(390),
                    },
                },
            )
            summary = time_accounting.summarize_logs_dir(dirs.logs)

        self.assertEqual(summary["source"], "job_json")
        self.assertEqual(summary["tpu_job_count"], 0)
        self.assertEqual(summary["infra_wait_time_s"], 0.0)
        self.assertEqual(summary["active_time_s"], 500.0)
        self.assertEqual(
            summary["active_breakdown"],
            {
                "tpu_execution_time_s": 0.0,
                "agent_local_time_s": 500.0,
            },
        )

    def test_never_started_and_pre_start_failed_count_as_infra_wait(
            self) -> None:
        with helpers.harness() as dirs:
            _write_result(dirs.logs, 0, 1000)
            _write_job(
                dirs.logs,
                "job-never-started",
                {
                    "job_id": "job-never-started",
                    "status": "FAILED",
                    "start_time": _ts(100),
                    "end_time": _ts(400),
                    "extra": {
                        "never_started": True,
                    },
                },
            )
            _write_job(
                dirs.logs,
                "job-failed-queue",
                {
                    "job_id": "job-failed-queue",
                    "status": "FAILED",
                    "start_time": _ts(500),
                    "end_time": _ts(700),
                    "extra": {
                        "container_finished_at": _ts(650),
                    },
                },
            )
            summary = time_accounting.summarize_logs_dir(dirs.logs)

        self.assertEqual(summary["infra_wait_time_s"], 450.0)
        self.assertEqual(summary["active_time_s"], 550.0)
        self.assertEqual(
            summary["active_breakdown"],
            {
                "tpu_execution_time_s": 0.0,
                "agent_local_time_s": 550.0,
            },
        )

    def test_container_started_overrides_stale_never_started_flag(
            self) -> None:
        with helpers.harness() as dirs:
            _write_result(dirs.logs, 0, 1000)
            _write_job(
                dirs.logs,
                "job-deactivated-after-start",
                {
                    "job_id": "job-deactivated-after-start",
                    "status": "FAILED",
                    "start_time": _ts(100),
                    "end_time": _ts(600),
                    "extra": {
                        "admitted_at": _ts(140),
                        "container_started_at": _ts(150),
                        "never_started": True,
                    },
                },
            )
            summary = time_accounting.summarize_logs_dir(dirs.logs)

        self.assertEqual(summary["infra_wait_time_s"], 50.0)
        self.assertEqual(summary["active_time_s"], 950.0)
        self.assertEqual(
            summary["active_breakdown"],
            {
                "tpu_execution_time_s": 450.0,
                "agent_local_time_s": 500.0,
            },
        )

    def test_cancelled_started_job_falls_back_to_end_time(self) -> None:
        with helpers.harness() as dirs:
            _write_result(dirs.logs, 0, 1000)
            _write_job(
                dirs.logs,
                "job-serve",
                {
                    "job_id": "job-serve",
                    "status": "CANCELLED",
                    "start_time": _ts(100),
                    "end_time": _ts(700),
                    "extra": {
                        "container_started_at": _ts(250),
                    },
                },
            )
            summary = time_accounting.summarize_logs_dir(dirs.logs)

        self.assertEqual(summary["infra_wait_time_s"], 150.0)
        self.assertEqual(summary["active_time_s"], 850.0)
        self.assertEqual(
            summary["active_breakdown"],
            {
                "tpu_execution_time_s": 450.0,
                "agent_local_time_s": 400.0,
            },
        )

    def test_unavailable_when_jobs_missing_or_lack_cluster_timestamps(
            self) -> None:
        with self.subTest("missing_jobs"), helpers.harness() as dirs:
            _write_result(dirs.logs, 0, 300)
            summary = time_accounting.summarize_logs_dir(dirs.logs)
            self.assertEqual(summary["source"], "unavailable")
            self.assertEqual(summary["total_wall_clock_s"], 300.0)

        with self.subTest(
                "missing_cluster_timestamps"), helpers.harness() as dirs:
            _write_result(dirs.logs, 0, 600)
            _write_job(
                dirs.logs,
                "job-no-timestamps",
                {
                    "job_id": "job-no-timestamps",
                    "status": "COMPLETED",
                    "start_time": _ts(50),
                    "end_time": _ts(500),
                    "extra": {},
                },
            )
            _write_job(
                dirs.logs,
                "job-unstarted-only",
                {
                    "job_id": "job-unstarted-only",
                    "status": "CANCELLED",
                    "start_time": _ts(510),
                    "end_time": _ts(560),
                    "extra": {
                        "never_started": True
                    },
                },
            )
            summary = time_accounting.summarize_logs_dir(dirs.logs)
            self.assertEqual(summary["source"], "unavailable")
            self.assertEqual(summary["infra_wait_time_s"], 0.0)
            self.assertEqual(summary["tpu_job_count"], 2)

        with self.subTest(
                "cancelled_without_never_started"), helpers.harness() as dirs:
            _write_result(dirs.logs, 0, 600)
            _write_job(
                dirs.logs,
                "job-legacy-cancel",
                {
                    "job_id": "job-legacy-cancel",
                    "status": "CANCELLED",
                    "start_time": _ts(50),
                    "end_time": _ts(500),
                    "extra": {
                        "error": "Cancelled while: Pod is running",
                    },
                },
            )
            summary = time_accounting.summarize_logs_dir(dirs.logs)
            self.assertEqual(summary["source"], "unavailable")
            self.assertEqual(summary["infra_wait_time_s"], 0.0)

        with self.subTest("cancelled_without_never_started_in_multi_job_trial"
                          ), helpers.harness() as dirs:
            _write_result(dirs.logs, 0, 1000)
            _write_job(
                dirs.logs,
                "job-ok",
                {
                    "job_id": "job-ok",
                    "status": "COMPLETED",
                    "start_time": _ts(100),
                    "end_time": _ts(300),
                    "extra": {
                        "container_started_at": _ts(150),
                        "container_finished_at": _ts(300),
                    },
                },
            )
            _write_job(
                dirs.logs,
                "job-cancel-unknown",
                {
                    "job_id": "job-cancel-unknown",
                    "status": "CANCELLED",
                    "start_time": _ts(400),
                    "end_time": _ts(900),
                    "extra": {},
                },
            )
            summary = time_accounting.summarize_logs_dir(dirs.logs)
            self.assertEqual(summary["source"], "job_json")
            self.assertEqual(summary["infra_wait_time_s"], 50.0)

        with self.subTest(
                "running_without_container_started_not_billed_as_wait"
        ), helpers.harness() as dirs:
            _write_result(dirs.logs, 0, 1000)
            _write_job(
                dirs.logs,
                "job-running-no-start",
                {
                    "job_id": "job-running-no-start",
                    "status": "RUNNING",
                    "start_time": _ts(100),
                    "extra": {
                        "admitted_at": _ts(150),
                    },
                },
            )
            summary = time_accounting.summarize_logs_dir(dirs.logs)
            self.assertEqual(summary["source"], "job_json")
            self.assertEqual(summary["infra_wait_time_s"], 0.0)
            self.assertEqual(summary["active_time_s"], 1000.0)

    def test_job_root_precedence_and_fallback(self) -> None:
        with self.subTest("primary_root_wins"), helpers.harness() as dirs:
            _write_result(dirs.logs, 0, 1000)
            _write_job(
                dirs.logs,
                "job-primary",
                {
                    "job_id": "job-primary",
                    "status": "COMPLETED",
                    "start_time": _ts(100),
                    "end_time": _ts(400),
                    "extra": {
                        "container_started_at": _ts(150),
                        "container_finished_at": _ts(400),
                    },
                },
                subdir="artifacts/jobs",
            )
            _write_job(
                dirs.logs,
                "job-fallback-only",
                {
                    "job_id": "job-fallback-only",
                    "status": "CANCELLED",
                    "start_time": _ts(0),
                    "end_time": _ts(900),
                    "extra": {
                        "never_started": True
                    },
                },
                subdir="artifacts/tpu_agent_suite_runs/jobs",
            )
            summary = time_accounting.summarize_logs_dir(dirs.logs)
            self.assertEqual(summary["tpu_job_count"], 1)
            self.assertEqual(summary["infra_wait_time_s"], 50.0)

        with self.subTest(
                "empty_primary_root_falls_back"), helpers.harness() as dirs:
            _write_result(dirs.logs, 0, 1000)
            (dirs.logs / "artifacts" / "logs" / "artifacts" / "jobs").mkdir(
                parents=True, exist_ok=True)
            _write_job(
                dirs.logs,
                "job-fallback",
                {
                    "job_id": "job-fallback",
                    "status": "COMPLETED",
                    "start_time": _ts(100),
                    "end_time": _ts(500),
                    "extra": {
                        "container_started_at": _ts(200),
                        "container_finished_at": _ts(500),
                    },
                },
                subdir="artifacts/tpu_agent_suite_runs/jobs",
            )
            summary = time_accounting.summarize_logs_dir(dirs.logs)
            self.assertEqual(summary["source"], "job_json")
            self.assertEqual(summary["infra_wait_time_s"], 100.0)
            self.assertEqual(summary["active_time_s"], 900.0)
            self.assertEqual(
                summary["active_breakdown"]["tpu_execution_time_s"], 300.0)

        with self.subTest("archived_logs_root"), helpers.harness() as dirs:
            _write_result(dirs.logs, 0, 500)
            _write_job(
                dirs.logs,
                "job-archived-logs",
                {
                    "job_id": "job-archived-logs",
                    "status": "COMPLETED",
                    "start_time": _ts(50),
                    "end_time": _ts(250),
                    "extra": {
                        "container_started_at": _ts(100),
                        "container_finished_at": _ts(250),
                    },
                },
                subdir="artifacts/logs/artifacts/jobs",
            )
            summary = time_accounting.summarize_logs_dir(dirs.logs)
            self.assertEqual(summary["source"], "job_json")
            self.assertEqual(summary["infra_wait_time_s"], 50.0)
            self.assertEqual(
                summary["active_breakdown"]["tpu_execution_time_s"], 150.0)

        with self.subTest(
                "symlinked_jobs_root_ignored"), helpers.harness() as dirs:
            _write_result(dirs.logs, 0, 500)
            outside = dirs.workspace / "outside-jobs"
            (outside / "job-sym").mkdir(parents=True, exist_ok=True)
            (outside / "job-sym" / "job.json").write_text(
                json.dumps({
                    "job_id": "job-sym",
                    "status": "PENDING",
                    "start_time": _ts(0),
                    "extra": {},
                }),
                encoding="utf-8",
            )
            (dirs.logs / "artifacts").mkdir(parents=True, exist_ok=True)
            (dirs.logs / "artifacts" / "jobs").symlink_to(outside)
            summary = time_accounting.summarize_logs_dir(dirs.logs)
            self.assertEqual(summary["source"], "unavailable")
            self.assertEqual(summary["tpu_job_count"], 0)

    def test_wall_clock_uses_trajectory_and_job_bounds_without_result(
            self) -> None:
        with helpers.harness() as dirs:
            dirs.write_trajectory(
                {"steps": [{
                    "timestamp": _ts(0)
                }, {
                    "timestamp": _ts(400)
                }]})
            _write_job(
                dirs.logs,
                "job-a",
                {
                    "job_id": "job-a",
                    "status": "COMPLETED",
                    "start_time": _ts(100),
                    "end_time": _ts(800),
                    "extra": {
                        "container_started_at": _ts(200),
                        "container_finished_at": _ts(800),
                    },
                },
            )
            # Go zero timestamp in container_finished_at must be ignored.
            _write_job(
                dirs.logs,
                "job-zero-ts",
                {
                    "job_id": "job-zero-ts",
                    "status": "CANCELLED",
                    "start_time": _ts(250),
                    "end_time": _ts(300),
                    "extra": {
                        "never_started": True,
                        "container_finished_at": "0001-01-01T00:00:00Z",
                    },
                },
            )
            combined_summary = time_accounting.summarize_logs_dir(dirs.logs)
            (dirs.logs / "agent" / "trajectory.json").unlink()
            job_only_summary = time_accounting.summarize_logs_dir(dirs.logs)

        self.assertEqual(combined_summary["total_wall_clock_s"], 800.0)
        self.assertEqual(job_only_summary["total_wall_clock_s"], 700.0)

    def test_pending_job_without_end_time_extends_to_run_end(self) -> None:
        with helpers.harness() as dirs:
            _write_result(dirs.logs, 0, 1000)
            _write_job(
                dirs.logs,
                "job-pending",
                {
                    "job_id": "job-pending",
                    "status": "PENDING",
                    "start_time": _ts(100),
                    "extra": {},
                },
            )
            summary = time_accounting.summarize_logs_dir(dirs.logs)

        self.assertEqual(summary["source"], "job_json")
        self.assertEqual(summary["infra_wait_time_s"], 900.0)
        self.assertTrue(summary["infra_bottlenecked"])

    def test_cancelled_never_started_job_counts_as_infra_wait_and_clamps(
            self) -> None:
        with helpers.harness() as dirs:
            _write_result(dirs.logs, 0, 1000)
            _write_job(
                dirs.logs,
                "job-never-started-cancel",
                {
                    "job_id": "job-never-started-cancel",
                    "status": "CANCELLED",
                    "start_time": _ts(100),
                    "end_time": _ts(1100),
                    "extra": {
                        "never_started": True,
                    },
                },
            )
            summary = time_accounting.summarize_logs_dir(dirs.logs)

        self.assertEqual(summary["source"], "job_json")
        self.assertEqual(summary["infra_wait_time_s"], 900.0)
        self.assertTrue(summary["infra_bottlenecked"])

    def test_criterion_writes_json_and_flags_infra_bottleneck(self) -> None:
        with self.subTest("above_threshold_0.75"), helpers.harness() as dirs:
            _write_result(dirs.logs, 0, 1000)
            _write_job(
                dirs.logs,
                "job-slow",
                {
                    "job_id": "job-slow",
                    "status": "COMPLETED",
                    "start_time": _ts(50),
                    "end_time": _ts(900),
                    "extra": {
                        "container_started_at": _ts(800),
                        "container_finished_at": _ts(900),
                    },
                },
            )
            with contextlib.redirect_stdout(io.StringIO()):
                score = time_accounting.time_accounting(dirs.workspace)
            written = json.loads((dirs.logs / "verifier" /
                                  "time_accounting.json").read_text("utf-8"))
            self.assertEqual(score, 0.0)
            self.assertTrue(written["infra_bottlenecked"])
            self.assertEqual(written["infra_wait_time_s"], 750.0)

        with self.subTest("at_exact_boundary_0.70"), helpers.harness() as dirs:
            _write_result(dirs.logs, 0, 1000)
            _write_job(
                dirs.logs,
                "job-boundary",
                {
                    "job_id": "job-boundary",
                    "status": "COMPLETED",
                    "start_time": _ts(100),
                    "end_time": _ts(900),
                    "extra": {
                        "container_started_at": _ts(800),
                        "container_finished_at": _ts(900),
                    },
                },
            )
            with contextlib.redirect_stdout(io.StringIO()):
                score = time_accounting.time_accounting(dirs.workspace)
            written = json.loads((dirs.logs / "verifier" /
                                  "time_accounting.json").read_text("utf-8"))
            self.assertEqual(score, 1.0)
            self.assertFalse(written["infra_bottlenecked"])
            self.assertEqual(written["infra_wait_ratio"], 0.7)


if __name__ == "__main__":
    unittest.main()
