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
"""Unit and integration tests for compute and wall-clock guardrails."""

from __future__ import annotations

import dataclasses
import io
import json
import os
import pathlib
import shlex
import tempfile
import unittest
from unittest import mock

from framework import compute, guardrails, jsonio, paths, run_state, runtime
from framework.compute import setup as compute_setup
from framework.compute.drivers import ComputeConfigError, jobs
from framework.hooks import actions as hook_actions

Path = pathlib.Path


class TestGuardrails(unittest.TestCase):
    PKG = "tpu-agent-suite"

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root, self.home, self.ws = Path(
            tmp.name), Path(tmp.name) / "home", Path(tmp.name) / "ws"
        ws_cfg = self.ws / ".tpu-agent-suite"
        self.home.mkdir(parents=True)
        ws_cfg.mkdir(parents=True)
        jsonio.write_json(ws_cfg / "ownership.json", {
            "package": self.PKG,
            "scope": "project"
        })
        jsonio.write_json(
            ws_cfg / "environment.json", {
                "revision": 1,
                "default": "local",
                "profiles": {
                    "local": {
                        "backend": "local",
                        "params": {}
                    }
                }
            })
        p = mock.patch.dict(
            os.environ, {
                "HOME": str(self.home),
                "TPU_AGENT_SUITE_HOME": str(self.home / ".tpu-agent-suite")
            },
            clear=False)
        p.start()
        self.addCleanup(p.stop)
        for f in dataclasses.fields(guardrails.GuardrailsConfig):
            os.environ.pop(f"TPU_AGENT_SUITE_{f.name.upper()}", None)

    def _start(self, **env: str) -> str:
        with mock.patch.dict(os.environ, {
                f"TPU_AGENT_SUITE_{k.upper()}": v
                for k, v in env.items()
        }):
            return run_state.start_run(package=self.PKG,
                                       workspace=self.ws)["run_id"]

    def _cfg(self, *assigns: str, ok: bool = True) -> None:
        compute_setup.config_set(assignments=list(assigns),
                                 package=self.PKG,
                                 workspace=self.ws,
                                 user_confirmed=ok)

    def test_config_consent_validation_and_sealing(self) -> None:
        with self.assertRaises(ComputeConfigError):
            self._cfg("guardrails_max_tpu_jobs=2", ok=False)
        for bad in ("guardrails_max_tpu_jobs=-1",
                    "guardrails_max_wall_clock_seconds=0",
                    "guardrails_max_wall_clock_seconds=-5",
                    "guardrails_max_tpu_jobs=abc"):
            with self.assertRaises(ComputeConfigError):
                self._cfg(bad)

        self._cfg("guardrails_max_tpu_jobs=0")
        zero_rid = self._start()
        with self.assertRaises(ComputeConfigError):
            guardrails.enforce_compute_launch(zero_rid,
                                              kind="run",
                                              target="tpu.py")
        # CPU-only launches bypass max_tpu_jobs=0.
        _, cpu_res = guardrails.enforce_compute_launch(zero_rid,
                                                       kind="submit",
                                                       target="client.py",
                                                       cpu_only=True)
        self.assertEqual(cpu_res, "")

        self._cfg("guardrails_max_tpu_jobs=5",
                  "guardrails_max_wall_clock_seconds=120")
        rid = self._start(max_tpu_jobs="2")
        self.assertIn("max_tpu_jobs=2", run_state.format_run_context(rid))
        self.assertEqual(
            paths.get_run_guardrails_file(rid),
            paths.get_campaigns_root() / "runs" / rid / "guardrails.json")

        run_f = paths.get_run_root(rid) / "run.json"
        jsonio.write_json(run_f, {
            **jsonio.load_json(run_f), "guardrails": {
                "max_tpu_jobs": 99
            }
        })
        self.assertEqual(guardrails.load_run_guardrails(rid).max_tpu_jobs, 2)

        sf = paths.get_run_guardrails_file(rid)
        sf.unlink()
        # Fail closed when the sealed guardrails file is missing.
        with self.assertRaises(guardrails.TpuAgentSuiteError):
            guardrails.load_run_guardrails(rid)
        with self.assertRaises(ComputeConfigError):
            guardrails.enforce_compute_launch(rid, kind="run", target="a.py")
        guardrails.seal_run_guardrails(
            rid, guardrails.GuardrailsConfig(max_tpu_jobs=2))

        jsonio.write_json(
            sf, {
                **jsonio.load_json(sf), "sealed_at": "1999-01-01T00:00:00Z"
            })
        with self.assertRaises(ComputeConfigError):
            guardrails.enforce_compute_launch(rid, kind="run", target="a.py")

        # Malformed env override fails closed even without a run_id.
        with mock.patch.dict(os.environ,
                             {"TPU_AGENT_SUITE_MAX_TPU_JOBS": "abc"}), \
             self.assertRaises(ComputeConfigError):
            guardrails.enforce_compute_launch(None, kind="run", target="a.py")

        # Corrupt environment.json fails loudly rather than silently uncapping.
        (self.ws / ".tpu-agent-suite" / "environment.json").write_text(
            "{corrupt", encoding="utf-8")
        with self.assertRaises((json.JSONDecodeError, ValueError)):
            guardrails.resolve_guardrails_config(package=self.PKG,
                                                 workspace=self.ws)

    def test_compute_caps_reservations_wall_clock_and_status_cli(self) -> None:
        code = self.ws / "ok.py"
        code.write_text("print('ok')\n", "utf-8")
        rid = self._start(max_tpu_jobs="2", max_wall_clock_seconds="60")
        ap = runtime.build_runtime_parser()
        base = [
            "compute", "--package", self.PKG, "--workspace",
            str(self.ws), "--run-id", rid
        ]
        pr = ap.parse_args([*base, "run", "--code", str(code)])
        ps = ap.parse_args(
            [*base, "submit", "--recipe",
             str(code), "--name", "b", "--json"])

        fail_drv = mock.MagicMock(
            needed_tools=lambda: (),
            run=mock.MagicMock(side_effect=RuntimeError),
            submit=mock.MagicMock(side_effect=RuntimeError))
        for parsed in (pr, ps):
            with self.assertRaises(RuntimeError):
                compute.handle_compute_cli(parsed,
                                           resolve=lambda **_k: fail_drv)
        self.assertEqual(guardrails.count_run_tpu_jobs(rid), 0)

        in_flight: list[int] = []

        def _sync_gke_run(**_k: object) -> object:
            jobs.JobRecord.create(job_name="s",
                                  job_id="j1",
                                  backend="gke_job",
                                  run_id=rid)
            in_flight.append(guardrails.count_run_tpu_jobs(rid))
            return compute.drivers.base.SynchronousExecutionResult(
                0, "ok\n", "", details={"job_id": "j1"})

        drv = mock.MagicMock(submit=mock.MagicMock(return_value="j2"),
                             run=mock.MagicMock(side_effect=_sync_gke_run))
        drv.get_status.return_value.status = "RUNNING"
        drv.needed_tools.return_value = ()
        self.assertEqual(
            compute.handle_compute_cli(pr, resolve=lambda **_k: drv), 0)
        self.assertEqual(in_flight, [1])

        _, pending_sub = guardrails.enforce_compute_launch(rid,
                                                           kind="submit",
                                                           target="race.py")
        with self.assertRaises(ComputeConfigError):
            guardrails.enforce_compute_launch(rid,
                                              kind="submit",
                                              target="race2.py")
        guardrails.finish_compute_launch(rid, pending_sub, failed=True)

        with mock.patch("sys.stdout", new_callable=io.StringIO):
            self.assertEqual(
                compute.handle_compute_cli(ps, resolve=lambda **_k: drv), 0)
        with self.assertRaises(ComputeConfigError):
            compute.handle_compute_cli(pr, resolve=lambda **_k: drv)

        eff, clamped = guardrails.check_wait_wall_clock(
            rid, requested_timeout=500.0, default_timeout=540.0)
        self.assertTrue(clamped and eff <= 60.0)

        with mock.patch.object(guardrails, "run_elapsed_seconds", return_value=90.0), \
             mock.patch.object(jobs, "reap_jobs", side_effect=[([], {"j2": "boom"}), (["j2"], {})]) as mr:
            self.assertIsNotNone(
                guardrails.expire_wall_clock_after_wait(rid,
                                                        package=self.PKG,
                                                        workspace=self.ws))
            # First reap failed, so next wall-clock check retries reaping.
            with self.assertRaises(ComputeConfigError):
                guardrails.check_wait_wall_clock(rid,
                                                 requested_timeout=10.0,
                                                 default_timeout=60.0)
            self.assertEqual(mr.call_count, 2)
            # Second reap succeeded cleanly; subsequent checks do not re-reap.
            self.assertIsNotNone(
                guardrails.expire_wall_clock_after_wait(rid,
                                                        package=self.PKG,
                                                        workspace=self.ws))
            self.assertEqual(mr.call_count, 2)

        # Orphaned earlier TPU record does not cancel a newer pending launch,
        # and cpu_only records are excluded from count_run_tpu_jobs.
        rid2 = self._start(max_tpu_jobs="2")
        jobs.JobRecord.create(job_name="cpu",
                              job_id="j-cpu",
                              backend="gke_job",
                              run_id=rid2,
                              extra={"cpu_only": True})
        jobs.JobRecord.create(job_name="old",
                              job_id="j-old",
                              backend="gke_job",
                              run_id=rid2,
                              start_time="2020-01-01T00:00:00+00:00")
        _, r_new = guardrails.enforce_compute_launch(rid2,
                                                     kind="submit",
                                                     target="new.py")
        self.assertEqual(guardrails.count_run_tpu_jobs(rid2), 2)
        with self.assertRaises(ComputeConfigError):
            guardrails.enforce_compute_launch(rid2,
                                              kind="submit",
                                              target="over.py")
        guardrails.finish_compute_launch(rid2, r_new, cpu_only=True)
        self.assertEqual(guardrails.count_run_tpu_jobs(rid2), 1)
        # Mixed +00:00 (with microseconds) vs Z (without) still deduplicates.
        jobs.JobRecord.create(job_name="z-vs-plus",
                              job_id="j-tz",
                              backend="gke_job",
                              run_id=rid2,
                              start_time="2026-11-25T22:25:01.500000+00:00")
        self.assertEqual(
            guardrails.count_run_tpu_jobs(
                rid2, {
                    "compute_launches": [{
                        "id": "res-tz",
                        "launched_at": "2026-11-25T22:25:01Z",
                    }]
                }), 2)

        # _action_run checks wall-clock expiry after a non-zero return.
        rid3 = self._start(max_wall_clock_seconds="60")
        pr3 = ap.parse_args([
            "compute", "--package", self.PKG, "--workspace",
            str(self.ws), "--run-id", rid3, "run", "--code",
            str(code)
        ])
        timeout_drv = mock.MagicMock(
            needed_tools=lambda: (),
            config=None,
            run=mock.MagicMock(
                return_value=compute.drivers.base.SynchronousExecutionResult(
                    124, "", "timed out", details={})))
        with mock.patch.object(guardrails,
                               "run_elapsed_seconds",
                               side_effect=[10.0, 10.0, 65.0, 65.0]), \
             mock.patch.object(jobs, "reap_jobs", return_value=([], {})) as mr3:
            with self.assertRaises(ComputeConfigError) as cm:
                compute.handle_compute_cli(pr3,
                                           resolve=lambda **_k: timeout_drv)
            self.assertEqual(cm.exception.error_code,
                             guardrails.BUDGET_EXCEEDED)
            mr3.assert_called_once()

        exempt_cmd = (
            f"{compute.config.runtime_command(self.PKG, 'guardrails', 'status')}"
            f" --run-id {rid} --json")
        alt_cmd = f"python3 {compute.config.RUNTIME} guardrails status --package {self.PKG}"
        for cmd in (exempt_cmd, alt_cmd):
            self.assertTrue(hook_actions._is_setup_command(self.PKG, cmd))
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            self.assertEqual(runtime.main(shlex.split(exempt_cmd)[2:]), 0)
        report = json.loads(buf.getvalue())
        self.assertEqual(report["usage"]["tpu_jobs_launched"], 2)
        self.assertEqual(report["halted"]["metric"], "wall_clock_seconds")

        # dispatch_guardrails_command prefers lease.session_run() over workspace active run.
        buf2 = io.StringIO()
        with mock.patch.object(compute.lease, "session_run", return_value=(rid2, self.ws)), \
             mock.patch("sys.stdout", buf2):
            self.assertEqual(
                runtime.main([
                    "guardrails", "status", "--workspace",
                    str(self.ws), "--json"
                ]), 0)
        self.assertEqual(json.loads(buf2.getvalue())["run_id"], rid2)


if __name__ == "__main__":
    unittest.main()
