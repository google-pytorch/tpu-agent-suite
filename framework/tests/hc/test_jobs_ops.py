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
"""Unit and integration tests for `framework.hc.jobs_ops` and `sweep_runner`."""

from __future__ import annotations

import concurrent.futures
import json
import os
import pathlib
import stat
import subprocess
import threading
import time
import unittest
from unittest import mock

from framework import jsonio, run_state, utils
from framework.compute.drivers import jobs as compute_jobs
from framework.hc import (campaign_ops, constants, db, git_ops, jobs_ops,
                          paths, sweep_runner, telemetry)
from framework.tests.hc import _helpers

Path = pathlib.Path
PACKAGE_TAG = "tpu-agent-suite@0.7.0"


def install_local_hc_test_package(home: Path) -> Path:
    """Install a minimal local package stub exercising `target_runner.py` and sweeps."""
    pkg_root = home / "packages" / PACKAGE_TAG
    repo_root = Path(__file__).resolve().parents[3]
    real_common = repo_root / "package" / "scripts" / "common"

    for rel in (
            "scripts/common/serve_vllm.sh",
            "scripts/common/serve_sglang.sh",
            "scripts/common/vllm_patches/apply_vllm_patch.sh",
    ):
        p = pkg_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")

    (pkg_root / "scripts/common/serving_benchmark.py").write_text(
        "# companion stub\n", encoding="utf-8")
    (pkg_root / "scripts/common/serving_sweep.py").write_text(
        "import json, os, pathlib, sys, time\n"
        f"sys.path[:0] = [{str(repo_root)!r}, {str(real_common)!r}]\n"
        "import serving_sweep as real_sweep\n"
        "from framework import jsonio\n"
        "from framework.compute.drivers import jobs as compute_jobs\n"
        "args = real_sweep.parse_args(sys.argv[1:])\n"
        "if args.command == 'cleanup':\n"
        "    raise SystemExit(0)\n"
        "inputs = {s.partition(':')[2] or pathlib.Path(s).name: pathlib.Path(s.partition(':')[0]) for s in args.server_input}\n"
        "fenv = (json.loads(inputs['__flags.json'].read_text()).get('env') or {}) if '__flags.json' in inputs else {}\n"
        "out = pathlib.Path(args.out_dir)\n"
        "srv = compute_jobs.JobRecord.create(job_name=f'{args.name}-s0', run_id=args.run_id, backend='local', status='COMPLETED')\n"
        "(srv.directory / 'output.log').write_text(f'vLLM server ready on {args.port}\\n', encoding='utf-8')\n"
        "srv.save()\n"
        "status_doc = {'servers': [{'label': 's1', 'job_id': srv.job_id, 'profile': 'tpu-v6e-8'}]}\n"
        "jsonio.write_json(out / 'sweep_status.json', status_doc)\n"
        "if args.mirror_dir:\n"
        "    jsonio.write_json(pathlib.Path(args.mirror_dir) / 'sweep_status.json', status_doc)\n"
        "time.sleep(float(fenv.get('HC_TEST_SLEEP_S', os.environ.get('HC_TEST_SLEEP_S', '0'))))\n"
        "if os.environ.get('HC_TEST_FAIL_SWEEP') == '1':\n"
        "    raise SystemExit(1)\n"
        "tok_s = float(fenv.get('HC_TEST_TOK_S', os.environ.get('HC_TEST_TOK_S', '1150.0' if 'candidate.patch' in inputs else '1000.0')))\n"
        "reps = int(fenv.get('HC_TEST_REPS', os.environ.get('HC_TEST_REPS', args.client_args[args.client_args.index('--replicates') + 1])))\n"
        "env_extra = {'engine_version': os.environ['HC_TEST_ENG_VER']} if 'HC_TEST_ENG_VER' in os.environ else {}\n"
        "summary = {'status': 'ok', 'environment': env_extra, 'servers': status_doc['servers'], 'cells': [{'cell_index': 0, 'prefill': 1024, 'decode': 1024, 'concurrency': 16, 'status': 'ok', 'replicates': [{'output_tokens_per_s': tok_s}] * reps}]}\n"
        "jsonio.write_json(out / 'serving_bench' / 'summary.json', summary)\n"
        "if args.mirror_dir:\n"
        "    jsonio.write_json(pathlib.Path(args.mirror_dir) / 'sweep_result.json', {'status': 'ok'})\n",
        encoding="utf-8",
    )

    eval_sh = pkg_root / "scripts/accuracy-check/eval_recipe.sh"
    eval_sh.parent.mkdir(parents=True, exist_ok=True)
    eval_sh.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'if [ "${HC_TEST_SLEEP_S:-0}" != "0" ]; then sleep "${HC_TEST_SLEEP_S}"; fi\n'
        "mkdir -p eval_out/sub\n"
        'printf \'{"results":{"mmlu_pro":{"exact_match,custom-extract":%s}}}\\n\' "${HC_TEST_ACC:-0.85}" > eval_out/sub/results_0.json\n',
        encoding="utf-8",
    )

    fwd_py = pkg_root / "scripts/workload-microbenchmark/core/forward_run.py"
    fwd_py.parent.mkdir(parents=True, exist_ok=True)
    fwd_py.write_text(
        "import argparse, json, os, pathlib\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--repeats', type=int, default=1)\n"
        "ap.add_argument('--out', required=True)\n"
        "a, _ = ap.parse_known_args()\n"
        "tok_s = float(os.environ.get('HC_TEST_TOK_S', '1150.0' if pathlib.Path('candidate.patch').is_file() else '1000.0'))\n"
        "reps = int(os.environ.get('HC_TEST_REPS', str(a.repeats)))\n"
        "pt = [{'point': {'input': 1024, 'output': 1024, 'concurrency': 16}, 'twin_model': {'output_tok_per_s': tok_s}}]\n"
        "out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'result.json').write_text(json.dumps({'repeats': [pt] * reps, 'points': pt}), encoding='utf-8')\n",
        encoding="utf-8",
    )

    jsonio.write_json(
        pkg_root / "tpu-agent-suite-build.json",
        {
            "name": "tpu-agent-suite",
            "version": "0.7.0",
            "hillclimber": {
                "e2e_sweep_script":
                "scripts/common/serving_sweep.py",
                "e2e_sweep_companions":
                ["scripts/common/serving_benchmark.py"],
                "serving_scripts": {
                    "vllm": "scripts/common/serve_vllm.sh",
                    "sglang": "scripts/common/serve_sglang.sh",
                },
                "vllm_patch_applier":
                "scripts/common/vllm_patches/apply_vllm_patch.sh",
                "accuracy_scripts": {
                    "vllm": "scripts/accuracy-check/eval_recipe.sh",
                },
                "microbenchmark_runner":
                "scripts/workload-microbenchmark/core/forward_run.py",
            },
        },
    )
    return pkg_root


class LocalHcJobsTestCase(_helpers.HcCliTestCase):
    """Base test case wired to a local compute backend and installed test package."""

    def setUp(self) -> None:
        super().setUp()
        self.pkg_root = install_local_hc_test_package(self.home)
        jsonio.write_json(
            self.home / "environment.json",
            {
                "default": "tpu-v6e-8",
                "profiles": {
                    "tpu-v6e-8": {
                        "backend": "local",
                        "params": {}
                    }
                },
            },
        )
        self.run_id = str(
            run_state.start_run(
                package=PACKAGE_TAG,
                workspace=self.workspace,
                compute_profile="tpu-v6e-8",
            )["run_id"])

    def _wait_all_settled(self, timeout_s: float = 12.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with db.open_db() as conn:
                cid = paths.get_active_campaign_id(self.run_id)
                assert cid is not None
                telem = telemetry.TelemetryBuffer(run_id=self.run_id,
                                                  campaign_id=cid)
                jobs_ops.settle_campaign_jobs(
                    conn,
                    campaign_id=cid,
                    workspace=self.workspace,
                    run_id=self.run_id,
                    package=PACKAGE_TAG,
                    telem=telem,
                )
                telem.flush()
                if not db.exec_query(conn,
                                     "list_dispatched_jobs",
                                     campaign_id=cid,
                                     status="Dispatched").fetchall():
                    return
            time.sleep(0.1)
        self.fail("jobs did not settle before timeout")

    def _open_anchored_round_with_c2(self,
                                     *,
                                     micro: bool = False
                                     ) -> tuple[dict[str, str], str]:
        extra = (["--microbenchmark-protocol",
                  str(self.micro_json)] if micro else [])
        self.assertEqual(
            self._run_hc("campaign", "open", str(self.camp_json),
                         str(self.proto_json), "--code-dir",
                         str(self.code_dir), *extra)[0],
            0,
        )
        _, out_e2e = self._run_hc("e2e-benchmark", "submit", "--candidate",
                                  "1")
        _, out_acc = self._run_hc("accuracy", "submit", "--candidate", "1")
        self._wait_all_settled()
        self.assertEqual(self._run_hc("campaign", "set-baseline", "1")[0], 0)
        self.assertEqual(self._run_hc("round", "open")[0], 0)
        wid, wt_dir = self._prepare_wt("1")
        (wt_dir / "model.py").write_text("TILE_M = 256\n", encoding="utf-8")
        self.assertEqual(
            self._run_hc("candidate", "propose", "--worktree", wid,
                         "--innovation", "tile", "--short-innovation",
                         "tile")[0],
            0,
        )
        return json.loads(out_e2e), json.loads(out_acc)["job_id"]


class TestJobsOps(LocalHcJobsTestCase):
    """Focused tests for submission, pooling, `job logs`, and settlement edge cases."""

    def test_job_logs_topology_and_microbenchmark_ab(self) -> None:
        self.assertEqual(
            jobs_ops._single_job_topology([{
                "topology": "2x4"
            }, {
                "topology": "2x4"
            }], "micro"),
            "2x4",
        )
        with self.assertRaises(constants.ValidationError):
            jobs_ops._single_job_topology([{
                "topology": "2x2"
            }, {
                "topology": "2x4"
            }], "micro")

        b_sweep, b_acc_jid = self._open_anchored_round_with_c2(micro=True)
        self.assertIsNone(os.environ.get(compute_jobs.JOBS_DIR_ENV))
        acc_rec = compute_jobs.JobRecord.load(b_acc_jid)
        assert acc_rec is not None
        self.assertRegex(acc_rec.job_name, r"^hc-acc-c1-[0-9a-f]{6}$")
        sweep_spec = jsonio.load_json(
            paths.get_campaign_sweeps_dir(1) / b_sweep["job_id"] /
            sweep_runner.WRAPPER_SPEC_FILE)
        self.assertRegex(sweep_spec["job_name"], r"^hc-e2e-c1-[0-9a-f]{6}$")
        self.assertEqual(
            len({jobs_ops._unique_job_name("hc-micro", 1)
                 for _ in range(4)}), 4)
        self.assertEqual(self._run_hc("job", "logs", b_acc_jid)[0], 0)
        self.assertEqual(self._run_hc("job", "logs", b_sweep["job_id"])[0], 0)
        child_id = jsonio.load_json(
            Path(b_sweep["mirror_dir"]) /
            "sweep_status.json")["servers"][0]["job_id"]
        rc_log, out_log = self._run_hc("job", "logs", child_id)
        self.assertEqual(rc_log, 0)
        self.assertIn("vLLM server ready", json.loads(out_log)["logs"])
        self.assertNotEqual(
            self._run_hc("job", "logs", "job-20261118000000-000000")[0], 0)

        self.assertEqual(
            self._run_hc("microbenchmark", "submit", "--candidate", "1",
                         "--trial", "tm")[0], 0)
        self.assertEqual(
            self._run_hc("microbenchmark", "submit", "--candidate", "2",
                         "--trial", "tm", "--baseline-candidate", "1")[0], 0)
        # Strict group baseline matching: one CLI mismatch + `_record_dispatched_job`
        # cancel check, plus direct matrix checks on `_verify_microbenchmark_group_baseline`.
        self.assertNotEqual(
            self._run_hc("microbenchmark", "submit", "--candidate", "2",
                         "--trial", "tm")[0], 0)
        self.assertIn("already binds baseline", self._last_stderr)
        cancelled: list[str] = []
        with db.open_db() as conn, mock.patch.object(
                jobs_ops,
                "_best_effort_cancel_unrecorded_job",
                side_effect=lambda **kw: cancelled.append(kw["job_id"])):
            with self.assertRaisesRegex(constants.InvalidStateError,
                                        "already binds baseline"):
                jobs_ops._record_dispatched_job(
                    conn,
                    telem=telemetry.TelemetryBuffer(run_id=self.run_id,
                                                    campaign_id=1,
                                                    round_id=1),
                    run_id=self.run_id,
                    workspace=self.workspace,
                    profile="tpu-v6e-8",
                    campaign_id=1,
                    round_id=1,
                    job_id="job-20261118000099-eeeeee",
                    kind="Microbenchmark",
                    candidate_id=2,
                    protocol_id=2,
                    trial="tm",
                    patch_sha="p",
                    baseline_candidate_id=None,
                    baseline_measurement_id=None,
                )
        self.assertEqual(cancelled, ["job-20261118000099-eeeeee"])
        self.assertEqual(
            self._run_hc("microbenchmark", "submit", "--candidate", "2",
                         "--trial", "tm", "--baseline-candidate", "1")[0], 0)
        self._wait_all_settled()
        with db.open_db() as conn:
            dec = conn.execute(
                "SELECT is_e2e, verdict FROM Decisions").fetchone()
            self.assertEqual((int(dec["is_e2e"]), dec["verdict"]), (0, "Win"))
            c1_mid = int(
                conn.execute(
                    "SELECT id FROM Measurements WHERE subject = 1 AND protocol = 2"
                ).fetchone()["id"])
            with db.transaction(conn):
                db.exec_query(conn,
                              "insert_job",
                              job_id="job-20261118000098-ffffff",
                              round=1,
                              candidate=2,
                              protocol=2,
                              trial="tm_m",
                              kind="Microbenchmark",
                              baseline_candidate=None,
                              baseline_measurement=c1_mid,
                              accuracy_value=None,
                              passed_accuracy=None,
                              status="Dispatched")
            # Exact matches pass; omitted or differing bindings fail.
            for tr, cid, b_cid, b_mid in (("tm", 1, None, None),
                                          ("tm", 2, 1, None), ("tm_m", 2, None,
                                                               c1_mid)):
                jobs_ops._verify_microbenchmark_group_baseline(
                    conn,
                    trial=tr,
                    candidate_id=cid,
                    protocol_id=2,
                    baseline_candidate_id=b_cid,
                    baseline_measurement_id=b_mid,
                )
            for tr, cid, b_cid, b_mid in (("tm", 1, 2, None), ("tm", 2, None,
                                                               None),
                                          ("tm", 2, 2, None), ("tm", 2, None,
                                                               c1_mid),
                                          ("tm_m", 2, None, None), ("tm_m", 2,
                                                                    1, None),
                                          ("tm_m", 2, None, c1_mid + 1)):
                with self.assertRaisesRegex(constants.InvalidStateError,
                                            "already binds baseline"):
                    jobs_ops._verify_microbenchmark_group_baseline(
                        conn,
                        trial=tr,
                        candidate_id=cid,
                        protocol_id=2,
                        baseline_candidate_id=b_cid,
                        baseline_measurement_id=b_mid,
                    )

    def test_e2e_replicate_pooling_env_mismatch_and_accuracy_gate(
            self) -> None:
        self._open_anchored_round_with_c2()
        # Accuracy may be submitted before (or in parallel with) E2E benchmarking.
        rc_acc2, out_acc2 = self._run_hc("accuracy", "submit", "--candidate",
                                         "2")
        self.assertEqual(rc_acc2, 0)

        with mock.patch.dict(os.environ, {"HC_TEST_REPS": "1"}):
            self.assertEqual(
                self._run_hc("e2e-benchmark", "submit", "--candidate", "2",
                             "--trial", "t_c2")[0], 0)
        self._wait_all_settled()
        with db.open_db() as conn:
            acc = conn.execute(
                "SELECT passed_accuracy FROM Jobs WHERE job_id = ?",
                (json.loads(out_acc2)["job_id"], )).fetchone()
            self.assertEqual(acc["passed_accuracy"], 1)

        self.assertNotEqual(
            self._run_hc("e2e-benchmark", "submit", "--candidate", "2",
                         "--trial", "t_shop")[0], 0)

        # Inconsistent environment in pooled job settles cleanly as Failed without corrupting DB.
        with mock.patch.dict(os.environ, {
                "HC_TEST_REPS": "1",
                "HC_TEST_ENG_VER": "0.9.9"
        }):
            _, bad_out = self._run_hc("e2e-benchmark", "submit", "--candidate",
                                      "2", "--trial", "t_c2")
        self._wait_all_settled()
        with db.open_db() as conn:
            bad_st = conn.execute(
                "SELECT status FROM Jobs WHERE job_id = ?",
                (json.loads(bad_out)["job_id"], )).fetchone()
            self.assertEqual(bad_st["status"], "Failed")

        with mock.patch.dict(os.environ, {"HC_TEST_REPS": "1"}):
            self.assertEqual(
                self._run_hc("e2e-benchmark", "submit", "--candidate", "2",
                             "--trial", "t_c2")[0], 0)
        self._wait_all_settled()

        # Round close succeeds once both the earlier accuracy pass and E2E Win settled.
        rc_close, out_close = self._run_hc("round", "close", "2")
        self.assertEqual(rc_close, 0)
        self.assertEqual(json.loads(out_close)["outcome"], "Progressed")

    def test_accuracy_submit_guards_and_preconditions(self) -> None:
        self._open_anchored_round_with_c2()
        for idx, extra in ((3, ()), (4, ("--supersedes", "3")), (5, ()), (6,
                                                                          ())):
            wid, wt = self._prepare_wt("1")
            (wt / "model.py").write_text(f"X = {idx}\n", encoding="utf-8")
            self.assertEqual(
                self._run_hc("candidate", "propose", "--worktree", wid, *extra,
                             "--innovation", f"c{idx}", "--short-innovation",
                             f"c{idx}")[0],
                0,
            )
        self.assertEqual(
            self._run_hc("candidate", "abandon", "4", "dropped")[0], 0)

        # Duplicate concurrent Dispatched accuracy job on the same candidate is refused.
        with mock.patch.dict(os.environ, {"HC_TEST_SLEEP_S": "30"}):
            rc_first, out_first = self._run_hc("accuracy", "submit",
                                               "--candidate", "2")
            self.assertEqual(rc_first, 0)
            first_id = json.loads(out_first)["job_id"]
            rc_dup, _ = self._run_hc("accuracy", "submit", "--candidate", "2")
            self.assertNotEqual(rc_dup, 0)
            self.assertIn(first_id, self._last_stderr)

        # TOCTOU guard inside _record_dispatched_job cancels unrecorded job on conflict.
        cancelled: list[str] = []
        with db.open_db() as conn, mock.patch.object(
                jobs_ops,
                "_cancel_live_job",
                side_effect=lambda **kw: cancelled.append(kw["job_id"]) or
                "Cancelled",
        ):
            telem = telemetry.TelemetryBuffer(run_id=self.run_id,
                                              campaign_id=1)
            for cid, jid in ((2, "job-20261118000021-aaaaaa"),
                             (4, "job-20261118000022-bbbbbb")):
                with self.assertRaises(constants.InvalidStateError):
                    jobs_ops._record_dispatched_job(
                        conn,
                        telem=telem,
                        run_id=self.run_id,
                        workspace=self.workspace,
                        profile="local_hc",
                        package=PACKAGE_TAG,
                        campaign_id=1,
                        round_id=1,
                        job_id=jid,
                        kind="Accuracy",
                        candidate_id=cid,
                        protocol_id=1,
                        trial=None,
                        patch_sha="sha",
                    )
        self.assertEqual(
            cancelled,
            ["job-20261118000021-aaaaaa", "job-20261118000022-bbbbbb"],
        )

        # Infra Failed allows retry; settled Accuracy_Passed and Accuracy_Failed
        # both refuse re-submission (no accuracy-shopping).
        with db.open_db() as conn, db.transaction(conn):
            conn.execute(
                "INSERT INTO Jobs (job_id, round, candidate, protocol, kind, status) "
                "VALUES ('j_c5_infra_fail', 1, 5, 1, 'Accuracy', 'Failed')")
        self.assertEqual(
            self._run_hc("accuracy", "submit", "--candidate", "5")[0], 0)
        self.assertEqual(self._run_hc("round", "close")[0], 0)
        self.assertEqual(self._run_hc("round", "open")[0], 0)
        # Re-submitting c2 after its prior job was cancelled succeeds and fails gate.
        with mock.patch.dict(os.environ, {"HC_TEST_ACC": "0.10"}):
            self.assertEqual(
                self._run_hc("accuracy", "submit", "--candidate", "2")[0], 0)
        self._wait_all_settled()
        # Seed a round-2 passing accuracy row for c5 to test Accuracy_Passed refusal.
        with db.open_db() as conn, db.transaction(conn):
            conn.execute(
                "INSERT OR REPLACE INTO Jobs "
                "(job_id, round, candidate, protocol, kind, accuracy_value, passed_accuracy, status) "
                "VALUES ('j_c5_pass', 2, 5, 1, 'Accuracy', 0.85, 1, 'Succeeded')"
            )

        # Refusal matrix across Superseded, Abandoned, Accuracy_Failed, Accuracy_Passed,
        # no-Open-round, Blocked, and Closed (using untouched c6 for lifecycle states).
        refusals = (
            ("superseded", lambda: None, "3", "Superseded"),
            ("abandoned", lambda: None, "4", "Abandoned"),
            ("accuracy_failed", lambda: None, "2", "Accuracy_Failed"),
            ("accuracy_passed", lambda: None, "5", "Accuracy_Passed"),
            ("no_open_round",
             lambda: self.assertEqual(self._run_hc("round", "close")[0], 0),
             "6", "no open round"),
            ("blocked", lambda: (
                self.assertEqual(self._run_hc("round", "open")[0], 0),
                self.assertEqual(
                    self._run_hc("campaign", "block", "hold")[0], 0),
            ), "6", "Blocked"),
            ("closed", lambda: (
                self.assertEqual(self._run_hc("campaign", "unblock")[0], 0),
                self.assertEqual(self._run_hc("campaign", "close")[0], 0),
            ), "6", "Closed"),
        )
        for label, prep, cid, err_sub in refusals:
            with self.subTest(refusal=label):
                prep()
                rc, _ = self._run_hc("accuracy", "submit", "--candidate", cid)
                self.assertNotEqual(rc, 0)
                self.assertIn(err_sub, self._last_stderr)

    def test_cancel_preserves_finished_jobs_and_sweeps(self) -> None:
        self._open_anchored_round_with_c2()
        with mock.patch.dict(os.environ, {"HC_TEST_ACC": "0.10"}):
            rc_acc, out_acc = self._run_hc("accuracy", "submit", "--candidate",
                                           "2")
        self.assertEqual(rc_acc, 0)
        acc_id = json.loads(out_acc)["job_id"]

        # Wait for local process to reach COMPLETED without settling DB, then
        # verify cancel_live_jobs settles it instead of marking Cancelled.
        deadline = time.monotonic() + 10.0
        reached = False
        while time.monotonic() < deadline:
            rec = compute_jobs.JobRecord.load(acc_id)
            if rec is not None and rec.status == "COMPLETED":
                reached = True
                break
            jobs_ops.run_runtime_compute(
                workspace=self.workspace,
                run_id=self.run_id,
                profile="tpu-v6e-8",
                package=PACKAGE_TAG,
                subargs=["job", "status", "--job-id", acc_id, "--json"],
            )
            time.sleep(0.05)
        if not reached:
            self.fail(f"accuracy job {acc_id} did not reach COMPLETED in 10s")

        with db.open_db() as conn:
            c_ids = jobs_ops.cancel_live_jobs(
                conn,
                1,
                self.workspace,
                self.run_id,
                telemetry.TelemetryBuffer(run_id=self.run_id, campaign_id=1),
                package=PACKAGE_TAG,
            )
            self.assertNotIn(acc_id, c_ids)
            acc_row = conn.execute(
                "SELECT status, passed_accuracy FROM Jobs WHERE job_id = ?",
                (acc_id, ),
            ).fetchone()
            self.assertEqual((acc_row["status"], acc_row["passed_accuracy"]),
                             ("Succeeded", 0))

        # Direct sweep_runner.cancel_sweep_wrapper check on finished `wrapper_done.json`.
        sdir = self.base / "done_sweep"
        sdir.mkdir()
        jsonio.write_json(sdir / sweep_runner.WRAPPER_META_FILE, {
            "pid": 999999999,
            "sweep_job_id": "sweep-done-1",
        })
        jsonio.write_json(
            sdir / sweep_runner.WRAPPER_SPEC_FILE, {
                "campaign_id": 1,
                "run_id": self.run_id,
                "workspace": str(self.workspace),
                "bench_dir": str(sdir / "bench"),
            })
        jsonio.write_json(sdir / sweep_runner.WRAPPER_DONE_FILE,
                          {"exit_code": 0})
        with mock.patch.object(sweep_runner,
                               "is_wrapper_alive",
                               return_value=False):
            self.assertEqual(
                sweep_runner.cancel_sweep_wrapper(sdir, preserve_done=True),
                sweep_runner.SWEEP_ALREADY_DONE,
            )
            self.assertEqual(sweep_runner.cancel_sweep_wrapper(sdir),
                             "Cancelled")

        # Exercise cancel_live_jobs directly on a Dispatched E2E sweep whose
        # wrapper_done.json has already landed (without prior settle_campaign_jobs).
        rc_sw, out_sw = self._run_hc("e2e-benchmark", "submit", "--candidate",
                                     "2", "--trial", "e2e-cancel-settle")
        self.assertEqual(rc_sw, 0, msg=self._last_stderr)
        sweep_id = json.loads(out_sw)["job_id"]
        done_marker = (paths.get_campaign_sweeps_dir(1) / sweep_id /
                       sweep_runner.WRAPPER_DONE_FILE)
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and not done_marker.is_file():
            time.sleep(0.05)
        if not done_marker.is_file():
            self.fail(
                f"sweep {sweep_id} did not write wrapper_done.json in 15s")
        with db.open_db() as conn:
            c_sw_ids = jobs_ops.cancel_live_jobs(
                conn,
                1,
                self.workspace,
                self.run_id,
                telemetry.TelemetryBuffer(run_id=self.run_id, campaign_id=1),
                package=PACKAGE_TAG,
            )
            self.assertNotIn(sweep_id, c_sw_ids)
            sw_row = conn.execute(
                "SELECT status, measurement FROM Jobs WHERE job_id = ?",
                (sweep_id, ),
            ).fetchone()
            self.assertEqual(sw_row["status"], "Succeeded")
            self.assertIsNotNone(sw_row["measurement"])

    def test_close_campaign_settles_finished_e2e_job_before_closing(
            self) -> None:
        self._open_anchored_round_with_c2()
        rc_sub, out_sub = self._run_hc("e2e-benchmark", "submit",
                                       "--candidate", "2", "--trial",
                                       "e2e-close-settle")
        self.assertEqual(rc_sub, 0, msg=self._last_stderr)
        sweep_id = json.loads(out_sub)["job_id"]
        done_marker = (paths.get_campaign_sweeps_dir(1) / sweep_id /
                       sweep_runner.WRAPPER_DONE_FILE)
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and not done_marker.is_file():
            time.sleep(0.05)
        if not done_marker.is_file():
            self.fail(
                f"sweep {sweep_id} did not write wrapper_done.json in 15s")

        # Close directly without polling/settling first: close_campaign must
        # settle the finished sweep and record its Measurement + Win Decision.
        rc_close, out_close = self._run_hc("campaign", "close")
        self.assertEqual(rc_close, 0, msg=self._last_stderr)
        close_doc = json.loads(out_close)
        self.assertEqual(close_doc["state"], "Closed")
        self.assertNotIn(sweep_id, close_doc["cancelled_jobs"])
        with db.open_db() as conn:
            jrow = conn.execute(
                "SELECT status, measurement FROM Jobs WHERE job_id = ?",
                (sweep_id, ),
            ).fetchone()
            self.assertEqual(jrow["status"], "Succeeded")
            self.assertIsNotNone(jrow["measurement"])
            drow = conn.execute(
                "SELECT verdict FROM Decisions WHERE subject_measurement = ?",
                (int(jrow["measurement"]), ),
            ).fetchone()
            self.assertIsNotNone(drow)
            self.assertEqual(drow["verdict"], "Win")

    def test_close_cancellation_tamper_and_symlink_settlement(self) -> None:
        self.assertEqual(
            self._run_hc("campaign", "open", str(self.camp_json),
                         str(self.proto_json), "--code-dir",
                         str(self.code_dir))[0],
            0,
        )
        target_runner_copy = (paths.get_campaign_scripts_dir(1) /
                              "target_runner.py")
        orig_runner = target_runner_copy.read_text(encoding="utf-8")
        target_runner_copy.write_text("# tampered\n", encoding="utf-8")
        self.assertNotEqual(
            self._run_hc("accuracy", "submit", "--candidate", "1")[0], 0)
        target_runner_copy.write_text(orig_runner, encoding="utf-8")

        with mock.patch.dict(os.environ, {"HC_TEST_SLEEP_S": "30"}):
            _, out_slow = self._run_hc("e2e-benchmark", "submit",
                                       "--candidate", "1")
        slow_id = json.loads(out_slow)["job_id"]
        _, out_close = self._run_hc("campaign", "close")
        self.assertIn(slow_id, json.loads(out_close)["cancelled_jobs"])

        sym_id, retry_id = "job-20261118000000-5911ec", "job-20261118000000-2e721e"
        with mock.patch.dict(
                os.environ,
            {compute_jobs.JOBS_DIR_ENV: str(paths.get_sealed_jobs_root())}):
            for jid in (sym_id, retry_id):
                compute_jobs.JobRecord.create(job_name="b",
                                              job_id=jid,
                                              run_id=self.run_id,
                                              backend="local",
                                              status="COMPLETED")
        with db.open_db() as conn:
            with db.transaction(conn):
                for jid in (sym_id, retry_id):
                    db.exec_query(conn,
                                  "insert_job",
                                  job_id=jid,
                                  round=None,
                                  candidate=1,
                                  protocol=1,
                                  trial=jid,
                                  kind="E2E_Benchmark",
                                  baseline_candidate=None,
                                  baseline_measurement=None,
                                  accuracy_value=None,
                                  passed_accuracy=None,
                                  status="Dispatched")

            def fake_compute(*, subargs, **_kw):
                if subargs[1] == "status":
                    return subprocess.CompletedProcess(
                        ["rt"], 0, '{"status":"COMPLETED"}\n', "")
                err = (
                    f"refusing to seal {sym_id}: its directory holds symlinks (/tmp/l)"
                    if subargs[3] == sym_id else "transient timeout")
                return subprocess.CompletedProcess(["rt"], 1, "", err)

            with mock.patch.object(jobs_ops,
                                   "run_runtime_compute",
                                   side_effect=fake_compute):
                settled = jobs_ops.settle_campaign_jobs(
                    conn,
                    campaign_id=1,
                    workspace=self.workspace,
                    run_id=self.run_id,
                    package=PACKAGE_TAG,
                    telem=telemetry.TelemetryBuffer(run_id=self.run_id,
                                                    campaign_id=1),
                )
                self.assertEqual(settled, [sym_id])
            statuses = dict(
                conn.execute(
                    "SELECT job_id, status FROM Jobs WHERE job_id IN (?, ?)",
                    (sym_id, retry_id),
                ).fetchall())
            self.assertEqual(statuses, {
                sym_id: "Failed",
                retry_id: "Dispatched"
            })

        (paths.get_campaign_scripts_dir(1) / "target_runner.py").write_text(
            "# tampered\n", encoding="utf-8")
        with self.assertRaises(constants.ValidationError):
            jobs_ops._resolve_protected_script(1, "target_runner.py")

        (self.pkg_root / "scripts/common/serving_sweep.py").write_text(
            "# tampered\n", encoding="utf-8")
        with self.assertRaises(constants.ValidationError):
            sweep_runner.verify_host_sweep_script(1)

    def test_cas_settlement_and_atomic_replicate_pooling(self) -> None:
        self.assertEqual(
            self._run_hc("campaign", "open", str(self.camp_json),
                         str(self.proto_json), "--code-dir",
                         str(self.code_dir))[0], 0)
        j1, j2 = "job-20261118000001-aaaaaa", "job-20261118000002-bbbbbb"
        j_acc = "job-20261118000003-cccccc"

        def _write_summary(jid: str, tok_s: float) -> None:
            sealed = paths.get_sealed_job_artifacts_dir(jid)
            jsonio.write_json(
                sealed / "summary.json",
                {
                    "status":
                    "ok",
                    "environment": {},
                    "cells": [{
                        "cell_index": 0,
                        "prefill": 1024,
                        "decode": 1024,
                        "concurrency": 16,
                        "status": "ok",
                        "replicates": [{
                            "output_tokens_per_s": tok_s
                        }],
                    }],
                },
            )

        _write_summary(j1, 1000.0)
        _write_summary(j2, 1200.0)
        with db.open_db() as conn:
            with db.transaction(conn):
                for jid, kind, tr in (
                    (j1, "E2E_Benchmark", "t_pool"),
                    (j2, "E2E_Benchmark", "t_pool"),
                    (j_acc, "Accuracy", None),
                ):
                    db.exec_query(conn,
                                  "insert_job",
                                  job_id=jid,
                                  round=None,
                                  candidate=1,
                                  protocol=1,
                                  trial=tr,
                                  kind=kind,
                                  baseline_candidate=None,
                                  baseline_measurement=None,
                                  accuracy_value=None,
                                  passed_accuracy=None,
                                  status="Dispatched")
            p_row, p_cells = campaign_ops.load_protocol_and_cells(conn, 1)

            def _finish(c, jid: str, buf: telemetry.TelemetryBuffer,
                        out: list[str]) -> None:
                jobs_ops._finish_benchmark_settlement(
                    c,
                    campaign_id=1,
                    round_id=None,
                    job_id=jid,
                    kind="E2E_Benchmark",
                    candidate_id=1,
                    protocol_row=p_row,
                    protocol_cells=p_cells,
                    trial="t_pool",
                    allow_summary=True,
                    elapsed_s=1.0,
                    telem=buf,
                    settled_job_ids=out,
                    affected_trials=[],
                )

            # Simulate j1 settling after j2's unlocked parse observed prior_ids=[].
            real_parse = jobs_ops._parse_and_pool_jobs
            settled_j1 = False

            def settle_j1_mid_parse(**kw):
                nonlocal settled_j1
                res = real_parse(**kw)
                if not settled_j1 and tuple(kw["job_ids"]) == (j2, ):
                    settled_j1 = True
                    with db.open_db() as c2:
                        _finish(
                            c2,
                            j1,
                            telemetry.TelemetryBuffer(run_id=self.run_id,
                                                      campaign_id=1),
                            [],
                        )
                return res

            telem = telemetry.TelemetryBuffer(run_id=self.run_id,
                                              campaign_id=1)
            settled_ids: list[str] = []
            with mock.patch.object(jobs_ops,
                                   "_parse_and_pool_jobs",
                                   side_effect=settle_j1_mid_parse):
                _finish(conn, j2, telem, settled_ids)
            self.assertEqual(settled_ids, [j2])
            telem.flush()
            ev_names = [
                e["event_name"]
                for e in jsonio.read_jsonl(paths.get_campaign_events_log(1))
            ]
            self.assertEqual(ev_names[-2:],
                             ["job.settled", "measurement.recorded"])
            latest_m = conn.execute(
                "SELECT id FROM Measurements ORDER BY id DESC LIMIT 1"
            ).fetchone()["id"]
            pooled = conn.execute(
                "SELECT n, value FROM Measurement_Metrics WHERE measurement_id = ?",
                (latest_m, )).fetchone()
            self.assertEqual((pooled["n"], pooled["value"]), (2, 1100.0))

            # Duplicate CAS update & cancel must be no-ops on already-settled jobs.
            dup_ids: list[str] = []
            _finish(conn, j1, telem, dup_ids)
            self.assertEqual(dup_ids, [])
            with db.transaction(conn):
                self.assertEqual(
                    db.exec_query(conn,
                                  "update_job_status",
                                  status="Cancelled",
                                  job_id=j1).rowcount, 0)
                self.assertEqual(
                    db.exec_query(conn,
                                  "update_accuracy_job_settled",
                                  status="Succeeded",
                                  accuracy_value=0.9,
                                  passed_accuracy=1,
                                  job_id=j_acc).rowcount, 1)
                self.assertEqual(
                    db.exec_query(conn,
                                  "update_accuracy_job_settled",
                                  status="Failed",
                                  accuracy_value=None,
                                  passed_accuracy=None,
                                  job_id=j_acc).rowcount, 0)

    def test_dead_wrapper_cleanup_lock_runs_once(self) -> None:
        self.assertEqual(
            self._run_hc("campaign", "open", str(self.camp_json),
                         str(self.proto_json), "--code-dir",
                         str(self.code_dir))[0], 0)
        sw_id = "sweep_20261118000004_dddddd"
        with db.open_db() as conn:
            with db.transaction(conn):
                db.exec_query(conn,
                              "insert_job",
                              job_id=sw_id,
                              round=None,
                              candidate=1,
                              protocol=1,
                              trial="t_dead",
                              kind="E2E_Benchmark",
                              baseline_candidate=None,
                              baseline_measurement=None,
                              accuracy_value=None,
                              passed_accuracy=None,
                              status="Dispatched")
            p_row, p_cells = campaign_ops.load_protocol_and_cells(conn, 1)
            jrow = dict(
                db.exec_query(conn,
                              "get_campaign_job",
                              job_id=sw_id,
                              campaign_id=1).fetchone())

        sw_dir = paths.get_campaign_sweeps_dir(1) / sw_id
        sw_dir.mkdir(parents=True)
        cleanups = 0
        entered = threading.Event()
        second_waiting = threading.Event()
        release = threading.Event()
        real_path_lock = utils.path_lock
        lock_attempts = 0
        lock_mu = threading.Lock()

        def tracked_lock(lock_path):
            nonlocal lock_attempts
            if Path(lock_path).name == sweep_runner.CLEANUP_LOCK_FILENAME:
                with lock_mu:
                    lock_attempts += 1
                    if lock_attempts == 2:
                        second_waiting.set()
            return real_path_lock(lock_path)

        def slow_cleanup(_spec, _bench):
            nonlocal cleanups
            cleanups += 1
            entered.set()
            release.wait(timeout=5)

        def poll_dead() -> list[str]:
            out: list[str] = []
            with db.open_db() as c_poll:
                jobs_ops._settle_sweep_job(
                    c_poll,
                    jrow=jrow,
                    campaign_id=1,
                    protocol_row=p_row,
                    protocol_cells=p_cells,
                    telem=telemetry.TelemetryBuffer(run_id=self.run_id,
                                                    campaign_id=1),
                    settled_job_ids=out,
                    affected_trials=[],
                )
            return out

        with mock.patch.object(
                sweep_runner,
                "run_inference_cleanup",
                side_effect=slow_cleanup,
        ), mock.patch.object(utils, "path_lock", side_effect=tracked_lock):
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(poll_dead)
                self.assertTrue(entered.wait(timeout=5))
                f2 = pool.submit(poll_dead)
                self.assertTrue(second_waiting.wait(timeout=5))
                self.assertFalse(f2.done())
                release.set()
                self.assertEqual(sorted(f1.result() + f2.result()), [sw_id])
        self.assertEqual(cleanups, 1)
        with db.open_db() as conn:
            dead_status = db.exec_query(conn,
                                        "get_campaign_job",
                                        job_id=sw_id,
                                        campaign_id=1).fetchone()["status"]
        self.assertEqual(dead_status, "Failed")

        # A sweep already cancelled by reaping settles as Cancelled without re-running cleanup.
        sw2 = "sweep_20261118000005_eeeeee"
        sw2_dir = paths.get_campaign_sweeps_dir(1) / sw2
        sw2_dir.mkdir(parents=True)
        jsonio.write_json(sw2_dir / sweep_runner.WRAPPER_CANCELLED_FILE,
                          {"sweep_job_id": sw2})
        with db.open_db() as conn:
            with db.transaction(conn):
                conn.execute(
                    "INSERT INTO Jobs (job_id, candidate, protocol, trial, kind, status) "
                    "VALUES (?, 1, 1, 't_reaped', 'E2E_Benchmark', 'Dispatched')",
                    (sw2, ))
            jrow = dict(
                db.exec_query(conn,
                              "get_campaign_job",
                              job_id=sw2,
                              campaign_id=1).fetchone())
        with mock.patch.object(sweep_runner, "run_inference_cleanup") as clean:
            self.assertEqual(poll_dead(), [sw2])
        with db.open_db() as conn:
            status = db.exec_query(conn,
                                   "get_campaign_job",
                                   job_id=sw2,
                                   campaign_id=1).fetchone()["status"]
        self.assertEqual(status, "Cancelled")
        clean.assert_not_called()

    def test_stage_target_inputs_wires_eval_args(self) -> None:
        base_eval = '--model_args \'{"enable_thinking": false, "num_concurrent": 512}\''
        eval_recipe = "EVAL_TASKS=mmlu_pro EVAL_LIMIT=full SERVER_WAIT_TIMEOUT_S=9600"
        stage_dir = self.base / "stage_eval_ctx"
        with mock.patch.object(git_ops,
                               "read_flags_from_commit",
                               return_value={}), \
             mock.patch.object(git_ops,
                               "export_code_patch",
                               return_value=None):
            _, inputs = jobs_ops._stage_target_inputs(
                campaign_id=1,
                candidate_id=1,
                initial_sha="a" * 40,
                candidate_sha="a" * 40,
                campaign_row={
                    "target_model": "m",
                    "engine": "vllm",
                    "accelerator": "v6e-8",
                },
                protocol_row={
                    "exec_base_server_args": "--port 8000",
                    "exec_base_client_args": None,
                    "exec_base_eval_args": base_eval,
                    "exec_eval_recipe_args": eval_recipe,
                    "accuracy_gate_metric": "mmlu_pro/exact_match",
                },
                runner_mode="eval-vllm",
                staging_dir=stage_dir,
                companion_rels=[],
            )
        ctx = jsonio.load_json(stage_dir / "__hc_context.json")
        self.assertEqual(ctx["base_eval_args"], base_eval)
        self.assertEqual(ctx["eval_recipe_args"], eval_recipe)
        self.assertTrue(any(i.endswith(":__hc_context.json") for i in inputs))

    def test_staged_job_dir_is_group_traversable(self) -> None:
        with jobs_ops._staged_job_dir(campaign_id=1) as tmp_stage:
            stage_path = Path(tmp_stage)
            self.assertEqual(stage_path.parent,
                             paths.get_campaign_root(1) / "staged_inputs")
            self.assertEqual(stat.S_IMODE(stage_path.stat().st_mode), 0o750)
        self.assertFalse(stage_path.exists())

    def test_profile_hardware_key_pool_and_non_pool(self):
        env_data = {
            "profiles": {
                "gke": {
                    "backend": "gke_job",
                    "params": {
                        "tpu_accelerator": "tpu7x",
                        "tpu_topology": "2x2x1",
                        "image": "gcr.io/p/vllm:v1",
                    },
                },
                "here": {
                    "backend": "local",
                    "params": {},
                },
            }
        }
        with mock.patch("framework.compute.config.find_environment_data",
                        return_value=env_data):
            self.assertEqual(
                sweep_runner._profile_hardware_key({
                    "compute_profile": "gke",
                    "package": "tpu-agent-suite@0.7.0",
                    "workspace": "/tmp",
                }),
                "tpu7x|2x2x1|4|gcr.io/p/vllm:v1",
            )
            self.assertIsNone(
                sweep_runner._profile_hardware_key({
                    "compute_profile": "here",
                    "package": "tpu-agent-suite@0.7.0",
                    "workspace": "/tmp",
                }))


if __name__ == "__main__":
    unittest.main()
