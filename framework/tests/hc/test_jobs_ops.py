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

import json
import os
import pathlib
import subprocess
import time
import unittest
from unittest import mock

from framework import jsonio, run_state
from framework.compute.drivers import jobs as compute_jobs
from framework.hc import (constants, db, jobs_ops, paths, sweep_runner,
                          telemetry)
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
        "#!/usr/bin/env bash\nset -euo pipefail\nmkdir -p eval_out/sub\n"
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


class TestJobsOps(LocalHcJobsTestCase):
    """Focused tests for submission, pooling, `job logs`, and settlement edge cases."""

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
        self._wait_all_settled()
        with db.open_db() as conn:
            dec = conn.execute(
                "SELECT is_e2e, verdict FROM Decisions").fetchone()
            self.assertEqual((int(dec["is_e2e"]), dec["verdict"]), (0, "Win"))

    def test_e2e_replicate_pooling_env_mismatch_and_accuracy_gate(
            self) -> None:
        self._open_anchored_round_with_c2()
        self.assertNotEqual(
            self._run_hc("accuracy", "submit", "--candidate", "2")[0], 0)

        with mock.patch.dict(os.environ, {"HC_TEST_REPS": "1"}):
            self.assertEqual(
                self._run_hc("e2e-benchmark", "submit", "--candidate", "2",
                             "--trial", "t_c2")[0], 0)
        self._wait_all_settled()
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

        rc_acc2, out_acc2 = self._run_hc("accuracy", "submit", "--candidate",
                                         "2")
        self.assertEqual(rc_acc2, 0)
        self._wait_all_settled()
        with db.open_db() as conn:
            acc = conn.execute(
                "SELECT passed_accuracy FROM Jobs WHERE job_id = ?",
                (json.loads(out_acc2)["job_id"], )).fetchone()
            self.assertEqual(acc["passed_accuracy"], 1)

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
                                   "_run_runtime_compute",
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


if __name__ == "__main__":
    unittest.main()
