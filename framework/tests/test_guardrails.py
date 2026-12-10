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
"""Unit and integration tests for token, compute, and scope guardrails."""

from __future__ import annotations

import dataclasses
import io
import json
import os
import pathlib
import shlex
import sys
import tempfile
import unittest
from typing import Any
from unittest import mock

from framework import compute, guardrails, jsonio, paths, run_state, runtime
from framework.compute import setup as compute_setup
from framework.compute.drivers import ComputeConfigError, jobs
from framework.hooks import actions as hook_actions

Path = pathlib.Path


def _jsonl(path: Path, *records: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), "utf-8")


class _GuardrailsTestBase(unittest.TestCase):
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
        for k in (guardrails.ENV_MODEL_PRICING_JSON, "CODEX_HOME",
                  "CLAUDE_CONFIG_DIR"):
            os.environ.pop(k, None)

    def _start(self, **env: str) -> str:
        with mock.patch.dict(os.environ, {
                f"TPU_AGENT_SUITE_{k.upper()}": v
                for k, v in env.items()
        }):
            return run_state.start_run(package=self.PKG,
                                       workspace=self.ws)["run_id"]

    def _hook(self,
              rid: str,
              event: str,
              tool: str = "",
              args: dict[str, Any] | None = None,
              *,
              sub: str = "",
              sid: str = "",
              harness: str = "",
              raw: dict[str, Any] | None = None,
              **extra: Any) -> dict[str, Any]:
        ctx = {"run_id": rid, "session_id": sid}
        if harness:
            ctx["harness"] = harness
        ev = {
            "event": event,
            "tool": tool,
            "subagent": sub,
            "args": args or {},
            "raw_input": raw or {},
            "context": ctx,
            **extra
        }
        return guardrails.builtin_enforce_guardrails(self.PKG, self.ws, ev)

    def _pre(self,
             rid: str,
             tool: str,
             args: dict[str, Any] | None = None,
             *,
             sub: str = "",
             sid: str = "",
             harness: str = "",
             raw: dict[str, Any] | None = None,
             post_ok: bool | None = None) -> str:
        dec = str(
            self._hook(rid,
                       "PreToolUse",
                       tool,
                       args,
                       sub=sub,
                       sid=sid,
                       harness=harness,
                       raw=raw)["decision"])
        if dec == "allow" and post_ok is not None:
            self._hook(rid,
                       "PostToolUse",
                       tool,
                       args,
                       sub=sub,
                       sid=sid,
                       harness=harness,
                       raw=raw,
                       success=post_ok)
        return dec

    def _cfg(self, *assigns: str, ok: bool = True) -> None:
        compute_setup.config_set(assignments=list(assigns),
                                 package=self.PKG,
                                 workspace=self.ws,
                                 user_confirmed=ok)


class TestGuardrails(_GuardrailsTestBase):

    def test_config_consent_validation_and_sealing(self) -> None:
        with self.assertRaises(ComputeConfigError):
            self._cfg("guardrails_max_tokens=5000", ok=False)
        for bad in ("guardrails_max_tpu_jobs=-1",
                    "guardrails_max_wall_clock_seconds=0",
                    "guardrails_max_wall_clock_seconds=-5",
                    "guardrails_max_tpu_jobs=abc",
                    "guardrails_allowed_paths=../esc/**",
                    "guardrails_denied_paths=/etc/passwd",
                    "guardrails_max_tokens=0", "guardrails_max_cost_usd=-1",
                    "guardrails_max_cost_usd=0.00005",
                    "guardrails_max_iterations=0",
                    "guardrails_optimization_scope=bad"):
            with self.assertRaises(ComputeConfigError):
                self._cfg(bad)
        with self.assertRaises(guardrails.TpuAgentSuiteError):
            guardrails.parse_guardrails_dict({"max_cost_usd": 0.0})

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

        self._cfg("guardrails_max_tokens=100000",
                  "guardrails_max_cost_usd=2.5", "guardrails_max_tpu_jobs=5",
                  "guardrails_max_wall_clock_seconds=120",
                  "guardrails_optimization_scope=model_and_config")
        rid = self._start(max_tokens="25000", max_tpu_jobs="2")
        self.assertIn("max_tokens=25000", run_state.format_run_context(rid))
        self.assertIn("max_tpu_jobs=2", run_state.format_run_context(rid))
        self.assertEqual(
            paths.get_run_guardrails_file(rid),
            paths.get_campaigns_root() / "runs" / rid / "guardrails.json")

        run_f = paths.get_run_root(rid) / "run.json"
        jsonio.write_json(run_f, {
            **jsonio.load_json(run_f), "guardrails": {
                "max_tokens": 9
            }
        })
        self.assertEqual(guardrails.load_run_guardrails(rid).max_tokens, 25000)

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
        self.assertEqual(self._pre(rid, "read"), "deny")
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

    def test_post_halt_allowlist_and_wall_clock_wait(self) -> None:
        rid = self._start(max_tokens="100", max_wall_clock_seconds="60")
        log = self.root / "over.jsonl"
        _jsonl(
            log, {
                "model": "claude-sonnet-4-6",
                "usage": {
                    "input_tokens": 500,
                    "output_tokens": 50
                }
            })
        guardrails.record_session_transcript(rid, "s", str(log))

        rt, art_dir = str(
            compute.config.RUNTIME), paths.get_run_artifacts_dir(rid)
        for tool, k, v, want in (
            ("delegate", "subagent", "tpu-pallas", "deny"),
            ("write", "path", "m.py", "deny"),
            ("read", "path", "a.md", "allow"),
            ("write", "path", str(art_dir / "out.json"), "allow"),
        ):
            self.assertEqual(self._pre(rid, tool, {k: v}), want, msg=(tool, v))
        for cmd, want in (
            ("pytest -q", "deny"),
            (f"python3 {art_dir / 'framework/runtime.py'} guardrails status",
             "deny"),
            (f"python3 {rt} guardrails reset", "deny"),
            (f"python3 {rt} hc campaign start", "deny"),
            (f"python3 {rt} hc round search", "deny"),
            (f"python3 {rt} hc candidate propose", "deny"),
            (f"python3 {rt} hc e2e-benchmark submit", "deny"),
            (f"python3 {rt} --run-id {rid} guardrails status", "allow"),
            (f"python3 {rt} config --package {self.PKG} show", "allow"),
            (f"python3 {rt} trajectory export", "allow"),
            (f"python3 {rt} hc --package {self.PKG} status", "allow"),
            (f"python3 {rt} hc campaign close", "allow"),
            (f"python3 {rt} hc campaign block", "allow"),
            (f"python3 {rt} hc campaign get-protocol", "allow"),
            (f"python3 {rt} hc hypothesis search", "allow"),
            (f"python3 {rt} hc candidate search --id 1", "allow"),
            (f"python3 {rt} hc --package {self.PKG} job logs 1", "allow"),
            (f"python3 {rt} hc --package {self.PKG} job artifacts 1", "allow"),
            (f"python3 {rt} hc --package {self.PKG} job artifacts 1 --file summary.json",
             "allow"),
        ):
            self.assertEqual(self._pre(rid, "shell", {"command": cmd}),
                             want,
                             msg=cmd)
        self.assertEqual(
            self._pre(rid,
                      "SubagentHandback",
                      harness="claude-code",
                      raw={"tool_name": "SubagentHandback"}), "allow")

        eff, clamped = guardrails.check_wait_wall_clock(
            rid, requested_timeout=500.0, default_timeout=540.0)
        self.assertTrue(clamped and eff <= 60.0)
        with mock.patch.object(guardrails, "run_elapsed_seconds", return_value=90.0), \
             mock.patch.object(jobs, "reap_jobs", return_value=(["j9"], [])) as mock_reap:
            with self.assertRaises(ComputeConfigError):
                guardrails.check_wait_wall_clock(rid,
                                                 requested_timeout=10.0,
                                                 default_timeout=60.0)
            mock_reap.assert_called_once()

    def test_optimization_iteration_cap_and_activation_gate(self) -> None:
        rid = self._start(max_iterations="2")
        for sub, raw, post_ok, want in (
            ("tpu-code-arm", {
                "tool_use_id": "tu-fail"
            }, False, "allow"),
            ("tpu-code-arm", {
                "tool_use_id": "tu-p1"
            }, None, "allow"),
            ("tpu-pallas", {
                "tool_use_id": "tu-p2"
            }, None, "allow"),
            ("tpu-code-arm", {
                "tool_use_id": "tu-p3"
            }, None, "deny"),
            ("tpu-diagnostics", {}, True, "allow"),
            ("tpu-code-arm", {
                "agent_id": "s1"
            }, True, "allow"),
        ):
            self.assertEqual(
                self._pre(rid,
                          "delegate", {"subagent": sub},
                          sub=sub,
                          sid="cx1",
                          raw=raw,
                          post_ok=post_ok), want)

        rid_b = self._start(max_iterations="2")
        for sub in ("tpu-pallas", "tpu-code-arm"):
            self.assertEqual(
                self._pre(rid_b,
                          "delegate", {"subagent": sub},
                          sub=sub,
                          sid="ag1",
                          raw={"call_id": "ag-batch-1"}), "allow")
        self._hook(rid_b,
                   "PostToolUse",
                   "delegate",
                   sub="tpu-diagnostics",
                   sid="ag1",
                   raw={"call_id": "ag-batch-1"},
                   success=False)
        self.assertEqual(
            self._pre(rid_b,
                      "delegate", {"subagent": "tpu-pallas"},
                      sub="tpu-pallas",
                      sid="ag1"), "allow")

        # User-scope guardrails stay dormant on unrelated sessions until active.
        self._cfg("guardrails_max_wall_clock_seconds=10")
        dormant = self._start()
        self.assertIsNone(guardrails._peek_state(dormant).get("activated_at"))
        pre_sub = self.root / "pre-sub.jsonl"
        _jsonl(
            pre_sub, {
                "model": "claude-sonnet-4-6",
                "usage": {
                    "input_tokens": 5000,
                    "output_tokens": 500
                }
            })
        self._hook(dormant,
                   "SubagentStop",
                   "delegate",
                   sid="unrelated",
                   raw={"agent_transcript_path": str(pre_sub)})
        self.assertEqual(
            guardrails.measure_run_tokens(dormant)["total_tokens"], 0)
        with mock.patch.object(guardrails,
                               "run_elapsed_seconds",
                               return_value=999.0):
            self.assertEqual(
                self._pre(dormant,
                          "shell", {"command": "echo hi"},
                          sid="unrelated"), "allow")
            self.assertIsNone(guardrails._peek_state(dormant).get("halted"))
            jsonio.write_json(run_state.get_active_skill_file("unrelated"),
                              {"skill": "tpu-agent"})
            self.assertEqual(
                self._pre(dormant,
                          "shell", {"command": "echo hi"},
                          sid="unrelated"), "deny")
            self.assertIsNotNone(
                guardrails._peek_state(dormant).get("activated_at"))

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

    def test_scope_globs_shell_and_codex_fencing(self) -> None:
        full_rid = self._start()
        self.assertEqual(guardrails.GuardrailsConfig().to_dict(), {})
        guardrails._activate_run(full_rid)
        for cmd, want in (
            ("cp /tmp/foo.py .", "allow"),
            ("touch .", "allow"),
            ("cp $UNSET_FOO ./sessions/", "allow"),
            ("cp $UNSET_FOO ~/.tpu-agent-suite/sessions/", "deny"),
            ("rm -rf .tpu-agent-suite", "deny"),
            ("# comment\nrm -rf .tpu-agent-suite", "deny"),
            ("echo hi # note\nrm -rf .tpu-agent-suite", "deny"),
            ('echo "1 << 4"\nrm -rf .tpu-agent-suite', "deny"),
            ("cd .tpu-agent-suite && rm environment.json", "deny"),
            ("rm .tpu-agent-suite/current_run_id", "deny"),
            ("rm -rf $HOME/.tpu-agent-suite/campaigns", "deny"),
            ('rm -rf "$HOME/.tpu-agent-suite/sessions"', "deny"),
            ("sudo -n rm -rf .tpu-agent-suite", "deny"),
            (f"rm -rf {paths.get_tpu_agent_suite_home()}", "deny"),
            (f"rm -rf {paths.get_run_root(full_rid)}", "deny"),
            (f"mv {paths.get_run_guardrails_file(full_rid)} /tmp/x", "deny"),
        ):
            self.assertEqual(self._pre(full_rid, "shell", {"command": cmd}),
                             want,
                             msg=cmd)
        # Dormant configured runs still block protected-store mutations.
        self._cfg("guardrails_max_cost_usd=5.0")
        dormant_rid = self._start()
        self.assertEqual(
            self._pre(dormant_rid, "shell",
                      {"command": "rm .tpu-agent-suite/environment.json"}),
            "deny")
        self.assertEqual(self._pre(full_rid, "write", {"path": "a\x00b.py"}),
                         "deny")
        art_rj = str(paths.get_run_artifacts_dir(full_rid) / "sub/run.json")
        self.assertEqual(self._pre(full_rid, "write", {"path": art_rj}),
                         "allow")

        rid = self._start(optimization_scope="config_only",
                          allowed_paths="configs/**,src/**",
                          denied_paths="configs/frozen/**")
        p_env = "*** Begin Patch\n*** Update File: .tpu-agent-suite/environment.json\n*** End Patch"
        p_py = "*** Begin Patch\n*** Add File: kernel.py\n+x=1\n*** End Patch"
        p_cfg = "*** Begin Patch\n*** Add File: configs/a.yaml\n+k: 1\n*** End Patch"
        for tool, key, val, want in (
            ("write", "path", "configs/vllm.yaml", "allow"),
            ("write", "path", "configs/frozen/base.yaml", "deny"),
            ("edit", "path", "other/vllm.yaml", "deny"),
            ("edit", "path", "src/ok.py", "deny"),
            ("edit", "content", p_env, "deny"),
            ("apply_patch", "input", p_py, "deny"),
            ("apply_patch", "input", p_cfg, "allow"),
            ("shell", "command", f"apply_patch <<'EOF'\n{p_py}\nEOF", "deny"),
            ("shell", "command",
             "cat > kernel.py <<'EOF'\nprint(f\"{a}\")\nEOF", "deny"),
            ("shell", "command", "echo 'unclosed > configs/vllm.yaml", "deny"),
            ("shell", "command", "echo hi\nrm src/kernel.py", "deny"),
            ("shell", "command", "cp /tmp/foo.py .", "deny"),
            ("shell", "command", "cp /tmp/vllm.yaml configs/", "allow"),
            ("shell", "command", "cd configs && echo x > vllm.yaml", "allow"),
            ("shell", "command", "cd configs/frozen && echo x > a.yaml",
             "deny"),
            ("shell", "command", "cd $DYNAMIC_DIR && echo x > a.yaml", "deny"),
            ("shell", "command",
             "env X=1 sed -i 's/x/y/' src/kernel.py configs/vllm.yaml",
             "deny"),
            ("shell", "command",
             "mv configs/frozen/base.yaml configs/vllm.yaml", "deny"),
            ("shell", "command", 'echo ">" kernel.py', "allow"),
            ("shell", "command", "echo x | tee configs/frozen/a.yaml", "deny"),
            ("shell", "command", "python3 -c \"open('k.py', 'w')\"", "deny"),
            ("shell", "command", "printf 'k: 1' > configs/vllm.yaml", "allow"),
        ):
            self.assertEqual(self._pre(rid, tool, {key: val}),
                             want,
                             msg=(tool, val))

        self.assertIsNotNone(
            guardrails.check_path_fence(
                "a.cu",
                guardrails.GuardrailsConfig(
                    optimization_scope="model_and_config"), self.ws))
        cfg_only = guardrails.GuardrailsConfig(
            optimization_scope="config_only")
        self.assertIsNone(
            guardrails.check_delegate_scope("tpu-code-stack", cfg_only))
        self.assertIsNone(
            guardrails.check_delegate_scope("tpu-sharding", cfg_only))
        self.assertIsNotNone(
            guardrails.check_delegate_scope("pkg:tpu-code-arm", cfg_only))
        kernels_only = guardrails.GuardrailsConfig(
            optimization_scope="kernels_only")
        self.assertIsNotNone(
            guardrails.check_delegate_scope("tpu-sharding", kernels_only))

    def test_protected_benchmark_and_verifier_scripts_blocked(self):
        """`enforce-guardrails` blocks edits/shell writes to store scripts and enforces run-config recipe policy."""
        from framework.hooks import events

        pkg_script = (paths.get_tpu_agent_suite_home() / "packages" /
                      "tpu-agent-suite@0.7.0" / "scripts" / "accuracy-check" /
                      "eval_recipe.sh")
        camp_script = (paths.get_campaigns_root() / "c1" / "scripts" /
                       "bench.py")
        repo_script = (self.ws / "package" / "scripts" / "accuracy-check" /
                       "eval_recipe.sh")

        # Raw Antigravity `run_command`/`CommandLine` normalizes to `shell`/`command`.
        agy_ev = events.normalize_inbound_event(
            {
                "toolCall": {
                    "name": "run_command",
                    "args": {
                        "CommandLine": f"echo hacked > {camp_script}"
                    },
                },
            },
            "antigravity",
            "PreToolUse",
            "tpu-agent-suite",
            self.ws,
        )
        self.assertEqual(
            guardrails.builtin_enforce_guardrails(
                "tpu-agent-suite", self.ws, event_payload=agy_ev)["decision"],
            "deny",
        )

        for tool, key, val, want in (
            ("edit_file", "Path", str(pkg_script), "deny"),
            ("edit", "file_path", str(repo_script), "allow"),
            ("shell", "command", f"cat {camp_script}", "allow"),
        ):
            res = guardrails.builtin_enforce_guardrails(
                "tpu-agent-suite",
                self.ws,
                event_payload={
                    "event": "PreToolUse",
                    "tool": tool,
                    "args": {
                        key: val
                    },
                },
            )
            self.assertEqual(res["decision"], want, (tool, val))

        # Run-config `require_protected_recipe: true` enforces protected recipes
        # at `enforce_compute_launch` even when the caller omits CLI flags.
        run_id = "20260101T000000Z-abcdef012345"
        guardrails.seal_run_guardrails(
            run_id, guardrails.GuardrailsConfig(require_protected_recipe=True))
        with self.assertRaises(ComputeConfigError) as ctx:
            guardrails.enforce_compute_launch(run_id,
                                              kind="submit",
                                              target=str(repo_script))
        self.assertEqual(ctx.exception.error_code, "RECIPE_INTEGRITY_ERROR")
        # Protected path passes.
        guardrails.enforce_compute_launch(run_id,
                                          kind="submit",
                                          target=str(camp_script))

    def _dispatch_pre(self, harness: str, raw: dict[str,
                                                    Any]) -> dict[str, Any]:
        from framework.hooks import dispatch

        res, code = dispatch.dispatch_hook(
            harness=harness,
            package=self.PKG,
            hook_name="enforce-guardrails",
            event="PreToolUse",
            builtin="enforce-guardrails",
            workspace=self.ws,
            raw_input_text=json.dumps(raw),
        )
        self.assertEqual(code, 0)
        return res

    def test_pretool_injects_hc_actor_identity_across_harnesses(self):
        """`PreToolUse` exports actor env vars on `runtime.py hc` shell calls."""
        import subprocess

        from framework import harnesses

        rt = str(compute.config.RUNTIME)
        hc_cmd = f"python3 {rt} hc review add --candidate 1 --approval Pass"

        def _cc(cmd: str, **kw: Any) -> dict[str, Any]:
            ti = {"command": cmd, **kw.pop("tool_input", {})}
            return self._dispatch_pre(
                "claude-code", {
                    "tool_name": "Bash",
                    "tool_input": ti,
                    "session_id": kw.pop("session_id", "s-cc"),
                    **kw,
                })["hookSpecificOutput"]

        # Claude Code subagent + real bash check of telemetry & review_ops.
        res_cc = _cc(hc_cmd,
                     tool_input={"description": "rev"},
                     agent_type="tpu-agent-suite:tpu-critical-review")
        self.assertEqual(res_cc["updatedInput"]["description"], "rev")
        want_cc = (
            "export HC_REVIEWER=tpu-critical-review "
            "TPU_AGENT_SUITE_AGENT=tpu-critical-review "
            f"AGENT_NAME=tpu-critical-review HC_HUMAN_AUTHORED=0\n{hc_cmd}")
        self.assertEqual(res_cc["updatedInput"]["command"], want_cc)
        probe = want_cc.replace(
            hc_cmd,
            f"{shlex.quote(sys.executable)} -c 'import json; from framework.hc import review_ops, telemetry; "
            "print(json.dumps([telemetry.resolve_actor(), *review_ops.resolve_reviewer_identity()]))'",
        )
        out = subprocess.check_output(["bash", "-c", probe],
                                      cwd=Path(__file__).resolve().parents[2],
                                      text=True)
        self.assertEqual(json.loads(out),
                         ["tpu-critical-review", "tpu-critical-review", False])

        # Antigravity brain descriptor (`overwrite.CommandLine`, no synthetic `command`).
        cid = "sub-cid-hc-actor"
        desc = (self.home / ".gemini" /
                harnesses.get("antigravity").brain_dir /
                "brain/p/.system_generated/subagents" / f"{cid}.json")
        desc.parent.mkdir(parents=True)
        jsonio.write_json(desc,
                          {"subagentDescriptor": {
                              "typeName": "tpu-code-arm"
                          }})
        agy = self._dispatch_pre(
            "antigravity", {
                "conversationId": cid,
                "toolCall": {
                    "name": "run_command",
                    "args": {
                        "CommandLine": f"cd {self.ws} && {hc_cmd}",
                        "WaitMsBeforeAsync": 5000
                    },
                },
            })["overwrite"]
        self.assertEqual(agy["WaitMsBeforeAsync"], 5000)
        self.assertNotIn("command", agy)
        self.assertTrue(
            agy["CommandLine"].startswith("export HC_REVIEWER=tpu-code-arm "))

        # Root active_skill fallback, nameless-subagent harness fallback, `-m`, non-hc, guarded & post-halt.
        jsonio.write_json(run_state.get_active_skill_file("s-root"),
                          {"skill": "tpu-agent"})
        self.assertIn(
            "HC_REVIEWER=tpu-agent",
            _cc(f"python3 {rt} hc status",
                session_id="s-root")["updatedInput"]["command"])
        self.assertIn(
            "HC_REVIEWER=claude-code",
            _cc(f"python3 {rt} hc status",
                session_id="s-root",
                agent_id="sub-nameless")["updatedInput"]["command"])
        self.assertTrue(
            _cc("python3 -m framework.runtime hc status",
                agent_type="tpu-code-arm")["updatedInput"]
            ["command"].startswith("export HC_REVIEWER=tpu-code-arm "))
        for non_hc in ("pytest -q", f"python3 {rt} compute job list",
                       f"python3 {rt} compute job list && ls framework/hc/"):
            self.assertNotIn("updatedInput",
                             _cc(non_hc, agent_type="tpu-critical-review"))

        # Active non-halted guarded run reaches final allow + post-halt allow.
        rid = self._start(max_wall_clock_seconds="60")
        run_state.record_session_run("s-guarded", rid, package=self.PKG)
        jsonio.write_json(run_state.get_active_skill_file("s-guarded"),
                          {"skill": "tpu-agent"})
        with mock.patch.object(guardrails,
                               "run_elapsed_seconds",
                               return_value=1.0):
            active = _cc(f"python3 {rt} hc status",
                         session_id="s-guarded",
                         agent_type="tpu-code-arm")
        self.assertEqual(active["permissionDecision"], "allow")
        self.assertIn("HC_REVIEWER=tpu-code-arm",
                      active["updatedInput"]["command"])
        with mock.patch.object(guardrails, "run_elapsed_seconds", return_value=120.0), \
             mock.patch.object(jobs, "reap_jobs", return_value=([], {})):
            halt = _cc(f"python3 {rt} hc campaign close",
                       session_id="s-guarded",
                       agent_type="tpu-agent")
        self.assertEqual(halt["permissionDecision"], "allow")
        self.assertIn("HC_REVIEWER=tpu-agent", halt["updatedInput"]["command"])


if __name__ == "__main__":
    unittest.main()
