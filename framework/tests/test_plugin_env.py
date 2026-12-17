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
"""Tests for native plugin seeding, host venv provisioning, and hello-world preflight."""

from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import sqlite3
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

# ruff: noqa: E402
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from framework import (compute, guardrails, installer, jsonio, paths,
                       plugin_env, runtime, utils)
from framework.builder import dist_assets, translators
from framework.compute import env_check
from framework.hooks import actions, dispatch, events
from framework.tests.builder import helpers

Path = pathlib.Path


class TestPluginEnv(helpers.CompilerTestCase):
    """Native plugin seeding, host venv lifecycle, and `--hello-world`."""

    def setUp(self):
        super().setUp()
        self.fake_home = self.temp_dir / "isolated_home"
        self.fake_home.mkdir()
        p_home = mock.patch("pathlib.Path.home", return_value=self.fake_home)
        p_env = mock.patch.dict(
            os.environ, {
                "HOME": str(self.fake_home),
                "TPU_AGENT_SUITE_HOME": str(
                    self.fake_home / ".tpu-agent-suite"),
            })
        p_home.start()
        p_env.start()
        self.addCleanup(p_home.stop)
        self.addCleanup(p_env.stop)

    def test_plugin_seeding_hooks_and_installer(self):
        pkg = self._create_valid_package()
        manifest = self._read_manifest(pkg)
        (pkg / "memory").mkdir(exist_ok=True)
        (pkg / "memory/compute.md").write_text("Route via compute.\n",
                                               encoding="utf-8")
        manifest["workspace_memory"] = [{
            "marker": "compute",
            "content": "memory/compute.md"
        }]
        manifest["hooks"] = [{
            "name": "init",
            "event": "SessionStart",
            "action": "builtin:start-run"
        }]
        self._write_manifest(pkg, manifest)

        for harness in ("claude-code", "antigravity", "codex"):
            dist = self.temp_dir / f"dist_{harness}"
            translators.translate(pkg, harness, dist)
            home = self.temp_dir / f"h_{harness}"
            ws = self.temp_dir / f"w_{harness}"
            ws.mkdir()
            cc_env = self.temp_dir / f"e_{harness}"
            env = {
                "HOME": str(home),
                "TPU_AGENT_SUITE_HOME": str(home / ".tpu-agent-suite"),
                "CLAUDE_ENV_FILE": str(cc_env),
                "TPU_AGENT_SUITE_SKIP_AUTO_VENV": "1",
            }
            if harness == "codex":
                (home / ".codex").mkdir(parents=True)
                (home / ".codex/config.toml").write_text("[agents]\nx = 1\n",
                                                         encoding="utf-8")
            with mock.patch("pathlib.Path.home", return_value=home), \
                 mock.patch.dict(os.environ, env), \
                 mock.patch("shutil.which", return_value="/bin/cli"), \
                 mock.patch("subprocess.run", return_value=types.SimpleNamespace(returncode=0)), \
                 mock.patch.object(plugin_env, "ensure_venv", return_value=Path(sys.executable)):
                installed = installer.install_plugin(dist)
                raw = json.dumps({
                    "session_id": f"s-{harness}",
                    "cwd": str(ws),
                    "initialNumSteps": 1,
                    "invocationNum": 0,
                })
                with mock.patch.object(
                        plugin_env, "__file__",
                        str(installed / "framework/plugin_env.py")):
                    reply, _ = dispatch.dispatch_hook(
                        harness=harness,
                        package="valid-pkg@1.0.0",
                        hook_name="init",
                        event="SessionStart",
                        builtin="start-run",
                        workspace=ws,
                        raw_input_text=raw,
                    )
                self.assertEqual(list(ws.iterdir()), [])
                if harness == "antigravity":
                    self.assertIn("unsandboxed",
                                  (dist /
                                   "rules/AGENTS.md").read_text("utf-8"))
                else:
                    self.assertIn(
                        "Route via compute.",
                        reply["hookSpecificOutput"]["additionalContext"])
                if harness == "codex":
                    self.assertIn("writable_roots",
                                  (home /
                                   ".codex/config.toml").read_text("utf-8"))
                if harness == "claude-code":
                    mp = json.loads(
                        (dist /
                         ".claude-plugin/marketplace.json").read_text("utf-8"))
                    self.assertNotIn("description", mp)
                    self.assertEqual(mp["metadata"]["description"],
                                     manifest["description"])
                    cc_text = cc_env.read_text("utf-8")
                    self.assertIn("BASH_DEFAULT_TIMEOUT_MS=3900000", cc_text)
                    self.assertNotIn("export PATH=", cc_text)

        # Failing ensure_venv should warn and still register the plugin.
        (dist / utils.HOST_REQUIREMENTS).write_text("pyyaml>=6.0\n",
                                                    encoding="utf-8")
        with mock.patch("pathlib.Path.home", return_value=home), \
             mock.patch.dict(os.environ, env), \
             mock.patch("shutil.which", return_value="/bin/cli"), \
             mock.patch("subprocess.run", return_value=types.SimpleNamespace(returncode=0)), \
             mock.patch.object(plugin_env, "ensure_venv", side_effect=utils.TpuAgentSuiteError("offline")), \
             mock.patch.object(installer, "_register_plugin_cli") as m_reg, \
             contextlib.redirect_stderr(err_buf := io.StringIO()):
            installer.install_plugin(dist)
            m_reg.assert_called_once()
            self.assertIn("warning: could not pre-provision",
                          err_buf.getvalue())

    def test_prefix_stripping_symlink_fallback_and_harness_detection(self):
        self.assertEqual(
            events.strip_package_prefix("valid-pkg:worker", "valid-pkg@1.0.0"),
            "worker")
        src = self.temp_dir / "src_pkg"
        src.mkdir()
        (src / "marker.txt").write_text("ok", encoding="utf-8")
        with mock.patch("os.symlink", side_effect=OSError):
            plugin_env._atomic_symlink_or_copy(src, self.temp_dir / "cp/pkg")
        self.assertTrue((self.temp_dir / "cp/pkg/marker.txt").is_file())
        with mock.patch.object(plugin_env, "find_tool", side_effect=lambda n: f"/bin/{n}"), \
             mock.patch.object(installer, "_cli_has_plugin_subcommand", side_effect=lambda c: c == "/bin/claude"), \
             mock.patch("pathlib.Path.home", return_value=self.temp_dir / "none"):
            det = installer.detect_installed_plugin_harnesses()
            self.assertTrue("claude-code" in det and "codex" not in det)

    def test_central_active_run_and_script_bootstrap_injection(self):
        ws = self.temp_dir / "ws"
        (ws / "sub").mkdir(parents=True)
        paths.record_active_run("20261118T000000Z-0123456789ab", ws)
        self.assertEqual(paths.get_active_run_id(ws / "sub"),
                         "20261118T000000Z-0123456789ab")

        sdir, ddir = self.temp_dir / "s", self.temp_dir / "d"
        sdir.mkdir()
        (sdir / "lib.py").write_text("x = 1\n", encoding="utf-8")
        (sdir / "cli.py").write_text(
            '"""Doc."""\nif __name__ == "__main__":\n    print(__doc__)\n',
            encoding="utf-8")
        dist_assets.copy_script_asset(sdir, ddir)
        self.assertNotIn("maybe_reexec_in_host_venv",
                         (ddir / "lib.py").read_text("utf-8"))
        self.assertIn("maybe_reexec_in_host_venv",
                      (ddir / "cli.py").read_text("utf-8"))

    def test_host_venv_provisioning_reexec_and_sandbox_error(self):
        tpu_home = self.fake_home / ".tpu-agent-suite"
        os.environ.pop(plugin_env.SKIP_ENV_VAR, None)
        req = self.temp_dir / "reqs.txt"
        req.write_text("missing-dep-xyz>=1.0\n", encoding="utf-8")

        def fake_run(cmd, **_kw):
            if cmd[:2] == ["/bin/uv", "venv"]:
                raise subprocess.CalledProcessError(1, cmd, stderr="err")
            if "-m" in cmd and "venv" in cmd:
                vpy = Path(cmd[-1]) / "bin/python"
                vpy.parent.mkdir(parents=True, exist_ok=True)
                vpy.symlink_to(sys.executable)

        with mock.patch("shutil.which", return_value="/bin/uv"), \
             mock.patch.object(plugin_env, "_find_python312_with_venv", return_value=sys.executable), \
             mock.patch("subprocess.run", side_effect=fake_run):
            self.assertEqual(plugin_env.main([str(req)]), 0)
            self.assertTrue(plugin_env.has_ready_venv(req))
        with mock.patch("subprocess.Popen") as m_pop:
            req2 = self.temp_dir / "reqs2.txt"
            req2.write_text("missing-dep-2>=1.0\n", encoding="utf-8")
            plugin_env._spawn_background_provision(req2)
            m_pop.assert_called_once()
            _, _, lock2 = plugin_env._venv_paths(["missing-dep-2>=1.0"])
            lfd = os.open(lock2, os.O_RDWR)
            try:
                plugin_env.fcntl.flock(lfd, plugin_env.fcntl.LOCK_EX)
                self.assertTrue(plugin_env.has_ready_venv(req2))
            finally:
                os.close(lfd)
            self.assertFalse(plugin_env.has_ready_venv(req2))
        with mock.patch("os.execve") as m_exec:
            b = self.temp_dir / "b"
            b.mkdir()
            (b / "tpu-agent-suite-build.json").write_text("{}",
                                                          encoding="utf-8")
            (b / utils.HOST_REQUIREMENTS).write_text("missing-dep-xyz>=1.0\n",
                                                     encoding="utf-8")
            (b / "r.py").write_text("", encoding="utf-8")
            plugin_env.maybe_reexec_in_host_venv(b / "r.py")
            m_exec.assert_called_once()
        err = PermissionError(1, "denied", "/x")
        with mock.patch.object(compute,
                               "handle_compute_cli",
                               side_effect=err), \
             mock.patch.object(runtime.sys, "platform", "linux"), \
             contextlib.redirect_stderr(buf := io.StringIO()):
            self.assertEqual(runtime.main(["compute", "preflight"]), 1)
            self.assertIn("permission denied", buf.getvalue())
            self.assertNotIn("terminal sandbox", buf.getvalue())
        home_err = PermissionError(1, "denied",
                                   str(tpu_home / "environment.json"))
        with mock.patch.object(compute,
                               "handle_compute_cli",
                               side_effect=home_err), \
             mock.patch.object(runtime.sys, "platform", "linux"), \
             contextlib.redirect_stderr(buf := io.StringIO()):
            self.assertEqual(runtime.main(["compute", "preflight"]), 1)
            self.assertIn("terminal sandbox", buf.getvalue())
        hc_err = PermissionError(1, "denied",
                                 str(tpu_home / "campaigns" / "campaign.db"))
        with mock.patch.object(plugin_env, "ensure_plugin_seeded") as m_seed, \
             mock.patch.object(runtime.hc_cli,
                               "resolve_context",
                               side_effect=hc_err), \
             mock.patch.object(runtime.sys, "platform", "linux"), \
             contextlib.redirect_stderr(buf := io.StringIO()):
            rc = runtime.main([
                "hc", "--package", "demo-pkg@1.0.0", "--workspace",
                str(self.temp_dir), "status"
            ])
            self.assertEqual(rc, 1)
            self.assertIn("terminal sandbox", buf.getvalue())
            m_seed.assert_called_once_with(
                "demo-pkg@1.0.0",
                runtime_file=Path(runtime.__file__),
                workspace=self.temp_dir,
            )
        events_log = runtime.hc_cli.paths.get_unscoped_events_log()
        before = len(jsonio.read_jsonl(events_log))
        ro_db_err = sqlite3.OperationalError(
            "attempt to write a readonly database")
        ro_db_err.sqlite_errorcode = 1544  # SQLITE_READONLY_DIRECTORY
        with mock.patch.object(
                runtime.hc_cli,
                "resolve_context",
                return_value=(self.temp_dir, "20260101T000000Z-000000000000")), \
             mock.patch.object(runtime.hc_cli.db,
                               "connect",
                               side_effect=ro_db_err), \
             mock.patch.object(runtime.sys, "platform", "linux"), \
             contextlib.redirect_stderr(buf := io.StringIO()):
            self.assertEqual(runtime.main(["hc", "status"]), 1)
            self.assertIn("terminal sandbox", buf.getvalue())
            self.assertIn("campaign.db", buf.getvalue())
        records = jsonio.read_jsonl(events_log)
        self.assertEqual(len(records), before + 1)
        self.assertEqual(records[-1]["error_code"], "PERMISSION_DENIED")

        busy_err = sqlite3.OperationalError("database is locked")
        busy_err.sqlite_errorcode = sqlite3.SQLITE_BUSY
        with mock.patch.object(
                runtime.hc_cli,
                "resolve_context",
                return_value=(self.temp_dir, "20260101T000000Z-000000000000")), \
             mock.patch.object(runtime.hc_cli.db,
                               "connect",
                               side_effect=busy_err), \
             mock.patch.object(runtime.sys, "platform", "linux"), \
             contextlib.redirect_stderr(buf := io.StringIO()):
            self.assertEqual(runtime.main(["hc", "status"]), 1)
            self.assertIn("database is locked", buf.getvalue())
            self.assertNotIn("terminal sandbox", buf.getvalue())
        records = jsonio.read_jsonl(events_log)
        self.assertEqual(len(records), before + 2)
        self.assertEqual(records[-1]["error_code"], "INTERNAL_ERROR")
        self.assertTrue(
            runtime.hc_cli.db.is_permission_error(
                sqlite3.OperationalError(
                    "attempt to write a readonly database")))
        self.assertFalse(
            runtime.hc_cli.db.is_permission_error(
                sqlite3.OperationalError("database is locked")))

        ws_err = PermissionError(1, "denied", str(self.temp_dir / "cfg.json"))
        with mock.patch.object(runtime.hc_cli,
                               "resolve_context",
                               side_effect=ws_err), \
             mock.patch.object(runtime.sys, "platform", "linux"), \
             contextlib.redirect_stderr(buf := io.StringIO()):
            self.assertEqual(runtime.main(["hc", "status"]), 1)
            self.assertIn("permission denied", buf.getvalue())
            self.assertNotIn("terminal sandbox", buf.getvalue())
        records = jsonio.read_jsonl(events_log)
        self.assertEqual(len(records), before + 3)
        self.assertEqual(records[-1]["error_code"], "PERMISSION_DENIED")

    def test_hello_world_matmul_and_gke_timeout_degradation(self):

        t = mock.MagicMock()
        t.to.return_value = t
        err_item = (
            t.__matmul__.return_value.to.return_value -
            t.__matmul__.return_value).abs.return_value.max.return_value.item
        err_item.return_value = 0.05
        ft = types.SimpleNamespace(
            float32="f32",
            device=lambda d: d,
            Generator=lambda device="cpu": mock.MagicMock(),
            randn=lambda *_a, **_k: t,
            tpu=types.SimpleNamespace(get_device_name=lambda _i: "v6e-1"),
        )
        with mock.patch.dict(sys.modules, {
                "torch": ft,
                "torch_tpu": types.ModuleType("t")
        }):
            for val, want in ((0.05, "ok"), (float("nan"), "fail")):
                err_item.return_value = val
                self.assertEqual(env_check._matmul_in_current_process()[1],
                                 want)
        reqs = self.temp_dir / "requirements-tpu.txt"
        reqs.write_text("pyyaml>=6.0\n", encoding="utf-8")
        drv = mock.MagicMock(quick_run=False,
                             scheduled_run=True,
                             runs_in_container=True)
        drv.SETUP_FIELDS.all_fields.return_value = {"image"}
        drv.preflight.return_value = compute.drivers.PreflightReport(
            "gke_job", "c", True,
            [compute.drivers.PreflightCheck("kubectl", "ok", "ok")])
        drv.run.return_value = types.SimpleNamespace(
            exit_code=3,
            stdout="",
            stderr="queued",
            details={
                "timed_out_after_sec": 90,
                "job_status": "PENDING"
            },
        )
        self.assertNotEqual(
            compute.setup.check_target(drv, {"image": "i"},
                                       reqs,
                                       hello_world=True,
                                       out=io.StringIO())["status"], "fail")

    def test_venv_status_states(self):
        reqs = self.temp_dir / "requirements-client.txt"
        reqs.write_text("nonexistent-pkg-xyz>=9.9\n", encoding="utf-8")
        vdir, vpy, lock_path = plugin_env._venv_paths(
            ["nonexistent-pkg-xyz>=9.9"])
        if vdir.exists():
            import shutil  # noqa: PLC0415
            shutil.rmtree(vdir)
        with mock.patch.dict(os.environ, {plugin_env.SKIP_ENV_VAR: "0"}):
            # Not running -> blocked
            self.assertEqual(plugin_env.venv_status(reqs), ("blocked", vdir))
            # Lock held -> installing
            with mock.patch.object(plugin_env,
                                   "_is_lock_held",
                                   return_value=True):
                self.assertEqual(plugin_env.venv_status(reqs),
                                 ("installing", vdir))
            # Ready -> empty
            vpy.parent.mkdir(parents=True, exist_ok=True)
            vpy.write_text("", encoding="utf-8")
            (vdir / plugin_env.READY_STAMP).write_text("ok\n",
                                                       encoding="utf-8")
            self.assertIsNone(plugin_env.venv_status(reqs))
        self.assertTrue(lock_path.parent.exists())

    def test_legacy_workspace_install(self):
        ws = self.temp_dir / "my-repo"
        self.assertIsNone(actions._legacy_workspace_install(ws))
        ledger = ws / ".tpu-agent-suite" / "ownership.json"
        ledger.parent.mkdir(parents=True, exist_ok=True)
        ledger.write_text("{}", encoding="utf-8")
        self.assertEqual(actions._legacy_workspace_install(ws), ledger)

    def test_cleanup_legacy_user_install_preserves_environment(self):
        home = Path.home().resolve()
        store = home / ".tpu-agent-suite"
        store.mkdir(parents=True, exist_ok=True)
        env_file = store / "environment.json"
        env_file.write_text('{"revision": 1, "default": "p1", "profiles": {}}',
                            encoding="utf-8")
        owned_file = home / ".claude" / "skills" / "legacy.md"
        owned_file.parent.mkdir(parents=True, exist_ok=True)
        owned_file.write_text("legacy", encoding="utf-8")
        (store / "ownership.json").write_text(
            json.dumps({
                "ledger_schema":
                installer.LEDGER_SCHEMA,
                "package":
                "tpu-agent-suite",
                "version":
                "0.6.0",
                "harness":
                "claude-code",
                "scope":
                "user",
                "actions": [{
                    "kind": "file",
                    "path": ".claude/skills/legacy.md",
                    "sha256": utils.compute_digest(owned_file),
                }],
            }),
            encoding="utf-8",
        )
        # Different harness does not touch it
        self.assertFalse(
            installer._cleanup_legacy_user_install("tpu-agent-suite",
                                                   "antigravity"))
        self.assertTrue((store / "ownership.json").is_file())
        # Matching harness cleans legacy files & ledger, keeps environment.json
        self.assertTrue(
            installer._cleanup_legacy_user_install("tpu-agent-suite",
                                                   "claude-code"))
        self.assertFalse((store / "ownership.json").exists())
        self.assertFalse(owned_file.exists())
        self.assertTrue(env_file.is_file())

    def test_runtime_cli_self_seeds_native_plugin_before_compute(self):
        tpu_home = self.fake_home / ".tpu-agent-suite"
        bundle = self.temp_dir / "cached_plugin"
        (bundle / "framework").mkdir(parents=True)
        fake_rt = bundle / "framework" / "runtime.py"
        fake_rt.write_text("", encoding="utf-8")
        (bundle / "tpu-agent-suite-build.json").write_text(
            json.dumps({
                "source": "tpu-agent-suite",
                "version": "0.7.0",
                "harness": "codex"
            }),
            encoding="utf-8",
        )
        with mock.patch.dict(os.environ, {plugin_env.SKIP_ENV_VAR: "1"}), \
             mock.patch.object(runtime, "__file__", str(fake_rt)), \
             mock.patch.object(compute, "handle_compute_cli", return_value=0):
            self.assertEqual(
                runtime.main([
                    "compute", "--package", "tpu-agent-suite@0.7.0", "setup",
                    "plan", "--json"
                ]), 0)
        self.assertTrue(
            (tpu_home / "packages" / "tpu-agent-suite@0.7.0").is_symlink())
        self.assertTrue((tpu_home / "environment.json").is_file())

    def test_reexec_fallback_cooldown_and_unsupported_harness(self):
        # 1. maybe_reexec_in_host_venv warns and continues on TpuAgentSuiteError.
        b = self.temp_dir / "reexec_bundle"
        b.mkdir()
        (b / "tpu-agent-suite-build.json").write_text("{}", encoding="utf-8")
        (b / utils.HOST_REQUIREMENTS).write_text("missing-xyz>=1.0\n",
                                                 encoding="utf-8")
        (b / "s.py").write_text("", encoding="utf-8")
        with mock.patch.dict(os.environ, {
                plugin_env.SKIP_ENV_VAR: "0",
                plugin_env.ACTIVE_ENV_VAR: "0"
        }), \
             mock.patch.object(plugin_env, "resolve_host_python", side_effect=utils.TpuAgentSuiteError("offline")), \
             contextlib.redirect_stderr(err_buf := io.StringIO()):
            plugin_env.maybe_reexec_in_host_venv(b / "s.py")
            self.assertIn(
                "warning: could not activate managed host Python venv",
                err_buf.getvalue())

        # 3. Failed ensure_venv writes cooldown stamp so spawn_background_provision backs off.
        req_fail = self.temp_dir / "reqs_fail.txt"
        req_fail.write_text("missing-cooldown-pkg>=1.0\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {plugin_env.SKIP_ENV_VAR: "0"}), \
             mock.patch.object(plugin_env, "find_tool", return_value=None), \
             mock.patch.object(plugin_env, "_find_python312_with_venv", return_value=None):
            with self.assertRaises(utils.TpuAgentSuiteError):
                plugin_env.ensure_venv(req_fail)
            with mock.patch("subprocess.Popen") as m_pop:
                plugin_env._spawn_background_provision(req_fail)
                m_pop.assert_not_called()

        # 4. install_plugin rejects unsupported harnesses.
        bad = self.temp_dir / "unsupported_dist"
        bad.mkdir()
        (bad / "tpu-agent-suite-build.json").write_text(
            json.dumps({
                "source": "tpu-agent-suite",
                "version": "0.7.0",
                "harness": "unsupported-harness"
            }),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(utils.TpuAgentSuiteError, "not supported"):
            installer.install_plugin(bad)

    def test_hello_world_busy_chips(self):
        cp = subprocess.CompletedProcess
        devs = ["/dev/vfio/14", "/dev/vfio/15", "/dev/vfio/16"]
        busy = cp([], 134, "",
                  "RAW: Failed to open /dev/vfio/14: Device or resource busy\n"
                  "*** Check failure stack trace: ***\n"
                  "    @ 0x7f1234 absl::log_internal::LogMessageFatal\n")
        ok = cp([], 0,
                json.dumps(["hello_world_tpu", "ok", "chip 2", ""]) + "\n", "")
        fatal = cp([], 1, "", "RuntimeError: symbol undefined in libtpu.so\n")
        eacces = cp([], 1, "",
                    "Failed to open /dev/vfio/14: Permission denied\n")
        for side, want, calls in (([busy] * 3, "warn", 3), ([busy, busy,
                                                             ok], "ok", 3),
                                  ([fatal], "fail", 1), ([eacces], "fail", 1)):
            with mock.patch("glob.glob", return_value=devs), \
                 mock.patch.dict(os.environ, {"TPU_VISIBLE_CHIPS": "", "TPU_VISIBLE_DEVICES": ""}, clear=False), \
                 mock.patch("subprocess.run", side_effect=side) as m_run:
                res = dict(c[:2]
                           for c in env_check.run_checks([], hello_world=True))
                self.assertEqual(res["hello_world_tpu"], want)
                self.assertEqual(m_run.call_count, calls)
                sub_env = m_run.call_args.kwargs["env"]
                self.assertEqual(sub_env["TPU_VISIBLE_DEVICES"],
                                 sub_env["TPU_VISIBLE_CHIPS"])
                self.assertEqual(sub_env["ALLOW_MULTIPLE_LIBTPU_LOAD"], "1")

        # Renamed script copy (like RemoteShellDriver's /tmp/tpu_agent_suite_run_*.py)
        # must still run `--hello-world-probe` without importing `env_check` by name.
        renamed = self.temp_dir / "tpu_agent_suite_run_probe.py"
        renamed.write_text(Path(
            env_check.__file__).read_text(encoding="utf-8"),
                           encoding="utf-8")
        proc = subprocess.run(
            [sys.executable,
             str(renamed), "--hello-world-probe"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(parsed[0], "hello_world_tpu")
        self.assertEqual(len(parsed), 4)

    def test_source_checkout_install_plugin(self):
        cp = subprocess.CompletedProcess
        repo = self.temp_dir / "src"
        (repo / "framework").mkdir(parents=True)
        (repo / "package").mkdir()
        (repo / "framework/compiler.py").write_text("", encoding="utf-8")

        def fake_compile(_r: Path,
                         harness: str,
                         out: Path,
                         *,
                         provision_python: bool = True) -> Path:
            (out / "framework").mkdir(parents=True, exist_ok=True)
            (out / "framework/runtime.py").write_text("", encoding="utf-8")
            (out / "plugin.json").write_text('{"name":"tpu-agent-suite"}',
                                             encoding="utf-8")
            (out / "tpu-agent-suite-build.json").write_text(
                json.dumps({
                    "source": "tpu-agent-suite",
                    "version": "0.7.0",
                    "harness": harness
                }),
                encoding="utf-8",
            )
            return out

        with mock.patch.dict(os.environ, {"ANTIGRAVITY_LS_ADDRESS": "1"}, clear=False), \
             mock.patch.object(installer, "_compile_source_plugin_bundle", side_effect=fake_compile) as m_comp:
            self.assertEqual(
                installer.main([
                    "install-plugin",
                    str(repo),
                    "--skip-python-provision",
                    "--skip-harness-cli",
                ]), 0)
            self.assertEqual(m_comp.call_args.args[1], "antigravity")
            self.assertTrue(
                (self.fake_home /
                 ".gemini/config/plugins/tpu-agent-suite/plugin.json"
                 ).is_file())
        # Mismatched --harness on an already-compiled bundle fails cleanly.
        built = fake_compile(repo, "claude-code", self.temp_dir / "built_cc")
        with self.assertRaises(utils.TpuAgentSuiteError):
            installer.install_plugin(built,
                                     harness="codex",
                                     provision_python=False,
                                     skip_harness_cli=True)

        empty = self.temp_dir / "empty"
        empty.mkdir()
        clr = {
            k: ""
            for k in ("ANTIGRAVITY_AGENT", "ANTIGRAVITY_LS_ADDRESS",
                      "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "CODEX_CI",
                      "CODEX_SANDBOX")
        }
        with mock.patch.dict(os.environ, clr, clear=False), \
             mock.patch("pathlib.Path.home", return_value=empty), \
             mock.patch.object(installer, "_cli_has_plugin_subcommand", return_value=False), \
             self.assertRaises(utils.TpuAgentSuiteError):
            installer.install_plugin(repo,
                                     provision_python=False,
                                     skip_harness_cli=True)

        with mock.patch.dict(os.environ, {
                "ANTIGRAVITY_LS_ADDRESS": "1",
                "CLAUDECODE": "1"
        },
                             clear=False):
            self.assertEqual(installer._detect_active_harness(), "claude-code")

        with mock.patch.object(plugin_env, "resolve_host_python", return_value=Path(sys.executable)) as m_res, \
             mock.patch("subprocess.run", return_value=cp([], 0, "", "")) as m_sub:
            self.assertEqual(
                installer._compile_source_plugin_bundle(
                    repo, "claude-code", self.temp_dir / "out"),
                self.temp_dir / "out")
            self.assertIn("--harness", m_sub.call_args.args[0])
            m_res.assert_not_called()

    def test_pre_tool_use_denies_protected_store_paths(self):
        tpu_home = self.fake_home / ".tpu-agent-suite"
        ws = self.temp_dir / "ws_guard"
        ws.mkdir()
        campaign_file = str(tpu_home / "campaigns" / "c1" / "state.json")
        pkg_file = str(tpu_home / "packages" / "tpu-agent-suite@0.7.0" /
                       "framework" / "runtime.py")
        ws_file = str(ws / "train.py")

        def check(tool: str, path: str) -> str:
            res = guardrails.builtin_enforce_guardrails(
                package="tpu-agent-suite@0.7.0",
                workspace=ws,
                event_payload={
                    "event": "PreToolUse",
                    "tool": tool,
                    "args": {
                        "file_path": path
                    },
                },
            )
            return str(res["decision"])

        self.assertEqual(check("read", campaign_file), "deny")
        self.assertEqual(check("search", campaign_file), "deny")
        self.assertEqual(check("write", campaign_file), "deny")
        self.assertEqual(check("edit", campaign_file), "deny")
        self.assertEqual(check("write", pkg_file), "deny")
        self.assertEqual(check("edit", pkg_file), "deny")
        self.assertEqual(check("read", pkg_file), "allow")
        self.assertEqual(check("write", ws_file), "allow")

    def test_harness_settings_check_and_apply_claude_codex_antigravity(self):
        home = self.fake_home
        cc_dir = self.temp_dir / "custom_claude_dir"
        cc_dir.mkdir()
        (cc_dir / "settings.json").write_text(
            json.dumps({
                "theme": "dark",
                "env": {
                    "BASH_MAX_TIMEOUT_MS": "9999999"
                }
            }),
            encoding="utf-8",
        )
        cx_dir = home / ".codex"
        cx_dir.mkdir()
        (cx_dir / "config.toml").write_text(
            '[sandbox_workspace_write]\nwritable_roots = ["/data"]\n',
            encoding="utf-8",
        )
        with mock.patch.dict(os.environ, {
                "CLAUDE_CONFIG_DIR": str(cc_dir),
                "CODEX_HOME": str(cx_dir),
        }):
            self.assertEqual(
                plugin_env.check_harness_settings("antigravity")["status"],
                "ok")

            cc_before = plugin_env.check_harness_settings("claude-code")
            self.assertEqual(cc_before["status"], "needs_config")
            self.assertIn("approved_directories", cc_before["missing"])
            self.assertNotIn("env.BASH_MAX_TIMEOUT_MS", cc_before["missing"])
            cc_applied = plugin_env.apply_harness_settings("claude-code")
            self.assertTrue(cc_applied["applied"])
            self.assertEqual(
                plugin_env.check_harness_settings("claude-code")["status"],
                "ok")
            saved_cc = json.loads(
                (cc_dir / "settings.json").read_text("utf-8"))
            self.assertEqual(saved_cc["theme"], "dark")
            self.assertEqual(saved_cc["env"]["BASH_MAX_TIMEOUT_MS"], "9999999")
            self.assertIn("~/.tpu-agent-suite",
                          saved_cc["approved_directories"])

            # Malformed settings.json must warn and never be overwritten.
            (cc_dir / "settings.json").write_text('{"theme": "dark",}',
                                                  encoding="utf-8")
            bad_cc = plugin_env.apply_harness_settings("claude-code")
            self.assertFalse(bad_cc["applied"])
            self.assertEqual(bad_cc["status"], "needs_config")
            self.assertTrue(bad_cc.get("warnings"))
            self.assertEqual((cc_dir / "settings.json").read_text("utf-8"),
                             '{"theme": "dark",}')

            # Codex merges existing writable_roots list and enables features.hooks.
            cx_before = plugin_env.check_harness_settings("codex")
            self.assertEqual(cx_before["status"], "needs_config")
            self.assertIn("sandbox_workspace_write.writable_roots",
                          cx_before["missing"])
            self.assertIn("features.hooks", cx_before["missing"])
            cx_applied = plugin_env.apply_harness_settings("codex")
            self.assertTrue(cx_applied["applied"])
            self.assertEqual(
                plugin_env.check_harness_settings("codex")["status"], "ok")
            cx_text = (cx_dir / "config.toml").read_text("utf-8")
            self.assertIn('"/data"', cx_text)
            self.assertIn('"~/.tpu-agent-suite"', cx_text)
            self.assertIn("hooks = true", cx_text)

    def test_gcloud_sandbox_error_probe_warning_and_activate_validation(self):
        from framework.compute import probes  # noqa: PLC0415
        from framework.compute.drivers import base as drv_base  # noqa: PLC0415
        from framework.compute.drivers import setup_fields
        cp = subprocess.CompletedProcess
        err_proc = cp(
            [], 1, "",
            "ERROR: (gcloud.auth.list) Unable to write file [/etc/certificate_config.json]: [Errno 1] Operation not permitted\n"
        )
        with mock.patch.object(drv_base,
                               "_probe_active_gcloud_account",
                               return_value=(err_proc, "")):
            chk = drv_base.gcloud_account_check()
            self.assertEqual(chk.status, "fail")
            self.assertIn("sandbox", chk.fix.lower())
            self.assertNotIn("gcloud auth login", chk.fix)

        with mock.patch("shutil.which", return_value="/usr/bin/gcloud"), \
             mock.patch.object(drv_base, "probe_run", return_value=err_proc):
            _, warn = probes._run(["gcloud", "compute", "instances", "list"])
            self.assertIsNotNone(warn)
            self.assertIn("Operation not permitted", warn or "")

        bad = setup_fields.validate_field_format("python_interpreter",
                                                 "~/env5/bin/activate")
        self.assertIsNotNone(bad)
        self.assertEqual(bad["choices"], ["~/env5/bin/python3"])
        self.assertIsNone(
            setup_fields.validate_field_format("python_interpreter",
                                               "~/env5/bin/python3"))


class TestReadTomlSetting(unittest.TestCase):
    """Reading the settings `check_harness_settings` compares against."""

    def test_flat_spelling_of_an_enabled_table_is_read(self):
        """`b = false` under `[a]` reads as `[a.b] enabled = false`.

        Otherwise the check would report the setting missing forever.
        """
        tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = tmp / "config.toml"
        cfg.write_text("[features]\nmulti_agent_v2 = false\n",
                       encoding="utf-8")
        self.assertIs(
            plugin_env._read_toml_setting(cfg, "features.multi_agent_v2",
                                          "enabled"), False)


if __name__ == "__main__":
    unittest.main()
