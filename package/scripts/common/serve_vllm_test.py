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
"""Tests for serve_vllm.sh's vLLM timeout and LIBTPU_INIT_ARGS defaults,
its patch list, and its multi-host leader/worker split.

The script runs for real, against a stub `python3`, `vllm` and `ray` beside
it: the stub vLLM writes the arguments and environment it was started with
to a file, and the stub Ray each call it gets.
"""

import contextlib
import json
import os
import pathlib
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oom_signatures  # noqa: E402  # pylint: disable=wrong-import-position

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "serve_vllm.sh")
TIMEOUT_ENVS = ("VLLM_ENGINE_READY_TIMEOUT_S",
                "VLLM_ENGINE_ITERATION_TIMEOUT_S",
                "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS",
                "VLLM_HTTP_TIMEOUT_KEEP_ALIVE")
LLO_ENVS = ("LIBTPU_INIT_ARGS", "VLLM_PROFILE_LLO")
PROFILER_ENVS = ("USE_PHASED_PROFILER", "PYTHON_TRACER_LEVEL",
                 "VLLM_PROFILE_MAX_ITERATIONS")
CACHE_ENVS = ("VLLM_CACHE_ROOT",
              "TORCH_TPU_INTERNAL_TIER3_COMPILATION_CACHE_ROOT",
              "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT")
LLO_ON = "--xla_xprof_register_llo_debug_info=true"

# Answers every `-c` probe serve_vllm.sh makes as the build in
# STUB_HAS_DIST_FLAG would, and idles as the profile file server.
STUB_PYTHON = """#!/bin/bash
case "$*" in
  *profile_files_server*) [ -n "$STUB_REAL_FILES_PY" ] && exec "$STUB_REAL_FILES_PY" "$@"; exec sleep 30 ;;
  *server_env.json*) [ -n "$STUB_REAL_PY" ] && exec "$STUB_REAL_PY" "$@"; exit 0 ;;
  *EngineArgs*)
    echo x >> "$STUB_OUT.imports"; fields=model
    [ "$STUB_HAS_DIST_FLAG" = 1 ] && fields+=" distributed_timeout_seconds"
    [ -z "$STUB_OLD_ENGINE" ] && fields+=" enable_ep_weight_filter"
    echo "$fields" ;;
  *vllm_torchtpu*) [ -n "$STUB_PATCH_PKG" ] && echo "VLLM_TORCHTPU_PKG=$STUB_PATCH_PKG"; exit 0 ;;
  *"- host_barrier"*) [ -n "$STUB_REAL_PY" ] && exec "$STUB_REAL_PY" "$@"; exit 0 ;;
  *"- worker-0.svc"*) echo "2002:db8::1" ;;
  *"- dp-loopback"*) echo "${STUB_LOOPBACK:-127.0.0.1}" ;;
  *) exit 0 ;;
esac
"""
STUB_VLLM = """#!/bin/bash
{
  for arg in "$@"; do printf 'ARG %s\\n' "$arg"; done
  env | grep -E '^(VLLM_(ENGINE|EXECUTE|HTTP_TIMEOUT_KEEP_ALIVE|CACHE_ROOT=)|TORCH_TPU_(INTERNAL_)?TIER3_COMPILATION_CACHE_ROOT=|LIBTPU_INIT_ARGS=|RAY_ADDRESS=|USE_PHASED_PROFILER=|PYTHON_TRACER_LEVEL=|TORCH_TPU_(SLICEBUILDER_ADDRESSES|DP_MASTER_PORT)=)' | sed 's/^/ENV /'
} > "$STUB_OUT"
[ -z "$STUB_VLLM_SAY" ] || printf '%s\n' "$STUB_VLLM_SAY"
[ -z "$STUB_VLLM_DEAF" ] || trap '' TERM
if [ -n "$STUB_VLLM_TICK" ]; then
  i=0
  while [ "$i" -lt "$STUB_VLLM_TICK" ]; do
    echo "tick $i"
    sleep 1
    i=$((i + 1))
  done
  exit 0
fi
[ -z "$STUB_VLLM_SLEEP" ] || exec sleep "$STUB_VLLM_SLEEP"
"""
# Logs each patch it is given, and fails the one named in STUB_BAD_PATCH as
# apply_vllm_patch.sh does a patch cut from another plugin revision.
STUB_APPLIER = """#!/bin/bash
echo "$1" >> "$STUB_APPLIED"
[ "$1" = "$STUB_BAD_PATCH" ] && exit 4
exit 0
"""
# Records each call, answers `status` with RAY_STATUS_TPUS chips, and in
# `start --block` exits with RAY_BLOCK_EXIT (default 0).
STUB_RAY = """#!/bin/bash
echo "RAY $*" >> "$STUB_RAY_OUT"
case "$*" in
  status*) echo " 0.0/${RAY_STATUS_TPUS:-8}.0 TPU" ;;
  *--block*) exit "${RAY_BLOCK_EXIT:-0}" ;;
esac
"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServeVllmTimeoutsTest(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        bin_dir = os.path.join(self.dir, "bin")
        os.makedirs(bin_dir)
        for name, text in (("python3", STUB_PYTHON), ("vllm", STUB_VLLM),
                           ("ray", STUB_RAY)):
            path = os.path.join(bin_dir, name)
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            os.chmod(path, 0o755)
        self.python = os.path.join(bin_dir, "python3")
        self.out = os.path.join(self.dir, "vllm.out")
        self.ray_out = os.path.join(self.dir, "ray.out")

    def _run(self, *args, has_dist_flag=True, script=SCRIPT, **env):
        """Run the script; return (returncode, vllm args, vllm env, ray calls, stderr)."""
        for p in (self.out, self.ray_out):
            if os.path.exists(p):
                os.remove(p)
        full_env = {
            k: v
            for k, v in os.environ.items()
            if k not in TIMEOUT_ENVS + LLO_ENVS + PROFILER_ENVS +
            CACHE_ENVS and k != "VLLM_DISTRIBUTED_TIMEOUT_S"
            and not k.startswith(("TPU_", "RAY_", "TORCH_TPU_"))
        }
        full_env.update({
            "TPU_AGENT_SUITE_PYTHON": self.python,
            "VLLM_PROFILE_DIR": os.path.join(self.dir, "profile"),
            "VLLM_PROFILE_FILES_PORT": str(_free_port()),
            "STUB_OUT": self.out,
            "STUB_RAY_OUT": self.ray_out,
            "STUB_HAS_DIST_FLAG": "1" if has_dist_flag else "0",
            **env,
        })
        proc = subprocess.run(["bash", script, "/model", *args],
                              cwd=self.dir,
                              env=full_env,
                              capture_output=True,
                              text=True,
                              timeout=60,
                              check=False)
        lines = (pathlib.Path(self.out).read_text(
            encoding="utf-8").splitlines() if os.path.exists(self.out) else [])
        ray_lines = (pathlib.Path(self.ray_out).read_text(
            encoding="utf-8").splitlines()
                     if os.path.exists(self.ray_out) else [])
        argv = [line[4:] for line in lines if line.startswith("ARG ")]
        envs = dict(line[4:].split("=", 1) for line in lines
                    if line.startswith("ENV "))
        return proc.returncode, argv, envs, [line[4:] for line in ray_lines
                                             ], proc.stderr

    def _serve(self, *args, has_dist_flag=True, script=SCRIPT, rc=0, **env):
        """Run the script; return (vllm args, vllm env we set, stderr)."""
        code, argv, envs, _, stderr = self._run(*args,
                                                has_dist_flag=has_dist_flag,
                                                script=script,
                                                **env)
        self.assertEqual(code, rc, stderr)
        if rc:
            return None, None, stderr
        return argv, envs, stderr

    def test_each_rank_reads_its_own_experts_only(self):
        ep, own = "--enable-expert-parallel", "--enable-ep-weight-filter"
        for args, want in (
            ((ep, "--port", "8000"), 1), ((ep, own), 1),
            ((ep, "--no-enable-ep-weight-filter"), 0),
            ((ep, "--enable-eplb"), 0),
            ((ep, "--expert-placement-strategy", "round_robin"), 0),
            (("--port", "8000"), 0),
        ):  # yapf: disable
            with self.subTest(args=args):
                argv, _, _ = self._serve(*args)
                self.assertEqual(argv.count(own), want)
        self.assertNotIn(own, self._serve(ep, TPU_EXPERT_PLACEMENT="p")[0])
        self.assertNotIn(own, self._serve(ep, STUB_OLD_ENGINE="1")[0])
        # Both optional flags are looked up in one import of vLLM.
        os.remove(f"{self.out}.imports")
        self.assertIn("--distributed-timeout-seconds", self._serve(ep)[0])
        self.assertEqual(
            pathlib.Path(f"{self.out}.imports").read_text(encoding="utf-8"),
            "x\n")

    def test_defaults_are_tpu_sized(self):
        argv, envs, stderr = self._serve("--port",
                                         "8000",
                                         STUB_REAL_PY=sys.executable,
                                         XLA_FLAGS="--xla_test=1")
        env_json = json.loads(
            pathlib.Path(self.dir, "profile",
                         "server_env.json").read_text(encoding="utf-8"))
        self.assertEqual(env_json["python_version"], platform.python_version())
        self.assertEqual(env_json["libtpu_init_args"], LLO_ON)
        self.assertEqual(env_json["xla_flags"], "--xla_test=1")
        self.assertIn("engine_version", env_json)
        self.assertEqual(
            envs, {
                "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
                "VLLM_ENGINE_ITERATION_TIMEOUT_S": "1800",
                "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "1800",
                "VLLM_HTTP_TIMEOUT_KEEP_ALIVE": "120",
                "LIBTPU_INIT_ARGS": LLO_ON,
                "USE_PHASED_PROFILER": "true",
                "PYTHON_TRACER_LEVEL": "0",
            })
        self.assertEqual(argv[:4], ["serve", "/model", "--port", "8000"])
        i = argv.index("--distributed-timeout-seconds")
        # The first collective waits for the slowest rank's weight load.
        self.assertEqual(argv[i + 1], envs["VLLM_ENGINE_READY_TIMEOUT_S"])
        p = argv.index("--profiler-config")
        self.assertEqual(
            json.loads(argv[p + 1]), {
                "profiler": "torch",
                "torch_profiler_dir": os.path.join(self.dir, "profile"),
                "max_iterations": 5,
                "ignore_frontend": True,
            })
        self.assertIn("serve_vllm: timeouts engine_ready=3600s", stderr)
        # No stall watch asked for: no copy of the server's output on disk.
        self.assertFalse(os.path.exists(f"{self.dir}/profile.serve.log"))
        self.assertIn("http_keep_alive=120s", stderr)
        self.assertIn("USE_PHASED_PROFILER=true", stderr)
        self.assertIn("max_iterations=5", stderr)

    def test_caller_values_are_kept(self):
        argv, envs, stderr = self._serve(VLLM_ENGINE_READY_TIMEOUT_S="9600",
                                         VLLM_HTTP_TIMEOUT_KEEP_ALIVE="300",
                                         VLLM_DISTRIBUTED_TIMEOUT_S="2400",
                                         USE_PHASED_PROFILER="false",
                                         PYTHON_TRACER_LEVEL="1")
        self.assertEqual(envs["VLLM_ENGINE_READY_TIMEOUT_S"], "9600")
        self.assertEqual(envs["VLLM_ENGINE_ITERATION_TIMEOUT_S"], "1800")
        self.assertEqual(envs["VLLM_HTTP_TIMEOUT_KEEP_ALIVE"], "300")
        self.assertIn("http_keep_alive=300s", stderr)
        self.assertEqual(envs["USE_PHASED_PROFILER"], "false")
        self.assertEqual(envs["PYTHON_TRACER_LEVEL"], "1")
        i = argv.index("--distributed-timeout-seconds")
        self.assertEqual(argv[i + 1], "2400")
        p = argv.index("--profiler-config")
        self.assertNotIn("max_iterations", json.loads(argv[p + 1]))
        argv, _, _ = self._serve(USE_PHASED_PROFILER="false",
                                 VLLM_PROFILE_MAX_ITERATIONS="15")
        p = argv.index("--profiler-config")
        self.assertEqual(json.loads(argv[p + 1])["max_iterations"], 15)

    def test_caller_flag_is_not_duplicated(self):
        for flag in (["--distributed-timeout-seconds",
                      "600"], ["--distributed-timeout-seconds=600"]):
            with self.subTest(flag=flag):
                argv, _, _ = self._serve(*flag)
                self.assertEqual(
                    sum(
                        a.startswith("--distributed-timeout-seconds")
                        for a in argv), 1)
                self.assertNotIn("3600", argv)
                self.assertIn("600", " ".join(argv))

    def test_distributed_timeout_follows_engine_ready_timeout(self):
        argv, _, _ = self._serve(VLLM_ENGINE_READY_TIMEOUT_S="5400")
        idx = argv.index("--distributed-timeout-seconds")
        self.assertEqual(argv[idx + 1], "5400")

    def test_flag_left_out_where_vllm_lacks_it(self):
        argv, envs, _ = self._serve(has_dist_flag=False)
        self.assertNotIn("--distributed-timeout-seconds", argv)
        self.assertEqual(envs["VLLM_ENGINE_READY_TIMEOUT_S"], "3600")

    def test_a_shell_is_not_taken_for_the_python(self):
        """TPU_AGENT_SUITE_PYTHON=bash: python3 answers the probes instead.

        A recipe submitted with `--interpreter bash` got bash as its Python.
        Every `-c` probe then failed, so the server came up without its
        profiler or its distributed timeout.
        """
        path = os.path.dirname(self.python) + os.pathsep + os.environ["PATH"]
        argv, _, _ = self._serve(TPU_AGENT_SUITE_PYTHON="bash", PATH=path)
        self.assertIn("--profiler-config", argv)
        self.assertIn("--distributed-timeout-seconds", argv)

    def test_a_start_that_prints_nothing_ends_as_transient(self):
        """Weights through a dying mount: no shard for minutes, then nothing;
        the start ends with the line the sweep restarts elsewhere on."""
        stall = {"VLLM_START_STALL_S": "2", "VLLM_START_STALL_POLL_S": "1"}
        started = time.monotonic()
        code, _, _, _, stderr = self._run(STUB_VLLM_SAY="Loading shards 8/141",
                                          STUB_VLLM_SLEEP="40",
                                          **stall)
        self.assertNotEqual(code, 0)
        self.assertLess(time.monotonic() - started, 30)
        self.assertIn("Loading shards 8/141", stderr)
        self.assertIn("serve_vllm: start stalled", stderr)
        self.assertEqual(
            oom_signatures.classify(stderr).signature, "start_stalled")
        # One that does not stop when asked is killed.
        started = time.monotonic()
        code, _, _, _, stderr = self._run(STUB_VLLM_SLEEP="40",
                                          STUB_VLLM_DEAF="1",
                                          **stall)
        self.assertNotEqual(code, 0)
        self.assertLess(time.monotonic() - started, 30)
        # One that serves or keeps printing is left alone.
        for env in ({
                "STUB_VLLM_SAY": "INFO: Application startup complete.",
                "STUB_VLLM_SLEEP": "4"
        }, {
                "STUB_VLLM_TICK": "4"
        }):
            with self.subTest(env=env):
                code, _, _, _, stderr = self._run(**env, **stall)
                self.assertEqual(code, 0, stderr)
                self.assertNotIn("start stalled", stderr)

    def test_llo_flag_is_appended_to_caller_args(self):
        _, envs, stderr = self._serve(LIBTPU_INIT_ARGS="--xla_foo=1")
        self.assertEqual(envs["LIBTPU_INIT_ARGS"], "--xla_foo=1 " + LLO_ON)
        self.assertIn("serve_vllm: LLO debug info on", stderr)

    def test_caller_llo_value_is_kept(self):
        for args in ("--xla_xprof_register_llo_debug_info=false",
                     "--xla_foo=1 --xla_xprof_register_llo_debug_info",
                     "--xla_xprof_register_llo_debug_info=true --xla_foo=1"):
            with self.subTest(args=args):
                _, envs, stderr = self._serve(LIBTPU_INIT_ARGS=args)
                self.assertEqual(envs["LIBTPU_INIT_ARGS"], args)
                self.assertIn("keeping the caller's", stderr)

    def test_llo_off_leaves_libtpu_args_alone(self):
        _, envs, _ = self._serve(VLLM_PROFILE_LLO="0")
        self.assertNotIn("LIBTPU_INIT_ARGS", envs)
        _, envs, _ = self._serve(VLLM_PROFILE_LLO="0",
                                 LIBTPU_INIT_ARGS="--xla_foo=1")
        self.assertEqual(envs["LIBTPU_INIT_ARGS"], "--xla_foo=1")

    def test_caller_profiler_config_is_not_overridden(self):
        argv, envs, stderr = self._serve(
            "--profiler-config.profiler=torch",
            "--profiler-config.torch_profiler_dir=/custom",
            "--data-parallel-address", "worker-0.svc")
        self.assertNotIn("--profiler-config", argv)
        self.assertNotIn("USE_PHASED_PROFILER", envs)
        self.assertEqual(envs["PYTHON_TRACER_LEVEL"], "0")
        self.assertEqual(argv[argv.index("--data-parallel-address") + 1],
                         "2002:db8::1")
        self.assertIn("keeping the caller's --profiler-config", stderr)

    def _with_applier(self, *patches):
        """A job's layout: the script, the applier beside it, the list."""
        script = os.path.join(self.dir, "serve_vllm.sh")
        shutil.copy(SCRIPT, script)
        with open(os.path.join(self.dir, "apply_vllm_patch.sh"),
                  "w",
                  encoding="utf-8") as f:
            f.write(STUB_APPLIER)
        if patches:
            with open(os.path.join(self.dir, "vllm_patches.txt"),
                      "w",
                      encoding="utf-8") as f:
                f.write("".join(n + "\n" for n in patches))
        return script

    def _applied(self):
        path = os.path.join(self.dir, "applied")
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as f:
            return f.read().splitlines()

    def test_no_list_applies_nothing(self):
        self._serve(script=self._with_applier(),
                    STUB_APPLIED=os.path.join(self.dir, "applied"))
        self.assertEqual(self._applied(), [])

    def test_patches_apply_in_order_before_vllm(self):
        script = self._with_applier("01-rpa.patch", "02-gate.py")
        argv, _, stderr = self._serve(script=script,
                                      STUB_APPLIED=os.path.join(
                                          self.dir, "applied"))
        self.assertEqual(self._applied(), ["01-rpa.patch", "02-gate.py"])
        self.assertEqual(argv[:2], ["serve", "/model"])
        self.assertIn("serve_vllm: applied 2 patch(es)", stderr)

    def test_a_patch_that_does_not_apply_fails_the_server(self):
        script = self._with_applier("01-rpa.patch", "02-gate.py",
                                    "03-late.patch")
        _, _, stderr = self._serve(script=script,
                                   rc=4,
                                   STUB_APPLIED=os.path.join(
                                       self.dir, "applied"),
                                   STUB_BAD_PATCH="02-gate.py")
        self.assertEqual(self._applied(), ["01-rpa.patch", "02-gate.py"])
        self.assertIn("serve_vllm: patch does not apply: 02-gate.py", stderr)
        self.assertFalse(os.path.exists(self.out))

    def test_single_host_data_parallel_pins_slicebuilder_and_master_ports(
            self):
        _, envs, stderr = self._serve("--tensor-parallel-size", "2",
                                      "--data-parallel-size", "4")
        self.assertEqual(envs["TORCH_TPU_SLICEBUILDER_ADDRESSES"],
                         ",".join(f"localhost:{9200 + r}" for r in range(8)))
        self.assertEqual(envs["TORCH_TPU_DP_MASTER_PORT"], "9210")
        self.assertIn("single-host data parallel (8 ranks)", stderr)
        self.assertNotIn("default pinned ports exceed 9299", stderr)
        # Every port (including the DP master port) fits inside 8080-9299.
        all_ports = [
            int(a.rsplit(":", 1)[1])
            for a in envs["TORCH_TPU_SLICEBUILDER_ADDRESSES"].split(",")
        ] + [int(envs["TORCH_TPU_DP_MASTER_PORT"])]
        self.assertTrue(all(8080 <= p <= 9299 for p in all_ports))
        # The = and short spellings, and a caller base (with leading zero to
        # verify 10# decimal parsing, and > 9299 without emitting the default
        # base warning).
        _, envs, stderr = self._serve("-tp=2",
                                      "--data-parallel-size=4",
                                      TPU_SINGLEHOST_DP_PORT_BASE="029000")
        self.assertEqual(envs["TORCH_TPU_SLICEBUILDER_ADDRESSES"],
                         ",".join(f"localhost:{29000 + r}" for r in range(8)))
        self.assertEqual(envs["TORCH_TPU_DP_MASTER_PORT"], "29010")
        self.assertNotIn("default pinned ports exceed 9299", stderr)
        # No --tensor-parallel-size: one rank per replica.
        _, envs, _ = self._serve("-dp", "2")
        self.assertEqual(envs["TORCH_TPU_SLICEBUILDER_ADDRESSES"],
                         "localhost:9200,localhost:9201")
        self.assertEqual(envs["TORCH_TPU_DP_MASTER_PORT"], "9204")
        # Pipeline and prefill-context parallelism multiply into rank count.
        _, envs, _ = self._serve("-dp", "2", "-pp", "2", "-pcp=2")
        self.assertEqual(envs["TORCH_TPU_SLICEBUILDER_ADDRESSES"],
                         ",".join(f"localhost:{9200 + r}" for r in range(8)))
        self.assertEqual(envs["TORCH_TPU_DP_MASTER_PORT"], "9210")
        # --data-parallel-size-local equal to --data-parallel-size still pins.
        _, envs, _ = self._serve("-dp", "4", "--data-parallel-size-local", "4")
        self.assertEqual(envs["TORCH_TPU_SLICEBUILDER_ADDRESSES"],
                         ",".join(f"localhost:{9200 + r}" for r in range(4)))
        self.assertEqual(envs["TORCH_TPU_DP_MASTER_PORT"], "9206")
        # Leading zeros (e.g. -tp 08) are parsed as decimal, not octal; when
        # the default 9200 base exceeds 9299 (128 ranks -> 9330), warn on
        # stderr without skipping pinning.
        _, envs, stderr = self._serve("-dp", "16", "-tp", "08")
        self.assertEqual(envs["TORCH_TPU_SLICEBUILDER_ADDRESSES"],
                         ",".join(f"localhost:{9200 + r}" for r in range(128)))
        self.assertEqual(envs["TORCH_TPU_DP_MASTER_PORT"], "9330")
        self.assertIn("default pinned ports exceed 9299", stderr)

    def test_ipv6_only_loopback_sets_data_parallel_address(self):
        """The ranks met at 127.0.0.1 and hung for 30 minutes."""
        dp = ("--tensor-parallel-size", "2", "--data-parallel-size", "4")
        long, svc = "--data-parallel-address", "2002:db8::1"

        argv, _, _ = self._serve(*dp)
        self.assertNotIn(long, argv)  # IPv4 loopback: untouched

        # The loopback, the caller's variable or flag (space or `=`), and the
        # leader of several hosts: each address is passed once.
        hosts = {
            "TPU_NUM_HOSTS": "2",
            "TPU_WORKER_ID": "1",
            "TPU_HEAD_HOST": "worker-0.svc",
            "TPU_MULTIHOST_BACKEND": "mp",
        }
        for flags, given, want in (
            ((), {"VLLM_DP_MASTER_IP": "::1"}, [long, "::1"]),
            ((long, "worker-0.svc"), {"STUB_LOOPBACK": "::1"}, [long, svc]),
            ((f"{long}=::1",), {}, [f"{long}=::1"]),
            ((), hosts, [long, svc]),
            ((), {"STUB_LOOPBACK": "::1"}, [long, "::1"]),
        ):  # yapf: disable
            with self.subTest(flags=flags, given=given):
                argv, _, _ = self._serve(*dp, *flags, **given)
                at = [
                    i for i, x in enumerate(argv) if x.split("=", 1)[0] == long
                ]
                self.assertEqual([argv[i:i + len(want)] for i in at], [want])

        # One rank, or the caller's own IPv4 address: nothing is added.
        argv, _, _ = self._serve("--tensor-parallel-size",
                                 "2",
                                 STUB_LOOPBACK="::1")
        self.assertNotIn(long, argv)
        argv, _, _ = self._serve(*dp, f"{long}=10.0.0.1", STUB_LOOPBACK="::1")
        self.assertEqual(
            [x for x in argv if x.split("=", 1)[0] == long],
            [f"{long}=10.0.0.1"],
        )

    def test_ports_are_pinned_only_for_single_host_data_parallel(self):
        pinned = ("TORCH_TPU_SLICEBUILDER_ADDRESSES",
                  "TORCH_TPU_DP_MASTER_PORT")
        for name, args, env in (
            ("no data parallel", ("--tensor-parallel-size", "8"), {}),
            ("dp 1", ("--data-parallel-size", "1"), {}),
            ("turned off", ("--data-parallel-size", "4"), {
                "TPU_SINGLEHOST_DP_PORT_BASE": "0"
            }),
            ("multi-host", ("--data-parallel-size", "4"), {
                "TPU_NUM_HOSTS": "2",
                "TPU_WORKER_ID": "1",
                "TPU_HEAD_HOST": "127.0.0.1",
                "TPU_MULTIHOST_BACKEND": "mp"
            }),
            ("-n > 1 without TPU_NUM_HOSTS", ("-dp", "4", "-n", "2"), {}),
            ("dp-local < dp without TPU_NUM_HOSTS",
             ("-dp", "4", "--data-parallel-size-local", "2"), {}),
            ("port base overflow", ("-dp", "4"), {
                "TPU_SINGLEHOST_DP_PORT_BASE": "65530"
            }),
        ):
            with self.subTest(name):
                _, envs, stderr = self._serve(*args, **env)
                for var in pinned:
                    self.assertNotIn(var, envs)
                self.assertNotIn("single-host data parallel", stderr)
                self.assertNotIn("integer expression expected", stderr)
                if name == "port base overflow":
                    self.assertIn("exceeds 65535; skipping port pinning",
                                  stderr)
        # What the caller set is kept, each on its own.
        _, envs, _ = self._serve(
            "--data-parallel-size",
            "2",
            TORCH_TPU_SLICEBUILDER_ADDRESSES="localhost:8100,localhost:8101")
        self.assertEqual(envs["TORCH_TPU_SLICEBUILDER_ADDRESSES"],
                         "localhost:8100,localhost:8101")
        self.assertEqual(envs["TORCH_TPU_DP_MASTER_PORT"], "9204")
        _, envs, _ = self._serve("--data-parallel-size",
                                 "2",
                                 TORCH_TPU_DP_MASTER_PORT="8200")
        self.assertEqual(envs["TORCH_TPU_DP_MASTER_PORT"], "8200")
        self.assertEqual(envs["TORCH_TPU_SLICEBUILDER_ADDRESSES"],
                         "localhost:9200,localhost:9201")

    def test_multihost_leader_and_worker(self):

        def host(worker: int, *extra: str, **env):
            return self._run("--port",
                             "8000",
                             *extra,
                             TPU_NUM_HOSTS="2",
                             TPU_CHIPS_PER_HOST="4",
                             TPU_WORKER_ID=str(worker),
                             TPU_HEAD_HOST="127.0.0.1",
                             TPU_MULTIHOST_JOIN_TIMEOUT_S="0",
                             **env)[:4]

        code, argv, envs, ray = host(0)
        self.assertEqual(
            (code, argv[:2], envs["RAY_ADDRESS"], ray[0], ray[-1]),
            (0, ["serve", "/model"], "127.0.0.1:6379",
             "start --head --port=6379", "stop --force"))
        self.assertEqual(host(0, RAY_STATUS_TPUS="4")[:2], (1, []))

        with socket.socket() as head:
            head.bind(("127.0.0.1", 0))
            head.listen()
            port = head.getsockname()[1]
            code, argv, _, ray = host(1, TPU_MULTIHOST_RAY_PORT=str(port))
            crashed = host(1,
                           TPU_MULTIHOST_RAY_PORT=str(port),
                           RAY_BLOCK_EXIT="1")[0]
        self.assertEqual(
            (code, crashed, argv, ray),
            (0, 1, [], [f"start --address=127.0.0.1:{port} --block"]))
        self.assertEqual(
            host(0, "--data-parallel-size", "3",
                 TPU_MULTIHOST_BACKEND="mp")[0], 2)

        for worker in (0, 1):
            code, argv, _, ray = host(worker, TPU_MULTIHOST_BACKEND="mp")
            self.assertEqual((code, ray, "--headless" in argv),
                             (0, [], worker == 1))
            i = argv.index("--nnodes")
            self.assertEqual(argv[i:i + 4],
                             ["--nnodes", "2", "--node-rank",
                              str(worker)])
            code, argv, _, ray = host(worker,
                                      "--data-parallel-size",
                                      "8",
                                      "--api-server-count",
                                      "4",
                                      TPU_MULTIHOST_BACKEND="mp")
            self.assertEqual(
                (code, "--nnodes" in argv, "--headless"
                 in argv, "--data-parallel-start-rank" in argv, argv[-3:]
                 == ["--api-server-count", "0", "--headless"]),
                (0, False, worker == 1, worker == 1, worker == 1))
            i = argv.index("--data-parallel-size-local")
            self.assertEqual(argv[i:i + 4], [
                "--data-parallel-size-local", "4", "--data-parallel-address",
                "127.0.0.1"
            ])

    def _hosts(self, count, **env):
        """start(host): the server script on that host, and what it wrote."""
        port = _free_port()

        def start(host: int, **more):
            folder = pathlib.Path(self.dir, f"host{host}-{port}")
            folder.mkdir()
            with open(folder / "log", "w", encoding="utf-8") as log:
                proc = subprocess.Popen(
                    ["bash", SCRIPT, "/model", "-dp", "6"],
                    cwd=folder,
                    stdout=log,
                    stderr=log,
                    start_new_session=True,
                    env={
                        "PATH": os.environ["PATH"],
                        "HOME": self.dir,
                        "TPU_AGENT_SUITE_PYTHON": self.python,
                        "VLLM_PROFILE_FILES_PORT": str(_free_port()),
                        "STUB_OUT": str(folder / "vllm"),
                        "STUB_REAL_PY": sys.executable,
                        "TPU_NUM_HOSTS": str(count),
                        "TPU_WORKER_ID": str(host),
                        "TPU_HEAD_HOST": "127.0.0.1",
                        "TPU_MULTIHOST_BACKEND": "mp",
                        "TPU_MULTIHOST_GATE_PORT": str(port),
                        **env,
                        **more
                    })

            def end():
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()

            self.addCleanup(end)
            return proc, folder

        start.port = port
        return start

    def _until(self, folder, words):
        """The log of a host, once it has `words`."""
        deadline = time.monotonic() + 20
        while words not in (text := (folder / "log").read_text("utf-8")):
            self.assertLess(time.monotonic(), deadline, text)
            time.sleep(0.05)
        return text

    def test_no_host_starts_before_all_have_their_weights(self):
        """Recorded: one host staged 25 minutes before the other, and its
        engines gave up on the data-parallel rendezvous."""
        heads = ["127.0.0.1"]
        with contextlib.suppress(OSError), socket.socket(socket.AF_INET6) as s:
            s.bind(("::1", 0))
            heads += ["::1", "[::1]"]
        for head in heads:
            for last in (0, 2):
                with self.subTest(head=head, last=last):
                    start = self._hosts(3, TPU_HEAD_HOST=head)
                    early = [start(h) for h in range(3) if h != last]
                    for proc, folder in early:
                        self._until(folder, "weights staged; waiting for")
                    if last:  # another program is not a host
                        for text in (b"GET / HTTP", b"0\n", b"7\n"):
                            with socket.create_connection(
                                (head.strip("[]"), start.port)) as conn:
                                conn.sendall(text)
                                conn.settimeout(20)
                                self.assertEqual(conn.recv(2), b"")
                    time.sleep(2)
                    for proc, folder in early:
                        self.assertIsNone(proc.poll())
                        self.assertFalse((folder / "vllm").exists())
                    for proc, folder in [*early, start(last)]:
                        self.assertEqual(proc.wait(30), 0)
                        self._until(folder, "all 3 hosts have their weights")
                        self.assertTrue((folder / "vllm").exists())

    def test_a_host_that_reached_host_0_has_the_same_limit(self):
        start = self._hosts(3)
        leader, log = start(0)  # its own limit is far off
        self._until(log, "weights staged; waiting for host 1, 2")
        proc, folder = start(1, TPU_MULTIHOST_STAGE_TIMEOUT_S="3")
        self.assertNotEqual(proc.wait(30), 0)
        self._until(folder, "gave up after 3s waiting for the other hosts")
        self.assertIsNone(leader.poll())
        self.assertFalse((folder / "vllm").exists())

    def test_the_wait_for_the_other_hosts_is_bounded(self):
        for host, head, missing in ((0, "127.0.0.1",
                                     "host 1, 2"), (1, "127.0.0.1", "host 0"),
                                    (0, "no.invalid", "the name no.invalid")):
            proc, folder = self._hosts(3,
                                       TPU_HEAD_HOST=head,
                                       TPU_MULTIHOST_STAGE_TIMEOUT_S="2")(host)
            self.assertNotEqual(proc.wait(30), 0)
            self._until(folder, f"gave up after 2s waiting for {missing}")
            self.assertFalse((folder / "vllm").exists())

    def test_injob_capture_load_endpoint(self):
        import http.server
        import threading
        import urllib.error
        import urllib.request

        prompts, events, scrapes = [], [], [0]
        fail_once = [False]

        class _FakeVllm(http.server.BaseHTTPRequestHandler):

            def _reply(self, code, body=b"", ctype="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _check_auth(self):
                if self.headers.get("Authorization") != "Bearer secret-key":
                    self._reply(401, b"unauthorized")
                    return False
                return True

            def do_GET(self):
                if self.path == "/health":
                    self._reply(200)
                elif self.path == "/v1/models":
                    if self._check_auth():
                        self._reply(200, b'{"data":[{"id":"test-model"}]}')
                elif self.path == "/metrics":
                    scrapes[0] += 1
                    tok = 100 + scrapes[0] * 50
                    self._reply(
                        200,
                        f'vllm:num_requests_running{{e="0"}} 4.0\n'
                        f'vllm:kv_cache_usage_perc{{e="0"}} 0.4\n'
                        f'vllm:kv_cache_usage_perc{{e="1"}} 0.6\n'
                        f'vllm:prompt_tokens_total{{e="0"}} {tok}.0\n'.encode(
                        ),
                        "text/plain",
                    )
                else:
                    self._reply(404)

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n) if n > 0 else b""
                if self.path in ("/start_profile", "/stop_profile"):
                    events.append(self.path)
                    self._reply(200)
                elif self.path == "/v1/completions":
                    if not self._check_auth():
                        return
                    if fail_once[0]:
                        fail_once[0] = False
                        self._reply(500, b"boom")
                        return
                    time.sleep(0.15)
                    p = json.loads(body.decode())["prompt"]
                    prompts.append(p)
                    events.append("prompt")
                    self._reply(200, b'{"choices":[{"text":"ok"}]}')
                else:
                    self._reply(404)

            def log_message(self, *args):
                pass

        vllm_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeVllm)
        self.addCleanup(vllm_srv.server_close)
        self.addCleanup(vllm_srv.shutdown)
        threading.Thread(target=vllm_srv.serve_forever, daemon=True).start()

        files_port = _free_port()
        pdir = pathlib.Path(self.dir) / "profile_live"
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "hello.txt").write_text("ok", encoding="utf-8")
        stop_file = pathlib.Path(self.dir) / "stop_vllm"
        vllm_bin = pathlib.Path(self.dir) / "bin" / "vllm"
        vllm_bin.write_text(
            f"#!/bin/bash\nwhile [ ! -f {str(stop_file)!r} ]; do sleep 0.1; done\n",
            encoding="utf-8",
        )
        os.chmod(vllm_bin, 0o755)

        env = {
            k: v
            for k, v in os.environ.items() if k not in TIMEOUT_ENVS +
            LLO_ENVS + PROFILER_ENVS and k != "VLLM_DISTRIBUTED_TIMEOUT_S"
            and not k.startswith(("TPU_", "RAY_", "TORCH_TPU_"))
        }
        env.update({
            "TPU_AGENT_SUITE_PYTHON": self.python,
            "STUB_REAL_FILES_PY": sys.executable,
            "VLLM_PROFILE_DIR": str(pdir),
            "VLLM_PROFILE_FILES_PORT": str(files_port),
            "STUB_HAS_DIST_FLAG": "1",
        })
        proc = subprocess.Popen(
            [
                "bash",
                SCRIPT,
                "/model",
                "--port",
                str(vllm_srv.server_port),
                "--api-key",
                "secret-key",
            ],
            env=env,
            cwd=self.dir,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            base = f"http://127.0.0.1:{files_port}"
            for _ in range(40):
                try:
                    with urllib.request.urlopen(f"{base}/hello.txt",
                                                timeout=1) as r:
                        if r.read() == b"ok":
                            break
                except (OSError, ValueError):
                    time.sleep(0.1)
            else:
                self.fail("profile files server did not become ready")

            def _post(obj):
                req = urllib.request.Request(
                    f"{base}/_capture_load",
                    data=json.dumps(obj).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                return urllib.request.urlopen(req, timeout=5)

            def _wait(lid):
                for _ in range(50):
                    with urllib.request.urlopen(f"{base}/_capture_load/{lid}",
                                                timeout=5) as r:
                        st = json.loads(r.read())
                    if st.get("status") in ("done", "failed"):
                        return st
                    time.sleep(0.1)
                return {}

            with self.assertRaises(urllib.error.HTTPError) as bad:
                _post({"timeout_s": "not-a-number"})
            self.assertEqual(bad.exception.code, 400)

            with _post({
                    "concurrency": 4,
                    "input_len": 16,
                    "output_len": 8,
                    "num_prompts": 6,
                    "warmup_prompts": 2
            }) as r:
                self.assertEqual(r.status, 202)
                lid = json.loads(r.read())["load_id"]

            state = _wait(lid)
            self.assertEqual(
                (state.get("status"), state.get("succeeded"),
                 state.get("failed"), state.get("model")),
                ("done", 6, 0, "test-model"),
            )
            # 2 warmup prompts must complete before /start_profile, followed by 6 profiled prompts and /stop_profile.
            self.assertEqual(
                events,
                ["prompt", "prompt", "/start_profile"] + ["prompt"] * 6 +
                ["/stop_profile"],
            )
            self.assertTrue(
                all(isinstance(p, list) and len(p) == 16 for p in prompts))
            self.assertEqual(len({tuple(p[:2]) for p in prompts}), 8)
            self.assertTrue(all(p[0] >= 108 and p[1] >= 108 for p in prompts))
            self.assertEqual(
                state["runtime_values"]["vllm:kv_cache_usage_perc"]["median"],
                0.5)
            self.assertGreater(
                state["runtime_values"]["vllm:prompt_tokens_total"]["delta"],
                0)

            # Partial failure must fail the capture rather than returning done.
            fail_once[0] = True
            with _post({
                    "concurrency": 2,
                    "input_len": 8,
                    "output_len": 4,
                    "num_prompts": 2
            }) as r:
                lid2 = json.loads(r.read())["load_id"]
            st2 = _wait(lid2)
            self.assertEqual(
                (st2.get("status"), st2.get("succeeded"), st2.get("failed")),
                ("failed", 1, 1))
            self.assertTrue(st2.get("error"))
        finally:
            stop_file.write_text("done", encoding="utf-8")
            proc.wait(timeout=10)

    def test_patched_compile_caches_preserve_gcs_prefix(self):
        pkg_dir = os.path.join(self.dir, "fake_vllm_torchtpu")
        os.makedirs(pkg_dir)
        pathlib.Path(pkg_dir,
                     ".tpu_agent_suite_patches").write_text("01-rpa.patch\n",
                                                            encoding="utf-8")
        _, envs, stderr = self._serve(
            STUB_PATCH_PKG=pkg_dir,
            VLLM_CACHE_ROOT="/hf-cache/compile-cache/v7x/img/vllm/",
            TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=
            "gs://my-bucket/agent-prefix/compile-cache//",
            TORCH_TPU_INTERNAL_TIER3_COMPILATION_CACHE_ROOT="gs://my-bucket",
        )
        vllm_cache = envs["VLLM_CACHE_ROOT"]
        m = re.search(
            r"^/hf-cache/compile-cache/v7x/img/vllm-(patch-[0-9a-f]{12})$",
            vllm_cache,
        )
        self.assertIsNotNone(m, vllm_cache)
        key = m.group(1)
        self.assertEqual(
            envs["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"],
            f"gs://my-bucket/agent-prefix/compile-cache/{key}",
        )
        self.assertEqual(
            envs["TORCH_TPU_INTERNAL_TIER3_COMPILATION_CACHE_ROOT"],
            f"gs://my-bucket/{key}",
        )
        self.assertIn(f"compile caches keyed with {key}", stderr)


if __name__ == "__main__":
    unittest.main()
