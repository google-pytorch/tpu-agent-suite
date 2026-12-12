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
"""Tests for Antigravity CLI session_supervisor.sh completion and token accounting."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

try:
    from harbor.agents.installed.antigravity_cli import AntigravityCli
    from harbor.models.agent.context import AgentContext
except ImportError:
    AntigravityCli = None
    AgentContext = None

_SUPERVISOR = (Path(__file__).resolve().parents[1] / "hooks" / "agy" /
               "session_supervisor.sh")
_ROOT_ID = "f000eccc-e194-41f8-b141-afe4b52843d9"
_SUB1_ID = "0100ef57-ac1d-417c-8c0a-180033a534b6"
_SUB2_ID = "91b4c2d0-1122-4333-9444-556677889900"


def _varint(val: int) -> bytes:
    out = bytearray()
    while val >= 0x80:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    out.append(val)
    return bytes(out)


def _vfield(field_num: int, val: int) -> bytes:
    return (_varint(field_num << 3) + _varint(val)) if val else b""


def _bfield(field_num: int, payload: bytes) -> bytes:
    return _varint((field_num << 3) | 2) + _varint(len(payload)) + payload


def _encode_turn_blob(inp: int,
                      out: int,
                      think: int = 0,
                      cache: int = 0) -> bytes:
    """Build a CortexStepGeneratorMetadata.chat_model.usage protobuf."""
    usage_pb = b"".join([
        _vfield(1, 1318),
        _vfield(2, inp),
        _vfield(3, out),
        _vfield(5, cache),
        _vfield(6, 3),
        _vfield(9, think),
        _vfield(10, max(0, out - think)),
    ])
    return _bfield(1, _bfield(4, usage_pb))


def _write_db(db_path: Path, turns: list[tuple[int, int, int, int]]) -> None:
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "CREATE TABLE gen_metadata (idx INTEGER PRIMARY KEY, data BLOB, size INTEGER)"
        )
        for idx, (inp, out, think, cache) in enumerate(turns):
            blob = _encode_turn_blob(inp, out, think, cache)
            conn.execute("INSERT INTO gen_metadata VALUES (?, ?, ?)",
                         (idx, blob, len(blob)))


def _install_jq_stub(bin_dir: Path) -> None:
    """Install a minimal jq fallback stub when jq is absent on the host."""
    if shutil.which("jq"):
        return
    jq_stub = bin_dir / "jq"
    py_exe = shlex.quote(sys.executable)
    jq_stub.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-R" ] && [ "$2" = "-e" ]; then\n'
        f"  exec {py_exe} -c '\n"
        "import json, sys\n"
        "fh = open(sys.argv[1], encoding=\"utf-8\", errors=\"replace\") if len(sys.argv) > 1 and sys.argv[1] else sys.stdin\n"
        "matched = False\n"
        "try:\n"
        "    for line in fh:\n"
        "        try:\n"
        "            obj = json.loads(line)\n"
        "        except ValueError:\n"
        "            continue\n"
        "        if isinstance(obj, dict) and obj.get(\"event\") == \"result\":\n"
        "            matched = True\n"
        "finally:\n"
        "    if fh is not sys.stdin:\n"
        "        fh.close()\n"
        "sys.exit(0 if matched else 4)\n"
        '\' "${4:-}"\n'
        'elif [ "$3" = "p" ]; then echo "{}";\n'
        'elif [ "$6" = "content" ]; then printf \'{"content":"%s"}\\n\' "$7";\n'
        "fi\n",
        encoding="utf-8",
    )
    jq_stub.chmod(0o755)


class TestAntigravitySessionSupervisorUsage(unittest.TestCase):

    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp()).resolve()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.home = self.root / "home"
        self.conv_dir = self.home / ".gemini" / "antigravity-cli" / "conversations"
        self.logs_dir = self.root / "logs" / "agent"
        self.workspace = self.root / "workspace"
        self.bin_dir = self.root / "bin"
        for d in (self.conv_dir, self.logs_dir, self.workspace, self.bin_dir):
            d.mkdir(parents=True, exist_ok=True)
        _install_jq_stub(self.bin_dir)
        self.run_marker = self.root / ".harbor-antigravity-run-start"
        self.run_marker.touch()
        (self.logs_dir / "antigravity-cli.trajectory.jsonl").write_text(
            '{"step_index":0,"type":"USER_INPUT","source":"USER_EXPLICIT","status":"DONE","created_at":"2026-10-22T00:00:01Z","content":"task"}\n'
            '{"step_index":1,"type":"PLANNER_RESPONSE","source":"MODEL","status":"DONE","created_at":"2026-10-22T00:00:02Z","content":"done"}\n',
            encoding="utf-8",
        )

    def _make_cli(self, body: str) -> tuple[Path, dict[str, str]]:
        cli = self.root / "fake-cli"
        cli.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
        cli.chmod(0o755)
        env = {
            "PATH": f"{self.bin_dir}:{os.environ['PATH']}",
            "HOME": str(self.home),
            "AGY_REAL_BIN": str(cli),
            "LOGS_AGENT_DIR": str(self.logs_dir),
            "HARBOR_RUN_MARKER": str(self.run_marker),
        }
        return cli, env

    def _run_cli(self, body: str) -> dict[str, int]:
        _, env = self._make_cli(body)
        done = subprocess.run(
            ["bash", str(_SUPERVISOR), "--prompt=task"],
            cwd=self.workspace,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False)
        self.assertEqual(done.returncode, 0, done.stderr)
        return self._last_result_usage()

    def _last_result_usage(self) -> dict[str, int]:
        stream = (self.logs_dir /
                  "antigravity-stream.jsonl").read_text(encoding="utf-8")
        results = [
            json.loads(ln)["result"]["usage"] for ln in stream.splitlines()
            if ln.strip() and json.loads(ln).get("event") == "result"
        ]
        self.assertTrue(results)
        return results[-1]

    def test_single_agent_run_does_not_double_count_root_usage(self) -> None:
        _write_db(self.conv_dir / f"{_ROOT_ID}.db", [(1000, 200, 50, 0),
                                                     (800, 150, 30, 900)])
        usage = self._run_cli(
            f'printf \'{{"event":"session_start","session_id":"{_ROOT_ID}"}}\\n\'\n'
            f'printf \'{{"event":"result","session_id":"{_ROOT_ID}","result":{{"conversation_id":"{_ROOT_ID}","status":"DONE","usage":{{"input_tokens":1800,"output_tokens":350,"thinking_tokens":80,"cache_read_tokens":900,"total_tokens":2150}}}}}}\\n\''
        )
        self.assertEqual(
            usage, {
                "input_tokens": 1800,
                "output_tokens": 350,
                "thinking_tokens": 80,
                "cache_read_tokens": 900,
                "total_tokens": 2150,
            })

    def test_multi_subagent_run_aggregates_all_current_run_dbs(self) -> None:
        _write_db(self.conv_dir / f"{_ROOT_ID}.db", [(1200, 100, 40, 0),
                                                     (600, 80, 20, 1100)])
        _write_db(self.conv_dir / f"{_SUB1_ID}.db", [
            (5000, 900, 400, 0),
            (3000, 1100, 500, 15000),
            (2000, 500, 100, 20000),
        ])
        _write_db(self.conv_dir / f"{_SUB2_ID}.db", [(4000, 600, 250, 8000)])
        stale_db = self.conv_dir / "stale-prior-run.db"
        _write_db(stale_db, [(999999, 999999, 0, 999999)])
        os.utime(stale_db, (time.time() - 3600, ) * 2)

        usage = self._run_cli(
            f'printf \'{{"event":"session_start","session_id":"{_ROOT_ID}"}}\\n\'\n'
            f'printf \'{{"event":"result","session_id":"{_ROOT_ID}","result":{{"conversation_id":"{_ROOT_ID}","status":"DONE","usage":{{"input_tokens":1800,"output_tokens":180,"thinking_tokens":60,"cache_read_tokens":1100,"total_tokens":1980}}}}}}\\n\''
        )
        self.assertEqual(
            usage, {
                "input_tokens": 15800,
                "output_tokens": 3280,
                "thinking_tokens": 1310,
                "cache_read_tokens": 44100,
                "total_tokens": 19080,
            })
        if AntigravityCli is not None and AgentContext is not None:
            ctx = AgentContext()
            AntigravityCli(
                logs_dir=self.logs_dir,
                model_name="google/gemini-3-flash").populate_context_post_run(
                    ctx)
            self.assertEqual(
                (ctx.n_input_tokens, ctx.n_output_tokens, ctx.n_cache_tokens),
                (59900, 3280, 44100))
            traj = json.loads((self.logs_dir /
                               "trajectory.json").read_text(encoding="utf-8"))
            self.assertEqual(traj["final_metrics"]["total_prompt_tokens"],
                             59900)
            self.assertEqual(traj["final_metrics"]["total_completion_tokens"],
                             3280)
            self.assertEqual(traj["final_metrics"]["total_cached_tokens"],
                             44100)

    def test_sigterm_timeout_aggregates_usage_without_native_result(
            self) -> None:
        _write_db(self.conv_dir / f"{_ROOT_ID}.db", [(2000, 300, 100, 500)])
        _write_db(self.conv_dir / f"{_SUB1_ID}.db", [(8000, 1200, 600, 12000),
                                                     (6000, 900, 400, 18000)])
        _, env = self._make_cli(
            "IFS= read -r _\n"
            f'printf \'{{"event":"init","conversation_id":"{_ROOT_ID}","init":{{}}}}\\n\'\n'
            f'printf \'{{"event":"step_update","step_update":{{"conversation_id":"{_ROOT_ID}","step_index":1,"usage":{{"input_tokens":2000,"output_tokens":300,"thinking_tokens":100,"cache_read_tokens":500}}}}}}\\n\'\n'
            "sleep 30")
        proc = subprocess.Popen(
            ["bash", str(_SUPERVISOR), "--prompt=task"],
            cwd=self.workspace,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True)
        assert proc.stdout is not None
        assert proc.stderr is not None
        proc.stdout.readline()
        proc.stdout.readline()
        proc.stdout.close()
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=15)
        proc.stderr.close()

        self.assertEqual(
            self._last_result_usage(), {
                "input_tokens": 16000,
                "output_tokens": 2400,
                "thinking_tokens": 1100,
                "cache_read_tokens": 30500,
                "total_tokens": 18400,
            })

    def test_empty_raw_stream_falls_back_to_stream_file(self) -> None:
        _write_db(self.conv_dir / f"{_ROOT_ID}.db", [(2000, 300, 100, 500)])
        _write_db(self.conv_dir / f"{_SUB1_ID}.db", [(8000, 1200, 600, 12000)])
        (self.logs_dir / "antigravity-stream.jsonl").write_text(
            f'{{"event":"step_update","step_update":{{"conversation_id":"{_ROOT_ID}","step_index":1,"usage":{{"input_tokens":2000,"output_tokens":300,"thinking_tokens":100,"cache_read_tokens":500}}}}}}\n',
            encoding="utf-8",
        )
        _, env = self._make_cli(
            "IFS= read -r _\nprintf 'READY_FOR_TERM\\n' >&2\nsleep 30")
        proc = subprocess.Popen(
            ["bash", str(_SUPERVISOR), "--prompt=task"],
            cwd=self.workspace,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True)
        assert proc.stdout is not None
        assert proc.stderr is not None
        while "READY_FOR_TERM" not in proc.stderr.readline():
            pass
        proc.stdout.close()
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=15)
        proc.stderr.close()

        self.assertEqual(
            self._last_result_usage(), {
                "input_tokens": 10000,
                "output_tokens": 1500,
                "thinking_tokens": 700,
                "cache_read_tokens": 12500,
                "total_tokens": 11500,
            })

    def test_task_agent_persona_overrides_agent_persona(self) -> None:
        _write_db(self.conv_dir / f"{_ROOT_ID}.db", [(1000, 200, 50, 0)])
        args_log = self.root / "args.log"
        _, env = self._make_cli(
            f'echo "$*" >> "{args_log}"\n'
            f'printf \'{{"event":"session_start","session_id":"{_ROOT_ID}"}}\\n\'\n'
            f'printf \'{{"event":"result","session_id":"{_ROOT_ID}","result":{{"conversation_id":"{_ROOT_ID}","status":"DONE","usage":{{"input_tokens":1000,"output_tokens":200,"thinking_tokens":50,"cache_read_tokens":0,"total_tokens":1200}}}}}}\\n\''
        )
        env["AGENT_PERSONA"] = "tpu-agent"
        env["TASK_AGENT_PERSONA"] = "tpu-model-onboarding"
        (self.logs_dir /
         "antigravity-cli.trajectory.jsonl").unlink(missing_ok=True)
        done = subprocess.run(
            ["bash", str(_SUPERVISOR), "--prompt=task"],
            cwd=self.workspace,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        args_text = args_log.read_text(encoding="utf-8")
        self.assertIn("--agent tpu-model-onboarding", args_text)
        self.assertNotIn("--agent tpu-agent", args_text)
        traj_text = (self.logs_dir /
                     "antigravity-cli.trajectory.jsonl").read_text(
                         encoding="utf-8")
        self.assertIn("[Depth 0 | tpu-model-onboarding]", traj_text)

    def test_task_agent_persona_none_clears_agent_persona(self) -> None:
        _write_db(self.conv_dir / f"{_ROOT_ID}.db", [(1000, 200, 50, 0)])
        for idx, raw_none in enumerate(("none", "None", "NONE", " none ")):
            with self.subTest(raw_none=raw_none):
                args_log = self.root / f"args_none_{idx}.log"
                _, env = self._make_cli(
                    f'echo "$*" >> "{args_log}"\n'
                    f'printf \'{{"event":"session_start","session_id":"{_ROOT_ID}"}}\\n\'\n'
                    f'printf \'{{"event":"result","session_id":"{_ROOT_ID}","result":{{"conversation_id":"{_ROOT_ID}","status":"DONE","usage":{{"input_tokens":1000,"output_tokens":200,"thinking_tokens":50,"cache_read_tokens":0,"total_tokens":1200}}}}}}\\n\''
                )
                env["AGENT_PERSONA"] = "tpu-agent"
                env["TASK_AGENT_PERSONA"] = raw_none
                done = subprocess.run(
                    ["bash", str(_SUPERVISOR), "--prompt=task"],
                    cwd=self.workspace,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                self.assertEqual(done.returncode, 0, done.stderr)
                args_text = args_log.read_text(encoding="utf-8")
                self.assertNotIn("--agent", args_text)


def _summary_row(
    conversation_id: str,
    *,
    status: str = "CASCADE_RUN_STATUS_IDLE",
    not_fully_idle: int = 0,
    killed: int = 0,
    nesting_depth: int = 0,
    step_count: int = 10,
    last_modified_time: str = "2026-11-29T06:00:00Z",
) -> tuple[str, str, int, int, int, int, str]:
    """Build a conversation_summaries row with explicit keyword fields."""
    return (
        conversation_id,
        status,
        not_fully_idle,
        killed,
        nesting_depth,
        step_count,
        last_modified_time,
    )


def _write_summaries_db(
    db_path: Path,
    rows: list[tuple[str, str, int, int, int, int, str]],
) -> None:
    """Create a conversation_summaries.db with full schema columns."""
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversation_summaries (
                conversation_id TEXT PRIMARY KEY,
                status TEXT NOT NULL DEFAULT "",
                not_fully_idle NUMERIC NOT NULL DEFAULT 0,
                killed NUMERIC NOT NULL DEFAULT 0,
                nesting_depth INTEGER NOT NULL DEFAULT 0,
                step_count INTEGER NOT NULL DEFAULT 0,
                last_modified_time TEXT NOT NULL DEFAULT "",
                agent_name TEXT NOT NULL DEFAULT ""
            )
            """)
        conn.execute("DELETE FROM conversation_summaries")
        conn.executemany(
            "INSERT INTO conversation_summaries "
            "(conversation_id, status, not_fully_idle, killed, nesting_depth, step_count, last_modified_time) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )


class TestAntigravitySessionSupervisorCompletion(unittest.TestCase):
    """Tests for completion detection and idle-hang recovery in session_supervisor.sh."""

    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp()).resolve()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.home = self.root / "home"
        self.agy_dir = self.home / ".gemini" / "antigravity-cli"
        self.conv_dir = self.agy_dir / "conversations"
        self.logs_dir = self.root / "logs" / "agent"
        self.workspace = self.root / "workspace"
        self.bin_dir = self.root / "bin"
        for d in (self.conv_dir, self.logs_dir, self.workspace, self.bin_dir):
            d.mkdir(parents=True, exist_ok=True)
        _install_jq_stub(self.bin_dir)
        # nexus-host containers lack sqlite3 and procps (`ps`, `pkill`); failing
        # stubs ensure every test breaks if the supervisor regresses onto them.
        for missing_cmd in ("sqlite3", "ps", "pkill"):
            stub = self.bin_dir / missing_cmd
            stub.write_text("#!/bin/sh\nexit 127\n", encoding="utf-8")
            stub.chmod(0o755)
        self.summaries_db = self.agy_dir / "conversation_summaries.db"
        self.run_marker = self.root / ".harbor-antigravity-run-start"
        self.run_marker.touch()

    def _make_env(self, cli: Path, quiescence_sec: int = 2) -> dict[str, str]:
        return {
            "PATH": f"{self.bin_dir}:{os.environ['PATH']}",
            "HOME": str(self.home),
            "AGY_REAL_BIN": str(cli),
            "LOGS_AGENT_DIR": str(self.logs_dir),
            "HARBOR_RUN_MARKER": str(self.run_marker),
            "AGY_POLL_INTERVAL_SEC": "0.2",
            "AGY_IDLE_QUIESCENCE_SEC": str(quiescence_sec),
        }

    def _write_blocking_cli(self, extra_before_block: str = "") -> Path:
        """Fake agy-real that consumes prompt and blocks on open FIFO without child procs."""
        cli = self.root / "fake-cli"
        cli.write_text(
            "#!/usr/bin/env bash\n"
            "IFS= read -r _\n"
            f"{extra_before_block}\n"
            "while IFS= read -r _; do :; done\n",
            encoding="utf-8",
        )
        cli.chmod(0o755)
        return cli

    def _start_supervisor(
        self,
        cli: Path,
        *,
        quiescence_sec: int = 1,
        env: dict[str, str] | None = None,
    ) -> subprocess.Popen[str]:
        proc = subprocess.Popen(
            ["bash", str(_SUPERVISOR), "--prompt=task"],
            cwd=self.workspace,
            env=env if env is not None else self._make_env(
                cli, quiescence_sec=quiescence_sec),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        def _cleanup_proc() -> None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()

        self.addCleanup(_cleanup_proc)
        return proc

    def test_killed_subagent_and_stuck_not_fully_idle_quiescence_exit(
            self) -> None:
        """Killed RUNNING subagent is ignored and stuck not_fully_idle exits after quiescence."""
        _write_summaries_db(
            self.summaries_db,
            [
                _summary_row(_ROOT_ID, not_fully_idle=1, step_count=193),
                _summary_row(
                    _SUB1_ID,
                    status="CASCADE_RUN_STATUS_RUNNING",
                    not_fully_idle=1,
                    killed=1,
                    nesting_depth=1,
                    step_count=5,
                ),
            ],
        )
        started = time.monotonic()
        done = subprocess.run(
            ["bash", str(_SUPERVISOR), "--prompt=task"],
            cwd=self.workspace,
            env=self._make_env(self._write_blocking_cli(), quiescence_sec=2),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        elapsed = time.monotonic() - started
        self.assertEqual(done.returncode, 0, done.stderr)
        # Whole-second $SECONDS granularity means a 2s wait can elapse in just over 1s.
        self.assertGreaterEqual(elapsed, 1.0)
        self.assertLess(elapsed, 8.0)
        sup_log = (self.logs_dir /
                   "session_supervisor.log").read_text(encoding="utf-8")
        self.assertIn("not_fully_idle=1", sup_log)
        self.assertIn("steps=193", sup_log)

    def test_active_statuses_and_zero_step_root_prevent_premature_exit(
            self) -> None:
        """RUNNING subagents, non-idle statuses, and step_count=0 roots block exit."""
        # Each tuple is (rows, hold_sec). Scenarios with not_fully_idle=0 would
        # exit on the next 0.2s poll if their guard regressed; scenarios with
        # not_fully_idle=1 hold past quiescence_sec=1 + whole-second rounding.
        scenarios = [
            (
                [
                    _summary_row(_ROOT_ID, not_fully_idle=0, step_count=10),
                    _summary_row(
                        _SUB1_ID,
                        status="CASCADE_RUN_STATUS_RUNNING",
                        not_fully_idle=0,
                        nesting_depth=1,
                        step_count=5,
                    ),
                ],
                0.6,
            ),
            (
                [
                    _summary_row(_ROOT_ID, not_fully_idle=1, step_count=10),
                    _summary_row(
                        _SUB1_ID,
                        status="CASCADE_RUN_STATUS_RUNNING",
                        not_fully_idle=1,
                        nesting_depth=1,
                        step_count=5,
                    ),
                ],
                2.2,
            ),
            (
                [_summary_row(_ROOT_ID, status="PENDING", step_count=10)],
                0.6,
            ),
            (
                [_summary_row(_ROOT_ID, not_fully_idle=0, step_count=0)],
                0.6,
            ),
            (
                [_summary_row(_ROOT_ID, not_fully_idle=1, step_count=0)],
                2.2,
            ),
        ]
        _write_summaries_db(self.summaries_db, scenarios[0][0])
        proc = self._start_supervisor(self._write_blocking_cli(),
                                      quiescence_sec=1)
        for rows, hold_sec in scenarios:
            _write_summaries_db(self.summaries_db, rows)
            time.sleep(hold_sec)
            self.assertIsNone(
                proc.poll(),
                f"Supervisor exited prematurely on blocking rows {rows!r}",
            )
        _write_summaries_db(
            self.summaries_db,
            [
                _summary_row(
                    _ROOT_ID,
                    status="CASCADE_RUN_STATUS_DONE",
                    step_count=10,
                )
            ],
        )
        proc.wait(timeout=10)
        self.assertEqual(proc.returncode, 0)

    def test_live_child_command_prevents_quiescence_exit(self) -> None:
        if not Path("/proc").is_dir():
            self.skipTest("/proc not available")
        _write_summaries_db(
            self.summaries_db,
            [_summary_row(_ROOT_ID, not_fully_idle=1, step_count=50)],
        )
        cli = self._write_blocking_cli("sleep 2.0 &\n")
        started = time.monotonic()
        done = subprocess.run(
            ["bash", str(_SUPERVISOR), "--prompt=task"],
            cwd=self.workspace,
            env=self._make_env(cli, quiescence_sec=2),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        elapsed = time.monotonic() - started
        self.assertEqual(done.returncode, 0, done.stderr)
        # 2.0s child command + >=1.0s whole-second quiescence after child exits.
        self.assertGreaterEqual(elapsed, 2.8)
        sup_log = (self.logs_dir /
                   "session_supervisor.log").read_text(encoding="utf-8")
        self.assertIn("Quiescence timer reset: live child process of AGY_PID",
                      sup_log)

    def test_activity_resets_quiescence_timer(self) -> None:
        _write_summaries_db(
            self.summaries_db,
            [
                _summary_row(_ROOT_ID,
                             not_fully_idle=1,
                             step_count=10,
                             last_modified_time="9"),
                _summary_row(_SUB1_ID,
                             nesting_depth=1,
                             step_count=2,
                             last_modified_time="9"),
            ],
        )
        stream_log = self.logs_dir / "antigravity-stream.jsonl"
        stream_log.write_text("", encoding="utf-8")
        proc = self._start_supervisor(self._write_blocking_cli(),
                                      quiescence_sec=2)
        started = time.monotonic()
        # Phase 1 (3.0s > quiescence_sec=2): change only subagent mtime while
        # row count, step_count, and stream_log stay fixed.
        for mtime in ("10", "11", "12", "13", "14", "15"):
            time.sleep(0.5)
            self.assertIsNone(
                proc.poll(),
                f"Supervisor exited during mtime-only update {mtime}",
            )
            _write_summaries_db(
                self.summaries_db,
                [
                    _summary_row(_ROOT_ID,
                                 not_fully_idle=1,
                                 step_count=10,
                                 last_modified_time="9"),
                    _summary_row(_SUB1_ID,
                                 nesting_depth=1,
                                 step_count=2,
                                 last_modified_time=mtime),
                ],
            )
        # Phase 2 (3.0s > quiescence_sec=2): append only to stream_log while the
        # DB stays completely unchanged.
        for step in range(1, 7):
            time.sleep(0.5)
            self.assertIsNone(
                proc.poll(),
                f"Supervisor exited during stream-only update {step}",
            )
            with stream_log.open("a", encoding="utf-8") as fh:
                fh.write(f'{{"event":"step_update","step":{step}}}\n')
        proc.wait(timeout=10)
        elapsed = time.monotonic() - started
        self.assertEqual(proc.returncode, 0)
        # 6.0s of activity + >=1.0s whole-second quiescence after the last update.
        self.assertGreaterEqual(elapsed, 6.8)

    def test_stream_result_event_ignores_nested_and_accepts_spaced_json(
            self) -> None:
        cli = self._write_blocking_cli(
            'printf \'{"event": "step_update", "tool_info": {"event": "result"}}\\n\'\n'
            'printf \'plain text with "event": "result"\\n\'\n')
        proc = self._start_supervisor(cli, quiescence_sec=60)
        time.sleep(1.0)
        self.assertIsNone(
            proc.poll(),
            "Supervisor prematurely exited on nested/non-JSON result text",
        )
        stream_log = self.logs_dir / "antigravity-stream.jsonl"
        stream_log.write_bytes(
            b"binary\x00prefix\n" + (json.dumps({
                "event": "result",
                "session_id": _ROOT_ID,
            }) + "\n").encode("utf-8"), )
        proc.wait(timeout=10)
        self.assertEqual(proc.returncode, 0)

    def test_quiescence_disabled_by_default_and_on_invalid_value(self) -> None:
        """Unset and invalid AGY_IDLE_QUIESCENCE_SEC both keep quiescence disabled."""
        for label, raw_val, expect_warning in (
            ("unset", None, False),
            ("invalid", "not-a-number", True),
        ):
            with self.subTest(case=label):
                sup_log_path = self.logs_dir / "session_supervisor.log"
                sup_log_path.unlink(missing_ok=True)
                _write_summaries_db(
                    self.summaries_db,
                    [_summary_row(_ROOT_ID, not_fully_idle=1, step_count=50)],
                )
                cli = self._write_blocking_cli()
                env = self._make_env(cli, quiescence_sec=1)
                if raw_val is None:
                    env.pop("AGY_IDLE_QUIESCENCE_SEC", None)
                else:
                    env["AGY_IDLE_QUIESCENCE_SEC"] = raw_val
                proc = self._start_supervisor(cli, env=env)
                time.sleep(1.2)
                self.assertIsNone(
                    proc.poll(),
                    f"Supervisor exited with AGY_IDLE_QUIESCENCE_SEC={raw_val!r}",
                )
                _write_summaries_db(
                    self.summaries_db,
                    [_summary_row(_ROOT_ID, not_fully_idle=0, step_count=50)],
                )
                proc.wait(timeout=10)
                self.assertEqual(proc.returncode, 0)
                sup_log = sup_log_path.read_text(encoding="utf-8")
                self.assertNotIn("All non-killed conversations IDLE", sup_log)
                if expect_warning:
                    self.assertIn(
                        "Warning: invalid AGY_IDLE_QUIESCENCE_SEC='not-a-number'; falling back to 0 (disabled).",
                        sup_log,
                    )
                else:
                    self.assertNotIn(
                        "Warning: invalid AGY_IDLE_QUIESCENCE_SEC",
                        sup_log,
                    )

    def test_leaked_stdout_child_does_not_hang_exit_or_sigterm(self) -> None:
        """Surviving descendants holding stdout must not hang exit or SIGTERM cleanup."""

        def _cleanup_pidfile(pidfile: Path) -> None:
            if not pidfile.exists():
                return
            try:
                os.kill(int(pidfile.read_text(encoding="utf-8").strip()),
                        signal.SIGKILL)
            except (OSError, ValueError):
                pass

        _write_db(self.conv_dir / f"{_ROOT_ID}.db", [(500, 100, 20, 0)])
        for mode in ("normal_exit", "sigterm_cleanup"):
            with self.subTest(mode=mode):
                stream_path = self.logs_dir / "antigravity-stream.jsonl"
                stream_path.unlink(missing_ok=True)
                pidfile = self.root / f"leaked_{mode}.pid"
                self.addCleanup(_cleanup_pidfile, pidfile)
                q_pidfile = shlex.quote(str(pidfile))
                if mode == "normal_exit":
                    cli = self.root / "fake-cli-leak-exit"
                    cli.write_text(
                        "#!/usr/bin/env bash\n"
                        "IFS= read -r _\n"
                        f"sleep 15 2>/dev/null & echo $! > {q_pidfile}\n"
                        f'printf \'{{"event":"result","session_id":"{_ROOT_ID}","result":{{"conversation_id":"{_ROOT_ID}","status":"DONE","usage":{{"input_tokens":500,"output_tokens":100,"thinking_tokens":20,"cache_read_tokens":0,"total_tokens":600}}}}}}\\n\'\n',
                        encoding="utf-8",
                    )
                    cli.chmod(0o755)
                    started = time.monotonic()
                    done = subprocess.run(
                        ["bash", str(_SUPERVISOR), "--prompt=task"],
                        cwd=self.workspace,
                        env=self._make_env(cli, quiescence_sec=0),
                        capture_output=True,
                        text=True,
                        timeout=8,
                        check=False,
                    )
                    elapsed = time.monotonic() - started
                    self.assertEqual(done.returncode, 0, done.stderr)
                    self.assertLess(elapsed, 6.0)
                else:
                    cli = self._write_blocking_cli(
                        f"sleep 15 2>/dev/null & echo $! > {q_pidfile}\n"
                        f'printf \'{{"event":"step_update","step_update":{{"conversation_id":"{_ROOT_ID}","step_index":1}}}}\\n\''
                    )
                    proc = self._start_supervisor(cli, quiescence_sec=60)
                    assert proc.stdout is not None
                    self.assertIn("step_update", proc.stdout.readline())
                    started = time.monotonic()
                    proc.send_signal(signal.SIGTERM)
                    proc.wait(timeout=8)
                    elapsed = time.monotonic() - started
                    self.assertLess(elapsed, 6.0)
                stream_text = stream_path.read_text(encoding="utf-8")
                self.assertIn('"event":"result"', stream_text)

    def test_plugin_subcommand_passes_through_without_supervision(
            self) -> None:
        args_file = self.root / "plugin_args.txt"
        cli = self.root / "fake-cli-plugin"
        cli.write_text(
            "#!/usr/bin/env bash\n"
            f'printf "%s\\n" "$*" > {shlex.quote(str(args_file))}\n'
            'echo "tpu-agent-suite"\n',
            encoding="utf-8",
        )
        cli.chmod(0o755)
        done = subprocess.run(
            ["bash", str(_SUPERVISOR), "plugin", "list"],
            cwd=self.workspace,
            env=self._make_env(cli, quiescence_sec=0),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(
            args_file.read_text(encoding="utf-8").strip(), "plugin list")
        self.assertFalse((self.logs_dir / "antigravity-stream.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
