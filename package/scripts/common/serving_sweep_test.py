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
"""Unit tests for serving_sweep.py, against a fake `compute` and slot file."""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock

_SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS_DIR))

try:
    from . import serving_sweep  # noqa: E402
except ImportError:
    _spec = importlib.util.spec_from_file_location(
        "serving_sweep", _SCRIPTS_DIR / "serving_sweep.py")
    serving_sweep = importlib.util.module_from_spec(_spec)
    sys.modules["serving_sweep"] = serving_sweep
    _spec.loader.exec_module(serving_sweep)
tpu_slots = serving_sweep.tpu_slots


def _declaring(profiles, n):
    """`profiles`, each gke_job profile declaring `n` slots."""
    return {
        name: ({
            **p, "params": {
                **(p.get("params") or {}), "slots": n
            }
        } if p.get("backend") == "gke_job" else p)
        for name, p in profiles.items()
    }


serving_benchmark = serving_sweep.serving_benchmark

MODEL = {"id": "m", "root": "/model", "max_model_len": 9216}
IMAGE = "registry.example/vllm@sha256:abc"
CLIENT = [
    "--isl-osl", "1024:1024,1024:8192,8192:1024", "--concurrency", "1,8,64",
    "--num-prompts", "50", "--seed", "0", "--engine", "vllm"
]


def gke(accelerator="tpu7x", topology="2x2x1", image=IMAGE):
    return {
        "backend": "gke_job",
        "params": {
            "tpu_accelerator": accelerator,
            "tpu_topology": topology,
            "image": image,
        },
    }


GKE = {"gke": gke()}
V6E = f"tpu-v6e-slice|2x4|8|{IMAGE}"
V7X = f"tpu7x|2x2x1|4|{IMAGE}"


def _flag(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


def _flags(argv, name):
    return [argv[i + 1] for i, a in enumerate(argv) if a == name]


class FakeCompute:
    """`compute` for a GKE cluster, as far as the sweep can tell.

    A server is reachable only when it was submitted with `--serve`, and a
    client submitted with `--interpreter` runs under it, as on gke_job. The
    knobs, by shape id unless named: `fail_start` servers that never serve;
    `no_summary` shapes whose client brings nothing back; `lost_once` shapes
    whose first client loses its server; `partial_once` shapes whose first
    client ends mid-sweep with a `partial` summary, mapped to whether its
    server is lost too; `setup_error` shapes whose client cannot start; `client_submit_fails` failed submits per shape;
    `client_wait_rc` a shape client's `job wait` exit code; `raise_on_submit`
    servers whose submit raises; `stranded_once` shapes whose first client is
    stranded: its server's node goes away, so the client is never scheduled
    and its `job wait` only ever times out.
    """

    def __init__(self,
                 *,
                 delay=0.0,
                 client_delay=0.0,
                 fail_start=(),
                 no_summary=(),
                 lost_once=(),
                 partial_once=None,
                 setup_error=(),
                 client_submit_fails=None,
                 client_wait_rc=None,
                 raise_on_submit=(),
                 stranded_once=(),
                 fail_line="Traceback",
                 fail_at="log:",
                 start_lines=None,
                 server_logs=None,
                 lost_after_first=(),
                 health_timeout_once=(),
                 wait_responses=None):
        self.lock = threading.Lock()
        self.calls, self.cancelled = [], []
        self.call_timeouts = []
        self.records, self.ready, self.submitted_at = {}, {}, {}
        self.delay, self.client_delay = delay, client_delay
        self.fail_start, self.no_summary = set(fail_start), set(no_summary)
        self.lost_once, self.setup_error = set(lost_once), set(setup_error)
        self.partial_once = dict(partial_once or {})
        self.client_submit_fails = dict(client_submit_fails or {})
        self.client_wait_rc = dict(client_wait_rc or {})
        self.raise_on_submit = set(raise_on_submit)
        self.stranded_once = set(stranded_once)
        self.stranded = set()
        self.fail_line = fail_line
        self.fail_at = fail_at
        self.start_lines = {k: list(v) for k, v in (start_lines or {}).items()}
        self.server_logs = dict(server_logs or {})
        self.lost_after_first = set(lost_after_first)
        self.health_timeout_once = set(health_timeout_once)
        self.wait_responses = {
            k: list(v)
            for k, v in (wait_responses or {}).items()
        }
        self.ran = {}
        self.n = 0
        for job_id in ("lead-1", "lead-2"):
            self.add_server(job_id)

    def add_server(self,
                   job_id,
                   serve=True,
                   start_time=None,
                   running_since=None):
        """A server of this run: `start_time` as its record has it (its
        submit), `running_since` as `job status` has it (its current run)."""
        self.records[job_id] = {
            "name": job_id,
            "client": False,
            "argv": [],
            "serve": serve,
            "status": "RUNNING",
            "start_time": start_time,
            "running_since": running_since,
        }

    def __call__(self, *args, profile=None, timeout=None, tail=None):
        argv = list(args) + (tail or [])
        with self.lock:
            self.calls.append(tuple(argv))
            self.call_timeouts.append((tuple(argv), timeout))
        action, job_id = args[1], _flag(argv, "--job-id")
        job = self.records.get(job_id, {})
        if action == "wait":
            return self.wait(job_id, job, argv)
        if action == "artifacts":
            self.artifacts(job, pathlib.Path(_flag(argv, "--out-dir")))
        elif action == "logs":
            base = job.get("base", job.get("name"))
            if job.get("name") in self.server_logs:
                return 0, {"logs": self.server_logs[job["name"]]}
            if base in self.server_logs:
                return 0, {"logs": self.server_logs[base]}
            return 0, {"logs": f"log of {job_id}\n"}
        elif action == "cancel":
            with self.lock:
                self.cancelled.append(job_id)
        elif action == "status":
            return 0, {
                "status": job.get("status", "RUNNING"),
                "start_time": job.get("running_since"),
            }
        return 0, {"job_id": job_id}

    def jobs(self, profile=None):
        with self.lock:
            return [{
                "job_id": k,
                "job_name": j["name"],
                "serve": j["serve"],
                "status": j["status"],
                "start_time": j.get("start_time")
            } for k, j in self.records.items()]

    def submit_job(self, *args, name, profile, tail=None):
        argv = list(args) + (tail or [])
        with self.lock:
            self.calls.append(("submit", *argv))
            if name in self.raise_on_submit:
                raise OSError(f"no runtime for {name}")
            client = "--colocate-with" in argv
            if client and self.client_submit_fails.get(self.sid(argv)):
                self.client_submit_fails[self.sid(argv)] -= 1
                return None, {"error": "colocate: no scheduled pod"}
            self.n += 1
            job_id = f"{name}-{self.n}"
            self.records[job_id] = {
                "name": name,
                "base": re.sub(r"-r\d+$", "", name),
                "client": client,
                "serve": "--serve" in argv,
                "profile": profile,
                "argv": argv,
                "status": "RUNNING"
            }
            if not client:
                base = self.records[job_id]["base"]
                lines = self.start_lines.get(base)
                self.records[job_id]["fail"] = lines.pop(0) if lines else None
            self.submitted_at[job_id] = time.monotonic()
        return job_id, {"job_id": job_id}

    @staticmethod
    def sid(argv):
        return serving_sweep.shape_id(
            *(int(x) for x in _flag(argv, "--isl-osl").split(":")))

    def wait(self, job_id, job, argv):
        time.sleep(self.delay)
        if not job["client"]:
            scripted = self.wait_responses.get(job["name"])
            if scripted:
                rc, body = scripted.pop(0)
                if rc == 0:
                    with self.lock:
                        self.ready.setdefault(job_id, time.monotonic())
                return rc, dict(body)
            if (job["name"] in self.fail_start
                    and _flag(argv, "--until").startswith(self.fail_at)):
                # As job wait: the line comes back only for a stage that
                # watches for one; otherwise the job just ended.
                if "--fail-on-log" not in argv:
                    return 2, {"outcome": "job_ended"}
                return 2, {"outcome": "failure_logged", "line": self.fail_line}
            if job.get("fail") and _flag(argv, "--until").startswith("log:"):
                return 2, {"outcome": "failure_logged", "line": job["fail"]}
            with self.lock:
                self.ready.setdefault(job_id, time.monotonic())
            return 0, {"outcome": "reached"}
        time.sleep(self.client_delay)
        sid = self.sid(job["argv"])
        with self.lock:
            if sid in self.stranded_once:
                self.stranded_once.discard(sid)
                self.stranded.add(job_id)
                job["stranded"] = True
                self.records[_flag(job["argv"],
                                   "--colocate-with")]["status"] = "FAILED"
            if job_id in self.stranded:
                # Unschedulable, so never done: each call just times out.
                return 3, {"outcome": "timed_out"}
        rc = self.client_wait_rc.get(sid, 0)
        return rc, {"outcome": "failure_logged" if rc else "reached"}

    def artifacts(self, job, out_dir):
        if job.get("stranded"):
            return  # Never scheduled: it wrote nothing.
        argv = job["argv"]
        if "--colocate-with" not in argv:
            plan_spec = next(
                (argv[i + 1]
                 for i in range(len(argv) - 1) if argv[i] == "--input"
                 and argv[i + 1].endswith(":sweep_injob_plan.json")), None)
            if not plan_spec:
                return
            plan_data = json.loads(
                pathlib.Path(plan_spec.split(":", 1)[0]).read_text())
            for shape in plan_data["shapes"]:
                sid = shape["id"]
                base = out_dir / "shards" / sid / serving_sweep.CLIENT_DIR
                base.mkdir(parents=True, exist_ok=True)
                if sid in self.no_summary:
                    (base / "client.json").write_text('{"error": "missing"}\n')
                    (base / "exit_code").write_text("1\n")
                    continue
                isl, osl = (
                    int(x)
                    for x in _flag(shape["argv"], "--isl-osl").split(":"))
                summary = {
                    "status":
                    "ok",
                    "base_url":
                    _flag(shape["argv"], "--base-url"),
                    "model":
                    "m",
                    "settings": {
                        "seed": int(_flag(shape["argv"], "--seed")),
                        "stop_on_failure": False
                    },
                    "cells": [{
                        "cell": f"isl{isl}_osl{osl}_c1",
                        "isl": isl,
                        "osl": osl,
                        "concurrency": 1,
                        "status": "ok",
                        "metrics": {
                            "output_tokens_per_s": {
                                "values": [100.0],
                                "mean": 100.0
                            }
                        }
                    }],
                }
                if sid in self.lost_once:
                    summary["error"] = "server died mid-shape"
                (base / "summary.json").write_text(json.dumps(summary))
                (base / "summary.md").write_text(f"# {sid}\n")
                (base / "client.json").write_text("{}\n")
                (base / "exit_code").write_text("0\n")
            return
        base = out_dir / serving_sweep.CLIENT_DIR
        sid = self.sid(argv)
        server = self.records[_flag(argv, "--colocate-with")]
        base.mkdir(parents=True, exist_ok=True)

        def client_failed(error, code):
            (base / "client.json").write_text(json.dumps({"error": error}))
            (base / "exit_code").write_text(f"{code}\n")

        if sid in self.lost_once:
            self.lost_once.discard(sid)
            server["status"] = "FAILED"
            return client_failed("server stopped answering", 2)
        if sid in self.health_timeout_once:
            self.health_timeout_once.discard(sid)
            return client_failed(
                f"{_flag(argv, '--base-url')}/health (or /healthcheck) did "
                "not answer within 60s", 2)
        if not server["serve"]:
            return client_failed("unreachable", 2)
        if "--interpreter" in argv:
            return client_failed("bash: syntax error", 2)
        if sid in self.setup_error:
            return client_failed("no tokenizer here", 2)
        if sid in self.no_summary:
            return None
        # As the client does: every concurrency, filtered, seeded by place.
        isl, osl = (int(x) for x in _flag(argv, "--isl-osl").split(":"))
        conc = sorted(
            {int(x)
             for x in _flag(argv, "--concurrency").split(",")})
        limit = _flag(argv, "--max-concurrency-limit")
        kept, cells = serving_benchmark.filter_c_range(
            isl,
            osl,
            conc,
            max_model_len=MODEL["max_model_len"],
            max_concurrency_limit=int(limit) if limit else None,
            avoid_rules=serving_benchmark.parse_avoid_rules(
                _flag(argv, "--avoid") or ""),
            only_cells=serving_benchmark.parse_avoid_rules(
                _flag(argv, "--only-cells") or "", "--only-cells"))
        seed = int(_flag(argv, "--seed"))
        resumed = {}
        if _flag(argv, "--resume-cells"):
            local = next(
                i.rsplit(":", 1)[0] for i in _flags(argv, "--input")
                if i.endswith(":" + _flag(argv, "--resume-cells")))
            resumed = {
                c["cell"]: c
                for c in json.loads(pathlib.Path(local).read_text())["cells"]
            }
        measured = []
        for c in kept:
            name = f"isl{isl}_osl{osl}_c{c}"
            if name in resumed:
                cells.append({**resumed[name], "resumed": True})
                continue
            measured.append(name)
            cells.append({
                "cell": name,
                "isl": isl,
                "osl": osl,
                "concurrency": c,
                "status": "ok",
                "seed": seed + conc.index(c),
                "metrics": {
                    "output_tokens_per_s": {
                        "mean": 100.0 * c,
                        "values": [100.0 * c]
                    }
                },
                "replicates": []
            })
        with self.lock:
            self.ran.setdefault(sid, []).append(measured)
        settings = {
            "engine": "vllm",
            "num_prompts": _flag(argv, "--num-prompts"),
            "seed": seed,
            "stop_on_failure": False
        }
        if _flag(argv, "--only-cells"):
            settings["only_cells"] = _flag(argv, "--only-cells")
        if sid in self.lost_after_first:
            self.lost_after_first.discard(sid)
            server["status"] = "FAILED"
            first = next(i for i, c in enumerate(cells) if c["status"] == "ok")
            lost = [{
                **c, "status": "skipped",
                "error": "not run: the server stopped answering"
            } for c in cells[first + 1:]]
            (base / "summary.json").write_text(
                json.dumps({
                    "status":
                    "failed",
                    "error":
                    "the server stopped answering http://x:8000"
                    f"/health during {cells[first]['cell']}",
                    "settings":
                    settings,
                    "cells":
                    cells[:first + 1] + lost,
                }))
            return
        (base / "summary.json").write_text(
            json.dumps({
                "status": "ok",
                "error": None,
                "model": MODEL,
                "base_url": _flag(argv, "--base-url"),
                "client": "vllm",
                "environment": {
                    "python_version": "3.12.3",
                    "engine_version": "0.8.5",
                },
                "settings": settings,
                "cells": cells,
                "warnings": [f"note from {sid}"]
            }))
        if sid in self.partial_once:
            # serving_benchmark.py's summary after its first cell, as it
            # comes back when the client's job ends before the last.
            if self.partial_once.pop(sid):
                server["status"] = "FAILED"
            (base / "summary.json").write_text(
                json.dumps({
                    "status": "partial",
                    "error": None,
                    "settings": settings,
                    "cells": cells[:1]
                }))

    def clients(self):
        return [j for j in self.records.values() if j["client"]]

    def servers_started(self):
        return [
            k for k, j in self.records.items()
            if not j["client"] and not k.startswith("lead-")
        ]


class SweepCase(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.slots = self.root / "parallel.json"
        self.runs = 0
        self.declared = (GKE, GKE)

    def plan(self, *extra, client=CLIENT):
        return serving_sweep.make_plan(list(client) + list(extra), 9216)

    def make_slots(self,
                   n,
                   profiles=None,
                   backend_capabilities=None,
                   profile_hardware=None):
        """The profiles' pool ones declare `n` slots; the sweep given those
        profiles is given these, and opens the same slots itself."""
        source = profiles or GKE
        self.declared = (source, _declaring(source, n))
        tpu_slots.open_slots(self.slots,
                             self.declared[1],
                             backend_capabilities=backend_capabilities,
                             profile_hardware=profile_hardware)

    def sweep(self,
              plan,
              compute,
              *extra,
              leader=("lead-1", ),
              profiles=None,
              active="gke",
              backend_capabilities=None,
              profile_hardware=None):
        self.runs += 1
        argv = [
            "run", "--runtime", "rt", "--name", "gemma", "--port", "8000",
            "--recipe", "launch_vllm.sh", "--slots",
            str(self.slots), "--out-dir",
            str(self.root / f"bench{self.runs}"), "--start-timeout", "5",
            "--shape-timeout", "5"
        ]
        for job in leader:
            argv += ["--leader", job]
        if leader:
            argv += ["--leader-profile", active]
        args = serving_sweep.parse_args(argv + list(extra) + ["--"] +
                                        plan["client_args"])
        source, declared = self.declared
        if profiles is None or profiles is source:
            profiles = declared
        return serving_sweep.Sweep(args,
                                   plan,
                                   compute,
                                   profiles,
                                   active,
                                   backend_capabilities=backend_capabilities,
                                   profile_hardware=profile_hardware)

    def run_quietly(self, sweep):
        with contextlib.redirect_stderr(io.StringIO()):
            return sweep.run()

    def slots_free(self):
        state = json.loads(self.slots.read_text(encoding="utf-8"))
        return all(e["job"] is None for e in state["resources"].values())


class TestPlan(SweepCase):

    def test_the_plan_reads_the_clients_own_flags(self):
        plan = self.plan("--max-concurrency-limit",
                         "32",
                         "--avoid",
                         "8192:*:8",
                         "--replicates",
                         "2",
                         client=[
                             "--isl-osl", "1024:1024,1024:8192,8192:2048",
                             "--concurrency", "1,8,64", "--seed", "42"
                         ])
        by_id = {s["id"]: s for s in plan["shapes"]}
        self.assertEqual(by_id["isl1024_osl1024"]["c_range"], [1, 8])
        self.assertTrue(
            all("max_model_len" in c["error"]
                for c in by_id["isl8192_osl2048"]["skipped"]))
        self.assertEqual(plan["queue"], ["isl1024_osl8192", "isl1024_osl1024"])
        # Three concurrencies x two replicates per shape before it.
        self.assertEqual([s["seed"] for s in plan["shapes"]], [42, 48, 54])
        # Unset, prompts scale with concurrency, as in the client.
        self.assertIsNone(plan["settings"]["num_prompts"])
        self.assertEqual(plan["settings"]["sweep_mode"], "exploratory")
        fixed = self.plan(client=[
            "--isl-osl", "1024:1024", "--concurrency", "64", "--num-prompts",
            "200"
        ])
        scaled = self.plan(
            client=["--isl-osl", "1024:1024", "--concurrency", "64"])
        self.assertGreater(scaled["shapes"][0]["cost"],
                           fixed["shapes"][0]["cost"])

    def test_flags_a_sweep_cannot_honour_are_refused(self):
        for bad in (["--isl-osl", "1024:1024,1024:1024"
                     ], ["--isl-osl", "1024:1024", "--base-url",
                         "http://x"], ["--isl-osl", "1024:1024", "--profile"],
                    ["--isl-osl", "1024:1024", "--no-such-flag"
                     ], ["--workload", "agentx", "--concurrency", "1"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.plan(client=bad)


class TestRun(SweepCase):

    def test_a_sweep_runs_every_shape_once_on_servers_that_serve(self):
        # No parallel.json yet: the sweep writes it from the profile's slots.
        two = gke()
        two["params"] = {**two["params"], "slots": 2}
        fake = FakeCompute(delay=0.01, client_delay=0.1)
        sweep = self.sweep(self.plan(),
                           fake,
                           "--server-submit-arg=--shm-size-gb=128",
                           "--server-input",
                           "deployments.json",
                           "--server-image",
                           "registry.example/patched@sha256:f",
                           profiles={"gke": two})
        merged = self.run_quietly(sweep)
        self.assertTrue(self.slots.exists())
        self.assertEqual(merged["status"], "ok")
        self.assertEqual(len(merged["cells"]), 9)
        ran = {_flag(j["argv"], "--isl-osl"): j for j in fake.clients()}
        self.assertEqual(len(fake.clients()), 3)
        self.assertEqual(
            {
                k: int(_flag(j["argv"], "--seed"))
                for k, j in ran.items()
            }, {
                "1024:1024": 0,
                "1024:8192": 3,
                "8192:1024": 6
            })
        for job in fake.clients():
            argv = job["argv"]
            self.assertEqual(_flag(argv, "--base-url"),
                             f"http://{_flag(argv, '--colocate-with')}:8000")
            self.assertEqual(_flag(argv, "--concurrency"), "1,8,64")
            self.assertEqual(_flags(argv, "--isl-osl"),
                             [_flag(argv, "--isl-osl")])
            self.assertEqual(_flag(argv, "--num-prompts"), "50")
            self.assertNotIn("--interpreter", argv)
            recipe = pathlib.Path(_flag(argv, "--recipe"))
            self.assertEqual(recipe.name, "serving_sweep_client.sh")
            self.assertTrue(recipe.is_file())
            shipped = {i.rsplit(":", 1)[1] for i in _flags(argv, "--input")}
            self.assertEqual(
                shipped, {
                    "serving_benchmark.py", "fetch_weights.py",
                    "benchmark_fastapi_server.py"
                })
        followers = fake.servers_started()
        self.assertEqual(len(followers), 2)
        for job_id in followers:
            argv = fake.records[job_id]["argv"]
            self.assertIn("--serve", argv)
            self.assertIn("--shm-size-gb=128", argv)
            self.assertEqual(_flag(argv, "--image"),
                             "registry.example/patched@sha256:f")
            self.assertEqual(_flags(argv, "--input"), ["deployments.json"])
        self.assertTrue(
            {_flag(j["argv"], "--colocate-with")
             for j in fake.clients()} & set(followers))
        self.assertEqual(sorted(fake.cancelled), sorted(followers))
        self.assertTrue(self.slots_free())
        self.assertEqual({s["hardware"]
                          for s in merged["servers"]},
                         {"tpu7x|2x2x1|4|registry.example/patched@sha256:f"})
        self.assertEqual(
            merged["environment"],
            {
                "python_version": "3.12.3",
                "engine_version": "0.8.5",
                "image": "registry.example/patched@sha256:f",
                "image_digest": "sha256:f",
            },
        )
        self.assertEqual(len(merged["warnings"]), 3)

    def test_servers_are_at_most_one_per_shape_and_the_slots(self):
        for slots, shapes, started in ((1, "1024:1024,1024:8192,8192:1024", 1),
                                       (4, "1024:1024,1024:8192", 1)):
            with self.subTest(slots=slots, shapes=shapes):
                self.make_slots(slots)
                fake = FakeCompute()
                self.run_quietly(
                    self.sweep(
                        self.plan(
                            client=["--isl-osl", shapes, "--concurrency", "1"
                                    ]), fake))
                self.assertEqual(len(fake.servers_started()), started)

    def test_followers_wait_for_the_first_server_however_it_ends(self):
        for raises in (False, True):
            with self.subTest(first_raises=raises):
                self.make_slots(3)
                fake = FakeCompute(delay=0.05,
                                   raise_on_submit={"gemma-s1"} if raises else
                                   ())
                sweep = self.sweep(self.plan(), fake, leader=())
                done = {}
                runner = threading.Thread(
                    target=lambda: done.update(merged=self.run_quietly(sweep)),
                    daemon=True)
                runner.start()
                runner.join(30)
                self.assertFalse(runner.is_alive(), "the sweep hung")
                self.assertEqual(done["merged"]["status"], "ok")
                if not raises:
                    first, *rest = sorted(fake.servers_started(),
                                          key=fake.submitted_at.get)
                    for job_id in rest:
                        self.assertGreaterEqual(fake.submitted_at[job_id],
                                                fake.ready[first])
                self.assertTrue(self.slots_free())

    def test_each_failure_stays_with_its_own_shape(self):
        first = self.plan()["queue"][0]
        cases = {
            "a follower never serves":
            dict(fail_start={"gemma-s2"}),
            "a client submit fails once":
            dict(client_submit_fails={first: 1}),
            "a server is lost mid-shape":
            dict(lost_once={first}, client_delay=0.05),
            "a client's node is lost with its server":
            dict(partial_once={first: True}, client_delay=0.05),
            "a client ends mid-shape, its server serving":
            dict(partial_once={first: False}),
            "a client submit keeps failing":
            dict(client_submit_fails={first: 9}),
            "a client cannot start":
            dict(setup_error={first}),
            "a client wait ends badly":
            dict(client_wait_rc={first: 2}, no_summary={first}),
            "a client is stranded by its server's node":
            dict(stranded_once={first}),
        }
        # Which shape fails, and how often it was tried.
        expect = {
            "a follower never serves": ("ok", None, 1),
            "a client submit fails once": ("ok", None, 2),
            "a server is lost mid-shape": ("ok", None, 2),
            "a client's node is lost with its server": ("ok", None, 2),
            "a client ends mid-shape, its server serving": ("ok", None, 2),
            "a client submit keeps failing":
            ("failed", first, serving_sweep.SHAPE_TRIES),
            "a client cannot start": ("failed", first, 1),
            "a client wait ends badly": ("failed", first, 1),
            "a client is stranded by its server's node": ("ok", None, 2),
        }
        for name, knobs in cases.items():
            with self.subTest(name):
                self.make_slots(2)
                fake = FakeCompute(delay=0.01, **knobs)
                sweep = self.sweep(self.plan(), fake)
                merged = self.run_quietly(sweep)
                status, failed, tries = expect[name]
                self.assertEqual(merged["status"], status)
                self.assertEqual(sweep.shapes[first]["attempts"], tries)
                states = {s: v["state"] for s, v in sweep.shapes.items()}
                self.assertEqual([s for s, v in states.items() if v != "done"],
                                 [failed] if failed else [])
                self.assertTrue(self.slots_free())
                if name == "a client wait ends badly":
                    client = sweep.shapes[first]["job_id"]
                    self.assertIn(client, fake.cancelled)
                    self.assertTrue(
                        all("--no-default-fail-patterns" in c
                            for c in fake.calls if c[:2] == ("job", "wait")
                            and _flag(list(c), "--job-id") == client))
                if name == "a client cannot start":
                    self.assertIn("could not start",
                                  sweep.shapes[first]["error"])
                    self.assertNotIn("lost",
                                     {s["state"]
                                      for s in merged["servers"]})

    def test_an_exception_or_a_stale_file_fails_only_its_shape(self):
        self.make_slots(1)
        plan = self.plan()
        first = plan["queue"][0]
        fake = FakeCompute(delay=0.01, no_summary={first})
        sweep = self.sweep(plan, fake)
        stale = sweep.out / "shards" / first / serving_sweep.CLIENT_DIR
        stale.mkdir(parents=True)
        (stale / "summary.json").write_text('{"status": "ok", "cells": []}')
        real = fake.artifacts

        def broken(job, out_dir):
            if FakeCompute.sid(job["argv"]) == "isl8192_osl1024":
                raise RuntimeError("disk full")
            real(job, out_dir)

        fake.artifacts = broken
        merged = self.run_quietly(sweep)
        self.assertEqual(sweep.shapes[first]["state"], "failed")
        self.assertFalse((stale / "summary.json").exists())
        self.assertIn("disk full", merged["error"])
        with self.assertRaises(ValueError):
            serving_sweep.Sweep(sweep.args, plan, FakeCompute(), GKE,
                                "gke").run()

    def test_leaders_are_used_only_when_a_client_can_reach_them(self):
        profiles = {"gke": gke(), "v6e": gke("tpu-v6e-slice", "2x4")}
        self.make_slots(1, profiles)
        fake = FakeCompute(delay=0.01)
        fake.add_server("lead-quiet", serve=False)
        sweep = self.sweep(self.plan(),
                           fake,
                           profiles=profiles,
                           leader=("lead-1", "lead-2@gke", "lead-quiet",
                                   "lead-3@v6e", "lead-gone"))
        fake.add_server("lead-3")
        merged = self.run_quietly(sweep)
        self.assertEqual(merged["status"], "ok")
        why = {i["job_id"]: i["why"] for i in sweep.ignored}
        self.assertIn("--serve", why["lead-quiet"])
        self.assertIn("another kind", why["lead-3"])
        self.assertIn("not a job of this run", why["lead-gone"])
        used = {_flag(j["argv"], "--colocate-with") for j in fake.clients()}
        self.assertTrue(used <= {"lead-1", "lead-2"})
        self.assertFalse({"lead-1", "lead-2"} & set(fake.cancelled))

    def test_a_server_past_its_budget_takes_no_new_shape(self):
        old = (datetime.datetime.now(datetime.timezone.utc) -
               datetime.timedelta(hours=2)).isoformat()
        for name, record_start, extra in (("age from its record", old, []),
                                          ("age from the flag", None,
                                           ["--leader-age-s", "7200"])):
            with self.subTest(name):
                self.make_slots(1)
                fake = FakeCompute(delay=0.01)
                fake.add_server("lead-1", start_time=record_start)
                sweep = self.sweep(self.plan(), fake, "--server-budget-s",
                                   "3600", *extra)
                merged = self.run_quietly(sweep)
                servers = {s["label"]: s for s in merged["servers"]}
                self.assertEqual(servers["leader"]["state"], "budget spent")
                self.assertEqual({s["server"]
                                  for s in sweep.shapes.values()}, {"s2"})

    def test_a_requeued_server_counts_its_budget_from_its_restart(self):
        """The budget counts from the start `job status` reports.

        Kueue preempted a server and started it again, which gave it a new
        time limit; counted from its submit, the sweep skipped the shapes
        left after the requeue.
        """
        now = datetime.datetime.now(datetime.timezone.utc)
        old = (now - datetime.timedelta(hours=2)).isoformat()
        # As Kubernetes writes it.
        fresh = (now -
                 datetime.timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        cases = [
            # (record's start, job status's start, the leader's last state)
            (old, fresh, "serving"),
            (fresh, old, "budget spent"),
        ]
        for record_start, running_since, state in cases:
            with self.subTest(state):
                self.make_slots(1)
                fake = FakeCompute(delay=0.01)
                fake.add_server("lead-1",
                                start_time=record_start,
                                running_since=running_since)
                sweep = self.sweep(self.plan(), fake, "--server-budget-s",
                                   "3600", "--max-servers", "1")
                merged = self.run_quietly(sweep)
                servers = {s["label"]: s for s in merged["servers"]}
                self.assertEqual(servers["leader"]["state"], state)
                done = {
                    sid
                    for sid, shape in sweep.shapes.items()
                    if shape["state"] == "done"
                }
                want = set(sweep.shapes) if state == "serving" else set()
                self.assertEqual(done, want)

    def test_a_backend_that_cannot_serve_side_by_side_is_refused(self):
        profiles = {"vm": {"backend": "gce_tpu_vm", "params": {}}}

        def turned_away():
            sweep = self.sweep(self.plan(),
                               FakeCompute(),
                               leader=(),
                               profiles=profiles,
                               active="vm")
            with self.assertRaises(ValueError) as refused:
                sweep.run()
            return str(refused.exception)

        # No parallel.json yet: refused before creating one, saying how to
        # measure instead.
        said = turned_away()
        self.assertIn("one after another", said)
        self.assertIn("found: gce_tpu_vm", said)
        self.assertFalse(self.slots.exists())
        # Even with the VM slot held, refusal stays ValueError (not Refused)
        # and leaves the holder intact.
        tpu_slots.open_slots(self.slots, profiles)
        holder = "tpu-serving-bench:onboard-serve-1:baseline"
        tpu_slots.claim(self.slots, holder)
        self.assertEqual(turned_away(), said)
        self.assertEqual(
            json.loads(self.slots.read_text(
                encoding="utf-8"))["resources"]["vm"]["job"], holder)

    def test_a_leader_on_another_backend_is_refused_beside_a_gke_job_profile(
            self):
        """The session can run servers side by side; this leader's profile cannot."""
        profiles = {
            "gke": gke(),
            "vm": {
                "backend": "gce_tpu_vm",
                "params": {}
            }
        }
        self.make_slots(2, profiles)
        sweep = self.sweep(self.plan(),
                           FakeCompute(),
                           profiles=profiles,
                           active="vm")
        with self.assertRaises(ValueError) as refused, \
                contextlib.redirect_stderr(io.StringIO()):
            sweep.run()
        self.assertIn("server leader is on profile 'vm'",
                      str(refused.exception))
        self.assertIn("one after another", str(refused.exception))
        self.assertTrue(self.slots_free())

    def test_a_stop_cancels_clients_and_servers_once_and_cleanup_finishes(
            self):
        self.make_slots(1)
        fake = FakeCompute(delay=0.2)
        sweep = self.sweep(self.plan(), fake)
        stopper = threading.Timer(0.3, sweep.stop.set)
        stopper.start()
        sweep.stop_requested = True
        merged = self.run_quietly(sweep)
        stopper.cancel()
        self.assertIn("not_run", {s["state"] for s in sweep.shapes.values()})
        self.assertEqual(merged["status"], "failed")
        self.assertTrue(self.slots_free())
        follower = next(s for s in sweep.servers if s["owned"])
        sweep.stop_server(follower)
        self.assertEqual(fake.cancelled.count(follower["job_id"]), 1)
        # A run that died first: cleanup cancels what it left, from its file.
        held = tpu_slots.claim(self.slots, "serving-sweep:gemma:s9")
        dead = self.root / "dead"
        dead.mkdir()
        (dead / "sweep_status.json").write_text(
            json.dumps({
                "slots":
                str(self.slots),
                "servers": [{
                    "label": "leader",
                    "job_id": "lead-1",
                    "owned": False
                }, {
                    "label": "s9",
                    "job_id": "gemma-s9-7",
                    "owned": True,
                    "resource": held["resource"],
                    "holder": "serving-sweep:gemma:s9"
                }, {
                    "label": "s3",
                    "job_id": "gemma-s3-8",
                    "owned": True,
                    "released": True
                }]
            }))
        # Failed cancel keeps the slot and leaves `released` unset so retries run.
        fail_res = serving_sweep.cleanup(
            dead,
            lambda *a, **_kw: (1, {
                "error": "denied"
            }) if a[:2] == ("job", "cancel") else (0, {}),
            None,
        )
        self.assertEqual(
            (fail_res["status"], fail_res["failed"]),
            ("error", {
                "gemma-s9-7": "denied"
            }),
        )
        self.assertFalse(self.slots_free())
        fake = FakeCompute()
        result = serving_sweep.cleanup(dead, fake, None)
        self.assertEqual(
            (result["status"], result["cancelled"], fake.cancelled),
            ("ok", ["gemma-s9-7"], ["gemma-s9-7"]))
        self.assertTrue(self.slots_free())
        saved = json.loads((dead / "sweep_status.json").read_text())
        self.assertTrue(
            next(s for s in saved["servers"]
                 if s["label"] == "s9")["released"])

    def test_many_shapes_on_many_servers_each_run_exactly_once(self):
        self.make_slots(6)
        shapes = ",".join(f"{128 * i}:{64 * i}" for i in range(1, 13))
        fake = FakeCompute(delay=0.005)
        sweep = self.sweep(
            self.plan(client=["--isl-osl", shapes, "--concurrency", "1,8"]),
            fake, "--max-servers", "7")
        self.assertEqual(self.run_quietly(sweep)["status"], "ok")
        ran = [_flag(j["argv"], "--isl-osl") for j in fake.clients()]
        self.assertEqual((len(ran), len(set(ran))), (12, 12))

    def test_exit_codes_tell_a_failed_shape_from_no_server(self):
        plan = self.plan()
        for name, knobs, leader, code in (
            ("every client failed", dict(no_summary=set(plan["queue"])),
             ("lead-1", ), serving_sweep.EXIT_FAILED),
            ("no server served", dict(fail_start={"gemma-s1", "gemma-s2"}), (),
             serving_sweep.EXIT_SETUP)):
            with self.subTest(name):
                self.make_slots(2)
                sweep = self.sweep(plan, FakeCompute(**knobs), leader=leader)
                self.assertEqual(sweep.exit_code(self.run_quietly(sweep)),
                                 code)

    def test_a_run_with_nowhere_to_book_says_so_without_a_traceback(self):
        runtime = self.root / "rt"
        runtime.write_text(
            "#!/bin/sh\ncase \"$1\" in config) echo '{\"profiles\": {\"gke\":"
            " {\"backend\": \"gke_job\"}}, \"active_profile\": \"gke\"}';;\n"
            "compute) echo '[]';; esac\n",
            encoding="utf-8")
        runtime.chmod(0o755)
        out, printed = self.root / "nobook", io.StringIO()
        with unittest.mock.patch.dict(os.environ), \
                contextlib.redirect_stdout(printed), \
                contextlib.redirect_stderr(io.StringIO()):
            os.environ.pop("VMBENCH_STATE", None)
            code = serving_sweep.main([
                "run", "--runtime",
                str(runtime), "--name", "g", "--port", "8000", "--recipe",
                "r.sh", "--out-dir",
                str(out), "--"
            ] + CLIENT)
        self.assertEqual(code, serving_sweep.EXIT_SETUP)
        self.assertEqual(
            json.loads(printed.getvalue())["status"], "needs_input")
        self.assertEqual(
            json.loads((out / "sweep_result.json").read_text())["status"],
            "needs_input")


class TestHardware(SweepCase):

    PROFILES = {
        # A v6e cluster, and two profiles that reach v7x of one kind.
        "gke-v6e": gke("tpu-v6e-slice", "2x4"),
        "gke-v7x-a": gke("tpu7x", "2x2x1"),
        "gke-v7x-b": gke("tpu7x", "2x2x1"),
    }

    def run_on(self, fake, active, leader=("lead-1", )):
        sweep = self.sweep(self.plan(),
                           fake,
                           leader=leader,
                           profiles=self.PROFILES,
                           active=active)
        return sweep, self.run_quietly(sweep)

    def kinds(self, fake):
        return {
            tpu_slots.hardware_key(self.PROFILES[fake.records[k]["profile"]])
            for k in fake.servers_started()
        }

    def test_followers_are_the_leaders_kind_on_any_profile_of_it(self):
        self.make_slots(1, self.PROFILES)
        tpu_slots.claim(self.slots,
                        "tpu-model-onboarding:g",
                        profile="gke-v7x-a")
        fake = FakeCompute(delay=0.01)
        sweep, merged = self.run_on(fake, "gke-v7x-a")
        self.assertEqual(merged["status"], "ok")
        # v7x-a's slot is the leader's: the follower runs on v7x-b, and the
        # free v6e slot is left alone.
        self.assertEqual(
            [fake.records[k]["profile"] for k in fake.servers_started()],
            ["gke-v7x-b"])
        self.assertEqual({s["hardware"] for s in merged["shards"]}, {V7X})

    def test_without_a_leader_the_first_server_goes_to_the_most_free_kind(
            self):
        self.make_slots(1, self.PROFILES)
        fake = FakeCompute(delay=0.01)
        _, merged = self.run_on(fake, "gke-v6e", leader=())
        self.assertEqual(merged["status"], "ok")
        self.assertEqual(self.kinds(fake), {V7X})

    def test_a_free_slot_on_another_backend_is_never_the_sweeps(self):
        """The session books slots for every profile; a sweep runs on gke_job."""
        profiles = {
            # Two stateful slots of a key that, with no image, sorts before
            # the gke_job one: the most-available kind, were it the sweep's
            # to take.
            "a-pod": {
                "backend": "gke_pod",
                "params": {}
            },
            "a-vm": {
                "backend": "gce_tpu_vm",
                "params": {}
            },
            "gke": {
                **gke(),
                "params": {
                    **gke()["params"],
                    "slots": 2,
                },
            },
        }
        tpu_slots.open_slots(self.slots,
                             profiles,
                             inspect=lambda _: {
                                 "accelerator": "tpu7x",
                                 "topology": "2x2x1",
                                 "chips": 4,
                             })
        fake = FakeCompute(delay=0.01)
        sweep = self.sweep(self.plan(), fake, leader=(), profiles=profiles)
        merged = self.run_quietly(sweep)
        self.assertEqual(merged["status"], "ok")
        self.assertEqual(
            [fake.records[k]["profile"] for k in fake.servers_started()],
            ["gke", "gke"])
        self.assertEqual({s["hardware"] for s in merged["shards"]}, {V7X})
        # With its two gke_job slots held, a third server is refused rather
        # than put on the other backend's free ones.
        for holder in ("x:1", "x:2"):
            tpu_slots.claim(self.slots, holder, profile="gke")
        with self.assertRaises(tpu_slots.Refused):
            sweep.claim("serving-sweep:gemma:s9", None, None)

    def test_capability_parallel_backend_claims_only_its_own_slots(self):
        """A capability-declared parallel backend passes fail-fast and claims
        only parallel-capable slots, leaving single-target slots free."""
        profiles = {
            "a-vm": {
                "backend": "gce_tpu_vm",
                "params": {},
            },
            "ext-prof": {
                "backend": "ext_batch",
                "params": {
                    "slots": 2,
                    "image": IMAGE,
                },
            },
        }
        caps = {
            "gce_tpu_vm": {
                "slot_mode": "single",
                "supports_parallel_sweep": False,
            },
            "ext_batch": {
                "slot_mode": "pool",
                "supports_parallel_sweep": True,
                "injob_sweep_client": True,
                "injob_output_dirs": ["/ext-outputs"],
            },
        }
        profile_hw = {"ext-prof": V7X}
        fake = FakeCompute(delay=0.01)
        sweep = self.sweep(self.plan(),
                           fake,
                           leader=(),
                           profiles=profiles,
                           backend_capabilities=caps,
                           profile_hardware=profile_hw)
        merged = self.run_quietly(sweep)
        self.assertEqual(merged["status"], "ok")
        self.assertEqual(
            [fake.records[k]["profile"] for k in fake.servers_started()],
            ["ext-prof", "ext-prof"])
        # Hold both pool slots; a third claim is refused rather than taking a-vm.
        for holder in ("x:1", "x:2"):
            tpu_slots.claim(self.slots, holder, profile="ext-prof")
        with self.assertRaises(tpu_slots.Refused):
            sweep.claim("serving-sweep:gemma:s9", None, None)

    def test_shapes_measured_on_two_kinds_are_not_one_sweep(self):
        self.make_slots(2, self.PROFILES)
        sweep, _ = self.run_on(FakeCompute(delay=0.01), "gke-v6e")
        follower = next(s for s in sweep.servers if s["owned"])
        follower["hardware"] = V7X
        next(iter(sweep.shapes.values()))["server"] = follower["label"]
        merged = serving_sweep.merge(sweep.plan, sweep.out, sweep.shapes,
                                     sweep.servers)
        self.assertIn("more than one kind of TPU", merged["error"])


class TestPatchesAndPins(SweepCase):
    """--patch, --hardware and --keep-servers: an arm of a patched A/B."""

    def patches(self, *names):
        paths = []
        for name in names:
            path = self.root / "patches" / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(f"patch {name}\n")
            paths.append(path)
        return paths

    def test_patches_ship_in_order_to_every_server(self):
        self.make_slots(2)
        first, second = self.patches("02-gate.py", "01-rpa.patch")
        fake = FakeCompute(delay=0.01)
        sweep = self.sweep(self.plan(),
                           fake,
                           "--server-input",
                           "serve_vllm.sh",
                           "--patch",
                           str(first),
                           "--patch",
                           str(second),
                           leader=())
        merged = self.run_quietly(sweep)
        self.assertEqual(merged["status"], "ok")
        started = fake.servers_started()
        self.assertEqual(len(started), 2)
        listing = sweep.out / "vllm_patches.txt"
        self.assertEqual(listing.read_text(), "02-gate.py\n01-rpa.patch\n")
        for job_id in started:
            inputs = _flags(fake.records[job_id]["argv"], "--input")
            self.assertEqual(inputs[0], "serve_vllm.sh")
            self.assertEqual(inputs[1:], [
                f"{first}:02-gate.py", f"{second}:01-rpa.patch",
                f"{serving_sweep.APPLIER}:apply_vllm_patch.sh",
                f"{listing}:vllm_patches.txt"
            ])
        self.assertEqual(merged["patches"], [str(first), str(second)])
        self.assertEqual(merged["patch_sha256"], [
            hashlib.sha256(p.read_bytes()).hexdigest() for p in (first, second)
        ])
        status = json.loads((sweep.out / "sweep_status.json").read_text())
        self.assertEqual(status["patches"], [str(first), str(second)])
        # A summary merged again from the status keeps the patches' hashes.
        with unittest.mock.patch("sys.stdout", new=io.StringIO()):
            serving_sweep.main(["merge", "--out-dir", str(sweep.out)])
        again = json.loads((sweep.out / serving_sweep.CLIENT_DIR /
                            "summary.json").read_text())
        self.assertEqual(again["patch_sha256"], merged["patch_sha256"])
        # A leader's patches are unknown, so a patched arm takes none.
        with self.assertRaises(SystemExit), \
                unittest.mock.patch("sys.stderr", new=io.StringIO()):
            self.sweep(self.plan(), fake, "--patch", str(first))

    def test_the_patch_list_is_readable_by_another_user(self):
        """compute's kubectl may run as another user, reading every --input.

        The list was left 0600, as mkstemp creates it, so building the first
        server's ConfigMap failed with permission denied.
        """
        self.make_slots(1)
        patch = self.patches("01-rpa.patch")[0]
        sweep = self.sweep(self.plan(),
                           FakeCompute(delay=0.01),
                           "--patch",
                           str(patch),
                           leader=())
        self.assertEqual(self.run_quietly(sweep)["status"], "ok")
        listing = sweep.out / "vllm_patches.txt"
        self.assertEqual(listing.read_text(), "01-rpa.patch\n")
        self.assertEqual(listing.stat().st_mode & 0o777, 0o644)

    def test_no_patch_leaves_the_outputs_as_they_were(self):
        self.make_slots(2)
        sweep = self.sweep(self.plan(), FakeCompute(delay=0.01))
        merged = self.run_quietly(sweep)
        status = json.loads((sweep.out / "sweep_status.json").read_text())
        for out in (merged, status):
            self.assertNotIn("patches", out)
            self.assertNotIn("hardware", out)
        self.assertFalse((sweep.out / "vllm_patches.txt").exists())

    def test_two_patches_of_one_name_are_refused(self):
        self.make_slots(1)
        a = self.patches("x.patch")[0]
        b = self.root / "other" / "x.patch"
        b.parent.mkdir()
        b.write_text("other\n")
        sweep = self.sweep(self.plan(),
                           FakeCompute(),
                           "--patch",
                           str(a),
                           "--patch",
                           str(b),
                           leader=())
        with self.assertRaises(ValueError):
            sweep.run()
        # A --server-input with no REMOTE lands under its own name, as
        # compute reads it, so it clashes with a patch of that name too.
        sweep = self.sweep(self.plan(),
                           FakeCompute(),
                           "--server-input",
                           str(b),
                           "--patch",
                           str(a),
                           leader=())
        with self.assertRaises(ValueError):
            sweep.run()

    def test_a_patch_that_fails_stops_the_arm(self):
        # Not applying, or failing any other way, and even before the job
        # is seen running: every server would fail the same.
        for line, at in (("serve_vllm: patch does not apply: 02-gate.py",
                          "log:"),
                         ("serve_vllm: patch failed (exit 3): 02-gate.py",
                          "running")):
            with self.subTest(line=line, at=at):
                self.setUp()
                self.make_slots(3)
                bad = self.patches("02-gate.py")[0]
                fake = FakeCompute(fail_start={"gemma-s1"},
                                   fail_line=line,
                                   fail_at=at)
                sweep = self.sweep(self.plan(),
                                   fake,
                                   "--patch",
                                   str(bad),
                                   leader=())
                merged = self.run_quietly(sweep)
                self.assertEqual(len(fake.servers_started()), 1)
                server = merged["servers"][0]
                self.assertEqual(server["state"], "failed")
                self.assertIn(line.split(": ", 1)[1], server["error"])
                self.assertEqual(sweep.exit_code(merged),
                                 serving_sweep.EXIT_SETUP)
                self.assertEqual({s["state"]
                                  for s in sweep.shapes.values()}, {"not_run"})
                self.assertTrue(self.slots_free())

    def test_a_missing_patch_file_is_refused_with_every_slot_free(self):
        self.make_slots(2)
        sweep = self.sweep(self.plan(),
                           FakeCompute(),
                           "--patch",
                           str(self.root / "nope.patch"),
                           leader=())
        with self.assertRaises(ValueError):
            sweep.run()
        self.assertTrue(self.slots_free())

    def test_hardware_restricts_every_claim_and_leader(self):
        profiles = TestHardware.PROFILES
        self.make_slots(1, profiles)
        fake = FakeCompute(delay=0.01)
        # Most free slots are v7x; the pin keeps every server on v6e.
        sweep = self.sweep(self.plan(),
                           fake,
                           "--hardware",
                           V6E,
                           leader=(),
                           profiles=profiles,
                           active="gke-v7x-a")
        merged = self.run_quietly(sweep)
        self.assertEqual(merged["status"], "ok")
        self.assertEqual(
            {fake.records[k]["profile"]
             for k in fake.servers_started()}, {"gke-v6e"})
        self.assertEqual(merged["hardware"], V6E)
        # A leader of another kind is left out, not followed.
        self.make_slots(1, profiles)
        sweep = self.sweep(self.plan(),
                           FakeCompute(delay=0.01),
                           "--hardware",
                           V6E,
                           profiles=profiles,
                           active="gke-v7x-a")
        self.run_quietly(sweep)
        self.assertIn("--hardware", sweep.ignored[0]["why"])

    def test_kept_servers_outlive_the_sweep_until_cleanup(self):
        self.make_slots(2)
        fake = FakeCompute(delay=0.01)
        sweep = self.sweep(self.plan(), fake, "--keep-servers", leader=())
        merged = self.run_quietly(sweep)
        self.assertEqual(merged["status"], "ok")
        self.assertEqual(fake.cancelled, [])
        self.assertFalse(self.slots_free())
        status = json.loads((sweep.out / "sweep_status.json").read_text())
        kept = [s for s in status["servers"] if s.get("kept")]
        self.assertEqual(len(kept), 2)
        result = serving_sweep.cleanup(sweep.out, fake, None)
        self.assertEqual(sorted(result["cancelled"]),
                         sorted(s["job_id"] for s in kept))
        self.assertTrue(self.slots_free())
        for s in kept:
            self.assertEqual(
                (sweep.out / "servers" / f"{s['label']}.log").read_text(),
                f"log of {s['job_id']}\n")


class TestMerge(SweepCase):

    def test_a_merge_keeps_seeds_skips_warnings_and_the_plans_settings(self):
        self.make_slots(2)
        plan = self.plan("--avoid", "*:*:8")
        sweep = self.sweep(plan, FakeCompute(delay=0.01))
        merged = self.run_quietly(sweep)
        self.assertEqual(merged["status"], "ok")
        seeds = {
            c["cell"]: c.get("seed")
            for c in merged["cells"] if c["status"] == "ok"
        }
        # Where an unsharded sweep puts them: c=64 is third in its shape.
        self.assertEqual(
            (seeds["isl1024_osl1024_c64"], seeds["isl8192_osl1024_c64"]),
            (2, 8))
        self.assertEqual(
            sum(c["status"] == "skipped" for c in merged["cells"]), 3)
        self.assertEqual(sorted(merged["warnings"]),
                         sorted(f"{s}: note from {s}" for s in plan["queue"]))
        # Shapes with other settings are not one sweep.
        path = (sweep.out / "shards" / plan["queue"][0] /
                serving_sweep.CLIENT_DIR / "summary.json")
        summary = json.loads(path.read_text())
        summary["settings"]["num_prompts"] = 999
        path.write_text(json.dumps(summary))
        merged = serving_sweep.merge(plan, sweep.out, sweep.shapes,
                                     sweep.servers)
        self.assertIn("other settings", merged["error"])
        # With nothing measured, the settings are still the plan's.
        nothing = serving_sweep.merge(plan, self.root / "empty", {}, [])
        self.assertEqual(nothing["status"], "failed")
        self.assertEqual(nothing["settings"]["avoid"], "*:*:8")
        self.assertEqual(nothing["settings"]["sweep_mode"], "exploratory")

    def test_a_shape_the_plan_left_empty_fails_the_sweep_as_in_one_run(self):
        self.make_slots(2)
        plan = self.plan(
            client=["--isl-osl", "1024:1024,8192:2048", "--concurrency", "1"])
        merged = self.run_quietly(self.sweep(plan, FakeCompute()))
        self.assertEqual(merged["status"], "failed")
        self.assertIn("isl8192_osl2048", merged["error"])

    def test_mirror_refuses_to_write_through_a_symlink_the_agent_planted(self):
        out = self.root / "protected_out"
        (out / "shards" / "s1").mkdir(parents=True)
        source = out / "shards" / "s1" / "summary.json"
        source.write_bytes(b'{"ok": 1}\n')
        mirror = self.root / "workspace_mirror"
        mirror.mkdir()
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()

        # A directory on the relative path swapped for a symlink out of the
        # mirror, as the agent could do between two writes.
        (mirror / "shards").symlink_to(elsewhere, target_is_directory=True)
        with contextlib.redirect_stderr(io.StringIO()) as err:
            serving_sweep.mirror_file(out, mirror, source)
        self.assertIn("symlink", err.getvalue())
        self.assertEqual(list(elsewhere.rglob("*")), [])

        # The destination file itself as a symlink.
        (mirror / "shards").unlink()
        (mirror / "shards" / "s1").mkdir(parents=True)
        victim = self.root / "victim.json"
        victim.write_text("keep me")
        (mirror / "shards" / "s1" / "summary.json").symlink_to(victim)
        with contextlib.redirect_stderr(io.StringIO()):
            serving_sweep.mirror_file(out, mirror, source)
        self.assertEqual(victim.read_text(), "keep me")

        # A plain mirror copies bytes verbatim.
        (mirror / "shards" / "s1" / "summary.json").unlink()
        serving_sweep.mirror_file(out, mirror, source)
        self.assertEqual(
            (mirror / "shards" / "s1" / "summary.json").read_bytes(),
            b'{"ok": 1}\n')

    def test_mirror_dir_receives_plan_status_result_and_summaries(self):
        """One `run` through main(): every file the mirror promises arrives."""
        self.make_slots(2)
        fake = FakeCompute(delay=0.01)
        out = self.root / "cli_out"
        mirror = self.root / "cli_mirror"
        with (
                unittest.mock.patch.object(serving_sweep,
                                           "Compute",
                                           return_value=fake),
                unittest.mock.patch.object(serving_sweep.tpu_slots,
                                           "read_config",
                                           return_value={
                                               "profiles": self.declared[0],
                                               "active_profile": "gke",
                                           }),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
        ):
            rc = serving_sweep.main([
                "run",
                "--runtime",
                "rt",
                "--name",
                "gemma",
                "--port",
                "8000",
                "--recipe",
                "launch_vllm.sh",
                "--slots",
                str(self.slots),
                "--leader",
                "lead-1",
                "--out-dir",
                str(out),
                "--mirror-dir",
                str(mirror),
                "--",
                *CLIENT,
            ])
        self.assertEqual(rc, serving_sweep.EXIT_OK)
        for rel in (
                "sweep_plan.json",
                "sweep_status.json",
                "sweep_result.json",
                f"{serving_sweep.CLIENT_DIR}/summary.json",
                f"{serving_sweep.CLIENT_DIR}/summary.md",
        ):
            self.assertEqual((mirror / rel).read_bytes(),
                             (out / rel).read_bytes())
        plan = json.loads((out / "sweep_plan.json").read_text())
        for sid in plan["queue"]:
            shard_rel = (
                f"shards/{sid}/{serving_sweep.CLIENT_DIR}/summary.json")
            self.assertEqual((mirror / shard_rel).read_bytes(),
                             (out / shard_rel).read_bytes())


class TestWait(SweepCase):

    def test_wait_reports_ended_running_and_died_runs(self):
        ended, alive, dead = (self.root / n for n in ("a", "b", "c"))
        for out in (ended, alive, dead):
            out.mkdir()
        (ended / "sweep_result.json").write_text('{"status": "ok"}')
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        proc.wait()
        for out, pid in ((alive, os.getpid()), (dead, proc.pid)):
            (out / "sweep_status.json").write_text(
                json.dumps({
                    "pid": pid,
                    "shapes": {
                        "s1": {
                            "state": "done"
                        },
                        "s2": {
                            "state": "running"
                        }
                    }
                }))
        got = serving_sweep.wait([ended, alive, dead], max_secs=0)
        self.assertEqual(got["status"], "running")
        runs = {pathlib.Path(k).name: v for k, v in got["runs"].items()}
        self.assertEqual(runs["a"], {"ended": True, "status": "ok"})
        self.assertEqual((runs["b"]["status"], runs["b"]["shapes_done"],
                          runs["b"]["shapes"]), ("running", 1, 2))
        self.assertEqual((runs["c"]["ended"], runs["c"]["status"]),
                         (True, "died"))
        self.assertEqual(
            serving_sweep.wait([ended, dead], max_secs=0)["status"], "ended")
        # Dead before its first status (an argparse error, say): the pid
        # its launcher saved says so, rather than "starting" for ever.
        early = self.root / "d"
        early.mkdir()
        (early / "pid").write_text(f"{proc.pid}\n")
        self.assertEqual(serving_sweep.run_state(early), {
            "ended": True,
            "status": "died"
        })

    @unittest.skipUnless(os.path.isdir("/proc/self"), "needs /proc")
    def test_an_unreaped_run_is_died_not_running(self):
        # Nobody reaps it, as when a detached run belongs to a PID 1 that
        # never reaps; `kill -0` alone still finds the zombie.
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        self.addCleanup(proc.wait)
        stat = pathlib.Path(f"/proc/{proc.pid}/stat")
        for _ in range(100):
            if stat.read_text().rsplit(")", 1)[-1].split()[0] == "Z":
                break
            time.sleep(0.05)
        os.kill(proc.pid, 0)
        status, early = self.root / "s", self.root / "e"
        for out in (status, early):
            out.mkdir()
        (status / "sweep_status.json").write_text(
            json.dumps({
                "pid": proc.pid,
                "shapes": {}
            }))
        (early / "pid").write_text(f"{proc.pid}\n")
        for out in (status, early):
            self.assertEqual((serving_sweep.run_state(out)["ended"],
                              serving_sweep.run_state(out)["status"]),
                             (True, "died"))


class TestCompute(unittest.TestCase):

    def runtime(self, tmp, body):
        path = pathlib.Path(tmp) / "rt"
        path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
        path.chmod(0o755)
        return serving_sweep.Compute(str(path), "pkg", "run-1",
                                     pathlib.Path(tmp) / "calls")

    def test_a_timed_out_compute_call_stops_the_workers_it_forked(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = pathlib.Path(tmp) / "worker.pid"
            # The worker ignores SIGTERM, so only the group SIGKILL ends it.
            compute = self.runtime(
                tmp, "(trap '' TERM; exec sleep 60) &\n"
                f"echo $! > {pid_file}\nsleep 60\n")
            started = time.monotonic()
            rc, body = compute("job", "wait", "--job-id", "x", timeout=0.5)
            self.assertLess(time.monotonic() - started, 30)
            self.assertEqual(rc, -1)
            self.assertTrue(body.get("subprocess_timed_out"))
            pid = int(pid_file.read_text())
            # Reaped by init once killed; allow it a moment.
            for _ in range(50):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            else:
                self.fail(f"worker {pid} outlived the timed-out call")

    def test_compute_output_is_read_from_files_and_job_ids_are_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            compute = self.runtime(
                tmp, "echo 'a log line' >&2\necho '{\"job_id\": \"j-1\"}'\n")
            self.assertEqual(compute("submit", "--recipe", "r.sh"),
                             (0, {
                                 "job_id": "j-1"
                             }))
            self.assertEqual(
                len(list((pathlib.Path(tmp) / "calls").iterdir())), 2)
        with tempfile.TemporaryDirectory() as tmp:
            compute = self.runtime(
                tmp, "case \"$2\" in submit) echo 'not json';;\n"
                "job) echo '[{\"job_id\": \"old\", \"job_name\": \"g\", "
                "\"status\": \"COMPLETED\", \"start_time\": \"1\"}, "
                "{\"job_id\": \"g-x\", \"job_name\": \"g\", "
                "\"status\": \"PENDING\", \"start_time\": \"2\"}]';;\nesac\n")
            self.assertEqual(
                compute.submit_job("--recipe", "r.sh", name="g",
                                   profile=None)[0], "g-x")
        with tempfile.TemporaryDirectory() as tmp:
            rt = pathlib.Path(tmp) / "rt"
            rt.write_text('#!/bin/sh\nprintf \'{"argv": "%s"}\\n\' "$*"\n',
                          encoding="utf-8")
            rt.chmod(0o755)
            compute = serving_sweep.Compute(str(rt),
                                            "pkg",
                                            "run-1",
                                            pathlib.Path(tmp) / "calls",
                                            workspace="/ws/a")
            rc, body = compute("job", "cancel", "--job-id", "j-1")
            self.assertEqual(rc, 0)
            self.assertIn("--workspace /ws/a", body["argv"])
        with tempfile.TemporaryDirectory() as tmp:
            compute = serving_sweep.Compute("/nonexistent/rt", None, None,
                                            pathlib.Path(tmp) / "calls")
            rc, body = compute("job", "status", "--job-id", "x")
            self.assertNotEqual(rc, 0)
            self.assertIn("error", body)
        with tempfile.TemporaryDirectory() as tmp:
            compute = self.runtime(tmp, "sleep 2\n")
            rc, body = compute("job", "wait", "--job-id", "x", timeout=0.05)
            self.assertEqual(rc, -1)
            self.assertTrue(body.get("subprocess_timed_out"))
            self.assertIn("timed out", body.get("error", ""))


class TestInjobClient(SweepCase):
    """In-job client backends run server + shapes in one job without --colocate-with."""

    PROFILES = {
        "injob": {
            "backend": "injob_batch",
            "params": {
                "image": IMAGE,
                "slots": 2
            }
        }
    }

    CAPS = {
        "injob_batch": {
            "slot_mode": "pool",
            "supports_parallel_sweep": True,
            "injob_sweep_client": True,
            "injob_output_dirs": ["/custom-out"],
        }
    }
    HARDWARE = {"injob": f"tpu7x|2x2|4|{IMAGE}"}

    def _run_injob(self, fake, *extra_args, recipe=None):
        self.make_slots(2,
                        self.PROFILES,
                        backend_capabilities=self.CAPS,
                        profile_hardware=self.HARDWARE)
        sweep = self.sweep(self.plan(),
                           fake,
                           *extra_args,
                           leader=(),
                           profiles=self.PROFILES,
                           active="injob",
                           backend_capabilities=self.CAPS,
                           profile_hardware=self.HARDWARE)
        if recipe is not None:
            sweep.args.recipe = str(recipe)
        merged = self.run_quietly(sweep)
        return sweep, merged

    def test_injob_sweep_and_keep_servers(self):
        fake = FakeCompute(delay=0.01)
        sweep, merged = self._run_injob(fake, "--keep-servers",
                                        "--server-restarts", "2")
        self.assertEqual(merged["status"], "ok")
        self.assertEqual((len(merged["shards"]), len(fake.servers_started())),
                         (3, 2))
        self.assertEqual(fake.cancelled, [])
        self.assertTrue(all("--colocate-with" not in c for c in fake.calls))
        self.assertTrue(
            all(sh["base_url"] == "http://127.0.0.1:8000"
                for sh in merged["shards"]))
        self.assertTrue(all(sh.get("lost", 0) == 0 for sh in merged["shards"]))
        self.assertTrue(
            any(f"log:{serving_sweep.INJOB_SHAPES_DONE}" in c
                for c in fake.calls))
        plan_doc = json.loads(
            (sweep.out / "servers" / "s1_injob_plan.json").read_text())
        self.assertEqual(plan_doc["output_dirs"], ["/custom-out"])

    def test_injob_default_done_and_python_recipe(self):
        py_recipe = self.root / "target_runner.py"
        py_recipe.write_text("print('serve')\n", encoding="utf-8")
        fake = FakeCompute(delay=0.01)
        sweep, merged = self._run_injob(fake,
                                        "--interpreter",
                                        "/opt/venv/bin/python",
                                        recipe=py_recipe)
        self.assertEqual(merged["status"], "ok")
        self.assertEqual(len(fake.cancelled), 2)
        submits = [c for c in fake.calls if c and c[0] == "submit"]
        self.assertEqual(len(submits), 2)
        self.assertTrue(all("--interpreter" not in c for c in submits))
        self.assertTrue(
            all(
                any(a.endswith(":_server_recipe.py") for a in c)
                for c in submits))
        self.assertTrue(any("--until" in c and "done" in c
                            for c in fake.calls))
        declared_raw = {
            c[i + 1]
            for c in submits
            for i in range(len(c) - 1)
            if c[i] == "--output" and c[i + 1].endswith("/raw")
        }
        self.assertEqual(declared_raw, {
            f"shards/{sid}/{serving_sweep.CLIENT_DIR}/raw"
            for sid in sweep.shapes
        })

    def test_injob_failure_paths_record_failed_not_not_run(self):
        fake = FakeCompute(delay=0.01,
                           lost_once={"isl1024_osl1024"},
                           no_summary={"isl1024_osl8192"})
        sweep, _ = self._run_injob(fake)
        status = json.loads((sweep.out / "sweep_status.json").read_text())
        self.assertEqual(status["shapes"]["isl1024_osl1024"]["state"],
                         "failed")
        self.assertIn("server died mid-shape",
                      status["shapes"]["isl1024_osl1024"]["error"])
        self.assertEqual(status["shapes"]["isl1024_osl8192"]["state"],
                         "failed")
        self.assertIn("no summary.json",
                      status["shapes"]["isl1024_osl8192"]["error"])

    def test_injob_failed_server_start_records_failure_class(self):
        oom = ("RESOURCE_EXHAUSTED: Ran out of memory in memory space vmem "
               "while allocating on stack")
        fake = FakeCompute(delay=0.01, start_lines={"gemma-s1": [oom]})
        _, merged = self._run_injob(fake)
        self.assertEqual(merged["status"], "failed")
        self.assertEqual(merged["failure_class"], "deterministic")
        self.assertEqual(merged["failure_kind"], "vmem_oom")


class TestResilience(SweepCase):
    """Cell-level preemption resume and shared OOM/failure classification."""

    SID = "isl8192_osl1024"
    RUNTIME_OOM = (
        "E0000 00:00:1796585104.291129   14871 materialize.cc:583] "
        "[MaterializationWorker] ExecutionTask failed: RESOURCE_EXHAUSTED: "
        "failed to run executable -- e0100: RuntimeBufferAllocationFailure:")
    ALLOC_LINE = (
        "Error allocating device buffer: Attempting to allocate 85.00M. "
        "That was not possible. There are 69.92M free.; (0x0x0_HBM1)")

    def recipe(self, flags: str) -> str:
        path = self.root / f"launch_{len(list(self.root.glob('launch_*')))}.sh"
        path.write_text(f"#!/bin/bash\nexec bash serve_vllm.sh /m {flags}\n")
        return str(path)

    def one_slot(self, fake, *extra):
        self.make_slots(1)
        plan = self.plan("--isl-osl", "8192:1024", "--concurrency", "1,8,64")
        sweep = self.sweep(plan, fake, *extra, leader=())
        return sweep, self.run_quietly(sweep)

    def names(self, fake):
        return [
            fake.records[j]["name"]
            for j in sorted(fake.servers_started(), key=fake.submitted_at.get)
        ]

    def test_cell_level_resume_replaces_lost_server_and_keeps_ok_cells(self):
        fake = FakeCompute(lost_after_first={self.SID})
        sweep, merged = self.one_slot(fake, "--server-restarts", "2")
        self.assertEqual(merged["status"], "ok", merged["error"])
        self.assertEqual(self.names(fake), ["gemma-s1", "gemma-s1-r1"])
        self.assertEqual(fake.ran[self.SID], [
            [f"{self.SID}_c1", f"{self.SID}_c8", f"{self.SID}_c64"],
            [f"{self.SID}_c8", f"{self.SID}_c64"],
        ])
        resume_file = sweep.out / "resume" / f"{self.SID}.json"
        self.assertEqual(resume_file.stat().st_mode & 0o777, 0o644)
        first, second = sorted(fake.clients(),
                               key=lambda j: _flag(j["argv"], "--base-url"))
        self.assertEqual(_flag(first["argv"], "--seed"),
                         _flag(second["argv"], "--seed"))
        self.assertEqual(_flag(second["argv"], "--resume-cells"),
                         serving_sweep.RESUME_INPUT)
        cells = {c["cell"]: c for c in merged["cells"]}
        self.assertTrue(cells[f"{self.SID}_c1"]["resumed"])
        self.assertNotIn("resumed", cells[f"{self.SID}_c8"])
        self.assertEqual(merged["servers"][0]["restarts"], 1)
        self.assertEqual(merged["shards"][0]["lost"], 1)
        self.assertIsNone(merged["failure_class"])
        self.assertTrue(self.slots_free())
        self.assertEqual(
            sorted(p.name for p in (sweep.out / "servers").iterdir()),
            ["s1.log", "s1.try1.log", "s1.try2.log"])

    def test_a_start_that_stalled_or_lost_a_peer_is_replaced(self):
        for line in (
                "serve_vllm: start stalled: nothing printed for 900s",
                "RuntimeError: Connection closed by peer [10.0.0.2]:29500"):
            with self.subTest(line):
                fake = FakeCompute(start_lines={"gemma-s1": [line]})
                _, merged = self.one_slot(fake, "--server-restarts", "1")
                self.assertEqual(merged["status"], "ok", merged["error"])
                self.assertEqual(self.names(fake), ["gemma-s1", "gemma-s1-r1"])

    def test_warmup_oom_and_deterministic_failures_fail_cleanly_no_retry(self):
        vmem = ("RESOURCE_EXHAUSTED: Ran out of memory in memory space vmem "
                "while allocating on stack")
        mtp = ("torch._dynamo.exc.ShapeSpecializationError: Could not guard "
               "on data-dependent expression")
        denied = ("fetch_weights: WEIGHTS FAILED: [Errno 13] no permission to"
                  " read gs://other/ckpt with this job's credentials")
        cases = {
            "hbm oom":
            ("--quantization fp8", self.RUNTIME_OOM, "deterministic_startup"),
            "vmem oom": ("--quantization fp8", vmem, "vmem_oom"),
            "mtp shapes": ("--max-num-seqs 128", mtp, "deterministic_startup"),
            "weights denied":
            ("--max-num-seqs 128", denied, "deterministic_startup"),
        }
        for name, (flags, line, kind) in cases.items():
            with self.subTest(name):
                self.make_slots(2)
                fake = FakeCompute(start_lines={"gemma-s1": [line] * 3})
                sweep = self.sweep(self.plan(),
                                   fake,
                                   "--server-restarts",
                                   "2",
                                   "--recipe",
                                   self.recipe(flags),
                                   leader=())
                merged = self.run_quietly(sweep)
                # No recipe rewrite and no replacement server submitted.
                self.assertEqual(self.names(fake), ["gemma-s1"])
                self.assertEqual(
                    (merged["failure_class"], merged["failure_kind"]),
                    ("deterministic", kind))
                self.assertIn(line[:30], merged["failure_reason"])
                self.assertEqual({s["state"]
                                  for s in sweep.shapes.values()}, {"not_run"})
                self.assertEqual(sweep.exit_code(merged),
                                 serving_sweep.EXIT_SETUP)
                status = json.loads(
                    (sweep.out / "sweep_status.json").read_text())
                self.assertEqual(status["failure"]["failure_class"],
                                 "deterministic")

    def test_a_job_the_cluster_restarts_gets_a_full_start_window(self):
        c = self._wait_chunk
        evicted = c("admission", adm=60)
        # 12 min of loading, evicted, queued, then 14 min more: each attempt
        # inside the 15 min window, the two together far over it.
        chunks = ([c(rc=0, outcome="reached")] + [c("run", act=120)] * 6 +
                  [evicted] + [c("run", act=120)] * 7 +
                  [c(rc=0, outcome="reached", act=10)])
        fake = FakeCompute(wait_responses={"gemma-s1": chunks})
        _, merged = self.one_slot(fake, "--start-timeout", "900")
        self.assertEqual(merged["status"], "ok", merged["error"])
        self.assertEqual(self.names(fake), ["gemma-s1"])
        # Waiting in the queue alone never restarts the window, and the
        # restarts are bounded: then the start fails as transient.
        chunks = [c(rc=0, outcome="reached")
                  ] + ([c("run", act=600), evicted, evicted] *
                       6) + [c("run", act=600)] * 4
        fake = FakeCompute(wait_responses={"gemma-s1": chunks})
        _, merged = self.one_slot(fake, "--start-timeout", "900",
                                  "--server-restarts", "0")
        self.assertEqual(merged["status"], "failed")
        self.assertIn("restarted the job 3x", merged["servers"][0]["error"])
        self.assertEqual(merged["failure_class"], "transient")
        # A mixed-phase preemption chunk followed by a queued chunk counts once.
        mixed = c("admission", adm=120, act=30)
        chunks = ([c(rc=0, outcome="reached")] +
                  [c("run", act=600), mixed, evicted] * 3 +
                  [c("run", act=600),
                   c(rc=0, outcome="reached", act=10)])
        fake = FakeCompute(wait_responses={"gemma-s1": chunks})
        _, merged = self.one_slot(fake, "--start-timeout", "900")
        self.assertEqual(merged["status"], "ok", merged["error"])
        # A mixed-phase preemption in the very first wait chunk (was_active=False)
        # also restarts the start window.
        chunks = [
            c(rc=0, outcome="reached"), mixed,
            c("run", act=880),
            c(rc=0, outcome="reached", act=10)
        ]
        fake = FakeCompute(wait_responses={"gemma-s1": chunks})
        _, merged = self.one_slot(fake, "--start-timeout", "900")
        self.assertEqual(merged["status"], "ok", merged["error"])
        # Non-timeout failure after a restart omits the timeout suffix.
        chunks = [
            c(rc=0, outcome="reached"),
            c("run", act=120), evicted,
            c(rc=2, outcome="failed")
        ]
        fake = FakeCompute(wait_responses={"gemma-s1": chunks})
        _, merged = self.one_slot(fake, "--start-timeout", "900",
                                  "--server-restarts", "0")
        self.assertEqual(merged["status"], "failed")
        self.assertNotIn("restarted the job", merged["servers"][0]["error"])

    def test_transient_infra_start_failure_replaces_up_to_limit(self):
        line = "FATAL: START_SESSION failed: slice not ready"
        fake = FakeCompute(start_lines={"gemma-s1": [line]})
        _, merged = self.one_slot(fake, "--server-restarts", "2")
        self.assertEqual(merged["status"], "ok", merged["error"])
        self.assertEqual(self.names(fake), ["gemma-s1", "gemma-s1-r1"])
        self.assertEqual(merged["servers"][0]["restarts"], 1)
        fake = FakeCompute(start_lines={"gemma-s1": [line] * 5})
        _, merged = self.one_slot(fake, "--server-restarts", "1")
        self.assertEqual(self.names(fake), ["gemma-s1", "gemma-s1-r1"])
        self.assertEqual(merged["failure_class"], "transient")
        self.assertTrue(self.slots_free())

    def test_default_zero_restarts_retries_once_on_other_healthy_server(self):
        self.make_slots(2)
        plan = self.plan("--isl-osl", "8192:1024,1024:1024", "--concurrency",
                         "1,8,64")
        fake = FakeCompute(delay=0.01, lost_after_first={self.SID})
        sweep = self.sweep(plan, fake, leader=())
        merged = self.run_quietly(sweep)
        self.assertEqual(merged["status"], "ok", merged["error"])
        self.assertEqual(fake.ran[self.SID], [
            [f"{self.SID}_c1", f"{self.SID}_c8", f"{self.SID}_c64"],
            [f"{self.SID}_c8", f"{self.SID}_c64"],
        ])
        self.assertFalse(any("-r1" in n for n in self.names(fake)))

    def test_deterministic_mid_shape_crash_does_not_replace_server(self):
        fake = FakeCompute(
            lost_after_first={self.SID},
            server_logs={
                "gemma-s1":
                f"INFO up\n{self.RUNTIME_OOM}\n{self.ALLOC_LINE}\n",
            })
        _, merged = self.one_slot(fake, "--server-restarts", "2")
        self.assertEqual(merged["status"], "failed")
        self.assertEqual(merged["failure_class"], "deterministic")
        self.assertEqual(self.names(fake), ["gemma-s1"])
        cells = {c["cell"]: c for c in merged["cells"]}
        self.assertEqual((cells[f"{self.SID}_c1"]["status"],
                          cells[f"{self.SID}_c1"]["resumed"]), ("ok", True))
        self.assertEqual(cells[f"{self.SID}_c8"]["status"], "skipped")

    def test_health_timeout_while_pod_running_is_replaced(self):
        fake = FakeCompute(health_timeout_once={self.SID})
        sweep, merged = self.one_slot(fake, "--server-restarts", "2")
        self.assertEqual(merged["status"], "ok", merged["error"])
        self.assertEqual(self.names(fake), ["gemma-s1", "gemma-s1-r1"])
        self.assertEqual(sweep.shapes[self.SID]["lost"], 1)

    def test_empty_job_logs_writes_diagnostic_fallback(self):
        fake = FakeCompute(
            start_lines={"gemma-s1": ["Traceback (most recent"]},
            server_logs={"gemma-s1": ""})
        sweep, _ = self.one_slot(fake, "--server-restarts", "2")
        text = (sweep.out / "servers" / "s1.log").read_text()
        self.assertIn("returned nothing", text)
        self.assertIn("Traceback", text)

    def test_only_cells_screens_out_unselected_shapes(self):
        self.make_slots(1)
        plan = self.plan(
            "--isl-osl",
            "8192:1024,1024:1024,32768:1024",
            "--concurrency",
            "1,8",
            "--only-cells",
            "8192:1024:8,1024:1024:1",
            "--prompts-per-concurrency",
            "4",
        )
        # 32768:1024 exceeds max_model_len, but is screened out by --only-cells.
        self.assertEqual(set(plan["queue"]), {self.SID, "isl1024_osl1024"})
        self.assertEqual(plan["settings"]["sweep_mode"], "screening")
        self.assertEqual(plan["settings"]["prompts_per_concurrency"], 4)
        fake = FakeCompute()
        sweep = self.sweep(plan, fake, leader=())
        # Each queued shape's client argv must pass serving_benchmark.parse_args.
        for sid in plan["queue"]:
            argv = sweep._shape_argv(sweep.by_id[sid], "http://127.0.0.1:8000",
                                     "serving_bench")
            parsed = serving_benchmark.parse_args(argv)
            self.assertEqual(serving_benchmark.sweep_mode(parsed), "screening")
        merged = self.run_quietly(sweep)
        self.assertEqual(merged["status"], "ok", merged["error"])
        self.assertEqual(merged["settings"]["sweep_mode"], "screening")
        self.assertEqual(merged["settings"]["only_cells"],
                         "8192:1024:8,1024:1024:1")
        self.assertEqual(fake.ran[self.SID], [[f"{self.SID}_c8"]])
        self.assertEqual(fake.ran["isl1024_osl1024"], [["isl1024_osl1024_c1"]])
        # Unmatched --only-cells rules fail fast during plan creation.
        with self.assertRaisesRegex(ValueError, "8192:1024:16"):
            self.plan("--isl-osl", "8192:1024", "--concurrency", "1,8",
                      "--only-cells", "8192:1024:16")

    @staticmethod
    def _wait_chunk(phase=None, adm=0, act=0, rc=3, outcome="timed_out"):
        body = dict(outcome=outcome, admission_wait_sec=adm, active_sec=act)
        return rc, ({**body, "timed_out_in": phase} if phase else body)

    def test_admission_timeout_wiring_and_recording(self):
        c = self._wait_chunk
        fake = FakeCompute(
            wait_responses={
                "gemma-s1": [
                    c("admission", adm=110),
                    c("admission", adm=90),
                    c(rc=0, outcome="reached", adm=50, act=10),
                    c(rc=0, outcome="reached", act=20),
                ]
            })
        sweep, merged = self.one_slot(fake, "--start-timeout", "150",
                                      "--admission-timeout", "600")
        self.assertEqual(merged["status"], "ok", merged["error"])
        self.assertEqual(merged["servers"][0]["admission_wait_s"], 250.0)
        status = json.loads((sweep.out / "sweep_status.json").read_text())
        self.assertEqual(status["servers"][0]["admission_wait_s"], 250.0)
        waits = [(a, t) for a, t in fake.call_timeouts
                 if "--admission-timeout" in a]
        self.assertGreaterEqual(len(waits), 3)
        self.assertEqual(waits[0][1], 360)
        for argv, timeout in waits:
            self.assertGreaterEqual(
                timeout,
                int(_flag(argv, "--timeout")) +
                int(_flag(argv, "--admission-timeout")) + 120)

        fake_fail = FakeCompute(
            wait_responses={"gemma-s1": [c("admission", adm=92)]})
        _, failed = self.one_slot(fake_fail, "--start-timeout", "60",
                                  "--admission-timeout", "100")
        self.assertEqual(failed["status"], "failed")
        self.assertNotEqual(failed["failure_class"], "deterministic")
        self.assertIn("admission_timed_out", failed["servers"][0]["error"])

    def test_wait_timeout_outcome_decisions(self):
        fn = serving_sweep._wait_timeout_outcome
        adm, to = "admission_timed_out", "timed_out"
        stalled = {"no_split_progress": True}
        no_split = {"has_split": False, "saw_split": False}
        subproc = dict(admission_used=120, active_used=30, has_split=False)

        def d(phase, lim, alim, has_split=True, saw_split=True, **kw):
            return fn(timed_out_in=phase,
                      limit_s=lim,
                      admission_limit_s=alim,
                      has_split=has_split,
                      saw_split=saw_split,
                      **kw)

        rows = (
            ("adm_tail", d("admission", 60, 100, admission_used=92), adm),
            ("adm_0s", d("admission", 60, 100, **stalled), adm),
            ("adm_ok", d("admission", 60, 600, admission_used=110), None),
            ("run_tail", d("run", 150, 600, active_used=142), to),
            ("run_0s", d("run", 150, 600, **stalled), to),
            ("active_exhausted", d(None, 100, 600, active_used=100), to),
            ("adm0_run_ok", d("run", 300, 0, active_used=110), None),
            ("adm0_run_end", d("run", 150, 0, active_used=142), to),
            ("adm0_pending", d("admission", 300, 0), adm),
            ("subproc_adm", d(None, 300, 120, elapsed_s=150, **subproc), None),
            ("split_adm", d(None, 300, 120, admission_used=120), adm),
            ("split_adm_tail", d(None, 300, 100, admission_used=92,
                                 **stalled), adm),
            ("split_0s", d(None, 300, 120, **stalled), to),
            ("hard_run", d("run", 100, 100, active_used=3, elapsed_s=210), to),
            ("hard_adm", d("admission", 100, 100, elapsed_s=210), adm),
            ("wall_clock", d("wall_clock", 3600, 3600), to),
            ("no_split_ok", d(None, 100, 600, elapsed_s=50, **no_split), None),
            ("no_split_end", d(None, 100, 600, elapsed_s=101, **no_split), to),
            ("plain_ok", d(None, 100, None, elapsed_s=50), None),
            ("plain_end", d(None, 100, None, elapsed_s=101), to),
        )
        for name, got, want in rows:
            with self.subTest(case=name):
                self.assertEqual(got, want)

    def test_wait_loop_recovery_and_ceilings(self):
        c = self._wait_chunk
        plan = self.plan("--isl-osl", "8192:1024", "--concurrency", "1")
        to_rc, ok_rc = serving_sweep.Wait.TIMED_OUT, serving_sweep.Wait.REACHED
        adm_o, to_o = "admission_timed_out", "timed_out"
        sub_to = (-1, {"error": "timed out", "subprocess_timed_out": True})
        ok_resp = c(rc=0, outcome="reached", act=15)
        plain = (3, {"outcome": to_o})
        hard_t = [0.0, 0.0, 50.0, 50.0, 120.0, 120.0, 210.0, 210.0]
        plain_t = [0.0, 0.0, 50.0, 50.0, 60.0, 105.0, 105.0]
        # Each expected call is (timeout_flag, admission_timeout_flag, timeout).
        cases = (
            ("subproc_recovery", 300, 120,
             [c("run", 120, 30), sub_to,
              ok_resp], None, (ok_rc, "reached", 3), [(120, 120, 360),
                                                      (120, 0, 240),
                                                      (120, 0, 240)]),
            ("adm_no_spin", 60, 100,
             [c("admission", 89), c("admission")] * 2, None, (to_rc, adm_o, 2),
             [(60, 100, 280), (60, 11, 191)]),
            ("run_no_spin", 100, 600,
             [c("run", 0, 89), c("run")] * 2, None, (to_rc, to_o,
                                                     2), [(100, 120, 340),
                                                          (11, 120, 251)]),
            ("active_exhausted", 100, 600, [c(None, 0, 60),
                                            c(None, 0, 40)], None,
             (to_rc, to_o, 2), [(100, 120, 340), (40, 120, 280)]),
            ("adm0_running", 150, 0, [c("run", 0, 110),
                                      c("run", 0, 32)], None, (to_rc, to_o, 2),
             [(120, 0, 240), (40, 0, 160)]),
            ("hard_cap_run", 100, 100, [c("run", 0, 1)] * 10, hard_t,
             (to_rc, to_o, 3), None),
            ("hard_cap_adm", 100, 100, [c("admission", 1)] * 10, hard_t,
             (to_rc, adm_o, 3), None),
            ("no_split_fallback", 100, 600, [plain] * 5, plain_t, (to_rc, to_o,
                                                                   2), None),
        )
        for name, lim, adm, resps, ticks, want, want_calls in cases:
            with self.subTest(case=name):
                q = list(resps)
                seen_calls = []

                def stub(*a, **kw):
                    tail = kw.get("tail") or []
                    seen_calls.append((
                        int(_flag(tail, "--timeout")),
                        int(_flag(tail, "--admission-timeout")),
                        kw.get("timeout"),
                    ))
                    return q.pop(0)

                sweep = self.sweep(plan, stub, leader=())
                patch = (unittest.mock.patch.object(
                    serving_sweep.time,
                    "monotonic",
                    side_effect=iter(ticks).__next__)
                         if ticks else contextlib.nullcontext())
                with patch:
                    rc, body = sweep.wait("j-1",
                                          "running",
                                          None,
                                          lim,
                                          admission_limit_s=adm)
                self.assertEqual(
                    (rc, body.get("outcome"), len(resps) - len(q)), want)
                if want_calls is not None:
                    self.assertEqual(seen_calls, want_calls)


class TestSlotLanesAndWait(SweepCase):

    def test_role_slot_wait_follower_skip_and_unkeyed_fallback_wiring(self):
        plan = self.plan("--isl-osl", "8192:1024,1024:1024", "--concurrency",
                         "1")
        patch, err = unittest.mock.patch.object, contextlib.redirect_stderr

        def mk(*extra, **kw):
            return self.sweep(plan, FakeCompute(), *extra, **kw)

        # --role serving + --slot-wait-s 5 waits only for s1; follower skips
        # waiting and leaves the reserved code slot free.
        self.make_slots(2)
        sw = mk("--role", "serving", "--slot-wait-s", "5", leader=())
        with patch(tpu_slots, "claim_waiting",
                   wraps=tpu_slots.claim_waiting) as wm, err(io.StringIO()):
            sw.plan_servers()
        self.assertEqual((len(sw.servers), wm.call_count, wm.call_args.args[2],
                          wm.call_args.kwargs["role"]), (1, 1, 5.0, "serving"))
        self.assertIs(wm.call_args.kwargs["stop_event"], sw.stop)

        # --leader + --slot-wait-s 5 against a held slot skips claim_waiting.
        self.slots.unlink()
        self.make_slots(1)
        tpu_slots.claim(self.slots, "other")
        lead = mk("--slot-wait-s", "5", leader=("lead-1", ))
        with patch(tpu_slots, "claim_waiting", side_effect=AssertionError), \
                err(io.StringIO()):
            lead.plan_servers()
        self.assertEqual([s["job_id"] for s in lead.servers], ["lead-1"])

        # Default flags fall back to an unkeyed slot when keyed slots are busy;
        # explicit --role or --slot-wait-s refuses instead of spilling over.
        profiles = {"keyed": gke(), "unkeyed": {"backend": "gke_job"}}
        self.slots.unlink()
        self.make_slots(1, profiles=profiles)
        tpu_slots.claim(self.slots, "other", resource="keyed-1")
        default_sw = mk(leader=(), profiles=profiles, active="keyed")
        with err(io.StringIO()):
            default_sw.plan_servers()
        self.assertEqual(default_sw.servers[0]["resource"], "unkeyed-1")
        tpu_slots.release(self.slots, "unkeyed-1")
        for extra in (("--role", "serving"), ("--slot-wait-s", "0.02")):
            with self.subTest(extra=extra), \
                    self.assertRaises(tpu_slots.Refused) as ctx:
                mk(*extra, leader=(), profiles=profiles,
                   active="keyed").plan_servers()
            self.assertEqual(ctx.exception.reason, tpu_slots.SLOT_BUSY)

    def test_main_writes_refused_and_stopped_payload_and_validates_args(self):
        patch = unittest.mock.patch.object
        base = [
            "run", "--runtime", "rt", "--name", "gemma", "--port", "8000",
            "--recipe", "r.sh", "--out-dir"
        ]
        cfg = {"profiles": GKE, "active_profile": "gke"}
        for name, exc, want in (
            ("busy", tpu_slots.Busy("b", holders=["h1"], waited_s=5.0),
             ("refused", tpu_slots.SLOT_BUSY)),
            ("stop",
             tpu_slots.Refused("s", "stopped", stopped=True,
                               waited_s=1.0), ("stopped", "stopped")),
        ):
            out = self.root / f"out_{name}"
            with self.subTest(case=name), \
                    patch(tpu_slots, "read_config", return_value=cfg), \
                    patch(serving_sweep.Sweep, "run", side_effect=exc), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                rc = serving_sweep.main([*base, str(out), "--", *CLIENT])
            res = json.loads((out / "sweep_result.json").read_text())
            self.assertEqual((rc, res["status"], res["reason"]),
                             (serving_sweep.EXIT_SETUP, *want))
            self.assertIn("waited_s", res)

        for bad in ("-1", "nan", "inf"):
            with self.subTest(slot_wait_s=bad), \
                    contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as ex:
                serving_sweep.parse_args([
                    *base,
                    str(self.root / "bad"), "--slot-wait-s", bad, "--", *CLIENT
                ])
            self.assertEqual(ex.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
