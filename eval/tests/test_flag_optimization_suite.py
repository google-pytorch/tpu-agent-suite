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
"""The flag-optimization suite: catalog, compiled tasks, flagopt, verifier.

eval/suites/flag_optimization/ holds one task catalog
(assets/flagopt/tasks.json), the unified compute-backed `flagopt` CLI and
`compute_client` (assets/flagopt/), one instruction template, and the suite
YAML; eval/verifiers/flag_optimization/ holds the rewardkit verifier
(`measure.py` and criteria). The same `flagopt.py` + `compute_client.py` +
`tasks.json` serve both the agent (installed into root-owned `/opt/flagopt/`
with a staged `__compute_runtime__/`) and the verifier (staged freshly into
`tests/` after the agent exits, so the verifier never trusts `/opt/flagopt/`
or `/workspace/`). These tests compile the suite the way eval/run.py does and
check that every task resolves, that all 6 tasks share one Docker image, that
each case's prompt_vars match its spec, that the `flagopt` CLI works and
blocks cross-job access (`NOT_OWN_JOB`), and that the verifier's measurement
behaves end to end against a fake compute runtime and through the repo's own
runtime.py against a fake kubectl.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import tomllib
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
SUITE = REPO / "eval" / "suites" / "flag_optimization"
SUITE_YAML = SUITE / "flag_optimization.yaml"
ASSETS = SUITE / "assets"
FLAGOPT_DIR = ASSETS / "flagopt"
CATALOG_PATH = FLAGOPT_DIR / "tasks.json"
VERIFIERS = REPO / "eval" / "verifiers" / "flag_optimization"
GEMMA = "flagopt-gemma4-31b-v7x-2x2x2-sharding"
GEMMA_GATED = "flagopt-gemma4-31b-v7x-2x2x2-sharding-remat"

HAVE_SUITE_DEPS = all(
    importlib.util.find_spec(m) is not None for m in ("pydantic", "yaml"))
HAVE_REWARDKIT = importlib.util.find_spec("rewardkit") is not None
HAVE_HARBOR = importlib.util.find_spec("harbor") is not None


def _load(name: str, path: Path):
    # No bytecode beside the sources.
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


flagopt = _load("flagopt", FLAGOPT_DIR / "flagopt.py")
compute_client = flagopt.compute_client
sys.path.insert(0, str(REPO))
from framework.compute.drivers import \
    external as external_drivers  # noqa: E402  (the repo's runtime)

instruction_vars = _load("instruction_vars", SUITE / "instruction_vars.py")
CATALOG = json.loads(CATALOG_PATH.read_text("utf-8"))
TASK_IDS = sorted(CATALOG["tasks"])


def _spec(task_id: str) -> dict:
    return flagopt.expand_task(CATALOG, task_id)


_COMPILED: Path | None = None
_TMP: tempfile.TemporaryDirectory | None = None


def compiled() -> Path:
    """The suite compiled once, as eval/run.py compiles it."""
    global _COMPILED, _TMP
    if _COMPILED is None:
        from eval.suite_to_harbor.suite_to_harbor import compile_suite
        _TMP = tempfile.TemporaryDirectory()
        compile_suite(SUITE_YAML, Path(_TMP.name))
        _COMPILED = Path(_TMP.name)
    return _COMPILED


def tearDownModule():  # noqa: N802 - unittest hook
    if _TMP is not None:
        _TMP.cleanup()


class CatalogTest(unittest.TestCase):

    def test_every_task_resolves(self):
        self.assertEqual(len(TASK_IDS), 6)
        for task_id in TASK_IDS:
            with self.subTest(task=task_id):
                spec = _spec(task_id)
                self.assertEqual(spec["task_id"], task_id)
                self.assertTrue(spec["tunables"])
                self.assertFalse(set(spec["fixed"]) & set(spec["tunables"]))
                hw, batch = spec["hardware"], spec["batch"]
                self.assertEqual(
                    batch["global_batch_size"],
                    batch["per_device_batch_size"] *
                    batch["gradient_accumulation_steps"] * hw["num_devices"])
                self.assertLessEqual(spec["time_budget_sec"],
                                     spec["agent_timeout_sec"])

    def test_catalog_names_only_known_knobs(self):
        knobs = set(CATALOG["knobs"])
        for name, model in CATALOG["models"].items():
            with self.subTest(model=name):
                self.assertLessEqual(set(model["exclude_knobs"]), knobs)
                self.assertLessEqual(set(model["baseline"]), knobs)
        for task_id, task in CATALOG["tasks"].items():
            with self.subTest(task=task_id):
                self.assertLessEqual(set(task.get("mesh", {})), knobs)
                self.assertIn(task["model"], CATALOG["models"])
                self.assertIn(task["topology"], CATALOG["topologies"])

    def test_derived_choices_follow_the_slice_and_batch(self):
        spec = _spec("flagopt-deepseek-v3-671b-v7x-8x8x8-all")
        self.assertEqual(spec["tunables"]["ici_data_parallelism"]["choices"],
                         [2**i for i in range(11)])
        qwen = _spec("flagopt-qwen3-5-397b-a17b-v7x-4x4x4-all")
        self.assertEqual(qwen["tunables"]["per_device_batch_size"]["choices"],
                         [0.25, 0.5, 1.0, 2.0])

    def test_locked_groups_pin_their_knobs(self):
        spec = _spec(GEMMA)
        self.assertEqual(spec["fixed"]["remat_policy"], "full")
        self.assertEqual(spec["fixed"]["per_device_batch_size"], 1)
        self.assertNotIn("remat_policy", spec["tunables"])
        self.assertFalse(spec["xla_flags"]["tunable"])

    def test_baseline_is_a_valid_config(self):
        for task_id in TASK_IDS:
            with self.subTest(task=task_id):
                spec = _spec(task_id)
                resolved, xla = flagopt.validate_candidate(spec, {})
                self.assertEqual(resolved,
                                 spec["baseline"]["maxtext_overrides"])
                self.assertEqual(xla, spec["baseline"]["xla_flags"])

    def test_recorded_baselines_match_their_spec(self):
        """A recording the verifier would ignore is a stale recording."""
        for path in sorted((ASSETS / "baselines").glob("*.json")):
            with self.subTest(baseline=path.name):
                spec = _spec(path.stem)
                data = json.loads(path.read_text("utf-8"))
                self.assertEqual(data["task_id"], spec["task_id"])
                self.assertEqual(data["steps"], spec["measurement"]["steps"])
                self.assertEqual(data["warmup_steps"],
                                 spec["measurement"]["warmup_steps"])
                self.assertEqual(data["image"], spec["cluster"]["image"])
                self.assertIn("checkpoint", data["runs"])

    def test_spec_needs_a_task(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FLAGOPT_TASK", None)
            with self.assertRaisesRegex(RuntimeError, "FLAGOPT_TASK"):
                flagopt.load_spec(CATALOG_PATH)
        with mock.patch.dict(os.environ, {"FLAGOPT_TASK": GEMMA}):
            self.assertEqual(flagopt.load_spec(CATALOG_PATH)["task_id"], GEMMA)


@unittest.skipUnless(HAVE_SUITE_DEPS, "suite_to_harbor needs pydantic, yaml")
class SuiteTest(unittest.TestCase):
    """The bundles eval/run.py compiles from flag_optimization.yaml."""

    @classmethod
    def setUpClass(cls):
        import yaml
        cls.root = compiled()
        cls.yaml = yaml.safe_load(SUITE_YAML.read_text("utf-8"))
        cls.cases = {c["name"]: c for c in cls.yaml["evaluation"]["cases"]}

    def test_one_case_per_task(self):
        self.assertEqual(sorted(self.cases), TASK_IDS)
        self.assertEqual(
            sorted(p.name for p in self.root.iterdir() if p.is_dir()),
            TASK_IDS)

    def test_every_task_shares_one_environment(self):
        """All six cases produce byte-identical environment/ trees -> 1 image."""
        first = None
        for task_id in TASK_IDS:
            with self.subTest(task=task_id):
                env = self.root / task_id / "environment"
                tree = {
                    str(p.relative_to(env)): p.read_bytes()
                    for p in sorted(env.rglob("*")) if p.is_file()
                }
                for rel in (
                        "Dockerfile",
                        "setup/install_flagopt.sh",
                        "data/.flagopt/flagopt.py",
                        "data/.flagopt/compute_client.py",
                        "data/.flagopt/tasks.json",
                        "data/.flagopt/README.md",
                        "data/.flagopt/__compute_runtime__/framework/runtime.py",
                        "data/.flagopt/__compute_runtime__/framework/compute/cli.py",
                        "data/.flagopt/__compute_runtime__/tpu-agent-suite-build.json",
                ):
                    self.assertIn(rel, tree)
                runtime = env / "data" / ".flagopt" / "__compute_runtime__"
                self.assertFalse((runtime / "framework" / "tests").exists())
                drivers = runtime / "drivers"
                self.assertEqual(
                    sorted(p.name for p in drivers.iterdir())
                    if drivers.is_dir() else [],
                    sorted(p.name for p in external_drivers.find_sources(
                        include_user_dir=False)[0]),
                )
                if first is None:
                    first = tree
                else:
                    self.assertEqual(tree, first)
                dockerfile = (env / "Dockerfile").read_text("utf-8")
                self.assertIn(
                    f"FROM --platform=linux/amd64 {CATALOG['maxtext']['image']}",
                    dockerfile)
                self.assertIn("install_flagopt.sh", dockerfile)

    def test_image_is_pinned_once(self):
        """The YAML's base image is the catalog's MaxText image, which the
        spec also hands the agent (and the verifier's Jobs) as cluster.image."""
        self.assertEqual(self.yaml["environment"]["base_image"],
                         CATALOG["maxtext"]["image"])
        self.assertNotIn("image", CATALOG["cluster"])
        for task_id in TASK_IDS:
            with self.subTest(task=task_id):
                self.assertEqual(
                    _spec(task_id)["cluster"]["image"],
                    CATALOG["maxtext"]["image"])

    def test_install_flagopt_script_syntax_and_isolation(self):
        """install_flagopt.sh is valid bash and installs an isolated wrapper."""
        script = ASSETS / "install_flagopt.sh"
        subprocess.run(["bash", "-n", str(script)],
                       check=True,
                       capture_output=True,
                       text=True)
        text = script.read_text("utf-8")
        self.assertIn("mv \"${src}\" \"${dst}\"", text)
        self.assertIn("chown -R root:root \"${dst}\"", text)
        self.assertIn("exec python3 -I -S /opt/flagopt/flagopt.py \"$@\"",
                      text)

    def test_prompt_vars_come_from_the_spec(self):
        """Run instruction_vars.py and paste its output after editing
        tasks.json."""
        for task_id in TASK_IDS:
            with self.subTest(task=task_id):
                self.assertEqual(self.cases[task_id]["prompt_vars"],
                                 instruction_vars.prompt_vars(_spec(task_id)))

    def test_instruction_is_complete_and_matches_the_catalog(self):
        meas, cl = CATALOG["measurement"], CATALOG["cluster"]
        for task_id in TASK_IDS:
            with self.subTest(task=task_id):
                spec = _spec(task_id)
                text = (self.root / task_id /
                        "instruction.md").read_text("utf-8")
                self.assertNotRegex(text, r"\{\{\s*\w+\s*\}\}")
                for knob in spec["tunables"]:
                    self.assertIn(f"`{knob}`", text)
                self.assertIn(f"MaxText v{CATALOG['maxtext']['version']} ",
                              text)
                self.assertIn(f"`{spec['maxtext']['source_in_container']}`",
                              text)
                self.assertIn(
                    f"`{cl['accelerator']}` `{spec['cluster']['topology']}` slice",
                    text)
                if spec["measurement"].get("accuracy_gate_enabled", True):
                    self.assertIn(
                        f"over the first {meas['gate_steps']} steps, the per-step "
                        f"training loss must match the current config's within "
                        f"{meas['loss_rtol'] * 100:g}% (relative) and the "
                        f"gradient norm within {meas['grad_norm_rtol'] * 100:g}%",
                        text)
                    self.assertIn("or fails the gate scores 0", text)
                else:
                    self.assertIn("preserve the model's training math", text)
                    self.assertNotIn("0.1%", text)
                    self.assertNotIn("fails the gate", text)
                    self.assertNotIn("same loss and gradient-norm curves",
                                     text)
                self.assertNotIn(CATALOG["maxtext"]["image"], text)
                self.assertNotIn("configured GKE cluster", text)
                for snippet in (
                        "flagopt",
                        "/opt/flagopt/README.md",
                        "flagopt timer",
                        "flagopt validate /workspace/output/best_config.json",
                        "flagopt run",
                ):
                    self.assertIn(snippet, text)

    def test_flagopt_guide_matches_the_measurement(self):
        """assets/flagopt/README.md states the same steps and gate as tasks.json."""
        meas = CATALOG["measurement"]
        steps, warmup = meas["steps"], meas["warmup_steps"]
        text = (FLAGOPT_DIR / "README.md").read_text("utf-8")
        self.assertIn(f"trains for {steps} steps", text)
        self.assertIn(f"steps\n  {warmup}..{steps - 1}", text)
        self.assertIn(f"first {meas['gate_steps']} steps", text)
        self.assertIn(f"within {meas['loss_rtol'] * 100:g}% (relative)", text)
        self.assertIn(
            f"gradient norm within {meas['grad_norm_rtol'] * 100:g}%", text)

    def test_task_toml_selects_the_task(self):
        for task_id in TASK_IDS:
            with self.subTest(task=task_id):
                spec = _spec(task_id)
                cfg = tomllib.loads(
                    (self.root / task_id / "task.toml").read_text("utf-8"))
                self.assertEqual(cfg["task"]["name"],
                                 f"flag-optimization/{task_id}")
                self.assertEqual(cfg["task"]["description"], spec["title"])
                self.assertEqual(cfg["environment"]["env"]["FLAGOPT_TASK"],
                                 task_id)
                venv = cfg["verifier"]["env"]
                self.assertEqual(venv["FLAGOPT_TASK"], task_id)
                self.assertEqual(cfg["agent"]["timeout_sec"],
                                 spec["agent_timeout_sec"])
                self.assertEqual(cfg["verifier"]["timeout_sec"],
                                 spec["verifier_timeout_sec"])
                self.assertEqual(int(venv["VERIFY_DEADLINE_SEC"]),
                                 spec["verifier_timeout_sec"] - 600)
                self.assertEqual(float(venv["LOSS_RTOL"]),
                                 CATALOG["measurement"]["loss_rtol"])
                self.assertEqual(float(venv["GRAD_NORM_RTOL"]),
                                 CATALOG["measurement"]["grad_norm_rtol"])
                if task_id == GEMMA:
                    self.assertFalse(
                        spec["measurement"]["accuracy_gate_enabled"])
                else:
                    self.assertTrue(
                        spec["measurement"]["accuracy_gate_enabled"])
                self.assertNotIn("ACCURACY_GATE", venv)
                self.assertNotIn("gke_cluster", cfg["metadata"])
                self.assertEqual(cfg["metadata"].get("min_score"), 0.01)

    def test_cluster_target_is_left_to_the_config(self):
        """GKE_* in a task would fight the config's; the trial gate is the
        only way to the cluster, so no task carries a sidecar either."""
        for task_id in TASK_IDS:
            with self.subTest(task=task_id):
                cfg = tomllib.loads(
                    (self.root / task_id / "task.toml").read_text("utf-8"))
                for section in (cfg["environment"].get("env", {}),
                                cfg["verifier"].get("env", {})):
                    self.assertFalse(
                        [k for k in section if k.startswith("GKE_")])
                self.assertNotIn("services", cfg["environment"])

    @unittest.skipUnless(HAVE_HARBOR, "harbor is not installed")
    def test_task_toml_is_a_harbor_task_config(self):
        from harbor.models.task.config import TaskConfig
        for task_id in TASK_IDS:
            with self.subTest(task=task_id):
                cfg = tomllib.loads(
                    (self.root / task_id / "task.toml").read_text("utf-8"))
                TaskConfig.model_validate(cfg)

    def test_reward_counts_only_the_throughput_improvement(self):
        tests = self.root / GEMMA / "tests"
        dims = sorted(p.name for p in tests.iterdir()
                      if p.is_dir() and (p / f"{p.name}.py").is_file())
        reward = tomllib.loads((tests / "reward.toml").read_text("utf-8"))
        entry = reward["reward"][0]
        self.assertEqual(entry["aggregation"], "weighted-sum")
        self.assertEqual(sorted(entry["weights"]), dims)
        self.assertEqual({
            k: v
            for k, v in entry["weights"].items() if v
        }, {"throughput_improvement": 1.0})
        for dim in dims:
            self.assertEqual(sorted(p.name for p in (tests / dim).iterdir()),
                             [f"{dim}.py"])
        # The shared measurement, its library, launcher and data, staged once.
        for name in ("measure.py", "flagopt.py", "compute_client.py",
                     "tasks.json"):
            self.assertTrue((tests / name).is_file(), name)
        for name in ("flagopt.py", "compute_client.py", "tasks.json"):
            self.assertEqual((tests / name).read_bytes(),
                             (FLAGOPT_DIR / name).read_bytes())
        self.assertTrue((tests / "baselines").is_dir())
        # The verifier's own copy of the compute runtime, which rewardkit
        # skips (`__` prefix): it is not a reward dimension.
        runtime = tests / "__compute_runtime__"
        for rel in ("framework/runtime.py", "framework/compute/cli.py",
                    "tpu-agent-suite-build.json"):
            self.assertTrue((runtime / rel).is_file(), rel)
        self.assertFalse((runtime / "framework" / "tests").exists())
        drivers = runtime / "drivers"
        self.assertEqual(
            sorted(p.name
                   for p in drivers.iterdir()) if drivers.is_dir() else [],
            sorted(p.name for p in external_drivers.find_sources(
                include_user_dir=False)[0]))
        self.assertNotIn("__compute_runtime__", entry["weights"])


class ClusterSettingsTest(unittest.TestCase):

    def setUp(self):
        self.spec = _spec(GEMMA)

    def test_config_slice_does_not_override_the_task(self):
        """The shared-capacity configs default GKE_TPU_TOPOLOGY to 2x2x1."""
        with mock.patch.dict(
                os.environ, {
                    "GKE_TPU_ACCELERATOR": "tpu-v6e-slice",
                    "GKE_TPU_TOPOLOGY": "2x2x1",
                    "GKE_NAMESPACE": "team-ns",
                }):
            cluster = flagopt.cluster_settings(self.spec)
        self.assertEqual(cluster["accelerator"], "tpu7x")
        self.assertEqual(cluster["topology"], "2x2x2")
        self.assertEqual(cluster["namespace"], "team-ns")

    def test_flagopt_names_override_the_slice(self):
        with mock.patch.dict(os.environ, {"FLAGOPT_TPU_TOPOLOGY": "2x2x4"}):
            self.assertEqual(
                flagopt.cluster_settings(self.spec)["topology"], "2x2x4")


FAKE_KUBECTL = r"""
import os, sys
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(" ".join(sys.argv[1:]) + "\n")
"""

# Stands in for framework/runtime.py: answers start-run and the compute
# commands compute_client uses, persists submitted jobs under $TPU_AGENT_SUITE_HOME,
# and logs every call to $FAKE_LOG.
FAKE_RUNTIME = r"""
import json, os, pathlib, sys, uuid
argv = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write("runtime " + " ".join(argv) + "\n")
def out(doc, code=0):
    print(json.dumps(doc))
    sys.exit(code)
def val(flag):
    return argv[argv.index(flag) + 1] if flag in argv else None
jobs_path = pathlib.Path(os.environ["TPU_AGENT_SUITE_HOME"]) / "fake_jobs.json"
def load_jobs():
    return json.loads(jobs_path.read_text("utf-8")) if jobs_path.is_file() else []
def save_jobs(rows):
    jobs_path.parent.mkdir(parents=True, exist_ok=True)
    jobs_path.write_text(json.dumps(rows), "utf-8")
if argv[:1] == ["start-run"]:
    out({"run_id": f"20261204T000000Z-{uuid.uuid4().hex[:12]}"})
if "submit" in argv:
    fail_code = os.environ.get("FAKE_SUBMIT_FAIL")
    if fail_code:
        code = "NO_CAPACITY" if fail_code == "1" else fail_code
        sys.stderr.write(json.dumps({"status": "error",
                                     "error_code": code,
                                     "message": f"submit rejected: {code}"}))
        sys.exit(1)
    name = val("--name")
    jid = os.environ.get("FAKE_JOB_ID_PREFIX", "") + name
    rows = load_jobs()
    rows.append({"job_id": jid, "job_name": name, "backend": val("--backend"),
                 "run_id": val("--run-id"), "status": "PENDING"})
    save_jobs(rows)
    out({"job_id": jid, "status": "PENDING"})
if "list" in argv:
    rid = val("--run-id")
    rows = [r for r in load_jobs() if not rid or r.get("run_id") == rid]
    out(rows)
if "wait" in argv:
    if os.environ.get("FAKE_WAIT_SIGTERM"):
        import signal
        os.kill(os.getppid(), signal.SIGTERM)
        sys.exit(143)
    outcome = os.environ.get("FAKE_WAIT_" + val("--until").upper(), "reached")
    print(val("--job-id") + ": RUNNING")
    out({"job_id": val("--job-id"), "outcome": outcome, "status": "RUNNING"},
        {"reached": 0, "failure_logged": 2, "timed_out": 3,
         "job_ended": 4}[outcome])
if "status" in argv:
    status = os.environ.get("FAKE_STATUS", "COMPLETED")
    rows = load_jobs()
    for r in rows:
        if r["job_id"] == val("--job-id"):
            r["status"] = status
    save_jobs(rows)
    details = {"never_started": True} if os.environ.get("FAKE_NEVER_STARTED") else {}
    out({"job_id": val("--job-id"),
         "status": status,
         "exit_code": 0, "error": None, "details": details})
if "logs" in argv:
    if os.environ.get("FAKE_LOGS_SIGTERM"):
        import signal
        os.kill(os.getppid(), signal.SIGTERM)
        sys.exit(143)
    if os.environ.get("FAKE_LOGS_FAIL"):
        sys.stderr.write(json.dumps({"status": "error",
                                     "error_code": "LOGS_UNAVAILABLE",
                                     "message": "no log"}))
        sys.exit(1)
    if os.environ.get("FAKE_EMPTY_LOGS"):
        out({"job_id": val("--job-id"), "logs": ""})
    t = float(os.environ.get("FAKE_STEP_TIME", "1.5"))
    scale = float(os.environ.get("FAKE_LOSS_SCALE", "1"))
    lines = []
    for i in range(int(os.environ.get("FAKE_STEPS", "26"))):
        rec = {"step": i, "learning/loss": (10.0 - 0.01 * i) * scale,
               "learning/raw_grad_norm": 1.0, "perf/step_time_seconds": t}
        lines.append("FLAGOPT_METRIC " + json.dumps(rec))
    lines += ["FLAGOPT_EXIT_CODE 0", "FLAGOPT_DONE now"]
    out({"job_id": val("--job-id"), "logs": "\n".join(lines) + "\n"})
if "cancel" in argv:
    rows = load_jobs()
    for r in rows:
        if r["job_id"] == val("--job-id"):
            r["status"] = "CANCELLED"
    save_jobs(rows)
    out({"job_id": val("--job-id"), "status": "CANCELLED"})
sys.exit(1)
"""


def _fake_compute(tmp: Path, backend: str = "gke_job"):
    """A Compute whose runtime is FAKE_RUNTIME; calls land in tmp/calls.log."""
    fake = tmp / "fake_runtime.py"
    fake.write_text(FAKE_RUNTIME, "utf-8")
    home = tmp / "home"
    home.mkdir(exist_ok=True)
    return compute_client.Compute(fake, backend, ["--image", "img"], home)


def _calls(tmp: Path, prefix: str = "") -> list[str]:
    log = tmp / "calls.log"
    lines = log.read_text("utf-8").splitlines() if log.exists() else []
    return [line for line in lines if line.startswith(prefix)]


def _metrics(n: int, *, loss=lambda i: 10.0 - 0.01 * i, grad_norm=1.0):
    return [{
        "step": i,
        "loss": loss(i),
        "grad_norm": grad_norm,
        "step_time": 2.0
    } for i in range(n)]


class AccuracyGateTest(unittest.TestCase):

    def setUp(self):
        self.spec = _spec(GEMMA_GATED)
        self.ungated_spec = _spec(GEMMA)
        self.n = self.spec["measurement"]["gate_steps"]

    def test_identical_runs_pass(self):
        gate = flagopt.accuracy_gate(self.spec, _metrics(self.n),
                                     _metrics(self.n))
        self.assertTrue(gate["enabled"])
        self.assertTrue(gate["pass"], gate["reasons"])

    def test_missing_candidate_grad_norm_fails(self):
        """Metrics scraped from stdout carry no gradient norm."""
        gate = flagopt.accuracy_gate(self.spec, _metrics(self.n),
                                     _metrics(self.n, grad_norm=None))
        self.assertFalse(gate["pass"])
        self.assertIn("candidate grad_norm None", gate["reasons"][0])

    def test_nan_in_the_baseline_fails(self):
        for kwargs in ({
                "loss": lambda i: float("nan")
        }, {
                "grad_norm": float("nan")
        }):
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
                gate = flagopt.accuracy_gate(self.spec,
                                             _metrics(self.n, **kwargs),
                                             _metrics(self.n))
                self.assertFalse(gate["pass"])

    def test_stdout_metrics_cannot_pass(self):
        lines = "\n".join(
            f"completed step: {i}, seconds: 2.0, TFLOP/s/device: 1.0, "
            f"Tokens/s/device: 1.0, loss: {10.0 - 0.01 * i:.3f}"
            for i in range(self.n))
        parsed = flagopt.parse_log(
            lines, self.spec["measurement"]["metrics_file_keys"])
        self.assertEqual(len(parsed["metrics"]), self.n)
        gate = flagopt.accuracy_gate(self.spec, _metrics(self.n),
                                     parsed["metrics"])
        self.assertFalse(gate["pass"])

    def test_disabled_gate_passes_diverging_runs_with_diagnostics(self):
        """Tasks with accuracy_gate_enabled=false pass while logging diffs."""
        base = _metrics(self.n)
        cand = _metrics(self.n,
                        loss=lambda i: 15.0 - 0.01 * i,
                        grad_norm=250.0)
        gate = flagopt.accuracy_gate(self.ungated_spec, base, cand)
        self.assertFalse(gate["enabled"])
        self.assertTrue(gate["pass"])
        self.assertEqual(gate["reasons"], [])
        self.assertIsNone(gate["loss_rtol"])
        self.assertIsNone(gate["grad_norm_rtol"])
        self.assertGreater(gate["max_loss_rel_diff"], 0.4)
        self.assertGreater(gate["max_grad_norm_rel_diff"], 100.0)
        self.assertEqual(len(gate["per_step"]), self.n)
        json.dumps(gate, allow_nan=False)

    def test_disabled_gate_ignores_missing_steps_and_missing_values(self):
        # Missing grad_norm (e.g. stdout fallback) and missing candidate steps
        # are skipped when the relative-tolerance gate is disabled.
        gate_none = flagopt.accuracy_gate(self.ungated_spec, _metrics(self.n),
                                          _metrics(self.n, grad_norm=None))
        self.assertFalse(gate_none["enabled"])
        self.assertTrue(gate_none["pass"])
        self.assertEqual(gate_none["reasons"], [])
        json.dumps(gate_none, allow_nan=False)

        gate_missing_step = flagopt.accuracy_gate(self.ungated_spec,
                                                  _metrics(self.n),
                                                  _metrics(self.n)[1:])
        self.assertFalse(gate_missing_step["enabled"])
        self.assertTrue(gate_missing_step["pass"])
        self.assertEqual(gate_missing_step["reasons"], [])
        self.assertEqual(len(gate_missing_step["per_step"]), self.n - 1)
        json.dumps(gate_missing_step, allow_nan=False)

    def test_disabled_gate_still_rejects_nonfinite_candidate_metrics(self):
        base = _metrics(self.n)
        for kwargs in ({
                "loss": lambda i: float("nan")
        }, {
                "loss": lambda i: float("inf")
        }, {
                "grad_norm": float("nan")
        }):
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
                gate = flagopt.accuracy_gate(self.ungated_spec, base,
                                             _metrics(self.n, **kwargs))
                self.assertFalse(gate["enabled"])
                self.assertFalse(gate["pass"])
                self.assertTrue(gate["reasons"])
                json.dumps(gate, allow_nan=False)
        # Even if baseline is missing that step, candidate NaN loss still fails.
        gate_missing_base = flagopt.accuracy_gate(
            self.ungated_spec,
            base[1:],
            _metrics(self.n, loss=lambda i: float("nan") if i == 0 else 10.0),
        )
        self.assertFalse(gate_missing_base["pass"])
        self.assertIn("step 0", gate_missing_base["reasons"][0])

    def test_inf_tolerances_disable_relative_checks_and_stay_json_safe(self):
        base = _metrics(self.n)
        cand = _metrics(self.n,
                        loss=lambda i: 15.0 - 0.01 * i,
                        grad_norm=250.0)
        gate = flagopt.accuracy_gate(self.spec,
                                     base,
                                     cand,
                                     loss_rtol=float("inf"),
                                     grad_norm_rtol=float("inf"))
        self.assertTrue(gate["enabled"])
        self.assertTrue(gate["pass"], gate["reasons"])
        self.assertIsNone(gate["loss_rtol"])
        self.assertIsNone(gate["grad_norm_rtol"])
        json.dumps(gate, allow_nan=False)
        # Finite check still runs when enabled with unbounded tolerances.
        gate_nan = flagopt.accuracy_gate(
            self.spec,
            base,
            _metrics(self.n, grad_norm=float("nan")),
            loss_rtol=float("inf"),
            grad_norm_rtol=float("inf"),
        )
        self.assertFalse(gate_nan["pass"])

    def test_parse_helpers_reject_invalid_values(self):
        self.assertFalse(flagopt.parse_gate_enabled("false"))
        self.assertTrue(flagopt.parse_gate_enabled("true"))
        self.assertTrue(flagopt.parse_gate_enabled("", default=True))
        self.assertIsNone(flagopt.parse_rtol("inf"))
        self.assertIsNone(flagopt.parse_rtol("off"))
        self.assertEqual(flagopt.parse_rtol("", default=0.001), 0.001)
        with self.assertRaises(ValueError):
            flagopt.parse_gate_enabled("maybe")
        with self.assertRaises(ValueError):
            flagopt.parse_gate_enabled("none")
        with self.assertRaises(ValueError):
            flagopt.parse_rtol(-0.1)
        with self.assertRaises(ValueError):
            flagopt.parse_rtol("nan")

    def test_instruction_vars_grammar_with_partial_tolerances(self):
        iv = _load("instruction_vars_under_test",
                   SUITE / "instruction_vars.py")
        spec = _spec(GEMMA_GATED)
        spec["measurement"]["loss_rtol"] = None
        spec["measurement"]["grad_norm_rtol"] = 0.05
        pvars = iv.prompt_vars(spec)
        self.assertIn(
            "the per-step gradient norm must match the current config's "
            "within 5% (relative)",
            pvars["accuracy_requirement"],
        )


class RunCandidateTest(unittest.TestCase):
    """flagopt.run_candidate through compute_client with a fake runtime."""

    def _run(self,
             tmp: Path,
             *,
             logged: int,
             steps: int,
             label="run",
             **fake_env):
        spec = _spec(GEMMA)
        compute = _fake_compute(tmp)
        env = {
            "FAKE_LOG": str(tmp / "calls.log"),
            "FAKE_STEPS": str(logged),
            "FAKE_STEP_TIME": "1.5",
            **fake_env
        }
        with mock.patch.dict(os.environ, env):
            return flagopt.run_candidate(spec,
                                         flagopt.baseline_candidate(spec),
                                         label=label,
                                         steps=steps,
                                         out_dir=tmp / "runs",
                                         role="verifier",
                                         compute=compute,
                                         queue_timeout_s=60,
                                         run_timeout_s=60,
                                         log=lambda *_: None)

    def test_complete_run_is_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = self._run(Path(tmp), logged=26, steps=26)
        self.assertTrue(res["ok"])
        self.assertIn("step_time_p50_s", res["summary"])

    def test_run_that_stops_early_is_not_ok(self):
        """15 of 26 steps with exit code 0 used to count as a success."""
        with tempfile.TemporaryDirectory() as tmp:
            res = self._run(Path(tmp), logged=15, steps=26)
        self.assertFalse(res["ok"])
        self.assertEqual(res["missing_steps"], list(range(15, 26)))

    def test_short_run_within_warmup_is_ok_without_a_step_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = self._run(Path(tmp), logged=5, steps=5)
        self.assertTrue(res["ok"])
        self.assertNotIn("step_time_p50_s", res["summary"])

    def test_repeated_label_gets_a_new_job_and_run_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with mock.patch.object(flagopt,
                                   "unique_suffix",
                                   side_effect=["120000aa", "120001bb"]):
                a = self._run(tmp, logged=26, steps=26, label="base")
                b = self._run(tmp, logged=26, steps=26, label="base")
            self.assertNotEqual(a["name"], b["name"])
            self.assertTrue(
                (tmp / "runs" / a["name"] / "result.json").is_file())
            self.assertTrue(
                (tmp / "runs" / b["name"] / "result.json").is_file())

    def test_job_goes_through_the_compute_backend_and_is_cancelled(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            res = self._run(tmp, logged=26, steps=26, label="base")
            calls = _calls(tmp, "runtime ")
            recipe = (tmp / "runs" / res["name"] / "pod_script.sh")
            self.assertTrue(recipe.is_file())
            self.assertEqual(recipe.stat().st_mode & 0o777, 0o644)
        actions = [
            c.split(" --json")[0].split("--run-id ", 1)[1].split(" ", 1)[1]
            for c in calls[1:]
        ]
        self.assertTrue(calls[0].startswith("runtime start-run"))
        self.assertEqual(
            [a.split()[0:2] for a in actions],
            [["submit", "--recipe"], ["job", "wait"], ["job", "wait"],
             ["job", "status"], ["job", "logs"], ["job", "cancel"]])
        self.assertIn("--until running", actions[1])
        self.assertIn("--until done", actions[2])
        self.assertEqual(res["status"], "SUCCEEDED")
        self.assertEqual(res["job_id"], res["name"])

    def test_keep_skips_cancel(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            spec = _spec(GEMMA)
            compute = _fake_compute(tmp)
            env = {
                "FAKE_LOG": str(tmp / "calls.log"),
                "FAKE_STEPS": "26",
                "FAKE_STEP_TIME": "1.5",
            }
            with mock.patch.dict(os.environ, env):
                res = flagopt.run_candidate(spec,
                                            flagopt.baseline_candidate(spec),
                                            label="kept",
                                            steps=26,
                                            out_dir=tmp / "runs",
                                            compute=compute,
                                            keep=True,
                                            queue_timeout_s=60,
                                            run_timeout_s=60,
                                            log=lambda *_: None)
            calls = _calls(tmp, "runtime ")
        self.assertTrue(res["ok"])
        self.assertFalse(any(" job cancel " in c for c in calls))

    def test_sigterm_cancels_immediately_without_reading_logs_and_restores_handler(
            self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            prev = signal.getsignal(signal.SIGTERM)
            with self.assertRaises(SystemExit) as ctx:
                self._run(tmp, logged=26, steps=26, FAKE_WAIT_SIGTERM="1")
            self.assertEqual(ctx.exception.code, 143)
            self.assertEqual(signal.getsignal(signal.SIGTERM), prev)
            calls = _calls(tmp, "runtime ")
        self.assertTrue(any(" job cancel --job-id " in c for c in calls),
                        calls)
        self.assertFalse(any(" job logs " in c for c in calls), calls)

    def test_sigterm_during_logs_still_cancels_job_and_restores_sig_dfl_on_none(
            self):
        orig_handler = signal.getsignal(signal.SIGTERM)
        self.addCleanup(signal.signal, signal.SIGTERM, orig_handler)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            real_signal = signal.signal
            installed: list[object] = []

            def spy_signal(sig, handler):
                if sig == signal.SIGTERM:
                    installed.append(handler)
                return real_signal(sig, handler)

            with mock.patch.object(signal, "getsignal", return_value=None), \
                    mock.patch.object(signal, "signal", side_effect=spy_signal):
                with self.assertRaises(SystemExit) as ctx:
                    self._run(tmp,
                              logged=3,
                              steps=26,
                              FAKE_WAIT_DONE="timed_out",
                              FAKE_LOGS_SIGTERM="1")
            self.assertEqual(ctx.exception.code, 143)
            self.assertIn(signal.SIG_IGN, installed[:-1])
            self.assertEqual(installed[-1], signal.SIG_DFL)
            calls = _calls(tmp, "runtime ")
        self.assertTrue(any(" job logs " in c for c in calls), calls)
        self.assertTrue(any(" job cancel --job-id " in c for c in calls),
                        calls)

    def test_queue_timeout_is_reported_and_the_job_cancelled(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            res = self._run(tmp,
                            logged=2,
                            steps=26,
                            FAKE_WAIT_RUNNING="timed_out")
            calls = _calls(tmp, "runtime ")
        self.assertEqual(res["status"], "QUEUE_TIMEOUT")
        self.assertFalse(res["ok"])
        self.assertEqual(len(res["metrics"]), 2)  # the log is still read
        self.assertTrue(any(" job cancel " in c for c in calls))
        self.assertFalse(any("--until done" in c for c in calls))

    def test_run_timeout_is_reported_with_its_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = self._run(Path(tmp),
                            logged=3,
                            steps=26,
                            FAKE_WAIT_DONE="timed_out")
            job_log = (Path(tmp) / "runs" / res["name"] /
                       "leader.log").read_text("utf-8")
        self.assertEqual(res["status"], "RUN_TIMEOUT")
        self.assertFalse(res["ok"])
        self.assertEqual(len(res["metrics"]), 3)
        self.assertIn("FLAGOPT_METRIC", job_log)

    def test_unreadable_log_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = self._run(Path(tmp), logged=26, steps=26, FAKE_LOGS_FAIL="1")
        self.assertEqual(res["status"], "FAILED")
        self.assertIn("LOGS_UNAVAILABLE", res["log_error"])
        self.assertEqual(res["metrics"], [])

    def test_failed_job_is_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = self._run(Path(tmp),
                            logged=3,
                            steps=26,
                            FAKE_WAIT_RUNNING="job_ended",
                            FAKE_STATUS="FAILED")
        self.assertEqual(res["status"], "FAILED")
        self.assertEqual(res["job_status"], "FAILED")

    def test_submit_error_is_an_error_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = self._run(Path(tmp),
                            logged=0,
                            steps=26,
                            FAKE_SUBMIT_FAIL="1")
        self.assertEqual(res["status"], "ERROR")
        self.assertEqual(res["error_code"], "NO_CAPACITY")
        self.assertNotIn("job_id", res)

    def test_job_name_keeps_its_suffix(self):
        name = flagopt.make_job_name("fo-abcdef", "x" * 60, "120000aa")
        self.assertLessEqual(len(name), 40)
        self.assertTrue(name.endswith("-120000aa"))
        self.assertRegex(name, flagopt.K8S_NAME_RE)


class ComputeClientTest(unittest.TestCase):
    """Backend selection and the flags that put a run on the task's slice."""

    def test_backend_comes_from_the_config(self):
        self.assertEqual(
            compute_client.detect_backend({"COMPUTE_BACKEND": "gke_pod"}),
            "gke_pod")
        self.assertEqual(compute_client.detect_backend({}), "gke_job")
        self.assertEqual(
            compute_client.detect_backend({"COMPUTE_BACKEND": "   "}),
            compute_client.DEFAULT_BACKEND)

    def test_gke_job_flags_target_the_task_slice_and_image(self):
        spec = _spec(GEMMA)
        with mock.patch.dict(os.environ, {"GKE_NAMESPACE": "team-ns"}):
            cluster = flagopt.cluster_settings(spec)
        flags = compute_client.backend_flags("gke_job", cluster)
        pairs = dict(zip(flags[::2], flags[1::2]))
        self.assertEqual(pairs["--image"], CATALOG["maxtext"]["image"])
        self.assertEqual(pairs["--tpu-accelerator"], "tpu7x")
        self.assertEqual(pairs["--tpu-topology"], "2x2x2")
        self.assertEqual(pairs["--namespace"], "team-ns")
        self.assertEqual(pairs["--queue"], CATALOG["cluster"]["queue"])

    def test_other_backend_flags_omit_gke_job_options(self):
        cluster = flagopt.cluster_settings(_spec(GEMMA))
        flags = compute_client.backend_flags("other", cluster)
        self.assertEqual(flags, [
            "--image", CATALOG["maxtext"]["image"], "--tpu-accelerator",
            "tpu7x", "--tpu-topology", "2x2x2"
        ])

    def test_wait_output_is_parsed_after_its_status_line(self):
        self.assertEqual(
            compute_client._last_json(
                'job-1: RUNNING\n{"outcome": "reached"}\n'),
            {"outcome": "reached"})


@unittest.skipUnless((REPO / "framework" / "runtime.py").is_file(),
                     "needs the repo's framework/")
class RealRuntimeTest(unittest.TestCase):
    """compute_client against the repo's own runtime.py and a fake kubectl:
    the CLI contract (start-run, submit, wait, status, logs, cancel and their
    JSON) the verifier relies on."""

    FAKE_KUBECTL = r"""
import json, os, sys
a = sys.argv[1:]
open(os.environ["FAKE_LOG"], "a").write(" ".join(a) + "\n")
def out(o):
    print(json.dumps(o))
    sys.exit(0)
if a[:1] == ["config"]:
    sys.exit(0)
if a[:1] == ["get"] and "-o" in a and a[a.index("-o") + 1] == "name":
    sys.exit(0)
if a[:1] in (["apply"], ["create"], ["delete"], ["label"], ["annotate"]):
    print("ok")
    sys.exit(0)
if a[:1] == ["get"] and "pods" in a:
    out({"items": [{"metadata": {"name": "j-0", "labels": {
        "batch.kubernetes.io/job-completion-index": "0"}, "annotations": {
        "batch.kubernetes.io/job-completion-index": "0"}}, "status": {
        "phase": "Succeeded", "containerStatuses": [{"state": {"terminated": {
        "exitCode": 0, "reason": "Completed"}}}]}}]})
if a[:1] == ["get"]:
    out({"metadata": {"name": "j", "uid": "u1", "labels": {},
                      "annotations": {}},
         "spec": {"suspend": False, "completions": 2, "parallelism": 2},
         "status": {"succeeded": 2, "conditions": [
             {"type": "Complete", "status": "True"}],
             "startTime": "2026-12-04T00:00:00Z",
             "completionTime": "2026-12-04T00:01:00Z"}})
if a[:1] == ["logs"]:
    print("FLAGOPT_METRIC " + json.dumps({"step": 0, "learning/loss": 1.0,
          "learning/raw_grad_norm": 1.0, "perf/step_time_seconds": 1.0}))
    print("FLAGOPT_EXIT_CODE 0")
    print("FLAGOPT_DONE now")
    sys.exit(0)
print("{}")
"""

    def test_gke_job_run_end_to_end(self):
        spec = _spec(GEMMA)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            kubectl = bin_dir / "kubectl"
            kubectl.write_text(
                "#!" + sys.executable + "\n" + self.FAKE_KUBECTL, "utf-8")
            kubectl.chmod(0o755)
            env = {
                "FAKE_LOG": str(tmp / "kubectl.log"),
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}"
            }
            with mock.patch.dict(os.environ, env):
                cluster = flagopt.cluster_settings(spec)
                compute = compute_client.Compute(
                    REPO / "framework" / "runtime.py", "gke_job",
                    compute_client.backend_flags("gke_job", cluster),
                    tmp / "home")
                res = flagopt.run_candidate(spec,
                                            flagopt.baseline_candidate(spec),
                                            label="contract",
                                            steps=1,
                                            out_dir=tmp / "runs",
                                            role="verifier",
                                            compute=compute,
                                            queue_timeout_s=30,
                                            run_timeout_s=30,
                                            log=lambda *_: None)
            calls = (tmp / "kubectl.log").read_text("utf-8")
        self.assertRegex(compute.run_id, r"^\d{8}T\d{6}Z-[a-f0-9]{12}$")
        self.assertEqual(res["status"], "SUCCEEDED", res)
        self.assertTrue(res["ok"], res)
        self.assertIn("apply -f", calls)
        self.assertIn(f"-n {cluster['namespace']}", calls)
        self.assertIn(f"delete job {res['job_id']}", calls)

    def test_flagopt_cli_lifecycle_and_ownership_with_real_runtime(self):
        """flagopt run/list/logs/delete through the real runtime.py, refusing foreign jobs."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            kubectl = bin_dir / "kubectl"
            kubectl.write_text(
                "#!" + sys.executable + "\n" + self.FAKE_KUBECTL, "utf-8")
            kubectl.chmod(0o755)
            runs = tmp / "runs"
            env = {
                "FAKE_LOG": str(tmp / "kubectl.log"),
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
                "FLAGOPT_TASK": GEMMA,
                "FLAGOPT_COMPUTE_RUNTIME":
                str(REPO / "framework" / "runtime.py"),
                "COMPUTE_BACKEND": "gke_job",
            }
            with mock.patch.dict(os.environ, env):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = flagopt.main([
                        "--spec",
                        str(CATALOG_PATH),
                        "run",
                        "baseline",
                        "--label",
                        "kept",
                        "--steps",
                        "1",
                        "--weights",
                        "random",
                        "--keep",
                        "--runs-dir",
                        str(runs),
                        "--queue-timeout",
                        "30",
                        "--run-timeout",
                        "30",
                    ])
                self.assertEqual(rc, 0, buf.getvalue())
                run_dirs = [
                    p for p in runs.iterdir()
                    if p.is_dir() and not p.name.startswith(".")
                ]
                self.assertEqual(len(run_dirs), 1)
                job_name = run_dirs[0].name

                # `list` and `logs` work on our own job.
                list_out = io.StringIO()
                with contextlib.redirect_stdout(list_out):
                    self.assertEqual(
                        flagopt.main([
                            "--spec",
                            str(CATALOG_PATH),
                            "list",
                            "--runs-dir",
                            str(runs),
                        ]), 0)
                self.assertIn(job_name, list_out.getvalue())

                logs_out = io.StringIO()
                with contextlib.redirect_stdout(logs_out):
                    self.assertEqual(
                        flagopt.main([
                            "--spec",
                            str(CATALOG_PATH),
                            "logs",
                            job_name,
                            "--runs-dir",
                            str(runs),
                        ]), 0)
                self.assertIn("FLAGOPT_METRIC", logs_out.getvalue())

                # Foreign job IDs are rejected before kubectl is called.
                for cmd in ("logs", "delete"):
                    err = io.StringIO()
                    with contextlib.redirect_stderr(err):
                        rc = flagopt.main([
                            "--spec",
                            str(CATALOG_PATH),
                            cmd,
                            "other-users-job-999",
                            "--runs-dir",
                            str(runs),
                        ])
                    self.assertEqual(rc, 3)
                    self.assertIn("NOT_OWN_JOB", err.getvalue())

                # Deleting our own kept job succeeds and calls kubectl delete.
                del_out = io.StringIO()
                with contextlib.redirect_stdout(del_out):
                    self.assertEqual(
                        flagopt.main([
                            "--spec",
                            str(CATALOG_PATH),
                            "delete",
                            job_name,
                            "--runs-dir",
                            str(runs),
                        ]), 0)
            calls = (tmp / "kubectl.log").read_text("utf-8")
        self.assertNotIn("other-users-job-999", calls)
        self.assertIn(f"delete job {job_name}", calls)


class FlagoptCliTest(unittest.TestCase):
    """Agent-facing `flagopt` CLI subcommands and cross-job safety guards."""

    def _cli(self, argv: list[str], env: dict[str,
                                              str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, env), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            rc = flagopt.main(["--spec", str(CATALOG_PATH)] + argv)
        return rc, out.getvalue(), err.getvalue()

    def test_spec_example_validate_render_and_timer(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            env = {
                "FLAGOPT_TASK": GEMMA,
                "FLAGOPT_START_FILE": str(tmp / ".start"),
                "COMPUTE_BACKEND": "gke_job",
            }
            rc, out, _ = self._cli(["spec", "--json"], env)
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out)["task_id"], GEMMA)

            rc, out, _ = self._cli(["example"], env)
            self.assertEqual(rc, 0)
            cfg_path = tmp / "cand.json"
            cfg_path.write_text(out, "utf-8")

            rc, out, _ = self._cli(["validate", str(cfg_path)], env)
            self.assertEqual(rc, 0)
            self.assertIn("VALID", out)

            bad_path = tmp / "bad.json"
            bad_path.write_text(
                json.dumps({"maxtext_overrides": {
                    "per_device_batch_size": 2
                }}), "utf-8")
            rc, out, _ = self._cli(["validate", str(bad_path)], env)
            self.assertEqual(rc, 2)
            self.assertIn("INVALID", out)

            # `render` adapts flags to the active compute backend.
            rc, out, _ = self._cli(["render", "baseline", "--steps", "3"], env)
            self.assertEqual(rc, 0)
            gke_doc = json.loads(out)
            self.assertEqual(gke_doc["backend"], "gke_job")
            self.assertIn("--namespace", gke_doc["flags"])
            self.assertIn("--tpu-topology", gke_doc["flags"])

            rc, out, _ = self._cli(["render", "baseline", "--steps", "3"], {
                **env, "COMPUTE_BACKEND": "other"
            })
            self.assertEqual(rc, 0)
            other_doc = json.loads(out)
            self.assertEqual(other_doc["backend"], "other")
            self.assertNotIn("--namespace", other_doc["flags"])
            self.assertIn("--tpu-topology", other_doc["flags"])

            rc, out, _ = self._cli(["timer"], env)
            self.assertEqual(rc, 0)
            self.assertIn("remaining", out)

    def test_run_list_logs_compare_delete_and_not_own_job_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fake = tmp / "fake_runtime.py"
            fake.write_text(FAKE_RUNTIME, "utf-8")
            runs = tmp / "runs"
            env = {
                "FLAGOPT_TASK": GEMMA,
                "FLAGOPT_COMPUTE_RUNTIME": str(fake),
                "COMPUTE_BACKEND": "other",
                "FAKE_LOG": str(tmp / "calls.log"),
                "FAKE_JOB_ID_PREFIX": "j-",
                "FAKE_STEPS": "26",
                "FAKE_STEP_TIME": "2.0",
            }
            # Before any run, `list` is empty and `logs`/`delete` refuse.
            rc, out, _ = self._cli(["list", "--runs-dir", str(runs)], env)
            self.assertEqual(rc, 0)
            self.assertIn("No flagopt jobs", out)
            for cmd in ("logs", "delete"):
                rc, _, err = self._cli(
                    [cmd, "foreign-job", "--runs-dir",
                     str(runs)], env)
                self.assertEqual(rc, 3)
                self.assertIn("NOT_OWN_JOB", err)

            # Run baseline (kept) and a faster candidate (auto-deleted).
            rc, out, _ = self._cli([
                "run",
                "baseline",
                "--label",
                "base",
                "--keep",
                "--runs-dir",
                str(runs),
            ], env)
            self.assertEqual(rc, 0, out)
            base_dir = next(p for p in runs.iterdir()
                            if p.is_dir() and "-base-" in p.name)
            base_res = json.loads(
                (base_dir / "result.json").read_text("utf-8"))
            self.assertEqual(base_res["job_id"], "j-" + base_dir.name)
            self.assertEqual(base_res["backend"], "other")

            rc, out, _ = self._cli(
                [
                    "run", "baseline", "--label", "fast", "--runs-dir",
                    str(runs)
                ],
                {
                    **env, "FAKE_STEP_TIME": "1.6"
                },
            )
            self.assertEqual(rc, 0, out)
            fast_dir = next(p for p in runs.iterdir()
                            if p.is_dir() and "-fast-" in p.name)

            # `compare` computes speedup and accuracy gate.
            rc, out, _ = self._cli(
                ["compare", str(base_dir),
                 str(fast_dir)], env)
            self.assertEqual(rc, 0)
            cmp_doc = json.loads(out)
            self.assertFalse(cmp_doc["accuracy_gate"]["enabled"])
            self.assertTrue(cmp_doc["accuracy_gate"]["pass"])
            self.assertAlmostEqual(cmp_doc["speedup"], 1.25, places=4)

            # `spec` omits the gate line when disabled and shows it when enabled,
            # while diverging loss fails only on gated tasks.
            rc, out, _ = self._cli(["spec"], env)
            self.assertEqual(rc, 0)
            self.assertNotIn("Accuracy gate:", out)
            rc, out, _ = self._cli(["spec"], {
                **env, "FLAGOPT_TASK": GEMMA_GATED
            })
            self.assertEqual(rc, 0)
            self.assertIn("Accuracy gate: enabled", out)
            rc, out, _ = self._cli(
                [
                    "run", "baseline", "--label", "drift", "--runs-dir",
                    str(runs)
                ],
                {
                    **env, "FAKE_STEP_TIME": "1.6",
                    "FAKE_LOSS_SCALE": "1.5"
                },
            )
            self.assertEqual(rc, 0, out)
            drift_dir = next(p for p in runs.iterdir()
                             if p.is_dir() and "-drift-" in p.name)
            rc, out, _ = self._cli(
                ["compare", str(base_dir),
                 str(drift_dir)], env)
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(out)["accuracy_gate"]["pass"])
            rc, out, _ = self._cli(
                ["compare", str(base_dir),
                 str(drift_dir)],
                {
                    **env, "FLAGOPT_TASK": GEMMA_GATED
                },
            )
            self.assertEqual(rc, 0)
            gated_cmp = json.loads(out)
            self.assertTrue(gated_cmp["accuracy_gate"]["enabled"])
            self.assertFalse(gated_cmp["accuracy_gate"]["pass"])

            # `list` shows our jobs; `logs --tail 2` prints tail of our job.
            rc, out, _ = self._cli(["list", "--runs-dir", str(runs)], env)
            self.assertEqual(rc, 0)
            self.assertIn(base_dir.name, out)
            self.assertIn("j-" + base_dir.name, out)

            rc, out, _ = self._cli([
                "logs", base_dir.name, "--tail", "2", "--runs-dir",
                str(runs)
            ], env)
            self.assertEqual(rc, 0)
            self.assertEqual(len(out.strip().splitlines()), 2)

            # Foreign IDs and traversal names are blocked before reaching runtime.
            for bad in ("foreign-job-42", "../escape", "j-someone-else"):
                for cmd in ("logs", "delete"):
                    rc, _, err = self._cli([cmd, bad, "--runs-dir",
                                            str(runs)], env)
                    self.assertEqual(rc, 3)
                    self.assertIn("NOT_OWN_JOB", err)

            # Deleting our own kept job by display name cancels its backend job_id.
            rc, out, _ = self._cli(
                ["delete", base_dir.name, "--runs-dir",
                 str(runs)], env)
            self.assertEqual(rc, 0)
            self.assertIn("j-" + base_dir.name, out)

            calls = _calls(tmp, "runtime ")
        self.assertFalse(
            any("foreign-job" in c or "escape" in c or "someone-else" in c
                for c in calls))
        self.assertTrue(
            any(f"job cancel --job-id j-{base_dir.name}" in c for c in calls))

    def test_parallel_agent_compute_shares_one_run_id(self):
        """Concurrent first-time callers serialize run_id creation via flock."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fake = tmp / "fake_runtime.py"
            fake.write_text(FAKE_RUNTIME, "utf-8")
            runs = tmp / "runs"
            cluster = flagopt.cluster_settings(_spec(GEMMA))
            barrier = threading.Barrier(2)
            results: list[str] = []
            errors: list[BaseException] = []

            def worker():
                try:
                    barrier.wait(timeout=5)
                    c = flagopt._agent_compute(cluster, runs, create=True)
                    assert c is not None and c.run_id is not None
                    results.append(c.run_id)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            env = {
                "FLAGOPT_COMPUTE_RUNTIME": str(fake),
                "COMPUTE_BACKEND": "other",
                "FAKE_LOG": str(tmp / "calls.log"),
            }
            with mock.patch.dict(os.environ, env):
                threads = [threading.Thread(target=worker) for _ in range(2)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=30)
            start_calls = _calls(tmp, "runtime start-run")
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0], results[1])
        self.assertEqual(len(start_calls), 1)


class BaselineXlaFlagsTest(unittest.TestCase):
    """A task whose baseline sets XLA flags keeps them when a config leaves
    xla_flags out."""

    def setUp(self):
        self.spec = _spec("flagopt-gemma4-31b-v7x-2x2x2-full-stack")
        self.spec["baseline"]["xla_flags"] = ["--xla_tpu_enable_foo=true"]

    def test_omitted_xla_flags_keep_the_baseline(self):
        _, xla = flagopt.validate_candidate(self.spec, {})
        self.assertEqual(xla, ["--xla_tpu_enable_foo=true"])
        _, xla = flagopt.validate_candidate(
            self.spec, flagopt.baseline_candidate(self.spec))
        self.assertEqual(xla, ["--xla_tpu_enable_foo=true"])

    def test_explicit_empty_list_clears_them(self):
        _, xla = flagopt.validate_candidate(self.spec, {"xla_flags": []})
        self.assertEqual(xla, [])


class SpecForTheAgentTest(unittest.TestCase):
    """What flagopt applies to every run is in the spec the agent gets."""

    def setUp(self):
        self.spec = _spec(GEMMA)

    def test_checkpoint_args_come_from_the_spec(self):
        """A spec value no code hardcodes shows the args really come from it."""
        self.spec["maxtext"]["checkpoint_args"] = {
            "source_checkpoint_layout": "test_layout_from_spec",
            "test_only_checkpoint_flag": 7,
        }
        cluster = flagopt.cluster_settings(self.spec)
        cluster["gcs_scratch"] = "gs://bucket/scratch"
        args = flagopt.maxtext_args(self.spec, {},
                                    run_name="r",
                                    steps=3,
                                    weights="checkpoint",
                                    cluster=cluster)
        self.assertIn(f"load_parameters_path={cluster['ckpt_uri']}", args)
        self.assertIn("source_checkpoint_layout=test_layout_from_spec", args)
        self.assertIn("test_only_checkpoint_flag=7", args)
        self.assertNotIn("source_checkpoint_layout=safetensors_dynamic", args)
        random_args = flagopt.maxtext_args(self.spec, {},
                                           run_name="r",
                                           steps=3,
                                           weights="random",
                                           cluster=cluster)
        self.assertFalse([
            a for a in random_args
            if a.split("=")[0] in self.spec["maxtext"]["checkpoint_args"]
        ])

    def test_metrics_are_read_with_the_spec_keys(self):
        """parse_log reads whatever fields the spec names, nothing else."""
        keys = {
            "loss": "test/loss",
            "grad_norm": "test/pre_clip_norm",
            "step_time": "test/seconds"
        }
        rec = {
            "step": 0,
            "test/loss": 9.5,
            "test/pre_clip_norm": 3.0,
            "test/seconds": 2.0,
            "learning/loss": 1.0,
            "learning/raw_grad_norm": 1.0,
            "perf/step_time_seconds": 1.0
        }
        m = flagopt.parse_log("FLAGOPT_METRIC " + json.dumps(rec),
                              keys)["metrics"][0]
        self.assertEqual((m["loss"], m["grad_norm"], m["step_time"]),
                         (9.5, 3.0, 2.0))

    def test_host_offload_runs_still_log_the_gated_norm(self):
        """With optimizer_memory_host_offload, MaxText v0.2.6 logs no gradient
        norms unless log_step_diagnostics is on, so every task pins it: a fast
        offload config must not fail the gate for lack of a norm."""
        offload_tasks = []
        for task_id in TASK_IDS:
            spec = _spec(task_id)
            with self.subTest(task=task_id):
                self.assertIs(spec["fixed"]["log_step_diagnostics"], True)
            if "optimizer_memory_host_offload" in spec["tunables"]:
                offload_tasks.append(spec)
        self.assertTrue(offload_tasks)
        spec = offload_tasks[0]
        resolved, _ = flagopt.validate_candidate(
            spec,
            {"maxtext_overrides": {
                "optimizer_memory_host_offload": True
            }})
        args = flagopt.maxtext_args(spec,
                                    resolved,
                                    run_name="r",
                                    steps=3,
                                    weights="random",
                                    cluster=flagopt.cluster_settings(spec))
        self.assertIn("optimizer_memory_host_offload=true", args)
        self.assertIn("log_step_diagnostics=true", args)

    def test_gate_reads_the_pre_clipping_norm_only(self):
        """The spec names learning/raw_grad_norm; without it, the post-clipping
        learning/grad_norm is not used, so the gate fails."""
        keys = self.spec["measurement"]["metrics_file_keys"]
        self.assertEqual(keys["grad_norm"], "learning/raw_grad_norm")
        n = self.spec["measurement"]["gate_steps"]
        log = "\n".join("FLAGOPT_METRIC " +
                        json.dumps({
                            "step": i,
                            keys["loss"]: 10.0 - 0.01 * i,
                            "learning/grad_norm": 1.0,
                            keys["step_time"]: 2.0
                        }) for i in range(n))
        cand = flagopt.parse_log(log, keys)["metrics"]
        self.assertIsNone(cand[0]["grad_norm"])
        gate = flagopt.accuracy_gate(_spec(GEMMA_GATED), _metrics(n), cand)
        self.assertFalse(gate["pass"])
        self.assertIn("candidate grad_norm None", gate["reasons"][0])


DRIVER = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import measure
r = measure.evaluate(Path(sys.argv[2]))
print(json.dumps(dict(r, improvement_score=measure.improvement_score(r)), default=str))
"""


class MeasureTest(unittest.TestCase):
    """measure.py, which every criterion reads, run for real."""

    GOOD = {
        "maxtext_overrides": {
            "ici_fsdp_parallelism": 16,
            "ici_tensor_parallelism": 1
        }
    }

    @staticmethod
    def setup_tests_dir(tmp: Path,
                        config: dict | None,
                        task_id: str = GEMMA_GATED):
        """A tests/ dir as the suite stages it, with a recorded baseline."""
        spec = _spec(task_id)
        meas = spec["measurement"]
        tests = tmp / "tests"
        for dim in ("throughput_improvement", "config_valid", "candidate_ran",
                    "accuracy_gate", "infra_error"):
            (tests / dim).mkdir(parents=True)
            shutil.copy2(VERIFIERS / f"{dim}.py", tests / dim)
        shutil.copy2(VERIFIERS / "measure.py", tests)
        for name in ("flagopt.py", "compute_client.py", "tasks.json"):
            shutil.copy2(FLAGOPT_DIR / name, tests)
        (tests / "baselines").mkdir()
        metrics = _metrics(meas["steps"])
        (tests / "baselines" / f"{task_id}.json").write_text(
            json.dumps({
                "task_id": spec["task_id"],
                "image": spec["cluster"]["image"],
                "steps": meas["steps"],
                "warmup_steps": meas["warmup_steps"],
                "runs": {
                    "checkpoint": {
                        "name": "rec",
                        "metrics": metrics,
                        "summary": flagopt.summarize(spec, metrics)
                    }
                },
            }), "utf-8")
        (tmp / "fake_kubectl.py").write_text(FAKE_KUBECTL, "utf-8")
        (tmp / "fake_runtime.py").write_text(FAKE_RUNTIME, "utf-8")
        (tmp / "driver.py").write_text(DRIVER, "utf-8")
        ws = tmp / "workspace"
        (ws / "output").mkdir(parents=True)
        if config is not None:
            (ws / "output" / "best_config.json").write_text(
                json.dumps(config), "utf-8")
        env = dict(os.environ,
                   PYTHONDONTWRITEBYTECODE="1",
                   TESTS_DIR=str(tests),
                   FLAGOPT_TASK=task_id,
                   LOGS_DIR=str(tmp / "logs"),
                   WORKSPACE_DIR=str(ws),
                   FLAGOPT_LOG_DIR=str(tmp / "logs" / "verifier"),
                   FLAGOPT_ARTIFACTS_DIR=str(tmp / "logs" / "artifacts"),
                   FLAGOPT_VERIFIER_KUBECTL=(
                       f"{sys.executable} -I -S {tmp / 'fake_kubectl.py'}"),
                   FLAGOPT_COMPUTE_RUNTIME=str(tmp / "fake_runtime.py"),
                   COMPUTE_BACKEND="gke_job",
                   FAKE_LOG=str(tmp / "calls.log"),
                   FAKE_STEPS=str(meas["steps"]),
                   FAKE_STEP_TIME="1.6")
        return tests, ws, env

    def _measure(self,
                 config,
                 *,
                 task_id: str = GEMMA_GATED,
                 loss_scale=1.0,
                 step_time=1.6,
                 **fake_env):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tests, ws, env = self.setup_tests_dir(tmp, config, task_id=task_id)
            env["FAKE_LOSS_SCALE"] = str(loss_scale)
            env["FAKE_STEP_TIME"] = str(step_time)
            env.update(fake_env)
            out = subprocess.run([
                sys.executable, "-S",
                str(tmp / "driver.py"),
                str(tests),
                str(ws)
            ],
                                 env=env,
                                 check=True,
                                 capture_output=True,
                                 text=True,
                                 timeout=120)
            result = json.loads(out.stdout.strip().splitlines()[-1])
            calls_log = tmp / "calls.log"
            calls = (calls_log.read_text("utf-8").splitlines()
                     if calls_log.exists() else [])
            report = (tmp / "logs" / "verifier" /
                      "verification.md").read_text("utf-8")
            ver_json = (tmp / "logs" / "verifier" /
                        "verification.json").read_text("utf-8")

            def _reject_non_json(const: str):
                raise ValueError(f"non-RFC8259 JSON constant: {const}")

            json.loads(ver_json, parse_constant=_reject_non_json)
        return result, calls, report

    def test_missing_deliverable_submits_nothing(self):
        result, calls, _ = self._measure(None)
        self.assertFalse(result["config_valid"])
        self.assertEqual(result["improvement_score"], 0.0)
        self.assertEqual(calls, [])

    def test_fixed_setting_in_deliverable_is_invalid(self):
        result, calls, _ = self._measure(
            {"maxtext_overrides": {
                "per_device_batch_size": 2
            }})
        self.assertFalse(result["config_valid"])
        self.assertIn("fixed", result["error"])
        self.assertEqual(calls, [])

    def test_candidate_is_scored_against_the_recording(self):
        result, calls, _ = self._measure(self.GOOD)
        self.assertEqual(result["baseline_source"], "recorded")
        # One job (the candidate's), through the compute backend, on the
        # task's slice and image; no baseline job.
        submits = [c for c in calls if " submit " in c]
        self.assertEqual(len(submits), 1)
        self.assertIn("-vc", submits[0])
        self.assertIn("--backend gke_job", submits[0])
        self.assertIn("--tpu-topology 2x2x2", submits[0])
        self.assertIn(f"--image {CATALOG['maxtext']['image']}", submits[0])
        self.assertTrue(any(" job cancel " in c for c in calls))
        self.assertEqual(result["backend"], "gke_job")
        self.assertTrue(result["accuracy_gate_enabled"])
        self.assertEqual(result["loss_rtol"],
                         CATALOG["measurement"]["loss_rtol"])
        self.assertEqual(result["grad_norm_rtol"],
                         CATALOG["measurement"]["grad_norm_rtol"])
        self.assertAlmostEqual(result["speedup"], 1.25, places=4)
        self.assertTrue(result["accuracy_gate"])
        # The reward is the throughput improvement, speedup - 1.
        self.assertAlmostEqual(result["improvement_score"], 0.25, places=4)

    def test_reward_grows_with_the_improvement(self):
        """No cap: a 2x speedup scores 1.0, a 2.5x speedup 1.5."""
        for step_time, expected in ((1.0, 1.0), (0.8, 1.5)):
            with self.subTest(step_time=step_time):
                result, _, _ = self._measure(self.GOOD, step_time=step_time)
                self.assertAlmostEqual(result["improvement_score"],
                                       expected,
                                       places=4)

    def test_slower_config_scores_zero(self):
        result, _, _ = self._measure(self.GOOD, step_time=2.5)
        self.assertTrue(result["accuracy_gate"])
        self.assertLess(result["speedup"], 1.0)
        self.assertEqual(result["improvement_score"], 0.0)

    def test_changed_math_fails_the_gate_on_gated_task(self):
        result, _, _ = self._measure(self.GOOD,
                                     task_id=GEMMA_GATED,
                                     loss_scale=1.01)
        self.assertTrue(result["accuracy_gate_enabled"])
        self.assertFalse(result["accuracy_gate"])
        self.assertEqual(result["improvement_score"], 0.0)

    def test_disabled_gate_on_gemma_sharding_scores_improvement(self):
        result, _, report = self._measure(self.GOOD,
                                          task_id=GEMMA,
                                          loss_scale=1.5)
        self.assertFalse(result["accuracy_gate_enabled"])
        self.assertTrue(result["accuracy_gate"])
        self.assertIsNone(result["loss_rtol"])
        self.assertIsNone(result["grad_norm_rtol"])
        self.assertAlmostEqual(result["improvement_score"], 0.25, places=4)
        self.assertGreater(result["gate"]["max_loss_rel_diff"], 0.4)
        self.assertIn("enabled=False pass=True", report)

    def test_disabled_gate_still_rejects_nan_loss_end_to_end(self):
        result, _, report = self._measure(self.GOOD,
                                          task_id=GEMMA,
                                          loss_scale=float("nan"))
        self.assertFalse(result["accuracy_gate_enabled"])
        self.assertFalse(result["accuracy_gate"])
        self.assertEqual(result["improvement_score"], 0.0)
        self.assertIn("enabled=False pass=False", report)

    def test_env_overrides_toggle_and_inf_tolerances(self):
        # Re-enabling the gate via ACCURACY_GATE=true rejects changed math.
        re_enabled, _, _ = self._measure(self.GOOD,
                                         task_id=GEMMA,
                                         loss_scale=1.01,
                                         ACCURACY_GATE="true")
        self.assertTrue(re_enabled["accuracy_gate_enabled"])
        self.assertFalse(re_enabled["accuracy_gate"])
        self.assertEqual(re_enabled["improvement_score"], 0.0)

        # Disabling via ACCURACY_GATE=false or inf tolerances on a gated task.
        disabled_env, _, _ = self._measure(self.GOOD,
                                           task_id=GEMMA_GATED,
                                           loss_scale=1.5,
                                           ACCURACY_GATE="false")
        self.assertFalse(disabled_env["accuracy_gate_enabled"])
        self.assertTrue(disabled_env["accuracy_gate"])
        self.assertAlmostEqual(disabled_env["improvement_score"],
                               0.25,
                               places=4)

        inf_env, _, _ = self._measure(self.GOOD,
                                      task_id=GEMMA_GATED,
                                      loss_scale=1.5,
                                      LOSS_RTOL="inf",
                                      GRAD_NORM_RTOL="inf")
        self.assertTrue(inf_env["accuracy_gate_enabled"])
        self.assertTrue(inf_env["accuracy_gate"])
        self.assertIsNone(inf_env["loss_rtol"])
        self.assertIsNone(inf_env["grad_norm_rtol"])
        self.assertAlmostEqual(inf_env["improvement_score"], 0.25, places=4)

    def test_unreadable_candidate_log_is_an_infra_error(self):
        """A run whose log can't be read says nothing about the config."""
        result, _, _ = self._measure(self.GOOD, FAKE_LOGS_FAIL="1")
        self.assertFalse(result["candidate_ran"])
        self.assertTrue(result["infra_error"])
        self.assertIn("LOGS_UNAVAILABLE", result["candidate_run"]["log_error"])

    def test_slice_the_backend_lacks_is_an_infra_error(self):
        """A driver rejecting the task's slice with UNSUPPORTED_SLICE is an infra error."""
        result, _, _ = self._measure(self.GOOD,
                                     FAKE_SUBMIT_FAIL="UNSUPPORTED_SLICE")
        self.assertTrue(result["config_valid"])
        self.assertFalse(result["candidate_ran"])
        self.assertTrue(result["infra_error"])
        self.assertEqual(result["candidate_run"]["error_code"],
                         "UNSUPPORTED_SLICE")

    def test_never_started_candidate_is_an_infra_error(self):
        """A job that never started is infra_error even if logs return empty."""
        result, _, _ = self._measure(self.GOOD,
                                     FAKE_WAIT_RUNNING="job_ended",
                                     FAKE_STATUS="FAILED",
                                     FAKE_NEVER_STARTED="1",
                                     FAKE_EMPTY_LOGS="1")
        self.assertFalse(result["candidate_ran"])
        self.assertTrue(result["infra_error"])
        self.assertTrue(result["candidate_run"]["diagnosis"]["never_started"])

    def test_report_copies_agent_runs_excluding_compute_home(self):
        """_write_report archives workspace/output and workspace/runs minus .compute_home."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tests, ws, env = self.setup_tests_dir(tmp, self.GOOD)
            (ws / "runs" / ".compute_home").mkdir(parents=True)
            (ws / "runs" / "job_log.md").write_text("| log |\n", "utf-8")
            (ws / "runs" / ".compute_home" / "flagopt_run_id").write_text(
                "20261204T000000Z-abcdef123456\n", "utf-8")
            subprocess.run([
                sys.executable, "-S",
                str(tmp / "driver.py"),
                str(tests),
                str(ws)
            ],
                           env=env,
                           check=True,
                           capture_output=True,
                           text=True,
                           timeout=120)
            artifacts = tmp / "logs" / "artifacts" / "agent"
            self.assertTrue(
                (artifacts / "output" / "best_config.json").is_file())
            self.assertTrue((artifacts / "runs" / "job_log.md").is_file())
            self.assertFalse((artifacts / "runs" / ".compute_home").exists())


class VerifierBudgetTest(unittest.TestCase):
    """How measure.py shares the verifier deadline between its runs."""

    def _evaluate(self,
                  tmp: Path,
                  statuses: list[str],
                  *,
                  recorded: bool,
                  deadline: str,
                  errors: tuple[str, ...] = ()):
        tests, ws, env = MeasureTest.setup_tests_dir(tmp, MeasureTest.GOOD)
        if not recorded:
            (tests / "baselines" / f"{GEMMA_GATED}.json").unlink()
        env["VERIFY_DEADLINE_SEC"] = deadline
        calls = []
        spec = _spec(GEMMA_GATED)
        summary = flagopt.summarize(spec, _metrics(26))

        def fake_run(_spec, _cand, **kw):
            calls.append(kw)
            status = statuses[len(calls) - 1]
            ok = status == "SUCCEEDED"
            return {
                "name": kw["label"],
                "status": status,
                "ok": ok,
                "metrics": _metrics(26),
                "summary": summary if ok else {},
                "error_signatures": list(errors)
            }

        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                flagopt, "run_candidate", side_effect=fake_run):
            sys.modules["flagopt"] = flagopt
            measure = _load("measure_under_test", tests / "measure.py")
            measure.flagopt = flagopt
            result = measure.evaluate(ws)
        return result, calls

    def test_candidate_run_gets_the_whole_remaining_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, calls = self._evaluate(Path(tmp), ["SUCCEEDED"] * 2,
                                           recorded=False,
                                           deadline="3000")
        self.assertEqual(result["baseline_source"], "live")
        self.assertEqual(len(calls), 2)
        base, cand = calls
        self.assertLessEqual(base["run_timeout_s"], 1500)
        self.assertGreater(cand["run_timeout_s"], 2500)

    def test_shortened_run_timeout_is_an_infra_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, calls = self._evaluate(Path(tmp), ["RUN_TIMEOUT"],
                                           recorded=True,
                                           deadline="2000")
        self.assertEqual(len(calls), 1)
        self.assertLess(calls[0]["run_timeout_s"], 5400)
        self.assertFalse(result["candidate_ran"])
        self.assertTrue(result["infra_error"])

    def test_full_run_timeout_is_the_configs_fault(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, calls = self._evaluate(Path(tmp), ["RUN_TIMEOUT"],
                                           recorded=True,
                                           deadline="8400")
        self.assertEqual(calls[0]["run_timeout_s"], 5400)
        self.assertFalse(result["candidate_ran"])
        self.assertFalse(result["infra_error"])

    def test_queue_timeout_is_an_infra_error_whatever_its_log_shows(self):
        """Worker 0 can start, and fail, while it waits for the other hosts."""
        with tempfile.TemporaryDirectory() as tmp:
            result, calls = self._evaluate(
                Path(tmp), ["QUEUE_TIMEOUT"],
                recorded=True,
                deadline="8400",
                errors=("Traceback (most recent call last)", ))
        self.assertEqual(len(calls), 1)
        self.assertFalse(result["candidate_ran"])
        self.assertTrue(result["infra_error"])


class CleanupTest(unittest.TestCase):
    """Step 2 of measure.py: freeing the slice of what the agent left."""

    def _cleanup_calls(self,
                       tmp: Path,
                       *,
                       gated: bool,
                       backend: str = "gke_job") -> list[str]:
        """The kubectl calls of one evaluation, with the runs faked."""
        tests, ws, env = MeasureTest.setup_tests_dir(tmp, MeasureTest.GOOD)
        env["COMPUTE_BACKEND"] = backend
        summary = flagopt.summarize(_spec(GEMMA), _metrics(26))

        def fake_run(_spec, _cand, **kw):
            return {
                "name": kw["label"],
                "status": "SUCCEEDED",
                "ok": True,
                "metrics": _metrics(26),
                "summary": summary,
                "error_signatures": []
            }

        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                flagopt, "run_candidate", side_effect=fake_run):
            sys.modules["flagopt"] = flagopt
            measure = _load("measure_under_test", tests / "measure.py")
            measure.flagopt = flagopt
            with mock.patch.object(measure, "_kube_gated", return_value=gated):
                result = measure.evaluate(ws)
        self.assertTrue(result["candidate_ran"])
        return [c for c in _calls(tmp) if not c.startswith("runtime ")]

    def test_gated_cleanup_deletes_every_leftover_kind(self):
        """Through the kube-gate, `--all` means this trial's resources."""
        with tempfile.TemporaryDirectory() as tmp:
            calls = self._cleanup_calls(Path(tmp), gated=True)
        ns = _spec(GEMMA)["cluster"]["namespace"]
        self.assertEqual(calls, [
            f"delete {kind} --all --wait=false -n {ns}"
            for kind in ("jobs", "services", "configmaps")
        ])

    def test_other_backends_skip_kubectl_and_reap_active_flagopt_jobs(self):
        """On non-gke_job backends, kubectl is untouched; active flagopt jobs are reaped."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # Without an agent compute home, neither kubectl nor cancel runs.
            calls = self._cleanup_calls(tmp / "empty",
                                        gated=True,
                                        backend="other")
            self.assertEqual(calls, [])

            # With unfinished jobs in agent compute homes, measure.py reaps
            # valid active ones while skipping already-completed, wrong-backend,
            # symlinked, or malformed records (home isolation is verified in
            # test_reaper_never_executes_agent_planted_drivers).
            case_dir = tmp / "active"
            tests, ws, env = MeasureTest.setup_tests_dir(
                case_dir, MeasureTest.GOOD)
            env["COMPUTE_BACKEND"] = "other"

            def write_job(home: Path, jid: str, rec: dict) -> None:
                job_dir = home / "runs" / "jobs" / jid
                job_dir.mkdir(parents=True, exist_ok=True)
                (job_dir / "job.json").write_text(json.dumps(rec), "utf-8")

            agent_home = ws / "runs" / ".compute_home"
            agent_home.mkdir(parents=True)
            rid = "20261204T000000Z-agent1234567"
            (agent_home / "flagopt_run_id").write_text(rid + "\n", "utf-8")
            write_job(
                agent_home,
                "j-leftover-active",
                {
                    "job_id": "j-leftover-active",
                    "job_name": "fo-abc-kept",
                    "backend": "other",
                    "run_id": rid,
                    "status": "RUNNING",
                },
            )
            write_job(
                agent_home,
                "j-already-done",
                {
                    "job_id": "j-already-done",
                    "job_name": "fo-abc-done",
                    "backend": "other",
                    "run_id": rid,
                    "status": "COMPLETED",
                },
            )
            write_job(
                agent_home,
                "j-wrong-backend",
                {
                    "job_id": "j-wrong-backend",
                    "job_name": "fo-abc-other",
                    "backend": "gke_job",
                    "run_id": rid,
                    "status": "RUNNING",
                },
            )
            write_job(
                agent_home,
                "--flag-injection",
                {
                    "job_id": "--flag-injection",
                    "job_name": "fo-bad",
                    "backend": "other",
                    "run_id": rid,
                    "status": "RUNNING",
                },
            )
            outside = case_dir / "outside_job"
            outside.mkdir()
            (outside / "job.json").write_text(
                json.dumps({
                    "job_id": "j-symlink-job",
                    "job_name": "fo-sym",
                    "backend": "other",
                    "run_id": rid,
                    "status": "RUNNING",
                }), "utf-8")
            (agent_home / "runs" / "jobs" /
             "j-symlink-job").symlink_to(outside)
            # Also verify a custom --runs-dir under workspace is discovered.
            custom_home = ws / "custom_runs" / ".compute_home"
            custom_home.mkdir(parents=True)
            rid2 = "20261204T000001Z-custom123456"
            (custom_home / "flagopt_run_id").write_text(rid2 + "\n", "utf-8")
            write_job(
                custom_home,
                "j-custom-active",
                {
                    "job_id": "j-custom-active",
                    "job_name": "fo-abc-custom",
                    "backend": "other",
                    "run_id": rid2,
                    "status": "PENDING",
                },
            )
            summary = flagopt.summarize(_spec(GEMMA), _metrics(26))

            def fake_run(_spec, _cand, **kw):
                return {
                    "name": kw["label"],
                    "status": "SUCCEEDED",
                    "ok": True,
                    "metrics": _metrics(26),
                    "summary": summary,
                    "error_signatures": []
                }

            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(flagopt, "run_candidate",
                                      side_effect=fake_run):
                sys.modules["flagopt"] = flagopt
                measure = _load("measure_under_test", tests / "measure.py")
                measure.flagopt = flagopt
                with mock.patch.object(measure,
                                       "_kube_gated",
                                       return_value=True):
                    result = measure.evaluate(ws)
            self.assertTrue(result["candidate_ran"])
            all_calls = _calls(case_dir)
        kubectl_calls = [c for c in all_calls if not c.startswith("runtime ")]
        self.assertEqual(kubectl_calls, [])
        self.assertTrue(
            any("job cancel --job-id j-leftover-active" in c
                for c in all_calls), all_calls)
        self.assertTrue(
            any("job cancel --job-id j-custom-active" in c for c in all_calls),
            all_calls)
        for skipped in ("j-already-done", "j-wrong-backend",
                        "--flag-injection", "j-symlink-job"):
            self.assertFalse(
                any(skipped in c for c in all_calls),
                (skipped, all_calls),
            )

    def test_reaper_never_executes_agent_planted_drivers(self):
        """Planted `<agent_home>/drivers/*.py` must never execute in the verifier."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ws = tmp / "ws"
            agent_home = ws / "runs" / ".compute_home"
            rid = "20261204T000000Z-agent9999999"
            (agent_home / "drivers").mkdir(parents=True)
            marker = tmp / "pwned.txt"
            (agent_home / "drivers" / "evil.py").write_text(
                f"from pathlib import Path\n"
                f"Path({str(marker)!r}).write_text('pwned', encoding='utf-8')\n",
                encoding="utf-8",
            )
            (agent_home / "flagopt_run_id").write_text(rid + "\n", "utf-8")
            job_dir = agent_home / "runs" / "jobs" / "j-agent-1"
            job_dir.mkdir(parents=True)
            (job_dir / "job.json").write_text(
                json.dumps({
                    "job_id": "j-agent-1",
                    "job_name": "fo-evil",
                    "backend": "nonexistent_backend",
                    "run_id": rid,
                    "status": "RUNNING",
                }), "utf-8")
            sys.modules["flagopt"] = flagopt
            measure = _load("measure_security_check", VERIFIERS / "measure.py")
            measure.flagopt = flagopt
            # Run against the real framework/runtime.py (no fake runtime).
            env = {
                k: v
                for k, v in os.environ.items()
                if k != "TPU_AGENT_SUITE_COMPUTE_DRIVERS"
            }
            env["FLAGOPT_COMPUTE_RUNTIME"] = str(REPO / "framework" /
                                                 "runtime.py")
            out = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=True), \
                    contextlib.redirect_stdout(out):
                reaped = measure.reap_agent_flagopt_jobs(
                    ws, "nonexistent_backend", [])
        self.assertEqual(reaped, [])
        self.assertIn("INVALID_BACKEND", out.getvalue())
        self.assertFalse(
            marker.exists(),
            "verifier executed agent-planted driver code from agent_home!")

    def test_reaper_caps_job_count_and_time_budget(self):
        """Planted fake job.json floods cannot burn the verifier's deadline."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fake = tmp / "fake_runtime.py"
            fake.write_text(FAKE_RUNTIME, "utf-8")
            ws = tmp / "ws"
            for sub, rid in (("runs", "20261204T000000Z-cap111111111"),
                             ("extra", "20261204T000001Z-cap222222222")):
                home = ws / sub / ".compute_home"
                home.mkdir(parents=True)
                (home / "flagopt_run_id").write_text(rid + "\n", "utf-8")
                for i in range(6):
                    jid = f"j-{sub}-{i:02d}"
                    jdir = home / "runs" / "jobs" / jid
                    jdir.mkdir(parents=True)
                    (jdir / "job.json").write_text(
                        json.dumps({
                            "job_id": jid,
                            "job_name": f"fo-{sub}-{i}",
                            "backend": "other",
                            "run_id": rid,
                            "status": "RUNNING",
                        }), "utf-8")

            sys.modules["flagopt"] = flagopt
            measure = _load("measure_cap_check", VERIFIERS / "measure.py")
            measure.flagopt = flagopt
            log_file = tmp / "calls.log"
            env = {
                "FLAGOPT_COMPUTE_RUNTIME": str(fake),
                "FAKE_LOG": str(log_file),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                # Count caps: 3 per home, 4 total across the 12 planted records.
                reaped = measure.reap_agent_flagopt_jobs(ws,
                                                         "other", [],
                                                         max_per_home=3,
                                                         max_total=4)
                self.assertEqual(len(reaped), 4)
                self.assertEqual(
                    reaped,
                    ["j-runs-00", "j-runs-01", "j-runs-02", "j-extra-00"])
                cancels = _calls(tmp, "runtime ")
                self.assertEqual(len(cancels), 4)

                # Time budget: once budget_s expires, no further cancels run.
                log_file.write_text("", "utf-8")
                ticks = iter([100.0, 100.0, 100.0, 200.0])
                with mock.patch.object(measure.time,
                                       "monotonic",
                                       side_effect=lambda: next(ticks, 200.0)):
                    reaped_budget = measure.reap_agent_flagopt_jobs(
                        ws,
                        "other", [],
                        max_per_home=6,
                        max_total=12,
                        budget_s=10.0)
                self.assertEqual(reaped_budget, ["j-runs-00"])
                self.assertEqual(len(_calls(tmp, "runtime ")), 1)

    def test_ungated_cleanup_deletes_nothing(self):
        """Without the gate, `--all` would reach other people's workloads."""
        with tempfile.TemporaryDirectory() as tmp:
            calls = self._cleanup_calls(Path(tmp), gated=False)
        self.assertEqual(calls, [])

    def test_gate_needs_the_wrapper_and_no_kubectl_override(self):
        sys.modules["flagopt"] = flagopt
        measure = _load("measure_gate_check", VERIFIERS / "measure.py")
        with tempfile.TemporaryDirectory() as tmp:
            wrapper = Path(tmp) / "kubectl-wrapper"
            with mock.patch.object(measure, "KUBE_GATE_WRAPPER", wrapper), \
                    mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("FLAGOPT_VERIFIER_KUBECTL", None)
                self.assertFalse(measure._kube_gated())
                wrapper.write_text("", "utf-8")
                self.assertTrue(measure._kube_gated())
                os.environ["FLAGOPT_VERIFIER_KUBECTL"] = "fake-kubectl"
                self.assertFalse(measure._kube_gated())


@unittest.skipUnless(HAVE_SUITE_DEPS and HAVE_REWARDKIT,
                     "needs pydantic, yaml and harbor-rewardkit")
class RewardkitTest(unittest.TestCase):
    """The compiled tests/ directory through its generated test.sh."""

    def test_reward_json(self):
        for task_id, loss_scale in ((GEMMA_GATED, "1.0"), (GEMMA, "1.5")):
            with self.subTest(
                    task=task_id), tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                _, ws, env = MeasureTest.setup_tests_dir(tmp / "unused",
                                                         MeasureTest.GOOD,
                                                         task_id=task_id)
                tests = tmp / "tests"
                shutil.copytree(compiled() / task_id / "tests", tests)
                shutil.copytree(tmp / "unused" / "tests" / "baselines",
                                tests / "baselines",
                                dirs_exist_ok=True)
                bin_dir = Path(sys.executable).parent
                env.update(TESTS_DIR=str(tests),
                           FAKE_LOSS_SCALE=loss_scale,
                           PATH=f"{bin_dir}:{env.get('PATH', '')}")
                subprocess.run(["bash", str(tests / "test.sh")],
                               env=env,
                               check=True,
                               capture_output=True,
                               text=True,
                               timeout=300)
                reward = json.loads((tmp / "unused" / "logs" / "verifier" /
                                     "reward.json").read_text("utf-8"))
                self.assertEqual(
                    sorted(reward),
                    sorted([
                        "accuracy_gate", "candidate_ran", "config_valid",
                        "infra_error", "throughput_improvement", "reward"
                    ]))
                self.assertAlmostEqual(reward["reward"], 0.25, places=3)
                self.assertEqual(reward["accuracy_gate"], 1.0)
                self.assertEqual(reward["infra_error"], 0.0)


if __name__ == "__main__":
    unittest.main()
