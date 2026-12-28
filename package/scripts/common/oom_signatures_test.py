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
"""Unit tests for oom_signatures.py, on lines real servers and sweeps wrote."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

try:
    from . import oom_signatures  # noqa: E402
except ImportError:
    _spec = importlib.util.spec_from_file_location("oom_signatures",
                                                   _HERE / "oom_signatures.py")
    oom_signatures = importlib.util.module_from_spec(_spec)
    sys.modules["oom_signatures"] = oom_signatures
    _spec.loader.exec_module(oom_signatures)

RUNTIME_OOM = (
    "E0000 00:00:1796585104.291129   14871 materialize.cc:583] "
    "[MaterializationWorker] ExecutionTask failed: RESOURCE_EXHAUSTED: failed "
    "to enqueue execution for task_name=anonymous: failed to run executable "
    "-- the XLA compiler failed with: e0100: RuntimeBufferAllocationFailure:")
ALLOC_LINE = ("Error allocating device buffer: Attempting to allocate 85.00M. "
              "That was not possible. There are 69.92M free.; (0x0x0_HBM1)")
KUEUE_PREEMPTED = (
    "Kueue preempted the Job to make room for another workload and requeued "
    "it; it runs again when quota frees up. Kueue says: Preempted to "
    "accommodate a workload (UID: 1a2b) due to reclamation within the cohort")
START_TIMEOUT = "did not reach log:Application startup complete: timed_out"
MTP = ("torch._dynamo.exc.ShapeSpecializationError: Could not guard on data-"
       "dependent expression Eq(u0, 4) (unhinted: Eq(u0, 4)).")
VMEM = ("RESOURCE_EXHAUSTED: E1001: CompileTimeScopedVmemOom: Ran out of "
        "memory in memory space vmem while allocating on stack for "
        "absorb_q_head: 68.00M of 64.00M")

DET = oom_signatures.DETERMINISTIC_STARTUP
INFRA = oom_signatures.TRANSIENT_INFRA
UNK = oom_signatures.UNKNOWN


class TestClassify(unittest.TestCase):

    def test_is_hbm_oom(self):
        cases = [
            (RUNTIME_OOM, True),
            (ALLOC_LINE, True),
            ("Error allocating device buffer: Attempting to allocate 42.50M. "
             "That was not possible. There are 3.46M free.; (0x0x0_HBM0)",
             True),
            ("Ran out of memory in memory space hbm", True),
            ("RESOURCE_EXHAUSTED: E1002: CompileTimeHbmOom: exceeded HBM",
             True),
            ("RESOURCE_EXHAUSTED: Attempting to allocate 3.50G. "
             "That was not possible. There are 1.20G free.", True),
            (VMEM, False),
            ("Error allocating device buffer: Attempting to allocate 85.00M. "
             "(0x0x0_VMEM)", False),
            ("RESOURCE_EXHAUSTED: Quota exceeded for TPU cores. "
             "Please request a quota allocation increase.", False),
        ]
        for line, want in cases:
            with self.subTest(line=line[:45], want=want):
                self.assertEqual(oom_signatures.is_hbm_oom(line), want)
        # RuntimeBufferAllocationFailure catches torch_tpu's form even when
        # `Allocation` is >120 chars past `RESOURCE_EXHAUSTED`.
        self.assertGreater(
            RUNTIME_OOM.index("Allocation") - RUNTIME_OOM.index("RESOURCE"),
            120)

    def test_classify_cases(self):
        # (text, expected kind, expected signature or None, expected arm_class)
        cases = [
            (f"INFO startup\n{RUNTIME_OOM}", DET, "hbm_oom", "deterministic"),
            (f"INFO startup\n{ALLOC_LINE}", DET, "hbm_oom", "deterministic"),
            (VMEM, oom_signatures.VMEM_OOM, "vmem_oom", "deterministic"),
            (MTP, DET, "shape_specialization", "deterministic"),
            ("vllm serve: error: unrecognized arguments: --max-num-seq 8", DET,
             "invalid_flag", "deterministic"),
            ("api_server.py: error: argument --max-num-seqs: invalid int "
             "value: 'x'", DET, "invalid_flag", "deterministic"),
            ("serve_vllm: patch does not apply: 02-gate.py", DET, "patch",
             "deterministic"),
            ("pydantic.ValidationError: 2 validation errors for EngineArgs",
             DET, "config_validation", "deterministic"),
            ("RuntimeUnexpectedCoreHalt: TPU core 0 halted", DET, "core_halt",
             "deterministic"),
            ("Out of memory: Killed process 4219 (python3)", DET, "host_oom",
             "deterministic"),
            ("stopped answering during isl8192_osl1024", INFRA, None,
             "transient"),
            (f"{START_TIMEOUT}\n{KUEUE_PREEMPTED}", INFRA, "preempted",
             "transient"),
            (f"{START_TIMEOUT}\nJob is suspended: the cluster admits work "
             "through a queue and has not admitted this one.", INFRA, None,
             "transient"),
            ("http://gemma-s1-3:8000/health did not answer within 60s", INFRA,
             None, "transient"),
            ("server lost: stopped answering http://x:8000/health", INFRA,
             None, "transient"),
            ("EvictedDueToNodeFailures: pod removed from unhealthy node",
             INFRA, None, "transient"),
            ("The node was lost while running pod gemma-s1", INFRA, None,
             "transient"),
            ("FATAL: START_SESSION failed: slice not ready", INFRA, None,
             "transient"),
            ("Temporary failure in name resolution while reaching hub", INFRA,
             None, "transient"),
            ("WEIGHTS FAILED: [Errno 13] no permission to read gs://b/m", DET,
             "weights_denied", "deterministic"),
            ("serve_vllm: start stalled: nothing printed for 900s before the "
             "server served", INFRA, "start_stalled", "transient"),
            ("did not reach log:WEIGHTS READY: timed_out after the cluster "
             "restarted the job 2x", INFRA, "cluster_restarted", "transient"),
            (f"SLICE_FAILURE_WORKER_UNAVAILABLE: worker 1\n{RUNTIME_OOM}", DET,
             "hbm_oom", "deterministic"),
            # A multi-host server whose other host went away mid-compile.
            ("F1225 libtpu abort: SLICE_FAILURE_WORKER_UNAVAILABLE: worker 1"
             " is unavailable", INFRA, "peer_lost", "transient"),
            ("RuntimeError: [../third_party/gloo/gloo/transport/tcp/pair.cc:"
             "534] Connection closed by peer [10.0.0.2]:29500", INFRA,
             "peer_lost", "transient"),
            # Lost mid-run: the log's peer loss names it, not the probe's line.
            ("stopped answering during isl8192_osl1024\nRuntimeError: "
             "Connection closed by peer [10.0.0.2]:29500", INFRA, "peer_lost",
             "transient"),
            # This host's own crash still wins over the peer it then lost.
            (f"Connection closed by peer [10.0.0.2]:29500\n{RUNTIME_OOM}", DET,
             "hbm_oom", "deterministic"),
            (f"SLICE_FAILURE_WORKER_UNAVAILABLE\n{MTP}", DET,
             "shape_specialization", "deterministic"),
            # Precedence: deterministic crash outranks subsequent infra loss.
            (f"stopped answering during isl8192_osl1024\n{RUNTIME_OOM}\n"
             f"{KUEUE_PREEMPTED}", DET, "hbm_oom", "deterministic"),
            (f"{MTP}\n{KUEUE_PREEMPTED}", DET, "shape_specialization",
             "deterministic"),
            # Unknown / non-OOM quota lines.
            ("RESOURCE_EXHAUSTED: Quota exceeded for TPU cores. "
             "Please request a quota allocation increase.", UNK, None,
             "unknown"),
            (START_TIMEOUT, UNK, None, "unknown"),
            ("", UNK, None, "unknown"),
        ]
        for text, want_kind, want_sig, want_cls in cases:
            with self.subTest(text=text.splitlines()[-1][:45] if text else ""):
                got = oom_signatures.classify(text)
                self.assertEqual((got.kind, got.arm_class),
                                 (want_kind, want_cls))
                if want_sig is not None:
                    self.assertEqual(got.signature, want_sig)
        self.assertEqual(
            oom_signatures.classify(f"INFO startup\n{RUNTIME_OOM}").evidence,
            RUNTIME_OOM)
        got_dict = oom_signatures.classify(KUEUE_PREEMPTED).to_dict()
        self.assertEqual(
            (got_dict["failure_kind"], got_dict["failure_class"],
             got_dict["signature"]),
            ("transient_infra", "transient", "preempted"),
        )
        self.assertEqual(oom_signatures.arm_class("nonsense"), "unknown")

    def test_lessons_imports_shared_oom_patterns_directly(self):
        close_gaps_dir = _HERE.parent / "close-gaps"
        sys.path.insert(0, str(close_gaps_dir))
        try:
            from arm_verdict import \
                lessons  # pylint: disable=import-outside-toplevel
        finally:
            sys.path.remove(str(close_gaps_dir))
        by_name = {p.name: p for p in lessons.PATTERNS}
        self.assertEqual(
            pathlib.Path(lessons._OOM_SIGNATURES.__file__).resolve(),
            pathlib.Path(oom_signatures.__file__).resolve(),
        )
        self.assertIs(by_name["hbm_oom"].regexes,
                      lessons._OOM_SIGNATURES.HBM_OOM_PATTERNS)
        self.assertIs(by_name["vmem_oom"].regexes,
                      lessons._OOM_SIGNATURES.VMEM_OOM_PATTERNS)


if __name__ == "__main__":
    unittest.main()
