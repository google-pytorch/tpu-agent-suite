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
"""lessons.diagnose_log on real torch_tpu OOM lines, and its agreement with
common/oom_signatures.py, which serving_sweep.py classifies failures by."""

import os
import sys
import unittest

_PARENT_DIR = os.path.dirname(os.path.abspath(__file__))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

# pylint: disable=g-import-not-at-top,wrong-import-position
from arm_verdict import lessons  # noqa: E402

oom_signatures = lessons._OOM_SIGNATURES  # pylint: disable=protected-access

# An online-FP8 Qwen3.5 server's warmup: the sweep's `job wait` line, and the
# line after it in the server's log.
SWEEP_LINE = (
    "E0000 00:00:1796585104.291129   14871 materialize.cc:583] "
    "[MaterializationWorker] ExecutionTask failed: RESOURCE_EXHAUSTED: failed "
    "to enqueue execution for task_name=anonymous: failed to run executable "
    "-- the XLA compiler failed with: e0100: RuntimeBufferAllocationFailure:")
ALLOC_LINE = ("Error allocating device buffer: Attempting to allocate 85.00M. "
              "That was not possible. There are 69.92M free.; (0x0x0_HBM1)")
# Lines either module must call HBM OOM, VMEM OOM or neither.
CORPUS = [
    (SWEEP_LINE, "hbm_oom"),
    (ALLOC_LINE, "hbm_oom"),
    (
        "Error allocating device buffer: Attempting to allocate 42.50M. That "
        "was not possible. There are 3.46M free.; (0x0x0_HBM0)",
        "hbm_oom",
    ),
    (
        "RESOURCE_EXHAUSTED: Error allocating device buffer: out of memory",
        "hbm_oom",
    ),
    ("RESOURCE_EXHAUSTED: failed allocating 1.50G", "hbm_oom"),
    (
        "RESOURCE_EXHAUSTED: Out of memory allocating 12884901888 bytes in hbm",
        "hbm_oom",
    ),
    (
        "RESOURCE_EXHAUSTED: E1002: CompileTimeHbmOom: exceeded HBM capacity",
        "hbm_oom",
    ),
    (
        "RESOURCE_EXHAUSTED: Ran out of memory in memory space vmem (68 MiB > "
        "64 MiB)",
        "vmem_oom",
    ),
    (
        "RESOURCE_EXHAUSTED: E1001: CompileTimeScopedVmemOom: absorb_q_head",
        "vmem_oom",
    ),
    ("RESOURCE_EXHAUSTED: Quota exceeded for metric requests", None),
    (
        "RESOURCE_EXHAUSTED: Quota exceeded for TPU cores. "
        "Please request a quota allocation increase.",
        None,
    ),
    (
        "Error allocating device buffer: Attempting to allocate 85.00M. "
        "(0x0x0_VMEM)",
        None,
    ),
    ("Kueue preempted the Job to make room for another workload", None),
]


class TorchTpuOomTest(unittest.TestCase):

    def test_torch_tpu_runtime_hbm_oom_is_hbm_oom(self):
        for text in (SWEEP_LINE, ALLOC_LINE, f"{SWEEP_LINE}\n{ALLOC_LINE}"):
            with self.subTest(text=text[:60]):
                diag = lessons.diagnose_log(text)
                self.assertEqual(diag.pattern, "hbm_oom")
                self.assertIn("0.80", diag.retry)

    def test_lessons_and_sweep_signatures_agree(self):
        for text, want in CORPUS:
            with self.subTest(text=text[:60]):
                pattern = lessons.diagnose_log(text).pattern
                got = pattern if pattern in ("hbm_oom", "vmem_oom") else None
                self.assertEqual(got, want)
                self.assertEqual(oom_signatures.is_hbm_oom(text),
                                 want == "hbm_oom")
                self.assertEqual(oom_signatures.is_vmem_oom(text),
                                 want == "vmem_oom")


if __name__ == "__main__":
    unittest.main()
