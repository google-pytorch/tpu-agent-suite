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
"""Which kind of failure stopped a server, and whether a retry can help.

serving_sweep.py classifies a failed or lost server from the `job wait` line
and the server's log:

-   `transient_infra`: preemption, eviction, a lost pod or node, admission
    that never came, the network, a start that stalled or outlived the
    cluster's restarts of its job. Replace the server on its slot (when
    `--server-restarts > 0`), keeping the cells already measured.
-   `vmem_oom`: a kernel's window does not fit VMEM. HBM headroom does not
    change that.
-   `deterministic_startup`: it fails the same way every time -- HBM
    `RESOURCE_EXHAUSTED`, `ShapeSpecializationError`, a flag the server
    rejects, a patch that does not apply. Never rerun unchanged.
-   `unknown`: none of these.

`arm_class` folds the kinds into what a sweep reports to its caller:
`transient`, `deterministic` or `unknown`.

Standard library only. `close-gaps/arm_verdict/lessons.py` imports
`HBM_OOM_PATTERNS` and `VMEM_OOM_PATTERNS` directly from this module.
"""

from __future__ import annotations

import dataclasses
import re

TRANSIENT_INFRA = "transient_infra"
VMEM_OOM = "vmem_oom"
DETERMINISTIC_STARTUP = "deterministic_startup"
UNKNOWN = "unknown"
KINDS = (TRANSIENT_INFRA, VMEM_OOM, DETERMINISTIC_STARTUP, UNKNOWN)

# What a sweep reports for each kind: whether rerunning the arm unchanged
# could go differently.
TRANSIENT = "transient"
DETERMINISTIC = "deterministic"
_ARM_CLASS = {
    TRANSIENT_INFRA: TRANSIENT,
    VMEM_OOM: DETERMINISTIC,
    DETERMINISTIC_STARTUP: DETERMINISTIC,
    UNKNOWN: UNKNOWN,
}

# The bare status is also quota, rate-limit or storage exhaustion; only a
# memory or device-buffer allocation failure is HBM. Requiring memory/device
# context after `allocat` prevents false matches on quota errors like
# `Please request a quota allocation increase`, while `RuntimeBufferAllocationFailure`
# catches torch_tpu's runtime form regardless of offset past `RESOURCE_EXHAUSTED`.
HBM_OOM_PATTERNS = (
    r"(?i)RESOURCE_EXHAUSTED.{0,120}(?:out of memory|\bhbm\b|hbm\d"
    r"|allocat(?:e|ing|ion)\s+(?:device|buffer|memory|[\d.]+))",
    r"Ran out of memory in memory space hbm",
    r"(?i)out of memory.{0,40}\bhbm\b",
    r"RuntimeBufferAllocationFailure",
    r"Error allocating device buffer: Attempting to allocate [\d.]+[KMG][^\n]*HBM",
    r"CompileTimeHbmOom",
)
VMEM_OOM_PATTERNS = (
    r"Ran out of memory in memory space vmem",
    r"Exceeded vmem capacity",
    r"(?i)out of memory.{0,50}\bvmem\b",
    r"(?i)\bvmem\b.{0,50}(?:exceed|out of memory|64\s*MiB|63\.94M)",
    r"VmemOom",
)


def _any_of(patterns: tuple[str, ...]) -> re.Pattern[str]:
    """One regex matching any of `patterns`, each compiled as lessons.py
    compiles it alone: a leading `(?i)` scoped to its own alternative."""
    return re.compile("|".join(
        f"(?i:{p[4:]})" if p.startswith("(?i)") else f"(?:{p})"
        for p in patterns))


HBM_OOM = _any_of(HBM_OOM_PATTERNS)
VMEM_OOM_RE = _any_of(VMEM_OOM_PATTERNS)

# (signature, pattern) pairs, first match wins within each list.
_DETERMINISTIC = (
    ("shape_specialization", r"ShapeSpecializationError"),
    ("invalid_flag",
     r"\berror: (?:unrecognized arguments|argument --?[\w-]+|the following "
     r"arguments are required|invalid choice)"),
    ("config_validation", r"ValidationError: \d+ validation errors? for"),
    ("patch", r"serve_vllm: patch (?:does not apply|failed)"),
    # The jobs' identity may not read the checkpoint: every server fails alike.
    ("weights_denied", r"WEIGHTS FAILED: \[Errno 13\] no permission to read"),
    ("core_halt", r"Core halted unexpectedly|RuntimeUnexpectedCoreHalt"),
    ("host_oom", r"OOMKilled|Out of memory: Killed process"),
)
_TRANSIENT = (
    ("preempted",
     r"Kueue preempted|reclamation within the cohort|\bPreempted\b"
     r"|node preemption detected"),
    ("evicted", r"EvictedDueToNodeFailures|TerminationByKubelet|NodeNotReady"
     r"|TaintManagerEviction|assigned node failures"
     r"|no replacement for unhealthy node|\bEvicted\b|DeletionByPodGC"),
    ("node_lost", r"The node was lost|node was lost|ContainerStatusUnknown"),
    ("not_admitted",
     r"Job is suspended: the cluster admits work through a queue"
     r"|not admitted within|admission wait over"),
    # serve_vllm.sh: the engine printed nothing for minutes before serving
    # (weights through a dying mount); another machine starts.
    ("start_stalled", r"serve_vllm: start stalled"),
    # The start window ran out on an attempt the cluster had started again
    # (serving_sweep says so).
    ("cluster_restarted", r"after the cluster restarted the job"),
    # Another host of the slice went away and this one lost it: the slice
    # (libtpu) or the collective's peer (gloo, c10d), not this host's fault.
    ("peer_lost", r"SLICE_FAILURE_WORKER_UNAVAILABLE|Connection closed by peer"
     ),
    ("server_lost",
     r"stopped answering|server lost|server_gone|its server stopped running"
     r"|did not answer within \d+s"),
    ("tpu_session", r"START_SESSION failed|MaybeInitializeSliceBuilder failed"
     r"|FATAL_TPU_SESSION|Cannot write the request to vBAR"),
    ("network",
     r"Temporary failure in name resolution|Name or service not known"
     r"|[Nn]etwork is unreachable|TLS handshake timeout|i/o timeout"
     r"|connection reset by peer"),
)
_DETERMINISTIC_RE = tuple((n, re.compile(p)) for n, p in _DETERMINISTIC)
_TRANSIENT_RE = tuple((n, re.compile(p)) for n, p in _TRANSIENT)
_EVIDENCE_CHARS = 300


@dataclasses.dataclass(frozen=True)
class Failure:
    """One classified failure: its kind, which signature matched, and where."""

    kind: str
    signature: str
    evidence: str

    @property
    def arm_class(self) -> str:
        return arm_class(self.kind)

    def to_dict(self) -> dict[str, str]:
        return {
            "failure_kind": self.kind,
            "failure_class": self.arm_class,
            "signature": self.signature,
            "evidence": self.evidence,
        }


def arm_class(kind: str) -> str:
    """`transient`, `deterministic` or `unknown`, for a kind of KINDS."""
    return _ARM_CLASS.get(kind, UNKNOWN)


def is_hbm_oom(text: str) -> bool:
    """An HBM allocation failure, and not a VMEM one (which also says
    RESOURCE_EXHAUSTED)."""
    return bool(HBM_OOM.search(text
                               or "")) and not VMEM_OOM_RE.search(text or "")


def is_vmem_oom(text: str) -> bool:
    return bool(VMEM_OOM_RE.search(text or ""))


def _evidence(text: str, pattern: re.Pattern[str]) -> str:
    for line in text.splitlines():
        if pattern.search(line):
            return line.strip()[:_EVIDENCE_CHARS]
    match = pattern.search(text)
    return match.group(0).strip()[:_EVIDENCE_CHARS] if match else ""


def classify(text: str) -> Failure:
    """The kind of failure `text` shows.

    Args:
        text: everything known about the failure, joined: the `job wait`
            line, what `job wait` said while it waited (a Kueue preemption
            message, say), the server's log.

    A memory signature outranks the rest, then a deterministic one, then a
    transient one: a crash that repeats is not retried because the node it
    ran on was later reclaimed.
    """
    text = text or ""
    if VMEM_OOM_RE.search(text):
        return Failure(VMEM_OOM, "vmem_oom", _evidence(text, VMEM_OOM_RE))
    if HBM_OOM.search(text):
        return Failure(DETERMINISTIC_STARTUP, "hbm_oom",
                       _evidence(text, HBM_OOM))
    for name, pattern in _DETERMINISTIC_RE:
        if pattern.search(text):
            return Failure(DETERMINISTIC_STARTUP, name,
                           _evidence(text, pattern))
    for name, pattern in _TRANSIENT_RE:
        if pattern.search(text):
            return Failure(TRANSIENT_INFRA, name, _evidence(text, pattern))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return Failure(UNKNOWN, "unknown",
                   lines[-1][:_EVIDENCE_CHARS] if lines else "")
