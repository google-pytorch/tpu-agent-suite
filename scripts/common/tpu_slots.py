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
"""The session's TPU slots: which servers may run at once, and who holds each.

A slot is room for one vLLM server: one TPU VM, or the chips one server's Job
takes on a GKE node pool. An agent claims a slot before it starts a server
and releases it when the server ends, so two agents of a session never start
servers on the same chips. The session lists its slots in
`<suite home>/runs/<run_id>/parallel.json`, the file yeet-vllm-bench books
from, so two agents of one session never start servers on the same chips:

    {"parallel": 3,
     "resources": {
       "v6e-gke-1": {"profile": "v6e-gke", "backend": "gke_job",
                     "hardware": "tpu-v6e-slice|2x4|8|<image>",
                     "job": "sweep:gemma:s2", ...},
       "v6e-gke-2": {"profile": "v6e-gke", ..., "job": null, ...}}}

Each slot names the compute profile that reaches it, that profile's backend,
and its `hardware`: accelerator, topology, chips per job and image, joined by
`|`. Servers whose numbers are compared must share that key, not a profile:
two profiles on the same kind of TPU and image are one kind of server.

A single-target stateful profile (`gce_tpu_vm`, `gke_pod`, `local`) is one slot.
A scheduled job profile (`gke_job` or another container-scheduled backend) has
the slots it declares in its `slots` param, one if it names none.

`parallel` is the session's slot count, kept for yeet-vllm-bench, which
reads it.

The slots are set once, at the start of the session: the first `claim` given
`--runtime` (and `--package`) writes the file from the compute profiles, and
an existing file is left as it is.

The first server of a set should go where the most servers like it can
follow: `claim --most-available` takes a slot of the hardware key with the
most free slots (or the most remaining serving room when `--role serving`),
and `claim --hardware KEY` a slot of that key only. `claim --backend B` takes
only a slot on a profile of that backend, so work that runs on one backend
never books another's slot.

Lanes. `--role serving` books for the serving lane (its servers and benches)
and `--role code` for code or kernel work. On a hardware key with two or more
slots, the serving lane holds at most all of them but one so one slot stays
free for code work; on a single-slot key, serving may still take it. Unkeyed
slots (`hardware: null`) are capped per profile rather than grouped across
profiles. Omitting `--role` preserves the default un-capped behavior. `show`
reports each key's `free_serving`.

`claim --wait SECONDS` waits for a slot instead of giving up right away. If
every matching slot is busy, it polls every `--poll-seconds` (10 by default)
until one frees up or SECONDS have passed. This lets agents running in parallel
take turns on the slots instead of failing. Given `--runtime`, it also frees
slots that crashed agents left behind: a slot whose job has been ended for 10
minutes, or a claim made with `--ttl SECONDS` that still has no job after
SECONDS.

The file is read under a shared lock and changed only under an exclusive one,
and replaced whole, so concurrent claims from threads or processes neither
double-book a slot nor leave a half-written file.

    tpu_slots.py claim    --holder H \\
        [--resource NAME | --profile P | --hardware KEY | --most-available] \\
        [--backend B ...] [--role serving|code] \\
        [--runtime "<runtime>" --package P] \\
        [--wait SECONDS [--poll-seconds P]] [--ttl SECONDS]
    tpu_slots.py set-job  --resource NAME --holder H --job-id J
    tpu_slots.py release  --resource NAME [--holder H]
    tpu_slots.py show     [--backend B ...]

`--run-id R` is optional everywhere: without it the run is the one the
session-start hook recorded for the workspace.

Every command prints one JSON object. Exit codes: 0 done, 2 the session lacks
what is asked for (no parallel.json, no TPU profile, an unknown slot), 3
refused (with `reason`: `slot_busy`, `no_fit`, or `not_held`), 1 anything
else.
"""

from __future__ import annotations
if __name__ == '__main__':
    import contextlib as _c, os as _o, pathlib as _p, sys as _s
    if _o.environ.get('TPU_AGENT_SUITE_VENV_ACTIVE') != '1' and _o.environ.get('TPU_AGENT_SUITE_SKIP_AUTO_VENV') != '1':
        with _c.suppress(OSError):
            for _d in _p.Path(__file__).resolve().parents:
                if (_d / 'tpu-agent-suite-build.json').is_file() and (_d / 'framework' / 'plugin_env.py').is_file():
                    _s.path[:0] = [] if str(_d) in _s.path else [str(_d)]
                    from framework import plugin_env as _p_env; _p_env.maybe_reexec_in_host_venv(__file__); break

import argparse
import calendar
import concurrent.futures
import contextlib
import fcntl
import functools
import json
import math
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Collection, Iterator, NamedTuple

Path = pathlib.Path

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_NEEDS_INPUT = 2
EXIT_REFUSED = 3

# Default slot-bookable backends when `config show --json` capability metadata
# is absent (e.g. direct unit-test calls). Stateful single-target backends get
# one slot per profile so concurrent servers never collide on the same host, VM
# or pod; pool backends take as many slots as their `slots` param declares.
# Runtime calls use driver-declared `slot_mode` from `backend_capabilities`.
SINGLE_SLOT_BACKENDS: tuple[str, ...] = ("gce_tpu_vm", "gke_pod", "local")
SLOT_BACKENDS: tuple[str, ...] = (*SINGLE_SLOT_BACKENDS, "gke_job")
CLAIM_FIELDS = ("job", "job_id", "run_id", "since")
# Optional claim fields, removed when the slot is freed: the claim's TTL while
# it has no job, when reaping first saw its job ended, and its lane role.
CLAIM_EXTRAS = ("ttl_s", "ended_seen", "role")
# The lanes a claim books for. A claim with no role counts as `code`.
ROLES: tuple[str, ...] = ("serving", "code")
# Why a claim, or a change to a slot, was refused.
SLOT_BUSY = "slot_busy"
NO_FIT = "no_fit"
NOT_HELD = "not_held"
# How often `claim --wait` checks whether a slot has freed up.
POLL_SECONDS = 10.0
# How often `claim --wait` checks for slots whose job has ended.
REAP_SECONDS = 300.0
# Job statuses after which a job no longer uses its slot.
ENDED_JOB_STATUSES = frozenset({"COMPLETED", "FAILED", "CANCELLED"})
# How long a job must have looked ended before reaping frees its slot. A
# holder that cancels and relaunches on its slot gets this long to do it.
ENDED_GRACE_SECONDS = 600.0
# Timeout for one `compute job status` call made while reaping.
STATUS_TIMEOUT_SECONDS = 60


class NeedsInput(Exception):
    """The session lacks what the command needs; the user decides it."""


class Refused(Exception):
    """Nothing free to claim right now, or not the holder's to change.

    `reason` is SLOT_BUSY, NO_FIT, NOT_HELD, or `"stopped"`; `details` carries
    structured fields a caller can act on, such as `holders`, `held`, `lane`,
    `waited_s`, or `stopped`.
    """

    def __init__(self,
                 message: str,
                 reason: str = NO_FIT,
                 **details: Any) -> None:
        super().__init__(message)
        self.reason = reason
        self.details = details

    def payload(self) -> dict[str, Any]:
        """The refusal as the CLI prints it."""
        return {
            "status": "refused",
            "reason": self.reason,
            "error": str(self),
            **self.details,
        }


class Busy(Refused):
    """Every matching slot is taken, but one may free up later."""

    def __init__(self,
                 message: str,
                 reason: str = SLOT_BUSY,
                 **details: Any) -> None:
        super().__init__(message, reason=reason, **details)


def state_path(run_id: str | None, explicit: str | None = None) -> Path:
    """parallel.json for this session: `--state`, $VMBENCH_STATE, or the run's."""
    if explicit or os.environ.get("VMBENCH_STATE"):
        return Path(explicit or os.environ["VMBENCH_STATE"])
    if not run_id:
        raise NeedsInput("parallel.json belongs to a run: pass --run-id, or"
                         " run this inside a workspace with an active run")
    # The framework's run-id format, so neither the flag nor the marker can
    # point outside runs/.
    if not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[a-f0-9]{12}", run_id):
        raise NeedsInput(f"invalid run id {run_id!r}")
    home = os.environ.get("TPU_AGENT_SUITE_HOME", "").strip()
    root = Path(home) if home else Path.home() / ".tpu-agent-suite"
    return root / "runs" / run_id / "parallel.json"


def active_run_id() -> str | None:
    """The run the session-start hook recorded for this workspace, if any."""
    for directory in (Path.cwd(), *Path.cwd().parents):
        marker = directory / ".tpu-agent-suite" / "current_run_id"
        if marker.is_file():
            return marker.read_text(encoding="utf-8").strip() or None
    return None


def write_atomic(path: Path, text: str, mode: int | None = None) -> None:
    """`text` into `path` whole, or not at all.

    The file is 0600, as mkstemp creates it, unless `mode` is given: a file
    another user must read needs it, since the rename keeps the mode.
    """
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


@contextlib.contextmanager
def locked_state(path: Path, exclusive: bool = True) -> Iterator[dict]:
    """parallel.json under its lock: shared to read, exclusive to change.

    Yields {"state": dict or None}. On an exclusive hold, a changed state is
    written back whole; leaving it unchanged writes nothing.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{path}.lock", "a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        try:
            state = (json.loads(path.read_text(
                encoding="utf-8")) if path.exists() else None)
            holder = {"state": state}
            yield holder
            if exclusive and holder["state"] is not None and holder[
                    "state"] != state:
                write_atomic(path,
                             json.dumps(holder["state"], indent=2) + "\n")
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _copy(state: dict | None) -> dict:
    return json.loads(json.dumps(state or {}))


TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def _now() -> str:
    return time.strftime(TIME_FORMAT, time.gmtime())


class Hardware(NamedTuple):
    """A kind of server: what its numbers depend on besides the model."""
    accelerator: str
    topology: str
    chips: str
    image: str

    @property
    def key(self) -> str:
        """The `accelerator|topology|chips|image` a slot records."""
        return "|".join(self)

    @classmethod
    def parse(cls, key: str | None) -> Hardware | None:
        parts = (key or "").split("|", 3)
        return cls(*parts) if len(parts) == 4 else None


def chips_per_job(params: dict[str, Any]) -> str:
    """A gke_job profile's chips per Job: its topology's, else `tpu_chips`.

    The topology is the whole slice. `tpu_chips` is chips per pod, which on a
    slice of several hosts is one host's, so it counts only without one.
    """
    try:
        return str(
            math.prod(
                int(d) for d in str(params.get("tpu_topology")).split("x")))
    except ValueError:
        pass
    return str(params["tpu_chips"]) if params.get("tpu_chips") else "auto"


def hardware_key(profile: dict[str, Any],
                 seen: dict[str, Any] | None = None) -> str | None:
    """`accelerator|topology|chips|image` of a profile's servers, or None.

    A gke_job profile names all four in its params, which hold even when its
    pool has no nodes. Another backend's accelerator and topology come from
    `compute inspect` (`seen`).
    """
    params = (profile or {}).get("params") or {}
    backend = (profile or {}).get("backend")
    if backend == "gke_job":
        parts = (params.get("tpu_accelerator"), params.get("tpu_topology"),
                 chips_per_job(params), params.get("image"))
    else:
        seen = seen or {}
        parts = (seen.get("accelerator"), seen.get("topology"),
                 str(seen.get("chips") or "-"), params.get("image") or "-")
    if not all(parts) or {"none", "unknown"} & {str(p) for p in parts[:2]}:
        return None
    return Hardware(*(str(p) for p in parts)).key


def _slot_mode(
    backend: str | None,
    backend_capabilities: dict[str, dict[str, Any]] | None = None,
) -> str | None:
    """How `backend` allocates slots: `'single'`, `'pool'`, or None.

    Prefers driver-declared capabilities from `config show --json`, falling
    back to the built-in `SINGLE_SLOT_BACKENDS` / `SLOT_BACKENDS` lists when
    capability metadata is absent (e.g. unit tests passing raw profiles).
    """
    if isinstance(
            backend,
            str) and backend_capabilities and backend in backend_capabilities:
        return (backend_capabilities[backend] or {}).get("slot_mode")
    if backend not in SLOT_BACKENDS:
        return None
    return "single" if backend in SINGLE_SLOT_BACKENDS else "pool"


def plan_slots(
    profiles: dict[str, Any],
    inspect: Callable[[str], dict[str, Any] | None] = lambda _: None,
    backend_capabilities: dict[str, dict[str, Any]] | None = None,
    profile_hardware: dict[str, str | None] | None = None,
) -> tuple[dict[str, dict], dict[str, dict]]:
    """The slots the profiles declare, by name, and how each was counted.

    `inspect` names a single-target profile's hardware, which its profile does
    not; pool-mode profiles resolve hardware from their params without
    inspecting.
    """
    slots: dict[str, dict] = {}
    sized: dict[str, dict] = {}
    for name, profile in sorted(profiles.items()):
        backend = (profile or {}).get("backend")
        mode = _slot_mode(backend, backend_capabilities)
        if mode is None:
            continue
        if mode == "single":
            key = hardware_key(profile, inspect(name) or {})
            slots[name] = {
                "profile": name,
                "backend": backend,
                "hardware": key,
            }
            sized[name] = {
                "hardware": key,
                "slots": 1,
                "by": "single target",
            }
            continue
        if profile_hardware is not None and name in profile_hardware:
            key = profile_hardware[name]
        else:
            key = hardware_key(profile)
        declared = ((profile or {}).get("params") or {}).get("slots")
        count = int(declared or 1)
        for i in range(1, count + 1):
            slots[f"{name}-{i}"] = {
                "profile": name,
                "backend": backend,
                "hardware": key,
            }
        sized[name] = {
            "hardware": key,
            "slots": count,
            "by": "its slots param" if declared else "one by default"
        }
    return slots, sized


def free_slots(
        state: dict[str, Any],
        fits: Callable[[dict[str, Any]], bool] = lambda _: True) -> list[str]:
    """Free slots that fit."""
    return [
        n for n, e in sorted((state.get("resources") or {}).items())
        if not e.get("job") and fits(e)
    ]


def reserve_for(slots_on_key: int) -> int:
    """Slots of a hardware key the serving lane leaves to code jobs."""
    return 1 if slots_on_key >= 2 else 0


def _lane_group(entry: dict[str, Any]) -> tuple[str, str | None]:
    """Group key for serving-lane capping: hardware key, else profile."""
    hw = entry.get("hardware") or None
    return ("hw", hw) if hw else ("profile", entry.get("profile"))


def serving_room(state: dict[str, Any],
                 key: str | None,
                 profile: str | None = None) -> int:
    """Slots of `key` the serving lane may still claim.

    Its cap is all the key's slots less the code lane's reserve, less the
    serving claims that hold one. Unkeyed slots (`key is None`) do not share a
    cap across profiles, so `profile` is required when `key` is absent.
    """
    resources = state.get("resources") or {}
    if not key:
        if profile is None:
            raise ValueError("serving_room requires key or profile")
        on_key = [
            e for e in resources.values()
            if not e.get("hardware") and e.get("profile") == profile
        ]
    else:
        on_key = [e for e in resources.values() if e.get("hardware") == key]
    cap = len(on_key) - reserve_for(len(on_key))
    held = sum(1 for e in on_key
               if e.get("job") and e.get("role") == "serving")
    return max(0, cap - held)


def summarize(state: dict[str, Any],
              full_state: dict[str, Any] | None = None) -> dict[str, dict]:
    """Slots and the servers that could still start, per hardware key.

    `free_serving` is how many of the free slots a serving claim may take.
    When `full_state` is given (e.g. `show --backend`), the serving lane's
    cap is computed over `full_state` so it matches what `claim` enforces.
    """
    cap_state = state if full_state is None else full_state
    resources = state.get("resources") or {}
    out: dict[str, dict] = {}
    by_key: dict[str, list[str]] = {}
    keys: dict[str, str | None] = {}
    for name, entry in resources.items():
        hw = entry.get("hardware") or None
        key = hw or "unknown"
        keys[key] = hw
        row = out.setdefault(key, {"slots": 0, "free": 0, "profiles": []})
        row["slots"] += 1
        if entry["profile"] not in row["profiles"]:
            row["profiles"].append(entry["profile"])
        by_key.setdefault(key, []).append(name)
    free = set(free_slots(state))
    for key, names in by_key.items():
        out[key]["free"] = sum(1 for n in names if n in free)
        hw = keys[key]
        if hw is None:
            by_profile: dict[str | None, int] = {}
            for n in names:
                if n in free:
                    p = resources[n].get("profile")
                    by_profile[p] = by_profile.get(p, 0) + 1
            out[key]["free_serving"] = sum(
                min(count, serving_room(cap_state, None, profile=p))
                for p, count in by_profile.items())
        else:
            out[key]["free_serving"] = min(out[key]["free"],
                                           serving_room(cap_state, hw))
    return out


def open_slots(path: Path,
               profiles: dict[str, Any],
               inspect: Callable[[str],
                                 dict[str, Any] | None] = lambda _: None,
               backend_capabilities: dict[str, dict[str, Any]] | None = None,
               profile_hardware: dict[str, str | None] | None = None) -> dict:
    """Write the session's slots, the ones the profiles declare, once.

    An existing file is left as it is: slots are set at the start of the
    session. `parallel` is the slot count. With no slot-capable profile it
    writes nothing and asks which TPU to use. Returns the file, the slots it
    added, how each profile was counted and the free servers per hardware key.
    """
    found, sized = plan_slots(profiles,
                              inspect,
                              backend_capabilities=backend_capabilities,
                              profile_hardware=profile_hardware)
    if not sized:
        raise NeedsInput(
            "The session has no slot-capable compute profile to run servers "
            "on: which TPU should the benchmark use?")
    added: list[str] = []
    with locked_state(path) as held:
        if held["state"] is None:
            held["state"] = {
                "parallel": len(found),
                "resources": {
                    name: {
                        **slot,
                        **{
                            k: None
                            for k in CLAIM_FIELDS
                        }
                    }
                    for name, slot in found.items()
                },
            }
            added = list(found)
        state = held["state"]
    return {
        "status": "ok",
        "path": str(path),
        "added": added,
        "sized": sized,
        "parallel": state["parallel"],
        "hardware": summarize(state),
        "session": state,
    }


def fill_missing_hardware(
    path: Path,
    profiles: Callable[[], dict[str, Any]],
    inspect: Callable[[str], dict[str, Any] | None],
    backends: Collection[str] | None = None,
    profile: str | None = None,
    resource: str | None = None,
    backend_capabilities: (dict[str, dict[str, Any]]
                           | Callable[[], dict[str, dict[str, Any]] | None]
                           | None) = None,
    profile_hardware: (dict[str, str | None]
                       | Callable[[], dict[str, str | None] | None]
                       | None) = None
) -> None:
    """Fill `hardware: null` on existing slots matching the claim filters.

    Slots created without `inspect` (for example, by a sweep that only uses
    pool-mode slots) leave single-target profiles with `hardware: null`; a
    later `claim --runtime` lazily inspects only matching profiles without
    touching slot names, counts or claims.
    """
    allowed = None if backends is None else frozenset(backends)
    static_caps = (None
                   if callable(backend_capabilities) else backend_capabilities)
    # Pool-mode backends never need inspect, so skip locking when nothing else
    # is allowed.
    if allowed is not None and all(
            _slot_mode(b, static_caps) == "pool" for b in allowed):
        return

    def needs_inspect(name: str, entry: dict[str, Any]) -> bool:
        slot_profile = entry.get("profile")
        backend = entry.get("backend")
        return (
            # Only backfill slots whose hardware key is still unknown (null).
            entry.get("hardware") is None
            # Need a profile name to look up in profiles() and inspect.
            and bool(slot_profile)
            # Pool-mode backends derive hardware from static params; never inspect.
            and _slot_mode(backend, static_caps) != "pool"
            # Stay within --backend so we don't probe unrelated backends.
            and (allowed is None or backend in allowed)
            # Stay within --profile when the caller targeted a specific profile.
            and profile in (None, slot_profile)
            # Stay within --resource when the caller targeted a single slot.
            and resource in (None, name))

    with locked_state(path, exclusive=False) as held:
        resources = (held["state"] or {}).get("resources") or {}
        missing = {
            e["profile"]
            for name, e in resources.items() if needs_inspect(name, e)
        }
    if not missing:
        return
    loaded = profiles()
    caps = (backend_capabilities()
            if callable(backend_capabilities) else backend_capabilities)
    hw = (profile_hardware()
          if callable(profile_hardware) else profile_hardware)
    _, sized = plan_slots({n: loaded[n]
                           for n in missing if n in loaded},
                          inspect,
                          backend_capabilities=caps,
                          profile_hardware=hw)
    resolved = {
        n: s["hardware"]
        for n, s in sized.items() if s.get("hardware")
    }
    if not resolved:
        return
    with locked_state(path) as held:
        if held["state"] is None:
            return
        state = _copy(held["state"])
        for entry in (state.get("resources") or {}).values():
            if (entry.get("hardware") is None
                    and entry.get("profile") in resolved):
                entry["hardware"] = resolved[entry["profile"]]
        held["state"] = state


def _most_available(
    state: dict[str, Any],
    names: list[str],
    role: str | None = None,
) -> list[str]:
    """Slots of `names` on the best hardware key, then best profile.

    Ranks hardware keys by free slots, or by remaining serving room when
    `role == "serving"`, breaking ties alphabetically by key and then by the
    profile with the most free slots.
    """
    resources = state.get("resources") or {}
    by_key: dict[str, list[str]] = {}
    for n in names:
        by_key.setdefault(resources[n]["hardware"], []).append(n)

    def room(k: str) -> int:
        if role == "serving":
            return min(len(by_key[k]), serving_room(state, k))
        return len(by_key[k])

    key = min(by_key, key=lambda k: (-room(k), k))
    by_profile: dict[str, list[str]] = {}
    for n in by_key[key]:
        by_profile.setdefault(resources[n]["profile"], []).append(n)
    best = min(by_profile, key=lambda p: (-len(by_profile[p]), p))
    return by_profile[best]


def claim(path: Path,
          holder: str,
          resource: str | None = None,
          run_id: str | None = None,
          profile: str | None = None,
          hardware: str | None = None,
          most_available: bool = False,
          backends: Collection[str] | None = None,
          ttl: float | None = None,
          role: str | None = None) -> dict:
    """Take `resource`, or a free slot, for `holder`.

    `profile`, `hardware`, and `backends` limit which slots fit.
    `most_available` takes a slot of the hardware key with the most free slots
    (or the most remaining serving room when `role == "serving"`), on the
    profile with the most of those slots, so servers that follow find room of
    the same kind. `role` books for a lane (`ROLES`): `serving` leaves one slot
    free for `code` on keys with two or more slots; `None` applies no cap. A
    slot `holder` already has is returned again rather than refused, so a
    retried claim is harmless. With `ttl`, reaping frees the slot if no job is
    recorded on it within `ttl` seconds.
    """
    if role not in (None, *ROLES):
        raise ValueError(f"role {role!r} is not one of {', '.join(ROLES)}")
    allowed = None if backends is None else frozenset(backends)

    def on_backend(entry: dict[str, Any]) -> bool:
        return allowed is None or entry.get("backend") in allowed

    def fits(entry: dict[str, Any]) -> bool:
        return (profile in (None, entry.get("profile"))
                and hardware in (None, entry.get("hardware"))
                and on_backend(entry))

    with locked_state(path) as held:
        if held["state"] is None:
            raise NeedsInput(f"no slots at {path}: claim with --runtime (and"
                             " --package) to write them from the session's"
                             " compute profiles")
        state = _copy(held["state"])
        resources = state.get("resources") or {}
        mine = [
            n for n, e in sorted(resources.items())
            if e.get("job") == holder and fits(e)
        ]
        allowed_backend = (None if allowed is None else (
            "/".join(sorted(allowed)) if allowed else "<none>"))
        limits = (("profile", profile), ("hardware", hardware),
                  ("backend", allowed_backend))
        wanted = " ".join(f"{k} {v!r}" for k, v in limits if v)
        on = f" on {wanted}" if wanted else ""

        def busy(message: str, slot_names: list[str], **more: Any) -> Busy:
            held_by = [(n, resources[n]) for n in slot_names
                       if resources[n].get("job")]
            holders = list(dict.fromkeys(e["job"] for _, e in held_by))
            return Busy(
                message,
                holders=holders,
                held=[{
                    "resource": n,
                    "holder": e["job"],
                    "role": e.get("role"),
                    "since": e.get("since"),
                    "job_id": e.get("job_id"),
                } for n, e in held_by],
                **more,
            )

        def serving_blockers(slot_names: list[str],
                             candidate_names: list[str]) -> list[str]:
            groups = {_lane_group(resources[n]) for n in candidate_names}
            return sorted(
                set(slot_names) | {
                    n
                    for n, e in resources.items() if e.get("job")
                    and e.get("role") == "serving" and _lane_group(e) in groups
                })

        if resource is None and mine:
            name = mine[0]
        elif resource is not None:
            if resource not in resources:
                known = ", ".join(sorted(resources)) or "none"
                raise NeedsInput(f"{resource!r} is not a slot in {path} "
                                 f"(known: {known})")
            if not fits(resources[resource]):
                raise Refused(f"{resource} is not on {wanted}", NO_FIT)
            name = resource
        else:
            if not any(fits(e) for e in resources.values()):
                # No slot will ever match, so don't let a caller wait for one.
                raise Refused(f"no slot{on} in {path}", NO_FIT)
            if most_available and not any(
                    fits(e) and e.get("hardware") for e in resources.values()):
                # It only takes a slot with a hardware key, and none has
                # one, so waiting won't help.
                raise Refused(f"no slot{on} with a hardware key in {path}",
                              NO_FIT)
            fitting = [
                n for n, e in sorted(resources.items())
                if fits(e) and (e.get("hardware") or not most_available)
            ]
            free = [n for n in fitting if not resources[n].get("job")]
            if not free:
                raise busy(f"no slot{on} in {path} is free", fitting)
            if role == "serving":
                free_serving = [
                    n for n in free if serving_room(
                        state,
                        resources[n].get("hardware"),
                        profile=resources[n].get("profile"),
                    ) > 0
                ]
                if not free_serving:
                    raise busy(
                        f"the serving lane already holds every slot{on} it "
                        "may: on a hardware key with two or more slots, one "
                        "is kept for code and kernel jobs",
                        serving_blockers(fitting, free),
                        lane="serving",
                    )
                free = free_serving
            if most_available:
                free = _most_available(state, free, role=role)
            name = free[0]
        entry = resources[name]
        if entry.get("job") not in (None, holder):
            raise busy(
                f"{name} is held by {entry['job']} since {entry.get('since')}",
                [name],
            )
        if entry.get("job") is None:
            if (role == "serving"
                    and serving_room(state,
                                     entry.get("hardware"),
                                     profile=entry.get("profile")) <= 0):
                raise busy(
                    f"the serving lane already holds every slot{on} it may: "
                    "on a hardware key with two or more slots, one is kept "
                    "for code and kernel jobs",
                    serving_blockers([name], [name]),
                    lane="serving",
                )
            _free(entry)
            entry.update(job=holder, job_id=None, run_id=run_id, since=_now())
            if ttl:
                entry["ttl_s"] = ttl
            if role is not None:
                entry["role"] = role
        held["state"] = state
        key = entry.get("hardware")
        return {
            "status":
            "ok",
            "resource":
            name,
            "profile":
            entry["profile"],
            "backend":
            entry.get("backend"),
            "hardware":
            key,
            "role":
            entry.get("role"),
            # Servers of the same kind that could still start beside it.
            "free_like_this":
            len(
                free_slots(
                    state,
                    lambda e: e.get("hardware") == key and on_backend(e),
                )) if key else 0,
        }


def claim_waiting(path: Path,
                  holder: str,
                  wait: float,
                  poll: float | None = None,
                  sleep: Callable[[float], Any] = time.sleep,
                  clock: Callable[[], float] = time.monotonic,
                  job_ended: Callable[[str, str | None], bool] | None = None,
                  stop_event: Any | None = None,
                  **kwargs: Any) -> dict:
    """Like `claim`, but retries on `slot_busy` for up to `wait` seconds.

    With `job_ended`, it also frees slots that crashed agents left (`reap`).
    With `stop_event` (e.g. a `threading.Event`), waiting stops immediately
    with `Refused(..., "stopped", stopped=True)` when set.
    """
    if not (math.isfinite(wait) and wait >= 0):
        raise ValueError("wait must be a finite number >= 0")
    if poll is None:
        poll = POLL_SECONDS
    if not (math.isfinite(poll) and poll > 0):
        raise ValueError("poll must be a finite number > 0")
    start = clock()
    deadline = start + wait
    next_reap = start

    def stopped() -> Refused:
        return Refused(
            "stopped while waiting for a slot",
            "stopped",
            stopped=True,
            waited_s=round(max(0.0,
                               clock() - start), 1),
        )

    while True:
        if stop_event is not None and stop_event.is_set():
            raise stopped()
        try:
            got = claim(path, holder, **kwargs)
        except Refused as exc:
            if exc.reason != SLOT_BUSY:
                raise
            if job_ended and clock() >= next_reap:
                next_reap = clock() + REAP_SECONDS
                if reap(path, job_ended):
                    continue
            now = clock()
            left = deadline - now
            if left <= 0:
                if wait > 0:
                    exc.details["waited_s"] = round(max(0.0, now - start), 1)
                raise
            delay = min(poll, left)
            if stop_event is not None and sleep is time.sleep:
                if stop_event.wait(delay):
                    raise stopped()
            else:
                sleep(delay)
            continue
        if wait > 0:
            got["waited_s"] = round(max(0.0, clock() - start), 1)
        return got


def reap(path: Path,
         job_ended: Callable[[str, str | None], bool],
         now: Callable[[], float] = time.time) -> list:
    """Free slots that crashed agents left behind, and return their names.

    That is a slot whose job has looked ended for `ENDED_GRACE_SECONDS`, or a
    claim with a TTL that still has no job once the TTL has passed.
    """
    with locked_state(path, exclusive=False) as held:
        resources = (held["state"] or {}).get("resources") or {}
        recorded = [(n, e["job"], e["job_id"], e.get("profile"))
                    for n, e in sorted(resources.items())
                    if e.get("job") and e.get("job_id")]
        unrecorded = [
            (n, e["job"], e.get("since"), e["ttl_s"])
            for n, e in sorted(resources.items())
            if e.get("job") and not e.get("job_id") and e.get("ttl_s")
        ]
    # Status calls are slow, so they run in parallel and without the lock.
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        flags = list(pool.map(lambda r: job_ended(r[2], r[3]), recorded))
    ended = [r[:3] for r, flag in zip(recorded, flags) if flag]
    t = now()
    expired = [(n, holder, since) for n, holder, since, ttl in unrecorded
               if t - _epoch(since) >= ttl]
    if not ended and not expired:
        return []
    freed = []
    with locked_state(path) as held:
        state = _copy(held["state"])
        resources = state.get("resources") or {}
        # Each check skips a slot that changed while the lock was released.
        for name, holder, job_id in ended:
            entry = resources.get(name) or {}
            if (entry.get("job"), entry.get("job_id")) != (holder, job_id):
                continue
            if "ended_seen" not in entry:
                entry["ended_seen"] = t
            elif t - entry["ended_seen"] >= ENDED_GRACE_SECONDS:
                _free(entry)
                freed.append(name)
        for name, holder, since in expired:
            entry = resources.get(name) or {}
            if (entry.get("job"), entry.get("job_id"),
                    entry.get("since")) == (holder, None, since):
                _free(entry)
                freed.append(name)
        held["state"] = state
    return freed


def _epoch(stamp: str | None) -> float:
    """Seconds since the epoch for a `_now()` stamp; 0 if it can't be read."""
    try:
        return float(calendar.timegm(time.strptime(stamp or "", TIME_FORMAT)))
    except ValueError:
        return 0.0


def _free(entry: dict[str, Any]) -> None:
    entry.update({k: None for k in CLAIM_FIELDS})
    for k in CLAIM_EXTRAS:
        entry.pop(k, None)


def set_job(path: Path, resource: str, holder: str, job_id: str) -> dict:
    """Record the compute job that `holder` runs on its slot."""
    with locked_state(path) as held:
        state = _copy(held["state"])
        entry = (state.get("resources") or {}).get(resource)
        if not entry or entry.get("job") != holder:
            raise Refused(f"{resource} is not held by {holder}", NOT_HELD)
        entry["job_id"] = job_id
        entry.pop("ended_seen", None)
        held["state"] = state
    return {"status": "ok", "resource": resource, "job_id": job_id}


def release(path: Path, resource: str, holder: str | None = None) -> dict:
    """Free `resource`; with `holder`, only while that holder still has it."""
    with locked_state(path) as held:
        state = _copy(held["state"])
        entry = (state.get("resources") or {}).get(resource)
        released = bool(entry and entry.get("job")
                        and holder in (None, entry.get("job")))
        if released:
            _free(entry)
            held["state"] = state
    return {"status": "ok", "resource": resource, "released": released}


def show(path: Path, backends: Collection[str] | None = None) -> dict:
    with locked_state(path, exclusive=False) as held:
        full_state = held["state"]
    if full_state is None:
        raise NeedsInput(f"no slots at {path}: claim with --runtime first")
    state = full_state
    if backends is not None:
        allowed = frozenset(backends)
        resources = {
            n: e
            for n, e in (full_state.get("resources") or {}).items()
            if e.get("backend") in allowed
        }
        state = {
            **full_state, "parallel": len(resources),
            "resources": resources
        }
    return {
        "status": "ok",
        "path": str(path),
        "session": state,
        "hardware": summarize(state, full_state=full_state),
    }


def _argv(runtime: str) -> list[str]:
    # A quoted --runtime "python3 ~/..." reaches us with its ~ unexpanded.
    return [os.path.expanduser(t) for t in shlex.split(runtime)]


def read_config(runtime: str, package: str | None,
                run_id: str | None) -> dict[str, Any]:
    """`<runtime> config show`: the profiles and the run's active one."""
    argv = _argv(runtime) + ["config", "show", "--json"]
    if package:
        argv += ["--package", package]
    if run_id:
        argv += ["--run-id", run_id]
    try:
        proc = subprocess.run(argv,
                              capture_output=True,
                              text=True,
                              timeout=120,
                              check=False)
        config = json.loads(proc.stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"`{' '.join(argv)}` printed no config: "
                           f"{exc}") from exc
    if proc.returncode != 0 or "profiles" not in config:
        raise RuntimeError(f"`{' '.join(argv)}` failed: "
                           f"{(proc.stderr or proc.stdout).strip()[-500:]}")
    return config


def read_inspect(runtime: str, package: str | None,
                 run_id: str | None) -> Callable[[str], dict | None]:
    """`<runtime> compute inspect --profile P`, per profile; None if it fails."""

    def inspect(profile: str) -> dict[str, Any] | None:
        argv = _argv(runtime) + [
            "compute", "inspect", "--json", "--profile", profile
        ]
        if package:
            argv += ["--package", package]
        if run_id:
            argv += ["--run-id", run_id]
        try:
            proc = subprocess.run(argv,
                                  capture_output=True,
                                  text=True,
                                  timeout=300,
                                  check=False)
            return json.loads(proc.stdout) if proc.returncode == 0 else None
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return None

    return inspect


def read_job_ended(runtime: str, package: str | None,
                   run_id: str | None) -> Callable[[str, str | None], bool]:
    """Whether a job has ended, from `<runtime> compute job status`.

    If the status can't be read, the job counts as still running, so a slot
    is never freed by mistake.
    """

    def ended(job_id: str, profile: str | None) -> bool:
        argv = _argv(runtime) + [
            "compute", "job", "status", "--job-id", job_id, "--json"
        ]
        if profile:
            argv += ["--profile", profile]
        if package:
            argv += ["--package", package]
        if run_id:
            argv += ["--run-id", run_id]
        try:
            proc = subprocess.run(argv,
                                  capture_output=True,
                                  text=True,
                                  timeout=STATUS_TIMEOUT_SECONDS,
                                  check=False)
            body = json.loads(proc.stdout)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return False
        return (proc.returncode == 0 and isinstance(body, dict)
                and body.get("status") in ENDED_JOB_STATUSES)

    return ended


def prepare_slots(path: Path,
                  runtime: str,
                  package: str | None,
                  run_id: str | None,
                  backends: Collection[str] | None = None,
                  profile: str | None = None,
                  resource: str | None = None) -> None:
    """What `claim --runtime` sets up before it claims.

    Writes parallel.json from the compute profiles when the session has none
    (inspecting only profiles matching the claim's filters), or fills missing
    hardware on matching slots of an existing file.
    """
    allowed = None if backends is None else frozenset(backends)
    inspect = read_inspect(runtime, package, run_id)

    @functools.cache
    def config() -> dict[str, Any]:
        return read_config(runtime, package, run_id)

    def profiles() -> dict[str, Any]:
        return config().get("profiles") or {}

    target_profile: str | None = None
    if resource is not None and not path.exists():
        cfg = config()
        planned, _ = plan_slots(
            cfg.get("profiles") or {},
            backend_capabilities=cfg.get("backend_capabilities"),
            profile_hardware=cfg.get("profile_hardware"),
        )
        target_profile = (planned.get(resource) or {}).get("profile")

    def scoped_inspect(name: str) -> dict[str, Any] | None:
        prof = profiles().get(name) or {}
        if allowed is not None and prof.get("backend") not in allowed:
            return None
        if profile is not None and name != profile:
            return None
        if resource is not None and name != target_profile:
            return None
        return inspect(name)

    if not path.exists():
        cfg = config()
        out = open_slots(
            path,
            cfg.get("profiles") or {},
            scoped_inspect,
            backend_capabilities=cfg.get("backend_capabilities"),
            profile_hardware=cfg.get("profile_hardware"),
        )
        if out["added"]:
            return
    fill_missing_hardware(
        path,
        profiles,
        inspect,
        backends,
        profile,
        resource,
        backend_capabilities=lambda: config().get("backend_capabilities"),
        profile_hardware=lambda: config().get("profile_hardware"),
    )


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--run-id", default=None)
    common.add_argument("--state",
                        default=None,
                        help="parallel.json to use instead of the run's")
    c = sub.add_parser("claim", parents=[common])
    c.add_argument("--holder", required=True)
    which = c.add_mutually_exclusive_group()
    which.add_argument("--resource", default=None)
    which.add_argument("--most-available",
                       action="store_true",
                       help="a slot of the hardware key with the most free")
    c.add_argument("--profile",
                   default=None,
                   help="only a slot on this compute profile")
    c.add_argument("--hardware",
                   default=None,
                   help="only a slot of this accelerator|topology|image key")
    c.add_argument("--backend",
                   action="append",
                   default=None,
                   help="only a slot on a profile of this compute backend; "
                   "repeat it to allow several")
    c.add_argument("--role",
                   choices=ROLES,
                   default=None,
                   help="lane the slot is for: serving holds at most all but "
                   "one slot on keys with two or more slots; code takes any "
                   "free slot")
    c.add_argument("--runtime",
                   default=None,
                   help="the command that invokes the runtime; with no "
                   "parallel.json yet, write it from the compute profiles")
    c.add_argument("--package", default=None)
    c.add_argument("--wait",
                   type=float,
                   default=0.0,
                   metavar="SECONDS",
                   help="if every matching slot is taken, keep checking "
                   "until one frees up or SECONDS have passed")
    c.add_argument("--poll-seconds",
                   type=float,
                   default=POLL_SECONDS,
                   metavar="SECONDS",
                   help="while waiting, check again every SECONDS "
                   f"(default: {POLL_SECONDS:g})")
    c.add_argument("--ttl",
                   type=float,
                   default=None,
                   metavar="SECONDS",
                   help="let reaping free this claim if no job is recorded "
                   "on it (set-job) within SECONDS")
    j = sub.add_parser("set-job", parents=[common])
    j.add_argument("--resource", required=True)
    j.add_argument("--holder", required=True)
    j.add_argument("--job-id", required=True)
    r = sub.add_parser("release", parents=[common])
    r.add_argument("--resource", required=True)
    r.add_argument("--holder", default=None)
    s = sub.add_parser("show", parents=[common])
    s.add_argument("--backend",
                   action="append",
                   default=None,
                   help="only slots on profiles of this compute backend; "
                   "repeat it to allow several")
    args = p.parse_args(argv)
    if args.command == "claim":
        if not (math.isfinite(args.wait) and args.wait >= 0):
            p.error("--wait must be a finite number >= 0")
        if not (math.isfinite(args.poll_seconds) and args.poll_seconds > 0):
            p.error("--poll-seconds must be a finite number > 0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.run_id = args.run_id or active_run_id()
    try:
        path = state_path(args.run_id, args.state)
        if args.command == "claim":
            if args.runtime:
                prepare_slots(path,
                              args.runtime,
                              args.package,
                              args.run_id,
                              backends=args.backend,
                              profile=args.profile,
                              resource=args.resource)
            job_ended = (read_job_ended(args.runtime, args.package,
                                        args.run_id) if args.runtime else None)
            result = claim_waiting(path,
                                   args.holder,
                                   args.wait,
                                   poll=args.poll_seconds,
                                   job_ended=job_ended,
                                   resource=args.resource,
                                   run_id=args.run_id,
                                   profile=args.profile,
                                   hardware=args.hardware,
                                   most_available=args.most_available,
                                   backends=args.backend,
                                   ttl=args.ttl,
                                   role=args.role)
        elif args.command == "set-job":
            result = set_job(path, args.resource, args.holder, args.job_id)
        elif args.command == "release":
            result = release(path, args.resource, args.holder)
        else:
            result = show(path, backends=args.backend)
    except NeedsInput as exc:
        print(json.dumps({"status": "needs_input", "error": str(exc)}))
        return EXIT_NEEDS_INPUT
    except Refused as exc:
        print(json.dumps(exc.payload()))
        return EXIT_REFUSED
    except (OSError, RuntimeError, ValueError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}))
        return EXIT_ERROR
    print(json.dumps(result))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
