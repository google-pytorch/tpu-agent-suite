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
"""Unit tests for tpu_slots.py, against a parallel.json in a temp directory."""

from __future__ import annotations

import importlib.util
import io
import json
import multiprocessing
import os
import pathlib
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock

_SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent

try:
    from . import tpu_slots  # noqa: E402
except ImportError:
    _spec = importlib.util.spec_from_file_location(
        "tpu_slots", _SCRIPTS_DIR / "tpu_slots.py")
    tpu_slots = importlib.util.module_from_spec(_spec)
    sys.modules["tpu_slots"] = tpu_slots
    _spec.loader.exec_module(tpu_slots)

IMAGE = "registry.example/vllm@sha256:abc"


def _gke(accelerator="tpu7x",
         topology="2x2x1",
         image=IMAGE,
         chips=4,
         slots=None):
    params = {
        "tpu_accelerator": accelerator,
        "tpu_topology": topology,
        "image": image,
        "tpu_chips": chips
    }
    if slots is not None:
        params["slots"] = slots
    return {"backend": "gke_job", "params": params}


PROFILES = {
    "v6e-a": {
        "backend": "gce_tpu_vm",
        "params": {}
    },
    "v6e-b": {
        "backend": "gce_tpu_vm",
        "params": {}
    },
    "gke": {
        "backend": "gke_job",
        "params": {}
    },
    "here": {
        "backend": "local",
        "params": {}
    },
}


def _claim_in_process(path: str, holder: str, out) -> None:
    """One process's claim, for the concurrency test: a slot name or ''."""
    try:
        out.put(tpu_slots.claim(pathlib.Path(path), holder)["resource"])
    except tpu_slots.Refused:
        out.put("")


class SlotCase(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = pathlib.Path(self.tmp.name) / "parallel.json"

    def state(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    def open(self, profiles=PROFILES, seen=None, **kw):
        return tpu_slots.open_slots(
            self.path,
            profiles,
            inspect=seen.get if isinstance(seen, dict) else
            (seen or (lambda _: None)),
            **kw)


class TestOpenSlots(SlotCase):

    def test_slots_are_what_each_profile_declares_never_measured(self):
        inspected = []

        def seen(name):
            inspected.append(name)
            # A full Kueue pool: no free chips at all.
            return {"available_chips": 0, "details": {"nodes": ["n1"]}}

        out = self.open(
            {
                "vm": PROFILES["v6e-a"],
                "pod": {
                    "backend": "gke_pod",
                    "params": {
                        "pod": "dev-pod"
                    }
                },
                "one": _gke(),
                "two": _gke("tpu-v6e-slice", "2x4", chips=8, slots=2),
                "here": PROFILES["here"],
            },
            seen=seen)
        # Single-target stateful profiles (VM, pod, local) are one slot each;
        # gke_job is one unless it declares more. Zero free chips change
        # nothing, and only stateful profiles are inspected.
        resources = self.state()["resources"]
        self.assertEqual(sorted(resources),
                         ["here", "one-1", "pod", "two-1", "two-2", "vm"])
        self.assertEqual((out["parallel"], inspected),
                         (6, ["here", "pod", "vm"]))
        self.assertEqual(
            {n: out["sized"][n]["by"]
             for n in ("here", "pod", "vm")}, {
                 "here": "single target",
                 "pod": "single target",
                 "vm": "single target"
             })
        self.assertEqual({
            n: e["backend"]
            for n, e in resources.items()
        }, {
            "here": "local",
            "one-1": "gke_job",
            "pod": "gke_pod",
            "two-1": "gke_job",
            "two-2": "gke_job",
            "vm": "gce_tpu_vm",
        })

    def test_slots_are_set_once_and_kept(self):
        self.open({"v6e-a": PROFILES["v6e-a"]})
        tpu_slots.claim(self.path, "sweep:a")
        before = self.state()
        out = self.open({**PROFILES, "gke": _gke(slots=3)})
        self.assertEqual((out["added"], self.state()), ([], before))
        # No supported TPU profile: ask, and write no file a later claim would
        # trust. A profile with an unknown or missing backend is skipped.
        self.path.unlink()
        for none in ({}, {
                "draft": {
                    "params": {
                        "slots": 2
                    }
                }
        }, {
                "other": {
                    "backend": "unsupported_backend",
                    "params": {}
                }
        }):
            with self.subTest(profiles=none):
                with self.assertRaises(tpu_slots.NeedsInput):
                    self.open(none)
                self.assertFalse(self.path.exists())

    def test_a_hardware_key_is_accelerator_topology_chips_and_image(self):
        no_chips = _gke()
        del no_chips["params"]["tpu_chips"]
        self.assertEqual(tpu_slots.hardware_key(no_chips),
                         f"tpu7x|2x2x1|4|{IMAGE}")
        # The topology is the whole Job, however it splits into pods.
        for chips in (4, 2):
            self.assertEqual(tpu_slots.hardware_key(_gke(chips=chips)),
                             tpu_slots.hardware_key(no_chips))
        # A v6e 4x4 is four pods of 4 chips: a 16-chip Job, not a 4-chip one.
        self.assertEqual(
            tpu_slots.hardware_key(
                _gke(accelerator="v6e", topology="4x4", chips=4)),
            f"v6e|4x4|16|{IMAGE}")
        no_topology = _gke(topology="", chips=8)
        self.assertEqual(tpu_slots.chips_per_job(no_topology["params"]), "8")
        self.assertIsNone(tpu_slots.hardware_key(_gke(image="")))
        vm = {"backend": "gce_tpu_vm"}
        self.assertIsNone(
            tpu_slots.hardware_key(vm, {
                "accelerator": "none",
                "topology": "none"
            }))
        key = tpu_slots.hardware_key(vm, {
            "accelerator": "v6e",
            "topology": "2x2",
            "chips": 4
        })
        self.assertEqual(key, "v6e|2x2|4|-")
        self.assertEqual(tpu_slots.Hardware.parse(key).chips, "4")
        self.assertIsNone(tpu_slots.Hardware.parse("a|b"))

    def test_capability_pool_backend_hardware_key_and_slots(self):
        profile = {
            "backend": "ext_batch",
            "params": {
                "slots": 2,
                "image": IMAGE
            }
        }
        out = tpu_slots.open_slots(
            self.path,
            {"ext": profile},
            backend_capabilities={"ext_batch": {
                "slot_mode": "pool"
            }},
            profile_hardware={"ext": f"tpu7x|2x2|4|{IMAGE}"},
        )
        self.assertEqual(sorted(self.state()["resources"]), ["ext-1", "ext-2"])
        self.assertEqual(out["parallel"], 2)
        self.assertEqual(self.state()["resources"]["ext-1"]["hardware"],
                         f"tpu7x|2x2|4|{IMAGE}")
        self.assertEqual(self.state()["resources"]["ext-1"]["backend"],
                         "ext_batch")


class TestClaim(SlotCase):

    def test_claims_take_free_slots_and_refuse_what_is_held(self):
        self.open()
        first = tpu_slots.claim(self.path, "sweep:a")
        self.assertEqual(tpu_slots.claim(self.path, "sweep:a"), first)
        self.assertNotEqual(
            tpu_slots.claim(self.path, "sweep:b")["resource"],
            first["resource"])
        with self.assertRaises(tpu_slots.Refused):
            tpu_slots.claim(self.path, "sweep:c", resource=first["resource"])
        with self.assertRaises(tpu_slots.NeedsInput):
            tpu_slots.claim(self.path, "sweep:c", resource="nope")
        # gke-1 and here are held: claim v6e-b by profile, then v6e-a.
        self.assertEqual(
            tpu_slots.claim(self.path, "sweep:c", profile="v6e-b")["resource"],
            "v6e-b")
        self.assertEqual(
            tpu_slots.claim(self.path, "sweep:d")["resource"], "v6e-a")
        with self.assertRaises(tpu_slots.Refused):
            tpu_slots.claim(self.path, "sweep:e")
        with self.assertRaises(tpu_slots.NeedsInput):
            tpu_slots.claim(pathlib.Path(self.tmp.name) / "none.json", "x")

    def test_release_and_set_job_belong_to_the_holder(self):
        self.open()
        name = tpu_slots.claim(self.path, "sweep:a", ttl=900)["resource"]
        tpu_slots.set_job(self.path, name, "sweep:a", "job-1")
        self.assertEqual(self.state()["resources"][name]["job_id"], "job-1")
        with self.assertRaises(tpu_slots.Refused):
            tpu_slots.set_job(self.path, name, "sweep:b", "job-2")
        self.assertFalse(
            tpu_slots.release(self.path, name, "sweep:b")["released"])
        self.assertTrue(
            tpu_slots.release(self.path, name, "sweep:a")["released"])
        self.assertIsNone(self.state()["resources"][name]["job"])
        self.assertNotIn("ttl_s", self.state()["resources"][name])

    def test_most_available_takes_the_kind_with_room_for_the_most(self):
        self.open({
            "a": _gke(),
            "big": _gke(slots=2),
            "v6e": _gke("tpu-v6e-slice", "2x4", chips=8, slots=2),
        })
        # tpu7x: 1 + 2 slots -> room for 3; v6e 2. Its profile with the most.
        got = tpu_slots.claim(self.path, "leader", most_available=True)
        self.assertEqual((got["hardware"], got["profile"]),
                         (f"tpu7x|2x2x1|4|{IMAGE}", "big"))
        self.assertEqual(got["free_like_this"], 2)
        follower = tpu_slots.claim(self.path, "f1", hardware=got["hardware"])
        self.assertEqual(follower["hardware"], got["hardware"])
        self.path.unlink()
        self.open({"gke": {"backend": "gke_job", "params": {"slots": 2}}})
        # No slot has a hardware key, so this can never succeed: fail at
        # once rather than make a waiting claim wait for nothing.
        with self.assertRaises(tpu_slots.Refused) as refused:
            tpu_slots.claim(self.path, "leader", most_available=True)
        self.assertNotIsInstance(refused.exception, tpu_slots.Busy)

    def test_a_backend_filter_leaves_other_backends_slots_alone(self):

        def v7x_seen(_):
            return {
                "accelerator": "tpu7x",
                "topology": "2x2x1",
                "chips": 4,
            }

        self.open(
            {
                "a-pod": {
                    "backend": "gke_pod",
                    "params": {}
                },
                "gke": _gke(),
            },
            seen=v7x_seen)
        only_gke = ("gke_job", )
        # Unfiltered, the pod wins the tie: its key, with no image, sorts first.
        first = tpu_slots.claim(self.path, "any", most_available=True)
        self.assertEqual((first["profile"], first["backend"]),
                         ("a-pod", "gke_pod"))
        tpu_slots.release(self.path, first["resource"])
        got = tpu_slots.claim(self.path,
                              "sweep:s1",
                              most_available=True,
                              backends=only_gke)
        self.assertEqual((got["profile"], got["backend"]), ("gke", "gke_job"))
        # The other backend's slot is free, and still not this claim's.
        for how in ({}, {"resource": "a-pod"}, {"profile": "a-pod"}):
            with self.subTest(how=how):
                with self.assertRaises(tpu_slots.Refused) as refused:
                    tpu_slots.claim(self.path,
                                    "sweep:s2",
                                    backends=only_gke,
                                    **how)
                self.assertIn("backend 'gke_job'", str(refused.exception))
        # An empty backend filter fails closed.
        with self.assertRaises(tpu_slots.Refused) as empty_refused:
            tpu_slots.claim(self.path, "sweep:empty", backends=())
        self.assertIn("backend '<none>'", str(empty_refused.exception))
        # A slot missing `backend` fails closed under an explicit backend
        # filter, while an unfiltered claim still takes it.
        state = self.state()
        for entry in state["resources"].values():
            del entry["backend"]
        self.path.write_text(json.dumps(state), encoding="utf-8")
        with self.assertRaises(tpu_slots.Refused):
            tpu_slots.claim(self.path, "sweep:s2", backends=only_gke)
        self.assertEqual(
            tpu_slots.claim(self.path, "sweep:s2")["resource"], "a-pod")
        # `free_like_this` counts only free slots on allowed backends, even
        # when another backend shares the same hardware key.
        self.path.unlink()
        self.open(
            {
                "a-pod": {
                    "backend": "gke_pod",
                    "params": {
                        "image": IMAGE
                    }
                },
                "gke": _gke(),
            },
            seen=v7x_seen)
        filtered = tpu_slots.claim(self.path, "sweep:s1", backends=only_gke)
        self.assertEqual((filtered["profile"], filtered["free_like_this"]),
                         ("gke", 0))
        tpu_slots.release(self.path, filtered["resource"])
        unfiltered = tpu_slots.claim(self.path, "any:s1", profile="gke")
        self.assertEqual(unfiltered["free_like_this"], 1)

    def test_a_waiting_claim_takes_the_slot_a_holder_releases(self):
        self.open({"vm": PROFILES["v6e-a"]})
        tpu_slots.claim(self.path, "sibling")
        now = [0.0]
        slept = []

        def sleep(seconds):
            slept.append(seconds)
            now[0] += seconds
            if len(slept) == 2:
                # The sibling's job ends while the claim waits.
                tpu_slots.release(self.path, "vm", "sibling")

        got = tpu_slots.claim_waiting(self.path,
                                      "writer",
                                      60,
                                      poll=10,
                                      sleep=sleep,
                                      clock=lambda: now[0])
        self.assertEqual((got["resource"], slept), ("vm", [10, 10]))
        self.assertEqual(self.state()["resources"]["vm"]["job"], "writer")

    def test_a_waiting_claim_gives_up_after_its_wait(self):
        self.open({"vm": PROFILES["v6e-a"]})
        tpu_slots.claim(self.path, "sibling")
        now = [0.0]
        slept = []

        def sleep(seconds):
            slept.append(seconds)
            now[0] += seconds

        with self.assertRaises(tpu_slots.Busy):
            tpu_slots.claim_waiting(self.path,
                                    "writer",
                                    25,
                                    poll=10,
                                    sleep=sleep,
                                    clock=lambda: now[0])
        # The last look lands on the deadline, never past it.
        self.assertEqual(slept, [10, 10, 5])
        # No wait is the plain claim: refused at once.
        with self.assertRaises(tpu_slots.Busy):
            tpu_slots.claim_waiting(self.path, "writer", 0, sleep=sleep)
        self.assertEqual(len(slept), 3)

    def test_a_claim_that_can_never_fit_is_not_waited_out(self):
        self.open({"vm": PROFILES["v6e-a"], "gke": _gke()})

        def sleep(_):
            raise AssertionError("waited for a slot that cannot fit")

        with self.assertRaises(tpu_slots.Refused) as refused:
            tpu_slots.claim_waiting(self.path,
                                    "writer",
                                    60,
                                    sleep=sleep,
                                    resource="vm",
                                    backends=("gke_job", ))
        self.assertNotIsInstance(refused.exception, tpu_slots.Busy)
        # A hardware key no slot has fails at once too, even with every slot
        # held, instead of waiting for a slot that will never match.
        tpu_slots.claim(self.path, "a")
        tpu_slots.claim(self.path, "b")
        with self.assertRaises(tpu_slots.Refused) as refused:
            tpu_slots.claim_waiting(self.path,
                                    "writer",
                                    60,
                                    sleep=sleep,
                                    hardware="nope")
        self.assertNotIsInstance(refused.exception, tpu_slots.Busy)

    def test_reap_frees_an_ended_job_after_the_grace_period(self):
        self.open({"vm": PROFILES["v6e-a"], "gke": _gke()})
        # Two crashed holders: one job has ended, the other still runs.
        for holder, job_id in (("crashed", "job-done"), ("live", "job-run")):
            name = tpu_slots.claim(self.path, holder)["resource"]
            tpu_slots.set_job(self.path, name, holder, job_id)

        def job_ended(job_id, _profile):
            return job_id == "job-done"

        grace = tpu_slots.ENDED_GRACE_SECONDS
        # The first look only notes the job ended; the slot is freed once the
        # grace period has passed.
        self.assertEqual(tpu_slots.reap(self.path, job_ended, lambda: 0), [])
        self.assertEqual(
            tpu_slots.reap(self.path, job_ended, lambda: grace - 1), [])
        freed = tpu_slots.reap(self.path, job_ended, lambda: grace)
        self.assertEqual(len(freed), 1)
        entry = self.state()["resources"][freed[0]]
        self.assertIsNone(entry["job"])
        self.assertNotIn("ended_seen", entry)
        self.assertIn("live",
                      {e["job"]
                       for e in self.state()["resources"].values()})

    def test_a_relaunch_on_the_same_slot_is_not_reaped(self):
        self.open({"vm": PROFILES["v6e-a"]})
        tpu_slots.claim(self.path, "serve")
        tpu_slots.set_job(self.path, "vm", "serve", "job-1")
        ended = {"job-1"}
        tpu_slots.reap(self.path, lambda j, _: j in ended, lambda: 0)
        # The holder cancels job-1 and relaunches on its slot within the grace.
        tpu_slots.set_job(self.path, "vm", "serve", "job-2")
        # Even once job-2 ends too, it gets its own grace period.
        ended.add("job-2")
        self.assertEqual(
            tpu_slots.reap(self.path, lambda j, _: j in ended, lambda: 1e6),
            [])
        self.assertEqual(self.state()["resources"]["vm"]["job"], "serve")

    def test_reap_frees_a_claim_with_no_job_after_its_ttl(self):
        self.open({"vm": PROFILES["v6e-a"], "gke": _gke()})
        tpu_slots.claim(self.path, "crashed", resource="vm", ttl=900)
        # No TTL: a claim held without a job, like onboarding's, is kept.
        tpu_slots.claim(self.path, "onboarding", resource="gke-1")
        since = tpu_slots._epoch(self.state()["resources"]["vm"]["since"])

        def job_ended(*_):
            raise AssertionError("no job to look up")

        self.assertEqual(
            tpu_slots.reap(self.path, job_ended, lambda: since + 899), [])
        self.assertEqual(
            tpu_slots.reap(self.path, job_ended, lambda: since + 900), ["vm"])
        resources = self.state()["resources"]
        self.assertNotIn("ttl_s", resources["vm"])
        self.assertEqual(resources["gke-1"]["job"], "onboarding")

    def test_a_waiting_claim_takes_a_slot_reaping_frees(self):
        self.open({"vm": PROFILES["v6e-a"]})
        tpu_slots.claim(self.path, "crashed")
        tpu_slots.set_job(self.path, "vm", "crashed", "job-1")
        state = self.state()
        state["resources"]["vm"]["ended_seen"] = 0  # long past the grace
        self.path.write_text(json.dumps(state), encoding="utf-8")

        def sleep(_):
            raise AssertionError("waited although a slot could be freed")

        got = tpu_slots.claim_waiting(self.path,
                                      "writer",
                                      60,
                                      sleep=sleep,
                                      job_ended=lambda *_: True)
        self.assertEqual(self.state()["resources"][got["resource"]]["job"],
                         "writer")

    def test_reap_skips_a_slot_that_changed_hands(self):
        self.open({"vm": PROFILES["v6e-a"]})
        tpu_slots.claim(self.path, "crashed")
        tpu_slots.set_job(self.path, "vm", "crashed", "job-1")

        def job_ended(_job_id, _profile):
            # The holder releases and another claims while status is read.
            tpu_slots.release(self.path, "vm", "crashed")
            tpu_slots.claim(self.path, "next")
            return True

        self.assertEqual(tpu_slots.reap(self.path, job_ended), [])
        self.assertEqual(self.state()["resources"]["vm"]["job"], "next")

    def test_concurrent_claims_never_share_a_slot(self):
        self.open({**PROFILES, "gke": _gke(slots=4)})
        slots = len(self.state()["resources"])
        ctx = multiprocessing.get_context("spawn")
        out = ctx.Queue()
        workers = [
            ctx.Process(target=_claim_in_process,
                        args=(str(self.path), f"sweep:{i}", out))
            for i in range(slots + 3)
        ]
        for w in workers:
            w.start()
        for w in workers:
            w.join(60)
        taken = [g for g in (out.get(timeout=10) for _ in workers) if g]
        self.assertEqual((len(taken), len(set(taken))), (slots, slots))
        held = {e["job"] for e in self.state()["resources"].values()}
        self.assertEqual(len(held), slots)


class TestCli(SlotCase):

    def test_job_ended_reads_compute_job_status(self):
        ended = tpu_slots.read_job_ended("rt", "pkg", "run-1")
        cases = (
            (0, '{"status": "FAILED"}', True),
            (0, '{"status": "RUNNING"}', False),
            (1, '{"status": "COMPLETED"}', False),
            (0, "not json", False),
        )
        for rc, stdout, want in cases:
            with self.subTest(rc=rc, stdout=stdout):
                done = unittest.mock.Mock(returncode=rc, stdout=stdout)
                with unittest.mock.patch.object(tpu_slots.subprocess,
                                                "run",
                                                return_value=done) as run:
                    self.assertEqual(ended("job-1", "gke"), want)
                self.assertEqual(run.call_args.args[0], [
                    "rt", "compute", "job", "status", "--job-id", "job-1",
                    "--json", "--profile", "gke", "--package", "pkg",
                    "--run-id", "run-1"
                ])

    def test_a_quoted_runtime_gets_its_tilde_expanded(self):
        argv = tpu_slots._argv("python3 ~/pkg/framework/runtime.py")
        self.assertEqual(argv[1],
                         os.path.expanduser("~/pkg/framework/runtime.py"))

    def test_state_path_and_exit_codes(self):
        with unittest.mock.patch.dict("os.environ",
                                      {"TPU_AGENT_SUITE_HOME": "/h"},
                                      clear=True):
            self.assertEqual(
                tpu_slots.state_path("20260101T000000Z-0123456789ab"),
                pathlib.Path(
                    "/h/runs/20260101T000000Z-0123456789ab/parallel.json"))
            for bad in (None, "../../etc"):
                with self.assertRaises(tpu_slots.NeedsInput):
                    tpu_slots.state_path(bad)
        argv = ["claim", "--holder", "a", "--state", str(self.path)]
        with unittest.mock.patch("sys.stdout", new=io.StringIO()):
            self.assertEqual(tpu_slots.main(argv), tpu_slots.EXIT_NEEDS_INPUT)
        # With --runtime, a claim that finds no file writes it from the
        # session's profiles first.
        with unittest.mock.patch.object(
                tpu_slots, "read_config",
                return_value={"profiles": {"v6e-a": PROFILES["v6e-a"]}}), \
                unittest.mock.patch.object(
                    tpu_slots, "read_inspect",
                    return_value=lambda _: None), \
                unittest.mock.patch("sys.stdout", new=io.StringIO()) as out:
            self.assertEqual(tpu_slots.main(argv + ["--runtime", "rt"]),
                             tpu_slots.EXIT_OK)
        self.assertEqual(json.loads(out.getvalue())["resource"], "v6e-a")
        argv[2] = "b"
        with unittest.mock.patch("sys.stdout", new=io.StringIO()):
            self.assertEqual(tpu_slots.main(argv), tpu_slots.EXIT_REFUSED)

    def test_backend_narrows_a_claim_and_repeats_to_allow_several(self):
        self.open({"vm": PROFILES["v6e-a"], "gke": _gke()})

        def claim(holder, *backends):
            argv = ["claim", "--holder", holder, "--state", str(self.path)]
            for backend in backends:
                argv += ["--backend", backend]
            with unittest.mock.patch("sys.stdout", new=io.StringIO()) as out:
                code = tpu_slots.main(argv)
            return code, json.loads(out.getvalue()).get("resource")

        self.assertEqual(claim("a", "gke_job"), (tpu_slots.EXIT_OK, "gke-1"))
        # The VM's slot is free, but it is not a gke_job one.
        self.assertEqual(claim("b", "gke_job"), (tpu_slots.EXIT_REFUSED, None))
        self.assertEqual(claim("b", "gke_job", "gce_tpu_vm"),
                         (tpu_slots.EXIT_OK, "vm"))

    def test_claim_with_runtime_fills_missing_hardware_lazily(self):
        """An initial claim skips unrelated stateful inspect; later claims backfill."""
        profiles = {
            "gke": _gke(),
            "vm": PROFILES["v6e-a"],
            "pod": {
                "backend": "gke_pod",
                "params": {}
            },
        }
        inspected: list[str] = []

        def inspect(name):
            inspected.append(name)
            return {"accelerator": "v6e", "topology": "2x2", "chips": 4}

        def run_claim(holder, *extra):
            argv = [
                "claim", "--holder", holder, *extra, "--runtime", "rt",
                "--state",
                str(self.path)
            ]
            with unittest.mock.patch("sys.stdout", new=io.StringIO()) as out:
                rc = tpu_slots.main(argv)
            return rc, json.loads(out.getvalue())

        read_config = unittest.mock.Mock(return_value={"profiles": profiles})
        with (
                unittest.mock.patch.object(tpu_slots, "read_config",
                                           read_config),
                unittest.mock.patch.object(tpu_slots,
                                           "read_inspect",
                                           return_value=inspect),
        ):
            # Initial --backend gke_job claim creates parallel.json without
            # inspecting stateful profiles; repeated/targeted gke claims skip
            # both read_config and inspect.
            rc, got = run_claim("s1", "--backend", "gke_job")
            self.assertEqual((rc, got["resource"], inspected),
                             (tpu_slots.EXIT_OK, "gke-1", []))
            self.assertEqual(read_config.call_count, 1)
            self.assertIsNone(self.state()["resources"]["vm"]["hardware"])
            self.assertIsNone(self.state()["resources"]["pod"]["hardware"])

            for flags in (("--backend", "gke_job"), ("--profile", "gke"),
                          ("--resource", "gke-1")):
                self.assertEqual(run_claim("s1", *flags)[0], tpu_slots.EXIT_OK)
            self.assertEqual((read_config.call_count, inspected), (1, []))

            # Claiming gce_tpu_vm lazily inspects only "vm" (not "pod"),
            # preserving existing claims, and does not re-inspect on repeat.
            rc, got = run_claim("vm1", "--backend", "gce_tpu_vm",
                                "--most-available")
            self.assertEqual((rc, got["resource"], got["hardware"], inspected),
                             (tpu_slots.EXIT_OK, "vm", "v6e|2x2|4|-", ["vm"]))
            self.assertIsNone(self.state()["resources"]["pod"]["hardware"])
            self.assertEqual(self.state()["resources"]["gke-1"]["job"], "s1")
            self.assertEqual(self.state()["parallel"], 3)

            self.assertEqual(
                run_claim("vm1", "--backend", "gce_tpu_vm")[0],
                tpu_slots.EXIT_OK)
            self.assertEqual(inspected, ["vm"])

    def test_show_filters_by_backend_without_changing_state(self):
        self.open({
            "vm": PROFILES["v6e-a"],
            "pod": {
                "backend": "gke_pod",
                "params": {}
            },
            "gke": _gke(),
        })
        before = self.state()

        def run_show(*backends):
            argv = ["show", "--state", str(self.path)]
            for backend in backends:
                argv += ["--backend", backend]
            with unittest.mock.patch("sys.stdout", new=io.StringIO()) as out:
                code = tpu_slots.main(argv)
            return code, json.loads(out.getvalue())["session"]

        code, all_slots = run_show()
        self.assertEqual(
            (code, all_slots["parallel"], sorted(all_slots["resources"])),
            (tpu_slots.EXIT_OK, 3, ["gke-1", "pod", "vm"]))
        code, only_gke = run_show("gke_job")
        self.assertEqual(
            (code, only_gke["parallel"], sorted(only_gke["resources"])),
            (tpu_slots.EXIT_OK, 1, ["gke-1"]))
        code, multi = run_show("gke_job", "gke_pod")
        self.assertEqual((code, multi["parallel"], sorted(multi["resources"])),
                         (tpu_slots.EXIT_OK, 2, ["gke-1", "pod"]))
        self.assertEqual(self.state(), before)
        # Missing `backend` fails closed under --backend, while unfiltered show
        # still lists the slot.
        state = self.state()
        del state["resources"]["gke-1"]["backend"]
        self.path.write_text(json.dumps(state), encoding="utf-8")
        code, only_gke = run_show("gke_job")
        self.assertEqual((code, only_gke["parallel"], only_gke["resources"]),
                         (tpu_slots.EXIT_OK, 0, {}))
        code, all_slots = run_show()
        self.assertIn("gke-1", all_slots["resources"])

    def test_the_run_defaults_to_the_workspaces_active_run(self):
        """Agents pass no --run-id, so none is copied by hand."""
        root = pathlib.Path(self.tmp.name)
        marker = root / ".tpu-agent-suite" / "current_run_id"
        marker.parent.mkdir()
        marker.write_text("20260101T000000Z-0123456789ab\n", encoding="utf-8")
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(root)
        with unittest.mock.patch.dict("os.environ",
                                      {"TPU_AGENT_SUITE_HOME": str(root)},
                                      clear=True), \
                unittest.mock.patch.object(tpu_slots, "show",
                                           return_value={}) as show, \
                unittest.mock.patch("sys.stdout", new=io.StringIO()):
            self.assertEqual(tpu_slots.main(["show"]), tpu_slots.EXIT_OK)
        show.assert_called_once_with(
            root / "runs" / "20260101T000000Z-0123456789ab" / "parallel.json",
            backends=None)

    def test_capability_driven_slots_without_extension(self):
        """`slot_mode` capabilities select pool/vm slots and skip None backends."""
        cfg = {
            "profiles": {
                "batch-a": {
                    "backend": "custom_batch",
                    "params": {
                        "slots": 2,
                        "image": IMAGE
                    },
                },
                "vm-a": {
                    "backend": "custom_vm",
                    "params": {},
                },
                "local-a": {
                    "backend": "custom_local",
                    "params": {},
                },
            },
            "backend_capabilities": {
                "custom_batch": {
                    "slot_mode": "pool",
                },
                "custom_vm": {
                    "slot_mode": "single",
                },
                "custom_local": {
                    "slot_mode": None,
                },
            },
            "profile_hardware": {
                "batch-a": f"tpu7x|2x2x1|4|{IMAGE}",
            },
        }
        inspected: list[str] = []

        def fake_inspect(profile_name: str):
            inspected.append(profile_name)
            return {"accelerator": "v6e", "topology": "2x2", "chips": 4}

        argv = [
            "claim", "--holder", "pallas:g01:01", "--profile", "batch-a",
            "--state",
            str(self.path), "--runtime", "rt"
        ]
        with unittest.mock.patch.object(tpu_slots, "read_config",
                                        return_value=cfg), \
                unittest.mock.patch.object(tpu_slots, "read_inspect",
                                           return_value=fake_inspect), \
                unittest.mock.patch("sys.stdout", new=io.StringIO()) as out:
            self.assertEqual(tpu_slots.main(argv), tpu_slots.EXIT_OK)
            got = json.loads(out.getvalue())
            self.assertEqual(got["resource"], "batch-a-1")
            self.assertEqual(got["profile"], "batch-a")
            self.assertEqual(got["hardware"], f"tpu7x|2x2x1|4|{IMAGE}")
            self.assertEqual(got["free_like_this"], 1)
            # Claiming pool profile batch-a does not eagerly inspect vm-a.
            self.assertEqual(inspected, [])
            state = json.loads(self.path.read_text(encoding="utf-8"))
            self.assertEqual(sorted(state["resources"]),
                             ["batch-a-1", "batch-a-2", "vm-a"])
            self.assertIsNone(state["resources"]["vm-a"]["hardware"])

            # Claiming vm-a lazily inspects it using backend_capabilities.
            vm_argv = [
                "claim", "--holder", "vm-holder", "--profile", "vm-a",
                "--state",
                str(self.path), "--runtime", "rt"
            ]
            with unittest.mock.patch("sys.stdout",
                                     new=io.StringIO()) as vm_out:
                self.assertEqual(tpu_slots.main(vm_argv), tpu_slots.EXIT_OK)
            vm_got = json.loads(vm_out.getvalue())
            self.assertEqual(vm_got["resource"], "vm-a")
            self.assertEqual(vm_got["hardware"], "v6e|2x2|4|-")
            self.assertEqual(inspected, ["vm-a"])
            state = json.loads(self.path.read_text(encoding="utf-8"))
            self.assertEqual(state["resources"]["vm-a"]["hardware"],
                             "v6e|2x2|4|-")


class TestRoleLanesAndWait(SlotCase):

    def test_role_serving_caps_unkeyed_ranking_and_backend_summary(self):

        def claim(h, **kw):
            return tpu_slots.claim(self.path, h, **kw)

        # 1/2/3 slots: serving caps at max(1, n-1); code takes the reserve.
        for slots, cap in ((1, 1), (2, 1), (3, 2)):
            with self.subTest(slots=slots):
                self.path.unlink(missing_ok=True)
                self.open({"gke": _gke(slots=slots)})
                for i in range(cap):
                    self.assertEqual(
                        claim(f"s{i}", role="serving")["role"], "serving")
                with self.assertRaises(tpu_slots.Busy) as ctx:
                    claim("s-over", role="serving")
                self.assertEqual(ctx.exception.details["holders"],
                                 [f"s{i}" for i in range(cap)])
                if slots >= 2:
                    self.assertEqual(ctx.exception.details["lane"], "serving")
                    with self.assertRaises(tpu_slots.Busy):
                        claim("s-res", resource=f"gke-{slots}", role="serving")
                    self.assertEqual(
                        claim("c1", role="code")["resource"], f"gke-{slots}")
                tpu_slots.release(self.path, "gke-1", "s0")
                self.assertIsNone(claim("u1")["role"])
                self.assertNotIn("role", self.state()["resources"]["gke-1"])
        with self.assertRaises(ValueError):
            claim("bad", role="invalid")

        # Unkeyed slots (hardware=None) scope caps per profile, not globally:
        # two single-slot VMs each get cap 1 (global cap would be 2 - 1 = 1).
        self.path.unlink()
        self.open({"vm-a": PROFILES["v6e-a"], "vm-b": PROFILES["v6e-b"]})
        self.assertEqual(
            tpu_slots.show(self.path)["hardware"]["unknown"]["free_serving"],
            2)
        self.assertEqual(
            claim("sa", profile="vm-a", role="serving")["resource"], "vm-a")
        self.assertEqual(
            tpu_slots.show(self.path)["hardware"]["unknown"]["free_serving"],
            1)
        self.assertEqual(
            claim("sb", profile="vm-b", role="serving")["resource"], "vm-b")
        unk = tpu_slots.show(self.path)["hardware"]["unknown"]
        self.assertEqual((unk["free"], unk["free_serving"]), (0, 0))

        # A 2-slot unkeyed profile reserves 1 slot for code, and only its own
        # holder appears in Busy details (not serving holders on other profiles).
        self.path.unlink()
        pool = {"backend": "gke_job", "params": {"slots": 2}}
        self.open({"vm-a": PROFILES["v6e-a"], "pool": pool})
        claim("sa", profile="vm-a", role="serving")
        self.assertEqual(
            claim("p1", profile="pool", role="serving")["resource"], "pool-1")
        with self.assertRaises(tpu_slots.Busy) as ctx:
            claim("p2", profile="pool", role="serving")
        self.assertEqual(
            (ctx.exception.details["lane"], ctx.exception.details["holders"]),
            ("serving", ["p1"]))
        unk = tpu_slots.show(self.path)["hardware"]["unknown"]
        self.assertEqual((unk["free"], unk["free_serving"]), (1, 0))

        # Asymmetric min(free, serving_room): 4-slot a-acc with 3 code holders
        # (free=1, room=3 -> min=1) vs 3-slot free b-acc (free=3, room=2 -> 2).
        a_key, b_key = f"a-acc|2x2|4|{IMAGE}", f"b-acc|2x2|4|{IMAGE}"
        self.path.unlink()
        self.open({
            "a": _gke("a-acc", "2x2", chips=4, slots=4),
            "b": _gke("b-acc", "2x2", chips=4, slots=3)
        })
        for i in range(3):
            claim(f"c{i}", hardware=a_key, role="code")
        self.assertEqual(
            claim("s-asym", most_available=True, role="serving")["hardware"],
            b_key)

        # Equal free slots (2 each): serving prefers room=2 over alphabetical a.
        self.path.unlink()
        self.open({
            "a": _gke("a-acc", "2x2", chips=4, slots=3),
            "b": _gke("b-acc", "2x2", chips=4, slots=3)
        })
        claim("a-s", hardware=a_key, role="serving")
        claim("b-c", hardware=b_key, role="code")
        u = claim("u1", most_available=True)
        self.assertEqual(u["hardware"], a_key)
        tpu_slots.release(self.path, u["resource"], "u1")
        self.assertEqual(
            claim("s1", most_available=True, role="serving")["hardware"],
            b_key)

        # show --backend computes free_serving over the full hardware key.
        self.path.unlink()
        pod = {"backend": "gke_pod", "params": {"image": IMAGE}}
        v7x = {"accelerator": "tpu7x", "topology": "2x2x1", "chips": 4}
        self.open({"pod": pod, "gke": _gke(slots=1)}, seen=lambda _: v7x)
        key = f"tpu7x|2x2x1|4|{IMAGE}"
        claim("pod-s", backends=("gke_pod", ), role="serving")
        hw = tpu_slots.show(self.path, backends=("gke_job", ))["hardware"][key]
        self.assertEqual((hw["free"], hw["free_serving"]), (1, 0))
        with self.assertRaises(tpu_slots.Busy) as ctx:
            claim("gke-s", backends=("gke_job", ), role="serving")
        self.assertEqual(ctx.exception.details["holders"], ["pod-s"])

    def test_claim_waiting_stop_event_payload_and_validation(self):
        self.open({"gke": _gke(slots=1)})
        tpu_slots.claim(self.path, "h1")
        now = [0.0]
        with self.assertRaises(tpu_slots.Busy) as ctx:
            tpu_slots.claim_waiting(
                self.path,
                "w",
                10,
                poll=5,
                sleep=lambda s: now.__setitem__(0, now[0] + s),
                clock=lambda: now[0])
        p = ctx.exception.payload()
        self.assertEqual(
            (p["status"], p["reason"], p["holders"], p["waited_s"]),
            ("refused", tpu_slots.SLOT_BUSY, ["h1"], 10.0))

        # Pre-set and mid-poll stop_event wake immediately with reason=stopped.
        for pre_set in (True, False):
            ev = threading.Event()
            if pre_set:
                ev.set()
            else:
                threading.Timer(0.03, ev.set).start()
            t0 = time.monotonic()
            with self.assertRaises(tpu_slots.Refused) as st:
                tpu_slots.claim_waiting(self.path,
                                        "w",
                                        30,
                                        poll=10,
                                        stop_event=ev)
            self.assertLess(time.monotonic() - t0, 2.0)
            self.assertNotIsInstance(st.exception, tpu_slots.Busy)
            self.assertEqual(
                (st.exception.reason, st.exception.details["stopped"]),
                ("stopped", True))

        nan, inf = float("nan"), float("inf")
        for wait, poll in ((-1, 1), (nan, 1), (inf, 1), (1, 0), (1, -1),
                           (1, nan), (1, inf)):
            with self.subTest(wait=wait, poll=poll), \
                    self.assertRaises(ValueError):
                tpu_slots.claim_waiting(self.path, "w", wait, poll=poll)

    def test_cli_role_wait_refusal_payload_and_arg_validation(self):
        self.open({"gke": _gke(slots=2)})

        def run(*argv):
            with unittest.mock.patch("sys.stdout", new=io.StringIO()) as out:
                rc = tpu_slots.main([*argv, "--state", str(self.path)])
            return rc, json.loads(out.getvalue())

        rc, got = run("claim", "--holder", "s1", "--role", "serving")
        self.assertEqual((rc, got["role"]), (tpu_slots.EXIT_OK, "serving"))
        rc, body = run("claim", "--holder", "s2", "--role", "serving",
                       "--wait", "0.02", "--poll-seconds", "0.01")
        self.assertEqual(
            (rc, body["reason"], body["lane"], body["holders"]),
            (tpu_slots.EXIT_REFUSED, tpu_slots.SLOT_BUSY, "serving", ["s1"]))
        self.assertIn("waited_s", body)
        self.assertEqual(
            run("claim", "--holder", "s2", "--hardware", "x")[1]["reason"],
            tpu_slots.NO_FIT)
        self.assertEqual(
            run("set-job", "--resource", "gke-1", "--holder", "no", "--job-id",
                "j1")[1]["reason"], tpu_slots.NOT_HELD)

        for bad in ("--wait -1", "--wait nan", "--wait inf",
                    "--wait-seconds 1", "--poll-seconds 0",
                    "--poll-seconds nan", "--poll-seconds inf"):
            with self.subTest(bad=bad), \
                    unittest.mock.patch("sys.stderr", new=io.StringIO()), \
                    self.assertRaises(SystemExit) as ex:
                tpu_slots.parse_args(["claim", "--holder", "x", *bad.split()])
            self.assertEqual(ex.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
