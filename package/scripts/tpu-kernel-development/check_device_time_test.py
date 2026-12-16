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
"""The harness-vs-production check compares device time with device time.

The run this exists for timed an empty kernel call for 135 minutes: every
length was zero, so the kernel did no work, and nothing compared the harness
with production's 24.4 us per call. These tests pin the verdicts, how a
harness op is tied to the served call (shapes, then name), and that nothing
but a device time tpu-diagnostics read from a trace is ever compared with
`per_call_us`.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(__file__))

import check_device_time  # noqa: E402

LABEL = "decode / RPAd-nhs-p128-b8-q1-k768.15"
OPERANDS = ["s32[]", "s32[256]", "bf16[8,16,4,2,128]{4,3,2,1,0}"]
OUTPUTS = ["bf16[8,16,4,2,128]{4,3,2,1,0}"]


def _row(name, per_call_us, operands=None, outputs=None):
    row = {
        "trace_name": name,
        "per_call_us": per_call_us,
        "source_tool": "get_hlo_stats",
        "fusion": None,
        "fused_with": [],
    }
    if operands is not None:
        row["call_shapes"] = {"operands": operands, "outputs": outputs or []}
    return row


def _result(rows, label="config0", status="reported"):
    return {
        "status":
        status,
        "summary":
        "read the harness captures",
        "run_id":
        "20261015T000000Z-000000000000",
        "traces": [{
            "path": "/work/harness_check/config0/tensorboard",
            "label": label,
            "captured": False,
            "hot_ops": rows,
        }],
    }


def _case(per_call_us=24.4, label=LABEL, operands=OPERANDS, outputs=OUTPUTS):
    return {
        "label": label,
        "call_shapes": {
            "operands": operands,
            "outputs": outputs
        },
        "per_call_us": per_call_us,
    }


class KernelNameTest(unittest.TestCase):

    def test_the_label_names_the_kernel_after_its_phase(self):
        self.assertEqual(check_device_time.kernel_name(LABEL),
                         "RPAd-nhs-p128-b8-q1-k768")
        self.assertEqual(
            check_device_time.kernel_name(
                "prefill / RPA-HD_64-bq_128-bkvp_16-p_256"),
            "RPA-HD_64-bq_128-bkvp_16-p_256")

    def test_instance_suffixes_are_dropped_on_both_sides(self):
        for name in ("RPAd-nhs-p128-b8-q1-k768", "RPAd-nhs-p128-b8-q1-k768.1",
                     "RPAd-nhs-p128-b8-q1-k768.15.2"):
            with self.subTest(name=name):
                self.assertEqual(check_device_time.kernel_name(name),
                                 "RPAd-nhs-p128-b8-q1-k768")

    def test_a_different_block_variant_is_a_different_kernel(self):
        self.assertNotEqual(
            check_device_time.kernel_name("RPA-HD_64-bq_16-bkvp_16-p_256"),
            check_device_time.kernel_name("RPA-HD_64-bq_128-bkvp_16-p_256"))


class CheckTest(unittest.TestCase):

    def _check(self, rows, per_call_us=24.4, band=1.5, case=None):
        return check_device_time.check(_result(rows), case
                                       or _case(per_call_us), 0, 0, "config0",
                                       band)

    def test_close_to_production_is_a_match(self):
        record = self._check([
            _row("RPAd-nhs-p128-b8-q1-k768", 22.0, OPERANDS, OUTPUTS),
            _row("copy.3", 1.0, ["bf16[8]"], ["bf16[8]"]),
        ])
        self.assertEqual(record["verdict"], "match")
        self.assertEqual(record["harness_device_us"], 22.0)
        self.assertEqual(record["ratio"], round(22.0 / 24.4, 3))
        self.assertEqual(record["op"], "RPAd-nhs-p128-b8-q1-k768")
        self.assertEqual(record["matched_by"], "shapes")

    def test_shapes_match_however_the_harness_named_the_kernel(self):
        """A jax-compiled kernel can carry a different name; shapes tie it."""
        record = self._check(
            [_row("ragged_paged_attention.4", 23.0, OPERANDS, OUTPUTS)])
        self.assertEqual(record["verdict"], "match")
        self.assertEqual(record["matched_by"], "shapes")

    # One ragged-attention call launches three kernels on the same buffers,
    # measured on a TPU (RPAv3, Llama-3.1-70B mixed batch).
    RPA = {
        "RPAp-p_16-bq_128_64-bkv_1024_512.1": 969.1776,
        "RPAd-p_16-bq_1_1-bkv_4096_4096.1": 382.2522,
        "RPAm-p_16-bq_128_64-bkv_1024_512.1": 220.225,
    }

    def _rpa_rows(self, times=None):
        return [
            _row(name, us, OPERANDS, OUTPUTS)
            for name, us in (times or self.RPA).items()
        ]

    def test_same_shape_kernels_are_told_apart_by_name(self):
        """A harness identical to production matches every case at 1.0."""
        for name, us in self.RPA.items():
            with self.subTest(case=name):
                record = self._check(self._rpa_rows(),
                                     case=_case(us, label=f"mixed / {name}"))
                self.assertEqual(record["verdict"], "match")
                self.assertEqual(record["ratio"], 1.0)
                self.assertEqual(record["op"], name)
                self.assertEqual(record["matched_by"], "shapes")

    def test_a_kernel_compiled_with_other_blocks_is_matched_by_family(self):
        """Other inputs can pick other block sizes: same kernel, new name."""
        rows = self._rpa_rows({
            "RPAp-p_16-bq_64_64-bkv_512_512.1": 900.0,
            "RPAd-p_16-bq_1_1-bkv_2048_2048.1": 380.0,
            "RPAm-p_16-bq_64_64-bkv_512_512.1": 210.0,
        })
        record = self._check(
            rows,
            case=_case(382.2522,
                       label="mixed / RPAd-p_16-bq_1_1-bkv_4096_4096.1"))
        self.assertEqual(record["op"], "RPAd-p_16-bq_1_1-bkv_2048_2048.1")
        self.assertEqual(record["harness_device_us"], 380.0)
        self.assertEqual(record["verdict"], "match")

    def test_same_shape_kernels_are_never_averaged(self):
        """None named like the served kernel: no pick, and no mean either.

        The mean of the three read a harness identical to production as
        0.54x for prefill and 2.38x for mixed.
        """
        record = self._check(self._rpa_rows(),
                             case=_case(
                                 382.2522,
                                 label="decode / ragged_paged_attention.3"))
        self.assertEqual(record["verdict"], "not_comparable")
        self.assertEqual(sorted(record["op"]), sorted(self.RPA))
        self.assertIsNone(record["harness_device_us"])
        self.assertIsNone(record["ratio"])
        self.assertIn("RPAd, RPAm, RPAp", record["detail"])
        self.assertIn("not averaged", record["detail"])

    # A TPU trace as tpu-diagnostics reports it: every row has call_shapes,
    # copies and fusions included, and `hlo_op` says what each row is.
    def _tpu_row(self, name, per_call_us, hlo_op, operands, outputs):
        row = _row(name, per_call_us, operands, outputs)
        row["hlo_op"] = hlo_op
        return row

    def test_on_a_tpu_trace_only_a_custom_call_is_the_kernel(self):
        """A fusion with the served call's shapes is not the kernel."""
        record = self._check([
            self._tpu_row("pad_maximum_fusion", 14.2, "loop fusion", OPERANDS,
                          OUTPUTS),
            self._tpu_row("ragged_paged_attention.4", 23.0, "custom-call",
                          OPERANDS, OUTPUTS),
            self._tpu_row("copy.9", 191.8, "data formatting", ["bf16[8]"],
                          ["bf16[8]"]),
        ])
        self.assertEqual(record["op"], "ragged_paged_attention.4")
        self.assertEqual(record["harness_device_us"], 23.0)
        self.assertEqual(record["verdict"], "match")

    def test_a_plain_jax_base_on_a_tpu_trace_is_not_comparable(self):
        """Fusions carry call_shapes too; that does not make one a kernel."""
        record = self._check([
            self._tpu_row("fusion.1", 30.0, "loop fusion", OPERANDS, OUTPUTS),
            self._tpu_row("copy.3", 12.5, "data formatting", ["bf16[8]"],
                          ["bf16[8]"]),
        ])
        self.assertEqual(record["verdict"], "not_comparable")
        self.assertIn("compiles to no custom call", record["detail"])
        self.assertEqual(record["harness_total_us"], 42.5)

    def test_hlo_op_spellings_of_a_custom_call(self):
        for hlo_op, expected in (("custom-call", True), ("custom-call.3",
                                                         True),
                                 ("Custom Call", True), ("custom_call", True),
                                 ("loop fusion", False), ("copy", False)):
            with self.subTest(hlo_op=hlo_op):
                self.assertIs(
                    check_device_time.is_custom_call({
                        "hlo_op": hlo_op,
                        "call_shapes": {
                            "operands": OPERANDS,
                            "outputs": OUTPUTS
                        }
                    }), expected)

    def test_a_name_match_without_recorded_shapes_is_unknown_not_differ(self):
        """No shapes on one side is not a difference, and costs no repair."""
        harness_none = _row("RPAd-nhs-p128-b8-q1-k768.1", 23.0)
        harness_none["hlo_op"] = "custom-call"
        served_none = _case()
        del served_none["call_shapes"]
        for rows, case in (([harness_none], None), ([
                _row("RPAd-nhs-p128-b8-q1-k768.1", 23.0, ["bf16[1]"],
                     ["bf16[1]"])
        ], served_none)):
            with self.subTest(case=case is None):
                record = self._check(rows, case=case)
                self.assertEqual(record["matched_by"], "name")
                self.assertIsNone(record["shapes_match"])
                self.assertEqual(record["verdict"], "match")
                self.assertIn("Shapes not compared", record["detail"])
                self.assertNotIn("does not have the served call's shapes",
                                 record["detail"])

    def test_layouts_are_not_compared(self):
        """get_inputs() cannot set a layout, so only dtype and dims count."""
        bare = [s.split("{")[0] for s in OPERANDS]
        record = self._check([_row("k", 23.0, bare, ["bf16[8,16,4,2,128]"])])
        self.assertEqual(record["matched_by"], "shapes")

    def test_the_name_is_the_fallback_and_says_the_shapes_differ(self):
        """The profiled config is not the served call: the record says so."""
        record = self._check([
            _row("RPAd-nhs-p128-b8-q1-k768.2", 22.0, ["bf16[1]"], ["bf16[1]"])
        ])
        self.assertEqual(record["matched_by"], "name")
        self.assertFalse(record["shapes_match"])
        self.assertEqual(record["verdict"], "match")
        self.assertIn("does not have the served call's shapes",
                      record["detail"])
        self.assertIn("harness (bf16[1]) -> (bf16[1])", record["detail"])

    def test_a_shape_match_proves_the_config_is_the_served_call(self):
        record = self._check([_row("k", 22.0, OPERANDS, OUTPUTS)])
        self.assertTrue(record["shapes_match"])
        self.assertEqual(record["detail"], "")

    def test_a_custom_call_is_known_by_its_hlo_op_too(self):
        row = _row("RPAd-nhs-p128-b8-q1-k768.1", 23.0)
        row["hlo_op"] = "custom-call.3"
        record = self._check([row])
        self.assertEqual(record["matched_by"], "name")
        self.assertEqual(record["verdict"], "match")
        self.assertIsNone(record["shapes_match"])

    def test_a_fusion_named_like_the_kernel_is_not_the_kernel(self):
        row = _row("RPAd-nhs-p128-b8-q1-k768", 23.0)
        row["hlo_op"] = "fusion.2"
        record = self._check([row, _row("other", 9.0, ["f32[4]"], [])])
        self.assertEqual(record["verdict"], "not_comparable")

    def test_a_plain_jax_base_is_not_comparable_with_a_total(self):
        """No custom call: a different implementation, never judged."""
        rows = []
        for name, us in (("fusion.1", 30.0), ("fusion.2", 12.5)):
            row = _row(name, us)
            row["hlo_op"] = name
            rows.append(row)
        record = self._check(rows)
        self.assertEqual(record["verdict"], "not_comparable")
        self.assertEqual(record["harness_total_us"], 42.5)
        self.assertIsNone(record["ratio"])
        self.assertIn("compiles to no custom call", record["detail"])

    def test_an_empty_call_is_too_fast(self):
        """The run this exists for: zero lengths, a kernel with no work."""
        record = self._check([_row("k", 3.1, OPERANDS, OUTPUTS)])
        self.assertEqual(record["verdict"], "too_fast")
        self.assertIn("less work than production", record["detail"])

    def test_every_slot_full_is_too_slow(self):
        record = self._check([_row("k", 120.0, OPERANDS, OUTPUTS)])
        self.assertEqual(record["verdict"], "too_slow")
        self.assertIn("more work than production", record["detail"])

    def test_every_gap_is_reported_never_a_stop(self):
        """The band is uncalibrated: a gap of any size is flagged only."""
        for us in (50.0, 10.0, 3.1, 120.0):
            with self.subTest(us=us):
                record = self._check([_row("k", us, OPERANDS, OUTPUTS)])
                self.assertIn(record["verdict"], ("too_fast", "too_slow"))
                self.assertIn("does not stop the run", record["detail"])
                self.assertNotIn("stop_band", record)

    def test_the_band_edges_are_inclusive(self):
        for us, verdict in ((36.0, "match"), (36.5, "too_slow"),
                            (16.0, "match"), (15.5, "too_fast")):
            with self.subTest(us=us):
                self.assertEqual(
                    self._check([_row("k", us, OPERANDS, OUTPUTS)],
                                per_call_us=24.0)["verdict"], verdict)

    def test_two_call_sites_are_averaged(self):
        record = self._check([
            _row("k.1", 20.0, OPERANDS, OUTPUTS),
            _row("k.2", 28.0, OPERANDS, OUTPUTS),
        ])
        self.assertEqual(record["harness_device_us"], 24.0)
        self.assertEqual(record["op"], ["k.1", "k.2"])

    def test_a_missing_kernel_is_not_comparable_and_lists_what_ran(self):
        record = self._check([_row("other-kernel", 30.0, ["f32[4]"], [])])
        self.assertEqual(record["verdict"], "not_comparable")
        self.assertIsNone(record["ratio"])
        self.assertIn("other-kernel", record["detail"])

    def test_a_tool_string_for_the_time_is_unmeasured(self):
        record = self._check([_row("k", "N/A", OPERANDS, OUTPUTS)])
        self.assertEqual(record["verdict"], "unmeasured")
        self.assertIn("'N/A'", record["detail"])

    def test_a_numeric_string_from_the_tool_is_a_time(self):
        record = self._check([_row("k", "23.5", OPERANDS, OUTPUTS)])
        self.assertEqual(record["verdict"], "match")

    def test_no_reading_is_unmeasured_never_a_wall_clock_fallback(self):
        """BASE_TIME_CASE is wall-clock time; it must never stand in."""
        for result, why in (
            (_result([], status="failed"), "'failed'"),
            (_result([_row("k", 22.0, OPERANDS, OUTPUTS)],
                     label="config1"), "no trace labelled 'config0'"),
            (_result([]), "lists no hot_ops"),
        ):
            with self.subTest(why=why):
                record = check_device_time.check(result, _case(), 0, 0,
                                                 "config0")
                self.assertEqual(record["verdict"], "unmeasured")
                self.assertIsNone(record["harness_device_us"])
                self.assertIn(why, record["detail"])

    def test_no_production_number_is_no_reference(self):
        for value in (None, "N/A", "", 0, float("nan")):
            with self.subTest(value=value):
                case = _case(value)
                if value is None:
                    del case["per_call_us"]
                record = self._check([_row("k", 1.0, OPERANDS, OUTPUTS)],
                                     case=case)
                self.assertEqual(record["verdict"], "no_reference")

    def test_a_numeric_string_is_a_production_number(self):
        """The schema allows `per_call_us` as a string, as the tool printed."""
        record = self._check([_row("k", 24.0, OPERANDS, OUTPUTS)],
                             case=_case("24.4"))
        self.assertEqual(record["verdict"], "match")
        self.assertEqual(record["production_us"], 24.4)


class MainTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.result_json = os.path.join(self.tmp.name, "profiling_result.json")
        self.state = os.path.join(self.tmp.name, "state.json")
        self.out = os.path.join(self.tmp.name, "check", "case0.json")
        with open(self.state, "w") as handle:
            json.dump({"served_calls": {"cases": [_case()]}}, handle)

    def _main(self, *extra, result=None):
        with open(self.result_json, "w") as handle:
            json.dump(result or _result([_row("k", 3.0, OPERANDS, OUTPUTS)]),
                      handle)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = check_device_time.main([
                self.result_json, "--state", self.state, "--case", "0",
                "--config", "0", "--trace-label", "config0", "--out", self.out,
                *extra
            ])
        return code, out.getvalue()

    def test_prints_the_verdict_and_writes_the_record(self):
        code, stdout = self._main()
        self.assertEqual(code, 0)
        self.assertIn("VERDICT: too_fast", stdout)
        self.assertIn("MATCHED_BY: shapes", stdout)
        self.assertIn("SHAPES: match", stdout)
        self.assertIn("HARNESS_DEVICE_US: 3.0", stdout)
        self.assertIn("PRODUCTION_US: 24.4", stdout)
        with open(self.out) as handle:
            record = json.load(handle)
        self.assertEqual(record["verdict"], "too_fast")
        self.assertEqual(record["label"], LABEL)

    def test_a_wider_band_is_honoured(self):
        _, stdout = self._main("--band", "10")
        self.assertIn("VERDICT: match", stdout)

    def test_there_is_no_stop_band(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self._main("--stop-band", "4")

    def test_prints_when_the_shapes_differ(self):
        _, stdout = self._main(result=_result([
            _row("RPAd-nhs-p128-b8-q1-k768", 23.0, ["bf16[1]"], ["bf16[1]"])
        ]))
        self.assertIn("SHAPES: differ: served (s32[], s32[256]", stdout)
        self.assertIn("harness (bf16[1]) -> (bf16[1])", stdout)

    def test_prints_unknown_when_the_harness_recorded_no_shapes(self):
        row = _row("RPAd-nhs-p128-b8-q1-k768", 23.0)
        row["hlo_op"] = "custom-call"
        _, stdout = self._main(result=_result([row]))
        self.assertIn("SHAPES: unknown: served (s32[], s32[256]", stdout)
        self.assertIn("harness none recorded", stdout)
        self.assertNotIn("SHAPES: differ", stdout)

    def test_cases_checked_on_one_config_share_its_trace(self):
        """One capture of a config records every kernel it launches."""
        rpa = CheckTest.RPA
        with open(self.state, "w") as handle:
            json.dump(
                {
                    "served_calls": {
                        "cases": [
                            _case(us, label=f"mixed / {name}")
                            for name, us in rpa.items()
                        ]
                    }
                }, handle)
        rows = [_row(name, us, OPERANDS, OUTPUTS) for name, us in rpa.items()]
        for index, name in enumerate(rpa):
            with self.subTest(case=index):
                with open(self.result_json, "w") as handle:
                    json.dump(_result(rows), handle)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    code = check_device_time.main([
                        self.result_json, "--state", self.state, "--case",
                        str(index), "--config", "0", "--trace-label",
                        "config0", "--out", self.out
                    ])
                self.assertEqual(code, 0)
                self.assertIn("VERDICT: match", out.getvalue())
                self.assertIn(f"OP: {name}", out.getvalue())
                self.assertIn("RATIO: 1.0", out.getvalue())

    def test_unusable_inputs_exit_2(self):
        for band in ("1.0", "nan", "inf"):
            with self.subTest(band=band):
                code, stdout = self._main("--band", band)
                self.assertEqual(code, 2)
                self.assertIn("--band must be a finite number", stdout)
        code, stdout = self._main(result={"traces": []})
        self.assertEqual(code, 2)
        self.assertIn("no `status` field", stdout)
        with open(self.state, "w") as handle:
            json.dump({"served_calls": None}, handle)
        code, stdout = self._main()
        self.assertEqual(code, 2)
        self.assertIn("has no case 0", stdout)


if __name__ == "__main__":
    unittest.main()
