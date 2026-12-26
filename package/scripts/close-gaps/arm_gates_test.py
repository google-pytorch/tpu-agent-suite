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
"""Unit tests for the arm_preflight / arm_verdict serving hill-climb gates and CLIs."""

import contextlib
import dataclasses
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

_PARENT_DIR = os.path.dirname(os.path.abspath(__file__))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)
# serving_analysis (detector IDs, serving limits) lives in the sibling
# tpu-sharding family.
_SHARDING_DIR = os.path.join(os.path.dirname(_PARENT_DIR), "tpu-sharding")
if _SHARDING_DIR not in sys.path:
    sys.path.append(_SHARDING_DIR)

# pylint: disable=g-import-not-at-top,wrong-import-position
from arm_preflight import cli as preflight_cli  # noqa: E402
from arm_preflight import code_gap  # noqa: E402
from arm_preflight import code_limits  # noqa: E402
from arm_preflight import kv_replay  # noqa: E402
from arm_preflight import legs  # noqa: E402
from arm_preflight import model_plugins  # noqa: E402
from arm_preflight import ports  # noqa: E402
from arm_preflight import predictor  # noqa: E402
from arm_preflight import preflight  # noqa: E402
from arm_preflight import trace_roofline  # noqa: E402
from arm_verdict import cli as verdict_cli  # noqa: E402
from arm_verdict import early_verdict  # noqa: E402
from arm_verdict import ledger  # noqa: E402
from arm_verdict import lessons  # noqa: E402
from arm_verdict import metrics  # noqa: E402
from arm_verdict import microbench  # noqa: E402
from arm_verdict import run_history  # noqa: E402
from arm_verdict import verify  # noqa: E402


def _git_has_ref_format() -> bool:
    """Whether this git accepts `git init --ref-format` (git >= 2.45)."""
    with tempfile.TemporaryDirectory() as d:
        return subprocess.run(["git", "init", "-q", "--ref-format=files", d],
                              capture_output=True,
                              check=False).returncode == 0


# Plain `git init` already writes files refs on git < 2.45.
_REF_FORMAT_FILES = ["--ref-format=files"] if _git_has_ref_format() else []
_NEEDS_REF_FORMAT = unittest.skipUnless(
    _git_has_ref_format(), "git init --ref-format needs git >= 2.45")

_VERDICT_COMMANDS = frozenset(
    {"early-verdict", "verify", "noise", "diagnose-failure", "microbench"})


class hillclimb_cli:  # pylint: disable=invalid-name
    """Dispatches a subcommand to the CLI that now owns it."""

    @staticmethod
    def main(argv):
        cli = verdict_cli if argv and argv[
            0] in _VERDICT_COMMANDS else preflight_cli
        return cli.main(argv)

    _knob_map = staticmethod(preflight_cli._knob_map)


# Arbitrary rates for the arithmetic only: they are not prices or measurements.
_TEST_CHIP_HOUR_USD = 2.0
_TEST_VPU_RATE = 5.0

SAMPLE_AIPERF_BASELINE = """
│ Realtime Telemetry │
│ Profiling 120/500 │ 24.0% │ 00:10:30 │ 00:33:00 │
│ Requests │ 0.20 │ 0.19 │ 0.21 │ 0.20 │ 0.22 │ 0.23 │
│ Output   │ 400.0 │ 390.0 │ 410.0 │ 405.0 │ 420.0 │ 430.0 │
│ Total    │ 3200.0 │ 3100.0 │ 3300.0 │ 3250.0 │ 3400.0 │ 3500.0 │
│ TTFT     │ 850.0 │ 800.0 │ 900.0 │ 820.0 │ 1200.0 │ 1500.0 │
│ ITL      │ 24.0 │ 22.0 │ 26.0 │ 23.5 │ 28.0 │ 31.0 │
"""

SAMPLE_AIPERF_LOSER = """
│ Realtime Telemetry │
│ Profiling 90/500 │ 18.0% │ 00:10:30 │ 00:47:00 │
│ Requests │ 0.15 │ 0.14 │ 0.16 │ 0.15 │ 0.17 │ 0.18 │
│ Output   │ 300.0 │ 290.0 │ 310.0 │ 305.0 │ 320.0 │ 330.0 │
│ Total    │ 2406.4 │ 2300.0 │ 2500.0 │ 2420.0 │ 2550.0 │ 2600.0 │
│ TTFT     │ 1450.0 │ 1300.0 │ 1600.0 │ 1400.0 │ 2100.0 │ 2600.0 │
│ ITL      │ 32.0 │ 30.0 │ 35.0 │ 31.5 │ 39.0 │ 45.0 │
"""

SAMPLE_SERVER_METRICS_CSV = """endpoint_url,metric_name,avg,p50,p75,p90,max
http://prefill-0:8081/metrics,vllm:num_requests_waiting,0.05,0.0,0.0,0.0,1.0
http://prefill-0:8081/metrics,vllm:num_requests_running,0.28,0.0,1.0,1.0,1.0
http://decode-0:8082/metrics,vllm:num_requests_waiting,4.2,4.0,6.0,8.0,12.0
http://decode-0:8082/metrics,vllm:num_requests_running,15.8,16.0,16.0,16.0,16.0
"""

SAMPLE_ENVS_SOURCE = '''
environment_variables = {
    # Master switch for fused MoE kernel path.
    "ENABLE_FUSED_MOE_KERNEL": lambda: os.getenv("ENABLE_FUSED_MOE_KERNEL", "0") == "1",
    # Requires ENABLE_FUSED_MOE_KERNEL=1. Active for <= 64 tokens; allocates extra HBM buffer.
    "FUSED_MOE_FAST_SUBCHANNEL": lambda: os.getenv("FUSED_MOE_FAST_SUBCHANNEL", "0") == "1",
    # Hudson EP-only decode optimization; requires EP mode.
    "MOE_HUDSON_EP_OPT": lambda: os.getenv("MOE_HUDSON_EP_OPT", "0") == "1",
}
'''

SAMPLE_KERNEL_SOURCE = """
ROW_BUCKETS = (16, 32, 64)
MAX_DECODE_TOKENS = int(os.environ.get("MAX_DECODE_TOKENS", "128"))

def run_kernel(num_tokens: int) -> bool:
    if num_tokens > 64:
        return False
    return num_tokens in ROW_BUCKETS
"""


def _run_cli(argv: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = hillclimb_cli.main(argv)
    return rc, buf.getvalue()


class MetricsAndHistoryTest(unittest.TestCase):

    def test_mtok_per_usd_and_compare_runs(self):
        val = metrics.mtok_per_usd(400.0, _TEST_CHIP_HOUR_USD)
        expected = (400.0 * 3600.0 / 1e6) / _TEST_CHIP_HOUR_USD
        self.assertAlmostEqual(val, expected, places=5)
        with self.assertRaises(ValueError):
            metrics.mtok_per_usd(400.0, 0.0)

        b = metrics.ServingMetrics(
            run_id="base",
            token_throughput_per_chip=320.0,
            p90_interactivity_tok_s=28.0,
            mean_ttft_ms=900.0,
            median_itl_ms=25.0,
        )
        c = metrics.ServingMetrics(
            run_id="cand",
            token_throughput_per_chip=360.0,
            p90_interactivity_tok_s=31.0,
            mean_ttft_ms=810.0,
            median_itl_ms=22.0,
        )
        delta = metrics.compare_runs(b, c)
        self.assertAlmostEqual(delta.tok_s_chip_pct_change, 12.5)
        self.assertEqual(delta.mtok_per_usd_pct_change,
                         delta.tok_s_chip_pct_change)
        self.assertIsNone(delta.baseline_mtok_per_usd)
        self.assertGreater(delta.p90_interactivity_pct_change, 10.0)
        # A chip-hour rate adds absolute Mtok/$ and leaves every delta alone.
        priced = metrics.compare_runs(b, c, _TEST_CHIP_HOUR_USD)
        self.assertEqual(priced.tok_s_chip_pct_change,
                         delta.tok_s_chip_pct_change)
        assert priced.baseline_mtok_per_usd is not None
        assert priced.candidate_mtok_per_usd is not None
        self.assertAlmostEqual(
            priced.candidate_mtok_per_usd / priced.baseline_mtok_per_usd,
            360.0 / 320.0)

    def test_strict_per_concurrency_noise_estimate(self):
        rows = [
            {
                "run_id": "rep-c32-a",
                "recipe": "glm5_1p1d",
                "status": "SUCCEEDED",
                "knobs": {
                    "DECODE_BATCH_CAP": "16",
                    "CLIENT_CONCURRENCIES": "32"
                },
                "metrics": {
                    "token_throughput_per_chip": 300.0,
                    "concurrency": 32
                },
            },
            {
                "run_id": "rep-c32-b",
                "recipe": "glm5_1p1d",
                "status": "SUCCEEDED",
                "knobs": {
                    "DECODE_BATCH_CAP": "16",
                    "CLIENT_CONCURRENCIES": "32",
                    "BENCHMARK_DURATION_SECONDS": "1800",
                },
                "metrics": {
                    "token_throughput_per_chip": 303.0,
                    "concurrency": 32
                },
            },
            {
                "run_id": "rep-c64-a",
                "recipe": "glm5_1p1d",
                "status": "SUCCEEDED",
                "knobs": {
                    "DECODE_BATCH_CAP": "16",
                    "CLIENT_CONCURRENCIES": "64"
                },
                "metrics": {
                    "token_throughput_per_chip": 460.0,
                    "concurrency": 64
                },
            },
            {
                "run_id": "rep-c64-b",
                "recipe": "glm5_1p1d",
                "status": "SUCCEEDED",
                "knobs": {
                    "DECODE_BATCH_CAP": "16",
                    "CLIENT_CONCURRENCIES": "64"
                },
                "metrics": {
                    "token_throughput_per_chip": 464.0,
                    "concurrency": 64
                },
            },
        ]
        lines = [json.dumps(r) for r in rows]
        runs = run_history.load_jsonl(lines)
        est = run_history.noise_estimate(runs, "glm5_1p1d")
        self.assertIsNotNone(est)
        assert est is not None
        self.assertEqual(est.n_groups, 2)
        self.assertLess(est.rel_half_range, 0.02)
        # Pooled sweep SD across c=32 and c=64 is huge (~25%+), proving strict grouping works.
        assert est.pooled_sweep_rel_sd is not None
        self.assertGreater(est.pooled_sweep_rel_sd, 0.20)
        # Scored on tok/s/chip without a rate; Mtok/$ needs one and gives the
        # same relative noise.
        self.assertEqual(runs[0].score, 300.0)
        self.assertIsNone(runs[0].mtok_per_dollar)
        priced = run_history.load_jsonl(lines,
                                        price_usd=_TEST_CHIP_HOUR_USD,
                                        metric=run_history.MTOK_PER_DOLLAR)
        priced_est = run_history.noise_estimate(priced, "glm5_1p1d")
        assert priced_est is not None
        self.assertAlmostEqual(priced_est.rel_half_range, est.rel_half_range)

        matches = run_history.find_baselines(
            "glm5_1p1d",
            {
                "DECODE_BATCH_CAP": "20",
                "CLIENT_CONCURRENCIES": "64"
            },
            runs,
        )
        self.assertTrue(matches)
        self.assertEqual(matches[0].differing_knobs, ("DECODE_BATCH_CAP", ))

        merged, added, updated = run_history.upsert_rows(lines[:2], rows[1:3])
        self.assertEqual(added, 1)
        self.assertEqual(updated, 1)
        self.assertEqual(len(merged), 3)

    def test_prior_outcomes_read_from_close_gaps_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = pathlib.Path(tmp) / "close-gaps" / "run-a"
            (run_dir / "gaps").mkdir(parents=True)
            (run_dir / "ledger.md").write_text(
                "# close-gaps ledger\n\n"
                "- outcome: crash `TPU_MLA_ABSORB_Q_FROM_HEAD=1` (vmem_oom)\n",
                encoding="utf-8",
            )
            (run_dir / "gaps" / "2-decode-dcp.md").write_text(
                "## A/B 1\n"
                "- outcome: not a win `DCP_SIZE=8` (cost_model.json)\n"
                "- outcome: win `DECODE_DCP_SIZE=8` `PREFILL_DCP_SIZE=16`\n"
                "- outcome: not a win (no setting, skipped)\n",
                encoding="utf-8",
            )
            loaded = ledger.read(run_dir / "ledger.md")
            self.assertEqual(ledger.read(run_dir), loaded)
            self.assertEqual(
                [(e.payload["decision"], e.payload["settings"])
                 for e in loaded],
                [
                    ("crash", ["TPU_MLA_ABSORB_Q_FROM_HEAD=1"]),
                    ("not a win", ["DCP_SIZE=8"]),
                    ("win", ["DECODE_DCP_SIZE=8", "PREFILL_DCP_SIZE=16"]),
                ],
            )
            self.assertEqual(loaded[1].payload["run_id"],
                             "gaps/2-decode-dcp.md:2")
            self.assertEqual(
                lessons.flag_verdicts(loaded)["DCP_SIZE"].decision,
                ledger.NOT_A_WIN)

            findings = preflight.check_launch(
                "1p1d_long_context",
                {"DCP_SIZE": "8"},
                ledger_entries=loaded,
            )
            prior = [f for f in findings if f.check == "prior_outcome"]
            self.assertEqual(len(prior), 1)
            self.assertEqual(prior[0].severity, preflight.WARNING)
            self.assertIn("gaps/2-decode-dcp.md:2: not a win",
                          prior[0].message)

            rc, out = _run_cli([
                "preflight",
                "--knob",
                "DCP_SIZE=8",
                "--ledger",
                str(run_dir / "ledger.md"),
                "--ledger",
                str(pathlib.Path(tmp) / "absent" / "ledger.md"),
                "--no-fail-on-error",
                "--json",
            ])
            self.assertEqual(rc, 0)
            by_sev = {(f["check"], f["severity"])
                      for f in json.loads(out)["findings"]}
            self.assertIn(("prior_outcome", "WARNING"), by_sev)
            self.assertIn(("prior_outcome", "INFO"), by_sev)

    def test_verify_mechanism_gate(self):
        before = {
            "meta": {
                "concurrency": 48,
                "num_chips": 16
            },
            "metrics": {
                "token_throughput_per_chip": 310.0,
                "mean_ttft_ms": 950.0,
                "median_itl_ms": 25.0,
            },
        }
        after = {
            "meta": {
                "concurrency": 48,
                "num_chips": 16
            },
            "metrics": {
                "token_throughput_per_chip": 345.0,
                "mean_ttft_ms": 880.0,
                "median_itl_ms": 23.0,
            },
        }
        comp = verify.compare(before, after)
        mech_ok = verify.check_mechanism(
            ["D8"],
            [{
                "detector": "D8",
                "share_pct": 22.0
            }],
            [{
                "detector": "D8",
                "share_pct": 8.0
            }],
        )
        self.assertTrue(mech_ok.confirmed)
        verdict_keep = verify.decide_verdict(comp,
                                             noise_rel=0.015,
                                             mechanism=mech_ok)
        self.assertEqual(verdict_keep.decision, "KEEP")

        mech_bad = verify.check_mechanism(
            ["D8"],
            [{
                "detector": "D8",
                "share_pct": 22.0
            }],
            [{
                "detector": "D8",
                "share_pct": 24.0
            }],
        )
        self.assertFalse(mech_bad.confirmed)
        verdict_unconfirmed = verify.decide_verdict(comp,
                                                    noise_rel=0.015,
                                                    mechanism=mech_bad)
        self.assertNotEqual(verdict_unconfirmed.decision, "KEEP")

        verdict_eval_fail = verify.decide_verdict(comp,
                                                  noise_rel=0.015,
                                                  mechanism=mech_ok,
                                                  eval_drop=0.03)
        self.assertEqual(verdict_eval_fail.decision, "DISCARD")

    def test_verify_resolves_serving_analysis_schema_slugs_and_renumbers(self):
        before_sa = [{
            "detector_id": "D8_kv_head_padding",
            "est_step_fraction_saved": 0.22,
            "evidence": ["kv_heads=1 padded to 8"],
        }]
        after_sa = [{
            "detector_id": "D8_kv_head_padding",
            "est_step_fraction_saved": 0.06,
            "evidence": ["kv_heads=8 aligned"],
        }]
        for target in ("kv_head_padding", "D8", "D8_kv_head_padding"):
            with self.subTest(target=target):
                mech = verify.check_mechanism([target], before_sa, after_sa)
                self.assertTrue(mech.confirmed)
                self.assertEqual(mech.targeted[0].detector,
                                 "D8_kv_head_padding")
                self.assertAlmostEqual(mech.targeted[0].before_pct, 22.0)
                self.assertAlmostEqual(mech.targeted[0].after_pct, 6.0)
                self.assertEqual(mech.targeted[0].before_evidence,
                                 {"items": ["kv_heads=1 padded to 8"]})

        # A run that recorded the same detector under another number (a
        # hypothetical D99 here) still matches by its unique slug.
        before_renum = [{
            "detector_id": "D46_batched_rpa_decode_untunable",
            "est_step_fraction_saved": 0.18,
            "evidence": ["rpa_decode untuned"],
        }]
        after_renum = [{
            "detector_id": "D99_batched_rpa_decode_untunable",
            "est_step_fraction_saved": 0.03,
            "evidence": ["rpa_decode tuned"],
        }]
        for target in ("batched_rpa_decode_untunable",
                       "D46_batched_rpa_decode_untunable",
                       "D99_batched_rpa_decode_untunable"):
            with self.subTest(renumber_target=target):
                mech_renum = verify.check_mechanism([target], before_renum,
                                                    after_renum)
                self.assertTrue(mech_renum.confirmed)
                self.assertEqual(mech_renum.targeted[0].detector,
                                 "D99_batched_rpa_decode_untunable")
                self.assertAlmostEqual(mech_renum.targeted[0].before_pct, 18.0)
                self.assertAlmostEqual(mech_renum.targeted[0].after_pct, 3.0)

        # Ambiguous numeric prefix (multiple D7_* detectors) is not guessed,
        # and generic category names ("attn") stay untouched.
        self.assertEqual(verify.resolve_detector_id("D7"), "D7")
        self.assertEqual(verify.resolve_detector_id("attn"), "attn")

    def test_preflight_live_repo_row_buckets_override_static_fallback(self):
        arm = {
            "DECODE_BATCH_CAP": "20",
            "MTP": "1",
            "MTP_NUM_SPECULATIVE_TOKENS": "3",
            "DECODE_MOE": "tp",
        }
        static_hits = [
            f for f in preflight.check_launch("1p1d_long_context", arm)
            if f.check == "decode_tp_kernel"
        ]
        self.assertEqual(len(static_hits), 1)
        with tempfile.TemporaryDirectory() as tmp:
            kern_dir = pathlib.Path(tmp) / "src" / "vllm_torchtpu" / "kernels"
            kern_dir.mkdir(parents=True)
            (kern_dir / "moe_tp_decode.py").write_text(
                "ROW_BUCKETS = (16, 32, 64, 80)\n", encoding="utf-8")
            extended_hits = [
                f for f in preflight.check_launch(
                    "1p1d_long_context", arm, repo_dir=tmp)
                if f.check == "decode_tp_kernel"
            ]
            self.assertEqual(extended_hits, [])
            above_extended = [
                f for f in preflight.check_launch(
                    "1p1d_long_context",
                    {
                        **arm, "DECODE_BATCH_CAP": "24"
                    },
                    repo_dir=tmp,
                ) if f.check == "decode_tp_kernel"
            ]
            self.assertEqual(len(above_extended), 1)
            self.assertIn("96 tokens", above_extended[0].message)


class DisaggGatesAndReplayTest(unittest.TestCase):

    def test_early_verdict_stops_losing_arm_at_10_5_min(self):
        base_blocks = early_verdict.parse_blocks(SAMPLE_AIPERF_BASELINE)
        lose_blocks = early_verdict.parse_blocks(SAMPLE_AIPERF_LOSER)
        self.assertEqual(len(base_blocks), 1)
        self.assertEqual(base_blocks[0].elapsed_s, 630)
        verdict = early_verdict.assess(lose_blocks, 16, base_blocks, 16)
        self.assertEqual(verdict.status, early_verdict.STOP)
        assert verdict.ratio is not None
        self.assertAlmostEqual(verdict.ratio, 0.752, places=3)
        self.assertIn("stop", early_verdict.render(verdict).lower())

    def test_legs_rejects_prefill_only_arm_when_decode_saturated(self):
        p_loads, d_loads = legs.parse_server_metrics(SAMPLE_SERVER_METRICS_CSV)
        verdict = legs.assess(p_loads, d_loads)
        self.assertEqual(verdict.kind, legs.DECODE_LIMITED)
        warn = legs.warn_off_leg_arm(verdict, ["EXTRA_ENV_PREFILL"])
        self.assertIsNotNone(warn)
        self.assertIsNone(legs.warn_off_leg_arm(verdict, ["EXTRA_ENV_DECODE"]))

    def test_kv_replay_and_lane_saturation(self):
        reqs = [
            kv_replay.ReplayRequest(isl=512,
                                    block_hashes=[101, 102, 103, 104],
                                    osl=256),
            kv_replay.ReplayRequest(
                isl=768, block_hashes=[101, 102, 103, 104, 105, 106], osl=256),
        ]
        cfg = kv_replay.CacheConfig(unit_tokens=64,
                                    units_per_block=2,
                                    gpu_blocks=8,
                                    cpu_blocks=8)
        outcomes = kv_replay.replay(reqs, cfg)
        summary = kv_replay.totals(reqs, outcomes)
        self.assertGreater(summary["hbm_tokens"], 0)
        lanes = kv_replay.lane_saturation(
            client_concurrency=48,
            decode_batch_cap=16,
            throughput_req_s=0.35,
            mean_prefill_s=1.8,
            mean_decode_s=46.0,
            mean_admit_wait_s=4.0,
        )
        self.assertGreater(lanes.decode_fill_ratio, 0.9)
        self.assertAlmostEqual(kv_replay.littles_law_seconds(2.0, 20, 100.0),
                               10.0)

    def test_preflight_catches_symmetric_dcp_row_cap_and_vmem_oom(self):
        with tempfile.TemporaryDirectory() as tmp:
            kdir = pathlib.Path(
                tmp) / "src" / "vllm_torchtpu" / "kernels" / "fused_moe"
            kdir.mkdir(parents=True)
            (kdir / "moe_tp_decode.py").write_text(SAMPLE_KERNEL_SOURCE,
                                                   encoding="utf-8")
            envs_path = pathlib.Path(tmp) / "src" / "vllm_torchtpu" / "envs.py"
            envs_path.write_text(SAMPLE_ENVS_SOURCE, encoding="utf-8")
            p_loads, d_loads = legs.parse_server_metrics(
                SAMPLE_SERVER_METRICS_CSV)
            leg_v = legs.assess(p_loads, d_loads)

            bad_knobs = {
                "DCP_SIZE": "8",
                "DECODE_BATCH_CAP": "20",
                "MTP": "1",
                "MTP_NUM_SPECULATIVE_TOKENS": "3",
                "EXTRA_ENV_DECODE": "FUSED_MOE_FAST_SUBCHANNEL=1",
            }
            findings = preflight.check_launch(
                "1p1d_long_context",
                bad_knobs,
                code_flags=code_gap.parse_env_registry(SAMPLE_ENVS_SOURCE),
                repo_dir=tmp,
                leg_verdict=leg_v,
            )
            checks = {f.check for f in findings}
            self.assertIn("dcp_size_prefill_kv_halved", checks)
            self.assertIn("decode_tp_kernel", checks)
            self.assertIn("gate_off", checks)

            # Pure prefill-only arm is flagged as off_leg when decode is saturated.
            prefill_only_findings = preflight.check_launch(
                "1p1d_long_context",
                {"EXTRA_ENV_PREFILL": "DRAFTER_TP=4"},
                recipe_defaults={},
                repo_dir=tmp,
                leg_verdict=leg_v,
            )
            self.assertIn("off_leg", {f.check for f in prefill_only_findings})

            # Asymmetric P/D DCP with sal indexer or striped layout=1 flags errors.
            asym_bad_layout = {
                "PREFILL_DCP_SIZE": "16",
                "DECODE_DCP_SIZE": "8",
                "INDEXER_KV_CACHE_MODE": "sal",
                "EXTRA_ENV": "TPU_KV_STRIPED_LAYOUT=1",
                "DECODE_BATCH_CAP": "16",
            }
            asym_findings = preflight.check_launch("1p1d_long_context",
                                                   asym_bad_layout,
                                                   repo_dir=tmp)
            asym_checks = {f.check for f in asym_findings}
            self.assertIn("asym_dcp_indexer_layout", asym_checks)
            self.assertIn("asym_dcp_striped_layout", asym_checks)

            # The engine's own spelling, in EXTRA_ENV or as a knob, is read too;
            # leaving the mode unset (engine default sal) is a warning.
            def indexer_severity(knobs):
                return {
                    f.severity
                    for f in preflight.check_launch(
                        "1p1d_long_context", knobs, repo_dir=tmp)
                    if f.check == "asym_dcp_indexer_layout"
                }

            asym = {"PREFILL_DCP_SIZE": "16", "DECODE_DCP_SIZE": "8"}
            self.assertEqual(
                indexer_severity({
                    **asym, "EXTRA_ENV":
                    "VLLM_TPU_INDEXER_KV_CACHE_MODE=sal"
                }), {preflight.ERROR})
            self.assertEqual(
                indexer_severity({
                    **asym, "VLLM_TPU_INDEXER_KV_CACHE_MODE":
                    "has"
                }), set())
            self.assertEqual(indexer_severity(asym), {preflight.WARNING})

            # DECODE_INTERLEAVE unset: the engine default (1) is not a whole
            # packed row, so the arm is blocked; a recipe default of 4 is too.
            asym_ok_layout = {
                "PREFILL_DCP_SIZE": "16",
                "DECODE_DCP_SIZE": "8",
                "INDEXER_KV_CACHE_MODE": "has",
                "EXTRA_ENV": "TPU_KV_STRIPED_LAYOUT=0",
                "DECODE_BATCH_CAP": "16",
            }

            def interleave_flagged(knobs, **kw):
                return "asym_dcp_interleave" in {
                    f.check
                    for f in preflight.check_launch(
                        "1p1d_long_context", knobs, repo_dir=tmp, **kw)
                }

            self.assertTrue(interleave_flagged(asym_ok_layout))
            self.assertTrue(
                interleave_flagged(asym_ok_layout,
                                   recipe_defaults={"DECODE_INTERLEAVE": "4"}))
            self.assertFalse(
                interleave_flagged({
                    **asym_ok_layout, "DECODE_INTERLEAVE": "8"
                }))

            # VMEM absorb_q_head OOM check at DCP >= 16.
            vmem_knobs = {
                "DECODE_DCP_SIZE": "16",
                "EXTRA_ENV_DECODE": "TPU_MLA_ABSORB_Q_FROM_HEAD=1",
            }
            vmem_findings = preflight.check_launch("1p1d_long_context",
                                                   vmem_knobs,
                                                   repo_dir=tmp)
            self.assertIn("vmem_absorb_q_head",
                          {f.check
                           for f in vmem_findings})

            # An inert flag (prerequisite gate off) warns but does not block.
            inert = preflight.check_launch(
                "1p1d_long_context",
                {
                    "DECODE_BATCH_CAP": "16",
                    "EXTRA_ENV_DECODE": "FUSED_MOE_FAST_SUBCHANNEL=1",
                },
                code_flags=code_gap.parse_env_registry(SAMPLE_ENVS_SOURCE),
                repo_dir=tmp,
            )
            self.assertIn(("gate_off", preflight.WARNING),
                          {(f.check, f.severity)
                           for f in inert})
            self.assertFalse(any(f.severity == preflight.ERROR for f in inert))

    def test_decode_tp_kernel_flags_only_steps_above_largest_row_bucket(self):

        def tp_kernel(cap: str) -> list[preflight.Finding]:
            return [
                f for f in preflight.check_launch(
                    "1p1d_long_context",
                    {
                        "DECODE_BATCH_CAP": cap,
                        "MTP": "1",
                        "MTP_NUM_SPECULATIVE_TOKENS": "3",
                        "DECODE_MOE": "tp",
                    },
                ) if f.check == "decode_tp_kernel"
            ]

        self.assertEqual(tp_kernel("12"), [])  # 48 tokens pad into 64.
        self.assertEqual(tp_kernel("16"), [])  # 64 tokens.
        flagged = tp_kernel("20")  # 80 tokens.
        self.assertEqual(len(flagged), 1)
        self.assertIn("80 tokens", flagged[0].message)
        self.assertIn("keep cap <= 16", flagged[0].message)

    def test_legs_config_diffs_against_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            metrics_file = root / "server_metrics.csv"
            metrics_file.write_text(SAMPLE_SERVER_METRICS_CSV,
                                    encoding="utf-8")
            base = {
                "CLIENT_CONCURRENCIES": "48",
                "DCP_SIZE": "16",
                "DECODE_BATCH_CAP": "16",
                "MTP": "1",
                "MTP_NUM_SPECULATIVE_TOKENS": "3",
            }
            base_file = root / "base.json"
            base_file.write_text(json.dumps(base), encoding="utf-8")
            prefill_arm = root / "prefill_arm.json"
            prefill_arm.write_text(json.dumps({
                **base, "EXTRA_ENV_PREFILL":
                "DRAFTER_TP=4"
            }),
                                   encoding="utf-8")
            decode_arm = root / "decode_arm.json"
            decode_arm.write_text(json.dumps({
                **base, "DECODE_DCP_SIZE": "8"
            }),
                                  encoding="utf-8")

            def off_leg(config: pathlib.Path, *extra: str) -> str | None:
                rc, out = _run_cli([
                    "legs", "--server-metrics",
                    str(metrics_file), "--config",
                    str(config), *extra, "--json"
                ])
                self.assertEqual(rc, 0)
                return json.loads(out)["off_leg_warning"]

            warning = off_leg(prefill_arm, "--defaults", str(base_file))
            self.assertIsNotNone(warning)
            self.assertIn("(EXTRA_ENV_PREFILL)", warning or "")
            self.assertIsNone(off_leg(decode_arm, "--defaults",
                                      str(base_file)))
            # Without the baseline every knob counts as changed.
            self.assertIsNone(off_leg(prefill_arm))


class SourceAuditAndMicrobenchTest(unittest.TestCase):

    def test_code_limits_and_microbench_generation_and_verdict(self):
        limits = code_limits.scan_text(SAMPLE_KERNEL_SOURCE,
                                       "moe_tp_decode.py")
        found = code_limits.new_crossings(limits, [80], [64])
        self.assertTrue(any(c.limit.name == "ROW_BUCKETS" for c in found))
        row_crossing = [c for c in found if c.limit.name == "ROW_BUCKETS"][0]
        spec = microbench.spec_from_crossing(row_crossing, base_steps=[64])
        self.assertIn(80, microbench.extended_value(spec, 80))
        script = microbench.render_pytest(spec)
        self.assertIn("ROW_BUCKETS", script)

        result_payload = {
            "device_kind": "TPU v7x",
            "devices": 8,
            "chain_overhead_us": 4.0,
            "kernel": "moe_tp_decode",
            "cases": {
                "80:candidate": {
                    "admitted": True,
                    "per_layer_us": 179.0,
                    "rel_l2": 0.012,
                    "cos": 0.9995,
                    "compile_s": 14.2,
                },
                "80:fallback": {
                    "admitted": True,
                    "per_layer_us": 442.0,
                },
            },
        }
        stdout = "RESULT " + json.dumps(result_payload) + "\n"
        parsed = microbench.parse_result(stdout)
        verdict = microbench.evaluate_result(parsed, steps=[80])
        self.assertTrue(verdict.passed)
        self.assertAlmostEqual(verdict.steps[0].speedup or 0.0,
                               438.0 / 175.0,
                               places=2)

    def test_env_registry_reads_typed_env_bool_entries(self):
        # vllm-torchtpu registers most switches with typed helpers and no
        # `lambda:`; preflight used to call them unknown flags and block the
        # arm (`unknown_env_flag` ERROR for TPU_*).
        src = '''
environment_variables = {
    # Skip padded tokens in the MoE GMM.
    "TPU_MOE_SKIP_PADDED_TOKENS": env_bool("TPU_MOE_SKIP_PADDED_TOKENS"),
    "TPU_MOE_SINGLE_SORT": env_bool("TPU_MOE_SINGLE_SORT", True),
    "TPU_DP_VOCAB_PARALLEL": lambda: env_bool("TPU_DP_VOCAB_PARALLEL", False),
    "TPU_EP_CHUNKS": env_int("TPU_EP_CHUNKS", 4),
    "TPU_PLAN": env_str(
        "TPU_PLAN",
        "v1"),
    "TPU_SPARSE_MLA_CHUNK_TOKENS": env_positive_int_or_none(
        "TPU_SPARSE_MLA_CHUNK_TOKENS"),
    "TPU_MLA_SPARSE_SPLIT_Q": env_bool_or_none("TPU_MLA_SPARSE_SPLIT_Q"),
    "ENABLE_FUSED_MOE_KERNEL": lambda: os.getenv("ENABLE_FUSED_MOE_KERNEL", "0") == "1",
}
'''
        reg = code_gap.parse_env_registry(src)
        self.assertEqual(reg["TPU_MOE_SKIP_PADDED_TOKENS"].default, "0")
        self.assertIn("padded tokens", reg["TPU_MOE_SKIP_PADDED_TOKENS"].doc)
        self.assertEqual(reg["TPU_MOE_SINGLE_SORT"].default, "1")
        self.assertEqual(reg["TPU_DP_VOCAB_PARALLEL"].default, "0")
        self.assertEqual(reg["TPU_EP_CHUNKS"].default, "4")
        self.assertEqual(reg["TPU_PLAN"].default, "v1")
        self.assertIn("TPU_SPARSE_MLA_CHUNK_TOKENS", reg)
        self.assertEqual(reg["TPU_MLA_SPARSE_SPLIT_Q"].default, "0")
        self.assertEqual(reg["ENABLE_FUSED_MOE_KERNEL"].default, "0")
        findings = preflight.check_launch("generic", {
            "TPU_MOE_SKIP_PADDED_TOKENS": "1",
            "TPU_DP_VOCAB_PARALLEL": "1",
            "TPU_SPARSE_MLA_CHUNK_TOKENS": "96",
            "TPU_MLA_SPARSE_SPLIT_Q": "1",
        },
                                          code_flags=reg)
        self.assertNotIn("unknown_env_flag", [f.check for f in findings])
        typo = preflight.check_launch("generic",
                                      {"TPU_MOE_SKIP_PADED_TOKENS": "1"},
                                      code_flags=reg)
        self.assertIn("unknown_env_flag", [f.check for f in typo])

    def test_upstream_vllm_env_read_by_the_served_code_is_not_a_typo(self):
        # VLLM_KV_CACHE_LAYOUT is registered by upstream vLLM (`vllm.envs`),
        # not the served envs.py; the served code reads it from there.
        with tempfile.TemporaryDirectory() as repo:
            pkg = pathlib.Path(repo) / "src" / "vllm_torchtpu"
            pkg.mkdir(parents=True)
            envs_src = ('environment_variables = {\n'
                        '    "TPU_PLAN": env_str("TPU_PLAN", "v1"),\n}\n')
            (pkg / "envs.py").write_text(envs_src, encoding="utf-8")
            (pkg / "attention_backend.py").write_text(
                "import os\nfrom vllm import envs\n"
                "from vllm import envs as vllm_envs\n"
                "HND = vllm_envs.VLLM_KV_CACHE_LAYOUT == 'HND'\n"
                "ALIAS = envs.VLLM_ALIAS_FLAG\n"
                "DIRECT = os.environ.get('TPU_DIRECT_ONLY', '0')\n"
                "INDEXED = os.environ['TPU_INDEXED_ONLY']\n"
                'GETENV = os.getenv("TPU_GETENV_ONLY")\n',
                encoding="utf-8")
            reg = code_gap.parse_env_registry(envs_src)

            findings = {
                f.message.split()[0]: f
                for f in preflight.check_launch(
                    "generic",
                    {
                        "VLLM_KV_CACHE_LAYOUT": "HND",
                        "VLLM_ALIAS_FLAG": "1",
                        "TPU_DIRECT_ONLY": "1",
                        "TPU_INDEXED_ONLY": "1",
                        "TPU_GETENV_ONLY": "1",
                        "VLLM_KV_CACHE_LAYUOT": "HND",
                    },
                    code_flags=reg,
                    repo_dir=repo,
                ) if f.check == "unknown_env_flag"
            }

            expected_path = "src/vllm_torchtpu/attention_backend.py"
            for flag in (
                    "VLLM_KV_CACHE_LAYOUT",
                    "VLLM_ALIAS_FLAG",
                    "TPU_DIRECT_ONLY",
                    "TPU_INDEXED_ONLY",
                    "TPU_GETENV_ONLY",
            ):
                self.assertEqual(findings[flag].severity, preflight.INFO, flag)
                self.assertIn(f"({expected_path})", findings[flag].message,
                              flag)
            self.assertEqual(findings["VLLM_KV_CACHE_LAYUOT"].severity,
                             preflight.ERROR)
        # Without the checkout there is nothing to vouch for the flag.
        no_repo = preflight.check_launch("generic",
                                         {"VLLM_KV_CACHE_LAYOUT": "HND"},
                                         code_flags=reg)
        self.assertEqual([(f.check, f.severity)
                          for f in no_repo if f.check == "unknown_env_flag"],
                         [("unknown_env_flag", preflight.ERROR)])

    def test_env_registry_ignores_parentheses_in_comments(self):
        # `# 1) ...` inside a multi-line typed call used to close the call
        # early, so the default on the next line was lost.
        src = '''
environment_variables = {
    "TPU_PLAN": env_str(
        # 1) the first plan; 2) the second.
        "TPU_PLAN",
        "v2"),
    "TPU_NEXT": env_bool("TPU_NEXT", True),
    "TPU_OLD": lambda: os.getenv(
        # a) the old switch (kept for b).
        "TPU_OLD", "7"),
}
'''
        reg = code_gap.parse_env_registry(src)
        self.assertEqual(reg["TPU_PLAN"].default, "v2")
        self.assertIn("the first plan", reg["TPU_PLAN"].doc)
        self.assertEqual(reg["TPU_NEXT"].default, "1")
        self.assertEqual(reg["TPU_OLD"].default, "7")

    def test_code_gap_ports_and_lessons(self):
        served = code_gap.parse_env_registry(SAMPLE_ENVS_SOURCE)
        upstream_src = SAMPLE_ENVS_SOURCE.replace(
            '"MOE_HUDSON_EP_OPT", "0"',
            '"MOE_HUDSON_EP_OPT", "0")\n    # Extra upstream switch\n    "NEW_MLA_TILE": lambda: os.getenv("NEW_MLA_TILE", "0"',
        )
        upstream = code_gap.parse_env_registry(upstream_src)
        gaps = code_gap.find_gaps(served,
                                  upstream,
                                  arm_env={},
                                  steps=[80],
                                  ep_enabled=False)
        by_name = {g.flag: g for g in gaps}
        self.assertIn("FUSED_MOE_FAST_SUBCHANNEL", by_name)
        self.assertTrue(
            code_gap.hbm_risk(by_name["FUSED_MOE_FAST_SUBCHANNEL"].doc))

        # VMEM OOM must match ahead of generic HBM OOM.
        vmem_diag = lessons.diagnose_log(
            "RESOURCE_EXHAUSTED: Ran out of memory in memory space vmem (68 MiB > 64 MiB)"
        )
        self.assertEqual(vmem_diag.pattern, "vmem_oom")
        hbm_diag = lessons.diagnose_log(
            "RESOURCE_EXHAUSTED: Out of memory allocating 12884901888 bytes in hbm"
        )
        self.assertEqual(hbm_diag.pattern, "hbm_oom")

        heads = ports.parse_ls_remote(
            "aaaaaaaa11111111aaaaaaaa11111111aaaaaaaa\trefs/pull/42/head\n")
        self.assertEqual(len(heads), 1)
        self.assertEqual(heads[0].number, 42)

    def test_code_gap_outside_checkout_fails_with_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc, out = _run_cli(
                    ["code-gap", "--repo", tmp, "--steps", "80", "--json"])
            self.assertEqual(rc, 2)
            self.assertEqual(out, "")
            self.assertIn("not found: pass --repo <vllm-torchtpu checkout>",
                          err.getvalue())


class RooflineAndPredictorTest(unittest.TestCase):

    def test_model_plugins_and_trace_roofline(self):
        for name in ("glm5_mla_moe", "qwen3_5_hybrid_moe", "deepseek_mla_moe"):
            plugin = model_plugins.get_plugin(name)
            self.assertEqual(plugin.hardware.name, "tpu7x")

        csv_trace = ("name,group,ms_per_step,calls_per_step\n"
                     "ragged_all_to_all_gmm_moe,moe,12.4,78\n"
                     "mla_ragged_paged_attention,attn,6.8,78\n"
                     "sparse_core_topk_indexer,indexer,2.1,78\n"
                     "all_reduce_fusion,comm,3.2,78\n")
        records = trace_roofline.parse_tabular_ops(csv_trace)
        self.assertEqual(len(records), 4)
        plugin = model_plugins.get_plugin("glm5_mla_moe")
        ctx = model_plugins.StepContext(batch_reqs=16,
                                        padded_rows=64,
                                        context_tokens=32768)
        report = trace_roofline.analyze_records(records, plugin, ctx)
        self.assertGreater(report.step_ms, 20.0)
        self.assertTrue(report.pack_comparisons)
        self.assertTrue(report.ranked_targets)
        markdown = report.render_markdown()
        self.assertIn("Roofline", markdown)
        # Lever saving shares are hand-set priors, so the report labels every
        # printed saving range as heuristic.
        self.assertIn("hand-set prior share", markdown)
        self.assertEqual(markdown.count("ms/step** (heuristic; up to"),
                         min(5, len(report.ranked_targets)))

    def test_closed_queueing_network_predictor_1p1d_and_single_host(self):
        pd_cfg = predictor.PredictConfig(
            plugin_name="glm5_mla_moe",
            topology="1P1D",
            concurrency=48,
            cap=16,
        )
        pd_res = predictor.predict_serving(pd_cfg)
        self.assertGreater(pd_res.tok_s_chip, 50.0)
        self.assertIsNone(pd_res.mtok_per_usd)
        self.assertGreater(pd_res.p90_interactivity, 5.0)
        priced = predictor.predict_serving(
            dataclasses.replace(pd_cfg, chip_hour_usd=_TEST_CHIP_HOUR_USD))
        self.assertEqual(priced.tok_s_chip, pd_res.tok_s_chip)
        assert priced.mtok_per_usd is not None
        self.assertAlmostEqual(
            priced.mtok_per_usd,
            metrics.mtok_per_usd(pd_res.tok_s_chip, _TEST_CHIP_HOUR_USD))

        faster_pd = predictor.predict_serving(
            predictor.PredictConfig(
                plugin_name="glm5_mla_moe",
                topology="1P1D",
                concurrency=48,
                cap=16,
                step_delta_ms=4.0,
            ))
        self.assertGreater(faster_pd.tok_s_chip, pd_res.tok_s_chip)
        self.assertGreater(faster_pd.p90_interactivity,
                           pd_res.p90_interactivity)

        sh_res = predictor.predict_serving(
            predictor.PredictConfig(
                plugin_name="qwen3_5_hybrid_moe",
                topology="single_host",
                concurrency=32,
                cap=16,
            ))
        self.assertGreater(sh_res.tok_s_chip, 20.0)

    def test_vpu_unpack_rate_is_an_explicit_parameter(self):
        plugin = model_plugins.get_plugin("glm5_mla_moe")
        self.assertIsNone(plugin.hardware.vpu_unpack_gweights_per_ms_per_tc)
        ctx = model_plugins.StepContext(batch_reqs=16,
                                        padded_rows=64,
                                        weight_dtype="w4a8",
                                        moe_mode="tp")

        def moe_roofline(p: model_plugins.ModelPlugin):
            return next(r for r in p.rooflines(ctx).values()
                        if "MoE" in r.buckets)

        unrated = moe_roofline(plugin)
        self.assertTrue(
            any("VPU widen time not included" in w for w in unrated.warnings))
        rated = moe_roofline(
            dataclasses.replace(
                plugin,
                hardware=dataclasses.replace(
                    plugin.hardware,
                    vpu_unpack_gweights_per_ms_per_tc=(_TEST_VPU_RATE))))
        self.assertGreater(rated.compute_floor_ms_per_step,
                           unrated.compute_floor_ms_per_step)
        self.assertFalse(any("not included" in w for w in rated.warnings))


class HillclimbCliAllSubcommandsTest(unittest.TestCase):

    def test_all_13_cli_subcommands_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # Initialize a tiny local git repo so `code-gap` and `ports` exercise git refs too.
            repo = root / "repo"
            (repo / "src" / "vllm_torchtpu" / "kernels").mkdir(parents=True)
            envs_file = repo / "src" / "vllm_torchtpu" / "envs.py"
            envs_file.write_text(SAMPLE_ENVS_SOURCE, encoding="utf-8")
            (repo / "src" / "vllm_torchtpu" / "kernels" /
             "moe_tp_decode.py").write_text(SAMPLE_KERNEL_SOURCE,
                                            encoding="utf-8")
            subprocess.run(["git", "init", "-q", "-b", "main"] +
                           _REF_FORMAT_FILES,
                           cwd=repo,
                           check=True)
            subprocess.run(
                [
                    "git", "config", "user.email",
                    "test@users.noreply.github.com"
                ],
                cwd=repo,
                check=True,
            )
            subprocess.run(["git", "config", "user.name", "Tester"],
                           cwd=repo,
                           check=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "base"],
                           cwd=repo,
                           check=True)
            subprocess.run(["git", "checkout", "-q", "-b", "pr-80-bucket"],
                           cwd=repo,
                           check=True)
            envs_file.write_text(
                SAMPLE_ENVS_SOURCE.replace(
                    "environment_variables = {",
                    'environment_variables = {\n    "EXTEND_TP_MOE_80": lambda: os.getenv("EXTEND_TP_MOE_80", "0") == "1",',
                ),
                encoding="utf-8",
            )
            subprocess.run(
                ["git", "commit", "-q", "-am", "add 80 bucket flag"],
                cwd=repo,
                check=True)
            subprocess.run(["git", "checkout", "-q", "main"],
                           cwd=repo,
                           check=True)

            # 1. preflight
            cfg_file = root / "cand.json"
            cfg_file.write_text(
                json.dumps({
                    "DCP_SIZE": "8",
                    "DECODE_BATCH_CAP": "20"
                }),
                encoding="utf-8",
            )
            rc, out = _run_cli([
                "preflight",
                "--config",
                str(cfg_file),
                "--repo",
                str(repo),
                "--no-fail-on-error",
                "--json",
            ])
            self.assertEqual(rc, 0)
            pre_json = json.loads(out)
            self.assertTrue(
                any(f["check"] == "dcp_size_prefill_kv_halved"
                    for f in pre_json["findings"]))

            # 2. early-verdict
            base_log = root / "base_aiperf.log"
            arm_log = root / "arm_aiperf.log"
            base_log.write_text(SAMPLE_AIPERF_BASELINE, encoding="utf-8")
            arm_log.write_text(SAMPLE_AIPERF_LOSER, encoding="utf-8")
            rc, out = _run_cli([
                "early-verdict",
                "--baseline-log",
                str(base_log),
                "--arm-log",
                str(arm_log),
                "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out)["status"], "stop")

            # 3. legs
            sm_file = root / "server_metrics.csv"
            sm_file.write_text(SAMPLE_SERVER_METRICS_CSV, encoding="utf-8")
            rc, out = _run_cli([
                "legs",
                "--server-metrics",
                str(sm_file),
                "--knob",
                "EXTRA_ENV_PREFILL=DRAFTER_TP=4",
                "--json",
            ])
            self.assertEqual(rc, 0)
            legs_json = json.loads(out)
            self.assertEqual(legs_json["kind"], "decode_limited")
            self.assertTrue(legs_json["off_leg_warning"])

            # 4. kv-replay
            req_file = root / "reqs.jsonl"
            req_file.write_text(
                json.dumps({
                    "isl": 4096,
                    "block_hashes": [1, 2],
                    "osl": 128
                }) + "\n",
                encoding="utf-8",
            )
            rc, out = _run_cli([
                "kv-replay",
                "--requests",
                str(req_file),
                "--throughput-req-s",
                "0.3",
                "--mean-prefill-s",
                "1.5",
                "--mean-decode-s",
                "40.0",
                "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertIn("as_served", json.loads(out)["policies"])

            # 5. code-limits
            rc, out = _run_cli([
                "code-limits",
                "--repo",
                str(repo),
                "--steps",
                "80",
                "--base-steps",
                "64",
                "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(
                any(c["name"] == "ROW_BUCKETS" for c in json.loads(out)))

            # 6. code-gap
            rc, out = _run_cli([
                "code-gap",
                "--repo",
                str(repo),
                "--served-ref",
                "main",
                "--upstream-ref",
                "pr-80-bucket",
                "--steps",
                "80",
                "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(
                any(g["flag"] == "EXTEND_TP_MOE_80" for g in json.loads(out)))

            # 7. ports
            rc, out = _run_cli([
                "ports",
                "--repo",
                str(repo),
                "--served-ref",
                "main",
                "--refs",
                "pr-80-bucket",
                "--steps",
                "80",
                "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(len(json.loads(out)), 1)

            # 8a & 8b. microbench (generate + evaluate)
            mb_out = root / "bench_gen.py"
            rc, _ = _run_cli([
                "microbench",
                "--repo",
                str(repo),
                "--limit-name",
                "ROW_BUCKETS",
                "--steps",
                "80",
                "--base-steps",
                "64",
                "--out",
                str(mb_out),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(mb_out.is_file())

            bench_log = root / "bench_res.log"
            bench_log.write_text(
                "RESULT " + json.dumps({
                    "device_kind": "TPU v7x",
                    "devices": 8,
                    "chain_overhead_us": 3.0,
                    "kernel": "moe_tp_decode",
                    "cases": {
                        "80:candidate": {
                            "admitted": True,
                            "per_layer_us": 178.0,
                            "rel_l2": 0.01,
                            "cos": 0.999,
                        },
                        "80:fallback": {
                            "admitted": True,
                            "per_layer_us": 441.0,
                        },
                    },
                }) + "\n",
                encoding="utf-8",
            )
            rc, out = _run_cli([
                "microbench",
                "--bench-log",
                str(bench_log),
                "--steps",
                "80",
                "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(out)["passed"])

            # 9. roofline
            trace_csv = root / "trace.csv"
            trace_csv.write_text(
                "name,group,ms_per_step,calls_per_step\n"
                "ragged_all_to_all_gmm_moe,moe,11.5,78\n"
                "mla_ragged_paged_attention,attn,6.0,78\n",
                encoding="utf-8",
            )
            rc, out = _run_cli([
                "roofline",
                "--trace",
                str(trace_csv),
                "--plugin",
                "glm5_mla_moe",
                "--batch-reqs",
                "16",
                "--padded-rows",
                "64",
                "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertGreater(json.loads(out)["step_ms"], 15.0)

            # 10. predict
            rc, out = _run_cli([
                "predict",
                "--plugin",
                "glm5_mla_moe",
                "--concurrency",
                "48",
                "--decode-cap",
                "16",
                "--chip-hour-usd",
                str(_TEST_CHIP_HOUR_USD),
                "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertGreater(json.loads(out)["mtok_per_usd"], 0.1)
            rc, out = _run_cli(["predict", "--json"])
            self.assertEqual(rc, 0)
            self.assertIsNone(json.loads(out)["mtok_per_usd"])
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc, _ = _run_cli(["predict", "--chip-hour-usd", "0"])
            self.assertEqual(rc, 2)
            self.assertIn("--chip-hour-usd must be positive", err.getvalue())

            # 11. verify
            b_json = root / "b.json"
            c_json = root / "c.json"
            b_json.write_text(
                json.dumps({"metrics": {
                    "token_throughput_per_chip": 300.0
                }}),
                encoding="utf-8",
            )
            c_json.write_text(
                json.dumps({"metrics": {
                    "token_throughput_per_chip": 330.0
                }}),
                encoding="utf-8",
            )
            rc, out = _run_cli([
                "verify",
                "--baseline",
                str(b_json),
                "--candidate",
                str(c_json),
                "--noise-rel",
                "0.015",
                "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out)["decision"], "KEEP")

            # 12. noise
            hist_file = root / "history.jsonl"
            hist_file.write_text(
                "\n".join([
                    json.dumps({
                        "run_id": "r1",
                        "recipe": "1p1d",
                        "status": "SUCCEEDED",
                        "knobs": {
                            "CLIENT_CONCURRENCIES": "48"
                        },
                        "metrics": {
                            "token_throughput_per_chip": 310.0,
                            "concurrency": 48
                        },
                    }),
                    json.dumps({
                        "run_id": "r2",
                        "recipe": "1p1d",
                        "status": "SUCCEEDED",
                        "knobs": {
                            "CLIENT_CONCURRENCIES": "48"
                        },
                        "metrics": {
                            "token_throughput_per_chip": 312.0,
                            "concurrency": 48
                        },
                    }),
                ]) + "\n",
                encoding="utf-8",
            )
            rc, out = _run_cli(
                ["noise", "--history",
                 str(hist_file), "--json"])
            self.assertEqual(rc, 0)
            self.assertIsNotNone(json.loads(out)["noise"])

            # 13. diagnose-failure
            fail_log = root / "fail.log"
            fail_log.write_text(
                "RESOURCE_EXHAUSTED: Ran out of memory in memory space vmem\n",
                encoding="utf-8",
            )
            rc, out = _run_cli([
                "diagnose-failure",
                "--log",
                str(fail_log),
                "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out)["pattern"], "vmem_oom")


class VerdictAndScopeRulesTest(unittest.TestCase):
    """Rules carried over from measured serving A/B runs."""

    @staticmethod
    def _bench(tok_per_chip: float, ttft_ms: float,
               itl_ms: float) -> dict[str, object]:
        return {
            "meta": {
                "concurrency": 48,
                "num_chips": 16
            },
            "metrics": {
                "token_throughput_per_chip": tok_per_chip,
                "mean_ttft_ms": ttft_ms,
                "median_itl_ms": itl_ms,
            },
        }

    def test_keep_with_interactivity_regression_is_inconclusive(self):
        comp = verify.compare(self._bench(310.0, 950.0, 25.0),
                              self._bench(345.0, 960.0, 29.0))
        verdict = verify.decide_verdict(comp, noise_rel=0.015)
        self.assertEqual(verdict.decision, verify.INCONCLUSIVE)
        self.assertIn("matched interactivity", verdict.reason)

        clean = verify.compare(self._bench(310.0, 950.0, 25.0),
                               self._bench(345.0, 940.0, 24.5))
        self.assertEqual(
            verify.decide_verdict(clean, noise_rel=0.015).decision,
            verify.KEEP)

    def test_tradeoff_keeps_a_win_that_costs_latency_and_lists_the_cost(self):
        comp = verify.compare(self._bench(310.0, 950.0, 25.0),
                              self._bench(345.0, 960.0, 29.0))
        verdict = verify.decide_verdict(comp,
                                        noise_rel=0.015,
                                        latency_cost="tradeoff")
        self.assertEqual(verdict.decision, verify.KEEP)
        self.assertIn("trade-off", verdict.reason)
        self.assertEqual([m.name for m in verdict.tradeoffs],
                         ["median_itl_ms"])
        self.assertIn("tradeoffs", verdict.to_dict())
        # No throughput win: a latency cost is still a DISCARD.
        flat = verify.compare(self._bench(310.0, 950.0, 25.0),
                              self._bench(311.0, 960.0, 29.0))
        self.assertEqual(
            verify.decide_verdict(flat,
                                  noise_rel=0.015,
                                  latency_cost="tradeoff").decision,
            verify.DISCARD)
        with self.assertRaises(ValueError):
            verify.decide_verdict(comp, latency_cost="ignore")

    def test_stated_limits_apply_under_either_policy(self):
        comp = verify.compare(self._bench(310.0, 950.0, 25.0),
                              self._bench(345.0, 960.0, 29.0))
        for cost in verify.LATENCY_COSTS:
            broken = verify.decide_verdict(comp,
                                           noise_rel=0.015,
                                           latency_cost=cost,
                                           itl_limit_ms=28.0,
                                           candidate_metrics=self._bench(
                                               345.0, 960.0, 29.0))
            self.assertEqual(broken.decision, verify.DISCARD, cost)
            self.assertIn("stated latency limit", broken.reason)
            self.assertFalse(broken.limits["itl_ms"]["held"])
        held = verify.decide_verdict(comp,
                                     noise_rel=0.015,
                                     latency_cost="tradeoff",
                                     itl_limit_ms=30.0,
                                     ttft_limit_ms=2000.0,
                                     candidate_metrics=self._bench(
                                         345.0, 960.0, 29.0))
        self.assertEqual(held.decision, verify.KEEP)
        # The bench has no median TTFT: unchecked, never "held".
        self.assertIsNone(held.limits["ttft_ms"]["held"])
        self.assertTrue(held.limits["itl_ms"]["held"])

    def test_failed_requests_on_the_candidate_discard(self):
        comp = verify.compare(self._bench(310.0, 950.0, 25.0),
                              self._bench(345.0, 940.0, 24.5))
        verdict = verify.decide_verdict(comp,
                                        noise_rel=0.015,
                                        failed_requests=3)
        self.assertEqual(verdict.decision, verify.DISCARD)
        self.assertIn("failed", verdict.reason)

    @staticmethod
    def _summary(tput: list[float],
                 ttft: float,
                 itl: float,
                 failed: float = 0.0,
                 status: str = "ok") -> dict[str, object]:
        cell = {
            "cell": "isl8192_osl1024_c128",
            "isl": 8192,
            "osl": 1024,
            "concurrency": 128,
            "status": status,
            "metrics": {
                "output_tokens_per_s": {
                    "mean": sum(tput) / len(tput),
                    "values": tput
                },
                "ttft_p50_ms": {
                    "mean": ttft
                },
                "itl_p50_ms": {
                    "mean": itl
                },
                "failed": {
                    "mean": failed
                },
            },
        }
        other = dict(cell,
                     isl=1024,
                     concurrency=64,
                     cell="isl1024_osl1024_c64")
        return {"status": "ok", "cells": [other, cell]}

    def test_summary_cell_reads_one_point_of_a_serving_summary(self):
        flat = verify.summary_cell(
            self._summary([1000.0, 1010.0], 900.0, 30.0), "8192:1024:128")
        self.assertEqual(flat["output_throughput"], 1005.0)
        self.assertEqual(flat["median_ttft_ms"], 900.0)
        self.assertEqual(flat["median_itl_ms"], 30.0)
        self.assertEqual(flat["concurrency"], 128)
        self.assertEqual(flat["failed"], 0.0)
        self.assertAlmostEqual(flat["noise_rel"], 0.00704, places=4)
        with self.assertRaisesRegex(KeyError, "1024:1024:64"):
            verify.summary_cell(self._summary([1.0], 1.0, 1.0), "8192:1024:64")
        with self.assertRaises(ValueError):
            verify.parse_point("8192:1024")

    def test_verify_cli_point_and_tradeoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            base = root / "base.json"
            cand = root / "cand.json"
            base.write_text(json.dumps(
                self._summary([1000.0, 1010.0], 900.0, 30.0)),
                            encoding="utf-8")
            cand.write_text(json.dumps(
                self._summary([1190.0, 1200.0], 1100.0, 33.0)),
                            encoding="utf-8")
            args = [
                "verify", "--baseline",
                str(base), "--candidate",
                str(cand), "--json"
            ]
            rc, out = _run_cli(args + ["--point", "8192:1024:128"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out)["decision"], "INCONCLUSIVE")
            rc, out = _run_cli(
                args +
                ["--point", "8192:1024:128", "--latency-cost", "tradeoff"])
            got = json.loads(out)
            self.assertEqual(got["decision"], "KEEP")
            # The summary has no mean TTFT, so the cost shows on ITL.
            self.assertEqual({t["name"]
                              for t in got["tradeoffs"]}, {"median_itl_ms"})
            rc, out = _run_cli(args + [
                "--point", "8192:1024:128", "--latency-cost", "tradeoff",
                "--ttft-limit-ms", "1000"
            ])
            self.assertEqual(json.loads(out)["decision"], "DISCARD")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc, _ = _run_cli(args)
            self.assertEqual(rc, 2)
            self.assertIn("--point", err.getvalue())

    def test_unfinished_cells_never_keep(self):
        comp = verify.compare(self._bench(310.0, 950.0, 25.0),
                              self._bench(345.0, 940.0, 24.5))
        self.assertEqual(
            verify.decide_verdict(comp, noise_rel=0.015).decision, verify.KEEP)
        cases = {
            ("failed", "ok"): verify.DISCARD,
            ("failed", None): verify.DISCARD,
            ("skipped", "ok"): verify.INCONCLUSIVE,
            ("ok", "failed"): verify.INCONCLUSIVE,
            ("ok", "skipped"): verify.INCONCLUSIVE,
            ("failed", "failed"): verify.INCONCLUSIVE,
            ("ok", "ok"): verify.KEEP,
            (None, None): verify.KEEP,
        }
        for (cand, base), want in cases.items():
            with self.subTest(candidate=cand, baseline=base):
                got = verify.decide_verdict(comp,
                                            noise_rel=0.015,
                                            candidate_status=cand,
                                            baseline_status=base)
                self.assertEqual(got.decision, want, got.reason)

    def test_verify_cli_point_discards_a_failed_candidate_cell(self):
        # run_cell stops at the first bad replicate and keeps only the earlier
        # ones, so `failed` is 0 and the kept replicates can still win.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            base = root / "base.json"
            cand = root / "cand.json"
            base.write_text(json.dumps(
                self._summary([1000.0, 1010.0], 900.0, 30.0)),
                            encoding="utf-8")
            cand.write_text(json.dumps(
                self._summary([1190.0, 1200.0], 880.0, 29.0, status="failed")),
                            encoding="utf-8")
            args = [
                "verify", "--baseline",
                str(base), "--candidate",
                str(cand), "--point", "8192:1024:128", "--json"
            ]
            rc, out = _run_cli(args)
            self.assertEqual(rc, 0)
            got = json.loads(out)
            self.assertEqual(got["decision"], "DISCARD", got["reason"])
            self.assertIn("failed", got["reason"])
            # The first replicate failed: no metrics at all, still DISCARD.
            empty = self._summary([1.0], 1.0, 1.0, status="failed")
            empty["cells"][1]["metrics"] = {}
            cand.write_text(json.dumps(empty), encoding="utf-8")
            rc, out = _run_cli(args)
            self.assertEqual(json.loads(out)["decision"], "DISCARD")
            # The stack arm's cell failed: nothing to judge against.
            base.write_text(json.dumps(
                self._summary([1000.0, 1010.0], 900.0, 30.0, status="failed")),
                            encoding="utf-8")
            cand.write_text(json.dumps(
                self._summary([1190.0, 1200.0], 880.0, 29.0)),
                            encoding="utf-8")
            rc, out = _run_cli(args)
            self.assertEqual(json.loads(out)["decision"], "INCONCLUSIVE")

    def test_extra_prefill_leg_only_where_calibrated(self):
        knobs = {
            "NUM_PREFILLS": "2",
            "NUM_DECODES": "1",
            "CLIENT_CONCURRENCIES": "96",
        }
        glm = preflight.check_disagg_knobs(knobs,
                                           knob_map=preflight.GLM5_PD_KNOB_MAP)
        self.assertIn("extra_prefill_leg", {f.check for f in glm})
        other = preflight.check_disagg_knobs(
            knobs, knob_map=preflight.DEEPSEEK_PD_KNOB_MAP)
        self.assertNotIn("extra_prefill_leg", {f.check for f in other})
        above = preflight.check_disagg_knobs(
            {
                **knobs, "CLIENT_CONCURRENCIES": "128"
            },
            knob_map=preflight.GLM5_PD_KNOB_MAP)
        self.assertNotIn("extra_prefill_leg", {f.check for f in above})

    def test_prior_outcome_of_a_bundle_is_not_one_settings(self):
        entries = ledger.parse_outcomes(
            "- outcome: win `DECODE_DCP_SIZE=8` `PREFILL_DCP_SIZE=16`\n"
            "- outcome: not a win `DECODE_DCP_SIZE=8`\n", "ledger.md")
        priors = lessons.prior_outcomes(entries, ["DECODE_DCP_SIZE=8"])
        self.assertEqual([p.bundle_size for p in priors], [1, 2])
        findings = preflight.check_launch(
            "1p1d_long_context",
            {"DECODE_DCP_SIZE": "8"},
            ledger_entries=entries,
        )
        messages = [f.message for f in findings if f.check == "prior_outcome"]
        self.assertTrue(any("one of 2 settings" in m for m in messages))
        self.assertTrue(
            any(m.endswith("not this setting's alone.") for m in messages),
            messages)
        self.assertTrue(any(m.endswith("not a win.") for m in messages),
                        messages)
        bundle = ledger.parse_outcomes(
            "- outcome: win `DECODE_DCP_SIZE=8` `DECODE_MAX_NUM_SEQS=64` "
            "`PREFILL_DCP_SIZE=16`\n", "ledger.md")
        findings = preflight.check_launch(
            "1p1d_long_context",
            {
                "DECODE_DCP_SIZE": "8",
                "DECODE_MAX_NUM_SEQS": "64"
            },
            ledger_entries=bundle,
        )
        messages = [f.message for f in findings if f.check == "prior_outcome"]
        self.assertTrue(
            any(m.endswith("not these settings' alone.") for m in messages),
            messages)

    def test_knobs_file_env_object_is_read_as_knobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "1.knobs.json"
            path.write_text(json.dumps({
                "env": {
                    "NEW_MODEL_DESIGN": "1",
                    "VLLM_TPU_MOE_EP_SIZE": 2
                },
                "tp": 2,
                "dp": 4,
            }),
                            encoding="utf-8")
            for loader in (preflight_cli._load_knobs_input,
                           verdict_cli._load_knobs_input):
                with self.subTest(loader=loader.__module__):
                    _, knobs = loader([], str(path))
                    self.assertEqual(
                        knobs, {
                            "NEW_MODEL_DESIGN": "1",
                            "VLLM_TPU_MOE_EP_SIZE": "2",
                            "tp": "2",
                            "dp": "4",
                        })
            # Top-level `env` next to `knobs` is read too; `knobs.env`, scalar
            # keys in `knobs`, and `--knob` each win in turn.
            path.write_text(json.dumps({
                "env": {
                    "OUTER_ENV": "1",
                    "SHARED_ENV": "outer",
                    "tp": "8",
                },
                "knobs": {
                    "env": {
                        "SHARED_ENV": "inner",
                    },
                    "tp": 2,
                },
            }),
                            encoding="utf-8")
            _, loaded = preflight_cli._load_knobs_input([], str(path))
            self.assertEqual(loaded["OUTER_ENV"], "1")
            self.assertEqual(loaded["SHARED_ENV"], "inner")
            self.assertEqual(loaded["tp"], "2")
            self.assertEqual(
                preflight_cli._load_knobs_input(["tp=1"], str(path))[1]["tp"],
                "1")

            # Direct env keys from `env` reach check_launch's env-registry,
            # hbm_risk, gate_off, and vmem_absorb_q_head checks without falsely
            # flagging CLI/layout keys like `tp` or Qwen's `TPU_TOKEN_BUCKET_EXTRA`.
            flags = {
                "NEW_MODEL_DESIGN":
                code_gap.EnvFlag(
                    name="NEW_MODEL_DESIGN",
                    default="0",
                    doc="Allocates extra HBM workspace buffers.",
                ),
                "VLLM_GATED_SWITCH":
                code_gap.EnvFlag(
                    name="VLLM_GATED_SWITCH",
                    default="0",
                    doc="Needs NEW_MODEL_DESIGN.",
                ),
            }
            findings = preflight.check_launch(
                "qwen35_single",
                {
                    "VLLM_TYPO_UNPORTED": "1",
                    "NEW_MODEL_DESIGN": "0",
                    "VLLM_GATED_SWITCH": "1",
                    "TPU_MLA_ABSORB_Q_FROM_HEAD": "1",
                    "TPU_TOKEN_BUCKET_EXTRA": "80",
                    "tp": "2",
                },
                code_flags=flags,
                recipe_defaults={"NEW_MODEL_DESIGN": "0"},
                knob_map=preflight.QWEN35_SINGLE_KNOB_MAP,
            )
            by_check = {f.check: f for f in findings}
            self.assertIn("unknown_env_flag", by_check)
            self.assertIn("VLLM_TYPO_UNPORTED",
                          by_check["unknown_env_flag"].message)
            self.assertNotIn("TPU_TOKEN_BUCKET_EXTRA",
                             by_check["unknown_env_flag"].message)
            self.assertIn("gate_off", by_check)
            self.assertIn("VLLM_GATED_SWITCH", by_check["gate_off"].message)
            self.assertIn("vmem_absorb_q_head", by_check)
            risk_findings = preflight.check_launch(
                "qwen35_single",
                {"NEW_MODEL_DESIGN": "1"},
                code_flags=flags,
                knob_map=preflight.QWEN35_SINGLE_KNOB_MAP,
            )
            self.assertTrue(any(f.check == "hbm_risk" for f in risk_findings))

    def test_plugin_aliases_resolve_to_their_knob_map(self):
        kmap, warning = hillclimb_cli._knob_map("qwen3_5_single")
        self.assertIs(kmap, preflight.QWEN35_SINGLE_KNOB_MAP)
        self.assertEqual(warning, "")
        kmap, warning = hillclimb_cli._knob_map("no_such_model")
        self.assertIs(kmap, preflight.GLM5_PD_KNOB_MAP)
        self.assertIn("No knob map is registered", warning)
        rc, out = _run_cli([
            "preflight", "--plugin", "no_such_model", "--knob", "DCP_SIZE=16",
            "--no-fail-on-error", "--json"
        ])
        self.assertEqual(rc, 0)
        self.assertIn(("plugin", "WARNING"),
                      {(f["check"], f["severity"])
                       for f in json.loads(out)["findings"]})


class PacksWatchdogsAndCalibrationGuardsTest(unittest.TestCase):
    """Tests for calibrated packs, startup wedge watchdog, git checks, and guards."""

    def test_core_halt_during_engine_init_is_a_code_failure(self):
        d = lessons.diagnose_log(
            "UserFatal: Core halted unexpectedly (RuntimeUnexpectedCoreHalt)")
        self.assertEqual(d.pattern, "core_halt_engine_init")
        self.assertEqual(d.category, lessons.CODE)

    def test_disagg_kv_offload_and_qsa_packs_and_qwen_plugins(self):
        glm = model_plugins.get_plugin("glm5_mla_moe")
        by_name = {lv.name: lv for lv in glm.all_levers()}
        self.assertIn("prefill_tier_warmth_and_eagle_tail", by_name)
        self.assertIn("prefill_tier_probe_cap", by_name)
        self.assertIn("prefill_cpu_tier_capacity", by_name)
        self.assertIn("decode_kv_prefetch_async_scheduler", by_name)
        self.assertEqual(by_name["prefill_tier_probe_cap"].est_saving_share,
                         (0.0, 0.0))
        self.assertEqual(by_name["prefill_cpu_tier_capacity"].est_saving_share,
                         (0.0, 0.0))
        self.assertEqual(
            glm.classify_op("raiden_kv_transfer_d2h").category,
            "kv_handoff_dma",
        )

        q35_pd = model_plugins.get_plugin("qwen35_pd")
        self.assertFalse(q35_pd.topology.is_aggregated)
        self.assertEqual(q35_pd.topology.dp_size, 8)
        self.assertEqual(q35_pd.topology.total_chips, 8)

        q38_1h = model_plugins.get_plugin("qwen38_flash_single")
        q38_pd = model_plugins.get_plugin("qwen38_flash_pd")
        self.assertTrue(q38_1h.topology.is_aggregated)
        self.assertFalse(q38_pd.topology.is_aggregated)
        self.assertEqual(
            q38_pd.classify_op("block_sparse_gqa_prefill.1").category,
            "qsa_sparse_attn",
        )
        self.assertEqual(
            q38_pd.classify_op("qsa_prefill_selection_bitset.1").category,
            "qsa_indexer",
        )
        self.assertEqual(
            q38_pd.classify_op("qwen4_exp_qsa_fused_kv_write.1").category,
            "qsa_pool_kv",
        )
        self.assertEqual(
            q38_pd.classify_op("qwen4exp_hc_decode_combine").category,
            "qsa_hc_ple",
        )
        self.assertEqual(
            q38_pd.classify_op("bf16[32,248320]").category,
            "lm_head",
        )
        rfs = q38_pd.rooflines(
            model_plugins.StepContext(batch_reqs=8,
                                      padded_rows=8,
                                      context_tokens=108000,
                                      moe_mode="ep"))
        self.assertEqual(
            rfs["gdn_hybrid_attention"].details["full_attn_layers"], 0.0)
        self.assertEqual(rfs["qsa_attention"].details["qsa_layers"], 12.0)
        self.assertEqual(rfs["qsa_attention"].details["attended_tokens"],
                         2048.0)

    def test_qwen38_flash_and_qwen35_pd_knob_maps(self):
        q38_1h = preflight.decode_shape(
            {
                "MAX_NUM_SEQS": "24",
                "MAX_NUM_BATCHED_TOKENS": "8192"
            },
            preflight.QWEN38_FLASH_SINGLE_KNOB_MAP,
        )
        assert q38_1h is not None
        self.assertEqual(q38_1h.step_tokens, 96)
        self.assertEqual(q38_1h.moe_mode, "ep")

        q38_pd = preflight.decode_shape(
            {
                "DECODE_MAX_NUM_SEQS": "8",
                "DECODE_MAX_NUM_BATCHED_TOKENS": "2048",
                "EXTRA_SERVER_ENV": "A=1,B=2",
                "DECODE_EXTRA_SERVER_ENV": "B=3,C=4",
            },
            preflight.QWEN38_FLASH_PD_KNOB_MAP,
        )
        assert q38_pd is not None
        self.assertEqual(q38_pd.step_tokens, 8)
        self.assertEqual(dict(q38_pd.env), {"A": "1", "B": "3", "C": "4"})

    def test_startup_wedge_watchdog_and_cli_flag(self):
        base_blocks = early_verdict.parse_blocks(SAMPLE_AIPERF_BASELINE)
        early = early_verdict.assess([], 16, base_blocks, 16, running_s=3600.0)
        self.assertEqual(early.status, early_verdict.TOO_EARLY)
        wedged = early_verdict.assess([],
                                      16,
                                      base_blocks,
                                      16,
                                      running_s=9100.0)
        self.assertEqual(wedged.status, early_verdict.WEDGED)
        self.assertIn("without a measured block", wedged.reason)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            arm_log = root / "empty_arm.log"
            base_log = root / "base.log"
            arm_log.write_text("Compiling XLA graphs...\n", encoding="utf-8")
            base_log.write_text(SAMPLE_AIPERF_BASELINE, encoding="utf-8")
            rc, out = _run_cli([
                "early-verdict",
                "--arm-log",
                str(arm_log),
                "--baseline-log",
                str(base_log),
                "--running-seconds",
                "9200",
                "--json",
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out)["status"], "wedged")

    def test_cpu_pool_pending_timeout_and_dynamo_divmod_lessons(self):
        cpu_only = lessons.diagnose_log(
            "Job timed out while pending",
            events=[
                "0/169 nodes are available: 10 Insufficient cpu, 37 Insufficient memory."
            ],
        )
        self.assertEqual(cpu_only.pattern, "cpu_pool_pending_timeout")

        tpu_short = lessons.diagnose_log(
            "Job timed out while pending",
            events=[
                "0/40 nodes are available: 40 Insufficient google.com/tpu."
            ],
        )
        self.assertEqual(tpu_short.pattern, "pending_timeout")

        divmod_diag = lessons.diagnose_log(
            "TypeError: unsupported operand type(s) for divmod(): 'SymInt' and 'int'"
        )
        self.assertEqual(divmod_diag.pattern, "dynamo_unsupported_builtin")
        self.assertTrue(divmod_diag.preventable)

    @_NEEDS_REF_FORMAT
    def test_git_worktree_reftable_dirty_checkout_and_commit_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            wt_dir = root / "linked_wt"
            wt_dir.mkdir()
            (wt_dir / ".git").write_text(
                "gitdir: /elsewhere/.git/worktrees/x\n", encoding="utf-8")
            wt_checks = {f.check for f in preflight.check_git_checkout(wt_dir)}
            self.assertIn("git_worktree", wt_checks)

            rt_dir = root / "reftable_repo"
            (rt_dir / ".git" / "reftable").mkdir(parents=True)
            rt_checks = {f.check for f in preflight.check_git_checkout(rt_dir)}
            self.assertIn("git_reftable", rt_checks)

            repo = root / "clean_repo"
            repo.mkdir()
            tracked = repo / "tracked.py"
            tracked.write_text("X = 1\n", encoding="utf-8")
            subprocess.run(
                ["git", "init", "-q", "-b", "main", "--ref-format=files"],
                cwd=repo,
                check=True)
            subprocess.run(
                [
                    "git", "config", "user.email",
                    "test@users.noreply.github.com"
                ],
                cwd=repo,
                check=True,
            )
            subprocess.run(["git", "config", "user.name", "Tester"],
                           cwd=repo,
                           check=True)
            subprocess.run(["git", "add", "tracked.py"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"],
                           cwd=repo,
                           check=True)
            self.assertEqual(preflight.check_git_checkout(repo), [])

            # Mismatched CODE_COMMIT blocks launch.
            mismatch = preflight.check_launch(
                "1p1d_long_context",
                {"CODE_COMMIT": "deadbeef1234"},
                repo_dir=repo,
            )
            self.assertIn("code_commit_vs_checkout",
                          {f.check
                           for f in mismatch})

            # Dirty tracked modification blocks launch.
            tracked.write_text("X = 2\n", encoding="utf-8")
            dirty = preflight.check_launch("1p1d_long_context", {},
                                           repo_dir=repo)
            self.assertIn("dirty_checkout", {f.check for f in dirty})

    def test_uncalibrated_pd_predict_and_kv_replay_guards_and_nh_sizing(self):
        for uncal in ("qwen35_pd", "qwen38_flash_pd"):
            with self.assertRaisesRegex(ValueError, "no calibrated P/D"):
                predictor.default_pd_params(uncal)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc, _ = _run_cli(["predict", "--plugin", uncal, "--json"])
            self.assertEqual(rc, 2)
            self.assertIn("no calibrated P/D", err.getvalue())

        # Multi-host NH topology scales HBM KV budget across hosts.
        one_h = predictor.predict_serving(
            predictor.PredictConfig(
                plugin_name="qwen38_flash_single",
                topology="1H",
                concurrency=96,
                cap=64,
            ))
        two_h = predictor.predict_serving(
            predictor.PredictConfig(
                plugin_name="qwen38_flash_single",
                topology="2H",
                concurrency=96,
                cap=64,
            ))
        self.assertEqual(one_h.topology, "1H")
        self.assertEqual(two_h.topology, "2H")
        self.assertEqual(two_h.chips, 8)
        self.assertGreater(two_h.req_s, one_h.req_s)

        # kv-replay refuses uncalibrated plugin defaults without explicit blocks.
        with tempfile.TemporaryDirectory() as tmp:
            req_file = pathlib.Path(tmp) / "reqs.jsonl"
            req_file.write_text(
                json.dumps({
                    "isl": 4096,
                    "block_hashes": [1, 2],
                    "osl": 128
                }) + "\n",
                encoding="utf-8",
            )
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc, _ = _run_cli([
                    "kv-replay",
                    "--plugin",
                    "qwen35_pd",
                    "--requests",
                    str(req_file),
                    "--json",
                ])
            self.assertEqual(rc, 2)
            self.assertIn("no calibrated prefill cache geometry",
                          err.getvalue())

            rc_ok, out_ok = _run_cli([
                "kv-replay",
                "--plugin",
                "qwen35_pd",
                "--requests",
                str(req_file),
                "--gpu-blocks",
                "4000",
                "--cpu-blocks",
                "0",
                "--json",
            ])
            self.assertEqual(rc_ok, 0)
            self.assertIn("as_served", json.loads(out_ok)["policies"])


class PortedFixesTest(unittest.TestCase):
    """Fixes ported from the Copilot serving optimizer (2026-11-12)."""

    def test_bare_resource_exhausted_is_not_hbm_oom(self):
        quota = lessons.diagnose_log(
            "RESOURCE_EXHAUSTED: Quota exceeded for metric requests")
        self.assertNotEqual(quota.pattern, "hbm_oom")
        oom = lessons.diagnose_log(
            "RESOURCE_EXHAUSTED: Error allocating device buffer: out of memory"
        )
        self.assertEqual(oom.pattern, "hbm_oom")

    def test_tp_moe_at_large_cap_reads_the_served_buckets(self):
        knobs = {"DECODE_BATCH_CAP": "32", "DECODE_MOE": "tp"}

        def crossover(served):
            (f, ) = [
                x for x in preflight.check_disagg_knobs(
                    knobs, served_kernel_tokens=served)
                if x.check == "decode_moe_crossover"
            ]
            return f

        self.assertEqual(crossover(None).severity, preflight.WARNING)
        self.assertIn("pass --repo", crossover(None).message)
        admits = crossover((16, 32, 64, 112, 128))
        self.assertEqual(admits.severity, preflight.INFO)
        self.assertEqual(crossover((16, )).severity, preflight.WARNING)

    def test_absorb_q_block_sized_reads_the_checkout(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(preflight.absorb_q_block_sized(d))
            p = pathlib.Path(d) / "src/vllm_torchtpu/kernels/mla/absorb_q.py"
            p.parent.mkdir(parents=True)
            p.write_text("def head_block_tokens(heads):\n    return 128\n")
            self.assertTrue(preflight.absorb_q_block_sized(d))
        self.assertFalse(preflight.absorb_q_block_sized(None))

    def test_kv_replay_dcp_scales_tokens_per_block_not_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            reqs = os.path.join(d, "reqs.jsonl")
            with open(reqs, "w", encoding="utf-8") as f:
                f.write(
                    json.dumps({
                        "isl": 4096,
                        "osl": 16,
                        "block_hashes": ["a", "b"]
                    }) + "\n")
            seen = []
            real = kv_replay.replay

            def spy(r, cfg, *a, **k):
                seen.append(cfg)
                return real(r, cfg, *a, **k)

            kv_replay.replay = spy
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    hillclimb_cli.main(
                        ["kv-replay", "--requests", reqs, "--dcp-size", "8"])
            finally:
                kv_replay.replay = real
        base = seen[0]
        cal = kv_replay.CacheConfig()
        self.assertEqual(base.gpu_blocks, cal.gpu_blocks)
        self.assertEqual(base.cpu_blocks, cal.cpu_blocks)
        self.assertEqual(base.units_per_block, cal.units_per_block // 2)


if __name__ == "__main__":
    unittest.main()
