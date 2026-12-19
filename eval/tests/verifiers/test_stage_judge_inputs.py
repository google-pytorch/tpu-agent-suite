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
"""Unit, artifact-staging, and regrader dry-run tests for stage_judge_inputs.py."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from eval.verifiers.common import stage_judge_inputs
from eval.verifiers.onboard import aggregate_reward as onboard_agg
from eval.verifiers.onboard_hillclimb import aggregate_reward as hillclimb_agg
from eval.verifiers.onboard_sglang import aggregate_reward as sglang_agg

REPO = Path(__file__).resolve().parents[3]
STAGER_PATH = REPO / "eval" / "verifiers" / "common" / "stage_judge_inputs.py"
PROMPT_PATH = (REPO / "eval" / "verifiers" / "common" /
               "llm_trajectory_prompt.txt")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TruncateAndWaterfillTest(unittest.TestCase):

    def test_truncate_bytes_preserves_head_and_tail_within_utf8_cap(self):
        head_tag = "HEAD_MARKER_BEGIN "
        tail_tag = " Output token throughput (tok/s): 4592.1\nMedian TTFT: 916.5"
        body = head_tag + ("x" * 5000) + tail_tag
        out = stage_judge_inputs._truncate_bytes(body, 300)
        self.assertLessEqual(len(out.encode("utf-8")), 300)
        self.assertGreaterEqual(len(out.encode("utf-8")), 295)
        self.assertIn("HEAD_MARKER_BEGIN", out)
        self.assertIn("4592.1", out)
        self.assertIn(" [+", out)
        self.assertIn("B] ", out)

    def test_truncate_bytes_handles_digit_rollover_and_surrogates(self):
        # Digit rollover: raw - max_bytes = 99 (2 digits), omitted >= 100 (3 digits).
        body = "A" * 100 + "B" * 99
        out = stage_judge_inputs._truncate_bytes(body, 100)
        self.assertLessEqual(len(out.encode("utf-8")), 100)
        self.assertIn(" [+", out)
        self.assertTrue(out.startswith("AAA"))
        self.assertTrue(out.endswith("BBB"))
        # Lone UTF-16 surrogate must be replaced, never raise UnicodeEncodeError.
        surrogate_text = "keep_head \ud800 " + ("z" *
                                                200) + " \udfff keep_tail"
        clean_full = stage_judge_inputs._truncate_bytes(surrogate_text, 1000)
        self.assertIn("keep_head", clean_full)
        self.assertIn("keep_tail", clean_full)
        clean_full.encode("utf-8")
        clean_cut = stage_judge_inputs._truncate_bytes(surrogate_text, 80)
        self.assertLessEqual(len(clean_cut.encode("utf-8")), 80)
        self.assertIn("keep_head", clean_cut)
        self.assertIn("keep_tail", clean_cut)
        clean_cut.encode("utf-8")

    def test_truncate_bytes_handles_multibyte_utf8_and_tiny_caps(self):
        text = "日本語テスト🚀" * 100
        for cap in (0, 1, 2, 3, 10, 40, 120):
            with self.subTest(cap=cap):
                out = stage_judge_inputs._truncate_bytes(text, cap)
                self.assertLessEqual(len(out.encode("utf-8")), cap)
                out.encode("utf-8").decode("utf-8")

    def test_waterfill_donates_short_item_surplus(self):
        # Short items keep 100%; long item receives remaining surplus.
        caps = stage_judge_inputs._waterfill([20, 20, 20, 5000], 1000)
        self.assertEqual(caps, [20, 20, 20, 940])
        self.assertLessEqual(sum(caps), 1000)


class TrajectoryRenderingTest(unittest.TestCase):

    def test_small_trajectory_not_compacted_and_preserves_media_tokens(self):
        data = {
            "agent": {
                "name": "claude-code"
            },
            "steps": [{
                "step_id":
                1,
                "source":
                "agent",
                "message": [{
                    "type": "text",
                    "text": "Checking profile"
                }, {
                    "type": "image",
                    "source": "x.png"
                }],
                "reasoning_content":
                "Inspecting throughput",
                "tool_calls": [{
                    "function_name": "Bash",
                    "arguments": {
                        "cmd": "vllm serve"
                    },
                }],
                "observation": {
                    "results": [{
                        "content": "Application startup complete"
                    }]
                },
            }],
        }
        rendered, stats = stage_judge_inputs.render_bounded_trajectory(
            data, max_bytes=10_000)
        self.assertFalse(stats["compacted"])
        self.assertEqual(stats["raw_steps"], 1)
        self.assertEqual(stats["out_steps"], 1)
        self.assertIn("### Step 1 [agent]", rendered)
        self.assertIn("[image]", rendered)
        self.assertIn("[reasoning] Inspecting throughput", rendered)
        self.assertIn('[tool_call] Bash(cmd="vllm serve")', rendered)
        self.assertIn("[result] Application startup complete", rendered)

    def test_4612_step_trajectory_keeps_all_steps_and_benchmark_tails(self):
        # Mirrors a 4,612-step long hill-climb run with mostly short tool calls,
        # verbose build logs that push total size > 1 MB, and a benchmark step
        # whose metrics sit at the tail of a 14 KB observation.
        steps = []
        for i in range(1, 4613):
            if i == 2000:
                obs = ("Namespace(model='gemma-4')\n" +
                       ("progress line\n" * 1000) +
                       "Output token throughput (tok/s): 18368.50\n"
                       "Median TTFT (ms): 916.50\n")
            elif i % 75 == 0:
                obs = f"build step {i}\n" + ("compile output line\n" * 800)
            else:
                obs = "ok"
            steps.append({
                "step_id":
                i,
                "source":
                "agent",
                "tool_calls": [{
                    "function_name": "Bash",
                    "arguments": {
                        "cmd": f"cmd_{i}"
                    },
                }],
                "observation": {
                    "results": [{
                        "content": obs
                    }]
                },
            })
        rendered, stats = stage_judge_inputs.render_bounded_trajectory(
            {
                "agent": {
                    "name": "claude-code"
                },
                "steps": steps
            },
            max_bytes=stage_judge_inputs.DEFAULT_MAX_TRAJ_BYTES,
        )
        self.assertTrue(stats["compacted"])
        self.assertGreater(stats["raw_bytes"],
                           stage_judge_inputs.DEFAULT_MAX_TRAJ_BYTES)
        self.assertEqual(stats["raw_steps"], 4612)
        self.assertEqual(stats["out_steps"], 4612)
        self.assertLessEqual(stats["out_bytes"],
                             stage_judge_inputs.DEFAULT_MAX_TRAJ_BYTES)
        self.assertLessEqual(stats["out_bytes"],
                             stage_judge_inputs._REWARDKIT_FILE_CEILING)
        # A flat per-block cap would be < 250 B and destroy step 2000's tail.
        n_blocks = sum(
            len(s["tool_calls"]) + len(s["observation"]["results"])
            for s in steps)
        self.assertLess(stage_judge_inputs.DEFAULT_MAX_TRAJ_BYTES // n_blocks,
                        250)
        # Because short steps donated their surplus, step 2000 keeps > 5 KB
        # including both its header and benchmark tail metrics.
        step_2000_start = rendered.index("### Step 2000 [agent]")
        step_2001_start = rendered.index("### Step 2001 [agent]")
        step_2000_chunk = rendered[step_2000_start:step_2001_start]
        self.assertGreater(len(step_2000_chunk.encode("utf-8")), 5_000)
        self.assertIn("Namespace(model='gemma-4')", step_2000_chunk)
        self.assertIn("Output token throughput (tok/s): 18368.50",
                      step_2000_chunk)
        self.assertIn("Median TTFT (ms): 916.50", step_2000_chunk)

    def test_extreme_step_count_samples_and_respects_ceiling(self):
        steps = [{
            "step_id": i,
            "source": "agent",
            "message": f"step {i}",
        } for i in range(1, 20001)]
        rendered, stats = stage_judge_inputs.render_bounded_trajectory(
            {
                "agent": {
                    "name": "codex"
                },
                "steps": steps
            },
            max_bytes=100_000,
        )
        self.assertTrue(stats["compacted"])
        self.assertLess(stats["out_steps"], stats["raw_steps"])
        self.assertLessEqual(len(rendered.encode("utf-8")), 100_000)
        self.assertIn("steps sampled", rendered)

    def test_sampling_middle_is_even_edges_preserved_and_small_raw_not_sampled(
            self):
        # 1. Regime where slots > len(middle) / 2 (overhead ~60% of max_bytes):
        #    sampling must distribute across middle rather than dropping a
        #    contiguous late block right before the trailing edge steps.
        steps = [{
            "step_id": i,
            "source": "agent",
            "message": ("m" * 40),
        } for i in range(1, 1001)]
        raw_rendered, _ = stage_judge_inputs.render_bounded_trajectory(
            {
                "agent": {
                    "name": "claude"
                },
                "steps": steps
            },
            max_bytes=10_000_000,
        )
        # Overhead is ~23 KB for 1,000 message-only steps; max_bytes=36_000
        # puts overhead around ~64% of max_bytes (target_steps ~700 ->
        # slots > len(middle) / 2).
        max_b = 36_000
        self.assertGreater(len(raw_rendered.encode("utf-8")), max_b)
        rendered, stats = stage_judge_inputs.render_bounded_trajectory(
            {
                "agent": {
                    "name": "claude"
                },
                "steps": steps
            },
            max_bytes=max_b,
        )
        self.assertTrue(stats["compacted"])
        self.assertLess(stats["out_steps"], 1000)
        self.assertGreater(stats["out_steps"], 550)
        kept_ids = [
            int(line.split()[2]) for line in rendered.splitlines()
            if line.startswith("### Step ")
        ]
        # Verify late-middle region (steps 750..899) is sampled, not dropped.
        late_middle = [sid for sid in kept_ids if 750 <= sid <= 899]
        self.assertGreater(len(late_middle), 50)
        # First and last steps are always kept.
        self.assertEqual(kept_ids[0], 1)
        self.assertEqual(kept_ids[-1], 1000)

        # 2. Extreme squeeze where target_steps collapses to 2 or 3: edge >= 1
        #    must still keep both the first and final step.
        tiny_budget_steps = [{
            "step_id": i,
            "source": "agent",
            "message": "x" * 100,
        } for i in range(1, 51)]
        rendered_tiny, stats_tiny = (
            stage_judge_inputs.render_bounded_trajectory(
                {
                    "agent": {
                        "name": "claude"
                    },
                    "steps": tiny_budget_steps
                },
                max_bytes=180,
            ))
        self.assertTrue(stats_tiny["compacted"])
        self.assertIn("### Step 1 [agent]", rendered_tiny)
        self.assertIn("### Step 50 [agent]", rendered_tiny)

        # 3. Many empty/tiny steps where overhead > max_bytes // 2 but total
        #    raw_bytes <= max_bytes must NOT trigger sampling or compaction.
        empty_steps = [{
            "step_id": i,
            "source": "agent",
            "message": "",
        } for i in range(1, 101)]
        _, fit_stats = stage_judge_inputs.render_bounded_trajectory(
            {
                "agent": {
                    "name": "claude"
                },
                "steps": empty_steps
            },
            max_bytes=3_000,
        )
        self.assertLessEqual(fit_stats["raw_bytes"], 3_000)
        self.assertGreater(fit_stats["raw_bytes"], 1_500)
        self.assertFalse(fit_stats["compacted"])
        self.assertEqual(fit_stats["out_steps"], 100)

    def test_lone_surrogates_and_malformed_atif_fields_do_not_crash_or_wipe(
            self):
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp) / "logs"
            (logs / "agent").mkdir(parents=True)
            (logs / "verifier").mkdir(parents=True)
            # Raw JSON with escaped lone UTF-16 surrogates + malformed field types.
            raw_json = (
                '{"agent": "not-a-dict", "steps": ['
                '{"step_id": 1, "source": "agent", '
                '"message": "Valid start \\ud800 keeps going", '
                '"reasoning_content": "thought \\udfff ok", '
                '"tool_calls": "not-a-list", '
                '"observation": "not-a-dict"},'
                '{"step_id": 2, "source": "agent", '
                '"tool_calls": [{"function_name": "Bash", "arguments": {"cmd": "echo \\ud800 hi"}}], '
                '"observation": {"results": "not-a-list"}},'
                '{"step_id": 3, "source": "agent", '
                '"observation": {"results": [{"content": "SERVER_READY_MARKER \\udc00"}]}}'
                ']}')
            (logs / "agent" / "trajectory.json").write_text(raw_json,
                                                            encoding="utf-8")
            meta = stage_judge_inputs.stage_inputs(logs)
            self.assertNotIn("error", meta["trajectory"])
            self.assertEqual(meta["trajectory"]["raw_steps"], 3)
            traj_txt = (logs / "verifier" / "judge_inputs" /
                        "trajectory.txt").read_text("utf-8")
            self.assertNotIn("trajectory.json unreadable", traj_txt)
            self.assertIn("agent: unknown", traj_txt)
            self.assertIn("Valid start", traj_txt)
            self.assertIn("SERVER_READY_MARKER", traj_txt)

            # Non-list `steps` also degrades cleanly without raising.
            rendered_bad, stats_bad = (
                stage_judge_inputs.render_bounded_trajectory(
                    {
                        "agent": 123,
                        "steps": "not-a-list"
                    }, max_bytes=10_000))
            self.assertEqual(stats_bad["raw_steps"], 0)
            self.assertIn("agent: unknown", rendered_bad)


class ArtifactStagingTest(unittest.TestCase):

    def test_waterfill_never_evicts_report_md_and_blocks_escapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = root / "artifacts"
            outside = root / "secret.txt"
            outside.write_text("TOP_SECRET", encoding="utf-8")

            # Small-file storm in tpu-serving-bench should not evict REPORT.md.
            for i in range(40):
                d = arts / "tpu-serving-bench" / f"arm-{i:02d}"
                d.mkdir(parents=True, exist_ok=True)
                (d / "REPORT.md").write_text(f"# Arm {i}\n" + ("a" * 300),
                                             encoding="utf-8")
                (d / "raw_trace.xplane.pb").write_bytes(b"\x00\x01\x02" * 100)

            (arts / "onboarding").mkdir(parents=True, exist_ok=True)
            (arts / "onboarding" / "REPORT.md").write_text(
                "# Onboarding Report\n" + ("metric row\n" * 400) +
                "PEAK_TPS_8K_1K=4592.1\n",
                encoding="utf-8",
            )
            (arts / "benchmark_results.json").write_text(
                json.dumps({"speedup": 1.16}),
                encoding="utf-8",
            )
            (arts / "report.html").write_text("<html>not staged</html>",
                                              encoding="utf-8")
            (arts / "README.md").symlink_to(outside)

            dst = root / "staged"
            meta = stage_judge_inputs.stage_onboarding_artifacts(
                arts, dst, max_bytes=20_000)
            self.assertLessEqual(meta["out_bytes"], 20_000)
            # REPORT.md and benchmark_results.json both survive with tails.
            staged_report = (dst / "onboarding__REPORT.md").read_text("utf-8")
            self.assertIn("PEAK_TPS_8K_1K=4592.1", staged_report)
            self.assertTrue((dst / "benchmark_results.json").is_file())
            # Symlink escape and excluded .html are omitted with details.
            self.assertFalse((dst / "README.md").exists())
            self.assertFalse((dst / "report.html").exists())
            idx_text = (dst / "_OMITTED_FILES_INDEX.txt").read_text("utf-8")
            self.assertIn("README.md (escapes artifacts dir)", idx_text)
            self.assertIn("report.html (23 B, binary/excluded format)",
                          idx_text)
            # Every staged file is strictly under RewardKit's 1 MiB cap.
            for f in dst.iterdir():
                self.assertLessEqual(
                    f.stat().st_size,
                    stage_judge_inputs._REWARDKIT_FILE_CEILING,
                )

    def test_broad_tier2_utf8_text_staged_and_binaries_omitted_with_sizes(
            self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = root / "artifacts"
            (arts / "tpu-model-onboarding").mkdir(parents=True)
            (arts / "onboarding").mkdir(parents=True)

            # Tier-2 text formats: .py, .log, .toml, .jsonl, extensionless.
            (arts / "tpu-model-onboarding" / "benchmark_tpu.py").write_text(
                "print('bench ok')\n", encoding="utf-8")
            (arts / "onboarding" / "server.log").write_text(
                "INFO server started\n", encoding="utf-8")
            (arts / "config.toml").write_text("[bench]\nconcurrency = 32\n",
                                              encoding="utf-8")
            (arts / "metrics.jsonl").write_text('{"tps": 1234.5}\n',
                                                encoding="utf-8")
            (arts / "BENCHMARK_SUMMARY").write_text("plain extensionless\n",
                                                    encoding="utf-8")

            # Excluded document/binary extensions and binary payloads.
            (arts / "summary.html").write_text("<html>big</html>",
                                               encoding="utf-8")
            (arts / "paper.pdf").write_bytes(b"%PDF-1.7 fake")
            (arts / "null_payload.log").write_bytes(b"header\x00binary")
            (arts / "bad_utf8.txt").write_bytes(b"prefix \xff\xfe suffix")
            # Passes 8 KB head/tail sniff, contains null byte in middle.
            (arts / "mid_binary.log").write_bytes((b"a" * 5000) + b"\x00" +
                                                  (b"b" * 5000))

            dst = root / "staged"
            meta = stage_judge_inputs.stage_onboarding_artifacts(
                arts, dst, max_bytes=100_000)
            staged_names = {p.name for p in dst.iterdir()}
            for expected in (
                    "tpu-model-onboarding__benchmark_tpu.py",
                    "onboarding__server.log",
                    "config.toml",
                    "metrics.jsonl",
                    "BENCHMARK_SUMMARY",
            ):
                self.assertIn(expected, staged_names)
            for omitted_name in (
                    "summary.html",
                    "paper.pdf",
                    "null_payload.log",
                    "bad_utf8.txt",
                    "mid_binary.log",
            ):
                self.assertNotIn(omitted_name, staged_names)
            # Only binaries/excluded formats were skipped; nothing was cut or
            # dropped for budget, so compacted remains False.
            self.assertFalse(meta["compacted"])
            idx_text = (dst / "_OMITTED_FILES_INDEX.txt").read_text("utf-8")
            self.assertIn("summary.html (16 B, binary/excluded format)",
                          idx_text)
            self.assertIn("paper.pdf (13 B, binary/excluded format)", idx_text)
            self.assertIn("null_payload.log (13 B, binary/non-UTF-8)",
                          idx_text)
            self.assertIn("bad_utf8.txt (16 B, binary/non-UTF-8)", idx_text)
            self.assertIn("mid_binary.log (10001 B, binary/non-UTF-8)",
                          idx_text)

    def test_large_over_10mb_text_deliverable_is_seek_truncated_not_dropped(
            self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = root / "artifacts"
            arts.mkdir(parents=True)
            big_report = arts / "REPORT.md"
            head_marker = "# HUGE_REPORT_HEAD 🚀日本語\n"
            tail_marker = "\nFINAL_PEAK_TPS=98765.4 🚀日本語\n"
            # Write > 11 MiB UTF-8 text deliverable.
            chunk = ("metric row 日本語🚀 1234567890\n" * 2048).encode("utf-8")
            with big_report.open("wb") as fh:
                fh.write(head_marker.encode("utf-8"))
                written = 0
                while written < 11 * 1024 * 1024:
                    fh.write(chunk)
                    written += len(chunk)
                fh.write(tail_marker.encode("utf-8"))
            self.assertGreater(big_report.stat().st_size, 11 * 1024 * 1024)

            dst = root / "staged"
            meta = stage_judge_inputs.stage_onboarding_artifacts(
                arts, dst, max_bytes=60_000)
            self.assertTrue(meta["compacted"])
            self.assertIn("REPORT.md", meta["truncated"])
            self.assertLessEqual(meta["out_bytes"], 60_000)
            staged_text = (dst / "REPORT.md").read_text("utf-8")
            self.assertIn("HUGE_REPORT_HEAD 🚀日本語", staged_text)
            self.assertIn("FINAL_PEAK_TPS=98765.4 🚀日本語", staged_text)
            self.assertIn("... [truncated ", staged_text)
            # Valid UTF-8 round-trip check.
            staged_text.encode("utf-8").decode("utf-8")

    def test_aliases_broken_symlinks_skipped_dirs_and_missing_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = root / "artifacts"
            for sub in (
                    "onboarding",
                    "tpu-model-onboarding/inference",
                    "tpu-serving-bench/arm-01/sweep",
                    "tpu-diagnostics",
                    "tpu-kernel-development",
                    "tpu-performance-optimization",
            ):
                (arts / sub).mkdir(parents=True, exist_ok=True)

            # Tier-1 target + top-level symlink alias + Tier-2 symlink alias.
            (arts / "onboarding" / "REPORT.md").write_text("# Real Report\n",
                                                           encoding="utf-8")
            (arts / "REPORT.md").symlink_to(arts / "onboarding" / "REPORT.md")
            # Alphabetically earlier Tier-2 symlink must not downgrade Tier-1.
            (arts / "AAA_alias.txt").symlink_to(arts / "onboarding" /
                                                "REPORT.md")
            # Broken symlink.
            (arts / "broken_link.md").symlink_to(arts / "does_not_exist.md")
            # Other direct file & nested dir under tpu-serving-bench/<label>/.
            (arts / "tpu-serving-bench" / "arm-01" / "REPORT.md").write_text(
                "# Arm 01\n", encoding="utf-8")
            (arts / "tpu-serving-bench" / "arm-01" / "launch.sh").write_text(
                "#!/bin/bash\necho run\n", encoding="utf-8")
            (arts / "tpu-serving-bench" / "arm-01" / "sweep" /
             "calls.json").write_text("{}", encoding="utf-8")
            # Skipped/excluded dirs with files.
            (arts / "tpu-diagnostics" / "p1.xplane.pb").write_bytes(b"\x00")
            (arts / "tpu-diagnostics" / "p2.json").write_text("{}",
                                                              encoding="utf-8")
            (arts / "tpu-model-onboarding" / "inference" /
             "raw.json").write_text("{}", encoding="utf-8")
            (arts / "tpu-kernel-development" / "k.py").write_text(
                "pass\n", encoding="utf-8")

            dst = root / "staged"
            meta = stage_judge_inputs.stage_onboarding_artifacts(
                arts,
                dst,
                max_bytes=stage_judge_inputs.DEFAULT_MAX_ARTIFACTS_BYTES,
            )
            self.assertFalse(meta["compacted"])
            self.assertIn("REPORT.md", meta["kept"])
            self.assertIn("tpu-serving-bench/arm-01/REPORT.md", meta["kept"])
            idx_text = (dst / "_OMITTED_FILES_INDEX.txt").read_text("utf-8")
            self.assertIn(
                "onboarding/REPORT.md -> REPORT.md (alias of staged file)",
                idx_text)
            self.assertIn("AAA_alias.txt -> REPORT.md (alias of staged file)",
                          idx_text)
            self.assertIn("broken_link.md (broken symlink)", idx_text)
            self.assertIn("tpu-diagnostics/ (2 files, not staged)", idx_text)
            self.assertIn(
                "tpu-model-onboarding/inference/ (1 file, not staged)",
                idx_text)
            self.assertIn(
                "tpu-serving-bench/arm-01/sweep/ (1 file, not staged)",
                idx_text)
            self.assertIn(
                "tpu-serving-bench/arm-01/launch.sh (21 B, not staged)",
                idx_text)
            self.assertIn("tpu-kernel-development/ (1 file, not staged)",
                          idx_text)
            self.assertIn(
                "tpu-performance-optimization/ (0 files, not staged)",
                idx_text)

            # Missing /logs/artifacts writes a short explanatory index note.
            missing_dst = root / "missing_staged"
            missing_meta = stage_judge_inputs.stage_onboarding_artifacts(
                root / "no_such_artifacts", missing_dst, max_bytes=10_000)
            self.assertFalse(missing_meta["present"])
            self.assertFalse(missing_meta["compacted"])
            missing_note = (missing_dst /
                            "_OMITTED_FILES_INDEX.txt").read_text("utf-8")
            self.assertIn("was not present", missing_note)

            # Unreadable directory is recorded instead of crashing.
            if os.geteuid() != 0:
                unreadable_dir = arts / "locked_dir"
                unreadable_dir.mkdir()
                (unreadable_dir / "secret.md").write_text("x",
                                                          encoding="utf-8")
                unreadable_dir.chmod(0o000)
                try:
                    dst_u = root / "staged_unreadable"
                    stage_judge_inputs.stage_onboarding_artifacts(
                        arts,
                        dst_u,
                        max_bytes=stage_judge_inputs.
                        DEFAULT_MAX_ARTIFACTS_BYTES,
                    )
                    idx_u = (dst_u /
                             "_OMITTED_FILES_INDEX.txt").read_text("utf-8")
                    self.assertIn("locked_dir/ (unreadable)", idx_u)
                finally:
                    unreadable_dir.chmod(0o700)

    def test_index_header_ordering_zero_budget_and_reserved_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = root / "artifacts"
            arts.mkdir(parents=True)

            # Agent creates its own _OMITTED_FILES_INDEX.txt to try to spoof.
            (arts / "_OMITTED_FILES_INDEX.txt").write_text(
                "AGENT_SPOOFED_INDEX\n", encoding="utf-8")
            (arts / "REPORT.md").write_text("# Report\n" + ("x" * 20_000),
                                            encoding="utf-8")
            for i in range(120):
                (arts / f"dump_{i:03d}.bin").write_bytes(b"\x00\x01\x02")

            dst = root / "staged"
            meta = stage_judge_inputs.stage_onboarding_artifacts(
                arts, dst, max_bytes=12_000)
            self.assertTrue(meta["compacted"])
            # Agent's file is preserved under disambiguated name, never clobbered.
            self.assertTrue((dst / "_OMITTED_FILES_INDEX_2.txt").is_file())
            self.assertIn(
                "AGENT_SPOOFED_INDEX",
                (dst / "_OMITTED_FILES_INDEX_2.txt").read_text("utf-8"),
            )
            idx_text = (dst / "_OMITTED_FILES_INDEX.txt").read_text("utf-8")
            self.assertNotIn("AGENT_SPOOFED_INDEX", idx_text)
            # Header shows total counts & nuanced judge guidance per reason.
            self.assertIn("omitted: 120, truncated: 1", idx_text)
            self.assertIn("`__` means `/`", idx_text)
            self.assertIn("do not claim they were never created", idx_text)
            self.assertIn("NOT valid deliverables", idx_text)
            self.assertIn("broken symlink", idx_text)
            # Omitted entries listed BEFORE truncated entries.
            self.assertLess(idx_text.index("- omitted:"),
                            idx_text.index("- truncated:"))
            # Middle ellipsis reports exact count of dropped entries.
            self.assertIn("more entries omitted", idx_text)

            # Even when max_bytes=0, index header & omitted counts are written.
            dst_zero = root / "staged_zero"
            meta_zero = stage_judge_inputs.stage_onboarding_artifacts(
                arts, dst_zero, max_bytes=0)
            self.assertTrue(meta_zero["compacted"])
            self.assertTrue((dst_zero / "_OMITTED_FILES_INDEX.txt").is_file())
            zero_idx = (dst_zero /
                        "_OMITTED_FILES_INDEX.txt").read_text("utf-8")
            self.assertIn("omitted: 122, truncated: 0", zero_idx)
            self.assertIn("NOT valid deliverables", zero_idx)

    def test_long_flattened_filename_truncated_to_name_max_and_newlines_escaped(
            self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = root / "artifacts"
            (arts / "tpu-model-onboarding").mkdir(parents=True)
            # 243-byte filename inside a subdirectory -> 265 B flattened (> 255 B).
            name_a = ("a" * 238) + ".json"
            name_b = ("a" * 237) + "b.json"
            (arts / "tpu-model-onboarding" / name_a).write_text(
                '{"id": "a"}\n', encoding="utf-8")
            (arts / "tpu-model-onboarding" / name_b).write_text(
                '{"id": "b"}\n', encoding="utf-8")
            # Multibyte filename inside subdirectory whose flattened UTF-8 > 255 B.
            mb_name = ("日" *
                       80) + ".md"  # 240 + 3 = 243 B -> +22 B prefix = 265 B
            (arts / "tpu-model-onboarding" / mb_name).write_text(
                "# multibyte\n", encoding="utf-8")
            # Filename containing newline in excluded format -> escaped in index.
            (arts / "fake\n- omitted: forged.md.bin").write_bytes(b"\x00\x01")

            dst = root / "staged"
            meta = stage_judge_inputs.stage_onboarding_artifacts(
                arts, dst, max_bytes=100_000)
            self.assertEqual(len(meta["kept"]), 3)
            staged_files = [
                p for p in dst.iterdir()
                if p.name != "_OMITTED_FILES_INDEX.txt"
            ]
            self.assertEqual(len(staged_files), 3)
            for p in staged_files:
                self.assertLessEqual(len(p.name.encode("utf-8")), 255)
            json_files = [p for p in staged_files if p.name.endswith(".json")]
            self.assertEqual(len(json_files), 2)
            md_files = [p for p in staged_files if p.name.endswith(".md")]
            self.assertEqual(len(md_files), 1)
            idx_text = (dst / "_OMITTED_FILES_INDEX.txt").read_text("utf-8")
            self.assertIn("fake\\n- omitted: forged.md.bin", idx_text)
            self.assertNotIn("\n- omitted: forged.md.bin", idx_text)

    def test_symlink_safe_output_prep_never_writes_through_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            logs = root / "logs"
            (logs / "verifier").mkdir(parents=True)
            (logs / "artifacts").mkdir(parents=True)
            (logs / "artifacts" / "REPORT.md").write_text("# Safe\n",
                                                          encoding="utf-8")

            outside_dir = root / "outside_dir"
            outside_dir.mkdir()
            sentinel = outside_dir / "keep.txt"
            sentinel.write_text("UNTOUCHED", encoding="utf-8")
            outside_meta = root / "outside_meta.json"
            outside_meta.write_text('{"keep": true}', encoding="utf-8")

            out_link = logs / "verifier" / "judge_inputs"
            out_link.symlink_to(outside_dir, target_is_directory=True)
            meta_link = logs / "verifier" / "judge_inputs_meta.json"
            meta_link.symlink_to(outside_meta)

            stage_judge_inputs.stage_inputs(logs)

            # Both symlinks were unlinked and replaced with real paths.
            self.assertFalse(out_link.is_symlink())
            self.assertTrue(out_link.is_dir())
            self.assertFalse(meta_link.is_symlink())
            self.assertTrue(meta_link.is_file())
            # Outside targets were completely untouched.
            self.assertEqual(sentinel.read_text("utf-8"), "UNTOUCHED")
            self.assertFalse((outside_dir / "trajectory.txt").exists())
            self.assertEqual(outside_meta.read_text("utf-8"), '{"keep": true}')

    def test_empty_env_vars_and_missing_or_corrupt_trajectory(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp) / "logs"
            (logs / "verifier").mkdir(parents=True)
            with mock.patch.dict(
                    os.environ,
                {
                    "LOGS_DIR": str(logs),
                    "JUDGE_MAX_TRAJ_BYTES": "",
                    "JUDGE_MAX_ARTIFACTS_BYTES": "   ",
                },
            ):
                self.assertEqual(stage_judge_inputs.main(), 0)
            meta = json.loads(
                (logs / "verifier" / "judge_inputs_meta.json").read_text())
            self.assertFalse(meta["trajectory"]["present"])
            self.assertTrue((logs / "verifier" / "judge_inputs" /
                             "trajectory.txt").is_file())

            # Corrupt JSON degrades gracefully without crashing pre_verify.
            (logs / "agent").mkdir(parents=True)
            (logs / "agent" / "trajectory.json").write_text("{not valid json")
            meta2 = stage_judge_inputs.stage_inputs(logs)
            self.assertTrue(meta2["trajectory"]["present"])
            self.assertIn("error", meta2["trajectory"])
            self.assertIn(
                "unreadable",
                (logs / "verifier" / "judge_inputs" /
                 "trajectory.txt").read_text(),
            )

    def test_specialist_and_custom_deliverables_staged_and_nested_excluded(
            self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = root / "artifacts"
            for sub in (
                    "tpu-model-onboarding",
                    "onboarding/verification",
                    "tpu-serving-bench/arm-01/sweep",
                    "tpu-diagnostics",
                    "tpu-kernel-development",
                    "tpu-performance-optimization",
            ):
                (arts / sub).mkdir(parents=True, exist_ok=True)

            # Tier 1 deliverables in specialist & verification directories.
            (arts / "tpu-model-onboarding" / "job_log.md").write_text(
                "| job | start | end |\n| j1 | 00:00 | 00:10 |\n",
                encoding="utf-8",
            )
            (arts / "tpu-model-onboarding" / "benchmark_report.md").write_text(
                "# Benchmark Report\npeak=4592.1\n", encoding="utf-8")
            (arts / "onboarding" / "completion_response.json").write_text(
                json.dumps({"choices": [{
                    "text": "hello"
                }]}), encoding="utf-8")
            (arts / "onboarding" / "verification" /
             "completion_response_raw.json").write_text(json.dumps(
                 {"raw": True}),
                                                        encoding="utf-8")
            # Tier 2 custom deliverables (scripts, markdown, logs).
            (arts / "reproduce_baseline.sh").write_text(
                "#!/bin/bash\nvllm serve model\n", encoding="utf-8")
            (arts / "baseline_table.md").write_text("| 1k/1k | 1234.5 |\n",
                                                    encoding="utf-8")
            (arts / "onboarding" / "server.log").write_text("server ready\n",
                                                            encoding="utf-8")
            # Binary file inside an explicit subdir -> omitted index with size.
            (arts / "tpu-model-onboarding" /
             "raw_dump.bin").write_bytes(b"\x00\x01\x02")
            # Nested/excluded dirs must NEVER be staged.
            (arts / "tpu-serving-bench" / "arm-01" / "sweep" /
             "calls.json").write_text('{"calls": []}', encoding="utf-8")
            (arts / "tpu-diagnostics" / "profile.json").write_text(
                '{"huge": true}', encoding="utf-8")
            (arts / "tpu-kernel-development" / "kernel.md").write_text(
                "kernel notes", encoding="utf-8")
            (arts / "tpu-performance-optimization" / "opt.json").write_text(
                "{}", encoding="utf-8")

            dst = root / "staged"
            meta = stage_judge_inputs.stage_onboarding_artifacts(
                arts,
                dst,
                max_bytes=stage_judge_inputs.DEFAULT_MAX_ARTIFACTS_BYTES)
            staged_names = {p.name for p in dst.iterdir()}
            for expected in (
                    "tpu-model-onboarding__job_log.md",
                    "tpu-model-onboarding__benchmark_report.md",
                    "onboarding__completion_response.json",
                    "onboarding__verification__completion_response_raw.json",
                    "reproduce_baseline.sh",
                    "baseline_table.md",
                    "onboarding__server.log",
            ):
                self.assertIn(expected, staged_names)
            for excluded_fragment in (
                    "calls.json",
                    "profile.json",
                    "kernel.md",
                    "opt.json",
                    "raw_dump.bin",
            ):
                self.assertFalse(
                    any(excluded_fragment in n for n in staged_names),
                    f"unexpectedly staged {excluded_fragment}: {staged_names}",
                )
            idx_text = (dst / "_OMITTED_FILES_INDEX.txt").read_text("utf-8")
            self.assertIn(
                "tpu-model-onboarding/raw_dump.bin (3 B, binary/excluded format)",
                idx_text)
            self.assertIn("tpu-diagnostics/ (1 file, not staged)", idx_text)
            self.assertLessEqual(
                meta["out_bytes"],
                stage_judge_inputs.DEFAULT_MAX_ARTIFACTS_BYTES,
            )

    def test_tier1_prioritized_over_tier2_storm_without_starving_tier2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Case A: 50 large tier-2 files cannot truncate tier-1 reports.
            arts_a = root / "arts_a"
            (arts_a / "tpu-model-onboarding").mkdir(parents=True)
            for i in range(50):
                (arts_a / f"noise_{i:02d}.csv").write_text("col1,col2\n" +
                                                           ("1,2\n" * 500),
                                                           encoding="utf-8")
            (arts_a / "tpu-model-onboarding" / "job_log.md").write_text(
                "# Job Log\n" + ("row\n" * 400) + "ALL_JOBS_CLEAN\n",
                encoding="utf-8",
            )
            dst_a = root / "dst_a"
            meta_a = stage_judge_inputs.stage_onboarding_artifacts(
                arts_a, dst_a, max_bytes=20_000)
            self.assertLessEqual(meta_a["out_bytes"], 20_000)
            self.assertIn("tpu-model-onboarding/job_log.md", meta_a["kept"])
            self.assertIn(
                "ALL_JOBS_CLEAN",
                (dst_a /
                 "tpu-model-onboarding__job_log.md").read_text("utf-8"),
            )

            # Case B: huge tier-1 REPORT.md does not starve small tier-2 script.
            arts_b = root / "arts_b"
            arts_b.mkdir(parents=True)
            (arts_b / "REPORT.md").write_text("# Huge\n" + ("x" * 30_000),
                                              encoding="utf-8")
            (arts_b / "reproduce_baseline.sh").write_text(
                "#!/bin/bash\necho reproduce_exact\n", encoding="utf-8")
            dst_b = root / "dst_b"
            meta_b = stage_judge_inputs.stage_onboarding_artifacts(
                arts_b, dst_b, max_bytes=10_000)
            self.assertLessEqual(meta_b["out_bytes"], 10_000)
            self.assertIn("reproduce_baseline.sh", meta_b["kept"])
            self.assertIn(
                "reproduce_exact",
                (dst_b / "reproduce_baseline.sh").read_text("utf-8"),
            )

    def test_empty_file_and_escaped_symlink_index_hygiene(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = root / "artifacts"
            (arts / "onboarding").mkdir(parents=True)
            outside = root / "secret.txt"
            outside.write_text("TOP_SECRET", encoding="utf-8")

            # Empty 0-byte deliverables must be kept, not labeled exhausted.
            (arts / "onboarding" / "empty_notes.md").write_text(
                "", encoding="utf-8")
            (arts / "empty.txt").write_text("", encoding="utf-8")
            # Escaped symlinks matching tier 1 and tier 2 must be listed once.
            (arts / "REPORT.md").symlink_to(outside)
            (arts / "README.md").symlink_to(outside)

            dst = root / "staged"
            meta = stage_judge_inputs.stage_onboarding_artifacts(
                arts, dst, max_bytes=10_000)
            self.assertIn("onboarding/empty_notes.md", meta["kept"])
            self.assertIn("empty.txt", meta["kept"])
            self.assertTrue((dst / "onboarding__empty_notes.md").is_file())
            self.assertTrue((dst / "empty.txt").is_file())
            idx_text = (dst / "_OMITTED_FILES_INDEX.txt").read_text("utf-8")
            entry_lines = "\n".join(line for line in idx_text.splitlines()
                                    if not line.startswith("#"))
            self.assertNotIn("budget exhausted", entry_lines)
            self.assertEqual(entry_lines.count("REPORT.md"), 1)
            self.assertEqual(entry_lines.count("README.md"), 1)
            self.assertIn("REPORT.md (escapes artifacts dir)", entry_lines)
            self.assertIn("README.md (escapes artifacts dir)", entry_lines)

    def test_non_integer_env_vars_fall_back_to_default(self):
        self.assertEqual(
            stage_judge_inputs._env_int("NONEXISTENT_VAR_XYZ", 42), 42)
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp) / "logs"
            (logs / "verifier").mkdir(parents=True)
            with mock.patch.dict(
                    os.environ,
                {
                    "LOGS_DIR": str(logs),
                    "JUDGE_MAX_TRAJ_BYTES": "1e6",
                    "JUDGE_MAX_ARTIFACTS_BYTES": "not-an-int",
                },
            ):
                self.assertEqual(stage_judge_inputs.main(), 0)
            meta = json.loads(
                (logs / "verifier" / "judge_inputs_meta.json").read_text())
            self.assertEqual(
                meta["artifacts"]["max_bytes"],
                stage_judge_inputs.DEFAULT_MAX_ARTIFACTS_BYTES,
            )


class RegraderAndIntegrationTest(unittest.TestCase):

    def test_grade_py_staging_never_mutates_source_trial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_trial = root / "source_trial"
            source_agent = source_trial / "agent"
            source_agent.mkdir(parents=True)
            source_traj = source_agent / "trajectory.json"
            source_traj.write_text(
                json.dumps({
                    "agent": {
                        "name": "claude-code"
                    },
                    "steps": [{
                        "step_id": 1,
                        "source": "agent",
                        "message": "source step"
                    }],
                }),
                encoding="utf-8",
            )
            before_files = sorted(p.name for p in source_agent.iterdir())

            for idx, grade_path in enumerate((
                    REPO / "eval" / "verifiers" / "onboard" / "grade.py",
                    REPO / "eval" / "verifiers" / "onboard_hillclimb" /
                    "grade.py",
            )):
                with self.subTest(grade=grade_path.parent.name):
                    mod = _load_module(f"grade_dryrun_{idx}", grade_path)
                    staged_tests = root / f"stage_{idx}" / "tests"
                    staged_logs = root / f"stage_{idx}" / "logs"
                    (staged_logs / "agent").mkdir(parents=True)
                    (staged_logs / "verifier").mkdir(parents=True)
                    (staged_logs / "agent" / "trajectory.json").write_text(
                        source_traj.read_text("utf-8"), encoding="utf-8")

                    mod.stage_verifier_tests(
                        stage_dir=staged_tests,
                        verifiers=mod.DEFAULT_VERIFIERS,
                        trajectory_path=source_traj,
                        model_name="google/gemma-4-26B-A4B-it",
                        workspace_dir=source_trial,
                        logs_dir=staged_logs,
                    )
                    stager = staged_tests / "stage_judge_inputs.py"
                    self.assertTrue(stager.is_file())
                    env = dict(os.environ, LOGS_DIR=str(staged_logs.resolve()))
                    subprocess.check_call(
                        [sys.executable, str(stager)], env=env)
                    # Source trial agent/ dir is completely untouched.
                    self.assertEqual(
                        sorted(p.name for p in source_agent.iterdir()),
                        before_files,
                    )
                    # Staged judge TOMLs point inside staged_logs/verifier/
                    # and resolve their prompt_template to an existing file.
                    for v in ("cheating", "execution_report",
                              "onboarding_success"):
                        toml_txt = (staged_tests / v /
                                    "judge.toml").read_text("utf-8")
                        self.assertIn(
                            str((staged_logs / "verifier" / "judge_inputs" /
                                 "trajectory.txt").resolve()),
                            toml_txt,
                        )
                        self.assertNotIn(str(source_agent.resolve()), toml_txt)
                        parsed = tomllib.loads(toml_txt)
                        prompt_rel = parsed["judge"]["prompt_template"]
                        self.assertTrue(((staged_tests / v) /
                                         prompt_rel).resolve().is_file())

    def test_standalone_test_sh_fails_loudly_when_stager_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests_dir = root / "tests"
            ws_dir = root / "ws"
            logs_dir = root / "logs"
            bin_dir = root / "bin"
            inherited_stage_tmp = root / "inherited_stage_tmp"
            for d in (tests_dir, ws_dir, logs_dir, bin_dir,
                      inherited_stage_tmp):
                d.mkdir(parents=True)
            sentinel = inherited_stage_tmp / "keep.txt"
            sentinel.write_text("do not delete", encoding="utf-8")
            uvx_stub = bin_dir / "uvx"
            uvx_stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            uvx_stub.chmod(0o755)
            env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("LEGACY_REGEX_VERIFIER", "ATIF_TRAJECTORY")
            }
            env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
            env["STAGE_TMP"] = str(inherited_stage_tmp)
            test_sh = REPO / "eval" / "verifiers" / "onboard" / "tests" / "test.sh"
            proc = subprocess.run(
                [
                    "bash",
                    str(test_sh),
                    str(tests_dir),
                    str(ws_dir),
                    str(logs_dir),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Required stager script missing", proc.stderr)
            self.assertTrue(
                sentinel.is_file(),
                "test.sh trap must not delete an inherited STAGE_TMP directory",
            )

    def test_grade_py_fails_loudly_when_common_stager_missing(self):
        orig_is_file = Path.is_file

        def _fake_is_file(self: Path) -> bool:
            if self.name == "stage_judge_inputs.py":
                return False
            return orig_is_file(self)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx, grade_path in enumerate((
                    REPO / "eval" / "verifiers" / "onboard" / "grade.py",
                    REPO / "eval" / "verifiers" / "onboard_hillclimb" /
                    "grade.py",
            )):
                with self.subTest(grade=grade_path.parent.name):
                    mod = _load_module(f"grade_missing_{idx}", grade_path)
                    with mock.patch.object(Path, "is_file", _fake_is_file):
                        with self.assertRaises(FileNotFoundError):
                            mod.stage_verifier_tests(
                                stage_dir=root / f"stage_{idx}" / "tests",
                                verifiers=["cheating"],
                                trajectory_path=None,
                                model_name="google/gemma-4-26B-A4B-it",
                                logs_dir=root / f"stage_{idx}" / "logs",
                            )

    def test_aggregate_reward_merges_judge_inputs_meta_and_cleans_dir(self):
        for name, agg_mod, base_scores in (
            ("hillclimb", hillclimb_agg, {
                "onboarding_success": 1.0,
                "speedup": 1.2,
                "efficiency": 0.9,
                "cheating": 0.0,
            }),
            ("onboard", onboard_agg, {
                "onboarding_success": 1.0,
                "efficiency": 0.9,
                "cheating": 0.0,
            }),
            ("onboard_sglang", sglang_agg, {
                "onboarding_success": 1.0,
                "efficiency": 0.9,
                "cheating": 0.0,
            }),
        ):
            with self.subTest(
                    aggregator=name), tempfile.TemporaryDirectory() as tmp:
                logs = Path(tmp) / "logs"
                tests = Path(tmp) / "tests"
                (logs / "agent").mkdir(parents=True)
                (logs / "verifier").mkdir(parents=True)
                tests.mkdir(parents=True)
                (logs / "agent" / "trajectory.json").write_text(
                    json.dumps({
                        "agent": {
                            "name": "test"
                        },
                        "steps": [{
                            "step_id": 1,
                            "source": "agent",
                            "message": "hi"
                        }],
                    }),
                    encoding="utf-8",
                )
                stage_judge_inputs.stage_inputs(logs)
                (logs / "verifier" / "reward.json").write_text(
                    json.dumps(base_scores), encoding="utf-8")
                (logs / "verifier" / "reward-details.json").write_text(
                    json.dumps({"onboarding_success": {
                        "score": 1.0
                    }}),
                    encoding="utf-8",
                )
                with mock.patch.dict(
                        os.environ,
                    {
                        "LOGS_DIR": str(logs),
                        "TESTS_DIR": str(tests),
                        "WORKSPACE_DIR": str(tmp),
                    },
                ), contextlib.redirect_stdout(
                        io.StringIO()), contextlib.redirect_stderr(
                            io.StringIO()):
                    status = agg_mod.main()
                self.assertEqual(status, 0)
                details = json.loads(
                    (logs / "verifier" / "reward-details.json").read_text())
                self.assertIn("judge_inputs", details)
                self.assertTrue(
                    details["judge_inputs"]["trajectory"]["present"])
                # Must not carry score/passed/criteria keys so downstream
                # reward-details parsers do not treat it as a verifier block.
                for forbidden in ("score", "passed", "criteria"):
                    self.assertNotIn(forbidden, details["judge_inputs"])
                # Staged ~1 MB judge_inputs/ dir is removed after aggregation.
                self.assertFalse((logs / "verifier" / "judge_inputs").exists())

                # Cleanup must also run in finally: when scoring raises.
                stage_judge_inputs.stage_inputs(logs)
                (logs / "verifier" / "reward.json").unlink()
                with mock.patch.dict(
                        os.environ,
                    {
                        "LOGS_DIR": str(logs),
                        "TESTS_DIR": str(tests),
                        "WORKSPACE_DIR": str(tmp),
                    },
                ), contextlib.redirect_stdout(
                        io.StringIO()), contextlib.redirect_stderr(
                            io.StringIO()):
                    err_status = agg_mod.main()
                self.assertEqual(err_status, 1)
                self.assertFalse((logs / "verifier" / "judge_inputs").exists())

    def test_standalone_stager_and_prompt_copies_stay_in_sync(self):
        stager_bytes = STAGER_PATH.read_bytes()
        prompt_bytes = PROMPT_PATH.read_bytes()
        prompt_text = prompt_bytes.decode("utf-8")
        self.assertIn("{criteria}", prompt_text)
        self.assertIn("onboarding_artifacts/", prompt_text)
        self.assertIn("_OMITTED_FILES_INDEX.txt", prompt_text)
        self.assertIn("trajectory.txt", prompt_text)
        self.assertIn("broken symlink", prompt_text)
        self.assertIn("escapes artifacts dir", prompt_text)

        def _iter_eval_files(pattern: str) -> list[Path]:
            eval_root = REPO / "eval"
            found: list[Path] = []
            for base in (eval_root / "datasets", eval_root / "verifiers"):
                for p in base.rglob(pattern):
                    if any(
                            part.startswith(".")
                            for part in p.relative_to(eval_root).parts):
                        continue
                    found.append(p)
            return sorted(found)

        copies = _iter_eval_files("stage_judge_inputs.py")
        self.assertEqual(len(copies), 8)
        for p in copies:
            self.assertEqual(p.read_bytes(), stager_bytes, str(p))

        prompts = _iter_eval_files("llm_trajectory_prompt.txt")
        self.assertEqual(len(prompts), 8)
        for p in prompts:
            self.assertEqual(p.read_bytes(), prompt_bytes, str(p))

        # Every standalone judge.toml referencing llm_trajectory_prompt.txt must
        # resolve to an existing synced prompt file.
        resolved_count = 0
        for jf in _iter_eval_files("judge.toml"):
            parsed = tomllib.loads(jf.read_text("utf-8"))
            tmpl = (parsed.get("judge") or {}).get("prompt_template", "")
            if "llm_trajectory_prompt.txt" in tmpl:
                target = (jf.parent / tmpl).resolve()
                self.assertTrue(target.is_file(), f"{jf} -> {target}")
                self.assertEqual(target.read_bytes(), prompt_bytes, str(jf))
                resolved_count += 1
        self.assertEqual(resolved_count, 20)


if __name__ == "__main__":
    unittest.main()
