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
"""Runs the stdlib-only serving hill-climb gate tests in CI test discovery."""

import importlib.util
import unittest
from pathlib import Path

_HILLCLIMB_TEST = (Path(__file__).resolve().parents[1] / "scripts" /
                   "close-gaps" / "arm_gates_test.py")
_LESSONS_OOM_TEST = (Path(__file__).resolve().parents[1] / "scripts" /
                     "close-gaps" / "arm_lessons_oom_test.py")


def _load_script_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_hillclimb_test = _load_script_module("hillclimb_test", _HILLCLIMB_TEST)
_lessons_oom_test = _load_script_module("lessons_oom_test", _LESSONS_OOM_TEST)


class TestTorchTpuOom(_lessons_oom_test.TorchTpuOomTest):
    """Wire TorchTpuOomTest into package discovery."""


class TestHillclimbMetricsAndHistory(_hillclimb_test.MetricsAndHistoryTest):
    """Wire MetricsAndHistoryTest into package discovery."""


class TestHillclimbDisaggGates(_hillclimb_test.DisaggGatesAndReplayTest):
    """Wire DisaggGatesAndReplayTest into package discovery."""


class TestHillclimbSourceAudit(_hillclimb_test.SourceAuditAndMicrobenchTest):
    """Wire SourceAuditAndMicrobenchTest into package discovery."""


class TestHillclimbRooflinePredictor(_hillclimb_test.RooflineAndPredictorTest):
    """Wire RooflineAndPredictorTest into package discovery."""


class TestHillclimbCli(_hillclimb_test.HillclimbCliAllSubcommandsTest):
    """Wire HillclimbCliAllSubcommandsTest into package discovery."""


class TestHillclimbVerdictAndScope(_hillclimb_test.VerdictAndScopeRulesTest):
    """Wire VerdictAndScopeRulesTest into package discovery."""


class TestPacksWatchdogsAndCalibrationGuards(
        _hillclimb_test.PacksWatchdogsAndCalibrationGuardsTest):
    """Wire PacksWatchdogsAndCalibrationGuardsTest into package discovery."""


_PIPELINE_TEST = (Path(__file__).resolve().parents[1] / "scripts" /
                  "tpu-sharding" / "pipeline_test.py")

try:
    import pandas  # noqa: F401
    _pipeline_test = _load_script_module("pipeline_test", _PIPELINE_TEST)

    class TestOpClassesPacks(_pipeline_test.OpClassesTest):
        """Wire OpClassesTest into package discovery."""
except ImportError:
    pass


class TestHillclimbPortedFixes(_hillclimb_test.PortedFixesTest):
    """Wire PortedFixesTest into package discovery."""


_TPU_SHARDING = Path(
    __file__).resolve().parents[1] / "scripts" / "tpu-sharding"

_fast_stack_test = _load_script_module("fast_stack_test",
                                       _TPU_SHARDING / "fast_stack_test.py")
_hypotheses_test = _load_script_module("hypotheses_test",
                                       _TPU_SHARDING / "hypotheses_test.py")
_stack_recipe_test = _load_script_module(
    "stack_recipe_test", _TPU_SHARDING / "stack_recipe_test.py")
try:
    import pandas  # noqa: F401,F811
    _HAS_PANDAS = True
except ImportError:
    _HAS_PANDAS = False
# The suites that read the events fixtures run analyze.py, which needs
# pandas; CI's requirements do not install it, so say they were skipped.
_NEEDS_PANDAS = unittest.skipUnless(
    _HAS_PANDAS, "needs pandas (the tpu-sharding events fixtures)")


class TestServingLaneBundle(_fast_stack_test.FastStackBundleTest):
    """Wire FastStackBundleTest into package discovery."""


@_NEEDS_PANDAS
class TestServingLaneBundleInPropose(_fast_stack_test.ProposeWithBundleTest):
    """Wire ProposeWithBundleTest into package discovery."""


class TestServingLaneLeverParser(_hypotheses_test.ParseLeverTest):
    """Wire ParseLeverTest into package discovery."""


class TestServingLaneStackRecipe(_stack_recipe_test.StackRecipeTest):
    """Wire StackRecipeTest into package discovery."""


@_NEEDS_PANDAS
class TestServingLaneHypothesisVetting(_hypotheses_test.VetTest):
    """Wire VetTest into package discovery."""


_HILL_CLIMB_MD = (Path(__file__).resolve().parents[1] / "references" /
                  "tpu-agent" / "hill-climb.md")


class TestServingLaneClusterFailures(unittest.TestCase):
    """A wave the cluster never ran is not a lever failure (step 4.6)."""

    def setUp(self):
        self.text = " ".join(_HILL_CLIMB_MD.read_text().split())

    def test_unadmitted_wave_is_resent_not_bisected(self):
        for phrase in (
                "An arm the cluster did not run measured nothing.",
                "re-send only those arms (keep every arm that measured) when a"
                " slot is free, at most twice per wave and 4 times per session",
                "Never follow `bisection_plan`, and never record a member `not a"
                " win` or `blocked:<check>`, on that result.",
                "not measured: cluster (<reason>)",
        ):
            self.assertIn(phrase, self.text)

    def test_cluster_failure_needs_scheduler_evidence(self):
        # A missing log, an image pull failure or a crash is the arm's own
        # startup failure: it must not be re-sent as a cluster failure.
        self.assertIn("the scheduler showing its job never ran", self.text)
        self.assertIn(
            "`blocked` for no free slot (not for a backend that lacks slot"
            " support or `isolated_container_jobs`)", self.text)
        self.assertIn("Check each arm, not only the request's `status`",
                      self.text)
        self.assertIn(
            "This includes the `baseline: true` arm, which does not trigger"
            " the stop rule for a `failed` baseline arm above.", self.text)
        self.assertIn("no server log shows an engine error", self.text)
        self.assertIn("A missing log alone is not that evidence.", self.text)
        self.assertIn(
            "`OOMKilled` or `CrashLoopBackOff` is the arm's own startup"
            " failure (`on_startup_failure` below), not the cluster's, even"
            " with no traceback in its server log.", self.text)

    def test_image_pull_failure_stops_the_wave_without_bisecting(self):
        # Every arm runs the same pinned image: neither a re-send nor a
        # knob bisection can fix a pull failure.
        for phrase in (
                "An image pull failure (`ErrImagePull`, `ImagePullBackOff`)"
                " is neither the cluster's nor the arm's",
                "Stop that wave as an image failure: record each arm it hit"
                " `blocked:image <reason>`, re-send nothing, follow no"
                " `bisection_plan`, record no member `not a win`",
                "Its job started no server, so it is not one of the lane's 3"
                " starts.",
                "so it does not count, nor does a job whose image never"
                " pulled",
        ):
            self.assertIn(phrase, self.text)

    def test_review_nits_on_the_fp8_and_bundle_text(self):
        for phrase in (
                "except as **MTP and precision in one failed bundle** and"
                " **Online FP8 out of HBM at warmup** below say.",
                "with `gpu_memory_utilization` set to the retry's value in"
                " each entry of its `deployments` list",
        ):
            self.assertIn(phrase, self.text)

    def test_companion_plan_is_passed_unchanged(self):
        # Editing another measurement's plan by hand can leave its `queue`
        # and `shapes` out of step; only the comparison is narrowed.
        self.assertIn(
            "A `plan` overrides `points` and `shapes`: pass it unchanged"
            " (never edit another measurement's plan) and compare only the"
            " target points' cells.", self.text)

    def test_bundle_eval_never_scores_its_own_baseline(self):
        for phrase in (
                "as `export A=1 B=2 && ` before its serve command",
                "first send a baseline-only eval"
                " (`label: serving-r<round>-baseline-accuracy`, only the"
                " `baseline: true` arm",
                "pass that baseline arm's `{score, stderr, n, eval_cmd,"
                " source}` as the `baseline` object in"
                " `serving-r<round>-bundle-accuracy`",
        ):
            self.assertIn(phrase, self.text)
        pkg = _HILL_CLIMB_MD.parents[2]
        bench_agent = " ".join((pkg / "agents/tpu-serving-bench.md").read_text(
            encoding="utf-8").split())
        accuracy_ref = " ".join(
            (pkg / "references/tpu-serving-bench/accuracy.md").read_text(
                encoding="utf-8").split())
        self.assertIn("`baseline: true` arm alone to record a baseline score",
                      bench_agent)
        self.assertIn("For a baseline-only eval (no stack arm)", accuracy_ref)

    def test_cluster_resends_are_capped_across_lane_runs(self):
        self.assertIn(
            "except an arm recorded that way twice this session, which is"
            " dropped for the session", self.text)

    def test_every_lane_request_has_its_own_label(self):
        # A re-send or wave 2 reusing `serving-r<round>` would overwrite the
        # result that holds the arms that measured.
        for phrase in (
                "`label: serving-r<round>` (wave 2: `serving-r<round>-w2`)",
                "**companion request**, `label` the wave's label plus"
                " `-<rank>`",
                "Each re-send is its own request, labelled with the label of"
                " the request it re-sends plus `-retry<n>`"
                " (`serving-r<round>-retry1`, then `-retry2`), and saved as"
                " its own request and result files",
                "every label is unique in the run, so no request overwrites"
                " another's result",
                "each arm's read from the result that measured it",
                "when no candidate is flags only, send only the companion"
                " requests",
        ):
            self.assertIn(phrase, self.text)
        self.assertNotIn("`label: serving-r<round>-<rank>`", self.text)

    def test_unadmitted_job_is_not_a_lane_start(self):
        self.assertIn(
            "a job the cluster never ran, as step 4.6 defines it, started no"
            " server, so it does not count", self.text)
        self.assertIn("Such a job is not one of the lane's 3 starts.",
                      self.text)

    def test_lane_counts_relaunches_before_each_start(self):
        self.assertIn(
            "Count before every further lane start (wave 2, a bisection"
            " step, an FP8 memory retry), not only after: a server the"
            " serving bench relaunched on"
            " its own after that server had started (a stall or crash retry)"
            " is a start too; a resubmit of a job the cluster never ran is not"
            " (step 4.6), nor is a job whose image never pulled.", self.text)
        self.assertIn(
            "When the count reaches 3, start nothing more and record the rest"
            " `not measured: lane budget`.", self.text)

    def test_no_five_candidate_budget_is_left(self):
        # The lane proposes at most 3 (step 1b); the pre-bundle wording of 5
        # candidates and `1 + N` servers is gone from the doc and ledger.
        self.assertIn("tpu-sharding: up to 3 serving and layout candidates",
                      self.text)
        self.assertNotIn("up to 5 serving", self.text)
        self.assertNotIn("did not fit the five", self.text)
        ledger = (_HILL_CLIMB_MD.parent / "hill-climb" /
                  "LEDGER-TEMPLATE.md").read_text()
        self.assertNotIn("1 + N servers", ledger)
        self.assertIn("lane total <used>/3", ledger)

    def test_startup_bisection_needs_an_engine_failure(self):
        self.assertIn(
            "the `on_startup_failure` (an engine that started and failed,"
            " with the error in its server log, or a container `OOMKilled`"
            " or in `CrashLoopBackOff` without one)", self.text)
        self.assertNotIn("(did not start, or no gain", self.text)


class TestServingLaneBf16Parity(unittest.TestCase):
    """FP8 and MTP on a BF16 model are not dropped where pre-#205 kept them."""

    def setUp(self):
        self.text = " ".join(_HILL_CLIMB_MD.read_text().split())

    def test_failed_mtp_and_precision_bundle_measures_precision_alone(self):
        for phrase in (
                "When the bundle failed at startup or failed the accuracy"
                " check, and its `bisection_plan.drop_speculative` is set",
                "While a lane start remains, wave 2 is that step, even when"
                " `s-fast-stack-perf` qualified, and before the"
                " `on_startup_failure` and `on_accuracy_failure` steps",
                "Record the precision members `not a win` only after this"
                " step, with its evidence",
                "With no start left, record the precision members `not"
                " measured: lane budget`.",
        ):
            self.assertIn(phrase, self.text)

    def test_drop_speculative_gets_the_only_second_accuracy_check(self):
        self.assertIn(
            "After a failed accuracy check, this step gets its own needle"
            " probe and eval, the one case where the lane runs a second"
            " accuracy check", self.text)
        self.assertIn(
            "a second only for `drop_speculative` after the bundle failed its"
            " check, 4.6", self.text)
        self.assertIn(
            "a second only in step 4.6's one case, a bundle with MTP and"
            " precision members that failed its check", self.text)
        # With no twin benched (or a twin that did not qualify), the step is
        # judged against the wave's reference, so it cannot stall.
        self.assertIn(
            "only when it beats `s-fast-stack-perf` (when that twin was"
            " benched and qualified; otherwise the wave's reference) beyond"
            " the replicate noise", self.text)

    def test_bundle_needle_probe_waits_for_the_bundle_comparison(self):
        # With no benched twin the needle probe must not wait for one.
        self.assertIn(
            "for the bundle, only after it beats the comparison in **The"
            " bundle** below", self.text)
        self.assertNotIn(
            "for the bundle, only after it beats `s-fast-stack-perf`",
            self.text)

    def test_bundle_eval_uses_the_bundle_launch_and_its_own_label(self):
        # In round 1 e2e/launch.sh does not exist yet, and step 7's label
        # is `accuracy`.
        self.assertIn(
            "`label: serving-r<round>-bundle-accuracy`, with step 7's other"
            " fields but the bundle's arm, `limit: 100`, and `vllm_server_cmd`"
            " the full command the bundle was benched with", self.text)
        self.assertIn("not `e2e/launch.sh`, which step 6 writes later",
                      self.text)

    def test_bundle_without_a_benched_twin_is_judged_on_the_reference(self):
        # With `max_candidates: 1` no twin is benched; a bundle that had to
        # beat it could never be kept.
        self.assertIn(
            "it qualifies only when it also beats `s-fast-stack-perf` beyond"
            " the replicate noise (when that twin was benched and qualified;"
            " otherwise beating the wave's reference is enough, as with"
            " `max_candidates: 1`)", self.text)

    def test_drop_speculative_points_to_the_oom_rule_and_later_runs(self):
        for phrase in (
                "When the bundle ran out of HBM at warmup, **Online FP8 out of"
                " HBM at warmup** below says whether a retry of the bundle"
                " comes first.",
                "A later lane run benches its candidates in one wave, so there"
                " `drop_speculative` is the next start after that wave when"
                " one is left.",
        ):
            self.assertIn(phrase, self.text)

    def test_drop_speculative_accuracy_check_has_its_own_paths(self):
        # The bundle's eval and needle report stay as the evidence for its
        # speculative members; the second check must not overwrite them.
        for phrase in (
                "the eval as `label: serving-r<round>-drop-spec-accuracy`,"
                " saved as `bench/serving-r<round>-drop-spec-accuracy.*.json`,"
                " and the needle report as"
                " `serving/<rank>-drop-spec/needle_report.json`.",
                "save it as `bench/serving-r<round>-bundle-accuracy.*.json`",
        ):
            self.assertIn(phrase, self.text)

    def test_online_fp8_hbm_oom_retries_lower_utilization_first(self):
        for phrase in (
                "fails at startup or warmup with an HBM `RESOURCE_EXHAUSTED`"
                " (an HBM allocation failure, not a VMEM compile OOM) at a"
                " `--gpu-memory-utilization` above 0.80 (the default, or the"
                " arm's own), re-send that same arm with"
                " `--gpu-memory-utilization 0.85`, and when that fails the"
                " same way and a start remains, once more with `0.80`",
                "The retries come before any other `bisection_plan` step and"
                " before FP8 is recorded `not a win`",
                "Each retry is a new server start: count it before sending,"
                " like a bisection step",
                "It is not a re-send of a job the cluster never ran.",
                "With no start left, record the arm `not measured: lane"
                " budget`, not `not a win`.",
        ):
            self.assertIn(phrase, self.text)
        # Both budget lists name the retry as a start.
        self.assertIn(
            "a candidate arm, a bisection step, an FP8 memory retry.",
            self.text)
        self.assertIn(
            "bisection steps and FP8 memory retries, companion"
            " requests included", self.text)

    def test_mixed_bundle_oom_goes_to_drop_speculative_after_one_retry(self):
        # Round 1: wave 1 takes 2 of the 3 starts. Retrying the bundle with
        # the last one would leave none for drop_speculative, so FP8 without
        # MTP would never be measured.
        for phrase in (
                "With one lane start left (round 1 after wave 1 when the"
                " capture reused the onboarding server: 0 + 2 starts, 1"
                " left), skip the bundle's retry and spend that start on"
                " `drop_speculative` at `--gpu-memory-utilization 0.85`.",
                "With two or more left, retry the bundle once at 0.85, and"
                " when that fails the same way, the next start is"
                " `drop_speculative` at 0.85 instead of the 0.80 retry.",
        ):
            self.assertIn(phrase, self.text)

    def test_retried_memory_utilization_reaches_the_kept_recipe(self):
        for phrase in (
                "Launch it from a copy of the arm's `deployments_json` with"
                " `gpu_memory_utilization` set to the retry's value in each"
                " entry of its `deployments` list, saved as"
                " `serving/<rank>-gmu085.deployments.json` (or `-gmu080`)",
                "When the retried arm is kept, that copy is item 4's"
                " `--deployments`, so the stack's recipe, step 6 and every"
                " later round keep the lower value.",
                "for an arm kept after an FP8 memory retry, the winner's"
                " `deployments_json` is the retry's copy",
        ):
            self.assertIn(phrase, self.text)
        # stack_recipe.py writes the copy's value over the source recipe's.
        stack_recipe = _load_script_module("stack_recipe",
                                           _TPU_SHARDING / "stack_recipe.py")
        recipe = stack_recipe.render(
            "bash serve_vllm.sh /model --quantization fp8"
            " --gpu-memory-utilization 0.92\n", {
                "quantization": "fp8",
                "gpu_memory_utilization": 0.85
            })
        self.assertIn("--gpu-memory-utilization 0.85", recipe)
        self.assertNotIn("0.92", recipe)

    def test_mtp_detection_reads_both_keys_and_text_config(self):
        self.assertIn(
            "`num_nextn_predict_layers` > 0 or `mtp_num_hidden_layers` > 0,"
            " at its top level or under `text_config`", self.text)
        self.assertNotIn("(`num_nextn_predict_layers` > 0):", self.text)

    def test_main_request_puts_safe_twin_first_not_bundle_as_baseline(self):
        self.assertIn(
            "Put `s-fast-stack-perf` first as `baseline: true` when it was"
            " proposed and is in the main request; otherwise, if"
            " `s-fast-stack-bundle` is flags only alongside another"
            " flags-only candidate, send `s-fast-stack-bundle` in its own"
            " single-arm request (`label` the wave's label plus `-<rank>`,"
            " `baseline: true`, same `server_args` and workload) so a bundle"
            " failure cannot abort the other arms, and mark the first"
            " remaining flags-only arm `baseline: true` only because the"
            " request needs one", self.text)
        self.assertNotIn(
            "The first arm of the main request is `baseline: true` only"
            " because the request needs one", self.text)


if __name__ == "__main__":
    unittest.main()
