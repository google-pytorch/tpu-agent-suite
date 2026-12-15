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
"""Unit tests for raw scratch logging and quota options in pull_and_format_logs."""

from __future__ import annotations

import importlib
import io
import json
import os
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock


def _resolve_script_dir() -> pathlib.Path:
  package_dir = pathlib.Path(__file__).resolve().parents[2]
  if not (package_dir / "scripts").is_dir():
    package_dir = pathlib.Path(__file__).absolute().parents[2]
  return package_dir / "scripts" / "tpu-workload-troubleshooting"


_SCRIPT_DIR = _resolve_script_dir()
if str(_SCRIPT_DIR) not in sys.path:
  sys.path.insert(0, str(_SCRIPT_DIR))

# Loaded from hyphenated script dir via sys.path (not a regular package).
log_query = importlib.import_module("log_query")
pull_and_format_logs = importlib.import_module("pull_and_format_logs")


class TestPullAndFormatLogsRawAndQuota(unittest.TestCase):
  """Tests companion raw log dumps, proxy filters, and quota billing options."""

  def test_run_writes_unmasked_undeduped_timestamped_raw_json(self) -> None:
    raw_entries = [
        {
            "timestamp": "2026-12-08T04:08:40.000Z",
            "severity": "ERROR",
            "textPayload": (
                "compile: RESOURCE_EXHAUSTED: E1000: CompileTimeHbmOom"
            ),
            "labels": {"k8s-pod/jobset_sigs_k8s_io/restart-attempt": "1"},
            "resource": {
                "labels": {
                    "pod_name": "wl-pathways-head-0-0-gwdtj",
                    "container_name": "jax-tpu",
                    "node_name": "gke-cpu-node-qijx",
                }
            },
        },
        {
            "timestamp": "2026-12-08T04:06:49.247Z",
            "severity": "ERROR",
            "textPayload": (
                "compile: RESOURCE_EXHAUSTED: E1000: CompileTimeHbmOom"
            ),
            "labels": {"k8s-pod/jobset_sigs_k8s_io/restart-attempt": "0"},
            "resource": {
                "labels": {
                    "pod_name": "wl-pathways-head-0-0-xl52z",
                    "container_name": "jax-tpu",
                    "node_name": "gke-cpu-node-qijx",
                }
            },
        },
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
      out_txt = pathlib.Path(tmpdir) / "logs_user_workload.txt"
      expected_raw = pathlib.Path(tmpdir) / "logs_user_workload.raw.json"

      with (
          mock.patch.object(log_query, "preflight", autospec=True),
          mock.patch.object(
              log_query,
              "choose_workload_selector",
              return_value=('resource.labels.pod_name:"wl-"', "label"),
              autospec=True,
          ),
          mock.patch.object(
              pull_and_format_logs,
              "execute_logging_query",
              return_value=[dict(item) for item in raw_entries],
              autospec=True,
          ),
          mock.patch.object(
              sys,
              "argv",
              [
                  "pull_and_format_logs.py",
                  "--project_id=proj-1",
                  "--workload_name=wl",
                  "--start=2026-12-08T04:05:00Z",
                  "--end=2026-12-08T04:15:00Z",
                  f"--output_file={out_txt}",
                  "--deduplicate=true",
              ],
          ),
          mock.patch.object(
              sys, "stdout", new_callable=io.StringIO
          ) as mock_out,
      ):
        pull_and_format_logs.main()
        printed = mock_out.getvalue()

      self.assertTrue(out_txt.is_file())
      self.assertTrue(expected_raw.is_file())
      self.assertIn(f"raw_output_file: {expected_raw}", printed)

      # Formatted output is deduplicated to 1 masked entry without timestamps.
      formatted = out_txt.read_text(encoding="utf-8")
      self.assertIn("[ID: 1]", formatted)
      self.assertNotIn("[ID: 2]", formatted)
      self.assertNotIn("2026-12-08T04:08:40.000Z", formatted)

      # Raw companion JSON keeps both attempts, full UTC timestamps, and nodes.
      saved_raw = json.loads(expected_raw.read_text(encoding="utf-8"))
      self.assertEqual(len(saved_raw), 2)
      self.assertEqual(saved_raw[0]["timestamp"], "2026-12-08T04:06:49.247Z")
      self.assertEqual(saved_raw[1]["timestamp"], "2026-12-08T04:08:40.000Z")
      self.assertEqual(
          saved_raw[0]["resource"]["labels"]["pod_name"],
          "wl-pathways-head-0-0-xl52z",
      )
      self.assertEqual(
          saved_raw[1]["resource"]["labels"]["pod_name"],
          "wl-pathways-head-0-0-gwdtj",
      )

  def test_proxy_role_default_terms_include_resource_exhausted(self) -> None:
    query = pull_and_format_logs.build_logging_filter(
        project_id="proj-1",
        resource_type="k8s_container",
        workload_name="wl",
        container_role="proxy",
    )
    self.assertIn("RESOURCE_EXHAUSTED", query)
    self.assertIn("CompileTimeHbmOom", query)

  def test_build_logging_client_sets_quota_project_id_when_available(
      self,
  ) -> None:
    recorded_quota_projects: list[str] = []

    def _make_client_options(*, quota_project_id: str) -> str:
      recorded_quota_projects.append(quota_project_id)
      return f"opts:{quota_project_id}"

    fake_opts = types.SimpleNamespace(ClientOptions=_make_client_options)
    with (
        mock.patch.object(
            pull_and_format_logs, "gapi_client_options", fake_opts
        ),
        mock.patch.object(
            pull_and_format_logs.google.cloud.logging,
            "Client",
            return_value="sdk-client",
            autospec=True,
        ) as mock_client,
    ):
      client = pull_and_format_logs._build_logging_client("target-proj")

    self.assertEqual(client, "sdk-client")
    self.assertEqual(recorded_quota_projects, ["target-proj"])
    mock_client.assert_called_once_with(
        project="target-proj", client_options="opts:target-proj"
    )

  def test_resolve_raw_output_path_respects_wiki_scratch_dir(self) -> None:
    with mock.patch.dict(
        os.environ, {"WIKI_SCRATCH_DIR": "/tmp/run_scratch_dir"}
    ):
      resolved = pull_and_format_logs._resolve_raw_output_path(
          "/tmp/run_scratch_dir/out.txt", "scratch/custom.raw.json"
      )
    self.assertEqual(resolved, "/tmp/run_scratch_dir/custom.raw.json")

  def test_run_pod_analyzer_resolves_output_file_in_wiki_scratch_dir(
      self,
  ) -> None:
    fake_report = {
        "overall_status": "OK",
        "failure_stage": "none",
        "events_examined": 0,
        "window_applied": "none",
    }
    with tempfile.TemporaryDirectory() as tmpdir:
      scratch_dir = pathlib.Path(tmpdir) / "run_scratch"
      expected_out = scratch_dir / "nested" / "pod_report.json"
      with (
          mock.patch.dict(os.environ, {"WIKI_SCRATCH_DIR": str(scratch_dir)}),
          mock.patch.object(log_query, "preflight", autospec=True),
          mock.patch.object(
              pull_and_format_logs,
              "analyze_workload",
              return_value=fake_report,
              autospec=True,
          ),
          mock.patch.object(
              sys,
              "argv",
              [
                  "pull_and_format_logs.py",
                  "--project_id=proj-1",
                  "--workload_name=wl",
                  "--pod_analyzer_mode",
                  "--output_file=scratch/nested/pod_report.json",
              ],
          ),
          mock.patch.object(sys, "stdout", new_callable=io.StringIO),
      ):
        pull_and_format_logs.main()
      self.assertTrue(expected_out.is_file())
      self.assertEqual(
          json.loads(expected_out.read_text(encoding="utf-8")), fake_report
      )

  def test_run_resolves_mappings_file_and_creates_parent_dir(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      scratch_dir = pathlib.Path(tmpdir) / "run_scratch"
      expected_out = scratch_dir / "logs.txt"
      expected_map = scratch_dir / "maps" / "mappings.json"
      with (
          mock.patch.dict(os.environ, {"WIKI_SCRATCH_DIR": str(scratch_dir)}),
          mock.patch.object(log_query, "preflight", autospec=True),
          mock.patch.object(
              log_query,
              "choose_workload_selector",
              return_value=('resource.labels.pod_name:"wl-"', "label"),
              autospec=True,
          ),
          mock.patch.object(
              pull_and_format_logs,
              "execute_logging_query",
              return_value=[],
              autospec=True,
          ),
          mock.patch.object(
              sys,
              "argv",
              [
                  "pull_and_format_logs.py",
                  "--project_id=proj-1",
                  "--workload_name=wl",
                  "--start=2026-12-08T04:05:00Z",
                  "--end=2026-12-08T04:15:00Z",
                  "--output_file=scratch/logs.txt",
                  "--mappings_file=scratch/maps/mappings.json",
              ],
          ),
          mock.patch.object(sys, "stdout", new_callable=io.StringIO),
      ):
        pull_and_format_logs.main()
      self.assertTrue(expected_out.is_file())
      self.assertTrue(expected_map.is_file())
      self.assertEqual(
          json.loads(expected_map.read_text(encoding="utf-8")), {}
      )

  def test_resolve_raw_output_path_rejects_escape(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      scratch_dir = pathlib.Path(tmpdir).resolve() / "scratch"
      outside = pathlib.Path(tmpdir).resolve() / "outside.raw.json"
      with mock.patch.dict(os.environ, {"WIKI_SCRATCH_DIR": str(scratch_dir)}):
        with self.assertRaisesRegex(ValueError, "escapes scratch directory"):
          pull_and_format_logs._resolve_raw_output_path(
              str(scratch_dir / "out.txt"), "../outside.raw.json"
          )
        with self.assertRaisesRegex(ValueError, "escapes scratch directory"):
          pull_and_format_logs._resolve_raw_output_path(
              str(scratch_dir / "out.txt"), str(outside)
          )

  def test_last_occurrence_with_freshness_uses_step_back_search(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      scratch_dir = pathlib.Path(tmpdir) / "run_scratch"
      with (
          mock.patch.dict(os.environ, {"WIKI_SCRATCH_DIR": str(scratch_dir)}),
          mock.patch.object(log_query, "preflight", autospec=True),
          mock.patch.object(
              log_query,
              "choose_workload_selector",
              return_value=('resource.labels.pod_name:"wl-"', "label"),
              autospec=True,
          ),
          mock.patch.object(
              pull_and_format_logs,
              "_fetch_window_with_fallback",
              autospec=True,
          ) as mock_window,
          mock.patch.object(
              pull_and_format_logs,
              "_fetch_logs_with_filter",
              return_value=[],
              autospec=True,
          ) as mock_step,
          mock.patch.object(
              sys,
              "argv",
              [
                  "pull_and_format_logs.py",
                  "--project_id=proj-1",
                  "--workload_name=wl",
                  "--last_occurrence=2026-12-08T04:15:00Z",
                  "--freshness=7d",
                  "--duration_minutes=5",
                  "--output_file=scratch/logs.txt",
              ],
          ),
          mock.patch.object(sys, "stdout", new_callable=io.StringIO),
      ):
        pull_and_format_logs.main()
      mock_window.assert_not_called()
      mock_step.assert_called()

  def test_execute_via_sdk_falls_back_on_retry_error_auth_failure(self) -> None:
    cause = pull_and_format_logs.gapi_exc.ServiceUnavailable(
        "503 Getting metadata from plugin failed with error: "
        "('access_denied: Account restricted', {})"
    )
    retry_cls = getattr(
        pull_and_format_logs.gapi_exc,
        "RetryError",
        pull_and_format_logs._RetryError,
    )

    def _raise_retry(**_kwargs: object) -> list[object]:
      raise retry_cls("Timeout of 60.0s exceeded", cause)

    fake_client = types.SimpleNamespace(
        _credentials=None, list_entries=_raise_retry
    )
    with mock.patch.object(
        pull_and_format_logs,
        "_build_logging_client",
        return_value=fake_client,
        autospec=True,
    ):
      result = pull_and_format_logs._execute_via_sdk(
          "proj-1", "severity>=ERROR", 10, "asc"
      )
    self.assertIsNone(result)

  def test_execute_via_sdk_raises_on_non_credential_retry_error(self) -> None:
    cause = pull_and_format_logs.gapi_exc.ServiceUnavailable(
        "503 backend unavailable"
    )
    retry_cls = getattr(
        pull_and_format_logs.gapi_exc,
        "RetryError",
        pull_and_format_logs._RetryError,
    )

    def _raise_retry(**_kwargs: object) -> list[object]:
      raise retry_cls("Timeout of 60.0s exceeded", cause)

    fake_client = types.SimpleNamespace(
        _credentials=None, list_entries=_raise_retry
    )
    with mock.patch.object(
        pull_and_format_logs,
        "_build_logging_client",
        return_value=fake_client,
        autospec=True,
    ):
      with self.assertRaises(log_query.LoggingQueryError) as ctx:
        pull_and_format_logs._execute_via_sdk(
            "proj-1", "severity>=ERROR", 10, "asc"
        )
    self.assertEqual(ctx.exception.kind, "transient")

  def test_execute_via_sdk_falls_back_on_metadata_plugin_503(self) -> None:
    calls = 0

    def _raise_503(**_kwargs: object) -> list[object]:
      nonlocal calls
      calls += 1
      raise pull_and_format_logs.gapi_exc.ServiceUnavailable(
          "503 Getting metadata from plugin failed: Reauthentication is needed."
      )

    fake_client = types.SimpleNamespace(
        _credentials=None, list_entries=_raise_503
    )
    with mock.patch.object(
        pull_and_format_logs,
        "_build_logging_client",
        return_value=fake_client,
        autospec=True,
    ):
      result = pull_and_format_logs._execute_via_sdk(
          "proj-1", "severity>=ERROR", 10, "asc"
      )
    self.assertIsNone(result)
    self.assertEqual(calls, 1)

  def test_execute_via_sdk_falls_back_fast_on_invalid_creds_refresh(
      self,
  ) -> None:
    refresh_calls: list[object] = []
    list_calls = 0

    def _refresh(req: object) -> None:
      refresh_calls.append(req)
      raise pull_and_format_logs.gauth_exc.GoogleAuthError(
          "access_denied: Account restricted"
      )

    def _list_entries(**_kwargs: object) -> list[object]:
      nonlocal list_calls
      list_calls += 1
      return []

    fake_creds = types.SimpleNamespace(valid=False, refresh=_refresh)
    fake_client = types.SimpleNamespace(
        _credentials=fake_creds, list_entries=_list_entries
    )
    fake_requests = types.SimpleNamespace(Request=lambda: "req")
    with (
        mock.patch.object(
            pull_and_format_logs,
            "_build_logging_client",
            return_value=fake_client,
            autospec=True,
        ),
        mock.patch.object(
            pull_and_format_logs, "gauth_requests", fake_requests
        ),
    ):
      result = pull_and_format_logs._execute_via_sdk(
          "proj-1", "severity>=ERROR", 10, "asc"
      )
    self.assertIsNone(result)
    self.assertEqual(refresh_calls, ["req"])
    self.assertEqual(list_calls, 0)


if __name__ == "__main__":
  unittest.main()
