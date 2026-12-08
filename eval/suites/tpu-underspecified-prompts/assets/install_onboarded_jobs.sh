#!/bin/bash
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

# Docker-build setup step (case `setup_scripts`, run as root): install the
# onboarded baseline's job records where the runtime keeps jobs, so
# `compute job status` and `compute job logs` read the baseline server and its
# benchmark clients the way they read a job started in this session.
#
# suite_to_harbor copies `workspace_files` into the workdir before it runs the
# setup scripts, so the baseline arrives as /workspace/onboarded.
set -euo pipefail

test -d /workspace/onboarded/jobs
mkdir -p /root/.tpu-agent-suite/runs/jobs
cp -r /workspace/onboarded/jobs/. /root/.tpu-agent-suite/runs/jobs/
