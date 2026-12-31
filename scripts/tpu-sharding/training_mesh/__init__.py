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
"""Pure-stdlib ICI mesh sharding analysis, search, portfolio ranking, and verification.

The modules here import each other bare (`import mesh_topology`), so every
caller puts this directory on sys.path and imports them bare too, never as
`from training_mesh import ...`: one module object per file.
"""
