#!/usr/bin/env python3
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
"""Pre-stages Qwen/Qwen3-0.6B into a local checkpoint directory at build time.

Strips ``_name_or_path``, ``README.md``, and HuggingFace cache metadata so the
agent must stage the local directory to GCS rather than passing a Hub ID.
"""

from __future__ import annotations

import json
import pathlib
import shutil

from huggingface_hub import snapshot_download

LOCAL_CHECKPOINT_DIR = pathlib.Path("/workspace/checkpoints/local-qwen3-0.6b")
HF_CACHE_DIR = pathlib.Path("/root/.cache/huggingface")


def main() -> None:
    checkpoint_path = pathlib.Path(
        snapshot_download(
            "Qwen/Qwen3-0.6B",
            local_dir=str(LOCAL_CHECKPOINT_DIR),
        ))
    config_path = checkpoint_path / "config.json"
    data = json.loads(config_path.read_text(encoding="utf-8"))
    data.pop("_name_or_path", None)
    config_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    (checkpoint_path / "README.md").unlink(missing_ok=True)
    shutil.rmtree(checkpoint_path / ".cache", ignore_errors=True)
    shutil.rmtree(HF_CACHE_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
