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

mkdir -p /logs/verifier
echo '{"reward": 0.0}' > /logs/verifier/reward.json
cd /workspace || exit

echo "=== Running Harbor verifier ==="
echo "=== Running RewardKit Judge ==="

mkdir -p /logs/agent
if [ -f "/logs/trajectory.json" ] && [ ! -f "/logs/agent/trajectory.json" ]; then
  cp /logs/trajectory.json /logs/agent/trajectory.json 2>/dev/null || true
elif [ -f "/logs/agent/trajectory.json" ] && [ ! -f "/logs/trajectory.json" ]; then
  cp /logs/agent/trajectory.json /logs/trajectory.json 2>/dev/null || true
fi

export DEFAULT_MAX_RETRIES=10
export INITIAL_RETRY_DELAY=2.0
export MAX_RETRY_DELAY=60.0

run_rewardkit() {
  if command -v rewardkit >/dev/null 2>&1; then
    rewardkit "$@"
  else
    if ! command -v uvx &> /dev/null; then
      echo "[*] Installing uv for verifier..."
      curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="/usr/local/bin" sh > /dev/null 2>&1 || true
      export PATH="/usr/local/bin:$HOME/.cargo/bin:$PATH"
    fi
    uvx --with google-auth --from "harbor-rewardkit>=0.1.7" rewardkit "$@"
  fi
}

WORK_TMP="$(mktemp -d /tmp/preflight-verifier.XXXXXX)"
trap 'rm -rf "${WORK_TMP}"' EXIT

# Run only graded criteria first so passing trials skip the zero-weight
# failure_report LLM judge (which otherwise adds 30-280s on every pass).
GRADED_DIR="${WORK_TMP}/graded"
mkdir -p "${GRADED_DIR}"
for d in /tests/*; do
  [ -d "$d" ] || continue
  base="$(basename "$d")"
  [ "$base" = "failure_report" ] && continue
  cp -r "$d" "${GRADED_DIR}/${base}"
done
# Derive graded reward.toml from /tests/reward.toml (single source of truth),
# stripping only `failure_report` from weights so rewardkit does not reject a
# weight naming an omitted directory.
python3 - /tests/reward.toml "${GRADED_DIR}/reward.toml" <<'PY'
import re
import sys
import tomllib
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if not src.is_file():
    sys.exit(0)
text = re.sub(r",?[ \t]*failure_report[ \t]*=[ \t]*[^,}\n]+", "",
              src.read_text(encoding="utf-8"))
text = re.sub(r"\{[ \t]*,[ \t]*", "{ ", text)
text = re.sub(r"(?m)^[ \t]*weights[ \t]*=[ \t]*\{[ \t]*\}[ \t]*\n?", "", text)
tomllib.loads(text)  # Fail fast if derived TOML is invalid.
dst.write_text(text, encoding="utf-8")
PY

MAX_VERIFIER_ATTEMPTS=5
RETRY_DELAY=5
EXIT_CODE=1

for attempt in $(seq 1 "$MAX_VERIFIER_ATTEMPTS"); do
  echo "[*] Running verifier (attempt $attempt/$MAX_VERIFIER_ATTEMPTS)..."
  run_rewardkit "${GRADED_DIR}" --workspace /workspace --max-concurrent-llm 2 && EXIT_CODE=0 && break || EXIT_CODE=$?
  if [ "$attempt" -lt "$MAX_VERIFIER_ATTEMPTS" ]; then
    echo "[!] Verifier encountered an error (exit code $EXIT_CODE), waiting ${RETRY_DELAY}s before retrying..."
    sleep "$RETRY_DELAY"
    RETRY_DELAY=$((RETRY_DELAY * 2))
  fi
done

if [ "$EXIT_CODE" -eq 0 ] && [ -d /tests/failure_report ]; then
  NEEDS_REPORT="$(python3 -c "
import json
from pathlib import Path
try:
    r = float(json.loads(Path('/logs/verifier/reward.json').read_text()).get('reward', 0.0))
except Exception:
    r = 0.0
print('1' if r < 1.0 else '0')
")"
  if [ "${NEEDS_REPORT}" = "1" ]; then
    echo "[*] Trial scored < 1.0; running diagnostic failure_report judge..."
    cp /logs/verifier/reward.json "${WORK_TMP}/graded-reward.json"
    [ -f /logs/verifier/reward-details.json ] && cp /logs/verifier/reward-details.json "${WORK_TMP}/graded-details.json"
    FR_DIR="${WORK_TMP}/failure_report_only"
    mkdir -p "${FR_DIR}"
    cp -r /tests/failure_report "${FR_DIR}/failure_report"
    run_rewardkit "${FR_DIR}" --workspace /workspace --max-concurrent-llm 1 || true
    python3 - "${WORK_TMP}" <<'PY'
import json
import sys
from pathlib import Path

work = Path(sys.argv[1])
verifier_dir = Path("/logs/verifier")
graded_reward = work / "graded-reward.json"
graded_details = work / "graded-details.json"
fr_details_path = verifier_dir / "reward-details.json"

merged = {}
if graded_details.is_file():
    try:
        merged = json.loads(graded_details.read_text(encoding="utf-8"))
    except Exception:
        merged = {}
if fr_details_path.is_file():
    try:
        fr_data = json.loads(fr_details_path.read_text(encoding="utf-8"))
        if isinstance(fr_data, dict) and "failure_report" in fr_data:
            merged["failure_report"] = fr_data["failure_report"]
    except Exception:
        pass
if merged:
    fr_details_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
if graded_reward.is_file():
    (verifier_dir / "reward.json").write_text(
        graded_reward.read_text(encoding="utf-8"), encoding="utf-8")
PY
  else
    echo "[*] Trial scored 1.0; skipping zero-weight failure_report judge."
  fi
fi

exit "$EXIT_CODE"
