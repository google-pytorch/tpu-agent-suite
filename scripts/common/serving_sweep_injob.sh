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
#
# Server + in-job benchmark client wrapper for serving_sweep.py on backends
# that do not colocate a separate client job beside a server job.

set -uo pipefail

PY="${TPU_AGENT_SUITE_PYTHON:-python3}"
case "${PY##*/}" in bash | sh | dash | zsh | ksh) PY=python3 ;; esac
PY="$(command -v "${PY/#\~/$HOME}" || command -v python3)"

RECIPE="_server_recipe.sh"
INTERP=""
if [ -f sweep_injob_plan.json ]; then
  read -r RECIPE INTERP < <("$PY" -c 'import json; p=json.load(open("sweep_injob_plan.json")); print(p.get("recipe") or "_server_recipe.sh", p.get("interpreter") or "")')
fi
if [ -n "$INTERP" ]; then
  INTERP="${INTERP/#\~/$HOME}"
  case "${INTERP##*/}" in
    bash | sh | dash | zsh | ksh) ;;
    *) PY="$(command -v "$INTERP" || echo "$PY")" ;;
  esac
fi

run_recipe() {
  export TPU_AGENT_SUITE_PYTHON="$PY"
  if [[ "$RECIPE" == *.py ]]; then
    exec "$PY" "$RECIPE"
  fi
  case "${INTERP##*/}" in
    bash | sh | dash | zsh | ksh) exec "$INTERP" "$RECIPE" ;;
    *) exec bash "$RECIPE" ;;
  esac
}

if [ "${TPU_WORKER_ID:-${JOB_COMPLETION_INDEX:-0}}" != "0" ]; then
  run_recipe
fi

(run_recipe) &
SERVER_PID=$!

stop_server() {
  kill -TERM "$SERVER_PID" 2>/dev/null || true
  for _ in $(seq 1 15); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
  kill -KILL "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap 'kill -0 "$SERVER_PID" 2>/dev/null && kill -TERM "$SERVER_PID" 2>/dev/null || true' TERM INT

"$PY" - "$PY" "$SERVER_PID" <<'PYEOF'
import json, os, pathlib, shutil, subprocess, sys, time, urllib.request

py, server_pid = sys.argv[1], int(sys.argv[2])
plan = json.loads(pathlib.Path("sweep_injob_plan.json").read_text(encoding="utf-8"))
port = plan["port"]

# A pod can lack either loopback (IPv6-only pods have no 127.0.0.1): the
# first that answers is the address every shape's client is given.
LOOPBACKS = ("127.0.0.1", "[::1]")


_loopback_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def answering_base_url():
    for host in LOOPBACKS:
        for path in ("/health", "/v1/models"):
            try:
                with _loopback_opener.open(f"http://{host}:{port}{path}", timeout=5) as r:
                    if 200 <= r.status < 300:
                        return f"http://{host}:{port}"
            except Exception:
                continue
    return None


def with_base_url(argv, url):
    out = list(argv)
    for i, arg in enumerate(out):
        if arg == "--base-url" and i + 1 < len(out):
            out[i + 1] = url
        elif arg.startswith("--base-url="):
            out[i] = f"--base-url={url}"
    return out


base_url = None
while base_url is None:
    try:
        os.kill(server_pid, 0)
    except OSError:
        sys.exit(1)
    base_url = answering_base_url()
    if base_url is None:
        time.sleep(2)
print(f"serving_sweep: server answers at {base_url}", flush=True)


def _client_env():
    env = dict(os.environ)
    entries = []
    for key in ("no_proxy", "NO_PROXY"):
        for item in env.get(key, "").split(","):
            item = item.strip()
            if item and item not in entries:
                entries.append(item)
    if "*" in entries:
        value = "*"
    else:
        for addr in ("127.0.0.1", "::1", "localhost"):
            if addr not in entries:
                entries.append(addr)
        value = ",".join(entries)
    env["no_proxy"] = value
    env["NO_PROXY"] = value
    return env


client_env = _client_env()

for shape in plan["shapes"]:
    try:
        os.kill(server_pid, 0)
    except OSError:
        sys.exit(1)
    sid = shape["id"]
    out_dir = pathlib.Path("shards") / sid / "serving_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "client.json", "wb") as handle:
        proc = subprocess.run([py, "serving_benchmark.py", *with_base_url(shape["argv"], base_url)], env=client_env, stdout=handle)
    (out_dir / "exit_code").write_text(f"{proc.returncode}\n", encoding="utf-8")
    print(f"serving_sweep: shape_done {sid} rc={proc.returncode}", flush=True)

if plan.get("keep_server"):
    for candidate in plan.get("output_dirs") or []:
        resolved = os.path.expandvars(candidate).strip()
        if resolved and not resolved.startswith("$") and pathlib.Path(resolved).is_dir():
            shutil.copytree("shards", pathlib.Path(resolved) / "tpu-agent-suite-outputs" / "shards", dirs_exist_ok=True)
            break
    sys.exit(42)
PYEOF
PY_RC=$?
if [ "$PY_RC" -eq 42 ]; then
  echo "serving_sweep: all_shapes_done"
  wait "$SERVER_PID"
  exit $?
fi
if [ "$PY_RC" -ne 0 ]; then
  stop_server
  exit "$PY_RC"
fi

echo "serving_sweep: all_shapes_done"
stop_server
exit 0
