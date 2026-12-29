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
# Start `python3 -m sglang.launch_server` with its profiler armed, and serve
# the profile directory so a trace can be fetched while the server runs.
#
# Environment: SGLANG_PROFILE_DIR (default artifacts/sglang_profile),
#              SGLANG_PROFILE_FILES_PORT (default 8790),
#              SGLANG_PROFILE_LLO (default 1; 0 leaves LIBTPU_INIT_ARGS as is),
#              PYTHON_TRACER_LEVEL (default 0; a value the caller sets is kept),
#              SGLANG_WARMUP_TIMEOUT (default 3600),
#              SGLANG_WATCHDOG_TIMEOUT_S (default 3600, passed as
#                --watchdog-timeout when this SGLang has the flag),
#              SGLANG_DIST_TIMEOUT_S (default 1800, passed as --dist-timeout
#                when this SGLang has the flag);
#              a timeout the caller sets, or passes as a flag, is kept;
#              multi-host, set by compute: TPU_NUM_HOSTS,
#                TPU_WORKER_ID (0 serves), TPU_HEAD_HOST (required only when
#                --dist-init-addr is absent; IPv6 also defaults --host ::);
#              SGLANG_DIST_INIT_PORT (default 9100; port for --dist-init-addr,
#                inside the 8080-9299 restricted-port range),
#              SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S (default 3600 on
#                multi-host; kept if set),
#              TPU_TOPOLOGY / TORCH_TPU_DEVICES_PER_HOST / TORCH_TPU_TOPOLOGY
#                (derived from TPU_CHIPS_PER_HOST_BOUNDS + TPU_HOST_BOUNDS or
#                unprefixed CHIPS_PER_HOST_BOUNDS + HOST_BOUNDS on multi-host;
#                kept if set)
# Usage, in launch_sglang.sh:
#   exec bash serve_sglang.sh "$(cat weights_path.txt)" --port 8000 ...
#   exec bash serve_sglang.sh --profile-dir /tmp/sglang_profile -- --model-path ...

set -eo pipefail

PROFILE_DIR="${SGLANG_PROFILE_DIR:-${VLLM_PROFILE_DIR:-$PWD/artifacts/sglang_profile}}"
FILES_PORT="${SGLANG_PROFILE_FILES_PORT:-${VLLM_PROFILE_FILES_PORT:-8790}}"

while [ $# -gt 0 ]; do
  case "$1" in
    --profile-dir)
      PROFILE_DIR="$2"
      shift 2
      ;;
    --profile-dir=*)
      PROFILE_DIR="${1#*=}"
      shift
      ;;
    --files-port)
      FILES_PORT="$2"
      shift 2
      ;;
    --files-port=*)
      FILES_PORT="${1#*=}"
      shift
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

PY="${TPU_AGENT_SUITE_PYTHON:-python3}"
PY="$(command -v "${PY/#\~/$HOME}" || true)"

mkdir -p "$PROFILE_DIR"
export SGLANG_TORCH_PROFILER_DIR="$PROFILE_DIR"
export PYTHON_TRACER_LEVEL="${PYTHON_TRACER_LEVEL:-0}"

# --xla_xprof_register_llo_debug_info puts the LLO source map in the trace,
# which `get_llo_analysis` and any kernel-level read need.
LLO_FLAG="--xla_xprof_register_llo_debug_info"
PROFILE_LLO="${SGLANG_PROFILE_LLO:-${VLLM_PROFILE_LLO:-1}}"
if [ "$PROFILE_LLO" = 0 ]; then
  echo "serve_sglang: LLO debug info off (SGLANG_PROFILE_LLO=0)" >&2
elif [[ " ${LIBTPU_INIT_ARGS:-} " == *" $LLO_FLAG"[=\ ]* ]]; then
  echo "serve_sglang: keeping the caller's $LLO_FLAG" >&2
else
  export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:+$LIBTPU_INIT_ARGS }$LLO_FLAG=true"
  echo "serve_sglang: LLO debug info on (LIBTPU_INIT_ARGS=$LIBTPU_INIT_ARGS)" >&2
fi

# SGLang's timeouts are sized for GPUs. Compiling a large model for TPU runs
# past the 600 s warmup and 300 s watchdog defaults, and either one kills a
# healthy server that is still compiling, as vLLM's do (see serve_vllm.sh).
export SGLANG_WARMUP_TIMEOUT="${SGLANG_WARMUP_TIMEOUT:-3600}"

ARGS=()
if [ $# -gt 0 ]; then
  case "$1" in
    --*)
      ARGS=("$@")
      ;;
    *)
      MODEL_PATH="$1"
      shift
      ARGS=(--model-path "$MODEL_PATH" "$@")
      ;;
  esac
fi

HAS_DEVICE=""
HAS_HOST=""
HAS_WATCHDOG=""
HAS_DIST_TIMEOUT=""
HAS_NNODES=""
CALLER_NNODES=""
HAS_NODE_RANK=""
HAS_DIST_INIT_ADDR=""
HAS_TOPOLOGY=""
_i=0
while [ "$_i" -lt "${#ARGS[@]}" ]; do
  arg="${ARGS[$_i]}"
  case "$arg" in
    --device | --device=*) HAS_DEVICE=1 ;;
    --host | --host=*) HAS_HOST=1 ;;
    --watchdog-timeout | --watchdog-timeout=*) HAS_WATCHDOG=1 ;;
    --dist-timeout | --dist-timeout=*) HAS_DIST_TIMEOUT=1 ;;
    --nnodes)
      HAS_NNODES=1
      if [ $((_i + 1)) -lt "${#ARGS[@]}" ]; then
        CALLER_NNODES="${ARGS[$((_i + 1))]}"
      fi
      ;;
    --nnodes=*)
      HAS_NNODES=1
      CALLER_NNODES="${arg#--nnodes=}"
      ;;
    --node-rank | --node-rank=*) HAS_NODE_RANK=1 ;;
    --dist-init-addr | --dist-init-addr=*) HAS_DIST_INIT_ADDR=1 ;;
    --torch-tpu-topology | --torch-tpu-topology=*) HAS_TOPOLOGY=1 ;;
  esac
  _i=$((_i + 1))
done
[ -n "$HAS_DEVICE" ] || ARGS+=(--device tpu)

# Multi-host: one SGLang server across the hosts of a slice. TPU_* come from
# compute; host 0 is the leader and serves HTTP/profile files, while all hosts
# join the same torch.distributed rendezvous via --nnodes / --node-rank /
# --dist-init-addr. If the caller explicitly passes --nnodes 1, treat the
# launch as single-host so host > 0 does not get an out-of-range --node-rank.
NUM_HOSTS="${TPU_NUM_HOSTS:-1}"
EFFECTIVE_NNODES="${CALLER_NNODES:-$NUM_HOSTS}"
WORKER_ID="${TPU_WORKER_ID:-0}"
DEFAULT_HOST="0.0.0.0"
if [[ "$EFFECTIVE_NNODES" =~ ^[0-9]+$ ]] && [ "$EFFECTIVE_NNODES" -gt 1 ]; then
  if [ -n "${TPU_HEAD_HOST:-}" ]; then
    HEAD_CLEAN="${TPU_HEAD_HOST#[}"
    HEAD_CLEAN="${HEAD_CLEAN%]}"
    if [[ "$HEAD_CLEAN" == *:* ]]; then
      DEFAULT_HOST="::"
    fi
  fi
  if [ -z "$HAS_DIST_INIT_ADDR" ]; then
    : "${TPU_HEAD_HOST:?serve_sglang: TPU_NUM_HOSTS=$NUM_HOSTS but no TPU_HEAD_HOST}"
    DIST_PORT="${SGLANG_DIST_INIT_PORT:-9100}"
    if [[ "$HEAD_CLEAN" == *:* ]]; then
      DIST_ADDR="[${HEAD_CLEAN}]:${DIST_PORT}"
    else
      DIST_ADDR="${HEAD_CLEAN}:${DIST_PORT}"
    fi
    ARGS+=(--dist-init-addr "$DIST_ADDR")
  fi
  [ -n "$HAS_NNODES" ] || ARGS+=(--nnodes "$NUM_HOSTS")
  [ -n "$HAS_NODE_RANK" ] || ARGS+=(--node-rank "$WORKER_ID")
  # Large multi-host checkpoints can finish loading at different times across
  # hosts; raise SGLang's unbalanced-load barrier timeout unless caller set one.
  export SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S="${SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S:-3600}"
  echo "serve_sglang: multi-host worker $WORKER_ID of $EFFECTIVE_NNODES, dist_init_addr=${DIST_ADDR:-caller}" >&2
fi
[ -n "$HAS_HOST" ] || ARGS+=(--host "$DEFAULT_HOST")

# The watchdog kills the server when a forward pass stalls, and collectives
# wait at most --dist-timeout, the same whether a rank is compiling or stuck.
# Only where this SGLang has the flag: an unknown one fails launch_server.
# One probe answers for all optional flags, so sglang.srt.server_args is
# imported once.
SERVER_ARG_FIELDS=" $("$PY" -c 'import sys
from sglang.srt.server_args import ServerArgs
print(" ".join(f for f in sys.argv[1:] if f in ServerArgs.__dataclass_fields__))' \
  watchdog_timeout dist_timeout torch_tpu_topology 2>/dev/null || true) "
if [[ "$EFFECTIVE_NNODES" =~ ^[0-9]+$ ]] && [ "$EFFECTIVE_NNODES" -gt 1 ] \
   && [ -z "$HAS_TOPOLOGY" ]; then
  TOPOLOGY="${TORCH_TPU_TOPOLOGY:-}"
  _C_BOUNDS="${TPU_CHIPS_PER_HOST_BOUNDS:-${CHIPS_PER_HOST_BOUNDS:-}}"
  _H_BOUNDS="${TPU_HOST_BOUNDS:-${HOST_BOUNDS:-}}"
  if [ -n "$_C_BOUNDS" ] && [ -n "$_H_BOUNDS" ]; then
    IFS=, read -r -a _c <<< "$_C_BOUNDS"
    IFS=, read -r -a _h <<< "$_H_BOUNDS"
    if [ "${#_c[@]}" -gt 0 ] && [ "${#_c[@]}" -eq "${#_h[@]}" ]; then
      _chip_dims=()
      _chips_per_host=1
      for _i in "${!_c[@]}"; do
        _chip_dims+=("$(( _c[_i] * _h[_i] ))")
        _chips_per_host=$(( _chips_per_host * _c[_i] ))
      done
      _cores_per_chip=1
      case "${TPU_ACCELERATOR_TYPE:-}" in
        tpu7*|TPU7*|v7*|V7*) _cores_per_chip=2 ;;
      esac
      # sglang_tpu's multi-host path pops TORCH_TPU_TOPOLOGY and rebuilds it
      # from TPU_TOPOLOGY (chip grid, x-joined) + TORCH_TPU_DEVICES_PER_HOST.
      if [ -z "${TPU_TOPOLOGY:-}" ]; then
        TPU_TOPOLOGY="$(IFS=x; echo "${_chip_dims[*]}")"
        export TPU_TOPOLOGY
      fi
      if [ -z "${TORCH_TPU_DEVICES_PER_HOST:-}" ]; then
        export TORCH_TPU_DEVICES_PER_HOST="$(( _chips_per_host * _cores_per_chip ))"
      fi
      if [ -z "$TOPOLOGY" ]; then
        _dims=("${_chip_dims[@]}")
        [ "$_cores_per_chip" -gt 1 ] && _dims+=("$_cores_per_chip")
        TOPOLOGY="$(IFS=,; echo "${_dims[*]}")"
      fi
    fi
  fi
  if [ -n "$TOPOLOGY" ]; then
    export TORCH_TPU_TOPOLOGY="$TOPOLOGY"
    if [[ "$SERVER_ARG_FIELDS" == *" torch_tpu_topology "* ]]; then
      ARGS+=(--torch-tpu-topology "$TOPOLOGY")
      echo "serve_sglang: multi-host torch_tpu_topology=$TOPOLOGY" >&2
    else
      echo "serve_sglang: multi-host TORCH_TPU_TOPOLOGY=$TOPOLOGY (--torch-tpu-topology left out: not in this SGLang)" >&2
    fi
  fi
fi
TIMEOUT_LOG="warmup=${SGLANG_WARMUP_TIMEOUT}s"
if [ -n "$HAS_WATCHDOG" ]; then
  TIMEOUT_LOG+=" watchdog=caller's"
elif [[ "$SERVER_ARG_FIELDS" == *" watchdog_timeout "* ]]; then
  ARGS+=(--watchdog-timeout "${SGLANG_WATCHDOG_TIMEOUT_S:-3600}")
  TIMEOUT_LOG+=" watchdog=${SGLANG_WATCHDOG_TIMEOUT_S:-3600}s"
else
  TIMEOUT_LOG+=" watchdog=left out (no --watchdog-timeout in this SGLang)"
fi
if [ -n "$HAS_DIST_TIMEOUT" ]; then
  TIMEOUT_LOG+=" dist=caller's"
elif [[ "$SERVER_ARG_FIELDS" == *" dist_timeout "* ]]; then
  ARGS+=(--dist-timeout "${SGLANG_DIST_TIMEOUT_S:-1800}")
  TIMEOUT_LOG+=" dist=${SGLANG_DIST_TIMEOUT_S:-1800}s"
else
  TIMEOUT_LOG+=" dist=left out (no --dist-timeout in this SGLang)"
fi
echo "serve_sglang: timeouts $TIMEOUT_LOG" >&2

echo "serve_sglang: profiler armed (SGLANG_TORCH_PROFILER_DIR=$PROFILE_DIR, PYTHON_TRACER_LEVEL=$PYTHON_TRACER_LEVEL)" >&2

"$PY" - "$PROFILE_DIR/server_env.json" sglang <<'PY' 2>/dev/null || true
import json, os, pathlib, platform, sys
from importlib import metadata

def ver(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None

env_doc = {
    "python_version": platform.python_version(),
    "jax_version": ver("jax"),
    "jaxlib_version": ver("jaxlib"),
    "torch_version": ver("torch"),
    "torch_tpu_version": ver("torch_tpu"),
    "engine_version": ver(sys.argv[2]),
    "libtpu_init_args": os.environ.get("LIBTPU_INIT_ARGS") or None,
    "xla_flags": os.environ.get("XLA_FLAGS") or None,
}
pathlib.Path(sys.argv[1]).write_text(
    json.dumps(env_doc, indent=2) + "\n", encoding="utf-8")
PY

FILES_PID=""
if [ "$WORKER_ID" = 0 ]; then
  FILES_LOG="${PROFILE_DIR%/}.files.log"
  "$PY" -m http.server "$FILES_PORT" --directory "$PROFILE_DIR" \
    >"$FILES_LOG" 2>&1 &
  FILES_PID=$!
  sleep 1
  if kill -0 "$FILES_PID" 2>/dev/null; then
    echo "serve_sglang: profile directory served on port $FILES_PORT" >&2
  else
    echo "serve_sglang: WARNING: the file server on port $FILES_PORT did not" \
      "start ($(tail -n 1 "$FILES_LOG")); fetch traces with job artifacts" \
      "where the backend allows it" >&2
  fi
fi

"$PY" -m sglang.launch_server "${ARGS[@]}" &
SGLANG_PID=$!
trap 'kill "$SGLANG_PID" 2>/dev/null' TERM INT
set +e
wait "$SGLANG_PID"
STATUS=$?
while kill -0 "$SGLANG_PID" 2>/dev/null; do
  wait "$SGLANG_PID"
  STATUS=$?
done
[ -n "$FILES_PID" ] && kill "$FILES_PID" 2>/dev/null
exit "$STATUS"
