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
# Start `vllm serve` with its profiler armed, and serve the profile directory
# so a trace can be fetched while the server runs. Arguments go to `vllm serve`.
#
# vLLM >= 0.22 registers /start_profile only with --profiler-config, and
# vllm_torchtpu's worker writes TPU traces to its torch_profiler_dir (it no
# longer reads VLLM_TORCH_PROFILER_DIR, which is still set for older images).
# With our config the phased profiler is on (USE_PHASED_PROFILER=true,
# max_iterations=5): one short trace per inference phase rather than one long
# one. PYTHON_TRACER_LEVEL=0 keeps the Python tracer from filling the profiler's
# event buffer, which on a large model leaves host-only traces with no TPU
# timeline. None of it costs anything until /start_profile is called. The
# directory is served on its own port because `job artifacts` on gke_job
# cannot read a running pod's files.
#
# --xla_xprof_register_llo_debug_info puts the LLO source map in the trace,
# which `get_llo_analysis` and any kernel-level read need. libtpu reads
# LIBTPU_INIT_ARGS once, at backend start, so a server started without it
# cannot be given it later. On v7x (Qwen3-0.6B, libtpu 0.0.42.1) it made
# the trace 1.8x larger. Custom-call tracing is left off: it inflates traces
# 6-12x and skews kernel timings.
#
# Environment: VLLM_PROFILE_DIR (default artifacts/vllm_profile),
#              VLLM_PROFILE_FILES_PORT (default 8790; serves VLLM_PROFILE_DIR
#                on GET and structured in-job /_capture_load on POST),
#              VLLM_PROFILE_LLO (default 1; 0 leaves LIBTPU_INIT_ARGS as is),
#              VLLM_PROFILE_MAX_ITERATIONS (default 5; steps per phase),
#              USE_PHASED_PROFILER (default true when our --profiler-config is
#                used; a value the caller sets is kept),
#              PYTHON_TRACER_LEVEL (default 0; a value the caller sets is kept),
#              VLLM_ENGINE_READY_TIMEOUT_S (default 3600),
#              VLLM_ENGINE_ITERATION_TIMEOUT_S (default 1800),
#              VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS (default 1800),
#              VLLM_HTTP_TIMEOUT_KEEP_ALIVE (default 120),
#              VLLM_START_STALL_S (default 0, opt-in: when > 0, a start that
#                prints nothing for this long before it serves ends transient),
#              VLLM_DISTRIBUTED_TIMEOUT_S (default the engine-ready one, passed as
#                --distributed-timeout-seconds when this vLLM has the flag);
#              a timeout the caller sets, or passes as a flag, is kept;
#              multi-host, set by compute: TPU_NUM_HOSTS,
#                TPU_WORKER_ID (0 serves), TPU_HEAD_HOST, TPU_CHIPS_PER_HOST;
#              TPU_MULTIHOST_BACKEND (default ray; or mp for vLLM's
#                --nnodes/--headless launch),
#              TPU_MULTIHOST_JOIN_TIMEOUT_S (default 900; how long a host
#                waits for the others before failing),
#              TPU_MULTIHOST_STAGE_TIMEOUT_S (default 7200, mp only; how long a
#                host with its weights waits for the others to have theirs),
#              TPU_MULTIHOST_GATE_PORT (default 13346, mp only),
#              TPU_MULTIHOST_RAY_PORT (default 6379);
#              single host with --data-parallel-size > 1:
#                TPU_SINGLEHOST_DP_PORT_BASE (default 9200; 0 pins nothing):
#                the first of the fixed ports given to vllm_torchtpu as
#                TORCH_TPU_SLICEBUILDER_ADDRESSES and TORCH_TPU_DP_MASTER_PORT;
#                either the caller sets is kept;
#              VLLM_DP_MASTER_IP: where the data-parallel ranks of one host meet
#                (default its loopback); when that is an IPv6 address it is
#                passed as --data-parallel-address
# Patches: when the working directory holds vllm_patches.txt, each line names
# a patch file there, applied in order with apply_vllm_patch.sh (beside this
# script) before vLLM starts; one that does not apply (exit 4) fails the server.
# Usage, in launch_vllm.sh:
#   exec bash serve_vllm.sh "$(cat weights_path.txt)" --port 8000 ...

set -eo pipefail

PROFILE_DIR="${VLLM_PROFILE_DIR:-$PWD/artifacts/vllm_profile}"
FILES_PORT="${VLLM_PROFILE_FILES_PORT:-8790}"

# Resolved, since the default interpreter is a bare `python3`, and with a
# leading ~ expanded, since Kubernetes passes env values through as is. A
# shell is not a Python: a runtime that took `--interpreter bash` for one
# exported it here.
PY="${TPU_AGENT_SUITE_PYTHON:-python3}"
case "${PY##*/}" in bash | sh | dash | zsh | ksh) PY=python3 ;; esac
PY="$(command -v "${PY/#\~/$HOME}" || true)"
VLLM="$(dirname "$PY")/vllm"
[ -x "$VLLM" ] || VLLM="$(command -v vllm)"
# Only a multi-host server needs Ray, and only then must it be there.
RAY="$(dirname "$PY")/ray"
[ -x "$RAY" ] || RAY="$(command -v ray || echo ray)"

mkdir -p "$PROFILE_DIR"
export VLLM_TORCH_PROFILER_DIR="$PROFILE_DIR"
export PYTHON_TRACER_LEVEL="${PYTHON_TRACER_LEVEL:-0}"
# A value the caller gave the flag, true or false, is kept.
LLO_FLAG="--xla_xprof_register_llo_debug_info"
if [ "${VLLM_PROFILE_LLO:-1}" = 0 ]; then
  echo "serve_vllm: LLO debug info off (VLLM_PROFILE_LLO=0)" >&2
elif [[ " ${LIBTPU_INIT_ARGS:-} " == *" $LLO_FLAG"[=\ ]* ]]; then
  echo "serve_vllm: keeping the caller's $LLO_FLAG" >&2
else
  export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:+$LIBTPU_INIT_ARGS }$LLO_FLAG=true"
  echo "serve_vllm: LLO debug info on (LIBTPU_INIT_ARGS=$LIBTPU_INIT_ARGS)" >&2
fi

# vLLM's timeouts are sized for GPUs. Compiling a 30B model for TPU runs past
# the 600 s engine-ready, 60 s iteration and 300 s execute-model defaults, and
# a timeout there kills a healthy server that is still compiling: the most
# common failed first launch in onboarding runs (gemma-4-31B-it, Qwen3.8-27B).
# Also raise HTTP keep-alive above vllm bench serve's 60 s aiohttp pool timeout
# (uvicorn defaults to 5 s) so burst starts do not reuse server-closed sockets.
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
export VLLM_ENGINE_ITERATION_TIMEOUT_S="${VLLM_ENGINE_ITERATION_TIMEOUT_S:-1800}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-1800}"
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE="${VLLM_HTTP_TIMEOUT_KEEP_ALIVE:-120}"
echo "serve_vllm: timeouts engine_ready=${VLLM_ENGINE_READY_TIMEOUT_S}s" \
  "iteration=${VLLM_ENGINE_ITERATION_TIMEOUT_S}s" \
  "execute_model=${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS}s" \
  "http_keep_alive=${VLLM_HTTP_TIMEOUT_KEEP_ALIVE}s" >&2

if [ -f vllm_patches.txt ]; then
  N=0
  while read -r name; do
    [ -n "$name" ] || continue
    rc=0
    bash "$(dirname "${BASH_SOURCE[0]}")/apply_vllm_patch.sh" "$name" >&2 </dev/null || rc=$?
    if [ "$rc" -eq 4 ]; then
      echo "serve_vllm: patch does not apply: $name" >&2
      exit 4
    elif [ "$rc" -ne 0 ]; then
      echo "serve_vllm: patch failed (exit $rc): $name" >&2
      exit "$rc"
    fi
    N=$((N + 1))
  done < vllm_patches.txt
  echo "serve_vllm: applied $N patch(es) from vllm_patches.txt" >&2
fi

# apply_vllm_patch.sh patches the plugin in place, which changes compiled
# programs but not the image the compile caches are keyed on: a patched build
# gets its own folder named for the patches it has. Local caches use a sibling
# `-patch-<key>` folder inside the image's folder (so gke_job's compile-cache
# pruning removes them with it); `gs://` URLs use a child `/patch-<key>` folder
# so they stay inside the configured prefix and its IAM grant.
PATCHES="$("$PY" -c 'import importlib.util, os; s = importlib.util.find_spec("vllm_torchtpu"); print("VLLM_TORCHTPU_PKG=" + list(s.submodule_search_locations)[0])' 2>/dev/null \
  | sed -n 's/^VLLM_TORCHTPU_PKG=//p' | tail -n 1 || true)/.tpu_agent_suite_patches"
if [ -s "$PATCHES" ]; then
  KEY="patch-$(sort -u "$PATCHES" | sha256sum | cut -c1-12)"
  for var in VLLM_CACHE_ROOT TORCH_TPU_INTERNAL_TIER3_COMPILATION_CACHE_ROOT \
    TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT; do
    if [ -n "${!var:-}" ]; then
      _val="${!var}"
      while [[ "$_val" == */ ]]; do _val="${_val%/}"; done
      case "$_val" in
        gs://*) export "$var=$_val/$KEY" ;;
        *) export "$var=$_val-$KEY" ;;
      esac
    fi
  done
  echo "serve_vllm: patched vllm_torchtpu; compile caches keyed with $KEY" >&2
fi

ARGS=("$@")
resolve_dp_addr() {
  "$PY" - "$1" <<'PY' 2>/dev/null || true
import ipaddress, socket, sys, time
h = sys.argv[1].strip().strip("[]")
try:
    ipaddress.ip_address(h); print(h); raise SystemExit(0)
except ValueError:
    pass
for _ in range(15):
    try:
        print(socket.getaddrinfo(h, None, type=socket.SOCK_STREAM)[0][4][0])
        raise SystemExit(0)
    except (OSError, IndexError):
        time.sleep(1)
PY
}
_dp_size=1
_tp_size=1
_pp_size=1
_pcp_size=1
_dp_local=""
_dp_ip=""
_nnodes=1
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  case "${ARGS[i]}" in
    --data-parallel-size | -dp)
      ((i + 1 < ${#ARGS[@]})) && _dp_size="${ARGS[i + 1]}" ;;
    --data-parallel-size=* | -dp=*)
      _dp_size="${ARGS[i]#*=}" ;;
    --data-parallel-size-local | -dpl)
      ((i + 1 < ${#ARGS[@]})) && _dp_local="${ARGS[i + 1]}" ;;
    --data-parallel-size-local=* | -dpl=*)
      _dp_local="${ARGS[i]#*=}" ;;
    --tensor-parallel-size | -tp)
      ((i + 1 < ${#ARGS[@]})) && _tp_size="${ARGS[i + 1]}" ;;
    --tensor-parallel-size=* | -tp=*)
      _tp_size="${ARGS[i]#*=}" ;;
    --pipeline-parallel-size | -pp)
      ((i + 1 < ${#ARGS[@]})) && _pp_size="${ARGS[i + 1]}" ;;
    --pipeline-parallel-size=* | -pp=*)
      _pp_size="${ARGS[i]#*=}" ;;
    --prefill-context-parallel-size | -pcp)
      ((i + 1 < ${#ARGS[@]})) && _pcp_size="${ARGS[i + 1]}" ;;
    --prefill-context-parallel-size=* | -pcp=*)
      _pcp_size="${ARGS[i]#*=}" ;;
    --nnodes | -n)
      ((i + 1 < ${#ARGS[@]})) && _nnodes="${ARGS[i + 1]}" ;;
    --nnodes=* | -n=*)
      _nnodes="${ARGS[i]#*=}" ;;
    --data-parallel-address)
      if ((i + 1 < ${#ARGS[@]})); then
        _ip="$(resolve_dp_addr "${ARGS[i + 1]}")"
        [ -n "$_ip" ] && ARGS[i + 1]="$_ip"
        _dp_ip="${ARGS[i + 1]}"
      fi ;;
    --data-parallel-address=*)
      _ip="$(resolve_dp_addr "${ARGS[i]#*=}")"
      [ -n "$_ip" ] && ARGS[i]="--data-parallel-address=$_ip"
      _dp_ip="${ARGS[i]#*=}" ;;
  esac
done
if [ "${TPU_MULTIHOST_BACKEND:-}" = mp ] && [ -n "${TPU_HEAD_HOST:-}" ] \
  && [[ "$_dp_size" =~ ^[0-9]+$ ]] && [ "$_dp_size" -gt 1 ]; then
  _ip="$(resolve_dp_addr "$TPU_HEAD_HOST")"
  [ -n "$_ip" ] && TPU_HEAD_HOST="$_ip"
fi
# Data parallel on one host: vllm_torchtpu picks the SliceBuilder ports and the
# DP master port with portpicker and releases them long before its replicas
# bind them, so another process can take one meanwhile ("TPU initialization
# failed: Failed to start the gRPC server"). Fixed ports are not handed out in
# that window: one SliceBuilder port per rank (TP x PP x PCP x DP, matching
# world_size_across_dp) from the base (base..base+ranks-1), and the master port
# at base+ranks+2 (leaving a 2-port gap above the last SliceBuilder port as
# headroom, e.g. 9200..9207 and 9210 for 8 ranks). The default base keeps them
# inside the 8080-9299 range allowed in restricted-port pods. Underscore
# flags (e.g. --data_parallel_size) and sizes set via --config stay unpinned.
_is_multihost_flag=0
if [[ "$_nnodes" =~ ^[0-9]+$ ]] && [ "$_nnodes" -gt 1 ]; then
  _is_multihost_flag=1
elif [[ "$_dp_local" =~ ^[0-9]+$ ]] && [[ "$_dp_size" =~ ^[0-9]+$ ]] \
  && [ "$_dp_local" -lt "$_dp_size" ]; then
  _is_multihost_flag=1
fi
if [[ "${TPU_NUM_HOSTS:-1}" =~ ^[0-9]+$ ]] && [ "${TPU_NUM_HOSTS:-1}" -le 1 ] \
  && [ "$_is_multihost_flag" -eq 0 ] \
  && [[ "$_dp_size" =~ ^[0-9]+$ ]] && [ "$_dp_size" -gt 1 ] \
  && [[ "$_tp_size" =~ ^[0-9]+$ ]] && [ "$_tp_size" -ge 1 ] \
  && [[ "$_pp_size" =~ ^[0-9]+$ ]] && [ "$_pp_size" -ge 1 ] \
  && [[ "$_pcp_size" =~ ^[0-9]+$ ]] && [ "$_pcp_size" -ge 1 ]; then
  _port_base="${TPU_SINGLEHOST_DP_PORT_BASE:-9200}"
  if [[ "$_port_base" =~ ^[0-9]+$ ]] && [ "$_port_base" -gt 0 ]; then
    _ranks=$((10#$_dp_size * 10#$_tp_size * 10#$_pp_size * 10#$_pcp_size))
    _port_base_num=$((10#$_port_base))
    if ((_port_base_num + _ranks + 2 > 65535)); then
      echo "serve_vllm: warning: TPU_SINGLEHOST_DP_PORT_BASE=${_port_base} + ${_ranks} + 2 exceeds 65535; skipping port pinning" >&2
    else
      if [ -z "${TPU_SINGLEHOST_DP_PORT_BASE:-}" ] \
        && ((_port_base_num + _ranks + 2 > 9299)); then
        echo "serve_vllm: warning: default pinned ports exceed 9299 (${_port_base_num}..$((_port_base_num + _ranks + 2))); set TPU_SINGLEHOST_DP_PORT_BASE if restricted" >&2
      fi
      if [ -z "${TORCH_TPU_SLICEBUILDER_ADDRESSES:-}" ]; then
        _addrs=""
        for ((r = 0; r < _ranks; r++)); do
          _addrs+="${_addrs:+,}localhost:$((_port_base_num + r))"
        done
        export TORCH_TPU_SLICEBUILDER_ADDRESSES="$_addrs"
      fi
      export TORCH_TPU_DP_MASTER_PORT="${TORCH_TPU_DP_MASTER_PORT:-$((_port_base_num + _ranks + 2))}"
      echo "serve_vllm: single-host data parallel (${_ranks} ranks):" \
        "TORCH_TPU_SLICEBUILDER_ADDRESSES=$TORCH_TPU_SLICEBUILDER_ADDRESSES" \
        "TORCH_TPU_DP_MASTER_PORT=$TORCH_TPU_DP_MASTER_PORT" >&2
    fi
  fi
fi
# Data parallel where the loopback is IPv6 only: vLLM's ranks default to
# 127.0.0.1 and hang until their rendezvous timeout. Pass this host's IPv6
# loopback when the caller did not specify --data-parallel-address. Nothing
# changes where the loopback is IPv4.
dp_loopback() {
  if [ -n "${VLLM_DP_MASTER_IP:-}" ]; then
    echo "$VLLM_DP_MASTER_IP"
    return 0
  fi
  "$PY" - dp-loopback <<'PY' 2>/dev/null || true
import socket
try:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
    print("127.0.0.1")
except OSError:
    print("::1")
PY
}
if [[ "$_dp_size" =~ ^[0-9]+$ ]] && [ "$_dp_size" -gt 1 ] \
  && [ -z "$_dp_ip" ] && [ "${TPU_NUM_HOSTS:-1}" = 1 ] \
  && [ "$_is_multihost_flag" -eq 0 ]; then
  _dp_ip="$(dp_loopback)"
  case "$_dp_ip" in
    *:*)
      ARGS+=(--data-parallel-address "$_dp_ip")
      echo "serve_vllm: the ranks meet over IPv6: --data-parallel-address $_dp_ip" >&2 ;;
  esac
fi
OWN_CONFIG=""
for arg in "$@"; do
  case "$arg" in
    --profiler-config | --profiler-config[=.]*) OWN_CONFIG=1 ;;
  esac
done
# Appending ours after the caller's would silently override it.
if [ -n "$OWN_CONFIG" ]; then
  # Only ours is known to carry torch_profiler_dir, without which the phased
  # profiler refuses to start, so it is left as the caller set it.
  echo "serve_vllm: keeping the caller's --profiler-config; TPU traces go" \
    "to its torch_profiler_dir, and USE_PHASED_PROFILER is left as set" >&2
elif "$PY" -c "import vllm.config.profiler" >/dev/null 2>&1; then
  # The module ships with --profiler-config; cheaper than `--help=all`.
  export USE_PHASED_PROFILER="${USE_PHASED_PROFILER:-true}"
  if [ "$USE_PHASED_PROFILER" = true ] || [ -n "${VLLM_PROFILE_MAX_ITERATIONS:-}" ]; then
    MAX_ITERS="${VLLM_PROFILE_MAX_ITERATIONS:-5}"
    ARGS+=(--profiler-config
      "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"$PROFILE_DIR\", \"max_iterations\": $MAX_ITERS, \"ignore_frontend\": true}")
  else
    MAX_ITERS="none"
    ARGS+=(--profiler-config
      "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"$PROFILE_DIR\", \"ignore_frontend\": true}")
  fi
  echo "serve_vllm: profiler armed (--profiler-config," \
    "USE_PHASED_PROFILER=$USE_PHASED_PROFILER," \
    "PYTHON_TRACER_LEVEL=$PYTHON_TRACER_LEVEL," \
    "max_iterations=$MAX_ITERS), traces under $PROFILE_DIR" >&2
else
  echo "serve_vllm: WARNING: this vLLM has no --profiler-config; only" \
    "VLLM_TORCH_PROFILER_DIR is set. If /openapi.json lists no" \
    "/start_profile, this server cannot be profiled." >&2
fi

# Whether this vLLM has an engine option: an unknown flag fails `vllm serve`.
# Its import takes seconds, so the options are read once, when first asked for.
ENGINE_FIELDS=""
engine_has_field() {
  [ -n "$ENGINE_FIELDS" ] || ENGINE_FIELDS=" $("$PY" -c 'from vllm.engine.arg_utils import EngineArgs
print(*EngineArgs.__dataclass_fields__)' 2>/dev/null) "
  [[ "$ENGINE_FIELDS" == *" $1 "* ]]
}

# Collectives wait at most this long. The first one waits for the slowest rank's
# weight load, so it gets the start's own limit: at 1800 s, ranks done early gave
# up on one that loaded for 2326 s. Steps have their own limit above. Only
# where this vLLM has the flag: an unknown one fails `vllm serve`.
OWN_DIST_TIMEOUT=""
for arg in "$@"; do
  case "$arg" in
    --distributed-timeout-seconds | --distributed-timeout-seconds=*) OWN_DIST_TIMEOUT=1 ;;
  esac
done
if [ -z "$OWN_DIST_TIMEOUT" ] && engine_has_field distributed_timeout_seconds; then
  ARGS+=(--distributed-timeout-seconds "${VLLM_DISTRIBUTED_TIMEOUT_S:-$VLLM_ENGINE_READY_TIMEOUT_S}")
fi

# With expert parallelism each rank keeps its own experts, yet the engine reads
# every expert on every rank unless told not to. fetch_weights.py counts on it:
# it reads only this host's experts into memory. Not where the experts are not
# one block a rank: fetch_weights.py then reads all of them (OTHER_EXPERTS), and
# not every vLLM's filter knows such a layout.
case " $* ${TPU_EXPERT_PLACEMENT:+round_robin} " in
  *ep-weight-filter* | *--enable-eplb* | *round_robin*) ;;
  *" --enable-expert-parallel "*)
    if engine_has_field enable_ep_weight_filter; then
      ARGS+=(--enable-ep-weight-filter)
      echo "serve_vllm: each rank reads its own experts: --enable-ep-weight-filter" >&2
    fi
    ;;
esac

# Multi-host: one vLLM server across the hosts of a slice. Every host ran
# everything above, so env, patches, compile-cache folders and the weights
# path are the same on each; only here do they part. Host 0 (the leader)
# serves; the others lend it their chips. TPU_* come from compute.
NUM_HOSTS="${TPU_NUM_HOSTS:-1}"
RAY_STARTED=""
if [ "$NUM_HOSTS" -gt 1 ]; then
  WORKER_ID="${TPU_WORKER_ID:-0}"
  HEAD="${TPU_HEAD_HOST:?serve_vllm: TPU_NUM_HOSTS=$NUM_HOSTS but no TPU_HEAD_HOST}"
  export TPU_MULTIHOST_BACKEND="${TPU_MULTIHOST_BACKEND:-ray}"
  RAY_PORT="${TPU_MULTIHOST_RAY_PORT:-6379}"
  echo "serve_vllm: host $WORKER_ID of $NUM_HOSTS," \
    "backend $TPU_MULTIHOST_BACKEND, leader $HEAD" >&2

  # Retries the command after $1 (what it waits for) until it succeeds, or
  # fails this host after TPU_MULTIHOST_JOIN_TIMEOUT_S: a host that never
  # comes would otherwise hold the others' chips until the job's timeout.
  wait_for() {
    local what="$1" deadline=$((SECONDS + ${TPU_MULTIHOST_JOIN_TIMEOUT_S:-900}))
    shift
    until "$@"; do
      if [ "$SECONDS" -ge "$deadline" ]; then
        echo "serve_vllm: gave up waiting for $what" >&2
        return 1
      fi
      sleep 2
    done
  }

  case "$TPU_MULTIHOST_BACKEND" in
    ray)
      if [ "$WORKER_ID" != 0 ]; then
        # shellcheck disable=SC2317  # called through wait_for
        head_up() { timeout 2 bash -c ": </dev/tcp/$HEAD/$RAY_PORT" 2>/dev/null; }
        wait_for "the Ray head at $HEAD:$RAY_PORT" head_up
        "$RAY" start --address="$HEAD:$RAY_PORT" --block &
        RAY_PID=$!
        STOPPED=0
        trap 'STOPPED=1; kill "$RAY_PID" 2>/dev/null' TERM INT
        rc=0
        wait "$RAY_PID" || rc=$?
        while kill -0 "$RAY_PID" 2>/dev/null; do
          rc=0
          wait "$RAY_PID" || rc=$?
        done
        # Ray exits non-zero when the head goes, which is how a finished
        # leader ends too; fail only if the worker died while the head stayed up.
        if [ "$rc" -ne 0 ] && [ "$STOPPED" = 0 ] && head_up; then
          exit "$rc"
        fi
        exit 0
      fi
      "$RAY" start --head --port="$RAY_PORT"
      RAY_STARTED=1
      export RAY_ADDRESS="127.0.0.1:$RAY_PORT"
      # Ray counts /dev/vfio/[0-9]* per host (8 on 4-chip dual-core tpu7x).
      TPUS_PER_HOST="${TPU_CHIPS_PER_HOST:-4}"
      vfio=(/dev/vfio/[0-9]*)
      [ -e "${vfio[0]}" ] && [ "${#vfio[@]}" -gt "$TPUS_PER_HOST" ] && TPUS_PER_HOST="${#vfio[@]}"
      TOTAL_CHIPS=$((NUM_HOSTS * TPUS_PER_HOST))
      # shellcheck disable=SC2317  # called through wait_for
      ray_complete() {
        "$RAY" status 2>/dev/null | grep -qE "/${TOTAL_CHIPS}\.0 TPU"
      }
      if ! wait_for "$TOTAL_CHIPS TPU chips in Ray" ray_complete; then
        "$RAY" status >&2 || true
        "$RAY" stop --force >/dev/null 2>&1 || true
        exit 1
      fi
      echo "serve_vllm: all $NUM_HOSTS hosts joined ($TOTAL_CHIPS chips)" >&2
      ;;
    mp)
      # vLLM's own multi-node launch: `vllm serve` on every host, headless
      # on all but the leader, which they rendezvous at -- by DP rank when
      # data-parallel, by --nnodes when tensor/pipeline-parallel.
      DP=1
      HAS_ASC=""
      prev=""
      for arg in "${ARGS[@]}"; do
        case "$prev" in
          --data-parallel-size | -dp) DP="$arg" ;;
        esac
        case "$arg" in
          --data-parallel-size=* | -dp=*) DP="${arg#*=}" ;;
          --api-server-count | --api-server-count=* | -asc | -asc=*) HAS_ASC=1 ;;
        esac
        prev="$arg"
      done
      if [ "$DP" -gt 1 ]; then
        if [ $((DP % NUM_HOSTS)) -ne 0 ]; then
          echo "serve_vllm: --data-parallel-size ($DP) must be a multiple of TPU_NUM_HOSTS ($NUM_HOSTS)" >&2
          exit 2
        fi
        DP_LOCAL=$((DP / NUM_HOSTS))
        ARGS+=(--data-parallel-size-local "$DP_LOCAL"
          --data-parallel-address "$HEAD"
          --data-parallel-rpc-port "${TPU_MULTIHOST_DP_PORT:-13345}")
        [ "$WORKER_ID" = 0 ] || ARGS+=(
          --data-parallel-start-rank $((WORKER_ID * DP_LOCAL)))
      else
        ARGS+=(--nnodes "$NUM_HOSTS" --node-rank "$WORKER_ID"
          --master-addr "$HEAD" --master-port 29500)
      fi
      # A slower host may still be staging a large checkpoint when vLLM's
      # rendezvous gives up, so each host reports to host 0 and none starts
      # vLLM before all have. A host that fails before this exits, which ends
      # the job; hosts started by hand wait for it until the limit.
      "$PY" - host_barrier "$HEAD" "$WORKER_ID" "$NUM_HOSTS" \
        "${TPU_MULTIHOST_GATE_PORT:-13346}" \
        "${TPU_MULTIHOST_STAGE_TIMEOUT_S:-7200}" <<'PY' || exit 1
import socket, sys, time
head = sys.argv[2].strip("[]")
me, hosts, port, limit = map(int, sys.argv[3:])
start = time.monotonic()
said = start - 30


def waiting(what):
    """Says so now and each 30 s; ends this host at the limit."""
    global said
    now = time.monotonic()
    if now - start >= limit:
        sys.exit(f"serve_vllm: gave up after {limit}s waiting for {what}")
    if now - said >= 30:
        said = now
        print(f"serve_vllm: weights staged; waiting for {what}",
              file=sys.stderr, flush=True)


def lead():
    # The family the others dial, as they get it from the same name.
    while True:
        try:
            family = socket.getaddrinfo(head, port,
                                        type=socket.SOCK_STREAM)[0][0]
            break
        except OSError:  # a job's names can take a moment to appear
            waiting(f"the name {head}")
            time.sleep(1)
    here = {}
    with socket.create_server(("", port), family=family) as server:
        server.settimeout(1)
        while missing := sorted(set(range(1, hosts)) - set(here)):
            waiting("host " + ", ".join(map(str, missing)))
            try:
                conn = server.accept()[0]
            except OSError:  # nobody yet
                continue
            try:
                conn.settimeout(5)
                host = int(conn.recv(16))
            except (OSError, ValueError):
                host = 0
            if 0 < host < hosts:  # a host that asks again replaces itself
                conn, here[host] = here.get(host), conn
            if conn:
                conn.close()
        for conn in here.values():
            conn.sendall(b"go")


def follow():
    while True:
        try:
            with socket.create_connection((head, port), timeout=5) as conn:
                conn.sendall(b"%d\n" % me)
                conn.settimeout(1)
                while True:
                    try:
                        if conn.recv(2):
                            return
                        break  # host 0 went; it may come back
                    except TimeoutError:
                        waiting("the other hosts (see host 0's log)")
        except OSError:
            pass
        waiting("host 0")
        time.sleep(1)


follow() if me else lead()
print(f"serve_vllm: all {hosts} hosts have their weights", file=sys.stderr)
PY
      if [ "$WORKER_ID" != 0 ]; then
        [ -z "$HAS_ASC" ] || ARGS+=(--api-server-count 0)
        exec "$VLLM" serve "${ARGS[@]}" --headless
      fi
      ;;
    *)
      echo "serve_vllm: TPU_MULTIHOST_BACKEND must be ray or mp" >&2
      exit 2
      ;;
  esac
fi

"$PY" - "$PROFILE_DIR/server_env.json" vllm <<'PY' 2>/dev/null || true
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

VLLM_PORT=8000
CAPTURE_API_KEY="${VLLM_API_KEY:-}"
prev=""
for arg in "${ARGS[@]}"; do
  case "$prev" in
    --port | -p) VLLM_PORT="$arg" ;;
    --api-key) CAPTURE_API_KEY="$arg" ;;
  esac
  case "$arg" in
    --port=* | -p=*) VLLM_PORT="${arg#*=}" ;;
    --api-key=*) CAPTURE_API_KEY="${arg#*=}" ;;
  esac
  prev="$arg"
done

FILES_LOG="${PROFILE_DIR%/}.files.log"
# Dual-stack profile files server + loopback-only /_capture_load endpoint so
# high-concurrency XProf captures run over loopback inside the server job.
TAS_CAPTURE_API_KEY="$CAPTURE_API_KEY" \
  "$PY" - profile_files_server "$FILES_PORT" "$PROFILE_DIR" "$VLLM_PORT" <<'PY' \
  >"$FILES_LOG" 2>&1 &
import concurrent.futures as cf, contextlib, http.server, json, os, re, socket
import statistics, sys, threading, time, urllib.request, uuid

files_port, profile_dir, default_vllm_port = int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
_API_KEY = os.environ.get("TAS_CAPTURE_API_KEY") or ""
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_LOCK, _JOBS = threading.Lock(), {}
_LOOPBACK_ADDRS = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}
_GAUGES = ("vllm:num_requests_running", "vllm:num_requests_waiting",
           "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")
_AVG_GAUGES = {"vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"}
_COUNTERS = ("vllm:prompt_tokens_total", "vllm:generation_tokens_total")
_WANTED = set(_GAUGES) | set(_COUNTERS)
_METRIC_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+eE0-9.]+)")


def _clamp(val, default, lo, hi, cast=int):
    if val is None:
        return default
    try:
        return max(lo, min(hi, cast(val)))
    except (TypeError, ValueError):
        return None


def _auth_headers(extra=None):
    hdrs = dict(extra or {})
    if _API_KEY:
        hdrs["Authorization"] = f"Bearer {_API_KEY}"
    return hdrs


def _find_base_url(port):
    for host in ("127.0.0.1", "[::1]"):
        for path in ("/health", "/v1/models"):
            with contextlib.suppress(Exception):
                req = urllib.request.Request(f"http://{host}:{port}{path}", headers=_auth_headers())
                with _OPENER.open(req, timeout=5) as r:
                    if 200 <= r.status < 300:
                        return f"http://{host}:{port}"
    return None


def _post_empty(url, timeout=60.0):
    req = urllib.request.Request(url, data=b"", headers=_auth_headers(), method="POST")
    with _OPENER.open(req, timeout=timeout) as r:
        r.read()


def _scrape_metrics(base_url):
    try:
        with _OPENER.open(f"{base_url}/metrics", timeout=5) as r:
            text = r.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    buckets = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _METRIC_RE.match(line)
        if m and m.group(1) in _WANTED:
            with contextlib.suppress(ValueError):
                buckets.setdefault(m.group(1), []).append(float(m.group(2)))
    if not buckets:
        return None
    return {k: (statistics.fmean(v) if k in _AVG_GAUGES else sum(v)) for k, v in buckets.items()}


def _summarize_metrics(gauge_samples, pre_counters, post_counters):
    out = {}
    for name in _GAUGES:
        vals = [s[name] for s in gauge_samples if name in s]
        if vals:
            out[name] = {"min": round(min(vals), 4),
                         "median": round(statistics.median(vals), 4),
                         "max": round(max(vals), 4)}
    if pre_counters and post_counters:
        for name in _COUNTERS:
            if name in pre_counters and name in post_counters:
                out[name] = {"delta": round(post_counters[name] - pre_counters[name], 4)}
    return out


def _make_prompt(idx, input_len):
    if input_len <= 1:
        return [108 + (idx % 900)]
    return [108 + (idx % 900), 108 + (idx // 900)] + [42] * (input_len - 2)


def _run_load(lid, cfg):
    started, done_evt, gauge_samples = time.monotonic(), threading.Event(), []
    profile_started = False
    succeeded = failed = 0
    first_err = stop_err = base_url = pre_counters = post_counters = None
    model, sampler = cfg["model"], None
    try:
        base_url = _find_base_url(cfg["port"])
        if not base_url:
            raise RuntimeError(f"vLLM server not reachable on loopback port {cfg['port']}")
        if not model:
            req = urllib.request.Request(f"{base_url}/v1/models", headers=_auth_headers())
            with _OPENER.open(req, timeout=15) as r:
                items = json.loads(r.read().decode("utf-8")).get("data") or []
                model = str(items[0].get("id") or "") if items else ""
        if not model:
            raise RuntimeError("could not determine model id from /v1/models")

        deadline = time.monotonic() + cfg["timeout_s"]

        def _send(idx):
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("capture load deadline exceeded")
            payload = json.dumps({
                "model": model, "prompt": _make_prompt(idx, cfg["input_len"]),
                "max_tokens": cfg["output_len"], "temperature": 0.0,
                "ignore_eos": True, "stream": False,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{base_url}/v1/completions", data=payload,
                headers=_auth_headers({"Content-Type": "application/json"}), method="POST")
            with _OPENER.open(req, timeout=max(1.0, rem)) as r:
                r.read()
                return 200 <= r.status < 300

        if cfg["warmup_prompts"] > 0:
            deadline = time.monotonic() + cfg["timeout_s"]
            with cf.ThreadPoolExecutor(max_workers=min(cfg["concurrency"], cfg["warmup_prompts"])) as wpool:
                for fut in cf.as_completed([wpool.submit(_send, 100000 + i) for i in range(cfg["warmup_prompts"])]):
                    fut.result()

        # Reset deadline after warmup so cold-shape compilation does not eat
        # into the profiled load's timeout budget.
        deadline = time.monotonic() + cfg["timeout_s"]
        if cfg["sample_metrics"]:
            pre_counters = _scrape_metrics(base_url)
        if cfg["toggle_profile"]:
            _post_empty(f"{base_url}/start_profile", timeout=60.0)
            profile_started = True
        with cf.ThreadPoolExecutor(max_workers=cfg["concurrency"]) as pool:
            futs = [pool.submit(_send, i) for i in range(cfg["num_prompts"])]
            if cfg["sample_metrics"]:
                def _poll():
                    while not done_evt.wait(0.25):
                        if s := _scrape_metrics(base_url):
                            gauge_samples.append(s)
                sampler = threading.Thread(target=_poll, daemon=True)
                sampler.start()
            for fut in cf.as_completed(futs):
                try:
                    if fut.result():
                        succeeded += 1
                    else:
                        failed += 1
                except Exception as exc:
                    failed += 1
                    first_err = first_err or f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        first_err = first_err or f"{type(exc).__name__}: {exc}"
    finally:
        done_evt.set()
        if sampler is not None:
            sampler.join(timeout=5.0)
        if cfg["sample_metrics"] and base_url:
            post_counters = _scrape_metrics(base_url)
        if profile_started and cfg["toggle_profile"] and base_url:
            try:
                _post_empty(f"{base_url}/stop_profile", timeout=120.0)
            except Exception as exc:
                stop_err = f"POST /stop_profile failed: {exc}"
    ok = (failed == 0 and succeeded == cfg["num_prompts"] and not stop_err)
    err = stop_err or (first_err if not ok else None)
    if not ok and not err:
        err = f"{failed}/{cfg['num_prompts']} capture load requests failed"
    with _LOCK:
        _JOBS[lid].update({
            "status": "done" if ok else "failed",
            "model": model, "base_url": base_url, "sent": cfg["num_prompts"],
            "succeeded": succeeded, "failed": failed,
            "elapsed_s": round(time.monotonic() - started, 2),
            "profile_started": profile_started,
            "profile_stopped": profile_started and not stop_err,
            "runtime_values": _summarize_metrics(gauge_samples, pre_counters, post_counters),
            "sample_error": first_err, "error": err,
        })


class _Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=profile_dir, **kw)

    def _send_json(self, code, obj):
        raw = (json.dumps(obj) + "\n").encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _is_loopback(self):
        return (self.client_address[0] if self.client_address else "") in _LOOPBACK_ADDRS

    def do_GET(self):
        if self.path.startswith("/_capture_load/"):
            if not self._is_loopback():
                return self._send_json(403, {"error": "/_capture_load is loopback-only"})
            lid = self.path.split("/_capture_load/", 1)[1].split("?", 1)[0]
            with _LOCK:
                job = dict(_JOBS[lid]) if lid in _JOBS else None
            self._send_json(200, job) if job else self._send_json(404, {"error": f"unknown load_id: {lid}"})
            return
        super().do_GET()

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/_capture_load":
            return self._send_json(404, {"error": "not found"})
        if not self._is_loopback():
            return self._send_json(403, {"error": "/_capture_load is loopback-only"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            data = json.loads((self.rfile.read(n) if n > 0 else b"{}").decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            conc = _clamp(data.get("concurrency"), 32, 1, 2048)
            cfg = {
                "port": _clamp(data.get("port"), default_vllm_port, 1, 65535),
                "model": str(data.get("model") or "").strip(),
                "concurrency": conc,
                "input_len": _clamp(data.get("input_len"), 1024, 1, 1048576),
                "output_len": _clamp(data.get("output_len"), 128, 1, 32768),
                "num_prompts": _clamp(data.get("num_prompts"), conc or 32, 1, 10000),
                "warmup_prompts": _clamp(data.get("warmup_prompts"), 0, 0, 512),
                "timeout_s": _clamp(data.get("timeout_s"), 300.0, 1.0, 3600.0, float),
                "toggle_profile": bool(data.get("toggle_profile", True)),
                "sample_metrics": bool(data.get("sample_metrics", True)),
            }
            if any(cfg[k] is None for k in ("port", "concurrency", "input_len", "output_len", "num_prompts", "warmup_prompts", "timeout_s")):
                raise ValueError("numeric load parameter is invalid")
        except Exception as exc:
            return self._send_json(400, {"error": f"invalid payload: {exc}"})
        with _LOCK:
            if active := next((k for k, v in _JOBS.items() if v.get("status") == "running"), None):
                return self._send_json(409, {"error": f"capture load already running: {active}"})
            lid = uuid.uuid4().hex[:12]
            _JOBS[lid] = {"load_id": lid, "status": "running",
                          **{k: cfg[k] for k in ("concurrency", "input_len", "output_len", "num_prompts")}}
        threading.Thread(target=_run_load, args=(lid, cfg), daemon=True).start()
        self._send_json(202, {"load_id": lid, "status": "running"})


class _DualStackServer(http.server.ThreadingHTTPServer):
    address_family, allow_reuse_address = socket.AF_INET6, True

    def server_bind(self):
        with contextlib.suppress(OSError):
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()


try:
    srv = _DualStackServer(("", files_port), _Handler)
except OSError:
    srv = http.server.ThreadingHTTPServer(("0.0.0.0", files_port), _Handler)
srv.serve_forever()
PY
FILES_PID=$!
sleep 1
if kill -0 "$FILES_PID" 2>/dev/null; then
  echo "serve_vllm: profile directory served on port $FILES_PORT" >&2
else
  echo "serve_vllm: WARNING: the file server on port $FILES_PORT did not" \
    "start ($(tail -n 1 "$FILES_LOG")); fetch traces with job artifacts" \
    "where the backend allows it" >&2
fi

WATCH_PID="" TAIL_PID=""
if [ "${VLLM_START_STALL_S:-0}" -gt 0 ] 2>/dev/null; then
  # The engine prints as it loads, compiles and warms up. A start that has
  # printed nothing for this long (weights through a dying bucket mount) is
  # stopped with a line the sweep reads as transient. A leader that waits for a
  # slower host is silent too: allow for the slowest host's weight load. The log
  # grows for the server's life, so the profile directory is no place on a mount.
  START_LOG="${PROFILE_DIR%/}.serve.log"
  : >"$START_LOG"
  "$VLLM" serve "${ARGS[@]}" >>"$START_LOG" 2>&1 &
  VLLM_PID=$!
  tail --pid="$VLLM_PID" -n +1 -F "$START_LOG" >&2 2>/dev/null &
  TAIL_PID=$!
  watch_start() {
    local stall=$1 poll=${VLLM_START_STALL_POLL_S:-10} last=-1 still=0 size
    while kill -0 "$VLLM_PID" 2>/dev/null; do
      grep -q "Application startup complete" "$START_LOG" && return
      size=$(stat -c %s "$START_LOG" 2>/dev/null || echo 0)
      if [ "$size" != "$last" ]; then
        last=$size still=0
      elif [ $((still += poll)) -ge "$stall" ]; then
        echo "serve_vllm: start stalled: nothing printed for ${stall}s before" \
          "the server served (transient: start it on another machine)"
        kill "$VLLM_PID" 2>/dev/null
        sleep $((3 * poll))  # its own shutdown first; then without asking
        kill -9 "$VLLM_PID" 2>/dev/null || true
        return
      fi
      sleep "$poll"
    done
  }
  # Into the log, which the job's log follows: no pipe is left held open.
  watch_start "$VLLM_START_STALL_S" </dev/null >>"$START_LOG" 2>&1 &
  WATCH_PID=$!
else
  "$VLLM" serve "${ARGS[@]}" &
  VLLM_PID=$!
fi
# Pass a cancel on to vLLM, and never let the file server outlive it.
trap 'kill "$VLLM_PID" 2>/dev/null' TERM INT
set +e
wait "$VLLM_PID"
STATUS=$?
# A trapped signal ends the first wait early.
while kill -0 "$VLLM_PID" 2>/dev/null; do
  wait "$VLLM_PID"
  STATUS=$?
done
[ -z "$WATCH_PID" ] || kill "$WATCH_PID" 2>/dev/null
[ -z "$TAIL_PID" ] || wait "$TAIL_PID"  # the last lines reach the job's log
kill "$FILES_PID" 2>/dev/null
# Stopping the head ends the other hosts' Ray workers, and with them the job.
[ -z "$RAY_STARTED" ] || "$RAY" stop --force >/dev/null 2>&1
exit "$STATUS"
