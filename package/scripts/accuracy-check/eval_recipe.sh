#!/usr/bin/env bash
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

# Single- and multi-host accuracy-check recipe for `compute submit`.
#
# On a single-host slice (TPU_NUM_HOSTS unset or 1), starts one vLLM server
# from vllm_server_cmd.txt, waits for /health, prints the harness and
# serving-stack versions, sends one smoke request, runs the lm_eval command in
# eval_cmd.txt verbatim through `eval`, prints the eval-summary lines, and
# exits with lm_eval's exit code, or with 3 and an `eval-invalid:` line when
# under EVAL_MIN_PARSED of its questions have a parsed answer. It stops, before
# the server starts where it can, when the chat template thinks unless told not
# to and the command does not set that switch (see check_thinking).
#
# On a multi-host Indexed Job (TPU_NUM_HOSTS > 1, TPU_WORKER_ID and
# TPU_HEAD_HOST set by compute), every host runs vllm_server_cmd.txt (which
# uses serve_vllm.sh or its own multi-host launcher so host 0 serves HTTP and
# hosts 1..N-1 join as workers). Only host 0 checks /health, runs the smoke
# request and lm_eval, and packs outputs; when host 0 finishes (pass or fail),
# it opens a brief TCP done-beacon on EVAL_COORD_PORT before stopping its
# server so worker pods stop cleanly and exit 0 instead of hanging or failing
# the Indexed Job when the leader shuts down. A worker whose server dies before
# the leader signals done exits non-zero so the Job fails fast.
#
# With --prove first, only lm_eval's install and the staged tasks' build run: no server, no inputs.
#
# Inputs (staged next to this recipe with --input):
#   vllm_server_cmd.txt  the server command, run with `bash -c`
#   eval_cmd.txt         the lm_eval command, run with `eval`
#
# Arguments (KEY=VALUE, after `--`). An unknown key is an error.
#   SERVED_MODEL_NAME      required; the --served-model-name of the server
#   EVAL_TASKS             default mmlu_pro
#   EVAL_LIMIT             default 100; "full" runs the whole task (no --limit)
#   SERVER_PORT            default 8000; must match --port in the server command
#   SERVER_WAIT_TIMEOUT_S  default 3600; seconds to wait for /health
#   LM_EVAL_VERSION        default 0.5.0.dev1; installed if lm_eval is absent (fails fast when offline)
#   ACCURACY_OFFLINE_DIR   default none; a folder accuracy_offline.py built, on a volume the job
#                          mounts: lm_eval installs from its wheels (no index) and runs offline on
#                          a copy of its HF_HOME, where every task (eval_cmd.txt runs
#                          --tasks ${EVAL_TASKS}) is built before the server starts
#   EVAL_COORD_PORT        default 8791; leader done-beacon port on multi-host
#
# Optional environment variables (for tuning and unit tests):
#   EVAL_MIN_PARSED          default 0.5; share of questions that must parse
#   EVAL_COORD_GRACE_S       default 60; seconds leader keeps done-beacon open
#   EVAL_COORD_POLL_S        default 2; worker beacon poll interval (seconds)
#   EVAL_COORD_EXIT_RETRIES  default 10; 1 s worker retries after server exit
#   SERVER_HEALTH_POLL_S     default 10; leader /health poll interval (seconds)
#
# Outputs (in the recipe's working directory on host 0, fetch with --output):
#   eval_out.tar.gz      the lm_eval --output_path tree (results_*.json, samples_*.jsonl)
#   server.log           the full vLLM server log

set -uo pipefail

WORKDIR="$(pwd)"
EVAL_OUTPUT_DIR="${WORKDIR}/eval_out"
SERVER_LOG="${WORKDIR}/server.log"
mkdir -p "${EVAL_OUTPUT_DIR}"
: > "${SERVER_LOG}"

SERVED_MODEL_NAME=""
EVAL_TASKS="mmlu_pro"
EVAL_LIMIT="100"
SERVER_PORT="8000"
SERVER_WAIT_TIMEOUT_S="3600"
LM_EVAL_VERSION="0.5.0.dev1"
ACCURACY_OFFLINE_DIR=""
EVAL_COORD_PORT="${EVAL_COORD_PORT:-8791}"

NUM_HOSTS="${TPU_NUM_HOSTS:-1}"
WORKER_ID="${TPU_WORKER_ID:-${JOB_COMPLETION_INDEX:-0}}"
HEAD_HOST="${TPU_HEAD_HOST:-}"
EVAL_COORD_GRACE_S="${EVAL_COORD_GRACE_S:-60}"
EVAL_COORD_POLL_S="${EVAL_COORD_POLL_S:-2}"
EVAL_COORD_EXIT_RETRIES="${EVAL_COORD_EXIT_RETRIES:-10}"
SERVER_HEALTH_POLL_S="${SERVER_HEALTH_POLL_S:-10}"

SERVER_PID=""
COORD_PID=""
COORD_READY_FILE="${WORKDIR}/.eval_coord_ready"
LEADER_ACTIVE=0
FINISHING=0
SIGNALLED=0

is_worker() {
  (( NUM_HOSTS > 1 )) && [[ "${WORKER_ID}" != "0" ]]
}

is_truthy() {
  case "${1:-}" in
    1|true|TRUE|True|yes|YES|Yes|on|ON|On) return 0 ;;
    *) return 1 ;;
  esac
}

is_offline() {
  is_truthy "${HF_HUB_OFFLINE:-}" || is_truthy "${HF_DATASETS_OFFLINE:-}" || is_truthy "${TRANSFORMERS_OFFLINE:-}"
}

# A local copy of the staged HF_HOME, in STAGED_HF_HOME: `datasets` and the hub client write
# beside what they read (locks, each filter or map's result, refs), which a read-only mount
# refuses. Model snapshots are only read, so they are linked.
STAGED_HF_HOME=""
STAGED_TMP_DIR=""
LM_EVAL_TMP_DIR=""
copy_staged_hf_home() {
  local from="$1/hf_home" tmp to need free entry
  [[ -d "${from}" ]] || fail "ACCURACY_OFFLINE_DIR has no hf_home; build it with accuracy_offline.py build"
  from="$(cd "${from}" && pwd -P)" || fail "cannot resolve ${from}"
  tmp="$(mktemp -d)" || fail "mktemp -d failed for staged hf_home; check TMPDIR"
  STAGED_TMP_DIR="${tmp}"
  to="${tmp}/hf_home"
  STAGED_HF_HOME="${to}"
  mkdir -p "${to}/hub"
  need="$(du -sk --exclude='models--*' "${from}" | cut -f1)"
  free="$(df -Pk "${to}" | awk 'NR==2 {print $4}')"
  (( need < free )) \
    || fail "the staged datasets take ${need} KiB and ${to} has ${free} KiB free; point TMPDIR at a larger volume"
  for entry in "${from}"/* "${from}"/hub/*; do
    case "${entry}" in
      "${from}/hub") ;;
      "${from}"/hub/models--*) ln -s "${entry}" "${to}/hub/" ;;
      "${from}"/hub/*) [[ ! -e "${entry}" ]] || cp -RP "${entry}" "${to}/hub/" ;;
      *) [[ ! -e "${entry}" ]] || cp -RP "${entry}" "${to}/" ;;
    esac || fail "copying ${entry} failed"
  done
  # A read-only source's folders come over read-only.
  chmod -R u+w "${to}" || fail "the copy ${to} is not writable"
  echo "staged datasets: ${need} KiB copied to ${to}"
}

pack_outputs() {
  tar -czf "${WORKDIR}/eval_out.tar.gz" -C "${WORKDIR}" eval_out 2>/dev/null \
    || tar -czf "${WORKDIR}/eval_out.tar.gz" --files-from /dev/null
}

stop_server() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill -TERM -- "-${SERVER_PID}" 2>/dev/null || kill -TERM "${SERVER_PID}" 2>/dev/null
    for _ in $(seq 1 30); do
      kill -0 "${SERVER_PID}" 2>/dev/null || break
      sleep 1
    done
    kill -KILL -- "-${SERVER_PID}" 2>/dev/null || true
  fi
}

stop_coord_beacon() {
  if [[ -n "${COORD_PID}" ]] && kill -0 "${COORD_PID}" 2>/dev/null; then
    kill -TERM "${COORD_PID}" 2>/dev/null || true
    for _ in $(seq 1 10); do
      kill -0 "${COORD_PID}" 2>/dev/null || break
      sleep 0.1
    done
    kill -KILL "${COORD_PID}" 2>/dev/null || true
  fi
  if [[ -n "${COORD_PID}" ]]; then
    wait "${COORD_PID}" 2>/dev/null || true
    COORD_PID=""
  fi
  rm -f "${COORD_READY_FILE}"
}

start_coord_beacon() {
  local expected=$((NUM_HOSTS - 1))
  rm -f "${COORD_READY_FILE}"
  # Detach stdout/stderr from the caller's log FIFO so the background beacon
  # can never keep a staging tee/FIFO open across pod teardown.
  python3 - "${EVAL_COORD_PORT}" "${expected}" "${EVAL_COORD_GRACE_S}" "${COORD_READY_FILE}" >/dev/null 2>&1 <<'PY' &
import select
import socket
import sys
import time

port = int(sys.argv[1])
expected = int(sys.argv[2])
grace = float(sys.argv[3])
ready_file = sys.argv[4]

srv = None
try:
    srv = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
    srv.bind(("::", port))
except OSError:
    if srv is not None:
        srv.close()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))

srv.listen(max(expected, 4))
srv.setblocking(False)
with open(ready_file, "w", encoding="utf-8") as fh:
    fh.write("ready\n")

acked = set()
deadline = time.monotonic() + grace
while len(acked) < expected and time.monotonic() < deadline:
    remaining = max(0.05, deadline - time.monotonic())
    ready, _, _ = select.select([srv], [], [], min(0.5, remaining))
    if not ready:
        continue
    try:
        conn, addr = srv.accept()
    except OSError:
        continue
    with conn:
        conn.settimeout(2.0)
        try:
            msg = conn.recv(64).decode("utf-8", "replace").strip()
        except OSError:
            msg = ""
        try:
            conn.sendall(b"DONE\n")
        except OSError:
            pass
        parts = msg.split()
        key = parts[1] if len(parts) >= 2 and parts[0] == "ACK" else f"anon-{addr[0]}-{len(acked)}"
        acked.add(key)

srv.close()
PY
  COORD_PID=$!
  # Wait briefly for the listening socket before stop_server tears down vLLM.
  for _ in $(seq 1 20); do
    [[ -f "${COORD_READY_FILE}" ]] && break
    kill -0 "${COORD_PID}" 2>/dev/null || break
    sleep 0.1
  done
}

worker_coord_done() {
  python3 - "${HEAD_HOST}" "${EVAL_COORD_PORT}" "${WORKER_ID}" <<'PY'
import socket
import sys

host = sys.argv[1].strip().strip("[]")
port = int(sys.argv[2])
worker_id = sys.argv[3]
try:
    with socket.create_connection((host, port), timeout=2.0) as sock:
        sock.settimeout(2.0)
        sock.sendall(f"ACK {worker_id}\n".encode("utf-8"))
        reply = sock.recv(32)
    sys.exit(0 if reply.startswith(b"DONE") else 1)
except OSError:
    sys.exit(1)
PY
}

finish() {
  local rc="$1"
  local signalled="${2:-0}"
  if (( signalled )); then
    SIGNALLED=1
  fi
  if (( FINISHING )); then
    if (( signalled )); then
      stop_coord_beacon
    fi
    return
  fi
  FINISHING=1
  if is_worker; then
    stop_server
    echo "eval worker exited rc=${rc}"
    exit "${rc}"
  fi
  pack_outputs
  if (( NUM_HOSTS > 1 && LEADER_ACTIVE && ! SIGNALLED )); then
    start_coord_beacon
  fi
  stop_server
  if [[ -n "${COORD_PID}" ]]; then
    wait "${COORD_PID}" 2>/dev/null || true
    stop_coord_beacon
  fi
  echo "eval exited rc=${rc}"
  exit "${rc}"
}

fail() {
  echo "ERROR: $*" >&2
  finish 1
}

trap '[[ -z "${STAGED_TMP_DIR:-}" ]] || rm -rf "${STAGED_TMP_DIR}"; [[ -z "${LM_EVAL_TMP_DIR:-}" ]] || rm -rf "${LM_EVAL_TMP_DIR}"' EXIT
trap 'finish 143 1' TERM
trap 'finish 130 1' INT

# A chat template that thinks unless told not to runs answers into the token
# limit, where they score as wrong: the eval command has to say which it wants.
# $1 is the server's address. Without it the template is read from the
# checkpoint that the server command names, before a model load is spent.
# Returns 1 when there was no template to look at.
check_thinking() {
  local switch sets
  switch="$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 - "${1:-}" "${SERVED_MODEL_NAME}" "${VLLM_SERVER_CMD}" 2>/dev/null <<'PY'
import json
import os
import re
import sys
import urllib.request

url, model, server = sys.argv[1:]
chat = [{"role": "user", "content": "Hello"}]


def of_server(**switches):
    body = {"model": model, "messages": chat, "add_generation_prompt": True, "chat_template_kwargs": switches}
    req = urllib.request.Request(url + "/tokenize", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)["tokens"]


def of_checkpoint():
    if re.search(r"chat[-_]template|--tokenizer[ =]", server):
        sys.exit("a flag of the server changes the template")
    words = re.split(r"[\s'\"=;&|]+", server)
    path = ([w for w in words if os.path.isfile(w + "/tokenizer_config.json")] + [w for w in words if w == model])[0]
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    return lambda **switches: tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=False, **switches)


prompt = of_server if url else of_checkpoint()
as_is, found = prompt(), "none"
for key in ("enable_thinking", "thinking"):
    try:
        if prompt(**{key: False}) != as_is:
            found = key
            break
    except Exception:  # this one is refused; the next may not be
        continue
print(found)
PY
)" || return 1
  switch="${switch##*$'\n'}"  # a library may print above it
  if [[ "${switch}" == none ]]; then
    echo "eval-thinking: the chat template has no switch that is on by default"
    return
  fi
  # Inside chat_template_kwargs, which alone reaches the template; plain or
  # escaped JSON.
  sets="chat_template_kwargs[^}]*[^A-Za-z0-9_]${switch}[\\\"']*[[:space:]]*[:=]"
  [[ "${EVAL_CMD}" =~ ${sets} ]] || fail "the chat template thinks unless told not to, and the eval command does not say:" \
    "answers cut off in their thoughts score as wrong. Add to the eval command, beside any --gen_kwargs it has (lm_eval 0.4.10 and later merges them):" \
    "--gen_kwargs '{\"chat_template_kwargs\": {\"${switch}\": false}}'  (true keeps the thinking on)"
  echo "eval-thinking: the eval command sets ${switch}"
}

# accuracy_offline.py check runs the proof of the staged tasks alone.
PROVE_ONLY=0
if [[ "${1:-}" == --prove ]]; then
  PROVE_ONLY=1 NUM_HOSTS=1
  shift
fi
for kv in "$@"; do
  key="${kv%%=*}"
  value="${kv#*=}"
  if [[ "${kv}" != *=* ]]; then
    fail "argument '${kv}' is not KEY=VALUE"
  fi
  case "${key}" in
    SERVED_MODEL_NAME|EVAL_TASKS|EVAL_LIMIT|SERVER_PORT|SERVER_WAIT_TIMEOUT_S|LM_EVAL_VERSION|EVAL_COORD_PORT|ACCURACY_OFFLINE_DIR)
      printf -v "${key}" '%s' "${value}" ;;
    *)
      fail "unknown key '${key}'; accepted: SERVED_MODEL_NAME EVAL_TASKS EVAL_LIMIT SERVER_PORT SERVER_WAIT_TIMEOUT_S LM_EVAL_VERSION EVAL_COORD_PORT ACCURACY_OFFLINE_DIR" ;;
  esac
done

if (( PROVE_ONLY )); then
  [[ -n "${ACCURACY_OFFLINE_DIR}" ]] || fail "--prove needs ACCURACY_OFFLINE_DIR"
  VLLM_SERVER_CMD=""
  EVAL_CMD=""
else
  [[ -n "${SERVED_MODEL_NAME}" ]] || fail "SERVED_MODEL_NAME is required"
  [[ -s "${WORKDIR}/vllm_server_cmd.txt" ]] || fail "vllm_server_cmd.txt is missing or empty; pass it with --input"
  [[ -s "${WORKDIR}/eval_cmd.txt" ]] || fail "eval_cmd.txt is missing or empty; pass it with --input"
  if (( NUM_HOSTS > 1 )) && [[ -z "${HEAD_HOST}" ]]; then
    fail "TPU_NUM_HOSTS=${NUM_HOSTS} requires TPU_HEAD_HOST"
  fi

  VLLM_SERVER_CMD="$(cat "${WORKDIR}/vllm_server_cmd.txt")"
  EVAL_CMD="$(cat "${WORKDIR}/eval_cmd.txt")"

  # The eval command takes its endpoint inside --model_args; reject it before the
  # server spends a model load if it cannot reach the server at all.
  if [[ "${EVAL_CMD}" != *base_url* ]]; then
    fail "eval_cmd.txt does not mention base_url"
  fi
  if [[ -n "${ACCURACY_OFFLINE_DIR}" && "${EVAL_CMD}" != *EVAL_TASKS* ]]; then
    fail "eval_cmd.txt does not run EVAL_TASKS=${EVAL_TASKS}, the tasks checked in the staged folder; write --tasks \${EVAL_TASKS}"
  fi
fi

# vLLM's 600 s engine-ready / 60 s iteration / 300 s execute-model defaults
# kill large-model TPU compiles before /health answers (same defaults as
# serve_vllm.sh; any value the caller exported or puts in vllm_server_cmd.txt
# still wins). The HTTP keep-alive matches serve_vllm.sh too: above the eval
# client's 60 s pooled keep-alive (uvicorn defaults to 5 s), so a burst does
# not reuse a socket the server already closed.
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
export VLLM_ENGINE_ITERATION_TIMEOUT_S="${VLLM_ENGINE_ITERATION_TIMEOUT_S:-1800}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-1800}"
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE="${VLLM_HTTP_TIMEOUT_KEEP_ALIVE:-120}"

if is_worker; then
  echo "eval_recipe: worker host ${WORKER_ID}/${NUM_HOSTS} (leader ${HEAD_HOST}, coord port ${EVAL_COORD_PORT})"
  setsid bash -c "${VLLM_SERVER_CMD}" >>"${SERVER_LOG}" 2>&1 &
  SERVER_PID=$!
  while kill -0 "${SERVER_PID}" 2>/dev/null; do
    if worker_coord_done; then
      echo "eval_recipe: worker ${WORKER_ID} received leader done; stopping server"
      finish 0
    fi
    sleep "${EVAL_COORD_POLL_S}"
  done
  wait "${SERVER_PID}"
  wrc=$?
  # The leader may have stopped its server right as it opened the done beacon,
  # causing a headless/Ray worker to exit non-zero on peer disconnect. Check
  # the beacon briefly before treating the exit as an early crash.
  for _ in $(seq 1 "${EVAL_COORD_EXIT_RETRIES}"); do
    if worker_coord_done; then
      echo "eval_recipe: worker ${WORKER_ID} server exited (rc=${wrc}) after leader done; exiting 0"
      finish 0
    fi
    sleep 1
  done
  echo "eval_recipe: worker ${WORKER_ID} server exited early (rc=${wrc}); last 200 lines of server.log:"
  tail -n 200 "${SERVER_LOG}"
  if (( wrc == 0 )); then
    wrc=1
  fi
  echo "eval worker exited rc=${wrc}"
  exit "${wrc}"
fi

LEADER_ACTIVE=1

if [[ "${EVAL_LIMIT}" == "full" || -z "${EVAL_LIMIT}" ]]; then
  EVAL_LIMIT_ARG=""
else
  EVAL_LIMIT_ARG="--limit ${EVAL_LIMIT}"
fi
EVAL_BASE_URL="http://localhost:${SERVER_PORT}/v1/chat/completions"
export SERVED_MODEL_NAME EVAL_TASKS EVAL_LIMIT EVAL_LIMIT_ARG EVAL_BASE_URL EVAL_OUTPUT_DIR SERVER_PORT

if (( NUM_HOSTS > 1 )); then
  echo "eval_recipe: leader host 0/${NUM_HOSTS} (head ${HEAD_HOST}, coord port ${EVAL_COORD_PORT})"
fi
echo "effective SERVED_MODEL_NAME: ${SERVED_MODEL_NAME}"
echo "effective EVAL_TASKS: ${EVAL_TASKS}"
echo "effective EVAL_LIMIT: ${EVAL_LIMIT}"
echo "effective SERVER_PORT: ${SERVER_PORT}"
echo "effective VLLM_SERVER_CMD: ${VLLM_SERVER_CMD}"
echo "effective EVAL_CMD: ${EVAL_CMD}"
THINKING_CHECKED=0
if (( ! PROVE_ONLY )) && check_thinking; then THINKING_CHECKED=1; fi

# A staged folder, checked before the server spends a model load.
if [[ -n "${ACCURACY_OFFLINE_DIR}" ]]; then
  [[ -s "${ACCURACY_OFFLINE_DIR}/manifest.json" ]] \
    || fail "ACCURACY_OFFLINE_DIR=${ACCURACY_OFFLINE_DIR} has no manifest.json; build it with accuracy_offline.py build"
  staged_version="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("lm_eval_version",""))' \
    "${ACCURACY_OFFLINE_DIR}/manifest.json" 2>/dev/null)"
  # Matters only when the image lacks lm_eval and the folder installs it.
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c "import lm_eval" 2>/dev/null \
    || [[ "${staged_version}" == "${LM_EVAL_VERSION}" ]] \
    || fail "ACCURACY_OFFLINE_DIR holds lm_eval '${staged_version}', not LM_EVAL_VERSION=${LM_EVAL_VERSION}"
  echo "effective ACCURACY_OFFLINE_DIR: ${ACCURACY_OFFLINE_DIR}"
fi

# Harness version. Install the pinned fallback only when the image lacks it.
if ! TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c "import lm_eval" 2>/dev/null; then
  if [[ -n "${ACCURACY_OFFLINE_DIR}" ]]; then
    lm_eval_from=(--no-index --find-links "${ACCURACY_OFFLINE_DIR}/wheels")
  elif is_offline; then
    fail "lm_eval is not installed in this image and offline mode is active (HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}, HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-0}, TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-0}); cannot install lm-eval[api]==${LM_EVAL_VERSION}. Use an image with lm-eval[api]==${LM_EVAL_VERSION} pre-installed, or a staged folder (ACCURACY_OFFLINE_DIR, built by accuracy_offline.py)."
  else
    lm_eval_from=()
  fi
  # Its own environment, over the image's: its pins (fsspec, numpy, ...) would replace packages
  # the server imports, and a container's image files may not be removable.
  LM_EVAL_TMP_DIR="$(mktemp -d)" || fail "mktemp -d failed for lm_eval; check TMPDIR"
  LM_EVAL_ENV="${LM_EVAL_TMP_DIR}/lm_eval"
  echo "lm_eval not present; installing lm-eval[api]==${LM_EVAL_VERSION} into ${LM_EVAL_ENV} ${lm_eval_from[*]}"
  # Some images have uv and no pip.
  if command -v uv >/dev/null 2>&1; then
    uv venv --no-config --offline --system-site-packages --python "$(command -v python3)" "${LM_EVAL_ENV}" \
      || fail "lm_eval environment failed"
    lm_eval_install=(uv pip install --python "${LM_EVAL_ENV}/bin/python3" --no-config)
    [[ -z "${ACCURACY_OFFLINE_DIR}" ]] || lm_eval_install+=(--offline)
  else
    python3 -m venv --system-site-packages --without-pip "${LM_EVAL_ENV}" \
      || fail "lm_eval environment failed"
    lm_eval_install=("${LM_EVAL_ENV}/bin/python3" -m pip install)
  fi
  # Where the image's python3 is itself in a venv, --system-site-packages
  # leads to the Python under it: add the image's own packages (and pip).
  python3 -c 'import site; print(*site.getsitepackages(), sep="\n")' \
    >"$(echo "${LM_EVAL_ENV}"/lib/python3*/site-packages)/image.pth" || fail "lm_eval environment failed"
  "${lm_eval_install[@]}" ${lm_eval_from[@]+"${lm_eval_from[@]}"} "lm-eval[api]==${LM_EVAL_VERSION}" \
    || fail "lm_eval install failed${ACCURACY_OFFLINE_DIR:+ from ${ACCURACY_OFFLINE_DIR}/wheels}"
fi
echo "lm_eval version: $(TORCH_DEVICE_BACKEND_AUTOLOAD=0 "${LM_EVAL_ENV:+${LM_EVAL_ENV}/bin/}python3" -c 'import importlib.metadata as m; print(m.version("lm_eval"))' 2>/dev/null || echo unknown)"
# Every task, end to end on CPU, before the server spends a model load on a
# folder it cannot read or a task it cannot build.
if [[ -n "${ACCURACY_OFFLINE_DIR}" ]]; then
  copy_staged_hf_home "${ACCURACY_OFFLINE_DIR}"
  staged_env=(HF_HOME="${STAGED_HF_HOME}" HF_HUB_CACHE="${STAGED_HF_HOME}/hub"
    HF_DATASETS_CACHE="${STAGED_HF_HOME}/datasets" HF_MODULES_CACHE="${STAGED_HF_HOME}/modules"
    HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1)
  timeout "${EVAL_PROOF_TIMEOUT_S:-300}" env "${staged_env[@]}" TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    "${LM_EVAL_ENV:+${LM_EVAL_ENV}/bin/}python3" - "${EVAL_TASKS}" >"${WORKDIR}/eval_proof.log" 2>&1 <<'PY'
import sys
import time

from lm_eval.tasks import TaskManager, get_task_dict


def leaves(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from leaves(v)
    else:
        yield x


start, tasks, docs = time.monotonic(), 0, 0
for task in leaves(get_task_dict(sys.argv[1].split(","), TaskManager())):
    name = getattr(task, "task_name", None) or getattr(
        getattr(task, "config", None), "task", task)
    try:
        # Some versions load a task's dataset only when asked.
        if getattr(task, "dataset", None) is None and hasattr(task, "download"):
            task.download()
        n = len(task.eval_docs)
        if not n:
            raise ValueError("it has no documents")
        # The documents' filters, the few-shot examples and one prompt.
        task.build_all_requests(limit=1, rank=0, world_size=1)
        if not task.instances:
            raise ValueError("it built no prompt")
    except Exception as exc:
        raise SystemExit(f"task {name}: {type(exc).__name__}: {exc}") from exc
    tasks, docs = tasks + 1, docs + n
if not tasks:
    raise SystemExit(f"{sys.argv[1]} names no task")
print(f"eval-proof: {tasks} tasks, {docs} documents, a prompt of each, "
      f"in {time.monotonic() - start:.0f}s")
PY
  proof_rc=$?
  if (( proof_rc )); then
    tail -n 40 "${WORKDIR}/eval_proof.log" >&2
    fail "the staged tasks cannot run (exit ${proof_rc}; 124 is the time limit), so the server was not started: $(grep -v '^[[:space:]]*$' "${WORKDIR}/eval_proof.log" | tail -n 1)"
  fi
  tail -n 1 "${WORKDIR}/eval_proof.log"
  (( ! PROVE_ONLY )) || exit 0
fi
echo "vllm version: $(python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo unknown)"
echo "vllm-torchtpu commit: ${VLLM_TORCHTPU_COMMIT:-unknown}"

# Server, in its own process group so that stop_server reaches its workers.
setsid bash -c "${VLLM_SERVER_CMD}" >>"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!
start=$(date +%s)
while true; do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "vllm-server exited before /health answered; last 200 lines of server.log:"
    tail -n 200 "${SERVER_LOG}"
    finish 1
  fi
  if curl -sf "http://localhost:${SERVER_PORT}/health" >/dev/null 2>&1; then
    break
  fi
  if (( $(date +%s) - start > SERVER_WAIT_TIMEOUT_S )); then
    echo "vllm-server not up after ${SERVER_WAIT_TIMEOUT_S}s; last 200 lines of server.log:"
    tail -n 200 "${SERVER_LOG}"
    finish 1
  fi
  sleep "${SERVER_HEALTH_POLL_S}"
done
echo "vllm-server is up after $(( $(date +%s) - start ))s"
echo "Eval endpoint: ${EVAL_BASE_URL}"
(( THINKING_CHECKED )) || check_thinking "http://localhost:${SERVER_PORT}" \
  || echo "eval-thinking: not checked: the server shows no chat prompt at /tokenize"

# One real answer before running the full eval.
python3 - "${EVAL_BASE_URL}" "${SERVED_MODEL_NAME}" <<'PY'
import json
import sys
import urllib.request

url, model = sys.argv[1], sys.argv[2]
body = json.dumps({
    "model": model,
    "messages": [{"role": "user", "content": "What is 17 * 23? Answer with the number only."}],
    "max_tokens": 512,
    "temperature": 0,
}).encode()
req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=600) as resp:
        out = json.load(resp)
except Exception as exc:  # report and continue; the eval decides
    print(f"smoke: request failed: {exc}")
    sys.exit(0)
choice = (out.get("choices") or [{}])[0]
msg = choice.get("message") or {}
usage = out.get("usage") or {}
print(f"smoke: finish_reason={choice.get('finish_reason')} completion_tokens={usage.get('completion_tokens')}")
content = msg.get("content")
if content is None:
    print("smoke: content=<null>")
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    print(f"smoke: content was null; reasoning={reasoning[:200]!r}")
else:
    print(f"smoke: content={content.strip()[:200]}")
PY

# Keep lm_eval on CPU so `import torch` does not lazily autoload torch_tpu and
# let `--seed 42` / `torch.manual_seed` grab a TPU device the vLLM server
# already holds. Forced (not defaulted) after server start so a pod/image
# `TORCH_DEVICE_BACKEND_AUTOLOAD=1` for vLLM cannot leak into lm_eval; callers
# that genuinely need an override can prefix it inside `eval_cmd.txt`.
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
echo "effective TORCH_DEVICE_BACKEND_AUTOLOAD: ${TORCH_DEVICE_BACKEND_AUTOLOAD}"
if is_offline; then
  export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
fi
if [[ -n "${ACCURACY_OFFLINE_DIR}" ]]; then
  # The pod's own models beside the staged data, for a tokenizer the eval
  # command names by its hub id.
  for entry in "${HF_HUB_CACHE:-${HF_HOME:-${HOME:-}/.cache/huggingface}/hub}"/models--*; do
    [[ ! -d "${entry}" || -e "${STAGED_HF_HOME}/hub/${entry##*/}" ]] || ln -s "${entry}" "${STAGED_HF_HOME}/hub/"
  done
  # Set after the server started, so only lm_eval reads the staged cache.
  export "${staged_env[@]}"
fi

# The eval command runs verbatim. Nothing is appended to it.
if [[ -n "${LM_EVAL_ENV:-}" ]]; then
  export PATH="${LM_EVAL_ENV}/bin:${PATH}"
fi
eval "${EVAL_CMD}"
rc=$?

# Summary lines, from the results and samples files lm_eval wrote.
python3 - "${EVAL_OUTPUT_DIR}" "${EVAL_MIN_PARSED:-0.5}" <<'PY'
import glob
import json
import os
import sys

root, least = sys.argv[1], float(sys.argv[2])
results = sorted(glob.glob(os.path.join(root, "**", "results_*.json"), recursive=True),
                 key=os.path.getmtime)
samples = glob.glob(os.path.join(root, "**", "samples_*.jsonl"), recursive=True)


def answered(got):
    """lm_eval nests an answer in one list or two, by its version."""
    if isinstance(got, list):
        return any(answered(g) for g in got)
    return got is not None and str(got).strip() not in ("", "[invalid]")


# A question counts once, parsed if any filter parsed it (gsm8k has two).
parsed, unread = {}, {}
if samples:
    nulls = 0
    for path in samples:
        with open(path) as f:
            for n, line in enumerate(f):
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                resps = rec.get("resps") or []
                if "filtered_resps" in rec:
                    key = (path, rec.get("doc_id", f"line {n}"))
                    ok = answered(rec["filtered_resps"])
                    parsed[key] = parsed.get(key, False) or ok
                    if not ok:
                        unread.setdefault(key, " ".join(str(resps).split())[:120])
                flat = [r for group in resps for r in (group if isinstance(group, list) else [group])]
                if not flat or any(r is None or (isinstance(r, str) and not r.strip()) for r in flat):
                    nulls += 1
    print(f"eval-summary: null-content answers={nulls}")
else:
    print("eval-summary: null-content answers=unknown (no samples_*.jsonl; run with --log_samples)")
ok, asked = sum(parsed.values()), len(parsed)
print(f"eval-summary: parsed answers={ok}/{asked}")
invalid = ok < least * asked
if invalid:
    one = next(unread[k] for k, v in parsed.items() if not v)
    print(f"eval-invalid: only {ok} of {asked} questions have a parsed answer"
          f" (needs {least:.0%}); one that did not: {one}. No score of this run is a result.")

if not results:
    print("eval-summary: no results_*.json written")
    sys.exit(3 if invalid else 0)

with open(results[-1]) as f:
    data = json.load(f)
n_samples = data.get("n-samples") or {}
versions = data.get("versions") or {}
groups = data.get("groups") or {}
res = data.get("results") or {}


def line(task, metrics):
    parts = []
    for key, value in metrics.items():
        if key == "alias" or "_stderr" in key:
            continue
        stderr = metrics.get(key.replace(",", "_stderr,", 1))
        if isinstance(stderr, (int, float)):
            parts.append(f"{key}={value} +- {stderr}")
        else:
            parts.append(f"{key}={value}")
    ns = n_samples.get(task) or {}
    sample_len = metrics.get("sample_len") or ns.get("effective")
    if sample_len is None and task in groups:
        sample_len = sum((n_samples.get(t) or {}).get("effective", 0)
                         for t in res if t != task and t.startswith(task))
    print(f"eval-summary: {task} {' '.join(parts)} sample_len={sample_len} version={versions.get(task)}")


heads = [t for t in groups] or list(res)[:1]
for task in heads:
    line(task, groups.get(task) or res.get(task) or {})
for task, metrics in res.items():
    if task not in heads:
        line(task, metrics)
sys.exit(3 if invalid else 0)
PY
judged=$?
(( rc || judged != 3 )) || rc=3

finish "${rc}"
