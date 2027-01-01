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
"""TorchTPU VLLM Pre-flight Guardrail Check."""

import argparse
import contextlib
import glob
import importlib.util
import json
import math
import os
import re
import subprocess
import sys

# Weights may take this fraction of one device's HBM; the rest is left for
# the KV cache and runtime overhead.
WEIGHT_HBM_FRACTION = 0.8

# Bytes per parameter for the dtypes safetensors metadata names.
_DTYPE_BYTES = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}


def weights_bytes(info, index_total=None):
    """Size of a hub model's weights in bytes, or None when unknown.

    `info.safetensors.total` is a parameter count, not bytes, so parameters
    per dtype are multiplied out first. Failing that, the checkpoint index's
    `total_size` is used. Summing the `.safetensors` files is the last resort:
    some repos ship the weights twice (Mistral-7B-Instruct-v0.3 has a
    consolidated file beside the split ones), which that sum double-counts.
    """
    params = getattr(getattr(info, "safetensors", None), "parameters", None)
    if params and all(dtype in _DTYPE_BYTES for dtype in params):
        return sum(n * _DTYPE_BYTES[dtype] for dtype, n in params.items())
    if index_total:
        return index_total
    files = sum(s.size or 0 for s in info.siblings or []
                if s.rfilename.endswith(".safetensors"))
    return files or None


def index_total_size(path):
    """`metadata.total_size` from a safetensors index file, or None."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f).get("metadata", {}).get("total_size") or None
    except (OSError, ValueError):
        return None


def local_weights_bytes(model_dir):
    """Size of a local checkpoint directory's weights, or None when unknown.

    The index's `total_size` is preferred for the same reason as on the hub:
    a directory holding both a consolidated and a split copy would otherwise
    count twice.
    """
    for index in sorted(
            glob.glob(os.path.join(model_dir, "*.safetensors.index.json"))):
        total = index_total_size(index)
        if total:
            return total
    files = sum(
        os.path.getsize(f)
        for f in glob.glob(os.path.join(model_dir, "*.safetensors")))
    return files or None


GCS_SCHEME = "gs://"


def load_fetch_weights():
    """fetch_weights.py, which reads a gs:// checkpoint folder.

    In a job it is shipped beside this script (`--input
    <fetch_weights.py>:fetch_weights.py`); in the package it is in the
    tpu-model-onboarding scripts.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    for folder in (here,
                   os.path.join(os.path.dirname(here),
                                "tpu-model-onboarding")):
        if (os.path.isfile(os.path.join(folder, "fetch_weights.py"))
                and folder not in sys.path):
            sys.path.insert(0, folder)
    try:
        import fetch_weights  # pylint: disable=g-import-not-at-top
    except ImportError as e:
        raise ImportError(
            "a gs:// model needs fetch_weights.py beside this script: pass "
            "--input <fetch_weights.py>:fetch_weights.py to compute run"
        ) from e
    return fetch_weights


def gcs_model(url):
    """(local copy of the small files, weight bytes or None) for a gs://
    checkpoint folder.

    vLLM reads the config and tokenizer from the copy, so the dry run needs
    no weights and never sees the URL. The size is the index's `total_size`
    when the folder has one, otherwise the weights `fetch_weights` would copy,
    from the folder's listing.
    """
    fetch_weights = load_fetch_weights()
    local = fetch_weights.fetch_gcs(url, small_only=True)
    size = local_weights_bytes(local) or fetch_weights.gcs_weight_bytes(
        url, local)
    return local, size


def head_problem(tp,
                 num_heads,
                 num_kv_heads,
                 use_mla=False,
                 linear_heads=None):
    """Why vLLM cannot shard this model's attention `tp` ways, or None.

    Query heads must split evenly; vLLM checks this when it builds the
    config. KV heads either split evenly or, when there are fewer of them
    than shards, are replicated, which needs `tp` to be a multiple of the KV
    head count. vLLM enforces that only when it builds the attention layers
    (`QKVParallelLinear`), after the weights download, so it is mirrored
    here. MLA models decode as MQA with one KV head, which always replicates.
    `linear_heads` is a hybrid model's Gated-DeltaNet (key, value) head
    counts; vLLM splits both evenly across shards, again only when it builds
    the layers, so both must divide `tp`.
    """
    if num_heads % tp:
        return f"TP {tp} does not divide {num_heads} attention heads"
    for count, kind in zip(linear_heads or (), ("key", "value")):
        if count % tp:
            return (f"TP {tp} does not divide {count} linear-attention "
                    f"{kind} heads")
    if use_mla or num_kv_heads % tp == 0 or tp % num_kv_heads == 0:
        return None
    return (f"{num_kv_heads} KV heads can neither be split {tp} ways nor "
            f"replicated evenly across {tp} shards")


def fits(tp, weights_gib, hbm_gib_per_device):
    """Whether one shard of the weights leaves room for the KV cache.

    An unknown size passes here so that no TP is ruled out, and the plan
    says the fit went unchecked.
    """
    if weights_gib is None:
        return True
    return weights_gib / tp <= WEIGHT_HBM_FRACTION * hbm_gib_per_device


def replica_cost(replicas):
    """What `replicas` engines cost that the weight-fit check leaves out."""
    return (f"each of the {replicas} replicas compiles its own graphs at "
            "startup and holds its own KV cache and per-sequence state, which "
            "the weight-fit check does not count")


# Traffic-aware layout: with long prompts at high concurrency, one TP halving
# with twice the replicas serves more tokens/s; with short prompts or few
# users, or when time to first token matters, the largest TP does. Two
# halvings lose up to a third at short prompts, so the rule halves once. The
# measurements, the concurrency each was taken at and why the cutoffs are 4x
# and 128 are in the knowledge base entry vllm-tp-dp-plan ("TP versus
# replicas, measured"); keep the numbers there only.
PREFILL_HEAVY_RATIO = 4  # input length / output length
HIGH_CONCURRENCY = 128
OBJECTIVES = ("throughput", "latency")


def traffic_points(points):
    """The target points that argue for fewer TP ranks: long prompts, many users."""
    return [(isl, osl, c) for isl, osl, c in points or []
            if isl >= PREFILL_HEAVY_RATIO * osl and c >= HIGH_CONCURRENCY]


def _format_rejection(engine_label, tp, why):
    # Refusals from the host layout ("TP 12 spans hosts ...") say their TP
    # already; no engine ran for them.
    if why.startswith(("vLLM ", "SGLang ", "torch_tpu ", "TP ")):
        return why
    return f"{engine_label} rejected TP {tp}: {why}"


def plan_parallelism(devices,
                     hbm_gib_per_device,
                     num_heads,
                     num_kv_heads,
                     weights_gib,
                     user_tp=None,
                     use_mla=False,
                     rejected=None,
                     linear_heads=None,
                     points=None,
                     objective="throughput",
                     engine="vllm",
                     tp_source="user",
                     enable_expert_parallel=False):
    """Choose TP and DP so that TP x DP uses every device.

    A TP the user states always wins; the plan only records what it costs.
    A golden config's TP (`tp_source="golden"`, preflight-check.md Step 2b)
    wins the same way, and the plan's `source` says `golden`.
    Otherwise the largest TP that divides the device count, suits the head
    counts, and fits the weights is chosen, so one engine serves the model.
    Data-parallel replicas are added only when the head counts, the device
    layouts, or vLLM rule out a TP that spans every device. A smaller TP
    with more replicas is not the default: the weight-fit check leaves out
    the KV cache and per-sequence state (hybrid models' linear-attention
    slots alone can exhaust one device), and every replica compiles its own
    graphs at startup, which on one host can outlast the engine-ready
    timeout. `smallest_fitting_tp` names the smallest TP the weights fit, so
    a report can say when that layout might serve faster.
    `linear_heads` is a hybrid model's Gated-DeltaNet (key, value) head
    counts, or None for a model without linear attention.
    `rejected` maps TPs that cannot run to why, said in full ("vLLM rejected
    TP 1: ...", "torch_tpu has no device layout for TP 1 ..."); they are not
    candidates.
    `points` are the target (isl, osl, concurrency) points. When the
    `objective` is throughput, one of them is a long prompt at high
    concurrency (`traffic_points`), and the largest fitting TP spans every
    device, the plan halves it once (two replicas), if that TP fits too,
    and records the rule in `traffic_rule`.

    Returns the plan dict; its `ok` is False when no deployable TP exists.
    """
    rejected = rejected or {}
    engine_label = "SGLang" if engine == "sglang" else "vLLM"
    plan = {
        "devices": devices,
        "hbm_gib_per_device": hbm_gib_per_device,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "use_mla": use_mla,
        "linear_attention_heads": list(linear_heads) if linear_heads else None,
        "weights_gib": None if weights_gib is None else round(weights_gib, 2),
        "recommended_engine": "custom_fastapi",
    }
    ep_active = bool(enable_expert_parallel and devices > 1)
    head_ok = [
        t for t in range(1, devices + 1) if devices % t == 0 and head_problem(
            t, num_heads, num_kv_heads, use_mla, linear_heads) is None
    ]
    candidates = [t for t in head_ok if t not in rejected]
    fitting = [
        t for t in candidates
        if fits(devices if ep_active else t, weights_gib, hbm_gib_per_device)
    ]
    # With the size unknown every TP "fits", so no smaller TP is known to.
    plan["smallest_fitting_tp"] = (min(fitting) if fitting
                                   and weights_gib is not None else None)

    if user_tp is not None:
        # `user_tp` is the user's TP, or a golden config's (tp_source "golden"):
        # either wins, and the plan only records what it costs.
        plan["source"] = tp_source
        plan["tensor_parallel_size"] = user_tp
        plan["data_parallel_size"] = max(devices // user_tp, 1)
        notes = [
            "TP from the golden config"
            if tp_source == "golden" else "TP stated by the user"
        ]
        problem = head_problem(user_tp, num_heads, num_kv_heads, use_mla,
                               linear_heads)
        if problem:
            plan["ok"] = False
            plan["reason"] = f"{problem}; {engine_label} will refuse it"
            return plan
        if user_tp > devices:
            plan["ok"] = False
            plan["reason"] = (f"TP {user_tp} exceeds the {devices} devices "
                              "available")
            return plan
        if user_tp in rejected:
            plan["ok"] = False
            plan["reason"] = _format_rejection(engine_label, user_tp,
                                               rejected[user_tp])
            return plan
        unused = devices - user_tp * plan["data_parallel_size"]
        if unused:
            notes.append(f"{unused} of {devices} devices unused")
        if plan["data_parallel_size"] > 1:
            notes.append(replica_cost(plan["data_parallel_size"]))
        ep_span = user_tp * plan["data_parallel_size"]
        ep_here = bool(enable_expert_parallel and ep_span > 1)
        if weights_gib is None:
            notes.append("weight size unknown, so the memory fit was not "
                         "checked")
        elif ep_here and plan["data_parallel_size"] > 1:
            if not fits(ep_span, weights_gib, hbm_gib_per_device):
                notes.append(
                    f"weights exceed {WEIGHT_HBM_FRACTION:.0%} of HBM per "
                    f"device even sharded across EP {ep_span}; expect OOM")
            else:
                detail = ("check kv_warnings / sol_analyzer"
                          if points else "check sol_analyzer")
                notes.append(
                    f"expert parallelism shards expert weights across "
                    f"{ep_span} devices ({detail} for full HBM fit)")
        elif not fits(user_tp, weights_gib, hbm_gib_per_device):
            notes.append(f"weights exceed {WEIGHT_HBM_FRACTION:.0%} of HBM "
                         "per device at this TP; expect OOM")
        if ep_here:
            plan["enable_expert_parallel"] = True
        plan["ok"] = True
        plan["recommended_engine"] = engine
        plan["reason"] = "; ".join(notes)
        return plan

    plan["source"] = "recommended"
    skipped = "".join(f"; {_format_rejection(engine_label, t, why)}"
                      for t, why in sorted(rejected.items()))
    if not fitting:
        plan["ok"] = False
        plan["recommended_engine"] = "custom_fastapi"
        plan["tensor_parallel_size"] = None
        plan["data_parallel_size"] = None
        if candidates:
            plan["reason"] = (
                f"weights do not fit on {devices} x {hbm_gib_per_device:g} "
                f"GiB devices at any head-compatible TP {candidates}")
        elif head_ok:
            plan["reason"] = (
                f"every head-compatible TP {head_ok} was rejected")
        else:
            plan["reason"] = (
                f"no TP dividing {devices} devices suits {num_heads} "
                f"attention heads ({num_kv_heads} KV heads")
            if linear_heads:
                plan["reason"] += (f"; {linear_heads[0]} key and "
                                   f"{linear_heads[1]} value linear-attention "
                                   "heads")
            plan["reason"] += ")"
        plan["reason"] += skipped
        return plan

    tp = max(fitting)
    heavy = traffic_points(points) if objective == "throughput" else []
    halved = tp // 2
    traffic = None
    # Only from one engine on every device, the layout the rule was
    # measured from; a plan already running replicas stays as it is.
    if heavy and devices // tp == 1 and tp % 2 == 0 and halved in fitting:
        traffic = {
            "rule":
            "throughput at long prompts and high concurrency",
            "points": [f"{i}:{o}:{c}" for i, o, c in heavy],
            "instead_of": {
                "tensor_parallel_size": tp,
                "data_parallel_size": devices // tp
            },
            "tradeoff": ("fewer tokens/s below about 32 users, and higher "
                         "time to first token at long prompts up to about "
                         "128 users (above that, less queueing lowers it)"),
        }
        tp = halved
    plan["ok"] = True
    plan["recommended_engine"] = engine
    plan["tensor_parallel_size"] = tp
    plan["data_parallel_size"] = devices // tp
    if ep_active:
        plan["enable_expert_parallel"] = True
    if traffic:
        plan["traffic_rule"] = traffic
        prev = traffic["instead_of"]["tensor_parallel_size"]
        plan["reason"] = (
            f"TP {tp} with {devices // tp} replicas instead of the largest "
            f"fitting TP {prev}: the target traffic has long prompts at high "
            f"concurrency ({', '.join(traffic['points'])}), where one TP "
            "halving serves more tokens/s; expect "
            f"{traffic['tradeoff']}")
    elif weights_gib is None:
        plan["reason"] = (
            f"weight size unknown; the largest head-compatible TP ({tp}) "
            "gives each device the smallest shard")
    elif ep_active and devices // tp > 1:
        plan["reason"] = (
            f"largest TP that divides {num_heads} heads with expert "
            f"parallelism across {devices} devices ({weights_gib / devices:.1f}"
            f" GiB slice-wide shard fits {WEIGHT_HBM_FRACTION:.0%} of "
            f"{hbm_gib_per_device:g} GiB)")
    else:
        plan["reason"] = (
            f"largest TP that divides {num_heads} heads and whose weight "
            f"shard ({weights_gib / tp:.1f} GiB) fits "
            f"{WEIGHT_HBM_FRACTION:.0%} of {hbm_gib_per_device:g} GiB, "
            "leaving the most HBM for the KV cache and compiling one engine")
    if devices // tp > 1:
        plan["reason"] += (f"; {devices // tp} replicas use all {devices} "
                           f"devices; {replica_cost(devices // tp)}")
    smallest = plan["smallest_fitting_tp"]
    if smallest is not None and smallest < tp and not traffic:
        plan["reason"] += (
            f"; TP {smallest} also fits and, with more replicas, may "
            "serve faster: pass --tp to measure it, at the cost of startup "
            "time and memory headroom")
    plan["reason"] += skipped
    return plan


def vllm_error(exc):
    """The useful line of a vLLM config error, without pydantic's framing."""
    text = str(exc)
    match = re.search(r"Value error, (.*?)(?: \[type=|$)", text, re.MULTILINE)
    if match:
        return match.group(1)
    return text.splitlines()[0] if text else repr(exc)


# How torch_tpu says it has no layout for a device count. Only this, or no
# layout returned at all, rules a TP out; any other failure of the lookup says
# nothing about the TP.
_NO_LAYOUT = "No TPU topology found"


class TopologyLookupError(Exception):
    """The topology lookup failed for a reason other than refusing a TP."""


def topology_rejections(devices,
                        get_topology,
                        hosts=1,
                        enable_expert_parallel=False):
    """TPs dividing `devices` that the installed torch_tpu cannot lay out.

    Each engine asks torch_tpu for the device layout of its own TP group (a
    data-parallel replica is a separate engine), and torch_tpu knows layouts
    only for some device counts, which differ by TPU generation and by
    torch_tpu version. `get_topology(n)` is that same lookup, so asking it
    here keeps the plan to what the installed stack will start, without a
    list of counts kept in this script. Maps each refused TP to why.

    The lookup is per host: its table stops at one host's devices (8 on a
    tpu7x or v6e host). A TP group across `hosts` hosts takes its layout
    from the slice instead, so it needs whole hosts, each of which the
    lookup lays out; a group within a host must not straddle two. When
    `enable_expert_parallel` is set on a multi-device slice (`devices > 1`),
    expert parallelism spans every device (`EP = devices`), so `TP 1` is not
    a 1-device engine and checks `per_host` instead of `1` (matching
    `oss_meshes._torchtpu_tp1`).

    Raises TopologyLookupError when the lookup fails any other way (a changed
    signature, a busy runtime, no TPU visible): that is no evidence against
    any TP, so the caller rules none out rather than all of them.
    """
    per_host = devices // hosts
    host_layout = {}

    def lookup_problem(n):
        """Why torch_tpu cannot lay out `n` devices on one host, or None."""
        if n not in host_layout:
            try:
                layout = get_topology(n)
            except Exception as e:  # pylint: disable=broad-exception-caught
                # The whole message decides; only its first line is reported.
                why = str(e).splitlines()[0] if str(e) else repr(e)
                if _NO_LAYOUT not in str(e):
                    raise TopologyLookupError(
                        f"{type(e).__name__}: {why}") from e
                host_layout[n] = why
            else:
                host_layout[n] = (None if layout is not None else
                                  "no layout returned")
        return host_layout[n]

    refused = {}
    for tp in range(1, devices + 1):
        if devices % tp:
            continue
        if tp > per_host:
            if tp % per_host:
                refused[tp] = (f"TP {tp} spans hosts of {per_host} devices "
                               "but not whole hosts")
                continue
            why = lookup_problem(per_host)
            if why is not None:
                refused[tp] = (f"torch_tpu has no device layout for the "
                               f"{per_host} devices of each host TP {tp} "
                               f"spans ({why})")
            continue
        if per_host % tp:
            refused[tp] = (f"TP {tp} groups would straddle hosts of "
                           f"{per_host} devices")
            continue
        if enable_expert_parallel and tp == 1 and devices > 1:
            why = lookup_problem(per_host)
            if why is not None:
                refused[tp] = (
                    f"torch_tpu has no device layout for the {per_host} "
                    f"devices of each host EP spans ({why})")
            continue
        why = lookup_problem(tp)
        if why is not None:
            refused[tp] = f"torch_tpu has no device layout for TP {tp} ({why})"
    return refused


def job_hosts(env):
    """The hosts this job runs on (TPU_NUM_HOSTS), or None if unset or bad."""
    try:
        return int(env.get("TPU_NUM_HOSTS") or 0) or None
    except ValueError:
        return None


def resolve_hosts(stated, env):
    """The hosts the check plans for: the job's own, else `stated`, else 1.

    Compute sets TPU_NUM_HOSTS on every host of a job that spans several.
    The check runs on the slice it plans for, so that count is what a
    deployment there gets, even where a stated `--hosts` guessed otherwise;
    a job on one host or a CPU node has none, and `stated` stands.
    """
    job = job_hosts(env)
    if job and stated and job != stated:
        print(f"  ⚠️ WARNING: --hosts {stated}, but this job spans {job} "
              f"hosts (TPU_NUM_HOSTS); planning for {job}.")
    return job or stated or 1


# serve_vllm.sh's mp launch passes these ports for multi-host TP and DP.
MULTINODE_MASTER_PORT = 29500
MULTINODE_DP_RPC_PORT = 13345
_DP_MULTINODE_FIELDS = (
    "data_parallel_size_local",
    "data_parallel_start_rank",
    "data_parallel_address",
    "data_parallel_rpc_port",
)


def multinode_engine_args(tp, dp, devices, hosts, env, fields):
    """The EngineArgs that make vLLM check a multi-host TP or DP layout, or {}.

    vLLM sizes a TP or DP group on one host unless told the nodes it spans,
    and then asks torch_tpu for a single-host layout of all `tp` (or `tp * dp`)
    devices, which no host has. With `nnodes` (when `dp == 1, tp > per_host`)
    or `data_parallel_size_local` / `data_parallel_start_rank` (when `dp > 1,
    tp * dp > per_host`, as serve_vllm.sh's mp launch passes them),
    vllm_torchtpu lays out each host's share and the slice instead.

    Building that config rendezvouses with the other hosts, so the check
    must run on every host the group spans (compute runs a job on each
    host of its slice; `env` is this host's TPU_NUM_HOSTS, TPU_WORKER_ID
    and TPU_HEAD_HOST, which compute sets). Raises ValueError, said as
    vLLM's rejection of the TP, when this job cannot check it.
    """
    per_host = devices // hosts
    if dp > 1:
        if hosts <= 1 or tp * dp <= per_host:
            return {}
        if not all(name in fields for name in _DP_MULTINODE_FIELDS):
            return {}
        if dp % hosts:
            raise ValueError(
                f"DP {dp} must be a multiple of {hosts} hosts for multi-host "
                "DP")
        running = job_hosts(env) or 1
        if running != hosts:
            raise ValueError(
                f"TP {tp} x DP {dp} spans {hosts} hosts, but this job runs "
                f"on {running}; vLLM checks multi-host DP only from a job on "
                "exactly the hosts it spans")
        dp_local = dp // hosts
        worker_id = int(env.get("TPU_WORKER_ID") or 0)
        out = {
            "data_parallel_size_local": dp_local,
            "data_parallel_address": env.get("TPU_HEAD_HOST") or "127.0.0.1",
            # Distinct per DP size so sequential checks in one process do not
            # collide with the keepalive TCPStore on `rpc_port + 1`.
            "data_parallel_rpc_port": MULTINODE_DP_RPC_PORT + 2 * dp,
        }
        if worker_id > 0:
            out["data_parallel_start_rank"] = worker_id * dp_local
        return out
    if tp <= per_host:
        return {}
    nodes = tp // per_host
    running = job_hosts(env) or 1
    if running != nodes:
        raise ValueError(
            f"TP {tp} spans {nodes} hosts, but this job runs on {running}; "
            "vLLM checks a TP across hosts only from a job on exactly the "
            "hosts it spans")
    missing = [
        name for name in ("nnodes", "node_rank", "master_addr", "master_port")
        if name not in fields
    ]
    if missing:
        raise ValueError(f"this vLLM has no multi-node {', '.join(missing)}"
                         f", so it cannot run TP {tp} across hosts")
    return {
        "nnodes": nodes,
        "node_rank": int(env.get("TPU_WORKER_ID") or 0),
        "master_addr": env.get("TPU_HEAD_HOST") or "127.0.0.1",
        "master_port": MULTINODE_MASTER_PORT,
    }


def find_topology_lookup(engine="vllm"):
    """The plugin's per-engine topology lookup, or None if it has none.

    vllm_torchtpu's workers call `TpuPlatform._get_tpu_topology(world_size)`
    for their engine's TP group, and sglang_tpu's workers call
    `_resolve_single_host_tpu_topology(world_size)` (wrapping
    `torch_tpu._internal.utils.hardware.get_tpu_topology`). Plugins from
    before it existed set up any device count, so its absence means nothing is
    ruled out.
    """
    if engine == "sglang":
        try:
            # pylint: disable=g-import-not-at-top
            from sglang_tpu.patches import _resolve_single_host_tpu_topology
            return _resolve_single_host_tpu_topology
        except ImportError:
            pass
        try:
            # pylint: disable=g-import-not-at-top
            from torch_tpu._internal.utils import hardware
            lookup = getattr(hardware, "get_tpu_topology", None)
            if lookup is not None:
                return lookup
        except ImportError:
            pass
    try:
        # pylint: disable=g-import-not-at-top
        from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
    except ImportError:
        return None
    return getattr(TpuPlatform, "_get_tpu_topology", None)


# Rules this script checks live against the installed stack
# (`topology_rejections`), so their recorded form is not consulted.
_LIVE_CHECKED_RULES = ("torchtpu_tp1_no_layout", )
# Rejections the plan makes itself (weight fit, head counts).
_PLAN_OWN_RULES = ("hbm", "head_divisibility")


def recorded_rejections(rules,
                        shape,
                        devices,
                        hbm_gib_per_device,
                        image=None,
                        accelerator=None,
                        enable_expert_parallel=False):
    """TPs a recorded failure in `oss_meshes` rules out, and those it warns on.

    The same constraint table tpu-sharding applies, so the
    onboarding plan never starts a layout the record says fails (a Gated
    DeltaNet block that does not divide, an engine-init crash on this image).
    A constraint seen only on other images is a warning, not a refusal. Each
    TP is checked as TP x (devices / TP) replicas (with EP = devices when
    `enable_expert_parallel` is set). Returns ({tp: why}, {tp: why}).
    """
    refused, warned = {}, {}
    ep = devices if enable_expert_parallel and devices > 1 else 1
    for tp in range(1, devices + 1):
        if devices % tp:
            continue
        rec = rules.evaluate_mesh(shape,
                                  rules.Mesh(tp, devices // tp, ep=ep),
                                  hbm_gib=hbm_gib_per_device,
                                  framework="vllm_torchtpu",
                                  image=image,
                                  accelerator=accelerator,
                                  ignore=_LIVE_CHECKED_RULES)
        hard = [
            r for r in rec["rejected_by"] if r["id"] not in _PLAN_OWN_RULES
        ]
        soft = [r for r in rec["warnings"] if r["id"] != "kv_capacity"]
        if hard:
            refused[tp] = "recorded failure: " + "; ".join(
                f"{r['id']}: {r['reason']}" for r in hard)
        if soft:
            warned[tp] = "; ".join(f"{r['id']}: {r['reason']}" for r in soft)
    return refused, warned


def load_mesh_rules():
    """`oss_meshes`, shipped beside this script, or None when it is absent.

    It holds the KV-cache estimate. Without it the plan is made as before,
    from the heads, the weight fit, the device layouts and vLLM alone.
    """
    for directory in (os.path.dirname(os.path.abspath(__file__)), os.getcwd()):
        if directory not in sys.path:
            sys.path.insert(0, directory)
    try:
        import oss_meshes  # pylint: disable=g-import-not-at-top
    except ImportError:
        return None
    return oss_meshes


def parse_points(text):
    """`isl:osl:c,...` as a list of (isl, osl, concurrency) int tuples."""
    points = []
    for item in filter(None, (p.strip() for p in (text or "").split(","))):
        isl, osl, conc = (int(v) for v in item.split(":"))
        if min(isl, osl, conc) < 1:
            raise ValueError(f"benchmark point {item!r} must be positive")
        points.append((isl, osl, conc))
    return points


# Bytes per KV-cache element for common `--kv-cache-dtype` values. `auto`
# follows the weights (fp8 on sparse MLA, see `kv_cache_dtype`). Any other
# `fp8*` or `int8*` value is 1 byte; an unknown one follows the weights.
KV_CACHE_DTYPE_BYTES = {
    "auto": None,
    "bfloat16": 2,
    "float16": 2,
    "float32": 4,
    "fp8": 1,
    "fp8_e4m3": 1,
    "fp8_e5m2": 1,
}


def kv_cache_dtype(flag, hf_config):
    """The KV-cache dtype the server will run, and where that comes from.

    The server's `--kv-cache-dtype` when it sets one. Without one, the
    attention type decides when only one dtype is legal: sparse MLA (MLA
    with an `index_topk` indexer) runs only with an fp8 KV cache, so sizing
    its cache at the weights' dtype undercounts the sequences it holds. The
    server does not set it by itself: `flag` goes into the launch.
    Otherwise the cache follows the weights (`bytes` None), as does a flag
    of unknown size, with a `warning`. A wider flag on sparse MLA is kept,
    as the server is what decides, with a `warning`.
    """
    cfg = dict((hf_config or {}).get("text_config") or hf_config or {})
    sparse_mla = bool(cfg.get("kv_lora_rank")) and bool(cfg.get("index_topk"))
    if flag and flag != "auto":
        size = KV_CACHE_DTYPE_BYTES.get(
            flag, 1 if flag.startswith(("fp8", "int8")) else None)
        out = {"value": flag, "bytes": size, "source": "flag"}
        if size is None and flag not in KV_CACHE_DTYPE_BYTES:
            out["warning"] = (f"--kv-cache-dtype {flag}: size unknown;"
                              " the KV cache is sized at the weights' dtype")
        if sparse_mla and not flag.startswith("fp8"):
            out["warning"] = (f"--kv-cache-dtype {flag}: sparse MLA"
                              " (index_topk) kernels expect an fp8 KV cache;"
                              " confirm the server starts with it")
        return out
    if sparse_mla:
        return {
            "value":
            "fp8",
            "bytes":
            1,
            "source":
            "attention",
            "flag":
            "--kv-cache-dtype fp8",
            "reason":
            "sparse MLA (index_topk) runs only with an fp8 KV cache",
            "warning":
            "launch with --kv-cache-dtype fp8: sparse MLA"
            " (index_topk) stops at its first compile without it"
        }
    return {"value": "auto", "bytes": None, "source": "weights"}


def kv_warnings(rules,
                shape,
                tp,
                dp,
                hbm_gib_per_device,
                weights_gib,
                points,
                enable_expert_parallel=False,
                kv_dtype_bytes=None):
    """Target points whose KV cache does not fit the planned TP x DP.

    Sliding-window layers count only their window, as vLLM's hybrid KV-cache
    manager allocates them. The free HBM is an estimate (weights, a runtime
    reserve and vLLM's default memory utilization), so this is a warning to
    check, not a refusal.
    """
    out = []
    ep = tp * dp if enable_expert_parallel and tp * dp > 1 else 1
    for isl, osl, conc in points:
        est = rules.hbm_estimate(shape,
                                 rules.Mesh(tp, dp, ep=ep),
                                 hbm_gib_per_device,
                                 weights_gib=weights_gib,
                                 max_len=isl + osl,
                                 concurrency=conc,
                                 kv_dtype_bytes=kv_dtype_bytes)
        if est.kv_ok is False:
            out.append({
                "isl": isl,
                "osl": osl,
                "concurrency": conc,
                "kv_gib_free": est.kv_gib_free,
                "kv_gib_needed": est.kv_gib_needed,
            })
    return out


# Share of the estimated free KV cache that `max_num_seqs` may fill: the
# estimate leaves out prefix-cache sharing and block rounding. Hybrid models'
# linear-attention state is not counted at all.
KV_FIT_MARGIN = 0.8
# Fewest sequences per step to launch with, as the serving benchmark asks of a
# baseline. A point the KV cache holds fewer of is left to `kv_warnings`.
MIN_MAX_NUM_SEQS = 8
# A sparse-attention (`index_topk`) gather splits its slots x top-k rows over
# 32 SparseCore owners in atoms of 64 rows, at most 16 atoms an owner a batch.
# A row count it cannot split into whole batches fails the kernel's shape
# check at start (vllm_torchtpu kernels/mla/sparse/native_sc_gather.py,
# "out_size must be divisible by num_owners * occurrences_per_batch").
SPARSE_GATHER_ATOM_ROWS = 32 * 64
SPARSE_GATHER_BATCH_ROWS = SPARSE_GATHER_ATOM_ROWS * 16


def sparse_gather_accepts(slots, topk):
    """Whether `slots` x `topk` rows split into whole gather batches (one
    short batch of whole atoms when they fill less than one)."""
    rows = slots * topk
    whole = (SPARSE_GATHER_ATOM_ROWS
             if rows <= SPARSE_GATHER_BATCH_ROWS else SPARSE_GATHER_BATCH_ROWS)
    return rows > 0 and rows % whole == 0


def sparse_gather_topk(topk, generation):
    """`topk` where the sparse gather's row split applies, else 0.

    The split is vllm_torchtpu's SparseCore gather, seen on tpu7x; a chip of
    another named generation is not held to it, an unnamed one is.
    """
    return topk if generation in (None, "v7") else 0


def sparse_attention_slots(slots, topk, fit=None):
    """`slots` rounded to a count the sparse-attention gather accepts for
    `topk` rows a slot (0: no sparse attention): up, or down when the KV
    cache holds only `fit`; up past `fit` when no accepted count fits, since
    the gather refuses any other count at start, while a cache that holds
    fewer only queues the rest."""
    if not topk or slots <= 0 or sparse_gather_accepts(slots, topk):
        return slots
    up = slots + 1
    while not sparse_gather_accepts(up, topk):
        up += 1
    if fit is None or up <= fit:
        return up
    down = next((s for s in range(min(slots, fit), 0, -1)
                 if sparse_gather_accepts(s, topk)), 0)
    return down or up


def max_num_seqs_plan(rules,
                      shape,
                      tp,
                      dp,
                      hbm_gib_per_device,
                      weights_gib,
                      points,
                      enable_expert_parallel=False,
                      kv_dtype_bytes=None,
                      accelerator=None):
    """`--max-num-seqs` for each replica, sized for the target points.

    Each point asks for its concurrency split over the replicas, capped at
    `KV_FIT_MARGIN` of what the estimated KV cache holds at that point's own
    length (a layer type with no per-token cache, linear attention, adds no
    cap); the value is the largest of those, and at least
    `MIN_MAX_NUM_SEQS`. A long point's cap therefore never stops a short
    one's sweep short of its top concurrency. `capped` says the KV cache,
    not the points, set the value. Returns None, leaving vLLM's default,
    without points, when no point asks a replica for more than
    `MIN_MAX_NUM_SEQS` (a server sized for one request would cap any later
    sweep against it), or when the KV cache holds fewer than that at every
    point, where a smaller value would only measure queueing.

    `kv_dtype_bytes` is the KV cache's element size when the
    server runs another dtype than the weights. `accelerator` scopes the
    sparse-attention gather's slot rounding (`sparse_gather_topk`).
    """
    if not points:
        return None
    ep = tp * dp if enable_expert_parallel and tp * dp > 1 else 1
    mesh = rules.Mesh(tp, dp, ep=ep)
    free = rules.hbm_estimate(shape,
                              mesh,
                              hbm_gib_per_device,
                              weights_gib=weights_gib).kv_gib_free
    topk = sparse_gather_topk(
        getattr(shape, "index_topk", 0)
        if getattr(shape, "index_head_dim", 0) > 0 else 0,
        rules.generation(accelerator))
    sized = []
    for isl, osl, conc in points:
        per_seq_gib = rules.kv_bytes_per_sequence(
            shape, mesh, isl + osl, kv_dtype_bytes=kv_dtype_bytes) / 2**30
        fit = (math.floor(KV_FIT_MARGIN * free /
                          per_seq_gib) if per_seq_gib > 0 else None)
        want = math.ceil(conc / dp)
        if fit is not None:
            want = min(want, fit)
        sized.append({
            "isl": isl,
            "osl": osl,
            "concurrency": conc,
            "kv_fit_per_replica": fit,
            "value": sparse_attention_slots(want, topk, fit),
        })
    target = max(math.ceil(p["concurrency"] / dp) for p in sized)
    if target <= MIN_MAX_NUM_SEQS or all(
            p["kv_fit_per_replica"] is not None
            and p["kv_fit_per_replica"] < MIN_MAX_NUM_SEQS for p in sized):
        return None
    value = max(MIN_MAX_NUM_SEQS, *(p["value"] for p in sized))
    return {
        "value": value,
        "target_per_replica": target,
        "capped": value < target,
        "kv_gib_free": free,
        "points": sized,
    }


def max_num_seqs_layouts(plan, size):
    """`max_num_seqs` for layouts a deployment may use instead of the plan's.

    One replica of the planned TP (a build without data parallelism) and the
    layout a traffic rule passed over. `size(tp, dp)` is `max_num_seqs_plan`
    for a layout.
    """
    layouts = [(plan["tensor_parallel_size"], 1)]
    if plan.get("traffic_rule"):
        full = plan["traffic_rule"]["instead_of"]
        layouts.append(
            (full["tensor_parallel_size"], full["data_parallel_size"]))
    out = []
    for tp, dp in layouts:
        if (tp, dp) == (plan["tensor_parallel_size"],
                        plan["data_parallel_size"]):
            continue
        sized = size(tp, dp)
        out.append({
            "tensor_parallel_size": tp,
            "data_parallel_size": dp,
            "value": sized["value"] if sized else None,
        })
    return out


def halving_kv_short(plan, warnings_at):
    """Target points where the traffic rule's halved layout runs short of KV
    cache and the layout it passed over does not.

    `warnings_at(tp, dp)` gives `kv_warnings` for a layout. A point short in
    both layouts is no reason to give up the halving: the larger TP would not
    fix it.
    """
    full = plan["traffic_rule"]["instead_of"]
    passed_over = {(w["isl"], w["osl"], w["concurrency"])
                   for w in warnings_at(full["tensor_parallel_size"],
                                        full["data_parallel_size"])}
    return [
        w for w in warnings_at(plan["tensor_parallel_size"],
                               plan["data_parallel_size"])
        if (w["isl"], w["osl"], w["concurrency"]) not in passed_over
    ]


def apply_vllm_patch(patch):
    """Applies `patch` to the installed vllm_torchtpu before it is imported.

    The applier, `apply_vllm_patch.sh`, travels beside the patch. Returns
    None on success, else the reason the patch could not be applied.
    """
    applier = os.path.join(os.path.dirname(os.path.abspath(patch)),
                           "apply_vllm_patch.sh")
    if not os.path.isfile(patch) or not os.path.isfile(applier):
        return (f"{patch} and apply_vllm_patch.sh must both be passed to the"
                " target as inputs, in the same directory")
    # Located, not imported: importing the plugin starts the TPU runtime,
    # and the patch must land before anything loads it.
    spec = importlib.util.find_spec("vllm_torchtpu")
    if spec is None or not spec.submodule_search_locations:
        return f"vllm_torchtpu is not importable with {sys.executable}"
    root = os.path.dirname(
        os.path.abspath(list(spec.submodule_search_locations)[0]))
    env = dict(os.environ, TPU_AGENT_SUITE_PYTHON=sys.executable)
    done = subprocess.run(["bash", applier, patch, root],
                          capture_output=True,
                          text=True,
                          env=env,
                          check=False)
    print(done.stdout, end="")
    if done.returncode:
        return (done.stderr.strip()
                or f"apply_vllm_patch.sh exited {done.returncode}")
    return None


def validated_plan(make_plan,
                   validate,
                   rejected,
                   accepted,
                   kv_short=None,
                   engine="vllm"):
    """The plan the engine accepts, with the traffic rule dropped when it runs short.

    `make_plan(use_traffic)` plans with or without the target traffic. Every
    (TP, DP) pair a plan names, and its single replica (TP, 1), goes through
    `validate` (the engine's config check); a TP the engine refuses lands in
    `rejected` and the plan is redone. When `kv_short(plan)` says the traffic
    rule's halved layout cannot hold a target point that the larger TP holds,
    the plan is redone without the rule, and that plan is validated the same
    way.
    """
    engine_label = "SGLang" if engine == "sglang" else "vLLM"
    use_traffic, dropped = True, None
    while True:
        plan = make_plan(use_traffic)
        unchecked = [] if not plan["ok"] else [
            # (TP, 1) is what an engine that cannot run replicas starts.
            pair for pair in dict.fromkeys(((plan["tensor_parallel_size"],
                                             plan["data_parallel_size"]),
                                            (plan["tensor_parallel_size"], 1)))
            if pair not in accepted
        ]
        if unchecked:
            for tp, dp in unchecked:
                try:
                    validate(tp, dp)
                    accepted.add((tp, dp))
                except Exception as e:  # pylint: disable=broad-exception-caught
                    rejected[
                        tp] = f"{engine_label} rejected TP {tp}: {vllm_error(e)}"
            continue
        if (use_traffic and plan.get("traffic_rule") and kv_short
                and kv_short(plan)):
            # The halved layout cannot hold the target: keep the largest TP.
            dropped, use_traffic = plan["traffic_rule"], False
            continue
        break
    if dropped:
        plan["traffic_rule_dropped"] = dict(
            dropped,
            why=("the KV cache of the halved layout is short at a target "
                 "point where the larger TP's is not"))
    return plan


def main():
    parser = argparse.ArgumentParser(
        description="TorchTPU VLLM Pre-flight Guardrail Check")
    parser.add_argument("--model",
                        type=str,
                        required=True,
                        help="Hugging Face model id, local directory, or "
                        "gs:// checkpoint folder")
    parser.add_argument("--devices",
                        type=int,
                        required=True,
                        help="TPU devices one deployment gets")
    parser.add_argument("--hosts",
                        type=int,
                        default=None,
                        help="Hosts those devices span (compute inspect's "
                        "job_hosts); a TP larger than one host's devices "
                        "spans whole hosts. Defaults to this job's "
                        "TPU_NUM_HOSTS, else 1")
    parser.add_argument("--hbm-gb-per-device",
                        type=float,
                        required=True,
                        help="HBM per device, as compute inspect reports it")
    parser.add_argument("--tp",
                        type=int,
                        default=None,
                        help="Tensor parallel size the user stated, if any,"
                        " or a golden config's (with --tp-source golden)")
    parser.add_argument("--tp-source",
                        choices=["user", "golden"],
                        default="user",
                        help="Where --tp comes from; recorded as the plan's"
                        " source (default: user)")
    parser.add_argument("--enable-expert-parallel",
                        action="store_true",
                        help="Validate with MoE expert parallelism enabled "
                        "(EP = TP x DP across devices; allows TP 1 on "
                        "multi-device slices)")
    parser.add_argument("--plan-json",
                        type=str,
                        default="tp_plan.json",
                        help="Where to write the TP/DP plan")
    parser.add_argument("--engine",
                        choices=["vllm", "sglang"],
                        default="vllm",
                        help="Target serving engine (default: vllm)")
    parser.add_argument("--trust-remote-code",
                        action="store_true",
                        help="Allow executing custom model/config code from "
                        "the Hugging Face repository (default: False)")
    parser.add_argument("--vllm-patch",
                        type=str,
                        default=None,
                        help="vllm_torchtpu patch the model needs, applied"
                        " before vLLM is imported; apply_vllm_patch.sh must"
                        " sit beside it")
    parser.add_argument("--points",
                        type=str,
                        default=None,
                        help="Benchmark points the deployment must hold, as"
                        " isl:osl:concurrency,... for the KV-cache check and"
                        " the traffic-aware layout")
    parser.add_argument("--image",
                        help="The serving image's digest: scopes recorded"
                        " failures seen only on some images")
    parser.add_argument("--accelerator",
                        help="TPU type (e.g. tpu7x): scopes chip-specific"
                        " recorded failures")
    parser.add_argument("--kv-cache-dtype",
                        default=None,
                        help="The server's --kv-cache-dtype, when its flags"
                        " set one; sizes the KV cache. Without it the"
                        " attention type decides when it allows one dtype")
    parser.add_argument("--objective",
                        choices=OBJECTIVES,
                        default="throughput",
                        help="What the target traffic needs: throughput"
                        " (tokens/s) or latency (time to first token)")
    args = parser.parse_args()
    if args.tp_source != "user" and args.tp is None:
        parser.error("--tp-source golden needs --tp")
    try:
        points = parse_points(args.points)
    except ValueError as e:
        print(f"CRITICAL ERROR: --points: {e}")
        sys.exit(1)

    if args.devices < 1 or args.hbm_gb_per_device <= 0:
        print("CRITICAL ERROR: --devices and --hbm-gb-per-device must be "
              "positive. compute inspect did not report the hardware; "
              "check details.hbm_gb_note.")
        sys.exit(1)
    args.hosts = resolve_hosts(args.hosts, os.environ)
    if args.hosts < 1 or args.devices % args.hosts:
        print(f"CRITICAL ERROR: --hosts ({args.hosts}) must be positive and "
              f"divide --devices ({args.devices}) evenly.")
        sys.exit(1)
    if args.tp is not None and args.tp < 1:
        print("CRITICAL ERROR: --tp must be at least 1.")
        sys.exit(1)

    if args.vllm_patch:
        problem = apply_vllm_patch(args.vllm_patch)
        if problem:
            print("CRITICAL ERROR: the vllm_torchtpu patch this model needs"
                  f" did not apply.\n{problem}")
            sys.exit(1)

    # A gs:// folder: vLLM/SGLang gets a copy of its config and tokenizer, never
    # the URL, and the weight size comes from the folder itself.
    engine_model, gcs_size = args.model, None
    if args.model.startswith(GCS_SCHEME):
        try:
            engine_model, gcs_size = gcs_model(args.model)
        except (ImportError, OSError, RuntimeError, ValueError) as e:
            print(f"CRITICAL ERROR: could not read {args.model}: {e}")
            sys.exit(1)
    elif not os.path.isdir(engine_model) and os.environ.get("HF_HUB_OFFLINE"):
        with contextlib.suppress(Exception):
            from huggingface_hub import \
                snapshot_download  # pylint: disable=g-import-not-at-top
            engine_model = snapshot_download(engine_model,
                                             local_files_only=True)

    if args.engine == "sglang":
        try:
            # pylint: disable=g-import-not-at-top
            from sglang.srt.configs.model_config import (AttentionArch,
                                                         ModelConfig)
            from sglang.srt.models.registry import ModelRegistry
            from sglang.srt.server_args import ServerArgs
        except ImportError as e:
            print("CRITICAL ERROR: Failed to import SGLang. Is"
                  f" the environment set up? \n{e}")
            sys.exit(1)

        if hasattr(ModelRegistry, "register_lazy"):
            try:
                # pylint: disable=g-import-not-at-top
                import sglang_tpu.models  # noqa: F401  # pylint: disable=unused-import
                ModelRegistry.register_lazy("sglang_tpu.models")
            except ImportError:
                pass

        def engine_config(tp, dp=1):
            if dp < 1:
                raise ValueError(f"dp_size ({dp}) must be >= 1")
            server_args = ServerArgs(model_path=engine_model,
                                     tp_size=tp,
                                     dp_size=dp,
                                     device="tpu",
                                     trust_remote_code=args.trust_remote_code)
            if hasattr(server_args, "resolve_once"):
                server_args.resolve_once()
            if hasattr(ModelConfig, "from_server_args"):
                mc = ModelConfig.from_server_args(server_args)
            else:
                mc = ModelConfig(model_path=engine_model,
                                 trust_remote_code=args.trust_remote_code)
            hf_cfg = getattr(mc, "hf_config", None)
            archs = list(getattr(hf_cfg, "architectures", None) or ())
            supported_archs = (ModelRegistry.get_supported_archs() if hasattr(
                ModelRegistry, "get_supported_archs") else getattr(
                    ModelRegistry, "models", ()))
            if not archs or not any(arch in supported_archs for arch in archs):
                raise ValueError(
                    f"Model architectures {archs} are not supported by SGLang."
                )
            text_cfg = getattr(mc, "hf_text_config", None) or getattr(
                hf_cfg, "text_config", hf_cfg)
            num_h = (getattr(mc, "num_attention_heads", None)
                     or getattr(text_cfg, "num_attention_heads", 1))
            num_kv = (mc.get_total_num_kv_heads() if hasattr(
                mc, "get_total_num_kv_heads") else
                      getattr(mc, "num_key_value_heads", None)
                      or getattr(text_cfg, "num_key_value_heads", num_h))
            attn_arch = getattr(mc, "attention_arch", None)
            mla = (attn_arch == getattr(AttentionArch, "MLA", object())
                   or bool(getattr(mc, "kv_lora_rank", None))
                   or bool(getattr(text_cfg, "kv_lora_rank", None)))
            max_len = (getattr(mc, "context_len", None)
                       or getattr(text_cfg, "max_position_embeddings", None)
                       or getattr(text_cfg, "seq_length", None))
            quant = (getattr(mc, "quantization", None)
                     or getattr(hf_cfg, "quantization_config", None))
            lin_heads = tuple(
                getattr(text_cfg, name, None)
                for name in ("linear_num_key_heads", "linear_num_value_heads"
                             )) if text_cfg is not None else (None, None)
            if not all(lin_heads):
                lin_heads = None
            prob = head_problem(tp, num_h, num_kv, mla, lin_heads)
            if prob is not None:
                raise ValueError(prob)
            hf_dict = hf_cfg.to_dict() if hasattr(hf_cfg, "to_dict") else {}
            return num_h, num_kv, mla, quant, max_len, lin_heads, hf_dict
    else:
        try:
            # pylint: disable=g-import-not-at-top
            # pylint: disable=g-importing-member
            # Ensure vllm_torchtpu is patched into standard vLLM registry
            import vllm_torchtpu  # noqa: F401  # pylint: disable=unused-import
            from vllm.engine.arg_utils import EngineArgs
        except ImportError as e:
            print(
                "CRITICAL ERROR: Failed to import vLLM or TorchTPU backend. Is"
                f" the environment set up? \n{e}")
            sys.exit(1)

        # We enforce VLLM_TARGET_DEVICE="tpu" implicitly via the environment or setup.
        # vllm_torchtpu overrides standard vLLM mechanisms to hook into the TPU.
        def engine_config(tp, dp=1):
            extra_kwargs = ({
                "trust_remote_code": True
            } if args.trust_remote_code else {})
            fields = getattr(EngineArgs, "__dataclass_fields__", {})
            if (args.enable_expert_parallel and tp * dp > 1
                    and "enable_expert_parallel" in fields):
                extra_kwargs["enable_expert_parallel"] = True
            extra_kwargs.update(
                multinode_engine_args(tp, dp, args.devices, args.hosts,
                                      os.environ, fields))
            engine_args = EngineArgs(
                model=engine_model,
                tensor_parallel_size=tp,
                data_parallel_size=dp,
                # We don't want to actually allocate TPU memory or download heavy
                # weights during pre-flight. We only want to force the config
                # parsers to execute their static analysis.
                enforce_eager=True,
                **extra_kwargs,
            )
            # Clear TORCH_TPU_DP_SIZE around each check so a prior DP > 1 call
            # cannot leak its slice size into a subsequent (tp, 1) check.
            os.environ.pop("TORCH_TPU_DP_SIZE", None)
            try:
                if "data_parallel_start_rank" in extra_kwargs:
                    try:
                        cfg = engine_args.create_engine_config(headless=True)
                    except TypeError:
                        cfg = engine_args.create_engine_config()
                else:
                    cfg = engine_args.create_engine_config()
            finally:
                os.environ.pop("TORCH_TPU_DP_SIZE", None)
            mc = cfg.model_config
            text_cfg = getattr(mc, "hf_text_config", None)
            lin_heads = tuple(
                getattr(text_cfg, name, None)
                for name in ("linear_num_key_heads", "linear_num_value_heads"
                             )) if text_cfg is not None else (None, None)
            if not all(lin_heads):
                lin_heads = None
            hf_cfg = getattr(mc, "hf_config", None)
            hf_dict = hf_cfg.to_dict() if hasattr(hf_cfg, "to_dict") else {}
            return (mc.model_arch_config.total_num_attention_heads,
                    mc.get_total_num_kv_heads(), bool(mc.use_mla),
                    mc.quantization, mc.max_model_len, lin_heads, hf_dict)

    print("==================================================")
    print(f" PRE-FLIGHT CHECK ({args.engine}): {args.model}")
    print(f" DEVICES: {args.devices} x {args.hbm_gb_per_device:g} GiB"
          f"{f' on {args.hosts} hosts' if args.hosts > 1 else ''}")
    print("==================================================")

    print("\n[1/3] Introspecting Architecture and Pallas Kernels...")
    try:
        # This function fetches the config.json and runs it through the engine's
        # initialization logic. If it sees an unsupported feature, it crashes
        # here. TP 1 keeps a TP problem from reading as an architecture one;
        # TP is checked in step 2.
        (num_heads, num_kv_heads, use_mla, quant, max_len, linear_heads,
         hf_config_dict) = engine_config(1)
        print(
            "  ✅ Architecture is officially supported by the TorchTPU backend."
        )
        print(f"  ✅ Quantization Config: {quant}")
        print(f"  ✅ Max Model Length Allowed: {max_len}")

    except NotImplementedError as e:
        print(
            "\n❌ PRE-FLIGHT FAILED: TorchTPU Pallas Kernel Compatibility Error"
        )
        print(f"     Reason: {str(e)}")
        print(
            "     Action: This model requires an operation that has not been ported"
            " to TPU yet.")
        sys.exit(1)
    except Exception as e:  # pylint: disable=broad-exception-caught
        print("\n❌ PRE-FLIGHT FAILED: Standard Hub/Config Verification Error")
        print(f"     Reason: {str(e)}")
        if "401" in str(e) or "gated" in str(e).lower():
            print(
                "     Action: This is a gated model. Please export HF_TOKEN via the"
                " environment.")
        sys.exit(1)

    print("\n[2/3] Planning Tensor / Data Parallelism...")
    weights_gib = None
    try:
        if args.model.startswith(GCS_SCHEME):
            size = gcs_size
        elif os.path.isdir(engine_model):
            size = local_weights_bytes(engine_model)
        else:
            # pylint: disable=g-import-not-at-top
            from huggingface_hub import hf_hub_download, model_info

            info = model_info(args.model, files_metadata=True)
            index_total = None
            index = "model.safetensors.index.json"
            if any(s.rfilename == index for s in info.siblings or []):
                index_total = index_total_size(
                    hf_hub_download(args.model, index))
            size = weights_bytes(info, index_total)
        if size:
            weights_gib = size / (1024**3)
            print(f"  ✅ Base Model Size on Disk: ~{weights_gib:.1f} GiB")
        else:
            print("  ⚠️ WARNING: Could not read the weight size; the plan "
                  "takes the largest head-compatible TP.")
    except Exception as e:  # pylint: disable=broad-exception-caught
        print(f"  ⚠️ WARNING: Could not read the weight size ({e}); the plan "
              "takes the largest head-compatible TP.")

    # The engine has the last word on the (TP, DP) pairs the plan names: the one to
    # deploy, and the single replica without data parallelism. A TP it
    # refuses is dropped and the plan is redone, so the next fitting TP is
    # tried.
    rejected, accepted = {}, set()
    lookup = find_topology_lookup(args.engine)
    if lookup is None:
        plugin_name = ("sglang_tpu"
                       if args.engine == "sglang" else "vllm_torchtpu")
        print(f"  ⚠️ WARNING: this {plugin_name} has no topology lookup, so "
              "no TP is ruled out for lack of a device layout.")
    else:
        try:
            rejected.update(
                topology_rejections(
                    args.devices,
                    lookup,
                    args.hosts,
                    enable_expert_parallel=args.enable_expert_parallel))
        except TopologyLookupError as e:
            print(f"  ⚠️ WARNING: the topology lookup failed ({e}), so no TP "
                  "is ruled out for lack of a device layout.")
    # Recorded failures apply to every vLLM plan; the KV check needs the
    # weight size and target points as well.
    mesh_rules = load_mesh_rules() if args.engine == "vllm" else None
    if mesh_rules is not None and hf_config_dict:
        refused, warned = recorded_rejections(
            mesh_rules,
            mesh_rules.ModelShape.from_hf_config(hf_config_dict),
            args.devices,
            args.hbm_gb_per_device,
            args.image,
            args.accelerator,
            enable_expert_parallel=args.enable_expert_parallel)
        for tp, why in refused.items():
            rejected.setdefault(tp, why)
        for tp, why in sorted(warned.items()):
            print(f"  ⚠️ WARNING: TP {tp}: {why}")
    rules = mesh_rules if weights_gib is not None and points else None
    shape = None
    if weights_gib is not None and points and rules is None:
        print("  ⚠️ WARNING: oss_meshes.py was not shipped beside this "
              "script, so the KV cache is not checked at the target points.")
    elif rules is not None and hf_config_dict:
        shape = rules.ModelShape.from_hf_config(hf_config_dict)
    kv_dtype = kv_cache_dtype(args.kv_cache_dtype, hf_config_dict)
    if kv_dtype.get("warning"):
        print(f"  ⚠️ WARNING: {kv_dtype['warning']}")

    def make_plan(use_traffic):
        return plan_parallelism(
            args.devices,
            args.hbm_gb_per_device,
            num_heads,
            num_kv_heads,
            weights_gib,
            args.tp,
            use_mla,
            rejected,
            linear_heads,
            points if use_traffic else None,
            args.objective,
            engine=args.engine,
            tp_source=args.tp_source,
            enable_expert_parallel=args.enable_expert_parallel)

    kv_cache = {}

    def warnings_at(tp, dp):
        if (tp, dp) not in kv_cache:
            kv_cache[tp, dp] = kv_warnings(
                rules,
                shape,
                tp,
                dp,
                args.hbm_gb_per_device,
                weights_gib,
                points,
                enable_expert_parallel=args.enable_expert_parallel,
                kv_dtype_bytes=kv_dtype["bytes"])
        return kv_cache[tp, dp]

    plan = validated_plan(
        make_plan,
        engine_config,
        rejected,
        accepted,
        (lambda p: bool(halving_kv_short(p, warnings_at)))
        if shape is not None else None,
        engine=args.engine,
    )
    plan["kv_cache_dtype"] = kv_dtype
    plan["kv_warnings"] = []
    if shape is not None and plan["ok"]:
        plan["kv_warnings"] = warnings_at(plan["tensor_parallel_size"],
                                          plan["data_parallel_size"])
    plan["max_num_seqs"], plan["max_num_seqs_other_layouts"] = None, []
    if shape is not None and plan["ok"]:

        def size(tp, dp):
            return max_num_seqs_plan(
                rules,
                shape,
                tp,
                dp,
                args.hbm_gb_per_device,
                weights_gib,
                points,
                enable_expert_parallel=args.enable_expert_parallel,
                kv_dtype_bytes=kv_dtype["bytes"],
                accelerator=args.accelerator)

        plan["max_num_seqs"] = size(plan["tensor_parallel_size"],
                                    plan["data_parallel_size"])
        plan["max_num_seqs_other_layouts"] = max_num_seqs_layouts(plan, size)
    with open(args.plan_json, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)
    print(f"  ℹ️  Heads: {num_heads} attention, {num_kv_heads} KV"
          f"{' (MLA: KV replicates at any TP)' if use_mla else ''}" +
          (f", {linear_heads[0]} linear-attention key, "
           f"{linear_heads[1]} value" if linear_heads else ""))
    print(f"  ℹ️  TP {plan['tensor_parallel_size']} x DP "
          f"{plan['data_parallel_size']} ({plan['source']})")
    print(f"  ℹ️  Reason: {plan['reason']}")
    print(f"  ℹ️  KV cache dtype {kv_dtype['value']} ({kv_dtype['source']})")
    for entry in plan["kv_warnings"]:
        print(f"  ⚠️ KV cache short at {entry['isl']}/{entry['osl']} "
              f"c{entry['concurrency']}: needs {entry['kv_gib_needed']:g} GiB "
              f"per device, {entry['kv_gib_free']:g} GiB free")
    if plan["max_num_seqs"]:
        sized = plan["max_num_seqs"]
        print(f"  ℹ️  max_num_seqs {sized['value']} per replica (target "
              f"{sized['target_per_replica']}"
              f"{', capped by the KV cache' if sized['capped'] else ''})")
    print(f"  ℹ️  Plan written to {args.plan_json}")

    print("\n[3/3] Final Verdict")
    if not plan["ok"]:
        print(f"  ❌ NOT DEPLOYABLE AS PLANNED: {plan['reason']}")
        print("==================================================")
        sys.exit(1)
    print(
        "  ✅ CLEAR FOR DEPLOYMENT. You may proceed to `torch_inference_coder`."
    )
    print("==================================================")
    sys.exit(0)


if __name__ == "__main__":
    main()
