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

# This file is an image that TPU workloads can run inside on the containerized
# backends (e.g., gke_job, gke_pod). This image is based on the latest
# vLLM-TorchTPU prod and includes everything in package/requirements-tpu.txt.
#
# This image is built nightly in CI and pushed to:
#   us-docker.pkg.dev/tpu-nexus-767207/nexus-dev/nexus-tpu:latest
# To build it yourself, run from the repository root:
#   docker build -f eval/images/nexus-tpu/Dockerfile -t nexus-tpu package
#
# The base image (vLLM-TorchTPU prod) is private; pulling it needs Artifact Registry
# read access for cloud-ullm-inference-ci-cd/vllm-torchtpu.

ARG BASE_IMAGE=us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/vllm-torchtpu/torchtpu-vllm-prod:latest
FROM ${BASE_IMAGE}

# Install gcc + libc6-dev (for IPv6 LD_PRELOAD shims on IPv6-only hosts,
# including precompiling /usr/local/lib/tas_ipv6_v6only.so below) and git
# (needed by tpu-code-stack init when bundling workspace repos).
RUN apt-get update && apt-get install -y --no-install-recommends \
      gcc libc6-dev git \
 && rm -rf /var/lib/apt/lists/* \
 && printf '%s\n' \
      '#define _GNU_SOURCE' \
      '#include <dlfcn.h>' \
      '#include <errno.h>' \
      '#include <netinet/in.h>' \
      '#include <sys/socket.h>' \
      '#include <sys/syscall.h>' \
      '#include <unistd.h>' \
      'int setsockopt(int fd, int lvl, int opt, const void *val, socklen_t len) {' \
      '    int saved_errno = errno;' \
      '    static int (*fn)(int, int, int, const void *, socklen_t) = 0;' \
      '    if (!fn) { fn = dlsym(RTLD_NEXT, "setsockopt"); errno = saved_errno; }' \
      '    int rc = fn ? fn(fd, lvl, opt, val, len) : (int)syscall(SYS_setsockopt, fd, lvl, opt, val, len);' \
      '    if (rc != 0 && errno == EAFNOSUPPORT && lvl == IPPROTO_IPV6 && opt == IPV6_V6ONLY &&' \
      '        val && len >= sizeof(int) && *(const int *)val == 0) { errno = saved_errno; return 0; }' \
      '    return rc;' \
      '}' \
    | gcc -shared -fPIC -O2 -x c - -o /usr/local/lib/tas_ipv6_v6only.so -ldl \
 && chmod 0755 /usr/local/lib/tas_ipv6_v6only.so

COPY requirements-tpu.txt /tmp/tpu-agent-suite/requirements-tpu.txt

ARG LM_EVAL_VERSION=0.5.0.dev1

# We first record packages already included in the vLLM-TorchTPU base image in
# base-constraints.txt, and we pass these as "constraints" to `pip install`, so
# that `pip install` would only install packages that are *missing* in the base
# image. If requirements-tpu.txt or lm-eval needs an incompatible version of
# something already installed (torch, jax, libtpu, ...), pip fails the build
# instead of replacing it.
#
# Exception: an xprof pin in the base image is left out of the constraints.
# requirements-tpu.txt needs xprof>=2.24.4 (the first release with the XLoop
# engine), so an older base xprof is upgraded instead of failing the build.
RUN python3 -m pip list --format=freeze | grep -viE '^xprof==' \
      > /tmp/tpu-agent-suite/base-constraints.txt \
 && grep -i '^setuptools==' /tmp/tpu-agent-suite/base-constraints.txt > /tmp/tpu-agent-suite/overrides.txt \
 && (command -v uv || python3 -m pip install --no-cache-dir uv) \
 && uv pip install --system --no-cache \
      -c /tmp/tpu-agent-suite/base-constraints.txt \
      --override /tmp/tpu-agent-suite/overrides.txt \
      -r /tmp/tpu-agent-suite/requirements-tpu.txt \
      "lm-eval[api]==${LM_EVAL_VERSION}"

# Pre-populate Hugging Face datasets with a pinned revision of
# TIGER-Lab/MMLU-Pro so offline accuracy evaluations (`eval_recipe.sh`) load
# `mmlu_pro` reproducibly with zero network access. Keep HF_HOME and
# HF_HUB_CACHE unset so runtime drivers continue to place large model
# checkpoints on /dev/shm or a shared PVC.
ARG MMLU_PRO_REVISION=b189ec765aa7ed75c8acfea42df31fdae71f97be
ENV HF_DATASETS_CACHE=/opt/tpu-agent-suite/hf-datasets
RUN mkdir -p "${HF_DATASETS_CACHE}" \
 && HF_HOME=/tmp/tpu-agent-suite/hf-home \
      MMLU_PRO_REVISION="${MMLU_PRO_REVISION}" \
      TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
      python3 -c "import os, datasets; ds = datasets.load_dataset('TIGER-Lab/MMLU-Pro', revision=os.environ['MMLU_PRO_REVISION']); assert len(ds['test']) > 0 and len(ds['validation']) > 0" \
 && rm -rf /tmp/tpu-agent-suite/hf-home \
 && chmod -R a+rwX "${HF_DATASETS_CACHE}"
