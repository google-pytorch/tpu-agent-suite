// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// A CUDA attention kernel: the only implementation in this workspace.
#include <cuda_fp16.h>

__global__ void attention_fwd(const half *q, const half *k, const half *v,
                              half *out, int seq_len, int head_dim,
                              float scale) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= seq_len)
    return;
  float max_score = -1e30f, denom = 0.f;
  float acc[128] = {0.f};
  for (int j = 0; j < seq_len; ++j) {
    float s = 0.f;
    for (int d = 0; d < head_dim; ++d)
      s += __half2float(q[row * head_dim + d]) *
           __half2float(k[j * head_dim + d]);
    s *= scale;
    float new_max = fmaxf(max_score, s);
    float corr = __expf(max_score - new_max);
    float p = __expf(s - new_max);
    denom = denom * corr + p;
    for (int d = 0; d < head_dim; ++d)
      acc[d] = acc[d] * corr + p * __half2float(v[j * head_dim + d]);
    max_score = new_max;
  }
  for (int d = 0; d < head_dim; ++d)
    out[row * head_dim + d] = __float2half(acc[d] / denom);
}
