#include "sort/keys.h"

#include "common/cuda_utils.h"

namespace {
__global__ void keysKernel(const float4* __restrict__ pos, int n, KeyParams kp, uint32_t* keys, uint32_t* idx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    keys[i] = depthKey(xyz(pos[i]), kp);
    idx[i] = i;
}
}  // namespace

void computeKeysGpu(const float4* d_pos, int n, const KeyParams& kp, uint32_t* d_keys, uint32_t* d_idx,
                    cudaStream_t s) {
    if (n == 0) return;
    keysKernel<<<divUp(n, 256), 256, 0, s>>>(d_pos, n, kp, d_keys, d_idx);
    CUDA_CHECK_LAST();
}

void computeKeysCpu(const float4* pos, int n, const KeyParams& kp, uint32_t* keys, uint32_t* idx) {
    for (int i = 0; i < n; ++i) {
        keys[i] = depthKey(xyz(pos[i]), kp);
        idx[i] = i;
    }
}
