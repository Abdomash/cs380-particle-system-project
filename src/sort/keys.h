// Depth keys for back-to-front sorting.
//
// Alpha blending ("over") is order dependent, so particles must be drawn from
// farthest to nearest. We sort (key, index) pairs ascending, so the key must
// decrease as depth increases.
//
//   32-bit key: ~sortable(depth). Exact float order; radix sort needs 32 bits.
//   16-bit key: depth quantized over [near, far]. Half the radix passes; ties
//               within one quantization step keep their previous order.
#pragma once
#include <cstdint>

#include "common/vec_math.h"

struct KeyParams {
    float3 camPos;
    float3 camForward;  // unit vector
    float nearDepth;    // only used by 16-bit keys
    float farDepth;
    int bits;  // 32 or 16
};

// Maps float bits to uint32 so that unsigned order equals float order.
HD uint32_t floatToSortable(float f) {
    uint32_t u = floatBits(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// nvcc contracts a*b+c into fused multiply-adds and MSVC does not, which
// changes the last bit. The _rn intrinsics forbid contraction, so CPU and GPU
// keys are bit-identical and tests can compare them exactly.
HD float mulRn(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}
HD float addRn(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

HD float viewDepth(float3 p, const KeyParams& kp) {
    float dx = addRn(p.x, -kp.camPos.x), dy = addRn(p.y, -kp.camPos.y), dz = addRn(p.z, -kp.camPos.z);
    return addRn(addRn(mulRn(dx, kp.camForward.x), mulRn(dy, kp.camForward.y)), mulRn(dz, kp.camForward.z));
}

HD uint32_t depthKey(float3 p, const KeyParams& kp) {
    float depth = viewDepth(p, kp);
    if (kp.bits == 32) return ~floatToSortable(depth);
    float t = clampf((depth - kp.nearDepth) / (kp.farDepth - kp.nearDepth), 0.f, 1.f);
    return 65535u - static_cast<uint32_t>(addRn(mulRn(t, 65535.f), 0.5f));
}

// keys[i] = depthKey(pos[i]); idx[i] = i.
void computeKeysGpu(const float4* d_pos, int n, const KeyParams& kp, uint32_t* d_keys, uint32_t* d_idx,
                    cudaStream_t s = 0);
void computeKeysCpu(const float4* pos, int n, const KeyParams& kp, uint32_t* keys, uint32_t* idx);
