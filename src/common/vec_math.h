// float3/float4 helpers usable from both host and device code, so the CPU
// reference and the CUDA kernels run the exact same particle update.
#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

#define HD __host__ __device__ __forceinline__

HD float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
HD float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
HD float3 operator*(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
HD float3 operator*(float s, float3 a) { return a * s; }
HD float3& operator+=(float3& a, float3 b) { a = a + b; return a; }
HD float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
HD float3 cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
HD float3 xyz(float4 v) { return make_float3(v.x, v.y, v.z); }
HD float clampf(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }

// 1/sqrt(x). The fast path uses the hardware approximation (MUFU.RSQ) on the
// GPU; the host has no such instruction, so both paths are exact there.
template <bool Fast>
HD float invSqrt(float x) {
#ifdef __CUDA_ARCH__
    if (Fast) return rsqrtf(x);
#endif
    return 1.0f / sqrtf(x);
}

HD uint32_t floatBits(float f) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(f);
#else
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return u;
#endif
}

// Stateless integer hash (lowbias32). Same results on host and device.
HD uint32_t hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Uniform float in [0, 1). Advances the state.
HD float rand01(uint32_t& state) {
    state = hash32(state);
    return static_cast<float>(state >> 8) * (1.0f / 16777216.0f);
}
