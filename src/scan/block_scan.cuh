// Block-wide exclusive scan built from warp shuffles. Shared by the scan
// kernels and the radix sort's local split.
#pragma once
#include <cstdint>

constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ uint32_t warpInclusiveScan(uint32_t x) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        uint32_t y = __shfl_up_sync(kFullMask, x, offset);
        if (lane >= offset) x += y;
    }
    return x;
}

// Every thread of the block must call this. Returns the exclusive prefix of x
// over the block, and writes the block total to *total.
template <int Threads>
__device__ __forceinline__ uint32_t blockExclusiveScanWarp(uint32_t x, uint32_t* total) {
    static_assert(Threads % 32 == 0 && Threads <= 1024, "block size");
    constexpr int kWarps = Threads / 32;
    __shared__ uint32_t warpSums[kWarps];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    uint32_t inclusive = warpInclusiveScan(x);
    __syncthreads();  // warpSums may still be read by a previous call
    if (lane == 31) warpSums[warp] = inclusive;
    __syncthreads();
    if (warp == 0) {
        uint32_t s = lane < kWarps ? warpSums[lane] : 0;
        s = warpInclusiveScan(s);
        if (lane < kWarps) warpSums[lane] = s;
    }
    __syncthreads();
    *total = warpSums[kWarps - 1];
    uint32_t warpPrefix = warp > 0 ? warpSums[warp - 1] : 0;
    return warpPrefix + inclusive - x;
}

// Same contract, implemented with a Hillis-Steele scan over shared memory
// (no warp intrinsics). Used as the "before" step in the radix sort ladder.
template <int Threads>
__device__ __forceinline__ uint32_t blockExclusiveScanSmem(uint32_t x, uint32_t* total) {
    __shared__ uint32_t buf[2][Threads];
    const int t = threadIdx.x;
    int cur = 0;
    __syncthreads();
    buf[cur][t] = x;
    __syncthreads();
    for (int offset = 1; offset < Threads; offset <<= 1) {
        uint32_t v = buf[cur][t];
        if (t >= offset) v += buf[cur][t - offset];
        buf[cur ^ 1][t] = v;
        cur ^= 1;
        __syncthreads();
    }
    *total = buf[cur][Threads - 1];
    return buf[cur][t] - x;
}
