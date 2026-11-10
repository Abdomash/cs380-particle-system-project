// Bitonic sorting network. n is padded to a power of two with UINT32_MAX keys,
// which sort to the end and are dropped.
#include <cstring>

#include "sort/sort.h"

namespace {

// Ties are broken by value. Without that, padding (key 0xffffffff) could
// swap with real elements that have the same key and end up in the output.
__device__ __forceinline__ bool greater(uint32_t ka, uint32_t va, uint32_t kb, uint32_t vb) {
    return ka > kb || (ka == kb && va > vb);
}

__device__ __forceinline__ void compareSwap(uint32_t& ka, uint32_t& va, uint32_t& kb, uint32_t& vb, bool ascending) {
    if (greater(ka, va, kb, vb) == ascending) {
        uint32_t t = ka; ka = kb; kb = t;
        t = va; va = vb; vb = t;
    }
}

// ---------------------------------------------------------------- naive: one launch per (k, j) step
// One thread per element; the thread with the lower index of each pair does the
// exchange, so half the threads idle. Every step reads/writes global memory.
__global__ void bitonicStepGlobal(uint32_t* keys, uint32_t* vals, size_t m, size_t j, size_t k) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= m) return;
    size_t l = i ^ j;
    if (l <= i) return;
    bool ascending = (i & k) == 0;
    uint32_t ki = keys[i], kl = keys[l], vi = vals[i], vl = vals[l];
    if (greater(ki, vi, kl, vl) == ascending) {
        keys[i] = kl; keys[l] = ki;
        vals[i] = vl; vals[l] = vi;
    }
}

// ---------------------------------------------------------------- shared: all small steps in one launch
// One thread per compare-exchange pair, 2 elements per thread.
constexpr int kBitonicThreads = 1024;
constexpr int kBitonicTile = 2 * kBitonicThreads;

// Full sort of each tile (k = 2 .. tile), alternating directions by global index.
__global__ void bitonicSortTileShared(uint32_t* keys, uint32_t* vals, int tile) {
    __shared__ uint32_t sk[kBitonicTile], sv[kBitonicTile];
    const int t = threadIdx.x;
    const size_t base = blockIdx.x * (size_t)tile;
    sk[t] = keys[base + t]; sv[t] = vals[base + t];
    sk[t + tile / 2] = keys[base + t + tile / 2]; sv[t + tile / 2] = vals[base + t + tile / 2];
    for (int k = 2; k <= tile; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            __syncthreads();
            int i = 2 * j * (t / j) + (t % j);
            bool ascending = ((base + i) & k) == 0;
            compareSwap(sk[i], sv[i], sk[i + j], sv[i + j], ascending);
        }
    }
    __syncthreads();
    keys[base + t] = sk[t]; vals[base + t] = sv[t];
    keys[base + t + tile / 2] = sk[t + tile / 2]; vals[base + t + tile / 2] = sv[t + tile / 2];
}

// Steps j = tile/2 .. 1 of a merge of size k > tile.
__global__ void bitonicMergeTileShared(uint32_t* keys, uint32_t* vals, int tile, size_t k) {
    __shared__ uint32_t sk[kBitonicTile], sv[kBitonicTile];
    const int t = threadIdx.x;
    const size_t base = blockIdx.x * (size_t)tile;
    sk[t] = keys[base + t]; sv[t] = vals[base + t];
    sk[t + tile / 2] = keys[base + t + tile / 2]; sv[t + tile / 2] = vals[base + t + tile / 2];
    const bool ascending = (base & k) == 0;  // the whole tile lies in one k-block
    for (int j = tile >> 1; j > 0; j >>= 1) {
        __syncthreads();
        int i = 2 * j * (t / j) + (t % j);
        compareSwap(sk[i], sv[i], sk[i + j], sv[i + j], ascending);
    }
    __syncthreads();
    keys[base + t] = sk[t]; vals[base + t] = sv[t];
    keys[base + t + tile / 2] = sk[t + tile / 2]; vals[base + t + tile / 2] = sv[t + tile / 2];
}

__global__ void fillPadding(uint32_t* keys, uint32_t* vals, size_t from, size_t to) {
    size_t i = from + blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < to) { keys[i] = 0xffffffffu; vals[i] = 0xffffffffu; }
}

}  // namespace

void Sorter::bitonic(bool shared, uint32_t* keys, uint32_t* vals, size_t n, cudaStream_t s) {
    size_t m = 1;
    while (m < n) m <<= 1;
    altKeys_.resize(m);
    altVals_.resize(m);
    uint32_t* k = altKeys_.get();
    uint32_t* v = altVals_.get();
    CUDA_CHECK(cudaMemcpyAsync(k, keys, n * 4, cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(v, vals, n * 4, cudaMemcpyDeviceToDevice, s));
    if (m > n) fillPadding<<<divUp(m - n, 256), 256, 0, s>>>(k, v, n, m);

    if (!shared || m < 2) {
        for (size_t kk = 2; kk <= m; kk <<= 1)
            for (size_t j = kk >> 1; j > 0; j >>= 1)
                bitonicStepGlobal<<<divUp(m, 256), 256, 0, s>>>(k, v, m, j, kk);
    } else {
        const int tile = (int)(m < (size_t)kBitonicTile ? m : kBitonicTile);
        const unsigned blocks = (unsigned)(m / tile);
        bitonicSortTileShared<<<blocks, tile / 2, 0, s>>>(k, v, tile);
        for (size_t kk = 2 * (size_t)tile; kk <= m; kk <<= 1) {
            for (size_t j = kk >> 1; j >= (size_t)tile; j >>= 1)
                bitonicStepGlobal<<<divUp(m, 256), 256, 0, s>>>(k, v, m, j, kk);
            bitonicMergeTileShared<<<blocks, tile / 2, 0, s>>>(k, v, tile, kk);
        }
    }
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaMemcpyAsync(keys, k, n * 4, cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(vals, v, n * 4, cudaMemcpyDeviceToDevice, s));
}
