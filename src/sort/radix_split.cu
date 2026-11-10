// LSD radix sort, one bit per pass (GPU Gems 3, ch. 39). Each pass:
//   flags[i]   = 1 if bit is 0
//   scanned    = exclusive_scan(flags)
//   zeros go to scanned[i]; ones go after all zeros, in order.
// Simple and stable, but every pass streams keys, values, flags and the scan
// through global memory, 32 times for 32-bit keys.
#include <utility>

#include "sort/sort.h"

namespace {

__global__ void splitFlagsKernel(const uint32_t* keys, uint32_t* flags, size_t n, int bit) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) flags[i] = ((keys[i] >> bit) & 1u) ^ 1u;
}

__global__ void splitScatterKernel(const uint32_t* keysIn, const uint32_t* valsIn, uint32_t* keysOut,
                                   uint32_t* valsOut, const uint32_t* flags, const uint32_t* scanned, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t totalZeros = scanned[n - 1] + flags[n - 1];
    const uint32_t zerosBefore = scanned[i];
    size_t dst = flags[i] ? zerosBefore : totalZeros + (i - zerosBefore);
    keysOut[dst] = keysIn[i];
    valsOut[dst] = valsIn[i];
}

}  // namespace

void Sorter::radixSplit(uint32_t* keys, uint32_t* vals, size_t n, int beginBit, int endBit, cudaStream_t s) {
    altKeys_.resize(n);
    altVals_.resize(n);
    flags_.resize(n);
    scanned_.resize(n);
    uint32_t *kIn = keys, *vIn = vals, *kOut = altKeys_.get(), *vOut = altVals_.get();
    const unsigned blocks = divUp(n, 256);
    for (int bit = beginBit; bit < endBit; ++bit) {
        splitFlagsKernel<<<blocks, 256, 0, s>>>(kIn, flags_.get(), n, bit);
        scanner_.exclusive(ScanAlgo::WarpCoarsened, flags_.get(), scanned_.get(), n, s);
        splitScatterKernel<<<blocks, 256, 0, s>>>(kIn, vIn, kOut, vOut, flags_.get(), scanned_.get(), n);
        std::swap(kIn, kOut);
        std::swap(vIn, vOut);
    }
    CUDA_CHECK_LAST();
    if (kIn != keys) {
        CUDA_CHECK(cudaMemcpyAsync(keys, kIn, n * 4, cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(vals, vIn, n * 4, cudaMemcpyDeviceToDevice, s));
    }
}
