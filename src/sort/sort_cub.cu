#include <cub/cub.cuh>

#include "sort/sort.h"

void Sorter::cub(uint32_t* keys, uint32_t* vals, size_t n, int beginBit, int endBit, cudaStream_t s) {
    altKeys_.resize(n);
    altVals_.resize(n);
    cub::DoubleBuffer<uint32_t> k(keys, altKeys_.get());
    cub::DoubleBuffer<uint32_t> v(vals, altVals_.get());
    size_t bytes = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, k, v, (int)n, beginBit, endBit, s));
    cubTemp_.resize(bytes);
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(cubTemp_.get(), bytes, k, v, (int)n, beginBit, endBit, s));
    if (k.Current() != keys) {
        CUDA_CHECK(cudaMemcpyAsync(keys, k.Current(), n * 4, cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(vals, v.Current(), n * 4, cudaMemcpyDeviceToDevice, s));
    }
}
