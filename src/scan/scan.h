// Exclusive prefix sum (scan) over uint32 values.
//
// Scan is the building block of radix sort: every radix pass turns per-digit
// counts into output offsets with one scan. The variants below form the
// optimization ladder measured by the "scan" experiment:
//
//   HillisSteeleGlobal  log2(n) kernel launches, O(n log n) work, global memory only
//   BlellochShared      work-efficient up/down sweep per 1024-element tile in shared memory
//   BlellochPadded      same, with padding that removes shared-memory bank conflicts
//   WarpShuffle         warp-level scan with __shfl_up_sync, one element per thread
//   WarpCoarsened       warp shuffle + 8 elements per thread, loaded coalesced via shared memory
//   Cub                 cub::DeviceScan::ExclusiveSum, the library reference
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "common/cuda_utils.h"

enum class ScanAlgo { HillisSteeleGlobal, BlellochShared, BlellochPadded, WarpShuffle, WarpCoarsened, Cub };

const char* scanAlgoName(ScanAlgo a);
const std::vector<ScanAlgo>& allScanAlgos();

void scanExclusiveCpu(const uint32_t* in, uint32_t* out, size_t n);

// Owns the temporary buffers each algorithm needs. Reuse one instance.
class Scanner {
public:
    // out may alias in.
    void exclusive(ScanAlgo algo, const uint32_t* d_in, uint32_t* d_out, size_t n, cudaStream_t stream = 0);

private:
    void hillisSteele(const uint32_t* in, uint32_t* out, size_t n, cudaStream_t s);
    template <class Launch>
    void tiled(Launch launch, size_t tile, const uint32_t* in, uint32_t* out, size_t n, int level, cudaStream_t s);

    DeviceBuffer<uint32_t> pingA_, pingB_;
    std::vector<DeviceBuffer<uint32_t>> blockSums_;  // one buffer per recursion level
    DeviceBuffer<uint8_t> cubTemp_;
};
