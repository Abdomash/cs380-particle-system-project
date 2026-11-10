#include "scan/scan.h"

#include <cub/cub.cuh>
#include <utility>

#include "scan/block_scan.cuh"

const char* scanAlgoName(ScanAlgo a) {
    switch (a) {
        case ScanAlgo::HillisSteeleGlobal: return "hillis_steele";
        case ScanAlgo::BlellochShared: return "blelloch";
        case ScanAlgo::BlellochPadded: return "blelloch_padded";
        case ScanAlgo::WarpShuffle: return "warp_shuffle";
        case ScanAlgo::WarpCoarsened: return "warp_coarsened";
        case ScanAlgo::Cub: return "cub";
    }
    return "?";
}

const std::vector<ScanAlgo>& allScanAlgos() {
    static const std::vector<ScanAlgo> v = {ScanAlgo::HillisSteeleGlobal, ScanAlgo::BlellochShared,
                                            ScanAlgo::BlellochPadded,     ScanAlgo::WarpShuffle,
                                            ScanAlgo::WarpCoarsened,      ScanAlgo::Cub};
    return v;
}

void scanExclusiveCpu(const uint32_t* in, uint32_t* out, size_t n) {
    uint32_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t v = in[i];
        out[i] = sum;
        sum += v;
    }
}

namespace {

// ---------------------------------------------------------------- step 1: Hillis-Steele, global memory
// One launch per offset. Each launch reads and writes the whole array.

__global__ void shiftRightKernel(const uint32_t* in, uint32_t* out, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) out[i] = i > 0 ? in[i - 1] : 0;
}

__global__ void hillisSteeleStepKernel(const uint32_t* in, uint32_t* out, size_t n, size_t offset) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) out[i] = i >= offset ? in[i] + in[i - offset] : in[i];
}

// ---------------------------------------------------------------- step 2/3: Blelloch in shared memory
// 512 threads scan a 1024-element tile with an up-sweep (reduce) and a
// down-sweep. With Pad, index i is stored at i + i/32 so the strided accesses
// of the deeper tree levels fall into different banks.

constexpr int kBlellochThreads = 512;
constexpr int kBlellochTile = 2 * kBlellochThreads;

template <bool Pad>
__device__ __forceinline__ int padIndex(int i) {
    return Pad ? i + (i >> 5) : i;
}

template <bool Pad>
__global__ void blellochKernel(const uint32_t* in, uint32_t* out, uint32_t* blockSums, size_t n) {
    __shared__ uint32_t s[kBlellochTile + (Pad ? kBlellochTile / 32 : 0)];
    const int t = threadIdx.x;
    const size_t base = blockIdx.x * (size_t)kBlellochTile;
    const int a = t, b = t + kBlellochThreads;
    s[padIndex<Pad>(a)] = base + a < n ? in[base + a] : 0;
    s[padIndex<Pad>(b)] = base + b < n ? in[base + b] : 0;

    int offset = 1;
    for (int d = kBlellochTile >> 1; d > 0; d >>= 1) {  // up-sweep
        __syncthreads();
        if (t < d) {
            int ai = offset * (2 * t + 1) - 1;
            int bi = offset * (2 * t + 2) - 1;
            s[padIndex<Pad>(bi)] += s[padIndex<Pad>(ai)];
        }
        offset <<= 1;
    }
    if (t == 0) {
        int last = padIndex<Pad>(kBlellochTile - 1);
        if (blockSums) blockSums[blockIdx.x] = s[last];
        s[last] = 0;
    }
    for (int d = 1; d < kBlellochTile; d <<= 1) {  // down-sweep
        offset >>= 1;
        __syncthreads();
        if (t < d) {
            int ai = padIndex<Pad>(offset * (2 * t + 1) - 1);
            int bi = padIndex<Pad>(offset * (2 * t + 2) - 1);
            uint32_t tmp = s[ai];
            s[ai] = s[bi];
            s[bi] += tmp;
        }
    }
    __syncthreads();
    if (base + a < n) out[base + a] = s[padIndex<Pad>(a)];
    if (base + b < n) out[base + b] = s[padIndex<Pad>(b)];
}

// ---------------------------------------------------------------- step 4: warp shuffle, 1 element/thread

constexpr int kWarpThreads = 256;

__global__ void warpScanKernel(const uint32_t* in, uint32_t* out, uint32_t* blockSums, size_t n) {
    const size_t i = blockIdx.x * (size_t)kWarpThreads + threadIdx.x;
    uint32_t x = i < n ? in[i] : 0;
    uint32_t total;
    uint32_t prefix = blockExclusiveScanWarp<kWarpThreads>(x, &total);
    if (i < n) out[i] = prefix;
    if (blockSums && threadIdx.x == 0) blockSums[blockIdx.x] = total;
}

// ---------------------------------------------------------------- step 5: warp shuffle + thread coarsening
// Each thread owns 8 consecutive elements: a sequential scan in registers,
// then one block scan over the per-thread totals. Global loads/stores are
// striped (coalesced) and go through shared memory; the shared array is padded
// because the blocked reads stride by 8 words.

constexpr int kCoarseThreads = 256;
constexpr int kCoarseItems = 8;
constexpr int kCoarseTile = kCoarseThreads * kCoarseItems;

__device__ __forceinline__ int coarsePad(int i) { return i + (i >> 5); }

__global__ void warpCoarsenedKernel(const uint32_t* in, uint32_t* out, uint32_t* blockSums, size_t n) {
    __shared__ uint32_t s[kCoarseTile + kCoarseTile / 32];
    const int t = threadIdx.x;
    const size_t base = blockIdx.x * (size_t)kCoarseTile;

#pragma unroll
    for (int j = 0; j < kCoarseItems; ++j) {
        int idx = j * kCoarseThreads + t;
        s[coarsePad(idx)] = base + idx < n ? in[base + idx] : 0;
    }
    __syncthreads();

    uint32_t items[kCoarseItems];
    uint32_t sum = 0;
#pragma unroll
    for (int j = 0; j < kCoarseItems; ++j) {
        items[j] = s[coarsePad(t * kCoarseItems + j)];
        sum += items[j];
    }
    uint32_t total;
    uint32_t running = blockExclusiveScanWarp<kCoarseThreads>(sum, &total);
#pragma unroll
    for (int j = 0; j < kCoarseItems; ++j) {
        uint32_t v = items[j];
        s[coarsePad(t * kCoarseItems + j)] = running;
        running += v;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kCoarseItems; ++j) {
        int idx = j * kCoarseThreads + t;
        if (base + idx < n) out[base + idx] = s[coarsePad(idx)];
    }
    if (blockSums && t == 0) blockSums[blockIdx.x] = total;
}

// Adds the scanned block sums back onto each tile.
__global__ void addBlockSumsKernel(uint32_t* out, const uint32_t* blockSums, size_t n, size_t tile) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) out[i] += blockSums[i / tile];
}

}  // namespace

void Scanner::hillisSteele(const uint32_t* in, uint32_t* out, size_t n, cudaStream_t s) {
    pingA_.resize(n);
    pingB_.resize(n);
    const int threads = 256;
    uint32_t* src = pingA_.get();
    uint32_t* dst = pingB_.get();
    shiftRightKernel<<<divUp(n, threads), threads, 0, s>>>(in, src, n);
    for (size_t offset = 1; offset < n; offset <<= 1) {
        hillisSteeleStepKernel<<<divUp(n, threads), threads, 0, s>>>(src, dst, n, offset);
        std::swap(src, dst);
    }
    CUDA_CHECK(cudaMemcpyAsync(out, src, n * sizeof(uint32_t), cudaMemcpyDeviceToDevice, s));
}

// Scan each tile, scan the tile totals recursively, add them back.
template <class Launch>
void Scanner::tiled(Launch launch, size_t tile, const uint32_t* in, uint32_t* out, size_t n, int level,
                    cudaStream_t s) {
    const unsigned blocks = divUp(n, tile);
    if (blocks == 1) {
        launch(blocks, in, out, nullptr, n);
        return;
    }
    if ((int)blockSums_.size() <= level) blockSums_.resize(level + 1);
    blockSums_[level].resize(blocks);
    uint32_t* sums = blockSums_[level].get();
    launch(blocks, in, out, sums, n);
    tiled(launch, tile, sums, sums, blocks, level + 1, s);
    addBlockSumsKernel<<<divUp(n, 256), 256, 0, s>>>(out, sums, n, tile);
}

void Scanner::exclusive(ScanAlgo algo, const uint32_t* in, uint32_t* out, size_t n, cudaStream_t s) {
    if (n == 0) return;
    switch (algo) {
        case ScanAlgo::HillisSteeleGlobal:
            hillisSteele(in, out, n, s);
            break;
        case ScanAlgo::BlellochShared:
            tiled([s](unsigned b, const uint32_t* i, uint32_t* o, uint32_t* sums, size_t m) {
                blellochKernel<false><<<b, kBlellochThreads, 0, s>>>(i, o, sums, m);
            }, kBlellochTile, in, out, n, 0, s);
            break;
        case ScanAlgo::BlellochPadded:
            tiled([s](unsigned b, const uint32_t* i, uint32_t* o, uint32_t* sums, size_t m) {
                blellochKernel<true><<<b, kBlellochThreads, 0, s>>>(i, o, sums, m);
            }, kBlellochTile, in, out, n, 0, s);
            break;
        case ScanAlgo::WarpShuffle:
            tiled([s](unsigned b, const uint32_t* i, uint32_t* o, uint32_t* sums, size_t m) {
                warpScanKernel<<<b, kWarpThreads, 0, s>>>(i, o, sums, m);
            }, kWarpThreads, in, out, n, 0, s);
            break;
        case ScanAlgo::WarpCoarsened:
            tiled([s](unsigned b, const uint32_t* i, uint32_t* o, uint32_t* sums, size_t m) {
                warpCoarsenedKernel<<<b, kCoarseThreads, 0, s>>>(i, o, sums, m);
            }, kCoarseTile, in, out, n, 0, s);
            break;
        case ScanAlgo::Cub: {
            size_t bytes = 0;
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, in, out, n, s));
            cubTemp_.resize(bytes);
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(cubTemp_.get(), bytes, in, out, n, s));
            break;
        }
    }
    CUDA_CHECK_LAST();
}
