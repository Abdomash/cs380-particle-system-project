// LSD radix sort with multi-bit digits and block-local sorting
// (Satish, Harris & Garland, "Designing efficient sorting algorithms for
// manycore GPUs", 2009). Each pass over a Bits-wide digit:
//
//   1. localSort: each block loads a tile into shared memory and sorts it by
//      the digit with Bits stable 1-bit splits. It writes the sorted tile and
//      a per-tile digit histogram, stored digit-major: counts[d * blocks + b].
//   2. scan(counts) gives every (digit, tile) its global output offset,
//      because digit-major order lists all tiles of digit 0 first, and so on.
//   3. scatter: each element goes to offset[digit, tile] + its rank among the
//      tile's elements of that digit. Equal digits sit next to each other in
//      the locally sorted tile, so writes land in contiguous runs.
//
// Compared to the 1-bit split this cuts global passes from 32 to 32/Bits and
// makes the scatter mostly coalesced. The template knobs are the ladder steps:
//   Warp   block scan with warp shuffles (true) or a shared-memory Hillis-Steele (false)
//   Items  keys per thread (thread coarsening)
#include <utility>

#include "scan/block_scan.cuh"
#include "sort/sort.h"

namespace {

constexpr int kRadixThreads = 256;

template <bool Warp>
__device__ __forceinline__ uint32_t blockScan(uint32_t x, uint32_t* total) {
    if constexpr (Warp) return blockExclusiveScanWarp<kRadixThreads>(x, total);
    else return blockExclusiveScanSmem<kRadixThreads>(x, total);
}

template <int Bits, int Items, bool Warp>
__global__ void __launch_bounds__(kRadixThreads)
radixLocalSortKernel(const uint32_t* __restrict__ keysIn, const uint32_t* __restrict__ valsIn,
                     uint32_t* __restrict__ keysTmp, uint32_t* __restrict__ valsTmp,
                     uint32_t* __restrict__ counts, size_t n, int shift, int passBits, unsigned numBlocks) {
    constexpr int kTile = kRadixThreads * Items;
    constexpr int kRadix = 1 << Bits;
    __shared__ uint32_t sk[kTile], sv[kTile];
    __shared__ uint32_t hist[kRadix];

    const int t = threadIdx.x;
    const size_t base = blockIdx.x * (size_t)kTile;
    const int valid = (int)min((size_t)kTile, n - base);

    // Coalesced (striped) load. Padding keys are all ones: they have the
    // largest digit in every pass and, being last, stay at the tile's end.
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        int idx = j * kRadixThreads + t;
        sk[idx] = idx < valid ? keysIn[base + idx] : 0xffffffffu;
        sv[idx] = idx < valid ? valsIn[base + idx] : 0u;
    }
    __syncthreads();

    // Blocked arrangement: thread t owns positions t*Items .. t*Items+Items-1.
    uint32_t k[Items], v[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        k[j] = sk[t * Items + j];
        v[j] = sv[t * Items + j];
    }

    for (int b = 0; b < passBits; ++b) {
        const int bit = shift + b;
        uint32_t zeros = 0;
#pragma unroll
        for (int j = 0; j < Items; ++j) zeros += ((k[j] >> bit) & 1u) ^ 1u;
        uint32_t totalZeros;
        uint32_t zerosBefore = blockScan<Warp>(zeros, &totalZeros);  // synchronizes the block
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const int pos = t * Items + j;
            const bool one = (k[j] >> bit) & 1u;
            const int rank = one ? (int)totalZeros + pos - (int)zerosBefore : (int)zerosBefore;
            zerosBefore += one ? 0u : 1u;
            sk[rank] = k[j];
            sv[rank] = v[j];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            k[j] = sk[t * Items + j];
            v[j] = sv[t * Items + j];
        }
    }

    const uint32_t mask = (1u << passBits) - 1u;
    for (int d = t; d < kRadix; d += kRadixThreads) hist[d] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (t * Items + j < valid) atomicAdd(&hist[(k[j] >> shift) & mask], 1u);
    __syncthreads();
    for (int d = t; d < kRadix; d += kRadixThreads) counts[d * numBlocks + blockIdx.x] = hist[d];

#pragma unroll
    for (int j = 0; j < Items; ++j) {
        int idx = j * kRadixThreads + t;
        if (idx < valid) {
            keysTmp[base + idx] = sk[idx];
            valsTmp[base + idx] = sv[idx];
        }
    }
}

template <int Bits, int Items, bool Warp>
__global__ void __launch_bounds__(kRadixThreads)
radixScatterKernel(const uint32_t* __restrict__ keysTmp, const uint32_t* __restrict__ valsTmp,
                   uint32_t* __restrict__ keysOut, uint32_t* __restrict__ valsOut,
                   const uint32_t* __restrict__ counts, const uint32_t* __restrict__ offsets, size_t n,
                   int shift, int passBits, unsigned numBlocks) {
    constexpr int kTile = kRadixThreads * Items;
    constexpr int kRadix = 1 << Bits;
    __shared__ uint32_t localStart[kRadix], globalStart[kRadix];

    const int t = threadIdx.x;
    const size_t base = blockIdx.x * (size_t)kTile;
    const int valid = (int)min((size_t)kTile, n - base);

    // Where each digit's run starts inside the locally sorted tile.
    for (int d0 = 0; d0 < kRadix; d0 += kRadixThreads) {
        const int d = d0 + t;
        uint32_t c = d < kRadix ? counts[d * numBlocks + blockIdx.x] : 0;
        uint32_t total;
        uint32_t prefix = blockScan<Warp>(c, &total);
        if (d < kRadix) {
            localStart[d] = prefix;
            globalStart[d] = offsets[d * numBlocks + blockIdx.x];
        }
    }
    __syncthreads();

    const uint32_t mask = (1u << passBits) - 1u;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        int idx = j * kRadixThreads + t;
        if (idx < valid) {
            uint32_t key = keysTmp[base + idx];
            uint32_t d = (key >> shift) & mask;
            size_t dst = globalStart[d] + (idx - localStart[d]);
            keysOut[dst] = key;
            valsOut[dst] = valsTmp[base + idx];
        }
    }
}

template <int Bits, int Items, bool Warp>
void radixBlockImpl(Scanner& scanner, uint32_t* keys, uint32_t* vals, uint32_t* altKeys, uint32_t* altVals,
                    DeviceBuffer<uint32_t>& counts, DeviceBuffer<uint32_t>& offsets, size_t n, int beginBit,
                    int endBit, cudaStream_t s) {
    constexpr int kTile = kRadixThreads * Items;
    const unsigned blocks = divUp(n, kTile);
    const size_t tableSize = (size_t(1) << Bits) * blocks;
    counts.resize(tableSize);
    offsets.resize(tableSize);

    // Keys/values bounce between the caller's buffers and the alt buffers.
    // Each pass reads `in`, writes the locally sorted tiles to `out`, then
    // scatters back from `out` into `in`, so the result always ends in place.
    for (int shift = beginBit; shift < endBit; shift += Bits) {
        const int passBits = endBit - shift < Bits ? endBit - shift : Bits;
        radixLocalSortKernel<Bits, Items, Warp><<<blocks, kRadixThreads, 0, s>>>(
            keys, vals, altKeys, altVals, counts.get(), n, shift, passBits, blocks);
        scanner.exclusive(ScanAlgo::WarpCoarsened, counts.get(), offsets.get(), tableSize, s);
        radixScatterKernel<Bits, Items, Warp><<<blocks, kRadixThreads, 0, s>>>(
            altKeys, altVals, keys, vals, counts.get(), offsets.get(), n, shift, passBits, blocks);
    }
    CUDA_CHECK_LAST();
}

}  // namespace

void Sorter::radixBlock(SortAlgo variant, int radixBits, uint32_t* keys, uint32_t* vals, size_t n, int beginBit,
                        int endBit, cudaStream_t s) {
    altKeys_.resize(n);
    altVals_.resize(n);
    uint32_t* ak = altKeys_.get();
    uint32_t* av = altVals_.get();
    switch (variant) {
        case SortAlgo::RadixBlockSmem:
            radixBlockImpl<4, 1, false>(scanner_, keys, vals, ak, av, counts_, offsets_, n, beginBit, endBit, s);
            break;
        case SortAlgo::RadixBlockWarp:
            radixBlockImpl<4, 1, true>(scanner_, keys, vals, ak, av, counts_, offsets_, n, beginBit, endBit, s);
            break;
        case SortAlgo::RadixBlockCoarse:
            switch (radixBits) {
                case 1: radixBlockImpl<1, 4, true>(scanner_, keys, vals, ak, av, counts_, offsets_, n, beginBit, endBit, s); break;
                case 2: radixBlockImpl<2, 4, true>(scanner_, keys, vals, ak, av, counts_, offsets_, n, beginBit, endBit, s); break;
                case 4: radixBlockImpl<4, 4, true>(scanner_, keys, vals, ak, av, counts_, offsets_, n, beginBit, endBit, s); break;
                case 8: radixBlockImpl<8, 4, true>(scanner_, keys, vals, ak, av, counts_, offsets_, n, beginBit, endBit, s); break;
                default: std::fprintf(stderr, "radixBits must be 1, 2, 4 or 8\n"); std::exit(1);
            }
            break;
        default:
            break;
    }
}
