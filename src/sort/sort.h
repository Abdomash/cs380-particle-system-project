// Sorting (key, value) pairs of uint32 by key, ascending.
//
// The optimization ladder measured by the "sort" experiment:
//
//   CpuStdSort        std::sort on the host (baseline; host data, no transfers)
//   BitonicGlobal     bitonic network, one launch per compare-exchange step
//   BitonicShared     same network, but all steps that fit in a 2048-element
//                     tile run inside one launch in shared memory
//   RadixSplit        LSD radix sort, 1 bit per pass: flag, scan, scatter (32 passes)
//   RadixBlockSmem    4 bits per pass; each block sorts its tile locally in shared
//                     memory and scatters runs of equal digits (8 passes)
//   RadixBlockWarp    same, block scans use warp shuffles instead of shared memory
//   RadixBlockCoarse  same, 4 keys per thread (thread coarsening)
//   Cub               cub::DeviceRadixSort::SortPairs, the library reference
//
// All radix variants and CUB are stable. Bitonic is not, but it breaks key ties
// by value, which gives the stable order when values are 0..n-1 (our case).
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "common/cuda_utils.h"
#include "scan/scan.h"

enum class SortAlgo {
    CpuStdSort,
    BitonicGlobal,
    BitonicShared,
    RadixSplit,
    RadixBlockSmem,
    RadixBlockWarp,
    RadixBlockCoarse,
    Cub
};

const char* sortAlgoName(SortAlgo a);
bool parseSortAlgo(const char* name, SortAlgo* out);
const std::vector<SortAlgo>& allSortAlgos();
inline bool isStable(SortAlgo a) { return a != SortAlgo::BitonicGlobal && a != SortAlgo::BitonicShared; }

// Host sort used by the CPU baseline. Ties are broken by value, which equals a
// stable sort when the values are the identity permutation (our use case).
void sortPairsCpu(uint32_t* keys, uint32_t* vals, size_t n);

class Sorter {
public:
    // Sorts d_keys/d_vals in place by bits [beginBit, endBit) of the key.
    // The bitonic sorts ignore the bit range and compare whole keys, which gives
    // the same order whenever the keys fit in the range (16-bit depth keys do).
    // radixBits (1, 2, 4 or 8) is the digit width of RadixBlockCoarse;
    // the other radix variants always use 4. CpuStdSort is not accepted here.
    void sort(SortAlgo algo, uint32_t* d_keys, uint32_t* d_vals, size_t n, int beginBit = 0, int endBit = 32,
              int radixBits = 4, cudaStream_t stream = 0);

private:
    void bitonic(bool shared, uint32_t* keys, uint32_t* vals, size_t n, cudaStream_t s);
    void radixSplit(uint32_t* keys, uint32_t* vals, size_t n, int beginBit, int endBit, cudaStream_t s);
    void radixBlock(SortAlgo variant, int radixBits, uint32_t* keys, uint32_t* vals, size_t n, int beginBit,
                    int endBit, cudaStream_t s);
    void cub(uint32_t* keys, uint32_t* vals, size_t n, int beginBit, int endBit, cudaStream_t s);

    Scanner scanner_;
    DeviceBuffer<uint32_t> altKeys_, altVals_;   // ping-pong targets
    DeviceBuffer<uint32_t> flags_, scanned_;     // radix split
    DeviceBuffer<uint32_t> counts_, offsets_;    // radix block histograms
    DeviceBuffer<uint8_t> cubTemp_;
};
