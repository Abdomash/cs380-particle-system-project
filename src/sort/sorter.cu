#include <cstring>

#include "sort/sort.h"

const char* sortAlgoName(SortAlgo a) {
    switch (a) {
        case SortAlgo::CpuStdSort: return "cpu_std_sort";
        case SortAlgo::BitonicGlobal: return "bitonic_global";
        case SortAlgo::BitonicShared: return "bitonic_shared";
        case SortAlgo::RadixSplit: return "radix_split";
        case SortAlgo::RadixBlockSmem: return "radix_block_smem";
        case SortAlgo::RadixBlockWarp: return "radix_block_warp";
        case SortAlgo::RadixBlockCoarse: return "radix_block_coarse";
        case SortAlgo::Cub: return "cub";
    }
    return "?";
}

const std::vector<SortAlgo>& allSortAlgos() {
    static const std::vector<SortAlgo> v = {SortAlgo::CpuStdSort,     SortAlgo::BitonicGlobal,
                                            SortAlgo::BitonicShared,  SortAlgo::RadixSplit,
                                            SortAlgo::RadixBlockSmem, SortAlgo::RadixBlockWarp,
                                            SortAlgo::RadixBlockCoarse, SortAlgo::Cub};
    return v;
}

bool parseSortAlgo(const char* name, SortAlgo* out) {
    for (SortAlgo a : allSortAlgos())
        if (std::strcmp(name, sortAlgoName(a)) == 0) {
            *out = a;
            return true;
        }
    return false;
}

void Sorter::sort(SortAlgo algo, uint32_t* keys, uint32_t* vals, size_t n, int beginBit, int endBit, int radixBits,
                  cudaStream_t s) {
    if (n <= 1) return;
    switch (algo) {
        case SortAlgo::CpuStdSort:
            std::fprintf(stderr, "Sorter::sort: use sortPairsCpu for the CPU baseline\n");
            std::exit(1);
        case SortAlgo::BitonicGlobal: bitonic(false, keys, vals, n, s); break;
        case SortAlgo::BitonicShared: bitonic(true, keys, vals, n, s); break;
        case SortAlgo::RadixSplit: radixSplit(keys, vals, n, beginBit, endBit, s); break;
        case SortAlgo::RadixBlockSmem:
        case SortAlgo::RadixBlockWarp:
        case SortAlgo::RadixBlockCoarse: radixBlock(algo, radixBits, keys, vals, n, beginBit, endBit, s); break;
        case SortAlgo::Cub: cub(keys, vals, n, beginBit, endBit, s); break;
    }
}
