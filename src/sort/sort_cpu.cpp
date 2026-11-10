#include <algorithm>
#include <vector>

#include "sort/sort.h"

void sortPairsCpu(uint32_t* keys, uint32_t* vals, size_t n) {
    std::vector<uint64_t> packed(n);
    for (size_t i = 0; i < n; ++i) packed[i] = (uint64_t(keys[i]) << 32) | vals[i];
    std::sort(packed.begin(), packed.end());
    for (size_t i = 0; i < n; ++i) {
        keys[i] = uint32_t(packed[i] >> 32);
        vals[i] = uint32_t(packed[i]);
    }
}
