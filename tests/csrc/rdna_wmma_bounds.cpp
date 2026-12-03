#include "rdna_wmma_bounds.h"

extern "C" void rdna_wmma_bounds(std::size_t n, int k, int splits, const float* dot, const float* mass,
                                 const std::uint8_t* negative_zero, float* low, float* high) {
    for (std::size_t i = 0; i < n; ++i) {
        auto bounds = rdna_wmma_bounds_one(dot[i], mass[i], negative_zero[i], k, splits);
        low[i] = bounds.lo;
        high[i] = bounds.hi;
    }
}
