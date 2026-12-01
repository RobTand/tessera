#pragma once

#include <stdint.h>

namespace tessera::rdna::a4 {

struct LaunchShape {
    int mt, splits, capacity;
    int64_t tiles;
    unsigned blocks;
};

constexpr unsigned table_bytes(int window, int table_count) {
    return unsigned(table_count) << window;
}

constexpr int blocks_per_wgp(int alu_blocks, int lds_per_cu, unsigned bytes) {
    const int lds_blocks = (2 * lds_per_cu) / bytes;
    return alu_blocks < lds_blocks ? alu_blocks : lds_blocks;
}

#ifdef __HIPCC__
#define A4_HD __attribute__((host)) __attribute__((device))
#else
#define A4_HD
#endif

A4_HD constexpr int slice_count(int64_t tiles, int capacity, int limit) {
    int splits = 1;
    while (splits <= limit / 2 && tiles * splits < capacity) splits *= 2;
    return splits;
}

struct TileRange { unsigned item, first, stride; };

// Give every item one or more adjacent blocks, including the remainder.
A4_HD constexpr TileRange tile_range(unsigned block, unsigned blocks, unsigned items) {
    unsigned per = blocks / items, extra = blocks % items, wide = (per + 1) * extra;
    bool first = block < wide;
    unsigned stride = per + first, local = first ? block : block - wide;
    return {(first ? 0 : extra) + local / stride, local % stride, stride};
}
#undef A4_HD

template<class Occupancy>
inline LaunchShape launch_shape(int rows, int routes, int experts, int p, int groups, int routed_bm,
                                bool dump, int wgps, Occupancy active_blocks_per_wgp) {
    const int row_tiles = (rows - 1) / 64 + 1;
    const int mt = dump ? 1 : routed_bm ? routed_bm / 16 : routes <= 16 ? 1 : (p == 2 || routes <= 32 ? 2 : 4);
    const int capacity = wgps * active_blocks_per_wgp(mt);
    const int bm = 16 * mt;
    const int64_t minimum = (int64_t(routes) + bm - 1) / bm;
    int active = routes < experts ? routes : experts;
    int64_t items = dump ? experts : routed_bm ? active + (routes - active) / bm : minimum;
    const int64_t tiles = items * row_tiles;
    const int max_slices = !routed_bm && routes <= 8 ? 16 : 8;
    const int limit = groups / 8 < max_slices ? groups / 8 : max_slices;
    const int splits = dump || !routes ? 1 : slice_count(minimum * row_tiles, capacity, limit);
    int64_t cap = routed_bm ? capacity : capacity / splits;
    if (cap < items) cap = items;
    return {mt, splits, capacity, tiles, unsigned(tiles < (routed_bm ? cap : 2 * cap) ? tiles : cap)};
}

}  // namespace tessera::rdna::a4
