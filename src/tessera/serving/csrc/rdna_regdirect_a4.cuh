#pragma once

#include <stdint.h>

namespace tessera::rdna::a4 {

struct LaunchShape {
    int mt, splits, capacity;
    int64_t tiles;
    unsigned blocks;
    bool scale_table = false;
};

constexpr unsigned table_bytes(int window, int table_count) {
    return unsigned(table_count) << window;
}

constexpr int blocks_per_wgp(int alu_blocks, int lds_per_cu, unsigned bytes) {
    const int lds_blocks = (2 * lds_per_cu) / bytes;
    return alu_blocks < lds_blocks ? alu_blocks : lds_blocks;
}

constexpr bool can_stage_scales(int window) { return window <= 12; }

constexpr unsigned scale_table_bytes = 256 * sizeof(uint16_t);

constexpr bool fits_scale_table(int alu, int cu_lds, unsigned bytes) {
    return blocks_per_wgp(alu, cu_lds, bytes + scale_table_bytes) == blocks_per_wgp(alu, cu_lds, bytes);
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

A4_HD constexpr TileRange work_range(unsigned x, unsigned blocks, unsigned y, unsigned planned,
                                     unsigned splits, unsigned items, unsigned tiles, bool flat) {
    const unsigned shift = __builtin_ctz(splits);
    x += blocks * (y >> shift);
    blocks *= planned >> shift;
    return flat ? TileRange{x / tiles, x % tiles, blocks} : tile_range(x, blocks, items);
}
#undef A4_HD

template<class Occupancy>
inline LaunchShape launch_shape(int rows, int routes, int experts, int p, int groups, int routed_bm,
                                bool dump, int wgps, Occupancy active_blocks_per_wgp) {
    const int row_tiles = (rows - 1) / 64 + 1;
    // Eager routing offers bm when peak > bm / 2: a half-width tile cannot hold that expert.
    const int mt = dump ? 1 : routed_bm ? routed_bm / 16 : routes <= 16 ? 1 : (p == 2 || routes <= 32 ? 2 : 4);
    const int capacity = wgps * active_blocks_per_wgp(mt);
    const int bm = 16 * mt;
    const int64_t minimum = (int64_t(routes) + bm - 1) / bm;
    int active = routes < experts ? routes : experts;
    int64_t items = dump ? experts : routed_bm ? active + (routes - active) / bm : minimum;
    const int64_t tiles = items * row_tiles;
    // Four 128-thread blocks place four Wave32 waves on each SIMD of a four-SIMD WGP.
    const int target = capacity < 4 * wgps ? capacity : 4 * wgps;
    // Per output column, FP32 partials cost 8*M bytes and packed weights cost K_slice*R/16.
    // Their traffic ratio is 128*M/(K_slice*R).
    const int max_slices = routed_bm ? 8 : routes <= 8 ? 16 : routes <= 64 ? 2 : 1;
    const int limit = groups / 8 < max_slices ? groups / 8 : max_slices;
    const bool refine = routed_bm && routes <= bm && tiles < target;
    const int64_t plan_tiles = refine ? minimum * row_tiles : tiles;
    const int splits = dump || !routes ? 1 : slice_count(plan_tiles, !routed_bm && routes <= 8 ? capacity : target, limit);
    int64_t cap = (refine ? target : capacity) / splits;
    if (routed_bm || dump) {
        if (cap < items) cap = items;
    } else if (tiles < 2 * cap) cap = tiles;
    return {mt, splits, target, tiles, unsigned(tiles < cap ? tiles : cap)};
}

}  // namespace tessera::rdna::a4
