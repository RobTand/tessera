#pragma once

#include <stdint.h>

namespace tessera::rdna::a4 {

struct LaunchShape {
    int mt, splits, capacity;
    int64_t tiles;
    unsigned blocks;
};

#ifdef __HIPCC__
#define A4_HD __attribute__((host)) __attribute__((device))
#else
#define A4_HD
#endif

A4_HD constexpr unsigned table_bytes(int window, int table_count) {
    return unsigned(table_count) << window;
}

constexpr int blocks_per_wgp(int alu_blocks, int lds_per_cu, unsigned bytes) {
    const int lds_blocks = 2 * (lds_per_cu / int(bytes));
    return alu_blocks < lds_blocks ? alu_blocks : lds_blocks;
}

constexpr unsigned scale_table_bytes = 256 * sizeof(uint16_t);

A4_HD constexpr bool has_scale_table(int window, int table_count, int mt, bool dump) {
    return !dump && (table_bytes(window, table_count) <= 8192 || (table_count == 1 && mt == 4));
}

constexpr unsigned dynamic_lds_bytes(int window, int table_count, int mt, bool dump) {
    return table_bytes(window, table_count) + (has_scale_table(window, table_count, mt, dump) ? scale_table_bytes : 0);
}

A4_HD constexpr int slice_count(int64_t tiles, int capacity, int limit) {
    int splits = 1;
    while (splits <= limit / 2 && tiles * splits < capacity) splits *= 2;
    return splits;
}

struct TileRange { unsigned item, first, stride; };

// Extra Y groups extend the same flat walk when the live prefix needs fewer slices.
A4_HD constexpr TileRange work_range(unsigned x, unsigned blocks, unsigned y, unsigned planned,
                                     unsigned splits, unsigned tiles) {
    const unsigned shift = __builtin_ctz(splits);
    x += blocks * (y >> shift);
    return {x / tiles, x % tiles, blocks * (planned >> shift)};
}
#undef A4_HD

template<class Occupancy>
inline LaunchShape launch_shape(int rows, int routes, int experts, int p, int groups, int routed_bm,
                                bool dump, int wgps, Occupancy active_blocks_per_wgp) {
    const int row_tiles = (rows - 1) / 64 + 1;
    // Eager routing offers bm when peak > bm / 2: a half-width tile cannot hold that expert.
    int mt = dump ? 1 : routed_bm ? routed_bm / 16 : routes <= 16 ? 1 : (p == 2 || routes <= 32 ? 2 : 4);
    // A four-SIMD WGP needs four 128-thread blocks for four waves per SIMD.
    constexpr int simds_per_wgp = 4;
    const int saturation = simds_per_wgp * wgps;
    if (!routed_bm && mt == 4 && ((int64_t(routes) + 63) / 64) * row_tiles < saturation) mt = 2;
    const int capacity = wgps * active_blocks_per_wgp(mt);
    const int bm = 16 * mt;
    const int64_t minimum = (int64_t(routes) + bm - 1) / bm;
    int active = routes < experts ? routes : experts;
    int64_t items = dump ? experts : routed_bm ? active + (routes - active) / bm : minimum;
    const int64_t tiles = items * row_tiles;
    const int target = capacity < saturation ? capacity : saturation;
    int splits = 1;
    if (!dump && routes) {
        // At rate four each group reads four bytes of words and one byte of seeds and scales
        // per output column. A partial costs eight bytes per activation row for write + read.
        int effective_rows = routed_bm && routes > bm ? bm : routes;
        int traffic_limit = (5LL * groups) / (8LL * effective_rows);
        int limit = traffic_limit < groups / 8 ? traffic_limit : groups / 8;
        int64_t plan_tiles = routed_bm && routes <= bm ? minimum * row_tiles : tiles;
        splits = slice_count(plan_tiles, routed_bm ? target : capacity, limit);
    }
    // The command processor assigns each tile until the X grid exceeds the HIP limit.
    int64_t cap = capacity < splits ? 1 : capacity / splits;
    return {mt, splits, target, tiles, unsigned(tiles <= INT32_MAX ? tiles : cap)};
}

}  // namespace tessera::rdna::a4
