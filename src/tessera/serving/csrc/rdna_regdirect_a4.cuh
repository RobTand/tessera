#pragma once

#include <stdint.h>

namespace tessera::rdna::a4 {

struct LaunchShape {
    int mt, splits;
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

template<class Occupancy>
inline LaunchShape launch_shape(int rows, int routes, int experts, int p, int groups, int routed_bm,
                                bool dump, int wgps, Occupancy active_blocks_per_wgp) {
    const int row_tiles = (rows - 1) / 64 + 1;
    int mt = dump ? 1 : routed_bm ? routed_bm / 16 : routes <= 16 ? 1 : (p == 2 || routes <= 32 ? 2 : 4);
    int capacity = wgps * active_blocks_per_wgp(mt == 4 ? 2 : mt);
    if (mt == 4 && int64_t(row_tiles) * ((int64_t(routes) + 63) / 64) < capacity)
        mt = 2;
    else if (mt == 4)
        capacity = wgps * active_blocks_per_wgp(mt);
    const int bm = 16 * mt;
    int64_t items = (int64_t(routes) + bm - 1) / bm;
    if (routed_bm) {
        const int64_t bound = int64_t(routes / bm) + experts;
        items = bound < routes ? bound : routes;
    }
    const int64_t tiles = (dump ? experts : items) * row_tiles;
    int splits = 1;
    if (!dump && !routed_bm && routes > 0 && groups >= 32)
        while (splits < 8 && tiles * splits < capacity) splits *= 2;
    const int cap = capacity / splits > 0 ? capacity / splits : 1;
    // A dense grid shorter than two resident waves gives each block one tile.
    // Capping it here leaves some persistent blocks with a second full K loop.
    const bool full_grid = tiles <= cap || (!dump && !routed_bm && tiles < 2LL * cap);
    return {mt, splits, tiles, unsigned(full_grid ? tiles : cap)};
}

}  // namespace tessera::rdna::a4
