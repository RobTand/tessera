#pragma once

#include <stdint.h>

namespace tessera::rdna::a4 {

struct LaunchShape {
    int mt, splits;
    int64_t tiles;
    unsigned blocks;
};

inline LaunchShape launch_shape(int rows, int routes, int experts, int p, int groups, int routed_bm,
                                bool dump, int wgps, int lds_per_cu, int bytes_per_block) {
    const int mt = dump ? 1 : routed_bm ? routed_bm / 16 : routes <= 16 ? 1 : (p == 2 || routes <= 32 ? 2 : 4);
    const int bm = 16 * mt;
    int64_t items = (int64_t(routes) + bm - 1) / bm;
    if (routed_bm) {
        const int64_t bound = int64_t(routes / bm) + experts;
        items = bound < routes ? bound : routes;
    }
    const int64_t tiles = (dump ? experts : items) * ((rows - 1) / 64 + 1);
    const int capacity = wgps * (2 * lds_per_cu / bytes_per_block);
    int splits = 1;
    if (!dump && !routed_bm && routes > 0 && routes <= 32 && groups >= 32)
        while (splits < 8 && tiles * splits < capacity) splits *= 2;
    const int cap = capacity / splits > 0 ? capacity / splits : 1;
    return {mt, splits, tiles, unsigned(tiles < cap ? tiles : cap)};
}

}  // namespace tessera::rdna::a4
