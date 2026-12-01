#pragma once

#include <stdint.h>

namespace tessera::rdna::regdirect {

// Four resident single-table workgroups per CU on the 64-CU reference device.
constexpr int workgroups = 256;

struct LaunchShape {
    int mt, splits;
    int64_t tiles;

    unsigned blocks() const {
        int cap = workgroups / splits;
        return unsigned(tiles < cap ? tiles : cap);
    }
};

inline LaunchShape launch_shape(int rows, int routes, int experts, int projections,
                                int groups, int routed_bm, bool dump) {
    int mt = dump ? 1 : routed_bm ? routed_bm / 16 :
             routes <= 16 ? 1 : (projections == 2 || routes <= 32 ? 2 : 4);
    int bm = 16 * mt;
    int64_t items = (int64_t(routes) + bm - 1) / bm;
    if (routed_bm) {
        int64_t bound = int64_t(routes / bm) + experts;
        items = bound < routes ? bound : routes;
    }
    int64_t tiles = (dump ? experts : items) * ((rows - 1) / 64 + 1);
    int splits = 1;
    if (!dump && !routed_bm && routes > 0 && routes <= 32 && groups >= 32 && tiles < workgroups)
        splits = tiles * 2 >= workgroups ? 2 : 4;
    return {mt, splits, tiles};
}

}  // namespace tessera::rdna::regdirect
