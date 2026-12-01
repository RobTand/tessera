#pragma once

#include "rdna_wmma.cuh"

namespace tessera::rdna::regdirect {

struct TileRange { unsigned item, first, stride; };

TESSERA_RDNA_HD inline TileRange tile_range(unsigned block, unsigned blocks, unsigned items) {
    unsigned per = blocks / items, extra = blocks % items, wide = (per + 1) * extra;
    bool first = block < wide;
    unsigned stride = per + first, local = first ? block : block - wide;
    return {(first ? 0 : extra) + local / stride, local % stride, stride};
}

struct LaunchShape {
    int mt, splits;
    int64_t tiles;
    unsigned items, blocks;
};

inline LaunchShape launch_shape(int rows, int routes, int experts, int projections,
                                int groups, int routed_bm, bool dump, int workgroups) {
    int mt = dump ? 1 : routed_bm ? routed_bm / 16 :
             routes <= 16 ? 1 : (projections == 2 || routes <= 32 ? 2 : 4);
    int bm = 16 * mt;
    int64_t items = (int64_t(routes) + bm - 1) / bm;
    if (dump) items = experts;
    else if (routed_bm) {
        int active = routes < experts ? routes : experts;
        items = active + (routes - active) / bm;
    }
    int64_t tiles = items * ((rows - 1) / 64 + 1);
    int splits = 1;
    if (!dump && routes && groups >= 32 && (routed_bm || routes <= 32)) {
        bool short_dense = !routed_bm && routes <= 8;
        int target = workgroups * (short_dense ? 2 : 1);
        // Leave at least eight K groups per slice, as in the 32-group, four-slice launch.
        while (splits < (short_dense ? 16 : 4) && tiles * splits * 2 <= target && groups >= 16 * splits)
            splits *= 2;
    }
    int64_t cap = items > workgroups ? items : workgroups;
    return {mt, splits, tiles, unsigned(items), unsigned(tiles < cap ? tiles : cap)};
}

}  // namespace tessera::rdna::regdirect
