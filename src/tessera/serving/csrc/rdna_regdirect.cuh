#pragma once

#include "rdna_regdirect_common.cuh"

namespace tessera::rdna::regdirect {

using tessera::rdna::SplitCostSpec;
using tessera::rdna::TileRange;
using tessera::rdna::blocks_per_wgp;
using tessera::rdna::choose_splits;
using tessera::rdna::m_tiles;
using tessera::rdna::partial_cost_den;
using tessera::rdna::tile_range;

struct LaunchShape {
    int mt, splits, split_capacity, wgps;
    int64_t tiles;
    unsigned items, blocks;
};

TESSERA_RDNA_HD constexpr int lds_bytes(int window, int tables, bool gfx11, bool dump) {
    int bytes = tables << window;
    if (!gfx11 || dump) return bytes;
    bytes *= sizeof(uint16_t);
    constexpr int act_bytes = 256 * sizeof(uint16_t);
    return bytes + (bytes + act_bytes <= 65536 / 4 ? act_bytes : 0);
}

inline LaunchShape launch_shape(int rows, int routes, int experts, int projections,
                                int groups, int routed_bm, bool dump, int workgroups, int processors,
                                int lds_bytes = 0, bool gfx11 = false) {
    int mt = m_tiles(routes, projections, routed_bm, dump);
    int bm = 16 * mt;
    int64_t items = (int64_t(routes) + bm - 1) / bm;
    if (dump) items = experts;
    else if (routed_bm) {
        int active = routes < experts ? routes : experts;
        items = active + (routes - active) / bm;
    }
    int ntiles = (rows - 1) / 64 + 1;
    int64_t tiles = items * ntiles;
    int splits = 1;
    if (!dump && routes) {
        // When all routes fit one M tile, reserve for the single-expert minimum and let
        // device code collapse slices from the live expert prefix.
        int64_t plan_tiles = routed_bm && routes <= bm ? ntiles : tiles;
        SplitCostSpec spec{groups, projections, rows, routes, processors, workgroups,
                           32, 8, 0, lds_bytes, partial_cost_den(gfx11)};
        splits = routed_bm ? choose_splits<true>(plan_tiles, spec)
                           : choose_splits<false>(plan_tiles, spec);
    }
    int64_t cap = items > workgroups ? items : workgroups;
    return {mt, splits, workgroups, processors, tiles, unsigned(items),
            unsigned(tiles < 2LL * workgroups ? tiles : cap)};
}

}  // namespace tessera::rdna::regdirect
