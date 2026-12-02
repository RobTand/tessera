#pragma once

#include "rdna_regdirect_common.cuh"

namespace tessera::rdna::regdirect_bf16 {

using tessera::rdna::SliceBlock;
using tessera::rdna::SplitCostSpec;
using tessera::rdna::TileRange;
using tessera::rdna::blocks_per_wgp;
using tessera::rdna::choose_splits;
using tessera::rdna::m_tiles;
using tessera::rdna::make_split_cost_spec;
using tessera::rdna::partial_cost_den;
using tessera::rdna::slice_block;
using tessera::rdna::tile_range;

TESSERA_RDNA_HD constexpr int table_bytes(int window, int tables) {
    return 2 * tables * (1 << window);
}
static_assert(table_bytes(14, 2) == 65536 && table_bytes(10, 1) % 16 == 0);

constexpr int resident_workgroups(int alu, int wgps, int cu_lds, int window, int tables) {
    return wgps > 0 ? wgps * blocks_per_wgp(alu, cu_lds, table_bytes(window, tables)) : 0;
}

struct LaunchShape {
    int mt, splits, split_capacity, wgps;
    int64_t tiles;
    unsigned items, blocks;
};

inline LaunchShape launch_shape(int rows, int routes, int experts, int projections,
                                int groups, int routed_bm, bool dump, int workgroups, int processors,
                                int lds_bytes, bool gfx11) {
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
        auto spec = make_split_cost_spec(groups, projections, rows, routes, processors, workgroups,
                                         32, lds_bytes, gfx11, false);
        splits = routed_bm ? choose_splits<true>(plan_tiles, spec)
                           : choose_splits<false>(plan_tiles, spec);
    }
    int64_t cap = workgroups / splits;
    if (items > cap) cap = items;
    if (!dump && !routed_bm && tiles < 2 * cap) cap = tiles;
    return {mt, splits, workgroups, processors, tiles, unsigned(items), unsigned(tiles < cap ? tiles : cap)};
}

}  // namespace tessera::rdna::regdirect_bf16
