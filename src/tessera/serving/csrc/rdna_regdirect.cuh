#pragma once

#include "rdna_regdirect_common.cuh"

namespace tessera::rdna::regdirect {

using tessera::rdna::SplitCostSpec;
using tessera::rdna::TileRange;
using tessera::rdna::blocks_per_wgp;
using tessera::rdna::choose_splits;
using tessera::rdna::m_tiles;
using tessera::rdna::make_split_cost_spec;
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
                                int lds_bytes, bool gfx11, bool paired) {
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
        splits = plan_splits(groups, projections, rows, routes, processors, workgroups,
                             lds_bytes, gfx11, routed_bm != 0, plan_tiles, paired);
    }
    int64_t cap = items > workgroups ? items : workgroups;
    constexpr int64_t hip_max_x = int64_t(UINT32_MAX / 128);
    auto limit = [&](int s) {
        int64_t split_lim = INT32_MAX / s;
        return split_lim < hip_max_x ? split_lim : hip_max_x;
    };
    while (splits > 1 && tiles > limit(splits) && cap > limit(splits)) splits /= 2;
    return {mt, splits, workgroups, processors, tiles, unsigned(items),
            unsigned(tiles <= limit(splits) ? tiles : cap)};
}

// A 16-row tile with 1..8 remaining routes packs the residual FP8 term into WMMA rows 8..15.
TESSERA_RDNA_HD constexpr bool tile_uses_residual(bool has_residual, int mt, int available) {
    return has_residual && mt == 1 && available > 0 && available <= 8;
}

// Single authoritative Split-K paired-partials and residual-kernel eligibility invariant.
// Shared by host partial-buffer allocation, kernel/reducer dispatch, kernel writes, and reducer reads.
// Dense MT=1 launches have one tile (available == routes), so paired partials activate iff 1 <= routes <= 8.
// Routed MT=1 launches can have expert tail tiles with 1 <= available <= 8 even when total routes > 8,
// so paired float2 partials activate across the routed MT=1 Split-K launch to prevent buffer overrun.
TESSERA_RDNA_HD constexpr bool split_uses_paired_partials(bool has_residual, int mt, int routes, bool routed) {
    return has_residual && mt == 1 && routes > 0 && (routed || routes <= 8);
}

// Reconstruct a route's 16-row tile remaining count so the paired Split-K reducer matches the kernel's
// per-tile residual decision on both dense and mixed-count routed launches.
TESSERA_RDNA_HD constexpr int tile_available_for_pos(int expert_begin, int expert_end, int pos) {
    int tile_begin = expert_begin + ((pos - expert_begin) & ~15);
    return expert_end - tile_begin;
}

constexpr bool verify_split_paired_invariant() {
    constexpr int mts[] = {1, 2, 4};
    for (int has_res = 0; has_res <= 1; ++has_res) {
        for (int mt : mts) {
            for (int routed = 0; routed <= 1; ++routed) {
                for (int routes = 0; routes <= 32; ++routes) {
                    bool paired = split_uses_paired_partials(has_res != 0, mt, routes, routed != 0);
                    if (!routed) {
                        if (paired != tile_uses_residual(has_res != 0, mt, routes)) return false;
                    } else {
                        for (int avail = 1; avail <= routes; ++avail) {
                            if (tile_uses_residual(has_res != 0, mt, avail) && !paired) return false;
                        }
                    }
                }
            }
        }
    }
    return true;
}
static_assert(verify_split_paired_invariant());

}  // namespace tessera::rdna::regdirect
