#pragma once

#include "rdna_regdirect_common.cuh"

namespace tessera::rdna::regdirect {

using tessera::rdna::GatherArgs;
using tessera::rdna::SplitCostSpec;
using tessera::rdna::TileRange;
using tessera::rdna::blocks_per_wgp;
using tessera::rdna::canonical_parts;
using tessera::rdna::carry_planes_for;
using tessera::rdna::choose_splits;
using tessera::rdna::clamp_grid_x;
using tessera::rdna::default_llc_bytes;
using tessera::rdna::gather_seed;
using tessera::rdna::gather_threads;
using tessera::rdna::hip_max_x;
using tessera::rdna::launch_threads;
using tessera::rdna::make_split_cost_spec;
using tessera::rdna::partial_cost_den;
using tessera::rdna::reducer_chunks;
using tessera::rdna::reducer_grid_x;
using tessera::rdna::tile_range;
using tessera::rdna::valid_canonical_parts;
using tessera::rdna::valid_producer_grid;

struct LaunchShape {
    int mt, splits, parts, split_capacity, wgps;
    int64_t tiles;
    unsigned items, blocks;
};

TESSERA_RDNA_HD TESSERA_RDNA_INLINE float ue8m0_to_f32(uint8_t b) {
    return __builtin_bit_cast(float, b == 0 ? 0x00400000u : b == 255 ? 0x7fc00000u : uint32_t(b) << 23);
}

TESSERA_RDNA_HD constexpr int lds_bytes(int window, int tables, bool gfx11, bool dump) {
    int bytes = tables << window;
    if (!gfx11 || dump) return bytes;
    bytes *= sizeof(uint16_t);
    constexpr int act_bytes = 256 * sizeof(uint16_t);
    return bytes + (bytes + act_bytes <= 65536 / 4 ? act_bytes : 0);
}

TESSERA_RDNA_HD constexpr int m_tiles_for(int routes, int projections, int routed_bm, bool dump, bool paired) {
    if (dump) return 1;
    int per_tile = paired ? 8 : 16;
    if (routed_bm) return routed_bm / per_tile;
    return routes <= per_tile ? 1 : (projections == 2 || routes <= 2 * per_tile ? 2 : 4);
}

constexpr LaunchShape launch_shape(int rows, int routes, int experts, int projections,
                                   int groups, int routed_bm, bool dump, int workgroups, int processors,
                                   int lds_bytes, bool gfx11, bool paired) {
    int mt = m_tiles_for(routes, projections, routed_bm, dump, paired);
    int bm = (paired ? 8 : 16) * mt;
    int64_t items = (int64_t(routes) + bm - 1) / bm;
    if (dump) items = experts;
    else if (routed_bm) {
        int active = routes < experts ? routes : experts;
        items = active + (routes - active) / bm;
    }
    int ntiles = (rows - 1) / 64 + 1;
    int64_t tiles = items * ntiles;
    int parts = dump ? 1 : canonical_parts(rows, groups);
    int splits = 1;
    if (!dump && routes && parts > 1) {
        // When all routes fit one M tile, reserve for the single-expert minimum and let
        // device code collapse slices from the live expert prefix.
        int64_t plan_tiles = routed_bm && routes <= bm ? ntiles : tiles;
        splits = plan_splits(groups, projections, rows, routes, processors, workgroups,
                             lds_bytes, gfx11, routed_bm != 0, plan_tiles, paired, parts);
    }
    if (items > hip_max_x)
        return {mt, splits, parts, workgroups, processors, tiles, unsigned(items), 0u};
    int carry_planes = dump ? 0 : carry_planes_for(parts, splits, routed_bm != 0);
    if (carry_planes > 0) {
        // Keep one block per tile whenever per-block binary-tree carry fits inside the
        // hardware LLC working-set budget (default_llc_bytes), capping larger grids to
        // keep carry scratch bounded while preserving full WGP occupancy.
        uint64_t bytes_per_block = uint64_t(carry_planes) * uint64_t(projections) * uint64_t(mt)
                                   * 8u * launch_threads * sizeof(float);
        uint64_t llc_blocks = bytes_per_block ? default_llc_bytes(processors) / bytes_per_block : 0u;
        int64_t target_blocks = routed_bm ? int64_t(workgroups) : int64_t(workgroups / splits);
        if (llc_blocks > uint64_t(target_blocks)) {
            target_blocks = llc_blocks > uint64_t(hip_max_x) ? hip_max_x : int64_t(llc_blocks);
        }
        int64_t carry_cap = items > target_blocks ? items : target_blocks;
        unsigned limit = clamp_grid_x(carry_cap, launch_threads);
        return {mt, splits, parts, workgroups, processors, tiles, unsigned(items),
                tiles <= limit ? unsigned(tiles) : limit};
    }
    int64_t cap = items > workgroups ? items : workgroups;
    return {mt, splits, parts, workgroups, processors, tiles, unsigned(items),
            tiles <= hip_max_x ? unsigned(tiles) : clamp_grid_x(cap, launch_threads)};
}

static_assert([] {
    for (int paired = 0; paired <= 1; ++paired) {
        for (int p = 1; p <= 2; ++p) {
            for (int m = 0; m <= 65; ++m) {
                int mt = tessera::rdna::m_tiles(m << paired, p, 0, false);
                int width = (16 >> paired) * mt;
                auto dense = launch_shape(67, m, 1, p, 7, 0, false, 128, 32, 1024, false, paired);
                if (m_tiles_for(m, p, 0, false, paired) != mt ||
                    dense.mt != mt || dense.items != (m + width - 1) / width) return false;
                for (int routed_bm = 8; routed_bm <= 64; routed_bm *= 2) {
                    int physical = routed_bm << paired;
                    if (physical < 16 || physical > (p == 1 ? 64 : 32)) continue;
                    auto route = launch_shape(67, m, 4, p, 7, routed_bm, false, 128, 32, 1024, false, paired);
                    if (m_tiles_for(m, p, routed_bm, false, paired) != physical / 16 ||
                        route.mt != physical / 16) return false;
                }
                auto dump = launch_shape(67, m, 4, p, 7, 0, true, 128, 32, 1024, false, paired);
                if (m_tiles_for(m, p, 0, true, paired) != 1 || dump.mt != 1 || dump.items != 4) return false;
            }
        }
    }
    return true;
}());

// Each 16-bit half of x holds the window of one column. A step drops the bits at or above L before
// its shift when the shift could carry the low half into the high half; those bits never index a table.
template<class Lane, int L, int R, int Past = 1>
TESSERA_RDNA_HD TESSERA_RDNA_INLINE uint32_t pair_window(uint32_t x) {
    if constexpr (Past * R < L) {
        uint32_t y = Lane::template previous<Past>(x);
        if constexpr (2 * Past * R > 16) y &= 0x10001u * ((1u << (L - Past * R)) - 1);
        return pair_window<Lane, L, R, 2 * Past>(x | y << (Past * R));
    }
    return x;
}

// The windows of the eight columns in one lane's wire bits at a rate other than four. Only bits below L
// are defined. Lane::previous<Past> is the word from Past lanes earlier in the 16-lane row, zero for the
// first Past lanes. Lane::perm is v_perm_b32.
template<class Lane, int L, int R>
TESSERA_RDNA_HD TESSERA_RDNA_INLINE void windows8(uint64_t bits, uint32_t (&state)[8]) {
    static_assert(R != 4 && L <= 16);
    #pragma unroll
    for (int i = 0; i < (R == 8 ? 2 : 4); ++i) {
        if constexpr (R == 8) {
            // Each byte holds one column, so one DPP serves four columns.
            uint32_t cur = uint32_t(bits >> (32 * i)), prev = Lane::template previous<1>(cur);
            #pragma unroll
            for (int b = 0; b < 4; ++b) state[4 * i + b] = Lane::perm(prev, cur, 0x0400 + 0x0101 * b);
        } else {
            constexpr uint64_t mask = (1u << R) - 1;
            uint32_t pair = pair_window<Lane, L, R>(uint32_t((bits >> (2 * i * R)) & mask) |
                                                    uint32_t((bits >> ((2 * i + 1) * R)) & mask) << 16);
            state[2 * i] = pair;
            state[2 * i + 1] = pair >> 16;
        }
    }
}

}  // namespace tessera::rdna::regdirect
