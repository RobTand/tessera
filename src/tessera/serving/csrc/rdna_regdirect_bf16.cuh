#pragma once
#include <stdint.h>

namespace tessera::rdna::regdirect_bf16 {

constexpr int cu_lds = 64 * 1024;
constexpr int table_bytes(int window, int tables) { return 2 * tables * (1 << window); }
static_assert(table_bytes(14, 2) == cu_lds && table_bytes(10, 1) % 16 == 0);

inline int resident_workgroups(int alu, int wgps, int window, int tables) {
    const int lds = 2 * cu_lds / table_bytes(window, tables);
    return wgps * (alu < lds ? alu : lds);
}

struct TileRange { unsigned item, first, stride; };

#ifdef __HIPCC__
__host__ __device__
#endif
inline TileRange tile_range(unsigned block, unsigned blocks, unsigned items) {
    unsigned per = blocks / items, extra = blocks % items, wide = (per + 1) * extra;
    bool first = block < wide;
    unsigned stride = per + first, local = first ? block : block - wide;
    return {(first ? 0 : extra) + local / stride, local % stride, stride};
}

struct SliceBlock { unsigned x, width, slice; };

#ifdef __HIPCC__
__host__ __device__
#endif
inline SliceBlock slice_block(unsigned x, unsigned width, unsigned y, unsigned planned, unsigned splits) {
    // Each group of active slices adds another width of X blocks to that slice.
    unsigned shift = __builtin_ctz(splits);
    return {x + width * (y >> shift), width * (planned >> shift), y & (splits - 1)};
}

struct LaunchShape {
    int mt, splits, routed_target;
    int64_t tiles;
    unsigned items, blocks;
};

#ifdef __HIPCC__
__host__ __device__
#endif
inline int routed_slices(int64_t tiles, int workgroups, int cap) {
    if (tiles >= workgroups || cap == 1) return 1;
    return tiles * 2 >= workgroups || cap == 2 ? 2 : 4;
}

inline int m_tiles(int routes, int projections, int routed_bm, bool dump) {
    return dump ? 1 : routed_bm ? routed_bm / 16 :
             routes <= 16 ? 1 : (projections == 2 || routes <= 32 ? 2 : 4);
}

inline LaunchShape launch_shape(int rows, int routes, int experts, int projections,
                                int groups, int routed_bm, bool dump, int workgroups, int wgps) {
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
    // Four 128-thread blocks per four-SIMD WGP give four Wave32 waves per SIMD.
    int routed_target = workgroups < 4 * wgps ? workgroups : 4 * wgps;
    int splits = 1;
    if (!dump && routes && groups >= 32 && routed_bm) {
        // When all routes fit one M tile, the device prefix decides how many experts need work.
        splits = routed_slices(routes <= bm ? ntiles : tiles, routed_target, 4);
    } else if (!dump && !routed_bm && routes && groups >= 32 && routes <= 32 && tiles < workgroups) {
        bool short_dense = routes <= 8;
        int target = workgroups * (short_dense ? 2 : 1);
        // The 32-group, four-slice launch gives eight K groups per slice.
        // For M <= 8, allow up to 16 slices to distribute weight reads across WGPs.
        while (splits < (short_dense ? 16 : 4) && tiles * splits * 2 <= target && groups >= 16 * splits)
            splits *= 2;
    }
    // Bound the speculative grid by the same target used to refine its slices.
    bool refine = routed_bm && routes <= bm && splits > 1;
    int64_t cap = (refine ? routed_target : workgroups) / splits;
    if (items > cap) cap = items;
    if (!dump && !routed_bm && tiles < 2 * cap) cap = tiles;
    return {mt, splits, routed_target, tiles, unsigned(items), unsigned(tiles < cap ? tiles : cap)};
}

}  // namespace tessera::rdna::regdirect_bf16
