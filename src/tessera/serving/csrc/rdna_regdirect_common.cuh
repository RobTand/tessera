#pragma once

#include "rdna_wmma.cuh"

namespace tessera::rdna {

// Two CUs share an RDNA WGP, each with lds_per_cu bytes of private LDS.
// Counting per-CU blocks gives 2 * floor(lds_per_cu / bytes), failing closed on invalid inputs.
TESSERA_RDNA_HD constexpr int blocks_per_wgp(int alu_blocks, int lds_per_cu, int bytes) {
    if (alu_blocks <= 0 || lds_per_cu <= 0 || bytes <= 0) return 0;
    int lds_blocks = 2 * (lds_per_cu / bytes);
    return alu_blocks < lds_blocks ? alu_blocks : lds_blocks;
}

struct TileRange { unsigned item, first, stride; };

TESSERA_RDNA_HD constexpr TileRange tile_range(unsigned block, unsigned blocks, unsigned items) {
    unsigned per = blocks / items, extra = blocks % items, wide = (per + 1) * extra;
    bool first = block < wide;
    unsigned stride = per + first, local = first ? block : block - wide;
    return {(first ? 0 : extra) + local / stride, local % stride, stride};
}

struct SliceBlock { unsigned x, width, slice; };

// Fold inactive Y-slice blocks back into the X walk when live routing collapses splits.
TESSERA_RDNA_HD constexpr SliceBlock slice_block(unsigned x, unsigned width, unsigned y,
                                                 unsigned planned, unsigned splits) {
    unsigned shift = __builtin_ctz(splits);
    return {x + width * (y >> shift), width * (planned >> shift), y & (splits - 1)};
}

TESSERA_RDNA_HD constexpr TileRange work_range(unsigned x, unsigned blocks, unsigned y,
                                               unsigned planned, unsigned splits, unsigned tiles) {
    auto sb = slice_block(x, blocks, y, planned, splits);
    return {sb.x / tiles, sb.x % tiles, sb.width};
}

TESSERA_RDNA_HD constexpr int m_tiles(int routes, int projections, int routed_bm, bool dump) {
    return dump ? 1 : routed_bm ? routed_bm / 16 :
           routes <= 16 ? 1 : (projections == 2 || routes <= 32 ? 2 : 4);
}

struct SplitCostSpec {
    int groups;
    int projections;
    int rows;
    int routes;
    int wgps;
    int capacity;
    int max_splits = 32;
    int min_groups_per_slice = 8;
    int64_t cache_bytes = 0;
};

namespace detail {
TESSERA_RDNA_HD constexpr uint64_t sat_mul_u64(uint64_t a, uint64_t b) {
    uint64_t out = 0;
    return __builtin_mul_overflow(a, b, &out) ? ~uint64_t(0) : out;
}
TESSERA_RDNA_HD constexpr uint64_t sat_add_u64(uint64_t a, uint64_t b) {
    uint64_t out = 0;
    return __builtin_add_overflow(a, b, &out) ? ~uint64_t(0) : out;
}
}  // namespace detail

// Hardware-calibrated Split-K slice selector shared by host planning and device routed collapse.
// Evaluates power-of-two slice counts s with groups / s >= min_groups_per_slice using an exact
// integer-scaled objective in K-group units:
//
//   J(s) = G * ceil(T * s / C) / s + c_wave * ceil(T * s / C)
//          + [s > 1] * (c_launch / P + mult(s) / rho_den * (ntiles * routes * s) / W)
//
// At nominal rate 4, each 64-col tile reads 640 B/group/proj (512 B words + 128 B seeds).
// Four blocks/WGP (four Wave32/SIMD) move 2560 B/WGP/group/proj while write+read FP32 partials
// move 512 B/tile/proj (ratio 1/5 at matched bandwidth). Cache-resident partials
// (4 * s * P * routes * rows <= cache_bytes; default 1.5 MiB/WGP) run ~2.4x faster than DRAM
// weight streaming -> rho = 1/12; overflowing cache prices partials at 4x (1/3).
// c_launch = 4 / P models the reducer launch/sync floor (~2.8 us at ~0.7 us/group/proj) and
// c_wave = 4 models per-wave LUT copy, barrier, and epilogue overhead.
TESSERA_RDNA_HD constexpr int choose_splits(int64_t tiles, const SplitCostSpec& spec) {
    constexpr int c_wave = 4;
    constexpr int c_launch = 4;
    constexpr int rho_den = 12;
    constexpr int dram_mult = 4;
    if (tiles <= 0 || spec.groups <= 0 || spec.projections <= 0 || spec.rows <= 0 ||
        spec.routes <= 0 || spec.wgps <= 0 || spec.capacity <= 0 ||
        spec.max_splits <= 1 || spec.min_groups_per_slice <= 0)
        return 1;
    int limit = spec.groups / spec.min_groups_per_slice;
    if (limit > spec.max_splits) limit = spec.max_splits;
    if (limit < 2) return 1;
    // Exact bound from the objective: for any s >= 2, w(s) - w(1) >= floor(T / C) while the
    // wave-quantized K-loop saving G * (w(1) - w(s)/s) is strictly below G.
    if (tiles / spec.capacity >= (int64_t(spec.groups) + c_wave - 1) / c_wave) return 1;
    int s_max = 1;
    while (s_max <= limit / 2) s_max *= 2;
    const uint64_t u_tiles = uint64_t(tiles);
    const uint64_t u_cap = uint64_t(spec.capacity);
    const uint64_t u_groups = uint64_t(spec.groups);
    const uint64_t u_proj = uint64_t(spec.projections);
    const uint64_t u_wgps = uint64_t(spec.wgps);
    const uint64_t u_routes = uint64_t(spec.routes);
    const uint64_t u_rows = uint64_t(spec.rows);
    const uint64_t u_ntiles = (u_rows - 1) / 64 + 1;
    const uint64_t u_smax = uint64_t(s_max);
    const uint64_t cache_bytes = spec.cache_bytes > 0
        ? uint64_t(spec.cache_bytes)
        : detail::sat_mul_u64(u_wgps, uint64_t(3) << 19);
    const uint64_t prod_scale = detail::sat_mul_u64(
        uint64_t(rho_den), detail::sat_mul_u64(u_proj, u_wgps));
    const uint64_t launch_cost = detail::sat_mul_u64(
        uint64_t(rho_den * c_launch), detail::sat_mul_u64(u_wgps, u_smax));
    const uint64_t partial_unit = detail::sat_mul_u64(
        detail::sat_mul_u64(u_proj, u_ntiles), detail::sat_mul_u64(u_routes, u_smax));
    const uint64_t partial_bytes_unit = detail::sat_mul_u64(
        uint64_t(4), detail::sat_mul_u64(u_proj, detail::sat_mul_u64(u_routes, u_rows)));

    int best_s = 1;
    uint64_t best_cost = ~uint64_t(0);
    uint64_t q = u_smax;
    for (int s = 1; ; s *= 2, q >>= 1) {
        const uint64_t u_s = uint64_t(s);
        const uint64_t work = detail::sat_mul_u64(u_tiles, u_s);
        const uint64_t waves = work == ~uint64_t(0) ? ~uint64_t(0) : (work - 1) / u_cap + 1;
        const uint64_t k_part = detail::sat_mul_u64(detail::sat_mul_u64(u_groups, waves), q);
        const uint64_t w_part = detail::sat_mul_u64(
            detail::sat_mul_u64(uint64_t(c_wave), waves), u_smax);
        uint64_t cost = detail::sat_mul_u64(prod_scale, detail::sat_add_u64(k_part, w_part));
        if (s > 1) {
            const uint64_t p_bytes = detail::sat_mul_u64(partial_bytes_unit, u_s);
            const uint64_t mult = p_bytes <= cache_bytes ? 1 : uint64_t(dram_mult);
            const uint64_t p_cost = detail::sat_mul_u64(
                detail::sat_mul_u64(mult, partial_unit), u_s);
            cost = detail::sat_add_u64(cost, detail::sat_add_u64(launch_cost, p_cost));
        }
        if (s == 1 || cost < best_cost) {
            best_cost = cost;
            best_s = s;
        }
        if (s == s_max) break;
    }
    return best_s;
}

}  // namespace tessera::rdna
