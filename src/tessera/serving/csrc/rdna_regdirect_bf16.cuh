#pragma once

#include "rdna_regdirect_common.cuh"

#include <type_traits>
#include <utility>

namespace tessera::rdna::regdirect_bf16 {

using tessera::rdna::GatherArgs;
using tessera::rdna::SliceBlock;
using tessera::rdna::blocks_per_wgp;
using tessera::rdna::canonical_parts;
using tessera::rdna::carry_planes_folded;
using tessera::rdna::choose_splits;
using tessera::rdna::clamp_grid_x;
using tessera::rdna::default_llc_bytes;
using tessera::rdna::gather_seed;
using tessera::rdna::gather_threads;
using tessera::rdna::hip_max_x;
using tessera::rdna::is_gfx1151;
using tessera::rdna::launch_threads;
using tessera::rdna::m_tiles;
using tessera::rdna::make_split_cost_spec;
using tessera::rdna::plan_splits;
using tessera::rdna::reducer_chunks;
using tessera::rdna::reducer_grid_x;
using tessera::rdna::reducer_vec_width;
using tessera::rdna::slice_block;
using tessera::rdna::tile_range;
using tessera::rdna::valid_canonical_parts;
using tessera::rdna::valid_producer_grid;

// Rates 9..14 (the dense launch only). A lane's 8 * R bits of one wave start at bit
// (8 * R * wave) & 31 of its first dword and end within 128 bits, so four dwords hold them;
// they are re-aligned so that code j starts at bit j * R. Rates 1..8 keep wire_bits.
// Four named dwords, read only at constant positions, so the value stays in registers.
struct WideBits { uint32_t w0, w1, w2, w3; };

TESSERA_RDNA_HD constexpr bool wide_span_fits(int r) {
    for (int wave = 0; wave < 4; ++wave)
        if (((wave * 8 * r) & 31) + 8 * r > 128) return false;
    return true;
}
static_assert(wide_span_fits(9) && wide_span_fits(10) && wide_span_fits(11) && wide_span_fits(12) &&
              wide_span_fits(13) && wide_span_fits(14));

// The low 32 bits of (hi:lo) >> s, s in 0..31.
TESSERA_RDNA_HD TESSERA_RDNA_INLINE uint32_t funnel_right(uint32_t hi, uint32_t lo, unsigned s) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_alignbit(hi, lo, s);
#else
    return s ? (lo >> s) | (hi << (32u - s)) : lo;
#endif
}

template<int R>
TESSERA_RDNA_HD TESSERA_RDNA_INLINE WideBits wide_wire_bits(const uint32_t* words, int wave) {
    static_assert(R > 8 && R <= 14, "the wide reader serves rates 9..14");
    // A lane reads only the dwords its span touches.
    const unsigned offset = unsigned(wave * (8 * R)) & 31u, end = offset + 8 * R;
    const uint32_t w0 = words[0], w1 = end > 32u ? words[32] : 0u, w2 = end > 64u ? words[64] : 0u,
                   w3 = end > 96u ? words[96] : 0u;
    return WideBits{funnel_right(w1, w0, offset), funnel_right(w2, w1, offset), funnel_right(w3, w2, offset),
                    funnel_right(0u, w3, offset)};
}

template<int D>
TESSERA_RDNA_HD constexpr uint32_t wide_word(const WideBits& b) {
    static_assert(D >= 0 && D < 4);
    if constexpr (D == 0) return b.w0;
    else if constexpr (D == 1) return b.w1;
    else if constexpr (D == 2) return b.w2;
    else return b.w3;
}

// Code J of rate R lies at bits [J * R, J * R + R): its dword and shift are constants.
template<int R, int J>
TESSERA_RDNA_HD constexpr unsigned wide_field(const WideBits& b) {
    static_assert(J >= 0 && J < 8);
    constexpr int bit = J * R, d = bit >> 5, s = bit & 31;
    uint32_t field = wide_word<d>(b) >> s;
    if constexpr (s + R > 32) field |= wide_word<d + 1>(b) << (32 - s);
    return field & ((1u << R) - 1u);
}

// Call f(std::integral_constant<int, J>{}) for J = 0..N-1, each with a constant field index.
template<class F, int... J>
TESSERA_RDNA_HD TESSERA_RDNA_INLINE void for_each_field(F&& f, std::integer_sequence<int, J...>) {
    (f(std::integral_constant<int, J>{}), ...);
}

TESSERA_RDNA_HD constexpr int table_bytes(int window, int tables) {
    return 2 * tables * (1 << window);
}
static_assert(table_bytes(14, 2) == 65536 && table_bytes(10, 1) % 16 == 0);

constexpr int resident_workgroups(int alu, int wgps, int cu_lds, int window, int tables) {
    return wgps > 0 ? wgps * blocks_per_wgp(alu, cu_lds, table_bytes(window, tables)) : 0;
}

struct LaunchShape {
    int mt, splits, parts, split_capacity, wgps;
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
    int parts = dump ? 1 : canonical_parts(rows, groups);
    int splits = 1;
    if (!dump && routes && parts > 1) {
        // When all routes fit one M tile, reserve for the single-expert minimum and let
        // device code collapse slices from the live expert prefix.
        int64_t plan_tiles = routed_bm && routes <= bm ? ntiles : tiles;
        splits = plan_splits(groups, projections, rows, routes, processors, workgroups,
                             lds_bytes, gfx11, routed_bm != 0, plan_tiles, false, parts);
    }
    if (items > hip_max_x)
        return {mt, splits, parts, workgroups, processors, tiles, unsigned(items), 0u};
    int carry_planes = dump ? 0 : carry_planes_folded(parts, splits, routed_bm != 0);
    int64_t cap = workgroups / splits;
    if (items > cap) cap = items;
    if (!dump && !routed_bm && tiles < 2 * cap && tiles <= hip_max_x) {
        if (carry_planes > 0) {
            uint64_t bytes_per_block = uint64_t(carry_planes) * uint64_t(projections) * uint64_t(mt)
                                       * 8u * launch_threads * sizeof(float);
            uint64_t llc_blocks = bytes_per_block ? default_llc_bytes(processors) / bytes_per_block : 0u;
            int64_t llc_cap = llc_blocks > uint64_t(hip_max_x) ? hip_max_x : int64_t(llc_blocks);
            if (tiles <= llc_cap) cap = tiles;
            else if (llc_cap > cap) cap = llc_cap;
        } else {
            cap = tiles;
        }
    }
    unsigned limit = clamp_grid_x(cap, launch_threads);
    return {mt, splits, parts, workgroups, processors, tiles, unsigned(items), tiles < limit ? unsigned(tiles) : limit};
}

}  // namespace tessera::rdna::regdirect_bf16
