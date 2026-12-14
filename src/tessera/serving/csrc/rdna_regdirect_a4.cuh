#pragma once

#include <cmath>
#include "rdna_regdirect_common.cuh"

namespace tessera::rdna::a4 {

using tessera::rdna::GatherArgs;
using tessera::rdna::blocks_per_wgp;
using tessera::rdna::canonical_parts;
using tessera::rdna::carry_planes_folded;
using tessera::rdna::choose_splits;
using tessera::rdna::clamp_grid_x;
using tessera::rdna::default_llc_bytes;
using tessera::rdna::gather_threads;
using tessera::rdna::gather_tile_slot;
using tessera::rdna::hip_max_x;
using tessera::rdna::is_gfx1151;
using tessera::rdna::launch_threads;
using tessera::rdna::m_tiles;
using tessera::rdna::make_split_cost_spec;
using tessera::rdna::plan_splits;
using tessera::rdna::reducer_chunks;
using tessera::rdna::reducer_grid_x;
using tessera::rdna::reducer_vec_width;
using tessera::rdna::valid_canonical_parts;
using tessera::rdna::valid_producer_grid;
using tessera::rdna::work_range;

// Each word holds all four quartets in one 64-byte line.
struct ReadPosition {
    int word, shift;
    bool need_before, use_seed;
};

template<int L, int R>
TESSERA_RDNA_HD constexpr ReadPosition position(int pair, int quartet) {
    const int bit = (pair + 1) * R - 1, available = 1 + (bit & 31);
    return {16 * (bit / 32) + 4 * quartet, 32 - available,
            available < L, available < L && bit < 32};
}

template<int L>
TESSERA_RDNA_HD constexpr ReadPosition run_position(int r, int pair, int quartet) {
    #define POSITION(R) case R: return position<L, R>(pair, quartet)
    switch (r) {
        POSITION(1); POSITION(2); POSITION(3); POSITION(4);
        POSITION(5); POSITION(6); POSITION(7); default: return position<L, 8>(pair, quartet);
    }
    #undef POSITION
}

// V_PERM_B32 for selector bytes 0..7: byte i of the result is byte sel[i] of {hi, lo}.
TESSERA_RDNA_HD inline uint32_t byte_perm(uint32_t hi, uint32_t lo, uint32_t sel) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(hi, lo, sel);
#else
    const uint64_t bytes = uint64_t(hi) << 32 | lo;
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel >> (8 * i)) & 0xffu;
        if (s > 7) __builtin_trap();
        out |= uint32_t((bytes >> (8 * s)) & 0xffu) << (8 * i);
    }
    return out;
#endif
}

// The E2M1 codes in the low nibbles of bytes 1 and 3 become two FP16 values.
// Each magnitude is an FP16 high byte with a zero low byte. Bytes 0 and 2 are ignored.
TESSERA_RDNA_HD inline uint32_t e2m1_pair_fp16_bits(uint32_t spread) {
    return byte_perm(0x46444240u, 0x3e3c3800u, spread & 0x07000700u) | ((spread << 4) & 0x80008000u);
}

// FP16 pairs of one WMMA operand quarter: K 2j and 2j+1 in word j.
struct Fp16Pairs { uint32_t word[4]; };

// Each table byte holds the even row in its high nibble and the odd row in its low nibble.
// The even lane of a pair reads K 0..3 of its eight and the odd lane reads K 4..7.
TESSERA_RDNA_HD inline Fp16Pairs weight_fp16_pairs(uint32_t even, uint32_t odd_bytes, bool odd) {
    const uint32_t low = even >> (odd ? 0 : 4), high = odd_bytes >> (odd ? 0 : 4);
    Fp16Pairs out;
    for (int j = 0; j < 4; ++j)
        out.word[j] = e2m1_pair_fp16_bits(byte_perm(high, low, 0x01010000u + 0x02020202u * j));
    return out;
}

// Eight packed bytes hold 16 K codes, low nibble first. Each half-wave decodes its two bytes of each word.
TESSERA_RDNA_HD inline Fp16Pairs activation_fp16_pairs(uint64_t bytes, int half) {
    Fp16Pairs out;
    for (int j = 0; j < 4; ++j) {
        const uint32_t word = uint32_t(bytes >> (32 * (j >> 1)));
        out.word[j] = e2m1_pair_fp16_bits(byte_perm(word >> 4, word, 0x04040000u + 0x01010101u * (2 * half + (j & 1))));
    }
    return out;
}

struct FastDiv { uint32_t mul, shift; };

// Granlund-Montgomery division for d >= 2. Compute 2^l - d before the shift for l == 32.
TESSERA_RDNA_HD constexpr FastDiv make_fast_div(uint32_t d) {
    const uint32_t l = 32u - uint32_t(__builtin_clz(d - 1u));
    const uint64_t excess = (uint64_t{1} << l) - d;
    return {uint32_t(((excess << 32) + d - 1u) / d), l - 1u};
}

TESSERA_RDNA_HD constexpr uint32_t fast_div_u32(uint32_t x, FastDiv fd) {
    const uint32_t t = uint32_t((uint64_t(x) * fd.mul) >> 32);
    return (t + ((x - t) >> 1)) >> fd.shift;
}

struct DenseBlock { unsigned item, tile; };

TESSERA_RDNA_HD constexpr DenseBlock dense_strip_421(unsigned bx, unsigned items,
                                                     unsigned row_tiles, FastDiv div4t) {
    const unsigned full4 = (items & ~3u) * row_tiles;
    const unsigned full2 = (items & ~1u) * row_tiles;
    if (bx < full4) {
        const unsigned grp = fast_div_u32(bx, div4t);
        const unsigned idx = bx - grp * (row_tiles << 2);
        return {(grp << 2) | (idx & 3u), idx >> 2};
    }
    if (bx < full2) {
        const unsigned idx = bx - full4;
        return {(items & ~3u) | (idx & 1u), idx >> 1};
    }
    return {items - 1u, bx - full2};
}

TESSERA_RDNA_HD constexpr bool use_dense_grid(bool dump, bool routed, int64_t tiles) {
    return !dump && !routed && tiles > 0 && tiles <= hip_max_x;
}

TESSERA_RDNA_HD constexpr bool use_dense_kernel(bool dump, bool routed, int64_t tiles, unsigned blocks) {
    return use_dense_grid(dump, routed, tiles) && blocks == unsigned(tiles);
}

struct LaunchShape {
    int mt, splits, parts, split_capacity, wgps;
    int64_t tiles;
    unsigned blocks;
};

constexpr bool has_mt4_kernel(int projections, int tables) {
    return (projections == 1 && tables == 1) || (projections == 2 && (tables == 1 || tables == 2));
}

inline const char* quant_error(int projections, int rows, float output_global) {
    if (projections != 2) return "quantized SwiGLU requires two projections";
    if (rows <= 0 || rows % 16) return "rows must be a positive multiple of 16";
    if (!(output_global > 0 && std::isfinite(output_global))) return "output_global must be finite and positive in FP32";
    return nullptr;
}

TESSERA_RDNA_HD constexpr unsigned table_bytes(int window, int table_count) {
    return unsigned(table_count) << window;
}

constexpr unsigned scale_table_bytes = 256 * sizeof(uint16_t);

TESSERA_RDNA_HD constexpr bool has_scale_table(int window, int table_count, int mt, bool dump, bool bf16_act = false) {
    return !bf16_act && !dump && (table_bytes(window, table_count) <= 8192 || (table_count == 1 && mt == 4));
}

TESSERA_RDNA_HD constexpr unsigned dynamic_lds_bytes(int window, int table_count, int mt, bool dump, bool bf16_act = false) {
    return table_bytes(window, table_count) + (has_scale_table(window, table_count, mt, dump, bf16_act) ? scale_table_bytes : 0);
}

template<class Occupancy>
inline LaunchShape launch_shape(int rows, int routes, int experts, int p, int groups, int routed_bm,
                                bool dump, int wgps, int window, int table_count, bool gfx11,
                                Occupancy active_blocks_per_wgp, bool bf16_act = false) {
    const int row_tiles = (rows - 1) / 64 + 1;
    // Eager routing offers bm when peak > bm / 2: a half-width tile cannot hold that expert.
    int mt = m_tiles(routes, p, routed_bm, dump);
    // A four-SIMD WGP needs four 128-thread blocks for four waves per SIMD.
    constexpr int simds_per_wgp = 4;
    const int saturation = simds_per_wgp * wgps;
    if (!routed_bm && mt == 4 && ((int64_t(routes) + 63) / 64) * row_tiles < saturation) mt = 2;
    const int lds_bytes = int(dynamic_lds_bytes(window, table_count, mt, dump, bf16_act));
    const int bm = 16 * mt;
    const int64_t minimum = (int64_t(routes) + bm - 1) / bm;
    int active = routes < experts ? routes : experts;
    int64_t items = dump ? experts : routed_bm ? active + (routes - active) / bm : minimum;
    const int64_t tiles = items * row_tiles;
    const bool dense = use_dense_grid(dump, routed_bm != 0, tiles);
    const int split_capacity = wgps * active_blocks_per_wgp(mt, dense);
    const int parts = dump ? 1 : canonical_parts(rows, groups);
    int splits = 1;
    if (!dump && routes && parts > 1) {
        // When all routes fit one M tile, reserve for the single-expert minimum and let
        // device code collapse slices from the live expert prefix.
        int64_t plan_tiles = routed_bm && routes <= bm ? minimum * row_tiles : tiles;
        splits = plan_splits(groups, p, rows, routes, wgps, split_capacity,
                             lds_bytes, gfx11, routed_bm != 0, plan_tiles, false, parts);
    }
    int carry_planes = dump ? 0 : carry_planes_folded(parts, splits, routed_bm != 0);
    // The command processor assigns each tile until the X grid exceeds the HIP work-item limit
    // or active per-block carry scratch exceeds the hardware LLC working-set budget.
    int64_t cap = split_capacity < splits ? 1 : split_capacity / splits;
    if (carry_planes > 0) {
        uint64_t bytes_per_block = uint64_t(carry_planes) * uint64_t(p) * uint64_t(mt)
                                   * 8u * launch_threads * sizeof(float);
        uint64_t llc_blocks = bytes_per_block ? default_llc_bytes(wgps) / bytes_per_block : 0u;
        int64_t target = cap;
        if (llc_blocks > uint64_t(target))
            target = llc_blocks > uint64_t(hip_max_x) ? hip_max_x : int64_t(llc_blocks);
        unsigned limit = clamp_grid_x(target, launch_threads);
        unsigned blocks = tiles <= limit ? unsigned(tiles) : limit;
        return {mt, splits, parts, split_capacity, wgps, tiles, blocks};
    }
    unsigned blocks = tiles <= hip_max_x ? unsigned(tiles) : clamp_grid_x(cap, launch_threads);
    return {mt, splits, parts, split_capacity, wgps, tiles, blocks};
}

}  // namespace tessera::rdna::a4
