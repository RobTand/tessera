#pragma once

#include "rdna_wmma.cuh"
#include <cmath>
#include <limits>
#include <type_traits>

namespace tessera::rdna {

constexpr unsigned launch_threads = 128;
constexpr int64_t hip_max_x = int64_t(hip_max_x_blocks(launch_threads));

TESSERA_RDNA_HD constexpr bool valid_producer_grid(unsigned blocks, int splits) {
    return blocks > 0 && blocks <= hip_max_x && splits > 0 && splits <= 32 &&
           (splits & (splits - 1)) == 0;
}

TESSERA_RDNA_HD constexpr unsigned reducer_chunks(int rows) {
    return rows > 0 ? (unsigned(rows) + launch_threads - 1) / launch_threads : 0u;
}

TESSERA_RDNA_HD constexpr unsigned reducer_grid_x(int rows, int64_t routes, int vec_width) {
    if (rows <= 0 || routes <= 0 || (vec_width != 1 && vec_width != 4)) return 0u;
    return clamp_grid_x(int64_t(reducer_chunks(rows)) * routes, launch_threads / unsigned(vec_width));
}

TESSERA_RDNA_HD constexpr unsigned sum_routes_grid_x(int64_t count) {
    if (count <= 0) return 0u;
    return clamp_grid_x((count - 1) / launch_threads + 1, launch_threads);
}

// Widest aligned vector for the token sum: 8 BF16 lanes (16 B) or 4 (8 B), else scalar.
TESSERA_RDNA_HD constexpr int sum_routes_vec_width(int width, uintptr_t routed, uintptr_t shared, uintptr_t out) {
    uintptr_t any = routed | shared | out;
    return (width % 8 == 0 && any % 16 == 0) ? 8 : (width % 4 == 0 && any % 8 == 0) ? 4 : 1;
}

// One block covers launch_threads * V columns of one token.
TESSERA_RDNA_HD constexpr unsigned sum_routes_chunks(int width, int vec_width) {
    return width > 0 ? (unsigned(width / vec_width) + launch_threads - 1) / launch_threads : 0u;
}

TESSERA_RDNA_HD constexpr unsigned sum_routes_blocks(int tokens, int width, int vec_width) {
    return sum_routes_grid_x(int64_t(tokens) * sum_routes_chunks(width, vec_width) * launch_threads);
}

// Each RDNA WGP pairs two 64 KiB CU LDS slices (128 KiB total).
// hipOccupancyMaxActiveBlocksPerMultiprocessor(..., 128, 0) reports the per-WGP wave/register
// cap (alu_blocks), whereas passing dynamic LDS > 0 divides by the 64 KiB per-block/per-CU limit
// rather than the WGP's 128 KiB LDS. Applying min(alu_blocks, 2 * floor(lds_per_cu / bytes))
// matches atomic-counter hardware residency probes on all probed power-of-two/8704 B sizes
// (gfx1151: 1024/8704/16384/32768/65536 B; gfx1201: 1024/4096/8192/16384/32768/65536 B;
// conservative at 16896 B where both GPUs reach 7/WGP), failing closed to 0 on non-positive inputs.
TESSERA_RDNA_HD constexpr int blocks_per_wgp(int alu_blocks, int lds_per_cu, int bytes) {
    if (alu_blocks <= 0 || lds_per_cu <= 0 || bytes <= 0) return 0;
    int lds_blocks = 2 * (lds_per_cu / bytes);
    return alu_blocks < lds_blocks ? alu_blocks : lds_blocks;
}

// Calibrated LLC/DRAM partial-traffic denominator relative to rate-4 weights at four blocks/WGP:
// 512 B FP32 partial write+read / 2560 B weight+seed reads = 1/5 at matched bandwidth; multiplying
// by measured LLC/DRAM bandwidth ratios gives ~13.04 on gfx1151 (589.63/226.05 = 2.61x MALL/DRAM)
// and ~6.77 on gfx1201 (827.26/610.91 = 1.35x Infinity Cache/GDDR6), empirically calibrated to
// 12 (gfx1151) and 6 (gfx1201) against dual-silicon sweeps in
// docs/measurements/2026-12-02-rdna-splitk-cost-model.md.
TESSERA_RDNA_HD constexpr int partial_cost_den(bool gfx11) {
    return gfx11 ? 12 : 6;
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

TESSERA_RDNA_HD constexpr int reducer_vec_width(int rows, uintptr_t out_addr, uintptr_t partials_addr) {
    return (rows % 4 == 0 && out_addr % 8 == 0 && partials_addr % 16 == 0) ? 4 : 1;
}

inline bool is_gfx1151(const char* gcn_arch_name) {
    return __builtin_strncmp(gcn_arch_name, "gfx1151", 7) == 0;
}

// Does [start, end) hold a byte of an output of `rows` rows of `width` bytes, `stride` bytes apart from `first`?
// A role's columns of a wider output leave the bytes between its rows to the other roles.
constexpr bool rows_overlap(uintptr_t first, int64_t rows, uintptr_t stride, uintptr_t width,
                            uintptr_t start, uintptr_t end) {
    if (rows <= 0 || !width || end <= start || end <= first || first + (rows - 1) * stride + width <= start)
        return false;
    if (start <= first) return true;
    const uintptr_t offset = start - first;  // inside a row, or in the gap before the next row
    return offset % stride < width || end - first > (offset / stride + 1) * stride;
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
    int lds_bytes = 0;
    int rho_den = 0;
    int partial_width = 1;  // 1 for FP32 (4 B), 2 for paired float2 (8 B).
};

// Single authoritative SplitCostSpec constructor shared by host planning, device routed collapse,
// and tests so lds_bytes, gfx11 partial_cost_den, and paired partial_width cannot drift.
TESSERA_RDNA_HD constexpr SplitCostSpec make_split_cost_spec(
    int groups, int projections, int rows, int routes, int wgps, int capacity,
    int max_splits, int lds_bytes, bool gfx11, bool paired) {
    return SplitCostSpec{groups, projections, rows, routes, wgps, capacity,
                         max_splits, 8, 0, lds_bytes, partial_cost_den(gfx11),
                         paired ? 2 : 1};
}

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

// Default hardware LLC working-set budget: 1.5 MiB per WGP (30 MiB on 20-WGP gfx1151,
// 48 MiB on 32-WGP gfx1201), shared by Split-K partial cost pricing and carry grid bounds.
TESSERA_RDNA_HD constexpr uint64_t default_llc_bytes(int wgps) {
    return wgps > 0 ? detail::sat_mul_u64(uint64_t(wgps), uint64_t(3) << 19) : 0u;
}

// Hardware-calibrated Split-K slice selector shared by host planning and device routed collapse.
// Evaluates power-of-two slice counts s with groups / s >= min_groups_per_slice using an exact
// integer-scaled objective in K-group units:
//
//   J(s) = G * ceil(T * s / C) / s + c_wave * ceil(T * s / C)
//          + [s > 1] * (c_launch / P + partial_width * mult(s) / rho_den * (ntiles * routes * s) / W)
//
// Empirically calibrated constants (provenance in docs/measurements/2026-12-02-rdna-splitk-cost-model.md):
//   - c_wave = 4 + lds_bytes / 4096 (per-wave LUT copy + barrier + epilogue cost)
//   - c_launch = 4 (reducer launch/sync floor, amortized over P projections)
//   - cache_bytes default = 1.5 MiB / WGP; partial_width = 1 (4 B FP32) or 2 (8 B paired float2)
//   - cache-resident partials (4 * partial_width * s * P * routes * rows <= cache_bytes) use
//     mult = 1 with rho_den = partial_cost_den(gfx11) (12 on gfx1151, 6 on gfx1201);
//     overflowing cache applies dram_mult = 4.
// Routed launches (Routed=true) return 1 when tiles >= capacity both because heterogeneous
// experts already fill every WGP and because tiles < capacity bounds waves <= s <= s_max <= 64,
// enabling an exact division-free doubling recurrence in 32x32->64 scalar arithmetic so
// choose_splits<true> emits zero integer division instructions.
template <bool Routed = false>
TESSERA_RDNA_HD constexpr int choose_splits(int64_t tiles, const SplitCostSpec& spec) {
    constexpr int c_launch = 4;
    constexpr int dram_mult = 4;
    if (tiles <= 0 || spec.groups <= 0 || spec.projections <= 0 || spec.rows <= 0 ||
        spec.routes <= 0 || spec.wgps <= 0 || spec.capacity <= 0 ||
        spec.max_splits <= 1 || spec.min_groups_per_slice <= 0 ||
        spec.rho_den <= 0 || (spec.partial_width != 1 && spec.partial_width != 2))
        return 1;
    if constexpr (Routed) {
        if (tiles >= spec.capacity) return 1;
    }
    const int c_wave = 4 + (spec.lds_bytes > 0 ? spec.lds_bytes >> 12 : 0);
    const int rho_den = spec.rho_den;
    int limit = spec.min_groups_per_slice == 8
        ? (spec.groups >> 3)
        : (spec.groups / spec.min_groups_per_slice);
    if (limit > spec.max_splits) limit = spec.max_splits;
    if (limit < 2) return 1;
    const int s_max = 1 << (31 - __builtin_clz(unsigned(limit)));

    if constexpr (Routed) {
        // Guaranteed overflow-free 32x32->64 exact path (all intermediates < 2^54 << 2^64,
        // including partial_width == 2 and capacity == INT32_MAX where rem < cap32 -> 2*rem < 2^32).
        if ((unsigned(spec.groups) | unsigned(spec.rows) | unsigned(spec.routes) |
             unsigned(spec.lds_bytes > 0 ? spec.lds_bytes : 0)) >= (1u << 20) ||
            unsigned(spec.wgps) >= (1u << 12) || unsigned(spec.projections) > 4u ||
            unsigned(rho_den) > 64u || s_max > 64)
            return 1;
        const uint32_t u_smax = uint32_t(s_max);
        const uint32_t u_pw = uint32_t(spec.partial_width);
        const uint32_t u_ntiles = ((uint32_t(spec.rows) - 1u) >> 6) + 1u;
        const uint32_t prod_scale = uint32_t(rho_den) * uint32_t(spec.projections) * uint32_t(spec.wgps);
        const uint32_t w_unit = uint32_t(c_wave) * u_smax;
        const uint64_t launch_cost = uint64_t(uint32_t(rho_den * c_launch) * uint32_t(spec.wgps) * u_smax);
        const uint64_t cache_bytes = spec.cache_bytes > 0
            ? uint64_t(spec.cache_bytes)
            : default_llc_bytes(spec.wgps);
        uint64_t p_cost_1 = uint64_t(u_pw * uint32_t(spec.projections) * u_ntiles * u_smax) * uint64_t(uint32_t(spec.routes));
        uint64_t p_bytes = uint64_t(4u * u_pw * uint32_t(spec.projections) * uint32_t(spec.rows)) * uint64_t(uint32_t(spec.routes));
        uint32_t gq = uint32_t(spec.groups) * u_smax;
        uint32_t q_ex = 0;
        uint32_t rem = uint32_t(tiles);
        const uint32_t cap32 = uint32_t(spec.capacity);

        int best_s = 1;
        uint64_t best_cost = ~uint64_t(0);
        for (int s = 1; ; s <<= 1) {
            const uint32_t waves = q_ex + (rem != 0u ? 1u : 0u);
            uint64_t cost = uint64_t(prod_scale * waves) * uint64_t(gq + w_unit);
            if (s > 1) {
                const uint64_t p_cost = p_bytes <= cache_bytes ? p_cost_1 : (p_cost_1 << 2);
                cost += launch_cost + p_cost;
            }
            if (s == 1 || cost < best_cost) {
                best_cost = cost;
                best_s = s;
            }
            if (s == s_max) break;
            gq >>= 1;
            p_cost_1 <<= 1;
            p_bytes <<= 1;
            q_ex <<= 1;
            rem <<= 1;
            if (rem >= cap32) {
                rem -= cap32;
                ++q_ex;
            }
        }
        return best_s;
    } else {
        const uint64_t u_tiles = uint64_t(tiles);
        const uint64_t u_cap = uint64_t(spec.capacity);
        const uint64_t u_groups = uint64_t(spec.groups);
        // Exact division-free objective bound: for T >= C, w(s) - w(1) >= floor(T/C) > (T - C)/C,
        // while K-loop saving G * (w(1) - w(s)/s) < G. Thus (T - C) * c_wave >= C * G forces s = 1.
        if (u_tiles >= u_cap &&
            detail::sat_mul_u64(u_tiles - u_cap, uint64_t(c_wave)) >=
                detail::sat_mul_u64(u_cap, u_groups))
            return 1;
        const uint64_t u_proj = uint64_t(spec.projections);
        const uint64_t u_wgps = uint64_t(spec.wgps);
        const uint64_t u_routes = uint64_t(spec.routes);
        const uint64_t u_rows = uint64_t(spec.rows);
        const uint64_t u_ntiles = (u_rows - 1) / 64 + 1;
        const uint64_t u_smax = uint64_t(s_max);
        const uint64_t u_rho = uint64_t(rho_den);
        const uint64_t u_cwave = uint64_t(c_wave);
        const uint64_t u_pw = uint64_t(spec.partial_width);
        const uint64_t cache_bytes = spec.cache_bytes > 0
            ? uint64_t(spec.cache_bytes)
            : default_llc_bytes(spec.wgps);
        const uint64_t prod_scale = detail::sat_mul_u64(u_rho, detail::sat_mul_u64(u_proj, u_wgps));
        const uint64_t launch_cost = detail::sat_mul_u64(
            detail::sat_mul_u64(u_rho, uint64_t(c_launch)), detail::sat_mul_u64(u_wgps, u_smax));
        const uint64_t partial_unit = detail::sat_mul_u64(
            detail::sat_mul_u64(u_pw, detail::sat_mul_u64(u_proj, u_smax)),
            detail::sat_mul_u64(u_ntiles, u_routes));
        const uint64_t partial_bytes_unit = detail::sat_mul_u64(
            detail::sat_mul_u64(uint64_t(4) * u_pw, u_proj),
            detail::sat_mul_u64(u_routes, u_rows));

        int best_s = 1;
        uint64_t best_cost = ~uint64_t(0);
        uint64_t q = u_smax;
        for (int s = 1; ; s *= 2, q >>= 1) {
            const uint64_t u_s = uint64_t(s);
            const uint64_t work = detail::sat_mul_u64(u_tiles, u_s);
            const uint64_t waves = work == ~uint64_t(0) ? ~uint64_t(0) : (work - 1) / u_cap + 1;
            const uint64_t k_part = detail::sat_mul_u64(detail::sat_mul_u64(u_groups, waves), q);
            const uint64_t w_part = detail::sat_mul_u64(
                detail::sat_mul_u64(u_cwave, waves), u_smax);
            uint64_t cost = detail::sat_mul_u64(prod_scale, detail::sat_add_u64(k_part, w_part));
            if (s > 1) {
                const uint64_t p_bytes = detail::sat_mul_u64(partial_bytes_unit, u_s);
                const uint64_t mult = p_bytes <= cache_bytes ? 1 : uint64_t(dram_mult);
                const uint64_t p_cost = detail::sat_mul_u64(partial_unit, detail::sat_mul_u64(mult, u_s));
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
}

// Fixed per-layer canonical K-partition count (power of two in 1..32) depending ONLY on
// static layer geometry (rows, groups), independent of batch size M, routing, or GPU capacity.
// Targets 256-block reference residency across 64-row output tiles (matching rdna_window's
// ntiles * parts <= 256 bound), subject to groups / parts >= 8.
TESSERA_RDNA_HD constexpr int canonical_parts(int rows, int groups) {
    if (rows <= 0 || groups < 16) return 1;
    int ntiles = (rows - 1) / 64 + 1;
    int limit = groups >> 3;
    if (limit > 32) limit = 32;
    int by_rows = 256 / ntiles;
    if (limit > by_rows) limit = by_rows;
    if (limit < 2) return 1;
    return 1 << (31 - __builtin_clz(unsigned(limit)));
}

TESSERA_RDNA_HD constexpr bool valid_canonical_parts(int parts, int groups, int splits, bool dump) {
    if (dump) return parts == 1 && splits == 1;
    if (parts <= 0 || parts > 32 || (parts & (parts - 1)) != 0) return false;
    if (parts > 1 && (groups <= 0 || (groups >> 3) < parts)) return false;
    return splits > 0 && splits <= parts && (splits & (splits - 1)) == 0;
}

// Number of per-block binary-tree carry planes required across all active (slice, level) slots:
//   - Dense: splits * log2(parts / splits) (0 when splits == parts).
//   - Routed: max over live power-of-two s <= planned_splits of s * log2(parts / s).
TESSERA_RDNA_HD constexpr int carry_planes_for(int parts, int planned_splits, bool routed) {
    if (parts <= 1 || planned_splits <= 0 || planned_splits > parts) return 0;
    if ((parts & (parts - 1)) != 0 || (planned_splits & (planned_splits - 1)) != 0) return 0;
    if (!routed) {
        return planned_splits * __builtin_ctz(unsigned(parts / planned_splits));
    }
    int best = 0;
    for (int s = 1; s <= planned_splits; s <<= 1) {
        int planes = s * __builtin_ctz(unsigned(parts / s));
        if (planes > best) best = planes;
    }
    return best;
}

// Number of per-block carry planes when surplus Y-slice blocks remain active via
// slice_block/work_range folding (W4A16 and W4A4):
//   - Dense: planned_splits * log2(parts / planned_splits) (0 when planned_splits == parts).
//   - Routed: planned_splits * log2(parts) (all planned_splits * blocks workgroups remain
//     active even when live routing collapses splits to 1).
TESSERA_RDNA_HD constexpr int carry_planes_folded(int parts, int planned_splits, bool routed) {
    if (parts <= 1 || planned_splits <= 0 || planned_splits > parts) return 0;
    if ((parts & (parts - 1)) != 0 || (planned_splits & (planned_splits - 1)) != 0) return 0;
    return routed ? planned_splits * __builtin_ctz(unsigned(parts))
                  : planned_splits * __builtin_ctz(unsigned(parts / planned_splits));
}

// The host plans at most max_splits (default 32) Split-K slices.
TESSERA_RDNA_HD constexpr int plan_splits(
    int groups, int projections, int rows, int routes, int wgps, int split_capacity,
    int lds_bytes, bool gfx11, bool routed, int64_t plan_tiles, bool paired = false,
    int max_splits = 32) {
    if (max_splits > 32) max_splits = 32;
    auto spec = make_split_cost_spec(groups, projections, rows, routes, wgps, split_capacity,
                                     max_splits, lds_bytes, gfx11, paired);
    return routed ? choose_splits<true>(plan_tiles, spec) : choose_splits<false>(plan_tiles, spec);
}

#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
template<int V>
__device__ __forceinline__ Vec<float, V> fadd_vec(Vec<float, V> a, Vec<float, V> b) {
    Vec<float, V> out;
    #pragma unroll
    for (int j = 0; j < V; ++j) out[j] = __fadd_rn(a[j], b[j]);
    return out;
}

template<int V>
__device__ __forceinline__ Vec<float, V> load_partial_vec(const float* src) {
    Vec<float, V> v;
    __builtin_memcpy(&v, __builtin_assume_aligned(src, sizeof(v)), sizeof(v));
    return v;
}

template<int S, int V>
__device__ __forceinline__ Vec<float, V> tree_reduce_fixed(const float* base, int64_t stride) {
    if constexpr (S == 2) {
        auto v0 = load_partial_vec<V>(base);
        auto v1 = load_partial_vec<V>(base + stride);
        return fadd_vec<V>(v0, v1);
    } else if constexpr (S == 4) {
        auto v0 = load_partial_vec<V>(base);
        auto v1 = load_partial_vec<V>(base + stride);
        auto v2 = load_partial_vec<V>(base + 2 * stride);
        auto v3 = load_partial_vec<V>(base + 3 * stride);
        return fadd_vec<V>(fadd_vec<V>(v0, v1), fadd_vec<V>(v2, v3));
    } else {
        static_assert(S == 8);
        auto v0 = load_partial_vec<V>(base);
        auto v1 = load_partial_vec<V>(base + stride);
        auto v2 = load_partial_vec<V>(base + 2 * stride);
        auto v3 = load_partial_vec<V>(base + 3 * stride);
        auto v4 = load_partial_vec<V>(base + 4 * stride);
        auto v5 = load_partial_vec<V>(base + 5 * stride);
        auto v6 = load_partial_vec<V>(base + 6 * stride);
        auto v7 = load_partial_vec<V>(base + 7 * stride);
        return fadd_vec<V>(fadd_vec<V>(fadd_vec<V>(v0, v1), fadd_vec<V>(v2, v3)),
                           fadd_vec<V>(fadd_vec<V>(v4, v5), fadd_vec<V>(v6, v7)));
    }
}

// Balanced binary FP32 pairwise reduction across power-of-two Split-K slices (1..32).
// Single authoritative implementation shared by W4A8, W4A16, and W4A4 reducers.
template<int V, bool AllowSingle = false>
__device__ __forceinline__ Vec<float, V> tree_reduce_slices(const float* base, int64_t stride, int splits) {
    if constexpr (AllowSingle) {
        if (splits == 1) return load_partial_vec<V>(base);
    }
    if (splits == 2) return tree_reduce_fixed<2, V>(base, stride);
    if (splits == 4) return tree_reduce_fixed<4, V>(base, stride);
    if (splits == 8) return tree_reduce_fixed<8, V>(base, stride);
    int nchunks = splits >> 3;
    Vec<float, V> c0{}, c1{}, root{};
    #pragma clang loop unroll(disable)
    for (int ch = 0; ch < nchunks; ++ch) {
        auto v = tree_reduce_fixed<8, V>(base + int64_t(ch * 8) * stride, stride);
        if ((ch & 1) == 0) { c0 = v; continue; }
        v = fadd_vec<V>(c0, v);
        if ((ch & 2) == 0) { c1 = v; continue; }
        root = fadd_vec<V>(c1, v);
    }
    return nchunks == 2 ? c1 : root;
}

// Routed kernels and reducers use the host cost model, with the host reservation as the limit.
template <int P, bool Paired = false, class Params>
__device__ __forceinline__ int routed_live_splits(const Params& p, unsigned items, unsigned tiles,
                                                  int planned_splits) {
#if defined(TESSERA_RDNA_GFX11)
    constexpr bool kGfx11 = true;
#else
    constexpr bool kGfx11 = false;
#endif
    auto spec = make_split_cost_spec(p.groups, P, p.rows, p.routes, p.wgps, p.split_capacity,
                                     planned_splits, p.lds_bytes, kGfx11, Paired);
    return choose_splits<true>(int64_t(items) * tiles, spec);
}

// The bits of one wave of a rate-R group for the W4A16 and W4A8 decoders.
template<int R, bool Stream>
__device__ __forceinline__ uint64_t wire_bits(const uint32_t* words, int wave) {
#if defined(TESSERA_RDNA_GFX12)
    if constexpr (R == 4 && Stream) return __builtin_nontemporal_load(words);
#endif
    unsigned offset = (wave * (8 * R)) & 31;
    uint64_t bits = words[0] >> offset;
    if (offset + 8 * R > 32) bits |= uint64_t(words[32]) << (32 - offset);
    if (offset + 8 * R > 64) bits |= uint64_t(words[64]) << (64 - offset);
    return bits;
}

struct WaveHistorySource {
    const uint32_t* plane;
    int wave;
    bool use_seed;
};

__device__ __forceinline__ WaveHistorySource wave_history_source(
        const uint32_t* plane, int64_t tile_stride, int tile, int wave, bool compact) {
    // Only wave zero of a later tile can step back one tile.
    return {tile && !wave ? plane - tile_stride : plane, wave ? wave - 1 : 3,
            !compact || (!tile && !wave)};
}

template<int R>
__device__ __forceinline__ Vec<uint16_t, 8> load_wave_history(
        const uint32_t* prev_words, int prev_wave, const int16_t* seed, bool use_seed, int lane, int window,
        bool check_lane = true) {
    Vec<uint16_t, 8> history{};
    if (check_lane && ((lane & 15) + 1) * R >= window) return history;
    if (use_seed) {
        __builtin_memcpy(&history, __builtin_assume_aligned(seed, 16), 16);
        return history;
    }
    // Lane zero inserts R new bits. Only the last ceil((L-R)/R) codes can survive.
    const int taps = (window - 1) / R;
    const int pwave = __builtin_amdgcn_readfirstlane(prev_wave);
    auto append = [&](int t) {
        uint64_t bits = wire_bits<R, false>(prev_words + (lane & 16) + (15 - t), pwave);
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            history[j] |= uint16_t(unsigned((bits >> (j * R)) & ((1u << R) - 1)) << (t * R));
    };
    if constexpr (R == 4 || R >= 7) {
        #pragma unroll
        for (int t = 0; t < (14 - 1) / R; ++t)
            if (t < taps) append(t);
    } else {
        #pragma clang loop unroll(disable)
        for (int t = 0; t < taps; ++t) append(t);
    }
    return history;
}

template<int Past>
__device__ __forceinline__ unsigned previous(unsigned x) {
    // DPP row_shr zeroes the first Past lanes of each 16-lane row.
    return __builtin_amdgcn_mov_dpp(x, 0x110 + Past, 15, 15, true);
}

template<int Next>
__device__ __forceinline__ unsigned following(unsigned x) {
    // DPP row_shl zeroes the last Next lanes of each 16-lane row.
    return __builtin_amdgcn_mov_dpp(x, 0x100 + Next, 15, 15, true);
}

// Reconstruct all 16 lanes' R=4 16-bit windows (pairs/older) from this wave's 32-bit code word
// `cur` and the previous wave's tail word `w` loaded at `(lane & 16) + 12 + (lane & 3)`
// (u=1: row -3, u=2: row -2, u=3: row -1). Straight-line full-wave DPP + mask (no branch)
// so lanes 2..3 always populate p0/p1 before following<2> reads them, and load() stays waitcnt-free.
__device__ __forceinline__ void r4_windows_from_prev(
        uint32_t cur, uint32_t w, int lane, uint32_t pairs[2], uint32_t older[2]) {
    constexpr uint32_t nibble_mask = 0x0f0f0f0f;
    const unsigned u = lane & 15;
    const uint32_t m0 = -uint32_t(u == 0);
    const uint32_t m2 = -uint32_t(u < 2);
    // previous<1>(cur) is zero at u==0 and previous<2>(pairs) is zero at u<2 (bound_ctrl=true).
    const uint32_t prev = previous<1>(cur) | (following<3>(w) & m0);
    pairs[0] = (cur & nibble_mask) | ((prev & nibble_mask) << 4);
    pairs[1] = ((cur >> 4) & nibble_mask) | (prev & ~nibble_mask);
    const uint32_t w_prev = previous<1>(w);
    const uint32_t p0 = (w & nibble_mask) | ((w_prev & nibble_mask) << 4);
    const uint32_t p1 = ((w >> 4) & nibble_mask) | (w_prev & ~nibble_mask);
    older[0] = previous<2>(pairs[0]) | (following<2>(p0) & m2);
    older[1] = previous<2>(pairs[1]) | (following<2>(p1) & m2);
}
#endif

// Route tables for every routed binding: one stable counting sort of [tokens, top_k] expert IDs.
// An optional inverse maps each expert ID to its storage ID. Bin E counts out-of-range IDs and
// storage IDs, so no scatter sees them. The table tensors equal
// routed_class_dispatch._rdna_route_planes bit for bit; peak is int32.
constexpr int route_widths = 4;              // prefix rows for superblock widths 8 << r
constexpr int route_lds_bytes = 65536;       // RDNA workgroup LDS
constexpr int route_lds_words = route_lds_bytes / 4;  // in int32 cursors
constexpr int route_max_waves = 32;          // 1024 threads
constexpr int route_max_experts = route_lds_words - 1;
constexpr int route_max_top_k = 16;

enum RouteWeight : int { route_fp32, route_bf16, route_fp16 };
enum RouteScore : int { route_score_sigmoid, route_score_softmax };

struct RoutePack {
    const void* ids;      // int32 or int64 [routes]
    const void* weights;  // RouteWeight [routes]
    const int32_t* inverse;  // [E] storage ID of each expert ID, or nullptr
    int32_t* offsets;     // [bins]
    int32_t* sorted;      // [routes]
    float* rw;            // [routes]
    int32_t* prefixes;    // [route_widths, bins]
    bool* valid;          // every ID lies in [0, E)
    int32_t* peak;        // largest expert count, or -1 when an ID is out of range
    int64_t routes, segment;
    int bins, key_bits, weight;
    bool ids64;
};

// Phases 1 and 3 walk routes / (32 W) chunks per wave. Phase 2 reads W cursors per bin.
// Their sum is least near W = sqrt(routes / bins), bounded by the workgroup and its LDS.
TESSERA_RDNA_HD constexpr int route_waves(int64_t routes, int bins) {
    if (bins < 2 || bins > route_lds_words || routes < 0) return 0;
    int cap = route_lds_words / bins < route_max_waves ? route_lds_words / bins : route_max_waves;
    int waves = 1;
    while (waves < cap && int64_t(waves) * waves * bins < routes) ++waves;
    return waves;
}

// Routes per wave: whole 32-lane chunks, so every chunk loop is uniform across its wave.
TESSERA_RDNA_HD constexpr int64_t route_segment(int64_t routes, int waves) {
    return ((routes + waves - 1) / waves + 31) & ~int64_t(31);
}

// Router logits to route tables: each token keeps its top_k experts, then one RoutePack sort.
struct TopkRoute {
    const void* logits;  // RouteWeight [tokens, experts]
    const float* bias;   // [experts] added to the selection score only, or nullptr
    int64_t tokens;
    int experts, top_k, logit, score;
    bool renormalize;
    float scale;         // routed_scaling_factor
};

// Fused top-k route LDS: W cursor rows, then an FP32 weight and a uint16 key for every route.
TESSERA_RDNA_HD constexpr int64_t topk_route_lds_bytes(int waves, int64_t routes, int bins) {
    return 4 * int64_t(waves) * bins + ((6 * routes + 3) & ~int64_t(3));
}

// Phase 2 of the fused kernel runs in wave 0 alone: it scans every wave's cursor row in W * ceil(bins / 32)
// serial steps. Forced timings on gfx1201 and gfx1151 at E=128 and E=256 (#2588) find fused faster at
// 80 steps or fewer and the split path faster from 144, so fused runs only where it was measured to win.
constexpr int64_t topk_fused_scan_steps = 80;

// The fused kernel takes one wave per token, or 0 to route the split path. Phase 1 picks a wave's
// tokens one after another, and one more pick (about 5 us at E=256 top_k=8 on gfx1201 and gfx1151)
// costs more than the split path's extra launch and global round trip (2 to 4 us), so two
// tokens per wave already lose. The wave-0 scan then bounds how many waves fused may take.
TESSERA_RDNA_HD constexpr int topk_route_waves(int64_t tokens, int64_t routes, int bins) {
    if (bins < 2 || bins > route_lds_words || tokens < 0 || routes < 0) return 0;
    const int64_t waves = tokens > 1 ? tokens : 1;
    const bool fits = waves <= route_max_waves && waves * ((bins + 31) / 32) <= topk_fused_scan_steps &&
                      topk_route_lds_bytes(int(waves), routes, bins) <= route_lds_bytes;
    return fits ? int(waves) : 0;
}

TESSERA_RDNA_HD constexpr unsigned route_superblocks(unsigned count, int row) {
    return (count + (8u << row) - 1) >> (row + 3);
}

// Peers are the lanes that hold this lane's key; the highest one owns the cursor update.
TESSERA_RDNA_HD constexpr int route_rank(unsigned peers, int lane) {
    return __builtin_popcount(peers & ((1u << lane) - 1));
}
TESSERA_RDNA_HD constexpr int route_leader(unsigned peers) { return 31 - __builtin_clz(peers); }

// Vocabulary gather for a dense E = P = 1 stack. One Wave32 block owns one (token, sorted K-group
// slot) item; items fill the X grid and blocks stride over them. Offsets are int64 at every vocabulary.
constexpr unsigned gather_threads = 32;

struct GatherArgs {
    const void* ids;  // int32 or int64 [tokens]
    uint16_t* out;    // BF16 [tokens, 16 * slots]
    int64_t tokens;
    int64_t words_numel;
    int slots, rows;
    bool ids64;
};

TESSERA_RDNA_HD constexpr unsigned gather_blocks(int64_t tokens, int slots) {
    return tokens > 0 && slots > 0 && tokens <= INT64_MAX / slots ? clamp_grid_x(tokens * slots, gather_threads) : 0u;
}

constexpr bool valid_window_seeds(int rows, int64_t seed_tiles, int64_t seed_waves) {
    return rows > 0 && ((seed_tiles == 1 && seed_waves == 1) ||
                        (seed_tiles == (rows - 1) / 64 + 1 && seed_waves == 4));
}

// Full Wave32 seed rows [tiles, groups, 4 waves, 16 columns] and A4 slots [tiles, groups] of one row.
TESSERA_RDNA_HD constexpr int64_t gather_seed(int row, int groups, int slot) {
    return ((int64_t(row >> 6) * groups + slot) * 4 + ((row >> 4) & 3)) * 16;
}
TESSERA_RDNA_HD constexpr int64_t gather_tile_slot(int row, int groups, int slot) {
    return int64_t(row >> 6) * groups + slot;
}
// Last rows of the LFM2.5 (128,000 x 2,048) and Qwen (248,320 x 5,120) vocabularies. Output offsets
// (tokens x columns) pass 2^31 for a long prefill, and the grid clamps instead of wrapping.
static_assert(gather_seed(127999, 128, 127) == ((1999LL * 128 + 127) * 4 + 3) * 16);
static_assert(gather_seed(248319, 320, 319) == ((3879LL * 320 + 319) * 4 + 3) * 16);
static_assert(gather_tile_slot(248319, 320, 319) == 3879LL * 320 + 319);
static_assert(gather_blocks(int64_t(1) << 40, 320) == UINT32_MAX / gather_threads && !gather_blocks(0, 128));

#if defined(__HIPCC__)
// The activation row of route pos: its token (mode 0), its sorted position (1) or its flat slot (2).
template<class Args>
__device__ __forceinline__ int arow(const Args& p, int pos, int flat) {
    return p.a_row_mode == 1 ? pos : (p.a_row_mode == 0 ? int(unsigned(flat) / unsigned(p.top_k)) : flat);
}

// The last expert whose prefix entry is at or below item.
__device__ __forceinline__ int expert_for(const int* prefix, int experts, unsigned item) {
    int lo = 0;
    while (lo + 1 < experts) {
        int mid = lo + (experts - lo) / 2;
        if (prefix[mid] <= item) lo = mid;
        else experts = mid;
    }
    return lo;
}

// Sorted rates make equality with R over a prefix monotonic.
__device__ __forceinline__ int run_end(const int* prefix, int s, int last, int r) {
    if (int64_t(last - s) * r == prefix[last] - prefix[s]) return last;
    int lo = s + 1, hi = last;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (prefix[mid + 1] - prefix[mid] == r) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// The bin of expert ID id: its storage ID, or the sentinel bin E when either is out of range.
__device__ __forceinline__ int route_bin(const RoutePack& p, int64_t id) {
    const int experts = p.bins - 1;
    if (id < 0 || id >= experts) return experts;
    if (!p.inverse) return int(id);
    const int stored = p.inverse[id];
    return stored >= 0 && stored < experts ? stored : experts;
}

__device__ __forceinline__ int route_key(const RoutePack& p, int64_t i) {
    return route_bin(p, p.ids64 ? static_cast<const int64_t*>(p.ids)[i] : static_cast<const int32_t*>(p.ids)[i]);
}

// Equal to torch's .to(torch.float32) for each dtype.
__device__ __forceinline__ float route_float(const void* data, int type, int64_t i) {
    if (type == route_bf16) return __uint_as_float(unsigned(static_cast<const uint16_t*>(data)[i]) << 16);
    if (type == route_fp16) return float(static_cast<const _Float16*>(data)[i]);
    return static_cast<const float*>(data)[i];
}

__device__ __forceinline__ float route_weight(const RoutePack& p, int64_t i) {
    return route_float(p.weights, p.weight, i);
}

__device__ __forceinline__ unsigned route_peers(int key, bool active, int key_bits) {
    unsigned peers = __builtin_amdgcn_ballot_w32(active);
    for (int b = 0; b < key_bits; ++b) {
        bool bit = (key >> b) & 1;
        unsigned set = __builtin_amdgcn_ballot_w32(bit);
        peers &= bit ? set : ~set;
    }
    return peers;
}

__device__ __forceinline__ unsigned route_lane(unsigned v, int lane) {
    return unsigned(__builtin_amdgcn_ds_bpermute(int(unsigned(lane) << 2), int(v)));
}

// One workgroup of W waves; this wave owns routes [begin, end), and wave order is flat order.
// key(i) and weight(i) read route i.
// 1. Each wave counts its routes per bin in its own LDS row.
// 2. Wave 0 scans the bins in 32-bin rounds. It writes offsets and the four prefix rows,
//    and turns each row into the first sorted slot of that wave's routes in that bin.
// 3. Each wave walks its routes in flat order. Equal keys in one chunk take consecutive
//    slots in lane order, so slots ascend with the flat index in every bin (stable).
template<class Key, class Weight>
__device__ __forceinline__ void route_pack_waves(const RoutePack& p, int32_t* cursors, int64_t begin,
                                                 int64_t end, Key key, Weight weight) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, waves = blockDim.x >> 5, bins = p.bins;
    for (int j = threadIdx.x; j < waves * bins; j += blockDim.x) cursors[j] = 0;
    __syncthreads();
    int32_t* own = cursors + wave * bins;
    for (int64_t i = begin + lane; i < end; i += 32) atomicAdd(&own[key(i)], 1);
    __syncthreads();
    if (wave == 0) {
        unsigned carry[1 + route_widths] = {};
        int peak = 0;
        bool bad = false;
        for (int first = 0; first < bins; first += 32) {
            const int b = first + lane;
            unsigned count = 0;
            if (b < bins)
                for (int w = 0; w < waves; ++w) count += unsigned(cursors[w * bins + b]);
            unsigned term[1 + route_widths], sum[1 + route_widths];
            term[0] = count;
            for (int r = 0; r < route_widths; ++r) term[r + 1] = route_superblocks(count, r);
            for (int k = 0; k <= route_widths; ++k) sum[k] = term[k];
            for (int d = 1; d < 32; d <<= 1)
                for (int k = 0; k <= route_widths; ++k) {
                    unsigned lower = route_lane(sum[k], lane >= d ? lane - d : 0);
                    if (lane >= d) sum[k] += lower;
                }
            if (b < bins) {
                unsigned slot = carry[0] + sum[0] - term[0];
                p.offsets[b] = int32_t(slot);
                for (int r = 0; r < route_widths; ++r)
                    p.prefixes[r * bins + b] = int32_t(carry[r + 1] + sum[r + 1] - term[r + 1]);
                for (int w = 0; w < waves; ++w) {
                    unsigned c = unsigned(cursors[w * bins + b]);
                    cursors[w * bins + b] = int32_t(slot);
                    slot += c;
                }
                if (b < bins - 1) peak = int(count) > peak ? int(count) : peak;
                else bad = count != 0;
            }
            for (int k = 0; k <= route_widths; ++k) carry[k] += route_lane(sum[k], 31);
        }
        for (int d = 16; d; d >>= 1) {
            int other = int(route_lane(unsigned(peak), lane ^ d));
            peak = other > peak ? other : peak;
        }
        bool valid = __builtin_amdgcn_ballot_w32(bad) == 0;
        if (lane == 0) {
            *p.valid = valid;
            *p.peak = valid ? peak : -1;
        }
    }
    __syncthreads();
    for (int64_t base = begin; base < end; base += 32) {
        const int64_t i = base + lane;
        const bool active = i < end;
        const int k = active ? key(i) : 0;
        const unsigned peers = route_peers(k, active, p.key_bits);
        const int leader = active ? route_leader(peers) : lane;
        unsigned slot = 0;
        if (active && leader == lane) {
            slot = unsigned(own[k]);
            own[k] = int32_t(slot + __builtin_popcount(peers));
        }
        __builtin_amdgcn_wave_barrier();
        slot = route_lane(slot, leader) + route_rank(peers, lane);
        if (active) {
            p.sorted[slot] = int32_t(i);
            p.rw[slot] = weight(i);
        }
    }
}

// Wave w owns routes [w * segment, (w + 1) * segment).
__global__ __launch_bounds__(route_max_waves * 32) void route_pack_kernel(RoutePack p) {
    extern __shared__ int32_t cursors[];  // [waves, bins]
    const int64_t begin = (threadIdx.x >> 5) * p.segment;
    const int64_t end = p.routes < begin + p.segment ? p.routes : begin + p.segment;
    route_pack_waves(p, cursors, begin, end, [&](int64_t i) { return route_key(p, i); },
                     [&](int64_t i) { return route_weight(p, i); });
}

inline hipError_t route_pack(RoutePack p, hipStream_t stream) {
    const int waves = route_waves(p.routes, p.bins);
    if (!waves) return hipErrorInvalidValue;
    p.segment = route_segment(p.routes, waves);
    hipLaunchKernelGGL(route_pack_kernel, dim3(1), dim3(32 * waves), size_t(waves) * p.bins * sizeof(int32_t),
                       stream, p);
    return hipGetLastError();
}

__device__ __forceinline__ uint16_t add_shared(float acc, uint16_t shared) {
    return round_bf16(__fadd_rn(widen(shared), widen(round_bf16(acc))));
}

__device__ __forceinline__ uint16_t finish_sum(float acc, const uint16_t* shared, int64_t at) {
    return shared ? add_shared(acc, shared[at]) : round_bf16(acc);
}

// out[t] = round(round(sum_j routed[t, j]) + shared[t]) with V adjacent columns per lane. A block
// owns launch_threads * V columns of one token, so the token index is uniform and costs no division
// per element. The caller picks V from sum_routes_vec_width, which guarantees alignment.
template<int V>
__global__ void sum_routes_kernel(const uint16_t* routed, const uint16_t* shared, uint16_t* out,
                                  int tokens, int top_k, int width, unsigned chunks) {
#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
    for (uint64_t block = blockIdx.x; block < uint64_t(tokens) * chunks; block += gridDim.x) {
        int64_t t = block / chunks, col = ((block % chunks) * blockDim.x + threadIdx.x) * V;
        if (col >= width) continue;
        Vec<float, V> acc{};
        for (int j = 0; j < top_k; ++j) {
            Vec<uint16_t, V> route;
            __builtin_memcpy(&route, __builtin_assume_aligned(routed + (t * top_k + j) * width + col, sizeof(route)),
                             sizeof(route));
            #pragma unroll
            for (int k = 0; k < V; ++k) acc[k] = __fadd_rn(acc[k], widen(route[k]));
        }
        int64_t at = t * width + col;
        Vec<uint16_t, V> result, add{};
        if (shared) __builtin_memcpy(&add, __builtin_assume_aligned(shared + at, sizeof(add)), sizeof(add));
        #pragma unroll
        for (int k = 0; k < V; ++k) result[k] = shared ? add_shared(acc[k], add[k]) : round_bf16(acc[k]);
        __builtin_memcpy(__builtin_assume_aligned(out + at, sizeof(result)), &result, sizeof(result));
    }
#endif
}

// decode(row, slot, out_row, lane) runs on all 32 lanes, so DPP decoders see a full wave. It returns
// false when gather_slot refuses the slot. A block that decodes nothing zeroes the 16 columns of its
// own index, so an ID outside [0, rows) zeroes its output row and reads no weight plane.
template<class Decode>
__device__ __forceinline__ void gather_rows(const GatherArgs& g, Decode decode) {
    const uint64_t items = uint64_t(g.tokens) * unsigned(g.slots);
    const int lane = threadIdx.x;
    for (uint64_t item = blockIdx.x; item < items; item += gridDim.x) {
        const int64_t token = int64_t(item / unsigned(g.slots));
        const int slot = int(item % unsigned(g.slots));
        const int64_t id = g.ids64 ? static_cast<const int64_t*>(g.ids)[token] : static_cast<const int32_t*>(g.ids)[token];
        const int row = __builtin_amdgcn_readfirstlane(id >= 0 && id < g.rows ? int(id) : -1);
        uint16_t* out = g.out + token * (int64_t(g.slots) * 16);
        if (row < 0 || !decode(row, slot, out, lane)) {
            if (lane < 2) {
                const uint4 zero = make_uint4(0, 0, 0, 0);
                __builtin_memcpy(__builtin_assume_aligned(out + 16 * slot + 8 * lane, 16), &zero, sizeof(zero));
            }
        }
    }
}

struct GatherSlot { int orig, rate; int64_t eo0, p0, total_rate; };

// The original K group, the rate and the word span of sorted slot `slot`. check_rdna_indices proves
// the index planes at preparation. These O(1) bounds only keep a plane that changes after a graph
// capture from a read or a write outside the planes.
__device__ __forceinline__ bool gather_slot(
    const int32_t* kperm, const int32_t* prefix, const int64_t* expert_offsets, const void* words,
    int64_t words_numel, int rows, int groups, int slot, int words_per_slot_rate, bool align16, GatherSlot& s) {
    const int orig = kperm[slot];
    const int64_t eo0 = expert_offsets[0], eo1 = expert_offsets[1];
    const int64_t tiles = (int64_t(rows) + 63) >> 6;
    const int64_t total_rate = prefix[groups];
    const int64_t p0 = prefix[slot], r = prefix[slot + 1] - p0;
    // 0 <= eo0 <= eo1 <= words_numel keeps eo1 - eo0 in range. Without eo0 <= eo1 it can wrap to the word span.
    if (unsigned(orig) >= unsigned(groups) || eo0 < 0 || eo0 > eo1 || eo1 > words_numel || p0 < 0 || r < 1 || r > 8 ||
        p0 + r > total_rate || tiles * total_rate * words_per_slot_rate != eo1 - eo0) return false;
    if (align16 && ((reinterpret_cast<uintptr_t>(words) + size_t(eo0) * sizeof(int32_t)) & 15) != 0)
        return false;
    s = {orig, int(r), eo0, p0, total_rate};
    return true;
}

template<class Params>
inline hipError_t gather_launch(void (*kernel)(Params, GatherArgs), const Params& p, const GatherArgs& g,
                                hipStream_t stream) {
    if (!g.tokens) return hipSuccess;
    const unsigned blocks = gather_blocks(g.tokens, g.slots);
    if (!blocks || g.rows <= 0) return hipErrorInvalidConfiguration;
    hipLaunchKernelGGL(kernel, dim3(blocks), dim3(gather_threads), 0, stream, p, g);
    return hipGetLastError();
}

inline hipError_t sum_routes(const uint16_t* routed, const uint16_t* shared, uint16_t* out, int tokens,
                             int top_k, int width, hipStream_t stream) {
    if (tokens <= 0 || width <= 0) return hipSuccess;
    auto launch = [&](auto tag) {
        constexpr int V = decltype(tag)::value;
        hipLaunchKernelGGL(sum_routes_kernel<V>, dim3(sum_routes_blocks(tokens, width, V)), dim3(launch_threads),
                           0, stream, routed, shared, out, tokens, top_k, width, sum_routes_chunks(width, V));
        return hipGetLastError();
    };
    switch (sum_routes_vec_width(width, uintptr_t(routed), uintptr_t(shared), uintptr_t(out))) {
        case 8: return launch(std::integral_constant<int, 8>{});
        case 4: return launch(std::integral_constant<int, 4>{});
        default: return launch(std::integral_constant<int, 1>{});
    }
}
__device__ __forceinline__ uint64_t route_lane64(uint64_t v, int lane) {
    return uint64_t(route_lane(unsigned(v >> 32), lane)) << 32 | route_lane(unsigned(v), lane);
}

// Selection order, larger first: a number beats NaN, a larger score wins, and the lower expert
// wins a tie (+0 equals -0). Keys are unique per expert. Zero is below every key.
__device__ __forceinline__ uint64_t route_order(float score, int expert) {
    const unsigned bits = score == 0.f ? 0u : __float_as_uint(score);
    const unsigned order = score != score ? 1u : bits >> 31 ? ~bits : bits | 0x80000000u;
    return uint64_t(order) << 32 | ~unsigned(expert);
}

// Scores are FP32, in the order of routed_class_dispatch._rdna_topk_route_planes. Sigmoid is
// 1 / (1 + exp(-x)). Softmax is exp(x - shift) / denom: lane l sums experts l, l + 32, ... and the
// lane sums fold by xor, so every lane holds the same denom. Every lane of the wave must call it.
struct RouteSoftmax { float shift, denom; };

__device__ __forceinline__ RouteSoftmax route_softmax(const TopkRoute& r, int64_t row) {
    const int lane = threadIdx.x & 31;
    RouteSoftmax s{-INFINITY, 0.f};
    if (r.score != route_score_softmax) return s;
    for (int e = lane; e < r.experts; e += 32) s.shift = fmaxf(s.shift, route_float(r.logits, r.logit, row + e));
    for (int d = 16; d; d >>= 1) s.shift = fmaxf(s.shift, __uint_as_float(route_lane(__float_as_uint(s.shift), lane ^ d)));
    for (int e = lane; e < r.experts; e += 32) s.denom += expf(route_float(r.logits, r.logit, row + e) - s.shift);
    for (int d = 16; d; d >>= 1) s.denom += __uint_as_float(route_lane(__float_as_uint(s.denom), lane ^ d));
    return s;
}

__device__ __forceinline__ float route_score(const TopkRoute& r, RouteSoftmax s, int64_t row, int e) {
    const float x = route_float(r.logits, r.logit, row + e);
    return r.score == route_score_softmax ? expf(x - s.shift) / s.denom : 1.f / (1.f + expf(-x));
}

struct RoutePick { int id; float weight; };

// Eight 32-expert chunks hold every expert of an E <= 256 router (Qwen4-35B-A3B has E = 256).
constexpr int route_held_chunks = 8;

// One wave routes token t: top_k successive maxima of the selection order, their unbiased scores
// summed in rank order, then renormalized and scaled. Lane r < top_k returns rank r.
// Every lane runs every cross-lane step.
__device__ __forceinline__ RoutePick route_topk(const TopkRoute& r, int64_t t) {
    const int lane = threadIdx.x & 31, experts = r.experts;
    const int64_t row = t * experts;
    const RouteSoftmax softmax = route_softmax(r, row);
    auto order = [&](int e, float& score) {
        score = route_score(r, softmax, row, e);
        return route_order(r.bias ? score + r.bias[e] : score, e);
    };
    // Experts below 32 * route_held_chunks are scored once and keep key and score in registers
    // across ranks (three VGPRs each). Later experts are scored again at every rank.
    uint64_t held[route_held_chunks];
    float held_score[route_held_chunks] = {};
    #pragma unroll
    for (int c = 0; c < route_held_chunks; ++c)
        held[c] = lane + 32 * c < experts ? order(lane + 32 * c, held_score[c]) : 0;
    uint64_t last = ~uint64_t(0);
    float sum = 0.f;
    RoutePick pick{0, 0.f};
    for (int k = 0; k < r.top_k; ++k) {
        uint64_t best = 0;
        float best_score = held_score[0];
        #pragma unroll
        for (int c = 0; c < route_held_chunks; ++c) {
            if (held[c] < last && held[c] > best) {
                best = held[c];
                best_score = held_score[c];
            }
        }
        for (int e = lane + 32 * route_held_chunks; e < experts; e += 32) {
            float score;
            const uint64_t key = order(e, score);
            if (key < last && key > best) {
                best = key;
                best_score = score;
            }
        }
        uint64_t win = best;
        for (int d = 16; d; d >>= 1) {
            const uint64_t other = route_lane64(win, lane ^ d);
            win = other > win ? other : win;
        }
        const int owner = __builtin_ctz(__builtin_amdgcn_ballot_w32(best == win));
        const float score = __uint_as_float(route_lane(__float_as_uint(best_score), owner));
        sum += score;
        if (lane == k) pick = {int(~unsigned(win)), score};
        last = win;
    }
    if (r.renormalize && sum == 0.f) {
        // Softmax loses a common offset. Where exp(-x) overflowed, log(sigmoid(x)) rounds to x.
        const float x = lane < r.top_k ? route_float(r.logits, r.logit, row + pick.id) : -INFINITY;
        float shift = x;
        for (int d = 16; d; d >>= 1)
            shift = fmaxf(shift, __uint_as_float(route_lane(__float_as_uint(shift), lane ^ d)));
        pick.weight = expf(x - shift);
        for (int k = 0; k < r.top_k; ++k)
            sum += __uint_as_float(route_lane(__float_as_uint(pick.weight), k));
    }
    if (r.renormalize) pick.weight /= sum;
    if (r.scale != 1.f) pick.weight *= r.scale;
    return pick;
}

// One workgroup. Wave w routes token w (topk_route_waves gives one wave per token) into LDS keys and
// weights, then route_pack_waves sorts them, so the tables equal route_pack of the same picks.
__global__ __launch_bounds__(route_max_waves * 32) void topk_route_pack_kernel(TopkRoute r, RoutePack p) {
    extern __shared__ int32_t cursors[];  // [waves, bins], then weights [routes] FP32, keys [routes] uint16
    const int lane = threadIdx.x & 31, top_k = r.top_k;
    float* weights = reinterpret_cast<float*>(cursors + (blockDim.x >> 5) * p.bins);
    uint16_t* keys = reinterpret_cast<uint16_t*>(weights + p.routes);
    const int64_t t = threadIdx.x >> 5;
    const bool live = t < r.tokens;
    if (live) {
        const RoutePick pick = route_topk(r, t);
        if (lane < top_k) {
            keys[t * top_k + lane] = uint16_t(route_bin(p, pick.id));
            weights[t * top_k + lane] = pick.weight;
        }
    }
    route_pack_waves(p, cursors, live ? t * top_k : 0, live ? (t + 1) * top_k : 0,
                     [&](int64_t i) { return int(keys[i]); }, [&](int64_t i) { return weights[i]; });
}

// The split path writes the same picks to global [tokens, top_k], one wave per token.
__global__ __launch_bounds__(launch_threads) void topk_select_kernel(TopkRoute r, int32_t* ids, float* weights) {
    const int lane = threadIdx.x & 31, top_k = r.top_k;
    const int64_t stride = int64_t(gridDim.x) * (blockDim.x >> 5);
    for (int64_t t = int64_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5); t < r.tokens; t += stride) {
        const RoutePick pick = route_topk(r, t);
        if (lane < top_k) {
            ids[t * top_k + lane] = pick.id;
            weights[t * top_k + lane] = pick.weight;
        }
    }
}

// One launch when topk_route_waves gives each token its own wave (topk_route_waves > 0).
inline hipError_t topk_route_pack_fused(TopkRoute r, RoutePack p, hipStream_t stream) {
    const int waves = topk_route_waves(r.tokens, p.routes, p.bins);
    if (!waves) return hipErrorInvalidValue;
    hipLaunchKernelGGL(topk_route_pack_kernel, dim3(1), dim3(32 * waves),
                       size_t(topk_route_lds_bytes(waves, p.routes, p.bins)), stream, r, p);
    return hipGetLastError();
}

// Any size: topk_select_kernel into ids and weights [tokens, top_k], then route_pack. Same tables.
inline hipError_t topk_route_pack_split(TopkRoute r, RoutePack p, int32_t* ids, float* weights,
                                        hipStream_t stream) {
    constexpr int per_block = launch_threads / 32;
    const unsigned blocks = clamp_grid_x((r.tokens + per_block - 1) / per_block, launch_threads);
    if (blocks) {
        hipLaunchKernelGGL(topk_select_kernel, dim3(blocks), dim3(launch_threads), 0, stream, r, ids, weights);
        if (hipError_t status = hipGetLastError(); status != hipSuccess) return status;
    }
    p.ids = ids;
    p.weights = weights;
    p.weight = route_fp32;
    p.ids64 = false;
    return route_pack(p, stream);
}
#endif

}  // namespace tessera::rdna

#if defined(TORCH_EXTENSION_NAME)
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPException.h>
#include <c10/hip/HIPStream.h>
#include <initializer_list>
#include <optional>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <tuple>
#include <vector>

namespace tessera::rdna {
using RouteTables = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>;

// Allocate offsets [E + 1], flat_sorted [routes], rw_sorted [routes] FP32, prefixes [4, E + 1] for
// widths 8, 16, 32 and 64, valid (bool) and peak (int32, -1 when an ID is out of range), and point p at them.
inline RouteTables route_outputs(RoutePack& p, const at::Tensor& like, int64_t routes, int64_t experts,
                                 const std::optional<at::Tensor>& inverse) {
    TORCH_CHECK(experts >= 1 && experts <= route_max_experts, "route_pack experts must lie in [1, ",
                route_max_experts, "]");
    TORCH_CHECK(!inverse || (inverse->device() == like.device() && inverse->scalar_type() == at::kInt &&
                             inverse->dim() == 1 && inverse->size(0) == experts && inverse->is_contiguous() &&
                             !inverse->is_neg()),
                "route_pack expert_inverse must be contiguous int32 [experts] on the routing device");
    const int bins = int(experts) + 1;
    const auto ints = like.options().dtype(at::kInt);
    at::Tensor offsets = at::empty({bins}, ints), sorted = at::empty({routes}, ints),
               rw = at::empty({routes}, ints.dtype(at::kFloat)), prefixes = at::empty({route_widths, bins}, ints),
               valid = at::empty({}, ints.dtype(at::kBool)), peak = at::empty({}, ints);
    p.inverse = inverse ? static_cast<const int32_t*>(inverse->const_data_ptr()) : nullptr;
    p.offsets = offsets.mutable_data_ptr<int32_t>(); p.sorted = sorted.mutable_data_ptr<int32_t>();
    p.rw = rw.mutable_data_ptr<float>(); p.prefixes = prefixes.mutable_data_ptr<int32_t>();
    p.valid = valid.mutable_data_ptr<bool>(); p.peak = peak.mutable_data_ptr<int32_t>();
    p.routes = routes; p.bins = bins; p.key_bits = 32 - __builtin_clz(unsigned(experts));
    return {offsets, sorted, rw, prefixes, valid, peak};
}

inline int route_type(at::ScalarType dtype) {
    return dtype == at::kBFloat16 ? route_bf16 : dtype == at::kHalf ? route_fp16 : route_fp32;
}

inline RouteTables route_pack_tensors(const at::Tensor& ids, const at::Tensor& weights, int64_t experts,
                                      const std::optional<at::Tensor>& inverse) {
    TORCH_CHECK(ids.is_cuda() && ids.dim() == 2 && ids.is_contiguous() && !ids.is_neg() &&
                (ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong) && ids.numel() <= INT32_MAX,
                "route_pack expert_ids must be contiguous int32 or int64 [tokens, top_k] on a ROCm device "
                "with at most INT32_MAX routes");
    TORCH_CHECK(weights.sizes() == ids.sizes() && weights.device() == ids.device() && weights.is_contiguous() &&
                !weights.is_neg(), "route_pack routing_weights must be contiguous, not a lazy negative view, "
                "and match the expert_ids shape and device");
    const auto dtype = weights.scalar_type();
    TORCH_CHECK(dtype == at::kFloat || dtype == at::kBFloat16 || dtype == at::kHalf,
                "route_pack routing_weights must be FP32, BF16 or FP16");
    const c10::DeviceGuard guard(ids.device());
    RoutePack p{};
    RouteTables out = route_outputs(p, ids, ids.numel(), experts, inverse);
    p.ids = ids.const_data_ptr(); p.weights = weights.const_data_ptr();
    p.weight = route_type(dtype);
    p.ids64 = ids.scalar_type() == at::kLong;
    C10_HIP_CHECK(route_pack(p, c10::hip::getCurrentHIPStream()));
    return out;
}

// The route_pack tables of the top_k experts of each token of router_logits [tokens, experts]:
// one launch when topk_route_waves gives each token a wave, else topk_select_kernel and route_pack.
inline RouteTables topk_route_pack_tensors(const at::Tensor& logits, int64_t top_k, int64_t score,
                                           bool renormalize, double scale, const std::optional<at::Tensor>& bias,
                                           const std::optional<at::Tensor>& inverse) {
    const auto dtype = logits.scalar_type();
    TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && logits.is_contiguous() && !logits.is_neg() &&
                (dtype == at::kFloat || dtype == at::kBFloat16 || dtype == at::kHalf),
                "topk_route_pack router_logits must be contiguous FP32, BF16 or FP16 [tokens, experts] "
                "on a ROCm device");
    const int64_t tokens = logits.size(0), experts = logits.size(1);
    TORCH_CHECK(top_k >= 1 && top_k <= route_max_top_k && top_k <= experts,
                "topk_route_pack top_k must lie in [1, min(experts, ", route_max_top_k, ")]");
    TORCH_CHECK(tokens * top_k <= INT32_MAX, "topk_route_pack allows at most INT32_MAX routes");
    TORCH_CHECK(score == route_score_sigmoid || score == route_score_softmax,
                "topk_route_pack scoring must be 0 (sigmoid) or 1 (softmax)");
    TORCH_CHECK(std::isfinite(scale) && std::abs(scale) <= double(std::numeric_limits<float>::max()),
                "topk_route_pack routed_scaling_factor must be a finite FP32 number");
    TORCH_CHECK(!bias || (bias->device() == logits.device() && bias->scalar_type() == at::kFloat &&
                          bias->dim() == 1 && bias->size(0) == experts && bias->is_contiguous() && !bias->is_neg()),
                "topk_route_pack bias must be contiguous FP32 [experts] on the logits device");
    const c10::DeviceGuard guard(logits.device());
    RoutePack p{};
    RouteTables out = route_outputs(p, logits, tokens * top_k, experts, inverse);
    TopkRoute r{};
    r.logits = logits.const_data_ptr(); r.bias = bias ? static_cast<const float*>(bias->const_data_ptr()) : nullptr;
    r.tokens = tokens; r.experts = int(experts); r.top_k = int(top_k); r.logit = route_type(dtype);
    r.score = int(score); r.renormalize = renormalize; r.scale = float(scale);
    const auto stream = c10::hip::getCurrentHIPStream();
    if (topk_route_waves(tokens, p.routes, p.bins)) {
        C10_HIP_CHECK(topk_route_pack_fused(r, p, stream));
    } else {
        at::Tensor ids = at::empty({p.routes}, logits.options().dtype(at::kInt)),
                   weights = at::empty({p.routes}, logits.options().dtype(at::kFloat));
        C10_HIP_CHECK(topk_route_pack_split(r, p, ids.mutable_data_ptr<int32_t>(),
                                            weights.mutable_data_ptr<float>(), stream));
    }
    return out;
}

inline void def_route_pack(pybind11::module_& m) {
    using pybind11::arg;
    m.def("route_pack", &route_pack_tensors, arg("expert_ids"), arg("routing_weights"), arg("experts"),
          arg("expert_inverse") = pybind11::none());
    m.def("topk_route_pack", &topk_route_pack_tensors, arg("router_logits"), arg("top_k"), arg("scoring"),
          arg("renormalize"), arg("routed_scaling_factor"), arg("bias") = pybind11::none(),
          arg("expert_inverse") = pybind11::none());
    m.attr("route_pack_max_experts") = route_max_experts;
}

inline void require_planes(const std::vector<at::Tensor>& planes, const at::Tensor& out) {
    for (const auto& t : planes) {
        TORCH_CHECK(!t.is_neg(), "RDNA planes must not be lazy negative views");
        TORCH_CHECK(t.device() == out.device() && t.is_contiguous(), "RDNA planes must be contiguous on ", out.device());
    }
}

// A contiguous tensor view can start partway through a storage word.
inline at::Tensor aligned(const at::Tensor& t, uintptr_t bytes) {
    return reinterpret_cast<uintptr_t>(t.const_data_ptr()) % bytes ? t.clone() : t;
}

// Refuse fragment planes whose extents differ from the seed geometry [E, seed_tiles, P, groups, tail...] before a
// kernel reads them by raw pointer: the tiles of `rows`, the index planes of each expert, the table bank
// [U, 1 or P, 2**window] and a 1-D words plane that holds each group at rate 1 or more. The exact word
// span is a content rule of check_rdna_indices. wire holds words, seeds, kperm, rate_offsets, expert_offsets
// and tables first.
inline void require_fragment_extents(const std::vector<at::Tensor>& wire, size_t planes, at::IntArrayRef seed_tail,
                                     int rows, int window, int64_t words_per_slot_rate, bool has_table_index = false) {
    TORCH_CHECK(wire.size() == planes && wire[1].dim() == int64_t(4 + seed_tail.size()) && wire[5].dim() == 3,
                "invalid RDNA wire, seeds or tables");
    const auto& seeds = wire[1];
    constexpr int64_t compact_tail[] = {1, 16};
    if (seed_tail.size() == 2) {
        TORCH_CHECK(valid_window_seeds(rows, seeds.size(1), seeds.size(4)) && seeds.size(5) == 16,
                    "invalid RDNA fragment seeds shape ", seeds.sizes(), " for ", rows, " rows");
        if (seeds.size(4) == 1) {
            // The single seed tile covers the words of every 64-row tile.
            words_per_slot_rate *= (rows - 1) / 64 + 1;
            seed_tail = compact_tail;
            rows = 1;
        }
    }
    const auto& tables = wire[5];
    const int64_t e = seeds.size(0), seed_tiles = seeds.size(1), proj = seeds.size(2), groups = seeds.size(3);
    TORCH_CHECK(rows > 0 && window >= 10 && window <= 14 && groups > 0 && e > 0, "invalid RDNA dimensions");
    const int64_t tiles = (rows - 1) / 64 + 1;
    TORCH_CHECK((seed_tiles == tiles || (seed_tail.size() == 1 && seed_tiles == 1)) && seeds.sizes().slice(4) == seed_tail &&
                wire[2].numel() == e * groups && wire[3].numel() == e * (groups + 1) && wire[4].numel() == e + 1,
                "invalid RDNA fragment metadata shape for seeds or indices");
    const int64_t min_words = e * tiles * proj * groups * words_per_slot_rate;
    TORCH_CHECK(wire[0].dim() == 1 && wire[0].numel() >= min_words, "RDNA words need a 1-D plane of at least ",
                min_words, " entries, got ", wire[0].sizes());
    const auto u = tables.size(0);
    TORCH_CHECK((has_table_index ? 1 <= u && u <= e : u == 1 || u == e) && tables.size(2) == (1 << window),
                "invalid RDNA table shape");
    TORCH_CHECK(tables.size(1) == 1 || tables.size(1) == proj, "invalid RDNA table projection count");
}

// The token sum of each register-direct binding: flat BF16 routes [tokens * top_k, width] and an optional shared row.
inline void reduce(const at::Tensor& routed, const std::vector<at::Tensor>& shared, at::Tensor out, int top_k) {
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 && top_k > 0 &&
                out.size(0) <= INT32_MAX && out.size(1) <= INT32_MAX, "invalid RDNA sum output");
    TORCH_CHECK(!out.is_neg(), "RDNA sum output must not be a lazy negative view");
    const c10::DeviceGuard guard(out.device());
    require_planes({routed}, out); require_planes(shared, out);
    TORCH_CHECK(routed.sizes() == at::IntArrayRef({out.size(0) * top_k, out.size(1)}) &&
                (shared.empty() || (shared.size() == 1 && shared[0].sizes() == out.sizes())), "invalid RDNA sum shapes");
    auto bits = [](const at::Tensor& t) { return reinterpret_cast<const uint16_t*>(t.mutable_data_ptr<at::BFloat16>()); };
    C10_HIP_CHECK(sum_routes(bits(routed), shared.empty() ? nullptr : bits(shared[0]),
        reinterpret_cast<uint16_t*>(out.mutable_data_ptr<at::BFloat16>()), out.size(0), top_k, out.size(1),
        c10::hip::getCurrentHIPStream()));
}

// Refuse an output that holds a byte of a contiguous plane the launch reads, before a plane is cloned or the
// kernel runs. A non-contiguous output is a [M, rows] view with unit column stride in a wider output.
inline void require_disjoint_output(const at::Tensor& out, std::initializer_list<const std::vector<at::Tensor>*> reads) {
    const bool strided = !out.is_contiguous();
    const uintptr_t first = reinterpret_cast<uintptr_t>(out.const_data_ptr());
    const uintptr_t width = strided ? out.size(1) * out.element_size() : out.nbytes();
    const uintptr_t stride = strided ? out.stride(0) * out.element_size() : width;
    for (const auto* planes : reads)
        for (const auto& t : *planes) {
            const auto start = reinterpret_cast<uintptr_t>(t.const_data_ptr());
            TORCH_CHECK(!rows_overlap(first, strided ? out.size(0) : 1, stride, width, start, start + t.nbytes()),
                        "RDNA output overlaps an input or weight plane");
        }
}

// Refuse every ID, output and plane that the gather kernel cannot read or write by raw pointer.
inline GatherArgs gather_args(const at::Tensor& ids, const at::Tensor& out, int64_t rows, int64_t groups,
                              int64_t words_numel, std::initializer_list<at::Tensor> planes) {
    TORCH_CHECK(ids.is_cuda() && ids.dim() == 1 && ids.is_contiguous() && !ids.is_neg() &&
                (ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong),
                "RDNA gather ids must be contiguous int32 or int64 [tokens] on a ROCm device, not a lazy negative view");
    TORCH_CHECK(rows > 0 && rows <= INT32_MAX && groups > 0 && groups <= INT32_MAX / 16,
                "RDNA gather needs positive int32 rows and groups");
    TORCH_CHECK(out.device() == ids.device() && out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                !out.is_neg() && out.sizes() == at::IntArrayRef({ids.size(0), 16 * groups}) &&
                reinterpret_cast<uintptr_t>(out.const_data_ptr()) % 16 == 0,
                "RDNA gather out must be contiguous, 16-byte aligned BF16 [tokens, 16 * groups] on the ids device, "
                "not a lazy negative view");
    const auto begin = reinterpret_cast<uintptr_t>(out.const_data_ptr()), end = begin + out.nbytes();
    auto disjoint = [&](const at::Tensor& t) {
        const auto first = reinterpret_cast<uintptr_t>(t.const_data_ptr());
        TORCH_CHECK(!out.nbytes() || !t.nbytes() || first + t.nbytes() <= begin || end <= first,
                    "RDNA gather out overlaps its ids or an input plane");
    };
    disjoint(ids);
    for (const auto& t : planes) {
        TORCH_CHECK(t.device() == out.device() && t.is_contiguous() && !t.is_neg(),
                    "RDNA gather planes must be contiguous on ", out.device(), ", not lazy negative views");
        disjoint(t);
    }
    return {ids.const_data_ptr(), reinterpret_cast<uint16_t*>(out.mutable_data_ptr<at::BFloat16>()), ids.size(0),
            words_numel, int(groups), int(rows), ids.scalar_type() == at::kLong};
}

// Fill a BF16 or E4M3 Params with the planes of a one-expert, one-projection window stack:
// words, seeds, kperm, rate_offsets, expert_offsets and one table of `table` entries.
template<class Params>
inline void gather_window(Params& p, GatherArgs& g, const std::vector<at::Tensor>& wire,
                          const at::Tensor& scales, const at::Tensor& ids, const at::Tensor& out,
                          int rows, int window, at::ScalarType table) {
    TORCH_CHECK(wire.size() == 6 && wire[1].dim() == 6, "invalid RDNA gather wire or seeds");
    const auto& seeds = wire[1];
    const int64_t groups = seeds.size(3);
    const int64_t tiles = rows > 0 ? (int64_t(rows) + 63) / 64 : 0;
    TORCH_CHECK(rows > 0 && groups > 0 && groups <= INT32_MAX / 16 && window >= 10 && window <= 14 &&
                wire[0].dim() == 1 && wire[0].scalar_type() == at::kInt && wire[0].numel() >= tiles * groups * 32 &&
                seeds.size(0) == 1 && seeds.size(2) == 1 && seeds.size(5) == 16 &&
                valid_window_seeds(rows, seeds.size(1), seeds.size(4)) &&
                seeds.scalar_type() == at::kShort &&
                reinterpret_cast<uintptr_t>(seeds.const_data_ptr()) % 16 == 0 &&
                wire[2].sizes() == at::IntArrayRef({1, groups}) && wire[2].scalar_type() == at::kInt &&
                wire[3].sizes() == at::IntArrayRef({1, groups + 1}) && wire[3].scalar_type() == at::kInt &&
                wire[4].sizes() == at::IntArrayRef({2}) && wire[4].scalar_type() == at::kLong &&
                wire[5].sizes() == at::IntArrayRef({1, 1, 1LL << window}) && wire[5].scalar_type() == table &&
                scales.sizes() == at::IntArrayRef({1, 1, rows}) && scales.scalar_type() == at::kFloat,
                "RDNA gather needs a one-expert, one-projection stack with 16-byte aligned seeds, one ", table,
                " table and FP32 [1, 1, rows] scales");
    g = gather_args(ids, out, rows, groups, wire[0].numel(), {wire[0], seeds, wire[2], wire[3], wire[4], wire[5], scales});
    p.words = wire[0].mutable_data_ptr<int32_t>(); p.seeds = seeds.mutable_data_ptr<int16_t>();
    p.seed_tiles = int(seeds.size(1)); p.seed_waves = int(seeds.size(4));
    p.kperm = wire[2].mutable_data_ptr<int32_t>(); p.rate_offsets = wire[3].mutable_data_ptr<int32_t>();
    p.expert_offsets = wire[4].mutable_data_ptr<int64_t>();
    p.tables = static_cast<decltype(p.tables)>(wire[5].const_data_ptr());
    p.w_scale = scales.mutable_data_ptr<float>();
    p.experts = p.table_experts = 1; p.rows = rows; p.groups = int(groups); p.window = window;
}
}  // namespace tessera::rdna
#endif
