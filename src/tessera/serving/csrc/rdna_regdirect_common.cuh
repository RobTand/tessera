#pragma once

#include "rdna_wmma.cuh"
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
#endif

// Route tables for every routed binding: one stable counting sort of [tokens, top_k] expert IDs.
// Bin E counts out-of-range IDs, so no scatter sees them. The table tensors equal
// routed_class_dispatch._rdna_route_planes bit for bit; peak is int32.
constexpr int route_widths = 4;              // prefix rows for superblock widths 8 << r
constexpr int route_lds_words = 65536 / 4;   // RDNA workgroup LDS, in int32 cursors
constexpr int route_max_waves = 32;          // 1024 threads
constexpr int route_max_experts = route_lds_words - 1;

enum RouteWeight : int { route_fp32, route_bf16, route_fp16 };

struct RoutePack {
    const void* ids;      // int32 or int64 [routes]
    const void* weights;  // RouteWeight [routes]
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

TESSERA_RDNA_HD constexpr unsigned route_superblocks(unsigned count, int row) {
    return (count + (8u << row) - 1) >> (row + 3);
}

// Peers are the lanes that hold this lane's key; the highest one owns the cursor update.
TESSERA_RDNA_HD constexpr int route_rank(unsigned peers, int lane) {
    return __builtin_popcount(peers & ((1u << lane) - 1));
}
TESSERA_RDNA_HD constexpr int route_leader(unsigned peers) { return 31 - __builtin_clz(peers); }

#if defined(__HIPCC__)
__device__ __forceinline__ int route_key(const RoutePack& p, int64_t i) {
    int64_t id = p.ids64 ? static_cast<const int64_t*>(p.ids)[i] : static_cast<const int32_t*>(p.ids)[i];
    return id >= 0 && id < p.bins - 1 ? int(id) : p.bins - 1;
}

// Equal to torch's .to(torch.float32) for each dtype.
__device__ __forceinline__ float route_weight(const RoutePack& p, int64_t i) {
    if (p.weight == route_bf16) return __uint_as_float(unsigned(static_cast<const uint16_t*>(p.weights)[i]) << 16);
    if (p.weight == route_fp16) return float(static_cast<const _Float16*>(p.weights)[i]);
    return static_cast<const float*>(p.weights)[i];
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
    return unsigned(__builtin_amdgcn_ds_bpermute(lane << 2, int(v)));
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
                    unsigned lower = route_lane(sum[k], lane - d);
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
#endif

}  // namespace tessera::rdna

#if defined(TORCH_EXTENSION_NAME)
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPException.h>
#include <c10/hip/HIPStream.h>
#include <tuple>

namespace tessera::rdna {
// Return offsets [E + 1], flat_sorted [P], rw_sorted [P] FP32, prefixes [4, E + 1] for widths
// 8, 16, 32 and 64, valid (bool) and peak (int32, -1 when an ID is out of range).
inline std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
route_pack_tensors(const at::Tensor& ids, const at::Tensor& weights, int64_t experts) {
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
    TORCH_CHECK(experts >= 1 && experts <= route_max_experts, "route_pack experts must lie in [1, ",
                route_max_experts, "]");
    const c10::DeviceGuard guard(ids.device());
    const int bins = int(experts) + 1;
    const auto ints = ids.options().dtype(at::kInt);
    at::Tensor offsets = at::empty({bins}, ints), sorted = at::empty({ids.numel()}, ints),
               rw = at::empty({ids.numel()}, ints.dtype(at::kFloat)), prefixes = at::empty({route_widths, bins}, ints),
               valid = at::empty({}, ints.dtype(at::kBool)), peak = at::empty({}, ints);
    RoutePack p{};
    p.ids = ids.const_data_ptr(); p.weights = weights.const_data_ptr();
    p.offsets = offsets.mutable_data_ptr<int32_t>(); p.sorted = sorted.mutable_data_ptr<int32_t>();
    p.rw = rw.mutable_data_ptr<float>(); p.prefixes = prefixes.mutable_data_ptr<int32_t>();
    p.valid = valid.mutable_data_ptr<bool>(); p.peak = peak.mutable_data_ptr<int32_t>();
    p.routes = ids.numel(); p.bins = bins; p.key_bits = 32 - __builtin_clz(unsigned(experts));
    p.weight = dtype == at::kBFloat16 ? route_bf16 : dtype == at::kHalf ? route_fp16 : route_fp32;
    p.ids64 = ids.scalar_type() == at::kLong;
    C10_HIP_CHECK(route_pack(p, c10::hip::getCurrentHIPStream()));
    return {offsets, sorted, rw, prefixes, valid, peak};
}
}  // namespace tessera::rdna
#endif
