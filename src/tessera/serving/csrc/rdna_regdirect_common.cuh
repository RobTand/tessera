#pragma once

#include "rdna_wmma.cuh"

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

}  // namespace tessera::rdna
