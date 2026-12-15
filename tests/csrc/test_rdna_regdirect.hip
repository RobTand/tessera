#include "rdna_regdirect.cuh"
#include <cmath>
#include <cstddef>
#include <limits>

struct Bounds { float lo = INFINITY, hi = -INFINITY; };

struct PairedCollapseCase {
    static constexpr int window = 14;
    int projections, rows, capacity, planned, live, wgps;
    int groups = 32, items = 2;
    int bm = 16, routes = 12, guard = 4;
};

static constexpr PairedCollapseCase paired_width_boundary(bool gfx11) {
    // The live grid needs three waves for four slices.
    // FP32 partials fit the cost margin. Paired float2 partials exceed it.
    return {1, 132, 16, 4, 1, gfx11 ? 20 : 32, gfx11 ? 116 : 84, 3};
}

#include "rdna_wmma_bounds.h"

static Bounds wmma_bounds(float dot, float mass, bool negative_zero, int k, int splits) {
    auto bounds = rdna_wmma_bounds_one(dot, mass, negative_zero, k, splits);
    return {bounds.lo, bounds.hi};
}

#ifndef __HIPCC__
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <initializer_list>
#include <type_traits>
#include <vector>

extern "C" uint32_t rdna_mx_bits(uint8_t b) {
    return __builtin_bit_cast(uint32_t, tessera::rdna::regdirect::ue8m0_to_f32(b));
}

// The FP8 pytest fixture loads the LDS and launch checks below.
// The two-term checker loads the shared WMMA oracle.
extern "C" int rdna_lds_bytes(int window, int tables, int is_gfx1151, int dump) {
    return tessera::rdna::regdirect::lds_bytes(window, tables, is_gfx1151 != 0, dump != 0);
}

extern "C" int rdna_launch_checks(char* out, size_t cap) {
    using tessera::rdna::regdirect::blocks_per_wgp;
    using tessera::rdna::regdirect::launch_shape;
    using tessera::rdna::regdirect::lds_bytes;
    int failures = 0;
    size_t used = 0;
    auto check_eq = [&](const char* label, int64_t got, int64_t want) {
        if (got != want) {
            if (out && used + 1 < cap) {
                int n = std::snprintf(out + used, cap - used, "FAIL %s: got %lld expected %lld\n",
                                      label, static_cast<long long>(got), static_cast<long long>(want));
                if (n > 0) used += size_t(n) < cap - used ? size_t(n) : cap - used - 1;
            }
            ++failures;
        }
    };
    // WGP LDS occupancy: 2 * floor(cu_lds / bytes) matches measured hardware concurrency on probed
    // rdna_regdirect LDS sizes and is conservative at 16896 B (6 vs 7/WGP measured on gfx1151 and gfx1201).
    static_assert(blocks_per_wgp(16, 65536, lds_bytes(14, 1, true, false)) == 4);
    static_assert(blocks_per_wgp(16, 65536, lds_bytes(14, 2, true, false)) == 2);
    static_assert(blocks_per_wgp(16, 65536, lds_bytes(14, 1, false, false)) == 8);
    static_assert(blocks_per_wgp(3, 65536, lds_bytes(14, 1, true, false)) == 3);
    static_assert(blocks_per_wgp(16, 65536, 16896) == 6);
    static_assert(blocks_per_wgp(16, 65536, 8704) == 14);
    static_assert(blocks_per_wgp(16, 65536, 65537) == 0);
    static_assert(blocks_per_wgp(16, 65536, 0) == 0);
    static_assert(blocks_per_wgp(16, 65536, -1) == 0);
    static_assert(blocks_per_wgp(0, 65536, 4096) == 0);
    static_assert(blocks_per_wgp(16, 0, 4096) == 0);
    check_eq("blocks_per_wgp(16,65536,16896)", blocks_per_wgp(16, 65536, 16896), 6);
    check_eq("blocks_per_wgp(16,65536,8704)", blocks_per_wgp(16, 65536, 8704), 14);
    check_eq("blocks_per_wgp(16,65536,65537)", blocks_per_wgp(16, 65536, 65537), 0);

    // Dense N=4096, G=256, C=256, W=32: wave-quantized fill without overshooting capacity.
    for (int m : {1, 2, 4, 8, 16, 17, 32, 33, 64, 128}) {
        for (int p : {1, 2}) {
            auto shape = launch_shape(4096, m, 1, p, 256, 0, false, 256, 32, 0, false, false);
            int mt = m <= 16 ? 1 : (m <= 32 || p == 2 ? 2 : 4);
            int want_splits = p == 1 ? (m <= 64 ? 4 : 2) : (m <= 32 ? 4 : m <= 64 ? 2 : 1);
            check_eq("dense_4096.mt", shape.mt, mt);
            check_eq("dense_4096.splits", shape.splits, want_splits);
            check_eq("dense_4096.tiles", shape.tiles, 64 * ((m + 16 * mt - 1) / (16 * mt)));
            check_eq("dense_4096.blocks", shape.blocks, shape.tiles);
        }
    }
    for (int p : {1, 2}) {
        for (int m : {0, 1, 8, 9, 16, 17, 32, 33, 65}) {
            int mt = m <= 8 ? 1 : (m <= 16 || p == 2 ? 2 : 4);
            auto paired = launch_shape(67, m, 1, p, 7, 0, false, 128, 32, 1024, false, true);
            check_eq("paired_dense.mt", paired.mt, mt);
            check_eq("paired_dense.items", paired.items, (m + 8 * mt - 1) / (8 * mt));
        }
    }
    // Silicon-calibrated Split-K optima: LLC/DRAM rho_den (6 on gfx1201, 12 on gfx1151),
    // LDS-scaled c_wave (4 + lds_bytes / 4096), partial_width (1 for FP32, 2 for paired float2),
    // and routed tiles >= capacity -> 1.
    check_eq("w4a8_gu_L12_M64", launch_shape(1408, 64, 1, 2, 256, 0, false, 256, 32, 8192, false, false).splits, 4);
    check_eq("w4a8_gu_L14_M1", launch_shape(1408, 1, 1, 2, 256, 0, false, 128, 32, 32768, false, false).splits, 4);
    check_eq("w4a8_gu_L14_M64", launch_shape(1408, 64, 1, 2, 256, 0, false, 128, 32, 32768, false, false).splits, 2);
    check_eq("w4a8_dn_L10_M64", launch_shape(4096, 64, 1, 1, 88, 0, false, 256, 32, 1024, false, false).splits, 1);
    check_eq("w4a8_dn_L12_M64", launch_shape(4096, 64, 1, 1, 88, 0, false, 256, 32, 4096, false, false).splits, 1);
    check_eq("w4a8_dn_L14_M64", launch_shape(4096, 64, 1, 1, 88, 0, false, 256, 32, 16384, false, false).splits, 1);
    check_eq("w4a8_dn_L12_M64_G256", launch_shape(4096, 64, 1, 1, 256, 0, false, 256, 32, 4096, false, false).splits, 4);
    check_eq("cel_bal_dn_L14_M32", launch_shape(4096, 32, 8, 1, 88, 16, false, 256, 32, 16384, false, false).splits, 1);
    check_eq("cel_skew_dn_L12_M64", launch_shape(4096, 64, 8, 1, 88, 64, false, 256, 32, 4096, false, false).splits, 1);
    // Derive gfx1151 (20-WGP) capacities via blocks_per_wgp (Rule 3) so LDS limits stay pinned to
    // the helper; planner_gfx1151_dn_4608B_M1 and planner_gfx1151_dn_16384B_M1 cover 4608/16384 B
    // budgets ahead of #2041.
    auto cap11 = [&](int alu, int lds) { return 20 * blocks_per_wgp(alu, 65536, lds); };
    check_eq("gfx1151_dn_L12_M64", launch_shape(4096, 64, 1, 1, 88, 0, false, cap11(8, 8704), 20, 8704, true, false).splits, 2);
    check_eq("planner_gfx1151_dn_4608B_M1", launch_shape(4096, 1, 1, 1, 88, 0, false, cap11(16, 4608), 20, 4608, true, false).splits, 4);
    check_eq("planner_gfx1151_dn_16384B_M1", launch_shape(4096, 1, 1, 1, 88, 0, false, cap11(16, 16384), 20, 16384, true, false).splits, 2);
    check_eq("w4a8_gfx1151_dn_L12_M1", launch_shape(4096, 1, 1, 1, 88, 0, false, cap11(12, 8704), 20, 8704, true, false).splits, 2);
    check_eq("w4a8_gfx1151_dn_L14_M1", launch_shape(4096, 1, 1, 1, 88, 0, false, cap11(12, 32768), 20, 32768, true, false).splits, 1);
    check_eq("gfx1151_gu_L12_M1", launch_shape(1408, 1, 1, 2, 256, 0, false, cap11(12, 8704), 20, 8704, true, false).splits, 8);
    check_eq("gfx1151_gu_L14_M1", launch_shape(1408, 1, 1, 2, 256, 0, false, cap11(8, 32768), 20, 32768, true, false).splits, 8);
    check_eq("gfx1151_gu_L14_M8", launch_shape(1408, 8, 1, 2, 256, 0, false, cap11(8, 32768), 20, 32768, true, false).splits, 8);
    check_eq("two_term_gfx1151_gu_L14_M8", launch_shape(1408, 8, 1, 2, 256, 0, false, cap11(8, 32768), 20, 32768, true, true).splits, 2);
    check_eq("gfx1151_gu_L14_M16", launch_shape(1408, 16, 1, 2, 256, 0, false, cap11(8, 32768), 20, 32768, true, false).splits, 2);
    check_eq("gfx1151_gu_L14_M32", launch_shape(1408, 32, 1, 2, 256, 0, false, cap11(8, 32768), 20, 32768, true, false).splits, 2);
    check_eq("gfx1151_gu_L14_M128", launch_shape(1408, 128, 1, 2, 256, 0, false, cap11(8, 32768), 20, 32768, true, false).splits, 4);

    // Wide-N, small-G (G / s >= 8 floor), and empty launches.
    check_eq("N2048_M1", launch_shape(2048, 1, 1, 1, 256, 0, false, 256, 32, 0, false, false).splits, 8);
    check_eq("N8192_G32", launch_shape(8192, 1, 1, 1, 32, 0, false, 256, 32, 0, false, false).splits, 2);
    check_eq("N16384_G32", launch_shape(16384, 1, 1, 1, 32, 0, false, 256, 32, 0, false, false).splits, 1);
    check_eq("G15_floor", launch_shape(4096, 1, 1, 1, 15, 0, false, 256, 32, 0, false, false).splits, 1);
    check_eq("G16_split2", launch_shape(4096, 1, 1, 1, 16, 0, false, 256, 32, 0, false, false).splits, 2);
    check_eq("G31_split2", launch_shape(4096, 1, 1, 1, 31, 0, false, 256, 32, 0, false, false).splits, 2);
    check_eq("N4096_C160", launch_shape(4096, 1, 1, 1, 256, 0, false, 160, 32, 0, false, false).splits, 2);
    check_eq("M0_blocks", launch_shape(4096, 0, 1, 1, 32, 0, false, 256, 32, 0, false, false).blocks, 0);

    // Routed planning (both routes <= bm and routes > bm).
    check_eq("routed_N1024_M4", launch_shape(1024, 4, 16, 2, 128, 16, false, 256, 32, 0, false, false).splits, 16);
    check_eq("routed_N2048_M4", launch_shape(2048, 4, 16, 1, 64, 16, false, 256, 32, 0, false, false).splits, 8);
    check_eq("routed_N1024_M16", launch_shape(1024, 16, 16, 2, 128, 16, false, 160, 32, 0, false, false).splits, 8);
    check_eq("routed_N2048_M16", launch_shape(2048, 16, 8, 1, 64, 16, false, 448, 32, 4096, false, false).splits, 4);
    check_eq("routed_N2048_M64", launch_shape(2048, 64, 8, 1, 64, 16, false, 448, 32, 0, false, false).splits, 1);
    check_eq("routed_gt_bm", launch_shape(132, 60, 4, 2, 32, 32, false, 64, 32, 32768, false, false).splits, 4);
    check_eq("routed_collapse_plan", launch_shape(132, 12, 4, 2, 32, 16, false, 9, 32, 32768, false, false).splits, 2);

    check_eq("one_block_per_tile_160", launch_shape(160 * 64, 16, 1, 1, 32, 0, false, 128, 32, 0, false, false).blocks, 160);
    check_eq("one_block_per_tile_256", launch_shape(256 * 64, 16, 1, 1, 32, 0, false, 128, 32, 0, false, false).blocks, 256);
    // When carry_planes_for > 0, blocks keep one-block-per-tile up to the LLC carry budget
    // (default_llc_bytes(wgps) / bytes_per_block) and cap larger grids there.
    check_eq("dense_L12_M384.blocks", launch_shape(1408, 384, 1, 2, 256, 0, false, 120, 20, 8192, true, false).blocks, 264);
    check_eq("dense_L12_M512.blocks", launch_shape(1408, 512, 1, 2, 256, 0, false, 256, 32, 8192, false, false).blocks, 352);
    for (int bm : {16, 32, 64}) {
        auto shape = launch_shape(4096, 2101, 3, 1, 64, bm, false, 256, 32, 0, false, false);
        check_eq("large_routed.parts", shape.parts, 4);
        check_eq("large_routed.splits", shape.splits, 1);
        check_eq("large_routed.bm", shape.mt * 16, bm);
        assert(shape.tiles >= 64 * ((2101 + bm - 1) / bm));
        int64_t expected_blocks = (48LL << 20) / (2LL * shape.mt * 4096);
        check_eq("large_routed.blocks", shape.blocks, expected_blocks);
    }
    // Canonical per-layer parts depend solely on (rows, groups) and cap planned splits (#1864).
    using tessera::rdna::canonical_parts;
    using tessera::rdna::carry_planes_for;
    using tessera::rdna::valid_canonical_parts;
    static_assert(canonical_parts(1408, 256) == 8 && canonical_parts(4096, 88) == 4);
    static_assert(canonical_parts(4096, 256) == 4 && canonical_parts(2048, 256) == 8);
    static_assert(canonical_parts(1024, 128) == 16 && canonical_parts(8192, 32) == 2);
    static_assert(canonical_parts(16384, 32) == 1 && canonical_parts(4096, 15) == 1);
    static_assert(canonical_parts(132, 32) == 4 && canonical_parts(67, 131) == 16);
    static_assert(carry_planes_for(1, 1, false) == 0 && carry_planes_for(4, 4, false) == 0);
    static_assert(carry_planes_for(4, 2, false) == 2 && carry_planes_for(4, 1, false) == 2);
    static_assert(carry_planes_for(4, 4, true) == 2 && carry_planes_for(8, 8, true) == 4);
    static_assert(carry_planes_for(8, 1, false) == 3 && carry_planes_for(8, 2, false) == 4);
    static_assert(carry_planes_for(16, 16, true) == 8 && carry_planes_for(32, 32, true) == 16);
    static_assert(valid_canonical_parts(4, 32, 4, false) && valid_canonical_parts(4, 32, 1, false));
    static_assert(!valid_canonical_parts(4, 31, 4, false) && !valid_canonical_parts(4, 32, 8, false));
    static_assert(!valid_canonical_parts(3, 32, 1, false) && !valid_canonical_parts(2, 32, 1, true));
    // High-residency M=1 dense (512 workgroups) must still cap splits at canonical_parts(4096, 256) == 4.
    auto high_wg = launch_shape(4096, 1, 1, 1, 256, 0, false, 512, 32, 4096, false, false);
    check_eq("canonical_cap_high_wg.parts", high_wg.parts, 4);
    check_eq("canonical_cap_high_wg.splits", high_wg.splits, 4);
    // Verify shape.parts is invariant across M, routed_bm, workgroups, gfx11, and paired.
    for (int wg : {64, 128, 256, 512}) for (bool g11 : {false, true}) for (bool pr : {false, true}) {
        for (int m : {1, 16, 64, 128, 512}) {
            auto s = launch_shape(4096, m, 1, 1, 256, 0, false, wg, g11 ? 20 : 32, 4096, g11, pr);
            check_eq("parts_invariant_dense", s.parts, 4);
            check_eq("splits_le_parts_dense", s.splits <= s.parts, true);
        }
        auto sr = launch_shape(4096, 64, 8, 1, 256, pr ? 16 : 32, false, wg, g11 ? 20 : 32, 4096, g11, pr);
        check_eq("parts_invariant_routed", sr.parts, 4);
        check_eq("splits_le_parts_routed", sr.splits <= sr.parts, true);
    }
    auto overflow = launch_shape(INT32_MAX, 4097, 1, 1, 8, 0, false, 32, 32, 0, false, false);
    check_eq("overflow.splits", overflow.splits, 1);
    check_eq("overflow.tiles exceed limit", overflow.tiles > INT32_MAX, true);
    check_eq("overflow.blocks", overflow.blocks, 65);
    check_eq("overflow.items", overflow.items, 65);
    constexpr int split_capacity = 3 << 23;
    for (int rows : {INT32_MAX - 63, INT32_MAX}) {
        auto split = launch_shape(rows, 1, 1, 1, 24, 0, false, split_capacity, 1 << 23, 0, false, false);
        check_eq("split_hip_limit.parts", split.parts, 1);
        check_eq("split_hip_limit.splits", split.splits, 1);
        check_eq("split_hip_limit.blocks", split.blocks, rows == INT32_MAX ? split_capacity : 33'554'431);
    }
    auto split2 = launch_shape(8192, 1, 1, 1, 24, 0, false, 512, 32, 0, false, false);
    check_eq("split2_near_row_limit.parts", split2.parts, 2);
    check_eq("split2_near_row_limit.splits", split2.splits, 2);
    auto shape = launch_shape(65, 0, 3, 2, 32, 0, true, 256, 32, 0, false, false);
    check_eq("dump.mt", shape.mt, 1);
    check_eq("dump.splits", shape.splits, 1);
    check_eq("dump.tiles", shape.tiles, 6);
    check_eq("dump.blocks", shape.blocks, shape.tiles);
    shape = launch_shape(1'082'401 * 64, 0, 31, 1, 32, 0, true, 128, 32, 0, false, false);
    check_eq("dump_at_hip_limit.tiles", shape.tiles, 33'554'431);
    check_eq("dump_at_hip_limit.blocks", shape.blocks, shape.tiles);
    shape = launch_shape(INT32_MAX, 0, 1, 1, 32, 0, true, 128, 32, 0, false, false);
    check_eq("dump_over_hip_limit.tiles", shape.tiles, 33'554'432);
    check_eq("dump_over_hip_limit.blocks", shape.blocks, 128);
    shape = launch_shape(11'184'811 * 64, 0, 3, 1, 32, 0, true, 128, 32, 0, false, false);
    check_eq("dump_three_experts.tiles", shape.tiles, 33'554'433);
    check_eq("dump_three_experts.blocks", shape.blocks, 128);
    shape = launch_shape(INT32_MAX, 0, 64, 1, 32, 0, true, 128, 32, 0, false, false);
    check_eq("dump_overflow.tiles", shape.tiles, int64_t(INT32_MAX) + 1);
    check_eq("dump_overflow.blocks", shape.blocks, 128);
    // Producer HIP 32-bit work-item limit (UINT32_MAX / 128 = 33,554,431 blocks):
    // items <= limit stay launchable and cap workgroups <= limit; items > limit fail closed (blocks == 0).
    constexpr int64_t max_blocks_128 = int64_t(UINT32_MAX / 128u);
    auto at_items = launch_shape(64, 0, int(max_blocks_128), 1, 32, 0, true, 128, 32, 0, false, false);
    check_eq("dump_items_at_hip_limit.items", at_items.items, max_blocks_128);
    check_eq("dump_items_at_hip_limit.blocks", at_items.blocks, max_blocks_128);
    auto at_items_multi = launch_shape(128, 0, int(max_blocks_128), 1, 32, 0, true, 128, 32, 0, false, false);
    check_eq("dump_items_at_hip_limit_multi.tiles", at_items_multi.tiles, 2 * max_blocks_128);
    check_eq("dump_items_at_hip_limit_multi.blocks", at_items_multi.blocks, max_blocks_128);
    auto over_dump = launch_shape(64, 0, int(max_blocks_128 + 1), 1, 32, 0, true, 128, 32, 0, false, false);
    check_eq("dump_items_over_hip_limit.items", over_dump.items, max_blocks_128 + 1);
    check_eq("dump_items_over_hip_limit.tiles", over_dump.tiles, max_blocks_128 + 1);
    check_eq("dump_items_over_hip_limit.blocks", over_dump.blocks, 0);
    auto over_dense = launch_shape(64, INT32_MAX, 1, 1, 32, 0, false, 128, 32, 0, false, false);
    check_eq("dense_items_over_hip_limit.items", over_dense.items, max_blocks_128 + 1);
    check_eq("dense_items_over_hip_limit.blocks", over_dense.blocks, 0);
    auto over_routed = launch_shape(64, int(max_blocks_128 + 1), int(max_blocks_128 + 1), 1, 32, 16, false,
                                    128, 32, 0, false, false);
    check_eq("routed_items_over_hip_limit.items", over_routed.items, max_blocks_128 + 1);
    check_eq("routed_items_over_hip_limit.blocks", over_routed.blocks, 0);
    auto huge_wg = launch_shape(INT32_MAX, 1, 1, 1, 8, 0, false, 40'000'000, 1 << 20, 0, false, false);
    check_eq("huge_workgroups_clamped.blocks", huge_wg.blocks, max_blocks_128);
    // Shared HIP work-item grid helpers (hip_max_x_blocks, clamp_grid_x, reducer_grid_x, sum_routes_grid_x, valid_producer_grid).
    using tessera::rdna::clamp_grid_x;
    using tessera::rdna::hip_max_x_blocks;
    using tessera::rdna::reducer_grid_x;
    using tessera::rdna::sum_routes_grid_x;
    using tessera::rdna::sum_routes_blocks;
    using tessera::rdna::sum_routes_chunks;
    using tessera::rdna::sum_routes_vec_width;
    using tessera::rdna::valid_producer_grid;
    static_assert(hip_max_x_blocks(0) == 0u);
    static_assert(hip_max_x_blocks(128) == 33'554'431u);
    static_assert(hip_max_x_blocks(32) == 134'217'727u);
    static_assert(hip_max_x_blocks(256) == 16'777'215u);
    static_assert(clamp_grid_x(-1, 128) == 0u && clamp_grid_x(0, 128) == 0u && clamp_grid_x(10, 0) == 0u);
    static_assert(clamp_grid_x(33'554'431, 128) == 33'554'431u);
    static_assert(clamp_grid_x(33'554'432, 128) == 33'554'431u);
    static_assert(clamp_grid_x(INT32_MAX, 128) == 33'554'431u);
    static_assert(clamp_grid_x(134'217'727, 32) == 134'217'727u);
    static_assert(clamp_grid_x(134'217'728, 32) == 134'217'727u);
    static_assert(clamp_grid_x(INT32_MAX, 32) == 134'217'727u);
    static_assert(reducer_grid_x(128, 33'554'431, 1) == 33'554'431u);
    static_assert(reducer_grid_x(128, 33'554'432, 1) == 33'554'431u);
    static_assert(reducer_grid_x(4096, 2'000'000, 1) == 33'554'431u);
    static_assert(reducer_grid_x(128, 134'217'727, 4) == 134'217'727u);
    static_assert(reducer_grid_x(128, 134'217'728, 4) == 134'217'727u);
    static_assert(reducer_grid_x(4096, 5'000'000, 4) == 134'217'727u);
    static_assert(reducer_grid_x(0, 10, 1) == 0u && reducer_grid_x(128, 0, 1) == 0u && reducer_grid_x(128, 10, 2) == 0u);
    static_assert(sum_routes_grid_x(0) == 0u && sum_routes_grid_x(-1) == 0u && sum_routes_grid_x(1) == 1u);
    static_assert(sum_routes_grid_x(33'554'431LL * 128) == 33'554'431u);
    static_assert(sum_routes_grid_x(33'554'431LL * 128 + 1) == 33'554'431u);
    static_assert(sum_routes_grid_x(std::numeric_limits<int64_t>::max()) == 33'554'431u);
    static_assert(sum_routes_vec_width(2048, 0, 0, 0) == 8 && sum_routes_vec_width(2048, 16, 16, 16) == 8);
    static_assert(sum_routes_vec_width(2048, 8, 0, 0) == 4 && sum_routes_vec_width(12, 0, 0, 0) == 4);
    static_assert(sum_routes_vec_width(2048, 4, 0, 0) == 1 && sum_routes_vec_width(7, 0, 0, 0) == 1);
    static_assert(sum_routes_vec_width(2052, 0, 0, 0) == 4);
    static_assert(sum_routes_chunks(0, 1) == 0u && sum_routes_chunks(1, 1) == 1u && sum_routes_chunks(128, 1) == 1u);
    static_assert(sum_routes_chunks(129, 1) == 2u && sum_routes_chunks(1024, 8) == 1u && sum_routes_chunks(1032, 8) == 2u);
    static_assert(sum_routes_blocks(0, 8, 1) == 0u && sum_routes_blocks(32, 1024, 8) == 32u);
    static_assert(sum_routes_blocks(INT32_MAX, 2048, 1) == 33'554'431u);
    static_assert(valid_producer_grid(1u, 1) && valid_producer_grid(33'554'431u, 32));
    static_assert(!valid_producer_grid(0u, 1) && !valid_producer_grid(33'554'432u, 1));
    static_assert(!valid_producer_grid(1u, 0) && !valid_producer_grid(1u, 3) && !valid_producer_grid(1u, 64));
    check_eq("reducer_v1_clamped", reducer_grid_x(4096, 2'000'000, 1), max_blocks_128);
    check_eq("reducer_v4_clamped", reducer_grid_x(4096, 5'000'000, 4), int64_t(UINT32_MAX / 32u));
    check_eq("sum_routes_clamped", sum_routes_grid_x(int64_t(INT32_MAX) * 4096), max_blocks_128);
    for (unsigned routes : {1, 6, 177, 261}) {
        shape = launch_shape(17 * 64, routes, routes, 1, 128, 16, false, 256, 32, 0, false, false);
        for (unsigned active : {1u, (routes + 1) / 2, routes}) {
            std::vector<int> visits(active * 17);
            for (unsigned block = 0; block < shape.blocks; ++block) {
                auto r = tessera::rdna::regdirect::tile_range(block, shape.blocks, active);
                assert(r.item < active && r.stride);
                for (unsigned n = r.first; n < 17; n += r.stride) ++visits[17 * r.item + n];
            }
            for (int count : visits) assert(count == 1);
        }
    }
    // Shared planner contract: partial_cost_den, make_split_cost_spec, Routed==Dense parity on
    // the tested matrix, cache-fit vs cache-spill (single and paired), routed collapse, and overflow safety.
    using tessera::rdna::SplitCostSpec;
    using tessera::rdna::choose_splits;
    using tessera::rdna::m_tiles;
    using tessera::rdna::make_split_cost_spec;
    using tessera::rdna::partial_cost_den;
    static_assert(partial_cost_den(true) == 12 && partial_cost_den(false) == 6);
    static_assert(choose_splits<true>(64, SplitCostSpec{64, 1, 4096, 16, 32, 256}) == 1,
                  "omitted rho_den must disable Split-K");
    static_assert(make_split_cost_spec(64, 2, 1408, 8, 20, 80, 32, 32768, true, true).rho_den == 12);
    static_assert(make_split_cost_spec(64, 2, 1408, 8, 20, 80, 32, 32768, true, true).partial_width == 2);
    static_assert(make_split_cost_spec(64, 2, 1408, 8, 32, 128, 32, 16384, false, false).rho_den == 6);
    static_assert(make_split_cost_spec(64, 2, 1408, 8, 32, 128, 32, 16384, false, false).partial_width == 1);
    static_assert(m_tiles(1, 1, 0, true) == 1 && m_tiles(16, 1, 0, false) == 1);
    static_assert(m_tiles(32, 1, 0, false) == 2 && m_tiles(64, 1, 0, false) == 4);
    static_assert(m_tiles(64, 2, 0, false) == 2 && m_tiles(60, 1, 64, false) == 4);
    // Compile-time parity check between division-free choose_splits<true> and choose_splits<false>
    // across cap in {9, 40, 80, 128, 160, 256, INT32_MAX}, lds in {0, 4096, 16384, 32768},
    // rho in {6, 12}, partial_width in {1, 2}, and sampled 0 < t < cap plus boundary cap-1, cap, cap+22.
    constexpr auto routed_matches_dense = []() {
        constexpr int big_cap = std::numeric_limits<int>::max();
        constexpr int caps[] = {9, 40, 80, 128, 160, 256, big_cap};
        constexpr int lds_list[] = {0, 4096, 16384, 32768};
        constexpr int rhos[] = {6, 12};
        constexpr int widths[] = {1, 2};
        for (int cap : caps) {
            for (int lds : lds_list) {
                for (int rho : rhos) {
                    for (int pw : widths) {
                        SplitCostSpec spec{256, 2, 1408, 16, 32, cap, 32, 8, 0, lds, rho, pw};
                        if (cap == big_cap) {
                            for (int t : {1, 17, cap / 2, cap - 1}) {
                                if (choose_splits<true>(t, spec) != choose_splits<false>(t, spec)) return false;
                            }
                        } else {
                            for (int t = 1; t < cap; t += (cap > 64 ? 7 : 1)) {
                                if (choose_splits<true>(t, spec) != choose_splits<false>(t, spec)) return false;
                            }
                            if (choose_splits<true>(cap - 1, spec) != choose_splits<false>(cap - 1, spec)) return false;
                        }
                        if (choose_splits<true>(cap, spec) != 1 ||
                            choose_splits<true>(int64_t(cap) + 22, spec) != 1)
                            return false;
                    }
                }
            }
        }
        return true;
    };
    static_assert(routed_matches_dense());
    static_assert(choose_splits(64, SplitCostSpec{88, 1, 4096, 64, 32, 256, 32, 8, 48LL << 20, 0, 12, 1}) == 4);
    static_assert(choose_splits(64, SplitCostSpec{88, 1, 4096, 64, 32, 256, 32, 8, 1LL << 20, 0, 12, 1}) == 1);
    static_assert(choose_splits(64, SplitCostSpec{256, 1, 4096, 64, 32, 256, 32, 8, 48LL << 20, 4096, 6, 1}) == 4);
    static_assert(choose_splits(64, SplitCostSpec{256, 1, 4096, 64, 32, 256, 32, 8, 1LL << 20, 4096, 6, 1}) == 1);
    // Discriminating paired-partials cache-spill checks (both dense and routed):
    // 4 * pw * 1 * 64 * 4096 = 1 MiB * pw per slice. At cache_bytes = 4 MiB, pw=1 fits s=4 (4 MiB),
    // pw=2 with 8 MiB cache STILL selects s=4 (proving partial_unit scaling alone does not drop s),
    // while pw=2 with 4 MiB cache spills at s=4 (8 MiB > 4 MiB -> dram_mult=4) and drops to s=2.
    static_assert(choose_splits<false>(64, SplitCostSpec{256, 1, 4096, 64, 32, 256, 32, 8, 4LL << 20, 0, 12, 1}) == 4);
    static_assert(choose_splits<false>(64, SplitCostSpec{256, 1, 4096, 64, 32, 256, 32, 8, 8LL << 20, 0, 12, 2}) == 4);
    static_assert(choose_splits<false>(64, SplitCostSpec{256, 1, 4096, 64, 32, 256, 32, 8, 4LL << 20, 0, 12, 2}) == 2);
    static_assert(choose_splits<true>(64, SplitCostSpec{256, 1, 4096, 64, 32, 256, 32, 8, 4LL << 20, 0, 12, 1}) == 4);
    static_assert(choose_splits<true>(64, SplitCostSpec{256, 1, 4096, 64, 32, 256, 32, 8, 8LL << 20, 0, 12, 2}) == 4);
    static_assert(choose_splits<true>(64, SplitCostSpec{256, 1, 4096, 64, 32, 256, 32, 8, 4LL << 20, 0, 12, 2}) == 2);
    check_eq("cache_fit_48MiB_rho12", choose_splits(64, SplitCostSpec{88, 1, 4096, 64, 32, 256, 32, 8, 48LL << 20, 0, 12, 1}), 4);
    check_eq("cache_spill_1MiB_rho12", choose_splits(64, SplitCostSpec{88, 1, 4096, 64, 32, 256, 32, 8, 1LL << 20, 0, 12, 1}), 1);
    check_eq("cache_fit_48MiB_rho6", choose_splits(64, SplitCostSpec{256, 1, 4096, 64, 32, 256, 32, 8, 48LL << 20, 4096, 6, 1}), 4);
    check_eq("cache_spill_1MiB_rho6", choose_splits(64, SplitCostSpec{256, 1, 4096, 64, 32, 256, 32, 8, 1LL << 20, 4096, 6, 1}), 1);
    check_eq("single_width_cache_fit_4MiB_pw1", choose_splits<false>(64, SplitCostSpec{256, 1, 4096, 64, 32, 256, 32, 8, 4LL << 20, 0, 12, 1}), 4);
    check_eq("paired_cache_fit_8MiB_pw2", choose_splits<false>(64, SplitCostSpec{256, 1, 4096, 64, 32, 256, 32, 8, 8LL << 20, 0, 12, 2}), 4);
    check_eq("paired_cache_spill_4MiB_pw2", choose_splits<false>(64, SplitCostSpec{256, 1, 4096, 64, 32, 256, 32, 8, 4LL << 20, 0, 12, 2}), 2);
    check_eq("routed_paired_cache_fit_8MiB_pw2", choose_splits<true>(64, SplitCostSpec{256, 1, 4096, 64, 32, 256, 32, 8, 8LL << 20, 0, 12, 2}), 4);
    check_eq("routed_paired_cache_spill_4MiB_pw2", choose_splits<true>(64, SplitCostSpec{256, 1, 4096, 64, 32, 256, 32, 8, 4LL << 20, 0, 12, 2}), 2);
    // Routed device collapse stays <= planned reservation and collapses to 1 when live tiles >= capacity.
    auto routed = launch_shape(1024, 16, 16, 2, 128, 16, false, 160, 32, 4096, false, false);
    check_eq("routed_collapse_16", choose_splits<true>(16, make_split_cost_spec(128, 2, 1024, 16, 32, routed.split_capacity, routed.splits, 4096, false, false)), 8);
    check_eq("routed_collapse_64", choose_splits<true>(64, make_split_cost_spec(128, 2, 1024, 16, 32, routed.split_capacity, routed.splits, 4096, false, false)), 2);
    check_eq("routed_collapse_160", choose_splits<true>(160, make_split_cost_spec(128, 2, 1024, 16, 32, routed.split_capacity, routed.splits, 4096, false, false)), 1);
    check_eq("routed_collapse_cap2", choose_splits<true>(16, make_split_cost_spec(128, 2, 1024, 16, 32, routed.split_capacity, 2, 4096, false, false)), 2);
    check_eq("routed_collapse_cap1", choose_splits<true>(16, make_split_cost_spec(128, 2, 1024, 16, 32, routed.split_capacity, 1, 4096, false, false)), 1);
    auto small = launch_shape(2048, 16, 8, 1, 64, 16, false, 448, 32, 4096, false, false);
    check_eq("small_collapse_32", choose_splits<true>(32, make_split_cost_spec(64, 1, 2048, 16, 32, small.split_capacity, small.splits, 4096, false, false)), 4);
    check_eq("small_collapse_128", choose_splits<true>(128, make_split_cost_spec(64, 1, 2048, 16, 32, small.split_capacity, small.splits, 4096, false, false)), 2);
    check_eq("small_collapse_256", choose_splits<true>(256, make_split_cost_spec(64, 1, 2048, 16, 32, small.split_capacity, small.splits, 4096, false, false)), 1);
    check_eq("small_collapse_448", choose_splits<true>(448, make_split_cost_spec(64, 1, 2048, 16, 32, small.split_capacity, small.splits, 4096, false, false)), 1);
    check_eq("collapse_budget9", choose_splits<true>(9, make_split_cost_spec(32, 2, 132, 12, 32, 9, 2, 32768, false, false)), 1);
    for (bool gfx11 : {true, false}) {
        auto c = paired_width_boundary(gfx11);
        int lds = lds_bytes(c.window, c.projections, gfx11, false);
        auto shape = launch_shape(c.rows, c.routes, 4, c.projections, c.groups, 16, false,
                                  c.capacity, c.wgps, lds, gfx11, true);
        check_eq(gfx11 ? "paired_width_boundary.gfx1151.planned"
                       : "paired_width_boundary.gfx1201.planned", shape.splits, c.planned);
        auto live = [&](bool paired) {
            auto spec = make_split_cost_spec(c.groups, c.projections, c.rows, c.routes, c.wgps,
                                             c.capacity, shape.splits, lds, gfx11, paired);
            return choose_splits<true>(c.items * ((c.rows + 63) / 64), spec);
        };
        check_eq(gfx11 ? "paired_width_boundary.gfx1151.single"
                       : "paired_width_boundary.gfx1201.single", live(false), 4);
        check_eq(gfx11 ? "paired_width_boundary.gfx1151.paired"
                       : "paired_width_boundary.gfx1201.paired", live(true), c.live);
    }
    check_eq("cel_bal_dn_L14_M32_live", choose_splits<true>(576, make_split_cost_spec(88, 1, 4096, 32, 32, 256, 32, 16384, false, false)), 1);
    check_eq("cel_skew_dn_L14_M16_h12", choose_splits<true>(320, make_split_cost_spec(88, 1, 4096, 16, 32, 256, 32, 16384, false, false)), 1);
    // Fail-closed and overflow-safe bounds on degenerate or INT32_MAX inputs.
    constexpr int big = std::numeric_limits<int>::max();
    check_eq("invalid_tiles0", choose_splits(0, make_split_cost_spec(64, 1, 4096, 16, 32, 256, 32, 0, true, false)), 1);
    check_eq("invalid_cap0", choose_splits(64, make_split_cost_spec(64, 1, 4096, 16, 32, 0, 32, 0, true, false)), 1);
    check_eq("invalid_wgps0", choose_splits(64, make_split_cost_spec(64, 1, 4096, 16, 0, 256, 32, 0, true, false)), 1);
    check_eq("invalid_min_g0", choose_splits(64, SplitCostSpec{64, 1, 4096, 16, 32, 256, 32, 0, 0, 0, 12}), 1);
    check_eq("invalid_rho0", choose_splits(64, SplitCostSpec{64, 1, 4096, 16, 32, 256, 32, 8, 0, 0, 0, 1}), 1);
    check_eq("invalid_pw0", choose_splits(64, SplitCostSpec{64, 1, 4096, 16, 32, 256, 32, 8, 0, 0, 12, 0}), 1);
    check_eq("invalid_pw3", choose_splits(64, SplitCostSpec{64, 1, 4096, 16, 32, 256, 32, 8, 0, 0, 12, 3}), 1);
    check_eq("invalid_pw_neg", choose_splits<true>(16, SplitCostSpec{64, 1, 4096, 16, 32, 256, 32, 8, 0, 0, 12, -1}), 1);
    auto big_spec = make_split_cost_spec(big, 2, big, big, 32, 256, 32, 0, true, false);
    check_eq("overflow_max_dims", choose_splits(64, big_spec), 1);
    check_eq("overflow_max_dims_routed", choose_splits<true>(64, big_spec), 1);
    check_eq("overflow_max_tiles", choose_splits(int64_t(big) * 64, make_split_cost_spec(64, 1, 4096, 16, 32, 256, 32, 0, true, false)), 1);
    // route_pack plan: every route has one wave, every wave fits the workgroup and its LDS,
    // and the wave count is the least W with W * W * bins >= routes unless that bound caps it.
    namespace rt = tessera::rdna;
    for (int bins : {2, 9, 33, 257, 289, 513, 1025, 4097, rt::route_lds_words}) {
        int cap = rt::route_lds_words / bins < rt::route_max_waves ? rt::route_lds_words / bins : rt::route_max_waves;
        for (int64_t routes : {int64_t(0), int64_t(1), int64_t(31), int64_t(33), int64_t(512), int64_t(65536),
                               int64_t(1) << 20, int64_t(INT32_MAX)}) {
            int waves = rt::route_waves(routes, bins);
            int64_t segment = rt::route_segment(routes, waves);
            check_eq("route_waves fits", waves >= 1 && waves <= cap, 1);
            check_eq("route_segment", segment % 32 == 0 && segment * waves >= routes &&
                     segment < (routes + waves - 1) / waves + 32, 1);
            check_eq("route_waves least", waves == 1 || int64_t(waves - 1) * (waves - 1) * bins < routes, 1);
            check_eq("route_waves enough", int64_t(waves) * waves * bins >= routes || waves == cap, 1);
        }
    }
    check_eq("route_waves no bins", rt::route_waves(8, 1), 0);
    check_eq("route_waves LDS", rt::route_waves(8, rt::route_lds_words + 1), 0);
    check_eq("route_waves decode", rt::route_waves(32, 33), 1);
    for (unsigned count : {0u, 1u, 7u, 8u, 9u, 63u, 64u, 65u, unsigned(INT32_MAX)})
        for (int row = 0; row < rt::route_widths; ++row)
            check_eq("route_superblocks", rt::route_superblocks(count, row),
                     (int64_t(count) + (8 << row) - 1) / (8 << row));
    check_eq("route_rank lane 0", rt::route_rank(0xffffffffu, 0), 0);
    check_eq("route_rank", rt::route_rank(0b10110110u, 7), 4);
    check_eq("route_leader", rt::route_leader(0b10110110u), 7);
    check_eq("route_leader lane 31", rt::route_leader(0x80000001u), 31);
    // Fused top-k plan, E=32 top_k=4: 4 W bins + 6 routes bytes, one wave per token up to 32,
    // and the split path from 33 tokens, where a wave would route two (#2588). E=255 scans 8 cursor
    // chunks per wave, so 10 waves (80 steps) still fuse and 11 do not.
    static_assert(rt::topk_route_lds_bytes(1, 4, 33) == 156 && rt::topk_route_lds_bytes(32, 128, 33) == 4992 &&
                  rt::topk_route_lds_bytes(32, 4096, 33) == 28800);
    static_assert(rt::topk_route_waves(0, 0, 33) == 1 && rt::topk_route_waves(1, 4, 33) == 1 &&
                  rt::topk_route_waves(4, 16, 33) == 4 && rt::topk_route_waves(32, 128, 33) == 32 &&
                  rt::topk_route_waves(33, 132, 33) == 0 && rt::topk_route_waves(1024, 4096, 33) == 0);
    static_assert(rt::topk_route_waves(1, 1, rt::route_lds_words) == 0 && rt::topk_route_waves(1, 1, 1) == 0 &&
                  rt::topk_route_waves(1, 16, 2560) == 1 && rt::topk_route_waves(1, 16, 2561) == 0 &&
                  rt::topk_route_waves(10, 80, 256) == 10 && rt::topk_route_waves(11, 88, 256) == 0);
    for (int bins : {2, 33, 257, 4097, rt::route_lds_words})
        for (int64_t tokens : {int64_t(0), int64_t(1), int64_t(5), int64_t(33), int64_t(2725), int64_t(1) << 20})
            for (int top_k : {1, 4, 16}) {
                const int64_t routes = tokens * top_k;
                const int waves = rt::topk_route_waves(tokens, routes, bins);
                const bool fits = rt::topk_route_lds_bytes(waves, routes, bins) <= rt::route_lds_bytes;
                check_eq("topk_route_waves fits", waves == 0 || (fits && waves <= rt::route_max_waves &&
                                                                 waves <= (tokens > 1 ? tokens : 1)), 1);
                const int64_t one_each = tokens > 1 ? tokens : 1;
                check_eq("topk_route_waves one token per wave", waves == 0 || waves == one_each, 1);
                check_eq("topk_route_waves fused when one token per wave fits", waves != 0 ||
                         one_each > rt::route_max_waves || one_each * ((bins + 31) / 32) > rt::topk_fused_scan_steps ||
                         rt::topk_route_lds_bytes(int(one_each), routes, bins) > rt::route_lds_bytes, 1);
            }
    if (out && cap && used < cap) out[used] = '\0';
    return failures;
}

// One 16-lane row, run one lane after another. A row shift reads only earlier lanes, so the k-th
// previous() call of a lane finds the k-th argument of the lane Past places earlier already logged.
struct Row {
    static inline int lane, call;
    static inline uint32_t log[16][16];
    template<int Past> static uint32_t previous(uint32_t x) {
        uint32_t r = lane >= Past ? log[lane - Past][call] : 0;
        log[lane][call++] = x;
        return r;
    }
    static uint32_t perm(uint32_t hi, uint32_t lo, uint32_t sel) {
        uint64_t bytes = uint64_t(hi) << 32 | lo;
        uint32_t r = 0;
        for (int i = 0; i < 4; ++i) {
            unsigned s = (sel >> (8 * i)) & 0xff;
            assert(s < 8);
            r |= uint32_t((bytes >> (8 * s)) & 0xff) << (8 * i);
        }
        return r;
    }
};

// The decoded table index of every column, lane, rate other than four and window, against its closed form:
// the codes of this row and every earlier row of the column, newest lowest, then the seed above them.
template<int L, int R>
static int window_checks(uint64_t& seed) {
    int failures = 0;
    auto next = [&] { return seed = seed * 6364136223846793005ull + 1442695040888963407ull, seed ^ seed >> 29; };
    for (int trial = 0; trial < 2048; ++trial) {
        uint64_t bits[16];
        uint16_t history[8];
        for (auto& b : bits) b = next();
        for (auto& h : history) h = uint16_t(next());
        for (Row::lane = 0; Row::lane < 16; ++Row::lane) {
            int lane = Row::lane, shift = std::min((1 + lane) * R, 16);
            uint32_t state[8];
            Row::call = 0;
            tessera::rdna::regdirect::windows8<Row, L, R>(bits[lane], state);
            for (int j = 0; j < 8; ++j) {
                uint32_t want = uint32_t(history[j]) << shift;
                for (int t = 0; t <= lane && t * R < L; ++t)
                    want |= uint32_t((bits[lane - t] >> (j * R)) & ((1u << R) - 1)) << (t * R);
                uint32_t got = state[j] | uint32_t(history[j]) << shift;
                failures += ((got ^ want) & ((1u << L) - 1)) != 0;
            }
        }
    }
    return failures;
}

extern "C" int rdna_window_checks(char* out, size_t cap) {
    uint64_t seed = 2482;
    int failures = 0;
    size_t used = 0;
    auto rates = [&](auto window) {
        constexpr int L = decltype(window)::value;
        int counts[] = {window_checks<L, 1>(seed), window_checks<L, 2>(seed), window_checks<L, 3>(seed),
                        window_checks<L, 5>(seed), window_checks<L, 6>(seed), window_checks<L, 7>(seed),
                        window_checks<L, 8>(seed)};
        int index = 0;
        for (int r : {1, 2, 3, 5, 6, 7, 8}) {
            int n = counts[index++];
            if (n && out && used + 1 < cap) {
                int w = std::snprintf(out + used, cap - used, "FAIL window L=%d R=%d: %d column indices differ\n", L, r, n);
                if (w > 0) used += size_t(w) < cap - used ? size_t(w) : cap - used - 1;
            }
            failures += n;
        }
    };
    rates(std::integral_constant<int, 10>{});
    rates(std::integral_constant<int, 11>{});
    rates(std::integral_constant<int, 12>{});
    rates(std::integral_constant<int, 13>{});
    rates(std::integral_constant<int, 14>{});
    if (out && cap && used < cap) out[used] = '\0';
    return failures;
}

int main() {
    char msg[4096]{}, windows[4096]{};
    int failures = rdna_launch_checks(msg, sizeof(msg)) + rdna_window_checks(windows, sizeof(windows));
    if (failures) std::fprintf(stderr, "%s%s", msg, windows);
    return failures ? 1 : 0;
}
#else
#define TESSERA_RDNA_STANDALONE
#include "rdna_regdirect.cu"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace tessera::rdna::regdirect;

static void check(hipError_t status) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(status));
        std::exit(1);
    }
}

template<class T> struct Buffer {
    T* ptr = nullptr;
    size_t size;
    explicit Buffer(const std::vector<T>& host) : size(host.size()) {
        if (size) {
            check(hipMalloc(&ptr, size * sizeof(T)));
            check(hipMemcpy(ptr, host.data(), size * sizeof(T), hipMemcpyHostToDevice));
        }
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { if (ptr) check(hipFree(ptr)); }
    std::vector<T> read() const {
        std::vector<T> host(size);
        if (size) check(hipMemcpy(host.data(), ptr, size * sizeof(T), hipMemcpyDeviceToHost));
        return host;
    }
};

static size_t exact_comparisons, banded_comparisons;
static int peak_bf16_ulps;
static int processors, cu_lds;
static bool gfx1151;
static float f32(uint16_t x) { return __builtin_bit_cast(float, uint32_t(x) << 16); }
template<class T> void equal(const char* name, const std::vector<T>& actual, const std::vector<T>& want,
                             const std::vector<Bounds>* bounds = nullptr) {
    for (size_t i = 0; i < want.size(); ++i) {
        if (actual.at(i) == want[i]) { ++exact_comparisons; continue; }
        if (!(bounds && (*bounds)[i].lo < (*bounds)[i].hi &&
                f32(actual[i]) >= (*bounds)[i].lo && f32(actual[i]) <= (*bounds)[i].hi)) {
            std::fprintf(stderr, "%s[%zu] got %#llx expected %#llx\n", name, i,
                         static_cast<unsigned long long>(actual[i]), static_cast<unsigned long long>(want[i]));
            std::exit(1);
        }
        auto ordered = [](uint16_t x) { return x & 0x8000 ? -int(x & 0x7fff) : int(x); };
        peak_bf16_ulps = std::max(peak_bf16_ulps, std::abs(ordered(actual[i]) - ordered(want[i])));
        ++banded_comparisons;
    }
}

// Host oracle for OCP E4M3FN and BF16 round-to-nearest-even.
static float fp8(uint8_t byte) {
    if ((byte & 127) == 127) return NAN;
    int e = (byte & 127) >> 3, f = byte & 7;
    return std::copysign(std::ldexp(float(e ? 8 + f : f), e ? e - 10 : -9), byte & 128 ? -1.f : 1.f);
}

struct Atom { uint8_t a[16], b[16]; };

extern "C" __global__ void rdna_wmma_atom(const Atom* input, float* out) {
#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
    using namespace tessera::rdna;
    int lane = threadIdx.x;
    int k = sizeof(Activation) == 8 ? wmma_k_fp8(lane, 0) : 0;
    Activation a, b;
    __builtin_memcpy(&a, input[blockIdx.x].a + k, sizeof(a));
    __builtin_memcpy(&b, input[blockIdx.x].b + k, sizeof(b));
    auto d = RDNA_WMMA(activation_operand<false>(a, nullptr), activation_operand<false>(b, nullptr), F32Fragment{});
    out[blockIdx.x * 32 + lane] = d[0];
#endif
}

static void probe_atoms() {
    enum Kind { cancel, all_negative, zero_mass, signed_zero };
    const char* names[] = {"cancellation", "all-negative", "zero-mass", "signed-zero"};
    for (auto kind : {cancel, all_negative, zero_mass, signed_zero}) {
        std::vector<Atom> atoms;
        int positions = kind == zero_mass ? 1 : 16;
        for (uint8_t mag : {0x08, 0x30, 0x38, 0x40, 0x70}) for (int i = 0; i < positions; ++i) {
            for (int j = 0; j < (kind == cancel ? 16 : 1); ++j) {
                if (kind == cancel && j == i) continue;
                Atom atom{};
                for (int k = 0; k < 16; ++k) {
                    atom.b[k] = mag;
                    if (kind == all_negative) atom.a[k] = k == i ? 0xb0 : 0xb8; // -0.5 or -1
                    if (kind == zero_mass || kind == signed_zero) {
                        if (k & 1) atom.a[k] = 0x80;           // -0 * positive
                        else atom.b[k] |= 0x80;                // +0 * negative
                    }
                }
                if (kind == cancel) { atom.a[i] = 0x38; atom.a[j] = 0xb8; }
                if (kind == signed_zero) atom.a[i] = 0x38;
                atoms.push_back(atom);
                if (kind == cancel) {
                    int k = (j + 1) % 16;
                    atom.a[k == i ? (k + 1) % 16 : k] = 1; // one E4M3FN subnormal
                    atoms.push_back(atom);
                    Atom multi{};
                    for (int m = 0; m < 16; ++m) {
                        multi.b[m] = mag;
                        multi.a[m] = m == i ? 0x38 : (m == j ? 0xb8 : 0x81); // +1, -1, 14 x -subnormal
                    }
                    atoms.push_back(multi);
                }
            }
        }
        Buffer<Atom> input(atoms);
        Buffer<float> output(std::vector<float>(32 * atoms.size(), NAN));
        hipLaunchKernelGGL(rdna_wmma_atom, dim3(atoms.size()), dim3(32), 0, nullptr, input.ptr, output.ptr);
        check(hipGetLastError());
        auto result = output.read();
        size_t banded = 0;
        double peak = 0;
        bool zero_dot_residual = false;
        for (size_t i = 0; i < atoms.size(); ++i) {
            float dot = 0, mass = 0;
            for (int k = 0; k < 16; ++k) {
                float term = fp8(atoms[i].a[k]) * fp8(atoms[i].b[k]);
                dot += term;
                mass += std::abs(term);
            }
            auto b = wmma_bounds(dot, mass, kind == signed_zero, 16, 1);
            for (int lane = 0; lane < 32; ++lane) {
                float got = result[32 * i + lane];
                if (__builtin_bit_cast(uint32_t, got) == __builtin_bit_cast(uint32_t, dot)) continue;
                if (!(gfx1151 && (kind == cancel || kind == signed_zero) && got >= b.lo && got <= b.hi)) {
                    std::fprintf(stderr, "probe %s atom %zu lane %d got %a expected %a in [%a,%a]\n",
                                 names[kind], i, lane, got, dot, b.lo, b.hi);
                    std::exit(1);
                }
                peak = std::max(peak, double(std::abs(got - dot)) / mass);
                zero_dot_residual |= dot == 0 && got != 0;
                ++banded;
            }
        }
        std::printf("FP32 probe %s exact=%zu banded=%zu peak_abs_error_over_mass=%a\n",
                    names[kind], result.size() - banded, banded, peak);
        if (kind == cancel && gfx1151 && !zero_dot_residual) {
            std::fprintf(stderr, "missing gfx1151 signed WMMA cancellation residual\n");
            std::exit(1);
        }
    }
}

static uint16_t bf16(float x) {
    if (std::isnan(x)) return 0x7fff;
    uint32_t bits = __builtin_bit_cast(uint32_t, x);
    uint32_t hi = bits >> 16, lo = uint16_t(bits);
    return hi + (lo > 0x8000 || (lo == 0x8000 && (hi & 1)));
}
// Sample only the device exponential. The CPU still computes every dot, scale, clamp and rounding.
__global__ void reference_exp(float* values, float limit) {
    unsigned bits = blockIdx.x * blockDim.x + threadIdx.x;
    values[bits] = expf(-fminf(__uint_as_float(bits << 16), limit));
}

static constexpr uint8_t palette[] = {0, 0xb8, 0x28, 0x32, 0xb0, 0x38, 0x3c, 0xb5, 0x36, 0x24, 0x40};

// Gather boundary and random rows, repeated rows and both out-of-range IDs through int32 and int64 IDs.
// Each valid output is the exact E4M3FN value times its FP32 row scale, rounded once to BF16.
template<class Id>
static void gather_ids_check(Params a, int64_t words_numel, const std::vector<float>& scales,
                             const std::vector<uint8_t>& decoded, int N, int K, const std::vector<Id>& ids) {
    Buffer<float> ws(scales);
    Buffer<Id> id(ids);
    Buffer<uint16_t> out(std::vector<uint16_t>(ids.size() * K, 0xad));
    a.w_scale = ws.ptr;
    GatherArgs g{id.ptr, out.ptr, int64_t(ids.size()), words_numel, K / 16, N, sizeof(Id) == 8};
    check(gather_launch(gather_kernel_for(a.window), a, g, nullptr));
    check(hipDeviceSynchronize());
    std::vector<uint16_t> want(ids.size() * K, 0);
    for (size_t t = 0; t < ids.size(); ++t)
        if (ids[t] >= 0 && ids[t] < N)
            for (int k = 0; k < K; ++k) want[t * K + k] = bf16(fp8(decoded[size_t(ids[t]) * K + k]) * scales[ids[t]]);
    equal("GATHER", out.read(), want);
}

static void gather_rows_check(const Params& a, int64_t words_numel, const std::vector<float>& scales,
                              const std::vector<uint8_t>& decoded, int N, int K, std::mt19937& gen) {
    std::vector<int64_t> ids{0, N - 1, -1, N, N - 1, 0, (N - 1) / 2, int64_t(1) << 40};
    for (int r = 0; r < 128 && r < N; ++r) ids.push_back(r);
    for (int i = 0; i < 61; ++i) ids.push_back(gen() % N);
    gather_ids_check(a, words_numel, scales, decoded, N, K, ids);
    gather_ids_check(a, words_numel, scales, decoded, N, K, std::vector<int32_t>(ids.begin(), ids.begin() + 7));
    gather_ids_check(a, words_numel, scales, decoded, N, K, std::vector<int32_t>{});
}

template<bool Full = false>
static void exercise(int L, int E, int P, int NT, int M, int a_mode, bool dump_only = false,
                     bool global_table = false, float limit = 2.117f, int G = 8, int N = 135,
                     bool rate4 = false, int guard = 1, bool positive = false, int budget = 0,
                     bool last_expert = false, int partials_offset = 0) {
    const int T = (N + 63) / 64;
    const int K = 16 * G;
    const int top = E == 1 ? 1 : 3, routes = M * top, size = 1 << L;
    std::vector<int> ids(routes), sorted(routes), offsets(E + 1, 0), prefix(E + 1, 0);
    for (int i = 0; i < routes; ++i) {
        // Repeated IDs within a token are independent routes. The mixed case leaves expert 1 empty.
        int mixed = (i / top + (i % top == 2)) % 3 == 0 ? 0 : 2 + i / top % 2;
        ids[i] = last_expert ? E - 1 : E == 1 ? 0 : mixed;
        ++offsets[ids[i] + 1];
    }
    int peak = *std::max_element(offsets.begin(), offsets.end());
    int bm = E == 1 ? 0 : (peak > 32 && P == 1 ? 64 : peak > 16 ? 32 : 16);
    int workgroups;
    auto entry = kernel_for(L, P, NT, m_tiles_for(routes, P, bm, dump_only, false), dump_only);
    int bytes_per_block = lds_bytes(L, NT, gfx1151, dump_only);
    check(resident_workgroups(entry, processors, cu_lds, bytes_per_block, workgroups));
    auto shape = launch_shape(N, routes, E, P, G, bm, dump_only, budget ? budget : workgroups, processors,
                              bytes_per_block, gfx1151, false);
    std::mt19937 gen(1049 + L);
    std::vector<int32_t> words, perm, sums;
    std::vector<int64_t> expert_offsets{0};
    const int S = Full ? T : 1, W = Full ? 4 : 1;
    std::vector<int16_t> seeds(E * S * P * G * W * 16);
    int table_experts = global_table ? 1 : E;
    std::vector<uint8_t> tables(table_experts * NT * size), decoded(E * P * N * K);
    std::vector<float> scales(E * P * N);
    for (auto& x : tables) x = dump_only ? uint8_t(gen()) : palette[gen() % std::size(palette)];
    if (positive) for (auto& x : tables) x &= 127;
    for (auto& x : scales) x = (int(gen() % 23) + 3) * .0713f;
    for (int e = 0; e < E; ++e) {
        constexpr int mixed[] = {8, 1, 4, 3, 7, 2, 6, 5};
        std::vector<int> rates(G), order(G);
        for (int g = 0; g < G; ++g) rates[g] = mixed[g % 8];
        std::rotate(rates.begin(), rates.begin() + e % G, rates.end());
        if (e == 1 || rate4) std::fill(rates.begin(), rates.end(), 4);
        if (e == 2) rates[0] = rates[1] = 3;
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return rates[i] < rates[j]; });
        perm.insert(perm.end(), order.begin(), order.end());
        sums.push_back(0);
        for (int g : order) sums.push_back(sums.back() + rates[g]);
        const int stride = sums.back() * 32;
        words.resize(expert_offsets.back() + T * P * stride);
        for (int p = 0; p < P; ++p) for (int s = 0; s < G; ++s) {
            int g = order[s], r = rates[g];
            for (int c = 0; c < 16; ++c) {
                unsigned state = 1 + gen() % (size - 1);
                for (int n = 0; n < T * 64; ++n) {
                    int t = n / 64, b = n % 64 / 16, u = n % 16;
                    // Give each full wave a distinct start so a compact read cannot pass by accident.
                    if (Full && n && !u) state ^= size - 1;
                    if (!n || (Full && !u)) seeds[((((e * S + t) * P + p) * G + s) * W + b) * 16 + c] = state;
                    unsigned code = n < N ? gen() % (1 << r) : 0;
                    // Scatter each scalar bit to its specified dword, independent of the GPU reader.
                    for (int bit = 0; bit < r; ++bit) {
                        int i = (8 * b + c % 8) * r + bit;
                        int64_t base = expert_offsets.back() + (t * P + p) * stride + 32 * sums[e * (G + 1) + s];
                        words[base + 32 * (i / 32) + u + 16 * (c / 8)] |= ((code >> bit) & 1u) << (i % 32);
                    }
                    state = ((state << r) | code) & (size - 1);
                    if (n < N) decoded[((e * P + p) * N + n) * K + g * 16 + c] =
                        tables[((global_table ? 0 : e) * NT + (NT == 1 ? 0 : p)) * size + state];
                }
            }
        }
        expert_offsets.push_back(words.size());
    }
    Buffer<int32_t> w(words), kp(perm), rs(sums);
    Buffer<int64_t> eo(expert_offsets);
    Buffer<int16_t> sd(seeds);
    Buffer<uint8_t> tab(tables), bytes(std::vector<uint8_t>(decoded.size(), 0xad));
    Params a{};
    a.seed_tiles = S; a.seed_waves = W;
    a.words = w.ptr; a.expert_offsets = eo.ptr; a.kperm = kp.ptr; a.rate_offsets = rs.ptr;
    a.seeds = sd.ptr; a.tables = tab.ptr; a.dump = bytes.ptr;
    a.experts = E; a.table_experts = table_experts; a.rows = N; a.groups = G; a.window = L;
    a.routes = routes; a.top_k = top; a.a_row_mode = a_mode; a.limit = limit;
    if (dump_only) {
        check(launch(a, P, NT, true, nullptr, shape, bytes_per_block));
        equal("DUMP", bytes.read(), decoded);
        if (E == 1 && P == 1) gather_rows_check(a, int64_t(words.size()), scales, decoded, N, K, gen);
        return;
    }

    std::vector<float> weights(routes);
    std::iota(sorted.begin(), sorted.end(), 0);
    std::stable_sort(sorted.begin(), sorted.end(), [&](int i, int j) { return ids[i] < ids[j]; });
    for (int e = 0; e < E; ++e) {
        int width = 16 * shape.mt;
        prefix[e + 1] = prefix[e] + (offsets[e + 1] + width - 1) / width;
        offsets[e + 1] += offsets[e];
    }
    auto live_splits = [&](int cap) {
        return choose_splits<true>(int64_t(prefix.back()) * T,
                                   make_split_cost_spec(G, P, N, routes, shape.wgps, shape.split_capacity, cap,
                                                        bytes_per_block, gfx1151, false));
    };
    if (positive && E > 1) {
        int splits = live_splits(shape.splits);
        if (splits != 4 || (last_expert && (bm != 64 || prefix[E-1] != 0))) {
            std::fprintf(stderr, "positive routed fixture missed its four-slice tile\n");
            std::exit(1);
        }
    }
    const int xrows = a_mode == 0 ? M : routes;
    std::vector<uint8_t> x(xrows * K);
    std::vector<float> as(xrows);
    for (auto& v : x) v = palette[gen() % std::size(palette)];
    if (positive) for (auto& v : x) v &= 127;
    if (!positive && !x.empty()) x.back() = 0xff;
    for (auto& v : as) v = (1 + gen() % 17) * .03391f;
    for (auto& v : weights) v = (1 + gen() % 9) * .0931f;
    // Canaries surround the output. In particular M=0 must leave both intact.
    std::vector<uint16_t> expected(guard + routes * N + 1, 0xdead);
    Buffer<uint16_t> out(expected);
    Buffer<float> ws(scales), axs(as), rw(weights);
    Buffer<uint8_t> ax(x);
    Buffer<int> off(offsets), sort(sorted), pre(prefix);
    a.w_scale = ws.ptr; a.a_scale = axs.ptr; a.route_weight = E > 1 && P == 1 ? rw.ptr : nullptr;
    a.x = ax.ptr; a.out = out.ptr + guard;
    if (E > 1) { a.offsets = off.ptr; a.sorted = sort.ptr; a.prefix = pre.ptr; }
    size_t partial_elems = shape.splits == 1 ? 0 : size_t(shape.splits) * P * routes * N;
    Buffer<float> partials(std::vector<float>(partial_elems ? partials_offset + partial_elems : 0, NAN));
    a.partials = partial_elems ? partials.ptr + partials_offset : nullptr;
    int max_carry_planes = carry_planes_for(shape.parts, shape.parts, true);
    size_t carry_elems = max_carry_planes ? size_t(max_carry_planes) * shape.blocks * P * shape.mt * 8 * launch_threads : 0;
    Buffer<float> carry(std::vector<float>(carry_elems, NAN));
    a.carry = carry_elems ? carry.ptr : nullptr;
    if (partials_offset) {
        if (shape.splits <= 1 || N % 4 != 0 || reinterpret_cast<uintptr_t>(a.out) % 8 != 0 ||
            reinterpret_cast<uintptr_t>(a.partials) % 16 == 0) {
            std::fprintf(stderr, "misaligned partials fixture failed to isolate partials%%16!=0 fallback\n");
            std::exit(1);
        }
    }
    check(launch(a, P, NT, false, nullptr, shape, bytes_per_block));
    if (partials_offset) {
        auto scratch = partials.read();
        for (int i = 0; i < partials_offset; ++i) if (!std::isnan(scratch[i])) {
            std::fprintf(stderr, "misaligned partials launch overwrote leading canary\n");
            std::exit(1);
        }
    }
    std::vector<std::vector<uint16_t>> outputs{out.read()};
    if (E > 1 && shape.splits > 1 && live_splits(shape.splits) == 1) {
        for (float unused : partials.read()) if (!std::isnan(unused)) {
            std::fprintf(stderr, "single live slice wrote split scratch\n");
            std::exit(1);
        }
    }
    if (shape.splits > 1) {
        for (int slices = shape.splits / 2; slices; slices /= 2) {
            check(hipMemcpy(out.ptr, expected.data(), expected.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
            shape.splits = slices;
            check(launch(a, P, NT, false, nullptr, shape, bytes_per_block));
            outputs.push_back(out.read());
            equal("Split-K parity", outputs.back(), outputs.front());
        }
    }
    std::vector<float> exps;
    if (P == 2) {
        Buffer<float> device_exp(std::vector<float>(65536, 0));
        hipLaunchKernelGGL(reference_exp, dim3(256), dim3(256), 0, nullptr, device_exp.ptr, a.limit);
        check(hipGetLastError());
        exps = device_exp.read();
    }
    const bool banded = gfx1151 && !positive;
    std::vector<std::vector<Bounds>> bounds(outputs.size(), std::vector<Bounds>(banded ? expected.size() : 0));
    for (int pos = 0; pos < routes; ++pos) {
        int flat = sorted[pos], e = ids[flat], m = a_mode == 0 ? flat / top : (a_mode == 1 ? pos : flat);
        for (int n = 0; n < N; ++n) {
            float dot[2]{}, mass[2]{}, v[2]{};
            bool negzero[2]{};
            auto scaled = [&](int p, float value) { return (value * as[m]) * scales[(e * P + p) * N + n]; };
            for (int p = 0; p < P; ++p) {
                for (int k = 0; k < K; ++k) {
                    float av = fp8(x[m * K + k]), wv = fp8(decoded[((e * P + p) * N + n) * K + k]);
                    float term = av * wv;
                    dot[p] += term;
                    mass[p] += std::abs(term);
                    negzero[p] |= rdna_negative_zero_product(av, wv);
                }
                v[p] = scaled(p, dot[p]);
            }
            auto finish = [&](float gate, float exp_gate, float up) {
                if (P == 1) return bf16(E > 1 ? gate * weights[pos] : gate);
                gate = std::min(f32(bf16(gate)), a.limit);
                up = std::clamp(f32(bf16(up)), -a.limit, a.limit);
                return bf16((gate / (1.f + exps[bf16(exp_gate)])) * up);
            };
            int idx = guard + (P == 2 ? pos : flat) * N + n;
            expected[idx] = finish(v[0], v[0], v[P-1]);
            for (size_t j = 0; banded && j < outputs.size(); ++j) {
                if (outputs[j][idx] == expected[idx] || !std::isfinite(f32(expected[idx]))) continue;
                float ends[2][2]{};
                for (int p = 0; p < P; ++p) {
                    auto b = wmma_bounds(dot[p], mass[p], negzero[p], K, shape.parts);
                    ends[p][0] = scaled(p, b.lo);
                    ends[p][1] = scaled(p, b.hi);
                }
                // The positive sigmoid denominator is monotone on the gate interval.
                for (float gate : ends[0]) for (float exp_gate : ends[0]) for (float up : ends[P-1]) {
                    float y = f32(finish(gate, exp_gate, up));
                    bounds[j][idx].lo = std::min(bounds[j][idx].lo, y);
                    bounds[j][idx].hi = std::max(bounds[j][idx].hi, y);
                }
            }
        }
    }
    for (size_t j = 0; j < outputs.size(); ++j)
        equal("WMMA output and canaries", outputs[j], expected, banded ? &bounds[j] : nullptr);
}

// Check live paired tiles, ordered Split-K reduction, and untouched inactive slices.
template<bool Full = false>
static void exercise_paired_collapse(PairedCollapseCase c, int L = PairedCollapseCase::window, bool mixed = false) {
    const int E = c.bm ? 4 : 1, top = c.bm ? 3 : 1;
    const int routes = c.routes, M = routes / top, guard = c.guard;
    const int P = c.projections, N = c.rows, G = c.groups, budget = c.capacity, want_live = c.live;
    const int NT = P, T = (N + 63) / 64, K = 16 * G, size = 1 << L;
    std::vector<int> ids(routes);
    if (c.bm) {
        ids[2] = ids[7] = ids.back() = 2;
        if (c.bm == 16 && c.items == 3) ids.back() = 3;
    }
    std::vector<int> sorted(routes), offsets(E + 1, 0), prefix(E + 1, 0);
    for (int id : ids) ++offsets[id + 1];
    std::iota(sorted.begin(), sorted.end(), 0);
    std::stable_sort(sorted.begin(), sorted.end(), [&](int i, int j) { return ids[i] < ids[j]; });
    for (int e = 0; e < E; ++e) {
        if (c.bm) prefix[e + 1] = prefix[e] + (offsets[e + 1] + c.bm - 1) / c.bm;
        offsets[e + 1] += offsets[e];
    }
    int bytes_per_block = lds_bytes(L, NT, gfx1151, false);
    auto shape = launch_shape(N, routes, E, P, G, c.bm, false, budget, c.wgps,
                              bytes_per_block, gfx1151, true);
    const int items = c.bm ? prefix.back() : shape.items;
    int live = c.bm ? choose_splits<true>(
        int64_t(items) * T,
        make_split_cost_spec(G, P, N, routes, shape.wgps, shape.split_capacity, shape.splits,
                             bytes_per_block, gfx1151, true)) : shape.splits;
    if (items != c.items || shape.splits != c.planned || live != want_live) {
        std::fprintf(stderr, "paired collapse P=%d N=%d budget=%d got %d items and %d->%d splits, expected %d items and %d->%d splits\n",
                     P, N, budget, items, shape.splits, live, c.items, c.planned, want_live);
        std::exit(1);
    }
    std::mt19937 gen(4099 + 17 * P + N + budget);
    std::vector<int32_t> words, perm, sums;
    std::vector<int64_t> expert_offsets{0};
    const int S = Full ? T : 1, W = Full ? 4 : 1;
    std::vector<int16_t> seeds(E * S * P * G * W * 16);
    std::vector<uint8_t> tables(E * NT * size), decoded(E * P * N * K);
    std::vector<float> scales(E * P * N);
    for (auto& v : tables) v = palette[gen() % std::size(palette)];
    for (auto& v : scales) v = (int(gen() % 11) + 2) * 0.03125f;
    for (int e = 0; e < E; ++e) {
        std::vector<int> order(G);
        std::iota(order.begin(), order.end(), 0);
        perm.insert(perm.end(), order.begin(), order.end());
        sums.push_back(0);
        for (int g = 0; g < G; ++g) sums.push_back(sums.back() + (mixed ? g + 1 : 4));
        const int stride = sums.back() * 32;
        words.resize(expert_offsets.back() + T * P * stride);
        for (int p = 0; p < P; ++p) for (int s = 0; s < G; ++s) {
            const int r = mixed ? s + 1 : 4;
            for (int c = 0; c < 16; ++c) {
                unsigned state = 1 + gen() % (size - 1);
                for (int n = 0; n < T * 64; ++n) {
                    int t = n / 64, b = n % 64 / 16, u = n % 16;
                    if (Full && n && !u) state ^= size - 1;
                    if (!n || (Full && !u)) seeds[((((e * S + t) * P + p) * G + s) * W + b) * 16 + c] = state;
                    unsigned code = n < N ? gen() % (1 << r) : 0;
                    for (int bit = 0; bit < r; ++bit) {
                        int i = (8 * b + c % 8) * r + bit;
                        int64_t base = expert_offsets.back() + (t * P + p) * stride + 32 * sums[e * (G + 1) + s];
                        words[base + 32 * (i / 32) + u + 16 * (c / 8)] |= ((code >> bit) & 1u) << (i % 32);
                    }
                    state = ((state << r) | code) & (size - 1);
                    if (n < N) decoded[((e * P + p) * N + n) * K + s * 16 + c] =
                        tables[(e * NT + (NT == 1 ? 0 : p)) * size + state];
                }
            }
        }
        expert_offsets.push_back(words.size());
    }
    std::vector<uint8_t> x(M * K), x_lo(M * K);
    std::vector<float> as(M), as_lo(M), weights(routes);
    for (auto& v : x) v = palette[gen() % std::size(palette)];
    for (auto& v : x_lo) v = palette[gen() % std::size(palette)];
    for (auto& v : as) v = (1 + gen() % 7) * 0.03125f;
    for (auto& v : as_lo) v = (1 + gen() % 7) * 0.015625f;
    for (auto& v : weights) v = (1 + gen() % 7) * 0.0625f;

    Buffer<int32_t> w(words), kp(perm), rs(sums);
    Buffer<int64_t> eo(expert_offsets);
    Buffer<int16_t> sd(seeds);
    Buffer<uint8_t> tab(tables), ax(x), ax_lo(x_lo);
    Buffer<float> ws(scales), axs(as), axs_lo(as_lo), rw(weights);
    Buffer<int> off(offsets), sort(sorted), pre(prefix);
    std::vector<uint16_t> expected(guard + routes * N + 1, 0xdead);
    Buffer<uint16_t> out(expected);
    size_t slice_floats = size_t(P) * routes * N * 2;
    Buffer<float> partials(std::vector<float>(size_t(shape.splits) * slice_floats, NAN));
    int carry_planes = carry_planes_for(shape.parts, shape.splits, c.bm != 0);
    size_t carry_elems = carry_planes ? size_t(carry_planes) * shape.blocks * P * shape.mt * 8 * launch_threads : 0;
    Buffer<float> carry(std::vector<float>(carry_elems, NAN));
    Params a{};
    a.seed_tiles = S; a.seed_waves = W;
    a.words = w.ptr; a.expert_offsets = eo.ptr; a.kperm = kp.ptr; a.rate_offsets = rs.ptr;
    a.seeds = sd.ptr; a.tables = tab.ptr; a.w_scale = ws.ptr;
    a.a_scale = axs.ptr; a.a_scale_lo = axs_lo.ptr;
    a.x = ax.ptr; a.x_lo = ax_lo.ptr;
    if (c.bm) {
        a.route_weight = P == 1 ? rw.ptr : nullptr;
        a.offsets = off.ptr; a.sorted = sort.ptr; a.prefix = pre.ptr;
    }
    a.out = out.ptr + guard; a.partials = partials.ptr; a.carry = carry_elems ? carry.ptr : nullptr;
    a.experts = E; a.table_experts = E; a.rows = N; a.groups = G; a.window = L;
    a.routes = routes; a.top_k = top; a.a_row_mode = 0; a.limit = 7.f;
    check(launch(a, P, NT, false, nullptr, shape, bytes_per_block));
    auto got = out.read();
    auto scratch = partials.read();
    if (want_live == 1) {
        for (float unused : scratch) if (!std::isnan(unused)) {
            std::fprintf(stderr, "paired collapse live=1 wrote split scratch\n");
            std::exit(1);
        }
    } else {
        for (size_t i = 0; i < size_t(want_live) * slice_floats; ++i) if (!std::isfinite(scratch[i])) {
            std::fprintf(stderr, "paired collapse live=%d left active slice non-finite at %zu\n", want_live, i);
            std::exit(1);
        }
        for (size_t i = size_t(want_live) * slice_floats; i < scratch.size(); ++i) if (!std::isnan(scratch[i])) {
            std::fprintf(stderr, "paired collapse live=%d wrote inactive slice at %zu\n", want_live, i);
            std::exit(1);
        }
    }
    std::vector<float> exps;
    if (P == 2) {
        Buffer<float> device_exp(std::vector<float>(65536, 0));
        hipLaunchKernelGGL(reference_exp, dim3(256), dim3(256), 0, nullptr, device_exp.ptr, a.limit);
        check(hipGetLastError());
        exps = device_exp.read();
    }
    std::vector<Bounds> bounds(gfx1151 ? expected.size() : 0);
    for (int pos = 0; pos < routes; ++pos) {
        int flat = sorted[pos], e = ids[flat], m = flat / top;
        bool route_changed = false;
        for (int n = 0; n < N; ++n) {
            float d_hi[2]{}, m_hi[2]{}, d_lo[2]{}, m_lo[2]{}, v[2]{}, v_s[2]{};
            bool nz_hi[2]{}, nz_lo[2]{};
            for (int p = 0; p < P; ++p) {
                for (int k = 0; k < K; ++k) {
                    float wv = fp8(decoded[((e * P + p) * N + n) * K + k]);
                    float ah = fp8(x[m * K + k]), al = fp8(x_lo[m * K + k]);
                    float th = ah * wv, tl = al * wv;
                    d_hi[p] += th; m_hi[p] += std::abs(th); nz_hi[p] |= rdna_negative_zero_product(ah, wv);
                    d_lo[p] += tl; m_lo[p] += std::abs(tl); nz_lo[p] |= rdna_negative_zero_product(al, wv);
                }
                float hi_term = d_hi[p] * as[m];
                float comb = hi_term;
                if (d_lo[p] != 0.f) comb += d_lo[p] * as_lo[m];
                float sc = scales[(e * P + p) * N + n];
                v_s[p] = hi_term * sc;
                v[p] = comb * sc;
            }
            auto finish = [&](float gate, float exp_gate, float up) {
                if (P == 1) return bf16(gate * (c.bm ? weights[pos] : 1.f));
                gate = std::min(f32(bf16(gate)), a.limit);
                up = std::clamp(f32(bf16(up)), -a.limit, a.limit);
                return bf16((gate / (1.f + exps[bf16(exp_gate)])) * up);
            };
            int idx = guard + (P == 2 ? pos : flat) * N + n;
            expected[idx] = finish(v[0], v[0], v[P - 1]);
            route_changed |= got[idx] != finish(v_s[0], v_s[0], v_s[P - 1]);
            if (gfx1151 && got[idx] != expected[idx] && std::isfinite(f32(expected[idx]))) {
                float ends[2][2]{};
                for (int p = 0; p < P; ++p) {
                    auto bh = wmma_bounds(d_hi[p], m_hi[p], nz_hi[p], K, shape.parts);
                    float lo_c = bh.lo * as[m], hi_c = bh.hi * as[m];
                    auto bl = wmma_bounds(d_lo[p], m_lo[p], nz_lo[p], K, shape.parts);
                    lo_c += bl.lo * as_lo[m];
                    hi_c += bl.hi * as_lo[m];
                    float sc = scales[(e * P + p) * N + n];
                    ends[p][0] = lo_c * sc;
                    ends[p][1] = hi_c * sc;
                }
                for (float gate : ends[0]) for (float exp_gate : ends[0]) for (float up : ends[P - 1]) {
                    float y = f32(finish(gate, exp_gate, up));
                    bounds[idx].lo = std::min(bounds[idx].lo, y);
                    bounds[idx].hi = std::max(bounds[idx].hi, y);
                }
            }
        }
        if (!route_changed) {
            std::fprintf(stderr, "paired P=%d bm=%d N=%d slices=%d left route %d unchanged\n", P, c.bm, N, want_live, pos);
            std::exit(1);
        }
    }
    equal("paired output and canaries", got, expected, gfx1151 ? &bounds : nullptr);
}

// Device scores, one wave per token, through the kernels' own helpers; the host does the rest.
__global__ void route_scores(tessera::rdna::TopkRoute r, float* scores) {
    const int64_t row = int64_t(blockIdx.x) * r.experts;
    const auto softmax = tessera::rdna::route_softmax(r, row);
    for (int e = threadIdx.x; e < r.experts; e += 32) scores[row + e] = tessera::rdna::route_score(r, softmax, row, e);
}

static bool same_float(float a, float b) {
    return (a != a && b != b) || __builtin_bit_cast(uint32_t, a) == __builtin_bit_cast(uint32_t, b);
}

// Host oracle for topk_route_pack: a number beats NaN, a larger selection score wins, then the
// lower expert (+0 == -0). Scores sum in rank order, then renormalize and scale; one stable sort.
static void topk_route_case(int dtype, int score, int tokens, int experts, int top_k, bool bias, bool renormalize,
                            float scale, int inverse, int pattern, uint32_t seed) {
    namespace rt = tessera::rdna;
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.f, 2.f);
    std::vector<float> logits(size_t(tokens) * experts);
    for (size_t i = 0; i < logits.size(); ++i) {
        float x = normal(rng);
        if (pattern == 1) x = std::round(x) * 0.25f;                       // many exact ties
        if (pattern == 2) x = (i % 3 == 0) ? -0.f : (i % 3 == 1) ? 0.f : x;  // signed zeros
        if (pattern == 3) {
            const float special[] = {NAN, -INFINITY, INFINITY, -NAN};
            if (i % 5 == 1) x = special[i / 5 % 4];
            if (i / experts == 0) x = NAN;  // an all-NaN token
        }
        logits[i] = x;
    }
    std::vector<uint16_t> narrow(logits.size());
    for (size_t i = 0; i < logits.size(); ++i)
        narrow[i] = dtype == rt::route_bf16 ? bf16(logits[i]) : __builtin_bit_cast(uint16_t, _Float16(logits[i]));
    std::vector<float> host_bias(experts);
    for (float& b : host_bias) b = normal(rng) * 0.125f;
    std::vector<int32_t> host_inverse(experts);
    std::iota(host_inverse.begin(), host_inverse.end(), 0);
    if (inverse >= 1) std::shuffle(host_inverse.begin(), host_inverse.end(), rng);
    if (inverse == 2) host_inverse[experts / 2] = experts;  // out of range
    if (inverse == 3) host_inverse[experts - 1] = -1;

    Buffer<float> d_logits32(dtype == rt::route_fp32 ? logits : std::vector<float>());
    Buffer<uint16_t> d_logits16(dtype == rt::route_fp32 ? std::vector<uint16_t>() : narrow);
    Buffer<float> d_bias(host_bias), d_scores(std::vector<float>(logits.size(), 0.f));
    Buffer<int32_t> d_inverse(host_inverse);
    rt::TopkRoute r{};
    r.logits = dtype == rt::route_fp32 ? static_cast<const void*>(d_logits32.ptr) : d_logits16.ptr;
    r.bias = bias ? d_bias.ptr : nullptr;
    r.tokens = tokens; r.experts = experts; r.top_k = top_k; r.logit = dtype; r.score = score;
    r.renormalize = renormalize; r.scale = scale;
    if (tokens) {
        hipLaunchKernelGGL(route_scores, dim3(tokens), dim3(32), 0, nullptr, r, d_scores.ptr);
        check(hipGetLastError());
    }
    const std::vector<float> scores = d_scores.read();

    const int routes = tokens * top_k, bins = experts + 1;
    std::vector<int> keys(routes);
    std::vector<float> weights(routes);
    std::vector<int> order(experts);
    for (int t = 0; t < tokens; ++t) {
        const float* row = &scores[size_t(t) * experts];
        auto select = [&](int e) { return bias ? row[e] + host_bias[e] : row[e]; };
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            const float sa = select(a), sb = select(b);
            if ((sa != sa) != (sb != sb)) return sb != sb;
            return sa == sa && sa > sb;
        });
        float sum = 0.f;
        for (int k = 0; k < top_k; ++k) sum += row[order[k]];
        for (int k = 0; k < top_k; ++k) {
            float w = row[order[k]];
            if (renormalize) w /= sum;
            if (scale != 1.f) w *= scale;
            const int id = order[k], stored = inverse ? host_inverse[id] : id;
            keys[t * top_k + k] = stored >= 0 && stored < experts ? stored : experts;
            weights[t * top_k + k] = w;
        }
    }
    std::vector<int32_t> count(bins, 0), offsets(bins), sorted(routes), prefixes(rt::route_widths * bins);
    std::vector<float> rw(routes);
    for (int key : keys) ++count[key];
    for (int b = 0, at = 0; b < bins; at += count[b++]) offsets[b] = at;
    for (int row = 0; row < rt::route_widths; ++row)
        for (int b = 0, at = 0; b < bins; at += (count[b++] + (8 << row) - 1) >> (row + 3)) prefixes[row * bins + b] = at;
    std::vector<int32_t> cursor = offsets;
    for (int i = 0; i < routes; ++i) {
        sorted[cursor[keys[i]]] = i;
        rw[cursor[keys[i]]++] = weights[i];
    }
    const bool valid = count[experts] == 0;
    const int peak = valid ? *std::max_element(count.begin(), count.end() - 1) : -1;

    const int fused_waves = rt::topk_route_waves(tokens, routes, bins);
    for (bool fused : {true, false}) {
        if (fused && !fused_waves) continue;
        Buffer<int32_t> d_offsets(std::vector<int32_t>(bins, -7)), d_sorted(std::vector<int32_t>(routes, -7)),
                        d_prefixes(std::vector<int32_t>(prefixes.size(), -7)), d_peak({-7}),
                        d_ids(std::vector<int32_t>(routes, -7));
        Buffer<float> d_rw(std::vector<float>(routes, -7.f)), d_tmp(std::vector<float>(routes, -7.f));
        Buffer<uint8_t> d_valid({7});
        rt::RoutePack p{};
        p.inverse = inverse ? d_inverse.ptr : nullptr;
        p.offsets = d_offsets.ptr; p.sorted = d_sorted.ptr; p.rw = d_rw.ptr; p.prefixes = d_prefixes.ptr;
        p.valid = reinterpret_cast<bool*>(d_valid.ptr); p.peak = d_peak.ptr;
        p.routes = routes; p.bins = bins; p.key_bits = 32 - __builtin_clz(unsigned(experts));
        check(fused ? rt::topk_route_pack_fused(r, p, nullptr)
                    : rt::topk_route_pack_split(r, p, d_ids.ptr, d_tmp.ptr, nullptr));
        check(hipDeviceSynchronize());
        char name[160];
        std::snprintf(name, sizeof(name), "topk_route %s dtype=%d score=%d T=%d E=%d k=%d bias=%d renorm=%d scale=%g "
                      "inverse=%d pattern=%d", fused ? "fused" : "split", dtype, score, tokens, experts, top_k, bias,
                      renormalize, scale, inverse, pattern);
        equal(name, d_offsets.read(), offsets);
        equal(name, d_sorted.read(), sorted);
        equal(name, d_prefixes.read(), prefixes);
        equal(name, d_valid.read(), {uint8_t(valid)});
        equal(name, d_peak.read(), {peak});
        const std::vector<float> got = d_rw.read();
        for (int i = 0; i < routes; ++i)
            if (!same_float(got[i], rw[i])) {
                std::fprintf(stderr, "%s rw_sorted[%d] got %#x expected %#x\n", name, i,
                             __builtin_bit_cast(uint32_t, got[i]), __builtin_bit_cast(uint32_t, rw[i]));
                std::exit(1);
            }
        exact_comparisons += size_t(routes);
    }
}

static void topk_routes() {
    namespace rt = tessera::rdna;
    uint32_t seed = 2492;
    for (int score : {rt::route_score_sigmoid, rt::route_score_softmax})
        for (int tokens : {0, 1, 4, 8, 32, 64})
            for (bool bias : {false, true})
                for (bool renormalize : {false, true})
                    for (float scale : {1.f, 2.5f})
                        topk_route_case(rt::route_bf16, score, tokens, 32, 4, bias, renormalize, scale, 0, 0, seed++);
    for (int dtype : {rt::route_fp32, rt::route_bf16, rt::route_fp16})
        for (int score : {rt::route_score_sigmoid, rt::route_score_softmax})
            for (int experts : {1, 5, 32, 33, 64, 128, 300})
                for (int top_k : {1, 2, 8, 16})
                    for (int pattern : {0, 1, 2, 3}) {
                        const int k = top_k < experts ? top_k : experts;
                        topk_route_case(dtype, score, 9, experts, k, pattern & 1, true, 1.f, (pattern + experts) % 4,
                                        pattern, seed++);
                    }
    topk_route_case(rt::route_bf16, rt::route_score_sigmoid, 1, 5, 5, true, true, 2.5f, 1, 1, seed++);  // top_k == E
    for (int inverse : {0, 1, 2, 3}) topk_route_case(rt::route_fp32, rt::route_score_softmax, 33, 64, 6, true, true,
                                                     2.5f, inverse, 0, seed++);
    // The largest fused table, the first split one, and multi-block split grids.
    topk_route_case(rt::route_bf16, rt::route_score_sigmoid, 2725, 32, 4, true, true, 2.5f, 1, 1, seed++);
    topk_route_case(rt::route_bf16, rt::route_score_sigmoid, 2726, 32, 4, true, true, 2.5f, 1, 1, seed++);
    topk_route_case(rt::route_fp16, rt::route_score_softmax, 4096, 256, 8, true, true, 2.5f, 2, 0, seed++);
    topk_route_case(rt::route_fp32, rt::route_score_sigmoid, 3, 16383, 16, true, true, 1.f, 1, 1, seed++);
}

__global__ void expand_bytes(const uint32_t* bytes, uint64_t* result) {
#if defined(TESSERA_RDNA_GFX11)
    result[threadIdx.x] = expand4(bytes[threadIdx.x]);
#endif
}

static void fp8_products() {
    if (gfx1151) {
        std::vector<uint32_t> bytes(256);
        std::vector<uint64_t> halves(256);
        for (int i = 0; i < 256; ++i) for (int j = 0; j < 4; ++j) {
            uint8_t b = (2 * j + 1) * i + 83 * j;
            uint16_t h = (b & 127) == 127 ? 0x7e00 | ((b & 128) << 8) : __builtin_bit_cast(uint16_t, _Float16(fp8(b)));
            bytes[i] |= uint32_t(b) << (8 * j);
            halves[i] |= uint64_t(h) << (16 * j);
        }
        Buffer<uint32_t> src(bytes);
        Buffer<uint64_t> dst(std::vector<uint64_t>(256, 0));
        hipLaunchKernelGGL(expand_bytes, dim3(1), dim3(256), 0, nullptr, src.ptr, dst.ptr);
        check(hipGetLastError());
        equal("packed FP8 to FP16 bits", dst.read(), halves);
    }
    // One K term isolates every pair of OCP bytes, including both NaNs and signed zeros.
    std::vector<uint8_t> table(1024), x(256 * 16, 0);
    std::vector<int32_t> words(4 * 8 * 32);
    std::vector<uint16_t> want(256 * 256);
    for (int state = 0; state < 1024; ++state) table[state] = uint8_t(state);
    for (int i = 0; i < int(words.size()); ++i) {
        unsigned n = 64 * (i / 256) + 16 * (i % 256 / 64) + i % 16;
        words[i] = 0x01010101u * n;
    }
    for (int m = 0; m < 256; ++m) {
        x[m * 16] = m;
        for (int n = 0; n < 256; ++n) want[m * 256 + n] = bf16(0.f + fp8(m) * fp8(n));
    }
    Buffer<int32_t> w(words), perm({0}), rates({0, 8});
    Buffer<int16_t> seed(std::vector<int16_t>(4 * 64, 0));
    Buffer<int64_t> pos({0, int64_t(words.size())});
    Buffer<uint8_t> acts(x), tab(table);
    Buffer<float> scale(std::vector<float>(256, 1.f));
    Buffer<uint16_t> out(std::vector<uint16_t>(want.size(), 0xdead));
    Params p{};
    p.seed_tiles = 4; p.seed_waves = 4;
    p.words = w.ptr; p.kperm = perm.ptr; p.rate_offsets = rates.ptr; p.seeds = seed.ptr; p.expert_offsets = pos.ptr;
    p.x = acts.ptr; p.tables = tab.ptr; p.a_scale = p.w_scale = scale.ptr; p.out = out.ptr;
    p.experts = p.table_experts = p.top_k = p.groups = 1; p.rows = p.routes = 256; p.window = 10;
    int workgroups;
    int bytes_per_block = lds_bytes(10, 1, gfx1151, false);
    check(resident_workgroups(kernel<10, 1, 1, 4, false>, processors, cu_lds, bytes_per_block, workgroups));
    check(launch(p, 1, 1, false, nullptr,
                 launch_shape(256, 256, 1, 1, 1, 0, false, workgroups, processors, bytes_per_block, gfx1151, false),
                 bytes_per_block));
    equal("isolated OCP E4M3FN A x W", out.read(), want);
}

#include "rdna_sum_routes_cases.hpp"

static void sums() { sum_cases::all(); }

static void refuse_grid_overflow() {
    // Tiny valid DUMP buffers so an unguarded ROCm 7.1 wrapped launch (33,554,433 * 128 == 128 mod 2^32)
    // executes one block and fails the refusal check cleanly instead of faulting the device.
    Buffer<int32_t> w(std::vector<int32_t>(32, 0)), perm({0}), rates({0, 1});
    Buffer<int16_t> seed(std::vector<int16_t>(64, 0));
    Buffer<int64_t> pos({0, 32});
    Buffer<uint8_t> tab(std::vector<uint8_t>(1024, 0)), out(std::vector<uint8_t>(64 * 16, 0xad));
    Params p{};
    p.seed_tiles = 1; p.seed_waves = 4;
    p.words = w.ptr; p.kperm = perm.ptr; p.rate_offsets = rates.ptr; p.seeds = seed.ptr; p.expert_offsets = pos.ptr;
    p.tables = tab.ptr; p.dump = out.ptr;
    p.experts = p.table_experts = p.top_k = p.groups = 1; p.rows = 64; p.window = 10;
    int bytes = lds_bytes(10, 1, gfx1151, true);
    constexpr unsigned max_blocks = UINT32_MAX / 128u;
    auto expect_invalid = [&](const char* label, LaunchShape bad) {
        auto status = launch(p, 1, 1, true, nullptr, bad, bytes);
        if (status != hipErrorInvalidConfiguration) {
            if (status == hipSuccess) (void)hipDeviceSynchronize();
            std::fprintf(stderr, "FAIL %s: got %s expected hipErrorInvalidConfiguration\n",
                         label, hipGetErrorName(status));
            std::exit(1);
        }
    };
    expect_invalid("w4a8_blocks_wrap_1", {1, 1, 1, 128, 32, 1, 1, max_blocks + 2});
    expect_invalid("w4a8_blocks_wrap_0", {1, 1, 1, 128, 32, 1, 1, max_blocks + 1});
    expect_invalid("w4a8_items_over_limit", launch_shape(64, 0, int(max_blocks + 1), 1, 1, 0, true, 128, 32, bytes, gfx1151, false));
    expect_invalid("w4a8_items_gt_blocks", {1, 1, 1, 128, 32, 2, 2, 1});
    expect_invalid("w4a8_dump_parts_gt_1", {1, 1, 2, 128, 32, 1, 1, 1});
    for (int waves : {0, 2, 3, 5}) {
        Params bad = p;
        bad.seed_waves = waves;
        if (launch(bad, 1, 1, true, nullptr, {}, bytes) != hipErrorInvalidValue) std::exit(1);
    }
    // Non-dump fail-closed checks on invalid parts and missing carry scratch (#1864).
    p.groups = 32;
    auto expect_status = [&](const char* label, LaunchShape bad, hipError_t want) {
        auto status = launch(p, 1, 1, false, nullptr, bad, lds_bytes(10, 1, gfx1151, false));
        if (status != want) {
            if (status == hipSuccess) (void)hipDeviceSynchronize();
            std::fprintf(stderr, "FAIL %s: got %s expected %s\n",
                         label, hipGetErrorName(status), hipGetErrorName(want));
            std::exit(1);
        }
    };
    expect_status("w4a8_parts_zero", {1, 1, 0, 128, 32, 1, 1, 1}, hipErrorInvalidConfiguration);
    expect_status("w4a8_parts_non_pow2", {1, 1, 3, 128, 32, 1, 1, 1}, hipErrorInvalidConfiguration);
    expect_status("w4a8_parts_over_32", {1, 1, 64, 128, 32, 1, 1, 1}, hipErrorInvalidConfiguration);
    expect_status("w4a8_splits_gt_parts", {1, 4, 2, 128, 32, 1, 1, 1}, hipErrorInvalidConfiguration);
    expect_status("w4a8_parts_gt_groups_div8", {1, 1, 8, 128, 32, 1, 1, 1}, hipErrorInvalidConfiguration);
    expect_status("w4a8_non_canonical_parts", {1, 2, 2, 128, 32, 1, 1, 1}, hipErrorInvalidConfiguration);
    expect_status("w4a8_missing_carry", {1, 1, 4, 128, 32, 1, 1, 1}, hipErrorInvalidValue);
}

// Verify #1864: non-exact OCP E4M3FN cancellation gives bitwise-identical BF16 output across
// all forced Split-K slice counts (parts -> 1) and matches an independent balanced binary tree.
static void exercise_deterministic_split_order() {
    constexpr int L = 12, N = 4096, G = 256, K = 16 * G, T = N / 64, P = 1, NT = 1;
    const int parts = canonical_parts(N, G);
    if (parts != 4) {
        std::fprintf(stderr, "expected canonical_parts(4096, 256) == 4, got %d\n", parts);
        std::exit(1);
    }
    // Rate-4 wire where low nibble == 1 decodes 448.0 (0x7e) and all other nibbles decode 1.0 (0x38).
    std::vector<uint8_t> table(1 << L, 0x38);
    for (int st = 0; st < (1 << L); ++st) table[st] = (st & 0xf) == 1 ? 0x7e : 0x38;
    std::vector<int> perm(G), sums(G + 1);
    std::iota(perm.begin(), perm.end(), 0);
    for (int g = 0; g <= G; ++g) sums[g] = 4 * g;
    const int stride = sums.back() * 32;
    std::vector<int32_t> words(T * stride, 0);
    std::vector<int16_t> seeds(T * G * 4 * 16, 0);
    for (int g : {0, 128, 192}) {
        for (int t = 0; t < T; ++t) {
            int64_t base = t * stride + 32 * sums[g];
            for (int b = 0; b < 4; ++b) {
                int i = (8 * b + 0) * 4 + 0;
                for (int u = 0; u < 16; ++u) words[base + 32 * (i / 32) + u] |= 1u << (i % 32);
            }
        }
    }

    // Two OCP E4M3FN cancellation rows (200704.0 has FP32 ULP 2^-6, so 2^-7 = 0.0078125 ties to even -> 200704.0):
    //   Row A: P0=+200704 (g=0), P1=+0.5 (64 x 2^-7 in g=64..127), P2=0, P3=-200704 (g=192).
    //     4-part binary tree -> (200704 + 0.5) + (-200704) = 0.5; 2-part or 1-part chain -> 0.0.
    //   Row B: P0=+2^-7 (g=1), P1=0, P2=+200704 (g=128), P3=-200704 (g=192).
    //     Balanced binary tree -> (2^-7 + 0) + (200704 - 200704) = 2^-7; left-fold or 1-part chain -> 0.0.
    constexpr uint8_t E4M3_POS_448 = 0x7e, E4M3_NEG_448 = 0xfe, E4M3_SMALL = 0x04;
    std::vector<uint8_t> row_a(K, 0), row_b(K, 0);
    row_a[0 * 16] = E4M3_POS_448;
    for (int g = 64; g < 128; ++g) row_a[g * 16] = E4M3_SMALL;
    row_a[192 * 16] = E4M3_NEG_448;
    row_b[1 * 16] = E4M3_SMALL;
    row_b[128 * 16] = E4M3_POS_448;
    row_b[192 * 16] = E4M3_NEG_448;

    // Independent host FP32 balanced-binary-tree oracle for both rows.
    auto tree_ref = [&](const std::vector<uint8_t>& row) {
        float psum[4]{};
        for (int part = 0; part < 4; ++part) {
            float acc = 0.f;
            for (int g = (G * part) / 4; g < (G * (part + 1)) / 4; ++g) {
                float wv = (g == 0 || g == 128 || g == 192) ? 448.f : 1.f;
                acc += fp8(row[g * 16]) * wv;
            }
            psum[part] = acc;
        }
        return bf16((psum[0] + psum[1]) + (psum[2] + psum[3]));
    };
    const uint16_t want_a = tree_ref(row_a), want_b = tree_ref(row_b);
    if (want_a != bf16(0.5f) || want_b != bf16(0.0078125f)) {
        std::fprintf(stderr, "unexpected oracle values want_a=%#x want_b=%#x\n", want_a, want_b);
        std::exit(1);
    }

    Buffer<int32_t> w(words), kp(perm), rs(sums);
    Buffer<int64_t> eo({0, int64_t(words.size())});
    Buffer<int16_t> sd(seeds);
    Buffer<uint8_t> tab(table);
    Buffer<float> ws(std::vector<float>(N, 1.f));
    int bytes_per_block = lds_bytes(L, NT, gfx1151, false);
    std::vector<uint16_t> ref_a_out, ref_b_out;

    for (int M : {2, 16, 64, 128}) {
        std::vector<uint8_t> x(size_t(M) * K);
        for (int r = 0; r < M; ++r)
            std::memcpy(x.data() + size_t(r) * K, (r & 1) ? row_b.data() : row_a.data(), K);
        Buffer<uint8_t> ax(x);
        Buffer<float> axs(std::vector<float>(M, 1.f));
        int workgroups;
        auto entry = kernel_for(L, P, NT, m_tiles_for(M, P, 0, false, false), false);
        check(resident_workgroups(entry, processors, cu_lds, bytes_per_block, workgroups));
        auto shape = launch_shape(N, M, 1, P, G, 0, false, workgroups, processors, bytes_per_block, gfx1151, false);
        if (shape.parts != 4) { std::fprintf(stderr, "M=%d parts=%d != 4\n", M, shape.parts); std::exit(1); }
        // Exercise EVERY power-of-two slice count dividing parts: 4, 2, 1.
        for (int forced_splits : {4, 2, 1}) {
            auto s = shape;
            s.splits = forced_splits;
            int cplanes = carry_planes_for(s.parts, s.splits, false);
            Buffer<float> partials(std::vector<float>(s.splits > 1 ? size_t(s.splits) * P * M * N : 0, NAN));
            Buffer<float> carry(std::vector<float>(cplanes ? size_t(cplanes) * s.blocks * P * s.mt * 8 * launch_threads : 0, NAN));
            Buffer<uint16_t> out(std::vector<uint16_t>(size_t(M) * N, 0xdead));
            Params a{};
            a.seed_tiles = T; a.seed_waves = 4;
            a.words = w.ptr; a.expert_offsets = eo.ptr; a.kperm = kp.ptr; a.rate_offsets = rs.ptr;
            a.seeds = sd.ptr; a.tables = tab.ptr; a.w_scale = ws.ptr; a.a_scale = axs.ptr; a.x = ax.ptr;
            a.out = out.ptr; a.partials = s.splits > 1 ? partials.ptr : nullptr; a.carry = cplanes ? carry.ptr : nullptr;
            a.experts = a.table_experts = a.top_k = 1; a.rows = N; a.groups = G; a.window = L; a.routes = M;
            check(launch(a, P, NT, false, nullptr, s, bytes_per_block));
            auto got = out.read();
            std::vector<uint16_t> row0(got.begin(), got.begin() + N);
            std::vector<uint16_t> row1(got.begin() + N, got.begin() + 2 * N);
            if (ref_a_out.empty()) { ref_a_out = row0; ref_b_out = row1; }
            else {
                equal("deterministic split order row A", row0, ref_a_out);
                equal("deterministic split order row B", row1, ref_b_out);
            }
            if (!gfx1151) {
                equal("binary tree oracle row A", row0, std::vector<uint16_t>(N, want_a));
                equal("binary tree oracle row B", row1, std::vector<uint16_t>(N, want_b));
            }
        }
    }

    // Exercise the maximum canonical partition count (parts = 32: N = 64, G = 256) across all
    // six power-of-two slice counts (32, 16, 8, 4, 2, 1) for both single-term and paired
    // two-term launches and both P = 1 and P = 2, covering every branch of tree_reduce_slices,
    // tree_reduce_pair_slices, and the 5-level producer carry tree (#1864).
    constexpr int N32 = 64, G32 = 256, K32 = 16 * G32, T32 = N32 / 64;
    if (canonical_parts(N32, G32) != 32) {
        std::fprintf(stderr, "expected canonical_parts(64, 256) == 32, got %d\n", canonical_parts(N32, G32));
        std::exit(1);
    }
    // Every weight decodes to +448.0 (0x7e): part 0 = 128 * 448 * 448 = +25,690,112.0 (exact FP32,
    // ULP = 2.0), part 31 = -25,690,112.0, and each E4M3FN 0x01 (2^-9) element contributes +0.875
    // (< 1.0 half-ULP, dropped under left-fold but combined in the right-16 balanced subtree).
    constexpr uint8_t E4M3_TINY = 0x01;
    std::vector<uint8_t> table32(1 << L, E4M3_POS_448);
    std::vector<uint8_t> x32_hi(K32, 0), x32_lo(K32, 0);
    std::fill(x32_hi.begin(), x32_hi.begin() + 8 * 16, E4M3_POS_448);
    std::fill(x32_hi.begin() + 248 * 16, x32_hi.end(), E4M3_NEG_448);
    x32_hi[128 * 16] = E4M3_TINY;  // part 16: +0.875
    x32_hi[136 * 16] = E4M3_TINY;  // part 17: +0.875 -> 1.75 in right-16 -> +2.0 root
    std::fill(x32_lo.begin(), x32_lo.begin() + 8 * 16, E4M3_POS_448);
    std::fill(x32_lo.begin() + 248 * 16, x32_lo.end(), E4M3_NEG_448);
    for (int g : {128, 136, 144, 152}) x32_lo[g * 16] = E4M3_TINY;  // parts 16..19 -> +3.5 -> +4.0 root
    // Independent host 32-part balanced-binary-tree oracle.
    auto tree32_ref = [&](const std::vector<uint8_t>& row) {
        float lvl[32]{};
        for (int part = 0; part < 32; ++part) {
            float acc = 0.f;
            for (int col = part * 8 * 16; col < (part + 1) * 8 * 16; ++col)
                acc += fp8(row[col]) * 448.f;
            lvl[part] = acc;
        }
        for (int n = 32; n > 1; n >>= 1)
            for (int i = 0; i < n / 2; ++i) lvl[i] = lvl[2 * i] + lvl[2 * i + 1];
        return lvl[0];
    };
    const float ref32_hi = tree32_ref(x32_hi), ref32_lo = tree32_ref(x32_lo);
    if (ref32_hi != 2.f || ref32_lo != 4.f) {
        std::fprintf(stderr, "unexpected 32-part tree oracle hi=%g lo=%g\n", ref32_hi, ref32_lo);
        std::exit(1);
    }
    const uint16_t want32_single = bf16(ref32_hi);
    const uint16_t want32_paired = bf16(ref32_hi + ref32_lo);
    Buffer<uint8_t> tab32(table32), ax32_hi(x32_hi), ax32_lo(x32_lo);
    Buffer<float> axs32(std::vector<float>(1, 1.f));
    for (int proj : {1, 2}) {
        std::vector<int32_t> words32(size_t(T32) * proj * stride, 0);
        std::vector<int16_t> seeds32(size_t(T32) * proj * G32 * 4 * 16, 0);
        Buffer<int32_t> w32(words32);
        Buffer<int64_t> eo32({0, int64_t(words32.size())});
        Buffer<int16_t> sd32(seeds32);
        Buffer<float> ws32(std::vector<float>(size_t(proj) * N32, 1.f));
        for (bool paired : {false, true}) {
            int workgroups;
            auto entry = kernel_for(L, proj, 1, 1, false, paired);
            check(resident_workgroups(entry, processors, cu_lds, bytes_per_block, workgroups));
            auto shape = launch_shape(N32, 1, 1, proj, G32, 0, false, workgroups, processors,
                                      bytes_per_block, gfx1151, paired);
            if (shape.parts != 32) {
                std::fprintf(stderr, "parts32 P=%d paired=%d got parts=%d\n", proj, int(paired), shape.parts);
                std::exit(1);
            }
            std::vector<uint16_t> ref_out;
            for (int forced_splits : {32, 16, 8, 4, 2, 1}) {
                auto s = shape;
                s.splits = forced_splits;
                int cplanes = carry_planes_for(s.parts, s.splits, false);
                Buffer<float> partials(std::vector<float>(
                    s.splits > 1 ? size_t(s.splits) * proj * N32 * (paired ? 2u : 1u) : 0u, NAN));
                Buffer<float> carry(std::vector<float>(
                    cplanes ? size_t(cplanes) * s.blocks * proj * s.mt * 8 * launch_threads : 0u, NAN));
                Buffer<uint16_t> out(std::vector<uint16_t>(N32, 0xdead));
                Params a{};
                a.seed_tiles = T32; a.seed_waves = 4;
                a.words = w32.ptr; a.expert_offsets = eo32.ptr; a.kperm = kp.ptr; a.rate_offsets = rs.ptr;
                a.seeds = sd32.ptr; a.tables = tab32.ptr; a.w_scale = ws32.ptr; a.a_scale = axs32.ptr;
                a.x = ax32_hi.ptr; a.out = out.ptr; a.limit = INFINITY;
                if (paired) { a.x_lo = ax32_lo.ptr; a.a_scale_lo = axs32.ptr; }
                a.partials = s.splits > 1 ? partials.ptr : nullptr;
                a.carry = cplanes ? carry.ptr : nullptr;
                a.experts = a.table_experts = a.top_k = 1;
                a.rows = N32; a.groups = G32; a.window = L; a.routes = 1;
                check(launch(a, proj, 1, false, nullptr, s, bytes_per_block));
                auto got = out.read();
                if (ref_out.empty()) ref_out = got;
                else equal("deterministic 32-part split order", got, ref_out);
                if (proj == 1) {
                    equal("32-part binary tree oracle", got,
                          std::vector<uint16_t>(N32, paired ? want32_paired : want32_single));
                } else {
                    float v = paired ? (ref32_hi + ref32_lo) : ref32_hi;
                    float want_gu = (v / (1.f + std::exp(-v))) * v;
                    for (uint16_t bits : got) {
                        float got_f = f32(bits);
                        if (std::fabs(got_f - want_gu) > 0.25f) {
                            std::fprintf(stderr, "FAIL 32-part P=2 paired=%d splits=%d: got=%g want=%g\n",
                                         int(paired), forced_splits, got_f, want_gu);
                            std::exit(1);
                        }
                    }
                }
            }
        }
    }
}

// The table decodes to one. Sorted slots alternate between original MX blocks across two rate runs.
static void exercise_mx(int shift, int E, int P, bool paired) {
    constexpr int L = 12, N = 68, G = 32, K = 16 * G;
    const int blocks = K >> shift;
    std::vector<int> perm, rates;
    std::vector<int64_t> offsets{0};
    for (int e = 0; e < E; ++e) {
        rates.push_back(0);
        for (int i = 0; i < G; ++i) {
            perm.push_back(2 * (i % (G / 2)) + (i < G / 2));
            rates.push_back(rates.back() + (i < G / 2 ? 3 : 4));
        }
        offsets.push_back(offsets.back() + 2 * P * rates.back() * 32);
    }
    std::vector<uint8_t> scale(E * P * N * blocks);
    for (size_t i = 0; i < scale.size(); ++i) scale[i] = 125 + (i + i / blocks) % 5;
    Buffer<uint8_t> mx(scale), tables(std::vector<uint8_t>(1 << L, 0x38));
    Buffer<int16_t> seeds(std::vector<int16_t>(E * P * G * 16));
    Buffer<int32_t> words(std::vector<int32_t>(offsets.back())), kp(perm), rs(rates);
    Buffer<int64_t> eo(offsets);
    Params a{};
    a.seed_tiles = a.seed_waves = a.table_experts = a.top_k = 1;
    a.rows = N; a.groups = G; a.experts = E; a.window = L; a.limit = INFINITY;
    a.words = words.ptr; a.seeds = seeds.ptr; a.tables = tables.ptr;
    a.kperm = kp.ptr; a.rate_offsets = rs.ptr; a.expert_offsets = eo.ptr;
    a.mx_scale = mx.ptr; a.mx_shift = shift;
    auto factor = [&](int row, int col) { return std::ldexp(1.f, int(scale[row * blocks + (col >> shift)]) - 127); };
    if (E == 1 && P == 1 && !paired) {
        std::vector<int> ids{0, 17, N - 1, -1, N};
        Buffer<int> id(ids);
        std::vector<uint16_t> want(ids.size() * K);
        Buffer<uint16_t> out(want);
        GatherArgs g{id.ptr, out.ptr, int64_t(ids.size()), offsets.back(), G, N, false};
        check(gather_launch(gather_kernel_for<true>(L), a, g, nullptr));
        for (int t = 0; t < 3; ++t)
            for (int k = 0; k < K; ++k) want[t * K + k] = bf16(factor(ids[t], k));
        equal("MX gather", out.read(), want);
    }
    const int lds = lds_bytes(L, 1, gfx1151, false);
    std::vector<uint16_t> first;
    for (int M : {1, 16, 32, 64}) {
        const int bm = E == 1 ? 0 : (paired ? 8 : 16) * (M == 1 ? 1 : M == 64 && P == 1 ? 4 : 2);
        const int mt = m_tiles_for(M, P, bm, false, paired);
        int capacity;
        check(resident_workgroups(kernel_for(L, P, 1, mt, false, paired, true), processors, cu_lds, lds, capacity));
        auto shape = launch_shape(N, M, E, P, G, bm, false, capacity, processors, lds, gfx1151, paired);
        std::vector<uint8_t> x(M * K);
        std::vector<int> sorted(M), starts{0, M / 2, M}, prefix{0};
        if (bm) for (int e = 0; e < E; ++e)
            prefix.push_back(prefix.back() + (starts[e + 1] - starts[e] + bm - 1) / bm);
        for (int m = 0; m < M; ++m) {
            sorted[m] = M - 1 - m;
            for (int k = 0; k < K; ++k) x[m * K + k] = 0x38 + ((k / 16 + m) % 7);
        }
        Buffer<int> off(starts), order(sorted), pre(prefix);
        Buffer<float> hi(std::vector<float>(M, .5f)), lo(std::vector<float>(M, .25f)), rw(std::vector<float>(M, .125f));
        Buffer<uint8_t> ax(x);
        a.routes = M; a.x = ax.ptr; a.a_scale = hi.ptr;
        if (paired) { a.x_lo = ax.ptr; a.a_scale_lo = lo.ptr; }
        if (bm) {
            a.offsets = off.ptr; a.sorted = order.ptr; a.prefix = pre.ptr;
            if (P == 1) a.route_weight = rw.ptr;
        }
        std::vector<uint16_t> want(M * N);
        for (int pos = 0; pos < M; ++pos) {
            int e = bm && pos >= starts[1], m = bm ? sorted[pos] : pos;
            for (int n = 0; n < N; ++n) {
                float v[2]{};
                for (int p = 0; p < P; ++p) {
                    for (int k = 0; k < K; ++k) v[p] += fp8(x[m * K + k]) * factor((e * P + p) * N + n, k);
                    v[p] *= paired ? .75f : .5f;
                }
                // Gate >= 64, so 1 + exp(-gate) rounds to exactly one.
                want[(P == 2 ? pos : m) * N + n] = bf16(P == 2 ? f32(bf16(v[0])) * f32(bf16(v[1]))
                                                               : v[0] * (bm ? .125f : 1.f));
            }
        }
        for (int splits = shape.parts; splits; splits /= 2) {
            shape.splits = splits;
            int planes = carry_planes_for(shape.parts, splits, bm != 0);
            Buffer<float> partial(std::vector<float>(size_t(splits) * P * M * N * (paired ? 2 : 1), NAN));
            Buffer<float> carry(std::vector<float>(size_t(planes) * shape.blocks * P * mt * 8 * launch_threads, NAN));
            Buffer<uint16_t> out(std::vector<uint16_t>(M * N, 0xdead));
            a.out = out.ptr; a.partials = partial.ptr; a.carry = carry.ptr;
            check(launch(a, P, 1, false, nullptr, shape, lds));
            auto got = out.read();
            equal("MX projection", got, want);
            auto start = got.begin() + (bm && P == 2 ? M - 1 : 0) * N;
            std::vector<uint16_t> row(start, start + N);
            if (first.empty()) first = row;
            else equal("MX batch and Split-K parity", row, first);
        }
    }
    std::printf("MX K=%d E=%d P=%d paired=%d exact batch and split parity\\n", 1 << shift, E, P, paired);
}

int main() {
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    gfx1151 = std::strcmp(prop.gcnArchName, "gfx1151") == 0 || std::strncmp(prop.gcnArchName, "gfx1151:", 8) == 0;
    processors = prop.multiProcessorCount;
    cu_lds = prop.sharedMemPerBlock;
    std::printf("device=%s wave=%d processors=%d\n", prop.gcnArchName, prop.warpSize, processors);
    if (prop.warpSize != 32) return 1;
    probe_atoms();
    for (int shift : {7, 8}) for (int e : {1, 2}) for (int p : {1, 2}) for (bool paired : {false, true})
        exercise_mx(shift, e, p, paired);
    auto check_variant = [&](int l, int p, int nt, int mt, bool dump, Kernel expected) {
        auto entry = kernel_for(l, p, nt, mt, dump);
        int blocks, capacity;
        check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, expected, 128, 0));
        int bytes = lds_bytes(l, nt, gfx1151, dump);
        check(resident_workgroups(entry, processors, cu_lds, bytes, capacity));
        hipFuncAttributes attr{};
        check(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(entry)));
        std::printf("L%d P%d NT%d MT%d dump=%d static=%zu dynamic=%d alu_blocks=%d resident_blocks=%d\n",
                    l, p, nt, mt, dump, attr.sharedSizeBytes, bytes, blocks, capacity);
        if (entry != expected || attr.sharedSizeBytes || capacity != blocks_per_wgp(blocks, cu_lds, bytes) * processors)
            std::exit(1);
        if (gfx1151 && !dump) {
            int base = 2 * nt * (1 << l);
            bool has_lut = bytes == base + 512;
            bool keeps_occupancy = blocks_per_wgp(blocks, cu_lds, base + 512) == blocks_per_wgp(blocks, cu_lds, base);
            if (has_lut != keeps_occupancy) {
                std::fprintf(stderr, "L%d NT%d MT%d LUT gate disagrees with live occupancy (alu=%d has_lut=%d keeps=%d)\n",
                             l, nt, mt, blocks, int(has_lut), int(keeps_occupancy));
                std::exit(1);
            }
        }
    };
    check_variant(10, 1, 1, 1, true, kernel<10, 1, 1, 1, true>);
    check_variant(12, 1, 1, 4, false, kernel<12, 1, 1, 4, false>);
    check_variant(13, 1, 1, 1, false, kernel<13, 1, 1, 1, false>);
    check_variant(14, 1, 1, 1, false, kernel<14, 1, 1, 1, false>);
    check_variant(14, 2, 2, 2, false, kernel<14, 2, 2, 2, false>);
    for (int L : {10, 11, 12, 13, 14}) for (int P : {1, 2})
        for (int tables = 1; tables <= P; ++tables) exercise(L, 4, P, tables, 0, 0, true);
    for (int L : {10, 11, 12, 13, 14}) for (int N : {64, 130, 135}) {
        exercise(L, 1, 1, 1, 0, 0, true, false, INFINITY, 8, N);
        exercise<true>(L, 1, 1, 1, 0, 0, true, false, INFINITY, 8, N);
        for (int E : {1, 4}) {
            exercise(L, E, 1, 1, 3, 0, false, false, INFINITY, 8, N);
            exercise<true>(L, E, 1, 1, 3, 0, false, false, INFINITY, 8, N);
        }
        for (auto c : {PairedCollapseCase{1, N, 128, 1, 1, processors, 8, 1, 0, 7},
                       PairedCollapseCase{2, N, 128, 1, 1, processors, 8, 3, 8, 12}}) {
            exercise_paired_collapse(c, L, true);
            exercise_paired_collapse<true>(c, L, true);
        }
    }
    exercise(14, 1, 1, 1, 0, 0, true, false, INFINITY, 8, 128000);
    for (int M : {0, 1, 5, 16, 17, 33}) {
        exercise(12, 1, 1, 1, M, 0);
        exercise(14, 4, 1, 1, M, 1);
        exercise(12, 4, 1, 1, M, 2);
        exercise(14, 4, 2, 2, M, 0);
        exercise(12, 4, 2, 1, M, 0, false, true);
    }
    exercise(12, 4, 1, 1, 1025, 1);
    exercise(14, 4, 2, 1, 1025, 0, false, false, INFINITY);
    for (int m : {1, 2, 4, 8, 16, 32, 64, 128})
        for (int p : {1, 2}) exercise(14, 1, p, 1, m, 0, false, true, INFINITY, 35);
    for (int p : {1, 2}) {
        exercise(14, 1, p, 1, 1, 0, false, true, INFINITY, 131, 132, true, 4);
        for (int m : {1, 4}) exercise(14, 4, p, 1, m, 0, false, true, INFINITY, 65);
        for (int n : {132, 135}) for (int mode : {0, 1, 2})
            exercise(14, 4, p, p, 66, mode, false, false, 1.75f, 37, n, false, mode == 1 ? 1 : 4);
    }
    exercise(12, 1, 1, 1, 16, 0, false, true, INFINITY, 65, 132, true, 4, true);
    for (int budget : {8, 9, 16, 32})
        exercise(14, 4, 2, 2, 4, 0, false, false, 1.75f, 32, 132, true, 4, false, budget);
    exercise(14, 4, 2, 2, 4, 0, false, false, 1.75f, 32, 132, true, 4, true, 64);
    exercise(14, 4, 2, 2, 20, 0, false, false, 1.75f, 32, 132, true, 4, true, 64);
    exercise(14, 4, 1, 1, 20, 1, false, false, INFINITY, 32, 132, true, 4, true, 64, true);
    // L3: partials % 16 != 0 (8-byte aligned) with N % 4 == 0 and out % 8 == 0 forces reduce_splits<P, 1>.
    for (int p : {1, 2}) exercise(14, 1, p, 1, 1, 0, false, true, INFINITY, 65, 132, true, 4, false, 0, false, 2);
    // Routed MT=2 collapses 2->1 and 4->2. Width and output alignment both select the scalar reducer.
    for (int p : {1, 2}) {
        exercise_paired_collapse({p, 132, 6, 2, 1, processors});
        exercise_paired_collapse({p, 132, 12, 4, 2, processors});
        exercise_paired_collapse({p, 135, 12, 4, 2, processors});
        exercise_paired_collapse({p, 132, 12, 4, 2, processors, 32, 2, 16, 12, 1});
        for (int rows : {7, 13}) {
            exercise_paired_collapse({p, 132, 128, 1, 1, processors, 7, 1, 0, rows});
            exercise_paired_collapse({p, 132, 128, 4, 4, processors, 32, 1, 0, rows});
        }
        exercise_paired_collapse({p, 132, 128, 1, 1, processors, 7, 3, 8, 12});
        exercise_paired_collapse({p, 132, 128, 4, 4, processors, 32, 3, 8, 12});
    }
    exercise_paired_collapse({1, 132, 128, 1, 1, processors, 7, 2, 0, 33});
    exercise_paired_collapse({1, 132, 128, 4, 4, processors, 32, 2, 0, 33});
    exercise_paired_collapse({1, 132, 128, 1, 1, processors, 7, 3, 32, 36});
    exercise_paired_collapse({1, 132, 128, 4, 4, processors, 32, 3, 32, 36});
    exercise_paired_collapse(paired_width_boundary(gfx1151));
    fp8_products();
    sums();
    refuse_grid_overflow();
    exercise_deterministic_split_order();
    topk_routes();
    std::printf("PASS exact_comparisons=%zu banded_comparisons=%zu peak_bf16_ulps=%d\n",
                exact_comparisons, banded_comparisons, peak_bf16_ulps);
}

#endif
