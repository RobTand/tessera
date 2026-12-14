#include "rdna_regdirect_a4.cuh"

#ifndef __HIPCC__
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>

template<int Gfx> constexpr bool owns_quant_groups() {
    using Layout = tessera::rdna::WmmaLayout<Gfx>;
    bool seen[16][16]{};
    for (int half : {0, 16}) for (int i = 0; i < 8; ++i) {
        int row = Layout::wmma_c_row(half, i);
        for (int col = 0; col < 16; ++col) {
            int lane = half + col;
            if (Layout::wmma_c_row(lane, i) != row || Layout::wmma_c_col(lane) != col || seen[row][col])
                return false;
            seen[row][col] = true;
        }
    }
    return true;
}

int main() {
    using namespace tessera::rdna::a4;
    int failures = 0;
    auto check_eq = [&](const char* label, int64_t got, int64_t want) {
        if (got != want) {
            std::fprintf(stderr, "FAIL %s: got %lld expected %lld\n",
                         label, static_cast<long long>(got), static_cast<long long>(want));
            ++failures;
        }
    };

    for (int l = 10; l <= 14; ++l) for (int nt : {1, 2}) for (int mt : {1, 2, 4})
        check_eq("W4A16 table LDS", dynamic_lds_bytes(l, nt, mt, false, true), nt << l);
    for (int n : {16, 80, 144}) assert(!quant_error(2, n, 1.75f));
    for (int n : {0, 2, 78}) assert(std::strstr(quant_error(2, n, 1.f), "rows"));
    assert(std::strstr(quant_error(1, 16, 1.f), "projection"));
    for (float g : {0.f, -1.f, INFINITY, NAN})
        assert(std::strstr(quant_error(2, 16, g), "output_global"));
    static_assert(owns_quant_groups<11>() && owns_quant_groups<12>());
    for (int r = 1; r <= 8; ++r) for (int pair = 0; pair < 32; ++pair) for (int q = 0; q < 4; ++q) {
        auto pos = run_position<14>(r, pair, q);
        check_eq("word line", pos.word, 16 * (((pair + 1) * r - 1) / 32) + 4 * q);
    }

    const auto max_x = unsigned(hip_max_x);
    for (unsigned d : {2u, 3u, 4u, 5u, 7u, 8u, 31u, 64u, 88u, 128u, 132u, 65521u, 65536u,
                       max_x, 4u * max_x, 1u << 31, (1u << 31) + 1u, 4294967291u, UINT32_MAX}) {
        const auto div = make_fast_div(d);
        for (unsigned x : {0u, 1u, d - 1, d, d + (d < UINT32_MAX), max_x, UINT32_MAX - 1u, UINT32_MAX})
            check_eq("fast_div_u32", fast_div_u32(x, div), x / d);
    }
    for (unsigned items = 1; items <= 17; ++items) for (unsigned rows : {1u, 2u, 3u, 22u, 64u}) {
        unsigned bx = 0, item = 0;
        auto div = make_fast_div(4 * rows);
        for (unsigned width : {4u, 2u, 1u}) while (items - item >= width) {
            for (unsigned tile = 0; tile < rows; ++tile) for (unsigned i = 0; i < width; ++i) {
                auto block = dense_strip_421(bx++, items, rows, div);
                check_eq("dense strip item", block.item, item + i);
                check_eq("dense strip tile", block.tile, tile);
            }
            item += width;
        }
        check_eq("dense strip coverage", bx, items * rows);
    }
    {
        constexpr unsigned items = 31, rows = unsigned(hip_max_x) / items;
        static_assert(items * rows == hip_max_x);
        auto div = make_fast_div(4 * rows);
        for (auto edge : {28 * rows - 1, 28 * rows, 30 * rows - 1, 30 * rows, items * rows - 1}) {
            auto block = dense_strip_421(edge, items, rows, div);
            unsigned width = edge < 28 * rows ? 4 : edge < 30 * rows ? 2 : 1;
            unsigned strip = edge < 28 * rows ? 24 : edge < 30 * rows ? 28 : 30;
            unsigned offset = edge - strip * rows;
            check_eq("dense max grid item", block.item, strip + offset % width);
            check_eq("dense max grid tile", block.tile, offset / width);
        }
    }
    assert(use_dense_kernel(false, false, 1, 1));
    assert(use_dense_kernel(false, false, max_x, max_x));
    assert(!use_dense_kernel(true, false, 1, 1));
    assert(!use_dense_kernel(false, true, 1, 1));
    assert(!use_dense_kernel(false, false, 0, 0));
    assert(!use_dense_kernel(false, false, -1, UINT32_MAX));
    assert(!use_dense_kernel(false, false, max_x + 1, max_x + 1));
    assert(!use_dense_kernel(false, false, max_x, 1));
    {
        bool seen_dense = false;
        auto probe_occ = [&](int, bool dense) { seen_dense = dense; return 8; };
        auto at_limit = launch_shape(int(max_x) * 64, 16, 1, 1, 8, 0, false, 20, 12, 1, true, probe_occ);
        check_eq("a4_dense_occ_at_hip_limit.dense", seen_dense, 1);
        check_eq("a4_dense_occ_at_hip_limit.blocks", at_limit.blocks, max_x);
        auto over_limit = launch_shape(int(max_x) * 64 + 1, 16, 1, 1, 8, 0, false, 20, 12, 1, true, probe_occ);
        check_eq("a4_dense_occ_over_hip_limit.dense", seen_dense, 0);
        check_eq("a4_dense_occ_over_hip_limit.blocks", over_limit.blocks, 20 * 8);
        launch_shape(64, 0, 1, 1, 8, 0, false, 20, 12, 1, true, probe_occ);
        check_eq("a4_dense_occ_zero_routes.dense", seen_dense, 0);
        launch_shape(64, 16, 1, 1, 8, 16, false, 20, 12, 1, true, probe_occ);
        check_eq("a4_dense_occ_routed.dense", seen_dense, 0);
        launch_shape(64, 0, 1, 1, 8, 0, true, 20, 12, 1, true, probe_occ);
        check_eq("a4_dense_occ_dump.dense", seen_dense, 0);
    }

    // Independent oracle checks for dynamic LDS budgets, scale-table staging, and WGP occupancy (L-4, Rule 3).
    static_assert(dynamic_lds_bytes(10, 1, 1, true) == 1024 && dynamic_lds_bytes(10, 1, 1, false) == 1536);
    static_assert(dynamic_lds_bytes(11, 2, 1, true) == 4096 && dynamic_lds_bytes(11, 2, 1, false) == 4608);
    static_assert(dynamic_lds_bytes(12, 1, 1, false) == 4608 && dynamic_lds_bytes(12, 2, 1, false) == 8704);
    static_assert(dynamic_lds_bytes(13, 1, 1, false) == 8704 && dynamic_lds_bytes(13, 2, 1, false) == 16384);
    static_assert(!has_scale_table(14, 1, 1, false) && !has_scale_table(14, 1, 2, false));
    static_assert(has_scale_table(14, 1, 4, false) && !has_scale_table(14, 1, 4, true));
    static_assert(!has_scale_table(14, 2, 4, false) && dynamic_lds_bytes(14, 2, 4, false) == 32768);
    static_assert(dynamic_lds_bytes(14, 1, 1, false) == 16384 && dynamic_lds_bytes(14, 1, 2, false) == 16384);
    static_assert(dynamic_lds_bytes(14, 1, 4, false) == 16896 && dynamic_lds_bytes(14, 2, 2, false) == 32768);
    static_assert(blocks_per_wgp(16, 65536, int(dynamic_lds_bytes(10, 1, 1, false))) == 16);
    static_assert(blocks_per_wgp(16, 65536, int(dynamic_lds_bytes(12, 1, 1, false))) == 16);
    static_assert(blocks_per_wgp(16, 65536, int(dynamic_lds_bytes(12, 2, 1, false))) == 14);
    static_assert(blocks_per_wgp(16, 65536, int(dynamic_lds_bytes(13, 2, 1, false))) == 8);
    static_assert(blocks_per_wgp(16, 65536, int(dynamic_lds_bytes(14, 1, 2, false))) == 8);
    static_assert(blocks_per_wgp(8, 65536, int(dynamic_lds_bytes(14, 1, 4, false))) == 6);
    static_assert(blocks_per_wgp(4, 65536, int(dynamic_lds_bytes(14, 1, 4, false))) == 4);
    static_assert(blocks_per_wgp(16, 65536, int(dynamic_lds_bytes(14, 2, 2, false))) == 4);
    static_assert(blocks_per_wgp(3, 65536, int(dynamic_lds_bytes(14, 2, 2, false))) == 3);
    static_assert(blocks_per_wgp(16, 65536, 65537) == 0 && blocks_per_wgp(16, 65536, 0) == 0);
    static_assert(blocks_per_wgp(0, 65536, 4096) == 0 && blocks_per_wgp(16, 0, 4096) == 0);
    static_assert(canonical_parts(4096, 256) == 4 && canonical_parts(1408, 256) == 8);
    static_assert(canonical_parts(64, 256) == 32 && canonical_parts(70, 8) == 1);
    static_assert(carry_planes_folded(1, 1, false) == 0 && carry_planes_folded(4, 4, false) == 0);
    static_assert(carry_planes_folded(4, 2, false) == 2 && carry_planes_folded(4, 1, false) == 2);
    static_assert(carry_planes_folded(4, 4, true) == 8 && carry_planes_folded(32, 16, true) == 80);

    auto occ = [](int alu, int l, int nt, bool dump = false) {
        return [=](int mt, bool) { return blocks_per_wgp(alu, 65536, int(dynamic_lds_bytes(l, nt, mt, dump))); };
    };

    check_eq("a4_dense_gate_up_NT1_MT4_available", has_mt4_kernel(2, 1), true);
    check_eq("a4_dense_gate_up_NT2_MT4_available", has_mt4_kernel(2, 2), true);
    auto wide_gate = launch_shape(1408, 512, 1, 2, 256, 0, false, 32, 14, 1, false, occ(12, 14, 1));
    check_eq("a4_dense_gate_up_default.mt", wide_gate.mt, 2);
    check_eq("a4_dense_gate_up_default.parts", wide_gate.parts, 8);
    check_eq("a4_dense_gate_up_default.blocks", wide_gate.blocks, 352);
    check_eq("a4_dense_gate_up_default.split_capacity", wide_gate.split_capacity, 256);

    // Silicon-derived Split-K pins (capacities derived via blocks_per_wgp, Rule 3).
    auto gu12_128 = launch_shape(1408, 128, 1, 2, 256, 0, false, 32, 12, 2, false, occ(8, 12, 2));
    check_eq("a4_gfx1201_gu_L12_M128.mt", gu12_128.mt, 2);
    check_eq("a4_gfx1201_gu_L12_M128.splits", gu12_128.splits, 2);
    check_eq("a4_gfx1201_gu_L12_M128.parts", gu12_128.parts, 8);
    check_eq("a4_gfx1201_gu_L12_M128.split_capacity", gu12_128.split_capacity, 256);
    check_eq("a4_gfx1201_gu_L12_M128.wgps", gu12_128.wgps, 32);
    check_eq("a4_gfx1201_gu_L14_NT1_M128",
             launch_shape(1408, 128, 1, 2, 256, 0, false, 32, 14, 1, false, occ(12, 14, 1)).splits, 2);
    check_eq("a4_gfx1201_gu_L14_NT2_M128",
             launch_shape(1408, 128, 1, 2, 256, 0, false, 32, 14, 2, false, occ(12, 14, 2)).splits, 1);
    auto dn12_32 = launch_shape(4096, 32, 1, 1, 88, 0, false, 20, 12, 1, true, occ(8, 12, 1));
    check_eq("a4_gfx1151_dn_L12_M32.mt", dn12_32.mt, 2);
    check_eq("a4_gfx1151_dn_L12_M32.splits", dn12_32.splits, 2);
    check_eq("a4_gfx1151_dn_L12_M32.parts", dn12_32.parts, 4);
    check_eq("a4_gfx1151_dn_L12_M32.split_capacity", dn12_32.split_capacity, 160);
    check_eq("a4_gfx1151_dn_L12_M32.wgps", dn12_32.wgps, 20);
    check_eq("a4_gfx1151_dn_L14_M32",
             launch_shape(4096, 32, 1, 1, 88, 0, false, 20, 14, 1, true, occ(8, 14, 1)).splits, 2);

    // Dense down MT=4 -> MT=2 downshift when unsplit tiles fall below 4 * wgps.
    for (int wgps : {20, 32}) {
        bool gfx11 = wgps == 20;
        auto short_down = launch_shape(4096, 64, 1, 1, 88, 0, false, wgps, 12, 1, gfx11, occ(8, 12, 1));
        check_eq("a4_short_down.mt", short_down.mt, 2);
        check_eq("a4_short_down.splits", short_down.splits, 1);
        check_eq("a4_short_down.blocks", short_down.blocks, 128);
        auto wide = launch_shape(4096, 128, 1, 1, 88, 0, false, wgps, 12, 1, gfx11, occ(8, 12, 1));
        check_eq("a4_wide.mt", wide.mt, 4);
        check_eq("a4_wide.splits", wide.splits, 1);
        check_eq("a4_wide.blocks", wide.blocks, 128);
        check_eq("a4_M0_blocks", launch_shape(64, 0, 1, 1, 88, 0, false, wgps, 12, 1, gfx11, occ(8, 12, 1)).blocks, 0);
        check_eq("a4_G15_floor", launch_shape(64, 1, 1, 1, 15, 0, false, wgps, 12, 1, gfx11, occ(8, 12, 1)).splits, 1);
        check_eq("a4_G16_split2", launch_shape(64, 1, 1, 1, 16, 0, false, wgps, 12, 1, gfx11, occ(8, 12, 1)).splits, 2);
        auto balanced = launch_shape(4096, 20, 8, 1, 88, 16, false, wgps, 12, 1, gfx11, occ(8, 12, 1));
        check_eq("a4_balanced.splits", balanced.splits, 1);
        check_eq("a4_balanced.blocks", balanced.blocks, balanced.tiles);
        auto large = launch_shape(4096, 1025, 8, 1, 88, 16, false, wgps, 12, 1, gfx11, occ(8, 12, 1));
        // On 20-WGP gfx1151 (30 MiB LLC), 4544 tiles at 2 carry planes (8 KiB/block) caps at 3840 blocks.
        check_eq("a4_large.blocks", large.blocks, wgps == 20 ? 3840 : large.tiles);
    }

    auto tiny = launch_shape(64, 1, 1, 1, 1024, 0, false, 20, 12, 1, true, occ(8, 12, 1));
    check_eq("a4_tiny.splits", tiny.splits, 32);
    check_eq("a4_tiny.parts", tiny.parts, 32);
    check_eq("a4_tiny.blocks", tiny.blocks, 1);

    // Dump grid overflow to persistent capacity grid at the HIP 32-bit work-item limit (UINT32_MAX / 128).
    constexpr int64_t max_blocks_128 = int64_t(UINT32_MAX / 128u);
    auto dump_grid = [&](int experts, int rows) {
        return launch_shape(rows, 0, experts, 1, 8, 0, true, 20, 12, 1, true, occ(12, 12, 1, true));
    };
    check_eq("a4_dump_at_hip_limit.blocks", dump_grid(int(max_blocks_128), 64).blocks, max_blocks_128);
    check_eq("a4_dump_over_hip_limit.blocks", dump_grid(int(max_blocks_128 + 1), 64).blocks, 20 * 12);
    check_eq("a4_dump_three_experts.tiles", dump_grid(3, 11'184'811 * 64).tiles, max_blocks_128 + 2);
    check_eq("a4_dump_three_experts.blocks", dump_grid(3, 11'184'811 * 64).blocks, 20 * 12);
    check_eq("a4_dump_max.blocks", dump_grid(INT32_MAX, 64).blocks, 20 * 12);
    auto persistent = dump_grid(1 << 30, 128);
    check_eq("a4_dump_persist.tiles", persistent.tiles, int64_t(INT32_MAX) + 1);
    check_eq("a4_dump_persist.blocks", persistent.blocks, 20 * 12);
    auto huge_cap = launch_shape(64, 0, int(max_blocks_128 + 1), 1, 8, 0, true, 1 << 24, 12, 1, true,
                                 [](int, bool) { return 4; });
    check_eq("a4_huge_capacity_clamped.blocks", huge_cap.blocks, max_blocks_128);
    auto huge_cap_over_int32 = launch_shape(128, 0, 1 << 30, 1, 8, 0, true, 1 << 24, 12, 1, true,
                                            [](int, bool) { return 4; });
    check_eq("a4_huge_capacity_over_int32.tiles", huge_cap_over_int32.tiles, int64_t(INT32_MAX) + 1);
    check_eq("a4_huge_capacity_over_int32.blocks", huge_cap_over_int32.blocks, max_blocks_128);

    for (int bm : {16, 32, 64}) {
        auto underfilled = launch_shape(66, 257, 1, 1, 35, bm, false, 32, 12, 1, false, occ(8, 12, 1));
        check_eq("a4_routed_bm_underfilled.mt", underfilled.mt * 16, bm);
        check_eq("a4_routed_bm_underfilled.splits", underfilled.splits, 4);
        auto saturated = launch_shape(4096, 2101, 3, 1, 64, bm, false, 32, 12, 1, false, occ(8, 12, 1));
        check_eq("a4_routed_bm_saturated.mt", saturated.mt * 16, bm);
        check_eq("a4_routed_bm_saturated.splits", saturated.splits, 1);
    }

    // Routed routes <= bm collapse + work_range bijective coverage across narrow and full grids.
    {
        auto routed = launch_shape(512, 16, 16, 1, 256, 16, false, 32, 14, 1, false, occ(8, 14, 1));
        const int bytes = int(dynamic_lds_bytes(14, 1, routed.mt, false));
        check_eq("a4_routed_le_bm.splits", routed.splits, 16);
        check_eq("a4_routed_le_bm.split_capacity", routed.split_capacity, 256);
        check_eq("a4_routed_le_bm.blocks", routed.blocks, 128);
        const struct { unsigned items, want_splits; } cases[] = {{2, 16}, {4, 8}, {8, 4}, {16, 2}, {32, 1}};
        for (auto tc : cases) {
            auto spec = make_split_cost_spec(256, 1, 512, 16, routed.wgps, routed.split_capacity,
                                             routed.splits, bytes, false, false);
            unsigned splits = unsigned(choose_splits<true>(int64_t(tc.items) * 8, spec));
            check_eq("a4_routed_le_bm.live", splits, tc.want_splits);
            for (unsigned blocks : {1u, 3u, routed.blocks}) {
                int visits[16][32][8] = {};
                for (unsigned y = 0; y < unsigned(routed.splits); ++y) for (unsigned x = 0; x < blocks; ++x) {
                    auto range = work_range(x, blocks, y, unsigned(routed.splits), splits, 8);
                    for (unsigned idx = 8 * range.item + range.first; idx < tc.items * 8; idx += range.stride)
                        ++visits[y % splits][idx / 8][idx % 8];
                }
                for (unsigned y = 0; y < splits; ++y) for (unsigned i = 0; i < tc.items; ++i)
                    for (int count : visits[y][i]) assert(count == 1);
            }
        }
    }

    // Operand decode: each FP16 pair equals the canonical E2M1 conversion.
    {
        using tessera::rdna::e2m1_to_fp16_bits;
        auto fp16 = [](uint32_t a, uint32_t b) { return e2m1_to_fp16_bits(a & 15) | uint32_t(e2m1_to_fp16_bits(b & 15)) << 16; };
        auto bytes4 = [](uint32_t v) { return v | (v ^ 0x5a) << 8 | ((v + 17) & 0xff) << 16 | (~v & 0xff) << 24; };
        int64_t mismatches = 0;
        for (uint32_t a = 0; a < 256; ++a) for (uint32_t b = 0; b < 256; ++b) {
            for (uint32_t junk : {0u, 0xffu, 0xa5u})
                mismatches += e2m1_pair_fp16_bits(junk | a << 8 | junk << 16 | b << 24) != fp16(a, b);
            const uint32_t mine = bytes4(a), peer = bytes4(b) ^ 0x3c3c3c3c;
            for (int odd = 0; odd < 2; ++odd) {
                const int shift = odd ? 0 : 4;
                const uint32_t low = odd ? peer : mine, high = odd ? mine : peer;
                const auto got = weight_fp16_pairs(odd ? peer : mine, odd ? mine : peer, odd);
                for (int j = 0; j < 4; ++j) {
                    const uint32_t src = j < 2 ? low : high, k = 2 * (j & 1);
                    mismatches += got.word[j] != fp16(src >> (8 * k + shift), src >> (8 * k + 8 + shift));
                }
            }
            const uint64_t packed = uint64_t(bytes4(a)) | uint64_t(bytes4(b) ^ 0x96969696) << 32;
            for (int half = 0; half < 2; ++half) {
                const auto got = activation_fp16_pairs(packed, half);
                for (int j = 0; j < 4; ++j) {
                    const uint32_t byte = uint32_t(packed >> (8 * (4 * (j >> 1) + 2 * half + (j & 1))));
                    mismatches += got.word[j] != fp16(byte, byte >> 4);
                }
            }
        }
        check_eq("a4_operand_decode.mismatches", mismatches, 0);
    }

    // Routed routes > bm upper-bound planning and live device collapse (L-3 host oracle).
    {
        auto routed_gt = launch_shape(1024, 21, 4, 2, 128, 16, false, 32, 12, 2, false, occ(4, 12, 2));
        const int bytes = int(dynamic_lds_bytes(12, 2, routed_gt.mt, false));
        check_eq("a4_routed_gt_bm.tiles", routed_gt.tiles, 80);
        check_eq("a4_routed_gt_bm.splits", routed_gt.splits, 4);
        check_eq("a4_routed_gt_bm.split_capacity", routed_gt.split_capacity, 128);
        auto spec = make_split_cost_spec(128, 2, 1024, 21, routed_gt.wgps, routed_gt.split_capacity,
                                         routed_gt.splits, bytes, false, false);
        unsigned live = unsigned(choose_splits<true>(3 * 16, spec));
        check_eq("a4_routed_gt_bm.live", live, 2);
        for (unsigned blocks : {1u, 3u, routed_gt.blocks}) {
            int visits[2][3][16] = {};
            for (unsigned y = 0; y < unsigned(routed_gt.splits); ++y) for (unsigned x = 0; x < blocks; ++x) {
                auto range = work_range(x, blocks, y, unsigned(routed_gt.splits), live, 16);
                for (unsigned idx = 16 * range.item + range.first; idx < 3 * 16; idx += range.stride)
                    ++visits[y % live][idx / 16][idx % 16];
            }
            for (unsigned y = 0; y < live; ++y) for (unsigned i = 0; i < 3; ++i)
                for (int count : visits[y][i]) assert(count == 1);
        }
    }
    return failures ? 1 : 0;
}
#else
#define TESSERA_RDNA_STANDALONE
#include "rdna_regdirect_a4.cu"
#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace tessera::rdna::a4;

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

static size_t comparisons;
template<class T> void equal(const char* name, const std::vector<T>& actual, const std::vector<T>& want) {
    for (size_t i = 0; i < want.size(); ++i) {
        if (actual.at(i) != want[i]) {
            std::fprintf(stderr, "%s[%zu] got %#x expected %#x\n", name, i, unsigned(actual[i]), unsigned(want[i]));
            std::exit(1);
        }
        ++comparisons;
    }
}

// Host oracle for OCP E4M3FN and BF16 round-to-nearest-even.
static float fp8(uint8_t byte) {
    if ((byte & 127) == 127) return NAN;
    int e = (byte & 127) >> 3, f = byte & 7;
    return std::copysign(std::ldexp(float(e ? 8 + f : f), e ? e - 10 : -9), byte & 128 ? -1.f : 1.f);
}
static uint16_t bf16(float x) {
    if (std::isnan(x)) return 0x7fff;
    uint32_t bits = __builtin_bit_cast(uint32_t, x);
    uint32_t hi = bits >> 16, lo = uint16_t(bits);
    return hi + (lo > 0x8000 || (lo == 0x8000 && (hi & 1)));
}
static float f32(uint16_t x) { return __builtin_bit_cast(float, uint32_t(x) << 16); }

// Sample only the device exponential. The CPU still computes every dot, scale, clamp and rounding.
__global__ void reference_exp(float* values, float limit) {
    unsigned bits = blockIdx.x * blockDim.x + threadIdx.x;
    values[bits] = expf(-fminf(__uint_as_float(bits << 16), limit));
}

// The device scale decode (one v_cvt_f32_fp8 on gfx12) must match the host table for every byte.
__global__ void scale_decode_all_bytes(uint16_t* bits) { bits[threadIdx.x] = e4m3fn_scale_to_fp16_bits(threadIdx.x); }

static void check_scale_decode() {
    Buffer<uint16_t> device(std::vector<uint16_t>(256, 0));
    hipLaunchKernelGGL(scale_decode_all_bytes, dim3(1), dim3(256), 0, nullptr, device.ptr);
    check(hipGetLastError());
    auto got = device.read();
    for (unsigned b = 0; b < 256; ++b) {
        bool nan = (b & 127) == 127;
        if (nan ? (got[b] & 0x7fff) <= 0x7c00 : got[b] != tessera::rdna::e4m3fn_to_fp16_bits(b)) {
            std::fprintf(stderr, "FAIL scale decode byte 0x%02x: got 0x%04x want 0x%04x\n", b, got[b], tessera::rdna::e4m3fn_to_fp16_bits(b));
            std::exit(1);
        }
    }
    std::printf("scale decode: 256 bytes match, NaN 0x7f -> 0x%04x, 0xff -> 0x%04x\n", got[0x7f], got[0xff]);
}

static float fp4(unsigned code) {
    constexpr float mag[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    return code & 8 ? -mag[code & 7] : mag[code & 7];
}

static bool rdna3;
static int device_wgps;

struct Fusion {
    int top = 0, planned = 0;
};

static void check_dense_contract(Params a, LaunchShape shape, const int* sorted, const float* route_weight) {
    auto reject = [](const char* field, Params p, LaunchShape s) {
        auto status = launch(p, 1, 1, false, nullptr, s);
        if (status != hipErrorInvalidValue) {
            std::fprintf(stderr, "dense launch accepted %s: %s\n", field, hipGetErrorString(status));
            std::exit(1);
        }
    };
    for (auto s : {shape, LaunchShape{shape.mt, shape.splits, shape.parts, 0, 0, shape.tiles, 1}}) {
        auto p = a;
        p.sorted = sorted;
        reject("sorted", p, s);
        p = a;
        p.a_row_mode = 1;
        reject("a_row_mode", p, s);
        p = a;
        p.top_k = 2;
        reject("top_k", p, s);
        p = a;
        p.route_weight = route_weight;
        reject("route_weight", p, s);
    }
    --shape.tiles;
    --shape.blocks;
    reject("shape.tiles", a, shape);
}

static void fused_parity(Params a, int P, int NT, LaunchShape shape, int guard,
                         const std::vector<int>& sorted, const std::vector<float>& unwritten, int partial_offset,
                         bool compare_dense = false) {
    const int width = a.rows, routes = a.routes, tokens = routes / a.top_k;
    Buffer<float> fresh(unwritten);
    a.partials = fresh.size ? fresh.ptr + partial_offset : nullptr;
    auto* reference = a.out;
    a.out = nullptr;
    if (P == 2) {
        using namespace tessera::rdna;
        constexpr float global = 1.75f;
        std::vector<uint8_t> codes(routes * width / 2 + 16, 0xd3), scales(routes * width / 16 + 2, 0xa5);
        Buffer<uint8_t> rq(codes), rs(scales), q(codes), s(scales);
        hipLaunchKernelGGL(rdna_e2m1_group16_ue4m3_static_kernel<hip_bfloat16>, dim3(routes), dim3(quant_threads),
                           0, nullptr, reinterpret_cast<const hip_bfloat16*>(reference), rq.ptr + 8, rs.ptr + 1, width, global);
        check(hipGetLastError());
        check(launch(a, P, NT, false, nullptr, shape, {q.ptr + 8, s.ptr + 1, global}));
        equal("fused gate/up codes and canaries", q.read(), rq.read());
        equal("fused gate/up scales and canaries", s.read(), rs.read());
        if (compare_dense) {
            Buffer<uint8_t> pq(codes), ps(scales);
            Buffer<float> scratch(unwritten);
            a.partials = scratch.size ? scratch.ptr + partial_offset : nullptr;
            shape.blocks = 1;
            check(launch(a, P, NT, false, nullptr, shape, {pq.ptr + 8, ps.ptr + 1, global}));
            equal("dense and persistent gate/up codes and canaries", q.read(), pq.read());
            equal("dense and persistent gate/up scales and canaries", s.read(), ps.read());
        }
    } else {
        std::vector<uint16_t> want(tokens * width + guard + 1, 0xdead), shared(tokens * width + 1);
        for (size_t i = 0; i < shared.size(); ++i) shared[i] = bf16((int(i % 71) - 35) / 8.f);
        if (a.top_k == 4) std::fill_n(shared.begin() + 1, shared.size() - 1, bf16(-1.f));
        Buffer<uint16_t> ref(want), h(shared);
        std::vector<int> index(routes, -1);
        Buffer<int> inverse(shape.splits > 1 ? index : std::vector<int>{});
        Buffer<uint16_t> scratch(std::vector<uint16_t>(shape.splits == 1 ? routes * width : 0, 0x7fff));
        a.out = scratch.ptr;
        for (auto* add : {static_cast<uint16_t*>(nullptr), h.ptr + 1}) {
            Buffer<uint16_t> dest(want);
            check(sum_routes(reference, add, ref.ptr + guard, tokens, a.top_k, width, nullptr));
            check(launch(a, 1, NT, false, nullptr, shape, {}, {dest.ptr + guard, add, inverse.ptr}));
            equal("fused token sum and canaries", dest.read(), ref.read());
            if (a.top_k == 4) {
                auto result = dest.read();
                std::vector<uint16_t> first{result[guard], result[guard + width], result[guard + 2*width]};
                equal("top-k order, shared rounding, route rounding", first,
                      {bf16(add ? 0.f : 1.f), bf16(add ? 0.f : 1.f), bf16(add ? -1.f : 0.f)});
            }
        }
        if (shape.splits > 1) {
            for (int pos = 0; pos < routes; ++pos) index[sorted[pos]] = pos;
            equal("producer inverse permutation", inverse.read(), index);
        }
    }
}

// One reference wave computes 16 output columns for a single activation row.
// The host expands every operand independently. This reproduces the signed
// WMMA cancellation and canonical balanced-binary-tree order without reading
// production fragment planes.
template<bool Bf16Act>
__global__ void reference_dots(const uint16_t* acts, const uint16_t* weights, const int* experts,
                               const int* rows, const int* order, float* out, int N, int G, int P, int parts) {
#if defined(TESSERA_RDNA_GFX11)
    using namespace tessera::rdna;
    const int lane = threadIdx.x, n = 16 * blockIdx.x + (lane & 15);
    const int pos = blockIdx.y, proj = blockIdx.z, e = experts[pos];
    const int k = G * 16;
    const uint16_t* x = acts + int64_t(rows[pos]) * k;
    const uint16_t* w = weights + ((int64_t(e)*P + proj)*N + min(n, N-1)) * k;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f, c4 = 0.f, total = 0.f;
    for (int part = 0; part < parts; ++part) {
        F32Fragment c{};
        for (int s = int((int64_t(G) * part) / parts); s < int((int64_t(G) * (part + 1)) / parts); ++s) {
            int start = order[e*G+s] * 16;
            std::conditional_t<Bf16Act, Bf16Fragment, Fp16Fragment> a, b;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if constexpr (Bf16Act) {
                    a[j] = x[start+j];
                    b[j] = w[start+j];
                } else {
                    a[j] = __builtin_bit_cast(_Float16, x[start+j]);
                    b[j] = __builtin_bit_cast(_Float16, w[start+j]);
                }
            }
            if constexpr (Bf16Act) c = wmma_f32_bf16(a, b, c);
            else c = wmma_f32_fp16(a, b, c);
        }
        float v = c[0];
        if ((part & 1) == 0) { c0 = v; continue; }
        v = __fadd_rn(c0, v);
        if ((part & 2) == 0) { c1 = v; continue; }
        v = __fadd_rn(c1, v);
        if ((part & 4) == 0) { c2 = v; continue; }
        v = __fadd_rn(c2, v);
        if ((part & 8) == 0) { c3 = v; continue; }
        v = __fadd_rn(c3, v);
        if ((part & 16) == 0) { c4 = v; continue; }
        total = __fadd_rn(c4, v);
    }
    if (parts == 1) total = c0;
    else if (parts == 2) total = c1;
    else if (parts == 4) total = c2;
    else if (parts == 8) total = c3;
    else if (parts == 16) total = c4;
    if (lane < 16 && n < N) out[(int64_t(pos)*P+proj)*N+n] = total;
#endif
}

// Host planes and the decoded nibbles and scale bytes of a one-expert, one-projection stack.
struct GatherHost {
    const std::vector<uint8_t>& scale_plane;
    const std::vector<uint8_t>& lut;
    float global;
    const std::vector<uint8_t>& nibbles;
    const std::vector<uint8_t>& scale_bytes;  // [N, G] in original group order
};

// Gather boundary and random rows, repeated rows and both out-of-range IDs through int32 and int64 IDs.
// Each valid output is E2M1 times (UE4M3 scale times weight_global), rounded once to BF16.
template<class Id>
static void gather_ids_check(Params a, int64_t words_numel, const GatherHost& h, int N, int K,
                             const std::vector<Id>& ids) {
    Buffer<uint8_t> plane(h.scale_plane), lut(h.lut);
    Buffer<float> global(std::vector<float>{h.global});
    Buffer<Id> id(ids);
    Buffer<uint16_t> out(std::vector<uint16_t>(ids.size() * K, 0xad));
    a.scale_plane = plane.ptr; a.scale_lut = lut.ptr; a.weight_global = global.ptr;
    GatherArgs g{id.ptr, out.ptr, int64_t(ids.size()), words_numel, K / 16, N, sizeof(Id) == 8};
    check(gather_launch(gather_kernel_for(a.window), a, g, nullptr));
    check(hipDeviceSynchronize());
    std::vector<uint16_t> want(ids.size() * K, 0);
    for (size_t t = 0; t < ids.size(); ++t)
        if (ids[t] >= 0 && ids[t] < N)
            for (int k = 0; k < K; ++k) {
                size_t n = size_t(ids[t]);
                float scale = fp8(h.scale_bytes[n * (K / 16) + k / 16]) * h.global;
                want[t * K + k] = bf16(fp4(h.nibbles[n * K + k]) * scale);
            }
    equal("GATHER", out.read(), want);
}

static void gather_rows_check(const Params& a, int64_t words_numel, const GatherHost& h, int N, int K,
                              std::mt19937& gen) {
    std::vector<int64_t> ids{0, N - 1, -1, N, N - 1, 0, (N - 1) / 2, int64_t(1) << 40};
    // Cover every row % 64 position (all 32 pairs, odd and even rows) inside a full tile.
    for (int r = 0; r < 64 && 64 + r < N; ++r) ids.push_back(64 + r);
    for (int i = 0; i < 61; ++i) ids.push_back(gen() % N);
    gather_ids_check(a, words_numel, h, N, K, ids);
    gather_ids_check(a, words_numel, h, N, K, std::vector<int32_t>(ids.begin(), ids.begin() + 7));
    gather_ids_check(a, words_numel, h, N, K, std::vector<int32_t>{});
}

enum class History { Compact, Sliced, Identity, HighBits };

struct Inputs {
    int shift = 0;
    bool bf16 = false, indexed = false;
};

static void exercise(int L, int E, int P, int NT, int M, int a_mode, bool dump_only = false, bool global_table = false, float limit = 2.117f, int G = 8, int N = 70,
                     int live_slices = 0, int guard = 0, int partial_offset = 0, bool expect_collapse = false,
                     int bpw_override = 0, int expected_planned = 0, int expected_live = 0,
                     Fusion fusion = {}, LaunchShape forced = {}, bool compare_dense = false, History history = History::Compact,
                     Inputs mode = {}) {
    const int SG = G >> mode.shift;
    const int T = (N + 63) / 64;
    const int K = 16 * G;
    const int top = fusion.top ? fusion.top : (E == 1 ? 1 : 3), routes = M * top, size = 1 << L;
    int bm = E == 1 ? 0 : (P == 1 && routes > 32 * E ? 64 : routes > 16 * E ? 32 : 16);
    LaunchShape shape;
    int device;
    check(hipGetDevice(&device));
    if (forced.mt) {
        shape = forced;
    } else if (bpw_override) {
        shape = launch_shape(N, routes, E, P, G, bm, dump_only, device_wgps, L, NT, rdna3,
                             [=](int, bool) { return bpw_override; }, mode.bf16);
    } else {
        check(device_shape(device, L, NT, N, routes, E, P, G, bm, dump_only, shape, mode.bf16));
    }
    if (expected_planned && shape.splits != expected_planned) {
        std::fprintf(stderr, "expected planned K slices %d, got %d (L=%d P=%d N=%d routes=%d bm=%d)\n",
                     expected_planned, shape.splits, L, P, N, routes, bm);
        std::exit(1);
    }
    if (live_slices) shape.splits = 4;
    if (fusion.top) shape.splits = fusion.planned;
    std::mt19937 gen(1049 + L);
    std::vector<int32_t> words, perm, sums;
    std::vector<int64_t> expert_offsets{0};
    const int seed_tiles = history == History::Sliced ? T : 1;
    std::vector<int16_t> seeds(E * seed_tiles * P * G * 16);
    // Expert 1 is empty. Experts 0 and 2 share one row, then 3 changes the resident row.
    std::vector<int32_t> slots;
    if (mode.indexed) slots = {1, 0, 1, 0};
    int table_experts = mode.indexed ? 2 : global_table ? 1 : E;
    std::vector<uint8_t> tables(table_experts * NT * size), decoded(E * P * N * K);
    std::vector<uint8_t> scale_plane(E*T*P*SG*32), lut(E*P*16), ws(E*P*N*G);
    std::vector<float> scales(E * P);
    for (auto& x : lut) x = 0x30 + gen() % 16;
    if (expect_collapse) std::fill(lut.begin(), lut.end(), 0x38);
    for (auto& x : scale_plane) x = uint8_t(gen());
    const bool positive_splits = expect_collapse || (rdna3 && shape.splits > 1 && !forced.mt && !fusion.top);
    for (auto& x : tables) x = uint8_t(gen()) & (positive_splits ? 0x77 : 0xff);
    if (history == History::Identity) std::iota(tables.begin(), tables.end(), 0);
    if (history == History::HighBits)
        for (size_t i = 0; i < tables.size(); ++i) tables[i] = uint8_t((i % size) >> 8);
    for (auto& x : scales) x = (int(gen() % 23) + 3) * .0713f;
    bool ordered = P == 1 && fusion.top == 4;
    if (ordered) {
        std::fill(tables.begin(), tables.end(), 0x22);
        std::fill(lut.begin(), lut.end(), 0x38);
        std::fill(scales.begin(), scales.end(), 1.75f);
    }
    bool edges = fusion.top && P == 2 && NT == 2;
    if (edges) {
        for (int e = 0; e < E; ++e) {
            scales[2*e] = 4.f;
            for (int p = 0; p < P; ++p) {
                for (int i = 0; i < size; ++i) {
                    auto& code = tables[(e*NT+p)*size+i];
                    code = (code & 0x77) | (p ? 0x99 : 0x11);
                }
                auto* scale = lut.data() + (e*P+p)*16;
                scale[0] = 0; scale[1] = 0x38; scale[15] = 0x7f;
                for (int g = 0; g < SG; ++g) {
                    auto* tile = scale_plane.data() + ((e*T*P+p)*SG+g)*32;
                    std::fill_n(tile, 16, 0x11);
                    if (!p) tile[8] = 0xf1;
                    std::fill_n(tile + 16, 8, 0);
                }
            }
        }
    }
    for (int e = 0; e < E; ++e) {
        constexpr int mixed[] = {8, 1, 4, 3, 7, 2, 6, 5};
        std::vector<int> rates(G), order(G);
        for (int g = 0; g < G; ++g) rates[g] = mixed[g % 8];
        std::rotate(rates.begin(), rates.begin() + e % G, rates.end());
        if (e == 1) std::fill(rates.begin(), rates.end(), 4);
        if (e == 2) rates[0] = rates[1] = 3;
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return rates[i] < rates[j]; });
        perm.insert(perm.end(), order.begin(), order.end());
        sums.push_back(0);
        for (int g : order) sums.push_back(sums.back() + rates[g]);
        const int stride = sums.back() * 16;
        words.resize(expert_offsets.back() + T * P * stride);
        for (int p = 0; p < P; ++p) for (int s = 0; s < G; ++s) {
            int g = order[s], r = rates[g];
            for (int c = 0; c < 16; ++c) {
                unsigned state = 1 + gen() % (size - 1);
                for (int pair = 0; pair < T * 32; ++pair) {
                    int t = pair / 32, local = pair % 32;
                    int slot = ((e*T + t)*P + p)*SG + g / (1 << mode.shift);
                    if (!local && t < seed_tiles) {
                        if (t) state = 1 + gen() % (size - 1);  // A slice can start after any preceding tile.
                        seeds[(((e*seed_tiles + t)*P + p)*G + s)*16+c] = state;
                    }
                    unsigned code = gen() % (1u << r);
                    for (int bit = 0; bit < r; ++bit) {
                        int i = local * r + bit;
                        int64_t base = expert_offsets.back() + (t*P + p)*stride + 16*sums[e*(G+1)+s];
                        words[base + 16*(i/32) + c] |= ((code >> (r-1-bit)) & 1u) << (31-i%32);
                    }
                    state = ((state << r) | code) & (size - 1);
                    int bank = mode.indexed ? slots[e] : global_table ? 0 : e;
                    auto val = tables[(bank*NT + (NT == 1 ? 0 : p))*size + state];
                    for (int parity : {0, 1}) {
                        int n = 2 * pair + parity;
                        if (n >= N) continue;
                        int shift = parity ? 0 : 4;
                        decoded[((e*P+p)*N+n)*K+g*16+c] = (val >> shift) & 15;
                        ws[((e*P+p)*N+n)*G+g] = lut[(e*P+p)*16 + ((scale_plane[slot*32+local] >> shift) & 15)];
                    }
                }
            }
        }
        expert_offsets.push_back(words.size());
    }
    Buffer<int32_t> w(words), kp(perm), rs(sums), index(slots);
    Buffer<int64_t> eo(expert_offsets);
    Buffer<int16_t> sd(seeds);
    Buffer<uint8_t> tab(tables), bytes(std::vector<uint8_t>(decoded.size(), 0xad));
    Params a{};
    a.words = w.ptr; a.expert_offsets = eo.ptr; a.kperm = kp.ptr; a.rate_offsets = rs.ptr;
    a.seeds = sd.ptr; a.tables = tab.ptr; a.dump = bytes.ptr;
    a.scale_shift = mode.shift; a.table_index = index.ptr; a.bf16_act = mode.bf16;
    a.seed_tiles = seed_tiles; a.identity_table = history == History::Identity;
    a.experts = E; a.table_experts = table_experts; a.rows = N; a.groups = G; a.window = L;
    a.routes = routes; a.top_k = top; a.a_row_mode = a_mode; a.limit = limit;
    if (dump_only) {
        check(launch(a, P, NT, true, nullptr, shape));
        equal("DUMP", bytes.read(), decoded);
        if (E == 1 && P == 1) gather_rows_check(a, int64_t(words.size()), {scale_plane, lut, scales[0], decoded, ws}, N, K, gen);
        return;
    }

    std::vector<int> ids(routes), sorted(routes), offsets(E + 1, 0), prefix(E + 1, 0);
    std::vector<float> weights(routes);
    for (int i = 0; i < routes; ++i) {
        // Repeated expert IDs within a token are independent flat routes. Expert 1 is empty.
        ids[i] = E == 1 ? 0 : ((i / top + (i % top == 2)) % 3 == 0 ? 0 : 2 + (i / top % 2));
        ++offsets[ids[i] + 1];
    }
    std::iota(sorted.begin(), sorted.end(), 0);
    std::stable_sort(sorted.begin(), sorted.end(), [&](int i, int j) { return ids[i] < ids[j]; });
    for (int e = 0; e < E; ++e) {
        int width = 16 * shape.mt;
        prefix[e + 1] = prefix[e] + (offsets[e + 1] + width - 1) / width;
        offsets[e + 1] += offsets[e];
    }
    const int xrows = a_mode == 0 ? M : routes;
    std::vector<uint8_t> x(xrows * K/2), as(xrows * G);
    for (auto& v : x) v = uint8_t(gen()) & (positive_splits ? 0x77 : 0xff);
    for (auto& v : as) v = 0x30 + gen() % 16;
    if (expect_collapse) std::fill(as.begin(), as.end(), 0x38);
    for (auto& v : weights) v = (1 + gen() % 9) * .0931f;
    if (edges) {
        std::fill_n(x.begin(), K/2, 0xaa);
        std::fill_n(as.begin(), G, 0x38);
    }
    if (fusion.top && P == 1)
        for (int pos = 0; pos < routes; ++pos) if (sorted[pos] & 1) weights[pos] = -weights[pos];
    if (ordered) {
        std::fill(x.begin(), x.end(), 0x22);
        std::fill(as.begin(), as.end(), 0x38);
        const float sums[][4] = {{16777216.f, 1.f, -16777216.f, 1.f}, {1.f, 1.f/256, 0, 0},
                                 {1.f + 1.f/512, -1.f, 0, 0}};
        for (int pos = 0; pos < routes; ++pos) {
            int f = sorted[pos];
            if (f / top < 3) weights[pos] = sums[f / top][f % top] / K;
        }
    }
    // Canaries surround the output. In particular M=0 must leave both intact.
    if (!guard) guard = N % 4 == 0 ? 4 : 1;
    std::vector<uint16_t> expected(routes * N + guard + 1, 0xdead);
    Buffer<uint16_t> out(expected);
    Buffer<float> globals(scales), rw(weights);
    Buffer<uint8_t> ax(x), axs(as), pl(scale_plane), sl(lut);
    Buffer<int> off(offsets), sort(sorted), pre(prefix);
    std::vector<uint16_t> bf(mode.bf16 ? xrows * K : 0);
    for (auto& v : bf) v = bf16((int(gen() % 63) - (positive_splits ? 0 : 31)) / 16.f);
    Buffer<uint16_t> bx(bf);
    a.weight_global = globals.ptr; a.scale_plane = pl.ptr; a.scale_lut = sl.ptr;
    a.input_global = mode.bf16 ? 1.f : 1.75f;
    if (mode.bf16) a.x_bf16 = bx.ptr;
    else { a.x = ax.ptr; a.a_scale = axs.ptr; }
    a.route_weight = E > 1 && P == 1 ? rw.ptr : nullptr;
    a.out = out.ptr + guard;
    if (E > 1) { a.offsets = off.ptr; a.sorted = sort.ptr; a.prefix = pre.ptr; }
    const int lds_bytes = int(dynamic_lds_bytes(L, NT, shape.mt, dump_only, mode.bf16));
    auto live_splits = [&](int cap) {
        return choose_splits<true>(
            int64_t(prefix.back()) * T,
            make_split_cost_spec(G, P, N, routes, shape.wgps, shape.split_capacity, cap, lds_bytes, rdna3, false));
    };
    if (live_slices) {
        // One X block must stride across N tiles and reload distinct expert tables.
        shape.blocks = 1;
        shape.split_capacity = live_slices * prefix.back() * T;
        int got = live_splits(shape.splits);
        if (got != live_slices) {
            std::fprintf(stderr, "controlled live_slices=%d disagreed with planner (%d)\n", live_slices, got);
            std::exit(1);
        }
    }
    const std::vector<float> unwritten(shape.splits == 1 ? 0 : partial_offset + shape.splits * P * routes * N, NAN);
    Buffer<float> partials(unwritten);
    if (partials.size) a.partials = partials.ptr + partial_offset;
    int max_carry_planes = carry_planes_folded(shape.parts, shape.parts, true);
    size_t carry_elems = max_carry_planes ? size_t(max_carry_planes) * shape.blocks * P * shape.mt * 8 * launch_threads : 0;
    Buffer<float> carry(std::vector<float>(carry_elems, NAN));
    a.carry = carry_elems ? carry.ptr : nullptr;
    check(launch(a, P, NT, false, nullptr, shape));
    auto actual = out.read();
    if (compare_dense) {
        auto persistent = shape;
        persistent.blocks = 1;
        if (!use_dense_kernel(false, a.prefix != nullptr, shape.tiles, shape.blocks) ||
            use_dense_kernel(false, a.prefix != nullptr, persistent.tiles, persistent.blocks) ||
            std::find(actual.begin() + guard, actual.end() - 1, 0xdead) != actual.end() - 1) {
            std::fprintf(stderr, "invalid dense parity case or unwritten output (MT=%d splits=%d M=%d P=%d NT=%d)\n",
                         shape.mt, shape.splits, M, P, NT);
            std::exit(1);
        }
        Buffer<uint16_t> ref(expected);
        Buffer<float> scratch(unwritten);
        Params fallback = a;
        fallback.out = ref.ptr + guard;
        fallback.partials = scratch.size ? scratch.ptr + partial_offset : nullptr;
        check(launch(fallback, P, NT, false, nullptr, persistent));
        equal("dense and persistent BF16 outputs and canaries", actual, ref.read());
        if (L == 10 && P == 1 && shape.mt == 1 && shape.splits == 1 && shape.tiles == T)
            check_dense_contract(a, shape, sort.ptr, rw.ptr);
        if (P == 2 && !mode.bf16) fused_parity(a, P, NT, shape, guard, sorted, unwritten, partial_offset, true);
        return;
    }
    if (fusion.top) {
        if (edges) {
            int pos = std::find(sorted.begin(), sorted.end(), 0) - sorted.begin();
            const auto* row = actual.data() + guard + pos * N;
            if (row[0] != 0x8000 || !std::isnan(f32(row[16])) || (row[32] & 0x7fff)) {
                std::fprintf(stderr, "missing SwiGLU edge: %04x %04x %04x\n", row[0], row[16], row[32]);
                std::exit(1);
            }
        }
        fused_parity(a, P, NT, shape, guard, sorted, unwritten, partial_offset);
        return;
    }
    if (expect_collapse) {
        int live = live_splits(shape.splits);
        if (live >= shape.splits || (expected_live && live != expected_live)) {
            std::fprintf(stderr, "expected live K slices below %d (want %d), got %d\n",
                         shape.splits, expected_live, live);
            std::exit(1);
        }
        live_slices = live;
    }
    if (live_slices) {
        auto values = partials.read();
        int written = live_slices == 1 ? 0 : live_slices * P * routes * N;
        for (int i = 0; i < int(values.size()); ++i)
            if ((i >= partial_offset && i < partial_offset + written) ? !std::isfinite(values[i]) : !std::isnan(values[i])) {
                std::fprintf(stderr, "live slices %d wrote unexpected partial at %d\n", live_slices, i);
                std::exit(1);
            }
    }
    if (shape.splits > 1 && !forced.mt) {
        for (int slices = shape.splits / 2; slices; slices /= 2) {
            check(hipMemcpy(partials.ptr, unwritten.data(), unwritten.size() * sizeof(float), hipMemcpyHostToDevice));
            check(hipMemcpy(out.ptr, expected.data(), expected.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
            shape.splits = slices;
            check(launch(a, P, NT, false, nullptr, shape));
            equal("Split-K parity", out.read(), actual);
        }
    }
    std::vector<float> exps;
    if (P == 2) {
        Buffer<float> device_exp(std::vector<float>(65536, 0));
        hipLaunchKernelGGL(reference_exp, dim3(256), dim3(256), 0, nullptr, device_exp.ptr, a.limit);
        check(hipGetLastError());
        exps = device_exp.read();
    }
    std::vector<float> signed_reference;
    if (rdna3 && routes && !positive_splits) {
        std::vector<uint16_t> ha(xrows*K), hw(E*P*N*K);
        std::vector<int> er(routes), ar(routes);
        for (int pos = 0; pos < routes; ++pos) {
            int f = sorted[pos];
            er[pos] = ids[f];
            ar[pos] = a_mode == 0 ? f/top : a_mode == 1 ? pos : f;
        }
        for (size_t i = 0; i < ha.size(); ++i) {
            _Float16 v = fp4(x[i/2] >> (4*(i%2))) * fp8(as[i/16]);
            ha[i] = mode.bf16 ? bf[i] : __builtin_bit_cast(uint16_t, v);
        }
        for (size_t i = 0; i < hw.size(); ++i) {
            _Float16 v = fp4(decoded[i]) * fp8(ws[i/16]);
            hw[i] = mode.bf16 ? bf16(float(v)) : __builtin_bit_cast(uint16_t, v);
        }
        Buffer<uint16_t> ra(ha), rb(hw);
        Buffer<int> re(er), rr(ar);
        Buffer<float> ref(std::vector<float>(routes*P*N, NAN));
        const dim3 grid((N+15)/16, routes, P);
        if (mode.bf16)
            hipLaunchKernelGGL(reference_dots<true>, grid, dim3(32), 0, nullptr,
                               ra.ptr, rb.ptr, re.ptr, rr.ptr, kp.ptr, ref.ptr, N, G, P, shape.parts);
        else
            hipLaunchKernelGGL(reference_dots<false>, grid, dim3(32), 0, nullptr,
                               ra.ptr, rb.ptr, re.ptr, rr.ptr, kp.ptr, ref.ptr, N, G, P, shape.parts);
        check(hipGetLastError());
        signed_reference = ref.read();
    }
    for (int pos = 0; pos < routes; ++pos) {
        int flat = sorted[pos], e = ids[flat], m = a_mode == 0 ? flat / top : (a_mode == 1 ? pos : flat);
        for (int n = 0; n < N; ++n) {
            float v[2] = {};
            for (int p = 0; p < P; ++p) {
                float positive = 0, negative = 0;
                for (int k = 0; k < K; ++k) {
                    auto av = mode.bf16 ? f32(bf[m*K+k]) : fp4(x[(m*K+k)/2] >> (4*(k%2))) * fp8(as[m*G+k/16]);
                    auto wv = fp4(decoded[((e*P+p)*N+n)*K+k]) * fp8(ws[((e*P+p)*N+n)*G+k/16]);
                    float product = av * wv;
                    positive += std::max(product, 0.f);
                    negative += std::max(-product, 0.f);
                    v[p] += product;
                }
                if (!signed_reference.empty()) {
                    float reference = signed_reference[(pos*P+p)*N+n];
                    // Each of G instructions aligns 16 products and its accumulator,
                    // then rounds its output. One FP32 ulp at the absolute-sum
                    // exponent bounds each loss and each extra part addition.
                    // Same-sign fixture sums are exact.
                    float norm = positive + negative;
                    float bound = positive && negative
                        ? (K + 2 * G + shape.parts - 1) * std::ldexp(1.f, std::ilogb(norm) - 23) : 0.f;
                    if (!(std::abs(reference-v[p]) <= bound)) {
                        std::fprintf(stderr, "reference dot %g, scalar %g, bound %g\n", reference, v[p], bound);
                        std::exit(1);
                    }
                    v[p] = reference;
                }
                v[p] *= scales[e*P+p] / a.input_global;
            }
            if (P == 2) {
                float gate = std::min(f32(bf16(v[0])), a.limit);
                float up = std::clamp(f32(bf16(v[1])), -a.limit, a.limit);
                v[0] = (gate / (1.f + exps[bf16(v[0])])) * up;
            } else if (E > 1) v[0] *= weights[pos];
            expected[guard + (P == 2 ? pos : flat) * N + n] = bf16(v[0]);
        }
    }
    equal("WMMA output and canaries", actual, expected);
}

static void dense_mt4() {
    constexpr int n = 70, groups = 32;
    const int parts = canonical_parts(n, groups);
    for (int l : {10, 12, 14}) for (int nt : {1, 2}) {
        const void* kernel = kernel_for(l, GateUp, nt, 4, false, true);
        if (!kernel || kernel == kernel_for(l, GateUp, nt, 2, false, true)) {
            std::fprintf(stderr, "Missing distinct gate_up MT4 kernel at L=%d NT=%d\n", l, nt);
            std::exit(1);
        }
        for (int m : {1, 33, 63, 64, 65, 128}) for (int splits : {1, 2, 4}) {
            unsigned blocks = ((m + 63) / 64) * ((n + 63) / 64);
            LaunchShape shape{4, splits, parts, 0, 0, blocks, blocks};
            exercise(l, 1, 2, nt, m, 0, false, false, 2.117f, groups, n, 0, 0, 0, false, 0, 0, 0, {}, shape);
        }
    }
}

static void dense_gate_quant_mt4() {
    constexpr int n = 80, groups = 64;
    const int parts = canonical_parts(n, groups);
    for (int l : {10, 12, 14}) for (int nt : {1, 2})
        for (int m : {1, 33, 63, 64, 65, 128}) for (int splits : {1, 2, 4}) {
            unsigned blocks = ((m + 63) / 64) * ((n + 63) / 64);
            LaunchShape shape{4, splits, parts, 0, 0, blocks, blocks};
            int partial_offset = m == 65 && splits == 4;
            exercise(l, 1, 2, nt, m, 0, false, false, 2.125f, groups, n,
                     0, 0, partial_offset, false, 0, 0, 0, {1, splits}, shape);
        }
}

static void dense_persistent_parity() {
    constexpr int rows = 80, groups = 32;
    const int parts = canonical_parts(rows, groups);
    for (int window : {10, 12, 14}) for (int mt : {1, 2, 4}) for (int splits : {1, 2, 4}) {
        for (int items : {1, 2, 7}) {
            int routes = items * 16 * mt - 3;
            unsigned tiles = items * ((rows + 63) / 64);
            LaunchShape shape{mt, splits, parts, 0, 0, tiles, tiles};
            for (int p : {1, 2}) for (int nt = 1; nt <= p; ++nt) for (bool bf16 : {false, true})
                exercise(window, 1, p, nt, routes, 0, false, false, 2.117f, groups, rows,
                         0, 0, 0, false, 0, 0, 0, {}, shape, true, History::Compact, {0, bf16});
        }
    }
    std::printf("PASS dense and persistent Down, GateUp and GateQuant parity\n");
}

#include "rdna_sum_routes_cases.hpp"

static void sums() { sum_cases::all(); }

static void refuse_grid_overflow() {
    Buffer<int32_t> w(std::vector<int32_t>(16, 0)), perm({0}), rates({0, 1});
    Buffer<int16_t> seed(std::vector<int16_t>(16, 0));
    Buffer<int64_t> pos({0, 16});
    Buffer<uint8_t> tab(std::vector<uint8_t>(1024, 0)), out(std::vector<uint8_t>(64 * 16, 0xad));
    Params p{};
    p.words = w.ptr; p.kperm = perm.ptr; p.rate_offsets = rates.ptr; p.seeds = seed.ptr; p.expert_offsets = pos.ptr;
    p.tables = tab.ptr; p.dump = out.ptr;
    p.experts = p.table_experts = p.top_k = p.groups = 1; p.rows = 64; p.window = 10;
    constexpr unsigned max_blocks = UINT32_MAX / 128u;
    auto expect_invalid = [&](const char* label, LaunchShape bad) {
        auto status = launch(p, 1, 1, true, nullptr, bad);
        if (status != hipErrorInvalidConfiguration) {
            if (status == hipSuccess) (void)hipDeviceSynchronize();
            std::fprintf(stderr, "FAIL %s: got %s expected hipErrorInvalidConfiguration\n",
                         label, hipGetErrorName(status));
            std::exit(1);
        }
    };
    expect_invalid("a4_blocks_wrap_1", {1, 1, 1, 128, 32, 1, max_blocks + 2});
    expect_invalid("a4_blocks_wrap_0", {1, 1, 1, 128, 32, 1, max_blocks + 1});
    expect_invalid("a4_blocks_zero", {1, 1, 1, 128, 32, 1, 0});
    expect_invalid("a4_dump_parts_gt_1", {1, 1, 2, 128, 32, 1, 1});

    // Fail-closed canonical parts & carry alignment validation on compute launches.
    Buffer<uint8_t> ax(std::vector<uint8_t>(8 * 32, 0)), as(std::vector<uint8_t>(32, 0x38));
    Buffer<uint8_t> sp(std::vector<uint8_t>(32 * 32, 0)), sl(std::vector<uint8_t>(16, 0x38));
    Buffer<float> wg({1.f}), carry(std::vector<float>(8 * 128 + 4, 0.f));
    Buffer<uint16_t> cout(std::vector<uint16_t>(64, 0xdead));
    Params cp = p;
    cp.dump = nullptr; cp.x = ax.ptr; cp.a_scale = as.ptr; cp.scale_plane = sp.ptr; cp.scale_lut = sl.ptr;
    cp.weight_global = wg.ptr; cp.input_global = 1.f; cp.out = cout.ptr;
    cp.groups = 32; cp.routes = 1;
    // canonical_parts(64, 32) == 4.
    auto expect_compute = [&](const char* label, Params pc, LaunchShape sc, hipError_t want) {
        auto status = launch(pc, 1, 1, false, nullptr, sc);
        if (status != want) {
            if (status == hipSuccess) (void)hipDeviceSynchronize();
            std::fprintf(stderr, "FAIL %s: got %s expected %s\n",
                         label, hipGetErrorName(status), hipGetErrorName(want));
            std::exit(1);
        }
    };
    cp.carry = carry.ptr;
    expect_compute("a4_noncanonical_parts", cp, {1, 1, 2, 128, 32, 1, 1}, hipErrorInvalidConfiguration);
    expect_compute("a4_splits_gt_parts", cp, {1, 8, 4, 128, 32, 1, 1}, hipErrorInvalidConfiguration);
    cp.carry = nullptr;
    expect_compute("a4_missing_carry", cp, {1, 1, 4, 128, 32, 1, 1}, hipErrorInvalidValue);
    cp.carry = carry.ptr + 1;
    expect_compute("a4_misaligned_carry", cp, {1, 1, 4, 128, 32, 1, 1}, hipErrorInvalidValue);
}

static void empty_launch_contract() {
    uint8_t dummy_u8 = 0;
    uint16_t dummy_u16 = 0;
    int dummy_i32 = 0;
    float dummy_f32 = 0.f;
    auto expect = [&](const char* label, Params p, int proj, int tables, bool dump,
                      LaunchShape shape, QuantOutput q, TokenOutput t, hipError_t want) {
        auto status = launch(p, proj, tables, dump, nullptr, shape, q, t);
        if (status != want) {
            if (status == hipSuccess) (void)hipDeviceSynchronize();
            std::fprintf(stderr, "FAIL %s: got %s expected %s\n",
                         label, hipGetErrorName(status), hipGetErrorName(want));
            std::exit(1);
        }
    };
    const LaunchShape empty_single{1, 1, 1, 128, 32, 0, 0};
    const LaunchShape empty_split{1, 4, 4, 128, 32, 0, 0};
    const LaunchShape nonempty_single{1, 1, 1, 128, 32, 1, 1};
    const LaunchShape nonempty_split{1, 4, 4, 128, 32, 1, 1};

    Params qbase{};
    qbase.rows = 64; qbase.groups = 8; qbase.window = 10; qbase.experts = qbase.table_experts = 1;
    qbase.top_k = 1; qbase.routes = 0;
    // Zero-tile GateQuant with non-null zero-row slice on one buffer and null sibling must succeed.
    expect("empty_quant_codes_only", qbase, 2, 1, false, empty_single, {&dummy_u8, nullptr, 1.f}, {}, hipSuccess);
    expect("empty_quant_scales_only", qbase, 2, 1, false, empty_single, {nullptr, &dummy_u8, 1.f}, {}, hipSuccess);
    // Route-independent GateQuant invariants still fail closed on empty tiles.
    expect("empty_quant_bad_global", qbase, 2, 1, false, empty_single, {&dummy_u8, nullptr, NAN}, {}, hipErrorInvalidValue);
    expect("empty_quant_bad_proj", qbase, 1, 1, false, empty_single, {&dummy_u8, nullptr, 1.f}, {}, hipErrorInvalidValue);
    expect("empty_quant_bad_rows", [&] { auto p = qbase; p.rows = 66; return p; }(), 2, 1, false, empty_single,
           {&dummy_u8, nullptr, 1.f}, {}, hipErrorInvalidValue);
    expect("empty_quant_bad_tables", qbase, 2, 3, false, empty_single, {&dummy_u8, nullptr, 1.f}, {}, hipErrorInvalidValue);
    expect("empty_quant_dump", qbase, 2, 1, true, empty_single, {&dummy_u8, nullptr, 1.f}, {}, hipErrorInvalidValue);
    expect("empty_quant_token_conflict", qbase, 2, 1, false, empty_single, {&dummy_u8, nullptr, 1.f},
           {&dummy_u16, nullptr, nullptr}, hipErrorInvalidValue);
    // Nonempty GateQuant still refuses missing codes or scales.
    expect("nonempty_quant_missing_scales", [&] { auto p = qbase; p.routes = 1; return p; }(), 2, 1, false,
           nonempty_single, {&dummy_u8, nullptr, 1.f}, {}, hipErrorInvalidValue);
    expect("nonempty_quant_missing_codes", [&] { auto p = qbase; p.routes = 1; return p; }(), 2, 1, false,
           nonempty_single, {nullptr, &dummy_u8, 1.f}, {}, hipErrorInvalidValue);

    Params tbase{};
    tbase.rows = 64; tbase.groups = 32; tbase.window = 10; tbase.experts = tbase.table_experts = 2;
    tbase.prefix = &dummy_i32; tbase.top_k = 2; tbase.routes = 0;
    // Zero-tile routed token-sum (single-slice and split-K) with non-null sliced output and null
    // route-dependent pointers must succeed.
    expect("empty_token_sum_single_slice", tbase, 1, 1, false, empty_single, {}, {&dummy_u16, nullptr, nullptr}, hipSuccess);
    expect("empty_token_sum_split_k", tbase, 1, 1, false, empty_split, {}, {&dummy_u16, nullptr, nullptr}, hipSuccess);
    // Route-independent token-sum invariants still fail closed on empty tiles.
    expect("empty_token_sum_dense", [&] { auto p = tbase; p.prefix = nullptr; p.top_k = 1; return p; }(),
           1, 1, false, empty_single, {}, {&dummy_u16, nullptr, nullptr}, hipErrorInvalidValue);
    expect("empty_token_sum_bad_proj", tbase, 2, 1, false, empty_single, {}, {&dummy_u16, nullptr, nullptr}, hipErrorInvalidValue);
    expect("empty_token_sum_bad_tables", tbase, 1, 2, false, empty_single, {}, {&dummy_u16, nullptr, nullptr}, hipErrorInvalidValue);
    expect("empty_token_sum_bad_topk", [&] { auto p = tbase; p.top_k = 0; return p; }(),
           1, 1, false, empty_single, {}, {&dummy_u16, nullptr, nullptr}, hipErrorInvalidValue);
    expect("empty_token_sum_neg_routes", [&] { auto p = tbase; p.routes = -2; return p; }(),
           1, 1, false, empty_single, {}, {&dummy_u16, nullptr, nullptr}, hipErrorInvalidValue);
    expect("empty_token_sum_unaligned_routes", [&] { auto p = tbase; p.routes = 3; return p; }(),
           1, 1, false, empty_single, {}, {&dummy_u16, nullptr, nullptr}, hipErrorInvalidValue);
    expect("empty_token_sum_dump", tbase, 1, 1, true, empty_single, {}, {&dummy_u16, nullptr, nullptr}, hipErrorInvalidValue);
    // Nonempty token-sum still refuses every missing route-dependent pointer.
    Params tlive = tbase;
    tlive.routes = 2;
    tlive.offsets = &dummy_i32; tlive.sorted = &dummy_i32; tlive.route_weight = &dummy_f32; tlive.out = &dummy_u16;
    expect("nonempty_token_missing_offsets", [&] { auto p = tlive; p.offsets = nullptr; return p; }(),
           1, 1, false, nonempty_single, {}, {&dummy_u16, nullptr, nullptr}, hipErrorInvalidValue);
    expect("nonempty_token_missing_sorted", [&] { auto p = tlive; p.sorted = nullptr; return p; }(),
           1, 1, false, nonempty_single, {}, {&dummy_u16, nullptr, nullptr}, hipErrorInvalidValue);
    expect("nonempty_token_missing_rw", [&] { auto p = tlive; p.route_weight = nullptr; return p; }(),
           1, 1, false, nonempty_single, {}, {&dummy_u16, nullptr, nullptr}, hipErrorInvalidValue);
    expect("nonempty_token_missing_out", [&] { auto p = tlive; p.out = nullptr; return p; }(),
           1, 1, false, nonempty_single, {}, {&dummy_u16, nullptr, nullptr}, hipErrorInvalidValue);
    expect("nonempty_token_missing_inverse", tlive, 1, 1, false, nonempty_split, {},
           {&dummy_u16, nullptr, nullptr}, hipErrorInvalidValue);
}

// Verify deterministic per-layer Split-K order on non-associative W4A4 FP32 cancellation
// across parts = 4 (N = 4096, G = 256, M in {2, 16, 64, 128}, dense_kernel and persistent kernel)
// and parts = 32 (N = 64, G = 256, splits in {32, 16, 8, 4, 2, 1} across Down, GateUp, GateQuant,
// and DownPartials / routed_down_sum including live collapse to 1).
static void exercise_deterministic_split_order() {
    constexpr int L = 12, N = 4096, G = 256, K = 16 * G, T = N / 64;
    if (canonical_parts(N, G) != 4) {
        std::fprintf(stderr, "expected canonical_parts(4096, 256) == 4, got %d\n", canonical_parts(N, G));
        std::exit(1);
    }
    std::vector<int32_t> perm(G), sums(G + 1);
    std::iota(perm.begin(), perm.end(), 0);
    for (int g = 0; g <= G; ++g) sums[g] = 4 * g;
    const int stride = sums.back() * 16;
    std::vector<int32_t> words(size_t(T) * stride, 0);
    std::vector<int16_t> seeds(size_t(T) * G * 16, 0);
    // Every weight nibble decodes to +4.0 (0x66). scale_lut[0]=1.0 (0x38), scale_lut[1]=256.0 (0x78).
    // Groups {0, 128, 192} use scale_lut[1] -> w=+1024.0; all other groups use scale_lut[0] -> w=+4.0.
    std::vector<uint8_t> table(1 << L, 0x66);
    std::vector<uint8_t> scale_lut(16, 0x38);
    scale_lut[1] = 0x78;
    std::vector<uint8_t> scale_plane(size_t(T) * G * 32, 0x00);
    for (int t = 0; t < T; ++t)
        for (int g : {0, 128, 192})
            std::fill_n(scale_plane.data() + (size_t(t) * G + g) * 32, 32, uint8_t(0x11));

    // Exact power-of-2 FP16/FP32 cancellation rows (16 * 1024 * 1024 = 2^24, ULP = 2.0, half-ULP = 1.0):
    //   Row A: P0=+2^24 (g=0), P1=+32.0 (64 x 0.125 * 4.0 in g=64..127), P2=0, P3=-2^24 (g=192).
    //     4-part binary tree -> +32.0; 2-part or 1-part chain -> 0.0.
    //   Row B: P0=+0.5 (g=1 col 0: 0.125 * 4.0), P1=0, P2=+2^24 (g=128), P3=-2^24 (g=192).
    //     Balanced binary tree -> +0.5; left-fold or 1-part -> 0.0.
    std::vector<uint8_t> row_a_x(K / 2, 0), row_a_s(G, 0x38);
    std::vector<uint8_t> row_b_x(K / 2, 0), row_b_s(G, 0x38);
    std::fill_n(row_a_x.data() + 0 * 8, 8, uint8_t(0x66));
    row_a_s[0] = 0x78;
    for (int g = 64; g < 128; ++g) { row_a_x[g * 8] = 0x01; row_a_s[g] = 0x28; }
    std::fill_n(row_a_x.data() + 192 * 8, 8, uint8_t(0xee));
    row_a_s[192] = 0x78;
    row_b_x[1 * 8] = 0x01;
    row_b_s[1] = 0x28;
    std::fill_n(row_b_x.data() + 128 * 8, 8, uint8_t(0x66));
    row_b_s[128] = 0x78;
    std::fill_n(row_b_x.data() + 192 * 8, 8, uint8_t(0xee));
    row_b_s[192] = 0x78;

    auto tree_ref = [&](const std::vector<uint8_t>& rx, const std::vector<uint8_t>& rs) {
        float psum[4]{};
        for (int part = 0; part < 4; ++part) {
            float acc = 0.f;
            for (int g = (G * part) / 4; g < (G * (part + 1)) / 4; ++g) {
                float wv = (g == 0 || g == 128 || g == 192) ? 1024.f : 4.f;
                float asv = fp8(rs[g]);
                for (int c = 0; c < 16; ++c) {
                    unsigned nib = (rx[g * 8 + c / 2] >> (4 * (c % 2))) & 15u;
                    acc += (fp4(nib) * asv) * wv;
                }
            }
            psum[part] = acc;
        }
        return bf16((psum[0] + psum[1]) + (psum[2] + psum[3]));
    };
    const uint16_t want_a = tree_ref(row_a_x, row_a_s), want_b = tree_ref(row_b_x, row_b_s);
    if (want_a != bf16(32.f) || want_b != bf16(0.5f)) {
        std::fprintf(stderr, "unexpected a4 oracle want_a=%#x want_b=%#x\n", want_a, want_b);
        std::exit(1);
    }

    Buffer<int32_t> w(words), kp(perm), rs(sums);
    Buffer<int64_t> eo({0, int64_t(words.size())});
    Buffer<int16_t> sd(seeds);
    Buffer<uint8_t> tab(table), sp(scale_plane), sl(scale_lut);
    Buffer<float> wg({1.f});
    std::vector<uint16_t> ref_a_out, ref_b_out;

    int device;
    check(hipGetDevice(&device));
    for (int M : {2, 16, 64, 128}) {
        std::vector<uint8_t> x(size_t(M) * (K / 2)), as(size_t(M) * G);
        for (int r = 0; r < M; ++r) {
            std::memcpy(x.data() + size_t(r) * (K / 2), (r & 1) ? row_b_x.data() : row_a_x.data(), K / 2);
            std::memcpy(as.data() + size_t(r) * G, (r & 1) ? row_b_s.data() : row_a_s.data(), G);
        }
        Buffer<uint8_t> ax(x), axs(as);
        LaunchShape shape;
        check(device_shape(device, L, 1, N, M, 1, 1, G, 0, false, shape));
        if (shape.parts != 4) { std::fprintf(stderr, "a4 M=%d parts=%d != 4\n", M, shape.parts); std::exit(1); }
        for (bool force_persistent : {false, true}) {
            for (int forced_splits : {4, 2, 1}) {
                auto s = shape;
                s.splits = forced_splits;
                if (force_persistent) s.blocks = 1;
                int cplanes = carry_planes_folded(s.parts, s.splits, false);
                Buffer<float> partials(std::vector<float>(s.splits > 1 ? size_t(s.splits) * M * N : 0, NAN));
                Buffer<float> carry(std::vector<float>(cplanes ? size_t(cplanes) * s.blocks * s.mt * 8 * launch_threads : 0, NAN));
                Buffer<uint16_t> out(std::vector<uint16_t>(size_t(M) * N, 0xdead));
                Params a{};
                a.words = w.ptr; a.expert_offsets = eo.ptr; a.kperm = kp.ptr; a.rate_offsets = rs.ptr;
                a.seeds = sd.ptr; a.tables = tab.ptr; a.scale_plane = sp.ptr; a.scale_lut = sl.ptr;
                a.weight_global = wg.ptr; a.input_global = 1.f; a.x = ax.ptr; a.a_scale = axs.ptr;
                a.out = out.ptr; a.partials = s.splits > 1 ? partials.ptr : nullptr;
                a.carry = cplanes ? carry.ptr : nullptr;
                a.experts = a.table_experts = a.top_k = 1; a.rows = N; a.groups = G; a.window = L; a.routes = M;
                check(launch(a, 1, 1, false, nullptr, s));
                auto got = out.read();
                std::vector<uint16_t> row0(got.begin(), got.begin() + N);
                std::vector<uint16_t> row1(got.begin() + N, got.begin() + 2 * N);
                if (ref_a_out.empty()) { ref_a_out = row0; ref_b_out = row1; }
                else {
                    equal("a4 deterministic split order row A", row0, ref_a_out);
                    equal("a4 deterministic split order row B", row1, ref_b_out);
                }
                if (!rdna3) {
                    equal("a4 binary tree oracle row A", row0, std::vector<uint16_t>(N, want_a));
                    equal("a4 binary tree oracle row B", row1, std::vector<uint16_t>(N, want_b));
                }
            }
        }
    }

    // Maximum canonical partition count (parts = 32: N = 64, G = 256) across all six slice
    // counts (32, 16, 8, 4, 2, 1) and all four operations: Down, GateUp, GateQuant, and
    // DownPartials / routed_down_sum (including live collapse from planned 32 down to 1).
    constexpr int N32 = 64, G32 = 256, K32 = 16 * G32, T32 = N32 / 64;
    if (canonical_parts(N32, G32) != 32) {
        std::fprintf(stderr, "expected canonical_parts(64, 256) == 32, got %d\n", canonical_parts(N32, G32));
        std::exit(1);
    }
    // Every weight decodes to +4.0 * 256.0 = +1024.0:
    //   P0 = +2^25 (g=0,1), P31 = -2^25 (g=248,249), P16..P19 = +1.0 each (0.5 * 2^-9 * 1024).
    //   2^25 has ULP = 4.0 (half-ULP = 2.0), so balanced tree -> +4.0; left-fold / non-tree -> 0.0.
    std::vector<uint8_t> x32(K32 / 2, 0), s32(G32, 0x38);
    for (int g : {0, 1}) { std::fill_n(x32.data() + g * 8, 8, uint8_t(0x66)); s32[g] = 0x78; }
    for (int g : {248, 249}) { std::fill_n(x32.data() + g * 8, 8, uint8_t(0xee)); s32[g] = 0x78; }
    for (int g : {128, 136, 144, 152}) { x32[g * 8] = 0x01; s32[g] = 0x01; }
    auto tree32_ref = [&]() {
        float lvl[32]{};
        for (int part = 0; part < 32; ++part) {
            float acc = 0.f;
            for (int g = part * 8; g < (part + 1) * 8; ++g) {
                float asv = fp8(s32[g]);
                for (int c = 0; c < 16; ++c) {
                    unsigned nib = (x32[g * 8 + c / 2] >> (4 * (c % 2))) & 15u;
                    acc += (fp4(nib) * asv) * 1024.f;
                }
            }
            lvl[part] = acc;
        }
        for (int n = 32; n > 1; n >>= 1)
            for (int i = 0; i < n / 2; ++i) lvl[i] = lvl[2 * i] + lvl[2 * i + 1];
        return lvl[0];
    };
    const float ref32 = tree32_ref();
    if (ref32 != 4.f) {
        std::fprintf(stderr, "unexpected a4 32-part oracle %g\n", ref32);
        std::exit(1);
    }
    Buffer<uint8_t> ax32(x32), as32(s32);
    for (int proj : {1, 2}) {
        std::vector<int32_t> words32(size_t(T32) * proj * stride, 0);
        std::vector<int16_t> seeds32(size_t(T32) * proj * G32 * 16, 0);
        std::vector<uint8_t> sp32(size_t(T32) * proj * G32 * 32, 0x11);
        std::vector<uint8_t> sl32(size_t(proj) * 16, 0x78);
        std::vector<float> wg32(proj, 1.f);
        Buffer<int32_t> w32(words32);
        Buffer<int64_t> eo32({0, int64_t(words32.size())});
        Buffer<int16_t> sd32(seeds32);
        Buffer<uint8_t> dsp32(sp32), dsl32(sl32);
        Buffer<float> dwg32(wg32);
        LaunchShape shape;
        check(device_shape(device, L, 1, N32, 1, 1, proj, G32, 0, false, shape));
        if (shape.parts != 32) {
            std::fprintf(stderr, "a4 parts32 P=%d got parts=%d\n", proj, shape.parts);
            std::exit(1);
        }
        std::vector<uint16_t> ref_bf16;
        std::vector<uint8_t> ref_qcodes, ref_qscales;
        for (int forced_splits : {32, 16, 8, 4, 2, 1}) {
            auto s = shape;
            s.splits = forced_splits;
            int cplanes = carry_planes_folded(s.parts, s.splits, false);
            Buffer<float> partials(std::vector<float>(s.splits > 1 ? size_t(s.splits) * proj * N32 : 0, NAN));
            Buffer<float> carry(std::vector<float>(cplanes ? size_t(cplanes) * s.blocks * proj * s.mt * 8 * launch_threads : 0, NAN));
            Buffer<uint16_t> out(std::vector<uint16_t>(N32, 0xdead));
            Params a{};
            a.words = w32.ptr; a.expert_offsets = eo32.ptr; a.kperm = kp.ptr; a.rate_offsets = rs.ptr;
            a.seeds = sd32.ptr; a.tables = tab.ptr; a.scale_plane = dsp32.ptr; a.scale_lut = dsl32.ptr;
            a.weight_global = dwg32.ptr; a.input_global = 1.f; a.limit = INFINITY;
            a.x = ax32.ptr; a.a_scale = as32.ptr; a.out = out.ptr;
            a.partials = s.splits > 1 ? partials.ptr : nullptr;
            a.carry = cplanes ? carry.ptr : nullptr;
            a.experts = a.table_experts = a.top_k = 1;
            a.rows = N32; a.groups = G32; a.window = L; a.routes = 1;
            check(launch(a, proj, 1, false, nullptr, s));
            auto got = out.read();
            if (ref_bf16.empty()) ref_bf16 = got;
            else equal("a4 deterministic 32-part split order", got, ref_bf16);
            if (!rdna3 && proj == 1) {
                equal("a4 32-part Down oracle", got, std::vector<uint16_t>(N32, bf16(ref32)));
            }
            if (proj == 2) {
                Buffer<uint8_t> qc(std::vector<uint8_t>(N32 / 2, 0xd3)), qs(std::vector<uint8_t>(N32 / 16, 0xa5));
                a.out = nullptr;
                check(launch(a, 2, 1, false, nullptr, s, {qc.ptr, qs.ptr, 1.f}));
                auto gc = qc.read(), gs = qs.read();
                if (ref_qcodes.empty()) { ref_qcodes = gc; ref_qscales = gs; }
                else {
                    equal("a4 deterministic 32-part GateQuant codes", gc, ref_qcodes);
                    equal("a4 deterministic 32-part GateQuant scales", gs, ref_qscales);
                }
            }
        }
        // Routed DownPartials / reduce_splits_token_sum across planned splits {32, 16, 8, 4, 2, 1}
        // plus forced live collapse (planned = 32, split_capacity = 1 -> live = 1).
        if (proj == 1) {
            Buffer<int> roff({0, 1}), rsort({0}), rpre({0, 1}), rinv({-1});
            Buffer<float> rrw({1.f});
            LaunchShape rshape;
            check(device_shape(device, L, 1, N32, 1, 1, 1, G32, 16, false, rshape));
            for (int forced_splits : {32, 16, 8, 4, 2, 1}) {
                for (bool collapse_to_1 : {false, true}) {
                    if (collapse_to_1 && forced_splits != 32) continue;
                    auto s = rshape;
                    s.splits = forced_splits;
                    if (collapse_to_1) s.split_capacity = 1;
                    int cplanes = carry_planes_folded(s.parts, s.splits, true);
                    Buffer<float> partials(std::vector<float>(s.splits > 1 ? size_t(s.splits) * N32 : 0, NAN));
                    Buffer<float> carry(std::vector<float>(cplanes ? size_t(cplanes) * s.blocks * s.mt * 8 * launch_threads : 0, NAN));
                    Buffer<uint16_t> scratch(std::vector<uint16_t>(s.splits == 1 ? N32 : 0, 0x7fff));
                    Buffer<uint16_t> tok_out(std::vector<uint16_t>(N32, 0xdead));
                    Params a{};
                    a.words = w32.ptr; a.expert_offsets = eo32.ptr; a.kperm = kp.ptr; a.rate_offsets = rs.ptr;
                    a.seeds = sd32.ptr; a.tables = tab.ptr; a.scale_plane = dsp32.ptr; a.scale_lut = dsl32.ptr;
                    a.weight_global = dwg32.ptr; a.input_global = 1.f; a.route_weight = rrw.ptr;
                    a.offsets = roff.ptr; a.sorted = rsort.ptr; a.prefix = rpre.ptr;
                    a.x = ax32.ptr; a.a_scale = as32.ptr;
                    a.out = s.splits == 1 ? scratch.ptr : nullptr;
                    a.partials = s.splits > 1 ? partials.ptr : nullptr;
                    a.carry = cplanes ? carry.ptr : nullptr;
                    a.experts = a.table_experts = a.top_k = 1; a.a_row_mode = 1;
                    a.rows = N32; a.groups = G32; a.window = L; a.routes = 1;
                    check(launch(a, 1, 1, false, nullptr, s, {}, {tok_out.ptr, nullptr, s.splits > 1 ? rinv.ptr : nullptr}));
                    equal("a4 deterministic 32-part DownPartials token_sum", tok_out.read(), ref_bf16);
                }
            }
        }
    }
}

int main() {
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    device_wgps = prop.multiProcessorCount;
    std::printf("device=%s wave=%d wgps=%d\n", prop.gcnArchName, prop.warpSize, device_wgps);
    auto arch = std::string(prop.gcnArchName).substr(0, 7);
    rdna3 = arch == "gfx1151";
    if ((!rdna3 && arch != "gfx1201") || prop.warpSize != 32) return 1;
    check_scale_decode();
    for (int L : {10, 12, 14}) for (int M : {64, 128}) {
        LaunchShape s;
        check(device_shape(0, L, 1, 4096, M, 1, 1, 256, 0, false, s));
        std::printf("dense N=K=4096 L=%d M=%d BM=%d SK=%d blocks=%u scale_table=%d\n", L, M, 16*s.mt, s.splits, s.blocks, int(has_scale_table(L, 1, s.mt, false)));
    }
    for (int L : {10, 11, 12, 13, 14}) for (int P : {1, 2})
        for (int tables = 1; tables <= P; ++tables) exercise(L, 4, P, tables, 0, 0, true);
    // Gather every window and rate at a partial last tile and at the LFM2.5 vocabulary.
    for (int L : {10, 11, 12, 13, 14}) for (int N : {130, 134})
        exercise(L, 1, 1, 1, 0, 0, true, false, INFINITY, 8, N);
    exercise(14, 1, 1, 1, 0, 0, true, false, INFINITY, 8, 128000);
    for (int l : {10, 11, 12, 13, 14}) {
        for (auto history : {History::Compact, History::Sliced, History::Identity, History::HighBits}) {
            auto check_history = [&](int e, int p, bool dump) {
                exercise(l, e, p, p, dump ? 0 : 5, 0, dump, false, INFINITY, 8, 134,
                         0, 0, 0, false, 0, 0, 0, {}, {}, false, history);
            };
            check_history(1, 1, true);  // DUMP and gather
            check_history(1, 1, false);
            check_history(4, 2, false);
        }
    }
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
    for (int p : {1, 2}) exercise(14, 4, p, p, 65, p == 1, false, false, INFINITY, 64, 132);
    // Routed routes <= bm Split-K and real device_shape live collapse (L=14 NT=2: 4->1 gfx1151, 8->2 gfx1201).
    exercise(12, 4, 2, 2, 5, 0, false, false, INFINITY, 64, 1024);
    exercise(14, 4, 2, 2, 5, 0, false, false, INFINITY, 64, 1024, 0, 0, 0, true, 0, rdna3 ? 4 : 8, rdna3 ? 1 : 2);
    // L-3: Live routed routes > bm (routes=21 > bm=16) Split-K: upper-bound planning via bpw_override
    // (skipping device_shape to pin capacity = 120/128) plus live device collapse (planned=4 -> live=2).
    for (int p : {1, 2}) exercise(12, 4, p, p, 7, p == 1, false, false, INFINITY, 128, 256);
    exercise(12, 4, 2, 2, 7, 0, false, false, INFINITY, 128, 1024, 0, 0, 0, true, rdna3 ? 6 : 4, 4, 2);
    for (int live : {1, 2}) exercise(12, 4, 2, 2, 2, 0, false, false, INFINITY, 32, 256, live);
    for (int p : {1, 2}) {
        exercise(12, 1, p, 1, 4, 0, false, true, INFINITY, 32, 132);
        exercise(12, 1, p, 1, 4, 0, false, true, INFINITY, 32, 132, 0, 1);
        exercise(12, 1, p, 1, 4, 0, false, true, INFINITY, 32, 132, 0, 4, 1);
    }
    for (int shift : {0, 1, 2, 3, 4}) {
        auto run = [=](int e, int p, int nt, bool dump, bool bf16, Fusion fusion = {}) {
            exercise(14, e, p, nt, dump ? 0 : 7, e > 1 && p == 1, dump, false, 2.117f,
                     fusion.top ? 64 : (shift > 2 ? 32 : 8), 134, 0, 0, 0, false, 0, 0, 0, fusion, {}, false,
                     History::Compact, {shift, bf16, e > 1});
        };
        run(1, 1, 1, true, false);
        run(4, 2, 2, true, false);
        for (bool bf16 : {false, true}) {
            for (int e : {1, 4}) for (int p : {1, 2}) for (int nt = 1; nt <= p; ++nt)
                run(e, p, nt, false, bf16);
            for (int splits : {1, 2}) run(4, 1, 1, false, bf16, {3, splits});
        }
    }
    dense_mt4();
    dense_gate_quant_mt4();
    dense_persistent_parity();
    sums();
    refuse_grid_overflow();
    empty_launch_contract();
    exercise_deterministic_split_order();
    for (int L : {10, 12, 14}) for (int planned : {1, 4}) {
        for (int m : {8, 33}) for (int e : {1, 4}) {
            for (int live = e == 1 ? planned : 1; live <= planned; live *= 2)
                exercise(L, e, 2, m == 8 ? 2 : 1, m, 0, false, false, m == 8 ? 2.125f : INFINITY,
                         64, m == 8 ? 80 : 144, e == 4 && planned > 1 ? live : 0,
                         0, m == 8 && L == 14 ? 1 : 0, false, 0, 0, 0, {e == 1 ? 1 : 2, planned});
        }
        for (int top : {1, 2, 4}) for (int live = 1; live <= planned; live *= 2) {
            exercise(L, 4, 1, 1, 5, 1, false, false, INFINITY, 64, top == 1 ? 78 : 80,
                     planned == 1 ? 0 : live, 0, 0, false, 0, 0, 0, {top, planned});
        }
    }
    for (int m : {22, 65}) for (int live : {1, 2, 4}) {
        // routes = 66 (> 16*4 -> bm=32, MT=2) and 195 (> 32*4 -> bm=64, MT=4, multi-tile/multi-warp inverse map).
        exercise(12, 4, 1, 1, m, 1, false, false, INFINITY, 64, m == 22 ? 78 : 80,
                 live, 0, 0, false, 0, 0, 0, {3, 4});
    }
    std::printf("PASS %zu E2M1 nibbles and BF16 outputs\n", comparisons);
}

#endif
