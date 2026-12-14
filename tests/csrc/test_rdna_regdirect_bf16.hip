#include "rdna_regdirect_bf16.cuh"
#include "rdna_wmma_bounds.h"

#include <cassert>

static int host_live_splits(int experts, const int* prefix, int tiles,
                            const tessera::rdna::SplitCostSpec& spec) {
    if (!prefix || spec.max_splits == 1) return spec.max_splits;
    return tessera::rdna::choose_splits<true>(int64_t(prefix[experts]) * tiles, spec);
}

#ifndef __HIPCC__
#include <cstdio>
#include <initializer_list>

int main() {
    using namespace tessera::rdna::regdirect_bf16;
    int failures = 0;
    auto check_eq = [&](const char* label, int64_t got, int64_t want) {
        if (got != want) {
            std::fprintf(stderr, "FAIL %s: got %lld expected %lld\n",
                         label, static_cast<long long>(got), static_cast<long long>(want));
            ++failures;
        }
    };

    // Independent oracle checks for BF16 table LDS budgets and WGP occupancy (Rule 3).
    static_assert(table_bytes(10, 1) == 2048 && table_bytes(12, 1) == 8192 && table_bytes(12, 2) == 16384);
    static_assert(table_bytes(13, 1) == 16384 && table_bytes(14, 1) == 32768 && table_bytes(14, 2) == 65536);
    static_assert(blocks_per_wgp(16, 65536, table_bytes(10, 1)) == 16);
    static_assert(blocks_per_wgp(16, 65536, table_bytes(12, 1)) == 16);
    static_assert(blocks_per_wgp(16, 65536, table_bytes(12, 2)) == 8);
    static_assert(blocks_per_wgp(16, 65536, table_bytes(13, 1)) == 8);
    static_assert(blocks_per_wgp(16, 65536, table_bytes(14, 1)) == 4);
    static_assert(blocks_per_wgp(16, 65536, table_bytes(14, 2)) == 2);
    static_assert(blocks_per_wgp(3, 65536, table_bytes(14, 1)) == 3);
    static_assert(resident_workgroups(16, 32, 65536, 12, 1) == 512);
    static_assert(resident_workgroups(16, 32, 65536, 14, 1) == 128);
    static_assert(resident_workgroups(16, 20, 65536, 14, 2) == 40);
    static_assert(resident_workgroups(16, 0, 65536, 12, 1) == 0);
    static_assert(resident_workgroups(0, 32, 65536, 12, 1) == 0);
    static_assert(resident_workgroups(16, 32, 0, 12, 1) == 0);
    static_assert(reducer_vec_width(64, 16, 16) == 4);
    static_assert(reducer_vec_width(64, 8, 32) == 4);
    static_assert(reducer_vec_width(66, 16, 16) == 1);
    static_assert(reducer_vec_width(64, 4, 16) == 1);
    static_assert(reducer_vec_width(64, 16, 8) == 1);
    static_assert(reducer_vec_width(64, 16, 4) == 1);
    static_assert(canonical_parts(4096, 256) == 4 && canonical_parts(1408, 256) == 8);
    static_assert(canonical_parts(64, 256) == 32 && canonical_parts(16384, 32) == 1);
    static_assert(carry_planes_folded(1, 1, false) == 0 && carry_planes_folded(4, 4, false) == 0);
    static_assert(carry_planes_folded(4, 2, false) == 2 && carry_planes_folded(4, 1, false) == 2);
    static_assert(carry_planes_folded(4, 4, true) == 8 && carry_planes_folded(4, 2, true) == 4);
    static_assert(carry_planes_folded(32, 16, true) == 80 && carry_planes_folded(32, 1, false) == 5);
    static_assert(carry_planes_folded(0, 1, false) == 0 && carry_planes_folded(4, 8, true) == 0);

    auto cap12 = [](int alu, int l, int nt) { return resident_workgroups(alu, 32, 65536, l, nt); };
    auto cap11 = [](int alu, int l, int nt) { return resident_workgroups(alu, 20, 65536, l, nt); };

    // Silicon-derived Split-K pins (capacities derived via resident_workgroups -> blocks_per_wgp).
    auto gu12 = launch_shape(1408, 64, 1, 2, 256, 0, false, cap12(8, 12, 1), 32, table_bytes(12, 1), false);
    check_eq("bf16_gfx1201_gu_L12_NT1_M64.splits", gu12.splits, 4);
    check_eq("bf16_gfx1201_gu_L12_NT1_M64.parts", gu12.parts, 8);
    check_eq("bf16_gfx1201_gu_L12_NT2_M64",
             launch_shape(1408, 64, 1, 2, 256, 0, false, cap12(8, 12, 2), 32, table_bytes(12, 2), false).splits, 4);
    check_eq("bf16_gfx1201_gu_L14_M64",
             launch_shape(1408, 64, 1, 2, 256, 0, false, cap12(8, 14, 1), 32, table_bytes(14, 1), false).splits, 2);
    auto dn12 = launch_shape(4096, 64, 1, 1, 88, 0, false, cap12(8, 12, 1), 32, table_bytes(12, 1), false);
    check_eq("bf16_gfx1201_dn_L12_M64.splits", dn12.splits, 1);
    check_eq("bf16_gfx1201_dn_L12_M64.parts", dn12.parts, 4);
    check_eq("bf16_gfx1151_dn_L12_M64",
             launch_shape(4096, 64, 1, 1, 88, 0, false, cap11(8, 12, 1), 20, table_bytes(12, 1), true).splits, 2);
    check_eq("bf16_gfx1151_dn_L14_M64",
             launch_shape(4096, 64, 1, 1, 88, 0, false, cap11(8, 14, 1), 20, table_bytes(14, 1), true).splits, 1);
    check_eq("bf16_gfx1151_gu_L14_M1",
             launch_shape(1408, 1, 1, 2, 256, 0, false, cap11(8, 14, 1), 20, table_bytes(14, 1), true).splits, 8);
    check_eq("bf16_tiny_G128_M1",
             launch_shape(64, 1, 1, 1, 128, 0, false, cap12(8, 12, 1), 32, table_bytes(12, 1), false).splits, 16);

    // Small-G floor (G / s >= 8), wide-N saturation, M=0, dump, and MT/block invariants.
    check_eq("bf16_G15_floor",
             launch_shape(64, 1, 1, 1, 15, 0, false, cap12(8, 12, 1), 32, table_bytes(12, 1), false).splits, 1);
    check_eq("bf16_G16_split2",
             launch_shape(64, 1, 1, 1, 16, 0, false, cap12(8, 12, 1), 32, table_bytes(12, 1), false).splits, 2);
    check_eq("bf16_G31_split2",
             launch_shape(64, 1, 1, 1, 31, 0, false, cap12(8, 12, 1), 32, table_bytes(12, 1), false).splits, 2);
    check_eq("bf16_wide_N_sat",
             launch_shape(16384, 1, 1, 1, 32, 0, false, cap12(8, 12, 1), 32, table_bytes(12, 1), false).splits, 1);
    check_eq("bf16_M0_blocks",
             launch_shape(64, 0, 1, 1, 32, 0, false, cap12(8, 12, 1), 32, table_bytes(12, 1), false).blocks, 0);
    auto dump = launch_shape(65, 0, 3, 2, 32, 0, true, cap12(8, 12, 1), 32, table_bytes(12, 1), false);
    check_eq("bf16_dump.mt", dump.mt, 1);
    check_eq("bf16_dump.splits", dump.splits, 1);
    check_eq("bf16_dump.parts", dump.parts, 1);
    check_eq("bf16_dump.tiles", dump.tiles, 6);
    // Dense carry LLC cap: 1 WGP (1.5 MiB LLC), P=2 MT=2 parts=8 splits=1 -> carry_planes=3,
    // bytes_per_block=49152 -> llc_blocks=32; tiles=44 < 2*cap(30) clamps to llc_blocks=32.
    auto llc_dense = launch_shape(1408, 64, 1, 2, 256, 0, false, 30, 1, table_bytes(12, 1), false);
    check_eq("bf16_dense_carry_llc.parts", llc_dense.parts, 8);
    check_eq("bf16_dense_carry_llc.splits", llc_dense.splits, 1);
    check_eq("bf16_dense_carry_llc.blocks", llc_dense.blocks, 32);
    check_eq("bf16_dense_tail_blocks",
             launch_shape(65 * 64, 33, 1, 1, 32, 0, false, 64, 32, table_bytes(12, 1), false).blocks, 65);
    // Producer HIP 32-bit work-item limit (UINT32_MAX / 128 = 33,554,431 blocks):
    constexpr int64_t max_blocks_128 = int64_t(UINT32_MAX / 128u);
    auto at_items = launch_shape(64, 0, int(max_blocks_128), 1, 32, 0, true, 128, 32, table_bytes(12, 1), false);
    check_eq("bf16_dump_items_at_hip_limit.items", at_items.items, max_blocks_128);
    check_eq("bf16_dump_items_at_hip_limit.blocks", at_items.blocks, max_blocks_128);
    auto at_items_multi = launch_shape(128, 0, int(max_blocks_128), 1, 32, 0, true, 128, 32, table_bytes(12, 1), false);
    check_eq("bf16_dump_items_at_hip_limit_multi.tiles", at_items_multi.tiles, 2 * max_blocks_128);
    check_eq("bf16_dump_items_at_hip_limit_multi.blocks", at_items_multi.blocks, max_blocks_128);
    auto over_dump = launch_shape(64, 0, int(max_blocks_128 + 1), 1, 32, 0, true, 128, 32, table_bytes(12, 1), false);
    check_eq("bf16_dump_items_over_hip_limit.items", over_dump.items, max_blocks_128 + 1);
    check_eq("bf16_dump_items_over_hip_limit.tiles", over_dump.tiles, max_blocks_128 + 1);
    check_eq("bf16_dump_items_over_hip_limit.blocks", over_dump.blocks, 0);
    auto over_dense = launch_shape(64, INT32_MAX, 1, 1, 32, 0, false, 128, 32, table_bytes(12, 1), false);
    check_eq("bf16_dense_items_over_hip_limit.items", over_dense.items, max_blocks_128 + 1);
    check_eq("bf16_dense_items_over_hip_limit.blocks", over_dense.blocks, 0);
    auto over_routed = launch_shape(64, int(max_blocks_128 + 1), int(max_blocks_128 + 1), 1, 32, 16, false,
                                    128, 32, table_bytes(12, 1), false);
    check_eq("bf16_routed_items_over_hip_limit.items", over_routed.items, max_blocks_128 + 1);
    check_eq("bf16_routed_items_over_hip_limit.blocks", over_routed.blocks, 0);
    auto tail_at = launch_shape(INT32_MAX - 63, 1, 1, 1, 8, 0, false, 20'000'000, 1 << 20, table_bytes(12, 1), false);
    check_eq("bf16_dense_tail_at_hip_limit.blocks", tail_at.blocks, max_blocks_128);
    auto tail_over = launch_shape(INT32_MAX, 1, 1, 1, 8, 0, false, 20'000'000, 1 << 20, table_bytes(12, 1), false);
    check_eq("bf16_dense_tail_over_hip_limit.blocks", tail_over.blocks, 20'000'000);
    auto huge_wg = launch_shape(INT32_MAX, 1, 1, 1, 8, 0, false, 40'000'000, 1 << 20, table_bytes(12, 1), false);
    check_eq("bf16_huge_workgroups_clamped.blocks", huge_wg.blocks, max_blocks_128);

    for (int p : {1, 2}) for (int m : {0, 1, 16, 17, 32, 33, 64, 128}) {
        int c = cap12(8, 12, p);
        auto shape = launch_shape(67, m, 1, p, 35, 0, false, c, 32, table_bytes(12, p), false);
        check_eq("bf16_mt", shape.mt, m <= 16 ? 1 : m <= 32 || p == 2 ? 2 : 4);
        check_eq("bf16_split_cap", shape.split_capacity, c);
        check_eq("bf16_wgps", shape.wgps, 32);
        check_eq("bf16_small_blocks", shape.blocks, shape.tiles);
    }
    for (int bm : {16, 32, 64}) {
        auto shape = launch_shape(65, 2101, 3, 1, 64, bm, false, 2, 1, table_bytes(12, 1), false);
        check_eq("bf16_large_routed.splits", shape.splits, 1);
        check_eq("bf16_large_routed.bm", shape.mt * 16, bm);
        check_eq("bf16_large_routed.blocks", shape.blocks, shape.items);
    }

    // Two live tiles fill capacity even when both belong to one expert.
    const int single_expert_prefix[] = {0, 2};
    auto single_expert = make_split_cost_spec(32, 1, 64, 17, 1, 2, 4, table_bytes(10, 1), false, false);
    check_eq("bf16_single_expert_routed.live", host_live_splits(1, single_expert_prefix, 1, single_expert), 1);

    // Routed collapse (routes <= bm) + slice_block + tile_range single-coverage verification.
    {
        const int bytes = table_bytes(14, 1);
        const int c = cap12(8, 14, 1);  // 32 * 4 = 128
        const unsigned columns = 22;
        auto plan = launch_shape(64 * columns, 15, 4, 1, 32, 16, false, c, 32, bytes, false);
        check_eq("bf16_routed_le_bm.splits", plan.splits, 4);
        check_eq("bf16_routed_le_bm.split_capacity", plan.split_capacity, c);
        check_eq("bf16_routed_le_bm.wgps", plan.wgps, 32);
        const unsigned expected_live[] = {0, 4, 2, 1};
        for (unsigned live_items : {1u, 2u, 3u}) {
            auto spec = make_split_cost_spec(32, 1, 64 * columns, 15, plan.wgps, plan.split_capacity,
                                             plan.splits, bytes, false, false);
            unsigned splits = unsigned(choose_splits<true>(int64_t(live_items) * columns, spec));
            check_eq("bf16_routed_le_bm.live", splits, expected_live[live_items]);
            unsigned visits[4][3][22]{};
            unsigned active = 0;
            for (unsigned y = 0; y < unsigned(plan.splits); ++y) for (unsigned x = 0; x < plan.blocks; ++x) {
                auto block = slice_block(x, plan.blocks, y, unsigned(plan.splits), splits);
                assert(block.width >= live_items && block.slice < splits);
                auto range = tile_range(block.x, block.width, live_items);
                assert(range.item < live_items);
                if (range.first >= columns) continue;
                ++active;
                for (unsigned t = range.first; t < columns; t += range.stride)
                    ++visits[block.slice][range.item][t];
            }
            unsigned launched = plan.blocks * unsigned(plan.splits), live = live_items * columns * splits;
            check_eq("bf16_routed_le_bm.active", active, launched < live ? launched : live);
            for (unsigned k = 0; k < splits; ++k) for (unsigned item = 0; item < live_items; ++item)
                for (unsigned t = 0; t < columns; ++t) assert(visits[k][item][t] == 1);
        }
    }

    // Routed routes > bm upper-bound planning and live collapse (4 -> 2) with slice_block coverage.
    {
        const int bytes = table_bytes(12, 1);
        const int c = 128;
        const unsigned columns = 16;
        auto plan = launch_shape(1024, 21, 4, 2, 128, 16, false, c, 32, bytes, false);
        check_eq("bf16_routed_gt_bm.items", plan.items, 5);
        check_eq("bf16_routed_gt_bm.splits", plan.splits, 4);
        auto spec = make_split_cost_spec(128, 2, 1024, 21, plan.wgps, plan.split_capacity,
                                         plan.splits, bytes, false, false);
        unsigned live = unsigned(choose_splits<true>(3 * columns, spec));
        check_eq("bf16_routed_gt_bm.live", live, 2);
        unsigned visits[2][3][16]{};
        for (unsigned y = 0; y < unsigned(plan.splits); ++y) for (unsigned x = 0; x < plan.blocks; ++x) {
            auto block = slice_block(x, plan.blocks, y, unsigned(plan.splits), live);
            auto range = tile_range(block.x, block.width, 3);
            for (unsigned t = range.first; t < columns; t += range.stride)
                ++visits[block.slice][range.item][t];
        }
        for (unsigned k = 0; k < live; ++k) for (unsigned item = 0; item < 3; ++item)
            for (unsigned t = 0; t < columns; ++t) assert(visits[k][item][t] == 1);
    }

    // Five blocks divide three M tiles into adjacent ranges of two, two and one.
    unsigned visits[3][7]{};
    for (unsigned block = 0; block < 5; ++block) {
        auto range = tile_range(block, 5, 3);
        assert(range.item == block / 2);
        for (unsigned n = range.first; n < 7; n += range.stride) ++visits[range.item][n];
    }
    for (auto& row : visits) for (auto count : row) assert(count == 1);
    auto cancellation = rdna_wmma_bounds_one(0.f, 2.f, false, 32, 1);
    constexpr float gap = 2.f * 2.5f * 0x1p-22f;
    check_eq("exclude old WMMA bound gap", cancellation.lo > -gap && cancellation.hi < gap, true);
    auto signed_zero = rdna_wmma_bounds_one(1.f, 1.f, true, 32, 1);
    check_eq("negative-zero FP32 neighbors",
             signed_zero.lo == std::nextafter(1.f, -INFINITY) &&
             signed_zero.hi == std::nextafter(1.f, INFINITY), true);
    return failures ? 1 : 0;
}
#else
#define TESSERA_RDNA_STANDALONE
#include "rdna_regdirect_bf16.cu"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace tessera::rdna::regdirect_bf16;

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
static int processors, cu_lds;
static bool gfx1151;

template<class T> void equal(const char* name, const std::vector<T>& actual, const std::vector<T>& want) {
    for (size_t i = 0; i < want.size(); ++i) {
        if (actual.at(i) != want[i]) {
            std::fprintf(stderr, "%s[%zu] got %#x expected %#x\n", name, i, unsigned(actual[i]), unsigned(want[i]));
            std::exit(1);
        }
        ++exact_comparisons;
    }
}

// CPU BF16 round-to-nearest-even.
static uint16_t bf16(float x) {
    if (std::isnan(x)) return 0x7fff;
    uint32_t bits = __builtin_bit_cast(uint32_t, x);
    uint32_t hi = bits >> 16, lo = uint16_t(bits);
    return hi + (lo > 0x8000 || (lo == 0x8000 && (hi & 1)));
}
static float f32(uint16_t x) { return __builtin_bit_cast(float, uint32_t(x) << 16); }

static void check_bf16(const char* name, int slot, uint16_t actual, float low, float high) {
    uint16_t lo = bf16(low), hi = bf16(high);
    bool exact = lo == hi;
    bool valid = exact ? actual == lo : f32(actual) >= f32(lo) && f32(actual) <= f32(hi);
    if (!valid) {
        std::fprintf(stderr, "%s[%d] got %#x (%g), expected [%#x, %#x]\n",
                     name, slot, unsigned(actual), f32(actual), unsigned(lo), unsigned(hi));
        std::exit(1);
    }
    if (exact) ++exact_comparisons;
    else ++banded_comparisons;
}

// Sample only the device exponential. The CPU still computes every dot, scale, clamp and rounding.
__global__ void reference_exp(float* values, float limit) {
    unsigned bits = blockIdx.x * blockDim.x + threadIdx.x;
    values[bits] = expf(-fminf(__uint_as_float(bits << 16), limit));
}

// Exact dyadic products keep the reference independent of FP32 association.
static constexpr uint16_t palette[] = {0, 0x8000, 0x3e80, 0x3f00, 0xbf80, 0x3f80, 0xbf40, 0x4000};

// Gather boundary and random rows, repeated rows and both out-of-range IDs through int32 and int64 IDs.
// Each valid output is the dumped table value times its FP32 row scale, rounded once to BF16.
template<class Id>
static void gather_ids_check(Params a, int64_t words_numel, const std::vector<float>& scales,
                             const std::vector<uint16_t>& decoded, int N, int K, const std::vector<Id>& ids) {
    Buffer<float> ws(scales);
    Buffer<Id> id(ids);
    Buffer<uint16_t> out(std::vector<uint16_t>(ids.size() * K, 0xad));
    a.w_scale = ws.ptr;
    GatherArgs g{id.ptr, out.ptr, int64_t(ids.size()), words_numel, K / 16, N, sizeof(Id) == 8};
    check(gather_launch(gather_rows_kernel, a, g, nullptr));
    check(hipDeviceSynchronize());
    std::vector<uint16_t> want(ids.size() * K, 0);
    for (size_t t = 0; t < ids.size(); ++t)
        if (ids[t] >= 0 && ids[t] < N)
            for (int k = 0; k < K; ++k)
                want[t * K + k] = bf16(f32(decoded[size_t(ids[t]) * K + k]) * scales[ids[t]]);
    equal("GATHER", out.read(), want);
}

static void gather_rows_check(const Params& a, int64_t words_numel, const std::vector<float>& scales,
                              const std::vector<uint16_t>& decoded, int N, int K, std::mt19937& gen) {
    std::vector<int64_t> ids{0, N - 1, -1, N, N - 1, 0, (N - 1) / 2, int64_t(1) << 40};
    for (int r = 0; r < 128 && r < N; ++r) ids.push_back(r);
    for (int i = 0; i < 61; ++i) ids.push_back(gen() % N);
    gather_ids_check(a, words_numel, scales, decoded, N, K, ids);
    gather_ids_check(a, words_numel, scales, decoded, N, K, std::vector<int32_t>(ids.begin(), ids.begin() + 7));
    gather_ids_check(a, words_numel, scales, decoded, N, K, std::vector<int32_t>{});
}

template<bool Full = false>
static void exercise(int L, int E, int P, int NT, int M, int a_mode, bool dump_only = false, bool global_table = false, float limit = 2.117f, int G = 8, int N = 135, int expected_slices = 0, bool misalign = false, int budget = 0, int expected_planned = 0, int partials_offset = 0) {
    const int T = (N + 63) / 64;
    const int K = 16 * G;
    const int top = E == 1 ? 1 : 3, routes = M * top, size = 1 << L;
    int bm = E == 1 ? 0 : (P == 1 && routes > 32 * E ? 64 : routes > 16 * E ? 32 : 16);
    int wgps = (budget || E == 1 || G >= 32) ? processors : 1;
    int lds_bytes = table_bytes(L, NT);
    int workgroups = budget ? budget : resident_workgroups(16, wgps, cu_lds, L, NT);
    auto shape = launch_shape(N, routes, E, P, G, bm, dump_only, workgroups, wgps, lds_bytes, gfx1151);
    std::mt19937 gen(1049 + L);
    std::vector<int32_t> words, perm, sums;
    std::vector<int64_t> expert_offsets{0};
    const int S = Full ? T : 1, W = Full ? 4 : 1;
    std::vector<int16_t> seeds(E * S * P * G * W * 16);
    int table_experts = global_table ? 1 : E;
    std::vector<uint16_t> tables(table_experts * NT * size), decoded(E * P * N * K);
    std::vector<float> scales(E * P * N);
    for (auto& x : tables) x = dump_only ? uint16_t(gen()) : palette[gen() % std::size(palette)];
    for (auto& x : scales) x = (int(gen() % 23) + 3) * .0713f;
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
    Buffer<uint16_t> tab(tables), bytes(std::vector<uint16_t>(decoded.size(), 0xad));
    Params a{};
    a.seed_tiles = S; a.seed_waves = W;
    a.words = w.ptr; a.expert_offsets = eo.ptr; a.kperm = kp.ptr; a.rate_offsets = rs.ptr;
    a.seeds = sd.ptr; a.tables = tab.ptr; a.dump = bytes.ptr;
    a.experts = E; a.table_experts = table_experts; a.rows = N; a.groups = G; a.window = L;
    a.routes = routes; a.top_k = top; a.a_row_mode = a_mode; a.limit = limit;
    if (dump_only) {
        check(launch(a, P, NT, true, nullptr, shape));
        equal("DUMP", bytes.read(), decoded);
        if (E == 1 && P == 1) gather_rows_check(a, int64_t(words.size()), scales, decoded, N, K, gen);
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
    std::vector<uint16_t> x(xrows * K);
    for (auto& v : x) v = palette[gen() % std::size(palette)];
    if (xrows > 1) x.back() = 0x7fc1;
    for (auto& v : weights) v = (1 + gen() % 9) * .0931f;
    // Canaries surround the output. In particular M=0 must leave both intact.
    const int pad = misalign || N % 4 ? 1 : 4;
    std::vector<uint16_t> expected(pad + routes * N + 1, 0xdead);
    Buffer<uint16_t> out(expected);
    Buffer<float> ws(scales), rw(weights);
    Buffer<uint16_t> ax(x);
    Buffer<int> off(offsets), sort(sorted), pre(prefix);
    a.w_scale = ws.ptr; a.route_weight = E > 1 && P == 1 ? rw.ptr : nullptr;
    a.x = ax.ptr; a.out = out.ptr + pad;
    if (misalign) assert(N % 4 == 0 && uintptr_t(a.out) % 8 == 2 && expected_slices > 1);
    if (E > 1) { a.offsets = off.ptr; a.sorted = sort.ptr; a.prefix = pre.ptr; }
    auto live_splits = [&](int slices) {
        auto spec = make_split_cost_spec(G, P, N, routes, shape.wgps, shape.split_capacity, slices,
                                         lds_bytes, gfx1151, false);
        return host_live_splits(E, a.prefix ? prefix.data() : nullptr, T, spec);
    };
    if (expected_slices) {
        assert(routes <= bm && G >= 32 && shape.splits == expected_planned);
        assert(live_splits(shape.splits) == expected_slices);
    }
    size_t partial_elems = shape.splits == 1 ? 0 : size_t(shape.splits) * P * routes * N;
    Buffer<float> partials(std::vector<float>(partial_elems ? partials_offset + partial_elems : 0, NAN));
    a.partials = partial_elems ? partials.ptr + partials_offset : nullptr;
    int max_carry_planes = carry_planes_folded(shape.parts, shape.parts, true);
    size_t carry_elems = max_carry_planes ? size_t(max_carry_planes) * shape.blocks * P * shape.mt * 8 * launch_threads : 0;
    Buffer<float> carry(std::vector<float>(carry_elems, NAN));
    a.carry = carry_elems ? carry.ptr : nullptr;
    if (partials_offset) {
        assert(shape.splits > 1 && N % 4 == 0 && uintptr_t(a.out) % 8 == 0 && uintptr_t(a.partials) % 16 != 0);
    }
    check(launch(a, P, NT, false, nullptr, shape));
    std::vector<std::vector<uint16_t>> results{out.read()};
    if (partials_offset) {
        auto raw = partials.read();
        assert(std::all_of(raw.begin(), raw.begin() + partials_offset, [](float v) { return std::isnan(v); }));
    }
    if (expected_slices) {
        auto raw = partials.read();
        auto used = expected_slices == 1 ? 0 : int64_t(expected_slices) * P * routes * N;
        if (used) assert(std::isfinite(raw[partials_offset]));
        assert(std::all_of(raw.begin() + partials_offset + used, raw.end(), [](float v) { return std::isnan(v); }));
    }
    for (int slices = shape.splits / 2; slices; slices /= 2) {
        check(hipMemcpy(out.ptr, expected.data(), expected.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        shape.splits = slices;
        check(launch(a, P, NT, false, nullptr, shape));
        results.push_back(out.read());
        equal("Split-K parity", results.back(), results.front());
    }
    std::vector<uint16_t> unweighted;
    if (a.route_weight) {
        a.route_weight = nullptr;
        check(hipMemcpy(out.ptr, expected.data(), expected.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        check(launch(a, P, NT, false, nullptr, shape));
        unweighted = out.read();
        equal<uint16_t>("unweighted canaries", {unweighted.front(), unweighted.back()}, {0xdead, 0xdead});
    }
    std::vector<float> exps;
    if (P == 2) {
        Buffer<float> device_exp(std::vector<float>(65536, 0));
        hipLaunchKernelGGL(reference_exp, dim3(256), dim3(256), 0, nullptr, device_exp.ptr, a.limit);
        check(hipGetLastError());
        exps = device_exp.read();
    }
    for (int pos = 0; pos < routes; ++pos) {
        int flat = sorted[pos], e = ids[flat], m = a_mode == 0 ? flat / top : (a_mode == 1 ? pos : flat);
        for (int n = 0; n < N; ++n) {
            float dot[2]{}, mass[2]{};
            bool negzero[2]{};
            for (int p = 0; p < P; ++p) {
                for (int k = 0; k < K; ++k) {
                    float a_val = f32(x[m * K + k]);
                    float b_val = f32(decoded[((e * P + p) * N + n) * K + k]);
                    float product = a_val * b_val;
                    dot[p] += product;
                    mass[p] += std::fabs(product);
                    negzero[p] |= rdna_negative_zero_product(a_val, b_val);
                }
            }
            int slot = pad + (P == 2 ? pos : flat) * N + n;
            for (size_t r = 0; r < results.size(); ++r) {
                float lo[2], hi[2];
                for (int p = 0; p < P; ++p) {
                    auto bounds = gfx1151 ? rdna_wmma_bounds_one(dot[p], mass[p], negzero[p], K, shape.parts)
                                          : RdnaWmmaBounds{dot[p], dot[p]};
                    float scale = scales[(e * P + p) * N + n];
                    lo[p] = bounds.lo * scale;
                    hi[p] = bounds.hi * scale;
                }
                float low = lo[0], high = hi[0];
                if (P == 2) {
                    auto value = [&](float gate, float exp_gate, float up) {
                        gate = std::min(f32(bf16(gate)), a.limit);
                        up = std::clamp(f32(bf16(up)), -a.limit, a.limit);
                        return gate / (1.f + exps[bf16(exp_gate)]) * up;
                    };
                    low = high = value(lo[0], lo[0], lo[1]);
                    if (lo[0] != hi[0] || lo[1] != hi[1]) {
                        for (auto g : {lo[0], hi[0]}) for (auto h : {lo[0], hi[0]}) for (auto u : {lo[1], hi[1]}) {
                            float y = value(g, h, u);
                            low = std::min(low, y);
                            high = std::max(high, y);
                        }
                    }
                } else if (E > 1) {
                    if (r + 1 == results.size()) check_bf16("unweighted down", slot, unweighted[slot], low, high);
                    low *= weights[pos];
                    high *= weights[pos];
                }
                check_bf16("projection", slot, results[r][slot], low, high);
            }
        }
    }
    for (const auto& result : results)
        equal<uint16_t>("output canaries", {result.front(), result.back()}, {0xdead, 0xdead});
}

static void signed_controls() {
    // Read FP32 before the epilogue. The first K slice contains all nonzero products.
    constexpr int G = 32, K = 16 * G, M = 4;
    std::vector<uint16_t> x(M * K, 0);
    for (int m = 0; m < M; ++m) {
        x[m*K] = bf16(m == 2 ? -1.f : 1.f);
        x[m*K + (m == 3 ? 16 : 1)] = bf16(m == 1 ? 1.f : -1.f);
    }
    std::vector<int> prefix(G+1);
    std::iota(prefix.begin(), prefix.end(), 0);
    Buffer<int> rates(prefix), order(std::vector<int>(prefix.begin(), prefix.end()-1)), words(std::vector<int>(G*32, 0));
    Buffer<int64_t> offsets({0, G*32});
    Buffer<int16_t> seeds(std::vector<int16_t>(G*64, 0));
    Buffer<uint16_t> table(std::vector<uint16_t>(1024, bf16(1.f))), acts(x), out(std::vector<uint16_t>(M, 0xdead));
    Buffer<float> scale({1.f}), partials(std::vector<float>(4*M, NAN));
    Params p{};
    p.seed_tiles = 1; p.seed_waves = 4;
    p.words = words.ptr; p.kperm = order.ptr; p.rate_offsets = rates.ptr; p.expert_offsets = offsets.ptr;
    p.seeds = seeds.ptr; p.tables = table.ptr; p.x = acts.ptr; p.w_scale = scale.ptr;
    p.experts = p.table_experts = p.rows = p.top_k = 1; p.window = 10; p.routes = M; p.groups = G;
    p.out = out.ptr; p.partials = partials.ptr;
    auto shape = launch_shape(1, M, 1, 1, G, 0, false, 80, 20, table_bytes(10, 1), gfx1151);
    const int splits = shape.splits;
    if (splits <= 1 || size_t(splits) > partials.size / M) {
        std::fprintf(stderr, "signed controls need 2 to %zu slices, got %d\n", partials.size / M, splits);
        std::exit(1);
    }
    int cplanes = carry_planes_folded(shape.parts, shape.splits, false);
    Buffer<float> carry(std::vector<float>(cplanes ? size_t(cplanes) * shape.blocks * shape.mt * 8 * launch_threads : 0, NAN));
    p.carry = cplanes ? carry.ptr : nullptr;
    check(launch(p, 1, 1, false, nullptr, shape));
    auto raw = partials.read();
    auto rounded = out.read();
    for (int m = 0; m < M; ++m) {
        float want = m == 1 ? 2.f : m == 2 ? -2.f : 0.f;
        auto output = gfx1151 ? rdna_wmma_bounds_one(want, 2.f, false, K, splits) : RdnaWmmaBounds{want, want};
        check_bf16("signed output", m, rounded[m], output.lo, output.hi);
        for (int slice = 0; slice < splits; ++slice) {
            float got = raw[slice*M + m], expected = slice == 0 ? want : 0.f;
            auto bounds = gfx1151 && slice == 0 ? rdna_wmma_bounds_one(want, 2.f, false, K / splits, 1)
                                               : RdnaWmmaBounds{expected, expected};
            bool banded = bounds.lo != bounds.hi;
            bool valid = banded ? bounds.lo <= got && got <= bounds.hi :
                __builtin_bit_cast(uint32_t, got) == __builtin_bit_cast(uint32_t, expected);
            if (!valid) {
                std::fprintf(stderr, "signed partial slice=%d row=%d got %a expected [%a, %a]\n",
                             slice, m, got, bounds.lo, bounds.hi);
                std::exit(1);
            }
            if (banded) ++banded_comparisons;
            else ++exact_comparisons;
        }
    }
}

#include "rdna_sum_routes_cases.hpp"

static void sums() { sum_cases::all(); }

static void refuse_grid_overflow() {
    Buffer<int32_t> w(std::vector<int32_t>(32, 0)), perm({0}), rates({0, 1});
    Buffer<int16_t> seed(std::vector<int16_t>(64, 0));
    Buffer<int64_t> pos({0, 32});
    Buffer<uint16_t> tab(std::vector<uint16_t>(1024, 0)), out(std::vector<uint16_t>(64 * 16, 0xdead));
    Params p{};
    p.seed_tiles = 1; p.seed_waves = 4;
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
    expect_invalid("bf16_blocks_wrap_1", {1, 1, 1, 128, 32, 1, 1, max_blocks + 2});
    expect_invalid("bf16_blocks_wrap_0", {1, 1, 1, 128, 32, 1, 1, max_blocks + 1});
    expect_invalid("bf16_items_over_limit",
                   launch_shape(64, 0, int(max_blocks + 1), 1, 1, 0, true, 128, 32, table_bytes(10, 1), gfx1151));
    expect_invalid("bf16_items_gt_blocks", {1, 1, 1, 128, 32, 2, 2, 1});
    expect_invalid("bf16_dump_parts_gt_1", {1, 1, 2, 128, 32, 1, 1, 1});
    for (int waves : {0, 2, 3, 5}) {
        Params bad = p;
        bad.seed_waves = waves;
        if (launch(bad, 1, 1, true, nullptr, {}) != hipErrorInvalidValue) std::exit(1);
    }

    // Fail-closed canonical parts & carry alignment validation on compute launches.
    Buffer<uint16_t> ax(std::vector<uint16_t>(16 * 32, 0)), cout(std::vector<uint16_t>(64, 0xdead));
    Buffer<float> ws(std::vector<float>(64, 1.f)), carry(std::vector<float>(8 * 128 + 4, 0.f));
    Params cp = p;
    cp.dump = nullptr; cp.x = ax.ptr; cp.w_scale = ws.ptr; cp.out = cout.ptr;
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
    expect_compute("bf16_noncanonical_parts", cp, {1, 1, 2, 128, 32, 1, 1, 1}, hipErrorInvalidConfiguration);
    expect_compute("bf16_splits_gt_parts", cp, {1, 8, 4, 128, 32, 1, 1, 1}, hipErrorInvalidConfiguration);
    cp.carry = nullptr;
    expect_compute("bf16_missing_carry", cp, {1, 1, 4, 128, 32, 1, 1, 1}, hipErrorInvalidValue);
    cp.carry = carry.ptr + 1;
    expect_compute("bf16_misaligned_carry", cp, {1, 1, 4, 128, 32, 1, 1, 1}, hipErrorInvalidValue);
}

// Verify deterministic per-layer Split-K order on non-associative BF16 FP32 cancellation
// across parts = 4 (N = 4096, G = 256, M in {2, 16, 64, 128}, splits in {4, 2, 1}) and
// parts = 32 (N = 64, G = 256, P in {1, 2}, splits in {32, 16, 8, 4, 2, 1}).
static void exercise_deterministic_split_order() {
    constexpr int L = 12, N = 4096, G = 256, K = 16 * G, T = N / 64, P = 1, NT = 1;
    if (canonical_parts(N, G) != 4) {
        std::fprintf(stderr, "expected canonical_parts(4096, 256) == 4, got %d\n", canonical_parts(N, G));
        std::exit(1);
    }
    std::vector<uint16_t> table(1 << L, bf16(1.f));
    for (int s = 0; s < (1 << L); ++s) table[s] = (s & 1) ? bf16(4096.f) : bf16(1.f);
    std::vector<int32_t> perm(G), sums(G + 1);
    std::iota(perm.begin(), perm.end(), 0);
    for (int g = 0; g <= G; ++g) sums[g] = 4 * g;
    const int stride = sums.back() * 32;
    std::vector<int32_t> words(size_t(T) * P * stride, 0);
    std::vector<int16_t> seeds(size_t(T) * P * G * 4 * 16, 0);
    // For groups {0, 128, 192}, column 0 emits code 1 (odd state -> 4096.0); all other columns decode to 1.0.
    for (int t = 0; t < T; ++t) {
        for (int g : {0, 128, 192}) {
            int64_t base = int64_t(t) * stride + 32 * sums[g];
            for (int b = 0; b < 4; ++b) {
                int i = (8 * b + 0) * 4 + 0;
                for (int u = 0; u < 16; ++u) words[base + 32 * (i / 32) + u] |= 1u << (i % 32);
            }
        }
    }

    // 4096 * 4096 = 2^24 (exact FP32, ULP = 2.0, half-ULP = 1.0):
    //   Row A: P0=+2^24 (g=0), P1=+32.0 (64 x 0.5 in g=64..127), P2=0, P3=-2^24 (g=192).
    //     4-part binary tree -> (2^24 + 32) + (-2^24) = +32.0; 2-part or 1-part chain -> 0.0.
    //   Row B: P0=+0.5 (g=1), P1=0, P2=+2^24 (g=128), P3=-2^24 (g=192).
    //     Balanced binary tree -> (0.5 + 0) + (2^24 - 2^24) = +0.5; left-fold or 1-part -> 0.0.
    std::vector<uint16_t> row_a(K, 0), row_b(K, 0);
    row_a[0 * 16] = bf16(4096.f);
    for (int g = 64; g < 128; ++g) row_a[g * 16] = bf16(0.5f);
    row_a[192 * 16] = bf16(-4096.f);
    row_b[1 * 16] = bf16(0.5f);
    row_b[128 * 16] = bf16(4096.f);
    row_b[192 * 16] = bf16(-4096.f);

    auto tree_ref = [&](const std::vector<uint16_t>& row) {
        float psum[4]{};
        for (int part = 0; part < 4; ++part) {
            float acc = 0.f;
            for (int g = (G * part) / 4; g < (G * (part + 1)) / 4; ++g) {
                float wv = (g == 0 || g == 128 || g == 192) ? 4096.f : 1.f;
                acc += f32(row[g * 16]) * wv;
            }
            psum[part] = acc;
        }
        return bf16((psum[0] + psum[1]) + (psum[2] + psum[3]));
    };
    const uint16_t want_a = tree_ref(row_a), want_b = tree_ref(row_b);
    if (want_a != bf16(32.f) || want_b != bf16(0.5f)) {
        std::fprintf(stderr, "unexpected bf16 oracle want_a=%#x want_b=%#x\n", want_a, want_b);
        std::exit(1);
    }

    Buffer<int32_t> w(words), kp(perm), rs(sums);
    Buffer<int64_t> eo({0, int64_t(words.size())});
    Buffer<int16_t> sd(seeds);
    Buffer<uint16_t> tab(table);
    Buffer<float> ws(std::vector<float>(N, 1.f));
    int bytes = table_bytes(L, NT);
    int workgroups = resident_workgroups(8, processors, cu_lds, L, NT);
    std::vector<uint16_t> ref_a_out, ref_b_out;

    for (int M : {2, 16, 64, 128}) {
        std::vector<uint16_t> x(size_t(M) * K);
        for (int r = 0; r < M; ++r)
            std::memcpy(x.data() + size_t(r) * K, (r & 1) ? row_b.data() : row_a.data(), K * sizeof(uint16_t));
        Buffer<uint16_t> ax(x);
        auto shape = launch_shape(N, M, 1, P, G, 0, false, workgroups, processors, bytes, gfx1151);
        if (shape.parts != 4) { std::fprintf(stderr, "M=%d parts=%d != 4\n", M, shape.parts); std::exit(1); }
        for (int forced_splits : {4, 2, 1}) {
            auto s = shape;
            s.splits = forced_splits;
            int cplanes = carry_planes_folded(s.parts, s.splits, false);
            Buffer<float> partials(std::vector<float>(s.splits > 1 ? size_t(s.splits) * P * M * N : 0, NAN));
            Buffer<float> carry(std::vector<float>(cplanes ? size_t(cplanes) * s.blocks * P * s.mt * 8 * launch_threads : 0, NAN));
            Buffer<uint16_t> out(std::vector<uint16_t>(size_t(M) * N, 0xdead));
            Params a{};
            a.seed_tiles = T; a.seed_waves = 4;
            a.words = w.ptr; a.expert_offsets = eo.ptr; a.kperm = kp.ptr; a.rate_offsets = rs.ptr;
            a.seeds = sd.ptr; a.tables = tab.ptr; a.w_scale = ws.ptr; a.x = ax.ptr; a.out = out.ptr;
            a.partials = s.splits > 1 ? partials.ptr : nullptr;
            a.carry = cplanes ? carry.ptr : nullptr;
            a.experts = a.table_experts = a.top_k = 1; a.rows = N; a.groups = G; a.window = L; a.routes = M;
            check(launch(a, P, NT, false, nullptr, s));
            auto got = out.read();
            std::vector<uint16_t> row0(got.begin(), got.begin() + N);
            std::vector<uint16_t> row1(got.begin() + N, got.begin() + 2 * N);
            if (ref_a_out.empty()) { ref_a_out = row0; ref_b_out = row1; }
            else {
                equal("bf16 deterministic split order row A", row0, ref_a_out);
                equal("bf16 deterministic split order row B", row1, ref_b_out);
            }
            if (!gfx1151) {
                equal("bf16 binary tree oracle row A", row0, std::vector<uint16_t>(N, want_a));
                equal("bf16 binary tree oracle row B", row1, std::vector<uint16_t>(N, want_b));
            }
        }
    }

    // Maximum canonical partition count (parts = 32: N = 64, G = 256) across all six slice
    // counts (32, 16, 8, 4, 2, 1) and both P = 1 and P = 2.
    constexpr int N32 = 64, G32 = 256, K32 = 16 * G32, T32 = N32 / 64;
    if (canonical_parts(N32, G32) != 32) {
        std::fprintf(stderr, "expected canonical_parts(64, 256) == 32, got %d\n", canonical_parts(N32, G32));
        std::exit(1);
    }
    std::vector<uint16_t> table32(1 << L, bf16(4096.f));
    std::vector<uint16_t> x32(K32, 0);
    x32[0 * 16] = bf16(4096.f);       // part 0: +2^24 (ULP = 2.0, half-ULP = 1.0)
    x32[248 * 16] = bf16(-4096.f);    // part 31: -2^24
    for (int g : {128, 136, 144, 152})
        x32[g * 16] = bf16(0x1p-13f); // parts 16..19: +0.5 each -> +2.0 in right-16 balanced subtree
    auto tree32_ref = [&]() {
        float lvl[32]{};
        for (int part = 0; part < 32; ++part) {
            float acc = 0.f;
            for (int col = part * 8 * 16; col < (part + 1) * 8 * 16; ++col)
                acc += f32(x32[col]) * 4096.f;
            lvl[part] = acc;
        }
        for (int n = 32; n > 1; n >>= 1)
            for (int i = 0; i < n / 2; ++i) lvl[i] = lvl[2 * i] + lvl[2 * i + 1];
        return lvl[0];
    };
    const float ref32 = tree32_ref();
    if (ref32 != 2.f) {
        std::fprintf(stderr, "unexpected bf16 32-part oracle %g\n", ref32);
        std::exit(1);
    }
    Buffer<uint16_t> tab32(table32), ax32(x32);
    for (int proj : {1, 2}) {
        std::vector<int32_t> words32(size_t(T32) * proj * stride, 0);
        std::vector<int16_t> seeds32(size_t(T32) * proj * G32 * 4 * 16, 0);
        Buffer<int32_t> w32(words32);
        Buffer<int64_t> eo32({0, int64_t(words32.size())});
        Buffer<int16_t> sd32(seeds32);
        Buffer<float> ws32(std::vector<float>(size_t(proj) * N32, 1.f));
        auto shape = launch_shape(N32, 1, 1, proj, G32, 0, false, workgroups, processors, bytes, gfx1151);
        if (shape.parts != 32) {
            std::fprintf(stderr, "bf16 parts32 P=%d got parts=%d\n", proj, shape.parts);
            std::exit(1);
        }
        std::vector<uint16_t> ref_out;
        for (int forced_splits : {32, 16, 8, 4, 2, 1}) {
            auto s = shape;
            s.splits = forced_splits;
            int cplanes = carry_planes_folded(s.parts, s.splits, false);
            Buffer<float> partials(std::vector<float>(s.splits > 1 ? size_t(s.splits) * proj * N32 : 0, NAN));
            Buffer<float> carry(std::vector<float>(cplanes ? size_t(cplanes) * s.blocks * proj * s.mt * 8 * launch_threads : 0, NAN));
            Buffer<uint16_t> out(std::vector<uint16_t>(N32, 0xdead));
            Params a{};
            a.seed_tiles = T32; a.seed_waves = 4;
            a.words = w32.ptr; a.expert_offsets = eo32.ptr; a.kperm = kp.ptr; a.rate_offsets = rs.ptr;
            a.seeds = sd32.ptr; a.tables = tab32.ptr; a.w_scale = ws32.ptr; a.x = ax32.ptr; a.out = out.ptr;
            a.limit = INFINITY;
            a.partials = s.splits > 1 ? partials.ptr : nullptr;
            a.carry = cplanes ? carry.ptr : nullptr;
            a.experts = a.table_experts = a.top_k = 1;
            a.rows = N32; a.groups = G32; a.window = L; a.routes = 1;
            check(launch(a, proj, 1, false, nullptr, s));
            auto got = out.read();
            if (ref_out.empty()) ref_out = got;
            else equal("bf16 deterministic 32-part split order", got, ref_out);
            if (!gfx1151) {
                if (proj == 1) {
                    equal("bf16 32-part binary tree oracle", got, std::vector<uint16_t>(N32, bf16(ref32)));
                } else {
                    float want_gu = (ref32 / (1.f + std::exp(-ref32))) * ref32;
                    for (uint16_t bits : got) {
                        if (std::fabs(f32(bits) - want_gu) > 0.25f) {
                            std::fprintf(stderr, "FAIL bf16 32-part P=2 splits=%d: got=%g want=%g\n",
                                         forced_splits, f32(bits), want_gu);
                            std::exit(1);
                        }
                    }
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    processors = prop.multiProcessorCount;
    cu_lds = prop.sharedMemPerBlock;
    std::printf("device=%s wave=%d processors=%d\n", prop.gcnArchName, prop.warpSize, processors);
    std::string arch = std::string(prop.gcnArchName).substr(0, 7);
    gfx1151 = arch == "gfx1151";
    if ((!gfx1151 && arch != "gfx1201") || prop.warpSize != 32 || argc != 2 || arch != argv[1]) return 1;
    for (int L : {10, 11, 12, 13, 14}) for (int P : {1, 2})
        for (int tables = 1; tables <= P; ++tables) exercise(L, 4, P, tables, 0, 0, true);
    for (int L : {10, 11, 12, 13, 14}) for (int N : {64, 130, 135}) {
        exercise(L, 1, 1, 1, 0, 0, true, false, INFINITY, 8, N);
        exercise<true>(L, 1, 1, 1, 0, 0, true, false, INFINITY, 8, N);
        for (int E : {1, 4}) {
            exercise(L, E, 1, 1, 3, 0, false, false, INFINITY, 8, N);
            exercise<true>(L, E, 1, 1, 3, 0, false, false, INFINITY, 8, N);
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
    for (int n : {132, 135}) for (int p : {1, 2}) {
        exercise(14, 1, p, 1, 1, 0, false, true, INFINITY, 128, n);
        exercise(14, 4, p, 1, 45, p == 1 ? 1 : 0, false, false, INFINITY, 64, n);
    }
    for (int L : {12, 14}) for (int p : {1, 2}) {
        exercise(L, 4, p, 1, 5, p == 1, false, false, INFINITY, 32, 256, 1, false, 10, 2);
        exercise(L, 4, p, 1, 5, p == 1, false, false, INFINITY, 32, 256, 2, p == 1, 24, 4);
    }
    // Exercise partials % 16 != 0 fallback to reduce_splits<P, 1> with aligned output and N % 4 == 0.
    for (int p : {1, 2})
        exercise(12, 1, p, 1, 4, 0, false, true, INFINITY, 32, 256, 0, false, 0, 0, 2);
    signed_controls();
    sums();
    refuse_grid_overflow();
    exercise_deterministic_split_order();
    std::printf("PASS exact_comparisons=%zu banded_comparisons=%zu total_comparisons=%zu\n",
                exact_comparisons, banded_comparisons, exact_comparisons + banded_comparisons);
}

#endif
