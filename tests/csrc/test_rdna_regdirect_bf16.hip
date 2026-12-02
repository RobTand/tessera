#include "rdna_regdirect_bf16.cuh"

#include <cassert>

#ifndef __HIPCC__
#include <initializer_list>

int main() {
    using namespace tessera::rdna::regdirect_bf16;
    assert(launch_shape(64, 1, 1, 1, 128, 0, false, 128, 32).splits == 16);
    for (int window = 10; window <= 14; ++window) for (int p : {1, 2}) for (int nt = 1; nt <= p; ++nt) {
        int bytes = nt * 2 * (1 << window);
        int cap = resident_workgroups(16, 32, window, nt);
        assert(table_bytes(window, nt) == bytes);
        assert(cap == 32 * (bytes <= 8192 ? 16 : 131072 / bytes));
        for (int m : {0, 1, 16, 17, 32, 33, 64, 128}) {
            auto shape = launch_shape(67, m, 1, p, 35, 0, false, cap, 32);
            assert(shape.mt == (m <= 16 ? 1 : m <= 32 || p == 2 ? 2 : 4));
            assert(shape.splits == (m && m <= 32 ? 4 : 1));
            assert(shape.blocks == shape.tiles);
        }
    }
    assert(launch_shape(4096, 1, 1, 1, 32, 0, false, 128, 32).splits == 4);
    assert(launch_shape(8192, 1, 1, 1, 32, 0, false, 128, 32).splits == 1);
    assert(launch_shape(64, 1, 1, 1, 31, 0, false, 128, 32).splits == 1);
    assert(launch_shape(65 * 64, 33, 1, 1, 32, 0, false, 64, 32).blocks == 65);
    for (int bm : {16, 32, 64}) {
        auto shape = launch_shape(65, 2101, 3, 1, 64, bm, false, 2, 1);
        assert(shape.splits == 1 && shape.mt * 16 == bm && shape.blocks == shape.items);
    }
    auto routed = launch_shape(64, 16, 16, 2, 64, 16, false, 16, 1);
    assert(routed.splits == 4 && routed.items == 16);
    assert(routed.routed_target == 4);
    assert(routed_slices(2, routed.routed_target, routed.splits) == 2);
    assert(routed_slices(4, routed.routed_target, routed.splits) == 1);
    // Three live experts occupy one M tile each. Check single coverage and full workgroup use.
    for (int capacity : {128, 256}) for (unsigned columns : {86u, 43u, 22u, 15u}) {
        auto plan = launch_shape(64 * columns, 15, 4, 1, 32, 16, false, capacity, 32);
        unsigned expected_plan = columns == 86 ? 2 : 4;
        unsigned splits = routed_slices(3 * columns, plan.routed_target, plan.splits);
        assert(plan.splits == expected_plan && splits == (columns >= 43 ? 1 : columns == 22 ? 2 : 4));
        int64_t expected_blocks = capacity / plan.splits;
        if (plan.tiles < expected_blocks) expected_blocks = plan.tiles;
        assert(plan.blocks == unsigned(expected_blocks));
        unsigned visits[4][3][86]{};
        unsigned active = 0;
        for (unsigned y = 0; y < unsigned(plan.splits); ++y) for (unsigned x = 0; x < plan.blocks; ++x) {
            auto block = slice_block(x, plan.blocks, y, plan.splits, splits);
            assert(block.width >= 3 && block.slice < splits);
            auto range = tile_range(block.x, block.width, 3);
            assert(range.item < 3);
            if (range.first >= columns) continue;
            ++active;
            for (unsigned t = range.first; t < columns; t += range.stride)
                ++visits[block.slice][range.item][t];
        }
        unsigned launched = plan.blocks * unsigned(plan.splits), live = 3 * columns * splits;
        assert(active == (launched < live ? launched : live));
        for (unsigned k = 0; k < splits; ++k) for (auto& row : visits[k])
            for (unsigned t = 0; t < columns; ++t) assert(row[t] == 1);
    }
    // Five blocks divide three M tiles into adjacent ranges of two, two and one.
    unsigned visits[3][7]{};
    for (unsigned block = 0; block < 5; ++block) {
        auto range = tile_range(block, 5, 3);
        assert(range.item == block / 2);
        for (unsigned n = range.first; n < 7; n += range.stride) ++visits[range.item][n];
    }
    for (auto& row : visits) for (auto count : row) assert(count == 1);
}
#else
#define TESSERA_RDNA_STANDALONE
#include "rdna_regdirect_bf16.cu"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
static bool gfx1151;

// gfx1151.wmma.ones_complement.v1 (tests/csrc/check_rdna_wmma_arith.py, #1873).
// Each atom has |incoming exact dot| + group mass <= mass. With eps = 2^-22,
// propagated error <= ((1 + eps)^groups - 1)*mass <= (groups + 1)*eps*mass for groups <= 256.
static float wmma_error(float dot, float mass, int groups) {
    return gfx1151 && mass > std::fabs(dot) ? 0x1p-22f * (groups + 1) * mass : 0.f;
}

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

static void exercise(int L, int E, int P, int NT, int M, int a_mode, bool dump_only = false, bool global_table = false, float limit = 2.117f, int G = 8, int N = 135, int expected_slices = 0, bool misalign = false) {
    const int T = (N + 63) / 64;
    const int K = 16 * G;
    const int top = E == 1 ? 1 : 3, routes = M * top, size = 1 << L;
    int bm = E == 1 ? 0 : (P == 1 && routes > 32 * E ? 64 : routes > 16 * E ? 32 : 16);
    int wgps = E == 1 || G >= 32 ? 32 : 1;
    auto shape = launch_shape(N, routes, E, P, G, bm, dump_only, resident_workgroups(16, wgps, L, NT), wgps);
    std::mt19937 gen(1049 + L);
    std::vector<int32_t> words, perm, sums;
    std::vector<int64_t> expert_offsets{0};
    std::vector<int16_t> seeds(E * T * P * G * 4 * 16);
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
                    if (!u) seeds[((((e * T + t) * P + p) * G + s) * 4 + b) * 16 + c] = state;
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
    a.words = w.ptr; a.expert_offsets = eo.ptr; a.kperm = kp.ptr; a.rate_offsets = rs.ptr;
    a.seeds = sd.ptr; a.tables = tab.ptr; a.dump = bytes.ptr;
    a.experts = E; a.table_experts = table_experts; a.rows = N; a.groups = G; a.window = L;
    a.routes = routes; a.top_k = top; a.a_row_mode = a_mode; a.limit = limit;
    if (dump_only) {
        check(launch(a, P, NT, true, nullptr, shape));
        equal("DUMP", bytes.read(), decoded);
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
    if (expected_slices) {
        assert(routes <= bm && G >= 32 && shape.splits == 4);
        assert(routed_slices(int64_t(prefix.back()) * T, shape.routed_target, shape.splits) == expected_slices);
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
    Buffer<float> partials(std::vector<float>(shape.splits == 1 ? 0 : shape.splits * P * routes * N, NAN));
    a.partials = partials.ptr;
    check(launch(a, P, NT, false, nullptr, shape));
    std::vector<std::vector<uint16_t>> results{out.read()};
    if (expected_slices) {
        auto raw = partials.read();
        auto used = expected_slices == 1 ? 0 : int64_t(expected_slices) * P * routes * N;
        if (used) assert(std::isfinite(raw.front()));
        assert(std::all_of(raw.begin() + used, raw.end(), [](float v) { return std::isnan(v); }));
    }
    if (shape.splits > 1) {
        for (int slices : {2, 1}) {
            check(hipMemcpy(out.ptr, expected.data(), expected.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
            shape.splits = slices;
            check(launch(a, P, NT, false, nullptr, shape));
            results.push_back(out.read());
        }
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
            float lo[2], hi[2];
            for (int p = 0; p < P; ++p) {
                float dot = 0, mass = 0;
                for (int k = 0; k < K; ++k) {
                    float product = f32(x[m * K + k]) * f32(decoded[((e * P + p) * N + n) * K + k]);
                    dot += product;
                    mass += std::fabs(product);
                }
                float error = wmma_error(dot, mass, G);
                float scale = scales[(e * P + p) * N + n];
                lo[p] = (dot - error) * scale;
                hi[p] = (dot + error) * scale;
            }
            int slot = pad + (P == 2 ? pos : flat) * N + n;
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
                check_bf16("unweighted down", slot, unweighted[slot], low, high);
                low *= weights[pos];
                high *= weights[pos];
            }
            for (const auto& result : results) check_bf16("projection", slot, result[slot], low, high);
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
    p.words = words.ptr; p.kperm = order.ptr; p.rate_offsets = rates.ptr; p.expert_offsets = offsets.ptr;
    p.seeds = seeds.ptr; p.tables = table.ptr; p.x = acts.ptr; p.w_scale = scale.ptr;
    p.experts = p.table_experts = p.rows = p.top_k = 1; p.window = 10; p.routes = M; p.groups = G;
    p.out = out.ptr; p.partials = partials.ptr;
    check(launch(p, 1, 1, false, nullptr, launch_shape(1, M, 1, 1, G, 0, false, 80, 20)));
    auto raw = partials.read();
    auto rounded = out.read();
    for (int m = 0; m < M; ++m) {
        float want = m == 1 ? 2.f : m == 2 ? -2.f : 0.f;
        float error = wmma_error(want, 2.f, G / 4);
        check_bf16("signed output", m, rounded[m], want - error, want + error);
        for (int slice = 0; slice < 4; ++slice) {
            float got = raw[slice*M + m], expected = slice == 0 ? want : 0.f;
            float bound = slice == 0 ? error : 0.f;
            bool valid = bound ? std::fabs(got - expected) <= bound :
                __builtin_bit_cast(uint32_t, got) == __builtin_bit_cast(uint32_t, expected);
            if (!valid) {
                std::fprintf(stderr, "signed partial slice=%d row=%d got %a expected %a +/- %a\n",
                             slice, m, got, expected, bound);
                std::exit(1);
            }
            if (bound) ++banded_comparisons;
            else ++exact_comparisons;
        }
    }
}

static void sums() {
    const std::vector<uint16_t> routed{bf16(1.f), bf16(16777216.f), bf16(1.f/256), bf16(1.f), 0, bf16(-16777216.f)};
    Buffer<uint16_t> r(routed), s({bf16(-1.f), bf16(2.f)}), o({0xdead, 0xdead});
    check(sum_routes(r.ptr, nullptr, o.ptr, 1, 3, 2, nullptr));
    equal("token_sum", o.read(), {bf16(1.f), bf16(0.f)});
    check(sum_routes(r.ptr, s.ptr, o.ptr, 1, 3, 2, nullptr));
    equal("token_sum_shared", o.read(), {bf16(0.f), bf16(2.f)});
}

int main(int argc, char** argv) {
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    std::printf("device=%s wave=%d\n", prop.gcnArchName, prop.warpSize);
    std::string arch = std::string(prop.gcnArchName).substr(0, 7);
    gfx1151 = arch == "gfx1151";
    if ((!gfx1151 && arch != "gfx1201") || prop.warpSize != 32 || argc != 2 || arch != argv[1]) return 1;
    for (int L : {10, 11, 12, 13, 14}) for (int P : {1, 2})
        for (int tables = 1; tables <= P; ++tables) exercise(L, 4, P, tables, 0, 0, true);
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
        exercise(L, 4, p, 1, 5, p == 1, false, false, INFINITY, 32, 2752, 1);
        exercise(L, 4, p, 1, 5, p == 1, false, false, INFINITY, 32, 1408, 2, p == 1);
    }
    signed_controls();
    sums();
    std::printf("PASS exact_comparisons=%zu banded_comparisons=%zu total_comparisons=%zu\n",
                exact_comparisons, banded_comparisons, exact_comparisons + banded_comparisons);
}

#endif
