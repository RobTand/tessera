#include "rdna_regdirect.cuh"
#include <cmath>
#include <cstddef>
#include <limits>

struct Bounds { float lo = INFINITY, hi = -INFINITY; };

// probe_atoms checks two FP32 epsilons per unit of absolute product mass on the actual GPU.
// A term traverses at most ceil(G/S) atoms and S-1 round-to-nearest FP32 adds.
static Bounds wmma_bounds(float dot, float mass, bool negative_zero, int k, int splits) {
    if (!std::isfinite(dot) || !std::isfinite(mass)) return {dot, dot};
    Bounds b{dot, dot};
    if (mass > std::abs(dot)) {
        int atoms = (k / 16 + splits - 1) / splits;
        constexpr double atom_error = 2.0 * std::numeric_limits<float>::epsilon();
        double t = atoms * atom_error + std::ldexp(double(splits - 1), -24);
        // gamma bounds the product of the successive (1 + error) factors.
        double radius = atoms == 1 && splits == 1 ? mass * t : mass * t / (1 - t);
        double lo = dot - radius, hi = dot + radius;
        b = {float(lo), float(hi)};
        if (b.lo < lo) b.lo = std::nextafter(b.lo, dot);
        if (b.hi > hi) b.hi = std::nextafter(b.hi, dot);
    }
    if (negative_zero && mass > 0) {
        b.lo = std::nextafter(b.lo, -INFINITY);
        b.hi = std::nextafter(b.hi, INFINITY);
    }
    return b;
}

#ifndef __HIPCC__
#include <cassert>
#include <initializer_list>
#include <vector>

// The Python device fixtures use this same host oracle for their CPU window replay.
extern "C" void rdna_wmma_bounds(size_t n, int k, int splits, const float* dot, const float* mass,
                                 const uint8_t* negative_zero, float* low, float* high) {
    for (size_t i = 0; i < n; ++i) {
        auto b = wmma_bounds(dot[i], mass[i], negative_zero[i], k, splits);
        low[i] = b.lo;
        high[i] = b.hi;
    }
}

extern "C" int rdna_lds_bytes(int window, int tables, int is_gfx1151, int dump) {
    return tessera::rdna::regdirect::lds_bytes(window, tables, is_gfx1151 != 0, dump != 0);
}

extern "C" void rdna_launch_checks() {
    using tessera::rdna::regdirect::launch_shape;
    for (int m : {1, 2, 4, 8, 16, 17, 32, 33, 64, 128}) {
        for (int p : {1, 2}) {
            auto shape = launch_shape(4096, m, 1, p, 256, 0, false, 256, 32);
            int mt = m <= 16 ? 1 : (m <= 32 || p == 2 ? 2 : 4);
            assert(shape.mt == mt);
            assert(shape.splits == (m <= 8 ? 8 : m <= 32 ? 4 : 1));
            assert(shape.tiles == 64 * ((m + 16 * mt - 1) / (16 * mt)));
            assert(shape.blocks == shape.tiles);
        }
    }
    assert(launch_shape(2048, 1, 1, 1, 256, 0, false, 256, 32).splits == 16);
    assert(launch_shape(8192, 1, 1, 1, 32, 0, false, 256, 32).splits == 4);
    assert(launch_shape(16384, 1, 1, 1, 32, 0, false, 256, 32).splits == 2);
    assert(launch_shape(4096, 1, 1, 1, 31, 0, false, 256, 32).splits == 1);
    assert(launch_shape(4096, 0, 1, 1, 32, 0, false, 256, 32).blocks == 0);
    assert(launch_shape(1024, 4, 16, 2, 128, 16, false, 256, 32).splits == 4);
    assert(launch_shape(2048, 4, 16, 1, 64, 16, false, 256, 32).splits == 4);
    assert(launch_shape(4096, 1, 1, 1, 256, 0, false, 160, 32).splits == 4);
    // The same 16 routes can occupy one, six, or sixteen expert tiles.
    auto routed = launch_shape(1024, 16, 16, 2, 128, 16, false, 160, 32);
    assert(routed.splits == 4);
    using tessera::rdna::regdirect::routed_slices;
    assert(routed_slices(16, routed.split_target, routed.splits) == 4);
    assert(routed_slices(96, routed.split_target, routed.splits) == 2);
    assert(routed_slices(256, routed.split_target, routed.splits) == 1);
    assert(routed_slices(16, routed.split_target, 2) == 2 && routed_slices(16, routed.split_target, 1) == 1);
    using tessera::rdna::regdirect::blocks_per_wgp;
    using tessera::rdna::regdirect::lds_bytes;
    static_assert(blocks_per_wgp(16, 65536, lds_bytes(14, 1, true, false)) == 4);
    static_assert(blocks_per_wgp(16, 65536, lds_bytes(14, 2, true, false)) == 2);
    static_assert(blocks_per_wgp(16, 65536, lds_bytes(14, 1, false, false)) == 8);
    static_assert(blocks_per_wgp(3, 65536, lds_bytes(14, 1, true, false)) == 3);
    auto small = launch_shape(2048, 16, 8, 1, 64, 16, false, 448, 32);
    assert(small.splits == 4 && small.split_target == 128);
    assert(routed_slices(32, small.split_target, small.splits) == 4);
    assert(routed_slices(96, small.split_target, small.splits) == 2);
    assert(routed_slices(256, small.split_target, small.splits) == 1);
    assert(launch_shape(2048, 64, 8, 1, 64, 16, false, 448, 32).splits == 1);
    assert(launch_shape(160 * 64, 16, 1, 1, 32, 0, false, 128, 32).blocks == 160);
    assert(launch_shape(256 * 64, 16, 1, 1, 32, 0, false, 128, 32).blocks == 128);
    for (int bm : {16, 32, 64}) {
        auto shape = launch_shape(4096, 2101, 3, 1, 64, bm, false, 256, 32);
        assert(shape.splits == 1 && shape.mt * 16 == bm);
        assert(shape.tiles >= 64 * ((2101 + bm - 1) / bm));
    }
    auto shape = launch_shape(65, 0, 3, 2, 32, 0, true, 256, 32);
    assert(shape.mt == 1 && shape.splits == 1 && shape.tiles == 6);
    for (unsigned routes : {1, 6, 177, 261}) {
        shape = launch_shape(17 * 64, routes, routes, 1, 128, 16, false, 256, 32);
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
}
int main() { rdna_launch_checks(); }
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

static void exercise(int L, int E, int P, int NT, int M, int a_mode, bool dump_only = false,
                     bool global_table = false, float limit = 2.117f, int G = 8, int N = 135,
                     bool rate4 = false, int guard = 1, bool positive = false, int budget = 0,
                     bool last_expert = false) {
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
    auto entry = kernel_for(L, P, NT, m_tiles(routes, P, bm, dump_only), dump_only);
    int bytes_per_block = lds_bytes(L, NT, gfx1151, dump_only);
    check(resident_workgroups(entry, processors, cu_lds, bytes_per_block, workgroups));
    auto shape = launch_shape(N, routes, E, P, G, bm, dump_only, budget ? budget : workgroups, processors);
    std::mt19937 gen(1049 + L);
    std::vector<int32_t> words, perm, sums;
    std::vector<int64_t> expert_offsets{0};
    std::vector<int16_t> seeds(E * T * P * G * 4 * 16);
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
    Buffer<uint8_t> tab(tables), bytes(std::vector<uint8_t>(decoded.size(), 0xad));
    Params a{};
    a.words = w.ptr; a.expert_offsets = eo.ptr; a.kperm = kp.ptr; a.rate_offsets = rs.ptr;
    a.seeds = sd.ptr; a.tables = tab.ptr; a.dump = bytes.ptr;
    a.experts = E; a.table_experts = table_experts; a.rows = N; a.groups = G; a.window = L;
    a.routes = routes; a.top_k = top; a.a_row_mode = a_mode; a.limit = limit;
    if (dump_only) {
        check(launch(a, P, NT, true, nullptr, shape, bytes_per_block));
        equal("DUMP", bytes.read(), decoded);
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
    if (positive && E > 1) {
        int splits = routed_slices(int64_t(prefix.back()) * T, shape.split_target, shape.splits);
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
    Buffer<float> partials(std::vector<float>(shape.splits == 1 ? 0 : shape.splits * P * routes * N, NAN));
    a.partials = partials.ptr;
    check(launch(a, P, NT, false, nullptr, shape, bytes_per_block));
    std::vector<std::vector<uint16_t>> outputs{out.read()};
    const int reserved = shape.splits;
    if (E > 1 && shape.splits > 1 && routed_slices(int64_t(prefix.back()) * T, shape.split_target, shape.splits) == 1) {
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
            if (positive || !gfx1151) equal("Split-K parity", outputs.back(), outputs.front());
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
                    float term = fp8(x[m * K + k]) * fp8(decoded[((e * P + p) * N + n) * K + k]);
                    dot[p] += term;
                    mass[p] += std::abs(term);
                    negzero[p] |= term == 0 && std::signbit(term);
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
                int cap = reserved >> j;
                int splits = E == 1 ? cap : routed_slices(int64_t(prefix.back()) * T, shape.split_target, cap);
                float ends[2][2]{};
                for (int p = 0; p < P; ++p) {
                    auto b = wmma_bounds(dot[p], mass[p], negzero[p], K, splits);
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
    p.words = w.ptr; p.kperm = perm.ptr; p.rate_offsets = rates.ptr; p.seeds = seed.ptr; p.expert_offsets = pos.ptr;
    p.x = acts.ptr; p.tables = tab.ptr; p.a_scale = p.w_scale = scale.ptr; p.out = out.ptr;
    p.experts = p.table_experts = p.top_k = p.groups = 1; p.rows = p.routes = 256; p.window = 10;
    int workgroups;
    int bytes_per_block = lds_bytes(10, 1, gfx1151, false);
    check(resident_workgroups(kernel<10, 1, 1, 4, false>, processors, cu_lds, bytes_per_block, workgroups));
    check(launch(p, 1, 1, false, nullptr, launch_shape(256, 256, 1, 1, 1, 0, false, workgroups, processors), bytes_per_block));
    equal("isolated OCP E4M3FN A x W", out.read(), want);
}

static void sums() {
    const std::vector<uint16_t> routed{bf16(1.f), bf16(16777216.f), bf16(1.f/256), bf16(1.f), 0, bf16(-16777216.f)};
    Buffer<uint16_t> r(routed), s({bf16(-1.f), bf16(2.f)}), o({0xdead, 0xdead});
    check(sum_routes(r.ptr, nullptr, o.ptr, 1, 3, 2, nullptr));
    equal("token_sum", o.read(), {bf16(1.f), bf16(0.f)});
    check(sum_routes(r.ptr, s.ptr, o.ptr, 1, 3, 2, nullptr));
    equal("token_sum_shared", o.read(), {bf16(0.f), bf16(2.f)});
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
    for (int budget : {8, 16, 32})
        exercise(14, 4, 2, 2, 4, 0, false, false, 1.75f, 32, 132, true, 4, false, budget);
    exercise(14, 4, 2, 2, 4, 0, false, false, 1.75f, 32, 132, true, 4, true, 64);
    exercise(14, 4, 1, 1, 20, 1, false, false, INFINITY, 32, 132, true, 4, true, 64, true);
    fp8_products();
    sums();
    std::printf("PASS exact_comparisons=%zu banded_comparisons=%zu peak_bf16_ulps=%d\n",
                exact_comparisons, banded_comparisons, peak_bf16_ulps);
}

#endif
