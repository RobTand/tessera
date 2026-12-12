#include "rdna_window_reader.cuh"
#ifdef __HIPCC__
#define TESSERA_RDNA_STANDALONE
#include "rdna_window.cu"
#endif
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>

using namespace tessera::rdna::window;

static size_t checks;
static void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); std::exit(1); }
}
static unsigned mix(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return x * 0x846ca68bu;
}

struct Stream {
    int k, rows, bits;
    std::vector<int> rates, perm, offsets;
    std::vector<Run> runs;
    std::vector<uint32_t> words, init, seeds, expected;
    Layout meta;

    Stream(int width, int rows, std::vector<int> rates, int variant, bool has_init, bool seeded)
        : k(rates.size()), rows(rows), bits(width), rates(rates), perm(k), offsets(k), expected(rows * k) {
        std::iota(perm.begin(), perm.end(), 0);
        if (variant % 2) std::reverse(perm.begin(), perm.end());
        std::stable_sort(perm.begin(), perm.end(), [&](int i, int j) { return rates[i] < rates[j]; });
        int stride = 0;
        for (int i = 0; i < k; ++i) {
            int col = perm[i], r = rates[col];
            if (!i || r != runs.back().rate) runs.push_back({r, i, 0, stride});
            ++runs.back().count;
            offsets[col] = stride;
            stride += 16 * r;
        }
        int tiles = (rows + 511) / 512;
        words.resize(tiles * stride);
        for (size_t i = 0; i < words.size(); ++i) words[i] = mix(i + uint32_t(variant) * 4751);
        auto mask = (1u << bits) - 1;
        if (has_init) {
            init.resize(k);
            for (int j = 0; j < k; ++j) init[j] = (j * 227 + 91) & mask;
        }
        if (seeded) {
            seeds.resize(tiles * k);
            for (size_t i = 0; i < seeds.size(); ++i) seeds[i] = mix(i + 829) & mask;
        }
        // Read the raw MSB-first stream one bit at a time. Retain history across words and tiles.
        for (int c = 0; c < k; ++c) {
            uint32_t reg = init.empty() ? 0 : init[c];
            for (int n = 0; n < rows; ++n) {
                int tile = n / 512;
                if (seeded && n % 512 == 0) reg = seeds[tile * k + c];
                for (int j = 0; j < rates[c]; ++j) {
                    int b = (n % 512) * rates[c] + j;
                    uint32_t word = words[tile * stride + offsets[c] + b / 32];
                    reg = (reg * 2 + ((word >> (31 - b % 32)) & 1)) & mask;
                }
                expected[n * k + c] = reg;
            }
        }
        meta = layout(perm.data(), k, runs.data(), int(runs.size()), bits);
        check(meta.tile_words == stride, "tile stride");
    }
    Wire wire() const {
        return {words.data(), init.empty() ? nullptr : init.data(), seeds.empty() ? nullptr : seeds.data(),
                meta.groups.data(), meta.tile_words, k};
    }
};

template<int F, int L> static void budget() {
    for (bool pair : {false, true}) for (bool distinct : {false, true}) {
        int entries = table_entries<F>(L, pair, distinct && pair);
        size_t bytes = entries * sizeof(Entry<F>) + (pair ? 2 : 1) * sizeof(DecodePanel<F>);
        check(bytes <= lds_bytes, "tables and decoded panels fit in LDS");
        if (pair && distinct && entries == 1 << L)
            check(bytes + entries * sizeof(Entry<F>) > lds_bytes, "distinct table fits only in global memory");
    }
}

template<int F, int Gfx> static void banks() {
    using W = tessera::rdna::WmmaLayout<Gfx>;
    for (bool fp8 : {false, true}) for (int e = 0; e < (fp8 ? 8 : W::input_elements); ++e) {
        int words[32];
        std::fill_n(words, 32, -1);
        for (int lane = 0; lane < 32; ++lane) {
            int k = fp8 ? tessera::rdna::wmma_k_fp8(lane, e) : W::wmma_k_bf16(lane, e);
            int row = WeightTuple<F>::row(W::wmma_c_col(lane));
            int word = DecodePanel<F>::index(row, k) * sizeof(Entry<F>) / 4, bank = word % 32;
            check(words[bank] == -1 || words[bank] == word, "WMMA LDS read conflicts with another word");
            words[bank] = word;
        }
    }
}
template<int L> static void host_checks() {
    for (int rate = 1; rate <= L; ++rate) {
        std::vector<int> rates(32, rate);
        for (int i = 16; i < 32; i += 3) rates[i] = 1;
        for (int variant = 0; variant < 3; ++variant) {
            Stream s(L, 1059, rates, variant, variant != 0, variant == 2);
            auto w = s.wire();
            for (int k = 0; k < s.k; ++k) {
                auto c = w.groups[k / 16].get(k % 16);
                for (int row = 0; row < s.rows; ++row) {
                    auto want = s.expected[row * s.k + k];
                    check(state<L>(w, c, row, k) == want, "global reader vs serial raw bits");
                }
            }
        }
    }
    budget<0, L>(); budget<1, L>(); budget<2, L>();
}

#ifdef __HIPCC__
#include "rdna_wmma_bounds.h"
constexpr int ar = family == 2 ? 2 : 1;  // The compact test wire uses row pairs.
// gfx1151 WMMA is exact only without signed cancellation or a -0 product (gfx1151.wmma.ones_complement.v1).
static bool banded;
static void hip(hipError_t rc) {
    if (rc != hipSuccess) { std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(rc)); std::exit(1); }
}
template<class T> struct Device {
    T* p = nullptr;
    explicit Device(const std::vector<T>& v) {
        if (v.empty()) return;
        hip(hipMalloc(&p, v.size() * sizeof(T)));
        hip(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    Device(const Device&) = delete;
    ~Device() { if (p) hip(hipFree(p)); }
    std::vector<T> read(size_t n) const {
        std::vector<T> v(n);
        if (n) hip(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
};

// Use host IEEE operations and independent codebooks for all expected values.
static float bf(uint16_t b) { return __builtin_bit_cast(float, uint32_t(b) << 16); }
static uint16_t bf16(float x) {
    auto b = __builtin_bit_cast(uint32_t, x);
    uint16_t hi = b >> 16, lo = b;
    return hi + (lo > 32768 || (lo == 32768 && (hi & 1)));
}
static float e4(uint8_t b) {
    int e = (b >> 3) & 15, m = b & 7;
    return std::copysign(e ? std::ldexp(float(8 + m), e - 10) : std::ldexp(float(m), -9), b & 128 ? -1.f : 1.f);
}
static float e2(uint8_t b) {
    constexpr float v[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    return (b & 8 ? -1.f : 1.f) * v[b & 7];
}
static const uint8_t fp8_values[] = {0xb8, 0x30, 0x40, 0xa8, 0x38, 0x20, 0xb0, 0x34};
static Code code(unsigned x) {
    if constexpr (family == 0) return bf16((int(x % 15) - 7) * .25f);
    if constexpr (family == 1) return fp8_values[x % 8];
    return uint8_t(x);
}
static std::vector<Code> table_for(int bits, unsigned key) {
    std::vector<Code> v(1 << bits);
    for (size_t i = 0; i < v.size(); ++i) v[i] = code(mix(i + key));
    return v;
}

struct Unit {
    Stream s;
    int n;
    std::vector<Code> table;
    std::vector<float> channel;
    std::vector<uint8_t> plane, lut;
    Device<uint32_t> words, init, seeds;
    Device<Group> groups;
    Device<Code> dt;
    Device<float> dc;
    Device<uint8_t> dp, dl;
    float global;
    static std::vector<float> channels(int n, int v) {
        std::vector<float> values(n);
        for (int i = 0; i < n; ++i) values[i] = ((i + v) % 11 + 1) * .125f;
        return values;
    }
    static std::vector<uint8_t> bytes(int n, int v, bool scale) {
        std::vector<uint8_t> values(n);
        for (int i = 0; i < n; ++i) values[i] = scale ? (48 + (i + v) % 16) : mix(i + 17 * v);
        return values;
    }
    Unit(int l, int n, const std::vector<int>& rates, int v)
        : s(l, n / ar, rates, v, v % 3 != 0, v % 3 == 2), n(n), table(table_for(l, v)),
          channel(channels(n, v)), plane(bytes(n / 2 * s.k / 16, v, false)), lut(bytes(16, v, true)),
          words(s.words), init(s.init), seeds(s.seeds), groups(s.meta.groups), dt(table), dc(channel),
          dp(plane), dl(lut), global(v % 2 ? 1.5f : .625f) {}
    Weight weight(const Unit& t, float ag) const {
        return {{words.p, init.p, seeds.p, groups.p, s.meta.tile_words, s.k}, t.dt.p,
                family == 2 ? static_cast<void*>(dp.p) : static_cast<void*>(dc.p), dl.p, global / ag};
    }
};

struct Inputs {
    int k;
    std::vector<Code> x;
    std::vector<float> scales;
    std::vector<uint8_t> gs;
    float global = 2.5f;
    Inputs(int m, int k, int key) : k(k), x(m * k / ar), scales(m), gs(m * k / 16) {
        for (size_t i = 0; i < x.size(); ++i) x[i] = code(mix(i + key));
        for (int i = 0; i < m; ++i) scales[i] = (i % 11 + 1) * .25f;
        for (size_t i = 0; i < gs.size(); ++i) gs[i] = 48 + mix(i + 3) % 16;
    }
    float value(int m, int col) const {
        Code b = x[(m * k + col) / ar];
        if constexpr (family == 0) return bf(b);
        if constexpr (family == 1) return e4(b);
        return e2((b >> (4 * (col % 2))) & 15);
    }
};

// Return the exact output before rounding, as a band on gfx1151. The oracle takes the longest
// WMMA chain over all K, as tests/test_rdna_window.py does; the scales are positive.
static RdnaWmmaBounds reference(const Inputs& a, const Unit& w, const Unit& t, int m, int n, bool fold) {
    float acc = 0, mass = 0;
    bool negative_zero = false;
    for (int g = 0; g < a.k / 16; ++g) {
        float dot = 0;
        float sa = e4(a.gs[m * (a.k / 16) + g]);
        int shift = (n % 2 == 0) ? 4 : 0;
        float sw = e4(w.lut[(w.plane[g * (w.n / 2) + n / 2] >> shift) & 15]);
        for (int i = 0; i < 16; ++i) {
            int k = 16 * g + i;
            Code b = t.table[w.s.expected[(n / ar) * a.k + k]];
            float av = a.value(m, k), bv = family == 2 ? e2((b >> shift) & 15) : family == 0 ? bf(b) : e4(b);
            float x = family == 2 ? av * sa : av, y = family == 2 ? bv * sw : bv;
            mass += std::abs(x * y);
            negative_zero |= rdna_negative_zero_product(x, y);
            if constexpr (family == 2) {
                if (fold) acc = std::fma(x, y, acc);
                else dot += av * bv;
            } else acc += av * bv;
        }
        if (family == 2 && !fold) acc = std::fma(dot, sa * sw, acc);
    }
    auto band = banded ? rdna_wmma_bounds_one(acc, mass, negative_zero, a.k, 1) : RdnaWmmaBounds{acc, acc};
    auto scale = [&](float v) {
        if (family == 2) return v * (w.global / a.global);
        if (family == 1) v *= a.scales[m];
        return v * w.channel[n];
    };
    return {scale(band.lo), scale(band.hi)};
}

// Store the BF16 range of f over the corners of the gate and up bands. Equal ends require equal bits,
// so -0 sorts below +0: corners of both signs admit either zero.
template<class F> static void store(std::vector<uint16_t>& lo, std::vector<uint16_t>& hi, size_t i,
                                    RdnaWmmaBounds gate, RdnaWmmaBounds up, F f) {
    auto below = [](float a, float b) { return a < b || (a == b && std::signbit(a) > std::signbit(b)); };
    float low = INFINITY, high = -INFINITY;
    for (float x : {gate.lo, gate.hi}) for (float h : {gate.lo, gate.hi}) for (float u : {up.lo, up.hi}) {
        float v = f(x, h, u);
        low = below(v, low) ? v : low;
        high = below(high, v) ? v : high;
    }
    lo[i] = bf16(low);
    hi[i] = bf16(high);
}

static void equal(const char* what, const std::vector<uint16_t>& got, const std::vector<uint16_t>& lo,
                  const std::vector<uint16_t>& hi) {
    for (size_t i = 0; i < lo.size(); ++i) {
        ++checks;
        if (got[i] != lo[i] && !(lo[i] != hi[i] && bf(lo[i]) <= bf(got[i]) && bf(got[i]) <= bf(hi[i]))) {
            std::fprintf(stderr, "%s[%zu] got %04x expected %04x..%04x\n", what, i, got[i], lo[i], hi[i]);
            std::exit(1);
        }
    }
}

static void projections(const Unit& g, const Unit& u, int m, Op op, bool shared, bool fold, bool dense) {
    int tk = dense ? 1 : 2, rows = m * tk, n = g.n, k = g.s.k, width = op == flat_pair ? 2 * n : n;
    Inputs a(!dense && op == down ? rows : m, k, 33);
    std::vector<int> order(rows), bounds(4);
    std::iota(order.begin(), order.end(), 0);
    auto expert = [](int i) { return i % 5 < 3 ? 2 : 0; };
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return expert(x) < expert(y); });
    bounds[1] = bounds[2] = std::count_if(order.begin(), order.end(), [&](int slot) { return expert(slot) == 0; });
    bounds[3] = rows;
    std::vector<float> rw(rows);
    for (int i = 0; i < rows; ++i) rw[i] = (i % 4 - 1) * .375f;
    Device<Code> x(a.x);
    Device<float> a_scale(a.scales), weight(rw);
    Device<uint8_t> a_groups(a.gs);
    // The kernels read the route_pack tables. The host plan above is the oracle.
    constexpr int bins = 4, widths = tessera::rdna::route_widths;
    std::vector<int> ids(rows);
    for (int i = 0; i < rows; ++i) ids[i] = expert(i);
    Device<int> flat(ids), slots(std::vector<int>(rows, -1)), offsets(std::vector<int>(bins, -1)),
        prefixes(std::vector<int>(widths * bins, -1)), peak(std::vector<int>(1, -2));
    Device<float> sorted_rw(rw);
    Device<uint8_t> valid(std::vector<uint8_t>(1));
    tessera::rdna::RoutePack route{};
    route.ids = flat.p; route.weights = weight.p; route.offsets = offsets.p; route.sorted = slots.p;
    route.rw = sorted_rw.p; route.prefixes = prefixes.p; route.valid = reinterpret_cast<bool*>(valid.p);
    route.peak = peak.p; route.routes = rows; route.bins = bins; route.key_bits = 2;
    hip(tessera::rdna::route_pack(route, nullptr));
    check(offsets.read(bins) == bounds && slots.read(rows) == order && valid.read(1)[0] == 1,
          "device route offsets and sorted slots vs host plan");
    std::vector<uint16_t> lo(rows * width, 0x7fc1), hi = lo;
    Device<uint16_t> out(lo);
    Projection p{x.p, family == 2 ? static_cast<const void*>(a_groups.p) : static_cast<const void*>(a_scale.p),
                 dense ? nullptr : slots.p, !dense && op == down ? weight.p : nullptr, out.p, nullptr,
                 rows, n, k, tk, op, op == down && !dense ? sorted : token, 1.75f};
    int mt = m_tiles(m, op != down);
    Work work{};
    work.count = dense ? 1 : 3;
    std::vector<Expert> experts(work.count);
    std::vector<int> prefix{0};
    for (int e = 0; e < work.count; ++e) {
        auto& gate = e == 2 ? u : g;
        auto& up = e == 2 ? g : u;
        auto& upt = shared ? gate : up;
        int first = dense ? 0 : bounds[e], end = dense ? rows : bounds[e + 1];
        experts[e] = {gate.weight(gate, a.global), up.weight(upt, a.global), 1 << gate.s.bits};
        work.table_capacity = std::max(work.table_capacity, table_entries<family>(gate.s.bits, op != down,
                                                                                  op != down && !shared));
        prefix.push_back(prefix.back() + (end - first + mt * 16 - 1) / (mt * 16));
        for (int pos = dense ? 0 : bounds[e]; pos < (dense ? rows : bounds[e + 1]); ++pos) {
            int slot = dense ? pos : order[pos], in = p.source == sorted ? pos : slot / tk;
            for (int j = 0; j < n; ++j) {
                auto g_band = reference(a, gate, gate, in, j, fold);
                float r = dense ? 1.f : rw[slot];
                if (op == down) store(lo, hi, slot * n + j, g_band, g_band, [&](float x, float, float) { return x * r; });
                else {
                    auto u_band = reference(a, up, upt, in, j, fold);
                    if (op == flat_pair) {
                        store(lo, hi, slot * width + j, g_band, g_band, [](float x, float, float) { return x; });
                        store(lo, hi, slot * width + n + j, g_band, u_band, [](float, float, float u) { return u; });
                    } else store(lo, hi, pos * n + j, g_band, u_band, [&](float x, float h, float u) {
                        // The sigmoid denominator is monotone in the gate, so the corners bound SwiGLU.
                        float z = std::min(bf(bf16(x)), p.limit), d = std::min(bf(bf16(h)), p.limit);
                        return z / (1.f + std::exp(-d)) * std::clamp(bf(bf16(u)), -p.limit, p.limit);
                    });
                }
            }
        }
    }
    work.blocks = prefix.back();
    work.dense = experts.front();
    Device<Expert> desc(experts);
    if (!dense) {
        int row = (__builtin_ctz(mt) + 1) * bins;  // Prefix row r holds the blocks of width 8 << r.
        auto planned = prefixes.read(widths * bins);
        check(std::equal(prefix.begin(), prefix.end(), planned.begin() + row), "device route M-block prefix vs host plan");
        work.experts = desc.p;
        work.offsets = offsets.p;
        work.prefix = prefixes.p + row;
    }
    split_work(work, p, op == down ? 1 : 2);
    Device<float> partials(std::vector<float>((work.slices > 1 || work.parts == 4) ? int64_t(work.slices) * rows * n * (op != down ? 2 : 1) : 0));
    p.partials = partials.p;
    if (fold) {
        if constexpr (family == 2) launch<true>(p, work, mt, 1, nullptr);
    } else launch<false>(p, work, mt, 1, nullptr);
    hip(hipGetLastError());
    equal("projection", out.read(lo.size()), lo, hi);
}

static void sums() {
    int width = 20, top = 3;
    std::vector<uint16_t> r(2 * top * width), sh(2 * width, bf16(-1.f));
    for (int i = 0; i < width; ++i) {
        r[i] = bf16(16777216.f); r[width + i] = bf16(1); r[2 * width + i] = bf16(-16777216.f);
        r[3 * width + i] = bf16(1); r[4 * width + i] = bf16(1.f / 256);
    }
    Device<uint16_t> routed(r), shared(sh), out(sh);
    for (bool add : {false, true}) {
        sum_kernel<<<1, threads>>>(routed.p, add ? shared.p : nullptr, out.p, 2 * width, width, top);
        hip(hipGetLastError());
        std::vector<uint16_t> want(2 * width, bf16(add ? 0 : 1));
        std::fill_n(want.begin(), width, bf16(add ? -1 : 0));
        equal("ordered sum", out.read(want.size()), want, want);
    }
    // Exercise grid-stride sum_kernel when gridDim.x < ceil(count / threads).
    constexpr int stride_tokens = 3, stride_top = 2, stride_width = 130;
    std::vector<uint16_t> sr(stride_tokens * stride_top * stride_width), swant(stride_tokens * stride_width);
    for (int t = 0; t < stride_tokens; ++t) for (int c = 0; c < stride_width; ++c) {
        float a = float((t * 17 + c) % 13 - 6) * 0.25f, b = float((t * 7 + c * 3) % 11 - 5) * 0.5f;
        sr[(t * stride_top + 0) * stride_width + c] = bf16(a);
        sr[(t * stride_top + 1) * stride_width + c] = bf16(b);
        swant[t * stride_width + c] = bf16(a + b);
    }
    Device<uint16_t> dsr(sr), dso(std::vector<uint16_t>(swant.size(), 0xdead));
    sum_kernel<<<1, threads>>>(dsr.p, nullptr, dso.p, int64_t(swant.size()), stride_width, stride_top);
    hip(hipGetLastError());
    equal("grid-stride sum", dso.read(swant.size()), swant, swant);
}

template<bool Fold> __global__ void probe(const Code* a, const Code* b, float* out) {
#if defined(__HIP_DEVICE_COMPILE__)
    using M = Matrix<Fold>;
    tessera::rdna::F32Fragment c{};
    for (int g = 0; g < 4; ++g) {
        int first = blockIdx.x * 64 + g * 16;
        auto af = M::fragment([&](int k) { return a[first + k]; }, 1.f);
        auto wf = M::fragment([&](int k) { return b[first + k]; }, 1.f);
        if constexpr (family == 2 && !Fold) c += M::mma(af, wf, tessera::rdna::F32Fragment{});
        else c = M::mma(af, wf, c);
    }
    out[blockIdx.x * 32 + threadIdx.x] = c[0];
#endif
}

static void arithmetic_probes() {
    std::vector<Code> a, b;
    std::vector<float> expected;
    auto next = [&](float value) {
        a.resize(a.size() + 64); b.resize(b.size() + 64);
        expected.insert(expected.end(), 32, value);
        return int(a.size() - 64);
    };
    if constexpr (family == 2) {
        // Put the quarter product at each K. Put opposite 36s on either side of it in the cyclic order.
        for (int pos = 0; pos < 64; ++pos) for (int sign : {0, 8}) {
            int i = next(.25f);
            a[i + pos] = b[i + pos] = 1;
            a[i + (pos + 63) % 64] = 7 | sign;
            a[i + (pos + 1) % 64] = 7 | (8 - sign);
            b[i + (pos + 63) % 64] = b[i + (pos + 1) % 64] = 7;
        }
    } else if constexpr (family == 1) {
        for (int sub = 1; sub <= 7; ++sub) for (uint8_t other : {1, 7, 0x38, 0xb8}) {
            for (bool swap : {false, true}) {
                int i = next(e4(sub) * e4(other));
                a[i + sub] = swap ? other : sub; b[i + sub] = swap ? sub : other;
            }
        }
    }
    if (a.empty()) return;
    // The family 2 probe cancels opposite 36s. On gfx1151 the oracle bounds the residual over four atoms.
    std::vector<RdnaWmmaBounds> bands;
    for (size_t block = 0; block < a.size(); block += 64) {
        float mass = 0, dot = expected[block / 2];
        bool negative_zero = false;
        for (size_t i = block; i < block + 64; ++i) {
            float x = family == 2 ? e2(a[i]) : e4(a[i]), y = family == 2 ? e2(b[i]) : e4(b[i]);
            mass += std::abs(x * y);
            negative_zero |= rdna_negative_zero_product(x, y);
        }
        bands.insert(bands.end(), 32, banded ? rdna_wmma_bounds_one(dot, mass, negative_zero, 64, 1)
                                             : RdnaWmmaBounds{dot, dot});
    }
    Device<Code> da(a), db(b);
    Device<float> out(std::vector<float>(expected.size(), std::nanf("")));
    for (bool fold : {false, true}) {
        if (fold) {
            if constexpr (family == 2) probe<true><<<a.size() / 64, 32>>>(da.p, db.p, out.p);
            else continue;
        } else probe<false><<<a.size() / 64, 32>>>(da.p, db.p, out.p);
        hip(hipGetLastError());
        auto got = out.read(expected.size());
        for (size_t i = 0; i < got.size(); ++i)
            check(bands[i].lo <= got[i] && got[i] <= bands[i].hi, "matrix arithmetic probe");
    }
}

static void hardware() {
    hipDeviceProp_t p{};
    hip(hipGetDeviceProperties(&p, 0));
    auto arch = std::string(p.gcnArchName).substr(0, std::string(p.gcnArchName).find(':'));
    check((arch == "gfx1151" || arch == "gfx1201") && p.warpSize == 32, "target device and wave size");
    banded = arch == "gfx1151";
    std::printf("device=%s family=%d wave=%d\n", arch.c_str(), family, p.warpSize);
    sums();
    arithmetic_probes();
    const std::vector<int> ms{0, 1, 5, 8, 9, 17, 33};
    Unit narrow(10, 516, std::vector<int>(32, 3), 1), wide(14, 516, std::vector<int>(32, 4), 2);
    projections(narrow, wide, 33, down, false, false, false);
    for (int l : {10, 11, 12, 13, 14}) {
        const bool full = l == 12 || l == 14;
        for (int pattern = 0; pattern < (full ? 8 : 1); ++pattern) {
            std::vector<int> rates(32);
            for (int i = 0; i < 32; ++i) {
                const int uniform[] = {1, 2, 3, 4, 8};
                rates[i] = pattern < 5 ? uniform[pattern] : pattern == 7 ? 1 + (i % 8)
                                       : (i % 3 ? 4 : pattern == 5 ? 3 : 2);
            }
            int n = 512 * ar + 4;
            Unit g(l, n, rates, pattern);
            std::rotate(rates.begin(), rates.begin() + 1, rates.end());
            Unit u(l, n, rates, pattern + 1);
            for (int m : ms) {
                for (bool fold : {false, true}) {
                    if (fold && family != 2) continue;
                    projections(g, u, m, down, false, fold, true);
                    projections(g, u, m, down, false, fold, false);
                    for (bool shared : {false, true}) {
                        projections(g, u, m, flat_pair, shared, fold, false);
                        projections(g, u, m, swiglu, shared, fold, false);
                    }
                }
            }
        }
        if constexpr (family == 0) {
            std::vector<int> rates(32);
            for (int i = 0; i < 32; ++i) rates[i] = 1 + i % l;
            Unit high(l, 516, rates, 5);
            for (int m : {1, 9}) projections(high, high, m, down, false, false, true);
        }
    }
}
#endif

int main() {
    static_assert(sum_grid_x(0, INT32_MAX) == 0u && sum_grid_x(1, 0) == 0u);
    static_assert(sum_grid_x(1, INT32_MAX) == 1u && sum_grid_x(128, INT32_MAX) == 1u && sum_grid_x(129, INT32_MAX) == 2u);
    static_assert(sum_grid_x(33'554'431LL * 128, INT32_MAX) == 33'554'431u);
    static_assert(sum_grid_x(33'554'431LL * 128 + 1, INT32_MAX) == 33'554'431u);
    static_assert(sum_grid_x(int64_t(INT32_MAX) * 128, INT32_MAX) == 33'554'431u);
    static_assert(sum_grid_x(33'554'431LL * 128, 1000) == 1000u);
    banks<0, 11>(); banks<0, 12>(); banks<1, 11>(); banks<1, 12>(); banks<2, 11>(); banks<2, 12>();
    host_checks<10>(); host_checks<11>(); host_checks<12>(); host_checks<13>(); host_checks<14>();
#ifdef __HIPCC__
    hardware();
#endif
    std::printf("%zu checks passed\n", checks);
}
