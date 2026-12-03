#include "rdna_quant.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#ifdef __HIPCC__
#include <hip/hip_bfloat16.h>
#endif

using namespace tessera::rdna;

static size_t checks;

static void equal(const char* name, size_t i, uint64_t got, uint64_t want) {
    ++checks;
    if (got != want) {
        std::fprintf(stderr, "%s[%zu] got 0x%llx, expected 0x%llx\n", name, i,
                     (unsigned long long)got, (unsigned long long)want);
        std::exit(1);
    }
}

static float e4_value(int b) {
    int mag = b & 127, exp = mag >> 3, frac = mag & 7;
    float value = mag == 127 ? std::numeric_limits<float>::quiet_NaN()
                  : exp ? std::ldexp(float(8 + frac), exp - 10) : std::ldexp(float(frac), -9);
    return std::copysign(value, b & 128 ? -1.f : 1.f);
}

constexpr int frozen_width = 64;

static int dump_two_term_rows() {
    uint32_t bits;
    while (std::scanf("%x", &bits) == 1) {
        float x[frozen_width];
        x[0] = __builtin_bit_cast(float, bits << 16);
        float peak = std::fabs(x[0]);
        for (int col = 1; col < frozen_width; ++col) {
            if (std::scanf("%x", &bits) != 1) return 2;
            x[col] = __builtin_bit_cast(float, bits << 16);
            peak = std::max(peak, std::fabs(x[col]));
        }
        for (int term = 0; term < 2; ++term) {
            float scale = two_term_row_scale(peak);
            std::printf("%u", __builtin_bit_cast(uint32_t, scale));
            peak = 0.f;
            for (float& v : x) {
                uint8_t q = two_term_encode(v, scale);
                std::printf(" %u", q);
                v = two_term_residual(v, q, scale);
                peak = std::max(peak, std::fabs(v));
            }
            std::puts("");
        }
    }
    return 0;
}

static constexpr std::array<float, 8> e2 = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
static const auto e4 = [] {
    std::array<float, 127> grid{};
    for (int i = 0; i < 127; ++i) grid[i] = e4_value(i);
    return grid;
}();

template<size_t N>
static uint8_t nearest(float x, const std::array<float, N>& grid) {
    const int sign = std::signbit(x) ? (N == 8 ? 8 : 128) : 0;
    if (std::isnan(x)) return N == 8 ? 7 : (sign | 127);
    double a = std::fabs(x);
    for (size_t i = 1; i < N; ++i) {
        double mid = (grid[i - 1] + grid[i]) * .5;
        if (a < mid || (a == mid && i % 2)) return sign | (i - 1);
    }
    return sign | (N - 1);
}

struct Observation {
    uint16_t half, nib_half;
    uint32_t single, four;
    uint64_t eight, four_half, lo_half, hi_half;
    uint8_t nib_byte, fp8, fp4, scale;
};

static TESSERA_RDNA_HD Observation observe(uint8_t b, float x, uint32_t word) {
    auto h = unpack8_e2m1_to_fp16(word);
    return {e4m3fn_to_fp16_bits(b), e2m1_to_fp16_bits(b),
            __builtin_bit_cast(uint32_t, e4m3fn_byte_to_f32(b)), unpack4_e2m1_to_e4m3fn(word),
            unpack8_e2m1_to_e4m3fn(word), unpack4_e2m1_to_fp16(word), h.lo, h.hi,
            e2m1_to_e4m3fn_byte(b), f32_to_ocp_e4m3fn_rne(x), f32_to_e2m1_rne(x),
            f32_to_ue4m3_rne(x)};
}

static float nib_value(unsigned n) {
    return std::copysign(e2[n & 7], n & 8 ? -1.f : 1.f);
}

static void check_observation(const Observation& y, size_t i, float x, uint32_t word) {
    uint8_t b = i;
    float value = e4_value(b), nibble = nib_value(b);
    equal("decode-half", b, y.half, __builtin_bit_cast(uint16_t, (_Float16)value));
    equal("decode-single", b, y.single, __builtin_bit_cast(uint32_t, value));
    equal("nib-half", b, y.nib_half, __builtin_bit_cast(uint16_t, (_Float16)nibble));
    equal("nib-byte", b, y.nib_byte, nearest(nibble, e4));
    equal("encode-fp8", i, y.fp8, nearest(x, e4));
    equal("encode-fp4", i, y.fp4, nearest(x, e2));
    equal("encode-scale", i, y.scale, std::isnan(x) ? 0x7fu : nearest(x > 0.f ? x : 0.f, e4));
    for (int j = 0; j < 8; ++j) {
        float n = nib_value(word >> (4 * j));
        uint16_t half = __builtin_bit_cast(uint16_t, (_Float16)n);
        if (j < 4) {
            equal("four bytes", i, uint8_t(y.four >> (8 * j)), nearest(n, e4));
            equal("four halves", i, uint16_t(y.four_half >> (16 * j)), half);
        }
        equal("eight bytes", i, uint8_t(y.eight >> (8 * j)), nearest(n, e4));
        equal("eight halves", i, uint16_t((j < 4 ? y.lo_half : y.hi_half) >> (16 * (j % 4))), half);
    }
}

template<size_t N>
static void add_edges(std::vector<float>& xs, const std::array<float, N>& grid) {
    for (size_t i = 0; i < N; ++i) {
        float mid = i ? (grid[i - 1] + grid[i]) * .5f : 0.f;
        for (float a : {grid[i], mid, std::nextafter(mid, 0.f), std::nextafter(mid, INFINITY)})
            for (float sign : {1.f, -1.f}) xs.push_back(std::copysign(a, sign));
    }
}

static constexpr int strided_k[2][8] = {{0, 1, 2, 3, 8, 9, 10, 11}, {4, 5, 6, 7, 12, 13, 14, 15}};

template<int Arch, int Bits>
static void check_panel() {
    using Layout = WmmaLayout<Arch>;
    // Each word is shared by 32/Bits consecutive values. LDS has 32 four-byte banks.
    bool slot[256] = {};
    for (int row = 0; row < 16; ++row) for (int k = 0; k < 16; ++k) {
        int w = lds_panel_word<Bits>(row, k), shift = lds_panel_shift<Bits>(k);
        equal("panel bounds", k, w >= 0 && w < 8 * Bits && shift == k % (32 / Bits) * Bits, 1);
        int index = w * (32 / Bits) + shift / Bits;
        equal("unique panel element", index, slot[index], 0);
        slot[index] = true;
    }
    for (bool fp8 : {false, true}) {
        if (Arch == 11 && fp8) continue;
        for (int e = 0; e < (Arch == 11 ? 16 : 8); ++e) {
            int bank_word[32];
            std::fill_n(bank_word, 32, -1);
            for (int lane = 0; lane < 32; ++lane) {
                int h = lane / 16, u = lane % 16;
                int k = fp8 ? wmma_k_fp8(lane, e) : Layout::wmma_k_bf16(lane, e);
                int want = Arch == 11 ? e : fp8 ? 8 * h + e : strided_k[h][e];
                equal("K", lane, k, want);
                if (!fp8) equal("FP16 K", lane, Layout::wmma_k_fp16(lane, e), want);
                if (e < 8) {
                    equal("C row", lane, Layout::wmma_c_row(lane, e), Arch == 11 ? 2 * e + h : 8 * h + e);
                    equal("C column", lane, Layout::wmma_c_col(lane), u);
                }
                int word = lds_panel_word<Bits>(u, k);
                int& seen = bank_word[word % 32];
                equal("LDS bank or broadcast", lane, seen == -1 || seen == word, 1);
                seen = word;
            }
        }
    }
}

struct SwigluCase {
    uint16_t gate, up;
    float limit;
};

static const std::array<SwigluCase, 13> swiglu_cases = {{
    {0x3fc0u, 0xc000u, 7.f},                      // finite inside limit: g=1.5, u=-2.0
    {0x4080u, 0x3f80u, 2.f},                      // gate > +limit clamped to +limit
    {0xc080u, 0x3f80u, 2.f},                      // gate < -limit stays unclamped
    {0x3f80u, 0x4080u, 2.f},                      // up > +limit clamped to +limit
    {0x3f80u, 0xc080u, 2.f},                      // up < -limit clamped to -limit
    {0x42c8u, 0xc2c8u, INFINITY},                 // +inf limit leaves finite values unclamped
    {0x7f80u, 0x3f80u, 2.f},                      // +inf gate clamped to +limit
    {0xc2c8u, 0x3f80u, 2.f},                      // large negative gate (-100) saturates to -0
    {0xff80u, 0x3f80u, 2.f},                      // -inf gate -> -inf/+inf -> canonical NaN
    {0x7fc0u, 0x4000u, 2.f},                      // quiet NaN gate preserved through clamp
    {0x3f80u, 0x7fffu, 2.f},                      // canonical NaN up preserved through clamp
    {0xffc1u, 0x4000u, 2.f},                      // negative payload NaN gate preserved
    {0x7f81u, 0xff81u, 2.f},                      // signaling NaN gate and up preserved
}};

static const std::array<uint32_t, 20> bf16_edge_bits = {{
    0x00000000u, 0x80000000u,                     // +0.0, -0.0
    0x00008000u, 0x00008001u, 0x00018000u,        // +subnormal ties/rounding
    0x80008000u, 0x80008001u, 0x80018000u,        // -subnormal ties/rounding
    0x3f807fffu, 0x3f808000u, 0x3f808001u,        // even-LSB tie down, above tie up
    0x3f817fffu, 0x3f818000u, 0x3f818001u,        // odd-LSB tie up
    0xbf808000u, 0xbf818000u,                     // negative ties-to-even
    0x7f7f7fffu, 0x7f7f8000u,                     // max finite vs overflow to +inf
    0x7f800001u, 0xffc01234u,                     // signaling NaN, negative payload NaN
}};

static uint16_t ref_round_bf16(uint32_t u) {
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fffu;
    uint16_t hi = uint16_t(u >> 16), lo = uint16_t(u);
    return uint16_t(hi + (lo > 0x8000u || (lo == 0x8000u && (hi & 1u))));
}

static uint16_t ref_swiglu_bf16(SwigluCase c) {
    float g = __builtin_bit_cast(float, uint32_t(c.gate) << 16);
    float u = __builtin_bit_cast(float, uint32_t(c.up) << 16);
    if (std::isnan(g) || std::isnan(u)) return 0x7fffu;
    if (g > c.limit) g = c.limit;
    if (u > c.limit) u = c.limit;
    if (u < -c.limit) u = -c.limit;
    float y = (g / (1.f + std::exp(-g))) * u;
    return ref_round_bf16(__builtin_bit_cast(uint32_t, y));
}

static void check_bf16_and_swiglu_host() {
    for (uint32_t b = 0; b < 65536u; ++b) {
        uint16_t h = uint16_t(b);
        float w = widen(h);
        equal("widen", b, __builtin_bit_cast(uint32_t, w), b << 16);
        equal("round-bf16-id", b, round_bf16(w), (b & 0x7fffu) > 0x7f80u ? 0x7fffu : b);
    }
    for (size_t i = 0; i < bf16_edge_bits.size(); ++i) {
        float x = __builtin_bit_cast(float, bf16_edge_bits[i]);
        equal("round-bf16-edge", i, round_bf16(x), ref_round_bf16(bf16_edge_bits[i]));
    }
    for (size_t i = 0; i < swiglu_cases.size(); ++i) {
        const auto c = swiglu_cases[i];
        float out = swiglu_bf16(c.gate, c.up, c.limit);
        uint16_t want = ref_swiglu_bf16(c);
        if (want == 0x7fffu) {
            equal("swiglu-nan", i, std::isnan(out), 1u);
            equal("swiglu-nan-bf16", i, round_bf16(out), 0x7fffu);
        } else {
            equal("swiglu-bf16", i, round_bf16(out), want);
        }
    }
    // Verify negative gate below -limit is NOT clamped to -limit.
    float unclamped = swiglu_bf16(0xc080u, 0x3f80u, 2.f);
    float at_neg_limit = swiglu_bf16(0xc000u, 0x3f80u, 2.f);
    equal("swiglu-neg-gate-unclamped", 0, std::fabs(unclamped) < std::fabs(at_neg_limit), 1u);
}

#ifdef __HIPCC__
static void hip_ok(hipError_t status) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(status));
        std::exit(1);
    }
}

template<class T> struct Buffer {
    std::vector<T> host;
    T* device = nullptr;
    explicit Buffer(size_t n) : host(n) { if (n) hip_ok(hipMalloc(&device, n * sizeof(T))); }
    ~Buffer() { if (device) hip_ok(hipFree(device)); }
    void put() { if (device) hip_ok(hipMemcpy(device, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice)); }
    void get() { if (device) hip_ok(hipMemcpy(host.data(), device, host.size() * sizeof(T), hipMemcpyDeviceToHost)); }
};

__global__ void inspect(const float* x, Observation* y, unsigned size) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) y[i] = observe(i, x[i], i * 0x7654321u);
}

__global__ void inspect_bf16_swiglu(const uint32_t* edge_bits, uint16_t* edge_out, unsigned edge_n,
                                    const SwigluCase* cases, uint16_t* swiglu_out, unsigned case_n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < edge_n) edge_out[i] = round_bf16(__builtin_bit_cast(float, edge_bits[i]));
    if (i < case_n) swiglu_out[i] = round_bf16(swiglu_bf16(cases[i].gate, cases[i].up, cases[i].limit));
}

__global__ void shifts(unsigned* out) {
    unsigned lane = threadIdx.x, delta = blockIdx.x;
    out[64 * delta + lane] = wave32_shfl_up(lane, delta);
    out[64 * delta + 32 + lane] = halfwave16_shfl_up(lane, delta % 16);
}

enum class Kind { bf16, fp16, fp8 };

template<Kind kind>
__global__ void one_hot(float* out) {
#if defined(__HIP_DEVICE_COMPILE__)
    unsigned lane = threadIdx.x, u = lane % 16, h = lane / 16;
    unsigned triple = blockIdx.x, m = triple >> 8, n = (triple >> 4) & 15, k = triple & 15;
    F32Fragment d{};
    for (int e = 0; e < 8; ++e) {
#if defined(TESSERA_RDNA_GFX12)
        unsigned row = 8 * h + e;
#else
        unsigned row = 2 * e + h;
#endif
        d[e] = float(16 * row + u);
    }
    if constexpr (kind == Kind::fp8) {
#if defined(TESSERA_RDNA_GFX12)
        uint64_t a = 0, b = 0;
        for (int e = 0; e < 8; ++e) {
            if (u == m && wmma_k_fp8(lane, e) == k) a |= uint64_t(0x38) << (e * 8);
            if (u == n && h * 8 + e == k) b |= uint64_t(0x38) << (e * 8);
        }
        d = wmma_f32_fp8(a, b, d);
#else
        return;
#endif
    } else {
        Bf16Fragment ab{}, bb{};
        Fp16Fragment af{}, bf{};
        for (int e = 0; e < Wmma::input_elements; ++e) {
#if defined(TESSERA_RDNA_GFX12)
            constexpr int physical[2][8] = {{0, 1, 2, 3, 8, 9, 10, 11}, {4, 5, 6, 7, 12, 13, 14, 15}};
            int anchor = physical[h][e];
#else
            int anchor = e;
#endif
            bool rhs = u == n && anchor == k;
            if constexpr (kind == Kind::bf16) {
                ab[e] = u == m && Wmma::wmma_k_bf16(lane, e) == k ? 0x3f80 : 0;
                bb[e] = rhs ? 0x3f80 : 0;
            } else {
                af[e] = u == m && Wmma::wmma_k_fp16(lane, e) == k;
                bf[e] = rhs;
            }
        }
        if constexpr (kind == Kind::bf16) d = wmma_f32_bf16(ab, bb, d);
        else d = wmma_f32_fp16(af, bf, d);
    }
    for (int e = 0; e < 8; ++e) {
        int row = Wmma::wmma_c_row(lane, e), col = Wmma::wmma_c_col(lane);
        out[triple * 256 + row * 16 + col] = d[e];
    }
#endif
}

template<Kind kind>
static void check_wmma() {
    Buffer<float> out(4096 * 256);
    hip_ok(hipMemset(out.device, 0xff, out.host.size() * sizeof(float)));
    one_hot<kind><<<4096, 32>>>(out.device);
    hip_ok(hipGetLastError());
    out.get();
    for (int t = 0; t < 4096; ++t)
        for (int c = 0; c < 256; ++c)
            equal("one-hot WMMA", t * 256 + c, out.host[t * 256 + c] == c + (c == t / 16), true);
}

template<class T>
static void check_fp8_rows(int k) {
    constexpr int rows = 8;
    Buffer<T> x(rows * k);
    Buffer<uint8_t> q(rows * k);
    Buffer<float> scale(rows);
    for (int r = 0; r < rows; ++r) for (int j = 0; j < k; ++j) {
        int i = j % 126;
        float v = r == 0 ? 0.f : r == 1 ? std::ldexp(float(j % 9), -22)
                  : r == 2 ? std::ldexp(float(j % 7), -11)
                  : r == 3 ? (e4[i] + e4[i + 1]) * .375f
                  : float((j * 37) % 315) * (r == 4 ? 1.25f : .75f);
        if (r == 3 && j == k - 1) v = 336.f;
        if (j == k / 2 && r >= 6) v = r == 6 ? NAN : INFINITY;
        x.host[r * k + j] = T(std::copysign(v, j % 2 ? -1.f : 1.f));
    }
    x.put();
    rdna_fp8_per_token_dynamic_kernel<T><<<rows, 256>>>(x.device, q.device, scale.device, k);
    hip_ok(hipGetLastError());
    scale.get();
    q.get();
    for (int r = 0; r < rows; ++r) {
        float a = 0;
        for (int j = 0; j < k; ++j) a = std::max(a, std::fabs(float(x.host[r * k + j])));
        if (r == 6 && k) {
            equal("FP8 NaN row scale", r, std::isnan(scale.host[r]), true);
            for (int j = 0; j < k; ++j) equal("FP8 NaN row code", j, q.host[r * k + j] & 127, 127);
            continue;
        }
        float s = std::max(float(double(a) / 448.), float(1. / (448. * 512.)));
        equal("FP8 row scale", r, __builtin_bit_cast(uint32_t, scale.host[r]), __builtin_bit_cast(uint32_t, s));
        for (int j = 0; j < k; ++j) {
            float norm = float(double(float(x.host[r * k + j])) / s);
            if (std::isnan(norm)) equal("FP8 NaN code", j, q.host[r * k + j] & 127, 127);
            else equal("FP8 row codes", j, q.host[r * k + j], nearest(norm, e4));
        }
    }
}

template<class T>
static void check_fp4_rows(float global, int offset) {
    constexpr int rows = 3, groups = 19, k = groups * 16;
    Buffer<T> x(offset + rows * k);
    Buffer<uint8_t> q(rows * k / 2), scales(rows * groups);
    for (int g = 0; g < rows * groups; ++g) for (int j = 0; j < 16; ++j) {
        constexpr float factors[] = {0.f, 0x1p-10f, 0x1.02p-10f, 1.f, 1.5f, 1.75f, 512.f};
        int i = j % 7;
        float v = (j == 0 ? 6.f : (e2[i] + e2[i + 1]) * .5f) * factors[g % 7];
        if (j == 11 && g == groups) v = NAN;
        if (g == groups + 1) v = NAN;
        if (g == groups + 2) v = j == 3 ? NAN : 0.f;
        if (j == 7 && g == 2 * groups) v = INFINITY;
        x.host[offset + g * 16 + j] = T(std::copysign(v, j % 2 ? -1.f : 1.f));
    }
    x.put();
    rdna_e2m1_group16_ue4m3_static_kernel<T><<<rows, 256>>>(x.device + offset, q.device, scales.device, k, global);
    hip_ok(hipGetLastError());
    q.get();
    scales.get();
    for (int g = 0; g < rows * groups; ++g) {
        float a = NAN;
        for (int j = 0; j < 16; ++j) {
            float m = std::fabs(float(x.host[offset + g * 16 + j]));
            if (!std::isnan(m) && (std::isnan(a) || m > a)) a = m;
        }
        uint8_t sb = std::isnan(a) ? 0x7fu : nearest(float(double(float(double(a) / 6.)) * global), e4);
        equal("group scale", g, scales.host[g], sb);
        float step = sb == 0x7fu ? NAN : float(double(e4[sb]) / global);
        for (int j = 0; j < 16; ++j) {
            float v = float(x.host[offset + g * 16 + j]);
            float norm = sb ? float(double(v) / step) : (std::isfinite(v) ? std::copysign(0.f, v) : NAN);
            equal("packed group code", g * 16 + j, (q.host[g * 8 + j / 2] >> (4 * (j % 2))) & 15,
                  nearest(norm, e2));
        }
    }
}

static float device_two_term_sample(int row, int col) {
    if (row == 0) return col % 2 ? -0.f : 0.f;
    if (row == 1) return col == 0 ? 0x1p-133f : col == 1 ? -0x1p-133f : 0.f;
    if (row == 2) return col == 0 ? 32768.f : col == 1 ? -32768.f : (col & 1 ? -1.f : 1.f);
    if (row == 3) return col == 0 ? 0x1p-10f : col == 1 ? -0x1p-10f : col == 2 ? 0x1.8p-12f : 0.f;
    float mag = float((col % 13) + 1) * 0.125f;
    return (col & 1) ? -mag : mag;
}

template<class T, int pack>
static void check_two_term_fp8_rows(int k, int offset, bool pad, unsigned sign) {
    constexpr int two_term_rows = 5;
    const int output_rows = two_term_rows + int(pad);
    Buffer<T> x(offset + two_term_rows * k);
    Buffer<uint8_t> codes(2 * output_rows * k);
    Buffer<float> scales(2 * two_term_rows);
    for (int row = 0; row < two_term_rows; ++row)
        for (int col = 0; col < k; ++col)
            x.host[offset + row * k + col] = T(device_two_term_sample(row, col));
    x.put();
    hip_ok(hipMemset(codes.device, 0xff, codes.host.size()));
    if (k <= two_term_cached_columns) {
        rdna_e4m3_two_term_kernel<T, pack, true><<<output_rows, quant_threads, k * sizeof(float)>>>(
            x.device + offset, two_term_rows, k, output_rows, codes.device, scales.device, sign);
    } else {
        rdna_e4m3_two_term_kernel<T, pack, false><<<output_rows, quant_threads>>>(
            x.device + offset, two_term_rows, k, output_rows, codes.device, scales.device, sign);
    }
    hip_ok(hipGetLastError());
    scales.get();
    codes.get();
    for (int row = 0; row < two_term_rows; ++row) {
        std::vector<float> values(k);
        for (int col = 0; col < k; ++col) {
            float v = float(x.host[offset + row * k + col]);
            values[col] = __builtin_bit_cast(float, __builtin_bit_cast(uint32_t, v) ^ sign);
        }
        for (int term = 0; term < 2; ++term) {
            float peak = 0.f;
            for (float v : values) peak = std::max(peak, std::fabs(v));
            float scale = float(double(peak) / 448.);
            equal("two-term scale", row, __builtin_bit_cast(uint32_t, scales.host[term * two_term_rows + row]),
                  __builtin_bit_cast(uint32_t, scale));
            for (int col = 0; col < k; ++col) {
                float v = values[col];
                uint8_t q = nearest(scale ? float(double(v) / scale) : v, e4);
                equal("two-term code", row * k + col, codes.host[(term * output_rows + row) * k + col], q);
                float dequantized = float(double(e4_value(q)) * scale);
                values[col] = float(double(v) - dequantized);
            }
        }
    }
    if (pad)
        for (int term = 0; term < 2; ++term)
            for (int col = 0; col < k; ++col)
                equal("two-term sentinel", col, codes.host[(term * output_rows + two_term_rows) * k + col], 0);
}

template<class T>
static void check_two_term_fp8_rows() {
    constexpr int pack = 16 / sizeof(T);
    for (int k : {1, 7, 64, 127, 4096, 12288, 12289}) {
        if (k % pack == 0) check_two_term_fp8_rows<T, pack>(k, 0, false, 0);
        check_two_term_fp8_rows<T, 1>(k, 1, true, 0x80000000u);
    }
}

static void run_gpu(const std::vector<float>& xs) {
    hipDeviceProp_t props{};
    hip_ok(hipGetDeviceProperties(&props, 0));
    equal("wave size", 0, props.warpSize, 32);
    Buffer<unsigned> exchanged(32 * 64);
    shifts<<<32, 32>>>(exchanged.device);
    hip_ok(hipGetLastError());
    exchanged.get();
    for (int d = 0; d < 32; ++d) for (int l = 0; l < 32; ++l) {
        equal("wave shift", d * 32 + l, exchanged.host[64 * d + l], l < d ? l : l - d);
        equal("half-wave shift", d * 32 + l, exchanged.host[64 * d + 32 + l],
              l % 16 < d % 16 ? l : l - d % 16);
    }
    Buffer<float> input(xs.size());
    input.host = xs;
    input.put();
    Buffer<Observation> values(xs.size());
    inspect<<<(xs.size() + 255) / 256, 256>>>(input.device, values.device, xs.size());
    hip_ok(hipGetLastError());
    values.get();
    for (size_t i = 0; i < xs.size(); ++i) check_observation(values.host[i], i, xs[i], i * 0x7654321u);
    Buffer<uint32_t> edges_in(bf16_edge_bits.size());
    edges_in.host.assign(bf16_edge_bits.begin(), bf16_edge_bits.end());
    edges_in.put();
    Buffer<uint16_t> edges_out(bf16_edge_bits.size());
    Buffer<SwigluCase> cases_in(swiglu_cases.size());
    cases_in.host.assign(swiglu_cases.begin(), swiglu_cases.end());
    cases_in.put();
    Buffer<uint16_t> cases_out(swiglu_cases.size());
    inspect_bf16_swiglu<<<1, 32>>>(edges_in.device, edges_out.device, bf16_edge_bits.size(),
                                   cases_in.device, cases_out.device, swiglu_cases.size());
    hip_ok(hipGetLastError());
    edges_out.get();
    cases_out.get();
    for (size_t i = 0; i < bf16_edge_bits.size(); ++i)
        equal("gpu-round-bf16-edge", i, edges_out.host[i], ref_round_bf16(bf16_edge_bits[i]));
    for (size_t i = 0; i < swiglu_cases.size(); ++i)
        equal("gpu-swiglu-bf16", i, cases_out.host[i], ref_swiglu_bf16(swiglu_cases[i]));
    for (int k : {0, 1, 17, 503, 512, 4096, 8192, 16384}) {
        check_fp8_rows<hip_bfloat16>(k);
        check_fp8_rows<_Float16>(k);
    }
    for (int offset : {0, 1}) for (float g : {1.f, 1.5f, 1.75f, 896.f}) {
        check_fp4_rows<hip_bfloat16>(g, offset);
        check_fp4_rows<_Float16>(g, offset);
    }
    check_two_term_fp8_rows<hip_bfloat16>();
    check_two_term_fp8_rows<_Float16>();
    check_two_term_fp8_rows<float>();
    check_wmma<Kind::fp16>();
    check_wmma<Kind::bf16>();
    if (!std::strncmp(props.gcnArchName, "gfx12", 5)) check_wmma<Kind::fp8>();
    std::fprintf(stderr, "%s %s wave%d\n", props.name, props.gcnArchName, props.warpSize);
}
#endif

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--dump-two-term") == 0) {
        return dump_two_term_rows();
    }
    if (argc == 2 && std::strcmp(argv[1], "--grid-limit") == 0) {
        std::printf("%d %u\n", quant_threads, quant_max_grid_x);
        return 0;
    }
    static_assert(quant_threads == 256 && quant_max_grid_x == 16'777'215u);
    std::vector<float> xs = {INFINITY, -INFINITY, NAN, -NAN, 449.f, -449.f};
    add_edges(xs, e4);
    add_edges(xs, e2);
    for (uint32_t h = 0; h < 65536u; ++h)
        xs.push_back(__builtin_bit_cast(float, h << 16));
    for (size_t i = 0; i < xs.size(); ++i)
        check_observation(observe(i, xs[i], i * 0x7654321u), i, xs[i], i * 0x7654321u);
    check_bf16_and_swiglu_host();
    check_panel<11, 4>(); check_panel<11, 8>(); check_panel<11, 16>();
    check_panel<12, 4>(); check_panel<12, 8>(); check_panel<12, 16>();
    if (argc == 2 && std::strcmp(argv[1], "--dump") == 0) {
        for (int i = 0; i < 256; ++i) {
            auto r = observe(i, 0, 0);
            std::printf("%u %u %u %u\n", r.half, r.single, r.nib_byte, r.nib_half);
        }
        uint32_t bits;
        while (std::scanf("%x", &bits) == 1) {
            float g = __builtin_bit_cast(float, bits);
            float x[16];
            for (float& v : x) {
                if (std::scanf("%x", &bits) != 1) return 2;
                v = __builtin_bit_cast(float, uint32_t(bits << 16));
            }
            float a = std::fabs(x[0]);
            for (int j = 1; j < 16; ++j) a = nan_ignoring_max(a, std::fabs(x[j]));
            uint8_t sb = group16_scale_byte(a, g);
            std::printf("%u", sb);
            for (float v : x) std::printf(" %u", group16_code(v, sb, g));
            std::puts("");
        }
    } else {
#ifdef __HIPCC__
        run_gpu(xs);
#endif
        std::printf("%zu checks passed\n", checks);
    }
}
