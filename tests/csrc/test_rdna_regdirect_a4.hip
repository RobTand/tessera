#include "rdna_regdirect_a4.cuh"

#ifndef __HIPCC__
#include <cassert>
#include <initializer_list>

int main() {
    using namespace tessera::rdna::a4;
    auto tiny = launch_shape(64, 1, 1, 1, 1024, 0, false, 20, [](int) { return 1; });
    assert(tiny.splits == 32 && tiny.blocks == 1);
    auto resident = [](int) { return 12; };
    auto small = launch_shape(256, 16, 16, 1, 64, 16, false, 32, resident);
    assert(small.splits == 2 && small.blocks == 64);
    auto routed = launch_shape(512, 16, 16, 1, 256, 16, false, 32, resident);
    assert(routed.splits == 8 && routed.blocks == 128);
    for (unsigned items : {2u, 4u, 8u, 16u}) {
        unsigned splits = slice_count(items * 8, routed.capacity, routed.splits);
        assert(splits == 16 / items);
        // Include a persistent grid narrower than the live item count.
        for (unsigned blocks : {1u, 3u, routed.blocks}) {
            int visits[8][16][8] = {};
            for (unsigned y = 0; y < unsigned(routed.splits); ++y) for (unsigned x = 0; x < blocks; ++x) {
                auto range = work_range(x, blocks, y, routed.splits, splits, 8);
                for (unsigned idx = 8 * range.item + range.first; idx < items * 8; idx += range.stride)
                    ++visits[y % splits][idx / 8][idx % 8];
            }
            for (unsigned y = 0; y < splits; ++y) for (unsigned i = 0; i < items; ++i)
                for (int count : visits[y][i]) assert(count == 1);
        }
    }
    for (int wgps : {20, 32}) {
        auto plan = [=](int rows, int m, int g, int proj) {
            return launch_shape(rows, m, 1, proj, g, 0, false, wgps, resident);
        };
        auto short_down = plan(4096, 64, 88, 1);
        assert(short_down.mt == 2 && short_down.splits == 1 && short_down.blocks == 128);
        auto wide = plan(4096, 128, 88, 1);
        assert(wide.mt == 4 && wide.splits == 1 && wide.blocks == 128);
        // A single output tile isolates the power-of-two traffic and group bounds.
        const int rows[] = {1, 8, 16, 32, 64, 128};
        const int down[] = {8, 4, 2, 1, 1, 1}, gate[] = {32, 16, 8, 4, 2, 1};
        for (int i = 0; i < 6; ++i) {
            assert(plan(64, rows[i], 88, 1).splits == down[i]);
            assert(plan(64, rows[i], 256, 2).splits == gate[i]);
        }
        auto gate16 = plan(1408, 16, 256, 2);
        assert(gate16.splits == 8);
        assert(plan(64, 0, 88, 1).blocks == 0);
        assert(plan(64, 1, 15, 1).splits == 1);
        auto balanced = launch_shape(4096, 20, 8, 1, 88, 16, false, wgps, [](int) { return 8; });
        assert(balanced.splits == 1 && balanced.blocks == balanced.tiles);
        auto large = launch_shape(4096, 1025, 8, 1, 88, 16, false, wgps, [](int) { return 8; });
        assert(large.blocks == large.tiles);
    }
    auto dump_grid = [&](int experts, int rows) {
        return launch_shape(rows, 0, experts, 1, 8, 0, true, 20, resident);
    };
    assert(dump_grid(INT32_MAX, 64).blocks == INT32_MAX);
    auto persistent = dump_grid(1 << 30, 128);
    assert(persistent.tiles == int64_t(INT32_MAX) + 1 && persistent.blocks == 20 * 12);
    for (int tables : {1, 2}) {
        int budget = 32 * 8 / tables;
        auto plan = [=](int n, int m, int p, int g=32, int bm=0) {
            return launch_shape(n, m, 1, p, g, bm, false, 32, [=](int) { return 8 / tables; });
        };
        for (int m : {0, 1, 16, 17, 32, 33, 64, 65}) for (int p : {1, 2}) {
            auto s = plan(66, m, p);
            assert(s.mt == (m <= 16 ? 1 : 2) && s.splits == (m == 1 ? 4 : 1));
            assert(s.blocks * s.splits <= unsigned(budget));
        }
        for (int split : {1, 2, 4, 8}) assert(plan(64 * budget / split, 1, 1, 256).splits == split);
        assert(plan(64, 1, 1, 128).splits == 16 && plan(64, 1, 1, 127).splits == 8);
        assert(plan(64 * budget, 128, 1).mt == 4);
        for (int bm : {16, 32, 64}) {
            auto routed = plan(66, 257, 1, 35, bm);
            assert(routed.mt * 16 == bm && routed.splits == 1);
        }
    }
    static_assert(blocks_per_wgp(8, 65536, 16896) == 6, "three LDS allocations fit in each CU");
    static_assert(!has_scale_table(14, 1, 1, false) && !has_scale_table(14, 1, 2, false));
    static_assert(has_scale_table(14, 1, 4, false));
    for (int window : {10, 11, 12, 13, 14}) for (int nt : {1, 2}) for (int mt : {1, 2, 4}) {
        unsigned codes = nt * (1u << window);
        bool stage = window <= 12 || (nt == 1 && (window == 13 || mt == 4));
        assert(dynamic_lds_bytes(window, nt, mt, true) == codes);
        unsigned bytes = dynamic_lds_bytes(window, nt, mt, false);
        assert(bytes == codes + (stage ? 512 : 0));
        for (int alu : {4, 8, 14, 16}) {
            int resident = 2 * (65536 / bytes);
            assert(blocks_per_wgp(alu, 65536, bytes) == (resident < alu ? resident : alu));
        }
    }
}
#else
#define TESSERA_RDNA_STANDALONE
#include "rdna_regdirect_a4.cu"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

static float fp4(unsigned code) {
    constexpr float mag[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    return code & 8 ? -mag[code & 7] : mag[code & 7];
}

static bool rdna3;

// One reference wave computes 16 output columns for a single activation row.
// The host expands every operand independently. This reproduces the signed
// WMMA cancellation and slice order without reading production fragment planes.
__global__ void reference_dots(const uint16_t* acts, const uint16_t* weights, const int* experts,
                               const int* rows, const int* order, float* out, int N, int G, int P, int splits) {
#if defined(TESSERA_RDNA_GFX11)
    using namespace tessera::rdna;
    const int lane = threadIdx.x, n = 16 * blockIdx.x + (lane & 15);
    const int pos = blockIdx.y, proj = blockIdx.z, e = experts[pos];
    const int k = G * 16;
    const uint16_t* x = acts + int64_t(rows[pos]) * k;
    const uint16_t* w = weights + ((int64_t(e)*P + proj)*N + min(n, N-1)) * k;
    float total = 0;
    for (int slice = 0; slice < splits; ++slice) {
        F32Fragment c{};
        for (int s = G*slice/splits; s < G*(slice+1)/splits; ++s) {
            int start = order[e*G+s] * 16;
            Fp16Fragment a, b;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                a[j] = __builtin_bit_cast(_Float16, x[start+j]);
                b[j] = __builtin_bit_cast(_Float16, w[start+j]);
            }
            c = wmma_f32_fp16(a, b, c);
        }
        total = __fadd_rn(total, c[0]);
    }
    if (lane < 16 && n < N) out[(int64_t(pos)*P+proj)*N+n] = total;
#endif
}

static void exercise(int L, int E, int P, int NT, int M, int a_mode, bool dump_only = false, bool global_table = false, float limit = 2.117f, int G = 8, int N = 70,
                     int live_slices = 0, int guard = 0, int partial_offset = 0, bool expect_collapse = false) {
    const int T = (N + 63) / 64;
    const int K = 16 * G;
    const int top = E == 1 ? 1 : 3, routes = M * top, size = 1 << L;
    int bm = E == 1 ? 0 : (P == 1 && routes > 32 * E ? 64 : routes > 16 * E ? 32 : 16);
    LaunchShape shape;
    int device;
    check(hipGetDevice(&device));
    check(device_shape(device, L, NT, N, routes, E, P, G, bm, dump_only, shape));
    if (live_slices) shape.splits = 4;
    std::mt19937 gen(1049 + L);
    std::vector<int32_t> words, perm, sums;
    std::vector<int64_t> expert_offsets{0};
    std::vector<int16_t> seeds(E * T * P * G * 16);
    int table_experts = global_table ? 1 : E;
    std::vector<uint8_t> tables(table_experts * NT * size), decoded(E * P * N * K);
    std::vector<uint8_t> scale_plane(E*T*P*G*32), lut(E*P*16), ws(E*P*N*G);
    std::vector<float> scales(E * P);
    for (auto& x : lut) x = 0x30 + gen() % 16;
    if (expect_collapse) std::fill(lut.begin(), lut.end(), 0x38);
    for (auto& x : scale_plane) x = uint8_t(gen());
    const bool positive_splits = expect_collapse || (rdna3 && shape.splits > 1);
    for (auto& x : tables) x = uint8_t(gen()) & (positive_splits ? 0x77 : 0xff);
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
        const int stride = sums.back() * 16;
        words.resize(expert_offsets.back() + T * P * stride);
        for (int p = 0; p < P; ++p) for (int s = 0; s < G; ++s) {
            int g = order[s], r = rates[g];
            for (int c = 0; c < 16; ++c) {
                unsigned state = 1 + gen() % (size - 1);
                for (int pair = 0; pair < T * 32; ++pair) {
                    int t = pair / 32, local = pair % 32;
                    int slot = ((e*T + t)*P + p)*G + s;
                    if (!local) seeds[slot*16+c] = state;
                    unsigned code = gen() % (1u << r);
                    for (int bit = 0; bit < r; ++bit) {
                        int i = local * r + bit;
                        int64_t base = expert_offsets.back() + (t*P + p)*stride + 16*sums[e*(G+1)+s];
                        words[base + (c/4 * r + i/32)*4 + c%4] |= ((code >> (r-1-bit)) & 1u) << (31-i%32);
                    }
                    state = ((state << r) | code) & (size - 1);
                    auto val = tables[((global_table ? 0 : e)*NT + (NT == 1 ? 0 : p))*size + state];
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
    const int xrows = a_mode == 0 ? M : routes;
    std::vector<uint8_t> x(xrows * K/2), as(xrows * G);
    for (auto& v : x) v = uint8_t(gen()) & (positive_splits ? 0x77 : 0xff);
    for (auto& v : as) v = 0x30 + gen() % 16;
    if (expect_collapse) std::fill(as.begin(), as.end(), 0x38);
    for (auto& v : weights) v = (1 + gen() % 9) * .0931f;
    // Canaries surround the output. In particular M=0 must leave both intact.
    if (!guard) guard = N % 4 == 0 ? 4 : 1;
    std::vector<uint16_t> expected(routes * N + guard + 1, 0xdead);
    Buffer<uint16_t> out(expected);
    Buffer<float> globals(scales), rw(weights);
    Buffer<uint8_t> ax(x), axs(as), pl(scale_plane), sl(lut);
    Buffer<int> off(offsets), sort(sorted), pre(prefix);
    a.weight_global = globals.ptr; a.scale_plane = pl.ptr; a.scale_lut = sl.ptr; a.input_global = 1.75f; a.a_scale = axs.ptr; a.route_weight = E > 1 && P == 1 ? rw.ptr : nullptr;
    a.x = ax.ptr; a.out = out.ptr + guard;
    if (E > 1) { a.offsets = off.ptr; a.sorted = sort.ptr; a.prefix = pre.ptr; }
    if (live_slices) {
        // One X block must stride across N tiles and reload distinct expert tables.
        shape.blocks = 1;
        shape.capacity = live_slices * prefix.back() * T;
    }
    const std::vector<float> unwritten(shape.splits == 1 ? 0 : partial_offset + shape.splits * P * routes * N, NAN);
    Buffer<float> partials(unwritten);
    if (partials.size) a.partials = partials.ptr + partial_offset;
    check(launch(a, P, NT, false, nullptr, shape));
    auto actual = out.read();
    if (expect_collapse) {
        int live = slice_count(int64_t(prefix.back()) * T, shape.capacity, shape.splits);
        if (live >= shape.splits) {
            std::fprintf(stderr, "expected live K slices below %d, got %d\n", shape.splits, live);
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
    if (shape.splits > 1) {
        for (int slices : {2, 1}) {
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
            ha[i] = __builtin_bit_cast(uint16_t, v);
        }
        for (size_t i = 0; i < hw.size(); ++i) {
            _Float16 v = fp4(decoded[i]) * fp8(ws[i/16]);
            hw[i] = __builtin_bit_cast(uint16_t, v);
        }
        Buffer<uint16_t> ra(ha), rb(hw);
        Buffer<int> re(er), rr(ar);
        Buffer<float> ref(std::vector<float>(routes*P*N, NAN));
        hipLaunchKernelGGL(reference_dots, dim3((N+15)/16, routes, P), dim3(32), 0, nullptr,
                           ra.ptr, rb.ptr, re.ptr, rr.ptr, kp.ptr, ref.ptr, N, G, P, shape.splits);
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
                    auto av = fp4(x[(m*K+k)/2] >> (4*(k%2))) * fp8(as[m*G+k/16]);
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
                    // exponent bounds each loss. Same-sign fixture sums are exact.
                    float norm = positive + negative;
                    float bound = positive && negative ? (K+2*G)*std::ldexp(1.f, std::ilogb(norm)-23) : 0.f;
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
    std::printf("device=%s wave=%d\n", prop.gcnArchName, prop.warpSize);
    auto arch = std::string(prop.gcnArchName).substr(0, 7);
    rdna3 = arch == "gfx1151";
    if ((!rdna3 && arch != "gfx1201") || prop.warpSize != 32) return 1;
    for (int L : {10, 12, 14}) for (int M : {64, 128}) {
        LaunchShape s;
        check(device_shape(0, L, 1, 4096, M, 1, 1, 256, 0, false, s));
        std::printf("dense N=K=4096 L=%d M=%d BM=%d SK=%d blocks=%u scale_table=%d\n", L, M, 16*s.mt, s.splits, s.blocks, int(has_scale_table(L, 1, s.mt, false)));
    }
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
    for (int p : {1, 2}) exercise(14, 4, p, p, 65, p == 1, false, false, INFINITY, 64, 132);
    // Fifteen routes admit two slices at G=64. G=256 admits eight before the live prefix.
    exercise(12, 4, 2, 2, 5, 0, false, false, INFINITY, 64, 1024);
    exercise(12, 4, 2, 2, 5, 0, false, false, INFINITY, 256, 1024, 0, 0, 0, true);
    for (int live : {1, 2}) exercise(12, 4, 2, 2, 2, 0, false, false, INFINITY, 32, 256, live);
    for (int p : {1, 2}) {
        exercise(12, 1, p, 1, 4, 0, false, true, INFINITY, 32, 132);
        exercise(12, 1, p, 1, 4, 0, false, true, INFINITY, 32, 132, 0, 1);
        exercise(12, 1, p, 1, 4, 0, false, true, INFINITY, 32, 132, 0, 4, 1);
    }
    sums();
    std::printf("PASS %zu E2M1 nibbles and BF16 outputs\n", comparisons);
}

#endif
