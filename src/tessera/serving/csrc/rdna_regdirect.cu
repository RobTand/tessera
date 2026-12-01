// Standalone Wave32 W4A8. Each wave decodes 16 output rows into its WMMA B operand.
#include "rdna_wmma.cuh"

#if !defined(__HIP_PLATFORM_AMD__) || (defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1201__))
#error "RDNA register-direct needs AMD HIP on gfx1151 or gfx1201"
#endif

namespace tessera::rdna::regdirect {

struct Params {
    const int32_t *words, *kperm, *rate_offsets;
    const int64_t* expert_offsets;
    const int16_t* seeds;
    const uint8_t *tables, *x;
    const float *w_scale, *a_scale, *route_weight;
    const int32_t *offsets, *sorted, *prefix;
    uint8_t* dump;
    uint16_t* out;
    int experts, table_experts, rows, groups, window, routes, top_k, a_row_mode;
    float limit;
};

__device__ __forceinline__ uint16_t round_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffff) > 0x7f800000) return 0x7fff;
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
__device__ __forceinline__ float widen(uint16_t x) { return __uint_as_float(uint32_t(x) << 16); }

#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
#if defined(TESSERA_RDNA_GFX11)
__device__ __forceinline__ Fp16Fragment operand(uint64_t bytes, int lane) {
    Vec<uint32_t, 8> words;
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        uint32_t lo = e4m3fn_to_fp16_bits(bytes >> (16 * pair));
        uint32_t hi = e4m3fn_to_fp16_bits(bytes >> (16 * pair + 8));
        uint32_t local = lo | (hi << 16);
        uint32_t other = __shfl_xor(local, 16, 32);
        words[pair] = lane < 16 ? local : other;
        words[pair + 4] = lane < 16 ? other : local;
    }
    return __builtin_bit_cast(Fp16Fragment, words);
}
#define RDNA_WMMA wmma_f32_fp16
#else
__device__ __forceinline__ uint64_t operand(uint64_t bytes, int) { return bytes; }
#define RDNA_WMMA wmma_f32_fp8
#endif

__device__ __forceinline__ int arow(const Params& p, int pos, int flat) {
    return p.a_row_mode == 1 ? pos : (p.a_row_mode == 0 ? flat / p.top_k : flat);
}

template<int L, bool Dump>
__device__ __forceinline__ uint64_t decode8(const uint32_t* words, const int16_t* seed,
        const uint8_t* table, int wave, int lane, int r, uint8_t* dump) {
    const int bit = wave * 8 * r, offset = bit & 31;
    words += (bit / 32) * 32 + lane;
    uint64_t bits = words[0] >> offset;
    if (offset + 8 * r > 32) bits |= uint64_t(words[32]) << (32 - offset);
    if (offset + 8 * r > 64) bits |= uint64_t(words[64]) << (64 - offset);
    uint64_t bytes = 0;
    constexpr unsigned mask = (1u << L) - 1;
    const unsigned u = lane & 15;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned state = (bits >> (j * r)) & ((1u << r) - 1);
        #pragma unroll
        for (int t = 1; t <= 8; t *= 2) {
            if (t * r < L) {
                unsigned prev = halfwave16_shfl_up(state, t);
                if (u >= unsigned(t)) state |= prev << (t * r);
            }
        }
        unsigned shift = (u + 1) * r;
        if (shift < L) state |= unsigned(seed[(lane >> 4) * 8 + j]) << shift;
        uint8_t value = table[state & mask];
        if constexpr (Dump) { if (dump) dump[j] = value; }
        else bytes |= uint64_t(value) << (8 * j);
    }
    return bytes;
}
#endif

template<int L, int P, int NT, bool Dump>
__global__ __launch_bounds__(128) void kernel(Params p, int64_t tasks) {
#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
    constexpr int size = 1 << L;
    struct Storage { uint32_t panel[64]; uint8_t table[NT * size]; };
    static_assert(sizeof(Storage) == 256 + NT * size);
    __shared__ Storage lds;
    int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
    int tiles = (p.rows - 1) / 64 + 1, k = p.groups * 16;
    for (int64_t task = blockIdx.x; task < tasks; task += gridDim.x) {
        int tile = task % tiles, item = task / tiles, e = 0, begin = 0, end = p.routes;
        if constexpr (Dump) e = item;
        else if (p.prefix) {
            if (item >= p.prefix[p.experts]) return;
            int hi = p.experts;
            while (e + 1 < hi) {
                int mid = e + (hi - e) / 2;
                if (p.prefix[mid] <= item) e = mid;
                else hi = mid;
            }
            begin = p.offsets[e] + (item - p.prefix[e]) * 16;
            end = p.offsets[e + 1];
        } else begin = item * 16;
        int available = end - begin, n = tile * 64 + wave * 16 + (lane & 15);
        auto global_table = p.tables + int64_t(p.table_experts == 1 ? 0 : e) * NT * size;
        for (int i = tid; i < NT * size / 4; i += 128)
            __builtin_memcpy(lds.table + 4 * i, global_table + 4 * i, 4);
        __syncthreads();
        const int* prefix = p.rate_offsets + int64_t(e) * (p.groups + 1);
        const int64_t stride = int64_t(prefix[p.groups]) * 32;
        const auto* plane = reinterpret_cast<const uint32_t*>(p.words) + p.expert_offsets[e] + tile * P * stride;
        F32Fragment acc[P] = {};
        for (int s = 0; s < p.groups; ++s) {
            int g = p.kperm[int64_t(e) * p.groups + s], r = prefix[s + 1] - prefix[s];
            auto a = operand(0, lane);
            if constexpr (!Dump) {
                if (tid < 64) {
                    int m = tid / 4, col = 4 * (tid % 4);
                    uint32_t word = 0;
                    if (m < available) {
                        int pos = begin + m;
                        int flat = p.sorted ? p.sorted[pos] : pos;
                        const uint8_t* x = p.x + int64_t(arow(p, pos, flat)) * k + 16 * g;
                        __builtin_memcpy(&word, x + col, 4);
                    }
                    lds.panel[lds_panel_word<8>(m, col)] = word;
                }
                __syncthreads();
                int col = wmma_k_fp8(lane, 0);
                uint64_t pair = lds.panel[lds_panel_word<8>(lane & 15, col)];
                pair |= uint64_t(lds.panel[lds_panel_word<8>(lane & 15, col + 4)]) << 32;
                a = operand(pair, lane);
                __syncthreads();
            }
            #pragma unroll
            for (int proj = 0; proj < P; ++proj) {
                const int64_t block = ((int64_t(e) * tiles + tile) * P + proj) * p.groups + s;
                uint8_t* dest = nullptr;
                if constexpr (Dump) if (n < p.rows)
                    dest = p.dump + ((int64_t(e) * P + proj) * p.rows + n) * k + g * 16 + wmma_k_fp8(lane, 0);
                uint64_t bytes = decode8<L, Dump>(plane + proj * stride + int64_t(prefix[s]) * 32,
                    p.seeds + (block * 4 + wave) * 16, lds.table + (NT == 1 ? 0 : proj * size),
                    wave, lane, r, dest);
                if constexpr (!Dump) acc[proj] = RDNA_WMMA(a, operand(bytes, lane), acc[proj]);
            }
        }
        if constexpr (!Dump) {
            if (n < p.rows) {
                auto scale = p.w_scale + int64_t(e) * P * p.rows + n;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int m = Wmma::wmma_c_row(lane, i);
                    if (m >= available) continue;
                    int pos = begin + m;
                    int flat = p.sorted ? p.sorted[pos] : pos;
                    float as = p.a_scale[arow(p, pos, flat)];
                    float y = __fmul_rn(__fmul_rn(acc[0][i], as), scale[0]);
                    if constexpr (P == 2) {
                        float up = __fmul_rn(__fmul_rn(acc[1][i], as), scale[p.rows]);
                        float gf = widen(round_bf16(y)), uf = widen(round_bf16(up));
                        gf = gf > p.limit ? p.limit : gf;
                        uf = uf > p.limit ? p.limit : (uf < -p.limit ? -p.limit : uf);
                        y = __fmul_rn(gf / (1.f + expf(-gf)), uf);
                    } else if (p.route_weight) y = __fmul_rn(y, p.route_weight[pos]);
                    p.out[int64_t(P == 2 ? pos : flat) * p.rows + n] = round_bf16(y);
                }
            }
        }
        __syncthreads();
    }
#endif
}

template<int P, int NT, bool Dump> hipError_t launch_window(Params p, hipStream_t stream) {
    int64_t items = (int64_t(p.routes) + 15) / 16;
    if (p.prefix) {
        int64_t bound = int64_t(p.routes / 16) + p.experts;
        items = bound < p.routes ? bound : p.routes;
    }
    if (Dump) items = p.experts;
    if (!items) return hipSuccess;
    int64_t tasks = items * ((p.rows - 1) / 64 + 1);
    unsigned blocks = unsigned(tasks < 256 ? tasks : 256);
    #define RDNA_WINDOW(L) case L: hipLaunchKernelGGL((kernel<L, P, NT, Dump>), dim3(blocks), dim3(128), 0, stream, p, tasks); break
    switch (p.window) {
        RDNA_WINDOW(10); RDNA_WINDOW(11); RDNA_WINDOW(12); RDNA_WINDOW(13); RDNA_WINDOW(14);
        default: return hipErrorInvalidValue;
    }
    #undef RDNA_WINDOW
    return hipGetLastError();
}

inline hipError_t launch(Params p, int projections, int tables, bool dump, hipStream_t stream) {
    #define RDNA_SHAPE(P, NT) if (projections == P && tables == NT) \
        return dump ? launch_window<P, NT, true>(p, stream) : launch_window<P, NT, false>(p, stream)
    RDNA_SHAPE(1, 1); RDNA_SHAPE(2, 1); RDNA_SHAPE(2, 2);
    #undef RDNA_SHAPE
    return hipErrorInvalidValue;
}

__global__ void sum_kernel(const uint16_t* routed, const uint16_t* shared, uint16_t* out, int64_t count,
                           int top_k, int width) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const uint16_t* row = routed + i / width * top_k * width + i % width;
        float acc = 0;
        for (int j = 0; j < top_k; ++j) acc = __fadd_rn(acc, widen(row[int64_t(j) * width]));
        uint16_t sum = round_bf16(acc);
        out[i] = shared ? round_bf16(__fadd_rn(widen(shared[i]), widen(sum))) : sum;
    }
}

inline hipError_t sum_routes(const uint16_t* routed, const uint16_t* shared, uint16_t* out, int tokens,
                             int top_k, int width, hipStream_t stream) {
    int64_t count = int64_t(tokens) * width;
    if (!count) return hipSuccess;
    int64_t blocks = (count + 127) / 128;
    hipLaunchKernelGGL(sum_kernel, dim3(unsigned(blocks < INT32_MAX ? blocks : INT32_MAX)), dim3(128),
                       0, stream, routed, shared, out, count, top_k, width);
    return hipGetLastError();
}
}  // namespace tessera::rdna::regdirect

#ifndef TESSERA_RDNA_STANDALONE
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPException.h>
#include <c10/hip/HIPStream.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

namespace {
using namespace tessera::rdna::regdirect;
using Tensors = std::vector<at::Tensor>;

void require_planes(const Tensors& planes, const at::Tensor& out) {
    for (const auto& t : planes)
        TORCH_CHECK(t.device() == out.device() && t.is_contiguous(), "RDNA planes must be contiguous on ", out.device());
}

void run(const Tensors& wire, const Tensors& inputs, const Tensors& routing, at::Tensor out,
         int rows, int window, int top_k, int a_mode, float limit) {
    TORCH_CHECK(out.is_cuda() && out.is_contiguous(), "RDNA requires contiguous ROCm output");
    const c10::DeviceGuard guard(out.device());
    int wave;
    C10_HIP_CHECK(hipDeviceGetAttribute(&wave, hipDeviceAttributeWarpSize, out.device().index()));
    TORCH_CHECK(wave == 32, "RDNA requires wave32");
    require_planes(wire, out); require_planes(inputs, out); require_planes(routing, out);
    TORCH_CHECK(wire.size() == 6 && wire[1].dim() == 6 && wire[5].dim() == 3, "invalid RDNA wire or tables");
    const auto& seeds = wire[1];
    const auto& tables = wire[5];
    int e = seeds.size(0), proj = seeds.size(2), groups = seeds.size(3);
    TORCH_CHECK(rows > 0 && window >= 10 && window <= 14 && groups > 0 && e > 0, "invalid RDNA dimensions");
    TORCH_CHECK(seeds.size(1) == (rows - 1) / 64 + 1 && seeds.size(4) == 4 && seeds.size(5) == 16 &&
                wire[2].numel() == int64_t(e) * groups && wire[3].numel() == int64_t(e) * (groups + 1) &&
                wire[4].numel() == int64_t(e) + 1, "invalid RDNA fragment metadata shape");
    TORCH_CHECK((tables.size(0) == 1 || tables.size(0) == e) && tables.size(2) == (1 << window),
                "invalid RDNA table shape");
    Params p{};
    p.words = wire[0].const_data_ptr<int32_t>(); p.seeds = seeds.const_data_ptr<int16_t>();
    p.kperm = wire[2].const_data_ptr<int32_t>(); p.rate_offsets = wire[3].const_data_ptr<int32_t>();
    p.expert_offsets = wire[4].const_data_ptr<int64_t>(); p.tables = tables.const_data_ptr<uint8_t>();
    p.experts = e; p.table_experts = tables.size(0); p.groups = groups; p.rows = rows; p.window = window;
    p.top_k = top_k; p.a_row_mode = a_mode; p.limit = limit;
    bool dump = inputs.empty();
    if (dump) {
        TORCH_CHECK(out.sizes() == at::IntArrayRef({e, proj, rows, 16LL * groups}), "invalid RDNA DUMP shape");
        p.dump = out.mutable_data_ptr<uint8_t>();
    } else {
        TORCH_CHECK(inputs.size() == 3 && out.dim() == 2 && out.size(1) == rows && out.size(0) <= INT32_MAX &&
                    top_k > 0 && out.size(0) % top_k == 0 && a_mode >= 0 && a_mode <= 2, "invalid RDNA routes");
        p.routes = out.size(0);
        int a_rows = a_mode == 0 ? p.routes / top_k : p.routes;
        TORCH_CHECK(inputs[0].sizes() == at::IntArrayRef({a_rows, 16LL * groups}) && inputs[1].numel() == a_rows &&
                    inputs[2].sizes() == at::IntArrayRef({e, proj, rows}), "invalid RDNA activation or scale shape");
        p.x = inputs[0].const_data_ptr<uint8_t>(); p.a_scale = inputs[1].const_data_ptr<float>();
        p.w_scale = inputs[2].const_data_ptr<float>();
        p.out = reinterpret_cast<uint16_t*>(out.mutable_data_ptr<at::BFloat16>());
        if (routing.empty()) {
            TORCH_CHECK(e == 1 && top_k == 1, "dense RDNA needs one expert and one route per token");
        } else {
            TORCH_CHECK((routing.size() == 3 || routing.size() == 4) && routing[0].numel() == int64_t(e) + 1 &&
                        routing[1].numel() == p.routes && routing[2].numel() == int64_t(e) + 1, "invalid RDNA route index");
            p.offsets = routing[0].const_data_ptr<int32_t>(); p.sorted = routing[1].const_data_ptr<int32_t>();
            p.prefix = routing[2].const_data_ptr<int32_t>();
            if (routing.size() == 4) {
                TORCH_CHECK(proj == 1 && routing[3].numel() == p.routes, "invalid RDNA down route weights");
                p.route_weight = routing[3].const_data_ptr<float>();
            }
        }
    }
    C10_HIP_CHECK(launch(p, proj, tables.size(1), dump, c10::hip::getCurrentHIPStream()));
}

void reduce(const at::Tensor& routed, const Tensors& shared, at::Tensor out, int top_k) {
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 && top_k > 0 &&
                out.size(0) <= INT32_MAX && out.size(1) <= INT32_MAX, "invalid RDNA sum output");
    const c10::DeviceGuard guard(out.device());
    require_planes({routed}, out); require_planes(shared, out);
    TORCH_CHECK(routed.sizes() == at::IntArrayRef({out.size(0) * top_k, out.size(1)}) &&
                (shared.empty() || (shared.size() == 1 && shared[0].sizes() == out.sizes())), "invalid RDNA sum shapes");
    auto bits = [](const at::Tensor& t) { return reinterpret_cast<const uint16_t*>(t.const_data_ptr<at::BFloat16>()); };
    C10_HIP_CHECK(sum_routes(bits(routed), shared.empty() ? nullptr : bits(shared[0]),
        reinterpret_cast<uint16_t*>(out.mutable_data_ptr<at::BFloat16>()), out.size(0), top_k, out.size(1),
        c10::hip::getCurrentHIPStream()));
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
    m.def("reduce", &reduce);
}
#endif
