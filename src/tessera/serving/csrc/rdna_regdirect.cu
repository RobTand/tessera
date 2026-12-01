// Standalone Wave32 W4A8. Each wave decodes 16 output rows into its WMMA B operand.
#include "rdna_wmma.cuh"
#include "rdna_regdirect.cuh"
#include <type_traits>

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
    float* partials;
    const uint8_t* x_lo;
    const float* a_scale_lo;
};

__device__ __forceinline__ uint16_t round_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffff) > 0x7f800000) return 0x7fff;
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
__device__ __forceinline__ float widen(uint16_t x) { return __uint_as_float(uint32_t(x) << 16); }

__device__ __forceinline__ int arow(const Params& p, int pos, int flat) {
    return p.a_row_mode == 1 ? pos : (p.a_row_mode == 0 ? int(unsigned(flat) / unsigned(p.top_k)) : flat);
}

__host__ __device__ inline bool use_residual(const Params& p, int mt, int available) {
    return mt == 1 && p.x_lo && available <= 8;
}

template<int P>
__device__ __forceinline__ void write_output(const Params& p, const float (&hi)[P], const float (&lo)[P],
                                             bool two_term, int e, int pos, int flat, int n) {
    int row = arow(p, pos, flat);
    float as = p.a_scale[row], as_lo = two_term ? p.a_scale_lo[row] : 0.f;
    float scaled[P];
    #pragma unroll
    for (int proj = 0; proj < P; ++proj) {
        float dot = __fmul_rn(hi[proj], as);
        // Keep the high term's zero sign for a zero pair. A NaN residual still propagates.
        if (two_term && (as_lo != 0.f || lo[proj] != 0.f))
            dot = __fadd_rn(dot, __fmul_rn(lo[proj], as_lo));
        scaled[proj] = __fmul_rn(dot, p.w_scale[(int64_t(e) * P + proj) * p.rows + n]);
    }
    float y = scaled[0];
    if constexpr (P == 2) {
        float gf = widen(round_bf16(y)), uf = widen(round_bf16(scaled[1]));
        gf = gf > p.limit ? p.limit : gf;
        uf = uf > p.limit ? p.limit : (uf < -p.limit ? -p.limit : uf);
        y = __fmul_rn(gf / (1.f + expf(-gf)), uf);
    } else if (p.route_weight) y = __fmul_rn(y, p.route_weight[pos]);
    p.out[int64_t(P == 2 ? pos : flat) * p.rows + n] = round_bf16(y);
}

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

template<int L, int R, bool Dump>
__device__ __forceinline__ uint64_t decode8(const uint32_t* words, const int16_t* seed,
        const uint8_t* table, unsigned offset, unsigned shift, int lane, uint8_t* dump) {
    uint64_t bits = words[0] >> offset;
    if (offset + 8 * R > 32) bits |= uint64_t(words[32]) << (32 - offset);
    if (offset + 8 * R > 64) bits |= uint64_t(words[64]) << (64 - offset);
    unsigned u = lane & 15;
    Vec<uint16_t, 8> history{};
    if (u < (L - 1) / R)
        __builtin_memcpy(&history, __builtin_assume_aligned(seed + (lane >> 4) * 8, 16), sizeof(history));
    uint64_t bytes = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned state = (bits >> (j * R)) & ((1u << R) - 1);
        #pragma unroll
        for (int t = 1; t * R < L; t *= 2) {
            unsigned prev = halfwave16_shfl_up(state, t);
            if (u >= unsigned(t)) state |= prev << (t * R);
        }
        state |= unsigned(history[j]) << shift;
        bytes |= uint64_t(table[state & ((1u << L) - 1)]) << (8 * j);
    }
    if constexpr (Dump) if (dump) __builtin_memcpy(dump, &bytes, 8);
    return bytes;
}

// Sorted rates make equality with R over a prefix monotonic.
__device__ __forceinline__ int run_end(const int* prefix, int s, int last, int r) {
    if (int64_t(last - s) * r == prefix[last] - prefix[s]) return last;
    int lo = s + 1, hi = last;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (prefix[mid + 1] - prefix[mid] == r) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}
#endif

template<int L, int P, int NT, int MT, bool Dump>
__global__ __launch_bounds__(128) void kernel(Params p, unsigned items) {
#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
    constexpr int size = 1 << L, bm = 16 * MT;
    __shared__ __align__(16) uint8_t table[NT * size];
    int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
    unsigned tiles = (unsigned(p.rows) + 63) / 64;
    int64_t k = int64_t(p.groups) * 16;
    unsigned item = blockIdx.x / tiles, tile = blockIdx.x % tiles;
    const unsigned item_step = gridDim.x / tiles, tile_step = gridDim.x % tiles;
    const unsigned slice = blockIdx.y, shift = __ffs(gridDim.y) - 1;
    const int first_group = (uint64_t(p.groups) * slice) >> shift;
    const int last_group = (uint64_t(p.groups) * (slice + 1)) >> shift;
    int loaded_expert = -1;
    while (item < items) {
        int e = 0, begin = 0, end = p.routes;
        if constexpr (Dump) e = item;
        else if (p.prefix) {
            if (item >= p.prefix[p.experts]) return;
            int hi = p.experts;
            while (e + 1 < hi) {
                int mid = e + (hi - e) / 2;
                if (p.prefix[mid] <= item) e = mid;
                else hi = mid;
            }
            begin = p.offsets[e] + (item - p.prefix[e]) * bm;
            end = p.offsets[e + 1];
        } else begin = item * bm;
        int physical_expert = p.table_experts == 1 ? 0 : e;
        if (physical_expert != loaded_expert) {
            if (loaded_expert >= 0) __syncthreads();
            auto src = p.tables + int64_t(physical_expert) * NT * size;
            for (int i = tid * 4; i < NT * size; i += 128 * 4)
                __builtin_memcpy(table + i, src + i, 4);
            __syncthreads();
            loaded_expert = physical_expert;
        }
        const int available = end - begin, n = tile * 64 + wave * 16 + (lane & 15);
        const bool two_term = !Dump && use_residual(p, MT, available);
        const uint8_t* x[MT] = {};
        if constexpr (!Dump) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                int offset = 16 * m + (lane & 15);
                const uint8_t* plane = p.x;
                if (__builtin_expect(two_term, false)) {
                    if (offset >= 8) plane = p.x_lo;
                    offset &= 7;
                }
                if (offset < available) {
                    int pos = begin + offset, flat = p.sorted ? p.sorted[pos] : pos;
                    x[m] = plane + arow(p, pos, flat) * k + wmma_k_fp8(lane, 0);
                }
            }
        }
        const int* prefix = p.rate_offsets + int64_t(e) * (p.groups + 1);
        const int64_t stride = int64_t(prefix[p.groups]) * 32;
        const auto* plane = reinterpret_cast<const uint32_t*>(p.words) + p.expert_offsets[e] + tile * P * stride;
        const int16_t* seeds = p.seeds + ((int64_t(e) * tiles + tile) * P * p.groups * 4 + wave) * 16;
        F32Fragment acc[P][MT] = {};
        int s = first_group, last = last_group;
        while (s < last) {
            int r = prefix[s + 1] - prefix[s], stop = run_end(prefix, s, last, r);
            unsigned bit = wave * 8 * r, shift = ((1 + (lane & 15)) * r) & 31;
            const uint32_t* first = plane + (int64_t(prefix[s]) + bit / 32) * 32 + lane;
            auto run = [&](auto tag) {
                constexpr int R = decltype(tag)::value;
                for (int step = s; step < stop; ++step) {
                    int64_t col = int64_t(p.kperm[int64_t(e) * p.groups + step]) * 16;
                    decltype(operand(0, lane)) b[P];
                    #pragma unroll
                    for (int proj = 0; proj < P; ++proj) {
                        uint8_t* dest = nullptr;
                        if constexpr (Dump) if (n < p.rows)
                            dest = p.dump + ((int64_t(e) * P + proj) * p.rows + n) * k + col + wmma_k_fp8(lane, 0);
                        auto bytes = decode8<L, R, Dump>(first + proj * stride + int64_t(step - s) * (32 * R),
                            seeds + (int64_t(proj) * p.groups + step) * 64,
                            table + (NT == 1 ? 0 : proj * size), bit & 31, shift, lane, dest);
                        if constexpr (!Dump) b[proj] = operand(bytes, lane);
                    }
                    if constexpr (!Dump) {
                        #pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            uint64_t bytes = 0;
                            if (x[m]) __builtin_memcpy(&bytes, __builtin_assume_aligned(x[m] + col, 8), 8);
                            auto a = operand(bytes, lane);
                            #pragma unroll
                            for (int proj = 0; proj < P; ++proj)
                                acc[proj][m] = RDNA_WMMA(a, b[proj], acc[proj][m]);
                        }
                    }
                }
            };
            #define RDNA_RATE(R) case R: run(std::integral_constant<int, R>{}); break
            switch (r) {
                RDNA_RATE(1); RDNA_RATE(2); RDNA_RATE(3); RDNA_RATE(4);
                RDNA_RATE(5); RDNA_RATE(6); RDNA_RATE(7); RDNA_RATE(8);
            }
            #undef RDNA_RATE
            s = stop;
        }
        if constexpr (!Dump) if (n < p.rows) {
            auto store = [&](auto tag) {
                constexpr bool paired = decltype(tag)::value;
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    #pragma clang loop unroll(disable)
                    for (int i = 0; i < 8; ++i) {
                        int offset = 16 * m + Wmma::wmma_c_row(lane, i);
                        float hi[P], lo[P] = {};
                        #pragma unroll
                        for (int proj = 0; proj < P; ++proj) {
                            hi[proj] = acc[proj][m][i];
                            if constexpr (paired) {
#if defined(TESSERA_RDNA_GFX11)
                                // Row 2*i + half has its partner four elements away.
                                lo[proj] = acc[proj][m][i ^ 4];
#else
                                // Row 8*half + i needs its partner lane before either half skips the store.
                                lo[proj] = __shfl_xor(hi[proj], 16, 32);
#endif
                            }
                        }
                        if (offset >= available) continue;
                        int pos = begin + offset;
                        if (gridDim.y > 1) {
                            #pragma unroll
                            for (int proj = 0; proj < P; ++proj) {
                                int64_t idx = (int64_t(slice * P + proj) * p.routes + pos) * p.rows + n;
                                if constexpr (paired) {
                                    reinterpret_cast<float2*>(p.partials)[idx] = make_float2(hi[proj], lo[proj]);
                                } else p.partials[idx] = hi[proj];
                            }
                        } else {
                            write_output<P>(p, hi, lo, paired, e, pos, p.sorted ? p.sorted[pos] : pos, n);
                        }
                    }
                }
            };
            if (two_term) store(std::true_type{});
            else store(std::false_type{});
        }
        tile += tile_step;
        item += item_step + (tile >= tiles);
        if (tile >= tiles) tile -= tiles;
    }
#endif
}

template<int P>
__global__ void reduce_splits(Params p, int splits, bool two_term) {
    int64_t count = int64_t(p.routes) * p.rows;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(gridDim.x) * blockDim.x) {
        float hi[P] = {}, lo[P] = {};
        for (int slice = 0; slice < splits; ++slice) {
            #pragma unroll
            for (int proj = 0; proj < P; ++proj) {
                int64_t idx = (slice * P + proj) * count + i;
                if (two_term) {
                    float2 pair = reinterpret_cast<const float2*>(p.partials)[idx];
                    hi[proj] = __fadd_rn(hi[proj], pair.x);
                    lo[proj] = __fadd_rn(lo[proj], pair.y);
                } else hi[proj] = __fadd_rn(hi[proj], p.partials[idx]);
            }
        }
        int m = i / p.rows;
        write_output<P>(p, hi, lo, two_term, 0, m, m, i % p.rows);
    }
}

template<int P, int NT, int MT, bool Dump>
inline hipError_t launch_window(Params p, LaunchShape shape, hipStream_t stream) {
    #define RDNA_WINDOW(L) case L: hipLaunchKernelGGL((kernel<L, P, NT, MT, Dump>), dim3(shape.blocks(), shape.splits), dim3(128), \
        0, stream, p, unsigned(shape.tiles / ((p.rows - 1) / 64 + 1))); break
    switch (p.window) {
        RDNA_WINDOW(10); RDNA_WINDOW(11); RDNA_WINDOW(12); RDNA_WINDOW(13); RDNA_WINDOW(14);
        default: return hipErrorInvalidValue;
    }
    #undef RDNA_WINDOW
    return hipGetLastError();
}

template<int P, int NT>
inline hipError_t launch_tiles(Params p, LaunchShape shape, bool dump, hipStream_t stream) {
    if (dump) return launch_window<P, NT, 1, true>(p, shape, stream);
    hipError_t status;
    if (shape.mt == 1) status = launch_window<P, NT, 1, false>(p, shape, stream);
    else if (shape.mt == 2) status = launch_window<P, NT, 2, false>(p, shape, stream);
    else if constexpr (P == 1) status = launch_window<1, NT, 4, false>(p, shape, stream);
    else return hipErrorInvalidValue;
    if (status != hipSuccess || shape.splits == 1) return status;
    auto blocks = (int64_t(p.routes) * p.rows + 127) / 128;
    hipLaunchKernelGGL((reduce_splits<P>), dim3(unsigned(blocks < INT32_MAX ? blocks : INT32_MAX)), dim3(128),
                       0, stream, p, shape.splits, use_residual(p, shape.mt, p.routes));
    return hipGetLastError();
}

inline hipError_t launch(Params p, int projections, int tables, bool dump, hipStream_t stream,
                         LaunchShape shape) {
    if (!shape.tiles) return hipSuccess;
    if (projections == 1 && tables == 1) return launch_tiles<1, 1>(p, shape, dump, stream);
    if (projections == 2 && tables == 1) return launch_tiles<2, 1>(p, shape, dump, stream);
    if (projections == 2 && tables == 2) return launch_tiles<2, 2>(p, shape, dump, stream);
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

// A contiguous tensor view can start partway through a storage word.
at::Tensor aligned(const at::Tensor& t, uintptr_t bytes) {
    return reinterpret_cast<uintptr_t>(t.const_data_ptr()) % bytes ? t.clone() : t;
}

void run(const Tensors& wire, const Tensors& inputs, const Tensors& routing, at::Tensor out,
         int rows, int window, int top_k, int a_mode, float limit, int routed_bm) {
    TORCH_CHECK(out.is_cuda() && out.is_contiguous(), "RDNA requires contiguous ROCm output");
    const c10::DeviceGuard guard(out.device());
    int wave;
    C10_HIP_CHECK(hipDeviceGetAttribute(&wave, hipDeviceAttributeWarpSize, out.device().index()));
    TORCH_CHECK(wave == 32, "RDNA requires wave32");
    require_planes(wire, out); require_planes(inputs, out); require_planes(routing, out);
    TORCH_CHECK(wire.size() == 6 && wire[1].dim() == 6 && wire[5].dim() == 3, "invalid RDNA wire or tables");
    const auto seeds = aligned(wire[1], 16);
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
    at::Tensor x, x_lo, partials;
    bool dump = inputs.empty();
    if (dump) {
        TORCH_CHECK(out.sizes() == at::IntArrayRef({e, proj, rows, 16LL * groups}), "invalid RDNA DUMP shape");
        p.dump = out.mutable_data_ptr<uint8_t>();
    } else {
        TORCH_CHECK((inputs.size() == 3 || inputs.size() == 5) && out.dim() == 2 && out.size(1) == rows && out.size(0) <= INT32_MAX &&
                    top_k > 0 && out.size(0) % top_k == 0 && a_mode >= 0 && a_mode <= 2, "invalid RDNA routes");
        p.routes = out.size(0);
        int a_rows = a_mode == 0 ? p.routes / top_k : p.routes;
        TORCH_CHECK(inputs[0].sizes() == at::IntArrayRef({a_rows, 16LL * groups}) && inputs[1].numel() == a_rows &&
                    inputs[2].sizes() == at::IntArrayRef({e, proj, rows}), "invalid RDNA activation or scale shape");
        x = aligned(inputs[0], 8);
        p.x = x.const_data_ptr<uint8_t>(); p.a_scale = inputs[1].const_data_ptr<float>();
        p.w_scale = inputs[2].const_data_ptr<float>();
        if (inputs.size() == 5) {
            TORCH_CHECK(inputs[3].sizes() == x.sizes() && inputs[4].sizes() == inputs[1].sizes(),
                        "invalid RDNA x_lo or a_scale_lo shape");
            x_lo = aligned(inputs[3], 8);
            p.x_lo = x_lo.const_data_ptr<uint8_t>(); p.a_scale_lo = inputs[4].const_data_ptr<float>();
        }
        p.out = reinterpret_cast<uint16_t*>(out.mutable_data_ptr<at::BFloat16>());
        if (routing.empty()) {
            TORCH_CHECK(e == 1 && top_k == 1, "dense RDNA needs one expert and one route per token");
        } else {
            TORCH_CHECK((routing.size() == 3 || routing.size() == 4) && routing[0].numel() == int64_t(e) + 1 &&
                        routing[1].numel() == p.routes && routing[2].numel() == int64_t(e) + 1, "invalid RDNA route index");
            TORCH_CHECK(routed_bm == 16 || routed_bm == 32, "RDNA routing needs 16- or 32-row blocks");
            p.offsets = routing[0].const_data_ptr<int32_t>(); p.sorted = routing[1].const_data_ptr<int32_t>();
            p.prefix = routing[2].const_data_ptr<int32_t>();
            if (routing.size() == 4) {
                TORCH_CHECK(proj == 1 && routing[3].numel() == p.routes, "invalid RDNA down route weights");
                p.route_weight = routing[3].const_data_ptr<float>();
            }
        }
    }
    auto shape = launch_shape(rows, p.routes, e, proj, groups, routing.empty() ? 0 : routed_bm, dump);
    if (shape.splits > 1) {
        bool two_term = use_residual(p, shape.mt, p.routes);
        partials = at::empty({shape.splits, proj, p.routes, rows * (two_term ? 2LL : 1LL)}, out.options().dtype(at::kFloat));
        p.partials = partials.mutable_data_ptr<float>();
    }
    C10_HIP_CHECK(launch(p, proj, tables.size(1), dump, c10::hip::getCurrentHIPStream(), shape));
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
    m.def("run", &run, pybind11::arg("wire"), pybind11::arg("inputs"), pybind11::arg("routing"),
          pybind11::arg("out"), pybind11::arg("rows"), pybind11::arg("window"), pybind11::arg("top_k"),
          pybind11::arg("a_mode"), pybind11::arg("limit"), pybind11::arg("routed_bm") = 16);
    m.def("reduce", &reduce);
}
#endif
