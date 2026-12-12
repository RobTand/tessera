#include "rdna_window_reader.cuh"
#include <hip/hip_runtime.h>
#include "rdna_regdirect_common.cuh"

#ifndef TESSERA_RDNA_FAMILY
#error "Set TESSERA_RDNA_FAMILY to BF16 (0), E4M3 (1), or E2M1 (2)"
#endif
namespace tessera::rdna::window {

constexpr int family = TESSERA_RDNA_FAMILY;
static_assert(family >= 0 && family <= 2);
using Code = Entry<family>;
using Tuple = WeightTuple<family>;
constexpr int a_per_entry = family == 2 ? 2 : 1;
enum Op { down, flat_pair, swiglu };
enum Row { token, sorted, flat };

struct Weight {
    Wire wire;
    const Code* table;
    const void* scale;  // FP32 channel scale or group-major pairs of LUT indices.
    const uint8_t* lut;
    float ratio;
};
struct Expert {
    Weight gate, up;
    int entries;
};
// A routed launch reads a prepared descriptor table and the route_pack tables on the device.
// Its block count is a host bound. The kernel reads the live count at prefix[count].
struct Work {
    Expert dense;
    const Expert* experts;
    const int *offsets, *prefix;
    int count, blocks, slices, parts, table_capacity;

    __device__ const Expert& get(int e) const { return experts ? experts[e] : dense; }
};
struct Projection {
    const Code* x;
    const void* a_scale;
    const int* order;
    const float* route_weight;
    uint16_t* out;
    float* partials;
    int rows, n, k, top_k;
    Op op;
    Row source;
    float limit;

    __device__ int slot(int pos) const { return order ? order[pos] : pos; }
    __device__ int input(int pos) const {
        return source == sorted ? pos : (source == token ? slot(pos) / top_k : slot(pos));
    }
};

__device__ inline float scaled(const Projection& p, const Weight& w, float dot, int pos, int n) {
    if constexpr (family == 2) return dot * w.ratio;
    if constexpr (family == 1) dot *= static_cast<const float*>(p.a_scale)[p.input(pos)];
    return dot * static_cast<const float*>(w.scale)[n];
}
__device__ inline void write(const Projection& p, int pos, int n, uint16_t gate, float y) {
    int slot = p.slot(pos);
    if (p.op == swiglu) {
        p.out[int64_t(pos) * p.n + n] = round_bf16(swiglu_bf16(gate, round_bf16(y), p.limit));
    } else if (p.op == flat_pair) {
        auto* row = p.out + int64_t(slot) * (2LL * p.n);
        row[n] = gate;
        row[p.n + n] = round_bf16(y);
    } else {
        if (p.route_weight) y *= p.route_weight[slot];
        p.out[int64_t(slot) * p.n + n] = round_bf16(y);
    }
}

__device__ inline uint8_t scale_pair(const Weight& w, int g, int n, int width) {
    return static_cast<const uint8_t*>(w.scale)[int64_t(g) * (width / 2) + n / 2];
}
#if defined(__HIP_DEVICE_COMPILE__)
// One wave reads adjacent dwords from a column. Each lane decodes one row.
template<int L> __device__ __forceinline__ void decode(DecodePanel<family>& b, const Weight& w,
                                                       const Code* table, int mask, int n0, int g) {
    int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    #pragma clang loop unroll(disable)
    for (int k = wave; k < group_k; k += threads / 32) {
        int col = g * group_k + k;
        Column c = w.wire.column(col);
        #pragma clang loop unroll(disable)
        for (int slab = 0; slab < Tuple::row(outputs) / slab_codes; ++slab) {
            int row = Tuple::row(n0) + slab * slab_codes;
            auto* start = w.wire.slab(c, row);
            uint32_t word = lane < c.rate ? start[lane] : 0;
            if (lane == 31) word = w.wire.seed(start, c, row, col);
            unsigned state = slab_state<L>(lane, c.rate, [&](int i) { return __shfl(word, i & 31); });
            b.codes[b.index(slab * slab_codes + lane, k)] = table[state & mask];
        }
    }
}

template<int F> struct HalfTable {
    uint16_t bits[F == 2 ? 16 : 256]{};
    constexpr HalfTable() {
        for (unsigned i = 0; i < sizeof(bits) / sizeof(bits[0]); ++i)
            bits[i] = F == 2 ? e2m1_to_fp16_bits(i) : e4m3fn_to_fp16_bits(i);
    }
};
template<int F> __device__ __constant__ constexpr HalfTable<F> halves{};

template<bool Fold, int F = family> struct Matrix {
#if defined(TESSERA_RDNA_GFX12)
    static constexpr bool fp8 = F != 0 && !Fold;
#else
    static constexpr bool fp8 = false;
#endif
    using Fragment = std::conditional_t<fp8, uint64_t, std::conditional_t<F == 0, Bf16Fragment, Fp16Fragment>>;

    template<class Fetch> static __device__ Fragment fragment(Fetch code, float scale) {
        int lane = threadIdx.x % 32;
        Fragment f{};
        #pragma unroll
        for (int e = 0; e < (fp8 ? 8 : Wmma::input_elements); ++e) {
            int k = fp8 ? wmma_k_fp8(lane, e) : Wmma::wmma_k_bf16(lane, e);
            auto v = code(k);
            if constexpr (fp8) {
                uint8_t b = F == 2 ? e2m1_to_e4m3fn_byte(v) : v;
                f |= uint64_t(b) << (8 * e);
            } else if constexpr (F == 0) f[e] = v;
            else {
                uint16_t h = halves<F>.bits[uint8_t(v)];
                _Float16 half = __builtin_bit_cast(_Float16, h);
                f[e] = Fold ? static_cast<_Float16>(float(half) * scale) : half;
            }
        }
        return f;
    }
    static __device__ F32Fragment mma(Fragment a, Fragment b, F32Fragment c) {
        if constexpr (F == 0) return wmma_f32_bf16(a, b, c);
#if defined(TESSERA_RDNA_GFX12)
        else if constexpr (fp8) return wmma_f32_fp8(a, b, c);
#endif
        else return wmma_f32_fp16(a, b, c);
    }
};

template<bool Fold, int F = family>
__device__ __forceinline__ typename Matrix<Fold, F>::Fragment fragment_a(const Projection& p, int row, int g, float sa) {
    using M = Matrix<Fold, F>;
    typename M::Fragment a{};
    if (row < 0) return a;
    const auto* src = p.x + (int64_t(row) * p.k + 16 * g) / a_per_entry;
    int h = (threadIdx.x % 32) / 16;
    if constexpr (F == 0) {
        if constexpr (Wmma::input_elements == 16) __builtin_memcpy(&a, src, sizeof(a));
        else {
            uint64_t words[2];
            __builtin_memcpy(&words[0], src + 4 * h, 8);
            __builtin_memcpy(&words[1], src + 4 * h + 8, 8);
            a = __builtin_bit_cast(typename M::Fragment, words);
        }
    } else if constexpr (M::fp8 && F == 1) {
        __builtin_memcpy(&a, src + 8 * h, 8);
    } else if constexpr (F == 2) {
        uint64_t packed;
        __builtin_memcpy(&packed, src, sizeof(packed));
        if constexpr (M::fp8) a = unpack8_e2m1_to_e4m3fn(uint32_t(packed >> (32 * h)));
        else a = M::fragment([&](int k) { return uint8_t((packed >> (4 * k)) & 15); }, sa);
    } else {
        Vec<uint8_t, 16> packed;
        __builtin_memcpy(&packed, src, sizeof(packed));
        a = M::fragment([&](int k) { return packed[k]; }, sa);
    }
    return a;
}

template<bool Fold> __device__ __forceinline__ void multiply(F32Fragment& c, typename Matrix<Fold>::Fragment a,
                                                              typename Matrix<Fold>::Fragment b, float sa, float sw) {
    if constexpr (family == 2 && !Fold) {
        auto dot = Matrix<Fold>::mma(a, b, F32Fragment{});
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float row_scale = __shfl(sa, Wmma::wmma_c_row(threadIdx.x % 32, e));
            c[e] = fmaf(dot[e], row_scale * sw, c[e]);
        }
    } else c = Matrix<Fold>::mma(a, b, c);
}

template<int L, int P, int MT, bool Fold>
__device__ __forceinline__ void sweep(DecodePanel<family> (&panels)[P], const Code* table, const Code* up_table,
                                     const Projection& p, const Expert& w, const int (&rows)[MT], int n0,
                                     int begin, int end, F32Fragment (&c)[P][MT]) {
    int col = threadIdx.x / 32 * 16 + (threadIdx.x & 15), n = n0 + col;
    for (int g = begin; g < end; ++g) {
        decode<L>(panels[0], w.gate, table, w.entries - 1, n0, g);
        if constexpr (P == 2) decode<L>(panels[1], w.up, up_table, w.entries - 1, n0, g);
        __syncthreads();
        typename Matrix<Fold>::Fragment b[P];
        float sw[P];
        #pragma unroll
        for (int i = 0; i < P; ++i) {
            auto& weight = i ? w.up : w.gate;
            sw[i] = 1;
            if constexpr (family == 2)
                sw[i] = n < p.n ? e4m3fn_byte_to_f32(weight.lut[row_nibble(scale_pair(weight, g, n, p.n), n)]) : 0;
            b[i] = Matrix<Fold>::fragment([&](int k) {
                return Tuple::value(panels[i].codes[DecodePanel<family>::index(Tuple::row(col), k)], col, k);
            }, sw[i]);
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float sa = 1;
            if constexpr (family == 2)
                sa = rows[m] >= 0 ? e4m3fn_byte_to_f32(static_cast<const uint8_t*>(p.a_scale)[
                    int64_t(rows[m]) * (p.k / 16) + g]) : 0;
            auto a = fragment_a<Fold>(p, rows[m], g, sa);
            #pragma unroll
            for (int i = 0; i < P; ++i) multiply<Fold>(c[i][m], a, b[i], sa, sw[i]);
        }
        __syncthreads();
    }
}
#endif

template<int P> __device__ inline void finish(const Projection& p, const Expert& w, int r, int n,
                                               float gate, float up) {
    gate = scaled(p, w.gate, gate, r, n);
    if constexpr (P == 1) write(p, r, n, 0, gate);
    else write(p, r, n, round_bf16(gate), scaled(p, w.up, up, r, n));
}

template<int L, Tables T, int MT, bool Fold> __global__ __launch_bounds__(threads)
void window_kernel(Projection p, Work work) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int P = T == Tables::single ? 1 : 2;
    __shared__ DecodePanel<family> panels[P];
    __shared__ Expert current;
    __shared__ int span[2];  // The sorted rows [first, end) of the current expert.
    extern __shared__ uint32_t storage[];
    Code* table = reinterpret_cast<Code*>(storage);
    int tiles = (p.n - 1) / outputs + 1, lane = threadIdx.x % 32, loaded_expert = -1;
    int groups = p.k / 16, per_slice = work.parts / work.slices;
    // One lane reads the live block count, so the task loop stays uniform across the block.
    int blocks = work.prefix ? __builtin_amdgcn_readfirstlane(work.prefix[work.count]) : work.blocks;
    int64_t tasks = int64_t(blocks) * tiles * work.slices;
    for (int64_t task = blockIdx.x; task < tasks; task += gridDim.x) {
        int n0 = int(task % tiles) * outputs, slice = (task / tiles) % work.slices;
        int item = int(task / tiles / work.slices);
        int e = work.experts ? expert_for(work.prefix, work.count, item) : 0;
        if (e != loaded_expert) {
            if (loaded_expert >= 0) __syncthreads();
            const auto& src = work.get(e);
            if (threadIdx.x == 0) {
                current = src;
                span[0] = work.offsets ? work.offsets[e] : 0;
                span[1] = work.offsets ? work.offsets[e + 1] : p.rows;
            }
            for (int i = threadIdx.x; i < src.entries; i += threads) {
                table[i] = src.gate.table[i];
                if constexpr (P == 2)
                    if (src.up.table != src.gate.table && 2 * src.entries <= work.table_capacity)
                        table[src.entries + i] = src.up.table[i];
            }
            __syncthreads();
            loaded_expert = e;
        }
        const Expert& w = current;
        const Code* up_table = table;
        if constexpr (P == 2)
            if (w.up.table != w.gate.table)
                up_table = 2 * w.entries <= work.table_capacity ? table + w.entries : w.up.table;
        int pos = span[0] + (item - (work.prefix ? work.prefix[e] : 0)) * (tokens * MT);
        int n = n0 + 16 * (threadIdx.x / 32) + Wmma::wmma_c_col(lane);
        int rows[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            int64_t r = int64_t(pos) + m * tokens + (lane & 15);
            rows[m] = r < span[1] ? p.input(int(r)) : -1;
        }
        // Keep the same pairwise FP32 tree when one block owns two or four K parts.
        float* carry = reinterpret_cast<float*>(table + work.table_capacity);
        for (int j = 0; j < per_slice; ++j) {
            F32Fragment c[P][MT]{};
            int part = slice * per_slice + j;
            sweep<L, P, MT, Fold>(panels, table, up_table, p, w, rows, n0,
                                  int(int64_t(groups) * part / work.parts),
                                  int(int64_t(groups) * (part + 1) / work.parts), c);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                #pragma clang loop unroll(disable)
                for (int v = 0; v < 8; ++v) {
                    int64_t r = int64_t(pos) + m * tokens + Wmma::wmma_c_row(lane, v);
                    if (r >= span[1] || n >= p.n) continue;
                    float result[P];
                    #pragma unroll
                    for (int i = 0; i < P; ++i) {
                        float value = c[i][m][v];
                        int slot = ((i * MT + m) * 8 + v) * threads + threadIdx.x;
                        int64_t idx = (int64_t(slice * P + i) * p.rows + r) * p.n + n;
                        if (j & 1) value = carry[slot] + value;
                        if (j == 3) value = p.partials[idx] + value;
                        result[i] = value;
                        if (j + 1 == per_slice) {
                            if (work.slices > 1) p.partials[idx] = value;
                        } else if (j & 1) p.partials[idx] = value;
                        else carry[slot] = value;
                    }
                    if (work.slices == 1 && j + 1 == per_slice)
                        finish<P>(p, w, int(r), n, result[0], result[P - 1]);
                }
            }
        }
    }
#endif
}

// N is a multiple of four. Each lane reads four adjacent columns from each partial.
template<int P> __global__ __launch_bounds__(threads) void reduce_kernel(Projection p, Work work) {
    using Quad = float __attribute__((ext_vector_type(4)));
    int64_t stride = int64_t(p.rows) * (p.n / 4);
    auto* parts = reinterpret_cast<const Quad*>(p.partials);
    for (int64_t idx = int64_t(blockIdx.x) * threads + threadIdx.x; idx < stride; idx += int64_t(gridDim.x) * threads) {
        int row = int(idx / (p.n / 4)), n = int(idx % (p.n / 4)) * 4;
        // The route offsets are sorted, including empty experts. A row of a refused expert ID has no expert.
        int lo = 0, hi = work.count;
        if (work.offsets) {
            while (lo < hi) {
                int mid = lo + (hi - lo) / 2;
                if (work.offsets[mid + 1] <= row) lo = mid + 1;
                else hi = mid;
            }
            if (lo == work.count) continue;
        }
        Quad sum[P];
        #pragma unroll
        for (int i = 0; i < P; ++i) {
            auto* a = parts + i * stride + idx;
            sum[i] = a[0] + a[P * stride];
            if (work.slices == 4) sum[i] += a[2 * P * stride] + a[3 * P * stride];
        }
        #pragma unroll
        for (int col = 0; col < 4; ++col) finish<P>(p, work.get(lo), row, n + col, sum[0][col], sum[P - 1][col]);
    }
}

__global__ __launch_bounds__(threads) void sum_kernel(const uint16_t* routed, const uint16_t* shared,
                                                       uint16_t* out, int64_t count, int width, int top_k) {
    for (int64_t i = int64_t(blockIdx.x) * threads + threadIdx.x; i < count; i += int64_t(gridDim.x) * threads) {
        int64_t start = i / width * top_k * width + i % width;
        float sum = 0;
        for (int j = 0; j < top_k; ++j) sum += widen(routed[start + int64_t(j) * width]);
        uint16_t bits = round_bf16(sum);
        out[i] = shared ? round_bf16(widen(shared[i]) + widen(bits)) : bits;
    }
}

template<Tables T, int MT, bool Fold> void launch_tiles(Projection p, Work work, int wgps, hipStream_t stream) {
    constexpr int P = T == Tables::single ? 1 : 2;
    size_t table_bytes = work.table_capacity * sizeof(Code);
    size_t carry = work.parts > work.slices ? P * MT * tokens * outputs * sizeof(float) : 0;
    size_t dynamic = table_bytes + carry;
    constexpr auto fixed = P * sizeof(DecodePanel<family>) + sizeof(Expert) + 2 * sizeof(int);
    constexpr auto max_tables = sizeof(Code) * table_entries<family>(14, P == 2, P == 2);
    static_assert(fixed + max_tables + P * MT * tokens * outputs * sizeof(float) <= lds_bytes);
    int64_t resident = int64_t(wgps) * std::max<int64_t>(2, (2 * lds_bytes) / (fixed + dynamic));
    int64_t tasks = int64_t(work.blocks) * blocks_for(p.n, outputs) * work.slices;
    int64_t budget = work.experts ? resident : std::max(resident, int64_t(wgps) * 8);
    int grid = int(std::min(tasks, budget));
    window_kernel<14, T, MT, Fold><<<grid, threads, dynamic, stream>>>(p, work);
    if (work.slices > 1) {
        int64_t quads = int64_t(p.rows) * (p.n / 4);
        int blocks = int(std::min(resident, (quads + threads - 1) / threads));
        reduce_kernel<P><<<blocks, threads, 0, stream>>>(p, work);
    }
}

template<bool Fold> void launch(Projection p, Work work, int mt, int wgps, hipStream_t stream) {
    if (!p.rows) return;
    if (p.op == down) {
        if (mt == 4) return launch_tiles<Tables::single, 4, Fold>(p, work, wgps, stream);
        if (mt == 2) return launch_tiles<Tables::single, 2, Fold>(p, work, wgps, stream);
        return launch_tiles<Tables::single, 1, Fold>(p, work, wgps, stream);
    }
    if (mt == 2) return launch_tiles<Tables::pair, 2, Fold>(p, work, wgps, stream);
    return launch_tiles<Tables::pair, 1, Fold>(p, work, wgps, stream);
}

inline void split_work(Work& work, const Projection& p, int projections) {
    int tiles = blocks_for(p.n, outputs), groups = p.k / 16;
    work.parts = split_count(tiles, groups);
    // Above this bound, blocks * tiles >= rows * n / 4096 > 1024 / (parts * projections) >= 128,
    // and split_count gives one slice for more than 128 tasks.
    constexpr int64_t partial_bytes = 16LL * 1024 * 1024;
    bool fits = int64_t(p.rows) * p.n <= partial_bytes / (work.parts * projections * sizeof(float));
    work.slices = fits ? work.parts : 1;
}
}  // namespace tessera::rdna::window

#ifndef TESSERA_RDNA_STANDALONE
#include "rdna_window_prepare.cuh"
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPException.h>
#include <c10/hip/HIPStream.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <cmath>

namespace {
using namespace tessera::rdna::window;
using at::Tensor;
using Maybe = std::optional<Tensor>;

int attribute(const Tensor& t, hipDeviceAttribute_t attr) {
    int value;
    C10_HIP_CHECK(hipDeviceGetAttribute(&value, attr, t.device().index()));
    return value;
}
void require_wave32(const Tensor& t) {
    TORCH_CHECK(t.is_cuda() && attribute(t, hipDeviceAttributeWarpSize) == 32,
                "RDNA window requires a ROCm wave32 device");
}
Weight weight(const Prepared& p, float input_global) {
    return {{data<uint32_t>(p.words), data<uint32_t>(p.init), data<uint32_t>(p.seeds), data<Group>(p.groups), p.tile_words, p.k},
            data<Code>(p.table), p.scale.const_data_ptr(), data<uint8_t>(p.lut), p.global / input_global};
}
void require_global(float input_global) {
    TORCH_CHECK(std::isfinite(input_global) && input_global > 0 && (family == 2 || input_global == 1),
                "input_global must be finite and positive for E2M1 or equal 1 for BF16 and E4M3");
}

// The experts of one routed projection. Preparation writes one descriptor per expert to the device.
// The descriptors hold raw addresses, and a caller can replace or resize the storage of a tensor that
// it holds. Thus the stack keeps its own alias of each plane, and each storage refuses a resize.
struct Stack {
    std::vector<Tensor> planes;  // The descriptor table, then an alias of each plane that the table reads.
    int count, n, k, table_capacity;
    bool pair;

    // Python gets new aliases, so it holds no tensor of the stack.
    std::vector<Tensor> tensors() const {
        std::vector<Tensor> aliases;
        for (const auto& t : planes) aliases.push_back(t.alias());
        return aliases;
    }
};
Stack prepare_experts(const std::vector<Prepared*>& gate, const std::vector<Prepared*>& up, float input_global) {
    TORCH_CHECK(!gate.empty() && gate.size() <= INT_MAX && (up.empty() || up.size() == gate.size()),
                "gate/up expert count does not match the operation");
    require_global(input_global);
    Stack s{{Tensor()}, int(gate.size()), gate[0]->n, gate[0]->k, 0, !up.empty()};
    std::vector<Expert> table(s.count);
    for (int e = 0; e < s.count; ++e) {
        const auto& g = *gate[e];
        const auto& u = s.pair ? *up[e] : g;
        for (const auto* w : {&g, &u}) {
            TORCH_CHECK(w->n == s.n && w->k == s.k && w->bits == g.bits && w->words.device() == gate[0]->words.device(),
                        "expert projection shapes, device or paired window_bits differ");
            TORCH_CHECK(w->max_rate <= 8, "routed window rate exceeds 8");
            for (const auto& t : w->tensors()) {
                t.storage().unsafeGetStorageImpl()->set_resizable(false);
                s.planes.push_back(t.alias());
            }
        }
        table[e] = {weight(g, input_global), weight(u, input_global), 1 << g.bits};
        s.table_capacity = std::max(s.table_capacity, table_entries<family>(g.bits, s.pair,
                                                                            table[e].gate.table != table[e].up.table));
    }
    s.planes[0] = at::from_blob(table.data(), {int64_t(s.count * sizeof(Expert))}, at::TensorOptions().dtype(at::kByte))
                      .to(gate[0]->words.device(), at::kByte, false, true);
    return s;
}

// Dense: one weight and no routes. Routed: a prepared stack, and the route_pack offsets, sorted slots
// and M-block prefix on the device. A routed call reads no route table on the host.
Tensor project(const Tensor& x, const Prepared* dense, const Stack* stack, Maybe a_scale,
               const std::vector<Tensor>& routes, int block, Maybe rw, int top_k, int op, int source,
               float limit, float input_global, bool fold) {
    require_wave32(x);
    const c10::DeviceGuard guard(x.device());
    int projections = stack && stack->pair ? 2 : 1;
    TORCH_CHECK(bool(dense) != bool(stack) && (projections == 2 ? op == flat_pair || op == swiglu : op == down),
                "gate/up expert count does not match the operation");
    int n = dense ? dense->n : stack->n, k = dense ? dense->k : stack->k;
    TORCH_CHECK(x.dim() == 2 && x.size(1) == k / a_per_entry && x.size(0) <= INT_MAX, "x shape must be [M,K/arity]");
    plane(x, x, family == 0 ? at::kBFloat16 : family == 1 ? at::kFloat8_e4m3fn : at::kByte, x.numel(), "x");
    TORCH_CHECK(source >= token && source <= flat && top_k > 0, "invalid route source or top_k");
    require_global(input_global);
    TORCH_CHECK((op == down || limit > 0) && (!fold || family == 2), "invalid SwiGLU limit or A4 mode");
    if constexpr (family == 0) {
        TORCH_CHECK(!a_scale, "BF16 has no a_scale");
    } else {
        TORCH_CHECK(a_scale, "a_scale is required");
        if constexpr (family == 2) {
            TORCH_CHECK(a_scale->dim() == 2 && a_scale->size(0) == x.size(0) && a_scale->size(1) == k / 16,
                        "E2M1 a_scale must have shape [M,K/16]");
        }
        plane(*a_scale, x, family == 1 ? at::kFloat : at::kByte, x.size(0) * (family == 1 ? 1 : k / 16), "a_scale");
    }
    TORCH_CHECK(stack ? routes.size() == 3 : routes.empty() && top_k == 1,
                "routed needs offsets, sorted slots and one M-block prefix; dense requires one unit");
    int64_t rows = stack ? routes[1].numel() : x.size(0);
    TORCH_CHECK(rows <= INT_MAX && rows % top_k == 0 && x.size(0) == (source == token ? rows / top_k : rows),
                "route count does not match x or top_k");
    Work work{};
    int mt;
    if (stack) {
        TORCH_CHECK(stack->planes[0].device() == x.device() && input_global == 1 &&
                    (block == 16 || block == 32 || (block == 64 && projections == 1)),
                    "routed stack device, input_global or M-block width does not match the launch");
        plane(routes[0], x, at::kInt, stack->count + 1LL, "route offsets");
        plane(routes[1], x, at::kInt, rows, "sorted route slots");
        plane(routes[2], x, at::kInt, stack->count + 1LL, "route M-block prefix");
        mt = block / tokens;
        work.experts = data<Expert>(stack->planes[0]);
        work.offsets = data<int>(routes[0]);
        work.prefix = data<int>(routes[2]);
        work.count = stack->count;
        work.table_capacity = stack->table_capacity;
        // Each live expert has at most one partial block.
        int64_t live = std::min<int64_t>(rows, stack->count);
        work.blocks = int(live + (rows - live) / block);
    } else {
        TORCH_CHECK(dense->words.device() == x.device(), "dense weight and x devices differ");
        mt = m_tiles(int(rows), false);
        work.dense = {weight(*dense, input_global), weight(*dense, input_global), 1 << dense->bits};
        work.count = 1;
        work.table_capacity = table_entries<family>(dense->bits, false, false);
        work.blocks = blocks_for(int(rows), mt * tokens);
    }
    if (rw) plane(*rw, x, at::kFloat, rows, "route weights");
    Tensor y = at::empty({rows, int64_t(n) * (op == flat_pair ? 2 : 1)}, x.options().dtype(at::kBFloat16));
    if (!rows) return y;
    Projection p{data<Code>(x), data<char>(a_scale), stack ? data<int>(routes[1]) : nullptr, data<float>(rw),
                 static_cast<uint16_t*>(y.data_ptr()), nullptr, int(rows), n, k, top_k, Op(op), Row(source), limit};
    split_work(work, p, projections);
    Tensor partials;
    if (work.slices > 1 || work.parts / work.slices == 4) {
        partials = at::empty({work.slices, projections, rows, n}, x.options().dtype(at::kFloat));
        p.partials = partials.data_ptr<float>();
    }
    auto stream = c10::hip::getCurrentHIPStream();
    int wgps = attribute(x, hipDeviceAttributeMultiprocessorCount);
    if constexpr (family == 2) {
        if (fold) launch<true>(p, work, mt, wgps, stream);
        else launch<false>(p, work, mt, wgps, stream);
    } else launch<false>(p, work, mt, wgps, stream);
    C10_HIP_CHECK(hipGetLastError());
    return y;
}

Tensor sum(const Tensor& routed, int top_k, Maybe shared) {
    require_wave32(routed);
    const c10::DeviceGuard guard(routed.device());
    TORCH_CHECK(routed.dim() == 2 && top_k > 0 && routed.size(0) % top_k == 0 && routed.size(1) <= INT_MAX,
                "routed must have shape [tokens * top_k, width]");
    plane(routed, routed, at::kBFloat16, routed.numel(), "routed");
    auto out = at::empty({routed.size(0) / top_k, routed.size(1)}, routed.options());
    if (shared) {
        TORCH_CHECK(shared->sizes() == out.sizes(), "shared must have shape [tokens,width]");
        plane(*shared, routed, at::kBFloat16, out.numel(), "shared");
    }
    if (out.numel()) {
        unsigned grid = sum_grid_x(out.numel(), attribute(routed, hipDeviceAttributeMaxGridDimX));
        TORCH_CHECK(grid > 0, "token_sum grid X must be positive");
        hipStream_t stream = c10::hip::getCurrentHIPStream();
        sum_kernel<<<grid, threads, 0, stream>>>(data<uint16_t>(routed), data<uint16_t>(shared),
            static_cast<uint16_t*>(out.data_ptr()), out.numel(), int(routed.size(1)), top_k);
        C10_HIP_CHECK(hipGetLastError());
    }
    return out;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<Prepared>(m, "Prepared", pybind11::module_local())
        .def("tensors", &Prepared::tensors).def_readonly("table", &Prepared::table);
    pybind11::class_<Stack>(m, "Stack", pybind11::module_local()).def("tensors", &Stack::tensors);
    m.def("prepare", &prepare_planes<family>);
    m.def("prepare_experts", &prepare_experts);
    m.def("project", &project);
    m.def("token_sum", &sum);
    tessera::rdna::def_route_pack(m);
}
#endif
