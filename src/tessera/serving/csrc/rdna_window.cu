#include "rdna_window_reader.cuh"
#include "rdna_quant.cuh"
#include <hip/hip_runtime.h>

#ifndef TESSERA_RDNA_FAMILY
#error "Set TESSERA_RDNA_FAMILY to BF16 (0), E4M3 (1), or E2M1 (2)"
#endif
namespace tessera::rdna::window {

constexpr int family = TESSERA_RDNA_FAMILY;
static_assert(family >= 0 && family <= 2);
using Code = Entry<family>;
using Tuple = WeightTuple<family>;
constexpr int a_per_entry = family == 2 ? 2 : 1;
constexpr int code_k = Tuple::column(group_k);
enum Op { down, flat_pair, swiglu };
enum Row { token, sorted, flat };

struct Weight {
    Wire wire;
    const Code* table;
    const void* scale;  // FP32 channel scale or group-major pairs of LUT indices.
    const uint8_t* lut;
    float ratio;
};
struct Projection {
    const Code* x;
    const void* a_scale;
    const int *order, *bounds;
    const float* route_weight;
    uint16_t* out;
    int rows, n, k, expert, top_k;
    Op op;
    Row source;
    float limit;

    __device__ int first() const { return bounds ? bounds[expert] : 0; }
    __device__ int end() const { return bounds ? bounds[expert + 1] : rows; }
    __device__ int slot(int pos) const { return order ? order[pos] : pos; }
    __device__ int input(int pos) const {
        return source == sorted ? pos : (source == token ? slot(pos) / top_k : slot(pos));
    }
};

__device__ inline float widen(uint16_t b) { return __builtin_bit_cast(float, uint32_t(b) << 16); }
__device__ inline uint16_t round_bf16(float x) {
    uint32_t b = __builtin_bit_cast(uint32_t, x);
    if ((b & 0x7fffffffu) > 0x7f800000u) return (b >> 16) | 0x40;
    return (b + 0x7fffu + ((b >> 16) & 1)) >> 16;
}
__device__ inline float as_float(Code code) {
    if constexpr (family == 0) return widen(code);
    if constexpr (family == 2) return e4m3fn_byte_to_f32(e2m1_to_e4m3fn_byte(code));
    return e4m3fn_byte_to_f32(code);
}
__device__ inline float scaled(const Projection& p, const Weight& w, float dot, int pos, int n) {
    if constexpr (family == 2) return dot * w.ratio;
    if constexpr (family == 1) dot *= static_cast<const float*>(p.a_scale)[p.input(pos)];
    return dot * static_cast<const float*>(w.scale)[n];
}
__device__ inline void write(const Projection& p, int pos, int n, uint16_t gate, float y) {
    int slot = p.slot(pos);
    if (p.op == swiglu) {
        float g = fminf(widen(gate), p.limit);
        float u = fmaxf(fminf(widen(round_bf16(y)), p.limit), -p.limit);
        p.out[int64_t(pos) * p.n + n] = round_bf16((g / (1.f + expf(-g))) * u);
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
__device__ inline Code activation(Code packed, int k) {
    return a_per_entry == 2 ? (packed >> (4 * (k & 1))) & 15 : packed;
}

template<int L, bool Fold> __device__ float scalar_dot(const Projection& p, const Weight& w, int pos, int n) {
    int m = p.input(pos), row = Tuple::row(n);
    float acc = 0;
    for (int g = 0; g < p.k / 16; ++g) {
        float sa = 1, sw = 1, dot = 0;
        if constexpr (family == 2) {
            sa = e4m3fn_byte_to_f32(static_cast<const uint8_t*>(p.a_scale)[int64_t(m) * (p.k / 16) + g]);
            sw = e4m3fn_byte_to_f32(w.lut[row_nibble(scale_pair(w, g, n, p.n), n)]);
        }
        for (int i = 0; i < 16; ++i) {
            int k = g * 16 + i;
            int col = Tuple::column(k);
            auto c = w.wire.column(col);
            float a = as_float(activation(p.x[(int64_t(m) * p.k + k) / a_per_entry], k));
            float b = as_float(Tuple::value(w.table[state<L>(w.wire, c, row, col)], n, k));
            if constexpr (family == 2 && !Fold) dot = fmaf(a, b, dot);
            else acc = fmaf(a * sa, b * sw, acc);
        }
        if constexpr (family == 2 && !Fold) acc = fmaf(dot, sa * sw, acc);
    }
    return scaled(p, w, acc, pos, n);
}

// One writer per output. Small M needs no split-K workspace or route atomics.
template<int L, bool Fold> __global__ __launch_bounds__(threads)
void small_kernel(Projection p, Weight gate, Weight up) {
    int n = int(blockIdx.x) * threads + threadIdx.x;
    int pos = p.first() + int(blockIdx.y);
    if (pos >= p.end() || n >= p.n) return;
    float g = scalar_dot<L, Fold>(p, gate, pos, n);
    if (p.op == down) write(p, pos, n, 0, g);
    else write(p, pos, n, round_bf16(g), scalar_dot<L, Fold>(p, up, pos, n));
}

#if defined(__HIP_DEVICE_COMPILE__)
template<class S> __device__ void load_a(S& s, const Projection& p, int pos0, int end, int g) {
    for (int i = threadIdx.x; i < tokens * group_k / a_per_entry; i += threads) {
        int r = i / (16 / a_per_entry), j = i % (16 / a_per_entry);
        s.a.x[r][j] = pos0 + r < end ? p.x[(int64_t(p.input(pos0 + r)) * p.k + 16 * g) / a_per_entry + j] : 0;
    }
    if constexpr (family == 2) {
        int r = threadIdx.x;
        if (r < tokens) s.a.scales[r] = pos0 + r < end ? static_cast<const uint8_t*>(p.a_scale)[
            int64_t(p.input(pos0 + r)) * (p.k / 16) + g] : 0;
    }
}

template<int L, class Panel> __device__ void load_words(Panel& b, const Weight& w, int n0, int g, int width) {
    constexpr int stride = rate_cap<family, L> + 1;
    for (int i = threadIdx.x; i < int(sizeof(b.slabs) / sizeof(uint32_t)); i += threads) {
        int j = i / stride, word = i % stride, k = j % code_k, slab = j / code_k;
        int col = g * code_k + k;
        Column c = w.wire.column(col);
        if (word <= c.rate) {
            int row = Tuple::row(n0) + slab * slab_codes;
            auto* start = w.wire.slab(c, row);
            b.slabs[slab][k][word] = word ? start[word - 1] : w.wire.seed(start, c, row, col);
        }
    }
    if constexpr (family == 2) {
        int i = threadIdx.x;
        if (i < outputs / 2) b.plane[i] = n0 + 2 * i < width ? scale_pair(w, g, n0 + 2 * i, width) : 0;
    }
}

template<int L, class Panel> __device__ void decode(Panel& b, const Weight& w, const Code* table, int g) {
    for (int i = threadIdx.x; i < Tuple::row(outputs) * code_k; i += threads) {
        int row = i / code_k, k = i % code_k;
        int rate = w.wire.column(g * code_k + k).rate;
        b.codes[row][k] = table[staged_state<L>(b.slabs[row / 32][k], rate, row)];
    }
}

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
                uint16_t h = F == 2 ? e2m1_to_fp16_bits(v) : e4m3fn_to_fp16_bits(v);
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

template<bool Fold, class S> __device__ auto fragment_a(const S& s) {
    int row = threadIdx.x & 15;
    float scale = 1;
    if constexpr (Fold) scale = e4m3fn_byte_to_f32(s.a.scales[row]);
    return Matrix<Fold>::fragment([&](int k) { return activation(s.a.x[row][k / a_per_entry], k); }, scale);
}

template<bool Fold, class S, class Panel> __device__ void multiply(
    F32Fragment& c, typename Matrix<Fold>::Fragment a, const S& s, const Panel& panel) {
    int lane = threadIdx.x % 32, n = (threadIdx.x / 32) * 16 + Wmma::wmma_c_col(lane);
    float sw = 1;
    if constexpr (family == 2) sw = e4m3fn_byte_to_f32(panel.lut[row_nibble(panel.plane[n / 2], n)]);
    auto b = Matrix<Fold>::fragment([&](int k) {
        return Tuple::value(panel.codes[Tuple::row(n)][Tuple::column(k)], n, k);
    }, sw);
    if constexpr (family == 2 && !Fold) {
        auto dot = Matrix<Fold>::mma(a, b, F32Fragment{});
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float sa = e4m3fn_byte_to_f32(s.a.scales[Wmma::wmma_c_row(lane, e)]);
            c[e] = fmaf(dot[e], sa * sw, c[e]);
        }
    } else c = Matrix<Fold>::mma(a, b, c);
}

template<int L, Tables T, bool Fold> __device__ __forceinline__ void sweep(
    Storage<family, L, T>& s, const Projection& p, const Weight& w, const Weight& up,
    F32Fragment& c, F32Fragment& u, int pos, int end, int n0) {
    using S = Storage<family, L, T>;
    for (int i = threadIdx.x; i < (1 << L); i += threads) {
        s.tables[0][i] = w.table[i];
        if constexpr (T == Tables::distinct) s.tables[1][i] = up.table[i];
    }
    if constexpr (family == 2) {
        if (threadIdx.x < 16) {
            s.b[0].lut[threadIdx.x] = w.lut[threadIdx.x];
            if constexpr (S::pair) s.b[1].lut[threadIdx.x] = up.lut[threadIdx.x];
        }
    }
    for (int g = 0; g < p.k / 16; ++g) {
        load_a(s, p, pos, end, g);
        load_words<L>(s.b[0], w, n0, g, p.n);
        if constexpr (S::panels == 2) load_words<L>(s.b[1], up, n0, g, p.n);
        __syncthreads();
        decode<L>(s.b[0], w, s.tables[0], g);
        if constexpr (S::panels == 2) decode<L>(s.b[1], up, s.tables[T == Tables::distinct], g);
        __syncthreads();
        auto a = fragment_a<Fold>(s);
        multiply<Fold>(c, a, s, s.b[0]);
        if constexpr (S::pair && S::panels == 1) {
            __syncthreads();
            load_words<L>(s.b[0], up, n0, g, p.n);
            __syncthreads();
            decode<L>(s.b[0], up, s.tables[T == Tables::distinct], g);
            __syncthreads();
        }
        if constexpr (S::pair) multiply<Fold>(u, a, s, s.b[S::panels - 1]);
        __syncthreads();
    }
}
#endif

template<int L, Tables T, bool Fold> __global__ __launch_bounds__(threads)
void window_kernel(Projection p, Weight gate, Weight up) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ Storage<family, L, T> s;
    static_assert(sizeof(s) <= 38 * 1024);
    int pos = p.first() + int(blockIdx.y) * tokens, end = p.end();
    if (pos >= end) return;
    int n0 = int(blockIdx.x) * outputs, lane = threadIdx.x % 32;
    int n = n0 + 16 * (threadIdx.x / 32) + Wmma::wmma_c_col(lane);
    F32Fragment g{}, u{};
    sweep<L, T, Fold>(s, p, gate, up, g, u, pos, end, n0);
    using Packed = Vec<uint16_t, 8>;
    Packed saved{};
    if constexpr (T != Tables::single) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int r = pos + Wmma::wmma_c_row(lane, e);
            if (r < end && n < p.n) saved[e] = round_bf16(scaled(p, gate, g[e], r, n));
        }
        if constexpr (T == Tables::sequential) {
            __syncthreads();
            sweep<L, T, Fold>(s, p, up, up, u, g, pos, end, n0);
        }
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        int r = pos + Wmma::wmma_c_row(lane, e);
        if (r < end && n < p.n) write(p, r, n, saved[e], T == Tables::single
            ? scaled(p, gate, g[e], r, n) : scaled(p, up, u[e], r, n));
    }
#endif
}

__global__ __launch_bounds__(threads) void sum_kernel(const uint16_t* routed, const uint16_t* shared,
                                                       uint16_t* out, int64_t count, int width, int top_k) {
    int64_t i = int64_t(blockIdx.x) * threads + threadIdx.x;
    if (i >= count) return;
    int64_t start = i / width * top_k * width + i % width;
    float sum = 0;
    for (int j = 0; j < top_k; ++j) sum += widen(routed[start + int64_t(j) * width]);
    uint16_t bits = round_bf16(sum);
    out[i] = shared ? round_bf16(widen(shared[i]) + widen(bits)) : bits;
}

template<int L, bool Fold> void launch_width(Projection p, Weight g, Weight u, bool small, hipStream_t stream) {
    if (small) {
        dim3 grid((p.n - 1) / threads + 1, p.rows);
        small_kernel<L, Fold><<<grid, threads, 0, stream>>>(p, g, u);
    } else {
        dim3 grid((p.n - 1) / outputs + 1, (p.rows - 1) / tokens + 1);
        if (p.op == down) {
            window_kernel<L, Tables::single, Fold><<<grid, threads, 0, stream>>>(p, g, u);
        } else if (g.table == u.table) {
            window_kernel<L, Tables::shared, Fold><<<grid, threads, 0, stream>>>(p, g, u);
        } else if constexpr (family == 0 && L == 14) {
            window_kernel<L, Tables::sequential, Fold><<<grid, threads, 0, stream>>>(p, g, u);
        } else {
            window_kernel<L, Tables::distinct, Fold><<<grid, threads, 0, stream>>>(p, g, u);
        }
    }
}

template<bool Fold> void launch(int bits, Projection p, Weight g, Weight u, bool small, hipStream_t stream) {
    if (!p.rows) return;
    switch (bits) {
        case 10: return launch_width<10, Fold>(p, g, u, small, stream);
        case 11: return launch_width<11, Fold>(p, g, u, small, stream);
        case 12: return launch_width<12, Fold>(p, g, u, small, stream);
        case 13: return launch_width<13, Fold>(p, g, u, small, stream);
        case 14: return launch_width<14, Fold>(p, g, u, small, stream);
        default: throw std::invalid_argument("window_bits must be in 10..14");
    }
}
}  // namespace tessera::rdna::window

#ifndef TESSERA_RDNA_STANDALONE
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <cmath>

namespace {
using namespace tessera::rdna::window;
using at::Tensor;
using Maybe = std::optional<Tensor>;

const auto* properties(const Tensor& t) {
    TORCH_CHECK(t.is_cuda(), "RDNA window requires a ROCm tensor");
    const auto* prop = at::cuda::getDeviceProperties(t.device().index());
    TORCH_CHECK(prop->warpSize == 32, "RDNA window requires wave32 on ", t.device());
    return prop;
}
void plane(const Tensor& t, const Tensor& ref, at::ScalarType dtype, int64_t size, const char* name) {
    TORCH_CHECK(t.device() == ref.device() && t.is_contiguous() && t.scalar_type() == dtype && t.numel() == size,
                name, " must be contiguous on ", ref.device(), " with dtype ", dtype, " and ", size, " elements");
}
template<class T> const T* data(const Tensor& t) { return static_cast<const T*>(t.const_data_ptr()); }
template<class T> const T* data(const Maybe& t) { return t ? data<T>(*t) : nullptr; }

Tensor compact_storage(const Tensor& t) { return t.storage().nbytes() == t.nbytes() ? t : t.clone(); }
Maybe compact_storage(const Maybe& t) { return t ? Maybe(compact_storage(*t)) : std::nullopt; }

struct Prepared {
    Tensor words, groups, table, scale;
    Maybe lut, init, seeds;
    int n, k, bits, tile_words, max_rate;
    float global;

    Weight weight(float input_global) const {
        return {{data<uint32_t>(words), data<uint32_t>(init), data<uint32_t>(seeds), data<Group>(groups), tile_words, Tuple::column(k)},
                data<Code>(table), scale.const_data_ptr(), data<uint8_t>(lut), global / input_global};
    }
    std::vector<Tensor> tensors() const {
        std::vector<Tensor> planes{words, groups, table, scale};
        for (const auto* t : {&lut, &init, &seeds}) if (*t) planes.push_back(**t);
        return planes;
    }
};

Prepared prepare(Tensor words, const Tensor& perm, const Tensor& runs, Tensor table, Tensor scale,
                 Maybe lut, Maybe init, Maybe seeds, int n, int k, int bits, float global) {
    properties(words);
    const c10::cuda::CUDAGuard guard(words.device());
    TORCH_CHECK(bits >= 10 && bits <= 14, "window_bits must be in 10..14");
    TORCH_CHECK(n > 0 && n % 4 == 0, "N must be a positive multiple of 4");
    TORCH_CHECK(k > 0 && k % 16 == 0, "K must be a positive multiple of 16");
    TORCH_CHECK(std::isfinite(global) && global > 0, "weight_global must be finite and positive");
    int cols = Tuple::column(k);
    plane(perm, words, at::kInt, cols, "perm");
    TORCH_CHECK(runs.dim() == 2 && runs.size(1) == 4 && runs.size(0) <= cols, "runs must have shape [runs,4]");
    plane(runs, words, at::kInt, runs.numel(), "runs");
    auto order = perm.cpu(), rows = runs.cpu();
    auto meta = layout(data<int>(order), cols, data<Run>(rows), int(runs.size(0)), family == 0 ? bits : 8);
    int tiles = (Tuple::row(n) - 1) / tile_codes + 1;
    plane(words, words, at::kInt, int64_t(tiles) * meta.tile_words, "words");
    plane(table, words, family == 0 ? at::kBFloat16 : at::kByte, 1 << bits, "composed table");
    if constexpr (family == 2) {
        plane(scale, words, at::kByte, int64_t(k / 16) * (n / 2), "scale_plane");
        TORCH_CHECK(lut.has_value(), "scale_lut is required");
        plane(*lut, words, at::kByte, 16, "scale_lut");
    } else {
        TORCH_CHECK(!lut, "channel scales cannot have a scale_lut");
        plane(scale, words, at::kFloat, n, "weight channel scale");
    }
    if (init) plane(*init, words, at::kInt, cols, "initial_state");
    if (seeds) {
        TORCH_CHECK(seeds->dim() == 2 && seeds->size(0) == tiles && seeds->size(1) == cols,
                    "tile_seeds must have shape [tiles,K]");
        plane(*seeds, words, at::kInt, int64_t(tiles) * cols, "tile_seeds");
    }
    static_assert(sizeof(Group) == 33 * sizeof(int) && sizeof(Run) == 4 * sizeof(int));
    auto groups = at::from_blob(meta.groups.data(), {cols / 16, 33}, at::TensorOptions().dtype(at::kInt)).to(words.device());
    return {compact_storage(words), groups, compact_storage(table), compact_storage(scale), compact_storage(lut),
            compact_storage(init), compact_storage(seeds), n, k, bits, meta.tile_words, meta.max_rate, global};
}

Tensor project(const Tensor& x, const std::vector<Prepared*>& gate, const std::vector<Prepared*>& up,
               Maybe a_scale, Maybe order, Maybe bounds, Maybe rw, int top_k, int op, int source,
               float limit, float input_global, bool fold) {
    const auto* props = properties(x);
    const c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(!gate.empty() && ((op == down && up.empty()) || ((op == flat_pair || op == swiglu) && up.size() == gate.size())),
                "gate/up expert count does not match the operation");
    int n = gate[0]->n, k = gate[0]->k;
    TORCH_CHECK(x.dim() == 2 && x.size(1) == k / a_per_entry && x.size(0) <= INT_MAX, "x shape must be [M,K/arity]");
    plane(x, x, family == 0 ? at::kBFloat16 : family == 1 ? at::kFloat8_e4m3fn : at::kByte, x.numel(), "x");
    TORCH_CHECK(source >= token && source <= flat && top_k > 0, "invalid route source or top_k");
    TORCH_CHECK(std::isfinite(input_global) && input_global > 0, "input_global must be finite and positive");
    TORCH_CHECK(limit >= 0 && (!fold || family == 2), "invalid SwiGLU limit or A4 mode");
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
    int64_t rows = order ? order->numel() : x.size(0);
    TORCH_CHECK(rows <= INT_MAX && rows % top_k == 0 && x.size(0) == (source == token ? rows / top_k : rows),
                "route count does not match x or top_k");
    if (order) {
        TORCH_CHECK(bounds, "expert bounds are required");
        plane(*order, x, at::kInt, rows, "sorted route slots");
        plane(*bounds, x, at::kInt, int64_t(gate.size()) + 1, "expert bounds");
    } else TORCH_CHECK(!bounds && gate.size() == 1 && top_k == 1, "dense requires one unit");
    if (rw) plane(*rw, x, at::kFloat, rows, "route weights");
    bool small = rows / top_k <= 8;
    TORCH_CHECK(!rows || (small ? rows : (rows - 1) / 16 + 1) <= props->maxGridSize[1], "rows exceed device grid Y");
    Tensor y = at::empty({rows, int64_t(n) * (op == flat_pair ? 2 : 1)}, x.options().dtype(at::kBFloat16));
    Projection p{data<Code>(x), data<char>(a_scale), data<int>(order), data<int>(bounds), data<float>(rw),
                 static_cast<uint16_t*>(y.data_ptr()), int(rows), n, k, 0, top_k, Op(op), Row(source), limit};
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    for (size_t e = 0; e < gate.size(); ++e) {
        const auto& g = *gate[e];
        const auto& u = up.empty() ? g : *up[e];
        for (const auto* w : {&g, &u}) {
            TORCH_CHECK(w->n == n && w->k == k && w->bits == g.bits && w->words.device() == x.device(),
                        "expert projection shapes, device or paired window_bits differ");
            TORCH_CHECK(!order || w->max_rate <= 8, "routed window rate exceeds 8");
        }
        p.expert = int(e);
        if (family == 2 && fold) {
            if constexpr (family == 2) launch<true>(g.bits, p, g.weight(input_global), u.weight(input_global), small, stream);
        } else launch<false>(g.bits, p, g.weight(input_global), u.weight(input_global), small, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

Tensor sum(const Tensor& routed, int top_k, Maybe shared) {
    const auto* props = properties(routed);
    const c10::cuda::CUDAGuard guard(routed.device());
    TORCH_CHECK(routed.dim() == 2 && top_k > 0 && routed.size(0) % top_k == 0 && routed.size(1) <= INT_MAX,
                "routed must have shape [tokens * top_k, width]");
    plane(routed, routed, at::kBFloat16, routed.numel(), "routed");
    auto out = at::empty({routed.size(0) / top_k, routed.size(1)}, routed.options());
    if (shared) {
        TORCH_CHECK(shared->sizes() == out.sizes(), "shared must have shape [tokens,width]");
        plane(*shared, routed, at::kBFloat16, out.numel(), "shared");
    }
    if (out.numel()) {
        int64_t blocks = (out.numel() - 1) / threads + 1;
        TORCH_CHECK(blocks <= props->maxGridSize[0], "token_sum exceeds grid X");
        hipStream_t stream = at::cuda::getCurrentCUDAStream();
        sum_kernel<<<blocks, threads, 0, stream>>>(data<uint16_t>(routed), data<uint16_t>(shared),
            static_cast<uint16_t*>(out.data_ptr()), out.numel(), int(routed.size(1)), top_k);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<Prepared>(m, "Prepared", pybind11::module_local())
        .def("tensors", &Prepared::tensors).def_readonly("table", &Prepared::table);
    m.def("prepare", &prepare);
    m.def("project", &project);
    m.def("token_sum", &sum);
}
#endif
