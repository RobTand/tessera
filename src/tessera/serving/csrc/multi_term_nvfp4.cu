#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cfloat>
#include <type_traits>

namespace {
constexpr unsigned FULL = 0xffffffff;
constexpr int THREADS = 256;

template<int Width>
__device__ float max_lanes(float v) {
    #pragma unroll
    for (int shift = Width / 2; shift; shift /= 2)
        v = fmaxf(v, __shfl_xor_sync(FULL, v, shift, Width));
    return v;
}

__device__ uint8_t encode(float v, float s, float a) {
    return __nv_cvt_float_to_fp4(s ? __fdiv_rn(v * a, s) : 0.f, __NV_E2M1, cudaRoundNearest);
}

__device__ float decode(uint8_t code, float s, float a) {
    __nv_fp4_e2m1 val;
    val.__x = code;
    return fmaxf(-FLT_MAX, fminf(FLT_MAX, __fdiv_rn(float(val) * s, a)));
}

template<int K, int Lanes>
__global__ void quantize_pairs(const __nv_bfloat16 *x, uint8_t *q, uint8_t *sf,
                               float *globals, const bool *is_padding, int32_t *active_m1,
                               int rows, int row_div, int terms) {
    static_assert(K % (2 * Lanes) == 0, "K must divide evenly into 2*Lanes");
    static_assert(Lanes % 32 == 0 && Lanes <= 1024, "Lanes must be a warp multiple <= 1024");
    constexpr int pairs = K / (2 * Lanes);
    const int lane = threadIdx.x;
    const int r = blockIdx.x;
    if (is_padding && is_padding[r / row_div]) {
        if (active_m1 && r == 0 && lane == 0) active_m1[0] = 0;
        for (int term = 0; term < terms; ++term) {
            int64_t row = int64_t(term) * rows + r;
            if (lane == 0) globals[row] = 1.f;
            #pragma unroll
            for (int j = 0; j < pairs; ++j) {
                int64_t index = row * (K / 2) + j * Lanes + lane;
                q[index] = 0;
                if (lane % 8 == 0) sf[index / 8] = 0;
            }
        }
        return;
    }
    if (active_m1 && r == 0 && lane == 0) active_m1[0] = 1;
    float lo[pairs], hi[pairs], peak = 0;
    #pragma unroll
    for (int j = 0; j < pairs; ++j) {
        int64_t i = int64_t(r) * K + 2 * (j * Lanes + lane);
        lo[j] = __bfloat162float(x[i]);
        hi[j] = __bfloat162float(x[i + 1]);
        CUDA_KERNEL_ASSERT(isfinite(lo[j]) && isfinite(hi[j]) && "x must be finite");
        peak = fmaxf(peak, fmaxf(fabsf(lo[j]), fabsf(hi[j])));
    }
    __shared__ float maxima[Lanes / 32];
    for (int term = 0; term < terms; ++term) {
        float warp_peak = max_lanes<32>(peak);
        if (lane % 32 == 0) maxima[lane / 32] = warp_peak;
        __syncthreads();
        float row_peak = max_lanes<32>(lane % 32 < Lanes / 32 ? maxima[lane % 32] : 0.f);
        __syncthreads();
        float a = __fdiv_rn(row_peak, 2688.f) == 0 ? 1.f : fminf(FLT_MAX, __fdiv_rn(2688.f, row_peak));
        int64_t row = int64_t(term) * rows + r;
        if (lane == 0) globals[row] = a;
        peak = 0;
        #pragma unroll
        for (int j = 0; j < pairs; ++j) {
            int64_t index = row * (K / 2) + j * Lanes + lane;
            float group = max_lanes<8>(fmaxf(fabsf(lo[j]), fabsf(hi[j])));
            __nv_fp8_e4m3 scale(__fdiv_rn(group, 6.f) * a);
            float s = float(scale);
            if (lane % 8 == 0) sf[index / 8] = scale.__x;
            float2 v = s ? make_float2(__fdiv_rn(lo[j] * a, s), __fdiv_rn(hi[j] * a, s)) : make_float2(0, 0);
            uint8_t bits = __nv_cvt_float2_to_fp4x2(v, __NV_E2M1, cudaRoundNearest);
            uint8_t l = bits & 15, h = bits >> 4;
            q[index] = bits;
            if (term + 1 < terms) {
                float magnitude = decode(lane % 8, s, a);
                float low = __shfl_sync(FULL, magnitude, l & 7, 8);
                float high = __shfl_sync(FULL, magnitude, h & 7, 8);
                lo[j] -= l & 8 ? -low : low;
                hi[j] -= h & 8 ? -high : high;
                peak = fmaxf(peak, fmaxf(fabsf(lo[j]), fabsf(hi[j])));
            }
        }
    }
}

__global__ void quantize_row(const __nv_bfloat16 *x, uint8_t *q, uint8_t *sf,
                             float *globals, const bool *is_padding, int32_t *active_m1,
                             int rows, int row_div, int k, int terms) {
    extern __shared__ float residual[];
    __shared__ float maxima[THREADS / 32];
    const int lane = threadIdx.x, row = blockIdx.x;
    if (is_padding && is_padding[row / row_div]) {
        if (active_m1 && row == 0 && lane == 0) active_m1[0] = 0;
        for (int term = 0; term < terms; ++term) {
            const int64_t index = int64_t(term) * rows + row;
            if (lane == 0) globals[index] = 1.f;
            for (int i = 2 * lane; i < k; i += 2 * THREADS) {
                if (lane % 8 == 0) sf[index * (k / 16) + i / 16] = 0;
                q[index * (k / 2) + i / 2] = 0;
            }
        }
        return;
    }
    if (active_m1 && row == 0 && lane == 0) active_m1[0] = 1;
    float peak = 0;
    for (int i = lane; i < k; i += THREADS) {
        const float v = __bfloat162float(x[int64_t(row) * k + i]);
        CUDA_KERNEL_ASSERT(isfinite(v) && "x must be finite");
        residual[i] = v;
        peak = fmaxf(peak, fabsf(v));
    }
    __syncthreads();
    for (int term = 0; term < terms; ++term) {
        peak = max_lanes<32>(peak);
        if (lane % 32 == 0) maxima[lane / 32] = peak;
        __syncthreads();
        if (lane < 32) {
            peak = max_lanes<32>(lane < THREADS / 32 ? maxima[lane] : 0.f);
            if (lane == 0)
                maxima[0] = __fdiv_rn(peak, 2688.f) == 0 ? 1.f : fminf(FLT_MAX, __fdiv_rn(2688.f, peak));
        }
        __syncthreads();
        float a = maxima[0];
        peak = 0;
        const int64_t index = int64_t(term) * rows + row;
        if (lane == 0) globals[index] = a;
        for (int i = 2 * lane; i < k; i += 2 * THREADS) {
            float lo = residual[i], hi = residual[i + 1];
            float group = max_lanes<8>(fmaxf(fabsf(lo), fabsf(hi)));
            __nv_fp8_e4m3 scale(__fdiv_rn(group, 6.f) * a);
            if (lane % 8 == 0) sf[index * (k / 16) + i / 16] = scale.__x;
            float s = float(scale);
            uint8_t a0 = encode(lo, s, a), a1 = encode(hi, s, a);
            q[index * (k / 2) + i / 2] = a0 | (a1 << 4);
            if (term + 1 < terms) {
                residual[i] = lo - decode(a0, s, a);
                residual[i + 1] = hi - decode(a1, s, a);
                peak = fmaxf(peak, fmaxf(fabsf(residual[i]), fabsf(residual[i + 1])));
            }
        }
        __syncthreads();
    }
}

void launch_quantize(const __nv_bfloat16 *input, uint8_t *q, uint8_t *sf, float *a,
                     const bool *is_padding, int32_t *active_m1, int rows, int row_div, int k, int terms,
                     int device, cudaStream_t stream) {
    if (k == 1024) {
        quantize_pairs<1024, 512><<<rows, 512, 0, stream>>>(input, q, sf, a, is_padding, active_m1, rows, row_div, terms);
    } else if (k == 1792) {
        quantize_pairs<1792, 896><<<rows, 896, 0, stream>>>(input, q, sf, a, is_padding, active_m1, rows, row_div, terms);
    } else if (k == 2048) {
        quantize_pairs<2048, 1024><<<rows, 1024, 0, stream>>>(input, q, sf, a, is_padding, active_m1, rows, row_div, terms);
    } else if (k == 4096) {
        quantize_pairs<4096, 1024><<<rows, 1024, 0, stream>>>(input, q, sf, a, is_padding, active_m1, rows, row_div, terms);
    } else {
        int max_shared = 0;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
        cudaFuncAttributes attr;
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, quantize_row));
        TORCH_CHECK(int64_t(k) <= int64_t(max_shared - attr.sharedSizeBytes) / int64_t(sizeof(float)),
                    "K exceeds the on-chip residual capacity on this device");
        if (k * sizeof(float) > attr.maxDynamicSharedSizeBytes)
            C10_CUDA_CHECK(cudaFuncSetAttribute(quantize_row, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                max_shared - attr.sharedSizeBytes));
        quantize_row<<<rows, THREADS, k * sizeof(float), stream>>>(
            input, q, sf, a, is_padding, active_m1, rows, row_div, k, terms);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> quantize_impl(
    at::Tensor x, int64_t terms, at::Tensor is_padding) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
                "x must be contiguous CUDA BF16");
    TORCH_CHECK(x.dim() == 2 && x.numel() && x.size(1) % 64 == 0 && x.size(0) <= INT_MAX &&
                terms >= 1 && terms <= 4, "invalid x shape or num_terms");
    const bool *pad_ptr = nullptr;
    if (is_padding.defined() && is_padding.numel() > 0) {
        TORCH_CHECK(is_padding.device() == x.device() && is_padding.is_contiguous() &&
                    is_padding.scalar_type() == at::kBool && is_padding.dim() == 1 &&
                    is_padding.size(0) == x.size(0),
                    "is_padding must be contiguous CUDA bool of shape [rows]");
        pad_ptr = is_padding.data_ptr<bool>();
    }
    c10::cuda::CUDAGuard guard(x.device());
    const int rows = x.size(0), k = x.size(1);
    auto q = at::empty({terms, rows, k / 2}, x.options().dtype(at::kByte));
    auto sf = at::empty({terms, rows, k / 16}, q.options());
    auto a = at::empty({terms, rows}, x.options().dtype(at::kFloat));
    auto stream = c10::cuda::getCurrentCUDAStream();
    launch_quantize(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                    q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), a.data_ptr<float>(),
                    pad_ptr, nullptr, rows, 1, k, terms, x.get_device(), stream);
    return {q, sf, a};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> quantize(at::Tensor x, int64_t terms) {
    return quantize_impl(x, terms, at::Tensor());
}

__device__ uint32_t word(const uint8_t *p) {
    p = static_cast<const uint8_t*>(__builtin_assume_aligned(p, 4));
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

constexpr int capacity(int terms) {
    constexpr int rows[] = {ROUTES_T1, ROUTES_T2, ROUTES_T3, ROUTES_T4};
    return terms >= 1 && terms <= 4 ? rows[terms - 1] : 0;
}

template<int T, bool bulk = false>
__global__ void projection(const uint8_t *q, const uint8_t *sf, const float *a,
                           const uint8_t *wq, const uint8_t *ws, const float *wg,
                           __nv_bfloat16 *out, int m, int n, int k, int experts,
                           int64_t expert_stride, int64_t row_stride) {
    constexpr int routes = capacity(T);
    const int lane = threadIdx.x % 32, g = lane / 4, sub = lane % 4;
    const int col = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 8;
    if (col >= n) return;
    if constexpr (bulk) {
        if (lane == 0) {
            int cols = min(8, n - col);
            int64_t row = int64_t(blockIdx.z) * n + col;
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(wq + row * (k / 2)), "r"(cols * (k / 2)));
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(ws + row * (k / 16)), "r"(cols * (k / 16)));
        }
    } else if (experts > 1) {
        constexpr int sector_bytes = 32, prefetch_bytes = 2 * sector_bytes;
        const int cols = min(8, n - col);
        const int64_t row = int64_t(blockIdx.z) * n + col;
        for (int64_t off = lane * prefetch_bytes; off < int64_t(cols) * (k / 2); off += 32 * prefetch_bytes)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(wq + row * (k / 2) + off));
        for (int64_t off = lane * prefetch_bytes; off < int64_t(cols) * (k / 16); off += 32 * prefetch_bytes)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(ws + row * (k / 16) + off));
    }
    const int e = blockIdx.z, first = blockIdx.y * 16;
    // Each lane carries one fragment from each half of the 16-row tile.
    int64_t act[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int r = g + 8 * h, route = first + r % routes, term = r / routes;
        act[h] = route < m && term < T ? (int64_t(term) * experts + e) * m + route : -1;
    }
    const int64_t base = int64_t(e) * m + first;
    const int64_t low = act[0] >= 0 ? act[0] : base;
    const int64_t high = act[1] >= 0 ? act[1] : low;
    const int64_t scale_row = sub == 0 ? low : high;
    const int64_t weight = int64_t(e) * n + min(col + g, n - 1);
    float d[4] = {};
    const uint16_t zero = 0;
    for (int i = 0; i < k; i += 64) {
        uint32_t av[4] = {}, bv[2] = {};
        const uint8_t *lo = q + low * (k / 2) + i / 2 + 4 * sub;
        const uint8_t *hi = q + high * (k / 2) + i / 2 + 4 * sub;
        av[0] = word(lo); av[2] = word(lo + 16);
        av[1] = word(hi); av[3] = word(hi + 16);
        const uint8_t *p = wq + weight * (k / 2) + i / 2 + 4 * sub;
        bv[0] = word(p);
        bv[1] = word(p + 16);
        uint32_t sa = 0, sb = 0;
        if (sub < 2) sa = word(sf + scale_row * (k / 16) + i / 16);
        if (sub == 0) sb = word(ws + weight * (k / 16) + i / 16);
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(av[0]), "r"(av[1]), "r"(av[2]), "r"(av[3]), "r"(bv[0]), "r"(bv[1]),
              "r"(sa), "h"(zero), "h"(zero), "r"(sb), "h"(zero), "h"(zero));
    }
    double inverse[2] = {};
    if constexpr (T == 1) {
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            if (act[h] >= 0) inverse[h] = 1.0 / double(a[act[h]]);
    } else {
        const int64_t row = sub == 0 ? act[0] : sub == 1 ? act[1] : -1;
        double value = row >= 0 ? 1.0 / double(a[row]) : 0.0;
        inverse[0] = __shfl_sync(FULL, value, 0, 4);
        inverse[1] = __shfl_sync(FULL, value, 1, 4);
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = col + 2 * sub + j;
        float w = c < n ? wg[e * expert_stride + c * row_stride] : 0.f;
        double v[2] = {};
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (act[h] >= 0) v[h] = double(d[2 * h + j]) * w * inverse[h];
            if (T == 1 && act[h] >= 0 && c < n)
                out[act[h] * n + c] = __double2bfloat16(v[h]);
        }
        if (T > 1) {
            double sum = v[0] + v[1];
            if (T >= 3) sum += __shfl_down_sync(FULL, sum, 16);
            if (g < routes && g < m && c < n)
                out[(int64_t(e) * m + g) * n + c] = __double2bfloat16(sum);
        }
    }
}

at::Tensor gemm(at::Tensor q, at::Tensor sf, at::Tensor a, at::Tensor wq, at::Tensor ws,
                at::Tensor wg, int terms) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.numel() && q.size(2) % 32 == 0, "invalid q geometry");
    TORCH_CHECK((wq.dim() == 2 || wq.dim() == 3) && wq.size(-1) == q.size(2) && wq.numel(),
                "invalid wq geometry");
    auto plane = [&](const at::Tensor &p, const char *name) {
        TORCH_CHECK(p.device() == q.device() && p.is_contiguous() && p.scalar_type() == at::kByte,
                    name, " must contain contiguous CUDA bytes on the q device");
    };
    plane(q, "q");
    plane(sf, "sf");
    plane(wq, "wq");
    plane(ws, "ws");
    int64_t experts = wq.dim() == 3 ? wq.size(0) : 1, n = wq.size(-2), k = 2 * q.size(2);
    int64_t m = q.size(1) / experts, t = q.size(0);
    TORCH_CHECK(t <= 4 && terms >= 1 && terms <= t, "invalid num_terms");
    TORCH_CHECK(q.size(1) % experts == 0 && (terms == 1 || m <= capacity(terms)), "invalid expert bucket");
    TORCH_CHECK(a.device() == q.device() && a.scalar_type() == at::kFloat && a.is_contiguous() &&
                a.sizes() == q.sizes().slice(0, 2), "invalid a scale");
    TORCH_CHECK(wg.device() == q.device() && wg.scalar_type() == at::kFloat &&
                wg.sizes() == wq.sizes().slice(0, wq.dim() - 1), "invalid wg scale");
    TORCH_CHECK(sf.sizes() == at::IntArrayRef({t, q.size(1), k / 16}), "invalid sf shape");
    TORCH_CHECK(ws.dim() == wq.dim() && ws.sizes().slice(0, ws.dim() - 1) == wg.sizes() &&
                ws.size(-1) == k / 16, "invalid ws shape");
    TORCH_CHECK(experts <= 65535 && m <= 16 * 65535 && n <= INT_MAX - 64 && k <= INT_MAX - 64, "GEMM exceeds grid");
    c10::cuda::CUDAGuard guard(q.device());
    auto out = at::empty({experts, m, n}, a.options().dtype(at::kBFloat16));
    const int warps = experts > 1 ? 1 : 4;
    dim3 grid((n + 8 * warps - 1) / (8 * warps), (m + 15) / 16, experts);
    for (auto *plane : {&q, &sf, &wq, &ws})
        if (uintptr_t(plane->data_ptr()) % alignof(uint32_t)) *plane = plane->clone();
    auto kernel = terms == 1 ? projection<1> : terms == 2 ? projection<2> :
                  terms == 3 ? projection<3> : projection<4>;
    if (experts > 1 && k == 4096 && terms <= 2 &&
        ((uintptr_t(wq.data_ptr()) | uintptr_t(ws.data_ptr())) % 16 == 0))
        kernel = terms == 1 ? projection<1, true> : projection<2, true>;
    kernel<<<grid, 32 * warps, 0, c10::cuda::getCurrentCUDAStream()>>>(
        q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), a.data_ptr<float>(), wq.data_ptr<uint8_t>(),
        ws.data_ptr<uint8_t>(), wg.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        m, n, k, experts, wq.dim() == 3 ? wg.stride(0) : 0, wg.stride(-1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return wq.dim() == 2 ? out[0] : out;
}

template<typename IdxT>
__global__ void build_expert_worklist(const IdxT *topk_ids, const bool *is_padding,
                                      int32_t *chunk_expert, int32_t *chunk_count,
                                      int32_t *chunk_routes, int32_t *num_chunks,
                                      int total_routes, int top_k, int experts, int chunk_cap) {
    extern __shared__ int32_t smem[];
    int32_t *counts = smem;
    int32_t *chunk_base = smem + experts;
    int32_t *write_pos = smem + 2 * experts;
    const int tid = threadIdx.x;
    for (int e = tid; e < experts; e += blockDim.x) counts[e] = 0;
    __syncthreads();
    for (int r = tid; r < total_routes; r += blockDim.x) {
        if (is_padding && is_padding[r / top_k]) continue;
        int64_t e = int64_t(topk_ids[r]);
        CUDA_KERNEL_ASSERT(e >= 0 && e < experts && "topk_ids out of range");
        atomicAdd(&counts[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int32_t total = 0;
        for (int e = 0; e < experts; ++e) {
            chunk_base[e] = total;
            int32_t cnt = counts[e];
            total += (cnt + chunk_cap - 1) / chunk_cap;
        }
        num_chunks[0] = total;
    }
    __syncthreads();
    for (int e = tid; e < experts; e += blockDim.x) {
        int32_t cnt = counts[e];
        int32_t base = chunk_base[e];
        int32_t nchunks = (cnt + chunk_cap - 1) / chunk_cap;
        for (int k = 0; k < nchunks; ++k) {
            int32_t c = base + k;
            chunk_expert[c] = e;
            chunk_count[c] = min(chunk_cap, cnt - k * chunk_cap);
        }
        write_pos[e] = 0;
    }
    __syncthreads();
    for (int r = tid; r < total_routes; r += blockDim.x) {
        if (is_padding && is_padding[r / top_k]) continue;
        int32_t e = int32_t(topk_ids[r]);
        int32_t pos = atomicAdd(&write_pos[e], 1);
        int32_t c = chunk_base[e] + pos / chunk_cap;
        int32_t slot = pos % chunk_cap;
        chunk_routes[int64_t(c) * chunk_cap + slot] = r;
    }
}

__device__ __nv_bfloat16 swiglu_bf16(double gate_val, double up_val) {
    float g = __bfloat162float(__double2bfloat16(gate_val));
    float u = __bfloat162float(__double2bfloat16(up_val));
    float s = __fdiv_rn(g, 1.f + expf(-g));
    return __float2bfloat16(__fmul_rn(s, u));
}

template<int T, bool M1, bool Bulk>
__global__ void routed_w13_swiglu(
    const uint8_t *q, const uint8_t *sf, const float *a,
    const uint8_t *wq, const uint8_t *ws, const float *wg,
    const int32_t *topk_ids,
    const int32_t *chunk_expert, const int32_t *chunk_count,
    const int32_t *chunk_routes, const int32_t *num_chunks,
    __nv_bfloat16 *inter,
    int m, int top_k, int n, int k, int experts,
    int64_t wg_expert_stride, int64_t wg_row_stride) {
    constexpr int routes = capacity(T);
    const int lane = threadIdx.x % 32, g = lane / 4, sub = lane % 4;
    const int col = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 8;
    if (col >= n) return;
    int e, cnt, base_route;
    if constexpr (M1) {
        if (num_chunks && num_chunks[0] == 0) return;
        int eid = topk_ids[blockIdx.z];
        CUDA_KERNEL_ASSERT(eid >= 0 && eid < experts && "topk_ids out of range");
        e = eid;
        cnt = 1;
        base_route = int(blockIdx.z);
    } else {
        if (int(blockIdx.z) >= num_chunks[0]) return;
        e = chunk_expert[blockIdx.z];
        cnt = chunk_count[blockIdx.z];
        base_route = chunk_routes[int64_t(blockIdx.z) * routes];
    }
    const int cols = min(8, n - col);
    const int64_t gate_row_base = int64_t(e) * (2 * n) + col;
    const int64_t up_row_base = gate_row_base + n;
    if constexpr (Bulk) {
        if (lane == 0) {
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(wq + gate_row_base * (k / 2)), "r"(cols * (k / 2)));
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(ws + gate_row_base * (k / 16)), "r"(cols * (k / 16)));
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(wq + up_row_base * (k / 2)), "r"(cols * (k / 2)));
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(ws + up_row_base * (k / 16)), "r"(cols * (k / 16)));
        }
    } else {
        constexpr int prefetch_bytes = 64;
        for (int64_t off = lane * prefetch_bytes; off < int64_t(cols) * (k / 2); off += 32 * prefetch_bytes) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(wq + gate_row_base * (k / 2) + off));
            asm volatile("prefetch.global.L2 [%0];" :: "l"(wq + up_row_base * (k / 2) + off));
        }
        for (int64_t off = lane * prefetch_bytes; off < int64_t(cols) * (k / 16); off += 32 * prefetch_bytes) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(ws + gate_row_base * (k / 16) + off));
            asm volatile("prefetch.global.L2 [%0];" :: "l"(ws + up_row_base * (k / 16) + off));
        }
    }
    int64_t act0 = -1, act1 = -1;
    int out_route0 = -1, out_route1 = -1;
    {
        int r0 = g, slot0 = r0 % routes, term0 = r0 / routes;
        if (slot0 < cnt && term0 < T) {
            int ridx = M1 ? int(blockIdx.z) : chunk_routes[int64_t(blockIdx.z) * routes + slot0];
            out_route0 = ridx;
            act0 = int64_t(term0) * m + (M1 ? 0 : (ridx / top_k));
        }
        int r1 = g + 8, slot1 = r1 % routes, term1 = r1 / routes;
        if (slot1 < cnt && term1 < T) {
            int ridx = M1 ? int(blockIdx.z) : chunk_routes[int64_t(blockIdx.z) * routes + slot1];
            out_route1 = ridx;
            act1 = int64_t(term1) * m + (M1 ? 0 : (ridx / top_k));
        }
    }
    const int64_t base = M1 ? 0 : int64_t(base_route / top_k);
    const int64_t low = act0 >= 0 ? act0 : base;
    const int64_t high = act1 >= 0 ? act1 : low;
    const int64_t scale_row = sub == 0 ? low : high;
    const int64_t gate_weight = int64_t(e) * (2 * n) + min(col + g, n - 1);
    const int64_t up_weight = gate_weight + n;
    float dg[4] = {}, du[4] = {};
    const uint16_t zero = 0;
    for (int i = 0; i < k; i += 64) {
        uint32_t av[4], bvg[2], bvu[2];
        const uint8_t *lo = q + low * (k / 2) + i / 2 + 4 * sub;
        const uint8_t *hi = q + high * (k / 2) + i / 2 + 4 * sub;
        av[0] = word(lo); av[2] = word(lo + 16);
        av[1] = word(hi); av[3] = word(hi + 16);
        const uint8_t *pg = wq + gate_weight * (k / 2) + i / 2 + 4 * sub;
        const uint8_t *pu = wq + up_weight * (k / 2) + i / 2 + 4 * sub;
        bvg[0] = word(pg); bvg[1] = word(pg + 16);
        bvu[0] = word(pu); bvu[1] = word(pu + 16);
        uint32_t sa = 0, sbg = 0, sbu = 0;
        if (sub < 2) sa = word(sf + scale_row * (k / 16) + i / 16);
        if (sub == 0) {
            sbg = word(ws + gate_weight * (k / 16) + i / 16);
            sbu = word(ws + up_weight * (k / 16) + i / 16);
        }
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
            : "+f"(dg[0]), "+f"(dg[1]), "+f"(dg[2]), "+f"(dg[3])
            : "r"(av[0]), "r"(av[1]), "r"(av[2]), "r"(av[3]), "r"(bvg[0]), "r"(bvg[1]),
              "r"(sa), "h"(zero), "h"(zero), "r"(sbg), "h"(zero), "h"(zero));
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
            : "+f"(du[0]), "+f"(du[1]), "+f"(du[2]), "+f"(du[3])
            : "r"(av[0]), "r"(av[1]), "r"(av[2]), "r"(av[3]), "r"(bvu[0]), "r"(bvu[1]),
              "r"(sa), "h"(zero), "h"(zero), "r"(sbu), "h"(zero), "h"(zero));
    }
    const int64_t inv_row = sub == 0 ? act0 : sub == 1 ? act1 : -1;
    double inv_val = inv_row >= 0 ? 1.0 / double(a[inv_row]) : 0.0;
    double inv0 = __shfl_sync(FULL, inv_val, 0, 4);
    double inv1 = __shfl_sync(FULL, inv_val, 1, 4);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = col + 2 * sub + j;
        float w_gate = c < n ? wg[e * wg_expert_stride + c * wg_row_stride] : 0.f;
        float w_up = c < n ? wg[e * wg_expert_stride + (n + c) * wg_row_stride] : 0.f;
        double vg0 = act0 >= 0 ? double(dg[j]) * w_gate * inv0 : 0.0;
        double vg1 = act1 >= 0 ? double(dg[2 + j]) * w_gate * inv1 : 0.0;
        double vu0 = act0 >= 0 ? double(du[j]) * w_up * inv0 : 0.0;
        double vu1 = act1 >= 0 ? double(du[2 + j]) * w_up * inv1 : 0.0;
        if constexpr (T == 1) {
            if (act0 >= 0 && c < n) inter[int64_t(out_route0) * n + c] = swiglu_bf16(vg0, vu0);
            if (act1 >= 0 && c < n) inter[int64_t(out_route1) * n + c] = swiglu_bf16(vg1, vu1);
        } else {
            double sg = vg0 + vg1;
            double su = vu0 + vu1;
            if constexpr (T >= 3) {
                sg += __shfl_down_sync(FULL, sg, 16);
                su += __shfl_down_sync(FULL, su, 16);
            }
            if (g < routes && g < cnt && c < n)
                inter[int64_t(out_route0) * n + c] = swiglu_bf16(sg, su);
        }
    }
}

template<int T, bool M1, bool Bulk>
__global__ void routed_w2(
    const uint8_t *q, const uint8_t *sf, const float *a,
    const uint8_t *wq, const uint8_t *ws, const float *wg,
    const int32_t *topk_ids,
    const int32_t *chunk_expert, const int32_t *chunk_count,
    const int32_t *chunk_routes, const int32_t *num_chunks,
    __nv_bfloat16 *route_out,
    int total_routes, int n, int k, int experts,
    int64_t wg_expert_stride, int64_t wg_row_stride) {
    constexpr int routes = capacity(T);
    const int lane = threadIdx.x % 32, g = lane / 4, sub = lane % 4;
    const int col = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 8;
    if (col >= n) return;
    int e, cnt, base_route;
    if constexpr (M1) {
        if (num_chunks && num_chunks[0] == 0) return;
        e = topk_ids[blockIdx.z];
        cnt = 1;
        base_route = int(blockIdx.z);
    } else {
        if (int(blockIdx.z) >= num_chunks[0]) return;
        e = chunk_expert[blockIdx.z];
        cnt = chunk_count[blockIdx.z];
        base_route = chunk_routes[int64_t(blockIdx.z) * routes];
    }
    const int cols = min(8, n - col);
    const int64_t row_base = int64_t(e) * n + col;
    if constexpr (Bulk) {
        if (lane == 0) {
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(wq + row_base * (k / 2)), "r"(cols * (k / 2)));
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(ws + row_base * (k / 16)), "r"(cols * (k / 16)));
        }
    } else {
        constexpr int prefetch_bytes = 64;
        for (int64_t off = lane * prefetch_bytes; off < int64_t(cols) * (k / 2); off += 32 * prefetch_bytes)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(wq + row_base * (k / 2) + off));
        for (int64_t off = lane * prefetch_bytes; off < int64_t(cols) * (k / 16); off += 32 * prefetch_bytes)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(ws + row_base * (k / 16) + off));
    }
    int64_t act0 = -1, act1 = -1;
    int out_route0 = -1, out_route1 = -1;
    {
        int r0 = g, slot0 = r0 % routes, term0 = r0 / routes;
        if (slot0 < cnt && term0 < T) {
            int ridx = M1 ? int(blockIdx.z) : chunk_routes[int64_t(blockIdx.z) * routes + slot0];
            out_route0 = ridx;
            act0 = int64_t(term0) * total_routes + ridx;
        }
        int r1 = g + 8, slot1 = r1 % routes, term1 = r1 / routes;
        if (slot1 < cnt && term1 < T) {
            int ridx = M1 ? int(blockIdx.z) : chunk_routes[int64_t(blockIdx.z) * routes + slot1];
            out_route1 = ridx;
            act1 = int64_t(term1) * total_routes + ridx;
        }
    }
    const int64_t base = int64_t(base_route);
    const int64_t low = act0 >= 0 ? act0 : base;
    const int64_t high = act1 >= 0 ? act1 : low;
    const int64_t scale_row = sub == 0 ? low : high;
    const int64_t weight = int64_t(e) * n + min(col + g, n - 1);
    float d[4] = {};
    const uint16_t zero = 0;
    for (int i = 0; i < k; i += 64) {
        uint32_t av[4], bv[2];
        const uint8_t *lo = q + low * (k / 2) + i / 2 + 4 * sub;
        const uint8_t *hi = q + high * (k / 2) + i / 2 + 4 * sub;
        av[0] = word(lo); av[2] = word(lo + 16);
        av[1] = word(hi); av[3] = word(hi + 16);
        const uint8_t *p = wq + weight * (k / 2) + i / 2 + 4 * sub;
        bv[0] = word(p); bv[1] = word(p + 16);
        uint32_t sa = 0, sb = 0;
        if (sub < 2) sa = word(sf + scale_row * (k / 16) + i / 16);
        if (sub == 0) sb = word(ws + weight * (k / 16) + i / 16);
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(av[0]), "r"(av[1]), "r"(av[2]), "r"(av[3]), "r"(bv[0]), "r"(bv[1]),
              "r"(sa), "h"(zero), "h"(zero), "r"(sb), "h"(zero), "h"(zero));
    }
    const int64_t inv_row = sub == 0 ? act0 : sub == 1 ? act1 : -1;
    double inv_val = inv_row >= 0 ? 1.0 / double(a[inv_row]) : 0.0;
    double inv0 = __shfl_sync(FULL, inv_val, 0, 4);
    double inv1 = __shfl_sync(FULL, inv_val, 1, 4);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = col + 2 * sub + j;
        float w = c < n ? wg[e * wg_expert_stride + c * wg_row_stride] : 0.f;
        double v0 = act0 >= 0 ? double(d[j]) * w * inv0 : 0.0;
        double v1 = act1 >= 0 ? double(d[2 + j]) * w * inv1 : 0.0;
        if constexpr (T == 1) {
            if (act0 >= 0 && c < n) route_out[int64_t(out_route0) * n + c] = __double2bfloat16(v0);
            if (act1 >= 0 && c < n) route_out[int64_t(out_route1) * n + c] = __double2bfloat16(v1);
        } else {
            double sum = v0 + v1;
            if constexpr (T >= 3) sum += __shfl_down_sync(FULL, sum, 16);
            if (g < routes && g < cnt && c < n)
                route_out[int64_t(out_route0) * n + c] = __double2bfloat16(sum);
        }
    }
}

template<typename WeightT>
__global__ void reduce_topk(const __nv_bfloat16 *route_out, const WeightT *topk_weights,
                            const bool *is_padding, __nv_bfloat16 *out,
                            int m, int top_k, int k) {
    const int token = blockIdx.y;
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (token >= m || idx >= k) return;
    if (is_padding && is_padding[token]) {
        reinterpret_cast<__nv_bfloat162*>(out + int64_t(token) * k + idx)[0] = __float2bfloat162_rn(0.f);
        return;
    }
    float acc0 = 0.f, acc1 = 0.f;
    const int64_t base_r = int64_t(token) * top_k;
    for (int s = 0; s < top_k; ++s) {
        float w;
        if constexpr (std::is_same_v<WeightT, __nv_bfloat16>) {
            w = __bfloat162float(topk_weights[base_r + s]);
        } else {
            w = topk_weights[base_r + s];
        }
        __nv_bfloat162 v = reinterpret_cast<const __nv_bfloat162*>(
            route_out + (base_r + s) * k + idx)[0];
        float2 vf = __bfloat1622float2(v);
        acc0 += w * vf.x;
        acc1 += w * vf.y;
    }
    reinterpret_cast<__nv_bfloat162*>(out + int64_t(token) * k + idx)[0] = __floats2bfloat162_rn(acc0, acc1);
}

at::Tensor routed_moe(at::Tensor x, at::Tensor topk_ids, at::Tensor topk_weights,
                      at::Tensor w13_q, at::Tensor w13_sf, at::Tensor w13_wg,
                      at::Tensor w2_q, at::Tensor w2_sf, at::Tensor w2_wg,
                      int64_t terms, at::Tensor is_padding) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() &&
                x.dim() == 2 && x.numel() && x.size(1) % 64 == 0 && x.size(0) <= INT_MAX,
                "x must be contiguous 2-D CUDA BF16 with K % 64 == 0");
    TORCH_CHECK(terms >= 1 && terms <= 4, "invalid num_terms");
    const int64_t m = x.size(0), k = x.size(1);
    TORCH_CHECK(topk_ids.device() == x.device() && topk_ids.is_contiguous() &&
                topk_ids.dim() == 2 && topk_ids.size(0) == m && topk_ids.size(1) >= 1 &&
                (topk_ids.scalar_type() == at::kInt || topk_ids.scalar_type() == at::kLong),
                "topk_ids must be contiguous CUDA int32/int64 of shape [M, top_k]");
    const int64_t top_k = topk_ids.size(1);
    TORCH_CHECK(m * top_k <= INT_MAX, "M * top_k exceeds INT_MAX");
    TORCH_CHECK(topk_weights.device() == x.device() && topk_weights.is_contiguous() &&
                topk_weights.sizes() == topk_ids.sizes() &&
                (topk_weights.scalar_type() == at::kFloat || topk_weights.scalar_type() == at::kBFloat16),
                "topk_weights must be contiguous CUDA float32/bf16 matching topk_ids shape");
    const bool *pad_ptr = nullptr;
    if (is_padding.defined() && is_padding.numel() > 0) {
        TORCH_CHECK(is_padding.device() == x.device() && is_padding.is_contiguous() &&
                    is_padding.scalar_type() == at::kBool && is_padding.dim() == 1 &&
                    is_padding.size(0) == m,
                    "is_padding must be contiguous CUDA bool of shape [M]");
        pad_ptr = is_padding.data_ptr<bool>();
    }
    auto byte_plane = [&](const at::Tensor &p, const char *name) {
        TORCH_CHECK(p.device() == x.device() && p.is_contiguous() && p.scalar_type() == at::kByte &&
                    p.dim() == 3 && p.numel(),
                    name, " must be contiguous 3-D CUDA uint8 on the x device");
    };
    byte_plane(w13_q, "w13");
    byte_plane(w13_sf, "w13");
    byte_plane(w2_q, "w2");
    byte_plane(w2_sf, "w2");
    const int64_t experts = w13_q.size(0);
    TORCH_CHECK(experts >= 1 && experts <= 4096, "w13 num_experts must be in [1, 4096]");
    TORCH_CHECK(w13_q.size(2) == k / 2 && w13_q.size(1) % 2 == 0, "w13 code shape mismatch");
    const int64_t n = w13_q.size(1) / 2;
    TORCH_CHECK(n > 0 && n % 64 == 0, "w13 intermediate N must be a positive multiple of 64");
    TORCH_CHECK(w13_sf.sizes() == at::IntArrayRef({experts, 2 * n, k / 16}), "w13 scale shape mismatch");
    TORCH_CHECK(w13_wg.device() == x.device() && w13_wg.scalar_type() == at::kFloat &&
                w13_wg.sizes() == at::IntArrayRef({experts, 2 * n}), "w13 global scale mismatch");
    TORCH_CHECK(w2_q.sizes() == at::IntArrayRef({experts, k, n / 2}) &&
                w2_sf.sizes() == at::IntArrayRef({experts, k, n / 16}), "w2 shape mismatch");
    TORCH_CHECK(w2_wg.device() == x.device() && w2_wg.scalar_type() == at::kFloat &&
                w2_wg.sizes() == at::IntArrayRef({experts, k}), "w2 global scale mismatch");

    c10::cuda::CUDAGuard guard(x.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    for (auto *plane : {&w13_q, &w13_sf, &w2_q, &w2_sf})
        if (uintptr_t(plane->data_ptr()) % alignof(uint32_t)) *plane = plane->clone();

    const int total_routes = int(m * top_k);
    const int chunk_cap = capacity(int(terms));
    const int64_t active_cap = std::min<int64_t>(experts, total_routes);
    const int64_t max_chunks = active_cap + (total_routes - active_cap) / chunk_cap;
    TORCH_CHECK(max_chunks <= 65535 && top_k <= 65535, "routed MoE exceeds CUDA grid.z limit");

    auto bulk_ok = [](const at::Tensor &wq, const at::Tensor &ws, int64_t rows_per_proj, int64_t width) {
        return rows_per_proj % 8 == 0 && (rows_per_proj * (width / 16)) % 16 == 0 &&
               ((uintptr_t(wq.data_ptr()) | uintptr_t(ws.data_ptr())) % 16 == 0);
    };
    const bool b13 = terms <= 2 && bulk_ok(w13_q, w13_sf, n, k);
    const bool b2 = terms <= 2 && bulk_ok(w2_q, w2_sf, k, n);
    const bool fast_m1 = (m == 1) && (topk_ids.scalar_type() == at::kInt) && (terms <= 2) && b13 && b2;

    // 1. Single-pass activation quantization of x [M, K] (and 32-bit active flag for masked M=1)
    auto qx = at::empty({terms, m, k / 2}, x.options().dtype(at::kByte));
    auto sfx = at::empty({terms, m, k / 16}, qx.options());
    auto ax = at::empty({terms, m}, x.options().dtype(at::kFloat));
    at::Tensor active_m1_tensor;
    int32_t *active_m1_ptr = nullptr;
    if (fast_m1 && pad_ptr != nullptr) {
        active_m1_tensor = at::empty({1}, x.options().dtype(at::kInt));
        active_m1_ptr = active_m1_tensor.data_ptr<int32_t>();
    }
    launch_quantize(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                    qx.data_ptr<uint8_t>(), sfx.data_ptr<uint8_t>(), ax.data_ptr<float>(),
                    pad_ptr, active_m1_ptr, int(m), 1, int(k), int(terms), x.get_device(), stream);

    // 2. Build GPU expert chunk worklist when M > 1 (or non-fast-M1 path)
    at::Tensor chunk_expert, chunk_count, chunk_routes, num_chunks;
    const int32_t *ce_ptr = nullptr, *cc_ptr = nullptr, *cr_ptr = nullptr, *nc_ptr = active_m1_ptr;
    if (!fast_m1) {
        auto i32 = x.options().dtype(at::kInt);
        chunk_expert = at::empty({max_chunks}, i32);
        chunk_count = at::empty({max_chunks}, i32);
        chunk_routes = at::empty({max_chunks * chunk_cap}, i32);
        num_chunks = at::empty({1}, i32);
        ce_ptr = chunk_expert.data_ptr<int32_t>();
        cc_ptr = chunk_count.data_ptr<int32_t>();
        cr_ptr = chunk_routes.data_ptr<int32_t>();
        nc_ptr = num_chunks.data_ptr<int32_t>();
        const size_t smem_bytes = size_t(3 * experts) * sizeof(int32_t);
        if (topk_ids.scalar_type() == at::kInt) {
            build_expert_worklist<int32_t><<<1, THREADS, smem_bytes, stream>>>(
                topk_ids.data_ptr<int32_t>(), pad_ptr,
                chunk_expert.data_ptr<int32_t>(), chunk_count.data_ptr<int32_t>(),
                chunk_routes.data_ptr<int32_t>(), num_chunks.data_ptr<int32_t>(),
                total_routes, int(top_k), int(experts), chunk_cap);
        } else {
            build_expert_worklist<int64_t><<<1, THREADS, smem_bytes, stream>>>(
                topk_ids.data_ptr<int64_t>(), pad_ptr,
                chunk_expert.data_ptr<int32_t>(), chunk_count.data_ptr<int32_t>(),
                chunk_routes.data_ptr<int32_t>(), num_chunks.data_ptr<int32_t>(),
                total_routes, int(top_k), int(experts), chunk_cap);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 3. GPU-routed w13 projection + fused SwiGLU -> inter [R, N] BF16
    auto inter = at::empty({total_routes, n}, x.options().dtype(at::kBFloat16));
    const int grid_z = fast_m1 ? int(top_k) : int(max_chunks);
    const int32_t *m1_ids = fast_m1 ? topk_ids.data_ptr<int32_t>() : nullptr;
    {
        dim3 grid(int((n + 7) / 8), 1, grid_z);
        auto launch_w13 = [&](auto kernel) {
            kernel<<<grid, 32, 0, stream>>>(
                qx.data_ptr<uint8_t>(), sfx.data_ptr<uint8_t>(), ax.data_ptr<float>(),
                w13_q.data_ptr<uint8_t>(), w13_sf.data_ptr<uint8_t>(), w13_wg.data_ptr<float>(),
                m1_ids, ce_ptr, cc_ptr, cr_ptr, nc_ptr,
                reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()),
                int(m), int(top_k), int(n), int(k), int(experts),
                w13_wg.stride(0), w13_wg.stride(1));
        };
        if (fast_m1) {
            if (terms == 1) launch_w13(routed_w13_swiglu<1, true, true>);
            else launch_w13(routed_w13_swiglu<2, true, true>);
        } else if (terms == 1) {
            if (b13) launch_w13(routed_w13_swiglu<1, false, true>);
            else launch_w13(routed_w13_swiglu<1, false, false>);
        } else if (terms == 2) {
            if (b13) launch_w13(routed_w13_swiglu<2, false, true>);
            else launch_w13(routed_w13_swiglu<2, false, false>);
        } else if (terms == 3) {
            launch_w13(routed_w13_swiglu<3, false, false>);
        } else {
            launch_w13(routed_w13_swiglu<4, false, false>);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 4. Batched quantization of inter [R, N]
    auto qi = at::empty({terms, total_routes, n / 2}, qx.options());
    auto sfi = at::empty({terms, total_routes, n / 16}, qx.options());
    auto ai = at::empty({terms, total_routes}, ax.options());
    launch_quantize(reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr()),
                    qi.data_ptr<uint8_t>(), sfi.data_ptr<uint8_t>(), ai.data_ptr<float>(),
                    pad_ptr, nullptr, total_routes, int(top_k), int(n), int(terms), x.get_device(), stream);

    // 5. GPU-routed w2 projection -> route_out [R, K] BF16
    auto route_out = at::empty({total_routes, k}, x.options().dtype(at::kBFloat16));
    {
        dim3 grid(int((k + 7) / 8), 1, grid_z);
        auto launch_w2 = [&](auto kernel) {
            kernel<<<grid, 32, 0, stream>>>(
                qi.data_ptr<uint8_t>(), sfi.data_ptr<uint8_t>(), ai.data_ptr<float>(),
                w2_q.data_ptr<uint8_t>(), w2_sf.data_ptr<uint8_t>(), w2_wg.data_ptr<float>(),
                m1_ids, ce_ptr, cc_ptr, cr_ptr, nc_ptr,
                reinterpret_cast<__nv_bfloat16*>(route_out.data_ptr()),
                total_routes, int(k), int(n), int(experts),
                w2_wg.stride(0), w2_wg.stride(1));
        };
        if (fast_m1) {
            if (terms == 1) launch_w2(routed_w2<1, true, true>);
            else launch_w2(routed_w2<2, true, true>);
        } else if (terms == 1) {
            if (b2) launch_w2(routed_w2<1, false, true>);
            else launch_w2(routed_w2<1, false, false>);
        } else if (terms == 2) {
            if (b2) launch_w2(routed_w2<2, false, true>);
            else launch_w2(routed_w2<2, false, false>);
        } else if (terms == 3) {
            launch_w2(routed_w2<3, false, false>);
        } else {
            launch_w2(routed_w2<4, false, false>);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 6. Deterministic FP32 top-k weighted reduction -> out [M, K] BF16
    auto out = at::empty({m, k}, x.options().dtype(at::kBFloat16));
    {
        const int pairs = int(k / 2);
        const int threads = std::min(256, pairs);
        dim3 grid((pairs + threads - 1) / threads, int(m));
        if (topk_weights.scalar_type() == at::kFloat) {
            reduce_topk<float><<<grid, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(route_out.data_ptr()),
                topk_weights.data_ptr<float>(), pad_ptr,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                int(m), int(top_k), int(k));
        } else {
            reduce_topk<__nv_bfloat16><<<grid, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(route_out.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(topk_weights.data_ptr()), pad_ptr,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                int(m), int(top_k), int(k));
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize", &quantize);
    m.def("quantize_masked", &quantize_impl);
    m.def("gemm", &gemm);
    m.def("routed_moe", &routed_moe);
}
