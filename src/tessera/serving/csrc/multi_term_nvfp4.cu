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
constexpr int GROUP_CHUNKS = 12;

template<int Width>
__device__ __forceinline__ float max_lanes(float v) {
    #pragma unroll
    for (int shift = Width / 2; shift; shift /= 2)
        v = fmaxf(v, __shfl_xor_sync(FULL, v, shift, Width));
    return v;
}

__device__ __forceinline__ uint8_t encode(float v, float s, float a) {
    return __nv_cvt_float_to_fp4(s ? __fdiv_rn(v * a, s) : 0.f, __NV_E2M1, cudaRoundNearest);
}

__device__ __forceinline__ float decode(uint8_t code, float s, float a) {
    __nv_fp4_e2m1 val;
    val.__x = code;
    return fmaxf(-FLT_MAX, fminf(FLT_MAX, __fdiv_rn(float(val) * s, a)));
}

__device__ __forceinline__ uint32_t word(const uint8_t *p) {
    p = static_cast<const uint8_t*>(__builtin_assume_aligned(p, 4));
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint4 load_u128_cs(const uint8_t *p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t load_u32_cs(const uint8_t *p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void cp_async_16(void *smem_ptr, const void *gmem_ptr) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_4(void *smem_ptr, const void *gmem_ptr) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(saddr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;");
}

template<int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N));
}

// Exact FP32-fast / FP64-boundary-fallback epilogue (built with --fmad=false):
// When scale_safe holds (|w| == 0 or in [1e-10, 1e10]; a0, a1 in [1e-10, 1e10]) and |d| <= 1e12,
// every nonzero NVFP4 MMA dot satisfies |d| >= 2^-20, so every nonzero intermediate is normal FP32
// with total rounding error <= 3 ULPs (T=1) or <= 49 ULPs (T=2 when |sum| >= 0.125*(|v0|+|v1|)).
// Staying > 32 (T=1) or > 128 (T=2) FP32 ULPs away from the BF16 tie midpoint 0x8000 guarantees
// bit-for-bit equality with __double2bfloat16(FP64), falling back to exact FP64 otherwise.
__device__ __forceinline__ __nv_bfloat16 epilogue_t1_exact(
    float d0, float w, float a0, float inv0_f, bool scale_safe) {
    float v0 = __fmul_rn(__fmul_rn(d0, w), inv0_f);
    if (scale_safe && fabsf(d0) <= 1e12f) {
        int low16 = int(__float_as_uint(v0) & 0xffffu);
        if (abs(low16 - 0x8000) > 32) return __float2bfloat16_rn(v0);
    }
    return __double2bfloat16(double(d0) * double(w) * (1.0 / double(a0)));
}

__device__ __forceinline__ __nv_bfloat16 epilogue_t2_exact(
    float d0, float d1, float w, float a0, float a1, float inv0_f, float inv1_f,
    bool has0, bool has1, bool scale_safe) {
    float v0 = has0 ? __fmul_rn(__fmul_rn(d0, w), inv0_f) : 0.f;
    float v1 = has1 ? __fmul_rn(__fmul_rn(d1, w), inv1_f) : 0.f;
    float sum = v0 + v1;
    if (scale_safe && (!has0 || fabsf(d0) <= 1e12f) && (!has1 || fabsf(d1) <= 1e12f) &&
        fabsf(sum) >= 0.125f * (fabsf(v0) + fabsf(v1))) {
        int low16 = int(__float_as_uint(sum) & 0xffffu);
        if (abs(low16 - 0x8000) > 128) return __float2bfloat16_rn(sum);
    }
    double r0 = has0 ? double(d0) * double(w) * (1.0 / double(a0)) : 0.0;
    double r1 = has1 ? double(d1) * double(w) * (1.0 / double(a1)) : 0.0;
    return __double2bfloat16(r0 + r1);
}

template<int K, int Lanes, bool SwiGLU = false, bool Vec2 = true>
__global__ void quantize_pairs(const __nv_bfloat16 *x, uint8_t *q, uint8_t *sf,
                               float *globals, const bool *is_padding, int32_t *active_m1,
                               const int32_t *num_active, int rows, int row_div, int terms) {
    static_assert(K % (2 * Lanes) == 0, "K must divide evenly into 2*Lanes");
    static_assert(Lanes % 32 == 0 && Lanes <= 1024, "Lanes must be a warp multiple <= 1024");
    constexpr int pairs = K / (2 * Lanes);
    const int lane = threadIdx.x;
    const int r = blockIdx.x;
    if (num_active && r >= num_active[0]) return;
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
        if constexpr (SwiGLU) {
            int64_t g_idx = int64_t(r) * (2 * K) + 2 * (j * Lanes + lane);
            int64_t u_idx = g_idx + K;
            float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x + g_idx));
            float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x + u_idx));
            lo[j] = __bfloat162float(__float2bfloat16(__fmul_rn(__fdiv_rn(gf.x, 1.f + expf(-gf.x)), uf.x)));
            hi[j] = __bfloat162float(__float2bfloat16(__fmul_rn(__fdiv_rn(gf.y, 1.f + expf(-gf.y)), uf.y)));
        } else if constexpr (Vec2) {
            int64_t i = int64_t(r) * K + 2 * (j * Lanes + lane);
            float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x + i));
            lo[j] = xf.x;
            hi[j] = xf.y;
        } else {
            int64_t i = int64_t(r) * K + 2 * (j * Lanes + lane);
            lo[j] = __bfloat162float(x[i]);
            hi[j] = __bfloat162float(x[i + 1]);
        }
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

template<bool SwiGLU = false>
__global__ void quantize_row(const __nv_bfloat16 *x, uint8_t *q, uint8_t *sf,
                             float *globals, const bool *is_padding, int32_t *active_m1,
                             const int32_t *num_active, int rows, int row_div, int k, int terms) {
    extern __shared__ float residual[];
    __shared__ float maxima[THREADS / 32];
    const int lane = threadIdx.x, row = blockIdx.x;
    if (num_active && row >= num_active[0]) return;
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
        float v;
        if constexpr (SwiGLU) {
            int64_t g_idx = int64_t(row) * (2 * k) + i;
            float g = __bfloat162float(x[g_idx]);
            float u = __bfloat162float(x[g_idx + k]);
            v = __bfloat162float(__float2bfloat16(__fmul_rn(__fdiv_rn(g, 1.f + expf(-g)), u)));
        } else {
            v = __bfloat162float(x[int64_t(row) * k + i]);
        }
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

template<bool SwiGLU = false>
void launch_quantize(const __nv_bfloat16 *input, uint8_t *q, uint8_t *sf, float *a,
                     const bool *is_padding, int32_t *active_m1, const int32_t *num_active,
                     int rows, int row_div, int k, int terms, int device, cudaStream_t stream) {
    const bool vec2 = SwiGLU || (uintptr_t(input) % alignof(__nv_bfloat162) == 0);
    auto run_pairs = [&]<int K, int Lanes>() {
        if constexpr (SwiGLU) {
            quantize_pairs<K, Lanes, true, true><<<rows, Lanes, 0, stream>>>(
                input, q, sf, a, is_padding, active_m1, num_active, rows, row_div, terms);
        } else if (vec2) {
            quantize_pairs<K, Lanes, false, true><<<rows, Lanes, 0, stream>>>(
                input, q, sf, a, is_padding, active_m1, num_active, rows, row_div, terms);
        } else {
            quantize_pairs<K, Lanes, false, false><<<rows, Lanes, 0, stream>>>(
                input, q, sf, a, is_padding, active_m1, num_active, rows, row_div, terms);
        }
    };
    if (k == 1024) {
        if (rows <= 32) run_pairs.template operator()<1024, 512>();
        else run_pairs.template operator()<1024, 256>();
    } else if (k == 1792) {
        if (rows <= 32) run_pairs.template operator()<1792, 896>();
        else run_pairs.template operator()<1792, 224>();
    } else if (k == 2048) {
        if (rows <= 32) run_pairs.template operator()<2048, 1024>();
        else run_pairs.template operator()<2048, 256>();
    } else if (k == 4096) {
        if (rows <= 32) run_pairs.template operator()<4096, 1024>();
        else run_pairs.template operator()<4096, 256>();
    } else {
        int max_shared = 0;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
        cudaFuncAttributes attr;
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, quantize_row<SwiGLU>));
        TORCH_CHECK(int64_t(k) <= int64_t(max_shared - attr.sharedSizeBytes) / int64_t(sizeof(float)),
                    "K exceeds the on-chip residual capacity on this device");
        if (k * sizeof(float) > attr.maxDynamicSharedSizeBytes)
            C10_CUDA_CHECK(cudaFuncSetAttribute(quantize_row<SwiGLU>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                max_shared - attr.sharedSizeBytes));
        quantize_row<SwiGLU><<<rows, THREADS, k * sizeof(float), stream>>>(
            input, q, sf, a, is_padding, active_m1, num_active, rows, row_div, k, terms);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> quantize(at::Tensor x, int64_t terms) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
                "x must be contiguous CUDA BF16");
    TORCH_CHECK(x.dim() == 2 && x.numel() && x.size(1) % 64 == 0 && x.size(0) <= INT_MAX &&
                terms >= 1 && terms <= 4, "invalid x shape or num_terms");
    c10::cuda::CUDAGuard guard(x.device());
    const int rows = x.size(0), k = x.size(1);
    auto q = at::empty({terms, rows, k / 2}, x.options().dtype(at::kByte));
    auto sf = at::empty({terms, rows, k / 16}, q.options());
    auto a = at::empty({terms, rows}, x.options().dtype(at::kFloat));
    auto stream = c10::cuda::getCurrentCUDAStream();
    launch_quantize(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                    q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), a.data_ptr<float>(),
                    nullptr, nullptr, nullptr, rows, 1, k, terms, x.get_device(), stream);
    return {q, sf, a};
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
        float w = c < n ? wg[int64_t(e) * expert_stride + int64_t(c) * row_stride] : 0.f;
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
__global__ void build_group_worklist(const IdxT *topk_ids, const bool *is_padding,
                                     int32_t *group_expert, int32_t *group_start,
                                     int32_t *group_count, int32_t *sorted_routes,
                                     int32_t *num_groups_and_active,
                                     int total_routes, int top_k, int experts, int group_cap) {
    extern __shared__ int32_t smem[];
    int32_t *counts = smem;
    int32_t *route_base = smem + experts;
    int32_t *group_base = smem + 2 * experts;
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
        int32_t r_tot = 0, g_tot = 0;
        for (int e = 0; e < experts; ++e) {
            route_base[e] = r_tot;
            group_base[e] = g_tot;
            int32_t cnt = counts[e];
            r_tot += cnt;
            g_tot += (cnt + group_cap - 1) / group_cap;
        }
        num_groups_and_active[0] = g_tot;
        num_groups_and_active[1] = r_tot;
    }
    __syncthreads();
    for (int e = tid; e < experts; e += blockDim.x) {
        int32_t cnt = counts[e];
        int32_t rb = route_base[e];
        int32_t gb = group_base[e];
        int32_t ng = (cnt + group_cap - 1) / group_cap;
        for (int g = 0; g < ng; ++g) {
            int32_t idx = gb + g;
            group_expert[idx] = e;
            group_start[idx] = rb + g * group_cap;
            group_count[idx] = min(group_cap, cnt - g * group_cap);
        }
        counts[e] = 0;
    }
    __syncthreads();
    for (int r = tid; r < total_routes; r += blockDim.x) {
        if (is_padding && is_padding[r / top_k]) continue;
        int32_t e = int32_t(topk_ids[r]);
        int32_t pos = atomicAdd(&counts[e], 1);
        sorted_routes[route_base[e] + pos] = r;
    }
}

template<int T, bool M1, bool Bulk, bool IsW13>
__global__ void routed_proj(
    const uint8_t *q, const uint8_t *sf, const float *a,
    const uint8_t *wq, const uint8_t *ws, const float *wg,
    const int32_t *topk_ids,
    const int32_t *group_expert, const int32_t *group_start,
    const int32_t *group_count, const int32_t *sorted_routes,
    const int32_t *num_groups_ptr,
    __nv_bfloat16 *out,
    int act_rows, int top_k, int n, int k, int experts,
    int64_t wg_expert_stride, int64_t wg_row_stride) {
    constexpr int routes = capacity(T);
    const int lane = threadIdx.x % 32, g = lane / 4, sub = lane % 4;
    const int col = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 8;
    if (col >= n) return;
    int e, cnt, gstart;
    if constexpr (M1) {
        if (num_groups_ptr && num_groups_ptr[0] == 0) return;
        int eid = topk_ids[blockIdx.z];
        if constexpr (IsW13) CUDA_KERNEL_ASSERT(eid >= 0 && eid < experts && "topk_ids out of range");
        e = eid;
        cnt = 1;
        gstart = int(blockIdx.z);
    } else {
        if (int(blockIdx.z) >= num_groups_ptr[0]) return;
        e = group_expert[blockIdx.z];
        cnt = group_count[blockIdx.z];
        gstart = group_start[blockIdx.z];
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
            if constexpr (M1) {
                out_route0 = gstart;
                act0 = int64_t(term0) * act_rows + (IsW13 ? 0 : gstart);
            } else {
                int pos0 = gstart + slot0;
                int ridx = sorted_routes[pos0];
                out_route0 = IsW13 ? pos0 : ridx;
                act0 = int64_t(term0) * act_rows + (IsW13 ? (ridx / top_k) : pos0);
            }
        }
        int r1 = g + 8, slot1 = r1 % routes, term1 = r1 / routes;
        if (slot1 < cnt && term1 < T) {
            if constexpr (M1) {
                out_route1 = gstart;
                act1 = int64_t(term1) * act_rows + (IsW13 ? 0 : gstart);
            } else {
                int pos1 = gstart + slot1;
                int ridx = sorted_routes[pos1];
                out_route1 = IsW13 ? pos1 : ridx;
                act1 = int64_t(term1) * act_rows + (IsW13 ? (ridx / top_k) : pos1);
            }
        }
    }
    const int64_t base = M1 ? (IsW13 ? 0 : int64_t(gstart))
                            : (IsW13 ? int64_t(sorted_routes[gstart] / top_k) : int64_t(gstart));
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
    if constexpr (T <= 2) {
        float a_val = inv_row >= 0 ? a[inv_row] : 1.f;
        float inv_f = inv_row >= 0 ? __fdiv_rn(1.f, a_val) : 0.f;
        float a0 = __shfl_sync(FULL, a_val, 0, 4);
        float a1 = __shfl_sync(FULL, a_val, 1, 4);
        float inv0_f = __shfl_sync(FULL, inv_f, 0, 4);
        float inv1_f = __shfl_sync(FULL, inv_f, 1, 4);
        bool a_safe = (a0 >= 1e-10f && a0 <= 1e10f) && (a1 >= 1e-10f && a1 <= 1e10f);
        const int ccol = col + 2 * sub;
        float w0 = ccol < n ? wg[int64_t(e) * wg_expert_stride + int64_t(ccol) * wg_row_stride] : 0.f;
        float w1 = (ccol + 1) < n ? wg[int64_t(e) * wg_expert_stride + int64_t(ccol + 1) * wg_row_stride] : 0.f;
        bool s0 = a_safe && (w0 == 0.f || (fabsf(w0) >= 1e-10f && fabsf(w0) <= 1e10f));
        bool s1 = a_safe && (w1 == 0.f || (fabsf(w1) >= 1e-10f && fabsf(w1) <= 1e10f));
        if constexpr (T == 1) {
            if (ccol + 1 < n) {
                if (act0 >= 0) {
                    __nv_bfloat16 b0 = epilogue_t1_exact(d[0], w0, a0, inv0_f, s0);
                    __nv_bfloat16 b1 = epilogue_t1_exact(d[1], w1, a0, inv0_f, s1);
                    *reinterpret_cast<__nv_bfloat162*>(out + int64_t(out_route0) * n + ccol) = __halves2bfloat162(b0, b1);
                }
                if (act1 >= 0) {
                    __nv_bfloat16 b0 = epilogue_t1_exact(d[2], w0, a1, inv1_f, s0);
                    __nv_bfloat16 b1 = epilogue_t1_exact(d[3], w1, a1, inv1_f, s1);
                    *reinterpret_cast<__nv_bfloat162*>(out + int64_t(out_route1) * n + ccol) = __halves2bfloat162(b0, b1);
                }
            } else if (ccol < n) {
                if (act0 >= 0) out[int64_t(out_route0) * n + ccol] = epilogue_t1_exact(d[0], w0, a0, inv0_f, s0);
                if (act1 >= 0) out[int64_t(out_route1) * n + ccol] = epilogue_t1_exact(d[2], w0, a1, inv1_f, s0);
            }
        } else {
            if (g < routes && g < cnt) {
                if (ccol + 1 < n) {
                    __nv_bfloat16 b0 = epilogue_t2_exact(d[0], d[2], w0, a0, a1, inv0_f, inv1_f, act0 >= 0, act1 >= 0, s0);
                    __nv_bfloat16 b1 = epilogue_t2_exact(d[1], d[3], w1, a0, a1, inv0_f, inv1_f, act0 >= 0, act1 >= 0, s1);
                    *reinterpret_cast<__nv_bfloat162*>(out + int64_t(out_route0) * n + ccol) = __halves2bfloat162(b0, b1);
                } else if (ccol < n) {
                    out[int64_t(out_route0) * n + ccol] = epilogue_t2_exact(
                        d[0], d[2], w0, a0, a1, inv0_f, inv1_f, act0 >= 0, act1 >= 0, s0);
                }
            }
        }
    } else {
        double inv_val = inv_row >= 0 ? 1.0 / double(a[inv_row]) : 0.0;
        double inv0 = __shfl_sync(FULL, inv_val, 0, 4);
        double inv1 = __shfl_sync(FULL, inv_val, 1, 4);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = col + 2 * sub + j;
            float w = c < n ? wg[int64_t(e) * wg_expert_stride + int64_t(c) * wg_row_stride] : 0.f;
            double v0 = act0 >= 0 ? double(d[j]) * w * inv0 : 0.0;
            double v1 = act1 >= 0 ? double(d[2 + j]) * w * inv1 : 0.0;
            double sum = v0 + v1;
            sum += __shfl_down_sync(FULL, sum, 16);
            if (g < routes && g < cnt && c < n)
                out[int64_t(out_route0) * n + c] = __double2bfloat16(sum);
        }
    }
}

// Expert-major multi-chunk grouped prefill projection (Wave 5):
// MW=4, NW=2, NPW=4 (BN=64), GW=3 (G=12 chunks = 96 T=2 routes or 192 T=1 routes), BK=128.
// Cache-asymmetric 2-stage SMEM staging (39,936 B -> 2 CTAs/SM): A via cp.async.ca (L2-cached
// across N-tiles), B via ld.global.cs (L2 evict-first so weights never evict A or intermediates).
template<int T, bool IsW13>
__global__ void __launch_bounds__(256, 2) routed_proj_grouped(
    const uint8_t *q, const uint8_t *sf, const float *a,
    const uint8_t *wq, const uint8_t *ws, const float *wg,
    const int32_t *group_expert, const int32_t *group_start,
    const int32_t *group_count, const int32_t *sorted_routes,
    const int32_t *num_groups_ptr,
    __nv_bfloat16 *out,
    int act_rows, int top_k, int n, int k,
    int64_t wg_expert_stride, int64_t wg_row_stride) {
    static_assert(T == 1 || T == 2, "routed_proj_grouped supports T=1 and T=2");
    constexpr int routes = capacity(T);
    constexpr int MW = 4, NW = 2, NPW = 4;
    static_assert(GROUP_CHUNKS % MW == 0, "GROUP_CHUNKS must divide evenly by MW");
    constexpr int GW = GROUP_CHUNKS / MW;
    constexpr int G_CTA = GROUP_CHUNKS;
    constexpr int BM = G_CTA * 16;
    constexpr int BN = NW * NPW * 8;
    constexpr int BK = 128;
    constexpr int K_STEPS = 2;

    const int grp = blockIdx.z;
    if (grp >= num_groups_ptr[0]) return;
    const int cta_col = blockIdx.x * BN;
    if (cta_col >= n) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int sub = lane & 3;
    const int wm = warp_id / NW;
    const int wn = warp_id % NW;

    const int e = group_expert[grp];
    const int grp_start = group_start[grp];
    const int grp_cnt = group_count[grp];
    const int nchunks = (grp_cnt + routes - 1) / routes;
    const int active_m_rows = nchunks * 16;

    __shared__ __align__(16) uint32_t s_bq[2][K_STEPS][BN][8];
    __shared__ uint32_t s_bs[2][K_STEPS][BN];
    __shared__ __align__(16) uint32_t s_aq[2][K_STEPS][BM][8];
    __shared__ uint32_t s_as[2][K_STEPS][BM];
    __shared__ int64_t s_act[BM];
    __shared__ int64_t s_act_load[BM];

    const int64_t base_act = IsW13 ? int64_t(sorted_routes[grp_start] / top_k) : int64_t(grp_start);
    if (tid < BM) {
        int gc = tid >> 4;
        int r = tid & 15;
        int slot = r % routes;
        int term = r / routes;
        int pos = gc * routes + slot;
        int64_t av = -1;
        if (pos < grp_cnt && term < T) {
            if constexpr (IsW13) {
                int ridx = sorted_routes[grp_start + pos];
                av = int64_t(term) * act_rows + (ridx / top_k);
            } else {
                av = int64_t(term) * act_rows + (grp_start + pos);
            }
        }
        s_act[tid] = av;
    }
    __syncthreads();
    if (tid < BM) {
        int gc = tid >> 4;
        int r = tid & 15;
        int64_t a0 = s_act[gc * 16 + (r & 7)];
        int64_t low = a0 >= 0 ? a0 : base_act;
        s_act_load[tid] = (r < 8) ? low : (s_act[tid] >= 0 ? s_act[tid] : low);
    }
    __syncthreads();

    const int b_row = tid >> 2;
    const int b_vec = tid & 3;
    const int b_ks = b_vec >> 1;
    const int b_col4 = ((b_vec & 1) * 4) ^ (b_row & 4);
    const int64_t b_wrow = int64_t(e) * n + min(cta_col + b_row, n - 1);
    const uint8_t *b_q_base = wq + b_wrow * (k / 2) + b_vec * 16;

    const int bs_row = tid >> 1;
    const int bs_ks = tid & 1;
    const uint8_t *b_s_base = (tid < 128)
        ? (ws + (int64_t(e) * n + min(cta_col + bs_row, n - 1)) * (k / 16) + bs_ks * 4)
        : nullptr;

    auto issue_cp_a = [&](int stg, int ki) {
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            int idx = tid + it * 256;
            int row = idx >> 2;
            if (row < active_m_rows) {
                int vec = idx & 3;
                int ks = vec >> 1;
                int col4 = ((vec & 1) * 4) ^ (row & 4);
                int64_t ar = s_act_load[row];
                cp_async_16(&s_aq[stg][ks][row][col4], q + ar * (k / 2) + (ki / 2) + vec * 16);
            }
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = tid + it * 256;
            if (idx < 384) {
                int row = idx >> 1;
                if (row < active_m_rows) {
                    int ks = idx & 1;
                    int64_t ar = s_act_load[row];
                    cp_async_4(&s_as[stg][ks][row], sf + ar * (k / 16) + (ki / 16) + ks * 4);
                }
            }
        }
        cp_async_commit();
    };

    issue_cp_a(0, 0);
    uint4 bq_r = load_u128_cs(b_q_base);
    uint32_t bs_r = b_s_base ? load_u32_cs(b_s_base) : 0;
    *reinterpret_cast<uint4*>(&s_bq[0][b_ks][b_row][b_col4]) = bq_r;
    if (b_s_base) s_bs[0][bs_ks][bs_row] = bs_r;
    cp_async_wait<0>();
    __syncthreads();

    float d[GW][NPW][4] = {};
    const uint16_t zero = 0;
    const int n_tiles_k = k / BK;
    int stg = 0;

    for (int kt = 0; kt < n_tiles_k; ++kt) {
        if (kt + 1 < n_tiles_k) {
            int nki = (kt + 1) * BK;
            issue_cp_a(stg ^ 1, nki);
            bq_r = load_u128_cs(b_q_base + (nki / 2));
            if (b_s_base) bs_r = load_u32_cs(b_s_base + (nki / 16));
        }
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            uint32_t bv0[NPW], bv1[NPW], sb[NPW];
            #pragma unroll
            for (int nt = 0; nt < NPW; ++nt) {
                int brow = (wn * NPW + nt) * 8 + g;
                int c0 = sub ^ (brow & 4);
                int c1 = (sub + 4) ^ (brow & 4);
                bv0[nt] = s_bq[stg][ks][brow][c0];
                bv1[nt] = s_bq[stg][ks][brow][c1];
                sb[nt] = (sub == 0) ? s_bs[stg][ks][brow] : 0;
            }
            #pragma unroll
            for (int c = 0; c < GW; ++c) {
                const int gc = wm + c * MW;
                if (gc < nchunks) {
                    int arow0 = gc * 16 + g;
                    int arow1 = arow0 + 8;
                    int ac0 = sub ^ (arow0 & 4);
                    int ac1 = (sub + 4) ^ (arow0 & 4);
                    uint32_t av0 = s_aq[stg][ks][arow0][ac0];
                    uint32_t av2 = s_aq[stg][ks][arow0][ac1];
                    uint32_t av1 = s_aq[stg][ks][arow1][ac0];
                    uint32_t av3 = s_aq[stg][ks][arow1][ac1];
                    uint32_t sa = (sub == 0) ? s_as[stg][ks][arow0] : (sub == 1 ? s_as[stg][ks][arow1] : 0);
                    #pragma unroll
                    for (int nt = 0; nt < NPW; ++nt) {
                        asm volatile(
                            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                            : "+f"(d[c][nt][0]), "+f"(d[c][nt][1]), "+f"(d[c][nt][2]), "+f"(d[c][nt][3])
                            : "r"(av0), "r"(av1), "r"(av2), "r"(av3), "r"(bv0[nt]), "r"(bv1[nt]),
                              "r"(sa), "h"(zero), "h"(zero), "r"(sb[nt]), "h"(zero), "h"(zero));
                    }
                }
            }
        }
        if (kt + 1 < n_tiles_k) {
            *reinterpret_cast<uint4*>(&s_bq[stg ^ 1][b_ks][b_row][b_col4]) = bq_r;
            if (b_s_base) s_bs[stg ^ 1][bs_ks][bs_row] = bs_r;
            cp_async_wait<0>();
            __syncthreads();
            stg ^= 1;
        }
    }

    float w_reg[NPW][2];
    bool w_safe[NPW][2];
    #pragma unroll
    for (int nt = 0; nt < NPW; ++nt) {
        int col = cta_col + (wn * NPW + nt) * 8;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int ccol = col + 2 * sub + j;
            float wv = ccol < n ? wg[int64_t(e) * wg_expert_stride + int64_t(ccol) * wg_row_stride] : 0.f;
            w_reg[nt][j] = wv;
            w_safe[nt][j] = (wv == 0.f) || (fabsf(wv) >= 1e-10f && fabsf(wv) <= 1e10f);
        }
    }
    #pragma unroll
    for (int c = 0; c < GW; ++c) {
        const int gc = wm + c * MW;
        if (gc >= nchunks) continue;
        const int chunk_cnt = min(routes, grp_cnt - gc * routes);
        const int64_t act0 = s_act[gc * 16 + g];
        const int64_t act1 = s_act[gc * 16 + g + 8];
        const int64_t inv_row = sub == 0 ? act0 : sub == 1 ? act1 : -1;
        float a_val = inv_row >= 0 ? a[inv_row] : 1.f;
        float inv_f = inv_row >= 0 ? __fdiv_rn(1.f, a_val) : 0.f;
        float a0 = __shfl_sync(FULL, a_val, 0, 4);
        float a1 = __shfl_sync(FULL, a_val, 1, 4);
        float inv0_f = __shfl_sync(FULL, inv_f, 0, 4);
        float inv1_f = __shfl_sync(FULL, inv_f, 1, 4);
        bool a_safe = (a0 >= 1e-10f && a0 <= 1e10f) && (a1 >= 1e-10f && a1 <= 1e10f);

        if constexpr (T == 1) {
            int out_r0 = -1, out_r1 = -1;
            if (act0 >= 0) {
                int p0 = grp_start + gc * routes + g;
                out_r0 = IsW13 ? p0 : sorted_routes[p0];
            }
            if (act1 >= 0) {
                int p1 = grp_start + gc * routes + (g + 8);
                out_r1 = IsW13 ? p1 : sorted_routes[p1];
            }
            #pragma unroll
            for (int nt = 0; nt < NPW; ++nt) {
                int ccol = cta_col + (wn * NPW + nt) * 8 + 2 * sub;
                if (ccol + 1 < n) {
                    if (act0 >= 0) {
                        __nv_bfloat16 b0 = epilogue_t1_exact(d[c][nt][0], w_reg[nt][0], a0, inv0_f, a_safe && w_safe[nt][0]);
                        __nv_bfloat16 b1 = epilogue_t1_exact(d[c][nt][1], w_reg[nt][1], a0, inv0_f, a_safe && w_safe[nt][1]);
                        *reinterpret_cast<__nv_bfloat162*>(out + int64_t(out_r0) * n + ccol) = __halves2bfloat162(b0, b1);
                    }
                    if (act1 >= 0) {
                        __nv_bfloat16 b0 = epilogue_t1_exact(d[c][nt][2], w_reg[nt][0], a1, inv1_f, a_safe && w_safe[nt][0]);
                        __nv_bfloat16 b1 = epilogue_t1_exact(d[c][nt][3], w_reg[nt][1], a1, inv1_f, a_safe && w_safe[nt][1]);
                        *reinterpret_cast<__nv_bfloat162*>(out + int64_t(out_r1) * n + ccol) = __halves2bfloat162(b0, b1);
                    }
                } else if (ccol < n) {
                    if (act0 >= 0) out[int64_t(out_r0) * n + ccol] = epilogue_t1_exact(d[c][nt][0], w_reg[nt][0], a0, inv0_f, a_safe && w_safe[nt][0]);
                    if (act1 >= 0) out[int64_t(out_r1) * n + ccol] = epilogue_t1_exact(d[c][nt][2], w_reg[nt][0], a1, inv1_f, a_safe && w_safe[nt][0]);
                }
            }
        } else {
            int out_r0 = -1;
            if (g < routes && g < chunk_cnt) {
                int p0 = grp_start + gc * routes + g;
                out_r0 = IsW13 ? p0 : sorted_routes[p0];
            }
            if (out_r0 >= 0) {
                #pragma unroll
                for (int nt = 0; nt < NPW; ++nt) {
                    int ccol = cta_col + (wn * NPW + nt) * 8 + 2 * sub;
                    if (ccol + 1 < n) {
                        __nv_bfloat16 b0 = epilogue_t2_exact(d[c][nt][0], d[c][nt][2], w_reg[nt][0], a0, a1, inv0_f, inv1_f, act0 >= 0, act1 >= 0, a_safe && w_safe[nt][0]);
                        __nv_bfloat16 b1 = epilogue_t2_exact(d[c][nt][1], d[c][nt][3], w_reg[nt][1], a0, a1, inv0_f, inv1_f, act0 >= 0, act1 >= 0, a_safe && w_safe[nt][1]);
                        *reinterpret_cast<__nv_bfloat162*>(out + int64_t(out_r0) * n + ccol) = __halves2bfloat162(b0, b1);
                    } else if (ccol < n) {
                        out[int64_t(out_r0) * n + ccol] = epilogue_t2_exact(
                            d[c][nt][0], d[c][nt][2], w_reg[nt][0], a0, a1, inv0_f, inv1_f, act0 >= 0, act1 >= 0, a_safe && w_safe[nt][0]);
                    }
                }
            }
        }
    }
}

template<typename WeightT>
__global__ void reduce_topk(const __nv_bfloat16 *route_out, const WeightT *topk_weights,
                            const bool *is_padding, __nv_bfloat16 *out,
                            int64_t *call_counter, int m, int top_k, int k, int terms) {
    static_assert(sizeof(unsigned long long) == sizeof(int64_t), "int64_t must match unsigned long long");
    if (call_counter && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        int active = m;
        if (is_padding) {
            active = 0;
            for (int t = 0; t < m; ++t) active += !is_padding[t];
        }
        auto *cnt = reinterpret_cast<unsigned long long*>(call_counter);
        if (active > 0) {
            atomicAdd(cnt + 0, 1ULL);
            atomicAdd(cnt + 1, static_cast<unsigned long long>(active));
            atomicAdd(cnt + 2, static_cast<unsigned long long>(active) * static_cast<unsigned long long>(terms));
        } else {
            atomicAdd(cnt + 3, 1ULL);
        }
    }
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

template<bool IsW13>
void launch_routed_proj(
    const uint8_t *q, const uint8_t *sf, const float *a,
    const uint8_t *wq, const uint8_t *ws, const float *wg,
    const int32_t *m1_ids, const int32_t *ge_ptr, const int32_t *gs_ptr,
    const int32_t *gc_ptr, const int32_t *sr_ptr, const int32_t *ng_ptr,
    __nv_bfloat16 *out, int act_rows, int top_k, int n, int k, int experts,
    int64_t wg_expert_stride, int64_t wg_row_stride,
    int grid_z, int terms, bool fast_m1, bool bulk, bool use_grouped, cudaStream_t stream) {
    if (use_grouped) {
        dim3 grid((n + 63) / 64, 1, grid_z);
        if (terms == 1) {
            routed_proj_grouped<1, IsW13><<<grid, 256, 0, stream>>>(
                q, sf, a, wq, ws, wg, ge_ptr, gs_ptr, gc_ptr, sr_ptr, ng_ptr,
                out, act_rows, top_k, n, k, wg_expert_stride, wg_row_stride);
        } else {
            routed_proj_grouped<2, IsW13><<<grid, 256, 0, stream>>>(
                q, sf, a, wq, ws, wg, ge_ptr, gs_ptr, gc_ptr, sr_ptr, ng_ptr,
                out, act_rows, top_k, n, k, wg_expert_stride, wg_row_stride);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
    dim3 grid((n + 7) / 8, 1, grid_z);
    auto run = [&](auto kernel) {
        kernel<<<grid, 32, 0, stream>>>(
            q, sf, a, wq, ws, wg, m1_ids, ge_ptr, gs_ptr, gc_ptr, sr_ptr, ng_ptr,
            out, act_rows, top_k, n, k, experts, wg_expert_stride, wg_row_stride);
    };
    if (fast_m1) {
        if (terms == 1) run(routed_proj<1, true, true, IsW13>);
        else run(routed_proj<2, true, true, IsW13>);
    } else if (terms == 1) {
        if (bulk) run(routed_proj<1, false, true, IsW13>);
        else run(routed_proj<1, false, false, IsW13>);
    } else if (terms == 2) {
        if (bulk) run(routed_proj<2, false, true, IsW13>);
        else run(routed_proj<2, false, false, IsW13>);
    } else if (terms == 3) {
        run(routed_proj<3, false, false, IsW13>);
    } else {
        run(routed_proj<4, false, false, IsW13>);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor routed_moe(at::Tensor x, at::Tensor topk_ids, at::Tensor topk_weights,
                      at::Tensor w13_q, at::Tensor w13_sf, at::Tensor w13_wg,
                      at::Tensor w2_q, at::Tensor w2_sf, at::Tensor w2_wg,
                      int64_t terms, at::Tensor is_padding, at::Tensor call_counter) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() &&
                x.dim() == 2 && x.numel() && x.size(1) % 64 == 0,
                "x must be contiguous 2-D CUDA BF16 with K % 64 == 0");
    TORCH_CHECK(terms >= 1 && terms <= 4, "invalid num_terms");
    const int64_t m = x.size(0), k = x.size(1);
    TORCH_CHECK(m <= 65535, "m must be <= 65535");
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
    int64_t *counter_ptr = nullptr;
    if (call_counter.defined() && call_counter.numel() > 0) {
        TORCH_CHECK(call_counter.device() == x.device() && call_counter.is_contiguous() &&
                    call_counter.scalar_type() == at::kLong && call_counter.dim() == 1 &&
                    call_counter.size(0) == 4,
                    "call_counter must be contiguous CUDA int64 of shape [4]");
        counter_ptr = call_counter.data_ptr<int64_t>();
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

    auto bulk_ok = [](const at::Tensor &wq, const at::Tensor &ws, int64_t rows_per_proj, int64_t width) {
        return rows_per_proj % 8 == 0 && (rows_per_proj * (width / 16)) % 16 == 0 &&
               ((uintptr_t(wq.data_ptr()) | uintptr_t(ws.data_ptr())) % 16 == 0);
    };
    const bool b13 = terms <= 2 && bulk_ok(w13_q, w13_sf, 2 * n, k);
    const bool b2 = terms <= 2 && bulk_ok(w2_q, w2_sf, k, n);
    const bool fast_m1 = (m == 1) && (topk_ids.scalar_type() == at::kInt) && (terms <= 2) && b13 && b2;
    // Static CUDA-graph-safe dispatch to multi-chunk weight-reusing prefill kernel when expected
    // expert occupancy exceeds half a chunk (e.g. M > 32 for T=2 and M > 64 for T=1 on LFM E=32, k=4).
    const bool grouped_geom =
        (terms <= 2) && (k % 128 == 0) && (n % 128 == 0) &&
        ((uintptr_t(w13_q.data_ptr()) | uintptr_t(w2_q.data_ptr())) % 16 == 0);
    const bool use_grouped = !fast_m1 && grouped_geom &&
        (int64_t(2) * total_routes > experts * chunk_cap);

    const int group_cap = use_grouped ? (GROUP_CHUNKS * chunk_cap) : chunk_cap;
    const int64_t active_cap = std::min<int64_t>(experts, total_routes);
    const int64_t max_groups = active_cap + (total_routes - active_cap) / group_cap;
    TORCH_CHECK(max_groups <= 65535 && top_k <= 65535, "routed MoE exceeds CUDA grid.z limit");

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
    launch_quantize<false>(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                           qx.data_ptr<uint8_t>(), sfx.data_ptr<uint8_t>(), ax.data_ptr<float>(),
                           pad_ptr, active_m1_ptr, nullptr, int(m), 1, int(k), int(terms), x.get_device(), stream);

    // 2. Build expert-sorted group worklist when M > 1 (or non-fast-M1 path)
    at::Tensor group_expert, group_start, group_count, sorted_routes, num_groups_and_active;
    const int32_t *ge_ptr = nullptr, *gs_ptr = nullptr, *gc_ptr = nullptr;
    const int32_t *sr_ptr = nullptr, *ng_ptr = active_m1_ptr, *na_ptr = nullptr;
    if (!fast_m1) {
        auto i32 = x.options().dtype(at::kInt);
        group_expert = at::empty({max_groups}, i32);
        group_start = at::empty({max_groups}, i32);
        group_count = at::empty({max_groups}, i32);
        sorted_routes = at::empty({total_routes}, i32);
        num_groups_and_active = at::empty({2}, i32);
        ge_ptr = group_expert.data_ptr<int32_t>();
        gs_ptr = group_start.data_ptr<int32_t>();
        gc_ptr = group_count.data_ptr<int32_t>();
        sr_ptr = sorted_routes.data_ptr<int32_t>();
        ng_ptr = num_groups_and_active.data_ptr<int32_t>();
        na_ptr = ng_ptr + 1;
        const size_t smem_bytes = size_t(3 * experts) * sizeof(int32_t);
        if (topk_ids.scalar_type() == at::kInt) {
            build_group_worklist<int32_t><<<1, THREADS, smem_bytes, stream>>>(
                topk_ids.data_ptr<int32_t>(), pad_ptr,
                group_expert.data_ptr<int32_t>(), group_start.data_ptr<int32_t>(),
                group_count.data_ptr<int32_t>(), sorted_routes.data_ptr<int32_t>(),
                num_groups_and_active.data_ptr<int32_t>(),
                total_routes, int(top_k), int(experts), group_cap);
        } else {
            build_group_worklist<int64_t><<<1, THREADS, smem_bytes, stream>>>(
                topk_ids.data_ptr<int64_t>(), pad_ptr,
                group_expert.data_ptr<int32_t>(), group_start.data_ptr<int32_t>(),
                group_count.data_ptr<int32_t>(), sorted_routes.data_ptr<int32_t>(),
                num_groups_and_active.data_ptr<int32_t>(),
                total_routes, int(top_k), int(experts), group_cap);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 3. Single-stream GPU-routed w13 projection -> expert-sorted w13_out [R, 2*N] BF16
    auto w13_out = at::empty({total_routes, 2 * n}, x.options().dtype(at::kBFloat16));
    const int grid_z = fast_m1 ? int(top_k) : int(max_groups);
    const int32_t *m1_ids = fast_m1 ? topk_ids.data_ptr<int32_t>() : nullptr;
    launch_routed_proj<true>(
        qx.data_ptr<uint8_t>(), sfx.data_ptr<uint8_t>(), ax.data_ptr<float>(),
        w13_q.data_ptr<uint8_t>(), w13_sf.data_ptr<uint8_t>(), w13_wg.data_ptr<float>(),
        m1_ids, ge_ptr, gs_ptr, gc_ptr, sr_ptr, ng_ptr,
        reinterpret_cast<__nv_bfloat16*>(w13_out.data_ptr()),
        int(m), int(top_k), int(2 * n), int(k), int(experts),
        w13_wg.stride(0), w13_wg.stride(1), grid_z, int(terms), fast_m1, b13, use_grouped, stream);

    // 4. Fused SwiGLU + batched quantization of active w13_out rows -> [T, R, N/2]
    auto qi = at::empty({terms, total_routes, n / 2}, qx.options());
    auto sfi = at::empty({terms, total_routes, n / 16}, qx.options());
    auto ai = at::empty({terms, total_routes}, ax.options());
    launch_quantize<true>(reinterpret_cast<const __nv_bfloat16*>(w13_out.data_ptr()),
                          qi.data_ptr<uint8_t>(), sfi.data_ptr<uint8_t>(), ai.data_ptr<float>(),
                          fast_m1 ? pad_ptr : nullptr, nullptr, na_ptr,
                          total_routes, int(top_k), int(n), int(terms), x.get_device(), stream);

    // 5. Single-stream GPU-routed w2 projection -> route_out [R, K] BF16 (slot-indexed)
    auto route_out = at::empty({total_routes, k}, x.options().dtype(at::kBFloat16));
    launch_routed_proj<false>(
        qi.data_ptr<uint8_t>(), sfi.data_ptr<uint8_t>(), ai.data_ptr<float>(),
        w2_q.data_ptr<uint8_t>(), w2_sf.data_ptr<uint8_t>(), w2_wg.data_ptr<float>(),
        m1_ids, ge_ptr, gs_ptr, gc_ptr, sr_ptr, ng_ptr,
        reinterpret_cast<__nv_bfloat16*>(route_out.data_ptr()),
        total_routes, int(top_k), int(k), int(n), int(experts),
        w2_wg.stride(0), w2_wg.stride(1), grid_z, int(terms), fast_m1, b2, use_grouped, stream);

    // 6. Deterministic FP32 top-k weighted reduction + optional GPU attestation counter -> out [M, K] BF16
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
                counter_ptr, int(m), int(top_k), int(k), int(terms));
        } else {
            reduce_topk<__nv_bfloat16><<<grid, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(route_out.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(topk_weights.data_ptr()), pad_ptr,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                counter_ptr, int(m), int(top_k), int(k), int(terms));
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize", &quantize);
    m.def("gemm", &gemm);
    m.def("routed_moe", &routed_moe);
}
