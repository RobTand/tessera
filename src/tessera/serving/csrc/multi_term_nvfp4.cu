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

__device__ __forceinline__ uint4 load_u128_cs_256B(const uint8_t *p) {
    uint4 v;
    asm volatile("ld.global.cs.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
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

__device__ __forceinline__ void ldmatrix_x4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3,
                                            const void *smem_ptr) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
}

// Exact FP32-fast / FP64-boundary-fallback epilogues (built with --fmad=false):
// When scale_safe holds (|w| == 0 or in [1e-10, 1e10]; a0, a1 in [1e-10, 1e10]) and |d| <= 1e12,
// every nonzero NVFP4 MMA dot satisfies |d| >= 2^-20, so every nonzero intermediate stays normal
// in FP32 with total rounding error <= 3 ULPs (T=1, relative error <= 1.79e-7 per term) or
// <= 49 ULPs (T=2 in epilogue_t2_exact on decode/BK=128 when |sum| >= 0.125*(|v0|+|v1|)).
// For epilogue_t1_exact (also gating |d0| == 0 or in [1e-15, 1e12]) and epilogue_t2_exact,
// staying > 32 (T=1) or > 128 (T=2) FP32 ULPs away from the BF16 tie midpoint 0x8000 guarantees
// bit-for-bit equality with __double2bfloat16(FP64).
// For BK=256 prefill T=2, epilogue_t2_interval (gating |d| == 0 or in [1e-15, 1e12]) encloses the
// exact FP64 sum inside directed-rounding FP32 bounds [sum - eps, sum + eps] (with
// eps = __fmul_ru(5e-7f, |v0| +_ru |v1|) > ~4 * 2^-24 * (|v0| + |v1|) = 2.39e-7 * (|v0| + |v1|));
// when both endpoints round to the identical BF16 bit pattern, monotonicity of round-to-nearest-even
// proves bit-exact FP64 parity without any cancellation cliff, falling back to exact FP64 only when
// the interval straddles a BF16 midpoint or signed zero.
__device__ __forceinline__ __nv_bfloat16 epilogue_t1_exact(
    float d0, float w, float a0, float inv0_f, bool scale_safe) {
    float ad0 = fabsf(d0);
    if (scale_safe && (ad0 == 0.f || (ad0 >= 1e-15f && ad0 <= 1e12f))) {
        float v0 = __fmul_rn(__fmul_rn(d0, w), inv0_f);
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

__device__ __forceinline__ __nv_bfloat16 epilogue_t2_interval(
    float d0, float d1, float w, float a0, float a1, float inv0_f, float inv1_f,
    bool has0, bool has1, bool scale_safe) {
    float ad0 = fabsf(d0), ad1 = fabsf(d1);
    bool d_safe = (!has0 || ad0 == 0.f || (ad0 >= 1e-15f && ad0 <= 1e12f)) &&
                  (!has1 || ad1 == 0.f || (ad1 >= 1e-15f && ad1 <= 1e12f));
    if (scale_safe && d_safe) {
        float v0 = has0 ? __fmul_rn(__fmul_rn(d0, w), inv0_f) : 0.f;
        float v1 = has1 ? __fmul_rn(__fmul_rn(d1, w), inv1_f) : 0.f;
        float sum = __fadd_rn(v0, v1);
        float mag = __fadd_ru(fabsf(v0), fabsf(v1));
        float eps = __fmul_ru(5e-7f, mag);
        float lo = __fsub_rd(sum, eps);
        float hi = __fadd_ru(sum, eps);
        __nv_bfloat16 blo = __float2bfloat16_rn(lo);
        __nv_bfloat16 bhi = __float2bfloat16_rn(hi);
        if (__bfloat16_as_ushort(blo) == __bfloat16_as_ushort(bhi)) return blo;
    }
    double r0 = has0 ? double(d0) * double(w) * (1.0 / double(a0)) : 0.0;
    double r1 = has1 ? double(d1) * double(w) * (1.0 / double(a1)) : 0.0;
    return __double2bfloat16(r0 + r1);
}

// Bit-exact SiLU(g)*u -> BF16 (built with --fmad=false):
// For BF16 g >= 18.0, exp(-g) <= 1.523e-8 < 2^-25 so 1.0f + expf(-g) == 1.0f identically in FP32.
// For BF16 g <= -89.0, exp(-g) overflows to +inf in FP32 so g / (1.0f + expf(-g)) == -0.0f identically.
__device__ __forceinline__ __nv_bfloat16 silu_mul_bf16_exact(__nv_bfloat16 gb, __nv_bfloat16 ub) {
    float g = __bfloat162float(gb);
    float u = __bfloat162float(ub);
    CUDA_KERNEL_ASSERT(isfinite(g) && isfinite(u) && "x must be finite");
    float prod;
    if (g >= 18.f) prod = __fmul_rn(g, u);
    else if (g <= -89.f) prod = __fmul_rn(-0.f, u);
    else prod = __fmul_rn(__fdiv_rn(g, 1.f + expf(-g)), u);
    __nv_bfloat16 out_bf = __float2bfloat16(prod);
    CUDA_KERNEL_ASSERT(isfinite(__bfloat162float(out_bf)) && "x must be finite");
    return out_bf;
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
            int64_t g_idx = int64_t(row) * 2 * k + i;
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

template<int K>
__global__ void quantize_vec8(const __nv_bfloat16 *x, uint8_t *q, uint8_t *sf,
                              float *globals, const bool *is_padding, int32_t *active_m1,
                              const int32_t *num_active, int rows, int row_div, int terms) {
    static_assert(K % 256 == 0, "K must divide evenly into 256 elements (32 lanes * 8)");
    constexpr int Lanes = K / 8;
    static_assert(Lanes % 32 == 0 && Lanes <= 1024, "Lanes must be a warp multiple <= 1024");
    const int lane = threadIdx.x;
    const int r = blockIdx.x;
    if (num_active && r >= num_active[0]) return;
    if (is_padding && is_padding[r / row_div]) {
        if (active_m1 && r == 0 && lane == 0) active_m1[0] = 0;
        for (int term = 0; term < terms; ++term) {
            int64_t row = int64_t(term) * rows + r;
            if (lane == 0) globals[row] = 1.f;
            *reinterpret_cast<uint32_t*>(q + row * (K / 2) + lane * 4) = 0u;
            if ((lane & 1) == 0) sf[row * (K / 16) + (lane >> 1)] = 0;
        }
        return;
    }
    if (active_m1 && r == 0 && lane == 0) active_m1[0] = 1;

    float v[8];
    float peak = 0.f;
    const int64_t base_i = int64_t(r) * K + lane * 8;
    const uint4 xv = *reinterpret_cast<const uint4*>(x + base_i);
    const __nv_bfloat162 *xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 xf = __bfloat1622float2(xb[j]);
        v[2 * j] = xf.x;
        v[2 * j + 1] = xf.y;
        CUDA_KERNEL_ASSERT(isfinite(v[2 * j]) && isfinite(v[2 * j + 1]) && "x must be finite");
        peak = fmaxf(peak, fmaxf(fabsf(v[2 * j]), fabsf(v[2 * j + 1])));
    }

    __shared__ float maxima[Lanes / 32];
    for (int term = 0; term < terms; ++term) {
        float warp_peak = max_lanes<32>(peak);
        if ((lane & 31) == 0) maxima[lane >> 5] = warp_peak;
        __syncthreads();
        float row_peak = max_lanes<32>((lane & 31) < (Lanes / 32) ? maxima[lane & 31] : 0.f);
        __syncthreads();
        float a = __fdiv_rn(row_peak, 2688.f) == 0.f ? 1.f : fminf(FLT_MAX, __fdiv_rn(2688.f, row_peak));
        int64_t row = int64_t(term) * rows + r;
        if (lane == 0) globals[row] = a;

        float gmax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                           fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        float group = max_lanes<2>(gmax);
        __nv_fp8_e4m3 scale(__fdiv_rn(group, 6.f) * a);
        float s = float(scale);
        if ((lane & 1) == 0) sf[row * (K / 16) + (lane >> 1)] = scale.__x;

        uint32_t packed = 0;
        if (s != 0.f) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 qv = make_float2(__fdiv_rn(__fmul_rn(v[2 * j], a), s),
                                        __fdiv_rn(__fmul_rn(v[2 * j + 1], a), s));
                uint8_t bits = __nv_cvt_float2_to_fp4x2(qv, __NV_E2M1, cudaRoundNearest);
                packed |= (uint32_t(bits) << (8 * j));
            }
        }
        *reinterpret_cast<uint32_t*>(q + row * (K / 2) + lane * 4) = packed;

        if (term + 1 < terms) {
            peak = 0.f;
            // Two lanes share the exact same (s, a) per 16-element group; split the 7 nonzero
            // E2M1 magnitude decodes across the lane pair (4 divs/warp instead of 8) and exchange.
            const bool odd = (lane & 1) != 0;
            float m0 = odd ? 0.f : decode(1, s, a);
            float m1 = decode(odd ? 5 : 2, s, a);
            float m2 = decode(odd ? 6 : 3, s, a);
            float m3 = decode(odd ? 7 : 4, s, a);
            float p0 = __shfl_xor_sync(FULL, m0, 1);
            float p1 = __shfl_xor_sync(FULL, m1, 1);
            float p2 = __shfl_xor_sync(FULL, m2, 1);
            float p3 = __shfl_xor_sync(FULL, m3, 1);
            float d1 = odd ? p0 : m0;
            float d2 = odd ? p1 : m1;
            float d3 = odd ? p2 : m2;
            float d4 = odd ? p3 : m3;
            float d5 = odd ? m1 : p1;
            float d6 = odd ? m2 : p2;
            float d7 = odd ? m3 : p3;
            auto pick = [&](uint8_t c) -> float {
                float lo4 = (c & 2) ? ((c & 1) ? d3 : d2) : ((c & 1) ? d1 : 0.f);
                float hi4 = (c & 2) ? ((c & 1) ? d7 : d6) : ((c & 1) ? d5 : d4);
                return (c & 4) ? hi4 : lo4;
            };
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint8_t bits = uint8_t((packed >> (8 * j)) & 0xffu);
                uint8_t l = bits & 15, h = bits >> 4;
                float low = pick(l & 7);
                float high = pick(h & 7);
                v[2 * j] -= (l & 8) ? -low : low;
                v[2 * j + 1] -= (h & 8) ? -high : high;
                peak = fmaxf(peak, fmaxf(fabsf(v[2 * j]), fabsf(v[2 * j + 1])));
            }
        }
    }
}

// The specialized row encoders keep their residuals in registers.
template<bool SwiGLU>
int checked_width(int64_t k, int device) {
    if (k == 1024 || k == 1792 || k == 2048 || k == 4096) return int(k);
    int max_shared = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    cudaFuncAttributes attr;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, quantize_row<SwiGLU>));
    const int64_t available = max_shared - int64_t(attr.sharedSizeBytes);
    TORCH_CHECK(k <= available / int64_t(sizeof(float)),
                "K exceeds the on-chip residual capacity on this device");
    if (k * int64_t(sizeof(float)) > attr.maxDynamicSharedSizeBytes)
        C10_CUDA_CHECK(cudaFuncSetAttribute(quantize_row<SwiGLU>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            int(available)));
    return int(k);
}

template<bool SwiGLU = false>
void launch_quantize(const __nv_bfloat16 *input, uint8_t *q, uint8_t *sf, float *a,
                     const bool *is_padding, int32_t *active_m1, const int32_t *num_active,
                     int rows, int row_div, int k, int terms, cudaStream_t stream) {
    const bool vec2 = SwiGLU || (uintptr_t(input) % alignof(__nv_bfloat162) == 0);
    const bool vec8_ok = !SwiGLU && (rows > 32) && (uintptr_t(input) % 16 == 0);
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
    auto run_vec8 = [&]<int K>() {
        quantize_vec8<K><<<rows, K / 8, 0, stream>>>(
            input, q, sf, a, is_padding, active_m1, num_active, rows, row_div, terms);
    };
    if (k == 1024) {
        if (rows <= 32) run_pairs.template operator()<1024, 512>();
        else if (vec8_ok) run_vec8.template operator()<1024>();
        else run_pairs.template operator()<1024, 256>();
    } else if (k == 1792) {
        if (rows <= 32) run_pairs.template operator()<1792, 896>();
        else if (vec8_ok) run_vec8.template operator()<1792>();
        else run_pairs.template operator()<1792, 224>();
    } else if (k == 2048) {
        if (rows <= 32) run_pairs.template operator()<2048, 1024>();
        else if (vec8_ok) run_vec8.template operator()<2048>();
        else run_pairs.template operator()<2048, 256>();
    } else if (k == 4096) {
        if (rows <= 32) run_pairs.template operator()<4096, 1024>();
        else if (vec8_ok) run_vec8.template operator()<4096>();
        else run_pairs.template operator()<4096, 256>();
    } else {
        quantize_row<SwiGLU><<<rows, THREADS, k * sizeof(float), stream>>>(
            input, q, sf, a, is_padding, active_m1, num_active, rows, row_div, k, terms);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> quantize(at::Tensor x, int64_t terms) {
    TORCH_CHECK(!x.is_neg() && x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
                "x must be contiguous CUDA BF16");
    TORCH_CHECK(x.dim() == 2 && x.numel() && x.size(1) % 64 == 0 && x.size(0) <= INT_MAX &&
                terms >= 1 && terms <= 4, "invalid x shape or num_terms");
    c10::cuda::CUDAGuard guard(x.device());
    const int rows = x.size(0), k = checked_width<false>(x.size(1), x.get_device());
    auto q = at::empty({terms, rows, k / 2}, x.options().dtype(at::kByte));
    auto sf = at::empty({terms, rows, k / 16}, q.options());
    auto a = at::empty({terms, rows}, x.options().dtype(at::kFloat));
    auto stream = c10::cuda::getCurrentCUDAStream();
    launch_quantize(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                    q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), a.data_ptr<float>(),
                    nullptr, nullptr, nullptr, rows, 1, k, terms, stream);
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
        TORCH_CHECK(!p.is_neg() && p.device() == q.device() && p.is_contiguous() && p.scalar_type() == at::kByte,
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
    TORCH_CHECK(!a.is_neg() && a.device() == q.device() && a.scalar_type() == at::kFloat && a.is_contiguous() &&
                a.sizes() == q.sizes().slice(0, 2), "invalid a scale");
    TORCH_CHECK(!wg.is_neg() && wg.device() == q.device() && wg.scalar_type() == at::kFloat &&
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
                                     int32_t *inv_routes, int32_t *num_groups_and_active,
                                     int total_routes, int top_k, int experts, int group_cap) {
    extern __shared__ int32_t smem[];
    int32_t *counts = smem;
    int32_t *route_base = smem + experts;
    int32_t *group_base = smem + 2 * experts;
    const int tid = threadIdx.x;
    for (int e = tid; e < experts; e += blockDim.x) counts[e] = 0;
    if (inv_routes) {
        for (int64_t r = tid; r < total_routes; r += blockDim.x) inv_routes[r] = -1;
    }
    __syncthreads();
    for (int64_t r = tid; r < total_routes; r += blockDim.x) {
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
            g_tot += int((int64_t(cnt) + group_cap - 1) / group_cap);
        }
        num_groups_and_active[0] = g_tot;
        num_groups_and_active[1] = r_tot;
    }
    __syncthreads();
    for (int e = tid; e < experts; e += blockDim.x) {
        int32_t cnt = counts[e];
        int32_t rb = route_base[e];
        int32_t gb = group_base[e];
        int32_t ng = int((int64_t(cnt) + group_cap - 1) / group_cap);
        for (int g = 0; g < ng; ++g) {
            int32_t idx = gb + g;
            group_expert[idx] = e;
            group_start[idx] = rb + g * group_cap;
            group_count[idx] = min(group_cap, cnt - g * group_cap);
        }
        counts[e] = 0;
    }
    __syncthreads();
    for (int64_t r = tid; r < total_routes; r += blockDim.x) {
        if (is_padding && is_padding[r / top_k]) continue;
        int32_t e = int32_t(topk_ids[r]);
        int32_t pos = atomicAdd(&counts[e], 1);
        int32_t dst = route_base[e] + pos;
        sorted_routes[dst] = r;
        if (inv_routes) inv_routes[r] = dst;
    }
}

// The two halves of the T2 MMA tile share a logical route. Count the
// epilogue's live accumulator rows in one output tile, once per route.
__device__ __forceinline__ void count_t2(unsigned long long *counter, bool hi, bool lo) {
    const int lane = threadIdx.x % 32;
    const unsigned high = __ballot_sync(FULL, hi && lane % 4 == 0);
    const unsigned low = __ballot_sync(FULL, lo && lane % 4 == 0);
    if (lane == 0) {
        atomicAdd(counter, __popc(high));
        atomicAdd(counter + 1, __popc(low));
    }
}

__device__ __forceinline__ int route_group() {
    return blockIdx.z + gridDim.z * blockIdx.y;
}

template<int T, bool M1, bool Bulk, bool IsW13, bool Count = false>
__global__ void routed_proj(
    const uint8_t *q, const uint8_t *sf, const float *a,
    const uint8_t *wq, const uint8_t *ws, const float *wg,
    const int32_t *topk_ids,
    const int32_t *group_expert, const int32_t *group_start,
    const int32_t *group_count, const int32_t *sorted_routes,
    const int32_t *num_groups_ptr,
    __nv_bfloat16 *out,
    int act_rows, int top_k, int n, int k, int experts,
    int64_t wg_expert_stride, int64_t wg_row_stride, unsigned long long *stage) {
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
        const int grp = route_group();
        if (grp >= num_groups_ptr[0]) return;
        e = group_expert[grp];
        cnt = group_count[grp];
        gstart = group_start[grp];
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
    if constexpr (Count) {
        if (blockIdx.x == 0) count_t2(stage, act0 >= 0, act1 >= 0);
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
template<int T, bool IsW13, bool Count = false>
__global__ void __launch_bounds__(256, 2) routed_proj_grouped(
    const uint8_t *q, const uint8_t *sf, const float *a,
    const uint8_t *wq, const uint8_t *ws, const float *wg,
    const int32_t *group_expert, const int32_t *group_start,
    const int32_t *group_count, const int32_t *sorted_routes,
    const int32_t *num_groups_ptr,
    __nv_bfloat16 *out,
    int act_rows, int top_k, int n, int k,
    int64_t wg_expert_stride, int64_t wg_row_stride, unsigned long long *stage) {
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

    const int grp = route_group();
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
        if constexpr (Count) {
            if (blockIdx.x == 0 && wn == 0) count_t2(stage, act0 >= 0, act1 >= 0);
        }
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

// Wave 6 BK=256 grouped prefill projection (2 CTAs/SM, 38,400 B SMEM, 0 spills):
// MW=4, NW=2, NPW=4 (BN=64), GW=3 (G=12 chunks = 96 T=2 routes or 192 T=1 routes), BK=256.
// Overlaps DRAM B streaming (ld.global.cs.L2::256B -> bq_r registers, L2 evict-first so weights
// never evict A or intermediates) with 4x ldmatrix.x4 OMMA.SF.16864 K-steps; stages L2-resident
// A via 1-stage cp.async.ca (zero aq_r registers). When IsW13 == true, each CTA loads matching
// HALF_BN=32 gate and up rows, applies bit-exact silu_mul_bf16_exact in registers, and writes
// only [R, N] BF16 (halving intermediate traffic). When IsW13 == false, writes contiguous
// expert-sorted route_out[pos] for coalesced vectorized reduce_topk_inv_vec8.
template<int T, bool IsW13, bool Count = false>
__global__ void __launch_bounds__(256, 2) routed_proj_grouped_bk256(
    const uint8_t *q, const uint8_t *sf, const float *a,
    const uint8_t *wq, const uint8_t *ws, const float *wg,
    const int32_t *group_expert, const int32_t *group_start,
    const int32_t *group_count, const int32_t *sorted_routes,
    const int32_t *num_groups_ptr,
    __nv_bfloat16 *out,
    int act_rows, int top_k, int n, int k,
    int64_t wg_expert_stride, int64_t wg_row_stride, unsigned long long *stage) {
    static_assert(T == 1 || T == 2, "routed_proj_grouped_bk256 supports T=1 and T=2");
    constexpr int routes = capacity(T);
    constexpr int MW = 4, NW = 2, NPW = 4;
    static_assert(GROUP_CHUNKS % MW == 0, "GROUP_CHUNKS must divide evenly by MW");
    constexpr int GW = GROUP_CHUNKS / MW;
    constexpr int G_CTA = GROUP_CHUNKS;
    constexpr int BM = G_CTA * 16;
    constexpr int BN = NW * NPW * 8;
    constexpr int HALF_BN = BN / 2;
    constexpr int HALF_NPW = NPW / 2;
    constexpr int BK = 256;
    constexpr int K_STEPS = 4;

    const int grp = route_group();
    if (grp >= num_groups_ptr[0]) return;
    const int half_n = n >> 1;
    const int cta_col = IsW13 ? (int(blockIdx.x) * HALF_BN) : (int(blockIdx.x) * BN);
    if (cta_col >= (IsW13 ? half_n : n)) return;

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

    __shared__ __align__(16) uint32_t s_bq[K_STEPS][BN][8];
    __shared__ __align__(16) uint32_t s_bs[BN][4];
    __shared__ __align__(16) uint32_t s_aq[K_STEPS][BM][8];
    __shared__ __align__(16) uint32_t s_as[BM][4];
    __shared__ int32_t s_act[BM];
    __shared__ int32_t s_act_load[BM];

    const int32_t base_act = IsW13 ? int32_t(sorted_routes[grp_start] / top_k) : int32_t(grp_start);
    if (tid < BM) {
        int gc = tid >> 4;
        int r = tid & 15;
        int slot = r % routes;
        int term = r / routes;
        int pos = gc * routes + slot;
        int32_t av = -1;
        if (pos < grp_cnt && term < T) {
            if constexpr (IsW13) av = term * act_rows + (sorted_routes[grp_start + pos] / top_k);
            else av = term * act_rows + (grp_start + pos);
        }
        s_act[tid] = av;
    }
    __syncthreads();
    if (tid < BM) {
        int gc = tid >> 4;
        int r = tid & 15;
        int32_t a0 = s_act[gc * 16 + (r & 7)];
        int32_t low = a0 >= 0 ? a0 : base_act;
        s_act_load[tid] = (r < 8) ? low : (s_act[tid] >= 0 ? s_act[tid] : low);
    }
    __syncthreads();

    constexpr int B_Q_ITERS = (BN * 8) / THREADS;
    constexpr int A_Q_ITERS = (BM * 8 + THREADS - 1) / THREADS;
    const int64_t row_stride_q = int64_t(k / 2);
    const int64_t row_stride_s = int64_t(k / 16);
    const int b_vec = tid & 7;
    const int b_ks = b_vec >> 1;
    const int b_row0 = tid >> 3;
    const uint8_t *wq_exp = wq + int64_t(e) * n * row_stride_q;
    const uint8_t *ws_exp = ws + int64_t(e) * n * row_stride_s;

    auto map_wcol = [&](int row) -> int {
        if constexpr (IsW13) {
            if (row < HALF_BN) return min(cta_col + row, half_n - 1);
            return half_n + min(cta_col + (row - HALF_BN), half_n - 1);
        } else {
            return min(cta_col + row, n - 1);
        }
    };

    uint4 bq_r[B_Q_ITERS];
    uint4 bs_r = make_uint4(0, 0, 0, 0);

    auto issue_cp_a = [&](int ki) {
        #pragma unroll
        for (int it = 0; it < A_Q_ITERS; ++it) {
            int row = b_row0 + it * 32;
            if (row < active_m_rows && row < BM) {
                int col4 = ((b_vec & 1) * 4) ^ (row & 4);
                int64_t ar = int64_t(s_act_load[row]);
                cp_async_16(&s_aq[b_ks][row][col4], q + ar * row_stride_q + (ki / 2) + b_vec * 16);
            }
        }
        if (tid < active_m_rows && tid < BM) {
            int64_t ar = int64_t(s_act_load[tid]);
            cp_async_16(&s_as[tid][0], sf + ar * row_stride_s + (ki / 16));
        }
        cp_async_commit();
    };

    auto load_b = [&](int ki) {
        #pragma unroll
        for (int it = 0; it < B_Q_ITERS; ++it) {
            int wcol = map_wcol(b_row0 + it * 32);
            bq_r[it] = load_u128_cs_256B(wq_exp + int64_t(wcol) * row_stride_q + (ki / 2) + b_vec * 16);
        }
        if (tid < BN) bs_r = load_u128_cs(ws_exp + int64_t(map_wcol(tid)) * row_stride_s + (ki / 16));
    };

    auto store_b = [&]() {
        #pragma unroll
        for (int it = 0; it < B_Q_ITERS; ++it) {
            int row = b_row0 + it * 32;
            int col4 = ((b_vec & 1) * 4) ^ (row & 4);
            *reinterpret_cast<uint4*>(&s_bq[b_ks][row][col4]) = bq_r[it];
        }
        if (tid < BN) *reinterpret_cast<uint4*>(&s_bs[tid][0]) = bs_r;
    };

    issue_cp_a(0);
    load_b(0);
    store_b();
    cp_async_wait<0>();
    __syncthreads();

    float d[GW][NPW][4] = {};
    const uint16_t zero = 0;
    const int n_tiles_k = k / BK;

    auto map_nt_blk = [&](int nt) -> int {
        if constexpr (IsW13) {
            return (nt < HALF_NPW) ? (wn * HALF_NPW + nt)
                                   : ((HALF_BN / 8) + wn * HALF_NPW + (nt - HALF_NPW));
        } else {
            return wn * NPW + nt;
        }
    };

    for (int kt = 0; kt < n_tiles_k; ++kt) {
        if (kt + 1 < n_tiles_k) load_b((kt + 1) * BK);
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            uint32_t bv0[NPW], bv1[NPW], sb[NPW];
            #pragma unroll
            for (int nt = 0; nt < NPW; nt += 2) {
                int sub_t = lane >> 4;
                int half = (lane >> 3) & 1;
                int blk = (sub_t == 0) ? map_nt_blk(nt) : map_nt_blk(nt + 1);
                int br = blk * 8 + (lane & 7);
                int c4 = (half * 4) ^ (br & 4);
                ldmatrix_x4(bv0[nt], bv1[nt], bv0[nt + 1], bv1[nt + 1], &s_bq[ks][br][c4]);
            }
            #pragma unroll
            for (int nt = 0; nt < NPW; ++nt) {
                int brow = map_nt_blk(nt) * 8 + g;
                sb[nt] = (sub == 0) ? s_bs[brow][ks] : 0;
            }
            #pragma unroll
            for (int c = 0; c < GW; ++c) {
                const int gc = wm + c * MW;
                if (gc < nchunks) {
                    uint32_t av0, av1, av2, av3;
                    int r = lane & 15;
                    int ar = gc * 16 + r;
                    int c4 = ((lane >> 4) * 4) ^ (ar & 4);
                    ldmatrix_x4(av0, av1, av2, av3, &s_aq[ks][ar][c4]);
                    int arow0 = gc * 16 + g;
                    int arow1 = arow0 + 8;
                    uint32_t sa = (sub == 0) ? s_as[arow0][ks] : (sub == 1 ? s_as[arow1][ks] : 0);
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
            __syncthreads();
            issue_cp_a((kt + 1) * BK);
            store_b();
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    float w_reg[NPW][2];
    bool w_safe[NPW][2];
    #pragma unroll
    for (int nt = 0; nt < NPW; ++nt) {
        int col_base;
        if constexpr (IsW13) {
            int lnt = (nt < HALF_NPW) ? nt : (nt - HALF_NPW);
            col_base = (nt < HALF_NPW ? 0 : half_n) + cta_col + (wn * HALF_NPW + lnt) * 8;
        } else {
            col_base = cta_col + (wn * NPW + nt) * 8;
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int ccol = col_base + 2 * sub + j;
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
        const int64_t act0 = int64_t(s_act[gc * 16 + g]);
        const int64_t act1 = int64_t(s_act[gc * 16 + g + 8]);
        if constexpr (Count) {
            if (blockIdx.x == 0 && wn == 0) count_t2(stage, act0 >= 0, act1 >= 0);
        }
        const int64_t inv_row = sub == 0 ? act0 : sub == 1 ? act1 : -1;
        float a_val = inv_row >= 0 ? a[inv_row] : 1.f;
        float inv_f = inv_row >= 0 ? __fdiv_rn(1.f, a_val) : 0.f;
        float a0 = __shfl_sync(FULL, a_val, 0, 4);
        float a1 = __shfl_sync(FULL, a_val, 1, 4);
        float inv0_f = __shfl_sync(FULL, inv_f, 0, 4);
        float inv1_f = __shfl_sync(FULL, inv_f, 1, 4);
        bool a_safe = (a0 >= 1e-10f && a0 <= 1e10f) && (a1 >= 1e-10f && a1 <= 1e10f);

        if constexpr (IsW13) {
            if constexpr (T == 1) {
                int p0 = grp_start + gc * routes + g;
                int p1 = grp_start + gc * routes + g + 8;
                #pragma unroll
                for (int nt = 0; nt < HALF_NPW; ++nt) {
                    int out_col = cta_col + (wn * HALF_NPW + nt) * 8 + 2 * sub;
                    int unt = nt + HALF_NPW;
                    if (out_col + 1 < half_n) {
                        if (act0 >= 0) {
                            __nv_bfloat16 g0 = epilogue_t1_exact(d[c][nt][0], w_reg[nt][0], a0, inv0_f, a_safe && w_safe[nt][0]);
                            __nv_bfloat16 g1 = epilogue_t1_exact(d[c][nt][1], w_reg[nt][1], a0, inv0_f, a_safe && w_safe[nt][1]);
                            __nv_bfloat16 u0 = epilogue_t1_exact(d[c][unt][0], w_reg[unt][0], a0, inv0_f, a_safe && w_safe[unt][0]);
                            __nv_bfloat16 u1 = epilogue_t1_exact(d[c][unt][1], w_reg[unt][1], a0, inv0_f, a_safe && w_safe[unt][1]);
                            *reinterpret_cast<__nv_bfloat162*>(out + int64_t(p0) * half_n + out_col) =
                                __halves2bfloat162(silu_mul_bf16_exact(g0, u0), silu_mul_bf16_exact(g1, u1));
                        }
                        if (act1 >= 0) {
                            __nv_bfloat16 g0 = epilogue_t1_exact(d[c][nt][2], w_reg[nt][0], a1, inv1_f, a_safe && w_safe[nt][0]);
                            __nv_bfloat16 g1 = epilogue_t1_exact(d[c][nt][3], w_reg[nt][1], a1, inv1_f, a_safe && w_safe[nt][1]);
                            __nv_bfloat16 u0 = epilogue_t1_exact(d[c][unt][2], w_reg[unt][0], a1, inv1_f, a_safe && w_safe[unt][0]);
                            __nv_bfloat16 u1 = epilogue_t1_exact(d[c][unt][3], w_reg[unt][1], a1, inv1_f, a_safe && w_safe[unt][1]);
                            *reinterpret_cast<__nv_bfloat162*>(out + int64_t(p1) * half_n + out_col) =
                                __halves2bfloat162(silu_mul_bf16_exact(g0, u0), silu_mul_bf16_exact(g1, u1));
                        }
                    }
                }
            } else {
                if (g < routes && g < chunk_cnt) {
                    int p0 = grp_start + gc * routes + g;
                    #pragma unroll
                    for (int nt = 0; nt < HALF_NPW; ++nt) {
                        int out_col = cta_col + (wn * HALF_NPW + nt) * 8 + 2 * sub;
                        int unt = nt + HALF_NPW;
                        if (out_col + 1 < half_n) {
                            __nv_bfloat16 g0 = epilogue_t2_interval(d[c][nt][0], d[c][nt][2], w_reg[nt][0], a0, a1, inv0_f, inv1_f, act0 >= 0, act1 >= 0, a_safe && w_safe[nt][0]);
                            __nv_bfloat16 g1 = epilogue_t2_interval(d[c][nt][1], d[c][nt][3], w_reg[nt][1], a0, a1, inv0_f, inv1_f, act0 >= 0, act1 >= 0, a_safe && w_safe[nt][1]);
                            __nv_bfloat16 u0 = epilogue_t2_interval(d[c][unt][0], d[c][unt][2], w_reg[unt][0], a0, a1, inv0_f, inv1_f, act0 >= 0, act1 >= 0, a_safe && w_safe[unt][0]);
                            __nv_bfloat16 u1 = epilogue_t2_interval(d[c][unt][1], d[c][unt][3], w_reg[unt][1], a0, a1, inv0_f, inv1_f, act0 >= 0, act1 >= 0, a_safe && w_safe[unt][1]);
                            *reinterpret_cast<__nv_bfloat162*>(out + int64_t(p0) * half_n + out_col) =
                                __halves2bfloat162(silu_mul_bf16_exact(g0, u0), silu_mul_bf16_exact(g1, u1));
                        }
                    }
                }
            }
        } else {
            if constexpr (T == 1) {
                int p0 = grp_start + gc * routes + g;
                int p1 = grp_start + gc * routes + g + 8;
                #pragma unroll
                for (int nt = 0; nt < NPW; ++nt) {
                    int ccol = cta_col + (wn * NPW + nt) * 8 + 2 * sub;
                    if (ccol + 1 < n) {
                        if (act0 >= 0) {
                            __nv_bfloat16 b0 = epilogue_t1_exact(d[c][nt][0], w_reg[nt][0], a0, inv0_f, a_safe && w_safe[nt][0]);
                            __nv_bfloat16 b1 = epilogue_t1_exact(d[c][nt][1], w_reg[nt][1], a0, inv0_f, a_safe && w_safe[nt][1]);
                            *reinterpret_cast<__nv_bfloat162*>(out + int64_t(p0) * n + ccol) = __halves2bfloat162(b0, b1);
                        }
                        if (act1 >= 0) {
                            __nv_bfloat16 b0 = epilogue_t1_exact(d[c][nt][2], w_reg[nt][0], a1, inv1_f, a_safe && w_safe[nt][0]);
                            __nv_bfloat16 b1 = epilogue_t1_exact(d[c][nt][3], w_reg[nt][1], a1, inv1_f, a_safe && w_safe[nt][1]);
                            *reinterpret_cast<__nv_bfloat162*>(out + int64_t(p1) * n + ccol) = __halves2bfloat162(b0, b1);
                        }
                    }
                }
            } else {
                if (g < routes && g < chunk_cnt) {
                    int p0 = grp_start + gc * routes + g;
                    #pragma unroll
                    for (int nt = 0; nt < NPW; ++nt) {
                        int ccol = cta_col + (wn * NPW + nt) * 8 + 2 * sub;
                        if (ccol + 1 < n) {
                            __nv_bfloat16 b0 = epilogue_t2_interval(d[c][nt][0], d[c][nt][2], w_reg[nt][0], a0, a1, inv0_f, inv1_f, act0 >= 0, act1 >= 0, a_safe && w_safe[nt][0]);
                            __nv_bfloat16 b1 = epilogue_t2_interval(d[c][nt][1], d[c][nt][3], w_reg[nt][1], a0, a1, inv0_f, inv1_f, act0 >= 0, act1 >= 0, a_safe && w_safe[nt][1]);
                            *reinterpret_cast<__nv_bfloat162*>(out + int64_t(p0) * n + ccol) = __halves2bfloat162(b0, b1);
                        }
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

template<typename WeightT>
__global__ void reduce_topk_inv_vec8(const __nv_bfloat16 *route_out, const int32_t *inv_routes,
                                     const WeightT *topk_weights, const bool *is_padding,
                                     __nv_bfloat16 *out, int64_t *call_counter,
                                     int m, int top_k, int k, int terms) {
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
    const int col8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (token >= m || col8 >= k) return;
    if (is_padding && is_padding[token]) {
        *reinterpret_cast<uint4*>(out + int64_t(token) * k + col8) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int64_t base_r = int64_t(token) * top_k;
    for (int s = 0; s < top_k; ++s) {
        const int64_t ridx = base_r + s;
        const int32_t pos = inv_routes[ridx];
        if (pos < 0) continue;
        float w;
        if constexpr (std::is_same_v<WeightT, __nv_bfloat16>) {
            w = __bfloat162float(topk_weights[ridx]);
        } else {
            w = topk_weights[ridx];
        }
        uint4 rv = *reinterpret_cast<const uint4*>(route_out + int64_t(pos) * k + col8);
        const __nv_bfloat162 *rb = reinterpret_cast<const __nv_bfloat162*>(&rv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 rf = __bfloat1622float2(rb[j]);
            acc[2 * j] = __fadd_rn(acc[2 * j], __fmul_rn(w, rf.x));
            acc[2 * j + 1] = __fadd_rn(acc[2 * j + 1], __fmul_rn(w, rf.y));
        }
    }
    uint4 ov;
    __nv_bfloat162 *ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        ob[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
    }
    *reinterpret_cast<uint4*>(out + int64_t(token) * k + col8) = ov;
}

template<bool IsW13>
void launch_routed_proj(
    const uint8_t *q, const uint8_t *sf, const float *a,
    const uint8_t *wq, const uint8_t *ws, const float *wg,
    const int32_t *m1_ids, const int32_t *ge_ptr, const int32_t *gs_ptr,
    const int32_t *gc_ptr, const int32_t *sr_ptr, const int32_t *ng_ptr,
    __nv_bfloat16 *out, int act_rows, int top_k, int n, int k, int experts,
    int64_t wg_expert_stride, int64_t wg_row_stride,
    int groups, int terms, bool fast_m1, bool bulk, bool use_grouped, bool use_grouped_bk256,
    unsigned long long *stage, cudaStream_t stream) {
    const int grid_y = 1 + (groups - 1) / 65535;
    const int grid_z = 1 + (groups - 1) / grid_y;
    const dim3 grid(use_grouped ? n / 64 : (n + 7) / 8, grid_y, grid_z);
    if (use_grouped_bk256) {
        if (terms == 1) {
            routed_proj_grouped_bk256<1, IsW13><<<grid, 256, 0, stream>>>(
                q, sf, a, wq, ws, wg, ge_ptr, gs_ptr, gc_ptr, sr_ptr, ng_ptr,
                out, act_rows, top_k, n, k, wg_expert_stride, wg_row_stride, stage);
        } else {
            auto kernel = stage ? routed_proj_grouped_bk256<2, IsW13, true> : routed_proj_grouped_bk256<2, IsW13>;
            kernel<<<grid, 256, 0, stream>>>(
                q, sf, a, wq, ws, wg, ge_ptr, gs_ptr, gc_ptr, sr_ptr, ng_ptr,
                out, act_rows, top_k, n, k, wg_expert_stride, wg_row_stride, stage);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
    if (use_grouped) {
        if (terms == 1) {
            routed_proj_grouped<1, IsW13><<<grid, 256, 0, stream>>>(
                q, sf, a, wq, ws, wg, ge_ptr, gs_ptr, gc_ptr, sr_ptr, ng_ptr,
                out, act_rows, top_k, n, k, wg_expert_stride, wg_row_stride, stage);
        } else {
            auto kernel = stage ? routed_proj_grouped<2, IsW13, true> : routed_proj_grouped<2, IsW13>;
            kernel<<<grid, 256, 0, stream>>>(
                q, sf, a, wq, ws, wg, ge_ptr, gs_ptr, gc_ptr, sr_ptr, ng_ptr,
                out, act_rows, top_k, n, k, wg_expert_stride, wg_row_stride, stage);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
    auto run = [&](auto kernel) {
        kernel<<<grid, 32, 0, stream>>>(
            q, sf, a, wq, ws, wg, m1_ids, ge_ptr, gs_ptr, gc_ptr, sr_ptr, ng_ptr,
            out, act_rows, top_k, n, k, experts, wg_expert_stride, wg_row_stride, stage);
    };
    if (fast_m1) {
        if (terms == 1) run(routed_proj<1, true, true, IsW13>);
        else run(stage ? routed_proj<2, true, true, IsW13, true> : routed_proj<2, true, true, IsW13>);
    } else if (terms == 1) {
        if (bulk) run(routed_proj<1, false, true, IsW13>);
        else run(routed_proj<1, false, false, IsW13>);
    } else if (terms == 2) {
        if (bulk) run(stage ? routed_proj<2, false, true, IsW13, true> : routed_proj<2, false, true, IsW13>);
        else run(stage ? routed_proj<2, false, false, IsW13, true> : routed_proj<2, false, false, IsW13>);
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
                      int64_t terms, at::Tensor is_padding, at::Tensor call_counter,
                      std::optional<at::Tensor> stage_counter) {
    TORCH_CHECK(!x.is_neg() && x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() &&
                x.dim() == 2 && x.numel() && x.size(1) % 64 == 0,
                "x must be contiguous 2-D CUDA BF16 with K % 64 == 0");
    TORCH_CHECK(terms >= 1 && terms <= 4, "invalid num_terms");
    const int64_t m = x.size(0), k = x.size(1);
    TORCH_CHECK(m <= 65535, "m must be <= 65535");
    TORCH_CHECK(!topk_ids.is_neg() && topk_ids.device() == x.device() && topk_ids.is_contiguous() &&
                topk_ids.dim() == 2 && topk_ids.size(0) == m && topk_ids.size(1) >= 1 &&
                (topk_ids.scalar_type() == at::kInt || topk_ids.scalar_type() == at::kLong),
                "topk_ids must be contiguous CUDA int32/int64 of shape [M, top_k]");
    const int64_t top_k = topk_ids.size(1);
    TORCH_CHECK(top_k <= 65535, "top_k exceeds CUDA grid.z limit");
    TORCH_CHECK(m * top_k <= INT_MAX, "M * top_k exceeds INT_MAX");
    TORCH_CHECK(!topk_weights.is_neg() && topk_weights.device() == x.device() && topk_weights.is_contiguous() &&
                topk_weights.sizes() == topk_ids.sizes() &&
                (topk_weights.scalar_type() == at::kFloat || topk_weights.scalar_type() == at::kBFloat16),
                "topk_weights must be contiguous CUDA float32/bf16 matching topk_ids shape");
    const bool *pad_ptr = nullptr;
    if (is_padding.defined() && is_padding.numel() > 0) {
        TORCH_CHECK(!is_padding.is_neg() && is_padding.device() == x.device() && is_padding.is_contiguous() &&
                    is_padding.scalar_type() == at::kBool && is_padding.dim() == 1 &&
                    is_padding.size(0) == m,
                    "is_padding must be contiguous CUDA bool of shape [M]");
        pad_ptr = is_padding.data_ptr<bool>();
    }
    int64_t *counter_ptr = nullptr;
    if (call_counter.defined() && call_counter.numel() > 0) {
        TORCH_CHECK(!call_counter.is_neg() && call_counter.device() == x.device() && call_counter.is_contiguous() &&
                    call_counter.scalar_type() == at::kLong && call_counter.dim() == 1 &&
                    call_counter.size(0) == 4,
                    "call_counter must be contiguous CUDA int64 of shape [4]");
        counter_ptr = call_counter.data_ptr<int64_t>();
    }
    unsigned long long *stage = nullptr;
    if (stage_counter) {
        const auto &c = *stage_counter;
        TORCH_CHECK(terms == 2 && c.device() == x.device() && c.scalar_type() == at::kLong &&
                    !c.is_neg() && c.is_contiguous() && c.sizes() == at::IntArrayRef({4}),
                    "stage_counter requires T2 and contiguous CUDA int64[4] on the x device");
        stage = reinterpret_cast<unsigned long long *>(c.data_ptr<int64_t>());
    }
    auto byte_plane = [&](const at::Tensor &p, const char *name) {
        TORCH_CHECK(!p.is_neg() && p.device() == x.device() && p.is_contiguous() && p.scalar_type() == at::kByte &&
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
    TORCH_CHECK(!w13_wg.is_neg() && w13_wg.device() == x.device() && w13_wg.scalar_type() == at::kFloat &&
                w13_wg.sizes() == at::IntArrayRef({experts, 2 * n}), "w13 global scale mismatch");
    TORCH_CHECK(w2_q.sizes() == at::IntArrayRef({experts, k, n / 2}) &&
                w2_sf.sizes() == at::IntArrayRef({experts, k, n / 16}), "w2 shape mismatch");
    TORCH_CHECK(!w2_wg.is_neg() && w2_wg.device() == x.device() && w2_wg.scalar_type() == at::kFloat &&
                w2_wg.sizes() == at::IntArrayRef({experts, k}), "w2 global scale mismatch");

    c10::cuda::CUDAGuard guard(x.device());
    checked_width<false>(k, x.get_device());
    TORCH_CHECK(2 * n <= INT_MAX, "w13 doubled N exceeds INT_MAX");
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
    // Static CUDA-graph-safe dispatch to multi-chunk weight-reusing prefill kernels:
    // BK=256 fused-SwiGLU beats 1-chunk decode starting at expected occupancy >= capacity(T)/2
    // (e.g. M >= 32 for T=2 and M >= 64 for T=1 on LFM E=32, k=4); the BK=128 fallback requires
    // expected occupancy > capacity(T)/2 (e.g. M > 32 for T=2 and M > 64 for T=1).
    const bool grouped_geom =
        (terms <= 2) && (k % 128 == 0) && (n % 128 == 0) &&
        ((uintptr_t(w13_q.data_ptr()) | uintptr_t(w2_q.data_ptr())) % 16 == 0);
    const bool bk256_geom =
        grouped_geom && (k % 256 == 0) && (n % 256 == 0) &&
        ((uintptr_t(w13_sf.data_ptr()) | uintptr_t(w2_sf.data_ptr())) % 16 == 0) &&
        (int64_t(terms) * int64_t(total_routes) <= INT_MAX);
    const bool use_grouped_bk256 = !fast_m1 && bk256_geom &&
        (int64_t(2) * total_routes >= experts * chunk_cap);
    const bool use_grouped = use_grouped_bk256 ||
        (!fast_m1 && grouped_geom && (int64_t(2) * total_routes > experts * chunk_cap));

    const int group_cap = use_grouped ? (GROUP_CHUNKS * chunk_cap) : chunk_cap;
    const int64_t active_cap = std::min<int64_t>(experts, total_routes);
    const int64_t max_groups = active_cap + (total_routes - active_cap) / group_cap;
    if (use_grouped_bk256) checked_width<false>(n, x.get_device());
    else checked_width<true>(n, x.get_device());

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
                           pad_ptr, active_m1_ptr, nullptr, int(m), 1, int(k), int(terms), stream);

    // 2. Build expert-sorted group worklist when M > 1 (or non-fast-M1 path)
    at::Tensor group_expert, group_start, group_count, sorted_routes, inv_routes, num_groups_and_active;
    const int32_t *ge_ptr = nullptr, *gs_ptr = nullptr, *gc_ptr = nullptr;
    const int32_t *sr_ptr = nullptr, *ir_ptr = nullptr, *ng_ptr = active_m1_ptr, *na_ptr = nullptr;
    if (!fast_m1) {
        auto i32 = x.options().dtype(at::kInt);
        group_expert = at::empty({max_groups}, i32);
        group_start = at::empty({max_groups}, i32);
        group_count = at::empty({max_groups}, i32);
        sorted_routes = at::empty({total_routes}, i32);
        num_groups_and_active = at::empty({2}, i32);
        int32_t *ir_mut = nullptr;
        if (use_grouped_bk256) {
            inv_routes = at::empty({total_routes}, i32);
            ir_mut = inv_routes.data_ptr<int32_t>();
            ir_ptr = ir_mut;
        }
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
                ir_mut, num_groups_and_active.data_ptr<int32_t>(),
                total_routes, int(top_k), int(experts), group_cap);
        } else {
            build_group_worklist<int64_t><<<1, THREADS, smem_bytes, stream>>>(
                topk_ids.data_ptr<int64_t>(), pad_ptr,
                group_expert.data_ptr<int32_t>(), group_start.data_ptr<int32_t>(),
                group_count.data_ptr<int32_t>(), sorted_routes.data_ptr<int32_t>(),
                ir_mut, num_groups_and_active.data_ptr<int32_t>(),
                total_routes, int(top_k), int(experts), group_cap);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 3. Single-stream GPU-routed w13 projection -> expert-sorted w13_out:
    //    [R, N] BF16 when BK=256 fuses SwiGLU in registers; [R, 2*N] BF16 otherwise.
    auto w13_out = at::empty({total_routes, use_grouped_bk256 ? n : (2 * n)}, x.options().dtype(at::kBFloat16));
    const int groups = fast_m1 ? int(top_k) : int(max_groups);
    const int32_t *m1_ids = fast_m1 ? topk_ids.data_ptr<int32_t>() : nullptr;
    launch_routed_proj<true>(
        qx.data_ptr<uint8_t>(), sfx.data_ptr<uint8_t>(), ax.data_ptr<float>(),
        w13_q.data_ptr<uint8_t>(), w13_sf.data_ptr<uint8_t>(), w13_wg.data_ptr<float>(),
        m1_ids, ge_ptr, gs_ptr, gc_ptr, sr_ptr, ng_ptr,
        reinterpret_cast<__nv_bfloat16*>(w13_out.data_ptr()),
        int(m), int(top_k), int(2 * n), int(k), int(experts),
        w13_wg.stride(0), w13_wg.stride(1), groups, int(terms), fast_m1, b13,
        use_grouped, use_grouped_bk256, stage, stream);

    // 4. Batched quantization of active intermediate rows -> [T, R, N/2]
    //    (SwiGLU is already fused inside w13 on the BK=256 path; fused here otherwise.)
    auto qi = at::empty({terms, total_routes, n / 2}, qx.options());
    auto sfi = at::empty({terms, total_routes, n / 16}, qx.options());
    auto ai = at::empty({terms, total_routes}, ax.options());
    if (use_grouped_bk256) {
        launch_quantize<false>(reinterpret_cast<const __nv_bfloat16*>(w13_out.data_ptr()),
                               qi.data_ptr<uint8_t>(), sfi.data_ptr<uint8_t>(), ai.data_ptr<float>(),
                               nullptr, nullptr, na_ptr,
                               total_routes, int(top_k), int(n), int(terms), stream);
    } else {
        launch_quantize<true>(reinterpret_cast<const __nv_bfloat16*>(w13_out.data_ptr()),
                              qi.data_ptr<uint8_t>(), sfi.data_ptr<uint8_t>(), ai.data_ptr<float>(),
                              fast_m1 ? pad_ptr : nullptr, nullptr, na_ptr,
                              total_routes, int(top_k), int(n), int(terms), stream);
    }

    // 5. Single-stream GPU-routed w2 projection -> route_out [R, K] BF16
    //    (expert-sorted contiguous on BK=256 path; slot-indexed otherwise.)
    auto route_out = at::empty({total_routes, k}, x.options().dtype(at::kBFloat16));
    launch_routed_proj<false>(
        qi.data_ptr<uint8_t>(), sfi.data_ptr<uint8_t>(), ai.data_ptr<float>(),
        w2_q.data_ptr<uint8_t>(), w2_sf.data_ptr<uint8_t>(), w2_wg.data_ptr<float>(),
        m1_ids, ge_ptr, gs_ptr, gc_ptr, sr_ptr, ng_ptr,
        reinterpret_cast<__nv_bfloat16*>(route_out.data_ptr()),
        total_routes, int(top_k), int(k), int(n), int(experts),
        w2_wg.stride(0), w2_wg.stride(1), groups, int(terms), fast_m1, b2,
        use_grouped, use_grouped_bk256, stage ? stage + 2 : nullptr, stream);

    // 6. Deterministic FP32 top-k weighted reduction + optional GPU attestation counter -> out [M, K] BF16
    auto out = at::empty({m, k}, x.options().dtype(at::kBFloat16));
    if (use_grouped_bk256) {
        const int vecs = int(k / 8);
        const int threads = std::min(256, vecs);
        dim3 grid((vecs + threads - 1) / threads, int(m));
        if (topk_weights.scalar_type() == at::kFloat) {
            reduce_topk_inv_vec8<float><<<grid, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(route_out.data_ptr()), ir_ptr,
                topk_weights.data_ptr<float>(), pad_ptr,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                counter_ptr, int(m), int(top_k), int(k), int(terms));
        } else {
            reduce_topk_inv_vec8<__nv_bfloat16><<<grid, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(route_out.data_ptr()), ir_ptr,
                reinterpret_cast<const __nv_bfloat16*>(topk_weights.data_ptr()), pad_ptr,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                counter_ptr, int(m), int(top_k), int(k), int(terms));
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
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
    using pybind11::arg;
    m.def("routed_moe", &routed_moe, arg("x"), arg("topk_ids"), arg("topk_weights"),
          arg("w13_q"), arg("w13_sf"), arg("w13_wg"), arg("w2_q"), arg("w2_sf"), arg("w2_wg"),
          arg("num_terms"), arg("is_padding"), arg("call_counter"), arg("stage_counter") = pybind11::none());
}
