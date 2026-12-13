// One launch writes every term's E2M1 codes, UE4M3 group scales and FP32
// row multiplier. Wide rows recompute residuals from the previous terms.
// ``multi_term_nvfp4.cu`` (built with --fmad=false) and the
// E2M1 family of ``routed_fused_window.cu`` (built without it) include it, so
// every product that feeds a division or a subtraction is an explicit
// round-to-nearest intrinsic: no build can contract it into an FFMA.
// The SwiGLU instantiations call expf, whose code follows the build's --fmad;
// only the --fmad=false library instantiates them.
#pragma once
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cfloat>
#include <climits>
#include <cstdint>
#include <type_traits>

namespace tessera::nvfp4_quant {
constexpr unsigned FULL = 0xffffffff;
constexpr int THREADS = 256;
template<int V> using N = std::integral_constant<int, V>;

template<int Width>
__device__ __forceinline__ float max_lanes(float v) {
    #pragma unroll
    for (int shift = Width / 2; shift; shift /= 2)
        v = fmaxf(v, __shfl_xor_sync(FULL, v, shift, Width));
    return v;
}

__device__ __forceinline__ uint8_t encode(float v, float s, float a) {
    return __nv_cvt_float_to_fp4(s ? __fdiv_rn(__fmul_rn(v, a), s) : 0.f, __NV_E2M1, cudaRoundNearest);
}

__device__ __forceinline__ float decode(uint8_t code, float s, float a) {
    __nv_fp4_e2m1 val;
    val.__x = code;
    return fmaxf(-FLT_MAX, fminf(FLT_MAX, __fdiv_rn(__fmul_rn(float(val), s), a)));
}

// -89 is the first BF16 gate for which expf(-g) overflows.
__device__ __forceinline__ __nv_bfloat16 swiglu_bf16(float g, float u) {
    if (g >= 18.f) return __float2bfloat16_rn(__fmul_rn(g, u));
    if (g <= -89.f && isfinite(g)) {
        if (g < -186.f) return __float2bfloat16_rn(__fmul_rn(-0.f, u));
        float e = expf(__fmul_rn(g, 0.25f));
        float p = __fmul_rn(__fmul_rn(__fmul_rn(__fmul_rn(u, e), e), e), __fmul_rn(e, g));
        float ap = fabsf(p);
        if (ap < 0x1p-135f) return __float2bfloat16_rn(__fmul_rn(-0.f, u));
        int low16 = int(__float_as_uint(p) & 0xffffu);
        if (ap >= 0x1p-126f && abs(low16 - 0x8000) > 128) return __float2bfloat16_rn(p);
        const double ed = exp(double(g));
        return __double2bfloat16((double(g) * u) * ed / (1.0 + ed));
    }
    return __float2bfloat16_rn(__fmul_rn(__fdiv_rn(g, 1.f + expf(-g)), u));
}

inline int checked_width(int64_t k) {
    TORCH_CHECK(k > 0 && k <= INT_MAX, "K must fit positive int32");
    return int(k);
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
            lo[j] = __bfloat162float(swiglu_bf16(gf.x, uf.x));
            hi[j] = __bfloat162float(swiglu_bf16(gf.y, uf.y));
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
            __nv_fp8_e4m3 scale(__fmul_rn(__fdiv_rn(group, 6.f), a));
            float s = float(scale);
            if (lane % 8 == 0) sf[index / 8] = scale.__x;
            float2 v = s ? make_float2(__fdiv_rn(__fmul_rn(lo[j], a), s), __fdiv_rn(__fmul_rn(hi[j], a), s)) : make_float2(0, 0);
            uint8_t bits = __nv_cvt_float2_to_fp4x2(v, __NV_E2M1, cudaRoundNearest);
            uint8_t l = bits & 15, h = bits >> 4;
            q[index] = bits;
            if (term + 1 < terms) {
                float magnitude = decode(lane % 8, s, a);
                float low = __shfl_sync(FULL, magnitude, l & 7, 8);
                float high = __shfl_sync(FULL, magnitude, h & 7, 8);
                lo[j] = __fsub_rn(lo[j], l & 8 ? -low : low);
                hi[j] = __fsub_rn(hi[j], h & 8 ? -high : high);
                peak = fmaxf(peak, fmaxf(fabsf(lo[j]), fabsf(hi[j])));
            }
        }
    }
}

// A Resident row keeps its residual in dynamic shared memory.  A row too wide for it
// recomputes each term's residual from x and the codes, scales and multipliers already
// written, with the same left-to-right __fsub_rn chain, so both write the same bits.
template<bool SwiGLU = false, bool Resident = true>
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
            for (int64_t i = 2 * lane; i < k; i += 2 * THREADS) {
                if (lane % 8 == 0) sf[index * (k / 16) + i / 16] = 0;
                q[index * (k / 2) + i / 2] = 0;
            }
        }
        return;
    }
    if (active_m1 && row == 0 && lane == 0) active_m1[0] = 1;
    auto load = [&](int64_t i) {
        if constexpr (SwiGLU) {
            int64_t g_idx = int64_t(row) * (int64_t(2) * k) + i;
            float g = __bfloat162float(x[g_idx]);
            float u = __bfloat162float(x[g_idx + k]);
            return __bfloat162float(swiglu_bf16(g, u));
        } else {
            return __bfloat162float(x[int64_t(row) * k + i]);
        }
    };
    float peak = 0;
    for (int64_t i = lane; i < k; i += THREADS) {
        float v = load(i);
        CUDA_KERNEL_ASSERT(isfinite(v) && "x must be finite");
        if constexpr (Resident) residual[i] = v;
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
        for (int64_t i = 2 * lane; i < k; i += 2 * THREADS) {
            float lo, hi;
            if constexpr (Resident) {
                lo = residual[i];
                hi = residual[i + 1];
            } else {
                lo = load(i);
                hi = load(i + 1);
                for (int u = 0; u < term; ++u) {
                    const int64_t prior = int64_t(u) * rows + row;
                    __nv_fp8_e4m3 scale;
                    scale.__x = sf[prior * (k / 16) + i / 16];
                    const float s = float(scale), b = globals[prior];
                    const uint8_t bits = q[prior * (k / 2) + i / 2];
                    lo = __fsub_rn(lo, decode(bits & 15, s, b));
                    hi = __fsub_rn(hi, decode(bits >> 4, s, b));
                }
            }
            float group = max_lanes<8>(fmaxf(fabsf(lo), fabsf(hi)));
            __nv_fp8_e4m3 scale(__fmul_rn(__fdiv_rn(group, 6.f), a));
            if (lane % 8 == 0) sf[index * (k / 16) + i / 16] = scale.__x;
            float s = float(scale);
            uint8_t a0 = encode(lo, s, a), a1 = encode(hi, s, a);
            q[index * (k / 2) + i / 2] = a0 | (a1 << 4);
            if (term + 1 < terms) {
                lo = __fsub_rn(lo, decode(a0, s, a));
                hi = __fsub_rn(hi, decode(a1, s, a));
                if constexpr (Resident) {
                    residual[i] = lo;
                    residual[i + 1] = hi;
                }
                peak = fmaxf(peak, fmaxf(fabsf(lo), fabsf(hi)));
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
        __nv_fp8_e4m3 scale(__fmul_rn(__fdiv_rn(group, 6.f), a));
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
                v[2 * j] = __fsub_rn(v[2 * j], (l & 8) ? -low : low);
                v[2 * j + 1] = __fsub_rn(v[2 * j + 1], (h & 8) ? -high : high);
                peak = fmaxf(peak, fmaxf(fabsf(v[2 * j]), fabsf(v[2 * j + 1])));
            }
        }
    }
}

template<bool SwiGLU = false>
void launch_quantize(const __nv_bfloat16 *input, uint8_t *q, uint8_t *sf, float *a,
                     const bool *is_padding, int32_t *active_m1, const int32_t *num_active,
                     int rows, int row_div, int k, int terms, int device, cudaStream_t stream) {
    const bool vec2 = SwiGLU || (uintptr_t(input) % alignof(__nv_bfloat162) == 0);
    const bool vec8_ok = !SwiGLU && (rows > 32) && (uintptr_t(input) % 16 == 0);
    auto run_pairs = [&](auto width, auto lanes) {
        constexpr int K = decltype(width)::value, Lanes = decltype(lanes)::value;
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
    auto run_vec8 = [&](auto width) {
        constexpr int K = decltype(width)::value;
        quantize_vec8<K><<<rows, K / 8, 0, stream>>>(
            input, q, sf, a, is_padding, active_m1, num_active, rows, row_div, terms);
    };
    if (k == 1024) {
        if (rows <= 32) run_pairs(N<1024>{}, N<512>{});
        else if (vec8_ok) run_vec8(N<1024>{});
        else run_pairs(N<1024>{}, N<256>{});
    } else if (k == 1792) {
        if (rows <= 32) run_pairs(N<1792>{}, N<896>{});
        else if (vec8_ok) run_vec8(N<1792>{});
        else run_pairs(N<1792>{}, N<224>{});
    } else if (k == 2048) {
        if (rows <= 32) run_pairs(N<2048>{}, N<1024>{});
        else if (vec8_ok) run_vec8(N<2048>{});
        else run_pairs(N<2048>{}, N<256>{});
    } else if (k == 4096) {
        if (rows <= 32) run_pairs(N<4096>{}, N<1024>{});
        else if (vec8_ok) run_vec8(N<4096>{});
        else run_pairs(N<4096>{}, N<256>{});
    } else if (k == 7168) {
        if (rows <= 32) run_pairs(N<7168>{}, N<896>{});
        else if (vec8_ok) run_vec8(N<7168>{});
        else run_pairs(N<7168>{}, N<448>{});
    } else {
        int max_shared = 0;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
        cudaFuncAttributes attr;
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, quantize_row<SwiGLU>));
        if (int64_t(k) > int64_t(max_shared - attr.sharedSizeBytes) / int64_t(sizeof(float))) {
            quantize_row<SwiGLU, false><<<rows, THREADS, 0, stream>>>(
                input, q, sf, a, is_padding, active_m1, num_active, rows, row_div, k, terms);
        } else {
            if (k * sizeof(float) > attr.maxDynamicSharedSizeBytes)
                C10_CUDA_CHECK(cudaFuncSetAttribute(quantize_row<SwiGLU>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                    max_shared - attr.sharedSizeBytes));
            quantize_row<SwiGLU><<<rows, THREADS, k * sizeof(float), stream>>>(
                input, q, sf, a, is_padding, active_m1, num_active, rows, row_div, k, terms);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace tessera::nvfp4_quant
