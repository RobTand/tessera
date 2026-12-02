#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cfloat>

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
    return __nv_cvt_float_to_fp4(s ? __fdiv_rn(v*a, s) : 0.f, __NV_E2M1, cudaRoundNearest);
}

__device__ float decode(uint8_t code, float s, float a) {
    __nv_fp4_e2m1 val;
    val.__x = code;
    return fmaxf(-FLT_MAX, fminf(FLT_MAX, __fdiv_rn(float(val)*s, a)));
}

template<int K>
__global__ void quantize_pairs(const __nv_bfloat16 *x, uint8_t *q, uint8_t *sf,
                               float *globals, int rows, int terms) {
    constexpr int lanes = K == 1024 ? 512 : 1024, pairs = K/(2*lanes);
    const int lane = threadIdx.x;
    float lo[pairs], hi[pairs], peak = 0;
    #pragma unroll
    for (int j = 0; j < pairs; ++j) {
        int64_t i = int64_t(blockIdx.x)*K + 2*(j*lanes+lane);
        lo[j] = __bfloat162float(x[i]);
        hi[j] = __bfloat162float(x[i+1]);
        CUDA_KERNEL_ASSERT(isfinite(lo[j]) && isfinite(hi[j]) && "x must be finite");
        peak = fmaxf(peak, fmaxf(fabsf(lo[j]), fabsf(hi[j])));
    }
    __shared__ float maxima[lanes/32];
    for (int term = 0; term < terms; ++term) {
        float warp_peak = max_lanes<32>(peak);
        if (lane%32 == 0) maxima[lane/32] = warp_peak;
        __syncthreads();
        float row_peak = max_lanes<32>(lane%32 < lanes/32 ? maxima[lane%32] : 0.f);
        __syncthreads();
        float a = __fdiv_rn(row_peak, 2688.f) == 0 ? 1.f : fminf(FLT_MAX, __fdiv_rn(2688.f, row_peak));
        int64_t row = int64_t(term)*rows+blockIdx.x;
        if (lane == 0) globals[row] = a;
        peak = 0;
        #pragma unroll
        for (int j = 0; j < pairs; ++j) {
            int64_t index = row*(K/2) + j*lanes + lane;
            float group = max_lanes<8>(fmaxf(fabsf(lo[j]), fabsf(hi[j])));
            __nv_fp8_e4m3 scale(__fdiv_rn(group,6.f)*a);
            float s = float(scale);
            if (lane%8 == 0) sf[index/8] = scale.__x;
            float2 v = s ? make_float2(__fdiv_rn(lo[j]*a, s), __fdiv_rn(hi[j]*a, s)) : make_float2(0, 0);
            uint8_t bits = __nv_cvt_float2_to_fp4x2(v, __NV_E2M1, cudaRoundNearest);
            uint8_t l = bits & 15, h = bits >> 4;
            q[index] = bits;
            if (term+1 < terms) {
                float magnitude = decode(lane%8, s, a);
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
                             float *globals, int rows, int k, int terms) {
    extern __shared__ float residual[];
    __shared__ float maxima[THREADS/32];
    const int lane = threadIdx.x, row = blockIdx.x;
    float peak = 0;
    for (int i = lane; i < k; i += THREADS) {
        const float v = __bfloat162float(x[int64_t(row)*k + i]);
        CUDA_KERNEL_ASSERT(isfinite(v) && "x must be finite");
        residual[i] = v;
        peak = fmaxf(peak, fabsf(v));
    }
    __syncthreads();
    for (int term = 0; term < terms; ++term) {
        peak = max_lanes<32>(peak);
        if (lane % 32 == 0) maxima[lane/32] = peak;
        __syncthreads();
        if (lane < 32) {
            peak = max_lanes<32>(lane < THREADS/32 ? maxima[lane] : 0.f);
            if (lane == 0)
                maxima[0] = __fdiv_rn(peak, 2688.f) == 0 ? 1.f : fminf(FLT_MAX, __fdiv_rn(2688.f, peak));
        }
        __syncthreads();
        float a = maxima[0];
        peak = 0;
        const int64_t index = int64_t(term)*rows + row;
        if (lane == 0) globals[index] = a;
        for (int i = 2*lane; i < k; i += 2*THREADS) {
            float lo = residual[i], hi = residual[i+1];
            float group = max_lanes<8>(fmaxf(fabsf(lo), fabsf(hi)));
            __nv_fp8_e4m3 scale(__fdiv_rn(group, 6.f) * a);
            if (lane % 8 == 0) sf[index*(k/16) + i/16] = scale.__x;
            float s = float(scale);
            uint8_t a0 = encode(lo, s, a), a1 = encode(hi, s, a);
            q[index*(k/2) + i/2] = a0 | (a1 << 4);
            if (term+1 < terms) {
                residual[i] = lo - decode(a0, s, a);
                residual[i+1] = hi - decode(a1, s, a);
                peak = fmaxf(peak, fmaxf(fabsf(residual[i]), fabsf(residual[i+1])));
            }
        }
        __syncthreads();
    }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> quantize(at::Tensor x, int64_t terms) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
                "x must be contiguous CUDA BF16");
    TORCH_CHECK(x.dim() == 2 && x.numel() && x.size(1)%64 == 0 && x.size(0) <= INT_MAX &&
                terms >= 1 && terms <= 4, "invalid x shape or num_terms");
    c10::cuda::CUDAGuard guard(x.device());
    int max_shared = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, x.get_device()));
    cudaFuncAttributes attr;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, quantize_row));
    TORCH_CHECK(x.size(1) <= (max_shared - attr.sharedSizeBytes)/sizeof(float),
                "K exceeds the on-chip residual capacity on this device");
    const int rows = x.size(0), k = x.size(1);
    if (k*sizeof(float) > attr.maxDynamicSharedSizeBytes)
        C10_CUDA_CHECK(cudaFuncSetAttribute(quantize_row, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            max_shared - attr.sharedSizeBytes));
    auto q = at::empty({terms, rows, k/2}, x.options().dtype(at::kByte));
    auto sf = at::empty({terms, rows, k/16}, q.options());
    auto a = at::empty({terms, rows}, x.options().dtype(at::kFloat));
    auto stream = c10::cuda::getCurrentCUDAStream();
    auto input = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    if (k == 1024 || k == 4096) {
        auto kernel = k == 1024 ? quantize_pairs<1024> : quantize_pairs<4096>;
        kernel<<<rows, k == 1024 ? 512 : 1024, 0, stream>>>(input, q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(),
                                          a.data_ptr<float>(), rows, terms);
    } else {
        quantize_row<<<rows, THREADS, k*sizeof(float), stream>>>(input, q.data_ptr<uint8_t>(),
            sf.data_ptr<uint8_t>(), a.data_ptr<float>(), rows, k, terms);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q, sf, a};
}

__device__ uint32_t word(const uint8_t *p) {
    p = static_cast<const uint8_t*>(__builtin_assume_aligned(p, 4));
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

constexpr int capacity(int terms) {
    constexpr int rows[] = {ROUTES_T1, ROUTES_T2, ROUTES_T3, ROUTES_T4};
    return terms >= 1 && terms <= 4 ? rows[terms-1] : 0;
}

template<int T, bool bulk = false>
__global__ void projection(const uint8_t *q, const uint8_t *sf, const float *a,
                           const uint8_t *wq, const uint8_t *ws, const float *wg,
                           __nv_bfloat16 *out, int m, int n, int k, int experts,
                           int64_t expert_stride, int64_t row_stride) {
    constexpr int routes = capacity(T);
    const int lane = threadIdx.x % 32, g = lane/4, sub = lane%4;
    const int col = (blockIdx.x*(blockDim.x/32) + threadIdx.x/32)*8;
    if constexpr (bulk) {
        if (lane == 0) {
            int cols = min(8, n-col);
            int64_t row = int64_t(blockIdx.z)*n + col;
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(wq+row*(k/2)), "r"(cols*(k/2)));
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(ws+row*(k/16)), "r"(cols*(k/16)));
        }
    } else if (experts > 1) {
        constexpr int sector_bytes = 32, prefetch_bytes = 2*sector_bytes;
        const int cols = min(8, n-col);
        const int64_t row = int64_t(blockIdx.z)*n + col;
        for (int64_t off = lane*prefetch_bytes; off < int64_t(cols)*(k/2); off += 32*prefetch_bytes)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(wq + row*(k/2) + off));
        for (int64_t off = lane*prefetch_bytes; off < int64_t(cols)*(k/16); off += 32*prefetch_bytes)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(ws + row*(k/16) + off));
    }
    if (col >= n) return;
    const int e = blockIdx.z, first = blockIdx.y*16;
    // Each lane carries one fragment from each half of the 16-row tile.
    int64_t act[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int r = g + 8*h, route = first + r%routes, term = r/routes;
        act[h] = route < m && term < T ? (int64_t(term)*experts + e)*m + route : -1;
    }
    const int64_t base = int64_t(e)*m + first;
    const int64_t low = act[0] >= 0 ? act[0] : base;
    const int64_t high = act[1] >= 0 ? act[1] : low;
    const int64_t scale_row = sub == 0 ? low : high;
    const int64_t weight = int64_t(e)*n + min(col+g, n-1);
    float d[4] = {};
    const uint16_t zero = 0;
    for (int i = 0; i < k; i += 64) {
        uint32_t av[4] = {}, bv[2] = {};
        const uint8_t *lo = q + low*(k/2) + i/2 + 4*sub;
        const uint8_t *hi = q + high*(k/2) + i/2 + 4*sub;
        av[0] = word(lo); av[2] = word(lo+16);
        av[1] = word(hi); av[3] = word(hi+16);
        const uint8_t *p = wq + weight*(k/2) + i/2 + 4*sub;
        bv[0] = word(p);
        bv[1] = word(p+16);
        uint32_t sa = 0, sb = 0;
        if (sub < 2) sa = word(sf + scale_row*(k/16) + i/16);
        if (sub == 0) sb = word(ws + weight*(k/16) + i/16);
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
        const int c = col + 2*sub + j;
        float w = c < n ? wg[e*expert_stride + c*row_stride] : 0.f;
        double v[2] = {};
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (act[h] >= 0) v[h] = double(d[2*h+j])*w*inverse[h];
            if (T == 1 && act[h] >= 0 && c < n)
                out[act[h]*n+c] = __double2bfloat16(v[h]);
        }
        if (T > 1) {
            double sum = v[0] + v[1];
            if (T >= 3) sum += __shfl_down_sync(FULL, sum, 16);
            if (g < routes && g < m && c < n)
                out[(int64_t(e)*m+g)*n+c] = __double2bfloat16(sum);
        }
    }
}

at::Tensor gemm(at::Tensor q, at::Tensor sf, at::Tensor a, at::Tensor wq, at::Tensor ws,
                at::Tensor wg, int terms) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.numel() && q.size(2)%32 == 0, "invalid q geometry");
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
    int64_t experts = wq.dim() == 3 ? wq.size(0) : 1, n = wq.size(-2), k = 2*q.size(2);
    int64_t m = q.size(1)/experts, t = q.size(0);
    TORCH_CHECK(t <= 4 && terms >= 1 && terms <= t, "invalid num_terms");
    TORCH_CHECK(q.size(1)%experts == 0 && (terms == 1 || m <= capacity(terms)), "invalid expert bucket");
    TORCH_CHECK(a.device() == q.device() && a.scalar_type() == at::kFloat && a.is_contiguous() &&
                a.sizes() == q.sizes().slice(0, 2), "invalid a scale");
    TORCH_CHECK(wg.device() == q.device() && wg.scalar_type() == at::kFloat &&
                wg.sizes() == wq.sizes().slice(0, wq.dim()-1), "invalid wg scale");
    TORCH_CHECK(sf.sizes() == at::IntArrayRef({t, q.size(1), k/16}), "invalid sf shape");
    TORCH_CHECK(ws.dim() == wq.dim() && ws.sizes().slice(0, ws.dim()-1) == wg.sizes() &&
                ws.size(-1) == k/16, "invalid ws shape");
    TORCH_CHECK(experts <= 65535 && m <= 16*65535 && n <= INT_MAX-64 && k <= INT_MAX-64, "GEMM exceeds grid");
    c10::cuda::CUDAGuard guard(q.device());
    auto out = at::empty({experts, m, n}, a.options().dtype(at::kBFloat16));
    const int warps = experts > 1 ? 1 : 4;
    dim3 grid((n+8*warps-1)/(8*warps), (m+15)/16, experts);
    for (auto *plane : {&q, &sf, &wq, &ws})
        if (uintptr_t(plane->data_ptr()) % alignof(uint32_t)) *plane = plane->clone();
    auto kernel = terms == 1 ? projection<1> : terms == 2 ? projection<2> :
                  terms == 3 ? projection<3> : projection<4>;
    if (experts > 1 && k == 4096 && terms <= 2 &&
        ((uintptr_t(wq.data_ptr()) | uintptr_t(ws.data_ptr())) % 16 == 0))
        kernel = terms == 1 ? projection<1, true> : projection<2, true>;
    kernel<<<grid, 32*warps, 0, c10::cuda::getCurrentCUDAStream()>>>(
        q.data_ptr<uint8_t>(), sf.data_ptr<uint8_t>(), a.data_ptr<float>(), wq.data_ptr<uint8_t>(),
        ws.data_ptr<uint8_t>(), wg.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        m, n, k, experts, wq.dim() == 3 ? wg.stride(0) : 0, wg.stride(-1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return wq.dim() == 2 ? out[0] : out;
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize", &quantize);
    m.def("gemm", &gemm);
}
