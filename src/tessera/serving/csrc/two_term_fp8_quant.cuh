#pragma once  // One CTA writes both E4M3 terms of a row. A sentinel CTA reads no input.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cub/block/block_reduce.cuh>
#include <cuda_fp8.h>

namespace tessera_two_term_fp8_quant {

constexpr int threads = 256;
using Reduce = cub::BlockReduce<unsigned, threads>;
#ifndef CUB_VERSION
#error "CUB_VERSION must be defined by <cub/block/block_reduce.cuh>"
#endif
#if CUB_VERSION >= 200800
using MaxOp = cuda::maximum<>;
#else
using MaxOp = cub::Max;
#endif
struct alignas(16) Reduction {
    Reduce::TempStorage temp;
    float scale;
};
// CUDA permits 48 KiB per block without opt-in. The FP32 row uses the space after the reduction.
constexpr int default_shared_bytes = 48 * 1024;
static_assert(sizeof(Reduction) < default_shared_bytes);
constexpr int cached_columns = (default_shared_bytes - sizeof(Reduction)) / sizeof(float);

template<class T, int n>
struct alignas(sizeof(T) * n) Pack { T value[n]; };

__device__ float row_scale(unsigned max_bits) {
    __shared__ Reduction scratch;
    const unsigned bits = Reduce(scratch.temp).Reduce(max_bits, MaxOp{});
    if (threadIdx.x == 0) {
        const float peak = __uint_as_float(bits);
        CUDA_KERNEL_ASSERT(isfinite(peak) && "expected finite FP32 activations and residuals");
        scratch.scale = __fdiv_rn(peak, 448.f);
    }
    __syncthreads();
    const float result = scratch.scale;
    __syncthreads();  // All warps have consumed the broadcast before the next reduction.
    return result;
}

template<class T>
__device__ float activation(T stored, unsigned sign) {
    return __uint_as_float(__float_as_uint(float(stored)) ^ sign);
}

__device__ unsigned magnitude(float x) {
    // Positive IEEE bit patterns sort NaNs and infinities above every finite magnitude.
    return __float_as_uint(fabsf(x));
}

__device__ uint8_t encode(float x, float scale) {
    return __nv_cvt_float_to_fp8(scale == 0.f ? x : __fdiv_rn(x, scale), __NV_SATFINITE, __NV_E4M3);
}

__device__ float residual(float x, uint8_t code, float scale) {
    const __half_raw decoded = __nv_cvt_fp8_to_halfraw(code, __NV_E4M3);
    return __fsub_rn(x, __fmul_rn(__half2float(decoded), scale));
}

template<class T, int n, bool cached>
__global__ void quantize(const T* x, int64_t rows, int64_t width, int64_t output_rows,
                         uint8_t* codes, float* scales, unsigned sign) {
    extern __shared__ float buffer[];
    const int64_t row = blockIdx.x;
    const int64_t groups = width / n;
    auto hi = reinterpret_cast<Pack<uint8_t, n>*>(codes + row * width);
    auto lo = reinterpret_cast<Pack<uint8_t, n>*>(codes + (output_rows + row) * width);
    if (row == rows) {
        for (int64_t g = threadIdx.x; g < groups; g += threads) {
            hi[g] = lo[g] = {};
        }
        return;
    }
    const auto input = reinterpret_cast<const Pack<T, n>*>(x + row * width);
    unsigned peak = 0;
    for (int64_t g = threadIdx.x; g < groups; g += threads) {
        const auto v = input[g];
        #pragma unroll
        for (int i = 0; i < n; ++i) {
            const float a = activation(v.value[i], sign);
            if (cached) buffer[g * n + i] = a;
            peak = max(peak, magnitude(a));
        }
    }
    const float sh = row_scale(peak);
    peak = 0;
    for (int64_t g = threadIdx.x; g < groups; g += threads) {
        Pack<T, n> v;
        if (!cached) v = input[g];
        Pack<uint8_t, n> q;
        #pragma unroll
        for (int i = 0; i < n; ++i) {
            float a = cached ? buffer[g * n + i] : activation(v.value[i], sign);
            q.value[i] = encode(a, sh);
            a = residual(a, q.value[i], sh);
            if (cached) buffer[g * n + i] = a;
            peak = max(peak, magnitude(a));
        }
        hi[g] = q;
    }
    const float sl = row_scale(peak);
    for (int64_t g = threadIdx.x; g < groups; g += threads) {
        Pack<T, n> v;
        Pack<uint8_t, n> q;
        if (!cached) { v = input[g]; q = hi[g]; }
        #pragma unroll
        for (int i = 0; i < n; ++i) {
            const float r = cached ? buffer[g * n + i] : residual(activation(v.value[i], sign), q.value[i], sh);
            q.value[i] = encode(r, sl);
        }
        lo[g] = q;
    }
    if (threadIdx.x == 0) {
        scales[row] = sh;
        scales[rows + row] = sl;
    }
}

template<class T, int n>
void launch(const at::Tensor& x, at::Tensor& codes, at::Tensor& scales) {
    const auto k = x.size(1);
    const auto rows = codes.size(1);
    const bool cached = k <= cached_columns;
    auto kernel = cached ? quantize<T, n, true> : quantize<T, n, false>;
    kernel<<<rows, threads, cached ? k * sizeof(float) : 0, c10::cuda::getCurrentCUDAStream()>>>(
        static_cast<const T*>(x.data_ptr()), x.size(0), k, rows,
        static_cast<uint8_t*>(codes.data_ptr()), scales.data_ptr<float>(), x.is_neg() ? 0x80000000u : 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<class T>
void dispatch(const at::Tensor& x, at::Tensor& codes, at::Tensor& scales) {
    constexpr int n = 16 / sizeof(T);
    if (x.size(1) % n == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0)
        launch<T, n>(x, codes, scales);
    else
        launch<T, 1>(x, codes, scales);
}

std::tuple<at::Tensor, at::Tensor> packed(const at::Tensor& x, bool pad) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous(), "expected a contiguous 2-D CUDA tensor");
    const auto rows = x.size(0), k = x.size(1);
    TORCH_CHECK(rows > 0 && rows <= INT_MAX - int(pad) && k > 0, "invalid rows or columns");
    const c10::cuda::CUDAGuard guard(x.device());
    auto codes = at::empty({2, rows + pad, k}, x.options().dtype(at::kFloat8_e4m3fn));
    auto scales = at::empty({2, rows}, x.options().dtype(at::kFloat));
    switch (x.scalar_type()) {
        case at::kBFloat16: dispatch<at::BFloat16>(x, codes, scales); break;
        case at::kHalf: dispatch<at::Half>(x, codes, scales); break;
        case at::kFloat: dispatch<float>(x, codes, scales); break;
        default: TORCH_CHECK(false, "expected BF16, FP16 or FP32 dtype");
    }
    return {codes, scales};
}
}  // namespace
