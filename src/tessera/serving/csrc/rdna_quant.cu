#if defined(__HIP_PLATFORM_AMD__)
#include <cuda_runtime.h>
#include "rdna_quant.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/csrc/utils/pybind.h>

#include <cmath>
#include <tuple>

namespace {
using namespace tessera::rdna;
using Outputs = std::tuple<at::Tensor, at::Tensor>;

void require_wave32(const at::Tensor& x) {
    TORCH_CHECK(x.is_cuda(), "RDNA quantization requires a ROCm tensor");
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "x must be a contiguous [M, K] tensor");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf,
                "x must have BF16 or FP16 dtype");
    const auto* props = at::cuda::getDeviceProperties(x.device().index());
    TORCH_CHECK(props->warpSize == 32, "RDNA quantization requires wave32 on ", x.device());
    TORCH_CHECK(x.size(0) <= props->maxGridSize[0], "M exceeds the device grid limit");
}

Outputs fp8_per_token_dynamic(const at::Tensor& x) {
    require_wave32(x);
    const c10::cuda::CUDAGuard guard(x.device());
    auto q = at::empty(x.sizes(), x.options().dtype(at::kFloat8_e4m3fn));
    auto s = at::empty({x.size(0), 1}, x.options().dtype(at::kFloat));
    if (x.size(0)) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        auto launch = [&](auto* input) {
            rdna_fp8_per_token_dynamic_kernel<<<x.size(0), quant_threads, 0, stream>>>(
                input, static_cast<uint8_t*>(q.data_ptr()), s.data_ptr<float>(), x.size(1));
        };
        if (x.scalar_type() == at::kBFloat16) launch(x.const_data_ptr<at::BFloat16>());
        else launch(x.const_data_ptr<at::Half>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {q, s};
}

Outputs e2m1_group16_ue4m3_static(const at::Tensor& x, float global_scale) {
    require_wave32(x);
    const c10::cuda::CUDAGuard guard(x.device());
    auto m = x.size(0), k = x.size(1);
    TORCH_CHECK(k % 16 == 0, "K must be divisible by 16");
    TORCH_CHECK(std::isfinite(global_scale) && global_scale > 0,
                "global_scale must be finite and positive in FP32");
    auto bytes = x.options().dtype(at::kByte);
    auto q = at::empty({m, k / 2}, bytes), s = at::empty({m, k / 16}, bytes);
    if (x.numel()) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        auto launch = [&](auto* input) {
            rdna_e2m1_group16_ue4m3_static_kernel<<<m, quant_threads, 0, stream>>>(
                input, q.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(), k, global_scale);
        };
        if (x.scalar_type() == at::kBFloat16) launch(x.const_data_ptr<at::BFloat16>());
        else launch(x.const_data_ptr<at::Half>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {q, s};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fp8_per_token_dynamic", &fp8_per_token_dynamic);
    m.def("e2m1_group16_ue4m3_static", &e2m1_group16_ue4m3_static);
}
#else
#error "RDNA quantization requires AMD HIP"
#endif
