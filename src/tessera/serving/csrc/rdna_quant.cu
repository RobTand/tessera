#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#include "rdna_quant.cuh"

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPException.h>
#include <c10/hip/HIPStream.h>
#include <torch/csrc/utils/pybind.h>

#include <algorithm>
#include <cmath>
#include <tuple>
#include <type_traits>

namespace {
using namespace tessera::rdna;
using Outputs = std::tuple<at::Tensor, at::Tensor>;

void require_wave32(const at::Tensor& x, bool two_term = false, bool pad = false) {
    TORCH_CHECK(x.is_cuda(), "RDNA quantization requires a ROCm tensor");
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "x must be a contiguous [M, K] tensor");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf ||
                (two_term && x.scalar_type() == at::kFloat),
                "x must have ", two_term ? "BF16, FP16 or FP32" : "BF16 or FP16", " dtype");
    int wave, max_grid_x;
    C10_HIP_CHECK(hipDeviceGetAttribute(&wave, hipDeviceAttributeWarpSize, x.device().index()));
    C10_HIP_CHECK(hipDeviceGetAttribute(&max_grid_x, hipDeviceAttributeMaxGridDimX, x.device().index()));
    TORCH_CHECK(wave == 32, "RDNA quantization requires wave32 on ", x.device());
    int64_t limit = std::min<int64_t>(max_grid_x, quant_max_grid_x);
    TORCH_CHECK(x.size(0) <= limit - int(pad), "rows exceed the device grid limit");
}

Outputs fp8_per_token_dynamic(const at::Tensor& x) {
    require_wave32(x);
    const c10::DeviceGuard guard(x.device());
    const auto src = x.is_neg() ? x.resolve_neg().contiguous() : x;
    auto q = at::empty(x.sizes(), x.options().dtype(at::kFloat8_e4m3fn));
    auto s = at::empty({x.size(0), 1}, x.options().dtype(at::kFloat));
    if (x.size(0)) {
        hipStream_t stream = c10::hip::getCurrentHIPStream();
        auto launch = [&](auto* input) {
            hipLaunchKernelGGL(rdna_fp8_per_token_dynamic_kernel, dim3(x.size(0)), dim3(quant_threads),
                0, stream, input, static_cast<uint8_t*>(q.data_ptr()), s.data_ptr<float>(), x.size(1));
        };
        if (x.scalar_type() == at::kBFloat16) launch(src.mutable_data_ptr<at::BFloat16>());
        else launch(src.mutable_data_ptr<at::Half>());
        C10_HIP_CHECK(hipGetLastError());
    }
    return {q, s};
}

Outputs e2m1_group16_ue4m3_static(const at::Tensor& x, float global_scale) {
    require_wave32(x);
    const c10::DeviceGuard guard(x.device());
    auto m = x.size(0), k = x.size(1);
    TORCH_CHECK(k % 16 == 0, "K must be divisible by 16");
    TORCH_CHECK(std::isfinite(global_scale) && global_scale > 0,
                "global_scale must be finite and positive in FP32");
    const auto src = x.is_neg() ? x.resolve_neg().contiguous() : x;
    auto bytes = x.options().dtype(at::kByte);
    auto q = at::empty({m, k / 2}, bytes), s = at::empty({m, k / 16}, bytes);
    if (x.numel()) {
        hipStream_t stream = c10::hip::getCurrentHIPStream();
        auto launch = [&](auto* input) {
            hipLaunchKernelGGL(rdna_e2m1_group16_ue4m3_static_kernel, dim3(m), dim3(quant_threads),
                0, stream, input, q.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(), k, global_scale);
        };
        if (x.scalar_type() == at::kBFloat16) launch(src.mutable_data_ptr<at::BFloat16>());
        else launch(src.mutable_data_ptr<at::Half>());
        C10_HIP_CHECK(hipGetLastError());
    }
    return {q, s};
}

template<class T, int n>
void launch_two_term(const at::Tensor& x, const at::Tensor& codes, const at::Tensor& scales) {
    const auto k = x.size(1), output_rows = codes.size(1);
    const auto* input = x.mutable_data_ptr<T>();
    auto* output = static_cast<uint8_t*>(codes.data_ptr());
    auto* scales_out = scales.data_ptr<float>();
    const unsigned sign = x.is_neg() ? 0x80000000u : 0u;
    hipStream_t stream = c10::hip::getCurrentHIPStream();
    if (k <= two_term_cached_columns) {
        hipLaunchKernelGGL((rdna_e4m3_two_term_kernel<T, n, true>), dim3(output_rows), dim3(quant_threads),
                          k * sizeof(float), stream, input, x.size(0), k, output_rows, output, scales_out, sign);
    } else {
        hipLaunchKernelGGL((rdna_e4m3_two_term_kernel<T, n, false>), dim3(output_rows), dim3(quant_threads),
                          0, stream, input, x.size(0), k, output_rows, output, scales_out, sign);
    }
}

Outputs e4m3_per_row_unfloored_t2_packed(const at::Tensor& x, bool pad) {
    require_wave32(x, true, pad);
    const auto rows = x.size(0), k = x.size(1);
    TORCH_CHECK(rows > 0 && k > 0, "rows and columns must be positive");
    const c10::DeviceGuard guard(x.device());
    auto codes = at::empty({2, rows + pad, k}, x.options().dtype(at::kFloat8_e4m3fn));
    auto scales = at::empty({2, rows}, x.options().dtype(at::kFloat));
    auto dispatch = [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        constexpr int n = 16 / sizeof(T);
        if (k % n == 0 && uintptr_t(x.const_data_ptr()) % 16 == 0 && uintptr_t(codes.data_ptr()) % n == 0)
            launch_two_term<T, n>(x, codes, scales);
        else
            launch_two_term<T, 1>(x, codes, scales);
    };
    if (x.scalar_type() == at::kBFloat16) dispatch(static_cast<at::BFloat16*>(nullptr));
    else if (x.scalar_type() == at::kHalf) dispatch(static_cast<at::Half*>(nullptr));
    else dispatch(static_cast<float*>(nullptr));
    C10_HIP_CHECK(hipGetLastError());
    return {codes, scales};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fp8_per_token_dynamic", &fp8_per_token_dynamic);
    m.def("e2m1_group16_ue4m3_static", &e2m1_group16_ue4m3_static);
    m.def("e4m3_per_row_unfloored_t2_packed", &e4m3_per_row_unfloored_t2_packed);
}
#else
#error "RDNA quantization requires AMD HIP"
#endif
