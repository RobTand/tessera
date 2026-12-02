#pragma once
#ifdef __CUDA_ARCH__
#include <ATen/core/Tensor.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
namespace torch {
using namespace at;
constexpr auto kUInt8 = at::kByte;
constexpr auto kInt16 = at::kShort;
constexpr auto kInt32 = at::kInt;
constexpr auto kFloat32 = at::kFloat;
}
#else
#include_next <torch/extension.h>
#endif
