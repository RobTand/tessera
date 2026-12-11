/* HIP spellings of the CUDA idioms in the producer kernels (tessera#481).
 *
 * The producer loader (``window_viterbi._load_cuda_extension``) force-includes
 * this header with ``-include`` on a ROCm build only.  A CUDA build never
 * reads it, so the CUDA sources stay byte-identical and a CUDA idiom that a
 * later kernel adds compiles on HIP with no edit.
 *
 * Wave32 only.  The kernels index lanes as ``tid & 31``, size warp scratch at
 * 32 and reduce over shuffle offsets 16..1.  The loader refuses a device whose
 * ``warp_size`` is not 32 and compiles with ``-mno-wavefrontsize64``.
 *
 * Exactness: HIP defines ``__fmul_rn(x, y)`` as the plain ``x * y``, and
 * hipcc defaults to ``-ffp-contract=fast-honor-pragmas``, so the CUDA
 * ``__fadd_rn(p, __fmul_rn(d, d))`` becomes one FMA unless the build says
 * ``-ffp-contract=off``.  The loader passes it; ``tests/csrc/check_hip_producer_isa.py``
 * proves the compiled code objects hold no float FMA.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

// The kernel argument segment is already constant on AMDGPU.
#define __grid_constant__
// HIP host callbacks use the default calling convention.
#define CUDART_CB

// A kernel that reads an out-of-range control word aborts, as on CUDA.
[[noreturn]] __device__ __forceinline__ void __trap() { __builtin_trap(); }

// CUDA passes a 32-bit lane mask; HIP's *_sync templates refuse anything but
// 64 bits.  The masks in these kernels name exactly the lanes that run the
// call (all 32, or lanes 0..3 of a TCQ fold), and a wave32 wavefront runs
// those lanes in lockstep, so the unmasked HIP primitive is the same
// operation.  A 64-bit mask still reaches HIP's own template.
template <typename T>
__device__ __forceinline__ T __shfl_sync(unsigned mask, T var, int src, int width = 32) {
    return __shfl(var, src, width);
}

template <typename T>
__device__ __forceinline__ T __shfl_down_sync(unsigned mask, T var, unsigned delta, int width = 32) {
    return __shfl_down(var, delta, width);
}

__device__ __forceinline__ unsigned __ballot_sync(unsigned mask, int predicate) {
    return static_cast<unsigned>(__ballot(predicate));
}

// CUDA's runtime takes a typed kernel pointer; HIP's takes ``const void*``.
template <typename... Args>
inline hipError_t hipFuncSetAttribute(void (*kernel)(Args...), hipFuncAttribute attr, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(kernel), attr, value);
}
