// Build once per (RATE, PROC). mainloop.cuh comes from the pinned Tessera source.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <type_traits>
#include <cstdio>

__device__ __forceinline__ uint8_t npk(uint32_t state) {
    const uint32_t word = ((state * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const __half lo = __ushort_as_half(static_cast<uint16_t>(word));
    const __half hi = __ushort_as_half(static_cast<uint16_t>(word >> 16));
    const uint8_t byte = __nv_cvt_float_to_fp8(2.f * __half2float(__hadd(lo, hi)),
                                               __NV_SATFINITE, __NV_E4M3);
    return byte == 128 ? 0 : byte;
}

#include "mainloop.cuh"

__global__ void enumerate(uint8_t* out) {
    const unsigned state = blockIdx.x * blockDim.x + threadIdx.x;
    out[state] = npk(state);
}
} // namespace

extern "C" int parity(uint8_t* out) {
    enumerate<<<256, 256>>>(out);
    return cudaGetLastError();
}

// The caller owns Params' device buffers. All timing events use the default stream.
template<int MODE, int RT, bool SPLIT>
int execute(Params p, int* info, int repeats) {
    using G = PF<MODE, RT, SPLIT>;
    auto kernel = rd_decode<MODE, false>;
    int dynamic = PROC ? 0 : Mode<MODE>::NTAB * TAB;
    if constexpr (RT > 1) {
        kernel = rd_prefill<MODE, RT, SPLIT, false>;
        dynamic = G::SMEM;
    }
    auto err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic);
    if (err != cudaSuccess) return err;
    cudaFuncAttributes attr;
    if ((err = cudaFuncGetAttributes(&attr, kernel)) != cudaSuccess) return err;
    if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(info, kernel, THREADS, dynamic)) != cudaSuccess) return err;
    info[1] = attr.numRegs;
    info[2] = attr.sharedSizeBytes;
    info[3] = dynamic;
    info[4] = attr.localSizeBytes;
    const int grid = info[5] * info[0];
    for (int i = 0; i < repeats; ++i) kernel<<<grid, THREADS, dynamic>>>(p);
    return cudaGetLastError();
}

extern "C" int launch(const void* parameters, int mode, int rt, int* info, int repeats) {
    const Params& p = *static_cast<const Params*>(parameters);
    if (mode == 0 && rt == 1) return execute<0, 1, false>(p, info, repeats);
    if (mode == 2 && rt == 1) return execute<2, 1, false>(p, info, repeats);
    if (mode == 0 && rt == 8) return execute<0, 8, false>(p, info, repeats);
    if (mode == 2 && rt == 8) return execute<2, 8, false>(p, info, repeats);
    if (mode == 0 && rt == 16) return execute<0, 16, true>(p, info, repeats);
    if (mode == 2 && rt == 16) return execute<2, 16, false>(p, info, repeats);
    return cudaErrorInvalidValue;
}

extern "C" int params_size() { return sizeof(Params); }
