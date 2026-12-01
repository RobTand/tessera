#pragma once

#include "rdna_wmma.cuh"

namespace tessera::rdna {

// Clamp infinity to 448. Preserve the sign of zero and NaN.
TESSERA_RDNA_HD inline uint8_t f32_to_ocp_e4m3fn_rne(float y) {
    uint32_t bits = __builtin_bit_cast(uint32_t, y), mag = bits & 0x7fffffffu;
    uint32_t exp = mag >> 23, significand = (mag & 0x7fffffu) | 0x800000u;
    // Normal values drop 20 fraction bits. Subnormals use the fixed 2^-9 spacing.
    // At a shift of 25, every 24-bit significand rounds to zero.
    uint32_t shift = select_bits(exp >= 121, 20, select_bits(exp <= 116, 25, 141u - exp));
    uint32_t tie = (significand >> shift) & 1u;
    uint32_t rounded = (significand + (1u << (shift - 1)) - 1u + tie) >> shift;
    uint32_t code = rounded + select_bits(exp > 121, (exp - 121) << 3, 0);
    code = select_bits(code > 126, 126, code);
    return ((bits >> 24) & 128u) | select_bits(mag > 0x7f800000u, 127u, code);
}

TESSERA_RDNA_HD inline uint8_t f32_to_e2m1_rne(float y) {
    uint32_t bits = __builtin_bit_cast(uint32_t, y);
    float a = __builtin_bit_cast(float, uint32_t(bits & 0x7fffffffu));
    // Include each midpoint whose upper code is even. E2M1 has no NaN code.
    unsigned code = (a > .25f) + (a >= .75f) + (a > 1.25f) + (a >= 1.75f)
                    + (a > 2.5f) + (a >= 3.5f) + (a > 5.f);
    return ((bits >> 28) & 8u) | code;
}

TESSERA_RDNA_HD inline uint8_t f32_to_ue4m3_rne(float s) {
    return f32_to_ocp_e4m3fn_rne(s > 0.f ? s : 0.f);
}

TESSERA_RDNA_HD inline float divide_rn(float x, float y) {
#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang fp reciprocal(off)
#endif
    return x / y;
}

TESSERA_RDNA_HD inline uint8_t group16_scale_byte(float amax, float global_scale) {
    return f32_to_ue4m3_rne(divide_rn(amax, 6.f) * global_scale);
}

TESSERA_RDNA_HD inline uint8_t group16_code(float x, uint8_t scale_byte, float global_scale) {
    // Round both FP32 divisions in x / (decode(scale_byte) / G).
    if (!scale_byte) return (__builtin_bit_cast(uint32_t, x) >> 28) & 8u;
    return f32_to_e2m1_rne(divide_rn(x, divide_rn(e4m3fn_byte_to_f32(scale_byte), global_scale)));
}

#if defined(__HIPCC__)
constexpr int quant_threads = 256;

// Launch one block of quant_threads threads per token for both kernels.
// The FP8 kernel writes a scale even when K is zero.
template<class T> __global__ __launch_bounds__(quant_threads)
void rdna_fp8_per_token_dynamic_kernel(const T* input, uint8_t* codes, float* scales, int64_t k) {
    __shared__ float wave_maxima[quant_threads / 32];
    __shared__ float scale;
    int tid = threadIdx.x;
    int64_t row = int64_t(blockIdx.x) * k;
    float amax = 0;
    for (int64_t col = tid; col < k; col += quant_threads)
        amax = nan_propagating_max(amax, fabsf(static_cast<float>(input[row + col])));
    amax = wave32_max_f32(amax);
    if ((tid & 31) == 0) wave_maxima[tid / 32] = amax;
    __syncthreads();
    if (tid < 32) {
        float a = wave32_max_f32(tid < quant_threads / 32 ? wave_maxima[tid] : 0.f);
        if (tid == 0) scales[blockIdx.x] = scale = nan_propagating_max(divide_rn(a, 448.f), 1.f / (448.f * 512.f));
    }
    __syncthreads();
    for (int64_t col = tid; col < k; col += quant_threads)
        codes[row + col] = f32_to_ocp_e4m3fn_rne(divide_rn(static_cast<float>(input[row + col]), scale));
}

// Each complete half-wave owns one group. Only the even lanes write packed bytes.
template<class T> __global__ __launch_bounds__(quant_threads)
void rdna_e2m1_group16_ue4m3_static_kernel(const T* input, uint8_t* codes, uint8_t* scales,
                                           int64_t k, float global_scale) {
    int64_t row = int64_t(blockIdx.x) * k;
    for (int64_t col = threadIdx.x; col < k; col += quant_threads) {
        float x = static_cast<float>(input[row + col]);
        uint8_t sb = group16_scale_byte(halfwave16_max_f32(fabsf(x)), global_scale);
        if ((col & 15) == 0) scales[(row + col) / 16] = sb;
        unsigned code = group16_code(x, sb, global_scale);
        unsigned adjacent = __shfl_xor(code, 1, 16);
        if ((col & 1) == 0) codes[(row + col) / 2] = uint8_t(code | (adjacent << 4));
    }
}
#endif

}  // namespace tessera::rdna
