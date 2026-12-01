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

// A vector spans eight adjacent 16-bit inputs. Offset rows keep the scalar lane order.
using Half8 = uint16_t __attribute__((ext_vector_type(8)));
using Byte8 = uint8_t __attribute__((ext_vector_type(8)));
constexpr int quant_tile = quant_threads * 8;

template<class T>
__device__ __forceinline__ uint4 read_eight(const T* x, int64_t left, bool vector) {
    static_assert(sizeof(T) == 2);
    int t = threadIdx.x;
    if (vector && 8 * t + 8 <= left) {
        uint4 packed;
        __builtin_memcpy(&packed, __builtin_assume_aligned(x + 8 * t, 16), sizeof(packed));
        return packed;
    }
    Half8 bits{};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        int at = vector ? 8 * t + e : t + e * quant_threads;
        if (at < left) bits[e] = __builtin_bit_cast(uint16_t, x[at]);
    }
    return __builtin_bit_cast(uint4, bits);
}

template<class T>
__device__ __forceinline__ float unpack_half(uint16_t bits) {
    return static_cast<float>(__builtin_bit_cast(T, bits));
}

// The scalar tree visits waves, then lanes, in bit-reversed order. Within a lane
// it keeps the earliest column. Preserve its choice between distinct NaN payloads.
struct FirstNaN {
    unsigned long long order = ~0ull;
    float value = 0.f;

    __device__ void consider(float a, uint64_t col) {
        unsigned lane = __builtin_bitreverse32(unsigned(col & 31)) >> 27;
        unsigned wave = __builtin_bitreverse32(unsigned((col >> 5) & 7)) >> 29;
        uint64_t key = (uint64_t(32 * wave + lane) << 56) | (col >> 8);
        if (isnan(a) && key < order) { order = key; value = a; }
    }
};

template<int Cache, class Visit>
__device__ __forceinline__ void quant_tiles(int64_t k, Visit visit) {
    if constexpr (Cache) {
#pragma unroll
        for (int i = 0; i < Cache; ++i)
            if (i * quant_tile < k) visit(i, i * quant_tile);
    } else {
        for (int64_t col = 0; col < k; col += quant_tile) visit(0, col);
    }
}

template<int Cache, class T>
__device__ __forceinline__ void fp8_row(const T* x, uint8_t* q, float* scales, int64_t k) {
    __shared__ float wave_maxima[quant_threads / 32], scale;
    __shared__ unsigned long long first;
    int t = threadIdx.x;
    bool vector = !(uintptr_t(x) % 16) && !(uintptr_t(q) % 8);
    uint4 cache[Cache ? Cache : 1];
    float amax = 0.f;
    FirstNaN nan;
    quant_tiles<Cache>(k, [&](int i, int64_t col) {
        uint4 packed = read_eight(x + col, k - col, vector);
        if constexpr (Cache) cache[i] = packed;
        Half8 bits = __builtin_bit_cast(Half8, packed);
        float peak = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e)
            peak = nan_propagating_max(peak, fabsf(unpack_half<T>(bits[e])));
        if (vector && isnan(peak)) {
#pragma unroll
            for (int e = 0; e < 8; ++e)
                nan.consider(fabsf(unpack_half<T>(bits[e])), col + 8 * t + e);
        }
        amax = nan_propagating_max(amax, peak);
    });
    amax = wave32_max_f32(amax);
    if (!(t & 31)) wave_maxima[t / 32] = amax;
    if (!t) first = ~0ull;
    __syncthreads();
    if (t < 32) {
        float a = wave32_max_f32(t < quant_threads / 32 ? wave_maxima[t] : 0.f);
        if (!t) scales[blockIdx.x] = scale = nan_propagating_max(divide_rn(a, 448.f), 1.f / (448.f * 512.f));
    }
    __syncthreads();
    if (vector && isnan(scale)) {
        if (nan.order != ~0ull) atomicMin(&first, nan.order);
        __syncthreads();
        if (nan.order == first) scales[blockIdx.x] = scale = divide_rn(nan.value, 448.f);
        __syncthreads();
    }
    quant_tiles<Cache>(k, [&](int i, int64_t col) {
        uint4 packed;
        if constexpr (Cache) packed = cache[i];
        else packed = read_eight(x + col, k - col, vector);
        Half8 bits = __builtin_bit_cast(Half8, packed);
        bool whole = vector && col + 8 * t + 8 <= k;
        Byte8 out{};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            out[e] = f32_to_ocp_e4m3fn_rne(divide_rn(unpack_half<T>(bits[e]), scale));
            int64_t at = col + (vector ? 8 * t + e : t + e * quant_threads);
            if (!whole && at < k) q[at] = out[e];
        }
        if (whole) {
            uint2 bytes = __builtin_bit_cast(uint2, out);
            __builtin_memcpy(__builtin_assume_aligned(q + col + 8 * t, 8), &bytes, sizeof(bytes));
        }
    });
}

template<class T> __global__ __launch_bounds__(quant_threads)
void rdna_fp8_per_token_dynamic_kernel(const T* input, uint8_t* codes, float* scales, int64_t k) {
    // Four uint4 values per lane hold 8192 inputs until the block has its scale.
    if (!k) {
        if (!threadIdx.x) scales[blockIdx.x] = 1.f / (448.f * 512.f);
        return;
    }
    int64_t row = int64_t(blockIdx.x) * k;
    if (k <= 4 * quant_tile) fp8_row<4>(input + row, codes + row, scales, k);
    else fp8_row<0>(input + row, codes + row, scales, k);
}

// Four adjacent lanes own one group. Wave lane t reads bytes [8t, 8t+7].
// A full wave reads 256 consecutive bytes and writes 64 consecutive code bytes.
template<class T> __global__ __launch_bounds__(quant_threads)
void rdna_e2m1_group16_ue4m3_static_kernel(const T* input, uint8_t* codes, uint8_t* scales,
                                           int64_t k, float global_scale) {
    using Half4 = uint16_t __attribute__((ext_vector_type(4)));
    int64_t row = int64_t(blockIdx.x) * k;
    for (int64_t col = 4 * threadIdx.x; col < k; col += 4 * quant_threads) {
        const T* at = input + row + col;
        uint2 pair;
        if (!(uintptr_t(at) % 8))
            __builtin_memcpy(&pair, __builtin_assume_aligned(at, 8), sizeof(pair));
        else
            __builtin_memcpy(&pair, at, sizeof(pair));
        Half4 bits = __builtin_bit_cast(Half4, pair);
        float values[4], peak = 0.f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            values[e] = unpack_half<T>(bits[e]);
            peak = nan_propagating_max(peak, fabsf(values[e]));
        }
        uint8_t sb = group16_scale_byte(wave_max_f32<4>(peak), global_scale);
        if (!(col & 15)) scales[(row + col) / 16] = sb;
        uint16_t packed = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e)
            packed |= uint16_t(group16_code(values[e], sb, global_scale)) << (4 * e);
        __builtin_memcpy(__builtin_assume_aligned(codes + (row + col) / 2, 2), &packed, sizeof(packed));
    }
}
#endif

}  // namespace tessera::rdna
