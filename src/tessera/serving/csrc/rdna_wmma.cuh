#pragma once

#include <stdint.h>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define TESSERA_RDNA_HD __host__ __device__
#define TESSERA_RDNA_INLINE __forceinline__
#else
#define TESSERA_RDNA_HD
#define TESSERA_RDNA_INLINE inline
#endif

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx1200__) || defined(__gfx1201__)
#define TESSERA_RDNA_GFX12 1
#elif defined(__gfx1151__)
#define TESSERA_RDNA_GFX11 1
#else
#error "RDNA WMMA requires gfx1151, gfx1200 or gfx1201"
#endif
// Clang 21 deprecates this macro. The binding also reads the device width at run time.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-pragma"
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && __AMDGCN_WAVEFRONT_SIZE__ != 32
#error "RDNA WMMA requires wave32"
#endif
#pragma clang diagnostic pop
#endif

namespace tessera::rdna {

// ROCm 7.1 computes eager HIP work-item counts as uint32_t(gridDim.x) * uint32_t(blockDim.x),
// wrapping at 2^32, while graph capture rejects counts above UINT32_MAX.
TESSERA_RDNA_HD constexpr unsigned hip_max_x_blocks(unsigned threads) {
    return threads ? UINT32_MAX / threads : 0u;
}

TESSERA_RDNA_HD constexpr unsigned clamp_grid_x(int64_t blocks, unsigned threads) {
    if (blocks <= 0 || !threads) return 0u;
    const uint64_t limit = hip_max_x_blocks(threads);
    return uint64_t(blocks) < limit ? unsigned(blocks) : unsigned(limit);
}

// A and B use the same K coordinate. Lane u reads X[u,k] or W[u,k].
template<int Gfx> struct WmmaLayout {
    static_assert(Gfx == 11 || Gfx == 12);
    static constexpr int input_elements = Gfx == 11 ? 16 : 8;
    static TESSERA_RDNA_HD constexpr int wmma_k_bf16(int lane, int e) {
        return Gfx == 11 ? e : (e & 3) + 4 * (lane >> 4) + 8 * (e >> 2);
    }
    static TESSERA_RDNA_HD constexpr int wmma_k_fp16(int lane, int e) {
        return wmma_k_bf16(lane, e);
    }
    static TESSERA_RDNA_HD constexpr int wmma_c_row(int lane, int e) {
        return Gfx == 11 ? 2 * e + (lane >> 4) : 8 * (lane >> 4) + e;
    }
    static TESSERA_RDNA_HD constexpr int wmma_c_col(int lane) { return lane & 15; }
    struct CSlot { int lane, elem; };
    static constexpr int row8_lane_xor = Gfx == 11 ? 0 : 16;
    static constexpr int row8_elem_xor = Gfx == 11 ? 4 : 0;
    static TESSERA_RDNA_HD constexpr CSlot wmma_c_row8_partner(int lane, int e) {
        return {lane ^ row8_lane_xor, e ^ row8_elem_xor};
    }
    static constexpr bool verify_row8_partner() {
        bool covered[8][16] = {};
        for (int lane = 0; lane < 32; ++lane) {
            for (int e = 0; e < 8; ++e) {
                int row = wmma_c_row(lane, e);
                int col = wmma_c_col(lane);
                auto p = wmma_c_row8_partner(lane, e);
                if (p.lane < 0 || p.lane >= 32 || p.elem < 0 || p.elem >= 8) return false;
                if (wmma_c_col(p.lane) != col) return false;
                if (row < 8) {
                    if (wmma_c_row(p.lane, p.elem) != row + 8) return false;
                    if (covered[row][col]) return false;
                    covered[row][col] = true;
                } else if (wmma_c_row(p.lane, p.elem) != row - 8) {
                    return false;
                }
            }
        }
        for (int r = 0; r < 8; ++r)
            for (int c = 0; c < 16; ++c)
                if (!covered[r][c]) return false;
        return true;
    }
};

static_assert(WmmaLayout<11>::verify_row8_partner());
static_assert(WmmaLayout<12>::verify_row8_partner());

TESSERA_RDNA_HD constexpr int wmma_k_fp8(int lane, int e) { return 8 * (lane >> 4) + e; }

// The panel contains 16 rows of 16 values. Each LDS bank holds one 32-bit word.
// Row selects the low four bank bits. K-word parity selects the bank half.
// A half-wave K displacement toggles one K-word bit or reads the same word.
template<int Bits>
TESSERA_RDNA_HD constexpr int lds_panel_word(int row, int k) {
    static_assert(Bits == 4 || Bits == 8 || Bits == 16);
    int word = k / (32 / Bits);
    return (word / 2) * 32 + __builtin_parity(unsigned(word)) * 16 + row;
}

template<int Bits>
TESSERA_RDNA_HD constexpr int lds_panel_shift(int k) { return (k * Bits) & 31; }

TESSERA_RDNA_HD constexpr uint32_t select_bits(bool test, uint32_t yes, uint32_t no) {
    uint32_t mask = 0u - uint32_t(test);
    return (yes & mask) | (no & ~mask);
}

// Both E4M3FN NaNs map to the signed canonical quiet NaN. Preserve both zero signs.
TESSERA_RDNA_HD constexpr uint16_t e4m3fn_to_fp16_bits(uint8_t b) {
    uint32_t a = b & 127, m = a & 7;
    unsigned shift = __builtin_clz(m | 1u) - 28;
    unsigned sub = ((9 - shift) << 10) | (((m << shift) & 7) << 7);
    unsigned mag = select_bits(a < 8, select_bits(m != 0, sub, 0), (a << 7) + 0x2000);
    return ((b & 128u) << 8) | select_bits(a == 127, 0x7e00, mag);
}

TESSERA_RDNA_HD inline float e4m3fn_byte_to_f32(uint8_t b) {
    return static_cast<float>(__builtin_bit_cast(_Float16, e4m3fn_to_fp16_bits(b)));
}

// Expand one low E2M1 nibble per byte. Each bit plane stays in its own byte.
TESSERA_RDNA_HD constexpr uint32_t e2m1_bytes_to_e4m3fn(uint32_t n) {
    constexpr uint32_t ones = 0x01010101;
    uint32_t low = n & ones, mid = (n >> 1) & ones, high = (n >> 2) & ones;
    return ((n & 0x08080808) << 4) | (high << 6) | (((low | mid) & ~high) * 0x30)
           | (mid << 3) | ((low & (mid | high)) << 2);
}

TESSERA_RDNA_HD constexpr uint8_t e2m1_to_e4m3fn_byte(uint8_t nib) {
    return uint8_t(e2m1_bytes_to_e4m3fn(nib));
}

TESSERA_RDNA_HD constexpr uint16_t e2m1_to_fp16_bits(uint8_t nib) {
    return e4m3fn_to_fp16_bits(e2m1_to_e4m3fn_byte(nib));
}

TESSERA_RDNA_HD constexpr uint32_t unpack4_e2m1_to_e4m3fn(uint16_t packed) {
    uint32_t pairs = (uint32_t(packed) | (uint32_t(packed) << 8)) & 0x00ff00ff;
    return e2m1_bytes_to_e4m3fn((pairs | (pairs << 4)) & 0x0f0f0f0f);
}

TESSERA_RDNA_HD constexpr uint64_t unpack8_e2m1_to_e4m3fn(uint32_t packed) {
    return unpack4_e2m1_to_e4m3fn(packed) | (uint64_t(unpack4_e2m1_to_e4m3fn(packed >> 16)) << 32);
}

TESSERA_RDNA_HD constexpr uint64_t unpack4_e2m1_to_fp16(uint16_t packed) {
    uint64_t out = 0;
    for (int i = 0; i < 4; ++i)
        out |= uint64_t(e2m1_to_fp16_bits(packed >> (4 * i))) << (16 * i);
    return out;
}

struct Fp16Words { uint64_t lo, hi; };

TESSERA_RDNA_HD constexpr Fp16Words unpack8_e2m1_to_fp16(uint32_t packed) {
    return {unpack4_e2m1_to_fp16(packed), unpack4_e2m1_to_fp16(packed >> 16)};
}

// Round FP32 to BF16 (round-to-nearest-even) with canonical quiet NaN 0x7fff.
TESSERA_RDNA_HD TESSERA_RDNA_INLINE uint16_t round_bf16(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fffu;
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

TESSERA_RDNA_HD TESSERA_RDNA_INLINE float widen(uint16_t x) {
    return __builtin_bit_cast(float, uint32_t(x) << 16);
}

// NaN-preserving SwiGLU activation on BF16-rounded gate and up values.
// Ordered comparisons keep NaNs un-clamped (unlike fminf/fmaxf).
TESSERA_RDNA_HD TESSERA_RDNA_INLINE float swiglu_bf16(uint16_t gate_bf16, uint16_t up_bf16, float limit) {
    float gf = widen(gate_bf16);
    float uf = widen(up_bf16);
    gf = gf > limit ? limit : gf;
    uf = uf > limit ? limit : (uf < -limit ? -limit : uf);
#if defined(__HIP_DEVICE_COMPILE__)
    return __fmul_rn(gf / (1.f + expf(-gf)), uf);
#else
    return (gf / (1.f + __builtin_expf(-gf))) * uf;
#endif
}

#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
#if defined(TESSERA_RDNA_GFX12)
using Wmma = WmmaLayout<12>;
#else
using Wmma = WmmaLayout<11>;
#endif
template<typename T, int N> using Vec = T __attribute__((ext_vector_type(N)));
using Bf16Fragment = Vec<uint16_t, Wmma::input_elements>;
using Fp16Fragment = Vec<_Float16, Wmma::input_elements>;
using F32Fragment = Vec<float, 8>;

__device__ __forceinline__ float wmma_c_row8_partner_value(F32Fragment frag, int e) {
    float v = frag[e ^ Wmma::row8_elem_xor];
    if constexpr (Wmma::row8_lane_xor != 0)
        v = __shfl_xor(v, Wmma::row8_lane_xor, 32);
    return v;
}

__device__ __forceinline__ F32Fragment wmma_f32_bf16(Bf16Fragment a, Bf16Fragment b, F32Fragment c) {
    using Raw = Vec<short, Wmma::input_elements>;
#if defined(TESSERA_RDNA_GFX12)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(Raw, a), __builtin_bit_cast(Raw, b), c);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(Raw, a), __builtin_bit_cast(Raw, b), c);
#endif
}

__device__ __forceinline__ F32Fragment wmma_f32_fp16(Fp16Fragment a, Fp16Fragment b, F32Fragment c) {
#if defined(TESSERA_RDNA_GFX12)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#endif
}

#if defined(TESSERA_RDNA_GFX12)
// Byte e occupies bits [8e,8e+7] of the two little-endian instruction words.
__device__ __forceinline__ F32Fragment wmma_f32_fp8(uint64_t a, uint64_t b, F32Fragment c) {
    using Words = Vec<int, 2>;
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(__builtin_bit_cast(Words, a), __builtin_bit_cast(Words, b), c);
}
#endif
#endif

#if defined(__HIPCC__)
template<class T> __device__ __forceinline__ T wave32_shfl_up(T x, unsigned delta) {
    return __shfl_up(x, delta, 32);
}
template<class T> __device__ __forceinline__ T halfwave16_shfl_up(T x, unsigned delta) {
    return __shfl_up(x, delta, 16);
}
__device__ __forceinline__ float nan_propagating_max(float x, float y) {
    return isnan(x) ? x : (isnan(y) ? y : fmaxf(x, y));
}
template<int Width> __device__ __forceinline__ float wave_max_f32(float x) {
#pragma unroll
    for (int delta = Width / 2; delta; delta /= 2)
        x = nan_propagating_max(x, __shfl_xor(x, delta, Width));
    return x;
}

__device__ __forceinline__ float wave32_max_f32(float x) { return wave_max_f32<32>(x); }
__device__ __forceinline__ float halfwave16_max_f32(float x) { return wave_max_f32<16>(x); }
#endif

}  // namespace tessera::rdna
