// MCW1 v1.4 register-only integer E8-ModCarry block codec (WIRE.md §4, Lean-proved).
// Single header for CPU (C++), CUDA (sm_80+), HIP (gfx1151/gfx1201), and Metal.
// Zero LUT memory reads, zero dynamic local-array indexing, zero FMA contraction.
// Valid for k in [1, 8] (every 4k-bit label fits in uint32_t; |n| <= 2080 << 8191 exact in FP32).
#ifndef TESSERA_MCW1_BLOCK_CUH
#define TESSERA_MCW1_BLOCK_CUH

#include <stdint.h>

#ifndef TESSERA_MCW1_HD
#if defined(__CUDACC__) || defined(__HIPCC__)
#define TESSERA_MCW1_HD __host__ __device__ __forceinline__
#else
#define TESSERA_MCW1_HD static inline
#endif
#endif

// Reinterpret raw IEEE-754 float32 <-> uint32_t bits without aliasing UB.
TESSERA_MCW1_HD float mcw1_bits_to_f32(uint32_t u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    union { uint32_t u; float f; } v;
    v.u = u;
    return v.f;
#endif
}

TESSERA_MCW1_HD uint32_t mcw1_f32_to_bits(float f) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(f);
#else
    union { uint32_t u; float f; } v;
    v.f = f;
    return v.u;
#endif
}

// Extract the 4*k-bit little-endian label of block `blk` from a 4-byte-aligned row stream.
// Requires k in [1, 8] (bits <= 32, so sh + bits <= 63 < 64: at most 2 u32 words, branch-free)
// and at least 16 zero-guard bytes after the last row's label bytes.
TESSERA_MCW1_HD uint32_t mcw1_extract_label(const uint8_t* row_labels, int blk, int k) {
    const uint32_t bits = (uint32_t)(4 * k);
    const uint64_t bit = (uint64_t)(uint32_t)blk * (uint64_t)bits;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(row_labels) + (bit >> 5);
    const uint32_t sh = (uint32_t)(bit & 31u);
    const uint64_t pair = ((uint64_t)w[1] << 32) | (uint64_t)w[0];
    const uint32_t mask = 0xFFFFFFFFu >> (32u - bits);
    return (uint32_t)(pair >> sh) & mask;
}

// Label -> S (x = S / 2^B). Returns B. Valid for k in [1, 8].
TESSERA_MCW1_HD int mcw1_synth(uint32_t L, int k, int32_t S[8]) {
    const int m = k >> 1;
    const int32_t mask = (1 << m) - 1;
    int32_t u[8], R[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        u[i] = (int32_t)(L >> (m * i)) & mask;
    }
    if (k & 1) {
        const int32_t h = (int32_t)(L >> (8 * (m & 3)));
        u[0] += (h & 1) << m;
        u[1] += ((h >> 1) & 1) << m;
        u[3] += ((h >> 2) & 1) << m;
        u[6] += ((h >> 3) & 1) << m;
    }
    R[0] = u[0];
#pragma unroll
    for (int i = 1; i < 7; ++i) {
        R[i] = u[0] + 2 * u[i];
    }
    R[7] = u[0] - 2 * (u[1] + u[2] + u[3] + u[4] + u[5] + u[6]) + 4 * u[7];
    if (!(k & 1)) {
#pragma unroll
        for (int i = 0; i < 8; ++i) S[i] = R[i];
        return m + 1;
    }
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
        S[j] = R[j] + R[j + 1];
        S[j + 1] = R[j] - R[j + 1];
    }
    return m + 2;
}

// Normative form (WIRE.md §4 step 4): two candidates, two squared distances.
// out = 2^B * (x - Q_E8(x)). Kept for exhaustive on-device parity verification.
TESSERA_MCW1_HD void mcw1_residual_ref(const int32_t S[8], int B, int32_t out[8]) {
    const int32_t half = 1 << (B - 1);
    const int32_t full = 1 << B;
    int32_t e0[8], e1[8];
    int64_t d0 = 0, d1 = 0;

    int32_t par0 = 0, best0 = -1;
    int j0 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int32_t f = (S[i] + half) >> B;
        e0[i] = S[i] - f * full;
        par0 ^= f & 1;
        const int32_t a = e0[i] < 0 ? -e0[i] : e0[i];
        if (a > best0) { best0 = a; j0 = i; }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (par0 && i == j0) e0[i] += e0[i] >= 0 ? -full : full;
        d0 += (int64_t)e0[i] * (int64_t)e0[i];
    }

    int32_t par1 = 0, best1 = -1;
    int j1 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int32_t f = S[i] >> B;
        e1[i] = S[i] - f * full - half;
        par1 ^= f & 1;
        const int32_t a = e1[i] < 0 ? -e1[i] : e1[i];
        if (a > best1) { best1 = a; j1 = i; }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (par1 && i == j1) e1[i] += e1[i] >= 0 ? -full : full;
        d1 += (int64_t)e1[i] * (int64_t)e1[i];
    }

    const int use1 = (d1 < d0) || (d1 == d0 && e1[0] > e0[0]);
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = use1 ? e1[i] : e0[i];
}

// Kernel form: zero multiply, zero second candidate, bit-identical to mcw1_residual_ref.
// With e = sign-extended low B bits of S and A = |e|:
//   candidate 1 residual = e - half*sgn(e), |.| = half - A
//   D1 - D0 = full * (2*full - sum(A) + 2*odd1*min(A) - 2*odd0*(half - max(A)))
TESSERA_MCW1_HD void mcw1_residual(const int32_t S[8], int B, int32_t out[8]) {
    const int32_t half = 1 << (B - 1);
    const int32_t full = 1 << B;
    const int sh = 32 - B;
    int32_t e[8];
    int32_t sum = 0, amax = -1, amin = full, par1 = 0, neg = 0;
    int jmax = 0, jmin = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        e[i] = (int32_t)((uint32_t)S[i] << sh) >> sh;
        const int32_t a = e[i] < 0 ? -e[i] : e[i];
        sum += a;
        if (a > amax) { amax = a; jmax = i; }
        if (a < amin) { amin = a; jmin = i; }
        par1 ^= S[i] >> B;
        neg ^= (e[i] < 0);
    }
    par1 &= 1;
    const int32_t par0 = par1 ^ neg;
    const int32_t delta = 2 * full - sum + (par1 ? 2 * amin : 0) - (par0 ? 2 * (half - amax) : 0);
    const int32_t s0 = e[0] >= 0 ? 1 : -1;
    const int32_t v0_0 = (par0 && jmax == 0) ? (e[0] - full * s0) : e[0];
    const int32_t v1_0 = (par1 && jmin == 0) ? (e[0] + half * s0) : (e[0] - half * s0);
    const int sel = (delta < 0) || (delta == 0 && v1_0 > v0_0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int32_t s = e[i] >= 0 ? 1 : -1;
        const int32_t v0 = (par0 && i == jmax) ? (e[i] - full * s) : e[i];
        const int32_t v1 = (par1 && i == jmin) ? (e[i] + half * s) : (e[i] - half * s);
        out[i] = sel ? v1 : v0;
    }
}

// Label -> n = 2z (canonical coset point in doubled coordinates).
TESSERA_MCW1_HD void mcw1_decode(uint32_t L, int k, int32_t n[8]) {
    int32_t S[8], r[8];
    const int B = mcw1_synth(L, k, S);
    mcw1_residual(S, B, r);
    if (!(k & 1)) {
#pragma unroll
        for (int i = 0; i < 8; ++i) n[i] = r[i];
        return;
    }
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
        n[j] = (r[j] + r[j + 1]) >> 1;
        n[j + 1] = (r[j] - r[j + 1]) >> 1;
    }
}

// Normative two-candidate decode for verification tests.
TESSERA_MCW1_HD void mcw1_decode_ref(uint32_t L, int k, int32_t n[8]) {
    int32_t S[8], r[8];
    const int B = mcw1_synth(L, k, S);
    mcw1_residual_ref(S, B, r);
    if (!(k & 1)) {
#pragma unroll
        for (int i = 0; i < 8; ++i) n[i] = r[i];
        return;
    }
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
        n[j] = (r[j] + r[j + 1]) >> 1;
        n[j + 1] = (r[j] - r[j + 1]) >> 1;
    }
}

// n += 2 * T_k * C, with c2 = 2C (signed multiplication avoids C++17 negative-left-shift UB).
TESSERA_MCW1_HD void mcw1_add_carry(int32_t n[8], const int32_t c2[8], int k) {
    const int32_t s = 1 << (k >> 1);
    if (!(k & 1)) {
#pragma unroll
        for (int i = 0; i < 8; ++i) n[i] += c2[i] * s;
        return;
    }
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
        n[j] += (c2[j] + c2[j + 1]) * s;
        n[j + 1] += (c2[j] - c2[j + 1]) * s;
    }
}

// Root code 0..239 -> c2 = 2C. Pure register constants, zero dynamic array indexing (0 spills).
#define TESSERA_MCW1_P8(a, b, c, d, e, f, g, h) \
    ((uint64_t)(a) | ((uint64_t)(b) << 3) | ((uint64_t)(c) << 6) | ((uint64_t)(d) << 9) | \
     ((uint64_t)(e) << 12) | ((uint64_t)(f) << 15) | ((uint64_t)(g) << 18) | ((uint64_t)(h) << 21))
#define TESSERA_MCW1_P16(a, b) ((a) | ((b) << 24))

TESSERA_MCW1_HD void mcw1_root(int code, int32_t c2[8]) {
    if (code < 112) {
        const int p = code >> 2;
        const int o = 3 * (p & 15);
        const uint64_t ti = p < 16
            ? TESSERA_MCW1_P16(TESSERA_MCW1_P8(0, 0, 0, 0, 0, 0, 0, 1), TESSERA_MCW1_P8(1, 1, 1, 1, 1, 2, 2, 2))
            : TESSERA_MCW1_P16(TESSERA_MCW1_P8(2, 2, 3, 3, 3, 3, 4, 4), TESSERA_MCW1_P8(4, 5, 5, 6, 0, 0, 0, 0));
        const uint64_t tj = p < 16
            ? TESSERA_MCW1_P16(TESSERA_MCW1_P8(1, 2, 3, 4, 5, 6, 7, 2), TESSERA_MCW1_P8(3, 4, 5, 6, 7, 3, 4, 5))
            : TESSERA_MCW1_P16(TESSERA_MCW1_P8(6, 7, 4, 5, 6, 7, 5, 6), TESSERA_MCW1_P8(7, 6, 7, 7, 0, 0, 0, 0));
        const int i = (int)(ti >> o) & 7;
        const int j = (int)(tj >> o) & 7;
        const int32_t a = (code & 1) ? -2 : 2;
        const int32_t b = (code & 2) ? -2 : 2;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            c2[t] = (t == i) ? a : ((t == j) ? b : 0);
        }
        return;
    }
    const int s = code - 112;
    int par = 0;
#pragma unroll
    for (int t = 0; t < 7; ++t) {
        const int bit = (s >> t) & 1;
        par ^= bit;
        c2[t] = bit ? -1 : 1;
    }
    c2[7] = par ? -1 : 1;
}

// IEEE-754 FP16 bits -> FP32 bits (exact across all 65,536 bit patterns, incl. subnormals).
TESSERA_MCW1_HD uint32_t mcw1_half_bits(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 31u;
    uint32_t f = h & 1023u;
    if (e == 0u) {
        if (!f) return s;
        while (!(f & 1024u)) { f <<= 1; --e; }
        return s | ((e + 113u) << 23) | ((f & 1023u) << 13);
    }
    return s | ((e == 31u ? 255u : e + 112u) << 23) | (f << 13);
}

// IEEE-754 FP32 bits -> BF16 bits, round to nearest even (WIRE.md amendment A4).
TESSERA_MCW1_HD uint16_t mcw1_bf16_bits(uint32_t u) {
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16) | 0x0040u);  // quiet NaN
    }
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

#endif  // TESSERA_MCW1_BLOCK_CUH
