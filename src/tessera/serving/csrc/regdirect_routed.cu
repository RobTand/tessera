// The register-direct routed window kernel (eng-regdirect-build, stage 1).
//
// WHAT IT COMPUTES.  T-8 (E4M3 grid, 14-bit window) routed gate/up with the
// SwiGLU epilogue (MODE 0) and routed down (MODE 2), from the FRAGMENT-ORDER
// wire that ``tessera.fragment_wire`` builds at load from the unit's on-disk
// column streams.  Weight w[n][k] is table[state], where state is the last 14
// bits of column k's MSB-first stream (rate R bits per row) ending after row n,
// starting from the column's stored start state.
//
// HOW IT DECODES.  The weight is the A operand of mma.sync m16n8k32 E4M3.  A
// warp owns 16 rows (tile rows g and g + 8 are rows 2g and 2g + 1) and walks K;
// lane (g, t) decodes its two rows of eight columns straight into its A
// fragment.  A row's window reaches into the preceding rows: lanes g - 1,
// g - 2 (and g - 3 for R2) via shuffles, and for the leading lane-groups
// (g < 3 for R2, g < 2 for R3..R5) the previous 16-row block's trailing lanes
// (one load of that unit, or of the history unit in front of tile 0).  No
// decoded weight passes through shared memory; there is no producer warp and
// no barrier per k-step.
//
// UNIT GROUPS.  A fragment unit carries two pair groups p in {0, 1}.  MODE 0:
// p is the projection (gate, up) over the SAME 32 columns.  MODE 2: p is a
// second group of 32 columns of the one down projection, and the two groups'
// products add into one output.  Either way a unit k-step is one rate.
//
// RATES.  Each expert has a rate profile: k-step slots [0, ksa) at RA, then
// [ksa, KS) at RB (RA == RB for a whole-bit expert).  The slots are the
// original k-steps sorted by rate; ``kperm`` maps a slot back, and the kernel
// gathers each activation chunk through it.  A task selects its expert's rate
// paths with a warp-uniform branch, so one launch serves every class.
//
// SCHEDULE.  A decode work unit is (superblock item, 128-row tile, K part).  The
// launch covers the absolute interval [item_off[e0] * U, item_off[e1] * U)
// with U = NT * P, split statically by CTA index (no claim counter).  With
// P > 1 each part writes fp32 partials and the last part to arrive sums them
// in part order (deterministic) and resets its counter.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cmath>
#include <type_traits>
#include <limits>

namespace {

// Preserve the ordinary FP32 order and signed zero. If an intermediate
// overflows, restart from both dots and apply all scales before narrowing.
__device__ __forceinline__ float scaled_fp8(float hi, float a, float w, float lo = 0.f,
                                            float b = 0.f, float route = 1.f) {
    float sum = __fmul_rn(hi, a);
    if ((lo != 0.f && b != 0.f) || !isfinite(lo) || !isfinite(b))
        sum = __fmaf_rn(lo, b, sum);
    const float y = __fmul_rn(sum, w);
    if (!isfinite(y) && isfinite(w) && isfinite(hi) && isfinite(a) && isfinite(lo) && isfinite(b))
        return float((double(hi) * a + double(lo) * b) * w * route);
    return __fmul_rn(y, route);
}

// -89 is the first BF16 gate for which expf(-g) overflows.
__device__ __forceinline__ __nv_bfloat16 swiglu_bf16(float g, float u) {
    if (g >= 18.f) return __float2bfloat16_rn(__fmul_rn(g, u));
    if (g <= -89.f && isfinite(g)) {
        if (g < -186.f) return __float2bfloat16_rn(__fmul_rn(-0.f, u));
        float e = expf(__fmul_rn(g, 0.25f));
        float p = __fmul_rn(__fmul_rn(__fmul_rn(__fmul_rn(u, e), e), e), __fmul_rn(e, g));
        float ap = fabsf(p);
        if (ap < 0x1p-135f) return __float2bfloat16_rn(__fmul_rn(-0.f, u));
        int low16 = int(__float_as_uint(p) & 0xffffu);
        if (ap >= 0x1p-126f && abs(low16 - 0x8000) > 128) return __float2bfloat16_rn(p);
        const double ed = exp(double(g));
        return __double2bfloat16((double(g) * u) * ed / (1.0 + ed));
    }
    return __float2bfloat16_rn(__fmul_rn(__fdiv_rn(g, 1.f + expf(-g)), u));
}

constexpr int WARPS = 8;
constexpr int THREADS = WARPS * 32;
constexpr int BLOCK_ROWS = 16;
constexpr int TILE = WARPS * BLOCK_ROWS;        // 128 rows per task
constexpr int KSTEP = 32;                       // columns per pair group per unit k-step
constexpr int WIN = 14;
constexpr int TAB = 1 << WIN;
constexpr int MIN_RATE = 2;
constexpr int MAX_RATE = 5;
constexpr int KS_MAX = 256;                     // unit k-steps per expert (K = 8192 gate/up; K = 7168 is 224)
constexpr int XKC = 4;                          // prefill: unit k-steps per staged activation chunk
constexpr uint32_t FULL = 0xffffffffu;

// Matches tessera.fragment_wire.history_lanes(R): 12 lanes (20..31) for R2, 8 lanes (24..31) for R3..R5.
__host__ __device__ constexpr int hist_lanes_of(int R) { return R == 2 ? 12 : 8; }
__host__ __device__ constexpr bool supported_rate(int R) { return R >= MIN_RATE && R <= MAX_RATE; }
// min(R * hist_lanes_of(R)) over R in {2, 3, 4, 5}: 2 * 12 == 3 * 8 == 24.
constexpr int MIN_HIST_WORDS_PER_SLOT = 24;

struct Params {
    const uint32_t* wire;          // fragment words, all experts
    const int64_t* expert_word0;   // [E] word offset of the expert's tile 0, slot 0
    const uint32_t* hist;          // history words, all experts
    const int64_t* expert_hist0;   // [E] word offset of the expert's history block
    const int32_t* rate;           // [E] RA | RB << 4 | ksa << 8
    const int16_t* kperm;          // [E][KS * NG] slot group -> original 32-column group
    const uint8_t* table;          // [E][NTAB][TAB]
    const float* wscale;           // [E][NTAB][N]
    const uint8_t* x;              // activations [rows + 1][Kx], row xzero / Kx is zero
    const float* a_scale;          // [rows]
    const uint8_t* x_lo;           // optional residual codes, with the same sentinel row
    const float* a_scale_lo;       // optional residual scales
    const int32_t* offsets;        // [E + 1] absolute route offsets
    const int32_t* sorted;         // [routes] flat route ids, expert-sorted
    const float* rw;               // [routes] route weights in sorted order (MODE 2)
    const int32_t* item_off;       // [E + 1] superblock prefix
    uint16_t* out;                 // MODE 0: [routes][N] at sorted pos; MODE 2: at flat id
    float* part;                   // [tile][part][projection][4][thread]
    int32_t* arrive;               // [items * NT]
    uint8_t* dump;                 // DUMP: [E][NTAB][N][Kx]
    const uint8_t* zeros;          // >= 4 KB of zeros
    int64_t wire_words;            // total uint32 words in wire
    int64_t hist_words;            // total uint32 words in hist
    int e0, e1;                    // the launch's experts [e0, e1)
    int E, Kx, N, KS, NT, top_k, P, out_stride, a_row_mode, mul_weight, l2_hint, xzero;
    float limit;
};

template <int MODE> struct Mode {
    static constexpr int NG = MODE == 0 ? 1 : 2;      // activation column groups per unit k-step
    static constexpr int NTAB = MODE == 0 ? 2 : 1;    // tables (and scale rows) per expert
};

__device__ __forceinline__ void mma16832_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return __byte_perm(__byte_perm(a, b, 0x0040), __byte_perm(c, d, 0x0040), 0x5410);
}
__device__ __forceinline__ uint16_t bf16_bits_rn(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float bf16_bits_to_f32(uint32_t bits) { return __uint_as_float(bits << 16); }

template <int R, int LEN>
__device__ __forceinline__ uint32_t field(const uint32_t (&W)[R], int off) {
    const int wi = off >> 5, bo = off & 31;
    constexpr uint32_t MASK = (1u << LEN) - 1u;
    if (bo + LEN <= 32) return (W[wi] >> (32 - bo - LEN)) & MASK;
    const int wi1 = wi + 1 < R ? wi + 1 : wi;
    return __funnelshift_r(W[wi1], W[wi], 64 - bo - LEN) & MASK;
}

// L2 eviction policies: the wire is streamed once (evict_first); the activation
// rows are re-read by every row tile of an expert (evict_last).
__device__ __forceinline__ uint64_t l2_policy(int kind) {
    uint64_t pol;
    if (kind == 1) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    else if (kind == 2) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ uint32_t ld_nc(const uint32_t* q, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(q), "l"(pol));
    return v;
}
__device__ __forceinline__ uint2 ld_nc2(const uint8_t* q, uint64_t pol) {
    uint2 v;
    asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;" : "=r"(v.x), "=r"(v.y) : "l"(q), "l"(pol));
    return v;
}
// No L2::cache_hint on cp.async: that form raised cudaErrorIllegalInstruction
// on GB10 (eng-regdirect-killtest, PB 103c919a52f0).
__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gsrc) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint64_t s = static_cast<uint64_t>(__cvta_generic_to_global(gsrc));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(s) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

// Both pair groups of one unit k-step: the multi-group context of each column
// gives the 14-bit windows of rows 2g (c >> R) and 2g + 1 (c), looked up in
// the group's table.
template <int R, int PG>
__device__ __forceinline__ void decode_group(const uint32_t (&o)[R], const uint32_t (&p1)[R],
                                             const uint32_t (&pp)[R], const uint32_t (&ppp)[R],
                                             const uint8_t* tab, uint32_t (&a)[4]) {
    uint32_t v0[8], v1[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int q = PG * 8 + j;
        uint32_t c;
        if constexpr (R == 4) {
            const int w = q >> 2, b = 3 - (q & 3);     // a pair is one byte, MSB-first
            const uint32_t lo = __byte_perm(o[w], p1[w], b | ((4 + b) << 4));
            c = __byte_perm(lo, pp[w], 0x0010 | ((4 + b) << 8));
        } else if constexpr (R == 2) {
            const int off = q * 4;
            c = (field<2, 4>(ppp, off) << 12) | (field<2, 4>(pp, off) << 8)
              | (field<2, 4>(p1, off) << 4) | field<2, 4>(o, off);
        } else if constexpr (R == 5) {
            // p1 (10b) | o (10b) = 20 bits covers both 14-bit windows (bits [18:5] and [13:0]).
            const int off = q * 10;
            c = (field<5, 10>(p1, off) << 10) | field<5, 10>(o, off);
        } else {
            const int off = q * 2 * R;
            c = (field<R, 2 * R>(pp, off) << (4 * R)) | (field<R, 2 * R>(p1, off) << (2 * R)) | field<R, 2 * R>(o, off);
        }
        v0[j] = tab[(c >> R) & (TAB - 1)];
        v1[j] = tab[c & (TAB - 1)];
    }
    a[0] = pack4(v0[0], v0[1], v0[2], v0[3]);
    a[1] = pack4(v1[0], v1[1], v1[2], v1[3]);
    a[2] = pack4(v0[4], v0[5], v0[6], v0[7]);
    a[3] = pack4(v1[4], v1[5], v1[6], v1[7]);
}

// The history pairs of words [W0, W1] for one unit k-step:
// - R2: ppp (g - 3), pp (g - 2), p1 (g - 1), from bb at g < 3 (previous block's lanes 20..31).
// - R3/R4: pp (g - 2), p1 (g - 1), from bb at g < 2 (previous block's lanes 24..31).
// - R5: p1 (g - 1) only, from bb at g == 1 via dn4 (previous block's lanes 28..31).
template <int R, int W0, int W1>
__device__ __forceinline__ void history_range(const uint32_t (&o)[R], const uint32_t (&bb)[R], int g,
                                              uint32_t (&p1)[R], uint32_t (&pp)[R], uint32_t (&ppp)[R]) {
    #pragma unroll
    for (int i = W0; i <= W1; ++i) {
        const uint32_t up4 = __shfl_up_sync(FULL, o[i], 4);
        const uint32_t dn4 = __shfl_down_sync(FULL, bb[i], 4);
        if constexpr (R == 2) {
            const uint32_t up8 = __shfl_up_sync(FULL, o[i], 8);
            const uint32_t up12 = __shfl_up_sync(FULL, o[i], 12);
            const uint32_t dn8 = __shfl_down_sync(FULL, bb[i], 8);
            ppp[i] = g < 3 ? bb[i] : up12;
            pp[i] = g < 2 ? dn4 : up8;
            p1[i] = g == 0 ? dn8 : up4;
        } else if constexpr (R == 5) {
            p1[i] = g == 0 ? dn4 : up4;
        } else {
            const uint32_t up8 = __shfl_up_sync(FULL, o[i], 8);
            pp[i] = g < 2 ? bb[i] : up8;
            p1[i] = g == 0 ? dn4 : up4;
        }
    }
}

template <int R>
__device__ __forceinline__ void history(const uint32_t (&o)[R], const uint32_t (&bb)[R], int g,
                                        uint32_t (&p1)[R], uint32_t (&pp)[R], uint32_t (&ppp)[R]) {
    history_range<R, 0, R - 1>(o, bb, g, p1, pp, ppp);
}

// Where a lane reads its own words and its boundary words in one rate segment.
struct SegPtr {
    const uint32_t* own;
    const uint32_t* bnd;
    long ostride, bstride;   // words per unit k-step
    int bistride;            // words between word i and i + 1 of the boundary lane
};
template <int R>
__device__ __forceinline__ SegPtr seg_ptr(const Params& p, const uint32_t* seg, long seg_tile_words,
                                          const uint32_t* hseg, int T, int warp, int lane, int g, int t) {
    constexpr int UNIT = WARPS * R * 32;
    constexpr int H = hist_lanes_of(R);
    constexpr int H_GROUPS = H / 4;                  // 3 for R2 (lanes 20..31), 2 for R3..R5 (lanes 24..31)
    SegPtr s;
    s.own = seg + (long)T * seg_tile_words + warp * R * 32 + lane;
    s.ostride = UNIT;
    s.bnd = reinterpret_cast<const uint32_t*>(p.zeros) + lane;
    s.bstride = 0;
    s.bistride = 32;
    if (g < H_GROUPS) {
        const int bl = (g + (8 - H_GROUPS)) * 4 + t;
        if (warp > 0) { s.bnd = seg + (long)T * seg_tile_words + (warp - 1) * R * 32 + bl; s.bstride = UNIT; }
        else if (T > 0) { s.bnd = seg + (long)(T - 1) * seg_tile_words + (WARPS - 1) * R * 32 + bl; s.bstride = UNIT; }
        else { s.bnd = hseg + g * 4 + t; s.bstride = R * H; s.bistride = H; }
    }
    return s;
}

// ---------------------------------------------------------------- decode path
// The decode path prefetches activations with the wire (depth D).
template <int R, int MODE, int D, bool DUMP>
__device__ __forceinline__ void kseg_reg(const Params& p, const SegPtr& sp, int s0, int s1, int slot0,
                                         const int16_t* kp, const uint8_t* xrow, uint64_t pol_w, uint64_t pol_x,
                                         int g, int t, int e, int n0, bool dump_item, const uint8_t* tab, float (&acc)[Mode<MODE>::NTAB][4]) {
    constexpr int NG = Mode<MODE>::NG;
    if (s0 >= s1) return;
    uint32_t wb[D][R], bb[D][R];
    uint2 xb[D][NG];
    // unconditional loads: a conditional load (or a select on its result) makes
    // ptxas copy the register at once, which waits for the load and voids the ring
    auto load = [&](int d, int s) {
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            wb[d][i] = ld_nc(sp.own + (long)s * sp.ostride + i * 32, pol_w);
            bb[d][i] = ld_nc(sp.bnd + (long)s * sp.bstride + i * sp.bistride, pol_w);
        }
        #pragma unroll
        for (int pg = 0; pg < NG; ++pg)
            xb[d][pg] = ld_nc2(xrow + (int)kp[(slot0 + s) * NG + pg] * KSTEP + 8 * t, pol_x);
    };
    #pragma unroll
    for (int d = 0; d < D; ++d) load(d, min(s0 + d, s1 - 1));
    for (int s = s0; s < s1; s += D) {
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            const bool live = s + d < s1;
            uint32_t o[R], p1[R] = {}, pp[R] = {}, ppp[R] = {}, bv[R];
            #pragma unroll
            for (int i = 0; i < R; ++i) { o[i] = wb[d][i]; bv[i] = bb[d][i]; }
            history<R>(o, bv, g, p1, pp, ppp);
            uint2 xs[NG];
            #pragma unroll
            for (int pg = 0; pg < NG; ++pg) xs[pg] = xb[d][pg];
            load(d, min(s + d + D, s1 - 1));
            if (!live) continue;
            uint32_t a[2][4];
            decode_group<R, 0>(o, p1, pp, ppp, tab, a[0]);
            decode_group<R, 1>(o, p1, pp, ppp, tab + (MODE == 0 ? TAB : 0), a[1]);
            if (DUMP && dump_item) {
                #pragma unroll
                for (int pg = 0; pg < 2; ++pg) {
                    const int proj = MODE == 0 ? pg : 0;
                    const int cg = kp[(slot0 + s + d) * NG + (MODE == 0 ? 0 : pg)];
                    uint8_t* row0 = p.dump + (((long)e * Mode<MODE>::NTAB + proj) * p.N + n0 + 2 * g) * p.Kx + cg * KSTEP + 8 * t;
                    *reinterpret_cast<uint2*>(row0) = make_uint2(a[pg][0], a[pg][2]);
                    *reinterpret_cast<uint2*>(row0 + p.Kx) = make_uint2(a[pg][1], a[pg][3]);
                }
            }
            mma16832_e4m3(acc[0], a[0], xs[0].x, xs[0].y);
            // MODE 2: both column groups add into one output (the prefill path's order too)
            mma16832_e4m3(acc[Mode<MODE>::NTAB - 1], a[1], xs[NG - 1].x, xs[NG - 1].y);
        }
    }
}

// The epilogue of one lane: rows n0 + 2g (c = h) and n0 + 2g + 1 (c = 2 + h)
// at route 2t + h of route tile rt.
template <int MODE, bool TWO_TERM = false>
__device__ __forceinline__ void epilogue(const Params& p, int e, int r0, int cnt, int n0, int g, int t, int rt,
                                         const float (&a0)[4], const float (&a1)[4]) {
    const float* ws0 = p.wscale + ((long)e * Mode<MODE>::NTAB) * p.N;
    const float* ws1 = ws0 + (MODE == 0 ? p.N : 0);
    const float s00 = ws0[n0 + 2 * g], s01 = ws0[n0 + 2 * g + 1];
    const float s10 = ws1[n0 + 2 * g], s11 = ws1[n0 + 2 * g + 1];
    // Every lane supplies its value before the route predicate excludes the upper columns.
    float lo0[4], lo1[4];
    if constexpr (TWO_TERM) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            lo0[c] = __shfl_down_sync(FULL, a0[c], 2);
            if constexpr (MODE == 0) lo1[c] = __shfl_down_sync(FULL, a1[c], 2);
        }
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        if constexpr (TWO_TERM) if (t >= 2) continue;
        const int i = rt * (TWO_TERM ? 4 : 8) + 2 * t + h;
        if (i >= cnt) continue;
        const int pos = r0 + i;
        const int flat = p.sorted[pos];
        const int arow = p.a_row_mode == 1 ? pos : (p.a_row_mode == 0 ? flat / p.top_k : flat);
        const float a_s = p.a_scale[arow];
        const float s_lo = TWO_TERM ? p.a_scale_lo[arow] : 0.f;
        auto scaled = [&](float hi, const float* lo, int c, float ws) {
            const float route = MODE != 0 && p.mul_weight ? p.rw[pos] : 1.f;
            return scaled_fp8(hi, a_s, ws, TWO_TERM ? lo[c] : 0.f, s_lo, route);
        };
        uint32_t packed = 0;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if constexpr (MODE == 0) {
                float gv = scaled(a0[2 * r + h], lo0, 2 * r + h, r ? s01 : s00);
                float uv = scaled(a1[2 * r + h], lo1, 2 * r + h, r ? s11 : s10);
                float gf = bf16_bits_to_f32(bf16_bits_rn(gv));
                float uf = bf16_bits_to_f32(bf16_bits_rn(uv));
                if (!isnan(gf)) gf = fminf(gf, p.limit);
                if (!isnan(uf)) uf = fmaxf(fminf(uf, p.limit), -p.limit);
                packed |= uint32_t(__bfloat16_as_ushort(swiglu_bf16(gf, uf))) << (16 * r);
            } else {
                float y = scaled(a0[2 * r + h], lo0, 2 * r + h, r ? s01 : s00);   // both groups are in a0
                packed |= (uint32_t)bf16_bits_rn(y) << (16 * r);
            }
        }
        const long row = MODE == 0 ? (long)pos : (long)flat;
        *reinterpret_cast<uint32_t*>(p.out + row * p.out_stride + n0 + 2 * g) = packed;
    }
}

// Task decomposition shared by both paths.
struct Task { int e, item, T, part, r0, cnt; };
__device__ __forceinline__ Task task_of(const Params& p, long u, int sb, int tiles, int parts) {
    Task k;
    k.part = (int)(u % parts);
    const long rest = u / parts;
    k.T = (int)(rest % tiles);
    k.item = (int)(rest / tiles);
    int lo = p.e0, hi = p.e1;                 // largest e in [e0, e1) with item_off[e] <= item
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (p.item_off[mid] <= k.item) lo = mid; else hi = mid;
    }
    k.e = lo;
    k.r0 = p.offsets[k.e] + (k.item - p.item_off[k.e]) * sb;
    k.cnt = min(sb, p.offsets[k.e + 1] - k.r0);
    return k;
}

// The expert's tables (2 x 16 KB or 16 KB) and k-step permutation into shared memory.
template <int MODE>
__device__ __forceinline__ void load_expert(const Params& p, int e, uint8_t* smem_tab, int16_t* smem_kp) {
    constexpr int NTAB = Mode<MODE>::NTAB, NG = Mode<MODE>::NG;
    const uint4* src = reinterpret_cast<const uint4*>(p.table + (long)e * NTAB * TAB);
    uint4* dst = reinterpret_cast<uint4*>(smem_tab);
    #pragma unroll 4
    for (int i = threadIdx.x; i < NTAB * TAB / 16; i += THREADS) dst[i] = __ldg(src + i);
    for (int i = threadIdx.x; i < p.KS * NG; i += THREADS) smem_kp[i] = p.kperm[(long)e * p.KS * NG + i];
}

__device__ __forceinline__ void rate_of(const Params& p, int e, int& ra, int& rb, int& ksa) {
    const int v = p.rate[e];
    ra = v & 15;
    rb = (v >> 4) & 15;
    ksa = v >> 8;
}

// Validate expert plane bounds once per expert transition; callers break out on
// non-zero code so CUDA_KERNEL_ASSERT runs post-loop with zero live loop state.
__device__ __forceinline__ int check_expert_planes(const Params& p, int ra, int rb, int ksa,
                                                   int64_t word0, int64_t hist0) {
    if (!supported_rate(ra) || !supported_rate(rb)) return 1;
    if (ksa < 0 || ksa > p.KS) return 2;
    const int64_t tile_words = ((int64_t)ksa * ra + (int64_t)(p.KS - ksa) * rb) * WARPS * 32;
    const int64_t need_wire_e = (int64_t)p.NT * tile_words;
    if (word0 < 0 || need_wire_e > p.wire_words || word0 > p.wire_words - need_wire_e) return 3;
    const int64_t need_hist_e = (int64_t)ksa * ra * hist_lanes_of(ra)
                              + (int64_t)(p.KS - ksa) * rb * hist_lanes_of(rb);
    if (hist0 < 0 || need_hist_e > p.hist_words || hist0 > p.hist_words - need_hist_e) return 4;
    return 0;
}

// Each lane writes all its physical MMA columns. Its partner holds the low dots.
// The last part sums each column in K order before any lane reads its partner.
template <int SETS>
__device__ __forceinline__ bool finish_parts(const Params& p, long tile, int part,
                                              float (&acc)[SETS][4], int& last) {
    constexpr int stride = SETS * 4 * THREADS;
    float* base = p.part + tile * p.P * stride + threadIdx.x;
    #pragma unroll
    for (int a = 0; a < SETS; ++a)
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            __stcg(base + (long)part * stride + (a * 4 + c) * THREADS, acc[a][c]);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(p.arrive + tile, 1) == p.P - 1;
    __syncthreads();
    const bool finish = last;
    if (finish) {
        __threadfence();
        #pragma unroll
        for (int a = 0; a < SETS; ++a)
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float* src = base + (a * 4 + c) * THREADS;
                float sum = 0.f;
                for (int q = 0; q < p.P; ++q) sum += __ldcg(src + (long)q * stride);
                acc[a][c] = sum;
            }
        __syncthreads();
        if (threadIdx.x == 0) atomicExch(p.arrive + tile, 0);
    }
    return finish;
}

template <int MODE, bool DUMP, bool PAIRED>
__global__ void __launch_bounds__(THREADS, 2) rd_decode(Params p) {
    constexpr int D = 4;    // D: regdirect_routed.DECODE_DEPTH
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int16_t s_kp[KS_MAX * 2];
    __shared__ int s_last;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const long U = (long)p.NT * p.P;
    const long u_lo = (long)p.item_off[p.e0] * U, u_hi = (long)p.item_off[p.e1] * U;
    const long t0 = u_lo + (long)blockIdx.x * (u_hi - u_lo) / gridDim.x;
    const long t1 = u_lo + (long)(blockIdx.x + 1) * (u_hi - u_lo) / gridDim.x;
    int cur_e = -1;
    int bad_plane = 0;
    const uint64_t pol_w = l2_policy(p.l2_hint ? 1 : 0), pol_x = l2_policy(p.l2_hint ? 2 : 0);
    for (long u = t0; u < t1; ++u) {
        const Task k = task_of(p, u, PAIRED ? 4 : 8, p.NT, p.P);
        const int ks0 = (int)((long)k.part * p.KS / p.P);
        const int ks1 = (int)((long)(k.part + 1) * p.KS / p.P);
        const int n0 = k.T * TILE + warp * BLOCK_ROWS;
        int ra, rb, ksa;
        rate_of(p, k.e, ra, rb, ksa);
        const int64_t word0 = p.expert_word0[k.e];
        const int64_t hist0 = p.expert_hist0[k.e];
        if (k.e != cur_e) {
            bad_plane = check_expert_planes(p, ra, rb, ksa, word0, hist0);
            if (bad_plane) break;
            __syncthreads();
            load_expert<MODE>(p, k.e, smem, s_kp);
            __syncthreads();
            cur_e = k.e;
        }
        const int i = PAIRED ? g % 4 : g;
        const uint8_t* xbase = PAIRED && g >= 4 ? p.x_lo : p.x;
        const int pos = k.r0 + i;
        const int arow = i < k.cnt
            ? (p.a_row_mode == 1 ? pos : (p.a_row_mode == 0 ? p.sorted[pos] / p.top_k : p.sorted[pos])) : -1;
        const uint8_t* xrow = xbase + (arow >= 0 ? arow * p.Kx : p.xzero);
        float acc[Mode<MODE>::NTAB][4] = {};
        const uint32_t* w0 = p.wire + word0;
        const uint32_t* h0 = p.hist + hist0;
        // segment A: slots [0, ksa) at ra; segment B: [ksa, KS) at rb
        const long tileA = (long)ksa * WARPS * ra * 32, tileB = (long)(p.KS - ksa) * WARPS * rb * 32;
        const long tile_words = tileA + tileB;
        const bool dump_item = DUMP && k.item == p.item_off[k.e];
        auto run = [&](auto RC, const uint32_t* seg, const uint32_t* hseg, int a, int b, int slot0) {
            constexpr int RR = decltype(RC)::value;
            const SegPtr sp = seg_ptr<RR>(p, seg, tile_words, hseg, k.T, warp, lane, g, t);
            kseg_reg<RR, MODE, D, DUMP>(p, sp, a, b, slot0, s_kp, xrow, pol_w, pol_x, g, t, k.e, n0, dump_item, smem, acc);
        };
        #pragma unroll 1
        for (int seg_id = 0; seg_id < 2; ++seg_id) {
            const int r = seg_id == 0 ? ra : rb;
            const int a = seg_id == 0 ? ks0 : max(ks0, ksa) - ksa;
            const int b = seg_id == 0 ? min(ks1, ksa) : ks1 - ksa;
            if (a >= b) continue;
            const uint32_t* seg = seg_id == 0 ? w0 : w0 + tileA;
            const uint32_t* hseg = seg_id == 0 ? h0 : h0 + (long)ksa * ra * hist_lanes_of(ra);
            const int slot0 = seg_id == 0 ? 0 : ksa;
            switch (r) {
                case 2: run(std::integral_constant<int, 2>{}, seg, hseg, a, b, slot0); break;
                case 3: run(std::integral_constant<int, 3>{}, seg, hseg, a, b, slot0); break;
                case 4: run(std::integral_constant<int, 4>{}, seg, hseg, a, b, slot0); break;
                case 5: run(std::integral_constant<int, 5>{}, seg, hseg, a, b, slot0); break;
                default: break;
            }
        }

        if (p.P == 1 || finish_parts(p, (long)k.item * p.NT + k.T, k.part, acc, s_last))
            epilogue<MODE, PAIRED>(p, k.e, k.r0, k.cnt, n0, g, t, 0, acc[0], acc[Mode<MODE>::NTAB - 1]);
    }
    if (bad_plane && threadIdx.x == 0) {
        CUDA_KERNEL_ASSERT(bad_plane != 1 && "regdirect_routed: unsupported rate (expected 2..5)");
        CUDA_KERNEL_ASSERT(bad_plane != 2 && "regdirect_routed: ksa out of [0, KS]");
        CUDA_KERNEL_ASSERT(bad_plane != 3 && "regdirect_routed: expert_word0 out of wire bounds");
        CUDA_KERNEL_ASSERT(bad_plane != 4 && "regdirect_routed: expert_hist0 out of hist bounds");
    }
}

// --------------------------------------------------------------- prefill path
// Each physical tile holds eight single-term or four paired routes. The CTA stages the
// activation rows in shared memory once per XKC chunk (cp.async).
// SPLIT (gate/up at RT = 16): each warp owns one projection of one 16-row block,
// so it holds RT x 4 accumulators; a task is 64 rows; gate and up meet in shared
// memory after the K walk.  MODE 2 adds both column groups into one set.
template <int MODE, int RT, bool SPLIT> struct PF {
    static_assert(!SPLIT || MODE == 0, "only gate/up splits by projection");
    static constexpr int NG = Mode<MODE>::NG;
    static constexpr int SB = 8 * RT;                               // physical activation rows
    static constexpr int NACC = (MODE == 0 && !SPLIT) ? 2 : 1;      // accumulator sets per warp
    static constexpr int BLOCKS = SPLIT ? 4 : WARPS;                // 16-row blocks per task
    static constexpr int ROWS = BLOCKS * BLOCK_ROWS;
    // Bytes per staged row: the data plus 32 B, so the row stride is 8 words mod 32.  A lane
    // (g, t) reads 8 bytes at row g, word 2t: bank 8g + 2t, which no two lanes of a half-warp
    // share (a 16 B pad gave 4g + 2t: 2-way conflicts; NCU gpu-ncu-01, 450 M conflicts at M=4096).
    static constexpr int ROW = XKC * NG * KSTEP + 32;
    static constexpr int TABB = Mode<MODE>::NTAB * TAB;
    static constexpr int XBYTES = 2 * SB * ROW;
    static constexpr int SMEM = TABB + XBYTES;
    static_assert(!SPLIT || 4 * RT * 4 * 32 * 4 <= XBYTES, "the up exchange fits the staging buffers");
};

// Walks every K step of one rate segment with a depth-D wire ring.
// ``enter(slot)`` runs on every live slot in order: at a chunk start it waits
// for the chunk, syncs the CTA and stages the next chunk; it returns the staged
// chunk.  Every warp of the CTA walks the same slots, so the barrier is uniform.
// PRC: the split warp's projection (0 gate, 1 up), compile-time; its pairs lie in words
// [W0, W1] of the lane, and the warp loads and shuffles only those (-1: all words).
template <int R, int MODE, int RT, bool SPLIT, int D, bool DUMP, int PRC, class Enter>
__device__ __forceinline__ void kseg_xs(const Params& p, const SegPtr& sp, int steps, int slot0, Enter&& enter,
                                        uint64_t pol_w, int g, int t, int e, int n0, bool dump_item, const uint8_t* tab,
                                        int rt_live, const int16_t* kp, float (&acc)[PF<MODE, RT, SPLIT>::NACC][RT][4]) {
    using G = PF<MODE, RT, SPLIT>;
    constexpr int NG = G::NG;
    constexpr int W0 = PRC < 0 ? 0 : (PRC * 16 * R) / 32;
    constexpr int W1 = PRC < 0 ? R - 1 : ((PRC + 1) * 16 * R - 1) / 32;
    uint32_t wb[D][R], bb[D][R];
    auto load = [&](int d, int s) {
        #pragma unroll
        for (int i = W0; i <= W1; ++i) {
            wb[d][i] = ld_nc(sp.own + (long)s * sp.ostride + i * 32, pol_w);
            bb[d][i] = ld_nc(sp.bnd + (long)s * sp.bstride + i * sp.bistride, pol_w);
        }
    };
    #pragma unroll
    for (int d = 0; d < D; ++d) load(d, min(d, steps - 1));
    for (int s = 0; s < steps; s += D) {
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            const bool live = s + d < steps;
            uint32_t o[R] = {}, bv[R] = {}, p1[R] = {}, pp[R] = {}, ppp[R] = {};
            #pragma unroll
            for (int i = W0; i <= W1; ++i) { o[i] = wb[d][i]; bv[i] = bb[d][i]; }
            history_range<R, W0, W1>(o, bv, g, p1, pp, ppp);
            load(d, min(s + d + D, steps - 1));
            if (!live) continue;
            const int S = slot0 + s + d;
            const uint8_t* xc = enter(S);
            const uint8_t* xk = xc + (S % XKC) * NG * KSTEP + 8 * t;
            if constexpr (SPLIT) {
                constexpr int PR = PRC < 0 ? 0 : PRC;
                uint32_t a[4];
                decode_group<R, PR>(o, p1, pp, ppp, tab + PR * TAB, a);
                if (DUMP && dump_item) {
                    const int cg = kp[S];
                    uint8_t* row0 = p.dump + (((long)e * 2 + PR) * p.N + n0 + 2 * g) * p.Kx + cg * KSTEP + 8 * t;
                    *reinterpret_cast<uint2*>(row0) = make_uint2(a[0], a[2]);
                    *reinterpret_cast<uint2*>(row0 + p.Kx) = make_uint2(a[1], a[3]);
                }
                #pragma unroll
                for (int rt = 0; rt < RT; ++rt) {
                    if (rt < rt_live) {
                        const uint2 b0 = *reinterpret_cast<const uint2*>(xk + (rt * 8 + g) * G::ROW);
                        mma16832_e4m3(acc[0][rt], a, b0.x, b0.y);
                    }
                }
            } else {
                uint32_t a[2][4];
                decode_group<R, 0>(o, p1, pp, ppp, tab, a[0]);
                decode_group<R, 1>(o, p1, pp, ppp, tab + (MODE == 0 ? TAB : 0), a[1]);
                if (DUMP && dump_item) {
                    #pragma unroll
                    for (int pg = 0; pg < 2; ++pg) {
                        const int proj = MODE == 0 ? pg : 0;
                        const int cg = kp[S * NG + (MODE == 0 ? 0 : pg)];
                        uint8_t* row0 = p.dump + (((long)e * Mode<MODE>::NTAB + proj) * p.N + n0 + 2 * g) * p.Kx + cg * KSTEP + 8 * t;
                        *reinterpret_cast<uint2*>(row0) = make_uint2(a[pg][0], a[pg][2]);
                        *reinterpret_cast<uint2*>(row0 + p.Kx) = make_uint2(a[pg][1], a[pg][3]);
                    }
                }
                #pragma unroll
                for (int rt = 0; rt < RT; ++rt) {
                    if (rt < rt_live) {
                        const uint8_t* xr = xk + (rt * 8 + g) * G::ROW;
                        const uint2 b0 = *reinterpret_cast<const uint2*>(xr);
                        const uint2 b1 = *reinterpret_cast<const uint2*>(xr + (NG - 1) * KSTEP);
                        mma16832_e4m3(acc[0][rt], a[0], b0.x, b0.y);
                        mma16832_e4m3(acc[G::NACC - 1][rt], a[1], b1.x, b1.y);
                    }
                }
            }
        }
    }
}

template <int MODE, int RT, bool SPLIT, bool DUMP, bool PAIRED>
__global__ void __launch_bounds__(THREADS, 1) rd_prefill(Params p) {
    using G = PF<MODE, RT, SPLIT>;
    constexpr int NG = G::NG, columns = PAIRED ? 4 : 8;
    constexpr int CPR = XKC * NG * 2;                 // 16-byte copies per staged row
    constexpr int COPIES = G::SB * CPR / THREADS;     // per thread per chunk
    static_assert(G::SB * CPR % THREADS == 0, "copies split evenly");
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int16_t s_kp[KS_MAX * 2];
    uint8_t* xbase = smem + G::TABB;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int blk = SPLIT ? warp >> 1 : warp, pr = SPLIT ? warp & 1 : 0;   // warp-uniform role
    const int NTT = p.N / G::ROWS;
    const long u_lo = (long)p.item_off[p.e0] * NTT, u_hi = (long)p.item_off[p.e1] * NTT;
    const long t0 = u_lo + (long)blockIdx.x * (u_hi - u_lo) / gridDim.x;
    const long t1 = u_lo + (long)(blockIdx.x + 1) * (u_hi - u_lo) / gridDim.x;
    int cur_e = -1;
    int bad_plane = 0;
    const uint64_t pol_w = l2_policy(p.l2_hint ? 1 : 0);
    for (long u = t0; u < t1; ++u) {
        const Task k = task_of(p, u, columns * RT, NTT, 1);
        const int row0 = k.T * G::ROWS + blk * BLOCK_ROWS;    // this warp's 16 rows
        const int T128 = row0 / TILE, w128 = (row0 % TILE) / BLOCK_ROWS;
        int ra, rb, ksa;
        rate_of(p, k.e, ra, rb, ksa);
        const int64_t word0 = p.expert_word0[k.e];
        const int64_t hist0 = p.expert_hist0[k.e];
        if (k.e != cur_e) {
            bad_plane = check_expert_planes(p, ra, rb, ksa, word0, hist0);
            if (bad_plane) break;
        }
        int xrow[COPIES];
        #pragma unroll
        for (int c = 0; c < COPIES; ++c) {
            const int column = (threadIdx.x + c * THREADS) / CPR;
            const int i = PAIRED ? (column / 8) * 4 + column % 4 : column;
            const int pos = k.r0 + i;
            const int arow = i < k.cnt
                ? (p.a_row_mode == 1 ? pos : (p.a_row_mode == 0 ? p.sorted[pos] / p.top_k : p.sorted[pos])) : -1;
            xrow[c] = arow >= 0 ? arow * p.Kx : p.xzero;
        }
        const int rt_live = (k.cnt + columns - 1) / columns;
        __syncthreads();                       // the previous task no longer reads the buffers
        if (k.e != cur_e) { load_expert<MODE>(p, k.e, smem, s_kp); cur_e = k.e; }
        __syncthreads();                       // s_kp is visible before the first gather
        auto stage = [&](int c) {
            uint8_t* b = xbase + (c & 1) * G::SB * G::ROW;
            #pragma unroll
            for (int q = 0; q < COPIES; ++q) {
                const int idx = threadIdx.x + q * THREADS;
                const int i = idx / CPR, rem = idx % CPR;
                const int d = rem / (NG * 2), pg = (rem / 2) % NG, h = rem & 1;
                const int s = min(c * XKC + d, p.KS - 1);
                const int cg = s_kp[s * NG + pg];
                const uint8_t* x = PAIRED && (i & 4) ? p.x_lo : p.x;
                cp_async16(b + i * G::ROW + (d * NG + pg) * KSTEP + h * 16, x + xrow[q] + cg * KSTEP + h * 16);
            }
            cp_async_commit();
        };
        stage(0);
        float acc[G::NACC][RT][4] = {};
        const uint32_t* w0 = p.wire + word0;
        const uint32_t* h0 = p.hist + hist0;
        const long tileA = (long)ksa * WARPS * ra * 32, tileB = (long)(p.KS - ksa) * WARPS * rb * 32;
        const long tile_words = tileA + tileB;
        auto enter = [&](int S) -> const uint8_t* {
            const int c = S / XKC;
            if (S % XKC == 0) {
                cp_async_wait_all();
                __syncthreads();               // chunk c visible; chunk c - 1 no longer read
                if ((c + 1) * XKC < p.KS) stage(c + 1);
            }
            return xbase + (c & 1) * G::SB * G::ROW;
        };
        const bool dump_item = DUMP && k.item == p.item_off[k.e];
        auto run = [&](auto RC, const uint32_t* seg, const uint32_t* hseg, int steps, int slot0) {
            constexpr int RR = decltype(RC)::value;
            const SegPtr sp = seg_ptr<RR>(p, seg, tile_words, hseg, T128, w128, lane, g, t);
            if constexpr (SPLIT) {
                if (pr == 0) kseg_xs<RR, MODE, RT, SPLIT, XKC, DUMP, 0>(p, sp, steps, slot0, enter, pol_w, g, t, k.e, row0, dump_item,
                                                                       smem, rt_live, s_kp, acc);
                else kseg_xs<RR, MODE, RT, SPLIT, XKC, DUMP, 1>(p, sp, steps, slot0, enter, pol_w, g, t, k.e, row0, dump_item,
                                                               smem, rt_live, s_kp, acc);
            } else {
                kseg_xs<RR, MODE, RT, SPLIT, XKC, DUMP, -1>(p, sp, steps, slot0, enter, pol_w, g, t, k.e, row0, dump_item,
                                                           smem, rt_live, s_kp, acc);
            }
        };
        #pragma unroll 1
        for (int seg_id = 0; seg_id < 2; ++seg_id) {
            const int r = seg_id == 0 ? ra : rb;
            const int steps = seg_id == 0 ? ksa : p.KS - ksa;
            if (!steps) continue;
            const uint32_t* seg = seg_id == 0 ? w0 : w0 + tileA;
            const uint32_t* hseg = seg_id == 0 ? h0 : h0 + (long)ksa * ra * hist_lanes_of(ra);
            const int slot0 = seg_id == 0 ? 0 : ksa;
            switch (r) {
                case 2: run(std::integral_constant<int, 2>{}, seg, hseg, steps, slot0); break;
                case 3: run(std::integral_constant<int, 3>{}, seg, hseg, steps, slot0); break;
                case 4: run(std::integral_constant<int, 4>{}, seg, hseg, steps, slot0); break;
                case 5: run(std::integral_constant<int, 5>{}, seg, hseg, steps, slot0); break;
                default: break;
            }
        }
        if constexpr (SPLIT) {
            // up warps hand their accumulators to the gate warp of the same block
            cp_async_wait_all();
            __syncthreads();                   // no warp reads the staging buffers any more
            float* xw = reinterpret_cast<float*>(xbase) + blk * RT * 4 * 32;
            if (pr == 1) {
                #pragma unroll
                for (int rt = 0; rt < RT; ++rt)
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) xw[(rt * 4 + c) * 32 + lane] = acc[0][rt][c];
            }
            __syncthreads();
            if (pr == 0) {
                #pragma unroll
                for (int rt = 0; rt < RT; ++rt) {
                    if (rt < rt_live) {
                        float up[4];
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) up[c] = xw[(rt * 4 + c) * 32 + lane];
                        epilogue<MODE, PAIRED>(p, k.e, k.r0, k.cnt, row0, g, t, rt, acc[0][rt], up);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int rt = 0; rt < RT; ++rt)
                if (rt < rt_live) epilogue<MODE, PAIRED>(p, k.e, k.r0, k.cnt, row0, g, t, rt, acc[0][rt], acc[G::NACC - 1][rt]);
        }
    }
    if (bad_plane && threadIdx.x == 0) {
        CUDA_KERNEL_ASSERT(bad_plane != 1 && "regdirect_routed: unsupported rate (expected 2..5)");
        CUDA_KERNEL_ASSERT(bad_plane != 2 && "regdirect_routed: ksa out of [0, KS]");
        CUDA_KERNEL_ASSERT(bad_plane != 3 && "regdirect_routed: expert_word0 out of wire bounds");
        CUDA_KERNEL_ASSERT(bad_plane != 4 && "regdirect_routed: expert_hist0 out of hist bounds");
    }
}

template <int MODE, bool DUMP, bool PAIRED>
void launch_decode(const Params& p, int grid, cudaStream_t st) {
    rd_decode<MODE, DUMP, PAIRED><<<grid, THREADS, Mode<MODE>::NTAB * TAB, st>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <int MODE, int RT, bool SPLIT, bool DUMP, bool PAIRED>
void launch_prefill(const Params& p, int grid, cudaStream_t st) {
    auto k = rd_prefill<MODE, RT, SPLIT, DUMP, PAIRED>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, PF<MODE, RT, SPLIT>::SMEM));
    k<<<grid, THREADS, PF<MODE, RT, SPLIT>::SMEM, st>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <int MODE, int RT, bool SPLIT, bool DUMP, bool PAIRED>
int occupancy_prefill() {
    auto k = rd_prefill<MODE, RT, SPLIT, DUMP, PAIRED>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, PF<MODE, RT, SPLIT>::SMEM));
    int n = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, THREADS, PF<MODE, RT, SPLIT>::SMEM));
    return n;
}
template <int MODE, bool DUMP, bool PAIRED>
int occupancy_decode() {
    int n = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, rd_decode<MODE, DUMP, PAIRED>, THREADS, Mode<MODE>::NTAB * TAB));
    return n;
}

// One dispatch for both entries: route tiles RT (1 = the decode path, 8 or 16 = prefill).
// Gate/up at RT = 16 is the SPLIT variant.  ``p == nullptr`` returns the occupancy.
template <bool DUMP, bool PAIRED>
int run(int64_t mode, int64_t rt, const Params* p, int grid, cudaStream_t st) {
    const bool L = p != nullptr;
#define RD_DEC(M_) if (mode == M_ && rt == 1) { if (L) { launch_decode<M_, DUMP, PAIRED>(*p, grid, st); return 0; } return occupancy_decode<M_, DUMP, PAIRED>(); }
#define RD_PF(M_, RT_, S_) if (mode == M_ && rt == RT_) { if (L) { launch_prefill<M_, RT_, S_, DUMP, PAIRED>(*p, grid, st); return 0; } return occupancy_prefill<M_, RT_, S_, DUMP, PAIRED>(); }
    RD_DEC(0) RD_DEC(2) RD_PF(0, 8, false) RD_PF(0, 16, true) RD_PF(2, 8, false) RD_PF(2, 16, false)
#undef RD_DEC
#undef RD_PF
    TORCH_CHECK(false, "no instantiation for mode ", mode, " route tiles ", rt);
    return 0;
}

// Only out can have row padding. Check byte addresses so separate storage wrappers
// of the same allocation also agree about overlap.
bool overlaps(const at::Tensor& a, const at::Tensor& b) {
    if (!a.numel() || !b.numel()) return false;
    if (!b.is_contiguous()) return overlaps(b, a);
    const auto first = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto start = reinterpret_cast<uintptr_t>(b.data_ptr()), end = start + b.nbytes();
    if (end <= first) return false;
    if (a.is_contiguous()) return start < first + a.nbytes();
    const auto stride = a.stride(0) * a.element_size(), width = a.size(1) * a.element_size();
    if (start >= first + (a.size(0) - 1) * stride + width) return false;
    if (start <= first) return true;
    const auto offset = start - first;
    return offset % stride < width || end - first > (offset / stride + 1) * stride;
}

}  // namespace

int64_t blocks_per_sm(int64_t mode, int64_t route_tiles, bool dump, bool paired) {
    auto dispatch = dump ? (paired ? run<true, true> : run<true, false>)
                         : (paired ? run<false, true> : run<false, false>);
    return dispatch(mode, route_tiles, nullptr, 0, 0);
}

// The register-direct launch.  The routing front end owns the sorted routes,
// prefixes and the stream; this entry owns the geometry.  ``e0, e1`` bound the
// experts of the launch (one class, or every class); the work interval is
// [item_off[e0], item_off[e1]) x NT x P.
void forward(int64_t mode, int64_t route_tiles, bool dump,
             torch::Tensor wire, torch::Tensor expert_word0, torch::Tensor hist, torch::Tensor expert_hist0,
             torch::Tensor rate, torch::Tensor kperm, torch::Tensor table, torch::Tensor wscale,
             torch::Tensor x, torch::Tensor a_scale, torch::Tensor offsets, torch::Tensor sorted,
             torch::Tensor rw, torch::Tensor item_off, int64_t e0, int64_t e1,
             torch::Tensor out, torch::Tensor part, torch::Tensor arrive, torch::Tensor dump_buf,
             torch::Tensor zeros, int64_t KS, int64_t top_k, int64_t P, int64_t a_row_mode, bool mul_weight,
             double limit, bool l2_hint, int64_t grid, const pybind11::args& residual) {
    TORCH_CHECK(wire.is_cuda(), "wire must be a CUDA tensor");
    const at::cuda::CUDAGuard guard(wire.device());
    TORCH_CHECK(mode == 0 || mode == 2, "mode is 0 (gate/up) or 2 (down)");
    TORCH_CHECK(route_tiles == 1 || route_tiles == 8 || route_tiles == 16, "route_tiles must be 1, 8 or 16");
    TORCH_CHECK(grid > 0 && grid <= INT_MAX, "grid must be a positive CUDA grid width");
    TORCH_CHECK(top_k > 0 && top_k <= INT_MAX, "top_k must be a positive int");
    TORCH_CHECK(a_row_mode >= 0 && a_row_mode <= 2, "a_row_mode must be 0, 1 or 2");
    TORCH_CHECK(KS >= 1 && KS <= KS_MAX && P >= 1 && P <= KS, "invalid KS or P");
    TORCH_CHECK(residual.empty() || residual.size() == 2, "supply x_lo and a_scale_lo together");
    const bool has_residual = !residual.empty();
    TORCH_CHECK(route_tiles == 1 || P == 1, "prefill requires k_parts=1");
    const at::Tensor x_lo = has_residual ? residual[0].cast<torch::Tensor>() : x;
    const at::Tensor a_scale_lo = has_residual ? residual[1].cast<torch::Tensor>() : a_scale;
    TORCH_CHECK(!has_residual || (x_lo.defined() && a_scale_lo.defined()),
                "x_lo and a_scale_lo must be defined tensors");

    enum Access { read, write, unused };
    struct Operand {
        const char* name;
        const at::Tensor& t;
        at::ScalarType dtype;
        int align = 1;
        Access access = read;
    };
    const Access split = P > 1 ? write : unused;
    const Access res_access = has_residual ? read : unused;
    const Operand operands[] = {
        {"wire", wire, at::kInt}, {"expert_word0", expert_word0, at::kLong}, {"hist", hist, at::kInt},
        {"expert_hist0", expert_hist0, at::kLong}, {"rate", rate, at::kInt}, {"kperm", kperm, at::kShort},
        {"table", table, at::kByte, 16}, {"wscale", wscale, at::kFloat}, {"x", x, at::kFloat8_e4m3fn, route_tiles == 1 ? 8 : 16},
        {"a_scale", a_scale, at::kFloat},
        {"x_lo", x_lo, at::kFloat8_e4m3fn, route_tiles == 1 ? 8 : 16, res_access},
        {"a_scale_lo", a_scale_lo, at::kFloat, 1, res_access},
        {"offsets", offsets, at::kInt}, {"sorted", sorted, at::kInt},
        {"rw", rw, at::kFloat, 1, mul_weight ? read : unused}, {"item_off", item_off, at::kInt},
        {"zeros", zeros, at::kByte, 4}, {"part", part, at::kFloat, 1, split},
        {"arrive", arrive, at::kInt, 1, split}, {"dump_buf", dump_buf, at::kByte, 8, dump ? write : unused},
        {"out", out, at::kBFloat16, 4, write},
    };
    for (const auto& v : operands) {
        const auto& t = v.t;
        TORCH_CHECK(t.device() == wire.device(), v.name, " must be on ", wire.device());
        TORCH_CHECK(t.scalar_type() == v.dtype && t.layout() == at::kStrided, v.name, " requires strided ", v.dtype);
        TORCH_CHECK(&t == &out || t.is_contiguous(), v.name, " must be contiguous");
        if (v.access == unused) continue;
        TORCH_CHECK(!t.is_neg(), v.name, " cannot be a lazy negative view");
        const auto align = std::max<int64_t>(v.align, t.element_size());
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % align == 0, v.name, " must be ", align, "-byte aligned");
    }
    const int ntab = mode == 0 ? 2 : 1, ng = mode == 0 ? 1 : 2;
    TORCH_CHECK(table.dim() == 3 && table.size(1) == ntab && table.size(2) == TAB, "table [E, NTAB, 16384]");
    const auto E = table.size(0), routes = sorted.numel();
    TORCH_CHECK(E < INT_MAX && 0 <= e0 && e0 <= e1 && e1 <= E, "expert range");
    TORCH_CHECK(expert_word0.dim() == 1 && expert_word0.size(0) == E &&
                expert_hist0.dim() == 1 && expert_hist0.size(0) == E &&
                rate.dim() == 1 && rate.size(0) == E, "expert offsets and rate [E]");
    TORCH_CHECK(wscale.dim() == 3 && wscale.size(0) == E && wscale.size(1) == ntab, "wscale [E, NTAB, N]");
    const auto N = wscale.size(2), Kx = KS * ng * KSTEP;
    TORCH_CHECK(N > 0 && N <= INT_MAX && N % TILE == 0, "rows must be a positive multiple of ", TILE);
    TORCH_CHECK(kperm.numel() == E * KS * ng, "kperm [E, KS * groups]");
    TORCH_CHECK(wire.numel() / (N / TILE * KS * WARPS * MIN_RATE * 32) >= E &&
                hist.numel() >= E * KS * MIN_HIST_WORDS_PER_SLOT,
                "wire and history must hold at least the R2 units for each expert");
    TORCH_CHECK(offsets.numel() == E + 1 && item_off.numel() == E + 1, "offsets and item_off [E + 1]");
    TORCH_CHECK(routes <= INT_MAX && routes % top_k == 0, "sorted must hold whole tokens of top_k routes");
    const auto rows = a_row_mode == 0 ? routes / top_k : routes;
    TORCH_CHECK(x.dim() == 2 && x.size(0) == rows + 1 && x.size(1) == Kx &&
                x.numel() <= INT_MAX, "x requires [rows + 1, K] and 32-bit offsets");
    TORCH_CHECK(a_scale.numel() >= rows, "a_scale requires one scale per activation row");
    if (has_residual) {
        TORCH_CHECK(x_lo.sizes() == x.sizes(), "x_lo and x must have matching [rows + 1, K] shapes");
        TORCH_CHECK(a_scale.dim() == 1 && a_scale.size(0) == rows && a_scale_lo.sizes() == a_scale.sizes(),
                    "a_scale_lo and a_scale must be [rows]");
    }
    TORCH_CHECK(!mul_weight || rw.numel() == routes, "rw requires one weight per route");
    TORCH_CHECK(out.dim() == 2 && out.size(0) == routes && out.size(1) == N && out.stride(1) == 1 &&
                out.stride(0) <= INT_MAX && (routes <= 1 || (out.stride(0) >= N && out.stride(0) % 2 == 0)),
                "out [routes, N] requires unit inner stride and separate, aligned rows");
    TORCH_CHECK(zeros.numel() >= 4096, "zeros requires 4096 bytes");
    TORCH_CHECK(!dump || (dump_buf.numel() % Kx == 0 && dump_buf.numel() / Kx == wscale.numel()),
                "dump_buf [E, NTAB, N, K]");
    if (P > 1) {
        const int width = has_residual ? 4 : 8;
        const auto live = std::min(E, routes);
        const auto units = (live + (routes - live) / width) * (N / TILE);
        TORCH_CHECK(part.numel() / (P * ntab * TILE * 8) >= units, "part is too small for split-K");
        TORCH_CHECK(arrive.numel() >= units, "arrive is too small for split-K");
    }
    for (const auto& dst : operands) {
        if (dst.access != write) continue;
        for (const auto* other = operands; other != &dst; ++other)
            TORCH_CHECK(other->access == unused || !overlaps(dst.t, other->t),
                        dst.name, " and ", other->name, " overlap");
    }
    Params p{};
    if (has_residual) {
        p.x_lo = reinterpret_cast<const uint8_t*>(x_lo.data_ptr());
        p.a_scale_lo = a_scale_lo.data_ptr<float>();
    }
    p.wire = reinterpret_cast<const uint32_t*>(wire.data_ptr<int32_t>());
    p.expert_word0 = expert_word0.data_ptr<int64_t>();
    p.hist = reinterpret_cast<const uint32_t*>(hist.data_ptr<int32_t>());
    p.expert_hist0 = expert_hist0.data_ptr<int64_t>();
    p.rate = rate.data_ptr<int32_t>();
    p.kperm = kperm.data_ptr<int16_t>();
    p.table = table.data_ptr<uint8_t>();
    p.wscale = wscale.data_ptr<float>();
    p.x = reinterpret_cast<const uint8_t*>(x.data_ptr());
    p.a_scale = a_scale.data_ptr<float>();
    p.offsets = offsets.data_ptr<int32_t>();
    p.sorted = sorted.data_ptr<int32_t>();
    p.rw = rw.numel() ? rw.data_ptr<float>() : nullptr;
    p.item_off = item_off.data_ptr<int32_t>();
    p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
    p.part = part.data_ptr<float>();
    p.arrive = arrive.data_ptr<int32_t>();
    p.dump = dump ? dump_buf.data_ptr<uint8_t>() : nullptr;
    p.zeros = zeros.data_ptr<uint8_t>();
    p.wire_words = wire.numel();
    p.hist_words = hist.numel();
    p.e0 = (int)e0; p.e1 = (int)e1;
    p.E = E; p.Kx = Kx; p.N = N; p.KS = (int)KS; p.NT = N / TILE;
    p.top_k = (int)top_k; p.P = (int)P; p.out_stride = (int)out.stride(0);
    p.a_row_mode = (int)a_row_mode; p.mul_weight = mul_weight ? 1 : 0; p.l2_hint = l2_hint ? 1 : 0;
    p.xzero = (int)((x.size(0) - 1) * x.size(1));
    p.limit = std::isfinite(limit) ? (float)limit : std::numeric_limits<float>::infinity();
    // Host callers validate rate/offset invariants once via regdirect_routed.validate_planes();
    // hot forward() submits directly with zero host sync or D2H copies.
    auto st = at::cuda::getCurrentCUDAStream();
    auto dispatch = dump ? (has_residual ? run<true, true> : run<true, false>)
                         : (has_residual ? run<false, true> : run<false, false>);
    dispatch(mode, route_tiles, &p, (int)grid, st);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward);
    m.def("blocks_per_sm", &blocks_per_sm, pybind11::arg("mode"), pybind11::arg("route_tiles"),
          pybind11::arg("dump"), pybind11::arg("paired") = false);
}
