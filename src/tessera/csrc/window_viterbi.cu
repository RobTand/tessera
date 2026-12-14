/* Fused single-launch CUDA window Viterbi kernels for producer-side encoding.
 *
 * Implements the exact bitshift-trellis Viterbi recurrence defined in
 * ``tessera.encode.viterbi_window`` for L=14 shipping window rungs:
 *   - Arity 1, R in 2..5 (``viterbi_a1_kernel``): shared-memory class minima
 *     (double-buffered at R=2 BC=1, R=4 BC in {2, 4} and R=5 BC=4 so one
 *     barrier per step suffices), final-step reduction scratch overlaid on the
 *     class minima, and exact BF16 dynamic shared-memory table staging (verified
 *     per-CTA with zero host sync via __syncthreads_and) with vectorized FP32
 *     read-only loads for non-BF16 tables on R in {3, 5}.  R in {2, 4} read the
 *     FP32 table directly via __ldg.
 *   - Arity 2, R in 1..8, and arity 1, R = 1 and R in 6..8 (``viterbi_fan_kernel``):
 *     threads split each column's classes and fan (FanSpec); arity 2 stages the
 *     16 KiB uint8 code table + 2 KiB float2 256-entry grid vectors in shared
 *     memory, arity 1 reads the FP32 table via __ldg.  At R <= 2 a 1024-thread
 *     CTA uses two buffers if they fit, else one with a barrier before each write.
 *
 *   - Arity 1, R in 9..14 (viterbi_wide_kernel): lanes reduce one class
 *     across the fan and store its predecessor in a 16-bit word.
 *
 * A stored predecessor takes R bits through R = 2 and a nibble through R = 4
 * (``pred_bits``); each thread packs whole bytes of them.
 *
 * Every kernel fuses all T-1 step transitions, the final step, exact
 * first-minimal argmin reduction, final winning cost writeout, and in-CTA
 * traceback into one CUDA launch, reading and bounds-checking (goff, loff, m)
 * from ``ctl`` so it replays safely inside a captured CUDA graph across
 * arbitrary batch tails.
 *
 * Compiled with ``-O3 -fmad=false -std=c++20`` and explicit IEEE-754 intrinsics
 * (``__fsub_rn``, ``__fmul_rn``, ``__fadd_rn``) so zero FFMA instructions are
 * emitted. The CUDA tests compare states and winning costs with the torch reference.
 */

#include <algorithm>
#include <cstring>
#include <cuda_runtime.h>
#include <limits>
#include <math.h>
#include <stdint.h>
#include <type_traits>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace {

constexpr int kWindowBits = 14;
constexpr int kStates = 1 << kWindowBits;
constexpr int kBf16SmemBytes = kStates * static_cast<int>(sizeof(uint16_t));
// The HIP ISA audit reads the code bytes, float2 grid and half a front of minima.
constexpr int kIndexedFanSmemBytes = kStates + (256 * 2 + kStates / 2) * static_cast<int>(sizeof(uint32_t));

__device__ __forceinline__ float path_cost_exact(float prev, float br) {
    // Matches tessera.window_viterbi._path_cost:
    //   tl.where(tl.abs(branch) < float("inf"), prev + branch, -float("inf"))
    // NaN, +inf, and -inf all fail (fabsf(br) < INFINITY) and become -INFINITY,
    // which wins every later min and poisons the column even from an unreachable class.
    const float cand = __fadd_rn(prev, br);
    return (fabsf(br) < INFINITY) ? cand : -INFINITY;
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

// Bits one stored predecessor takes: R bits through R = 2, a nibble through R = 4, a byte
// through R = 8, then a 16-bit word (viterbi_wide_kernel).  window_cost.traceback_bits states
// the same rule.
__host__ __device__ constexpr int pred_bits(int rate) {
    return rate <= 2 ? rate : rate <= 4 ? 4 : rate <= 8 ? 8 : 16;
}

// The smallest per-block shared memory opt-in of the SM 8.x+ parts (sm_86, sm_89, sm_120 and
// sm_121 allow 99 KiB; sm_80 and sm_90 allow more).
constexpr int kMaxBlockSmem = 99 * 1024;

// Store one thread's K consecutive class predecessors (classes li0 .. li0 + K - 1, li0 = K * lt)
// in a traceback row: a byte each, or packed least significant first into one K * BITS-bit word
// at word index lt.  Each thread writes whole bytes that no other thread writes.
template <int BITS, int K>
__device__ __forceinline__ void store_preds(uint8_t* row, int lt, int li0, const uint8_t (&p)[K]) {
    if constexpr (BITS == 8) {
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            row[li0 + k] = p[k];
        }
    } else {
        constexpr int WORD = K * BITS;
        static_assert(WORD == 8 || WORD == 16 || WORD == 32, "a thread packs whole bytes of predecessors");
        using W = std::conditional_t<WORD == 8, uint8_t, std::conditional_t<WORD == 16, uint16_t, uint32_t>>;
        uint32_t word = 0;
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            word |= static_cast<uint32_t>(p[k]) << (BITS * k);
        }
        reinterpret_cast<W*>(row)[lt] = static_cast<W>(word);
    }
}

// The predecessor of class li in the row at col + row_off that store_preds wrote.
template <int BITS>
__device__ __forceinline__ int load_pred(const uint8_t* col, int64_t row_off, int li) {
    if constexpr (BITS == 8) {
        return col[row_off + li];
    } else {
        constexpr int PER_BYTE_LOG2 = BITS == 4 ? 1 : BITS == 2 ? 2 : 3;
        const uint8_t byte = col[row_off + (li >> PER_BYTE_LOG2)];
        return (byte >> (BITS * (li & ((1 << PER_BYTE_LOG2) - 1)))) & ((1 << BITS) - 1);
    }
}

bool ranges_overlap(const torch::Tensor& a, const torch::Tensor& b) {
    const size_t na = static_cast<size_t>(a.numel()) * a.element_size();
    const size_t nb = static_cast<size_t>(b.numel()) * b.element_size();
    if (na == 0 || nb == 0) {
        return false;
    }
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a.data_ptr());
    const uintptr_t pb = reinterpret_cast<uintptr_t>(b.data_ptr());
    return (pa < pb + nb) && (pb < pa + na);
}

// The compiler can reserve shared memory even for an all-dynamic layout.
// Cache both outcomes per specialization and thread on its current device.
template <int Bytes, auto Weighted, auto Plain>
auto smem_kernel(int device, bool weighted) {
    auto kernel = weighted ? Weighted : Plain;
    struct Choice { int device = -1; bool fits = false; };
    static thread_local Choice choices[2];
    auto& cached = choices[weighted];
    if (cached.device != device) {
        const auto* props = at::cuda::getDeviceProperties(device);
        const auto limit = std::max(props->sharedMemPerBlock, props->sharedMemPerBlockOptin);
        const auto fn = reinterpret_cast<const void*>(kernel);
        cudaFuncAttributes attr;
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, fn));
        const bool within = attr.sharedSizeBytes + Bytes <= limit;
#ifndef __HIP_PLATFORM_AMD__
        // CUDA exposes the default ceiling until the function opts in.
        if (within && Bytes > attr.maxDynamicSharedSizeBytes) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes));
            C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, fn));
        }
#endif
        cached = {device, within && Bytes <= attr.maxDynamicSharedSizeBytes};
    }
    return cached.fits ? kernel : nullptr;
}

// ============================================================================
// Arity 1, L=14: R=2 (LOW=4096, FAN=4) .. R=5 (LOW=512, FAN=32)
// ============================================================================
// One launch shape per (RATE, BC). The final-step reduction scratch overlays the
// class minima, so the arrays need only BUFS * BC * LOW * 4 bytes.
template <int RATE_, int BC_, int THREADS_, bool BF16_, bool DBL_BUF_, bool FULL_UNROLL_, int MIN_BLOCKS_>
struct A1Spec {
    static constexpr int RATE = RATE_;
    static constexpr int BC = BC_;
    static constexpr int THREADS = THREADS_;
    static constexpr bool USE_BF16_SMEM = BF16_;
    static constexpr bool DBL_BUF = DBL_BUF_;
    static constexpr bool FULL_UNROLL = FULL_UNROLL_;
    static constexpr int MIN_BLOCKS = MIN_BLOCKS_;
};

// Loads the K table entries of one fan row at ``off``: from exact-BF16 shared
// memory when USE_BF16 is true (forming no pointer into dyn_smem otherwise),
// else as one vectorized FP32 read-only load.
template <int K, bool USE_BF16>
__device__ __forceinline__ void load_row(
    float (&tv)[K], const float* tbl_f32, const uint16_t* bf16_s, int off
) {
    if constexpr (USE_BF16) {
        const uint16_t* bf16 = bf16_s + off;
        uint32_t w[K / 2];
        if constexpr (K == 4) {
            uint2 v;
            std::memcpy(&v, bf16, sizeof(v));
            w[0] = v.x; w[1] = v.y;
        } else {
            std::memcpy(&w[0], bf16, sizeof(w[0]));
        }
        #pragma unroll
        for (int i = 0; i < K / 2; ++i) {
            tv[2 * i] = __uint_as_float(w[i] << 16);
            tv[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
        }
    } else {
        const float* f32 = tbl_f32 + off;
        if constexpr (K == 4) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(f32));
            tv[0] = v.x; tv[1] = v.y; tv[2] = v.z; tv[3] = v.w;
        } else {
            const float2 v = __ldg(reinterpret_cast<const float2*>(f32));
            tv[0] = v.x; tv[1] = v.y;
        }
    }
}

template <typename S, bool HAS_W>
__global__ void __launch_bounds__(S::THREADS, S::MIN_BLOCKS) viterbi_a1_kernel(
    const float* __restrict__ xptr,          // [steps, cols]
    const float* __restrict__ wptr,          // [steps, cols] or nullptr when !HAS_W
    const float* __restrict__ tbl_f32,       // [16384], 16-byte aligned
    const int32_t* __restrict__ ctl,         // [3]: (goff, loff, m)
    uint8_t* __restrict__ back,              // [nmax, steps, BACK_ROW_BYTES]
    int64_t* __restrict__ states_out,        // [steps, nmax]
    float* __restrict__ final_cost_out,      // [nmax]
    int cols,
    int steps,
    int nmax,
    int width
) {
    const int goff = ctl[0];
    const int loff = ctl[1];
    const int m = ctl[2];
    if (goff < 0 || loff < 0 || m <= 0 || m > width || m > cols - goff || m > nmax - loff) {
        __trap();
    }
    constexpr int RATE = S::RATE;
    constexpr int BC = S::BC;
    constexpr int THREADS = S::THREADS;
    constexpr bool USE_BF16_SMEM = S::USE_BF16_SMEM;
    const int c_local0 = static_cast<int>(blockIdx.x) * BC;
    if (c_local0 >= m || steps <= 0) {
        return;
    }

    constexpr int FAN = 1 << RATE;
    constexpr int LOW = kStates >> RATE;
    constexpr int K = LOW / THREADS;
    static_assert(K * THREADS == LOW, "THREADS must divide LOW");
    static_assert(K == 2 || K == 4, "vectorized loads, stores and nibble packing cover K in {2, 4}");
    static_assert(K <= FAN, "K <= FAN guarantees all K states share one pidx");
    constexpr int BITS = pred_bits(RATE);
    constexpr int BACK_ROW_BYTES = LOW * BITS / 8;
    constexpr int SHR_SHIFT = kWindowBits - 2 * RATE;
    constexpr int BUFS = S::DBL_BUF ? 2 : 1;
    using Vec = std::conditional_t<K == 4, float4, float2>;

    // One live shared array holds class minima during the step loop and
    // per-warp reduction scratch (val at [0..31], packed state idx at [32..63])
    // after the final step reads the last minima.
    static_assert(LOW >= 64, "final-step reduction scratch needs 64 floats per column");
    static_assert(kStates <= (1 << 23), "state index must fit in normal-float mantissa bits");
    __shared__ __align__(16) float best_s[BUFS][BC][LOW];
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    uint16_t* const bf16_s = USE_BF16_SMEM ? reinterpret_cast<uint16_t*>(dyn_smem) : nullptr;

    const int tid = static_cast<int>(threadIdx.x);
    const int li0 = tid * K;
    const int64_t stride_col_back = static_cast<int64_t>(steps) * BACK_ROW_BYTES;

    // Cooperative table finiteness & exact-BF16 check (zero host sync).
    // If every table entry satisfies |t| <= 5e8f, then any step whose targets
    // satisfy |x| <= 5e8f and |w| <= 1e18f guarantees |d| <= 1e9f and
    // |br| <= 1e36f << FLT_MAX, so branch costs cannot overflow or be NaN.
    int local_ok_fin = 1;
    int local_ok_bf16 = 1;
    for (int idx = tid; idx < kStates; idx += THREADS) {
        const float v = tbl_f32[idx];
        if (!(fabsf(v) <= 5e8f)) {
            local_ok_fin = 0;
        }
        if constexpr (USE_BF16_SMEM) {
            const uint32_t bits = __float_as_uint(v);
            if ((bits & 0xFFFFu) != 0u) {
                local_ok_bf16 = 0;
            }
            bf16_s[idx] = static_cast<uint16_t>(bits >> 16);
        }
    }

    // Step 0 init: state 0 -> 0.0, all others -> +inf; back[:, 0, :] = 0.
    #pragma unroll
    for (int c = 0; c < BC; ++c) {
        const int cl = c_local0 + c;
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            const int li = li0 + k;
            best_s[0][c][li] = (li == 0) ? 0.0f : INFINITY;
        }
        if (cl < m) {
            const uint8_t zero[K] = {};
            store_preds<BITS, K>(back + static_cast<int64_t>(loff + cl) * stride_col_back, tid, li0, zero);
        }
    }

    const int all_fin = __syncthreads_and(local_ok_fin);
    const bool use_bf16 = USE_BF16_SMEM && __syncthreads_and(local_ok_bf16);

    const int pidx_lo = li0 >> RATE;
    int cur = 0;

    for (int step = 0; step < steps - 1; ++step) {
        const int nxt = S::DBL_BUF ? (cur ^ 1) : 0;
        const int64_t xrow = static_cast<int64_t>(step) * cols + goff;
        float xv[BC];
        float wv[BC];
        bool safe = (all_fin != 0);
        #pragma unroll
        for (int c = 0; c < BC; ++c) {
            const int cl = c_local0 + c;
            if (cl < m) {
                xv[c] = xptr[xrow + cl];
                wv[c] = HAS_W ? wptr[xrow + cl] : 1.0f;
                if (!(fabsf(xv[c]) <= 5e8f) || (HAS_W && !(fabsf(wv[c]) <= 1e18f))) {
                    safe = false;
                }
            } else {
                xv[c] = 0.0f;
                wv[c] = 1.0f;
            }
        }

        float b_acc[BC][K];
        uint8_t p_acc[BC][K];
        #pragma unroll
        for (int c = 0; c < BC; ++c) {
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                b_acc[c][k] = INFINITY;
                p_acc[c][k] = 0;
            }
        }

        if (safe) {
            // Hoist the uniform per-CTA use_bf16 branch outside the unrolled fan
            // loop so the inner loop emits zero branches and no dead __ldg path.
            auto run_fan = [&](auto bf16_tag) __attribute__((always_inline)) {
                constexpr bool USE_BF16 = decltype(bf16_tag)::value;
                auto fan_row = [&](int f) __attribute__((always_inline)) {
                    const int f_low = f * LOW;
                    const int pidx = (f << SHR_SHIFT) | pidx_lo;
                    float prev_c[BC];
                    #pragma unroll
                    for (int c = 0; c < BC; ++c) {
                        prev_c[c] = best_s[cur][c][pidx];
                    }
                    float tv[K];
                    load_row<K, USE_BF16>(tv, tbl_f32, bf16_s, f_low + li0);
                    #pragma unroll
                    for (int k = 0; k < K; ++k) {
                        #pragma unroll
                        for (int c = 0; c < BC; ++c) {
                            const float d = __fsub_rn(xv[c], tv[k]);
                            float br = __fmul_rn(d, d);
                            if constexpr (HAS_W) {
                                br = __fmul_rn(br, wv[c]);
                            }
                            const float cand = __fadd_rn(prev_c[c], br);
                            if (cand < b_acc[c][k]) {
                                b_acc[c][k] = cand;
                                p_acc[c][k] = static_cast<uint8_t>(f);
                            }
                        }
                    }
                };
                if constexpr (S::FULL_UNROLL) {
                    #pragma unroll
                    for (int f = 0; f < FAN; ++f) {
                        fan_row(f);
                    }
                } else {
                    #pragma unroll 4
                    for (int f = 0; f < FAN; ++f) {
                        fan_row(f);
                    }
                }
            };
            if constexpr (USE_BF16_SMEM) {
                if (use_bf16) {
                    run_fan(std::true_type{});
                } else {
                    run_fan(std::false_type{});
                }
            } else {
                run_fan(std::false_type{});
            }
        } else {
            for (int f = 0; f < FAN; ++f) {
                const int f_low = f * LOW;
                const int pidx = (f << SHR_SHIFT) | pidx_lo;
                #pragma unroll
                for (int k = 0; k < K; ++k) {
                    const float tval = __ldg(tbl_f32 + f_low + li0 + k);
                    #pragma unroll
                    for (int c = 0; c < BC; ++c) {
                        const float prev = best_s[cur][c][pidx];
                        const float d = __fsub_rn(xv[c], tval);
                        float br = __fmul_rn(d, d);
                        if constexpr (HAS_W) {
                            br = __fmul_rn(br, wv[c]);
                        }
                        const float cand = path_cost_exact(prev, br);
                        if (cand < b_acc[c][k]) {
                            b_acc[c][k] = cand;
                            p_acc[c][k] = static_cast<uint8_t>(f);
                        }
                    }
                }
            }
        }

        // A single buffer is read and rewritten in place, so every read must land
        // before the first write; a double buffer writes the other half.
        if constexpr (!S::DBL_BUF) {
            __syncthreads();
        }
        const int64_t row_off = static_cast<int64_t>(step + 1) * BACK_ROW_BYTES;
        #pragma unroll
        for (int c = 0; c < BC; ++c) {
            const int cl = c_local0 + c;
            Vec v;
            if constexpr (K == 4) {
                v = make_float4(b_acc[c][0], b_acc[c][1], b_acc[c][2], b_acc[c][3]);
            } else {
                v = make_float2(b_acc[c][0], b_acc[c][1]);
            }
            std::memcpy(&best_s[nxt][c][li0], &v, sizeof(Vec));
            if (cl < m) {
                store_preds<BITS, K>(back + static_cast<int64_t>(loff + cl) * stride_col_back + row_off,
                                     tid, li0, p_acc[c]);
            }
        }
        __syncthreads();
        cur = nxt;
    }

    // Fused final step (step = steps - 1) + exact first-minimal argmin over 2^L states.
    const int64_t xrow = static_cast<int64_t>(steps - 1) * cols + goff;
    float xv[BC];
    float wv[BC];
    #pragma unroll
    for (int c = 0; c < BC; ++c) {
        const int cl = c_local0 + c;
        xv[c] = (cl < m) ? xptr[xrow + cl] : 0.0f;
        wv[c] = (HAS_W && cl < m) ? wptr[xrow + cl] : 1.0f;
    }

    float my_best[BC];
    int my_st[BC];
    #pragma unroll
    for (int c = 0; c < BC; ++c) {
        my_best[c] = INFINITY;
        my_st[c] = 0;
    }

    #pragma unroll
    for (int k = 0; k < K; ++k) {
        const int li = li0 + k;
        #pragma unroll
        for (int f = 0; f < FAN; ++f) {
            const int st = (li << RATE) | f;
            float tval;
            if constexpr (USE_BF16_SMEM) {
                tval = use_bf16 ? bf16_u16_to_f32(bf16_s[st]) : __ldg(tbl_f32 + st);
            } else {
                tval = __ldg(tbl_f32 + st);
            }
            #pragma unroll
            for (int c = 0; c < BC; ++c) {
                const float prev = best_s[cur][c][li];
                const float d = __fsub_rn(xv[c], tval);
                float br = __fmul_rn(d, d);
                if constexpr (HAS_W) {
                    br = __fmul_rn(br, wv[c]);
                }
                const float cost = path_cost_exact(prev, br);
                if ((cost < my_best[c]) || (cost == my_best[c] && st < my_st[c])) {
                    my_best[c] = cost;
                    my_st[c] = st;
                }
            }
        }
    }
    // Reduction scratch reuses best_s[0]: every class minimum must be read first.
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int NWARPS = THREADS / 32;
    #pragma unroll
    for (int c = 0; c < BC; ++c) {
        float bv = my_best[c];
        int bs = my_st[c];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int os = __shfl_down_sync(0xffffffffu, bs, off);
            if ((ov < bv) || (ov == bv && os < bs)) {
                bv = ov;
                bs = os;
            }
        }
        if (lane == 0) {
            best_s[0][c][warp] = bv;
            // Pack state index in normal-float mantissa bits (exponent 127) so
            // no subnormal FTZ or NaN canonicalization can alter it.
            best_s[0][c][32 + warp] = __uint_as_float(0x3F800000u | static_cast<uint32_t>(bs));
        }
    }
    __syncthreads();

    if (tid < BC) {
        const int c = tid;
        const int cl = c_local0 + c;
        if (cl < m) {
            const int lcol = loff + cl;
            float bv = best_s[0][c][0];
            int bs = static_cast<int>(__float_as_uint(best_s[0][c][32]) & 0x007FFFFFu);
            for (int w = 1; w < NWARPS; ++w) {
                const float ov = best_s[0][c][w];
                const int os = static_cast<int>(__float_as_uint(best_s[0][c][32 + w]) & 0x007FFFFFu);
                if ((ov < bv) || (ov == bv && os < bs)) {
                    bv = ov;
                    bs = os;
                }
            }
            final_cost_out[lcol] = bv;
            int s = bs;
            const uint8_t* bcol = back + static_cast<int64_t>(lcol) * stride_col_back;
            for (int t = steps - 1; t >= 0; --t) {
                states_out[static_cast<int64_t>(t) * nmax + lcol] = static_cast<int64_t>(s);
                const int lowbits = s >> RATE;
                const int p = load_pred<BITS>(bcol, static_cast<int64_t>(t) * BACK_ROW_BYTES, lowbits);
                s = (p << (kWindowBits - RATE)) | lowbits;
            }
        }
    }
}

// ============================================================================
// Arity 2, L=14, R=7 (LOW=128, FAN=128): 256-entry uint8 codes + float2 vec_s
// ============================================================================
template <int BC, int BF, bool HAS_W>
__global__ void __launch_bounds__(BF * 128) viterbi_r7_a2_u8_kernel(
    const float* __restrict__ xptr,          // [steps, 2, cols]
    const float* __restrict__ wptr,          // [steps, 2, cols] or nullptr when !HAS_W
    const uint8_t* __restrict__ codes_in,    // [16384], 4-byte aligned
    const float2* __restrict__ vec2_in,      // [256], 8-byte aligned
    const int32_t* __restrict__ ctl,         // [3]: (goff, loff, m)
    uint8_t* __restrict__ back,              // [nmax, steps, 128]
    int64_t* __restrict__ states_out,        // [steps, nmax]
    float* __restrict__ final_cost_out,      // [nmax]
    int cols,
    int steps,
    int nmax,
    int width
) {
    const int goff = ctl[0];
    const int loff = ctl[1];
    const int m = ctl[2];
    if (goff < 0 || loff < 0 || m <= 0 || m > width || m > cols - goff || m > nmax - loff) {
        __trap();
    }
    const int c_local0 = static_cast<int>(blockIdx.x) * BC;
    if (c_local0 >= m || steps <= 0) {
        return;
    }

    constexpr int LOW = 128;
    constexpr int FAN = 128;
    constexpr int THREADS = BF * LOW;
    constexpr int F_PER = FAN / BF;

    __shared__ __align__(16) uint8_t codes_s[kStates];
    __shared__ __align__(16) float2 vec_s[256];
    __shared__ __align__(16) float best_s[2][BC][LOW];
    __shared__ __align__(16) float part_b[BC][BF][LOW];
    __shared__ __align__(16) uint8_t part_p[BC][BF][LOW];
    __shared__ __align__(16) float red_val[BC][32];
    __shared__ __align__(16) int red_idx[BC][32];

    const int tid = static_cast<int>(threadIdx.x);
    const int li = tid & 127;
    const int bf_id = tid >> 7;
    const int64_t stride_col_back = static_cast<int64_t>(steps) * LOW;

    for (int idx = tid * 4; idx < kStates; idx += THREADS * 4) {
        *reinterpret_cast<uint32_t*>(codes_s + idx) =
            *reinterpret_cast<const uint32_t*>(codes_in + idx);
    }

    int local_ok_fin = 1;
    for (int idx = tid; idx < 256; idx += THREADS) {
        const float2 v = vec2_in[idx];
        vec_s[idx] = v;
        if (!(fabsf(v.x) <= 5e8f) || !(fabsf(v.y) <= 5e8f)) {
            local_ok_fin = 0;
        }
    }

    if (bf_id == 0) {
        #pragma unroll
        for (int c = 0; c < BC; ++c) {
            best_s[0][c][li] = (li == 0) ? 0.0f : INFINITY;
            const int cl = c_local0 + c;
            if (cl < m) {
                const int lcol = loff + cl;
                back[static_cast<int64_t>(lcol) * stride_col_back + li] = 0;
            }
        }
    }

    const int all_fin = __syncthreads_and(local_ok_fin);

    int cur = 0;
    const int f_start = bf_id * F_PER;
    const int f_end = f_start + F_PER;

    for (int step = 0; step < steps - 1; ++step) {
        const int nxt = cur ^ 1;
        const int64_t xrow0 = static_cast<int64_t>(step) * (2 * static_cast<int64_t>(cols)) + goff;
        const int64_t xrow1 = xrow0 + cols;
        float x0v[BC], x1v[BC], w0v[BC], w1v[BC];
        bool safe = (all_fin != 0);
        #pragma unroll
        for (int c = 0; c < BC; ++c) {
            const int cl = c_local0 + c;
            if (cl < m) {
                x0v[c] = xptr[xrow0 + cl];
                x1v[c] = xptr[xrow1 + cl];
                w0v[c] = HAS_W ? wptr[xrow0 + cl] : 1.0f;
                w1v[c] = HAS_W ? wptr[xrow1 + cl] : 1.0f;
                if (!(fabsf(x0v[c]) <= 5e8f) || !(fabsf(x1v[c]) <= 5e8f)
                    || (HAS_W && (!(fabsf(w0v[c]) <= 1e18f) || !(fabsf(w1v[c]) <= 1e18f)))) {
                    safe = false;
                }
            } else {
                x0v[c] = 0.0f; x1v[c] = 0.0f; w0v[c] = 1.0f; w1v[c] = 1.0f;
            }
        }

        float b_acc[BC];
        uint8_t p_acc[BC];
        #pragma unroll
        for (int c = 0; c < BC; ++c) {
            b_acc[c] = INFINITY;
            p_acc[c] = 0;
        }

        if (safe) {
            #pragma unroll 4
            for (int f = f_start; f < f_end; ++f) {
                const uint8_t code = codes_s[(f << 7) | li];
                const float2 tv = vec_s[code];
                #pragma unroll
                for (int c = 0; c < BC; ++c) {
                    const float prev = best_s[cur][c][f];
                    const float d0 = __fsub_rn(x0v[c], tv.x);
                    float e0 = __fmul_rn(d0, d0);
                    const float d1 = __fsub_rn(x1v[c], tv.y);
                    float e1 = __fmul_rn(d1, d1);
                    if constexpr (HAS_W) {
                        e0 = __fmul_rn(e0, w0v[c]);
                        e1 = __fmul_rn(e1, w1v[c]);
                    }
                    const float cand = __fadd_rn(prev, __fadd_rn(e0, e1));
                    if (cand < b_acc[c]) {
                        b_acc[c] = cand;
                        p_acc[c] = static_cast<uint8_t>(f);
                    }
                }
            }
        } else {
            for (int f = f_start; f < f_end; ++f) {
                const uint8_t code = codes_s[(f << 7) | li];
                const float2 tv = vec_s[code];
                #pragma unroll
                for (int c = 0; c < BC; ++c) {
                    const float prev = best_s[cur][c][f];
                    const float d0 = __fsub_rn(x0v[c], tv.x);
                    float e0 = __fmul_rn(d0, d0);
                    const float d1 = __fsub_rn(x1v[c], tv.y);
                    float e1 = __fmul_rn(d1, d1);
                    if constexpr (HAS_W) {
                        e0 = __fmul_rn(e0, w0v[c]);
                        e1 = __fmul_rn(e1, w1v[c]);
                    }
                    const float cand = path_cost_exact(prev, __fadd_rn(e0, e1));
                    if (cand < b_acc[c]) {
                        b_acc[c] = cand;
                        p_acc[c] = static_cast<uint8_t>(f);
                    }
                }
            }
        }

        const int64_t row_off = static_cast<int64_t>(step + 1) * LOW;
        if constexpr (BF == 1) {
            #pragma unroll
            for (int c = 0; c < BC; ++c) {
                best_s[nxt][c][li] = b_acc[c];
                const int cl = c_local0 + c;
                if (cl < m) {
                    const int lcol = loff + cl;
                    back[static_cast<int64_t>(lcol) * stride_col_back + row_off + li] = p_acc[c];
                }
            }
            __syncthreads();
        } else {
            #pragma unroll
            for (int c = 0; c < BC; ++c) {
                part_b[c][bf_id][li] = b_acc[c];
                part_p[c][bf_id][li] = p_acc[c];
            }
            __syncthreads();
            if (bf_id == 0) {
                #pragma unroll
                for (int c = 0; c < BC; ++c) {
                    float bv = part_b[c][0][li];
                    uint8_t bp = part_p[c][0][li];
                    #pragma unroll
                    for (int b = 1; b < BF; ++b) {
                        const float ov = part_b[c][b][li];
                        const uint8_t op = part_p[c][b][li];
                        // bf partitions f in ascending order, so strict < preserves first-minimal tie-break.
                        if (ov < bv) {
                            bv = ov;
                            bp = op;
                        }
                    }
                    best_s[nxt][c][li] = bv;
                    const int cl = c_local0 + c;
                    if (cl < m) {
                        const int lcol = loff + cl;
                        back[static_cast<int64_t>(lcol) * stride_col_back + row_off + li] = bp;
                    }
                }
            }
            __syncthreads();
        }
        cur = nxt;
    }

    // Fused final step (step = steps - 1) + exact first-minimal argmin over 16384 states.
    const int64_t xrow0 = static_cast<int64_t>(steps - 1) * (2 * static_cast<int64_t>(cols)) + goff;
    const int64_t xrow1 = xrow0 + cols;
    float x0v[BC], x1v[BC], w0v[BC], w1v[BC];
    #pragma unroll
    for (int c = 0; c < BC; ++c) {
        const int cl = c_local0 + c;
        x0v[c] = (cl < m) ? xptr[xrow0 + cl] : 0.0f;
        x1v[c] = (cl < m) ? xptr[xrow1 + cl] : 0.0f;
        w0v[c] = (HAS_W && cl < m) ? wptr[xrow0 + cl] : 1.0f;
        w1v[c] = (HAS_W && cl < m) ? wptr[xrow1 + cl] : 1.0f;
    }

    float my_best[BC];
    int my_st[BC];
    #pragma unroll
    for (int c = 0; c < BC; ++c) {
        my_best[c] = INFINITY;
        my_st[c] = 0;
    }

    #pragma unroll 4
    for (int f = f_start; f < f_end; ++f) {
        const int st = (li << 7) | f;
        const uint8_t code = codes_s[st];
        const float2 tv = vec_s[code];
        #pragma unroll
        for (int c = 0; c < BC; ++c) {
            const float prev = best_s[cur][c][li];
            const float d0 = __fsub_rn(x0v[c], tv.x);
            float e0 = __fmul_rn(d0, d0);
            const float d1 = __fsub_rn(x1v[c], tv.y);
            float e1 = __fmul_rn(d1, d1);
            if constexpr (HAS_W) {
                e0 = __fmul_rn(e0, w0v[c]);
                e1 = __fmul_rn(e1, w1v[c]);
            }
            const float cost = path_cost_exact(prev, __fadd_rn(e0, e1));
            if ((cost < my_best[c]) || (cost == my_best[c] && st < my_st[c])) {
                my_best[c] = cost;
                my_st[c] = st;
            }
        }
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int NWARPS = THREADS / 32;
    #pragma unroll
    for (int c = 0; c < BC; ++c) {
        float bv = my_best[c];
        int bs = my_st[c];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int os = __shfl_down_sync(0xffffffffu, bs, off);
            if ((ov < bv) || (ov == bv && os < bs)) {
                bv = ov;
                bs = os;
            }
        }
        if (lane == 0) {
            red_val[c][warp] = bv;
            red_idx[c][warp] = bs;
        }
    }
    __syncthreads();

    if (tid < BC) {
        const int c = tid;
        const int cl = c_local0 + c;
        if (cl < m) {
            const int lcol = loff + cl;
            float bv = red_val[c][0];
            int bs = red_idx[c][0];
            for (int w = 1; w < NWARPS; ++w) {
                const float ov = red_val[c][w];
                const int os = red_idx[c][w];
                if ((ov < bv) || (ov == bv && os < bs)) {
                    bv = ov;
                    bs = os;
                }
            }
            final_cost_out[lcol] = bv;
            int s = bs;
            const uint8_t* bcol = back + static_cast<int64_t>(lcol) * stride_col_back;
            for (int t = steps - 1; t >= 0; --t) {
                states_out[static_cast<int64_t>(t) * nmax + lcol] = static_cast<int64_t>(s);
                const int lowbits = s >> 7;
                const int p = static_cast<int>(bcol[static_cast<int64_t>(t) * LOW + lowbits]);
                s = (p << 7) | lowbits;
            }
        }
    }
}


// ============================================================================
// Fan-parallel kernel: arity 2 over 16 KiB uint8 codes + 256 float2 grid vectors
// (R in 1..8 except R = 7, which keeps viterbi_r7_a2_u8_kernel above), and arity 1
// over the FP32 table read through __ldg (R = 1 or R in 6..8)
// ============================================================================
// Thread (bf, lt) owns classes li0 = lt * K .. li0 + K - 1 of each of BC columns and scans
// predecessors f in [bf * F_PER, (bf + 1) * F_PER).  THREADS sets the split: a class
// buffer of LOW >= THREADS classes gives each thread K = LOW / THREADS classes and the
// whole fan (BF = 1); a narrower one gives each class BF = THREADS / LOW fan partitions
// (K = 1), whose minima combine in ascending partition order with a strict <, which keeps
// the first minimal predecessor.  Final-step reduction scratch overlays the class minima.
template <int ARITY_, int RATE_, int BC_, int THREADS_>
struct FanSpec {
    static constexpr int ARITY = ARITY_;
    static constexpr int RATE = RATE_;
    static constexpr int BC = BC_;
    static constexpr int THREADS = THREADS_;
    static constexpr int LOW = kStates >> RATE;
    static constexpr int FAN = 1 << RATE;
    static constexpr int K = LOW >= THREADS ? LOW / THREADS : 1;
    static constexpr int BF = LOW >= THREADS ? 1 : THREADS / LOW;
    static constexpr int TABLE_BYTES = ARITY == 2 ? kStates + 256 * static_cast<int>(sizeof(float2)) : 0;
    static constexpr int PART_BYTES = BF > 1 ? BC * BF * LOW * 5 : 0;
    static constexpr int MIN_BLOCKS = THREADS == 1024 ? 1 : 2;
    // A second buffer of class minima removes the barrier before the minima are written
    // when one thread owns a class (BF = 1).  With BF > 1 the partition combine already
    // runs between two barriers, after every read of the buffer it rewrites.  A 1024-thread
    // CTA fills the thread budget of a 1536-thread SM alone, so its second buffer costs no
    // residency there.
    static constexpr bool DBL_BUF = BF == 1 && (THREADS == 1024 || TABLE_BYTES + 2 * BC * LOW * 4 <= 48 * 1024);
    static constexpr int BUFS = DBL_BUF ? 2 : 1;
    static constexpr int SMEM_BYTES = TABLE_BYTES + BUFS * BC * LOW * 4 + PART_BYTES;
    // Past the 48 KiB static limit the class minima and the code table are dynamic shared memory.
    static constexpr bool DYN = SMEM_BYTES > 48 * 1024;
    static_assert(!DYN || BF == 1, "dynamic shared memory holds no partition scratch");
    static_assert(SMEM_BYTES <= kMaxBlockSmem, "shared memory per CTA must fit every SM 8.x+ opt-in");
};

// The launch shape a (arity, rate, BC) runs.  At R <= 2 one thread stores one traceback byte
// (LOW * R / 8 = 1024 threads); above, 256 threads at four columns per CTA, else 512.
template <int ARITY, int RATE, int BC>
using FanOf = FanSpec<ARITY, RATE, BC,
                      RATE <= 2 ? (kStates >> RATE) * pred_bits(RATE) / 8 : BC == 4 ? 256 : 512>;

// Keep the same threads, column count and traceback. On smaller devices
// the indexed table can stay in global memory even with one minima buffer.
template <typename S, bool STAGE = true>
struct SingleFan : S {
    static_assert(S::DBL_BUF && S::BF == 1);
    static constexpr bool DBL_BUF = false;
    static constexpr int BUFS = 1;
    static constexpr int TABLE_BYTES = STAGE ? S::TABLE_BYTES : 0;
    static constexpr int SMEM_BYTES = TABLE_BYTES + S::BC * S::LOW * 4;
    static constexpr bool DYN = SMEM_BYTES > 48 * 1024;
};

// A fan spec's class minima: a static array, or the start of dynamic shared memory.
template <typename S>
__device__ __forceinline__ auto& fan_minima() {
    if constexpr (S::DYN) {
        extern __shared__ __align__(16) float fan_dyn_smem[];
        return *reinterpret_cast<float (*)[S::BUFS][S::BC][S::LOW]>(fan_dyn_smem);
    } else {
        __shared__ __align__(16) float minima[S::BUFS][S::BC][S::LOW];
        return minima;
    }
}

// One step's column targets: arity 1 reads row ``at``, arity 2 rows ``at`` and ``at + cols``.
template <bool HAS_W>
__device__ __forceinline__ void load_targets(
    float& x, float& w, const float* xptr, const float* wptr, int64_t at, int
) {
    x = xptr[at];
    w = HAS_W ? wptr[at] : 1.0f;
}

template <bool HAS_W>
__device__ __forceinline__ void load_targets(
    float2& x, float2& w, const float* xptr, const float* wptr, int64_t at, int cols
) {
    x = make_float2(xptr[at], xptr[at + cols]);
    w = HAS_W ? make_float2(wptr[at], wptr[at + cols]) : make_float2(1.0f, 1.0f);
}

// Whether a step's targets sit inside the fast path's no-overflow bound (see the table check).
template <bool HAS_W>
__device__ __forceinline__ bool fast_range(float x, float w) {
    return fabsf(x) <= 5e8f && (!HAS_W || fabsf(w) <= 1e18f);
}

template <bool HAS_W>
__device__ __forceinline__ bool fast_range(float2 x, float2 w) {
    return fast_range<HAS_W>(x.x, w.x) && fast_range<HAS_W>(x.y, w.y);
}

// The reference's branch cost: ``(d*d) * w`` per coordinate, then the arity sum.
template <bool HAS_W>
__device__ __forceinline__ float branch_cost(float x, float w, float t) {
    const float d = __fsub_rn(x, t);
    float br = __fmul_rn(d, d);
    if constexpr (HAS_W) {
        br = __fmul_rn(br, w);
    }
    return br;
}

template <bool HAS_W>
__device__ __forceinline__ float branch_cost(float2 x, float2 w, float2 t) {
    return __fadd_rn(branch_cost<HAS_W>(x.x, w.x, t.x), branch_cost<HAS_W>(x.y, w.y, t.y));
}

// Columns past ``m`` carry zero targets and unit weights; no output reads their costs.
__device__ __forceinline__ void blank_targets(float& x, float& w) {
    x = 0.0f;
    w = 1.0f;
}

__device__ __forceinline__ void blank_targets(float2& x, float2& w) {
    x = make_float2(0.0f, 0.0f);
    w = make_float2(1.0f, 1.0f);
}

// The arity-2 table, staged in shared memory: uint8 codes into 256 float2 grid vectors.
struct CodeTable {
    const uint8_t* codes;
    const float2* vecs;

    __device__ __forceinline__ float2 at(int st) const {
        return vecs[codes[st]];
    }

    // The vectors of states off .. off + K - 1, their K codes read as one word.
    template <int K>
    __device__ __forceinline__ void row(float2 (&tv)[K], int off) const {
        if constexpr (K == 1) {
            tv[0] = at(off);
        } else {
            static_assert(K <= 8, "one word holds at most eight codes");
            using W = std::conditional_t<K == 2, uint16_t, std::conditional_t<K == 4, uint32_t, uint64_t>>;
            W word;
            std::memcpy(&word, codes + off, sizeof(W));
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                tv[k] = vecs[static_cast<uint8_t>(word >> (8 * k))];
            }
        }
    }
};

// The arity-1 table, read through the read-only cache: one FP32 value per state.
struct DenseTable {
    const float* tbl;

    __device__ __forceinline__ float at(int st) const {
        return __ldg(tbl + st);
    }

    // The values of states off .. off + K - 1: one load, or K / 4 float4 loads (off % K == 0).
    template <int K>
    __device__ __forceinline__ void row(float (&tv)[K], int off) const {
        if constexpr (K == 1) {
            tv[0] = at(off);
        } else {
            static_assert(K % 4 == 0, "arity-1 rows load whole float4s");
            #pragma unroll
            for (int i = 0; i < K; i += 4) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(tbl + off + i));
                tv[i] = v.x; tv[i + 1] = v.y; tv[i + 2] = v.z; tv[i + 3] = v.w;
            }
        }
    }
};

template <typename S, bool HAS_W>
__global__ void __launch_bounds__(S::THREADS, S::MIN_BLOCKS) viterbi_fan_kernel(
    const float* __restrict__ xptr,          // [steps, ARITY, cols]
    const float* __restrict__ wptr,          // [steps, ARITY, cols] or nullptr when !HAS_W
    const float* __restrict__ tbl_f32,       // arity 1: [16384]; arity 2: nullptr
    const uint8_t* __restrict__ codes_in,    // arity 2: [16384], 4-byte aligned; arity 1: nullptr
    const float2* __restrict__ vec2_in,      // arity 2: [256], 8-byte aligned; arity 1: nullptr
    const int32_t* __restrict__ ctl,         // [3]: (goff, loff, m)
    uint8_t* __restrict__ back,              // [nmax, steps, BACK_ROW_BYTES]
    int64_t* __restrict__ states_out,        // [steps, nmax]
    float* __restrict__ final_cost_out,      // [nmax]
    int cols,
    int steps,
    int nmax,
    int width
) {
    const int goff = ctl[0];
    const int loff = ctl[1];
    const int m = ctl[2];
    if (goff < 0 || loff < 0 || m <= 0 || m > width || m > cols - goff || m > nmax - loff) {
        __trap();
    }
    constexpr int BC = S::BC;
    const int c_local0 = static_cast<int>(blockIdx.x) * BC;
    if (c_local0 >= m || steps <= 0) {
        return;
    }

    constexpr int ARITY = S::ARITY;
    constexpr int RATE = S::RATE;
    constexpr int THREADS = S::THREADS;
    constexpr int LOW = S::LOW;
    constexpr int K = S::K;
    constexpr int BF = S::BF;
    constexpr int LT = LOW / K;
    constexpr int F_PER = S::FAN / BF;
    constexpr int BITS = pred_bits(RATE);
    constexpr int BACK_ROW_BYTES = LOW * BITS / 8;
    using Vt = std::conditional_t<ARITY == 1, float, float2>;
    static_assert(ARITY == 1 || ARITY == 2, "arity 1 reads an FP32 table, arity 2 uint8 codes");
    static_assert(BF * LT == THREADS && F_PER * BF == S::FAN, "THREADS splits classes and fan exactly");
    static_assert(BF == 1 || (K == 1 && BITS == 8), "a fan partition owns one class and stores a byte");
    static_assert(K == 1 || K == 2 || K == 4 || K == 8, "code loads and minima stores cover K in {1, 2, 4, 8}");
    // A thread's K states are one predecessor class (K <= FAN) or K / FAN whole classes: the
    // classes of states off .. off + K - 1 are pidx + k / FAN when FAN divides off = f * LOW + li0.
    static_assert(K <= S::FAN || (K % S::FAN == 0 && LOW % S::FAN == 0),
                  "a thread's K states span whole predecessor classes");
    constexpr int NP = K > S::FAN ? K / S::FAN : 1;
    static_assert(LOW >= 64 && THREADS <= 1024, "final-step reduction scratch needs 64 floats per column");
    static_assert(kStates <= (1 << 23), "state index must fit in normal-float mantissa bits");

    auto& best_s = fan_minima<S>();

    const int tid = static_cast<int>(threadIdx.x);
    const int lt = tid % LT;
    const int bf_id = tid / LT;
    const int li0 = lt * K;
    const int f0 = bf_id * F_PER;
    const int64_t stride_col_back = static_cast<int64_t>(steps) * BACK_ROW_BYTES;

    // Stage the table and check it in the same pass, with zero host sync.  Every table
    // coordinate within |t| <= 5e8 and every step's targets within |x| <= 5e8, weights
    // within |w| <= 1e18 bound each coordinate's term by 1e36 and the arity-2 sum by
    // 2e36 < FLT_MAX, so the fast path's branch costs are finite.
    std::conditional_t<ARITY == 1, DenseTable, CodeTable> table;
    int local_ok_fin = 1;
    if constexpr (ARITY == 1) {
        for (int idx = tid; idx < kStates; idx += THREADS) {
            if (!(fabsf(tbl_f32[idx]) <= 5e8f)) {
                local_ok_fin = 0;
            }
        }
        table = DenseTable{tbl_f32};
    } else if constexpr (!S::TABLE_BYTES) {
        table = CodeTable{codes_in, vec2_in};
        for (int idx = tid; idx < 256; idx += THREADS) {
            local_ok_fin &= fast_range<false>(vec2_in[idx], float2{});
        }
    } else {
        uint8_t* codes_s;
        float2* vec_s;
        if constexpr (S::DYN) {
            // Dynamic layout: class minima, then the 16 KiB codes, then the grid vectors.
            codes_s = reinterpret_cast<uint8_t*>(&best_s) + sizeof(best_s);
            vec_s = reinterpret_cast<float2*>(codes_s + kStates);
        } else {
            __shared__ __align__(16) uint8_t codes_static[kStates];
            __shared__ __align__(16) float2 vec_static[256];
            codes_s = codes_static;
            vec_s = vec_static;
        }
        for (int idx = tid * 4; idx < kStates; idx += THREADS * 4) {
            *reinterpret_cast<uint32_t*>(codes_s + idx) = *reinterpret_cast<const uint32_t*>(codes_in + idx);
        }
        for (int idx = tid; idx < 256; idx += THREADS) {
            const float2 v = vec2_in[idx];
            vec_s[idx] = v;
            if (!(fabsf(v.x) <= 5e8f) || !(fabsf(v.y) <= 5e8f)) {
                local_ok_fin = 0;
            }
        }
        table = CodeTable{codes_s, vec_s};
    }

    // Step 0: class 0 at zero cost, every other class at +inf; every predecessor 0.
    for (int i = tid; i < BC * LOW; i += THREADS) {
        best_s[0][i / LOW][i % LOW] = (i % LOW == 0) ? 0.0f : INFINITY;
    }
    #pragma unroll
    for (int c = 0; c < BC; ++c) {
        if (c_local0 + c < m) {
            uint8_t* b0 = back + static_cast<int64_t>(loff + c_local0 + c) * stride_col_back;
            for (int i = tid; i < BACK_ROW_BYTES; i += THREADS) {
                b0[i] = 0;
            }
        }
    }
    const int all_fin = __syncthreads_and(local_ok_fin);

    int cur = 0;
    for (int step = 0; step < steps - 1; ++step) {
        const int nxt = S::DBL_BUF ? (cur ^ 1) : 0;
        const int64_t xrow = static_cast<int64_t>(step) * (ARITY * static_cast<int64_t>(cols)) + goff;
        Vt xv[BC];
        Vt wv[BC];
        bool safe = (all_fin != 0);
        #pragma unroll
        for (int c = 0; c < BC; ++c) {
            const int cl = c_local0 + c;
            if (cl < m) {
                load_targets<HAS_W>(xv[c], wv[c], xptr, wptr, xrow + cl, cols);
                safe = safe && fast_range<HAS_W>(xv[c], wv[c]);
            } else {
                blank_targets(xv[c], wv[c]);
            }
        }

        float b_acc[BC][K];
        uint8_t p_acc[BC][K];
        #pragma unroll
        for (int c = 0; c < BC; ++c) {
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                b_acc[c][k] = INFINITY;
                p_acc[c][k] = 0;
            }
        }

        // One predecessor row f: the fast spelling adds, the exact one maps a non-finite
        // branch to -inf.  ``safe`` is uniform per CTA and step, so the choice is one branch
        // outside the scan, and the rare exact scan stays rolled to spare registers.
        auto relax = [&](int f, auto safe_tag) __attribute__((always_inline)) {
            constexpr bool SAFE = decltype(safe_tag)::value;
            const int off = f * LOW + li0;
            const int pidx = off >> RATE;
            float prev_c[BC][NP];
            #pragma unroll
            for (int c = 0; c < BC; ++c) {
                #pragma unroll
                for (int j = 0; j < NP; ++j) {
                    prev_c[c][j] = best_s[cur][c][pidx + j];
                }
            }
            Vt tv[K];
            table.template row<K>(tv, off);
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                #pragma unroll
                for (int c = 0; c < BC; ++c) {
                    const float br = branch_cost<HAS_W>(xv[c], wv[c], tv[k]);
                    const float prev = prev_c[c][k / S::FAN];
                    float cand;
                    if constexpr (SAFE) {
                        cand = __fadd_rn(prev, br);
                    } else {
                        cand = path_cost_exact(prev, br);
                    }
                    if (cand < b_acc[c][k]) {
                        b_acc[c][k] = cand;
                        p_acc[c][k] = static_cast<uint8_t>(f);
                    }
                }
            }
        };
        if (safe) {
            #pragma unroll 4
            for (int i = 0; i < F_PER; ++i) {
                relax(f0 + i, std::true_type{});
            }
        } else {
            #pragma unroll 1
            for (int i = 0; i < F_PER; ++i) {
                relax(f0 + i, std::false_type{});
            }
        }

        const int64_t row_off = static_cast<int64_t>(step + 1) * BACK_ROW_BYTES;
        if constexpr (BF == 1) {
            // A single buffer is read and rewritten in place, so every read must land
            // before the first write; a double buffer writes the other half.
            if constexpr (!S::DBL_BUF) {
                __syncthreads();
            }
            #pragma unroll
            for (int c = 0; c < BC; ++c) {
                if constexpr (K == 1) {
                    best_s[nxt][c][li0] = b_acc[c][0];
                } else {
                    using Vec = std::conditional_t<K == 2, float2, float4>;
                    constexpr int VW = sizeof(Vec) / sizeof(float);
                    #pragma unroll
                    for (int i = 0; i < K; i += VW) {
                        Vec v;
                        std::memcpy(&v, &b_acc[c][i], sizeof(Vec));
                        std::memcpy(&best_s[nxt][c][li0 + i], &v, sizeof(Vec));
                    }
                }
                if (c_local0 + c < m) {
                    store_preds<BITS, K>(back + static_cast<int64_t>(loff + c_local0 + c) * stride_col_back + row_off,
                                         lt, li0, p_acc[c]);
                }
            }
        } else {
            __shared__ __align__(16) float part_b[BC][BF][LOW];
            __shared__ __align__(16) uint8_t part_p[BC][BF][LOW];
            #pragma unroll
            for (int c = 0; c < BC; ++c) {
                part_b[c][bf_id][li0] = b_acc[c][0];
                part_p[c][bf_id][li0] = p_acc[c][0];
            }
            __syncthreads();
            // Partitions hold ascending f ranges, so a strict < keeps the first minimal f.
            for (int i = tid; i < BC * LOW; i += THREADS) {
                const int c = i / LOW;
                const int li = i % LOW;
                float bv = part_b[c][0][li];
                uint8_t bp = part_p[c][0][li];
                #pragma unroll
                for (int b = 1; b < BF; ++b) {
                    const float ov = part_b[c][b][li];
                    if (ov < bv) {
                        bv = ov;
                        bp = part_p[c][b][li];
                    }
                }
                best_s[nxt][c][li] = bv;
                if (c_local0 + c < m) {
                    back[static_cast<int64_t>(loff + c_local0 + c) * stride_col_back + row_off + li] = bp;
                }
            }
        }
        __syncthreads();
        cur = nxt;
    }

    // Fused final step (step = steps - 1) + exact first-minimal argmin over 2^L states.
    const int64_t xrow = static_cast<int64_t>(steps - 1) * (ARITY * static_cast<int64_t>(cols)) + goff;
    Vt xv[BC];
    Vt wv[BC];
    #pragma unroll
    for (int c = 0; c < BC; ++c) {
        const int cl = c_local0 + c;
        if (cl < m) {
            load_targets<HAS_W>(xv[c], wv[c], xptr, wptr, xrow + cl, cols);
        } else {
            blank_targets(xv[c], wv[c]);
        }
    }

    float my_best[BC];
    int my_st[BC];
    #pragma unroll
    for (int c = 0; c < BC; ++c) {
        my_best[c] = INFINITY;
        my_st[c] = 0;
    }
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        const int li = li0 + k;
        float prev_c[BC];
        #pragma unroll
        for (int c = 0; c < BC; ++c) {
            prev_c[c] = best_s[cur][c][li];
        }
        #pragma unroll 4
        for (int i = 0; i < F_PER; ++i) {
            const int st = (li << RATE) | (f0 + i);
            const Vt tv = table.at(st);
            #pragma unroll
            for (int c = 0; c < BC; ++c) {
                const float cost = path_cost_exact(prev_c[c], branch_cost<HAS_W>(xv[c], wv[c], tv));
                if ((cost < my_best[c]) || (cost == my_best[c] && st < my_st[c])) {
                    my_best[c] = cost;
                    my_st[c] = st;
                }
            }
        }
    }
    // Reduction scratch reuses best_s[0]: every class minimum must be read first.
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int NWARPS = THREADS / 32;
    #pragma unroll
    for (int c = 0; c < BC; ++c) {
        float bv = my_best[c];
        int bs = my_st[c];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int os = __shfl_down_sync(0xffffffffu, bs, off);
            if ((ov < bv) || (ov == bv && os < bs)) {
                bv = ov;
                bs = os;
            }
        }
        if (lane == 0) {
            best_s[0][c][warp] = bv;
            // Pack state index in normal-float mantissa bits (exponent 127) so
            // no subnormal FTZ or NaN canonicalization can alter it.
            best_s[0][c][32 + warp] = __uint_as_float(0x3F800000u | static_cast<uint32_t>(bs));
        }
    }
    __syncthreads();

    if (tid < BC) {
        const int c = tid;
        const int cl = c_local0 + c;
        if (cl < m) {
            const int lcol = loff + cl;
            float bv = best_s[0][c][0];
            int bs = static_cast<int>(__float_as_uint(best_s[0][c][32]) & 0x007FFFFFu);
            for (int w = 1; w < NWARPS; ++w) {
                const float ov = best_s[0][c][w];
                const int os = static_cast<int>(__float_as_uint(best_s[0][c][32 + w]) & 0x007FFFFFu);
                if ((ov < bv) || (ov == bv && os < bs)) {
                    bv = ov;
                    bs = os;
                }
            }
            final_cost_out[lcol] = bv;
            int s = bs;
            const uint8_t* bcol = back + static_cast<int64_t>(lcol) * stride_col_back;
            for (int t = steps - 1; t >= 0; --t) {
                states_out[static_cast<int64_t>(t) * nmax + lcol] = static_cast<int64_t>(s);
                const int lowbits = s >> RATE;
                const int p = load_pred<BITS>(bcol, static_cast<int64_t>(t) * BACK_ROW_BYTES, lowbits);
                s = (p << (kWindowBits - RATE)) | lowbits;
            }
        }
    }
}

// Each group of BF threads finds one low class's first minimum. Keep the
// absolute state index so the same ordering also selects the final state.
constexpr int kWideThreads = 256;

struct StateCost {
    float cost;
    uint16_t state;

    __device__ void take(StateCost other) {
        if (other.cost < cost || (other.cost == cost && other.state < state)) {
            *this = other;
        }
    }
};

__device__ inline StateCost warp_first(StateCost best, int width) {
    for (int off = width / 2; off; off /= 2) {
        const float cost = __shfl_down_sync(0xffffffffu, best.cost, off, width);
        const unsigned state = __shfl_down_sync(0xffffffffu, unsigned(best.state), off, width);
        best.take({cost, static_cast<uint16_t>(state)});
    }
    return best;
}

template <int RATE, int BC, bool HAS_W>
__global__ void __launch_bounds__(kWideThreads) viterbi_wide_kernel(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ table,
    const int32_t* __restrict__ ctl, uint16_t* __restrict__ back,
    int64_t* __restrict__ states_out, float* __restrict__ final_cost,
    int cols, int steps, int nmax, int width
) {
    constexpr int LOW = kStates >> RATE, FAN = 1 << RATE;
    constexpr int BF = kWideThreads / LOW, WARPS = kWideThreads / 32;
    static_assert(RATE >= 9 && RATE <= kWindowBits);
    const int goff = ctl[0], loff = ctl[1], m = ctl[2];
    if (goff < 0 || loff < 0 || m <= 0 || m > width || m > cols - goff || m > nmax - loff) {
        __trap();
    }
    const int col = static_cast<int>(blockIdx.x) * BC;
    if (col >= m) {
        return;
    }
    const int tid = threadIdx.x, li = tid / BF, part = tid % BF;
    extern __shared__ __align__(16) uint16_t bf16[];
    int exact = 1;
    for (int i = 4 * tid; i < kStates; i += 4 * kWideThreads) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(table + i));
        const uint4 bits = make_uint4(__float_as_uint(v.x), __float_as_uint(v.y),
                                      __float_as_uint(v.z), __float_as_uint(v.w));
        exact &= ((bits.x | bits.y | bits.z | bits.w) & 0xffffu) == 0;
        const uint2 packed = make_uint2((bits.x >> 16) | (bits.y & 0xffff0000u),
                                        (bits.z >> 16) | (bits.w & 0xffff0000u));
        std::memcpy(bf16 + i, &packed, sizeof(packed));
    }
    __shared__ float best_s[2][BC][LOW];
    __shared__ StateCost warp_best[BC][WARPS];
    const int64_t stride = static_cast<int64_t>(steps) * LOW;
    if (part == 0) {
        #pragma unroll
        for (int c = 0; c < BC; ++c) {
            best_s[0][c][li] = li == 0 ? 0.0f : INFINITY;
            if (col + c < m) {
                back[(static_cast<int64_t>(loff) + col + c) * stride + li] = 0;
            }
        }
    }
    const bool use_bf16 = __syncthreads_and(exact);
    for (int t = 0; t < steps; ++t) {
        const bool last = t == steps - 1;
        const int64_t row = static_cast<int64_t>(t) * cols + goff + col;
        float xv[BC], wv[BC];
        StateCost winners[BC];
        // At LOW=1 the four fan entries are contiguous in either table.
        constexpr int K = LOW == 1 ? 4 : 1;
        #pragma unroll
        for (int c = 0; c < BC; ++c) {
            if (col + c < m) {
                load_targets<HAS_W>(xv[c], wv[c], x, w, row + c, cols);
            } else {
                blank_targets(xv[c], wv[c]);
            }
            winners[c] = {INFINITY, static_cast<uint16_t>(part * K * LOW + li)};
        }
        for (int f = part * K; f < FAN; f += BF * K) {
            const int st = f * LOW + li;
            float v[K];
            if constexpr (K == 4) {
                if (use_bf16) {
                    load_row<K, true>(v, table, bf16, st);
                } else {
                    load_row<K, false>(v, table, nullptr, st);
                }
            } else {
                v[0] = use_bf16 ? bf16_u16_to_f32(bf16[st]) : __ldg(table + st);
            }
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                const uint16_t state = static_cast<uint16_t>(st + k * LOW);
                #pragma unroll
                for (int c = 0; c < BC; ++c) {
                    const float br = branch_cost<HAS_W>(xv[c], wv[c], v[k]);
                    const float cost = path_cost_exact(best_s[t & 1][c][state >> RATE], br);
                    // The lane scans ascending states, including when all costs are +inf.
                    if (cost < winners[c].cost) {
                        winners[c] = {cost, state};
                    }
                }
            }
        }
        constexpr int GROUP = BF < 32 ? BF : 32;
        #pragma unroll
        for (int c = 0; c < BC; ++c) {
            winners[c] = warp_first(winners[c], last ? 32 : GROUP);
            if ((last || BF > 32) && tid % 32 == 0) {
                warp_best[c][tid / 32] = winners[c];
            }
        }
        if (last || BF > 32) {
            __syncthreads();
        }
        if (last) {
            if (tid < BC && col + tid < m) {
                StateCost best = warp_best[tid][0];
                for (int i = 1; i < WARPS; ++i) {
                    best.take(warp_best[tid][i]);
                }
                const int lcol = loff + col + tid;
                final_cost[lcol] = best.cost;
                int state = best.state;
                for (int step = t; step >= 0; --step) {
                    states_out[static_cast<int64_t>(step) * nmax + lcol] = state;
                    const int low = state >> RATE;
                    const uint16_t pred = back[static_cast<int64_t>(lcol) * stride
                                               + static_cast<int64_t>(step) * LOW + low];
                    state = pred * LOW + low;
                }
            }
            return;
        }
        if (part == 0) {
            #pragma unroll
            for (int c = 0; c < BC; ++c) {
                StateCost best = winners[c];
                for (int i = 1; i < BF / 32; ++i) {
                    best.take(warp_best[c][tid / 32 + i]);
                }
                best_s[(t + 1) & 1][c][li] = best.cost;
                if (col + c < m) {
                    back[(static_cast<int64_t>(loff) + col + c) * stride
                         + static_cast<int64_t>(t + 1) * LOW + li] = best.state >> (kWindowBits - RATE);
                }
            }
        }
        __syncthreads();
    }
}

template <typename S>
void dispatch_a1_weighted(
    const float* xptr, const float* wptr, const float* tbl, const int32_t* ctl,
    uint8_t* back, int64_t* out, float* fcost,
    int cols, int steps, int nmax, int width, bool has_w, int dev_idx, cudaStream_t stream
) {
    const int blocks = (width + S::BC - 1) / S::BC;
    constexpr int dyn_bytes = S::USE_BF16_SMEM ? kBf16SmemBytes : 0;
    auto fn = smem_kernel<dyn_bytes, viterbi_a1_kernel<S, true>, viterbi_a1_kernel<S, false>>(dev_idx, has_w);
    if constexpr (S::USE_BF16_SMEM && S::BC > 1) {
        if (!fn) {
            using Narrow = A1Spec<S::RATE, 1, S::THREADS, true, false, false, 1>;
            return dispatch_a1_weighted<Narrow>(xptr, wptr, tbl, ctl, back, out, fcost,
                                                cols, steps, nmax, width, has_w, dev_idx, stream);
        }
    }
    TORCH_CHECK(fn, "viterbi_a1_kernel exceeds shared memory");
    fn<<<blocks, S::THREADS, dyn_bytes, stream>>>(
        xptr, wptr, tbl, ctl, back, out, fcost, cols, steps, nmax, width);
}

template <typename S>
void dispatch_fan(
    const float* xptr, const float* wptr, const float* tbl, const uint8_t* codes, const float2* vec2,
    const int32_t* ctl, uint8_t* back, int64_t* out, float* fcost,
    int cols, int steps, int nmax, int width, bool has_w, int dev_idx, cudaStream_t stream
) {
    const int blocks = (width + S::BC - 1) / S::BC;
    auto launch = [&](auto spec) {
        using T = decltype(spec);
        constexpr int dyn_bytes = T::DYN ? T::SMEM_BYTES : 0;
        static_assert(!T::DYN || T::BUFS * T::BC * T::LOW == kStates || dyn_bytes == kIndexedFanSmemBytes);
        auto fn = smem_kernel<dyn_bytes, viterbi_fan_kernel<T, true>, viterbi_fan_kernel<T, false>>(dev_idx, has_w);
        if (!fn) return false;
        fn<<<blocks, T::THREADS, dyn_bytes, stream>>>(
            xptr, wptr, tbl, codes, vec2, ctl, back, out, fcost, cols, steps, nmax, width);
        return true;
    };
    if (launch(S{})) return;
    if constexpr (S::DYN) {
        if (launch(SingleFan<S>{})) return;
        if constexpr (SingleFan<S>::DYN) {
            if (launch(SingleFan<S, false>{})) return;
        }
    }
    TORCH_CHECK(false, "viterbi_fan_kernel exceeds shared memory");
}

template <int BC, int BF>
void dispatch_r7_weighted(
    const float* xptr, const float* wptr, const uint8_t* codes, const float2* vec2,
    const int32_t* ctl, uint8_t* back, int64_t* out, float* fcost,
    int cols, int steps, int nmax, int width, bool has_w, cudaStream_t stream
) {
    const int blocks = (width + BC - 1) / BC;
    const int threads = BF * 128;
    if (has_w) {
        viterbi_r7_a2_u8_kernel<BC, BF, true><<<blocks, threads, 0, stream>>>(
            xptr, wptr, codes, vec2, ctl, back, out, fcost, cols, steps, nmax, width);
    } else {
        viterbi_r7_a2_u8_kernel<BC, BF, false><<<blocks, threads, 0, stream>>>(
            xptr, nullptr, codes, vec2, ctl, back, out, fcost, cols, steps, nmax, width);
    }
}


void check_no_output_overlap(
    const torch::Tensor& back,
    const torch::Tensor& states_out,
    const torch::Tensor& final_cost,
    const torch::Tensor& tuples,
    const c10::optional<torch::Tensor>& wrows,
    const torch::Tensor& ctl,
    const torch::Tensor& tbl_a,
    const c10::optional<torch::Tensor>& tbl_b
) {
    TORCH_CHECK(!ranges_overlap(back, states_out)
                && !ranges_overlap(back, final_cost)
                && !ranges_overlap(states_out, final_cost),
                "output buffers (back, states_out, final_cost) must not overlap");
    const torch::Tensor* outs[3] = {&back, &states_out, &final_cost};
    for (const torch::Tensor* out : outs) {
        TORCH_CHECK(!ranges_overlap(*out, tuples)
                    && !ranges_overlap(*out, ctl)
                    && !ranges_overlap(*out, tbl_a),
                    "output buffer must not overlap input tensors");
        if (wrows.has_value()) {
            TORCH_CHECK(!ranges_overlap(*out, *wrows), "output buffer must not overlap wrows");
        }
        if (tbl_b.has_value()) {
            TORCH_CHECK(!ranges_overlap(*out, *tbl_b), "output buffer must not overlap table tensors");
        }
    }
}

// What a launch reads once the checks both bindings share have passed.
struct Launch {
    int steps;
    int cols;
    int nmax;
    int width;
    const float* wptr;
};

// The checks both bindings share: targets, weights, descriptor, the three outputs (each
// backpointer row packed at pred_bits(rate)), and that no output overlaps an input.
// Each binding checks its own table tensors first; tbl_a and tbl_b name them here.
Launch checked_launch(
    const torch::Tensor& tuples, const c10::optional<torch::Tensor>& wrows, const torch::Tensor& ctl,
    const torch::Tensor& back, const torch::Tensor& states_out, const torch::Tensor& final_cost,
    const torch::Tensor& tbl_a, const c10::optional<torch::Tensor>& tbl_b,
    int64_t arity, int64_t rate, int64_t width
) {
    TORCH_CHECK(tuples.is_cuda() && tuples.is_contiguous() && tuples.dtype() == torch::kFloat32
                && !tuples.is_neg() && tuples.dim() == 3 && tuples.size(1) == arity,
                "tuples must be contiguous non-negated CUDA float32[steps, ", arity, ", cols]");
    const auto dev = tuples.device();
    TORCH_CHECK(ctl.device() == dev && ctl.is_contiguous() && ctl.dtype() == torch::kInt32
                && !ctl.is_neg() && ctl.numel() >= 3,
                "ctl must be contiguous non-negated int32[3] on tuples device");
    TORCH_CHECK(back.device() == dev && back.is_contiguous() && back.dtype() == (rate > 8 ? torch::kInt16 : torch::kUInt8)
                && !back.is_neg() && back.dim() == 3,
                "back must be contiguous non-negated ", rate > 8 ? "int16" : "uint8",
                "[nmax, steps, row_elements] on tuples device");
    TORCH_CHECK(states_out.device() == dev && states_out.is_contiguous() && states_out.dtype() == torch::kInt64
                && !states_out.is_neg() && states_out.dim() == 2,
                "states_out must be contiguous non-negated int64[steps, nmax] on tuples device");
    TORCH_CHECK(final_cost.device() == dev && final_cost.is_contiguous() && final_cost.dtype() == torch::kFloat32
                && !final_cost.is_neg() && final_cost.dim() == 1,
                "final_cost must be contiguous non-negated float32[nmax] on tuples device");
    const float* wptr = nullptr;
    if (wrows.has_value()) {
        TORCH_CHECK(wrows->device() == dev && wrows->is_contiguous() && wrows->dtype() == torch::kFloat32
                    && !wrows->is_neg() && wrows->sizes() == tuples.sizes(),
                    "wrows must be contiguous non-negated float32 matching tuples shape and device");
        wptr = wrows->data_ptr<float>();
    }

    const int64_t steps64 = tuples.size(0);
    const int64_t cols64 = tuples.size(2);
    const int64_t nmax64 = back.size(0);
    constexpr int64_t kMaxDim = static_cast<int64_t>(std::numeric_limits<int>::max()) - 4;
    TORCH_CHECK(steps64 >= 0 && steps64 <= kMaxDim
                && cols64 >= 0 && cols64 <= kMaxDim
                && nmax64 >= 0 && nmax64 <= kMaxDim,
                "tensor dimensions exceed int32 kernel bounds");
    TORCH_CHECK(width >= 0 && width <= nmax64, "width must be in [0, nmax]");
    const int bits = pred_bits(static_cast<int>(rate));
    TORCH_CHECK(back.size(1) == steps64
                && back.size(2) * back.element_size() == int64_t{kStates >> rate} * bits / 8,
                "back shape mismatch for arity-", arity, " rate ", rate);
    if (bits != 8) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(back.data_ptr()) % 2 == 0,
                    "back buffer must be 2-byte aligned");
    }
    TORCH_CHECK(states_out.size(0) == steps64 && states_out.size(1) == nmax64,
                "states_out shape mismatch");
    TORCH_CHECK(final_cost.size(0) == nmax64, "final_cost shape mismatch");
    check_no_output_overlap(back, states_out, final_cost, tuples, wrows, ctl, tbl_a, tbl_b);
    return Launch{static_cast<int>(steps64), static_cast<int>(cols64), static_cast<int>(nmax64),
                  static_cast<int>(width), wptr};
}

}  // namespace

void viterbi_a1_fused(
    torch::Tensor tuples,
    c10::optional<torch::Tensor> wrows,
    torch::Tensor table,
    torch::Tensor ctl,
    torch::Tensor back,
    torch::Tensor states_out,
    torch::Tensor final_cost,
    int64_t rate,
    int64_t width,
    int64_t bc
) {
    TORCH_CHECK(rate >= 1 && rate <= kWindowBits, "viterbi_a1_fused supports rate in 1..14, got ", rate);
    TORCH_CHECK(table.device() == tuples.device() && table.is_contiguous() && table.dtype() == torch::kFloat32
                && !table.is_neg() && table.numel() == kStates,
                "table must be contiguous non-negated float32[16384] on tuples device");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(table.data_ptr<float>()) % 16 == 0,
                "table data_ptr must be 16-byte aligned");
    const Launch l = checked_launch(tuples, wrows, ctl, back, states_out, final_cost,
                                    table, c10::nullopt, 1, rate, width);
    if (l.steps <= 0 || l.width <= 0) {
        return;
    }
    c10::cuda::CUDAGuard device_guard(tuples.device());
    const int dev_idx = tuples.device().index();
    auto stream = at::cuda::getCurrentCUDAStream(dev_idx).stream();
    auto run = [&](auto spec) {
        dispatch_a1_weighted<decltype(spec)>(
            tuples.data_ptr<float>(), l.wptr, table.data_ptr<float>(), ctl.data_ptr<int32_t>(),
            back.data_ptr<uint8_t>(), states_out.data_ptr<int64_t>(), final_cost.data_ptr<float>(),
            l.cols, l.steps, l.nmax, l.width, wrows.has_value(), dev_idx, stream);
    };
    auto fan = [&](auto spec) {
        dispatch_fan<decltype(spec)>(
            tuples.data_ptr<float>(), l.wptr, table.data_ptr<float>(), nullptr, nullptr, ctl.data_ptr<int32_t>(),
            back.data_ptr<uint8_t>(), states_out.data_ptr<int64_t>(), final_cost.data_ptr<float>(),
            l.cols, l.steps, l.nmax, l.width, wrows.has_value(), dev_idx, stream);
    };
    auto wide = [&]<int R, int B>() {
        const int blocks = (l.width + B - 1) / B;
        auto kernel = smem_kernel<kBf16SmemBytes, viterbi_wide_kernel<R, B, true>,
                                  viterbi_wide_kernel<R, B, false>>(dev_idx, wrows.has_value());
        TORCH_CHECK(kernel, "viterbi_wide_kernel exceeds shared memory");
        kernel<<<blocks, kWideThreads, kBf16SmemBytes, stream>>>(
            tuples.data_ptr<float>(), l.wptr, table.data_ptr<float>(), ctl.data_ptr<int32_t>(),
            reinterpret_cast<uint16_t*>(back.data_ptr<int16_t>()), states_out.data_ptr<int64_t>(),
            final_cost.data_ptr<float>(), l.cols, l.steps, l.nmax, l.width);
    };
    // A1Spec<RATE, BC, THREADS, BF16 smem, double buffer, full fan unroll, min CTAs/SM>.
    // Shared memory per CTA = class minima (BUFS * BC * LOW * 4) + 32 KiB when BF16.
    // Rates 6..8 (LOW <= 256) split the fan across threads instead: FanOf<1, RATE, BC>.
    if (rate == 1 && bc == 1) {
        fan(FanOf<1, 1, 1>{});
    } else if (rate == 2 && bc == 2) {
        run(A1Spec<2, 2, 1024, false, false, true, 1>{});  // 32 KiB
    } else if (rate == 2 && bc == 1) {
        run(A1Spec<2, 1, 1024, false, true, true, 1>{});   // 32 KiB (double buffer)
    } else if (rate == 3 && bc == 2) {
        run(A1Spec<3, 2, 512, true, false, true, 2>{});    // 16 + 32 KiB
    } else if (rate == 3 && bc == 1) {
        run(A1Spec<3, 1, 512, true, false, false, 1>{});   //  8 + 32 KiB
    } else if (rate == 4 && bc == 4) {
        run(A1Spec<4, 4, 256, false, true, false, 3>{});   // 32 KiB (3 CTA/SM, 1 barrier/step, co-resides with R=3)
    } else if (rate == 4 && bc == 2) {
        run(A1Spec<4, 2, 256, false, true, false, 4>{});   // 16 KiB
    } else if (rate == 4 && bc == 1) {
        run(A1Spec<4, 1, 256, false, false, false, 1>{});  //  4 KiB
    } else if (rate == 5 && bc == 4) {
        run(A1Spec<5, 4, 256, true, true, false, 2>{});    // 16 + 32 KiB
    } else if (rate == 5 && bc == 2) {
        run(A1Spec<5, 2, 256, true, false, false, 1>{});   //  4 + 32 KiB
    } else if (rate == 5 && bc == 1) {
        run(A1Spec<5, 1, 256, true, false, false, 1>{});   //  2 + 32 KiB
    } else if (rate == 6 && bc == 4) {
        fan(FanOf<1, 6, 4>{});
    } else if (rate == 6 && bc == 2) {
        fan(FanOf<1, 6, 2>{});
    } else if (rate == 6 && bc == 1) {
        fan(FanOf<1, 6, 1>{});
    } else if (rate == 7 && bc == 4) {
        fan(FanOf<1, 7, 4>{});
    } else if (rate == 7 && bc == 2) {
        fan(FanOf<1, 7, 2>{});
    } else if (rate == 7 && bc == 1) {
        fan(FanOf<1, 7, 1>{});
    } else if (rate == 8 && bc == 4) {
        fan(FanOf<1, 8, 4>{});
    } else if (rate == 8 && bc == 2) {
        fan(FanOf<1, 8, 2>{});
    } else if (rate == 8 && bc == 1) {
        fan(FanOf<1, 8, 1>{});
    } else if (rate == 9 && bc == 4) {
        wide.operator()<9, 4>();
    } else if (rate == 9 && bc == 2) {
        wide.operator()<9, 2>();
    } else if (rate == 9 && bc == 1) {
        wide.operator()<9, 1>();
    } else if (rate == 10 && bc == 4) {
        wide.operator()<10, 4>();
    } else if (rate == 10 && bc == 2) {
        wide.operator()<10, 2>();
    } else if (rate == 10 && bc == 1) {
        wide.operator()<10, 1>();
    } else if (rate == 11 && bc == 4) {
        wide.operator()<11, 4>();
    } else if (rate == 11 && bc == 2) {
        wide.operator()<11, 2>();
    } else if (rate == 11 && bc == 1) {
        wide.operator()<11, 1>();
    } else if (rate == 12 && bc == 4) {
        wide.operator()<12, 4>();
    } else if (rate == 12 && bc == 2) {
        wide.operator()<12, 2>();
    } else if (rate == 12 && bc == 1) {
        wide.operator()<12, 1>();
    } else if (rate == 13 && bc == 4) {
        wide.operator()<13, 4>();
    } else if (rate == 13 && bc == 2) {
        wide.operator()<13, 2>();
    } else if (rate == 13 && bc == 1) {
        wide.operator()<13, 1>();
    } else if (rate == 14 && bc == 4) {
        wide.operator()<14, 4>();
    } else if (rate == 14 && bc == 2) {
        wide.operator()<14, 2>();
    } else if (rate == 14 && bc == 1) {
        wide.operator()<14, 1>();
    } else {
        TORCH_CHECK(false, "viterbi_a1_fused rate=", rate, " does not support bc=", bc,
                    " (rate 1: bc 1; rates 2, 3: bc in {1, 2}; rates 4..14: bc in {1, 2, 4})");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void viterbi_a2_u8_fused(
    torch::Tensor tuples,
    c10::optional<torch::Tensor> wrows,
    torch::Tensor codes_u8,
    torch::Tensor vec2,
    torch::Tensor ctl,
    torch::Tensor back,
    torch::Tensor states_out,
    torch::Tensor final_cost,
    int64_t rate,
    int64_t width,
    int64_t bc
) {
    TORCH_CHECK(rate >= 1 && rate <= 8, "viterbi_a2_u8_fused supports rate in 1..8, got ", rate);
    TORCH_CHECK(codes_u8.device() == tuples.device() && codes_u8.is_contiguous() && codes_u8.dtype() == torch::kUInt8
                && !codes_u8.is_neg() && codes_u8.numel() == kStates,
                "codes_u8 must be contiguous non-negated uint8[16384] on tuples device");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(codes_u8.data_ptr<uint8_t>()) % 4 == 0,
                "codes_u8 data_ptr must be 4-byte aligned");
    TORCH_CHECK(vec2.device() == tuples.device() && vec2.is_contiguous() && vec2.dtype() == torch::kFloat32
                && !vec2.is_neg() && vec2.dim() == 2 && vec2.size(0) == 256 && vec2.size(1) == 2,
                "vec2 must be contiguous non-negated float32[256, 2] on tuples device");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(vec2.data_ptr<float>()) % 8 == 0,
                "vec2 data_ptr must be 8-byte aligned");
    const Launch l = checked_launch(tuples, wrows, ctl, back, states_out, final_cost,
                                    codes_u8, vec2, 2, rate, width);
    if (l.steps <= 0 || l.width <= 0) {
        return;
    }
    c10::cuda::CUDAGuard device_guard(tuples.device());
    const int dev_idx = tuples.device().index();
    auto stream = at::cuda::getCurrentCUDAStream(dev_idx).stream();
    auto run = [&](auto spec) {
        dispatch_fan<decltype(spec)>(
            tuples.data_ptr<float>(), l.wptr, nullptr, codes_u8.data_ptr<uint8_t>(),
            reinterpret_cast<const float2*>(vec2.data_ptr<float>()), ctl.data_ptr<int32_t>(),
            back.data_ptr<uint8_t>(), states_out.data_ptr<int64_t>(), final_cost.data_ptr<float>(),
            l.cols, l.steps, l.nmax, l.width, wrows.has_value(), dev_idx, stream);
    };
    if (rate == 1 && bc == 1) {
        run(FanOf<2, 1, 1>{});
    } else if (rate == 2 && bc == 2) {
        run(FanOf<2, 2, 2>{});
    } else if (rate == 2 && bc == 1) {
        run(FanOf<2, 2, 1>{});
    } else if (rate == 3 && bc == 2) {
        run(FanOf<2, 3, 2>{});
    } else if (rate == 3 && bc == 1) {
        run(FanOf<2, 3, 1>{});
    } else if (rate == 4 && bc == 4) {
        run(FanOf<2, 4, 4>{});
    } else if (rate == 4 && bc == 2) {
        run(FanOf<2, 4, 2>{});
    } else if (rate == 4 && bc == 1) {
        run(FanOf<2, 4, 1>{});
    } else if (rate == 5 && bc == 4) {
        run(FanOf<2, 5, 4>{});
    } else if (rate == 5 && bc == 2) {
        run(FanOf<2, 5, 2>{});
    } else if (rate == 5 && bc == 1) {
        run(FanOf<2, 5, 1>{});
    } else if (rate == 6 && bc == 4) {
        run(FanOf<2, 6, 4>{});
    } else if (rate == 6 && bc == 2) {
        run(FanOf<2, 6, 2>{});
    } else if (rate == 6 && bc == 1) {
        run(FanOf<2, 6, 1>{});
    } else if (rate == 7 && bc == 4) {
        dispatch_r7_weighted<4, 2>(
            tuples.data_ptr<float>(), l.wptr, codes_u8.data_ptr<uint8_t>(),
            reinterpret_cast<const float2*>(vec2.data_ptr<float>()), ctl.data_ptr<int32_t>(),
            back.data_ptr<uint8_t>(), states_out.data_ptr<int64_t>(), final_cost.data_ptr<float>(),
            l.cols, l.steps, l.nmax, l.width, wrows.has_value(), stream);
    } else if (rate == 7 && bc == 2) {
        dispatch_r7_weighted<2, 4>(
            tuples.data_ptr<float>(), l.wptr, codes_u8.data_ptr<uint8_t>(),
            reinterpret_cast<const float2*>(vec2.data_ptr<float>()), ctl.data_ptr<int32_t>(),
            back.data_ptr<uint8_t>(), states_out.data_ptr<int64_t>(), final_cost.data_ptr<float>(),
            l.cols, l.steps, l.nmax, l.width, wrows.has_value(), stream);
    } else if (rate == 7 && bc == 1) {
        dispatch_r7_weighted<1, 4>(
            tuples.data_ptr<float>(), l.wptr, codes_u8.data_ptr<uint8_t>(),
            reinterpret_cast<const float2*>(vec2.data_ptr<float>()), ctl.data_ptr<int32_t>(),
            back.data_ptr<uint8_t>(), states_out.data_ptr<int64_t>(), final_cost.data_ptr<float>(),
            l.cols, l.steps, l.nmax, l.width, wrows.has_value(), stream);
    } else if (rate == 8 && bc == 4) {
        run(FanOf<2, 8, 4>{});
    } else if (rate == 8 && bc == 2) {
        run(FanOf<2, 8, 2>{});
    } else if (rate == 8 && bc == 1) {
        run(FanOf<2, 8, 1>{});
    } else {
        TORCH_CHECK(false, "viterbi_a2_u8_fused rate=", rate, " does not support bc=", bc,
                    " (rate 1: bc 1; rates 2, 3: bc in {1, 2}; rates 4..8: bc in {1, 2, 4})");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("viterbi_a1_fused", &viterbi_a1_fused, "Fused L=14 arity-1 window Viterbi");
    m.def("viterbi_a2_u8_fused", &viterbi_a2_u8_fused, "Fused L=14 arity-2 uint8-code window Viterbi");
}
