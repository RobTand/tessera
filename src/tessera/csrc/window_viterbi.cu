/* Fused single-launch CUDA window Viterbi kernels for producer-side encoding.
 *
 * Implements the exact bitshift-trellis Viterbi recurrence defined in
 * ``tessera.encode.viterbi_window`` for L=14 shipping window rungs:
 *   - Arity 1, R in {3, 4, 5}: shared-memory class minima (double-buffered
 *     at R=4 BC in {2, 4} and R=5 BC=4 so one barrier per step suffices),
 *     4-bit nibble-packed backpointers for R in {3, 4}, final-step reduction
 *     scratch overlaid on the class minima, and exact BF16 dynamic shared-memory
 *     table staging (verified per-CTA with zero host sync via __syncthreads_and)
 *     with vectorized FP32 read-only loads for non-BF16 tables on R in {3, 5}.
 *     R=4 reads the FP32 table directly via __ldg.
 *   - Arity 2, R = 7: shared-memory 16 KiB uint8 code table + 2 KiB float2
 *     256-entry grid vectors + double-buffered 512 B class minima, parallelized
 *     over (BF, LOW).
 *
 * Every kernel fuses all T-1 step transitions, the final step, exact
 * first-minimal argmin reduction, final winning cost writeout, and in-CTA
 * traceback into one CUDA launch, reading and bounds-checking (goff, loff, m)
 * from ``ctl`` so it replays safely inside a captured CUDA graph across
 * arbitrary batch tails.
 *
 * Compiled with ``-O3 -fmad=false -std=c++20`` and explicit IEEE-754 intrinsics
 * (``__fsub_rn``, ``__fmul_rn``, ``__fadd_rn``) so zero FFMA instructions are
 * emitted and every state and winning cost matches the torch reference bit-for-bit.
 */

#include <atomic>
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

template <typename KernelFn>
void ensure_dyn_smem(std::atomic<uint64_t>& configured, KernelFn kernel, int dev_idx, int dyn_bytes) {
    if (dyn_bytes <= 0) {
        return;
    }
    if (dev_idx >= 0 && dev_idx < 64) {
        const uint64_t bit = uint64_t{1} << dev_idx;
        if (configured.load(std::memory_order_acquire) & bit) {
            return;
        }
        const cudaError_t err = cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_bytes);
        TORCH_CHECK(err == cudaSuccess,
                    "cudaFuncSetAttribute(MaxDynamicSharedMemorySize=", dyn_bytes,
                    ") failed: ", cudaGetErrorString(err));
        configured.fetch_or(bit, std::memory_order_release);
    } else {
        const cudaError_t err = cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_bytes);
        TORCH_CHECK(err == cudaSuccess,
                    "cudaFuncSetAttribute(MaxDynamicSharedMemorySize=", dyn_bytes,
                    ") failed: ", cudaGetErrorString(err));
    }
}

// ============================================================================
// Arity 1, L=14: R=3 (LOW=2048, FAN=8), R=4 (LOW=1024, FAN=16), R=5 (LOW=512, FAN=32)
// ============================================================================
// One launch shape per (RATE, BC). The final-step reduction scratch overlays the
// class minima, so static shared memory is exactly BUFS * BC * LOW * 4 bytes.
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
    constexpr bool NIBBLE = (FAN <= 16);
    constexpr int BACK_ROW_BYTES = NIBBLE ? (LOW / 2) : LOW;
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
            uint8_t* b0 = back + static_cast<int64_t>(loff + cl) * stride_col_back;
            if constexpr (NIBBLE && K == 2) {
                b0[tid] = 0;
            } else if constexpr (NIBBLE) {
                reinterpret_cast<uint16_t*>(b0)[tid] = 0;
            } else {
                #pragma unroll
                for (int k = 0; k < K; ++k) {
                    b0[li0 + k] = 0;
                }
            }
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
                uint8_t* brow = back + static_cast<int64_t>(loff + cl) * stride_col_back + row_off;
                if constexpr (NIBBLE && K == 2) {
                    brow[tid] = static_cast<uint8_t>((p_acc[c][1] << 4) | p_acc[c][0]);
                } else if constexpr (NIBBLE) {
                    reinterpret_cast<uint16_t*>(brow)[tid] = static_cast<uint16_t>(
                        static_cast<uint16_t>(p_acc[c][0])
                        | (static_cast<uint16_t>(p_acc[c][1]) << 4)
                        | (static_cast<uint16_t>(p_acc[c][2]) << 8)
                        | (static_cast<uint16_t>(p_acc[c][3]) << 12));
                } else {
                    #pragma unroll
                    for (int k = 0; k < K; ++k) {
                        brow[li0 + k] = p_acc[c][k];
                    }
                }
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
                int p;
                if constexpr (NIBBLE) {
                    const uint8_t byte = bcol[static_cast<int64_t>(t) * BACK_ROW_BYTES + (lowbits >> 1)];
                    p = (lowbits & 1) ? (byte >> 4) : (byte & 0xF);
                } else {
                    p = static_cast<int>(bcol[static_cast<int64_t>(t) * BACK_ROW_BYTES + lowbits]);
                }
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

template <typename S>
void dispatch_a1_weighted(
    const float* xptr, const float* wptr, const float* tbl, const int32_t* ctl,
    uint8_t* back, int64_t* out, float* fcost,
    int cols, int steps, int nmax, int width, bool has_w, int dev_idx, cudaStream_t stream
) {
    const int blocks = (width + S::BC - 1) / S::BC;
    const int dyn_bytes = S::USE_BF16_SMEM ? kBf16SmemBytes : 0;
    if (has_w) {
        static std::atomic<uint64_t> configured_w{0};
        auto fn = viterbi_a1_kernel<S, true>;
        ensure_dyn_smem(configured_w, fn, dev_idx, dyn_bytes);
        fn<<<blocks, S::THREADS, dyn_bytes, stream>>>(
            xptr, wptr, tbl, ctl, back, out, fcost, cols, steps, nmax, width);
    } else {
        static std::atomic<uint64_t> configured_nw{0};
        auto fn = viterbi_a1_kernel<S, false>;
        ensure_dyn_smem(configured_nw, fn, dev_idx, dyn_bytes);
        fn<<<blocks, S::THREADS, dyn_bytes, stream>>>(
            xptr, nullptr, tbl, ctl, back, out, fcost, cols, steps, nmax, width);
    }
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
    TORCH_CHECK(rate == 3 || rate == 4 || rate == 5,
                "viterbi_a1_fused supports rate in {3, 4, 5}, got ", rate);
    TORCH_CHECK(tuples.is_cuda() && tuples.is_contiguous() && tuples.dtype() == torch::kFloat32
                && !tuples.is_neg() && tuples.dim() == 3 && tuples.size(1) == 1,
                "tuples must be contiguous non-negated CUDA float32[steps, 1, cols]");
    const auto dev = tuples.device();
    c10::cuda::CUDAGuard device_guard(dev);

    TORCH_CHECK(table.device() == dev && table.is_contiguous() && table.dtype() == torch::kFloat32
                && !table.is_neg() && table.numel() == kStates,
                "table must be contiguous non-negated float32[16384] on tuples device");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(table.data_ptr<float>()) % 16 == 0,
                "table data_ptr must be 16-byte aligned");
    TORCH_CHECK(ctl.device() == dev && ctl.is_contiguous() && ctl.dtype() == torch::kInt32
                && !ctl.is_neg() && ctl.numel() >= 3,
                "ctl must be contiguous non-negated int32[3] on tuples device");
    TORCH_CHECK(back.device() == dev && back.is_contiguous() && back.dtype() == torch::kUInt8
                && !back.is_neg() && back.dim() == 3,
                "back must be contiguous non-negated uint8[nmax, steps, row_bytes] on tuples device");
    TORCH_CHECK(states_out.device() == dev && states_out.is_contiguous() && states_out.dtype() == torch::kInt64
                && !states_out.is_neg() && states_out.dim() == 2,
                "states_out must be contiguous non-negated int64[steps, nmax] on tuples device");
    TORCH_CHECK(final_cost.device() == dev && final_cost.is_contiguous() && final_cost.dtype() == torch::kFloat32
                && !final_cost.is_neg() && final_cost.dim() == 1,
                "final_cost must be contiguous non-negated float32[nmax] on tuples device");

    const bool has_w = wrows.has_value();
    const float* wptr = nullptr;
    if (has_w) {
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
    const int steps = static_cast<int>(steps64);
    const int cols = static_cast<int>(cols64);
    const int nmax = static_cast<int>(nmax64);
    const int w = static_cast<int>(width);
    const int low = kStates >> static_cast<int>(rate);
    const bool nibble = (1 << static_cast<int>(rate)) <= 16;
    const int row_bytes = nibble ? (low / 2) : low;
    TORCH_CHECK(back.size(1) == steps && back.size(2) == row_bytes,
                "back shape mismatch for arity-1 rate");
    if (nibble) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(back.data_ptr<uint8_t>()) % 2 == 0,
                    "nibble-packed back buffer must be 2-byte aligned");
    }
    TORCH_CHECK(states_out.size(0) == steps && states_out.size(1) == nmax,
                "states_out shape mismatch");
    TORCH_CHECK(final_cost.size(0) == nmax, "final_cost shape mismatch");
    check_no_output_overlap(back, states_out, final_cost, tuples, wrows, ctl, table, c10::nullopt);
    if (steps <= 0 || w <= 0) {
        return;
    }

    const int dev_idx = dev.index();
    auto stream = at::cuda::getCurrentCUDAStream(dev_idx).stream();
    const float* xptr = tuples.data_ptr<float>();
    const float* tbl = table.data_ptr<float>();
    const int32_t* ctlp = ctl.data_ptr<int32_t>();
    uint8_t* backp = back.data_ptr<uint8_t>();
    int64_t* outp = states_out.data_ptr<int64_t>();
    float* fcostp = final_cost.data_ptr<float>();

    auto run = [&](auto spec) {
        dispatch_a1_weighted<decltype(spec)>(
            xptr, wptr, tbl, ctlp, backp, outp, fcostp, cols, steps, nmax, w, has_w, dev_idx, stream);
    };
    // A1Spec<RATE, BC, THREADS, BF16 smem, double buffer, full fan unroll, min CTAs/SM>.
    // Shared memory per CTA = class minima (BUFS * BC * LOW * 4) + 32 KiB when BF16.
    if (rate == 3 && bc == 2) {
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
    } else {
        TORCH_CHECK(false, "viterbi_a1_fused rate=", rate, " does not support bc=", bc,
                    " (rate 3: bc in {1, 2}; rates 4, 5: bc in {1, 2, 4})");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void viterbi_r7_a2_u8_fused(
    torch::Tensor tuples,
    c10::optional<torch::Tensor> wrows,
    torch::Tensor codes_u8,
    torch::Tensor vec2,
    torch::Tensor ctl,
    torch::Tensor back,
    torch::Tensor states_out,
    torch::Tensor final_cost,
    int64_t width,
    int64_t bc
) {
    TORCH_CHECK(tuples.is_cuda() && tuples.is_contiguous() && tuples.dtype() == torch::kFloat32
                && !tuples.is_neg() && tuples.dim() == 3 && tuples.size(1) == 2,
                "tuples must be contiguous non-negated CUDA float32[steps, 2, cols]");
    const auto dev = tuples.device();
    c10::cuda::CUDAGuard device_guard(dev);

    TORCH_CHECK(codes_u8.device() == dev && codes_u8.is_contiguous() && codes_u8.dtype() == torch::kUInt8
                && !codes_u8.is_neg() && codes_u8.numel() == kStates,
                "codes_u8 must be contiguous non-negated uint8[16384] on tuples device");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(codes_u8.data_ptr<uint8_t>()) % 4 == 0,
                "codes_u8 data_ptr must be 4-byte aligned");
    TORCH_CHECK(vec2.device() == dev && vec2.is_contiguous() && vec2.dtype() == torch::kFloat32
                && !vec2.is_neg() && vec2.dim() == 2 && vec2.size(0) == 256 && vec2.size(1) == 2,
                "vec2 must be contiguous non-negated float32[256, 2] on tuples device");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(vec2.data_ptr<float>()) % 8 == 0,
                "vec2 data_ptr must be 8-byte aligned");
    TORCH_CHECK(ctl.device() == dev && ctl.is_contiguous() && ctl.dtype() == torch::kInt32
                && !ctl.is_neg() && ctl.numel() >= 3,
                "ctl must be contiguous non-negated int32[3] on tuples device");
    TORCH_CHECK(back.device() == dev && back.is_contiguous() && back.dtype() == torch::kUInt8
                && !back.is_neg() && back.dim() == 3,
                "back must be contiguous non-negated uint8[nmax, steps, 128] on tuples device");
    TORCH_CHECK(states_out.device() == dev && states_out.is_contiguous() && states_out.dtype() == torch::kInt64
                && !states_out.is_neg() && states_out.dim() == 2,
                "states_out must be contiguous non-negated int64[steps, nmax] on tuples device");
    TORCH_CHECK(final_cost.device() == dev && final_cost.is_contiguous() && final_cost.dtype() == torch::kFloat32
                && !final_cost.is_neg() && final_cost.dim() == 1,
                "final_cost must be contiguous non-negated float32[nmax] on tuples device");

    const bool has_w = wrows.has_value();
    const float* wptr = nullptr;
    if (has_w) {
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
    const int steps = static_cast<int>(steps64);
    const int cols = static_cast<int>(cols64);
    const int nmax = static_cast<int>(nmax64);
    const int w = static_cast<int>(width);
    TORCH_CHECK(back.size(1) == steps && back.size(2) == 128,
                "back shape mismatch for R=7 arity-2");
    TORCH_CHECK(states_out.size(0) == steps && states_out.size(1) == nmax,
                "states_out shape mismatch");
    TORCH_CHECK(final_cost.size(0) == nmax, "final_cost shape mismatch");
    check_no_output_overlap(back, states_out, final_cost, tuples, wrows, ctl, codes_u8, vec2);
    if (steps <= 0 || w <= 0) {
        return;
    }

    auto stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    const float* xptr = tuples.data_ptr<float>();
    const uint8_t* codesp = codes_u8.data_ptr<uint8_t>();
    const float2* vec2p = reinterpret_cast<const float2*>(vec2.data_ptr<float>());
    const int32_t* ctlp = ctl.data_ptr<int32_t>();
    uint8_t* backp = back.data_ptr<uint8_t>();
    int64_t* outp = states_out.data_ptr<int64_t>();
    float* fcostp = final_cost.data_ptr<float>();

    if (bc == 4) {
        dispatch_r7_weighted<4, 2>(
            xptr, wptr, codesp, vec2p, ctlp, backp, outp, fcostp, cols, steps, nmax, w, has_w, stream);
    } else if (bc == 2) {
        dispatch_r7_weighted<2, 4>(
            xptr, wptr, codesp, vec2p, ctlp, backp, outp, fcostp, cols, steps, nmax, w, has_w, stream);
    } else if (bc == 1) {
        dispatch_r7_weighted<1, 4>(
            xptr, wptr, codesp, vec2p, ctlp, backp, outp, fcostp, cols, steps, nmax, w, has_w, stream);
    } else {
        TORCH_CHECK(false, "viterbi_r7_a2_u8_fused supports bc in {1, 2, 4}, got ", bc);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("viterbi_a1_fused", &viterbi_a1_fused, "Fused L=14 arity-1 window Viterbi");
    m.def("viterbi_r7_a2_u8_fused", &viterbi_r7_a2_u8_fused, "Fused L=14 R=7 arity-2 uint8-code window Viterbi");
}
