/* CUDA C++ coset TCQ Viterbi for producer-side encoding (tessera#2472).
 *
 * Implements ``tessera.encode._TCQPlan.run`` bit for bit, as ``tcq_fused``'s
 * three Triton launches do: per super-step, the best point per subset at each
 * of ``span`` positions, the min-plus fold over Z/4, and the branch onto the
 * ``S``-state front; then the final argmin and the traceback.
 *
 *   - The shipping E2M1x2@896 shape (S = 64, P = 64, J = 1, span 2, arity 2)
 *     takes two launches with no host synchronization between them.
 *     tcq_viterbi_hot_minima_kernel gives one CTA to each (super-step, tile of
 *     32 adjacent columns), one column a lane, so every load of x and w and
 *     every scratch store is coalesced. It writes the four folded super-label
 *     costs and the packed points and fold labels per (super-step, column).
 *     tcq_viterbi_hot_kernel then runs one column a warp (two states a lane,
 *     __syncwarp only), and after one __syncthreads lane c of warp 0 walks
 *     column c back, so the CTA's adjacent columns read and store together.
 *   - tcq_viterbi_general_kernel takes every other shape in one launch of one
 *     256-thread CTA per column: arity {1, 2}, span {1, 2, 3}, power-of-two
 *     S in [4, 256], P in [1, 256], J >= 1. Thread t scans points t & 63,
 *     (t & 63) + 64, ... of subset t >> 6, and a 4-lane warp-shuffle fold into
 *     a 4-float shared buffer keeps all 12 specializations spill-free. The
 *     branch choices (one bit per state), the points and the fold labels live
 *     in dynamic shared memory up to kSmemScratchBytes per column, and in
 *     global scratch above it.
 *
 * Every scratch buffer above shared memory comes from the caching allocator
 * on the launch stream, so both paths are capturable in a CUDA graph.
 *
 * Exactness: -fmad=false and __fsub_rn / __fmul_rn / __fadd_rn on every float
 * operation (zero FFMA), and every minimum that returns an index keeps the
 * lowest index on an exact tie, +inf included, which is what torch.min(dim)
 * and torch.argmin return. The prev and subset tables index shared memory;
 * both tcq_fused._tables and prepare_tcq_tables bound-check them on the host
 * by name before any kernel launch, and the kernels trap on an index outside
 * them.
 */

#include <atomic>
#include <climits>
#include <cstring>
#include <cuda_runtime.h>
#include <math.h>
#include <memory>
#include <stdint.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kSubsetLanes = kThreads / 4;    // two warps per subset
constexpr int kMaxStates = 256;
// The general kernel's static shared memory is under 2.5 KiB, so the total
// stays below the 48 KiB that a launch gets without cudaFuncSetAttribute.
constexpr int64_t kSmemScratchBytes = 40 * 1024;
// The hot path: 32 columns a minima CTA, and the forward kernel's branch
// choices (8 bytes per super-step and column) in this much dynamic shared
// memory: BC = 16 columns a CTA to 256 super-steps, BC = 8 to 512, and global
// scratch above.
constexpr int kHotMinimaCols = 32;
constexpr int64_t kHotChoiceSmemBytes = 32 * 1024;

struct Args {
    const float* x;          // [steps * arity, cols]
    const float* w;          // like x, or nullptr
    const float* dsub;       // [4P, J, arity]
    const int32_t* anchor;   // [4P]
    const int32_t* prev;     // [2S]
    const int32_t* sub;      // [2S]
    int64_t* anchors;        // [steps, cols]
    int64_t* bits;           // [steps, cols]
    float* final_cost;       // [cols]
    uint32_t* g_choice;      // [cols, supers * words], or nullptr for shared memory
    uint8_t* g_bytes;        // [cols, steps * 4 + supers * (span - 1) * 4]
    float4* acc;             // hot: [supers, cols] folded super-label costs
    uint2* pack;             // hot: [supers, cols] points and fold labels
    uint2* choice;           // hot: [supers, cols] branch bits, or nullptr for shared memory
    int cols, steps, S, P, J, shift, memory;
};

// The lexicographic minimum of (cost, index): the lower index wins an exact
// tie, +inf included, so every reduction order returns the first minimal index.
__device__ __forceinline__ void keep_min(float& e, int& p, float oe, int op) {
    const bool take = (oe < e) || (oe == e && op < p);
    e = take ? oe : e;
    p = take ? op : p;
}

__device__ __forceinline__ void warp_min(float& e, int& p) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float oe = __shfl_down_sync(0xffffffffu, e, off);
        const int op = __shfl_down_sync(0xffffffffu, p, off);
        keep_min(e, p, oe, op);
    }
}

// One position's coordinates and weights: rows step * ARITY + k of the column.
template <int ARITY, bool HAS_W>
struct Step {
    float x[ARITY];
    float w[ARITY];

    __device__ __forceinline__ Step(const Args& a, int64_t step, int64_t col) {
#pragma unroll
        for (int k = 0; k < ARITY; ++k) {
            const int64_t off = (step * ARITY + k) * a.cols + col;
            x[k] = __ldg(a.x + off);
            if constexpr (HAS_W) {
                w[k] = __ldg(a.w + off);
            } else {
                w[k] = 0.0f;
            }
        }
    }

    // The reference's ((t - d) ** 2) [* w], summed over the coordinates.
    __device__ __forceinline__ float metric(const float (&d)[ARITY]) const {
        float e = 0.0f;
#pragma unroll
        for (int k = 0; k < ARITY; ++k) {
            const float t = __fsub_rn(x[k], d[k]);
            float g = __fmul_rn(t, t);
            if constexpr (HAS_W) {
                g = __fmul_rn(g, w[k]);
            }
            e = (k == 0) ? g : __fadd_rn(e, g);
        }
        return e;
    }
};

struct Scratch {
    uint32_t* choice;   // [supers * words]: state s's branch at bit s & 31 of word s >> 5
    uint8_t* point;     // [steps * 4]: best point per (step, subset)
    uint8_t* fold;      // [supers * (span - 1) * 4]: fold label per (super-step, offset, label)
};

// The column's scratch: in dynamic shared memory when the host passes no
// global scratch, else this column's rows of it. No pointer into shared memory
// is formed on the global path.
__device__ __forceinline__ Scratch carve(uint32_t* smem, const Args& a, int64_t col, int words,
                                         int span) {
    const int64_t supers = a.steps / span;
    const int64_t nwords = supers * words;
    const int64_t nbytes = int64_t(a.steps) * 4 + supers * (span - 1) * 4;
    if (a.g_choice == nullptr) {
        uint8_t* point = reinterpret_cast<uint8_t*>(smem + nwords);
        return {smem, point, point + int64_t(a.steps) * 4};
    }
    uint8_t* point = a.g_bytes + col * nbytes;
    return {a.g_choice + col * nwords, point, point + int64_t(a.steps) * 4};
}

// Lanes 0..3 of warp 0 combine the two warps of each subset and fold over Z/4
// into ``acc_s[0..3]`` using warp shuffles (two floats per lane instead of a
// 12-float per-thread fold state).
template <int SPAN>
__device__ __forceinline__ void fold_super_warp4(
    const float (&wb)[SPAN][kWarps], const int (&wp)[SPAN][kWarps],
    const Scratch& sc, int sup, int tid, float (&acc_s)[4]) {
    float acc_t = 0.0f;
#pragma unroll
    for (int oo = 0; oo < SPAN; ++oo) {
        float e = wb[oo][2 * tid];
        int p = wp[oo][2 * tid];
        keep_min(e, p, wb[oo][2 * tid + 1], wp[oo][2 * tid + 1]);
        sc.point[(int64_t(sup) * SPAN + oo) * 4 + tid] = static_cast<uint8_t>(p);
        if constexpr (SPAN == 1) {
            acc_t = e;
        } else if (oo == 0) {
            acc_t = e;
        } else {
            float cl = INFINITY;
            int al = 0;
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const float av = __shfl_sync(0xfu, acc_t, (tid - v) & 3);
                const float bv = __shfl_sync(0xfu, e, v);
                const float t = __fadd_rn(av, bv);
                const bool take = t < cl;
                cl = take ? t : cl;
                al = take ? v : al;
            }
            acc_t = cl;
            sc.fold[(int64_t(sup) * (SPAN - 1) + (oo - 1)) * 4 + tid] =
                static_cast<uint8_t>(al);
        }
    }
    acc_s[tid] = acc_t;
}

// Thread 0, after the last barrier: the first minimal final state, its cost,
// and the reference's traceback down the column.
template <int SPAN>
__device__ __forceinline__ void finish(const Args& a, const float* front, const Scratch& sc, int S,
                                       int P, int shift, int memory, int words, int64_t col) {
    float low = front[0];
    int state = 0;
    for (int s = 1; s < S; ++s) {
        if (front[s] < low) {
            low = front[s];
            state = s;
        }
    }
    a.final_cost[col] = low;
    const int64_t cols = a.cols;
    for (int sup = a.steps / SPAN - 1; sup >= 0; --sup) {
        const int side =
            static_cast<int>((sc.choice[int64_t(sup) * words + (state >> 5)] >> (state & 31)) & 1u);
        int label = __ldg(a.sub + side * S + state);
        // The input bit is read off the state: both predecessors share it.
        const int select = (state >> (memory - 1)) & 1;
#pragma unroll
        for (int oo = SPAN - 1; oo >= 0; --oo) {
            const int v =
                oo ? static_cast<int>(sc.fold[(int64_t(sup) * (SPAN - 1) + (oo - 1)) * 4 + label]) : label;
            const int64_t step = int64_t(sup) * SPAN + oo;
            const int pt = sc.point[step * 4 + v];
            a.anchors[step * cols + col] = __ldg(a.anchor + v * P + pt);
            a.bits[step * cols + col] = static_cast<int64_t>(((oo ? v : select) << shift) | pt);
            label = (label - v) & 3;
        }
        state = __ldg(a.prev + side * S + state);
    }
}

// Component i of c, as selects: a runtime-indexed register array would be
// placed in local memory.
__device__ __forceinline__ float pick(const float4& c, uint32_t i) {
    return i == 0 ? c.x : (i == 1 ? c.y : (i == 2 ? c.z : c.w));
}

// The hot shape's front branch for one state. ``t`` holds the state's two
// (prev | subset << 6) bytes, side 0 in the low byte; side 1 wins only when
// strictly less.
__device__ __forceinline__ float branch(const float* fin, const float4& c, uint32_t t, bool& take) {
    const float c0 = __fadd_rn(fin[t & 63u], pick(c, (t >> 6) & 3u));
    const float c1 = __fadd_rn(fin[(t >> 8) & 63u], pick(c, (t >> 14) & 3u));
    take = c1 < c0;
    return take ? c1 : c0;
}

// Hot launch 1: one CTA per (tile of kHotMinimaCols adjacent columns,
// super-step). Thread (oo, sub, lane) scans the 64 points of subset ``sub`` at
// offset ``oo`` for column ``lane`` in ascending order with a strict <, so it
// keeps the first minimal point with no shuffle. Warp 0 then folds the two
// offsets over Z/4 per column. Every global load and store is one warp-wide
// run of adjacent columns.
template <bool HAS_W>
__global__ void __launch_bounds__(kThreads) tcq_viterbi_hot_minima_kernel(const __grid_constant__ Args a) {
    constexpr int P = 64, ARITY = 2;
    static_assert(2 * 4 * kHotMinimaCols == kThreads, "one thread per (offset, subset, column)");
    __shared__ float dsub_s[4 * P * ARITY];
    __shared__ float best_s[2][4][kHotMinimaCols];
    __shared__ uint8_t pt_s[2][4][kHotMinimaCols];
    const int tid = threadIdx.x;
    const int lane = tid & 31, sub = (tid >> 5) & 3, oo = tid >> 7;
    const int sup = blockIdx.y;
    const int64_t col = int64_t(blockIdx.x) * kHotMinimaCols + lane;
    const bool live = col < a.cols;
    dsub_s[tid] = __ldg(a.dsub + tid);
    dsub_s[tid + kThreads] = __ldg(a.dsub + tid + kThreads);
    __syncthreads();
    float best = INFINITY;
    int arg = 0;
    if (live) {
        const Step<ARITY, HAS_W> st(a, int64_t(sup) * 2 + oo, col);
        const float* ds = dsub_s + sub * P * ARITY;
#pragma unroll 8
        for (int p = 0; p < P; ++p) {
            const float d[ARITY] = {ds[2 * p], ds[2 * p + 1]};
            const float e = st.metric(d);
            // Carry any invalid metric through the minimum to the fold.
            const bool take = e < best;
            best = isfinite(e) ? (take ? e : best) : -INFINITY;
            arg = take ? p : arg;
        }
    }
    best_s[oo][sub][lane] = best;
    pt_s[oo][sub][lane] = static_cast<uint8_t>(arg);
    __syncthreads();
    if (tid >= kHotMinimaCols || !live) {
        return;
    }
    // acc[lab] = min over v of best0[(lab - v) & 3] + best1[v], scanned in v
    // order with a strict <. pack.x byte v is offset 0's point of subset v;
    // pack.y byte v is offset 1's point of subset v, with label v's fold in
    // its top two bits.
    float b0[4], b1[4], acc[4];
    uint32_t lo = 0, hi = 0;
    bool invalid = false;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        b0[v] = best_s[0][v][lane];
        b1[v] = best_s[1][v][lane];
        invalid |= !isfinite(b0[v]) || !isfinite(b1[v]);
        lo |= uint32_t(pt_s[0][v][lane]) << (8 * v);
        hi |= uint32_t(pt_s[1][v][lane]) << (8 * v);
    }
#pragma unroll
    for (int lab = 0; lab < 4; ++lab) {
        float cl = INFINITY;
        uint32_t al = 0;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const float t = __fadd_rn(b0[(lab - v) & 3], b1[v]);
            const bool take = t < cl;
            cl = take ? t : cl;
            al = take ? v : al;
        }
        acc[lab] = invalid ? INFINITY : cl;
        hi |= al << (8 * lab + 6);
    }
    const int64_t at = int64_t(sup) * a.cols + col;
    a.acc[at] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    a.pack[at] = make_uint2(lo, hi);
}

// Hot launch 2: warp w runs the front of column col0 + w, two states a lane,
// with __syncwarp only; the branch choices go to dynamic shared memory
// ([supers][BC]) or, when CHOICE_SMEM is false, to global ([supers, cols]).
// After the one __syncthreads, lane c of warp 0 walks column col0 + c back, so
// the CTA's BC adjacent columns load and store together.
template <int BC, bool CHOICE_SMEM>
__global__ void __launch_bounds__(BC * 32) tcq_viterbi_hot_kernel(const __grid_constant__ Args a) {
    constexpr int S = 64, P = 64;
    extern __shared__ uint2 choice_s[];
    __shared__ float front_s[BC][2][S];
    __shared__ int32_t anchor_s[4 * P];
    __shared__ uint8_t trans_s[2 * S];      // prev | subset << 6, per (side, state)
    __shared__ int end_s[BC];
    static_assert(sizeof(front_s) + sizeof(anchor_s) + sizeof(trans_s) + sizeof(end_s)
                      + kHotChoiceSmemBytes <= 48 * 1024,
                  "the hot kernel must fit the shared memory a launch gets without opt-in");
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const int64_t cols = a.cols;
    const int64_t col0 = int64_t(blockIdx.x) * BC;
    const int supers = a.steps / 2;
    for (int i = tid; i < 4 * P; i += BC * 32) {
        anchor_s[i] = __ldg(a.anchor + i);
    }
    // Byte k: side k & 1 of state lane + 32 * (k >> 1).
    uint32_t tr = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = (k & 1) * S + (k >> 1) * 32 + lane;
        const int pv = __ldg(a.prev + i);
        const int sb = __ldg(a.sub + i);
        if (static_cast<unsigned>(pv) >= static_cast<unsigned>(S) || static_cast<unsigned>(sb) >= 4u) {
            __trap();
        }
        tr |= uint32_t(pv | (sb << 6)) << (8 * k);
    }
    if (wid == 0) {
        trans_s[lane] = static_cast<uint8_t>(tr);
        trans_s[S + lane] = static_cast<uint8_t>(tr >> 8);
        trans_s[lane + 32] = static_cast<uint8_t>(tr >> 16);
        trans_s[S + lane + 32] = static_cast<uint8_t>(tr >> 24);
    }
    const int64_t col = col0 + wid;
    if (col < cols) {   // uniform across the warp
        front_s[wid][0][lane] = lane == 0 ? 0.0f : INFINITY;
        front_s[wid][0][lane + 32] = INFINITY;
        __syncwarp();
        for (int sup = 0; sup < supers; ++sup) {
            const float* fin = front_s[wid][sup & 1];
            float* fout = front_s[wid][(sup & 1) ^ 1];
            const float4 c = __ldg(a.acc + int64_t(sup) * cols + col);
            bool take_a, take_b;
            fout[lane] = branch(fin, c, tr, take_a);
            fout[lane + 32] = branch(fin, c, tr >> 16, take_b);
            const uint32_t b0 = __ballot_sync(0xffffffffu, take_a);
            const uint32_t b1 = __ballot_sync(0xffffffffu, take_b);
            if (lane == 0) {
                if constexpr (CHOICE_SMEM) {
                    choice_s[sup * BC + wid] = make_uint2(b0, b1);
                } else {
                    a.choice[int64_t(sup) * cols + col] = make_uint2(b0, b1);
                }
            }
            __syncwarp();
        }
        const float* fin = front_s[wid][supers & 1];
        float e = fin[lane];
        int state = lane;
        keep_min(e, state, fin[lane + 32], lane + 32);
        warp_min(e, state);
        if (lane == 0) {
            a.final_cost[col] = e;
            end_s[wid] = state;
        }
    }
    __syncthreads();
    if (tid >= BC || col0 + tid >= cols) {
        return;
    }
    const int64_t tcol = col0 + tid;
    int state = end_s[tid];
    for (int sup = supers - 1; sup >= 0; --sup) {
        const int64_t at = int64_t(sup) * cols + tcol;
        uint2 ch;
        if constexpr (CHOICE_SMEM) {
            ch = choice_s[sup * BC + tid];
        } else {
            ch = a.choice[at];   // written by this kernel: no __ldg
        }
        const uint2 pk = __ldg(a.pack + at);
        const uint32_t word = state < 32 ? ch.x : ch.y;
        const int side = static_cast<int>((word >> (state & 31)) & 1u);
        const int t = trans_s[side * S + state];
        const int label = t >> 6;
        const int v1 = static_cast<int>((pk.y >> (8 * label + 6)) & 3u);
        const int pt1 = static_cast<int>((pk.y >> (8 * v1)) & 63u);
        const int v0 = (label - v1) & 3;
        const int pt0 = static_cast<int>((pk.x >> (8 * v0)) & 63u);
        const int64_t row1 = (int64_t(sup) * 2 + 1) * cols + tcol;
        a.anchors[row1] = anchor_s[v1 * P + pt1];
        a.bits[row1] = (v1 << 6) | pt1;
        // The input bit is read off the state: both predecessors share it.
        a.anchors[row1 - cols] = anchor_s[v0 * P + pt0];
        a.bits[row1 - cols] = ((state >> 5) << 6) | pt0;
        state = t & 63;
    }
}

template <int ARITY, int SPAN, bool HAS_W>
__global__ void __launch_bounds__(kThreads) tcq_viterbi_general_kernel(const __grid_constant__ Args a) {
    extern __shared__ uint32_t dyn_smem[];
    __shared__ float warp_best[2][SPAN][kWarps];
    __shared__ int warp_pt[2][SPAN][kWarps];
    __shared__ float front_s[2][kMaxStates];
    __shared__ float acc_s[4];
    const int tid = threadIdx.x;
    const int col = blockIdx.x;
    const int S = a.S;
    if (tid < S) {
        const int p0 = __ldg(a.prev + tid);
        const int p1 = __ldg(a.prev + S + tid);
        const int u0 = __ldg(a.sub + tid);
        const int u1 = __ldg(a.sub + S + tid);
        if (static_cast<unsigned>(p0) >= static_cast<unsigned>(S)
            || static_cast<unsigned>(p1) >= static_cast<unsigned>(S)
            || static_cast<unsigned>(u0) >= 4u || static_cast<unsigned>(u1) >= 4u) {
            __trap();
        }
        front_s[0][tid] = tid == 0 ? 0.0f : INFINITY;
    }
    const int supers = a.steps / SPAN;
    const int words = S < 32 ? 1 : S >> 5;
    bool invalid = false;
    for (int sup = 0; sup < supers; ++sup) {
        const int buf = sup & 1;
#pragma unroll 1
        for (int oo = 0; oo < SPAN; ++oo) {
            const Step<ARITY, HAS_W> st(a, int64_t(sup) * SPAN + oo, col);
            // Point zero is legal even if no metric in the subset is finite.
            float me = INFINITY;
            int mp = 0;
            const int P = a.P;
            const int J = a.J;
            const int sub = tid >> 6;
            for (int p = tid & 63; p < P; p += kSubsetLanes) {
                const float* base = a.dsub + (int64_t(sub * P + p) * J * ARITY);
                float e = INFINITY;
                for (int j = 0; j < J; ++j) {
                    float d[ARITY];
#pragma unroll
                    for (int k = 0; k < ARITY; ++k) {
                        d[k] = __ldg(base + int64_t(j) * ARITY + k);
                    }
                    const float g = st.metric(d);
                    invalid |= !isfinite(g);
                    // The descendant minimum returns a value only.
                    e = (J == 1 || g < e) ? g : e;
                }
                keep_min(me, mp, e, p);
            }
            warp_min(me, mp);
            if ((tid & 31) == 0) {
                warp_best[buf][oo][tid >> 5] = me;
                warp_pt[buf][oo][tid >> 5] = mp;
            }
        }
        __syncthreads();
        if (tid < 4) {
            const Scratch sc = carve(dyn_smem, a, col, words, SPAN);
            fold_super_warp4<SPAN>(warp_best[buf], warp_pt[buf], sc, sup, tid, acc_s);
        }
        __syncthreads();
        // Whole warps branch, so the ballot sees every lane even when S < 32.
        if (tid < (S < 32 ? 32 : S)) {
            const bool active = tid < S;
            const int p0 = active ? __ldg(a.prev + tid) : 0;
            const int p1 = active ? __ldg(a.prev + S + tid) : 0;
            const int u0 = active ? __ldg(a.sub + tid) : 0;
            const int u1 = active ? __ldg(a.sub + S + tid) : 0;
            const float c0 = __fadd_rn(front_s[buf][p0], acc_s[u0]);
            const float c1 = __fadd_rn(front_s[buf][p1], acc_s[u1]);
            const bool take = c1 < c0;
            if (active) {
                front_s[buf ^ 1][tid] = take ? c1 : c0;
            }
            const uint32_t ballot = __ballot_sync(0xffffffffu, active && take);
            if ((tid & 31) == 0) {
                const Scratch sc = carve(dyn_smem, a, col, words, SPAN);
                sc.choice[int64_t(sup) * words + (tid >> 5)] = ballot;
            }
        }
    }
    const bool bad = __syncthreads_or(invalid);
    if (tid == 0) {
        const Scratch sc = carve(dyn_smem, a, col, words, SPAN);
        finish<SPAN>(a, front_s[supers & 1], sc, S, a.P, a.shift, a.memory, words, col);
        if (bad) a.final_cost[col] = INFINITY;
    }
}

template <int ARITY, bool HAS_W>
void launch_general(const Args& a, int span, int dyn, cudaStream_t stream) {
    if (span == 1) {
        tcq_viterbi_general_kernel<ARITY, 1, HAS_W><<<a.cols, kThreads, dyn, stream>>>(a);
    } else if (span == 2) {
        tcq_viterbi_general_kernel<ARITY, 2, HAS_W><<<a.cols, kThreads, dyn, stream>>>(a);
    } else {
        tcq_viterbi_general_kernel<ARITY, 3, HAS_W><<<a.cols, kThreads, dyn, stream>>>(a);
    }
}

template <bool HAS_W>
void launch(const Args& a, int arity, int span, int dyn, cudaStream_t stream) {
    if (arity == 1) {
        launch_general<1, HAS_W>(a, span, dyn, stream);
    } else {
        launch_general<2, HAS_W>(a, span, dyn, stream);
    }
}

// The hot shape's two launches. Launch 2 takes BC = 16 columns a CTA while
// their branch choices fit kHotChoiceSmemBytes, then BC = 8, then BC = 16 with
// the choices in a.choice.
void launch_hot(const Args& a, int64_t supers, cudaStream_t stream) {
    const int64_t cols = a.cols;
    const dim3 grid(static_cast<unsigned>((cols + kHotMinimaCols - 1) / kHotMinimaCols),
                    static_cast<unsigned>(supers));
    if (a.w != nullptr) {
        tcq_viterbi_hot_minima_kernel<true><<<grid, kThreads, 0, stream>>>(a);
    } else {
        tcq_viterbi_hot_minima_kernel<false><<<grid, kThreads, 0, stream>>>(a);
    }
    const unsigned tiles16 = static_cast<unsigned>((cols + 15) / 16);
    if (a.choice != nullptr) {
        tcq_viterbi_hot_kernel<16, false><<<tiles16, 16 * 32, 0, stream>>>(a);
    } else if (supers * 16 * 8 <= kHotChoiceSmemBytes) {
        tcq_viterbi_hot_kernel<16, true><<<tiles16, 16 * 32, static_cast<size_t>(supers * 16 * 8), stream>>>(a);
    } else {
        tcq_viterbi_hot_kernel<8, true><<<static_cast<unsigned>((cols + 7) / 8), 8 * 32,
                                          static_cast<size_t>(supers * 8 * 8), stream>>>(a);
    }
}

void require(const torch::Tensor& t, const c10::Device& dev, at::ScalarType dtype, const char* name,
             const char* type) {
    TORCH_CHECK(t.device() == dev && t.scalar_type() == dtype && t.is_contiguous() && !t.is_neg(),
                name, " must be a contiguous non-negated ", type, " tensor on ", dev);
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

struct TcqTables {
    torch::Tensor dsub;    // private contiguous CUDA float32 [4*P, J, arity]
    torch::Tensor anchor;  // private contiguous CUDA int32 [4*P]
    torch::Tensor prev;    // private contiguous CUDA int32 [2*S], every entry in [0, S)
    torch::Tensor subset;  // private contiguous CUDA int32 [2*S], every entry in [0, 4)
    c10::Device device;
    int64_t S, P, J, arity;

    TcqTables(torch::Tensor d, torch::Tensor a, torch::Tensor p, torch::Tensor s,
              c10::Device dev, int64_t states, int64_t points, int64_t desc, int64_t ar)
        : dsub(std::move(d)), anchor(std::move(a)), prev(std::move(p)), subset(std::move(s)),
          device(dev), S(states), P(points), J(desc), arity(ar) {}
};

struct RetiredNode {
    std::shared_ptr<TcqTables> tables;
    RetiredNode* next = nullptr;
    explicit RetiredNode(std::shared_ptr<TcqTables> t) : tables(std::move(t)) {}
};

// CUDA forbids calling any CUDA API inside a cudaUserObject destroy callback,
// while destroying a cross-stream PyTorch CUDA tensor calls cudaEventRecord via
// CUDACachingAllocator::raw_delete. Deferring teardown onto a lock-free stack
// keeps the callback free of CUDA API calls, locks, and heap allocations;
// normal non-capturing host entry points drain the stack on the caller thread.
std::atomic<RetiredNode*> g_retired_head{nullptr};

void CUDART_CB release_tcq_tables(void* ptr) {
    auto* node = static_cast<RetiredNode*>(ptr);
    RetiredNode* head = g_retired_head.load(std::memory_order_relaxed);
    do {
        node->next = head;
    } while (!g_retired_head.compare_exchange_weak(
        head, node, std::memory_order_release, std::memory_order_relaxed));
}

bool retired_tcq_tables_pending() {
    return g_retired_head.load(std::memory_order_acquire) != nullptr;
}

int64_t drain_retired_tcq_tables() {
    RetiredNode* head = g_retired_head.exchange(nullptr, std::memory_order_acquire);
    int64_t drained = 0;
    while (head != nullptr) {
        RetiredNode* next = head->next;
        delete head;
        head = next;
        ++drained;
    }
    return drained;
}

cudaStreamCaptureStatus stream_capture_info(cudaStream_t stream, cudaGraph_t* cap_graph) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cap_graph != nullptr) {
        *cap_graph = nullptr;
    }
#if CUDART_VERSION >= 13000
    C10_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, cap_graph));
#else
    C10_CUDA_CHECK(cudaStreamGetCaptureInfo_v2(
        stream, &status, nullptr, cap_graph, nullptr, nullptr));
#endif
    return status;
}

}  // namespace

std::shared_ptr<TcqTables> prepare_tcq_tables(torch::Tensor dsub, torch::Tensor anchor_tab,
                                              torch::Tensor prev_tab, torch::Tensor sub_tab) {
    TORCH_CHECK(dsub.is_cuda(), "dsub must be a CUDA tensor");
    const c10::Device dev = dsub.device();
    c10::cuda::CUDAGuard device_guard(dev);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    TORCH_CHECK(stream_capture_info(stream, nullptr) == cudaStreamCaptureStatusNone,
                "prepare_tcq_tables cannot run during CUDA graph capture; warm up before capturing");
    require(dsub, dev, torch::kFloat32, "dsub", "float32");
    require(anchor_tab, dev, torch::kInt32, "anchor_tab", "int32");
    require(prev_tab, dev, torch::kInt32, "prev_tab", "int32");
    require(sub_tab, dev, torch::kInt32, "sub_tab", "int32");

    TORCH_CHECK(anchor_tab.dim() == 1 && anchor_tab.numel() % 4 == 0,
                "anchor_tab must be int32[4 * points]");
    const int64_t P = anchor_tab.numel() / 4;
    TORCH_CHECK(P >= 1 && P <= 256 && (P & (P - 1)) == 0,
                "points must be a power of two in [1, 256], got ", P);
    TORCH_CHECK(dsub.dim() == 3 && dsub.size(0) == 4 * P && dsub.size(1) >= 1
                && dsub.size(1) <= INT_MAX / 2 && (dsub.size(2) == 1 || dsub.size(2) == 2),
                "dsub must be float32[4 * points, descendants, arity] with arity 1 or 2, got ",
                dsub.sizes());
    const int64_t J = dsub.size(1);
    const int64_t arity = dsub.size(2);
    TORCH_CHECK(prev_tab.dim() == 1 && prev_tab.numel() % 2 == 0,
                "prev_tab must be int32[2 * states]");
    const int64_t S = prev_tab.numel() / 2;
    TORCH_CHECK(S >= 4 && S <= kMaxStates && (S & (S - 1)) == 0,
                "states must be a power of two in [4, 256], got ", S);
    TORCH_CHECK(sub_tab.dim() == 1 && sub_tab.numel() == 2 * S,
                "sub_tab must be int32[2 * states]");

    // Clone into private storage outside inference_mode/autograd, then validate
    // every transition index on CPU. The D2H copies of prev_tab and sub_tab
    // also synchronize the current stream so all four private CUDA tensors are
    // ready on any stream before this handle is published.
    c10::InferenceMode infer_guard(false);
    torch::NoGradGuard no_grad;
    torch::Tensor dsub_c = dsub.clone();
    torch::Tensor anchor_c = anchor_tab.clone();
    torch::Tensor prev_c = prev_tab.clone();
    torch::Tensor sub_c = sub_tab.clone();
    torch::Tensor prev_cpu = prev_c.cpu();
    torch::Tensor sub_cpu = sub_c.cpu();
    const int32_t* p_ptr = prev_cpu.data_ptr<int32_t>();
    const int32_t* s_ptr = sub_cpu.data_ptr<int32_t>();
    for (int64_t i = 0; i < 2 * S; ++i) {
        TORCH_CHECK(p_ptr[i] >= 0 && p_ptr[i] < S,
                    "prev_tab[", i, "]=", p_ptr[i], " is outside [0, ", S, ")");
        TORCH_CHECK(s_ptr[i] >= 0 && s_ptr[i] < 4,
                    "sub_tab[", i, "]=", s_ptr[i], " is outside [0, 4)");
    }
    return std::make_shared<TcqTables>(
        std::move(dsub_c), std::move(anchor_c), std::move(prev_c), std::move(sub_c),
        dev, S, P, J, arity);
}

void tcq_viterbi_fused(torch::Tensor x, c10::optional<torch::Tensor> w,
                       std::shared_ptr<TcqTables> tables,
                       torch::Tensor anchors, torch::Tensor bits, torch::Tensor final_cost,
                       int64_t span) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(tables != nullptr, "tables must not be null");
    const c10::Device dev = x.device();
    TORCH_CHECK(tables->device == dev, "tables are on ", tables->device, ", expected ", dev);
    c10::cuda::CUDAGuard device_guard(dev);
    require(x, dev, torch::kFloat32, "x", "float32");
    if (w.has_value()) {
        require(*w, dev, torch::kFloat32, "w", "float32");
    }
    require(anchors, dev, torch::kInt64, "anchors", "int64");
    require(bits, dev, torch::kInt64, "bits", "int64");
    require(final_cost, dev, torch::kFloat32, "final_cost", "float32");

    TORCH_CHECK(span >= 1 && span <= 3, "span must be 1, 2 or 3, got ", span);
    const int64_t S = tables->S;
    const int64_t P = tables->P;
    const int64_t J = tables->J;
    const int64_t arity = tables->arity;
    TORCH_CHECK(anchors.dim() == 2 && bits.sizes() == anchors.sizes(),
                "anchors and bits must be int64[steps, cols]");
    const int64_t steps = anchors.size(0);
    const int64_t cols = anchors.size(1);
    TORCH_CHECK(steps > 0 && cols > 0 && steps % span == 0,
                "steps must be a positive multiple of span and cols positive, got steps=", steps,
                " cols=", cols, " span=", span);
    TORCH_CHECK(steps <= INT_MAX / 8 && cols <= INT_MAX, "steps or cols exceed int32 kernel bounds");
    TORCH_CHECK(x.dim() == 2 && x.size(0) == steps * arity && x.size(1) == cols,
                "x must be float32[steps * arity, cols] = [", steps * arity, ", ", cols, "], got ",
                x.sizes());
    TORCH_CHECK(!w.has_value() || w->sizes() == x.sizes(), "w must match the shape of x");
    TORCH_CHECK(final_cost.dim() == 1 && final_cost.size(0) == cols, "final_cost must be float32[cols]");

    const torch::Tensor* outs[] = {&anchors, &bits, &final_cost};
    const torch::Tensor* ins[] = {&x, &tables->dsub, &tables->anchor, &tables->prev, &tables->subset};
    TORCH_CHECK(!ranges_overlap(anchors, bits) && !ranges_overlap(anchors, final_cost)
                && !ranges_overlap(bits, final_cost),
                "output buffers (anchors, bits, final_cost) must not overlap");
    for (const torch::Tensor* out : outs) {
        for (const torch::Tensor* in : ins) {
            TORCH_CHECK(!ranges_overlap(*out, *in), "output buffer must not overlap an input tensor");
        }
        TORCH_CHECK(!w.has_value() || !ranges_overlap(*out, *w), "output buffer must not overlap w");
    }

    const int64_t supers = steps / span;
    Args a{};
    a.x = x.data_ptr<float>();
    a.w = w.has_value() ? w->data_ptr<float>() : nullptr;
    a.dsub = tables->dsub.data_ptr<float>();
    a.anchor = tables->anchor.data_ptr<int32_t>();
    a.prev = tables->prev.data_ptr<int32_t>();
    a.sub = tables->subset.data_ptr<int32_t>();
    a.anchors = anchors.data_ptr<int64_t>();
    a.bits = bits.data_ptr<int64_t>();
    a.final_cost = final_cost.data_ptr<float>();
    a.cols = static_cast<int>(cols);
    a.steps = static_cast<int>(steps);
    a.S = static_cast<int>(S);
    a.P = static_cast<int>(P);
    a.J = static_cast<int>(J);
    a.shift = 31 - __builtin_clz(static_cast<unsigned>(P));    // bit_length(P) - 1
    a.memory = __builtin_ctz(static_cast<unsigned>(S));         // S = 1 << memory
    const at::cuda::CUDAStream cur_stream = at::cuda::getCurrentCUDAStream(dev.index());
    const cudaStream_t stream = cur_stream.stream();

    // Keep table storage alive for the exact lifetime of a captured CUDA graph
    // (surviving cache eviction) and for cross-stream eager launches.
    cudaGraph_t cap_graph = nullptr;
    const cudaStreamCaptureStatus cap_status = stream_capture_info(stream, &cap_graph);
    if (cap_status == cudaStreamCaptureStatusActive && cap_graph != nullptr) {
        auto* node = new RetiredNode(tables);
        cudaUserObject_t uobj = nullptr;
        const cudaError_t c_err = cudaUserObjectCreate(
            &uobj, node, &release_tcq_tables, 1, cudaUserObjectNoDestructorSync);
        if (c_err != cudaSuccess) {
            // ``tables`` still holds a reference here, so deleting ``node``
            // drops only the extra count without destroying any CUDA tensor.
            delete node;
            C10_CUDA_CHECK(c_err);
        }
        const cudaError_t r_err = cudaGraphRetainUserObject(
            cap_graph, uobj, 1, cudaGraphUserObjectMove);
        if (r_err != cudaSuccess) {
            cudaUserObjectRelease(uobj, 1);
            C10_CUDA_CHECK(r_err);
        }
    } else if (cap_status == cudaStreamCaptureStatusNone) {
        drain_retired_tcq_tables();
        c10::cuda::CUDACachingAllocator::recordStream(tables->dsub.storage().data_ptr(), cur_stream);
        c10::cuda::CUDACachingAllocator::recordStream(tables->anchor.storage().data_ptr(), cur_stream);
        c10::cuda::CUDACachingAllocator::recordStream(tables->prev.storage().data_ptr(), cur_stream);
        c10::cuda::CUDACachingAllocator::recordStream(tables->subset.storage().data_ptr(), cur_stream);
    }

    // Scratch comes from the caching allocator on this stream, so it is ordered
    // with the launches and capturable in a graph. It lives to the end of this
    // call, after every launch that reads it is queued.
    const auto i32 = x.options().dtype(torch::kInt32);
    torch::Tensor scratch0, scratch1, scratch2;
    // The hot minima grid has one row per super-step, at most 65535.
    if (S == 64 && P == 64 && J == 1 && span == 2 && arity == 2 && supers <= 65535) {
        scratch0 = torch::empty({supers, cols, 4}, x.options());
        scratch1 = torch::empty({supers, cols, 2}, i32);
        a.acc = reinterpret_cast<float4*>(scratch0.data_ptr<float>());
        a.pack = reinterpret_cast<uint2*>(scratch1.data_ptr<int32_t>());
        if (supers * 8 * 8 > kHotChoiceSmemBytes) {
            scratch2 = torch::empty({supers, cols, 2}, i32);
            a.choice = reinterpret_cast<uint2*>(scratch2.data_ptr<int32_t>());
        }
        launch_hot(a, supers, stream);
    } else {
        const int words = S < 32 ? 1 : static_cast<int>(S / 32);
        const int64_t nbytes = steps * 4 + supers * (span - 1) * 4;
        const int64_t per_col = supers * words * 4 + nbytes;
        int dyn = 0;
        if (per_col <= kSmemScratchBytes) {
            dyn = static_cast<int>(per_col);
        } else {
            scratch0 = torch::empty({cols, supers * words}, i32);
            scratch1 = torch::empty({cols, nbytes}, x.options().dtype(torch::kUInt8));
            a.g_choice = reinterpret_cast<uint32_t*>(scratch0.data_ptr<int32_t>());
            a.g_bytes = scratch1.data_ptr<uint8_t>();
        }
        if (w.has_value()) {
            launch<true>(a, static_cast<int>(arity), static_cast<int>(span), dyn, stream);
        } else {
            launch<false>(a, static_cast<int>(arity), static_cast<int>(span), dyn, stream);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<TcqTables, std::shared_ptr<TcqTables>>(m, "TcqTables");
    m.def("prepare_tcq_tables", &prepare_tcq_tables,
          "Validate and clone coset TCQ transition and descendant tables on CUDA");
    m.def("retired_tcq_tables_pending", &retired_tcq_tables_pending,
          "Report whether retired TcqTables handles are pending on the lock-free stack");
    m.def("drain_retired_tcq_tables", &drain_retired_tcq_tables,
          "Destroy any TcqTables handles retired by CUDA graph teardown on the host thread");
    m.def("tcq_viterbi_fused", &tcq_viterbi_fused,
          "Coset TCQ Viterbi: anchors, body field and final cost per column");
}
