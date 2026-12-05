/* Producer-only batched CUDA C++ LUT swap passes for tessera.lut_fused.
 *
 * Every trial cost matches torch's CUDA float32 ``sum`` of ``w * gap * gap``
 * in the exact reduction order ``lut_fused.SumPlan`` names (``Reduce.cuh``'s
 * ``setReduceConfig``):
 *   - thread ``c * LANES + lane`` keeps four accumulators fed its four-element
 *     loads ``t, t + step, ...`` below ``q = n / 4``;
 *   - block 0's first ``n % 4`` lanes add element ``4q + lane`` to accumulator 0;
 *   - the four accumulators combine left to right: ``((a0 + a1) + a2) + a3``;
 *   - lanes reduce as a halving tree ``off = LANES/2 .. 1`` (shared memory down
 *     to 32, then warp-0 ``__shfl_down_sync`` for 16 .. 1 — identical tree);
 *   - when split across ``blocks > 1`` CTAs, ``stage_batched_kernel`` sums
 *     each lane's staged block from zero, then runs the same halving tree.
 *
 * Running all ``B`` active units of a batch in one wave per position saturates
 * the GPU across units and collapses ``O(B * entries)`` launches into
 * ``O(entries)``, while also accelerating ``B = 1`` via vectorized ``float4``
 * loads and C++ launch loops.
 *
 * Compiled with ``-O3 -fmad=false -std=c++20``. Every float operation uses
 * explicit ``__fsub_rn`` / ``__fmul_rn`` / ``__fadd_rn`` and ``__dmul_rn`` so
 * nothing is contracted.
 */

#include <algorithm>
#include <cstring>
#include <cuda_runtime.h>
#include <limits>
#include <math.h>
#include <stdint.h>
#include <tuple>
#include <utility>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace {

constexpr int kTrials = 8;
constexpr int kMaxEntries = 128;
//: ``1 - 2^-23``: the reference's ``cost < base * (1 - eps)``, exact in float64.
constexpr double kAccept = 0.99999988079071044921875;

struct UnitDesc {
    const float* s;
    const float* w;
    float* suf;
    float* pre;
    float* dist;
    float* tab;
    int32_t* cand;
    int8_t* inuse;
    int32_t* unused;
    float* vals;
    const float* grid;
    float* cost;
    float* blk;
    double* base;
    int32_t* flags;
    float* first_cost;
    int64_t n;
    int64_t q;
    int64_t step;
    int64_t vectors;
    int tail;
    int blocks;
    int entries;
    int ntrial;
    int bracket;
    int vec4;
};

struct Named {
    const char* name;
    const torch::Tensor* tensor;
};

void check_tensor(const char* name, const torch::Tensor& x, const c10::Device& dev,
                  c10::ScalarType dtype, int ndim, int64_t numel) {
    TORCH_CHECK(x.device() == dev, name, " must be on ", dev, ", got ", x.device());
    TORCH_CHECK(x.scalar_type() == dtype, name, " must be ", dtype, ", got ", x.scalar_type());
    TORCH_CHECK(x.dim() == ndim, name, " must be ", ndim, "-D, got ", x.dim(), "-D");
    TORCH_CHECK(x.is_contiguous() && !x.is_neg(),
                name, " must be contiguous and not lazily negated");
    TORCH_CHECK(x.numel() == numel, name, " must hold ", numel, " elements, got ", x.numel());
}

// Every output's bytes are disjoint from every other output's and every input's
// (inputs may share).  Sorted by start, a span overlaps an earlier one exactly when
// it starts below the furthest earlier end: an output is held to every earlier
// span, an input to the earlier outputs.  One sort, not a check per pair.
void require_disjoint(const std::vector<Named>& outs, const std::vector<Named>& ins) {
    std::vector<std::tuple<uintptr_t, uintptr_t, bool, const char*>> spans;
    for (const bool is_out : {true, false}) {
        for (const Named& t : is_out ? outs : ins) {
            const auto lo = reinterpret_cast<uintptr_t>(t.tensor->data_ptr());
            const size_t bytes = static_cast<size_t>(t.tensor->numel()) * t.tensor->element_size();
            if (bytes != 0) spans.emplace_back(lo, lo + bytes, is_out, t.name);
        }
    }
    std::sort(spans.begin(), spans.end(),
              [](const auto& a, const auto& b) { return std::get<0>(a) < std::get<0>(b); });
    std::pair<uintptr_t, const char*> any{0, nullptr}, out{0, nullptr};
    for (const auto& [lo, hi, is_out, name] : spans) {
        const auto& hit = is_out ? any : out;
        TORCH_CHECK(lo >= hit.first, hit.second, " overlaps ", name);
        if (hi > any.first) any = {hi, name};
        if (is_out && hi > out.first) out = {hi, name};
    }
}

bool aligned16(const torch::Tensor& t) {
    return (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0u;
}

void check_lanes(int64_t lanes) {
    TORCH_CHECK(lanes == 32 || lanes == 64 || lanes == 128 || lanes == 256 || lanes == 512,
                "lanes must be one of 32, 64, 128, 256, 512, got ", lanes);
}

void check_unit_plan(int64_t n, int64_t lanes, int64_t blocks, int64_t step, int64_t vectors) {
    TORCH_CHECK(n >= 128, "n must be at least 128 (torch vectorises from 128), got ", n);
    TORCH_CHECK(blocks >= 1 && blocks <= lanes,
                "blocks must be in [1, lanes] (a lane sums one staged row at most), got ", blocks);
    TORCH_CHECK(step == lanes * blocks,
                "step must be lanes * blocks = ", lanes * blocks, ", got ", step);
    const int64_t q = n / 4;
    const int64_t expect_vectors = (q + step - 1) / step;
    TORCH_CHECK(vectors == expect_vectors,
                "vectors must be ceil((n / 4) / step) = ", expect_vectors, ", got ", vectors);
}

__device__ __forceinline__ float term(float s, float w, float m, float v) {
    const float d = fabsf(__fsub_rn(s, v));
    const float g = (d < m) ? d : m;
    return __fmul_rn(__fmul_rn(w, g), g);
}

// Single-position distance ``dist[e] = min_{j != pos} |s[e] - tab[j]|`` for ``position_costs``.
__global__ void dist_one_pos_kernel(const float* __restrict__ s, const float* __restrict__ tab,
                                    float* __restrict__ dist, int64_t n, int entries, int pos) {
    const int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= n) {
        return;
    }
    const float sv = __ldg(s + e);
    float m = INFINITY;
    for (int j = 0; j < entries; ++j) {
        if (j == pos) {
            continue;
        }
        const float d = fabsf(__fsub_rn(sv, __ldg(tab + j)));
        m = (d < m) ? d : m;
    }
    dist[e] = m;
}

__global__ void init_unused_batched_kernel(const UnitDesc* __restrict__ meta, int B) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B) {
        return;
    }
    const UnitDesc u = meta[b];
    int k = 0;
    bool bad = false;
    for (int bb = 0; bb < u.bracket; ++bb) {
        const int8_t used = u.inuse[bb];
        if (used == 0) {
            if (k < u.ntrial) {
                u.unused[k] = bb;
                u.vals[k] = u.grid[bb];
            }
            ++k;
        } else if (used != 1) {
            bad = true;
        }
    }
    if (bad || k != u.ntrial) {
        for (int r = (k < u.ntrial ? k : u.ntrial); r < u.ntrial; ++r) {
            u.unused[r] = 0;
            u.vals[r] = 0.0f;
        }
        u.flags[1] = 1;
    }
}

__global__ void validate_pass_batched_kernel(const UnitDesc* __restrict__ meta, int B) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B) {
        return;
    }
    const UnitDesc u = meta[b];
    if (u.flags[1] != 0) {
        return;
    }
    int n_zero = 0;
    int n_one = 0;
    for (int bb = 0; bb < u.bracket; ++bb) {
        const int8_t used = u.inuse[bb];
        if (used == 0) {
            ++n_zero;
        } else if (used == 1) {
            ++n_one;
        } else {
            u.flags[1] = 1;
            return;
        }
    }
    if (n_zero != u.ntrial || n_one != u.entries) {
        u.flags[1] = 1;
        return;
    }
    for (int j = 0; j < u.entries; ++j) {
        const int32_t c = u.cand[j];
        if (static_cast<unsigned>(c) >= static_cast<unsigned>(u.bracket) || u.inuse[c] != 1) {
            u.flags[1] = 1;
            return;
        }
        for (int j2 = 0; j2 < j; ++j2) {
            if (u.cand[j2] == c) {
                u.flags[1] = 1;
                return;
            }
        }
    }
    for (int k = 0; k < u.ntrial; ++k) {
        const int32_t v = u.unused[k];
        if (static_cast<unsigned>(v) >= static_cast<unsigned>(u.bracket) || u.inuse[v] != 0
                || (k > 0 && v <= u.unused[k - 1])) {
            u.flags[1] = 1;
            return;
        }
    }
}

__global__ void suffix_batched_kernel(const UnitDesc* __restrict__ meta, int B) {
    const int b = static_cast<int>(blockIdx.y);
    if (b >= B) {
        return;
    }
    const UnitDesc u = meta[b];
    if (u.flags[1] != 0) {
        return;
    }
    const int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= u.n) {
        return;
    }
    const float sv = __ldg(u.s + e);
    float cur = INFINITY;
    for (int j = u.entries - 1; j >= 0; --j) {
        u.suf[static_cast<int64_t>(j) * u.n + e] = cur;
        const float d = fabsf(__fsub_rn(sv, __ldg(u.tab + j)));
        cur = (d < cur) ? d : cur;
    }
    u.pre[e] = INFINITY;
}

__global__ void prefix_batched_kernel(const UnitDesc* __restrict__ meta, int B, int pos) {
    const int b = static_cast<int>(blockIdx.y);
    if (b >= B) {
        return;
    }
    const UnitDesc u = meta[b];
    if (u.flags[1] != 0 || pos >= u.entries) {
        return;
    }
    const int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= u.n) {
        return;
    }
    const float sv = __ldg(u.s + e);
    float p = (pos == 0) ? INFINITY : __ldg(u.pre + e);
    if (pos > 0) {
        const float d = fabsf(__fsub_rn(sv, __ldg(u.tab + pos - 1)));
        p = (d < p) ? d : p;
        u.pre[e] = p;
    }
    const float r = __ldg(u.suf + static_cast<int64_t>(pos) * u.n + e);
    u.dist[e] = (r < p) ? r : p;
}

template <int LANES, int TRIALS>
__global__ void __launch_bounds__(LANES) blocks_batched_kernel(
    const UnitDesc* __restrict__ meta, int B, int pos
) {
    const int b = static_cast<int>(blockIdx.z);
    if (b >= B) {
        return;
    }
    const UnitDesc& u = meta[b];
    if ((u.flags != nullptr && u.flags[1] != 0) || pos >= u.entries) {
        return;
    }
    const int u0 = static_cast<int>(blockIdx.x) * TRIALS;
    const int c = static_cast<int>(blockIdx.y);
    const int blocks = u.blocks;
    const int ntrial = u.ntrial;
    if (c >= blocks || u0 >= ntrial) {
        return;
    }

    __shared__ float red[TRIALS][LANES];
    const int lane = static_cast<int>(threadIdx.x);

    const float* __restrict__ s_ptr = u.s;
    const float* __restrict__ w_ptr = u.w;
    const float* __restrict__ d_ptr = u.dist;
    const float* __restrict__ vals_ptr = u.vals;
    const int64_t q = u.q;
    const int64_t step = u.step;
    const int64_t vectors = u.vectors;
    const int tail = u.tail;
    const int vec4 = u.vec4;

    float v[TRIALS];
    float a[TRIALS][4];
    #pragma unroll
    for (int t = 0; t < TRIALS; ++t) {
        v[t] = (u0 + t < ntrial) ? __ldg(vals_ptr + u0 + t) : 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            a[t][e] = 0.0f;
        }
    }

    const int64_t t0 = static_cast<int64_t>(c) * LANES + lane;
    if (vec4) {
        const float4* __restrict__ s4p = reinterpret_cast<const float4*>(s_ptr);
        const float4* __restrict__ w4p = reinterpret_cast<const float4*>(w_ptr);
        const float4* __restrict__ m4p = reinterpret_cast<const float4*>(d_ptr);
        for (int64_t k = 0; k < vectors; ++k) {
            const int64_t idx = t0 + k * step;
            if (idx >= q) {
                break;
            }
            const float4 sv = __ldg(s4p + idx);
            const float4 wv = __ldg(w4p + idx);
            const float4 mv = __ldg(m4p + idx);
            #pragma unroll
            for (int t = 0; t < TRIALS; ++t) {
                a[t][0] = __fadd_rn(a[t][0], term(sv.x, wv.x, mv.x, v[t]));
                a[t][1] = __fadd_rn(a[t][1], term(sv.y, wv.y, mv.y, v[t]));
                a[t][2] = __fadd_rn(a[t][2], term(sv.z, wv.z, mv.z, v[t]));
                a[t][3] = __fadd_rn(a[t][3], term(sv.w, wv.w, mv.w, v[t]));
            }
        }
    } else {
        for (int64_t k = 0; k < vectors; ++k) {
            const int64_t idx = t0 + k * step;
            if (idx >= q) {
                break;
            }
            const int64_t base = idx * 4;
            float sv[4], wv[4], mv[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                sv[e] = __ldg(s_ptr + base + e);
                wv[e] = __ldg(w_ptr + base + e);
                mv[e] = __ldg(d_ptr + base + e);
            }
            #pragma unroll
            for (int t = 0; t < TRIALS; ++t) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    a[t][e] = __fadd_rn(a[t][e], term(sv[e], wv[e], mv[e], v[t]));
                }
            }
        }
    }

    if (c == 0 && lane < tail) {
        const int64_t e = 4 * q + lane;
        const float st = __ldg(s_ptr + e);
        const float wt = __ldg(w_ptr + e);
        const float mt = __ldg(d_ptr + e);
        #pragma unroll
        for (int t = 0; t < TRIALS; ++t) {
            a[t][0] = __fadd_rn(a[t][0], term(st, wt, mt, v[t]));
        }
    }

    #pragma unroll
    for (int t = 0; t < TRIALS; ++t) {
        red[t][lane] = __fadd_rn(__fadd_rn(__fadd_rn(a[t][0], a[t][1]), a[t][2]), a[t][3]);
    }
    __syncthreads();
    #pragma unroll
    for (int off = LANES >> 1; off >= 32; off >>= 1) {
        if (lane < off) {
            #pragma unroll
            for (int t = 0; t < TRIALS; ++t) {
                red[t][lane] = __fadd_rn(red[t][lane], red[t][lane + off]);
            }
        }
        __syncthreads();
    }
    if (lane < 32) {
        float* outp = (blocks > 1) ? u.blk : u.cost;
        #pragma unroll
        for (int t = 0; t < TRIALS; ++t) {
            float val = red[t][lane];
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                val = __fadd_rn(val, __shfl_down_sync(0xffffffffu, val, off));
            }
            if (lane == 0 && u0 + t < ntrial) {
                outp[static_cast<int64_t>(u0 + t) * blocks + c] = val;
            }
        }
    }
}

template <int LANES>
__global__ void __launch_bounds__(LANES) stage_batched_kernel(
    const UnitDesc* __restrict__ meta, int B, int pos
) {
    const int b = static_cast<int>(blockIdx.y);
    if (b >= B) {
        return;
    }
    const UnitDesc u = meta[b];
    if ((u.flags != nullptr && u.flags[1] != 0) || pos >= u.entries || u.blocks <= 1) {
        return;
    }
    const int64_t trial = static_cast<int64_t>(blockIdx.x);
    if (trial >= u.ntrial) {
        return;
    }
    __shared__ float red[LANES];
    const int lane = static_cast<int>(threadIdx.x);
    red[lane] = (lane < u.blocks) ? __fadd_rn(0.0f, u.blk[trial * u.blocks + lane]) : 0.0f;
    __syncthreads();
    #pragma unroll
    for (int off = LANES >> 1; off >= 32; off >>= 1) {
        if (lane < off) {
            red[lane] = __fadd_rn(red[lane], red[lane + off]);
        }
        __syncthreads();
    }
    if (lane < 32) {
        float val = red[lane];
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            val = __fadd_rn(val, __shfl_down_sync(0xffffffffu, val, off));
        }
        if (lane == 0) {
            u.cost[trial] = val;
        }
    }
}

__global__ void accept_batched_kernel(const UnitDesc* __restrict__ meta, int B, int pos,
                                      int record_first) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B) {
        return;
    }
    const UnitDesc u = meta[b];
    if (u.flags[1] != 0) {
        if (record_first && pos == 0 && u.first_cost != nullptr) {
            u.first_cost[0] = __int_as_float(0x7fc00000);
        }
        return;
    }
    if (pos >= u.entries) {
        return;
    }
    if (record_first && pos == 0 && u.first_cost != nullptr && u.ntrial > 0) {
        u.first_cost[0] = u.cost[0];
    }
    if (u.ntrial > 0) {
        double bv = *u.base;
        int acc = -1;
        for (int idx = 0; idx < u.ntrial; ++idx) {
            const double cu = static_cast<double>(u.cost[idx]);
            if (cu < __dmul_rn(bv, kAccept)) {
                bv = cu;
                acc = idx;
            }
        }
        *u.base = bv;
        if (acc >= 0) {
            const int32_t fresh = u.unused[acc];
            const int32_t prev_c = u.cand[pos];
            if (static_cast<unsigned>(fresh) >= static_cast<unsigned>(u.bracket)
                    || static_cast<unsigned>(prev_c) >= static_cast<unsigned>(u.bracket)) {
                u.flags[1] = 1;
                return;
            }
            u.inuse[prev_c] = 0;
            u.inuse[fresh] = 1;
            u.cand[pos] = fresh;
            u.tab[pos] = u.grid[fresh];
            u.flags[0] = 1;
        }
    }
    int k = 0;
    for (int bb = 0; bb < u.bracket; ++bb) {
        if (u.inuse[bb] == 0) {
            if (k < u.ntrial) {
                u.unused[k] = bb;
                u.vals[k] = u.grid[bb];
            }
            ++k;
        }
    }
    if (k != u.ntrial) {
        u.flags[1] = 1;
    }
}

template <int LANES>
void launch_blocks_and_stage(const UnitDesc* meta, int B, int pos, int max_blocks,
                             int max_ntrial, cudaStream_t stream) {
    if (max_ntrial <= 0) {
        return;
    }
    // Put trial tiles on blockIdx.x so every trial tile for one block c runs
    // concurrently and keeps that block's slice of (s, w, dist) hot in L2.
    const dim3 bgrid(static_cast<unsigned>((max_ntrial + kTrials - 1) / kTrials),
                     static_cast<unsigned>(max_blocks),
                     static_cast<unsigned>(B));
    blocks_batched_kernel<LANES, kTrials><<<bgrid, LANES, 0, stream>>>(meta, B, pos);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (max_blocks > 1) {
        const dim3 sgrid(static_cast<unsigned>(max_ntrial), static_cast<unsigned>(B));
        stage_batched_kernel<LANES><<<sgrid, LANES, 0, stream>>>(meta, B, pos);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

void dispatch_blocks_and_stage(int64_t lanes, const UnitDesc* meta, int B, int pos,
                               int max_blocks, int max_ntrial, cudaStream_t stream) {
    switch (lanes) {
        case 32: launch_blocks_and_stage<32>(meta, B, pos, max_blocks, max_ntrial, stream); break;
        case 64: launch_blocks_and_stage<64>(meta, B, pos, max_blocks, max_ntrial, stream); break;
        case 128: launch_blocks_and_stage<128>(meta, B, pos, max_blocks, max_ntrial, stream); break;
        case 256: launch_blocks_and_stage<256>(meta, B, pos, max_blocks, max_ntrial, stream); break;
        case 512: launch_blocks_and_stage<512>(meta, B, pos, max_blocks, max_ntrial, stream); break;
        default: TORCH_CHECK(false, "lanes must be one of 32, 64, 128, 256, 512, got ", lanes);
    }
}

void check_not_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
#if CUDART_VERSION >= 13000
    C10_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &cap_status, nullptr, nullptr));
#else
    C10_CUDA_CHECK(cudaStreamGetCaptureInfo_v2(stream, &cap_status, nullptr, nullptr, nullptr, nullptr));
#endif
    TORCH_CHECK(cap_status == cudaStreamCaptureStatusNone,
                "lut_fused CUDA kernels cannot upload descriptors during CUDA stream capture");
}

torch::Tensor upload_descs(const std::vector<UnitDesc>& host, const c10::Device& dev,
                           cudaStream_t stream) {
    check_not_capturing(stream);
    c10::InferenceMode infer_guard(false);
    torch::NoGradGuard no_grad;
    const int64_t bytes = static_cast<int64_t>(host.size() * sizeof(UnitDesc));
    auto pin = torch::empty({bytes}, torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(true));
    std::memcpy(pin.data_ptr(), host.data(), static_cast<size_t>(bytes));
    auto dev_buf = torch::empty({bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    dev_buf.copy_(pin, /*non_blocking=*/true);
    return dev_buf;
}

}  // namespace

void position_costs_cuda(torch::Tensor s, torch::Tensor w, torch::Tensor tab, torch::Tensor vals,
                         torch::Tensor out, torch::Tensor blk, int64_t pos, int64_t lanes,
                         int64_t blocks, int64_t step, int64_t vectors) {
    check_lanes(lanes);
    const int64_t n = s.numel();
    check_unit_plan(n, lanes, blocks, step, vectors);
    const c10::Device dev = s.device();
    TORCH_CHECK(dev.is_cuda(), "s must be on a CUDA device, got ", dev);
    check_tensor("s", s, dev, torch::kFloat32, 1, n);
    check_tensor("w", w, dev, torch::kFloat32, 1, n);
    const int64_t entries = tab.numel();
    TORCH_CHECK(entries >= 1 && entries <= kMaxEntries,
                "tab must hold 1 to ", kMaxEntries, " entries, got ", entries);
    check_tensor("tab", tab, dev, torch::kFloat32, 1, entries);
    TORCH_CHECK(pos >= 0 && pos < entries,
                "pos ", pos, " is not an entry of a ", entries, "-entry table");
    const int64_t ntrial = vals.numel();
    TORCH_CHECK(ntrial <= int64_t{65535} * kTrials, "vals holds ", ntrial, " trials; at most ",
                int64_t{65535} * kTrials, " fit one launch");
    check_tensor("vals", vals, dev, torch::kFloat32, 1, ntrial);
    check_tensor("out", out, dev, torch::kFloat32, 1, ntrial);
    std::vector<Named> outs{{"out", &out}};
    if (blocks > 1) {
        check_tensor("blk", blk, dev, torch::kFloat32, 1, ntrial * blocks);
        outs.push_back({"blk", &blk});
    }
    require_disjoint(outs, {{"s", &s}, {"w", &w}, {"tab", &tab}, {"vals", &vals}});
    c10::cuda::CUDAGuard guard(dev);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    check_not_capturing(stream);
    if (ntrial == 0) {
        return;
    }
    torch::Tensor dist;
    {
        c10::InferenceMode infer_guard(false);
        torch::NoGradGuard no_grad;
        dist = torch::empty({n}, s.options());
    }
    dist_one_pos_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
        s.data_ptr<float>(), tab.data_ptr<float>(), dist.data_ptr<float>(), n,
        static_cast<int>(entries), static_cast<int>(pos));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    UnitDesc d{};
    d.s = s.data_ptr<float>();
    d.w = w.data_ptr<float>();
    d.dist = dist.data_ptr<float>();
    d.vals = vals.data_ptr<float>();
    d.cost = out.data_ptr<float>();
    d.blk = (blocks > 1) ? blk.data_ptr<float>() : nullptr;
    d.n = n;
    d.q = n / 4;
    d.step = step;
    d.vectors = vectors;
    d.tail = static_cast<int>(n % 4);
    d.blocks = static_cast<int>(blocks);
    d.entries = static_cast<int>(entries);
    d.ntrial = static_cast<int>(ntrial);
    d.vec4 = (aligned16(s) && aligned16(w) && aligned16(dist)) ? 1 : 0;
    std::vector<UnitDesc> host{d};
    auto dev_buf = upload_descs(host, dev, stream);
    dispatch_blocks_and_stage(lanes, reinterpret_cast<const UnitDesc*>(dev_buf.data_ptr()),
                              1, static_cast<int>(pos), static_cast<int>(blocks),
                              static_cast<int>(ntrial), stream);
}

void init_unused_batched_cuda(std::vector<torch::Tensor> inuse_l,
                              std::vector<torch::Tensor> unused_l,
                              std::vector<torch::Tensor> vals_l,
                              std::vector<torch::Tensor> grid_l,
                              std::vector<torch::Tensor> flags_l) {
    const size_t B = grid_l.size();
    TORCH_CHECK(B >= 1 && B <= 65535, "batch size must be in [1, 65535], got ", B);
    TORCH_CHECK(inuse_l.size() == B && unused_l.size() == B && vals_l.size() == B
                    && flags_l.size() == B,
                "init_unused_batched_cuda input list lengths must match");
    const c10::Device dev = grid_l[0].device();
    TORCH_CHECK(dev.is_cuda(), "grid must be on a CUDA device, got ", dev);
    std::vector<UnitDesc> host(B);
    std::vector<Named> outs;
    std::vector<Named> ins;
    outs.reserve(B * 3);
    ins.reserve(B * 2);
    for (size_t b = 0; b < B; ++b) {
        const int64_t bracket = grid_l[b].numel();
        const int64_t cap = unused_l[b].numel();
        TORCH_CHECK(bracket <= std::numeric_limits<int>::max(), "bracket too large: ", bracket);
        TORCH_CHECK(cap <= bracket, "unused capacity ", cap, " exceeds bracket ", bracket);
        check_tensor("grid", grid_l[b], dev, torch::kFloat32, 1, bracket);
        check_tensor("inuse", inuse_l[b], dev, torch::kInt8, 1, bracket);
        check_tensor("unused", unused_l[b], dev, torch::kInt32, 1, cap);
        check_tensor("vals", vals_l[b], dev, torch::kFloat32, 1, cap);
        check_tensor("flags", flags_l[b], dev, torch::kInt32, 1, 3);
        outs.push_back({"unused", &unused_l[b]});
        outs.push_back({"vals", &vals_l[b]});
        outs.push_back({"flags", &flags_l[b]});
        ins.push_back({"inuse", &inuse_l[b]});
        ins.push_back({"grid", &grid_l[b]});
        UnitDesc d{};
        d.inuse = inuse_l[b].data_ptr<int8_t>();
        d.unused = unused_l[b].data_ptr<int32_t>();
        d.vals = vals_l[b].data_ptr<float>();
        d.grid = grid_l[b].data_ptr<float>();
        d.flags = flags_l[b].data_ptr<int32_t>();
        d.ntrial = static_cast<int>(cap);
        d.bracket = static_cast<int>(bracket);
        host[b] = d;
    }
    require_disjoint(outs, ins);
    c10::cuda::CUDAGuard guard(dev);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    auto dev_buf = upload_descs(host, dev, stream);
    init_unused_batched_kernel<<<static_cast<unsigned>(B), 1, 0, stream>>>(
        reinterpret_cast<const UnitDesc*>(dev_buf.data_ptr()), static_cast<int>(B));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void swap_pass_batched_cuda(
    std::vector<torch::Tensor> s_l, std::vector<torch::Tensor> w_l,
    std::vector<torch::Tensor> suf_l, std::vector<torch::Tensor> pre_l,
    std::vector<torch::Tensor> dist_l, std::vector<torch::Tensor> tab_l,
    std::vector<torch::Tensor> cand_l, std::vector<torch::Tensor> inuse_l,
    std::vector<torch::Tensor> unused_l, std::vector<torch::Tensor> vals_l,
    std::vector<torch::Tensor> grid_l, std::vector<torch::Tensor> cost_l,
    std::vector<torch::Tensor> blk_l, std::vector<torch::Tensor> base_l,
    std::vector<torch::Tensor> flags_l, std::vector<c10::optional<torch::Tensor>> first_cost_l,
    int64_t lanes, std::vector<int64_t> blocks_l, std::vector<int64_t> step_l,
    std::vector<int64_t> vectors_l
) {
    check_lanes(lanes);
    const size_t B = s_l.size();
    TORCH_CHECK(B >= 1 && B <= 65535, "batch size must be in [1, 65535], got ", B);
    TORCH_CHECK(w_l.size() == B && suf_l.size() == B && pre_l.size() == B && dist_l.size() == B
                    && tab_l.size() == B && cand_l.size() == B && inuse_l.size() == B
                    && unused_l.size() == B && vals_l.size() == B && grid_l.size() == B
                    && cost_l.size() == B && blk_l.size() == B && base_l.size() == B
                    && flags_l.size() == B && first_cost_l.size() == B && blocks_l.size() == B
                    && step_l.size() == B && vectors_l.size() == B,
                "swap_pass_batched_cuda input list lengths must match");
    const c10::Device dev = s_l[0].device();
    TORCH_CHECK(dev.is_cuda(), "s must be on a CUDA device, got ", dev);

    std::vector<UnitDesc> host(B);
    std::vector<Named> outs;
    std::vector<Named> ins;
    outs.reserve(B * 13);
    ins.reserve(B * 3);

    int64_t max_n = 0;
    int max_blocks = 1;
    int max_entries = 0;
    int max_ntrial = 0;
    bool any_first = false;

    for (size_t b = 0; b < B; ++b) {
        const int64_t n = s_l[b].numel();
        check_unit_plan(n, lanes, blocks_l[b], step_l[b], vectors_l[b]);
        check_tensor("s", s_l[b], dev, torch::kFloat32, 1, n);
        check_tensor("w", w_l[b], dev, torch::kFloat32, 1, n);
        const int64_t entries = tab_l[b].numel();
        TORCH_CHECK(entries >= 1 && entries <= kMaxEntries,
                    "tab must hold 1 to ", kMaxEntries, " entries, got ", entries);
        check_tensor("tab", tab_l[b], dev, torch::kFloat32, 1, entries);
        const int64_t ntrial = vals_l[b].numel();
        TORCH_CHECK(ntrial <= int64_t{65535} * kTrials, "vals holds ", ntrial,
                    " trials; at most ", int64_t{65535} * kTrials, " fit one launch");
        const int64_t bracket = grid_l[b].numel();
        TORCH_CHECK(bracket == entries + ntrial,
                    "grid must hold entries + trials = ", entries + ntrial, ", got ", bracket);
        check_tensor("suf", suf_l[b], dev, torch::kFloat32, 1, entries * n);
        check_tensor("pre", pre_l[b], dev, torch::kFloat32, 1, n);
        check_tensor("dist", dist_l[b], dev, torch::kFloat32, 1, n);
        check_tensor("cand", cand_l[b], dev, torch::kInt32, 1, entries);
        check_tensor("inuse", inuse_l[b], dev, torch::kInt8, 1, bracket);
        check_tensor("unused", unused_l[b], dev, torch::kInt32, 1, ntrial);
        check_tensor("vals", vals_l[b], dev, torch::kFloat32, 1, ntrial);
        check_tensor("grid", grid_l[b], dev, torch::kFloat32, 1, bracket);
        check_tensor("cost", cost_l[b], dev, torch::kFloat32, 1, ntrial);
        check_tensor("base", base_l[b], dev, torch::kFloat64, 0, 1);
        check_tensor("flags", flags_l[b], dev, torch::kInt32, 1, 3);

        ins.push_back({"s", &s_l[b]});
        ins.push_back({"w", &w_l[b]});
        ins.push_back({"grid", &grid_l[b]});
        outs.push_back({"suf", &suf_l[b]});
        outs.push_back({"pre", &pre_l[b]});
        outs.push_back({"dist", &dist_l[b]});
        outs.push_back({"tab", &tab_l[b]});
        outs.push_back({"cand", &cand_l[b]});
        outs.push_back({"inuse", &inuse_l[b]});
        outs.push_back({"unused", &unused_l[b]});
        outs.push_back({"vals", &vals_l[b]});
        outs.push_back({"cost", &cost_l[b]});
        outs.push_back({"base", &base_l[b]});
        outs.push_back({"flags", &flags_l[b]});

        float* blkp = nullptr;
        if (blocks_l[b] > 1) {
            check_tensor("blk", blk_l[b], dev, torch::kFloat32, 1, ntrial * blocks_l[b]);
            outs.push_back({"blk", &blk_l[b]});
            blkp = blk_l[b].data_ptr<float>();
        }
        float* fcp = nullptr;
        if (first_cost_l[b].has_value()) {
            check_tensor("first_cost", *first_cost_l[b], dev, torch::kFloat32, 1, 1);
            outs.push_back({"first_cost", &*first_cost_l[b]});
            fcp = first_cost_l[b]->data_ptr<float>();
            any_first = true;
        }

        UnitDesc d{};
        d.s = s_l[b].data_ptr<float>();
        d.w = w_l[b].data_ptr<float>();
        d.suf = suf_l[b].data_ptr<float>();
        d.pre = pre_l[b].data_ptr<float>();
        d.dist = dist_l[b].data_ptr<float>();
        d.tab = tab_l[b].data_ptr<float>();
        d.cand = cand_l[b].data_ptr<int32_t>();
        d.inuse = inuse_l[b].data_ptr<int8_t>();
        d.unused = unused_l[b].data_ptr<int32_t>();
        d.vals = vals_l[b].data_ptr<float>();
        d.grid = grid_l[b].data_ptr<float>();
        d.cost = cost_l[b].data_ptr<float>();
        d.blk = blkp;
        d.base = base_l[b].data_ptr<double>();
        d.flags = flags_l[b].data_ptr<int32_t>();
        d.first_cost = fcp;
        d.n = n;
        d.q = n / 4;
        d.step = step_l[b];
        d.vectors = vectors_l[b];
        d.tail = static_cast<int>(n % 4);
        d.blocks = static_cast<int>(blocks_l[b]);
        d.entries = static_cast<int>(entries);
        d.ntrial = static_cast<int>(ntrial);
        d.bracket = static_cast<int>(bracket);
        d.vec4 = (aligned16(s_l[b]) && aligned16(w_l[b]) && aligned16(dist_l[b])) ? 1 : 0;
        host[b] = d;

        if (n > max_n) max_n = n;
        if (d.blocks > max_blocks) max_blocks = d.blocks;
        if (d.entries > max_entries) max_entries = d.entries;
        if (d.ntrial > max_ntrial) max_ntrial = d.ntrial;
    }

    require_disjoint(outs, ins);
    c10::cuda::CUDAGuard guard(dev);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    auto dev_buf = upload_descs(host, dev, stream);
    const UnitDesc* meta = reinterpret_cast<const UnitDesc*>(dev_buf.data_ptr());
    const dim3 egrid(static_cast<unsigned>((max_n + 255) / 256), static_cast<unsigned>(B));

    validate_pass_batched_kernel<<<static_cast<unsigned>(B), 1, 0, stream>>>(
        meta, static_cast<int>(B));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    suffix_batched_kernel<<<egrid, 256, 0, stream>>>(meta, static_cast<int>(B));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    for (int i = 0; i < max_entries; ++i) {
        prefix_batched_kernel<<<egrid, 256, 0, stream>>>(meta, static_cast<int>(B), i);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        dispatch_blocks_and_stage(lanes, meta, static_cast<int>(B), i, max_blocks, max_ntrial,
                                  stream);
        accept_batched_kernel<<<static_cast<unsigned>(B), 1, 0, stream>>>(
            meta, static_cast<int>(B), i, any_first ? 1 : 0);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("position_costs_cuda", &position_costs_cuda,
          "Every trial's LUT cost at one position");
    m.def("init_unused_batched_cuda", &init_unused_batched_cuda,
          "Build initial unused lists for one or more LUT fits");
    m.def("swap_pass_batched_cuda", &swap_pass_batched_cuda,
          "Run one fused LUT swap pass across one or more units");
}
