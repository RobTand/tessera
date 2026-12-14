// Ampere register-direct T-8. Compile without CUDA to test the same widening function on CPU.
#include <stdint.h>

#ifdef __CUDACC__
#include <c10/util/Exception.h>
#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <type_traits>
#include <cuda_bf16.h>
#define DEVICE __device__ __forceinline__
#else
#define DEVICE inline
#endif

// With the FP8 exponent in the low four FP16 exponent bits, the bias differs by eight.
// Multiplying by 256 also normalizes the FP8 subnormals. Restore signed NaNs and signed zero.
DEVICE uint32_t pair16(uint8_t lo, uint8_t hi) {
    uint32_t bytes = lo | (uint32_t(hi) << 16);
    uint32_t mag = bytes & 0x007f007f, bits = mag << 7;
#ifdef __CUDACC__
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bits) : "r"(bits), "r"(0x5c005c00u));
#else
    _Float16 lanes[2];
    __builtin_memcpy(lanes, &bits, sizeof(bits));
    for (auto& h : lanes) h *= 256;
    __builtin_memcpy(&bits, lanes, sizeof(bits));
#endif
    // 0x7f widens to 480 (0x5f80). Convert it to the canonical quiet NaN (0x7e00).
    uint32_t nan = ((mag + 0x00010001) & 0x00800080) >> 7;
    return (bits ^ (nan * 0x2180)) | ((bytes & 0x00800080) << 8);
}

#ifndef __CUDACC__
extern "C" uint32_t sm86_widen_pair(uint8_t lo, uint8_t hi) { return pair16(lo, hi); }
#else
// External linkage: in an anonymous namespace, Params gave sm86_launch local
// linkage (nm: t) in the NVCC 13 GB10 build.
struct Params {
    const uint32_t* wire;
    const int64_t* word0;
    const uint32_t* hist;
    const int64_t* hist0;
    const int32_t* rate;
    const int16_t* perm;
    const uint8_t* tables;
    const float* scale;
    const void* x;
    const float* a_scale;
    const int32_t* sorted;
    const int3* items;
    const float* rw;
    __nv_bfloat16* out;
    float* partial;
    uint8_t* dump;
    int* arrivals;
    const void* x_lo;
    const float* a_scale_lo;
    // Negative items_count selects a device count at items[-items_count].x.
    // Negative splits selects occupancy-based planning from that count.
    int ks, rows, experts, routes, top_k, items_count, splits, input_order, workers;
    float limit;
};

namespace {
constexpr int tile = 128, threads = 2 * tile, wire_threads = 256, tab = 16384;
__host__ __device__ constexpr int row_tiles(int rows) { return (rows + (tile - 1)) / tile; }
static_assert(row_tiles(INT32_MAX - tile + 1) == INT32_MAX / tile);
constexpr unsigned mask = 0xffffffffu;

struct Item { int expert, first, end; };

constexpr int route_experts = 512, route_warps = route_experts / 32;

struct RouteSum {
    DEVICE int3 operator()(int3 a, int3 b) const {
        return make_int3(a.x + b.x, a.y + b.y, a.z + b.z);
    }
};

DEVICE void write_route_items(int3* items, int index, int expert, int first, int count, int width) {
    for (int i = 0; i < count;) {
        int length = min(width, count - i);
        items[index++] = make_int3(expert, first + i, first + i + length);
        i += length;
    }
}

template<class Id>
__global__ void build_routes(const Id* ids, int n, int experts, int* sorted,
                             int3* items, int capacity, int width,
                             int3* paired, int paired_capacity, int paired_width) {
    using Scan = cub::BlockScan<int3, route_experts, cub::BLOCK_SCAN_WARP_SCANS>;
    __shared__ typename Scan::TempStorage scratch;
    // Each warp owns one contiguous segment of whole 32-ID chunks, so a decode batch uses one warp.
    // A segment row first counts each expert and then holds the next position.
    __shared__ int counts[route_warps][route_experts];
    int expert = threadIdx.x, warp = expert / 32, lane = expert % 32;
    int64_t chunk = (int64_t(n) + route_experts - 1) / route_experts * 32;
    int segments = int((n + chunk - 1) / chunk);
    for (int w = 0; w < segments; ++w) counts[w][expert] = 0;
    __syncthreads();
    int64_t begin = warp * chunk, end = begin + chunk < n ? begin + chunk : n;
    for (int64_t i = begin + lane; i < end; i += 32) {
        Id id = ids[i];
        if (id < 0 || id >= experts) asm volatile("trap;");
        atomicAdd(&counts[warp][id], 1);
    }
    __syncthreads();
    int count = 0;
    for (int w = 0; w < segments; ++w) count += counts[w][expert];
    int3 first, total;
    Scan(scratch).ExclusiveScan(make_int3(count, count ? (count - 1) / width + 1 : 0,
                                         count ? (count - 1) / paired_width + 1 : 0),
                                first, make_int3(0, 0, 0), RouteSum{}, total);
    if (!expert) {
        items[capacity].x = total.y;
        paired[paired_capacity].x = total.z;
    }
    write_route_items(items, first.y, expert, first.x, count, width);
    if (items != paired)
        write_route_items(paired, first.z, expert, first.x, count, paired_width);
    for (int w = 0, pos = first.x; w < segments; ++w) {
        int segment = counts[w][expert];
        counts[w][expert] = pos;
        pos += segment;
    }
    __syncthreads();
    // Lanes rank equal IDs in index order, so each segment keeps route order.
    for (int64_t i = begin + lane; i - lane < end; i += 32) {
        int id = i < end ? int(ids[i]) : -1;
        unsigned peers = __match_any_sync(mask, id);
        if (id >= 0) sorted[counts[warp][id] + __popc(peers & ((1u << lane) - 1))] = int(i);
        __syncwarp();
        if (id >= 0 && !(peers >> lane >> 1)) counts[warp][id] += __popc(peers);
        __syncwarp();
    }
}

template<int RT, bool DevicePlan = false>
__device__ Item item_at(const Params& p, int i, int columns) {
    if (!DevicePlan && !p.items) {
        int width = columns * RT;
        int first = i * width;
        return {0, first, first + min(width, p.routes - first)};
    }
    auto v = p.items[i];
    return {v.x, v.y, v.z};
}

__device__ int input_row(const Params& p, int pos, int flat) {
    return p.input_order == 1 ? pos : (p.input_order == 0 ? flat / p.top_k : flat);
}

template<int R>
__device__ __forceinline__ unsigned field(const uint32_t (&words)[R], int q) {
    int bit = q * 2 * R, i = bit / 32, shift = (bit % 32) + 2 * R;
    unsigned val = shift <= 32 ? words[i] >> (32 - shift)
                               : __funnelshift_r(words[i + 1], words[i], 64 - shift);
    return val & ((1 << (2 * R)) - 1);
}

__host__ __device__ constexpr int history_lanes(int rate) { return rate == 2 ? 12 : 8; }

DEVICE int prefix(int step, int ksa, int a, int b) {
    return min(step, ksa) * a + max(0, step - ksa) * b;
}

__device__ uint32_t zeros[5 * 32];

DEVICE uint32_t stream_word(const uint32_t* ptr, uint64_t policy) {
    uint32_t word;
    asm("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(word) : "l"(ptr), "l"(policy));
    return word;
}

template<int R>
struct History {
    uint32_t own[R], prev[R], prev2[R], prev3[R];

    DEVICE void shuffle(const uint32_t (&boundary)[R], int g) {
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            unsigned b = boundary[i];
            unsigned b1 = __shfl_down_sync(mask, b, 4);
            unsigned p1 = __shfl_up_sync(mask, own[i], 4);
            unsigned p2 = __shfl_up_sync(mask, own[i], 8);
            if constexpr (R == 2) {
                unsigned b2 = __shfl_down_sync(mask, b, 8);
                unsigned p3 = __shfl_up_sync(mask, own[i], 12);
                prev[i] = g ? p1 : b2;
                prev2[i] = g < 2 ? b1 : p2;
                prev3[i] = g < 3 ? b : p3;
            } else {
                prev[i] = g ? p1 : b1;
                if constexpr (R != 5) prev2[i] = g < 2 ? b : p2;
            }
        }
    }

    template<class L>
    DEVICE void decode(int pg, const L* lut, L (&bytes)[2][8]) const {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = pg * 8 + j;
            unsigned c;
            if constexpr (R == 4) {
                int w = q / 4, b = 3 - q % 4;
                auto v = __byte_perm(own[w], prev[w], b | ((4 + b) << 4));
                c = __byte_perm(v, prev2[w], 0x10 | ((4 + b) << 8));
            } else if constexpr (R == 5) {
                c = (field(prev, q) << (2 * R)) | field(own, q);
            } else {
                c = (field(prev2, q) << (4 * R)) | (field(prev, q) << (2 * R)) | field(own, q);
                if constexpr (R == 2) c |= field(prev3, q) << 12;
            }
            bytes[0][j] = lut[(c >> R) & (tab - 1)];
            bytes[1][j] = lut[c & (tab - 1)];
        }
    }
};

__device__ __forceinline__ void mma(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template<class T>
__device__ __forceinline__ void stage(T* dst, const T* src) {
    unsigned s = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;" :: "r"(s), "l"(src), "n"(8 * sizeof(T)) : "memory");
}

DEVICE uint64_t keep_policy() {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

DEVICE uint4 keep4(const void* src) {
    uint4 v;
    asm("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src), "l"(keep_policy()));
    return v;
}

DEVICE uint4 widen8(const uint8_t* src) {
    uint2 v;
    asm("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y) : "l"(src), "l"(keep_policy()));
    return {pair16(v.x, v.x >> 8), pair16(v.x >> 16, v.x >> 24),
            pair16(v.y, v.y >> 8), pair16(v.y >> 16, v.y >> 24)};
}
template<bool Wide> using Entry = std::conditional_t<Wide, uint16_t, uint8_t>;

template<bool Wide, bool finite>
DEVICE void weight_operand(const Entry<Wide> (&bytes)[2][8], int s, unsigned (&a)[4]) {
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        int j = 4 * s + 2 * u;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if constexpr (Wide) a[2*u+r] = bytes[r][j] | (uint32_t(bytes[r][j+1]) << 16);
            else if constexpr (finite) {
                unsigned v = bytes[r][j] | (unsigned(bytes[r][j+1]) << 16);
                a[2*u+r] = ((v & 0x007f007f) << 7) | ((v & 0x00800080) << 8);
            } else a[2*u+r] = pair16(bytes[r][j], bytes[r][j+1]);
        }
    }
}

template<int RT, bool Half> constexpr bool shared_act = RT > 1 && (!Half || RT == 2);

template<int Proj, int RT, bool Half, bool Dump, int R, bool finite, bool Wide, bool CacheX>
__device__ __forceinline__ void segment(const Params& p, Item item, bool residual, int nt, int step, int stop,
        int step_word, int hist_word, int tile_words, const Entry<Wide>* lut, uint16_t* staging,
        const int (&xrow)[RT], float (&acc)[Proj][RT][4]) {
    constexpr int groups = 3 - Proj;
    using T = typename std::conditional<Half, uint16_t, uint8_t>::type;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, t = lane % 4;
    int n = nt * tile + warp * 16 + 2 * (lane / 4), k = p.ks * groups * 32;
    const auto* perm = p.perm + int64_t(item.expert) * p.ks * groups;
    const void* input = residual && lane / 4 >= 4 ? p.x_lo : p.x;
    auto unit = p.wire + p.word0[item.expert] + int64_t(nt) * tile_words
              + step_word * wire_threads + warp * R * 32 + lane;
    const uint32_t* boundary = zeros + lane;
    int stride = 32, advance = 0;
    constexpr int h = history_lanes(R);
    if (lane < h) {
        advance = R * wire_threads;
        if (warp) boundary = unit - R * 32 + (32 - h);
        else if (nt) boundary = unit - tile_words + 7 * R * 32 + (32 - h);
        else {
            boundary = p.hist + p.hist0[item.expert] + hist_word + lane;
            stride = h;
            advance = R * h;
        }
    }
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    constexpr int depth = RT == 2 && (Half || Proj == 1) ? 1 : 2;
    uint32_t wire[depth][R], edge[depth][R];
    auto fetch = [&](int d, int offset) {
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            wire[d][i] = stream_word(unit + offset * R * wire_threads + i * 32, policy);
            edge[d][i] = stream_word(boundary + offset * advance + i * stride, policy);
        }
    };
    #pragma unroll
    for (int d = 0; d < depth; ++d) fetch(d, min(d, stop - step - 1));
    auto prefetch = [&](int slot) {
        int col = perm[slot] * 32 + 8*t;
        #pragma unroll
        for (int m = 0; m < RT; ++m) if (warp == m % (threads / 32)) {
            auto dst = staging + (((slot & 1) * RT + m) * 32 + lane) * 8;
            auto src = static_cast<const T*>(input) + int64_t(xrow[m]) * k + col;
            if constexpr (Half) stage(dst, src);
            else *reinterpret_cast<uint4*>(dst) = widen8(src);
        }
        if constexpr (Half) asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if constexpr (shared_act<RT,Half>) prefetch(step * groups);
    int first = step;
    for (int base = first; base < stop; base += depth) {
      #pragma unroll
      for (int d = 0; d < depth; ++d) {
        step = base + d;
        if (step >= stop) break;
        History<R> history;
        #pragma unroll
        for (int i = 0; i < R; ++i) history.own[i] = wire[d][i];
        history.shuffle(edge[d], lane / 4);
        fetch(d, min(step + depth, stop - 1) - first);
        uint4 activation[RT];
        #pragma unroll
        for (int pg = 0; pg < 2; ++pg) {
            int proj = Proj == 2 ? pg : 0;
            int col = perm[step * groups + (Proj == 2 ? 0 : pg)] * 32 + 8 * t;
            if constexpr (!Dump) if (Proj == 1 || pg == 0) {
                if constexpr (CacheX) {
                    activation[0] = reinterpret_cast<const uint4*>(staging)[step * 4 + t];
                } else if constexpr (shared_act<RT,Half>) {
                    int slot = step * groups + (Proj == 2 ? 0 : pg);
                    if constexpr (Half) asm volatile("cp.async.wait_group 0;" ::: "memory");
                    __syncthreads();
                    if (slot + 1 < stop * groups) prefetch(slot + 1);
                    #pragma unroll
                    for (int m = 0; m < RT; ++m)
                        activation[m] = reinterpret_cast<const uint4*>(staging)[((slot & 1) * RT + m) * 32 + lane];
                } else {
                    #pragma unroll
                    for (int m = 0; m < RT; ++m) {
                        auto src = static_cast<const T*>(input) + int64_t(xrow[m]) * k + col;
                        if constexpr (Half) activation[m] = keep4(src);
                        else activation[m] = widen8(src);
                    }
                }
            }
            Entry<Wide> bytes[2][8];
            history.decode(pg, lut + proj * tab, bytes);
            if constexpr (Dump) {
                #pragma unroll
                for (int r = 0; r < 2; ++r) if (n + r < p.rows) {
                    auto dst = p.dump + ((int64_t(item.expert) * Proj + proj) * p.rows + n + r) * k + col;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) dst[j] = bytes[r][j];
                }
            } else {
                // Physical MMA K = 2t + h + 8u. Both operands read wire K = 8t + 4s + 2u + h.
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    unsigned a[4];
                    weight_operand<Wide,finite>(bytes, s, a);
                    #pragma unroll
                    for (int m = 0; m < RT; ++m)
                        mma(acc[proj][m], a, s ? activation[m].z : activation[m].x,
                            s ? activation[m].w : activation[m].y);
                }

            }
        }
      }
    }
}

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

DEVICE void store_down(const Params& p, int pos, int flat, int n, float y) {
    if (p.rw) y = __fmul_rn(y, p.rw[pos]);
    p.out[int64_t(flat) * p.rows + n] = __float2bfloat16_rn(y);
}

template<int Proj>
__device__ void output(const Params& p, Item item, bool residual, int pos, int n, float gate, float up, float gate_lo, float up_lo) {
    int flat = p.sorted ? p.sorted[pos] : pos;
    float as = p.a_scale ? p.a_scale[input_row(p, pos, flat)] : 1.f;
    const float* ws = p.scale + int64_t(item.expert) * Proj * p.rows + n;
    const float ls = residual ? p.a_scale_lo[input_row(p, pos, flat)] : 0.f;
    const float route = Proj == 1 && p.rw ? p.rw[pos] : 1.f;
    float y = scaled_fp8(gate, as, ws[0], residual ? gate_lo : 0.f, ls, route);
    if constexpr (Proj == 2) {
        float g = __bfloat162float(__float2bfloat16_rn(y));
        float u = __bfloat162float(__float2bfloat16_rn(scaled_fp8(up, as, ws[p.rows], residual ? up_lo : 0.f, ls)));
        g = g > p.limit ? p.limit : g;
        u = u > p.limit ? p.limit : (u < -p.limit ? -p.limit : u);
        p.out[int64_t(pos) * p.rows + n] = swiglu_bf16(g, u);
    } else p.out[int64_t(flat) * p.rows + n] = __float2bfloat16_rn(y);
}

template<int Proj>
__device__ void reduce(const Params& p, Item item, bool residual, int nt) {
    int n = nt * tile + threadIdx.x % tile;
    if (n >= p.rows) return;
    for (int offset = threadIdx.x / tile; offset < item.end - item.first; offset += threads / tile) {
        int pos = item.first + offset;
        const float* base = p.partial + int64_t(pos) * p.rows + n;
        float sum[Proj] = {}, low[Proj] = {};
        int planes = p.x_lo ? 2 * Proj : Proj;
        for (int s = 0; s < p.splits; ++s) {
            #pragma unroll
            for (int a = 0; a < Proj; ++a) {
                auto ptr = base + (int64_t(s) * planes + a) * p.routes * p.rows;
                sum[a] = __fadd_rn(sum[a], *ptr);
                if (residual) low[a] = __fadd_rn(low[a], ptr[int64_t(Proj) * p.routes * p.rows]);
            }
        }
        output<Proj>(p, item, residual, pos, n, sum[0], sum[Proj-1], low[0], low[Proj-1]);
    }
}

template<int Proj, int RT, bool Half, bool Dump, bool Wide, bool Extended, bool CacheX, bool DenseSplit, bool Paired,
         bool DevicePlan = false>
// Give both planners the register budget of one resident block for the scaled epilogue.
__global__ __launch_bounds__(threads, 1) void project(Params p, int per_item, int chunk, int extra) {
    extern __shared__ __align__(16) uint8_t smem[];
    if constexpr (DenseSplit) {
        // Dense input orders share one row index. Each split block owns one output tile.
        p.items = nullptr;
        p.sorted = nullptr;
        p.x_lo = nullptr;
        p.top_k = 1;
        p.input_order = 1;
    }
    int tiles = row_tiles(p.rows);
    using Task = std::conditional_t<CacheX || DenseSplit || DevicePlan, int, int64_t>;
    if constexpr (DevicePlan) p.items_count = p.items[-p.items_count].x;
    int64_t tasks = int64_t(tiles) * p.items_count;
    int last_expert = -1;
    bool finite = false;
    auto lut = reinterpret_cast<Entry<Wide>*>(smem);
    Task first_task, end_task;
    if constexpr (DenseSplit) {
        first_task = blockIdx.x;
        end_task = first_task + 1;
    } else if constexpr (CacheX) {
        int block = int(blockIdx.x), item = block / per_item, within = block % per_item;
        first_task = item * tiles + within * chunk + min(within, extra);
        end_task = first_task + chunk + (within < extra);
    } else if constexpr (DevicePlan) {
        // geometry() in sm86_regdirect.py states this K-split rule for host planning.
        if (p.splits < 0) p.splits = max(1, min(p.ks, p.workers / int(tasks)));
        int grid = p.splits == 1 ? min(p.workers, int(tasks)) : int(tasks);
        if (blockIdx.x >= unsigned(grid) || blockIdx.y >= unsigned(p.splits)) return;
        first_task = tasks * blockIdx.x / grid;
        end_task = tasks * (blockIdx.x + 1) / grid;
    } else {
        first_task = tasks * blockIdx.x / gridDim.x;
        end_task = tasks * (blockIdx.x + 1) / gridDim.x;
    }
    constexpr int columns = Paired ? 4 : 8;
    for (Task task = first_task; task < end_task; ++task) {
        int item_id = task / tiles, nt = task % tiles;
        Item item;
        if constexpr (Dump) item = {item_id, 0, 0};
        else item = item_at<RT,DevicePlan>(p, item_id, columns);
        if (CacheX ? task == first_task : item.expert != last_expert) {
            auto src = p.tables + int64_t(item.expert) * Proj * tab;
            unsigned special = 0;
            for (int i = threadIdx.x; i < Proj * tab / 16; i += threads) {
                if constexpr (Wide) {
                    reinterpret_cast<uint4*>(lut)[2*i] = widen8(src + 16*i);
                    reinterpret_cast<uint4*>(lut)[2*i+1] = widen8(src + 16*i + 8);
                } else {
                    auto v = keep4(src + i * 16);
                    reinterpret_cast<uint4*>(lut)[i] = v;
                    auto nan_bytes = [](unsigned w) { return ((w & 0x7f7f7f7f) + 0x01010101) & 0x80808080; };
                    special |= nan_bytes(v.x) | nan_bytes(v.y) | nan_bytes(v.z) | nan_bytes(v.w);
                }
            }
            if constexpr (CacheX) {
                int row = input_row(p, item.first, p.sorted[item.first]);
                auto x = static_cast<const uint4*>(p.x) + int64_t(row) * p.ks * 4;
                auto perm = p.perm + int64_t(item.expert) * p.ks;
                auto dst = reinterpret_cast<uint4*>(lut + Proj * tab);
                for (int i = threadIdx.x; i < p.ks * 4; i += threads)
                    dst[i] = keep4(x + 4 * perm[i / 4] + i % 4);
            }
            if constexpr (Wide) __syncthreads();
            else finite = !__syncthreads_or(special != 0);
            last_expert = item.expert;
        }
        int lane = threadIdx.x % 32, g = lane / 4;
        int xrow[RT] = {};
        if constexpr (!Dump) {
        #pragma unroll
            for (int m = 0; m < RT; ++m) {
                int off = columns * m + (Paired ? g % 4 : g);
                if (off < item.end - item.first) {
                    int pos = item.first + off;
                    xrow[m] = input_row(p, pos, p.sorted ? p.sorted[pos] : pos);
                } else xrow[m] = p.input_order == 0 ? p.routes / p.top_k : p.routes;
            }
        }
        int packed = p.rate[item.expert], ra = packed & 15, rb = (packed >> 4) & 15, ksa = packed >> 8;
        int first = int(int64_t(p.ks) * blockIdx.y / p.splits);
        int end = int(int64_t(p.ks) * (blockIdx.y + 1) / p.splits);
        int tile_words = (ksa * ra + (p.ks - ksa) * rb) * wire_threads;
        auto staging = reinterpret_cast<uint16_t*>(lut + Proj * tab);
        float acc[Proj][RT][4] = {};
        for (int start = first; start < end;) {
            int rate = start < ksa ? ra : rb, stop = start < ksa ? min(ksa, end) : end;
            int word = prefix(start, ksa, ra, rb);
            int hist = Extended ? prefix(start, ksa, ra * history_lanes(ra), rb * history_lanes(rb)) : word * 8;
        #define SEG(R,F) segment<Proj,RT,Half,Dump,R,F,Wide,CacheX>(p, item, Paired, nt, start, stop, word, hist, tile_words, lut, staging, xrow, acc)
        #define RATE(R) case R: if (finite) { SEG(R,true); } else { SEG(R,false); } break
            switch (rate) { RATE(3); RATE(4); default:
                if constexpr (Extended) { switch (rate) { RATE(2); RATE(5); default: asm volatile("trap;"); } }
                else asm volatile("trap;");
            }
        #undef SEG
        #undef RATE
            if constexpr (shared_act<RT,Half>) if (stop < end) __syncthreads();
            start = stop;
        }
        if constexpr (!Dump) {
        #pragma unroll
            for (int m = 0; m < RT; ++m) {
            #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int col = 2 * (lane % 4) + j % 2;
                    int off = columns * m + col;
                    int n = nt * tile + (threadIdx.x / 32) * 16 + 2*g + j / 2;
                    if (finite) {
                    #pragma unroll
                        for (int a = 0; a < Proj; ++a) acc[a][m][j] *= 256.f;
                    }
                    float low[Proj] = {};
                    if constexpr (Paired) {
                    #pragma unroll
                        for (int a = 0; a < Proj; ++a)
                            low[a] = __shfl_xor_sync(mask, acc[a][m][j], 2);
                        if (col >= 4) continue;
                    }
                    if ((CacheX ? off != 0 : off >= item.end - item.first) || n >= p.rows) continue;
                    int pos = CacheX ? item.first : item.first + off;
                    if (!DenseSplit && p.splits == 1) output<Proj>(p, item, Paired, pos, n, acc[0][m][j], acc[Proj-1][m][j], low[0], low[Proj-1]);
                    else {
                    #pragma unroll
                        for (int a = 0; a < Proj; ++a) {
                            int planes = p.x_lo ? 2 * Proj : Proj;
                            auto dst = p.partial + ((int64_t(blockIdx.y) * planes + a) * p.routes + pos) * p.rows + n;
                            *dst = acc[a][m][j];
                            if constexpr (Paired) dst[int64_t(Proj) * p.routes * p.rows] = low[a];
                        }
                    }
                }
            }
            if (DenseSplit || p.splits > 1) {
                __shared__ int last;
                __syncthreads();
                if (!threadIdx.x) {
                    // atomicInc wraps the last arrival to zero in the same operation.
                    cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_device);
                    last = atomicInc(reinterpret_cast<unsigned*>(p.arrivals + task), p.splits - 1) == p.splits - 1;
                    if (last) cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_device);
                }
                __syncthreads();
                if (last) reduce<Proj>(p, item, Paired, nt);
            }
        }
        if (task + 1 < end_task) __syncthreads();
    }
}

template<int Proj, int RT, bool Half, bool Dump, bool Wide, bool Extended, bool CacheX = false, bool DenseSplit = false, bool Paired = false>
cudaError_t launch(const Params& p, cudaStream_t stream, int* capacity = nullptr) {
    int smem = (CacheX ? p.ks * 32 * sizeof(uint16_t) : 0) + sizeof(Entry<Wide>) * Proj * tab + (shared_act<RT,Half> ? 2 * 32 * RT * 8 * sizeof(uint16_t) : 0);
    if constexpr (!CacheX && !DenseSplit && !Dump) {
        if (p.items_count < 0) {
            if (capacity)
                return cudaOccupancyMaxActiveBlocksPerMultiprocessor(capacity,
                    project<Proj,RT,Half,Dump,Wide,Extended,CacheX,DenseSplit,Paired,true>, threads, smem);
            int64_t blocks = -int64_t(row_tiles(p.rows)) * p.items_count;
            if (!p.items || blocks < 1 || blocks > INT32_MAX || p.workers < 1 ||
                !p.splits || p.splits > p.ks || p.splits < -p.ks) return cudaErrorInvalidValue;
            int grid = p.splits > 1 ? int(blocks) : min(int(blocks), p.workers);
            project<Proj,RT,Half,Dump,Wide,Extended,CacheX,DenseSplit,Paired,true>
                <<<dim3(grid, abs(p.splits)), threads, smem, stream>>>(p, 0, 0, 0);
            return cudaGetLastError();
        }
    }
    if constexpr (CacheX) if (capacity) {
        cudaFuncAttributes attr;
        auto err = cudaFuncGetAttributes(&attr, project<Proj,RT,Half,Dump,Wide,Extended,CacheX,DenseSplit,Paired>);
        if (err != cudaSuccess) return err;
        if (smem > attr.maxDynamicSharedSizeBytes) { *capacity = 0; return cudaSuccess; }
    }
    if (capacity)
        return cudaOccupancyMaxActiveBlocksPerMultiprocessor(capacity, project<Proj,RT,Half,Dump,Wide,Extended,CacheX,DenseSplit,Paired>, threads, smem);
    int64_t blocks = int64_t(row_tiles(p.rows)) * p.items_count;
    if (blocks < 1 || blocks > INT32_MAX || p.splits < 1 || p.splits > p.ks) return cudaErrorInvalidValue;
    int grid = p.splits == 1 && !Dump && blocks > p.workers ? p.workers : int(blocks);
    if (grid < 1) return cudaErrorInvalidValue;
    int per_item = 0, chunk = 0, extra = 0;
    if constexpr (CacheX) {
        per_item = grid > p.items_count ? grid / p.items_count : 1;
        grid = per_item * p.items_count;
        int tiles = row_tiles(p.rows);
        chunk = tiles / per_item;
        extra = tiles % per_item;
    }
    project<Proj,RT,Half,Dump,Wide,Extended,CacheX,DenseSplit,Paired><<<dim3(grid, p.splits), threads, smem, stream>>>(p, per_item, chunk, extra);
    return cudaGetLastError();
}

constexpr int full_down_rt = 8;
constexpr int full_down_smem = tab + threads * full_down_rt * 8 * sizeof(uint16_t);

template<int R>
DEVICE void full_down_segment(const Params& p, int nt, int step, int stop, int word, int hist, int tile_words,
                              const uint8_t* lut, uint16_t* staging, const int (&xrow)[full_down_rt],
                              float (&acc)[full_down_rt][4]) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    constexpr int h = history_lanes(R);
    for (; step < stop; ++step, word += R, hist += R * h) {
        auto unit = p.wire + int64_t(nt) * tile_words + word * wire_threads + warp * R * 32;
        const uint32_t* boundary = nullptr;
        int stride = 32;
        if (lane < h) {
            if (warp) boundary = unit - R * 32 + (32 - h) + lane;
            else if (nt) boundary = unit - tile_words + 7 * R * 32 + (32 - h) + lane;
            else {
                boundary = p.hist + hist + lane;
                stride = h;
            }
        }
        History<R> history;
        uint32_t edge[R];
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            history.own[i] = unit[32 * i + lane];
            edge[i] = boundary ? boundary[i * stride] : 0;
        }
        history.shuffle(edge, lane / 4);
        #pragma unroll
        for (int pg = 0; pg < 2; ++pg) {
            int col = p.perm[step * 2 + pg] * 32 + 8 * (lane % 4);
            #pragma unroll
            for (int m = 0; m < full_down_rt; ++m) {
                auto src = static_cast<const uint16_t*>(p.x) + int64_t(xrow[m]) * (p.ks * 64) + col;
                stage(staging + (m * threads + threadIdx.x) * 8, src);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            uint8_t bytes[2][8];
            history.decode(pg, lut, bytes);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                unsigned a[4];
                weight_operand<false,false>(bytes, s, a);
                #pragma unroll
                for (int m = 0; m < full_down_rt; ++m) {
                    auto b = reinterpret_cast<const uint32_t*>(staging + (m * threads + threadIdx.x) * 8);
                    mma(acc[m], a, b[2*s], b[2*s+1]);
                }
            }
        }
    }
}

template<bool Extended>
__global__ __launch_bounds__(threads, 2) void full_down(Params p) {
    extern __shared__ __align__(16) uint8_t lut[];
    int tiles = row_tiles(p.rows), nt = blockIdx.x % tiles;
    int first = 8 * full_down_rt * (blockIdx.x / tiles);
    int lane = threadIdx.x % 32, g = lane / 4;
    for (int i = threadIdx.x; i < tab / 16; i += threads)
        reinterpret_cast<uint4*>(lut)[i] = reinterpret_cast<const uint4*>(p.tables)[i];
    __syncthreads();
    int xrow[full_down_rt];
    #pragma unroll
    for (int m = 0; m < full_down_rt; ++m) xrow[m] = first + min(8 * m + g, p.routes - first);
    int packed = p.rate[0], ra = packed & 15, rb = (packed >> 4) & 15, ksa = packed >> 8;
    int tile_words = (ksa * ra + (p.ks - ksa) * rb) * wire_threads;
    auto staging = reinterpret_cast<uint16_t*>(lut + tab);
    float acc[full_down_rt][4] = {};
    for (int start = 0; start < p.ks;) {
        int rate = start < ksa ? ra : rb, stop = start < ksa ? ksa : p.ks;
        int word = prefix(start, ksa, ra, rb);
        int hist = Extended ? prefix(start, ksa, ra * history_lanes(ra), rb * history_lanes(rb)) : word * 8;
        #define RATE(R) case R: full_down_segment<R>(p, nt, start, stop, word, hist, tile_words, lut, staging, xrow, acc); break
        switch (rate) { RATE(3); RATE(4); default:
                if constexpr (Extended) { switch (rate) { RATE(2); RATE(5); default: asm volatile("trap;"); } }
                else asm volatile("trap;");
            }
        #undef RATE
        start = stop;
    }
    #pragma unroll
    for (int m = 0; m < full_down_rt; ++m) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int off = 8 * m + 2 * (lane % 4) + j % 2;
            int n = nt * tile + (threadIdx.x / 32) * 16 + 2 * g + j / 2;
            if (off < p.routes - first && n < p.rows)
                store_down(p, first + off, first + off, n, __fmul_rn(acc[m][j], p.scale[n]));
        }
    }
}

template<int Proj, int RT, bool Wide, bool Extended>
cudaError_t launch_rt(const Params& p, bool half, bool paired, cudaStream_t stream, int* capacity) {
    constexpr bool wide = Wide || (RT == 4 && Extended && Proj == 1);
    if (half) return launch<Proj,RT,true,false,wide,Extended>(p, stream, capacity);
    if (paired) return launch<Proj,RT,false,false,wide,Extended,false,false,true>(p, stream, capacity);
    return launch<Proj,RT,false,false,Wide,Extended>(p, stream, capacity);
}

template<int Proj, bool Wide, bool Extended>
cudaError_t dispatch(const Params& p, int rt, bool half, bool paired, cudaStream_t stream, int* capacity) {
    if (p.dump) return launch<Proj,1,false,true,false,Extended>(p, stream);
    if constexpr (Proj == 1 && !Wide) if (rt == full_down_rt && half) {
        if (capacity)
            return cudaOccupancyMaxActiveBlocksPerMultiprocessor(capacity, full_down<Extended>, threads, full_down_smem);
        int64_t blocks = int64_t(row_tiles(p.rows)) * p.items_count;
        if (p.items || p.splits != 1 || p.a_scale || blocks < 1 || blocks > INT32_MAX) return cudaErrorInvalidValue;
        full_down<Extended><<<blocks, threads, full_down_smem, stream>>>(p);
        return cudaGetLastError();
    }
    if (rt == 1) return launch_rt<Proj,1,Wide,Extended>(p, half, paired, stream, capacity);
    if (rt == 2) return launch_rt<Proj,2,Wide,Extended>(p, half, paired, stream, capacity);
    if (rt == 4) return launch_rt<Proj,4,Wide,Extended>(p, half, paired, stream, capacity);
    return cudaErrorInvalidValue;
}
template<bool Extended>
cudaError_t launch_tile(const Params& p, int mode, int rt, bool half, bool routed, int single_ks, bool scaled, bool paired,
                        cudaStream_t stream, int* capacity) try {
    TORCH_CHECK(!single_ks || half, "single_ks requires fp16");
    TORCH_CHECK(!(half && paired), "x_lo requires e4m3");
    if (single_ks) return launch<2,1,true,false,false,Extended,true>(p, stream, capacity);
    if (mode == 0 && half && !routed && p.splits > 1) {
        if (rt == 1) return launch<2,1,true,false,false,Extended,false,true>(p, stream, capacity);
        if (rt == 2) return launch<2,2,true,false,false,Extended,false,true>(p, stream, capacity);
        if (rt == 4 && (!Extended || scaled)) return launch<2,4,true,false,false,Extended,false,true>(p, stream, capacity);
    }
    if (mode == 0) return dispatch<2,false,Extended>(p, rt, half, paired, stream, capacity);
    if (mode == 2 && routed) return dispatch<1,true,Extended>(p, rt, half, paired, stream, capacity);
    if (mode == 2) return dispatch<1,false,Extended>(p, rt, half, paired, stream, capacity);
    return cudaErrorInvalidValue;
} catch (const c10::Error&) {
    return cudaErrorInvalidValue;
}

__global__ void widen_rows(const uint8_t* input, uint4* output, int64_t vectors, int* arrivals, int64_t count) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < vectors) output[i] = widen8(input + i * 8);
    if (i < count) arrivals[i] = 0;
}

__global__ void widen_table(uint32_t* out) {
    int i = threadIdx.x;
    out[i] = pair16(i, 255-i);
}
}  // namespace

extern "C" int sm86_routes(const void* ids, int wide, int n, int experts, int* sorted,
                           int3* items, int capacity, int width,
                           int3* paired, int paired_capacity, int paired_width, cudaStream_t stream) {
    if (n < 1 || experts < 1 || experts > route_experts || !ids || !sorted || !items || !paired ||
        uintptr_t(ids) % (wide ? alignof(int64_t) : alignof(int)) || uintptr_t(sorted) % alignof(int) ||
        uintptr_t(items) % alignof(int3) || uintptr_t(paired) % alignof(int3) ||
        width < 1 || paired_width < 1 || capacity != min(n, experts + max(0, n - experts) / width) ||
        paired_capacity != min(n, experts + max(0, n - experts) / paired_width))
        return cudaErrorInvalidValue;
    if (wide)
        build_routes<<<1, route_experts, 0, stream>>>(static_cast<const int64_t*>(ids), n, experts, sorted,
                                                       items, capacity, width, paired, paired_capacity, paired_width);
    else
        build_routes<<<1, route_experts, 0, stream>>>(static_cast<const int*>(ids), n, experts, sorted,
                                                       items, capacity, width, paired, paired_capacity, paired_width);
    return cudaGetLastError();
}

extern "C" int sm86_widen_rows(const uint8_t* input, uint4* output, int64_t vectors, int* arrivals, int64_t count, cudaStream_t stream) {
    int64_t size = vectors > count ? vectors : count;
    if (vectors <= 0 || (size - 1) / threads >= INT32_MAX) return cudaErrorInvalidValue;
    widen_rows<<<1 + (size - 1) / threads, threads, 0, stream>>>(input, output, vectors, arrivals, count);
    return cudaGetLastError();
}

extern "C" int sm86_widen_table(uint32_t* out, cudaStream_t stream) {
    widen_table<<<1, 256, 0, stream>>>(out);
    return cudaGetLastError();
}

extern "C" int sm86_capacity(int mode, int rt, int half, int routed, int extended, int single_ks,
                             int splits, int scaled, int paired, int* blocks) {
    Params p{};
    p.ks = single_ks;
    p.items_count = routed == 2 ? -1 : 0;
    p.splits = splits;
    return (extended ? launch_tile<true> : launch_tile<false>)(p, mode, rt, half, routed, single_ks, scaled, paired, nullptr, blocks);
}

extern "C" int sm86_launch(const Params* p, int mode, int rt, int half, int extended, int single_ks, cudaStream_t stream) {
    return (extended ? launch_tile<true> : launch_tile<false>)(*p, mode, rt, half, p->items, single_ks, p->a_scale, p->x_lo, stream, nullptr);
}
#endif
