// Standalone Wave32 W4A8. Each wave decodes 16 output rows into its WMMA B operand.
#include "rdna_regdirect.cuh"
#include <type_traits>

#if !defined(__HIP_PLATFORM_AMD__) || (defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1201__))
#error "RDNA register-direct needs AMD HIP on gfx1151 or gfx1201"
#endif

namespace tessera::rdna::regdirect {

using tessera::rdna::gather_launch;
using tessera::rdna::gather_rows;

struct Params {
    const int32_t *words, *kperm, *rate_offsets;
    const int64_t* expert_offsets;
    const int16_t* seeds;
    const uint8_t *tables, *x;
    const float *w_scale, *a_scale, *route_weight;
    const int32_t *offsets, *sorted, *prefix;
    uint8_t* dump;
    uint16_t* out;
    int experts, table_experts, rows, groups, window, routes, top_k, a_row_mode;
    float limit;
    int split_capacity, wgps, lds_bytes, parts;
    float* partials;
    float* carry;
    const uint8_t* x_lo;
    const float* a_scale_lo;
};

__device__ __forceinline__ int arow(const Params& p, int pos, int flat) {
    return p.a_row_mode == 1 ? pos : (p.a_row_mode == 0 ? int(unsigned(flat) / unsigned(p.top_k)) : flat);
}

template<int P, bool Paired = false>
__device__ __forceinline__ uint16_t output(const Params& p, const float (&hi)[P],
                                           [[maybe_unused]] const float (&lo)[P],
                                           int e, int pos, int flat, int n) {
    int row = arow(p, pos, flat);
    float as = p.a_scale[row];
    const float* scale = p.w_scale + int64_t(e) * P * p.rows + n;
    float scaled[P];
    if constexpr (Paired) {
        float as_lo = p.a_scale_lo[row];
        #pragma unroll
        for (int proj = 0; proj < P; ++proj) {
            float dot = __fmul_rn(hi[proj], as);
            // Keep the high term's zero sign for a zero pair. A NaN residual still propagates.
            if ((as_lo != 0.f && lo[proj] != 0.f) || !isfinite(as_lo) || !isfinite(lo[proj]))
                dot = __fadd_rn(dot, __fmul_rn(lo[proj], as_lo));
            scaled[proj] = __fmul_rn(dot, scale[int64_t(proj) * p.rows]);
        }
    } else {
        #pragma unroll
        for (int proj = 0; proj < P; ++proj)
            scaled[proj] = __fmul_rn(__fmul_rn(hi[proj], as), scale[int64_t(proj) * p.rows]);
    }
    float y = scaled[0];
    if constexpr (P == 2) {
        y = swiglu_bf16(round_bf16(y), round_bf16(scaled[1]), p.limit);
    } else if (p.route_weight) y = __fmul_rn(y, p.route_weight[pos]);
    return round_bf16(y);
}

#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
using tessera::rdna::fadd_vec;
using tessera::rdna::tree_reduce_slices;

template<int V>
struct PairVec { Vec<float, V> hi, lo; };

template<int V>
__device__ __forceinline__ PairVec<V> load_pair_vec(const float2* src) {
    PairVec<V> out;
    #pragma unroll
    for (int j = 0; j < V; ++j) {
        float2 pair = src[j];
        out.hi[j] = pair.x;
        out.lo[j] = pair.y;
    }
    return out;
}

template<int V>
__device__ __forceinline__ PairVec<V> fadd_pair_vec(PairVec<V> a, PairVec<V> b) {
    return {fadd_vec<V>(a.hi, b.hi), fadd_vec<V>(a.lo, b.lo)};
}

template<int S, int V>
__device__ __forceinline__ PairVec<V> tree_reduce_pair_fixed(const float2* base, int64_t stride) {
    if constexpr (S == 2) {
        auto v0 = load_pair_vec<V>(base);
        auto v1 = load_pair_vec<V>(base + stride);
        return fadd_pair_vec<V>(v0, v1);
    } else {
        static_assert(S == 4);
        auto v0 = load_pair_vec<V>(base);
        auto v1 = load_pair_vec<V>(base + stride);
        auto v2 = load_pair_vec<V>(base + 2 * stride);
        auto v3 = load_pair_vec<V>(base + 3 * stride);
        return fadd_pair_vec<V>(fadd_pair_vec<V>(v0, v1), fadd_pair_vec<V>(v2, v3));
    }
}

template<int V>
__device__ __forceinline__ PairVec<V> tree_reduce_pair_slices(const float2* base, int64_t stride, int splits) {
    if (splits == 2) return tree_reduce_pair_fixed<2, V>(base, stride);
    if (splits == 4) return tree_reduce_pair_fixed<4, V>(base, stride);
    int nchunks = splits >> 2;
    PairVec<V> c0{}, c1{}, c2{}, root{};
    #pragma clang loop unroll(disable)
    for (int ch = 0; ch < nchunks; ++ch) {
        auto v = tree_reduce_pair_fixed<4, V>(base + int64_t(ch * 4) * stride, stride);
        if ((ch & 1) == 0) { c0 = v; continue; }
        v = fadd_pair_vec<V>(c0, v);
        if ((ch & 2) == 0) { c1 = v; continue; }
        v = fadd_pair_vec<V>(c1, v);
        if ((ch & 4) == 0) { c2 = v; continue; }
        root = fadd_pair_vec<V>(c2, v);
    }
    return nchunks == 2 ? c1 : nchunks == 4 ? c2 : root;
}

// Compute four FP16 high bytes together. Only E4M3FN subnormals and NaNs need different exponent bits.
__device__ __forceinline__ uint64_t expand4(uint32_t raw) {
    constexpr uint32_t sign = 0x80808080;
    uint32_t mag = raw & ~sign;
    uint32_t normal = (mag + 0x78787878) & sign, nan = (mag + 0x01010101) & sign;
    uint32_t sub = __builtin_amdgcn_perm(0x23222120, 0x1e1c1800, mag & 0x07070707);
    uint32_t hi = ((mag & 0x7e7e7e7e) >> 1) + 0x20202020;
    hi ^= (nan >> 7) * 0x21;  // Change 0x5f to the quiet NaN high byte.
    uint32_t mask = (normal >> 7) * 255;
    hi = (hi & mask) | (sub & ~mask) | (raw & sign);
    uint32_t lo = (raw << 7) & (normal ^ nan);
    return uint32_t(__builtin_amdgcn_perm(hi, lo, 0x05010400)) |
           (uint64_t(__builtin_amdgcn_perm(hi, lo, 0x07030602)) << 32);
}

__device__ __forceinline__ auto expand16(Vec<uint8_t, 16> bytes) {
    auto raw = __builtin_bit_cast(Vec<uint32_t, 4>, bytes);
    Vec<uint64_t, 4> halves;
    #pragma unroll
    for (int i = 0; i < 4; ++i) halves[i] = expand4(raw[i]);
    return halves;
}

#if defined(TESSERA_RDNA_GFX11)
using TableEntry = uint16_t;
using Activation = Vec<uint8_t, 16>;
using Operand = Fp16Fragment;
__device__ __forceinline__ Operand weight_operand(Vec<uint32_t, 4> local, int lane) {
    Vec<uint32_t, 8> words;
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        uint32_t other = __shfl_xor(local[pair], 16, 32);
        words[pair] = lane < 16 ? local[pair] : other;
        words[pair + 4] = lane < 16 ? other : local[pair];
    }
    return __builtin_bit_cast(Fp16Fragment, words);
}
template<bool UseLut>
__device__ __forceinline__ Operand activation_operand(Activation bytes, const TableEntry* lut) {
    if constexpr (!UseLut) return __builtin_bit_cast(Fp16Fragment, expand16(bytes));
    Vec<uint16_t, 16> halves;
    #pragma unroll
    for (int i = 0; i < 16; ++i) halves[i] = lut[bytes[i]];
    return __builtin_bit_cast(Fp16Fragment, halves);
}
#define RDNA_WMMA wmma_f32_fp16
#else
using TableEntry = uint8_t;
using Activation = uint64_t;
using Operand = uint64_t;
__device__ __forceinline__ Operand weight_operand(uint64_t bytes, int) { return bytes; }
template<bool> __device__ __forceinline__ Operand activation_operand(Activation bytes, const TableEntry*) { return bytes; }
#define RDNA_WMMA wmma_f32_fp8
#endif

template<int R, bool Stream>
__device__ __forceinline__ uint64_t wire_bits(const uint32_t* words, int wave) {
#if defined(TESSERA_RDNA_GFX12)
    if constexpr (R == 4 && Stream) return __builtin_nontemporal_load(words);
#endif
    unsigned offset = (wave * (8 * R)) & 31;
    uint64_t bits = words[0] >> offset;
    if (offset + 8 * R > 32) bits |= uint64_t(words[32]) << (32 - offset);
    if (offset + 8 * R > 64) bits |= uint64_t(words[64]) << (64 - offset);
    return bits;
}

template<int Past>
__device__ __forceinline__ unsigned previous(unsigned x) {
    // DPP row_shr zeroes the first Past lanes of each 16-lane row.
    return __builtin_amdgcn_mov_dpp(x, 0x110 + Past, 15, 15, true);
}

template<int L, int R, int Past = 1>
__device__ __forceinline__ unsigned window(unsigned x) {
    if constexpr (Past * R < L)
        return window<L, R, 2 * Past>(x | (previous<Past>(x) << (Past * R)));
    return x;
}

using History = Vec<uint16_t, 8>;
template<int L, int R, class Entry>
__device__ __forceinline__ auto decode8(uint64_t bits, History history, const Entry* table, int lane) {
    unsigned shift = min((1 + (lane & 15)) * R, 16);
    uint32_t pairs[2], older[2];
    if constexpr (R == 4) {
        // Each byte holds two rows of one column. Three DPPs serve all eight columns.
        uint32_t cur = bits, prev = previous<1>(cur), mask = 0x0f0f0f0f;
        pairs[0] = (cur & mask) | ((prev & mask) << 4);
        pairs[1] = ((cur >> 4) & mask) | (prev & ~mask);
        older[0] = previous<2>(pairs[0]);
        older[1] = previous<2>(pairs[1]);
    }
    uint32_t bytes[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned state;
        if constexpr (R == 4) {
            unsigned byte = j / 2;
            state = __builtin_amdgcn_perm(older[j % 2], pairs[j % 2], 0x0400 + 0x0101 * byte);
        } else {
            state = window<L, R>((bits >> (j * R)) & ((1u << R) - 1));
        }
        state |= unsigned(history[j]) << shift;
        bytes[j] = table[state & ((1u << L) - 1)];
    }
    if constexpr (sizeof(Entry) == 2) {
        Vec<uint32_t, 4> pairs;
        #pragma unroll
        for (int i = 0; i < 4; ++i) pairs[i] = bytes[2 * i] | (bytes[2 * i + 1] << 16);
        return pairs;
    } else {
        auto pack = [&](int i) {
            auto lo = __builtin_amdgcn_perm(bytes[i + 1], bytes[i], 0x0400);
            auto hi = __builtin_amdgcn_perm(bytes[i + 3], bytes[i + 2], 0x0400);
            return unsigned(__builtin_amdgcn_perm(hi, lo, 0x05040100));
        };
        return pack(0) | (uint64_t(pack(4)) << 32);
    }
}

__device__ __forceinline__ int expert_for(const int* prefix, int experts, unsigned item) {
    int lo = 0;
    while (lo + 1 < experts) {
        int mid = lo + (experts - lo) / 2;
        if (prefix[mid] <= item) lo = mid;
        else experts = mid;
    }
    return lo;
}

// Sorted rates make equality with R over a prefix monotonic.
__device__ __forceinline__ int run_end(const int* prefix, int s, int last, int r) {
    if (int64_t(last - s) * r == prefix[last] - prefix[s]) return last;
    int lo = s + 1, hi = last;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (prefix[mid + 1] - prefix[mid] == r) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}
#endif

// ColPerm: kperm names each slot column's original column ([E, 16 * groups]), a fractional rung.
template<int L, int P, int NT, int MT, bool Dump, bool Paired, bool ColPerm>
__device__ __forceinline__ void kernel_impl(Params p, unsigned items) {
#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
    static_assert(!Paired || !Dump);
    constexpr int size = 1 << L, row_tile = Paired ? 8 : 16, bm = row_tile * MT;
    using Entry = std::conditional_t<Dump, uint8_t, TableEntry>;
    constexpr bool act_lut = lds_bytes(L, NT, sizeof(TableEntry) == 2, Dump) > NT * size * sizeof(Entry);
    extern __shared__ __align__(16) uint8_t shared_mem[];
    auto* table = reinterpret_cast<Entry*>(shared_mem);
    int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
    unsigned tiles = (unsigned(p.rows) + 63) / 64;
    int64_t k = int64_t(p.groups) * 16;
    int splits = gridDim.y;
    if constexpr (!Dump) if (p.prefix) {
        items = unsigned(__builtin_amdgcn_readfirstlane(p.prefix[p.experts]));
        if (splits > 1) {
            splits = __builtin_amdgcn_readfirstlane(routed_live_splits<P, Paired>(p, items, tiles, splits));
            if (blockIdx.y >= splits) return;
        }
    }
    if (!items) return;
    // Give each live M tile an adjacent range of blocks. Each block keeps its expert's LUT.
    auto range = tile_range(blockIdx.x, gridDim.x, items);
    unsigned item = range.item;
    if (range.first >= tiles) return;
    const int parts = Dump ? 1 : p.parts;
    const unsigned part_shift = Dump ? 0u : unsigned(__ffs(parts) - 1);
    const unsigned slice = blockIdx.y, shift = unsigned(__ffs(splits) - 1);
    const int per_slice = Dump ? 1 : (parts >> shift);
    int e = 0, begin = 0, end = p.routes;
    if constexpr (Dump) e = item;
    else if (p.prefix) {
        e = expert_for(p.prefix, p.experts, item);
        begin = p.offsets[e] + (item - p.prefix[e]) * bm;
        end = p.offsets[e + 1];
    } else begin = item * bm;
    int physical = p.table_experts == 1 ? 0 : e;
    auto src = p.tables + int64_t(physical) * NT * size;
    #pragma clang loop unroll(disable)
    for (int i = tid * 16; i < NT * size; i += launch_threads * 16) {
        if constexpr (sizeof(Entry) == 1) {
            __builtin_memcpy(__builtin_assume_aligned(table + i, 16), __builtin_assume_aligned(src + i, 16), 16);
        } else {
            Vec<uint8_t, 16> bytes;
            __builtin_memcpy(&bytes, __builtin_assume_aligned(src + i, 16), 16);
            auto halves = expand16(bytes);
            __builtin_memcpy(__builtin_assume_aligned(table + i, 16), &halves, sizeof(halves));
        }
    }
    if constexpr (act_lut) {
        table[NT * size + tid] = e4m3fn_to_fp16_bits(tid);
        table[NT * size + tid + launch_threads] = e4m3fn_to_fp16_bits(tid + launch_threads);
    }
    __syncthreads();
    const int available = end - begin;
    const uint8_t* x[MT] = {};
    if constexpr (!Dump) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m && row_tile * m >= available) continue;
            int local = lane & 15;
            const uint8_t* plane = p.x;
            if constexpr (Paired) {
                if (local >= 8) plane = p.x_lo;
                local &= 7;
            }
            int offset = row_tile * m + local;
            // WMMA rows are independent. Discarded lanes can read the last valid row.
            int pos = begin + min(offset, available - 1), flat = p.sorted ? p.sorted[pos] : pos;
            x[m] = plane + arow(p, pos, flat) * k + (ColPerm ? 0 : sizeof(Activation) == 8 ? wmma_k_fp8(lane, 0) : 0);
        }
    }
    // Each prefetched 16-byte activation costs four VGPRs per lane on gfx1151.
    constexpr int prefetched = sizeof(Activation) == 16 && MT == 4 ? 1 : MT;
    auto load_activation = [&](int m, int64_t col) {
        Activation a;
        __builtin_memcpy(&a, __builtin_assume_aligned(x[m] + col, sizeof(a)), sizeof(a));
        return a;
    };
    // A column-sorted slot reads the eight original columns of its lane's half-wave. On gfx1151 an
    // activation operand holds all sixteen: the partner lane (lane ^ 16, the same row) supplies the
    // other half, as weight_operand does, so each lane keeps eight column indices, not sixteen.
    // Generic, so a DUMP instantiation, which reads no activation, never instantiates it.
    auto gather_activation = [&](int m, const auto& cols) {
        Vec<uint8_t, 8> own;
        #pragma unroll
        for (int i = 0; i < 8; ++i) own[i] = x[m][cols[i]];
#if defined(TESSERA_RDNA_GFX11)
        auto mine = __builtin_bit_cast(Vec<uint32_t, 2>, own);
        Vec<uint32_t, 4> words;
        const bool hi = lane >= 16;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint32_t peer = __shfl_xor(mine[i], 16, 32);
            words[i] = hi ? peer : mine[i];
            words[i + 2] = hi ? mine[i] : peer;
        }
        return __builtin_bit_cast(Activation, words);
#else
        return __builtin_bit_cast(Activation, own);
#endif
    };
    const int* prefix = p.rate_offsets + int64_t(e) * (p.groups + 1);
    const int64_t stride = int64_t(prefix[p.groups]) * 32;
    // Flatten (tile, part-in-slice) into one outer loop and pin uniform loop counters to SGPRs
    // so LLVM neither hoists epilogue VGPRs into a nested preheader nor moves loop state to VGPRs.
    unsigned tile = __builtin_amdgcn_readfirstlane(range.first);
    int j = 0;
    while (tile < tiles) {
        tile = __builtin_amdgcn_readfirstlane(tile);
        j = __builtin_amdgcn_readfirstlane(j);
        int dump_n = 0;
        if constexpr (Dump) dump_n = tile * 64 + wave * 16 + (lane & 15);
        const auto* plane = reinterpret_cast<const uint32_t*>(p.words) + p.expert_offsets[e] + tile * P * stride;
        const int16_t* seeds = p.seeds + ((int64_t(e) * tiles + tile) * P * p.groups * 4 + wave) * 16;
        const int part = int(slice) * per_slice + j;
        const int first_group = Dump ? 0 : int((uint64_t(p.groups) * part) >> part_shift);
        const int last_group = Dump ? p.groups : int((uint64_t(p.groups) * (part + 1)) >> part_shift);
        F32Fragment acc[P][MT] = {};
        int s = first_group, last = last_group;
        while (s < last) {
            int r = prefix[s + 1] - prefix[s], stop = run_end(prefix, s, last, r);
            auto run = [&](auto tag) {
                constexpr int R = decltype(tag)::value;
                const uint32_t* first = plane + (int64_t(prefix[s]) + wave * (8 * R) / 32) * 32 + lane;
                using Col = std::conditional_t<ColPerm, Vec<int32_t, 8>, int64_t>;
                struct Group {
                    uint64_t bits[P];
                    Activation a[prefetched];
                    History history[P];
                    Col col;
                };
                auto act = [&](int m, const auto& col) {
                    if constexpr (ColPerm) return gather_activation(m, col);
                    else return load_activation(m, col);
                };
                auto load = [&](int step) {
                    Group g{};
                    if constexpr (ColPerm)
                        __builtin_memcpy(&g.col, __builtin_assume_aligned(
                            p.kperm + (int64_t(e) * p.groups + step) * 16 + wmma_k_fp8(lane, 0), 16), sizeof(g.col));
                    else
                        g.col = int64_t(p.kperm[int64_t(e) * p.groups + step]) * 16;
                    #pragma unroll
                    for (int proj = 0; proj < P; ++proj) {
                        g.bits[proj] = wire_bits<R, MT == 1 && !Dump>(
                            first + proj * stride + int64_t(step - s) * (32 * R), wave);
                        auto seed = seeds + (int64_t(proj) * p.groups + step) * 64 + (lane >> 4) * 8;
                        __builtin_memcpy(&g.history[proj], __builtin_assume_aligned(seed, 16), 16);
                    }
                    if constexpr (!Dump) {
                        #pragma unroll
                        for (int m = 0; m < prefetched; ++m) {
                            if (m && row_tile * m >= available) continue;
                            g.a[m] = act(m, g.col);
                        }
                    }
                    return g;
                };
                auto consume = [&](const Group& g) {
                    Operand b[P];
                    #pragma unroll
                    for (int proj = 0; proj < P; ++proj) {
                        auto bytes = decode8<L, R>(g.bits[proj], g.history[proj],
                                                   table + (NT == 1 ? 0 : proj * size), lane);
                        if constexpr (Dump) {
                            if (dump_n < p.rows) {
                                auto dest = p.dump + ((int64_t(e) * P + proj) * p.rows + dump_n) * k;
                                if constexpr (ColPerm) {
                                    #pragma unroll
                                    for (int i = 0; i < 8; ++i) dest[g.col[i]] = uint8_t(bytes >> (8 * i));
                                } else {
                                    __builtin_memcpy(dest + g.col + wmma_k_fp8(lane, 0), &bytes, 8);
                                }
                            }
                        } else b[proj] = weight_operand(bytes, lane);
                    }
                    if constexpr (!Dump) {
                        #pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            if (m && row_tile * m >= available) continue;
                            auto bytes = m < prefetched ? g.a[m] : act(m, g.col);
                            auto a = activation_operand<act_lut>(bytes, table + NT * size);
                            #pragma unroll
                            for (int proj = 0; proj < P; ++proj)
                                acc[proj][m] = RDNA_WMMA(a, b[proj], acc[proj][m]);
                        }
                    }
                };
                if constexpr (R == 4 && !Dump) {
                    auto current = load(s);
                    for (int step = s + 1; step < stop; ++step) {
                        auto next = load(step);
                        __builtin_amdgcn_sched_barrier(0);
                        consume(current);
                        current = next;
                    }
                    consume(current);
                } else {
                    for (int step = s; step < stop; ++step) consume(load(step));
                }
            };
            #define RDNA_RATE(R) case R: run(std::integral_constant<int, R>{}); break
            switch (r) {
                RDNA_RATE(1); RDNA_RATE(2); RDNA_RATE(3); RDNA_RATE(4);
                RDNA_RATE(5); RDNA_RATE(6); RDNA_RATE(7); RDNA_RATE(8);
            }
            #undef RDNA_RATE
            s = stop;
        }
        if constexpr (!Dump) {
            if (per_slice > 1) {
                // Combine canonical K-parts in a balanced binary FP32 pairwise tree via
                // coalesced 16-byte (float4) per-block carry slots. Index through lvl-dependent
                // slot_id so LICM does not hoist a 64-bit carry pointer across the K-loop, and
                // batch all float4 loads without per-load sched_barrier stalls.
                const int live_depth = __ffs(per_slice) - 1;
                const int slice_slot = int(slice) * live_depth;
                const int ctid = (wave << 5) | lane;
                constexpr int64_t slot_f4 = int64_t(P) * MT * 2 * launch_threads;
                unsigned carry_mask = unsigned(j);
                int lvl = 0;
                for (; carry_mask & 1u; ++lvl, carry_mask >>= 1) {
                    const int64_t slot_id = int64_t(slice_slot + lvl) * gridDim.x + blockIdx.x;
                    const float4* saved = reinterpret_cast<const float4*>(p.carry) + slot_id * slot_f4 + ctid;
                    float4 buf[P * MT * 2];
                    #pragma unroll
                    for (int idx = 0; idx < P * MT * 2; ++idx) buf[idx] = saved[idx * launch_threads];
                    #pragma unroll
                    for (int proj = 0; proj < P; ++proj) {
                        #pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            const float4 v0 = buf[(proj * MT + m) * 2 + 0];
                            const float4 v1 = buf[(proj * MT + m) * 2 + 1];
                            acc[proj][m][0] = __fadd_rn(v0.x, acc[proj][m][0]);
                            acc[proj][m][1] = __fadd_rn(v0.y, acc[proj][m][1]);
                            acc[proj][m][2] = __fadd_rn(v0.z, acc[proj][m][2]);
                            acc[proj][m][3] = __fadd_rn(v0.w, acc[proj][m][3]);
                            acc[proj][m][4] = __fadd_rn(v1.x, acc[proj][m][4]);
                            acc[proj][m][5] = __fadd_rn(v1.y, acc[proj][m][5]);
                            acc[proj][m][6] = __fadd_rn(v1.z, acc[proj][m][6]);
                            acc[proj][m][7] = __fadd_rn(v1.w, acc[proj][m][7]);
                        }
                    }
                }
                if (j + 1 < per_slice) {
                    const int64_t slot_id = int64_t(slice_slot + lvl) * gridDim.x + blockIdx.x;
                    float4* dst = reinterpret_cast<float4*>(p.carry) + slot_id * slot_f4 + ctid;
                    #pragma unroll
                    for (int proj = 0; proj < P; ++proj) {
                        #pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            const int off = (proj * MT + m) * 2 * launch_threads;
                            dst[off] = make_float4(acc[proj][m][0], acc[proj][m][1],
                                                   acc[proj][m][2], acc[proj][m][3]);
                            dst[off + launch_threads] = make_float4(acc[proj][m][4], acc[proj][m][5],
                                                                    acc[proj][m][6], acc[proj][m][7]);
                        }
                    }
                    ++j;
                    continue;
                }
            }
            int n = tile * 64 + wave * 16 + (lane & 15);
            if (n < p.rows) {
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m && row_tile * m >= available) continue;
                    #pragma clang loop unroll(disable)
                    for (int i = 0; i < 8; ++i) {
                        int local_row = Wmma::wmma_c_row(lane, i);
                        float hi[P], lo[P] = {};
                        if constexpr (Paired) {
                            // Both partner lanes must take part in the gfx12 shuffle.
                            #pragma unroll
                            for (int proj = 0; proj < P; ++proj) {
                                hi[proj] = acc[proj][m][i];
                                lo[proj] = wmma_c_row8_partner_value(acc[proj][m], i);
                            }
                            if (local_row >= 8) continue;
                        }
                        int offset = row_tile * m + local_row;
                        if (offset >= available) continue;
                        int pos = begin + offset;
                        if (splits > 1) {
                            #pragma unroll
                            for (int proj = 0; proj < P; ++proj) {
                                int64_t idx = (int64_t(slice * P + proj) * p.routes + pos) * p.rows + n;
                                if constexpr (Paired)
                                    reinterpret_cast<float2*>(p.partials)[idx] = make_float2(hi[proj], lo[proj]);
                                else p.partials[idx] = acc[proj][m][i];
                            }
                        } else {
                            if constexpr (!Paired) {
                                #pragma unroll
                                for (int proj = 0; proj < P; ++proj) hi[proj] = acc[proj][m][i];
                            }
                            int flat = p.sorted ? p.sorted[pos] : pos;
                            p.out[int64_t(P == 2 ? pos : flat) * p.rows + n] =
                                output<P, Paired>(p, hi, lo, e, pos, flat, n);
                        }
                    }
                }
            }
        }
        j = 0;
        tile += range.stride;
    }
#endif
}

template<int L, int P, int NT, int MT, bool Dump, bool ColPerm = false>
__global__ __launch_bounds__(launch_threads) void kernel(Params p, unsigned items) {
    kernel_impl<L, P, NT, MT, Dump, false, ColPerm>(p, items);
}

template<int L, int P, int NT, int MT, bool ColPerm = false>
__global__ __launch_bounds__(launch_threads) void kernel_paired(Params p, unsigned items) {
    kernel_impl<L, P, NT, MT, false, true, ColPerm>(p, items);
}

// One wave decodes the 16 rows of the requested row's wave block for one original K group. The two
// lanes of that row widen their eight E4M3FN bytes exactly, scale them and store BF16 in original order.
template<int L>
__global__ __launch_bounds__(gather_threads) void gather_rows_kernel(Params p, GatherArgs g) {
#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
    gather_rows(g, [&](int row, int orig, uint16_t* out, int lane) -> bool {
        tessera::rdna::GatherSlot s{};
        if (!tessera::rdna::gather_validate_slot(p.kperm, p.rate_offsets, p.expert_offsets, p.words, g.words_numel,
                                                 p.rows, p.groups, orig, 32, false, lane, s)) return false;
        const int wave = (row >> 4) & 3;
        const auto* plane = reinterpret_cast<const uint32_t*>(p.words) + s.eo0
                            + int64_t(row >> 6) * s.total_rate * 32;
        History history;
        __builtin_memcpy(&history, __builtin_assume_aligned(p.seeds + gather_seed(row, p.groups, s.slot) + 8 * (lane >> 4), 16), 16);
        auto decode = [&](auto tag) {
            constexpr int R = decltype(tag)::value;
            uint64_t bits = wire_bits<R, false>(plane + (s.p0 + wave * (8 * R) / 32) * 32 + lane, wave);
            uint64_t bytes = decode8<L, R>(bits, history, p.tables, lane);
            if ((lane & 15) != (row & 15)) return;
            const float scale = p.w_scale[row];
            Vec<uint16_t, 8> values;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                values[j] = round_bf16(__fmul_rn(e4m3fn_byte_to_f32(uint8_t(bytes >> (8 * j))), scale));
            __builtin_memcpy(__builtin_assume_aligned(out + 16 * orig + 8 * (lane >> 4), 16), &values, 16);
        };
        #define RDNA_RATE(R) case R: decode(std::integral_constant<int, R>{}); break
        switch (s.rate) {
            RDNA_RATE(1); RDNA_RATE(2); RDNA_RATE(3); RDNA_RATE(4);
            RDNA_RATE(5); RDNA_RATE(6); RDNA_RATE(7); RDNA_RATE(8);
        }
        #undef RDNA_RATE
        return true;
    });
#endif
}

using GatherKernel = void (*)(Params, GatherArgs);
inline GatherKernel gather_kernel_for(int window) {
    static constexpr GatherKernel variants[] = {gather_rows_kernel<10>, gather_rows_kernel<11>, gather_rows_kernel<12>,
                                                gather_rows_kernel<13>, gather_rows_kernel<14>};
    return window >= 10 && window <= 14 ? variants[window - 10] : nullptr;
}

template<int P, int V>
__global__ void reduce_splits(Params p, int splits, unsigned chunks) {
#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
    if (p.prefix && splits > 1) {
        splits = __builtin_amdgcn_readfirstlane(
            routed_live_splits<P, false>(p, p.prefix[p.experts], (unsigned(p.rows) + 63) / 64, splits));
        if (splits == 1) return;
    }
    int64_t count = int64_t(p.routes) * p.rows;
    int64_t slice_stride = int64_t(P) * count;
    for (uint64_t block = blockIdx.x; block < uint64_t(p.routes) * chunks; block += gridDim.x) {
        int pos = block / chunks;
        unsigned n = ((block % chunks) * blockDim.x + threadIdx.x) * V;
        if (n >= p.rows) continue;
        Vec<float, V> acc[P];
        #pragma unroll
        for (int proj = 0; proj < P; ++proj) {
            const float* base = p.partials + int64_t(proj) * count + int64_t(pos) * p.rows + n;
            acc[proj] = tree_reduce_slices<V>(base, slice_stride, splits);
        }
        int e = p.offsets ? expert_for(p.offsets, p.experts, pos) : 0;
        int flat = p.sorted ? p.sorted[pos] : pos;
        Vec<uint16_t, V> result;
        #pragma unroll
        for (int j = 0; j < V; ++j) {
            float hi[P], lo[P] = {};
            #pragma unroll
            for (int proj = 0; proj < P; ++proj) hi[proj] = acc[proj][j];
            result[j] = output<P, false>(p, hi, lo, e, pos, flat, n + j);
        }
        auto dest = p.out + int64_t(P == 2 ? pos : flat) * p.rows + n;
        __builtin_memcpy(__builtin_assume_aligned(dest, sizeof(result)), &result, sizeof(result));
    }
#endif
}

template<int P, int V>
__global__ void reduce_splits_paired(Params p, int splits, unsigned chunks) {
#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
    if (p.prefix && splits > 1) {
        splits = __builtin_amdgcn_readfirstlane(
            routed_live_splits<P, true>(p, p.prefix[p.experts], (unsigned(p.rows) + 63) / 64, splits));
        if (splits == 1) return;
    }
    int64_t count = int64_t(p.routes) * p.rows;
    int64_t slice_stride = int64_t(P) * count;
    const auto* partials = reinterpret_cast<const float2*>(p.partials);
    for (uint64_t block = blockIdx.x; block < uint64_t(p.routes) * chunks; block += gridDim.x) {
        int pos = block / chunks;
        unsigned n = ((block % chunks) * blockDim.x + threadIdx.x) * V;
        if (n >= p.rows) continue;
        int e = p.offsets ? expert_for(p.offsets, p.experts, pos) : 0;
        int flat = p.sorted ? p.sorted[pos] : pos;
        Vec<float, V> hi[P], lo[P];
        #pragma unroll
        for (int proj = 0; proj < P; ++proj) {
            const float2* base = partials + int64_t(proj) * count + int64_t(pos) * p.rows + n;
            auto reduced = tree_reduce_pair_slices<V>(base, slice_stride, splits);
            hi[proj] = reduced.hi;
            lo[proj] = reduced.lo;
        }
        Vec<uint16_t, V> result;
        #pragma unroll
        for (int j = 0; j < V; ++j) {
            float h[P], l[P];
            #pragma unroll
            for (int proj = 0; proj < P; ++proj) { h[proj] = hi[proj][j]; l[proj] = lo[proj][j]; }
            result[j] = output<P, true>(p, h, l, e, pos, flat, n + j);
        }
        auto dest = p.out + int64_t(P == 2 ? pos : flat) * p.rows + n;
        __builtin_memcpy(__builtin_assume_aligned(dest, sizeof(result)), &result, sizeof(result));
    }
#endif
}

using Kernel = void (*)(Params, unsigned);

template<int P, int NT, int MT, bool Dump, bool Paired, bool ColPerm>
inline Kernel window_kernel(int window) {
    static constexpr Kernel variants[] = {
        Paired ? kernel_paired<10,P,NT,MT,ColPerm> : kernel<10,P,NT,MT,Dump,ColPerm>,
        Paired ? kernel_paired<11,P,NT,MT,ColPerm> : kernel<11,P,NT,MT,Dump,ColPerm>,
        Paired ? kernel_paired<12,P,NT,MT,ColPerm> : kernel<12,P,NT,MT,Dump,ColPerm>,
        Paired ? kernel_paired<13,P,NT,MT,ColPerm> : kernel<13,P,NT,MT,Dump,ColPerm>,
        Paired ? kernel_paired<14,P,NT,MT,ColPerm> : kernel<14,P,NT,MT,Dump,ColPerm>,
    };
    return variants[window - 10];
}

template<int P, int NT, bool ColPerm>
inline Kernel tile_kernel(int window, int mt, bool dump, bool paired) {
    if (dump) return paired ? nullptr : window_kernel<P, NT, 1, true, false, ColPerm>(window);
    if (mt == 1) return paired ? window_kernel<P, NT, 1, false, true, ColPerm>(window)
                               : window_kernel<P, NT, 1, false, false, ColPerm>(window);
    if (mt == 2) return paired ? window_kernel<P, NT, 2, false, true, ColPerm>(window)
                               : window_kernel<P, NT, 2, false, false, ColPerm>(window);
    if constexpr (P == 1) if (mt == 4)
        return paired ? window_kernel<P, NT, 4, false, true, ColPerm>(window)
                      : window_kernel<P, NT, 4, false, false, ColPerm>(window);
    return nullptr;
}

template<bool ColPerm>
inline Kernel projection_kernel(int window, int projections, int tables, int mt, bool dump, bool paired) {
    if (projections == 1 && tables == 1) return tile_kernel<1, 1, ColPerm>(window, mt, dump, paired);
    if (projections == 2 && tables == 1) return tile_kernel<2, 1, ColPerm>(window, mt, dump, paired);
    if (projections == 2 && tables == 2) return tile_kernel<2, 2, ColPerm>(window, mt, dump, paired);
    return nullptr;
}

// colperm: kperm holds 16 * groups original columns per expert (a fractional rung).
inline Kernel kernel_for(int window, int projections, int tables, int mt, bool dump, bool paired = false,
                         bool colperm = false) {
    if (window < 10 || window > 14) return nullptr;
    return colperm ? projection_kernel<true>(window, projections, tables, mt, dump, paired)
                   : projection_kernel<false>(window, projections, tables, mt, dump, paired);
}

inline hipError_t resident_workgroups(Kernel entry, int processors, int cu_lds, int bytes, int& count) {
    int alu;
    auto status = hipOccupancyMaxActiveBlocksPerMultiprocessor(&alu, entry, launch_threads, 0);
    if (status != hipSuccess) return status;
    count = processors * blocks_per_wgp(alu, cu_lds, bytes);
    return count ? hipSuccess : hipErrorInvalidConfiguration;
}

template<int P>
inline hipError_t launch_reducer(Params p, LaunchShape shape, hipStream_t stream) {
    auto reduce = [&](auto tag) -> hipError_t {
        constexpr int V = decltype(tag)::value;
        constexpr unsigned threads = launch_threads / V;
        unsigned chunks = reducer_chunks(p.rows);
        unsigned grid_x = reducer_grid_x(p.rows, p.routes, V);
        if (!grid_x) return hipErrorInvalidConfiguration;
        hipLaunchKernelGGL((reduce_splits<P, V>), dim3(grid_x),
                           dim3(threads), 0, stream, p, shape.splits, chunks);
        return hipGetLastError();
    };
    if (reducer_vec_width(p.rows, uintptr_t(p.out), uintptr_t(p.partials)) == 4)
        return reduce(std::integral_constant<int, 4>{});
    return reduce(std::integral_constant<int, 1>{});
}

template<int P>
inline hipError_t launch_reducer_paired(Params p, LaunchShape shape, hipStream_t stream) {
    auto reduce = [&](auto tag) -> hipError_t {
        constexpr int V = decltype(tag)::value;
        constexpr unsigned threads = launch_threads / V;
        unsigned chunks = reducer_chunks(p.rows);
        unsigned grid_x = reducer_grid_x(p.rows, p.routes, V);
        if (!grid_x) return hipErrorInvalidConfiguration;
        hipLaunchKernelGGL((reduce_splits_paired<P, V>), dim3(grid_x),
                           dim3(threads), 0, stream, p, shape.splits, chunks);
        return hipGetLastError();
    };
    if (p.rows % 4 == 0 && uintptr_t(p.out) % 8 == 0) return reduce(std::integral_constant<int, 4>{});
    return reduce(std::integral_constant<int, 1>{});
}

inline hipError_t launch(Params p, int projections, int tables, bool dump, hipStream_t stream,
                         LaunchShape shape, int bytes, bool colperm = false) {
    if (shape.tiles < 0) return hipErrorInvalidConfiguration;
    if (!shape.tiles) return hipSuccess;
    const int expected_parts = dump ? 1 : canonical_parts(p.rows, p.groups);
    if (!valid_producer_grid(shape.blocks, shape.splits) || !shape.items || shape.items > shape.blocks ||
        shape.parts != expected_parts || !valid_canonical_parts(shape.parts, p.groups, shape.splits, dump))
        return hipErrorInvalidConfiguration;
    if ((p.x_lo != nullptr) != (p.a_scale_lo != nullptr)) return hipErrorInvalidValue;
    p.split_capacity = shape.split_capacity;
    p.wgps = shape.wgps;
    p.lds_bytes = bytes;
    p.parts = dump ? 1 : shape.parts;
    bool paired = !dump && p.x_lo != nullptr;
    if (shape.splits > 1 && (!p.partials || (paired && reinterpret_cast<uintptr_t>(p.partials) % alignof(float2) != 0)))
        return hipErrorInvalidValue;
    int carry_planes = dump ? 0 : carry_planes_for(shape.parts, shape.splits, p.prefix != nullptr);
    if (carry_planes > 0 && (!p.carry || reinterpret_cast<uintptr_t>(p.carry) % alignof(float4) != 0))
        return hipErrorInvalidValue;
    auto entry = kernel_for(p.window, projections, tables, shape.mt, dump, paired, colperm);
    if (!entry) return hipErrorInvalidValue;
    void* args[] = {&p, &shape.items};
    auto status = hipLaunchKernel(reinterpret_cast<const void*>(entry), dim3(shape.blocks, shape.splits),
                                  dim3(launch_threads), args, bytes, stream);
    if (status != hipSuccess || shape.splits == 1) return status;
    if (paired)
        return projections == 1 ? launch_reducer_paired<1>(p, shape, stream)
                                : launch_reducer_paired<2>(p, shape, stream);
    return projections == 1 ? launch_reducer<1>(p, shape, stream) : launch_reducer<2>(p, shape, stream);
}

using tessera::rdna::sum_routes;
}  // namespace tessera::rdna::regdirect

#ifndef TESSERA_RDNA_STANDALONE
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPException.h>
#include <c10/hip/HIPStream.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <map>

namespace {
using namespace tessera::rdna::regdirect;
using Tensors = std::vector<at::Tensor>;

void require_planes(const Tensors& planes, const at::Tensor& out) {
    for (const auto& t : planes) {
        TORCH_CHECK(!t.is_neg(), "RDNA planes must not be lazy negative views");
        TORCH_CHECK(t.device() == out.device() && t.is_contiguous(), "RDNA planes must be contiguous on ", out.device());
    }
}

// A contiguous tensor view can start partway through a storage word.
at::Tensor aligned(const at::Tensor& t, uintptr_t bytes) {
    return reinterpret_cast<uintptr_t>(t.const_data_ptr()) % bytes ? t.clone() : t;
}

struct DeviceLimits {
    int processors, cu_lds;
    bool gfx11;
    std::map<std::pair<uintptr_t, int>, int> cache;
};

DeviceLimits& device_limits(int device) {
    thread_local int previous = -1;
    thread_local DeviceLimits limits{};
    if (device != previous) {
        hipDeviceProp_t props;
        C10_HIP_CHECK(hipGetDeviceProperties(&props, device));
        TORCH_CHECK(props.warpSize == 32, "RDNA requires wave32");
        limits.processors = props.multiProcessorCount;
        limits.cu_lds = props.sharedMemPerBlock;
        limits.gfx11 = tessera::rdna::is_gfx1151(props.gcnArchName);
        limits.cache.clear();
        previous = device;
    }
    return limits;
}

void run(const Tensors& wire, const Tensors& inputs, const Tensors& routing, at::Tensor out,
         int rows, int window, int top_k, int a_mode, float limit, int routed_bm) {
    TORCH_CHECK(out.is_cuda() && out.is_contiguous(), "RDNA requires contiguous ROCm output");
    TORCH_CHECK(!out.is_neg(), "RDNA output must not be a lazy negative view");
    const c10::DeviceGuard guard(out.device());
    auto& limits = device_limits(out.device().index());
    require_planes(wire, out); require_planes(inputs, out); require_planes(routing, out);
    TORCH_CHECK(wire.size() == 6 && wire[1].dim() == 6 && wire[5].dim() == 3, "invalid RDNA wire or tables");
    const auto seeds = aligned(wire[1], 16);
    const auto tables = aligned(wire[5], 16);
    const auto kperm = aligned(wire[2], 16);
    int e = seeds.size(0), proj = seeds.size(2), groups = seeds.size(3);
    TORCH_CHECK(rows > 0 && window >= 10 && window <= 14 && groups > 0 && e > 0, "invalid RDNA dimensions");
    // One original group per slot, or (a fractional rung) one original column per slot column.
    const bool colperm = kperm.numel() == int64_t(e) * groups * 16;
    TORCH_CHECK(seeds.size(1) == (rows - 1) / 64 + 1 && seeds.size(4) == 4 && seeds.size(5) == 16 &&
                (colperm || kperm.numel() == int64_t(e) * groups) && wire[3].numel() == int64_t(e) * (groups + 1) &&
                wire[4].numel() == int64_t(e) + 1, "invalid RDNA fragment metadata shape");
    TORCH_CHECK((tables.size(0) == 1 || tables.size(0) == e) && tables.size(2) == (1 << window),
                "invalid RDNA table shape");
    Params p{};
    p.words = wire[0].mutable_data_ptr<int32_t>(); p.seeds = seeds.mutable_data_ptr<int16_t>();
    p.kperm = kperm.mutable_data_ptr<int32_t>(); p.rate_offsets = wire[3].mutable_data_ptr<int32_t>();
    p.expert_offsets = wire[4].mutable_data_ptr<int64_t>(); p.tables = tables.mutable_data_ptr<uint8_t>();
    p.experts = e; p.table_experts = tables.size(0); p.groups = groups; p.rows = rows; p.window = window;
    p.top_k = top_k; p.a_row_mode = a_mode; p.limit = limit;
    at::Tensor x, x_lo, partials, carry;
    bool dump = inputs.empty();
    // Empty activation planes can have null data pointers.
    bool paired = inputs.size() == 5;
    if (dump) {
        TORCH_CHECK(out.sizes() == at::IntArrayRef({e, proj, rows, 16LL * groups}), "invalid RDNA DUMP shape");
        p.dump = out.mutable_data_ptr<uint8_t>();
    } else {
        TORCH_CHECK((inputs.size() == 3 || inputs.size() == 5) && out.dim() == 2 && out.size(1) == rows &&
                    out.size(0) <= INT32_MAX && top_k > 0 && out.size(0) % top_k == 0 &&
                    a_mode >= 0 && a_mode <= 2, "invalid RDNA routes");
        p.routes = out.size(0);
        int a_rows = a_mode == 0 ? p.routes / top_k : p.routes;
        TORCH_CHECK(inputs[0].sizes() == at::IntArrayRef({a_rows, 16LL * groups}) && inputs[1].numel() == a_rows &&
                    inputs[2].sizes() == at::IntArrayRef({e, proj, rows}), "invalid RDNA activation or scale shape");
        TORCH_CHECK(inputs[0].scalar_type() == at::kByte && inputs[1].scalar_type() == at::kFloat &&
                    inputs[2].scalar_type() == at::kFloat, "invalid RDNA activation or scale dtype");
        x = aligned(inputs[0], limits.gfx11 ? 16 : 8);
        p.x = x.mutable_data_ptr<uint8_t>(); p.a_scale = inputs[1].mutable_data_ptr<float>();
        p.w_scale = inputs[2].mutable_data_ptr<float>();
        if (paired) {
            TORCH_CHECK(inputs[3].sizes() == x.sizes() && inputs[4].sizes() == inputs[1].sizes() &&
                        inputs[3].scalar_type() == at::kByte && inputs[4].scalar_type() == at::kFloat,
                        "invalid RDNA x_lo or a_scale_lo shape or dtype");
            x_lo = aligned(inputs[3], limits.gfx11 ? 16 : 8);
            p.x_lo = x_lo.mutable_data_ptr<uint8_t>(); p.a_scale_lo = inputs[4].mutable_data_ptr<float>();
        }
        p.out = reinterpret_cast<uint16_t*>(out.mutable_data_ptr<at::BFloat16>());
        if (routing.empty()) {
            TORCH_CHECK(e == 1 && top_k == 1, "dense RDNA needs one expert and one route per token");
        } else {
            TORCH_CHECK((routing.size() == 3 || routing.size() == 4) && routing[0].numel() == int64_t(e) + 1 &&
                        routing[1].numel() == p.routes && routing[2].numel() == int64_t(e) + 1, "invalid RDNA route index");
            int per_tile = paired ? 8 : 16;
            TORCH_CHECK(routed_bm == per_tile || routed_bm == 2 * per_tile ||
                        (proj == 1 && routed_bm == 4 * per_tile),
                        "invalid RDNA routed tile width for this projection");
            p.offsets = routing[0].mutable_data_ptr<int32_t>(); p.sorted = routing[1].mutable_data_ptr<int32_t>();
            p.prefix = routing[2].mutable_data_ptr<int32_t>();
            if (routing.size() == 4) {
                TORCH_CHECK(proj == 1 && routing[3].numel() == p.routes, "invalid RDNA down route weights");
                p.route_weight = routing[3].mutable_data_ptr<float>();
            }
        }
    }
    int bm = routing.empty() ? 0 : routed_bm;
    int mt = m_tiles_for(p.routes, proj, bm, dump, paired);
    auto entry = kernel_for(window, proj, tables.size(1), mt, dump, paired, colperm);
    TORCH_CHECK(entry, "invalid RDNA kernel variant");
    int bytes = lds_bytes(window, tables.size(1), limits.gfx11, dump);
    auto& workgroups = limits.cache[{reinterpret_cast<uintptr_t>(entry), bytes}];
    if (!workgroups)
        C10_HIP_CHECK(resident_workgroups(entry, limits.processors, limits.cu_lds, bytes, workgroups));
    auto shape = launch_shape(rows, p.routes, e, proj, groups, bm, dump, workgroups, limits.processors,
                              bytes, limits.gfx11, paired);
    TORCH_CHECK(shape.mt == mt, "RDNA launch_shape mt disagrees with selected kernel");
    TORCH_CHECK(!shape.tiles || shape.items <= hip_max_x,
                "RDNA launch requires ", shape.items, " items, exceeding the ", hip_max_x,
                "-block HIP X-grid limit for ", launch_threads, "-thread blocks");
    TORCH_CHECK(!shape.tiles || valid_producer_grid(shape.blocks, shape.splits),
                "RDNA launch produced invalid grid blocks=", shape.blocks, " splits=", shape.splits);
    TORCH_CHECK(!shape.tiles || (shape.parts == (dump ? 1 : canonical_parts(rows, groups)) &&
                                 valid_canonical_parts(shape.parts, groups, shape.splits, dump)),
                "RDNA launch produced invalid canonical parts=", shape.parts, " splits=", shape.splits);
    if (shape.tiles && shape.splits > 1) {
        partials = at::empty({shape.splits, proj, p.routes, int64_t(rows) * (paired ? 2LL : 1LL)},
                             out.options().dtype(at::kFloat));
        p.partials = partials.mutable_data_ptr<float>();
        TORCH_CHECK(!paired || reinterpret_cast<uintptr_t>(p.partials) % alignof(float2) == 0,
                    "RDNA paired partials require float2 alignment");
    }
    int carry_planes = dump ? 0 : carry_planes_for(shape.parts, shape.splits, !routing.empty());
    if (shape.tiles && carry_planes > 0) {
        // 1-D flat per-block binary-tree carry scratch (keeps 4-D partial inspection distinct).
        int64_t carry_elems = int64_t(carry_planes) * shape.blocks * proj * shape.mt * 8 * launch_threads;
        carry = at::empty({carry_elems}, out.options().dtype(at::kFloat));
        p.carry = carry.mutable_data_ptr<float>();
    }
    C10_HIP_CHECK(launch(p, proj, tables.size(1), dump, c10::hip::getCurrentHIPStream(), shape, bytes, colperm));
}

// Read rows of a dense E = P = 1 stack with its own planes: no decoded copy and no extra bytes.
void gather(const Tensors& wire, const at::Tensor& scales, const at::Tensor& ids, at::Tensor out, int rows, int window) {
    const c10::DeviceGuard guard(out.device());
    Params p{};
    GatherArgs g{};
    const auto stream = c10::hip::getCurrentHIPStream();
    tessera::rdna::gather_window(p, g, wire, scales, ids, out, rows, window, at::kByte, stream);
    C10_HIP_CHECK(gather_launch(gather_kernel_for(window), p, g, stream));
}

void reduce(const at::Tensor& routed, const Tensors& shared, at::Tensor out, int top_k) {
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 && top_k > 0 &&
                out.size(0) <= INT32_MAX && out.size(1) <= INT32_MAX, "invalid RDNA sum output");
    TORCH_CHECK(!out.is_neg(), "RDNA sum output must not be a lazy negative view");
    const c10::DeviceGuard guard(out.device());
    require_planes({routed}, out); require_planes(shared, out);
    TORCH_CHECK(routed.sizes() == at::IntArrayRef({out.size(0) * top_k, out.size(1)}) &&
                (shared.empty() || (shared.size() == 1 && shared[0].sizes() == out.sizes())), "invalid RDNA sum shapes");
    auto bits = [](const at::Tensor& t) { return reinterpret_cast<const uint16_t*>(t.mutable_data_ptr<at::BFloat16>()); };
    C10_HIP_CHECK(sum_routes(bits(routed), shared.empty() ? nullptr : bits(shared[0]),
        reinterpret_cast<uint16_t*>(out.mutable_data_ptr<at::BFloat16>()), out.size(0), top_k, out.size(1),
        c10::hip::getCurrentHIPStream()));
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run, pybind11::arg("wire"), pybind11::arg("inputs"), pybind11::arg("routing"),
          pybind11::arg("out"), pybind11::arg("rows"), pybind11::arg("window"), pybind11::arg("top_k"),
          pybind11::arg("a_mode"), pybind11::arg("limit"), pybind11::arg("routed_bm") = 16);
    m.def("reduce", &reduce);
    m.def("gather", &gather);
    tessera::rdna::def_route_pack(m);
}
#endif
