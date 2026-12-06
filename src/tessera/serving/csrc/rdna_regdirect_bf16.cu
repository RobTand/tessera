// Standalone Wave32 W4A16. Each wave decodes 16 output rows into its WMMA B operand.
#include "rdna_regdirect_bf16.cuh"
#include <type_traits>
#include <unordered_map>

#if !defined(__HIP_PLATFORM_AMD__) || (defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1201__))
#error "RDNA register-direct needs AMD HIP on gfx1151 or gfx1201"
#endif

namespace tessera::rdna::regdirect_bf16 {

using tessera::rdna::gather_launch;
using tessera::rdna::gather_rows;

struct Params {
    const int32_t *words, *kperm, *rate_offsets;
    const int64_t* expert_offsets;
    const int16_t* seeds;
    const uint16_t *tables, *x;
    const float *w_scale, *route_weight;
    const int32_t *offsets, *sorted, *prefix;
    uint16_t* dump;
    uint16_t* out;
    int experts, table_experts, rows, groups, window, routes, top_k, a_row_mode;
    float limit;
    int split_capacity, wgps, lds_bytes, parts;
    float* partials;
    float* carry;
};

__device__ __forceinline__ int arow(const Params& p, int pos, int flat) {
    return p.a_row_mode == 1 ? pos : (p.a_row_mode == 0 ? int(unsigned(flat) / unsigned(p.top_k)) : flat);
}

template<int P>
__device__ __forceinline__ uint16_t output(const Params& p, float gate, float up, int e,
                                             int pos, int n) {
    const float* scale = p.w_scale + int64_t(e) * P * p.rows + n;
    float y = __fmul_rn(gate, scale[0]);
    if constexpr (P == 2) {
        y = swiglu_bf16(round_bf16(y), round_bf16(__fmul_rn(up, scale[p.rows])), p.limit);
    } else if (p.route_weight) {
        y = __fmul_rn(y, p.route_weight[pos]);
    }
    return round_bf16(y);
}

#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
using tessera::rdna::tree_reduce_slices;

// Each half-wave reads eight consecutive BF16 values from the original K group.
using Half = Vec<uint16_t, 8>;
__device__ __forceinline__ Bf16Fragment operand(Half half, int lane) {
    auto words = __builtin_bit_cast(Vec<unsigned, 4>, half);
    bool hi = lane >= 16;
#if defined(TESSERA_RDNA_GFX12)
    // Each lane needs four values from each half. Exchange two dwords.
    Vec<unsigned, 4> result;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        auto peer = __shfl_xor(hi ? words[i] : words[i + 2], 16, 32);
        result[i] = hi ? peer : words[i];
        result[i + 2] = hi ? words[i + 2] : peer;
    }
#else
    // Both half-waves need the entire K group on gfx1151.
    Vec<unsigned, 8> result;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        auto peer = __shfl_xor(words[i], 16, 32);
        result[i] = hi ? peer : words[i];
        result[i + 4] = hi ? words[i] : peer;
    }
#endif
    return __builtin_bit_cast(Bf16Fragment, result);
}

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

template<int R>
__device__ __forceinline__ Half decode8(uint64_t bits, Half history, const uint16_t* table, int lane, int window) {
    unsigned u = lane & 15;
    Half values;
    unsigned mask = (1u << window) - 1, shift = ((u + 1) * R) & 31;
    uint32_t pairs[2], older[2];
    if constexpr (R == 4) {
        // Each byte holds two rows of one column. Three DPPs serve all eight columns.
        uint32_t cur = bits, prev = previous<1>(cur), nibble_mask = 0x0f0f0f0f;
        pairs[0] = (cur & nibble_mask) | ((prev & nibble_mask) << 4);
        pairs[1] = ((cur >> 4) & nibble_mask) | (prev & ~nibble_mask);
        older[0] = previous<2>(pairs[0]);
        older[1] = previous<2>(pairs[1]);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned state;
        if constexpr (R == 4) {
            unsigned byte = j / 2;
            state = __builtin_amdgcn_perm(older[j % 2], pairs[j % 2], 0x0400 + 0x0101 * byte);
        } else {
            state = (bits >> (j * R)) & ((1u << R) - 1);
            #pragma unroll
            for (int t = 1; t * R < 14; t *= 2) {
                unsigned prev = halfwave16_shfl_up(state, t);
                if (u >= unsigned(t)) state |= prev << (t * R);
            }
        }
        values[j] = table[(state | (unsigned(history[j]) << shift)) & mask];
    }
    return values;
}

// Rates 9..14: 2R > 14 >= L, so a window holds this code and at most the previous row's.
template<int R>
__device__ __forceinline__ Half decode8_wide(const WideBits& bits, Half history, const uint16_t* table, int lane,
                                             int window) {
    unsigned u = lane & 15;
    Half values;
    unsigned mask = (1u << window) - 1, shift = ((u + 1) * R) & 31;
    for_each_field([&](auto tag) {
        constexpr int j = decltype(tag)::value;
        unsigned state = wide_field<R, j>(bits);
        if constexpr (R < 14) {
            unsigned prev = halfwave16_shfl_up(state, 1);
            if (u >= 1u) state |= prev << R;
        }
        values[j] = table[(state | (unsigned(history[j]) << shift)) & mask];
    }, std::make_integer_sequence<int, 8>{});
    return values;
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
// Wide: the dense one-projection launch also reads rates 9..14.
template<int P, int NT, int MT, bool Dump, bool Routed, bool ColPerm = false, bool Wide = false>
__global__ __launch_bounds__(128) void kernel(Params p, unsigned items) {
#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
    static_assert(!Wide || (P == 1 && !Routed), "only the dense one-projection launch reads rates above 8");
    constexpr int bm = 16 * MT;
    const int size = 1 << p.window;
    extern __shared__ __align__(16) uint16_t table[];
    int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
    unsigned tiles = (unsigned(p.rows) + 63) / 64;
    int64_t k = int64_t(p.groups) * 16;
    int splits = gridDim.y;
    SliceBlock block{blockIdx.x, gridDim.x, blockIdx.y};
    if constexpr (Routed) {
        items = unsigned(__builtin_amdgcn_readfirstlane(p.prefix[p.experts]));
        if (splits > 1) {
            splits = __builtin_amdgcn_readfirstlane(
                tessera::rdna::routed_live_splits<P>(p, items, tiles, splits));
            block = slice_block(block.x, block.width, block.slice, gridDim.y, splits);
        }
    }
    if (!items) return;
    // Give each live M tile an adjacent range of blocks. Each block keeps its expert's LUT.
    auto range = tile_range(block.x, block.width, items);
    unsigned item = range.item;
    if (range.first >= tiles) return;
    const int parts = Dump ? 1 : p.parts;
    const unsigned part_shift = Dump ? 0u : unsigned(__ffs(parts) - 1);
    const unsigned slice = block.slice, shift = unsigned(__ffs(splits) - 1);
    const int per_slice = Dump ? 1 : (parts >> shift);
    int e = 0, begin = 0, end = p.routes;
    if constexpr (Dump) e = item;
    else if constexpr (Routed) {
        e = expert_for(p.prefix, p.experts, item);
        begin = p.offsets[e] + (item - p.prefix[e]) * bm;
        end = p.offsets[e + 1];
    } else begin = item * bm;
    const int available = end - begin;
    if constexpr (Routed) if (available <= 0) return;
    int physical = p.table_experts == 1 ? 0 : e;
    auto src = p.tables + int64_t(physical) * NT * size;
    for (int i = tid * 8; i < NT * size; i += 128 * 8)
        reinterpret_cast<uint4*>(table)[i / 8] = reinterpret_cast<const uint4*>(src)[i / 8];
    __syncthreads();
    const uint16_t* x[MT] = {};
    if constexpr (!Dump) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m && 16 * m >= available) continue;
            int pos = begin + min(16 * m + (lane & 15), available - 1);
            int row = Routed ? arow(p, pos, p.sorted[pos]) : pos;
            x[m] = p.x + row * k + (ColPerm ? 0 : 8 * (lane >> 4));
        }
    }
    // Keep one 16-byte activation live across the BM64 prefetch.
    constexpr int prefetched = MT == 4 ? 1 : MT;
    auto activation = [&](int m, int64_t col) {
        return __builtin_bit_cast(Half, *reinterpret_cast<const uint4*>(x[m] + col));
    };
    // A column-sorted slot reads each of its eight original columns.
    auto gather_activation = [&](int m, Vec<int32_t, 8> cols) {
        Half half;
        #pragma unroll
        for (int i = 0; i < 8; ++i) half[i] = x[m][cols[i]];
        return half;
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
                using Bits = std::conditional_t<(R > 8), WideBits, uint64_t>;
                using Col = std::conditional_t<ColPerm, Vec<int32_t, 8>, int64_t>;
                struct Group {
                    Bits bits[P];
                    Half a[prefetched];
                    Half history[P];
                    Col col;
                };
                auto act = [&](int m, const auto& col) {
                    if constexpr (ColPerm) return gather_activation(m, col);
                    else return activation(m, col);
                };
                auto load = [&](int step) {
                    Group g{};
                    if constexpr (ColPerm)
                        __builtin_memcpy(&g.col, __builtin_assume_aligned(
                            p.kperm + (int64_t(e) * p.groups + step) * 16 + 8 * (lane >> 4), 16), sizeof(g.col));
                    else
                        g.col = int64_t(p.kperm[int64_t(e) * p.groups + step]) * 16;
                    #pragma unroll
                    for (int proj = 0; proj < P; ++proj) {
                        if constexpr (R > 8)
                            g.bits[proj] = wide_wire_bits<R>(first + proj * stride + int64_t(step - s) * (32 * R), wave);
                        else
                            g.bits[proj] = wire_bits<R, MT == 1 && !Dump>(
                                first + proj * stride + int64_t(step - s) * (32 * R), wave);
                        auto seed = seeds + (int64_t(proj) * p.groups + step) * 64 + (lane >> 4) * 8;
                        if (((lane & 15) + 1) * R < p.window)
                            __builtin_memcpy(&g.history[proj], __builtin_assume_aligned(seed, 16), 16);
                    }
                    if constexpr (!Dump) {
                        #pragma unroll
                        for (int m = 0; m < prefetched; ++m) {
                            if (m && 16 * m >= available) continue;
                            g.a[m] = act(m, g.col);
                        }
                    }
                    return g;
                };
                auto consume = [&](const Group& g) {
                    Bf16Fragment b[P];
                    #pragma unroll
                    for (int proj = 0; proj < P; ++proj) {
                        Half bytes;
                        if constexpr (R > 8)
                            bytes = decode8_wide<R>(g.bits[proj], g.history[proj],
                                                    table + (NT == 1 ? 0 : proj * size), lane, p.window);
                        else
                            bytes = decode8<R>(g.bits[proj], g.history[proj],
                                               table + (NT == 1 ? 0 : proj * size), lane, p.window);
                        if constexpr (Dump) {
                            if (dump_n < p.rows) {
                                auto dest = p.dump + ((int64_t(e) * P + proj) * p.rows + dump_n) * k;
                                if constexpr (ColPerm) {
                                    #pragma unroll
                                    for (int i = 0; i < 8; ++i) dest[g.col[i]] = bytes[i];
                                } else {
                                    __builtin_memcpy(dest + g.col + 8 * (lane >> 4), &bytes, sizeof(bytes));
                                }
                            }
                        } else b[proj] = operand(bytes, lane);
                    }
                    if constexpr (!Dump) {
                        #pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            if (m && 16 * m >= available) continue;
                            auto a = operand(m < prefetched ? g.a[m] : act(m, g.col), lane);
                            #pragma unroll
                            for (int proj = 0; proj < P; ++proj)
                                acc[proj][m] = wmma_f32_bf16(a, b[proj], acc[proj][m]);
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
            // A rate this instantiation does not read stops the launch rather than skipping its slots.
            switch (r) {
                RDNA_RATE(1); RDNA_RATE(2); RDNA_RATE(3); RDNA_RATE(4);
                RDNA_RATE(5); RDNA_RATE(6); RDNA_RATE(7); RDNA_RATE(8);
                default:
                    if constexpr (Wide) {
                        switch (r) {
                            RDNA_RATE(9); RDNA_RATE(10); RDNA_RATE(11); RDNA_RATE(12); RDNA_RATE(13); RDNA_RATE(14);
                            default: __builtin_trap();
                        }
                    } else {
                        __builtin_trap();
                    }
            }
            #undef RDNA_RATE
            s = stop;
        }
        if constexpr (!Dump) {
            if (per_slice > 1) {
                // Combine canonical K-parts in a balanced binary FP32 pairwise tree via
                // coalesced 16-byte (float4) per-block carry slots. Every launched workgroup
                // uses its unique linear bid = blockIdx.y * gridDim.x + blockIdx.x so folded
                // surplus Y blocks never collide after slice_block collapse.
                const int ctid = (wave << 5) | lane;
                const int64_t grid_blocks = int64_t(gridDim.y) * gridDim.x;
                const int64_t bid = int64_t(blockIdx.y) * gridDim.x + blockIdx.x;
                constexpr int64_t slot_f4 = int64_t(P) * MT * 2 * launch_threads;
                unsigned carry_mask = unsigned(j);
                int lvl = 0;
                for (; carry_mask & 1u; ++lvl, carry_mask >>= 1) {
                    const int64_t slot_id = int64_t(lvl) * grid_blocks + bid;
                    const float4* saved = reinterpret_cast<const float4*>(p.carry) + slot_id * slot_f4 + ctid;
                    #pragma unroll
                    for (int proj = 0; proj < P; ++proj) {
                        float4 buf[MT * 2];
                        const int base = proj * MT * 2;
                        #pragma unroll
                        for (int idx = 0; idx < MT * 2; ++idx) buf[idx] = saved[(base + idx) * launch_threads];
                        #pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            const float4 v0 = buf[m * 2 + 0];
                            const float4 v1 = buf[m * 2 + 1];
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
                    const int64_t slot_id = int64_t(lvl) * grid_blocks + bid;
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
                    #pragma clang loop unroll(disable)
                    for (int i = 0; i < 8; ++i) {
                        int offset = 16 * m + Wmma::wmma_c_row(lane, i);
                        if (offset >= available) continue;
                        int pos = begin + offset;
                        if (splits > 1) {
                            #pragma unroll
                            for (int proj = 0; proj < P; ++proj)
                                p.partials[((int64_t(slice * P + proj) * p.routes + pos) * p.rows) + n] = acc[proj][m][i];
                        } else {
                            int row = Routed && P == 1 ? p.sorted[pos] : pos;
                            p.out[int64_t(row) * p.rows + n] = output<P>(p, acc[0][m][i], acc[P-1][m][i], e, pos, n);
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

// One wave decodes the 16 rows of the requested row's wave block for one original K group. The two
// lanes of that row scale their eight BF16 values and store them in original column order.
__global__ __launch_bounds__(gather_threads) void gather_rows_kernel(Params p, GatherArgs g) {
#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
    gather_rows(g, [&](int row, int orig, uint16_t* out, int lane) -> bool {
        tessera::rdna::GatherSlot s{};
        if (!tessera::rdna::gather_validate_slot(p.kperm, p.rate_offsets, p.expert_offsets, p.words, g.words_numel,
                                                 p.rows, p.groups, orig, 32, false, lane, s, g.rate_max)) return false;
        const int wave = (row >> 4) & 3;
        const auto* plane = reinterpret_cast<const uint32_t*>(p.words) + s.eo0
                            + int64_t(row >> 6) * s.total_rate * 32;
        const int16_t* seed = p.seeds + gather_seed(row, p.groups, s.slot) + 8 * (lane >> 4);
        auto decode = [&](auto tag) {
            constexpr int R = decltype(tag)::value;
            const uint32_t* first = plane + (s.p0 + wave * (8 * R) / 32) * 32 + lane;
            std::conditional_t<(R > 8), WideBits, uint64_t> bits;
            if constexpr (R > 8) bits = wide_wire_bits<R>(first, wave);
            else bits = wire_bits<R, false>(first, wave);
            Half history{};
            if (((lane & 15) + 1) * R < p.window)
                __builtin_memcpy(&history, __builtin_assume_aligned(seed, 16), 16);
            Half values;
            if constexpr (R > 8) values = decode8_wide<R>(bits, history, p.tables, lane, p.window);
            else values = decode8<R>(bits, history, p.tables, lane, p.window);
            if ((lane & 15) != (row & 15)) return;
            const float scale = p.w_scale[row];
            #pragma unroll
            for (int j = 0; j < 8; ++j) values[j] = round_bf16(__fmul_rn(widen(values[j]), scale));
            __builtin_memcpy(__builtin_assume_aligned(out + 16 * orig + 8 * (lane >> 4), 16), &values, 16);
        };
        #define RDNA_RATE(R) case R: decode(std::integral_constant<int, R>{}); break
        switch (s.rate) {
            RDNA_RATE(1); RDNA_RATE(2); RDNA_RATE(3); RDNA_RATE(4);
            RDNA_RATE(5); RDNA_RATE(6); RDNA_RATE(7); RDNA_RATE(8);
            RDNA_RATE(9); RDNA_RATE(10); RDNA_RATE(11); RDNA_RATE(12); RDNA_RATE(13); RDNA_RATE(14);
        }
        #undef RDNA_RATE
        return true;
    });
#endif
}

template<int P, int V>
__global__ void reduce_splits(Params p, int splits, unsigned chunks) {
#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
    if (p.prefix && splits > 1) {
        splits = __builtin_amdgcn_readfirstlane(
            tessera::rdna::routed_live_splits<P>(p, p.prefix[p.experts], (unsigned(p.rows) + 63) / 64, splits));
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
        for (int j = 0; j < V; ++j)
            result[j] = output<P>(p, acc[0][j], acc[P-1][j], e, pos, n + j);
        auto dest = p.out + int64_t(P == 2 ? pos : flat) * p.rows + n;
        __builtin_memcpy(__builtin_assume_aligned(dest, sizeof(result)), &result, sizeof(result));
    }
#endif
}

using Kernel = void (*)(Params, unsigned);

// Rates 9..14 (wide) exist only for the dense one-projection launch and its dump.
template<int P, int NT, int MT, bool Dump, bool ColPerm>
inline Kernel width_kernel(bool routed, bool wide) {
    if constexpr (P == 1) {
        if (wide) return routed ? nullptr : kernel<P, NT, MT, Dump, false, ColPerm, true>;
    }
    if (wide) return nullptr;
    if constexpr (Dump) return routed ? nullptr : kernel<P, NT, MT, true, false, ColPerm, false>;
    else return routed ? kernel<P, NT, MT, false, true, ColPerm, false> : kernel<P, NT, MT, false, false, ColPerm, false>;
}

template<int P, int NT, bool ColPerm>
inline Kernel tile_kernel(int mt, bool dump, bool routed, bool wide) {
    if (dump) return width_kernel<P, NT, 1, true, ColPerm>(routed, wide);
    if (mt == 1) return width_kernel<P, NT, 1, false, ColPerm>(routed, wide);
    if (mt == 2) return width_kernel<P, NT, 2, false, ColPerm>(routed, wide);
    if constexpr (P == 1) if (mt == 4) return width_kernel<P, NT, 4, false, ColPerm>(routed, wide);
    return nullptr;
}

template<bool ColPerm>
inline Kernel projection_kernel(int projections, int tables, int mt, bool dump, bool routed, bool wide) {
    if (projections == 1 && tables == 1) return tile_kernel<1, 1, ColPerm>(mt, dump, routed, wide);
    if (projections == 2 && tables == 1) return tile_kernel<2, 1, ColPerm>(mt, dump, routed, wide);
    if (projections == 2 && tables == 2) return tile_kernel<2, 2, ColPerm>(mt, dump, routed, wide);
    return nullptr;
}

// colperm: kperm holds 16 * groups original columns per expert. wide: a slot rate exceeds 8.
inline Kernel kernel_for(int projections, int tables, int mt, bool dump, bool routed, bool colperm = false,
                         bool wide = false) {
    return colperm ? projection_kernel<true>(projections, tables, mt, dump, routed, wide)
                   : projection_kernel<false>(projections, tables, mt, dump, routed, wide);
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

inline hipError_t launch(Params p, int projections, int tables, bool dump, hipStream_t stream,
                         LaunchShape shape, bool colperm = false, bool wide = false) {
    if (shape.tiles < 0) return hipErrorInvalidConfiguration;
    if (!shape.tiles) return hipSuccess;
    const int expected_parts = dump ? 1 : canonical_parts(p.rows, p.groups);
    if (!valid_producer_grid(shape.blocks, shape.splits) || !shape.items || shape.items > shape.blocks ||
        shape.parts != expected_parts ||
        !valid_canonical_parts(shape.parts, p.groups, shape.splits, dump))
        return hipErrorInvalidConfiguration;
    if (shape.splits > 1 && !p.partials) return hipErrorInvalidValue;
    const int carry_planes = dump ? 0 : carry_planes_folded(shape.parts, shape.splits, p.prefix != nullptr);
    if (carry_planes > 0 && (!p.carry || uintptr_t(p.carry) % alignof(float4) != 0))
        return hipErrorInvalidValue;
    int bytes = table_bytes(p.window, tables);
    p.split_capacity = shape.split_capacity;
    p.wgps = shape.wgps;
    p.lds_bytes = bytes;
    p.parts = shape.parts;
    auto entry = kernel_for(projections, tables, shape.mt, dump, p.prefix != nullptr, colperm, wide);
    if (!entry) return hipErrorInvalidValue;
    void* args[] = {&p, &shape.items};
    auto status = hipLaunchKernel(reinterpret_cast<const void*>(entry), dim3(shape.blocks, shape.splits),
                                  dim3(launch_threads), args, bytes, stream);
    if (status != hipSuccess || shape.splits == 1) return status;
    return projections == 1 ? launch_reducer<1>(p, shape, stream) : launch_reducer<2>(p, shape, stream);
}

using tessera::rdna::sum_routes;
}  // namespace tessera::rdna::regdirect_bf16

#ifndef TESSERA_RDNA_STANDALONE
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPException.h>
#include <c10/hip/HIPStream.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

namespace {
using namespace tessera::rdna::regdirect_bf16;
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
    int wgps = 0, cu_lds = 0;
    bool gfx11 = false;
    std::unordered_map<Kernel, int> alu;
};

LaunchShape plan(const Params& p, int device, int projections, int tables, int bm, bool dump, bool colperm,
                 bool wide) {
    thread_local std::unordered_map<int, DeviceLimits> cache;
    auto& limits = cache[device];
    if (!limits.wgps) {
        hipDeviceProp_t props{};
        C10_HIP_CHECK(hipGetDeviceProperties(&props, device));
        TORCH_CHECK(props.warpSize == 32, "RDNA requires wave32");
        limits.wgps = props.multiProcessorCount;
        limits.cu_lds = props.sharedMemPerBlock;
        limits.gfx11 = is_gfx1151(props.gcnArchName);
    }
    int mt = m_tiles(p.routes, projections, bm, dump);
    auto entry = kernel_for(projections, tables, mt, dump, p.prefix != nullptr, colperm, wide);
    TORCH_CHECK(entry, "invalid RDNA projection or table count");
    auto& alu = limits.alu[entry];
    if (!alu) C10_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&alu, entry, launch_threads, 0));
    int bytes = table_bytes(p.window, tables);
    int workgroups = resident_workgroups(alu, limits.wgps, limits.cu_lds, p.window, tables);
    TORCH_CHECK(workgroups > 0, "RDNA kernel has zero resident workgroups");
    return launch_shape(p.rows, p.routes, p.experts, projections, p.groups, bm, dump,
                        workgroups, limits.wgps, bytes, limits.gfx11);
}

void run(const Tensors& wire, const Tensors& inputs, const Tensors& routing, at::Tensor out,
         int rows, int window, int top_k, int a_mode, float limit, int routed_bm, int rate_max) {
    TORCH_CHECK(out.is_cuda() && out.is_contiguous(), "RDNA requires contiguous ROCm output");
    TORCH_CHECK(!out.is_neg(), "RDNA output must not be a lazy negative view");
    const c10::DeviceGuard guard(out.device());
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
    TORCH_CHECK(rate_max >= 1 && rate_max <= (routing.empty() && proj == 1 && e == 1 ? 14 : 8),
                "RDNA BF16 rate_max ", rate_max, ": only the dense one-projection launch reads rates 9..14");
    TORCH_CHECK((tables.size(0) == 1 || tables.size(0) == e) && tables.size(2) == (1 << window),
                "invalid RDNA table shape");
    TORCH_CHECK(tables.size(1) == 1 || tables.size(1) == proj, "invalid RDNA table projection count");
    Params p{};
    p.words = wire[0].mutable_data_ptr<int32_t>(); p.seeds = seeds.mutable_data_ptr<int16_t>();
    p.kperm = kperm.mutable_data_ptr<int32_t>(); p.rate_offsets = wire[3].mutable_data_ptr<int32_t>();
    p.expert_offsets = wire[4].mutable_data_ptr<int64_t>(); p.tables = reinterpret_cast<const uint16_t*>(tables.mutable_data_ptr<at::BFloat16>());
    p.experts = e; p.table_experts = tables.size(0); p.groups = groups; p.rows = rows; p.window = window;
    p.top_k = top_k; p.a_row_mode = a_mode; p.limit = limit;
    at::Tensor x, partials, carry;
    bool dump = inputs.empty();
    if (dump) {
        TORCH_CHECK(out.sizes() == at::IntArrayRef({e, proj, rows, 16LL * groups}), "invalid RDNA DUMP shape");
        p.dump = reinterpret_cast<uint16_t*>(out.mutable_data_ptr<at::BFloat16>());
    } else {
        TORCH_CHECK(inputs.size() == 2 && out.dim() == 2 && out.size(1) == rows && out.size(0) <= INT32_MAX &&
                    top_k > 0 && out.size(0) % top_k == 0 && a_mode >= 0 && a_mode <= 2, "invalid RDNA routes");
        p.routes = out.size(0);
        int a_rows = a_mode == 0 ? p.routes / top_k : p.routes;
        TORCH_CHECK(inputs[0].sizes() == at::IntArrayRef({a_rows, 16LL * groups}) &&
                    inputs[1].sizes() == at::IntArrayRef({e, proj, rows}), "invalid RDNA activation or scale shape");
        x = aligned(inputs[0], 16);
        p.x = reinterpret_cast<const uint16_t*>(x.mutable_data_ptr<at::BFloat16>());
        p.w_scale = inputs[1].mutable_data_ptr<float>();
        p.out = reinterpret_cast<uint16_t*>(out.mutable_data_ptr<at::BFloat16>());
        if (routing.empty()) {
            TORCH_CHECK(e == 1 && top_k == 1, "dense RDNA needs one expert and one route per token");
        } else {
            TORCH_CHECK((routing.size() == 3 || routing.size() == 4) && routing[0].numel() == int64_t(e) + 1 &&
                        routing[1].numel() == p.routes && routing[2].numel() == int64_t(e) + 1, "invalid RDNA route index");
            TORCH_CHECK(routed_bm == 16 || routed_bm == 32 || (proj == 1 && routed_bm == 64),
                        "routed_bm requires 16 or 32 rows for gate/up, or 16, 32 or 64 for down");
            p.offsets = routing[0].mutable_data_ptr<int32_t>(); p.sorted = routing[1].mutable_data_ptr<int32_t>();
            p.prefix = routing[2].mutable_data_ptr<int32_t>();
            if (routing.size() == 4) {
                TORCH_CHECK(proj == 1 && routing[3].numel() == p.routes, "invalid RDNA down route weights");
                p.route_weight = routing[3].mutable_data_ptr<float>();
            }
        }
    }
    const bool wide = rate_max > 8;
    auto shape = plan(p, out.device().index(), proj, tables.size(1), routing.empty() ? 0 : routed_bm, dump, colperm, wide);
    TORCH_CHECK(!shape.tiles || shape.items <= hip_max_x,
                "RDNA launch requires ", shape.items, " items, exceeding the ", hip_max_x,
                "-block HIP X-grid limit for ", launch_threads, "-thread blocks");
    TORCH_CHECK(!shape.tiles || valid_producer_grid(shape.blocks, shape.splits),
                "RDNA launch produced invalid grid blocks=", shape.blocks, " splits=", shape.splits);
    const int expected_parts = dump ? 1 : canonical_parts(rows, groups);
    TORCH_CHECK(!shape.tiles || (shape.parts == expected_parts &&
                                 valid_canonical_parts(shape.parts, groups, shape.splits, dump)),
                "RDNA launch produced invalid canonical parts=", shape.parts,
                " expected=", expected_parts, " splits=", shape.splits);
    if (shape.tiles && shape.splits > 1) {
        partials = at::empty({shape.splits, proj, p.routes, rows}, out.options().dtype(at::kFloat));
        p.partials = partials.mutable_data_ptr<float>();
    }
    const int carry_planes = (!shape.tiles || dump)
        ? 0 : carry_planes_folded(shape.parts, shape.splits, p.prefix != nullptr);
    if (carry_planes > 0) {
        const int64_t carry_elems = int64_t(carry_planes) * shape.blocks * proj * shape.mt * 8 * launch_threads;
        carry = at::empty({carry_elems}, out.options().dtype(at::kFloat));
        p.carry = carry.mutable_data_ptr<float>();
    }
    C10_HIP_CHECK(launch(p, proj, tables.size(1), dump, c10::hip::getCurrentHIPStream(), shape, colperm, wide));
}

// Read rows of a dense E = P = 1 stack with its own planes: no decoded copy and no extra bytes.
void gather(const Tensors& wire, const at::Tensor& scales, const at::Tensor& ids, at::Tensor out, int rows, int window,
            int rate_max) {
    const c10::DeviceGuard guard(out.device());
    Params p{};
    GatherArgs g{};
    const auto stream = c10::hip::getCurrentHIPStream();
    tessera::rdna::gather_window(p, g, wire, scales, ids, out, rows, window, at::kBFloat16, stream, rate_max);
    C10_HIP_CHECK(gather_launch(gather_rows_kernel, p, g, stream));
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
          pybind11::arg("a_mode"), pybind11::arg("limit"), pybind11::arg("routed_bm") = 16,
          pybind11::arg("rate_max") = 8);
    m.def("reduce", &reduce);
    m.def("gather", &gather, pybind11::arg("wire"), pybind11::arg("scales"), pybind11::arg("ids"),
          pybind11::arg("out"), pybind11::arg("rows"), pybind11::arg("window"), pybind11::arg("rate_max") = 8);
    tessera::rdna::def_route_pack(m);
}
#endif
