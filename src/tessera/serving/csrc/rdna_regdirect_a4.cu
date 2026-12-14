// Wave32 E2M1 weights with packed E2M1 or BF16 inputs. Each wave decodes 16 output rows into its WMMA B operand.
#include "rdna_regdirect_a4.cuh"
#include "rdna_quant.cuh"

#include <type_traits>
#include <unordered_map>

#if !defined(__HIP_PLATFORM_AMD__) || (defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1201__))
#error "RDNA register-direct needs AMD HIP on gfx1151 or gfx1201"
#endif

namespace tessera::rdna::a4 {

using tessera::rdna::gather_launch;
using tessera::rdna::gather_rows;

// gfx12 converts E4M3FN to FP32 in one instruction; FP32 to FP16 is exact for every finite E4M3FN byte.
__device__ __forceinline__ uint16_t e4m3fn_scale_to_fp16_bits(uint8_t b) {
#if defined(TESSERA_RDNA_GFX12)
    return __builtin_bit_cast(uint16_t, _Float16(__builtin_amdgcn_cvt_f32_fp8(int(b), 0)));
#else
    return e4m3fn_to_fp16_bits(b);
#endif
}

struct Params {
    const int32_t *words, *kperm, *rate_offsets;
    const int64_t* expert_offsets;
    const int16_t* seeds;
    const uint8_t *tables, *a_scale, *scale_plane, *scale_lut;
    union { const uint8_t* x; const uint16_t* x_bf16; };
    const int32_t* table_index = nullptr;
    const float* weight_global;
    union { const float* route_weight; float output_global; };
    const int32_t *offsets, *sorted, *prefix;
    union { uint8_t* dump; uint8_t* out_scales; int* inverse; };
    union { uint16_t* out; uint8_t* out_codes; };
    int64_t out_stride;  // elements between BF16 output rows (0: rows); a role writes its columns of a wider output
    int experts, table_experts, rows, groups, window, routes, top_k, a_row_mode;
    float limit, input_global;
    int split_capacity, wgps, lds_bytes, parts;
    int seed_tiles = 1;
    int scale_shift = 0;
    bool bf16_act = false;
    bool identity_table = false;
    float* partials;
    float* carry;
};

struct QuantOutput {
    uint8_t *codes, *scales;
    float global;
};

template<class Args>
__device__ __forceinline__ QuantOutput quant_output(const Args& p) {
    return {p.out_codes, p.out_scales, p.output_global};
}

struct TokenOutput {
    uint16_t* out;
    const uint16_t* shared;
    int* inverse;
};

template<int P> struct Ratios {
    float values[P];
    template<class Args>
    __device__ Ratios(const Args& p, int e, bool apply = true) {
        if (!apply) return;
        #pragma unroll
        for (int proj = 0; proj < P; ++proj)
            values[proj] = __fdiv_rn(p.weight_global[int64_t(e) * P + proj], p.input_global);
    }
};

template<int P, bool Dense = false, class Args>
__device__ __forceinline__ uint16_t output(const Args& p, float gate, float up, const Ratios<P>& scale, int pos) {
    float y = __fmul_rn(gate, scale.values[0]);
    if constexpr (P == 2) {
        y = swiglu_bf16(round_bf16(y), round_bf16(__fmul_rn(up, scale.values[1])), p.limit);
    } else if constexpr (!Dense) {
        if (p.route_weight) y = __fmul_rn(y, p.route_weight[pos]);
    }
    return round_bf16(y);
}

#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
using tessera::rdna::tree_reduce_slices;

// The first explicit kernel argument is Params. Read it from the AMD constant
// kernarg segment at each phase. The tied scalar operand prevents LLVM from
// hoisting every phase's pointers into SGPRs for the whole persistent loop.
using KernargParams = const Params __attribute__((address_space(4)));
__device__ __forceinline__ KernargParams* phase_args() {
    uintptr_t address = reinterpret_cast<uintptr_t>(__builtin_amdgcn_kernarg_segment_ptr());
    asm volatile("" : "+s"(address));
    return reinterpret_cast<KernargParams*>(address);
}

using Quad = Vec<uint32_t, 4>;

// A producer lane owns one column. A vector reducer lane owns four.
template<int V>
__device__ __forceinline__ void write_quant(QuantOutput out, int64_t at, Vec<uint16_t, V> bits) {
    static_assert(V == 1 || V == 4);
    float peak = fabsf(widen(bits[0]));
    #pragma unroll
    for (int j = 1; j < V; ++j) peak = nan_ignoring_max(peak, fabsf(widen(bits[j])));
    uint8_t sb = group16_scale_byte(wave_fmax_f32<16 / V>(peak), out.global);
    if (!(at & 15)) out.scales[at / 16] = sb;
    uint16_t packed = 0;
    #pragma unroll
    for (int j = 0; j < V; ++j) packed |= uint16_t(group16_code(widen(bits[j]), sb, out.global)) << (4*j);
    if constexpr (V == 1) {
        int neighbor = __shfl_xor(int(packed), 1, 16);
        if (!(at & 1)) out.codes[at / 2] = packed | (neighbor << 4);
    } else {
        __builtin_memcpy(out.codes + at / 2, &packed, sizeof(packed));
    }
}

template<bool Stream>
__device__ __forceinline__ Quad load_words(const uint32_t* src) {
    auto words = static_cast<const Quad*>(__builtin_assume_aligned(src, sizeof(Quad)));
#if defined(TESSERA_RDNA_GFX12)
    if constexpr (Stream) return __builtin_nontemporal_load(words);
#endif
    Quad value;
    __builtin_memcpy(&value, words, sizeof(value));
    return value;
}

// lookup masks the aligned state, so the last raw word supplies all required history.
template<int P, class Args>
__device__ __forceinline__ void load_history(Quad (&before)[P], const Args& weights, ReadPosition pos,
                                            const uint32_t* first, int64_t stride, int r, int quartet,
                                            int e, int tile, int step) {
    if (r == 8 && weights.identity_table) return;
    if (pos.use_seed) {
        if (tile == 0 || weights.seed_tiles > 1) {
            const int64_t at = int64_t(e) * weights.seed_tiles + tile;
            #pragma unroll
            for (int proj = 0; proj < P; ++proj) {
                const int64_t slot = (at * P + proj) * weights.groups + step;
                Vec<uint16_t, 4> incoming;
                __builtin_memcpy(&incoming, __builtin_assume_aligned(weights.seeds + slot * 16 + 4 * quartet, 8),
                                 sizeof(incoming));
                before[proj] = __builtin_convertvector(incoming, Quad);
            }
        } else {
            #pragma unroll
            for (int proj = 0; proj < P; ++proj)
                before[proj] = load_words<false>(first + proj * stride - P * stride + 16 * (r - 1) + 4 * quartet);
        }
    } else if (pos.need_before) {
        #pragma unroll
        for (int proj = 0; proj < P; ++proj)
            before[proj] = load_words<false>(first + proj * stride + pos.word - 16);
    }
}

template<int L>
__device__ __forceinline__ uint32_t lookup(Quad words, Quad before, int shift, const uint8_t* table) {
    uint32_t pairs = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t state = __builtin_amdgcn_alignbit(before[j], words[j], shift);
        pairs |= uint32_t(table[state & ((1u << L) - 1)]) << (8*j);
    }
    return pairs;
}

// The K-loop runs with every lane active. Each lane reads the table bytes of the even
// (quad permutation [0,0,2,2]) and odd ([1,1,3,3]) lane of its pair in one VALU each.
template<bool Odd> __device__ __forceinline__ uint32_t pair_lane(uint32_t bytes) {
    return __builtin_amdgcn_mov_dpp(int(bytes), Odd ? 0xf5 : 0xa0, 15, 15, false);
}

template<bool Bf16Act>
using Fragment = std::conditional_t<Bf16Act, Bf16Fragment, Fp16Fragment>;

template<bool Bf16Act = false>
__device__ __forceinline__ Fragment<Bf16Act> operand(Fp16Pairs pairs, uint16_t scale_bits, int lane) {
    auto local = __builtin_bit_cast(Vec<_Float16, 8>, pairs) * __builtin_bit_cast(_Float16, scale_bits);
    auto words = __builtin_bit_cast(Quad, local);
    if constexpr (Bf16Act) {
        // Each finite E2M1 times UE4M3 product fits exactly in both FP16 and BF16.
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            auto f0 = __builtin_bit_cast(uint32_t, float(local[2*j]));
            auto f1 = __builtin_bit_cast(uint32_t, float(local[2*j+1]));
            words[j] = __builtin_amdgcn_perm(f1, f0, 0x07060302u);
        }
    }
#if defined(TESSERA_RDNA_GFX12)
    return __builtin_bit_cast(Fragment<Bf16Act>, words);
#else
    Vec<uint32_t, 8> all;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int base = 4 * (j / 2) + j % 2;
        uint32_t other = __shfl_xor(words[j], 16, 32);
        all[base] = lane < 16 ? words[j] : other;
        all[base + 2] = lane < 16 ? other : words[j];
    }
    return __builtin_bit_cast(Fragment<Bf16Act>, all);
#endif
}

__device__ __forceinline__ Fp16Fragment activation_operand(uint64_t bytes, uint16_t scale_bits, int lane) {
    return operand(activation_fp16_pairs(bytes, lane >> 4), scale_bits, lane);
}

__device__ __forceinline__ Bf16Fragment bf16_activation_operand(const uint16_t* src, int lane) {
    const auto words = __builtin_bit_cast(Quad, *reinterpret_cast<const uint4*>(src + 8 * (lane >> 4)));
    const bool hi = lane >= 16;
#if defined(TESSERA_RDNA_GFX12)
    Quad result;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        auto peer = __shfl_xor(hi ? words[i] : words[i + 2], 16, 32);
        result[i] = hi ? peer : words[i];
        result[i + 2] = hi ? words[i + 2] : peer;
    }
#else
    Vec<uint32_t, 8> result;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        auto peer = __shfl_xor(words[i], 16, 32);
        result[i] = hi ? peer : words[i];
        result[i + 4] = hi ? words[i] : peer;
    }
#endif
    return __builtin_bit_cast(Bf16Fragment, result);
}

template<bool Bf16Act>
__device__ __forceinline__ F32Fragment mma(Fragment<Bf16Act> a, Fragment<Bf16Act> b, F32Fragment acc) {
    if constexpr (Bf16Act) return wmma_f32_bf16(a, b, acc);
    else return wmma_f32_fp16(a, b, acc);
}
#endif

// One wave owns one (token, sorted K group). Lane q < 4 reads K quartet q of the requested row's
// pair at the K-loop's O(1) read position and stores four BF16 values in original column order.
// Each value is E2M1 times (UE4M3 scale times weight_global), the order scales_from_lut uses.
template<int L>
__global__ __launch_bounds__(gather_threads) void gather_rows_kernel(Params p, GatherArgs g) {
#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
    gather_rows(g, [&](int row, int slot, uint16_t* out, int lane) -> bool {
        tessera::rdna::GatherSlot s{};
        if (!tessera::rdna::gather_slot(p.kperm, p.rate_offsets, p.expert_offsets, p.words, g.words_numel,
                                        p.rows, p.groups, slot, 16, true, s)) return false;
        if (lane >= 4) return true;
        const int pair = (row & 63) >> 1, odd = row & 1;
        const auto* first = reinterpret_cast<const uint32_t*>(p.words) + s.eo0
                            + (int64_t(row >> 6) * s.total_rate + s.p0) * 16;
        const ReadPosition pos = run_position<L>(s.rate, pair, lane);
        const int scale_groups = p.groups >> p.scale_shift;
        const int64_t at = int64_t(row >> 6) * scale_groups + (s.orig >> p.scale_shift);
        Quad words = load_words<false>(first + pos.word), before[1]{};
        load_history(before, p, pos, first, int64_t(s.total_rate) * 16, s.rate, lane, 0, row >> 6, slot);
        const uint32_t codes = lookup<L>(words, before[0], pos.shift, p.tables) >> (odd ? 0 : 4);
        const int index = (p.scale_plane[at * 32 + pair] >> (odd ? 0 : 4)) & 15;
        const float scale = __fmul_rn(e4m3fn_byte_to_f32(p.scale_lut[index]), p.weight_global[0]);
        Vec<uint16_t, 4> values;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            values[j] = round_bf16(__fmul_rn(e4m3fn_byte_to_f32(e2m1_to_e4m3fn_byte((codes >> (8 * j)) & 15)), scale));
        __builtin_memcpy(__builtin_assume_aligned(out + 16 * s.orig + 4 * lane, 8), &values, 8);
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

// The two BF16 operations retain their projection counts in the kernel ABI.
enum Operation { Down = 1, GateUp, GateQuant, DownPartials };

constexpr int projection_count(int op) { return op == GateUp || op == GateQuant ? 2 : 1; }

// Single-source tile body shared by kernel and dense_kernel without a device-call CGSCC boundary
// between decode and WMMA. Uses a plain
// block (not do/while) so the canonical-part carry branch continues the enclosing loop directly.
#define TESSERA_RDNA_A4_TILE_BODY(DENSE) \
    { \
            int dump_n = 0; \
            if constexpr (Dump) dump_n = tile * 64 + wave * 16 + (lane & 15); \
            const auto& weights = *phase_args(); \
            const int* prefix = weights.rate_offsets + int64_t(e) * (weights.groups + 1); \
            const int64_t stride = int64_t(prefix[weights.groups]) * 16; \
            const auto* plane = reinterpret_cast<const uint32_t*>(weights.words) + weights.expert_offsets[e] + tile * P * stride; \
            const int scale_groups = weights.groups >> weights.scale_shift; \
            const int64_t scale_tile = (int64_t(e) * tiles + tile) * P * scale_groups; \
            const int pair = wave * 8 + ((lane & 15) >> 1); \
            const int parity = lane & 1, quartet = 2 * parity + (lane >> 4); \
            const int part = int(slice) * per_slice + j; \
            const int first_group = Dump ? 0 : int((uint64_t(weights.groups) * part) >> part_shift); \
            const int last_group = Dump ? weights.groups : int((uint64_t(weights.groups) * (part + 1)) >> part_shift); \
            F32Fragment acc[P][MT] = {}; \
            int s = first_group, last = last_group; \
            while (s < last) { \
                int r = prefix[s + 1] - prefix[s], stop = run_end(prefix, s, last, r); \
                const uint32_t* first = plane + int64_t(prefix[s]) * 16; \
                ReadPosition pos = run_position<L>(r, pair, quartet); \
                const bool skip_hist = (r == 8 && weights.identity_table); \
                const bool use_tile_seed = (tile == 0 || weights.seed_tiles > 1); \
                const bool read_seeds = !skip_hist && pos.use_seed && use_tile_seed; \
                const bool read_prev = !skip_hist && (pos.use_seed ? !use_tile_seed : pos.need_before); \
                const int64_t prev_off = (pos.use_seed && !use_tile_seed) \
                    ? (int64_t(16 * (r - 1)) - P * stride) \
                    : ((pos.need_before && !pos.use_seed) ? int64_t(-16) : int64_t(0)); \
                const int64_t seed_base = int64_t(e) * weights.seed_tiles + (weights.seed_tiles > 1 ? int64_t(tile) : int64_t(0)); \
                for (int step = s; step < stop; ++step, first += 16 * r) { \
                    int original = weights.kperm[int64_t(e) * weights.groups + step]; \
                    Quad words[P], before[P]{}; \
                    uint8_t scale_index[P]; \
                    _Pragma("unroll") \
                    for (int proj = 0; proj < P; ++proj) { \
                        const uint32_t* src = first + proj * stride + pos.word; \
                        const int64_t slot = scale_tile + int64_t(proj) * scale_groups + (original >> weights.scale_shift); \
                        words[proj] = load_words<MT == 1 && !Dump>(src); \
                        if constexpr (!Dump) scale_index[proj] = weights.scale_plane[slot * 32 + pair]; \
                    } \
                    if (read_seeds) { \
                        _Pragma("unroll") \
                        for (int proj = 0; proj < P; ++proj) { \
                            const int64_t slot = (seed_base * P + proj) * weights.groups + step; \
                            Vec<uint16_t, 4> incoming; \
                            __builtin_memcpy(&incoming, __builtin_assume_aligned(weights.seeds + slot * 16 + 4 * quartet, 8), sizeof(incoming)); \
                            before[proj] = __builtin_convertvector(incoming, Quad); \
                        } \
                    } else if (read_prev) { \
                        _Pragma("unroll") \
                        for (int proj = 0; proj < P; ++proj) \
                            before[proj] = load_words<false>(first + proj * stride + pos.word + prev_off); \
                    } \
                    auto activation = [&](int m) { \
                        int64_t index = int64_t(a_rows[m]) * weights.groups + original; \
                        if constexpr (Bf16Act) { \
                            return bf16_activation_operand(weights.x_bf16 + index * 16, lane); \
                        } else { \
                            uint64_t bytes; \
                            __builtin_memcpy(&bytes, __builtin_assume_aligned(weights.x + 8 * index, 8), 8); \
                            uint8_t sb = weights.a_scale[index]; \
                            uint16_t scale = use_scale_table ? scale_table[sb] : e4m3fn_scale_to_fp16_bits(sb); \
                            return activation_operand(bytes, scale, lane); \
                        } \
                    }; \
                    constexpr bool stream_acts = !Dump && P == 2 && MT == 4; \
                    Fragment<Bf16Act> acts[MT], bs[P]; \
                    if constexpr (!Dump && P == 2 && !stream_acts) { \
                        _Pragma("unroll") \
                        for (int m = 0; m < MT; ++m) acts[m] = activation(m); \
                    } \
                    _Pragma("unroll") \
                    for (int proj = 0; proj < P; ++proj) { \
                        uint32_t mine = lookup<L>(words[proj], before[proj], pos.shift, table + (NT == 1 ? 0 : proj * size)); \
                        if constexpr (Dump) { \
                            const int64_t k = int64_t(weights.groups) * 16; \
                            if (dump_n < weights.rows) { \
                                auto* out = weights.dump + ((int64_t(e) * P + proj) * weights.rows + (dump_n & ~1)) * k \
                                            + int64_t(original) * 16 + quartet * 4; \
                                uint32_t hi = (mine >> 4) & 0x0f0f0f0f, lo = mine & 0x0f0f0f0f; \
                                __builtin_memcpy(out, &hi, 4); \
                                __builtin_memcpy(out + k, &lo, 4); \
                            } \
                        } else { \
                            int si = (scale_index[proj] >> (parity ? 0 : 4)) & 15; \
                            auto sb = __shfl(int(lut[proj]), si, 16); \
                            auto b = operand<Bf16Act>(weight_fp16_pairs(pair_lane<false>(mine), pair_lane<true>(mine), parity), sb, lane); \
                            if constexpr (stream_acts) bs[proj] = b; \
                            else { \
                                _Pragma("unroll") \
                                for (int m = 0; m < MT; ++m) { \
                                    if (P == 1 && m && 16 * m >= available) continue; \
                                    auto a = P == 2 ? acts[m] : activation(m); \
                                    acc[proj][m] = mma<Bf16Act>(a, b, acc[proj][m]); \
                                } \
                            } \
                        } \
                    } \
                    if constexpr (stream_acts) { \
                        _Pragma("unroll") \
                        for (int m = 0; m < MT; ++m) { \
                            auto a = activation(m); \
                            acc[0][m] = mma<Bf16Act>(a, bs[0], acc[0][m]); \
                            acc[1][m] = mma<Bf16Act>(a, bs[1], acc[1][m]); \
                        } \
                    } \
                } \
                s = stop; \
            } \
            if constexpr (!Dump) { \
                if (per_slice > 1) { \
                    const auto& carry_args = *phase_args(); \
                    const int ctid = (wave << 5) | lane; \
                    uint32_t bx_carry = blockIdx.x; \
                    asm volatile("" : "+s"(bx_carry)); \
                    const int64_t grid_blocks = int64_t(gridDim.y) * gridDim.x; \
                    const int64_t bid = int64_t(blockIdx.y) * gridDim.x + bx_carry; \
                    constexpr int64_t slot_f4 = int64_t(P) * MT * 2 * launch_threads; \
                    unsigned carry_mask = unsigned(j); \
                    int lvl = 0; \
                    for (; carry_mask & 1u; ++lvl, carry_mask >>= 1) { \
                        const int64_t slot_id = int64_t(lvl) * grid_blocks + bid; \
                        const float4* saved = reinterpret_cast<const float4*>(carry_args.carry) + slot_id * slot_f4 + ctid; \
                        _Pragma("unroll") \
                        for (int proj = 0; proj < P; ++proj) { \
                            float4 buf[MT * 2]; \
                            const int base = proj * MT * 2; \
                            _Pragma("unroll") \
                            for (int idx = 0; idx < MT * 2; ++idx) buf[idx] = saved[(base + idx) * launch_threads]; \
                            _Pragma("unroll") \
                            for (int m = 0; m < MT; ++m) { \
                                const float4 v0 = buf[m * 2 + 0]; \
                                const float4 v1 = buf[m * 2 + 1]; \
                                acc[proj][m][0] = __fadd_rn(v0.x, acc[proj][m][0]); \
                                acc[proj][m][1] = __fadd_rn(v0.y, acc[proj][m][1]); \
                                acc[proj][m][2] = __fadd_rn(v0.z, acc[proj][m][2]); \
                                acc[proj][m][3] = __fadd_rn(v0.w, acc[proj][m][3]); \
                                acc[proj][m][4] = __fadd_rn(v1.x, acc[proj][m][4]); \
                                acc[proj][m][5] = __fadd_rn(v1.y, acc[proj][m][5]); \
                                acc[proj][m][6] = __fadd_rn(v1.z, acc[proj][m][6]); \
                                acc[proj][m][7] = __fadd_rn(v1.w, acc[proj][m][7]); \
                            } \
                        } \
                    } \
                    if (j + 1 < per_slice) { \
                        const int64_t slot_id = int64_t(lvl) * grid_blocks + bid; \
                        float4* dst = reinterpret_cast<float4*>(carry_args.carry) + slot_id * slot_f4 + ctid; \
                        _Pragma("unroll") \
                        for (int proj = 0; proj < P; ++proj) { \
                            _Pragma("unroll") \
                            for (int m = 0; m < MT; ++m) { \
                                const int off = (proj * MT + m) * 2 * launch_threads; \
                                dst[off] = make_float4(acc[proj][m][0], acc[proj][m][1], \
                                                       acc[proj][m][2], acc[proj][m][3]); \
                                dst[off + launch_threads] = make_float4(acc[proj][m][4], acc[proj][m][5], \
                                                                        acc[proj][m][6], acc[proj][m][7]); \
                            } \
                        } \
                        ++j; \
                        continue; \
                    } \
                } \
                const int n = tile * 64 + wave * 16 + (lane & 15); \
                if (n < setup.rows) { \
                    const auto& out = *phase_args(); \
                    _Pragma("unroll") \
                    for (int m = 0; m < MT; ++m) { \
                        _Pragma("clang loop unroll(disable)") \
                        for (int i = 0; i < 8; ++i) { \
                            int offset = 16 * m + Wmma::wmma_c_row(lane, i); \
                            if (offset >= available) continue; \
                            int pos = begin + offset; \
                            if (Op == DownPartials || splits > 1) { \
                                _Pragma("unroll") \
                                for (int proj = 0; proj < P; ++proj) \
                                    out.partials[((int64_t(slice * P + proj) * out.routes + pos) * out.rows) + n] = acc[proj][m][i]; \
                            } else if constexpr (Op == GateQuant) { \
                                Vec<uint16_t, 1> bits{output<2>(out, acc[0][m][i], acc[1][m][i], scale, pos)}; \
                                write_quant<1>(quant_output(out), int64_t(pos) * out.rows + n, bits); \
                            } else { \
                                int row = !(DENSE) && P == 1 && out.sorted ? out.sorted[pos] : pos; \
                                out.out[row * out.out_stride + n] = output<P, (DENSE)>(out, acc[0][m][i], acc[P-1][m][i], scale, pos); \
                            } \
                        } \
                    } \
                } \
            } \
    }

template<int L, int Op, int NT, int MT, bool Dump, bool Bf16Act = false>
__global__ __launch_bounds__(128) void kernel(Params launch, unsigned items) {
#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
    constexpr int P = projection_count(Op);
    static_assert(!Dump || Op == Down || Op == GateUp);
    static_assert(!Bf16Act || (!Dump && Op != GateQuant));
    constexpr int size = 1 << L, bm = 16 * MT;
    extern __shared__ __align__(16) uint8_t table[];
    int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
    unsigned tiles = (unsigned(launch.rows) + 63) / 64;
    int splits = gridDim.y;
    if constexpr (!Dump) if (launch.prefix) {
        items = unsigned(__builtin_amdgcn_readfirstlane(launch.prefix[launch.experts]));
        if (splits > 1)
            splits = __builtin_amdgcn_readfirstlane(
                tessera::rdna::routed_live_splits<P>(launch, items, tiles, splits));
    }
    const unsigned shift = unsigned(__ffs(splits) - 1), slice = blockIdx.y & (splits - 1);
    auto range = work_range(blockIdx.x, gridDim.x, blockIdx.y, gridDim.y, splits, tiles);
    if (range.item >= items) return;
    const int parts = Dump ? 1 : launch.parts;
    const unsigned part_shift = Dump ? 0u : unsigned(__ffs(parts) - 1);
    const int per_slice = Dump ? 1 : (parts >> shift);
    auto* scale_table = reinterpret_cast<uint16_t*>(table + NT * size);
    constexpr bool use_scale_table = has_scale_table(L, NT, MT, Dump, Bf16Act);
    if constexpr (use_scale_table) {
        scale_table[tid] = e4m3fn_to_fp16_bits(tid);
        scale_table[tid + 128] = e4m3fn_to_fp16_bits(tid + 128);
    }
    int loaded_expert = -1;
    while (range.item < items) {
        const auto& setup = *phase_args();
        int e = 0, begin = range.item * bm, end = setup.routes;
        if constexpr (Dump) e = range.item;
        else if (setup.prefix) {
            e = expert_for(setup.prefix, setup.experts, range.item);
            begin = setup.offsets[e] + (range.item - setup.prefix[e]) * bm;
            end = setup.offsets[e + 1];
        }
        int physical_expert = setup.table_index ? setup.table_index[e] : (setup.table_experts == 1 ? 0 : e);
        if (unsigned(physical_expert) >= unsigned(setup.table_experts)) __builtin_trap();
        if (physical_expert != loaded_expert) {
            if (loaded_expert >= 0) __syncthreads();
            auto src = setup.tables + int64_t(physical_expert) * NT * size;
            for (int i = tid * 16; i < NT * size; i += 128 * 16)
                __builtin_memcpy(__builtin_assume_aligned(table + i, 16), __builtin_assume_aligned(src + i, 16), 16);
            __syncthreads();
            loaded_expert = physical_expert;
        }
        const Ratios<P> scale(setup, e, !Dump && Op != DownPartials && splits == 1);
        uint16_t lut[P];
        const int available = end - begin;
        if constexpr (Op == DownPartials) {
            // Tile zero of slice zero visits each sorted route once, including after live collapse.
            if (!slice && !range.first && tid < bm && tid < available)
                setup.inverse[setup.sorted[begin + tid]] = begin + tid;
        }
        int a_rows[MT];
        if constexpr (!Dump) {
            #pragma unroll
            for (int proj = 0; proj < P; ++proj)
                lut[proj] = e4m3fn_to_fp16_bits(setup.scale_lut[(int64_t(e) * P + proj) * 16 + (lane & 15)]);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (P == 1 && m && 16 * m >= available) continue;
                // WMMA rows are independent. Padded input rows can reuse the last live row.
                int pos = begin + min(16 * m + (lane & 15), available - 1);
                a_rows[m] = arow(setup, pos, setup.sorted ? setup.sorted[pos] : pos);
            }
        }
        unsigned tile = __builtin_amdgcn_readfirstlane(range.first);
        int j = 0;
        while (tile < tiles) {
            tile = __builtin_amdgcn_readfirstlane(tile);
            j = __builtin_amdgcn_readfirstlane(j);
            TESSERA_RDNA_A4_TILE_BODY(false);
            j = 0;
            tile += range.stride;
        }
        range.item += tile / tiles;
        range.first = tile % tiles;
    }
#endif
}

template<int L, int Op, int NT, int MT, bool Bf16Act = false>
__global__ __launch_bounds__(launch_threads) void dense_kernel(Params launch, unsigned items, FastDiv div4t) {
    static_assert(Op == Down || Op == GateUp || (!Bf16Act && Op == GateQuant));
#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
    constexpr int P = projection_count(Op), size = 1 << L, bm = 16 * MT;
    extern __shared__ __align__(16) uint8_t table[];
    constexpr bool Dump = false;
    const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
    const unsigned tiles = (unsigned(launch.rows) + 63) / 64;
    auto [item, tile] = dense_strip_421(blockIdx.x, items, tiles, div4t);
    const unsigned slice = blockIdx.y, splits = gridDim.y, shift = unsigned(__ffs(splits) - 1);
    const int parts = launch.parts;
    const unsigned part_shift = unsigned(__ffs(parts) - 1);
    const int per_slice = parts >> shift;
    auto* scale_table = reinterpret_cast<uint16_t*>(table + NT * size);
    constexpr bool use_scale_table = has_scale_table(L, NT, MT, false, Bf16Act);
    if constexpr (use_scale_table) {
        scale_table[tid] = e4m3fn_to_fp16_bits(tid);
        scale_table[tid + launch_threads] = e4m3fn_to_fp16_bits(tid + launch_threads);
    }
    const auto& setup = *phase_args();
    const int e = 0;
    for (int i = tid * 16; i < NT * size; i += launch_threads * 16)
        __builtin_memcpy(__builtin_assume_aligned(table + i, 16), __builtin_assume_aligned(setup.tables + i, 16), 16);
    __syncthreads();
    const int begin = int(item) * bm, available = launch.routes - begin;
    const Ratios<P> scale(setup, 0, splits == 1);
    uint16_t lut[P];
    int a_rows[MT];
    #pragma unroll
    for (int proj = 0; proj < P; ++proj)
        lut[proj] = e4m3fn_to_fp16_bits(setup.scale_lut[int64_t(proj) * 16 + (lane & 15)]);
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (P == 1 && m && 16 * m >= available) continue;
        a_rows[m] = begin + min(16 * m + (lane & 15), available - 1);
    }
    int j = 0;
    for (;;) {
        j = __builtin_amdgcn_readfirstlane(j);
        TESSERA_RDNA_A4_TILE_BODY(true);
        break;
    }
#endif
}
#undef TESSERA_RDNA_A4_TILE_BODY

#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
template<int P, int V, bool Token>
__device__ __forceinline__ Vec<uint16_t, V> reduce_route(const Params& p, int splits, int pos, unsigned n) {
    int64_t count = int64_t(p.routes) * p.rows;
    int64_t slice_stride = int64_t(P) * count;
    Vec<float, V> acc[P];
    #pragma unroll
    for (int proj = 0; proj < P; ++proj) {
        const float* base = p.partials + int64_t(proj) * count + int64_t(pos) * p.rows + n;
        acc[proj] = tree_reduce_slices<V, Token>(base, slice_stride, splits);
    }
    int e = p.offsets ? expert_for(p.offsets, p.experts, pos) : 0;
    const Ratios<P> scale(p, e);
    Vec<uint16_t, V> result;
    #pragma unroll
    for (int j = 0; j < V; ++j) result[j] = output<P>(p, acc[0][j], acc[P-1][j], scale, pos);
    return result;
}
#endif

template<int P, int V, bool Quant>
__device__ __forceinline__ void reduce_rows(Params p, int splits, unsigned chunks) {
#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
    if (p.prefix && splits > 1) {
        splits = __builtin_amdgcn_readfirstlane(
            routed_live_splits<P>(p, p.prefix[p.experts], (unsigned(p.rows) + 63) / 64, splits));
        if (splits == 1) return;
    }
    for (uint64_t block = blockIdx.x; block < uint64_t(p.routes) * chunks; block += gridDim.x) {
        int pos = block / chunks;
        unsigned n = ((block % chunks) * blockDim.x + threadIdx.x) * V;
        if (n >= p.rows) continue;
        auto result = reduce_route<P, V, false>(p, splits, pos, n);
        if constexpr (Quant) {
            write_quant<V>(quant_output(p), int64_t(pos) * p.rows + n, result);
        } else {
            int row = P == 1 && p.sorted ? p.sorted[pos] : pos;
            auto dest = p.out + row * p.out_stride + n;
            __builtin_memcpy(__builtin_assume_aligned(dest, sizeof(result)), &result, sizeof(result));
        }
    }
#endif
}

template<int P, int V>
__global__ void reduce_splits(Params p, int splits, unsigned chunks) {
    reduce_rows<P, V, false>(p, splits, chunks);
}

template<int V>
__global__ void reduce_splits_quant(Params p, int splits, unsigned chunks) {
    reduce_rows<2, V, true>(p, splits, chunks);
}

template<int V>
__global__ void reduce_splits_token_sum(Params p, int splits, unsigned chunks, TokenOutput token) {
#if defined(TESSERA_RDNA_GFX11) || defined(TESSERA_RDNA_GFX12)
    splits = __builtin_amdgcn_readfirstlane(
        routed_live_splits<1>(p, p.prefix[p.experts], (unsigned(p.rows) + 63) / 64, splits));
    unsigned tokens = unsigned(p.routes) / unsigned(p.top_k);
    for (uint64_t block = blockIdx.x; block < uint64_t(tokens) * chunks; block += gridDim.x) {
        unsigned t = block / chunks, n = ((block % chunks) * blockDim.x + threadIdx.x) * V;
        if (n >= p.rows) continue;
        Vec<float, V> acc{};
        for (int k = 0; k < p.top_k; ++k) {
            int pos = token.inverse[t * p.top_k + k];
            auto route = reduce_route<1, V, true>(p, splits, pos, n);
            #pragma unroll
            for (int j = 0; j < V; ++j) acc[j] = __fadd_rn(acc[j], widen(route[j]));
        }
        int64_t at = int64_t(t) * p.rows + n;
        Vec<uint16_t, V> result;
        #pragma unroll
        for (int j = 0; j < V; ++j) result[j] = finish_sum(acc[j], token.shared, at + j);
        __builtin_memcpy(__builtin_assume_aligned(token.out + at, sizeof(result)), &result, sizeof(result));
    }
#endif
}

template<int Op, int NT, int MT, bool Dump, bool Dense = false, bool Bf16Act = false>
inline const void* window_kernel(int window) {
    #define RDNA_WINDOW(L) case L: \
        if constexpr (Dense) return reinterpret_cast<const void*>(dense_kernel<L, Op, NT, MT, Bf16Act>); \
        else return reinterpret_cast<const void*>(kernel<L, Op, NT, MT, Dump, Bf16Act>)
    switch (window) {
        RDNA_WINDOW(10); RDNA_WINDOW(11); RDNA_WINDOW(12); RDNA_WINDOW(13); RDNA_WINDOW(14);
        default: return nullptr;
    }
    #undef RDNA_WINDOW
}

template<int Op, int NT, bool Dense, bool Bf16Act = false>
inline const void* tile_kernel(int window, int mt, bool dump) {
    if constexpr (!Bf16Act && !Dense && (Op == Down || Op == GateUp))
        if (dump) return window_kernel<Op, NT, 1, true>(window);
    if (mt == 1) return window_kernel<Op, NT, 1, false, Dense, Bf16Act>(window);
    if (mt == 2) return window_kernel<Op, NT, 2, false, Dense, Bf16Act>(window);
    if constexpr (has_mt4_kernel(projection_count(Op), NT))
        if (mt == 4) return window_kernel<Op, NT, 4, false, Dense, Bf16Act>(window);
    return nullptr;
}

template<bool Dense, bool Bf16Act = false>
inline const void* kernel_for(int window, Operation op, int nt, int mt, bool dump) {
    switch (op) {
        case Down:
            if (nt == 1) return tile_kernel<Down, 1, Dense, Bf16Act>(window, mt, dump);
            break;
        case GateUp:
            if (nt == 1) return tile_kernel<GateUp, 1, Dense, Bf16Act>(window, mt, dump);
            if (nt == 2) return tile_kernel<GateUp, 2, Dense, Bf16Act>(window, mt, dump);
            break;
        case GateQuant:
            if constexpr (Bf16Act) return nullptr;
            if (nt == 1) return tile_kernel<GateQuant, 1, Dense>(window, mt, false);
            if (nt == 2) return tile_kernel<GateQuant, 2, Dense>(window, mt, false);
            break;
        case DownPartials:
            if constexpr (!Dense)
                if (nt == 1) return tile_kernel<DownPartials, 1, false, Bf16Act>(window, mt, false);
            break;
    }
    return nullptr;
}

inline const void* kernel_for(int window, Operation op, int nt, int mt, bool dump, bool dense, bool bf16_act = false) {
    if (bf16_act) {
        if (dump || op == GateQuant) return nullptr;
        return dense ? kernel_for<true, true>(window, op, nt, mt, false)
                     : kernel_for<false, true>(window, op, nt, mt, false);
    }
    return dense ? kernel_for<true>(window, op, nt, mt, dump) : kernel_for<false>(window, op, nt, mt, dump);
}

inline hipError_t device_shape(int device, int window, int nt, int rows, int routes, int experts,
                               int p, int groups, int bm, bool dump, LaunchShape& shape, bool bf16_act = false) {
    if (p != 1 && p != 2) return hipErrorInvalidValue;
    struct Device {
        int wgps = 0, lds_per_cu = 0;
        bool gfx11 = false;
        std::unordered_map<const void*, int> alu;
    };
    static thread_local std::unordered_map<int, Device> devices;
    auto& info = devices[device];
    hipError_t status = hipSuccess;
    if (!info.wgps) {
        hipDeviceProp_t props{};
        status = hipGetDeviceProperties(&props, device);
        if (status != hipSuccess) return status;
        if (props.warpSize != 32) return hipErrorInvalidDevice;
        info.lds_per_cu = props.sharedMemPerBlock;
        info.wgps = props.multiProcessorCount;
        info.gfx11 = is_gfx1151(props.gcnArchName);
    }
    auto occupancy = [&](int mt, bool dense) {
        const void* fn = kernel_for(window, p == 1 ? Down : GateUp, nt, mt, dump, dense, bf16_act);
        if (!fn) { status = hipErrorInvalidValue; return 0; }
        int& alu = info.alu[fn];
        if (!alu) {
            status = hipOccupancyMaxActiveBlocksPerMultiprocessor(&alu, fn, launch_threads, 0);
            if (status != hipSuccess) return 0;
        }
        int blocks = blocks_per_wgp(alu, info.lds_per_cu, int(dynamic_lds_bytes(window, nt, mt, dump, bf16_act)));
        if (!blocks) status = hipErrorInvalidConfiguration;
        return blocks;
    };
    shape = launch_shape(rows, routes, experts, p, groups, bm, dump, info.wgps, window, nt, info.gfx11, occupancy, bf16_act);
    return status;
}

inline hipError_t launch(Params p, int projections, int tables, bool dump, hipStream_t stream,
                         LaunchShape shape, QuantOutput quant = {}, TokenOutput token = {}) {
    const bool want_quant = quant.codes || quant.scales;
    if (p.bf16_act && (want_quant || dump || p.input_global != 1.f)) return hipErrorInvalidValue;
    if (want_quant && (quant_error(projections, p.rows, quant.global) ||
                       (tables != 1 && tables != 2) || dump || token.out))
        return hipErrorInvalidValue;
    if (token.out && (projections != 1 || tables != 1 || !p.prefix ||
                      p.top_k < 1 || p.routes < 0 || p.routes % p.top_k || dump))
        return hipErrorInvalidValue;
    if (!p.prefix && !dump && (p.sorted || p.a_row_mode != 0 || p.top_k != 1 ||
                               (projections == 1 && p.route_weight))) return hipErrorInvalidValue;
    if (shape.tiles < 0) return hipErrorInvalidConfiguration;
    if (!shape.tiles) return hipSuccess;
    if (want_quant && (!quant.codes || !quant.scales)) return hipErrorInvalidValue;
    if (token.out && (!p.offsets || !p.sorted || !p.route_weight ||
                      (shape.splits > 1 ? !token.inverse : !p.out))) return hipErrorInvalidValue;
    if (!valid_producer_grid(shape.blocks, shape.splits)) return hipErrorInvalidConfiguration;
    if (p.rows <= 0 || (projections != 1 && projections != 2)) return hipErrorInvalidValue;
    const int expected_parts = dump ? 1 : canonical_parts(p.rows, p.groups);
    if (shape.parts != expected_parts ||
        !valid_canonical_parts(shape.parts, p.groups, shape.splits, dump))
        return hipErrorInvalidConfiguration;
    if (shape.splits > 1 && !p.partials) return hipErrorInvalidValue;
    const int carry_planes = dump ? 0 : carry_planes_folded(shape.parts, shape.splits, p.prefix != nullptr);
    if (carry_planes > 0 && (!p.carry || uintptr_t(p.carry) % alignof(float4) != 0))
        return hipErrorInvalidValue;
    const bool split_tokens = token.out && shape.splits > 1;
    const Operation op = quant.codes ? GateQuant : split_tokens ? DownPartials : projections == 1 ? Down : GateUp;
    const bool dense = use_dense_kernel(dump, p.prefix != nullptr, shape.tiles, shape.blocks);
    const void* fn = kernel_for(p.window, op, tables, shape.mt, dump, dense, p.bf16_act);
    if (!fn) return hipErrorInvalidValue;
    const unsigned row_tiles = (unsigned(p.rows) + 63u) / 64u;
    unsigned items;
    FastDiv div4t{};
    if (dense) {
        if (p.routes < 0) return hipErrorInvalidValue;
        const unsigned bm = 16u * shape.mt;
        const uint64_t dense_items = (uint64_t(p.routes) + bm - 1u) / bm;
        if (dense_items * row_tiles != uint64_t(shape.tiles)) return hipErrorInvalidValue;
        items = unsigned(dense_items);
        div4t = make_fast_div(row_tiles << 2);
    } else {
        const int64_t items64 = shape.tiles / int64_t(row_tiles);
        if (items64 <= 0 || items64 > INT32_MAX) return hipErrorInvalidConfiguration;
        items = unsigned(items64);
    }
    if (quant.codes) {
        p.out_codes = quant.codes; p.out_scales = quant.scales; p.output_global = quant.global;
    } else if (split_tokens) {
        p.inverse = token.inverse;
    }
    unsigned bytes = dynamic_lds_bytes(p.window, tables, shape.mt, dump, p.bf16_act);
    if (!p.out_stride) p.out_stride = p.rows;
    p.split_capacity = shape.split_capacity;
    p.wgps = shape.wgps;
    p.lds_bytes = int(bytes);
    p.parts = shape.parts;
    void* args[] = {&p, &items, &div4t};
    auto status = hipLaunchKernel(fn, dim3(shape.blocks, shape.splits), dim3(launch_threads), args, bytes, stream);
    if (status == hipSuccess && token.out && !split_tokens)
        return sum_routes(p.out, token.shared, token.out, p.routes / p.top_k, p.top_k, p.rows, stream);
    if (status != hipSuccess || shape.splits == 1) return status;
    unsigned chunks = reducer_chunks(p.rows);
    int64_t reduce_items = split_tokens ? p.routes / p.top_k : p.routes;
    auto reduce = [&](auto tag) -> hipError_t {
        constexpr int V = decltype(tag)::value;
        constexpr unsigned threads = launch_threads / V;
        unsigned grid_x = reducer_grid_x(p.rows, reduce_items, V);
        if (!grid_x) return hipErrorInvalidConfiguration;
        const void* fn;
        if (split_tokens) fn = reinterpret_cast<const void*>(reduce_splits_token_sum<V>);
        else if (quant.codes) fn = reinterpret_cast<const void*>(reduce_splits_quant<V>);
        else fn = reinterpret_cast<const void*>(projections == 1 ? reduce_splits<1, V> : reduce_splits<2, V>);
        void* args[] = {&p, &shape.splits, &chunks, &token};
        return hipLaunchKernel(fn, dim3(grid_x), dim3(threads), args, 0, stream);
    };
    uintptr_t dest = quant.codes ? uintptr_t(quant.codes) : uintptr_t(split_tokens ? token.out : p.out);
    if (p.out_stride % 4 == 0 && reducer_vec_width(p.rows, dest, uintptr_t(p.partials)) == 4)
        return reduce(std::integral_constant<int, 4>{});
    return reduce(std::integral_constant<int, 1>{});
}

using tessera::rdna::sum_routes;
}  // namespace tessera::rdna::a4

#ifndef TESSERA_RDNA_STANDALONE
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPException.h>
#include <c10/hip/HIPStream.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <optional>

namespace {
using namespace tessera::rdna::a4;
using Tensors = std::vector<at::Tensor>;
using tessera::rdna::aligned;
using tessera::rdna::require_planes;

int scale_shift(const at::Tensor& plane, int64_t e, int64_t tiles, int64_t proj, int64_t groups) {
    const auto sg = plane.dim() == 5 ? plane.size(3) : 0;
    const auto ratio = sg > 0 ? groups / sg : 0;
    TORCH_CHECK(ratio > 0 && ratio <= 16 && !(ratio & (ratio - 1)) && groups % sg == 0 &&
                plane.sizes() == at::IntArrayRef({e, tiles, proj, sg, 32}) && plane.scalar_type() == at::kByte,
                "invalid A4 scale shape: scale_plane needs [E,T,P,G or G/2 or G/4 or G/8 or G/16,32]");
    return __builtin_ctz(static_cast<unsigned>(ratio));
}

void run(const Tensors& wire, const Tensors& inputs, const Tensors& routing, at::Tensor out,
         int rows, int window, int top_k, float limit, float input_global, int routed_bm,
         const std::optional<at::Tensor>& out_scales, float output_global, bool sum_tokens,
         const std::optional<at::Tensor>& shared, bool identity_table) {
    const bool plain = !inputs.empty() && !out_scales && !sum_tokens;
    TORCH_CHECK(out.is_cuda() && (out.is_contiguous() || (plain && out.dim() == 2 && out.stride(1) == 1 &&
                                                          out.stride(0) >= out.size(1))),
                "RDNA requires ROCm output with contiguous rows");
    TORCH_CHECK(!out.is_neg(), "RDNA output must not be a lazy negative view");
    const c10::DeviceGuard guard(out.device());
    require_planes(wire, out); require_planes(inputs, out); require_planes(routing, out);
    tessera::rdna::require_disjoint_output(out, {&wire, &inputs, &routing});
    const std::optional<at::Tensor> table_index = wire.size() == 10 ? std::make_optional(wire[9]) : std::nullopt;
    tessera::rdna::require_fragment_extents(wire, table_index ? 10 : 9, {16}, rows, window, 16, bool(table_index));
    const auto& seeds = wire[1];
    const auto tables = aligned(wire[5], 16);
    TORCH_CHECK(seeds.size(0) <= INT32_MAX && seeds.size(3) <= INT32_MAX / 16, "invalid A4 experts or groups");
    int e = seeds.size(0), proj = seeds.size(2), groups = seeds.size(3), nt = tables.size(1);
    const int64_t tiles = (rows - 1) / 64 + 1;
    Params p{};
    p.scale_shift = scale_shift(wire[6], e, tiles, proj, groups);
    if (table_index) {
        TORCH_CHECK(table_index->scalar_type() == at::kInt && table_index->sizes() == at::IntArrayRef({e}),
                    "table_index must be contiguous int32 [E]");
        p.table_index = static_cast<const int32_t*>(table_index->const_data_ptr());
    }
    TORCH_CHECK(wire[7].sizes() == at::IntArrayRef({e, proj, 16}) && wire[8].sizes() == at::IntArrayRef({e, proj}),
                "invalid W4A4 scale shape");
    if (out_scales) {
        const char* error = quant_error(proj, rows, output_global);
        TORCH_CHECK(!error, error);
        TORCH_CHECK(!inputs.empty() && !sum_tokens, "quantized SwiGLU requires gate/up activations");
    }
    TORCH_CHECK(!sum_tokens || (proj == 1 && !routing.empty() && !inputs.empty()),
                "routed_down_sum requires one projection and a route index");
    TORCH_CHECK(!shared || sum_tokens, "shared requires a token sum");
    TORCH_CHECK(std::isfinite(input_global) && input_global > 0, "input_global must be finite and positive in FP32");
    TORCH_CHECK(rows % 2 == 0 && top_k > 0 && (proj == 1 || proj == 2), "invalid W4A4 dimensions");
    p.seed_tiles = seeds.size(1); p.identity_table = identity_table;
    TORCH_CHECK(uintptr_t(wire[0].const_data_ptr()) % 16 == 0, "words must be 16-byte aligned");
    TORCH_CHECK(uintptr_t(seeds.const_data_ptr()) % 8 == 0, "seeds must be 8-byte aligned");
    p.words = wire[0].mutable_data_ptr<int32_t>(); p.seeds = seeds.mutable_data_ptr<int16_t>();
    p.kperm = wire[2].mutable_data_ptr<int32_t>(); p.rate_offsets = wire[3].mutable_data_ptr<int32_t>();
    p.expert_offsets = wire[4].mutable_data_ptr<int64_t>(); p.tables = tables.mutable_data_ptr<uint8_t>();
    p.scale_plane = wire[6].mutable_data_ptr<uint8_t>(); p.scale_lut = wire[7].mutable_data_ptr<uint8_t>();
    p.weight_global = wire[8].mutable_data_ptr<float>();
    p.experts = e; p.table_experts = tables.size(0); p.groups = groups; p.rows = rows; p.window = window;
    p.top_k = top_k; p.a_row_mode = !routing.empty() && proj == 1; p.limit = limit; p.input_global = input_global;
    at::Tensor x, partials, carry, inverse, routed;
    QuantOutput quant{};
    TokenOutput token{};
    bool dump = inputs.empty();
    p.bf16_act = inputs.size() == 1;
    TORCH_CHECK(!p.bf16_act || (!out_scales && input_global == 1.f),
                "BF16 activations require input_global=1 and BF16 output");
    if (dump) {
        TORCH_CHECK(out.sizes() == at::IntArrayRef({e, proj, rows, 16LL*groups}), "invalid dump shape");
        p.dump = out.mutable_data_ptr<uint8_t>();
    } else {
        TORCH_CHECK((p.bf16_act || inputs.size() == 2) && out.dim() == 2 && out.size(1) == (out_scales ? rows / 2 : rows),
                    "invalid W4A4 output shape");
        const int factor = sum_tokens ? top_k : 1;
        TORCH_CHECK(out.size(0) <= INT32_MAX / factor && (sum_tokens || out.size(0) % top_k == 0),
                    "invalid W4A4 route count");
        p.routes = out.size(0) * factor;
        int m = p.a_row_mode ? p.routes : p.routes / top_k;
        if (p.bf16_act) {
            TORCH_CHECK(inputs[0].sizes() == at::IntArrayRef({m, 16LL*groups}) &&
                        inputs[0].scalar_type() == at::kBFloat16 && uintptr_t(inputs[0].const_data_ptr()) % 16 == 0,
                        "BF16 activations require 16-byte aligned bfloat16 [input rows, K]");
            p.x_bf16 = reinterpret_cast<const uint16_t*>(inputs[0].const_data_ptr());
        } else {
            TORCH_CHECK(inputs[0].sizes() == at::IntArrayRef({m, 8LL*groups}) && inputs[0].scalar_type() == at::kByte,
                        "activation codes require uint8 [input rows, K/2]");
            TORCH_CHECK(inputs[1].sizes() == at::IntArrayRef({m, groups}) && inputs[1].scalar_type() == at::kByte,
                        "activation scales require uint8 [input rows, K/16]");
            x = aligned(inputs[0], 8);
            p.x = x.mutable_data_ptr<uint8_t>(); p.a_scale = inputs[1].mutable_data_ptr<uint8_t>();
        }
        if (out_scales) {
            TORCH_CHECK(out.scalar_type() == at::kByte, "output codes must have uint8 dtype");
            TORCH_CHECK(!out_scales->is_neg(), "RDNA output scales must not be a lazy negative view");
            TORCH_CHECK(out_scales->device() == out.device() && out_scales->is_contiguous() &&
                        out_scales->scalar_type() == at::kByte &&
                        out_scales->sizes() == at::IntArrayRef({p.routes, rows / 16}), "invalid output scales");
            quant = {out.mutable_data_ptr<uint8_t>(), out_scales->mutable_data_ptr<uint8_t>(), output_global};
        } else {
            auto dest = reinterpret_cast<uint16_t*>(out.mutable_data_ptr<at::BFloat16>());
            if (sum_tokens) token.out = dest;
            else { p.out = dest; p.out_stride = out.stride(0); }
        }
        if (shared) {
            TORCH_CHECK(!shared->is_neg(), "RDNA shared must not be a lazy negative view");
            TORCH_CHECK(shared->device() == out.device() && shared->is_contiguous() &&
                        shared->scalar_type() == at::kBFloat16 && shared->sizes() == out.sizes(),
                        "shared requires contiguous BF16 [tokens, rows] on the output device");
            token.shared = reinterpret_cast<const uint16_t*>(shared->mutable_data_ptr<at::BFloat16>());
        }
        if (routing.empty()) {
            TORCH_CHECK(e == 1 && top_k == 1 && !routed_bm, "dense needs one expert");
        } else {
            TORCH_CHECK((routed_bm == 16 || routed_bm == 32 || (proj == 1 && routed_bm == 64)) && routing.size() == (proj == 1 ? 4 : 3)
                        && routing[0].numel() == e+1 && routing[1].numel() == p.routes &&
                        routing[2].numel() == e+1 && (proj != 1 || routing[3].numel() == p.routes), "invalid route index");
            p.offsets = routing[0].mutable_data_ptr<int32_t>(); p.sorted = routing[1].mutable_data_ptr<int32_t>();
            p.prefix = routing[2].mutable_data_ptr<int32_t>();
            if (proj == 1) p.route_weight = routing[3].mutable_data_ptr<float>();
        }
    }
    LaunchShape shape;
    // The BF16 producer sets the split order for both fused outputs.
    C10_HIP_CHECK(device_shape(out.device().index(), window, nt, rows, p.routes, e, proj, groups,
                               routed_bm, dump, shape, p.bf16_act));
    TORCH_CHECK(!shape.tiles || valid_producer_grid(shape.blocks, shape.splits),
                "RDNA W4A4 launch produced invalid grid blocks=", shape.blocks, " splits=", shape.splits);
    const int expected_parts = dump ? 1 : canonical_parts(rows, groups);
    TORCH_CHECK(!shape.tiles || (shape.parts == expected_parts &&
                                 valid_canonical_parts(shape.parts, groups, shape.splits, dump)),
                "RDNA W4A4 launch produced invalid canonical parts=", shape.parts,
                " expected=", expected_parts, " splits=", shape.splits);
    if (shape.tiles && shape.splits > 1) {
        partials = at::empty({shape.splits, proj, p.routes, rows}, out.options().dtype(at::kFloat));
        p.partials = partials.mutable_data_ptr<float>();
        if (sum_tokens) {
            inverse = at::empty({p.routes}, out.options().dtype(at::kInt));
            token.inverse = inverse.mutable_data_ptr<int>();
        }
    } else if (shape.tiles && sum_tokens) {
        routed = at::empty({p.routes, rows}, out.options());
        p.out = reinterpret_cast<uint16_t*>(routed.mutable_data_ptr<at::BFloat16>());
    }
    const int carry_planes = (!shape.tiles || dump)
        ? 0 : carry_planes_folded(shape.parts, shape.splits, p.prefix != nullptr);
    if (carry_planes > 0) {
        const int64_t carry_elems = int64_t(carry_planes) * shape.blocks * proj * shape.mt * 8 * launch_threads;
        carry = at::empty({carry_elems}, out.options().dtype(at::kFloat));
        p.carry = carry.mutable_data_ptr<float>();
    }
    C10_HIP_CHECK(launch(p, proj, nt, dump, c10::hip::getCurrentHIPStream(), shape, quant, token));
}

// Read rows of a dense E = P = 1 stack with its own planes: no decoded copy and no extra bytes.
void gather(const Tensors& wire, const at::Tensor& ids, at::Tensor out, int rows, int window, bool identity_table) {
    const c10::DeviceGuard guard(out.device());
    TORCH_CHECK(wire.size() == 9 && wire[1].dim() == 5, "invalid W4A4 weights");
    const int64_t groups = wire[1].size(3), tiles = rows > 0 ? (int64_t(rows) + 63) / 64 : 0;
    const int64_t seed_tiles = wire[1].size(1);
    TORCH_CHECK(seed_tiles == 1 || seed_tiles == tiles, "invalid W4A4 gather seed_tiles");
    TORCH_CHECK(rows > 0 && rows % 2 == 0 && groups > 0 && groups <= INT32_MAX / 16 && window >= 10 && window <= 14 &&
                wire[0].dim() == 1 && wire[0].scalar_type() == at::kInt && wire[0].numel() >= tiles * groups * 16 &&
                wire[1].sizes() == at::IntArrayRef({1, seed_tiles, 1, groups, 16}) && wire[1].scalar_type() == at::kShort &&
                reinterpret_cast<uintptr_t>(wire[0].const_data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(wire[1].const_data_ptr()) % 8 == 0 &&
                wire[2].sizes() == at::IntArrayRef({1, groups}) && wire[2].scalar_type() == at::kInt &&
                wire[3].sizes() == at::IntArrayRef({1, groups + 1}) && wire[3].scalar_type() == at::kInt &&
                wire[4].sizes() == at::IntArrayRef({2}) && wire[4].scalar_type() == at::kLong &&
                wire[5].sizes() == at::IntArrayRef({1, 1, 1LL << window}) && wire[5].scalar_type() == at::kByte &&
                wire[7].sizes() == at::IntArrayRef({1, 1, 16}) && wire[7].scalar_type() == at::kByte &&
                wire[8].sizes() == at::IntArrayRef({1, 1}) && wire[8].scalar_type() == at::kFloat,
                "W4A4 gather needs a one-expert, one-projection stack with 16-byte aligned words, 8-byte aligned seeds, "
                "one table and even rows");
    Params p{};
    p.scale_shift = scale_shift(wire[6], 1, tiles, 1, groups);
    auto g = tessera::rdna::gather_args(ids, out, rows, groups, wire[0].numel(),
                                        {wire[0], wire[1], wire[2], wire[3], wire[4],
                                         wire[5], wire[6], wire[7], wire[8]});
    p.seed_tiles = seed_tiles; p.identity_table = identity_table;
    p.words = wire[0].mutable_data_ptr<int32_t>(); p.seeds = wire[1].mutable_data_ptr<int16_t>();
    p.kperm = wire[2].mutable_data_ptr<int32_t>(); p.rate_offsets = wire[3].mutable_data_ptr<int32_t>();
    p.expert_offsets = wire[4].mutable_data_ptr<int64_t>(); p.tables = wire[5].mutable_data_ptr<uint8_t>();
    p.scale_plane = wire[6].mutable_data_ptr<uint8_t>(); p.scale_lut = wire[7].mutable_data_ptr<uint8_t>();
    p.weight_global = wire[8].mutable_data_ptr<float>();
    p.experts = p.table_experts = 1; p.rows = rows; p.groups = int(groups); p.window = window;
    C10_HIP_CHECK(gather_launch(gather_kernel_for(window), p, g, c10::hip::getCurrentHIPStream()));
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    using pybind11::arg;
    m.def("run", &run, arg("wire"), arg("inputs"), arg("routing"), arg("out"), arg("rows"), arg("window"),
          arg("top_k"), arg("limit"), arg("input_global"), arg("routed_bm"), arg("out_scales") = pybind11::none(),
          arg("output_global") = 1.f, arg("sum_tokens") = false, arg("shared") = pybind11::none(),
          arg("identity_table") = false);
    m.def("reduce", &tessera::rdna::reduce);
    m.def("gather", &gather, arg("wire"), arg("ids"), arg("out"), arg("rows"), arg("window"),
          arg("identity_table") = false);
    tessera::rdna::def_route_pack(m);
}
#endif
