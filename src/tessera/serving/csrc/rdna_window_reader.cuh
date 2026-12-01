#pragma once

#include "rdna_wmma.cuh"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace tessera::rdna::window {

constexpr int tile_codes = 512, slab_codes = 32, group_k = 16;
constexpr int lds_bytes = 65536;
constexpr int tokens = 16, outputs = 64, threads = 128;

struct Column { int rate, offset; };
struct Group {
    Column columns[group_k];
    int uniform_rate;

    TESSERA_RDNA_HD Column get(int i) const {
        if (uniform_rate) return {uniform_rate, columns[0].offset + i * 16 * uniform_rate};
        return columns[i];
    }
};

struct Run { int rate, first, count, offset; };
struct Layout { std::vector<Group> groups; int tile_words, max_rate; };

// perm maps packed columns to original K. WMMA and group scales use original K order.
inline Layout layout(const int* perm, int k, const Run* runs, int count, int rate_limit) {
    if (k <= 0 || k % group_k) throw std::invalid_argument("K must be a positive multiple of 16");
    Layout result{std::vector<Group>(k / group_k), 0, 0};
    int packed = 0;
    for (int j = 0; j < count; ++j) {
        auto [rate, first, size, offset] = runs[j];
        if (rate < 1 || rate > rate_limit) throw std::invalid_argument("runs rate outside family or window width");
        if (first != packed || size <= 0 || size > k - packed || offset != result.tile_words)
            throw std::invalid_argument("runs must tile the packed columns and words");
        int64_t end = offset + int64_t(size) * 16 * rate;
        if (end > std::numeric_limits<int>::max()) throw std::invalid_argument("tile_words exceeds int32");
        for (int i = 0; i < size; ++i) {
            int c = perm[packed++];
            if (c < 0 || c >= k || result.groups[c / 16].columns[c % 16].rate)
                throw std::invalid_argument("perm must be a permutation of K");
            result.groups[c / 16].columns[c % 16] = {rate, offset + i * 16 * rate};
        }
        result.tile_words = int(end);
        result.max_rate = std::max(result.max_rate, rate);
    }
    if (packed != k) throw std::invalid_argument("runs do not cover K");
    for (auto& group : result.groups) {
        auto first = group.columns[0];
        group.uniform_rate = first.rate;
        for (int i = 1; i < group_k; ++i)
            if (group.columns[i].rate != first.rate || group.columns[i].offset != first.offset + int64_t(i) * 16 * first.rate)
                group.uniform_rate = 0;
    }
    return result;
}

struct Wire {
    const uint32_t *words, *init, *tile_seeds;  // Both seed planes use original K order.
    const Group* groups;
    int tile_words, k;

    TESSERA_RDNA_HD Column column(int col) const { return groups[col / group_k].get(col % group_k); }
    TESSERA_RDNA_HD const uint32_t* slab(Column c, int row) const {
        return words + int64_t(row / tile_codes) * tile_words + c.offset + ((row % tile_codes) / slab_codes) * c.rate;
    }
    TESSERA_RDNA_HD uint32_t seed(const uint32_t* start, Column c, int row, int col) const {
        if ((row % tile_codes) >= slab_codes) return start[-1];
        int tile = row / tile_codes;
        if (tile_seeds) return tile_seeds[int64_t(tile) * k + col];
        if (tile) return (start - tile_words)[16 * c.rate - 1];
        return init ? init[col] : 0;
    }
};

template<int L> TESSERA_RDNA_HD inline unsigned funnel(uint32_t prev, uint32_t word, int end) {
    static_assert(L >= 10 && L <= 14);
    return (((uint64_t(prev) << 32) | word) >> ((-end) & 31)) & ((1u << L) - 1);
}

template<int L> TESSERA_RDNA_HD inline unsigned state(const Wire& w, Column c, int row, int k) {
    const auto* words = w.slab(c, row);
    int end = (row % slab_codes + 1) * c.rate, q = (end - 1) >> 5;
    return funnel<L>(q ? words[q - 1] : w.seed(words, c, row, k), words[q], end);
}

template<int L> TESSERA_RDNA_HD inline unsigned staged_state(const uint32_t* seed_and_words, int rate, int row) {
    int end = (row % slab_codes + 1) * rate, q = (end - 1) >> 5;
    return funnel<L>(seed_and_words[q], seed_and_words[q + 1], end);
}

template<int F> using Entry = std::conditional_t<F == 0, uint16_t, uint8_t>;
TESSERA_RDNA_HD constexpr uint8_t row_nibble(uint8_t pair, int n) {
    return (pair >> ((1 - (n & 1)) * 4)) & 15;
}

// The tuple policy maps logical (output,K) to a wire code and its component.
template<int Rows> struct CodeCoordinates {
    static TESSERA_RDNA_HD constexpr int row(int n) { return n / Rows; }
    static TESSERA_RDNA_HD constexpr int column(int k) { return k; }
};
template<int F> struct WeightTuple : CodeCoordinates<1> {
    static TESSERA_RDNA_HD constexpr Entry<F> value(Entry<F> code, int, int) { return code; }
};
template<> struct WeightTuple<2> : CodeCoordinates<2> {
    static TESSERA_RDNA_HD constexpr uint8_t value(uint8_t code, int n, int) { return row_nibble(code, n); }
};
template<int F, int L> constexpr int rate_cap = F == 0 ? L : 8;
enum class Tables { single, distinct, shared, sequential };

template<int F> struct ActivationPanel { Entry<F> x[tokens][group_k]; };
template<> struct ActivationPanel<2> { uint8_t x[tokens][group_k / 2], scales[tokens]; };
template<int F, int L> struct DecodePanel {
    using Tuple = WeightTuple<F>;
    uint32_t slabs[Tuple::row(outputs) / slab_codes][Tuple::column(group_k)][rate_cap<F, L> + 1];
    Entry<F> codes[Tuple::row(outputs)][Tuple::column(group_k)];
};
template<int L> struct PairPanel : DecodePanel<2, L> { uint8_t plane[outputs / 2], lut[16]; };
template<int F, int L, Tables T> struct Storage {
    static constexpr bool pair = T == Tables::distinct || T == Tables::shared;
    static constexpr int panels = pair && (F != 0 || L <= 12) ? 2 : 1;
    Entry<F> tables[T == Tables::distinct ? 2 : 1][1 << L];
    std::conditional_t<F == 2, PairPanel<L>, DecodePanel<F, L>> b[panels];
    ActivationPanel<F> a;
};

}  // namespace tessera::rdna::window
