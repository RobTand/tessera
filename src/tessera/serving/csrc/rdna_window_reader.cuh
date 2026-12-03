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

TESSERA_RDNA_HD constexpr unsigned sum_grid_x(int64_t count, int max_grid_x) {
    if (count <= 0 || max_grid_x <= 0) return 0u;
    unsigned grid = tessera::rdna::clamp_grid_x((count - 1) / threads + 1, threads);
    return grid < unsigned(max_grid_x) ? grid : unsigned(max_grid_x);
}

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

template<int L, class Word> TESSERA_RDNA_HD inline unsigned slab_state(int lane, int rate, Word word) {
    int end = (lane + 1) * rate, q = (end - 1) / 32;
    return funnel<L>(word(q - 1), word(q), end);
}

template<int L> TESSERA_RDNA_HD inline unsigned state(const Wire& w, Column c, int row, int k) {
    const auto* words = w.slab(c, row);
    return slab_state<L>(row % slab_codes, c.rate, [&](int i) { return i < 0 ? w.seed(words, c, row, k) : words[i]; });
}

template<int F> using Entry = std::conditional_t<F == 0, uint16_t, uint8_t>;
TESSERA_RDNA_HD constexpr uint8_t row_nibble(uint8_t pair, int n) {
    return (pair >> ((1 - (n & 1)) * 4)) & 15;
}

// The tuple policy maps logical (output,K) to a wire code and its component.
template<int Rows> struct CodeCoordinates {
    static TESSERA_RDNA_HD constexpr int row(int n) { return n / Rows; }
};
template<int F> struct WeightTuple : CodeCoordinates<1> {
    static TESSERA_RDNA_HD constexpr Entry<F> value(Entry<F> code, int, int) { return code; }
};
template<> struct WeightTuple<2> : CodeCoordinates<2> {
    static TESSERA_RDNA_HD constexpr uint8_t value(uint8_t code, int n, int) { return row_nibble(code, n); }
};
enum class Tables { single, pair };

template<int F> struct DecodePanel {
    using Code = Entry<F>;
    Code codes[WeightTuple<F>::row(outputs) * group_k];

    static TESSERA_RDNA_HD constexpr int index(int row, int k) {
        constexpr int bits = 8 * sizeof(Code), per_word = 32 / bits;
        return (row / 16) * 16 * group_k + lds_panel_word<bits>(row % 16, k) * per_word + k % per_word;
    }
};

template<int F> constexpr int table_entries(int bits, bool pair, bool distinct) {
    int size = 1 << bits;
    int panels = pair ? 2 : 1;
    return distinct && 2 * size * sizeof(Entry<F>) + panels * sizeof(DecodePanel<F>) <= lds_bytes ? 2 * size : size;
}

constexpr int m_tiles(int rows, bool pair) { return rows <= 16 ? 1 : (pair || rows <= 32 ? 2 : 4); }
constexpr int blocks_for(int rows, int block) { return rows ? (rows - 1) / block + 1 : 0; }
constexpr int split_count(int64_t tasks, int groups) {
    return tasks <= 64 && groups >= 4 ? 4 : tasks <= 128 && groups >= 2 ? 2 : 1;
}

TESSERA_RDNA_HD inline int expert_for(const int* prefix, int experts, int item) {
    int lo = 0;
    while (lo + 1 < experts) {
        int mid = lo + (experts - lo) / 2;
        if (prefix[mid] <= item) lo = mid;
        else experts = mid;
    }
    return lo;
}

}  // namespace tessera::rdna::window
