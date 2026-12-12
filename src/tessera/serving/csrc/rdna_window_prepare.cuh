#pragma once

#include "rdna_window_reader.cuh"
#include <ATen/ATen.h>

namespace tessera::rdna::window {
using at::Tensor;
using Maybe = std::optional<Tensor>;

inline void plane(const Tensor& t, const Tensor& ref, at::ScalarType dtype, int64_t size, const char* name) {
    TORCH_CHECK_VALUE(!t.is_neg(), name, " must not be a negative view");
    TORCH_CHECK_VALUE(t.device() == ref.device() && t.is_contiguous() && t.scalar_type() == dtype && t.numel() == size,
                name, " must be contiguous on ", ref.device(), " with dtype ", dtype, " and ", size, " elements");
}
template<class T> const T* data(const Tensor& t) { return static_cast<const T*>(t.const_data_ptr()); }
template<class T> const T* data(const Maybe& t) { return t ? data<T>(*t) : nullptr; }

// The planes of one weight. A launch and a routed descriptor read their raw addresses, and a caller can
// replace or resize the storage of a tensor that it holds. Thus the weight keeps its own tensor of each
// plane, each storage refuses a resize, and a caller gets only new aliases.
struct Prepared {
    Tensor words, groups, table, scale;
    Maybe lut, init, seeds;
    int n, k, bits, tile_words, max_rate;
    float global;

    std::vector<Tensor> tensors() const {
        std::vector<Tensor> planes{words.alias(), groups.alias(), shared_table(), scale.alias()};
        for (const auto* t : {&lut, &init, &seeds}) if (*t) planes.push_back((*t)->alias());
        return planes;
    }
    Tensor shared_table() const { return table.alias(); }
};

template<int F> Prepared prepare_planes(Tensor words, const Tensor& perm, const Tensor& runs, Tensor table, Tensor scale,
                 Maybe lut, Maybe init, Maybe seeds, int n, int k, int bits, float global, Maybe shared_table) {
    TORCH_CHECK_VALUE(bits >= 10 && bits <= 14, "window_bits must be in 10..14");
    TORCH_CHECK_VALUE(n > 0 && n % 4 == 0, "N must be a positive multiple of 4");
    TORCH_CHECK_VALUE(k > 0 && k % 16 == 0, "K must be a positive multiple of 16");
    TORCH_CHECK_VALUE(std::isfinite(global) && global > 0, "weight_global must be finite and positive");
    plane(perm, words, at::kInt, k, "perm");
    TORCH_CHECK_VALUE(runs.dim() == 2 && runs.size(1) == 4 && runs.size(0) <= k, "runs must have shape [runs,4]");
    plane(runs, words, at::kInt, runs.numel(), "runs");
    auto order = perm.cpu(), rows = runs.cpu();
    auto meta = layout(data<int>(order), k, data<Run>(rows), int(runs.size(0)), F == 0 ? bits : 8);
    int tiles = (n / (F == 2 ? 2 : 1) - 1) / tile_codes + 1;
    plane(words, words, at::kInt, int64_t(tiles) * meta.tile_words, "words");
    plane(table, words, F == 0 ? at::kBFloat16 : at::kByte, 1 << bits, "composed table");
    if (shared_table) {
        plane(*shared_table, words, table.scalar_type(), table.numel(), "shared table");
        TORCH_CHECK_VALUE(at::equal(shared_table->view(at::kByte).flatten(), table.view(at::kByte).flatten()),
                          "shared table differs from the compact unit table");
        table = *shared_table;
    }
    if constexpr (F == 2) {
        plane(scale, words, at::kByte, int64_t(k / 16) * (n / 2), "scale_plane");
        TORCH_CHECK_VALUE(lut.has_value(), "scale_lut is required");
        plane(*lut, words, at::kByte, 16, "scale_lut");
    } else {
        TORCH_CHECK_VALUE(!lut, "channel scales cannot have a scale_lut");
        plane(scale, words, at::kFloat, n, "weight channel scale");
    }
    if (init) plane(*init, words, at::kInt, k, "initial_state");
    if (seeds) {
        TORCH_CHECK_VALUE(seeds->dim() == 2 && seeds->size(0) == tiles && seeds->size(1) == k,
                    "tile_seeds must have shape [tiles,K]");
        plane(*seeds, words, at::kInt, int64_t(tiles) * k, "tile_seeds");
        auto first = (*seeds)[0];
        TORCH_CHECK_VALUE(init ? at::equal(first, init->view({k})) : !first.any().item<bool>(),
                          "tile_seeds[0] differs from initial_state");
        if (tiles > 1) {
            std::vector<int64_t> tails(k);
            for (int col = 0; col < k; ++col) {
                auto c = meta.groups[col / group_k].get(col % group_k);
                tails[col] = c.offset + 16 * c.rate - 1;
            }
            auto previous = words.view({tiles, meta.tile_words}).narrow(0, 0, tiles - 1);
            auto indices = at::tensor(tails, at::kLong).to(words.device());
            TORCH_CHECK_VALUE(at::equal(seeds->narrow(0, 1, tiles - 1), previous.index_select(1, indices)),
                              "tile_seeds differs from the preceding tile's last word");
        }
    }
    static_assert(sizeof(Group) == 33 * sizeof(int) && sizeof(Run) == 4 * sizeof(int));
    auto groups = at::from_blob(meta.groups.data(), {k / 16, 33}, at::TensorOptions().dtype(at::kInt)).to(words.device(), at::kInt, false, true);
    table = shared_table && table.storage().nbytes() == table.nbytes() ? table.alias() : table.clone();
    if (seeds || (init && !init->any().item<bool>())) init.reset();
    Prepared p{words.clone(), groups, table, scale.clone(), lut ? Maybe(lut->clone()) : std::nullopt,
               init ? Maybe(init->clone()) : std::nullopt, seeds ? Maybe(seeds->clone()) : std::nullopt,
               n, k, bits, meta.tile_words, meta.max_rate, global};
    for (const auto& t : p.tensors()) t.storage().unsafeGetStorageImpl()->set_resizable(false);
    return p;
}

}  // namespace tessera::rdna::window
