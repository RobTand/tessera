#pragma once

#include <algorithm>
#include <cstdint>

// Sizes are in bytes. The launcher validates dimensions before it prices a group.
inline int dense_sb_group_size(int rows, int logical_rows, int row_bytes, int64_t weight_bytes, int l2_bytes) {
    const int nsb = rows / logical_rows + (rows % logical_rows != 0);
    const int64_t activation = int64_t(rows) * row_bytes;
    const int64_t superblock = int64_t(logical_rows) * row_bytes;
    if (!nsb || l2_bytes <= 0 || superblock <= 0 || activation + weight_bytes <= l2_bytes) return nsb;
    return int(std::clamp<int64_t>((l2_bytes / 2) / superblock, 1, nsb));
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline void dense_grouped_item(int item, int blocks, int nsb, int splits, int group, int& nb, int& sb, int& ks) {
    const int tile = item / splits;
    ks = item % splits;
    const int span = group * blocks;
    const int first = (tile / span) * group;
    const int local = tile % span;
    const int count = group < nsb - first ? group : nsb - first;
    nb = local / count;
    sb = first + local % count;
}
