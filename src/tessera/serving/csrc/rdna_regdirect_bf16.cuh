#pragma once
#include <stdint.h>

namespace tessera::rdna::regdirect_bf16 {

constexpr int lds_bytes = 64 * 1024;
constexpr int table_bytes(int window, int tables) { return 2 * tables * (1 << window); }
static_assert(table_bytes(14, 2) == lds_bytes && table_bytes(10, 1) % 16 == 0);

struct LaunchShape {
    int mt, splits;
    int64_t tiles, capacity;

    unsigned blocks() const {
        int64_t cap = capacity / splits;
        return unsigned(tiles < cap ? tiles : cap);
    }
};

inline LaunchShape launch_shape(int rows, int routes, int experts, int projections, int groups,
                                int routed_bm, bool dump, int window, int tables, int wgps) {
    int mt = dump ? 1 : routed_bm ? routed_bm / 16 :
             routes <= 16 ? 1 : (projections == 2 || routes <= 32 ? 2 : 4);
    int bm = 16 * mt;
    int64_t items = (int64_t(routes) + bm - 1) / bm;
    if (routed_bm) {
        int64_t bound = int64_t(routes / bm) + experts;
        items = bound < routes ? bound : routes;
    }
    int64_t tiles = (dump ? experts : items) * ((rows - 1) / 64 + 1);
    int64_t cap = int64_t(wgps) * (2 * lds_bytes / table_bytes(window, tables));
    int splits = 1;
    if (!dump && !routed_bm && routes > 0 && routes <= 32 && groups >= 32 && tiles < cap)
        splits = 2 * tiles >= cap ? 2 : 4;
    return {mt, splits, tiles, cap};
}
}  // namespace tessera::rdna::regdirect_bf16
