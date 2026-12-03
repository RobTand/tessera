#pragma once

#include <cmath>
#include "rdna_regdirect_common.cuh"

namespace tessera::rdna::a4 {

using tessera::rdna::blocks_per_wgp;
using tessera::rdna::choose_splits;
using tessera::rdna::clamp_grid_x;
using tessera::rdna::hip_max_x;
using tessera::rdna::is_gfx1151;
using tessera::rdna::launch_threads;
using tessera::rdna::m_tiles;
using tessera::rdna::make_split_cost_spec;
using tessera::rdna::plan_splits;
using tessera::rdna::reducer_chunks;
using tessera::rdna::reducer_grid_x;
using tessera::rdna::reducer_vec_width;
using tessera::rdna::sum_routes_grid_x;
using tessera::rdna::valid_producer_grid;
using tessera::rdna::work_range;

struct LaunchShape {
    int mt, splits, split_capacity, wgps;
    int64_t tiles;
    unsigned blocks;
};

constexpr bool has_mt4_kernel(int projections, int tables) {
    return (projections == 1 && tables == 1) || (projections == 2 && (tables == 1 || tables == 2));
}

inline const char* quant_error(int projections, int rows, float output_global) {
    if (projections != 2) return "quantized SwiGLU requires two projections";
    if (rows <= 0 || rows % 16) return "rows must be a positive multiple of 16";
    if (!(output_global > 0 && std::isfinite(output_global))) return "output_global must be finite and positive in FP32";
    return nullptr;
}

TESSERA_RDNA_HD constexpr unsigned table_bytes(int window, int table_count) {
    return unsigned(table_count) << window;
}

constexpr unsigned scale_table_bytes = 256 * sizeof(uint16_t);

TESSERA_RDNA_HD constexpr bool has_scale_table(int window, int table_count, int mt, bool dump) {
    return !dump && (table_bytes(window, table_count) <= 8192 || (table_count == 1 && mt == 4));
}

TESSERA_RDNA_HD constexpr unsigned dynamic_lds_bytes(int window, int table_count, int mt, bool dump) {
    return table_bytes(window, table_count) + (has_scale_table(window, table_count, mt, dump) ? scale_table_bytes : 0);
}

template<class Occupancy>
inline LaunchShape launch_shape(int rows, int routes, int experts, int p, int groups, int routed_bm,
                                bool dump, int wgps, int window, int table_count, bool gfx11,
                                Occupancy active_blocks_per_wgp) {
    const int row_tiles = (rows - 1) / 64 + 1;
    // Eager routing offers bm when peak > bm / 2: a half-width tile cannot hold that expert.
    int mt = m_tiles(routes, p, routed_bm, dump);
    // A four-SIMD WGP needs four 128-thread blocks for four waves per SIMD.
    constexpr int simds_per_wgp = 4;
    const int saturation = simds_per_wgp * wgps;
    if (!routed_bm && mt == 4 && ((int64_t(routes) + 63) / 64) * row_tiles < saturation) mt = 2;
    const int split_capacity = wgps * active_blocks_per_wgp(mt);
    const int lds_bytes = int(dynamic_lds_bytes(window, table_count, mt, dump));
    const int bm = 16 * mt;
    const int64_t minimum = (int64_t(routes) + bm - 1) / bm;
    int active = routes < experts ? routes : experts;
    int64_t items = dump ? experts : routed_bm ? active + (routes - active) / bm : minimum;
    const int64_t tiles = items * row_tiles;
    int splits = 1;
    if (!dump && routes) {
        // When all routes fit one M tile, reserve for the single-expert minimum and let
        // device code collapse slices from the live expert prefix.
        int64_t plan_tiles = routed_bm && routes <= bm ? minimum * row_tiles : tiles;
        splits = plan_splits(groups, p, rows, routes, wgps, split_capacity,
                             lds_bytes, gfx11, routed_bm != 0, plan_tiles);
    }
    // The command processor assigns each tile until the X grid exceeds the HIP work-item limit.
    int64_t cap = split_capacity < splits ? 1 : split_capacity / splits;
    unsigned blocks = tiles <= hip_max_x ? unsigned(tiles) : clamp_grid_x(cap, launch_threads);
    return {mt, splits, split_capacity, wgps, tiles, blocks};
}

}  // namespace tessera::rdna::a4
