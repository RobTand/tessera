// Host checks of the W4A8 launch plan at Qwen4-35B-A3B shapes. tests/test_rdna4_qwen4_roofline.py
// builds the live routes with the Python route code and loads these checks through ctypes.
#include "rdna_regdirect.cuh"
#include <cstdarg>
#include <cstdio>

namespace rd = tessera::rdna::regdirect;
namespace rt = tessera::rdna;

namespace {
// gfx1201 (RX 9070 XT) has 32 WGPs and gfx1151 (Strix Halo) has 20. Both have 64 KiB LDS per CU.
struct Device { int wgps; bool gfx11; };
constexpr Device devices[] = {{32, false}, {20, true}};
constexpr int cu_lds = 65536, max_alu = 16;

// The token sum at hidden 2048 moves 16 bytes per lane, and the Split-K reducers move four columns.
static_assert(rt::sum_routes_vec_width(2048, 0, 0, 0) == 8 && rt::sum_routes_vec_width(2048, 16, 32, 48) == 8);
static_assert(rt::reducer_vec_width(512, 0, 0) == 4 && rt::reducer_vec_width(2048, 0, 0) == 4);

struct Report {
    char* out;
    size_t cap, used = 0;
    int failures = 0;
    void line(const char* format, ...) {
        if (!out || used + 1 >= cap) return;
        va_list args;
        va_start(args, format);
        int n = std::vsnprintf(out + used, cap - used, format, args);
        va_end(args);
        if (n > 0) used += size_t(n) < cap - used ? size_t(n) : cap - used - 1;
    }
    void check(bool ok, const char* what, int window, int alu, bool gfx11) {
        if (ok) return;
        ++failures;
        line("FAIL %s: L=%d alu=%d %s\n", what, window, alu, gfx11 ? "gfx1151" : "gfx1201");
    }
};

// Tiles that block x of `blocks` owns when `items` M tiles share the X grid (kernel tile_range walk).
unsigned block_tiles(unsigned x, unsigned blocks, unsigned items, unsigned ntiles) {
    auto range = rt::tile_range(x, blocks, items);
    return range.first < ntiles ? 1 + (ntiles - 1 - range.first) / range.stride : 0;
}
}  // namespace

// counts[e] is the live route count of expert e. Every launch the host can plan for these routes,
// at every window, table count, device and ALU residency, must satisfy:
//   - the host item bound covers the live M tiles;
//   - with planned splits > 1, no block owns more than one live tile, so folding the surplus
//     Y-slice blocks of a live collapse (slice_block) cannot shorten the critical path;
//   - the device collapse never asks for more slices than the host planned.
// stats: [0] launches, [1] launches with planned splits > 1, [2] largest planned splits,
// [3] largest idle Y-slice block count after the live collapse.
extern "C" int qwen4_routed_checks(int rows, int groups, int projections, int bm, int paired, int experts,
                                   const int* counts, long long* stats, char* out, size_t cap) {
    Report report{out, cap};
    int routes = 0;
    unsigned items = 0;
    for (int e = 0; e < experts; ++e) {
        routes += counts[e];
        items += unsigned(counts[e] + bm - 1) / unsigned(bm);
    }
    const unsigned ntiles = unsigned(rows + 63) / 64;
    for (int i = 0; i < 4; ++i) stats[i] = 0;
    for (const auto& device : devices) {
        for (int window = 10; window <= 14; ++window) {
            for (int tables = 1; tables <= projections; ++tables) {
                const int bytes = rd::lds_bytes(window, tables, device.gfx11, false);
                for (int alu = 1; alu <= max_alu; ++alu) {
                    const int capacity = device.wgps * rd::blocks_per_wgp(alu, cu_lds, bytes);
                    if (!capacity) continue;
                    auto shape = rd::launch_shape(rows, routes, experts, projections, groups, bm, false, capacity,
                                                  device.wgps, bytes, device.gfx11, paired != 0);
                    ++stats[0];
                    report.check(items <= shape.items, "host item bound below live M tiles",
                                 window, alu, device.gfx11);
                    if (shape.splits <= 1) continue;
                    ++stats[1];
                    if (shape.splits > stats[2]) stats[2] = shape.splits;
                    unsigned most = 0;
                    for (unsigned x = 0; x < shape.blocks; ++x) {
                        unsigned owned = block_tiles(x, shape.blocks, items, ntiles);
                        most = owned > most ? owned : most;
                    }
                    report.check(most <= 1, "a block owns more than one live tile under planned Split-K",
                                 window, alu, device.gfx11);
                    auto spec = rt::make_split_cost_spec(groups, projections, rows, routes, device.wgps, capacity,
                                                         shape.splits, bytes, device.gfx11, paired != 0);
                    const int live = rt::choose_splits<true>(int64_t(items) * ntiles, spec);
                    report.check(live >= 1 && live <= shape.splits && (shape.splits % live) == 0,
                                 "live collapse outside the planned slices", window, alu, device.gfx11);
                    const long long idle = (long long)(shape.splits - live) * shape.blocks;
                    if (idle > stats[3]) stats[3] = idle;
                }
            }
        }
    }
    return report.failures;
}

// Dense one-projection launch at every window, device and ALU residency: canonical parts, a
// valid grid and the documented M tile. stats: [0] launches, [1] launches with splits > 1,
// [2] largest splits, [3] fewest blocks.
extern "C" int qwen4_dense_checks(int rows, int groups, int m, long long* stats, char* out, size_t cap) {
    Report report{out, cap};
    stats[0] = stats[1] = stats[2] = 0;
    stats[3] = -1;
    for (const auto& device : devices) {
        for (int window = 10; window <= 14; ++window) {
            const int bytes = rd::lds_bytes(window, 1, device.gfx11, false);
            for (int alu = 1; alu <= max_alu; ++alu) {
                const int capacity = device.wgps * rd::blocks_per_wgp(alu, cu_lds, bytes);
                if (!capacity) continue;
                for (int paired = 0; paired <= 1; ++paired) {
                    auto shape = rd::launch_shape(rows, m, 1, 1, groups, 0, false, capacity, device.wgps, bytes,
                                                  device.gfx11, paired != 0);
                    const int bm = (paired ? 8 : 16) * shape.mt;
                    ++stats[0];
                    report.check(shape.mt == rd::m_tiles_for(m, 1, 0, false, paired != 0) &&
                                 shape.items == unsigned((m + bm - 1) / bm), "dense M tile", window, alu, device.gfx11);
                    report.check(shape.parts == rt::canonical_parts(rows, groups) &&
                                 rt::valid_canonical_parts(shape.parts, groups, shape.splits, false),
                                 "dense canonical parts", window, alu, device.gfx11);
                    report.check(rt::valid_producer_grid(shape.blocks, shape.splits) && shape.items <= shape.blocks,
                                 "dense producer grid", window, alu, device.gfx11);
                    if (shape.splits > 1) ++stats[1];
                    if (shape.splits > stats[2]) stats[2] = shape.splits;
                    if (stats[3] < 0 || shape.blocks < stats[3]) stats[3] = shape.blocks;
                }
            }
        }
    }
    return report.failures;
}

// The fused top-k route kernel takes the most waves (one per token, up to 32) whose LDS fits 64 KiB,
// and 0 sends the call to the split path. Returns the wave count, or -1 if a rule fails.
extern "C" int qwen4_topk_waves(long long tokens, int experts, int top_k) {
    const int64_t routes = tokens * top_k;
    const int bins = experts + 1, waves = rt::topk_route_waves(tokens, routes, bins);
    const int most = tokens < rt::route_max_waves ? int(tokens) : rt::route_max_waves;
    auto fits = [&](int w) { return rt::topk_route_lds_bytes(w, routes, bins) <= rt::route_lds_bytes; };
    if (waves == 0) return fits(1) ? -1 : 0;
    return fits(waves) && waves <= most && (waves == most || !fits(waves + 1)) ? waves : -1;
}
