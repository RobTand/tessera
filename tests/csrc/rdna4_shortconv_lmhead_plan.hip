// Host plan of the dense BF16 and W4A4 launches for the LFM2.5 short_conv and LM-head shapes and the
// Qwen4 LM head, M = 1..32, on gfx1201 and gfx1151 occupancies. Each line is one launch. The checks
// follow the device mapping and fail the run: every (item, row tile, slice) runs exactly once, the
// canonical parts do not depend on M, and a persistent grid fills the resident slots.
#include "rdna_regdirect_a4.cuh"
#include "rdna_regdirect_bf16.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
namespace bf16 = tessera::rdna::regdirect_bf16;
namespace a4 = tessera::rdna::a4;
using tessera::rdna::canonical_parts;
using tessera::rdna::carry_planes_folded;
using tessera::rdna::default_llc_bytes;
using tessera::rdna::valid_canonical_parts;
using tessera::rdna::valid_producer_grid;

int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { ++failures; std::fprintf(stderr, "FAIL %s: ", #cond); \
    std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } } while (0)

struct Shape { const char* name; int rows; };
constexpr Shape shapes[] = {{"short_conv.in_proj", 6144}, {"short_conv.in_proj.role", 2048},
                            {"short_conv.out_proj", 2048}, {"lfm25.lm_head", 128000}, {"qwen4.lm_head", 248320}};
constexpr int batches[] = {1, 4, 8, 16, 32};
constexpr int cols = 2048, groups = cols / 16, window = 14, cu_lds = 65536;
struct Arch { const char* name; int wgps; bool gfx11; };
constexpr Arch arches[] = {{"gfx1201", 32, false}, {"gfx1151", 20, true}};
constexpr int alus[] = {4, 8, 12, 16};  // zero-LDS HIP occupancy per WGP across register budgets

// Count how many times the launch visits each (item, row tile, slice); return the busiest block's tiles.
struct Coverage { int64_t busy_blocks; int64_t most, least; };

template<class Visit>
Coverage cover(const char* family, const Shape& s, int m, int64_t items, int64_t tiles, int splits,
               unsigned blocks, Visit visit) {
    std::vector<int> seen(size_t(items * tiles * splits));
    Coverage c{0, 0, INT64_MAX};
    for (int y = 0; y < splits; ++y)
        for (unsigned x = 0; x < blocks; ++x) {
            int64_t n = 0;
            visit(x, y, [&](int64_t item, int64_t tile) {
                CHECK(item >= 0 && item < items && tile >= 0 && tile < tiles, "%s %s M=%d visit (%lld, %lld)",
                      family, s.name, m, (long long)item, (long long)tile);
                ++seen[size_t((item * tiles + tile) * splits + y)];
                ++n;
            });
            if (n) { ++c.busy_blocks; c.most = n > c.most ? n : c.most; c.least = n < c.least ? n : c.least; }
        }
    for (size_t i = 0; i < seen.size(); ++i)
        CHECK(seen[i] == 1, "%s %s M=%d tile %zu ran %d times", family, s.name, m, i, seen[i]);
    return c;
}

void bf16_plan(const Arch& a, int alu, const Shape& s, int m, int& parts_at_m1) {
    const int lds = bf16::table_bytes(window, 1);
    const int workgroups = bf16::resident_workgroups(alu, a.wgps, cu_lds, window, 1);
    const auto shape = bf16::launch_shape(s.rows, m, 1, 1, groups, 0, false, workgroups, a.wgps, lds, a.gfx11);
    const int64_t ntiles = (s.rows + 63) / 64;
    CHECK(shape.mt == (m <= 16 ? 1 : 2), "bf16 %s M=%d mt=%d", s.name, m, shape.mt);
    CHECK(shape.items == 1 && shape.tiles == ntiles, "bf16 %s M=%d items=%u tiles=%lld", s.name, m,
          shape.items, (long long)shape.tiles);
    CHECK(shape.parts == canonical_parts(s.rows, groups) && valid_canonical_parts(shape.parts, groups, shape.splits, false),
          "bf16 %s M=%d parts=%d splits=%d", s.name, m, shape.parts, shape.splits);
    CHECK(valid_producer_grid(shape.blocks, shape.splits) && shape.items <= shape.blocks,
          "bf16 %s M=%d blocks=%u splits=%d", s.name, m, shape.blocks, shape.splits);
    if (m == 1) parts_at_m1 = shape.parts;
    CHECK(shape.parts == parts_at_m1, "bf16 %s parts move with M: %d at M=1, %d at M=%d", s.name, parts_at_m1,
          shape.parts, m);
    const int planes = carry_planes_folded(shape.parts, shape.splits, false);
    const uint64_t carry = uint64_t(planes) * shape.blocks * shape.mt * 8 * bf16::launch_threads * sizeof(float);
    CHECK(carry <= default_llc_bytes(a.wgps), "bf16 %s M=%d carry %llu bytes", s.name, m, (unsigned long long)carry);
    // A tall head runs a persistent grid: one resident block per slot, each loading its table once.
    if (ntiles >= 2 * int64_t(workgroups))
        CHECK(shape.blocks == unsigned(workgroups) && shape.splits == 1, "bf16 %s M=%d persistent blocks=%u of %d",
              s.name, m, shape.blocks, workgroups);
    const auto c = cover("bf16", s, m, shape.items, ntiles, shape.splits, shape.blocks,
                         [&](unsigned x, int, auto visit) {
        const auto r = tessera::rdna::tile_range(x, shape.blocks, shape.items);
        for (int64_t tile = r.first; tile < ntiles; tile += r.stride) visit(r.item, tile);
    });
    CHECK(c.most - c.least <= 1, "bf16 %s M=%d unbalanced tiles per block %lld..%lld", s.name, m,
          (long long)c.least, (long long)c.most);
    std::printf("family=bf16 arch=%s alu=%d shape=%s rows=%d m=%d mt=%d parts=%d splits=%d blocks=%u tiles=%lld "
                "per_slice=%d carry_planes=%d busy_blocks=%lld tiles_per_block=%lld..%lld resident=%d lut_bytes=%d\n",
                a.name, alu, s.name, s.rows, m, shape.mt, shape.parts, shape.splits, shape.blocks,
                (long long)shape.tiles, shape.parts / shape.splits, planes, (long long)c.busy_blocks,
                (long long)c.least, (long long)c.most, workgroups, lds);
}

void a4_plan(const Arch& a, int alu, const Shape& s, int m, int& parts_at_m1) {
    auto occupancy = [&](int mt, bool) {
        return tessera::rdna::blocks_per_wgp(alu, cu_lds, int(a4::dynamic_lds_bytes(window, 1, mt, false)));
    };
    const auto shape = a4::launch_shape(s.rows, m, 1, 1, groups, 0, false, a.wgps, window, 1, a.gfx11, occupancy);
    const int64_t ntiles = (s.rows + 63) / 64, items = (m + 16 * shape.mt - 1) / (16 * shape.mt);
    CHECK(shape.mt == (m <= 16 ? 1 : 2), "a4 %s M=%d mt=%d", s.name, m, shape.mt);
    CHECK(shape.tiles == items * ntiles, "a4 %s M=%d tiles=%lld", s.name, m, (long long)shape.tiles);
    CHECK(shape.parts == canonical_parts(s.rows, groups) && valid_canonical_parts(shape.parts, groups, shape.splits, false),
          "a4 %s M=%d parts=%d splits=%d", s.name, m, shape.parts, shape.splits);
    CHECK(valid_producer_grid(shape.blocks, shape.splits), "a4 %s M=%d blocks=%u splits=%d", s.name, m,
          shape.blocks, shape.splits);
    if (m == 1) parts_at_m1 = shape.parts;
    CHECK(shape.parts == parts_at_m1, "a4 %s parts move with M: %d at M=1, %d at M=%d", s.name, parts_at_m1,
          shape.parts, m);
    const bool dense = a4::use_dense_kernel(false, false, shape.tiles, shape.blocks);
    const auto div = a4::make_fast_div(unsigned(ntiles) << 2);
    const auto c = cover("a4", s, m, items, ntiles, shape.splits, shape.blocks, [&](unsigned x, int y, auto visit) {
        if (dense) {
            const auto d = a4::dense_strip_421(x, unsigned(items), unsigned(ntiles), div);
            visit(d.item, d.tile);
            return;
        }
        const auto r = tessera::rdna::work_range(x, shape.blocks, unsigned(y), unsigned(shape.splits),
                                                 unsigned(shape.splits), unsigned(ntiles));
        for (int64_t flat = int64_t(r.item) * ntiles + r.first; flat < shape.tiles; flat += r.stride)
            visit(flat / ntiles, flat % ntiles);
    });
    const int planes = carry_planes_folded(shape.parts, shape.splits, false);
    std::printf("family=a4 arch=%s alu=%d shape=%s rows=%d m=%d mt=%d parts=%d splits=%d blocks=%u tiles=%lld "
                "per_slice=%d carry_planes=%d busy_blocks=%lld tiles_per_block=%lld..%lld resident=%d kernel=%s "
                "lut_bytes=%u\n",
                a.name, alu, s.name, s.rows, m, shape.mt, shape.parts, shape.splits, shape.blocks,
                (long long)shape.tiles, shape.parts / shape.splits, planes, (long long)c.busy_blocks,
                (long long)c.least, (long long)c.most, shape.split_capacity, dense ? "dense" : "persistent",
                a4::dynamic_lds_bytes(window, 1, shape.mt, false));
}
}  // namespace

int main() {
    for (const auto& a : arches)
        for (int alu : alus)
            for (const auto& s : shapes) {
                int bf16_parts = 0, a4_parts = 0;
                for (int m : batches) {
                    bf16_plan(a, alu, s, m, bf16_parts);
                    a4_plan(a, alu, s, m, a4_parts);
                }
            }
    // A role's output: 4 rows of 8 bytes, 24 bytes apart, at [100, 108) [124, 132) [148, 156) [172, 180).
    using tessera::rdna::rows_overlap;
    CHECK(!rows_overlap(100, 4, 24, 8, 0, 100) && !rows_overlap(100, 4, 24, 8, 180, 300), "disjoint storage");
    CHECK(!rows_overlap(100, 4, 24, 8, 108, 124) && !rows_overlap(100, 4, 24, 8, 156, 172), "a plane in a row gap");
    CHECK(rows_overlap(100, 4, 24, 8, 0, 101) && rows_overlap(100, 4, 24, 8, 107, 108) &&
          rows_overlap(100, 4, 24, 8, 108, 125) && rows_overlap(100, 4, 24, 8, 179, 180), "a plane over a row byte");
    CHECK(rows_overlap(100, 1, 64, 64, 163, 200) && !rows_overlap(100, 1, 64, 64, 164, 200), "a contiguous output");
    if (failures) std::fprintf(stderr, "%d failures\n", failures);
    return failures ? 1 : 0;
}
