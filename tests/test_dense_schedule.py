"""Run the dense schedule on CPU with the same integer decoder as the GPU."""
import os
from pathlib import Path
import subprocess


def test_dense_schedule_capacity_and_item_order(tmp_path):
    header = Path(__file__).resolve().parents[1] / "src/tessera/serving/csrc/dense_schedule.cuh"
    assert header.is_file(), "the dense launcher has no shared capacity and item decoder"
    source = tmp_path / "schedule.cpp"
    source.write_text(r'''
#include "dense_schedule.cuh"
#include <cassert>
int main() {
    // A 512-row packed tile spans four 128-column blocks.
    constexpr int row = 7168 * 2, weights = 7168 * 64;
    constexpr int cache = 24 << 20, fit = 2048 * row + weights;
    assert(dense_sb_group_size(2048, 32, row, weights, fit) == 64);
    assert(dense_sb_group_size(2048, 32, row, weights, fit - 1) == 32);
    assert(dense_sb_group_size(2048, 32, row, weights, 1) == 1);
    for (int l2 : {0, -1})
        assert(dense_sb_group_size(2080, 32, row, weights, l2) == 65);
    for (int m : {1, 31, 32, 511, 512})
        assert(dense_sb_group_size(m, 32, row, weights, cache) == (m + 31) / 32);
    for (int m : {2048, 2080, 4096}) {
        assert(dense_sb_group_size(m, 32, row, weights, cache) == 27);
        assert(dense_sb_group_size(m, 64, row, weights, cache) == 13);
    }
    assert(dense_sb_group_size(0, 32, row, weights, 1) == 0);
    assert(dense_sb_group_size(1 << 24, 64, row, weights, cache) == 13);
    for (int nsb : {1, 2, 5, 17, 33, 64})
        for (int gs = 1; gs <= nsb; ++gs)
            for (int blocks : {1, 2, 7})
                for (int splits : {1, 2, 5}) {
                    int item = 0;
                    for (int first = 0; first < nsb; first += gs)
                        for (int nb = 0; nb < blocks; ++nb)
                            for (int sb = first; sb < nsb && sb < first + gs; ++sb)
                                for (int ks = 0; ks < splits; ++ks) {
                                    int n, s, k;
                                    dense_grouped_item(item++, blocks, nsb, splits, gs, n, s, k);
                                    assert(n == nb && s == sb && k == ks);
                                }
                    assert(item == nsb * blocks * splits);
                }
}
''')
    binary = tmp_path / "schedule"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-I", str(header.parent),
                    str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
