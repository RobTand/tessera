"""Check two-term FP8 idle-row residual packing, WMMA partner derivation, Split-K invariants, and checker bounds."""
import os
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

import pytest

from tessera.errors import GrammarError

ROOT = Path(__file__).resolve().parents[1]
CSRC = ROOT / "src/tessera/serving/csrc"


@pytest.mark.parametrize("dtype_name", ["uint8", "float8_e4m3fn"])
def test_forward_passes_both_planes(monkeypatch, dtype_name):
    torch = pytest.importorskip("torch")
    from tessera import rdna_regdirect as rd

    dtype = getattr(torch, dtype_name)
    inputs = []
    monkeypatch.setattr(rd, "_extension", lambda _: SimpleNamespace(run=lambda _, planes, *args: inputs.append(planes)))
    monkeypatch.setattr(rd, "_weights", lambda *_: ())
    wire = SimpleNamespace(seeds=torch.empty(1, 1, 1), rows=3, window_bits=10)
    hi, lo = torch.arange(32, dtype=torch.uint8).reshape(2, 16).view(dtype).chunk(2)
    s_hi, s_lo, sw = torch.tensor([[0.31]]), torch.tensor([[0.0073]]), torch.ones(1, 1, 3)
    rd.forward(wire, None, sw, hi, s_hi)
    rd.forward(wire, None, sw, hi, s_hi, x_lo=lo, a_scale_lo=s_lo)
    single, pair = inputs
    for planes in (single, pair):
        assert torch.equal(planes[0], hi.view(torch.uint8))
        assert planes[1] is s_hi and planes[2] is sw
    assert len(single) == 3 and len(pair) == 5
    assert torch.equal(pair[3], lo.view(torch.uint8))
    assert pair[4] is s_lo


@pytest.mark.parametrize("change,field", [
    ("missing_x", "x_lo"), ("missing_scale", "a_scale_lo"),
    ("x_shape", "x_lo"), ("x_dtype", "x_lo"), ("x_device", "x_lo"), ("x_strides", "x_lo"),
    ("scale_shape", "a_scale_lo"), ("scale_dtype", "a_scale_lo"), ("scale_device", "a_scale_lo"),
    ("scale_strides", "a_scale_lo"), ("a_scale_strides", "scale"),
    ("both_scale_shapes", "scale"), ("both_scale_dtypes", "scale"),
])
def test_refuses_invalid_pair_before_build(monkeypatch, change, field):
    torch = pytest.importorskip("torch")
    from tessera import rdna_regdirect as rd

    monkeypatch.setattr(rd, "_extension", lambda _: pytest.fail("entered JIT before pair validation"))
    x = torch.zeros(2, 16, dtype=torch.uint8)
    scale = torch.ones(2, 1)
    lo = {"missing_x": None, "x_shape": x[:, :8], "x_dtype": x.view(torch.float8_e4m3fn),
          "x_device": x.to("meta"), "x_strides": x.T.contiguous().T}.get(change, x)
    if change == "both_scale_shapes":
        scale = scale.T
    if change == "both_scale_dtypes":
        scale = scale.half()
    if change == "a_scale_strides":
        scale = torch.ones(2, 2)[:, :1]
    s_lo = {"missing_scale": None, "scale_shape": scale.reshape(-1), "scale_dtype": scale.double(),
            "scale_device": scale.to("meta"), "scale_strides": torch.ones(2, 2)[:, :1]}.get(change, scale)
    with pytest.raises(GrammarError, match=field):
        rd.forward(None, None, None, x, scale, x_lo=lo, a_scale_lo=s_lo)


def test_wmma_row8_partner_contract(tmp_path):
    wmma_text = (CSRC / "rdna_wmma.cuh").read_text()
    regdirect_text = (CSRC / "rdna_regdirect.cu").read_text()

    for token in (
        "wmma_c_row8_partner",
        "verify_row8_partner",
        "static_assert(WmmaLayout<11>::verify_row8_partner())",
        "static_assert(WmmaLayout<12>::verify_row8_partner())",
        "wmma_c_row8_partner_value",
    ):
        assert token in wmma_text, f"rdna_wmma.cuh missing {token}"
    assert "wmma_c_row8_partner_value" in regdirect_text, "rdna_regdirect.cu must derive row+8 partner from rdna_wmma.cuh"
    assert not re.search(r"\bi\s*\^\s*4\b", regdirect_text), "rdna_regdirect.cu must not hardcode element xor 4"

    probe = tmp_path / "check_wmma_partner.cpp"
    binary = tmp_path / "check_wmma_partner"
    probe.write_text(
        '#include "rdna_wmma.cuh"\n'
        '#include <cassert>\n'
        'using tessera::rdna::WmmaLayout;\n'
        'template<int Gfx>\n'
        'static void verify() {\n'
        '    using L = WmmaLayout<Gfx>;\n'
        '    static_assert(L::verify_row8_partner());\n'
        '    bool seen[8][16] = {};\n'
        '    for (int lane = 0; lane < 32; ++lane) {\n'
        '        for (int e = 0; e < 8; ++e) {\n'
        '            auto p = L::wmma_c_row8_partner(lane, e);\n'
        '            assert(p.lane == (lane ^ L::row8_lane_xor));\n'
        '            assert(p.elem == (e ^ L::row8_elem_xor));\n'
        '            int row = L::wmma_c_row(lane, e);\n'
        '            int col = L::wmma_c_col(lane);\n'
        '            assert(L::wmma_c_col(p.lane) == col);\n'
        '            if (row < 8) {\n'
        '                assert(L::wmma_c_row(p.lane, p.elem) == row + 8);\n'
        '                assert(!seen[row][col]);\n'
        '                seen[row][col] = true;\n'
        '            } else {\n'
        '                assert(L::wmma_c_row(p.lane, p.elem) == row - 8);\n'
        '            }\n'
        '        }\n'
        '    }\n'
        '    for (int r = 0; r < 8; ++r)\n'
        '        for (int c = 0; c < 16; ++c)\n'
        '            assert(seen[r][c]);\n'
        '}\n'
        'int main() { verify<11>(); verify<12>(); return 0; }\n'
    )
    build = subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I", str(CSRC), str(probe), "-o", str(binary)],
        capture_output=True, text=True,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_split_paired_partials_invariant(tmp_path):
    cuh_text = (CSRC / "rdna_regdirect.cuh").read_text()
    cu_text = (CSRC / "rdna_regdirect.cu").read_text()

    for token in (
        "tile_uses_residual",
        "split_uses_paired_partials",
        "tile_available_for_pos",
        "static_assert(verify_split_paired_invariant())",
    ):
        assert token in cuh_text, f"rdna_regdirect.cuh missing {token}"
    # Host allocation, launch dispatch, kernel residual check, and paired reducer must share the same helpers.
    assert cu_text.count("split_uses_paired_partials(") >= 2
    assert "tile_uses_residual(" in cu_text
    assert "tile_available_for_pos(" in cu_text
    assert "alignof(float2)" in cu_text
    assert "kernel_impl<L, P, NT, MT, Dump, false>" in cu_text
    assert "kernel_impl<L, P, NT, 1, false, true>" in cu_text

    probe = tmp_path / "check_split_invariant.cpp"
    binary = tmp_path / "check_split_invariant"
    probe.write_text(
        '#include "rdna_regdirect.cuh"\n'
        '#include <cassert>\n'
        '#include <initializer_list>\n'
        'using namespace tessera::rdna::regdirect;\n'
        'int main() {\n'
        '    static_assert(verify_split_paired_invariant());\n'
        '    for (int mt : {1, 2, 4}) {\n'
        '        for (bool routed : {false, true}) {\n'
        '            for (int routes = 0; routes <= 64; ++routes) {\n'
        '                assert(!split_uses_paired_partials(false, mt, routes, routed));\n'
        '                assert(!tile_uses_residual(false, mt, routes));\n'
        '                bool paired = split_uses_paired_partials(true, mt, routes, routed);\n'
        '                if (mt != 1 || routes == 0) {\n'
        '                    assert(!paired);\n'
        '                    assert(!tile_uses_residual(true, mt, routes));\n'
        '                } else if (!routed) {\n'
        '                    assert(paired == (routes <= 8));\n'
        '                    assert(paired == tile_uses_residual(true, 1, routes));\n'
        '                } else {\n'
        '                    assert(paired);\n'
        '                    for (int avail = 1; avail <= routes; ++avail)\n'
        '                        if (tile_uses_residual(true, 1, avail)) assert(paired);\n'
        '                }\n'
        '            }\n'
        '        }\n'
        '    }\n'
        '    // Mixed routed Split-K case (counts = [8, 9, 15, 2], routes = 34 > 8, bm = 16, G = 35):\n'
        '    // launch_shape splits > 1 and paired partials MUST be active so experts 0 and 3 never overrun.\n'
        '    auto routed_split = launch_shape(67, 34, 4, 1, 35, 16, false, 256, 32);\n'
        '    assert(routed_split.mt == 1 && routed_split.splits > 1);\n'
        '    assert(split_uses_paired_partials(true, routed_split.mt, 34, true));\n'
        '    assert(!split_uses_paired_partials(false, routed_split.mt, 34, true));\n'
        '    // tile_available_for_pos must match kernel per-tile remaining count for every expert and route.\n'
        '    int begin = 0;\n'
        '    for (int count : {0, 1, 7, 8, 9, 15, 16, 17, 21, 24, 25, 32, 36}) {\n'
        '        int end = begin + count;\n'
        '        for (int local = 0; local < count; ++local) {\n'
        '            int tile = local / 16;\n'
        '            int expected_avail = count - 16 * tile;\n'
        '            assert(tile_available_for_pos(begin, end, begin + local) == expected_avail);\n'
        '        }\n'
        '        begin = end;\n'
        '    }\n'
        '    return 0;\n'
        '}\n'
    )
    build = subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I", str(CSRC), str(probe), "-o", str(binary)],
        capture_output=True, text=True,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_two_term_checker_gfx1201_strict_and_gfx1151_bounds():
    torch = pytest.importorskip("torch")
    from csrc import check_rdna_regdirect_two_term as checker

    # Post-#1960 routed tile-width rule: bm=16 iff peak <= 16.
    counts_mixed = [8, 9, 15, 2]
    ids_mixed = torch.repeat_interleave(torch.arange(len(counts_mixed)), torch.tensor(counts_mixed)).reshape(-1, 2)
    act_mixed = checker.active_rows(ids_mixed, len(counts_mixed), False, bm=16)
    assert int(act_mixed.sum()) == 10
    assert act_mixed[:8].all() and not act_mixed[8:32].any() and act_mixed[32:].all()
    assert int(checker.active_rows(ids_mixed, len(counts_mixed), False, bm=32).sum()) == 0
    assert int(checker.active_rows(torch.zeros((8, 1), dtype=torch.long), 1, True).sum()) == 8
    assert int(checker.active_rows(torch.zeros((9, 1), dtype=torch.long), 1, True).sum()) == 0

    oracle = checker.load_host_oracle()
    k = 112
    # Three output columns:
    #   col 0: exact 0.0 cancellation (mass > 0, dot == 0)
    #   col 1: small positive residual over large cancelling mass -> spans multiple BF16 ULPs on gfx1151
    #   col 2: strictly positive, zero cancellation (mass == dot, no negative zero)
    hi = torch.tensor([[6.0 if i % 2 == 0 else -6.0 for i in range(k)]], dtype=torch.float8_e4m3fn)
    lo = torch.tensor([[4.0 if i % 2 == 0 else -4.0 for i in range(k)]], dtype=torch.float8_e4m3fn)
    sh = torch.tensor([[0.25]])
    sl = torch.tensor([[1.0 / 512.0]])
    ids = torch.zeros((1, 1), dtype=torch.long)
    rw = torch.ones((1, 1))
    active = torch.tensor([True])

    for p in (1, 2):
        w = torch.zeros((1, p, 3, k), dtype=torch.float32)
        # Col 0: all +1 weights -> hi dot = 0 (mass = 672), lo dot = 0 (mass = 448).
        w[:, :, 0, :] = 1.0
        # Col 1: small positive residual over large cancelling mass -> spans multiple BF16 ULPs on gfx1151.
        w[:, :, 1, :] = 1.0
        w[:, :, 1, 0] = 2.0 ** -7
        w[:, :, 1, 1] = 0.0
        # Col 2: signs match hi/lo so every product is strictly positive -> mass == dot, no cancellation.
        w[:, :, 2, :] = torch.tensor([0.25 if i % 2 == 0 else -0.25 for i in range(k)])
        sw = torch.full((1, p, 3), 0.25)

        ref_1201 = checker.two_term_reference(
            w, sw, hi, sh, lo, sl, active, ids, rw, 0, 3.125,
            arch="gfx1201", splits=1, oracle=oracle, exp_device="cpu",
        )
        assert len(ref_1201) == 1
        want = ref_1201[0]

        ref_1151 = checker.two_term_reference(
            w, sw, hi, sh, lo, sl, active, ids, rw, 0, 3.125,
            arch="gfx1151", splits=1, oracle=oracle, exp_device="cpu",
        )
        assert len(ref_1151) == 3
        want_1151, bound_lo, bound_hi = ref_1151
        assert torch.equal(want_1151.view(torch.int16), want.view(torch.int16))
        # Col 0 and col 1 have nonzero cancellation bands; col 2 is exact (lo == hi == want).
        assert bound_lo[0, 0] < want[0, 0] < bound_hi[0, 0]
        assert bound_lo[0, 1] < want[0, 1] < bound_hi[0, 1]
        assert torch.equal(bound_lo[0, 2:3].view(torch.int16), want[0, 2:3].view(torch.int16))
        assert torch.equal(bound_hi[0, 2:3].view(torch.int16), want[0, 2:3].view(torch.int16))

        # Exact match passes on gfx1201 with zero banded comparisons.
        c_1201 = checker.Comparisons()
        c_1201.check(want, *ref_1201)
        assert c_1201.counts["exact_comparisons"] == 3 and c_1201.counts["banded_comparisons"] == 0

        # Build a realistic gfx1151 cancellation perturbation:
        # col 0 gets ~3.7e-8 on exact 0.0 cancellation; col 1 gets bound_hi (1+ BF16 ULP); col 2 stays exact.
        perturbed = want.clone()
        perturbed[0, 0] = torch.tensor(3.7e-8, dtype=torch.bfloat16) if p == 1 else bound_hi[0, 0]
        perturbed[0, 1] = bound_hi[0, 1]
        assert not torch.equal(perturbed.view(torch.int16), want.view(torch.int16))

        # gfx1201 must strictly reject the cancellation residual.
        with pytest.raises(AssertionError):
            checker.Comparisons().check(perturbed, *ref_1201)

        # gfx1151 accepts the in-bound cancellation residuals and reports exact vs banded separately.
        c_1151 = checker.Comparisons()
        c_1151.check(perturbed, *ref_1151)
        assert c_1151.counts["exact_comparisons"] == 1
        assert c_1151.counts["banded_comparisons"] == 2
        assert c_1151.counts["peak_bf16_ulps"] >= 1

        # Perturbations outside the derived gfx1151 bound must be rejected on every column.
        for col in range(3):
            too_high = want.clone()
            too_high[0, col] = torch.nextafter(bound_hi[0, col], torch.tensor(float("inf"), dtype=torch.bfloat16))
            with pytest.raises(AssertionError):
                checker.Comparisons().check(too_high, *ref_1151)
            too_low = want.clone()
            too_low[0, col] = torch.nextafter(bound_lo[0, col], torch.tensor(float("-inf"), dtype=torch.bfloat16))
            with pytest.raises(AssertionError):
                checker.Comparisons().check(too_low, *ref_1151)
