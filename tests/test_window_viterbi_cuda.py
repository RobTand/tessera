"""Verify the producer-only CUDA C++ fused window Viterbi kernels bit-for-bit."""
from __future__ import annotations

import shutil
import subprocess

import pytest
import torch

from tessera import window_viterbi as wv
from tessera.alphabet import BF16_GRID, E2M1_GRID, E4M3_GRID, tuple_grid
from tessera.encode import grid_vector_table, viterbi_window, window_table
from tessera.errors import GrammarError


def _require_cuda_ext():
    if not wv.fused_available():
        pytest.skip("CUDA C++ window_viterbi extension requires CUDA")
    status, payload = wv._cuda_ext_status(torch.device("cuda"))
    if status == "no_toolchain":
        pytest.skip(f"CUDA C++ window_viterbi toolchain unavailable: {payload}")
    assert status == "loaded", f"CUDA C++ window_viterbi extension failed to build: {payload!r}"
    return payload


def _a1_inputs(rate: int, rows: int, cols: int, seed: int, *, exact_bf16: bool):
    g = torch.Generator().manual_seed(seed)
    targets = torch.randn(rows, cols, generator=g).cuda()
    weights = (torch.rand(rows, cols, generator=g) + 0.5).cuda()
    if exact_bf16:
        if rate == 4:
            # BF16 shipping recipe uses a Gaussian channel sigma (default_channel_sigma ~ 1.0);
            # sigma=None on BF16_GRID stretches to the ~3.39e38 grid ceiling.
            wcodes = window_table(BF16_GRID, 14, sigma=1.0, seed=0, half=16, device="cuda")
            vectors = grid_vector_table(BF16_GRID, "cuda")[wcodes.long()].contiguous()
        else:
            wcodes = window_table(E4M3_GRID, 14, sigma=None, seed=0, half=16, device="cuda")
            vectors = grid_vector_table(E4M3_GRID, "cuda")[wcodes.long()].contiguous()
    else:
        vectors = torch.randn(1 << 14, 1, generator=g).cuda()
    return targets, vectors, weights


def _r7_inputs(rows: int, cols: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    k2 = tuple_grid(E2M1_GRID, 2)
    wcodes = window_table(k2, 14, sigma=None, seed=0, half=16, device="cuda").to(torch.uint8).contiguous()
    gvecs = grid_vector_table(k2, "cuda").contiguous()
    indexed = wv.IndexedWindowTable.from_codes(wcodes, gvecs)
    targets = torch.randn(rows, cols, generator=g).cuda()
    weights = (torch.rand(rows, cols, generator=g) + 0.5).cuda()
    return targets, indexed, weights


def test_cuda_ext_sass_has_zero_ffma_and_zero_spills():
    ext = _require_cuda_ext()
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not shutil.which(cuobjdump):
        pytest.skip("cuobjdump not available")
    out = subprocess.check_output([cuobjdump, "--dump-sass", ext.__file__], text=True)
    counts: dict[str, dict[str, int]] = {}
    fn = None
    for line in out.splitlines():
        if line.strip().startswith("Function :"):
            fn = line.split(":", 1)[1].strip()
            counts.setdefault(fn, dict(parsed=0, FFMA=0, LDL=0, STL=0))
            continue
        if fn is None or "/*" not in line:
            continue
        parts = line.split("*/", 1)[1].strip().split(None, 2)
        op = parts[1] if (parts and parts[0].startswith("@") and len(parts) > 1) else (parts[0] if parts else "")
        if not op:
            continue
        counts[fn]["parsed"] += 1
        for kind in ("FFMA", "LDL", "STL"):
            counts[fn][kind] += op.startswith(kind)
    assert any("viterbi_a1_kernel" in name for name in counts), "missing viterbi_a1_kernel in SASS dump"
    assert any("viterbi_r7_a2_u8_kernel" in name for name in counts), "missing viterbi_r7_a2_u8_kernel"
    assert sum(c["parsed"] for c in counts.values()) > 1000, "unexpectedly small SASS dump"
    offenders = {name: c for name, c in counts.items() if c["FFMA"] or c["LDL"] or c["STL"]}
    assert not offenders, f"SASS regression (FFMA/LDL/STL per function): {offenders}"


def test_cuda_bc_r4_moves_to_bc4_only_when_each_sm_gets_two_ctas():
    """The R=4 column split uses BC=2 below 8 * sm_count columns and BC=4 at or above it."""
    # Measured GB10 widths (48 SMs): BC=2 wins at 256 columns, BC=4 at 512.
    assert wv._cuda_bc("a1", 4, 256, 48) == 2
    assert wv._cuda_bc("a1", 4, 512, 48) == 4
    for sm, edge, below, narrow in (
        (1, 8, 2, 1),
        (48, 384, 2, 1),
        (132, 1056, 2, 1),
    ):
        assert wv._cuda_bc("a1", 4, edge, sm) == 4
        assert wv._cuda_bc("a1", 4, edge - 1, sm) == below
        assert wv._cuda_bc("a1", 4, sm - 1, sm) == narrow


def _a1_cols(rate: int, bc: int, sm: int) -> int:
    """A column count whose batch width selects ``bc`` for ``rate`` on ``sm`` SMs."""
    if bc == 1:
        return max(1, sm - 1)
    if bc == 2:
        return 2 * sm + 1
    return (4 * wv._A1_R4_BC4_MIN_CTAS_PER_SM if rate == 4 else 4) * sm + 5


def _a1_shape(monkeypatch, rate: int, bc: int, tail: bool) -> tuple[int, int]:
    """``(cols, chunk)`` that run the ``(rate, bc)`` specialization, with a 60-column tail batch."""
    dev = torch.device("cuda")
    sm = torch.cuda.get_device_properties(dev).multi_processor_count
    base = _a1_cols(rate, bc, sm)
    low = (1 << 14) >> rate
    # High-SM GPUs with small L2 (e.g. 108 SMs / 40 MiB L2) cap R=4 width below
    # 8 * sm under the default L2 budget; raise the test-local budget so the
    # fixture always reaches the intended (rate, bc) specialization.
    monkeypatch.setattr(wv, "_L2_BUDGET", max(wv._l2_budget(dev), base * 2 * low * 4))
    cols, chunk = (base + 60, base) if tail else (base, max(base, 512))
    width = wv._layout(dev, low, cols, chunk)[1]
    assert wv._cuda_bc("a1", rate, width, sm) == bc, (rate, bc, cols, chunk, width)
    return cols, chunk


#: Every (rate, bc) that ``viterbi_a1_fused`` dispatches; (4, 2), (4, 4), and (5, 4) are double-buffered.
_A1_SPECS = [(3, 1), (3, 2), (4, 1), (4, 2), (4, 4), (5, 1), (5, 2), (5, 4)]


@pytest.mark.parametrize("rate,bc,rows,exact_bf16,tail", [
    (3, 1, 1, True, False),     # steps == 1
    (3, 1, 32, True, False),
    (3, 2, 32, True, False),    # BF16 smem, full fan unroll, 2 CTAs/SM
    (3, 2, 32, False, False),   # non-BF16 FP32 table fallback
    (3, 2, 33, True, True),     # partial chunk tail
    (4, 1, 1, True, False),     # steps == 1
    (4, 1, 32, True, False),
    (4, 2, 1, False, False),    # double buffer, steps == 1
    (4, 2, 32, False, False),   # double buffer, odd transition count
    (4, 2, 33, True, False),    # double buffer, even transition count
    (4, 2, 33, False, True),    # double buffer + partial chunk tail
    (4, 4, 1, True, False),     # double buffer, steps == 1
    (4, 4, 32, True, False),    # double buffer, odd transition count
    (4, 4, 33, False, False),   # double buffer, even transition count
    (4, 4, 32, True, True),     # partial chunk tail
    (5, 1, 1, True, False),     # steps == 1
    (5, 2, 32, True, False),
    (5, 4, 1, True, False),     # double buffer, steps == 1
    (5, 4, 32, True, False),    # double buffer, odd transition count
    (5, 4, 33, True, False),    # double buffer, even transition count
    (5, 4, 32, False, False),   # non-BF16 FP32 table fallback
    (5, 4, 33, False, True),    # partial chunk tail
])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("graph", [False, True])
def test_cuda_a1_matches_reference_bit_for_bit(
    monkeypatch, rate, bc, rows, exact_bf16, tail, weighted, graph
):
    _require_cuda_ext()
    monkeypatch.delenv(wv._BEST_TILE_ENV, raising=False)
    monkeypatch.delenv(wv._SCAN_UNROLL_ENV, raising=False)
    monkeypatch.setenv(wv._GRAPH_ENV, "1" if graph else "0")
    wv.window_plan_cache_clear()

    cols, chunk = _a1_shape(monkeypatch, rate, bc, tail)
    targets, vectors, weights = _a1_inputs(rate, rows, cols, seed=rate * 100 + bc * 10 + rows + int(exact_bf16),
                                          exact_bf16=exact_bf16)
    w = weights if weighted else None
    assert wv._select_cuda_kind(targets.device, 14, rate, 1, False) == "a1"

    ref_st, ref_sse = viterbi_window(targets, vectors, 14, rate, weights=w, chunk=chunk, impl="reference")
    got_st, got_sse = viterbi_window(targets, vectors, 14, rate, weights=w, chunk=chunk, impl="fused")
    assert torch.equal(got_st, ref_st)
    assert got_sse.hex() == ref_sse.hex()


@pytest.mark.parametrize("rate,bc", _A1_SPECS)
@pytest.mark.parametrize("case,weighted", [
    ("nan-target", False), ("nan-target", True), ("big-target", False),
    ("-inf-weight", True), ("inf-table", False),
])
def test_cuda_a1_slow_path_matches_reference_at_every_specialization(monkeypatch, rate, bc, case, weighted):
    """Poison an odd step mid-run in a non-first column: the exact slow path, then the buffer flip."""
    _require_cuda_ext()
    monkeypatch.setenv(wv._GRAPH_ENV, "0")
    wv.window_plan_cache_clear()
    cols, chunk = _a1_shape(monkeypatch, rate, bc, False)
    rows = 8
    targets, vectors, weights = _a1_inputs(rate, rows, cols, seed=900 + rate * 10 + bc, exact_bf16=True)
    col = bc + 1 if bc > 1 else 1  # second CTA (its second column when bc > 1, sole column when bc == 1)
    if case == "nan-target":
        targets[3, col] = float("nan")
    elif case == "big-target":
        targets[3, col] = 1e20  # finite, outside the fast path's no-overflow bound
    elif case == "-inf-weight":
        weights[5, col] = -float("inf")
    else:
        vectors[2, 0] = float("inf")

    w = weights if weighted else None
    flag = torch.zeros((), device="cuda", dtype=torch.bool)
    ref_st, _ = viterbi_window(targets, vectors, 14, rate, weights=w, chunk=chunk,
                               impl="reference", want_sse=False)
    got_st, got_sse = viterbi_window(targets, vectors, 14, rate, weights=w, chunk=chunk,
                                     impl="fused", want_sse=False, nonfinite=flag)
    assert got_sse is None
    assert torch.equal(got_st, ref_st)
    assert flag.item() is True


@pytest.mark.parametrize("rows,cols,chunk", [
    (2, 7, 512),      # steps == 1, BC=1, BF=4
    (32, 33, 512),    # BC=1, BF=4
    (32, 65, 512),    # BC=2, BF=4
    (32, 205, 512),   # BC=4, BF=2 (width >= 4*sm_count on GB10)
    (32, 260, 200),   # BC=4, BF=2 + partial chunk tail (60 cols)
])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("graph", [False, True])
def test_cuda_r7_u8_matches_reference_bit_for_bit(monkeypatch, rows, cols, chunk, weighted, graph):
    _require_cuda_ext()
    monkeypatch.delenv(wv._BEST_TILE_ENV, raising=False)
    monkeypatch.delenv(wv._SCAN_UNROLL_ENV, raising=False)
    monkeypatch.setenv(wv._GRAPH_ENV, "1" if graph else "0")
    wv.window_plan_cache_clear()

    targets, indexed, weights = _r7_inputs(rows, cols, seed=700 + rows + cols)
    w = weights if weighted else None
    assert wv._select_cuda_kind(targets.device, 14, 7, 2, True) == "r7_u8"

    ref_st, ref_sse = viterbi_window(targets, indexed, 14, 7, weights=w, chunk=chunk, impl="reference")
    got_st, got_sse = viterbi_window(targets, indexed, 14, 7, weights=w, chunk=chunk, impl="fused")
    assert torch.equal(got_st, ref_st)
    assert got_sse.hex() == ref_sse.hex()


@pytest.mark.parametrize("rate,arity", [(4, 1), (3, 1), (5, 1), (7, 2)])
@pytest.mark.parametrize("case", [
    "square", "product", "last-step", "cumulative", "negative-cumulative",
    "nan-target", "inf-target", "-inf-target", "nan-table", "inf-table", "-inf-table",
    "nan-weight", "inf-weight", "-inf-weight",
])
@pytest.mark.parametrize("want_sse", [False, True])
def test_cuda_non_finite_matches_reference(monkeypatch, rate, arity, case, want_sse):
    _require_cuda_ext()
    monkeypatch.delenv(wv._BEST_TILE_ENV, raising=False)
    monkeypatch.delenv(wv._SCAN_UNROLL_ENV, raising=False)
    monkeypatch.setenv(wv._GRAPH_ENV, "0")
    wv.window_plan_cache_clear()

    rows = 4 * arity
    cols = 3
    targets = torch.zeros(rows, cols, device="cuda")
    weights = torch.ones_like(targets)
    if arity == 2:
        wcodes = torch.zeros(1 << 14, dtype=torch.uint8, device="cuda")
        wcodes[2] = 1
        gvecs = torch.zeros(256, 2, dtype=torch.float32, device="cuda")
        if case == "square":
            gvecs[1, 0] = 1e20
        elif case.endswith("-table"):
            gvecs[1, 0] = float(case.rsplit("-", 1)[0])
        table = wv.IndexedWindowTable.from_codes(wcodes, gvecs)
    else:
        table = torch.zeros(1 << 14, 1, dtype=torch.float32, device="cuda")
        if case == "square":
            table[2, 0] = 1e20
        elif case.endswith("-table"):
            table[2, 0] = float(case.rsplit("-", 1)[0])

    if case == "last-step":
        targets[-1, 0] = 1e20
    elif case == "product":
        targets[0, 0], weights[0, 0] = 1e19, -4.0
    elif case.endswith("cumulative"):
        targets[::arity, 0] = 1e19
        if case == "negative-cumulative":
            weights.neg_()
    elif case.endswith("-target"):
        targets[0, 0] = float(case.rsplit("-", 1)[0])
    elif case.endswith("-weight"):
        weights[0, 0] = float(case.rsplit("-", 1)[0])

    if want_sse:
        with pytest.raises(GrammarError, match="non-finite"):
            viterbi_window(targets, table, 14, rate, weights=weights, chunk=2, impl="fused")
    else:
        flag = torch.zeros((), device="cuda", dtype=torch.bool)
        ref_st, ref_sse = viterbi_window(targets, table, 14, rate, weights=weights, chunk=2,
                                         impl="reference", want_sse=False)
        got_st, got_sse = viterbi_window(targets, table, 14, rate, weights=weights, chunk=2,
                                         impl="fused", want_sse=False, nonfinite=flag)
        assert got_sse is None and ref_sse is None
        assert torch.equal(got_st, ref_st)
        assert flag.item() is True


def test_cuda_eager_path_handles_misaligned_table_view(monkeypatch):
    """A storage-offset-1 FP32 table view must stay aligned and bit-exact on eager dispatch."""
    _require_cuda_ext()
    monkeypatch.setenv(wv._GRAPH_ENV, "0")
    wv.window_plan_cache_clear()
    g = torch.Generator().manual_seed(42)
    targets = torch.randn(16, 12, generator=g).cuda()
    backing = torch.randn((1 << 14) + 1, 1, generator=g).cuda()
    unaligned = backing[1:]  # storage offset 1 -> data_ptr % 16 == 4
    assert unaligned.is_contiguous() and unaligned.data_ptr() % 16 != 0
    ref_st, ref_sse = viterbi_window(targets, unaligned, 14, 4, impl="reference")
    got_st, got_sse = viterbi_window(targets, unaligned, 14, 4, impl="fused")
    assert torch.equal(got_st, ref_st) and got_sse.hex() == ref_sse.hex()


def test_native_bindings_refuse_invalid_alignment_shape_and_overlap():
    ext = _require_cuda_ext()
    dev = torch.device("cuda")
    tuples = torch.zeros(4, 1, 4, dtype=torch.float32, device=dev)
    backing = torch.zeros((1 << 14) + 1, 1, dtype=torch.float32, device=dev)
    table = backing[:-1]
    unaligned = backing[1:]
    ctl = torch.tensor([0, 0, 4], dtype=torch.int32, device=dev)
    back = torch.zeros(4, 4, 512, dtype=torch.uint8, device=dev)
    states = torch.zeros(4, 4, dtype=torch.long, device=dev)
    fcost = torch.zeros(4, dtype=torch.float32, device=dev)

    with pytest.raises(RuntimeError, match="16-byte aligned"):
        ext.viterbi_a1_fused(tuples, None, unaligned, ctl, back, states, fcost, 4, 4, 1)
    with pytest.raises(RuntimeError, match="overlap"):
        ext.viterbi_a1_fused(tuples, None, table, ctl, back, states, tuples[0, 0], 4, 4, 1)
    with pytest.raises(RuntimeError, match="non-negated"):
        ext.viterbi_a1_fused(tuples, None, table, ctl._neg_view(), back, states, fcost, 4, 4, 1)
    with pytest.raises(RuntimeError, match="non-negated"):
        ext.viterbi_a1_fused(tuples, None, table, ctl, back._neg_view(), states, fcost, 4, 4, 1)
    with pytest.raises(RuntimeError, match="non-negated"):
        ext.viterbi_a1_fused(tuples, None, table, ctl, back, states._neg_view(), fcost, 4, 4, 1)
    with pytest.raises(RuntimeError, match="non-negated"):
        ext.viterbi_a1_fused(tuples, None, table, ctl, back, states, fcost._neg_view(), 4, 4, 1)
    with pytest.raises(RuntimeError, match="supports rate"):
        ext.viterbi_a1_fused(tuples, None, table, ctl, back, states, fcost, 6, 4, 1)
    tuples2 = torch.zeros((4, 2, 4), device=dev, dtype=torch.float32)
    codes = torch.zeros(1 << 14, device=dev, dtype=torch.uint8)
    vec2 = torch.zeros((256, 2), device=dev, dtype=torch.float32)
    back7 = torch.empty((4, 4, 128), device=dev, dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="non-negated"):
        ext.viterbi_r7_a2_u8_fused(tuples2, None, codes._neg_view(), vec2, ctl, back7, states, fcost, 4, 1)
    with pytest.raises(RuntimeError, match="non-negated"):
        ext.viterbi_r7_a2_u8_fused(tuples2, None, codes, vec2, ctl._neg_view(), back7, states, fcost, 4, 1)
    with pytest.raises(RuntimeError, match="non-negated"):
        ext.viterbi_r7_a2_u8_fused(tuples2, None, codes, vec2, ctl, back7._neg_view(), states, fcost, 4, 1)
    with pytest.raises(RuntimeError, match="non-negated"):
        ext.viterbi_r7_a2_u8_fused(tuples2, None, codes, vec2, ctl, back7, states._neg_view(), fcost, 4, 1)
    with pytest.raises(RuntimeError, match="non-negated"):
        ext.viterbi_r7_a2_u8_fused(tuples2, None, codes, vec2, ctl, back7, states, fcost._neg_view(), 4, 1)

    tuples2 = torch.zeros(4, 2, 4, dtype=torch.float32, device=dev)
    codes = torch.zeros(1 << 14, dtype=torch.uint8, device=dev)
    short_vec2 = torch.zeros(16, 2, dtype=torch.float32, device=dev)
    back7 = torch.zeros(4, 4, 128, dtype=torch.uint8, device=dev)
    with pytest.raises(RuntimeError, match=r"float32\[256, 2\]"):
        ext.viterbi_r7_a2_u8_fused(tuples2, None, codes, short_vec2, ctl, back7, states, fcost, 4, 1)


def test_indexed_window_table_isolation_and_inference_mode():
    with pytest.raises(ValueError, match="256"):
        wv.IndexedWindowTable.from_codes(torch.zeros(16, dtype=torch.uint8), torch.zeros(16, 2))
    with pytest.raises(ValueError, match="non-negated"):
        wv.IndexedWindowTable.from_codes(torch.zeros(16, dtype=torch.uint8)._neg_view(), torch.zeros(256, 2))
    with pytest.raises(TypeError, match="from_codes"):
        wv.IndexedWindowTable(object(), torch.zeros(16, dtype=torch.uint8), torch.zeros(256, 2))
    src_codes = torch.zeros(16, dtype=torch.uint8)
    src_vecs = torch.ones(256, 2)
    indexed = wv.IndexedWindowTable.from_codes(src_codes, src_vecs)
    assert indexed.shape == (16, 2)
    assert not hasattr(indexed, "vectors")
    # Mutating caller inputs (in-place or via NumPy alias) must not affect private copies.
    src_codes.numpy()[:] = 1
    src_vecs.numpy()[:] = 0.0
    mat = indexed.materialize()
    assert float(mat.sum()) == 32.0
    # Mutating a materialised copy (including via NumPy view) cannot mutate the authoritative table.
    mat.numpy()[:] = 9.0
    assert float(indexed.materialize().sum()) == 32.0
    # Must work cleanly under torch.inference_mode() (no _version reads).
    with torch.inference_mode():
        inf_codes = torch.zeros(16, dtype=torch.uint8)
        inf_vecs = torch.ones(256, 2)
        inf_tbl = wv.IndexedWindowTable.from_codes(inf_codes, inf_vecs)
        st, sse = viterbi_window(torch.zeros(4, 2), inf_tbl, 4, 2, impl="reference")
        assert st.shape == (2, 2) and sse == 8.0


def test_cuda_r7_u8_works_under_inference_mode(monkeypatch):
    _require_cuda_ext()
    monkeypatch.setenv(wv._GRAPH_ENV, "0")
    wv.window_plan_cache_clear()
    with torch.inference_mode():
        targets, indexed, weights = _r7_inputs(16, 17, seed=901)
        ref_st, ref_sse = viterbi_window(targets, indexed, 14, 7, weights=weights, impl="reference")
        got_st, got_sse = viterbi_window(targets, indexed, 14, 7, weights=weights, impl="fused")
    assert torch.equal(got_st, ref_st)
    assert got_sse.hex() == ref_sse.hex()
