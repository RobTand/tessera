"""Verify the producer-only CUDA C++ fused window Viterbi kernels bit-for-bit."""
from __future__ import annotations

import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import torch

from tessera import window_viterbi as wv
from tessera.alphabet import BF16_GRID, E2M1_GRID, E4M3_GRID, tuple_grid
from tessera.encode import grid_vector_table, viterbi_window, window_table
from tessera.errors import GrammarError


def _kernel_table() -> dict[str, dict[int, set[int]]]:
    """``{kind: {rate: {bc}}}`` read from the dispatch chains in ``window_viterbi.cu``.

    The binding a chain sits in names the kind (``viterbi_<kind>_fused``), and each
    ``rate == R && bc == B`` arm is one compiled launch shape.  An arm Python routes to
    and the binding lacks is a hard launch refusal on the GPU, never a Triton fallback.
    """
    src = wv._cuda_source_path().read_text()
    table: dict[str, dict[int, set[int]]] = {}
    for kind, body in re.findall(r"^void viterbi_(\w+)_fused\((.*?)^}", src, re.M | re.S):
        for rate, bc in re.findall(r"rate == (\d+) && bc == (\d+)", body):
            table.setdefault(kind, {}).setdefault(int(rate), set()).add(int(bc))
    return table


_TABLE = _kernel_table()
_ARITY = {"a1": 1, "a2_u8": 2}
#: Every compiled launch shape, as ``(kind, rate, bc)``.
_LAUNCHES = sorted((kind, rate, bc) for kind, rates in _TABLE.items()
                   for rate, bcs in rates.items() for bc in bcs)
#: From R = 1 (q256 256 dense, 128 indexed) to the window width for dense BF16 and to
#: the indexed E2M1 pair's eight payload bits.
_LADDER = {
    "a1": range(1, min(14, BF16_GRID.payload_bits) + 1),
    "a2_u8": range(1, tuple_grid(E2M1_GRID, 2).payload_bits + 1),
}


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
        if rate == 4 or rate > E4M3_GRID.payload_bits:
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


def _a2_codes():
    k2 = tuple_grid(E2M1_GRID, 2)
    wcodes = window_table(k2, 14, sigma=None, seed=0, half=16, device="cuda").to(torch.uint8).contiguous()
    return wcodes, grid_vector_table(k2, "cuda").contiguous()


def _a2_inputs(rows: int, cols: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    indexed = wv.IndexedWindowTable.from_codes(*_a2_codes())
    targets = torch.randn(rows, cols, generator=g).cuda()
    weights = (torch.rand(rows, cols, generator=g) + 0.5).cuda()
    return targets, indexed, weights


def _inputs(kind: str, rate: int, steps: int, cols: int, seed: int):
    """Use the scalar shipping tables or indexed E2M1 pairs."""
    if kind == "a1":
        return _a1_inputs(rate, steps, cols, seed, exact_bf16=True)
    return _a2_inputs(2 * steps, cols, seed)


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
    assert any("viterbi_fan_kernel" in name for name in counts), "missing viterbi_fan_kernel"
    assert any("viterbi_wide_kernel" in name for name in counts), "missing viterbi_wide_kernel"
    assert sum(c["parsed"] for c in counts.values()) > 1000, "unexpectedly small SASS dump"
    offenders = {name: c for name, c in counts.items() if c["FFMA"] or c["LDL"] or c["STL"]}
    assert not offenders, f"SASS regression (FFMA/LDL/STL per function): {offenders}"


def test_cuda_kernels_cover_the_whole_l14_ladder(monkeypatch):
    """Every ladder rate routes to a CUDA C++ kernel when the extension loads."""
    monkeypatch.setattr(wv, "_cuda_ext", lambda device: object())
    monkeypatch.delenv(wv._BEST_TILE_ENV, raising=False)
    monkeypatch.delenv(wv._SCAN_UNROLL_ENV, raising=False)
    missing = [(kind, rate) for kind, rates in _LADDER.items() for rate in rates
               if wv._select_cuda_kind(torch.device("cpu"), 14, rate, _ARITY[kind], True) != kind]
    assert not missing, f"ladder rates left on Triton: {missing}"


@pytest.mark.parametrize("impl,window_bits,native,cap,unroll,expected", [
    ("auto", 14, True, None, None, "fused"),
    ("auto", 14, False, None, None, "reference"),
    ("auto", 12, True, None, None, "reference"),
    ("auto", 14, True, None, "2", "reference"),
    ("auto", 14, True, "11", None, "reference"),
    ("auto", 14, True, "eight", None, "error"),
    ("fused", 14, True, "eight", None, "fused"),
])
def test_high_rate_public_dispatch(monkeypatch, impl, window_bits, native, cap, unroll, expected):
    class CudaTarget(torch.Tensor):
        is_cuda = True  # Exercise CUDA dispatch with CPU storage for the reference.

    targets = torch.zeros(1, 1).as_subclass(CudaTarget)
    vectors = torch.zeros(1 << window_bits, 1)
    fused = object()
    monkeypatch.setattr(wv, "fused_available", lambda device=None: True)
    monkeypatch.setattr(wv, "_cuda_ext", lambda device: fused if native else None)
    monkeypatch.setattr(wv, "viterbi_window_fused", lambda *args, **kwargs: fused)
    for key, value in (("TESSERA_WINDOW_FUSED_MAX_RATE", cap), (wv._SCAN_UNROLL_ENV, unroll)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    monkeypatch.delenv(wv._BEST_TILE_ENV, raising=False)
    for rate in range(12, window_bits + 1):
        if expected == "error":
            with pytest.raises(GrammarError, match="TESSERA_WINDOW_FUSED_MAX_RATE='eight'"):
                viterbi_window(targets, vectors, window_bits, rate, impl=impl)
        else:
            result = viterbi_window(targets, vectors, window_bits, rate, impl=impl)
            route = "fused" if result is fused else "reference"
            assert route == expected, f"L={window_bits} R={rate}: expected {expected}, got {route}"


def test_cuda_routing_agrees_with_the_compiled_launch_shapes(monkeypatch):
    """Python routes exactly the (kind, rate) arms the bindings compile, and ``_cuda_bc``
    reaches exactly their ``bc`` arms at every width: a shape routed to a missing arm is
    a hard launch refusal, and a compiled arm nothing reaches is dead code."""
    monkeypatch.setattr(wv, "_cuda_ext", lambda device: object())
    monkeypatch.delenv(wv._BEST_TILE_ENV, raising=False)
    monkeypatch.delenv(wv._SCAN_UNROLL_ENV, raising=False)
    cpu = torch.device("cpu")
    for kind, arity in _ARITY.items():
        for rate in range(1, 16):
            routed = wv._select_cuda_kind(cpu, 14, rate, arity, True)
            assert routed == (kind if rate in _TABLE.get(kind, {}) else None), (kind, rate, routed)
            assert wv._select_cuda_kind(cpu, 12, rate, arity, True) is None
    assert all(wv._select_cuda_kind(cpu, 14, rate, 2, False) is None for rate in range(1, 16)), \
        "a dense arity-2 table has no CUDA C++ kernel"
    for kind, rate in {(kind, rate) for kind, rate, _ in _LAUNCHES}:
        reached = {sm: {wv._cuda_bc(kind, rate, width, sm) for width in range(1, 32 * sm + 2)}
                   for sm in (1, 48, 132)}
        assert all(bcs <= _TABLE[kind][rate] for bcs in reached.values()), (kind, rate, reached)
        assert set().union(*reached.values()) == _TABLE[kind][rate], (kind, rate, reached)


def test_cuda_plan_packs_backpointers_as_the_kernels_read_them(monkeypatch):
    """Check the native ABI and the pre-allocation charge against actual meta tensors."""
    monkeypatch.setattr(wv, "_cuda_ext", lambda device: object())
    monkeypatch.setattr(wv, "_L2_BUDGET", 1 << 30)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(multi_processor_count=48))
    for kind, rates in _LADDER.items():
        arity = _ARITY[kind]
        for rate in rates:
            charges = []
            plan = wv._WindowPlan(device=torch.device("meta"), rows=4 * arity, cols=8, arity=arity,
                                  size=1 << 14, rate=rate, chunk=512, has_weights=True,
                                  owns_input=True, cuda_kind=kind, gvec_rows=256, reserve=charges.append)
            low = (1 << 14) >> rate
            expected_dtype = torch.int16 if rate > 8 else torch.uint8
            assert plan.back.dtype == expected_dtype, (kind, rate)
            # R bits through R = 2, a nibble through R = 4, a byte through R = 8, then 16 bits.
            bits = rate if rate <= 2 else 4 if rate <= 4 else 8 if rate <= 8 else 16
            assert tuple(plan.back.shape[:2]) == (8, 4), (kind, rate)
            assert plan.back.shape[2] * plan.back.element_size() == low * bits // 8, (kind, rate)
            row_bytes = plan.back.nbytes // (8 * 4)
            assert wv._back_row_bytes(kind, 1 << rate, low) == row_bytes
            allocated = sum(t.nbytes for slot in plan.__slots__
                            if isinstance(t := getattr(plan, slot), torch.Tensor))
            assert charges == [allocated] and plan.buffer_bytes == allocated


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


def test_cuda_smem_optin_gates_low_rate_routing_and_bc(monkeypatch):
    """Per-block opt-in shared memory gates native routing and caps BC (e.g. Turing 64 KiB)."""
    monkeypatch.setattr(wv, "_cuda_ext", lambda device: object())
    monkeypatch.delenv(wv._BEST_TILE_ENV, raising=False)
    monkeypatch.delenv(wv._SCAN_UNROLL_ENV, raising=False)
    cuda0 = torch.device("cuda", 0)
    # Turing (sm_75): 65,536 B opt-in fits a1 R=1 (64 KiB) and a2_u8 R=2 BC=1 (50 KiB),
    # but refuses a2_u8 R=1 (82 KiB -> Triton fallback) and caps a2_u8 R=2 to BC=1.
    turing = SimpleNamespace(multi_processor_count=40, shared_memory_per_block=49152,
                             shared_memory_per_block_optin=65536)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: turing)
    assert wv._select_cuda_kind(cuda0, 14, 1, 1, False) == "a1"
    assert wv._select_cuda_kind(cuda0, 14, 1, 2, True) is None
    assert wv._select_cuda_kind(cuda0, 14, 2, 2, True) == "a2_u8"
    assert wv._cuda_bc("a2_u8", 2, 512, turing.multi_processor_count,
                       max_smem=wv._device_max_smem_optin(cuda0)) == 1
    # Ampere / Blackwell: 101,376 B opt-in admits every low-rate arm including BC=2.
    ampere = SimpleNamespace(multi_processor_count=48, shared_memory_per_block=49152,
                             shared_memory_per_block_optin=101376)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: ampere)
    assert wv._select_cuda_kind(cuda0, 14, 1, 1, False) == "a1"
    assert wv._select_cuda_kind(cuda0, 14, 1, 2, True) == "a2_u8"
    assert wv._select_cuda_kind(cuda0, 14, 2, 2, True) == "a2_u8"
    assert wv._cuda_bc("a2_u8", 2, 512, ampere.multi_processor_count,
                       max_smem=wv._device_max_smem_optin(cuda0)) == 2


def _cols_for(kind: str, rate: int, bc: int, sm: int) -> int:
    """A column count whose batch width (including persistent-plan rounding) selects ``bc``."""
    if bc == 1:
        if sm <= 1:
            return 1
        # Keep the largest power of two strictly below sm so _plan_cols rounding stays at bc=1.
        return 1 << ((sm - 1).bit_length() - 1)
    if bc == 2:
        return 2 * sm + 1
    return (4 * wv._A1_R4_BC4_MIN_CTAS_PER_SM if (kind, rate) == ("a1", 4) else 4) * sm + 5


def _shape(monkeypatch, kind: str, rate: int, bc: int, tail: bool) -> tuple[int, int]:
    """``(cols, chunk)`` that run the ``(kind, rate, bc)`` launch shape, with a 60-column tail batch."""
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    sm = props.multi_processor_count
    max_smem = wv._device_max_smem_optin(dev)
    base = _cols_for(kind, rate, bc, sm)
    low = (1 << 14) >> rate
    # High-SM GPUs with small L2 (e.g. 108 SMs / 40 MiB L2) cap R=4 width below
    # 8 * sm under the default L2 budget; raise the test-local budget so the
    # fixture always reaches the intended (rate, bc) specialization.
    cols, chunk = (base + 60, base) if tail else (base, max(base, 512))
    plan_cols = wv._plan_cols(cols, chunk)
    monkeypatch.setattr(wv, "_L2_BUDGET", max(wv._l2_budget(dev), max(base, plan_cols) * 2 * low * 4))
    for w_cols in (cols, plan_cols):
        width = wv._layout(dev, low, w_cols, chunk)[1]
        assert wv._cuda_bc(kind, rate, width, sm, max_smem=max_smem) == bc, (
            kind, rate, bc, cols, plan_cols, chunk, width
        )
    return cols, chunk


@pytest.mark.parametrize("rate,bc,rows,exact_bf16,tail", [
    (1, 1, 1, True, False),     # 1-bit traceback, steps == 1
    (1, 1, 32, True, False),    # dynamic double buffer, odd transition count
    (1, 1, 33, False, True),    # even transition count + partial chunk tail
    (2, 1, 33, True, False),    # 2-bit traceback, double buffer
    (2, 2, 32, False, True),    # 2-bit traceback, single buffer + partial chunk tail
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
] + [(rate, bc, 3, False, True) for kind, rate, bc in _LAUNCHES if kind == "a1" and rate > 8])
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

    cols, chunk = _shape(monkeypatch, "a1", rate, bc, tail)
    targets, vectors, weights = _a1_inputs(rate, rows, cols, seed=rate * 100 + bc * 10 + rows + int(exact_bf16),
                                          exact_bf16=exact_bf16)
    w = weights if weighted else None
    assert wv._select_cuda_kind(targets.device, 14, rate, 1, False) == "a1"

    ref_st, ref_sse = viterbi_window(targets, vectors, 14, rate, weights=w, chunk=chunk, impl="reference")
    got_st, got_sse = viterbi_window(targets, vectors, 14, rate, weights=w, chunk=chunk, impl="fused")
    assert torch.equal(got_st, ref_st)
    assert got_sse.hex() == ref_sse.hex()


@pytest.mark.parametrize("kind,rate,bc", _LAUNCHES)
@pytest.mark.parametrize("steps,tail", [
    (1, False),     # the final step alone
    (32, False),    # odd transition count
    (33, True),     # even transition count + partial chunk tail
])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("graph", [False, True])
def test_cuda_launch_shape_matches_reference_bit_for_bit(
    monkeypatch, kind, rate, bc, steps, tail, weighted, graph
):
    """Every compiled launch shape on shipping-grid tables, whose repeated entries tie."""
    _require_cuda_ext()
    monkeypatch.delenv(wv._BEST_TILE_ENV, raising=False)
    monkeypatch.delenv(wv._SCAN_UNROLL_ENV, raising=False)
    monkeypatch.setenv(wv._GRAPH_ENV, "1" if graph else "0")
    wv.window_plan_cache_clear()

    cols, chunk = _shape(monkeypatch, kind, rate, bc, tail)
    targets, table, weights = _inputs(kind, rate, steps, cols, seed=700 + rate * 10 + bc + steps)
    w = weights if weighted else None
    assert wv._select_cuda_kind(targets.device, 14, rate, _ARITY[kind], kind == "a2_u8") == kind

    ref_st, ref_sse = viterbi_window(targets, table, 14, rate, weights=w, chunk=chunk, impl="reference")
    got_st, got_sse = viterbi_window(targets, table, 14, rate, weights=w, chunk=chunk, impl="fused")
    assert torch.equal(got_st, ref_st)
    assert got_sse.hex() == ref_sse.hex()


@pytest.mark.parametrize("kind,rate,bc", _LAUNCHES)
@pytest.mark.parametrize("case,weighted", [
    ("nan-target", False), ("nan-target", True), ("big-target", False),
    ("-inf-weight", True), ("inf-table", False),
])
def test_cuda_slow_path_matches_reference_at_every_launch_shape(monkeypatch, kind, rate, bc, case, weighted):
    """Poison an odd step mid-run in a non-first column: the exact slow path, then the buffer flip."""
    _require_cuda_ext()
    monkeypatch.setenv(wv._GRAPH_ENV, "0")
    wv.window_plan_cache_clear()
    cols, chunk = _shape(monkeypatch, kind, rate, bc, False)
    arity = _ARITY[kind]
    steps = 8
    col = bc + 1 if bc > 1 else 1  # second CTA (its second column when bc > 1, sole column when bc == 1)
    if kind == "a1":
        targets, table, weights = _a1_inputs(rate, steps, cols, seed=900 + rate * 10 + bc, exact_bf16=True)
        if case == "inf-table":
            table[-1, 0] = float("inf")  # unreachable at the first step when R < L
    else:
        targets, _, weights = _a2_inputs(arity * steps, cols, seed=900 + rate * 10 + bc)
        wcodes, gvecs = _a2_codes()
        if case == "inf-table":
            gvecs[int(wcodes[2]), 0] = float("inf")
        table = wv.IndexedWindowTable.from_codes(wcodes, gvecs)
    row = arity * 3  # step 3
    if case == "nan-target":
        targets[row, col] = float("nan")
    elif case == "big-target":
        targets[row, col] = 1e20  # finite, outside the fast path's no-overflow bound
    elif case == "-inf-weight":
        weights[arity * 5, col] = -float("inf")

    w = weights if weighted else None
    flag = torch.zeros((), device="cuda", dtype=torch.bool)
    ref_st, _ = viterbi_window(targets, table, 14, rate, weights=w, chunk=chunk,
                               impl="reference", want_sse=False)
    got_st, got_sse = viterbi_window(targets, table, 14, rate, weights=w, chunk=chunk,
                                     impl="fused", want_sse=False, nonfinite=flag)
    assert got_sse is None
    assert torch.equal(got_st, ref_st)
    assert flag.item() is True


@pytest.mark.parametrize("rate,arity", sorted({(rate, _ARITY[kind]) for kind, rate, _ in _LAUNCHES}))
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


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_r14_first_state_at_rounded_cost_tie(monkeypatch, device):
    # Step 0 has two nearest states above 255. At steps 1 and 2 the smaller
    # branch cost at those states ties state 0 after FP32 path addition.
    if device == "cuda":
        _require_cuda_ext()
    table = torch.zeros(1 << 14, 1, device=device)
    table[1023:1025] = 1
    targets = torch.tensor([[65536.], [1.], [1.]], device=device)
    ref, sse = viterbi_window(targets, table, 14, 14, impl="reference")
    assert ref[:, 0].tolist() == [1023, 0, 0]
    assert sse == 4_294_836_224.0  # 65535 squared, rounded to FP32
    if device == "cuda":
        monkeypatch.setenv(wv._GRAPH_ENV, "1")
        assert wv._select_cuda_kind(targets.device, 14, 14, 1, False) == "a1"
        states, cost = viterbi_window(targets, table, 14, 14, impl="fused")
        assert torch.equal(states, ref) and cost.hex() == sse.hex()


@pytest.mark.parametrize("rate", range(9, 15))
@pytest.mark.parametrize("bc", [1, 2, 4])
def test_high_rate_graph_replays_each_column_cost_and_tail(rate, bc):
    ext = _require_cuda_ext()
    steps, cols, nmax = 3, 7, 5
    targets, table, weights = _a1_inputs(rate, steps, cols, seed=rate, exact_bf16=False)
    ctl = torch.tensor([0, 0, nmax], device="cuda", dtype=torch.int32)
    back = torch.empty(nmax, steps, 1 << (14 - rate), device="cuda", dtype=torch.int16)
    states = torch.empty(steps, nmax, device="cuda", dtype=torch.int64)
    costs = torch.empty(nmax, device="cuda")

    def launch():
        ext.viterbi_a1_fused(targets[:, None], weights[:, None], table, ctl,
                            back, states, costs, rate, nmax, bc)

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for goff, loff, count in ((0, 0, nmax), (4, 1, 3)):
        states.fill_(-2)
        costs.fill_(-2)
        back.fill_(-2)
        ctl.copy_(torch.tensor([goff, loff, count], dtype=torch.int32))
        graph.replay()
        for c in range(nmax):
            if loff <= c < loff + count:
                j = goff + c - loff
                ref, sse = viterbi_window(targets[:, j:j + 1], table, 14, rate,
                                          weights=weights[:, j:j + 1], impl="reference")
                assert torch.equal(states[:, c], ref[:, 0])
                assert costs[c].item().hex() == sse.hex()
            else:
                assert (states[:, c] == -2).all() and costs[c].item() == -2
                assert (back[c] == -2).all()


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
        ext.viterbi_a1_fused(tuples, None, table, ctl, back, states, fcost, 0, 4, 1)
    with pytest.raises(RuntimeError, match="back shape mismatch"):
        ext.viterbi_a1_fused(tuples, None, table, ctl, back, states, fcost, 6, 4, 1)
    with pytest.raises(RuntimeError, match="int16"):
        ext.viterbi_a1_fused(tuples, None, table, ctl, back[:, :, :1].contiguous(), states, fcost, 14, 4, 1)
    tuples2 = torch.zeros((4, 2, 4), device=dev, dtype=torch.float32)
    codes = torch.zeros(1 << 14, device=dev, dtype=torch.uint8)
    vec2 = torch.zeros((256, 2), device=dev, dtype=torch.float32)
    back7 = torch.empty((4, 4, 128), device=dev, dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="non-negated"):
        ext.viterbi_a2_u8_fused(tuples2, None, codes._neg_view(), vec2, ctl, back7, states, fcost, 7, 4, 1)
    with pytest.raises(RuntimeError, match="non-negated"):
        ext.viterbi_a2_u8_fused(tuples2, None, codes, vec2, ctl._neg_view(), back7, states, fcost, 7, 4, 1)
    with pytest.raises(RuntimeError, match="non-negated"):
        ext.viterbi_a2_u8_fused(tuples2, None, codes, vec2, ctl, back7._neg_view(), states, fcost, 7, 4, 1)
    with pytest.raises(RuntimeError, match="non-negated"):
        ext.viterbi_a2_u8_fused(tuples2, None, codes, vec2, ctl, back7, states._neg_view(), fcost, 7, 4, 1)
    with pytest.raises(RuntimeError, match="non-negated"):
        ext.viterbi_a2_u8_fused(tuples2, None, codes, vec2, ctl, back7, states, fcost._neg_view(), 7, 4, 1)
    with pytest.raises(RuntimeError, match="supports rate"):
        ext.viterbi_a2_u8_fused(tuples2, None, codes, vec2, ctl, back7, states, fcost, 9, 4, 1)
    with pytest.raises(RuntimeError, match="back shape mismatch"):
        ext.viterbi_a2_u8_fused(tuples2, None, codes, vec2, ctl, back7, states, fcost, 4, 4, 1)
    nibble_backing = torch.zeros(4 * 4 * 512 + 1, device=dev, dtype=torch.uint8)
    odd_back4 = nibble_backing[1:].view(4, 4, 512)
    with pytest.raises(RuntimeError, match="2-byte aligned"):
        ext.viterbi_a2_u8_fused(tuples2, None, codes, vec2, ctl, odd_back4, states, fcost, 4, 4, 1)

    short_vec2 = torch.zeros(16, 2, dtype=torch.float32, device=dev)
    with pytest.raises(RuntimeError, match=r"float32\[256, 2\]"):
        ext.viterbi_a2_u8_fused(tuples2, None, codes, short_vec2, ctl, back7, states, fcost, 7, 4, 1)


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


@pytest.mark.parametrize("rate", sorted(_TABLE.get("a2_u8", {})))
def test_cuda_a2_u8_works_under_inference_mode(monkeypatch, rate):
    _require_cuda_ext()
    monkeypatch.setenv(wv._GRAPH_ENV, "0")
    wv.window_plan_cache_clear()
    with torch.inference_mode():
        targets, indexed, weights = _a2_inputs(16, 17, seed=901 + rate)
        ref_st, ref_sse = viterbi_window(targets, indexed, 14, rate, weights=weights, impl="reference")
        got_st, got_sse = viterbi_window(targets, indexed, 14, rate, weights=weights, impl="fused")
    assert torch.equal(got_st, ref_st)
    assert got_sse.hex() == ref_sse.hex()


@pytest.mark.parametrize("kind,rate", [("a1", 1), ("a1", 2), ("a2_u8", 1), ("a2_u8", 2)])
@pytest.mark.parametrize("weighted", [False, True])
def test_cuda_fractional_widths_replay_one_plan_past_a_poisoned_tail(monkeypatch, kind, rate, weighted):
    """A fractional rate gives each LDLQ block's columns to two rates in widths that vary
    by block (tessera#2957). One captured plan per shape holds the widest call so far,
    rounded up to a power of two; every narrower call replays it. The plan's columns past
    a call's own hold NaN here and never reach the states, the SSE or the non-finite flag."""
    _require_cuda_ext()
    monkeypatch.delenv(wv._BEST_TILE_ENV, raising=False)
    monkeypatch.delenv(wv._SCAN_UNROLL_ENV, raising=False)
    monkeypatch.setenv(wv._GRAPH_ENV, "1")
    wv.window_plan_cache_clear()
    steps, chunk, widest, graphs = 9, 32, 0, set()
    try:
        for cols in (13, 19, 7, 32, 1, 16, 31):
            targets, table, weights = _inputs(kind, rate, steps, cols, seed=2957 + cols)
            w = weights if weighted else None
            ref_st, ref_sse = viterbi_window(targets, table, 14, rate, weights=w, chunk=chunk,
                                             impl="reference")
            got_st, got_sse = viterbi_window(targets, table, 14, rate, weights=w, chunk=chunk,
                                             impl="fused")
            flag = torch.zeros((), device="cuda", dtype=torch.bool)
            quiet, none = viterbi_window(targets, table, 14, rate, weights=w, chunk=chunk,
                                         impl="fused", want_sse=False, nonfinite=flag)
            assert torch.equal(got_st, ref_st) and got_sse.hex() == ref_sse.hex(), cols
            assert torch.equal(quiet, ref_st) and none is None and not flag.item(), cols
            widest = max(widest, cols)
            plan, = wv._window_maps()[0].values()
            assert plan.cuda_kind == kind and plan.cols == 1 << (widest - 1).bit_length()
            graphs.add(plan.graph)
            for held in (plan.tuples, plan.wrows):
                if held is not None:
                    held[:, :, cols:] = float("nan")
        assert len(graphs) == 2          # 13 captures 16 columns, 19 captures 32
    finally:
        wv.window_plan_cache_clear()
