"""The CPU window Viterbi returns the reference's bytes (tessera#795).

``encode.viterbi_window`` runs CPU inputs through ``_viterbi_window_cpu``, a
copy-free spelling of the reference torch chain.  The contract is identity:
the same state per position and the same ``sse`` float, for every input.  A
trellis is a chain of decisions, so one ulp in one branch cost or one tie
broken the other way can move a state and every state after it.

The reference computation comes from ``viterbi_window`` at 4bf7f55cda, before
the CPU path existed. The seeded matrix covers arities 1 and 2, window widths
12 and 14, rates 1, 4 and 8, optional weights, and partial column chunks.
It checks continuous inputs and integer inputs with tied path costs, where
the first-minimal-index rule decides the bytes.
Edge cases cover non-finite costs, signed weights, higher arities and rates, and empty inputs.
``test_fused_address_products_lower_to_int64`` also compiles all fused
Triton kernels to TTIR on CPU and verifies that every integer multiplication
uses signed 64-bit arithmetic, and
``test_the_persistent_step_spills_at_no_rate_the_wire_can_carry`` compiles the
persistent step kernel for sm_121a and reads ptxas's spill count.
"""
from __future__ import annotations

import pytest
import torch

from tessera import encode
from tessera.errors import GrammarError


def viterbi_window(
    targets: torch.Tensor,
    vectors: torch.Tensor,
    window_bits: int,
    rate: int,
    weights: "torch.Tensor | None" = None,
    chunk: int = 512,
    want_sse: bool = True,
) -> "tuple[torch.Tensor, float | None]":
    """Exact Viterbi over the bitshift trellis, down every column at once.

    ``targets`` is ``[rows, cols]`` already divided by its scale; ``vectors``
    is ``[2^window_bits, arity]`` -- the table's reconstruction per state.
    Returns ``(state[steps, cols] int64, sse)``, ``steps = rows // arity``.
    ``want_sse=False`` returns ``(state, None)``: the states are the same
    tensor.

    The trellis: ``state_t = ((state_{t-1} << R) | bits_t) mod 2^L`` from
    ``state_{-1} = 0``, so a state's ``2^R`` predecessors share its low
    ``L - R`` bits and differ in the ``R`` bits that fall off the top.  One
    step is a minimum over those predecessors per low class -- a ``[2^R,
    2^(L-R)]`` reduction -- then every state adds its own branch cost.  The
    start is **pinned** at state 0, exactly as the decoder assumes: a free
    start would encode information the reader cannot recover.

    ``weights`` is the same per-POSITION branch-metric weight as
    ``viterbi_columns`` takes; ``chunk`` bounds the column batch, since the
    cost front is ``2^L`` floats per column and the traceback ``2^(L-R)``
    bytes per position per column.

    ``chunk`` is exact in the states and approximate in the float.  Columns
    are independent, so the returned states are bit-identical at every chunk
    size; ``sse``, however, is accumulated one chunk at a time in fp32 and so
    depends on how the columns were partitioned.  Measured on 32x96 CPU
    targets at L=8, R=2: identical states at chunk 7/16/32/96/512, and
    ``sse`` spread over 3.05e-05 on a total of 910.09 -- about one ulp per
    partial sum.  A figure anyone quotes is recomputed from the codes, not
    read off this return; the equality tests that do read it hold ``chunk``
    fixed.
    """
    device = targets.device
    rows, cols = targets.shape
    size, arity = vectors.shape
    if size != 1 << window_bits:
        raise GrammarError(
            f"the table holds {size} states, window_bits {window_bits} needs {1 << window_bits}"
        )
    if not 1 <= rate <= window_bits:
        raise GrammarError(f"rate {rate} does not fit a {window_bits}-bit window")
    if rows % arity:
        raise GrammarError(
            f"{rows} rows is not a whole number of arity-{arity} tuples; a "
            "k-tuple code spans k consecutive rows and cannot straddle the edge"
        )
    steps = rows // arity
    fan = 1 << rate                                  # predecessors per state
    low = size >> rate                               # low classes
    tuples = targets.float().reshape(steps, arity, cols)
    wrows = None if weights is None else weights.float().reshape(steps, arity, cols)
    table = vectors.float().to(device)
    states = torch.empty(steps, cols, dtype=torch.long, device=device)
    sse = 0.0
    for start in range(0, cols, chunk):
        x = tuples[:, :, start : start + chunk]                  # [steps, arity, n]
        n = x.shape[2]
        cost = torch.full((size, n), float("inf"), device=device)
        cost[0] = 0.0
        # The traceback stores the winning predecessor's top R bits per
        # (step, low class, column).  A byte holds it up to rate 8.
        back = torch.empty(steps, low, n, dtype=torch.uint8 if fan <= 256 else torch.int32,
                           device=device)
        for step in range(steps):
            best, pred = cost.view(fan, low, n).min(dim=0)      # [low, n]
            back[step] = pred.to(back.dtype)
            diff = x[step].t().unsqueeze(1) - table.unsqueeze(0)  # [n, size, arity]
            diff = diff * diff
            if wrows is not None:
                diff = diff * wrows[step, :, start : start + chunk].t().unsqueeze(1)
            branch = diff.sum(dim=2).t()                          # [size, n]
            # new state = (low class << R) | new bits: consecutive states
            # share one predecessor class.
            cost = best.repeat_interleave(fan, dim=0) + branch
        final, state = cost.min(dim=0)                           # [n]
        sse += float(final.sum())
        column = torch.empty(steps, n, dtype=torch.long, device=device)
        for step in range(steps - 1, -1, -1):
            column[step] = state
            lowbits = state >> rate
            pred = back[step].gather(0, lowbits.unsqueeze(0)).squeeze(0).long()
            state = (pred << (window_bits - rate)) | lowbits
        states[:, start : start + chunk] = column
    return states, (sse if want_sse else None)


def _problem(window_bits, arity, steps, cols, weighted, tied, seed):
    g = torch.Generator().manual_seed(seed)
    size = 1 << window_bits
    rows = steps * arity
    if tied:
        # Few distinct integers: every path cost is an exact integer, so
        # equal costs, and therefore ties in the class minimum, are common.
        vectors = torch.randint(-3, 4, (size, arity), generator=g).float()
        targets = torch.randint(-4, 5, (rows, cols), generator=g).float()
        weights = torch.randint(0, 3, (rows, cols), generator=g).float()
    else:
        vectors = torch.randn(size, arity, generator=g)
        targets = torch.randn(rows, cols, generator=g) * 1.5
        weights = torch.rand(rows, cols, generator=g) * 2.0
    return targets, vectors, (weights if weighted else None)


def _same(new, old):
    (new_states, new_sse), (old_states, old_sse) = new, old
    assert new_states.dtype == old_states.dtype == torch.long
    assert torch.equal(new_states, old_states)
    if old_sse is None or new_sse is None:
        assert old_sse is None and new_sse is None
    else:
        assert new_sse == old_sse


def _both(targets, vectors, window_bits, rate, weights=None, chunk=512,
          want_sse=True):
    new = encode.viterbi_window(targets, vectors, window_bits, rate,
                                weights=weights, chunk=chunk, impl="reference",
                                want_sse=want_sse)
    old = viterbi_window(targets, vectors, window_bits, rate, weights=weights,
                         chunk=chunk, want_sse=want_sse)
    return new, old


# Eighteen steps: past L / R for every rate here except rate 1 at L = 14 and
# 12, where the trellis fills at step 14 and 12 and still runs four and six
# full steps beyond it.
STEPS = 18


@pytest.mark.parametrize("tied,chunk,cols,weighted,arity,rate,window_bits", [  # no branch reads L
    (t, c, n, w, a, r, b) for t in (True, False) for c, n in ((512, 700), (32, 75))
    for w in (False, True) for a in (1, 2) for r in (1, 4, 8) for b in (12, 14) if (b, c) != (14, 512)])
def test_the_cpu_path_is_the_reference_byte_for_byte(window_bits, rate, arity,
                                                     weighted, chunk, cols, tied):
    seed = (window_bits * 1000 + rate * 100 + arity * 10 + weighted
            + 2 * (chunk == 32) + 4 * tied)
    targets, vectors, weights = _problem(window_bits, arity, STEPS, cols,
                                         weighted, tied, seed)
    _same(*_both(targets, vectors, window_bits, rate, weights, chunk))


@pytest.mark.parametrize("rate", [2, 3, 5, 6])
@pytest.mark.parametrize("arity", [1, 2])
def test_every_tournament_depth_and_the_rate_above_it(rate, arity):
    # Rates 1 to 5 run the tournament (one to five rounds) and 6 is the first
    # rate that hands the minimum back to torch.min.
    targets, vectors, weights = _problem(12, arity, STEPS, 70, True, True,
                                         100 + rate * 10 + arity)
    _same(*_both(targets, vectors, 12, rate, weights, 32))
    _same(*_both(targets, vectors, 12, rate, None, 512))


def test_the_tied_problems_really_tie():
    # The tie matrix above proves the tie-breaking rule only if the class
    # minimum actually meets equal candidates.  Run the reference's first
    # steps by hand and count them.
    window_bits, rate, arity, cols = 12, 4, 1, 64
    targets, vectors, _ = _problem(window_bits, arity, STEPS, cols, False, True, 7)
    size, fan = 1 << window_bits, 1 << rate
    low = size >> rate
    x = targets.reshape(STEPS, arity, cols)
    cost = torch.full((size, cols), float("inf"))
    cost[0] = 0.0
    tied_classes = 0
    for step in range(STEPS):
        view = cost.view(fan, low, cols)
        best = view.min(dim=0).values
        tied_classes += int(((view == best) & torch.isfinite(best)).sum(0).gt(1).sum())
        branch = ((x[step].t().unsqueeze(1) - vectors.unsqueeze(0)) ** 2).sum(2).t()
        cost = best.repeat_interleave(fan, dim=0) + branch
    assert tied_classes > 1000


def _edge(window_bits, arity, steps, cols, seed=11):
    g = torch.Generator().manual_seed(seed)
    targets = torch.randn(steps * arity, cols, generator=g)
    vectors = torch.randn(1 << window_bits, arity, generator=g)
    weights = torch.rand(steps * arity, cols, generator=g) + 0.25
    return targets, vectors, weights


@pytest.mark.parametrize("gradient", [False, True], ids=["cpu", "torch"])
@pytest.mark.parametrize("case", [
    "nan-target", "inf-target", "-inf-target", "nan-weight", "inf-weight",
    "-inf-weight", "nan-table", "inf-table", "-inf-table", "overflow", "issue2150",
    "final-inf", "final-negative-inf",
])
@pytest.mark.parametrize("want_sse", [False, True])
def test_non_finite_costs(case, gradient, want_sse):
    targets = torch.zeros(4, 1)
    table = torch.arange(4.)[:, None]
    weights = torch.ones_like(targets)
    if case == "issue2150":
        weights[0] = 0
        table[2] = 1e20
    elif case == "overflow":
        targets[-1] = 1e20
    elif case.startswith("final-"):
        targets.fill_(1e19)
        if case == "final-negative-inf":
            weights.neg_()
    else:
        value, field = case.rsplit("-", 1)
        {"target": targets, "weight": weights, "table": table}[field][2] = float(value)
    targets.requires_grad_(gradient)  # Select the functional torch chain on CPU.
    args = targets, table, 2, 1, weights
    if want_sse:
        with pytest.raises(GrammarError, match="non-finite") as error:
            states, sse = encode.viterbi_window(*args, impl="reference")
            pytest.fail(f"{case} returned {states.flatten().tolist()}, SSE {sse}")
        assert type(error.value).__name__ == "NonFiniteWindowCost"
        assert isinstance(error.value, ValueError)
    else:
        states, sse = encode.viterbi_window(*args, impl="reference", want_sse=False)
        assert states.flatten().tolist() == [-1] * 4
        assert sse is None


@pytest.mark.parametrize("gradient", [False, True], ids=["cpu", "torch"])
def test_deferred_window_cost_marks_only_invalid_columns(gradient):
    x = torch.tensor([[0., 1., 2.]] * 4, requires_grad=gradient)
    table = torch.arange(4.)[:, None]
    args = table, 2, 1
    expected, _ = viterbi_window(x, *args)
    flag = torch.tensor(False)
    def run(targets):
        states, sse = encode.viterbi_window(targets, *args, chunk=2, impl="reference",
                                            want_sse=False, nonfinite=flag)
        assert sse is None
        return states

    assert torch.equal(run(x), expected)
    assert not flag.item()
    poisoned = x.detach().clone()
    poisoned[-1, 1] = 1e20
    expected_bad = expected.clone()
    expected_bad[:, 1] = -1
    assert torch.equal(run(poisoned.requires_grad_(gradient)), expected_bad)
    assert flag.item()
    assert torch.equal(run(x), expected)
    assert flag.item()



@pytest.mark.parametrize("gradient", [False, True])
def test_finite_columns_can_overflow_the_requested_sse(gradient):
    targets = torch.full((1, 4), 1e19, requires_grad=gradient)
    table = torch.zeros(4, 1)
    args = targets, table, 2, 1
    with pytest.raises(GrammarError, match="non-finite"):
        encode.viterbi_window(*args, impl="reference")
    states, sse = encode.viterbi_window(*args, impl="reference", want_sse=False)
    assert states.tolist() == [[0, 0, 0, 0]] and sse is None


@pytest.mark.parametrize("rate", [1, 3, 6])
@pytest.mark.parametrize("arity", [1, 2])
@pytest.mark.parametrize("seed", [11, 17])
def test_signed_weights_match_the_reference(rate, arity, seed):
    targets, vectors, weights = _edge(8, arity, 12, 9, seed)
    weights -= 0.75
    weights[::4] = -0.
    weights[1::4] = 0.
    _same(*_both(targets, vectors, 8, rate, weights, chunk=4))


@pytest.mark.parametrize("window_bits,rate,arity,steps,cols,chunk", [
    (8, 2, 3, 10, 13, 5),        # arity above 2 keeps the reference's sum
    (8, 3, 4, 8, 6, 512),
    (10, 9, 1, 12, 7, 3),        # rates above 8: an int32 traceback, torch.min
    (10, 10, 1, 12, 7, 512),     # R = L above 8
    (6, 6, 1, 10, 11, 4),        # R = L: one low class
    (6, 6, 2, 10, 11, 512),
    (8, 2, 1, 10, 1, 512),       # one column
    (8, 2, 1, 10, 5, 512),       # a chunk wider than the matrix
    (8, 2, 1, 10, 33, 1),        # one column per chunk
])
@pytest.mark.parametrize("weighted", [False, True])
def test_odd_shapes_match_the_reference(window_bits, rate, arity, steps, cols,
                                        chunk, weighted):
    targets, vectors, weights = _edge(window_bits, arity, steps, cols, seed=rate)
    _same(*_both(targets, vectors, window_bits, rate,
                 weights if weighted else None, chunk))


def test_zero_rows_match_the_reference():
    targets = torch.empty(0, 6)
    vectors = torch.full((256, 1), float("nan"))
    new, old = _both(targets, vectors, 8, 2)
    _same(new, old)
    assert new[0].shape == (0, 6)


def test_without_sse_the_states_match_and_the_float_is_absent():
    targets, vectors, weights = _problem(12, 1, STEPS, 40, True, True, 3)
    new, old = _both(targets, vectors, 12, 4, weights, 16, want_sse=False)
    assert new[1] is None
    _same(new, old)


def test_dtype_and_layout_of_the_inputs_do_not_change_the_bytes():
    # float64 targets and weights, and a non-contiguous target view: both
    # paths cast and reshape the same way.
    targets, vectors, weights = _problem(12, 2, STEPS, 50, True, False, 5)
    wide = torch.empty(targets.shape[0], 2 * targets.shape[1])
    wide[:, ::2] = targets
    _same(*_both(wide[:, ::2], vectors.double(), 12, 4, weights.double(), 32))
    _same(*_both(targets.double(), vectors, 12, 4, weights, 32))


def test_the_refusals_are_the_references():
    vectors = torch.randn(256, 2)
    for args in [(torch.randn(5, 4), vectors, 8, 2),     # odd rows at arity 2
                 (torch.randn(4, 4), vectors, 9, 2),     # wrong table size
                 (torch.randn(4, 4), vectors, 8, 9)]:    # rate past the window
        with pytest.raises(GrammarError):
            encode.viterbi_window(*args, impl="reference")
        with pytest.raises(GrammarError):
            viterbi_window(*args)


@pytest.mark.parametrize("arity", [1, 2])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("impl", ["auto", "reference"])
def test_cpu_inputs_keep_their_device_under_a_meta_default(arity, weighted, impl):
    # Inputs already on CPU must keep the reference's explicit placement,
    # even when a caller constructs unrelated tensors on meta by default.
    targets, vectors, weights = _problem(8, arity, 18, 7, weighted, False, 91)
    with torch.device("meta"):
        old = viterbi_window(targets, vectors, 8, 2, weights, 4)
        new = encode.viterbi_window(targets, vectors, 8, 2, weights, 4,
                                    impl=impl)
        assert old[0].device.type == new[0].device.type == "cpu"
        _same(new, old)


@pytest.mark.parametrize("default_device", ["cpu", "meta"])
@pytest.mark.parametrize("dtype", [
    torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("arity", [1, 2])
@pytest.mark.parametrize("weighted", [False, True])
def test_global_float_dtype_preserves_the_reference(
        default_device, dtype, arity, weighted):
    # The old front inherits the default dtype, but each branch cost is
    # computed in float32 before the addition. Widening/narrowing in-place
    # branch buffers changes that arithmetic, so compare the exact SSE too.
    targets, vectors, weights = _problem(8, arity, 18, 7, weighted, False, 91)
    initial = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device(default_device):
            _same(*_both(targets, vectors, 8, 2, weights, 4))
    finally:
        torch.set_default_dtype(initial)


@pytest.mark.parametrize("grad_enabled", [False, True])
@pytest.mark.parametrize("grad_input", ["targets", "vectors", "weights"])
@pytest.mark.parametrize("arity", [1, 2])
def test_gradient_inputs_preserve_the_reference(grad_enabled, grad_input, arity):
    targets, vectors, weights = _problem(8, arity, 18, 7, True, False, 91)
    {"targets": targets, "vectors": vectors, "weights": weights}[grad_input].requires_grad_()
    # The functional reference supports these inputs even though its outputs
    # are integer states and a Python float. No-grad calls can still use the
    # optimized buffers; grad-enabled calls must preserve the reference.
    with torch.set_grad_enabled(grad_enabled):
        old = viterbi_window(targets, vectors, 8, 2, weights, 4)
        new = encode.viterbi_window(targets, vectors, 8, 2, weights, 4,
                                    impl="reference")
        _same(new, old)


def test_fused_address_products_lower_to_int64():
    """Check address arithmetic before the optimizer folds strides into pointer offsets."""
    pytest.importorskip("triton")
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, make_backend

    from tessera.window_viterbi import _kernels

    target = GPUTarget("cuda", 120, 32)
    backend = make_backend(target)
    options = backend.parse_options({})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)

    constants = dict(ARITY=3, FAN=4, RATE=2, SHIFT=4, SIZE=64, LOW=16,
                     HAS_W=True, BACK_U8=True, BL=8, BS=8, BC=2,
                     BF=1, LOW_LE_FAN=False)
    types = dict(back="*u8", ctl="*i32", final_state="*i32", states="*i64",
                 cols="i32", steps="i32", step="i32", back_step="i32", low="i32",
                 n="i32", col0="i32")
    failures: list[str] = []
    for kernel in _kernels():
        variants = (
            [{"SCAN_UNROLL": 0, "BF": 1, "LOW_LE_FAN": False},
             {"SCAN_UNROLL": 1, "BF": 1, "LOW_LE_FAN": False},
             {"SCAN_UNROLL": 1, "BF": 4, "LOW_LE_FAN": False},
             {"SCAN_UNROLL": 1, "BF": 4, "LOW_LE_FAN": True}]
            if "BF" in kernel.arg_names
            else [{"SCAN_UNROLL": u} for u in ((0, 1) if "SCAN_UNROLL" in kernel.arg_names else (0,))]
        )
        for extra in variants:
            values = dict(constants, **extra)
            if values.get("BF", 1) > 1:
                values["BC"] = 1
                values["BL"] = 16
            constexprs = {name: values[name] for name in kernel.arg_names if name in values}
            signature = {name: "constexpr" if name in constexprs else types.get(name, "*fp32")
                         for name in kernel.arg_names}
            source = ASTSource(kernel, signature, constexprs)
            module = source.make_ir(target, options, backend.get_codegen_implementation(options),
                                    backend.get_module_map(), context)
            assert module.verify()
            products = [line.strip().split(" loc(")[0] for line in str(module).splitlines()
                        if " = arith.muli " in line]
            # These kernels use integer multiplication only to compute addresses.
            assert products, kernel.__name__
            narrow = [line for line in products if "i64" not in line.split(" : ")[-1]]
            if narrow:
                failures.append(f"{kernel.__name__} ({extra}):\n" + "\n".join(narrow))
    assert not failures, "\n".join(failures)


def test_the_persistent_step_spills_at_no_rate_the_wire_can_carry(tmp_path, monkeypatch):
    """Compile ``_run_best`` for GB10 on CPU and read ptxas's own spill count.

    The scan is a serial dependent chain per class, and a spill inside it is a
    local-memory round trip per predecessor (issue #11). The kernel's default
    tile and unroll, at every rate the wire carries, both arities, with and
    without the branch weight, must spill nothing.
    ``test_the_step_kernel_spills_at_no_rate_the_wire_can_carry`` reads the
    same number from a launch, on a board.
    """
    import itertools
    import re
    import subprocess
    from types import SimpleNamespace

    pytest.importorskip("triton")
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    nvidia = pytest.importorskip("triton.backends.nvidia.compiler")
    if getattr(torch.version, "hip", None):
        pytest.skip("a ROCm torch builds the HIP multiply, not the one GB10 runs")

    from tessera.window_viterbi import (
        _BEST_TILE_ENV, _SCAN_UNROLL_ENV, _fan_tile, _kernels, _resolve_scan_unroll, _tile_best,
    )

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    monkeypatch.delenv(_BEST_TILE_ENV, raising=False)
    monkeypatch.delenv(_SCAN_UNROLL_ENV, raising=False)
    capability = 121
    try:
        ptxas = nvidia.get_ptxas(capability).path
    except RuntimeError as exc:
        pytest.skip(f"this Triton bundles no ptxas for sm_{capability}: {exc}")
    kernel = _kernels().step
    types = dict(back="*u8", ctl="*i32", cols="i32", steps="i32", low="i32")
    gb10 = SimpleNamespace(multi_processor_count=48, warp_size=32)
    scan_unroll = _resolve_scan_unroll()
    spills = {}
    for rate, arity, weighted in itertools.product(range(1, 9), (1, 2), (False, True)):
        low = 1 << (14 - rate)
        fan = 1 << rate
        bl, bc, warps = _tile_best(low, 128, gb10)
        bf, warps = _fan_tile(fan, low, bl, bc, warps, gb10, scan_unroll)
        values = dict(ARITY=arity, FAN=fan, RATE=rate, HAS_W=weighted, BACK_U8=True,
                      BL=bl, BC=bc, BF=bf, LOW_LE_FAN=(low <= fan),
                      SCAN_UNROLL=scan_unroll)
        signature = {name: "constexpr" if name in values else types.get(name, "*fp32")
                     for name in kernel.arg_names}
        compiled = triton.compile(ASTSource(kernel, signature, values),
                                  target=GPUTarget("cuda", capability, 32),
                                  options=dict(num_warps=warps, enable_fp_fusion=False))
        ptx = tmp_path / f"r{rate}a{arity}w{int(weighted)}.ptx"
        ptx.write_text(compiled.asm["ptx"])
        log = subprocess.run([ptxas, "-v", "--fmad=false", "--gpu-name",
                              nvidia.sm_arch_from_capability(capability), str(ptx),
                              "-o", str(ptx.with_suffix(".cubin"))],
                             capture_output=True, text=True, check=True)
        stored, loaded = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads",
                                   log.stdout + log.stderr).groups()
        spills[rate, arity, weighted] = int(stored) + int(loaded)
    assert not any(spills.values()), {key: v for key, v in spills.items() if v}


@pytest.mark.parametrize("impl", ["reference", "auto"])
@pytest.mark.parametrize("weighted", [False, True])
def test_reference_torch_path_skips_sse_sync_when_want_sse_is_false(impl, weighted):
    """On a non-CPU device, ``want_sse=False`` skips the ``float(final.sum())`` read."""
    window_bits, rate, steps, cols, chunk = 6, 2, 8, 7, 3
    targets = torch.empty(steps, cols, device="meta")
    vectors = torch.empty(1 << window_bits, 1, device="meta")
    weights = torch.empty(steps, cols, device="meta") if weighted else None
    # Positive control: want_sse=True performs the host scalar read and fails on meta.
    with pytest.raises(RuntimeError, match="item|meta"):
        encode.viterbi_window(
            targets, vectors, window_bits, rate, weights=weights,
            chunk=chunk, impl=impl, want_sse=True)
    # want_sse=False completes on meta without any host scalar read.
    states, sse = encode.viterbi_window(
        targets, vectors, window_bits, rate, weights=weights,
        chunk=chunk, impl=impl, want_sse=False)
    assert sse is None
    assert states.shape == (steps, cols)


def test_fused_window_refuses_a_float64_front():
    from tessera.window_viterbi import viterbi_window_fused

    targets, table = torch.tensor([[4097.], [1.]]), torch.tensor([[0.], [1.]])
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        states, cost = encode.viterbi_window(targets, table, 1, 1)
        assert states.tolist() == [[1], [1]] and cost == 2**24
        with pytest.raises(GrammarError, match="float64"):
            encode.viterbi_window(targets, table, 1, 1, impl="fused")
        with pytest.raises(GrammarError, match="float64"):
            viterbi_window_fused(targets, table, 1, 1)
    finally:
        torch.set_default_dtype(old)
