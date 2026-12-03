"""The grouped window GEMM: routing parity against an independent per-expert
oracle, device-side routing, both families, empty and repeated routes, M
tails, per-expert history and rates, and graph capture.

The oracle loops experts on the host (allowed here, never in the kernel):
each expert's weights are the definition -- ``reference_states`` through its
own table, or the E4M3 bytes through its own codes/native tables -- and the
routing is applied to the per-expert reference outputs exactly as the
semantics state.  Packed streams for rates the legacy repacker cannot emit
come from the independent bitstream packer.

Every parity check holds the kernel per output element to a bound DERIVED
from the dtypes and the operation counts of its arithmetic (``fused_bound``'s
model, stated once in that module's docstring): the reference is fp64 over
the same quantised inputs, each route is one GEMM (``S = 1``: the Triton
chunked accumulation's depth is at most ``K``) through the family's epilogue
multiplies and the routing weight where the kernel applies it, and the
reduction is the fp32 route sum rounded once -- with each route rounded to
bf16 first only under ``round_routes=True``.  Nothing is fitted.
"""

import inspect
import re
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tessera import window_gemm_grouped as wgg   # noqa: E402
from tessera.errors import GrammarError          # noqa: E402
from tessera.window_geometry import MIN_BLOCK, WINDOW_BITS_MAX    # noqa: E402

import fused_bound as fb                         # noqa: E402

from window_gemm_grouped_support import L, Expert, _quant

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the lane is a CUDA kernel")


def _a64(family, x):
    """The scaled fp64 A operand the kernel multiplies: the route's own
    per-token E4M3 quantisation times its scale (the kernel quantises a bf16
    x with the same quantiser), or the bf16 x itself."""
    if family == "e4m3":
        xq, a = _quant(x)
        return xq.double() * a.double().reshape(-1, 1)
    return x.double()


def _route_bounds(experts, a64, ids, family, *, weight=None, rounded=True,
                  route_input=False):
    """Return each route reference and its dtype-derived error bound.

    The reference keeps row scale in the epilogue. A router weight adds
    one FP32 multiply. ``route_input`` selects route-indexed activations.
    """
    t, k = ids.shape
    rows, cols = experts[0].rows, experts[0].cols
    a_route = a64.reshape(t, k, cols) if route_input else a64[:, None, :].expand(t, k, cols)
    r = torch.zeros(t, k, rows, dtype=torch.float64, device="cuda")
    b = torch.zeros_like(r)
    for e, expert in enumerate(experts):
        w64 = fb.fp64_weight(expert, family)
        for j in range(k):
            wj = None if weight is None else weight[:, j:j + 1].double()
            r_e, b_e = fb.dense_bound(family, a_route[:, j], w64, cols, 1,
                                      weight=wj, rounded=rounded)
            sel = (ids[:, j] == e)[:, None]
            r[:, j] = torch.where(sel, r_e, r[:, j])
            b[:, j] = torch.where(sel, b_e, b[:, j])
    return r, b


def _oracle(experts, x, ids, rw, family, *, round_routes=False):
    """The reduction's definition and its derived bound, ``(r, bound)`` fp64
    ``[T, rows]``: per route the expert's GEMM under the default (epilogue)
    arithmetic with the routing weight on the fp32 accumulator, then the fp32
    route sum rounded once (``fused_bound.route_sum_bound``) -- the routes
    unrounded (fp32 atomics) unless ``round_routes``."""
    r, b = _route_bounds(experts, _a64(family, x), ids, family, weight=rw,
                         rounded=round_routes)
    return fb.route_sum_bound(r, b, top_k_dim=1)


def _within(out, oracle, what):
    """``out`` within the derived bound of the fp64 reference, per element;
    prints the worst ``|out - r| / bound``."""
    r, bound = oracle
    ratio = fb.check_within(out, r, bound, what)
    print(f"GROUPED-BOUND {what} out/bound={ratio:.4f}")
    return ratio


def _stack(rows, cols, family, seeds, *, rates=None):
    experts = []
    for i, seed in enumerate(seeds):
        r = rates[i] if rates is not None else tuple(
            1 if c % 5 == 0 else (2 if c % 3 else 4) for c in range(cols))
        experts.append(Expert(rows, cols, r, seed, family=family))
    return experts


@pytest.fixture(scope="module")
def cpu_stack():
    unit = Expert(16, 16, (4,) * 16, 7, device="cpu").unit
    return wgg.prepare_grouped_window_gemm([unit] * 3)


@pytest.mark.parametrize("prepare", [
    wgg.prepare_grouped_window_gemm_from_soa, wgg.PreparedGroupedWindowGemm])
@pytest.mark.parametrize("field,value", [
    ("block_n", wgg.TILE_ROWS * 2), ("block_n", MIN_BLOCK * 3), ("block_n", MIN_BLOCK // 2),
    ("block_m", MIN_BLOCK * 3), ("block_m", MIN_BLOCK // 2),
    ("block_k", MIN_BLOCK * 3), ("block_k", MIN_BLOCK // 2),
    ("block_k", float(MIN_BLOCK * 2))])
def test_grouped_block_sizes(cpu_stack, prepare, field, value):
    args = dict(vars(cpu_stack), block_n=wgg.TILE_ROWS)
    assert prepare(**args).block_n == wgg.TILE_ROWS
    with pytest.raises(GrammarError, match=re.escape(f"{field}={value!r}")):
        prepare(**(args | {field: value}))


@pytest.mark.parametrize("invalid_dtype", [torch.int32, torch.float32])
def test_grouped_word_offsets_do_not_wrap(cpu_stack, invalid_dtype, tmp_path):
    width = 1 << 30
    offsets = torch.tensor([0, width, 2 * width], dtype=torch.int64)
    # Map a sparse file. Preparation checks the extent and never reads the words.
    path = tmp_path / "words"
    with path.open("wb") as stream:
        stream.truncate(3 * width * torch.int32.itemsize)
    words = torch.from_file(str(path), size=3 * width, dtype=torch.int32).view(3, width)
    args = dict(vars(cpu_stack), words_all=words,
                total_words=torch.full((3,), width, dtype=torch.int32), word_off=offsets)
    prepare = wgg.prepare_grouped_window_gemm_from_soa
    assert torch.equal(prepare(**args).word_off, offsets)
    with pytest.raises(GrammarError, match="word_off"):
        prepare(**(args | {"word_off": offsets.to(invalid_dtype)}))


def test_grouped_expert_word_count_fits_its_header():
    unit = Expert(16, 16, (4,) * 16, 7, device="cpu").unit
    unit.rep.words = torch.empty(1 << 31, dtype=torch.int32, device="meta")
    with pytest.raises(GrammarError, match="total_words"):
        wgg.prepare_grouped_window_gemm([unit])


@pytest.mark.parametrize("field", ["words_all", "table_all", "scale_all", "perm_all", "runs_all",
                                   "init_all", "has_init", "word_off", "tile_words", "total_words", "run_off"])
@pytest.mark.parametrize("rectangular", [False, True], ids=["flat", "rectangular"])
def test_grouped_soa_refuses_strided_planes(cpu_stack, field, rectangular):
    args = vars(cpu_stack).copy()
    if rectangular:
        args["words_all"] = args["words_all"].view(cpu_stack.experts, -1)
        args["runs_all"] = args["runs_all"].view(cpu_stack.experts, -1, 4)
    prepare = wgg.prepare_grouped_window_gemm_from_soa
    assert prepare(**args).runs_all is args["runs_all"]
    plane = args[field]
    backing = torch.empty((*plane.shape[:-1], 2 * plane.shape[-1]), dtype=plane.dtype)
    args[field] = backing[..., ::2].copy_(plane)
    with pytest.raises(GrammarError, match=field):
        prepare(**args)


@pytest.mark.parametrize("field,invalid", [
    ("words_all", lambda t: t[:1]),
    ("words_all", lambda t: t.unsqueeze(0)),
    ("total_words", lambda t: t + 1),
    ("total_words", lambda t: -t),
    ("tile_words", lambda t: t.zero_()),
    ("tile_words", lambda t: t + 1),
    ("run_off", lambda t: t + 1),
    ("run_off", lambda t: t.float()),
    ("run_off", lambda t: torch.tensor([0, 2, 2, 3])),
    ("runs_all", lambda t: t.view(-1, 2)),
    ("scale_all", lambda t: t.double()),
    ("init_all", lambda t: torch.empty_like(t, device="meta")),
], ids=["word-experts", "word-rank", "word-width", "word-negative", "tile-zero", "tile-width",
        "run-bounds", "run-dtype", "run-empty-expert", "run-record-width", "scale-dtype",
        "init-device"])
def test_grouped_soa_refuses_invalid_rectangular_extents(cpu_stack, field, invalid):
    args = dict(vars(cpu_stack), words_all=cpu_stack.words_all.view(cpu_stack.experts, -1))
    prepare = wgg.prepare_grouped_window_gemm_from_soa
    assert prepare(**args).words_all is args["words_all"]
    args[field] = invalid(args[field].clone())
    with pytest.raises(GrammarError, match=field):
        prepare(**args)


@pytest.mark.parametrize("rectangular", [False, True])
def test_grouped_soa_run_offsets_partition_the_run_table(cpu_stack, rectangular):
    p = cpu_stack
    runs = p.runs_all.repeat_interleave(2, dim=0)
    if rectangular:
        runs = runs.view(p.experts, 2, 4)
    args = dict(vars(p), runs_all=runs, run_off=p.run_off * 2)
    prepare = wgg.prepare_grouped_window_gemm_from_soa
    assert prepare(**args).runs_all is runs
    offsets = args["run_off"].clone()
    if rectangular:
        offsets[1] += 1  # Still ordered, but crosses the first expert's row.
    else:
        offsets = offsets.float()  # Integer-valued floats cannot index a pointer.
    with pytest.raises(GrammarError, match="run_off"):
        prepare(**(args | {"run_off": offsets}))


def _mutate_run(runs: torch.Tensor, row: int, col: int, value: int) -> torch.Tensor:
    out = runs.clone()
    out.reshape(-1, 4)[row, col] = value
    return out


def _mutate_run_pair(runs: torch.Tensor, row: int, col0: int, ncols: int) -> torch.Tensor:
    out = runs.clone()
    flat = out.reshape(-1, 4)
    flat[row, 1] = col0
    flat[row, 2] = ncols
    return out


def _mutate_perm(perm: torch.Tensor, expert: int, col: int, value: int) -> torch.Tensor:
    out = perm.clone()
    out[expert, col] = value
    return out


@pytest.mark.parametrize("rectangular", [False, True], ids=["flat", "rectangular"])
@pytest.mark.parametrize("field,mutate,pattern", [
    ("runs_all", lambda t, c: _mutate_run(t, 1, 1, -1), "runs_all.*column ranges"),
    ("runs_all", lambda t, c: _mutate_run(t, 1, 2, -1), "runs_all.*column ranges"),
    ("runs_all", lambda t, c: _mutate_run_pair(t, 1, 1, c), "runs_all.*column ranges"),
    ("runs_all", lambda t, c: _mutate_run_pair(t, 1, c, 1), "runs_all.*column ranges"),
    ("runs_all", lambda t, c: _mutate_run_pair(t, 1, 2_000_000_000, 2_000_000_000), "runs_all.*column ranges"),
    ("runs_all", lambda t, c: _mutate_run(t, 2, 0, 0), "runs_all.*rates"),
    ("runs_all", lambda t, c: _mutate_run(t, 2, 0, L + 1), "runs_all.*rates"),
    ("runs_all", lambda t, c: _mutate_run(t, 2, 3, -1), "runs_all.*word ranges"),
    ("runs_all", lambda t, c: _mutate_run(t, 2, 3, 1), "runs_all.*word ranges"),
    ("perm_all", lambda t, c: _mutate_perm(t, 2, 0, -1), "perm_all"),
    ("perm_all", lambda t, c: _mutate_perm(t, 2, c - 1, c), "perm_all"),
    ("perm_all", lambda t, c: _mutate_perm(t, 1, 0, -(1 << 31)), "perm_all"),
    ("perm_all", lambda t, c: _mutate_perm(t, 1, c - 1, (1 << 31) - 1), "perm_all"),
], ids=["col0-neg", "ncols-neg", "col0-plus-ncols-gt-cols", "col0-at-cols-ncols-1",
        "int32-col-sum-wrap", "rate-zero", "rate-gt-window", "word0-neg", "word-span-overflow",
        "perm-neg", "perm-eq-cols", "perm-int32-min", "perm-int32-max"])
def test_grouped_soa_refuses_out_of_range_runs_and_perm(cpu_stack, rectangular, field, mutate, pattern):
    args = vars(cpu_stack).copy()
    if rectangular:
        args["words_all"] = args["words_all"].view(cpu_stack.experts, -1)
        args["runs_all"] = args["runs_all"].view(cpu_stack.experts, -1, 4)
    prepare = wgg.prepare_grouped_window_gemm_from_soa
    assert prepare(**args).cols == cpu_stack.cols
    args[field] = mutate(args[field], cpu_stack.cols)
    with pytest.raises(GrammarError, match=pattern):
        prepare(**args)


def test_grouped_soa_validates_run_words_against_each_experts_tile_words():
    # Expert 0 has rate 4 (1 run) and larger tile_words than expert 1 (mixed rates 1 and 2,
    # 2 runs). Shifting expert 1's second run past expert 1's tile_words while staying below
    # expert 0's tile_words must be refused against expert 1's own tile_words.
    u0 = Expert(16, 16, (4,) * 16, 11, device="cpu").unit
    u1 = Expert(16, 16, (1,) * 8 + (2,) * 8, 13, device="cpu").unit
    stack = wgg.prepare_grouped_window_gemm([u0, u1])
    args = vars(stack).copy()
    prepare = wgg.prepare_grouped_window_gemm_from_soa
    assert prepare(**args).experts == 2
    bad_runs = args["runs_all"].clone()
    row = int(args["run_off"][1]) + 1
    rate, _, ncols, _ = (int(v) for v in bad_runs[row].tolist())
    span = ncols * 16 * rate
    expert1_limit = int(args["tile_words"][1])
    expert0_limit = int(args["tile_words"][0])
    bad_word0 = expert1_limit - span + 1
    assert bad_word0 + span > expert1_limit and bad_word0 + span < expert0_limit
    bad_runs[row, 3] = bad_word0
    with pytest.raises(GrammarError, match="runs_all.*word ranges"):
        prepare(**(args | {"runs_all": bad_runs}))


@pytest.mark.parametrize("window_bits", [0, -1, WINDOW_BITS_MAX + 1], ids=["zero", "negative", "above-max"])
def test_grouped_soa_refuses_invalid_window_bits(cpu_stack, window_bits):
    args = vars(cpu_stack).copy()
    prepare = wgg.prepare_grouped_window_gemm_from_soa
    assert prepare(**args).window_bits == L
    with pytest.raises(GrammarError, match="window_bits"):
        prepare(**(args | {"window_bits": window_bits}))


def test_grouped_soa_accepts_zero_width_boundary_run(cpu_stack):
    args = vars(cpu_stack).copy()
    # Appending an empty run at the exact upper column and word boundaries stays legal.
    extra = torch.tensor([[4, cpu_stack.cols, 0, int(cpu_stack.tile_words[0])]], dtype=torch.int32)
    args["runs_all"] = torch.cat([extra, args["runs_all"]], dim=0)
    run_off = args["run_off"].clone()
    run_off[1:] += 1
    args["run_off"] = run_off
    assert wgg.prepare_grouped_window_gemm_from_soa(**args).runs_all.shape == (int(run_off[-1]), 4)


@cuda
def test_grouped_soa_refuses_out_of_range_runs_and_perm_cuda():
    experts = _stack(64, 32, "value", seeds=(17, 19))
    stack = wgg.prepare_grouped_window_gemm([e.unit for e in experts], block_m=16, block_n=32, block_k=32)
    args = vars(stack).copy()
    prepare = wgg.prepare_grouped_window_gemm_from_soa
    ok = prepare(**args)
    x = torch.randn(4, 32, dtype=torch.bfloat16, device="cuda")
    ids = torch.tensor([[0], [1], [0], [1]], dtype=torch.int32, device="cuda")
    rw = torch.ones(4, 1, dtype=torch.float32, device="cuda")
    assert ok(x, ids, rw).shape == (4, 64)

    bad_runs = _mutate_run_pair(args["runs_all"], 0, 1, stack.cols)
    with pytest.raises(GrammarError, match="runs_all.*column ranges"):
        prepare(**(args | {"runs_all": bad_runs}))

    bad_perm = _mutate_perm(args["perm_all"], 1, stack.cols - 1, stack.cols)
    with pytest.raises(GrammarError, match="perm_all"):
        prepare(**(args | {"perm_all": bad_perm}))


@pytest.mark.parametrize("field", ["codes_all", "native_all", "scale_plane_all", "scale_lut_all", "global_all"])
def test_grouped_soa_refuses_strided_family_planes(cpu_stack, field):
    p = cpu_stack
    e, states = p.experts, 1 << p.window_bits
    args = dict(vars(p), family="e4m3", codes_all=torch.zeros(e, states, dtype=torch.uint8),
                native_all=torch.zeros(e, 256, dtype=torch.uint8))
    if field in ("scale_plane_all", "scale_lut_all", "global_all"):
        args.update(family="e2m1", scale_plane_all=torch.zeros(e, p.rows * p.cols // 32, dtype=torch.uint8),
                    scale_lut_all=torch.zeros(e, 16, dtype=torch.uint8), global_all=torch.ones(e))
    prepare = wgg.prepare_grouped_window_gemm_from_soa
    assert getattr(prepare(**args), field) is args[field]
    plane = args[field]
    backing = torch.empty((*plane.shape[:-1], 2 * plane.shape[-1]), dtype=plane.dtype)
    with pytest.raises(GrammarError, match=field):
        prepare(**(args | {field: backing[..., ::2].copy_(plane)}))


@pytest.mark.parametrize("preserve", [False, True])
@pytest.mark.parametrize("operand", ["routing_weights", "x", "expert_ids", "a_scale", "table_all"])
def test_grouped_refuses_overlapping_out(cpu_stack, preserve, operand):
    p = cpu_stack
    if operand == "a_scale":
        unit = Expert(16, 16, (4,) * 16, 7, device="cpu", family="e4m3").unit
        p = wgg.prepare_grouped_window_gemm([unit], quantizer=None)
    x_dtype = torch.float8_e4m3fn if operand == "a_scale" else torch.bfloat16
    args = dict(x=torch.zeros((1, p.cols), dtype=x_dtype),
                expert_ids=torch.zeros((1, 1), dtype=torch.int32),
                routing_weights=torch.ones((1, 1), dtype=torch.float32))
    if operand == "a_scale":
        args["a_scale"] = torch.ones(1)
    plane = p.table_all if operand == "table_all" else args[operand]
    out_dtype = torch.bfloat16 if preserve else torch.float32
    backing = torch.full((plane.nbytes + 4 * p.rows + 8,), 113, dtype=torch.uint8)
    view = backing[4:4 + plane.nbytes].view(plane.dtype).view(plane.shape).copy_(plane)
    if operand == "table_all":
        p = replace(p, table_all=view)
    else:
        args[operand] = view
    shape = (1, 1, p.rows) if preserve else (1, p.rows)
    out = backing.view(out_dtype)[4 // out_dtype.itemsize - 1:][:p.rows].view(shape)
    before = backing.clone()
    with patch.object(wgg._grouped_window_gemm_kernel, "run") as launch:
        with pytest.raises(GrammarError, match=f"out overlaps {operand}"):
            p(**args, out=out, preserve=preserve)
    launch.assert_not_called()
    assert torch.equal(backing, before)


def test_grouped_e4m3_launch_dispatch_fp16_vs_native(cpu_stack, monkeypatch):
    from tessera import window_gemm as wg

    monkeypatch.setattr(wg, "_E4M3_FP16_LUT_CACHE", {})
    units = [Expert(16, 16, (4,) * 16, 70 + i, family="e4m3", device="cpu").unit for i in range(2)]
    prepared = wgg.prepare_grouped_window_gemm(units, quantizer=None)
    raw_x = (torch.arange(4 * 16, dtype=torch.int64) % 254).to(torch.uint8).reshape(4, 16)
    xq = raw_x.view(torch.float8_e4m3fn)
    a_scale = torch.ones(4, dtype=torch.float32)
    ids = torch.tensor([[0, 1], [1, 0], [0, 0], [1, 1]], dtype=torch.int32)
    rw = torch.ones(4, 2, dtype=torch.float32)
    params = list(inspect.signature(wgg._grouped_window_gemm_kernel.fn).parameters)

    monkeypatch.setattr(wgg, "uses_fp16_e4m3_operands", lambda _dev: True)
    with patch.object(wgg._grouped_window_gemm_kernel, "run") as launch:
        prepared(xq, ids, rw, a_scale=a_scale, preserve=True)
    launch.assert_called_once()
    bound = dict(zip(params, launch.call_args.args))
    meta = launch.call_args.kwargs
    assert meta["FP8"] is True and meta["FP8_AS_F16"] is True
    assert not any(
        isinstance(a, torch.Tensor) and a.dtype == torch.float8_e4m3fn
        for a in launch.call_args.args
    )
    assert bound["x_ptr"].dtype == torch.uint8
    assert torch.equal(bound["x_ptr"], raw_x)
    assert bound["e4m3_lut_ptr"].dtype == torch.float16
    assert bound["e4m3_lut_ptr"].shape == (256,)
    assert torch.equal(
        bound["e4m3_lut_ptr"].view(torch.uint16),
        wg.e4m3_to_fp16_table().view(torch.uint16),
    )
    assert bound["e4m3_lut_ptr"] is wg.e4m3_fp16_lut(prepared.device)

    monkeypatch.setattr(wgg, "uses_fp16_e4m3_operands", lambda _dev: False)
    with patch.object(wgg._grouped_window_gemm_kernel, "run") as launch:
        prepared(xq, ids, rw, a_scale=a_scale, preserve=True)
    launch.assert_called_once()
    bound = dict(zip(params, launch.call_args.args))
    meta = launch.call_args.kwargs
    assert meta["FP8"] is True and meta["FP8_AS_F16"] is False
    assert bound["x_ptr"].dtype == torch.float8_e4m3fn
    assert bound["e4m3_lut_ptr"] is prepared.scale_all

    monkeypatch.setattr(
        wgg, "uses_fp16_e4m3_operands", lambda _dev: (_ for _ in ()).throw(AssertionError("value family"))
    )
    with patch.object(wgg._grouped_window_gemm_kernel, "run") as launch:
        cpu_stack(torch.zeros(4, 16, dtype=torch.bfloat16), ids, rw, preserve=True)
    meta = launch.call_args.kwargs
    assert meta["FP8"] is False and meta["FP8_AS_F16"] is False


@cuda
def test_grouped_bf16_matches_the_per_expert_oracle():
    rows, cols, experts = 768, 192, 4
    rates = [
        tuple(3 if c % 4 == 0 else 4 for c in range(cols)),      # rate 3: legacy repacker cannot pack
        tuple(5 if c % 3 == 0 else 2 for c in range(cols)),
        tuple(1 if c % 2 else 7 for c in range(cols)),
        tuple(8 if c % 5 == 0 else 4 for c in range(cols)),
    ]
    stack = _stack(rows, cols, "value", [11, 12, 13, 14], rates=rates)
    prepared = wgg.prepare_grouped_window_gemm([e.unit for e in stack], block_m=32, block_n=64, block_k=64)
    t, k = 32, 2
    x = torch.randn(t, cols, device="cuda").bfloat16()
    ids = torch.randint(0, experts, (t, k), device="cuda", dtype=torch.int32)
    rw = torch.rand(t, k, device="cuda")
    out = prepared(x, ids, rw)
    assert out.shape == (t, rows) and out.dtype == torch.bfloat16
    _within(out, _oracle(stack, x, ids, rw, "value"), "bf16 grouped vs the fp64 reference")


@cuda
def test_grouped_fp8_matches_the_per_expert_oracle():
    rows, cols, experts = 768, 192, 3
    rates = [
        tuple(3 if c % 4 == 0 else 4 for c in range(cols)),
        tuple(2 if c % 3 else 5 for c in range(cols)),
        (4,) * cols,
    ]
    stack = _stack(rows, cols, "e4m3", [21, 22, 23], rates=rates)
    prepared = wgg.prepare_grouped_window_gemm([e.unit for e in stack], block_m=32, block_n=64, block_k=64)
    t, k = 32, 2
    x = torch.randn(t, cols, device="cuda").bfloat16()
    ids = torch.randint(0, experts, (t, k), device="cuda", dtype=torch.int32)
    rw = torch.rand(t, k, device="cuda")
    out = prepared(x, ids, rw)
    _within(out, _oracle(stack, x, ids, rw, "e4m3"), "fp8 grouped vs the fp64 reference")


@cuda
def test_grouped_m_tails():
    rows, cols, experts = 768, 192, 4
    stack = _stack(rows, cols, "value", [31, 32, 33, 34])
    prepared = wgg.prepare_grouped_window_gemm([e.unit for e in stack], block_m=32, block_n=64, block_k=64)
    for t in (1, 8, 32, 128):
        x = torch.randn(t, cols, device="cuda").bfloat16()
        ids = torch.randint(0, experts, (t, 2), device="cuda", dtype=torch.int32)
        rw = torch.rand(t, 2, device="cuda")
        out = prepared(x, ids, rw)
        assert out.shape == (t, rows)
        _within(out, _oracle(stack, x, ids, rw, "value"), f"M tail T={t}")
    empty = torch.randn(0, cols, device="cuda").bfloat16()
    out = prepared(empty, torch.zeros(0, 2, device="cuda", dtype=torch.int32),
                   torch.zeros(0, 2, device="cuda"))
    assert out.shape == (0, rows)


@cuda
def test_grouped_empty_experts_and_repeated_ids():
    rows, cols = 768, 192
    stack = _stack(rows, cols, "value", [41, 42, 43, 44])
    prepared = wgg.prepare_grouped_window_gemm([e.unit for e in stack], block_m=32, block_n=64, block_k=64)
    t, k = 16, 2

    # experts 0 and 2 are never routed: computed, masked out
    x = torch.randn(t, cols, device="cuda").bfloat16()
    ids = torch.tensor([[1, 3]] * t, device="cuda", dtype=torch.int32)
    rw = torch.rand(t, k, device="cuda")
    out = prepared(x, ids, rw)
    _within(out, _oracle(stack, x, ids, rw, "value"), "experts 0 and 2 empty")

    # one token routes the same expert twice; another repeats across tokens
    ids = torch.zeros(t, k, device="cuda", dtype=torch.int32)
    ids[:, 1] = 2
    ids[0] = torch.tensor([1, 1], device="cuda")
    ids[1] = torch.tensor([3, 3], device="cuda")
    rw = torch.rand(t, k, device="cuda")
    out = prepared(x, ids, rw)
    _within(out, _oracle(stack, x, ids, rw, "value"), "repeated ids")

    # a zero route weight contributes nothing
    rw = torch.rand(t, k, device="cuda")
    rw[:, 0] = 0.0
    out = prepared(x, ids, rw)
    _within(out, _oracle(stack, x, ids, rw, "value"), "zero route weight")


@cuda
def test_grouped_per_expert_history_and_row_cut():
    """Every expert carries its own row-cut state: one zero-start, the rest
    seeded differently -- the TP2 row-cut case, oracle-seeded."""
    rows, cols, experts = 768, 192, 3
    inits = [
        None,
        torch.randint(0, 1 << L, (cols,), generator=torch.Generator().manual_seed(5),
                      dtype=torch.int32),
        torch.randint(0, 1 << L, (cols,), generator=torch.Generator().manual_seed(6),
                      dtype=torch.int32),
    ]
    stack = [Expert(rows, cols, (4,) * cols, 51 + i, init=inits[i]) for i in range(experts)]
    prepared = wgg.prepare_grouped_window_gemm([e.unit for e in stack], block_m=32, block_n=64, block_k=64)
    t, k = 24, 2
    x = torch.randn(t, cols, device="cuda").bfloat16()
    ids = torch.randint(0, experts, (t, k), device="cuda", dtype=torch.int32)
    rw = torch.rand(t, k, device="cuda")
    out = prepared(x, ids, rw)
    _within(out, _oracle(stack, x, ids, rw, "value"), "per-expert history and row cut")


@cuda
def test_grouped_routing_predicate_and_refusals():
    rows, cols = 512, 128
    stack = _stack(rows, cols, "value", [61, 62])
    prepared = wgg.prepare_grouped_window_gemm([e.unit for e in stack], block_m=32, block_n=64, block_k=64)
    ok = torch.tensor([[0, 1], [1, 0]], device="cuda", dtype=torch.int32)
    assert bool(wgg.routing_ids_ok(ok, 2))
    bad = torch.tensor([[0, 2], [1, 0]], device="cuda", dtype=torch.int32)
    assert not bool(wgg.routing_ids_ok(bad, 2))

    with pytest.raises(GrammarError, match="at least one"):
        wgg.prepare_grouped_window_gemm([])
    with pytest.raises(GrammarError, match="homogeneous"):
        wgg.prepare_grouped_window_gemm(
            [e.unit for e in stack]
            + [Expert(rows, cols + 16, (4,) * (cols + 16), 99).unit])
    x = torch.randn(8, cols, device="cuda").bfloat16()
    ids = torch.zeros(8, 2, device="cuda", dtype=torch.int32)
    rw = torch.zeros(8, 2, device="cuda")
    with pytest.raises(GrammarError, match="bf16"):
        prepared(torch.randn(8, cols, device="cuda"), ids, rw)
    with pytest.raises(GrammarError, match="share"):
        prepared(x, ids, rw[:, :1])
    x_nc = torch.randn(8, cols * 2, device="cuda").bfloat16()[:, ::2]
    assert not x_nc.is_contiguous()
    with pytest.raises(GrammarError, match="contiguous"):
        prepared(x_nc, ids, rw)
    with pytest.raises(GrammarError, match="rows"):
        prepared(x[:4], ids, rw)
    with pytest.raises(GrammarError, match="route-indexed"):
        prepared(x, ids, rw, route_input=True)
    with pytest.raises(GrammarError, match="two different stages"):
        prepared(x, ids, rw, preserve=True, route_input=True)
    wide = torch.empty(8, rows * 2, dtype=torch.float32, device="cuda")[:, ::2]
    assert not wide.is_contiguous()
    with pytest.raises(GrammarError, match="contiguous"):
        prepared(x, ids, rw, out=wide)


@cuda
def test_grouped_two_stage_moe_matches_the_route_preserving_oracle():
    """gate/up preserved per route -> SwiGLU -> down reduced, for BOTH families.

    The oracle mirrors vLLM's placement, not an algebraic equivalent:
    ``fused_moe.py`` dispatches gemm1 with ``apply_router_weight_on_input``
    (each kernel multiplies the fp32 accumulator by the route weight when
    ``MUL_ROUTED_WEIGHT`` is set, before the activation and the next A-quant)
    and gemm2 with ``not apply_router_weight_on_input``;
    ``topk_weight_and_reduce.py`` weights the per-route outputs only when the
    input did not already carry the weights, then sums.

    Checked STAGE-WISE against derived bounds (``fused_bound``), each stage
    on the exact input the kernel consumed: gemm1 per route within
    ``dense_bound`` (``S = 1``, the routing weight as one more multiply iff
    it is applied on input, one bf16 rounding) of the fp64 reference; the
    SwiGLU is this test's own torch op; gemm2 on that same bf16 activation --
    re-quantised by the route's own quantiser for E4M3 -- per route with the
    weight iff it was NOT applied on input, unrounded, then the fp32 route
    sum rounded once (``route_sum_bound``).  A placement error (a weight
    applied twice, or never) moves ``r`` by a factor of the weight and cannot
    pass.
    """
    rows_h, cols_h, inter, experts = 768, 192, 96, 3
    t, k = 16, 2
    seeds = [81, 82, 83]
    ids = torch.randint(0, experts, (t, k), device="cuda", dtype=torch.int32)
    rw = torch.rand(t, k, device="cuda")

    for family in ("value", "e4m3"):
        gu_stack = [Expert(2 * inter, cols_h, (4,) * cols_h, s, family=family)
                    for s in seeds]
        dn_stack = [Expert(rows_h, inter, (2 if i % 2 else 4,) * inter, s + 10,
                           family=family) for i, s in enumerate(seeds)]
        gu = wgg.prepare_grouped_window_gemm([e.unit for e in gu_stack],
                                             block_m=32, block_n=64, block_k=64)
        dn = wgg.prepare_grouped_window_gemm([e.unit for e in dn_stack],
                                             block_m=32, block_n=64, block_k=64)
        x = torch.randn(t, cols_h, device="cuda").bfloat16()
        a64 = _a64(family, x)

        for weight_input in (False, True):
            what = f"{family} apply_router_weight_on_input={weight_input}"
            route = gu(x, ids, rw, preserve=True,
                       apply_router_weight_on_input=weight_input)
            assert route.shape == (t, k, 2 * inter) and route.dtype == torch.bfloat16
            # gemm1: MUL_ROUTED_WEIGHT on the fp32 accumulator iff weight on input
            _within(route, _route_bounds(gu_stack, a64, ids, family,
                                         weight=rw if weight_input else None,
                                         rounded=True),
                    f"{what}: gemm1 per route")
            gate, up = route[..., :inter].float(), route[..., inter:].float()
            act = (torch.nn.functional.silu(gate) * up).bfloat16()
            flat = act.reshape(t * k, inter)
            out = dn(flat, ids, rw, route_input=True,
                     apply_router_weight_on_input=weight_input)
            assert out.shape == (t, rows_h)
            # gemm2 on the same activation: weighted iff not on input, the
            # routes summed unrounded in fp32, one bf16 rounding
            r2, b2 = _route_bounds(dn_stack, _a64(family, flat), ids, family,
                                   weight=None if weight_input else rw,
                                   rounded=False, route_input=True)
            _within(out, fb.route_sum_bound(r2, b2, top_k_dim=1), f"{what}: gemm2 reduced")
            if family == "e4m3":
                # the per-route scale must be indexed by route, not by token:
                # the prequantized path and the internal-quantizer path agree
                xq2, a2 = _quant(act.reshape(t * k, inter))
                out2 = dn(xq2, ids, rw, a_scale=a2, route_input=True,
                          apply_router_weight_on_input=weight_input)
                assert torch.equal(out2, out), "route-indexed a_scale disagrees"


@cuda
def test_grouped_out_buffer_is_overwritten_not_accumulated():
    rows, cols, experts = 768, 192, 3
    stack = _stack(rows, cols, "value", [91, 92, 93])
    prepared = wgg.prepare_grouped_window_gemm([e.unit for e in stack],
                                               block_m=32, block_n=64, block_k=64)
    x = torch.randn(8, cols, device="cuda").bfloat16()
    ids = torch.randint(0, experts, (8, 2), device="cuda", dtype=torch.int32)
    rw = torch.rand(8, 2, device="cuda")
    fresh = prepared(x, ids, rw)
    dirty = torch.full((8, rows), 7.5, dtype=torch.float32, device="cuda")
    reused = prepared(x, ids, rw, out=dirty)
    assert torch.equal(reused, fresh)


@cuda
def test_grouped_round_routes_is_the_stock_boundary():
    """Every route's down output is bf16 before the reduction -- vLLM's bf16
    cache13 plus moe_sum -- while the default fp32 reduction rounds once at
    the end; the two are different arithmetic and the mode is explicit."""
    rows, cols, experts = 768, 192, 3
    stack = _stack(rows, cols, "value", [201, 202, 203])
    prepared = wgg.prepare_grouped_window_gemm([e.unit for e in stack],
                                               block_m=32, block_n=64, block_k=64)
    t, k = 16, 2
    x = torch.randn(t, cols, device="cuda").bfloat16()
    ids = torch.randint(0, experts, (t, k), device="cuda", dtype=torch.int32)
    rw = torch.rand(t, k, device="cuda")
    out = prepared(x, ids, rw, round_routes=True)
    # every route rounded to bf16 before the fp32 sum: the per-route bound
    # ends in half a bf16 ulp, the sum adds gamma(top_k) and one rounding
    _within(out, _oracle(stack, x, ids, rw, "value", round_routes=True), "round_routes")
    plain = prepared(x, ids, rw, round_routes=False)
    assert not torch.allclose(out.float(), plain.float(), rtol=0, atol=0), \
        "the round_routes boundary must be observable"


@cuda
def test_grouped_call_captures_in_a_graph():
    rows, cols, experts = 768, 192, 3
    stack = _stack(rows, cols, "value", [71, 72, 73])
    prepared = wgg.prepare_grouped_window_gemm([e.unit for e in stack], block_m=32, block_n=64, block_k=64)
    t, k = 32, 2
    x = torch.randn(t, cols, device="cuda").bfloat16()
    ids = torch.randint(0, experts, (t, k), device="cuda", dtype=torch.int32)
    rw = torch.rand(t, k, device="cuda")
    y = prepared(x, ids, rw)
    graph = torch.cuda.CUDAGraph()
    out = torch.zeros_like(y, dtype=torch.float32)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            prepared(x, ids, rw)
    torch.cuda.current_stream().wait_stream(side)
    with torch.cuda.graph(graph):
        prepared(x, ids, rw, out=out)
    graph.replay()
    assert torch.equal(out.bfloat16(), y)


@cuda
@pytest.mark.parametrize("force_fp16", [False, True], ids=["default", "forced-fp16"])
def test_grouped_fp8_prequantized_and_captures_in_a_graph(monkeypatch, force_fp16):
    """Grouped E4M3 matches between native quantizer and prequantized fp8
    activations, and replays bitwise inside a CUDA graph (both default and
    forced FP16-operand mode, including small P <= 16)."""
    if force_fp16:
        from tessera import window_gemm as wg
        monkeypatch.setattr(wg, "uses_fp16_e4m3_operands", lambda _dev: True)
        monkeypatch.setattr(wgg, "uses_fp16_e4m3_operands", lambda _dev: True)
    rows, cols, experts = 768, 192, 3
    stack = _stack(rows, cols, "e4m3", [171, 172, 173])
    prepared = wgg.prepare_grouped_window_gemm([e.unit for e in stack], block_m=32, block_n=64, block_k=64)
    compute_only = wgg.prepare_grouped_window_gemm(
        [e.unit for e in stack], block_m=32, block_n=64, block_k=64, quantizer=None
    )
    for t, k in ((5, 2), (19, 2)):
        x = torch.randn(t, cols, device="cuda").bfloat16()
        ids = torch.randint(0, experts, (t, k), device="cuda", dtype=torch.int32)
        rw = torch.rand(t, k, device="cuda")

        y_native = prepared(x, ids, rw, preserve=True)
        xq, a_scale = _quant(x)
        y_pre = compute_only(xq, ids, rw, a_scale=a_scale, preserve=True)
        assert torch.equal(y_pre, y_native)
        _within(y_pre, _route_bounds(stack, _a64("e4m3", x), ids, "e4m3", rounded=True),
                f"fp8 grouped prequantized preserve t={t}")

    out = torch.empty_like(y_pre)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            compute_only(xq, ids, rw, a_scale=a_scale, out=out, preserve=True)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compute_only(xq, ids, rw, a_scale=a_scale, out=out, preserve=True)
    graph.replay()
    assert torch.equal(out, y_pre)


@cuda
@pytest.mark.parametrize("force_fp16", [False, True], ids=["default", "forced-fp16"])
@pytest.mark.parametrize("include_nan", [False, True])
def test_grouped_fp8_all_256_bytes_exact_parity(monkeypatch, force_fp16, include_nan):
    """Exercise all 256 E4M3FN byte patterns (+/-0, 14 subnormals, normals up
    to +-448, and 0x7F/0xFF NaNs) through the grouped Triton kernel in both
    default and forced FP16-operand modes."""
    import dataclasses

    if force_fp16:
        from tessera import window_gemm as wg
        monkeypatch.setattr(wg, "uses_fp16_e4m3_operands", lambda _dev: True)
        monkeypatch.setattr(wgg, "uses_fp16_e4m3_operands", lambda _dev: True)

    rows, cols = 256, 67
    rates = tuple(1 if c % 5 == 0 else (2 if c % 3 else 4) for c in range(cols))
    expert = Expert(rows, cols, rates, 1922, family="e4m3")
    codes = (torch.arange(1 << L, dtype=torch.int64) & 0xFF).to(torch.uint8).cuda()
    native = torch.arange(256, dtype=torch.uint8)
    if not include_nan:
        native[0x7F] = 0x7E
        native[0xFF] = 0xFE
    unit = dataclasses.replace(expert.unit, codes_of_state=codes, native=native.cuda())
    decoded_bytes = native[codes.cpu()[expert.states].long()]
    if include_nan:
        assert int((decoded_bytes == 0x7F).sum()) > 0 and int((decoded_bytes == 0xFF).sum()) > 0
    else:
        assert int(decoded_bytes.unique().numel()) == 254

    prepared = wgg.prepare_grouped_window_gemm([unit], block_m=32, block_n=64, block_k=64, quantizer=None)
    x_onehot = torch.eye(cols, dtype=torch.float16, device="cuda").to(torch.float8_e4m3fn)
    a_one = torch.ones(cols, dtype=torch.float32, device="cuda")
    ids = torch.zeros(cols, 1, dtype=torch.int32, device="cuda")
    rw = torch.ones(cols, 1, dtype=torch.float32, device="cuda")
    y_w = prepared(x_onehot, ids, rw, a_scale=a_one, preserve=True).squeeze(1)
    w64 = decoded_bytes.view(torch.float8_e4m3fn).double().cuda()
    ref_w = (((x_onehot.double() @ w64.t()).float() * a_one[:, None]) * unit.scale[None, :]).bfloat16()
    torch.testing.assert_close(y_w, ref_w, rtol=0, atol=0, equal_nan=True)

    unit_eye = dataclasses.replace(
        unit,
        codes_of_state=torch.zeros(1 << L, dtype=torch.uint8, device="cuda"),
        native=torch.full(
            (256,), int(torch.tensor(1.0, dtype=torch.float8_e4m3fn).view(torch.uint8).item()),
            dtype=torch.uint8, device="cuda",
        ),
    )
    prep_eye = wgg.prepare_grouped_window_gemm([unit_eye], block_m=32, block_n=64, block_k=64, quantizer=None)
    act_bytes = torch.zeros((256, cols), dtype=torch.uint8, device="cuda")
    act_col = torch.arange(256, dtype=torch.uint8, device="cuda")
    if not include_nan:
        act_col[0x7F] = 0x7E
        act_col[0xFF] = 0xFE
    act_bytes[:, 0] = act_col
    xq_all = act_bytes.view(torch.float8_e4m3fn)
    a_256 = (torch.rand(256, generator=torch.Generator().manual_seed(1925)) + 0.5).cuda()
    ids_256 = torch.zeros(256, 1, dtype=torch.int32, device="cuda")
    rw_256 = torch.ones(256, 1, dtype=torch.float32, device="cuda")
    y_a = prep_eye(xq_all, ids_256, rw_256, a_scale=a_256, preserve=True).squeeze(1)
    ref_a = ((xq_all.float()[:, 0:1] * a_256[:, None]) * unit.scale[None, :]).bfloat16()
    torch.testing.assert_close(y_a, ref_a, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("field", ["routing_weights", "table_all", "out", "x"])
@pytest.mark.parametrize("m", [0, 1])
def test_grouped_negative_view(field, m):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    unit = Expert(16, 16, (4,) * 16, 7, device=device).unit
    p = wgg.prepare_grouped_window_gemm([unit])
    args = dict(x=torch.ones(m, p.cols, dtype=torch.bfloat16, device=device),
                expert_ids=torch.zeros(m, 1, dtype=torch.int32, device=device),
                routing_weights=torch.ones(m, 1, device=device), out=torch.ones(m, p.rows, device=device))
    backing = args["out"]
    if field == "table_all":
        p = replace(p, table_all=p.table_all._neg_view())
    else:
        args[field] = args[field]._neg_view()
    with pytest.raises(GrammarError, match=rf"^{field} .*negative view"):
        p(**args)
    assert torch.all(backing == 1)
