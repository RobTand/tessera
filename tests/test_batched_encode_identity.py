"""The batch axis of the encoder writes each unit's bytes, not nearly its bytes.

``encode.encode_units`` and ``export.encode_linears`` (tessera#385) run ``B``
same-shape units through one LDLQ schedule with every Viterbi call joined
along the column axis.  The contract is *identity*: the blob each unit gets
out of the batch is byte for byte the blob ``encode_linear`` writes for it
alone, at every shipping family, with LDLQ on and the default refit
schedule.  Columns are independent inside both trellises, which is the
property the whole batch rests on -- and a trellis is a chain of decisions,
so anything less than identity here is a different artifact.

Pre-fix, on the base without the batch axis, every test in this file fails
at import: ``ImportError: cannot import name 'encode_units' from
'tessera.encode'``.
"""
import pytest
import torch

from tessera.alphabet import BF16_GRID, E2M1_GRID, E4M3_GRID, tuple_grid
from tessera.encode import encode_unit, encode_units
from tessera.errors import GrammarError
from tessera.export import (
    ActivationSource, DEFAULT_CODE, DEFAULT_SCALE_REFIT, encode_linear,
    encode_linear_planes, encode_linears, encode_linears_planes, tcq_cap_q256,
    wire_recipe)
from tessera.manifest import BodyKind

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the trellises are CUDA")

ROWS, COLS = 64, 256
K2 = tuple_grid(E2M1_GRID, 2)
#: One rung per shipping family, at the rung the campaign encodes them
#: (PrismaQuant #275): BF16_K1@1792 and E4M3_K1@1024 are the window body over
#: the CHANNEL plane; E2M1_K2@896 is the coset trellis over the LUT plane at
#: its cap.  E4M3@1042 is the Bresenham mix of two rates, so the per-(block,
#: rate) column index is exercised with two rates inside every block.
FAMILIES = [
    ("BF16_K1@1792", BF16_GRID, 1792),
    ("E4M3_K1@1024", E4M3_GRID, 1024),
    ("E2M1_K2@896", K2, 896),
    ("E4M3_K1@1042", E4M3_GRID, 1042),
    # The PACT G2 routed rung: the window body over the CHANNEL plane with R4
    # and R5 columns inside every LDLQ block, so each span's two rate calls run
    # as one group on separate streams (``encode._run_group``).
    ("BF16_K1@1088", BF16_GRID, 1088),
    # Half-integer Bresenham mix (step-2 arithmetic progression per LDLQ block:
    # R3 on even columns, R4 on odd columns) exercises strided slice views.
    ("E4M3_K1@896", E4M3_GRID, 896),
]
assert FAMILIES[2][2] == tcq_cap_q256(K2)
assert wire_recipe(K2, 896).body is BodyKind.TCQ


def _weights(seed, rows=ROWS, cols=COLS):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.randn(rows, cols, generator=g) * 0.02
    w[3, 7] = 0.6                     # a heavy tail, so the planes have work
    return w.to(device="cuda", dtype=torch.bfloat16).contiguous()


def _hessian(seed, cols=COLS):
    """A PSD input Hessian with real off-block structure: iid inputs would
    make H the identity, under which LDLQ compensates nothing."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(4 * cols, cols, generator=g)
    mix = torch.eye(cols) + torch.randn(cols, cols, generator=g) / cols ** 0.5
    x = x @ mix
    x[:, ::29] *= 5.0
    return (x.T @ x).to(device="cuda", dtype=torch.float32)


def _source(count, seed=100):
    return ActivationSource(
        hessians={f"u{i}": _hessian(seed + i) for i in range(count)},
        provenance={"text_sha256": "0" * 64, "fit_tokens": 4 * COLS,
                    "fit_ids_sha256": "1" * 64},
    )


def _per_unit(source, weights, recipe):
    return [
        source.for_unit(f"u{i}", COLS, "cuda", scale_plane=recipe.scale_plane, weight=w)
        for i, w in enumerate(weights)
    ]


@cuda
@pytest.mark.parametrize("label,grid,q256", FAMILIES, ids=[f[0] for f in FAMILIES])
def test_the_batch_writes_each_units_own_bytes(label, grid, q256):
    """Two units through ``encode_linears`` against each alone through
    ``encode_linear``: the same bytes, unit by unit, with the exporter's
    round-trip verify on both sides."""
    recipe = wire_recipe(grid, q256)
    weights = [_weights(0), _weights(1)]
    per_unit = _per_unit(_source(2), weights, recipe)
    assert all(kw["ldl"] is not None for kw in per_unit), "LDLQ must be on"
    alone = [
        encode_linear(w, grid=grid, q256=q256, name=f"u{i}",
                      scale_refit=DEFAULT_SCALE_REFIT, **kw)
        for i, (w, kw) in enumerate(zip(weights, per_unit))
    ]
    together = encode_linears(
        weights, grid=grid, q256=q256, names=["u0", "u1"], per_unit=per_unit,
        scale_refit=DEFAULT_SCALE_REFIT)
    assert len(together) == 2
    for one, batched in zip(alone, together):
        assert batched.blob == one.blob
        assert batched.exact_bytes == one.exact_bytes
        assert batched.name == one.name
    # Two different units: a batch that wrote unit 0's bytes twice would
    # have passed the loop above only if the units were the same.
    assert together[0].blob != together[1].blob


@cuda
def test_three_units_at_two_rates_through_the_plane_entry():
    """``encode_linears_planes`` with explicit per-unit sequences, at the
    mixed-rate E4M3 rung, at B=3: codes, planes and sse per unit equal the
    unit alone."""
    grid, q256 = E4M3_GRID, 1042
    recipe = wire_recipe(grid, q256)
    weights = [_weights(s) for s in (5, 6, 7)]
    per_unit = _per_unit(_source(3, seed=200), weights, recipe)
    ldl = [kw["ldl"] for kw in per_unit]
    metric = [kw["refit_metric"] for kw in per_unit]
    block = {kw["ldl_block"] for kw in per_unit}
    assert len(block) == 1
    alone = [
        encode_linear_planes(w, grid=grid, q256=q256, name=f"u{i}", ldl=l,
                             ldl_block=next(iter(block)), refit_metric=m)
        for i, (w, l, m) in enumerate(zip(weights, ldl, metric))
    ]
    together = encode_linears_planes(
        weights, grid=grid, q256=q256, names=[f"u{i}" for i in range(3)],
        ldl=ldl, ldl_block=next(iter(block)), refit_metric=metric)
    for (exported, unit, _), (exported_b, unit_b, _) in zip(alone, together):
        assert exported_b.blob == exported.blob
        assert torch.equal(unit_b.codes, unit.codes)
        assert torch.equal(unit_b.scale_rows, unit.scale_rows)
        assert unit_b.scale_global == unit.scale_global
        assert unit_b.sse == unit.sse


@cuda
def test_encode_unit_is_the_batch_at_one():
    from tessera.manifest import ScalePlaneKind

    w = _weights(9)
    kw = dict(body=BodyKind.WINDOW, window_bits=10, span=1,
              scale_plane=ScalePlaneKind.CHANNEL, trellis_weighting="scale")
    one = encode_unit(w, E4M3_GRID, (4,) * COLS, DEFAULT_CODE, **kw)
    batch = encode_units([w], E4M3_GRID, (4,) * COLS, DEFAULT_CODE, **kw)
    assert len(batch) == 1
    assert torch.equal(one.codes, batch[0].codes)
    assert torch.equal(one.scale_rows, batch[0].scale_rows)
    assert one.sse == batch[0].sse


@cuda
def test_a_batch_that_is_not_one_call_is_refused():
    from tessera.manifest import ScalePlaneKind

    kw = dict(body=BodyKind.WINDOW, window_bits=10, span=1,
              scale_plane=ScalePlaneKind.CHANNEL, trellis_weighting="scale")
    rates = (4,) * COLS
    a, b = _weights(1), _weights(2)
    with pytest.raises(GrammarError, match="one shape"):
        encode_units([a, _weights(3, rows=2 * ROWS)], E4M3_GRID, rates, DEFAULT_CODE, **kw)
    with pytest.raises(GrammarError, match="one LDLQ schedule"):
        encode_units([a, b], E4M3_GRID, rates, DEFAULT_CODE,
                     ldl=[torch.eye(COLS, device="cuda"), None], **kw)
    with pytest.raises(GrammarError, match="entries for 2 units"):
        encode_units([a, b], E4M3_GRID, rates, DEFAULT_CODE, ldl=[None], **kw)
    with pytest.raises(GrammarError, match="at least one unit"):
        encode_units([], E4M3_GRID, rates, DEFAULT_CODE, **kw)


@cuda
def test_per_unit_settings_that_disagree_are_refused_by_key():
    grid, q256 = E4M3_GRID, 1024
    recipe = wire_recipe(grid, q256)
    weights = [_weights(0), _weights(1)]
    per_unit = _per_unit(_source(2), weights, recipe)
    per_unit[1]["refit_reach_floor"] = not per_unit[0]["refit_reach_floor"]
    with pytest.raises(GrammarError, match="refit_reach_floor"):
        encode_linears(weights, grid=grid, q256=q256, per_unit=per_unit)
    per_unit = _per_unit(_source(2), weights, recipe)
    with pytest.raises(ValueError, match="one spelling"):
        encode_linears(weights, grid=grid, q256=q256, per_unit=per_unit,
                       ldl=[kw["ldl"] for kw in per_unit])
    per_unit[0]["unrouted"] = 1
    with pytest.raises(GrammarError, match="unrouted"):
        encode_linears(weights, grid=grid, q256=q256, per_unit=per_unit)


@pytest.mark.parametrize("key,value", [
    ("ldl_block", 8), ("refit_reach_floor", True), ("refit_gauss_seidel", True),
])
@pytest.mark.parametrize("specified_unit", [0, 1])
def test_a_shared_setting_missing_from_one_mapping_is_refused(
        monkeypatch, key, value, specified_unit):
    """An omitted setting must not inherit another unit's explicit choice.

    Refuse before fixture work or CUDA allocation; neither is needed to
    diagnose a batch whose mappings disagree about its shared schedule.
    """
    from tessera import encoder_identity

    def reached_encode():
        pytest.fail("incomplete per_unit settings reached encoder fixture")

    monkeypatch.setattr(encoder_identity, "stamped_fixture_id", reached_encode)
    mappings = [{}, {}]
    mappings[specified_unit][key] = value
    with pytest.raises(GrammarError, match=key):
        encode_linears([torch.empty(64, 256)] * 2, grid=E4M3_GRID, q256=1024,
                       per_unit=mappings)


def test_constant_stride_slice_recognises_arithmetic_progressions():
    """Uniform runs (step 1) and strided Bresenham mixes (step >= 2) map to
    slices; irregular column sets return ``None`` and keep tensor indexing."""
    from tessera.encode import _constant_stride_slice

    assert _constant_stride_slice([]) == slice(0, 0)
    assert _constant_stride_slice([7]) == slice(7, 8)
    assert _constant_stride_slice([32, 33, 34, 35]) == slice(32, 36, 1)
    assert _constant_stride_slice([0, 2, 4, 6]) == slice(0, 7, 2)
    assert _constant_stride_slice([1, 3, 5, 7]) == slice(1, 8, 2)
    assert _constant_stride_slice([0, 4, 8, 12]) == slice(0, 13, 4)
    assert _constant_stride_slice([0, 1, 3]) is None
    assert _constant_stride_slice([5, 3, 1]) is None
    # Verify exact index equality against Python range slicing on a 64-col span.
    cols = list(range(64))
    for seq in ([0, 2, 4, 6, 8], [1, 3, 5, 7, 9], [16, 17, 18, 19], [3, 7, 11, 15]):
        slc = _constant_stride_slice(seq)
        assert slc is not None and cols[slc] == seq


@cuda
def test_batched_bad_ldl_diagonal_still_refused():
    """Batched LDL diagonal validation must still refuse a batch where any
    unit carries a non-identity diagonal block."""
    from tessera.manifest import ScalePlaneKind

    kw = dict(body=BodyKind.WINDOW, window_bits=10, span=1,
              scale_plane=ScalePlaneKind.CHANNEL, trellis_weighting="scale",
              scale_refit=1, ldl_block=32)
    rates = (4,) * COLS
    a, b = _weights(11), _weights(12)
    good = torch.eye(COLS, device="cuda")
    bad = good.clone()
    bad[1, 0] = 0.5
    with pytest.raises(GrammarError, match="diagonal blocks are not the identity"):
        encode_units([a, b], E4M3_GRID, rates, DEFAULT_CODE, ldl=[good, bad], **kw)


def test_batched_rank1_weight_with_ldl_keeps_grammar_error_precedence():
    """Batched LDL validation must not index ``weights[0].shape[1]`` before
    the named weight-rank GrammarError runs."""
    from tessera.manifest import ScalePlaneKind

    w = torch.zeros(16)
    eye = torch.eye(16)
    with pytest.raises(GrammarError, match="2-D"):
        encode_units(
            [w, w], E4M3_GRID, (4,) * 16, DEFAULT_CODE,
            body=BodyKind.WINDOW, window_bits=6, span=1,
            scale_plane=ScalePlaneKind.CHANNEL, ldl=[eye, eye], ldl_block=8,
            scale_refit=0,
        )


# --- CPU fixtures: the trellises have torch reference paths ------------------

CPU_ROWS, CPU_COLS, CPU_BLOCK = 16, 64, 16


def _cpu_weights(seed, rows=CPU_ROWS, cols=CPU_COLS):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.randn(rows, cols, generator=g) * 0.02
    w[3, 7] = 0.6
    return w


def _cpu_ldl(seed, cols=CPU_COLS, block=CPU_BLOCK):
    from tessera.compensate import block_ldl, regularize_hessian

    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(4 * cols, cols, generator=g)
    x[:, ::7] *= 4.0
    return block_ldl(regularize_hessian(x.T @ x, sigma_reg=1.0), block)


@pytest.mark.parametrize("grid,rate", [(E2M1_GRID, 3), (K2, 7)], ids=["E2M1", "E2M1x2"])
def test_a_rung_at_its_cap_reads_its_codes_without_a_completion_choice(monkeypatch, grid, rate):
    """At ``completion=0`` every anchor reaches one code, so the code IS the
    anchor's first descendant and the completion bits are zero; no argmin
    over a one-element axis may run (tessera#2472).

    Pre-fix: ``AssertionError: _completion_choice ran on a one-code
    reachable set``, raised from ``trellis_pass`` once per rate per LDLQ
    block per pass.
    """
    import tessera.encode as encode_mod
    from tessera.alphabet import build_forest
    from tessera.manifest import ScalePlaneKind

    def refused(*args, **kwargs):
        raise AssertionError("_completion_choice ran on a one-code reachable set")

    monkeypatch.setattr(encode_mod, "_completion_choice", refused)
    forest = build_forest(rate, grid=grid)
    rates = (rate,) * CPU_COLS
    kw = dict(completion=0, scale_plane=ScalePlaneKind.LUT, trellis_weighting="scale",
              ldl_block=CPU_BLOCK, scale_refit=2)
    weights = [_cpu_weights(s) for s in (1, 2)]
    ldl = [_cpu_ldl(s) for s in (3, 4)]
    alone = [encode_unit(w, forest, rates, DEFAULT_CODE, ldl=l, **kw)
             for w, l in zip(weights, ldl)]
    together = encode_units(weights, forest, rates, DEFAULT_CODE, ldl=ldl, **kw)
    # Independent of the encoder: the forest's own table, column 0.
    first = torch.tensor(forest.blocks, dtype=torch.long)[:, 0]
    for one, batched in zip(alone, together):
        assert torch.equal(one.codes, first[one.anchors])
        assert not bool(one.completion_bits.any())
        for plane in ("codes", "anchors", "body_bits", "completion_bits", "scale_refine"):
            assert torch.equal(getattr(batched, plane), getattr(one, plane)), plane


def _same_unit(one, batched):
    import dataclasses

    for field in dataclasses.fields(one):
        a, b = getattr(one, field.name), getattr(batched, field.name)
        if isinstance(a, torch.Tensor):
            assert torch.equal(a, b), field.name
        else:
            assert a == b, field.name


def _mixed(cols, rate_of):
    return tuple(rate_of(i) for i in range(cols))


# id, grid, rates(cols), body kwargs, cols, LDLQ, weight dtype.  ``rows=10``
# leaves each unit's ``[rows, 48]`` fp32 slab off the 512-byte granule, so a
# stacked buffer that is not pitched starts unit 1 somewhere else.
_BATCH_CASES = [
    ("tcq-e2m1-irregular-mix-lut", E2M1_GRID, lambda c: _mixed(c, lambda i: 2 if i % 7 < 2 else 3),
     dict(body=BodyKind.TCQ, completion=None, scale_plane="LUT", trellis_weighting="scale"),
     48, True, torch.float32),
    ("tcq-k2-cap-channel-floor", K2, lambda c: (7,) * c,
     dict(body=BodyKind.TCQ, completion=0, scale_plane="CHANNEL", trellis_weighting="scale",
          refit_reach_floor=True),
     48, True, torch.float32),
    ("tcq-k2-headroom-lut", K2, lambda c: (6,) * c,
     dict(body=BodyKind.TCQ, completion=None, scale_plane="LUT"),
     48, True, torch.float32),
    ("tcq-e2m1-span2-lut", E2M1_GRID, lambda c: (2,) * c,
     dict(body=BodyKind.TCQ, completion=None, span=2, scale_plane="LUT",
          trellis_weighting="scale"),
     48, True, torch.float32),
    ("tcq-e2m1-s6b-plain", E2M1_GRID, lambda c: _mixed(c, lambda i: 2 + i % 2),
     dict(body=BodyKind.TCQ, completion=None, scale_plane="S6B", trellis_weighting="scale"),
     64, False, torch.bfloat16),
    ("window-e4m3-bresenham-channel-floor", E4M3_GRID, lambda c: _mixed(c, lambda i: 3 + i % 2),
     dict(body=BodyKind.WINDOW, window_bits=10, scale_plane="CHANNEL", trellis_weighting="scale",
          refit_reach_floor=True),
     48, True, torch.float32),
    ("window-e4m3-mx", E4M3_GRID, lambda c: (4,) * c,
     dict(body=BodyKind.WINDOW, window_bits=10, scale_plane="MX", trellis_weighting="scale"),
     64, True, torch.float32),
    ("window-k2-lut", K2, lambda c: (6,) * c,
     dict(body=BodyKind.WINDOW, window_bits=12, scale_plane="LUT", trellis_weighting="scale"),
     48, True, torch.float32),
    ("window-e4m3-two-runs-channel-plain", E4M3_GRID, lambda c: _mixed(c, lambda i: 4 if i < 24 else 5),
     dict(body=BodyKind.WINDOW, window_bits=10, scale_plane="CHANNEL", trellis_weighting="scale"),
     48, False, torch.bfloat16),
]


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "hout"])
@pytest.mark.parametrize("label,grid,rates_of,kw,cols,with_ldl,dtype", _BATCH_CASES,
                         ids=[c[0] for c in _BATCH_CASES])
def test_three_units_through_the_batched_pass_are_each_unit_alone(
        label, grid, rates_of, kw, cols, with_ldl, dtype, weighted):
    """``encode_units`` at B=3 against ``encode_unit`` per unit, every
    ``EncodedUnit`` field, across both bodies, all four scale planes, arity 1
    and 2, completion level 0 and above it, span 1 and 2, slice and tensor
    column indices, the reach floor, and the plain pass beside LDLQ
    (tessera#2472).

    The invariant the batched pass must keep, so it passes on the base too.
    The ``hout`` arm gives each unit its own output Fisher ``row_weight``
    (tessera#2909); pre-fix it failed with ``TypeError: encode_unit() got an
    unexpected keyword argument 'row_weight'``.
    """
    from tessera.alphabet import build_forest
    from tessera.manifest import ScalePlaneKind

    rows = 10
    rates = rates_of(cols)
    kw = dict(kw, scale_plane=ScalePlaneKind[kw["scale_plane"]], scale_refit=2)
    forest = (grid if kw["body"] is BodyKind.WINDOW
              else {r: build_forest(r, grid=grid) for r in sorted(set(rates))})
    weights = [_cpu_weights(s, rows=rows, cols=cols).to(dtype) for s in (21, 22, 23)]
    ldl = [_cpu_ldl(s, cols=cols) for s in (31, 32, 33)] if with_ldl else [None] * 3
    if with_ldl:
        kw["ldl_block"] = CPU_BLOCK
    rws = [(torch.randn(rows, generator=torch.Generator().manual_seed(s)) * 1.5).exp()
           for s in (51, 52, 53)]
    alone = [encode_unit(w, forest, rates, DEFAULT_CODE, ldl=l, **kw,
                         **(dict(row_weight=r) if weighted else {}))
             for w, l, r in zip(weights, ldl, rws)]
    together = encode_units(weights, forest, rates, DEFAULT_CODE,
                            ldl=ldl if with_ldl else None, **kw,
                            **(dict(row_weight=rws) if weighted else {}))
    assert len(together) == 3
    for one, batched in zip(alone, together):
        _same_unit(one, batched)
    assert not torch.equal(together[0].codes, together[1].codes)


def test_a_none_weighted_batch_refuses_to_mix_weighted_and_unweighted_units():
    """Under ``trellis_weighting="none"`` an unweighted unit has no branch
    weight at all, so it cannot share a joined call with a weighted one."""
    from tessera.alphabet import build_forest
    from tessera.manifest import ScalePlaneKind

    rates = (3,) * CPU_COLS
    forest = build_forest(3, grid=E2M1_GRID)
    weights = [_cpu_weights(s) for s in (1, 2)]
    rows = weights[0].shape[0]
    kw = dict(completion=0, scale_plane=ScalePlaneKind.LUT, scale_refit=1)
    mixed = [None, torch.linspace(1.0, 2.0, rows)]
    with pytest.raises(GrammarError, match="runs one branch metric"):
        encode_units(weights, forest, rates, DEFAULT_CODE, row_weight=mixed, **kw)
    # A constant weight is no weight, so it batches with an unweighted unit.
    encode_units(weights, forest, rates, DEFAULT_CODE, row_weight=[None, torch.ones(rows)], **kw)
    # Under the scale weighting every unit has a branch weight already.
    batched = encode_units(weights, forest, rates, DEFAULT_CODE, row_weight=mixed,
                           trellis_weighting="scale", **kw)
    for w, r, unit in zip(weights, mixed, batched):
        _same_unit(encode_unit(w, forest, rates, DEFAULT_CODE, row_weight=r,
                               trellis_weighting="scale", **kw), unit)


def test_a_unit_added_to_the_batch_adds_no_per_block_work():
    """Each LDLQ block's arithmetic, gathers and scatters run once for the
    batch; a unit adds only its own ``residual @ ldl_factor`` per block.

    Counts every non-view aten op except ``mm`` that one more unit adds, at
    4 and at 8 LDLQ blocks.  ``scale_refit=0`` keeps the data-dependent refit
    loops out of the count.  Pre-fix (tessera#2472), each unit paid its own
    block loop, at ``0c2812385`` (Flux ``f6TCMGuCydZ``, CPU):
    ``AssertionError: {8: 4144, 16: 4092}``.
    """
    from torch.utils._python_dispatch import TorchDispatchMode

    from tessera.alphabet import build_forest
    from tessera.manifest import ScalePlaneKind

    class Ops(TorchDispatchMode):
        count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if not func.is_view and func.overloadpacket is not torch.ops.aten.mm:
                self.count += 1
            return func(*args, **(kwargs or {}))

    forest = build_forest(3, grid=E2M1_GRID)
    rates = (3,) * CPU_COLS

    def ops(count, block):
        weights = [_cpu_weights(s) for s in range(count)]
        ldl = [_cpu_ldl(40 + s, block=block) for s in range(count)]

        def run():
            return encode_units(weights, forest, rates, DEFAULT_CODE, ldl=ldl, ldl_block=block,
                                completion=0, scale_plane=ScalePlaneKind.LUT,
                                trellis_weighting="scale", scale_refit=0)

        run()                             # warm the table caches
        with Ops() as mode:
            run()
        return mode.count

    per_unit = {block: ops(3, block) - ops(2, block) for block in (8, 16)}
    assert per_unit[8] == per_unit[16], per_unit


def test_batched_pass_handles_float64_default_dtype_and_mixed_input_dtypes():
    """``_pitched`` stays fp32 under a non-default ``torch.get_default_dtype`` and
    mixed-dtype ``ldl=None`` batches compute each unit's division in its own dtype."""
    from tessera.alphabet import build_forest
    from tessera.manifest import ScalePlaneKind

    forest = build_forest(3, grid=E2M1_GRID)
    rates = (3,) * CPU_COLS
    w0 = _cpu_weights(61).to(torch.bfloat16)
    w1 = _cpu_weights(62).to(torch.float64)
    kw = dict(completion=0, scale_plane=ScalePlaneKind.LUT,
              trellis_weighting="scale", scale_refit=1)
    alone = [encode_unit(w, forest, rates, DEFAULT_CODE, **kw) for w in (w0, w1)]
    together = encode_units([w0, w1], forest, rates, DEFAULT_CODE, **kw)
    for one, batched in zip(alone, together):
        _same_unit(one, batched)

    weights = [_cpu_weights(s) for s in (71, 72)]
    ldl = [_cpu_ldl(s) for s in (81, 82)]
    ref = encode_units(weights, forest, rates, DEFAULT_CODE, ldl=ldl, ldl_block=CPU_BLOCK, **kw)
    prev = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        got = encode_units(weights, forest, rates, DEFAULT_CODE, ldl=ldl, ldl_block=CPU_BLOCK, **kw)
    finally:
        torch.set_default_dtype(prev)
    for want, actual in zip(ref, got):
        _same_unit(want, actual)


def test_batched_pass_edge_cases_grad_zero_rows_transposed_and_mixed_s6b_ldlq():
    """Cover grad-bearing LDLQ inputs, autocast LDLQ feedback, zero-row WINDOW
    and weighted completion encodes, isolated window_codes, transposed
    non-contiguous LDLQ layout preservation, and mixed-dtype S6B completion."""
    from tessera.alphabet import build_forest
    from tessera.encode import _Pass, _Schedule, _completion_choice, _encode_unit_steps, _run_pass
    from tessera.manifest import RotationState, ScalePlaneKind

    forest = build_forest(3, grid=E2M1_GRID)
    rates = (3,) * CPU_COLS
    kw = dict(completion=0, scale_plane=ScalePlaneKind.LUT,
              trellis_weighting="scale", scale_refit=1)

    # 1. Grad-bearing weights and LDL factors (both B=1 and B=2).
    w1, w2 = _cpu_weights(91), _cpu_weights(92)
    l1, l2 = _cpu_ldl(101), _cpu_ldl(102)
    ref1 = encode_unit(w1, forest, rates, DEFAULT_CODE, ldl=l1, ldl_block=CPU_BLOCK, **kw)
    ref2 = encode_unit(w2, forest, rates, DEFAULT_CODE, ldl=l2, ldl_block=CPU_BLOCK, **kw)
    got1 = encode_unit(w1.clone().requires_grad_(True), forest, rates, DEFAULT_CODE,
                       ldl=l1.clone().requires_grad_(True), ldl_block=CPU_BLOCK, **kw)
    _same_unit(ref1, got1)
    got_pair = encode_units(
        [w1.clone().requires_grad_(True), w2.clone().requires_grad_(True)],
        forest, rates, DEFAULT_CODE,
        ldl=[l1.clone().requires_grad_(True), l2.clone().requires_grad_(True)],
        ldl_block=CPU_BLOCK, **kw,
    )
    _same_unit(ref1, got_pair[0])
    _same_unit(ref2, got_pair[1])

    # 1b. Autocast-enabled LDLQ feedback uses `@` (preserving autocast dtype) at B=1 and B=2;
    # check against an independently computed BF16 feedback target (not just B=1 vs B=2).
    ac_step = _encode_unit_steps(
        w1, forest, rates, DEFAULT_CODE, rotation=RotationState.NONE,
        scale_plane=ScalePlaneKind.CHANNEL, refit_reach_floor=True,
        ldl=l1, ldl_block=CPU_BLOCK, scale_refit=1, completion=0,
    )
    ac_pass = ac_step.send(None)
    ac_step.close()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ac_units, ac_target = _run_pass([ac_pass], None)[0]
    res_hi = ac_pass.base[:, CPU_BLOCK:] - ac_units[:, CPU_BLOCK:] * ac_pass.scale
    want_bf16 = ac_pass.base[:, :CPU_BLOCK] + (
        res_hi.to(torch.bfloat16) @ ac_pass.ldl[CPU_BLOCK:, :CPU_BLOCK].to(torch.bfloat16)
    )
    want_fp32 = ac_pass.base[:, :CPU_BLOCK] + (res_hi @ ac_pass.ldl[CPU_BLOCK:, :CPU_BLOCK])
    assert torch.equal(ac_target[:, :CPU_BLOCK], want_bf16)
    assert not torch.equal(ac_target[:, :CPU_BLOCK], want_fp32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ac_alone = [encode_unit(w, forest, rates, DEFAULT_CODE, ldl=l, ldl_block=CPU_BLOCK, **kw)
                    for w, l in ((w1, l1), (w2, l2))]
        ac_batch = encode_units([w1, w2], forest, rates, DEFAULT_CODE,
                                ldl=[l1, l2], ldl_block=CPU_BLOCK, **kw)
    for one, batched in zip(ac_alone, ac_batch):
        _same_unit(one, batched)

    # 2. Zero-row WINDOW / CHANNEL encode + isolated window_codes + weighted zero-row completion.
    empty = torch.zeros(0, CPU_COLS, dtype=torch.float32)
    z1 = encode_unit(empty, E4M3_GRID, (4,) * CPU_COLS, DEFAULT_CODE,
                     body=BodyKind.WINDOW, window_bits=6,
                     scale_plane=ScalePlaneKind.CHANNEL,
                     trellis_weighting="none", scale_refit=0)
    z2 = encode_units([empty, empty.clone()], E4M3_GRID, (4,) * CPU_COLS, DEFAULT_CODE,
                      body=BodyKind.WINDOW, window_bits=6,
                      scale_plane=ScalePlaneKind.CHANNEL,
                      trellis_weighting="none", scale_refit=0)
    assert z1.codes.shape == (0, CPU_COLS)
    assert z2[0].window_codes is not z2[1].window_codes
    saved_wc = z2[1].window_codes.clone()
    z2[0].window_codes[0] ^= 1
    assert torch.equal(z2[1].window_codes, saved_wc)
    z2[0].window_codes[0] ^= 1
    for zb in z2:
        _same_unit(z1, zb)
    c_zero = _completion_choice(
        torch.zeros(0, 4, 1, 1), torch.zeros(0, 4, 2, 1), torch.zeros(0, 4), 0, 1,
    )
    assert c_zero.shape == (0, 4)

    # 3. Transposed (column-major) non-contiguous weights under LDLQ preserve strides on units.
    g = torch.Generator().manual_seed(111)
    t1 = (torch.randn(CPU_COLS, 10, generator=g) * 0.1).T
    t2 = (torch.randn(CPU_COLS, 10, generator=g) * 0.1).T
    assert not t1.is_contiguous() and not t2.is_contiguous()
    step_t = _encode_unit_steps(
        t1, forest, rates, DEFAULT_CODE, rotation=RotationState.NONE,
        ldl=l1, ldl_block=CPU_BLOCK, **kw,
    )
    first_pass = step_t.send(None)
    step_t.close()
    assert first_pass.base.stride() == t1.stride()
    out_units, _ = _run_pass([first_pass], None)[0]
    assert out_units.stride() == t1.stride()
    t_alone = [encode_unit(w, forest, rates, DEFAULT_CODE, rotation=RotationState.NONE,
                           ldl=l, ldl_block=CPU_BLOCK, **kw)
               for w, l in ((t1, l1), (t2, l2))]
    t_batch = encode_units([t1, t2], forest, rates, DEFAULT_CODE, rotation=RotationState.NONE,
                           ldl=[l1, l2], ldl_block=CPU_BLOCK, **kw)
    for one, batched in zip(t_alone, t_batch):
        _same_unit(one, batched)

    # 4. Mixed-dtype [fp32, fp64] S6B scale plane with LDLQ and completion > 0 (no rotation).
    forest2 = build_forest(2, grid=E2M1_GRID)
    rates2 = (2,) * CPU_COLS
    m32 = _cpu_weights(121).to(torch.float32)
    m64 = _cpu_weights(122).to(torch.float64)
    s6b_kw = dict(rotation=RotationState.NONE, completion=1, scale_plane=ScalePlaneKind.S6B,
                  trellis_weighting="scale", scale_refit=1)
    m_alone = [encode_unit(w, forest2, rates2, DEFAULT_CODE, ldl=l, ldl_block=CPU_BLOCK, **s6b_kw)
               for w, l in ((m32, l1), (m64, l2))]
    m_batch = encode_units([m32, m64], forest2, rates2, DEFAULT_CODE,
                           ldl=[l1, l2], ldl_block=CPU_BLOCK, **s6b_kw)
    for one, batched in zip(m_alone, m_batch):
        _same_unit(one, batched)

    # 5. _Pass.same_pass_as refuses differing vectors or window_codes even with matching keys.
    v_a = torch.zeros(4, 1)
    v_b = torch.ones(4, 1)
    wc_a = torch.zeros(4, dtype=torch.uint8)
    wc_b = torch.ones(4, dtype=torch.uint8)
    s_a = _Schedule(
        rates=(2, 2), rows=2, arity=1, body=BodyKind.WINDOW, body_dtype=torch.uint8,
        vectors=v_a, forests={}, code=DEFAULT_CODE, completion=0, span=1,
        window_codes=wc_a, window_bits=2, window_table_key=("k",), ldl_block=2,
        reach_floor=False,
    )
    s_diff_vec = _Schedule(
        rates=(2, 2), rows=2, arity=1, body=BodyKind.WINDOW, body_dtype=torch.uint8,
        vectors=v_b, forests={}, code=DEFAULT_CODE, completion=0, span=1,
        window_codes=wc_a, window_bits=2, window_table_key=("k",), ldl_block=2,
        reach_floor=False,
    )
    s_diff_wc = _Schedule(
        rates=(2, 2), rows=2, arity=1, body=BodyKind.WINDOW, body_dtype=torch.uint8,
        vectors=v_a, forests={}, code=DEFAULT_CODE, completion=0, span=1,
        window_codes=wc_b, window_bits=2, window_table_key=("k",), ldl_block=2,
        reach_floor=False,
    )
    base = torch.zeros(2, 2)
    assert not _Pass(s_a, base, base, None, None, ()).same_pass_as(
        _Pass(s_diff_vec, base, base, None, None, ()))
    assert not _Pass(s_a, base, base, None, None, ()).same_pass_as(
        _Pass(s_diff_wc, base, base, None, None, ()))


@pytest.mark.parametrize("grid,plane", [
    (E4M3_GRID, "CHANNEL"), (BF16_GRID, "CHANNEL"), (K2, "LUT"), (E4M3_GRID, "MX"),
], ids=["e4m3-channel", "bf16-channel", "lut16", "mx"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_four_refits_share_host_reads_and_write_each_blob(monkeypatch, grid, plane, device):
    """Count scale decisions at B=1 and B=8. Verify every unit against its own wire."""
    import sys
    from collections import Counter

    from tessera.manifest import ScalePlaneKind

    n = 8
    cols = 32
    weights = [(_cpu_weights(i, rows=cols, cols=10).T * (2 ** (i % 3))).to(device) for i in range(n)]
    ldls = [_cpu_ldl(i, cols, 8).to(device) for i in range(n)]
    ldls[::2] = [ldls[0]] * (n // 2)
    metrics = [l @ l.T for l in ldls]
    opts = dict(grid=grid, q256=512, body=BodyKind.WINDOW, window_bits=6,
                scale_plane=ScalePlaneKind[plane], verify=True, scale_refit=4, ldl_block=8,
                refit_reach_floor=plane == "CHANNEL", refit_gauss_seidel=plane == "LUT")
    names = [f"u{i}" for i in range(n)]
    per_unit = [dict(ldl=l, refit_metric=h if plane == "CHANNEL" else h.diag(),
                     refit_metric_trailing=h if plane == "LUT" else None)
                for l, h in zip(ldls, metrics)]
    alone = [encode_linear_planes(w, name=name, **kw, **opts)[0].blob
             for w, name, kw in zip(weights, names, per_unit)]
    counts = Counter()
    for op in ("__bool__", "__float__", "__int__", "tolist", "item"):
        original = getattr(torch.Tensor, op)

        def counted(t, *args, call=original, **kwargs):
            frame = sys._getframe(1)
            if frame.f_globals.get("__name__") == "tessera.scale_channel":
                counts["CHANNEL"] += 1
            elif frame.f_code.co_name == "_run_lut_fits":
                counts["LUT"] += 1
            elif frame.f_code.co_name in ("_pack_scales_mx", "_mx_alphabet", "_run_finite_checks",
                                           "_encode_unit_steps") and plane == "MX":
                counts["MX"] += 1
            return call(t, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, op, counted)
    observed = {}
    for size in (1, n):
        counts.clear()
        batch = encode_linears_planes(weights[:size], names=names[:size],
                                     per_unit=per_unit[:size], **opts)
        assert [exported.blob for exported, _, _ in batch] == alone[:size]
        observed[size] = counts[plane]
    # CHANNEL: median + initial floor + four refit floors. LUT: exponent +
    # five fit brackets. MX: finite check + shared reach (+ final SSE at B=1).
    limits = {"CHANNEL": (6, 6), "LUT": (6, 6), "MX": (3, 2)}[plane]
    print(plane, observed)
    assert all(0 < x <= limit for x, limit in zip(observed.values(), limits)), observed


def test_channel_refit_batches_metric_ranks_and_preserves_the_first_floor_error():
    from tessera import scale_channel as sc

    scales = torch.tensor([[0, float("nan"), 4, 64], [float("inf"), 0, -1, 0],
                           [0.25, 0.125, 0.0625, 0.5]])
    assert sc._channel_globals(scales) == [4., 1., 0.125]
    assert sc._channel_globals(scales[:, :0]) == [1.] * 3
    w = _cpu_weights(5, rows=7, cols=32)
    u = _cpu_weights(6, rows=7, cols=32)
    stored = torch.ones(7, dtype=torch.float16)
    metrics = [None, torch.arange(1, 33), torch.eye(32), None]
    globals_ = [1., 2., 1., 4.]
    for floors in ([None] * 4, [w.abs().amax(1)] * 4):
        requests = [sc._ChannelRefit(w, u, stored, g, m, f)
                    for g, m, f in zip(globals_, metrics, floors)]
        expected = [sc.refit_channel_scale(*r) for r in requests]
        for pair, want in zip(sc._run_channel_refits(requests), expected):
            assert all(torch.equal(a, b) for a, b in zip(pair, want))
    # Unit 2 belongs to unit 0's global group. Unit 1 must fail first.
    for i in (1, 2):
        requests[i] = requests[i]._replace(floor=torch.full((7,), 65505. * globals_[i]))
    with pytest.raises(GrammarError) as single:
        sc.refit_channel_scale(*requests[1])
    with pytest.raises(GrammarError) as batch:
        sc._run_channel_refits(requests)
    assert str(single.value) == str(batch.value) == (
        "7 of 7 row scale floors are above fp16's range over a global of 2.0; "
        "the largest is 131010.0 and the largest word is 131008.0")
