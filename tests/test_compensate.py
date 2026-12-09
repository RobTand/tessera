"""The compensation module: the LDL identity, and the slice-equals-whole property.

The second is what makes compensation a *preprocessing* step rather than an
encoder change, so it is the property that has to hold exactly, not
approximately.
"""
from fractions import Fraction

import pytest
import torch

from tessera.alphabet import E2M1_GRID, build_forest, tuple_grid
from tessera.compensate import (block_ldl, block_penalty, choose_ldl_block,
                                compensated_targets, regularize_hessian)
from tessera.errors import GrammarError
from tessera.decode import reconstruct_unit
from tessera.encode import encode_unit
from tessera.grammar import bresenham_rate_schedule
from tessera.manifest import RotationState
from tessera.trellis import ConvCode

CC = ConvCode(memory=6)

#: Two tests below encode through ``encode_unit``, which is a GPU job.  They
#: had no guard, so a host-safe run (``CUDA_VISIBLE_DEVICES=""``, which is how
#: this suite runs while a serve holds the box) reported four RED tests that
#: were only ever absent hardware -- a failure that says nothing about the code
#: and hides one that would.  Same spelling as test_merge_guard.py and
#: test_ldlq_lut_plane.py.
cuda = pytest.mark.skipif(not torch.cuda.is_available(),
                          reason="the encoder is a GPU job")


def _hessian(n, tokens=512, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, n, generator=generator)
    return x.T @ x, tokens


def _plan(cols, arity):
    grid = tuple_grid(E2M1_GRID, arity, partition="coset") if arity > 1 else E2M1_GRID
    rates = bresenham_rate_schedule(Fraction(grid.rate_cap), cols, cap=grid.rate_cap)
    return grid, rates, {r: build_forest(r, grid=grid) for r in sorted(set(rates))}


def test_block_ldl_reproduces_the_hessian():
    """H = L D L^T with D block-diagonal, and L unit-block-lower."""
    raw, count = _hessian(64)
    H = regularize_hessian(raw, count=count)
    block = 16
    L = block_ldl(H.clone(), block)
    m = 64 // block
    blocked = L.view(m, block, m, block).permute(0, 2, 1, 3)
    for i in range(m):
        assert torch.equal(blocked[i, i], torch.eye(block))
        for j in range(i + 1, m):
            assert torch.equal(blocked[i, j], torch.zeros(block, block))
    # Recover D from L and check the factorisation.
    D = torch.linalg.solve(L, torch.linalg.solve(L, H).T).T
    assert torch.allclose(L @ D @ L.T, H, atol=1e-3, rtol=1e-3)
    off = D.clone()
    for i in range(m):
        off[i * block:(i + 1) * block, i * block:(i + 1) * block] = 0
    assert off.abs().max() < 1e-3 * D.abs().max()


def test_block_ldl_solves_triangular_blocks_without_an_explicit_inverse():
    """#34.2: normalise by triangular solve, not ``torch.linalg.inv``.

    The diagonal blocks of the Cholesky factor are unit-lower-triangular, so
    right-dividing each block-column by one is a triangular solve -- exact and
    cheaper than forming the inverse and multiplying.  An explicit inverse of
    a triangular factor is never the tool, so the module must not contain one;
    that source rule is the discriminator (it fails while ``inv`` is there).
    The functional half below is the equivalence receipt: on a regularised
    Hessian both paths agree to well within float32 precision, so the fix
    changes the tool, not the mathematics.
    """
    import pathlib

    import tessera.compensate as compensate

    source = pathlib.Path(compensate.__file__).read_text()
    assert "linalg.inv" not in source, (
        "compensate.py forms an explicit inverse; triangular blocks are solved, "
        "not inverted (use torch.linalg.solve_triangular)"
    )
    assert "solve_triangular" in source, (
        "compensate.py normalises the Cholesky diagonal blocks with no "
        "triangular solve in sight"
    )

    raw, count = _hessian(64)
    H = regularize_hessian(raw, count=count)
    block = 16
    solved = block_ldl(H.clone(), block)
    # Reference: the old explicit-inverse path, recomputed here, not read
    # from the module -- the point is that the two tools agree.
    Lc = torch.linalg.cholesky(H)
    m = 64 // block
    diag = torch.diagonal(
        Lc.reshape(m, block, m, block), dim1=0, dim2=2
    ).permute(2, 0, 1)
    expected = Lc.clone()
    view = expected.view(64, m, block)
    inverted = torch.linalg.inv(diag)
    for index in range(m):
        view[:, index, :] = view[:, index, :] @ inverted[index]
    expected = view.reshape(64, 64).contiguous()
    blocked = expected.view(m, block, m, block).permute(0, 2, 1, 3)
    idx = torch.arange(m)
    blocked[idx, idx] = torch.eye(block)
    # Bound from the dtype's precision, scaled by the block width in the
    # standard backward-error form for a triangular solve -- not a tuning
    # constant.  Measured agreement in this tree is ~3e-8, ~60x inside it.
    bound = block * torch.finfo(torch.float32).eps
    assert (solved - expected).abs().max().item() < bound


def test_regularize_survives_a_dead_input_channel():
    raw, count = _hessian(32)
    raw[7, :] = 0
    raw[:, 7] = 0
    H = regularize_hessian(raw, count=count)
    torch.linalg.cholesky(H)          # raises if the damping did not take


def test_an_exact_encoder_compensates_to_nothing():
    """With a lossless encoder the residual is zero, so the target never moves."""
    weight = torch.randn(8, 64)
    raw, count = _hessian(64)
    L = block_ldl(regularize_hessian(raw, count=count), 16)
    target, recon = compensated_targets(
        weight, L, lambda slice_, start, stop: slice_.clone(), block=16
    )
    assert torch.equal(target, weight.float())
    assert torch.equal(recon, weight.float())


def _block_ldl_per_block(H, block):
    """The pre-#2461 schedule, kept as the independent control: one triangular
    solve per block-column, written back in place."""
    n = H.shape[0]
    m = n // block
    L = torch.linalg.cholesky(H)
    diag = torch.diagonal(L.reshape(m, block, m, block), dim1=0, dim2=2).permute(2, 0, 1)
    view = L.view(n, m, block)
    for i in range(m):
        view[:, i, :] = torch.linalg.solve_triangular(diag[i].T, view[:, i, :].T, upper=True).T
    L = view.reshape(n, n).contiguous()
    index = torch.arange(m, device=L.device)
    L.view(m, block, m, block).permute(0, 2, 1, 3)[index, index] = torch.eye(
        block, device=L.device, dtype=L.dtype)
    return L


@pytest.mark.parametrize("block", [4, 32])
def test_block_ldl_solves_every_block_column_in_one_call(monkeypatch, block):
    """#2461: the ``n / block`` solves are independent, so they are one batch.

    Block ``i`` reads only diagonal block ``i`` and writes only block-column
    ``i``; a loop of single solves pays one launch train per block for no
    change in meaning (64 per factor at ``n = 2048``, block 32).
    """
    calls = []
    solve = torch.linalg.solve_triangular
    monkeypatch.setattr(torch.linalg, "solve_triangular",
                        lambda *a, **k: calls.append(a[0].shape) or solve(*a, **k))
    raw, count = _hessian(128)
    block_ldl(regularize_hessian(raw, count=count), block)
    assert len(calls) == 1, (
        f"block_ldl ran {len(calls)} triangular solves for {128 // block} "
        "independent block-columns; they are one batched call")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
@pytest.mark.parametrize("block", [4, 32, 128])
def test_batched_block_ldl_is_bit_identical_to_the_per_block_solve(device, block):
    """The batch moves no bit, at the production shape (Qwen4 ``n = 2048``).

    The blocks straddle PyTorch's CUDA dispatch threshold of 64: below it a
    single solve and the batch both reach cuBLAS ``trsmBatched`` (32 is the
    exporter's default block); at 128 the single solve takes ``trsm``, so the
    CUDA arm of that case is the one that can move bytes.
    """
    raw, count = _hessian(2048, tokens=256)
    H = regularize_hessian(raw, count=count).to(device)
    assert torch.equal(block_ldl(H.clone(), block), _block_ldl_per_block(H.clone(), block))


@cuda
@pytest.mark.parametrize("arity,rotation", [(1, RotationState.NONE),
                                            (2, RotationState.NONE),
                                            (2, RotationState.R_IN_ONLY)])
def test_encoding_a_slice_equals_the_span_of_a_whole_encode(arity, rotation):
    """The property that lets compensation be preprocessing rather than surgery.

    Columns are independent in ``viterbi_columns`` and scale groups are
    within-row spans, so an aligned slice must encode bit-identically.  If this
    ever fails, ``compensated_targets``' returned target no longer describes
    what was actually built and the arm is a confound.
    """
    cols, block = 512, 256
    weight = torch.randn(64, cols, device="cuda") * 0.02
    grid, rates, forests = _plan(cols, arity)

    def run(w, rate_slice):
        unit = encode_unit(w, forests, rate_slice, CC, rotation=rotation,
                           with_diagonals=False, completion=0, group=32, half=16)
        return reconstruct_unit(unit, forests, CC)

    whole = run(weight, rates)
    for start in range(0, cols, block):
        stop = start + block
        piece = run(weight[:, start:stop].contiguous(), rates[start:stop])
        assert torch.equal(piece, whole[:, start:stop])


@cuda
def test_the_stitching_path_floors_at_the_encoders_own_scale_group():
    """Whose floor ``choose_ldl_block`` has to be told (tessera#95).

    This path hands the encoder one slice at a time, so a block narrower than
    the encoder's scale group asks it to fit a group's scale to part of a
    group -- and the encoder refuses outright rather than building something
    no whole-matrix pass would produce.  That refusal *is* the floor, so the
    floor is read off the encoder the caller holds (its ``group``, and its
    rotation block) and handed to the chooser, which never guesses it.  The
    production path, ``encode_unit(ldl=...)``, shares one plane across the
    blocks and has no such floor -- see ``test_ldlq_lut_plane.py``.
    """
    cols, group = 128, 32
    weight = torch.randn(16, cols, device="cuda") * 0.02
    grid, rates, forests = _plan(cols, 2)
    raw, count = _hessian(cols)
    H = regularize_hessian(raw, count=count).cuda()

    def encode(w, start, stop):
        unit = encode_unit(w, forests, rates[start:stop], CC,
                           rotation=RotationState.NONE, with_diagonals=False,
                           completion=0, group=group, half=16)
        return reconstruct_unit(unit, forests, CC)

    # at the encoder's own group the slices are legal ...
    compensated_targets(weight, block_ldl(H.clone(), group), encode, block=group)
    # ... and below it the encoder itself refuses
    with pytest.raises(GrammarError, match="scale groups"):
        compensated_targets(weight, block_ldl(H.clone(), group // 2), encode,
                            block=group // 2)
    # so that is the floor this caller states, and the chooser holds it
    b = choose_ldl_block(H, max_penalty=block_penalty(H, group), floor=group)
    assert b >= group and b % group == 0


def test_block_ldl_solves_without_forming_an_inverse(monkeypatch):
    """#34.2: ``block_ldl`` must triangular-solve, not explicitly invert.

    The diagonal blocks of the Cholesky factor are unit-triangular work: the
    normalisation ``X = A @ inv(D)`` is exactly ``D^T X^T = A^T``, solved
    without forming ``inv(D)``.  Forming it is both slower and less stable,
    for no change in meaning.  Patching ``torch.linalg.inv`` to raise makes
    the old path fail where it stands, while the solved path still factorises
    to within ``n`` unit roundoffs -- the bound is ``n * eps`` of the working
    dtype, not a round number.
    """
    raw, count = _hessian(64)
    H = regularize_hessian(raw, count=count)

    def _boom(*args, **kwargs):
        raise AssertionError("block_ldl formed torch.linalg.inv")

    monkeypatch.setattr(torch.linalg, "inv", _boom)
    block = 16
    L = block_ldl(H.clone(), block)

    eps = torch.finfo(L.dtype).eps
    tol = H.shape[0] * eps
    D = torch.linalg.solve(L, torch.linalg.solve(L, H).T).T
    rel = float(((L @ D @ L.T - H).abs().max() / H.abs().max()))
    assert rel < tol, f"factorisation rel {rel:.3e} exceeds n*eps {tol:.3e}"
    m = H.shape[0] // block
    off = D.clone()
    for i in range(m):
        off[i * block:(i + 1) * block, i * block:(i + 1) * block] = 0
    offrel = float(off.abs().max() / D.abs().max())
    assert offrel < tol, f"off-block rel {offrel:.3e} exceeds n*eps {tol:.3e}"


@cuda
def test_compensation_lowers_the_hessian_weighted_error():
    """The mechanism does what it claims on real trellis output.

    Not a tolerance check on a magic number -- just that routing the residual
    of already-encoded input blocks into the ones still to come reduces the
    quantity the loss actually charges.
    """
    torch.manual_seed(0)
    cols, block = 512, 256
    weight = torch.randn(64, cols, device="cuda") * 0.02
    grid, rates, forests = _plan(cols, 2)
    raw, count = _hessian(cols, tokens=2048)
    H = regularize_hessian(raw, count=count).cuda()
    L = block_ldl(H.clone(), block)

    def encode(w, start, stop):
        unit = encode_unit(w, forests, rates[start:stop], CC,
                           rotation=RotationState.NONE, with_diagonals=False,
                           completion=0, group=32, half=16)
        return reconstruct_unit(unit, forests, CC)

    plain = encode(weight, 0, cols)
    _, compensated = compensated_targets(weight, L, encode, block=block)

    def charge(recon):
        d = (weight.float() - recon)
        return float((d @ H * d).sum())

    assert charge(compensated) < charge(plain)
