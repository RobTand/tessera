"""Trellis tables, encoded-unit schema, and LUT costs shared across encoder, decoder and serving."""
from __future__ import annotations

from dataclasses import dataclass
import functools

import torch

from .alphabet import (
    AnchorForest,
    E2M1_GRID,
    E2M1_VALUES,
    GridCacheKey,
    PayloadGrid,
    grid_cache_key,
)
from .errors import GrammarError
from .grammar import WINDOW_SOURCE_GAUSSIAN, release_quota, require_release_counts
from .manifest import BodyKind, RotationState, ScalePlaneKind
from .trellis import ConvCode, TCQ

E4M3_NORMAL_BYTES = (0x08, 0x7E)   # inclusive: 2^-6 .. 448
_CACHED_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _torch_mode_active() -> bool:
    """True while any dispatch, pre-dispatch, or function mode is active."""
    return bool(
        torch._C._len_torch_dispatch_stack()
        or torch._C._len_torch_function_stack()
        or torch._ops._len_torch_dispatch_stack_pre_dispatch()
    )


def require_memory(code: ConvCode) -> ConvCode:
    """Refuse a convolutional code with no memory, at both ends of the wire.

    The encoder reads a super-symbol's select bit as ``state >> (memory - 1)``
    and the decoder builds its start states as ``1 << (memory - 1)``.  At
    ``memory = 0`` those are a shift by minus one: torch evaluates the first as
    zero and raises nothing, so the vectorised trellis reports anchors it did
    not emit, and the second raises a bare ``ValueError: negative shift count``
    one layer later.  A code with no memory is not a degenerate case this
    trellis defines, and a silently wrong encode is worse than a refusal, so
    both ends refuse it by name.  ``ConvCode`` itself is wire (its memory and
    generators are bound into the encoder profile id) and is left alone; this
    is the check the two consumers make.
    """
    if code.memory < 1:
        raise GrammarError(
            f"a convolutional code needs at least one memory element, got "
            f"{code.memory}; the select bit is state >> (memory - 1) and the "
            f"decoder's start states are 1 << (memory - 1)"
        )
    return code


@functools.lru_cache(maxsize=32)
def _grid_peak_cached(key: GridCacheKey) -> float:
    return max(abs(v) for v in key.grid.values)


def _grid_peak(grid: PayloadGrid) -> float:
    """Largest magnitude in ``grid.values``, cached by ``grid_digest``."""
    key = grid_cache_key(grid)
    if key is None:
        return max(abs(v) for v in grid.values)
    return _grid_peak_cached(key)


@functools.lru_cache(maxsize=32)
def _grid_vector_table_cached(key: GridCacheKey, dtype: torch.dtype) -> torch.Tensor:
    with torch.inference_mode(False), torch.no_grad():
        grid = key.grid
        return (
            torch.tensor(grid.values, device="cpu", dtype=dtype)
            .reshape(grid.size, grid.arity)
            .contiguous()
        )


def _grid_vector_table_cpu(grid: PayloadGrid, dtype: torch.dtype) -> torch.Tensor:
    """Private CPU ``[size, arity]`` grid table, cached by ``(grid_digest, dtype)``."""
    key = None if _torch_mode_active() else grid_cache_key(grid)
    if key is None:
        return (
            torch.tensor(grid.values, device="cpu", dtype=dtype)
            .reshape(grid.size, grid.arity)
            .contiguous()
        )
    return _grid_vector_table_cached(key, dtype)


def e2m1_value_table(device=None, dtype=torch.float32) -> torch.Tensor:
    return torch.tensor(E2M1_VALUES, device=device, dtype=dtype)


def _cached_target(device, dtype: torch.dtype) -> "torch.device | None":
    """Return the concrete target device when the CPU grid table cache applies."""
    if dtype not in _CACHED_FLOAT_DTYPES or _torch_mode_active():
        return None
    target = torch.empty((), device=None).device if device is None else torch.device(device)
    return None if target.type == "meta" else target


def grid_value_table(
    grid: PayloadGrid = E2M1_GRID, device=None, dtype=torch.float32
) -> torch.Tensor:
    """``slot -> value`` for any payload grid.

    TESSERA-4 and TESSERA-8 are one construction at two grid widths, so every
    place that used to reach for the E2M1 table takes the forest's own grid
    instead.  ``e2m1_value_table`` survives as the TESSERA-4 spelling because
    the kernel lane and the NVFP4 materialiser are E2M1 by definition.
    """
    if grid.arity != 1:
        raise GrammarError(
            f"grid {grid.name} has arity {grid.arity}: a code decodes to "
            f"{grid.arity} values, not one. Use grid_vector_table."
        )
    target = _cached_target(device, dtype)
    if target is None:
        return torch.tensor(grid.values, device=device, dtype=dtype)
    return _grid_vector_table_cpu(grid, dtype).squeeze(1).to(device=target, copy=True)


def grid_vector_table(
    grid: PayloadGrid = E2M1_GRID, device=None, dtype=torch.float32
) -> torch.Tensor:
    """``[size, arity]`` -- every code's reconstruction, whatever its width.

    The scalar table is the ``arity == 1`` column of this one, so the encoder
    and decoder run the arity-1 path through the same expression: a sum over a
    length-1 axis is exact in floating point, which is what makes "arity 1 is
    byte-identical" a property rather than a hope.
    """
    target = _cached_target(device, dtype)
    if target is None:
        return torch.tensor(grid.values, device=device, dtype=dtype).reshape(
            grid.size, grid.arity
        )
    return _grid_vector_table_cpu(grid, dtype).to(device=target, copy=True)


class _Codes:
    """``EncodedUnit.codes``: the stored plane, or a window body's ``window_codes[anchors]``.

    The encoder stores no code plane for a window body (``None``): its codes
    are a function of its states, and an int64 copy of them held 8 bytes a
    position into the first Viterbi call, 4.07 GB at lm_head [248320, 2048]
    (tessera#2964).  A read computes them where the states are and keeps
    nothing.  Every unit that stores codes -- TCQ, a window body whose release
    moved some, a parsed unit's zero view -- reads them as stored.  The value lives
    in the instance ``__dict__`` under the field's own name, so ``copy.copy``
    and pickle carry what is stored and compute nothing.  Class access raises,
    which is how a dataclass field learns it has no default.
    """

    def __get__(self, unit, owner=None):
        if unit is None:
            raise AttributeError("codes")
        codes = unit.__dict__["codes"]
        return unit.window_codes.to(unit.anchors.device, torch.long)[unit.anchors] if codes is None else codes

    def __set__(self, unit, codes):
        unit.__dict__["codes"] = codes


@dataclass
class EncodedUnit:
    """One encoded Linear: every plane, plus what the accountant needs."""

    rates: "tuple[int, ...]"
    anchors: torch.Tensor        # [rows, cols] int64 forest anchor; int32 state under WINDOW
    codes: "torch.Tensor | None" = _Codes()   # [rows, cols] int64 grid code (``_Codes``)
    body_bits: torch.Tensor      # [rows, cols] uint8, the R input bits per position
    completion_bits: torch.Tensor  # [rows, cols] int64, the c completion bits
    scale_base: torch.Tensor     # [groups] uint8, E8M0 exponent byte
    scale_refine: torch.Tensor   # [halves] uint8, 4-bit refinement word
    release_index: torch.Tensor  # [n_released] int64, flat position indices
    release_code: torch.Tensor   # [n_released] int64, the override nibble
    # The unweighted squared error of this unit's reconstruction against the
    # weight it was built from, in the weight's own units -- ``sum (w - s q)^2``
    # over the planes and codes the unit carries, computed after release.
    # Diagnostic, never wire: no plane holds it and ``unit_artifact`` parses one
    # back as 0.0, so two units with different ``sse`` can be byte-identical.
    sse: float
    rotation: RotationState = RotationState.NONE
    rotation_block: int = 1
    diagonals: "Diagonals | None" = None   # segment 2a, None when not fitted
    # The segment-2b block geometry.  Stored because a decoder holding only the
    # planes cannot otherwise turn ``scale_base``/``scale_refine`` back into a
    # per-position scale: the byte counts alone do not say which axis they run
    # along.  These travel in the manifest geometry on the wire.
    group: int = 32
    half: int = 16
    # The completion depth this unit was *encoded* at, or None for "as deep as
    # each rate allows".  It is not the same as ``3 - R``: the encoder truncates
    # to ``min(completion, depth)`` (see ``encode_unit``), so a unit written at
    # completion=0 carries no completion information at all.  The serialiser
    # needs it to size the COMPLETION plane at the depth that was used rather
    # than the depth the rate leaves room for -- writing the wider plane is what
    # made every rung of a family weigh the same.
    completion_limit: "int | None" = None
    # How many scale-plane refits the encoder ran (``encode_unit``): that many
    # trellis passes and that many refits, the last refit trailing.  Not wire:
    # the bytes decode identically at any value.  Recorded because two units
    # built at different settings are different renderings of one weight, and
    # a merge that mixes them should be able to see that it did.
    scale_refit: int = 0
    # The super-symbol length L of the trellis (``trellis.py``): one select
    # bit per L positions, ``L - 1`` stored two-bit labels, ``LR + L - 1``
    # body bits per super-symbol.  Wire: the reader needs it to slice the body
    # and to replay the code, so it travels in the manifest and is bound into
    # the encoder profile id.  ``1`` is the per-position trellis, byte for byte.
    span: int = 1
    # The scale plane's *kind*.  ``S6B`` is ``scale_base`` + ``scale_refine``
    # read by ``scales_from_planes``.  ``LUT`` drops the base plane: the
    # SCALE_REFINE nibble indexes ``scale_lut`` -- up to sixteen distinct E4M3
    # bytes chosen per unit -- times ``scale_global``.  Same 4 bits per half,
    # half the plane's bytes, and the half's scale is still one E4M3 behind an
    # fp32 global, which is exactly the NVFP4 tile's two-level scale.
    scale_plane: ScalePlaneKind = ScalePlaneKind.S6B
    scale_lut: "torch.Tensor | None" = None   # [<=16] uint8 E4M3FN bytes, ascending
    scale_global: float = 1.0
    # The BODY plane's *kind* (schema minor 2).  Under ``WINDOW`` the trellis
    # is the bitshift trellis: ``anchors`` holds the per-position STATE (the
    # last ``window_bits`` bits of the column's stream), ``body_bits`` the R
    # new bits per position, ``codes`` is ``window_codes[state]`` read on
    # demand (``_Codes``), and the
    # completion plane is empty.  ``window_codes`` is the table -- one grid
    # code per state -- and it travels on the ALPHABET plane.  Wire, all
    # three: bound into the encoder profile id and read off the manifest.
    body: BodyKind = BodyKind.TCQ
    window_bits: int = 0
    window_codes: "torch.Tensor | None" = None   # [2^window_bits] uint8 grid codes
    # A CHANNEL scale plane (schema minor 3): one fp16 word per output row,
    # times ``scale_global``; ``scale_base`` and ``scale_refine`` are empty.
    # Travels on the DIAG_SV plane (``scale_channel.py``).
    scale_rows: "torch.Tensor | None" = None     # [rows] fp16
    # What the window table's spread request actually bought (#84).  A grid
    # has a largest finite magnitude, so a spread that would place the
    # outermost quantile past it clamps and the table stops widening; on E4M3
    # a 4x request delivers 1.167x of the shipped reach and piles a quarter of
    # the entries onto 448.  Diagnostic, never wire -- like ``sse``, no plane
    # holds it and ``unit_artifact`` parses a unit back with it unset -- but
    # the encoder is where the clamp happens, so the encoder is where it is
    # recorded rather than left for a caller to re-derive.
    table_reach: "WindowTableReach | None" = None
    # The reach spellings the encoder was told (schema minor 5): the window
    # table's seed and spread, and the CHANNEL plane's modelled row spread.
    # Recorded so the artifact states what cut it -- ``unit_artifact``
    # binds them into the encoder profile id and onto the manifest, which is
    # what makes equal ids mean equal reach terms.  The spellings, not the
    # resolved values: ``None`` is the grid-derived default (the amax-bounded
    # source under a block plane, ``scale_channel.default_channel_sigma``
    # under a CHANNEL plane), the same convention the checkpoint config's
    # ``wire.recipes`` already uses.
    window_seed: int = 0
    window_sigma: "float | None" = None
    channel_sigma: "float | None" = None
    # The concrete source the window table was modelled on (schema minor 11):
    # under an auto policy, the source that won.  A non-Gaussian one is bound
    # into the profile id and the reach record.
    window_source: str = WINDOW_SOURCE_GAUSSIAN
    scale_grid: str | None = None
    body_recipe: str | None = None

    @property
    def released_positions(self) -> int:
        return int(self.release_index.numel())


def _canonical_release_order(
    decoded: torch.Tensor, cols: int, superblock: int, total: int
) -> torch.Tensor:
    """S9's release placement: which positions get a 4-bit override.

    S9 fixes the order *within* a superblock -- "descending decoded |value|
    within the superblock, positional tie-break" -- and puts the **count** for
    each superblock in the manifest ("each plane's per-superblock count
    vector").  So placement is free but the counts are charged, and this
    returns the flat indices in the order the decoder will reconstruct them.

    Counts come from ``grammar.release_quota``: the total at a *uniform
    release density*, so every superblock is within one release of its own
    exact width-proportional share.  A quality-driven allocation is S9's
    lambda-greedy pass; this is the uniform baseline it has to beat.

    The partition is ``grammar.superblock_count`` blocks of
    ``grammar.superblock_widths`` columns -- a **ceiling**, the same one the
    layout gives a granule to.  The count used to be a floor here and in
    ``decode.release_order``, which meant the quota ran over one block fewer
    than ``block_of`` produces and **no release could ever land in a trailing
    partial superblock**: on a 640-column unit positions 512..639 were
    unreachable, while the layout allocated the granule for them anyway.  The
    round trip did not notice, because encoder and decoder floored alike.
    Ceiling the count then made the *spread* wrong in the other direction --
    an equal count over unequal blocks -- which is what the quota fixes; see
    its docstring for why the density, not the count, is the thing to hold
    equal.
    """
    device = decoded.device
    counts = release_quota(total, cols, superblock)
    require_release_counts(counts, decoded.numel() // cols, cols, superblock)

    flat = decoded.abs().reshape(-1)
    position = torch.arange(flat.numel(), device=device)
    block_of = (position % cols) // superblock

    chosen = []
    for index, count in enumerate(counts):
        if not count:
            continue
        members = position[block_of == index]
        magnitude = flat[members]
        # Stable descending sort: ties fall back to ascending position, which
        # makes the order total and so reproducible by the decoder.
        order = torch.argsort(magnitude, descending=True, stable=True)
        chosen.append(members[order[:count]])
    if not chosen:
        return torch.zeros(0, dtype=torch.long, device=device)
    return torch.cat(chosen)


def _last_pow2(v: int) -> int:
    return 1 << (v.bit_length() - 1)


def _div_up(a: int, b: int) -> int:
    return -(-a // b)


@dataclass(frozen=True)
class SumPlan:
    """The vector loads and block layout for one LUT cost."""

    n: int
    lanes: int      # block width: the threads of one block, a power of two
    blocks: int     # ctas_per_output: the blocks the input is split across (1: none)
    step: int       # the vectors between one thread's successive loads
    vectors: int    # the most loads any thread makes

    @property
    def tail(self) -> int:
        """Elements past the last whole four-element load."""
        return self.n % 4

    @property
    def rows(self) -> int:
        """The most staged block values one lane sums when ``blocks > 1``."""
        return _div_up(self.blocks, self.lanes)


_MIN_VECTORISED = 128


@functools.lru_cache(maxsize=512)
def sum_plan(n: int) -> SumPlan:
    """Fix the CUDA Reduce.cuh layout to GB10 for all devices.

    One output needs one row of threads. A block splits only at 256
    values per thread, where its width is already 512. GB10 has 48 SMs
    with 1536 threads each. These constants define the arithmetic order.
    """
    if n < _MIN_VECTORISED:
        raise ValueError(f"vector loads need at least {_MIN_VECTORISED} targets, got {n}")
    lanes = min(512, _last_pow2(n // 4))
    values = _div_up(n, lanes)
    blocks = 1
    if values >= 256:
        grid = 48 * (1536 // lanes)
        blocks = max(min(grid, _div_up(values, 16)), _div_up(values, 256))
    step = lanes * blocks
    return SumPlan(n, lanes, blocks, step, _div_up(n // 4, step))


def _sum_rows(values: torch.Tensor, width: int) -> torch.Tensor:
    """Add successive rows to the same lanes. The last row can be short."""
    acc = values.new_zeros((width, *values.shape[1:]))
    for row in values.split(width):
        acc[:len(row)].add_(row)
    return acc


def _lane_tree(lanes: torch.Tensor) -> torch.Tensor:
    """Combine the two halves of each row until only lane zero remains."""
    while lanes.shape[-1] > 1:
        low, high = lanes.chunk(2, dim=-1)
        lanes = low + high
    return lanes.squeeze(-1)


def _fixed_sum(values: torch.Tensor) -> torch.Tensor:
    """Sum in one order on every device: add the tail onto the first lanes, then halve.

    Every step is an elementwise add.  torch's reductions split a long sum by
    the device's SM or CU count (tessera#3149).
    """
    flat = values.reshape(-1)
    return _lane_tree(_sum_rows(flat, _last_pow2(max(flat.numel(), 1))))


def _lut_cost(targets: torch.Tensor, weights: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Weighted error in the same order as the native and Triton swap kernels."""
    gap = (targets[:, None] - table[None, :]).abs().amin(dim=1)
    terms = (weights * gap) * gap
    n = terms.numel()
    if n < _MIN_VECTORISED:
        return _fixed_sum(terms)

    plan = sum_plan(n)
    end = n - plan.tail
    acc = _sum_rows(terms[:end].reshape(-1, 4), plan.step)
    if plan.tail:
        acc[:plan.tail, 0].add_(terms[end:])
    a, b, c, d = acc.unbind(1)
    lanes = a + b + c + d
    blocks = _lane_tree(lanes.view(plan.blocks, plan.lanes))
    if plan.blocks == 1:
        return blocks[0]
    return _lane_tree(_sum_rows(blocks, plan.lanes))


@functools.lru_cache(maxsize=32)
def _transition_tables(code: ConvCode, device):
    """Return the two predecessor states and their output subsets for each next state.

    Cache device tensors so each column reuses the same storage during CUDA graph capture.
    """
    with torch.inference_mode(False), torch.no_grad():
        states = code.states
        prev = torch.zeros(2, states, dtype=torch.long, device=device)
        subset = torch.zeros(2, states, dtype=torch.long, device=device)
        filled = [0] * states
        for state in range(states):
            for bit in (0, 1):
                nxt, sub = code.step(state, bit)
                slot = filled[nxt]
                if slot > 1:
                    raise GrammarError(
                        f"state {nxt} has more than two predecessors; the code is "
                        "not rate-1/2"
                    )
                prev[slot, nxt] = state
                subset[slot, nxt] = sub
                filled[nxt] = slot + 1
        if any(count != 2 for count in filled):
            raise GrammarError("the trellis is not regular: some state has != 2 branches")
        return prev, subset


@functools.lru_cache(maxsize=32)
def _descendant_values(forest: AnchorForest, completion: int, device):
    """Return the [anchor, descendant, coordinate] reconstruction values at this completion level."""
    grid = forest.grid
    table = [
        [grid.vector(code) for code in forest.reachable(anchor, completion)]
        for anchor in range(len(forest.blocks))
    ]
    with torch.inference_mode(False), torch.no_grad():
        return torch.tensor(table, device=device, dtype=torch.float32)


@functools.lru_cache(maxsize=32)
def _subset_table(tcq: TCQ, device):
    """Return the [4, 2^(R-1)] anchor indices grouped by subset."""
    with torch.inference_mode(False), torch.no_grad():
        return torch.tensor(tcq.subsets, device=device, dtype=torch.long)
