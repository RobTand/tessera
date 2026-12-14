"""Wire recipes and rate limits shared by the encoder and control pricing."""
from __future__ import annotations

from dataclasses import dataclass

from .alphabet import PayloadGrid
from .errors import GrammarError
from .manifest import (
    BodyKind, E2M1X2_SERVED_WINDOW_BITS, E2M1X2_SUBCAP_WINDOW_BITS, IDENTITY_V1_SHA256, ScalePlaneKind,
)
from .structure import STRUCTURE_DENSE, STRUCTURES


#: The shipping wire since 2026-09-01 (schema minor 1): a span-2 trellis --
#: one select bit per two positions, 3.75 b/wt at the E2M1x2 cap -- over a
#: LUT scale plane, a 4-bit index per 16 weights into a per-unit table of
#: sixteen E4M3 scales at 0.25 bpp.  Together 4.0 bpp, the same size as the
#: span-1 trellis over the S6b plane it replaces, measured 1.111x better on
#: the output-space weight leg over six GLM experts
#: (``docs/measurements/tessera-index-plane-2026-09-01.md``).  Both are wire:
#: they travel in the manifest and are bound into the encoder profile id, and
#: ``span=1, scale_plane=S6B`` reproduces every earlier artifact byte for byte.
DEFAULT_SPAN = 2
DEFAULT_SCALE_PLANE = ScalePlaneKind.LUT
#: The BODY kind (schema minor 2).  ``WINDOW`` is the bitshift trellis over a
#: ``2^window_bits`` table on the ALPHABET plane (``encode.window_table``,
#: ``encode.viterbi_window``): measured on six GLM experts at 4.0 bpp over a
#: per-channel E4M3 plane, L=14 is 1.235x better than the TCQ body in output
#: space and 1.074x better than EXL3 K4, and on E2M1x2 below the cap (3.5
#: bpp) 1.34x better than the coset trellis
#: (``experiments/results/tessera_bitshift_tile.json``,
#: ``tessera_bitshift_tuple.json``).  **Not yet the default**, for two
#: reasons that are gates rather than doubts: the kernel lane has no window
#: GEMV (``pack_unit_for_kernel`` refuses the body), and the exact encoder is
#: O(2^window_bits) per position -- ~150 s per 2048x4096 tensor at L=14 in
#: the reference implementation, which is days per MoE model.  Both are on
#: the path; the default flips when a full expert layer has been timed on
#: a survivor-limited or Triton encoder and the kernel decodes the wire.
DEFAULT_BODY = BodyKind.TCQ
DEFAULT_WINDOW_BITS = 0
DEFAULT_WINDOW_SEED = 0
DEFAULT_WINDOW_SIGMA: "float | None" = None
DEFAULT_CHANNEL_SIGMA: "float | None" = None
#: The config's spelling of each scale plane.  Defined here rather than beside
#: the other config helpers because the refit objective is keyed by it.
_PLANE_NAMES = {ScalePlaneKind.S6B: "s6b", ScalePlaneKind.LUT: "lut16",
                ScalePlaneKind.CHANNEL: "channel"}


def _plane_name(scale_plane: "ScalePlaneKind | int") -> str:
    """The config's spelling of a plane, refusing one the config cannot spell.

    ``ScalePlaneKind.MX`` (tessera#443) is a wire the unit artifact carries
    and the reader decodes, and it is deliberately NOT in ``_PLANE_NAMES``: a
    checkpoint config that named it would describe an artifact no route in
    ``serving.scheme.ROUTES`` serves, and the config spelling, the refit
    objective row and the served route are #443 bullet 6.  So the plane is
    encodable through ``encode_linear`` -- the unit blob is self-describing
    and byte-proved -- and refused here, by name, wherever a config would be
    written or read.
    """
    kind = ScalePlaneKind(scale_plane)
    name = _PLANE_NAMES.get(kind)
    if name is None:
        raise GrammarError(
            f"the checkpoint config has no spelling for the {kind.name} scale "
            "plane: no serving route decodes it and no refit objective is "
            "measured for it (tessera#443 bullet 6). encode_linear writes the "
            "unit; export_checkpoint does not"
        )
    return name

_BODY_NAMES = {BodyKind.TCQ: "tcq", BodyKind.WINDOW: "window"}
#: The config's spelling of a projected field whose value varies with the
#: rung: the truth is then in ``wire.recipes``, and a reader that does not
#: know the table must not guess.
PER_RUNG = "per-rung"


@dataclass(frozen=True)
class WireRecipe:
    """The wire-level choices the exporter makes for a unit: body and plane.

    Tessera's grammar has five axes -- grid (tile x tuple), body (the
    shaping machine), rate, scale plane, and the route the decoded tile
    executes on -- and the first three and the plane are one grammar for
    the 4-bit and 8-bit tiles alike.  What differs per grid is which point of
    it the exporter writes, and that is a *recipe*: a function of the grid
    and the rung, spelled once here, read by the exporter, by PrismaQuant's
    render leg and accountant, and by the calculator, so that no consumer
    carries its own copy of a default that can drift.

    ``window_sigma`` / ``channel_sigma`` are the modelled source spreads in
    grid units (``None``: the amax-bounded source for a block plane, and
    ``scale_channel.default_channel_sigma`` for a CHANNEL plane).
    """

    body: BodyKind
    span: int
    scale_plane: ScalePlaneKind
    window_bits: int = 0
    window_seed: int = 0
    window_sigma: "float | None" = None
    channel_sigma: "float | None" = None

    def __post_init__(self) -> None:
        body = BodyKind(self.body)
        if body is BodyKind.WINDOW and self.window_bits < 1:
            raise GrammarError("a window recipe names its window_bits")
        if body is BodyKind.WINDOW and self.span != 1:
            raise GrammarError("a window recipe is span 1")
        if body is BodyKind.TCQ and self.window_bits:
            raise GrammarError("a TCQ recipe has no window_bits")

    def to_config(self) -> dict:
        """The recipe as the config spells it (one entry of ``wire.recipes``)."""
        return {
            "body": _BODY_NAMES[BodyKind(self.body)],
            "span": int(self.span),
            "plane": _plane_name(self.scale_plane),
            "window_bits": int(self.window_bits),
            "seed": int(self.window_seed),
            "sigma": None if self.window_sigma is None else float(self.window_sigma),
            "channel_sigma": (None if self.channel_sigma is None
                              else float(self.channel_sigma)),
        }

    @classmethod
    def from_config(cls, spec: dict) -> "WireRecipe":
        bodies = {name: kind for kind, name in _BODY_NAMES.items()}
        planes = {name: kind for kind, name in _PLANE_NAMES.items()}
        if spec.get("body") not in bodies:
            raise GrammarError(f"unknown body kind {spec.get('body')!r} in the recipe table")
        if spec.get("plane") not in planes:
            raise GrammarError(f"unknown scale plane {spec.get('plane')!r} in the recipe table")
        sigma, channel_sigma = spec.get("sigma"), spec.get("channel_sigma")
        return cls(
            body=bodies[spec["body"]], span=int(spec["span"]),
            scale_plane=planes[spec["plane"]],
            window_bits=int(spec.get("window_bits", 0)),
            window_seed=int(spec.get("seed", 0)),
            window_sigma=None if sigma is None else float(sigma),
            channel_sigma=None if channel_sigma is None else float(channel_sigma),
        )


#: The coset-trellis recipe (schema minor 1): the span-2 trellis over the
#: LUT scale plane.  The wire for E2M1 and for E2M1x2 at its cap.
TCQ_RECIPE = WireRecipe(
    body=DEFAULT_BODY, span=DEFAULT_SPAN, scale_plane=DEFAULT_SCALE_PLANE,
    window_bits=DEFAULT_WINDOW_BITS, window_seed=DEFAULT_WINDOW_SEED,
    window_sigma=DEFAULT_WINDOW_SIGMA, channel_sigma=DEFAULT_CHANNEL_SIGMA,
)

#: The window body's table width per grid.  L=14 on E4M3: the kernel lane
#: decodes the per-unit 2^L table at the span-2 kernel's cost through L=14
#: and 1.85x at L=16; the fused Viterbi encodes it at 1.1 s per 2048x4096
#: pass; on the wire it is 0.93x EXL3 K4 at 4.0 bpp against 0.985x at L=12.
#: L=12 below the E2M1x2 cap: the width the sub-cap wire arms were measured
#: at (1.06-1.10x EXL3 at 2.5-3.5 bpp); L=14 there is a measurement to run,
#: not a default to assume.
E4M3_WINDOW_BITS = 14

#: E4M3 (schema minor 3 plane, minor 2 body): the bitshift-window trellis
#: over the CHANNEL plane -- one fp16 per output row on DIAG_SV times a
#: global, decoded to a stock per-channel FP8 tensor.
E4M3_RECIPE = WireRecipe(
    body=BodyKind.WINDOW, span=1, scale_plane=ScalePlaneKind.CHANNEL,
    window_bits=E4M3_WINDOW_BITS, window_seed=DEFAULT_WINDOW_SEED,
    window_sigma=DEFAULT_WINDOW_SIGMA, channel_sigma=DEFAULT_CHANNEL_SIGMA,
)

#: BF16 (the 16-bit route): the same window body over the same CHANNEL
#: plane the E4M3 route ships, at the same L.  Only the alphabet the table
#: snaps to changes, which is the whole point -- the E4M3 *alphabet* floors
#: the body at ~0.022 out-space from R=6 upward on a GLM expert while the
#: identical trellis over bf16 keeps halving (~1.93x per bit through R=7),
#: so the ceiling above ~6 bpp was the grid's and not the trellis's
#: (``docs/measurements/tessera16-alphabet-floor-2026-09-02.md``).  Its
#: decoded tile is a plain BF16 tensor, so the route is the BF16 GEMM
#: (W16A16) and there is no weight-side hardware format to satisfy.
BF16_WINDOW_BITS = E4M3_WINDOW_BITS
#: The modelled source spread in grid units.  It was **stated rather than
#: searched** -- ``scale_channel.default_channel_sigma`` walks a quarter-binade
#: ladder for the spread with the smallest nearest-value error, and on a grid with
#: eight exponent bits that error is scale-free over ~30 binades, so the
#: ladder is choosing between equals and would build a 4096 x 65536 float64
#: distance matrix to do it.  1.0 puts the L=14 table's quantiles
#: [7.6e-5, 4.05] deep inside the format with ~120 binades of margin at each
#: end and gives the body reach 4.00 sigma, next to E4M3's 4.08.
#:
#: **Searched since, and it is a gauge, not a knob** (issue #18,
#: ``experiments/bf16_l_sigma_sweep.py``).  With ``window_sigma`` left at
#: ``None`` the table is built at ``sigma = channel_sigma``, so both ends of
#: the scale move together; bf16 is closed under x2 and nearest-value snapping
#: commutes with x2.  So a **dyadic** shift is written down rather than felt:
#: the ALPHABET plane holds the doubled table and the fp32 global halves, the
#: file hash moves and *the decoded tensor does not*.  Measured on four dense
#: Qwen Linears, x0.25 / x0.5 / x1 / x2 / x4 decode **bit-identically** and
#: x0.75 / x1.5 / x3 decode bit-identically to each *other* -- two orbits, one
#: per odd part of the multiplier -- differing in ``wt`` by 0.007-0.02%.  The
#: invariant is the tensor, not the file, and there is no dyadic value of this
#: constant left to find.  The contrast is the proof that this is the grid's
#: property and not the mechanism's: over those same four units the identical
#: shift on E4M3 costs +5 to +19% ``wt`` at x2 and +70 to +98% at x4, because
#: that table runs past 448.
#:
#: What remains searchable is ``L`` and the ``window_sigma``/``channel_sigma``
#: *ratio* -- the table's spread against the row's, which is what sets reach.
#: Searched (same issue, ``--stage reach``, which pins ``window_sigma = 1.0``
#: so that ``channel_sigma`` *is* the ratio) and **the right ratio is
#: rung-dependent**: over four dense Qwen Linears at identical bytes, the
#: default ratio 1.0 minimises ``wt`` on 4 of 4 at R=4, and at R=8 a ratio of
#: 0.707 -- reach 5.66 row-RMS instead of 4.00 -- wins on ``wt`` on 4 of 4
#: (geomean 0.813x) and on ``h`` on 3 of 4 (geomean 0.742x).  Spending that
#: needs a **wire change**, not a new value for this constant: ``BF16_RECIPE``
#: leaves ``window_sigma`` at ``DEFAULT_WINDOW_SIGMA`` (``None``), which pins
#: the ratio to 1 by construction and is what makes this constant a gauge in
#: the first place.  Filed as issue #48.  Weight space, four units, measured
#: before the 16-bit route had a receipt -- it has one now (contract v5,
#: ``q256 1792``, dense sm_121) but not at these units or this gauge, so
#: nothing here is promoted; see
#: ``docs/measurements/tessera-bf16-gauge-and-dense4-residual-2026-09-02.md``.
BF16_CHANNEL_SIGMA = 1.0
BF16_RECIPE = WireRecipe(
    body=BodyKind.WINDOW, span=1, scale_plane=ScalePlaneKind.CHANNEL,
    window_bits=BF16_WINDOW_BITS, window_seed=DEFAULT_WINDOW_SEED,
    window_sigma=DEFAULT_WINDOW_SIGMA, channel_sigma=BF16_CHANNEL_SIGMA,
)

#: E2M1x2 below the coset trellis's cap: the window body over the same LUT
#: plane the cap recipe uses.
E2M1X2_SUBCAP_RECIPE = WireRecipe(
    body=BodyKind.WINDOW, span=1, scale_plane=ScalePlaneKind.LUT,
    window_bits=E2M1X2_SUBCAP_WINDOW_BITS, window_seed=DEFAULT_WINDOW_SEED,
    window_sigma=DEFAULT_WINDOW_SIGMA, channel_sigma=DEFAULT_CHANNEL_SIGMA,
)

#: Native fused T-4 uses this wire for dense and routed serving.
#: The research recipe stays unchanged. Each tuple-code table uses 16,384 bytes.
E2M1X2_SERVED_RECIPE = WireRecipe(
    body=BodyKind.WINDOW, span=1, scale_plane=ScalePlaneKind.LUT,
    window_bits=E2M1X2_SERVED_WINDOW_BITS, window_seed=DEFAULT_WINDOW_SEED,
    window_sigma=DEFAULT_WINDOW_SIGMA, channel_sigma=DEFAULT_CHANNEL_SIGMA,
)


def identity_v1_recipe() -> dict:
    """The attested_wire entry for lossless E2M1 pairs. It makes no operator claim."""
    return dict(E2M1X2_SERVED_RECIPE.to_config(), q256=1024, body_recipe="identity-v1",
                scale_grid="po2", scale_group_k=32, table_sha256=IDENTITY_V1_SHA256.hex())


def tcq_cap_q256(grid: PayloadGrid) -> int:
    """The coset trellis's highest rung on ``grid`` in q256 per position:
    ``payload_bits - 1`` per tuple, the bit the trellis spends on its code."""
    return grid.rate_cap * 256 // grid.arity


def _window_bits_for(default: int, grid: PayloadGrid, q256: "int | None") -> int:
    """The table width a window recipe needs at rung ``q256``: ``L >= R``.

    A window position's ``R`` new bits are the low ``R`` bits of the state,
    so a table narrower than the rate cannot hold them and ``encode_unit``
    refuses -- correctly, and after the recipe has already claimed a width it
    cannot honour.  Deciding it here instead means the recipe table states a
    width that works at every rung it covers, which is what a checkpoint's
    own ``wire.recipes`` is for.

    A no-op on every grid that ships today: E4M3 and E2M1x2 cap at 8 bits per
    code against tables of 14 and 12.  It bites only on BF16, whose 16
    payload bits run past the 14-bit table the route is measured at, and
    there it widens the table rather than refusing the rung.
    """
    if q256 is None:
        return default
    rate = min(grid.payload_bits, -(-int(q256) * grid.arity // 256))
    return max(default, rate)


def _recipe_kwargs(recipe: WireRecipe) -> dict:
    """``encode_linear``'s wire keywords for one resolved recipe."""
    return dict(
        span=recipe.span, scale_plane=recipe.scale_plane, body=recipe.body,
        window_bits=recipe.window_bits, window_seed=recipe.window_seed,
        window_sigma=recipe.window_sigma, channel_sigma=recipe.channel_sigma,
    )


def wire_recipe(grid: PayloadGrid, q256: "int | None" = None) -> WireRecipe:
    """The wire the exporter writes for a unit on ``grid`` at rung ``q256``.

    Measured on the six GLM-5.3-Flash routed experts against EXL3 on the
    same held-out rows (``docs/tessera-one-format.md`` §4,
    ``docs/measurements/tessera-window-body-2026-09-02.md``), and flipped
    2026-09-02 once its two mechanical gates closed -- the kernel lane
    decodes the window body bit-exactly over every plane, and the fused
    Viterbi encodes it 15-26x faster than the reference, bit-exact:

    * **BF16**, every rung: ``BF16_RECIPE`` -- the identical window body
      over the identical CHANNEL plane at the identical L, with the table
      snapped to bf16 instead of E4M3 and the source spread stated at 1.0.
      Its decoded tile is a plain BF16 tensor (W16A16).  The TCQ body is
      not reachable on this grid at all, and is refused by name rather than
      built: ``alphabet.require_forest_grid`` declines a registered grid
      whose forest planes cannot carry its codes.  The window body never
      scores the grid, which is the whole reason a 65536-code alphabet is
      admitted.
    * **E4M3**, every rung: ``E4M3_RECIPE`` -- the window body over the
      CHANNEL plane, L=14.  0.93x EXL3 K4 at 4.0 bpp and 0.92-0.95x at 5.0
      on the wire (0.985x / 1.016x at L=12), before LDLQ; the coset trellis
      over LUT16 it replaces was 1.20x / 1.23x.  Its decoded tile is a stock
      per-channel FP8 tensor, so the route is the FP8 MMA (W8A8).
    * **E2M1x2 below the cap** (``q256 < tcq_cap_q256(grid)``, 3.5 body bits
      per weight): ``E2M1X2_SUBCAP_RECIPE`` -- the window body over LUT16,
      L=12. This research recipe stays unchanged for current measurements.
      ``served_recipe`` selects the native WINDOW L14 wire for both dense
      and routed serving. Explicit TCQ remains available for research.
    * **E2M1x2 at the cap** and **E2M1**: ``TCQ_RECIPE``.  At the cap the
      structured coset table beats the window on the wire at L=12 (1.170x
      against 1.244x) and at L=14 (1.21x): the window pays the table's
      entropy and the code bit is cheaper.  E2M1 (arity 1) is unmeasured
      under the window body and keeps the recipe it was measured with.

    The table this defines is what the config records per rung
    (``recipe_table``), so a checkpoint carries its own meaning even if
    these lines move again.
    """
    if grid.arity == 1 and grid.name == "E4M3":
        return E4M3_RECIPE
    if grid.arity == 1 and grid.name == "BF16":
        bits = _window_bits_for(BF16_WINDOW_BITS, grid, q256)
        if bits == BF16_RECIPE.window_bits:
            return BF16_RECIPE
        return WireRecipe(
            body=BF16_RECIPE.body, span=1, scale_plane=BF16_RECIPE.scale_plane,
            window_bits=bits, window_seed=BF16_RECIPE.window_seed,
            window_sigma=BF16_RECIPE.window_sigma,
            channel_sigma=BF16_RECIPE.channel_sigma,
        )
    if grid.arity == 2 and grid.name.startswith("E2M1") and q256 is not None \
            and q256 < tcq_cap_q256(grid):
        return E2M1X2_SUBCAP_RECIPE
    return TCQ_RECIPE



def served_recipe(grid: PayloadGrid, q256: int,
                  structure: str = STRUCTURE_DENSE) -> WireRecipe:
    """Return the wire for a served unit at this grid, rung and structure.

    The exporter, cached-unit records and accountant use this function.
    Dense and routed E2M1x2 units use WINDOW L14 over the LUT16 scale plane.
    The pure column widths 1..8 correspond to q256 values 128..1024.
    Fractional schedules keep the same wire; this recipe does not assert
    measured route eligibility or quality.

    ``wire_recipe`` keeps its research defaults. Callers can select TCQ
    explicitly for research and byte-matched quality screens. E4M3, BF16
    and scalar E2M1 keep their existing recipes.
    """
    if structure not in STRUCTURES:
        raise GrammarError(
            f"structure {structure!r} is not one of {STRUCTURES}; there is no served "
            "wire for a unit served as it")
    if grid.arity == 2 and grid.name.startswith("E2M1"):
        return E2M1X2_SERVED_RECIPE
    return wire_recipe(grid, q256)


@dataclass(frozen=True)
class RecipeRange:
    """One row of the recipe table: the recipe every rung in [lo, hi] gets."""

    q256_lo: int
    q256_hi: int
    recipe: WireRecipe

    def to_config(self) -> dict:
        return {"q256_lo": int(self.q256_lo), "q256_hi": int(self.q256_hi),
                **self.recipe.to_config()}

    @classmethod
    def from_config(cls, spec: dict) -> "RecipeRange":
        return cls(int(spec["q256_lo"]), int(spec["q256_hi"]), WireRecipe.from_config(spec))


def rung_ceiling(grid: PayloadGrid) -> int:
    """The highest rung any body admits on ``grid``, in q256 per position.

    The window body may spend the grid's whole payload width at a position
    (``_plan_for``), so the ceiling is ``payload_bits`` per tuple; the TCQ
    body's cap is one bit lower and is refused by the schedule, not here.
    """
    return grid.payload_bits * 256 // grid.arity


def recipe_table(grid: PayloadGrid, resolve=None) -> "tuple[RecipeRange, ...]":
    """The recipe at every rung of ``grid``, as contiguous ranges.

    ``resolve(grid, q256)`` defaults to ``wire_recipe``; an exporter passes
    its own resolver, which applies the caller's explicit overrides on top
    of the recipe, so the table it writes describes the checkpoint it built
    rather than the module's default.  The table is a function of the
    resolver alone, never of the plan: two parts of one checkpoint built by
    the same code carry identical tables whatever rungs each used, which is
    what lets the merge guard compare them.
    """
    resolve = wire_recipe if resolve is None else resolve
    ranges: "list[RecipeRange]" = []
    for q in range(1, rung_ceiling(grid) + 1):
        recipe = resolve(grid, q)
        if ranges and ranges[-1].recipe == recipe:
            ranges[-1] = RecipeRange(ranges[-1].q256_lo, q, recipe)
        else:
            ranges.append(RecipeRange(q, q, recipe))
    return tuple(ranges)


def recipe_at(table: "tuple[RecipeRange, ...]", q256: int) -> WireRecipe:
    """The table's recipe for rung ``q256``; a rung outside every range is refused."""
    for entry in table:
        if entry.q256_lo <= q256 <= entry.q256_hi:
            return entry.recipe
    raise GrammarError(f"rung {q256} is outside the recipe table's ranges")


def _resolve_recipe(grid, span, scale_plane, body, window_bits, window_seed,
                    window_sigma, channel_sigma):
    """The per-rung resolver an exporter and ``encode_linear`` share.

    Returns ``resolve(q256) -> WireRecipe``: the fields the caller left
    ``None`` come from ``wire_recipe(grid, q256)``, the ones it named override
    them for every rung alike.  A window body has no super-symbols, so its
    span is resolved to 1 rather than making every window caller spell
    ``span=1`` to escape a TCQ default that does not apply to it; a CHANNEL
    plane's source spread resolves to ``default_channel_sigma`` so the TCQ
    forest and the encoder's rows model the same Gaussian.  Rungs that
    resolve to different recipes are not refused: the config records the
    whole table (``recipe_table``) and replays each unit at its own meaning.
    """
    from .scale_channel import default_channel_sigma

    def resolve(q256: "int | None") -> WireRecipe:
        recipe = wire_recipe(grid, q256)
        r_body = BodyKind(recipe.body if body is None else body)
        if r_body is BodyKind.TCQ and recipe.body is not BodyKind.TCQ:
            # A caller that names the coset trellis over a window recipe
            # gets the trellis's own wire for the body's fields -- its span
            # from TCQ_RECIPE, no table -- and the grid recipe's plane.
            recipe = WireRecipe(
                body=BodyKind.TCQ, span=TCQ_RECIPE.span, scale_plane=recipe.scale_plane,
                window_sigma=recipe.window_sigma, channel_sigma=recipe.channel_sigma,
            )
        r_span = recipe.span if span is None else int(span)
        if r_body is BodyKind.WINDOW:
            r_span = 1
        r_plane = ScalePlaneKind(recipe.scale_plane if scale_plane is None else scale_plane)
        # A caller that names the TCQ body over a window recipe gets the
        # trellis, not the recipe's table width: the width belongs to the
        # body, and a TCQ recipe has none.
        r_bits = recipe.window_bits if window_bits is None else int(window_bits)
        r_seed = recipe.window_seed if window_seed is None else int(window_seed)
        r_sigma = recipe.window_sigma if window_sigma is None else float(window_sigma)
        r_csigma = recipe.channel_sigma if channel_sigma is None else float(channel_sigma)
        if r_plane is ScalePlaneKind.CHANNEL and r_csigma is None:
            r_csigma = default_channel_sigma(grid)
        return WireRecipe(
            body=r_body, span=r_span, scale_plane=r_plane, window_bits=r_bits,
            window_seed=r_seed, window_sigma=r_sigma, channel_sigma=r_csigma,
        )

    return resolve
