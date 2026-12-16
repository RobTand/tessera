"""Stage-C anchor forests: the alphabet and descendant planes (doc S6).

S6 stores both objects in the artifact -- "the alphabet blob (a charged
plane)" and "a stored descendant map per alphabet" -- so Tessera fixes no
alphabet constant anywhere.  The encoder optimizes them per artifact and
writes them to the wire.  This module builds them.

**The structure is forced, not chosen.**  S6 gives an alphabet of
``|A_R| = 2^(R+1)`` anchors, a completion level ``c <= 3 - R`` with
``|D(a)| = 2^c`` descendants per anchor, and the requirement that at
``c = 3 - R`` "the descendant sets **partition** the 16-code grid: every
code is a descendant of exactly one anchor."  Multiply the two cardinalities:

    2^(R+1) anchors  x  2^(3-R) descendants  =  2^4  =  16   for every R.

The partition is therefore exact at every rate, with no slack to distribute.
Together with build item 1's nesting obligation -- "every completion prefix is
a valid partial map" -- each anchor's descendants form a **binary tree of
depth 3-R**, and the c completion bits are the path from the root down it.
That is the whole of Stage C:

===  =======  ==========  ================================
R    anchors  tree depth  S6's own name for it
===  =======  ==========  ================================
3    16       0           "R=3, c=0: per-position 16 already"
2    8        1           "R=2, c=1: partner bijection"
1    4        2           "R=1, c=2: four-way map"
===  =======  ==========  ================================

**What is left to choose** is which codes group together and which member of
each node represents it.  Grouping: the codes are value-ordered and split
dyadically into contiguous blocks, because for a one-dimensional source the
minimum-SSE partition into contiguous-in-value cells is contiguous, and any
non-contiguous grouping is dominated.  Representatives: chosen by exhaustive
search against the source, which is cheap -- a node has at most 8 candidates.

Defining this is **build item 2**, which S6 says "gates the sub-3 ladder, the
matched-bpw fusing trade, and low-rate rotation behavior".

**Relation to the reviewed rate-2 fixture.**  S6 records ``(15, 13, 11, 9, 8,
2, 4, 7)`` sitting at value-order indices 0,2,4,6,8,10,12,15 -- "stride-2
Ungerboeck partitioning with the final slot snapped" -- and says plainly that
"one fixture is not a convention".  This construction does **not** reproduce
it, and the difference is the snap: the fixture takes the outer member of each
value-ordered pair, preserving |6.0| at c=0; SSE-optimal selection takes the
inner member, topping out at |4.0|.  Measured against a Gaussian source with
**each anchor set given its own optimal group scale** -- the only fair
comparison, since the scale is a free per-group parameter and a shorter
alphabet simply asks for a larger one -- the derived set wins by **29.2% SSE**
(RMSE 0.2097 vs 0.2492).  Preserving the extremes is a heuristic; the house
rule is to derive the decision from the objective, so the objective wins and
the fixture's snap is recorded as the ablation it is.

That number is a **synthetic screen at c=0**, not a served result: one
source distribution, one completion level, no end-to-end KL.  It justifies the
construction; it does not promote it.

**The Rust engine.**  A producer opts in with
``tessera._alphabet_rs.enable()``, which loads the pinned cdylib of
``rust/crates/tessera-alphabet-rs`` and installs it through
:func:`set_alphabet_engine`.  Then the sources, the Lloyd fit, the scalar and
k-d forest builders and the digest payload run there.  They return these
functions' bits or refuse, and on a refusal the Python below runs.  This
module never imports the loader, so nothing ``tessera.serving`` reaches can
map the library into a serving process.  This Python is the reference and the differential oracle
(``tests/test_alphabet_rs_parity.py``); keep the two in step.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from math import atan, erf, erfc, exp, fsum, inf, lgamma, log, log1p, pi, sqrt
from sys import float_info

from .e2m1_values import E2M1_VALUES
from .errors import GrammarError
from .grammar import alphabet_size, completion_capacity

#: The rate-1/2 convolutional code emits two bits, so it selects one of four
#: subsets.  Imported by ``trellis`` rather than the other way round: the grid
#: has to know the count to refuse a code space that cannot be split evenly.
#: ``PayloadGrid.partition`` for a grid whose code order is a tree traversal.
#: ``build_forest`` reads it to skip both the k-d bisection and the scalar
#: routing scan: a tree grid has already decided its blocks and their
#: representatives, at fit time, with the data in hand.
TREE_PARTITION = "tree"

SUBSET_COUNT = 4

#: The calls an engine answers.  Each returns the reference's value, or
#: ``None`` to decline, after which the Python reference runs.
ENGINE_METHODS = (
    "gaussian_source", "group_scaled_source", "lloyd_levels",
    "scalar_blocks", "kd_blocks", "grid_digest",
)

#: The process-wide engine, or ``None`` for the Python reference.  Set only by
#: :func:`set_alphabet_engine`, which ``tessera._alphabet_rs.enable`` calls.
_ENGINE = None

_UNSCOPED = object()
#: A ``with use_alphabet_engine(...)`` override, private to its thread or task.
_SCOPED: "ContextVar[object]" = ContextVar("tessera_alphabet_engine", default=_UNSCOPED)


def _checked_engine(engine):
    missing = [name for name in ENGINE_METHODS if not callable(getattr(engine, name, None))]
    if engine is not None and missing:
        raise TypeError(
            f"an alphabet engine is None or answers {', '.join(ENGINE_METHODS)}; "
            f"{type(engine).__name__} lacks {', '.join(missing)}"
        )
    return engine


def _active_engine():
    """The engine this call uses: the context's override, else the process default."""
    scoped = _SCOPED.get()
    return _ENGINE if scoped is _UNSCOPED else scoped


def set_alphabet_engine(engine):
    """Install ``engine`` process-wide (``None`` restores the reference); return the one it replaces.

    The hook is how the dependency points downward: ``tessera._alphabet_rs``
    imports this module, never the reverse, so the native library stays out of
    every import closure the serving contract scans
    (``tests/test_serving_native_extensions.py``).  An object that does not
    answer :data:`ENGINE_METHODS` is refused with ``TypeError``.
    """
    global _ENGINE
    previous, _ENGINE = _ENGINE, _checked_engine(engine)
    return previous


@contextmanager
def use_alphabet_engine(engine):
    """``engine`` for the ``with`` body, in this thread or task only.

    A ``ContextVar`` holds the override, so concurrent threads and tasks each
    see their own, and the token restores exactly the value the body replaced.
    """
    token = _SCOPED.set(_checked_engine(engine))
    try:
        yield engine
    finally:
        _SCOPED.reset(token)

__all__ = [
    "E2M1_VALUES",
    "E4M3_VALUES",
    "BF16_VALUES",
    "PayloadGrid",
    "E2M1_GRID",
    "E4M3_GRID",
    "BF16_GRID",
    "value_order",
    "AnchorForest",
    "build_forest",
    "GAUSSIAN_SOURCE",
    "STUDENT_T5_SOURCE",
    "student_t5_source",
    "student_t_source",
    "LAPLACE_SOURCE",
    "laplace_source",
    "tuple_grid",
    "GRID_NAMES",
    "grid_for_name",
    "lloyd_max_grid",
    "require_hardware_byte_grid",
    "require_mx_grid",
    "require_forest_grid",
    "grid_digest",
    "SERIALISABLE_GRIDS",
    "set_alphabet_engine",
    "use_alphabet_engine",
]

def _e4m3_value(byte: int) -> float:
    """One E4M3FN byte -> its value.  Sign 1, exponent 4, mantissa 3, bias 7."""
    sign = -1.0 if byte >> 7 else 1.0
    exponent = (byte >> 3) & 0xF
    mantissa = byte & 0x7
    if exponent == 0:                       # subnormal
        return sign * (mantissa / 8.0) * 2.0 ** -6
    return sign * (1.0 + mantissa / 8.0) * 2.0 ** (exponent - 7)


#: The 256 E4M3FN byte patterns by value.  ``0x7F``/``0xFF`` are NaN in FN and
#: are given the value of their neighbour instead -- see ``E4M3_GRID``.
E4M3_VALUES: tuple[float, ...] = tuple(
    _e4m3_value(0x7E if byte == 0x7F else 0xFE if byte == 0xFF else byte)
    for byte in range(256)
)


@dataclass(frozen=True)
class PayloadGrid:
    """The reconstruction grid a trellis quantises onto.

    Tessera's grammar is stated over a code *space* of ``2^payload_bits`` slots
    -- ``|A_R| * |D(a)| = 2^(R+1) * 2^(cap-R)`` has to close exactly at every
    rate -- so what varies between families is the width of that space and what
    each slot decodes to.  TESSERA-4 is this construction over E2M1's 16
    nibbles; TESSERA-8 is the identical construction over E4M3's 256 bytes.

    ``native`` exists because E4M3FN is **not** a clean power of two: two of its
    256 patterns are NaN.  Dropping them would leave 254 slots and no exact
    dyadic partition, so instead those slots carry a neighbour's value and
    ``native`` maps them back to the legal byte at materialisation.  Four slots
    of 256 are then duplicates -- the two signed zeros, which E2M1 also has, and
    the two former NaNs.  A duplicate is never *preferred*: ties break to the
    lower code, and the lower code is always the legal one.
    """

    name: str
    values: tuple[float, ...]
    native: "tuple[int, ...] | None" = None
    arity: int = 1
    keys: "tuple[tuple[int, ...], ...] | None" = None
    partition: str = "stride"

    @property
    def size(self) -> int:
        """Number of codes.  ``values`` is flat, ``arity`` floats per code."""
        return len(self.values) // self.arity

    @property
    def payload_bits(self) -> int:
        """``log2(size)`` -- the width of one code, whatever it reconstructs."""
        return self.size.bit_length() - 1

    @property
    def rate_cap(self) -> int:
        """Highest trellis rate: one bit of the payload is the code's redundancy."""
        return self.payload_bits - 1

    @property
    def code_bytes(self) -> int:
        """Bytes one stored code occupies on a code-carrying plane.

        The ALPHABET and DESCENDANT planes store codes, and a code is as wide
        as the grid.  Three grids fit in a byte and one does not: BF16's code
        *is* a bf16 bit pattern, sixteen bits of it, so its window table is
        two bytes an entry.  Derived from the grid rather than declared, so
        the writer, the reader and the accountant cannot disagree about it --
        and little-endian on the wire, which makes the ALPHABET plane of a
        BF16 window body literally a ``torch.bfloat16`` buffer.
        """
        if self.size <= 1 << 8:
            return 1
        if self.size <= 1 << 16:
            return 2
        raise GrammarError(
            f"grid {self.name} has {self.size} codes: a code plane element is "
            "one or two bytes, and a wider code space is a schema change "
            "(a third element width), not a cast."
        )

    @property
    def bits_per_position(self) -> float:
        """What a full-payload code costs per reconstructed weight.

        This is the whole point of ``arity``.  A code is charged once and pays
        for ``arity`` positions, so a k-tuple grid over a G-code base spends
        ``(k*log2(G) - 1)/k`` payload bits per weight at ``R = cap``.  At k=1
        over E2M1 that is the familiar 3.0; at k=2 it is 3.5; the rate quantum
        halves with every doubling of k, which is the ladder the scalar
        grammar cannot express at all.
        """
        return self.payload_bits / self.arity

    @property
    def hardware_byte(self) -> bool:
        """Whether this grid's codes ARE hardware bytes.

        Three legs, and every entry point that materialises E4M3 needs all
        three: a ``native`` byte map (a tuple code is not a hardware byte --
        see :func:`tuple_grid`; nor is a Lloyd-Max level -- see
        :func:`lloyd_max_grid`), 256 codes, and arity 1.  The clause lives
        here because it is a fact *about a grid*, not about any one caller:
        it was spelled out by hand at four call sites and one of them had
        already dropped the arity leg (tessera#277).
        :func:`require_hardware_byte_grid` is the refusal those callers make.

        It is deliberately **not** part of the published ``lane.requires``
        predicate (#264, contract v20): the same extension reads BF16 window
        wire through a scalar grid of 65536 codes, so publishing it would
        call wire unreadable that the lane serves.  Excluded from the
        contract is not the same as homeless.
        """
        return not _hardware_byte_failures(self)

    def vector(self, code: int) -> "tuple[float, ...]":
        """The ``arity`` values this code reconstructs, in row order."""
        return self.values[code * self.arity : (code + 1) * self.arity]

    def __post_init__(self) -> None:
        if self.arity < 1:
            raise GrammarError(f"grid {self.name}: arity must be >= 1")
        if len(self.values) % self.arity:
            raise GrammarError(
                f"grid {self.name}: {len(self.values)} values is not a whole "
                f"number of arity-{self.arity} codes"
            )
        if self.size & (self.size - 1):
            raise GrammarError(
                f"grid {self.name} has {self.size} slots, which is not a power of "
                "two; the anchor/descendant partition cannot close"
            )
        if self.size % SUBSET_COUNT:
            raise GrammarError(
                f"grid {self.name} has {self.size} codes, which is not divisible "
                f"by the {SUBSET_COUNT} trellis subsets"
            )
        if self.native is not None and len(self.native) != self.size:
            raise GrammarError(f"grid {self.name}: native map is not {self.size} long")
        if self.partition not in ("stride", "coset", TREE_PARTITION):
            raise GrammarError(
                f"grid {self.name}: partition must be 'stride', 'coset' or "
                f"{TREE_PARTITION!r}, got {self.partition!r}"
            )
        if self.keys is None:
            # A scalar grid's key is its rank in value order, which is what the
            # stride rule has always used.  Deriving it here rather than at each
            # call site is what lets one formula cover both arities.
            rank = {
                code: position
                for position, code in enumerate(
                    sorted(range(self.size), key=lambda c: (self.values[c], c))
                )
            }
            object.__setattr__(
                self, "keys", tuple((rank[c],) for c in range(self.size))
            )
        elif len(self.keys) != self.size:
            raise GrammarError(f"grid {self.name}: keys map is not {self.size} long")
        else:
            # A key is a rank vector of fixed dimension: one rank per tuple
            # lane, except under the tree partition, whose single rank IS the
            # tree order (``learn_tree_codebook``).  Fixed by grammar, not by
            # convention, because ``grid_digest`` hashes the keys map *flat*
            # and recovers the per-key boundaries from ``arity`` and
            # ``partition``, which it also hashes.  A ragged keys map breaks
            # that recovery: redistributing entries across key boundaries
            # preserves the flattened sequence and therefore the digest, so a
            # malformed grid could share a *registered* digest, pass the
            # serialisation gate, and have its artifact resolved back to the
            # registered grid -- decoding different weights, silently
            # (tessera#221).
            expected = 1 if self.partition == TREE_PARTITION else self.arity
            for code, key in enumerate(self.keys):
                if len(key) != expected:
                    raise GrammarError(
                        f"grid {self.name}: keys[{code}] holds {len(key)} "
                        f"rank(s); a {self.partition!r}-partition grid of "
                        f"arity {self.arity} keys every code with exactly "
                        f"{expected}. Key boundaries are not on the wire: "
                        "grid_digest recovers them from arity and partition, "
                        "so a ragged keys map has no digest a reader could "
                        "resolve unambiguously"
                    )


_E2M1_PAIR_GRID: "PayloadGrid | None" = None


def tuple_grid(base: PayloadGrid, k: int, partition: str = "coset") -> PayloadGrid:
    """``k`` consecutive positions quantised as one code over ``base**k``.

    **This is the k-tuple trellis, and it needs no new trellis.**  ``|A_R| =
    2^(R+1)`` caps a *scalar* trellis at R = log2(G) - 1 over a G-code grid --
    R=3 on E2M1, because R=4 would need 32 reconstruction levels and E2M1 has
    16.  A pair of positions has G^2 joint codes, so the identical construction
    one level up spends R = 2*log2(G) - 1 bits per *pair*, which is
    ``(2*log2(G) - 1)/2`` bits per position with the redundancy bit intact.
    Everything downstream -- the anchor/descendant partition, the completion
    grammar, the Viterbi, the replay -- operates on codes and never asked how
    many weights a code stands for.  So the whole change is here.

    Codes are ordered ``c_1`` slowest: code ``i`` reconstructs base codes
    ``i // G^(k-1), ..., i % G``, mapped onto ``k`` **consecutive rows**.  Rows
    rather than columns because the trellis runs down columns, so a tuple must
    be a contiguous run along the trellis axis for its positions to share one
    branch decision.

    ``partition="coset"`` is the default at k>1: subsets are the level curves
    of ``sum of base ranks mod 4``, the standard multidimensional Ungerboeck
    partition, which reduces exactly to the scalar stride-4 rule at k=1.
    """
    if k < 1:
        raise GrammarError(f"tuple arity must be >= 1, got {k}")
    if base.arity != 1:
        raise GrammarError(
            f"tuple_grid needs a scalar base grid; {base.name} has arity "
            f"{base.arity}. Build the k-tuple in one step, not by nesting."
        )
    if k == 1:
        return base
    if (k == 2 and partition == "coset"
            and _E2M1_PAIR_GRID is not None and base is E2M1_GRID
            and _registered_entry(base) is not None):
        pair_entry = _registered_entry(_E2M1_PAIR_GRID)
        if pair_entry is not None:
            return _grid_from_fields(pair_entry[2])
    size = base.size**k
    if size > 1 << 16:
        raise GrammarError(
            f"{base.name}^{k} is {size} codes; the Viterbi scores every anchor "
            "at every step, so this is a cost refusal, not a grammar one"
        )
    base_rank = {code: rank for rank, code in enumerate(value_order(base))}
    values: list[float] = []
    keys: list[tuple[int, ...]] = []
    for code in range(size):
        digits = []
        rest = code
        for _ in range(k):
            digits.append(rest % base.size)
            rest //= base.size
        digits.reverse()
        for digit in digits:
            values.append(base.values[digit])
        keys.append(tuple(base_rank[digit] for digit in digits))
    return PayloadGrid(
        name=f"{base.name}x{k}",
        values=tuple(values),
        native=None,                 # a tuple code is not a hardware byte
        arity=k,
        keys=tuple(keys),
        partition=partition,
    )


def lloyd_max_grid(
    size: int,
    sigma: float = 1.0,
    iterations: int = 1000,
    samples: int = 1 << 15,
    name: "str | None" = None,
) -> PayloadGrid:
    """The SSE-optimal scalar levels for a Gaussian source, as a grid.

    Promoted out of the measurement scripts because **a grid is wire**: a
    decoder that reconstructs on different levels than the encoder chose
    produces plausible, wrong weights rather than an error.  So the
    construction has to be deterministic and versioned, which means the
    iteration count and sample count are parameters of the artifact and not
    of whoever ran the script.  ``GAUSSIAN_SOURCE`` is an inverse-CDF sample,
    so there is no seed anywhere in this.

    These levels are **not** materialisable into any hardware format -- see
    ``native=None`` -- so a grid built here is kernel-lane only.
    """
    levels = _lloyd_levels(GAUSSIAN_SOURCE(samples, sigma), size, iterations)
    return PayloadGrid(name or f"LM{size}", tuple(levels))


def _hardware_byte_failures(grid) -> "tuple[str, ...]":
    """Which of the three hardware-byte legs ``grid`` fails, said in words.

    THE ONLY SPELLING of the clause in this package -- ``tests/
    test_hardware_byte_grid.py`` pins that ``.size != 256`` appears in no
    other source file.  Read off attributes rather than off a ``PayloadGrid``
    isinstance, because the loaders decide this on a parse's ``grid``, which
    a probe may stand in for.
    """
    failures = []
    if getattr(grid, "native", None) is None:
        failures.append("carries no native byte map (native=None)")
    if grid.size != 256:
        failures.append(f"has {grid.size} codes, not 256")
    if grid.arity != 1:
        failures.append(f"has arity {grid.arity}, not 1")
    return tuple(failures)


def require_hardware_byte_grid(
    grid, *, purpose: str, error: "type[Exception]" = GrammarError
):
    """``grid`` back, or a refusal naming it and the leg(s) it fails.

    ONE HOME for "a scalar 256-code hardware grid" (AGENTS.md rule 4).  Four
    entry points materialise a code through ``native`` -- the window GEMV's
    ``prepare_from_parsed``, the Triton lane's ``window_code_table``,
    ``decode.materialize_fp8`` and the FP8 route's
    ``prepare_tessera_fp8_module`` -- and each wrote the predicate out by
    hand.  Nothing served wrong bytes, because E4M3 is the only grid the FP8
    route admits and all four spellings agreed on it; but the window GEMV's
    had already dropped the arity leg, and a fifth hardware-byte grid would
    have had to be taught to four sites (tessera#277).

    ``error`` is a parameter because the four callers do not share one class:
    three raise :class:`~tessera.errors.GrammarError` and
    ``serving.fp8_route`` raises ``ValueError``, beside its ROUTES-derived
    refusals of the same role.  Unifying them would widen or narrow a
    refusal, which giving a rule a home is not a licence to do, so each
    caller keeps the class it raised.
    """
    failures = _hardware_byte_failures(grid)
    if failures:
        raise error(
            f"{purpose} needs a scalar 256-code hardware grid; "
            f"{grid.name} " + ", ".join(failures)
        )
    return grid


def require_mx_grid(grid, *, purpose: str, error: "type[Exception]" = GrammarError):
    """``grid`` back, or a refusal: the MX scale plane is E4M3 and nothing else.

    ONE HOME for the grid an MX plane (``manifest.ScalePlaneKind.MX``,
    tessera#443) is defined over.  OCP MXFP8 is E4M3 elements under E8M0/K32
    scales, and the plane's whole reason to exist is the tile a block-scaled
    tensor core consumes, so it is defined on the hardware byte grid whose
    values are E4M3's -- ``E4M3_GRID`` or a grid carrying its values and its
    native map. E2M1 pairs use a K32 LUT for MXFP4 input. A BF16 unit has no
    byte tile. The encoder, the writer, the reader and the
    materialiser all refuse from here, so the four cannot disagree.
    """
    require_hardware_byte_grid(grid, purpose=f"ScalePlaneKind.MX: {purpose}", error=error)
    if tuple(grid.values) != E4M3_VALUES or tuple(grid.native) != tuple(E4M3_GRID.native):
        raise error(
            f"{purpose} is defined on the E4M3 grid (OCP MXFP8: E4M3 elements "
            f"under E8M0/K32 scales); {grid.name} carries other values or "
            "another native byte map"
        )
    return grid


def _grid_digest_fields(grid: PayloadGrid) -> tuple:
    return (grid.name, grid.values, grid.native, grid.arity, grid.keys, grid.partition)


# Populated from the registry's already-computed digests after its construction.
# Identity keys avoid PayloadGrid's generated hash walking the whole BF16 grid.
# Strong references prevent object-id reuse; the roster bounds retained state.
# Each entry holds ``(registered_grid, digest, immutable_fields_tuple)``.
_REGISTERED_GRID_DIGESTS: dict[int, tuple[PayloadGrid, str, tuple]] = {}
# Keyed by ``id(fields[1])`` (the immutable ``values`` tuple) so fresh shells
# from ``tuple_grid(E2M1_GRID, 2)`` resolve in O(1) without exposing the
# registered ``PayloadGrid`` instance in ``SERIALISABLE_GRIDS``.
_REGISTERED_VALUES_DIGESTS: dict[int, tuple[PayloadGrid, str, tuple]] = {}


def _grid_from_fields(fields: tuple) -> PayloadGrid:
    """Construct a private ``PayloadGrid`` directly from validated wire fields."""
    snap = object.__new__(PayloadGrid)
    object.__setattr__(snap, "name", fields[0])
    object.__setattr__(snap, "values", fields[1])
    object.__setattr__(snap, "native", fields[2])
    object.__setattr__(snap, "arity", fields[3])
    object.__setattr__(snap, "keys", fields[4])
    object.__setattr__(snap, "partition", fields[5])
    return snap


def _registered_entry(
    grid: PayloadGrid,
) -> "tuple[PayloadGrid, str, tuple] | None":
    cached = _REGISTERED_GRID_DIGESTS.get(id(grid))
    if cached is not None and cached[0] is grid:
        if all(now is saved for now, saved in zip(_grid_digest_fields(grid), cached[2])):
            return cached
    if type(grid) is PayloadGrid:
        cached = _REGISTERED_VALUES_DIGESTS.get(id(grid.values))
        if cached is not None:
            if all(now is saved for now, saved in zip(_grid_digest_fields(grid), cached[2])):
                return cached
    return None


def _snapshot_fields(grid: PayloadGrid) -> "tuple | None":
    """Snapshot an unregistered/modified grid iff every field is a wire-safe builtin.

    Never coerces numeric subclasses (e.g. a ``float`` subclass whose
    ``__float__`` disagrees with its stored C double) and declines in-memory
    names/values/ranks/codes that ``grid_digest`` cannot pack: non-qualifying
    payloads return ``None`` so callers bypass caching and read ``grid``
    directly.
    """
    if not (type(grid.name) is str and type(grid.partition) is str and type(grid.arity) is int):
        return None
    try:
        grid.name.encode("utf-8")
        grid.partition.encode("utf-8")
    except UnicodeEncodeError:
        return None
    values = tuple(grid.values)
    for value in values:
        t = type(value)
        if t is float:
            continue
        if t is int:
            try:
                float(value)
            except OverflowError:
                return None
            continue
        return None
    native = None if grid.native is None else tuple(grid.native)
    if native is not None and not all(type(code) is int and 0 <= code <= 0xFFFFFFFF for code in native):
        return None
    if grid.keys is None:
        keys = None
    elif type(grid.keys) is tuple and all(type(key) is tuple for key in grid.keys):
        keys = grid.keys
    else:
        keys = tuple(tuple(key) for key in grid.keys)
    if keys is not None and not all(
        all(type(rank) is int and 0 <= rank <= 0xFFFFFFFF for rank in key) for key in keys
    ):
        return None
    return (grid.name, values, native, grid.arity, keys, grid.partition)


class GridCacheKey:
    """Content-addressed LRU key carrying an immutable snapshot tuple."""

    __slots__ = ("digest", "_fields")

    def __init__(self, digest: str, fields: tuple) -> None:
        self.digest = digest
        self._fields = fields

    @property
    def grid(self) -> PayloadGrid:
        """Fresh ``PayloadGrid`` shell over the immutable wire field tuple."""
        return _grid_from_fields(self._fields)

    def __hash__(self) -> int:
        return hash(self.digest)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, GridCacheKey) and self.digest == other.digest


def grid_cache_key(grid: PayloadGrid) -> "GridCacheKey | None":
    """Return a content-addressed ``GridCacheKey`` for ``grid``, or ``None`` if uncacheable.

    Unmodified registered grids resolve in O(1) against an immutable field
    tuple without walking ``grid.values``; unregistered builtin grids are
    snapshotted once before digesting so concurrent list mutation cannot poison
    any cache entry.
    """
    entry = _registered_entry(grid)
    if entry is not None:
        return GridCacheKey(entry[1], entry[2])
    fields = _snapshot_fields(grid)
    if fields is None:
        return None
    return GridCacheKey(grid_digest(_grid_from_fields(fields)), fields)


def grid_digest(grid: PayloadGrid) -> str:
    """A stable identity for a grid, for the wire.

    The ALPHABET and DESCENDANT planes carry **codes**; code -> value comes
    from the grid, which no plane records.  Two artifacts over different grids
    are therefore byte-indistinguishable today, and the wrong one decodes to
    plausible wrong weights -- silent corruption, not a load error.  This is
    the value an ``encoder_profile_id`` has to absorb before anything but
    implicit-E2M1 is allowed to serialise.

    Values are digested at their exact float64 bit patterns, because a grid
    that round-trips through a lower precision is a *different* grid and must
    say so.

    The keys map is digested **flat**, with no per-key delimiters: the
    boundaries are recovered from ``arity`` and ``partition``, which are both
    in the digest, and ``PayloadGrid.__post_init__`` fixes every key's length
    to exactly what those two fields say (one rank per tuple lane; one rank
    under the tree partition).  That grammar is what makes this flattening
    injective -- without it, redistributing entries across key boundaries
    preserved the digest while changing ``value_order`` (tessera#221) -- and
    it is enforced at construction rather than re-stated here so the byte
    stream, and with it every registered digest, stays exactly what it was.
    """
    entry = _registered_entry(grid)
    if entry is not None:
        return entry[1]

    import hashlib
    import struct

    prefix = f"tessera-grid-v1|{grid.name}|{grid.arity}|{grid.size}|".encode() + grid.partition.encode()
    engine = _active_engine()
    fast = None if engine is None else engine.grid_digest(prefix, grid.values, grid.native, grid.keys)
    if fast is not None:
        return fast
    hasher = hashlib.sha256(prefix)
    for value in grid.values:
        hasher.update(struct.pack("<d", value))
    hasher.update(b"|native|")
    if grid.native is None:
        hasher.update(b"none")
    else:
        for code in grid.native:
            hasher.update(struct.pack("<I", code))
    hasher.update(b"|keys|")
    for key in grid.keys or ():
        for entry in key:
            hasher.update(struct.pack("<I", entry))
    return hasher.hexdigest()


E2M1_GRID = PayloadGrid("E2M1", E2M1_VALUES, tuple(range(16)))
E4M3_GRID = PayloadGrid(
    "E4M3",
    E4M3_VALUES,
    tuple(0x7E if b == 0x7F else 0xFE if b == 0xFF else b for b in range(256)),
)


def _bf16_legal(bits: int) -> int:
    """``bits`` if it is a finite bf16 pattern, else its finite neighbour.

    Exponent 255 is Inf/NaN -- 256 of the 65536 patterns, a 7-bit mantissa
    over each sign.  Dropping them would leave 65280 slots and no exact
    dyadic partition, so, exactly as
    E4M3FN's two NaN bytes do, they carry the value of the largest finite
    magnitude of their own sign and ``native`` maps them back to it.  A
    duplicate is never *preferred*: ties break to the lower code and the
    lower code is the legal one.
    """
    return (0x7F7F if 0x7F80 <= bits <= 0x7FFF
            else 0xFF7F if bits >= 0xFF80 else bits)


def _bf16_value(bits: int) -> float:
    """One bf16 bit pattern -> its value.  Sign 1, exponent 8, mantissa 7."""
    bits = _bf16_legal(bits)
    sign = -1.0 if bits >> 15 else 1.0
    exponent = (bits >> 7) & 0xFF
    mantissa = bits & 0x7F
    if exponent == 0:                       # subnormal (and the signed zeros)
        return sign * (mantissa / 128.0) * 2.0 ** -126
    return sign * (1.0 + mantissa / 128.0) * 2.0 ** (exponent - 127)


#: Every bf16 bit pattern by value, **code == the pattern**.
BF16_VALUES: tuple[float, ...] = tuple(_bf16_value(bits) for bits in range(1 << 16))

#: The 16-bit alphabet: 65536 codes, ``payload_bits`` 16, and a code that is
#: its own bf16 word.
#:
#: **Why the whole of bf16 and not a window.**  The window body's table is
#: ``2^L`` Gaussian quantiles snapped to the grid, and at L=14, sigma=1 those
#: span [7.6e-5, 4.05] -- 15 binades of bf16 would hold them.  Taking the
#: whole format instead removes the two constants that a window needs (which
#: binades, and where) and buys an identity nothing else has: **the code IS
#: the bf16 bit pattern**, so the ALPHABET plane of a BF16 window body is
#: literally the ``2^L``-entry bf16 table a kernel gathers from, and the snap
#: the table builder performs *is* bf16 rounding over the reals (nearest
#: value; it differs from round-to-nearest-even only on exact midpoints,
#: where the tie goes to the lower code, i.e. toward zero).
#:
#: **Why 16 payload bits is not an encode cost.**  The TCQ trellis scores
#: ``2^payload_bits`` anchors per step and could not afford this grid.  The
#: window body scores ``2^window_bits`` states per step -- 16384 at L=14 --
#: whatever the grid's width; the grid is read once, when the table is built.
#: The BF16 recipe is a window recipe for that reason and not by preference.
BF16_GRID = PayloadGrid(
    "BF16",
    BF16_VALUES,
    tuple(_bf16_legal(bits) for bits in range(1 << 16)),
)

_GRID_BY_NAME = {
    "E2M1": E2M1_GRID,
    "E4M3": E4M3_GRID,
    "BF16": BF16_GRID,
}

#: The exporter's ``--grid`` vocabulary, as one tuple rather than as a sentence
#: in a refusal message.  A test enumerates it to cross every rung the wire can
#: emit against the rungs the serving plugin publishes a decode for (#41), so a
#: grid added here without a served range is a failing test rather than a
#: checkpoint that refuses at load.
GRID_NAMES = ("E2M1", "E2M1x2", "E4M3", "BF16")


def grid_for_name(name: str) -> PayloadGrid:
    """``"E2M1x2" -> tuple_grid(E2M1_GRID, 2)``, the exporter's ``--grid`` vocabulary.

    The same four names ``tessera.export_serving`` accepts, so a
    plan written for the exporter prices here without translation.

    This lives in the alphabet, not the control, because the plan validator
    (``tessera.serving_plan``) must resolve grid names on the torch-free
    side of the import boundary (CI ``pure``): the control imports the
    encoder, and the encoder imports torch.
    """
    text = str(name)
    grid = _GRID_BY_NAME.get(text)
    if grid is not None:
        return grid
    if text.startswith("E2M1x"):
        suffix = text[len("E2M1x"):]
        if suffix.isdigit() and int(suffix) >= 1:
            return tuple_grid(E2M1_GRID, int(suffix))
    raise GrammarError(
        f"unknown grid {name!r}; one of {', '.join(GRID_NAMES)} "
        "(E2M1/E2M1x2 the NVFP4 route, E4M3 the FP8 route, BF16 the 16-bit route)"
    )


def value_order(grid: PayloadGrid = E2M1_GRID) -> tuple[int, ...]:
    """The grid's codes ascending by decoded value, ties broken by code.

    For a k-tuple grid there is no scalar value to sort on, so the order is
    over the code's **rank vector**: total rank first, then the vector itself.
    At k=1 the rank vector is ``(rank,)`` and total rank *is* the rank, so this
    reproduces the scalar value order exactly -- one formula, both arities.

    ``-0.0 == 0.0`` in IEEE arithmetic, so the two signed zeros tie and the
    tie-break places ``+0`` before ``-0``.  That is not cosmetic: it fixes which
    zero is an anchor at rates below the cap, and the reviewed rate-2 fixture
    agrees with this placement.  The same rule sends E4M3's two NaN-slot
    duplicates behind the legal bytes they copy, so neither is ever chosen as a
    representative over the byte it duplicates.
    """
    keys = grid.keys or ()
    return tuple(
        sorted(range(grid.size), key=lambda code: (sum(keys[code]), keys[code], code))
    )


def GAUSSIAN_SOURCE(count: int = 1 << 14, sigma: float = 1.0) -> tuple[float, ...]:
    """A deterministic standard-normal sample by inverse-CDF, on the E2M1 scale.

    Weights reach the alphabet already divided by their group scale, and the
    post-rotation residual the doc reports is white (S5: "the post-trellis
    additive residual is white ... rank-4 energy 0.73-0.91%"), so a Gaussian
    is the honest default source.  Deterministic, because an alphabet that
    changed run to run would make artifacts irreproducible.
    """
    engine = _active_engine()
    fast = None if engine is None else engine.gaussian_source(count, sigma)
    return fast if fast is not None else tuple(sigma * x for x in _gaussian_unit_source(count))


@lru_cache(maxsize=64)
def _gaussian_unit_source(count: int) -> tuple[float, ...]:
    """``GAUSSIAN_SOURCE(count, 1.0)``'s quantiles, once per ``count``: sigma only scales them."""
    root2 = sqrt(2)

    # Inverse CDF by bisection: no scipy, and exactness beats speed at 16k.
    def ppf(p: float) -> float:
        lo, hi = -8.0, 8.0
        for _ in range(64):
            mid = (lo + hi) / 2
            if mid == lo or mid == hi:
                break  # (lo, hi) is a fixed point of the step: the 64 steps end here too
            if 0.5 * (1 + erf(mid / root2)) < p:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    return tuple(ppf((index + 0.5) / count) for index in range(count))


_T5_ROOT = sqrt(5.0)
_T5_PEAK = 8.0 / (3.0 * pi * _T5_ROOT)


def _t5_density(t: float) -> float:
    """``f5(t) = 8 / (3 pi sqrt 5) * (1 + t^2/5)^-3``, the Student-t density at nu = 5."""
    return _T5_PEAK / (1.0 + t * t / 5.0) ** 3


def _t5_upper_tail(t: float) -> float:
    """``1 - F5(t)`` for ``t >= 0``, at full relative precision.

    ``F5(t) = 1/2 + (atan(t/sqrt5) + t sqrt5 / (5 + t^2) + 10 sqrt5 t / (3 (5 + t^2)^2)) / pi``.
    Up to ``t = sqrt5`` the three terms are non-negative and the tail is at
    least 0.038, so the closed form is summed as written.  Past it, the tail
    is ``g(phi) / pi`` with ``phi = atan(sqrt5 / t)`` and ``g(phi) = (8/3)
    int_0^phi sin^4 = phi - (2/3) sin 2phi + (1/12) sin 4phi``.  Those terms
    cancel to ``O(phi^5)``, so ``g`` is summed as its Taylor series in ``x =
    2 phi``.  The ``x`` and ``x^3`` terms cancel exactly, and every later
    term is smaller than the one before.  The sum stops at its fixed point:
    the first term that no longer changes it.
    """
    if t <= _T5_ROOT:
        u = 5.0 + t * t
        return 0.5 - (atan(t / _T5_ROOT) + _T5_ROOT * t / u * (1.0 + 10.0 / (3.0 * u))) / pi
    x = 2.0 * atan(_T5_ROOT / t)
    term, power, total, n = x ** 5 / 120.0, 32.0, 0.0, 2
    while (step := total + (power - 8.0) / 12.0 * term) != total:
        total, n, power = step, n + 1, power * 4.0
        term *= -x * x / ((2 * n) * (2 * n + 1))
    return total / pi


def _t5_tail_quantile(p: float) -> float:
    """The ``t >= 0`` with ``1 - F5(t) = p``, for ``0 < p < 1/2``: bracketed Newton.

    The bracket's top is closed form: ``g(phi) <= 8 phi^5 / 15`` and ``phi <=
    sqrt5 / t``, so at this ``t`` the tail is at most ``p``.  A Newton step
    that leaves the bracket bisects it.  The search stops at its own fixed
    point: a step that does not move ``t``, or a bracket one ulp wide.
    """
    lo, hi = 0.0, _T5_ROOT * (8.0 / (15.0 * pi * p)) ** 0.2
    t = hi
    while (excess := _t5_upper_tail(t) - p) != 0.0:
        if excess > 0.0:
            lo = t
        else:
            hi = t
        step = t + excess / _t5_density(t)
        if step == t:
            break
        if not lo < step < hi:
            step = 0.5 * (lo + hi)
            if not lo < step < hi:
                break
        t = step
    return t


@lru_cache(maxsize=64)
def _student_t5_quantiles(count: int) -> "tuple[float, ...]":
    """Student-t (nu = 5) quantiles at the equal-mass midpoints ``(i + 0.5) / count``, ascending.

    Each tail mass is solved once and the quantile mirrored by index, so the
    sample is exactly odd-symmetric and a middle point, when ``count`` is odd,
    is exactly ``0.0``.
    """
    upper = [_t5_tail_quantile((index + 0.5) / count) for index in range(count // 2)]
    return (*(-t for t in upper), *((0.0,) * (count % 2)), *reversed(upper))


def student_t5_source(count: int, sigma: float = 1.0) -> "tuple[float, ...]":
    """A deterministic Student-t (nu = 5) sample by inverse CDF, scaled to RMS ``sigma``.

    ``GAUSSIAN_SOURCE``'s heavy-tailed counterpart, for a window table that
    models rows with heavier tails than a Gaussian
    (``encode.WINDOW_SOURCE_STUDENT_T5``).  Equal-mass midpoints, inverted from
    the closed-form CDF in float64 with no scipy, then scaled so the sample's
    RMS is ``sigma``.  The sample is scaled to its RMS, not its
    distribution's: the table then spends the same spread the CHANNEL plane
    scales a row to.  Deterministic, for the reason ``GAUSSIAN_SOURCE`` is.
    Pure Python, and not an engine method: no engine answers it.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise GrammarError(f"the Student-t source needs an integer count of at least 1, got {count!r}")
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or not 0 < sigma < inf:
        raise GrammarError(f"the Student-t source sigma must be finite and positive, got {sigma!r}")
    if count == 1:
        return (0.0,)
    quantiles = _student_t5_quantiles(count)
    scale = sigma / sqrt(fsum(t * t for t in quantiles) / count)
    return tuple(t * scale for t in quantiles)


STUDENT_T5_SOURCE = student_t5_source


def _log_gamma_ratio(a: float) -> float:
    """log(Gamma(a + 1/2) / Gamma(a)). Avoid subtraction of large log-gammas."""
    if a < 128:
        return lgamma(a + 0.5) - lgamma(a)
    # The next Stirling term, 17/(14336 a^7), is below one ulp here.
    r = 1 / a
    return 0.5 * log(a) - r / 8 + r**3 / 192 - r**5 / 640


def _beta_fraction(a, b, x, complement):
    """Denominator of the incomplete beta fraction, by modified Lentz.

    Combine adjacent terms so the small difference 1 - k*x uses the
    independently computed complement even when x rounds to one.
    """
    tiny = float_info.min / float_info.epsilon

    def nonzero(value):
        return value if abs(value) >= tiny else tiny

    odd = -(a + b) / (a + 1) * x
    f = c = nonzero(complement + (1 - b) / (a + 1) * x)
    d = 0.0
    for m in range(1, 10001):
        n = a + 2 * m
        even = m / n * ((b - m) / (n - 1)) * x
        numerator = -odd * even
        odd = -(a + m) / n * ((a + b + m) / (n + 1)) * x
        denominator = complement + (m / n + (a + m) / n * ((m + 1 - b) / (n + 1))) * x + even
        c = nonzero(denominator + numerator / c)
        d = 1 / nonzero(denominator + numerator * d)
        delta = c * d
        f *= delta
        if abs(delta - 1) <= float_info.epsilon:
            return f
    raise RuntimeError("Student-t incomplete beta fraction did not converge")


def _t_tail_density(t: float, nu: float) -> tuple[float, float]:
    """Return half the regularized beta I_x(nu/2, 1/2) and the Student-t density."""
    a = nu / 2
    if t <= sqrt(nu):
        r = t * t / nu
        if (t * t + 1) * r + 1 / nu <= float_info.epsilon:
            return 0.5 * erfc(t / sqrt(2)), exp(-0.5 * t * t) / sqrt(2 * pi)
        x, y, log_x = 1 / (1 + r), r / (1 + r), -log1p(r)
    else:
        r = nu / t / t
        x, y, log_x = r / (1 + r), 1 / (1 + r), log(nu) - 2 * log(t) - log1p(r)
    log_density = _log_gamma_ratio(a) - 0.5 * (log(nu) + log(pi)) + (a + 0.5) * log_x
    density = exp(log_density)
    # x^a * sqrt(1-x) / B(a, 1/2) = t times the density. Keep the tail
    # even when the density alone underflows.
    front = t * density if density >= float_info.min else exp(log(t) + log_density)
    if y < 1.5 / (a + 2.5):
        return 0.5 - front / _beta_fraction(0.5, a, y, x), density
    return 0.5 * front / (a * _beta_fraction(a, 0.5, x, y)), density


def _t_upper_tail(t: float, nu: float) -> float:
    return _t_tail_density(t, nu)[0]


def _t_tail_quantile(p: float, nu: float) -> float:
    """Invert the upper tail with bracketed Newton steps."""
    offset = (_log_gamma_ratio(nu / 2) - 0.5 * log(pi) - log(nu) - log(p)) / nu
    lo, hi = 0.0, exp(0.5 * log(nu) + offset)
    # Above sqrt(nu) use the power-law bound. Below it try a normal
    # bracket first so the search stays short as nu grows.
    if offset <= 0:
        hi = min(hi, max(1.0, sqrt(-2 * log(2 * p))))
    while _t_upper_tail(hi, nu) > p:
        hi *= 2
    t = hi
    while True:
        tail, density = _t_tail_density(t, nu)
        if tail > p:
            lo = t
        else:
            hi = t
        step = t + (tail - p) / density if density else (lo + hi) / 2
        if step == t or tail == p:
            return t
        if not lo < step < hi:
            step = (lo + hi) / 2
            if not lo < step < hi:
                return t
        t = step


@lru_cache(maxsize=64)
def _student_t_quantiles(count: int, nu: float) -> tuple[float, ...]:
    upper = [_t_tail_quantile((i + 0.5) / count, nu) for i in range(count // 2)]
    return (*(-t for t in upper), *((0.0,) * (count % 2)), *reversed(upper))


@lru_cache(maxsize=64)
def _laplace_quantiles(count: int) -> tuple[float, ...]:
    upper = [-log(2 * ((i + 0.5) / count)) for i in range(count // 2)]
    return (*(-t for t in upper), *((0.0,) * (count % 2)), *reversed(upper))


def _check_source(count, sigma):
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise GrammarError(f"source count must be a positive integer, got {count!r}")
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or not 0 < sigma <= float_info.max:
        raise GrammarError(f"source sigma must be finite and positive, got {sigma!r}")


def _rms_source(values, sigma):
    if len(values) == 1:
        return (0.0,)
    scale = sigma / sqrt(fsum(t * t for t in values) / len(values))
    return tuple(t * scale for t in values)


def student_t_source(count: int, nu: float, sigma: float = 1.0) -> tuple[float, ...]:
    """Student-t midpoint quantiles with sample RMS sigma."""
    _check_source(count, sigma)
    if isinstance(nu, bool) or not isinstance(nu, (int, float)) or not 2 < nu <= float_info.max:
        raise GrammarError(f"Student-t nu must be finite and greater than 2, got {nu!r}")
    if float(nu) == 5:
        return student_t5_source(count, sigma)
    return _rms_source(_student_t_quantiles(count, float(nu)), sigma)


def laplace_source(count: int, sigma: float = 1.0) -> tuple[float, ...]:
    """Laplace midpoint quantiles with sample RMS sigma."""
    _check_source(count, sigma)
    return _rms_source(_laplace_quantiles(count), sigma)


LAPLACE_SOURCE = laplace_source


#: The grids a Tessera artifact may be serialised over.  **Closed by
#: construction**: every entry is a permanent wire commitment, because the
#: ALPHABET/DESCENDANT planes carry codes and the grid is what turns a code
#: into a value.  Membership is what ``encoder_profile_id`` binds and what
#: ``read_unit_artifact`` searches, so a grid that is not here cannot be
#: written *or* read -- both directions fail closed rather than guessing.
#:
#: Three entries today, all derivable from a name and an arity, which is why
#: the reader can rebuild them without the values on the wire:
#:   * ``E2M1`` -- arity 1, 16 codes, cap 3.  Every artifact built before the
#:     grid was bound into the profile id used this one implicitly.
#:   * ``E2M1^2`` -- arity 2, 256 codes, cap 7.  The stock-lane rung: a code
#:     covers two consecutive rows.  cap 7 over arity 2 is **3.5 payload bits
#:     per weight**; the 0.5 bpp scale plane brings the artifact to 4.0 bpp.
#:     Those two numbers get confused constantly -- 4.0 is the SIZE, 3.5 is the
#:     payload half of it, and EXL3's 4.0117 bpw is 4.0 payload + 0.0117.
#:   * ``E4M3`` -- arity 1, 256 codes, cap 7: **the 8-bit ladder**, 1.0 to 7.0
#:     payload bits per weight.  It was absent for no reason the criterion
#:     above supports -- its values come from the byte pattern
#:     (``_e4m3_value``), so a reader rebuilds them from the name exactly as it
#:     does E2M1's, which is precisely what the Lloyd-Max exclusion below turns
#:     on.  Its absence left the menu with **nothing between Tessera-4's 4.0
#:     bpp ceiling and FP8's 8.0**, so an allocator wanting 5 or 6 bits had to
#:     buy 8.  Round-trips at every rung (``test_e4m3_ladder_serialises``).
#:   * ``BF16`` -- arity 1, 65536 codes, payload 16: **the 16-bit route**,
#:     window body only -- ``require_forest_grid`` is where that is refused.
#:     Its values come from the bit pattern
#:     (``_bf16_value``) exactly as E4M3's come from the byte, so a reader
#:     rebuilds them from the name; the code plane is two bytes an element
#:     (``PayloadGrid.code_bytes``), which is the only thing about it the
#:     wire had to learn.  It exists because the E4M3 *alphabet* -- not the
#:     trellis -- floors the window body's error at ~0.022 out-space from
#:     R=6 upward on a GLM expert, while the same trellis over bf16 keeps
#:     halving (``docs/measurements/tessera16-alphabet-floor-2026-09-02.md``).
#:
#: ``E4M3^2`` is **not** here and its absence is a cost refusal, not a plane
#: one: at 65536 codes it sits exactly ON ``tuple_grid``'s own limit -- the
#: widest code space that constructor will build, because the *TCQ* Viterbi
#: scores every anchor at every step -- and the tuple grids have no window
#: recipe that would dodge it.  (``tuple_grid`` admits it: the limit refuses
#: ``size > 1 << 16``, and 65536 is not greater than 65536.  What keeps it off
#: the wire is this registry, not that constructor.)  BF16 reaches the same
#: code count and is admitted because the window body never scores the grid --
#: it scores ``2^window_bits`` states -- so the two are not the same question.
#:
#: **Free (Lloyd-Max) grids are deliberately absent.**  Their values are fitted
#: to the tensor and are not reproducible by a reader from any identifier, so
#: admitting one needs the values themselves on the wire -- a VALUES plane, a
#: second schema change.  That is a deferral, not an oversight.
_E2M1_PAIR_GRID = tuple_grid(E2M1_GRID, 2)
SERIALISABLE_GRIDS: "dict[str, PayloadGrid]" = {
    grid_digest(grid): grid
    for grid in (E2M1_GRID, _E2M1_PAIR_GRID, E4M3_GRID, BF16_GRID)
}


def _registered_grid_digests() -> dict[int, tuple[PayloadGrid, str, tuple]]:
    """Retain immutable registry identities without caching arbitrary inputs."""
    result = {}
    for digest, grid in SERIALISABLE_GRIDS.items():
        # frozen=True only freezes attributes, not user-supplied lists or
        # mutable numeric subclasses. Check the closed registry once, never
        # the payload on each read. Later registry additions remain uncached.
        if (type(grid) is PayloadGrid
                and type(grid.values) is tuple
                and (grid.native is None or type(grid.native) is tuple)
                and type(grid.keys) is tuple
                and all(type(key) is tuple for key in grid.keys)):
            fields = _snapshot_fields(grid)
            if fields is not None:
                result[id(grid)] = (grid, digest, fields)
    return result


_REGISTERED_GRID_DIGESTS = _registered_grid_digests()
_REGISTERED_VALUES_DIGESTS = {
    id(entry[2][1]): entry for entry in _REGISTERED_GRID_DIGESTS.values()
}


def _forest_plane_failure(grid: PayloadGrid) -> "str | None":
    """Why a forest over ``grid`` could not be written, or ``None``.

    THE ONLY SPELLING of "the forest planes hold one element per code, and
    that element is a byte".  Both the refusal at the plane
    (:meth:`AnchorForest._refuse_unserialisable`) and the refusal at the build
    (:func:`require_forest_grid`) read it, so the two cannot disagree about
    which grids a forest is for.

    256 is not a literal here: ``PayloadGrid.code_bytes`` is the grid's own
    statement of how wide one stored code is on a code-carrying plane, and the
    ALPHABET/DESCENDANT planes are the ones that carry a forest.  A grid so
    wide that ``code_bytes`` cannot answer at all refuses itself, one step
    further out, which is the same refusal.
    """
    if grid.code_bytes == 1:
        return None
    return (
        f"has {grid.size} codes: the ALPHABET/DESCENDANT planes are one byte "
        "per code and cannot carry it. A wider code space is a schema change "
        "(wider plane element), not a cast."
    )


def require_forest_grid(grid: PayloadGrid, *, purpose: str = "build_forest"):
    """``grid`` back, or a refusal: a registered grid with no forest body.

    ONE HOME for "which grids have a TCQ forest body" (AGENTS.md rule 4), and
    it is derived rather than listed.  Two legs, each already the home of its
    own fact:

    * **the registry.** :data:`SERIALISABLE_GRIDS` is the closed set of wire
      commitments, and it is what ``export.wire_recipe`` dispatches on.  A
      grid outside it is a *measurement* grid -- no recipe ever decided a body
      for it -- and ``_refuse_unserialisable``'s promise that "encoding,
      decoding and measuring on any grid stay open" is what keeps it
      buildable, however wide.
    * **the planes.** :func:`_forest_plane_failure`.  A registered grid whose
      forest planes cannot carry its codes is, by construction, one the recipe
      table gives a window body at every rung: there is no TCQ wire for it to
      be written to.

    Today that intersection is exactly ``BF16``, and
    ``tests/test_forest_grid_roster.py`` derives the same set from
    ``export.recipe_table`` so the two spellings cannot drift apart.  E4M3 is
    *not* in it: its shipping recipe is the window body too, but its 256 codes
    fit the planes, so its TCQ body stays reachable by override and its forest
    is still built.

    Refused here rather than at the plane because the object is what costs:
    the scalar builder's ``_mass_balanced_blocks`` materialises
    ``anchors x grid.size`` candidate pairs, which on BF16 is **65.7 GiB at
    R=11, measured** (``docs/measurements/build-forest-memory-2026-09-05.md``,
    tessera#285) -- spent building a forest ``alphabet_plane`` was always
    going to refuse.
    """
    if grid_digest(grid) not in SERIALISABLE_GRIDS:
        return grid
    failure = _forest_plane_failure(grid)
    if failure is None:
        return grid
    raise GrammarError(
        f"{purpose}: grid {grid.name} has no TCQ forest body. It {failure} "
        f"It is a registered wire grid, so its body is decided by the recipe "
        f"table, and every rung of {grid.name} resolves to a window recipe "
        "(export.wire_recipe): the window body reads the grid once to build "
        "its 2^window_bits table and never scores it, which is the only "
        f"reason a {grid.size}-code alphabet is admitted at all. Building the "
        f"forest anyway costs anchors x {grid.size} candidate pairs -- 65.7 "
        "GiB at R=11 on BF16, measured (docs/measurements/"
        "build-forest-memory-2026-09-05.md) -- for an object alphabet_plane() "
        "would then refuse. Encode with body=BodyKind.WINDOW."
    )


@dataclass(frozen=True)
class AnchorForest:
    """One rate's alphabet plus its nested descendant map.

    ``blocks[i]`` holds the ``2^(3-R)`` codes of anchor ``i``'s tree in
    **completion order**: index ``j`` is reached by the ``3-R`` completion bits
    of ``j`` read most-significant-first, so every prefix of those bits selects
    a valid shallower node (build item 1's nesting obligation).  ``blocks[i][0]``
    is the anchor, which is what ``c = 0`` decodes to.
    """

    rate: int
    blocks: tuple[tuple[int, ...], ...]
    grid: PayloadGrid = E2M1_GRID

    @property
    def cap(self) -> int:
        return self.grid.rate_cap

    def __post_init__(self) -> None:
        expected_anchors = alphabet_size(self.rate, self.cap)
        depth = completion_capacity(self.rate, self.cap)
        width = 1 << depth
        if len(self.blocks) != expected_anchors:
            raise GrammarError(
                f"rate {self.rate} needs {expected_anchors} anchors, "
                f"got {len(self.blocks)}"
            )
        seen: set[int] = set()
        for index, block in enumerate(self.blocks):
            if len(block) != width:
                raise GrammarError(
                    f"anchor {index}: |D(a)| must be 2^{depth} = {width}, "
                    f"got {len(block)}"
                )
            for code in block:
                if not 0 <= code < self.grid.size:
                    raise GrammarError(
                        f"code {code} is outside the {self.grid.name} grid"
                    )
                if code in seen:
                    raise GrammarError(
                        f"code {code} appears under two anchors; at c = cap - R "
                        f"the descendant sets must partition the "
                        f"{self.grid.size}-code grid"
                    )
                seen.add(code)
        if len(seen) != self.grid.size:
            missing = sorted(set(range(self.grid.size)) - seen)
            raise GrammarError(
                f"descendant sets do not cover the grid; missing {missing}"
            )

    @property
    def anchors(self) -> tuple[int, ...]:
        """The ``c = 0`` reachable set: one code per anchor."""
        return tuple(block[0] for block in self.blocks)

    def reachable(self, anchor: int, completion: int) -> tuple[int, ...]:
        """The ``2^c`` codes reachable from ``anchor`` at completion level c."""
        depth = completion_capacity(self.rate, self.cap)
        if not 0 <= completion <= depth:
            raise GrammarError(
                f"completion level {completion} exceeds cap - R = {depth}"
            )
        stride = 1 << (depth - completion)
        return self.blocks[anchor][::stride]

    def decode(self, anchor: int, bits: tuple[int, ...]) -> int:
        """Walk ``len(bits)`` completion bits down the tree from ``anchor``."""
        depth = completion_capacity(self.rate, self.cap)
        if len(bits) > depth:
            raise GrammarError(f"{len(bits)} completion bits exceed cap - R = {depth}")
        index = 0
        for bit in bits:
            index = (index << 1) | bit
        return self.blocks[anchor][index << (depth - len(bits))]

    def _refuse_unserialisable(self) -> None:
        """The one hard line: only a grid the wire commits to may be written.

        These planes carry **codes**.  Code -> value comes from the grid, so
        two artifacts over different grids would be byte-indistinguishable and
        the wrong one would decode to plausible wrong weights rather than to an
        error.  That ambiguity is now closed at its root: ``encoder_profile_id``
        absorbs ``grid_digest``, so the grid *is* on the wire, and a reader
        recovers it by searching :data:`SERIALISABLE_GRIDS` for a digest match
        exactly as it recovers the ConvCode.  What remains is the membership
        test -- a grid outside that registry has no identity a reader can
        resolve, so it is refused here, at the serialisation boundary.
        Encoding, decoding and measuring on any grid stay open.
        """
        digest = grid_digest(self.grid)
        if digest not in SERIALISABLE_GRIDS:
            raise GrammarError(
                f"grid {self.grid.name} (arity {self.grid.arity}, "
                f"{self.grid.size} codes, digest {digest[:16]}) is not in "
                "SERIALISABLE_GRIDS, so no reader can resolve its digest back "
                "to a code->value map and the artifact would decode to "
                "plausible wrong weights. A fitted/free grid needs its values "
                "on the wire (a VALUES plane) before it can serialise; a "
                "derivable one needs adding to the registry, which is a "
                "permanent wire commitment."
            )
        failure = _forest_plane_failure(self.grid)
        if failure is not None:
            raise GrammarError(f"grid {self.grid.name} {failure}")

    def alphabet_plane(self) -> bytes:
        """The ALPHABET plane: one byte per anchor, in anchor order."""
        self._refuse_unserialisable()
        return bytes(self.anchors)

    def descendant_plane(self) -> bytes:
        """The DESCENDANT plane: the forest flattened, one byte per grid code."""
        self._refuse_unserialisable()
        return bytes(code for block in self.blocks for code in block)


def _best_representative(
    candidates: tuple[int, ...], assigned: "list[float]",
    grid: PayloadGrid = E2M1_GRID,
) -> int:
    """The candidate minimizing SSE over the source mass routed to this node."""
    if not assigned:
        # No mass: prefer the candidate nearest zero, deterministically.
        return min(candidates, key=lambda code: (abs(grid.values[code]), code))
    best, best_cost = candidates[0], None
    for code in candidates:
        value = grid.values[code]
        cost = sum((sample - value) ** 2 for sample in assigned)
        if best_cost is None or cost < best_cost:
            best, best_cost = code, cost
    return best


def build_forest(
    rate: int,
    samples: "tuple[float, ...] | None" = None,
    grid: PayloadGrid = E2M1_GRID,
) -> AnchorForest:
    """Build the optimized anchor forest for ``rate``.

    Contiguous dyadic blocks over the value order, with every node's
    representative chosen by exhaustive search against ``samples``.  Because
    representatives are chosen per node and the tree shape is fixed, nesting
    holds by construction: truncating completion bits lands on an ancestor,
    which is a legal partial map.

    A registered grid with no TCQ forest body is refused **first**, before any
    of that: the rate is not the reason, the grid is, and the scalar builder's
    cost is quadratic in the code count (:func:`require_forest_grid`,
    tessera#285).
    """
    require_forest_grid(grid)
    order = value_order(grid)
    depth = completion_capacity(rate, grid.rate_cap)
    width = 1 << depth
    anchors = alphabet_size(rate, grid.rate_cap)
    if grid.partition == TREE_PARTITION:
        return _build_forest_tree(rate, grid, width, anchors)
    if depth and grid.arity > 1:
        return _build_forest_kd(rate, grid, depth, width, anchors)
    if anchors * width != grid.size:
        raise GrammarError(
            f"rate {rate}: {anchors} anchors x {width} descendants "
            f"!= {grid.size} ({grid.name})"
        )
    if samples is None:
        # In grid units.  Weights reach the alphabet divided by their group
        # scale, and S6b sets that scale so the group's amax lands on the
        # grid's peak -- 6.0 on E2M1, 448.0 on E4M3.  So the source's spread is
        # a property of the *grid*, not a constant: the E2M1 default of
        # sigma=1.0 against a peak of 6.0 fixes the ratio, and every other grid
        # inherits it.  Optimising a 256-anchor E4M3 forest against a sigma-1
        # Gaussian instead puts every anchor in the bottom 1% of the range and
        # costs 4.4x the error at 3.5 bpp -- worse than the 16-code grid.
        peak = max(abs(value) for value in grid.values)
        samples = GROUP_SCALED_SOURCE(peak)

    # Contiguous blocks in value order, then route each sample to the block
    # whose value span is nearest -- a nearest-code assignment, since blocks
    # are contiguous.
    raw_blocks = [order[i * width : (i + 1) * width] for i in range(anchors)]
    if depth == 0:
        # Every block is one code, so there is no representative to choose and
        # no mass to route.  Skipping the routing scan is not just a saving:
        # it is what lets a k-tuple grid through, since routing reads
        # ``grid.values[code]`` as a scalar and a tuple code has no scalar.
        return AnchorForest(
            rate=rate, blocks=tuple((code,) for code in order), grid=grid
        )
    engine = _active_engine()
    fast = None if engine is None else engine.scalar_blocks(
        grid.values, order, samples, anchors, width, depth)
    if fast is not None:
        return AnchorForest(rate=rate, blocks=fast, grid=grid)
    # Two candidate partitions, and the SOURCE picks between them.
    #
    # The contiguous rule is right whenever the grid's codes are spread like the
    # source, and it is what every E2M1 artifact was built with.  The
    # mass-balanced rule is right when they are not -- on E4M3 the contiguous
    # split wastes ten of sixteen anchors.  Neither dominates, so neither is
    # asserted: both are built, both are *completed* -- routed by
    # ``_partition_cost``'s Lloyd descent, then arranged by ``_order_block`` --
    # and the finished forests are scored on the same Gaussian at the ``c = 0``
    # the pipeline actually decodes at.  Scoring the finished forest rather
    # than ``_partition_cost``'s member-min screen matters (tessera#223):
    # that screen prices the best member of each block, but ``_order_block``
    # promotes each node's representative from its two children's, so the
    # member the screen priced can be eliminated on the way up.  The cheaper
    # emitted forest is used; the choice is by measurement against the
    # objective the reader pays, which is what principle 2 asks for -- not a
    # rule about which grids are "log-spaced".
    balanced, balanced_reps = _mass_balanced_blocks(grid, samples, anchors, width)
    candidates = []
    for raw, seed in ((raw_blocks, None), (balanced, balanced_reps)):
        _, routed = _partition_cost(grid, samples, raw, seed=seed)
        ordered = tuple(
            _order_block(block, routed[index], depth, grid)
            for index, block in enumerate(raw)
        )
        candidates.append((_emitted_cost(grid, samples, ordered), ordered))
    blocks = min(candidates, key=lambda entry: entry[0])[1]
    return AnchorForest(rate=rate, blocks=blocks, grid=grid)


def _lloyd_levels(
    source: "tuple[float, ...]", size: int, iterations: int = 1000,
) -> "list[float]":
    """Lloyd-Max levels for an arbitrary SORTED source.

    Assignment is by bisection on the midpoints rather than a scan over levels,
    which is what makes this affordable to call once per forest build.

    The descent ends at its fixed point: the update is a deterministic
    function of the levels, so a pass that reproduces them exactly would
    reproduce itself forever, and there is nothing left to descend.  The
    equality test is exact, which needs no tolerance and guesses none.
    ``iterations`` is only the safety backstop bounding the pass count; every
    forest-build source tried reaches the fixed point in the low hundreds.
    """
    engine = _active_engine()
    fast = None if engine is None else engine.lloyd_levels(source, size, iterations)
    if fast is not None:
        return fast
    from bisect import bisect

    lo, hi = source[0], source[-1]
    levels = [lo + (hi - lo) * index / (size - 1) for index in range(size)]
    for _ in range(iterations):
        cuts = [(levels[i] + levels[i + 1]) / 2.0 for i in range(size - 1)]
        buckets: "list[list[float]]" = [[] for _ in range(size)]
        for sample in source:
            buckets[bisect(cuts, sample)].append(sample)
        updated = [
            sum(bucket) / len(bucket) if bucket else levels[index]
            for index, bucket in enumerate(buckets)
        ]
        updated.sort()
        if updated == levels:
            break
        levels = updated
    return levels


def GROUP_SCALED_SOURCE(
    peak: float, group: int = 16, count: int = 1 << 14,
) -> "tuple[float, ...]":
    """The source the ALPHABET actually sees -- bounded by ``peak``, not by sigma.

    S6b divides every group of ``group`` weights by ``amax/peak``, so the value
    reaching the grid is ``w / amax * peak``: a Gaussian normalised by its OWN
    group maximum.  That distribution is **bounded** -- exactly one value per
    group lands on ``peak`` -- and it is not a Gaussian of any sigma.

    Modelling it as ``GAUSSIAN_SOURCE(sigma=peak/6)`` is wrong twice over.  The
    measured spread after scaling is ``peak/2.05``, not ``peak/6``; and no
    Gaussian is right at any sigma, because at ``sigma = peak/2.05`` Lloyd-Max's
    top level sits at ``1.36 x peak``, outside the grid entirely.  At the cap
    neither error matters -- every code is an anchor and the top level IS the
    peak by construction.  Below the cap the source decides WHICH codes become
    anchors, and a mis-modelled tail spends anchors on values the data never
    reaches while clipping the ones it does.  That is the whole of TESSERA-8's
    sub-cap collapse.

    Deterministic, because an alphabet that changed run to run would make
    artifacts irreproducible: a fixed LCG permutes the inverse-CDF sample so
    that groups are representative rather than sorted runs, and nothing here
    reads a seed from the environment or the clock.
    """
    engine = _active_engine()
    fast = None if engine is None else engine.group_scaled_source(peak, group, count)
    if fast is not None:
        return fast
    base = list(GAUSSIAN_SOURCE(count))
    state = 0x2545F491
    for index in range(len(base) - 1, 0, -1):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        swap = state % (index + 1)
        base[index], base[swap] = base[swap], base[index]
    out: "list[float]" = []
    for start in range(0, len(base) - group + 1, group):
        chunk = base[start : start + group]
        amax = max(abs(value) for value in chunk)
        if amax == 0.0:                         # pragma: no cover - measure zero
            continue
        out.extend(value * peak / amax for value in chunk)
    out.sort()
    return tuple(out)


def _partition_cost(
    grid: PayloadGrid, samples: "tuple[float, ...]",
    blocks: "list[tuple[int, ...]]",
    seed: "list[int] | None" = None, iterations: int = 12,
) -> "tuple[float, list[list[float]]]":
    """Expected SSE of a partition at ``c = 0``, and the routing that gives it.

    At ``c = 0`` a block reconstructs on exactly one member, so a partition is
    worth precisely what its ``anchors`` representatives are worth -- and the
    encoder sends a weight to the nearest **representative**, not to the block
    holding the nearest code.  Scoring by nearest-code flatters any partition
    whose blocks are value-contiguous, because every sample then lands in a
    block that contains something near it whether or not that block's single
    reachable value is near it.  That is the difference between a partition
    that looks balanced and one that reconstructs well.

    So: Lloyd descent under the block constraint.  Route to the nearest rep,
    re-pick each block's rep from its own members, repeat.  Both steps are
    non-increasing in SSE, so this converges, and it evaluates the quantity the
    decoder will actually pay.
    """
    from bisect import bisect

    values = grid.values
    # Lloyd runs on a deterministic stride of the source; the final routing is
    # over all of it.  Choosing between two partitions does not need 16k points.
    coarse = samples[::4] or samples
    # Lloyd is a descent, so the seed decides which optimum it finds.  A
    # mass-balanced block holds its anchor plus whatever fillers were nearest
    # it, so its mean is nowhere near its anchor -- seeding on the mean starts
    # that partition on a filler and it never recovers.  A construction that
    # knows its own anchors says so.
    reps = list(seed) if seed is not None else [
        min(block, key=lambda c: abs(values[c] - sum(values[m] for m in block) / len(block)))
        for block in blocks
    ]

    def route(source: "tuple[float, ...]") -> "list[list[float]]":
        order = sorted(range(len(reps)), key=lambda b: values[reps[b]])
        ladder = [values[reps[b]] for b in order]
        cuts = [(ladder[i] + ladder[i + 1]) / 2.0 for i in range(len(ladder) - 1)]
        out: "list[list[float]]" = [[] for _ in blocks]
        for sample in source:
            out[order[bisect(cuts, sample)]].append(sample)
        return out

    routed = route(coarse)
    for _ in range(iterations):
        moved = False
        for index, block in enumerate(blocks):
            assigned = routed[index]
            if not assigned:
                continue
            count = len(assigned)
            first = sum(assigned)
            best = min(
                block,
                key=lambda c: count * values[c] ** 2 - 2.0 * values[c] * first,
            )
            if best != reps[index]:
                reps[index], moved = best, True
        if not moved:
            break
        routed = route(coarse)

    routed = route(samples)
    total = 0.0
    for index, block in enumerate(blocks):
        assigned = routed[index]
        if not assigned:
            continue
        count = len(assigned)
        first = sum(assigned)
        second = sum(sample * sample for sample in assigned)
        total += min(
            count * values[c] ** 2 - 2.0 * values[c] * first + second for c in block
        )
    return total, routed


def _emitted_cost(
    grid: PayloadGrid, samples: "tuple[float, ...]",
    blocks: "tuple[tuple[int, ...], ...]",
) -> float:
    """SSE of a *completed* forest at ``c = 0``: exactly what a reader pays.

    A ``c = 0`` reconstruction is each ordered block's index 0 and nothing
    else, so the number that chooses between candidate partitions is measured
    on those roots -- routed nearest-root by the same midpoint rule
    ``_partition_cost`` routes by.  ``_partition_cost``'s own total is a
    *screen* over block members and may price a member ``_order_block`` goes
    on to eliminate; this prices the object ``build_forest`` returns.
    """
    from bisect import bisect

    roots = sorted(grid.values[block[0]] for block in blocks)
    cuts = [(roots[i] + roots[i + 1]) / 2.0 for i in range(len(roots) - 1)]
    return sum((sample - roots[bisect(cuts, sample)]) ** 2 for sample in samples)


def _mass_balanced_blocks(
    grid: PayloadGrid, samples: "tuple[float, ...]", anchors: int, width: int,
) -> "tuple[list[tuple[int, ...]], list[int]]":
    """``anchors`` blocks of ``width`` codes, grouped by MASS rather than count.

    The grammar needs ``anchors`` blocks of exactly ``width`` codes, because the
    completion field is a fixed ``depth`` bits wide.  It does **not** need them
    contiguous in value order -- the ALPHABET and DESCENDANT planes write the
    grouping out explicitly, so any partition is wire-expressible.

    Contiguity is only correct when the grid's codes are spread like the source.
    E4M3's 256 codes are log-spaced over ``2^-9 .. 448``, so sixteen equal-COUNT
    runs put ten of the sixteen anchors inside ``|x| < sigma/10`` -- a region
    holding about 1% of a Gaussian's mass, and a 16-level budget spending six.

    So the anchors are placed where the source is: Lloyd-Max levels for the same
    Gaussian the forest is optimised against, snapped to distinct grid codes,
    with the remaining codes filling each block out to ``width`` nearest-anchor
    first so a block stays a neighbourhood and completion bits still refine.
    """
    values = grid.values
    # The Lloyd targets are fit on the full source the forest is optimised
    # against.  A strided fit spends anchors on sampling geometry: nothing
    # ever refits these targets, so unlike _partition_cost -- whose final
    # routing is recomputed over all of the source -- there is no later step
    # that recovers the mass the stride skipped.
    targets = _lloyd_levels(samples, anchors)

    # Snap each target to a DISTINCT code, globally greedy on distance, so the
    # result does not depend on the order the targets are visited.
    pairs = sorted(
        (abs(targets[t] - values[c]), t, c)
        for t in range(anchors)
        for c in range(grid.size)
    )
    rep_of: "dict[int, int]" = {}
    taken: "set[int]" = set()
    for _, target, code in pairs:
        if target not in rep_of and code not in taken:
            rep_of[target] = code
            taken.add(code)
            if len(rep_of) == anchors:
                break

    members: "list[list[int]]" = [[rep_of[t]] for t in range(anchors)]
    ranked = {
        code: sorted((abs(values[code] - values[rep_of[t]]), t) for t in range(anchors))
        for code in range(grid.size)
        if code not in taken
    }
    # Most-contested code first: one whose nearest and second-nearest anchors
    # are far apart has the most to lose from being displaced, so it chooses
    # before the ambivalent ones.
    for code in sorted(ranked, key=lambda c: ranked[c][0][0] - ranked[c][min(1, anchors - 1)][0]):
        for _, target in ranked[code]:
            if len(members[target]) < width:
                members[target].append(code)
                break
        else:                                   # pragma: no cover - capacity is exact
            raise GrammarError(
                f"no block had room for code {code}; {anchors} x {width} "
                f"!= {grid.size} ({grid.name})"
            )
    blocks = [tuple(sorted(block, key=lambda c: (values[c], c))) for block in members]
    return blocks, [rep_of[t] for t in range(anchors)]


def _code_density(grid: PayloadGrid) -> "tuple[float, ...]":
    """Each code's source mass under a product Gaussian, in grid units.

    The scalar builder routes explicit samples to blocks and then picks the
    member nearest the routed mean.  Since ``sum_s (s - v)^2`` is minimised by
    the ``v`` nearest ``mean(s)``, that rule *is* "nearest the mass centroid" --
    so the k-dimensional generalisation needs the centroid, not the samples,
    and the density gives it in closed form with no sampling and no seed.

    The one honest difference: the scalar path weights by mass actually routed
    to the cell, this weights by density at the code.  They agree in the limit
    of a fine grid and differ slightly on a coarse one.
    """
    from math import exp

    sigma = max(abs(value) for value in grid.values) / 6.0
    out = []
    for code in range(grid.size):
        mass = 1.0
        for value in grid.vector(code):
            mass *= exp(-0.5 * (value / sigma) ** 2)
        out.append(mass)
    return tuple(out)


def _kd_bisect(
    codes: "tuple[int, ...]", grid: PayloadGrid, density: "tuple[float, ...]"
) -> "tuple[tuple[int, ...], tuple[int, ...]]":
    """Split a code set into two equal halves across its widest axis.

    A k-tuple code space has no value order to chop contiguously, so the
    scalar builder's "contiguous dyadic blocks" has to become something that
    means the same thing in k dimensions.  Splitting the widest axis at the
    median is the k-d tree construction: cells stay compact, the halves stay
    exactly equal -- which the dyadic tree requires -- and it is deterministic,
    which a k-means split with a seed would not be.  At arity 1 the widest axis
    is the only axis and the median split *is* the contiguous split, so this
    reduces to the scalar rule (``tests/test_ktuple.py`` asserts it).
    """
    vectors = {code: grid.vector(code) for code in codes}
    total = sum(density[code] for code in codes) or 1.0
    mean = [
        sum(density[c] * vectors[c][axis] for c in codes) / total
        for axis in range(grid.arity)
    ]
    spread = [
        sum(density[c] * (vectors[c][axis] - mean[axis]) ** 2 for c in codes)
        for axis in range(grid.arity)
    ]
    axis = max(range(grid.arity), key=lambda i: (spread[i], -i))
    order = tuple(sorted(codes, key=lambda c: (vectors[c][axis], vectors[c], c)))
    half = len(order) // 2
    return order[:half], order[half:]


def _representative(
    codes: "tuple[int, ...]", grid: PayloadGrid, density: "tuple[float, ...]"
) -> int:
    """The member nearest this node's mass centroid -- the scalar rule, in k-d."""
    total = sum(density[code] for code in codes) or 1.0
    centroid = [
        sum(density[c] * grid.vector(c)[axis] for c in codes) / total
        for axis in range(grid.arity)
    ]
    return min(
        codes,
        key=lambda c: (
            sum((v - m) ** 2 for v, m in zip(grid.vector(c), centroid)),
            c,
        ),
    )


def _order_block_kd(
    codes: "tuple[int, ...]", grid: PayloadGrid, density: "tuple[float, ...]",
    depth: int,
) -> "tuple[int, ...]":
    """One block into completion order, representative first, in k dimensions."""
    if depth == 0:
        return codes
    low, high = _kd_bisect(codes, grid, density)
    left = _order_block_kd(low, grid, density, depth - 1)
    right = _order_block_kd(high, grid, density, depth - 1)
    pick = _representative((left[0], right[0]), grid, density)
    return left + right if pick == left[0] else right + left


def _build_forest_tree(
    rate: int, grid: PayloadGrid, width: int, anchors: int
) -> "AnchorForest":
    """The forest for a grid whose code order IS a tree traversal.

    There is nothing to choose.  ``learn_tree_codebook`` emits leaves in tree
    order, so the contiguous dyadic block ``[k*width, (k+1)*width)`` is exactly
    the set of leaves under node ``k`` at level ``rate+1``; and it hoists each
    node's representative to its block's first slot, so index 0 is already the
    anchor.  Both of the things ``build_forest`` normally computes -- which
    codes group together, and which of them speaks for the group -- were decided
    against the real points rather than against a Gaussian stand-in.
    """
    if anchors * width != grid.size:
        raise GrammarError(
            f"rate {rate}: {anchors} anchors x {width} descendants "
            f"!= {grid.size} ({grid.name})"
        )
    return AnchorForest(
        rate=rate,
        blocks=tuple(
            tuple(range(k * width, (k + 1) * width)) for k in range(anchors)
        ),
        grid=grid,
    )


def _build_forest_kd(
    rate: int, grid: PayloadGrid, depth: int, width: int, anchors: int
) -> "AnchorForest":
    """The forest for a k-tuple grid below its rate cap.

    Recursive balanced bisection down to ``anchors`` blocks, then each block
    into completion order.  This is the scalar construction with "contiguous in
    value order" replaced by "compact under k-d bisection", which is the only
    part of it that assumed one dimension.
    """
    engine = _active_engine()
    fast = None if engine is None else engine.kd_blocks(
        grid.values, grid.arity, grid.keys, anchors, width, depth)
    if fast is not None:
        return AnchorForest(rate=rate, blocks=fast, grid=grid)
    density = _code_density(grid)
    blocks: "list[tuple[int, ...]]" = [tuple(range(grid.size))]
    while len(blocks) < anchors:
        blocks = [
            half for block in blocks for half in _kd_bisect(block, grid, density)
        ]
    ordered = [_order_block_kd(block, grid, density, depth) for block in blocks]
    # Anchor order follows the blocks' own bisection traversal, which keeps
    # neighbouring anchors adjacent -- that is what makes the stride subset
    # rule separate them.
    ordered.sort(key=lambda block: (sum(grid.keys[block[0]]), grid.keys[block[0]]))
    if width != len(ordered[0]):
        raise GrammarError(
            f"k-d bisection produced blocks of {len(ordered[0])}, need {width}"
        )
    return AnchorForest(rate=rate, blocks=tuple(ordered), grid=grid)


def _order_block(
    block: tuple[int, ...], assigned: "list[float]", depth: int,
    grid: PayloadGrid = E2M1_GRID,
) -> tuple[int, ...]:
    """Arrange one block into completion order by recursive dyadic refinement.

    The node's representative is placed first so that a ``c``-bit prefix reads
    it directly; the recursion then fills the two halves, so index ``j`` is
    reached by ``j``'s bits read most-significant-first.
    """
    if depth == 0:
        return block
    half = len(block) // 2
    low, high = block[:half], block[half:]
    split = (grid.values[low[-1]] + grid.values[high[0]]) / 2
    low_mass = [sample for sample in assigned if sample < split]
    high_mass = [sample for sample in assigned if sample >= split]
    left = _order_block(low, low_mass, depth - 1, grid)
    right = _order_block(high, high_mass, depth - 1, grid)
    # The representative of the whole node is the better of its two children's
    # representatives, and it must sit at index 0.  Swapping the halves is the
    # only reordering that achieves that while keeping the tree dyadic.
    pick = _best_representative((left[0], right[0]), assigned, grid)
    return left + right if pick == left[0] else right + left
