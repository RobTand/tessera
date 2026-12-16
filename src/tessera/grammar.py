"""The refinement grammar (doc S6), decoder-level and exact.

A root ``r0`` fixes a per-column schedule over integer rates ``R in {1,2,3}``
under an exact Bresenham quota.  Each column's base alphabet ``A_R`` has
``|A_R| = 2**(R+1)`` codes.  Stage C (completion) spends ``c <= 3 - R`` bits
per column against a stored descendant map; at ``c = 3 - R`` the descendant
sets **partition** the 16-code grid.  Stage B (release) replaces a position's
code with any of 16 at a cost of 4 bits.

Two facts this module proves rather than asserts:

* C-full costs ``R + (3 - R) = 3`` bits per column from *every* root, so
  completion equalises all roots at the joint-16 wire.
* The partition property is forced by cardinality:
  ``|A_R| * 2**(3-R) == 2**(R+1) * 2**(3-R) == 16`` for every legal ``R``.

What this module deliberately does **not** do: define the rate-1/rate-2
set-partitioning alphabet convention.  That is build item 2 and is explicitly
owed; alphabets and descendant maps are supplied as stored blobs and validated
structurally only.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import repeat
import math
from operator import index, is_
import re

from .errors import GrammarError

__all__ = [
    "NATIVE_CODE_BITS",
    "GRID_CODES",
    "LEGAL_RATES",
    "RELEASE_BITS",
    "C_FULL_BITS",
    "alphabet_size",
    "completion_capacity",
    "completion_level_counts",
    "forest_plane_bytes",
    "descendant_set_size",
    "bresenham_rate_schedule",
    "importance_rate_schedule",
    "rate_set",
    "validate_rate_schedule",
    "superblock_quota_ok",
    "require_column_groups",
    "require_scale_groups",
    "superblock_count",
    "superblock_widths",
    "release_quota",
    "release_defined_on",
    "require_release_defined",
    "bits_per_position",
    "prefix_cardinality",
    "validate_descendant_map",
    "root_from_q256",
    "q256_from_root",
    "RateSchedule",
    "WINDOW_SOURCE_GAUSSIAN",
    "WINDOW_SOURCE_STUDENT_T5",
    "WINDOW_SOURCE_LAPLACE",
    "WINDOW_SOURCE_AUTO_STUDENT_T5",
    "MAX_AUTO_WINDOW_SOURCES",
    "DEFAULT_WINDOW_SOURCE_KURTOSIS_THRESHOLD",
    "DEFAULT_STUDENT_T5_KURTOSIS_THRESHOLD",
    "validate_window_source",
    "window_source_candidates",
    "is_auto_window_source",
]

#: E2M1 is a 4-bit native code: 16 codes on the terminal grid.
NATIVE_CODE_BITS = 4
GRID_CODES = 1 << NATIVE_CODE_BITS  # 16

#: Shaped trellis rates. ``max_trellis_rate = native - 1`` (doc S15,
#: `trellis.py:112-113,182`), so the shaped body tops out at 3.
LEGAL_RATES = (1, 2, 3)

#: A released position stores a full 16-code override (doc S6).
RELEASE_BITS = 4

#: Payload bits per column at C-full, from any root.
C_FULL_BITS = 3

#: The q256 parameterisation: r0 = q256 / 256 (doc S5).
Q256_UNIT = 256


def alphabet_size(rate: int, cap: int = C_FULL_BITS) -> int:
    """``|A_R| = 2**(R+1)`` exhaustively optimised codes."""
    _check_rate(rate, cap)
    return 1 << (rate + 1)


def completion_capacity(rate: int, cap: int = C_FULL_BITS) -> int:
    """Maximum completion level ``c = cap - R`` for a column at this rate.

    ``cap`` is the payload grid's own width minus one: 3 over E2M1's 16 codes,
    7 over E4M3's 256.  It is a parameter rather than a constant because
    TESSERA-4 and TESSERA-8 are the *same* construction at two grid widths --
    ``2^(R+1) * 2^(cap-R) = 2^(cap+1)`` closes at every rate either way.
    """
    _check_rate(rate, cap)
    return cap - rate


def forest_plane_bytes(
    rates: "tuple[int, ...]", cap: int = C_FULL_BITS
) -> "tuple[int, int]":
    """``(ALPHABET, DESCENDANT)`` bytes a TCQ body's forest costs on the wire.

    ``unit_codec._forest_planes`` concatenates one alphabet and one
    descendant block per *distinct* rate in the schedule, so the two plane
    lengths are ``sum 2^(R+1)`` and ``sum 2^(R+1) * 2^(cap-R)`` -- the second
    being ``2^(cap+1)`` per distinct rate, whatever the rate is.  Both are a
    function of ``(rates, cap)`` alone, which is the point: the forest's
    *contents* are an exhaustive search, but its *size* is arithmetic, and an
    accountant that skipped it because the contents are not derivable was
    charging a TCQ unit less than the wire does.  Measured: exactly the gap
    between :func:`tessera.control.unit_wire_bits` and
    ``encode_linear(...).exact_bytes`` on every TCQ rung tested -- 512 B at the
    E2M1x2 coset cap, 20-44 B on arity-1 E2M1.

    A window body has no forest and is not priced here: its table is the
    ALPHABET plane and ``terminal_rate`` already charges it.
    """
    present = sorted(set(int(rate) for rate in rates))
    alphabet = sum(alphabet_size(rate, cap) for rate in present)
    descendant = sum(
        alphabet_size(rate, cap) << completion_capacity(rate, cap) for rate in present
    )
    return alphabet, descendant


def _is_exact_int_seq(seq) -> bool:
    """True when ``seq`` is a ``tuple`` or ``list`` of exact ``int`` values."""
    return (type(seq) is tuple or type(seq) is list) and all(
        map(is_, map(type, seq), repeat(int))
    )


def completion_widths(
    rates: "tuple[int, ...]", cap: int = C_FULL_BITS, limit: "int | None" = None,
    memo: "dict | None" = None,
) -> "tuple[int, ...]":
    """Bits the COMPLETION plane spends per column at an encoded depth.

    ``completion_capacity`` is a *ceiling* -- what the rate leaves room for.
    The encoder spends ``min(limit, capacity)`` (``encode_unit``), so these are
    two different numbers whenever the unit was encoded shallower than its rate
    allows, and the plane must be sized by the one that was actually written.
    ``limit=None`` means "as deep as each rate allows" and reproduces the
    ceiling exactly, which is why every full-depth artifact is unaffected.
    """
    if memo is not None:
        table = memo.get("__completion_widths")
        if table is not None:
            key = (cap, limit, _rates_signature(rates))
            stored = table.get(key)
            if stored is not None and stored[1] == rates:
                return stored[0]
    if _is_exact_int_seq(rates) and type(cap) is int and (limit is None or type(limit) is int):
        try:
            by_rate = {rate: completion_capacity(rate, cap) for rate in set(rates)}
        except GrammarError:
            tuple(completion_capacity(rate, cap) for rate in rates)
            raise  # pragma: no cover - unreachable; re-raises first offending rate
        if limit is not None and limit < 0:
            raise GrammarError(f"completion limit {limit} is negative")
        if not rates:
            result: "tuple[int, ...]" = ()
        elif len(by_rate) == 1:
            c = next(iter(by_rate.values()))
            result = (c if limit is None else min(limit, c),) * len(rates)
        else:
            mapped = by_rate if limit is None else {r: min(limit, c) for r, c in by_rate.items()}
            result = tuple(map(mapped.__getitem__, rates))
    else:
        caps = tuple(completion_capacity(rate, cap) for rate in rates)
        if limit is not None and limit < 0:
            raise GrammarError(f"completion limit {limit} is negative")
        result = caps if limit is None else tuple(min(limit, c) for c in caps)
    if memo is not None:
        table = memo.setdefault("__completion_widths", {})
        table[(cap, limit, _rates_signature(rates))] = (result, rates)
    return result


def completion_limit_from_elements(
    elements: int, rates: "tuple[int, ...]", steps: int, cap: int = C_FULL_BITS,
    memo: "dict | None" = None,
) -> "int | None":
    """Recover the depth a unit was written at from its declared plane size.

    The COMPLETION plane's element count is already on the wire -- the terminal
    records one per plane -- and ``sum(min(limit, cap - R))`` is monotone in
    ``limit``, so the depth is recoverable without a new schema field.  A reader
    that instead assumed the ceiling would mis-slice every shallow unit.
    """
    table = None
    if memo is not None:
        table = memo.get("__completion_limit")
        if table is not None:
            key = (elements, steps, cap, _rates_signature(rates))
            stored = table.get(key)
            if stored is not None and stored[1] == rates:
                return stored[0]
    if _is_exact_int_seq(rates) and type(cap) is int:
        counts = Counter(rates)
        try:
            cap_counts = tuple((completion_capacity(r, cap), cnt) for r, cnt in counts.items())
        except GrammarError:
            [completion_capacity(rate, cap) for rate in rates]
            raise  # pragma: no cover - unreachable; re-raises first offending rate
        ceiling = max((c for c, _ in cap_counts), default=0)
        if steps <= 0 or not cap_counts:
            return None if elements == 0 else _unrecoverable(elements, steps)
        for limit in range(ceiling + 1):
            if sum(min(limit, c) * cnt for c, cnt in cap_counts) * steps == elements:
                result = None if limit == ceiling else limit
                if memo is not None:
                    table = memo.setdefault("__completion_limit", {})
                    table[(elements, steps, cap, _rates_signature(rates))] = (result, rates)
                return result
        return _unrecoverable(elements, steps)
    caps = [completion_capacity(rate, cap) for rate in rates]
    ceiling = max(caps, default=0)
    if steps <= 0 or not caps:
        return None if elements == 0 else _unrecoverable(elements, steps)
    for limit in range(ceiling + 1):
        if sum(min(limit, c) for c in caps) * steps == elements:
            result = None if limit == ceiling else limit
            if memo is not None:
                table = memo.setdefault("__completion_limit", {})
                table[(elements, steps, cap, _rates_signature(rates))] = (result, rates)
            return result
    return _unrecoverable(elements, steps)


def completion_level_counts(
    widths: "tuple[int, ...]", steps: int
) -> "tuple[int, ...]":
    """Per-level element counts of a level-major COMPLETION plane (minor 7).

    Level ``l`` holds one bit -- bit ``l`` of the position's completion word,
    counted from the most significant -- for every column whose width reaches
    ``l``, at every trellis step.  The running prefix sum through level ``l``
    is therefore ``sum(min(l, c_j)) * steps``: exactly the count
    :func:`completion_limit_from_elements` already inverts, which is what lets
    a terminal cut at a level boundary declare its depth with no new field.
    A plane written at depth 0 has no levels and declares no granules.
    """
    if steps < 0:
        raise GrammarError(f"negative step count: {steps}")
    if _is_exact_int_seq(widths) and type(steps) is int:
        if not widths:
            return ()
        counts = Counter(widths)
        if min(counts) < 0:
            raise GrammarError(f"negative completion width in {widths}")
        depth = max(counts)
        return tuple(
            steps * sum(cnt for w, cnt in counts.items() if w >= level)
            for level in range(1, depth + 1)
        )
    if any(width < 0 for width in widths):
        raise GrammarError(f"negative completion width in {widths}")
    depth = max(widths, default=0)
    return tuple(
        steps * sum(1 for width in widths if width >= level)
        for level in range(1, depth + 1)
    )


def _unrecoverable(elements: int, steps: int):
    raise GrammarError(
        f"COMPLETION declares {elements} elements over {steps} steps, which no "
        f"completion depth over this rate schedule produces. The plane, the "
        f"terminal and the rate schedule disagree; refusing to guess a depth "
        f"and mis-slice the plane."
    )


def descendant_set_size(completion: int) -> int:
    """``|D(a)| = 2**c`` -- the per-position reachable set after completion."""
    if completion < 0:
        raise GrammarError(f"negative completion level: {completion}")
    return 1 << completion


#: ``range`` membership keeps the *original* domain semantics exactly --
#: equality against each integer, so an integral-valued float is accepted and
#: a fractional one refused -- while being O(1) for real ints instead of the
#: linear tuple scan that was 0.57 s of a 5 s wire profile.  It is derived from
#: ``LEGAL_RATES`` and only used when the tuple is the contiguous range; the
#: tuple itself stays the fallback, and the refusal message still formats the
#: tuple.
_LEGAL_RANGE = None
if LEGAL_RATES and tuple(range(LEGAL_RATES[0], LEGAL_RATES[-1] + 1)) == LEGAL_RATES:
    _LEGAL_RANGE = range(LEGAL_RATES[0], LEGAL_RATES[-1] + 1)


def _rates_signature(rates: "tuple[int, ...]") -> tuple:
    """A cheap, exact-checkable key for a rate schedule.

    ``hash`` of a 4,096-int tuple is O(columns), so it is computed once per
    lookup and the stored schedule is compared in full on a hit: a digest
    collision cannot make two different schedules share a memo entry.
    """
    return (len(rates), hash(rates))


def _check_rate(rate: int, cap: "int | None" = C_FULL_BITS) -> None:
    """Bound a rate.  ``cap=None`` defers the *upper* bound, deliberately.

    The upper bound is a property of the payload grid (``rate_cap =
    payload_bits - 1``), and one caller legitimately does not have the grid
    yet: the manifest parser.  A grid is committed in ``encoder_profile_id``
    and recovered *after* the manifest validates, so requiring a cap there
    would mean either inventing one (silently refusing every rung above 3) or
    duplicating the grid's cap as a second wire field that could disagree with
    it.  Deferring is not dropping: ``AnchorForest.__post_init__`` applies the
    real cap the moment the grid is resolved, and it does so before any code is
    decoded, so nothing reaches a weight on an unbounded rate.
    """
    if rate < 1:
        raise GrammarError(f"rate {rate} is below the shaped domain (min 1)")
    if cap is None:
        return
    if cap == C_FULL_BITS:
        legal = (rate in _LEGAL_RANGE) if _LEGAL_RANGE is not None \
            else (rate in LEGAL_RATES)
        domain = LEGAL_RATES
    else:
        legal = rate in range(1, cap + 1)
        domain = tuple(range(1, cap + 1))
    if not legal:
        raise GrammarError(
            f"rate {rate} outside the shaped domain {domain} "
            "(max_trellis_rate = native - 1)"
        )


def root_from_q256(q256: int) -> Fraction:
    """Root rate ``r0`` for a q256 parameter."""
    if q256 <= 0:
        raise GrammarError(f"q256 must be positive: {q256}")
    return Fraction(q256, Q256_UNIT)


def q256_from_root(root: Fraction) -> int:
    """Inverse of :func:`root_from_q256`; raises if not an integral q256.

    The domain is the same one ``root_from_q256`` accepts.  It was not: this
    direction mapped a zero root to ``0``, which the other direction rejects,
    so the round trip broke at exactly the value a mis-derived root lands on.
    """
    scaled = root * Q256_UNIT
    if scaled.denominator != 1:
        raise GrammarError(f"root {root} does not land on an integral q256")
    if scaled <= 0:
        raise GrammarError(f"root {root} is not positive: q256 must be positive")
    return int(scaled)


@dataclass(frozen=True)
class RateSchedule:
    """A per-column rate assignment realising a root exactly.

    ``cap=None`` defers the upper bound to whoever resolves the payload grid,
    the same deferral ``_check_rate`` documents.  A manifest holds a schedule
    it cannot yet bound -- its grid is committed in ``encoder_profile_id`` and
    resolved after validation -- so a schedule built at the E2M1 cap could not
    describe a real E4M3 unit at all.
    """

    rates: tuple[int, ...]
    root: Fraction
    cap: "int | None" = C_FULL_BITS

    @property
    def total_body_bits_per_row(self) -> int:
        """Body bits contributed by one row across all columns."""
        return sum(self.rates)

    def __post_init__(self) -> None:
        validate_rate_schedule(self.rates, self.root, self.cap)


@lru_cache(maxsize=512)
def _bresenham_sequence(lower: int, upper: int, n_upper: int, n_columns: int) -> tuple[int, ...]:
    """Cached pure-integer Bresenham sequence; validation stays live in callers."""
    if n_upper == 0:
        return (lower,) * n_columns
    schedule = []
    accumulator = 0
    for _ in range(n_columns):
        accumulator += n_upper
        if accumulator >= n_columns:
            accumulator -= n_columns
            schedule.append(upper)
        else:
            schedule.append(lower)
    return tuple(schedule)


def bresenham_rate_schedule(
    root: Fraction, n_columns: int, cap: "int | None" = C_FULL_BITS
) -> tuple[int, ...]:
    """Canonical exact quota for ``root`` over ``n_columns`` columns.

    The schedule mixes only the two rates bracketing the root, and the count at
    the upper rate is exactly ``n_columns * (root - floor(root))`` -- which must
    be an integer, or the root is not realisable at this column count.
    Placement is Bresenham (evenly distributed, deterministic).

    Importance-placed arrangements are also legal provided every complete
    superblock keeps the quota (doc S6); see :func:`superblock_quota_ok`.

    ``cap`` is the family's rate cap -- ``payload_bits - 1``.  It defaults to
    ``C_FULL_BITS`` because that is TESSERA-4's, and every artifact built
    before families existed was TESSERA-4.  It is a real parameter, not a
    formality: a root above 3 is *ordinary* on E4M3 (cap 7) and on any k=2
    grid (cap 7), and defaulting it silently refused every rung those families
    exist to reach.
    """
    if n_columns <= 0:
        raise GrammarError(f"n_columns must be positive: {n_columns}")

    lower = int(root) if root.denominator == 1 else root.numerator // root.denominator
    upper = lower if root.denominator == 1 else lower + 1
    _check_rate(lower, cap)
    if upper != lower:
        _check_rate(upper, cap)

    exact_upper_count = (root - lower) * n_columns
    if exact_upper_count.denominator != 1:
        raise GrammarError(
            f"root {root} is not realisable over {n_columns} columns: "
            f"it needs {exact_upper_count} columns at rate {upper}"
        )
    n_upper = int(exact_upper_count)

    # Bresenham: column i takes the upper rate when the accumulated ideal count
    # crosses an integer boundary. Deterministic and evenly spread.
    if type(lower) is int and type(upper) is int and type(n_upper) is int and type(n_columns) is int:
        return _bresenham_sequence(lower, upper, n_upper, n_columns)
    schedule = []
    accumulator = 0
    for _ in range(n_columns):
        accumulator += n_upper
        if accumulator >= n_columns:
            accumulator -= n_columns
            schedule.append(upper)
        else:
            schedule.append(lower)
    return tuple(schedule)


def importance_rate_schedule(
    root: Fraction,
    scores: Sequence[float],
    cap: "int | None" = C_FULL_BITS,
    *,
    superblock_columns: int = Q256_UNIT,
) -> tuple[int, ...]:
    """Importance-placed exact quota for ``root`` over ``len(scores)`` columns.

    Mixes the exact same two adjacent rates ``(lower, lower + 1)`` and exact
    same per-rate counts as :func:`bresenham_rate_schedule`, assigning the
    ``lower + 1`` slots to the highest-scoring columns within each superblock
    so every complete superblock preserves :func:`superblock_quota_ok` (doc S6)
    and ``Counter(rates)`` equals Bresenham identically.  Ties break
    deterministically by ascending column index.
    """
    n_columns = len(scores)
    if n_columns <= 0:
        raise GrammarError(f"n_columns must be positive: {n_columns}")
    if superblock_columns <= 0:
        raise GrammarError(f"superblock_columns must be positive: {superblock_columns}")

    lower = int(root) if root.denominator == 1 else root.numerator // root.denominator
    upper = lower if root.denominator == 1 else lower + 1
    _check_rate(lower, cap)
    if upper != lower:
        _check_rate(upper, cap)

    exact_upper_count = (root - lower) * n_columns
    if exact_upper_count.denominator != 1:
        raise GrammarError(
            f"root {root} is not realisable over {n_columns} columns: "
            f"it needs {exact_upper_count} columns at rate {upper}"
        )
    n_upper = int(exact_upper_count)
    if n_upper == 0:
        return (lower,) * n_columns

    vals = [float(s) for s in scores]
    if not all(math.isfinite(v) for v in vals):
        raise GrammarError("column importance scores must be finite")

    n_complete = n_columns // superblock_columns
    remainder = n_columns - n_complete * superblock_columns
    k_sb = 0
    if n_complete > 0:
        per_sb = (root - lower) * superblock_columns
        if per_sb.denominator != 1:
            raise GrammarError(
                f"root {root} does not yield an integral quota over "
                f"{superblock_columns} columns"
            )
        k_sb = int(per_sb)

    schedule = [lower] * n_columns
    for sb in range(n_complete):
        start = sb * superblock_columns
        stop = start + superblock_columns
        order = sorted(range(start, stop), key=lambda col: (-vals[col], col))
        for col in order[:k_sb]:
            schedule[col] = upper
    if remainder > 0:
        start = n_complete * superblock_columns
        k_tail = n_upper - n_complete * k_sb
        order = sorted(range(start, n_columns), key=lambda col: (-vals[col], col))
        for col in order[:k_tail]:
            schedule[col] = upper
    return tuple(schedule)


def rate_set(root: Fraction, cap: "int | None" = C_FULL_BITS) -> tuple[int, ...]:
    """The distinct rates :func:`bresenham_rate_schedule` emits for ``root``.

    Ascending, and independent of the column count: a schedule mixes only the
    two rates bracketing the root, and both appear whenever the root is not an
    integer (the fractional part is in ``(0, 1)``, so neither count can be
    zero at any column count the root is realisable over).  An integral root
    is one rate for every column.

    It exists because the rate axis is a PLAN-TIME fact and the column count
    is not.  A gate that must answer "can this lane read a unit at this rung?"
    is asked before the checkpoint's shapes are read -- and a lane whose
    kernel reads a fixed set of column widths (``kernel_window_gemv.
    SUPPORTED_RATES``) is a constraint on exactly this set.  Deriving it here
    rather than in the gate keeps one authority: ``tests/test_rate_set.py``
    checks it against ``bresenham_rate_schedule`` itself over every root the
    schedule realises.
    """
    lower = root.numerator // root.denominator
    _check_rate(lower, cap)
    if root.denominator == 1:
        return (lower,)
    _check_rate(lower + 1, cap)
    return (lower, lower + 1)


def validate_rate_schedule(
    rates: tuple[int, ...], root: Fraction, cap: "int | None" = C_FULL_BITS,
    memo: "dict | None" = None,
) -> None:
    """Raise unless every rate is legal for ``cap`` and the quota is exact.

    ``memo`` is an optional **caller-owned** dict: same ``(rates, root, cap)``
    means the same verdict, so a loader that sees one geometry on every expert
    of a layer pays this walk once.  Only the success path is remembered; a
    refusal is re-derived (and re-raised) every time it is met.
    """
    if not rates:
        raise GrammarError("empty rate schedule")
    if memo is not None:
        table = memo.get("__schedule_ok")
        if table is not None:
            key = (root, cap, _rates_signature(rates))
            stored = table.get(key)
            if stored is not None and stored[0] == rates:
                return
    if _is_exact_int_seq(rates) and (cap is None or type(cap) is int):
        try:
            for rate in set(rates):
                _check_rate(rate, cap)
        except GrammarError:
            for rate in rates:
                _check_rate(rate, cap)
            raise  # pragma: no cover - unreachable; re-raises first offending rate
    else:
        for rate in rates:
            _check_rate(rate, cap)
    total = sum(rates)
    exact = root * len(rates)
    if exact.denominator != 1 or total != int(exact):
        raise GrammarError(
            f"inexact quota: schedule sums to {total} bits, "
            f"root {root} over {len(rates)} columns requires {exact}"
        )
    if memo is not None:
        table = memo.setdefault("__schedule_ok", {})
        table[(root, cap, _rates_signature(rates))] = (rates,)


def vocab_parallel_rows(rows: int, tp_size: int, *, padding: int = 64) -> int:
    """Return the rows per rank after vocabulary padding and TP division."""
    rows, tp_size, padding = int(rows), int(tp_size), int(padding)
    if rows <= 0 or tp_size <= 0 or padding <= 0:
        raise ValueError("invalid vocab-parallel geometry")
    padded = -(-rows // padding) * padding
    return -(-padded // tp_size)


def require_span_rates(rates, span: int) -> None:
    """Refuse a rate numpy would cut to an integer (#2666), and a zero-rate
    column at ``span > 1`` (#2663).

    ``field_widths(0, span)`` still spends a label bit on every non-first
    position, while a zero-rate column is read as storing nothing; the reader
    would then decode every later column from the wrong bit offset.  The
    writer and the reader both call this, so the two cannot disagree.  One
    pass, so a one-shot iterable is checked whole.
    """
    values = rates if _is_exact_int_seq(rates) else tuple(map(_body_rate, rates))
    if span > 1 and 0 in values:
        raise GrammarError(
            f"zero-rate column at span {span} in rates {tuple(values)}: a span above 1 stores label bits for it"
        )


def _body_rate(rate) -> int:
    """``rate`` as an ``int``.  ``operator.index``, not the type's ``__index__``
    attribute: a tensor or an array has the attribute whatever its dtype."""
    if type(rate) is bool or str(getattr(rate, "dtype", "")) in ("bool", "torch.bool"):
        raise TypeError(f"a BODY rate is an integer, not a bool: {rate!r}")
    try:
        return index(rate)
    except TypeError:
        raise TypeError(f"a BODY rate is an integer, not {rate!r}") from None


def require_column_groups(cols: int, half: int) -> None:
    """``cols`` must be a whole number of ``half``-sized scale groups.

    The block scale plane is ``[cols // half, rows]``, so the remainder has no
    group of its own: a GEMV walking ``cols // half`` groups never reaches
    those columns, and the GEMM, which indexes by ``k // half``, reaches one
    group past the plane.  Neither raises on its own.

    This lives here, not beside the kernel that first needed it, because it is
    a fact about the **wire** and every stage that touches the wire owes it:
    the writer (``unit_artifact.build_unit_artifact``), the reader
    (``unit_artifact.parse_unit_artifact``), the materialiser
    (``decode.materialize_nvfp4``) and the kernel lane all refuse the same
    widths with the same words, because there is one rule and one place it is
    written (RobTand/tessera#56).  The reader was added last
    (RobTand/tessera#260, auditing the sibling S6b rule): bytes already on disk
    are byte-self-consistent, so the writer's gate cannot be the only one, and
    without it a nonconforming producer's artifact reconstructed to weights
    whose halves straddle two output rows.

    A ``CHANNEL`` plane is exempt by construction, not by tolerance: its scale
    is one word per output row and there is no column group to be whole, so
    the caller checks the plane kind before calling this.
    """
    if half <= 0 or cols % half:
        raise GrammarError(
            f"{cols} columns is not a whole number of {half}-groups; the scale "
            "plane has no group for the remainder, so the last "
            f"{cols % half if half > 0 else cols} columns would leave the dot "
            "product (GEMV) or index one group past the plane (GEMM)"
        )


def require_scale_groups(cols: int, group: int) -> None:
    """``cols`` must be a whole number of ``group``-weight S6b scale groups.

    Strictly stronger than ``require_column_groups`` and about a different
    fact.  That rule is arithmetic on the plane: a remainder has no group, so
    a walk misses columns or indexes past the plane.  This one is about what
    an S6b group *means*.  A group's two halves share one E8M0 base with
    ``d <= 1`` -- one octave -- so a group that begins in one output row and
    ends in the next asks two unrelated magnitudes to lie within an octave of
    each other, which nothing makes true (RobTand/tessera#57).  Nor is there a
    weaker reading available: at ``cols % group == half`` a row holds an odd
    number of halves and the leftover half has no within-row partner, so the
    width cannot be tiled per row at all, and ``slicing._block_straddles_rows``
    refuses every cut of such a unit including the identity slice.

    Only an ``S6B`` plane owes this.  A ``LUT`` plane's group *is* the
    16-column half, with no shared exponent to couple anything, and a
    ``CHANNEL`` plane has no column structure at all -- so the caller checks
    the plane kind before calling this, exactly as it does for the sibling.

    It lives here for the same reason the sibling does: every stage that
    touches the wire owes it, and a sentence stated in four places is four
    rules that will drift.  The encoder (``encode._pack_scales`` and
    ``encode._refit_scales``), the writer (``unit_artifact.
    build_unit_artifact``) and the reader (``unit_artifact.
    parse_unit_artifact``, once for both bodies) all raise from here.

    The encoder's two copies -- character for character the same sentence --
    were the whole of the rule until RobTand/tessera#260.  An ``EncodedUnit``
    need not come from ``encode_unit``: a parse, a slice or a hand restriction
    produces one too.  So an off-group S6b unit reached the writer, which
    enforced only the weaker rule, and was written, parsed and decoded.  The
    reader's refusal is a tightening and not a schema change -- it can only
    refuse an artifact no Tessera encoder produced, because the encoder has
    always refused the width.
    """
    if group <= 0 or cols % group:
        raise GrammarError(
            f"{cols} columns is not a whole number of {group}-weight scale "
            "groups; a group's two halves share one base exponent within one "
            "octave, so a group spanning two output rows would couple "
            "unrelated magnitudes"
        )


def superblock_count(n_columns: int, superblock_columns: int) -> int:
    """How many superblocks a unit of ``n_columns`` columns has.

    A **ceiling**, and it is the only answer: ``block_of = column //
    superblock_columns`` maps the trailing partial columns to a block index of
    their own, so a floor names fewer blocks than the position map produces.
    ``superblock_quota_ok`` already declares that trailing partial superblock
    legal (it constrains only *complete* ones), and ``layout.build_planes``
    already gives it a granule.  Everything that partitions a unit by
    superblock -- the plane granules, the release quota, the restart table --
    counts them here, so no two of them can ever disagree about how many
    there are.

    ``max(1, ...)`` covers the shard case ``n_columns < superblock_columns``,
    where the ceiling is 1 anyway; it survives only so a zero-column argument
    cannot silently produce an empty partition.
    """
    if superblock_columns <= 0:
        raise GrammarError(f"superblock_columns must be positive: {superblock_columns}")
    return max(1, -(-n_columns // superblock_columns))


def superblock_widths(n_columns: int, superblock_columns: int) -> tuple[int, ...]:
    """How many columns each superblock actually holds.

    The companion to :func:`superblock_count`: the count says how many
    granules the partition has, this says how big each one is.  They are one
    fact, so they live together -- a caller that ceilings the count and then
    assumes every granule is ``superblock_columns`` wide has re-floored the
    partition by another route.

    Every superblock spans the same rows, so a superblock's *width* is the
    only thing that varies across the partition: its share of any per-position
    quantity -- positions, release slots -- is its share of the columns.
    """
    if n_columns <= 0:
        raise GrammarError(f"n_columns must be positive: {n_columns}")
    blocks = superblock_count(n_columns, superblock_columns)
    return tuple(
        min(superblock_columns, n_columns - index * superblock_columns)
        for index in range(blocks)
    )


def release_quota(
    total: int, n_columns: int, superblock_columns: int
) -> tuple[int, ...]:
    """Per-superblock release counts: ``total`` at a uniform release density.

    A release is a per-*position* object, and a superblock's positions are
    ``rows * width`` -- the rows are common to every superblock, so the exact
    share of a superblock is ``total * width / n_columns``.  That exact share
    is the objective; this returns the integer vector nearest to it that still
    sums to ``total``, which is the largest-remainder award: floor every share,
    then hand the leftover to the largest fractional parts, lowest superblock
    index first.  No superblock is more than one release from its own exact
    share, which is the width-proportional reading of the promise the equal
    count spread used to make against every *other* superblock.

    Why width-proportional and not equal-count.  ``layout._superblock_counts``
    already argues this for BODY and COMPLETION -- "a granule's count has to be
    the bits that granule's columns actually carry" -- and RELEASE is the same
    partition.  Equal-count is that argument's special case, correct exactly
    when every superblock is complete, and on a trailing partial one it asks a
    narrow block for a release *density* up to ``superblock_columns`` times the
    rest of the unit.  It can therefore ask for more releases than the block
    has positions: on a 64x257 unit an equal-count quota overran at a total of
    130 of 16448 positions, capping the whole unit at 0.79% released.  Under
    this quota that overrun cannot happen at all: ``total <= positions``
    implies ``count <= rows * width`` for every superblock, because
    ``floor(total * width / n_columns) <= rows * width`` with equality only
    when ``total == positions``, where the leftover is zero.

    Why largest-remainder and not a cumulative-floor Bresenham.  Both are
    exact and both are width-proportional; they differ in *which* blocks take
    the leftover, and only one of them reduces to the spread already on the
    wire.  At equal widths every share is ``total / blocks`` and every
    fractional part is equal, so the tie-break awards the leftover to the
    lowest indices -- the ``divmod`` front-loading this replaced, element for
    element.  A cumulative-floor Bresenham back-loads instead (at 3 blocks and
    a remainder of 2 it awards blocks 1 and 2, not 0 and 1), which would have
    moved the released set of every unit whose column count *is* a whole
    number of superblocks -- a wire change with no reason behind it.
    """
    if total < 0:
        raise GrammarError(f"release total must not be negative: {total}")
    widths = superblock_widths(n_columns, superblock_columns)
    counts = [total * width // n_columns for width in widths]
    leftover = total - sum(counts)
    fractions = [total * width % n_columns for width in widths]
    order = sorted(range(len(widths)), key=lambda index: (-fractions[index], index))
    for index in order[:leftover]:
        counts[index] += 1
    return tuple(counts)


def release_defined_on(grid: "PayloadGrid") -> bool:
    """Whether a release can name a code on ``grid`` at all.

    A release replaces one position's code with **any** code of the grid, and
    the RELEASE plane stores that code in ``RELEASE_BITS`` bits whatever the
    grid (doc S6; the normative element width in doc S3 is this same
    constant).  So release is defined exactly where the grid's code space fits
    that width: ``grid.size <= 2**RELEASE_BITS``.

    Derived from ``RELEASE_BITS``, never from a roster of grid names -- the day
    the plane widens, this predicate is the one thing that moves, and a roster
    would still name E2M1 (rule 3).  Widening it is a wire change, not an
    encoder one.
    """
    return grid.size <= (1 << RELEASE_BITS)


def require_release_defined(grid: "PayloadGrid") -> None:
    """Check that RELEASE can name every code for an individual position."""
    if grid.arity > 1:
        raise GrammarError(
            f"release is not defined at arity > 1: grid {grid.name} has {grid.size} tuple codes. "
            f"Each {RELEASE_BITS}-bit RELEASE code replaces one position."
        )
    if release_defined_on(grid):
        return
    raise GrammarError(
        f"release is not defined over grid {grid.name}: the RELEASE plane "
        f"stores {RELEASE_BITS} bits per released position and the grid has "
        f"{grid.size} codes, so an override cannot name most of them. "
        f"Release is a {1 << RELEASE_BITS}-code grid's dial."
    )


def require_release_counts(counts: tuple[int, ...], rows: int, cols: int, superblock: int) -> None:
    widths = superblock_widths(cols, superblock)
    if len(counts) != len(widths):
        raise GrammarError(f"{len(counts)} release counts for {len(widths)} superblocks")
    for index, (count, width) in enumerate(zip(counts, widths)):
        if count > rows * width:
            raise GrammarError(f"superblock {index} releases {count} of {rows * width} positions")


def superblock_quota_ok(
    rates: tuple[int, ...], superblock_columns: int, root: Fraction
) -> bool:
    """True iff every *complete* superblock keeps the quota (doc S6).

    A trailing partial superblock is not required to keep it; only complete
    superblocks are constrained, which is what makes importance placement legal.

    Read the boundary case literally: a unit narrower than one superblock has
    no complete superblock, so this returns True for **any** schedule over it.
    That is the semantic, not a hole, and the caller is not left unguarded by
    it: ``Manifest.__post_init__`` runs ``validate_rate_schedule`` -- the
    whole-unit quota, which is exact at every width -- a few lines above the
    call (``manifest.py``: ``validate_rate_schedule``, then the ``window_bits``
    check, then this).
    """
    if superblock_columns <= 0:
        raise GrammarError(f"superblock_columns must be positive: {superblock_columns}")
    per_superblock = root * superblock_columns
    if per_superblock.denominator != 1:
        raise GrammarError(
            f"root {root} does not yield an integral quota over "
            f"{superblock_columns} columns"
        )
    target = int(per_superblock)
    n_complete = len(rates) // superblock_columns
    for index in range(n_complete):
        block = rates[index * superblock_columns : (index + 1) * superblock_columns]
        if sum(block) != target:
            return False
    return True


def bits_per_position(
    rate: int, completion: int, released: bool = False, cap: int = C_FULL_BITS
) -> int:
    """Payload bits for one position: ``R + c`` plus 4 if released.

    Release-everywhere costs ``3 + 4 = 7`` bits per column, which is never
    byte-competitive with scalar 4.5 -- so scalar rate-4 is not a Tessera
    endpoint (doc S6).
    """
    _check_rate(rate, cap)
    if not 0 <= completion <= completion_capacity(rate, cap):
        raise GrammarError(
            f"completion {completion} exceeds capacity "
            f"{completion_capacity(rate, cap)} at rate {rate} (cap {cap})"
        )
    return rate + completion + (RELEASE_BITS if released else 0)


def prefix_cardinality(
    rate: int, completion: int, cap: int = C_FULL_BITS
) -> int:
    """Per-position reachable-set size after ``completion`` bits.

    Nesting: this is ``2**c`` at every prefix, and reaches the full 16-code
    grid jointly (not per position) exactly at ``c = 3 - R``.
    """
    _check_rate(rate, cap)
    if not 0 <= completion <= completion_capacity(rate, cap):
        raise GrammarError(
            f"completion {completion} exceeds capacity "
            f"{completion_capacity(rate, cap)} at rate {rate} (cap {cap})"
        )
    return descendant_set_size(completion)


def validate_descendant_map(
    rate: int,
    completion: int,
    descendant_map: dict[int, tuple[int, ...]],
    cap: int = C_FULL_BITS,
) -> None:
    """Validate a stored descendant map structurally (doc S6).

    Checks, in order: the map is keyed by exactly the alphabet's anchors; every
    descendant set has size ``2**c``; every descendant is a legal grid code;
    and, at ``c = cap - R`` only, the descendant sets **partition** the grid --
    every code is a descendant of exactly one anchor.

    ``cap`` is the payload grid's width minus one, the same parameter
    ``completion_capacity`` takes: 3 over E2M1's 16 codes, 7 over E4M3's 256.
    The grid's size is **derived** from it rather than passed alongside it --
    ``2^(R+1) * 2^(cap-R) == 2^(cap+1)`` is the cardinality identity this
    module proves, so a second parameter could only disagree with the first.
    Hardcoding cap 3 and 16 codes here refused every legal rate of TESSERA-8.

    The alphabet's *content* is not validated: the rate-1/rate-2
    set-partitioning convention is build item 2 and is not defined here.
    """
    _check_rate(rate, cap)
    capacity = completion_capacity(rate, cap)
    grid_codes = 1 << (cap + 1)
    if not 0 <= completion <= capacity:
        raise GrammarError(
            f"completion {completion} exceeds capacity {capacity} at rate {rate}"
        )

    expected_anchors = alphabet_size(rate, cap)
    if len(descendant_map) != expected_anchors:
        raise GrammarError(
            f"descendant map has {len(descendant_map)} anchors, "
            f"rate {rate} requires {expected_anchors}"
        )
    if set(descendant_map) != set(range(expected_anchors)):
        raise GrammarError("descendant map anchors must be exactly 0..|A_R|-1")

    expected_size = descendant_set_size(completion)
    seen: dict[int, int] = {}
    for anchor, descendants in sorted(descendant_map.items()):
        if len(descendants) != expected_size:
            raise GrammarError(
                f"anchor {anchor}: |D(a)| = {len(descendants)}, expected "
                f"{expected_size} at completion {completion}"
            )
        if len(set(descendants)) != len(descendants):
            raise GrammarError(f"anchor {anchor}: duplicate descendants")
        for code in descendants:
            if not 0 <= code < grid_codes:
                raise GrammarError(
                    f"anchor {anchor}: code {code} off the "
                    f"{grid_codes}-code grid"
                )
            if code in seen:
                raise GrammarError(
                    f"code {code} is a descendant of both anchor {seen[code]} "
                    f"and anchor {anchor}: descendant sets must be disjoint"
                )
            seen[code] = anchor

    if completion == capacity and len(seen) != grid_codes:
        raise GrammarError(
            f"at c = cap - R = {capacity} the descendant sets must partition "
            f"the {grid_codes}-code grid; they cover {len(seen)}"
        )


#: The ALPHABET plane carries the selected table, and ``ReachParams.window_source``
#: names a non-Gaussian one (schema minor 11).  Only the encoder reads an auto policy.
WINDOW_SOURCE_GAUSSIAN = "gaussian"
WINDOW_SOURCE_STUDENT_T5 = "student_t5"
WINDOW_SOURCE_LAPLACE = "laplace"
WINDOW_SOURCE_AUTO_STUDENT_T5 = "auto_student_t5"
MAX_AUTO_WINDOW_SOURCES = 8
_WINDOW_SOURCES = (WINDOW_SOURCE_GAUSSIAN, WINDOW_SOURCE_STUDENT_T5, WINDOW_SOURCE_LAPLACE)
_AUTO_STUDENT_T5 = (WINDOW_SOURCE_GAUSSIAN, WINDOW_SOURCE_STUDENT_T5)
#: The screen separates routed experts (0.08-0.32) from heavy-tailed dense and
#: shared matrices (1.25-5.33) on the original ten Qwen4 matrices.
DEFAULT_WINDOW_SOURCE_KURTOSIS_THRESHOLD = 0.5
DEFAULT_STUDENT_T5_KURTOSIS_THRESHOLD = DEFAULT_WINDOW_SOURCE_KURTOSIS_THRESHOLD


def validate_window_source(window_source, *, allow_auto: bool = False) -> str:
    """Return the canonical table name or ordered policy before any cache lookup."""
    if isinstance(window_source, str):
        if window_source in _WINDOW_SOURCES or (allow_auto and window_source == WINDOW_SOURCE_AUTO_STUDENT_T5):
            return window_source
        kind, _, spec = window_source.partition(":")
        if kind == "student_t" and re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", spec):
            nu = float(spec)
            if 2 < nu < math.inf:
                if nu == 5:
                    return WINDOW_SOURCE_STUDENT_T5
                value = int(nu) if nu.is_integer() and nu < 1e16 else nu
                return f"student_t:{value!r}"
        if allow_auto and kind == "auto":
            parts = spec.split(",")
            if not 2 <= len(parts) <= MAX_AUTO_WINDOW_SOURCES:
                raise GrammarError(f"window_source={window_source!r} needs 2 to {MAX_AUTO_WINDOW_SOURCES} candidates")
            candidates = tuple(map(validate_window_source, parts))
            if len(set(candidates)) != len(parts):
                raise GrammarError(f"window_source={window_source!r} has duplicate candidates")
            return WINDOW_SOURCE_AUTO_STUDENT_T5 if candidates == _AUTO_STUDENT_T5 else "auto:" + ",".join(candidates)
    raise GrammarError(f"invalid window_source={window_source!r}, expected a concrete source"
                       + (" or an auto policy" if allow_auto else ""))



def window_source_candidates(window_source: str) -> tuple[str, ...]:
    source = validate_window_source(window_source, allow_auto=True)
    if source == WINDOW_SOURCE_AUTO_STUDENT_T5:
        return _AUTO_STUDENT_T5
    return tuple(source[5:].split(",")) if source.startswith("auto:") else (source,)


def is_auto_window_source(window_source: str) -> bool:
    return len(window_source_candidates(window_source)) > 1
