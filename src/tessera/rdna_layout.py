"""RDNA Wave32 register-direct slot layout and stack price, a pure-stdlib leaf.

One home for the rule that a slot is 16 columns at one rate. The packers, the launch
gates and ``resident_pricing`` read it here, so none of them pulls in the others.
"""
from __future__ import annotations

import weakref
from operator import index as _index


RDNA_TILE_ROWS = 64
RDNA_GROUP_COLS = 16
RDNA_WINDOW_BITS_MIN = 10
RDNA_WINDOW_BITS_MAX = 14
RDNA_RATE_MIN = 1
#: The rates every RDNA launch reads: routed stacks, gate/up pairs, E4M3 and E2M1x2.
RDNA_RATE_MAX = 8
#: The BF16 dense and gather launches also read rates 9..14. Their LDS holds only the
#: 2**L table, so a wider code costs registers and no LDS.
RDNA_DENSE_BF16_RATE_MAX = 14

#: Supported RDNA platform tokens, restated from ``rdna_regdirect_launch.RDNA_REGDIRECT_PLATFORMS``
#: so this module stays a zero-dependency leaf (pinned equal by ``tests/test_rdna_resident_pricing.py``).
RDNA_PRICING_PLATFORMS: frozenset[str] = frozenset({"gfx1151", "gfx1201"})

_WINDOW_FAMILIES = ("TESSERA_BF16", "TESSERA_FP8", "TESSERA_NVFP4")


def is_rdna_pricing_backend(backend: object) -> bool:
    """Return True iff ``backend`` is an exact supported RDNA platform token."""
    return type(backend) is str and backend in RDNA_PRICING_PLATFORMS


def require_rdna_pricing_backend(backend: str) -> None:
    if not is_rdna_pricing_backend(backend):
        supported = ", ".join(repr(p) for p in sorted(RDNA_PRICING_PLATFORMS))
        raise ValueError(
            f"RDNA resident pricing for backend {backend!r} ({type(backend).__name__}) is unavailable. "
            f"Use a supported RDNA platform ({supported})."
        )


def _exact_int(value, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    try:
        return _index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer, got {value!r}") from None


def rdna_slot_rates(rates, *, rate_max: int = RDNA_RATE_MAX,
                    column_sort: bool = False) -> tuple[tuple[tuple[int, ...], ...], bool]:
    """Each expert's Wave32 slot rates, and whether the packer permutes single columns.

    A slot is 16 columns at one rate. When every original K=16 group holds one
    rate, the slots are those groups in original order and the packer permutes
    whole groups. Otherwise ``column_sort`` sorts each expert's columns stably
    by rate, so every rate must cover a whole number of 16-column slots; the
    slots are the sorted columns in rate order. Takes one schedule [K] or one
    per expert [E][K]. The one home of this rule for the packers, the launch
    gates and the pricers.
    """
    seq = tuple(rates)
    if not seq:
        raise ValueError("RDNA rates must be nonempty")
    first = seq[0]
    if isinstance(first, (str, bytes)):
        raise ValueError("RDNA rates must contain integer column rates")
    try:
        iter(first)
    except TypeError:
        schedules = (seq,)
    else:
        schedules = tuple(tuple(row) for row in seq)
    width = len(schedules[0])
    if width <= 0 or width % RDNA_GROUP_COLS:
        raise ValueError(f"RDNA rates need complete groups of {RDNA_GROUP_COLS} columns, got {width}")
    parsed = []
    for sched in schedules:
        if len(sched) != width:
            raise ValueError(f"RDNA expert schedules must share one column count ({width} vs {len(sched)})")
        row = tuple(_exact_int(r, "rate") for r in sched)
        bad = sorted({r for r in row if not RDNA_RATE_MIN <= r <= rate_max})
        if bad:
            raise ValueError(f"RDNA rate must be in {RDNA_RATE_MIN}..{rate_max}, got {bad}")
        parsed.append(row)
    if all(row[g:g + RDNA_GROUP_COLS].count(row[g]) == RDNA_GROUP_COLS
           for row in parsed for g in range(0, width, RDNA_GROUP_COLS)):
        return tuple(row[::RDNA_GROUP_COLS] for row in parsed), False
    if not column_sort:
        raise ValueError(f"RDNA rate changes inside an original K={RDNA_GROUP_COLS} group")
    slots = []
    for row in parsed:
        for rate in sorted(set(row)):
            if row.count(rate) % RDNA_GROUP_COLS:
                raise ValueError(f"RDNA rate {rate} covers {row.count(rate)} columns, not a multiple of "
                                 f"{RDNA_GROUP_COLS}: a sorted {RDNA_GROUP_COLS}-column slot holds one rate")
        slots.append(tuple(sorted(row))[::RDNA_GROUP_COLS])
    return tuple(slots), True


def rdna_regdirect_stack_bytes(
    family: str,
    rows: int,
    rates,
    *,
    projection_group: str,
    window_bits: int,
    experts: int | None = None,
    table_experts: int | None = None,
    tables_per_expert: int | None = None,
    backend: str = "gfx1201",
    rate_max: int = RDNA_RATE_MAX,
) -> int:
    """Exact resident GPU bytes of one RDNA Wave32 register-direct stack.

    ``rdna_regdirect_bf16.resident_bytes`` (``TESSERA_BF16``),
    ``rdna_regdirect.resident_bytes`` (``TESSERA_FP8``) and
    ``rdna_fragment_wire_a4.resident_bytes`` (``TESSERA_NVFP4``) return this price.
    ``rate_max`` is the launch's bound (``RDNA_DENSE_BF16_RATE_MAX`` for a BF16 dense role).
    """
    require_rdna_pricing_backend(backend)
    if family not in _WINDOW_FAMILIES:
        raise ValueError(f"no RDNA register-direct accounting for family {family!r}")
    if projection_group not in ("down", "gate_up"):
        raise ValueError(f"RDNA projection_group must be 'down' or 'gate_up', got {projection_group!r}")
    p = 2 if projection_group == "gate_up" else 1
    n = _exact_int(rows, "rows")
    if n <= 0 or (family == "TESSERA_NVFP4" and n % 2):
        raise ValueError(f"invalid RDNA rows {n} for {family}")
    wb = _exact_int(window_bits, "window_bits")
    if not RDNA_WINDOW_BITS_MIN <= wb <= RDNA_WINDOW_BITS_MAX:
        raise ValueError(f"RDNA window_bits must be in {RDNA_WINDOW_BITS_MIN}..{RDNA_WINDOW_BITS_MAX}, got {wb}")
    # BF16 and E4M3 dot products are invariant under a column permutation; E2M1 scales
    # belong to the original K=16 groups.
    groups, by_column = rdna_slot_rates(rates, rate_max=rate_max, column_sort=family != "TESSERA_NVFP4")
    e = len(groups) if experts is None else _exact_int(experts, "experts")
    if e <= 0 or len(groups) not in (1, e):
        raise ValueError("RDNA rates need one schedule or one per expert")
    require_rdna_rate_max(family, rate_max, projections=p, experts=e)
    te = e if table_experts is None else _exact_int(table_experts, "table_experts")
    pt = p if tables_per_expert is None else _exact_int(tables_per_expert, "tables_per_expert")
    if te not in (0, 1, e):
        raise ValueError("RDNA table_experts must be 0, 1 or the expert count")
    if pt not in (1, p):
        raise ValueError("RDNA tables_per_expert must be 1 or the projection count")
    tiles = (n + RDNA_TILE_ROWS - 1) // RDNA_TILE_ROWS
    g = len(groups[0])
    rate_sum = sum(sum(sched) for sched in groups) * (e // len(groups))
    # kperm holds one original group per slot, or one original column per slot column.
    index = 4 * e * (g * (RDNA_GROUP_COLS if by_column else 1) + g + 1) + 8 * (e + 1)
    if family == "TESSERA_NVFP4":
        return 64 * tiles * p * (rate_sum + e * g) + index + te * pt * (1 << wb) + 20 * e * p
    table_elem = 2 if family == "TESSERA_BF16" else 1
    return 128 * tiles * p * (rate_sum + e * g) + index + table_elem * te * pt * (1 << wb) + 4 * e * p * n


def rdna_rate_bound(family: str, projections: int, experts: int) -> int:
    """The highest slot rate an RDNA launch of this shape reads: 14 for the BF16 dense one-projection
    launch, its DUMP and its gather; 8 for every routed, gate/up, E4M3 and E2M1x2 launch."""
    one = projections == 1 and experts == 1
    return RDNA_DENSE_BF16_RATE_MAX if family == "TESSERA_BF16" and one else RDNA_RATE_MAX


def require_rdna_rate_max(family: str, rate_max, *, projections: int, experts: int) -> int:
    """Refuse a declared slot-rate bound the launch of this family and shape cannot read."""
    bound = rdna_rate_bound(family, projections, experts)
    if isinstance(rate_max, bool) or type(rate_max) is not int or not RDNA_RATE_MIN <= rate_max <= bound:
        raise ValueError(f"RDNA rate_max {rate_max!r} is outside 1..{bound}: the {family} launch over "
                         f"{experts} expert(s) and {projections} projection(s) reads rates 1..{bound}")
    return rate_max


def rdna_dense_rate_max(family: str) -> int:
    """The highest rate a dense role of ``family`` reads on RDNA."""
    return rdna_rate_bound(family, 1, 1)


def rdna_gather_slot_rates(family: str, rates):
    """The slots of a vocabulary the RDNA gather reads: the gather writes whole original K=16
    groups, so a schedule that sorts single columns (a fractional rung) is refused."""
    return rdna_slot_rates(rates, rate_max=rdna_dense_rate_max(family))


_CHECKED = {}


def _evict_checked(ref, key):
    entry = _CHECKED.get(key)
    if entry is not None and entry[0] is ref:
        _CHECKED.pop(key, None)


def checked_slot_rate_max(w, *, tiles: int, projections: int, groups: int, words_per_rate: int,
                          rate_max: int) -> int:
    """Validate a packed stack's index planes and return its highest slot rate.

    ``expert_offsets``, ``rate_offsets`` and ``kperm`` decide every word, seed, table row and activation
    column a launch reads, and the kernels trust them: ``kperm`` must be a bijection over each expert's
    original groups ``[E, G]`` or original columns ``[E, 16 * G]``, every slot rate must lie in
    ``1..rate_max`` in sorted order, and each expert's words must be ``words_per_rate * tiles *
    projections`` per summed rate. The answer is cached on ``w`` and, for a stack rebuilt from the
    same planes, by plane identity and version, so a launch reads the planes once; an in-place edit
    bumps a version and is checked again. Raises ``ValueError`` naming the plane.
    """
    planes = (w.expert_offsets, w.rate_offsets, w.kperm)
    try:
        versions = (tiles, projections, groups, words_per_rate, rate_max, w.words.numel(),
                    *(t._version for t in planes))
    except RuntimeError:  # inference tensors track no version: check them on every call
        versions = None
    cached = getattr(w, "_checked_indices", None)
    if versions is not None and cached is not None and cached[0] == versions:
        return cached[1]
    key = id(w.expert_offsets)
    entry = _CHECKED.get(key) if versions is not None else None
    if (entry is not None and entry[0]() is w.expert_offsets and entry[1]() is w.rate_offsets
            and entry[2]() is w.kperm and entry[3] == versions):
        object.__setattr__(w, "_checked_indices", (versions, entry[4]))
        return entry[4]
    ends, offsets, permutations = (t.tolist() for t in planes)
    experts = len(offsets)
    if len(ends) != experts + 1 or ends[0] != 0 or ends[-1] != w.words.numel():
        raise ValueError("expert_offsets must cover the complete words plane")
    highest = 0
    for i, (prefix, perm) in enumerate(zip(offsets, permutations)):
        rates = [hi - lo for lo, hi in zip(prefix, prefix[1:])]
        if (len(rates) != groups or prefix[0] or rates != sorted(rates)
                or not RDNA_RATE_MIN <= rates[0] <= rates[-1] <= rate_max):
            raise ValueError(f"rate_offsets must start at zero and hold {groups} sorted rates in 1..{rate_max}")
        if ends[i + 1] - ends[i] != words_per_rate * tiles * projections * prefix[-1]:
            raise ValueError("expert_offsets and rate_offsets disagree on the number of words")
        if len(perm) not in (groups, RDNA_GROUP_COLS * groups) or sorted(perm) != list(range(len(perm))):
            raise ValueError("kperm must name every original K group, or every original column, exactly once")
        highest = max(highest, rates[-1])
    if versions is not None:
        object.__setattr__(w, "_checked_indices", (versions, highest))
        try:
            ref = weakref.ref(w.expert_offsets, lambda r, k=key: _evict_checked(r, k))
            _CHECKED[key] = (ref, weakref.ref(w.rate_offsets), weakref.ref(w.kperm), versions, highest)
        except TypeError:
            pass
    return highest
