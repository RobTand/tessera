"""Host geometry shared by the register-direct packer, loader and export price."""
from math import ceil

from .errors import GrammarError
from .resident_pricing import require_resident_pricing_backend

FRAGMENT_RATES = (2, 3, 4, 5)
TILE_ROWS = 128
KSTEP = 32
WINDOW_BITS = 14
KS_MAX = 128
ZERO_PAGE_BYTES = 4096


def history_lanes(rate: int) -> int:
    """Return the trailing lanes that supply the first window's incoming bits.

    Four lanes hold two rows. R5 needs one such group. The eight-lane minimum
    gives R5 the same four-row history layout as R3 and R4.
    """
    if rate not in FRAGMENT_RATES:
        raise GrammarError(f"unsupported fragment rate {rate}, expected one of {FRAGMENT_RATES}")
    return max(8, 4 * ceil((WINDOW_BITS - rate) / (2 * rate)))


def rates_per_step(rates, cols: int) -> list[int]:
    if len(rates) != cols:
        raise GrammarError(f"{len(rates)} rates for {cols} fragment columns")
    step_rates = []
    for start in range(0, cols, KSTEP):
        rate = rates[start]
        if rate not in FRAGMENT_RATES:
            raise GrammarError(f"rate {rate} is not in {FRAGMENT_RATES} at k-step {start // KSTEP}")
        if any(r != rate for r in rates[start:start + KSTEP]):
            raise GrammarError(f"rate changes inside k-step {start // KSTEP}")
        step_rates.append(rate)
    return step_rates


def require_dimensions(rows, ks):
    if rows <= 0 or rows % TILE_ROWS:
        raise GrammarError(f"rows must be a positive multiple of {TILE_ROWS}, got {rows}")
    if not 1 <= ks <= KS_MAX:
        raise GrammarError(f"ks {ks} outside [1, {KS_MAX}]")


def require_routed_stack(hidden, intermediate, classes, tp_size):
    if tp_size != 1:
        raise GrammarError("routed FP8 T2 requires TP1 for full-logical-K down quantization")
    for rows, cols, groups in ((intermediate, hidden, 1), (hidden, intermediate, 2)):
        require_dimensions(rows, cols // (KSTEP * groups))
    for span in classes:
        gate, up = span["q256"]["w13"]
        if gate != up:
            raise GrammarError("register-direct gate and up must share one rate schedule")
        for group, cols, groups in (("w13", hidden, 1), ("w2", intermediate, 2)):
            rung = span["q256"][group][0]
            rate, remainder = divmod(rung, 256)
            try:
                if remainder:
                    raise GrammarError("a fractional Bresenham rate changes inside a fragment k-step")
                projection_slots((rate,) * cols, cols, groups)
            except GrammarError as exc:
                raise GrammarError(f"register-direct {group} q256={rung}: {exc}") from exc


def ordered_slots(rates, cols, groups):
    if cols <= 0 or cols % (KSTEP * groups):
        raise GrammarError(f"fragment cols must be a positive multiple of {KSTEP * groups}")
    step_rates = rates_per_step(rates, cols)
    permutation = sorted(range(len(step_rates)), key=step_rates.__getitem__)
    ordered = [step_rates[i] for i in permutation]
    slots = ordered[::groups]
    if len(ordered) % groups or any(ordered[offset::groups] != slots for offset in range(1, groups)):
        raise GrammarError("down needs an even 32-column group count at each rate")
    return permutation, slots


def slot_words(rows, rate):
    """Int32 word counts for one fragment slot and its incoming history."""
    tiles = (rows + TILE_ROWS - 1) // TILE_ROWS
    return tiles * 8 * 32 * rate, history_lanes(rate) * rate


def require_rate_profile(slots):
    distinct = sorted(set(slots))
    if len(distinct) > 2:
        raise GrammarError(f"register-direct expert rate profile supports at most two rates, got {tuple(distinct)}")


def projection_slots(rates, cols, groups):
    _, slots = ordered_slots(rates, cols, groups)
    require_rate_profile(slots)
    return slots


def regdirect_unit_bytes(layout, *, backend: str = "cuda"):
    """Price one projection. Gate owns the fragment slots that it shares with up."""
    require_resident_pricing_backend(backend)
    rows, cols = layout["rows"], layout["cols"]
    groups = 2 if layout["group"] == "w2" else 1
    require_dimensions(rows, cols // (groups * KSTEP))
    if layout["window_bits"] != WINDOW_BITS:
        raise GrammarError(f"register-direct requires a {WINDOW_BITS}-bit window")
    slots = projection_slots(layout["rates"], cols, groups)
    price = (1 << WINDOW_BITS) + 4 * rows
    if layout["projection"] != "up_proj":
        # Two int64 offsets, an int32 rate and the int16 column-group permutation.
        price += 2 * 8 + 4 + 2 * len(slots) * groups
        price += 4 * sum(sum(slot_words(rows, rate)) for rate in slots)
    return price


REGDIRECT_T2_PAIR = ("tessera::routed_regdirect_classes", "native_routed_regdirect_e4m3_t2")


def regdirect_stack_resident_bytes(experts, layouts, *, tp_size=1, tp_rank=0, backend: str = "cuda"):
    """Price each projection, the two zero pages and the inverse expert map."""
    require_resident_pricing_backend(backend)
    if tp_size != 1 or tp_rank != 0:
        raise ValueError("register-direct FP8 T2 residency requires TP1")
    units, gates = 0, {}
    for part in layouts:
        if part["group"] == "w13" and gates.setdefault(part["expert"], part["rates"]) != part["rates"]:
            raise ValueError(f"expert {part['expert']}: register-direct gate and up differ in rate")
        units += regdirect_unit_bytes(part, backend=backend)
    return units, (2 * ZERO_PAGE_BYTES + 4 * experts if units else 0)
