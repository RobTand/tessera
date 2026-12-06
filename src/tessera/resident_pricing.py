"""Per-platform resident byte prices for CUDA WINDOW and RDNA Wave32 projections.

Pure-stdlib module (no torch or numpy imports) shared by ``serving_parts``,
``residency_plan``, ``export_serving``, and ``fragment_geometry``.
"""
from __future__ import annotations

from operator import index as _index


NATIVE_WINDOW_BITS = 14
RDNA_TILE_ROWS = 64
RDNA_GROUP_COLS = 16
RDNA_WINDOW_BITS_MIN = 10
RDNA_WINDOW_BITS_MAX = 14
RDNA_RATE_MIN = 1
RDNA_RATE_MAX = 8

#: Supported RDNA platform tokens, restated from ``rdna_regdirect_launch.RDNA_REGDIRECT_PLATFORMS``
#: so this module stays a zero-dependency pure-stdlib leaf (pinned equal by
#: ``tests/test_rdna_resident_pricing.py``).
RDNA_PRICING_PLATFORMS: frozenset[str] = frozenset({"gfx1151", "gfx1201"})
#: Restated from ``metadata.NVFP4_T2`` for the same zero-dependency leaf boundary.
_NVFP4_T2 = "e2m1_group16_ue4m3_dynamic_t2"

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


def pricing_backend(target_platform: str | None) -> str:
    """The pricing backend of a ``--target-platform`` token: ``"cuda"`` for none or ``sm_*``, else RDNA."""
    if target_platform is None or (type(target_platform) is str and target_platform.startswith("sm_")):
        return "cuda"
    if is_rdna_pricing_backend(target_platform):
        return target_platform
    raise ValueError(
        f"--target-platform {target_platform!r} has no resident byte pricing "
        f"(supported: sm_* for CUDA, or {', '.join(sorted(RDNA_PRICING_PLATFORMS))} for RDNA)"
    )


def require_resident_pricing_backend(backend: str, *, allow_rdna: bool = False) -> None:
    if type(backend) is str and backend == "cuda":
        return
    if allow_rdna and is_rdna_pricing_backend(backend):
        return
    if allow_rdna:
        supported = ", ".join(repr(p) for p in sorted(RDNA_PRICING_PLATFORMS))
        raise ValueError(
            f"resident pricing for backend {backend!r} ({type(backend).__name__}) is unavailable. "
            f"Use 'cuda' or a supported RDNA platform ({supported})."
        )
    raise ValueError(f"resident pricing for backend {backend!r} ({type(backend).__name__}) is unavailable. "
                     "Use the string 'cuda'.")


def _require_native_window_bits(window_bits: int, context: str) -> int:
    bits = _exact_int(window_bits, "window_bits")
    if bits != NATIVE_WINDOW_BITS:
        raise ValueError(f"{context}: window_bits {bits} != {NATIVE_WINDOW_BITS}")
    return bits


def _exact_int(value, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    try:
        return _index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer, got {value!r}") from None


def rdna_group_rates(rates) -> tuple[tuple[int, ...], ...]:
    """Validate 1D or per-expert 2D column rates for RDNA K=16 Wave32 groups."""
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
    groups = []
    width = None
    for sched in schedules:
        cols = len(sched)
        if cols <= 0 or cols % RDNA_GROUP_COLS:
            raise ValueError(f"RDNA rates need complete groups of {RDNA_GROUP_COLS} columns, got {cols}")
        if width is None:
            width = cols
        elif cols != width:
            raise ValueError(f"RDNA expert schedules must share one column count ({width} vs {cols})")
        parsed = tuple(_exact_int(r, "rate") for r in sched)
        g_rates = parsed[::RDNA_GROUP_COLS]
        if any(r < RDNA_RATE_MIN or r > RDNA_RATE_MAX for r in g_rates):
            raise ValueError(f"RDNA rate must be in {RDNA_RATE_MIN}..{RDNA_RATE_MAX}")
        if any(r != g_rates[k // RDNA_GROUP_COLS] for k, r in enumerate(parsed)):
            raise ValueError(f"RDNA rate changes inside an original K={RDNA_GROUP_COLS} group")
        groups.append(g_rates)
    return tuple(groups)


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
) -> int:
    """Exact resident GPU bytes of one RDNA Wave32 register-direct stack.

    Matches ``rdna_regdirect_bf16.resident_bytes`` (``TESSERA_BF16``),
    ``rdna_regdirect.resident_bytes`` (``TESSERA_FP8``), and
    ``rdna_fragment_wire_a4.resident_bytes`` (``TESSERA_NVFP4``) byte-for-byte.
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
    groups = rdna_group_rates(rates)
    e = len(groups) if experts is None else _exact_int(experts, "experts")
    if e <= 0 or len(groups) not in (1, e):
        raise ValueError("RDNA rates need one schedule or one per expert")
    te = e if table_experts is None else _exact_int(table_experts, "table_experts")
    pt = p if tables_per_expert is None else _exact_int(tables_per_expert, "tables_per_expert")
    if te not in (0, 1, e):
        raise ValueError("RDNA table_experts must be 0, 1 or the expert count")
    if pt not in (1, p):
        raise ValueError("RDNA tables_per_expert must be 1 or the projection count")
    tiles = (n + RDNA_TILE_ROWS - 1) // RDNA_TILE_ROWS
    g = len(groups[0])
    rate_sum = sum(sum(sched) for sched in groups) * (e // len(groups))
    if family == "TESSERA_NVFP4":
        return (64 * tiles * p * (rate_sum + e * g) + 4 * e * (2 * g + 1) + 8 * (e + 1)
                + te * pt * (1 << wb) + 20 * e * p)
    table_elem = 2 if family == "TESSERA_BF16" else 1
    return (128 * tiles * p * (rate_sum + e * g) + 4 * e * (2 * g + 1) + 8 * (e + 1)
            + table_elem * te * pt * (1 << wb) + 4 * e * p * n)


def rdna_roles_eligible(native_roles) -> bool:
    """Return True iff every dense role satisfies RDNA Wave32 register-direct layout."""
    if not native_roles:
        return False
    for role in native_roles:
        try:
            count = _exact_int(role["rows"], "rows")
            width = _exact_int(role["cols"], "cols")
            bits = _exact_int(role["window_bits"], "window_bits")
            rates = role["rates"]
            if count <= 0 or width <= 0 or len(rates) != width or bits != NATIVE_WINDOW_BITS:
                return False
            rdna_group_rates(rates)
        except (KeyError, TypeError, ValueError):
            return False
    return True


def rdna_dense_resident_bytes(
    family: str,
    rows: int,
    cols: int,
    native_roles,
    *,
    backend: str,
    activation_contract: str | None = None,
    tied_vocab: bool = False,
) -> int:
    """Price a dense RDNA register-direct module as served by bf16/fp8/nvfp4 routes.

    ``bf16_route`` and ``fp8_route`` register an independent ``float32 [rows]``
    row-scale buffer (``row_scale`` / ``scale_b``) beside
    ``PreparedRdnaWindowDenseModule``; ``nvfp4_route`` deletes
    ``trellis_input_global_scale`` after reading ``input_global`` into a float.
    """
    require_rdna_pricing_backend(backend)
    if family not in _WINDOW_FAMILIES:
        raise ValueError(f"no RDNA resident-mode accounting for family {family!r}")
    if family == "TESSERA_NVFP4" and activation_contract == _NVFP4_T2:
        raise ValueError(f"RDNA W4A4 does not support two-term activation contract {_NVFP4_T2!r}")
    if not native_roles:
        raise ValueError("RDNA dense resident accounting requires per-role layout")
    rows = _exact_int(rows, "rows")
    cols = _exact_int(cols, "cols")
    if rows <= 0 or cols <= 0:
        raise ValueError("invalid RDNA dense module geometry")
    total = 0 if tied_vocab or family == "TESSERA_NVFP4" else rows * 4
    role_rows = 0
    for role in native_roles:
        count = _exact_int(role["rows"], "rows")
        width = _exact_int(role["cols"], "cols")
        rates = role["rates"]
        if count <= 0 or width != cols or len(rates) != width:
            raise ValueError("invalid RDNA dense role geometry")
        if "tile_rows" in role and role["tile_rows"] is not None:
            tile = _exact_int(role["tile_rows"], "tile_rows")
            if tile != RDNA_TILE_ROWS:
                raise ValueError(f"RDNA dense role tile_rows must be {RDNA_TILE_ROWS}, got {tile}")
        bits = _require_native_window_bits(role["window_bits"], "invalid RDNA dense window layout")
        if family == "TESSERA_NVFP4":
            arity = _exact_int(role.get("arity", 2), "arity")
            half = _exact_int(role.get("half", 16), "half")
            if arity != 2 or half != 16 or count % 2:
                raise ValueError("invalid RDNA W4A4 dense role layout")
        total += rdna_regdirect_stack_bytes(
            family, count, rates, projection_group="down", window_bits=bits,
            experts=1, table_experts=1, tables_per_expert=1, backend=backend,
        )
        role_rows += count
    if role_rows != rows:
        raise ValueError("RDNA dense role rows do not cover the fused module")
    return total


def rdna_routed_stack_resident_bytes(
    family: str,
    experts: int,
    layouts,
    *,
    backend: str,
    activation_contract: str | None = None,
) -> tuple[int, int]:
    """Price a rank-local routed RDNA MoE stack as ``(units_bytes, stack_bytes)``.

    ``units_bytes`` matches ``ResidentRdnaWindowMoE.resident_bytes()`` (or
    ``ResidentRdnaA4MoE.resident_bytes()``) across the packed ``w13`` and ``w2``
    stacks. ``stack_bytes`` counts ``moe_route._expert_inverse`` (``4 * experts``)
    for ``TESSERA_BF16``/``TESSERA_FP8`` and ``0`` for ``TESSERA_NVFP4``.
    """
    require_rdna_pricing_backend(backend)
    if family not in _WINDOW_FAMILIES:
        raise ValueError(f"no RDNA routed accounting for family {family!r}")
    if family == "TESSERA_NVFP4" and activation_contract == _NVFP4_T2:
        raise ValueError(f"RDNA W4A4 does not support two-term activation contract {_NVFP4_T2!r}")
    experts = _exact_int(experts, "experts")
    if experts <= 0:
        raise ValueError("a routed stack needs at least one expert")
    layouts = list(layouts)
    if not layouts:
        return 0, 0

    w13_parts: dict[tuple[int, str], dict] = {}
    w2_parts: dict[int, dict] = {}
    for part in layouts:
        group = part.get("group")
        proj = part.get("projection")
        expert = _exact_int(part["expert"], "expert")
        if not 0 <= expert < experts:
            raise ValueError(f"expert index {expert} outside 0..{experts - 1}")
        bits = _require_native_window_bits(part["window_bits"], "invalid RDNA routed window layout")
        rows = _exact_int(part["rows"], "rows")
        cols = _exact_int(part["cols"], "cols")
        rates = tuple(_exact_int(r, "rate") for r in part["rates"])
        if len(rates) != cols:
            raise ValueError(f"RDNA routed expert {expert} {proj}: rates length {len(rates)} != cols {cols}")
        entry = {"rows": rows, "cols": cols, "rates": rates, "window_bits": bits}
        if group == "w13":
            if proj not in ("gate_proj", "up_proj"):
                raise ValueError(f"invalid w13 projection {proj!r}")
            if (expert, proj) in w13_parts:
                raise ValueError(f"duplicate w13 layout for expert {expert} {proj}")
            w13_parts[(expert, proj)] = entry
        elif group == "w2":
            if proj != "down_proj":
                raise ValueError(f"invalid w2 projection {proj!r}")
            if expert in w2_parts:
                raise ValueError(f"duplicate w2 layout for expert {expert}")
            w2_parts[expert] = entry
        else:
            raise ValueError(f"unknown routed MoE group {group!r}")

    units_bytes = 0
    if w13_parts:
        first = w13_parts.get((0, "gate_proj"))
        if first is None:
            raise ValueError("RDNA routed w13 stack is missing expert 0 gate_proj")
        inter, hidden = first["rows"], first["cols"]
        w13_schedules = []
        for e in range(experts):
            gate = w13_parts.get((e, "gate_proj"))
            up = w13_parts.get((e, "up_proj"))
            if gate is None or up is None:
                raise ValueError(f"RDNA routed w13 stack is missing gate_proj/up_proj for expert {e}")
            if (gate["rows"], gate["cols"]) != (inter, hidden) or (up["rows"], up["cols"]) != (inter, hidden):
                raise ValueError(f"RDNA routed w13 expert {e}: inconsistent shape")
            if gate["rates"] != up["rates"]:
                raise ValueError(f"RDNA routed w13 expert {e}: gate_proj and up_proj must share one rate schedule")
            w13_schedules.append(gate["rates"])
        units_bytes += rdna_regdirect_stack_bytes(
            family, inter, w13_schedules, projection_group="gate_up",
            window_bits=NATIVE_WINDOW_BITS, experts=experts, backend=backend,
        )

    if w2_parts:
        first = w2_parts.get(0)
        if first is None:
            raise ValueError("RDNA routed w2 stack is missing expert 0 down_proj")
        hidden, inter = first["rows"], first["cols"]
        w2_schedules = []
        for e in range(experts):
            down = w2_parts.get(e)
            if down is None:
                raise ValueError(f"RDNA routed w2 stack is missing down_proj for expert {e}")
            if (down["rows"], down["cols"]) != (hidden, inter):
                raise ValueError(f"RDNA routed w2 expert {e}: inconsistent shape")
            w2_schedules.append(down["rates"])
        units_bytes += rdna_regdirect_stack_bytes(
            family, hidden, w2_schedules, projection_group="down",
            window_bits=NATIVE_WINDOW_BITS, experts=experts, backend=backend,
        )

    stack_bytes = 0 if family == "TESSERA_NVFP4" else 4 * experts
    return units_bytes, stack_bytes


#: The column rates the fused tied-vocabulary window launches read.
FUSED_RATE_MAX = 8
#: The column rates each family's routed window launches read, restated from
#: ``routed_fused.ROUTED_RATE_MAX`` for the zero-dependency leaf boundary
#: (pinned equal by ``tests/test_routed_shared_tables.py``).
ROUTED_RATE_MAX = {"TESSERA_BF16": 14, "TESSERA_FP8": FUSED_RATE_MAX, "TESSERA_NVFP4": FUSED_RATE_MAX}


def routed_window_unit_resident_bytes(family: str, rows: int, cols: int, rates,
                                      *, window_bits: int, tile_rows: int, backend: str = "cuda",
                                      rate_max: int | None = None) -> int:
    """Price packed words, weight scales, init and has_init for one rank-local projection.

    ``rate_max``: the consuming launch's rate bound; ``None`` is the family's
    routed launches' (:data:`ROUTED_RATE_MAX`)."""
    require_resident_pricing_backend(backend)
    if family not in _WINDOW_FAMILIES:
        raise ValueError(f"no native routed accounting for family {family!r}")
    rows, cols, tile = int(rows), int(cols), int(tile_rows)
    rates = tuple(int(rate) for rate in rates)
    if rows <= 0 or cols <= 0 or len(rates) != cols or tile <= 0 or tile % 8:
        raise ValueError("invalid native routed unit geometry")
    bits = _require_native_window_bits(window_bits, "invalid native routed window layout")
    if any(rate < 1 or rate > (ROUTED_RATE_MAX[family] if rate_max is None else rate_max) for rate in rates):
        raise ValueError("invalid native routed window layout")
    if family == "TESSERA_NVFP4":
        if tile != 512 or rows % 2 or cols % 16:
            raise ValueError("invalid paired LUT window layout")
        padded = -(-(rows // 2) // tile) * tile
        words = padded * sum(rates) // 8
        # The 2^bits code table is the stack's (held_table_bytes, tessera#2560).
        return (words + rows * cols // 32 + 16 + 4
                + len(set(rates)) * 16 + cols * 8 + 16)
    padded = -(-rows // tile) * tile
    words = padded * sum(rates) // 8
    return words + rows * 4 + cols * 4 + 4  # weight scales, init, has_init


def routed_fused_table_bytes(window_bits: int, *, element_bytes: int, backend: str = "cuda") -> int:
    """Price the selected native table without a tensor-runtime dependency."""
    require_resident_pricing_backend(backend)
    if type(element_bytes) is not int or element_bytes not in (1, 2):
        raise ValueError("native routed table element_bytes must be 1 or 2")
    bits = _require_native_window_bits(window_bits, "native routed table")
    return element_bytes * (1 << bits)


ROUTED_FUSED_RUN_PAIR_INTS = 8
ROUTED_FUSED_BLOCK_COLS = 32
ROUTED_FUSED_BDESC_INTS = 12


def _lut_descriptor_bytes(cols) -> int:
    """The run pair and block descriptors of one projection."""
    cols = int(cols)
    if cols <= 0 or cols % ROUTED_FUSED_BLOCK_COLS:
        raise ValueError(f"the fused routed lane reads whole {ROUTED_FUSED_BLOCK_COLS}-column "
                         f"blocks; {cols} columns are not")
    return 4 * ROUTED_FUSED_RUN_PAIR_INTS + 4 * ROUTED_FUSED_BDESC_INTS * (cols // ROUTED_FUSED_BLOCK_COLS)


def lut_launch_bytes(window_bits, cols, table_element_bytes, backend):
    return (_lut_descriptor_bytes(cols)
            + routed_fused_table_bytes(window_bits, element_bytes=table_element_bytes, backend=backend))


ROUTED_LUT_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def routed_table_keys(layouts, experts: int) -> list[tuple]:
    """``keys[p][e]``: the ``table_sha256`` of projection ``p`` (gate, up,
    down) of expert ``e``.  Every projection and every expert ``0 ..
    experts - 1`` appears exactly once; anything else is refused by name."""
    keys: dict = {projection: {} for projection in ROUTED_LUT_PROJECTIONS}
    for part in layouts:
        try:
            projection, expert, key = part["projection"], _exact_int(part["expert"], "expert"), part["table_sha256"]
        except KeyError as exc:
            raise ValueError(f"a routed LUT layout needs its projection, expert and table_sha256 ({exc})") from None
        if projection not in keys:
            raise ValueError(f"routed LUT projection {projection!r} is not one of {ROUTED_LUT_PROJECTIONS}")
        if not 0 <= expert < experts:
            raise ValueError(f"{projection} expert {expert} is outside 0..{experts - 1}")
        if expert in keys[projection]:
            raise ValueError(f"{projection} expert {expert} is priced twice")
        keys[projection][expert] = key
    for projection, row in keys.items():
        missing = sorted(set(range(experts)) - row.keys())
        if missing:
            raise ValueError(f"{projection} has no table key for expert(s) {missing}")
    return [tuple(row[e] for e in range(experts)) for row in keys.values()]


def held_table_bytes(layouts, experts, *, element_bytes: int, table_plan, backend="cuda") -> int:
    """The bytes of the routed decode tables a stack holds: each table the
    runtime's ``table_plan`` (``table_plan.routed_table_plan``) keeps, over
    each layout's ``table_sha256`` (tessera#2560).  ``element_bytes`` is 2
    for the 16-bit LUT libraries and 1 for the E4M3 instruction and E2M1."""
    table = routed_fused_table_bytes(NATIVE_WINDOW_BITS, element_bytes=element_bytes, backend=backend)
    plan = table_plan(routed_table_keys(layouts, _exact_int(experts, "experts")))
    return table * sum(rows for p, (rows, owner) in enumerate(plan) if owner == p)


def lut_stack_resident_bytes(family, experts, layouts, *, class_count, tile_rows, table_element_bytes, table_plan,
                             tables_refusal, backend="cuda"):
    """Price the rank-local projections, their held tables, inverse expert map and class counters.

    ``table_plan`` is the runtime's rule (``table_plan.routed_table_plan``,
    passed down so this module stays a leaf) applied to each layout's
    ``table_sha256``: a table every expert of a projection shares is one row,
    and projections with equal tables share one allocation (tessera#2560).
    ``tables_refusal(layouts, plan)`` is the selected library's reason it
    cannot hold that plan's tables, or ``None``
    (``routed_fused.stack_tables_refusal``: above rate 8 the value gate/up
    launch holds one table, so gate and up must read one); a stack it refuses
    has no price and raises ``ValueError``.
    """
    require_resident_pricing_backend(backend)
    layouts = list(layouts)
    experts = _exact_int(experts, "experts")
    units = launch = 0
    for part in layouts:
        units += routed_window_unit_resident_bytes(family, part["rows"], part["cols"], part["rates"],
                                                   window_bits=part["window_bits"], tile_rows=tile_rows, backend=backend)
        launch += _lut_descriptor_bytes(part["cols"])
    if not units:
        return 0, 0
    why = tables_refusal(layouts, table_plan(routed_table_keys(layouts, experts)))
    if why is not None:
        raise ValueError(why)
    tables = held_table_bytes(layouts, experts, element_bytes=table_element_bytes, table_plan=table_plan,
                              backend=backend)
    return units, tables + launch + 4 * experts + 8 * class_count
