"""Per-platform resident byte prices for CUDA WINDOW and RDNA Wave32 projections and MCW1 row gathers.

Pure-stdlib module (no torch or numpy imports, and no first-party import) shared
by ``serving_parts``, ``residency_plan``, ``export_serving``, and
``fragment_geometry``.
"""
from __future__ import annotations

import math
import re
from operator import index as _index


NATIVE_WINDOW_BITS = 14
NATIVE_TILE_ROWS = 512
RDNA_TILE_ROWS = 64
RDNA_GROUP_COLS = 16
RDNA_WINDOW_BITS_MIN = 10
RDNA_WINDOW_BITS_MAX = 14
RDNA_RATE_MIN = 1
RDNA_RATE_MAX = 8
DENSE_BF16_RATE_MAX = 14
DENSE_FUSED_LIBRARIES: dict[str, tuple[str, ...]] = {
    "TESSERA_BF16": ("value",),
    "TESSERA_FP8": ("e4m3mma", "e4m3"),
}
DENSE_NATIVE_LANES: tuple[str, ...] = ("fused", "triton")

#: Supported RDNA platform tokens, restated from ``rdna_regdirect_launch.RDNA_REGDIRECT_PLATFORMS``
#: so this module stays a zero-dependency pure-stdlib leaf (pinned equal by
#: ``tests/test_rdna_resident_pricing.py``).
RDNA_PRICING_PLATFORMS: frozenset[str] = frozenset({"gfx1151", "gfx1201"})
#: Keep this leaf independent. Tests pin the widths to manifest.SCALE_GROUP_KS.
SCALE_GROUP_KS: tuple[int, ...] = (16, 32, 64, 128, 256)
MX_SCALE_GROUP_KS: tuple[int, ...] = (32, 64, 128, 256)
MX_FP8_TIER_KS: tuple[int, ...] = (128, 256)
MX_BLACKWELL_TIER_KS: tuple[int, ...] = MX_SCALE_GROUP_KS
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


#: Platforms whose GPU reads host memory as its own (no discrete VRAM), as lower-case tokens:
#: DGX Spark, Strix Halo and Apple Silicon. A host-pinned table frees no memory there.
#: ``host_topology.detect_host_topology`` is the authority at serve time.
UNIFIED_MEMORY_PLATFORMS: frozenset[str] = frozenset({
    "sm_121", "gb10", "gfx1151", "strix_halo", "m1", "m2", "m3", "m4", "m5",
    "apple-silicon", "apple_silicon", "metal", "mps"})
#: ``vllm.model_executor.layers.vocab_parallel_embedding.DEFAULT_VOCAB_PADDING_SIZE``.
_VOCAB_PADDING = 64


def is_unified_memory_platform(platform: str | None) -> bool:
    """Return True iff ``platform`` names a unified-memory platform. ``None`` (no target) is False."""
    if platform is not None and type(platform) is not str:
        raise ValueError(f"platform must be a string or None, got {platform!r}")
    return platform is not None and platform.strip().lower() in UNIFIED_MEMORY_PLATFORMS


def vocab_rank_rows(rows: int, tp_size: int) -> list[tuple[int, int]]:
    """Each TP rank's half-open range of original rows, as vLLM pads a vocabulary to 64 rows and cuts it."""
    rows, tp_size = _exact_int(rows, "rows"), _exact_int(tp_size, "tp_size")
    padded = -(-rows // _VOCAB_PADDING) * _VOCAB_PADDING
    if min(rows, tp_size) < 1 or padded % tp_size:
        raise ValueError(f"cannot cut {rows} vocabulary rows (padded to {padded}) {tp_size} ways")
    width = padded // tp_size
    return [(min(r * width, rows), min((r + 1) * width, rows)) for r in range(tp_size)]


def embed_host_resident_bytes(rows: int, cols: int, tp_size: int, *, elem_bytes: int = 2) -> list[int]:
    """Each TP rank's host bytes of a ``VocabParallelEmbedding`` table cut as vLLM pads and shards it."""
    cols, elem_bytes = _exact_int(cols, "cols"), _exact_int(elem_bytes, "elem_bytes")
    if min(cols, elem_bytes) < 1:
        raise ValueError(f"cannot shard {cols} columns of {elem_bytes}-byte elements")
    return [(stop - start) * cols * elem_bytes for start, stop in vocab_rank_rows(rows, tp_size)]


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


def mx_scale_groups_for_tier(tier: str) -> tuple[int, ...]:
    if tier == "fp8":
        return MX_FP8_TIER_KS
    if tier == "blackwell":
        return MX_BLACKWELL_TIER_KS
    raise ValueError(f"unknown MX tier {tier!r}")


def require_mx_scale_group_for_tier(scale_group_k: int, tier: str) -> int:
    allowed = mx_scale_groups_for_tier(tier)
    if type(scale_group_k) is not int or scale_group_k not in allowed:
        raise ValueError(f"{tier} scale_group_k must be in {allowed}, got {scale_group_k!r}")
    return scale_group_k


def mx_scale_bytes(rows: int, cols: int, scale_group_k: int) -> int:
    """Count one UE8M0 byte per whole block in each row."""
    rows, cols = _exact_int(rows, "rows"), _exact_int(cols, "cols")
    k = require_mx_scale_group_for_tier(scale_group_k, "blackwell")
    if rows <= 0 or cols <= 0 or cols % k:
        raise ValueError(f"MX requires positive rows and cols and whole blocks of scale_group_k={k}")
    return rows * (cols // k)


def _check_mx(family, k, backend):
    if k is not None:
        if family != "TESSERA_FP8":
            raise ValueError(f"MX scale_group_k requires TESSERA_FP8, got {family}")
        require_mx_scale_group_for_tier(k, "fp8" if is_rdna_pricing_backend(backend) else "blackwell")


def _weight_scale_bytes(family, rows, cols, k, backend="cuda"):
    if k is None:
        return int(rows) * 4
    _check_mx(family, k, backend)
    return mx_scale_bytes(rows, cols, k)


def _stack_layouts(layouts, k=None):
    layouts = list(layouts)
    if len({part.get("scale_group_k", k) is None for part in layouts}) > 1:
        raise ValueError("scale_group_k cannot mix CHANNEL and MX in one stack")
    return layouts


def _lut_scale_bytes(rows, cols, half):
    """The wire packs two row indices per byte. Paired projections have even rows."""
    half = _exact_int(half, "half")
    if half not in SCALE_GROUP_KS:
        raise ValueError(f"half must be in {SCALE_GROUP_KS}, got {half}")
    if cols % half:
        raise ValueError(f"{cols} columns must be divisible by half={half}")
    return rows * (cols // half) // 2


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
    half: int = 16,
    table_index: bool = False,
    scale_group_k: int | None = None,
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
    if type(table_index) is not bool:
        raise ValueError("RDNA table_index must be a bool for pricing")
    if table_index and family != "TESSERA_NVFP4":
        raise ValueError("RDNA table_index requires paired E2M1 weights")
    if te not in (0, 1, e) and not (table_index and 0 < te < e):
        raise ValueError("RDNA table_experts must be 0, 1 or the expert count")
    if pt not in (1, p):
        raise ValueError("RDNA tables_per_expert must be 1 or the projection count")
    tiles = (n + RDNA_TILE_ROWS - 1) // RDNA_TILE_ROWS
    g = len(groups[0])
    rate_sum = sum(sum(sched) for sched in groups) * (e // len(groups))
    scales = _weight_scale_bytes(family, n, g * RDNA_GROUP_COLS, scale_group_k, backend)
    if family == "TESSERA_NVFP4":
        # Only tile zero stores seeds. All tiles store packed scale indices.
        scales = _lut_scale_bytes(tiles * RDNA_TILE_ROWS, g * RDNA_GROUP_COLS, half)
        return (64 * tiles * p * rate_sum + e * p * (32 * g + scales)
                + 4 * e * (2 * g + 1 + table_index) + 8 * (e + 1)
                + te * pt * (1 << wb) + 20 * e * p)
    table_elem = 2 if family == "TESSERA_BF16" else 1
    return (128 * tiles * p * rate_sum + 32 * p * e * g + 4 * e * (2 * g + 1) + 8 * (e + 1)
            + table_elem * te * pt * (1 << wb) + e * p * scales)


def rdna_roles_eligible(native_roles) -> bool:
    """Return True iff every dense role satisfies RDNA Wave32 register-direct layout."""
    try:
        roles = _stack_layouts(native_roles)
        for role in roles:
            count = _exact_int(role["rows"], "rows")
            width = _exact_int(role["cols"], "cols")
            bits = _exact_int(role["window_bits"], "window_bits")
            rates = role["rates"]
            if count <= 0 or width <= 0 or len(rates) != width or bits != NATIVE_WINDOW_BITS:
                return False
            k = role.get("scale_group_k")
            if k is not None and width % require_mx_scale_group_for_tier(k, "fp8"):
                return False
            rdna_group_rates(rates)
        return bool(roles)
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def rdna_dense_resident_bytes(
    family: str,
    rows: int,
    cols: int,
    native_roles,
    *,
    backend: str,
    activation_contract: str | None = None,
    tied_vocab: bool = False,
    scale_group_k: int | None = None,
) -> int:
    """Price a dense RDNA register-direct module as served by bf16/fp8/nvfp4 routes.

    CHANNEL roles keep an independent FP32 row buffer beside the packed
    scales. Tied vocabulary, MX and NVFP4 roles have no extra row buffer.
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
    _check_mx(family, scale_group_k, backend)
    total = 0
    role_rows = 0
    for role in _stack_layouts(native_roles, scale_group_k):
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
            if arity != 2 or count % 2:
                raise ValueError("invalid RDNA W4A4 dense role layout")
        k = role.get("scale_group_k", scale_group_k)
        if not tied_vocab and family != "TESSERA_NVFP4" and k is None:
            total += count * 4
        total += rdna_regdirect_stack_bytes(
            family, count, rates, projection_group="down", window_bits=bits,
            experts=1, table_experts=1, tables_per_expert=1, backend=backend, half=role.get("half", 16),
            scale_group_k=k,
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
    table_plan,
    activation_contract: str | None = None,
    scale_group_k: int | None = None,
) -> tuple[int, int]:
    """Price a rank-local routed RDNA MoE stack as ``(units_bytes, stack_bytes)``.

    ``units_bytes`` matches ``ResidentRdnaWindowMoE.resident_bytes()`` (or
    ``ResidentRdnaA4MoE.resident_bytes()``) across the packed ``w13`` and ``w2``
    stacks. ``stack_bytes`` counts ``moe_route._expert_inverse`` (``4 * experts``)
    for ``TESSERA_BF16``/``TESSERA_FP8`` and ``0`` for ``TESSERA_NVFP4``.
    Pass ``rdna_table_bank_plan`` for NVFP4 and ``rdna_routed_table_plan`` otherwise.
    The plan uses each layout's ``table_sha256`` to price
    the banks ``rdna_target.pack_routed_stacks`` holds (tessera#2560).  A stack
    prices every gate, up and down projection of every expert, or nothing.
    Each group is priced at its own window width, as the owner packs it.
    """
    require_rdna_pricing_backend(backend)
    if family not in _WINDOW_FAMILIES:
        raise ValueError(f"no RDNA routed accounting for family {family!r}")
    if family == "TESSERA_NVFP4" and activation_contract == _NVFP4_T2:
        raise ValueError(f"RDNA W4A4 does not support two-term activation contract {_NVFP4_T2!r}")
    experts = _exact_int(experts, "experts")
    if experts <= 0:
        raise ValueError("a routed stack needs at least one expert")
    _check_mx(family, scale_group_k, backend)
    layouts = _stack_layouts(layouts, scale_group_k)
    if not layouts:
        return 0, 0
    plan = table_plan(routed_table_keys(layouts, experts))
    if family == "TESSERA_NVFP4":
        experts13, tables13, experts2, shared, idx13, idx2 = plan
    else:
        experts13, tables13, experts2, shared = plan
        idx13 = idx2 = None
    parts = {}
    scale_delta = 0
    for part in layouts:
        projection, group = part["projection"], "w2" if part["projection"] == "down_proj" else "w13"
        if part.get("group") != group:
            raise ValueError(f"RDNA routed {projection} belongs to group {group!r}, not {part.get('group')!r}")
        rows, cols = _exact_int(part["rows"], "rows"), _exact_int(part["cols"], "cols")
        k = part.get("scale_group_k", scale_group_k)
        if k is not None:
            # Replace each CHANNEL allocation at its own expert width.
            scale_delta += _weight_scale_bytes(family, rows, cols, k, backend) - 4 * rows
        rates = tuple(_exact_int(r, "rate") for r in part["rates"])
        if len(rates) != cols:
            raise ValueError(f"RDNA routed expert {part['expert']} {projection}: rates length {len(rates)} != cols {cols}")
        half = _exact_int(part.get("half", 16), "half") if family == "TESSERA_NVFP4" else 16
        shape = rows, cols, _exact_int(part["window_bits"], "window_bits"), half
        parts[projection, _exact_int(part["expert"], "expert")] = shape, rates, k

    def stack(projection):
        shape = parts[projection, 0][0]
        if any(parts[projection, e][0] != shape for e in range(experts)):
            raise ValueError(f"RDNA routed {projection}: experts disagree on shape, window_bits or half")
        return shape, [parts[projection, e][1] for e in range(experts)]

    gate_shape, gate = stack("gate_proj")
    inter, _, bits13, half13 = gate_shape
    if any(parts["gate_proj", e] != parts["up_proj", e] for e in range(experts)):
        raise ValueError("RDNA gate_proj and up_proj must share shape, window_bits, half, rates and scale_group_k "
                         "per expert")
    (hidden, _, bits2, half2), down = stack("down_proj")
    if shared and bits13 != bits2:
        raise ValueError(f"RDNA routed w2 cannot read the w13 tables: their windows are {bits13} and {bits2} bits")
    units_bytes = (
        rdna_regdirect_stack_bytes(family, inter, gate, projection_group="gate_up", window_bits=bits13, half=half13,
                                   experts=experts, table_index=idx13 is not None,
                                   table_experts=experts13, tables_per_expert=tables13, backend=backend)
        + rdna_regdirect_stack_bytes(family, hidden, down, projection_group="down", window_bits=bits2, half=half2,
                                     experts=experts, table_index=idx2 is not None,
                                     table_experts=0 if shared else experts2, backend=backend))
    return units_bytes + scale_delta, 0 if family == "TESSERA_NVFP4" else 4 * experts


#: The column rates the fused routed and tied-vocabulary window launches read.
FUSED_RATE_MAX = 8
#: The last tile of a CUDA routed E2M1 stack or dense role holds whole items
#: of this many tuples, restated from ``routed_fused_e2m1.TAIL_TUPLES`` for
#: this leaf (pinned equal by ``tests/test_e2m1_routed_tail.py``; tessera#2694).
E2M1_TAIL_TUPLES = 128


def routed_window_unit_resident_bytes(family: str, rows: int, cols: int, rates,
                                      *, window_bits: int, tile_rows: int, backend: str = "cuda", half: int = 16,
                                      scale_group_k: int | None = None) -> int:
    """Price packed words, weight scales, init and has_init for one rank-local projection."""
    require_resident_pricing_backend(backend)
    if family not in _WINDOW_FAMILIES:
        raise ValueError(f"no native routed accounting for family {family!r}")
    scales = _weight_scale_bytes(family, rows, cols, scale_group_k)
    rows, cols, tile = int(rows), int(cols), int(tile_rows)
    rates = tuple(int(rate) for rate in rates)
    if rows <= 0 or cols <= 0 or len(rates) != cols or tile <= 0 or tile % 8:
        raise ValueError("invalid native routed unit geometry")
    bits = _require_native_window_bits(window_bits, "invalid native routed window layout")
    if any(rate < 1 or rate > FUSED_RATE_MAX for rate in rates):
        raise ValueError("invalid native routed window layout")
    if family == "TESSERA_NVFP4":
        if tile != 512 or rows % 2:
            raise ValueError("invalid paired LUT window layout")
        # Whole tiles, then a last tile of whole items (``compact_prep``'s ``tail``).
        padded = -(-(rows // 2) // E2M1_TAIL_TUPLES) * E2M1_TAIL_TUPLES
        words = padded * sum(rates) // 8
        # The 2^bits code table is the stack's (held_table_bytes, tessera#2560).
        return (words + _lut_scale_bytes(rows, cols, half) + 16 + 4
                + len(set(rates)) * 16 + cols * 8 + 16)
    padded = -(-rows // tile) * tile
    words = padded * sum(rates) // 8
    return words + scales + cols * 4 + 4  # weight scales, init, has_init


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
FUSED_DENSE_MIN_COLS = 4 * ROUTED_FUSED_BLOCK_COLS
FUSED_DENSE_ROW_QUANTUM = 4


class DenseLaneError(ValueError):
    field = "lane"


class DenseLibraryError(ValueError):
    field = "native_library"


def fused_table_element_bytes(family: str, native_library: str | None) -> int:
    """Byte width per 14-bit table entry for a CUDA fused dense/tied-vocab library."""
    libraries = DENSE_FUSED_LIBRARIES.get(family)
    if libraries is None:
        raise ValueError(f"no CUDA fused dense table width for family {family!r}")
    if type(native_library) is not str or native_library not in libraries:
        raise DenseLibraryError(
            f"{family} LANE_FUSED dense resident accounting requires native_library in "
            f"{libraries}, got {native_library!r}"
        )
    return 1 if native_library == "e4m3mma" else 2


def dense_fused_role_refusal(
    family: str,
    rows: int,
    cols: int,
    rates,
    *,
    window_bits: int,
    tile_rows: int,
) -> str | None:
    """Why CUDA ``LANE_FUSED`` refuses one dense BF16/FP8 role, or ``None`` if admitted.

    Matches ``routed_fused.fused_dense_window_supported`` without importing torch.
    """
    if family not in DENSE_FUSED_LIBRARIES:
        return f"family {family!r} is not a fused dense window family"
    try:
        rows = _exact_int(rows, "rows")
        cols = _exact_int(cols, "cols")
        bits = _exact_int(window_bits, "window_bits")
        tile = _exact_int(tile_rows, "tile_rows")
        parsed_rates = tuple(_exact_int(r, "rate") for r in rates)
    except (TypeError, ValueError) as exc:
        return str(exc)
    if bits != NATIVE_WINDOW_BITS:
        return f"window_bits {bits} != {NATIVE_WINDOW_BITS}"
    if tile != NATIVE_TILE_ROWS:
        return f"tile_rows {tile} != {NATIVE_TILE_ROWS}"
    if cols < FUSED_DENSE_MIN_COLS or cols % ROUTED_FUSED_BLOCK_COLS:
        return (f"{cols} columns; the kernel needs a multiple of "
                f"{ROUTED_FUSED_BLOCK_COLS} and at least {FUSED_DENSE_MIN_COLS}")
    if rows <= 0 or rows % FUSED_DENSE_ROW_QUANTUM:
        return f"{rows} rows; the dense identity needs a multiple of {FUSED_DENSE_ROW_QUANTUM}"
    if len(parsed_rates) != cols:
        return f"{len(parsed_rates)} rates for {cols} columns"
    rate_max = DENSE_BF16_RATE_MAX if family == "TESSERA_BF16" else FUSED_RATE_MAX
    if any(r < 1 or r > rate_max for r in parsed_rates):
        return f"column rates must lie in 1..{rate_max} for {family} LANE_FUSED"
    distinct = sorted(set(parsed_rates))
    if len(distinct) not in (1, 2):
        return f"run table has {len(distinct)} runs; the lane reads one or two adjacent rates"
    if len(distinct) == 2 and distinct[1] != distinct[0] + 1:
        return f"rates {distinct} are not adjacent"
    return None


def dense_fused_roles_eligible(family: str, native_roles) -> bool:
    """Return True iff every dense role is admitted on CUDA ``LANE_FUSED``."""
    if not native_roles:
        return False
    for role in native_roles:
        try:
            refusal = dense_fused_role_refusal(
                family, role["rows"], role["cols"], role["rates"],
                window_bits=role["window_bits"], tile_rows=role["tile_rows"],
            )
        except (KeyError, TypeError):
            return False
        if refusal is not None:
            return False
    return True


def dense_fused_role_resident_bytes(
    family: str,
    rows: int,
    cols: int,
    rates,
    *,
    window_bits: int,
    tile_rows: int,
    native_library: str | None,
    backend: str = "cuda",
    scale_group_k: int | None = None,
) -> int:
    """Exact retained bytes of one ``FusedDenseWindowRole`` on CUDA ``LANE_FUSED``.

    Retains ``words``, CHANNEL or MX scales, ``init`` (``cols * 4``),
    ``fused_has_init`` (4), ``fused_runs`` (32), ``fused_bdesc``
    (``48 * (cols // 32)``), and ``fused_table16`` (``16,384`` for ``e4m3mma``
    or ``32,768`` for ``e4m3`` / ``value``). Triton-only planes (``table``,
    ``codes``, ``native``, ``runs``, ``perm``) are retired.
    """
    require_resident_pricing_backend(backend)
    refusal = dense_fused_role_refusal(
        family, rows, cols, rates, window_bits=window_bits, tile_rows=tile_rows,
    )
    if refusal is not None:
        raise ValueError(f"invalid LANE_FUSED dense {family} role layout: {refusal}")
    element = fused_table_element_bytes(family, native_library)
    rows = _exact_int(rows, "rows")
    cols = _exact_int(cols, "cols")
    tile = _exact_int(tile_rows, "tile_rows")
    bits = _require_native_window_bits(window_bits, "invalid LANE_FUSED dense window layout")
    parsed_rates = tuple(_exact_int(r, "rate") for r in rates)
    padded = -(-rows // tile) * tile
    words = padded * sum(parsed_rates) // 8
    scales = _weight_scale_bytes(family, rows, cols, scale_group_k)
    return words + scales + cols * 4 + 4 + lut_launch_bytes(bits, cols, element, backend)


def dense_triton_role_resident_bytes(
    family: str,
    rows: int,
    cols: int,
    rates,
    *,
    window_bits: int,
    tile_rows: int,
    scale_group_k: int | None = None,
) -> int:
    """Exact retained bytes of one ``PreparedWindowGemm`` on ``LANE_TRITON``."""
    if family not in DENSE_FUSED_LIBRARIES:
        raise ValueError(f"no Triton dense window accounting for family {family!r}")
    rows = _exact_int(rows, "rows")
    cols = _exact_int(cols, "cols")
    tile = _exact_int(tile_rows, "tile_rows")
    parsed_rates = tuple(_exact_int(r, "rate") for r in rates)
    if rows <= 0 or cols <= 0 or len(parsed_rates) != cols or tile <= 0 or tile % 8:
        raise ValueError("invalid native dense role geometry")
    bits = _require_native_window_bits(window_bits, "invalid native dense window layout")
    if any(r < 1 or r > DENSE_BF16_RATE_MAX for r in parsed_rates):
        raise ValueError("invalid native dense window layout")
    padded = -(-rows // tile) * tile
    words = padded * sum(parsed_rates) // 8
    tables = (1 << bits) * (2 if family == "TESSERA_BF16" else 1)
    if family == "TESSERA_FP8":
        tables += 256
    scales = _weight_scale_bytes(family, rows, cols, scale_group_k)
    return words + tables + scales + len(set(parsed_rates)) * 16 + cols * 8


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
_SHA256_HEX = re.compile("[0-9a-f]{64}")


def routed_table_keys(layouts, experts: int) -> list[tuple]:
    """``keys[p][e]``: the ``table_sha256`` of projection ``p`` (gate, up,
    down) of expert ``e``.  Every projection and every expert ``0 ..
    experts - 1`` appears exactly once, keyed by a SHA-256 hex digest; anything
    else is refused by name."""
    keys: dict = {projection: {} for projection in ROUTED_LUT_PROJECTIONS}
    for part in layouts:
        try:
            projection, expert, key = part["projection"], _exact_int(part["expert"], "expert"), part["table_sha256"]
        except KeyError as exc:
            raise ValueError(f"a routed LUT layout needs its projection, expert and table_sha256 ({exc})") from None
        if type(key) is not str or not _SHA256_HEX.fullmatch(key):
            raise ValueError(f"{projection} expert {expert}: table_sha256 {key!r} is not a lowercase SHA-256 "
                             "hex digest (unit_codec.served_table_sha256)")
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


def held_table_bytes(layouts, experts, *, element_bytes: int, table_plan, backend="cuda", expert_classes=None) -> int:
    """The bytes of the routed decode tables a stack holds: each table the
    runtime's ``table_plan`` keeps, over each layout's ``table_sha256``:
    ``table_plan.routed_table_bank_plan``'s bank and int32 indices on the CUDA
    LUT libraries (tessera#3212), ``table_plan.routed_table_plan``'s rows on
    E2M1 (tessera#2560).  ``element_bytes`` is 2 for the 16-bit LUT libraries
    and 1 for the E4M3 instruction and E2M1."""
    table = routed_fused_table_bytes(NATIVE_WINDOW_BITS, element_bytes=element_bytes, backend=backend)
    keys = routed_table_keys(layouts, _exact_int(experts, "experts"))
    plan = table_plan(keys) if expert_classes is None else table_plan(keys, expert_classes=expert_classes)
    if hasattr(plan, "bank_rows"):
        return table * plan.bank_rows + 4 * plan.index_ints
    return table * sum(rows for p, (rows, owner) in enumerate(plan) if owner == p)


def lut_stack_resident_bytes(family, experts, layouts, *, tile_rows, table_element_bytes, table_plan,
                             backend="cuda", expert_classes=None, half=16, scale_group_k: int | None = None):
    """Price the rank-local projections, their held tables and inverse expert map.

    ``table_plan`` is the runtime's rule (:func:`held_table_bytes`, passed down
    so this module stays a leaf) applied to each layout's ``table_sha256``.
    """
    require_resident_pricing_backend(backend)
    _check_mx(family, scale_group_k, backend)
    layouts = _stack_layouts(layouts, scale_group_k)
    experts = _exact_int(experts, "experts")
    units = launch = 0
    previous = None
    for part in layouts:
        rows, cols, rates = part["rows"], part["cols"], part["rates"]
        bits, k = part["window_bits"], part.get("half", half)
        # A projection can share one immutable schedule across all experts.
        mx = part.get("scale_group_k", scale_group_k)
        inputs = rows, cols, bits, k, rates, mx
        if previous is None or any(a is not b for a, b in zip(previous, inputs)):
            size = routed_window_unit_resident_bytes(family, rows, cols, rates, window_bits=bits,
                                                      tile_rows=tile_rows, backend=backend, half=k, scale_group_k=mx)
            immutable = (type(rates) is tuple and all(type(v) is int for v in (rows, cols, bits, k, tile_rows))
                         and all(type(r) is int for r in rates))
            previous = inputs if immutable else None
        units += size
        launch += _lut_descriptor_bytes(cols)
    if not units:
        return 0, 0
    tables = held_table_bytes(layouts, experts, element_bytes=table_element_bytes, table_plan=table_plan,
                              backend=backend, expert_classes=expert_classes)
    return units, tables + launch + 4 * experts


# ---------------------------------------------------------------------------------------- MCW1 row gathers
#: The MCW1 v1.4 wire constants and plane byte formula, restated from ``mcw1_wire`` so this
#: module stays a zero-dependency leaf. ``tests/test_mcw1_serving.py`` pins each constant and
#: the price of every rank equal to the wire's own (``mcw1_resident_bytes``).
MCW1_BLOCK_WEIGHTS = 8
MCW1_TILE_WEIGHTS = 2048
MCW1_GUARD_BYTES = 16
MCW1_K_MIN = 1
MCW1_K_MAX = 8
#: u32 tile headers count 4-byte words, so one unit's carry payload holds at most 4 * (2**32 - 1) bytes.
MCW1_MAX_CARRY_BYTES = 4 * 0xFFFFFFFF
_MCW1_TILE_BLOCKS = MCW1_TILE_WEIGHTS // MCW1_BLOCK_WEIGHTS


def _mcw1_cols(cols) -> int:
    cols = _exact_int(cols, "cols")
    if not 0 < cols <= 0xFFFFFFFF or cols % MCW1_BLOCK_WEIGHTS:
        raise ValueError(f"MCW1 columns {cols} are not whole {MCW1_BLOCK_WEIGHTS}-weight blocks below 2**32")
    return cols


def _mcw1_k(value, name: str = "k") -> int:
    if type(value) is not int or not MCW1_K_MIN <= value <= MCW1_K_MAX:
        raise ValueError(f"MCW1 {name} is {value!r}; it must be an integer in {MCW1_K_MIN}..{MCW1_K_MAX}")
    return value


def mcw1_row_stride_bytes(cols: int, k: int) -> int:
    """The label bytes of one MCW1 row, ``4 * ceil(cols * k / 64)`` (``WIRE.md`` A6)."""
    return 4 * -(-(_mcw1_cols(cols) * _mcw1_k(k)) // 64)


def mcw1_ntiles(cols: int) -> int:
    """The carry tiles of one MCW1 row: one per 2048 weights, the last one partial."""
    return -(-(_mcw1_cols(cols) // MCW1_BLOCK_WEIGHTS) // _MCW1_TILE_BLOCKS)


def _mcw1_segment_bytes(blocks: int, carries: int, escapes: int) -> int:
    """One carried tile: mask words, one code per carry, 8 bytes per escape, padded to 4 bytes (``WIRE.md`` 3.2)."""
    return 4 * -(-(4 * -(-blocks // 32) + carries + 8 * escapes) // 4) if carries else 0


def _mcw1_tiles(cols: int):
    blocks = cols // MCW1_BLOCK_WEIGHTS
    return [min(_MCW1_TILE_BLOCKS, blocks - t * _MCW1_TILE_BLOCKS) for t in range(mcw1_ntiles(cols))]


def _mcw1_rate(value, name: str, *, upper: float = math.inf) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or not 0 <= value <= upper):
        raise ValueError(f"MCW1 {name} is {value!r}; it must be a finite number in [0, {upper}]")
    return float(value)


def _mcw1_bands(rows: int, k, k_hot, k_cold, split_row) -> tuple[int, int, int]:
    """``(split_row, k_hot, k_cold)`` of a uniform or 2-band unit, as ``mcw1_wire._bands`` reads them.

    A uniform unit names its rate as ``k`` or as ``k_hot == k_cold``."""
    if not split_row and k is None and k_hot == k_cold:
        k = k_hot
    if split_row == 0:
        k = _mcw1_k(k)
        if k_hot not in (None, k) or k_cold not in (None, k):
            raise ValueError(f"MCW1 k_hot {k_hot!r} and k_cold {k_cold!r} in a uniform unit must equal k = {k}")
        return 0, k, k
    if k not in (None, 0):
        raise ValueError(f"MCW1 k is {k!r} in a 2-band unit; the bands carry k_hot and k_cold")
    if type(split_row) is not int or not 0 < split_row < rows:
        raise ValueError(f"MCW1 split_row is {split_row!r}; a 2-band unit needs 0 < split_row < N = {rows}")
    k_hot, k_cold = _mcw1_k(k_hot, "k_hot"), _mcw1_k(k_cold, "k_cold")
    if k_hot == k_cold:
        raise ValueError(f"MCW1 k_hot and k_cold are both {k_hot}; a 2-band unit needs two rates")
    return split_row, k_hot, k_cold


def _mcw1_rank_bytes(cols: int, kind: int, bands: tuple[int, int, int], start: int, stop: int, carry: int) -> int:
    """The planes of rows ``[start, stop)``: 2 B of scale per row, the guarded labels of each band and, for
    kind 1, ``4 (n * ntile + 1)`` bytes of tile headers and the guarded carry payload."""
    split_row, k_hot, k_cold = bands
    rows = stop - start
    if not rows:
        return 0
    hot = max(0, min(stop, split_row) - start)
    labels = hot * mcw1_row_stride_bytes(cols, k_hot) + (rows - hot) * mcw1_row_stride_bytes(cols, k_cold)
    tiles = 4 * (rows * mcw1_ntiles(cols) + 1) + carry + MCW1_GUARD_BYTES if kind else 0
    return 2 * rows + labels + MCW1_GUARD_BYTES + tiles


def mcw1_rank_resident_bytes(rows: int, cols: int, tp_size: int, *, kind: int, k: int | None = None,
                             k_hot: int | None = None, k_cold: int | None = None, split_row: int = 0,
                             carry_blob_bytes_by_rank=None) -> list[int]:
    """Each vocabulary rank's MCW1 device bytes: FP16 scales, one guarded label plane and, for kind 1, the tile
    headers and the guarded carry payload of the rank's rows. An empty rank holds 0 B.

    ``carry_blob_bytes_by_rank`` is each rank's carry payload before its guard,
    ``4 * (hdr[stop * ntile] - hdr[start * ntile])``; kind 0 has none. A rank
    takes the bands of its own rows, so a rank wholly on one side of
    ``split_row`` is a uniform unit at that side's rate.
    """
    ranks = vocab_rank_rows(rows, tp_size)
    cols = _mcw1_cols(cols)
    if rows > 0xFFFFFFFF:
        raise ValueError(f"MCW1 N is {rows}; it must be in 1..2**32-1")
    bands = _mcw1_bands(rows, k, k_hot, k_cold, split_row)
    if kind == 1:
        carry = carry_blob_bytes_by_rank
        if carry is None or isinstance(carry, (str, bytes)) or len(carry) != len(ranks):
            raise ValueError(f"MCW1 kind 1 needs one carry payload size for each of {len(ranks)} ranks, "
                             f"got {carry!r}")
        carry = [_exact_int(c, "carry_blob_bytes") for c in carry]
        most = sum(_mcw1_segment_bytes(blocks, blocks, blocks) for blocks in _mcw1_tiles(cols))
        for rank, ((start, stop), c) in enumerate(zip(ranks, carry)):
            if c < 0 or c % 4 or c > min((stop - start) * most, MCW1_MAX_CARRY_BYTES):
                raise ValueError(f"MCW1 rank {rank} carry payload is {c} B; its {stop - start} rows hold a multiple "
                                 f"of 4 in 0..{min((stop - start) * most, MCW1_MAX_CARRY_BYTES)}")
        if sum(carry) > MCW1_MAX_CARRY_BYTES:  # the ranks cut one unit, whose u32 headers address it all
            raise ValueError(f"MCW1 carry payload is {sum(carry)} B over the ranks; one unit holds at most "
                             f"{MCW1_MAX_CARRY_BYTES} (u32 word offsets)")
    elif kind == 0:
        if carry_blob_bytes_by_rank is not None and list(carry_blob_bytes_by_rank) != [0] * len(ranks):
            raise ValueError(f"MCW1 kind 0 has no carry blob, got {carry_blob_bytes_by_rank!r}")
        carry = [0] * len(ranks)
    else:
        raise ValueError(f"MCW1 kind is {kind!r}; it must be 0 (no carries) or 1 (mask carries)")
    return [_mcw1_rank_bytes(cols, kind, bands, start, stop, c) for (start, stop), c in zip(ranks, carry)]


def mcw1_estimated_bytes(rows: int, cols: int, *, kind: int, k: int | None = None, k_hot: int | None = None,
                         k_cold: int | None = None, split_row: int = 0, target_bpw: float | None = None,
                         carry_frac: float = 0.0, escape_per_row: float = 0.0) -> int:
    """The whole table's MCW1 device bytes before an encode (TP 1).

    kind 0 is exact. kind 1 takes ``target_bpw``, the encoder's rate target, as
    ``max(planes without carries, round(rows * cols * target_bpw / 8))``; or
    else carries ``carry_frac`` of each tile's blocks and ``escape_per_row``
    escapes per row, spread over the tiles by their blocks (``WIRE.md`` 6).
    """
    bands = dict(k=k, k_hot=k_hot, k_cold=k_cold, split_row=split_row)
    carry_frac, escape_per_row = _mcw1_rate(carry_frac, "carry_frac", upper=1.0), _mcw1_rate(escape_per_row,
                                                                                             "escape_per_row")
    if kind == 0:
        if target_bpw is not None or carry_frac or escape_per_row:
            raise ValueError("MCW1 kind 0 has no carries: target_bpw, carry_frac and escape_per_row do not apply")
        return mcw1_rank_resident_bytes(rows, cols, 1, kind=0, **bands)[0]
    floor, = mcw1_rank_resident_bytes(rows, cols, 1, kind=kind, **bands, carry_blob_bytes_by_rank=[0])
    if target_bpw is not None:
        if carry_frac or escape_per_row:
            raise ValueError("MCW1 estimates kind 1 from target_bpw or from carry_frac and escape_per_row, not both")
        if _mcw1_rate(target_bpw, "target_bpw") == 0:
            raise ValueError("MCW1 target_bpw must be positive")
        return max(floor, round(rows * cols * target_bpw / 8))
    tiles = _mcw1_tiles(_mcw1_cols(cols))
    payload = 0
    for blocks in tiles:
        carries = round(carry_frac * blocks)
        payload += _mcw1_segment_bytes(blocks, carries, min(carries, round(escape_per_row * blocks / sum(tiles))))
    return mcw1_rank_resident_bytes(rows, cols, 1, kind=1, **bands, carry_blob_bytes_by_rank=[rows * payload])[0]


def mcw1_estimated_rank_resident_bytes(rows: int, cols: int, tp_size: int, *, kind: int, k: int | None = None,
                                       k_hot: int | None = None, k_cold: int | None = None, split_row: int = 0,
                                       target_bpw: float | None = None, carry_frac: float = 0.0,
                                       escape_per_row: float = 0.0) -> list[int]:
    """Each rank's estimated MCW1 bytes. The carry words of ``mcw1_estimated_bytes`` follow each rank's rows."""
    bands = dict(k=k, k_hot=k_hot, k_cold=k_cold, split_row=split_row)
    whole = mcw1_estimated_bytes(rows, cols, kind=kind, **bands, target_bpw=target_bpw, carry_frac=carry_frac,
                                 escape_per_row=escape_per_row)
    if kind == 0:
        return mcw1_rank_resident_bytes(rows, cols, tp_size, kind=0, **bands)
    floor, = mcw1_rank_resident_bytes(rows, cols, 1, kind=1, **bands, carry_blob_bytes_by_rank=[0])
    words = -(-(whole - floor) // 4)
    carry = [4 * (words * stop // rows - words * start // rows) for start, stop in vocab_rank_rows(rows, tp_size)]
    return mcw1_rank_resident_bytes(rows, cols, tp_size, kind=1, **bands, carry_blob_bytes_by_rank=carry)
