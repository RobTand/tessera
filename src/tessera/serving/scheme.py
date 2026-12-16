"""The checkpoint vocabulary that routes a Tessera wire to one of its routes.

A Tessera unit (``tessera.unit_artifact``) is a self-describing blob: its
manifest binds the grid, the body kind, the scale-plane kind, the rate schedule
and the convolutional code into an ``encoder_profile_id`` and a payload digest,
and Tessera's reader verifies all of it from bytes alone.  The serving plugin
therefore parses nothing of its own: it hands the blob to that reader and hands
the verified planes to its decoder.  What the plugin adds is the serving half:
the sidecar scheme a gate reads without parsing the blob, the refusal when blob
and scheme disagree, and the tile the tensor core runs.

FAMILY = ROUTE.  A Tessera family names what the decoded tile *is* on the
hardware, not the body inside the blob.  Three families, one plugin:

* ``TESSERA_NVFP4`` reads E2M1x2 WINDOW L14 over LUT16. Native block-scaled
  FP4 instructions execute W4A4. Each role keeps its own weight global.
* ``TESSERA_FP8`` is the scalar E4M3 grid over the CHANNEL scale plane (schema
  minor 3: one fp16 word per output row times a global), decoded to the stock
  per-channel FP8 pair (E4M3 bytes + one fp32 scale per row) and served through
  ``torch._scaled_mm`` W8A8.
* ``TESSERA_BF16`` is the scalar BF16 grid over the same CHANNEL plane and the
  same window body, decoded to a plain bf16 tile and served through the stock
  BF16 GEMM, W16A16.  It exists because the E4M3 *alphabet* floors the body at
  ~0.022 out-space from R = 6 upward while the identical trellis over bf16
  keeps halving; above ~6 bpp an 8-bit tile has nothing left to buy.  Its row
  scale is applied on the GEMM output and never folded into the tile.

The body (span-2 coset trellis, or the window body) is the decoder's business
and the manifest's fact; the scheme carries it only so a receipt can be scoped
to it.  A checkpoint may carry both families, module by module, and one process
serves them at one declared residency.

STRUCTURE.  ``structure`` names what kind of vLLM layer the target is:
``dense`` (a ``LinearBase``, one blob per module) or ``routed_moe`` (a
``RoutedExperts`` stack, one blob per expert per projection).  A dense
scheme declares one geometry and one exact ``wire_bytes``; a routed-MoE scheme
declares an expert count and the two GROUPS vLLM's fused-MoE kernel reads --
``w13`` (gate then up, one matrix) and ``w2`` -- each with its own geometry,
roles, rungs, and a ``wire_stride`` rather than an exact length, because an
expert's blob is as long as its own manifest made it.  Both shapes go through
one ``_validate_group``: a group and a dense module are the same object here,
and two copies of that check could drift.

``STRUCTURES`` is what this build DISPATCHES, which is a narrower question
than what this module can PARSE: a value enters it when a route exists to
serve it, and ``validate_tessera_moe_scheme`` is callable in its own right
before that, because a parser is not a promise to serve.

FUSED MODULES.  vLLM builds one method per module, so a fused module's roles
share a family -- and with it the grid, body, scale plane and input width the
route decodes to one tile.  They do NOT share a rate: every decoder here reads
each role from that role's own manifest, so ``q256`` is per member and the
sidecar spells it as a list when the members differ.  ``FUSED_MODULE_FIELDS``
is that rule as a value, and ``runtime_contract.json``'s ``fused_module`` block
is checked against it, so a producer's group allocator reads the constraint off
the runtime instead of guessing at it (#37).

WHAT IS ATTESTED.  Only what a ``lane_eligibility`` cell in this package's
``runtime_contract.json`` names.  A cell appears only when a container receipt
covers it (principle 14); absence resolves ``unattested``.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Mapping

from ..activation_operators import require_full_activation_k
from ..errors import GrammarError
from ..grammar import require_column_groups, vocab_parallel_rows

from ..metadata import (
    BF16_ACTIVATION_CONTRACT, FP8_ACTIVATION_CONTRACT, FP8_T1_UNFLOORED, FP8_T2, NVFP4_ACTIVATION_CONTRACT, NVFP4_T2,
    DECODE_ONCE_MIN_M, FUSED, GLM_FUSED, QWEN4_FUSED, TESSERA_FAMILIES, TESSERA_MCW1, decide_lane_requirements,
    dense_native_library, module_activation_contract, module_activation_operators, mx_tier, route_planes, routed_native_library,
)
from ..mcw1_wire import MCW1_BLOCK_ELEMS, MCW1_K_MAX, MCW1_K_MIN
from ..rdna_regdirect_launch import RDNA_REGDIRECT_PLATFORMS
from ..shared_alphabet import checkpoint_shared_tables
from ..e2m1_scale_groups import scale_group_reason
from ..manifest import MX_BLACKWELL_TIER_KS, MX_FP8_TIER_KS, MX_SCALE_GROUP_KS
from .dispatch_spec import (
    A4_DENSE_GEMM_SYMBOL, A4_GROUPED_GEMM_SYMBOL,
    DENSE_WINDOW_FP8_F16, DENSE_WINDOW_FP8_T2, DENSE_WINDOW_FP8_E4M3MMA_T2, FUSED_WINDOW_DENSE_T2_SYMBOL,
    DECODE_ONCE_DENSE_SYMBOL, EAGER_ONLY_LAUNCHES, EXPERIMENTAL_LAUNCHES,
    FUSED_CONTAINER, FUSED_MODULE_FIELDS, FUSED_MODULE_SCHEMA,
    FUSED_Q256_SPELLING, FUSED_WINDOW_DENSE_E2M1_SYMBOL, FUSED_WINDOW_DENSE_SYMBOL, GROUP_SIZE,
    HISTORICAL_QUALIFIED_LAUNCHES, LAUNCH_FIELDS, MODES, MODE_RESIDENT, MODE_STREAMED,
    MOE_BUILDERS, MOE_GEMM_SYMBOL, MOE_GROUPS, MOE_GROUP_PROJECTIONS, MOE_GROUP_ROLES,
    MOE_GROUP_SHARDS, MOE_SHARD_PROJECTIONS, MOE_SOURCE_IN_FIRST_INTERLEAVED,
    MOE_SOURCE_LAYOUTS, MOE_SOURCE_OUT_FIRST_CHUNKED, MOE_SOURCE_UNPACKED,
    ROUTED_FUSED_WINDOW_E2M1_SYMBOL, ROUTED_FUSED_WINDOW_SYMBOL,
    ROUTES, ROUTE_LAUNCHES, STRUCTURES, STRUCTURE_DENSE, STRUCTURE_ROUTED_MOE, TESSERA_BF16,
    TESSERA_FP8, TESSERA_MODE_ENV, TESSERA_NVFP4, TESSERA_SCHEME_KEY,
    WINDOW_GEMM_SYMBOL, WINDOW_GEMV_SYMBOL, WINDOW_MOE_COMPACT_SYMBOL, _BODIES, _REQUIRED,
    dense_rank_shape_reason, e2m1_expert_rate_reason, e2m1_shape_reason, eager_regime_problem,
    experimental_launch_pairs, launch_pairs, mainloop_column_reason, moe_census_symbol_base, parse_eager_shape, qualification_launch_pairs,
    regime_of_m, route_launches, routed_class_launch_pair,
)
from ..structure import STRUCTURE_EMBEDDING, STRUCTURE_TIED_VOCAB, VOCAB_OWNER, declared_tp_axis

__all__ = [
    "STRUCTURE_EMBEDDING",
    "TESSERA_MODE_ENV",
    "MODE_RESIDENT",
    "MODE_STREAMED",
    "MODES",
    "NVFP4_ACTIVATION_CONTRACT",
    "e2m1_shape_reason",
    "e2m1_expert_rate_reason",
    "FUSED_WINDOW_DENSE_E2M1_SYMBOL",
    "ROUTED_FUSED_WINDOW_E2M1_SYMBOL",
    "FP8_ACTIVATION_CONTRACT",
    "BF16_ACTIVATION_CONTRACT",
    "TESSERA_NVFP4",
    "TESSERA_FP8",
    "TESSERA_BF16",
    "TESSERA_FAMILIES",
    "TESSERA_SCHEME_KEY",
    "STRUCTURE_DENSE",
    "STRUCTURE_ROUTED_MOE",
    "STRUCTURES",
    "MOE_GROUPS",
    "MOE_GROUP_SHARDS",
    "MOE_GROUP_ROLES",
    "MOE_SHARD_PROJECTIONS",
    "MOE_GROUP_PROJECTIONS",
    "MOE_BUILDERS",
    "MOE_SOURCE_UNPACKED",
    "MOE_SOURCE_OUT_FIRST_CHUNKED",
    "MOE_SOURCE_IN_FIRST_INTERLEAVED",
    "MOE_SOURCE_LAYOUTS",
    "ROUTES",
    "ROUTE_LAUNCHES",
    "LAUNCH_FIELDS",
    "WINDOW_GEMV_SYMBOL",
    "WINDOW_GEMM_SYMBOL",
    "A4_DENSE_GEMM_SYMBOL",
    "A4_GROUPED_GEMM_SYMBOL",
    "WINDOW_MOE_COMPACT_SYMBOL",
    "ROUTED_FUSED_WINDOW_SYMBOL",
    "FUSED_WINDOW_DENSE_SYMBOL", "FUSED_WINDOW_DENSE_T2_SYMBOL",
    "DENSE_WINDOW_FP8_F16", "DENSE_WINDOW_FP8_T2", "DENSE_WINDOW_FP8_E4M3MMA_T2", "window_fp8_two_term",
    "EXPERIMENTAL_LAUNCHES",
    "DECODE_ONCE_DENSE_SYMBOL",
    "EAGER_ONLY_LAUNCHES",
    "experimental_launch_pairs",
    "checkpoint_shared_tables",
    "parse_compact_blob_for_scheme",
    "parse_compact_tessera_expert_blob",
    "MOE_GEMM_SYMBOL",
    "moe_census_symbol_base",
    "eager_regime_problem",
    "parse_eager_shape",
    "regime_of_m",
    "route_launches",
    "launch_pairs",
    "census_launch_pairs",
    "qualification_launch_pairs",
    "routed_class_launch_pair",
    "HISTORICAL_QUALIFIED_LAUNCHES",
    "GROUP_SIZE",
    "FUSED_MODULE_FIELDS",
    "FUSED_MODULE_SCHEMA",
    "FUSED_Q256_SPELLING",
    "FUSED_CONTAINER",
    "is_tessera_scheme",
    "route_for_grid",
    "attested_cells",
    "decide_lane_requirements",
    "lane_wire_report",
    "wire_facts_of_parsed",
    "refuse_a_family_with_no_expert_route",
    "refuse_unserveable_wire",
    "refuse_unreachable_lane",
    "lane_rate_report",
    "validate_tessera_scheme",
    "validate_tessera_moe_scheme",
    "parse_tessera_blob_for_scheme",
    "expert_role_declarations",
    "expert_group_q256",
    "expert_rungs_mixed",
    "stack_effective_rungs",
    "parse_tessera_expert_blob",
]


def census_launch_pairs(route, *, activation_contract, execution_mode, m, regime, platform,
                        structure=STRUCTURE_DENSE, mode=None, contract=None):
    """Select current launches for a census. A regime alone covers all its token counts."""
    from .contract import PAYLOAD_FAMILY_BY_ROUTE, platform_backs

    if platform and not platform_backs(PAYLOAD_FAMILY_BY_ROUTE[route], platform, contract,
                                       activation_contract=activation_contract):
        return set()
    pairs = launch_pairs(route, structure=structure, regime=regime, mode=mode, platform=platform,
                         activation_contract=activation_contract, include_experimental=True)
    if execution_mode == "compiled":
        pairs -= EAGER_ONLY_LAUNCHES
    if m is not None and m < DECODE_ONCE_MIN_M:
        pairs = {pair for pair in pairs if pair[0] != DECODE_ONCE_DENSE_SYMBOL}
    return pairs


def is_mcw1_scheme(scheme: Any) -> bool:
    """An MCW1 row gather: family TESSERA_MCW1, body MCW1, served only as an input embedding_gather."""
    return (isinstance(scheme, Mapping) and scheme.get(TESSERA_SCHEME_KEY) == TESSERA_MCW1
            and scheme.get("structure") == STRUCTURE_EMBEDDING and scheme.get("body") == "MCW1")


def is_tessera_scheme(scheme: Any) -> bool:
    return isinstance(scheme, Mapping) and scheme.get(TESSERA_SCHEME_KEY) in TESSERA_FAMILIES or is_mcw1_scheme(scheme)


#: The fields of an MCW1 embedding_gather scheme. It has no grid, rung, plane or activation operator.
MCW1_SCHEME_FIELDS = ("family", "structure", "tp_axis", "body", "kind", "k_hot", "k_cold", "split_row",
                      "rows", "columns", "roles", "wire_bytes")


def validate_mcw1_scheme(scheme: Mapping, target: str, *, lm_head: bool = False) -> dict:
    """Resolve an MCW1 scheme: one ``embed_tokens`` role cut on vocabulary rows, ``1 <= k <= 8``."""
    if lm_head or not is_mcw1_scheme(scheme):
        raise ValueError(f"tessera target {target!r}: {TESSERA_MCW1} is served only as an input "
                         f"{STRUCTURE_EMBEDDING} with body MCW1, never on an output head, a dense Linear, a routed "
                         f"stack or a tied vocabulary")
    extra = sorted(set(scheme) - set(MCW1_SCHEME_FIELDS) - {"source_target"}
                   - ({"activation_contract"} if scheme.get("activation_contract") == BF16_ACTIVATION_CONTRACT else set()))
    missing = [field for field in MCW1_SCHEME_FIELDS if field not in scheme]
    if extra or missing:
        raise ValueError(f"tessera target {target!r}: an MCW1 scheme carries {list(MCW1_SCHEME_FIELDS)}; "
                         f"missing {missing}, unknown {extra}")
    kind, k_hot, k_cold, split_row = (scheme[f] for f in ("kind", "k_hot", "k_cold", "split_row"))
    rows, columns = _as_int(scheme, "rows", target), _as_int(scheme, "columns", target)
    rates = [k for k in (k_hot, k_cold) if type(k) is int and MCW1_K_MIN <= k <= MCW1_K_MAX]
    if (type(kind) is not int or kind not in (0, 1) or len(rates) != 2 or type(split_row) is not int
            or not 0 <= split_row < rows or (split_row == 0) != (k_hot == k_cold)):
        raise ValueError(f"tessera target {target!r}: MCW1 kind {kind!r}, k_hot {k_hot!r}, k_cold {k_cold!r} and "
                         f"split_row {split_row!r} are not a kind 0/1 unit of rates {MCW1_K_MIN}..{MCW1_K_MAX} "
                         f"in one band (split_row 0, one rate) or two (0 < split_row < {rows}, two rates)")
    if columns % MCW1_BLOCK_ELEMS:
        raise ValueError(f"tessera target {target!r}: MCW1 needs whole {MCW1_BLOCK_ELEMS}-column blocks, "
                         f"got {columns} columns")
    if scheme["tp_axis"] != "column" or [list(r) for r in scheme["roles"]] != [["embed_tokens", rows]]:
        raise ValueError(f"tessera target {target!r}: MCW1 cuts vocabulary rows (tp_axis 'column') of one "
                         f"embed_tokens role of {rows} rows")
    return {"family": TESSERA_MCW1, "structure": STRUCTURE_EMBEDDING, "body": "MCW1", "kind": kind,
            "k_hot": k_hot, "k_cold": k_cold, "split_row": split_row, "rows": rows, "columns": columns,
            "tp_axis": "column", "roles": [("embed_tokens", rows)],
            "wire_bytes": _as_int(scheme, "wire_bytes", target), "activation_contract": BF16_ACTIVATION_CONTRACT}


def _as_int(scheme: Mapping, field: str, target: str) -> int:
    return _positive_int(scheme.get(field), field, target)


def _positive_int(value, field: str, target: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"tessera target {target!r}: {field} must be an integer, got {value!r}")
    if value <= 0:
        raise ValueError(f"tessera target {target!r}: {field} must be positive, got {value}")
    return value


def _rungs_for_roles(scheme: Mapping, roles, target: str) -> "list[int]":
    """The rung of every role, read from the scheme's one ``q256`` field.

    An int is the module's rung, carried by every role -- the spelling of every
    checkpoint written before #37 and the one the exporter still writes for a
    uniform group.  A list is one rung per role in ``roles`` order, which is
    what a fused group whose members took different rates looks like: the rate
    is a per-member fact here because the DECODE is (see
    ``FUSED_MODULE_FIELDS``).  Length must equal the role count exactly -- a
    list that does not line up with the roles it indexes is a wrong tensor
    waiting to happen, not something to pad or truncate.
    """
    if isinstance(scheme.get("q256"), (list, tuple)):
        declared = list(scheme["q256"])
        if len(declared) != len(roles):
            raise ValueError(
                f"tessera target {target!r}: q256 is a per-role list of {len(declared)} rungs but "
                f"the scheme declares {len(roles)} role(s) {[r[0] for r in roles]}; a per-role "
                "rate list is read positionally against roles and must be the same length")
        return [_positive_int(v, f"q256[{i}]", target) for i, v in enumerate(declared)]
    return [_as_int(scheme, "q256", target)] * len(roles)


def _expert_role_rungs(group: Mapping, experts: int, roles, family: str,
                       target: str) -> "list[list[int]]":
    """The rung of every (expert, role) of a routed group, as ``[E][roles]``.

    The group's one ``q256`` field reads three ways.  An int is the whole
    stack's rung -- every checkpoint through #966.  A flat list is one rung
    per role, uniform across the expert axis -- the pre-#967 mixed-RUNG
    spelling, unchanged.  A list of lists is the per-unit spelling (#967): one
    row per expert in expert order, each a rung per role in the group's row
    order. The FP8 and BF16 owners can store different rates across experts.
    The native E2M1 owner requires one run pair per projection.
    A rate matrix must cover every expert and role without a gap.
    """
    declared = group.get("q256")
    arity = len(roles)
    if not isinstance(declared, (list, tuple)):
        rungs = [_as_int(group, "q256", target)] * arity
        return [list(rungs) for _ in range(experts)]
    if declared and all(isinstance(row, (list, tuple)) for row in declared):
        if len(declared) != experts or any(len(row) != arity for row in declared):
            raise ValueError(
                f"tessera target {target!r}: q256 is an expert-major matrix of "
                f"{[len(row) for row in declared]} rung(s) per expert, the scheme declares "
                f"{experts} expert(s) x {arity} role(s) {[r[0] for r in roles]}; an "
                "expert-role matrix is read as [experts][roles] and must cover every "
                "expert and role exactly")
        matrix = [[_positive_int(v, f"q256[{e}][{j}]", target)
                   for j, v in enumerate(row)] for e, row in enumerate(declared)]
        if family == TESSERA_NVFP4:
            reason = e2m1_expert_rate_reason(matrix)
            if reason is not None:
                raise ValueError(f"tessera target {target!r}: {reason}")
        return matrix
    if len(declared) != arity:
        raise ValueError(
            f"tessera target {target!r}: q256 is a flat list of {len(declared)} rung(s) for a "
            f"group of {arity} role(s) {[r[0] for r in roles]}; a routed group's q256 is an "
            f"integer, a per-role list of {arity}, or an expert-major [{experts}][{arity}] "
            "matrix of one rung per expert and role")
    rungs = [_positive_int(v, f"q256[{j}]", target) for j, v in enumerate(declared)]
    return [list(rungs) for _ in range(experts)]


def _refuse_an_unreadable_rung(route: str, grid: str, q256: int, target: str) -> None:
    """Refuse a rung outside this route and grid's declared reader range.

    Reader support does not attest a D41 cell or a served checkpoint.
    The native E2M1 reader accepts paired WINDOW rates 1 through 8.
    It does not accept the old TCQ serving body.
    """
    from .contract import reader_accepts, reader_rate_grid

    found = reader_rate_grid(route, grid)
    if found is None:
        raise ValueError(
            f"tessera target {target!r}: this build publishes no decodable rate range for "
            f"{route} on grid {grid!r}, so there is no rung it can promise to read. "
            "runtime_contract.json describes the (route, grid) pairs this plugin serves; a pair "
            "it does not describe is refused rather than served on another pair's numbers.")
    family, low, high, step = found
    if not reader_accepts(q256, low, high, step):
        span = f"[{low}, {high}]" + (f" step {step}" if step != 1 else " (every integer)")
        raise ValueError(
            f"tessera target {target!r}: q256={q256} is outside the rungs this build's decoder "
            f"reads for {family} -- {span}. Serving it would decode bytes the reader does not "
            "promise to understand, which is a wrong tensor rather than a refusal. Re-export at "
            "a rung inside the range, or publish a measured range that contains this one in "
            "runtime_contract.json.")


def route_for_grid(grid: str, family: "str | None" = None) -> "str | None":
    """The route in THIS build that holds ``grid``, or ``None``.

    Derived from ``ROUTES`` rather than written a second time: a grid reaches a
    route because that route lists it, and a build that gains a route gains its
    grids here with no edit.  ``BF16`` maps to ``TESSERA_BF16`` since issue #9
    (contract v5: the ``TESSERA_BF16_K1`` row, reader range [256, 4096],
    attested rung 1792); the export gate (``refuse_unserveable_wire``) resolves
    through this mapping.  ``None`` is the honest answer for a grid Tessera
    can ENCODE and this plugin has no decoder for -- a grid no ``ROUTES``
    entry lists.

    A grid held by more than one route is REFUSED, naming every holder: with
    two answers the grid-only question is ambiguous, and returning the first
    holder in dict order would let table order silently own whichever gate
    resolved through it (#51).  A caller that knows which route it is writing
    passes ``family`` alongside the grid -- the route is then checked to hold
    the grid and returned -- so the ambiguity is answered by the question, not
    by the table's order.
    """
    if family is not None:
        route = ROUTES.get(family)
        if route is None:
            raise ValueError(
                f"unknown family {family!r}; this build serves {TESSERA_FAMILIES}")
        if grid not in route["grids"]:
            raise ValueError(
                f"{family} holds {route['grid_kind']} grid {route['grids']}, got {grid!r}; "
                "a wire is gated against the route that will decode it, not another "
                "route that happens to read the same alphabet")
        return family
    holders = [fam for fam, route in ROUTES.items() if grid in route["grids"]]
    if len(holders) > 1:
        raise ValueError(
            f"grid {grid!r} is held by more than one route {holders}; the grid alone "
            "does not say which route's range gates this wire. Pass family=... naming "
            "the route being written.")
    return holders[0] if holders else None


def refuse_a_family_with_no_expert_route(route: str, target: str) -> None:
    """Refuse a routed-MoE stack on a route ``MOE_BUILDERS`` has no builder for.

    ONE HOME for a rule three call sites state: the plugin at load
    (``moe_route.build_tessera_moe_method``), the exporter at plan time
    (``plan_expert_stack``) and the export gate (``refuse_unserveable_wire``
    with ``structure="routed_moe"``), which asks it before it asks what the
    cells attest -- a route the build cannot dispatch is refused for that
    reason, not for the absence of a cell that could never exist.
    """
    if route in MOE_BUILDERS:
        return
    raise ValueError(
        f"tessera target {target!r}: {route} has no expert route in this build "
        f"(scheme.MOE_BUILDERS names {sorted(MOE_BUILDERS)}). Plain source BF16 "
        "passthrough is separate and uses quantization_config.ignore. An expert "
        "stack is "
        "refused rather than decoded through another family's tile: plan it on a family "
        "with a route, or leave it out to pass it through as BF16.")


def attested_cells(family: str, structure: str,
                   contract: "Mapping | None" = None, *,
                   device_backed: bool = True,
                   platforms: "frozenset[str] | None" = None,
                   activation_contract: "str | None" = None) -> "list[dict]":
    """The ``lane_eligibility`` cells that attest ``(family, structure)``.

    ``platforms`` names the platforms the caller serves on (an export's priced
    platforms); a cell on another platform attests nothing there. ``None`` means
    the CUDA platforms -- what every caller meant before a non-CUDA platform
    carried cells -- so a caller that does not say never reads an RDNA cell.
    When ``activation_contract`` is given, only cells matching
    ``contract.cell_activation_contract`` are returned so distinct operators
    (e.g. FP8 T1 window vs FP8 T2 regdirect) never cross-admit each other's
    rungs (#2940).

    Returns complete cells in contract order, including ``qualification``
    and ``evidence.grade``. Read them together: ``device_qualified`` with
    ``route_only`` records device dispatch; arithmetic is not attested.
    Selection does not gate on the grade. An empty list means no matching cell.
    Unresolved predicates raise rather than admit a narrower cell.

    THE CELL'S OWN QUALIFICATION IS PART OF THE SELECTION.  A cell may state the
    weaker fact -- ``qualification: compile_only`` beside ``route_status:
    unbacked``, the one combination v10 (#456) permits for a compile receipt --
    and such a cell proves a toolchain fact and never a serve.  ``device_backed``
    (True by default) returns only the cells a DEVICE backed
    (``contract.cell_is_device_backed``), which is what both callers mean by
    "attests": the export gate that admits a stack's rungs, and the manifest's
    ``attested_by`` record of the cells that admitted them.  With it False the
    cells that state the pair WITHOUT a serve are returned instead, which is what
    a refusal names so that "no cell" and "a cell that is not a receipt" do not
    read as the same sentence.  Either way a cell whose qualification or
    ``route_status`` this build cannot read is refused by name rather than
    counted on one side of a question the document did not answer.
    """
    from .contract import (cell_activation_contract, cell_is_device_backed,
                           load_serving_contract, refuse_unevaluated_predicates)

    payload = load_serving_contract() if contract is None else contract
    if platforms is None:
        platforms = frozenset(key for key, entry in payload["lane_eligibility"]["platforms"].items()
                              if entry["backend"] == "cuda")
    cells = [cell for cell in payload["lane_eligibility"]["cells"]
             if cell["family"] == family and cell["structure"] == structure
             and cell["platform"] in platforms
             and (activation_contract is None or cell_activation_contract(cell) == activation_contract)]
    for cell in cells:
        refuse_unevaluated_predicates(cell, f"lane_eligibility cell {cell.get('id')}")
    wanted = bool(device_backed)
    return [cell for cell in cells
            if cell_is_device_backed(cell, f"lane_eligibility cell {cell.get('id')}") == wanted]


def refuse_unserveable_wire(grid: str, q256: int, body: str, plane: str,
                            *, family: "str | None" = None,
                            span: "int | None" = None, target: str,
                            structure: str = STRUCTURE_DENSE,
                            contract: "Mapping | None" = None,
                            platforms: "frozenset[str] | None" = None,
                            activation_contract: "str | None" = None) -> str:
    """Refuse bytes outside the published serving reader contract.

    ``family`` identifies the consuming route. ``structure`` selects dense
    or routed ownership. Native E2M1 uses one paired WINDOW reader for both.
    Its reader range states byte support, not D41 or serving qualification.
    The FP8 and BF16 routes retain their existing structure-specific bounds.
    Research encoding remains outside this serving check.
    """
    from .contract import reader_accepts, reader_rate_grid

    if structure not in STRUCTURES:
        raise ValueError(
            f"tessera export {target!r}: structure {structure!r} is not one this build "
            f"dispatches ({STRUCTURES}); there is no route for a wire served as it.")

    q256 = int(q256)
    still_legal = (
        "The rung is still legal to ENCODE -- this refusal is about what THIS plugin build can "
        "decode, not about the wire -- so a research or measurement artifact at this rung is "
        "unaffected; it just cannot be served by this build.")
    route = route_for_grid(grid, family)
    if route is None:
        held = ", ".join(f"{f} holds {r['grids']}" for f, r in ROUTES.items())
        raise ValueError(
            f"tessera export {target!r}: no route in this plugin build holds grid {grid!r}, so "
            f"there is nothing for a q256={q256} wire on it to be served by ({held}). "
            + still_legal)
    found = reader_rate_grid(route, grid, contract)
    if found is None:
        raise ValueError(
            f"tessera export {target!r}: {route} holds grid {grid!r}, but runtime_contract.json "
            f"publishes no decodable rate range for the pair ({route}, {grid!r}) -- so this build "
            f"promises no rung it can read there, and a q256={q256} wire would be refused at "
            f"load. A range is published when a rung has been taken through the decoder and "
            f"measured, never asserted here. " + still_legal)
    family, low, high, step = found
    if structure == STRUCTURE_DENSE or route == TESSERA_NVFP4:
        # The native E2M1 library has the same byte reader for dense and routed
        # owners. Admit its declared reader range without manufacturing a
        # serving attestation; D41 allocator eligibility remains separate.
        if structure == STRUCTURE_ROUTED_MOE:
            refuse_a_family_with_no_expert_route(route, target)
        if not reader_accepts(q256, low, high, step):
            span_text = f"[{low}, {high}]" + (f" step {step}" if step != 1 else " (every integer)")
            raise ValueError(
                f"tessera export {target!r}: q256={q256} on grid {grid!r} is outside the rungs "
                f"this build's decoder reads for {family} -- runtime_contract.json publishes "
                f"{span_text}. Writing it would produce a checkpoint {route} refuses at load. "
                f"Re-export inside the range, or publish a measured range that contains this "
                f"rung. " + still_legal)
        # The reader range is the host decoder's; the native loaders read only
        # the run tables the family's ``allowable_rungs`` rule admits (BF16:
        # rates 1..14, one L14 window), so a rung outside the rule is refused
        # here, not at load (tessera#2931).
        from .contract import format_entry, rung_allowable

        entry = format_entry(family, contract) or {}     # no formats row: no rule to read
        if entry.get("allowable_rungs") is not None and not rung_allowable(entry, q256):
            rule = entry["allowable_rungs"]
            raise ValueError(
                f"tessera export {target!r}: q256={q256} on grid {grid!r} is inside the "
                f"{family} reader range [{low}, {high}] but outside its allowable_rungs rule "
                f"(range_q256 {rule['range_q256']}, run tables {rule['run_tables']}): no native "
                f"{structure} loader reads this rung's wire. " + still_legal)
    else:
        refuse_a_family_with_no_expert_route(route, target)
        # THE FORMAT ROW IS THE DENSE READER'S RANGE.  A non-dense structure
        # is attested only where a cell of that structure exists, so its
        # bound is the union of the rungs those cells cover (their census
        # rungs and, since lane schema v11, the allowable rungs of their run
        # tables; ``contract.cell_covers_rung``) -- which the contract
        # validator already keeps inside the row's range, so this is the
        # tighter of the two and the only one that names the right kernel.
        # A cell that attests a toolchain is not one of these: see
        # ``attested_cells`` on the qualification, and the branch below, which
        # names those cells rather than reporting the pair as unattested.
        cells = attested_cells(family, structure, contract, platforms=platforms,
                               activation_contract=activation_contract)
        op_note = "" if activation_contract is None else f" with activation_contract={activation_contract!r}"
        if not cells:
            compiled_only = attested_cells(family, structure, contract, device_backed=False,
                                           platforms=platforms,
                                           activation_contract=activation_contract)
            if compiled_only:
                raise ValueError(
                    f"tessera export {target!r}: the {structure} cells of runtime_contract.json "
                    f"for {family}{op_note} state the pair and no serve -- "
                    + "; ".join(f"{cell['id']} is {cell['qualification']}/{cell['route_status']}, evidence.grade={cell['evidence']['grade']}"
                                for cell in compiled_only)
                    + f". A cell attests a serve only when a device ran the route, so this "
                    f"build promises no rung for a {structure} stack on grid {grid!r}; the "
                    "compile receipt is real evidence about the toolchain and no evidence "
                    "that these bytes were ever served. " + still_legal)
            raise ValueError(
                f"tessera export {target!r}: no lane_eligibility cell in runtime_contract.json "
                f"attests {family}{op_note} served as structure {structure!r}, so this build promises "
                f"no rung for a {structure} stack on grid {grid!r}. A cell is published when a "
                f"container receipt covers the structure on a runtime image; absence is "
                f"'unattested', which an export that declares the structure cannot ship on. "
                + still_legal)
        # Since lane schema v11 a cell covers its census rungs AND every rung
        # its family's allowable_rungs rule admits in one of its run tables
        # (tessera#750): ``contract.cell_covers_rung``, the one predicate.
        from .contract import cell_covers_rung, format_entry

        entry = format_entry(family, contract)
        if not any(cell_covers_rung(cell, q256, entry) for cell in cells):
            rungs = sorted({int(r) for cell in cells for r in cell["rungs_q256"]})
            per_cell = "; ".join(
                f"{cell['id']} ({cell['qualification']}, evidence.grade={cell['evidence']['grade']}) covers {sorted(cell['rungs_q256'])}"
                + (f" and run tables {cell['run_tables']}" if cell.get("run_tables") else "")
                for cell in cells)
            raise ValueError(
                f"tessera export {target!r}: q256={q256} on grid {grid!r} is outside the rungs "
                f"the {structure} cells of runtime_contract.json attest for {family}{op_note} "
                f"({rungs}: {per_cell}). route_only does not attest arithmetic. The format row's reader range is the dense route's; "
                f"a {structure} stack is served by a different consuming kernel and is "
                f"attested only at the rungs its own cells cover: their census rungs, and the "
                f"allowable rungs of their run tables. Re-plan the stack on a covered rung, "
                f"or serve the rung and publish the cell. " + still_legal)
    expected_plane = ROUTES[route]["plane"]
    if plane not in route_planes(route):
        raise ValueError(
            f"tessera export {target!r}: {route} decodes the {expected_plane} scale plane to its "
            f"{ROUTES[route]['tile']} tile; this wire carries the {plane!r} plane, which has no "
            f"{ROUTES[route]['short']} tile. " + still_legal)
    expected_body, expected_span = ROUTES[route]["body"], ROUTES[route]["span"]
    if body != expected_body or (span is not None and int(span) != expected_span):
        carries = f"{body} span {span}" if span is not None else str(body)
        raise ValueError(
            f"tessera export {target!r}: {route} decodes the span-{expected_span} "
            f"{expected_body} body; grid {grid!r} at q256={q256} resolves to {carries}, which "
            f"this build has no in-forward decoder for. " + still_legal)
    return route


def lane_rate_report(lane: str, rates, contract: "Mapping | None" = None) -> dict:
    """Which of ``rates`` this lane can read, as a value a gate can read.

    ``{"lane", "supported", "rates", "offending", "reachable"}``.  Used on
    both sides of the seam: at plan time over the rate SET a rung implies
    (:func:`refuse_unreachable_lane`), and after the fact over the rates a
    parsed unit actually carries (``tools/tessera_lane_preflight.py``), so a
    producer and an auditor answer the question with one function.
    """
    from .contract import lane_requirements

    supported = tuple(int(r) for r in lane_requirements(lane, contract).get("column_rates", ()))
    seen = tuple(sorted({int(r) for r in rates}))
    offending = tuple(r for r in seen if supported and r not in supported)
    return {"lane": lane, "supported": list(supported), "rates": list(seen),
            "offending": list(offending), "reachable": not offending}


def wire_facts_of_parsed(parsed) -> dict:
    """The byte-side facts a lane predicate is decided against, off a parsed unit.

    Read from ``unit_codec.parse_unit_artifact``'s own unit -- the object
    the load path gates on -- and named the way :func:`lane_wire_report` and
    :func:`refuse_unreachable_lane` name them, so an auditor holding bytes and
    a producer holding a plan hand the same four facts to the same rules.

    Duck-typed rather than imported: this module is torch-free on purpose
    (``tests/test_census_no_torch.py``) and the manifest enums are not. A fact
    the unit does not carry comes back ``None``, which the report refuses by
    name rather than defaulting -- absent evidence is not a passing check.

    Three facts read a MISSING attribute as its whole-unit value rather than
    as absent evidence, because that is exactly how the loader reads it and
    the loader is what this predicate must agree with (#264): a plain
    ``EncodedUnit`` has no ``initial_state`` at all (only ``slicing.SlicedUnit``
    does), ``diagonals`` is ``None`` on every CHANNEL-plane unit, and a unit
    written before the rotation field decodes as ``RotationState.NONE`` --
    ``prepare_from_parsed`` spells all three with the same ``getattr``
    defaults.  ``grid_arity`` has no such default: it lives on the PARSED
    wrapper, not the unit, so a caller holding only a bare unit gets ``None``
    and the report refuses to decide it.
    """
    unit = getattr(parsed, "unit", parsed)
    body = getattr(unit, "body", None)
    plane = getattr(unit, "scale_plane", None)
    release = getattr(unit, "release_index", None)
    rotation = getattr(unit, "rotation", None)
    grid = getattr(parsed, "grid", None)
    arity = int(getattr(grid, "arity", 0)) if grid is not None else 0
    return {
        "rates": tuple(int(r) for r in (getattr(unit, "rates", ()) or ())),
        "window_bits": getattr(unit, "window_bits", None),
        "body": getattr(body, "name", body),
        "plane": getattr(plane, "name", plane),
        # The COUNT, not a flag: a refusal that says how many overrides the
        # unit carries is a value; ``None`` when the plane was never read.
        "release_overrides": None if release is None else int(release.numel()),
        "diagonals": getattr(unit, "diagonals", None) is not None,
        "start_state": getattr(unit, "initial_state", None) is not None,
        # The state's NAME (``RotationState.name``); an unrecognisable value
        # -- neither an enum nor absent -- reads ``None`` and is refused.
        "rotation": "NONE" if rotation is None else getattr(rotation, "name", None),
        "grid_arity": arity if arity > 0 else None,
    }


def lane_wire_report(lane: str, facts: Mapping[str, Any],
                     contract: "Mapping | None" = None) -> dict:
    """Whether ``lane`` can read ONE unit, against EVERY requirement it publishes.

    The byte-side twin of :func:`refuse_unreachable_lane`, and the reason the
    two are next to each other: the plan-time gate reads a rung, this reads
    the bytes that rung produced, and a wire checker that decided fewer
    conditions than the plan checker cannot double-check it. ``tools/
    tessera_lane_preflight.py`` reported ``READABLE`` for a unit at rate 4
    whose window was 12 and whose plane was LUT, because it kept the rates off
    the parse and dropped everything else (#206).

    ``{"lane", "requirements", "facts", "refusals", "readable"}``. The
    requirement roster is the contract's, not a list here, and the decision
    is :func:`decide_lane_requirements` -- the one home every gate shares
    (#264): an unknown requirement RAISES, so a lane predicate that grows a
    condition refuses every unit until the core learns to decide it.
    """
    from .contract import lane_requirements

    requires = lane_requirements(lane, contract)
    refusals = decide_lane_requirements(lane, requires, facts)
    return {"lane": lane, "requirements": dict(requires), "facts": dict(facts),
            "refusals": refusals, "readable": not refusals}


def require_lane_compatibility(lane: str, grid, q256: int, *, family: str, structure: str,
                               body, plane, window_bits: int, target: str,
                               wire_facts: Mapping | None = None,
                               contract: Mapping | None = None, target_platform: str | None = None,
                               activation_contract: str | None = None,
                               dense_shape: tuple[int, int] | None = None) -> tuple[int, ...]:
    """Check the extension's route and the wire or recipe it must read."""
    from ..manifest import body_rate_cap
    from .contract import cached_serving_contract, require_lane_route

    contract = cached_serving_contract() if contract is None else contract
    require_lane_route(lane, family, structure, target, contract,
                       platform=target_platform, activation_contract=activation_contract, dense_shape=dense_shape)
    if wire_facts is not None:
        report = lane_wire_report(lane, {**wire_facts, "structure": structure}, contract)
        if report["refusals"]:
            raise ValueError(f"{target}: lane {lane!r}: " + ". ".join(report["refusals"]))
        return wire_facts["rates"]
    return refuse_unreachable_lane(
        lane, grid=grid.name, q256=q256, rate_cap=body_rate_cap(body, grid),
        body=body.name, plane=plane.name, window_bits=window_bits, target=target,
        grid_arity=grid.arity, structure=structure, contract=contract,
    )


def refuse_unreachable_lane(lane: str, *, grid: str, q256: int, rate_cap: int,
                            body: str, plane: str, window_bits: int,
                            target: str, release_overrides: int = 0,
                            diagonals: bool = False, rotation: str = "NONE",
                            start_state: bool = False,
                            grid_arity: int = 1,
                            structure: "str | None" = None,
                            contract: Mapping | None = None) -> tuple[int, ...]:
    """Check a planned wire against the lane's published requirements.

    The column rate is per code. Multiply the per-weight rung by the grid's
    arity, as the encoder and ``contract.rung_rates`` do.
    The rung determines the rate set without the number of columns.
    The default facts describe a whole, undecorated unit on a scalar grid.
    Supply the structure for lanes with structure-specific requirements.
    Return the accepted rate set.
    """
    from ..grammar import rate_set, root_from_q256
    from .contract import lane_requirements

    requires = lane_requirements(lane, contract)
    q256 = int(q256)
    still_legal = (
        f"The rung is still legal to ENCODE and to SERVE -- the {lane} lane is one launch "
        "inside a route, and a unit it cannot read is served by that route's other path "
        "(for the window GEMV: the torch window decode plus _scaled_mm, same bytes, slower). "
        "What is refused here is only the CLAIM that this artifact exercises the lane.")

    root = root_from_q256(q256) * grid_arity
    rates = rate_set(root, cap=int(rate_cap))
    facts = {
        "rates": rates, "window_bits": int(window_bits), "body": str(body),
        "plane": str(plane), "release_overrides": int(release_overrides),
        "diagonals": bool(diagonals), "rotation": str(rotation),
        "start_state": bool(start_state), "grid_arity": int(grid_arity),
        "structure": None if structure is None else str(structure),
    }
    refusals = decide_lane_requirements(lane, requires, facts)
    if not refusals:
        return rates
    notes = ""
    if any(refusal.startswith("column_rates_routed_moe") for refusal in refusals):
        notes = (
            f" q256={q256} realises column rates {list(rates)}; the lane reads them on the "
            f"wire (runtime_contract.json native_extensions[{lane}].lane.requires."
            "column_rates) but its routed-expert launch reaches only column_rates_routed_moe "
            "on the target, so an expert stack at this rung is refused: no compact serving "
            "fallback remains. "
            "Re-plan the stack on a rung whose rate set is inside column_rates_routed_moe, "
            "or plan it as a dense structure, which the lane's one-table dense launch reads "
            "at every rate of column_rates.")
    elif any(refusal.startswith("column_rates") for refusal in refusals):
        notes = (
            f" q256={q256} is per-code root rate {float(root):.4f}, which bresenham_rate_schedule "
            f"realises as column rates {list(rates)} (runtime_contract.json "
            f"native_extensions[{lane}].lane.requires.column_rates). EVERY unit of a "
            "checkpoint at this rung would refuse the lane at load and be served by the "
            "fallback, so an artifact built to measure the lane would measure the "
            "fallback. Re-plan on a rung whose rate set is inside the published set: an "
            "integral root lands every column on one rate, and a "
            "fractional root mixes only the two rates bracketing it.")
    raise ValueError(
        f"tessera lane {lane!r} for {target}: grid {grid!r} at q256={q256} is refused -- "
        + "; ".join(refusals) + "." + notes + " " + still_legal)


def require_embedding_shape(grid, rows, columns, target):
    if grid not in ("BF16", "E4M3", "E2M1x2"):
        raise ValueError(f"{target}: unsupported embedding grid {grid}")
    if grid == "E2M1x2":
        if rows % 2:
            raise ValueError(f"{target}: incomplete E2M1x2 tuple in {rows} rows")
        try:
            require_column_groups(columns, GROUP_SIZE)
        except GrammarError as exc:
            raise ValueError(f"{target}: {exc}") from exc


def _validate_group(group: Mapping, family: str, target: str, *, byte_field: str,
                    experts: "int | None" = None) -> dict:
    """The geometry half of a scheme, for a dense module or one expert group.

    A dense module and a routed-MoE expert group are the SAME object at this
    level -- a stack of roles over one input width, at one rung per role,
    inside one ``tessera.fused`` container -- and the checks are therefore one
    function rather than two that could drift.  What differs is only the byte
    field's meaning, which is why the caller names it: a dense module declares
    ``wire_bytes``, the exact length of its one blob; an expert group declares
    ``wire_stride``, the width of the parameter row its E blobs are copied
    into, because their lengths differ per expert (the manifest's exact-ratio
    ``global_scale`` makes the blob length follow the data -- see
    ``tessera.moe_layout``) and no single number is every expert's length.
    """
    route = ROUTES[family]
    grid = group.get("grid")
    if grid not in route["grids"]:
        # The description comes off the route, not off an if-chain here: an
        # if-chain is a second place to remember, and the one that describes
        # every family it has not heard of as the family it was written for.
        raise ValueError(
            f"tessera target {target!r}: {family} holds {route['grid_kind']} grid "
            f"{route['grids']}, got {grid!r}")
    plane = group.get("plane")
    if plane not in route_planes(family):
        raise ValueError(
            f"tessera target {target!r}: {family} decodes the {route['plane']} scale plane to its "
            f"{route['tile']} tile; plane {group.get('plane')!r} has no {route['short']} tile")
    body = group.get("body")
    if body not in _BODIES:
        raise ValueError(f"tessera target {target!r}: body must be one of {_BODIES}, got {body!r}")
    if body != route["body"]:
        raise ValueError(
            f"tessera target {target!r}: {family} serves {route['body']} bodies; body {body!r} "
            f"has no {route['short']} tile")
    rows = _as_int(group, "rows", target)
    columns = _as_int(group, "columns", target)
    embedding = group.get("structure") == STRUCTURE_EMBEDDING and experts is None
    if not embedding and family != TESSERA_NVFP4:
        reason = mainloop_column_reason(family, columns)
        if reason is not None:
            raise ValueError(f"tessera target {target!r}: {reason}")
    wire = _as_int(group, byte_field, target)
    roles = group.get("roles")
    if (not isinstance(roles, (list, tuple)) or not roles
            or any(not (isinstance(r, (list, tuple)) and len(r) == 2 and isinstance(r[0], str)
                        and isinstance(r[1], int) and not isinstance(r[1], bool) and r[1] > 0)
                   for r in roles)):
        raise ValueError(
            f"tessera target {target!r}: roles must be a non-empty list of [name, rows] pairs, "
            f"got {roles!r}")
    if sum(r[1] for r in roles) != rows:
        raise ValueError(
            f"tessera target {target!r}: roles stack to {sum(r[1] for r in roles)} rows, the "
            f"scheme declares {rows}")
    if embedding or group.get("structure") == STRUCTURE_TIED_VOCAB:
        if len(roles) != 1 or roles[0][0] != "embed_tokens":
            raise ValueError(f"{target}: {group['structure']} requires one embed_tokens role")
        require_embedding_shape(grid, rows, columns, target)
    elif family == TESSERA_NVFP4:
        structure = STRUCTURE_ROUTED_MOE if experts is not None else STRUCTURE_DENSE
        for name, role_rows in roles:
            reason = e2m1_shape_reason(role_rows, columns, structure=structure, projection=name)
            if reason is not None:
                raise ValueError(f"tessera target {target!r} role {name!r}: {reason}")
    # AFTER the roles, because the rate is a per-ROLE fact and the roles are
    # what indexes it.  Every rung is put through the same gate the module-level
    # one used to be: a group is legal only when EVERY member's rate is one this
    # build's decoder publishes a read for.
    if experts is not None:
        matrix = _expert_role_rungs(group, experts, roles, family, target)
        if family == TESSERA_NVFP4:
            reason = e2m1_expert_rate_reason(matrix)
            if reason is not None:
                raise ValueError(f"tessera target {target!r}: {reason}")
        for e, row in enumerate(matrix):
            for (name, _role_rows), rung in zip(roles, row):
                _refuse_an_unreadable_rung(family, grid, rung,
                                           f"{target} expert {e} role {name!r}")
        rows_uniform = all(row == matrix[0] for row in matrix[1:])
        out = {
            "family": family, "grid": grid, "body": body, "plane": plane,
            # The declared shape, normalised: an int when the WHOLE stack is
            # one rung (as every checkpoint before #967 is), else the FIRST
            # expert's row as a per-role list.  ``role_q256`` is that row: the
            # monomorphic one the dense-cut readers and every pre-#967
            # consumer read.  A genuinely across-expert mixed stack carries
            # the full matrix beside them, and nothing else moves.
            "q256": matrix[0][0] if len({r for row in matrix for r in row}) == 1
            else list(matrix[0]),
            "role_q256": [int(r) for r in matrix[0]],
            "rows": rows, "columns": columns,
            byte_field: wire, "roles": [(str(n), int(r)) for n, r in roles],
        }
        if not rows_uniform:
            out["expert_role_q256"] = [[int(r) for r in row] for row in matrix]
        return out
    rungs = _rungs_for_roles(group, roles, target)
    for (name, _role_rows), rung in zip(roles, rungs):
        _refuse_an_unreadable_rung(family, grid, rung, f"{target} role {name!r}")
    uniform = len(set(rungs)) == 1
    return {
        "family": family, "grid": grid, "body": body, "plane": plane,
        # The declared shape, normalised: an int when the module is uniform (as
        # every checkpoint before #37 is), the per-role list when it is not.
        # ``role_q256`` is the monomorphic one a consumer should read.
        "q256": rungs[0] if uniform else list(rungs),
        "role_q256": [int(r) for r in rungs],
        "rows": rows, "columns": columns,
        byte_field: wire, "roles": [(str(n), int(r)) for n, r in roles],
    }


def require_activation_execution(declared: Mapping, target: str) -> None:
    operator = declared["activation_contract"]
    if operator != ROUTES[declared["family"]]["activation_contract"]:
        raise ValueError(f"{target}: no {declared['structure']} execution path for activation_contract {operator!r}")


def window_nvfp4_two_term(declared: Mapping, target: str, mode: str) -> bool:
    if declared["activation_contract"] == BF16_ACTIVATION_CONTRACT:
        return False
    return _window_two_term(declared, target, mode, NVFP4_T2)


def window_fp8_two_term(declared: Mapping, target: str, mode: str) -> bool:
    return _window_two_term(declared, target, mode, FP8_T2)


def _window_two_term(declared, target, mode, operator):
    if declared["activation_contract"] == operator:
        if mode != MODE_RESIDENT:
            raise ValueError(f"{target}: {operator} requires resident weights, got {mode!r}")
        return True
    require_activation_execution(declared, target)
    return False


#: Families with a test that serves the dense method through an LM head.
HEAD_FAMILIES = (TESSERA_FP8, TESSERA_BF16, TESSERA_NVFP4)


def require_head_scheme(scheme: Mapping, target: str, *, families=HEAD_FAMILIES) -> None:
    """Require a dense scheme in a supported LM head family."""
    family = scheme.get("family")
    if family not in families:
        raise ValueError(f"tessera target {target!r}: LM head family {family!r} must be one of {list(families)}")
    structure = scheme.get("structure", STRUCTURE_DENSE)
    if structure != STRUCTURE_DENSE:
        raise ValueError(f"tessera target {target!r}: LM head structure {structure!r} must be {STRUCTURE_DENSE!r}")
    padding = scheme.get("padding_rows", 0)
    if type(padding) is not int or padding != 0:
        raise ValueError(f"tessera target {target!r}: LM head padding_rows must be 0, got {padding!r}")


def require_head_geometry(scheme: Mapping, prefix: str, layer, *, families=HEAD_FAMILIES) -> None:
    """Refuse a head this route cannot serve."""
    require_head_scheme(scheme, prefix, families=families)
    try:
        org = int(layer.org_vocab_size)
        padded = int(layer.num_embeddings_padded)
        total = int(layer.num_embeddings)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(
            f"tessera target {prefix!r}: the LM head layer {type(layer).__name__} carries no "
            "vocabulary geometry (org_vocab_size, num_embeddings_padded, num_embeddings) "
            "before its quant method is chosen, so its padding cannot be checked.") from exc
    rows = int(scheme.get("rows", -1))
    if total != org or padded != org or rows != org:
        raise ValueError(
            f"tessera target {prefix!r}: the checkpoint declares a {rows}-row head, and vLLM "
            f"builds it with org_vocab_size={org}, num_embeddings={total} and "
            f"num_embeddings_padded={padded}. A Tessera head is served only unpadded and "
            "without added vocabulary: the padded rows would have to be on the wire, and "
            "nothing writes them.")


def require_head_source_shape(name, shape, config) -> None:
    if len(shape) != 2:
        raise ValueError(f"{name}: expected a rank-2 weight, got shape {shape}")
    text = config.get("text_config", config)
    expected = (text.get("vocab_size"), text.get("hidden_size"))
    if shape != expected or any(type(size) is not int or size <= 0 for size in expected):
        raise ValueError(f"{name}: shape {shape} requires (vocab_size, hidden_size) to match, got {expected}")


def require_head_admission(scheme, prefix, grid, source_shape, *, body, plane, span, window_bits,
                           fit_tp_size, target_platform, runtime_image, required_lanes, wire_facts) -> int:
    """Check the planned or parsed head and return its row count per rank."""
    from .contract import (PAYLOAD_FAMILY_BY_ROUTE, cached_serving_contract,
                           cell_covers_rung, cell_matches_runtime_image, format_entry, platform_backs,
                           require_lane_route)

    rows, columns = source_shape
    if type(fit_tp_size) is not int or fit_tp_size < 1:
        raise ValueError(f"{prefix}: --fit-tp-size {fit_tp_size!r} is not a tensor-parallel size")
    local_rows = vocab_parallel_rows(rows, fit_tp_size)
    require_head_geometry(
        scheme, prefix, SimpleNamespace(org_vocab_size=rows, num_embeddings=rows,
                                       num_embeddings_padded=local_rows * fit_tp_size),
    )
    if (scheme["source_rows"], scheme["columns"]) != source_shape:
        raise ValueError(f"{prefix}: wire source_rows and columns must match the source shape {source_shape}, "
                         f"got {(scheme['source_rows'], scheme['columns'])}")
    family = scheme["family"]
    q256, operator = scheme["q256"], scheme["activation_contract"]
    # A head is never K-sharded, so its K is the scheme's and the mainloop asks it as at load.
    reason = (dense_rank_shape_reason(family, local_rows, columns, activation_contract=operator,
                                      platform=target_platform) or mainloop_column_reason(family, columns))
    if reason is not None:
        raise ValueError(f"{prefix}: {reason}")
    contract = cached_serving_contract()
    refuse_unserveable_wire(grid.name, q256, body.name, plane.name,
                            family=family, span=span, target=prefix, contract=contract)
    for lane in required_lanes or ():
        require_lane_compatibility(lane, grid, q256, family=family,
                                   structure=STRUCTURE_DENSE, body=body, plane=plane,
                                   window_bits=window_bits, target=prefix, wire_facts=wire_facts, contract=contract,
                                   target_platform=target_platform, activation_contract=operator,
                                   dense_shape=(local_rows, columns))
    payload = PAYLOAD_FAMILY_BY_ROUTE[family]
    entry = format_entry(payload, contract)
    if (isinstance(target_platform, str) and target_platform in RDNA_REGDIRECT_PLATFORMS
            and not platform_backs(payload, target_platform, contract)):
        raise ValueError(f"{prefix}: platform {target_platform!r} does not back {payload} in runtime_contract.json")
    platforms = None if target_platform is None else frozenset((target_platform,))
    for cell in attested_cells(payload, STRUCTURE_DENSE, contract, platforms=platforms, activation_contract=operator):
        platform = cell["platform"]
        if (not cell_covers_rung(cell, q256, entry)
                or not cell_matches_runtime_image(cell, runtime_image, allow_portable=True)):
            continue
        if target_platform is None:
            try:
                for lane in required_lanes or ():
                    require_lane_route(lane, family, STRUCTURE_DENSE, prefix, contract,
                                       platform=platform, activation_contract=operator,
                                       dense_shape=(local_rows, columns))
            except ValueError:
                continue
        return local_rows
    scope = f" on {target_platform}" if target_platform is not None else ""
    lanes = f" and required lanes {list(required_lanes)!r}" if required_lanes else ""
    raise ValueError(f"{prefix}: no qualified dense cell{scope} in runtime_contract.json admits "
                     f"activation_contract {operator!r} for {payload} at q256={q256} "
                     f"with --partition-runtime-image={runtime_image!r}{lanes}")


def checked_activation_map(family, fields, target, contract=None):
    """Check each binding against the supplied contract or the local serving implementation."""
    from .contract import PAYLOAD_FAMILY_BY_ROUTE, cached_serving_contract

    bindings = module_activation_operators(family, fields, target)
    tied = fields.get("structure") == STRUCTURE_TIED_VOCAB
    if tied and family == TESSERA_NVFP4:
        for operator in bindings.values() if bindings else (fields.get("activation_contract"),):
            if operator in (NVFP4_T2, BF16_ACTIVATION_CONTRACT):
                raise ValueError(f"{target}: tied_vocab does not support activation_contract {operator!r}")
    if bindings:
        platforms = (contract if contract is not None else cached_serving_contract())["lane_eligibility"]["platforms"]
        payload = PAYLOAD_FAMILY_BY_ROUTE[family]
        for token, operator in bindings.items():
            # The tied projection takes the high term from the T2 quantizer on both backends.
            required = FP8_T2 if tied and operator == FP8_T1_UNFLOORED else operator
            if (contract is None and family == TESSERA_NVFP4 and operator == BF16_ACTIVATION_CONTRACT and not tied
                    and token in platforms and launch_pairs(family, platform=token, activation_contract=operator,
                                                           structure=fields.get("structure", STRUCTURE_DENSE),
                                                           include_experimental=True)):
                # Local RDNA dispatch support does not qualify an export or a runtime cell.
                continue
            if required not in platforms.get(token, {}).get("activation_contracts", {}).get(payload, ()):
                raise ValueError(f"{target}: platform {token!r} does not support {operator!r} for {payload}")
    return bindings


def _mx_widths(platform):
    if platform is None:
        return MX_SCALE_GROUP_KS
    return MX_BLACKWELL_TIER_KS if mx_tier(platform) == "blackwell" else MX_FP8_TIER_KS


def _require_mx_width(k, columns, allowed=MX_SCALE_GROUP_KS):
    if type(k) is not int or k not in allowed or columns <= 0 or columns % k:
        raise ValueError(f"MX scale_group_k must be in {allowed} and divide {columns} columns, got {k!r}")


def dense_scale_groups(scheme, columns, count, *, platform=None):
    """Bind each MX role to whole column blocks on all declared platforms."""
    raw = scheme.get("scale_group_k")
    widths = raw if isinstance(raw, list) else [raw] * count
    if len(widths) != count:
        raise ValueError("MX requires one scale_group_k per role")
    for k in widths:
        for token in (platform, *scheme.get("activation_operators", ())):
            _require_mx_width(k, columns, _mx_widths(token))
    return widths


def require_mx_classes(classes, hidden, intermediate, target, platform):
    from ..expert_classes import class_scale_group_reason

    allowed = _mx_widths(platform)
    if reason := class_scale_group_reason(classes, hidden, intermediate, allowed=allowed):
        raise ValueError(f"{target} {platform}: {reason}")
    if platform == "gfx1201" and any(len({c["scale_group_k"][g][0] for c in classes}) > 1 for g in MOE_GROUPS):
        raise ValueError(f"{target}: RDNA requires one MX scale_group_k per projection")


def validate_tessera_scheme(scheme: Mapping, target: str, *, lm_head: bool = False,
                            platform: str | None = None) -> dict:
    """Resolve a declared Tessera scheme without parsing the blob.

    Returns the normalised scheme; raises ``ValueError`` on anything no route
    can serve, at sidecar-parse time -- before a parameter exists.
    """
    if scheme.get("family") == TESSERA_MCW1:
        return validate_mcw1_scheme(scheme, target, lm_head=lm_head)
    if lm_head:
        require_head_scheme(scheme, target)
    family = scheme.get("family")
    if family not in TESSERA_FAMILIES:
        raise ValueError(
            f"tessera target {target!r}: family must be one of {TESSERA_FAMILIES}, got {family!r}")
    # A checkpoint written before the field existed is dense by construction:
    # every wire the plugin has ever served is one blob per vLLM Linear.
    structure = scheme.get("structure", STRUCTURE_DENSE)
    if structure not in (*STRUCTURES, STRUCTURE_EMBEDDING, STRUCTURE_TIED_VOCAB):
        raise ValueError(
            f"tessera target {target!r}: structure {structure!r} is not served; this plugin "
            f"serves {(*STRUCTURES, STRUCTURE_EMBEDDING, STRUCTURE_TIED_VOCAB)} today. No method is registered for this structure.")
    if structure == STRUCTURE_ROUTED_MOE:
        return validate_tessera_moe_scheme(scheme, target, platform=platform)
    missing = [f for f in _REQUIRED if f not in scheme]
    if missing:
        raise ValueError(
            f"tessera target {target!r}: scheme is missing {missing}; a Tessera scheme "
            "declares its route, grid, body, plane, rate, geometry, byte count and roles")
    declared = _validate_group(scheme, family, target, byte_field="wire_bytes")
    if "tp_axis" in scheme:
        declared["tp_axis"] = declared_tp_axis(scheme, target, vocab=lm_head)
    if "activation_operators" in scheme or structure == STRUCTURE_TIED_VOCAB:
        checked_activation_map(family, scheme, target)
    declared["activation_contract"] = module_activation_contract(family, scheme, target, platform=platform)
    if declared["plane"] == "MX":
        if structure == STRUCTURE_EMBEDDING:
            raise ValueError(f"{target}: embedding_gather cannot execute E4M3 MX")
        widths = dense_scale_groups(scheme, declared["columns"], len(declared["roles"]), platform=platform)
        declared.update(role_scale_group_k=widths, scale_group_k=widths[0] if len(set(widths)) == 1 else widths)
    elif family == TESSERA_FP8 and "scale_group_k" in scheme:
        raise ValueError(f"{target}: CHANNEL does not take scale_group_k")
    if structure == STRUCTURE_DENSE and "native_library" in scheme:
        declared["native_library"] = dense_native_library(family, scheme, target)
    if structure == STRUCTURE_TIED_VOCAB:
        if target != VOCAB_OWNER or declared["roles"] != [("embed_tokens", declared["rows"])]:
            raise ValueError(f"{target}: tied_vocab requires {VOCAB_OWNER} with one embed_tokens role")
        if "activation_contract" not in scheme and "activation_operators" not in scheme:
            raise ValueError(f"{target}: tied_vocab requires a supported explicit activation_contract")
        if declared["columns"] % 16:
            raise ValueError(f"{target}: tied_vocab requires complete 16-column groups on every platform")
    if "source_target" in scheme:
        declared["source_target"] = scheme["source_target"]
        if structure == STRUCTURE_DENSE:
            declared["bare_head_alias"] = scheme.get("bare_head_alias") is True
    declared["structure"] = structure
    return declared


def validate_tessera_moe_scheme(scheme: Mapping, target: str, *, platform: str | None = None) -> dict:
    """Resolve a routed-MoE scheme: E experts, two groups, one route.

    THE SHAPE, AND WHY IT IS NOT THE DENSE ONE.  A dense scheme describes one
    module: one blob, one exact byte count. An expert stack carries per-expert
    gate, up and down containers: ``w13`` stacks gate then up in the row order
    ``RoutedExperts._load_w13`` narrows to, and ``w2`` holds down. Their lengths
    differ by projection and expert. So the sidecar declares the two GROUPS
    and the expert count, and per group a ``wire_stride`` (the parameter row
    width every expert's blob is copied into) rather than a ``wire_bytes``.
    The true length of a blob is the blob's own, carried beside it
    (``tessera.moe_layout``) and re-checked by ``fused.parse_fused``, which
    refuses trailing bytes -- so a wrong length is a refusal, not a short read.

    ``family``, ``grid``, ``body`` and ``plane`` are MODULE facts and are
    declared once at the top; vLLM builds one quant method per expert stack, so
    the two groups cannot take different routes any more than a fused Linear's
    members can (``FUSED_MODULE_FIELDS``).  ``rows``, ``columns``, ``roles``
    and ``q256`` are per group, because the two groups have genuinely different
    geometry: ``w13`` is ``[2N, K]``, ``w2`` is ``[K, N]``.
    """
    family = scheme.get("family")
    if family not in TESSERA_FAMILIES:
        raise ValueError(
            f"tessera target {target!r}: family must be one of {TESSERA_FAMILIES}, got {family!r}")
    source_layout = scheme.get("source_layout", MOE_SOURCE_UNPACKED)
    if source_layout not in MOE_SOURCE_LAYOUTS:
        raise ValueError(
            f"tessera target {target!r}: source_layout must be one of "
            f"{MOE_SOURCE_LAYOUTS}, got {source_layout!r}. The source convention "
            "decides how packed expert weights are sliced before encoding; an "
            "unknown value cannot be reconstructed safely from the emitted wires.")
    experts = _as_int(scheme, "experts", target)
    groups = scheme.get("groups")
    if not isinstance(groups, Mapping):
        raise ValueError(
            f"tessera target {target!r}: a routed_moe scheme declares its two expert groups "
            f"under 'groups' ({list(MOE_GROUPS)}), got {type(groups).__name__}")
    if tuple(sorted(groups)) != tuple(sorted(MOE_GROUPS)):
        raise ValueError(
            f"tessera target {target!r}: a routed_moe scheme declares exactly the groups "
            f"{sorted(MOE_GROUPS)}, got {sorted(groups)}; the groups are the tiles vLLM's "
            "fused-MoE kernel reads, so a third group names a tile no kernel takes and a "
            "missing one names a tile with no bytes")
    shared = {k: scheme.get(k) for k in ("family", "grid", "body", "plane")}
    if "activation_operators" in scheme:
        checked_activation_map(family, scheme, target)
    operator = module_activation_contract(family, scheme, target, platform=platform)
    library = routed_native_library(family, scheme, target, platform=platform)
    declared_groups: dict[str, dict] = {}
    for name in MOE_GROUPS:
        group = groups[name]
        if not isinstance(group, Mapping):
            raise ValueError(
                f"tessera target {target!r}: group {name!r} must be a mapping, got "
                f"{type(group).__name__}")
        for field, value in shared.items():
            if field in group and group[field] != value:
                raise ValueError(
                    f"tessera target {target!r} group {name!r}: {field}={group[field]!r} "
                    f"disagrees with the module's {field}={value!r}. vLLM builds ONE quant "
                    f"method per expert stack, so {field} is a module fact "
                    "(scheme.FUSED_MODULE_FIELDS), not a per-group one")
        merged = dict(shared)
        merged.update(group)
        declared = _validate_group(merged, family, f"{target} group {name!r}",
                                   byte_field="wire_stride", experts=experts)
        if len(declared["roles"]) != MOE_GROUP_ROLES[name]:
            raise ValueError(
                f"tessera target {target!r} group {name!r}: {len(declared['roles'])} role(s) "
                f"{[r[0] for r in declared['roles']]}, expected {MOE_GROUP_ROLES[name]} -- the "
                f"group's members are exactly the shards the runtime loads into it "
                f"({MOE_GROUP_SHARDS[name]}, scheme.MOE_GROUP_SHARDS), in that row order")
        role_names = tuple(role for role, _ in declared["roles"])
        if role_names != MOE_GROUP_PROJECTIONS[name]:
            raise ValueError(
                f"tessera target {target!r} group {name!r}: roles {role_names} must be "
                f"{MOE_GROUP_PROJECTIONS[name]} in the runtime's row order")
        if name == "w13" and len({rows for _, rows in declared["roles"]}) != 1:
            raise ValueError(
                f"tessera target {target!r} group 'w13': role rows "
                f"{[rows for _, rows in declared['roles']]} must be equal halves; "
                "the runtime splits gate and up at N in its [2N, K] tile")
        if "tp_axis" in group:
            declared["tp_axis"] = declared_tp_axis(group, target, group=name)
        declared_groups[name] = declared
    if declared_groups["w13"]["rows"] != 2 * declared_groups["w2"]["columns"]:
        raise ValueError(
            f"tessera target {target!r}: w13 stacks {declared_groups['w13']['rows']} rows and w2 "
            f"takes {declared_groups['w2']['columns']} input columns; w13 is [2N, K] and w2 is "
            "[K, N] over the same expert, so w13's rows are twice w2's columns")
    if declared_groups["w13"]["columns"] != declared_groups["w2"]["rows"]:
        raise ValueError(
            f"tessera target {target!r}: w13 takes {declared_groups['w13']['columns']} input "
            f"columns and w2 stacks {declared_groups['w2']['rows']} rows; both are the model's "
            "hidden size, so they are one number")
    from tessera.expert_classes import class_scale_group_reason, normalize_expert_metadata, validate_gate_up_schedule

    matrices = {name: group.get("expert_role_q256", [group["role_q256"]] * experts)
                for name, group in declared_groups.items()}
    metadata = normalize_expert_metadata(
        scheme.get("expert_ids"), scheme.get("expert_classes"), matrices, target=target)
    classes = metadata["expert_classes"]
    if "scale_group_k" in scheme or any("scale_group_k" in g for g in groups.values()):
        raise ValueError(f"{target}: routed scale_group_k belongs in expert_classes")
    if shared["plane"] == "MX":
        if "scale_group_k" not in classes[0]:
            raise ValueError(f"{target}: MX requires scale_group_k on every expert class")
        for token in (platform, *scheme.get("activation_operators", ())):
            require_mx_classes(classes, declared_groups["w13"]["columns"], declared_groups["w2"]["columns"],
                               target, token)
    elif "scale_group_k" in classes[0]:
        if family != TESSERA_NVFP4:
            raise ValueError(f"{target}: scale_group_k requires TESSERA_NVFP4 or TESSERA_FP8 with plane MX")
        if reason := class_scale_group_reason(classes, declared_groups["w13"]["columns"], declared_groups["w2"]["columns"]):
            raise ValueError(f"{target}: {reason}")
    if family in (TESSERA_FP8, TESSERA_BF16) and shared["body"] == "WINDOW":
        for descriptor in classes:
            validate_gate_up_schedule(
                *descriptor["q256"]["w13"], declared_groups["w13"]["columns"],
                target=f"{target} class {descriptor['start']}:{descriptor['end']}")
    source_target = scheme.get("source_target", target)
    if not isinstance(source_target, str) or not source_target:
        raise ValueError(
            f"tessera target {target!r}: source_target must be a non-empty string, "
            f"got {source_target!r}")
    return {
        "family": family, "structure": STRUCTURE_ROUTED_MOE, "experts": experts,
        **metadata, "activation_contract": operator,
        "source_layout": source_layout, "native_library": library,
        "source_target": source_target,
        "grid": declared_groups["w13"]["grid"], "body": declared_groups["w13"]["body"],
        "plane": declared_groups["w13"]["plane"],
        "hidden_size": declared_groups["w13"]["columns"],
        "intermediate_size": declared_groups["w2"]["columns"],
        "groups": declared_groups,
    }


def _declared_members(blob: bytes, declared: Mapping, target: str,
                      expect_bytes: "int | None" = None):
    """The container's members against the declared role list, framing checked.

    Shared by the materialising and compact readers: the exact-length
    ``wire_bytes`` check (dense side), the fused framing, and the role list
    comparison are one question asked before either reader touches a unit.
    """
    from .. import fused

    if expect_bytes is not None and len(blob) != expect_bytes:
        raise ValueError(
            f"tessera target {target!r}: scheme declares wire_bytes={expect_bytes} but "
            f"the loaded blob is {len(blob)} bytes")
    members = fused.parse_fused(bytes(blob))
    if [(m.name, m.rows) for m in members] != declared["roles"]:
        raise ValueError(
            f"tessera target {target!r}: the container holds roles "
            f"{[(m.name, m.rows) for m in members]} but the scheme declares {declared['roles']}")
    return members


def _per_weight_q256(root: int, arity: int, target: str, name: str) -> int:
    """The sidecar rung, from the manifest's per-CODE root rate.

    The manifest's root rate is per CODE and a code covers ``arity`` weights
    (``export.encode_linear_planes`` writes ``q256 * grid.arity``); the scheme
    speaks per weight, as the exporter's CLI and ``wire_recipe`` do.  ONE home
    for the divisibility refusal the materialising reader and the compact one
    both apply.
    """
    if root % int(arity):
        raise ValueError(
            f"tessera target {target!r} role {name!r}: root_q256={root} is not a whole "
            f"per-weight rate over an arity-{int(arity)} grid")
    return root // int(arity)


def _role_expected(declared: Mapping, member, member_q256: int) -> dict:
    """What the sidecar promises THIS role -- its own rung, not the module's."""
    expected = {"grid": declared["grid"], "body": declared["body"], "plane": declared["plane"],
                "q256": int(member_q256), "rows": member.rows,
                "columns": declared["columns"],
                "span": ROUTES[declared["family"]]["span"]}
    if declared["family"] == TESSERA_NVFP4:
        expected["window_bits"] = ROUTES[TESSERA_NVFP4]["window_bits"]
    return expected


def _require_role_facts(actual: Mapping, expected: Mapping, target: str, name: str) -> None:
    """Refuse a wire whose byte facts are not the sidecar's declaration.

    ONE home for the comparison: the materialising reader builds ``actual``
    off a ``ParsedUnit`` and the compact reader off ``ParsedMetadata``
    (``unit_artifact.CompactWire.role_facts``), and both come through here, so
    the two can never describe one wire differently.  The sidecar carries no
    span field, so there is nothing to compare the wire's span against except
    the span the route itself reads: a span mismatch was refused nowhere until
    this comparison named it (neither ``validate_tessera_scheme`` nor the
    prepare gates checked it).
    """
    if actual != expected:
        raise ValueError(
            f"tessera target {target!r} role {name!r}: the wire is {actual} but the "
            f"sidecar scheme declares {expected}; refusing rather than serving bytes no "
            "receipt describes")


def _dense_unit_ids(source, roles):
    """Invert the exporter's ordered fusion and per-tensor row cuts."""
    parent, dot, owner = source.rpartition(".")
    prefix = parent + dot
    members = next((names for pattern, fused, names in (*FUSED, *GLM_FUSED)
                    if fused == owner and pattern.match(prefix + names[0] + ".weight")), None)
    if members is None:
        members = next((names for block, fused, names in QWEN4_FUSED
                        if fused == owner and parent.endswith("." + block)), (owner,))
    expected = {}
    for name in members:
        tensor = prefix + name + ".weight"
        if len(expected) < len(roles) and roles[len(expected)][0] == name:
            expected[name] = tensor
            continue
        start = index = 0
        while len(expected) < len(roles):
            role, rows = roles[len(expected)]
            if role != f"{name}.{index}":
                break
            expected[role] = f"{tensor}[{start}:{start + rows}]"
            start += rows
            index += 1
        if index < 2:
            raise ValueError(f"{source}: role order must follow {members}, got {roles}")
    if len(expected) != len(roles):
        raise ValueError(f"{source}: role order must follow {members}, got {roles}")
    return expected


def _parse_container(blob: bytes, declared: Mapping, target: str, device="cpu",
                     expect_bytes=None, *, compact=False, memo=None, shared_tables=None, rdna=False) -> list:
    """Check the same role facts and source identities for both readers.

    ``shared_tables`` (sha256 hex -> bytes) supplies a minor-9 member's ALPHABET."""
    from ..unit_codec import parse_compact_wire, parse_unit_artifact

    members = _declared_members(blob, declared, target, expect_bytes)
    source = declared.get("source_target")
    # A vocabulary's one embed_tokens role is the unit of its own weight, whatever its owner is named
    # (a dotless ``embed`` has no fused leaf for the dense inverse to read).
    vocab = declared.get("structure") in (STRUCTURE_EMBEDDING, STRUCTURE_TIED_VOCAB)
    expected = (None if source is None else {"embed_tokens": source + ".weight"} if vocab
                else _dense_unit_ids(source, declared["roles"]))
    parsed = []
    for index, (member, member_q256) in enumerate(zip(members, declared["role_q256"])):
        if compact:
            unit = parse_compact_wire(member.blob, device=device, name=member.name, memo=memo,
                                      shared_tables=shared_tables)
            meta = unit.metadata
        else:
            meta = unit = parse_unit_artifact(member.blob, device=device,
                                              shared_tables=shared_tables)
        manifest = meta.manifest
        geometry = manifest.geometry
        actual = {
            "grid": meta.grid.name, "body": meta.body.name,
            "plane": manifest.scale_plane.kind.name,
            "q256": _per_weight_q256(int(manifest.branch.root_q256),
                                     meta.grid.arity, target, member.name),
            "rows": geometry.rows, "columns": geometry.columns, "span": int(manifest.span),
        }
        if declared["family"] == TESSERA_NVFP4:
            actual["window_bits"] = int(manifest.window_bits)
            if "scale_group_k" in declared and geometry.half_weights != declared["scale_group_k"]:
                raise ValueError(f"{target}: {member.name} wire half_weights={geometry.half_weights} "
                                 f"differs from declared scale_group_k={declared['scale_group_k']}")
            if reason := scale_group_reason(geometry.columns, geometry.half_weights):
                raise ValueError(f"{target}: {member.name} {reason}")
        _require_role_facts(actual, _role_expected(declared, member, member_q256), target, member.name)
        if actual["plane"] == "MX":
            widths = declared.get("role_scale_group_k")
            k = widths[index] if widths is not None else declared.get("scale_group_k")
            _require_mx_width(k, geometry.columns)
            if geometry.group_weights != k:
                raise ValueError(f"{target}: {member.name} wire group_weights={geometry.group_weights} "
                                 f"differs from declared scale_group_k={k}")
        unit_id = manifest.branch.unit_id
        if "logical_expert" in declared:
            _require_expert_identity(unit_id, declared["logical_expert"], member.name,
                                     target, stack=declared.get("stack"))
        bare_head = (declared.get("bare_head_alias") and member.name == "lm_head"
                     and unit_id == "lm_head.weight")
        if expected is not None and unit_id != expected[member.name] and not bare_head:
            raise ValueError(f"{target}: {member.name} manifest unit_id {unit_id!r} must be "
                             f"{expected[member.name]!r}")
        parsed.append((member.name, unit))
    return parsed


def parse_tessera_blob_for_scheme(blob: bytes, scheme: Mapping, target: str, device="cpu", *, shared_tables=None) -> list:
    """Parse a module's fused container and refuse it unless it IS what the
    scheme declared.  Returns ``[(role, ParsedUnit)]`` in stacking order."""
    declared = validate_tessera_scheme(scheme, target)
    return _parse_container(blob, declared, target, device, expect_bytes=declared["wire_bytes"],
                            shared_tables=shared_tables)


def _require_expert_identity(unit_id: str, logical: int, role: str, target: str,
                             stack: "str | None" = None) -> None:
    """Refuse a container whose manifest names another stack, expert, or projection.

    The writer stamps each routed unit with its original checkpoint tensor,
    ``<stack>.<global expert>.<projection>[.weight]`` (``routed_role_wire``).
    The global expert id must match canonically in ASCII base-10 (rejecting
    leading zeros and non-ASCII Unicode digits), the projection must match
    after ``MOE_SHARD_PROJECTIONS`` canonicalization, and when ``stack`` is
    provided it must match the manifest's stack prefix so another layer's wire
    cannot load into this slot.
    """
    parts = unit_id.removesuffix(".weight").rsplit(".", 2)
    expected_expert = str(int(logical))
    if (len(parts) != 3 or not parts[0] or parts[1] != expected_expert
            or MOE_SHARD_PROJECTIONS.get(parts[2], parts[2]) != role
            or (stack is not None and parts[0] != stack)):
        where = f" of {stack!r}" if stack is not None else ""
        raise ValueError(
            f"tessera target {target!r}: the {role} container's manifest unit_id is "
            f"{unit_id!r}, not global expert {logical}'s {role}{where}. The storage "
            "slot holds another layer's, expert's, or projection's wire; refusing rather "
            "than serving its weights in this expert's place")


def parse_compact_blob_for_scheme(blob: bytes, scheme: Mapping, target: str,
                                  device="cuda", *, lm_head: bool = False, shared_tables=None, platform=None, rdna=False) -> list:
    """The compact twin of ``parse_tessera_blob_for_scheme``: a module's fused
    container, validated against the scheme it declares, with no weight plane
    expanded and no reference decode.  ``[(role, CompactWire)]``.

    (It imports ``unit_artifact``, which imports torch, so it lives here as a
    function and the module stays torch-free at import.)
    """
    declared = validate_tessera_scheme(scheme, target, lm_head=lm_head, platform=platform)
    return _parse_container(blob, declared, target, device, declared["wire_bytes"], compact=True,
                            shared_tables=shared_tables, rdna=rdna)


def parse_compact_tessera_expert_blob(blob: bytes, declared_role: Mapping, target: str,
                                      device="cpu", memo: "dict | None" = None,
                                      shared_tables=None, rdna=False) -> list:
    """The compact twin of ``parse_tessera_expert_blob``, signature for signature.

    ``declared_role`` is one entry of :func:`expert_role_declarations`.  The
    length check is the group's ``wire_stride`` (an expert's blob is as long as
    its own manifest made it) and ``fused.parse_fused`` is what refuses a blob
    that does not END where the caller said it does -- the same two checks, in
    the same order, with the same words as the materialising reader.  Returns
    ``[(role, CompactWire)]``.
    """
    stride = int(declared_role["wire_stride"])
    if len(blob) > stride:
        raise ValueError(
            f"tessera target {target!r}: the expert blob is {len(blob)} bytes, longer than the "
            f"group's declared wire_stride={stride} -- the parameter row it was copied into "
            "ends before the blob does, so this is truncated data rather than a shorter read")
    return _parse_container(blob, declared_role, target, device, compact=True, memo=memo,
                            shared_tables=shared_tables, rdna=rdna)


def expert_role_declarations(declared_group: Mapping, *,
                             expert: int = 0, logical: "int | None" = None,
                             stack: "str | None" = None, scale_group_k=None) -> "list[dict]":
    """One single-member declaration per projection, in the group's row order,
    resolved for ONE expert.

    A routed-MoE checkpoint stores ONE container per expert PROJECTION.  That
    is the granularity of the checkpoint's tensors, of ``RoutedExperts``' shard
    ids (``w1``/``w3``/``w2``, one call each) and of ``tessera.moe_layout``'s
    cells; the GROUP is how those containers stack into the tile the fused-MoE
    kernel reads, not a container of its own.  So the group's role list indexes
    containers, and each is checked as the single-member container it is --
    same ``_parse_container``, same refusals, one role at a time.

    ``expert`` resolves the rungs for that expert BEFORE any byte is validated
    and before any TP cut: a mixed per-unit stack (#967) carries its rungs in
    the group's ``expert_role_q256`` matrix, and the loader asks for expert e's
    row here so each container is checked against its own unit's declaration.
    Uniform groups resolve the same row for every storage expert. Mixed groups
    resolve the explicitly indexed storage row before any byte is validated.

    ``logical`` is the GLOBAL expert id the storage slot holds
    (``expert_ids[expert]``).  An intake passes it, and the compact reader
    then binds each container's manifest ``unit_id`` to that expert and
    projection, so a sibling's valid wire cannot fill the slot (tessera#2906).
    """
    matrix = declared_group.get("expert_role_q256")
    if matrix is not None:
        if not 0 <= int(expert) < len(matrix):
            raise ValueError(
                f"expert {expert} is outside the stack's {len(matrix)} declared expert(s); "
                "the declarations resolve one expert at a time, in expert order")
        row = matrix[int(expert)]
    else:
        # No matrix: the group's rungs are expert-invariant, so any expert
        # index resolves to the same row -- there is no per-expert fact to
        # bound here, and the caller's expert loop stays the authority.
        row = declared_group["role_q256"]
    out = []
    for i, ((name, rows), rung) in enumerate(zip(declared_group["roles"], row)):
        out.append({
            **({} if scale_group_k is None else {"scale_group_k": scale_group_k[i]}),
            "family": declared_group["family"], "grid": declared_group["grid"],
            "body": declared_group["body"], "plane": declared_group["plane"],
            "columns": declared_group["columns"], "rows": int(rows),
            "roles": [(str(name), int(rows))], "role_q256": [int(rung)],
            "q256": int(rung), "wire_stride": declared_group["wire_stride"],
            **({} if logical is None else {"logical_expert": int(logical)}),
            **({} if stack is None else {"stack": str(stack)}),
        })
    return out


def expert_group_q256(rungs) -> "int | list":
    """The sidecar spelling for a group's per-expert rung matrix.

    One writer-side answer to the three spellings the group gate reads: the
    scalar when every (expert, role) carries one rung, the shared row as a
    per-role list when every expert's row is the same, the ``[experts][roles]``
    matrix only when the rows genuinely differ.  The exporter emits through
    this and the loader reads through ``_expert_role_rungs``, so the spelling
    has one home and cannot drift into a second convention.
    """
    rows = [[int(r) for r in row] for row in rungs]
    if not rows:
        raise ValueError("a routed group's rung matrix needs at least one expert row")
    if len({r for row in rows for r in row}) == 1:
        return rows[0][0]
    if all(row == rows[0] for row in rows[1:]):
        return list(rows[0])
    return rows


def expert_rungs_mixed(declared_group: Mapping) -> bool:
    """Whether a normalised routed group's rungs differ across experts.

    The normalised shape answers directly: the matrix exists exactly when the
    expert rows differ, so the intake's size preallocation and the publication
    validator read this one predicate instead of restating the field's rule.
    """
    return declared_group.get("expert_role_q256") is not None


def stack_effective_rungs(declared: Mapping) -> "list[int]":
    """Every rung a routed stack's expert projections carry, sorted.

    The guard's question is the EFFECTIVE set, not any one spelling: an
    expert-major matrix, a per-role list, and group-level differences (w13 at
    one rung, w2 at another) all name real served schedules, and the fused
    gate/up launch needs one run table and stride for the whole stack.  One
    home for the gathering so the loader, the intake and any future gate read
    the same set.
    """
    rungs: set = set()
    experts = int(declared["experts"])
    for group in MOE_GROUPS:
        group_decl = declared["groups"][group]
        matrix = group_decl.get("expert_role_q256")
        rows = matrix if matrix is not None else [group_decl["role_q256"]] * experts
        for row in rows:
            rungs.update(int(r) for r in row)
    return sorted(rungs)


def parse_tessera_expert_blob(blob: bytes, declared_role: Mapping, target: str,
                              device="cpu", shared_tables=None) -> list:
    """One expert projection's container against the role the sidecar declared.

    ``declared_role`` is one entry of :func:`expert_role_declarations`.  The
    length check is the group's stride rather than an exact byte count -- an
    expert's blob is as long as its own manifest made it -- and
    ``fused.parse_fused`` is what refuses a blob that does not END where the
    caller said it does, which is the check that matters.
    """
    stride = int(declared_role["wire_stride"])
    if len(blob) > stride:
        raise ValueError(
            f"tessera target {target!r}: the expert blob is {len(blob)} bytes, longer than the "
            f"group's declared wire_stride={stride} -- the parameter row it was copied into "
            "ends before the blob does, so this is truncated data rather than a shorter read")
    return _parse_container(blob, declared_role, target, device, expect_bytes=None,
                            shared_tables=shared_tables)
