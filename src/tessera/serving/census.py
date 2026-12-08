"""Lane engagement: did the arm that requested a lane get any modules on it?

A route census (``tools/tessera_route_census.py``) reads the route record
every served Tessera module wrote and checks each one against the pair its
route owns.  That is a check on AGREEMENT, and agreement is exactly what a
void experiment produces: the streamed FP8 route's decode regime may report
the window-GEMV pair OR the materialised pair -- a rate-1 unit and a box with
no toolchain both legitimately fall back inside that regime -- so a serve in
which the GEMV lane prepared for *nothing* passes module by module.  Issue
#104 is what that costs.  Four censuses of the #91 reproduction logged 112 of
112 modules refusing the lane at load, every receipt recorded one route,
``decoder torch_window``, ``problems: []``, and the two arms of the experiment
were one lane state wearing two names.

So this module adds the question the per-module check cannot ask: **an arm
that requested a route and got zero units on it is a failed census.**  It is
a value, not a log line -- :func:`lane_engagement` returns a block a gate
reads (per phase, per lane, how many modules took it) plus the problems that
block implies -- and it is emitted whether or not anything was required, so a
receipt written without ``--require-lane`` still says how many modules took
each decoder instead of leaving it to be inferred from a histogram.

``all_required_engaged`` is deliberately three-valued: ``true``, ``false``, or
``null`` when the census was never told which lane the arm was built to
exercise.  A gate must be able to tell "nothing was required" from "everything
required was engaged", because the first is the state every receipt in the
#104 report was in.

Torch-free on purpose: the tool imports this inside a serving container, and
the tests exercise it on synthetic and replayed records with no GPU at all.
"""
from __future__ import annotations

import collections
from typing import Any, Mapping

from .contract import platform_expectation
from ..structure import STRUCTURE_EMBEDDING

__all__ = [
    "CELL_AGREEMENT_SCHEMA",
    "LANE_ENGAGEMENT_SCHEMA",
    "RANK_CENSUS_SCHEMA",
    "STRUCTURE_BY_RECORD_KIND",
    "cell_launch_agreement",
    "decoder_histogram",
    "join_rank_histograms",
    "lane_engagement",
    "phase_histogram",
    "platform_expectation",
    "rank_census_record",
]

#: Bumped when the block's shape changes.  A consumer keys on it.
LANE_ENGAGEMENT_SCHEMA = "tessera.lane-engagement/1"

#: Join a telemetry record to D41 cells for the same structure.
#: An unknown kind has no qualifying cell.
STRUCTURE_BY_RECORD_KIND = {"dense": "dense", "moe": "routed_moe", STRUCTURE_EMBEDDING: STRUCTURE_EMBEDDING}


def routed_group_problems(record, scheme, tp_size):
    """Compare each observed rank-local projection group with the checkpoint."""
    if "routed_groups" not in record:
        return []
    groups = record["routed_groups"]
    if not isinstance(groups, dict) or set(groups) != {"w13", "w2"}:
        return ["routed_groups must contain w13 and w2"]
    if not scheme or scheme.get("structure") != "routed_moe":
        return ["routed_groups has no declared routed stack"]
    problems = []
    for name, actual in groups.items():
        group = scheme["groups"][name]
        rows, columns = group["rows"], group["columns"]
        if name == "w13":
            rows, remainder = divmod(rows, tp_size)
        else:
            columns, remainder = divmod(columns, tp_size)
        expected = {"rows": rows, "columns": columns, "experts": scheme["experts"],
                    "members": [role for role, _ in group["roles"]]}
        if (remainder or actual != expected or any(type(actual[k]) is not int for k in ("rows", "columns", "experts"))):
            problems.append(f"{name} on TP{tp_size}: observed {actual!r}, declared {expected!r}")
    return problems


def decoder_histogram(records: Mapping[str, Mapping[str, Any]]) -> dict:
    """``decoder -> module count`` over one phase's route records.

    A record with no ``decoder`` is counted under ``""``: a route that stamped
    nothing is a hole in the observation, not an absence of routes, and it
    must not disappear into a total.
    """
    counts = collections.Counter(str(r.get("decoder") or "") for r in records.values())
    return dict(sorted(counts.items()))


def lane_engagement(records_by_phase: Mapping[str, Mapping[str, Mapping[str, Any]]],
                    *, required_lanes=(), lane_decoders: "Mapping[str, str] | None" = None,
                    refusals_by_phase: "Mapping[str, Mapping[str, str]] | None" = None,
                    contract: "Mapping[str, Any] | None" = None) -> "tuple[dict, list[str]]":
    """``(block, problems)`` for the lanes this arm was built to exercise.

    ``records_by_phase`` maps a census phase to that phase's Tessera route
    records, keyed by module name -- the records the census already filtered
    to Tessera policies.  ``required_lanes`` names lanes by the extension
    ``module_name_prefix`` the runtime contract publishes them under; the
    decoder each stamps is read from the contract (``lane.decoder``), never
    restated by the caller, so a lane rename fails at the contract rather than
    silently counting zero for a name nothing writes.  ``lane_decoders``
    overrides that resolution for a test with no packaged contract.

    ``refusals_by_phase`` maps a phase to ``{module: refusal}`` -- what the
    load path recorded when a lane could not prepare
    (``telemetry.read_lane_refusal``).  It is aggregated into the block so a
    receipt says WHY zero modules took the lane, which is the difference
    between "the lane is unreached" and "nobody looked".
    """
    required = tuple(dict.fromkeys(str(lane) for lane in required_lanes))
    if lane_decoders is None:
        from .contract import lane_decoder
        decoders = {lane: lane_decoder(lane, contract) for lane in required}
    else:
        missing = [lane for lane in required if lane not in lane_decoders]
        if missing:
            raise ValueError(f"no decoder given for required lane(s) {missing}")
        decoders = {lane: str(lane_decoders[lane]) for lane in required}

    problems: "list[str]" = []
    phases: "dict[str, dict]" = {}
    engaged_anywhere = {lane: 0 for lane in required}
    all_refusals: "collections.Counter[str]" = collections.Counter()
    modules_seen = 0
    for phase in sorted(records_by_phase):
        records = records_by_phase[phase]
        hist = decoder_histogram(records)
        engaged = {lane: int(hist.get(decoders[lane], 0)) for lane in required}
        for lane, n in engaged.items():
            engaged_anywhere[lane] = max(engaged_anywhere[lane], n)
        refusals = dict(sorted(collections.Counter(
            str(v) for v in (refusals_by_phase or {}).get(phase, {}).values()).items()))
        # A load-time refusal is a fact about the LOAD, not about a phase: the
        # tool hands the same {module: refusal} map to every phase, so summing
        # would report "224 of 112 modules refused" on a two-phase census.
        # Take the largest count each reason reached in any one phase.
        for reason, n in refusals.items():
            all_refusals[reason] = max(all_refusals[reason], n)
        modules_seen = max(modules_seen, len(records))
        phases[phase] = {
            "tessera_modules": len(records),
            "decoders": hist,
            "engaged_modules": engaged,
            "unengaged_required_lanes": [lane for lane, n in engaged.items() if n == 0],
            "lane_refusals": refusals,
        }

    # THE VERDICT IS OVER THE CENSUS, NOT OVER EACH PHASE.  A lane is one
    # launch inside a route and it owns a REGIME, not a serve: the window GEMV
    # decodes M <= 8 (``kernel_window_gemv.GEMV_MAX_M``), so a prefill that
    # takes the torch decode is the lane working as specified, not a hole.
    # Refusing per phase would have made every correct serve a failed census
    # and taught the next reader to ignore the field.  What cannot happen is
    # zero modules in EVERY phase: that arm measured the fallback throughout.
    for lane in required:
        if engaged_anywhere[lane]:
            continue
        reason = ""
        if all_refusals:
            worst = max(all_refusals.items(), key=lambda kv: kv[1])
            reason = (f" {worst[1]} of {modules_seen} module(s) recorded a load-time "
                      f"refusal, most commonly: {worst[0]}")
        per_phase = {phase: phases[phase]["decoders"] for phase in phases}
        problems.append(
            f"lane {lane!r} was REQUIRED and took 0 of {modules_seen} Tessera modules in "
            f"any phase (decoder {decoders[lane]!r}; observed {per_phase}). An arm that "
            "requested a route and got zero units on it measured the fallback, not the lane."
            + reason)

    block = {
        "schema": LANE_ENGAGEMENT_SCHEMA,
        "required_lanes": list(required),
        "required_decoders": dict(decoders),
        "phases": phases,
        "engaged_modules_max": dict(engaged_anywhere),
        # Three-valued on purpose: ``None`` means nobody said what to require.
        "all_required_engaged": (None if not required
                                 else all(n > 0 for n in engaged_anywhere.values())),
    }
    return block, problems


#: Bumped when the block's shape changes.  A consumer keys on it.
CELL_AGREEMENT_SCHEMA = "tessera.cell-launch-agreement/3"


def cell_launch_agreement(records_by_phase, *, cells, phase_regimes, platform,
                          rungs_by_module, families_by_route, structure="dense",
                          symbol_alias=None, runtime_image=None, execution_mode=None,
                          formats=None, kernel_build=None, activation_contract=None, graph_mode="none",
                          world_size: int = 1, tensor_parallel=None):
    """Every served record's launch against the CELL that covers it (#111).

    The lane-engagement block above asks whether a lane took any modules.  This
    asks the other half: does what the serve executed match what the contract
    says it executes?  Since lane_eligibility schema v4 a cell publishes
    ``executes`` -- the ``(symbol, decoder)`` launches the route makes at that
    cell's regime, residency and rungs -- so the question is answerable, and a
    receipt is where it has to be answered: the cell is DERIVED from the
    dispatch table, which proves the document agrees with the code, and only a
    serve proves the code agrees with the machine.

    The route and the residency come off the record's own ``policy`` field
    (``ROUTE:mode``) and ``families_by_route`` turns the route into the payload
    family a cell is keyed by (``contract.PAYLOAD_FAMILY_BY_ROUTE``), so the
    caller supplies the rung per module and the measured image/execution mode.
    Since lane schema v5, those runtime facts must match the cell's explicit
    scope. Missing context and cells without scope cover nothing; a global
    image pin is never borrowed. A module the table does not cover
    is counted as ``unattested`` and is NOT a problem: absence is the honest
    state a closed-world table has for a rung no receipt covered, and inventing a
    verdict from it is the failure the whole table is shaped to avoid.

    A record is joined to the cell of its (family, residency, regime) that
    COVERS its rung (``contract.cell_covers_rung``): a census rung, or, since
    lane schema v11, an allowable rung of one of the cell's run tables under
    the family's rule in ``formats`` (the ``formats[]`` rows of the contract
    ``cells`` came from; the packaged contract's by default).

    COMPILED RECORDS (tessera#702).  A Torch trace combines launches as
    ``a+b`` over symbolic M, so under ``graph_mode`` ``none`` a compiled dense
    record is unsupported and a compiled routed record joins only a
    single-launch cell.  Under ``graph_mode`` ``full_replay`` the serve ran no
    trace (compilation mode NONE): each record is the concrete launch a FULL
    graph captured, so it joins as an eager record does and its own shape is
    held to the regime (a shape that is not concrete is a problem, not a
    pass); a record with a combined pair stays unsupported.  Replay itself is
    the graph receipt's claim (``tessera.graph_receipt``), not this block's.

    Returns ``(block, problems)``.  ``agrees`` is three-valued for the same
    reason ``all_required_engaged`` is: ``None`` when no record was covered by
    any cell, so a gate can tell "nothing to check" from "everything checked".
    """
    from .contract import (cached_serving_contract, cell_activation_contract, cell_covers_rung,
                           cell_covers_world_size, cell_executes, cell_matches_runtime,
                           refuse_unevaluated_predicates)

    if type(world_size) is not int or world_size < 1:
        raise ValueError(f"world_size must be a positive integer, got {world_size!r}")
    if formats is None:
        formats = cached_serving_contract()["formats"]
    tp_block = (cached_serving_contract().get("tensor_parallel", {})
                if world_size > 1 and tensor_parallel is None else tensor_parallel)
    entries = {entry.get("family"): entry for entry in formats}
    from .scheme import eager_regime_problem

    runtime = {"image": runtime_image, "execution_mode": execution_mode}
    if kernel_build is not None:
        runtime["kernel_build"] = kernel_build
    if activation_contract is not None:
        runtime["activation_contract"] = activation_contract
    if graph_mode != "none":
        runtime["graph_mode"] = graph_mode
    if world_size != 1:
        runtime["world_size"] = world_size
    graph_only = execution_mode == "compiled" and graph_mode != "none"
    unsupported_reason = (
        "compiled dense route records combine shape-polymorphic launches; "
        "per-cell agreement is unsupported for this observation"
        if execution_mode == "compiled" and structure != "routed_moe" and not graph_only else None)
    by_regime = {}
    for cell in cells:
        if cell.get("platform") != platform or cell.get("structure") != structure:
            continue
        if (runtime_image is None and kernel_build is None) or execution_mode is None or "runtime" not in cell:
            continue
        operator = cell_activation_contract(cell)
        if not cell_matches_runtime(cell, image=runtime_image, execution_mode=execution_mode,
                                    kernel_build=kernel_build, graph_mode=graph_mode,
                                    activation_contract=operator if activation_contract is None else activation_contract):
            continue
        if not cell_covers_world_size(cell, world_size, tp_block):
            continue
        refuse_unevaluated_predicates(cell, f"lane_eligibility cell {cell.get('id')}")
        modes = _cell_modes(cell)
        for mode in modes:
            # Several cells may share a (family, residency, regime): a cell
            # that declares both residencies (the streamed dense E4M3 cells)
            # overlaps the resident cell of the same regime.  The LAST cell in
            # table order that covers the rung is the one joined, which is the
            # precedence the per-rung dict this replaced had.
            by_regime.setdefault((cell["family"], mode, cell["regime"], operator), []).append(cell)

    phases = {}
    problems = []
    covered_total = 0
    for phase, records in sorted(records_by_phase.items()):
        regime = phase_regimes.get(phase)
        counts = collections.Counter()
        covered = unattested = unsupported = 0
        for name, record in sorted(records.items()):
            # THE RECORD'S OWN STRUCTURE, CHECKED BEFORE ITS RUNG.  This block
            # is keyed to one structure and a record of another is not
            # something its cells can cover.  Explicit rather than left to the
            # accident that today a routed-expert stack's module name carries
            # no rung: the record is written at ``<prefix>.routed_experts``
            # while the checkpoint declares ``<prefix>``, and the day a caller
            # resolves rungs across that join (the census's
            # ``join_records_to_declared`` does exactly that join for the
            # family lookup) a DENSE cell would begin "covering" a stack that
            # executes vLLM's fused-MoE kernel -- reporting agreement, or a
            # disagreement, about a launch no cell in this contract publishes.
            if STRUCTURE_BY_RECORD_KIND.get(str(record.get("kind"))) != structure:
                unattested += 1
                continue
            if unsupported_reason:
                unattested += 1
                unsupported += 1
                continue
            policy = str(record.get("policy", ""))
            route, _, mode = policy.partition(":")
            family = families_by_route.get(route)
            rung = rungs_by_module.get(name)
            operator = record.get("contract", record.get("activation_contract", activation_contract))
            if operator is None:
                operator = cell_activation_contract({"family": family})
            cell = (None if rung is None or family is None
                    else next((c for c in reversed(by_regime.get((family, mode, regime, operator), ()))
                               if cell_covers_rung(c, int(rung), entries.get(family))), None))
            if cell is None:
                unattested += 1
                continue
            pair = (str(record.get("symbol")), str(record.get("decoder")))
            allowed = cell_executes(cell, q256=int(rung), entry=entries.get(family))
            if execution_mode == "compiled" and (
                    any("+" in item for item in pair) or (not graph_only and len(allowed) != 1)):
                # Only the routed single-launch observation can be joined to
                # a phase cell. A combined trace does not identify which of
                # its branches the driven phase executed.
                unattested += 1
                unsupported += 1
                continue
            if execution_mode == "eager" or graph_only:
                # THE PHASE LABEL IS NOT THE OBSERVATION.  The cell above was
                # selected by the regime this phase DECLARES; what the machine
                # ran is the record's own M, and the two are different facts.
                # Resident FP8 publishes one launch pair for both regimes, so
                # an eight-row forward filed under the decode phase agreed
                # with the decode cell and was counted as decode evidence
                # (#207).  A regime attestation is the shape that ran.
                why = eager_regime_problem(record.get("shape"), regime)
                if why is not None:
                    unattested += 1
                    problems.append(
                        f"{phase}: {name} is keyed to cell {cell['id']!r}, which covers regime "
                        f"{regime!r}, but {why}. The phase label is what the census asked for; "
                        "the record's shape is what the machine ran, and only the second "
                        "attests a regime.")
                    continue
            # THE RECORD'S OWN PLATFORM, AGAINST THE BLOCK'S (#457).  A cell
            # is keyed by platform and every cell in this block was selected
            # by ``platform`` above -- but until the route record carried one,
            # the only statement of which platform SERVED was the caller's
            # argument, read off the box the tool happened to run on.  A
            # gfx1151 serve and an sm_121 serve of the same artifact wrote
            # byte-identical records, so either could be joined to the sm_121
            # cell and reported as agreement.  A record that names a different
            # platform is a disagreement about what ran, not a launch to
            # check.  A record with no ``platform`` field predates the stamp
            # and says nothing; it is joined as before.
            served_on = record.get("platform")
            if served_on not in (None, "", platform):
                unattested += 1
                problems.append(
                    f"{phase}: {name} was served on platform {served_on!r} and is being "
                    f"checked against cells published for {platform!r}. A cell is keyed by "
                    "platform; joining a record across that key would attest a launch on "
                    "hardware no cell in this contract covers.")
                continue
            covered += 1
            counts[cell["id"]] += 1
            # The route may carry an observed backend suffix while a cell
            # publishes the runtime entry point. Preserve exact matching too:
            # a cell that explicitly pins a backend must not accept another.
            alias_pair = ((str(symbol_alias(pair[0])), pair[1])
                          if symbol_alias is not None else pair)
            if pair not in allowed and alias_pair not in allowed:
                problems.append(
                    f"{phase}: {name} executed {pair!r}, which cell {cell['id']!r} does not "
                    f"publish (it executes {sorted(allowed)!r}). The cell is what a producer "
                    "prices and a gate reads; a serve that disagrees with it means one of the "
                    "two is describing a runtime nobody ran.")
        covered_total += covered
        phases[phase] = {"regime": regime, "modules": len(records),
                         "covered_by_cell": covered, "unattested": unattested,
                         "unsupported_records": unsupported,
                         "cells": dict(sorted(counts.items()))}
    block = {"schema": CELL_AGREEMENT_SCHEMA, "platform": platform, "structure": structure,
             "runtime": runtime, "phases": phases,
             # A problem is a disagreement whether or not the record it was
             # raised on survived to be counted: a record refused for
             # attesting the wrong regime is NOT covered, and a block that
             # read ``None`` there would publish "nothing to check" over an
             # observation it had just refused.
             "agrees": False if problems else (None if not covered_total else True)}
    if unsupported_reason:
        block["unsupported_reason"] = unsupported_reason
    return block, problems


def _cell_modes(cell):
    """The residencies a cell's serve flags name.

    The published contract validates the flag strictly. This observation
    reader treats a missing ``TESSERA_SERVE_MODE=a|b`` flag as covering
    nothing rather than covering every residency.
    """
    head = "TESSERA_SERVE_MODE="
    for flag in cell.get("requires_serve_flags", ()):
        if str(flag).startswith(head):
            return tuple(str(flag)[len(head):].split("|"))
    return ()


#: Bumped when a per-rank record's shape changes.  A consumer keys on it.
RANK_CENSUS_SCHEMA = "tessera.rank-census/1"

#: The histogram keys a route is counted under.  One tuple, written once, so
#: the per-rank histogram and the joined one cannot count different things.
_ROUTE_KEY_FIELDS = ("policy", "symbol", "contract", "state", "kind", "decoder")


def phase_histogram(records: Mapping[str, Mapping[str, Any]], *, regime: str,
                    other_route_modules: int = 0) -> dict:
    """One phase's Tessera route records as the histogram a receipt publishes.

    ``records`` are the phase's TESSERA records only -- the census filters them
    by policy before it gets here, because a record from another quant method's
    route is observed and counted, never used as evidence for a Tessera regime.
    ``other_route_modules`` is that count, carried through so the two halves of
    one phase stay in one value.

    ``regime`` is the contract's word for the shape the phase drove
    (``contract.CENSUS_PHASE_REGIMES``), stamped here so a per-(family, regime)
    expectation can join the receipt to a cell without either side guessing the
    other's vocabulary.
    """
    counts = collections.Counter(
        tuple(r.get(field) for field in _ROUTE_KEY_FIELDS) for r in records.values())
    families = collections.Counter(str(r["policy"]).split(":")[0] for r in records.values())
    return {
        "regime": regime,
        "tessera_modules": len(records),
        "tessera_modules_by_family": dict(sorted(families.items())),
        "other_route_modules": int(other_route_modules),
        "routes": [dict(zip(_ROUTE_KEY_FIELDS, key), modules=n)
                   for key, n in sorted(counts.items(), key=lambda kv: tuple(map(str, kv[0])))],
        "shapes": sorted({str(r.get("shape")) for r in records.values()}),
    }


def join_rank_histograms(per_rank: "list[Mapping[str, Mapping[str, Any]]]") -> dict:
    """The joined histogram a receipt attests: the SUM over ranks, per phase.

    Each element of ``per_rank`` is one rank's ``{phase: histogram}``.  Every
    rank runs the same forward over its own shard of every module, so the ranks
    share module NAMES and share nothing else: a union of their records would
    report one served module as one module no matter how many ranks served it,
    and a receipt built that way would read identically at world size 1 and at
    world size 8.  The counts add; the shapes are a set union, because a
    column-parallel shard's N is its own.

    At one rank the result is that rank's histogram unchanged -- which is why a
    single-rank census still writes exactly the bytes it wrote before this
    function existed.

    Raises ``ValueError`` when the ranks disagree about which phases were
    driven or about a phase's regime: ranks that drove different shapes are not
    one observation, and summing them would publish a world size for a forward
    only some of it ran.
    """
    if not per_rank:
        raise ValueError("a census joins at least one rank; zero ranks answered")
    phases = list(per_rank[0])
    for rank, histograms in enumerate(per_rank[1:], start=1):
        if set(histograms) != set(phases):
            raise ValueError(
                f"rank {rank} drove phases {sorted(histograms)}, rank 0 drove {sorted(phases)}; "
                "ranks that drove different shapes are not one observation")
    joined = {}
    for phase in phases:
        regimes = {str(histograms[phase]["regime"]) for histograms in per_rank}
        if len(regimes) != 1:
            raise ValueError(f"phase {phase!r} was driven at regimes {sorted(regimes)} across "
                             "ranks; one phase is one regime")
        counts: "collections.Counter[tuple]" = collections.Counter()
        families: "collections.Counter[str]" = collections.Counter()
        shapes: set = set()
        modules = other = 0
        for histograms in per_rank:
            h = histograms[phase]
            modules += int(h["tessera_modules"])
            other += int(h.get("other_route_modules", 0))
            families.update({str(k): int(v) for k, v in h["tessera_modules_by_family"].items()})
            shapes.update(str(s) for s in h.get("shapes", ()))
            for route in h["routes"]:
                counts[tuple(route.get(field) for field in _ROUTE_KEY_FIELDS)] += int(
                    route["modules"])
        joined[phase] = {
            "regime": regimes.pop(),
            "tessera_modules": modules,
            "tessera_modules_by_family": dict(sorted(families.items())),
            "other_route_modules": other,
            "routes": [dict(zip(_ROUTE_KEY_FIELDS, key), modules=n)
                       for key, n in sorted(counts.items(), key=lambda kv: tuple(map(str, kv[0])))],
            "shapes": sorted(shapes),
        }
        total = sum(route["modules"] for route in joined[phase]["routes"])
        if total != modules:
            raise ValueError(
                f"phase {phase!r}: the joined routes count {total} modules and the ranks counted "
                f"{modules}; the joined histogram must be the sum over ranks")
    return joined


def rank_census_record(*, rank: int, world_size: int, node: str, platform_token: str,
                       runtime_image: "str | None", histogram: Mapping[str, Any],
                       device: "str | None" = None, local_rank: "int | None" = None,
                       lane_refusals: "Mapping[str, str] | None" = None,
                       records: "Mapping[str, Any] | None" = None) -> dict:
    """One rank's census record: who observed these routes, and where.

    A route record says what a module executed.  It does not say which rank's
    shard of that module executed it, which box that rank ran on, or how many
    ranks there were -- so at any world size above one, a receipt of route
    records alone cannot say what world it describes.  This is the missing
    half, and it is a value rather than a log line because the contract's
    world-size attestation reads it.

    ``platform_token`` and ``runtime_image`` are per rank on purpose: a two-box
    serve can straddle two platforms or two images, and a receipt that carried
    only the head's would name a scope half the world never had.
    """
    if type(rank) is not int or rank < 0:
        raise ValueError("rank must be a non-negative integer")
    if type(world_size) is not int or world_size <= 0:
        raise ValueError("world_size must be a positive integer")
    if rank >= world_size:
        raise ValueError(f"rank {rank} is outside a world of {world_size}")
    if not str(node).strip():
        raise ValueError("a rank record names the node it ran on")
    if not str(platform_token).strip():
        raise ValueError("a rank record names the platform token it served on; a census "
                         "without one is a receipt about nothing")
    return {
        "schema": RANK_CENSUS_SCHEMA,
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "node": str(node),
        "device": device,
        "platform_token": str(platform_token),
        "runtime_image": runtime_image,
        "histogram": dict(histogram),
        "lane_refusals": dict(lane_refusals or {}),
        "records": dict(records or {}),
    }
