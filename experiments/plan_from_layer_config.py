#!/usr/bin/env python
"""Turn a PrismaQuant ``layer_config.json`` into the Tessera exporter's ``--plan-json``.

PrismaQuant's allocator writes a per-Linear assignment keyed by *qname*
(``model.layers.0.mlp.gate_proj``) carrying ``tessera_format`` in the
``TESSERA_<BASE>_K<arity>_R<rung>`` spelling.  ``export_tessera_serving.py``
wants a per-*tensor* plan (``model.layers.0.mlp.gate_proj.weight``) whose value
is ``{"grid": ..., "q256": ...}`` or the string ``"BF16"``.  This script is the
only place that translation lives, and it does three jobs beyond renaming:

**It refuses what cannot be served in one checkpoint.**  A non-Tessera
*quantised* choice (NVFP4, FP8_DYNAMIC, ...) has no route in the Tessera plugin,
so a plan that mixed one in would either be dropped silently by the exporter's
``unknown`` check or exported as something the allocator did not choose.  Those
are counted and refused by name.  A BF16 choice is not a refusal -- it is a
plain BF16 module, which is exactly what the exporter's passthrough does.

**It checks the fused-group invariant before the exporter does.**  vLLM builds
ONE method per fused module, so ``q/k/v`` must agree on what that method is
built FROM -- the family, and with it the grid, the body and the scale plane --
and so must ``gate/up``.  That set is
``export_tessera_serving.module_scheme_key``, and this script imports it rather
than restating it, so the plan-time check and the export-time check cannot
drift into describing two different sets again.  The exporter's answer to a
disagreement is to pass the whole group through as BF16 and print it; that is
the right answer at export time and the wrong thing to discover after a
20-minute encode, so a disagreement is reported here, up front, with the
members and their rungs.

**The RATE is not part of that invariant** (#37).  Every decoder in
``tessera.serving`` reads a role from that role's OWN manifest -- the FP8 route
calls ``prepare_window``/``materialize_fp8`` per role, the NVFP4 route carries a
per-role rate/arity/memory into ``_nvfp4_decode_span2_out`` -- the exporter
writes a per-role ``q256`` list into the module's scheme, and the runtime
publishes the rule as a value a producer reads
(``runtime_contract.json``'s ``fused_module.fields``, contract v6).  So the case
a **per-member (mink) allocation** lands in -- PrismaQuant's group knapsack
gives one family per fused group and a rate per member -- is planned and
encoded as allocated, member by member.  This file used to refuse it on the
premise that "this serving path cannot express it".  That premise was false,
and the refusal cost the allocator's chosen point its Tessera export.

What has NOT changed is that no single rate for a group is derivable from the
objective: the members' rates differ precisely because their sensitivities do,
and min / bytes-weighted / max are all taste, not arithmetic.  That reasoning is
now the reason this script does not NEED such a rate -- it plans each member at
the rung the DP chose.  Rounding a group to one rate is still not something
this file does.

A disagreement that REMAINS -- two members on different families, grids, bodies
or planes, or a member the allocation never priced -- is still refused by
default, because it is still one vLLM method and there is still no way to decode
two routes into one tile.  ``--allow-fused-disagreement`` is for the operator
who wants the plan anyway, and what it writes is the plan that will **serve**:
every member of a disagreeing group is named ``"BF16"``, dropped from the unit
table and the charged-bits total, and the demotion is recorded
(``fused_disagreements[].planned_as``, ``totals.demoted_to_bf16_params``).
Before that, the plan named Tessera rungs for members the exporter was about to
pass through, and the sidecar priced them as Tessera -- a three-to-four-fold
under-report in the one currency the byte budget is spent in, produced by the
file whose stated job is that the bytes served are the bytes priced.

A whole-GROUP option name (``TESSERA_E4M3_K1_G3``) is still refused by name: it
names a family and an option index, not the rung each member took, so nothing
in it says what to encode.  PrismaQuant is meant to have expanded it to its
members' own rungs before the assignment was written, and those rungs are
exactly what this script now carries through.

**It says whether the plan covers the model.**  A PrismaQuant campaign may price
a *subset* -- ``--layer-stride 28`` prices decoder layer 0 and nothing else --
and an allocation over 7 of 197 Linears exports to a checkpoint that is 96%
BF16.  Two modes, and neither is the default guess:

* ``--cover as-allocated`` plans exactly the units the allocation names, and
  names every other body Linear ``"BF16"`` **explicitly** -- silence is not
  BF16, it is the exporter's ``--grid``/``--q256`` default, which is a 4-bit
  rung.  This is the allocation, unextrapolated.
* ``--cover broadcast-by-role`` applies the allocation's per-ROLE assignment at
  every depth.  This is an EXTRAPOLATION and is stamped as one in the sidecar
  (``coverage.mode``, ``coverage.extrapolated: true``): the allocator priced one
  layer and nothing here says the same rate is right at depth 27.  It is
  refused unless the allocation is single-layer, selects only decoder-layer
  units (selections outside decoder layers such as vision or ``lm_head``
  require ``--cover as-allocated``), and every target layer's shape for that
  role matches the priced one, because a broadcast across differing shapes is a
  different rate (the CHANNEL plane amortises over rows).

The sidecar ``<out>.provenance.json`` carries the source path, the allocation's
own ``__prismaquant__`` block, the coverage decision, and a per-unit table with
each unit's shape, rung, wire bytes as PrismaQuant charged them
(``prismaquant.tessera_formats.artifact_bpp``, when ``--prismaquant`` points at
a tree that has it) and the totals.  That table is what an export is checked
against: the bytes served must be the bytes priced.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from tessera.control import (  # noqa: E402
    control_block,
    grid_for_name,
    selection_requirement,
    uniform_control,
    units_from_plan,
)
from tessera.errors import TesseraError  # noqa: E402
from _accounting_source import accountant  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_tessera_serving import (  # noqa: E402
    BODY_LAYER, MOE_ROUTER, VISION_LINEAR, MOE_SOURCE_UNPACKED, body_layer, expert_stacks,
    family_for, module_scheme_key,
    packed_expert_stacks, project_expert_plan, quantizable,
)
from tessera.metadata import fused_module  # noqa: E402
from tessera.checkpoint_identity import SOURCE_ROSTER_FIELDS, source_roster_identity  # noqa: E402

#: ``TESSERA_<BASE>_K<arity>_R<rung>`` -- the allocator's format spelling.
FORMAT = re.compile(r"^TESSERA_(?P<base>[A-Z0-9]+)_K(?P<arity>\d+)_R(?P<rung>\d+)$")
FAMILY = re.compile(r"^TESSERA_(?P<base>[A-Z0-9]+)_K(?P<arity>\d+)$")
#: ``TESSERA_<BASE>_K<arity>_G<n>`` -- a whole fused GROUP at one family with a
#: rung per member, the option PrismaQuant's group knapsack builds.  It is not a
#: rung and there is no rate it could stand for, so it is named here in order to
#: be refused by name: ``expand_fused_sibling_assignment`` is supposed to have
#: replaced it with the members' own rungs before an assignment is written, and
#: one that reaches a plan means that expansion did not happen.
GROUP = re.compile(r"^TESSERA_(?P<base>[A-Z0-9]+)_K(?P<arity>\d+)_G(?P<option>\d+)$")

#: What the allocator may pick that is not a Tessera wire and is still fine.
BF16_CHOICES = {"BF16", "bfloat16", "bf16"}


class PlanError(SystemExit):
    pass


def grid_of(family: str) -> str:
    """``TESSERA_E4M3_K1 -> "E4M3"``, ``TESSERA_E2M1_K2 -> "E2M1x2"``.

    The exporter's ``--grid`` vocabulary spells arity as an ``xN`` suffix and
    arity 1 as a bare base, which is the same object under a different name.
    """
    match = FAMILY.fullmatch(family)
    if not match:
        raise PlanError(f"not a Tessera family name: {family!r}")
    arity = int(match.group("arity"))
    return match.group("base") + ("" if arity == 1 else f"x{arity}")


def parse_entry(qname: str, entry) -> tuple:
    """``(kind, payload)``: ``("tessera", (grid, q256))``, ``("bf16", None)`` or ``("other", label)``."""
    if isinstance(entry, str):
        if entry in BF16_CHOICES:
            return ("bf16", None)
        if not entry.startswith("TESSERA_"):
            return ("other", entry)
        entry = {"tessera_format": entry}
    if not isinstance(entry, dict):
        raise PlanError(f"{qname}: unreadable layer_config entry {entry!r}")
    fmt = entry.get("tessera_format")
    if fmt:
        if GROUP.fullmatch(fmt):
            raise PlanError(
                f"{qname}: {fmt!r} is a whole-GROUP option (one family, a rung per member), "
                "not a rung, and there is no single rate it could stand for -- the members "
                "have different shapes and different sensitivities, which is the entire "
                "reason the option exists.  PrismaQuant expands it to its members' own rungs "
                "in expand_fused_sibling_assignment before writing an assignment; a plan that "
                "still carries the group name means that expansion did not run.  Re-export "
                "the layer_config from an allocator that expands it.")
        match = FORMAT.fullmatch(fmt)
        if not match:
            raise PlanError(f"{qname}: {fmt!r} is not the TESSERA_<BASE>_K<arity>_R<rung> spelling")
        family = f"TESSERA_{match.group('base')}_K{match.group('arity')}"
        declared = entry.get("tessera_family")
        if declared and declared != family:
            raise PlanError(f"{qname}: tessera_family {declared!r} disagrees with tessera_format {fmt!r}")
        rung = int(match.group("rung"))
        body_q256 = entry.get("tessera_body_rate_q256")
        if body_q256 is not None and int(body_q256) != rung:
            raise PlanError(f"{qname}: tessera_body_rate_q256 {body_q256} disagrees with {fmt!r}")
        return ("tessera", (grid_of(family), rung, family))
    label = entry.get("data_type") or entry.get("format") or entry.get("bits")
    if str(label) in BF16_CHOICES:
        return ("bf16", None)
    return ("other", str(label))


def refuse_non_tessera_choices(other: dict) -> None:
    """One home for the refusal of a quantised choice no Tessera wire serves."""
    if not other:
        return
    counts = collections.Counter(other.values())
    sample = sorted(other)[:5]
    raise PlanError(
        f"{len(other)} unit(s) carry a non-Tessera QUANTISED choice "
        f"({dict(counts)}); the Tessera plugin serves TESSERA_* wires only, so one "
        f"checkpoint cannot hold these and a Tessera wire at the same time.  Units, "
        f"first five: {sample}.  BF16 is not in this count -- a BF16 choice is a plain "
        f"BF16 module and is planned as one.")


def carried_projection(config: dict):
    """The carried expert projection, schema-checked, or ``None`` without one."""
    carried = (config.get("__prismaquant__") or {}).get("tessera_expert_projection")
    if carried is None:
        return None
    if not isinstance(carried, dict) or carried.get("schema") != "prismaquant.tessera_expert_projection.v1":
        raise PlanError("unreadable carried Tessera expert projection")
    producer = carried.get("producer", {})
    request = carried.get("request")
    if not isinstance(request, dict) or producer.get("schema") != "tessera.expert_projection.v1":
        raise PlanError("carried projection lacks the producer request/answer")
    return carried


def refuse_before_source(config: dict, research_input) -> None:
    """Every refusal the layer_config and explicit inputs decide on their own.

    Runs before the planner opens the source checkpoint, so a plan that cannot
    be written fails in seconds, not after a pass over the source.  The GLM-5.3
    A4 control read all 642.7 GB of its checkpoint and then refused on its
    research MoE target, which these inputs alone decide (tessera#523).  The
    checks that need the source still run where they did.
    """
    carried_projection(config)
    choices = {qname: parse_entry(qname, entry) for qname, entry in config.items()
               if not qname.startswith("__")}
    refuse_non_tessera_choices({qname: payload for qname, (kind, payload) in choices.items()
                                if kind == "other"})
    if research_input is None:
        return
    # A selected stack's scheme is the scheme of the allocation entries for its
    # members, so no such entry means ``require_targets`` below cannot pass.
    # An allocation with no Tessera entry at all is left to that call, which
    # names the missing routed target itself.
    schemes = [{"family": family_for(grid_for_name(payload[0])), "grid": payload[0]}
               for kind, payload in choices.values() if kind == "tessera"]
    if schemes and not any(research_input.config.applies_to(scheme) for scheme in schemes):
        raise PlanError("research_selected_moe names no routed target it serves "
                        "(TESSERA_FP8/E4M3 or TESSERA_BF16/BF16): no allocation entry takes "
                        "either, so no planned expert stack can")


def body_weights(model: Path) -> dict:
    """Producer-classified dense and unpacked logical body weights."""
    _shards, dense, _packed, routed = quantizable(model)
    shapes = {**dense, **routed}
    if not shapes:
        raise PlanError(f"no 2-D body weight tensors in {model}")
    return shapes


def model_plan_context(model: Path, config: dict):
    """Use the exporter's classification and its carried projection, never guess slices."""
    selected = {name + ".weight" for name in config if not name.startswith("__")}
    _shards, dense, packed, routed = quantizable(model, selected=selected)
    stacks = expert_stacks(routed)
    packed_stacks = packed_expert_stacks(packed)
    if set(stacks) & set(packed_stacks):
        raise PlanError("expert stack appears in both packed and unpacked source layouts")
    shapes = {**dense, **routed}
    members = {stack: [name for expert in experts.values() for name, _shape in expert.values()]
               for stack, experts in stacks.items()}
    layouts = {stack: MOE_SOURCE_UNPACKED for stack in stacks}
    carried = carried_projection(config)
    if carried is not None:
        producer, request = carried["producer"], carried["request"]
        # Bind the projection to this checkpoint's config and tensor roster,
        # not its payload digests: every output below is recomputed from
        # headers and config.json, and the exporter's partition stamps, their
        # merge and the cached-unit intake bind the bytes they read
        # (tessera#523).  Hashing the payloads here read the whole checkpoint
        # before planning started.
        source = producer.get("source")
        if (not isinstance(source, dict)
                or {field: source.get(field) for field in SOURCE_ROSTER_FIELDS}
                != source_roster_identity(model)):
            raise PlanError("carried expert projection source identity disagrees with this checkpoint")
        current = project_expert_plan({**dense, **packed, **routed},
                    json.loads((model / "config.json").read_text()), request)
        if current["stacks"] != producer.get("stacks"):
            raise PlanError("carried expert projection disagrees with the producer's current source projection")
        bindings = carried.get("stacks")
        if not isinstance(bindings, dict) or set(bindings) != set(current["stacks"]):
            raise PlanError("carried projection stack binding does not cover its producer answer")
        for stack, projected in current["stacks"].items():
            expected = {unit["tensor"][:-len(".weight")]:
                        {key: value for key, value in unit.items() if key != "wire"}
                        for unit in projected["units"]}
            if bindings[stack] != expected:
                raise PlanError(f"{stack}: carried unit binding disagrees with the producer projection")
            members[stack] = [unit["tensor"] for unit in projected["units"]]
            layouts[stack] = projected["source_layout"]
            shapes.update({unit["tensor"]: (unit["rows"], unit["cols"])
                           for unit in projected["units"]})
    # An unallocated packed stack is an explicit passthrough. Quantized logical
    # units require the producer projection above to put them in the shape table.
    for stack in packed_stacks:
        members.setdefault(stack, [])
    return shapes, members, layouts


def stack_plan(plan: dict, members: dict, layouts: dict) -> dict:
    """Replace logical leaves only when the whole stack has one exact choice."""
    result = dict(plan)
    for stack, tensors in sorted(members.items()):
        choices = [result.pop(tensor) for tensor in tensors]
        choice = choices[0] if choices else "BF16"
        if any(value != choice for value in choices):
            raise PlanError(f"{stack}: the producer serves the whole stack at one exact rung; "
                            "mixed Tessera/BF16 choices or differing rungs cannot be exported")
        result[stack] = (dict(choice, source_layout=layouts[stack])
                         if isinstance(choice, dict) else choice)
    return result


def role_of(qname: str) -> str:
    return qname.rsplit(".", 1)[-1]


def layer_of(qname: str) -> int | None:
    if VISION_LINEAR.fullmatch(qname + ".weight"):
        return None
    return body_layer(qname + ".weight")


def fused_key(qname: str, architecture: str | None = None, *, model_config=None, tensor_names=None):
    """``(fused module qname, ordered member qnames)`` or ``None``.

    ``architecture`` is the model's HF ``architectures[0]``, passed through
    to the exporter's rule so an architecture whose q/k/v stay separate
    Linears (``tessera.metadata.SEPARATE_QKV_ARCHITECTURES``, tessera#706)
    is not checked against a ``qkv_proj`` group vLLM never builds.

    Delegated to ``tessera.metadata.fused_module`` -- the producer metadata owns
    the roster of source leaves vLLM merges into one module (q/k/v, every
    non-routed gate/up including ``mlp.shared_experts``, LFM's dense
    ``feed_forward.w1/w3`` -> ``w13``), and a restatement here is how this
    converter came to check the fused invariant on two of those groups and
    skip the rest (tessera#211).  One rule, one home.
    """
    fused = fused_module(qname + ".weight", architecture, config=model_config, tensor_names=tensor_names)
    if fused is None:
        return None
    module, members = fused
    return module, tuple(member[: -len(".weight")] for member in members)


def charged_bits(prismaquant: "Path | None", family: str, rung: int, shape) -> "Fraction | None":
    """PrismaQuant's own charged wire bits for this unit, or ``None`` if unavailable.

    The allocator's byte budget is spent in this currency, so it is the number
    an export must reproduce.  Imported from the PrismaQuant tree rather than
    reimplemented: two accountings of one wire is the drift this check exists
    to catch.
    """
    if prismaquant is None:
        return None
    artifact_bpp = accountant(prismaquant).artifact_bpp
    rows, cols = shape
    return Fraction(artifact_bpp(family, rung, shape=(rows, cols))) * rows * cols


def uniform_control_block(plan: dict, shapes: dict, *, rule: str = "nearest"):
    """The byte-matched uniform arm this plan has to beat, as a record.

    An allocation over a rate axis is a *claim* -- that choosing rungs beats
    spending the same bytes at one rung -- and on 2026-09-02 that claim was
    false by 2.00x while every other check in the pipeline passed.  So the
    sidecar carries the arm that tests it, priced but not served, next to the
    bpp (tessera#3, principle 12).

    It records rather than refuses: the converter's job is to write the plan it
    was given, and a plan whose control cannot be byte-matched (two families,
    or the 0.241-bpp hole below the E2M1x2 coset cap) is still a plan.  What it
    must never do is stay silent about it, so the reason lands in the block.
    ``python -m tessera.uniform_control`` is where the match is *asserted*, because
    that is where the arm you would actually build gets written.
    """
    try:
        units = units_from_plan(plan, shapes)
        control = uniform_control(units, rule=rule, assert_match=False)
    except TesseraError as exc:
        return {"schema": "tessera.uniform_control.v1", "built": False,
                "refusal": str(exc)}
    block = control_block(control)
    block["built"] = True
    return block


def build(config: dict, shapes: dict, *, cover: str, allow_disagreement: bool,
          prismaquant: "Path | None", control_rule: str = "nearest",
          with_control: bool = True, architecture: str | None = None, model_config=None):
    """``architecture`` is the model's HF ``architectures[0]`` (``None``
    keeps the exporter's name-only fused rule); ``main`` reads it from the
    model's ``config.json``.
    """
    meta = config.get("__prismaquant__")
    assignment = {k: v for k, v in config.items() if not k.startswith("__")}
    if not assignment:
        raise PlanError("layer_config names no units")

    tessera, bf16, other = {}, [], {}
    for qname, entry in sorted(assignment.items()):
        kind, payload = parse_entry(qname, entry)
        if kind == "tessera":
            tessera[qname] = payload
        elif kind == "bf16":
            bf16.append(qname)
        else:
            other[qname] = payload
    refuse_non_tessera_choices(other)

    priced_layers = sorted({layer_of(q) for q in tessera if ".layers." in q}
                           | {layer_of(q) for q in bf16 if ".layers." in q})
    all_layers = sorted({layer_of(t[: -len(".weight")]) for t in shapes if ".layers." in t})

    plan, units, broadcast_from = {}, [], None
    if cover == "as-allocated":
        chosen = dict(tessera)
        for qname in bf16:
            plan[qname + ".weight"] = "BF16"
    elif cover == "broadcast-by-role":
        non_layer = sorted(name for name in assignment if BODY_LAYER.match(name) is None)
        if non_layer:
            raise PlanError(
                f"selections outside decoder layers require --cover as-allocated: {', '.join(non_layer)}")
        if len(priced_layers) != 1:
            raise PlanError(
                f"--cover broadcast-by-role needs a single-layer allocation to broadcast; this "
                f"one names layers {priced_layers}.  Broadcasting a multi-layer allocation would "
                f"have to invent a rule for which layer's rate wins.")
        broadcast_from = priced_layers[0]
        by_role = {role_of(q): payload for q, payload in tessera.items()}
        bf16_roles = {role_of(q) for q in bf16}
        chosen = {}
        for tensor, shape in shapes.items():
            qname = tensor[: -len(".weight")]
            role = role_of(qname)
            source = f"model.layers.{broadcast_from}.{qname.split('.', 3)[3]}.weight"
            if role in bf16_roles and role not in by_role:
                plan[tensor] = "BF16"
                continue
            if role not in by_role:
                plan[tensor] = "BF16"        # unpriced role: say BF16, do not assume it
                continue
            if source in shapes and shapes[source] != shape:
                raise PlanError(
                    f"{qname} is {shape} but the priced {source} is {shapes[source]}; a rung is "
                    f"a rate on a SHAPE (the CHANNEL plane amortises over rows), so broadcasting "
                    f"it onto a different shape would be a different rate.  Use "
                    f"--cover as-allocated.")
            chosen[qname] = by_role[role]
    else:                                                       # pragma: no cover - argparse
        raise PlanError(f"unknown coverage mode {cover!r}")

    # A tensor the plan does not name is NOT a BF16 module: the exporter falls
    # back to its own --grid/--q256 default, which is E2M1x2 q256=896 unless a
    # caller happens to override it.  A plan that covers seven Linears and
    # leaves 189 to that default is a 4-bit NVFP4 checkpoint with seven Tessera
    # units in it, priced as neither -- so name every remaining body Linear
    # BF16 explicitly and let the plan, not an exporter default, be the record
    # of what the allocation said.
    for tensor in shapes:
        if tensor not in plan and tensor[: -len(".weight")] not in chosen:
            plan[tensor] = "BF16"

    # The fused invariant, checked before the encode rather than after it.
    groups, disagreements = {}, []
    for qname in chosen:
        key = fused_key(qname, architecture, model_config=model_config, tensor_names=shapes)
        if key is None:
            continue
        module, members = key
        if module in groups:
            continue
        groups[module] = members
        present = [m for m in members if m in chosen]
        # NOT ``{(grid, q256)}`` (#37): what one vLLM method is built from is
        # the family/grid/body/plane its route decodes with, and the exporter's
        # own key is imported rather than restated so there is one statement of
        # the rule.  A rate disagreement is not a disagreement -- the roles are
        # decoded from their own manifests and the scheme carries a per-role
        # ``q256`` list.
        schemes = {module_scheme_key(grid_for_name(chosen[m][0]), chosen[m][1])
                   for m in present}
        if len(present) != len(members) or len(schemes) != 1:
            disagreements.append({
                "module": module,
                "members": {m: (f"{chosen[m][2]}_R{chosen[m][1]}" if m in chosen else "ABSENT")
                            for m in members},
            })
    if disagreements and not allow_disagreement:
        raise PlanError(
            f"{len(disagreements)} fused module(s) do not share one scheme "
            f"(family, grid, body, scale plane): "
            f"{json.dumps(disagreements[:3], indent=2)}\n"
            f"vLLM builds ONE quantization method per fused module, so the exporter would pass "
            f"the whole group through as BF16.  That is a finding about the allocation -- it "
            f"chose an assignment this serving path cannot express.  Differing RUNGS are not "
            f"this refusal (#37): they are written as a per-role q256 list and served.  Re-run "
            f"with --allow-fused-disagreement to write the plan anyway and let the exporter's "
            f"own passthrough handle it.")

    # The override writes a plan, and what it must write is the plan that will
    # SERVE.  The exporter's answer to a disagreeing group is to drop every
    # member and pass the module through (``export_tessera_serving``: "roles
    # disagree ...; vLLM builds one method per fused module"), so a plan that
    # still names Tessera rungs for those members describes an encode that will
    # not happen, and the sidecar -- whose whole job is "the bytes served must
    # be the bytes priced" -- reports a rate three to four times below the one
    # the checkpoint will carry.  Recording the demotion is not the converter
    # ROUNDING the allocation to a rate of its own invention: no single rate is
    # derivable from the members' (a mink group exists precisely because their
    # sensitivities differ, and min / bytes-weighted / max are all taste), and
    # inventing one would move the point the DP chose off the frontier it was
    # chosen on.  What exists is the exporter's own resolution, and this makes
    # it visible before the encode instead of after it.
    demoted_params = 0
    for entry in disagreements:
        entry["planned_as"] = "BF16"
        entry["reason"] = (
            "vLLM builds one quantization method per fused module; the "
            "exporter passes the whole group through at source precision"
        )
        members = groups[entry["module"]]
        entry["demoted_params"] = {}
        for member in members:
            # Only a member the allocation PRICED as Tessera is demoted; a
            # sibling the allocation itself chose BF16 (which is what made the
            # group disagree) is planned exactly as chosen and counts nothing.
            was_chosen = chosen.pop(member, None) is not None
            tensor = member + ".weight"
            if tensor in shapes:
                plan[tensor] = "BF16"
                if was_chosen:
                    rows, columns = shapes[tensor]
                    entry["demoted_params"][member] = rows * columns
                    demoted_params += rows * columns

    total_params, total_charged = 0, Fraction(0)
    for qname, (grid, rung, family) in sorted(chosen.items()):
        tensor = qname + ".weight"
        if tensor not in shapes:
            raise PlanError(f"{qname} is not a 2-D body Linear in the model: no tensor {tensor}")
        rows, cols = shapes[tensor]
        plan[tensor] = {"grid": grid, "q256": rung}
        bits = charged_bits(prismaquant, family, rung, (rows, cols))
        total_params += rows * cols
        if bits is not None:
            total_charged += bits
        units.append({
            "tensor": tensor, "qname": qname, "role": role_of(qname), "layer": layer_of(qname),
            "family": family, "grid": grid, "q256": rung, "rows": rows, "columns": cols,
            "params": rows * cols,
            "prismaquant_charged_bits": None if bits is None else float(bits),
            "prismaquant_charged_bits_exact": None if bits is None else [bits.numerator, bits.denominator],
            "prismaquant_charged_bpp": None if bits is None else float(bits / (rows * cols)),
        })

    provenance = {
        "schema": "tessera.plan_from_layer_config.v1",
        "source_layer_config": None,                             # filled by main
        "prismaquant_meta": meta,
        "coverage": {
            "mode": cover,
            "extrapolated": cover == "broadcast-by-role",
            "broadcast_from_layer": broadcast_from,
            "allocation_units": len(tessera) + len(bf16),
            "allocation_layers": priced_layers,
            "model_body_linears": len(shapes),
            "model_layers": len(all_layers),
            "planned_tessera_units": len(chosen),
            "planned_bf16_units": sum(1 for v in plan.values() if v == "BF16"),
            "unplanned_body_linears": len(shapes) - len(plan),
            "note": ("every body Linear the allocation did not name is planned as BF16 "
                     "explicitly, because an unnamed tensor takes the exporter's --grid default, "
                     "not a passthrough" if cover == "as-allocated" else
                     "the allocation's per-ROLE assignment applied at every depth; the allocator "
                     "priced only the layer(s) above and nothing here says the same rate is right "
                     "at another depth"),
        },
        "fused_disagreements": disagreements,
        # ``none`` is the ordinary case and became the COMMON one once differing
        # rungs stopped being a disagreement (#37): a mink allocation now plans
        # every member at its own rung and disagrees about nothing.  The other
        # value can only appear under the override, because a disagreement
        # without it has already raised.
        "fused_disagreement_policy": (
            "none" if not disagreements else
            "demoted_to_bf16_by_--allow-fused-disagreement"
        ),
        "totals": {
            "tessera_units": len(chosen),
            "quantized_params": total_params,
            # Params the allocation gave a Tessera rung and the plan gives
            # BF16.  Non-zero only under --allow-fused-disagreement, and it is
            # the machine-readable form of "the allocation served is not the
            # allocation that was chosen".
            "demoted_to_bf16_params": demoted_params,
            "prismaquant_charged_bits": float(total_charged) if total_charged else None,
            "prismaquant_charged_bpp": (float(total_charged / total_params)
                                        if total_charged and total_params else None),
        },
        "units": units,
    }
    if with_control:
        provenance["uniform_control"] = uniform_control_block(
            plan, shapes, rule=control_rule)
    # The menu's selection requirement (tessera#2, docs/ARCHITECTURE.md
    # §4.10): a plan at more than one (grid, rung) embodies a rung selection
    # the surrogate made, and it ships only validated-surrogate-selected.
    # Stamped, never refused -- writing the plan it was given is this
    # converter's job, the same reason the unserved control above records
    # rather than refuses -- but a mixed-rung plan is warned about where it
    # is printed, because silence there is how #1 shipped.
    provenance["selection"] = selection_requirement(units_from_plan(plan, shapes))
    return plan, provenance


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layer_config", type=Path, help="PrismaQuant layer_config.json")
    ap.add_argument("model", type=Path, help="the source checkpoint, read for tensor names and shapes")
    ap.add_argument("out", type=Path, help="the exporter's --plan-json")
    ap.add_argument("--cover", choices=("as-allocated", "broadcast-by-role"), default="as-allocated",
                    help="as-allocated: plan exactly what the allocation names (default).  "
                         "broadcast-by-role: apply its per-role assignment at every depth "
                         "(an EXTRAPOLATION, stamped as one in the sidecar)")
    ap.add_argument("--allow-fused-disagreement", action="store_true",
                    help="write the plan even when a fused module's members disagree on "
                         "family/grid/body/plane (differing RUNGS are not a disagreement).  The whole "
                         "group is then planned BF16 -- which is what the exporter does with it -- "
                         "and the demotion is recorded in the sidecar "
                         "(fused_disagreements[].planned_as, totals.demoted_to_bf16_params), so "
                         "the plan states the allocation that will SERVE and not the one that was "
                         "chosen")
    ap.add_argument("--write-uniform-plan", type=Path, default=None,
                    help="also write the byte-matched UNIFORM control plan here -- the arm "
                         "the candidate has to beat at the same bytes (tessera#3).  The byte "
                         "match is ASSERTED before it is written; a plan whose control cannot "
                         "be matched refuses rather than exporting a second byte budget")
    ap.add_argument("--control-rule", choices=("nearest", "no_larger"), default="nearest",
                    help="nearest: minimise |candidate - control| bytes (default).  no_larger: "
                         "the heaviest rung that does not outweigh the candidate")
    ap.add_argument("--no-uniform-control", action="store_true",
                    help="do not price the uniform control into the sidecar")
    ap.add_argument("--prismaquant", type=Path, default=None,
                    help="a PrismaQuant tree, imported read-only for its own wire accounting "
                         "(prismaquant.tessera_formats.artifact_bpp) so the sidecar carries the "
                         "bits the allocator charged")
    ap.add_argument("--research-selected-moe-json", type=Path, default=None,
                    help="explicit research selected expert execution input; permits its "
                         "reader-legal BF16 expert planning without claiming a production cell")
    args = ap.parse_args(argv)

    config = json.loads(args.layer_config.read_text())
    research_input = None
    if args.research_selected_moe_json is not None:
        from tessera.moe_execution import ResearchSelectedMoeInput
        research_input = ResearchSelectedMoeInput.read(args.research_selected_moe_json)
    refuse_before_source(config, research_input)
    shapes, stack_members, layouts = model_plan_context(args.model, config)
    if args.cover != "as-allocated" and stack_members:
        raise PlanError("broadcast-by-role cannot extrapolate routed expert stacks; use as-allocated")
    # Keep the existing router BF16 disposition outside exporter overrides.
    routers = {name for name in shapes if MOE_ROUTER.fullmatch(name)
               and parse_entry(name.removesuffix(".weight"), config.get(name.removesuffix(".weight"), "BF16"))[0] == "bf16"}
    allocation = {name: entry for name, entry in config.items()
                  if name + ".weight" not in routers}
    shapes = {name: shape for name, shape in shapes.items() if name not in routers}
    for name in allocation:
        if not name.startswith("__") and name + ".weight" not in shapes:
            raise PlanError(f"{name}: allocation unit is absent from the producer's logical body projection")
    # The same derivation the exporter makes from the source config.json
    # (``export_serving.main``): the fused rule's per-architecture data is
    # keyed on HF ``architectures[0]`` (tessera#706).
    model_config = json.loads((args.model / "config.json").read_text())
    architecture = (list(model_config.get("architectures") or ()) or [None])[0]
    plan, provenance = build(allocation, shapes, cover=args.cover,
                             allow_disagreement=args.allow_fused_disagreement,
                             prismaquant=args.prismaquant,
                             control_rule=args.control_rule,
                             with_control=not args.no_uniform_control,
                             architecture=architecture, model_config=model_config)
    logical_plan = plan
    plan = stack_plan(logical_plan, stack_members, layouts)
    # Only quantized expert stacks need model-config geometry. Dense planning
    # remains a header-only operation, including its selection warning.
    selected_stacks = {stack: plan[stack] for stack in stack_members
                       if isinstance(plan[stack], dict)}
    if research_input is not None:
        research_input.config.require_targets({
            stack: {"structure": "routed_moe", "family": family_for(grid_for_name(choice["grid"])),
                    "grid": choice["grid"]}
            for stack, choice in selected_stacks.items()}, "resident")
        provenance["research_selected_moe"] = research_input.record()
    if selected_stacks:
        _shards, dense, packed, routed = quantizable(args.model)
        project_expert_plan({**dense, **packed, **routed},
                           json.loads((args.model / "config.json").read_text()),
                           selected_stacks)
    provenance["expert_stacks"] = {stack: {"units": members, "planned_as": plan[stack]}
                                   for stack, members in stack_members.items()}
    provenance["immutable_bf16_routers"] = sorted(routers)
    provenance["source_layer_config"] = str(args.layer_config.resolve())
    provenance["model"] = str(args.model.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, indent=2, sort_keys=True))
    sidecar = args.out.with_suffix(args.out.suffix + ".provenance.json")
    sidecar.write_text(json.dumps(provenance, indent=2))

    cov = provenance["coverage"]
    print(f"{args.layer_config}")
    print(f"  allocation: {cov['allocation_units']} unit(s) on layer(s) {cov['allocation_layers']}"
          f" of {cov['model_body_linears']} body Linears over {cov['model_layers']} layers")
    print(f"  coverage {cov['mode']}"
          + ("  [EXTRAPOLATED from layer "
             f"{cov['broadcast_from_layer']}]" if cov["extrapolated"] else ""))
    print(f"  planned: {cov['planned_tessera_units']} Tessera, {cov['planned_bf16_units']} BF16, "
          f"{cov['unplanned_body_linears']} unnamed (must be 0: an unnamed tensor takes the "
          f"exporter's --grid default, which is a 4-bit rung, not BF16)")
    by_rung = collections.Counter((u["family"], u["q256"]) for u in provenance["units"])
    for (family, rung), n in sorted(by_rung.items()):
        print(f"    {family}_R{rung}: {n}")
    demoted = provenance["totals"]["demoted_to_bf16_params"]
    if demoted:
        modules = len(provenance["fused_disagreements"])
        print(f"  DEMOTED: {modules} fused module(s) whose members do not share one scheme "
              f"are planned BF16 ({demoted} params, "
              f"{100.0 * demoted / max(demoted + provenance['totals']['quantized_params'], 1):.1f}% "
              f"of the allocated body).  This plan is NOT the allocation that was chosen; "
              f"--allow-fused-disagreement asked for the exporter's passthrough and this is it.")
    totals = provenance["totals"]
    if totals["prismaquant_charged_bpp"] is not None:
        print(f"  PrismaQuant charges {totals['prismaquant_charged_bits']:.0f} bits over "
              f"{totals['quantized_params']} params = "
              f"{totals['prismaquant_charged_bpp']:.6f} bpp")
    block = provenance.get("uniform_control")
    if block and block.get("built"):
        control = block["control"]
        match = control["match"]
        print(f"  uniform control: {control['grid']} R{control['q256']} at "
              f"{match['control_bpp']:.6f} bpp against the candidate's "
              f"{match['candidate_bpp']:.6f} "
              f"({match['relative_slack_ppm']:.1f} ppm, the {match['fatter_arm']} arm is "
              f"fatter){'' if match['byte_matched'] else '  NOT BYTE-MATCHED'}")
        print("    unserved: this is the arm the candidate has to beat at the same bytes")
    elif block:
        print(f"  uniform control: NOT BUILT -- {block['refusal']}")
    selection = provenance.get("selection")
    if selection is not None and selection["requires_validation"]:
        pairs = ", ".join(f"{grid} R{q256}" for grid, q256 in selection["distinct_rungs"])
        print(f"  SELECTION WARNING: this plan sits at {len(selection['distinct_rungs'])} "
              f"distinct (grid, rung) pairs ({pairs}), so it embodies a rung selection "
              f"no served KL has validated.  The menu requires "
              f"{selection['mode_required']} selection (docs/ARCHITECTURE.md §4.10, "
              f"tessera#2): serve the byte-matched uniform control "
              f"(python -m tessera.uniform_control verify) before this plan ships.")
    if args.write_uniform_plan is not None:
        units = units_from_plan(logical_plan, shapes)
        control = uniform_control(units, rule=args.control_rule)
        args.write_uniform_plan.parent.mkdir(parents=True, exist_ok=True)
        args.write_uniform_plan.write_text(
            json.dumps(stack_plan(control.plan, stack_members, layouts), indent=2, sort_keys=True))
        print(f"  -> {args.write_uniform_plan}  (uniform {control.grid} "
              f"R{control.q256}, the control arm)")
    print(f"  -> {args.out}\n  -> {sidecar}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
