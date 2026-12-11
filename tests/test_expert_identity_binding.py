"""A routed storage slot accepts only its own expert's wire (tessera#2906 audit P0).

Two experts of one class have the same shape and rung, so before this check the
compact intake took a sibling's valid wire into the slot and served its weights
for the wrong expert.  The manifest ``unit_id`` names the source tensor
(``<stack>.<global expert>.<projection>.weight``); the intake now binds it.
The positive control loads the right wire first, through the same calls.
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import pytest

torch = pytest.importorskip("torch")

from tessera.alphabet import BF16_GRID, E2M1_GRID, E4M3_GRID, tuple_grid  # noqa: E402
from tessera.fused_frame import pack_fused  # noqa: E402
from tessera.grammar import bresenham_rate_schedule  # noqa: E402
from tessera.linear_encoding import encode_linear_planes  # noqa: E402
from tessera.serving.moe_route import _compact_expert_units, _packed_group_shard_plan  # noqa: E402
from tessera.serving.nvfp4_moe_route import _ExpertIntake  # noqa: E402
from tessera.serving.scheme import expert_role_declarations, validate_tessera_moe_scheme  # noqa: E402
from tessera.serving_plan import family_for  # noqa: E402
from tessera.unit_artifact import build_unit_artifact  # noqa: E402
from tessera.wire_recipes import _recipe_kwargs, served_recipe  # noqa: E402

STACK = "model.layers.0.mlp.experts"
IDS = [1, 3, 0, 2]          # storage slot -> global expert; slots 0 and 1 are one class
CASES = [(tuple_grid(E2M1_GRID, 2), 896), (E4M3_GRID, 896), (BF16_GRID, 1024)]


def _template(grid, gen):
    weight = torch.randn(4, 16, generator=gen) * 0.03
    return encode_linear_planes(weight, grid=grid, q256=768, name="template", scale_refit=0,
                                stamp=lambda: None,
                                **_recipe_kwargs(served_recipe(grid, 768, "routed_moe")))[1]


def _wire(grid, template, q256, rates, unit_id, seed, rows=512):
    gen = torch.Generator().manual_seed(seed)
    shape = (rows // grid.arity, len(rates))
    body = (torch.randint(256, shape, generator=gen) & ((1 << torch.tensor(rates)) - 1)).to(torch.uint8)
    zero = torch.zeros((), dtype=torch.long).expand(shape)
    scales = (dict(scale_rows=torch.rand(rows, generator=gen).half() + 0.5) if grid.arity == 1 else
              dict(scale_refine=torch.randint(len(template.scale_lut), (rows * len(rates) // template.half,),
                                              generator=gen, dtype=torch.uint8)))
    unit = replace(template, rates=rates, body_bits=body, codes=zero, anchors=zero, completion_bits=zero,
                   **scales)
    blob = build_unit_artifact(unit, unit_id, grid, q256 * grid.arity, fixture_id=None)[2]
    return pack_fused([("down_proj", rows, blob)])


def _declared(grid, q256, template, stride):
    other = q256 + 16
    classes = [{"start": 0, "end": 2, "q256": {"w13": [q256, q256], "w2": [q256]}},
               {"start": 2, "end": 4, "q256": {"w13": [other, other], "w2": [other]}}]
    groups = {group: dict(rows=512 * len(roles), columns=512, roles=roles, wire_stride=stride,
                          q256=[[r] * len(roles) for r in (q256, q256, other, other)])
              for group, roles in (("w13", [("gate_proj", 512), ("up_proj", 512)]),
                                   ("w2", [("down_proj", 512)]))}
    scheme = dict(family=family_for(grid), structure="routed_moe", grid=grid.name, body="WINDOW",
                  plane=template.scale_plane.name, experts=4, expert_ids=IDS,
                  expert_classes=classes, groups=groups)
    return validate_tessera_moe_scheme(scheme, STACK)


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("grid,q256", CASES, ids=[g.name for g, _ in CASES])
def test_a_storage_slot_refuses_its_sibling_experts_wire(grid, q256, tp):
    gen = torch.Generator().manual_seed(1221)
    template = _template(grid, gen)
    rates = bresenham_rate_schedule(Fraction(grid.arity * q256, 256), 512, cap=8)
    slot, rank = 0, tp - 1
    own, sibling, wrong_role = (
        _wire(grid, template, q256, rates, f"{STACK}.{e}.{p}.weight", seed)
        for e, p, seed in ((IDS[slot], "down_proj", 8), (IDS[1], "down_proj", 10), (IDS[slot], "w1", 9)))
    declared = _declared(grid, q256, template, max(map(len, (own, sibling, wrong_role))))
    if grid.arity == 2:
        def take(blob):
            return _ExpertIntake(declared, STACK, rank, tp).take("w2", 0, slot, blob, torch.device("cpu"))
    else:
        role = expert_role_declarations(declared["groups"]["w2"], expert=slot,
                                        logical=declared["expert_ids"][slot])[0]
        plan = _packed_group_shard_plan(declared, "w2", STACK, rank, tp)
        family = "e4m3" if grid is E4M3_GRID else "value"

        def take(blob):
            return _compact_expert_units(blob, role, plan, f"{STACK} w2 storage {slot}",
                                         device="cpu", family=family)
    take(own)                                    # positive control: its own wire loads
    for blob, named in ((sibling, f"{STACK}.{IDS[1]}.down_proj.weight"),
                        (wrong_role, f"{STACK}.{IDS[slot]}.w1.weight")):
        with pytest.raises(ValueError, match="not global expert 1's down_proj") as caught:
            take(blob)
        assert named in str(caught.value)


def test_the_identity_accepts_the_written_source_spellings():
    """The writer's spellings: canonical and w1/w2/w3 projections, with or without .weight."""
    from tessera.serving.scheme import _require_expert_identity

    for unit_id in (f"{STACK}.7.down_proj.weight", f"{STACK}.7.w2.weight", f"{STACK}.7.w2"):
        _require_expert_identity(unit_id, 7, "down_proj", "t", stack=STACK)
    _require_expert_identity(
        "model.layers.10.feed_forward.experts.7.w2.weight", 7, "down_proj", "t",
        stack="model.layers.10.feed_forward.experts")
    for unit_id in (
        f"{STACK}.17.down_proj.weight",
        f"{STACK}.7.w1.weight",
        "unit",
        f"{STACK}.x.w2",
        ".7.w2.weight",
        f"{STACK}.٠.w2.weight",
        f"{STACK}.07.w2.weight",
        "model.layers.1.mlp.experts.7.down_proj.weight",
    ):
        with pytest.raises(ValueError, match="global expert 7's down_proj"):
            _require_expert_identity(unit_id, 7, "down_proj", "t", stack=STACK)


@pytest.mark.parametrize("grid,q256", CASES, ids=[g.name for g, _ in CASES])
def test_a_storage_slot_refuses_another_layers_wire(grid, q256):
    """P0: another layer's wire with the same global expert id and projection must be refused."""
    gen = torch.Generator().manual_seed(29061)
    template = _template(grid, gen)
    rates = bresenham_rate_schedule(Fraction(grid.arity * q256, 256), 512, cap=8)
    slot = 0
    other_layer = "model.language_model.layers.0.mlp.experts"
    own = _wire(grid, template, q256, rates, f"{STACK}.{IDS[slot]}.down_proj.weight", 11)
    foreign = _wire(grid, template, q256, rates, f"{other_layer}.{IDS[slot]}.down_proj.weight", 12)
    declared = _declared(grid, q256, template, max(len(own), len(foreign)))
    if grid.arity == 2:
        def take(blob):
            return _ExpertIntake(declared, STACK, 0, 1).take("w2", 0, slot, blob, torch.device("cpu"))
    else:
        role = expert_role_declarations(
            declared["groups"]["w2"], expert=slot, logical=declared["expert_ids"][slot],
            stack=declared["source_target"])[0]
        plan = _packed_group_shard_plan(declared, "w2", STACK, 0, 1)
        family = "e4m3" if grid is E4M3_GRID else "value"

        def take(blob):
            return _compact_expert_units(blob, role, plan, f"{STACK} w2 storage {slot}",
                                         device="cpu", family=family)
    take(own)
    with pytest.raises(ValueError, match=other_layer):
        take(foreign)
