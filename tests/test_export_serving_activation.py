"""One activation choice per served module, with the same frozen weights."""
from functools import partial
import hashlib
import json
import sys

import pytest

from _serving_wire import inline_unit
torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file

from tessera import cached_unit, export_serving as export
from tessera.metadata import ACTIVATION_OPERATORS, BF16_ACTIVATION_CONTRACT, FP8_T2, NVFP4_T2, REGDIRECT_LIBRARY
from tessera.serving import contract, telemetry
from tessera.serving.dispatch_spec import FUSED_MODULE_FIELDS
from tessera.serving_parts import dense_resident_bytes_resident_mode, merge_serving_parts, source_identity
from tessera.serving_plan import module_scheme_key, validate_serving_plan
from export_serving_support import activation_checkpoint, written_scheme
from tessera.wire_recipes import _recipe_kwargs, served_recipe


@pytest.mark.parametrize("grid,operator,platform,library", [
    ("BF16", BF16_ACTIVATION_CONTRACT, None, "value"),
    ("E4M3", "fp8_per_token_dynamic", None, "e4m3mma"),
    ("E4M3", "fp8_per_token_dynamic", "sm_86", "e4m3"),
    ("E4M3", FP8_T2, "sm_121", "e4m3mma"),
    ("E4M3", "fp8_per_token_dynamic", "gfx1201", None),
    ("E2M1x2", NVFP4_T2, None, None),
])
def test_dense_native_library_export(tmp_path, monkeypatch, grid, operator, platform, library):
    monkeypatch.delenv("TESSERA_FUSED_E4M3_MMA", raising=False)
    module, out = activation_checkpoint(tmp_path, monkeypatch, grid, 1024, operator, False, True)
    if platform:
        monkeypatch.setattr(sys, "argv", [*sys.argv, "--target-platform", platform])
    export.main()
    manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
    for record in (manifest["modules"][module], written_scheme(out, module)):
        assert record.get("native_library") == library


def test_activation_is_shared_and_recordable():
    assert FUSED_MODULE_FIELDS.get("activation_contract") == "shared"
    assert telemetry.ROUTE_CONTRACTS == set(ACTIVATION_OPERATORS) | {BF16_ACTIVATION_CONTRACT}


def test_fused_key_includes_the_legal_activation():
    grid = export.grid_for("E2M1x2")
    assert module_scheme_key(grid, 896) != module_scheme_key(grid, 896, activation_contract=NVFP4_T2)
    for invalid in ("unknown", "fp8_per_token_dynamic", None):
        with pytest.raises(ValueError, match=rf"activation_contract.*{invalid}"):
            validate_serving_plan({"q.weight": {"grid": grid.name, "q256": 896,
                                                "activation_contract": invalid}})


def test_dynamic_stack_needs_no_donor():
    stack = "model.layers.0.mlp.experts"
    record = {"family": "TESSERA_NVFP4", "activation_contract": NVFP4_T2,
              "units": [{"expert": 0, "projection": "w1", "wire": stack + ".0.w1.wire", "tensor": stack + ".0.w1.weight"}]}
    assert export.validate_nvfp4_routed_input_scales({stack: record}, {}, None) == {}


@pytest.mark.parametrize("name,rung", [("BF16", 1024), ("E4M3", 1024), ("E2M1x2", 896)])
def test_stock_size_matches_materialized_tensors(name, rung):
    grid = export.grid_for(name)
    weight = torch.randn(32, 32, generator=torch.Generator().manual_seed(1))
    wire, unit, forests = export.encode_linear_planes(
        weight, grid=grid, q256=rung, name="w.weight", scale_refit=0,
        **_recipe_kwargs(served_recipe(grid, rung)))
    expected = export.stock_bytes(export.materialize_stock(unit, forests, export.DEFAULT_CODE))
    metadata = export.parse_unit_metadata(wire.blob)
    assert export._stock_size(metadata, unit, wire, export.family_for(grid)) == expected


def test_dense_price_keeps_one_weight_multiplier_per_role():
    role = dict(rows=128, cols=256, rates=[6] * 256, arity=2, half=16,
                tile_rows=512, window_bits=14)
    price = dense_resident_bytes_resident_mode
    # Two weight multipliers remain. Only the shared FP32 activation scalar goes.
    # 64 tuples are held in one 128-tuple item of the cut tile (tessera#2696).
    persistent_role = 128 * 256 * 6 // 8 + 16384 + 128 * 256 // 32 + 16 + 256 * 4 + 64 + 4 + 4 + 32
    assert price("TESSERA_NVFP4", 256, 256, native_roles=[role, role]) == 2 * persistent_role + 4
    assert price("TESSERA_NVFP4", 256, 256, native_roles=[role, role],
                 activation_contract=NVFP4_T2) == 2 * persistent_role


@pytest.mark.parametrize("scope", ["unit", "stack"])
def test_routed_fp8_t2_pricing_backend(scope):
    layout = dict(group="w13", projection="up_proj", expert=0, rows=128, cols=128,
                  rates=(4,) * 128, window_bits=14)
    if scope == "unit":
        price = partial(export._routed_unit_bytes, "TESSERA_FP8", layout, FP8_T2)
        expected = (1 << 14) + 4 * 128
    else:
        price = partial(export.routed_stack_resident_bytes, "TESSERA_FP8", 1, [],
                        expert_classes=[], native_library=REGDIRECT_LIBRARY, activation_contract=FP8_T2)
        expected = (0, 0)
    assert price() == expected
    with pytest.raises(ValueError, match="backend 'rocm'.*cuda"):
        price(backend="rocm")
    assert price(backend="cuda") == expected


def test_routed_fp8_t2_export_admission(monkeypatch):
    from tessera.errors import GrammarError

    stack = "model.layers.0.mlp.experts"
    shapes = {f"{stack}.0.{role}.weight": (256, 256) for role in export.EXPERT_PROJECTIONS}
    config = {"hidden_size": 256, "moe_intermediate_size": 256, "num_experts": 1}
    choice = {"grid": "E4M3", "q256": 1024, "activation_contract": FP8_T2}
    plan = export.project_expert_plan(shapes, config, {stack: choice}, target_platform="sm_121")
    assert plan["stacks"][stack]["native_library"] == "tessera_regdirect_routed"
    with pytest.raises(SystemExit, match="sm_121.*sm_86"):
        export.project_expert_plan(shapes, config, {stack: choice}, target_platform="sm_86")
    from tessera.routed_fused import ENV_E4M3_MMA
    with monkeypatch.context() as patch:
        patch.setenv(ENV_E4M3_MMA, "f16")
        with pytest.raises(SystemExit, match=ENV_E4M3_MMA):
            export.project_expert_plan(shapes, config, {stack: choice}, target_platform="sm_121")
    choice["unit_q256"] = {f"{stack}.0.down_proj": 896}
    with pytest.raises(GrammarError, match="w2.*q256=896"):
        export.project_expert_plan(shapes, config, {stack: choice})


def _routed_full_k_contracts():
    from tessera.metadata import ROUTES

    return [(route["grids"][0], operator) for route in ROUTES.values()
            for operator in route["activation_contracts"]
            if ACTIVATION_OPERATORS.get(operator, {}).get("scale_scope") == "per_term_per_row_full_logical_k"]


@pytest.mark.parametrize("grid,operator", _routed_full_k_contracts())
def test_fit_tp_refuses_the_routed_stack_the_loader_refuses(grid, operator):
    """#2406: a routed ``down`` is K-sharded at any TP above one, and the
    loader refuses a full-logical-K operator there.  ``--fit-tp-size`` must
    refuse the same stack with the loader's own sentence, or the export
    prices a per-rank fit that no rank can serve."""
    from tessera.serving.scheme import require_full_activation_k

    stack = "model.layers.0.mlp.experts"
    shapes = {f"{stack}.0.{role}.weight": (256, 256) for role in export.EXPERT_PROJECTIONS}
    config = {"hidden_size": 256, "moe_intermediate_size": 256, "num_experts": 1}
    record = export.project_expert_plan(
        shapes, config, {stack: {"grid": grid, "q256": 1024, "activation_contract": operator}})["stacks"][stack]
    export.check_native_class_geometry(record, fit_tp_size=1)
    with pytest.raises(ValueError) as loader:
        require_full_activation_k(stack, operator, True)
    with pytest.raises(SystemExit) as writer:
        export.check_native_class_geometry(record, fit_tp_size=2)
    assert str(writer.value) == str(loader.value)


def test_the_full_k_rule_has_one_home_below_serving():
    """#2803: ``fragment_geometry`` asks this rule with no ``metadata`` or
    ``serving`` edge, so the rule and its table live in a leaf. The old import
    paths keep the same objects."""
    from tessera import activation_operators, metadata
    from tessera.serving import scheme

    assert scheme.require_full_activation_k is activation_operators.require_full_activation_k
    assert metadata.ACTIVATION_OPERATORS is activation_operators.ACTIVATION_OPERATORS


def test_routed_fp8_t2_stack_asks_the_full_k_rule_in_the_prismaquant_call_shape():
    """#2803: ``require_routed_stack`` keeps PrismaQuant's four-positional call
    (``pact_v2_mixed_domain`` passes the TP degree) and refuses TP above one
    with the shared rule's ValueError, not a second copy of the sentence.
    A TP size below one names the field."""
    from tessera.errors import GrammarError
    from tessera.fragment_geometry import require_routed_stack
    from tessera.serving.scheme import require_full_activation_k
    from tessera.structure import STRUCTURE_ROUTED_MOE

    classes = [{"start": 0, "end": 1, "q256": {"w13": [1024, 1024], "w2": [1024]}}]
    require_routed_stack(256, 256, classes)
    require_routed_stack(256, 256, classes, 1)
    with pytest.raises(ValueError) as want:
        require_full_activation_k(STRUCTURE_ROUTED_MOE, FP8_T2, True)
    with pytest.raises(ValueError) as got:
        require_routed_stack(256, 256, classes, 2)
    assert type(got.value) is ValueError
    assert str(got.value) == str(want.value)
    with pytest.raises(GrammarError, match=r"^tp_size 0 is not a tensor-parallel size$"):
        require_routed_stack(256, 256, classes, 0)


def test_an_unquantized_activation_has_no_full_k_scale():
    """BF16 routes quantize no activation, so no K cut can need a collective;
    the writer asks the rule of every routed stack, BF16 included."""
    from tessera.serving.scheme import require_full_activation_k

    assert require_full_activation_k("model.layers.0.mlp.experts", BF16_ACTIVATION_CONTRACT, True) is None


def test_an_unknown_activation_operator_is_refused_not_admitted():
    """Only BF16 is exempt by name; a misspelled or unknown operator still raises."""
    from tessera.serving.scheme import require_full_activation_k

    with pytest.raises(KeyError, match="unknown_operator"):
        require_full_activation_k("model.layers.0.mlp.experts", "unknown_operator", True)


def test_attestation_reads_only_the_platforms_an_export_is_priced_for():
    """A cell on another platform attests nothing for this export.

    An RDNA copy of a shipped CUDA routed cell is planted. The default reader
    (what a caller that names no platform gets) and a CUDA-priced export read the
    CUDA cells only; a gfx1201-priced export reads the gfx1201 copy only.
    """
    import copy

    from tessera.serving.contract import load_serving_contract
    from tessera.serving.scheme import attested_cells

    payload = copy.deepcopy(load_serving_contract())
    family, structure = "TESSERA_E4M3_K1", "routed_moe"
    shipped = attested_cells(family, structure, payload)
    planted = {**copy.deepcopy(shipped[0]), "id": "planted_gfx1201_twin", "platform": "gfx1201"}
    payload["lane_eligibility"]["cells"].append(planted)

    assert [c["id"] for c in attested_cells(family, structure, payload)] == [c["id"] for c in shipped]
    cuda = export.priced_platforms(None, payload)
    assert cuda == export.priced_platforms("sm_121", payload) == frozenset(
        key for key, entry in payload["lane_eligibility"]["platforms"].items() if entry["backend"] == "cuda")
    assert "planted_gfx1201_twin" not in {
        c["id"] for c in attested_cells(family, structure, payload, platforms=cuda)}
    rdna = export.priced_platforms("gfx1201", payload)
    assert rdna == {"gfx1201"}
    read = attested_cells(family, structure, payload, platforms=rdna)
    assert "planted_gfx1201_twin" in {c["id"] for c in read}
    assert {c["platform"] for c in read} == {"gfx1201"}


def test_rdna_routed_pricing_and_portable_export_admission(monkeypatch):
    from tessera.resident_pricing import RDNA_PRICING_PLATFORMS, rdna_regdirect_stack_bytes
    from tessera.routed_fused import ENV_E4M3_MMA

    monkeypatch.delenv(ENV_E4M3_MMA, raising=False)
    stack = "model.layers.0.mlp.experts"
    # 64x64 is valid on RDNA (not a multiple of SM121's 128-row tile) and divisible for TP2.
    shapes = {f"{stack}.{e}.{role}.weight": (64, 64)
              for e in range(2) for role in export.EXPERT_PROJECTIONS}
    config = {"hidden_size": 64, "moe_intermediate_size": 64, "num_experts": 2}
    rates = (4,) * 64
    layouts = [
        {"expert": e, "group": "w13" if role != "down_proj" else "w2", "projection": role,
         "rows": 64, "cols": 64, "rates": rates, "window_bits": 14,
         "table_sha256": hashlib.sha256(f"{e}.{role}".encode()).hexdigest()}
        for e in range(2) for role in export.EXPERT_PROJECTIONS
    ]   # one table per expert and projection: the stack holds each, as rdna_regdirect_stack_bytes prices
    classes = [{"start": 0, "end": 2, "q256": {"w13": [1024, 1024], "w2": [1024]}}]

    e2m1_shapes = {f"{stack}.{e}.{role}.weight": (256, 256)
                   for e in range(2) for role in export.EXPERT_PROJECTIONS}
    e2m1_config = {"hidden_size": 256, "moe_intermediate_size": 256, "num_experts": 2}
    for platform in sorted(RDNA_PRICING_PLATFORMS):
        # Option 2: portable native_library metadata is preserved on RDNA exports.
        for grid, contract, expected_lib, s, c in (
            ("BF16", BF16_ACTIVATION_CONTRACT, "value", shapes, config),
            ("E4M3", "fp8_per_token_dynamic", "e4m3mma", shapes, config),
            ("E4M3", FP8_T2, "tessera_regdirect_routed", shapes, config),
            ("E2M1x2", "e2m1_group16_ue4m3_static", None, e2m1_shapes, e2m1_config),
        ):
            plan = export.project_expert_plan(
                s, c, {stack: {"grid": grid, "q256": 1024, "activation_contract": contract}},
                target_platform=platform,
            )
            assert plan["stacks"][stack]["native_library"] == expected_lib

        # RDNA refuses W4A4 T2 at export admission and at pricing.
        with pytest.raises((SystemExit, ValueError), match="two-term|e2m1_group16_ue4m3_dynamic_t2|W4A4"):
            export.project_expert_plan(
                shapes, config, {stack: {"grid": "E2M1x2", "q256": 1024, "activation_contract": NVFP4_T2}},
                target_platform=platform,
            )
        with pytest.raises(ValueError, match="two-term|e2m1_group16_ue4m3_dynamic_t2|W4A4"):
            export.routed_stack_resident_bytes(
                "TESSERA_NVFP4", 2, layouts, expert_classes=classes, native_library=None,
                activation_contract=NVFP4_T2, backend=platform,
            )

        # Priced bytes match exact RDNA stack bytes + moe_route inverse (0 for NVFP4),
        # accepting every portable native_library value without rejecting NVIDIA tokens.
        for family, contract, libs, exp_stack in (
            ("TESSERA_BF16", BF16_ACTIVATION_CONTRACT, ("value", None), 4 * 2),
            ("TESSERA_FP8", "fp8_per_token_dynamic", ("e4m3mma", "e4m3", None), 4 * 2),
            ("TESSERA_FP8", FP8_T2, (REGDIRECT_LIBRARY,), 4 * 2),
            ("TESSERA_NVFP4", "e2m1_group16_ue4m3_static", (None,), 0),
        ):
            want_units = (
                rdna_regdirect_stack_bytes(family, 64, [rates, rates], projection_group="gate_up",
                                           window_bits=14, experts=2, backend=platform)
                + rdna_regdirect_stack_bytes(family, 64, [rates, rates], projection_group="down",
                                             window_bits=14, experts=2, backend=platform)
            )
            for lib in libs:
                got = export.routed_stack_resident_bytes(
                    family, 2, layouts, expert_classes=classes, native_library=lib,
                    activation_contract=contract, backend=platform,
                )
                assert got == (want_units, exp_stack)

            # TP2 rank cut: w13 rows cut to 32, w2 cols cut to 32.
            want_tp2 = (
                rdna_regdirect_stack_bytes(family, 32, [rates, rates], projection_group="gate_up",
                                           window_bits=14, experts=2, backend=platform)
                + rdna_regdirect_stack_bytes(family, 64, [rates[:32], rates[:32]], projection_group="down",
                                             window_bits=14, experts=2, backend=platform)
            )
            got_tp2 = export.routed_stack_resident_bytes(
                family, 2, layouts, expert_classes=classes, native_library=libs[0],
                activation_contract=contract, backend=platform, tp_size=2, tp_rank=1,
            )
            assert got_tp2 == (want_tp2, exp_stack)

    # Non-RDNA / generic tokens stay refused.
    for bad in ("rocm", "gfx1100", "GFX1201"):
        with pytest.raises(ValueError, match=rf"backend {bad!r}"):
            export.routed_stack_resident_bytes(
                "TESSERA_FP8", 2, layouts, expert_classes=classes, native_library="e4m3mma",
                backend=bad,
            )

    # Unsupported gfx target_platform refuses fail-closed instead of silently pricing as CUDA.
    for bad_target in ("gfx1100", "gfx942"):
        with pytest.raises(SystemExit, match=rf"target-platform {bad_target!r}"):
            export._pricing_backend(bad_target)
    assert export._pricing_backend(None) == "cuda"
    assert export._pricing_backend("sm_121") == "cuda"
    from tessera.serving.backend import platform_backs

    payloads = {"TESSERA_BF16": "TESSERA_BF16_K1", "TESSERA_FP8": "TESSERA_E4M3_K1",
                "TESSERA_NVFP4": "TESSERA_E2M1_K2"}
    refused = 0
    for platform in sorted(RDNA_PRICING_PLATFORMS):
        assert export._pricing_backend(platform) == platform
        # A family the contract backs on the platform exports; an unbacked one refuses without
        # allow_unserveable and records the override with it.
        for family, payload in payloads.items():
            if platform_backs(payload, platform):
                export._check_target_platform_backing(platform, family, stack, allow_unserveable=False)
                continue
            refused += 1
            with pytest.raises(SystemExit, match=rf"{platform}.*does not back"):
                export._check_target_platform_backing(platform, family, stack, allow_unserveable=False)
            ov = []
            export._check_target_platform_backing(platform, family, stack, allow_unserveable=True, overrides=ov)
            assert len(ov) == 1 and ov[0]["target"] == stack
    assert refused, "no RDNA platform leaves a family unbacked, so the refusal went undriven"


@pytest.mark.parametrize("backend", ["cuda", "gfx1201"])
def test_routed_pricing_refuses_a_library_or_contract_the_family_cannot_serve(backend):
    """The price checks ``native_library`` and ``activation_contract`` with the planner's own
    rules (``metadata.routed_native_library``, ``metadata.module_activation_contract``)."""
    layouts = [{"expert": e, "group": "w2" if role == "down_proj" else "w13", "projection": role, "rows": 128,
                "cols": 128, "rates": (4,) * 128, "window_bits": 14,
                "table_sha256": hashlib.sha256(b"one table").hexdigest()}
               for e in range(2) for role in export.EXPERT_PROJECTIONS]
    classes = [{"start": 0, "end": 2, "q256": {"w13": [1024, 1024], "w2": [1024]}}]
    price = partial(export.routed_stack_resident_bytes, "TESSERA_FP8", 2, layouts, expert_classes=classes,
                    backend=backend)
    assert price(native_library="e4m3mma", activation_contract="fp8_per_token_dynamic")
    for library, contract, field in (("invalid", "fp8_per_token_dynamic", "native_library"),
                                     ("value", "fp8_per_token_dynamic", "native_library"),
                                     ("e4m3mma", FP8_T2, "native_library"),
                                     ("e4m3mma", "invalid", "activation_contract"),
                                     ("e4m3mma", BF16_ACTIVATION_CONTRACT, "activation_contract")):
        with pytest.raises(ValueError, match=field):
            price(native_library=library, activation_contract=contract)


def test_rdna_routed_e2m1x2_arity2_rung_schedule_admission():
    """RDNA routed geometry checks E2M1x2 per-code rates (q256 * grid.arity), not per-weight q256."""
    from tessera.resident_pricing import RDNA_PRICING_PLATFORMS

    stack = "model.layers.0.mlp.experts"
    shapes = {
        f"{stack}.0.{role}.weight": (256, 256)
        for role in export.EXPERT_PROJECTIONS
    }
    config = {"hidden_size": 256, "moe_intermediate_size": 256, "num_experts": 1}

    for platform in sorted(RDNA_PRICING_PLATFORMS):
        # E2M1x2 has arity=2: q256=896 (3.5 bpw) -> 1792 per code -> uniform rate 7 across all columns.
        # q256=768 (3.0 bpw) -> 1536 per code -> uniform rate 6 across all columns.
        for rung in (768, 896):
            plan = export.project_expert_plan(
                shapes, config,
                {stack: {"grid": "E2M1x2", "q256": rung, "activation_contract": "e2m1_group16_ue4m3_static"}},
                target_platform=platform,
            )
            assert plan["stacks"][stack]["q256"] == rung

        # E2M1x2 q256=832 (3.25 bpw) -> 1664 per code -> 6.5 bits/code alternating [6,7,...]: refused on RDNA.
        with pytest.raises(SystemExit, match="RDNA rate changes inside an original K=16 group"):
            export.project_expert_plan(
                shapes, config,
                {stack: {"grid": "E2M1x2", "q256": 832, "activation_contract": "e2m1_group16_ue4m3_static"}},
                target_platform=platform,
            )

        # E4M3 (arity=1) q256=896 (3.5 bpw) -> alternating [3,4,...]: still refused on RDNA.
        with pytest.raises(SystemExit, match="RDNA rate changes inside an original K=16 group"):
            export.project_expert_plan(
                shapes, config,
                {stack: {"grid": "E4M3", "q256": 896, "activation_contract": "fp8_per_token_dynamic"}},
                target_platform=platform,
            )


def test_rdna_e2m1_export_enforces_rank_shape_rule():
    """P1 #3: RDNA E2M1 export enforces e2m1_rank_shape_reason at fit_tp_size,
    matching nvfp4_moe_route.create_weights on every platform."""
    stack = "model.layers.0.mlp.experts"
    shapes = {f"{stack}.0.{role}.weight": (256, 256) for role in export.EXPERT_PROJECTIONS}
    config = {"hidden_size": 256, "moe_intermediate_size": 256, "num_experts": 1}

    record = export.project_expert_plan(
        shapes, config,
        {stack: {"grid": "E2M1x2", "q256": 896, "activation_contract": "e2m1_group16_ue4m3_static"}},
        target_platform="gfx1201",
    )["stacks"][stack]
    export.check_native_class_geometry(record, fit_tp_size=1, target_platform="gfx1201")
    with pytest.raises(SystemExit, match="TP2 down_proj: 128 columns"):
        export.check_native_class_geometry(record, fit_tp_size=2, target_platform="gfx1201")


def test_rdna_calibrated_planner_admits_k16_feasible_importance_schedule():
    """P1 #5: when calibration or cached units allow non-Bresenham STORED schedules,
    RDNA pre-encode planning checks K=16 feasibility and post-wire validation checks
    rdna_group_rates on the actual wire's rates."""
    stack = "model.layers.0.mlp.experts"
    shapes = {f"{stack}.0.{role}.weight": (256, 256) for role in export.EXPERT_PROJECTIONS}
    config = {"hidden_size": 256, "moe_intermediate_size": 256, "num_experts": 1}

    # E2M1x2 R448 (code_rung=896, 128 high-rate cols per 256 -> multiple of 16) is feasible.
    plan_r448 = export.project_expert_plan(
        shapes, config,
        {stack: {"grid": "E2M1x2", "q256": 448, "activation_contract": "e2m1_group16_ue4m3_static"}},
        target_platform="gfx1201", placement_may_vary=True,
    )["stacks"][stack]
    export.check_native_class_geometry(
        plan_r448, fit_tp_size=1, target_platform="gfx1201", placement_may_vary=True)

    # E2M1x2 R452 (code_rung=904, 136 high-rate cols per 256 -> not divisible by 16) cannot align.
    with pytest.raises(SystemExit, match="K=16"):
        export.project_expert_plan(
            shapes, config,
            {stack: {"grid": "E2M1x2", "q256": 452, "activation_contract": "e2m1_group16_ue4m3_static"}},
            target_platform="gfx1201", placement_may_vary=True,
        )

    # Post-wire check validates actual wire rates on RDNA: aligned STORED passes, alternating fails.
    aligned = {"group": "w13", "projection": "gate_proj", "rows": 128, "cols": 256,
               "rates": (4,) * 128 + (3,) * 128, "window_bits": 14}
    export.require_plannable_unit_layout(
        aligned, 448, "u.weight", fit_tp_size=1, arity=2, target_platform="gfx1201")
    unaligned = dict(aligned, rates=(4, 3) * 128)
    with pytest.raises(SystemExit, match="RDNA rate changes inside an original K=16 group"):
        export.require_plannable_unit_layout(
            unaligned, 448, "u.weight", fit_tp_size=1, arity=2, target_platform="gfx1201")


@pytest.mark.parametrize("grid,rung,operator", [("E2M1x2", 896, NVFP4_T2), ("E4M3", 1024, FP8_T2)])
@pytest.mark.parametrize("routed", [False, True], ids=["dense", "routed"])
@pytest.mark.parametrize("override", [False, True], ids=["strict", "override"])
def test_unbacked_activation_export(tmp_path, monkeypatch, grid, rung, operator, routed, override):
    payload = contract.load_serving_contract()
    lane = payload["lane_eligibility"]
    lane["cells"] = [cell for cell in lane["cells"] if cell["activation_contract"] != operator]
    for platform in lane["platforms"].values():
        for operators in platform["activation_contracts"].values():
            operators[:] = [supported for supported in operators if supported != operator]
    path = tmp_path / "runtime-contract.json"
    path.write_text(json.dumps(payload))
    monkeypatch.setattr(contract, "contract_path", lambda: path)
    encode = export.encode_linear_planes
    module, out = activation_checkpoint(tmp_path, monkeypatch, grid, rung, operator, routed, override)
    # The shared helper keeps the default refit for the CUDA loader tests (#2641).
    assert export.encode_linear_planes is encode
    for name in ("encode_linear_planes", "encode_linears_planes"):
        monkeypatch.setattr(export, name, partial(getattr(export, name), scale_refit=0))
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--no-verify"])
    if override:
        def unnecessary(*args, **kwargs):
            pytest.fail("wire export expanded expert BODY or materialized stock weights")

        monkeypatch.setattr(export, "parse_unit_artifact" if routed else "materialize_stock", unnecessary)
        export.main()
        manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
        overrides = manifest["serving_gate"]["unserveable_overrides"]
        expected = 2 if routed and grid == "E4M3" else 1
        assert len(overrides) == expected, overrides
        assert all(module in refusal["target"] and operator in refusal["refusal"] for refusal in overrides)
        if routed:
            assert manifest["modules"][module]["attested_by"] == []
            if operator == FP8_T2:
                scheme = json.loads((out / "config.json").read_text())["quantization_config"]["config_groups"]
                declared, = (group["scheme"] for group in scheme.values() if module in group["targets"])
                assert declared["native_library"] == manifest["modules"][module]["native_library"] == "tessera_regdirect_routed"
                # One expert, 256 rows/columns, R4. Two projections share gate/up slots.
                slots = 256 // 32 + 256 // 64
                wire_history = slots * 4 * (2 * 8 * 32 + 8) * 4
                descriptors = 2 * (8 + 8 + 4 + 8 * 2)
                expected = wire_history + descriptors + 3 * (16384 + 256 * 4) + 2 * 4096 + 4
                assert manifest["modules"][module]["resident_bytes_resident_mode"] == expected
                assert manifest["totals"]["per_rank"]["ranks"][0]["items"]["routed_moe_resident_mode_bytes"] == expected
    else:
        with pytest.raises(SystemExit, match=operator) as caught:
            export.main()
        assert module in str(caught.value)
        assert not out.exists()


def test_mixed_export_reuses_every_dense_and_routed_wire(tmp_path, monkeypatch):
    from tessera.export import encode_linear
    from tessera.fused import parse_fused

    dense = "model.layers.0.feed_forward"
    stack = "model.layers.2.feed_forward.experts"
    hidden, inter, rung = 256, 384, 896
    grid = export.grid_for("E2M1x2")
    recipe = {"grid": grid.name, "q256": rung}
    choices = {f"{dense}.{key}.weight": recipe.copy() for key in ("w1", "w2", "w3")}
    choices[stack] = recipe.copy()
    names = [name for name in choices if name != stack] + [
        f"{stack}.0.{key}.weight" for key in ("w1", "w2", "w3")]
    src = tmp_path / "source"
    src.mkdir()
    generator = torch.Generator().manual_seed(2185)
    shapes = {name: (hidden, hidden) if name.startswith(dense) else
              (hidden, inter) if name.endswith(".w2.weight") else (inter, hidden) for name in names}
    weights = {name: torch.randn(shape, generator=generator).bfloat16() for name, shape in shapes.items()}
    source_scales = {dense + ".w2.trellis_input_global_scale": torch.tensor([-1.]),
                     stack + ".0.w2.input_global_scale": torch.tensor([-1.])}
    save_file({**weights, **source_scales}, str(src / "model.safetensors"))
    config = {"architectures": ["Lfm2MoeForCausalLM"], "hidden_size": hidden,
              "moe_intermediate_size": inter, "num_experts": 1}
    (src / "config.json").write_text(json.dumps(config))
    capture = tmp_path / "capture.pt"
    hessians = {name.removesuffix(".weight"): torch.diag(torch.linspace(1., 2., cols))
                for name, (_, cols) in shapes.items()}
    torch.save({"H": hessians,
                "provenance": {"text_sha256": "a" * 64, "fit_ids_sha256": "b" * 64,
                               "fit_tokens": 32, "hessian_role": "fit"}}, capture)
    activation = export.ActivationSource.from_capture(capture, ldlq_sigma=-1)
    projected = export.project_expert_plan(shapes, config,
                                           {stack: recipe})["stacks"][stack]["units"]
    units = {unit["tensor"]: unit for unit in projected}
    records, frozen = {}, {}
    for name, weight in weights.items():
        wire_recipe = served_recipe(grid, rung)
        fit = activation.for_unit(name, weight.shape[1], scale_plane=wire_recipe.scale_plane)
        blob = encode_linear(weight.float(), grid=grid, q256=rung, name=name, verify=False, scale_refit=1,
                             **_recipe_kwargs(wire_recipe), **fit).blob
        frozen[name] = blob
        identity = export.cached_input_identity(None, weight, name, units.get(name), grid, rung, activation=activation)
        filename = identity["unit"] + ".wire"
        (tmp_path / filename).write_bytes(blob)
        records[identity["unit"]] = cached_unit.make_unit_record(blob, identity, filename=filename)
    assert len(set(frozen.values())) == len(names)
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"schema": cached_unit.CACHE_SCHEMA, "source": source_identity(src),
                                 "units": records}))

    def forbidden(*args, **kwargs):
        pytest.fail("cached export called the weight encoder")

    monkeypatch.setattr(export, "encode_linear_planes", forbidden)
    monkeypatch.setattr(export, "encode_linears_planes", forbidden)
    monkeypatch.setattr(export, "output_partitions",
                        lambda census, name: [hidden, hidden] if name.endswith(".w13") else [hidden])
    digests, ranks, captures = [], [], []
    for mixed in (False, True):
        if mixed:
            for name in (stack, dense + ".w2.weight"):
                choices[name]["activation_contract"] = NVFP4_T2
        plan = tmp_path / "plan.json"
        plan.write_text(json.dumps(choices))
        donors = {name.removesuffix(".weight") + ".input_global_scale": torch.tensor([2.])
                  for name in names if not mixed or name in (dense + ".w1.weight", dense + ".w3.weight")}
        scales = tmp_path / "scales.safetensors"
        save_file(donors, str(scales))
        out = tmp_path / ("mixed" if mixed else "legacy")
        destination = tmp_path / "part" if mixed else out
        partition = ["--partition", "0/1", "--partition-runtime-image", "test/image@sha256:" + "c" * 64]
        monkeypatch.setattr("sys.argv", ["export", str(src), str(destination), "--device", "cpu",
                            "--plan-json", str(plan), "--cached-units", str(cache),
                            "--allow-unrouted", "--input-scales", str(scales),
                            "--fit-tp-size", "1", "--hessian", str(capture), "--ldlq-sigma", "-1",
                            *(partition if mixed else [])])
        export.main()
        if mixed:
            merge_serving_parts([destination], out, src)
        qconfig = json.loads((out / "config.json").read_text())["quantization_config"]
        method = qconfig["quant_method"]
        legacy_registry = {"tessera": object()}
        if mixed:
            with pytest.raises(KeyError, match="tessera_activation_v1"):
                legacy_registry[method]
        else:
            assert legacy_registry[method]
        manifest = json.loads((out / "tessera_serving_manifest.json").read_text())
        assert manifest["vllm_fp4_predicate"]["quant_method"] == method
        assert manifest["serving_gate"]["unserveable_overrides"] == []
        captures.append(manifest["activation_aware"])
        ranks.append([entry["items"]["routed_moe_resident_mode_bytes"]
                      for entry in manifest["totals"]["per_rank"]["ranks"]])
        assert [entry["items"]["dense_static_input_scale_bytes"]
                for entry in manifest["totals"]["per_rank"]["ranks"]] == ([4] if mixed else [8])
        shard = "model.safetensors"
        if mixed:
            shard, = set(json.loads((out / "model.safetensors.index.json").read_text())["weight_map"].values())
        tensors = load_file(str(out / shard))
        wires = {key: value.numpy().tobytes() for key, value in tensors.items()
                 if key.endswith((".wire", ".wire_bytes"))}
        assert len(wires) == 5
        digests.append({key: hashlib.sha256(value).digest() for key, value in wires.items()})
        expected_scales = {dense + ".w13.trellis_input_global_scale"}
        if not mixed:
            expected_scales.add(dense + ".w2.trellis_input_global_scale")
            expected_scales.update(key.removesuffix(".wire") + ".input_global_scale"
                                   for key in wires if key.endswith(".wire"))
        assert set(tensors) - wires.keys() == expected_scales
        assert all(tensors[key].item() == 2. for key in expected_scales)
        for group in qconfig["config_groups"].values():
            name, = group["targets"]
            expected = NVFP4_T2 if mixed and name in (stack, dense + ".w2") else "e2m1_group16_ue4m3_static"
            assert group["scheme"].get("activation_contract") == expected
            assert manifest["modules"][name].get("activation_contract") == expected
            for role in manifest["modules"][name]["roles"]:
                blob = frozen[role["tensor"]]
                assert role["cached_blob_sha256"] == hashlib.sha256(blob).hexdigest()
                members = parse_fused(wires[role.get("wire", name + ".wire_bytes")])
                assert {member.name: inline_unit(out, member) for member in members}[role["role"]] == blob
    assert captures[0] == captures[1] == activation.config_block()
    assert digests[0] == digests[1]
    # One rank: a routed T2 stack is refused at --fit-tp-size above one (#2406).
    assert [a - b for a, b in zip(*ranks)] == [3 * 4 + 2 * 4]


def test_fit_tp_refuses_the_e2m1_rank_shape_the_loader_refuses():
    """A 512-wide E2M1 stack leaves 128 down columns per rank at TP4, under the
    native launch's 256.  The loader refuses it on the GPU; the export fit refuses
    it first, with the loader's own rule (Tier 2 audit P1)."""
    stack = "model.layers.0.mlp.experts"
    shapes = {f"{stack}.0.{role}.weight": (512, 512) for role in export.EXPERT_PROJECTIONS}
    config = {"hidden_size": 512, "moe_intermediate_size": 512, "num_experts": 1}
    record = export.project_expert_plan(
        shapes, config, {stack: {"grid": "E2M1x2", "q256": 1024}})["stacks"][stack]
    for tp in (1, 2):
        export.check_native_class_geometry(record, fit_tp_size=tp)
    # The loader's order: gate/up rows (128 multiple) first, then down columns (>= 256).
    for tp, why in ((4, "TP4 down_proj: 128 columns"), (8, "TP8 gate_proj: 64 rows")):
        with pytest.raises(SystemExit, match=why):
            export.check_native_class_geometry(record, fit_tp_size=tp)


def test_dense_rank_fit_admits_what_one_rank_serves_and_refuses_what_it_cannot():
    """#2406 Option (c), at the rule: the stated axis decides each rank's tile and K."""
    from types import SimpleNamespace

    e2m1, e4m3 = export.grid_for("E2M1x2"), export.grid_for("E4M3")
    ba = [SimpleNamespace(tensor=f"{m}.weight", role=m, rows=32) for m in ("in_proj_b", "in_proj_a")]
    ba_plan = {part.tensor: (e2m1, 896, 32, 2048) for part in ba}
    o_proj = [SimpleNamespace(tensor="o_proj.weight", role="o_proj", rows=2048)]
    o_plan = {"o_proj.weight": (e4m3, 1024, 2048, 4096)}
    static = export.module_activation_contract(export.NVFP4, {}, "in_proj_ba")
    # Controls: a replicated 32-row E2M1 owner keeps its rows; a plain operator
    # quantizes over the rank-local K, so a row owner may use it.
    export.require_dense_rank_fit("gate", ba, ba_plan, static, "none", 2)
    export.require_dense_rank_fit("o_proj", o_proj, o_plan, "fp8_per_token_dynamic", "row", 2)
    with pytest.raises(SystemExit, match=r"role in_proj_b: rank tile \[16, 2048\]: 16 rows"):
        export.require_dense_rank_fit("in_proj_ba", ba, ba_plan, static, "column", 2)
    with pytest.raises(SystemExit, match=f"{FP8_T2} requires a full-logical-K"):
        export.require_dense_rank_fit("o_proj", o_proj, o_plan, FP8_T2, "row", 2)
    # The Triton WINDOW GEMM serves a plain BF16 or FP8 rank and masks a partial K
    # block, so neither a 16-row BF16 tile nor a 24-column FP8 tile is refused.
    bf16_plan = {part.tensor: (export.grid_for("BF16"), 1024, 32, 2048) for part in ba}
    export.require_dense_rank_fit("in_proj_ba", ba, bf16_plan, BF16_ACTIVATION_CONTRACT, "column", 2)
    narrow = {"o_proj.weight": (e4m3, 1024, 2048, 48)}
    export.require_dense_rank_fit("o_proj", o_proj, narrow, "fp8_per_token_dynamic", "row", 2)
    export.require_vocab_parallel_axis("lm_head.weight", "column")
    for axis in ("row", "none"):
        with pytest.raises(SystemExit, match=f"its tp_axis is 'column', not '{axis}'"):
            export.require_vocab_parallel_axis("lm_head.weight", axis)

def test_dense_rank_fit_holds_a_t2_rank_to_the_fused_launch():
    """A two-term FP8 rank has no Triton fallback (``native_window._decide_lane``)."""
    from types import SimpleNamespace

    ba = [SimpleNamespace(tensor=f"{m}.weight", role=m, rows=32) for m in ("in_proj_b", "in_proj_a")]
    plan = {part.tensor: (export.grid_for("E4M3"), 1024, 32, 2048) for part in ba}
    # Controls: four T2 rows per rank fill the fused tile; two plain rows fall back to Triton.
    export.require_dense_rank_fit("in_proj_ba", ba, plan, FP8_T2, "column", 8)
    export.require_dense_rank_fit("in_proj_ba", ba, plan, "fp8_per_token_dynamic", "column", 16)
    with pytest.raises(SystemExit, match=r"role in_proj_b: rank tile \[2, 2048\]: 2 rows; the dense identity"):
        export.require_dense_rank_fit("in_proj_ba", ba, plan, FP8_T2, "column", 16)



W2 = "model.layers.2.feed_forward.w2"
#: q256=1025 over 256 columns is one 256-column Bresenham period, which a TP2
#: input cut halves (``shard_geometry.column_period``). Its 128 rows cut anywhere.
WIRE_CUTS = pytest.mark.parametrize("q256, axis, refusal", [
    (1025, "row", rf"{W2} role w2 \(tp_axis 'row', --fit-tp-size 2\): the wire grammar refuses a TP2 column cut"),
    (1024, "row", None),
    (1025, "column", None),
])


def _w2_export(tmp_path, monkeypatch, q256, axis, out, *argv):
    """Export one 128x256 E4M3 dense ``w2`` whose plan states ``tp_axis``."""
    src = tmp_path / "src"
    if not src.exists():
        src.mkdir()
        weight = torch.randn(128, 256, generator=torch.Generator().manual_seed(2406)).bfloat16()
        save_file({W2 + ".weight": weight}, str(src / "model.safetensors"))
        (src / "config.json").write_text(json.dumps({"architectures": ["Lfm2MoeForCausalLM"], "hidden_size": 256,
                                                     "moe_intermediate_size": 256, "num_experts": 1}))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({W2 + ".weight": {"grid": "E4M3", "q256": q256, "tp_axis": axis}}))
    monkeypatch.setattr(export, "output_partitions", lambda census, name: [128])
    monkeypatch.setattr(export, "encode_linear_planes", partial(export.encode_linear_planes, scale_refit=0))
    monkeypatch.setattr("sys.argv", ["export", str(src), str(out), "--plan-json", str(plan), "--device", "cpu",
                                     "--allow-unrouted", *map(str, argv)])
    export.main()
    return src


def _expect(refusal, run, out):
    if refusal is None:
        return run()
    with pytest.raises(SystemExit, match=refusal):
        run()
    assert not (out / "model.safetensors").exists()


@WIRE_CUTS
def test_tp_export_refuses_a_fresh_wire_the_loader_cannot_cut(tmp_path, monkeypatch, q256, axis, refusal):
    out = tmp_path / "out"
    _expect(refusal, partial(_w2_export, tmp_path, monkeypatch, q256, axis, out, "--fit-tp-size", 2), out)


@WIRE_CUTS
def test_tp_export_refuses_a_cached_wire_the_loader_cannot_cut(tmp_path, monkeypatch, q256, axis, refusal):
    from tessera.fused import parse_fused

    one = tmp_path / "one"
    src = _w2_export(tmp_path, monkeypatch, q256, axis, one)  # TP1 cuts nothing
    record = json.loads((one / "tessera_serving_manifest.json").read_text())["modules"][W2]
    assert record["tp_axis"] == written_scheme(one, W2)["tp_axis"] == axis
    member, = parse_fused(load_file(one / "model.safetensors")[W2 + ".wire_bytes"].numpy().tobytes())
    weight = load_file(src / "model.safetensors")[W2 + ".weight"]
    identity = export.cached_input_identity(None, weight, W2 + ".weight", None, export.grid_for("E4M3"), q256)
    blob = inline_unit(one, member)
    (tmp_path / "w2.wire").write_bytes(blob)
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"schema": cached_unit.CACHE_SCHEMA, "source": source_identity(src), "units": {
        identity["unit"]: cached_unit.make_unit_record(blob, identity, filename="w2.wire")}}))
    monkeypatch.setattr(export, "encode_dense_role", lambda *a, **kw: pytest.fail("cache encoded a role"))
    out = tmp_path / "cached"
    _expect(refusal, partial(_w2_export, tmp_path, monkeypatch, q256, axis, out,
                             "--cached-units", cache, "--fit-tp-size", 2), out)


def test_tp_export_binds_a_native_library_only_where_each_rank_tile_is_fused(tmp_path, monkeypatch):
    """A whole-shape library on a TP8 rank tile of 32 columns makes the loader refuse Triton."""
    from types import SimpleNamespace
    from tessera.routed_fused import WINDOW_BITS, fused_dense_window_supported

    def bound(tp):
        out = tmp_path / f"tp{tp}"
        _w2_export(tmp_path, monkeypatch, 1024, "row", out, "--fit-tp-size", tp)
        record = json.loads((out / "tessera_serving_manifest.json").read_text())["modules"][W2]
        return written_scheme(out, W2).get("native_library"), record.get("native_library")

    whole = bound(1)
    assert whole[0] is not None and bound(2) == whole  # TP2 rank [128, 128] stays fused
    assert bound(8) == (None, None)
    # The rule native_window._decide_lane asks of each role refuses one TP8 rank, so a
    # pinned library would refuse the load where an unpinned module falls back to Triton.
    rank = SimpleNamespace(family="e4m3", device=torch.device("cuda"), window_bits=WINDOW_BITS,
                           quantizer="native", rows=128, cols=32)
    assert fused_dense_window_supported(rank).startswith("32 columns")


def test_tp_axis_inference_and_explicit_override():
    from tessera.serving_plan import dense_tp_axis

    for owner in ("self_attn.qkv_proj", "attn.qkv", "conv.in_proj", "linear_attn.in_proj_ba",
                  "mlp.gate_up_proj", "feed_forward.w13", "ple.kv_proj", "self_attn.kv_b_proj",
                  "self_attn.in_proj_qkvbfg_a", "input_mix_weight_down_block_inject"):
        assert dense_tp_axis(owner) == "column"
        assert dense_tp_axis(owner, "none") == "none"
    for owner in ("mlp.down_proj", "self_attn.o_proj", "conv.out_proj", "feed_forward.w2"):
        assert dense_tp_axis(owner) == "row"
        assert dense_tp_axis(owner, "column") == "column"
    for owner in ("synthetic", "mlp.gate", "hyper_connection_mixer.up_proj", "input_mix_weight_up",
                  "index_qk_proj", "q_a_proj", "kv_a_proj_with_mqa", "fused_qkv_a_proj"):
        assert dense_tp_axis(owner) == "none"
        assert dense_tp_axis(owner, "row") == "row"
