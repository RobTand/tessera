"""``tools/tessera_route_census.py`` joins its records in MODULE space.

The census reads a route record off every entry of ``named_modules()`` and
matches it to the families ``config_groups`` declares.  Those two are written
in different namespaces whenever the model class carries an
``hf_to_vllm_mapper``: the records are in the namespace vLLM built, the targets
in the checkpoint's.  Every census taken before these tests was on Qwen3-0.6B,
whose class declares no mapper -- so the two spaces coincided and the omission
could not show.  On ``Glm5NextForConditionalGeneration`` the mapper is
``{"model.language_model." -> "language_model.model.", ...}`` and nothing would
have joined, which the census would have reported as every served module
lacking a declaration: the opposite of what is true.

These pin the semantics of the census's USE of the mapper.  The mapper here is
a stub; that the replay matches vLLM's own ``WeightsMapper`` is attested
elsewhere (``tests/test_serving_name_mapping.py``, and the census asks the live
model class for its mapper rather than restating a table).
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "tessera_route_census.py"


def _tool():
    spec = importlib.util.spec_from_file_location("tessera_route_census", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)      # its top level imports stdlib only
    return module


class _Unstacked:
    """The one method the census calls on vLLM's unstacked mapper."""

    def __init__(self, prefixes, drop=()):
        self._prefixes = dict(prefixes)
        self._drop = set(drop)

    def apply_list(self, names):
        out = []
        for name in names:
            if name in self._drop:
                continue
            for old, new in self._prefixes.items():
                if name.startswith(old):
                    name = new + name[len(old):]
                    break
            out.append(name)
        return out


class _Mapper:
    def __init__(self, unstacked):
        self._unstacked = unstacked

    def get_unstacked_mapper(self):
        return self._unstacked


class _Model:
    def __init__(self, mapper=None):
        if mapper is not None:
            self.hf_to_vllm_mapper = mapper


def test_a_model_with_no_mapper_reports_no_translation():
    """``None`` means checkpoint space IS module space -- Qwen3-0.6B's case."""
    assert _tool().declared_in_module_space(_Model(), ["model.layers.0.mlp.down_proj"]) is None


def test_an_already_unstacked_runtime_mapper_is_replayed_directly():
    dead = "model.dead"
    mapper = _Unstacked({"model.": "mapped."}, drop=[dead])
    assert _tool().declared_in_module_space(_Model(mapper), [dead, "model.live"]) == {
        dead: None, "model.live": "mapped.live"}


def test_the_runtime_rename_mapper_takes_precedence_over_raw_weights():
    class ModernMapper(_Unstacked):
        def get_rename_mapper(self):
            return _Unstacked({"model.": "renamed."})

    mapper = ModernMapper({"model.": "raw."}, drop=["model.dead"])
    assert _tool().declared_in_module_space(_Model(mapper), ["model.dead", "model.live"]) == {
        "model.dead": "renamed.dead", "model.live": "renamed.live"}


def test_a_mapped_architecture_translates_every_target():
    mapper = _Mapper(_Unstacked({"model.language_model.": "language_model.model.",
                                 "model.visual.": "visual."}))
    targets = ["model.language_model.layers.1.mlp.experts",
               "model.language_model.layers.0.mlp.down_proj",
               "model.visual.blocks.3.mlp.down_proj"]
    assert _tool().declared_in_module_space(_Model(mapper), targets) == {
        "model.language_model.layers.1.mlp.experts": "language_model.model.layers.1.mlp.experts",
        "model.language_model.layers.0.mlp.down_proj":
            "language_model.model.layers.0.mlp.down_proj",
        "model.visual.blocks.3.mlp.down_proj": "visual.blocks.3.mlp.down_proj"}


def test_a_target_the_mapper_drops_is_reported_as_no_module():
    """A dropped target is not the identity: the runtime builds nothing for it."""
    dead = "model.dead.layers.0.proj"
    mapper = _Mapper(_Unstacked({"model.": "lm."}, drop=[dead]))
    got = _tool().declared_in_module_space(_Model(mapper), [dead, "model.layers.0.proj"])
    assert got[dead] is None
    assert got["model.layers.0.proj"] == "lm.layers.0.proj"


@pytest.mark.parametrize("target", ["Linear", "re:.*down_proj"])
def test_a_class_name_or_a_regex_target_is_left_alone(target):
    """compressed-tensors' own target shapes: only a dotted path is a path."""
    mapper = _Mapper(_Unstacked({"model.": "lm."}))
    assert _tool().declared_in_module_space(_Model(mapper), [target]) == {target: target}


# --- and the second half of the join: which DECLARATION a record belongs to ---
#
# Module space alone is not enough for an expert stack.  The checkpoint
# declares ``<layer>.mlp.experts``; vLLM builds the quant method for that
# prefix and attaches it to the ``RoutedExperts`` child it constructs
# underneath, so the record is read at ``<layer>.mlp.experts.routed_experts``.
# The first routed-MoE census (2026-09-04, `docs/measurements/
# tessera-moe-served-2026-09-04.md`) refused on six problems that were three
# names: each stack counted once as a route nothing declared and once as a
# declaration nothing served, while its record said `state: "served"`.

DENSE = "language_model.model.layers.0.mlp.down_proj"
STACK = "language_model.model.layers.1.mlp.experts"


def test_a_dense_record_joins_to_its_own_name():
    owner, problems = _tool().join_records_to_declared(
        {DENSE: {"kind": "dense"}}, {DENSE: "TESSERA_FP8"})
    assert owner == {DENSE: DENSE} and problems == []


def test_an_expert_record_joins_to_the_stack_that_declares_it():
    child = f"{STACK}.routed_experts"
    owner, problems = _tool().join_records_to_declared(
        {child: {"kind": "moe"}, DENSE: {"kind": "dense"}},
        {STACK: "TESSERA_FP8", DENSE: "TESSERA_FP8"})
    assert owner == {child: STACK, DENSE: DENSE}
    assert problems == []


def test_the_joined_stack_is_no_longer_missing_and_no_longer_undeclared():
    """The two halves of the defect, stated as the census states them."""
    tool = _tool()
    child = f"{STACK}.routed_experts"
    records, declared = {child: {"kind": "moe"}}, {STACK: "TESSERA_FP8"}
    owner, _ = tool.join_records_to_declared(records, declared)
    assert declared.get(owner.get(child, child)) == "TESSERA_FP8"   # not "declares none"
    assert sorted(set(declared) - set(owner.values())) == []        # not "reports no route"


def test_a_non_expert_record_under_a_declared_target_does_not_join():
    """The rule is narrow on purpose: ``kind`` is the record's own word.

    Anything else nested under a declared module is a route the checkpoint
    genuinely declares nothing for, and saying so is the census's job.
    """
    child = f"{STACK}.something_else"
    owner, problems = _tool().join_records_to_declared(
        {child: {"kind": "dense"}}, {STACK: "TESSERA_FP8"})
    assert owner == {} and problems == []


def test_an_expert_record_under_two_declarations_is_ambiguous_not_guessed():
    inner = f"{STACK}.inner"
    child = f"{inner}.routed_experts"
    owner, problems = _tool().join_records_to_declared(
        {child: {"kind": "moe"}}, {STACK: "TESSERA_FP8", inner: "TESSERA_FP8"})
    assert owner == {}
    assert len(problems) == 1 and "belongs to one declaration" in problems[0]


def test_a_record_that_is_its_own_declaration_wins_over_containment():
    """A stack that carries its own record joins to itself, not to a parent."""
    owner, problems = _tool().join_records_to_declared(
        {STACK: {"kind": "moe"}}, {STACK: "TESSERA_FP8"})
    assert owner == {STACK: STACK} and problems == []


def test_moe_cell_rung_requires_agreement_of_every_group_role():
    tool = _tool()
    scheme = {"structure": "routed_moe", "groups": {
        "w13": {"q256": [1024, 1024]}, "w2": {"q256": 1024}}}
    assert tool.declared_rung(scheme) == 1024
    scheme["groups"]["w2"]["q256"] = 896
    assert tool.declared_rung(scheme) is None
    del scheme["groups"]["w2"]["q256"]
    assert tool.declared_rung(scheme) is None


def _moe_agreement_fixture(symbol="vllm.fused_moe.modular_kernel:TRITON"):
    image = "example/runtime@sha256:" + "1" * 64
    child = f"{STACK}.routed_experts"
    records = {"decode": {child: {"kind": "moe", "policy": "TESSERA_FP8:resident",
        # The one-row forward the decode cell covers: a record counted as
        # decode evidence has to carry the shape that ran (#207).
        "symbol": symbol, "decoder": "torch_materialize_stock",
        "shape": "M1:N3584:K2048"}}}
    cell = {"id": "synthetic_moe_cell", "platform": "sm_121", "structure": "routed_moe",
        "family": "E4M3", "regime": "decode", "rungs_q256": [1024],
        "runtime": {"image": image, "execution_modes": ["eager"]},
        "requires_serve_flags": ["TESSERA_SERVE_MODE=resident"],
        "executes": [{"symbol": "vllm.fused_moe.modular_kernel",
                      "decoder": "torch_materialize_stock"}]}
    kwargs = {"phase_regimes": {"decode": "decode"}, "platform": "sm_121",
        "declared_rungs": {STACK: 1024}, "record_owners": {"decode": {child: STACK}},
        "families_by_route": {"TESSERA_FP8": "E4M3"},
        "runtime_image": image, "execution_mode": "eager"}
    return records, cell, kwargs


def test_moe_agreement_joins_the_child_to_its_declared_rung_and_structure():
    records, cell, kwargs = _moe_agreement_fixture()
    records["decode"][DENSE] = {"kind": "dense", "policy": "TESSERA_FP8:resident",
        "symbol": "torch._scaled_mm", "decoder": "torch_materialize_stock",
        "shape": "M1:N1024:K3072"}
    dense_cell = dict(cell, id="synthetic_dense_cell", structure="dense",
                      executes=[{"symbol": "torch._scaled_mm",
                                 "decoder": "torch_materialize_stock"}])
    kwargs["declared_rungs"][DENSE] = 1024
    kwargs["record_owners"]["decode"][DENSE] = DENSE
    block, problems = _tool().all_structure_agreement(records, cells=[cell, dense_cell], **kwargs)
    assert problems == []
    assert block["agrees"] is True
    assert block["structures"]["routed_moe"]["phases"]["decode"]["covered_by_cell"] == 1
    assert block["structures"]["dense"]["phases"]["decode"]["covered_by_cell"] == 1


def test_a_moe_cell_launch_disagreement_is_a_failure():
    records, cell, kwargs = _moe_agreement_fixture("wrong.kernel")
    block, problems = _tool().all_structure_agreement(records, cells=[cell], **kwargs)
    assert block["agrees"] is False
    assert len(problems) == 1 and "wrong.kernel" in problems[0]
    records, cell, kwargs = _moe_agreement_fixture()
    cell["executes"][0]["symbol"] = "vllm.fused_moe.modular_kernel:OTHER_BACKEND"
    block, problems = _tool().all_structure_agreement(records, cells=[cell], **kwargs)
    assert block["agrees"] is False and len(problems) == 1


def test_dense_cells_do_not_attest_moe_and_missing_owners_stay_unattested():
    records, cell, kwargs = _moe_agreement_fixture()
    cell["structure"] = "dense"
    block, problems = _tool().all_structure_agreement(records, cells=[cell], **kwargs)
    assert problems == [] and block["agrees"] is None
    assert block["structures"]["routed_moe"]["phases"]["decode"]["unattested"] == 1
    cell["structure"] = "routed_moe"
    kwargs["record_owners"] = {"decode": {}}
    block, problems = _tool().all_structure_agreement(records, cells=[cell], **kwargs)
    assert problems == [] and block["agrees"] is None


def test_validate_census_observations_honors_declared_activation_contract():
    """A tessera_activation_v1 checkpoint declares a non-default activation_contract per target."""
    tool = _tool()
    image = "example/runtime@sha256:" + "1" * 64
    child = f"{STACK}.routed_experts"
    t2 = "e4m3_per_row_unfloored_t2"
    t1 = "fp8_per_token_dynamic"
    rec_prefill = {
        DENSE: {"kind": "dense", "policy": "TESSERA_FP8:resident",
                "symbol": "tessera::rdna_regdirect_dense_e4m3_t2",
                "decoder": "native_rdna_regdirect_dense_e4m3_t2",
                "contract": t2, "state": "served", "shape": "M64:N2048:K2048", "platform": "gfx1201"},
        child: {"kind": "moe", "policy": "TESSERA_FP8:resident",
                "symbol": "tessera::rdna_regdirect_routed_e4m3_t2",
                "decoder": "native_rdna_regdirect_routed_e4m3_t2",
                "contract": t2, "state": "served", "shape": "M64:N3584:K2048", "platform": "gfx1201"},
    }
    rec_decode = {
        k: dict(v, shape="M1:" + v["shape"].split(":", 1)[1]) for k, v in rec_prefill.items()
    }
    def expected(family, regime, kind, operator):
        from tessera.serving.dispatch_spec import launch_pairs

        pairs = launch_pairs(family, structure="routed_moe" if kind == "moe" else "dense",
                             regime=regime, activation_contract=operator,
                             platform="gfx1201", include_experimental=True)
        if importlib.util.find_spec("torch") is not None:
            assert tool.expected_pairs(family, regime, kind, operator,
                                       compiled=False, platform="gfx1201") == pairs
        return pairs

    base_kwargs = dict(
        phases_by_rank={"prefill": [rec_prefill], "decode": [rec_decode]},
        identities=[{"rank": 0, "world_size": 1, "node": "celestia", "device": "cuda:0",
                     "local_rank": 0, "platform_token": "gfx1201", "runtime_image": image}],
        refusals_by_rank=[{}],
        declared={DENSE: "TESSERA_FP8", STACK: "TESSERA_FP8"},
        declared_rungs={DENSE: 768, STACK: 768},
        declared_contracts={DENSE: t2, STACK: t2},
        phase_plan={"phase_regimes": {"prefill": "batch", "decode": "decode"}, "expected_m": {}},
        mode="resident", platform="gfx1201", runtime_image=image, execution_mode="eager",
        compiled=False, cells=[],
        contract_for={"TESSERA_FP8": t1},
        expected=expected,
        symbol_for={"TESSERA_FP8": "torch._scaled_mm"},
        symbol_base=lambda s: s.split(":")[0] if "::" not in s else s,
        families_by_route={"TESSERA_FP8": "TESSERA_E4M3_K1"},
        policy_prefixes=("TESSERA_FP8:",),
    )
    checked = tool.validate_census_observations(**base_kwargs)
    assert checked["problems"] == [], checked["problems"]

    # Fail closed if a module declared T2 silently served T1.
    wrong_decode = {**rec_decode, DENSE: dict(rec_decode[DENSE], contract=t1)}
    bad = tool.validate_census_observations(
        **{**base_kwargs, "phases_by_rank": {"prefill": [rec_prefill], "decode": [wrong_decode]}}
    )
    assert any(f"contract={t1!r} != {t2!r}" in p for p in bad["problems"]), bad["problems"]

    wrong_decode[DENSE] = dict(rec_decode[DENSE], symbol="tessera::rdna_regdirect_dense_e4m3",
                               decoder="native_rdna_regdirect_dense_e4m3")
    bad = tool.validate_census_observations(
        **{**base_kwargs, "phases_by_rank": {"prefill": [rec_prefill], "decode": [wrong_decode]}})
    assert any(DENSE in p and "decoder" in p for p in bad["problems"]), bad["problems"]


def test_checkpoint_operators_for_body_and_draft():
    body, draft = ("model.language_model.layers.0.w", "model.language_model.layers.1.w")
    t2 = "e4m3_per_row_unfloored_t2"
    override = {"family": "TESSERA_FP8", "activation_contract": t2}
    groups = [{"scheme": override, "targets": [body, draft]},
              {"scheme": {"family": "TESSERA_FP8"}, "targets": ["legacy"]}]
    parse = _tool().checkpoint_operators
    assert parse(groups) == {body: t2, draft: t2, "legacy": "fp8_per_token_dynamic"}
    for invalid in ("", None, "unknown"):
        override["activation_contract"] = invalid
        with pytest.raises(ValueError, match="activation_contract"):
            parse(groups)
    override.update(activation_contract=t2, groups={"w2": {"activation_contract": "fp8_per_token_dynamic"}})
    with pytest.raises(ValueError, match="disagrees"):
        parse(groups)


def test_gfx1201_launch_scope_matches_runtime_dispatch_and_fallbacks():
    """RDNA census allows dense Triton fallback on one-term E4M3/BF16 and excludes CUDA routed/fused launches."""
    from tessera.metadata import BF16_ACTIVATION_CONTRACT, FP8_ACTIVATION_CONTRACT, FP8_T2
    from tessera.rdna_regdirect_launch import (
        RDNA_DENSE_BF16_PAIR, RDNA_DENSE_FP8_PAIR, RDNA_DENSE_FP8_T2_PAIR,
        RDNA_ROUTED_BF16_PAIR, RDNA_ROUTED_FP8_PAIR, RDNA_ROUTED_FP8_T2_PAIR,
    )
    from tessera.serving.dispatch_spec import (
        STRUCTURE_DENSE, STRUCTURE_ROUTED_MOE, TESSERA_BF16, TESSERA_FP8,
        WINDOW_GEMM_SYMBOL, launch_pairs,
    )

    triton_fp8 = (WINDOW_GEMM_SYMBOL, "native_window_gemm")
    triton_bf16 = (WINDOW_GEMM_SYMBOL, "native_window_gemm_bf16")

    # Qualified (non-experimental) gfx1201 pairs stay strictly RDNA register-direct.
    assert launch_pairs(TESSERA_FP8, structure=STRUCTURE_DENSE, regime="decode",
                        activation_contract=FP8_ACTIVATION_CONTRACT,
                        platform="gfx1201", include_experimental=False) == {RDNA_DENSE_FP8_PAIR}
    assert launch_pairs(TESSERA_BF16, structure=STRUCTURE_ROUTED_MOE, regime="decode",
                        activation_contract=BF16_ACTIVATION_CONTRACT,
                        platform="gfx1201", include_experimental=False) == {RDNA_ROUTED_BF16_PAIR}

    # Census (include_experimental=True) admits the one-term Triton dense fallbacks the loader can select,
    # never admits Triton for two-term FP8, and never admits CUDA fused dense or CUDA routed pairs on gfx1201.
    cases = (
        (TESSERA_FP8, STRUCTURE_DENSE, "dense", FP8_ACTIVATION_CONTRACT, {RDNA_DENSE_FP8_PAIR, triton_fp8}),
        (TESSERA_FP8, STRUCTURE_DENSE, "dense", FP8_T2, {RDNA_DENSE_FP8_T2_PAIR}),
        (TESSERA_FP8, STRUCTURE_ROUTED_MOE, "moe", FP8_ACTIVATION_CONTRACT, {RDNA_ROUTED_FP8_PAIR}),
        (TESSERA_FP8, STRUCTURE_ROUTED_MOE, "moe", FP8_T2, {RDNA_ROUTED_FP8_T2_PAIR}),
        (TESSERA_BF16, STRUCTURE_DENSE, "dense", BF16_ACTIVATION_CONTRACT, {RDNA_DENSE_BF16_PAIR, triton_bf16}),
        (TESSERA_BF16, STRUCTURE_ROUTED_MOE, "moe", BF16_ACTIVATION_CONTRACT, {RDNA_ROUTED_BF16_PAIR}),
    )
    tool = _tool()
    has_torch = importlib.util.find_spec("torch") is not None
    for family, structure, kind, operator, expected_set in cases:
        for regime in ("decode", "batch"):
            got = launch_pairs(family, structure=structure, regime=regime,
                               activation_contract=operator, platform="gfx1201", include_experimental=True)
            assert got == expected_set, (family, structure, operator, regime, got)
            if has_torch:
                assert tool.expected_pairs(family, regime, kind, operator,
                                           compiled=False, platform="gfx1201") == expected_set

    # End-to-end census replay on gfx1201: dense FP8 Triton fallback passes at an unattested rung,
    # while a CUDA BF16 routed launch is rejected even when no cell covers the rung.
    image = "example/runtime@sha256:" + "1" * 64
    child = f"{STACK}.routed_experts"
    base = dict(
        identities=[{"rank": 0, "world_size": 1, "node": "celestia", "device": "cuda:0",
                     "local_rank": 0, "platform_token": "gfx1201", "runtime_image": image}],
        refusals_by_rank=[{}],
        phase_plan={"phase_regimes": {"prefill": "batch", "decode": "decode"}, "expected_m": {}},
        mode="resident", platform="gfx1201", runtime_image=image, execution_mode="eager",
        compiled=False, cells=[],
        contract_for={TESSERA_FP8: FP8_ACTIVATION_CONTRACT, TESSERA_BF16: BF16_ACTIVATION_CONTRACT},
        expected=lambda fam, reg, knd, op: launch_pairs(
            fam, structure="routed_moe" if knd == "moe" else "dense", regime=reg,
            activation_contract=op, platform="gfx1201", include_experimental=True),
        symbol_for={TESSERA_FP8: "torch._scaled_mm", TESSERA_BF16: "torch.mm"},
        symbol_base=lambda s: s.split(":")[0] if "::" not in s else s,
        families_by_route={TESSERA_FP8: "TESSERA_E4M3_K1", TESSERA_BF16: "TESSERA_BF16_K1"},
        policy_prefixes=(f"{TESSERA_FP8}:", f"{TESSERA_BF16}:"),
    )
    fp8_triton = {
        "prefill": [{DENSE: {"kind": "dense", "policy": f"{TESSERA_FP8}:resident",
                             "symbol": triton_fp8[0], "decoder": triton_fp8[1],
                             "contract": FP8_ACTIVATION_CONTRACT, "state": "served",
                             "shape": "M64:N2048:K2048", "platform": "gfx1201"}}],
        "decode": [{DENSE: {"kind": "dense", "policy": f"{TESSERA_FP8}:resident",
                            "symbol": triton_fp8[0], "decoder": triton_fp8[1],
                            "contract": FP8_ACTIVATION_CONTRACT, "state": "served",
                            "shape": "M1:N2048:K2048", "platform": "gfx1201"}}],
    }
    ok = tool.validate_census_observations(
        phases_by_rank=fp8_triton, declared={DENSE: TESSERA_FP8}, declared_rungs={DENSE: 768},
        declared_contracts={DENSE: FP8_ACTIVATION_CONTRACT}, **base)
    assert ok["problems"] == [], ok["problems"]

    cuda_bf16_routed = {
        "prefill": [{child: {"kind": "moe", "policy": f"{TESSERA_BF16}:resident",
                             "symbol": "tessera::routed_window_classes",
                             "decoder": "native_routed_window_classes_bf16",
                             "contract": BF16_ACTIVATION_CONTRACT, "state": "served",
                             "shape": "M64:N3584:K2048", "platform": "gfx1201"}}],
        "decode": [{child: {"kind": "moe", "policy": f"{TESSERA_BF16}:resident",
                            "symbol": "tessera::routed_window_classes",
                            "decoder": "native_routed_window_classes_bf16",
                            "contract": BF16_ACTIVATION_CONTRACT, "state": "served",
                            "shape": "M1:N3584:K2048", "platform": "gfx1201"}}],
    }
    bad = tool.validate_census_observations(
        phases_by_rank=cuda_bf16_routed, declared={STACK: TESSERA_BF16}, declared_rungs={STACK: 768},
        declared_contracts={STACK: BF16_ACTIVATION_CONTRACT}, **base)
    assert any("native_routed_window_classes_bf16" in p for p in bad["problems"]), bad["problems"]
