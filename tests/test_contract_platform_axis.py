"""The platform axis: what a platform executes, said before a cell exists.

Until schema v10 ``lane_eligibility.platforms`` was a set of KEYS, and the
only thing read of it was whether a cell's platform was declared. A cell is a
RECEIPT, so that made "has this been served here" the only sentence the table
could form -- and there is no way in v9 to say the sentence an AMD box needs
said: this family has **no** native route on this device. Silence had to
stand in for it, and a silence is not an attestation.

These tests pin the grammar of an entry, the three rules v10 adds, and the
one thing a schema bump must not do: move a byte of what was already
attested.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from glm_nightly_cells import NIGHTLY_IMAGE, nightly_ids

from tessera.serving.contract import (
    LANE_ELIGIBILITY_SCHEMA,
    PLATFORM_ARCH_KEYS,
    PLATFORM_BACKENDS,
    _FAMILY_TO_ROUTE,
    cell_evidence,
    load_serving_contract,
    validate_serving_contract,
)
from tessera.serving.scheme import ROUTES

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "lane_eligibility_cells_v22.json"
CONTRACT = ROOT / "src" / "tessera" / "serving" / "runtime_contract.json"


@pytest.fixture(scope="module")
def contract():
    return load_serving_contract()


def _mutated(contract, mutate):
    """A deep copy with one edit, so a refusal is attributable to that edit."""
    payload = copy.deepcopy(contract)
    mutate(payload)
    return payload


# --------------------------------------------------------------------------
# What the packaged document says


def test_the_packaged_contract_validates_at_v33(contract):
    """v25 adds a top-level block; v26 and v27 do not move the lane schema either.

    The rule the v24 changelog entry states, pinned here so each bump has to
    decide the same question out loud: a contract_version bump that only ADDS
    -- cells at v24, a whole ``activation_quantizers`` table at v25, an
    optional per-format ``structures`` list at v27 -- is additive for a v10
    reader and leaves ``lane_eligibility.schema`` alone.  A bump that changes
    what a field MEANS moves the schema string and fails a v10 reader closed,
    exactly as v10 did to v9.

    v25 is the second kind of additive and the harder one to judge, so it is
    said here rather than only in the changelog: the new block is keyed by
    platform and validated against the CELLS, and it changes no value any
    existing field carries.  A v10 reader that has never heard of it resolves
    every cell with the code it already has.

    v26 (tessera#492) is the one bump in this run that moved a VALUE rather
    than adding a key -- ``tensor_parallel.units[TESSERA_E2M1_K2].loader_axes
    .row`` from refused to sharded -- and it still moved no lane-eligibility
    field: a v10 reader resolves every cell as before and only a TP planner
    reads the axis.  v27 adds ``structures`` (validated against
    ``scheme.MOE_BUILDERS``) and no cell.  v28 (#506) adds the two routed
    ``TESSERA_E2M1_K2`` cells and leaves ``tensor_parallel`` at a world of 1.
    v29 (#506, #514) raises ``tensor_parallel`` to a world of 2 on a named
    world-size receipt and publishes ``kv_head_replication`` (#330); no lane
    field moves, so both are additive for a v10 lane reader.  v30 (the A4
    whole-weight-expansion retirement) REMOVES one ``native_extensions``
    entry and moves no lane field: the extension list is a loadable-library
    table a fingerprint reads, every cell and rung stays byte for byte, and
    the retired decoder's historical receipts keep naming it.

    v31 (tessera#538) is the first bump in this run that is NOT additive and
    still does not move the lane schema: it WITHDRAWS eight dense cells whose
    ``executes`` named the retired window-GEMV dispatch, and nulls gfx1201's
    ``serve_image`` because a platform with no cells attests no image.  A v10
    reader resolves every remaining cell with the code it already has and reads
    the withdrawn combinations as absent, which is the answer the schema
    already defines for them; what changed is the ANSWER, not the grammar, so
    the schema string stays and the changelog carries the consumer warning.

    v33 (tessera#555) changes what a field MEANS outside the lane table and
    still does not move the lane schema: ``activation_quantizers`` platform
    entries go from one attestation object to a LIST of one attestation per
    image the platform publishes, because the fp4 rounding decision belongs to
    the runtime's compiled operator and two builds of one operator are two
    objects.  The activation-quantizer schema therefore moves v1 to v2 and a
    v1 reader fails closed on the name; a v10 lane reader resolves every cell
    with the code it already has, since no cell, rung, route, launch, grade,
    KL entry, qualification, TP/EP bound or served byte moves.  The consumer
    migration is to admit an fp4 cell only under an attestation whose image is
    the executing one.  NUMBERING NOTE: drafted as v32; PR #560 leg 2 landed
    its v32 first (routed reader widen), so this change is v33.

    v34 (tessera#545) is ADDITIVE for a lane reader and still does not move
    the lane schema: it MINTS four dense cells --
    ``tessera_{e4m3_k1,bf16_k1}_dense_sm121_{decode,batch}`` -- for the launch
    ``fp8_route.apply`` and ``bf16_route.apply`` have made since ``1b767a207``,
    ``tessera::window_gemm_dense`` / ``native_window_gemm``, on four served
    censuses taken on the platform's own ``serve_image``
    (``docs/measurements/tessera-window-gemm-census-2026-09-21.md``), and
    removes that pair from ``scheme.EXPERIMENTAL_LAUNCHES`` in the same change
    because ``_validate_cell_executes`` derives ``executes`` from
    ``route_launches`` with ``include_experimental=False``.  A v10 reader
    resolves the four new cells with the code it already has and reads four
    combinations that previously resolved ``unattested``.  It is NOT additive
    for a reader that derives ``executes`` from ``scheme.route_launches``
    itself.  It does not restore the gfx1201 cells v31 withdrew: no ROCm
    census of this launch exists.

    v35 (tessera#607) is ADDITIVE and moves no schema: a third sm_121
    ``activation_quantizers`` entry carries the fp4 table the routed E2M1_K2
    cells' own runtime image emitted, byte-identical to the two already
    published.  No cell, rung, route or launch moves.

    v36 (tessera#609) is ADDITIVE for a lane reader and moves no schema:
    ``scheme.MOE_BUILDERS`` gains the BF16 expert builder, so the
    ``TESSERA_BF16_K1`` format row's ``structures`` becomes ``[dense,
    routed_moe]``, and the stack's one launch (the compact adapter under the
    folded arithmetic) enters ``EXPERIMENTAL_LAUNCHES``.  No cell is minted:
    a routed BF16 stack still resolves unattested.

    v37 (tessera#614) is NOT additive for a lane reader and moves no schema:
    the dense BF16 route moves to the folded arithmetic and stamps
    ``native_window_gemm_folded``, which enters ``EXPERIMENTAL_LAUNCHES``, and
    the two ``tessera_bf16_k1_dense_sm121_{decode,batch}`` cells v34 minted on
    the epilogue kernel are withdrawn.  A v10 reader resolves dense BF16 at
    q256 1792 on sm_121 as unattested, as it did from v31 to v33.  The format
    row, its attested rung and wire stamp, and every other cell are unchanged.

    v38 (tessera#604) is NOT additive for a lane reader and moves no schema:
    eight resident, eager cells are minted on the GLM serving image for the
    dense epilogue and folded GEMMs and the compact window MoE adapter in both
    arithmetics, three pairs leave ``EXPERIMENTAL_LAUNCHES``, the FP8 routed
    materialising launch leaves ``ROUTE_LAUNCHES``, and the two routed E4M3
    cells that named it are withdrawn.  A v10 reader resolves every cell with
    the code it already has; what moved is which combinations resolve, and the
    E4M3/BF16 format rows' attested rungs.

    v39 (tessera#604, second half) is NOT additive for a lane reader and moves
    no schema: four E2M1 cells are withdrawn (the pin-image dense pair on
    ``(torch._scaled_mm, native_span2)`` and the a5424378 routed pair on the
    materialising launch) with both launch rows, four resident, eager E2M1
    cells are minted on the GLM serving image on the two native A4 pairs,
    which leave ``EXPERIMENTAL_LAUNCHES``, six v38 cells widen their rungs,
    and the image gains an ``activation_quantizers`` entry.  The E4M3/BF16
    format rows' attested rungs widen; the E2M1 row's shrink to 896.

    v40 (tessera#599 step 2) is additive and moves no schema: a
    ``producer_interface`` block publishes the export drivers'
    ``--producer-authority`` option as data, and no cell, rung, route or
    format row moves.

    v41 is additive too: a cell's ``runtime`` accepts the optional
    ``tessera_commit`` / ``serving_source_sha256`` pair and the route-trace
    header carries the same digest.  No cell stamps it yet.

    v42 (tessera#640) is ADDITIVE for a lane reader and moves no schema:
    ``native_extensions`` gains the fused routed window lane's two libraries,
    the two lane-bearing launch rows enter ``scheme.ROUTE_LAUNCHES`` (the
    first since v31), and the four window routed cells
    ``tessera_{e4m3,bf16}_k1_routed_moe_sm121_{decode,batch}_resident`` name
    the fused pair beside the compact pair they already named, on a served
    census of the rate-4 u1 stub B.  The compact pair stays attested (it
    serves every stack the lane refuses and ``TESSERA_ROUTED_FUSED=0``), so a
    v10 reader that admitted those cells before admits them still and reads
    one more launch.  No rung, route, flag or format row moves.

    v43 (the dense follow-up to tessera#640) is additive the same way: two
    more lane-bearing rows -- the fused window kernel's DENSE identity,
    ``tessera::fused_window_dense`` under one decoder per arithmetic -- enter
    the two window families' dense launches, and the six dense cells whose
    rungs reach the lane's predicate (the two pinned-image E4M3 cells and the
    four GLM-image E4M3/BF16 cells) name the fused pair beside the Triton pair,
    each on a served census of its own image.  No image, rung, flag or format
    row moves; the pin is unchanged.

    v44 (tessera#687) is ADDITIVE for a lane reader and moves no schema: the
    exporter became the supported entry point ``src/tessera/export_serving``
    (``python -m tessera.export_serving``), so the ``producer_interface``
    reuse-authority drivers list names the package path alongside the
    ``experiments/`` shim row (tessera#691 item 1).  The option a driver must
    declare is unchanged; no cell, rung, route, launch, grade, format row
    or flag moves.

    v45 (tessera#694) widens the two fused lanes' published predicate:
    ``lane.requires.column_rates`` moves from ``[4]`` to ``[1..8]`` on both
    entries -- the kernel reads the wire's run table at every rate -- and a
    structure-scoped ``column_rates_routed_moe`` ``[1..6]`` enters beside it:
    the routed-expert (gate/up, two-table) launch does not fit sm_121's
    101,376 B per-block shared memory above rate 6, so an expert stack there
    keeps the compact adapter while the one-table down/dense launch reads
    every rate.  Every rung of the two window families up to rate 6 reaches
    the fused pair the way q256 1024 did.  The cells' ``executes`` are
    unchanged -- each routed/dense window cell already named the fused pair
    beside the compact/Triton pair on a rung set that includes 1024 (all of
    them at rates <= 6), and the derivation now reaches it at their other
    rungs too.  NOT additive for a validator: ``column_rates_routed_moe`` is
    a new ``lane.requires`` field a v44 reader (and PrismaQuant's mirror of
    the roster) refuses, the fail-closed direction.  (v44 is tessera#691's.)

    v50 (tessera#750) MOVES the lane schema to v11, because what a cell
    covers changes meaning: a cell used to cover exactly its ``rungs_q256``;
    it now also covers every rung its family's ``allowable_rungs`` rule admits
    in one of its ``run_tables`` (the run tables of its census rungs,
    derived).  A v10 reader that kept reading ``rungs_q256`` alone would
    refuse rungs this build serves and exports, and a v10 reader that ignored
    unknown cell fields would do the same silently, so the schema string
    moves and a v10 reader fails closed on the name.
    """
    assert int(contract["contract_version"]) >= 45
    from tessera.rdna_regdirect_launch import RDNA_REGDIRECT_PLATFORMS

    fused = "tessera.routed_fused.FusedRoutedWindowMoE.__call__"
    for cell in contract["lane_eligibility"]["cells"]:
        # The fused window MoE is the CUDA routed launch; RDNA cells name their own (v82).
        window_routed = (cell["structure"] == "routed_moe"
                         and cell["family"] in {"TESSERA_E4M3_K1", "TESSERA_BF16_K1"}
                         and cell["platform"] not in RDNA_REGDIRECT_PLATFORMS
                         and cell["activation_contract"] == ROUTES[_FAMILY_TO_ROUTE[cell["family"]]]["activation_contract"])
        assert "TESSERA_ROUTED_FUSED=0" not in cell["requires_serve_flags"], cell["id"]
        assert any(e["symbol"] == fused for e in cell["executes"]) == window_routed, cell["id"]
    assert "activation_quantizers" in contract
    assert "producer_interface" in contract
    assert all("structures" in entry for entry in contract["formats"])
    assert contract["lane_eligibility"]["schema"] == LANE_ELIGIBILITY_SCHEMA
    old_reader = copy.deepcopy(contract)
    old_reader["lane_eligibility"]["schema"] = "tessera.lane-eligibility.v11"
    with pytest.raises(ValueError, match="lane_eligibility.schema"):
        validate_serving_contract(old_reader)


def test_v46_publishes_the_e4m3_instruction_library(contract):
    """v46 adds the E4M3 family's own tensor-core instruction as a third
    library of the fused window source (``tessera_routed_fused_mma_e4m3``):
    one more ``native_extensions`` entry and two lane-bearing launch rows.
    v46 kept both rows in ``scheme.EXPERIMENTAL_LAUNCHES``; v47 attests them
    (below)."""
    from tessera.serving.dispatch_spec import WINDOW_CLASS_LAUNCHES

    assert int(contract["contract_version"]) >= 46
    by_name = {e["module_name_prefix"]: e for e in contract["native_extensions"]}
    mma = by_name["tessera_routed_fused_mma_e4m3"]
    # v85 (tessera#1239): the decoder the class launch stamps, not the retired fused name.
    assert mma["lane"]["decoder"] == WINDOW_CLASS_LAUNCHES["e4m3mma"]["decoder"]
    assert mma["lane"]["requires"]["column_rates_routed_moe"] == list(range(1, 9))
    assert mma["source"] == by_name["tessera_routed_fused_e4m3"]["source"]


def test_historical_e4m3_cells_retain_their_instruction_pairs(contract):
    """Check the v47 launches and the v70 IMG-N TP2 receipt."""
    from tessera.serving.scheme import EXPERIMENTAL_LAUNCHES

    assert int(contract["contract_version"]) >= 47
    assert not EXPERIMENTAL_LAUNCHES & {
        ("tessera.routed_fused.FusedRoutedWindowMoE.__call__", "native_routed_fused_window_e4m3mma"),
        ("tessera::fused_window_dense", "native_fused_window_dense_e4m3mma")}
    from tessera.rdna_regdirect_launch import RDNA_REGDIRECT_DECODERS, RDNA_REGDIRECT_PLATFORMS

    dense_mma = "native_fused_window_dense_e4m3mma"
    routed_mma = "native_routed_fused_window_e4m3mma"
    historical = {
        "tessera_e4m3_k1_dense_sm121_decode": "sha256:61fc8a89",
        "tessera_e4m3_k1_dense_sm121_batch": "sha256:61fc8a89",
        "tessera_e4m3_k1_dense_sm121_decode_resident": "sha256:f8dbe1a0",
        "tessera_e4m3_k1_dense_sm121_batch_resident": "sha256:f8dbe1a0",
        "tessera_e4m3_k1_routed_moe_sm121_decode_resident": "sha256:f8dbe1a0",
        "tessera_e4m3_k1_routed_moe_sm121_batch_resident": "sha256:f8dbe1a0",
        **{cell_id: "sha256:5be13705" for cell_id in nightly_ids()
           if cell_id.startswith("tessera_e4m3_k1_")},
    }
    named = {}
    for cell in contract["lane_eligibility"]["cells"]:
        decoders = {e["decoder"] for e in cell["executes"]}
        if cell["platform"] in RDNA_REGDIRECT_PLATFORMS:
            # The e4m3mma instruction is CUDA's; an RDNA cell names only register-direct pairs.
            assert decoders <= RDNA_REGDIRECT_DECODERS, cell["id"]
            continue
        if cell["family"] != "TESSERA_E4M3_K1":
            assert not decoders & {dense_mma, routed_mma}, cell["id"]
            continue
        if cell["id"] not in historical:
            continue
        if cell["structure"] == "dense":
            assert {"native_fused_window_dense", dense_mma} <= decoders, cell["id"]
            assert routed_mma not in decoders, cell["id"]
        elif cell["runtime"]["image"] == NIGHTLY_IMAGE:
            # #1699: glm53_img_n_v70_tp2_census.json measures this exact pair.
            assert cell["id"] in nightly_ids("routed_moe"), cell["id"]
            assert {(e["symbol"], e["decoder"]) for e in cell["executes"]} == {
                ("tessera.routed_fused.FusedRoutedWindowMoE.__call__",
                 "native_routed_window_classes_e4m3mma")}, cell["id"]
        else:
            assert {"native_routed_fused_window", routed_mma} <= decoders, cell["id"]
            assert dense_mma not in decoders, cell["id"]
        named[cell["id"]] = cell["runtime"]["image"].rsplit("@", 1)[-1][:15]
    assert named == historical


def test_every_platform_entry_carries_the_v10_shape(contract):
    platforms = contract["lane_eligibility"]["platforms"]
    assert set(platforms) == {"sm_121", "gfx1151", "gfx1201"}
    families = set(_FAMILY_TO_ROUTE)
    for key, entry in platforms.items():
        assert entry["backend"] in PLATFORM_BACKENDS, key
        assert PLATFORM_ARCH_KEYS[entry["backend"]] in entry, key
        assert set(entry["executes"]) == families, key
        assert "serve_image" in entry, key


def test_a_non_null_executes_value_is_its_route_s_own_constant(contract):
    """Derived, never transcribed: the value is the dispatch's or it is a
    claim about a runtime nobody read."""
    for key, entry in contract["lane_eligibility"]["platforms"].items():
        for family, value in entry["executes"].items():
            if value is None:
                continue
            assert value == ROUTES[_FAMILY_TO_ROUTE[family]]["activation_contract"], (key, family)


def test_an_amd_platform_names_its_own_backend_and_arch(contract):
    """``hip`` and the ``gcn_arch`` the key spells; BF16 (W16A16) is backed on both."""
    platforms = contract["lane_eligibility"]["platforms"]
    for key in ("gfx1151", "gfx1201"):
        entry = platforms[key]
        assert entry["backend"] == "hip", key
        assert entry["gcn_arch"] == key, key
        assert entry["executes"]["TESSERA_BF16_K1"] == "bf16_unquantized", key
        # Rob's ruling: BF16 (W16A16) is the AMD lane. A quantized family is backed on an
        # AMD platform only where a served cell on that platform attests it (gfx1201 at v82);
        # elsewhere (gfx1151) null says somebody looked and found no native route.
        for family in ("TESSERA_E4M3_K1", "TESSERA_E2M1_K2"):
            attested = any(c["platform"] == key and c["family"] == family
                           for c in contract["lane_eligibility"]["cells"])
            assert (entry["executes"][family] is not None) == attested, (key, family)


def test_a_platform_serves_an_image_iff_a_cell_on_it_attests_one(contract):
    """v10's rule, read off the cells rather than off a roster of platforms.

    gfx1201's #460 cells were withdrawn at v31 and v82 (#2422) minted its
    register-direct cells; gfx1151 has never had a receipt. Whichever platforms
    those are on the day this runs, a platform's ``serve_image`` is null exactly
    when no cell names it, and otherwise is an image one of its own cells attests.
    """
    block = contract["lane_eligibility"]
    for key, entry in block["platforms"].items():
        images = {c["runtime"]["image"] for c in block["cells"] if c["platform"] == key}
        assert (entry["serve_image"] is None) == (not images), key
        assert entry["serve_image"] is None or entry["serve_image"] in images, key


def test_a_platform_with_no_cells_may_not_name_a_serve_image(contract):
    """v10's rule, driven: name a digest on a platform no cell attests and the
    document must refuse."""
    bare = next(key for key in contract["lane_eligibility"]["platforms"]
                if not any(c["platform"] == key for c in contract["lane_eligibility"]["cells"]))
    payload = _mutated(contract, lambda c: c["lane_eligibility"]["platforms"][bare]
                       .__setitem__("serve_image", "example.invalid/rocm@sha256:" + "0" * 64))
    with pytest.raises(ValueError, match="no cell on this platform attests any image"):
        validate_serving_contract(payload)


def test_the_withdrawn_gfx1201_receipt_is_still_on_the_tree(contract):
    """The measurement outlives the cell, and is where the digest now lives.

    Withdrawing the two gfx1201 cells does not retract what was measured on
    2026-09-13; it retracts the claim that today's build executes it.  The
    receipt stays in the tree, carries the ROCm image digest the platform entry
    no longer names, and is what a re-attestation would be compared against.
    """
    receipt = ROOT / "docs/measurements/tessera-gfx1201-bf16-k1-served-2026-09-13.md"
    assert receipt.is_file()
    assert "sha256:0461258dfe253a3e0baca9c62804a4b41a21ab445b2624b6fca0d51711e14000" in (
        receipt.read_text(encoding="utf-8"))
    assert not [c for c in contract["lane_eligibility"]["cells"]
                if any(e["symbol"] == "torch.mm" for e in c["executes"])]


# --------------------------------------------------------------------------
# Nothing already attested moved


def test_the_surviving_v22_sm121_cells_are_byte_identical(contract):
    """Preserve the original bytes of each surviving historical receipt.

    A withdrawal must not silently replace the stored digest.
    This check does not require a withdrawn launch to remain in the current contract.
    """
    raw = CONTRACT.read_text(encoding="utf-8")
    recorded = json.loads(FIXTURE.read_text(encoding="utf-8"))
    marker = '"cells": ['
    start = raw.index(marker) + len(marker)
    decoder = json.JSONDecoder()
    end, span = start, []
    for _ in range(recorded["cells"]):
        while raw[end] in " \n\r\t,":
            end += 1
        value, end = decoder.raw_decode(raw, end)
        span.append(value)
    lifted = raw[start:end].encode("utf-8")
    assert [cell["platform"] for cell in span] == ["sm_121"] * recorded["cells"], (
        "the surviving v22 cells are no longer the first elements of the array; "
        "this span is what the fixture's digest was taken over")
    assert len(lifted) == recorded["bytes"], (
        "the surviving v22 sm_121 cells changed length; a version bump must not "
        "edit a receipt")
    assert hashlib.sha256(lifted).hexdigest() == recorded["sha256"], (
        "the surviving v22 sm_121 cells changed bytes at the same length; "
        "regenerate the fixture only if a receipt was deliberately re-measured")



def test_no_shipped_cell_is_compile_only(contract):
    """The premise of the rule below: it cannot touch what is already here."""
    cells = contract["lane_eligibility"]["cells"]
    assert [c for c in cells if c["qualification"] == "compile_only"] == []
    assert {c["route_status"] for c in cells} == {"backed_with_serve_flag"}


# --------------------------------------------------------------------------
# The rules v10 adds, each shown refusing


def test_a_platform_entry_must_be_an_object(contract):
    payload = _mutated(contract, lambda c: c["lane_eligibility"]["platforms"].__setitem__(
        "gfx1151", {}))
    with pytest.raises(ValueError, match="backend"):
        validate_serving_contract(payload)


def test_a_platform_may_not_carry_two_architecture_spellings(contract):
    def mutate(c):
        c["lane_eligibility"]["platforms"]["gfx1151"]["compute_capability"] = [12, 0]
    with pytest.raises(ValueError, match="two devices sharing an identity"):
        validate_serving_contract(_mutated(contract, mutate))


def test_a_gcn_arch_may_not_carry_its_feature_suffixes(contract):
    def mutate(c):
        c["lane_eligibility"]["platforms"]["gfx1201"]["gcn_arch"] = "gfx1201:xnack-"
    with pytest.raises(ValueError, match="bare architecture name"):
        validate_serving_contract(_mutated(contract, mutate))


def test_executes_must_answer_for_every_family(contract):
    """A family left out is a question declined, not an unbacked route."""
    def mutate(c):
        del c["lane_eligibility"]["platforms"]["gfx1151"]["executes"]["TESSERA_E4M3_K1"]
    with pytest.raises(ValueError, match="null is the way to say unbacked"):
        validate_serving_contract(_mutated(contract, mutate))


def test_a_platform_may_not_name_a_contract_the_dispatch_does_not_run(contract):
    def mutate(c):
        c["lane_eligibility"]["platforms"]["gfx1151"]["executes"][
            "TESSERA_E4M3_K1"] = "fp8_per_token_dynamic_wna16"
    with pytest.raises(ValueError, match="does not get to name a contract"):
        validate_serving_contract(_mutated(contract, mutate))


def test_a_cell_on_a_null_entry_is_refused(contract):
    """The document contradicting itself: an unbacked platform states the
    fact in ``executes``, it does not mint cells."""
    def mutate(c):
        block = c["lane_eligibility"]
        block["platforms"]["sm_121"]["executes"]["TESSERA_E4M3_K1"] = None
    with pytest.raises(ValueError, match="the opposite claim"):
        validate_serving_contract(_mutated(contract, mutate))


def test_compile_only_cannot_carry_a_backed_route_status(contract):
    """A compile receipt proves a toolchain fact; backed needs a device."""
    def mutate(c):
        c["lane_eligibility"]["cells"][0]["qualification"] = "compile_only"
    with pytest.raises(ValueError, match="compile receipt proves a toolchain fact"):
        validate_serving_contract(_mutated(contract, mutate))


def test_compile_only_is_admissible_when_the_route_is_unbacked(contract):
    """The rule bounds the pairing; it does not ban the qualification."""
    def mutate(c):
        cell = c["lane_eligibility"]["cells"][0]
        cell["qualification"] = "compile_only"
        cell["route_status"] = "unbacked"
    validate_serving_contract(_mutated(contract, mutate))


def test_a_platform_with_cells_may_not_name_a_null_serve_image(contract):
    def mutate(c):
        c["lane_eligibility"]["platforms"]["sm_121"]["serve_image"] = None
    with pytest.raises(ValueError, match="nobody has served here"):
        validate_serving_contract(_mutated(contract, mutate))


def test_a_platform_without_cells_may_not_name_a_serve_image(contract):
    """Driven on ``gfx1151``, which is the platform that still has none.

    It was driven on ``gfx1201`` until #460 minted that platform's cells.
    The mutation then hit the neighbouring rule instead -- a serve image no
    cell of the platform attests -- whose message contains this one's as a
    substring, so the test went on passing while testing something else.
    """
    def mutate(c):
        c["lane_eligibility"]["platforms"]["gfx1151"]["serve_image"] = (
            c["versions"]["default_serve_image"])
    with pytest.raises(ValueError, match="no cell on this platform"):
        validate_serving_contract(_mutated(contract, mutate))


def test_a_serve_image_must_be_one_of_the_platform_s_own_receipts(contract):
    def mutate(c):
        c["lane_eligibility"]["platforms"]["sm_121"]["serve_image"] = (
            "vllm/vllm-openai@sha256:" + "0" * 64)
    with pytest.raises(ValueError, match="which no cell on this platform"):
        validate_serving_contract(_mutated(contract, mutate))


def test_a_platform_can_attest_more_than_its_serve_image(contract):
    block = contract["lane_eligibility"]
    images = {cell["runtime"]["image"] for cell in block["cells"]
              if cell["platform"] == "sm_121"}
    serve_image = block["platforms"]["sm_121"]["serve_image"]
    assert serve_image in images
    assert images - {serve_image}


def test_the_changelog_is_newest_first_and_heads_at_the_contract_version(contract):
    """A reader takes ``changelog[0]`` as the current version's account.

    Two PRs that each minted a version (tessera#693 v43, tessera#691 v44) left
    the later entry below the earlier one; nothing refused it.  The changelog
    is strictly descending and its head is the packaged ``contract_version``.
    """
    versions = [int(entry["contract_version"]) for entry in contract["changelog"]]
    assert versions[0] == int(contract["contract_version"]), versions[:3]
    assert all(a > b for a, b in zip(versions, versions[1:])), [
        (a, b) for a, b in zip(versions, versions[1:]) if a <= b]


def test_v56_publishes_the_decode_once_prefill_lane_unattested(contract):
    """v56 (tessera#931): the FP8 dense route's decode-once prefill lane enters
    ``scheme.ROUTE_LAUNCHES`` (dense, resident only, no extension lane) and
    ``EXPERIMENTAL_LAUNCHES`` together, so no cell names it."""
    from tessera.serving.scheme import (DECODE_ONCE_DENSE_SYMBOL, EXPERIMENTAL_LAUNCHES,
                                        ROUTE_LAUNCHES, TESSERA_FP8)

    assert int(contract["contract_version"]) >= 56
    pair = (DECODE_ONCE_DENSE_SYMBOL, "native_window_decode_once_e4m3")
    assert pair in EXPERIMENTAL_LAUNCHES
    rows = [l for l in ROUTE_LAUNCHES[TESSERA_FP8] if (l["symbol"], l["decoder"]) == pair]
    assert len(rows) == 1
    assert rows[0]["modes"] == ("resident",) and rows[0]["lane"] is None
    for cell in contract["lane_eligibility"]["cells"]:
        assert pair not in {(e["symbol"], e["decoder"]) for e in cell["executes"]}, cell["id"]


def test_t16_cutover_withdraws_the_bf16_cells_and_their_attestation(contract):
    """Historical folded receipts do not qualify the new BF16 decoder identities."""
    unit = next(u for u in contract["tensor_parallel"]["units"]
                if u["unit"] == "TESSERA_BF16_K1")
    assert unit["max_world_size"] == 1
    assert "world_size_receipt" not in unit
    from tessera.serving.scheme import STRUCTURES, TESSERA_BF16, launch_pairs

    for structure in STRUCTURES:
        # The withdrawal is CUDA's; v82 qualified the RDNA register-direct BF16 pairs on gfx1201.
        assert not launch_pairs(TESSERA_BF16, structure=structure, platform="sm_121")
        assert launch_pairs(TESSERA_BF16, structure=structure, platform="sm_121", include_experimental=True)


# --- a runtime receipt does not attest the output of every later encoder (#198) ---


#: The artifact the encoder-scope measurement was taken on: the E4M3 dense cells
#: contract v31 withdrew were minted on ``gbfam/qwen3-0.6b-tessera-e4m3-reach-
#: gridbook``, and #198's question is whether their runtime receipt still speaks
#: for bytes a later encoder writes.  The predicate is the SCOPE a cell carries,
#: not its (family, structure): the v34 E4M3 dense cells (tessera#545) are the
#: same family and structure and were served on different bytes
#: (``ts104-gemv-rates/qwen3-0.6b-uniform-R1024``) with no encoder comparison
#: recorded, so their scope is null -- which ``cell_evidence`` permits by name.
#: Keying on (family, structure) read them as the historical ones and
#: subscripted that null.
def affected(cell):
    return cell["evidence"]["artifact"] is not None


def artifact():
    return {
        "id": "gbfam/qwen3-0.6b-tessera-e4m3-reach-gridbook",
        "encoder_commit": "8070ec6c4e0448826cda3f3f8d9401a125444e3b",
        "reencode": {
            "encoder_commit": "b" * 40,
            "unit": "model.layers.0.mlp.down_proj",
            "payload": "different", "metric": "weight_sse",
            "weight_error": "lower",
            "receipt": "docs/measurements/encoder-evidence-scope-2026-09-05.md",
        },
    }


def test_historical_e4m3_cells_scope_their_encoder_evidence():
    doc = load_serving_contract()
    root = Path(__file__).resolve().parents[1]
    measurement = json.loads((root / "docs/measurements/encoder-evidence-scope-minor7-2026-09-05.json").read_text())
    for cell in doc["lane_eligibility"]["cells"]:
        scope = cell["evidence"]["artifact"]
        if affected(cell):
            assert scope["id"] == artifact()["id"]
            assert scope["encoder_commit"] == artifact()["encoder_commit"]
            assert scope["reencode"]["payload"] == "different"
            assert scope["reencode"]["metric"] == "weight_sse"
            assert scope["reencode"]["unit"] == "model.layers.0.mlp.down_proj"
            assert (root / scope["reencode"]["receipt"]).is_file()
            assert scope["reencode"]["encoder_commit"] == measurement["encoder_commit"]
            assert scope["reencode"]["unit"] == measurement["target"]
            assert measurement["same_payload"] is False
            old = measurement["arms"]["historical"]["sse"]
            new = measurement["arms"]["current"]["sse"]
            relation = "lower" if new < old else "equal" if new == old else "higher"
            assert scope["reencode"]["weight_error"] == relation
        else:
            assert scope is None  # No reproduction measurement was taken for these artifacts.
        assert cell_evidence(cell)["artifact"] == scope


def test_historical_dense_cells_carry_no_encoder_scope():
    """The v34, v38 and v48 E4M3 censuses did not measure an encoder comparison."""
    doc = load_serving_contract()
    cells = {cell["id"]: cell for cell in doc["lane_eligibility"]["cells"]}
    historical = {
        "tessera_e4m3_k1_dense_sm121_decode", "tessera_e4m3_k1_dense_sm121_batch",
        *(f"tessera_e4m3_k1_dense_sm121_{regime}_resident" for regime in ("decode", "batch")),
        *(cell_id for cell_id in nightly_ids("dense") if cell_id.startswith("tessera_e4m3_k1_"))}
    for cell_id in historical:
        cell = cells[cell_id]
        assert cell["evidence"]["artifact"] is None, cell_id
        assert cell_evidence(cell)["artifact"] is None, cell_id


def test_missing_artifact_scope_is_not_read_as_current_encoder_evidence():
    doc = load_serving_contract()
    doc["lane_eligibility"]["cells"][0]["evidence"].pop("artifact", None)
    with pytest.raises(ValueError, match="evidence is missing.*artifact"):
        validate_serving_contract(doc)


def test_weight_screen_never_promotes_the_served_evidence_grade():
    cell = copy.deepcopy(load_serving_contract()["lane_eligibility"]["cells"][0])
    # A weight screen adds no KL entry. The cell keeps the KL entries it
    # holds (tessera#1152: a decode cell cites the open graph gap), and the
    # grade stays route_only.
    kl_before = copy.deepcopy(cell["evidence"]["kl"])
    cell["evidence"]["artifact"] = artifact()
    parsed = cell_evidence(cell)
    assert parsed["grade"] == "route_only"
    assert parsed["kl"] == kl_before
    assert parsed["artifact"] == artifact()


@pytest.mark.parametrize("path,value,field", [
    (("id",), "/box/checkpoint", "id"),
    (("id",), "../checkpoint", "id"),
    (("encoder_commit",), "8070ec6", "encoder_commit"),
    (("reencode", "encoder_commit"), "master", "encoder_commit"),
    (("reencode", "unit"), "", "unit"),
    (("reencode", "payload"), "probably_same", "payload"),
    (("reencode", "metric"), "served_kl", "metric"),
    (("reencode", "weight_error"), "conservative_kl", "weight_error"),
    (("reencode", "receipt"), "/box/run.json", "receipt"),
    (("reencode", "receipt"), "docs/measurements/../escape.md", "receipt"),
    (("reencode", "payload"), "identical", "weight_error"),
])
def test_malformed_artifact_scope_is_refused_by_field(path, value, field):
    cell = copy.deepcopy(load_serving_contract()["lane_eligibility"]["cells"][0])
    scope = artifact()
    target = scope
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    cell["evidence"]["artifact"] = scope
    with pytest.raises(ValueError, match=rf"artifact\..*{field}"):
        cell_evidence(cell)
