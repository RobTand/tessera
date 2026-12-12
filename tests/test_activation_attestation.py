"""The fp4 quantizer table is READ from the kernel, and this proves it (#484).

``activation_contract`` publishes a name.  A name says the grid, the group and
the scale dtype; it does not say how a value becomes a code, and the route
hands the static global scale to vLLM's compiled ``scaled_fp4_quant``, so the
rounding decision is the runtime's.  The table exists so a consumer can read
that decision instead of re-implementing it.

Which means the tests here have an unusual shape, and it is the point:

* the INPUTS are the repository's, so an edited input is refused;
* the OUTPUTS are the runtime's, so a published code is checked for being a
  NEAREST code and never for being a PARTICULAR one.  The test that matters
  most is ``test_either_side_of_a_tie_is_accepted``: if flipping a tie to the
  other nearest code were refused here, this package would be asserting the
  tie-break, which is the defect the table was added to end.

Stdlib only -- the ``pure`` job has no torch, and the half of this table the
E2M1 and E4M3 formats themselves decide must be checkable there.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import pytest

from _rdna_quant_sources import assert_rdna_quant_source_digests

from tessera.alphabet import E2M1_VALUES
from tessera.serving.activation_attestation import (
    ACTIVATION_QUANTIZER_SCHEMA,
    ACTIVATION_QUANTIZER_V3_SCHEMA,
    BOUNDARIES,
    E2M1_MIDPOINTS,
    E4M3_MAX_FINITE,
    PROBES,
    bf16_bits,
    bf16_step,
    bf16_value,
    e4m3_byte_value,
    nearest_e2m1_codes,
    nearest_e4m3_bytes,
    probe_coverage,
    validate_activation_quantizers,
)
from tessera.serving.contract import (
    contract_path,
    load_serving_contract,
    validate_serving_contract,
    require_runtime_image,
)
import json

CONTRACT_NAME = "e2m1_group16_ue4m3_static"

ARCHIVE = (Path(__file__).resolve().parents[1] / "experiments" / "results" /
           "t4_activation_quantizers_historical_20261007.json")


@pytest.fixture(scope="module")
def contract():
    return load_serving_contract()


@pytest.fixture(scope="module")
def lane():
    """The historical FP4 scope, not a current WINDOW serving claim."""
    return ["sm_121"], {"sm_121": {CONTRACT_NAME}}


@pytest.fixture(scope="module")
def block():
    return json.loads(ARCHIVE.read_text())


@pytest.fixture
def mutable(block):
    return copy.deepcopy(block)


def _check(candidate, lane):
    platforms, served = lane
    validate_activation_quantizers(candidate, platforms=platforms,
                                   cell_contracts=served,
                                   require_image=require_runtime_image)


def _vectors(candidate, platform="sm_121", image=0):
    return candidate["platforms"][platform][image]["contracts"][CONTRACT_NAME]["vectors"]


# --- the probe spec --------------------------------------------------------
def test_the_spec_reaches_every_boundary_it_names():
    """Derived from the probes, not from a roster that would go stale."""
    assert probe_coverage(p.identifier for p in PROBES) == frozenset(BOUNDARIES)


def test_every_probe_input_is_exact_in_bf16():
    """No probe's input is itself rounded; only the arithmetic is under test."""
    for probe in PROBES:
        for bits, value in zip(probe.input_bits, probe.values):
            assert bf16_bits(value) == bits, probe.identifier


@pytest.mark.parametrize("midpoint", E2M1_MIDPOINTS)
def test_each_e2m1_midpoint_is_probed_at_two_used_scales(midpoint):
    """A dyadic used scale and a non-dyadic one.

    1.0 makes the midpoints the inputs themselves, so nothing but the
    tie-break can move the answer.  1.5 is exact in E4M3 and its reciprocal is
    not exact in F32, which is what the installed kernels' ``rcp.approx.ftz.f32``
    acts on -- so a difference between the two rows separates a tie-break from
    a reciprocal.
    """
    spec = {p.identifier: p for p in PROBES}
    dyadic = spec["midpoint_dyadic"]
    assert dyadic.implied_block_scale() == 1.0
    assert midpoint in dyadic.values and -midpoint in dyadic.values

    reciprocal = spec["midpoint_reciprocal"]
    assert reciprocal.implied_block_scale() == 1.5
    assert midpoint * 1.5 in reciprocal.values


@pytest.mark.parametrize("direction,identifier", (
    (-1, "midpoint_reciprocal_ulp_below"), (1, "midpoint_reciprocal_ulp_above")))
def test_the_ulp_probes_are_one_bf16_step_off_a_midpoint_and_are_not_ties(
        direction, identifier):
    """What separates a tie-break difference from a coarse intermediate.

    One BF16 ulp off a midpoint is unambiguous in F32 -- exactly one E2M1 code
    is nearest.  It becomes a tie only if the value is re-rounded to something
    coarser on the way in, so a code here that matches the midpoint row's
    answer is evidence about precision, not about tie-breaking.
    """
    spec = {p.identifier: p for p in PROBES}
    probe = spec[identifier]
    used = probe.implied_block_scale() / probe.global_scale
    for midpoint in E2M1_MIDPOINTS:
        nudged = bf16_value(bf16_step(bf16_bits(midpoint * used), direction))
        assert nudged in probe.values, midpoint
        # Distinct VALUES, not distinct codes: +0 and -0 are two encodings of
        # one value, so the 0.25 neighbourhood always has two nearest codes
        # and that is not the ambiguity this test is about.
        nearest = {E2M1_VALUES[c] for c in nearest_e2m1_codes(nudged / used)}
        assert len(nearest) == 1, (midpoint, nearest)


def test_the_block_scale_probes_sit_on_the_e4m3_boundaries():
    """The tie at 6*2**-10, the value above it, and the overflow past 448."""
    spec = {p.identifier: p for p in PROBES}
    assert len(nearest_e4m3_bytes(spec["block_scale_underflow_tie"]
                                  .implied_block_scale())) == 2
    assert len(nearest_e4m3_bytes(spec["block_scale_underflow_above"]
                                  .implied_block_scale())) == 1
    assert spec["block_scale_overflow"].implied_block_scale() > E4M3_MAX_FINITE


# --- the published table ---------------------------------------------------
def test_historical_receipt_keeps_a_validated_table(block, lane):
    assert block["schema"] == ACTIVATION_QUANTIZER_SCHEMA
    _check(block, lane)


def test_the_published_inputs_are_this_package_s_probes(block):
    """Only the outputs came from the runtime; the inputs are the repository's."""
    published = {v["id"]: v for v in _vectors(block)}
    assert set(published) == {p.identifier for p in PROBES}
    for probe in PROBES:
        expected = probe.as_json()
        row = published[probe.identifier]
        assert row["input"] == expected["input"]
        assert row["global_scale"] == expected["global_scale"]
        assert row["boundary"] == expected["boundary"]


def test_the_generator_the_table_names_is_in_this_checkout(block):
    path = contract_path().resolve().parents[3] / block["generator"]
    assert path.is_file(), block["generator"]


#: The GLM image that measured the v68 FP4 activation table.
#: Until contract v39 the routed cells named ``a5424378`` (tessera#607); v39
#: (tessera#604) withdrew them and minted the dense and routed E2M1 cells on the
#: GLM serving image, with a table generated there.  The ``a5424378`` entry
#: stays: it is a measurement of that image.
E2M1_IMAGE = (
    "localhost/prismaquant/spark-vllm-nccl230@sha256:"
    "f8dbe1a02e33ccb7416ab40b72a83e8c725dcb6fed3e90bae4a658cce5e1b7f5")


def test_glm_fp4_cells_keep_their_measured_activation_receipt(contract):
    fp4 = {cell["runtime"]["image"] for cell in contract["lane_eligibility"]["cells"]
           if cell["platform"] == "sm_121" and cell["activation_contract"] == CONTRACT_NAME}
    current = contract["activation_quantizers"]["platforms"]
    receipt = Path(__file__).resolve().parents[1] / "experiments/results/glm53_requal_v68_activation_quantizers.json"
    assert hashlib.sha256(receipt.read_bytes()).hexdigest() == "fb2904a0397db6c6a5e1213ea8982a01f6fae1a715800043f1cf34be4f0bc987"
    fresh = json.loads(receipt.read_text())["platforms"]["sm_121"]
    assert E2M1_IMAGE in fp4
    assert [e for e in current["sm_121"] if CONTRACT_NAME in e["contracts"]
            and e["generated"]["image"] == E2M1_IMAGE] == [fresh]
    assert len(fresh["contracts"][CONTRACT_NAME]["vectors"]) == 11


def test_every_sm121_table_is_byte_identical(block):
    """One vLLM operator build family: the NCCL swap and the MLA patches move no code."""
    entries = block["platforms"]["sm_121"]
    assert {e["generated"]["image"] for e in entries} >= {E2M1_IMAGE}
    first = entries[0]["contracts"]
    assert all(e["contracts"] == first for e in entries[1:])


def test_the_packaged_bytes_carry_the_block_too():
    """Read the file, not only the loader: the wheel ships these bytes."""
    raw = json.loads(contract_path().read_text())
    assert raw["activation_quantizers"]["schema"] == "tessera.activation-quantizer.v3"


# --- what the table is allowed to say --------------------------------------
def test_either_side_of_a_tie_is_accepted(mutable, lane):
    """THE test. The table publishes the tie-break; this package must not.

    Both nearest codes at a tie are accepted, so a kernel that changes which
    side it takes is a REGENERATION, not a refusal -- and nothing here decides
    the question the table was added to answer.
    """
    flipped = 0
    for vector in _vectors(mutable):
        probe = {p.identifier: p for p in PROBES}[vector["id"]]
        scale = e4m3_byte_value(vector["stored_scale"])
        if scale in (None, 0.0):
            continue
        used = scale / probe.global_scale
        for index, value in enumerate(probe.values):
            candidates = nearest_e2m1_codes(value / used)
            other = [c for c in candidates if c != vector["codes"][index]]
            if other:
                vector["codes"][index] = other[0]
                flipped += 1
    assert flipped, "no probe reached a tie; the midpoint rows are not doing their job"
    _check(mutable, lane)


def test_a_code_that_is_not_nearest_is_refused(mutable, lane):
    vector = _vectors(mutable)[0]
    vector["codes"][1] = (vector["codes"][1] + 4) % 8
    with pytest.raises(ValueError, match="whose nearest E2M1 code"):
        _check(mutable, lane)


def test_an_edited_input_is_refused(mutable, lane):
    _vectors(mutable)[0]["input"][1] = "0x4000"
    with pytest.raises(ValueError, match="is not the input this package's probe"):
        _check(mutable, lane)


def test_a_block_scale_that_is_not_nearest_is_refused(mutable, lane):
    for vector in _vectors(mutable):
        if vector["id"] == "midpoint_dyadic":
            vector["stored_scale"] += 2
    with pytest.raises(ValueError, match="nearest E4M3FN encoding"):
        _check(mutable, lane)


def test_a_dropped_boundary_is_refused(mutable, lane):
    contracts = mutable["platforms"]["sm_121"][0]["contracts"][CONTRACT_NAME]
    contracts["vectors"] = [v for v in contracts["vectors"]
                            if v["id"] != "block_scale_overflow"]
    with pytest.raises(ValueError, match="reaches no probe for"):
        _check(mutable, lane)


def test_an_unknown_probe_id_is_refused(mutable, lane):
    _vectors(mutable)[0]["id"] = "something_someone_measured_elsewhere"
    with pytest.raises(ValueError, match="not a probe this package defines"):
        _check(mutable, lane)


def test_a_contract_no_cell_on_the_platform_executes_is_refused(mutable, lane):
    entry = mutable["platforms"]["sm_121"][0]["contracts"]
    entry["bf16_unquantized"] = copy.deepcopy(entry[CONTRACT_NAME])
    platforms, served = lane
    served = {p: {c for c in names if c != "bf16_unquantized"}
              for p, names in served.items()}
    with pytest.raises(ValueError, match="no cell on this platform executes"):
        validate_activation_quantizers(mutable, platforms=platforms,
                                       cell_contracts=served,
                                       require_image=require_runtime_image)


def test_a_platform_the_lane_table_does_not_publish_is_refused(mutable, lane):
    mutable["platforms"]["sm_999"] = mutable["platforms"]["sm_121"]
    with pytest.raises(ValueError, match="a platform lane_eligibility does not publish"):
        _check(mutable, lane)


def test_an_unknown_field_is_refused_not_ignored(mutable, lane):
    mutable["platforms"]["sm_121"][0]["generated"]["measured_by"] = "someone"
    with pytest.raises(ValueError, match=r"carries unknown field\(s\)"):
        _check(mutable, lane)


# --- one attestation per image (tessera#555) --------------------------------
def _v2_block():
    """One measured historical image for the unchanged attestation grammar."""
    block = json.loads(ARCHIVE.read_text())
    block["platforms"]["sm_121"] = block["platforms"]["sm_121"][:1]
    return block


def _v2_lane():
    return ["sm_121"], {"sm_121": {CONTRACT_NAME}}


def _check_v2(candidate):
    platforms, served = _v2_lane()
    validate_activation_quantizers(candidate, platforms=platforms,
                                   cell_contracts=served,
                                   require_image=require_runtime_image)


def test_the_single_image_rewrap_validates():
    _check_v2(_v2_block())


def _second_image(block):
    """The platform's attestation copied under a second image digest."""
    other = copy.deepcopy(block["platforms"]["sm_121"][0])
    other["generated"]["image"] = (
        "192.168.1.107/prismaquant/glm53-nope-sm121@sha256:" + "c" * 64)
    block["platforms"]["sm_121"].append(other)
    return other


def test_a_second_image_attestation_is_accepted():
    block = _v2_block()
    _second_image(block)
    _check_v2(block)


def test_two_entries_naming_one_image_are_refused():
    block = _v2_block()
    block["platforms"]["sm_121"].append(
        copy.deepcopy(block["platforms"]["sm_121"][0]))
    with pytest.raises(ValueError, match="already attested on this platform"):
        _check_v2(block)


def test_a_platform_entry_that_is_not_a_list_is_refused():
    block = _v2_block()
    block["platforms"]["sm_121"] = block["platforms"]["sm_121"][0]
    with pytest.raises(ValueError, match="must be a non-empty list"):
        _check_v2(block)


def test_an_empty_attestation_list_is_refused():
    block = _v2_block()
    block["platforms"]["sm_121"] = []
    with pytest.raises(ValueError, match="must be a non-empty list"):
        _check_v2(block)


def test_each_image_s_contracts_are_checked_alone():
    """The served-contract rule fires per attestation, not per platform."""
    block = _v2_block()
    other = _second_image(block)
    other["contracts"]["bf16_unquantized"] = copy.deepcopy(
        other["contracts"][CONTRACT_NAME])
    with pytest.raises(ValueError, match="no cell on this platform executes"):
        _check_v2(block)


# --- what the table actually answered --------------------------------------
def test_the_table_leaves_no_midpoint_undecided(block):
    """Every probed tie has a published code, which is the deliverable.

    Recorded rather than asserted against a rule: the point of the table is
    that the answer comes from the runtime, so this says the answer EXISTS and
    is one of the two admissible ones, and the values themselves are the diff a
    reviewer reads when the pinned runtime moves.
    """
    spec = {p.identifier: p for p in PROBES}
    decided = 0
    for vector in _vectors(block):
        probe = spec[vector["id"]]
        scale = e4m3_byte_value(vector["stored_scale"])
        if scale in (None, 0.0):
            continue
        used = scale / probe.global_scale
        for value, code in zip(probe.values, vector["codes"]):
            candidates = nearest_e2m1_codes(value / used)
            if len(candidates) > 1 and 0.0 not in (E2M1_VALUES[c] for c in candidates):
                assert code in candidates
                decided += 1
    assert decided >= len(E2M1_MIDPOINTS), (
        f"only {decided} genuine ties are published; the seven E2M1 midpoints "
        "should each be decided at least once")


def test_row_terms_receipt_pins_zero_signs_and_subnormal_scale(contract):
    quantizers = contract["activation_quantizers"]
    assert quantizers["schema"] == "tessera.activation-quantizer.v3"
    entries = quantizers["platforms"]["sm_121"]
    name = "e4m3_per_row_unfloored_t2"
    rows = {v["id"]: v for entry in entries if name in entry["contracts"]
            for v in entry["contracts"][name]["vectors"]}
    hi, lo = rows["S"]["terms"]
    assert (hi["row_scale_f32_bits"], hi["codes_hex"]) == (["00000092"], "7efe" + "00" * 62)
    assert (lo["row_scale_f32_bits"], lo["codes_hex"]) == (["00000000"], "0080" + "00" * 62)
    hi, lo = rows["Z"]["terms"]
    assert hi["row_scale_f32_bits"] == lo["row_scale_f32_bits"] == ["00000000"]
    assert hi["codes_hex"] == "0080" * 32 and lo["codes_hex"] == "00" * 64


@pytest.mark.parametrize("field", ["codes_hex", "group_scales_hex", "row_scale_f32_bits"])
def test_row_terms_reject_changed_active_row_at_another_placement(contract, field):
    block = copy.deepcopy(contract["activation_quantizers"])
    block["platforms"] = {"sm_121": block["platforms"]["sm_121"]}
    name = "e2m1_group16_ue4m3_dynamic_t2"
    vectors = next(entry["contracts"][name]["vectors"] for entry in block["platforms"]["sm_121"]
                   if name in entry["contracts"])
    _check(block, (["sm_121"], {"sm_121": {CONTRACT_NAME}}))
    term = next(v for v in vectors if v["id"] == "ordered")["terms"][1]
    if field == "row_scale_f32_bits":
        term[field][0] = "40000000"
    else:
        term[field] = "01" + term[field][2:]
    with pytest.raises(ValueError, match=field):
        _check(block, (["sm_121"], {"sm_121": {CONTRACT_NAME}}))


def test_two_term_probe_words_follow_the_frozen_boundaries():
    from tessera.serving.activation_attestation import row_term_probes

    for name, midpoints, anchors in (
        ("e2m1_group16_ue4m3_dynamic_t2", (*range(2, 16), 32),
         {0: 0x40c0, 1: 0xc0c0, 16: 0x4528, 32: 0x3bc0, 48: 0x40c8}),
        ("e4m3_per_row_unfloored_t2", tuple(range(2, 8)),
         {0: 0x43e0, 1: 0xc3e0, 2: 0x3f88, 8: 0x3b00, 10: 0x43d0}),
    ):
        rows = row_term_probes(name)
        assert all(len(bits) == 64 for bits in rows.values())
        assert rows["L"] == (0x4700, 0xc700, 0x3f80, 0xbf80) + (0,) * 60
        assert rows["S"] == (0x0001, 0x8001) + (0,) * 62
        assert rows["Z"] == (0x0000, 0x8000) * 32
        assert all(rows["A"][i] == word for i, word in anchors.items())
        for i, word in enumerate(rows["A"]):
            assert rows["A-"][i] == word - (i in midpoints)
            assert rows["A+"][i] == word + (i in midpoints)
    assert rows["F"] == (0x3a80, 0xba80, 0x39c0, 0xb9c0) + (0,) * 60


FP8_T2 = "e4m3_per_row_unfloored_t2"
NVFP4_T2 = "e2m1_group16_ue4m3_dynamic_t2"
ROCM_FP8_OP = "tessera.rdna_quant.e4m3_per_row_unfloored_t2_packed"
ROCM_IMAGE = "example/rocm@sha256:" + "a" * 64


def _fp8_receipt(payload):
    return next(e for e in payload["activation_quantizers"]["platforms"]["sm_121"]
                if FP8_T2 in e["contracts"])


def _rdna_receipt(contract, arch, image=None, vllm=None):
    amd = copy.deepcopy(_fp8_receipt(contract))
    amd["contracts"] = {FP8_T2: amd["contracts"][FP8_T2]}
    del amd["generated"]["compute_capability"]
    amd["generated"].update(gcn_arch=arch, device="synthetic AMD device",
                            image=image, vllm=vllm)
    for vector in amd["contracts"][FP8_T2]["vectors"]:
        vector.update(backend="rocm", op=ROCM_FP8_OP)
    return amd


@pytest.mark.parametrize("label", ["Z", "S"])
@pytest.mark.parametrize("term_index", [0, 1])
@pytest.mark.parametrize("field", ["codes_hex", "row_scale_f32_bits"])
def test_fp8_row_terms_refuse_one_changed_bit(contract, label, term_index, field):
    payload = copy.deepcopy(contract)
    validate_serving_contract(payload)
    vectors = _fp8_receipt(payload)["contracts"][FP8_T2]["vectors"]
    term = next(v for v in vectors if v["id"] == label)["terms"][term_index]
    if field == "codes_hex":
        term[field] = f"{int(term[field][:2], 16) ^ 1:02x}" + term[field][2:]
    else:
        term[field][0] = f"{int(term[field][0], 16) ^ 1:08x}"
    with pytest.raises(ValueError, match=rf"{FP8_T2}.*{label}.*terms\[{term_index}\].{field}"):
        validate_serving_contract(payload)


def test_v3_accepts_a_second_backend_and_refuses_duplicate_operator_scope(contract):
    payload = copy.deepcopy(contract)
    entries = payload["activation_quantizers"]["platforms"]
    amd = _rdna_receipt(payload, "gfx1151", ROCM_IMAGE, "0.30")
    entries["gfx1151"] = [amd]
    validate_serving_contract(payload)
    duplicate = copy.deepcopy(amd)
    duplicate["generated"]["image"] = "example/other@sha256:" + "b" * 64
    entries["gfx1151"].append(duplicate)
    with pytest.raises(ValueError, match=f"duplicate.*{FP8_T2}.*gfx1151.*rocm"):
        validate_serving_contract(payload)
    entries["gfx1151"].pop()
    amd["contracts"][FP8_T2]["vectors"][0]["backend"] = "cuda"
    with pytest.raises(ValueError, match="gfx1151.*backend.*cuda"):
        validate_serving_contract(payload)


@pytest.mark.parametrize("arch", ["gfx1151", "gfx1201"])
def test_v3_accepts_bare_metal_rocm(contract, arch):
    payload = copy.deepcopy(contract)
    payload["activation_quantizers"]["platforms"][arch] = [_rdna_receipt(contract, arch)]
    # Bare metal is admitted only on a platform with no serve image, so drop any cells
    # that give one (gfx1201's v82 cells).
    payload["lane_eligibility"]["cells"] = [
        c for c in payload["lane_eligibility"]["cells"] if c["platform"] != arch]
    payload["lane_eligibility"]["platforms"][arch]["serve_image"] = None
    validate_serving_contract(payload)


@pytest.mark.parametrize("image,vllm", [(None, "0.30"), (ROCM_IMAGE, None)])
def test_v3_refuses_partial_runtime_provenance(contract, image, vllm):
    arch = "gfx1151"
    candidate = {"schema": ACTIVATION_QUANTIZER_V3_SCHEMA,
                 "generator": contract["activation_quantizers"]["generator"],
                 "platforms": {arch: [_rdna_receipt(contract, arch, image, vllm)]}}
    with pytest.raises(ValueError, match=r"generated.*image.*vllm.*both"):
        _check(candidate, ({arch: {"serve_image": None}}, {}))


@pytest.mark.parametrize("case", ["cuda", "serve_image", "static", "v2", "platform_names"])
def test_bare_metal_requires_a_v3_rocm_row_term_scope(contract, block, case):
    arch = "sm_121" if case == "cuda" else "gfx1151"
    if case == "cuda":
        entry = copy.deepcopy(_fp8_receipt(contract))
        entry["generated"].update(image=None, vllm=None)
    elif case == "v2":
        entry = copy.deepcopy(block["platforms"]["sm_121"][0])
        entry["generated"].update(image=None, vllm=None)
    else:
        entry = _rdna_receipt(contract, arch)
    if case == "static":
        entry["contracts"][CONTRACT_NAME] = block["platforms"]["sm_121"][0]["contracts"][CONTRACT_NAME]
    candidate = {"schema": ACTIVATION_QUANTIZER_SCHEMA if case == "v2" else ACTIVATION_QUANTIZER_V3_SCHEMA,
                 "generator": contract["activation_quantizers"]["generator"],
                 "platforms": {arch: [entry]}}
    platforms = [arch] if case == "platform_names" else {
        arch: {"serve_image": ROCM_IMAGE if case == "serve_image" else None}}
    with pytest.raises(ValueError, match=r"generated.image.*bare-metal"):
        _check(candidate, (platforms, {arch: {CONTRACT_NAME}}))


def test_v3_refuses_duplicate_bare_metal_entries(contract):
    payload = copy.deepcopy(contract)
    receipt = _rdna_receipt(contract, "gfx1151")
    payload["activation_quantizers"]["platforms"]["gfx1151"] = [receipt]
    validate_serving_contract(payload)
    payload["activation_quantizers"]["platforms"]["gfx1151"].append(copy.deepcopy(receipt))
    with pytest.raises(ValueError, match=r"generated.image None is already attested"):
        validate_serving_contract(payload)


@pytest.mark.parametrize("name,op", [(FP8_T2, "example.hip.quantize_e4m3_t2"), (NVFP4_T2, None)])
def test_v3_refuses_unbound_rocm_row_term_operator(contract, name, op):
    arch = "gfx1151"
    amd = _rdna_receipt(contract, arch, ROCM_IMAGE, "0.30")
    candidate = {"schema": ACTIVATION_QUANTIZER_V3_SCHEMA,
                 "generator": contract["activation_quantizers"]["generator"],
                 "platforms": {arch: [amd]}}
    platforms = {arch: {"serve_image": None}}
    _check(candidate, (platforms, {}))
    if name == NVFP4_T2:
        entries = contract["activation_quantizers"]["platforms"]["sm_121"]
        amd["contracts"] = copy.deepcopy(next({name: e["contracts"][name]} for e in entries
                                             if name in e["contracts"]))
        op = amd["contracts"][name]["vectors"][0]["op"]
    for vector in amd["contracts"][name]["vectors"]:
        vector.update(backend="rocm", op=op)
    with pytest.raises(ValueError, match=rf"{arch}.*{name}.*\.Z\.op.*rocm.*{name}"):
        _check(candidate, (platforms, {}))


@pytest.mark.parametrize("field,value", [("backend", "rocm"), ("op", "wrong.cuda.op"),
                                         ("kind", "row_terms_v2"), ("unknown_field", 1)])
def test_v3_refuses_bad_vector_fields(contract, field, value):
    payload = copy.deepcopy(contract)
    validate_serving_contract(payload)
    vector = _fp8_receipt(payload)["contracts"][FP8_T2]["vectors"][0]
    vector[field] = value
    with pytest.raises(ValueError, match=rf"sm_121.*{field}.*{value}" if field != "unknown_field" else field):
        validate_serving_contract(payload)


@pytest.mark.parametrize("schema", ["tessera.activation-quantizer.v2", "tessera.activation-quantizer.v4"])
def test_row_terms_require_the_v3_schema(contract, schema):
    payload = copy.deepcopy(contract)
    validate_serving_contract(payload)
    quantizers = payload["activation_quantizers"]
    quantizers["platforms"] = {"sm_121": quantizers["platforms"]["sm_121"]}
    quantizers["schema"] = schema
    with pytest.raises(ValueError, match="schema"):
        validate_serving_contract(payload)


def test_v3_refuses_two_images_claiming_the_same_cuda_operator(contract):
    payload = copy.deepcopy(contract)
    validate_serving_contract(payload)
    duplicate = copy.deepcopy(_fp8_receipt(payload))
    duplicate["contracts"] = {FP8_T2: duplicate["contracts"][FP8_T2]}
    duplicate["generated"]["image"] = "example/other@sha256:" + "e" * 64
    payload["activation_quantizers"]["platforms"]["sm_121"].append(duplicate)
    with pytest.raises(ValueError, match=f"duplicate.*{FP8_T2}.*sm_121.*cuda"):
        validate_serving_contract(payload)


def test_v3_refuses_malformed_platform_even_if_the_receipt_matches(contract):
    payload = copy.deepcopy(contract)
    lane = payload["lane_eligibility"]["platforms"]
    lane["sm_86"] = dict(copy.deepcopy(lane["gfx1151"]), backend="cuda", compute_capability=[8, 6])
    del lane["sm_86"]["gcn_arch"]
    lane["sm_86"].pop("arithmetic_identities", None)
    entries = payload["activation_quantizers"]["platforms"]
    receipt = copy.deepcopy(_fp8_receipt(payload))
    receipt["generated"]["compute_capability"] = "8.6"
    entries["sm_86"] = [receipt]
    validate_serving_contract(payload)
    lane["sm_8x"] = lane.pop("sm_86")
    entries["sm_8x"] = entries.pop("sm_86")
    receipt["generated"]["compute_capability"] = "8.x"
    with pytest.raises(ValueError, match="platform.*sm_8x"):
        validate_serving_contract(payload)


@pytest.mark.parametrize("image,vllm", [(None, None), (ROCM_IMAGE, "0.30")])
@pytest.mark.parametrize("field,value", [
    ("gcn_arch", "gfx1201"),
    ("generator_sha256", "not-a-sha"),
    ("generator_sha256", "A" * 64),
    ("torch", "   "),
    ("device", "   "),
    ("driver", "   "),
])
def test_v3_refuses_invalid_rocm_provenance(contract, field, value, image, vllm):
    payload = copy.deepcopy(contract)
    amd = _rdna_receipt(payload, "gfx1151", image, vllm)
    payload["activation_quantizers"]["platforms"]["gfx1151"] = [amd]
    validate_serving_contract(payload)
    amd["generated"][field] = value
    with pytest.raises(ValueError, match=field):
        validate_serving_contract(payload)


def test_v3_requires_explicit_null_serve_image_for_bare_metal(contract):
    arch = "gfx1151"
    candidate = {"schema": ACTIVATION_QUANTIZER_V3_SCHEMA,
                 "generator": contract["activation_quantizers"]["generator"],
                 "platforms": {arch: [_rdna_receipt(contract, arch)]}}
    platforms = {arch: {"serve_image": None}}
    _check(candidate, (platforms, {}))
    del platforms[arch]["serve_image"]
    with pytest.raises(ValueError, match=r"generated.image.*bare-metal"):
        _check(candidate, (platforms, {}))


def test_published_rocm_fp8_row_terms_match_sm121(contract):
    quantizers = contract["activation_quantizers"]
    sm_vectors = next(
        e["contracts"][FP8_T2]["vectors"]
        for e in quantizers["platforms"]["sm_121"]
        if FP8_T2 in e["contracts"]
    )
    rocm_platforms = sorted(
        name for name, spec in contract["lane_eligibility"]["platforms"].items()
        if spec.get("backend") == "hip"
    )
    assert rocm_platforms
    for arch in rocm_platforms:
        entries = quantizers["platforms"][arch]
        assert len(entries) == 1
        entry = entries[0]
        # Bare metal where the platform serves no image; the serve image itself where it does.
        serve_image = contract["lane_eligibility"]["platforms"][arch]["serve_image"]
        assert entry["generated"]["image"] == serve_image
        assert (entry["generated"]["vllm"] is None) == (serve_image is None)
        assert entry["generated"]["gcn_arch"] == arch
        assert set(entry["contracts"]) == {FP8_T2}
        vectors = entry["contracts"][FP8_T2]["vectors"]
        assert len(vectors) == len(sm_vectors)
        for rocm_vec, cuda_vec in zip(vectors, sm_vectors, strict=True):
            assert rocm_vec["backend"] == "rocm"
            assert rocm_vec["op"] == ROCM_FP8_OP
            for field in ("id", "kind", "shape", "active_mask", "input_bf16_bits", "terms"):
                assert rocm_vec[field] == cuda_vec[field], (arch, cuda_vec["id"], field)


def test_rdna_quantizer_sources_match_pinned_digests():
    assert_rdna_quant_source_digests()


# --- an empty current collection makes no activation claim; old claims stay checked ---

def test_empty_root_mapping_is_valid_without_a_current_attestation():
    block = {"schema": ACTIVATION_QUANTIZER_SCHEMA,
             "generator": json.loads(ARCHIVE.read_text())["generator"],
             "platforms": {}}
    validate_activation_quantizers(
        block, platforms=["sm_121"],
        cell_contracts={"sm_121": {"fp8_per_token_dynamic", "bf16_unquantized"}},
        require_image=require_runtime_image)
    block["platforms"] = json.loads(ARCHIVE.read_text())["platforms"]
    with pytest.raises(ValueError, match="no cell on this platform executes"):
        validate_activation_quantizers(
            block, platforms=["sm_121"],
            cell_contracts={"sm_121": {"fp8_per_token_dynamic", "bf16_unquantized"}},
            require_image=require_runtime_image)


@pytest.mark.parametrize("entries", [[], {}, None])
def test_empty_image_entries_are_still_refused(entries):
    block = {"schema": ACTIVATION_QUANTIZER_SCHEMA,
             "generator": json.loads(ARCHIVE.read_text())["generator"],
             "platforms": {"sm_121": entries}}
    with pytest.raises(ValueError, match="non-empty list"):
        validate_activation_quantizers(block, platforms=["sm_121"],
                                       cell_contracts={}, require_image=require_runtime_image)


def test_public_contract_retains_the_complete_t4_receipt():
    from tessera.serving.contract import load_serving_contract

    current = load_serving_contract()
    receipt = json.loads((ARCHIVE.parent / "glm53_requal_v68_activation_quantizers.json").read_text())
    records = current["activation_quantizers"]["platforms"]["sm_121"]
    assert [entry for entry in records if "e2m1_group16_ue4m3_static" in entry["contracts"]] == [
        receipt["platforms"]["sm_121"]]
    assert any(cell["activation_contract"] == "e2m1_group16_ue4m3_static"
               for cell in current["lane_eligibility"]["cells"])


def test_archive_retains_the_exact_previous_receipt_bytes():
    import hashlib

    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == "ba0e4b07f1f51e392b07f51081648c2addc2781cdf11c1cf9de50a757e60acb7"


def test_empty_claimed_contracts_are_still_refused():
    block = json.loads(ARCHIVE.read_text())
    block["platforms"]["sm_121"][0]["contracts"] = {}
    with pytest.raises(ValueError, match="non-empty object"):
        validate_activation_quantizers(
            block, platforms=["sm_121"],
            cell_contracts={"sm_121": {"e2m1_group16_ue4m3_static"}},
            require_image=require_runtime_image)


@pytest.mark.parametrize("label,field,value", [
    ("A", "row_scale_f32_bits", bits) for bits in ("7fc00000", "7f800000", "bf800000", "00000000")
] + [("Z", "row_scale_f32_bits", "40000000"), ("Z", "group_scales_hex", "01"), ("Z", "codes_hex", "10")])
def test_nvfp4_refuses_impossible_terms_even_when_placements_agree(contract, label, field, value):
    payload = copy.deepcopy(contract)
    validate_serving_contract(payload)
    entries = payload["activation_quantizers"]["platforms"]["sm_121"]
    vectors = next(e["contracts"][NVFP4_T2]["vectors"] for e in entries if NVFP4_T2 in e["contracts"])
    for vector in vectors:
        index = {"Z": 0, "A": 2}[label]
        row = {label: 0, "ordered": index, "padded": index + 1}.get(vector["id"])
        if row is None:
            continue
        for term in vector["terms"]:
            if field == "row_scale_f32_bits":
                term[field][row] = value
            else:
                at = row * (len(term[field]) // vector["shape"][0])
                term[field] = term[field][:at] + value + term[field][at + len(value):]
    with pytest.raises(ValueError, match=field):
        validate_serving_contract(payload)
