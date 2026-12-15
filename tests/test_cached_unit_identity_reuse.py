"""A reference owner reads a unit's H once for all the formats it is priced at (#2576).

A campaign asks ``export_serving.cached_input_identity`` for one unit at every
format it prices, back to back; with no historical producer that calls
``encoding_input_identity`` (dense) or ``unit_input_identity`` (routed).  On an
unbound disk-backed owner the first call reads and verifies the unit, and later
calls for that unit serve the verified identity with no read and no digest.
Every test here counts the owner's reads, because a test that never reaches a
held identity says nothing about one.
"""
import copy
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import threading
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tessera import tensor_digest
from tessera.activation_source import ActivationSource
from tessera.alphabet import E4M3_GRID, grid_for_name
from tessera.cached_unit import CachedUnitIdentity, encoding_input_identity, unit_input_identity
from tessera.errors import GrammarError
from tessera.hessian_capture import capture_sha256_from_units
from tessera.wire_recipes import recipe_table
from reuse_authority_fixture import CANONICAL_CAPTURE
from hessian_reference_support import build_reference, flip_stored, write_json

#: One rung from each recipe range the code states for each grid.
FORMATS = [(grid, entry.q256_lo) for grid in (grid_for_name("E2M1x2"), E4M3_GRID)
           for entry in recipe_table(grid)]
#: Wider than H, so a digest of the weight is never counted as one of H.
WEIGHT = torch.ones(8, 4)
WORKERS = 4


@pytest.fixture
def reference(tmp_path, monkeypatch):
    monkeypatch.delenv("TESSERA_SEAL_PREFETCH", raising=False)
    handoff, payload, H, canonical, _ = build_reference(tmp_path)
    return handoff, payload, H, canonical.parent / "inputs"


def _source(path):
    return ActivationSource.from_capture(path, canonical_capture=CANONICAL_CAPTURE)


def _identity(source, grid, q256, unit="a", *, routed=False, weight=WEIGHT):
    """The dense or routed identity, as ``export_serving.cached_input_identity`` asks for it."""
    if not routed:
        return encoding_input_identity(weight, f"{unit}.weight", grid, q256, activation=source)
    projection = dict(tensor=f"{unit}.weight", source_tensor=f"{unit}.weight",
                      source_layout="fixture", source_slice=[0, 8], expert=0,
                      projection="gate", group=0, rows=8, cols=4)
    return unit_input_identity(weight, projection, grid, q256, activation=source)


def _reads(source):
    return source.hessians.receipt()["loaded_entries"]


def _replace(path):
    replacement = path.with_suffix(".new")
    replacement.write_bytes(path.read_bytes())
    replacement.replace(path)


def test_formats_of_one_unit_read_and_digest_its_h_once(reference, monkeypatch):
    handoff, payload, H, inputs = reference
    assert len(FORMATS) > 1
    digests = []
    original = tensor_digest.tensor_identity

    def counted(tensor):
        if tensor.shape == H["a"].shape and torch.equal(tensor.detach().cpu(), H["a"]):
            digests.append(tensor)
        return original(tensor)

    monkeypatch.setattr(tensor_digest, "tensor_identity", counted)
    source = _source(handoff)
    calls = [(grid, q256, routed) for grid, q256 in FORMATS for routed in (False, True)]
    held = [_identity(source, grid, q256, routed=routed) for grid, q256, routed in calls]
    receipt = source.hessians.receipt()
    assert receipt["loaded_entries"] == 1, f"{len(calls)} dense and routed calls for one unit"
    assert receipt["source_read_bytes"] == (inputs / "a.pt").stat().st_size
    assert len(digests) == 1, "the digest the verified read takes, and no other"
    assert receipt["verified_units"] == ["a"] and receipt["committed_units_served"] == []
    # A plain mapping is the oracle: the same bytes, in the same key order.
    oracle = ActivationSource(H, payload["provenance"])
    for (grid, q256, routed), identity in zip(calls, held):
        assert json.dumps(identity) == json.dumps(_identity(oracle, grid, q256, routed=routed))
    source.hessians.close()


def test_another_unit_or_a_refused_read_ends_the_hold(reference):
    handoff, _, _, inputs = reference
    source = _source(handoff)
    for unit in ("a", "a", "b", "a"):
        _identity(source, *FORMATS[0], unit)
    assert _reads(source) == 3
    flip_stored(inputs / "b.pt")
    with pytest.raises(GrammarError, match="differs from its commitment"):
        _identity(source, *FORMATS[0], "b")
    _identity(source, *FORMATS[0], "a")
    assert _reads(source) == 4, "the refused read of b must leave nothing held"
    # A held unit's file is not read again; its edit is refused at the next real read.
    flip_stored(inputs / "a.pt")
    _identity(source, *FORMATS[1], "a")
    assert _reads(source) == 4
    with pytest.raises(GrammarError, match="differs from its commitment"):
        _identity(source, *FORMATS[0], "b")
    with pytest.raises(GrammarError, match="differs from its commitment"):
        _identity(source, *FORMATS[0], "a")
    receipt = source.hessians.receipt()
    assert receipt["verified_units"] == ["a", "b"] and receipt["live_payloads"] == 0
    source.hessians.close()


@pytest.mark.parametrize("edit", ["closed", "handoff", "canonical", "census", "shape"])
def test_a_held_identity_still_refuses_a_closed_or_replaced_owner_and_a_wrong_shape(
        reference, edit):
    handoff, payload, _, inputs = reference
    source = _source(handoff)
    for grid, q256 in FORMATS[:2]:
        _identity(source, grid, q256)
    assert _reads(source) == 1
    weight, error, match = WEIGHT, GrammarError, "changed or was replaced"
    if edit == "closed":
        source.hessians.close()
        match = "owner is closed"
    elif edit == "shape":
        weight, error, match = torch.ones(8, 8), ValueError, "shape disagrees with columns"
    else:
        _replace({"handoff": handoff, "canonical": inputs.parent / "capture_manifest.json",
                  "census": Path(payload["census"]["path"])}[edit])
    with pytest.raises(error, match=match):
        _identity(source, *FORMATS[0], weight=weight)
    if edit != "shape":
        with pytest.raises(GrammarError, match=match):
            source.hessians.verified_identity("a")
    assert _reads(source) == 1
    source.hessians.close()


def test_only_an_unbound_reference_owner_holds_an_identity(reference):
    handoff, payload, H, _ = reference
    source = _source(handoff)
    for grid, q256 in FORMATS:
        _identity(source, grid, q256)
    assert _reads(source) == 1

    def hessian(source):
        return _identity(source, *FORMATS[0])["calibration"]["hessian"]

    # Bound after a hit, the owner serves the caller's tensor and digests it on each call.
    resident = {name: value * 2 for name, value in H.items()}
    source.hessians.bind_resident(resident)
    assert hessian(source) == tensor_digest.tensor_identity(resident["a"])
    resident["a"].add_(1)
    assert hessian(source) == tensor_digest.tensor_identity(resident["a"])
    receipt = source.hessians.receipt()
    assert receipt["loaded_entries"] == 1 and receipt["resident_units_observed"] == ["a"]
    source.hessians.close()
    # A plain mapping is digested on each call.
    plain_h = {name: value.clone() for name, value in H.items()}
    plain = ActivationSource(plain_h, payload["provenance"])
    assert hessian(plain) == tensor_digest.tensor_identity(plain_h["a"])
    plain_h["a"].mul_(2)
    assert hessian(plain) == tensor_digest.tensor_identity(plain_h["a"])


def test_a_collection_holds_one_identity_in_each_child(reference, tmp_path):
    _, payload, H, _ = reference
    references = []
    for unit in ("a", "b"):
        part = copy.deepcopy(payload)
        part["hessians"] = {unit: payload["hessians"][unit]}
        digest = capture_sha256_from_units(part["provenance"], {unit: part["hessians"][unit]["sha256"]})
        part["capture_sha256"] = digest
        part["rows"] = [dict(units=[unit], capture_sha256=digest)]
        path = tmp_path / f"part-{unit}.references.json"
        references.append(dict(path=str(path), sha256=write_json(path, part)))
    document = tmp_path / "both.collection.references.json"
    write_json(document, dict(schema="tessera.hessian_capture.collection.v1",
                              references=references, units=["a", "b"],
                              capture_sha256=payload["capture_sha256"]))
    source = _source(document)
    oracle = ActivationSource(H, payload["provenance"])
    for unit in ("a", "b"):
        for grid, q256 in FORMATS:
            assert json.dumps(_identity(source, grid, q256, unit)) == \
                json.dumps(_identity(oracle, grid, q256, unit))
    receipt = source.hessians.receipt()
    assert [child["loaded_entries"] for child in receipt["references"]] == [1, 1]
    assert receipt["verified_units"] == ["a", "b"] and receipt["committed_units_served"] == []
    _replace(document)
    with pytest.raises(GrammarError, match="changed or was replaced"):
        source.hessians.verified_identity("b")
    source.hessians.close()


def test_concurrent_callers_of_one_unit_share_one_read(reference):
    handoff, payload, H, _ = reference
    source = _source(handoff)
    oracle = ActivationSource(H, payload["provenance"])
    expected = {(unit, index): json.dumps(_identity(oracle, *fmt, unit))
                for unit in ("a", "b") for index, fmt in enumerate(FORMATS)}
    barrier = threading.Barrier(WORKERS, timeout=120)

    def run(order):
        barrier.wait()
        return [((unit, index), json.dumps(_identity(source, *fmt, unit)))
                for unit in order for index, fmt in enumerate(FORMATS)]

    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(run, [("a",)] * WORKERS))
    assert all(value == expected[key] for result in results for key, value in result)
    assert _reads(source) == 1, f"{WORKERS} concurrent callers of one unit"
    # Interleaved units stay exact; how often the hold changes hands is scheduling.
    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(run, [("a", "b") if index % 2 else ("b", "a")
                                      for index in range(WORKERS)]))
    assert all(value == expected[key] for result in results for key, value in result)
    receipt = source.hessians.receipt()
    assert receipt["verified_units"] == ["a", "b"] and receipt["live_payloads"] == 0
    source.hessians.close()


def test_a_hout_diag_binds_every_identity_and_its_absence_adds_nothing(reference):
    """tessera#2909: a unit encoded without the output Fisher weight never
    answers a request made with one, and the reverse; an unweighted source's
    identity carries no new key at all.  Pre-fix: ``TypeError:
    ActivationSource.__init__() got an unexpected keyword argument
    'hout_diags'``."""
    handoff, payload, H, _ = reference
    grid, q256 = FORMATS[0]

    def source(hout, **kw):
        return ActivationSource(H, payload["provenance"], refit_objective="hessian", ldlq_sigma=None,
                                hout_diags=None if hout is None else {n: hout for n in H}, **kw)

    hout = torch.arange(1.0, WEIGHT.shape[0] + 1.0)
    plain, weighted = source(None), source(hout)
    base = _identity(plain, grid, q256)
    assert set(base["calibration"]) == {"settings", "hessian"}
    assert "hout_diag_sha256" not in base["calibration"]["settings"]
    assert "row_weight" not in plain.for_unit("a.weight", 4)
    for routed in (False, True):
        bound = _identity(weighted, grid, q256, routed=routed)
        assert bound["calibration"]["hout_diag"] == tensor_digest.tensor_identity(hout)
        # Per unit, not per map: another unit's vector cannot move this identity.
        assert "hout_diag_sha256" not in bound["calibration"]["settings"]
        assert weighted.config_block()["hout_diag_sha256"]
        assert bound != _identity(plain, grid, q256, routed=routed)
    handed = weighted.for_unit("a.weight", 4)["row_weight"]
    assert torch.equal(handed, hout)
    handed.mul_(3)                  # a caller's write cannot reach the next encode
    assert torch.equal(weighted.for_unit("a.weight", 4)["row_weight"], hout)
    # Nor can a write through the mapping itself.  Pre-fix (58f6a3713) the
    # MappingProxyType handed out the held tensor, so an in-place write
    # rewrote what the encoder reads while the identity kept its
    # construction digest.
    identity = _identity(weighted, grid, q256)
    read = weighted.hout_diags["a"]
    read.copy_(read.flip(0))
    assert torch.equal(weighted.hout_diags["a"], hout)
    assert torch.equal(weighted.for_unit("a.weight", 4)["row_weight"], hout)
    assert _identity(weighted, grid, q256) == identity
    other = {n: hout * (2.0 if n == "b" else 1.0) for n in H}
    assert _identity(ActivationSource(H, payload["provenance"], refit_objective="hessian",
                                      ldlq_sigma=None, hout_diags=other), grid, q256) == \
        _identity(weighted, grid, q256), "unit a's identity moved with unit b's vector"
    # The source holds its own copy: a later write by the caller is not what
    # the identity digested, so it cannot reach the encode either.
    before = _identity(weighted, grid, q256)
    hout.mul_(2)
    assert _identity(weighted, grid, q256) == before
    assert _identity(source(hout), grid, q256) != before
    # The committed path splices the same per-unit binding.
    committed = CachedUnitIdentity(
        lambda w, name, unit, g, q, *, activation: encoding_input_identity(w, name, g, q, activation=activation),
        ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE,
                                      refit_objective="hessian", ldlq_sigma=None,
                                      hout_diags={n: hout for n in H}),
        mode="committed")
    for name in sorted(H):
        assert committed(WEIGHT, f"{name}.weight", None, grid, q256) == _identity(
            source(hout), grid, q256, unit=name)
    committed.activation.hessians.close()
    # A unit the map does not name is refused, by name, never encoded unweighted.
    partial = ActivationSource(H, payload["provenance"], refit_objective="hessian", ldlq_sigma=None,
                               hout_diags={"absent": hout})
    with pytest.raises(GrammarError, match="no hout_diag for 'a'"):
        partial.for_unit("a.weight", 4)
    with pytest.raises(GrammarError, match="no hout_diag for 'a'"):
        _identity(partial, grid, q256)
    with pytest.raises(GrammarError, match=r"hout_diags\['a'\]: row_weight is a tensor"):
        ActivationSource(H, payload["provenance"], hout_diags={"a": [1.0]})


def test_row_slice_hout_diag_binds_exact_slice_in_digested_and_committed_modes(reference):
    """tessera#2909: dense row slices bind ``calibration.hout_diag`` to the
    exact slice ``[row_offset : row_offset + source_rows]`` in both digested
    and committed modes, isolate sibling slices, and reject unsliced parent
    identities in ``dense_role_input_identity``."""
    from types import SimpleNamespace
    from tessera.cached_unit import dense_role_input_identity

    def _part(offset):
        return SimpleNamespace(tensor="a.weight", row_offset=offset, source_rows=half,
                               rows=half, padding_rows=0)

    handoff, payload, H, _ = reference
    grid, q256 = FORMATS[0]
    rows = WEIGHT.shape[0]
    half = rows // 2
    hout = torch.arange(1.0, rows + 1.0)
    src = ActivationSource(H, payload["provenance"], refit_objective="hessian", ldlq_sigma=None,
                           hout_diags={n: hout for n in H})
    assert src.hout_identity("a", row_slice=(0, half), parent_rows=rows) == tensor_digest.tensor_identity(hout[:half])
    assert src.hout_identity("a", row_slice=(half, half), parent_rows=rows) == tensor_digest.tensor_identity(hout[half:])
    assert torch.equal(src.for_unit("a.weight", 4, row_slice=(half, half), parent_rows=rows)["row_weight"], hout[half:])
    with pytest.raises(GrammarError, match="differs from parent rows"):
        src.hout_identity("a", row_slice=(0, half), parent_rows=rows + 2)
    with pytest.raises(GrammarError, match="invalid hout_diag row_slice"):
        src.hout_identity("a", row_slice=(half, half + 1), parent_rows=rows)

    def derive(w, name, unit, g, q, *, activation, row_slice=None, parent_rows=None):
        return encoding_input_identity(w, name, g, q, activation=activation,
                                       row_slice=row_slice, parent_rows=parent_rows)

    committed = CachedUnitIdentity(
        derive,
        ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE,
                                      refit_objective="hessian", ldlq_sigma=None,
                                      hout_diags={n: hout for n in H}),
        mode="committed")
    try:
        for offset in (0, half):
            part = _part(offset)
            w_slice = WEIGHT[offset:offset + half]
            id_dig = encoding_input_identity(w_slice, "a.weight", grid, q256, activation=src,
                                             row_slice=(offset, half), parent_rows=rows)
            id_com = committed(w_slice, "a.weight", None, grid, q256,
                               row_slice=(offset, half), parent_rows=rows)
            assert id_com == id_dig
            assert id_dig["calibration"]["hout_diag"] == tensor_digest.tensor_identity(hout[offset:offset + half])
            role_id = dense_role_input_identity(id_dig, part, rows, input_global_scale=None)
            assert role_id["calibration"]["hout_diag"]["shape"] == [half]
        # Mutating slice 0 invalidates slice 0 without moving slice 1.
        hout_mut = hout.clone()
        hout_mut[0] *= 3.0
        src_mut = ActivationSource(H, payload["provenance"], refit_objective="hessian", ldlq_sigma=None,
                                   hout_diags={n: hout_mut for n in H})
        assert encoding_input_identity(WEIGHT[:half], "a.weight", grid, q256, activation=src_mut,
                                       row_slice=(0, half), parent_rows=rows) != \
            encoding_input_identity(WEIGHT[:half], "a.weight", grid, q256, activation=src,
                                    row_slice=(0, half), parent_rows=rows)
        assert encoding_input_identity(WEIGHT[half:], "a.weight", grid, q256, activation=src_mut,
                                       row_slice=(half, half), parent_rows=rows) == \
            encoding_input_identity(WEIGHT[half:], "a.weight", grid, q256, activation=src,
                                    row_slice=(half, half), parent_rows=rows)
        # Passing an unsliced parent hout_diag identity to dense_role_input_identity refuses.
        unsliced = encoding_input_identity(WEIGHT[:half], "a.weight", grid, q256, activation=src)
        with pytest.raises(ValueError, match="hout_diag shape"):
            dense_role_input_identity(unsliced, _part(0), rows, input_global_scale=None)
        # tessera#2937: committed mode after witness must match digested mode refusals on
        # weight/slice row mismatch and on a producer identity factory lacking row_slice support.
        with pytest.raises(ValueError, match="weight rows"):
            committed(WEIGHT[:half - 1], "a.weight", None, grid, q256,
                      row_slice=(0, half), parent_rows=rows)
        committed_no_slice = CachedUnitIdentity(
            lambda w, name, unit, g, q, *, activation: encoding_input_identity(w, name, g, q, activation=activation),
            ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE,
                                          refit_objective="hessian", ldlq_sigma=None,
                                          hout_diags={n: hout for n in H}),
            mode="committed")
        try:
            committed_no_slice(WEIGHT, "a.weight", None, grid, q256)
            with pytest.raises(GrammarError, match="weighted row slices"):
                committed_no_slice(WEIGHT[:half], "a.weight", None, grid, q256,
                                   row_slice=(0, half), parent_rows=rows)
        finally:
            committed_no_slice.activation.hessians.close()
    finally:
        committed.activation.hessians.close()


def test_metric_hit_does_not_verify_a_sibling_archive(tmp_path):
    h = torch.eye(4)
    handoff, _, _, canonical, _ = build_reference(tmp_path, H={"w1": h, "w3": h.clone()})
    source = ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE, ldlq_block=2,
                                            refit_objective="plain")
    with source.hessians as owner:
        source.for_unit("w1.weight", 4)
        for q in (384, 512, 640, 768, 896, 960):
            _identity(source, FORMATS[0][0], q, "w1")
        assert _reads(source) == 1
        source.for_unit("w3.weight", 4)
        assert _reads(source) == 1
        assert owner.receipt()["verified_units"] == ["w1"]
        path = canonical.parent / "inputs" / "w3.pt"
        flip_stored(path)
        with pytest.raises(GrammarError, match="differs from its commitment"):
            owner.verified_identity("w3")
        flip_stored(path)
        for q in (384, 512, 640, 768, 896, 960):
            _identity(source, FORMATS[0][0], q, "w3")
        assert _reads(source) == 2
        assert owner.receipt()["verified_units"] == ["w1", "w3"]
    assert owner._identity_unit is None


def test_config_checks_only_mutable_rosters(reference, monkeypatch):
    handoff, payload, H, _ = reference
    source = _source(handoff)
    with source.hessians as owner:
        sealed = source.capture_sha256()
        monkeypatch.setattr(type(owner), "__iter__", lambda self: pytest.fail("rescanned sealed roster"))
        assert source.capture_sha256() == sealed
        source.config_block()
        source.provenance["fit_tokens"] += 1
        with pytest.raises(GrammarError, match="provenance"):
            source.config_block()
    plain = ActivationSource(H, payload["provenance"])
    plain.capture_sha256()
    H["other"] = H.pop("a")
    with pytest.raises(GrammarError, match="roster moved"):
        plain.config_block()


def test_source_identity_skips_only_the_weight_digest(reference, monkeypatch):
    source = _source(reference[0])
    original = tensor_digest.tensor_identity
    digest = original(WEIGHT)
    calls = []

    def counted(value):
        if value is WEIGHT:
            calls.append(value)
        return original(value)

    def derive(w, name, unit, g, q, **kwargs):
        return encoding_input_identity(w, name, g, q, **kwargs)

    with source.hessians:
        committed = CachedUnitIdentity(derive, source)
        monkeypatch.setattr(tensor_digest, "tensor_identity", counted)
        for grid, q256 in FORMATS:
            want = _identity(source, grid, q256)
            got = committed(WEIGHT, "a.weight", None, grid, q256, source_identity=digest)
            assert json.dumps(got) == json.dumps(want)
            got["source"]["shape"].clear()
        assert len(calls) == len(FORMATS)
        assert digest == original(WEIGHT)


def test_hout_subset_reads_exact_ranges_and_preserves_unit_identities(reference, tmp_path, monkeypatch):
    import hashlib
    import os
    from safetensors.torch import save_file
    from tessera import activation_source as source

    _, payload, hessians, _ = reference
    path = tmp_path / "hout.safetensors"
    weights = {"a": torch.arange(1., 9.), "b": torch.arange(3., 11., dtype=torch.float64)}
    save_file(weights, path)
    raw = path.read_bytes()
    start = 8 + int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:start])
    pin = hashlib.sha256(raw).hexdigest()

    def activation(hout):
        return ActivationSource(hessians, payload["provenance"], ldlq_sigma=None,
                                refit_objective="hessian", hout_diags=hout)

    full = activation(weights)
    index = source.build_hout_diags_index(path)
    assert index["file_sha256"] == pin and index["file_bytes"] == len(raw)
    assert index["header_sha256"] == hashlib.sha256(raw[8:start]).hexdigest()
    assert index["hout_diag_sha256"] == full.config_block()["hout_diag_sha256"]
    assert index["units"] == {k: dict(header[k], sha256=full.hout_identity(k)["sha256"]) for k in weights}
    reads = []
    pread = os.pread

    def record(fd, size, offset):
        data = pread(fd, size, offset)
        reads.append((offset, len(data)))
        return data

    for key in weights:
        begin, end = header[key]["data_offsets"]
        for indexed in (True, False):
            reads.clear()
            with monkeypatch.context() as patch:
                patch.setattr(os, "pread", record)
                subset = source.load_hout_diags_subset(path, [key], expected_file_sha256=pin,
                                                        index=index if indexed else None)
            if indexed:
                assert reads == [(0, 8), (8, start - 8), (start + begin, end - begin)]
            else:
                assert (start + begin, end - begin) in reads
                assert sum(n for _, n in reads) == len(raw) + start + end - begin
            assert set(subset) == {key}
            subset[key].zero_()
            selected = activation(subset)
            # Reusing a source's mapping must preserve its scope.
            for source_copy in (selected, activation(selected.hout_diags)):
                if indexed:
                    assert source_copy.config_block() == full.config_block()
                else:
                    with pytest.raises(GrammarError, match="index"):
                        source_copy.config_block()
            for bounds in ({}, dict(row_slice=(2, 4), parent_rows=8)):
                assert selected.hout_identity(key, **bounds) == full.hout_identity(key, **bounds)
                assert torch.equal(selected.for_unit(key, 4, **bounds)["row_weight"],
                                   full.for_unit(key, 4, **bounds)["row_weight"])
                w = WEIGHT[:4] if bounds else WEIGHT
                assert encoding_input_identity(w, key, *FORMATS[0], activation=selected, **bounds) == (
                    encoding_input_identity(w, key, *FORMATS[0], activation=full, **bounds))
            other, = weights.keys() - {key}
            with pytest.raises(GrammarError, match="no hout_diag"):
                selected.for_unit(other, 4)
            with pytest.raises(GrammarError, match="no hout_diag"):
                selected.hout_identity(other)


def test_hout_subset_refuses_unpinned_changed_or_invalid_files(tmp_path, monkeypatch):
    import hashlib
    import os
    from safetensors.torch import save_file
    from tessera import activation_source as source

    path = tmp_path / "hout.safetensors"
    save_file({"a": torch.ones(8), "b": torch.ones(8)}, path)
    raw = path.read_bytes()
    index = source.build_hout_diags_index(path)
    pin = index["file_sha256"]
    load = source.load_hout_diags_subset
    with pytest.raises(GrammarError):
        load(path, ["a"])
    for mode in (dict(index=index), {}):
        with pytest.raises(GrammarError, match="missing"):
            load(path, ["missing"], expected_file_sha256=pin, **mode)
        with pytest.raises(GrammarError, match="sha256|checksum"):
            load(path, ["a"], expected_file_sha256="0" * 64, **mode)
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(GrammarError):
        load(link, ["a"], index=index)
    for change in (dict(schema="bad"), dict(extra=1), dict(hout_diag_sha256="0" * 64),
                   dict(units={"a": index["units"]["a"]})):
        with pytest.raises(GrammarError):
            load(path, ["a"], index=index | change)
    start = 8 + int.from_bytes(raw[:8], "little")
    for changed in (raw + b"x", raw.replace(b'"a"', b'"c"'),
                    raw[:start] + bytes([raw[start] ^ 1]) + raw[start + 1:]):
        path.write_bytes(changed)
        with pytest.raises(GrammarError):
            load(path, ["a", "b"], index=index)
    for header in (b'{"a":{},"a":{}}', b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[1,5]}}',
                   b'{"a":{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]}}'):
        path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))
        with pytest.raises(GrammarError):
            source.build_hout_diags_index(path)
    for value in (0., -1., float("nan")):
        save_file({"a": torch.tensor([value])}, path)
        with pytest.raises(GrammarError, match="positive"):
            source.build_hout_diags_index(path)
        with pytest.raises(GrammarError, match="positive"):
            load(path, ["a"], expected_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path.write_bytes(raw)
    pread = os.pread

    def replace_file(fd, size, offset):
        data = pread(fd, size, offset)
        if offset >= start:
            path.rename(tmp_path / "old")
            path.write_bytes(raw)
        return data

    monkeypatch.setattr(os, "pread", replace_file)
    with pytest.raises(GrammarError, match="changed|replaced"):
        load(path, ["a"], index=index)


def test_a_fast_identity_names_its_algorithm_and_digests_no_tensor(reference, monkeypatch):
    """tessera#3157: an internal identity binds dtype, shape and size of the weight and of
    H, under its own algorithm name, so it can never be read as a sha256 identity. The
    refusal is in place before a fresh source is built, so no capture seal can hide a
    digest of H, and the receipt says the identity was taken from metadata."""
    _handoff, payload, H, _inputs = reference
    grid, q256 = FORMATS[0]
    projection = dict(tensor="a.weight", source_tensor="a.weight", source_layout="fixture",
                      source_slice=[0, 8], expert=0, projection="gate", group=0, rows=8, cols=4)

    def fresh():
        return ActivationSource(H, payload["provenance"], refit_objective="hessian", ldlq_sigma=None)

    def refuse(value):
        raise AssertionError("a fast identity digested a tensor")

    with monkeypatch.context() as patch:
        patch.setattr(tensor_digest, "digest_host_tensor", refuse)
        source = fresh()
        fast = encoding_input_identity(WEIGHT, "a.weight", grid, q256, activation=source, verify_digests=False)
        projected = unit_input_identity(WEIGHT, projection, grid, q256, activation=source, verify_digests=False)
        identities = CachedUnitIdentity(
            lambda w, name, unit, g, q, *, activation, **options: encoding_input_identity(
                w, name, g, q, activation=activation, verify_digests=False, **options),
            fresh(), mode="committed", verify_digests=False)
        assert identities(WEIGHT, "a.weight", None, grid, q256) == fast
        assert identities.record()["established"] == "metadata"
    digested = encoding_input_identity(WEIGHT, "a.weight", grid, q256, activation=fresh())
    assert fast["source"] == projected["source"] == tensor_digest.fast_tensor_identity(WEIGHT) == {
        "algorithm": tensor_digest.FAST_ALGORITHM, "dtype": "torch.float32", "shape": [8, 4], "nbytes": 128}
    assert fast["calibration"]["hessian"] == tensor_digest.fast_tensor_identity(H["a"])
    assert digested["source"]["algorithm"] == tensor_digest.ALGORITHM != tensor_digest.FAST_ALGORITHM
    unchanged = {key for key in digested if key not in ("source", "calibration")}
    assert {key: fast[key] for key in unchanged} == {key: digested[key] for key in unchanged}
    assert fast["calibration"]["settings"] == digested["calibration"]["settings"]
