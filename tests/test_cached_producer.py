"""Exact campaign blobs cross the producer boundary without another encode."""
from __future__ import annotations

import copy
import importlib
import importlib.util
import json
import hashlib
from dataclasses import replace
from pathlib import Path
import pytest

from _serving_wire import inline_unit
import torch

from tessera import container, unit_codec
from tessera.alphabet import E2M1_GRID, E4M3_GRID
from tessera.errors import GrammarError, SchemaError
from tessera.export import ActivationSource, encode_linear
from tessera.fused import parse_fused
from tessera.historical_producer import load_historical_producer
from tessera.moe_execution import ResearchSelectedMoeConfig
from reuse_authority_fixture import CANONICAL_CAPTURE, PATH as AUTHORITY_PATH
from hessian_reference_support import build_reference, flip_stored

from cached_producer_support import (
    _api, _distinct_producer, _exporter, _projection, _record, DIM, encoded, STACK, TENSOR,
    UNIT, with_unit_id,
)


def test_sealed_historical_identity_accepts_original_without_relabelling(tmp_path, encoded):
    exporter = _exporter()
    package, source_sha256 = _distinct_producer(tmp_path)
    producer = load_historical_producer(package, source_sha256)
    identity = exporter.cached_input_identity(producer, encoded[0], TENSOR,
                                              _projection(), E4M3_GRID, 1024)
    record = {"file": "original.tessera", "identity": identity,
              "blob_bytes": len(encoded[1]),
              "blob_sha256": hashlib.sha256(encoded[1]).hexdigest()}
    assert identity["encoder_source_sha256"] == source_sha256
    assert identity["encoder_source_sha256"] != _api().encoder_source_sha256()
    historical = producer.verify(encoded[1], record, identity)
    assert historical.blob == encoded[1]
    with pytest.raises(TypeError, match="accepted wire"):
        _api().parse_accepted_unit(historical)
    historical_api = importlib.import_module(producer.namespace + ".cached_unit")
    with pytest.raises(ValueError, match="observed wire"):
        _api().verify_cached_unit(encoded[1], record, identity,
                                  observed_wire=historical_api.ObservedWire(encoded[1]))
    accepted, packaged = exporter.pack_cached_expert_unit(encoded[1], record, identity)
    assert accepted.blob == parse_fused(packaged)[0].blob == encoded[1]
    assert producer.namespace in __import__("sys").modules
    assert producer.namespace + ".serving.scheme" not in __import__("sys").modules

    wrong = encoded[0].clone(); wrong[0, 0] += 1
    with pytest.raises(ValueError, match="source"):
        producer.verify(encoded[1], record, exporter.cached_input_identity(
            producer, wrong, TENSOR, _projection(), E4M3_GRID, 1024))
    provenance = {"text_sha256": "a" * 64, "fit_ids_sha256": "b" * 64, "fit_tokens": 32}
    first = ActivationSource({UNIT: torch.eye(DIM)}, provenance)
    for changed in (ActivationSource({UNIT: torch.eye(DIM) * 2}, provenance),
                    ActivationSource({UNIT: torch.eye(DIM)}, provenance,
                                     refit_objective_trailing="h^0.5")):
        historical = exporter.cached_input_identity(producer, encoded[0], TENSOR,
            _projection(), E4M3_GRID, 1024, activation=first)
        modified = exporter.cached_input_identity(producer, encoded[0], TENSOR,
            _projection(), E4M3_GRID, 1024, activation=changed)
        assert historical["calibration"] != modified["calibration"]
        with pytest.raises(ValueError, match="calibration"):
            producer.verify(encoded[1], {**record, "identity": historical}, modified)
    changed_wire = bytearray(encoded[1]); changed_wire[-1] ^= 1
    with pytest.raises(ValueError, match="sha256"):
        producer.verify(bytes(changed_wire), record, identity)
    (package / "serving/scheme.py").write_text("changed again")
    with pytest.raises(ValueError, match="SHA256"):
        load_historical_producer(package, source_sha256)

    current_gate = ResearchSelectedMoeConfig(max_experts_per_chunk=2)
    with pytest.raises(ValueError, match="no selected decoder"):
        current_gate.require_wire_recipe(grid="E2M1x2", q256=896,
            body="TCQ", plane="LUT", span=2, target=STACK)


def test_historical_namespace_refuses_serving_and_absolute_current_import(tmp_path):
    package, source_sha256 = _distinct_producer(tmp_path)
    producer = load_historical_producer(package, source_sha256)
    with pytest.raises(ImportError, match="cannot import serving"):
        importlib.import_module(producer.namespace + ".serving.scheme")
    escaped = tmp_path / "escaped"
    escaped.mkdir()
    altered_package, altered_sha256 = _distinct_producer(escaped, escape=True)
    with pytest.raises(ImportError, match="escape into the current producer"):
        load_historical_producer(altered_package, altered_sha256)


def test_routed_intake_refuses_equal_shape_wire_substitution(encoded):
    api, exporter = _api(), _exporter()
    expected = api.unit_input_identity(encoded[0], _projection(), E4M3_GRID, 1024)
    original = encode_linear(encoded[0].float(), grid=E4M3_GRID, q256=1024,
                             name=TENSOR, verify=False, scale_refit=0).blob
    record = api.make_unit_record(original, expected, filename="original.tessera")
    accepted, _ = exporter.pack_cached_expert_unit(original, record, expected)
    assert accepted.blob == original

    other = TENSOR.replace(".experts.0.", ".experts.1.")
    substituted = encode_linear(encoded[0].float(), grid=E4M3_GRID, q256=1024,
                                name=other, verify=False, scale_refit=0).blob
    changed = dict(record, file="other.tessera", blob_bytes=len(substituted),
                   blob_sha256=hashlib.sha256(substituted).hexdigest())
    with pytest.raises(ValueError, match="wire unit_id"):
        exporter.pack_cached_expert_unit(substituted, changed, expected)
    with pytest.raises(ValueError, match="wire unit_id"):
        api.make_unit_record(substituted, expected, filename=changed["file"])


def test_cached_blob_round_trip_keeps_original_unit_name_and_bytes(encoded, monkeypatch):
    api = _api()
    record, expected = _record(encoded)
    blob = encoded[1]
    ordinary = unit_codec.parse_unit_artifact(blob)
    weights = unit_codec.reconstruct_unit(ordinary.unit, ordinary.forests, ordinary.code)
    parse = container.parse
    calls = []

    def count_parse(data):
        calls.append(data)
        return parse(data)

    for module in (container, api, unit_codec):
        monkeypatch.setattr(module, "parse", count_parse)
    accepted = api.verify_cached_unit(blob, record, expected)
    parsed = api.parse_accepted_unit(accepted)
    assert len(calls) == 1
    assert calls[0] is accepted.blob is blob
    assert parsed.manifest == ordinary.manifest == accepted.manifest
    assert torch.equal(unit_codec.reconstruct_unit(parsed.unit, parsed.forests, parsed.code), weights)
    assert accepted.manifest.branch.unit_id == TENSOR
    assert accepted.wire_bytes < len(accepted.blob)

    copied_blob = memoryview(blob).tobytes()
    assert copied_blob == blob and copied_blob is not blob
    for foreign in (container.parse(blob), replace(accepted, blob=copied_blob)):
        with pytest.raises(TypeError, match="accepted wire"):
            api.parse_accepted_unit(foreign)


def test_accepted_wire_checks_malformed_decoder_metadata(encoded):
    api = _api()
    weight = encoded[0][:16, :32].contiguous()
    blob = encode_linear(weight.float(), grid=E2M1_GRID, q256=768, name="tiny.weight",
                         verify=False, scale_refit=0).blob
    identity = api.encoding_input_identity(weight, "tiny", E2M1_GRID, 768)
    record = api.make_unit_record(blob, identity, filename="tiny.tessera")
    api.parse_accepted_unit(api.verify_cached_unit(blob, record, identity))

    artifact = container.parse(blob)
    alphabet, *planes = artifact.manifest.planes
    content = artifact.plane_region[:alphabet.byte_length()]
    changed = bytes([E2M1_GRID.size]) + content[1:]
    region = changed + artifact.plane_region[len(changed):]
    digest = hashlib.sha256(region).digest()
    manifest = replace(artifact.manifest, payload_digest=digest,
                       planes=(replace(alphabet, content_digest=hashlib.sha256(changed).digest()), *planes),
                       terminals=(replace(artifact.terminal, payload_digest=digest),))
    malformed = container.serialize(manifest, region)
    record["blob_sha256"] = hashlib.sha256(malformed).hexdigest()
    accepted = api.verify_cached_unit(malformed, record, identity)
    with pytest.raises(GrammarError, match="ALPHABET plane disagrees") as ordinary:
        unit_codec.parse_unit_artifact(malformed)
    with pytest.raises(GrammarError, match="ALPHABET plane disagrees") as cached:
        api.parse_accepted_unit(accepted)
    assert str(cached.value) == str(ordinary.value)
    assert cached.value.__traceback__ is not None
    with pytest.raises(TypeError, match="accepted wire"):
        api.parse_accepted_unit(accepted)


def test_accepted_wire_refuses_caller_supplied_parse(encoded):
    api = _api()
    blob = encoded[1]
    artifact = container.parse(blob)
    forged = api.AcceptedUnit(blob, artifact.manifest, artifact.terminal.exact_bytes)
    object.__setattr__(forged, "_wire", (blob, artifact))
    with pytest.raises(TypeError, match="accepted wire"):
        api.parse_accepted_unit(forged)


def test_accepted_wire_refuses_reclassified_handle(encoded):
    class Reclassified:
        pass

    api = _api()
    record, identity = _record(encoded)
    accepted = api.verify_cached_unit(encoded[1], record, identity)
    assert api.parse_accepted_unit(accepted).manifest == accepted.manifest
    object.__setattr__(accepted, "__class__", Reclassified)
    with pytest.raises(TypeError, match="accepted wire"):
        api.parse_accepted_unit(accepted)


def test_accepted_wire_keeps_its_verified_manifest_private(encoded):
    api = _api()
    record, identity = _record(encoded)
    accepted = api.verify_cached_unit(encoded[1], record, identity)
    original_name = accepted.manifest.branch.unit_id
    accepted.manifest.branch.__dict__["unit_id"] = "changed by caller"
    parsed = api.parse_accepted_unit(accepted)
    assert parsed.manifest.branch.unit_id == original_name
    parsed.manifest.branch.__dict__["unit_id"] = "changed after decode"
    assert api.parse_accepted_unit(accepted).manifest.branch.unit_id == original_name


@pytest.mark.parametrize("field", ["global_scale", "exact_bpp"])
def test_accepted_wire_keeps_its_verified_ratios_private(encoded, field):
    from fractions import Fraction

    def ratio(manifest):
        return (manifest.scale_plane.global_scale if field == "global_scale"
                else manifest.terminals[0].exact_bpp)

    api = _api()
    record, identity = _record(encoded)
    accepted = api.verify_cached_unit(encoded[1], record, identity)
    original = ratio(accepted.manifest)
    expected = Fraction(original.numerator, original.denominator)
    for manifest in (accepted.manifest, api.parse_accepted_unit(accepted).manifest):
        public = ratio(manifest)
        object.__setattr__(public, "_numerator", public.numerator * 2)
        assert ratio(api.parse_accepted_unit(accepted).manifest) == expected


def test_observed_wire_reuses_only_one_whole_wire_hash(encoded, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    api = _api()
    record, identity = _record(encoded)
    blob = encoded[1]
    second_tensor = TENSOR.replace(".experts.0.", ".experts.1.")
    projection = _projection()
    projection.update(tensor=second_tensor, source_tensor=second_tensor, expert=1,
                      source_slice=dict(projection["source_slice"], expert=1))
    second_identity = api.unit_input_identity(encoded[0], projection, E4M3_GRID, 1024)
    second = with_unit_id(blob, second_tensor)
    second_record = api.make_unit_record(second, second_identity, filename="second.tessera")
    calls = []
    sha256 = hashlib.sha256

    def count_sha256(data=b""):
        if data is blob or data is second:
            calls.append(data)
        return sha256(data)

    monkeypatch.setattr(hashlib, "sha256", count_sha256)
    ready = Barrier(2)

    def verify(wire, receipt, expected):
        observation = api.ObservedWire(wire)
        assert observation.sha256 == receipt["blob_sha256"]
        ready.wait(timeout=15)
        return api.verify_cached_unit(wire, receipt, expected, observed_wire=observation)

    with ThreadPoolExecutor(max_workers=2) as workers:
        first_job = workers.submit(verify, blob, record, identity)
        second_job = workers.submit(verify, second, second_record, second_identity)
        assert first_job.result().blob is blob
        assert second_job.result().blob is second
    assert sum(data is blob for data in calls) == 1
    assert sum(data is second for data in calls) == 1
    assert api.verify_cached_unit(blob, record, identity).blob is blob
    assert sum(data is blob for data in calls) == 2


def test_observed_wire_rejects_substituted_inputs(encoded):
    from collections.abc import MutableMapping

    api = _api()
    record, identity = _record(encoded)
    blob = encoded[1]
    observation = api.ObservedWire(blob)
    assert api.verify_cached_unit(blob, record, identity, observed_wire=observation).blob is blob
    copy_of_blob = memoryview(blob).tobytes()
    assert copy_of_blob == blob and copy_of_blob is not blob
    for foreign in (copy_of_blob, blob[:-1] + bytes([blob[-1] ^ 1]), bytearray(blob), memoryview(blob)):
        with pytest.raises(ValueError, match="observed wire"):
            api.verify_cached_unit(foreign, record, identity, observed_wire=observation)
    for foreign in (object(), object.__new__(api.ObservedWire), record["blob_sha256"]):
        with pytest.raises(ValueError, match="observed wire"):
            api.verify_cached_unit(blob, record, identity, observed_wire=foreign)

    mutable = bytearray(blob)
    for buffer in (mutable, memoryview(mutable).toreadonly()):
        with pytest.raises(TypeError, match="bytes"):
            api.ObservedWire(buffer)
    with pytest.raises(AttributeError):
        object.__setattr__(observation, "sha256", "0" * 64)
    with pytest.raises(TypeError, match="subclasses"):
        type("OtherObservation", (api.ObservedWire,), {})
    assert not any(isinstance(value, MutableMapping) and observation in value
                   for value in vars(api).values())


def test_observed_wire_preserves_record_and_plane_checks(encoded):
    api = _api()
    record, identity = _record(encoded)
    blob = encoded[1]
    observation = api.ObservedWire(blob)
    assert api.verify_cached_unit(blob, record, identity, observed_wire=observation).blob is blob
    for altered, match in ((dict(record, blob_sha256="0" * 64), "sha256"),
                           (dict(record, blob_bytes=len(blob) + 1), "sha256"),
                           (dict(record, identity=dict(identity, unit="other")), "unit identity"),
                           (dict(record, unexpected=True), "unknown fields")):
        with pytest.raises(ValueError, match=match):
            api.verify_cached_unit(blob, altered, identity, observed_wire=observation)

    artifact = container.parse(blob)
    region = bytes([artifact.plane_region[0] ^ 1]) + artifact.plane_region[1:]
    digest = hashlib.sha256(region).digest()
    manifest = replace(artifact.manifest, payload_digest=digest,
                       terminals=(replace(artifact.terminal, payload_digest=digest),))
    damaged = blob[:container.HEADER_BYTES] + manifest.encode(manifest.schema_minor) + region
    sealed = api.ObservedWire(damaged)
    with pytest.raises(SchemaError, match="ALPHABET: bytes do not match the plane"):
        api.verify_cached_unit(damaged, dict(record, blob_sha256=sealed.sha256), identity,
                               observed_wire=sealed)


@pytest.mark.parametrize("field", ["source", "projection", "calibration", "recipe",
                                   "encoder_source_sha256", "encoder_fixture_id"])
def test_each_input_identity_mismatch_refuses(encoded, field):
    api = _api()
    record, expected = _record(encoded)
    record["identity"][field] = {"wrong": True}
    with pytest.raises(ValueError, match=field):
        api.verify_cached_unit(encoded[1], record, expected)


def test_source_values_are_bound_not_only_shape(encoded):
    api = _api()
    record, _ = _record(encoded)
    altered = encoded[0].clone()
    altered[0, 0] += 1
    expected = api.unit_input_identity(altered, _projection(), E4M3_GRID, 1024)
    with pytest.raises(ValueError, match="source"):
        api.verify_cached_unit(encoded[1], record, expected)


def test_hessian_values_and_full_activation_settings_are_bound(encoded):
    api = _api()
    provenance = {"text_sha256": "a" * 64, "fit_ids_sha256": "b" * 64,
                  "fit_tokens": 32}
    first = ActivationSource({UNIT: torch.eye(DIM)}, provenance)
    changed = ActivationSource({UNIT: torch.eye(DIM) * 2}, provenance)
    settings = ActivationSource({UNIT: torch.eye(DIM)}, provenance,
                                refit_objective_trailing="h^0.5")
    identities = [api.unit_input_identity(encoded[0], _projection(), E4M3_GRID,
                                          1024, activation=a)
                  for a in (first, changed, settings)]
    assert identities[0]["calibration"] != identities[1]["calibration"]
    assert identities[0]["calibration"] != identities[2]["calibration"]


def test_missing_expert_hessian_refuses(encoded):
    api = _api()
    activation = ActivationSource({}, {"text_sha256": "a" * 64,
                                        "fit_ids_sha256": "b" * 64, "fit_tokens": 32})
    with pytest.raises(ValueError, match="Hessian"):
        api.unit_input_identity(encoded[0], _projection(), E4M3_GRID, 1024,
                                activation=activation)


def test_digest_covers_header_and_payload(encoded):
    api = _api()
    record, expected = _record(encoded)
    corrupted = bytearray(encoded[1])
    corrupted[-1] ^= 1
    blob = bytes(corrupted)
    with pytest.raises(ValueError, match="sha256"):
        api.verify_cached_unit(blob, record, expected)
    record["blob_sha256"] = hashlib.sha256(blob).hexdigest()
    with pytest.raises(SchemaError, match="plane-region bytes"):
        api.verify_cached_unit(blob, record, expected)


def test_relabelled_wrong_rung_cannot_pass_receipt_comparison(encoded):
    api = _api()
    record, _ = _record(encoded)
    expected = api.unit_input_identity(encoded[0], _projection(), E4M3_GRID, 1280)
    record["identity"] = copy.deepcopy(expected)
    with pytest.raises(ValueError, match="rung|profile|recipe"):
        api.verify_cached_unit(encoded[1], record, expected)


@pytest.mark.parametrize("problem", ["missing", "extra", "duplicate", "escape"])
def test_manifest_refuses_ambiguous_coverage_before_loading_blobs(tmp_path, encoded, problem):
    api = _api()
    record, _ = _record(encoded)
    entries = {UNIT: record}
    if problem == "missing":
        entries = {}
    elif problem == "extra":
        entries[UNIT + "_other"] = copy.deepcopy(record)
    elif problem == "duplicate":
        entries[UNIT + "_other"] = copy.deepcopy(record)
        entries[UNIT + "_other"]["identity"]["unit"] = UNIT + "_other"
    else:
        entries[UNIT]["file"] = "../unit.tessera"
    manifest = {"schema": api.CACHE_SCHEMA, "source": {"sha256": "source"},
                "units": entries}
    with pytest.raises(ValueError, match="coverage|filename|duplicate"):
        expected = set(entries) if problem == "duplicate" else {UNIT}
        api.CachedUnitBundle(manifest, tmp_path, expected, {"sha256": "source"})


def test_a_partition_stamp_is_proved_against_the_bundle_whole_source(tmp_path, encoded):
    """tessera#495: a part hashed only its shards; the bundle vouches for each."""
    from safetensors.torch import save_file
    from tessera.serving_parts import source_identity, source_part_identity

    api = _api()
    src = tmp_path / "src"
    src.mkdir()
    first, second = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    save_file({TENSOR: encoded[0]}, str(src / first))
    save_file({"lm_head.weight": encoded[0]}, str(src / second))
    (src / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {TENSOR: first, "lm_head.weight": second}}))
    (src / "config.json").write_text(json.dumps({"architectures": ["Example"]}))
    record, _ = _record(encoded)
    manifest = {"schema": api.CACHE_SCHEMA, "source": source_identity(src), "units": {UNIT: record}}
    stamp = source_part_identity(src, [first])
    api.CachedUnitBundle(manifest, tmp_path, {UNIT}, stamp)
    cases = {"digest": lambda s: s["files"].update({first: "0" * 64}),
             "absent": lambda s: s["files"].update({"model-00009.safetensors": "0" * 64}),
             "tensors": lambda s: s["tensors"].pop("lm_head.weight"),
             "config": lambda s: s.update(config_sha256="0" * 64),
             "auxiliary": lambda s: s.update(auxiliary_sha256={})}
    for name, mutate in cases.items():
        bad = copy.deepcopy(stamp)
        mutate(bad)
        with pytest.raises(ValueError, match="cached unit bundle: source identity"):
            api.CachedUnitBundle(manifest, tmp_path, {UNIT}, bad)
    partial = dict(manifest, source={k: v for k, v in stamp.items() if k != "schema"})
    with pytest.raises(ValueError, match="not a whole-checkpoint identity"):
        api.CachedUnitBundle(partial, tmp_path, {UNIT}, stamp)
    with pytest.raises(ValueError, match="source checkpoint identity mismatch"):
        api.CachedUnitBundle(manifest, tmp_path, {UNIT}, source_identity(src) | {"files": {}})


def test_projection_uses_producer_role_order_and_group_geometry():
    exporter = _exporter()
    shapes = {f"{STACK}.{expert}.{role}.weight": [DIM, DIM]
              for expert in range(2) for role in ("w1", "w2", "w3")}
    config = {"num_experts": 2, "hidden_size": DIM, "moe_intermediate_size": DIM}
    projected = exporter.project_expert_plan(shapes, config,
                                             {STACK: {"grid": "E4M3", "q256": 1024}})
    units = projected["stacks"][STACK]["units"]
    assert [u["tensor"].split(".")[-2] for u in units] == ["w1", "w3", "w2"] * 2
    assert [u["projection"] for u in units] == ["gate_proj", "up_proj", "down_proj"] * 2
    assert projected["stacks"][STACK]["groups"]["w13"]["rows"] == 2 * DIM
    assert json.loads(json.dumps(projected)) == projected


def test_projection_refuses_partial_source_stack():
    exporter = _exporter()
    with pytest.raises(SystemExit, match="missing"):
        exporter.project_expert_plan(
            {TENSOR: [32, 32]},
            {"num_experts": 1, "hidden_size": 32, "moe_intermediate_size": 32},
            {STACK: {"grid": "E4M3", "q256": 1024}})


def test_cached_packaging_never_calls_encoder(encoded, monkeypatch):
    exporter = _exporter()
    record, expected = _record(encoded)
    def forbidden(*args, **kwargs):
        raise AssertionError("cached input was re-encoded")
    monkeypatch.setattr(exporter, "encode_linear_planes", forbidden)
    accepted, packed = exporter.pack_cached_expert_unit(encoded[1], record, expected)
    members = parse_fused(packed)
    assert len(members) == 1
    assert members[0].blob == encoded[1]
    assert accepted.blob == encoded[1]


@pytest.mark.parametrize("historical,pinned", [(False, False), (True, False), (False, True)])
def test_export_consumes_complete_bundle_without_encoder(tmp_path, encoded, monkeypatch, historical, pinned):
    from safetensors import safe_open
    from safetensors.torch import save_file
    from tessera.serving_parts import source_identity

    api, exporter = _api(), _exporter()
    old_flags = []
    if historical:
        producer_root = tmp_path / "original"
        producer_root.mkdir()
        package, source_sha256 = _distinct_producer(producer_root)
        api = load_historical_producer(package, source_sha256)
        old_flags = ["--cached-producer-package", str(package),
                     "--cached-producer-source-sha256", source_sha256]
    src = tmp_path / "src"
    src.mkdir()
    tensors = {f"{STACK}.0.{role}.weight": encoded[0].clone() for role in ("w1", "w2", "w3")}
    save_file(tensors, str(src / "model.safetensors"))
    config = {"architectures": ["Lfm2MoeForCausalLM"],
              "hidden_size": DIM, "moe_intermediate_size": DIM, "num_experts": 1}
    (src / "config.json").write_text(json.dumps(config))
    choices = {STACK: {"grid": "E4M3", "q256": 1024}}
    projection = exporter.project_expert_plan({k: list(v.shape) for k, v in tensors.items()},
                                               config, choices)
    cache = tmp_path / "cache"
    cache.mkdir()
    records = {}
    originals = {}
    for index, unit in enumerate(projection["stacks"][STACK]["units"]):
        identity = exporter.cached_input_identity(api if historical else None,
            tensors[unit["source_tensor"]], unit["tensor"], unit, E4M3_GRID, 1024)
        filename = f"unit-{index}.tessera"
        blob = originals[unit["tensor"]] = with_unit_id(encoded[1], unit["tensor"])
        (cache / filename).write_bytes(blob)
        records[identity["unit"]] = ({"file": filename, "blob_bytes": len(blob),
            "blob_sha256": hashlib.sha256(blob).hexdigest(), "identity": identity}
            if historical else api.make_unit_record(blob, identity, filename=filename))
    manifest = {"schema": _api().CACHE_SCHEMA, "source": source_identity(src), "units": records}
    manifest_path = cache / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if pinned:
        old_flags.extend(["--cached-units-sha256", digest])
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(choices))
    def forbidden(*args, **kwargs):
        raise AssertionError("cached export attempted an encode")
    monkeypatch.setattr(exporter, "encode_linear_planes", forbidden)
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["export", str(src), str(out), "--plan-json", str(plan_path),
                                    "--cached-expert-units", str(manifest_path), "--device", "cpu",
                                    "--allow-unrouted", "--allow-unserveable", *old_flags])
    exporter.main()
    with safe_open(str(out / "model.safetensors"), framework="pt") as handle:
        for name in tensors:
            packed = bytes(handle.get_tensor(name.removesuffix(".weight") + ".wire").tolist())
            assert inline_unit(out, parse_fused(packed)[0]) == originals[name]
    receipt = json.loads((out / "tessera_serving_manifest.json").read_text())
    assert receipt["cached_expert_units"]["planned_units"] == 3
    assert receipt["cached_expert_units"]["manifest_raw_sha256"] == digest
    assert receipt["cached_expert_units"]["manifest_trust"] == ("pinned" if pinned else "unpinned")
    if historical:
        assert receipt["cached_expert_units"]["historical_producer"]["source_sha256"] == source_sha256
    assert len(receipt["modules"][STACK]["roles"]) == 3
    assert all(role["cached_blob_sha256"] for role in receipt["modules"][STACK]["roles"])


@pytest.mark.parametrize("partition", [False, True])
@pytest.mark.parametrize("include_experts", [False, True])
@pytest.mark.parametrize("omit_dense", [False, True])
def test_complete_cached_export_preserves_dense_and_expert_originals(
        tmp_path, encoded, monkeypatch, include_experts, omit_dense, partition):
    import sys
    from weakref import ref

    from safetensors import safe_open
    from safetensors.torch import save_file
    from tessera.serving_parts import source_identity

    api, exporter = _api(), _exporter()
    src, cache = tmp_path / "src", tmp_path / "cache"
    src.mkdir(); cache.mkdir()
    dense = {f"model.layers.0.feed_forward.{role}.weight": encoded[0].clone()
             for role in ("w1", "w3", "w2")}
    tensors = dict(dense)
    choices = {name: {"grid": "E4M3", "q256": 1024} for name in dense}
    config = {"architectures": ["Lfm2MoeForCausalLM"],
              "hidden_size": DIM, "moe_intermediate_size": DIM, "num_experts": 1}
    if include_experts:
        tensors.update({f"{STACK}.0.{role}.weight": encoded[0].clone()
                        for role in ("w1", "w3", "w2")})
        choices[STACK] = {"grid": "E4M3", "q256": 1024}
    save_file(tensors, str(src / "model.safetensors"))
    (src / "config.json").write_text(json.dumps(config))
    identities = [api.encoding_input_identity(weight, name, E4M3_GRID, 1024)
                  for name, weight in dense.items()]
    if include_experts:
        projection = exporter.project_expert_plan({k: list(v.shape) for k, v in tensors.items()},
                                                  config, {STACK: choices[STACK]})
        identities.extend(api.unit_input_identity(tensors[unit["source_tensor"]], unit,
                          E4M3_GRID, 1024) for unit in projection["stacks"][STACK]["units"])
    records = {}
    originals = []
    for index, identity in enumerate(identities):
        filename = f"unit-{index}.tessera"
        blob = with_unit_id(encoded[1], identity["unit"] + ".weight")
        originals.append(blob)
        (cache / filename).write_bytes(blob)
        records[identity["unit"]] = api.make_unit_record(blob, identity, filename=filename)
    if omit_dense:
        del records[next(iter(dense)).removesuffix(".weight")]
    manifest_path = cache / "manifest.json"
    manifest_path.write_text(json.dumps({"schema": api.CACHE_SCHEMA,
        "source": source_identity(src), "units": records}))
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(choices))
    def forbidden(*args, **kwargs):
        raise AssertionError("an original dense or expert wire was re-encoded")
    monkeypatch.setattr(exporter, "encode_linear_planes", forbidden)
    # This native fixture uses the same fusion partitioner.
    monkeypatch.setattr(exporter, "output_partitions",
                        lambda census, module: [DIM, DIM] if module.endswith('.w13') else [DIM])
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["export", str(src), str(out), "--plan-json", str(plan_path),
        "--cached-units", str(manifest_path), "--device", "cpu", "--allow-unrouted", "--allow-unserveable",
        # A one-part partition stamps a source-part block the bundle must prove
        # against its whole-checkpoint source (tessera#495).
        *(["--partition", "0/1", "--partition-runtime-image", "test/image@sha256:" + "b" * 64]
          if partition else [])])
    if omit_dense:
        with pytest.raises(ValueError, match="coverage"):
            exporter.main()
        assert not out.exists()
        return
    ordinary_reads = []
    parse = exporter.parse_unit_artifact

    def count_ordinary_reads(blob, device):
        if blob == encoded[1]:
            ordinary_reads.append(blob)
        return parse(blob, device)

    monkeypatch.setattr(exporter, "parse_unit_artifact", count_ordinary_reads)
    exporter.main()
    assert len(ordinary_reads) == 0
    with safe_open(str(out / "model.safetensors"), framework="pt") as handle:
        members = [unit for name in handle.keys() if name.endswith((".wire", ".wire_bytes"))
                   for unit in parse_fused(handle.get_tensor(name).numpy().tobytes())]
    assert len(members) == len(tensors)
    assert sorted(inline_unit(out, unit) for unit in members) == sorted(originals)
    receipt = json.loads((out / "tessera_serving_manifest.json").read_text())
    assert receipt["cached_units"]["planned_units"] == len(tensors)
    assert all(role["cached_blob_sha256"] for module in receipt["modules"].values()
               for role in module["roles"])

    if not include_experts and not partition:
        verify = api.verify_cached_unit
        handles = []

        def track(*args, **kwargs):
            accepted = verify(*args, **kwargs)
            handles.append(ref(accepted))
            return accepted

        def fail_decode(artifact, device):
            raise GrammarError("dense decode failure")

        monkeypatch.setattr(api, "verify_cached_unit", track)
        monkeypatch.setattr(api, "_parse_container_artifact", fail_decode)
        monkeypatch.setattr(sys, "argv", [*sys.argv[:2], str(tmp_path / "failed"), *sys.argv[3:]])
        with pytest.raises(GrammarError, match="dense decode failure") as failure:
            exporter.main()
        assert failure.value.__traceback__ is not None
        assert len(handles) == 1
        assert handles[0]() is None


def test_projection_packed_layout_is_explicit_and_serialized():
    exporter = _exporter()
    stack = "model.layers.2.mlp.experts"
    shapes = {stack + ".gate_up_proj": [2, 2 * DIM, DIM], stack + ".down_proj": [2, DIM, DIM]}
    config = {"num_experts": 2, "hidden_size": DIM, "moe_intermediate_size": DIM}
    with pytest.raises(SystemExit, match="source_layout"):
        exporter.project_expert_plan(shapes, config, {stack: {"grid": "E4M3", "q256": 1024}})
    result = exporter.project_expert_plan(shapes, config,
        {stack: {"grid": "E4M3", "q256": 1024, "source_layout": "out_first_chunked"}})
    units = result["stacks"][stack]["units"]
    assert [u["source_slice"]["selector"] for u in units] == ["first_half", "second_half", "whole"] * 2
    assert units[0]["source_tensor"] == stack + ".gate_up_proj"
    assert units[0]["tensor"].endswith(".0.gate_proj.weight")


def test_cache_manifest_rejects_duplicate_json_keys(tmp_path):
    api = _api()
    path = tmp_path / "bad.json"
    path.write_text('{"units": {"same": 1, "same": 2}}')
    with pytest.raises(ValueError, match="duplicate"):
        api.read_manifest(path)


@pytest.mark.parametrize("linked", ["file", "directory"])
def test_cache_manifest_refuses_symlinks(tmp_path, monkeypatch, linked):
    monkeypatch.chdir(tmp_path)
    Path("cache").mkdir()
    path = Path("cache/manifest.json")
    path.write_text("{}")
    Path("link").symlink_to(path if linked == "file" else path.parent)
    with pytest.raises(ValueError, match="regular file"):
        _api().read_manifest(Path("link" if linked == "file" else "link/manifest.json"))


def test_encoding_identity_is_shared_by_dense_and_projected_callers():
    api = _api()
    weight = torch.ones(DIM, DIM, dtype=torch.bfloat16)
    common = api.encoding_input_identity(weight, UNIT, E4M3_GRID, 1024)
    projected = api.unit_input_identity(weight, _projection(), E4M3_GRID, 1024)
    assert set(projected) - set(common) == {"projection"}
    assert {key: value for key, value in common.items() if key != "schema"} == {
        key: value for key, value in projected.items() if key not in {"schema", "projection"}}
    dense = api.encoding_input_identity(weight, "model.layers.0.self_attn.q_proj",
                                        E4M3_GRID, 1024)
    assert "projection" not in dense
    assert dense["source"] == common["source"]
    assert dense["unit"] != common["unit"]


def test_dense_resume_uses_same_record_and_wire_validation(encoded):
    api = _api()
    expected = api.encoding_input_identity(encoded[0], "model.layers.0.self_attn.q_proj",
                                           E4M3_GRID, 1024)
    blob = with_unit_id(encoded[1], expected["unit"] + ".weight")
    record = api.make_unit_record(blob, expected, filename="dense.tessera")
    accepted = api.verify_cached_unit(blob, record, expected)
    assert accepted.blob == blob
    changed = api.encoding_input_identity(encoded[0], "model.layers.0.self_attn.q_proj",
                                          E4M3_GRID, 1280)
    with pytest.raises(ValueError, match="recipe"):
        api.verify_cached_unit(blob, record, changed)


def test_cached_record_refuses_reach_disagreeing_with_profile(encoded):
    from dataclasses import replace
    from tessera.container import parse, serialize
    from tessera.manifest import ReachParams

    api = _api()
    _, expected = _record(encoded)
    artifact = parse(encoded[1])
    changed = replace(artifact.manifest, reach=ReachParams(window_seed=1))
    blob = serialize(changed, artifact.plane_region)
    with pytest.raises(ValueError, match="profile|reach"):
        api.make_unit_record(blob, expected, filename="changed-reach.tessera")


def test_cached_record_refuses_single_incomplete_terminal(encoded):
    from dataclasses import replace
    from fractions import Fraction
    import hashlib
    from tessera.container import parse, serialize
    from tessera.footprint import plane_region_bytes

    api = _api()
    record, expected = _record(encoded)
    artifact = parse(encoded[1])
    counts = list(artifact.terminal.plane_elements)
    last = max(index for index, count in enumerate(counts) if count)
    counts[last] = 0
    terminal = replace(artifact.terminal, plane_elements=tuple(counts))
    length = plane_region_bytes(artifact.manifest, terminal)
    prefix = artifact.plane_region[:length]
    digest = hashlib.sha256(prefix).digest()
    terminal = replace(terminal, exact_bytes=length,
                       exact_bpp=Fraction(8 * length, artifact.manifest.geometry.quantizable_params),
                       payload_digest=digest)
    manifest = replace(artifact.manifest, terminals=(terminal,), payload_digest=digest)
    blob = serialize(manifest, prefix)
    with pytest.raises(ValueError, match="complete|prefix"):
        api.make_unit_record(blob, expected, filename="prefix.tessera")
    record.update(blob_bytes=len(blob), blob_sha256=hashlib.sha256(blob).hexdigest())
    with pytest.raises(ValueError, match="complete|prefix"):
        api.verify_cached_unit(blob, record, expected)


@pytest.fixture(scope="module")
def calibrated_wires():
    """Real CPU wires fitted to distinct source/H pairs for every expert role.

    Wiring and byte-identity tests read these blobs; none judges refit quality, so
    ``scale_refit=1`` (one trellis pass and one refit under the H metric) replaces
    the default four. ``scale_refit=0`` is refused: the H extras carry a refit metric."""
    from tessera.export import wire_recipe

    provenance = dict(text_sha256="a" * 64, fit_ids_sha256="b" * 64,
                      fit_tokens=32, model="fixture", seqlen=32, source="fixture",
                      hessian_role="fit")
    result = []
    for index in range(6):
        weight = torch.randn(DIM, DIM, generator=torch.Generator().manual_seed(200 + index)).bfloat16()
        hessian = torch.diag(torch.linspace(1 + index, 2 + index, DIM))
        activation = ActivationSource({"fixture": hessian}, provenance)
        extra = activation.for_unit("fixture", DIM, "cpu",
                                    scale_plane=wire_recipe(E4M3_GRID, 1024).scale_plane)
        blob = encode_linear(weight.float(), grid=E4M3_GRID, q256=1024,
                             name="fixture", verify=False, scale_refit=1, **extra).blob
        result.append((weight, hessian, blob))
    return provenance, result


def _calibrated_packed_export(tmp_path, calibrated_wires, monkeypatch, layout, *, historical=False,
                              sigmas=(1.0, 1.0)):
    from safetensors.torch import save_file
    from tessera.serving_parts import source_identity

    api, exporter = _api(), _exporter()
    provenance, triples = calibrated_wires
    producer, producer_flags = None, []
    if historical:
        # Receipts written by a distinct, source-sealed producer package: the
        # export must derive every identity field under that producer.
        # A package name unique to this call: the historical namespace is
        # keyed by the package seal, which ``_distinct_producer`` derives from
        # the directory name, and one process may load several.
        original = tmp_path / ("original-" + hashlib.sha256(str(tmp_path).encode()).hexdigest()[:12])
        original.mkdir()
        package, source_sha256 = _distinct_producer(original)
        producer = load_historical_producer(package, source_sha256)
        producer_flags = ["--cached-producer-package", str(package),
                          "--cached-producer-source-sha256", source_sha256]
    stack = "model.language_model.layers.1.mlp.experts"
    roles = ("gate_proj", "up_proj", "down_proj")
    dense = {f"model.language_model.layers.0.mlp.{role}.weight": triples[i][0].clone()
             for i, role in enumerate(roles)}
    tensors = dict(dense)
    gate, up, down = [torch.stack([triples[3 * expert + role][0] for expert in range(2)])
                      for role in range(3)]
    if layout == "out_first_chunked":
        tensors[stack + ".gate_up_proj.weight"] = torch.cat((gate, up), dim=1)
        tensors[stack + ".down_proj.weight"] = down
    else:
        packed = torch.empty(2, DIM, 2 * DIM, dtype=gate.dtype)
        packed[:, :, 0::2] = gate.transpose(1, 2)
        packed[:, :, 1::2] = up.transpose(1, 2)
        tensors[stack + ".gate_up_proj"] = packed
        tensors[stack + ".down_proj"] = down.transpose(1, 2).contiguous()
    config = dict(architectures=["Glm5NextForConditionalGeneration"],
                  text_config=dict(hidden_size=DIM, moe_intermediate_size=DIM,
                                   num_hidden_layers=2, n_routed_experts=2))
    choices = {name: dict(grid="E4M3", q256=1024) for name in dense}
    choices[stack] = dict(grid="E4M3", q256=1024, source_layout=layout)
    src, cache = tmp_path / "src", tmp_path / "cache"
    src.mkdir(); cache.mkdir()
    save_file(tensors, str(src / "model.safetensors"))
    (src / "config.json").write_text(json.dumps(config))
    units = exporter.project_expert_plan({k: list(v.shape) for k, v in tensors.items()},
        config, {stack: choices[stack]})["stacks"][stack]["units"]
    logical = {name.removesuffix(".weight"): triples[i] for i, name in enumerate(dense)}
    logical.update({unit["tensor"].removesuffix(".weight"): triples[3 * unit["expert"] + roles.index(unit["projection"])]
                    for unit in units})
    hessians = {name: triple[1] for name, triple in logical.items()}
    handoff = build_reference(tmp_path / "capture", H=hessians, provenance=provenance, count=32, flat=True,
                             unit_file="unit-{index}.pt")[0]
    # Dense and routed receipts at their own sigma, each from its own source (tessera#3184).
    activation, routed = (ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE,
                                                        ldlq_sigma=sigma) for sigma in sigmas)
    identities = [exporter.cached_input_identity(producer, weight, name, None, E4M3_GRID, 1024,
                                                 activation=activation)
                  for name, weight in dense.items()]
    identities.extend(exporter.cached_input_identity(
        producer, exporter.packed_expert_weight(tensors[unit["source_tensor"]], unit),
        unit["tensor"], unit, E4M3_GRID, 1024, activation=routed) for unit in units)
    activation.hessians.close()
    routed.hessians.close()
    records = {}
    for index, identity in enumerate(identities):
        key = identity["unit"]
        weight, hessian, blob = logical[key]
        blob = with_unit_id(blob, key + ".weight")
        logical[key] = weight, hessian, blob
        filename = f"unit-{index}.tessera"
        (cache / filename).write_bytes(blob)
        records[identity["unit"]] = api.make_unit_record(blob, identity, filename=filename)
    manifest = dict(schema=api.CACHE_SCHEMA, source=source_identity(src), units=records)
    manifest_path, plan_path = cache / "manifest.json", tmp_path / "plan.json"
    manifest_path.write_text(json.dumps(manifest))
    plan_path.write_text(json.dumps(choices))
    def forbidden(*args, **kwargs):
        raise AssertionError("cached calibrated export invoked the encoder")
    monkeypatch.setattr(exporter, "encode_linear_planes", forbidden)
    monkeypatch.setattr(exporter, "output_partitions",
                        lambda census, module: [DIM, DIM] if module.endswith(".gate_up_proj") else [DIM])
    out = tmp_path / "out"
    argv = ["export", str(src), str(out), "--plan-json", str(plan_path),
            "--cached-units", str(manifest_path), "--hessian", str(handoff),
            "--device", "cpu", "--allow-unrouted", "--allow-unserveable",
            "--producer-authority", str(AUTHORITY_PATH), *producer_flags]
    monkeypatch.setattr("sys.argv", argv)
    return dict(exporter=exporter, argv=argv, src=src, out=out, manifest=manifest,
                manifest_path=manifest_path, hessians=hessians, handoff=handoff,
                provenance=provenance, logical=logical, units=units, tensors=tensors,
                producer=producer)


def _observe_h_consumption(monkeypatch):
    """Record every H the export reads through the reference owner.

    The cached expert intake digests units on a thread pool (tessera#498), so
    more than one H is legitimately live at once: a worker that has returned
    from ``__getitem__`` still holds its H in a local while it digests it,
    while another worker enters ``__getitem__`` for the next unit. The
    observer therefore records, at each read, how many previously returned Hs
    are still alive, and keeps the peak -- it never asserts in flight. Two
    former in-flight asserts were races, not properties of the export
    (tessera#521, tessera#552):

    - "no earlier H alive at any read" assumes serial intake; the pool owes at
      most one live H per worker, i.e. at most ``threads - 1`` earlier Hs
      alive at any read.
    - ``receipt()["live_payloads"] == 0`` after ``__getitem__`` returned: the
      counter is set under the owner's lock and this hook runs after that lock
      is released, so a concurrent worker's read in progress reads back 1.

    The deterministic checks live at the call sites: the recorded peak bounded
    by the export's own intake thread count, and zero live Hs (plus a
    quiescent owner counter) once the export has finished. The observer takes
    its own lock because pool threads append concurrently.
    """
    import threading
    import weakref
    from tessera.hessian_capture import ReferenceHessians

    original = ReferenceHessians.__getitem__
    lock = threading.Lock()
    owners, returned, consumed = [], [], []
    peak = [0]
    def observed(self, key):
        with lock:
            owners.append(self)
            alive = sum(ref() is not None for ref in returned)
            peak[0] = max(peak[0], alive)
        result = original(self, key)
        with lock:
            consumed.append(key)
            returned.append(weakref.ref(result))
        return result
    monkeypatch.setattr(ReferenceHessians, "__getitem__", observed)
    return consumed, returned, peak, owners


@pytest.mark.parametrize("identity_mode", ["digested", "committed"])
@pytest.mark.parametrize("layout", ["out_first_chunked", "in_first_interleaved"])
def test_calibrated_packed_cached_cli_preserves_originals(tmp_path, calibrated_wires, monkeypatch,
                                                          layout, identity_mode):
    from safetensors import safe_open

    case = _calibrated_packed_export(tmp_path, calibrated_wires, monkeypatch, layout)
    case["argv"].extend(["--cached-hessian-identity", identity_mode])
    consumed, returned, peak, owners = _observe_h_consumption(monkeypatch)
    case["exporter"].main()
    receipt = json.loads((case["out"] / "tessera_serving_manifest.json").read_text())
    established = receipt["cached_units"]["hessian_identity"]
    assert established["established"] == identity_mode
    threads = receipt["cached_units"]["intake"]["threads"]
    if identity_mode == "digested":
        # Every unit's H read and digested: the path before tessera#497.
        assert sorted(consumed) == sorted(case["logical"])
        assert established["witness"] is None and established["committed_units_served"] is None
        # The intake digests on ``threads`` workers holding at most one H
        # each, so at most ``threads - 1`` earlier Hs are alive at any read.
        # The bound is read from the export's own intake receipt, not restated
        # (tessera#521, tessera#552).
        assert peak[0] <= threads - 1, f"peak {peak[0]} live Hs on {threads} intake threads"
    else:
        # One witness H read; every unit's identity taken from the commitment.
        assert consumed == [established["witness"]["unit"]] and established["witness"]["agreed"]
        assert peak[0] == 0
        assert established["committed_units_served"] == len(case["logical"])
        assert established["reference"]["document_sha256"] == hashlib.sha256(
            case["handoff"].read_bytes()).hexdigest()
        assert established["reference"]["capture_sha256"] == receipt["activation_aware"]["hessian"]["capture_sha256"]
    assert all(ref() is None for ref in returned)
    assert owners and all(owner.receipt()["live_payloads"] == 0 for owner in owners)
    with safe_open(str(case["out"] / "model.safetensors"), framework="pt") as handle:
        members = [unit for name in handle.keys() if name.endswith((".wire", ".wire_bytes"))
                   for unit in parse_fused(handle.get_tensor(name).numpy().tobytes())]
        for unit in case["units"]:
            actual = inline_unit(case["out"], parse_fused(handle.get_tensor(unit["wire"]).numpy().tobytes())[0])
            assert actual == case["logical"][unit["tensor"].removesuffix(".weight")][2]
    from collections import Counter
    assert Counter(inline_unit(case["out"], unit) for unit in members) == Counter(v[2] for v in case["logical"].values())
    receipt = json.loads((case["out"] / "tessera_serving_manifest.json").read_text())
    assert receipt["cached_units"]["planned_units"] == 9
    assert all(role["cached_blob_sha256"] for module in receipt["modules"].values()
               for role in module["roles"])


def test_calibrated_cached_cli_accepts_exact_reference_collection_and_priced_binding(
        tmp_path, calibrated_wires, monkeypatch):
    """The public export path reuses both groups' priced bytes with two H owners."""
    from tessera.hessian_capture import capture_sha256_from_units
    from safetensors import safe_open

    case = _calibrated_packed_export(
        tmp_path, calibrated_wires, monkeypatch, "out_first_chunked")
    original = json.loads(case["handoff"].read_text())
    names = sorted(original["hessians"])
    groups = [names[:3], names[3:]]
    references = []
    for index, units in enumerate(groups):
        part = copy.deepcopy(original)
        part["hessians"] = {name: original["hessians"][name] for name in units}
        digest = capture_sha256_from_units(
            part["provenance"], {name: part["hessians"][name]["sha256"] for name in units})
        part["capture_sha256"] = digest
        part["rows"] = [{"units": units, "capture_sha256": digest}]
        path = tmp_path / f"part-{index}.references.json"
        path.write_text(json.dumps(part, sort_keys=True))
        references.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    collection = tmp_path / "both.collection.references.json"
    collection.write_text(json.dumps({
        "schema": "tessera.hessian_capture.collection.v1",
        "references": references,
        "units": names,
        "capture_sha256": original["capture_sha256"],
    }, sort_keys=True))
    source = ActivationSource.from_capture(collection, canonical_capture=CANONICAL_CAPTURE)
    priced = tmp_path / "priced-inputs.json"
    priced.write_text(json.dumps({"priced_inputs": {
        "schema": "tessera.priced_export_inputs.v2",
        "hessian_capture_sha256": source.capture_sha256(),
        "hessian_reference_binding": source.reference_binding(),
        "input_global_scales": {},
    }}, sort_keys=True))
    source.hessians.close()
    argv = case["argv"]
    argv[argv.index(str(case["handoff"]))] = str(collection)
    argv.extend(["--priced-inputs", str(priced), "--priced-inputs-sha256",
                 hashlib.sha256(priced.read_bytes()).hexdigest()])
    case["exporter"].main()
    receipt = json.loads((case["out"] / "tessera_serving_manifest.json").read_text())
    identity = receipt["cached_units"]["hessian_identity"]
    assert identity["established"] == "committed"
    assert len(identity["reference"]["binding"]["references"]) == 2
    assert sum(len(item["verified_units"]) for item in identity["reference"]["consumption"]["references"]) == 1
    assert identity["committed_units_served"] == len(case["logical"])
    with safe_open(str(case["out"] / "model.safetensors"), framework="pt") as handle:
        for unit in case["units"]:
            actual = inline_unit(case["out"], parse_fused(handle.get_tensor(unit["wire"]).numpy().tobytes())[0])
            assert actual == case["logical"][unit["tensor"].removesuffix(".weight")][2]


@pytest.mark.parametrize("problem, error", [
    ("missing_h", "Hessian key"), ("physical_h", "Hessian key"),
    ("changed_h", "calibration"), ("wrong_h_shape", "Hessian shape"),
    ("wrong_h_owner", "calibration"), ("missing_calibration", "calibration"),
    ("changed_settings", "calibration"), ("changed_provenance", "calibration"),
    ("changed_source", "source"), ("wrong_source_slice", "projection"),
    ("changed_blob", "sha256"), ("wrong_recipe", "recipe"),
    ("changed_reference_payload", "differs from its commitment"), ("wrong_expert", "projection"),
    ("missing_dense", "coverage"), ("missing_expert", "coverage"),
])
def test_calibrated_packed_cached_cli_refuses_mismatched_inputs(
        tmp_path, calibrated_wires, monkeypatch, problem, error):
    from safetensors.torch import save_file
    from tessera.serving_parts import source_identity

    case = _calibrated_packed_export(tmp_path, calibrated_wires, monkeypatch, "out_first_chunked")
    unit = case["units"][0]
    name = unit["tensor"].removesuffix(".weight")
    record = case["manifest"]["units"][name]
    if problem in {"missing_h", "physical_h", "changed_h", "wrong_h_shape", "wrong_h_owner", "changed_provenance"}:
        hessians, provenance = dict(case["hessians"]), dict(case["provenance"])
        if problem == "missing_h": del hessians[name]
        elif problem == "physical_h": hessians[unit["source_tensor"]] = hessians.pop(name)
        elif problem == "changed_h": hessians[name] = hessians[name] * 2
        elif problem == "wrong_h_shape": hessians[name] = torch.eye(16)
        elif problem == "wrong_h_owner":
            other = case["units"][1]["tensor"].removesuffix(".weight")
            hessians[name], hessians[other] = hessians[other], hessians[name]
        else: provenance["fit_ids_sha256"] = "c" * 64
        path = tmp_path / "changed.pt"
        torch.save(dict(H=hessians, provenance=provenance), path)
        case["argv"][case["argv"].index("--hessian") + 1] = str(path)
    elif problem == "missing_calibration":
        index = case["argv"].index("--hessian"); del case["argv"][index:index + 2]
    elif problem == "changed_settings": case["argv"].extend(["--refit-metric-trailing", "h^0.5"])
    elif problem == "changed_source":
        case["tensors"][unit["source_tensor"]][0, 0, 0] += 1
        save_file(case["tensors"], str(case["src"] / "model.safetensors"))
        # Refresh the outer source seal to exercise the actual slice-byte check.
        case["manifest"]["source"] = source_identity(case["src"])
    elif problem == "wrong_source_slice": record["identity"]["projection"]["source_slice"]["selector"] = "second_half"
    elif problem == "changed_blob":
        path = case["manifest_path"].parent / record["file"]
        raw = bytearray(path.read_bytes()); raw[-1] ^= 1; path.write_bytes(raw)
    elif problem == "changed_reference_payload":
        # The digested path reads every H payload and refuses the flipped
        # bit; the committed path consumes no unwitnessed payload by design
        # (test_committed_intake_consumes_only_the_witness_payload).
        case["argv"].extend(["--cached-hessian-identity", "digested"])
        canonical = json.loads((case["handoff"].parent / "capture_manifest.json").read_text())
        flip_stored(case["handoff"].parent / canonical["entries"][name]["path"])
    elif problem == "wrong_expert": record["identity"]["projection"]["source_slice"]["expert"] = 1
    elif problem == "wrong_recipe": record["identity"]["recipe"]["q256"] = 1280
    elif problem == "missing_dense": del case["manifest"]["units"][next(iter(case["logical"]))]
    elif problem == "missing_expert": del case["manifest"]["units"][name]
    case["manifest_path"].write_text(json.dumps(case["manifest"]))
    from tessera.errors import GrammarError
    exception = GrammarError if problem == "changed_reference_payload" else ValueError
    with pytest.raises(exception, match=error): case["exporter"].main()
    assert not (case["out"] / "tessera_serving_manifest.json").exists()


@pytest.mark.parametrize("cache_mode", ["uncached", "expert_only"])
def test_calibrated_packed_cli_requires_complete_cached_mode(tmp_path, calibrated_wires, monkeypatch, cache_mode):
    case = _calibrated_packed_export(tmp_path, calibrated_wires, monkeypatch, "out_first_chunked")
    index = case["argv"].index("--cached-units")
    if cache_mode == "uncached": del case["argv"][index:index + 2]
    else: case["argv"][index] = "--cached-expert-units"
    with pytest.raises(SystemExit, match="--hessian.*packed expert"): case["exporter"].main()
    assert not case["out"].exists()


def _identity_run(tmp_path, calibrated_wires, monkeypatch, label, flags, *, historical=False):
    """One calibrated cached export under ``flags``, with the H reads it made."""
    root = tmp_path / label
    root.mkdir()
    case = _calibrated_packed_export(root, calibrated_wires, monkeypatch, "out_first_chunked",
                                     historical=historical)
    case["argv"].extend(flags)
    consumed, _returned, peak, _owners = _observe_h_consumption(monkeypatch)
    case["exporter"].main()
    # Snapshots: a later run's observer wraps this one and keeps appending.
    case["consumed"] = list(consumed)
    case["h_peak_alive"] = peak[0]
    case["receipt"] = json.loads((case["out"] / "tessera_serving_manifest.json").read_text())
    return case


@pytest.mark.parametrize("historical", [False, True])
def test_committed_parallel_intake_is_byte_identical_to_digested_serial(
        tmp_path, calibrated_wires, monkeypatch, historical):
    """(a) Same bytes, same acceptance: threads and the H identity source change nothing written."""
    serial = _identity_run(tmp_path, calibrated_wires, monkeypatch, "serial",
                           ["--cached-hessian-identity", "digested", "--cached-intake-threads", "1"],
                           historical=historical)
    parallel = _identity_run(tmp_path, calibrated_wires, monkeypatch, "parallel",
                             ["--cached-hessian-identity", "committed", "--cached-intake-threads", "4"],
                             historical=historical)
    assert (serial["out"] / "model.safetensors").read_bytes() == (parallel["out"] / "model.safetensors").read_bytes()
    for key in ("modules", "totals", "plan", "default", "serving_gate"):
        assert serial["receipt"][key] == parallel["receipt"][key], key
    if historical:
        # Each run sealed its own distinct producer package, so the two cache
        # manifests differ in exactly that seal; the accepted bytes do not.
        for run in (serial, parallel):
            assert run["receipt"]["cached_units"]["historical_producer"]["source_sha256"] == \
                run["producer"].source_sha256
            assert all(record["identity"]["encoder_source_sha256"] == run["producer"].source_sha256
                       for record in run["manifest"]["units"].values())
    else:
        assert serial["receipt"]["cached_units"]["manifest_sha256"] == \
            parallel["receipt"]["cached_units"]["manifest_sha256"]
    # The serial digested run read every H; the parallel committed run read one.
    assert sorted(serial["consumed"]) == sorted(serial["logical"])
    # Pinned to one intake thread, every read saw zero earlier Hs alive: the
    # export drops each H before the next (tessera#552, option 1).
    assert serial["h_peak_alive"] == 0
    witness = parallel["receipt"]["cached_units"]["hessian_identity"]["witness"]
    assert parallel["consumed"] == [witness["unit"]] and witness["agreed"] is True
    intake = parallel["receipt"]["cached_units"]["intake"]
    assert intake["threads"] == 4 and intake["units"] == len(parallel["units"])
    assert 1 <= intake["peak_in_flight_units"] <= intake["window_units"]
    assert serial["receipt"]["cached_units"]["intake"]["threads"] == 1


_SIGMAS = ("--ldlq-sigma", "0.05", "--routed-ldlq-sigma")


@pytest.mark.parametrize("identity_mode", ["digested", "committed"])
@pytest.mark.parametrize("routed", ["1.0", "-1"])
def test_cached_units_take_dense_and_routed_units_at_their_own_sigma(
        tmp_path, calibrated_wires, monkeypatch, identity_mode, routed):
    """tessera#3184: one identity per sigma, so a committed witness never carries one to the other."""
    case = _calibrated_packed_export(tmp_path, calibrated_wires, monkeypatch, "out_first_chunked",
                                     sigmas=(0.05, float(routed)))
    case["argv"].extend([*_SIGMAS, routed, "--cached-hessian-identity", identity_mode])
    case["exporter"].main()
    receipt = json.loads((case["out"] / "tessera_serving_manifest.json").read_text())
    aware = receipt["activation_aware"]
    assert (aware["ldlq_sigma"], aware["routed_ldlq_sigma"]) == (0.05, 1.0 if routed == "1.0" else None)
    dense, experts = (receipt["cached_units"][key] for key in ("hessian_identity", "routed_hessian_identity"))
    assert dense["established"] == experts["established"] == identity_mode
    if identity_mode == "committed":
        assert ".experts." not in dense["witness"]["unit"] and ".experts." in experts["witness"]["unit"]


@pytest.mark.parametrize("identity_mode", ["digested", "committed"])
@pytest.mark.parametrize("sigmas, refused", [((1.0, 1.0), r"layers\.0\.mlp\.\w+: cached unit calibration"),
                                             ((0.05, 0.05), r"experts\.\d+\.\w+: cached unit calibration")],
                         ids=["dense_at_routed", "routed_at_dense"])
def test_cached_units_refuse_a_unit_cached_at_the_other_sigma(
        tmp_path, calibrated_wires, monkeypatch, identity_mode, sigmas, refused):
    case = _calibrated_packed_export(tmp_path, calibrated_wires, monkeypatch, "out_first_chunked", sigmas=sigmas)
    case["argv"].extend([*_SIGMAS, "1.0", "--cached-hessian-identity", identity_mode])
    with pytest.raises(ValueError, match=refused):
        case["exporter"].main()
    assert not (case["out"] / "tessera_serving_manifest.json").exists()


@pytest.mark.parametrize("cached_sigma", [1.0, 0.05])
def test_cached_expert_units_verify_experts_at_the_routed_sigma(tmp_path, encoded, monkeypatch, cached_sigma):
    """--cached-expert-units holds routed experts only, so its one identity takes the routed sigma."""
    from safetensors.torch import save_file
    from tessera.serving_parts import source_identity

    api, exporter = _api(), _exporter()
    src, cache = tmp_path / "src", tmp_path / "cache"
    src.mkdir()
    cache.mkdir()
    tensors = {f"{STACK}.0.{role}.weight": encoded[0].clone() for role in ("w1", "w2", "w3")}
    save_file(tensors, str(src / "model.safetensors"))
    config = {"architectures": ["Lfm2MoeForCausalLM"],
              "hidden_size": DIM, "moe_intermediate_size": DIM, "num_experts": 1}
    (src / "config.json").write_text(json.dumps(config))
    choices = {STACK: {"grid": "E4M3", "q256": 1024}}
    units = exporter.project_expert_plan({k: list(v.shape) for k, v in tensors.items()},
                                         config, choices)["stacks"][STACK]["units"]
    provenance = dict(text_sha256="a" * 64, fit_ids_sha256="b" * 64, fit_tokens=32, model="fixture",
                      seqlen=32, source="fixture", hessian_role="fit")
    handoff = build_reference(tmp_path / "capture", H={u["tensor"].removesuffix(".weight"): torch.eye(DIM)
                                                       for u in units},
                              provenance=provenance, count=32, flat=True, unit_file="unit-{index}.pt")[0]
    activation = ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE, ldlq_sigma=cached_sigma)
    records = {}
    for index, unit in enumerate(units):
        identity = exporter.cached_input_identity(None, tensors[unit["source_tensor"]], unit["tensor"], unit,
                                                  E4M3_GRID, 1024, activation=activation)
        blob = with_unit_id(encoded[1], unit["tensor"])
        (cache / f"unit-{index}.tessera").write_bytes(blob)
        records[identity["unit"]] = api.make_unit_record(blob, identity, filename=f"unit-{index}.tessera")
    activation.hessians.close()
    manifest_path, plan_path, out = cache / "manifest.json", tmp_path / "plan.json", tmp_path / "out"
    manifest_path.write_text(json.dumps({"schema": api.CACHE_SCHEMA, "source": source_identity(src), "units": records}))
    plan_path.write_text(json.dumps(choices))
    monkeypatch.setattr(exporter, "encode_linear_planes", lambda *a, **k: pytest.fail("cached export encoded"))
    monkeypatch.setattr("sys.argv", ["export", str(src), str(out), "--plan-json", str(plan_path),
                                     "--cached-expert-units", str(manifest_path), "--device", "cpu",
                                     "--allow-unrouted", "--allow-unserveable", "--hessian", str(handoff),
                                     "--producer-authority", str(AUTHORITY_PATH), *_SIGMAS, "1.0"])
    if cached_sigma != 1.0:
        with pytest.raises(ValueError, match=r"experts\.0\.w\d: cached unit calibration"):
            exporter.main()
        return
    exporter.main()
    receipt = json.loads((out / "tessera_serving_manifest.json").read_text())
    assert (receipt["activation_aware"]["ldlq_sigma"], receipt["activation_aware"]["routed_ldlq_sigma"]) == (0.05, 1.0)
    identity = receipt["cached_expert_units"]["hessian_identity"]
    assert identity["established"] == "committed" and identity["witness"]["agreed"]
    assert identity["witness"]["unit"] in records and "routed_hessian_identity" not in receipt["cached_expert_units"]


def test_a_routed_ldlq_sigma_without_a_hessian_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["export_serving.py", str(tmp_path), str(tmp_path / "o"),
                                     "--routed-ldlq-sigma", "1.0"])
    with pytest.raises(SystemExit):
        _exporter().main()
    assert "--routed-ldlq-sigma requires --hessian" in capsys.readouterr().err


@pytest.mark.parametrize("identity_mode", ["digested", "committed"])
def test_cached_units_refuse_a_boolean_sigma_for_a_float_one(tmp_path, calibrated_wires, monkeypatch, identity_mode):
    """Python equates true with 1.0; the receipt's JSON does not (tessera#3184 R1)."""
    case = _calibrated_packed_export(tmp_path, calibrated_wires, monkeypatch, "out_first_chunked")
    for record in case["manifest"]["units"].values():
        settings = record["identity"]["calibration"]["settings"]
        assert type(settings["ldlq_sigma"]) is float and settings["ldlq_sigma"] == 1.0
        settings["ldlq_sigma"] = True
    case["manifest_path"].write_text(json.dumps(case["manifest"]))
    case["argv"].extend(["--cached-hessian-identity", identity_mode])
    with pytest.raises(ValueError, match="cached unit calibration identity mismatch"):
        case["exporter"].main()
    assert not (case["out"] / "tessera_serving_manifest.json").exists()


def test_the_intake_workers_take_each_table_digest(tmp_path, calibrated_wires, monkeypatch):
    """The shard loop parses no accepted expert wire; only the primed unit runs on the caller's thread."""
    import threading

    exporter = _exporter()
    parse, on_main = exporter.parse_unit_metadata, []
    monkeypatch.setattr(exporter, "parse_unit_metadata", lambda *args, **kwargs: (
        on_main.append(threading.current_thread() is threading.main_thread()), parse(*args, **kwargs))[1])
    case = _identity_run(tmp_path, calibrated_wires, monkeypatch, "workers", ["--cached-intake-threads", "4"])
    assert len(on_main) == case["receipt"]["cached_units"]["intake"]["units"] > 1
    assert on_main.count(True) == 1


def test_committed_identity_equals_full_derivation_for_every_unit(tmp_path, calibrated_wires):
    """The deriver's committed form is the producer's own digested form, field for field."""
    from tessera.cached_unit import CachedUnitIdentity
    from tessera.errors import GrammarError

    provenance, triples = calibrated_wires
    exporter = _exporter()
    hessians = {f"unit{i}": triple[1] for i, triple in enumerate(triples)}
    handoff = build_reference(tmp_path / "capture", H=hessians, provenance=provenance, count=32, flat=True,
                             unit_file="unit-{index}.pt")[0]
    derive = lambda weight, unit_name, unit, grid, q256, *, activation: exporter.cached_input_identity(
        None, weight, unit_name, unit, grid, q256, activation=activation)
    digested = CachedUnitIdentity(derive, ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE), mode="digested")
    committed = CachedUnitIdentity(derive, ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE), mode="committed")
    assert (digested.established, committed.established) == ("digested", "committed")
    for i, (weight, _hessian, _blob) in enumerate(triples):
        assert committed(weight, f"unit{i}.weight", None, E4M3_GRID, 1024) == \
            digested(weight, f"unit{i}.weight", None, E4M3_GRID, 1024)
    assert digested.activation.hessians.receipt()["verified_units"] == sorted(hessians)
    assert committed.activation.hessians.receipt()["verified_units"] == ["unit0"]
    assert committed.record()["committed_units_served"] == len(triples)
    with pytest.raises(ValueError, match="no exact Hessian key"):
        committed(triples[0][0], "absent.weight", None, E4M3_GRID, 1024)
    with pytest.raises(ValueError, match="Hessian shape"):
        committed(torch.ones(32, 16, dtype=torch.bfloat16), "unit0.weight", None, E4M3_GRID, 1024)
    # A plain mapping has no commitments, whatever was asked; no activation, no calibration.
    plain = CachedUnitIdentity(derive, ActivationSource(hessians, provenance), mode="committed")
    assert plain.established == "digested" and plain.record()["reference"] is None
    none = CachedUnitIdentity(derive, None, mode="committed")
    assert none.established is None
    assert none(triples[0][0], "unit0.weight", None, E4M3_GRID, 1024)["calibration"] is None
    # The witness must agree or nothing is served from commitments.
    disagreeing = CachedUnitIdentity(derive, ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE), mode="committed")
    disagreeing._derive = lambda weight, unit_name, unit, grid, q256, *, activation: dict(
        derive(weight, unit_name, unit, grid, q256, activation=activation),
        **({"extra": True} if activation is not None else {}))
    with pytest.raises(GrammarError, match="committed Hessian identity disagrees"):
        disagreeing(triples[0][0], "unit0.weight", None, E4M3_GRID, 1024)
    assert disagreeing.record()["witness"] is None
    for deriver in (digested, committed, disagreeing):
        deriver.activation.hessians.close()


def test_cache_record_h_identity_disagreeing_with_commitment_refuses(tmp_path, calibrated_wires, monkeypatch):
    """(b) A receipt whose calibration.hessian is not the commitment refuses; the driver decides."""
    from tessera.hessian_capture import ReferenceHessians

    # Not the first task, so the witness derivation itself stays honest.
    tampered = case_unit = None
    for label in ("refuses", "driver_mutated"):
        root = tmp_path / label
        root.mkdir()
        case = _calibrated_packed_export(root, calibrated_wires, monkeypatch, "out_first_chunked")
        case_unit = case["units"][-1]["tensor"].removesuffix(".weight")
        record = case["manifest"]["units"][case_unit]
        record["identity"]["calibration"]["hessian"]["sha256"] = "0" * 64
        tampered = record["identity"]["calibration"]["hessian"]
        case["manifest_path"].write_text(json.dumps(case["manifest"]))
        if label == "refuses":
            with pytest.raises(ValueError, match="calibration"):
                case["exporter"].main()
            assert not (case["out"] / "tessera_serving_manifest.json").exists()
            continue
        # Mutate the DRIVER: a commitment that echoes the receipt makes the
        # check vacuous, and the export accepts -- proving the refusal above
        # is decided by ``ReferenceHessians.commitment``, not by the fixture.
        original = ReferenceHessians.commitment
        monkeypatch.setattr(ReferenceHessians, "commitment", lambda self, name:
                            dict(tampered) if name == case_unit else original(self, name))
        case["exporter"].main()
        receipt = json.loads((case["out"] / "tessera_serving_manifest.json").read_text())
        assert receipt["cached_units"]["hessian_identity"]["established"] == "committed"


@pytest.mark.parametrize("reseal", ["none", "capture_only", "capture_and_rows"])
def test_tampered_reference_commitment_refuses(tmp_path, calibrated_wires, monkeypatch, reseal):
    """(c) A commitment edited in the document refuses at load, or at the unit once resealed."""
    import tessera.hessian_capture as hessian_capture
    from tessera.errors import GrammarError
    from tessera.hessian_capture import capture_sha256_from_units

    case = _calibrated_packed_export(tmp_path, calibrated_wires, monkeypatch, "out_first_chunked")
    name = case["units"][-1]["tensor"].removesuffix(".weight")
    payload = json.loads(case["handoff"].read_text())
    payload["hessians"][name]["sha256"] = "0" * 64
    forged = capture_sha256_from_units(payload["provenance"],
                                       {n: v["sha256"] for n, v in payload["hessians"].items()})
    if reseal != "none":
        payload["capture_sha256"] = forged
    if reseal == "capture_and_rows":
        payload["rows"][0]["capture_sha256"] = forged
    case["handoff"].write_text(json.dumps(payload, sort_keys=True))
    if reseal == "none":
        with pytest.raises(GrammarError, match="disagree with the capture seal"):
            case["exporter"].main()
    elif reseal == "capture_only":
        with pytest.raises(GrammarError, match="row commitments disagree"):
            case["exporter"].main()
    else:
        # Fully resealed, the document loads; the receipt's H identity is
        # then not the (forged) commitment and the unit refuses.
        with pytest.raises(ValueError, match="calibration"):
            case["exporter"].main()
    assert not case["out"].exists() or not (case["out"] / "tessera_serving_manifest.json").exists()
    if reseal != "none":
        return
    # Mutate the DRIVER: a seal check that echoes the document lets the forged
    # commitment load -- so the load refusal above is that check's -- and the
    # unit still refuses against the receipt, the second line.
    monkeypatch.setattr(hessian_capture, "capture_sha256_from_units",
                        lambda provenance, units: payload["capture_sha256"])
    with pytest.raises(ValueError, match="calibration"):
        case["exporter"].main()


@pytest.mark.parametrize("flipped", ["witness", "other"])
def test_committed_intake_consumes_only_the_witness_payload(tmp_path, calibrated_wires, monkeypatch, flipped):
    """Committed intake reads one canonical payload; the rest are commitments, and the receipt says so."""
    from tessera.errors import GrammarError

    first = _identity_run(tmp_path, calibrated_wires, monkeypatch, "first", [])
    witness = first["receipt"]["cached_units"]["hessian_identity"]["witness"]["unit"]
    assert first["consumed"] == [witness]
    other = next(n for n in sorted(first["logical"]) if n != witness)
    root = tmp_path / "second"
    root.mkdir()
    case = _calibrated_packed_export(root, calibrated_wires, monkeypatch, "out_first_chunked")
    target = witness if flipped == "witness" else other
    canonical = json.loads((case["handoff"].parent / "capture_manifest.json").read_text())
    flip_stored(case["handoff"].parent / canonical["entries"][target]["path"])
    consumed, _returned, _peak, _owners = _observe_h_consumption(monkeypatch)
    if flipped == "witness":
        with pytest.raises(GrammarError, match="differs from its commitment"):
            case["exporter"].main()
        return
    case["exporter"].main()
    assert consumed == [witness]
    receipt = json.loads((case["out"] / "tessera_serving_manifest.json").read_text())
    established = receipt["cached_units"]["hessian_identity"]
    assert established["established"] == "committed"
    assert established["committed_units_served"] == len(case["logical"])
    assert (case["out"] / "model.safetensors").read_bytes() == (first["out"] / "model.safetensors").read_bytes()


def test_manifest_sha256_has_a_single_owner():
    """#708: the cached-unit manifest seal was spelled inline twice (:514,
    :534). Both spellings now go through one owner; the golden pins the
    value so the fold cannot move a digest."""
    from tessera.cached_unit import _manifest_sha256
    manifest = {"units": {}, "label": "golden"}
    assert _manifest_sha256(manifest) == (
        "be04b7ecfb4aa0d8888488aa9991dec23cf4edd79098778cfc870637a4afda2a")


def test_hessian_v1_seal_header_has_a_single_owner():
    """#708: export._seal and hessian_capture.capture_sha256_from_units
    spelled the v1 seal header byte-identically. One owner; goldens pin
    both the header and the full seal value (the full-seal golden passes
    before and after, proving the value never moves)."""
    from tessera.hessian_capture import capture_sha256_from_units, v1_seal_header
    identity = {"model": "golden", "seqlen": 128, "source": "fixture"}
    assert hashlib.sha256(v1_seal_header(identity)).hexdigest() == (
        "1b50c4d5d1dff0173ac81d413c2dbd89ffe9691e72dd0513024543323535b1b7")
    provenance = {"text_sha256": "0" * 64, "fit_tokens": 8,
                  "fit_ids_sha256": "1" * 64, "model": "golden",
                  "seqlen": 128, "source": "fixture"}
    assert capture_sha256_from_units(provenance, {"w": "ab" * 32}) == (
        "3e7fe0e4ca2c3d45fe7ffc386211dcf42127e673c5b13e1071e3f24f42e07a1f")


def test_a_weighted_dense_row_slice_requires_bounds_and_matches_slice():
    """tessera#2909: a row slice reads the parent's ``hout_diag`` key.

    - Without ``row_slice``, ``encode_dense_role`` refuses a split dense role by
      name (prevents silent reuse of a short vector under the parent key).
    - With ``row_slice=(offset, rows), parent_rows=total_rows``, a short vector
      under the parent key is STILL refused at every offset, a padded slice is
      refused, and a valid parent vector slices ``[offset:offset + rows]``
      bit-identically to standalone ``encode_linear_planes``.
    """
    from tessera.export import encode_linear_planes, served_recipe
    from tessera.serving.dense_ownership import Member

    export = _exporter()
    parent = "gdn.qkv.weight"
    weight = torch.randn(128, 128, generator=torch.Generator().manual_seed(2909)).bfloat16()
    provenance = {"text_sha256": "a" * 64, "fit_ids_sha256": "b" * 64, "fit_tokens": 32}
    hout_full = torch.cat([torch.linspace(1.0, 2.0, 64), torch.linspace(5.0, 10.0, 64)])
    eye = torch.eye(128)

    def source(vec):
        return ActivationSource({"gdn.qkv": eye}, provenance, ldlq_sigma=None,
                                hout_diags={"gdn.qkv": vec})

    plain_source = ActivationSource({"gdn.qkv": eye}, provenance, ldlq_sigma=None)

    # Calling encode_dense_role on a slice WITHOUT row_slice refuses fail-closed.
    for vec in (hout_full[:64], hout_full):
        for offset in (0, 64):
            with pytest.raises(GrammarError, match="dense row slice"):
                export.encode_dense_role(weight[offset:offset + 64], parent,
                                         f"{parent}[{offset}:{offset + 64}]", E4M3_GRID, 1024,
                                         activation=source(vec), device="cpu", verify=False)
    # tessera#2937: weighted dense row slices require explicit parent_rows and a matching slice name.
    with pytest.raises(GrammarError, match="requires parent_rows"):
        export.encode_dense_role(weight[:64], parent, f"{parent}[0:64]", E4M3_GRID, 1024,
                                 activation=source(hout_full[:64]), device="cpu", verify=False,
                                 row_slice=(0, 64))
    with pytest.raises(GrammarError, match="disagrees with"):
        export.encode_dense_role(weight[:64], parent, f"{parent}[64:128]", E4M3_GRID, 1024,
                                 activation=source(hout_full), device="cpu", verify=False,
                                 row_slice=(0, 64), parent_rows=128)
    with pytest.raises(GrammarError, match="disagrees with"):
        export.encode_dense_role(weight[:64], parent, parent, E4M3_GRID, 1024,
                                 activation=source(hout_full), device="cpu", verify=False,
                                 row_slice=(0, 64), parent_rows=128)
    # A short 64-row vector under a 128-row parent key is STILL refused at BOTH
    # offsets when parent_rows=128 is validated.
    for offset in (0, 64):
        with pytest.raises(GrammarError, match="differs from parent rows 128"):
            export.encode_dense_role(weight[offset:offset + 64], parent,
                                     f"{parent}[{offset}:{offset + 64}]", E4M3_GRID, 1024,
                                     activation=source(hout_full[:64]), device="cpu", verify=False,
                                     row_slice=(offset, 64), parent_rows=128)
    # A padded weighted dense slice is refused by name.
    with pytest.raises(GrammarError, match="padded"):
        export._dense_hout_slice(Member("q", parent, 0, 63, padding_rows=1), 128, source(hout_full))
    with pytest.raises(GrammarError, match="padded"):
        export.encode_dense_role(weight[:64], parent, f"{parent}[0:63]", E4M3_GRID, 1024,
                                 activation=source(hout_full), device="cpu", verify=False,
                                 row_slice=(0, 63), parent_rows=128)
    # Valid parent vector + explicit row_slice matches standalone encode bit-for-bit.
    recipe = served_recipe(E4M3_GRID, 1024)
    for offset in (0, 64):
        name = f"{parent}[{offset}:{offset + 64}]"
        sliced_w = weight[offset:offset + 64]
        sliced_out = export.encode_dense_role(
            sliced_w, parent, name, E4M3_GRID, 1024,
            activation=source(hout_full), device="cpu", verify=False,
            row_slice=(offset, 64), parent_rows=128)[0].blob
        direct_extra = plain_source.for_unit(parent, 128, "cpu", scale_plane=recipe.scale_plane)
        direct_out = encode_linear_planes(
            sliced_w.float().contiguous(), grid=E4M3_GRID, q256=1024, name=name,
            body=recipe.body, span=recipe.span, scale_plane=recipe.scale_plane,
            window_bits=recipe.window_bits, window_seed=recipe.window_seed,
            window_sigma=recipe.window_sigma, channel_sigma=recipe.channel_sigma,
            verify=False, row_weight=hout_full[offset:offset + 64], **direct_extra)[0].blob
        assert sliced_out == direct_out
    # The parent whole keeps its weight.
    export.encode_dense_role(weight, parent, parent, E4M3_GRID, 1024,
                             activation=source(hout_full), device="cpu", verify=False,
                             parent_rows=128)


def test_export_serving_cli_hout_diags_and_cached_units(tmp_path, calibrated_wires, monkeypatch, capsys):
    """tessera#2909: ``export_serving --hout-diags PATH`` loads per-unit
    safetensors row weights into ``ActivationSource`` so ``--cached-units``
    accepts matching weighted units and refuses missing or mismatched weights.
    Pre-fix (dfdd0f4c9): ``--hout-diags`` was an unrecognized CLI flag."""
    import sys
    from safetensors.torch import save_file

    exporter, api = _exporter(), _api()
    # Loader refusals: missing path, corrupt file, empty safetensors.
    with pytest.raises(GrammarError, match="does not exist"):
        exporter.load_hout_diags(tmp_path / "missing.safetensors")
    bad = tmp_path / "corrupt.safetensors"
    bad.write_bytes(b"not-safetensors")
    with pytest.raises(GrammarError, match="failed to read safetensors"):
        exporter.load_hout_diags(bad)
    empty = tmp_path / "empty.safetensors"
    save_file({}, str(empty))
    with pytest.raises(GrammarError, match="carries no tensors"):
        exporter.load_hout_diags(empty)

    # CLI refusal: --hout-diags without --hessian (positional <src> <out> reaches line 3240).
    hout_path = tmp_path / "hout.safetensors"
    save_file({"u": torch.tensor([1.0, 2.0])}, str(hout_path))
    monkeypatch.setattr(sys, "argv", [
        "export_serving.py", str(tmp_path), str(tmp_path / "o"),
        "--hout-diags", str(hout_path)])
    with pytest.raises(SystemExit):
        exporter.main()
    assert "--hout-diags requires --hessian" in capsys.readouterr().err

    # End-to-end cached-units round-trip with --hessian + --hout-diags.
    run_root = tmp_path / "run"
    run_root.mkdir()
    case = _calibrated_packed_export(run_root, calibrated_wires, monkeypatch, "out_first_chunked")
    hout_map = {k: torch.linspace(1.0, 2.0, v[0].shape[0], dtype=torch.float32)
                for k, v in case["logical"].items()}
    save_file(hout_map, str(hout_path))
    act_w = ActivationSource.from_capture(case["handoff"], canonical_capture=CANONICAL_CAPTURE,
                                          hout_diags=hout_map)
    try:
        for key, rec in case["manifest"]["units"].items():
            rec["identity"]["calibration"]["hout_diag"] = act_w.hout_identity(key)
        case["manifest_path"].write_text(json.dumps(case["manifest"]))
    finally:
        act_w.hessians.close()

    base_argv = list(sys.argv)

    def _argv_for(out_dir, *extra):
        return [*(str(out_dir) if a == str(case["out"]) else a for a in base_argv), *extra]

    # Without --hout-diags, every weighted cached unit is refused.
    monkeypatch.setattr(sys, "argv", _argv_for(run_root / "out_missing"))
    with pytest.raises(ValueError, match="calibration"):
        exporter.main()
    # With mismatched --hout-diags, refusal fires by calibration identity.
    wrong_path = tmp_path / "wrong_hout.safetensors"
    save_file({k: v.flip(0).contiguous() for k, v in hout_map.items()}, str(wrong_path))
    monkeypatch.setattr(sys, "argv", _argv_for(run_root / "out_wrong", "--hout-diags", str(wrong_path)))
    with pytest.raises(ValueError, match="calibration"):
        exporter.main()
    # With matching --hout-diags, every cached unit is accepted and manifest stamps hout_diag_sha256.
    out_ok = run_root / "out_ok"
    monkeypatch.setattr(sys, "argv", _argv_for(out_ok, "--hout-diags", str(hout_path)))
    exporter.main()
    manifest_out = json.loads((out_ok / "tessera_serving_manifest.json").read_text())
    assert manifest_out["activation_aware"]["hout_diag_sha256"]
    assert manifest_out["cached_units"]["hessian_identity"]["established"] == "committed"

    part = run_root / "part"
    monkeypatch.setattr(sys, "argv", _argv_for(part, "--hout-diags", str(hout_path),
        "--partition", "0/1", "--partition-runtime-image", "test/image@sha256:" + "a" * 64))
    exporter.main()
    options = json.loads((part / "tessera_serving_manifest.json").read_text())["export_partition"]["identity"]["options"]
    assert "hout_diags" not in options
    assert options["hout_diag_sha256"] == manifest_out["activation_aware"]["hout_diag_sha256"]

    # tessera#2937: committed mode must refuse a historical producer lacking row_slice support
    # after witnessing an unsliced unit first, matching digested mode -- including with the
    # original R3 callback (no extra flag) and a **kwargs forwarding callback.
    from types import SimpleNamespace
    first_key = next(iter(case["logical"]))
    first_w = case["logical"][first_key][0]
    def _legacy_dense_identity(weight, unit_name, grid, q256, *, activation=None):
        return api.encoding_input_identity(weight, unit_name, grid, q256, activation=activation)
    legacy_producer = SimpleNamespace(
        dense_identity=_legacy_dense_identity,
        input_identity=api.unit_input_identity,
        grid_for_name=lambda name: E4M3_GRID,
    )
    callbacks = (
        lambda weight, unit_name, unit, grid, q256, *, activation, row_slice=None, parent_rows=None:
            exporter.cached_input_identity(
                legacy_producer, weight, unit_name, unit, grid, q256,
                activation=activation, row_slice=row_slice, parent_rows=parent_rows),
        lambda *args, **kwargs: exporter.cached_input_identity(legacy_producer, *args, **kwargs),
    )
    act_hist = ActivationSource.from_capture(case["handoff"], canonical_capture=CANONICAL_CAPTURE,
                                             hout_diags=hout_map)
    try:
        half = first_w.shape[0] // 2
        for cb in callbacks:
            for mode in ("digested", "committed"):
                cid = api.CachedUnitIdentity(cb, act_hist, mode=mode)
                cid(first_w, first_key + ".weight", None, E4M3_GRID, 1024)
                with pytest.raises(ValueError, match="historical producer.*weighted dense row slices"):
                    cid(first_w[:half], first_key + ".weight", None, E4M3_GRID, 1024,
                        row_slice=(0, half), parent_rows=first_w.shape[0])
    finally:
        act_hist.hessians.close()
    # Unweighted historical dense slices stay allowed in both modes.
    act_unweighted = ActivationSource.from_capture(case["handoff"], canonical_capture=CANONICAL_CAPTURE)
    try:
        for mode in ("digested", "committed"):
            cid_u = api.CachedUnitIdentity(callbacks[0], act_unweighted, mode=mode)
            cid_u(first_w, first_key + ".weight", None, E4M3_GRID, 1024)
            got_u = cid_u(first_w[:half], first_key + ".weight", None, E4M3_GRID, 1024,
                          row_slice=(0, half), parent_rows=first_w.shape[0])
            assert got_u["source"]["shape"] == [half, first_w.shape[1]]
    finally:
        act_unweighted.hessians.close()


def test_cached_dense_slice_identity_rejects_substitutions(tmp_path):
    from tessera.serving.dense_ownership import Member

    export, cached_unit = _exporter(), _api()
    grid, rung = E4M3_GRID, 1024
    parent = "gdn.qkv.weight"
    weight = torch.randn(128, 128, generator=torch.Generator().manual_seed(2405)).bfloat16()
    part = Member("q", parent, 0, 64)
    key = parent + "[0:64]"
    capture = tmp_path / "fit.pt"
    torch.save({"H": {"gdn.qkv": torch.eye(128)}, "provenance": {
        "text_sha256": "a" * 64, "fit_ids_sha256": "b" * 64, "fit_tokens": 32}}, capture)
    activation = export.ActivationSource.from_capture(capture, ldlq_sigma=-1)
    inputs = cached_unit.encoding_input_identity(weight[:64], parent, grid, rung, activation=activation)
    identify = cached_unit.dense_role_input_identity
    identity = identify(inputs, part, 128, input_global_scale=None)
    assert identity["unit"] == key and "input_global_scale" not in identity
    assert identify(inputs, part, 64, input_global_scale=None) == inputs
    for tensor in (parent, "gdn.z.weight"):
        for offset in (0, 64):
            key_part = Member("role", tensor, offset, 64)
            assert cached_unit.dense_role_unit_key(key_part, 128) == f"{tensor}[{offset}:{offset + 64}]"
    with pytest.raises(ValueError, match="unpadded"):
        identify(inputs, Member("q", parent, 0, 65, padding_rows=1), 128, input_global_scale=None)
    blob = export.encode_dense_role(weight[:64], parent, key, grid, rung,
                                    activation=activation, device="cpu", verify=False)[0].blob
    record = cached_unit.make_unit_record(blob, identity, filename="q.wire")
    assert cached_unit.verify_cached_unit(blob, record, identity).blob == blob
    for path, value in [(("dense_slice", k), v) for k, v in (
            ("row_offset", 64), ("rows", 128), ("source_rows", 128), ("padding_rows", 1))] + [
            (("recipe", "grid"), "BF16"), (("recipe", "q256"), 896),
            (("source", "sha256"), "0" * 64), (("calibration", "hessian", "sha256"), "1" * 64)]:
        changed = copy.deepcopy(record)
        field = changed["identity"]
        for name in path[:-1]:
            field = field[name]
        field[path[-1]] = value
        with pytest.raises(ValueError, match=r"gdn\.qkv\.weight\[0:64\]"):
            cached_unit.verify_cached_unit(blob, changed, identity)
    other = export.encode_dense_role(weight[64:], parent, parent + "[64:128]", grid, rung,
                                     activation=activation, device="cpu", verify=False)[0].blob
    with pytest.raises(ValueError, match="wire unit_id"):
        cached_unit.verify_cached_unit(other, dict(record, blob_bytes=len(other),
                                       blob_sha256=hashlib.sha256(other).hexdigest()), identity)


def test_whole_dense_wire_must_match_planned_layer(encoded):
    api = _api()
    weight, blob = encoded
    name = "model.layers.0.feed_forward.w1.weight"
    identity = api.encoding_input_identity(-weight, name, E4M3_GRID, 1024)
    with pytest.raises(ValueError, match="wire unit_id"):
        api.make_unit_record(blob, identity, filename="wrong.tessera")
    record = api.make_unit_record(blob, api.encoding_input_identity(weight, TENSOR, E4M3_GRID, 1024),
                                  filename="wrong.tessera")
    with pytest.raises(ValueError, match="wire unit_id"):
        api.verify_cached_unit(blob, dict(record, identity=identity), identity)


def _legacy_inputs():
    class Legacy:
        grid_for_name = staticmethod(_api().grid_for_name)

        @staticmethod
        def dense_identity(weight, name, grid, q256, *, activation):
            return _api().encoding_input_identity(weight, name, grid, q256, activation=activation)

        input_identity = staticmethod(_api().unit_input_identity)

    return Legacy()


def test_supplied_source_is_validated_and_matches_historical_hash(monkeypatch):
    api, derive = _api(), _exporter().cached_input_identity
    w = torch.ones(DIM, DIM)
    args = w, TENSOR, None, E4M3_GRID, 1024
    legacy = _legacy_inputs()
    expected = derive(legacy, *args)
    source = expected["source"]
    assert derive(legacy, *args, source_identity=source) == expected
    with pytest.raises(ValueError, match="source_identity"):
        derive(legacy, *args, source_identity=dict(source, sha256="0" * 64))
    short = {key: source[key] for key in ("dtype", "shape", "sha256")}
    for bad in ([], {}, dict(short, extra=1), dict(source, algorithm="other"),
                dict(short, shape=None), dict(short, shape=[DIM, 1]), dict(short, shape=[DIM, float(DIM)]),
                dict(short, dtype="torch.int8"), dict(short, sha256=None), dict(short, sha256="A" * 64),
                dict(short, sha256="g" * 64), dict(short, sha256="0" * 63)):
        with pytest.raises(ValueError, match="source_identity"):
            derive(None, *args, source_identity=bad)
    projected = derive(None, w, TENSOR, _projection(), E4M3_GRID, 1024)
    monkeypatch.setattr(api.tensor_digest, "tensor_identity", lambda w: pytest.fail("rehashed weight"))
    assert derive(None, *args, source_identity=short) == expected
    for producer in (None, legacy):
        assert derive(producer, w, TENSOR, _projection(), E4M3_GRID, 1024, source_identity=source) == projected


def test_scale_identity_preserves_defaults_and_binds_gate_c(tmp_path):
    api, derive = _api(), _exporter().cached_input_identity
    grid = api.grid_for_name("E2M1x2")
    weight = torch.ones(DIM, DIM)
    args = weight, TENSOR, grid, 896
    base = api.encoding_input_identity(*args)
    assert base["recipe"] == dict(grid=grid.name, q256=896, **api.served_recipe(grid, 896).to_config())
    assert json.dumps(api.encoding_input_identity(*args, scale_refit=4)) == json.dumps(base)
    for projection in (None, _projection()):
        def identity(**kw):
            return derive(None, weight, TENSOR, projection, grid, 896, **kw)

        assert identity(scale_refit=4) == identity()
        for refits in range(4):
            result = identity(scale_refit=refits)
            assert result["recipe"].pop("scale_refit") == refits
            assert result == identity()
        assert identity(scale_group_k=32) == identity(scale_grid="ue4m3", scale_group_k=32)
        assert identity(scale_grid="po2") == identity(scale_grid="po2", scale_group_k=16)
        for bad in (dict(scale_refit=True), dict(scale_refit=-1), dict(scale_refit=4.),
                    dict(scale_group_k=16.), dict(scale_group_k=8), dict(scale_grid="")):
            with pytest.raises(ValueError, match="scale_"):
                identity(**bad)
    with pytest.raises(ValueError, match="scale_grid"):
        api.encoding_input_identity(weight, TENSOR, E4M3_GRID, 896, scale_grid="po2")
    with pytest.raises(ValueError, match="scale_group_k"):
        api.encoding_input_identity(weight[:, :-1], TENSOR, grid, 896, scale_group_k=32)
    legacy = _legacy_inputs()
    assert derive(legacy, weight, TENSOR, None, grid, 896, scale_refit=4) == base
    for override in (dict(scale_refit=3), dict(scale_grid="po2"), dict(scale_group_k=32)):
        with pytest.raises(ValueError, match="scale_"):
            derive(legacy, weight, TENSOR, None, grid, 896, **override)

    h = torch.eye(DIM)
    path = build_reference(tmp_path, H={"w1": h, "w3": h})[0]
    source = ActivationSource.from_capture(path, canonical_capture=CANONICAL_CAPTURE)
    with source.hessians:
        cached = api.CachedUnitIdentity(lambda *a, **kw: derive(None, *a, **kw), source)
        for name, refits in (("w1", 3), ("w3", 0)):
            options = dict(scale_refit=refits, scale_grid="po2", scale_group_k=32)
            assert cached(weight, name, None, grid, 896, **options) == api.encoding_input_identity(
                weight, name, grid, 896, activation=source, **options)


@pytest.mark.parametrize("k", [16, 32, 64, 128, 256])
@pytest.mark.parametrize("spelling", ["po2", "ue4m3"])
@pytest.mark.parametrize("refits", [0, 2, 4])
def test_cached_scale_grid_embedding(k, spelling, refits):
    from tessera import embedding_export as ee

    api = _api()
    weight = torch.randn(4, 256, generator=torch.Generator().manual_seed(3119))
    grid = api.grid_for_name("E2M1x2")
    opts = dict(grid=grid, q256=256, scale_refit=refits, scale_grid=spelling, scale_group_k=k)
    identity = api.encoding_input_identity(weight, ee.EMBEDDING_WEIGHT, **opts)
    wire = encode_linear(weight, name=ee.EMBEDDING_WEIGHT, **opts)
    observed = wire.observed_wire
    assert isinstance(observed, api.ObservedWire)
    record = api.make_unit_record(wire.blob, identity, filename="unit.wire", observed_wire=observed)
    accepted = api.verify_cached_unit(wire.blob, record, identity, observed_wire=observed)
    assert (accepted.manifest.geometry.half_weights, accepted.manifest.scale_grid) == (k, spelling)
    plan = ee.EmbeddingPlan(grid, 256, api.served_recipe(grid, 256), ee.STRUCTURE_EMBEDDING, None, "cuda")
    _, _, packed, twin = ee.pack_embedding(wire, plan, fit_tp=1, stock_twin=True)
    assert packed["resident_bytes_by_rank"] == [packed["resident_bytes_resident_mode"]]
    assert torch.equal(twin, ee.read_unit_artifact(accepted.blob).bfloat16())


@pytest.mark.parametrize("k, spelling", [(16, "ue4m3"), (32, "po2"), (64, "ue4m3"), (128, "po2"), (256, "ue4m3")])
def test_verify_cached_minor10_rechecks_wire_even_if_record_matches(k, spelling):
    api = _api()
    weight = torch.randn(4, max(k, 64), generator=torch.Generator().manual_seed(3119))
    opts = dict(grid=api.grid_for_name("E2M1x2"), q256=896, scale_refit=3,
                scale_grid=spelling, scale_group_k=k)
    identity = api.encoding_input_identity(weight, TENSOR, **opts)
    blob = encode_linear(weight, name=TENSOR, **opts).blob
    record = api.make_unit_record(blob, identity, filename="unit.tessera")
    accepted = api.verify_cached_unit(blob, record, identity)
    assert accepted.blob == blob
    assert accepted.manifest.geometry.half_weights == k and accepted.manifest.scale_grid == spelling
    default = api.encoding_input_identity(weight, TENSOR, **dict(opts, scale_refit=4))
    with pytest.raises(ValueError, match="recipe"):
        api.verify_cached_unit(blob, record, default)
    for change in (dict(scale_grid="ue4m3" if spelling == "po2" else "po2"),
                   dict(scale_group_k=16 if k != 16 else 32), dict(scale_grid=None, scale_group_k=None)):
        wrong = api.encoding_input_identity(weight, TENSOR, **{**opts, **change})
        with pytest.raises(ValueError, match="scale_"):
            api.verify_cached_unit(blob, dict(record, identity=wrong), wrong)


def test_verified_framing_hands_off_one_parse_and_digest(tmp_path, monkeypatch):
    from dataclasses import fields

    api, exporter = _api(), _exporter()
    w = torch.randn(16, 32, generator=torch.Generator().manual_seed(3119))
    opts = dict(grid=E4M3_GRID, q256=1024, scale_refit=0)
    identity = api.encoding_input_identity(w, "dense", **opts)
    plain = encode_linear(w, name="dense.weight", verify=False, **opts)
    assert plain.observed_wire is None
    assert api.ObservedWire is container.ObservedWire
    assert [f.name for f in fields(plain)] == ["name", "blob", "rows", "columns", "q256", "exact_bytes"]
    filename = "dense.tessera"
    record = api.make_unit_record(plain.blob, identity, filename=filename)
    accepted = api.verify_cached_unit(plain.blob, record, identity)
    tables = {}
    body = accepted.manifest.body
    stripped = exporter.stored_unit(plain.blob, body, tables)
    parsed, hashed = [], []
    parse, sha = container.parse, hashlib.sha256

    def read(blob):
        parsed.append(id(blob))
        return parse(blob)

    def digest(data=b""):
        if len(data) == len(plain.blob):
            hashed.append(id(data))
        return sha(data)

    for module in (api, container, unit_codec):
        monkeypatch.setattr(module, "parse", read)
    monkeypatch.setattr(hashlib, "sha256", digest)
    verified = encode_linear(w, name="dense.weight", **opts)
    assert verified == plain and plain.observed_wire is None
    blob, obs = verified.blob, verified.observed_wire
    assert obs.sha256 == record["blob_sha256"]
    assert api.make_unit_record(blob, identity, filename=filename, observed_wire=obs) == record
    actual = {}
    assert exporter.stored_unit(blob, body, actual, observed_wire=obs) == stripped
    assert actual == tables
    checked = api.verify_cached_unit(blob, record, identity, observed_wire=obs)
    assert checked == accepted
    object.__setattr__(checked.manifest.branch, "unit_id", "wrong")
    object.__setattr__(checked.manifest.terminals[0].exact_bpp, "_numerator", -1)
    assert api.verify_cached_unit(blob, record, identity, observed_wire=obs) == accepted
    with pytest.raises(ValueError, match="unit_id"):
        api.make_unit_record(blob, dict(identity, unit="wrong"), filename=filename, observed_wire=obs)
    assert parsed == hashed == [id(blob)]
    path = tmp_path / filename
    path.write_bytes(blob)
    disk = path.read_bytes()
    for other in (disk, bytearray(blob), blob[:-1]):
        with pytest.raises(ValueError, match="observed wire does not bind this bytes object"):
            api.make_unit_record(other, identity, filename=filename, observed_wire=obs)
        with pytest.raises(ValueError, match="observed wire does not bind this bytes object"):
            exporter.stored_unit(other, body, {}, observed_wire=obs)
    assert api.verify_cached_unit(disk, record, identity) == accepted
    assert parsed == hashed == [id(blob), id(disk)]


def test_window_source_binds_the_identity_only_where_it_moves_a_byte():
    """The table source is in the recipe block of a unit with a sigma, and only there (tessera#3178)."""
    api, derive = _api(), _exporter().cached_input_identity
    weight = torch.ones(DIM, DIM)
    e2m1x2 = api.grid_for_name("E2M1x2")
    eligible = ((E4M3_GRID, 1024, {}), (api.grid_for_name("BF16"), 1792, {}))
    ineligible = ((e2m1x2, 896, {}), (E4M3_GRID, 1024, {"scale_group_k": 32}))
    for projection in (None, _projection()):
        for grid, q256, options in eligible + ineligible:
            def identity(**kw):
                return derive(None, weight, TENSOR, projection, grid, q256, **options, **kw)

            base = identity()
            for default in (None, "gaussian"):
                assert json.dumps(identity(window_source=default)) == json.dumps(base)
            with pytest.raises(ValueError, match="window_source"):
                identity(window_source="cauchy")
            if (grid, q256, options) in eligible:
                for source in ("student_t5", "auto_student_t5", "laplace", "student_t:3"):
                    bound = identity(window_source=source)
                    assert bound["recipe"].pop("window_source") == source
                    assert bound == base
            else:
                assert identity(window_source="auto_student_t5") == base
                assert identity(window_source="auto:gaussian,student_t:3,laplace",
                                window_source_kurtosis_threshold=1) == base
                with pytest.raises(ValueError, match="sigma"):
                    identity(window_source="auto:student_t:3,laplace")
                with pytest.raises(ValueError, match="student_t5"):
                    identity(window_source="student_t5")

    class Swallowing:
        grid_for_name = staticmethod(api.grid_for_name)
        input_identity = staticmethod(api.unit_input_identity)

        @staticmethod
        def dense_identity(weight, name, grid, q256, *, activation, **ignored):
            return api.encoding_input_identity(weight, name, grid, q256, activation=activation)

    legacy, swallowing = _legacy_inputs(), Swallowing()
    for grid, q256, source in ((E4M3_GRID, 1024, "gaussian"), (e2m1x2, 896, "gaussian"),
                               (e2m1x2, 896, "auto_student_t5")):
        base = api.encoding_input_identity(weight, TENSOR, grid, q256)
        for producer in (legacy, swallowing):
            assert derive(producer, weight, TENSOR, None, grid, q256, window_source=source) == base
    for source in ("student_t5", "auto_student_t5"):
        with pytest.raises(ValueError, match="historical producer does not support window_source"):
            derive(legacy, weight, TENSOR, None, E4M3_GRID, 1024, window_source=source)
        with pytest.raises(ValueError, match="historical producer did not bind window_source"):
            derive(swallowing, weight, TENSOR, None, E4M3_GRID, 1024, window_source=source)


@pytest.mark.parametrize("grid, q256, options, student", [
    ("E4M3", 1024, {}, True), ("BF16", 1792, {}, True), ("E4M3", 1024, {"scale_group_k": 32}, False),
    ("E2M1x2", 896, {}, False), ("E2M1x2", 896, {"scale_grid": "po2"}, False)])
def test_every_served_window_recipe_is_held_to_its_identity_table(grid, q256, options, student):
    """The served WINDOW recipes' tables, restated in the verifier, are the encoder's (tessera#3178)."""
    api = _api()
    w = torch.randn(16, 64, generator=torch.Generator().manual_seed(3178))
    opts = dict(grid=api.grid_for_name(grid), q256=q256, scale_refit=0, **options)
    plain = api.encoding_input_identity(w, "dense", **opts)
    served = api.served_recipe(opts["grid"], q256, scale_group_k=options.get("scale_group_k"))
    wire_opts = dict(opts, body=served.body, span=served.span, scale_plane=served.scale_plane,
                     window_bits=served.window_bits, window_seed=served.window_seed,
                     window_sigma=served.window_sigma, channel_sigma=served.channel_sigma)
    if student:
        wire = encode_linear(w, name="dense.weight", window_source="student_t5", **wire_opts).blob
        # The pre-fix line: a Student-t wire was accepted under an identity that names no source.
        with pytest.raises(ValueError, match="from the recipe's window source"):
            api.make_unit_record(wire, plain, filename="unit.tessera")
        for source in ("student_t5", "auto_student_t5"):
            api.make_unit_record(wire, api.encoding_input_identity(w, "dense", window_source=source, **opts),
                                 filename="unit.tessera")
    else:
        assert api.encoding_input_identity(w, "dense", window_source="auto_student_t5", **opts) == plain
    api.make_unit_record(encode_linear(w, name="dense.weight", **wire_opts).blob, plain, filename="unit.tessera")


def test_a_cached_wire_inline_or_shared_carries_the_table_its_identity_names():
    """Each window source accepts exactly its tables, inline or in a sidecar (tessera#3178)."""
    api, exporter = _api(), _exporter()
    w = torch.randn(16, 32, generator=torch.Generator().manual_seed(3178))
    opts = dict(grid=E4M3_GRID, q256=1024, scale_refit=0)
    accepts = {"gaussian": {"gaussian"}, "student_t5": {"student_t5"}, "auto_student_t5": {"gaussian", "student_t5"},
               "auto:gaussian,student_t:3,laplace": {"gaussian", "student_t:3", "laplace"}}
    identities = {source: api.encoding_input_identity(w, "dense", window_source=source, **opts) for source in accepts}
    wires = {source: encode_linear(w, name="dense.weight", window_source=source, **opts).blob
             for source in set.union(*accepts.values(), {"student_t:7"})}
    tables = {}
    forms = [(source, blob) for source, blob in wires.items()]
    forms += [(source, exporter.stored_unit(blob, api.BodyKind.WINDOW, tables)) for source, blob in wires.items()]
    assert len(tables) == len(wires)
    for named, identity in identities.items():
        for table, blob in forms:
            if table in accepts[named]:
                record = api.make_unit_record(blob, identity, filename="unit.tessera")
                assert api.verify_cached_unit(blob, record, identity).blob == blob
                continue
            forged = {"file": "unit.tessera", "blob_sha256": hashlib.sha256(blob).hexdigest(),
                      "blob_bytes": len(blob), "identity": identity}
            for check in (lambda: api.make_unit_record(blob, identity, filename="unit.tessera"),
                          lambda: api.verify_cached_unit(blob, forged, identity)):
                with pytest.raises(ValueError, match="from the recipe's window source"):
                    check()
    # A unit cached under one source is not reused under another.
    for cached, requested in (("gaussian", "student_t5"), ("gaussian", "auto_student_t5"),
                              ("student_t5", "gaussian"), ("auto_student_t5", "student_t5")):
        blob = wires[cached if cached != "auto_student_t5" else "gaussian"]
        record = api.make_unit_record(blob, identities[cached], filename="unit.tessera")
        with pytest.raises(ValueError, match="recipe identity mismatch"):
            api.verify_cached_unit(blob, record, identities[requested])


def test_a_cached_wire_table_is_held_to_the_source_its_own_tag_names():
    """https://github.com/RobTand/tessera/issues/3178: the ALPHABET digest is pinned to the
    concrete source the wire names, not to any candidate of the requested policy.  Each
    forgery is self-consistent (its profile id is recomputed for its tag), so under
    ``auto_student_t5`` only the table check can refuse it, inline or shared."""
    from tessera.manifest import ReachParams
    from tessera.unit_artifact import encoder_profile_id

    api, exporter = _api(), _exporter()
    w = torch.randn(16, 32, generator=torch.Generator().manual_seed(3178))
    opts = dict(grid=E4M3_GRID, q256=1024, scale_refit=0)
    wires = {s: encode_linear(w, name="dense.weight", window_source=s, **opts).blob for s in ("gaussian", "student_t5")}

    def tagged(blob, source):
        art = container.parse(blob)
        m, tag = art.manifest, None if source == "gaussian" else source
        reach = m.reach or ReachParams()
        fields = (reach.window_seed, reach.window_sigma, reach.channel_sigma)
        record = ReachParams(*fields, window_source=tag)
        profile = encoder_profile_id(None, m.rates, E4M3_GRID, m.span, m.scale_plane.kind, m.body, m.window_bits,
                                     *fields, window_source=tag)
        return container.serialize(replace(m, reach=None if record == ReachParams() else record,
                                           encoder_profile_id=profile), bytes(art.plane_region))

    # Positive control: re-tagging an honest wire with its own source rebuilds its bytes.
    assert all(tagged(blob, source) == blob for source, blob in wires.items())
    forged = {"student_t5": tagged(wires["gaussian"], "student_t5"), "gaussian": tagged(wires["student_t5"], "gaussian")}
    tables = {}
    for tag, blob in forged.items():
        for form in (blob, exporter.stored_unit(blob, api.BodyKind.WINDOW, tables)):
            for source in ("gaussian", "student_t5", "auto_student_t5"):
                identity = api.encoding_input_identity(w, "dense", window_source=source, **opts)
                if tag == source:
                    api.make_unit_record(wires[tag], identity, filename="unit.tessera")
                which = "ALPHABET table" if source in (tag, "auto_student_t5") else "window_source"
                with pytest.raises(ValueError, match=f"wire {which} differs from the recipe's window source"):
                    api.make_unit_record(form, identity, filename="unit.tessera")


def test_window_source_threshold_binds_dense_and_projected_identity():
    api, derive = _api(), _exporter().cached_input_identity
    w, key = torch.ones(DIM, DIM), "window_source_kurtosis_threshold"
    for projection in (None, _projection()):
        def identity(t, source="auto:gaussian,student_t:5"):
            return derive(None, w, TENSOR, projection, E4M3_GRID, 1024, window_source=source,
                          window_source_kurtosis_threshold=t)

        default = identity(None)
        assert default == identity(0.5, "auto_student_t5") and key not in default["recipe"]
        for raw, canonical in ((-0.0, 0.0), (1, 1.0), (-2.5, -2.5)):
            bound = identity(raw)
            assert json.dumps(bound["recipe"].pop(key)) == json.dumps(canonical)
            assert bound == default
        for source in (None, "gaussian", "student_t:5", "laplace"):
            with pytest.raises(ValueError, match=key):
                identity(0.5, source)

    def dense_identity(weight, name, grid, q256, *, activation, window_source):
        return api.encoding_input_identity(weight, name, grid, q256, activation=activation, window_source=window_source)

    historical = _legacy_inputs()
    historical.dense_identity = dense_identity
    args = historical, w, TENSOR, None, E4M3_GRID, 1024
    for t in (None, 0.5):
        receipt = derive(*args, window_source="auto_student_t5", window_source_kurtosis_threshold=t)
        assert receipt["recipe"]["window_source"] == "auto_student_t5" and key not in receipt["recipe"]
    with pytest.raises(ValueError, match=f"historical producer does not support {key}"):
        derive(*args, window_source="auto_student_t5", window_source_kurtosis_threshold=1.0)


def test_window_source_wire_requires_canonical_json():
    api = _api()
    w = torch.ones(16, 32)
    opts = dict(grid=E4M3_GRID, q256=1024, scale_refit=0)
    blob = encode_linear(w, name="dense.weight", **opts).blob
    identity = api.encoding_input_identity(w, "dense", window_source="auto_student_t5",
                                           window_source_kurtosis_threshold=1, **opts)
    record = api.make_unit_record(blob, identity, filename="unit.tessera")
    key = "window_source_kurtosis_threshold"
    for change in ({key: 0.5}, {key: 1}, {key: -0.0}, {key: True}, {"window_source": "gaussian"},
                   {"window_source": "student_t:5"}, {"window_source": "auto:gaussian,student_t:5"}):
        forged = copy.deepcopy(record)
        forged["identity"]["recipe"].update(change)
        with pytest.raises(ValueError, match="recipe|kurtosis_threshold"):
            api.verify_cached_unit(blob, forged, forged["identity"])
