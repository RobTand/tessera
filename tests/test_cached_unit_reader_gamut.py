"""Reader admission is explicit; it never relaxes authenticated wire inputs."""
import copy
import hashlib
import json
import os
from pathlib import Path

import pytest

from tessera.cached_unit import CACHE_SCHEMA, CachedUnitBundle, verify_cached_unit
from cached_producer_support import _record, encoded  # noqa: F401 (shared fixture)
from rooted_cached_bundle_support import rooted
import reuse_authority_fixture as fixture
from reuse_authority_fixture import AUTHORITY


def bound(tmp_path, name, document):
    path = tmp_path / (name + '.json')
    path.write_text(json.dumps(document))
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def unproven(manifest):
    manifest['reuse_authority']['encoder_source_proofs'] = []
    manifest['encoder_adoptions']['expert']['encoder_source_proof'] = None


def load(manifest, tmp_path, mode='permissive'):
    return CachedUnitBundle(manifest, tmp_path, {'dense', 'expert'}, manifest['source'],
                            encoder_source_proof_mode=mode, authority=AUTHORITY)


@pytest.mark.parametrize('proof_state', ['absent', 'unlisted', 'wrong_pins', 'failed'])
def test_unproven_adoption_requires_explicit_mode_and_retains_warning(tmp_path, proof_state):
    manifest, _ = rooted(tmp_path)
    adoption = manifest['encoder_adoptions']['expert']
    if proof_state in ('absent', 'unlisted'):
        manifest['reuse_authority']['encoder_source_proofs'] = []
        if proof_state == 'absent':
            adoption['encoder_source_proof'] = None
    else:
        document = json.loads(Path(adoption['encoder_source_proof']['path']).read_text())
        if proof_state == 'wrong_pins':
            document['pins']['new']['encoder_source_sha256'] = '0' * 64
        else:
            document['ok'] = False
        proof = bound(tmp_path, 'altered-proof', document)
        manifest['reuse_authority']['encoder_source_proofs'] = [proof]
        adoption['encoder_source_proof'] = proof
    bundle = load(manifest, tmp_path)
    assert bundle.encoder_source_proof_mode == 'permissive'
    assert bundle.warnings == [{
        'schema': 'tessera.cached_unit_warning.v1',
        'code': 'encoder_source_proof_not_authorized', 'unit': 'expert',
        'reason': 'cached unit encoder source proof does not authorize this adoption',
        'proof_status': proof_state if proof_state in ('absent', 'unlisted') else 'not_authorizing',
        'encoder_source_proof': adoption['encoder_source_proof']}]
    for kwargs in ({}, {'encoder_source_proof_mode': 'strict'}):
        with pytest.raises(ValueError, match='proof does not authorize'):
            CachedUnitBundle(manifest, tmp_path, {'dense', 'expert'}, manifest['source'], **kwargs,
                             authority=AUTHORITY)


def test_composition_propagates_mode_and_warning_without_mutating_children(tmp_path):
    manifest, _ = rooted(tmp_path)
    unproven(manifest)
    original = copy.deepcopy(manifest)
    child = bound(tmp_path, 'child', manifest)
    composed = {'schema': 'tessera.cached_units.v3', 'source': manifest['source'],
                'children': [{'manifest': child, 'producer_package': None}]}
    bundle = load(composed, tmp_path)
    assert bundle.warnings == bundle.child_manifests[0]['warnings'] == load(manifest, tmp_path).warnings
    assert len(bundle.warnings) == 1
    assert manifest == original
    with pytest.raises(ValueError, match='proof does not authorize'):
        load(composed, tmp_path, 'strict')


@pytest.mark.parametrize('mode', ['', 'dev', None, True])
def test_unknown_proof_mode_refuses(tmp_path, mode):
    manifest, _ = rooted(tmp_path)
    with pytest.raises(ValueError, match='encoder_source_proof_mode'):
        load(manifest, tmp_path, mode)


@pytest.mark.parametrize('field', ['unit', 'source', 'calibration', 'encoder_fixture_id', 'projection'])
def test_permissive_adoption_still_refuses_identity_changes(tmp_path, field):
    manifest, _ = rooted(tmp_path)
    unproven(manifest)
    assert len(load(manifest, tmp_path).warnings) == 1
    manifest['encoder_adoptions']['expert']['reference_encoding_identity'][field] = {'changed': True}
    with pytest.raises(ValueError, match='identities differ|changed ' + field):
        load(manifest, tmp_path)


@pytest.mark.parametrize('authority', ['catalog_extension', 'candidate_overlay', 'encoder_source_proofs'])
def test_permissive_adoption_still_authenticates_bound_documents(tmp_path, authority):
    manifest, _ = rooted(tmp_path)
    assert load(manifest, tmp_path).warnings == []
    target = manifest['reuse_authority'][authority]
    if isinstance(target, list):
        target = target[0]
    Path(target['path']).write_text('{}')
    with pytest.raises(ValueError, match='SHA256 differs'):
        load(manifest, tmp_path)


@pytest.mark.parametrize('damage', ['bytes', 'digest', 'size', 'shape', 'projection', 'geometry'])
def test_permissive_adoption_never_relaxes_wire_verification(tmp_path, encoded, damage):
    manifest, roots = rooted(tmp_path)
    unproven(manifest)
    record, identity = _record(encoded)
    identity['unit'] = 'expert'
    identity['encoder_source_sha256'] = 'b' * 64
    record['identity'] = copy.deepcopy(identity)
    manifest['units']['expert'] = record
    adoption = manifest['encoder_adoptions']['expert']
    adoption['candidate_encoding_identity'] = record['identity']
    adoption['reference_encoding_identity'] = {**copy.deepcopy(identity), 'encoder_source_sha256': 'a' * 64}
    (roots['added'] / record['file']).write_bytes(encoded[1])
    bundle = load(manifest, tmp_path)
    blob, observed = bundle.read('expert')
    assert len(bundle.warnings) == 1
    assert verify_cached_unit(blob, observed, identity).blob == blob
    if damage == 'bytes':
        blob = blob[:-1] + bytes([blob[-1] ^ 1])
    elif damage == 'digest':
        observed['blob_sha256'] = '0' * 64
    elif damage == 'size':
        observed['blob_bytes'] += 1
    else:
        identity = copy.deepcopy(identity)
        if damage == 'shape':
            identity['source']['shape'] = [32]
        elif damage == 'projection':
            identity['projection']['rows'] = 64
        else:
            identity['source']['shape'] = [64, 32]
            identity['projection']['rows'] = 64
        observed['identity'] = identity
    with pytest.raises(ValueError, match='sha256|shape|geometry'):
        verify_cached_unit(blob, observed, identity)


def policy_fixture(tmp_path):
    manifest, _ = rooted(tmp_path)
    # Include a rung outside the policy to catch a hard-coded gamut roster.
    rates = [640, 768, 896, 1152]
    template = copy.deepcopy(manifest['units']['expert'])
    adoption = copy.deepcopy(manifest['encoder_adoptions']['expert'])
    manifest['units'].pop('expert')
    manifest['unit_roots'].pop('expert')
    manifest['encoder_adoptions'].pop('expert')
    for rate in rates:
        name = f'expert{rate}'
        record = copy.deepcopy(template)
        record['file'] = name + '.tessera'
        record['identity'].update(unit=name, recipe={'grid': 'E2M1x2', 'q256': rate})
        manifest['units'][name] = record
        manifest['unit_roots'][name] = 'added'
        entry = copy.deepcopy(adoption)
        entry['reference_pair'][0] = name
        entry['reference_encoding_identity']['unit'] = name
        entry['candidate_encoding_identity'] = record['identity']
        manifest['encoder_adoptions'][name] = entry
    names = set(manifest['encoder_adoptions'])
    chosen = [640, 768, 1152]
    policy = {'schema': fixture.SERVED_POLICY_SCHEMA, 'rates': chosen,
              'executed_grouping': {'groups': {'group': {'members': sorted(names), 'input_global_scale': 0.5}}}}
    manifest['served_activation_policy'] = bound(tmp_path, 'policy', policy)
    manifest['served_activations'] = {f'expert{rate}': {'group': 'group', 'input_global_scale': 0.5}
                                      for rate in chosen}
    return manifest, policy


def open_policy(manifest, tmp_path, **kwargs):
    return CachedUnitBundle(manifest, tmp_path, set(manifest['units']), manifest['source'],
                            authority=AUTHORITY, **kwargs)


# The policy's scope is the producer's to read (PrismaQuant's v1/v2 policy and
# its format grammar are in its adopter's tests); the bundle holds the
# selected served activations equal to what the authority derives.
def test_served_policy_scope_comes_from_the_authority(tmp_path):
    manifest, _ = policy_fixture(tmp_path)
    bundle = open_policy(manifest, tmp_path, encoder_source_proof_mode='strict')
    assert bundle.warnings == []
    assert bundle.served_activations == manifest['served_activations']
    scales = {name + '.input_global_scale': 0.5 for name in bundle.served_activations}
    bundle.require_served_scales(scales)
    with pytest.raises(ValueError, match='exported activation scale differs'):
        bundle.require_served_scales(dict.fromkeys(scales, 0.25))


@pytest.mark.parametrize('damage', ['missing', 'extra', 'scale', 'group', 'member', 'digest'])
def test_policy_coverage_and_values_remain_exact(tmp_path, damage):
    manifest, policy = policy_fixture(tmp_path)
    kwargs = {'encoder_source_proof_mode': 'permissive'}
    open_policy(manifest, tmp_path, **kwargs)
    if damage == 'missing':
        del manifest['served_activations']['expert640']
    elif damage == 'extra':
        manifest['served_activations']['expert896'] = {'group': 'group', 'input_global_scale': 0.5}
    elif damage in ('scale', 'group'):
        manifest['served_activations']['expert640'][{'scale': 'input_global_scale', 'group': 'group'}[damage]] = 99
    elif damage == 'member':
        policy['executed_grouping']['groups']['group']['members'].remove('expert640')
        manifest['served_activation_policy'] = bound(tmp_path, 'policy', policy)
    else:
        manifest['served_activation_policy']['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='served activations differ|absent from served activation policy|SHA256 differs'):
        open_policy(manifest, tmp_path, **kwargs)


@pytest.mark.parametrize('rates', [None, [], [768, 768], [896, 640]])
def test_authority_refusal_of_the_policy_refuses_the_bundle(tmp_path, rates):
    manifest, policy = policy_fixture(tmp_path)
    open_policy(manifest, tmp_path, encoder_source_proof_mode='strict')
    policy['rates'] = rates
    manifest['served_activation_policy'] = bound(tmp_path, 'policy', policy)
    with pytest.raises(ValueError, match='policy .*differs'):
        open_policy(manifest, tmp_path)


# --- a v1 cached-unit manifest may name each wire where it lies: no copy, link or unlink ---

SOURCE = {"sha256": "source"}


def record(key, path, blob=b""):
    return {"file": str(path), "blob_sha256": hashlib.sha256(blob).hexdigest(), "blob_bytes": len(blob),
            "identity": {"unit": key}}


def bundle(tmp_path, files, blobs=None):
    units = {key: record(key, path, (blobs or {}).get(key, b"")) for key, path in files.items()}
    directory = tmp_path / "bundle"
    directory.mkdir(exist_ok=True)
    return CachedUnitBundle({"schema": CACHE_SCHEMA, "source": SOURCE, "units": units},
                            directory, set(units), SOURCE)


def test_absolute_paths_read_the_producer_files_in_place(tmp_path):
    store = tmp_path / "producer"
    store.mkdir()
    wires = {key: store / f"{key}.tessera" for key in ("a", "b")}
    for key, path in wires.items():
        path.write_bytes(key.encode() * 3)
        os.chmod(path, 0o444)
    before = {key: path.stat() for key, path in wires.items()}
    cached = bundle(tmp_path, wires, {key: key.encode() * 3 for key in wires})
    for key, path in wires.items():
        blob, row = cached.read(key)
        after = path.stat()
        assert blob == key.encode() * 3 and row["file"] == str(path)
        assert (after.st_ino, after.st_nlink, after.st_ctime_ns) == (
            before[key].st_ino, 1, before[key].st_ctime_ns)


@pytest.mark.parametrize("spelling", ["{root}/x/../a.tessera", "/{root}/a.tessera", "{root}/./a.tessera",
                                      "{root}/a.tessera/", "producer/a.tessera", ""])
def test_unnormalized_spellings_refuse_at_construction(tmp_path, spelling):
    with pytest.raises(ValueError, match="local leaf or a normalized absolute path"):
        bundle(tmp_path, {"a": spelling.format(root=tmp_path)})


def test_two_spellings_of_one_file_are_one_file(tmp_path):
    (tmp_path / "bundle").mkdir()
    (tmp_path / "bundle" / "a.tessera").write_bytes(b"a")
    with pytest.raises(ValueError, match="duplicate cached unit filename"):
        bundle(tmp_path, {"a": "a.tessera", "b": tmp_path / "bundle" / "a.tessera"})


def test_rooted_bundles_keep_leaf_names(tmp_path):
    manifest, roots = rooted(tmp_path)
    manifest["units"]["expert"]["file"] = str(roots["added"] / "unit.tessera")
    with pytest.raises(ValueError, match="must be a local leaf: "):
        CachedUnitBundle(manifest, tmp_path, {"dense", "expert"}, manifest["source"], authority=AUTHORITY)


@pytest.mark.parametrize("kind", ["symlink", "symlinked_directory", "fifo", "directory"])
def test_reads_refuse_what_is_not_the_named_regular_file(tmp_path, kind):
    store = tmp_path / "producer"
    store.mkdir()
    (store / "real.tessera").write_bytes(b"wire")
    path = store / "a.tessera"
    if kind == "symlink":
        path.symlink_to(store / "real.tessera")
    elif kind == "symlinked_directory":
        (tmp_path / "alias").symlink_to(store)
        path = tmp_path / "alias" / "real.tessera"
    elif kind == "fifo":
        os.mkfifo(path)
    else:
        path.mkdir()
    cached = bundle(tmp_path, {"a": path})
    with pytest.raises(ValueError, match="escapes" if "symlink" in kind else "not a regular file"):
        cached.read("a")


def test_a_direct_record_still_binds_its_bytes(tmp_path):
    expected = {"unit": "a"}
    with pytest.raises(ValueError, match="blob size/sha256 mismatch"):
        verify_cached_unit(b"other", record("a", tmp_path / "a.tessera", b"wire"), expected)


def test_a_wire_whose_size_differs_from_its_record_refuses_before_it_is_read(tmp_path):
    path = tmp_path / "large.tessera"
    with path.open("wb") as wire:
        wire.truncate(64 << 20)
    with pytest.raises(ValueError, match="blob size/sha256 mismatch"):
        bundle(tmp_path, {"a": path}, {"a": b"wire"}).read("a")


# --- independent original cache cohorts share one checked source and plan ---


def _bound(path, value):
    path.write_text(json.dumps(value))
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def cohorts(tmp_path):
    body, roots = rooted(tmp_path)
    mtp = body["units"].pop("expert")
    del body["unit_roots"]["expert"]
    del body["wire_roots"]["added"]
    del body["producer_packages"]["b" * 64]
    body["encoder_adoptions"] = {}
    body["reuse_authority"]["encoder_source_proofs"] = []
    body["source"] = {"sha256": "same-whole-checkpoint"}
    original_mtp = {"schema": "tessera.cached_units.v1", "source": body["source"],
                    "units": {"expert": mtp}}
    child = [
        {"manifest": _bound(tmp_path / "body.json", body), "producer_package": None},
        {"manifest": _bound(roots["added"] / "manifest.json", original_mtp),
         "producer_package": {"path": str(tmp_path / "producer-b"), "sha256": "b" * 64}},
    ]
    return {"schema": "tessera.cached_units.v3", "source": body["source"],
            "children": child}, body, original_mtp


def test_independent_cohorts_require_composition(tmp_path):
    parent, body, mtp = cohorts(tmp_path)
    invalid_migration = copy.deepcopy(body)
    invalid_migration["units"].update(mtp["units"])
    invalid_migration["unit_roots"]["expert"] = "added"
    invalid_migration["wire_roots"]["added"] = str(tmp_path / "added")
    invalid_migration["producer_packages"]["b" * 64] = parent["children"][1]["producer_package"]
    with pytest.raises(ValueError, match="adoption coverage"):
        CachedUnitBundle(invalid_migration, tmp_path, {"dense", "expert"}, parent["source"], authority=AUTHORITY)

    bundle = CachedUnitBundle(parent, tmp_path, {"dense", "expert"}, parent["source"], authority=AUTHORITY)
    assert set(bundle.units) == {"dense", "expert"}
    assert set(bundle.producer_packages) == {"a" * 64, "b" * 64}
    for name in bundle.units:
        blob, record = bundle.read(name)
        assert blob == b"unchanged wire" and record["identity"]["unit"] == name
    assert [child["schema"] for child in bundle.child_manifests] == [
        "tessera.cached_units.v2", "tessera.cached_units.v1"]


def test_composition_preserves_source_part_proof(tmp_path):
    parent, body, mtp = cohorts(tmp_path)
    whole = {"config_sha256": "a" * 64, "auxiliary_sha256": "b" * 64,
             "files": {"shard-0": "c" * 64, "shard-1": "d" * 64},
             "tensors": {"dense.weight": "shard-0", "expert.weight": "shard-1"}}
    parent["source"] = body["source"] = mtp["source"] = whole
    parent["children"][0]["manifest"] = _bound(tmp_path / "body.json", body)
    parent["children"][1]["manifest"] = _bound(tmp_path / "added" / "manifest.json", mtp)
    part = {"schema": "tessera.source-part.v1", **whole,
            "files": {"shard-0": whole["files"]["shard-0"]}}
    assert set(CachedUnitBundle(parent, tmp_path, {"dense", "expert"}, part, authority=AUTHORITY).units) == {
        "dense", "expert"}
    part["files"]["shard-0"] = "e" * 64
    with pytest.raises(ValueError, match="source identity changed"):
        CachedUnitBundle(parent, tmp_path, {"dense", "expert"}, part, authority=AUTHORITY)


def test_parent_manifest_mutation_cannot_change_bound_provenance(tmp_path):
    parent, _, _ = cohorts(tmp_path)
    bundle = CachedUnitBundle(parent, tmp_path, {"dense", "expert"}, parent["source"], authority=AUTHORITY)
    original = copy.deepcopy(bundle.child_manifests)
    packages = copy.deepcopy(bundle.producer_packages)
    parent["children"][0]["manifest"]["sha256"] = "0" * 64
    parent["children"][1]["producer_package"]["path"] = "/untrusted"
    assert bundle.child_manifests == original
    assert bundle.producer_packages == packages


@pytest.mark.parametrize("change", ["missing", "overlap", "source", "tampered", "alias",
                                     "package", "unbound", "recursive", "adoption",
                                     "served_policy", "producer_conflict", "malformed_seal"])
def test_composition_refuses_bad_children(tmp_path, change):
    parent, body, mtp = cohorts(tmp_path)
    if change == "missing":
        parent["children"].pop()
    elif change == "overlap":
        mtp["units"]["dense"] = body["units"]["dense"]
        parent["children"][1]["manifest"] = _bound(tmp_path / "added" / "manifest.json", mtp)
    elif change == "source":
        mtp["source"] = {"sha256": "different"}
        parent["children"][1]["manifest"] = _bound(tmp_path / "added" / "manifest.json", mtp)
    elif change == "tampered":
        (tmp_path / "body.json").write_text("{}")
    elif change == "alias":
        parent["children"].append(copy.deepcopy(parent["children"][0]))
    elif change == "package":
        parent["children"][1]["producer_package"]["sha256"] = "a" * 64
    elif change == "unbound":
        parent["children"][1]["producer_package"] = None
    elif change == "recursive":
        mtp["schema"] = "tessera.cached_units.v3"
        parent["children"][1]["manifest"] = _bound(tmp_path / "added" / "manifest.json", mtp)
    elif change == "served_policy":
        body["served_activations"] = {"dense": {"group": "invented", "input_global_scale": 1.0}}
        parent["children"][0]["manifest"] = _bound(tmp_path / "body.json", body)
    elif change == "producer_conflict":
        mtp["units"]["expert"]["identity"]["encoder_source_sha256"] = "a" * 64
        parent["children"][1]["manifest"] = _bound(tmp_path / "added" / "manifest.json", mtp)
        parent["children"][1]["producer_package"]["sha256"] = "a" * 64
    elif change == "malformed_seal":
        mtp["units"]["expert"]["identity"]["encoder_source_sha256"] = "short"
        parent["children"][1]["manifest"] = _bound(tmp_path / "added" / "manifest.json", mtp)
        parent["children"][1]["producer_package"]["sha256"] = "short"
    else:
        body["encoder_adoptions"]["dense"] = {"invented": True}
        parent["children"][0]["manifest"] = _bound(tmp_path / "body.json", body)
    with pytest.raises(ValueError):
        CachedUnitBundle(parent, tmp_path, {"dense", "expert"}, parent["source"], authority=AUTHORITY)


def test_direct_blob_read_checks_the_digest_before_return(tmp_path):
    path = tmp_path / "original.tessera"
    path.write_bytes(b"good")
    cached = bundle(tmp_path, {"a": path}, {"a": b"good"})
    assert cached.read("a")[0] == b"good"
    path.write_bytes(b"swap")
    with pytest.raises(ValueError, match="original.tessera.*size/sha256"):
        cached.read("a")


@pytest.mark.parametrize("kind", ["symlink", "symlinked_directory", "fifo", "directory", "unnormalized"])
def test_bound_documents_refuse_nonregular_and_linked_paths(tmp_path, kind):
    manifest, _ = rooted(tmp_path)
    real = Path(manifest["reuse_authority"]["catalog_extension"]["path"])
    sha = manifest["reuse_authority"]["catalog_extension"]["sha256"]
    if kind == "symlink":
        bad = tmp_path / "link.json"
        bad.symlink_to(real)
        spelling = str(bad)
    elif kind == "symlinked_directory":
        store = tmp_path / "store"
        store.mkdir()
        target = store / "catalog_extension.json"
        target.write_bytes(real.read_bytes())
        alias = tmp_path / "alias"
        alias.symlink_to(store)
        spelling = str(alias / "catalog_extension.json")
    elif kind == "fifo":
        fifo = tmp_path / "doc.fifo"
        os.mkfifo(fifo)
        spelling = str(fifo)
    elif kind == "directory":
        folder = tmp_path / "doc-dir"
        folder.mkdir()
        spelling = str(folder)
    else:
        spelling = f"{tmp_path}/old/../{real.name}"
    manifest["reuse_authority"]["catalog_extension"] = {"path": spelling, "sha256": sha}
    with pytest.raises(ValueError, match="absolute regular file"):
        CachedUnitBundle(manifest, tmp_path, {"dense", "expert"}, manifest["source"], authority=AUTHORITY)


def test_composed_child_manifest_refuses_fifo(tmp_path):
    parent, _, _ = cohorts(tmp_path)
    fifo = tmp_path / "child.fifo"
    os.mkfifo(fifo)
    parent["children"][0]["manifest"] = {"path": str(fifo), "sha256": "0" * 64}
    with pytest.raises(ValueError, match="absolute regular file"):
        CachedUnitBundle(parent, tmp_path, {"dense", "expert"}, parent["source"], authority=AUTHORITY)
