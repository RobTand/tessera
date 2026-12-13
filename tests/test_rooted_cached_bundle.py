"""An explicitly bound mixed catalog retains original files and producers."""
import hashlib
import json

import pytest

from _serving_wire import inline_unit

from tessera.cached_unit import CachedUnitBundle
import reuse_authority_fixture as fixture
from reuse_authority_fixture import AUTHORITY
from rooted_cached_bundle_support import rooted


def test_roots_allow_same_leaf_without_copying_or_relabeling(tmp_path):
    manifest, roots = rooted(tmp_path)
    stats = {k: (p / 'unit.tessera').stat() for k, p in roots.items()}
    bundle = CachedUnitBundle(manifest, tmp_path, {'dense', 'expert'}, manifest['source'], authority=AUTHORITY)
    for name in manifest['units']:
        blob, record = bundle.read(name)
        assert blob == b'unchanged wire' and record == manifest['units'][name]
    for key, path in roots.items():
        after = (path / 'unit.tessera').stat()
        assert (after.st_ino, after.st_ctime_ns) == (stats[key].st_ino, stats[key].st_ctime_ns)


# The authority decides which producer documents a rooted bundle may bind; the
# bundle binds their bytes and hands each parsed document to it.  The schema
# roster is the producer's (PrismaQuant's lives in its adopter and schema tests).
@pytest.mark.parametrize('mode', ['strict', 'permissive'])
def test_rooted_authority_reads_the_documents_its_producer_vouches_for(tmp_path, mode):
    manifest, _ = rooted(tmp_path)
    bundle = CachedUnitBundle(manifest, tmp_path, {'dense', 'expert'}, manifest['source'],
                              encoder_source_proof_mode=mode, authority=AUTHORITY)
    assert bundle.encoder_source_proof_mode == mode and bundle.warnings == []
    for name in manifest['units']:
        assert bundle.read(name)[1] == manifest['units'][name]


@pytest.mark.parametrize('schema', ['fixture.catalog_extension.v2',
                                    fixture.CANDIDATE_OVERLAY_SCHEMA, None,
                                    [fixture.CATALOG_EXTENSION_SCHEMA]])
def test_rooted_authority_refusal_of_a_document_refuses_the_bundle(tmp_path, schema):
    manifest, _ = rooted(tmp_path, extension_schema=schema)
    with pytest.raises(ValueError, match='authority schema differs'):
        CachedUnitBundle(manifest, tmp_path, {'dense', 'expert'}, manifest['source'], authority=AUTHORITY)

@pytest.mark.parametrize('change', ['missing_root', 'extra_unit', 'aliased_roots', 'unbound_producer', 'missing_authority'])
def test_rooted_coverage_and_authority_are_closed(tmp_path, change):
    manifest, _ = rooted(tmp_path)
    if change == 'missing_root':
        del manifest['unit_roots']['expert']
    elif change == 'extra_unit':
        manifest['unit_roots']['foreign'] = 'old'
    elif change == 'aliased_roots':
        manifest['wire_roots']['added'] = manifest['wire_roots']['old']
    elif change == 'unbound_producer':
        del manifest['producer_packages']['b'*64]
    else:
        del manifest['reuse_authority']
    with pytest.raises(ValueError):
        CachedUnitBundle(manifest, tmp_path, {'dense', 'expert'}, manifest['source'], authority=AUTHORITY)


def test_root_and_wire_symlink_changes_refuse(tmp_path):
    manifest, roots = rooted(tmp_path)
    bundle = CachedUnitBundle(manifest, tmp_path, {'dense', 'expert'}, manifest['source'], authority=AUTHORITY)
    wire = roots['added'] / 'unit.tessera'
    wire.unlink()
    wire.symlink_to(roots['old'] / 'unit.tessera')
    with pytest.raises(ValueError, match='escapes'):
        bundle.read('expert')


@pytest.fixture(scope='module')
def mixed_producer_inputs(tmp_path_factory):
    import torch
    from safetensors.torch import save_file
    from tessera.alphabet import E4M3_GRID
    from tessera.export import encode_linear
    from tessera.historical_producer import load_historical_producer
    from tessera.serving_parts import source_identity
    from cached_producer_support import _distinct_producer
    from cached_producer_support import _exporter, STACK, DIM, with_unit_id

    exporter = _exporter()
    root = tmp_path_factory.mktemp('mixed-producer-inputs')
    source = root / 'checkpoint'; source.mkdir()
    sealed = {key: _distinct_producer(root / f'{root.name}-{key}') for key in ('old', 'added')}
    producers = {key: load_historical_producer(*package) for key, package in sealed.items()}
    packages = {seal: {'path': str(package), 'sha256': seal} for package, seal in sealed.values()}
    weight = torch.randn(DIM, DIM, generator=torch.Generator().manual_seed(74)).bfloat16()
    blob = encode_linear(weight.float(), grid=E4M3_GRID, q256=1024,
                         name='TESSERA_E4M3_K1_R1024', verify=False, scale_refit=0).blob
    dense = {f'model.layers.0.feed_forward.{role}.weight': weight for role in ('w1', 'w3', 'w2')}
    tensors = {**dense, **{f'{STACK}.0.{role}.weight': weight for role in ('w1', 'w3', 'w2')}}
    save_file({name: value.clone() for name, value in tensors.items()}, str(source / 'model.safetensors'))
    config = {'architectures': ['Lfm2MoeForCausalLM'], 'hidden_size': DIM,
              'moe_intermediate_size': DIM, 'num_experts': 1}
    (source / 'config.json').write_text(json.dumps(config))
    choices = {name: {'grid': 'E4M3', 'q256': 1024} for name in dense}
    choices[STACK] = {'grid': 'E4M3', 'q256': 1024}
    projected = exporter.project_expert_plan({k: list(v.shape) for k, v in tensors.items()},
                                             config, {STACK: choices[STACK]})
    units = [(name, None, 'old') for name in dense]
    units += [(unit['tensor'], unit, 'added') for unit in projected['stacks'][STACK]['units']]
    records, owners, adoptions, originals = {}, {}, {}, {}
    for index, (name, unit, owner) in enumerate(units):
        identity = exporter.cached_input_identity(producers[owner], weight, name, unit, E4M3_GRID, 1024)
        key = identity['unit']
        original = originals[key] = with_unit_id(blob, name)
        records[key] = {'file': f'unit-{index % 3}.tessera', 'blob_bytes': len(original),
                        'blob_sha256': hashlib.sha256(original).hexdigest(), 'identity': identity}
        owners[key] = owner
        if owner == 'added':
            reference = exporter.cached_input_identity(producers['old'], weight, name, unit, E4M3_GRID, 1024)
            adoptions[key] = {'schema': fixture.ADOPTION_SCHEMA,
                'reference_pair': [key, 'old-format'], 'reference_encoding_identity': reference,
                'candidate_encoding_identity': identity}
    old, new = (sealed[key][1] for key in ('old', 'added'))
    fixture_id = next(iter(records.values()))['identity']['encoder_fixture_id']
    manifest = {'schema': 'tessera.cached_units.v2', 'source': source_identity(source),
        'units': records, 'unit_roots': owners, 'producer_packages': packages,
        'served_activation_policy': None, 'served_activations': {}, 'encoder_adoptions': adoptions}
    return source, tuple(tensors), choices, originals, manifest, (old, new, fixture_id)


@pytest.mark.parametrize('composed', [False, True])
@pytest.mark.parametrize('proof_mode', ['strict', 'permissive'])
def test_actual_mixed_producers_export_complete_dense_and_expert_roster(
        tmp_path, monkeypatch, composed, proof_mode, mixed_producer_inputs):
    """Real historical factories and exporter consume both roots, never encode."""
    from safetensors import safe_open
    from tessera.fused import parse_fused
    from cached_producer_support import _exporter, DIM

    source, tensors, choices, originals, template, (old, new, fixture_id) = mixed_producer_inputs
    records, owners, packages = (template[k] for k in ('units', 'unit_roots', 'producer_packages'))
    roots = {key: tmp_path / key for key in ('old', 'added')}
    for root in roots.values(): root.mkdir()
    files = []
    for key, record in records.items():
        path = roots[owners[key]] / record['file']
        path.write_bytes(originals[key])
        files.append(path)
    def bound(name, value, root=tmp_path):
        path = root / (name + '.json'); path.write_text(json.dumps(value))
        files.append(path)
        return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    proof = bound('proof', {'schema': fixture.PROOF_SCHEMA, 'ok': True, 'encoder_fixture_id_equal': True,
        'pins': {'old': {'encoder_source_sha256': old}, 'new': {'encoder_source_sha256': new}},
        'fixture_id': {'ids': {'old': fixture_id, 'new': fixture_id}}}) if proof_mode == 'strict' else None
    adoptions = {k: {**a, 'encoder_source_proof': proof} for k, a in template['encoder_adoptions'].items()}
    authority = {'catalog_extension': bound('extension', {'schema': fixture.CATALOG_EXTENSION_SCHEMA}),
        'candidate_overlay': bound('overlay', {'schema': fixture.CANDIDATE_OVERLAY_SCHEMA}),
        'checkpoint_encoder_source_sha256': old, 'encoder_source_proofs': [proof] if proof else []}
    manifest = {**template, 'wire_roots': {key: str(path) for key, path in roots.items()},
                'reuse_authority': authority, 'encoder_adoptions': adoptions}
    if composed:
        # The expert cohort was independently priced and never had an old
        # checkpoint-encoder reference. Keep each original receipt unchanged.
        body = {**manifest, 'units': {k: v for k, v in records.items() if owners[k] == 'old'},
                'wire_roots': {'old': str(roots['old'])},
                'unit_roots': {k: v for k, v in owners.items() if v == 'old'},
                'producer_packages': {old: packages[old]},
                'reuse_authority': {**authority, 'encoder_source_proofs': []},
                'encoder_adoptions': {}}
        mtp = {'schema': 'tessera.cached_units.v1', 'source': manifest['source'],
               'units': {k: v for k, v in records.items() if owners[k] == 'added'}}
        manifest = {'schema': 'tessera.cached_units.v3', 'source': manifest['source'],
                    'children': [{'manifest': bound('body-child', body), 'producer_package': None},
                                 {'manifest': bound('mtp-child', mtp, roots['added']),
                                  'producer_package': packages[new]}]}
    manifest_path = tmp_path / 'manifest.json'; manifest_path.write_text(json.dumps(manifest))
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    plan_path = tmp_path / 'plan.json'; plan_path.write_text(json.dumps(choices))
    before = {p: (p.stat().st_ino, p.stat().st_ctime_ns) for p in files}
    def forbidden(*args, **kwargs): raise AssertionError('mixed cached export encoded a wire')
    exporter = _exporter()
    monkeypatch.setattr(exporter, 'encode_linear_planes', forbidden)
    monkeypatch.setattr(exporter, 'output_partitions', lambda census, module: [DIM, DIM] if module.endswith('.w13') else [DIM])
    out = tmp_path / 'out'
    digest_cache = tmp_path / 'source-digests'; digest_cache.mkdir()
    monkeypatch.setattr('sys.argv', ['export', str(source), str(out), '--plan-json', str(plan_path),
        '--cached-units', str(manifest_path), '--device', 'cpu', '--allow-unrouted', '--allow-unserveable',
        '--source-digest-cache', str(digest_cache), '--cached-encoder-source-proof-mode', proof_mode,
        '--producer-authority', str(fixture.PATH), '--cached-units-sha256', digest])
    exporter.main()
    with safe_open(str(out / 'model.safetensors'), framework='pt') as handle:
        actual = [inline_unit(out, member) for name in handle.keys() if name.endswith(('.wire', '.wire_bytes'))
                  for member in parse_fused(handle.get_tensor(name).numpy().tobytes())]
    assert len(actual) == len(tensors) == 6
    assert sorted(actual) == sorted(originals.values())
    assert all((p.stat().st_ino, p.stat().st_ctime_ns) == fence for p, fence in before.items())
    receipt = json.loads((out / 'tessera_serving_manifest.json').read_text())
    assert receipt['cached_units']['manifest_raw_sha256'] == digest
    assert receipt['cached_units']['manifest_trust'] == 'pinned'
    assert receipt['cached_units']['source_digest_receipt']['hashed_shards'] == 1
    assert receipt['cached_units']['source_digest_receipt']['cached_shards'] == 0
    assert receipt['cached_units']['planned_units'] == 6
    assert receipt['cached_units']['producer_packages'] == packages
    assert receipt['cached_units']['served_activations'] == {}
    assert receipt['cached_units']['encoder_source_proof_mode'] == proof_mode
    warnings = receipt['cached_units']['warnings']
    assert {warning['unit'] for warning in warnings} == (
        set(adoptions) if proof_mode == 'permissive' and not composed else set())
    if composed:
        assert [child['schema'] for child in receipt['cached_units']['cohorts']] == [
            'tessera.cached_units.v2', 'tessera.cached_units.v1']
        assert 'served_activation_policy' not in receipt['cached_units']
    else:
        assert receipt['cached_units']['served_activation_policy'] == manifest['served_activation_policy']


def test_added_a4_cannot_omit_served_activation_policy(tmp_path):
    manifest, _ = rooted(tmp_path)
    identity = manifest['units']['expert']['identity']
    identity['recipe'] = {'grid': 'E2M1x2', 'q256': 896}
    with pytest.raises(ValueError, match='bound policy'):
        CachedUnitBundle(manifest, tmp_path, {'dense', 'expert'}, manifest['source'], authority=AUTHORITY)


@pytest.mark.parametrize("composed", [False, True])
def test_embedding_adoption_checks_proof_without_activation_policy(tmp_path, composed):
    manifest, _ = rooted(tmp_path)
    key = "model.language_model.embed_tokens"
    for mapping in ("units", "unit_roots", "encoder_adoptions"):
        manifest[mapping][key] = manifest[mapping].pop("expert")
    candidate = manifest["units"][key]["identity"]
    candidate.update(unit=key, recipe={"grid": "E2M1x2", "q256": 896})
    adoption = manifest["encoder_adoptions"][key]
    adoption["reference_pair"][0] = key
    adoption["reference_encoding_identity"].update(unit=key, recipe=candidate["recipe"])

    def open_bundle():
        doc = manifest
        if composed:
            path = tmp_path / "child.json"
            path.write_text(json.dumps(manifest))
            doc = {"schema": "tessera.cached_units.v3", "source": manifest["source"], "children": [{
                "manifest": {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
                "producer_package": None}]}
        return CachedUnitBundle(doc, tmp_path, {"dense", key}, doc["source"], authority=AUTHORITY)

    assert open_bundle().read(key)[0] == b"unchanged wire"
    manifest["reuse_authority"]["encoder_source_proofs"] = []
    with pytest.raises(ValueError, match="proof does not authorize"):
        open_bundle()


@pytest.mark.parametrize("composed", [False, True])
def test_embedding_adoption_under_bound_activation_policy(tmp_path, composed):
    manifest, roots = rooted(tmp_path)
    key = "model.language_model.embed_tokens"
    (roots["added"] / "embed.tessera").write_bytes(b"unchanged embed")
    manifest["units"]["expert"]["identity"]["recipe"] = {"grid": "E2M1x2", "q256": 896}
    manifest["encoder_adoptions"]["expert"]["reference_encoding_identity"]["recipe"] = {
        "grid": "E2M1x2", "q256": 896}
    manifest["encoder_adoptions"]["expert"]["candidate_encoding_identity"] = manifest["units"]["expert"]["identity"]
    embed_identity = {**manifest["units"]["expert"]["identity"], "unit": key}
    manifest["units"][key] = {
        "file": "embed.tessera", "blob_bytes": 15,
        "blob_sha256": hashlib.sha256(b"unchanged embed").hexdigest(),
        "identity": embed_identity}
    manifest["unit_roots"][key] = "added"
    proof = manifest["reuse_authority"]["encoder_source_proofs"][0]
    manifest["encoder_adoptions"][key] = {
        "schema": fixture.ADOPTION_SCHEMA,
        "reference_pair": [key, "old-format"],
        "reference_encoding_identity": {**embed_identity, "encoder_source_sha256": "a" * 64},
        "candidate_encoding_identity": embed_identity,
        "encoder_source_proof": proof}

    def write_policy(members):
        policy_path = tmp_path / "served-policy.json"
        policy_doc = {
            "schema": fixture.SERVED_POLICY_SCHEMA,
            "rates": [896],
            "executed_grouping": {"groups": {"g0": {"members": members, "input_global_scale": 0.5}}}}
        policy_path.write_text(json.dumps(policy_doc))
        manifest["served_activation_policy"] = {
            "path": str(policy_path),
            "sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest()}

    write_policy(["expert"])
    manifest["served_activations"] = {"expert": {"group": "g0", "input_global_scale": 0.5}}

    def open_bundle():
        doc = manifest
        if composed:
            path = tmp_path / "child.json"
            path.write_text(json.dumps(manifest))
            doc = {"schema": "tessera.cached_units.v3", "source": manifest["source"], "children": [{
                "manifest": {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
                "producer_package": None}]}
        return CachedUnitBundle(doc, tmp_path, {"dense", "expert", key}, doc["source"], authority=AUTHORITY)

    bundle = open_bundle()
    assert bundle.read(key)[0] == b"unchanged embed"
    assert bundle.served_activations == {"expert": {"group": "g0", "input_global_scale": 0.5}}

    # Embedding adoption still requires its encoder-source proof.
    manifest["encoder_adoptions"][key]["encoder_source_proof"] = None
    with pytest.raises(ValueError, match="proof does not authorize"):
        open_bundle()
    manifest["encoder_adoptions"][key]["encoder_source_proof"] = proof

    # Even if policy and served_activations both include a scale for the embedding, refuse it.
    write_policy(["expert", key])
    manifest["served_activations"][key] = {"group": "g0", "input_global_scale": 0.5}
    with pytest.raises(ValueError, match="weight-only embedding cannot bind a served activation scale"):
        open_bundle()
