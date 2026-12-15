"""Shared committed Hessian reference documents and pytest fixture."""
import hashlib
import json

import pytest
import torch

from tessera.cached_unit import tensor_identity
from tessera.export import ActivationSource
from reuse_authority_fixture import CANONICAL_CAPTURE

SCHEMA = 'tessera.hessian_capture.references.v1'



POLICY = dict(schema='tessera.hessian_reference_load.v1',
              max_metadata_bytes=1024**2, max_file_bytes=1024**2,
              max_hessian_bytes=1024**2)

PROVENANCE = dict(text_sha256='a'*64, fit_ids_sha256='b'*64, fit_tokens=8, model='fixture',
                  seqlen=8, source='fixture', hessian_role='fit')



def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True))
    return hashlib.sha256(path.read_bytes()).hexdigest()



def build_reference(tmp_path, canonical_capture=CANONICAL_CAPTURE, H=None, *, unit_a=None, census_a=None,
                    provenance=PROVENANCE, count=8, flat=False, unit_file='{name}.pt'):
    """The one writer of a reference document for any {name: H}.

    ``unit_a`` replaces fields of unit ``a``; ``census_a`` replaces its census row only.
    ``flat`` writes the capture into ``tmp_path`` itself, not ``tmp_path/'capture'``.
    ``unit_file`` names each payload from ``name`` and ``index``.
    """
    schema, source = canonical_capture
    H = {'a': torch.eye(4)*3, 'b': torch.eye(4)*7} if H is None else H
    if (unit_a or census_a) and 'a' not in H:
        raise ValueError(f'unit_a and census_a change unit a, which is not in {sorted(H)}')
    shapes = {name: [h.shape[0], h.shape[0]] for name, h in H.items()}
    units = {name: dict(inputs=torch.ones(2, hessian.shape[0]), hessian=hessian,
                        name=name, source=source, count=count, max_abs=1.0)
             for name, hessian in H.items()}
    units.get('a', {}).update(unit_a or {})
    H = {name: unit['hessian'] for name, unit in units.items()}
    counts = {name: unit['count'] for name, unit in units.items()}
    rows = {name: dict(unit, **(census_a or {})) if name == 'a' else unit for name, unit in units.items()}
    root = tmp_path if flat else tmp_path/'capture'
    (root/'inputs').mkdir(parents=True)
    census = tmp_path/'census.json'
    census_sha = write_json(census, dict(unit_shapes=shapes,
        counts={n: row['count'] for n, row in rows.items()},
        max_abs={n: row['max_abs'] for n, row in rows.items()}))
    entries={}
    for index, (name, unit) in enumerate(units.items()):
        p=root/'inputs'/unit_file.format(name=name, index=index)
        torch.save(unit, p)
        entries[name]=dict(path=f'inputs/{p.name}',sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    canonical=root/'capture_manifest.json'
    manifest=dict(schema=schema,status='complete',
        identity=dict(schema=schema,
            census_sha256=census_sha,units=shapes,
            storage_source=source,max_act_rows=2,
            calibration={k:v for k,v in provenance.items() if k!='hessian_role'}),
        entries=entries)
    manifest_sha=write_json(canonical,manifest)
    digest=ActivationSource(H,provenance).capture_sha256()
    payload=dict(schema=SCHEMA,canonical_capture=dict(path=str(canonical),sha256=manifest_sha),
        census=dict(path=str(census),sha256=census_sha),provenance=dict(provenance),
        counts=counts,hessians={n:tensor_identity(v) for n,v in H.items()},
        capture_sha256=digest,rows=[dict(units=sorted(H),capture_sha256=digest)],
        load_policy=dict(POLICY))
    handoff=tmp_path/'hessian_capture.references.json';write_json(handoff,payload)
    return handoff,payload,H,canonical,manifest



def flip_stored(path, key='hessian'):
    """Flip one bit of the tensor ``key`` a canonical ``.pt`` stores; the size stays.

    A default reference load authenticates the H it returns against its
    commitment and does not hash the archive (tessera#3160), so a test that
    must see a changed payload refused changes H.
    """
    raw = bytearray(path.read_bytes())
    raw[raw.index(torch.load(path, weights_only=True)[key].numpy().tobytes())] ^= 1
    path.write_bytes(bytes(raw))



@pytest.fixture
def reference(tmp_path):
    return build_reference(tmp_path)
