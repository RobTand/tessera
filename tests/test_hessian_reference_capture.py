"""The public capture reader consumes committed canonical H one unit at a time."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from tessera.alphabet import E4M3_GRID
from tessera.cached_unit import CachedUnitIdentity, encoding_input_identity, tensor_identity
from tessera.export import ActivationSource
from tessera.errors import GrammarError
from tessera.compensate import regularize_hessian
from tessera import hessian_capture
from tessera.hessian_capture import capture_sha256_from_units
from tessera.manifest import ScalePlaneKind
from reuse_authority_fixture import CANONICAL_CAPTURE
from hessian_reference_support import POLICY, build_reference, reference, write_json


def test_public_reader_binds_commitments_without_loading_h_then_verifies_access(reference, monkeypatch):
    handoff,payload,H,_,_=reference
    original=torch.load;loads=[]
    def observed(path,*args,**kwargs):
        assert not str(path).endswith('.json'), 'reference JSON must not take the eager torch.load route'
        loads.append((str(path),dict(kwargs)))
        return original(path,*args,**kwargs)
    monkeypatch.setattr(torch,'load',observed)
    source=ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE)
    assert source.capture_sha256()==payload['capture_sha256']
    assert source.config_block()['hessian']['capture_sha256']==payload['capture_sha256']
    assert set(source.hessians)==set(H) and 'a' in source.hessians
    assert loads==[], 'metadata/config/key lookups must not read H payloads'
    actual=source.hessians['a']
    torch.testing.assert_close(actual,H['a'],rtol=0,atol=0)
    assert len(loads)==1 and loads[0][1]['mmap'] is True and loads[0][1]['weights_only'] is True
    assert source.hessians.receipt()['verified_units']==['a']
    assert source.hessians.receipt()['live_payloads']==0
    source.hessians.close()


@pytest.fixture
def zero_count(tmp_path):
    def capture(*, census_a=None, **unit_a):
        unit = dict(inputs=torch.empty(0, 4), hessian=torch.zeros(4, 4),
                    count=0, max_abs=0.0)
        unit.update(unit_a)
        return build_reference(tmp_path, unit_a=unit, census_a=census_a)
    return capture


@pytest.mark.parametrize('resident', [False, True], ids=['streaming', 'resident'])
def test_zero_count_expert_loads_and_regularizes(zero_count, resident):
    handoff, _, H, canonical, _ = zero_count()
    inputs = torch.load(canonical.parent/'inputs/a.pt', weights_only=True)['inputs']
    assert inputs.shape == (0, 4) and inputs.is_contiguous()
    assert inputs.storage_offset() == inputs.untyped_storage().nbytes() == 0
    source = ActivationSource.from_capture(
        handoff, canonical_capture=CANONICAL_CAPTURE, resident_hessians=H if resident else None,
        ldlq_sigma=0.25, ldlq_block=2,
        refit_objective_trailing={'channel': 'hessian', 'lut16': 'h^0.5'})
    with source.hessians as owner:
        actual = owner['a']
        assert (actual is H['a']) == resident
        assert torch.equal(actual, torch.zeros(4, 4))
        assert torch.equal(regularize_hessian(actual, count=owner.counts['a'], sigma_reg=0.25),
                           1.25 * torch.eye(4))
        channel = source.for_unit('a.weight', 4, scale_plane=ScalePlaneKind.CHANNEL)
        assert torch.equal(channel['refit_metric'], actual)
        kwargs = source.for_unit('a.weight', 4, scale_plane=ScalePlaneKind.LUT)
        assert torch.equal(kwargs['ldl'], torch.eye(4))
        assert torch.equal(kwargs['refit_metric'], torch.ones(4))
        assert torch.equal(kwargs['refit_metric_trailing'], torch.ones(4))


@pytest.fixture
def zero_count_commitments(zero_count):
    handoff, document, H, _, _ = zero_count()
    document['hessians']['a'] = tensor_identity(torch.eye(4))
    digest = capture_sha256_from_units(
        document['provenance'], {name: item['sha256'] for name, item in document['hessians'].items()})
    document['capture_sha256'] = document['rows'][0]['capture_sha256'] = digest
    forged = handoff.with_name('forged.references.json')
    write_json(forged, document)
    return handoff, forged, H


def test_cached_intake_refuses_nonzero_zero_count_commitment(zero_count_commitments):
    handoff, forged, H = zero_count_commitments
    weight = torch.ones(4, 4)

    def derive(weight, name, _unit, _grid, _rate, *, activation):
        name = ActivationSource.unit_name(name)
        identity = dict(unit=name, source=tensor_identity(weight))
        if activation is not None:
            identity['calibration'] = {'settings': {'ldlq_sigma': activation.ldlq_sigma},
                                       'hessian': tensor_identity(activation.hessians[name])}
        return identity

    for path in (handoff, forged):
        source = ActivationSource.from_capture(path, canonical_capture=CANONICAL_CAPTURE,
                                              resident_hessians=H)
        with source.hessians as owner:
            identity = CachedUnitIdentity(derive, source)
            witness = identity(weight, 'b.weight', None, E4M3_GRID, 1024)
            assert witness['calibration']['hessian'] == tensor_identity(H['b'])
            assert owner.receipt()['committed_units_served'] == ['b']
            if path == handoff:
                cached = identity(weight, 'a.weight', None, E4M3_GRID, 1024)
                assert cached['calibration']['hessian'] == tensor_identity(H['a'])
            else:
                with pytest.raises(GrammarError, match='a: zero-count Hessian commitment'):
                    identity(weight, 'a.weight', None, E4M3_GRID, 1024)
                assert owner.receipt()['committed_units_served'] == ['b']


def test_capture_seal_refuses_nonzero_zero_count_commitment(zero_count_commitments):
    handoff, forged, _ = zero_count_commitments
    source = ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE)
    with source.hessians:
        assert source.capture_sha256() == json.loads(handoff.read_text())['capture_sha256']
    source = ActivationSource.from_capture(forged, canonical_capture=CANONICAL_CAPTURE)
    with source.hessians, pytest.raises(GrammarError, match='a: zero-count Hessian commitment'):
        source.capture_sha256()


def test_reference_refuses_oversized_zero_count_width_before_hashing(zero_count, monkeypatch):
    handoff, document, _, canonical, manifest = zero_count()
    columns = (canonical.parent/'inputs/a.pt').stat().st_size + 1
    max_bytes = 4 * columns**2
    census_path = Path(document['census']['path'])
    census = json.loads(census_path.read_text())
    census['unit_shapes']['a'][1] = columns
    census_sha = write_json(census_path, census)
    document['census']['sha256'] = manifest['identity']['census_sha256'] = census_sha
    manifest['identity']['units'] = census['unit_shapes']
    document['canonical_capture']['sha256'] = write_json(canonical, manifest)
    document['hessians']['a']['shape'] = [columns, columns]
    document['load_policy'].update(max_file_bytes=max_bytes, max_hessian_bytes=max_bytes)
    write_json(handoff, document)
    monkeypatch.setattr(hessian_capture, 'zero_float32_square_digest',
                        lambda _: pytest.fail('oversized shape reached the zero hash'))
    with pytest.raises(GrammarError, match='a: zero-count Hessian width exceeds its canonical file size'):
        with hessian_capture.ReferenceHessians(handoff, canonical_capture=CANONICAL_CAPTURE) as owner:
            owner.commitment('a')


@pytest.mark.parametrize('H, expected_shapes, expected_weights', [
    pytest.param(torch.diag(torch.tensor([0.0, 1.0, 0.0, 3.0])),
                 [(4,)], [0.0, 1.0, 0.0, 3.0], id='nonzero-diagonal'),
    pytest.param(torch.zeros(4, 4), [(4,), (4, 4)], [1.0]*4, id='all-zero'),
    pytest.param(torch.eye(4).flip(0), [(4,), (4, 4)], [float('nan')]*4, id='off-diagonal'),
])
def test_diagonal_refit_checks_hessian_magnitude_once(H, expected_shapes, expected_weights):
    shapes = []

    class ObserveMagnitudeMask(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.bitwise_and.Scalar:
                shapes.append(tuple(args[0].shape))
            return func(*args, **(kwargs or {}))

    provenance = dict(text_sha256='a'*64, fit_ids_sha256='b'*64, fit_tokens=8)
    source = ActivationSource({'a': H}, provenance, ldlq_sigma=None,
                              refit_objective_trailing='h^0.5')
    with ObserveMagnitudeMask():
        kwargs = source.for_unit('a.weight', 4, scale_plane=ScalePlaneKind.LUT)
    assert shapes == expected_shapes
    expected = torch.tensor(expected_weights)
    torch.testing.assert_close(kwargs['refit_metric'], expected, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(kwargs['refit_metric_trailing'], expected.sqrt(),
                               rtol=0, atol=0, equal_nan=True)


def _run_denormal_probe(program, flush_denormal, *args):
    setup = """
import sys
sys.path.insert(0, sys.argv.pop(1))
import torch
flush_denormal = sys.argv.pop(1) == "True"
if not torch.set_flush_denormal(flush_denormal) and flush_denormal:
    sys.exit(77)
"""
    src = Path(__file__).resolve().parents[1] / 'src'
    child = subprocess.run([sys.executable, '-c', setup + program, str(src),
                            str(flush_denormal), *map(str, args)],
                           capture_output=True, text=True, timeout=60)
    if child.returncode == 77:
        pytest.skip("torch.set_flush_denormal(True) unsupported on this platform")
    assert child.returncode == 0, child.stdout + child.stderr


@pytest.mark.parametrize('flush_denormal', [False, True], ids=['preserve', 'flush'])
def test_diagonal_refit_preserves_subnormal_hessian(flush_denormal):
    _run_denormal_probe("""
from tessera.export import ActivationSource
from tessera.manifest import ScalePlaneKind

H = torch.diag(torch.tensor([1, 0, 0, 0], dtype=torch.int32)).view(torch.float32)
provenance = dict(text_sha256='a'*64, fit_ids_sha256='b'*64, fit_tokens=8)
source = ActivationSource({'a': H}, provenance, ldlq_sigma=None)
metric = source.for_unit('a.weight', 4, scale_plane=ScalePlaneKind.LUT)['refit_metric']
first = float('nan') if flush_denormal else float('inf')
expected = torch.tensor([first, float('nan'), float('nan'), float('nan')])
torch.testing.assert_close(metric, expected, rtol=0, atol=0, equal_nan=True)
""", flush_denormal)


def test_zero_count_refuses_subnormal_max_abs_with_flush_denormal(zero_count):
    value = struct.unpack('>d', struct.pack('>Q', 1))[0]
    handoff, *_ = zero_count(census_a={'max_abs': value})
    _run_denormal_probe("""
import struct
from tessera.errors import GrammarError
from tessera.hessian_capture import ReferenceHessians, _zero_max_abs

try:
    with ReferenceHessians(sys.argv[1], canonical_capture=tuple(sys.argv[2:])) as owner:
        raise AssertionError("zero-count census accepted a subnormal max_abs")
except GrammarError as error:
    assert "census max_abs" in str(error), error

value = struct.unpack('>d', struct.pack('>Q', 1))[0]
assert not _zero_max_abs(value), "zero check accepted a binary64 subnormal"
""", True, handoff, *CANONICAL_CAPTURE)


@pytest.mark.parametrize('field,match', [
    ('max_abs', 'canonical H source max_abs'),
    ('hessian', r'consumed Hessian must contain only \+0\.0 at zero count'),
])
def test_zero_count_reader_refuses_subnormal_payload_with_flush_denormal(zero_count, field, match):
    if field == 'max_abs':
        value = struct.unpack('>d', struct.pack('>Q', 1))[0]
        handoff, *_ = zero_count(max_abs=value, census_a={'max_abs': 0.0})
    else:
        H = torch.zeros(4, 4)
        H.view(torch.int32)[0, 0] = 1
        handoff, *_ = zero_count(hessian=H)
    _run_denormal_probe("""
import pytest
from tessera.errors import GrammarError
from tessera.hessian_capture import ReferenceHessians

with ReferenceHessians(sys.argv[1], canonical_capture=tuple(sys.argv[3:])) as owner:
    with pytest.raises(GrammarError, match=sys.argv[2]):
        owner['a']
""", True, handoff, match, *CANONICAL_CAPTURE)


@pytest.mark.parametrize('resident', [False, True], ids=['streaming', 'resident'])
@pytest.mark.parametrize('edit,match', [
    pytest.param({'count': -1}, 'counts/roster', id='negative-count'),
    pytest.param({'count': False}, 'counts/roster', id='false-count'),
    pytest.param({'count': True}, 'counts/roster', id='true-count'),
    pytest.param({'census_a': {'count': False}}, 'counts/roster', id='false-census-count'),
    pytest.param({'max_abs': 1.0}, 'max_abs', id='positive-max'),
    pytest.param({'max_abs': -1.0}, 'max_abs', id='negative-max'),
    pytest.param({'max_abs': float('nan')}, 'max_abs', id='nan-max'),
    pytest.param({'max_abs': float('inf')}, 'max_abs', id='inf-max'),
    pytest.param({'max_abs': float('inf'), 'census_a': {'max_abs': 0.0}}, 'max_abs', id='inf-payload-max'),
    pytest.param({'max_abs': 1.0, 'census_a': {'max_abs': 0.0}}, 'max_abs', id='payload-max'),
    pytest.param({'inputs': torch.zeros(1, 4)}, 'geometry', id='nonempty-inputs'),
    pytest.param({'inputs': torch.empty(0, 5)}, 'geometry', id='input-width'),
    pytest.param({'inputs': torch.empty(0, 4, dtype=torch.float64)}, 'precision', id='input-dtype'),
    pytest.param({'inputs': torch.ones(1, 4)[:0]}, 'storage', id='input-storage'),
    pytest.param({'hessian': torch.zeros(3, 3)}, 'geometry', id='hessian-shape'),
])
def test_zero_count_expert_refuses_invalid_capture(zero_count, resident, edit, match):
    handoff, _, H, _, _ = zero_count(**edit)
    with pytest.raises(GrammarError, match=match):
        source = ActivationSource.from_capture(
            handoff, canonical_capture=CANONICAL_CAPTURE, resident_hessians=H if resident else None)
        with source.hessians as owner:
            owner['a']


@pytest.mark.parametrize('resident', [False, True], ids=['streaming', 'resident'])
@pytest.mark.parametrize('value', [1.0, -0.0, float('nan'), float('inf')],
                         ids=['nonzero', 'negative-zero', 'nan', 'inf'])
def test_zero_count_expert_refuses_invalid_hessian(zero_count, resident, value):
    H = torch.zeros(4, 4)
    H[0, 0] = value
    handoff, _, hessians, _, _ = zero_count(hessian=H)
    source = ActivationSource.from_capture(
        handoff, canonical_capture=CANONICAL_CAPTURE, resident_hessians=hessians if resident else None)
    with source.hessians as owner, pytest.raises(GrammarError, match=r'Hessian.*zero count'):
        owner['a']


def test_zero_count_expert_refuses_mutated_resident_hessian(zero_count):
    handoff, _, H, _, _ = zero_count()
    source = ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE, resident_hessians=H)
    with source.hessians as owner:
        assert owner['a'] is H['a']
        H['a'][0, 0] = 1.0
        with pytest.raises(GrammarError, match=r'Hessian.*zero count'):
            owner['a']


@pytest.mark.parametrize('target', ['handoff', 'canonical', 'census'])
def test_metadata_replacement_invalidates_held_owner(reference, target):
    handoff,payload,_,canonical,_=reference
    source=ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE)
    path={'handoff':handoff,'canonical':canonical,'census':Path(payload['census']['path'])}[target]
    replacement=path.with_suffix('.new');replacement.write_bytes(path.read_bytes());replacement.replace(path)
    with pytest.raises(GrammarError, match='changed or was replaced'):
        source.capture_sha256()
    source.hessians.close()


@pytest.mark.parametrize('mode', ['bytes', 'missing', 'oversize'])
def test_each_consumption_reauthenticates_source(reference, mode):
    handoff,payload,H,canonical,_=reference
    source=ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE)
    torch.testing.assert_close(source.hessians['a'],H['a'])
    path=canonical.parent/'inputs/a.pt'
    if mode=='missing': path.unlink()
    elif mode=='oversize': path.write_bytes(b'x'*(POLICY['max_file_bytes']+1))
    else:
        raw=bytearray(path.read_bytes());raw[-1]^=1;path.write_bytes(raw)
    with pytest.raises((GrammarError,OSError)):
        source.hessians['a']
    assert source.hessians.receipt()['loaded_entries']==1
    assert source.hessians.receipt()['live_payloads']==0
    source.hessians.close()


@pytest.mark.parametrize('edit', [
    lambda p:p.update(capture_sha256='0'*64),
    lambda p:p['rows'][0].update(capture_sha256='0'*64),
    lambda p:p['rows'][0].update(units=['a']),
    lambda p:p['hessians'].pop('b'),
    lambda p:p['load_policy'].update(max_hessian_bytes=16),
    lambda p:p['load_policy'].update(max_metadata_bytes=16),
    lambda p:p['counts'].update(a=9),
    lambda p:p['canonical_capture'].update(sha256='0'*64),
    lambda p:p['census'].update(sha256='0'*64),
])
def test_forged_commitments_or_bounds_refuse_without_tensor_load(reference,monkeypatch,edit):
    handoff,payload,*_=reference
    edit(payload);write_json(handoff,payload)
    monkeypatch.setattr(torch,'load',lambda *a,**k:pytest.fail('payload read before metadata accepted'))
    with pytest.raises(GrammarError): ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE)


def test_commitment_cannot_forge_actual_h_with_resealed_row(reference):
    handoff,payload,_,_,_=reference
    payload['hessians']['a']['sha256']='0'*64
    digest=capture_sha256_from_units(payload['provenance'],{n:v['sha256'] for n,v in payload['hessians'].items()})
    payload['capture_sha256']=digest;payload['rows'][0]['capture_sha256']=digest
    write_json(handoff,payload)
    source=ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE)
    assert source.hessians.receipt()['verified_units']==[]
    with pytest.raises(GrammarError,match='differs from its commitment'):source.hessians['a']
    assert source.hessians.receipt()['verified_units']==[]
    source.hessians.close()


def test_returned_h_is_detached_and_owner_does_not_retain_it(reference):
    import gc, weakref
    handoff,_,H,*_=reference
    source=ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE)
    returned=source.hessians['a']; weak=weakref.ref(returned)
    returned.mul_(8);del returned;gc.collect()
    assert weak() is None
    torch.testing.assert_close(source.hessians['a'],H['a'],rtol=0,atol=0)
    detached=source.hessians.descriptor;detached['hessians']['a']['sha256']='0'*64
    torch.testing.assert_close(source.hessians['a'],H['a'],rtol=0,atol=0)
    source.hessians.close()


def test_for_unit_and_cached_wire_identity_consume_verified_h(reference):
    from types import SimpleNamespace
    handoff,_,_,canonical,_=reference
    source=ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE,ldlq_sigma=None)
    from tessera.manifest import ScalePlaneKind
    source.for_unit('a.weight',4,'cpu',scale_plane=ScalePlaneKind.CHANNEL)
    assert source.hessians.receipt()['loaded_entries']==1
    path=canonical.parent/'inputs/a.pt';raw=bytearray(path.read_bytes());raw[-1]^=1;path.write_bytes(raw)
    with pytest.raises(GrammarError,match='checksum'):
        encoding_input_identity(torch.ones(4,4),'a',SimpleNamespace(name='unused_before_checksum'),256,activation=source)
    source.hessians.close()


def test_priced_v2_requires_exact_reference_binding_even_with_same_old_seal(reference,tmp_path):
    from priced_inputs_snapshot_support import exporter
    handoff,payload,H,*_=reference
    source=ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE)
    block=dict(schema='tessera.priced_export_inputs.v2',hessian_capture_sha256=source.capture_sha256(),
        input_global_scales={},hessian_reference_binding=source.reference_binding())
    build=tmp_path/'build.json'
    def snapshot():
        digest=write_json(build,{'priced_inputs':block})
        return exporter.PricedInputsSnapshot(build,digest)
    snapshot().require(source,{})
    assert source.hessians.receipt()['loaded_entries']==0
    with pytest.raises(SystemExit,match='canonical Hessian reference'):
        snapshot().require(ActivationSource(H,payload['provenance']),{})
    block['hessian_reference_binding']['canonical_capture_sha256']='0'*64
    with pytest.raises(SystemExit,match='canonical Hessian reference'):snapshot().require(source,{})
    block['schema']='tessera.priced_export_inputs.v1';block.pop('hessian_reference_binding')
    with pytest.raises(SystemExit,match='canonical Hessian reference'):snapshot().require(source,{})
    source.hessians.close()


def test_legacy_pt_reader_still_loads_eagerly(reference,tmp_path,monkeypatch):
    _,payload,H,*_=reference
    path=tmp_path/'legacy.pt';torch.save(dict(H=H,provenance=payload['provenance']),path)
    calls=[];original=torch.load
    def observed(*a,**kw):calls.append(a[0]);return original(*a,**kw)
    monkeypatch.setattr(torch,'load',observed)
    source=ActivationSource.from_capture(path, canonical_capture=CANONICAL_CAPTURE)
    assert len(calls)==1 and isinstance(source.hessians,dict)
    assert source.capture_sha256()==payload['capture_sha256']


def test_unsorted_reference_json_preserves_existing_capture_seal(reference):
    handoff,payload,H,*_=reference
    payload['hessians']={name:payload['hessians'][name] for name in ('b','a')}
    handoff.write_text(json.dumps(payload,sort_keys=False))
    source=ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE)
    assert source.capture_sha256()==ActivationSource(H,payload['provenance']).capture_sha256()
    assert source.hessians.receipt()['loaded_entries']==0
    source.hessians.close()


def test_source_change_during_mapping_load_refuses_before_return(reference,monkeypatch):
    handoff,_,_,canonical,_=reference
    source=ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE);original=torch.load
    def mutate_after_mapping(*args,**kwargs):
        result=original(*args,**kwargs)
        path=canonical.parent/'inputs/a.pt'
        before=path.stat()
        with path.open('r+b') as handle:
            handle.seek(-1,2);value=handle.read(1);handle.seek(-1,2);handle.write(bytes([value[0]^1]))
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
        return result
    monkeypatch.setattr(torch,'load',mutate_after_mapping)
    with pytest.raises(GrammarError,match='changed or was replaced'):
        source.hessians['a']
    assert source.hessians.receipt()['verified_units']==[]
    assert source.hessians.receipt()['live_payloads']==0
    source.hessians.close()
