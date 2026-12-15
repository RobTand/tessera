"""The public capture reader consumes committed canonical H one unit at a time."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from tessera import tensor_digest
from tessera.alphabet import E4M3_GRID
from tessera.cached_unit import CachedUnitIdentity, encoding_input_identity, tensor_identity
from tessera.export import ActivationSource, _SEAL_PREFETCH_ENV
from tessera.errors import GrammarError
from tessera.compensate import regularize_hessian
from tessera import hessian_capture
from tessera.hessian_capture import ReferenceHessianCollection, ReferenceHessians, capture_sha256_from_units
from tessera.manifest import ScalePlaneKind
from reuse_authority_fixture import CANONICAL_CAPTURE
from hessian_reference_support import POLICY, PROVENANCE, build_reference, flip_stored, reference, write_json
from hessian_resident_binding_support import bound_source, counted, encode_kwargs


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


def test_build_reference_writes_any_roster_geometry_provenance_and_count(tmp_path):
    """#2577: the one reference writer takes any unit names and widths."""
    H = {'q_proj': torch.eye(4)*3, 'down_proj': torch.eye(8)*5}
    _, payload, _, _, manifest = build_reference(tmp_path/'plain', H=H)
    assert manifest['identity']['units'] == {'q_proj': [4, 4], 'down_proj': [8, 8]}
    assert payload['counts'] == {'q_proj': 8, 'down_proj': 8}
    provenance = dict(PROVENANCE, model='other', fit_tokens=16)
    custom = build_reference(tmp_path/'custom', H=H, provenance=provenance, count=5)[1]
    source = ActivationSource.from_capture(tmp_path/'custom'/'hessian_capture.references.json',
                                           canonical_capture=CANONICAL_CAPTURE)
    assert source.capture_sha256() == custom['capture_sha256'] != payload['capture_sha256']
    with source.hessians as owner:
        assert owner.counts == {'q_proj': 5, 'down_proj': 5}
        for name, hessian in H.items():
            torch.testing.assert_close(owner[name], hessian, rtol=0, atol=0)
    with pytest.raises(ValueError, match='unit_a and census_a change unit a'):
        build_reference(tmp_path/'refused', H=H, census_a=dict(count=0))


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
        assert torch.equal(channel['refit_metric'], 1.25 * torch.eye(4))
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


def test_concurrent_commitments_stat_outside_the_owner_lock(reference):
    """#2685: intake workers must not queue on the lock across freshness stats."""
    handoff, payload, *_ = reference
    owner = ReferenceHessians(handoff, canonical_capture=CANONICAL_CAPTURE)
    held = owner._held[0]
    check, barrier = held.check, threading.Barrier(2, timeout=5)
    held.check = lambda: (barrier.wait(), check())
    with ThreadPoolExecutor(2) as pool:
        served = [future.result() for future in
                  [pool.submit(owner.commitment, name) for name in ('a', 'b')]]
    del held.check
    assert served == [payload['hessians']['a'], payload['hessians']['b']]
    assert owner.receipt()['committed_units_served'] == ['a', 'b']
    replacement = handoff.with_suffix('.new')
    replacement.write_bytes(handoff.read_bytes())
    replacement.replace(handoff)
    with pytest.raises(GrammarError, match='changed or was replaced'):
        owner.commitment('a')
    owner.close()


def test_close_waits_for_an_in_flight_commitment_then_refuses(reference, monkeypatch):
    """#2685: a stat outside the lock must never meet a descriptor close() closed."""
    handoff, payload, *_ = reference
    owner = ReferenceHessians(handoff, canonical_capture=CANONICAL_CAPTURE)
    fds, held = {item.fd for item in owner._held}, owner._held[0]
    check, entered, release, events = held.check, threading.Event(), threading.Event(), []
    def parked():
        assert not entered.is_set(), 'only the in-flight commitment may stat'
        entered.set()
        assert release.wait(5)
        check()
        events.append('checked')
    held.check = parked
    original = os.close
    monkeypatch.setattr(os, 'close', lambda fd: (fd in fds and events.append('close'), original(fd)))
    with ThreadPoolExecutor(2) as pool:
        try:
            flight = pool.submit(owner.commitment, 'a')
            assert entered.wait(5)
            closer = pool.submit(owner.close)
            deadline = time.monotonic() + 5
            while not owner.receipt()['closed']:
                assert time.monotonic() < deadline and not closer.done()
            with pytest.raises(GrammarError, match='Hessian reference owner is closed'):
                owner.commitment('b')
            assert events == [], 'close() released a descriptor under an in-flight stat'
        finally:
            release.set()
        assert flight.result() == payload['hessians']['a']
        closer.result()
    assert events == ['checked'] + ['close']*len(fds)
    assert owner.receipt()['committed_units_served'] == ['a']


def _returns(call):
    """Run ``call`` on a daemon thread so a deadlock fails the test, not pytest."""
    outcome = []
    worker = threading.Thread(target=lambda: outcome.append(call()), daemon=True)
    worker.start()
    worker.join(5)
    assert not worker.is_alive(), f'{call} deadlocked'
    return outcome[0]


def test_close_from_inside_a_reader_window_is_refused_not_deadlocked(reference):
    """A close() re-entered from a commitment's own reader window must refuse."""
    handoff, payload, *_ = reference
    owner = ReferenceHessians(handoff, canonical_capture=CANONICAL_CAPTURE)
    class Closing(str):
        def __hash__(self):
            owner.close()
    def reenter():
        with pytest.raises(RuntimeError, match='from inside its own reader window') as caught:
            owner.commitment(Closing('a'))
        return caught
    _returns(reenter)
    assert not owner.receipt()['closed']
    assert owner.commitment('a') == payload['hessians']['a']
    _returns(owner.close)
    assert owner.receipt()['closed']


@pytest.mark.parametrize('kind, fixture', [(ReferenceHessians, 'reference'),
                                           (ReferenceHessianCollection, 'collection')])
def test_an_interrupt_while_registering_a_reader_cannot_strand_close(kind, fixture, request):
    """An interrupt as the registering lock exits must still release the reader."""
    owner = kind(request.getfixturevalue(fixture)[0], canonical_capture=CANONICAL_CAPTURE)
    gate = owner._gate
    lock = gate.lock
    class Interrupting:
        def __enter__(self):
            return lock.__enter__()
        def __exit__(self, *exc):
            lock.__exit__(*exc)
            gate.lock = lock
            raise KeyboardInterrupt
    gate.lock = Interrupting()
    with pytest.raises(KeyboardInterrupt):
        owner.require_current()
    assert gate.lock is lock
    _returns(owner.close)
    assert owner.receipt()['closed']


@pytest.mark.parametrize('H, expected_shapes, expected_weights', [
    pytest.param(torch.diag(torch.tensor([0.0, 1.0, 0.0, 3.0])),
                 [(4,)], [1.0, 0.75, 1.0, 1.25], id='nonzero-diagonal'),
    pytest.param(torch.zeros(4, 4), [(4,), (4, 4)], [1.0]*4, id='all-zero'),
    pytest.param(torch.eye(4).flip(0), [(4,), (4, 4)], None, id='off-diagonal'),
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
        if expected_weights is None:
            with pytest.raises(GrammarError, match='refit_metric.*finite non-negative'):
                source.for_unit('a.weight', 4, scale_plane=ScalePlaneKind.LUT)
            assert shapes == expected_shapes
            return
        kwargs = source.for_unit('a.weight', 4, scale_plane=ScalePlaneKind.LUT)
    assert shapes == expected_shapes
    expected = torch.tensor(expected_weights)
    torch.testing.assert_close(kwargs['refit_metric'], expected, rtol=0, atol=0)
    torch.testing.assert_close(kwargs['refit_metric_trailing'], expected.sqrt(), rtol=0, atol=0)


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
def test_diagonal_refit_refuses_nonfinite_subnormal_weights(flush_denormal):
    _run_denormal_probe("""
import pytest
from tessera.errors import GrammarError
from tessera.export import ActivationSource
from tessera.manifest import ScalePlaneKind

H = torch.diag(torch.tensor([1, 0, 0, 0], dtype=torch.int32)).view(torch.float32)
provenance = dict(text_sha256='a'*64, fit_ids_sha256='b'*64, fit_tokens=8)
source = ActivationSource({'a': H}, provenance, ldlq_sigma=None)
with pytest.raises(GrammarError, match='refit_metric.*finite non-negative'):
    source.for_unit('a.weight', 4, scale_plane=ScalePlaneKind.LUT)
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
    pytest.param({'hessian': torch.zeros(3, 3)}, 'Hessian geometry exceeds the declared byte bound', id='hessian-shape'),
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
        flip_stored(path)
    with pytest.raises((GrammarError,OSError)):
        source.hessians['a']
    assert source.hessians.receipt()['loaded_entries']==1
    assert source.hessians.receipt()['live_payloads']==0
    source.hessians.close()


def test_a_default_load_takes_the_h_digest_and_no_file_digest(reference, monkeypatch):
    """tessera#3160: a disk load hashed the whole ``.pt`` and then the H it
    returns.  The H digest is the one the seal reads (``_require_sealed_unit``
    takes it as ``verified_sha256``); the file digest also covered the inputs
    X, which nothing consumes.  A default load takes the H digest only, and
    ``verify_digests=True`` takes both."""
    handoff, _, H, *_ = reference
    files, digested = [], []
    read, identity = hessian_capture._HeldFile.read, tensor_digest.tensor_identity

    def read_counted(self, **options):
        files.append(self.path.name)
        return read(self, **options)

    def identity_counted(tensor):
        digested.append(tuple(tensor.shape))
        return identity(tensor)

    monkeypatch.setattr(hessian_capture._HeldFile, 'read', read_counted)
    monkeypatch.setattr(tensor_digest, 'tensor_identity', identity_counted)
    for options, file_digests in (({}, []), ({'verify_digests': True}, ['a.pt'])):
        with ReferenceHessians(handoff, canonical_capture=CANONICAL_CAPTURE, **options) as owner:
            files.clear(), digested.clear()
            torch.testing.assert_close(owner['a'], H['a'], rtol=0, atol=0)
            assert files == file_digests and digested == [(4, 4)], (options, files, digested)
            receipt = owner.receipt()
            assert receipt['verified_units'] == ['a'] and receipt['verify_digests'] is bool(options)


@pytest.mark.parametrize('verify', [False, True])
def test_a_flipped_h_bit_refuses_in_either_mode(reference, verify):
    handoff, _, _, canonical, _ = reference
    flip_stored(canonical.parent/'inputs/a.pt')
    with ReferenceHessians(handoff, canonical_capture=CANONICAL_CAPTURE, verify_digests=verify) as owner:
        with pytest.raises(GrammarError, match='checksum mismatch' if verify else 'differs from its commitment'):
            owner['a']
        assert owner.receipt()['verified_units'] == []


@pytest.mark.parametrize('kind, fixture, unit', [
    (ReferenceHessians, 'reference', lambda f: f[3].parent/'inputs/a.pt'),
    (ReferenceHessianCollection, 'collection', lambda f: f[1][0].parent/'capture/inputs/a.pt')])
def test_verify_digests_refuses_an_unconsumed_byte_a_default_load_accepts(kind, fixture, unit, request):
    """The file digest authenticates the whole archive, including inputs X
    that no caller consumes; the H commitment authenticates what a load
    returns.  ``verify_digests=True`` is the audit that takes both, and a
    collection hands it to every child."""
    built = request.getfixturevalue(fixture)
    flip_stored(unit(built), 'inputs')
    with kind(built[0], canonical_capture=CANONICAL_CAPTURE) as owner:
        torch.testing.assert_close(owner['a'], torch.eye(4)*3, rtol=0, atol=0)
    with kind(built[0], canonical_capture=CANONICAL_CAPTURE, verify_digests=True) as owner:
        with pytest.raises(GrammarError, match='checksum mismatch'):
            owner['a']
        assert owner.receipt()['verified_units'] == []


def _resave(path, edit):
    """Load a canonical ``.pt``, edit its payload and save it in place.

    The archive digest moves; H's commitment still binds the values."""
    payload = torch.load(path, weights_only=True)
    edit(payload)
    torch.save(payload, path)


def _mapped(monkeypatch):
    """Weak references to every H that a load maps."""
    import weakref
    mapped, load = [], torch.load

    def observed(*args, **kwargs):
        payload = load(*args, **kwargs)
        if isinstance(payload, dict) and isinstance(payload.get('hessian'), torch.Tensor):
            mapped.append(weakref.ref(payload['hessian']))
        return payload

    monkeypatch.setattr(torch, 'load', observed)
    return mapped


@pytest.mark.parametrize('edit', [
    lambda p: p['hessian'].requires_grad_(),
    lambda p: p.update(hessian=torch.nn.Parameter(p['hessian'])),
    lambda p: p['inputs'].requires_grad_(),
    lambda p: p.update(hessian=p['hessian'].to_sparse()),
], ids=['h-requires-grad', 'h-parameter', 'x-requires-grad', 'h-sparse'])
def test_a_noncanonical_archive_tensor_is_refused_and_its_mapping_released(reference, monkeypatch, edit):
    """#3166 R1: with no archive digest, an archive whose H keeps its values
    but requires grad passed the H commitment, and ``H.clone()`` kept the
    mapped source alive through autograd.  A canonical archive holds plain
    dense CPU tensors with no grad; any other tensor is refused by name, and
    no mapped tensor outlives the call.  ``h-sparse`` is a control: it was
    already refused by name, under the older message."""
    import gc
    handoff, _, _, canonical, _ = reference
    _resave(canonical.parent/'inputs/a.pt', edit)
    mapped = _mapped(monkeypatch)
    with ReferenceHessians(handoff, canonical_capture=CANONICAL_CAPTURE) as owner:
        with pytest.raises(GrammarError, match='^a: canonical H source tensor kind, geometry or precision'):
            owner['a']
        receipt = owner.receipt()
        assert receipt['verified_units'] == [] and receipt['live_payloads'] == 0
    gc.collect()
    assert len(mapped) == 1 and mapped[0]() is None


def test_a_plain_archive_returns_a_graph_free_h_and_releases_its_mapping(reference, monkeypatch):
    """The positive control for the refusal above."""
    import gc
    handoff, _, H, *_ = reference
    mapped = _mapped(monkeypatch)
    with ReferenceHessians(handoff, canonical_capture=CANONICAL_CAPTURE) as owner:
        returned = owner['a']
    gc.collect()
    torch.testing.assert_close(returned, H['a'], rtol=0, atol=0)
    assert returned.grad_fn is None and not returned.requires_grad
    assert len(mapped) == 1 and mapped[0]() is None


@pytest.mark.parametrize('field, value', [
    ('max_abs', torch.ones(2)), ('max_abs', True),
    ('name', torch.ones(2)), ('source', torch.ones(2)), ('count', torch.ones(2)),
    ('inputs', torch.ones(2)), ('hessian', torch.ones(2)),
], ids=['max_abs-tensor', 'max_abs-bool', 'name', 'source', 'count', 'inputs', 'hessian'])
def test_wrong_typed_archive_metadata_is_refused_by_name(reference, field, value):
    """#3166 R1: ``max_abs`` was compared before its type was checked, so a
    tensor raised a bare ``RuntimeError`` and ``True`` equalled a census 1.0.
    Every payload field is typed before it is compared; the other five cases
    are controls that were already refused by name."""
    handoff, _, _, canonical, _ = reference
    _resave(canonical.parent/'inputs/a.pt', lambda p: p.update({field: value}))
    with ReferenceHessians(handoff, canonical_capture=CANONICAL_CAPTURE) as owner:
        with pytest.raises(GrammarError, match='^a: canonical H source'):
            owner['a']
        assert owner.receipt()['live_payloads'] == 0


@pytest.mark.parametrize('failure', ['missing', 'unreadable'])
def test_an_archive_that_cannot_be_opened_or_read_is_refused_by_name(reference, monkeypatch, failure):
    """#3166 R1: an archive that is gone, or whose read fails, raised a bare
    ``OSError`` that named no unit."""
    import errno
    handoff, _, _, canonical, _ = reference
    path = canonical.parent/'inputs/a.pt'

    def unreadable(*args):
        raise OSError(errno.EIO, 'injected read failure')

    with ReferenceHessians(handoff, canonical_capture=CANONICAL_CAPTURE,
                           verify_digests=failure == 'unreadable') as owner:
        if failure == 'missing':
            path.unlink()
        else:
            monkeypatch.setattr(os, 'pread', unreadable)
        with pytest.raises(GrammarError, match='^a: canonical H source does not load: .*'
                                               '(No such file|injected read failure)'):
            owner['a']
        assert owner.receipt()['live_payloads'] == 0


@pytest.mark.parametrize('refused', [False, True], ids=['served', 'refused'])
def test_failed_page_advice_masks_no_refusal_and_keeps_no_descriptor(reference, monkeypatch, refused):
    """#3166 R1: ``posix_fadvise`` ran in the ``finally`` before the close, so
    its failure hid a refusal and left the archive descriptor open.  Page
    advice now runs only on the success path, and the close always runs."""
    import errno
    handoff, _, H, canonical, _ = reference
    if refused:
        flip_stored(canonical.parent/'inputs/a.pt')
    opened, init = [], hessian_capture._HeldFile.__init__

    def tracked(self, *args, **kwargs):
        opened.append(self)
        init(self, *args, **kwargs)

    def advice(*args):
        raise OSError(errno.EINVAL, 'injected advice failure')

    with ReferenceHessians(handoff, canonical_capture=CANONICAL_CAPTURE) as owner:
        monkeypatch.setattr(hessian_capture._HeldFile, '__init__', tracked)
        monkeypatch.setattr(os, 'posix_fadvise', advice)
        with pytest.raises(GrammarError if refused else OSError,
                           match='differs from its commitment' if refused else 'injected advice failure'):
            owner['a']
        assert [item.path.name for item in opened] == ['a.pt'] and opened[0].fd is None
        assert owner.receipt()['verified_units'] == [] and owner.receipt()['live_payloads'] == 0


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
    flip_stored(canonical.parent/'inputs/a.pt')
    with pytest.raises(GrammarError,match='differs from its commitment'):
        encoding_input_identity(torch.ones(4,4),'a',SimpleNamespace(name='unused_before_the_h_digest'),256,activation=source)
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


# --- a closed collection composes existing exact Hessian references (#625) ---

COLLECTION_SCHEMA = "tessera.hessian_capture.collection.v1"


@pytest.fixture
def collection(tmp_path):
    a = {"a": torch.eye(4) * 3, "b": torch.eye(4) * 7}
    b = {"c": torch.eye(4) * 11}
    paths = [build_reference(tmp_path / "one", H=a)[0], build_reference(tmp_path / "two", H=b)[0]]
    merged = a | b
    document = tmp_path / "all.collection.references.json"
    write_json(document, {"schema": COLLECTION_SCHEMA,
        "references": [{"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                       for path in paths],
        "units": sorted(merged),
        "capture_sha256": capture_sha256_from_units(
            PROVENANCE, {name: tensor_identity(H)["sha256"] for name, H in merged.items()})})
    return document, paths, merged, dict(PROVENANCE)


@pytest.mark.parametrize('kind, fixture', [(ReferenceHessians, 'reference'),
                                           (ReferenceHessianCollection, 'collection')])
def test_an_interrupt_while_releasing_a_reader_cannot_strand_close(kind, fixture, request):
    """#3084 R1: an interrupt as the release takes the lock must still release the reader."""
    owner = kind(request.getfixturevalue(fixture)[0], canonical_capture=CANONICAL_CAPTURE)
    gate = owner._gate
    idle = gate._idle
    class Interrupting:
        def __enter__(self):
            gate._idle = idle
            raise KeyboardInterrupt
        def __exit__(self, *exc):
            raise AssertionError('never entered')
    gate._idle = Interrupting()
    with pytest.raises(KeyboardInterrupt):
        owner.require_current()
    assert gate._idle is idle
    _returns(owner.close)
    assert owner.receipt()['closed']


@pytest.mark.parametrize('kind, fixture', [(ReferenceHessians, 'reference'),
                                           (ReferenceHessianCollection, 'collection')])
def test_an_interrupt_inside_a_partial_release_cannot_strand_close(kind, fixture, request):
    """#3084 R1: an interrupt between the count restore and its removal must still release."""
    owner = kind(request.getfixturevalue(fixture)[0], canonical_capture=CANONICAL_CAPTURE)
    class Interrupting(dict):
        armed = True
        def __delitem__(self, key):
            if self.armed:
                self.armed = False
                raise KeyboardInterrupt
            super().__delitem__(key)
    owner._gate._readers = Interrupting()
    with pytest.raises(KeyboardInterrupt):
        owner.require_current()
    assert not owner._gate._readers.armed
    _returns(owner.close)
    assert owner.receipt()['closed']


def test_collection_close_waits_for_an_in_flight_check_then_refuses(collection, monkeypatch):
    """#3077: the collection's own stat must never meet a descriptor close() closed."""
    owner = ReferenceHessianCollection(collection[0], canonical_capture=CANONICAL_CAPTURE)
    held = owner._held
    fd, check, entered, release, events = held.fd, held.check, threading.Event(), threading.Event(), []
    def parked():
        entered.set()
        assert release.wait(5)
        check()
        events.append('checked')
    held.check = parked
    original = os.close
    monkeypatch.setattr(os, 'close', lambda n: (n == fd and events.append('close'), original(n)))
    with ThreadPoolExecutor(2) as pool:
        try:
            flight = pool.submit(owner.require_current)
            assert entered.wait(5)
            closer = pool.submit(owner.close)
            deadline = time.monotonic() + 5
            while not owner.receipt()['closed']:
                assert time.monotonic() < deadline and not closer.done()
            with pytest.raises(GrammarError, match='Hessian reference collection is closed'):
                owner.require_current()
            assert events == [], 'close() released a descriptor under an in-flight stat'
        finally:
            release.set()
        flight.result()
        closer.result()
    assert events == ['checked', 'close']
    assert all(item['closed'] for item in owner.receipt()['references'])


def test_collection_close_waits_for_a_reader_between_its_own_and_child_checks(collection):
    """#3084 R1: close() must not close a child that an open collection reader is yet to check."""
    owner = ReferenceHessianCollection(collection[0], canonical_capture=CANONICAL_CAPTURE)
    child = owner._children[0]
    check, entered, release = child.require_current, threading.Event(), threading.Event()
    def parked():
        entered.set()
        assert release.wait(5)
        check()
    child.require_current = parked
    with ThreadPoolExecutor(2) as pool:
        try:
            flight = pool.submit(owner.require_current)
            assert entered.wait(5)
            closer = pool.submit(owner.close)
            deadline = time.monotonic() + 5
            while not owner._gate.closed:
                assert time.monotonic() < deadline
            assert not closer.done() and not child.receipt()['closed']
        finally:
            release.set()
        flight.result()
        closer.result()
    assert all(item['closed'] for item in owner.receipt()['references'])


def test_concurrent_collection_checks_stat_outside_the_lock(collection):
    """#3077: two readers must stat the collection document at the same time."""
    document = collection[0]
    owner = ReferenceHessianCollection(document, canonical_capture=CANONICAL_CAPTURE)
    held = owner._held
    check, barrier = held.check, threading.Barrier(2, timeout=5)
    held.check = lambda: (barrier.wait(), check())
    with ThreadPoolExecutor(2) as pool:
        [future.result() for future in [pool.submit(owner.require_current) for _ in range(2)]]
    del held.check
    replacement = document.with_suffix('.new')
    replacement.write_bytes(document.read_bytes())
    replacement.replace(document)
    with pytest.raises(GrammarError, match='changed or was replaced'):
        owner.require_current()
    owner.close()


def test_collection_close_from_inside_its_reader_window_is_refused_not_deadlocked(collection):
    """#3077: a close() re-entered from the collection's own stat must refuse."""
    owner = ReferenceHessianCollection(collection[0], canonical_capture=CANONICAL_CAPTURE)
    held = owner._held
    check = held.check
    held.check = lambda: (owner.close(), check())
    def reenter():
        with pytest.raises(RuntimeError, match='from inside its own reader window') as caught:
            owner.require_current()
        return caught
    _returns(reenter)
    del held.check
    assert not owner.receipt()['closed']
    owner.require_current()
    _returns(owner.close)
    assert owner.receipt()['closed']
    assert all(item['closed'] for item in owner.receipt()['references'])


def test_collection_close_from_inside_a_child_reader_closes_nothing(collection):
    """#3084 R1: a refused close() must leave the collection and every child open."""
    owner = ReferenceHessianCollection(collection[0], canonical_capture=CANONICAL_CAPTURE)
    held = owner._children[0]._held[0]
    check = held.check
    held.check = lambda: (owner.close(), check())
    def reenter():
        with pytest.raises(RuntimeError, match='from inside its own reader window'):
            owner._children[0].require_current()
    _returns(reenter)
    del held.check
    receipt = owner.receipt()
    assert not receipt['closed'] and not any(item['closed'] for item in receipt['references'])
    owner.require_current()
    _returns(owner.close)
    assert all(item['closed'] for item in owner.receipt()['references'])


@pytest.mark.parametrize('failing', ['document', 'first child'])
def test_a_failing_close_still_closes_every_other_collection_descriptor(collection, failing):
    """#3084 R1: one raising close() must not leave the remaining children open."""
    owner = ReferenceHessianCollection(collection[0], canonical_capture=CANONICAL_CAPTURE)
    target = owner if failing == 'document' else owner._children[0]
    held = target._held if failing == 'document' else target._held[0]
    def refused():
        del held.close
        raise OSError('injected close failure')
    held.close = refused
    with pytest.raises(OSError, match='injected close failure'):
        owner.close()
    assert all(child.receipt()['closed'] for child in owner._children[1:])
    owner.close()
    assert held.fd is None


def test_a_failing_descriptor_close_still_closes_the_other_reference_descriptors(reference):
    """#3084 R1: one raising descriptor close must not leave the owner's others open."""
    owner = ReferenceHessians(reference[0], canonical_capture=CANONICAL_CAPTURE)
    held = owner._held[0]
    def refused():
        del held.close
        raise OSError('injected close failure')
    held.close = refused
    with pytest.raises(OSError, match='injected close failure'):
        owner.close()
    assert len(owner._held) > 1 and all(item.fd is None for item in owner._held[1:])
    owner.close()
    assert held.fd is None


def test_collection_preserves_per_unit_cached_identity_and_lazy_uncached_read(collection, monkeypatch):
    document, paths, hessians, _ = collection
    original = torch.load
    loads = []
    def observed(*args, **kwargs):
        loads.append(args[0])
        return original(*args, **kwargs)
    monkeypatch.setattr(torch, "load", observed)
    combined = ActivationSource.from_capture(document, canonical_capture=CANONICAL_CAPTURE, ldlq_sigma=None)
    singles = [ActivationSource.from_capture(path, canonical_capture=CANONICAL_CAPTURE, ldlq_sigma=None) for path in paths]
    assert set(combined.hessians) == set(hessians)
    assert combined.capture_sha256() == json.loads(document.read_text())["capture_sha256"]
    assert loads == [], "collection intake and sealing must not load H payloads"
    derive = lambda weight, unit_name, unit, grid, q256, *, activation: \
        encoding_input_identity(weight, unit_name, grid, q256, activation=activation)
    packed = CachedUnitIdentity(derive, combined, mode="committed")
    individual = [CachedUnitIdentity(derive, source, mode="committed") for source in singles]
    weight = torch.ones(4, 4, dtype=torch.bfloat16)
    for index, name in enumerate(sorted(hessians)):
        expected = individual[0 if name in "ab" else 1](weight, name, None, E4M3_GRID, 1024)
        assert packed(weight, name, None, E4M3_GRID, 1024) == expected
    assert combined.hessians.receipt()["verified_units"] == ["a"]
    assert combined.hessians.receipt()["committed_units_served"] == ["a", "b", "c"]
    assert [len(child["verified_units"]) for child in combined.hessians.receipt()["references"]] == [1, 0]
    recorded = packed.record()["reference"]
    assert recorded["binding"] == combined.reference_binding()
    assert [child["verified_units"] for child in recorded["consumption"]["references"]] == [["a"], []]
    assert len(loads) == 3, "each factory witnesses one unit; the collection witnesses one"
    combined_kwargs = combined.for_unit("c.weight", 4, "cpu", scale_plane=ScalePlaneKind.CHANNEL)
    individual_kwargs = singles[1].for_unit("c.weight", 4, "cpu", scale_plane=ScalePlaneKind.CHANNEL)
    assert set(combined_kwargs) == set(individual_kwargs)
    for key in combined_kwargs:
        if isinstance(combined_kwargs[key], torch.Tensor):
            torch.testing.assert_close(combined_kwargs[key], individual_kwargs[key], rtol=0, atol=0)
        else:
            assert combined_kwargs[key] == individual_kwargs[key]
    assert combined.hessians.receipt()["verified_units"] == ["a", "c"]
    for source in [combined, *singles]:
        source.hessians.close()


@pytest.mark.parametrize("problem", ["overlap", "mismatch", "omission", "mutation", "missing", "collection_mutation"])
def test_collection_refuses_invalid_member_or_roster(collection, problem):
    document, paths, _hessians, provenance = collection
    payload = json.loads(document.read_text())
    if problem == "overlap":
        payload["references"][1] = payload["references"][0]
    elif problem == "mismatch":
        other = build_reference(document.parent / "other", H={"d": torch.eye(4)},
                                provenance=dict(provenance, seqlen=9))[0]
        payload["references"][1] = {"path": str(other),
                                    "sha256": hashlib.sha256(other.read_bytes()).hexdigest()}
    elif problem == "omission":
        payload["units"].remove("c")
    elif problem == "mutation":
        paths[1].write_text(paths[1].read_text() + " ")
    elif problem == "missing":
        paths[1].unlink()
    elif problem == "collection_mutation":
        payload["capture_sha256"] = "0" * 64
    if problem in {"overlap", "mismatch", "omission", "collection_mutation"}:
        write_json(document, payload)
    with pytest.raises((GrammarError, OSError, ValueError)):
        ActivationSource.from_capture(document, canonical_capture=CANONICAL_CAPTURE)


def test_collection_mutation_after_open_refuses_and_closes_every_child(collection):
    document, paths, _hessians, _provenance = collection
    source = ActivationSource.from_capture(document, canonical_capture=CANONICAL_CAPTURE)
    paths[1].write_text(paths[1].read_text() + " ")
    with pytest.raises(GrammarError, match="changed or was replaced"):
        source.capture_sha256()
    source.hessians.close()
    assert all(item["closed"] for item in source.hessians.receipt()["references"])


def test_failed_second_child_closes_both_opened_reference_owners(collection, monkeypatch):
    from tessera.hessian_capture import ReferenceHessians
    document, paths, _hessians, _provenance = collection
    payload = json.loads(document.read_text())
    payload["references"][1]["sha256"] = "0" * 64
    write_json(document, payload)
    original = ReferenceHessians.close
    closed = set()
    def observed(self):
        path = str(self._held[0].path)
        original(self)
        assert all(held.fd is None for held in self._held)
        closed.add(path)
    monkeypatch.setattr(ReferenceHessians, "close", observed)
    with pytest.raises(GrammarError, match="child checksum differs"):
        ActivationSource.from_capture(document, canonical_capture=CANONICAL_CAPTURE)
    assert closed == {str(path) for path in paths}


def test_priced_inputs_binds_the_collection_and_every_child(collection, tmp_path):
    from priced_inputs_snapshot_support import exporter
    document, paths, _hessians, _provenance = collection
    source = ActivationSource.from_capture(document, canonical_capture=CANONICAL_CAPTURE)
    block = {"schema": "tessera.priced_export_inputs.v2",
             "hessian_capture_sha256": source.capture_sha256(),
             "hessian_reference_binding": source.reference_binding(),
             "input_global_scales": {}}
    build = tmp_path / "build.json"
    def snapshot():
        return exporter.PricedInputsSnapshot(build, write_json(build, {"priced_inputs": block}))
    snapshot().require(source, {})
    block["hessian_reference_binding"]["references"][1]["sha256"] = "0" * 64
    with pytest.raises(SystemExit, match="canonical Hessian reference differs"):
        snapshot().require(source, {})
    source.hessians.close()


# --- a disk-backed reference Hessian consumed through ``for_unit`` is digested once ---
# ``ReferenceHessians._read_and_verify`` authenticates the file and digests the
# fresh private clone it hands straight to ``ActivationSource.for_unit``, so the
# tensor never reaches external code before the seal check.  Any exposed tensor
# handed to ``_require_sealed_unit`` -- including one read inside
# ``torch.inference_mode()`` or edited via a NumPy alias with a sum-preserving
# swap -- is always digested inline against the seal.


class _Digests:
    """Counts ``tensor_identity`` calls over a tensor of the unit's size."""

    def __init__(self, monkeypatch, numel):
        self.calls = 0
        original = tensor_digest.tensor_identity

        def counted(tensor):
            if tensor.numel() == numel:
                self.calls += 1
            return original(tensor)

        monkeypatch.setattr(tensor_digest, 'tensor_identity', counted)


def _source(handoff):
    source = ActivationSource.from_capture(
        handoff, canonical_capture=CANONICAL_CAPTURE, ldlq_sigma=None,
    )
    return source, source._seal()


def _word_sum_preserving_edit(tensor):
    """Mutate two 32-bit words by +1 and -1 in place: changes the bytes while
    preserving ``host_fingerprint``'s raw int32 word sum on any >=2-word tensor."""
    raw = tensor.view(torch.int32).reshape(-1)
    assert raw.numel() >= 2
    raw[0] = raw[0] + 1
    raw[1] = raw[1] - 1


def test_for_unit_digests_a_reference_hessian_once(reference, monkeypatch):
    handoff, _, H, _, _ = reference
    source, _ = _source(handoff)
    digests = _Digests(monkeypatch, H['a'].numel())
    kwargs = source.for_unit(
        'a.weight', H['a'].shape[0], 'cpu', scale_plane=ScalePlaneKind.CHANNEL,
    )
    assert digests.calls == 1
    assert torch.equal(kwargs['refit_metric'], regularize_hessian(H['a'], sigma_reg=1.))
    source.hessians.close()


def test_prefetch_off_keeps_the_inline_digest(reference, monkeypatch):
    monkeypatch.setenv(_SEAL_PREFETCH_ENV, '0')
    handoff, _, H, _, _ = reference
    source, _ = _source(handoff)
    digests = _Digests(monkeypatch, H['a'].numel())
    source.for_unit(
        'a.weight', H['a'].shape[0], 'cpu', scale_plane=ScalePlaneKind.CHANNEL,
    )
    assert digests.calls == 2
    source.hessians.close()


def test_inference_mode_sum_preserving_edit_is_refused(reference):
    """An inference tensor has no ``_version``; a +1/-1 raw-word edit preserves
    ``host_fingerprint`` too and must still be refused by SHA-256."""
    handoff, _, _, _, _ = reference
    source, seal = _source(handoff)
    with torch.inference_mode():
        served = source.hessians['a']
        before_fp = tensor_digest.host_fingerprint(served)
        _word_sum_preserving_edit(served)
        assert tensor_digest.host_fingerprint(served) == before_fp
    with pytest.raises(RuntimeError):
        _ = served._version
    with pytest.raises(GrammarError, match='digests to'):
        source._require_sealed_unit(seal, 'a', served)
    source.hessians.close()


def test_numpy_alias_sum_preserving_edit_is_refused(reference):
    """Editing through a NumPy view preserves ``_version`` and a +1/-1 raw-word
    edit preserves ``host_fingerprint``; exposed tensors must still fail closed."""
    handoff, _, _, _, _ = reference
    source, seal = _source(handoff)
    served = source.hessians['a']
    before_version = served._version
    before_fp = tensor_digest.host_fingerprint(served)
    raw = served.view(torch.int32).numpy().reshape(-1)
    raw[0] += 1
    raw[1] -= 1
    assert served._version == before_version
    assert tensor_digest.host_fingerprint(served) == before_fp
    with pytest.raises(GrammarError, match='digests to'):
        source._require_sealed_unit(seal, 'a', served)
    source.hessians.close()


def test_one_units_digest_does_not_vouch_for_another(reference):
    handoff, _, _, _, _ = reference
    source, seal = _source(handoff)
    a = source.hessians['a']
    with pytest.raises(GrammarError, match='digests to'):
        source._require_sealed_unit(seal, 'b', a)
    source.hessians.close()


# --- a producer that already holds the committed H consumes it without paying twice ---
# The defect these pin (tessera#440) is that neither existing construction gets
# both halves.  A plain mapping seals by digesting the whole population, which a
# producer that just wrote those exact commitments has already paid for.  A
# ``ReferenceHessians`` seals from metadata but reads every unit back off disk to
# serve it.  ``bind_resident`` is the third case: the owner's commitments and
# checks, the caller's own tensors.


@pytest.fixture
def resident_binding(reference):
    """The handoff path, the payload, and H as the caller still holds it.

    The fixture's H are the tensors its commitments were computed from, which
    is exactly the producer's position after it writes the reference document.
    """
    handoff, payload, H, _, _ = reference
    return handoff, payload, H


# --- the regression itself -------------------------------------------------

def test_sealing_a_resident_binding_digests_no_unit(resident_binding, monkeypatch):
    """The seal is metadata only, and it is the same seal.

    Before the fix a plain-mapping source digests every unit here.  That cost
    is the whole defect: the caller computed those digests to write the
    reference document, and sealing recomputed them over the same tensors.
    """
    handoff, payload, H = resident_binding
    digests = counted(monkeypatch, tensor_digest, 'tensor_identity')
    source = bound_source(handoff, H)
    assert source.capture_sha256() == payload['capture_sha256']
    assert digests == [], (
        'sealing a resident binding must read commitments, not tensors')
    # The roster and the identity fields are the document's, not the mapping's.
    assert set(source.hessians) == set(H)
    source.hessians.close()


def test_consuming_a_bound_unit_reads_no_canonical_payload(resident_binding, monkeypatch):
    """Regularise the resident object without reading its source file."""
    handoff, _, H = resident_binding
    loads = counted(monkeypatch, torch, 'load')
    source = bound_source(handoff, H)
    served = source.hessians['a']
    assert served is H['a'], 'the bound owner must serve the caller\'s exact object'
    kwargs = encode_kwargs(source)
    assert torch.equal(kwargs['refit_metric'], regularize_hessian(served, sigma_reg=1.))
    assert loads == [], 'a bound owner must not read the canonical H payloads'
    source.hessians.close()


def test_the_checkpoint_identity_path_sees_the_same_object(resident_binding, monkeypatch):
    """``cached_unit`` asks the owner for the unit's identity, not ``for_unit``.

    A resident mapping consulted only inside ``for_unit`` would leave this
    path reading canonical payloads and minting a new CPU tensor per unit.
    """
    handoff, _, H = resident_binding
    loads = counted(monkeypatch, torch, 'load')
    source = bound_source(handoff, H)
    seen = []
    original = tensor_digest.tensor_identity

    def observed(tensor):
        seen.append(tensor)
        return original(tensor)

    monkeypatch.setattr(tensor_digest, 'tensor_identity', observed)
    identity = encoding_input_identity(
        torch.zeros(8, 4), 'a.weight', E4M3_GRID, 1024, activation=source)
    assert identity['calibration'] is not None
    assert any(t is H['a'] for t in seen), (
        'the identity path must digest the caller\'s own tensor')
    assert loads == [], 'the identity path must not read a canonical payload'
    source.hessians.close()


# --- what the binding refuses ---------------------------------------------

def test_bind_refuses_a_roster_that_gained_or_lost_a_unit(resident_binding):
    handoff, _, H = resident_binding
    owner = ReferenceHessians(handoff, canonical_capture=CANONICAL_CAPTURE)
    with pytest.raises(GrammarError) as gained:
        owner.bind_resident(dict(H, c=torch.eye(4)))
    assert "gained ['c']" in str(gained.value)
    with pytest.raises(GrammarError) as lost:
        owner.bind_resident({'a': H['a']})
    assert "lost ['b']" in str(lost.value)
    owner.close()


@pytest.mark.parametrize('name,wrong', [
    ('dtype', lambda: torch.eye(4, dtype=torch.float64)),
    ('shape', lambda: torch.eye(8)),
    ('type', lambda: [[1.0]]),
    ('contiguity', lambda: torch.eye(4).t().flip(0)),
])
def test_bind_refuses_a_tensor_its_commitment_does_not_describe(resident_binding, name, wrong):
    handoff, _, H = resident_binding
    owner = ReferenceHessians(handoff, canonical_capture=CANONICAL_CAPTURE)
    with pytest.raises(GrammarError, match='resident Hessian'):
        owner.bind_resident(dict(H, a=wrong()))
    owner.close()


def test_bind_refuses_a_view_that_does_not_own_its_storage(resident_binding):
    """A view pins a buffer larger than the unit, so the owner would understate."""
    handoff, _, H = resident_binding
    buffer = torch.zeros(2, 4, 4)
    buffer[0] = H['a']
    owner = ReferenceHessians(handoff, canonical_capture=CANONICAL_CAPTURE)
    with pytest.raises(GrammarError, match='own its storage'):
        owner.bind_resident(dict(H, a=buffer[0]))
    owner.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a device')
def test_a_resident_cuda_h_is_served_as_itself(resident_binding):
    """The population this exists for is on CUDA, and it is not staged to bind.

    A CPU-only pass cannot certify this; the skip is the honest answer on the
    CPU fleet, and root's native harness runs it.
    """
    handoff, _, H = resident_binding
    device = {name: value.cuda() for name, value in H.items()}
    source = bound_source(handoff, device)
    served = source.hessians['a']
    assert served is device['a']
    assert served.device.type == 'cuda'
    kwargs = encode_kwargs(source, device='cuda')
    assert torch.equal(kwargs['refit_metric'], regularize_hessian(served, sigma_reg=1.))
    assert source.hessians.receipt()['loaded_entries'] == 0
    source.hessians.close()


def test_bind_refuses_a_device_with_no_bytes(resident_binding):
    handoff, _, H = resident_binding
    owner = ReferenceHessians(handoff, canonical_capture=CANONICAL_CAPTURE)
    with pytest.raises(GrammarError, match='lives on meta'):
        owner.bind_resident(dict(H, a=torch.eye(4, device='meta')*3))
    owner.close()


def test_close_releases_the_owners_hold_on_the_population(resident_binding):
    """The owner promises its memory lifetime ends at ``close()``.

    A held descriptor and a held tensor are the same promise.  The caller's own
    reference is its business; what is proved here is that nothing survives on
    the owner's side once the caller lets go.
    """
    import gc
    import weakref

    handoff, _, H = resident_binding
    owner = ReferenceHessians(handoff, canonical_capture=CANONICAL_CAPTURE)
    # Clones, so the only strong references are this test's and the owner's --
    # the fixture keeps its own H alive in its frame and would mask the leak.
    caller = {name: value.clone() for name, value in H.items()}
    owner.bind_resident(caller)
    watch = weakref.ref(caller['a'])
    assert owner['a'] is not None

    owner.close()
    # Dropping the population at close changes which branch a later lookup
    # would take, so pin that no lookup reaches one: ``require_current`` runs
    # before the resident dispatch, so a closed owner refuses rather than
    # falling through to the disk path it no longer has an open file for.
    with pytest.raises(GrammarError):
        owner['a']
    caller.clear()
    gc.collect()
    assert watch() is None
    assert owner.receipt()['resident_bound'] is True


def test_closing_does_not_reach_into_the_callers_mapping(resident_binding):
    handoff, _, H = resident_binding
    owner = ReferenceHessians(handoff, canonical_capture=CANONICAL_CAPTURE)
    caller = dict(H)
    owner.bind_resident(caller)
    owner.close()
    assert set(caller) == set(H)
    assert caller['a'] is H['a']


def test_consuming_a_bound_unit_twice_leaves_the_callers_bytes_alone(resident_binding):
    """The file path handed out a clone, so nothing downstream could touch it.

    A bound owner hands out the caller's own object, and ``H.to('cpu', float32)``
    on a CPU float32 tensor is that same object again.  If any step of a unit's
    encode wrote through it, the caller's H would be corrupt and the NEXT
    consumption of that unit would refuse against its own commitment.  So the
    second consumption is the check: it exercises the metric, the LDL factor and
    the rotated diagonals, and the digest is what decides.
    """
    from tessera.manifest import ScalePlaneKind

    handoff, _, H = resident_binding
    before = tensor_identity(H['a'])['sha256']

    # The LDL leg regularises and factorises; the diagonals leg transports the
    # metric through Du.  Both take the served object as their input.
    arms = [dict(ldlq_sigma=0.025, ldlq_block=2), dict(ldlq_sigma=None)]
    for settings in arms:
        source = ActivationSource.from_capture(handoff, canonical_capture=CANONICAL_CAPTURE, resident_hessians=H, **settings)
        for _ in range(2):
            kwargs = source.for_unit('a.weight', 4, 'cpu',
                                     scale_plane=ScalePlaneKind.CHANNEL,
                                     with_diagonals=settings['ldlq_sigma'] is None,
                                     weight=(None if settings['ldlq_sigma'] is not None
                                             else torch.randn(8, 4)))
            assert kwargs['refit_metric'] is not None
            assert tensor_identity(H['a'])['sha256'] == before
        source.hessians.close()


def test_bind_is_one_shot_and_ends_with_the_owner(resident_binding):
    handoff, _, H = resident_binding
    owner = ReferenceHessians(handoff, canonical_capture=CANONICAL_CAPTURE)
    owner.bind_resident(dict(H))
    with pytest.raises(GrammarError, match='already bound'):
        owner.bind_resident(dict(H))
    owner.close()
    with pytest.raises(GrammarError, match='closed'):
        owner.bind_resident(dict(H))
    with pytest.raises(GrammarError, match='closed'):
        owner['a']


def test_an_h_mutated_after_binding_is_refused_where_the_bytes_are_decided(resident_binding):
    """The per-unit digest is unmoved: ``_require_sealed_unit`` still runs."""
    handoff, _, H = resident_binding
    source = bound_source(handoff, H)
    assert source.capture_sha256()
    H['a'][0, 0] = 99.0
    with pytest.raises(GrammarError, match='differs from what capture_sha256|sealed'):
        encode_kwargs(source)
    source.hessians.close()


def test_a_nonfinite_resident_h_is_refused_on_consumption(resident_binding):
    handoff, _, H = resident_binding
    source = bound_source(handoff, H)
    H['a'][0, 0] = float('nan')
    with pytest.raises(GrammarError, match='nonfinite'):
        source.hessians['a']
    source.hessians.close()


def test_a_unit_that_goes_nonfinite_after_a_good_consumption_is_still_refused(resident_binding):
    """Finiteness is memoised on first use, so this is caught by the digest.

    Which is the point of memoising it: the check that decides the bytes is the
    commitment comparison, and a NaN written into a bound tensor moves the
    bytes.  Nothing rests on re-scanning a unit the owner already passed.
    """
    handoff, _, H = resident_binding
    source = bound_source(handoff, H)
    encode_kwargs(source)
    H['a'][1, 1] = float('nan')
    with pytest.raises(GrammarError):
        encode_kwargs(source)
    source.hessians.close()


def test_an_h_that_is_not_what_the_document_commits_is_refused_at_consumption(resident_binding):
    """Bound bytes are never trusted: the commitment decides, at the unit."""
    handoff, _, H = resident_binding
    wrong = dict(H, a=torch.eye(4) * 5)
    source = bound_source(handoff, wrong)
    with pytest.raises(GrammarError):
        encode_kwargs(source)
    source.hessians.close()


def test_replacing_the_callers_entry_after_binding_does_not_change_what_is_served(resident_binding):
    """The bound set is fixed at bind, so a later swap cannot reach the encoder."""
    handoff, _, H = resident_binding
    caller = dict(H)
    owner = ReferenceHessians(handoff, canonical_capture=CANONICAL_CAPTURE)
    owner.bind_resident(caller)
    caller['a'] = torch.eye(4) * 11
    served = owner['a']
    assert served is H['a'], 'the owner must retain the object it was handed'
    torch.testing.assert_close(served, torch.eye(4) * 3, rtol=0, atol=0)
    owner.close()


def test_resident_hessians_needs_a_reference_document(resident_binding, tmp_path):
    handoff, _, H = resident_binding
    legacy = tmp_path / 'capture.pt'
    torch.save({'H': H, 'provenance': {}}, legacy)
    with pytest.raises(GrammarError, match='resident_hessians'):
        ActivationSource.from_capture(legacy, canonical_capture=CANONICAL_CAPTURE, resident_hessians=H)


# --- what the run records --------------------------------------------------

def test_the_receipt_says_which_path_ran(resident_binding):
    handoff, _, H = resident_binding
    source = bound_source(handoff, H)
    receipt = source.hessians.receipt()
    assert receipt['resident_bound'] is True
    assert receipt['resident_units_observed'] == []
    source.hessians['a']
    receipt = source.hessians.receipt()
    assert receipt['resident_units_observed'] == ['a']
    assert receipt['loaded_entries'] == 0 and receipt['source_read_bytes'] == 0
    assert receipt['verified_units'] == [], (
        'verified_units claims this owner read and compared the bytes, which '
        'the bound path does not do; observed and authenticated are two claims '
        'and the receipt must not merge them')
    source.hessians.close()


def test_the_metadata_a_bound_source_adds_is_exactly_hessian_role_and_path(resident_binding):
    """Named because the merge guard compares every field of this block."""
    handoff, payload, H = resident_binding
    plain = ActivationSource(H, {k: v for k, v in payload['provenance'].items()
                                 if k != 'hessian_role'})
    source = bound_source(handoff, H)
    assert source.capture_sha256() == plain.capture_sha256()
    added = set(source.config_block()['hessian']) - set(plain.config_block()['hessian'])
    assert added == {'hessian_role', 'path'}
    assert source.reference_binding() is not None and plain.reference_binding() is None
    source.hessians.close()
