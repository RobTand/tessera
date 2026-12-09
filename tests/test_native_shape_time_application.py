"""CPU controls for the native app and its panel validator; public plugin calls
are explicit stand-ins, and synthetic records do not claim GPU qualification."""
from __future__ import annotations
import copy
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess

import pytest
import box_artifacts
import torch

from native_timing_panel_support import panel, canonical_wire, save
from tools import tessera_shape_time_panel as app, tessera_shape_time_worker as worker
from tessera.serving import contract, scheme, telemetry, backend, source_identity, runtime_image
from tessera.serving import census_plan, timing_panel as tp


def request_file(panel, monkeypatch):
    monkeypatch.setattr(contract, 'contract_path', lambda: Path(panel['evidence']['contract']['path']))
    value = {'schema': app.REQUEST_SCHEMA, 'expected_runtime': copy.deepcopy(panel['runtime']),
             'scope': copy.deepcopy(panel['plan']['rows'][0]['scope']), 'prefix': 'test.dense',
             'scheme': copy.deepcopy(panel['rows'][0]['scheme']), 'wire': panel['evidence']['wire'],
             'contract': panel['evidence']['contract'], 'runtime_python': app.tp.file_binding(__import__('sys').executable), 'worker_timeout_s': 120,
             'sampling': {'samples': 4, 'warmup_iterations': 1, 'steady_s': 20.0, 'seed': 688},
             'netdata_hosts': {'sparky': 'sparky', 'sparklina': 'sparklina'}}
    source = {'schema': app.PRODUCER_SCHEMA, 'commit': 'a'*40, 'commit_source': 'sealed_checkout', **app.producer_source_identity()}
    value['producer_identity'] = app.publish_json(source, Path(panel['evidence']['wire']['path']).parent / 'producer-input.json')
    path = Path(panel['evidence']['wire']['path']).parent / 'request.json'
    path.write_bytes(app.tp.canonical(value))
    return path, value


def test_preflight_is_pure_and_positive(panel, monkeypatch):
    path, value = request_file(panel, monkeypatch)
    got, scope, wire = app.read_request(path)
    assert got == value and wire == app.tp.read_bound(value['wire'])
    assert scope == value['scope']
    assert app.main(['check-request', str(path)]) == 0


@pytest.mark.parametrize('fault', ['contract', 'cell_source', 'tp2', 'samples_bool', 'empty_hosts', 'extra'])
def test_request_refuses_before_native_preparation(panel, monkeypatch, fault):
    path, value = request_file(panel, monkeypatch)
    if fault == 'contract': value['expected_runtime']['contract_sha256'] = '0' * 64
    elif fault == 'cell_source': value['expected_runtime']['serving_source_sha256'] = '0' * 64
    elif fault == 'tp2': value['scope']['tp_degree'] = 2
    elif fault == 'samples_bool': value['sampling']['samples'] = True
    elif fault == 'empty_hosts': value['netdata_hosts']['sparklina'] = ''
    else: value['scope']['implicit_rank'] = 0
    path.write_bytes(app.tp.canonical(value))
    with pytest.raises(ValueError): app.read_request(path)


def test_preparation_uses_public_exact_wire_path(panel, monkeypatch):
    from tessera.serving import lane
    events = []
    class Method:
        def create_weights(self, layer, **kw):
            events.append(('create', kw))
            layer.wire_bytes = torch.nn.Parameter(torch.empty(len(wire), dtype=torch.uint8), requires_grad=False)
        def process_weights_after_loading(self, layer):
            events.append(('finalize', bytes(layer.wire_bytes.detach().numpy())))
            layer.tessera_shard_plan = SimpleNamespace(tp_rank=0, tp_size=1)
            from tessera.serving import native_window
            published=native_window.DENSE_LANES[native_window.LANE_FUSED]
            layer.tessera_native = SimpleNamespace(rows=16, columns=128, packed_bytes=lambda: 123, lane=native_window.LANE_FUSED, launch_pair=(published[0],published[1][native_window.NATIVE_WINDOW_FAMILY["TESSERA_FP8"]]))
    method = Method()
    monkeypatch.setattr(lane, 'build_tessera_method', lambda *a: (events.append(('build', a)) or method))
    path, request = request_file(panel, monkeypatch);wire = app.tp.read_bound(request['wire'])
    layer, got, prep = worker.prepare_dense(dict(request,_wire_roles=app.tp.wire_facts(wire,request["scheme"])[1]), wire)
    assert got is method and [e[0] for e in events] == ['build', 'create', 'finalize']
    assert events[-1][1] == wire and events[1][1]['input_size_per_partition'] == 128
    assert events[1][1]['output_partition_sizes'] == [16]
    assert prep['wire_sha256'] == hashlib.sha256(wire).hexdigest()
    assert prep['native_packed_bytes'] == 123
    assert (layer.tp_rank, layer.tp_size) == (0, 1)


@pytest.mark.parametrize('fresh', [False, True])
def test_route_must_be_emitted_by_this_apply(monkeypatch, fresh):
    layer = SimpleNamespace()
    setattr(layer, telemetry.ATTR_PREFIX + 'state', {'state': 'served', 'symbol': 'old'})
    monkeypatch.setattr(telemetry, 'read_route', lambda obj: getattr(obj, telemetry.ATTR_PREFIX + 'state'))
    def apply(obj, x):
        if fresh: setattr(obj, telemetry.ATTR_PREFIX + 'state', {'state': 'served', 'symbol': 'actual'})
        return x
    method = SimpleNamespace(apply=apply)
    if fresh:
        _, record = worker.fresh_call(layer, method, object());assert record['symbol'] == 'actual'
    else:
        with pytest.raises(ValueError, match='fresh'): worker.fresh_call(layer, method, object())


@pytest.mark.parametrize('failed', [False, True])
def test_publish_file_then_directory_sync(tmp_path, monkeypatch, failed):
    events = []; real_fsync, real_replace = app.os.fsync, app.os.replace
    monkeypatch.setattr(app.os, 'fsync', lambda fd: (events.append('file_sync'), real_fsync(fd))[-1])
    monkeypatch.setattr(app.os, 'replace', lambda a, b: (events.append('rename'), real_replace(a,b))[-1])
    def directory(path):
        assert Path(path) == tmp_path;events.append('directory_sync')
        if failed: raise OSError('directory sync failure')
    monkeypatch.setattr(app, 'fsync_path', directory)
    if failed:
        with pytest.raises(OSError): app.publish_json({'committed': True}, tmp_path/'receipt.json')
    else:
        bound = app.publish_json({'committed': True}, tmp_path/'receipt.json')
        assert app.tp.json_bytes(app.tp.read_bound(bound)) == {'committed': True}
    assert events == ['file_sync', 'rename', 'directory_sync']


def test_runtime_commit_comes_from_actual_imported_checkout(tmp_path, monkeypatch):
    package = SimpleNamespace(__file__=str(tmp_path/'imported'/'__init__.py'))
    (tmp_path/'imported').mkdir();Path(package.__file__).write_text('')
    seen=[]
    def run(argv, **kw):
        seen.append(argv)
        if '--show-toplevel' in argv: out=str(tmp_path)
        elif 'status' in argv: out=''
        elif 'ls-files' in argv: out='imported/__init__.py'
        else: out='a'*40
        return SimpleNamespace(returncode=0,stdout=out)
    monkeypatch.setattr(worker.subprocess,'run',run)
    assert worker.observed_commit(package) == 'a'*40
    assert seen[0][2] == str(Path(package.__file__).parent)


def test_dirty_runtime_and_missing_vcs_identity_refuse(tmp_path,monkeypatch):
    package=SimpleNamespace(__file__=str(tmp_path/'__init__.py'));Path(package.__file__).write_text('')
    def run(argv,**kw):
        return SimpleNamespace(returncode=0,stdout=str(tmp_path) if '--show-toplevel' in argv else ' M source.py')
    monkeypatch.setattr(worker.subprocess,'run',run)
    with pytest.raises(ValueError,match='dirty'):worker.observed_commit(package)
    monkeypatch.setattr(worker.subprocess,'run',lambda *a,**kw:SimpleNamespace(returncode=1,stdout=''))
    monkeypatch.setattr(worker.importlib.metadata,'distribution',lambda *a:SimpleNamespace(read_text=lambda *a:None,files=[Path('__init__.py')],locate_file=lambda p:tmp_path/p))
    with pytest.raises(ValueError,match='immutable'):worker.observed_commit(package)


def test_foreign_installed_metadata_cannot_label_actual_runtime(tmp_path,monkeypatch):
    package=SimpleNamespace(__file__=str(tmp_path/'foreign'/'__init__.py'));Path(package.__file__).parent.mkdir();Path(package.__file__).write_text('')
    monkeypatch.setattr(worker.subprocess,'run',lambda *a,**kw:SimpleNamespace(returncode=1,stdout=''))
    dist=SimpleNamespace(read_text=lambda *a:json.dumps({'vcs_info':{'commit_id':'a'*40}}),
                         files=[Path('tessera/__init__.py')],locate_file=lambda p:tmp_path/p)
    monkeypatch.setattr(worker.importlib.metadata,'distribution',lambda *a:dist)
    with pytest.raises(ValueError,match='imported'):worker.observed_commit(package)


@pytest.fixture
def installed_origins(tmp_path,monkeypatch):
    import sys,importlib
    root=tmp_path/'installed'/'tessera';root.mkdir(parents=True)
    modules={}
    for name in worker.MODULES:
        path=root/('__init__.py' if name=='tessera' else name.removeprefix('tessera.').replace('.','/')+'.py')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text('# installed runtime fixture\n')
        modules[name]=SimpleNamespace(__file__=str(path))
    monkeypatch.delenv('PYTHONPATH',raising=False)
    monkeypatch.setattr(sys,'path',[p for p in sys.path if not Path(p or '.').resolve().is_relative_to(app.ROOT/'src')])
    monkeypatch.setattr(importlib,'import_module',lambda name:modules[name])
    # Test module cache ownership with explicit synthetic installed owners.
    for name in list(sys.modules):
        if name=='tessera' or name.startswith('tessera.'):
            monkeypatch.delitem(sys.modules,name)
    return root,modules


def test_runtime_origins_accept_installed_roster(installed_origins):
    root,_=installed_origins
    proof=worker.runtime_origins(str(root))
    assert set(proof['modules'])==set(app.tp.RUNTIME_MODULES)
    assert proof['package_root']==str(root)


@pytest.mark.parametrize('fault',['pythonpath','producer_src','foreign_module','foreign_cache','producer_root'])
def test_origin_boundary_refuses_before_native_setup(installed_origins,monkeypatch,fault):
    import sys
    root,modules=installed_origins
    if fault=='pythonpath':monkeypatch.setenv('PYTHONPATH','/foreign/source')
    elif fault=='producer_src':monkeypatch.setattr(sys,'path',[str(app.ROOT/'src'),*sys.path])
    elif fault=='foreign_module':modules['tessera.serving.lane'].__file__=str(root.parent/'foreign.py')
    elif fault=='foreign_cache':monkeypatch.setitem(sys.modules,'tessera.foreign',SimpleNamespace(__file__='/foreign/root.py'))
    else:root=app.ROOT/'src'/'tessera'
    with pytest.raises(ValueError):worker.runtime_origins(str(root))


def test_changed_runtime_contract_refuses_before_device_query(panel,monkeypatch):
    import sys
    monkeypatch.setenv('PRISMAQUANT_DEV_MODE','0')
    expected=panel['runtime']
    monkeypatch.setattr(worker,'runtime_origins',lambda p,facts=None:{'package_root':p,'modules':{}})
    monkeypatch.setattr(worker,'observed_commit',lambda p,strict=True:expected['tessera_commit'])
    monkeypatch.setitem(sys.modules,'vllm',SimpleNamespace(__version__=expected['vllm']))
    monkeypatch.setattr(torch,'__version__',expected['torch'])
    monkeypatch.setattr(source_identity,'serving_source_sha256',lambda:expected['serving_source_sha256'])
    monkeypatch.setattr(runtime_image,'declared_reference',lambda p:{'image':p})
    path=Path(panel['evidence']['contract']['path']);path.write_bytes(b'changed contract')
    monkeypatch.setattr(contract,'contract_path',lambda:path)
    monkeypatch.setattr(backend,'platform_of_this_process',lambda *a:pytest.fail('device query reached after changed contract'))
    with pytest.raises(ValueError,match='before device'):worker.observe_runtime(expected)


def test_phase_argv_is_isolated_and_preserves_admission(panel,monkeypatch,tmp_path):
    from experiments import step4_capture_launch
    path,_=request_file(panel,monkeypatch)
    seen=[]
    def phase(label,command,log,timeout):
        seen.append((label,command,timeout));return {'returncode':2}
    monkeypatch.setattr(step4_capture_launch,'run_phase',phase)
    # Preserve the real helper origin while observing its exact sealed argv.
    original=Path(app.ROOT/'experiments/step4_capture_launch.py')
    phase.__code__=phase.__code__.replace(co_filename=str(original))
    with pytest.raises(ValueError,match='CPU preflight'):app.measure(path,tmp_path/'owned-output',expected_request_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    label,command,timeout=seen[0]
    assert command[:3]==['env','-u','PYTHONPATH']
    assert '-I' in command and '-B' in command and 'OMP_NUM_THREADS=1' in command
    assert str(app.ROOT/'src') not in command
    assert timeout==120 and label=='runtime-preflight'
    assert 'CUDA_VISIBLE_DEVICES=' in command and '--preflight' in command and '--job-sha256' in command
    assert '-I' in command and not any('pbrun' in arg for arg in command)


def test_prepared_triton_lane_refuses_before_timing(panel,monkeypatch):
    from tessera.serving import lane
    path,request=request_file(panel,monkeypatch);wire=app.tp.read_bound(request["wire"])
    class Method:
        def create_weights(self,layer,**kw):layer.wire_bytes=torch.nn.Parameter(torch.empty(len(wire),dtype=torch.uint8),requires_grad=False)
        def process_weights_after_loading(self,layer):
            layer.tessera_shard_plan=SimpleNamespace(tp_rank=0,tp_size=1)
            layer.tessera_native=SimpleNamespace(rows=16,columns=128,packed_bytes=lambda:1,lane="triton",launch_pair=("tessera::window_gemm_dense","native_window_gemm"))
    monkeypatch.setattr(lane,'build_tessera_method',lambda *a:Method())
    with pytest.raises(ValueError,match="ELF-backed fused"):
        worker.prepare_dense(dict(request,_wire_roles=app.tp.wire_facts(wire,request["scheme"])[1]),wire)


def test_binary_observation_uses_existing_maps_and_never_loader(tmp_path,monkeypatch):
    from tessera import routed_fused
    from tessera.serving import native_window
    from experiments import bench_native_operator
    published=native_window.DENSE_LANES[native_window.LANE_FUSED]
    native=SimpleNamespace(lane=native_window.LANE_FUSED,launch_pair=(published[0],published[1][native_window.NATIVE_WINDOW_FAMILY["TESSERA_FP8"]]))
    binary=tmp_path/(routed_fused.MODULE_NAME_E4M3+'.so');binary.write_bytes(b'\x7fELF CPU fixture')
    monkeypatch.setattr(routed_fused,'_ext',lambda *a:pytest.fail('observer invoked unused native loader'))
    monkeypatch.setattr(bench_native_operator,'_mapped_shared_libraries',lambda:{binary})
    raw=worker.canonical({'native_extensions':[{'module_name_prefix':routed_fused.MODULE_NAME_E4M3,'filename_glob':routed_fused.MODULE_NAME_E4M3+'*.so'}]})
    assert worker.loaded_fused_binary(native,'TESSERA_FP8',raw)==worker.file_binding(binary)
    monkeypatch.setattr(bench_native_operator,'_mapped_shared_libraries',lambda:set())
    with pytest.raises(ValueError,match='already-loaded'):worker.loaded_fused_binary(native,'TESSERA_FP8',raw)


def test_sealed_request_hash_is_checked_before_json(panel,monkeypatch):
    path,_=request_file(panel,monkeypatch)
    monkeypatch.setattr(app.tp,'json_bytes',lambda *a:pytest.fail('unmatched request reached JSON parser'))
    with pytest.raises(ValueError,match='owned request bytes'):
        app.read_request(path,expected_sha256='0'*64)


def test_request_hash_and_json_share_the_same_owned_bytes(panel,monkeypatch):
    path,value=request_file(panel,monkeypatch);raw=path.read_bytes();expected=hashlib.sha256(raw).hexdigest()
    real_json=app.tp.json_bytes
    def parse(owned):
        if owned==raw:path.write_bytes(b'concurrent replacement')
        return real_json(owned)
    monkeypatch.setattr(app.tp,'json_bytes',parse)
    got,_,_=app.read_request(path,expected_sha256=expected)
    assert got==value and path.read_bytes()==b'concurrent replacement'


def test_external_request_defers_contract_validation_to_installed_owner(panel, monkeypatch):
    path, value = request_file(panel, monkeypatch)
    def producer_validator(_):
        raise ValueError('producer roster differs from installed runtime')
    monkeypatch.setattr(app.census_plan, 'validate_serving_contract', producer_validator)
    request, scope, wire = app.read_request(path)
    assert request == value and scope == value['scope']
    assert wire == app.tp.read_bound(value['wire'])


def test_software_observation_does_not_query_device(panel, monkeypatch):
    import sys
    expected = panel['runtime']
    monkeypatch.setenv('TESSERA_SERVE_MODE','resident')
    origins = {'package_root': expected['package_root'], 'modules': {}}
    monkeypatch.setattr(worker, 'runtime_origins', lambda root, facts=None: origins)
    monkeypatch.setattr(worker, 'observed_commit',
                        lambda package, strict=True: (expected['tessera_commit'], []))
    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(__version__=expected['vllm']))
    monkeypatch.setattr(torch, '__version__', expected['torch'])
    monkeypatch.setattr(source_identity, 'serving_source_sha256', lambda: expected['serving_source_sha256'])
    monkeypatch.setattr(runtime_image, 'declared_reference', lambda _: {'image': expected['image']})
    monkeypatch.setattr(contract, 'contract_path', lambda: Path(panel['evidence']['contract']['path']))
    monkeypatch.setattr(backend, 'platform_of_this_process', lambda *_: pytest.fail('CPU preflight queried CUDA'))
    monkeypatch.setattr(worker, 'verify_install', lambda module, commit: {"verified_files": 1})
    got, _, raw = worker.observe_software_runtime(expected)
    assert 'platform' not in got
    assert got == {k: v for k, v in expected.items() if k != 'platform'}
    assert raw == app.tp.read_bound(panel['evidence']['contract'])


def preflight_inputs(tmp_path, panel):
    request_source=app.publish_json({'independent':'request'},tmp_path/'original.json')
    worker_source=app.tp.file_binding(worker.__file__)
    origins=copy.deepcopy(app.tp.json_bytes(app.tp.read_bound(panel['evidence']['runtime_origins'])))
    root=tmp_path/'installed'/'tessera';root.mkdir(parents=True)
    runtime=copy.deepcopy(panel['runtime']);runtime['package_root']=str(root)
    origins['package_root']=str(root)
    for name in worker.MODULES:
        suffix='__init__.py' if name=='tessera' else name.removeprefix('tessera.').replace('.','/')+'.py'
        path=root/suffix;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('# CPU owner fixture\n')
        origins['modules'][name]=app.tp.file_binding(path)
    origins['installation']['origin']=str(root/'__init__.py')
    request={}
    request_source=app.publish_json(request,tmp_path/'request-source.json')
    job_source=app.publish_json({'request':request, 'request_source':request_source,
                                'worker_source':worker_source, 'wire_roles':[],
                                'producer':app.tp.json_bytes(app.tp.read_bound(panel['evidence']['producer']))},
                               tmp_path/'job.json')
    command=['env','-u','PYTHONPATH','CUDA_VISIBLE_DEVICES=',str(worker.__file__),'--job',job_source['path'],
             '--job-sha256',job_source['sha256'],'--preflight']
    phase={'phase':'runtime-preflight','returncode':0,'command':command}
    result={'schema':'tessera.installed_contract_preflight.v2','software':{k:v for k,v in runtime.items() if k!='platform'},
            'runtime_origins':origins,'validator':{'module':'tessera.serving.contract','function':'validate_serving_contract',
                                                  'source':origins['modules']['tessera.serving.contract']},
            'contract_sha256':runtime['contract_sha256'],'gpu_executed':False,
            'worker_source':worker_source,'job_source':job_source,'request_source':request_source}
    kwargs=dict(raw_contract=app.tp.read_bound(panel['evidence']['contract']),expected_runtime=runtime,
                job_source=job_source,worker_source=worker_source,request_source=request_source,command=command,phase=phase)
    return result,kwargs


@pytest.mark.parametrize('fault',['rc','bool_rc','argv','job','request','worker','raw','root','validator','module_bytes','copied_roster'])
def test_preflight_refuses_unbound_or_failed_runtime_proof(panel,tmp_path,monkeypatch,fault):
    monkeypatch.setenv('PRISMAQUANT_DEV_MODE','0')
    result,kwargs=preflight_inputs(tmp_path,panel)
    if fault=='rc':kwargs['phase']['returncode']=2
    elif fault=='bool_rc':kwargs['phase']['returncode']=False
    elif fault=='argv':kwargs['phase']['command']=['unsealed']
    elif fault in ('job','request','worker'):result[fault+'_source']['sha256']='0'*64
    elif fault=='raw':kwargs['raw_contract']=b'changed owned contract'
    elif fault=='root':result['runtime_origins']['package_root']='/foreign/root'
    elif fault=='validator':result['validator']['function']='caller_roster_attestation'
    elif fault=='module_bytes':Path(result['validator']['source']['path']).write_text('# changed installation\n')
    else:result['native_extensions']=app.tp.json_bytes(kwargs['raw_contract'])['native_extensions']
    with pytest.raises(ValueError):app.tp._verify_runtime_preflight(result,**kwargs)


def test_verified_preflight_is_immutable_and_external_panel_requires_it(panel,tmp_path):
    result,kwargs=preflight_inputs(tmp_path,panel)
    verified=app.tp._verify_runtime_preflight(result,**kwargs)
    result['gpu_executed']=True
    assert verified.result['gpu_executed'] is False
    for attestation in (None,True,False,{'validated':True}):
        with pytest.raises(ValueError,match='verified installed preflight'):
            app.tp.validate_external_panel(panel,expected_runtime=panel['runtime'],runtime_validation=attestation)


def test_local_public_plan_keeps_strict_validator(panel,monkeypatch):
    def strict(_):raise ValueError('strict local owner refusal')
    monkeypatch.setattr(app.census_plan,'validate_serving_contract',strict)
    with pytest.raises(ValueError,match='strict local owner refusal'):
        app.census_plan.build_census_plan([panel['plan']['rows'][0]['scope']],raw_contract=app.tp.read_bound(panel['evidence']['contract']))


def test_external_final_panel_replay_uses_verified_owner_and_refuses_drift(panel,tmp_path,monkeypatch):
    result,kwargs=preflight_inputs(tmp_path,panel)
    verified=app.tp._verify_runtime_preflight(result,**kwargs)
    panel['runtime']=kwargs['expected_runtime']
    root=Path(panel['evidence']['runtime']['path']).parent
    panel['evidence']['runtime']=app.publish_json(panel['runtime'],root/'external-runtime.json')
    panel['evidence']['runtime_origins']=app.publish_json(result['runtime_origins'],root/'external-origins.json')
    panel['preflight']={'result':app.publish_json(result,root/'external-preflight.json'),
                        'phase':app.publish_json(kwargs['phase'],root/'external-phase.json')}
    def wrong_owner(_):pytest.fail('external replay reached producer strict validator')
    monkeypatch.setattr(app.tp,'validate_serving_contract',wrong_owner)
    monkeypatch.setattr(app.census_plan,'validate_serving_contract',wrong_owner)
    replay=app.tp.validate_external_panel(panel,expected_runtime=panel['runtime'],runtime_validation=verified)
    assert replay['energy_status']=='hold' and replay['timing']['n']==4
    changed=copy.deepcopy(result);changed['contract_sha256']='0'*64
    panel['preflight']['result']=app.publish_json(changed,root/'changed-preflight.json')
    with pytest.raises(ValueError,match='preflight differs'):
        app.tp.validate_external_panel(panel,expected_runtime=panel['runtime'],runtime_validation=verified)


def test_local_public_plan_rejects_external_b40_contract(panel):
    raw=box_artifacts.skip_now('b40_runtime','serving','runtime_contract.json').read_bytes()
    # This is the unchanged historical document, not a producer-schema upgrade.
    # New required fields may refuse it before the loader-roster comparison.
    with pytest.raises(ValueError,match='cannot read valid packaged runtime contract'):
        app.census_plan.build_census_plan([panel['plan']['rows'][0]['scope']],raw_contract=raw)


def test_local_public_plan_rejects_external_b40_loader_roster(panel):
    raw=box_artifacts.skip_now('b40_runtime','serving','runtime_contract.json').read_bytes()
    # Isolate the historical roster in a current-schema CPU fixture so this
    # assertion proves roster strictness independently of schema precedence.
    doc=copy.deepcopy(contract.load_serving_contract())
    doc['native_extensions']=json.loads(raw)['native_extensions']
    with pytest.raises(ValueError,match='native_extensions'):
        app.census_plan.build_census_plan([panel['plan']['rows'][0]['scope']],raw_contract=app.tp.canonical(doc))


def test_job_hash_is_checked_before_json_or_imports(tmp_path,monkeypatch):
    path=tmp_path/'job.json';path.write_bytes(b'{not-json')
    monkeypatch.setattr(worker,'json_bytes',lambda _:pytest.fail('unbound job reached JSON parser'))
    with pytest.raises(ValueError,match='owned native job'):
        worker.read_job(path,'0'*64)


def test_repeated_runtime_observation_inserts_overlay_once(installed_origins):
    import sys
    root,_=installed_origins
    worker.runtime_origins(str(root))
    worker.runtime_origins(str(root))
    assert sys.path.count(str(root.parent))==1, 'duplicate overlay roots make RECORD owner discovery ambiguous'


def external_observation_case(tmp_path, panel, monkeypatch):
    """A genuinely verified external context for the bound-observation path.

    The request is rewritten so its expected runtime names the synthetic
    installed root, then the job, the recorded preflight result and phase are
    rebuilt exactly as the in-container producer would own them. The returned
    ``validation`` is the same private object the real check path derives.
    """
    path, request = request_file(panel, monkeypatch)
    root = tmp_path / 'installed' / 'tessera'; root.mkdir(parents=True)
    runtime = copy.deepcopy(panel['runtime']); runtime['package_root'] = str(root)
    request['expected_runtime'] = runtime
    path.write_bytes(app.tp.canonical(request))
    request_source = app.tp.file_binding(path)
    origins = copy.deepcopy(app.tp.json_bytes(app.tp.read_bound(panel['evidence']['runtime_origins'])))
    origins['package_root'] = str(root)
    for name in worker.MODULES:
        suffix = '__init__.py' if name == 'tessera' else name.removeprefix('tessera.').replace('.', '/') + '.py'
        target = root / suffix; target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('# CPU owner fixture\n')
        origins['modules'][name] = app.tp.file_binding(target)
    origins['installation']['origin'] = str(root / '__init__.py')
    worker_source = app.tp.file_binding(app.ROOT / 'tools/tessera_shape_time_worker.py')
    job = {'schema': 'tessera.native_shape_worker_job.v2', 'request': request,
           'request_source': request_source,
           'wire_roles': app.tp.wire_facts(app.tp.read_bound(request['wire']), request['scheme'])[1],
           'producer': app.producer_identity(request['producer_identity']),
           'worker_source': worker_source}
    job_source = app.publish_json(job, tmp_path / 'worker-job.json')
    unit = tmp_path / 'measure'; (unit / 'onecell').mkdir(parents=True)
    phase_dir = unit / 'preflight'
    command = app.phase_command(request, job_source, phase_dir, preflight=True)
    phase = {'phase': 'runtime-preflight', 'returncode': 0, 'command': command}
    result = {'schema': 'tessera.installed_contract_preflight.v2',
              'software': {k: v for k, v in runtime.items() if k != 'platform'},
              'runtime_origins': origins,
              'validator': {'module': 'tessera.serving.contract', 'function': 'validate_serving_contract',
                            'source': origins['modules']['tessera.serving.contract']},
              'contract_sha256': runtime['contract_sha256'], 'gpu_executed': False,
              'worker_source': worker_source, 'job_source': job_source, 'request_source': request_source}
    validation = app.tp._verify_runtime_preflight(result, raw_contract=app.tp.read_bound(request['contract']),
        expected_runtime=runtime, job_source=job_source, worker_source=worker_source,
        request_source=request_source, command=command, phase=phase)
    panel['runtime'] = runtime
    panel['evidence']['producer'] = app.publish_json(job['producer'], unit / 'onecell' / 'original-producer.json')
    panel['evidence']['runtime'] = app.publish_json(runtime, unit / 'onecell' / 'external-runtime.json')
    panel['evidence']['runtime_origins'] = app.publish_json(origins, unit / 'onecell' / 'external-origins.json')
    panel['preflight'] = {'result': app.publish_json(result, unit / 'onecell' / 'external-preflight.json'),
                          'phase': app.publish_json(phase, unit / 'onecell' / 'external-phase.json')}
    panel_path = unit / 'onecell' / 'panel.json'; panel_path.write_bytes(app.tp.canonical(panel))
    runtime_path = unit / 'onecell' / 'expected-runtime.json'; runtime_path.write_bytes(app.tp.canonical(runtime))
    return SimpleNamespace(path=path, request=request, panel=panel, panel_path=panel_path,
                           runtime_path=runtime_path, result=result, origins=origins, unit=unit,
                           job_source=job_source, worker_source=worker_source,
                           request_source=request_source, validation=validation, command=command, phase=phase,
                           panel_binding=app.tp.file_binding(panel_path))


def bound_observation(case, **overrides):
    kwargs = dict(panel_binding=case.panel_binding, expected_panel_sha256=case.panel_binding['sha256'],
                  request_binding=app.tp.file_binding(case.path), request=case.request,
                  expected_runtime_binding=app.tp.file_binding(case.runtime_path),
                  expected_runtime=case.request['expected_runtime'], runtime_validation=case.validation,
                  replay={**app.producer_source_identity(), 'tool': app.tp.file_binding(__file__)})
    kwargs.update(overrides)
    return app.tp.observation(case.panel, **kwargs)


@pytest.mark.parametrize('fault', ['none', 'producer', 'wire_roles', 'worker'])
def test_current_cpu_job_joins_the_unchanged_original_measurement(tmp_path, panel, monkeypatch, fault):
    case = external_observation_case(tmp_path, panel, monkeypatch)
    replay_job = app.tp.json_bytes(app.tp.read_bound(case.job_source))
    if fault == 'producer': replay_job['producer']['tool_source_sha256'] = '0' * 64
    elif fault == 'wire_roles': replay_job['wire_roles'] = []
    replay_source = app.publish_json(replay_job, tmp_path / 'replay-job.json')
    result = copy.deepcopy(case.result); result['job_source'] = replay_source
    command = app.phase_command(case.request, replay_source, tmp_path / 'replay', preflight=True)
    if fault == 'worker':
        command[command.index(case.worker_source['path'])] = '/foreign/worker.py'
    phase = {'phase': 'runtime-preflight', 'returncode': 0, 'command': command}
    def validate():
        validation = app.tp._verify_runtime_preflight(
            result, raw_contract=app.tp.read_bound(case.request['contract']),
            expected_runtime=case.request['expected_runtime'], job_source=replay_source,
            worker_source=case.worker_source, request_source=case.request_source,
            command=command, phase=phase)
        return app.tp.validate_external_panel(case.panel, expected_runtime=case.request['expected_runtime'],
                                               runtime_validation=validation)
    if fault == 'none':
        assert validate()['timing']['n'] == 4
    else:
        with pytest.raises(ValueError): validate()


def test_bound_observation_records_distinct_identities_and_sampling(tmp_path, panel, monkeypatch):
    case = external_observation_case(tmp_path, panel, monkeypatch)
    doc = bound_observation(case)
    assert doc['schema'] == app.tp.OBSERVATION_SCHEMA and doc['status'] == 'validated'
    assert doc['gpu_executed'] is False and doc['energy_status'] == 'hold'
    assert doc['family'] == contract.PAYLOAD_FAMILY_BY_ROUTE[scheme.TESSERA_FP8]
    assert doc['rank_local_shape'] == '16x128' and doc['payload'] == {
        'route': 'TESSERA_FP8', 'grid': 'E4M3', 'q256': 1024, 'rows': 16, 'columns': 128}
    assert doc['timing']['median_ms'] == 2.5
    assert doc['sampling'] == {'method': 'cuda_events', 'sample_unit': 'single_apply',
                               'warmup_iterations': 1, 'n': 4, 'samples_ms': [1.0, 2.0, 3.0, 4.0],
                               'interval_unix': [10.0, 11.0]}
    assert doc['operator_projection']['batch_size'] == 1 and doc['operator_projection']['rows'] == 512
    assert doc['producer'] == case.request['producer_identity']
    producer_identity = app.tp.json_bytes(app.tp.read_bound(case.request['producer_identity']))
    # The producer and replay tools live in the same source tree here, so their
    # tree-derived digests coincide; the two identities stay separately bound.
    assert producer_identity['tool_source_sha256'] == doc['replay']['tool_source_sha256']
    assert doc['replay']['tool']['sha256'] == app.tp.file_binding(__file__)['sha256']
    assert doc['replay']['tool']['path'] != doc['producer']['path']
    assert doc['evidence'] == case.panel['evidence'] and doc['preflight'] == case.panel['preflight']


@pytest.mark.parametrize('fault', ['digest', 'token', 'panel_bytes', 'runtime_bytes'])
def test_bound_observation_refuses_unbound_or_unverified_context(tmp_path, panel, monkeypatch, fault):
    case = external_observation_case(tmp_path, panel, monkeypatch)
    overrides = {}
    if fault == 'digest':
        overrides['expected_panel_sha256'] = '0' * 64
        match = 'externally supplied digest'
    elif fault == 'token':
        overrides['runtime_validation'] = {'validated': True}
        match = 'verified installed preflight'
    elif fault == 'panel_bytes':
        Path(case.panel_binding['path']).write_bytes(b'changed panel bytes')
        match = 'file evidence'
    else:
        # An extra JSON key changes the expected runtime the caller passes,
        # while the observation still binds the original bytes, so the
        # bound-bytes cross-check must refuse rather than trust the caller.
        altered = copy.deepcopy(case.request['expected_runtime'])
        altered['implicit_rank'] = 0
        overrides['expected_runtime'] = altered
        match = 'bound bytes'
    with pytest.raises(ValueError, match=match):
        bound_observation(case, **overrides)


def test_check_emits_bound_observation_after_verified_preflight(tmp_path, panel, monkeypatch):
    case = external_observation_case(tmp_path, panel, monkeypatch)
    from experiments import step4_capture_launch
    seen = []
    def phase(label, command, log, timeout):
        seen.append(command)
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        result = copy.deepcopy(case.result)
        job_path = Path(command[command.index('--job') + 1])
        result['job_source'] = app.tp.file_binding(job_path)
        result['worker_source'] = app.tp.json_bytes(job_path.read_bytes())['worker_source']
        (Path(log).parent / 'runtime-preflight.json').write_bytes(app.tp.canonical(result))
        return {'phase': label, 'returncode': 0, 'command': command}
    phase.__code__ = phase.__code__.replace(co_filename=str(Path(app.ROOT / 'experiments/step4_capture_launch.py')))
    monkeypatch.setattr(step4_capture_launch, 'run_phase', phase)
    observation_path = case.unit / 'observation.json'
    rc = app.main(['check', str(case.panel_path), '--expected-runtime', str(case.runtime_path),
                   '--request', str(case.path),
                   '--request-sha256', hashlib.sha256(case.path.read_bytes()).hexdigest(),
                   '--preflight-output', str(case.unit / 'replay-preflight'),
                   '--expected-panel-sha256', hashlib.sha256(case.panel_path.read_bytes()).hexdigest(),
                   '--observation-out', str(observation_path)])
    assert rc == 0 and observation_path.exists()
    assert seen and 'CUDA_VISIBLE_DEVICES=' in seen[0] and '--preflight' in seen[0]
    doc = app.tp.json_bytes(observation_path.read_bytes())
    assert doc['schema'] == app.tp.OBSERVATION_SCHEMA and doc['status'] == 'validated'
    assert doc['sampling']['samples_ms'] == [1.0, 2.0, 3.0, 4.0]
    assert doc['panel']['sha256'] == hashlib.sha256(case.panel_path.read_bytes()).hexdigest()


@pytest.mark.parametrize('fault', ['digest', 'no_digest', 'local_panel'])
def test_check_writes_no_observation_on_a_refused_bound_request(tmp_path, panel, monkeypatch, fault):
    case = external_observation_case(tmp_path, panel, monkeypatch)
    from experiments import step4_capture_launch
    def phase(label, command, log, timeout):
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        (Path(log).parent / 'runtime-preflight.json').write_bytes(app.tp.canonical(case.result))
        return {'phase': label, 'returncode': 0, 'command': command}
    phase.__code__ = phase.__code__.replace(co_filename=str(Path(app.ROOT / 'experiments/step4_capture_launch.py')))
    monkeypatch.setattr(step4_capture_launch, 'run_phase', phase)
    panel_path = case.panel_path
    if fault == 'local_panel':
        # The observation path re-binds the expected runtime against the bytes
        # the caller names; point `--expected-runtime` at different bytes so the
        # bound-observation cross-check refuses even though the panel is valid.
        bound = case.unit / 'bound-panel.json'
        bound.write_bytes(app.tp.canonical(case.panel))
        binding = app.tp.file_binding(bound)
        other_runtime = case.unit / 'other-runtime.json'
        other_runtime.write_bytes(app.tp.canonical(dict(case.request['expected_runtime'], implicit_rank=0)))
        assert app.main(['check', str(bound), '--expected-runtime', str(other_runtime),
                         '--request', str(case.path),
                         '--request-sha256', hashlib.sha256(case.path.read_bytes()).hexdigest(),
                         '--preflight-output', str(case.unit / 'refused-local_panel'),
                         '--expected-panel-sha256', binding['sha256'],
                         '--observation-out', str(case.unit / 'refused-observation.json')]) == 2
        assert not (case.unit / 'refused-observation.json').exists()
        return
    argv = ['check', str(panel_path), '--expected-runtime', str(case.runtime_path),
            '--request', str(case.path),
            '--request-sha256', hashlib.sha256(case.path.read_bytes()).hexdigest(),
            '--preflight-output', str(case.unit / f'refused-{fault}'),
            '--observation-out', str(case.unit / 'refused-observation.json')]
    if fault == 'digest':
        argv += ['--expected-panel-sha256', '0' * 64]
    elif fault != 'no_digest':
        argv += ['--expected-panel-sha256', hashlib.sha256(panel_path.read_bytes()).hexdigest()]
    assert app.main(argv) == 2
    assert not (case.unit / 'refused-observation.json').exists()


def _observe_with_source(panel, monkeypatch, source_digest):
    import sys
    expected = panel['runtime']
    monkeypatch.setenv('TESSERA_SERVE_MODE', 'resident')
    monkeypatch.setattr(worker, 'runtime_origins',
                        lambda root, facts=None: {'package_root': expected['package_root'], 'modules': {}})
    monkeypatch.setattr(worker, 'observed_commit',
                        lambda package, strict=True: (expected['tessera_commit'], []))
    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(__version__=expected['vllm']))
    monkeypatch.setattr(torch, '__version__', expected['torch'])
    monkeypatch.setattr(source_identity, 'serving_source_sha256', lambda: source_digest)
    monkeypatch.setattr(runtime_image, 'declared_reference', lambda _: {'image': expected['image']})
    monkeypatch.setattr(contract, 'contract_path', lambda: Path(panel['evidence']['contract']['path']))
    monkeypatch.setattr(backend, 'platform_of_this_process', lambda *_: pytest.fail('CPU observation queried CUDA'))
    monkeypatch.setattr(worker, 'verify_install', lambda module, commit: {"verified_files": 1})
    return expected, None


def test_source_pin_difference_stamps_and_continues(panel, monkeypatch, capsys):
    """The reported old-source-pin refusal: the worker stamps and proceeds.

    Dev mode computes no source digest to satisfy identity -- the record
    retains the stored source identity -- and the code-identity seal fires
    on what is actually observed (here, a staged commit) plus the provenance
    fact, while the frozen-software seal names the drift.
    """
    monkeypatch.delenv('PRISMAQUANT_DEV_MODE', raising=False)
    expected, verifier = _observe_with_source(panel, monkeypatch, 'e' * 64)
    monkeypatch.setattr(source_identity, 'serving_source_sha256',
                        lambda: pytest.fail('dev run must not compute the source digest'))
    staged = 'f' * 40
    monkeypatch.setattr(worker, 'observed_commit',
                        lambda package, strict=True:
                        (staged, ['imported Tessera runtime checkout is dirty']))
    got, origins, raw = worker.observe_software_runtime(expected)
    assert got['serving_source_sha256'] == expected['serving_source_sha256']
    assert got['tessera_commit'] == staged
    out = capsys.readouterr().out
    assert out.count('[DEV-MODE]') == 3  # provenance fact, code identity, software context
    assert 'checkout is dirty' in out and 'f' * 40 in out
    assert raw == app.tp.read_bound(panel['evidence']['contract'])


def test_certified_zero_keeps_before_device_refusal(panel, monkeypatch):
    monkeypatch.setenv('PRISMAQUANT_DEV_MODE', '0')
    expected, verifier = _observe_with_source(panel, monkeypatch, 'e' * 64)
    with pytest.raises(ValueError, match='runtime source/contract/version differs before device setup'):
        worker.observe_software_runtime(expected)


def test_dev_run_requires_no_installation_proof(panel, monkeypatch):
    """D32: a dev run continues with no installation proof, no Git identity and no
    source digest call -- the stored identities are what the record carries."""
    monkeypatch.delenv('PRISMAQUANT_DEV_MODE', raising=False)
    expected, _ = _observe_with_source(panel, monkeypatch,
                                       panel['runtime']['serving_source_sha256'])
    monkeypatch.setattr(worker, 'verify_install',
                        lambda *args: pytest.fail('dev run must not verify an installation'))
    monkeypatch.setattr(source_identity, 'serving_source_sha256',
                        lambda: pytest.fail('dev run must not compute the source digest'))
    import sys
    # A pre-helper installed candidate: the worker must not read
    # tessera.dev_mode from the measured runtime at all.
    monkeypatch.delattr(sys.modules['tessera'], 'dev_mode', raising=False)
    monkeypatch.setattr(sys.modules['tessera'], '__file__',
                        expected['package_root'] + '/__init__.py')
    got, origins, raw = worker.observe_software_runtime(expected)
    assert origins['installation']['distribution'] == 'unverified (D32 dev mode)'
    assert origins['installation']['expected_commit'] == expected['tessera_commit']
    assert got['tessera_commit'] == expected['tessera_commit']
    assert got['serving_source_sha256'] == expected['serving_source_sha256']


def test_dirty_unversioned_candidate_stamps_and_continues(panel, monkeypatch, tmp_path, capsys):
    """The reported case: a staged candidate with no helper, no clean VCS
    identity and no verifier, on the old pin -- default dev stamps the
    provenance facts and continues with the stored identities."""
    monkeypatch.delenv('PRISMAQUANT_DEV_MODE', raising=False)
    real_observed_commit = worker.observed_commit
    expected, _ = _observe_with_source(panel, monkeypatch,
                                       panel['runtime']['serving_source_sha256'])
    monkeypatch.setattr(worker, 'observed_commit', real_observed_commit)
    import subprocess
    staged = tmp_path / 'staged-candidate' / 'tessera'
    staged.mkdir(parents=True)
    root = tmp_path / 'staged-candidate'
    (root / 'README.md').write_text('# staged candidate\n')
    subprocess.run(['git', '-C', str(root), 'init'], capture_output=True)
    subprocess.run(['git', '-C', str(root), 'config', 'user.email', 't@t'], capture_output=True)
    subprocess.run(['git', '-C', str(root), 'config', 'user.name', 't'], capture_output=True)
    subprocess.run(['git', '-C', str(root), 'add', 'README.md'], capture_output=True)
    subprocess.run(['git', '-C', str(root), 'commit', '-m', 'staged', '--no-gpg-sign'],
                   capture_output=True)
    # The package file itself is never tracked: unversioned candidate.
    (staged / '__init__.py').write_text('# staged candidate\n')
    (staged / 'dirty_edit.py').write_text('# uncommitted\n')
    import sys
    # The imported runtime's __file__ lives in the dirty, partially tracked
    # staged tree; the worker must never read tessera.dev_mode from it.
    monkeypatch.delattr(sys.modules['tessera'], 'dev_mode', raising=False)
    monkeypatch.setattr(sys.modules['tessera'], '__file__', str(staged / '__init__.py'))
    got, origins, _ = worker.observe_software_runtime(expected)
    out = capsys.readouterr().out
    assert 'checkout is dirty' in out and 'not tracked' in out
    assert got['tessera_commit'] != expected['tessera_commit']  # the real staged HEAD
    assert got['tessera_commit'] != expected['tessera_commit']  # the real staged HEAD
    assert origins['installation']['distribution'] == 'unverified (D32 dev mode)'


def test_changed_runtime_contract_stamps_in_dev_mode(panel, monkeypatch, capsys):
    """D32: the installed contract against the frozen pin is cross-pin
    identity -- it stamps and the run continues with the actual bytes."""
    monkeypatch.delenv('PRISMAQUANT_DEV_MODE', raising=False)
    expected, verifier = _observe_with_source(
        panel, monkeypatch, panel['runtime']['serving_source_sha256'])
    expected = {**expected, 'contract_sha256': '0' * 64}  # the old pin's contract
    got, origins, raw = worker.observe_software_runtime(expected)
    assert got['contract_sha256'] == app.tp.file_binding(
        Path(panel['evidence']['contract']['path']))['sha256']
    out = capsys.readouterr().out
    assert out.count('[DEV-MODE]') == 2  # the code-identity seal and the software seal


def test_certified_zero_keeps_changed_contract_refusal(panel, monkeypatch):
    monkeypatch.setenv('PRISMAQUANT_DEV_MODE', '0')
    expected, verifier = _observe_with_source(
        panel, monkeypatch, panel['runtime']['serving_source_sha256'])
    expected = {**expected, 'contract_sha256': '0' * 64}
    with pytest.raises(ValueError, match='runtime source/contract/version differs before device setup'):
        worker.observe_software_runtime(expected)


def test_preflight_software_difference_stamps_and_continues(tmp_path, panel, monkeypatch, capsys):
    monkeypatch.delenv('PRISMAQUANT_DEV_MODE', raising=False)
    result, kwargs = preflight_inputs(tmp_path, panel)
    result['software']['serving_source_sha256'] = '0' * 64
    app.tp._verify_runtime_preflight(result, **kwargs)
    assert capsys.readouterr().out.count('[DEV-MODE]') == 1


def test_certified_zero_keeps_preflight_software_refusal(tmp_path, panel, monkeypatch):
    monkeypatch.setenv('PRISMAQUANT_DEV_MODE', '0')
    result, kwargs = preflight_inputs(tmp_path, panel)
    result['software']['serving_source_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='preflight software/contract differs from independent context'):
        app.tp._verify_runtime_preflight(result, **kwargs)


def test_preflight_installation_commit_difference_stamps(tmp_path, panel, monkeypatch, capsys):
    monkeypatch.delenv('PRISMAQUANT_DEV_MODE', raising=False)
    result, kwargs = preflight_inputs(tmp_path, panel)
    result['runtime_origins']['installation']['expected_commit'] = 'f' * 40
    result['runtime_origins']['installation']['installed_commit'] = 'f' * 40
    app.tp._verify_runtime_preflight(result, **kwargs)
    assert capsys.readouterr().out.count('[DEV-MODE]') == 1


def test_preflight_tampered_raw_contract_stamps_in_dev_mode(tmp_path, panel, monkeypatch, capsys):
    '''Cross-pin: changed contract bytes against the frozen pin stamp in dev.'''
    monkeypatch.delenv('PRISMAQUANT_DEV_MODE', raising=False)
    result, kwargs = preflight_inputs(tmp_path, panel)
    kwargs['raw_contract'] = b'changed owned contract'
    app.tp._verify_runtime_preflight(result, **kwargs)
    out = capsys.readouterr().out
    assert out.count('[DEV-MODE]') == 1 and 'preflight software/contract' in out


def test_certified_zero_keeps_tampered_raw_contract_refusal(tmp_path, panel, monkeypatch):
    monkeypatch.setenv('PRISMAQUANT_DEV_MODE', '0')
    result, kwargs = preflight_inputs(tmp_path, panel)
    kwargs['raw_contract'] = b'changed owned contract'
    with pytest.raises(ValueError, match='preflight software/contract differs'):
        app.tp._verify_runtime_preflight(result, **kwargs)


def test_execution_semantics_refuse_in_dev_mode(panel, monkeypatch):
    """D32 boundary: which case executed is comparability, not run identity.

    A different TP degree refuses the observation even in default dev; only
    code and origin identity stamps.
    """
    monkeypatch.delenv('PRISMAQUANT_DEV_MODE', raising=False)
    expected, verifier = _observe_with_source(
        panel, monkeypatch, panel['runtime']['serving_source_sha256'])
    expected = {**expected, 'tp_degree': 2}
    with pytest.raises(ValueError, match='actually imported software differs'):
        worker.observe_software_runtime(expected)


def test_preflight_execution_semantics_refuse_in_dev_mode(tmp_path, panel, monkeypatch):
    monkeypatch.delenv('PRISMAQUANT_DEV_MODE', raising=False)
    result, kwargs = preflight_inputs(tmp_path, panel)
    runtime = copy.deepcopy(kwargs['expected_runtime'])
    runtime['serve_flags'] = {'TESSERA_SERVE_MODE': 'streamed'}  # valid, but the wrong case
    kwargs['expected_runtime'] = runtime
    with pytest.raises(ValueError, match='preflight software/contract differs'):
        app.tp._verify_runtime_preflight(result, **kwargs)


def test_certified_worker_verifies_the_named_package_at_the_expected_commit(panel, monkeypatch):
    monkeypatch.setenv('PRISMAQUANT_DEV_MODE', '0')
    expected, _ = _observe_with_source(panel, monkeypatch, panel['runtime']['serving_source_sha256'])
    origin_checks = []
    def strict_origins(root, facts=None):
        origin_checks.append((root, facts))
        assert facts is None, 'certified mode must retain strict origin checking'
        return {'package_root': root, 'modules': {}}
    monkeypatch.setattr(worker, 'runtime_origins', strict_origins)
    monkeypatch.setattr(worker, 'observed_commit', lambda package: expected['tessera_commit'])
    calls = []
    def verify(module, commit):
        calls.append((module, commit))
        assert module == 'tessera'
        assert commit == expected['tessera_commit']
        return {'module': module, 'distribution': 'controlled-install', 'expected_commit': commit,
                'installed_commit': commit, 'origin': str(Path(expected['package_root']) / '__init__.py'),
                'verified_files': 1}
    monkeypatch.setattr(worker, 'verify_install', verify)
    got, origins, raw = worker.observe_software_runtime(expected)
    assert calls == [('tessera', expected['tessera_commit'])]
    assert origin_checks == [(expected['package_root'], None)]
    assert origins['installation']['expected_commit'] == expected['tessera_commit']


def test_runtime_origins_bind_the_installation_verifier(installed_origins):
    root, *_ = installed_origins
    proof = worker.runtime_origins(str(root))
    path = worker.ROOT / 'tools/_install_identity.py'
    raw = path.read_bytes()
    assert proof['install_verifier'] == {'path': str(path), 'bytes': len(raw),
                                         'sha256': hashlib.sha256(raw).hexdigest()}


def test_panel_refuses_changed_installation_verifier(panel, tmp_path):
    origins_path = Path(panel['evidence']['runtime_origins']['path'])
    origins = json.loads(origins_path.read_bytes())
    assert app.tp.validate_panel(panel, expected_runtime=copy.deepcopy(panel['runtime']))
    verifier = tmp_path / '_install_identity.py'
    verifier.write_text('# retained verifier\n')
    origins['install_verifier'] = app.tp.file_binding(verifier)
    panel['evidence']['runtime_origins'] = app.publish_json(origins, origins_path)
    assert app.tp.validate_panel(panel, expected_runtime=copy.deepcopy(panel['runtime']))
    verifier.write_text('# changed verifier\n')
    with pytest.raises(ValueError):
        app.tp.validate_panel(panel, expected_runtime=copy.deepcopy(panel['runtime']))


def rewrite(panel, key, fn):
    bound = panel["evidence"][key]
    value = tp.json_bytes(tp.read_bound(bound))
    fn(value)
    panel["evidence"][key] = save(Path(bound["path"]).parent, Path(bound["path"]).name, value)


def test_true_even_median_and_positive_binding(panel):
    result = tp.validate_panel(panel, expected_runtime=copy.deepcopy(panel["runtime"]))
    assert result["timing"]["median_ms"] == 2.5
    assert result["energy_status"] == "hold"
    assert panel["plan"]["gpu_executed"] is False


@pytest.mark.parametrize("fault", ["producer_as_runtime", "wrong_cell_source", "missing_code", "pair", "state",
    "shape", "activation", "platform", "wire", "native", "raw_samples", "fake_median",
    "nan", "sample_bool", "sample_count", "prep_wire", "prep_geometry", "prep_roles", "no_trace",
    "single_box", "missing_context", "wrong_interval", "no_fast_power", "energy", "duplicate_row", "extra_field", "noncanonical_wire", "cpu_only_trace", "float_count", "numeric_claim", "empty_netdata", "error_netdata", "missing_scope", "wrong_trace_type"])
def test_positive_receipt_refuses_false_evidence(panel, fault):
    expected = copy.deepcopy(panel["runtime"])
    if fault == "producer_as_runtime": panel["runtime"]["tessera_commit"] = "3" * 40
    elif fault in ("wrong_cell_source", "missing_code"):
        def change(doc):
            cell = next(c for c in doc["lane_eligibility"]["cells"] if c["id"] == panel["rows"][0]["cell_id"])
            if fault == "missing_code":
                cell["runtime"].pop("tessera_commit")
            else: cell["runtime"]["serving_source_sha256"] = "5" * 64
        rewrite(panel, "contract", change)
        panel["runtime"]["contract_sha256"] = panel["evidence"]["contract"]["sha256"]
        expected["contract_sha256"] = panel["runtime"]["contract_sha256"]
        rewrite(panel, "runtime", lambda v: v.update(panel["runtime"]))
        if fault == "missing_code":
            with pytest.raises(ValueError): census_plan.build_census_plan([panel["plan"]["rows"][0]["scope"]], raw_contract=tp.read_bound(panel["evidence"]["contract"]))
            return
        panel["plan"] = census_plan.build_census_plan([panel["plan"]["rows"][0]["scope"]], raw_contract=tp.read_bound(panel["evidence"]["contract"]))
        panel["rows"][0]["scope_id"] = panel["plan"]["rows"][0]["id"]
    elif fault in ("pair", "state", "shape", "activation", "platform"):
        field = {"pair": "symbol", "state": "state", "shape": "shape", "activation": "contract", "platform": "platform"}[fault]
        rewrite(panel, "routes", lambda v: v["records"][0].update({field: "wrong"}))
    elif fault in ("wire", "native", "raw_samples", "no_trace"):
        key = {"native": "native_binary", "raw_samples": "samples", "no_trace": "trace"}.get(fault, fault)
        Path(panel["evidence"][key]["path"]).write_bytes(b"tampered")
    elif fault == "float_count": panel["rows"][0]["timing"]["n"] = 4.0
    elif fault == "numeric_claim": panel["claims"]["certifies_placement"] = 0
    elif fault == "empty_netdata": rewrite(panel, "telemetry", lambda v: v["netdata"]["sparky"][next(iter(tp.NETDATA_CONTEXTS))]["raw_response"].update(result={"labels": [], "data": []}))
    elif fault == "error_netdata": rewrite(panel, "telemetry", lambda v: v["netdata"]["sparky"][next(iter(tp.NETDATA_CONTEXTS))]["raw_response"].update(result={"error": "unknown context"}))
    elif fault == "missing_scope": panel["plan"]["rows"][0].pop("scope")
    elif fault == "wrong_trace_type":
        bound = panel["evidence"]["trace"];panel["evidence"]["trace"] = save(Path(bound["path"]).parent, "trace.json.gz", gzip.compress(tp.canonical([])), True)
    elif fault == "fake_median": panel["rows"][0]["timing"]["median_ms"] = 3
    elif fault in ("nan", "sample_bool", "sample_count"):
        rewrite(panel, "samples", lambda v: v.update(samples_ms=[True, 1, 2] if fault == "sample_bool" else [1, 2]))
        if fault == "nan": panel["rows"][0]["timing"]["median_ms"] = float("nan")
    elif fault.startswith("prep_"):
        field, value = {"prep_wire": ("wire_sha256", "5" * 64), "prep_geometry": ("shape", {}),
                        "prep_roles": ("roles", [])}[fault]
        rewrite(panel, "preparation", lambda v: v.update({field: value}))
    elif fault in ("single_box", "missing_context", "wrong_interval", "no_fast_power"):
        def change(v):
            if fault == "single_box": v["netdata"].pop("sparky")
            elif fault == "missing_context": v["netdata"]["sparky"].pop(next(iter(tp.NETDATA_CONTEXTS)))
            elif fault == "wrong_interval": v["interval_unix"] = [9, 10]
            else: v["fast_power_samples"] = []
        rewrite(panel, "telemetry", change)
    elif fault == "energy": panel["energy"]["status"] = "qualified"
    elif fault == "duplicate_row": panel["rows"].append(copy.deepcopy(panel["rows"][0]))
    elif fault == "extra_field": panel["rows"][0]["default_topology"] = True
    elif fault == "noncanonical_wire":
        bound = panel["evidence"]["wire"];raw = bytearray(tp.read_bound(bound));raw[-1] ^= 1
        panel["evidence"]["wire"] = save(Path(bound["path"]).parent, "wire.bin", bytes(raw), True)
        rewrite(panel, "preparation", lambda v: v.update(wire_sha256=panel["evidence"]["wire"]["sha256"]))
    elif fault == "cpu_only_trace":
        bound = panel["evidence"]["trace"]
        panel["evidence"]["trace"] = save(Path(bound["path"]).parent, "trace.json.gz", gzip.compress(tp.canonical({"traceEvents": [{"cat": "cpu_op"}]})), True)
    with pytest.raises((ValueError, OSError)):
        tp.validate_panel(panel, expected_runtime=expected)


def test_legacy_cell_uses_independently_bound_runtime_and_record_proof(panel, monkeypatch):
    def change(doc):
        cell=next(c for c in doc["lane_eligibility"]["cells"] if c["id"]==panel["rows"][0]["cell_id"])
        cell["runtime"].pop("tessera_commit");cell["runtime"].pop("serving_source_sha256")
    rewrite(panel,"contract",change)
    panel["runtime"]["contract_sha256"]=panel["evidence"]["contract"]["sha256"]
    rewrite(panel,"runtime",lambda v:v.update(panel["runtime"]))
    panel["plan"]=census_plan.build_census_plan([panel["plan"]["rows"][0]["scope"]],raw_contract=tp.read_bound(panel["evidence"]["contract"]))
    panel["rows"][0]["scope_id"]=panel["plan"]["rows"][0]["id"]
    assert tp.validate_panel(panel,expected_runtime=copy.deepcopy(panel["runtime"]))["cell_id"]==panel["rows"][0]["cell_id"]
    rewrite(panel,"runtime_origins",lambda v:v["installation"].update(installed_commit="9"*40))
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE","0")
    with pytest.raises(ValueError,match="RECORD"):tp.validate_panel(panel,expected_runtime=panel["runtime"])


def test_legacy_cell_record_proof_stamps_in_dev_mode(panel, monkeypatch, capsys):
    """D32: the installed-record proof is a seal on the external panel path;
    default dev stamps the mismatch and the legacy cell still validates."""
    monkeypatch.delenv("PRISMAQUANT_DEV_MODE", raising=False)

    def change(doc):
        cell = next(c for c in doc["lane_eligibility"]["cells"] if c["id"] == panel["rows"][0]["cell_id"])
        cell["runtime"].pop("tessera_commit");cell["runtime"].pop("serving_source_sha256")
    rewrite(panel, "contract", change)
    panel["runtime"]["contract_sha256"] = panel["evidence"]["contract"]["sha256"]
    rewrite(panel, "runtime", lambda v: v.update(panel["runtime"]))
    panel["plan"] = census_plan.build_census_plan([panel["plan"]["rows"][0]["scope"]], raw_contract=tp.read_bound(panel["evidence"]["contract"]))
    panel["rows"][0]["scope_id"] = panel["plan"]["rows"][0]["id"]
    assert tp.validate_panel(panel, expected_runtime=copy.deepcopy(panel["runtime"]))["cell_id"] == panel["rows"][0]["cell_id"]
    rewrite(panel, "runtime_origins", lambda v: v["installation"].update(installed_commit="9" * 40))
    result = tp.validate_panel(panel, expected_runtime=panel["runtime"])
    out = capsys.readouterr().out
    assert out.count("[DEV-MODE]") == 1 and "installed RECORD proof" in out
    assert result["cell_id"] == panel["rows"][0]["cell_id"]


def test_panel_validator_stays_the_local_entry_point_and_the_handoff_is_versioned(panel):
    result = tp.validate_panel(panel, expected_runtime=copy.deepcopy(panel["runtime"]))
    # validate_panel remains the passive summary; the bound handoff is a
    # separate, versioned artifact the caller must gate on an installed CPU
    # preflight before it can exist.
    assert set(result) == {"scope_id", "cell_id", "kernel_lane", "timing", "energy_status", "claims"}
    assert tp.OBSERVATION_SCHEMA == "tessera.shape_time_observation.v1"
    assert tp.SAMPLE_UNIT == "single_apply"
    assert "not end-to-end serving evidence" in tp.OPERATOR_PROJECTION


def test_source_pin_difference_stamps_and_continues_in_dev_mode(panel, monkeypatch, capsys):
    """D32: the old-source-pin refusal stamps once and the panel validates.

    This is the regression for the reported failure: a panel measured on one
    Tessera tree against a frozen expected context naming another was refused
    outright. Default dev mode stamps one [DEV-MODE] line naming both digests
    and continues with the stored data.
    """
    monkeypatch.delenv("PRISMAQUANT_DEV_MODE", raising=False)
    expected = copy.deepcopy(panel["runtime"])
    expected["serving_source_sha256"] = "0" * 64
    result = tp.validate_panel(panel, expected_runtime=expected)
    out = capsys.readouterr().out
    assert out.count("[DEV-MODE]") == 1
    assert "0" * 64 in out and "2" * 64 in out
    assert result["timing"]["median_ms"] == 2.5


def test_certified_zero_keeps_the_source_pin_refusal(panel, monkeypatch):
    """Certified mode keeps the verbatim refusal the site always raised."""
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "0")
    expected = copy.deepcopy(panel["runtime"])
    expected["serving_source_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="observed runtime differs from independent expected context"):
        tp.validate_panel(panel, expected_runtime=expected)


def test_panel_byte_integrity_still_refuses_in_dev_mode(panel, monkeypatch):
    """Dev mode never weakens integrity: bound bytes that moved still refuse."""
    monkeypatch.delenv("PRISMAQUANT_DEV_MODE", raising=False)
    Path(panel["evidence"]["samples"]["path"]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="file evidence differs"):
        tp.validate_panel(panel, expected_runtime=copy.deepcopy(panel["runtime"]))


def test_panel_execution_semantics_refuse_in_dev_mode(panel, monkeypatch):
    """D32 boundary: a different execution case refuses even in default dev."""
    monkeypatch.delenv("PRISMAQUANT_DEV_MODE", raising=False)
    expected = copy.deepcopy(panel["runtime"])
    expected["serve_flags"] = {"TESSERA_SERVE_MODE": "streamed"}  # valid, but the wrong case
    with pytest.raises(ValueError, match="observed runtime differs from independent expected context"):
        tp.validate_panel(panel, expected_runtime=expected)
